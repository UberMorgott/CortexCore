//! Configurable Entity-Set Soft-MoE neural architecture, `.cbin` v2 binary checkpoints,
//! legacy `PPNN v3` importer, thin C-ABI, zero-dep Zen-5 AVX-512F / AVX2 / scalar `CpuNet`,
//! and optional Burn GPU/CPU trainer.

pub mod config;
pub mod cpu_net;
pub mod dense_net;
pub mod dense_quant;
pub mod dirty_pair_cache;
pub mod ffi;
pub mod layer0_delta_cache;
pub mod legacy;
pub mod math;
pub mod simd;
pub mod spatial2d;
pub mod v4_config;
pub mod v4_cpu;
pub mod v4_moe;
pub mod v4_prune;
pub mod v4_vnni;
pub mod v4_w4_vnni;

#[cfg(feature = "burn-backend")]
pub mod burn_model;

#[cfg(feature = "burn-backend")]
pub mod dense_burn;

#[cfg(feature = "burn-backend")]
pub mod spatial2d_burn;

#[cfg(feature = "burn-backend")]
pub mod v4_burn;

#[cfg(feature = "gpu-cuda")]
pub(crate) mod v4_cuda_kernels;

#[cfg(feature = "gpu-cuda")]
pub mod v4_fp8_cuda;

#[cfg(feature = "gpu-cuda")]
pub(crate) mod v4_moe_cuda;

#[cfg(feature = "gpu-cuda")]
pub(crate) mod v4_policy_cuda;

#[cfg(feature = "gpu-wgpu")]
pub(crate) mod v4_wgpu_kernels;

#[cfg(feature = "burn-backend")]
pub mod v4_moe_burn;

#[cfg(feature = "burn-backend")]
pub mod v4_optim_cuda;

pub use config::{
    CBIN_MAGIC, CBIN_VERSION, CbinDtype, CbinHeader, HL_VMAX, HL_VMIN, LAYER_NORM_EPS, ModelConfig,
    OutputSchema, WeightLayout, bf16_to_f32, f32_to_bf16, load_cbin, load_cbin_with_header,
    read_cbin_header, save_cbin, save_cbin_with_options,
};
pub use cpu_net::{CpuNet, CpuScratch, CpuValueDecoded};
pub use dense_net::{
    CBIN_DENSE_HEADER_BYTES, CBIN_DENSE_MAGIC, CBIN_DENSE_VERSION, CpuDenseNet, CpuDenseScratch,
    DenseArch, DenseCbinHeader, DenseConfig, DenseQuantMode, parse_dense_cbin_header,
    read_dense_cbin_header,
};
pub use dense_quant::{QuantLinearScratch, QuantLinearW4, QuantLinearW8};
pub use dirty_pair_cache::{DirtyPairCache, DirtyPairCacheStats};
pub use layer0_delta_cache::{Layer0DeltaCache, Layer0DeltaCacheStats};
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
    hl_gauss_target_into, router_entropy, sigmoid_f32, silu_f32,
};
pub use simd::{SimdTier, active_tier};
pub use spatial2d::{
    CBIN_SPATIAL2D_HEADER_BYTES, CBIN_SPATIAL2D_LAYOUT_NHWC, CBIN_SPATIAL2D_MAGIC,
    CBIN_SPATIAL2D_VERSION, CpuSpatial2dNet, Spatial2dBoundary, Spatial2dCbinHeader,
    Spatial2dConfig, Spatial2dQuantMode, Spatial2dScratch, parse_spatial2d_cbin_header,
    read_spatial2d_cbin_header,
};
pub use v4_config::{
    CBIN_V4_MAGIC, CBIN_V4_VERSION, CBIN_V5_FLAG_FMT_MASK, CBIN_V5_FLAG_FMT_W4G32,
    CBIN_V5_FLAG_FMT_W8, CBIN_V5_FLAG_SMOLGEN, CBIN_V5_VERSION, CbinFormat,
    CbinV5CompressedHeader, CbinV4Header, MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS,
    PAIR_BUCKETS_TACTICAL, PAIR_JOINT_COUNT_TACTICAL, PairBiasSpec, RMS_NORM_EPS, V4Config,
    V4LayerLayout, V4WeightLayout, f16_to_f32, f32_to_f16, load_cbin_v4, read_cbin_v4_header,
    read_cbin_v5_compressed_header, save_cbin_v4,
};
pub use v4_cpu::{
    CpuV4BatchScratch, CpuV4Net, CpuV4Scratch, CpuV4Value, DEFAULT_FP32_BATCH_CHUNK_TOKENS,
    V4StateRef,
};
pub use v4_moe::{
    CBIN_V6_MOE_MAGIC, CBIN_V6_MOE_NET_FLAG_SMOLGEN, CBIN_V6_MOE_NET_FLAG_W4G32,
    CBIN_V6_MOE_NET_MAGIC, CBIN_V6_MOE_NET_VERSION, CBIN_V6_MOE_ROUTING_DSV3, CBIN_V6_MOE_VERSION,
    CbinV6MoeHeader, CbinV6MoeNetHeader, CpuV4MoeFfn, CpuV4MoeNet, CpuV4MoeNetBatchScratch,
    CpuV4MoeNetScratch, CpuV4MoeScratch, CpuV4VnniMoeFfn, CpuV4VnniMoeNet,
    CpuV4VnniMoeNetBatchScratch, CpuV4VnniMoeNetScratch, CpuV4W4MoeFfn, CpuV4W4MoeNet,
    CpuV4W4MoeNetBatchScratch, CpuV4W4MoeNetScratch, CpuV4W4MoeScratch,
    DEFAULT_MOE_BIAS_UPDATE_RATE, DEFAULT_MOE_FP32_BATCH_CHUNK_TOKENS,
    DEFAULT_MOE_VNNI_BATCH_CHUNK_TOKENS, DEFAULT_MOE_W4_BATCH_CHUNK_TOKENS, V4MoeConfig,
    load_cbin_v6_moe_net, load_cbin_v6_vnni_moe_net, load_cbin_v6_w4_moe_net,
    read_cbin_v6_moe_header, read_cbin_v6_moe_net_header, save_cbin_v6_moe_net,
    save_cbin_v6_w4_moe_net, update_routing_bias,
};
pub use v4_prune::{compact_v4_ffn_weights, mask_v4_ffn_weights};
pub use v4_vnni::{
    CpuV4VnniBatchScratch, CpuV4VnniNet, CpuV4VnniScratch, DEFAULT_VNNI_BATCH_CHUNK_TOKENS,
    VnniBackend, active_vnni_backend, has_avx2_u7, has_avx512_vnni, has_avx_vnni,
    load_cbin_v5_vnni, save_cbin_v5_compressed,
};
pub use v4_w4_vnni::{
    CpuV4W4BatchScratch, CpuV4W4Net, CpuV4W4Scratch, DEFAULT_W4_BATCH_CHUNK_TOKENS,
    PackedW4Group32Matrix, load_cbin_v5_w4_native,
};

#[cfg(feature = "burn-backend")]
pub use burn_model::{
    EntitySetSoftMoE, GpuEma, MultiTaskLosses, NetOutput, SimBaResBlock, ValueOutput,
    compute_multitask_losses, compute_ranking_loss, compute_ranking_loss_with_centers,
    hl_bin_centers_tensor,
};

#[cfg(feature = "burn-backend")]
pub use dense_burn::{DenseMlp, SimBaFilmNet};

#[cfg(feature = "burn-backend")]
pub use spatial2d_burn::{Spatial2dBlockBurn, Spatial2dBurn};

#[cfg(feature = "burn-backend")]
pub use v4_burn::{
    V4GpuEma, V4Model, V4Output, V4PolicyQOutput, V4RmsNorm, V4TransformerBlock, V4ValueOutput,
    masked_t2_kl_loss,
};

#[cfg(feature = "gpu-cuda")]
pub use v4_fp8_cuda::{V4Fp8Mode, V4Fp8PreparedInfer};

#[cfg(feature = "burn-backend")]
pub use v4_moe_burn::{V4MoeExpertBurn, V4MoeFfn, V4MoeModel, V4MoeTransformerBlock};

#[cfg(feature = "burn-backend")]
pub use v4_optim_cuda::{
    FusedAdamWCheckpoint, FusedParamStateSnapshot, GradProvider, V4FusedAdamW, V4FusedAdamWConfig,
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
        let real_path = std::env::var_os("CORTEX_LEGACY_PPNN_V3").map(std::path::PathBuf::from);
        if let Some(real_path) = real_path {
            let real_meta = std::fs::metadata(&real_path).expect("real metadata");
            assert_eq!(real_meta.len() as usize, PPNN_V3_FILE_BYTES);
            let real_net = import_legacy_ppnn_v3(&real_path).expect("import real ppnn-v3-final.bin");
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
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::tensor::{Tensor, TensorData};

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
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use burn_core::tensor::{Tensor, TensorData};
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

    // -----------------------------------------------------------------------
    // PPNN v4 Transformer + 2D PairBias + Action Cross-Attn + Sibling Q-Head tests
    // -----------------------------------------------------------------------

    fn v4_supported_tiers() -> Vec<SimdTier> {
        let mut tiers = vec![SimdTier::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                tiers.push(SimdTier::Avx2);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                tiers.push(SimdTier::Avx512);
            }
        }
        tiers
    }

    /// Generates synthetic v4 test inputs with masked padding, rich non-zero 2D pair codes,
    /// and actions with valid and `-1` (missing) actor/target indices.
    #[allow(clippy::type_complexity)]
    fn make_v4_inputs(
        cfg: &V4Config,
        n_ent: usize,
        n_act: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<i16>, Vec<i16>) {
        let mut rng = SplitMix64::new(seed);
        let entities: Vec<f32> = (0..n_ent * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n_ent];
        // Mask out trailing 2 entities to verify padding isolation.
        if n_ent >= 4 {
            mask[n_ent - 1] = 0.0;
            mask[n_ent - 2] = 0.0;
        }
        let mut pair_codes = Vec::with_capacity(n_ent * n_ent);
        for i in 0..n_ent {
            for j in 0..n_ent {
                let code = PairBiasSpec::pack_pair_code(
                    ((i * 5 + j * 3) % 16) as u8,
                    ((i + j) % 2) as u8,
                    ((i * 2 + j) % 2) as u8,
                    ((i ^ j) % 2) as u8,
                    ((i + 2 * j) % 9) as u8,
                    if i == j || i == 0 || j == 0 { 1 } else { 0 },
                );
                pair_codes.push(code);
            }
        }
        let goal: Vec<f32> = (0..cfg.goal_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actions: Vec<f32> = (0..n_act * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let valid_n = n_ent.saturating_sub(2).max(1);
        let actor_idx: Vec<i16> = (0..n_act)
            .map(|a| if a % 5 == 0 { -1 } else { (a % valid_n) as i16 })
            .collect();
        let target_idx: Vec<i16> = (0..n_act)
            .map(|a| {
                if a % 4 == 0 {
                    -1
                } else {
                    ((a * 3 + 1) % valid_n) as i16
                }
            })
            .collect();
        (entities, mask, pair_codes, goal, actions, actor_idx, target_idx)
    }

    /// Gives `CpuV4Net` non-zero FiLM weights too (on top of `deterministic_init`) so FiLM
    /// modulation is actively exercised in parity tests.
    fn make_v4_net_with_active_film(cfg: V4Config, seed: u64) -> CpuV4Net {
        let base = CpuV4Net::deterministic_init(cfg, seed).expect("init");
        let mut w = base.weights().to_vec();
        let layout = cfg.layout();
        if let Some(fl) = layout.film_proj {
            let mut rng = SplitMix64::new(seed ^ 0xF11A);
            for v in &mut w[fl.w_off..fl.w_off + fl.d_in * fl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.08;
            }
            for v in &mut w[fl.b_off..fl.b_off + fl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.04;
            }
        }
        CpuV4Net::from_weights(cfg, w).expect("from_weights")
    }

    #[test]
    fn v4_param_counts_and_pair_bias_spec() {
        let c192 = V4Config::tactical_192x3();
        let c256 = V4Config::tactical_256x2();
        c192.validate().expect("192x3 valid");
        c256.validate().expect("256x2 valid");

        let p192 = c192.param_count();
        let p256 = c256.param_count();
        eprintln!("[V4 params] tactical_192x3={p192} | tactical_256x2={p256}");

        // 192x3 ~1.57M (bias-free trunk), 256x2 ~1.82M.
        assert!((1_500_000..=1_750_000).contains(&p192), "192x3 params={p192}");
        assert!((1_750_000..=1_950_000).contains(&p256), "256x2 params={p256}");

        // Exhaustive pack/unpack round-trip across all 2304 joint codes.
        for code in 0..PAIR_JOINT_COUNT_TACTICAL as u32 {
            let fields = PairBiasSpec::unpack_pair_code(code);
            assert_eq!(PairBiasSpec::pack_pair_code_array(fields), code);
        }
    }

    #[test]
    fn v4_cbin_roundtrip_bit_exact_and_trunk_cache() {
        let mut cfg = V4Config::tactical_192x3();
        cfg.schema_hash = 0xDEAD_BEEF_CAFE_BABEu64;
        let net = make_v4_net_with_active_film(cfg, 1337);
        let path = std::env::temp_dir().join("cortex_core_test_v4_roundtrip.cbin");

        net.save_cbin_v4(&path).expect("save cbin v4");
        let hdr = read_cbin_v4_header(&path).expect("read v4 header");
        assert_eq!(hdr.version, CBIN_V4_VERSION);
        assert_eq!(hdr.config, cfg);
        assert_eq!(hdr.param_count as usize, net.param_count());
        assert_eq!(hdr.baked_lut_len as usize, net.baked_pair_lut().len());

        // Strict schema hash rejection.
        assert!(CpuV4Net::load_cbin_v4(&path, Some(cfg.schema_hash ^ 1)).is_err());

        // Bit-exact reload of weights & baked pair-bias LUT.
        let loaded = CpuV4Net::load_cbin_v4(&path, Some(cfg.schema_hash)).expect("load v4");
        assert_eq!(loaded.weights(), net.weights());
        assert_eq!(loaded.baked_pair_lut(), net.baked_pair_lut());

        // Verify TrunkCache ring buffer + lazy policy K/V caching.
        let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_v4_inputs(&cfg, 16, 16, 55);
        let mut scratch = CpuV4Scratch::for_config(&cfg, 16, 16, 4);

        let hit1 = loaded.forward_trunk_cached(100, 1, &ent, &mask, &pairs, &goal, &mut scratch);
        assert!(!hit1, "first lookup must miss");
        assert!(!scratch.active_kv_cached(), "policy K/V must stay lazy until queried");
        let v1 = loaded.forward_value(&mut scratch);
        assert!(!scratch.active_kv_cached(), "value-only eval must not compute policy K/V");

        let (p1, q1) = loaded.forward_policy_q(&acts, &a_idx, &t_idx, &mut scratch);
        let p1 = p1.to_vec();
        let q1 = q1.to_vec();
        assert!(scratch.active_kv_cached(), "policy/Q query must populate lazy K/V cache");

        // Second lookup on same state hash hits cache and preserves lazy K/V.
        let hit2 = loaded.forward_trunk_cached(100, 1, &ent, &mask, &pairs, &goal, &mut scratch);
        assert!(hit2, "repeat state hash must hit TrunkCache");
        assert!(scratch.active_kv_cached(), "cache hit must preserve lazy K/V");
        let v2 = loaded.forward_value(&mut scratch);
        let (p2, q2) = loaded.forward_policy_q(&acts, &a_idx, &t_idx, &mut scratch);
        assert_eq!(v1.value_unit, v2.value_unit);
        assert_eq!(p1.as_slice(), p2);
        assert_eq!(q1.as_slice(), q2);

        // Ring eviction after inserting 4 distinct newer hashes.
        for h in 200..204u64 {
            assert!(!loaded.forward_trunk_cached(h, 1, &ent, &mask, &pairs, &goal, &mut scratch));
        }
        assert!(!loaded.forward_trunk_cached(100, 1, &ent, &mask, &pairs, &goal, &mut scratch));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v4_simd_tiers_match_scalar_and_microbench() {
        use std::time::Instant;

        let tiers = v4_supported_tiers();
        let cfg = V4Config::tactical_192x3();
        let net_scalar = make_v4_net_with_active_film(cfg, 2026).with_tier(SimdTier::Scalar);

        let mut max_diff_all = 0.0f32;
        for &n_ent in &[16usize, 32usize] {
            let n_act = 16usize;
            let (ent, mask, pairs, goal, acts, a_idx, t_idx) =
                make_v4_inputs(&cfg, n_ent, n_act, 700 + n_ent as u64);

            let mut sc_ref = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
            net_scalar.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ref);
            let val_ref = net_scalar.forward_value(&mut sc_ref);
            let hl_ref = sc_ref.hl_logits().to_vec();
            let (pol_ref, q_ref) = net_scalar.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc_ref);
            let pol_ref = pol_ref.to_vec();
            let q_ref = q_ref.to_vec();

            for &tier in &tiers {
                if tier == SimdTier::Scalar {
                    continue;
                }
                let net_t = net_scalar.clone().with_tier(tier);
                let mut sc_t = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
                net_t.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_t);
                let val_t = net_t.forward_value(&mut sc_t);
                let hl_t = sc_t.hl_logits().to_vec();
                let (pol_t, q_t) = net_t.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc_t);

                let mut d = (val_t.value_unit - val_ref.value_unit).abs();
                for (a, b) in hl_t.iter().zip(hl_ref.iter()) {
                    d = d.max((a - b).abs());
                }
                for i in 0..cfg.aux_probs {
                    d = d.max((val_t.aux_probs[i] - val_ref.aux_probs[i]).abs());
                }
                for i in 0..cfg.aux_scalars {
                    d = d.max((val_t.aux_scalars[i] - val_ref.aux_scalars[i]).abs());
                }
                for (a, b) in pol_t.iter().zip(pol_ref.iter()) {
                    d = d.max((a - b).abs());
                }
                for (a, b) in q_t.iter().zip(q_ref.iter()) {
                    d = d.max((a - b).abs());
                }
                assert!(
                    d < 1e-4,
                    "V4 {tier:?} vs Scalar N={n_ent} max_abs_diff={d} >= 1e-4"
                );
                max_diff_all = max_diff_all.max(d);
            }
        }

        // Micro-benchmark on native active SIMD tier at N=16 and N=32.
        let net_native = make_v4_net_with_active_film(cfg, 2026);
        for &n_ent in &[16usize, 32usize] {
            let n_act = 16usize;
            let (ent, mask, pairs, goal, acts, a_idx, t_idx) =
                make_v4_inputs(&cfg, n_ent, n_act, 900 + n_ent as u64);
            let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
            let mut out_p = vec![0.0f32; n_act];
            let mut out_q = vec![0.0f32; n_act];

            // Warmup
            for _ in 0..3 {
                net_native.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                let _ = net_native.forward_value(&mut sc);
                net_native.forward_policy_q_into(
                    &acts, &a_idx, &t_idx, &mut sc, &mut out_p, &mut out_q,
                );
            }

            let iters = 20usize;
            let t0 = Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..iters {
                net_native.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                let v = net_native.forward_value(&mut sc);
                sink += v.value_unit;
            }
            let us_trunk = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                // Force fresh lazy K/V + policy/Q each iter by running on active trunk slot.
                net_native.forward_policy_q_into(
                    &acts, &a_idx, &t_idx, &mut sc, &mut out_p, &mut out_q,
                );
                sink += out_p[0] + out_q[0];
            }
            let us_policy = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert!(sink.is_finite());
            eprintln!(
                "[V4 CPU {:?} 192x3 N={n_ent} A={n_act}] trunk+val={us_trunk:.1} us | policy+Q(cached KV)={us_policy:.1} us | max_simd_diff={max_diff_all:.2e}",
                net_native.tier()
            );
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_burn_ndarray_matches_all_cpu_tiers_and_backprops() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let cfg = V4Config::tactical_192x3();
        let tiers = v4_supported_tiers();

        // Build model with active non-zero FiLM + non-zero pair_table + non-zero projections.
        let init_cpu = make_v4_net_with_active_film(cfg, 31415);
        let model = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(init_cpu.weights(), &device)
            .expect("load weights into Burn V4Model");

        // Verify Burn -> CpuV4Net export & in-place zero-alloc copy.
        let mut cpu_from_burn = model.to_cpu_v4();
        let mut flat_scratch = Vec::with_capacity(cfg.param_count());
        model.copy_weights_into_cpu_v4(&mut cpu_from_burn, &mut flat_scratch);
        assert_eq!(cpu_from_burn.weights(), init_cpu.weights());

        // Verify Burn save_cbin_v4 -> CpuV4Net::load_cbin_v4 roundtrip.
        let path = std::env::temp_dir().join("cortex_core_test_v4_burn_export.cbin");
        model.save_cbin_v4(&path).expect("burn save_cbin_v4");
        let cpu_reloaded = CpuV4Net::load_cbin_v4(&path, Some(cfg.schema_hash)).expect("load");
        assert_eq!(cpu_reloaded.weights(), init_cpu.weights());
        assert_eq!(cpu_reloaded.baked_pair_lut(), init_cpu.baked_pair_lut());
        let _ = std::fs::remove_file(&path);

        for &n_ent in &[16usize, 32usize] {
            let n_act = 16usize;
            let (ent, mask, pairs, goal, acts, a_idx, t_idx) =
                make_v4_inputs(&cfg, n_ent, n_act, 1000 + n_ent as u64);

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent.clone(), [1, n_ent, cfg.entity_dim]),
                &device,
            );
            let mask_t = Tensor::<B, 2>::from_data(
                TensorData::new(mask.clone(), [1, n_ent]),
                &device,
            );
            let pairs_i32: Vec<i32> = pairs.iter().map(|&c| c as i32).collect();
            let pairs_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(pairs_i32, [1, n_ent, n_ent]),
                &device,
            );
            let goal_t = Tensor::<B, 2>::from_data(
                TensorData::new(goal.clone(), [1, cfg.goal_dim]),
                &device,
            );
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(acts.clone(), [1, n_act, cfg.action_dim]),
                &device,
            );
            let a_idx_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(a_idx.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            );
            let t_idx_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(t_idx.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            );

            let out = model.forward(
                ent_t,
                mask_t,
                pairs_t,
                Some(goal_t),
                act_t,
                a_idx_t,
                t_idx_t,
            );
            let b_hl = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let b_val = hl_gauss_expectation(&b_hl);
            let b_aux_p: Vec<f32> = out
                .value
                .aux_prob_logits
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(sigmoid_f32)
                .collect();
            let b_aux_s = out
                .value
                .aux_scalars
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let b_pol = out
                .policy_q
                .policy_logits
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let b_q = out
                .policy_q
                .sibling_q
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();

            for &tier in &tiers {
                let cpu_t = cpu_from_burn.clone().with_tier(tier);
                let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
                cpu_t.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                let c_val = cpu_t.forward_value(&mut sc);
                let c_hl = sc.hl_logits().to_vec();
                let (c_pol, c_q) = cpu_t.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc);

                let mut max_d = (b_val - c_val.value_unit).abs();
                for (x, y) in b_hl.iter().zip(c_hl.iter()) {
                    max_d = max_d.max((x - y).abs());
                }
                for i in 0..cfg.aux_probs {
                    max_d = max_d.max((b_aux_p[i] - c_val.aux_probs[i]).abs());
                }
                for i in 0..cfg.aux_scalars {
                    max_d = max_d.max((b_aux_s[i] - c_val.aux_scalars[i]).abs());
                }
                for (x, y) in b_pol.iter().zip(c_pol.iter()) {
                    max_d = max_d.max((x - y).abs());
                }
                for (x, y) in b_q.iter().zip(c_q.iter()) {
                    max_d = max_d.max((x - y).abs());
                }
                eprintln!("[V4 parity Burn NdArray vs {tier:?} N={n_ent}] max_abs_diff={max_d:.2e}");
                assert!(
                    max_d < 1e-4,
                    "Burn NdArray vs {tier:?} N={n_ent} max_abs_diff={max_d} >= 1e-4"
                );
            }

            // Verify gradients flow cleanly through pair_table, FiLM, trunk, value, and policy/Q.
            if n_ent == 16 {
                let loss = out.value.hl_logits.sum()
                    + out.value.aux_prob_logits.unwrap().sum()
                    + out.value.aux_scalars.unwrap().sum()
                    + out.policy_q.policy_logits.sum()
                    + out.policy_q.sibling_q.sum();
                let grads = loss.backward();
                assert!(model.pair_table.grad(&grads).is_some(), "pair_table must receive grad");
                assert!(model.enc_linear.weight.grad(&grads).is_some(), "enc_linear grad");
                assert!(
                    model.film_proj.as_ref().unwrap().weight.grad(&grads).is_some(),
                    "film_proj grad"
                );
                assert!(model.actor_proj.weight.grad(&grads).is_some(), "actor_proj grad");
                assert!(model.target_proj.weight.grad(&grads).is_some(), "target_proj grad");
                assert!(model.pol_fc2.weight.grad(&grads).is_some(), "pol_fc2 grad");
            }
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_burn_edge_indices_parity_and_pair_table_finite_diff_grad() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::tensor::{Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        // Compact toy config for exact <1e-5 forward parity + central finite-difference grad check.
        let cfg = V4Config {
            entity_dim: 12,
            action_dim: 10,
            goal_dim: 6,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
            d_pol: 16,
            n_pol_heads: 2,
            pair_buckets: PAIR_BUCKETS_TACTICAL,
            hl_bins: 7,
            aux_probs: 2,
            aux_scalars: 2,
            schema_hash: 0,
            has_smolgen: false,
        };
        let init_cpu = make_v4_net_with_active_film(cfg, 424242);
        let model = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(init_cpu.weights(), &device)
            .expect("load toy weights");

        let b = 2usize;
        let n_ent = 5usize;
        let n_act = 6usize;
        let (e0, m0, mut p0, g0, ac0, _, _) = make_v4_inputs(&cfg, n_ent, n_act, 101);
        let (e1, m1, mut p1, g1, ac1, _, _) = make_v4_inputs(&cfg, n_ent, n_act, 202);
        // Exercise boundary/out-of-range pair codes (0, 2303, >2303 clamped to 2303).
        p0[0] = 0;
        p0[1] = (PAIR_JOINT_COUNT_TACTICAL - 1) as u32;
        p1[2] = (PAIR_JOINT_COUNT_TACTICAL + 17) as u32;
        // Exercise valid, -1, < -1, == N, and > N actor/target indices.
        let a_idx0: Vec<i16> = vec![0, -1, 2, n_ent as i16, -4, (n_ent + 5) as i16];
        let t_idx0: Vec<i16> = vec![-1, 1, n_ent as i16, 0, (n_ent + 3) as i16, -2];
        let a_idx1: Vec<i16> = vec![1, 2, -1, 0, n_ent as i16, 2];
        let t_idx1: Vec<i16> = vec![2, -3, 1, (n_ent + 1) as i16, 0, -1];

        let ent_b: Vec<f32> = e0.iter().chain(e1.iter()).copied().collect();
        let mask_b: Vec<f32> = m0.iter().chain(m1.iter()).copied().collect();
        let pair_b: Vec<i32> = p0.iter().chain(p1.iter()).map(|&c| c as i32).collect();
        let goal_b: Vec<f32> = g0.iter().chain(g1.iter()).copied().collect();
        let act_b: Vec<f32> = ac0.iter().chain(ac1.iter()).copied().collect();
        let a_idx_b: Vec<i32> = a_idx0.iter().chain(a_idx1.iter()).map(|&v| v as i32).collect();
        let t_idx_b: Vec<i32> = t_idx0.iter().chain(t_idx1.iter()).map(|&v| v as i32).collect();

        let run_fwd = |m: &V4Model<B>| {
            m.forward(
                Tensor::from_data(TensorData::new(ent_b.clone(), [b, n_ent, cfg.entity_dim]), &device),
                Tensor::from_data(TensorData::new(mask_b.clone(), [b, n_ent]), &device),
                Tensor::from_data(TensorData::new(pair_b.clone(), [b, n_ent, n_ent]), &device),
                Some(Tensor::from_data(TensorData::new(goal_b.clone(), [b, cfg.goal_dim]), &device)),
                Tensor::from_data(TensorData::new(act_b.clone(), [b, n_act, cfg.action_dim]), &device),
                Tensor::from_data(TensorData::new(a_idx_b.clone(), [b, n_act]), &device),
                Tensor::from_data(TensorData::new(t_idx_b.clone(), [b, n_act]), &device),
            )
        };

        // (a) Forward parity < 1e-5 vs CpuV4Net on every output including edge/OOB indices.
        let out = run_fwd(&model);
        let b_hl = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
        let b_pol = out.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap();
        let b_q = out.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap();

        let mut max_d = 0.0f32;
        let cpu_scalar = init_cpu.clone().with_tier(SimdTier::Scalar);
        let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
        for (bi, (e, m, p, g, ac, ai, ti)) in [
            (&e0, &m0, &p0, &g0, &ac0, &a_idx0, &t_idx0),
            (&e1, &m1, &p1, &g1, &ac1, &a_idx1, &t_idx1),
        ]
        .into_iter()
        .enumerate()
        {
            cpu_scalar.forward_trunk(e, m, p, g, &mut sc);
            let _ = cpu_scalar.forward_value(&mut sc);
            let c_hl = sc.hl_logits().to_vec();
            let (c_pol, c_q) = cpu_scalar.forward_policy_q(ac, ai, ti, &mut sc);
            for k in 0..cfg.hl_bins {
                max_d = max_d.max((b_hl[bi * cfg.hl_bins + k] - c_hl[k]).abs());
            }
            for k in 0..n_act {
                max_d = max_d.max((b_pol[bi * n_act + k] - c_pol[k]).abs());
                max_d = max_d.max((b_q[bi * n_act + k] - c_q[k]).abs());
            }
        }
        assert!(
            max_d < 1e-5,
            "Burn vs CpuV4Net edge-index parity drift {max_d:.3e} >= 1e-5"
        );

        // (b) Non-zero finite gradients on pair_table, actor_proj, target_proj, and trunk weights.
        let scalar_loss = |o: V4Output<B>| {
            (o.value.hl_logits.clone() * o.value.hl_logits).sum()
                + (o.policy_q.policy_logits.clone() * o.policy_q.policy_logits).sum()
                + (o.policy_q.sibling_q.clone() * o.policy_q.sibling_q).sum()
        };
        let loss = scalar_loss(out);
        let grads = loss.backward();

        let assert_grad_nz_finite = |name: &str, g: Vec<f32>| {
            assert!(g.iter().all(|v| v.is_finite()), "{name} grad has non-finite values");
            let max_abs = g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_abs > 1e-6, "{name} grad is unexpectedly zero (max_abs={max_abs})");
        };
        let pt_grad = model
            .pair_table
            .grad(&grads)
            .expect("pair_table grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_grad_nz_finite("pair_table", pt_grad.clone());
        assert_grad_nz_finite(
            "actor_proj",
            model.actor_proj.weight.grad(&grads).expect("actor_proj grad").into_data().to_vec::<f32>().unwrap(),
        );
        assert_grad_nz_finite(
            "target_proj",
            model.target_proj.weight.grad(&grads).expect("target_proj grad").into_data().to_vec::<f32>().unwrap(),
        );
        assert_grad_nz_finite(
            "enc_linear",
            model.enc_linear.weight.grad(&grads).expect("enc_linear grad").into_data().to_vec::<f32>().unwrap(),
        );
        assert_grad_nz_finite(
            "layer0.qkv",
            model.layers[0].qkv.weight.grad(&grads).expect("qkv grad").into_data().to_vec::<f32>().unwrap(),
        );
        assert_grad_nz_finite(
            "layer0.down",
            model.layers[0].down.weight.grad(&grads).expect("down grad").into_data().to_vec::<f32>().unwrap(),
        );

        // (c) Central finite-difference check across pair_table buckets (dist, los, lof, faction, elev, special).
        let layout = cfg.layout();
        let base_w = init_cpu.weights().to_vec();
        let eps = 1e-3f32;
        let eval_loss_at = |w: &[f32]| -> f32 {
            let m = model.load_weights_from_flat(w, &device).expect("reload");
            scalar_loss(run_fwd(&m)).into_data().to_vec::<f32>().unwrap()[0]
        };
        let mut max_grad_err = 0.0f32;
        for &lh_idx in &[0usize, 1, 3] {
            for &bucket in &[0usize, 5, 16, 17, 18, 19, 20, 21, 22, 26, 31] {
                let pt_idx = lh_idx * PAIR_BUCKETS_TACTICAL + bucket;
                let w_idx = layout.pair_table.off + pt_idx;
                let mut w_plus = base_w.clone();
                let mut w_minus = base_w.clone();
                w_plus[w_idx] += eps;
                w_minus[w_idx] -= eps;
                let num_g = (eval_loss_at(&w_plus) - eval_loss_at(&w_minus)) / (2.0 * eps);
                let ana_g = pt_grad[pt_idx];
                let err = (ana_g - num_g).abs();
                let tol = 2e-3 * (1.0 + num_g.abs());
                assert!(
                    err < tol,
                    "pair_table[{lh_idx},{bucket}] grad mismatch: analytic={ana_g} numeric={num_g} err={err}"
                );
                max_grad_err = max_grad_err.max(err);
            }
        }
        eprintln!(
            "[V4 Burn edge parity & grad check] max_fwd_diff={max_d:.2e} | max_pt_grad_err={max_grad_err:.2e}"
        );

        // (d) Also verify non-tactical pair_buckets != 32 path (forward parity + grad).
        let mut cfg_small_pb = cfg;
        cfg_small_pb.pair_buckets = 8;
        let cpu_pb8 = make_v4_net_with_active_film(cfg_small_pb, 9988);
        let model_pb8 = V4Model::<B>::new(cfg_small_pb, &device)
            .load_weights_from_flat(cpu_pb8.weights(), &device)
            .expect("load pb8");
        let p8_u32: Vec<u32> = (0..n_ent * n_ent).map(|k| (k % 10) as u32).collect();
        let p8_i32: Vec<i32> = p8_u32.iter().map(|&c| c as i32).collect();
        let out8 = model_pb8.forward(
            Tensor::from_data(TensorData::new(e0.clone(), [1, n_ent, cfg.entity_dim]), &device),
            Tensor::from_data(TensorData::new(m0.clone(), [1, n_ent]), &device),
            Tensor::from_data(TensorData::new(p8_i32, [1, n_ent, n_ent]), &device),
            Some(Tensor::from_data(TensorData::new(g0.clone(), [1, cfg.goal_dim]), &device)),
            Tensor::from_data(TensorData::new(ac0.clone(), [1, n_act, cfg.action_dim]), &device),
            Tensor::from_data(
                TensorData::new(a_idx0.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            ),
            Tensor::from_data(
                TensorData::new(t_idx0.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            ),
        );
        let b8_hl = out8.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
        let mut sc8 = CpuV4Scratch::for_config(&cfg_small_pb, n_ent, n_act, 2);
        cpu_pb8.forward_trunk(&e0, &m0, &p8_u32, &g0, &mut sc8);
        let _ = cpu_pb8.forward_value(&mut sc8);
        let d8 = b8_hl
            .iter()
            .zip(sc8.hl_logits().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(d8 < 1e-5, "pb=8 forward parity drift {d8:.3e} >= 1e-5");
        let g8 = scalar_loss(out8).backward();
        assert_grad_nz_finite(
            "pb8.pair_table",
            model_pb8.pair_table.grad(&g8).expect("pb8 grad").into_data().to_vec::<f32>().unwrap(),
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn v4_burn_cuda_matches_cpu_and_backprops() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        let cfg = V4Config::tactical_192x3();

        let init_cpu = make_v4_net_with_active_film(cfg, 5070);
        let model = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(init_cpu.weights(), &device)
            .expect("load weights into CUDA V4Model");

        let n_ent = 16usize;
        let n_act = 16usize;
        let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_v4_inputs(&cfg, n_ent, n_act, 5071);

        let ent_t = Tensor::<B, 3>::from_data(
            TensorData::new(ent.clone(), [1, n_ent, cfg.entity_dim]),
            &device,
        );
        let mask_t =
            Tensor::<B, 2>::from_data(TensorData::new(mask.clone(), [1, n_ent]), &device);
        let pairs_t = Tensor::<B, 3, Int>::from_data(
            TensorData::new(pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(), [1, n_ent, n_ent]),
            &device,
        );
        let goal_t =
            Tensor::<B, 2>::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device);
        let act_t = Tensor::<B, 3>::from_data(
            TensorData::new(acts.clone(), [1, n_act, cfg.action_dim]),
            &device,
        );
        let a_idx_t = Tensor::<B, 2, Int>::from_data(
            TensorData::new(a_idx.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
            &device,
        );
        let t_idx_t = Tensor::<B, 2, Int>::from_data(
            TensorData::new(t_idx.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
            &device,
        );

        let out = model.forward(
            ent_t,
            mask_t,
            pairs_t,
            Some(goal_t),
            act_t,
            a_idx_t,
            t_idx_t,
        );
        let b_hl = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
        let b_pol = out
            .policy_q
            .policy_logits
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let b_q = out
            .policy_q
            .sibling_q
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
        init_cpu.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
        let _ = init_cpu.forward_value(&mut sc);
        let c_hl = sc.hl_logits().to_vec();
        let (c_pol, c_q) = init_cpu.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc);

        let mut max_d = 0.0f32;
        for (x, y) in b_hl.iter().zip(c_hl.iter()) {
            max_d = max_d.max((x - y).abs());
        }
        for (x, y) in b_pol.iter().zip(c_pol.iter()) {
            max_d = max_d.max((x - y).abs());
        }
        for (x, y) in b_q.iter().zip(c_q.iter()) {
            max_d = max_d.max((x - y).abs());
        }
        eprintln!("[V4 parity Burn CUDA vs CpuV4Net N={n_ent}] max_abs_diff={max_d:.2e}");
        assert!(max_d < 1e-3, "CUDA vs CpuV4Net max_abs_diff={max_d} >= 1e-3");

        let loss = out.value.hl_logits.sum()
            + out.policy_q.policy_logits.sum()
            + out.policy_q.sibling_q.sum();
        let grads = loss.backward();
        assert!(model.pair_table.grad(&grads).is_some());
        assert!(model.enc_linear.weight.grad(&grads).is_some());
        assert!(model.pol_fc2.weight.grad(&grads).is_some());
    }

    // -----------------------------------------------------------------------
    // Wave-6A SIMD hyper-optimization tests:
    //   1. Packed FP32 [O/64, K, 64] AVX-512 GEMM parity vs Scalar
    //   2. Genuine 4x16 tiled AVX2+FMA GEMM parity vs Scalar (incl. odd N & O % 16 != 0)
    //   3. AVX-512 VNNI W8A8 parity vs Scalar W8A8 and vs FP32 CpuV4Net
    //   4. Ignored microbench across N=16, 32, 48, 64
    // -----------------------------------------------------------------------

    #[test]
    fn wave6_packed_avx512_and_avx2_4x16_gemm_parity() {
        let tiers = v4_supported_tiers();
        let mut rng = SplitMix64::new(0x5741_5645_3641);

        let mut max_avx512_packed = 0.0f32;
        let mut max_avx2_tiled = 0.0f32;
        let mut max_avx2_packed = 0.0f32;

        let n_cases = [1usize, 3, 4, 16, 32];
        let o_cases = [1usize, 7, 13, 16, 17, 25, 48, 61, 64, 65, 192];
        let k_cases = [1usize, 15, 64, 128];

        for &k in &k_cases {
            for &o in &o_cases {
                let w: Vec<f32> = (0..k * o)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.25)
                    .collect();
                let b: Vec<f32> = (0..o)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
                    .collect();
                let w_packed = simd::pack_matrix_o64(&w, k, o);

                for &n in &n_cases {
                    let x: Vec<f32> = (0..n * k)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect();

                    let mut ref_out = vec![0.0f32; n * o];
                    simd::gemm_tiled_pad16(SimdTier::Scalar, n, k, o, &x, &w, &b, &mut ref_out);

                    // Scalar packed64 must be bit-exact vs Scalar row-major.
                    let mut sc_packed = vec![0.0f32; n * o];
                    simd::gemm_packed64(
                        SimdTier::Scalar,
                        n,
                        k,
                        o,
                        &x,
                        w_packed.as_slice(),
                        &b,
                        &mut sc_packed,
                    );
                    assert_eq!(
                        sc_packed, ref_out,
                        "Scalar packed64 mismatch for N={n} K={k} O={o}"
                    );

                    for &tier in &tiers {
                        if tier == SimdTier::Scalar {
                            continue;
                        }
                        let mut out_tiled = vec![0.0f32; n * o];
                        simd::gemm_tiled_pad16(tier, n, k, o, &x, &w, &b, &mut out_tiled);
                        let d_tiled = out_tiled
                            .iter()
                            .zip(ref_out.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            d_tiled < 1e-5,
                            "{tier:?} gemm_tiled_pad16 drift {d_tiled:.3e} >= 1e-5 (N={n} K={k} O={o})"
                        );

                        let mut out_packed = vec![0.0f32; n * o];
                        simd::gemm_packed64(
                            tier,
                            n,
                            k,
                            o,
                            &x,
                            w_packed.as_slice(),
                            &b,
                            &mut out_packed,
                        );
                        let d_packed = out_packed
                            .iter()
                            .zip(ref_out.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            d_packed < 1e-5,
                            "{tier:?} gemm_packed64 drift {d_packed:.3e} >= 1e-5 (N={n} K={k} O={o})"
                        );

                        match tier {
                            SimdTier::Avx512 => max_avx512_packed = max_avx512_packed.max(d_packed),
                            SimdTier::Avx2 => {
                                max_avx2_tiled = max_avx2_tiled.max(d_tiled);
                                max_avx2_packed = max_avx2_packed.max(d_packed);
                            }
                            SimdTier::Scalar => {}
                        }
                    }
                }
            }
        }

        // Also test full CpuV4Net (192x3) parity across AVX-512 packed & AVX2 4x16 vs Scalar.
        let cfg = V4Config::tactical_192x3();
        let net_ref = make_v4_net_with_active_film(cfg, 0x00CA_FE6A).with_tier(SimdTier::Scalar);
        let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_v4_inputs(&cfg, 32, 16, 777);
        let mut sc_ref = CpuV4Scratch::for_config(&cfg, 32, 16, 2);
        net_ref.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ref);
        let v_ref = net_ref.forward_value(&mut sc_ref);
        let (p_ref, q_ref) = net_ref.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc_ref);
        let (p_ref, q_ref) = (p_ref.to_vec(), q_ref.to_vec());

        let mut net_avx512_diff = 0.0f32;
        let mut net_avx2_diff = 0.0f32;
        for &tier in &tiers {
            if tier == SimdTier::Scalar {
                continue;
            }
            let net_t = net_ref.clone().with_tier(tier);
            let mut sc = CpuV4Scratch::for_config(&cfg, 32, 16, 2);
            net_t.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
            let v_t = net_t.forward_value(&mut sc);
            let (p_t, q_t) = net_t.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc);
            let mut d = (v_t.value_unit - v_ref.value_unit).abs();
            for (a, b) in p_t.iter().zip(p_ref.iter()) {
                d = d.max((a - b).abs());
            }
            for (a, b) in q_t.iter().zip(q_ref.iter()) {
                d = d.max((a - b).abs());
            }
            assert!(d < 1e-5, "CpuV4Net {tier:?} vs Scalar drift {d:.3e} >= 1e-5");
            match tier {
                SimdTier::Avx512 => net_avx512_diff = d,
                SimdTier::Avx2 => net_avx2_diff = d,
                SimdTier::Scalar => {}
            }
        }
        eprintln!(
            "[Wave6A GEMM parity] avx512_packed={max_avx512_packed:.2e} avx2_tiled={max_avx2_tiled:.2e} avx2_packed={max_avx2_packed:.2e} | CpuV4Net avx512={net_avx512_diff:.2e} avx2={net_avx2_diff:.2e}"
        );
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let denom = (na * nb).sqrt();
        if denom > 1e-12 {
            (dot / denom) as f32
        } else {
            1.0
        }
    }

    fn spearman_rank_corr(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        if n < 2 {
            return 1.0;
        }
        let ranks = |vals: &[f32]| -> Vec<f64> {
            let mut idx: Vec<usize> = (0..vals.len()).collect();
            idx.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
            let mut r = vec![0.0f64; vals.len()];
            for (pos, &i) in idx.iter().enumerate() {
                r[i] = pos as f64;
            }
            r
        };
        let ra = ranks(a);
        let rb = ranks(b);
        let mean = (n as f64 - 1.0) * 0.5;
        let mut num = 0.0f64;
        let mut da = 0.0f64;
        let mut db = 0.0f64;
        for i in 0..n {
            let xa = ra[i] - mean;
            let xb = rb[i] - mean;
            num += xa * xb;
            da += xa * xa;
            db += xb * xb;
        }
        let denom = (da * db).sqrt();
        if denom > 1e-12 {
            (num / denom) as f32
        } else {
            1.0
        }
    }

    fn argmax_idx(xs: &[f32]) -> usize {
        xs.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Creates a realistic trained-like `CpuV4Net` with structured low-rank + smooth weights
    /// (stronger directional signal than pure isotropic noise, resembling converged tactical nets).
    fn make_realistic_v4_net(cfg: V4Config, seed: u64) -> CpuV4Net {
        let base = make_v4_net_with_active_film(cfg, seed);
        let mut w = base.weights().to_vec();
        let layout = cfg.layout();
        let mut rng = SplitMix64::new(seed ^ 0xA11C_E5ED);

        let add_low_rank = |w: &mut [f32], off: usize, d_in: usize, d_out: usize, rng: &mut SplitMix64| {
            let rank = 6usize;
            let u: Vec<f32> = (0..d_in * rank)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.25)
                .collect();
            let v: Vec<f32> = (0..rank * d_out)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.25)
                .collect();
            let scale = 1.0 / (d_in as f32).sqrt();
            for i in 0..d_in {
                for j in 0..d_out {
                    let mut s = 0.0f32;
                    for r in 0..rank {
                        s += u[i * rank + r] * v[r * d_out + j];
                    }
                    w[off + i * d_out + j] = w[off + i * d_out + j] * 0.6 + s * scale * 2.2;
                }
            }
        };

        for l in &layout.layers {
            add_low_rank(&mut w, l.qkv.w_off, l.qkv.d_in, l.qkv.d_out, &mut rng);
            add_low_rank(&mut w, l.o_proj.w_off, l.o_proj.d_in, l.o_proj.d_out, &mut rng);
            add_low_rank(&mut w, l.gate_up.w_off, l.gate_up.d_in, l.gate_up.d_out, &mut rng);
            add_low_rank(&mut w, l.down.w_off, l.down.d_in, l.down.d_out, &mut rng);
        }
        // Give policy/Q and value heads clear decisiveness like trained checkpoints.
        for v in &mut w[layout.val_fc2.w_off..layout.val_fc2.w_off + layout.val_fc2.d_in * layout.val_fc2.d_out] {
            *v *= 2.5;
        }
        for v in &mut w[layout.pol_fc2.w_off..layout.pol_fc2.w_off + layout.pol_fc2.d_in * layout.pol_fc2.d_out] {
            *v *= 3.0;
        }
        CpuV4Net::from_weights(cfg, w).expect("realistic from_weights")
    }

    #[test]
    fn wave6_v4_vnni_parity_random_and_realistic() {
        let cfg = V4Config::tactical_192x3();

        // 0. Direct W8A8 micro-kernel parity (AVX-512 VNNI vs Scalar W8A8) across odd N/K/O
        //    and edge cases (negative weights, >127 u8 activations, constant token rows).
        if has_avx512_vnni() {
            let mut rng = SplitMix64::new(0x766E_6E69_0001);
            let mut max_raw_diff = 0.0f32;
            for &k in &[1usize, 15, 64] {
                for &o in &[7usize, 16, 17, 64, 65] {
                    let w: Vec<f32> = (0..k * o)
                        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                        .collect();
                    let w_q = v4_vnni::PackedI8Matrix::from_f32(&w, k, o);
                    let k_pad4 = k.div_ceil(4) * 4;
                    for &n in &[1usize, 3, 4, 16, 32] {
                        let mut x: Vec<f32> = (0..n * k)
                            .map(|_| rng.next_f32() * 4.0 - 2.0)
                            .collect();
                        if n >= 3 {
                            // Constant non-zero row to exercise zero-range activation path.
                            for v in &mut x[k..2 * k] {
                                *v = 0.75;
                            }
                        }
                        let (mut u8_a, mut sc_a, mut mn_a, mut out_a) = (
                            vec![0u8; n * k_pad4],
                            vec![0.0f32; n],
                            vec![0.0f32; n],
                            vec![0.0f32; n * o],
                        );
                        let (mut u8_s, mut sc_s, mut mn_s, mut out_s) = (
                            vec![0u8; n * k_pad4],
                            vec![0.0f32; n],
                            vec![0.0f32; n],
                            vec![0.0f32; n * o],
                        );
                        v4_vnni::quantize_activations_u7(
                            VnniBackend::Avx512Vnni,
                            n,
                            k,
                            &x,
                            &mut u8_a,
                            &mut sc_a,
                            &mut mn_a,
                        );
                        v4_vnni::quantize_activations_u7(
                            VnniBackend::Scalar,
                            n,
                            k,
                            &x,
                            &mut u8_s,
                            &mut sc_s,
                            &mut mn_s,
                        );
                        assert_eq!(u8_a, u8_s, "u7 quant mismatch N={n} K={k}");
                        v4_vnni::gemm_w8u7(
                            VnniBackend::Avx512Vnni,
                            n,
                            &w_q,
                            &u8_a,
                            &sc_a,
                            &mn_a,
                            None,
                            &mut out_a,
                        );
                        v4_vnni::gemm_w8u7(
                            VnniBackend::Scalar,
                            n,
                            &w_q,
                            &u8_s,
                            &sc_s,
                            &mn_s,
                            None,
                            &mut out_s,
                        );
                        for (a, b) in out_a.iter().zip(out_s.iter()) {
                            let d = (a - b).abs();
                            assert!(
                                d < 1e-5,
                                "raw VNNI vs Scalar W8A8 drift {d:.3e} >= 1e-5 (N={n} K={k} O={o})"
                            );
                            max_raw_diff = max_raw_diff.max(d);
                        }
                    }
                }
            }
            eprintln!("[Wave6A raw VNNI vs Scalar W8A8] max_diff={max_raw_diff:.2e}");
        }

        // 1. Verify AVX-512 VNNI backend matches Scalar W8A8 backend bit-exact / < 1e-5
        //    (keeping the same FP32 tier so pre-quant activations don't cross a .5 u8 boundary).
        let fp32_rand = make_v4_net_with_active_film(cfg, 202606);
        let vnni_active = CpuV4VnniNet::from_cpu_v4(fp32_rand.clone());
        let vnni_scalar = vnni_active.clone().with_backend(VnniBackend::Scalar);

        let (ent0, mask0, pairs0, goal0, acts0, ai0, ti0) = make_v4_inputs(&cfg, 32, 16, 404);
        let mut sc_a = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);
        let mut sc_s = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);
        vnni_active.forward_trunk(&ent0, &mask0, &pairs0, &goal0, &mut sc_a);
        let va = vnni_active.forward_value(&mut sc_a);
        let (pa, qa) = vnni_active.forward_policy_q(&acts0, &ai0, &ti0, &mut sc_a);

        vnni_scalar.forward_trunk(&ent0, &mask0, &pairs0, &goal0, &mut sc_s);
        let vs = vnni_scalar.forward_value(&mut sc_s);
        let (ps, qs) = vnni_scalar.forward_policy_q(&acts0, &ai0, &ti0, &mut sc_s);

        let mut backend_diff = (va.value_unit - vs.value_unit).abs();
        for (x, y) in pa.iter().zip(ps.iter()) {
            backend_diff = backend_diff.max((x - y).abs());
        }
        for (x, y) in qa.iter().zip(qs.iter()) {
            backend_diff = backend_diff.max((x - y).abs());
        }
        assert!(
            backend_diff < 1e-4,
            "VNNI {:?} vs Scalar W8A8 drift {backend_diff:.3e} >= 1e-4",
            vnni_active.backend()
        );

        // 2. Measure W8A8 VNNI vs FP32 CpuV4Net accuracy on random AND realistic weights.
        let fp32_real = make_realistic_v4_net(cfg, 202607);
        for (label, fp32_net) in [("random", &fp32_rand), ("realistic", &fp32_real)] {
            let vnni_net = CpuV4VnniNet::from_cpu_v4(fp32_net.clone());
            let mut sc_fp = CpuV4Scratch::for_config(&cfg, 32, 24, 2);
            let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, 32, 24, 2);

            let n_samples = 16usize;
            let mut val_abs_err_sum = 0.0f64;
            let mut pol_cos_sum = 0.0f64;
            let mut pol_top1_ok = 0usize;
            let mut q_spear_sum = 0.0f64;
            let mut q_top1_ok = 0usize;

            for s in 0..n_samples {
                let n_ent = if s % 2 == 0 { 16 } else { 32 };
                let n_act = 24usize;
                let (ent, mask, pairs, goal, acts, ai, ti) =
                    make_v4_inputs(&cfg, n_ent, n_act, 8000 + s as u64);

                fp32_net.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_fp);
                let v_fp = fp32_net.forward_value(&mut sc_fp);
                let (p_fp, q_fp) = fp32_net.forward_policy_q(&acts, &ai, &ti, &mut sc_fp);
                let (p_fp, q_fp) = (p_fp.to_vec(), q_fp.to_vec());

                vnni_net.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_vn);
                let v_vn = vnni_net.forward_value(&mut sc_vn);
                let (p_vn, q_vn) = vnni_net.forward_policy_q(&acts, &ai, &ti, &mut sc_vn);

                val_abs_err_sum += (v_fp.value_unit - v_vn.value_unit).abs() as f64;
                pol_cos_sum += cosine_similarity(&p_fp, p_vn) as f64;
                if argmax_idx(&p_fp) == argmax_idx(p_vn) {
                    pol_top1_ok += 1;
                }
                q_spear_sum += spearman_rank_corr(&q_fp, q_vn) as f64;
                if argmax_idx(&q_fp) == argmax_idx(q_vn) {
                    q_top1_ok += 1;
                }
            }

            let val_mae = val_abs_err_sum / n_samples as f64;
            let pol_cos = pol_cos_sum / n_samples as f64;
            let pol_top1 = pol_top1_ok as f64 / n_samples as f64;
            let q_spear = q_spear_sum / n_samples as f64;
            let q_top1 = q_top1_ok as f64 / n_samples as f64;

            eprintln!(
                "[Wave6A VNNI ({:?}) vs FP32 | {label}] backend_diff={backend_diff:.2e} | val_MAE={val_mae:.5} | pol_cos={pol_cos:.5} pol_top1={pol_top1_ok}/{n_samples} ({:.1}%) | q_spearman={q_spear:.5} q_top1={q_top1_ok}/{n_samples} ({:.1}%)",
                vnni_net.backend(),
                pol_top1 * 100.0,
                q_top1 * 100.0
            );
            assert!(val_mae < 0.03, "{label}: VNNI value MAE too high: {val_mae}");
            assert!(pol_cos > 0.99, "{label}: VNNI policy cosine too low: {pol_cos}");
            assert!(q_spear > 0.97, "{label}: VNNI Q spearman too low: {q_spear}");
        }
    }

    #[ignore = "Run on idle CPU: cargo test -p cortex-nn --release -- --ignored v4_wave6_simd_bench --nocapture"]
    #[test]
    fn v4_wave6_simd_bench() {
        use std::time::Instant;

        let cfg = V4Config::tactical_192x3();
        let base = make_v4_net_with_active_film(cfg, 202606);
        let net_scalar = base.clone().with_tier(SimdTier::Scalar);
        let net_avx2 = base.clone().with_tier(SimdTier::Avx2);
        let net_avx512 = base.clone().with_tier(SimdTier::Avx512);
        let net_vnni = CpuV4VnniNet::from_cpu_v4(base);

        let tiers = v4_supported_tiers();
        let has_avx2 = tiers.contains(&SimdTier::Avx2);
        let has_avx512 = tiers.contains(&SimdTier::Avx512);
        let has_vnni = has_avx512_vnni();

        for &n_ent in &[16usize, 32, 48, 64] {
            let n_act = 16usize;
            let (ent, mask, pairs, goal, acts, ai, ti) =
                make_v4_inputs(&cfg, n_ent, n_act, 1200 + n_ent as u64);
            let mut out_p = vec![0.0f32; n_act];
            let mut out_q = vec![0.0f32; n_act];

            let mut bench_fp32 = |net: &CpuV4Net, iters: usize| -> f64 {
                let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
                for _ in 0..5 {
                    net.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                    let _ = net.forward_value(&mut sc);
                    net.forward_policy_q_into(&acts, &ai, &ti, &mut sc, &mut out_p, &mut out_q);
                }
                let t0 = Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..iters {
                    net.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                    let v = net.forward_value(&mut sc);
                    net.forward_policy_q_into(&acts, &ai, &ti, &mut sc, &mut out_p, &mut out_q);
                    sink += v.value_unit + out_p[0] + out_q[0];
                }
                assert!(sink.is_finite());
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };

            let iters = if n_ent <= 32 { 200 } else { 100 };
            let us_scalar = bench_fp32(&net_scalar, 20);
            let us_avx2 = if has_avx2 {
                bench_fp32(&net_avx2, iters)
            } else {
                f64::NAN
            };
            let us_avx512 = if has_avx512 {
                bench_fp32(&net_avx512, iters)
            } else {
                f64::NAN
            };
            let us_vnni = if has_vnni {
                let mut sc = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
                for _ in 0..5 {
                    net_vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                    let _ = net_vnni.forward_value(&mut sc);
                    net_vnni.forward_policy_q_into(
                        &acts, &ai, &ti, &mut sc, &mut out_p, &mut out_q,
                    );
                }
                let t0 = Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..iters {
                    net_vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
                    let v = net_vnni.forward_value(&mut sc);
                    net_vnni.forward_policy_q_into(
                        &acts, &ai, &ti, &mut sc, &mut out_p, &mut out_q,
                    );
                    sink += v.value_unit + out_p[0] + out_q[0];
                }
                assert!(sink.is_finite());
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            } else {
                f64::NAN
            };

            eprintln!(
                "[v4_wave6_simd_bench N={n_ent:2} A={n_act}] Scalar={us_scalar:8.1} us | AVX2_4x16={us_avx2:7.1} us | AVX512_packed={us_avx512:7.1} us | AVX512_VNNI={us_vnni:7.1} us"
            );
        }
    }

    #[test]
    fn v4_wave11_simd_kernels_and_edge_cases() {
        let tiers = v4_supported_tiers();
        let mut rng = SplitMix64::new(0x11_C0DE);

        // 1. silu_inplace on non-multiple-of-16/8 lengths + accuracy (< 1e-6).
        for &len in &[1usize, 7, 13, 19, 37] {
            let input: Vec<f32> = (0..len)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 20.0)
                .collect();
            let mut ref_out = input.clone();
            simd::silu_inplace(SimdTier::Scalar, &mut ref_out);
            assert!(ref_out.iter().all(|v| v.is_finite()));
            for &tier in &tiers {
                if tier == SimdTier::Scalar {
                    continue;
                }
                let mut got = input.clone();
                simd::silu_inplace(tier, &mut got);
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "silu_inplace {tier:?} len={len} produced non-finite output"
                );
                let max_err = got
                    .iter()
                    .zip(ref_out.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-6,
                    "silu_inplace {tier:?} len={len} max_err={max_err} >= 1e-6"
                );
            }
        }

        // 2. dot2_f32 & rms_norm_inplace parity vs Scalar (< 1e-6).
        for &len in &[16usize, 48, 128, 192] {
            let x: Vec<f32> = (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let w0: Vec<f32> = (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let w1: Vec<f32> = (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let (r0, r1) = simd::dot2_f32(SimdTier::Scalar, &x, &w0, &w1);
            assert!(r0.is_finite() && r1.is_finite());
            let mut rn_ref = x.clone();
            simd::rms_norm_inplace(SimdTier::Scalar, &mut rn_ref, &w0, 1e-6);
            assert!(rn_ref.iter().all(|v| v.is_finite()));

            for &tier in &tiers {
                if tier == SimdTier::Scalar {
                    continue;
                }
                let (g0, g1) = simd::dot2_f32(tier, &x, &w0, &w1);
                assert!(g0.is_finite() && g1.is_finite());
                assert!((g0 - r0).abs() < 1e-5 && (g1 - r1).abs() < 1e-5);
                let mut rn = x.clone();
                simd::rms_norm_inplace(tier, &mut rn, &w0, 1e-6);
                assert!(rn.iter().all(|v| v.is_finite()));
                let err = rn
                    .iter()
                    .zip(rn_ref.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-6, "rms_norm_inplace {tier:?} len={len} err={err}");
            }
        }

        // 3. Odd entity/action counts, non-32 head_dim (12 & 16), Smolgen, and all-masked keys.
        let mut cfg_hd12 = V4Config::for_domain(32, 24, 8, 16, 48, 2, 4, 96, 48);
        cfg_hd12.n_pol_heads = 4; // pol_head_dim = 12
        let cfg_smol = V4Config::student_96x2().with_smolgen(true);
        let cfg_hd16 = V4Config::for_domain(32, 24, 8, 32, 64, 2, 4, 128, 64);

        let configs: Vec<(&str, CpuV4Net)> = vec![
            (
                "hd12_static",
                make_v4_net_with_active_film(cfg_hd12, 1101),
            ),
            (
                "hd16_static",
                make_v4_net_with_active_film(cfg_hd16, 1102),
            ),
            (
                "hd32_smolgen",
                make_v4_net_with_active_smolgen(cfg_smol, 1103),
            ),
        ];

        for (label, base) in &configs {
            let cfg = *base.config();
            let net_ref = base.clone().with_tier(SimdTier::Scalar);
            for &(n_ent, n_act, all_masked) in &[
                (1usize, 1usize, false),
                (5, 3, false),
                (17, 7, false),
                (33, 13, false),
                (10, 5, true),
            ] {
                let (ent, mut mask, pairs, goal, acts, ai, ti) =
                    make_v4_inputs(&cfg, n_ent, n_act, 1150 + n_ent as u64);
                if all_masked {
                    mask.fill(0.0);
                }
                let mut sc_ref = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
                net_ref.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ref);
                let v_ref = net_ref.forward_value(&mut sc_ref);
                let (p_ref, q_ref) = net_ref.forward_policy_q(&acts, &ai, &ti, &mut sc_ref);
                let p_ref = p_ref.to_vec();
                let q_ref = q_ref.to_vec();
                assert!(v_ref.value_unit.is_finite());
                assert!(p_ref.iter().all(|v| v.is_finite()) && q_ref.iter().all(|v| v.is_finite()));

                for &tier in &tiers {
                    if tier == SimdTier::Scalar {
                        continue;
                    }
                    let net_t = base.clone().with_tier(tier);
                    let mut sc_t = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
                    net_t.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_t);
                    let v_t = net_t.forward_value(&mut sc_t);
                    let (p_t, q_t) = net_t.forward_policy_q(&acts, &ai, &ti, &mut sc_t);
                    assert!(
                        v_t.value_unit.is_finite()
                            && p_t.iter().all(|v| v.is_finite())
                            && q_t.iter().all(|v| v.is_finite()),
                        "Wave11 {label} {tier:?} N={n_ent} A={n_act} masked={all_masked}: non-finite output"
                    );

                    let mut max_d = (v_t.value_unit - v_ref.value_unit).abs();
                    for (a, b) in p_t.iter().zip(p_ref.iter()) {
                        max_d = max_d.max((a - b).abs());
                    }
                    for (a, b) in q_t.iter().zip(q_ref.iter()) {
                        max_d = max_d.max((a - b).abs());
                    }
                    assert!(
                        max_d < 1e-5,
                        "Wave11 {label} {tier:?} N={n_ent} A={n_act} masked={all_masked}: max_diff={max_d}"
                    );
                }
            }
        }

        // 4. VNNI bit-exactness across VnniBackends with same fp32_tier on odd sizes.
        let vnni_base = CpuV4VnniNet::from_cpu_v4(configs[2].1.clone());
        let cfg = *vnni_base.config();
        let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, 17, 7, 1199);
        let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
        let mut sc_s = CpuV4VnniScratch::for_config(&cfg, 17, 7, 2);
        vnni_scalar.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_s);
        let vs = vnni_scalar.forward_value(&mut sc_s);
        let (ps, qs) = vnni_scalar.forward_policy_q(&acts, &ai, &ti, &mut sc_s);
        let ps = ps.to_vec();
        let qs = qs.to_vec();
        assert!(
            vs.value_unit.is_finite()
                && ps.iter().all(|v| v.is_finite())
                && qs.iter().all(|v| v.is_finite())
        );

        let mut sc_a = CpuV4VnniScratch::for_config(&cfg, 17, 7, 2);
        vnni_base.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_a);
        let va = vnni_base.forward_value(&mut sc_a);
        let (pa, qa) = vnni_base.forward_policy_q(&acts, &ai, &ti, &mut sc_a);
        assert_eq!(va.value_unit.to_bits(), vs.value_unit.to_bits());
        for (a, b) in pa.iter().zip(ps.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in qa.iter().zip(qs.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 5. Numerical & edge-case regressions on Scalar, AVX2, and AVX-512:
        //    (a) mask=[1.0, 0.0] with V=[0.0, 1e38] -> exact 0.0 (exact exp underflow)
        //    (b) equal logits with V=2e38 -> finite 2e38 (pre-P*V probability normalization)
        //    (c) NaN score/input -> NaN output (single-chunk and multi-chunk N_k=20)
        //    (d) n_keys == 0 && n_queries > 0 zeros ctx_batch
        for &tier in &tiers {
            // (a) Masked key with V=1e38 must contribute exact 0.0 (both hd=16 and hd=32).
            for &hd in &[16usize, 32] {
                let n_q = 5usize; // exercises 4-query tile + 1-query tail
                let n_k = 2usize;
                let n_h = 2usize;
                let d = n_h * hd;
                let n_pad16 = n_k.div_ceil(16) * 16;
                let q_batch = vec![0.0f32; n_q * d];
                let k = vec![0.0f32; n_k * d];
                let mut v = vec![0.0f32; n_k * d];
                v[d..2 * d].fill(1e38f32);
                let mask = [1.0f32, 0.0f32];
                let mut mb = vec![0.0f32; n_pad16];
                let mut kt = vec![0.0f32; hd * n_pad16];
                let mut vh = vec![0.0f32; n_k * hd];
                let mut probs = vec![0.0f32; 4 * n_pad16];
                let mut ctx = vec![-1.0f32; n_q * d];
                simd::attend_shared_kv_batch(
                    tier, n_q, n_k, n_h, hd, &q_batch, &k, &v, &mask, &mut mb, &mut kt, &mut vh,
                    &mut probs, &mut ctx,
                );
                assert!(
                    ctx.iter().all(|&x| x == 0.0),
                    "{tier:?} hd={hd} masked V=1e38 leaked non-zero value: {:?}",
                    &ctx[..d.min(8)]
                );

                // Also verify self_attend_v4 for masked V=1e38.
                let mut qkv = vec![0.0f32; n_k * 3 * d];
                for c in 0..d {
                    qkv[3 * d + 2 * d + c] = 1e38f32;
                }
                let pair_codes = vec![0u32; n_k * n_k];
                let lut = vec![0.0f32; n_h];
                let mut mb_sa = vec![-1e9f32; n_pad16];
                mb_sa[0] = 0.0;
                let mut out_sa = vec![-1.0f32; n_k * d];
                simd::self_attend_v4(
                    tier, n_k, n_h, hd, &qkv, &pair_codes, &lut, None, 1, &mb_sa, &mut kt,
                    &mut vh, &mut probs, &mut out_sa,
                );
                assert!(
                    out_sa.iter().all(|&x| x == 0.0),
                    "{tier:?} hd={hd} self_attend_v4 masked V=1e38 leaked non-zero"
                );
            }

            // (b) Equal logits with V=2e38 must remain finite 2e38 (not overflow to +inf).
            for &hd in &[16usize, 32] {
                let n_q = 5usize;
                let n_k = 2usize;
                let n_h = 2usize;
                let d = n_h * hd;
                let n_pad16 = n_k.div_ceil(16) * 16;
                let q_batch = vec![0.0f32; n_q * d];
                let k = vec![0.0f32; n_k * d];
                let v = vec![2.0e38f32; n_k * d];
                let mask = [1.0f32, 1.0f32];
                let mut mb = vec![0.0f32; n_pad16];
                let mut kt = vec![0.0f32; hd * n_pad16];
                let mut vh = vec![0.0f32; n_k * hd];
                let mut probs = vec![0.0f32; 4 * n_pad16];
                let mut ctx = vec![0.0f32; n_q * d];
                simd::attend_shared_kv_batch(
                    tier, n_q, n_k, n_h, hd, &q_batch, &k, &v, &mask, &mut mb, &mut kt, &mut vh,
                    &mut probs, &mut ctx,
                );
                assert!(
                    ctx.iter().all(|&x| x.is_finite() && (x - 2.0e38f32).abs() <= 1.0e32f32),
                    "{tier:?} hd={hd} equal-logit V=2e38 overflowed or drifted: {:?}",
                    &ctx[..d.min(8)]
                );
            }

            // (c) NaN score/input must propagate NaN output (both N_k=2 and multi-chunk N_k=20).
            for &n_k in &[2usize, 20] {
                let n_q = 5usize;
                let n_h = 1usize;
                let hd = 32usize;
                let d = n_h * hd;
                let n_pad16 = n_k.div_ceil(16) * 16;
                let q_batch = vec![1.0f32; n_q * d];
                let mut k = vec![0.0f32; n_k * d];
                k[0] = f32::NAN; // NaN in first chunk; subsequent chunks are finite 0.0
                let v = vec![1.0f32; n_k * d];
                let mask = vec![1.0f32; n_k];
                let mut mb = vec![0.0f32; n_pad16];
                let mut kt = vec![0.0f32; hd * n_pad16];
                let mut vh = vec![0.0f32; n_k * hd];
                let mut probs = vec![0.0f32; 4 * n_pad16];
                let mut ctx = vec![0.0f32; n_q * d];
                simd::attend_shared_kv_batch(
                    tier, n_q, n_k, n_h, hd, &q_batch, &k, &v, &mask, &mut mb, &mut kt, &mut vh,
                    &mut probs, &mut ctx,
                );
                assert!(
                    ctx.iter().all(|x| x.is_nan()),
                    "{tier:?} n_k={n_k} attend_shared_kv_batch swallowed NaN: {:?}",
                    &ctx[..4]
                );

                let mut qkv = vec![0.0f32; n_k * 3 * d];
                qkv[0] = f32::NAN; // query 0 has NaN; others finite
                let pair_codes = vec![0u32; n_k * n_k];
                let lut = vec![0.0f32; n_h];
                let mut mb_sa = vec![-1e9f32; n_pad16];
                mb_sa[..n_k].fill(0.0);
                let mut out_sa = vec![0.0f32; n_k * d];
                simd::self_attend_v4(
                    tier, n_k, n_h, hd, &qkv, &pair_codes, &lut, None, 1, &mb_sa, &mut kt,
                    &mut vh, &mut probs, &mut out_sa,
                );
                assert!(
                    out_sa[..d].iter().all(|x| x.is_nan()),
                    "{tier:?} n_k={n_k} self_attend_v4 swallowed NaN on query 0"
                );
            }

            // (d) n_keys == 0 && n_queries > 0 must zero ctx_batch (no stale residue).
            let mut ctx_zero = vec![42.0f32; 5 * 32];
            simd::attend_shared_kv_batch(
                tier, 5, 0, 2, 16, &[], &[], &[], &[], &mut [], &mut [], &mut [], &mut [],
                &mut ctx_zero,
            );
            assert!(
                ctx_zero.iter().all(|&x| x == 0.0),
                "{tier:?} n_keys==0 left stale data in ctx_batch"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Wave-7A SOTA Core tests:
    //   1. Variable-N Smolgen: init identity, .cbin v4 legacy load + v5 roundtrip,
    //      CpuV4Net <-> CpuV4VnniNet parity, Burn <-> CpuV4Net (<1e-5) parity + grads
    //   2. Training-only per-entity survival head: [B, N, 3] shape, finite non-zero grads
    //      back into trunk weights, 0 bytes in .cbin
    // -----------------------------------------------------------------------

    /// Populates non-zero random FiLM + Smolgen (`pair_table_dyn` + `smolgen_projs`) weights.
    fn make_v4_net_with_active_smolgen(cfg: V4Config, seed: u64) -> CpuV4Net {
        assert!(cfg.has_smolgen, "expected has_smolgen == true");
        let base = make_v4_net_with_active_film(cfg, seed);
        let mut w = base.weights().to_vec();
        let layout = cfg.layout();
        let mut rng = SplitMix64::new(seed ^ 0x5A01_6E41);

        if let Some(ptd) = layout.pair_table_dyn {
            for v in &mut w[ptd.off..ptd.off + ptd.len] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.25;
            }
        }
        for sl in &layout.smolgen_projs {
            let scale = 0.25 / (sl.d_in as f32).sqrt();
            for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
            for v in &mut w[sl.b_off..sl.b_off + sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.2;
            }
        }
        CpuV4Net::from_weights(cfg, w).expect("from_weights smolgen")
    }

    #[test]
    fn wave7_smolgen_init_identity_cbin_v4_legacy_and_v5_roundtrip() {
        let mut cfg_v4 = V4Config::tactical_192x3();
        cfg_v4.schema_hash = 0x7777_1234_5678_9ABCu64;
        let cfg_v5 = cfg_v4.with_smolgen(true);

        // 1. Zero-initialized Smolgen must match static PairBias identically.
        let static_net = make_v4_net_with_active_film(cfg_v4, 7070);
        let mut smol_zero_w = static_net.weights().to_vec();
        smol_zero_w.resize(cfg_v5.param_count(), 0.0);
        let smol_zero_net = CpuV4Net::from_weights(cfg_v5, smol_zero_w).expect("smol zero");

        let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg_v4, 16, 12, 7071);
        let mut sc_s = CpuV4Scratch::for_config(&cfg_v4, 16, 12, 2);
        let mut sc_z = CpuV4Scratch::for_config(&cfg_v5, 16, 12, 2);
        static_net.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_s);
        let vs = static_net.forward_value(&mut sc_s);
        let (ps, qs) = static_net.forward_policy_q(&acts, &ai, &ti, &mut sc_s);

        smol_zero_net.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_z);
        let vz = smol_zero_net.forward_value(&mut sc_z);
        let (pz, qz) = smol_zero_net.forward_policy_q(&acts, &ai, &ti, &mut sc_z);

        assert!((vs.value_unit - vz.value_unit).abs() < 1e-6);
        for (a, b) in ps.iter().zip(pz.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in qs.iter().zip(qz.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // 2. Legacy .cbin v4 saves with version=4 and loads with has_smolgen=false.
        let path_v4 = std::env::temp_dir().join("cortex_core_wave7_legacy_v4.cbin");
        static_net.save_cbin_v4(&path_v4).expect("save v4");
        let hdr_v4 = read_cbin_v4_header(&path_v4).expect("hdr v4");
        assert_eq!(hdr_v4.version, CBIN_V4_VERSION);
        assert!(!hdr_v4.config.has_smolgen);
        let loaded_v4 = CpuV4Net::load_cbin_v4(&path_v4, Some(cfg_v4.schema_hash)).expect("load v4");
        assert_eq!(loaded_v4.weights(), static_net.weights());
        assert_eq!(loaded_v4.baked_pair_lut(), static_net.baked_pair_lut());

        // 3. Smolgen .cbin v5 saves with version=5, flag=SMOLGEN, dual LUT, and roundtrips losslessly.
        let smol_net = make_v4_net_with_active_smolgen(cfg_v5, 7072);
        let path_v5 = std::env::temp_dir().join("cortex_core_wave7_smolgen_v5.cbin");
        smol_net.save_cbin_v4(&path_v5).expect("save v5");
        let hdr_v5 = read_cbin_v4_header(&path_v5).expect("hdr v5");
        assert_eq!(hdr_v5.version, CBIN_V5_VERSION);
        assert!(hdr_v5.config.has_smolgen);
        assert_eq!(hdr_v5.baked_lut_len as usize, cfg_v5.baked_pair_lut_single_len() * 2);

        let loaded_v5 = CpuV4Net::load_cbin_v4(&path_v5, Some(cfg_v5.schema_hash)).expect("load v5");
        assert_eq!(loaded_v5.config(), smol_net.config());
        assert_eq!(loaded_v5.weights(), smol_net.weights());
        assert_eq!(loaded_v5.baked_pair_lut(), smol_net.baked_pair_lut());

        // 4. Active non-zero Smolgen genuinely changes outputs vs zero-init Smolgen and matches across VNNI backends.
        let mut sc_a = CpuV4Scratch::for_config(&cfg_v5, 16, 12, 2);
        loaded_v5.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_a);
        let va = loaded_v5.forward_value(&mut sc_a);
        let (pa, qa) = loaded_v5.forward_policy_q(&acts, &ai, &ti, &mut sc_a);
        let max_change = (va.value_unit - vz.value_unit)
            .abs()
            .max(pa.iter().zip(pz.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max))
            .max(qa.iter().zip(qz.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max));
        assert!(max_change > 1e-3, "non-zero Smolgen must modulate attention outputs (delta={max_change})");

        let vnni_a = CpuV4VnniNet::load_cbin_v4(&path_v5, Some(cfg_v5.schema_hash)).expect("vnni v5");
        let vnni_s = vnni_a.clone().with_backend(VnniBackend::Scalar);
        let mut sc_va = CpuV4VnniScratch::for_config(&cfg_v5, 16, 12, 2);
        let mut sc_vs = CpuV4VnniScratch::for_config(&cfg_v5, 16, 12, 2);
        vnni_a.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_va);
        let v_va = vnni_a.forward_value(&mut sc_va);
        let (p_va, q_va) = vnni_a.forward_policy_q(&acts, &ai, &ti, &mut sc_va);
        vnni_s.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_vs);
        let v_vs = vnni_s.forward_value(&mut sc_vs);
        let (p_vs, q_vs) = vnni_s.forward_policy_q(&acts, &ai, &ti, &mut sc_vs);

        let mut vnni_backend_diff = (v_va.value_unit - v_vs.value_unit).abs();
        for (x, y) in p_va.iter().zip(p_vs.iter()) {
            vnni_backend_diff = vnni_backend_diff.max((x - y).abs());
        }
        for (x, y) in q_va.iter().zip(q_vs.iter()) {
            vnni_backend_diff = vnni_backend_diff.max((x - y).abs());
        }
        assert!(vnni_backend_diff < 1e-4, "Smolgen VNNI backend diff {vnni_backend_diff:.3e}");
        let pol_cos = cosine_similarity(pa, p_va);
        assert!(pol_cos > 0.99, "Smolgen VNNI vs FP32 policy cosine {pol_cos:.5} <= 0.99");

        let _ = std::fs::remove_file(&path_v4);
        let _ = std::fs::remove_file(&path_v5);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave7_smolgen_burn_cpu_vnni_parity_and_survival_head_grads() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        // Compact non-trivial config (n_heads=3 -> 2*n_heads=6, L*H=6, 2*L*H=12 -> exercises 16-align pad).
        let cfg = V4Config {
            entity_dim: 16,
            action_dim: 12,
            goal_dim: 8,
            d_model: 48,
            n_heads: 3,
            n_layers: 2,
            d_ff: 64,
            d_pol: 32,
            n_pol_heads: 2,
            pair_buckets: PAIR_BUCKETS_TACTICAL,
            hl_bins: 11,
            aux_probs: 3,
            aux_scalars: 2,
            schema_hash: 0x07A0_0001,
            has_smolgen: true,
        };

        let cpu_smol = make_v4_net_with_active_smolgen(cfg, 7777);
        let model = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(cpu_smol.weights(), &device)
            .expect("load smolgen into Burn");

        // Verify survival_head adds 0 bytes to .cbin and flatten_weights matches cfg.param_count().
        assert_eq!(model.flatten_weights().len(), cfg.param_count());
        let path_v5 = std::env::temp_dir().join("cortex_core_wave7_burn_v5.cbin");
        model.save_cbin_v4(&path_v5).expect("burn save v5");
        let reloaded_burn = V4Model::<B>::new(cfg, &device)
            .load_cbin_v4(&path_v5, &device)
            .expect("burn load v5");
        assert_eq!(reloaded_burn.flatten_weights(), cpu_smol.weights());

        // Also verify legacy v4 warm-start into a smolgen-enabled Burn V4Model!
        let cfg_v4 = cfg.with_smolgen(false);
        let cpu_v4 = make_v4_net_with_active_film(cfg_v4, 7778);
        let path_v4 = std::env::temp_dir().join("cortex_core_wave7_burn_legacy_v4.cbin");
        cpu_v4.save_cbin_v4(&path_v4).expect("save legacy v4");
        let warm_burn = V4Model::<B>::new(cfg, &device)
            .load_cbin_v4(&path_v4, &device)
            .expect("warm-start smolgen Burn from legacy v4");
        let warm_flat = warm_burn.flatten_weights();
        assert_eq!(&warm_flat[..cfg_v4.param_count()], cpu_v4.weights());
        assert!(warm_flat[cfg_v4.param_count()..].iter().all(|&v| v == 0.0));
        let _ = std::fs::remove_file(&path_v4);
        let _ = std::fs::remove_file(&path_v5);

        // 1. Burn <-> CpuV4Net (< 1e-5) <-> CpuV4VnniNet parity with active random Smolgen weights.
        let n_ent = 10usize;
        let n_act = 8usize;
        let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, n_ent, n_act, 7779);

        let ent_t = Tensor::<B, 3>::from_data(
            TensorData::new(ent.clone(), [1, n_ent, cfg.entity_dim]),
            &device,
        );
        let mask_t =
            Tensor::<B, 2>::from_data(TensorData::new(mask.clone(), [1, n_ent]), &device);
        let pairs_t = Tensor::<B, 3, Int>::from_data(
            TensorData::new(pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(), [1, n_ent, n_ent]),
            &device,
        );
        let goal_t =
            Tensor::<B, 2>::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device);
        let act_t = Tensor::<B, 3>::from_data(
            TensorData::new(acts.clone(), [1, n_act, cfg.action_dim]),
            &device,
        );
        let ai_t = Tensor::<B, 2, Int>::from_data(
            TensorData::new(ai.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
            &device,
        );
        let ti_t = Tensor::<B, 2, Int>::from_data(
            TensorData::new(ti.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
            &device,
        );

        let out = model.forward(
            ent_t.clone(),
            mask_t.clone(),
            pairs_t.clone(),
            Some(goal_t.clone()),
            act_t,
            ai_t,
            ti_t,
        );
        let b_hl = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
        let b_pol = out.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap();
        let b_q = out.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap();

        let mut max_burn_cpu_diff = 0.0f32;
        for tier in v4_supported_tiers() {
            let cpu_t = cpu_smol.clone().with_tier(tier);
            let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
            cpu_t.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
            let _ = cpu_t.forward_value(&mut sc);
            let c_hl = sc.hl_logits().to_vec();
            let (c_pol, c_q) = cpu_t.forward_policy_q(&acts, &ai, &ti, &mut sc);

            let mut d = 0.0f32;
            for (x, y) in b_hl.iter().zip(c_hl.iter()) {
                d = d.max((x - y).abs());
            }
            for (x, y) in b_pol.iter().zip(c_pol.iter()) {
                d = d.max((x - y).abs());
            }
            for (x, y) in b_q.iter().zip(c_q.iter()) {
                d = d.max((x - y).abs());
            }
            assert!(
                d < 1e-5,
                "Smolgen Burn vs CpuV4Net({tier:?}) max_diff={d:.3e} >= 1e-5"
            );
            max_burn_cpu_diff = max_burn_cpu_diff.max(d);
        }

        // Verify CpuV4VnniNet parity on the same Smolgen model.
        let vnni = CpuV4VnniNet::from_cpu_v4(cpu_smol.clone());
        let mut sc_v = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
        vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_v);
        let _ = vnni.forward_value(&mut sc_v);
        let (v_pol, v_q) = vnni.forward_policy_q(&acts, &ai, &ti, &mut sc_v);
        let vnni_pol_cos = cosine_similarity(&b_pol, v_pol);
        assert!(vnni_pol_cos > 0.99, "Smolgen Burn vs VNNI policy cos={vnni_pol_cos:.5}");
        assert!(v_q.iter().all(|x| x.is_finite()));

        // Verify Smolgen params receive finite non-zero gradients from main outputs.
        let main_loss = (out.value.hl_logits.clone() * out.value.hl_logits).sum()
            + (out.policy_q.policy_logits.clone() * out.policy_q.policy_logits).sum();
        let main_grads = main_loss.backward();
        let ptd_g = model
            .pair_table_dyn
            .as_ref()
            .unwrap()
            .grad(&main_grads)
            .expect("pair_table_dyn grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(ptd_g.iter().all(|v| v.is_finite()));
        assert!(ptd_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-6);

        let sg0_g = model.layers[0]
            .smolgen_proj
            .as_ref()
            .unwrap()
            .weight
            .grad(&main_grads)
            .expect("smolgen_proj[0] grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(sg0_g.iter().all(|v| v.is_finite()));
        assert!(sg0_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-6);

        // 2. Survival head: [B, N, 3] shape + finite non-zero gradients back into trunk weights.
        let tokens = model.forward_trunk(ent_t, mask_t, pairs_t, Some(goal_t));
        let surv = model.forward_survival(tokens);
        assert_eq!(surv.dims(), [1, n_ent, 3]);
        let surv_vals = surv.clone().into_data().to_vec::<f32>().unwrap();
        assert!(surv_vals.iter().all(|v| v.is_finite()));

        let surv_loss = (surv.clone() * surv).mean();
        let surv_grads = surv_loss.backward();
        let check_grad = |name: &str, g: Vec<f32>| {
            assert!(g.iter().all(|v| v.is_finite()), "{name} grad non-finite");
            let max_g = g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_g > 1e-6, "{name} survival grad unexpectedly zero ({max_g})");
        };
        check_grad(
            "survival_head.w",
            model
                .survival_head
                .weight
                .grad(&surv_grads)
                .expect("survival_head.w grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        );
        check_grad(
            "final_norm",
            model
                .final_norm
                .gamma
                .grad(&surv_grads)
                .expect("final_norm grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        );
        check_grad(
            "layer0.qkv",
            model.layers[0]
                .qkv
                .weight
                .grad(&surv_grads)
                .expect("layer0.qkv grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        );
        check_grad(
            "enc_linear",
            model
                .enc_linear
                .weight
                .grad(&surv_grads)
                .expect("enc_linear grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        );

        eprintln!(
            "[Wave7A Smolgen & Survival] burn_vs_cpu_max_diff={max_burn_cpu_diff:.2e} | burn_vs_vnni_pol_cos={vnni_pol_cos:.5} | survival_dims=[1,{n_ent},3]"
        );
    }

    // -----------------------------------------------------------------------
    // Wave-8 Native Compressed Deployment tests:
    //   1. IEEE-754 f16 round-trip exhaustive check
    //   2. Universal W8/u7 bit-exact i32 accumulators & full CpuV4VnniNet across
    //      Avx512Vnni, (AvxVnni), Avx2, and Scalar (exact 0 diff & max_diff == 0.0)
    //   3. Zero-duplicate-RAM CpuV4VnniNet + .cbin v5 compressed W8 & W4Group32
    //      (exact byte sizes <= 1.65 MiB / <= 1.05 MiB, schema checks, parity)
    //   4. Burn W8/u7 QAT STE forward parity vs CpuV4VnniNet & finite non-zero grads
    // -----------------------------------------------------------------------

    fn wave8_supported_vnni_backends() -> Vec<VnniBackend> {
        let mut backends = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            backends.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            backends.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            backends.push(VnniBackend::Avx512Vnni);
        }
        backends
    }

    #[test]
    fn wave8_f16_roundtrip_exhaustive() {
        for bits in 0..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            let mant = bits & 0x03FF;
            let f = f16_to_f32(bits);
            if exp == 0x1F && mant != 0 {
                assert!(f.is_nan(), "expected NaN for half {bits:#06x}");
                let back = f32_to_f16(f);
                assert_eq!((back >> 10) & 0x1F, 0x1F);
                assert_ne!(back & 0x03FF, 0);
            } else {
                let back = f32_to_f16(f);
                assert_eq!(back, bits, "f16 roundtrip failed for {bits:#06x} -> {f} -> {back:#06x}");
            }
        }
        assert_eq!(f16_to_f32(f32_to_f16(0.0)), 0.0);
        assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);
        assert!((f16_to_f32(f32_to_f16(1e-4)) - 1e-4).abs() < 1e-7);
    }

    #[test]
    fn wave8_w8_u7_backends_bit_exact_i32_and_full_net() {
        let backends = wave8_supported_vnni_backends();
        let mut rng = SplitMix64::new(0x0808_0001);

        // 1. Raw i32 accumulators + dequantized f32 (with & without bias) across all shapes
        //    including worst-case saturation stress (u7 = 127, i8 = +/-127 -> 127*127*2 = 32,258).
        for &k in &[1usize, 4, 15, 16, 64, 192] {
            for &o in &[7usize, 16, 17, 64, 65] {
                let mut w: Vec<f32> = (0..k * o)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                    .collect();
                // Force first column to extreme +/-1.0 so every weight quantizes to +/-127!
                for kk in 0..k {
                    w[kk * o] = if (kk % 4) < 2 { 1.0 } else { -1.0 };
                }
                let w_q = v4_vnni::PackedI8Matrix::from_f32(&w, k, o);
                let bias: Vec<f32> = (0..o).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
                let k_pad4 = k.div_ceil(4) * 4;

                for &n in &[1usize, 3, 4, 7, 16] {
                    let mut x: Vec<f32> = (0..n * k)
                        .map(|_| rng.next_f32() * 4.0 - 2.0)
                        .collect();
                    // Row 0: force max-range values (quantize to 0 and 127) to stress AVX2 vpmaddubsw.
                    if k >= 2 {
                        x[0] = -10.0;
                        x[1..k].fill(10.0);
                    }
                    if n >= 3 {
                        for v in &mut x[k..2 * k] {
                            *v = 0.75; // constant row (range = 0)
                        }
                    }

                    let mut u7_ref = vec![0u8; n * k_pad4];
                    let mut sc_ref = vec![0.0f32; n];
                    let mut mn_ref = vec![0.0f32; n];
                    v4_vnni::quantize_activations_u7(
                        VnniBackend::Scalar,
                        n,
                        k,
                        &x,
                        &mut u7_ref,
                        &mut sc_ref,
                        &mut mn_ref,
                    );
                    assert!(u7_ref.iter().all(|&v| v <= 127), "u7 activation exceeded 127");

                    let mut i32_ref = vec![0i32; n * o];
                    let mut f32_ref = vec![0.0f32; n * o];
                    let mut f32_b_ref = vec![0.0f32; n * o];
                    v4_vnni::gemm_w8u7_i32(VnniBackend::Scalar, n, &w_q, &u7_ref, &mut i32_ref);
                    v4_vnni::gemm_w8u7(
                        VnniBackend::Scalar,
                        n,
                        &w_q,
                        &u7_ref,
                        &sc_ref,
                        &mn_ref,
                        None,
                        &mut f32_ref,
                    );
                    v4_vnni::gemm_w8u7(
                        VnniBackend::Scalar,
                        n,
                        &w_q,
                        &u7_ref,
                        &sc_ref,
                        &mn_ref,
                        Some(&bias),
                        &mut f32_b_ref,
                    );

                    for &b in &backends {
                        if b == VnniBackend::Scalar {
                            continue;
                        }
                        let mut u7_b = vec![0u8; n * k_pad4];
                        let mut sc_b = vec![0.0f32; n];
                        let mut mn_b = vec![0.0f32; n];
                        v4_vnni::quantize_activations_u7(
                            b, n, k, &x, &mut u7_b, &mut sc_b, &mut mn_b,
                        );
                        assert_eq!(u7_b, u7_ref, "{b:?} u7 quant mismatch N={n} K={k}");
                        assert_eq!(sc_b, sc_ref, "{b:?} x_scale mismatch N={n} K={k}");
                        assert_eq!(mn_b, mn_ref, "{b:?} x_min mismatch N={n} K={k}");

                        let mut i32_b = vec![0i32; n * o];
                        v4_vnni::gemm_w8u7_i32(b, n, &w_q, &u7_b, &mut i32_b);
                        assert_eq!(
                            i32_b, i32_ref,
                            "{b:?} raw i32 accumulator mismatch vs Scalar (N={n} K={k} O={o})"
                        );

                        let mut f32_b = vec![0.0f32; n * o];
                        v4_vnni::gemm_w8u7(b, n, &w_q, &u7_b, &sc_b, &mn_b, None, &mut f32_b);
                        assert_eq!(
                            f32_b, f32_ref,
                            "{b:?} f32 GEMM mismatch vs Scalar (N={n} K={k} O={o})"
                        );

                        let mut f32_bb = vec![0.0f32; n * o];
                        v4_vnni::gemm_w8u7(
                            b,
                            n,
                            &w_q,
                            &u7_b,
                            &sc_b,
                            &mn_b,
                            Some(&bias),
                            &mut f32_bb,
                        );
                        assert_eq!(
                            f32_bb, f32_b_ref,
                            "{b:?} f32+bias GEMM mismatch vs Scalar (N={n} K={k} O={o})"
                        );
                    }
                }
            }
        }

        // 2. Full CpuV4VnniNet bit-exact equality (max_diff == 0.0) across all backends
        //    (both static PairBias and Variable-N Smolgen).
        for has_smolgen in [false, true] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let fp32 = if has_smolgen {
                make_v4_net_with_active_smolgen(cfg, 8801)
            } else {
                make_v4_net_with_active_film(cfg, 8800)
            };
            let vnni_base = CpuV4VnniNet::from_cpu_v4(fp32);
            let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);

            let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, 32, 16, 8802);
            let mut sc_ref = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);
            vnni_scalar.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ref);
            let v_ref = vnni_scalar.forward_value(&mut sc_ref);
            let hl_ref = sc_ref.hl_logits().to_vec();
            let tok_ref = sc_ref.active_tokens().to_vec();
            let (p_ref, q_ref) = vnni_scalar.forward_policy_q(&acts, &ai, &ti, &mut sc_ref);
            let (p_ref, q_ref) = (p_ref.to_vec(), q_ref.to_vec());

            for &b in &backends {
                if b == VnniBackend::Scalar {
                    continue;
                }
                let vnni_b = vnni_base.clone().with_backend(b);
                let mut sc_b = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);
                vnni_b.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_b);
                let v_b = vnni_b.forward_value(&mut sc_b);
                let hl_b = sc_b.hl_logits().to_vec();
                let tok_b = sc_b.active_tokens().to_vec();
                let (p_b, q_b) = vnni_b.forward_policy_q(&acts, &ai, &ti, &mut sc_b);

                let mut max_diff = (v_b.value_unit - v_ref.value_unit).abs();
                for (x, y) in hl_b.iter().zip(hl_ref.iter()) {
                    max_diff = max_diff.max((x - y).abs());
                }
                for (x, y) in tok_b.iter().zip(tok_ref.iter()) {
                    max_diff = max_diff.max((x - y).abs());
                }
                for (x, y) in p_b.iter().zip(p_ref.iter()) {
                    max_diff = max_diff.max((x - y).abs());
                }
                for (x, y) in q_b.iter().zip(q_ref.iter()) {
                    max_diff = max_diff.max((x - y).abs());
                }
                assert_eq!(
                    max_diff, 0.0,
                    "full CpuV4VnniNet {b:?} vs Scalar max_diff={max_diff:.3e} != 0.0 (smolgen={has_smolgen})"
                );
                assert_eq!(p_b, p_ref.as_slice());
                assert_eq!(q_b, q_ref.as_slice());
            }
        }
        eprintln!(
            "[Wave8 bit-exact W8/u7] verified EXACT 0 diff (i32 & full CpuV4VnniNet) across {:?}",
            backends
        );
    }

    #[test]
    fn wave8_cbin_v5_compressed_w8_and_w4g32_sizes_and_parity() {
        const LIMIT_W8_BYTES: u64 = (1.65 * 1024.0 * 1024.0) as u64; // 1.65 MiB = 1,730,150 B
        const LIMIT_W4_BYTES: u64 = 1_050_000; // <= 1.05 MB (and <= 1.05 MiB)

        for has_smolgen in [false, true] {
            let mut cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            cfg.schema_hash = if has_smolgen {
                0x8800_0001_5A01_0001
            } else {
                0x8800_0001_0000_0000
            };

            let fp32 = if has_smolgen {
                make_v4_net_with_active_smolgen(cfg, 8811)
            } else {
                make_realistic_v4_net(cfg, 8810)
            };
            let vnni_mem = CpuV4VnniNet::from_cpu_v4(fp32.clone());

            // Confirm single-copy resident RAM is far smaller than raw FP32 + packed FP32 (~12.6 MB).
            let res_bytes = vnni_mem.resident_bytes();
            assert!(
                res_bytes < 2_600_000,
                "CpuV4VnniNet resident RAM unexpectedly large: {res_bytes} B (duplicate FP32 copy?)"
            );

            let tag = if has_smolgen { "smolgen" } else { "static" };
            let path_w8 = std::env::temp_dir().join(format!("cortex_wave8_192x3_{tag}_w8.cbin"));
            let path_w8_resave =
                std::env::temp_dir().join(format!("cortex_wave8_192x3_{tag}_w8_resave.cbin"));
            let path_w4 =
                std::env::temp_dir().join(format!("cortex_wave8_192x3_{tag}_w4g32.cbin"));

            fp32.save_cbin_v5_compressed(&path_w8, CbinFormat::W8)
                .expect("save W8");
            fp32.save_cbin_v5_compressed(&path_w4, CbinFormat::W4Group32)
                .expect("save W4Group32");

            let bytes_w8 = std::fs::metadata(&path_w8).expect("meta W8").len();
            let bytes_w4 = std::fs::metadata(&path_w4).expect("meta W4").len();
            assert!(
                bytes_w8 <= LIMIT_W8_BYTES,
                "192x3 ({tag}) W8 size {bytes_w8} B exceeds 1.65 MiB ({LIMIT_W8_BYTES} B)"
            );
            assert!(
                bytes_w4 <= LIMIT_W4_BYTES,
                "192x3 ({tag}) W4Group32 size {bytes_w4} B exceeds 1.05 MB ({LIMIT_W4_BYTES} B)"
            );

            // Header inspection + strict schema check + rejection by FP32 load_cbin_v4.
            let hdr_w8 = read_cbin_v5_compressed_header(&path_w8).expect("hdr W8");
            assert_eq!(hdr_w8.version, CBIN_V5_VERSION);
            assert_eq!(hdr_w8.config, cfg);
            assert_eq!(hdr_w8.format, CbinFormat::W8);
            let hdr_w4 = read_cbin_v5_compressed_header(&path_w4).expect("hdr W4");
            assert_eq!(hdr_w4.version, CBIN_V5_VERSION);
            assert_eq!(hdr_w4.config, cfg);
            assert_eq!(hdr_w4.format, CbinFormat::W4Group32);
            assert!(load_cbin_v5_vnni(&path_w8, Some(cfg.schema_hash ^ 1)).is_err());
            assert!(load_cbin_v4(&path_w8, Some(cfg.schema_hash)).is_err());
            assert!(load_cbin_v4(&path_w4, Some(cfg.schema_hash)).is_err());

            // Load both directly into CpuV4VnniNet.
            let loaded_w8 =
                load_cbin_v5_vnni(&path_w8, Some(cfg.schema_hash)).expect("load W8 vnni");
            let loaded_w4 =
                load_cbin_v5_vnni(&path_w4, Some(cfg.schema_hash)).expect("load W4G32 vnni");

            // Re-saving W8 directly from CpuV4VnniNet must be byte-for-byte identical.
            loaded_w8
                .save_cbin_v5_compressed(&path_w8_resave, CbinFormat::W8)
                .expect("resave W8");
            assert_eq!(
                std::fs::read(&path_w8).unwrap(),
                std::fs::read(&path_w8_resave).unwrap(),
                "W8 save/load/resave roundtrip not byte-identical ({tag})"
            );

            // Evaluate parity: W8 loaded == in-memory CpuV4VnniNet bit-exact; W4G32 close to FP32.
            let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, 32, 16, 8820);
            let mut sc_fp = CpuV4Scratch::for_config(&cfg, 32, 16, 2);
            let mut sc_mem = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);
            let mut sc_w8 = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);
            let mut sc_w4 = CpuV4VnniScratch::for_config(&cfg, 32, 16, 2);

            fp32.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_fp);
            let v_fp = fp32.forward_value(&mut sc_fp);
            let (p_fp, _q_fp) = fp32.forward_policy_q(&acts, &ai, &ti, &mut sc_fp);

            vnni_mem.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_mem);
            let v_mem = vnni_mem.forward_value(&mut sc_mem);
            let (p_mem, q_mem) = vnni_mem.forward_policy_q(&acts, &ai, &ti, &mut sc_mem);

            loaded_w8.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w8);
            let v_w8 = loaded_w8.forward_value(&mut sc_w8);
            let (p_w8, q_w8) = loaded_w8.forward_policy_q(&acts, &ai, &ti, &mut sc_w8);

            assert_eq!(v_w8.value_unit, v_mem.value_unit);
            assert_eq!(p_w8, p_mem);
            assert_eq!(q_w8, q_mem);

            loaded_w4.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w4);
            let v_w4 = loaded_w4.forward_value(&mut sc_w4);
            let (p_w4, q_w4) = loaded_w4.forward_policy_q(&acts, &ai, &ti, &mut sc_w4);
            let w4_pol_cos = cosine_similarity(p_fp, p_w4);
            let w4_val_err = (v_fp.value_unit - v_w4.value_unit).abs();
            assert!(v_w4.value_unit.is_finite());
            assert!(p_w4.iter().all(|x| x.is_finite()) && q_w4.iter().all(|x| x.is_finite()));
            assert!(
                w4_pol_cos > 0.90,
                "192x3 ({tag}) W4Group32 policy cosine too low: {w4_pol_cos:.5}"
            );

            eprintln!(
                "[Wave8 .cbin v5 192x3 {tag}] W8={bytes_w8} B ({:.3} MiB) | W4Group32={bytes_w4} B ({:.3} MiB) | resident={res_bytes} B | W4_pol_cos={w4_pol_cos:.4} W4_val_err={w4_val_err:.4}",
                bytes_w8 as f64 / (1024.0 * 1024.0),
                bytes_w4 as f64 / (1024.0 * 1024.0),
            );

            let _ = std::fs::remove_file(&path_w8);
            let _ = std::fs::remove_file(&path_w8_resave);
            let _ = std::fs::remove_file(&path_w4);
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave8_burn_qat_u7_ste_parity_and_grads() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        for has_smolgen in [false, true] {
            let cfg = V4Config {
                entity_dim: 16,
                action_dim: 12,
                goal_dim: 8,
                d_model: 48,
                n_heads: 3,
                n_layers: 2,
                d_ff: 64,
                d_pol: 32,
                n_pol_heads: 2,
                pair_buckets: PAIR_BUCKETS_TACTICAL,
                hl_bins: 11,
                aux_probs: 3,
                aux_scalars: 2,
                schema_hash: 0x0800_0001,
                has_smolgen,
            };

            let fp32 = if has_smolgen {
                make_v4_net_with_active_smolgen(cfg, 8851)
            } else {
                make_v4_net_with_active_film(cfg, 8850)
            };
            let vnni = CpuV4VnniNet::from_cpu_v4(fp32.clone());

            let model_fp = V4Model::<B>::new(cfg, &device)
                .load_weights_from_flat(fp32.weights(), &device)
                .expect("load weights");
            assert!(!model_fp.is_qat(), "qat must default to false");
            let model_qat = model_fp.clone().with_qat(true);
            assert!(model_qat.is_qat());

            let n_ent = 10usize;
            let n_act = 8usize;
            let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, n_ent, n_act, 8855);

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent.clone(), [1, n_ent, cfg.entity_dim]),
                &device,
            );
            let mask_t =
                Tensor::<B, 2>::from_data(TensorData::new(mask.clone(), [1, n_ent]), &device);
            let pairs_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(
                    pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(),
                    [1, n_ent, n_ent],
                ),
                &device,
            );
            let goal_t = Tensor::<B, 2>::from_data(
                TensorData::new(goal.clone(), [1, cfg.goal_dim]),
                &device,
            );
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(acts.clone(), [1, n_act, cfg.action_dim]),
                &device,
            );
            let ai_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(ai.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            );
            let ti_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(ti.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            );

            // (a) QAT=true forward closely matches CpuV4VnniNet.
            let out_qat = model_qat.forward(ent_t, mask_t, pairs_t, Some(goal_t), act_t, ai_t, ti_t);
            let qat_hl = out_qat.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let qat_pol = out_qat
                .policy_q
                .policy_logits
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let qat_q = out_qat
                .policy_q
                .sibling_q
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();

            let mut sc_v = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
            vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_v);
            let _ = vnni.forward_value(&mut sc_v);
            let v_hl = sc_v.hl_logits().to_vec();
            let (v_pol, v_q) = vnni.forward_policy_q(&acts, &ai, &ti, &mut sc_v);

            let mut max_diff = 0.0f32;
            for (x, y) in qat_hl.iter().zip(v_hl.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            for (x, y) in qat_pol.iter().zip(v_pol.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            for (x, y) in qat_q.iter().zip(v_q.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            let pol_cos = cosine_similarity(&qat_pol, v_pol);
            assert!(
                max_diff < 1.5e-2,
                "Burn QAT(u7) vs CpuV4VnniNet max_diff={max_diff:.3e} >= 1.5e-2 (smolgen={has_smolgen})"
            );
            assert!(
                pol_cos > 0.999,
                "Burn QAT(u7) vs CpuV4VnniNet pol_cos={pol_cos:.6} <= 0.999 (smolgen={has_smolgen})"
            );

            // (b) Backward through STE produces finite non-zero gradients into all quantized weights & trunk.
            let loss = (out_qat.value.hl_logits.clone() * out_qat.value.hl_logits).mean()
                + (out_qat.policy_q.policy_logits.clone() * out_qat.policy_q.policy_logits).mean()
                + (out_qat.policy_q.sibling_q.clone() * out_qat.policy_q.sibling_q).mean();
            let grads = loss.backward();
            let check_grad = |name: &str, g: Vec<f32>| {
                assert!(g.iter().all(|v| v.is_finite()), "{name} QAT STE grad non-finite");
                let max_g = g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                assert!(max_g > 1e-7, "{name} QAT STE grad unexpectedly zero ({max_g})");
            };
            check_grad(
                "enc_linear",
                model_qat.enc_linear.weight.grad(&grads).expect("enc_linear grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "film_proj",
                model_qat.film_proj.as_ref().unwrap().weight.grad(&grads).expect("film_proj grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "layer0.qkv",
                model_qat.layers[0].qkv.weight.grad(&grads).expect("qkv grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "layer0.o_proj",
                model_qat.layers[0].o_proj.weight.grad(&grads).expect("o_proj grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "layer0.gate_up",
                model_qat.layers[0].gate_up.weight.grad(&grads).expect("gate_up grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "layer0.down",
                model_qat.layers[0].down.weight.grad(&grads).expect("down grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "val_fc1",
                model_qat.val_fc1.weight.grad(&grads).expect("val_fc1 grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "act_proj",
                model_qat.act_proj.weight.grad(&grads).expect("act_proj grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "actor_proj",
                model_qat.actor_proj.weight.grad(&grads).expect("actor_proj grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "target_proj",
                model_qat.target_proj.weight.grad(&grads).expect("target_proj grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "pol_k",
                model_qat.pol_k.weight.grad(&grads).expect("pol_k grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "pol_v",
                model_qat.pol_v.weight.grad(&grads).expect("pol_v grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "pol_o",
                model_qat.pol_o.weight.grad(&grads).expect("pol_o grad").into_data().to_vec::<f32>().unwrap(),
            );
            check_grad(
                "pol_fc1",
                model_qat.pol_fc1.weight.grad(&grads).expect("pol_fc1 grad").into_data().to_vec::<f32>().unwrap(),
            );

            eprintln!(
                "[Wave8 QAT STE smolgen={has_smolgen}] burn_qat_vs_vnni max_diff={max_diff:.2e} pol_cos={pol_cos:.6} | all 14 quantized linear grads finite & non-zero"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Wave-10A Universal Distillation Student Presets & Domain-Agnostic Tests
    // -----------------------------------------------------------------------

    #[test]
    fn wave10_student_presets_and_cbin_v5_sizes() {
        let ladder_static = V4Config::tactical_192x3().distillation_ladder();
        assert_eq!(
            ladder_static,
            [
                V4Config::tactical_192x3(),
                V4Config::student_160x2(),
                V4Config::student_128x2(),
                V4Config::student_96x2(),
            ]
        );

        let ladder_smol = V4Config::tactical_192x3().with_smolgen(true).distillation_ladder();
        for (s, sm) in ladder_static.iter().zip(ladder_smol.iter()) {
            assert!(!s.has_smolgen);
            assert!(sm.has_smolgen);
            assert_eq!(s.head_dim(), 32);
            assert_eq!(s.pol_head_dim(), 32);
            assert_eq!(s.d_ff % 64, 0, "d_ff must be a multiple of 64");
            s.validate().expect("static preset valid");
            sm.validate().expect("smolgen preset valid");
            assert_eq!(s.with_smolgen(true), *sm);
        }

        let names = ["192x3", "160x2", "128x2", "96x2"];
        let mut w8_sizes = [0u64; 4];
        let mut w4_sizes = [0u64; 4];

        for (idx, (name, &base_cfg)) in names.iter().zip(ladder_static.iter()).enumerate() {
            let mut cfg = base_cfg;
            cfg.schema_hash = 0x10A0_0000 + idx as u64;
            let fp32 = make_realistic_v4_net(cfg, 10_000 + idx as u64);
            let vnni_mem = CpuV4VnniNet::from_cpu_v4(fp32.clone());

            let p_w8 = std::env::temp_dir().join(format!("cortex_wave10_{name}_w8.cbin"));
            let p_w4 = std::env::temp_dir().join(format!("cortex_wave10_{name}_w4g32.cbin"));

            fp32.save_cbin_v5_compressed(&p_w8, CbinFormat::W8)
                .expect("save W8");
            fp32.save_cbin_v5_compressed(&p_w4, CbinFormat::W4Group32)
                .expect("save W4Group32");

            let bytes_w8 = std::fs::metadata(&p_w8).expect("meta W8").len();
            let bytes_w4 = std::fs::metadata(&p_w4).expect("meta W4").len();
            w8_sizes[idx] = bytes_w8;
            w4_sizes[idx] = bytes_w4;

            let loaded_w8 =
                load_cbin_v5_vnni(&p_w8, Some(cfg.schema_hash)).expect("load W8");
            let loaded_w4 =
                load_cbin_v5_vnni(&p_w4, Some(cfg.schema_hash)).expect("load W4G32");

            let (ent, mask, pairs, goal, acts, ai, ti) =
                make_v4_inputs(&cfg, 24, 16, 10_100 + idx as u64);
            let mut sc_mem = CpuV4VnniScratch::for_config(&cfg, 24, 16, 2);
            let mut sc_w8 = CpuV4VnniScratch::for_config(&cfg, 24, 16, 2);
            let mut sc_w4 = CpuV4VnniScratch::for_config(&cfg, 24, 16, 2);

            vnni_mem.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_mem);
            let v_mem = vnni_mem.forward_value(&mut sc_mem);
            let (pol_mem, q_mem) = vnni_mem.forward_policy_q(&acts, &ai, &ti, &mut sc_mem);

            loaded_w8.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w8);
            let v_w8 = loaded_w8.forward_value(&mut sc_w8);
            let (pol_w8, q_w8) = loaded_w8.forward_policy_q(&acts, &ai, &ti, &mut sc_w8);
            assert_eq!(v_w8.value_unit, v_mem.value_unit);
            assert_eq!(pol_w8, pol_mem);
            assert_eq!(q_w8, q_mem);

            loaded_w4.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w4);
            let v_w4 = loaded_w4.forward_value(&mut sc_w4);
            let (pol_w4, q_w4) = loaded_w4.forward_policy_q(&acts, &ai, &ti, &mut sc_w4);
            assert!(v_w4.value_unit.is_finite());
            assert!(pol_w4.iter().all(|x| x.is_finite()) && q_w4.iter().all(|x| x.is_finite()));
            let pol_cos = cosine_similarity(pol_mem, pol_w4);
            assert!(
                pol_cos > 0.90,
                "student {name} W4Group32 policy cosine too low: {pol_cos:.5}"
            );

            eprintln!(
                "[Wave10A {name}] params={} | W8={} B ({:.3} MB) | W4Group32={} B ({:.3} MB) | resident={} B | pol_cos={pol_cos:.4}",
                cfg.param_count(),
                bytes_w8,
                bytes_w8 as f64 / 1_000_000.0,
                bytes_w4,
                bytes_w4 as f64 / 1_000_000.0,
                loaded_w4.resident_bytes(),
            );

            let _ = std::fs::remove_file(&p_w8);
            let _ = std::fs::remove_file(&p_w4);
        }

        // Strict monotonic compression across the ladder.
        for i in 0..3 {
            assert!(w8_sizes[i] > w8_sizes[i + 1], "W8 must shrink down ladder");
            assert!(w4_sizes[i] > w4_sizes[i + 1], "W4Group32 must shrink down ladder");
        }
        // student_128x2 W4Group32 must land well under 0.55 MB and student_96x2 smaller still.
        assert!(
            w4_sizes[2] <= 550_000,
            "student_128x2 W4Group32 {} B > 550_000 B",
            w4_sizes[2]
        );
        assert!(w4_sizes[3] < w4_sizes[2], "student_96x2 must be smaller than 128x2");
    }

    #[test]
    fn wave10_for_domain_non_tactical_vnni_and_w4g32_roundtrip() {
        // 1. PoE crafting item/mod token graph (pair_buckets=16, global_dim=12).
        let mut poe_cfg = V4Config::for_domain(36, 20, 12, 16, 128, 2, 4, 320, 64);
        poe_cfg.schema_hash = 0x504F_4532_0001;
        poe_cfg.validate().expect("PoE domain config valid");
        assert_eq!(poe_cfg.pair_lut_entries(), 16);
        assert_eq!(poe_cfg.n_pol_heads, 2);
        assert_eq!(poe_cfg.aux_probs, 0);
        assert_eq!(poe_cfg.aux_scalars, 0);

        // Distillation ladder preserves PoE domain dimensions & pair_buckets=16.
        let poe_ladder = poe_cfg.with_smolgen(true).distillation_ladder();
        for rung in &poe_ladder {
            rung.validate().expect("PoE ladder rung valid");
            assert_eq!(rung.entity_dim, 36);
            assert_eq!(rung.action_dim, 20);
            assert_eq!(rung.goal_dim, 12);
            assert_eq!(rung.pair_buckets, 16);
            assert!(rung.has_smolgen);
        }

        // 2. .kkrieger AST frontier (pair_buckets=8, global_dim=0 -> no FiLM).
        let mut ast_cfg = V4Config::for_domain(24, 16, 0, 8, 96, 2, 3, 256, 64);
        ast_cfg.schema_hash = 0x4B4B_5247_0002;
        ast_cfg.validate().expect("AST domain config valid");
        assert_eq!(ast_cfg.pair_lut_entries(), 8);

        for (tag, cfg) in [("poe_craft", poe_cfg), ("kkrieger_ast", ast_cfg)] {
            let fp32 = make_realistic_v4_net(cfg, 10_500 + cfg.pair_buckets as u64);
            let vnni_mem = CpuV4VnniNet::from_cpu_v4(fp32.clone());

            let path = std::env::temp_dir().join(format!("cortex_wave10_{tag}_w4g32.cbin"));
            fp32.save_cbin_v5_compressed(&path, CbinFormat::W4Group32)
                .expect("save non-tactical W4Group32");
            let hdr = read_cbin_v5_compressed_header(&path).expect("read header");
            assert_eq!(hdr.config, cfg);
            assert_eq!(hdr.format, CbinFormat::W4Group32);

            let loaded = load_cbin_v5_vnni(&path, Some(cfg.schema_hash))
                .expect("load non-tactical W4Group32");
            let bytes = std::fs::metadata(&path).expect("meta").len();
            let _ = std::fs::remove_file(&path);

            let n_ent = 14usize;
            let n_act = 10usize;
            let mut rng = SplitMix64::new(10_600 + cfg.pair_buckets as u64);
            let ent: Vec<f32> = (0..n_ent * cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask = vec![1.0f32; n_ent];
            mask[n_ent - 1] = 0.0;
            let pairs: Vec<u32> = (0..n_ent * n_ent)
                .map(|k| (k % cfg.pair_buckets) as u32)
                .collect();
            let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let acts: Vec<f32> = (0..n_act * cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let ai: Vec<i16> = (0..n_act).map(|a| (a % (n_ent - 1)) as i16).collect();
            let ti: Vec<i16> = (0..n_act)
                .map(|a| if a % 3 == 0 { -1 } else { ((a + 2) % (n_ent - 1)) as i16 })
                .collect();

            let mut sc_fp = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
            let mut sc_mem = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
            let mut sc_w4 = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);

            fp32.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_fp);
            let v_fp = fp32.forward_value(&mut sc_fp);
            let (p_fp, _) = fp32.forward_policy_q(&acts, &ai, &ti, &mut sc_fp);

            vnni_mem.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_mem);
            let v_mem = vnni_mem.forward_value(&mut sc_mem);
            let (p_mem, q_mem) = vnni_mem.forward_policy_q(&acts, &ai, &ti, &mut sc_mem);

            loaded.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w4);
            let v_w4 = loaded.forward_value(&mut sc_w4);
            let (p_w4, q_w4) = loaded.forward_policy_q(&acts, &ai, &ti, &mut sc_w4);

            assert_eq!(v_w4.aux_probs_len, 0);
            assert_eq!(v_w4.aux_scalars_len, 0);
            assert!(v_fp.value_unit.is_finite() && v_mem.value_unit.is_finite() && v_w4.value_unit.is_finite());
            assert!(p_w4.iter().all(|x| x.is_finite()) && q_w4.iter().all(|x| x.is_finite()));
            let cos_fp_w4 = cosine_similarity(p_fp, p_w4);
            let cos_mem_w4 = cosine_similarity(p_mem, p_w4);
            assert!(
                cos_fp_w4 > 0.90 && cos_mem_w4 > 0.90,
                "{tag} W4G32 policy cosine too low: fp={cos_fp_w4:.4}, mem={cos_mem_w4:.4}"
            );
            assert!(q_mem.iter().all(|x| x.is_finite()));

            eprintln!(
                "[Wave10A for_domain {tag}] pair_buckets={} goal_dim={} params={} W4Group32={} B | cos(fp,w4)={cos_fp_w4:.4}",
                cfg.pair_buckets,
                cfg.goal_dim,
                cfg.param_count(),
                bytes
            );
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave10_student_burn_forward_backward_and_masked_t2_kl() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        // 1. masked_t2_kl_loss invariants: exact 0 on identical logits, mask invariance, finite grads.
        let t_logits = Tensor::<B, 2>::from_data(
            TensorData::new(vec![1.5f32, -0.5, 0.2, 999.0, 0.4, -1.0, 2.0, -999.0], [2, 4]),
            &device,
        );
        let s_same = Tensor::<B, 2>::from_data(
            TensorData::new(vec![1.5f32, -0.5, 0.2, -500.0, 0.4, -1.0, 2.0, 500.0], [2, 4]),
            &device,
        );
        let mask_2x4 = Tensor::<B, 2>::from_data(
            TensorData::new(vec![1.0f32, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0], [2, 4]),
            &device,
        );
        let zero_kl = masked_t2_kl_loss(s_same, t_logits.clone(), mask_2x4.clone(), 2.0)
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];
        assert!(zero_kl.abs() < 1e-5, "identical valid logits KL must be ~0, got {zero_kl}");

        // 2. Forward + backward + .cbin v5 W8 & W4Group32 export for all 3 compact student presets.
        let students = [
            ("160x2", V4Config::student_160x2()),
            ("128x2", V4Config::student_128x2()),
            ("96x2", V4Config::student_96x2()),
        ];

        let n_ent = 8usize;
        let n_act = 6usize;
        for (idx, (name, cfg)) in students.iter().enumerate() {
            let model = V4Model::<B>::new(*cfg, &device);
            let (ent, mask, pairs, goal, acts, ai, ti) =
                make_v4_inputs(cfg, n_ent, n_act, 10_900 + idx as u64);

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent.clone(), [1, n_ent, cfg.entity_dim]),
                &device,
            );
            let mask_t =
                Tensor::<B, 2>::from_data(TensorData::new(mask.clone(), [1, n_ent]), &device);
            let pairs_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(
                    pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(),
                    [1, n_ent, n_ent],
                ),
                &device,
            );
            let goal_t = Tensor::<B, 2>::from_data(
                TensorData::new(goal.clone(), [1, cfg.goal_dim]),
                &device,
            );
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(acts.clone(), [1, n_act, cfg.action_dim]),
                &device,
            );
            let ai_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(ai.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            );
            let ti_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(ti.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            );

            let out = model.forward(ent_t, mask_t, pairs_t, Some(goal_t), act_t, ai_t, ti_t);
            let teacher_pol = Tensor::<B, 2>::from_data(
                TensorData::new(vec![0.8f32, -0.3, 0.5, 1.2, -0.7, 99.0], [1, n_act]),
                &device,
            );
            let act_mask = Tensor::<B, 2>::from_data(
                TensorData::new(vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0], [1, n_act]),
                &device,
            );

            let kl = masked_t2_kl_loss(
                out.policy_q.policy_logits.clone(),
                teacher_pol,
                act_mask,
                2.0,
            );
            let kl_val = kl.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(kl_val.is_finite() && kl_val >= 0.0, "{name} KL invalid: {kl_val}");

            let loss = kl
                + (out.value.hl_logits.clone() * out.value.hl_logits).mean()
                + (out.policy_q.sibling_q.clone() * out.policy_q.sibling_q).mean();
            let grads = loss.backward();
            let enc_g = model
                .enc_linear
                .weight
                .grad(&grads)
                .expect("enc_linear grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert!(enc_g.iter().all(|v| v.is_finite()));
            assert!(enc_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-7);

            // Roundtrip Burn -> .cbin v5 W8 & W4Group32 -> CpuV4VnniNet.
            let p_w8 = std::env::temp_dir().join(format!("cortex_wave10_burn_{name}_w8.cbin"));
            let p_w4 = std::env::temp_dir().join(format!("cortex_wave10_burn_{name}_w4.cbin"));
            model
                .save_cbin_v5_compressed(&p_w8, CbinFormat::W8)
                .expect("burn save W8");
            model
                .save_cbin_v5_compressed(&p_w4, CbinFormat::W4Group32)
                .expect("burn save W4G32");
            let loaded_w8 = load_cbin_v5_vnni(&p_w8, Some(cfg.schema_hash)).expect("load W8");
            let loaded_w4 = load_cbin_v5_vnni(&p_w4, Some(cfg.schema_hash)).expect("load W4");
            let mut sc = CpuV4VnniScratch::for_config(cfg, n_ent, n_act, 2);
            loaded_w8.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
            assert!(loaded_w8.forward_value(&mut sc).value_unit.is_finite());
            loaded_w4.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
            assert!(loaded_w4.forward_value(&mut sc).value_unit.is_finite());
            let _ = std::fs::remove_file(&p_w8);
            let _ = std::fs::remove_file(&p_w4);
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_gpu_ema_updates_all_weights_including_smolgen_and_survival_head() {
        use burn_ndarray::NdArray;
        use burn_core::module::Param;
        use burn_core::tensor::{Tensor, TensorData};

        type B = NdArray<f32>;
        let device = Default::default();
        let cfg = V4Config::student_96x2().with_smolgen(true);

        let mut base = V4Model::<B>::new(cfg, &device);
        let mut online = V4Model::<B>::new(cfg, &device);
        // Set distinctive non-zero pair_table_dyn, smolgen_proj, and survival_head on online
        // so EMA blending is verified on every optional and training-only submodule.
        let ptd_dims = online.pair_table_dyn.as_ref().unwrap().val().dims();
        let ptd_len: usize = ptd_dims.iter().product();
        online.pair_table_dyn = Some(Param::initialized(
            online.pair_table_dyn.as_ref().unwrap().id,
            Tensor::<B, 3>::from_data(TensorData::new(vec![2.0f32; ptd_len], ptd_dims), &device),
        ));
        if let Some(ref mut sg) = online.layers[0].smolgen_proj {
            let dims = sg.weight.val().dims();
            let len: usize = dims.iter().product();
            sg.weight = Param::initialized(
                sg.weight.id,
                Tensor::<B, 2>::from_data(TensorData::new(vec![1.5f32; len], dims), &device),
            );
        }
        let sh_dims = online.survival_head.weight.val().dims();
        let sh_len: usize = sh_dims.iter().product();
        base.survival_head.weight = Param::initialized(
            base.survival_head.weight.id,
            Tensor::<B, 2>::from_data(TensorData::new(vec![0.0f32; sh_len], sh_dims), &device),
        );
        online.survival_head.weight = Param::initialized(
            online.survival_head.weight.id,
            Tensor::<B, 2>::from_data(TensorData::new(vec![4.0f32; sh_len], sh_dims), &device),
        );

        let w_init = base.flatten_weights();
        let w_online = online.flatten_weights();

        let mut ema = V4GpuEma::new(base);
        assert_eq!(ema.steps(), 0);
        assert!(!ema.inner().is_qat());
        ema.set_qat(true);
        assert!(ema.inner().is_qat());

        let decay = 0.995f32;
        ema.update(&online, decay);
        assert_eq!(ema.steps(), 1);

        // Step 1 warmup ramp: eff_decay = min(0.995, 2/11) = 2/11.
        let eff = decay.min(2.0 / 11.0);
        let one_minus = 1.0 - eff;
        let w_after = ema.inner().flatten_weights();
        let max_err = w_after
            .iter()
            .zip(w_init.iter().zip(w_online.iter()))
            .map(|(&got, (&a, &b))| (got - (a * eff + b * one_minus)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "V4GpuEma flat weight blend drift: {max_err}");

        // Verify training-only survival_head also blended with exact eff_decay.
        let sh_vals = ema
            .inner()
            .survival_head
            .weight
            .val()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let expected_sh = 4.0 * one_minus;
        assert!(
            sh_vals.iter().all(|&v| (v - expected_sh).abs() < 1e-5),
            "survival_head EMA mismatch: got {}, expected {expected_sh}",
            sh_vals[0]
        );

        // to_cpu_v4 matches inner().to_cpu_v4() bit-for-bit.
        assert_eq!(ema.to_cpu_v4().weights(), ema.inner().to_cpu_v4().weights());
    }

    #[test]
    fn wave12_w8_u7_edge_shapes_bit_exact() {
        let backends = wave8_supported_vnni_backends();
        let tiers = v4_supported_tiers();
        let mut rng = SplitMix64::new(0x12_0001);

        // 1. Edge shapes N=1..=8, K=15/16/17/192/512, O=1/7/8/9/31/32/33/63/64/65, +/-bias,
        //    plus constant, signed-zero, exact .5 tie, extreme finite/overflow, and NaN rows.
        for &k in &[15usize, 16, 17, 192, 512] {
            let k_pad4 = k.div_ceil(4) * 4;
            for &o in &[1usize, 7, 8, 9, 31, 32, 33, 63, 64, 65] {
                let mut w: Vec<f32> = (0..k * o)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                    .collect();
                for kk in 0..k {
                    w[kk * o] = if (kk % 4) < 2 { 1.0 } else { -1.0 };
                }
                let w_q = v4_vnni::PackedI8Matrix::from_f32(&w, k, o);
                let bias: Vec<f32> = (0..o).map(|_| rng.next_f32() * 0.4 - 0.2).collect();

                for n in 1usize..=8 {
                    let mut x: Vec<f32> = (0..n * k)
                        .map(|_| rng.next_f32() * 4.0 - 2.0)
                        .collect();
                    // Row 0: exact .5 tie stress (scale = 1.0 -> half-integers hit round_ties_even)
                    for (kk, slot) in x.iter_mut().enumerate().take(k) {
                        *slot = match kk {
                            0 => 0.0,
                            1 => 127.0,
                            _ => ((kk % 126) as f32) + 0.5,
                        };
                    }
                    if n >= 2 {
                        // Row 1: constant non-zero row (range = 0)
                        x[k..2 * k].fill(0.75);
                    }
                    if n >= 3 {
                        // Row 2: signed-zero mix (-0.0 and +0.0)
                        for kk in 0..k {
                            x[2 * k + kk] = if kk % 2 == 0 { -0.0 } else { 0.0 };
                        }
                    }
                    if n >= 4 {
                        // Row 3: NaN at non-zero index (must trigger nonfinite -> (0, 0) & zero u7)
                        x[3 * k + (k / 2)] = f32::NAN;
                    }
                    if n >= 5 {
                        // Row 4: extreme finite values whose range overflows to +inf
                        x[4 * k] = -3.0e38;
                        x[4 * k + 1] = 3.0e38;
                    }
                    if n >= 6 {
                        // Row 5: NaN at index 0
                        x[5 * k] = f32::NAN;
                    }
                    if n >= 7 {
                        // Row 6: +/-inf
                        x[6 * k] = f32::NEG_INFINITY;
                        x[6 * k + 1] = 1.0;
                    }
                    if n >= 8 {
                        // Row 7: large finite non-overflowing range
                        x[7 * k] = -1.0e38;
                        x[7 * k + 1] = 1.0e38;
                    }

                    let mut u7_ref = vec![0u8; n * k_pad4];
                    let mut sc_ref = vec![0.0f32; n];
                    let mut mn_ref = vec![0.0f32; n];
                    v4_vnni::quantize_activations_u7(
                        VnniBackend::Scalar,
                        n,
                        k,
                        &x,
                        &mut u7_ref,
                        &mut sc_ref,
                        &mut mn_ref,
                    );
                    assert!(u7_ref.iter().all(|&v| v <= 127));
                    if n >= 3 {
                        assert_eq!(mn_ref[2].to_bits(), 0.0f32.to_bits(), "signed-zero must normalize to +0.0");
                        assert_eq!(sc_ref[2].to_bits(), 0.0f32.to_bits());
                    }
                    if n >= 4 {
                        assert_eq!(sc_ref[3].to_bits(), 0.0f32.to_bits());
                        assert_eq!(mn_ref[3].to_bits(), 0.0f32.to_bits());
                        assert!(u7_ref[3 * k_pad4..4 * k_pad4].iter().all(|&v| v == 0));
                    }
                    if n >= 5 {
                        assert!(
                            sc_ref[4].is_finite() && sc_ref[4] > 0.0,
                            "wide finite span [-3e38, 3e38] must produce finite positive scale, got {}",
                            sc_ref[4]
                        );
                        assert_eq!(mn_ref[4].to_bits(), (-3.0e38f32).to_bits());
                        assert_eq!(u7_ref[4 * k_pad4], 0);
                        assert_eq!(u7_ref[4 * k_pad4 + 1], 127);
                    }

                    let mut i32_ref = vec![0i32; n * o];
                    let mut f32_ref = vec![0.0f32; n * o];
                    let mut f32_b_ref = vec![0.0f32; n * o];
                    v4_vnni::gemm_w8u7_i32(VnniBackend::Scalar, n, &w_q, &u7_ref, &mut i32_ref);
                    v4_vnni::gemm_w8u7(
                        VnniBackend::Scalar,
                        n,
                        &w_q,
                        &u7_ref,
                        &sc_ref,
                        &mn_ref,
                        None,
                        &mut f32_ref,
                    );
                    v4_vnni::gemm_w8u7(
                        VnniBackend::Scalar,
                        n,
                        &w_q,
                        &u7_ref,
                        &sc_ref,
                        &mn_ref,
                        Some(&bias),
                        &mut f32_b_ref,
                    );

                    for &b in &backends {
                        if b == VnniBackend::Scalar {
                            continue;
                        }
                        let mut u7_b = vec![0u8; n * k_pad4];
                        let mut sc_b = vec![0.0f32; n];
                        let mut mn_b = vec![0.0f32; n];
                        v4_vnni::quantize_activations_u7(
                            b, n, k, &x, &mut u7_b, &mut sc_b, &mut mn_b,
                        );
                        assert_eq!(u7_b, u7_ref, "Wave12 {b:?} u7 mismatch N={n} K={k}");
                        for r in 0..n {
                            assert_eq!(
                                sc_b[r].to_bits(),
                                sc_ref[r].to_bits(),
                                "Wave12 {b:?} scale bits mismatch row={r} N={n} K={k}"
                            );
                            assert_eq!(
                                mn_b[r].to_bits(),
                                mn_ref[r].to_bits(),
                                "Wave12 {b:?} min bits mismatch row={r} N={n} K={k}"
                            );
                        }

                        let mut i32_b = vec![0i32; n * o];
                        v4_vnni::gemm_w8u7_i32(b, n, &w_q, &u7_b, &mut i32_b);
                        assert_eq!(i32_b, i32_ref, "Wave12 {b:?} RAW_I32 mismatch N={n} K={k} O={o}");

                        let mut f32_b = vec![0.0f32; n * o];
                        v4_vnni::gemm_w8u7(b, n, &w_q, &u7_b, &sc_b, &mn_b, None, &mut f32_b);
                        for idx in 0..n * o {
                            assert_eq!(
                                f32_b[idx].to_bits(),
                                f32_ref[idx].to_bits(),
                                "Wave12 {b:?} f32(no-bias) bits mismatch idx={idx} N={n} K={k} O={o}"
                            );
                        }

                        let mut f32_bb = vec![0.0f32; n * o];
                        v4_vnni::gemm_w8u7(
                            b,
                            n,
                            &w_q,
                            &u7_b,
                            &sc_b,
                            &mn_b,
                            Some(&bias),
                            &mut f32_bb,
                        );
                        for idx in 0..n * o {
                            assert_eq!(
                                f32_bb[idx].to_bits(),
                                f32_b_ref[idx].to_bits(),
                                "Wave12 {b:?} f32(+bias) bits mismatch idx={idx} N={n} K={k} O={o}"
                            );
                        }
                    }
                }
            }
        }

        // 2. Row-level fused helpers (*_row_with_minmax + quantize_row_u7_with_extrema) match
        //    separate FP32 op + quantize_activations_u7 bit-for-bit across all tiers & backends.
        for &tier in &tiers {
            for &d in &[16usize, 48, 192, 512] {
                let x: Vec<f32> = (0..d).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
                let gamma: Vec<f32> = (0..d).map(|_| rng.next_f32() + 0.5).collect();
                let fg: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
                let fb: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
                let gate_up: Vec<f32> = (0..2 * d).map(|_| rng.next_f32() * 4.0 - 2.0).collect();

                let mut ref_rn = vec![0.0f32; d];
                let mut fused_rn = vec![0.0f32; d];
                simd::rms_norm_into(tier, &x, &gamma, RMS_NORM_EPS, &mut ref_rn);
                let (rn_mn, rn_mx) =
                    simd::rms_norm_row_with_minmax(tier, &x, &gamma, RMS_NORM_EPS, &mut fused_rn);
                assert_eq!(
                    fused_rn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_rn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rms_norm_row_with_minmax FP32 bits mismatch tier={tier:?} d={d}"
                );

                let mut ref_rnf = vec![0.0f32; d];
                let mut fused_rnf = vec![0.0f32; d];
                simd::rms_norm_film_into(tier, &x, &gamma, &fg, &fb, RMS_NORM_EPS, &mut ref_rnf);
                let (rnf_mn, rnf_mx) = simd::rms_norm_film_row_with_minmax(
                    tier,
                    &x,
                    &gamma,
                    &fg,
                    &fb,
                    RMS_NORM_EPS,
                    &mut fused_rnf,
                );
                assert_eq!(
                    fused_rnf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_rnf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rms_norm_film_row_with_minmax FP32 bits mismatch tier={tier:?} d={d}"
                );

                let mut ref_sw = vec![0.0f32; d];
                let mut fused_sw = vec![0.0f32; d];
                simd::swiglu_into(tier, &gate_up, &mut ref_sw);
                let (sw_mn, sw_mx) = simd::swiglu_row_with_minmax(tier, &gate_up, &mut fused_sw);
                assert_eq!(
                    fused_sw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_sw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "swiglu_row_with_minmax FP32 bits mismatch tier={tier:?} d={d}"
                );

                for (name, row_f32, mn, mx) in [
                    ("rms_norm", &fused_rn[..], rn_mn, rn_mx),
                    ("rms_norm_film", &fused_rnf[..], rnf_mn, rnf_mx),
                    ("swiglu", &fused_sw[..], sw_mn, sw_mx),
                ] {
                    let k_pad4 = d.div_ceil(4) * 4;
                    let mut u7_ref = vec![0u8; k_pad4];
                    let mut sc_ref = [0.0f32; 1];
                    let mut mn_ref = [0.0f32; 1];
                    v4_vnni::quantize_activations_u7(
                        VnniBackend::Scalar,
                        1,
                        d,
                        row_f32,
                        &mut u7_ref,
                        &mut sc_ref,
                        &mut mn_ref,
                    );
                    for &b in &backends {
                        let mut u7_f = vec![0u8; k_pad4];
                        let mut sc_f = 0.0f32;
                        let mut mn_f = 0.0f32;
                        v4_vnni::quantize_row_u7_with_extrema(
                            b, d, k_pad4, row_f32, mn, mx, &mut u7_f, &mut sc_f, &mut mn_f,
                        );
                        assert_eq!(u7_f, u7_ref, "fused {name} {tier:?}/{b:?} d={d} u7 mismatch");
                        assert_eq!(sc_f.to_bits(), sc_ref[0].to_bits());
                        assert_eq!(mn_f.to_bits(), mn_ref[0].to_bits());
                    }
                }
            }
        }

        // 3. avx512::gemm_packed64 n == 1 GEMV fast path parity across 1x128 + 64 + <64 tails.
        for &d_in in &[16usize, 63, 192] {
            for &d_out in &[16usize, 64, 80, 128, 144, 192, 256, 320] {
                let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let w: Vec<f32> = (0..d_in * d_out).map(|_| rng.next_f32() - 0.5).collect();
                let b: Vec<f32> = (0..d_out).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
                let wp = simd::pack_matrix_o64(&w, d_in, d_out);

                let mut out_ref = vec![0.0f32; d_out];
                simd::gemm_packed64(
                    SimdTier::Scalar,
                    1,
                    d_in,
                    d_out,
                    &x,
                    wp.as_slice(),
                    &b,
                    &mut out_ref,
                );
                for &tier in &tiers {
                    if tier == SimdTier::Scalar {
                        continue;
                    }
                    let mut out_t = vec![0.0f32; d_out];
                    simd::gemm_packed64(
                        tier,
                        1,
                        d_in,
                        d_out,
                        &x,
                        wp.as_slice(),
                        &b,
                        &mut out_t,
                    );
                    let max_err = out_t
                        .iter()
                        .zip(out_ref.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err < 1e-5,
                        "gemm_packed64 n=1 {tier:?} K={d_in} O={d_out} max_err={max_err}"
                    );
                }
            }
        }

        // 4. Full CpuV4VnniNet bit-exact to_bits() across all backends (+/-FiLM, +/-Smolgen, odd N).
        let mut cfg_no_film = V4Config::student_96x2();
        cfg_no_film.goal_dim = 0;
        let configs = [
            ("film_static", make_v4_net_with_active_film(V4Config::student_96x2(), 1201)),
            ("nofilm_static", CpuV4Net::deterministic_init(cfg_no_film, 1202).expect("init")),
            (
                "film_smolgen",
                make_v4_net_with_active_smolgen(V4Config::student_96x2().with_smolgen(true), 1203),
            ),
        ];
        for (label, fp32) in &configs {
            let cfg = *fp32.config();
            let vnni_base = CpuV4VnniNet::from_cpu_v4(fp32.clone());
            let vnni_ref = vnni_base.clone().with_backend(VnniBackend::Scalar);
            for &(n_ent, n_act) in &[(1usize, 1usize), (5, 3), (7, 6)] {
                let (ent, mask, pairs, goal, acts, ai, ti) =
                    make_v4_inputs(&cfg, n_ent, n_act, 1250 + n_ent as u64);
                let mut sc_ref = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
                vnni_ref.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ref);
                let v_ref = vnni_ref.forward_value(&mut sc_ref);
                let hl_ref = sc_ref.hl_logits().to_vec();
                let tok_ref = sc_ref.active_tokens().to_vec();
                let (p_ref, q_ref) = vnni_ref.forward_policy_q(&acts, &ai, &ti, &mut sc_ref);
                let (p_ref, q_ref) = (p_ref.to_vec(), q_ref.to_vec());

                for &b in &backends {
                    if b == VnniBackend::Scalar {
                        continue;
                    }
                    let vnni_b = vnni_base.clone().with_backend(b);
                    let mut sc_b = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
                    vnni_b.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_b);
                    let v_b = vnni_b.forward_value(&mut sc_b);
                    let hl_b = sc_b.hl_logits().to_vec();
                    let tok_b = sc_b.active_tokens().to_vec();
                    let (p_b, q_b) = vnni_b.forward_policy_q(&acts, &ai, &ti, &mut sc_b);

                    assert_eq!(
                        v_b.value_unit.to_bits(),
                        v_ref.value_unit.to_bits(),
                        "Wave12 {label} {b:?} N={n_ent} value_unit bits mismatch"
                    );
                    for i in 0..v_ref.aux_probs_len as usize {
                        assert_eq!(v_b.aux_probs[i].to_bits(), v_ref.aux_probs[i].to_bits());
                    }
                    for i in 0..v_ref.aux_scalars_len as usize {
                        assert_eq!(v_b.aux_scalars[i].to_bits(), v_ref.aux_scalars[i].to_bits());
                    }
                    assert_eq!(
                        hl_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        hl_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "Wave12 {label} {b:?} N={n_ent} hl_logits bits mismatch"
                    );
                    assert_eq!(
                        tok_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        tok_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "Wave12 {label} {b:?} N={n_ent} tokens bits mismatch"
                    );
                    assert_eq!(
                        p_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        p_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "Wave12 {label} {b:?} N={n_ent} policy bits mismatch"
                    );
                    assert_eq!(
                        q_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        q_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "Wave12 {label} {b:?} N={n_ent} sibling_q bits mismatch"
                    );
                }
            }
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave13_tactical_pair_lut_exhaustive_grad_ema_and_record() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_core::module::{AutodiffModule, Module};
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        // 1. Tactical model initializes constant [2304, 32] untracked LUT; non-tactical leaves None.
        let cfg_tact = V4Config {
            entity_dim: 12,
            action_dim: 10,
            goal_dim: 6,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
            d_pol: 16,
            n_pol_heads: 2,
            pair_buckets: PAIR_BUCKETS_TACTICAL,
            hl_bins: 7,
            aux_probs: 2,
            aux_scalars: 2,
            schema_hash: 0,
            has_smolgen: true,
        };
        let cfg_nontact = V4Config::for_domain(12, 10, 6, 8, 16, 2, 2, 16, 16);
        let init_cpu = make_v4_net_with_active_smolgen(cfg_tact, 13_001);
        let model = V4Model::<B>::new(cfg_tact, &device)
            .load_weights_from_flat(init_cpu.weights(), &device)
            .expect("load weights");
        let lut = model
            .tactical_pair_lut
            .as_ref()
            .expect("tactical_pair_lut must exist for pair_buckets == 32");
        assert_eq!(lut.dims(), [PAIR_JOINT_COUNT_TACTICAL, PAIR_BUCKETS_TACTICAL]);
        assert!(!lut.is_require_grad(), "tactical_pair_lut must stay untracked");

        let model_nt = V4Model::<B>::new(cfg_nontact, &device);
        assert!(model_nt.tactical_pair_lut.is_none());

        // LUT is not counted as trainable params (num_params == config.param_count + survival_head).
        let survival_params = cfg_tact.d_model * 3 + 3;
        assert_eq!(model.num_params(), cfg_tact.param_count() + survival_params);

        // 2. Exhaustive verification of ALL 2304 codes + negative/OOB clamping on both LUT1 & LUT2.
        let all_codes: Vec<i32> = (0..PAIR_JOINT_COUNT_TACTICAL as i32).collect();
        let codes_t = Tensor::<B, 3, Int>::from_data(TensorData::new(all_codes, [1, 48, 48]), &device);
        let (pb1, pb2_opt) = model.gather_pair_biases(codes_t);
        let pb2 = pb2_opt.expect("Smolgen must return pb2");
        let pb1_v = pb1.clone().into_data().to_vec::<f32>().unwrap();
        let pb2_v = pb2.clone().into_data().to_vec::<f32>().unwrap();

        let layout = cfg_tact.layout();
        let w = init_cpu.weights();
        let ref_lut1 = PairBiasSpec::bake_lut(
            &w[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len],
            cfg_tact.n_layers,
            cfg_tact.n_heads,
            cfg_tact.pair_buckets,
        );
        let ptd_sl = layout.pair_table_dyn.expect("pair_table_dyn");
        let ref_lut2 = PairBiasSpec::bake_lut(
            &w[ptd_sl.off..ptd_sl.off + ptd_sl.len],
            cfg_tact.n_layers,
            cfg_tact.n_heads,
            cfg_tact.pair_buckets,
        );

        let mut max_all_err = 0.0f32;
        for l in 0..cfg_tact.n_layers {
            for h in 0..cfg_tact.n_heads {
                let lh = l * cfg_tact.n_heads + h;
                for code in 0..PAIR_JOINT_COUNT_TACTICAL {
                    let idx = lh * PAIR_JOINT_COUNT_TACTICAL + code;
                    max_all_err = max_all_err.max((pb1_v[idx] - ref_lut1[idx]).abs());
                    max_all_err = max_all_err.max((pb2_v[idx] - ref_lut2[idx]).abs());
                }
            }
        }
        assert!(
            max_all_err < 1e-6,
            "all-2304 gather_pair_biases drift {max_all_err:.3e} >= 1e-6"
        );

        // Out-of-range clamping: negative clamps to 0, >=2304 clamps to 2303.
        let oob_codes = vec![-17i32, -1, 0, 2303, 2304, 999_999, 42, 1234, 2303];
        let oob_clamped = [0usize, 0, 0, 2303, 2303, 2303, 42, 1234, 2303];
        let oob_t = Tensor::<B, 3, Int>::from_data(TensorData::new(oob_codes, [1, 3, 3]), &device);
        let (opb1, opb2) = model.gather_pair_biases(oob_t);
        let opb1_v = opb1.into_data().to_vec::<f32>().unwrap();
        let opb2_v = opb2.unwrap().into_data().to_vec::<f32>().unwrap();
        for l in 0..cfg_tact.n_layers {
            for h in 0..cfg_tact.n_heads {
                let lh = l * cfg_tact.n_heads + h;
                for (pos, &c_exp) in oob_clamped.iter().enumerate() {
                    let got1 = opb1_v[lh * 9 + pos];
                    let exp1 = ref_lut1[lh * PAIR_JOINT_COUNT_TACTICAL + c_exp];
                    let got2 = opb2_v[lh * 9 + pos];
                    let exp2 = ref_lut2[lh * PAIR_JOINT_COUNT_TACTICAL + c_exp];
                    assert!((got1 - exp1).abs() < 1e-6, "OOB pb1 mismatch at pos={pos}");
                    assert!((got2 - exp2).abs() < 1e-6, "OOB pb2 mismatch at pos={pos}");
                }
            }
        }

        // 3. Exact autodiff gradient parity on pair_table & pair_table_dyn vs analytic indicator sum.
        let mut rng = SplitMix64::new(13_002);
        let weights1: Vec<f32> = (0..pb1_v.len()).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let weights2: Vec<f32> = (0..pb2_v.len()).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let w1_t = Tensor::<B, 5>::from_data(
            TensorData::new(weights1.clone(), [cfg_tact.n_layers, 1, cfg_tact.n_heads, 48, 48]),
            &device,
        );
        let w2_t = Tensor::<B, 5>::from_data(
            TensorData::new(weights2.clone(), [cfg_tact.n_layers, 1, cfg_tact.n_heads, 48, 48]),
            &device,
        );
        let grads = (pb1 * w1_t + pb2 * w2_t).sum().backward();
        let g1 = model
            .pair_table
            .grad(&grads)
            .expect("pair_table grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let g2 = model
            .pair_table_dyn
            .as_ref()
            .unwrap()
            .grad(&grads)
            .expect("pair_table_dyn grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let lh_tot = cfg_tact.n_layers * cfg_tact.n_heads;
        let mut exp_g1 = vec![0.0f32; lh_tot * PAIR_BUCKETS_TACTICAL];
        let mut exp_g2 = vec![0.0f32; lh_tot * PAIR_BUCKETS_TACTICAL];
        for lh in 0..lh_tot {
            for code in 0..PAIR_JOINT_COUNT_TACTICAL {
                let gw1 = weights1[lh * PAIR_JOINT_COUNT_TACTICAL + code];
                let gw2 = weights2[lh * PAIR_JOINT_COUNT_TACTICAL + code];
                let (base, sp) = PairBiasSpec::bucket_indices(code as u32);
                for b in base {
                    exp_g1[lh * PAIR_BUCKETS_TACTICAL + b] += gw1;
                    exp_g2[lh * PAIR_BUCKETS_TACTICAL + b] += gw2;
                }
                if let Some(s) = sp {
                    exp_g1[lh * PAIR_BUCKETS_TACTICAL + s] += gw1;
                    exp_g2[lh * PAIR_BUCKETS_TACTICAL + s] += gw2;
                }
            }
        }
        let max_g1_err = g1
            .iter()
            .zip(exp_g1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_g2_err = g2
            .iter()
            .zip(exp_g2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_g1_err < 1e-4, "pair_table grad mismatch {max_g1_err}");
        assert!(max_g2_err < 1e-4, "pair_table_dyn grad mismatch {max_g2_err}");

        // 3b. Split-K 3D broadcast matmul vs 2D (g=1) reference with nonuniform random weights:
        //     tactical static & Smolgen (B=4, N=6), N=1 fallback (B=4, N=1 and B=1, N=1), and
        //     generic non-tactical pair_buckets branch (B=4, N=5).
        for &has_sg in &[false, true] {
            let cfg_sk = cfg_tact.with_smolgen(has_sg);
            let cpu_sk = if has_sg {
                make_v4_net_with_active_smolgen(cfg_sk, 13_010 + has_sg as u64)
            } else {
                make_v4_net_with_active_film(cfg_sk, 13_010 + has_sg as u64)
            };
            let m_sk = V4Model::<B>::new(cfg_sk, &device)
                .load_weights_from_flat(cpu_sk.weights(), &device)
                .expect("load sk model");
            // Batched Transaction flatten_weights_into must match CBIN flat order bit-for-bit.
            assert_eq!(m_sk.flatten_weights(), cpu_sk.weights());

            let (b_sk, n_sk) = (4usize, 6usize);
            let codes_sk: Vec<i32> = (0..b_sk * n_sk * n_sk)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let codes_sk_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(codes_sk, [b_sk, n_sk, n_sk]),
                &device,
            );
            let out_len = cfg_sk.n_layers * b_sk * cfg_sk.n_heads * n_sk * n_sk;
            let rw1: Vec<f32> = (0..out_len).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let rw2: Vec<f32> = (0..out_len).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let rw1_t = Tensor::<B, 5>::from_data(
                TensorData::new(rw1, [cfg_sk.n_layers, b_sk, cfg_sk.n_heads, n_sk, n_sk]),
                &device,
            );
            let rw2_t = Tensor::<B, 5>::from_data(
                TensorData::new(rw2, [cfg_sk.n_layers, b_sk, cfg_sk.n_heads, n_sk, n_sk]),
                &device,
            );

            let (ref1, ref2) = m_sk.gather_pair_biases_with_groups(codes_sk_t.clone(), Some(1));
            let ref_loss = match ref2.clone() {
                Some(r2) => (ref1.clone() * rw1_t.clone() + r2 * rw2_t.clone()).sum(),
                None => (ref1.clone() * rw1_t.clone()).sum(),
            };
            let ref_grads = ref_loss.backward();
            let ref_g1 = m_sk.pair_table.grad(&ref_grads).unwrap().into_data().to_vec::<f32>().unwrap();

            let (sk1, sk2) = m_sk.gather_pair_biases(codes_sk_t);
            let fwd_diff = ref1
                .into_data()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(sk1.clone().into_data().to_vec::<f32>().unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(fwd_diff < 1e-5, "Split-K fwd pb1 drift {fwd_diff} (smolgen={has_sg})");
            let sk_loss = match sk2.clone() {
                Some(s2) => (sk1 * rw1_t + s2 * rw2_t).sum(),
                None => (sk1 * rw1_t).sum(),
            };
            let sk_grads = sk_loss.backward();
            let sk_g1 = m_sk.pair_table.grad(&sk_grads).unwrap().into_data().to_vec::<f32>().unwrap();
            let g1_diff = ref_g1
                .iter()
                .zip(sk_g1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(g1_diff < 1e-4, "Split-K pair_table grad drift {g1_diff} (smolgen={has_sg})");
            if let (Some(r2), Some(s2)) = (ref2, sk2) {
                let fwd2_diff = r2
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .zip(s2.into_data().to_vec::<f32>().unwrap().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(fwd2_diff < 1e-5, "Split-K fwd pb2 drift {fwd2_diff}");
                let ref_g2 = m_sk.pair_table_dyn.as_ref().unwrap().grad(&ref_grads).unwrap().into_data().to_vec::<f32>().unwrap();
                let sk_g2 = m_sk.pair_table_dyn.as_ref().unwrap().grad(&sk_grads).unwrap().into_data().to_vec::<f32>().unwrap();
                let g2_diff = ref_g2
                    .iter()
                    .zip(sk_g2.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(g2_diff < 1e-4, "Split-K pair_table_dyn grad drift {g2_diff}");
            }

            // N=1 edge cases (bnn/b == 1 -> must fall back cleanly to 2D matmul, never k_chunk==1).
            for &b_edge in &[1usize, 4usize] {
                let edge_codes = Tensor::<B, 3, Int>::from_data(
                    TensorData::new(vec![42i32; b_edge], [b_edge, 1, 1]),
                    &device,
                );
                let (e1, e2) = m_sk.gather_pair_biases(edge_codes);
                let eloss = match e2 { Some(x) => e1.sum() + x.sum(), None => e1.sum() };
                let egrads = eloss.backward();
                assert!(m_sk.pair_table.grad(&egrads).is_some());
            }
        }

        // Generic non-tactical pair_buckets Split-K vs 2D gradient parity.
        let nt_codes: Vec<i32> = (0..4 * 5 * 5)
            .map(|_| (rng.next_u64() % cfg_nontact.pair_buckets as u64) as i32)
            .collect();
        let nt_codes_t = Tensor::<B, 3, Int>::from_data(TensorData::new(nt_codes, [4, 5, 5]), &device);
        let nt_w = Tensor::<B, 5>::from_data(
            TensorData::new(
                (0..cfg_nontact.n_layers * 4 * cfg_nontact.n_heads * 25)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect::<Vec<_>>(),
                [cfg_nontact.n_layers, 4, cfg_nontact.n_heads, 5, 5],
            ),
            &device,
        );
        let (nt_ref, _) = model_nt.gather_pair_biases_with_groups(nt_codes_t.clone(), Some(1));
        let (nt_sk, _) = model_nt.gather_pair_biases(nt_codes_t);
        let nt_ref_g = model_nt
            .pair_table
            .grad(&(nt_ref * nt_w.clone()).sum().backward())
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let nt_sk_g = model_nt
            .pair_table
            .grad(&(nt_sk * nt_w).sum().backward())
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let nt_g_diff = nt_ref_g
            .iter()
            .zip(nt_sk_g.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(nt_g_diff < 1e-4, "non-tactical Split-K grad drift {nt_g_diff}");

        // 4. Burn record roundtrip, .valid(), .to_device(), clone, and V4GpuEma + CpuV4Net parity.
        let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg_tact, 6, 5, 13_003);
        let run_model = |m: &V4Model<B>| {
            m.forward(
                Tensor::from_data(TensorData::new(ent.clone(), [1, 6, cfg_tact.entity_dim]), &device),
                Tensor::from_data(TensorData::new(mask.clone(), [1, 6]), &device),
                Tensor::from_data(
                    TensorData::new(pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(), [1, 6, 6]),
                    &device,
                ),
                Some(Tensor::from_data(TensorData::new(goal.clone(), [1, cfg_tact.goal_dim]), &device)),
                Tensor::from_data(TensorData::new(acts.clone(), [1, 5, cfg_tact.action_dim]), &device),
                Tensor::from_data(
                    TensorData::new(ai.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, 5]),
                    &device,
                ),
                Tensor::from_data(
                    TensorData::new(ti.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, 5]),
                    &device,
                ),
            )
        };
        let out_orig = run_model(&model);
        let rec = model.clone().into_record();
        let reloaded = V4Model::<B>::new(cfg_tact, &device).load_record(rec).to_device(&device);
        let out_rel = run_model(&reloaded);
        let hl_diff = out_orig
            .value
            .hl_logits
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(out_rel.value.hl_logits.into_data().to_vec::<f32>().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(hl_diff < 1e-6, "Burn record roundtrip drift: {hl_diff}");

        // .valid() inner-backend forward matches CpuV4Net.
        let valid_m = model.valid();
        let valid_out = valid_m.forward(
            Tensor::from_data(TensorData::new(ent.clone(), [1, 6, cfg_tact.entity_dim]), &device),
            Tensor::from_data(TensorData::new(mask.clone(), [1, 6]), &device),
            Tensor::from_data(
                TensorData::new(pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(), [1, 6, 6]),
                &device,
            ),
            Some(Tensor::from_data(TensorData::new(goal.clone(), [1, cfg_tact.goal_dim]), &device)),
            Tensor::from_data(TensorData::new(acts.clone(), [1, 5, cfg_tact.action_dim]), &device),
            Tensor::from_data(
                TensorData::new(ai.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, 5]),
                &device,
            ),
            Tensor::from_data(
                TensorData::new(ti.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, 5]),
                &device,
            ),
        );
        let valid_pol = valid_out.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();

        // V4GpuEma update + ParamId preservation + no autodiff tracking + CpuV4Net parity.
        let online_cpu = make_v4_net_with_active_smolgen(cfg_tact, 13_004);
        let online = V4Model::<B>::new(cfg_tact, &device)
            .load_weights_from_flat(online_cpu.weights(), &device)
            .expect("load online");
        let mut ema = V4GpuEma::new(model.clone());
        let orig_pt_id = ema.inner().pair_table.id;
        let orig_enc_id = ema.inner().enc_linear.weight.id;
        ema.update(&online, 0.99);
        assert_eq!(ema.inner().pair_table.id, orig_pt_id);
        assert_eq!(ema.inner().enc_linear.weight.id, orig_enc_id);
        assert!(
            !ema.inner().pair_table.val().is_require_grad(),
            "V4GpuEma::update must strip autodiff tracking to avoid graph accumulation"
        );
        assert!(!ema.inner().enc_linear.weight.val().is_require_grad());
        assert!(!ema.inner().survival_head.weight.val().is_require_grad());
        assert!(!ema.inner().pair_table_dyn.as_ref().unwrap().val().is_require_grad());
        let ema_out = run_model(ema.inner());
        let ema_pol = ema_out.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
        let ema_cpu = ema.to_cpu_v4();
        let mut sc = CpuV4Scratch::for_config(&cfg_tact, 6, 5, 2);
        ema_cpu.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
        let (cpu_ema_pol, _) = ema_cpu.forward_policy_q(&acts, &ai, &ti, &mut sc);
        let ema_diff = ema_pol
            .iter()
            .zip(cpu_ema_pol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(ema_diff < 1e-5, "V4GpuEma vs CpuV4Net policy drift: {ema_diff}");

        let orig_pol = out_orig.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
        let valid_diff = valid_pol
            .iter()
            .zip(orig_pol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(valid_diff < 1e-6, ".valid() drift: {valid_diff}");

        // 5. masked_t2_kl_loss single-log_softmax parity + masked & empty-row zero gradients.
        let s_raw = vec![
            0.3f32, -1.2, 2.1, -999.0, // row 0: 3 valid, 1 masked
            -5.0, 5.0, 0.1, 777.0,     // row 1: sharper logits, 1 masked
            1.0, 2.0, 3.0, 4.0,        // row 2: all masked (must contribute 0)
        ];
        let t_raw = vec![
            1.5f32, -0.5, 0.2, 1e6,
            -2.0, 4.5, 1.0, -1e6,
            0.5, -0.5, 0.5, -0.5,
        ];
        let m_raw = vec![
            1.0f32, 1.0, 1.0, 0.0,
            1.0, 1.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        let s_t = Tensor::<B, 2>::from_data(TensorData::new(s_raw.clone(), [3, 4]), &device).require_grad();
        let t_t = Tensor::<B, 2>::from_data(TensorData::new(t_raw.clone(), [3, 4]), &device);
        let m_t = Tensor::<B, 2>::from_data(TensorData::new(m_raw.clone(), [3, 4]), &device);
        let temp = 2.0f32;
        let kl_t = masked_t2_kl_loss(s_t.clone(), t_t, m_t, temp);
        let kl_got = kl_t.clone().into_data().to_vec::<f32>().unwrap()[0];

        // Pure f64 reference KL averaged across the 2 valid rows.
        let mut ref_sum = 0.0f64;
        for row in 0..2 {
            let off = row * 4;
            let sm = |xs: &[f32]| -> Vec<f64> {
                let scaled: Vec<f64> = xs[..3].iter().map(|&v| (v as f64) / (temp as f64)).collect();
                let mx = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scaled.iter().map(|&v| (v - mx).exp()).collect();
                let s: f64 = exps.iter().sum();
                exps.into_iter().map(|e| e / s).collect()
            };
            let pt = sm(&t_raw[off..off + 4]);
            let ps = sm(&s_raw[off..off + 4]);
            let kl_r: f64 = pt
                .iter()
                .zip(ps.iter())
                .map(|(&p, &q)| p * (p.ln() - q.ln()))
                .sum();
            ref_sum += kl_r * (temp as f64) * (temp as f64);
        }
        let kl_ref = (ref_sum / 2.0) as f32;
        assert!(
            (kl_got - kl_ref).abs() < 1e-5,
            "masked_t2_kl_loss mismatch: got={kl_got} ref={kl_ref}"
        );
        let kl_grads = kl_t.backward();
        let sg = s_t.grad(&kl_grads).expect("s grad").into_data().to_vec::<f32>().unwrap();
        assert!(sg.iter().all(|v| v.is_finite()));
        assert!(sg[3].abs() < 1e-7 && sg[7].abs() < 1e-7, "masked cols must have 0 grad");
        assert!(sg[8..12].iter().all(|v| v.abs() < 1e-7), "all-masked row must have 0 grad");
        assert!(sg[..3].iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-4);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave13_cuda_tactical_lut_smolgen_ema_and_kl() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use burn_core::module::{AutodiffModule, Module};
        use burn_core::tensor::{Int, Tensor, TensorData};

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        let cfg = V4Config::tactical_192x3().with_smolgen(true);
        let init_cpu = make_v4_net_with_active_smolgen(cfg, 13_5070);
        let model = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(init_cpu.weights(), &device)
            .expect("load CUDA Smolgen V4Model");

        assert_eq!(
            model.tactical_pair_lut.as_ref().expect("LUT").dims(),
            [PAIR_JOINT_COUNT_TACTICAL, PAIR_BUCKETS_TACTICAL]
        );

        let n_ent = 16usize;
        let n_act = 16usize;
        let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, n_ent, n_act, 13_5071);

        let out = model.forward(
            Tensor::from_data(TensorData::new(ent.clone(), [1, n_ent, cfg.entity_dim]), &device),
            Tensor::from_data(TensorData::new(mask.clone(), [1, n_ent]), &device),
            Tensor::from_data(
                TensorData::new(pairs.iter().map(|&c| c as i32).collect::<Vec<_>>(), [1, n_ent, n_ent]),
                &device,
            ),
            Some(Tensor::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device)),
            Tensor::from_data(TensorData::new(acts.clone(), [1, n_act, cfg.action_dim]), &device),
            Tensor::from_data(
                TensorData::new(ai.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            ),
            Tensor::from_data(
                TensorData::new(ti.iter().map(|&v| v as i32).collect::<Vec<_>>(), [1, n_act]),
                &device,
            ),
        );
        let g_pol = out.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap();
        let g_hl = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();

        let mut sc = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
        init_cpu.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc);
        let _ = init_cpu.forward_value(&mut sc);
        let c_hl = sc.hl_logits().to_vec();
        let (c_pol, _) = init_cpu.forward_policy_q(&acts, &ai, &ti, &mut sc);
        let max_d = g_pol
            .iter()
            .zip(c_pol.iter())
            .chain(g_hl.iter().zip(c_hl.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-3, "CUDA Smolgen LUT parity drift {max_d:.3e} >= 1e-3");

        // Record roundtrip + .valid() + V4GpuEma (no autodiff accumulation) + Transaction flatten on CUDA.
        assert_eq!(model.flatten_weights(), init_cpu.weights());
        let rec = model.clone().into_record();
        let _reloaded = V4Model::<B>::new(cfg, &device).load_record(rec);
        let _valid_m = model.valid();
        let mut ema = V4GpuEma::new(model.clone());
        let pt_id = ema.inner().pair_table.id;
        ema.update(&model, 0.995);
        assert_eq!(ema.steps(), 1);
        assert_eq!(ema.inner().pair_table.id, pt_id);
        assert!(!ema.inner().pair_table.val().is_require_grad());
        assert_eq!(ema.to_cpu_v4().param_count(), init_cpu.param_count());

        // CUDA Split-K vs 2D reference with nonuniform weights (B=8, N=16, Smolgen).
        let mut rng = SplitMix64::new(13_5072);
        let b_sk = 8usize;
        let sk_codes = Tensor::<B, 3, Int>::from_data(
            TensorData::new(
                (0..b_sk * n_ent * n_ent)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect::<Vec<_>>(),
                [b_sk, n_ent, n_ent],
            ),
            &device,
        );
        let sk_len = cfg.n_layers * b_sk * cfg.n_heads * n_ent * n_ent;
        let w1 = Tensor::<B, 5>::from_data(
            TensorData::new(
                (0..sk_len).map(|_| rng.next_f32() * 2.0 - 1.0).collect::<Vec<_>>(),
                [cfg.n_layers, b_sk, cfg.n_heads, n_ent, n_ent],
            ),
            &device,
        );
        let w2 = Tensor::<B, 5>::from_data(
            TensorData::new(
                (0..sk_len).map(|_| rng.next_f32() * 2.0 - 1.0).collect::<Vec<_>>(),
                [cfg.n_layers, b_sk, cfg.n_heads, n_ent, n_ent],
            ),
            &device,
        );
        let (r1, r2) = model.gather_pair_biases_with_groups(sk_codes.clone(), Some(1));
        let rg = (r1 * w1.clone() + r2.unwrap() * w2.clone()).sum().backward();
        let (s1, s2) = model.gather_pair_biases(sk_codes);
        let sg = (s1 * w1 + s2.unwrap() * w2).sum().backward();
        let g1_ref = model.pair_table.grad(&rg).unwrap().into_data().to_vec::<f32>().unwrap();
        let g1_sk = model.pair_table.grad(&sg).unwrap().into_data().to_vec::<f32>().unwrap();
        let g1_mag = g1_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let g1_err = g1_ref
            .iter()
            .zip(g1_sk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let g2_ref = model
            .pair_table_dyn
            .as_ref()
            .unwrap()
            .grad(&rg)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let g2_sk = model
            .pair_table_dyn
            .as_ref()
            .unwrap()
            .grad(&sg)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let g2_mag = g2_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let g2_err = g2_ref
            .iter()
            .zip(g2_sk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Scale by grad magnitude for 10-bit TF32 MMA (unnormalized sum over B*N*N = 2048).
        assert!(
            g1_err < 1e-3 * (1.0 + g1_mag),
            "CUDA Split-K pair_table grad drift {g1_err:.3e} (max_mag={g1_mag:.2e})"
        );
        assert!(
            g2_err < 1e-3 * (1.0 + g2_mag),
            "CUDA Split-K pair_table_dyn grad drift {g2_err:.3e} (max_mag={g2_mag:.2e})"
        );

        // masked_t2_kl_loss + backward on CUDA.
        let teacher = Tensor::<B, 2>::from_data(TensorData::new(vec![0.25f32; n_act], [1, n_act]), &device);
        let amask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; n_act], [1, n_act]), &device);
        let loss = masked_t2_kl_loss(out.policy_q.policy_logits, teacher, amask, 2.0)
            + out.value.hl_logits.sum()
            + out.policy_q.sibling_q.sum();
        let grads = loss.backward();
        assert!(model.pair_table.grad(&grads).is_some());
        assert!(model.pair_table_dyn.as_ref().unwrap().grad(&grads).is_some());
        assert!(model.enc_linear.weight.grad(&grads).is_some());
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "RTX 5070 Ti CUDA release benchmark (run with --release --features gpu-cuda -- --ignored --nocapture)"]
    #[test]
    fn wave13_cuda_v4_benchmark() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use burn_core::tensor::backend::Backend;
        use burn_core::tensor::{Int, Tensor, TensorData};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();

        // Reference pre-Wave13 tactical pair-bias gather (20-op div/mul/equal/cat + 2D padded GEMM).
        let old_gather_pair_biases = |model: &V4Model<B>, pair_codes: Tensor<B, 3, Int>| {
            let [b, n, _] = pair_codes.dims();
            let l = model.config.n_layers;
            let h = model.config.n_heads;
            let pb = model.config.pair_buckets;
            let lh = l * h;
            let bnn = b * n * n;
            let dev = pair_codes.device();
            let flat_codes = pair_codes.reshape([bnn]);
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
            let r16 = Tensor::<B, 1, Int>::arange(0..16, &dev).reshape([1, 16]);
            let r2 = Tensor::<B, 1, Int>::arange(0..2, &dev).reshape([1, 2]);
            let r9 = Tensor::<B, 1, Int>::arange(0..9, &dev).reshape([1, 9]);
            let indicator = Tensor::cat(
                vec![
                    dist.reshape([bnn, 1]).equal(r16).float(),
                    los.reshape([bnn, 1]).equal(r2.clone()).float(),
                    lof.reshape([bnn, 1]).equal(r2.clone()).float(),
                    faction.reshape([bnn, 1]).equal(r2).float(),
                    elev.reshape([bnn, 1]).equal(r9).float(),
                    special.reshape([bnn, 1]).float(),
                ],
                1,
            );
            let pt1_t = model.pair_table.val().reshape([lh, pb]).swap_dims(0, 1);
            if let Some(ref pt_dyn) = model.pair_table_dyn {
                let pt2_t = pt_dyn.val().reshape([lh, pb]).swap_dims(0, 1);
                let cols = 2 * lh;
                let pad_cols = cols.div_ceil(16) * 16;
                let combined = if pad_cols > cols {
                    Tensor::cat(vec![pt1_t, pt2_t, Tensor::<B, 2>::zeros([pb, pad_cols - cols], &dev)], 1)
                } else {
                    Tensor::cat(vec![pt1_t, pt2_t], 1)
                };
                let out_both = indicator.matmul(combined);
                let pb1 = out_both.clone().slice([0..bnn, 0..lh]).reshape([b, n, n, l, h]).permute([3, 0, 4, 1, 2]);
                let pb2 = out_both.slice([0..bnn, lh..cols]).reshape([b, n, n, l, h]).permute([3, 0, 4, 1, 2]);
                (pb1, Some(pb2))
            } else {
                let pad_lh = lh.div_ceil(16) * 16;
                let out_flat = if pad_lh > lh {
                    let pt_p = Tensor::cat(vec![pt1_t, Tensor::<B, 2>::zeros([pb, pad_lh - lh], &dev)], 1);
                    indicator.matmul(pt_p).slice([0..bnn, 0..lh])
                } else {
                    indicator.matmul(pt1_t)
                };
                (out_flat.reshape([b, n, n, l, h]).permute([3, 0, 4, 1, 2]), None)
            }
        };

        // Synchronized microbenchmark helper for gather_pair_biases (fwd+bwd, consumes grads).
        type GatherPairFn<'a, B> =
            dyn Fn(&V4Model<B>, Tensor<B, 3, Int>) -> (Tensor<B, 5>, Option<Tensor<B, 5>>) + 'a;
        let bench_gather = |model: &V4Model<B>,
                            pair_t: &Tensor<B, 3, Int>,
                            iters: usize,
                            f: &GatherPairFn<'_, B>|
         -> f64 {
            for _ in 0..4 {
                let (p1, p2) = f(model, pair_t.clone());
                let loss = match p2 { Some(x) => p1.sum() + x.sum(), None => p1.sum() };
                let grads = loss.backward();
                let g1 = model.pair_table.grad(&grads).expect("pt grad");
                let _ = g1.sum().into_data().to_vec::<f32>().unwrap();
                if let Some(ref ptd) = model.pair_table_dyn {
                    let g2 = ptd.grad(&grads).expect("ptd grad");
                    let _ = g2.sum().into_data().to_vec::<f32>().unwrap();
                }
            }
            B::sync(&device).expect("sync before gather");
            let t0 = Instant::now();
            let mut last_g = None;
            for _ in 0..iters {
                let (p1, p2) = f(model, pair_t.clone());
                let loss = match p2 { Some(x) => p1.sum() + x.sum(), None => p1.sum() };
                let grads = loss.backward();
                let g1 = model.pair_table.grad(&grads).expect("pt grad").sum();
                let g_tot = match &model.pair_table_dyn {
                    Some(ptd) => g1 + ptd.grad(&grads).expect("ptd grad").sum(),
                    None => g1,
                };
                last_g = Some(g_tot);
            }
            let chk = last_g.unwrap().into_data().to_vec::<f32>().unwrap()[0];
            assert!(chk.is_finite());
            B::sync(&device).expect("sync after gather");
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };

        let vram_status = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=utilization.gpu,memory.used,memory.free", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        let bs = 512usize;
        let ba = 32usize;
        for &has_smolgen in &[false, true] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let model = V4Model::<B>::new(cfg, &device);
            let tag = if has_smolgen { "smolgen" } else { "static" };

            for &bn in &[32usize, 64usize] {
                let mut rng = SplitMix64::new(13_900 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<B, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);

                // Full V4Model forward+backward step inputs.
                let ent_t = Tensor::<B, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    &device,
                );
                let mask_t = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<B, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<B, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    &device,
                );
                let ai_t = Tensor::<B, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let ti_t = Tensor::<B, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let t_pol = Tensor::<B, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                #[derive(Clone, Copy)]
                enum FullMode {
                    Old2d,
                    Wave13SplitK,
                    Current,
                }

                let bench_full = |mode: FullMode, steps: usize| -> f64 {
                    let run_once = || {
                        let o = match mode {
                            FullMode::Old2d => {
                                let (pb1, pb2) = old_gather_pair_biases(&model, pair_t.clone());
                                let tokens = model.forward_trunk_with_pair_biases(
                                    ent_t.clone(),
                                    mask_t.clone(),
                                    pb1,
                                    pb2,
                                    Some(goal_t.clone()),
                                );
                                let value = model.forward_value(&tokens);
                                let policy_q = model.forward_policy_q(
                                    &tokens,
                                    &mask_t,
                                    act_t.clone(),
                                    ai_t.clone(),
                                    ti_t.clone(),
                                );
                                V4Output { tokens, value, policy_q }
                            }
                            FullMode::Wave13SplitK => {
                                let (pb1, pb2) = model.gather_pair_biases(pair_t.clone());
                                let tokens = model.forward_trunk_with_pair_biases(
                                    ent_t.clone(),
                                    mask_t.clone(),
                                    pb1,
                                    pb2,
                                    Some(goal_t.clone()),
                                );
                                let value = model.forward_value(&tokens);
                                let policy_q = model.forward_policy_q(
                                    &tokens,
                                    &mask_t,
                                    act_t.clone(),
                                    ai_t.clone(),
                                    ti_t.clone(),
                                );
                                V4Output { tokens, value, policy_q }
                            }
                            FullMode::Current => model.forward(
                                ent_t.clone(),
                                mask_t.clone(),
                                pair_t.clone(),
                                Some(goal_t.clone()),
                                act_t.clone(),
                                ai_t.clone(),
                                ti_t.clone(),
                            ),
                        };
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let g_pt = model.pair_table.grad(&grads).expect("pt grad").sum();
                        let g_enc = model.enc_linear.weight.grad(&grads).expect("enc grad").sum();
                        match &model.pair_table_dyn {
                            Some(ptd) => {
                                let g_sg = model.layers[0]
                                    .smolgen_proj
                                    .as_ref()
                                    .expect("smolgen_proj")
                                    .weight
                                    .grad(&grads)
                                    .expect("sg grad")
                                    .sum();
                                g_pt + g_enc + ptd.grad(&grads).expect("ptd grad").sum() + g_sg
                            }
                            None => g_pt + g_enc,
                        }
                    };
                    for _ in 0..3 {
                        let chk = run_once().into_data().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                    }
                    B::sync(&device).expect("sync before full step");
                    let t0 = Instant::now();
                    let mut last = None;
                    for _ in 0..steps {
                        last = Some(run_once());
                    }
                    let v = last.unwrap().into_data().to_vec::<f32>().unwrap()[0];
                    assert!(v.is_finite());
                    B::sync(&device).expect("sync after full step");
                    t0.elapsed().as_secs_f64() * 1e3 / steps as f64
                };

                if has_smolgen {
                    // Run Wave 15B factorized FIRST on clean VRAM before any legacy 5D allocation.
                    let w15b_ms = bench_full(FullMode::Current, 10);
                    let w15b_vram = vram_status();
                    let w15b_sps = (bs as f64) * 1e3 / w15b_ms;
                    let w13_steps = if bn >= 64 { 3 } else { 10 };
                    let w13_ms = bench_full(FullMode::Wave13SplitK, w13_steps);
                    let w13_vram = vram_status();
                    let w13_sps = (bs as f64) * 1e3 / w13_ms;
                    eprintln!(
                        "[Wave15B SYNC CUDA 192x3 {tag} B={bs} N={bn} A={ba}] full_step(fwd+bwd): wave13_5d={w13_ms:.2}ms ({w13_sps:.0} s/s) -> wave15b_fac={w15b_ms:.2}ms ({w15b_sps:.0} s/s) ({:.2}x vs wave13)",
                        w13_ms / w15b_ms.max(1e-6),
                    );
                    eprintln!("  VRAM: wave15b=[{w15b_vram}] | wave13_5d=[{w13_vram}]");
                } else {
                    let iters = 15usize;
                    let old_ms = bench_gather(&model, &pair_t, iters, &|m, pc| old_gather_pair_biases(m, pc));
                    let lut_2d_ms = bench_gather(&model, &pair_t, iters, &|m, pc| m.gather_pair_biases_with_groups(pc, Some(1)));
                    let sk128_ms = bench_gather(&model, &pair_t, iters, &|m, pc| m.gather_pair_biases_with_groups(pc, Some(128)));
                    let sk256_ms = bench_gather(&model, &pair_t, iters, &|m, pc| m.gather_pair_biases_with_groups(pc, Some(256)));
                    let sk512_ms = bench_gather(&model, &pair_t, iters, &|m, pc| m.gather_pair_biases_with_groups(pc, Some(512)));
                    let default_ms = bench_gather(&model, &pair_t, iters, &|m, pc| m.gather_pair_biases(pc));
                    let old_step_ms = bench_full(FullMode::Old2d, 10);
                    let new_step_ms = bench_full(FullMode::Current, 10);
                    let stat_vram = vram_status();
                    let old_sps = (bs as f64) * 1e3 / old_step_ms;
                    let new_sps = (bs as f64) * 1e3 / new_step_ms;
                    eprintln!(
                        "[Wave13 SYNC CUDA 192x3 {tag} B={bs} N={bn} A={ba}] gather(fwd+bwd): old2d={old_ms:.2}ms | lut2d={lut_2d_ms:.2}ms | sk128={sk128_ms:.2}ms | sk256={sk256_ms:.2}ms | sk512={sk512_ms:.2}ms | def={default_ms:.2}ms ({:.2}x vs old2d)",
                        old_ms / default_ms.max(1e-6),
                    );
                    eprintln!(
                        "  full_step(fwd+bwd): old={old_step_ms:.2}ms ({old_sps:.0} s/s) -> new={new_step_ms:.2}ms ({new_sps:.0} s/s) ({:.2}x) | VRAM=[{stat_vram}]",
                        old_step_ms / new_step_ms.max(1e-6),
                    );
                }
            }

            // Benchmark batched Transaction flatten_weights_into on CUDA.
            let mut flat_buf = Vec::new();
            model.flatten_weights_into(&mut flat_buf);
            B::sync(&device).expect("sync before flatten");
            let t_fl = Instant::now();
            for _ in 0..5 {
                model.flatten_weights_into(&mut flat_buf);
            }
            B::sync(&device).expect("sync after flatten");
            let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3 / 5.0;
            eprintln!("  flatten_weights_into(Transaction, {tag}, {} params): {fl_ms:.2} ms", flat_buf.len());
        }
    }

    // -----------------------------------------------------------------------
    // Wave 15A — Multi-state batched CPU V4 inference (FP32 + VNNI)
    // -----------------------------------------------------------------------

    #[test]
    fn wave15_batch_eval_and_trunk_parity() {
        let tiers = v4_supported_tiers();
        let vnni_backends = wave8_supported_vnni_backends();

        // Exercise: (static + FiLM), (Smolgen + FiLM), (static + no FiLM), (Smolgen + no FiLM)
        let mut cfg_no_film = V4Config::student_96x2();
        cfg_no_film.goal_dim = 0;
        let cases: Vec<(&str, CpuV4Net)> = vec![
            (
                "192x3_static_film",
                make_v4_net_with_active_film(V4Config::tactical_192x3(), 15_001),
            ),
            (
                "192x3_smolgen_film",
                make_v4_net_with_active_smolgen(
                    V4Config::tactical_192x3().with_smolgen(true),
                    15_002,
                ),
            ),
            (
                "96x2_static_nofilm",
                CpuV4Net::deterministic_init(cfg_no_film, 15_003).expect("init nofilm"),
            ),
            (
                "96x2_smolgen_nofilm",
                make_v4_net_with_active_smolgen(cfg_no_film.with_smolgen(true), 15_004),
            ),
        ];

        // Mixed N_i pattern covering B=0, 1, 3, 4 (exact [12, 16, 24, 32]), 8, 13 (chunked!).
        let mixed_ns_full = [12usize, 16, 24, 32, 1, 7, 17, 32, 5, 19, 13, 8, 24];

        for (label, base_fp32) in &cases {
            let cfg = *base_fp32.config();
            let states_owned: Vec<_> = mixed_ns_full
                .iter()
                .enumerate()
                .map(|(i, &n_e)| make_v4_inputs(&cfg, n_e, 4, 15_100 + i as u64))
                .collect();
            let state_refs: Vec<V4StateRef<'_>> = states_owned
                .iter()
                .map(|(ent, mask, pairs, goal, _, _, _)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            // 1. CpuV4Net parity across all supported SimdTiers (Scalar, AVX2, AVX-512)
            for &tier in &tiers {
                let net = base_fp32.clone().with_tier(tier);
                let mut sc_single = CpuV4Scratch::for_config(&cfg, 32, 4, 2);
                let mut ref_vals = Vec::with_capacity(state_refs.len());
                let mut ref_tokens = Vec::with_capacity(state_refs.len());
                for s in &state_refs {
                    net.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_single);
                    ref_vals.push(net.forward_value(&mut sc_single));
                    ref_tokens.push(sc_single.active_tokens().to_vec());
                }

                // Intentionally set max_batch=4 so B=8 and B=13 exercise internal chunking!
                let mut b_scratch = CpuV4BatchScratch::for_net(&net, 4, 32);
                for &b in &[0usize, 1, 3, 4, 8, 13] {
                    let sub = &state_refs[..b];
                    let mut out = vec![
                        CpuV4Value {
                            value_unit: f32::NAN,
                            aux_probs: [0.0; MAX_V4_AUX_PROBS],
                            aux_probs_len: 0,
                            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                            aux_scalars_len: 0,
                        };
                        b
                    ];
                    net.eval_batch(sub, &mut b_scratch, &mut out);
                    for i in 0..b {
                        let d_val = (out[i].value_unit - ref_vals[i].value_unit).abs();
                        assert!(
                            d_val < 1e-5,
                            "Wave15 FP32 eval_batch {label} {tier:?} B={b} i={i}: value diff {d_val:.3e}"
                        );
                        assert_eq!(out[i].aux_probs_len, ref_vals[i].aux_probs_len);
                        for k in 0..out[i].aux_probs_len as usize {
                            let d_p = (out[i].aux_probs[k] - ref_vals[i].aux_probs[k]).abs();
                            assert!(
                                d_p < 1e-5,
                                "Wave15 FP32 eval_batch {label} {tier:?} B={b} i={i} aux_p[{k}]: diff {d_p:.3e}"
                            );
                        }
                        assert_eq!(out[i].aux_scalars_len, ref_vals[i].aux_scalars_len);
                        for k in 0..out[i].aux_scalars_len as usize {
                            let d_s = (out[i].aux_scalars[k] - ref_vals[i].aux_scalars[k]).abs();
                            assert!(
                                d_s < 1e-5,
                                "Wave15 FP32 eval_batch {label} {tier:?} B={b} i={i} aux_s[{k}]: diff {d_s:.3e}"
                            );
                        }
                    }

                    // Also verify forward_trunk_batch token parity.
                    net.forward_trunk_batch(sub, &mut b_scratch);
                    assert_eq!(b_scratch.batch_len(), b);
                    assert_eq!(b_scratch.offsets().len(), b + 1);
                    for (i, ref_tok) in ref_tokens.iter().enumerate().take(b) {
                        let got_toks = b_scratch.state_tokens(i);
                        assert_eq!(got_toks.len(), ref_tok.len());
                        let max_tok_d = got_toks
                            .iter()
                            .zip(ref_tok.iter())
                            .map(|(a, c)| (a - c).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_tok_d < 1e-5,
                            "Wave15 FP32 trunk_batch {label} {tier:?} B={b} i={i}: token diff {max_tok_d:.3e}"
                        );
                    }
                }
            }

            // 2. CpuV4VnniNet parity: bit-exact across ALL VnniBackends & vs eval_value_only,
            // < 1e-5 vs full forward_trunk+forward_value (final-layer query-0 pruning), and
            // BIT-EXACT forward_trunk_batch vs forward_trunk!
            let vnni_base = CpuV4VnniNet::from_cpu_v4(base_fp32.clone());
            let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
            let mut sc_v_single = CpuV4VnniScratch::for_config(&cfg, 32, 4, 2);
            let mut v_ref_vals = Vec::with_capacity(state_refs.len());
            let mut v_ref_val_only = Vec::with_capacity(state_refs.len());
            let mut v_ref_tokens = Vec::with_capacity(state_refs.len());
            for s in &state_refs {
                vnni_scalar.forward_trunk(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut sc_v_single,
                );
                v_ref_vals.push(vnni_scalar.forward_value(&mut sc_v_single));
                v_ref_tokens.push(sc_v_single.active_tokens().to_vec());
                v_ref_val_only.push(vnni_scalar.eval_value_only(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut sc_v_single,
                ));
            }

            for &backend in &vnni_backends {
                let vnni = vnni_base.clone().with_backend(backend);
                // Intentionally set max_batch=4 and max_chunk_tokens=48 to stress chunking on mixed N_i!
                let mut vb_scratch =
                    CpuV4VnniBatchScratch::for_net(&vnni, 4, 32).with_max_chunk_tokens(48);
                for &b in &[0usize, 1, 3, 4, 8, 13] {
                    let sub = &state_refs[..b];
                    let mut out = vec![
                        CpuV4Value {
                            value_unit: f32::NAN,
                            aux_probs: [0.0; MAX_V4_AUX_PROBS],
                            aux_probs_len: 0,
                            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                            aux_scalars_len: 0,
                        };
                        b
                    ];
                    vnni.eval_batch(sub, &mut vb_scratch, &mut out);
                    for i in 0..b {
                        // Bit-exact across all VnniBackends and vs single-state eval_value_only!
                        assert_eq!(
                            out[i].value_unit.to_bits(),
                            v_ref_val_only[i].value_unit.to_bits(),
                            "Wave15 VNNI eval_batch {label} {backend:?} B={b} i={i}: value not bit-exact vs Scalar eval_value_only ({} vs {})",
                            out[i].value_unit,
                            v_ref_val_only[i].value_unit
                        );
                        // Tight <1e-5 parity vs full-token forward_trunk + forward_value.
                        let d_val = (out[i].value_unit - v_ref_vals[i].value_unit).abs();
                        assert!(
                            d_val < 1e-5,
                            "Wave15 VNNI eval_batch {label} {backend:?} B={b} i={i}: value diff vs full trunk {d_val:.3e}"
                        );
                        for k in 0..out[i].aux_probs_len as usize {
                            assert_eq!(
                                out[i].aux_probs[k].to_bits(),
                                v_ref_val_only[i].aux_probs[k].to_bits(),
                                "Wave15 VNNI eval_batch {label} {backend:?} B={b} i={i} aux_p[{k}] not bit-exact"
                            );
                            let d_p = (out[i].aux_probs[k] - v_ref_vals[i].aux_probs[k]).abs();
                            assert!(
                                d_p < 1e-5,
                                "Wave15 VNNI eval_batch {label} {backend:?} B={b} i={i} aux_p[{k}] diff {d_p:.3e}"
                            );
                        }
                        for k in 0..out[i].aux_scalars_len as usize {
                            assert_eq!(
                                out[i].aux_scalars[k].to_bits(),
                                v_ref_val_only[i].aux_scalars[k].to_bits(),
                                "Wave15 VNNI eval_batch {label} {backend:?} B={b} i={i} aux_s[{k}] not bit-exact"
                            );
                            let d_s = (out[i].aux_scalars[k] - v_ref_vals[i].aux_scalars[k]).abs();
                            assert!(
                                d_s < 1e-5,
                                "Wave15 VNNI eval_batch {label} {backend:?} B={b} i={i} aux_s[{k}] diff {d_s:.3e}"
                            );
                        }
                    }

                    vnni.forward_trunk_batch(sub, &mut vb_scratch);
                    assert_eq!(vb_scratch.batch_len(), b);
                    for (i, ref_tok) in v_ref_tokens.iter().enumerate().take(b) {
                        let got_toks = vb_scratch.state_tokens(i);
                        assert_eq!(got_toks.len(), ref_tok.len());
                        for (idx_t, (a, c)) in got_toks.iter().zip(ref_tok.iter()).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                c.to_bits(),
                                "Wave15 VNNI trunk_batch {label} {backend:?} B={b} i={i} tok[{idx_t}] not bit-exact"
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "[Wave15A parity] verified FP32 ({:?}) <1e-5 & VNNI ({:?}) BIT-EXACT across B=0/1/3/4/8/13, mixed N_i, static/Smolgen, +/-FiLM",
            tiers, vnni_backends
        );
    }

    #[ignore = "Run on idle CPU: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave15_batch_bench -- --ignored --nocapture"]
    #[test]
    fn v4_wave15_batch_bench() {
        use std::time::Instant;

        let cfg = V4Config::tactical_192x3();
        let base = make_v4_net_with_active_film(cfg, 202615);
        let net_fp32 = base.clone().with_tier(SimdTier::Avx512);
        let net_vnni = CpuV4VnniNet::from_cpu_v4(base);

        let batch_sizes = [1usize, 2, 4, 8, 16];
        let max_b = 16usize;

        // Helper: min-of-5 rounds to filter transient OS scheduler preemptions cleanly.
        let bench_min_us = |rounds: usize, states_per_round: usize, f: &mut dyn FnMut() -> f32| -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..rounds {
                let t0 = Instant::now();
                let chk = f();
                assert!(chk.is_finite());
                let us = t0.elapsed().as_secs_f64() * 1e6 / states_per_round as f64;
                if us < best {
                    best = us;
                }
            }
            best
        };

        for &n_ent in &[16usize, 32usize] {
            let states_owned: Vec<_> = (0..max_b)
                .map(|i| make_v4_inputs(&cfg, n_ent, 4, 15_500 + (n_ent as u64) * 100 + i as u64))
                .collect();
            let state_refs: Vec<V4StateRef<'_>> = states_owned
                .iter()
                .map(|(ent, mask, pairs, goal, _, _, _)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            let zero_val = CpuV4Value {
                value_unit: 0.0,
                aux_probs: [0.0; MAX_V4_AUX_PROBS],
                aux_probs_len: 0,
                aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                aux_scalars_len: 0,
            };

            // Measure single-state trunk+value loop baseline (per-state us, min-of-5 rounds).
            let mut sc_fp_s = CpuV4Scratch::for_config(&cfg, n_ent, 4, 2);
            let mut sc_vn_s = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
            for _ in 0..10 {
                for s in &state_refs[..4] {
                    net_fp32.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_fp_s);
                    let _ = net_fp32.forward_value(&mut sc_fp_s);
                    net_vnni.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_vn_s);
                    let _ = net_vnni.forward_value(&mut sc_vn_s);
                }
            }

            let single_iters = if n_ent <= 16 { 128usize } else { 64usize };
            let fp32_single_us = bench_min_us(5, single_iters, &mut || {
                let mut sink = 0.0f32;
                for it in 0..single_iters {
                    let s = &state_refs[it % max_b];
                    net_fp32.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_fp_s);
                    sink += net_fp32.forward_value(&mut sc_fp_s).value_unit;
                }
                sink
            });
            let vnni_single_us = bench_min_us(5, single_iters, &mut || {
                let mut sink = 0.0f32;
                for it in 0..single_iters {
                    let s = &state_refs[it % max_b];
                    net_vnni.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_vn_s);
                    sink += net_vnni.forward_value(&mut sc_vn_s).value_unit;
                }
                sink
            });

            eprintln!(
                "\n[v4_wave15_batch_bench 192x3 N={n_ent}] single-loop: AVX512_packed={fp32_single_us:.2} us/state | AVX512_VNNI={vnni_single_us:.2} us/state"
            );

            // Chunk-cap sweep at B=16 to identify optimal L2 chunk cap.
            let caps = [32usize, 64, 96, 128, 192, 256, 512];
            let mut out = vec![zero_val; max_b];
            eprint!("  chunk-cap sweep (B=16, us/state): ");
            for &cap in &caps {
                let mut sc_fp = CpuV4BatchScratch::for_net(&net_fp32, max_b, n_ent).with_max_chunk_tokens(cap);
                let mut sc_vn = CpuV4VnniBatchScratch::for_net(&net_vnni, max_b, n_ent).with_max_chunk_tokens(cap);
                for _ in 0..4 {
                    net_fp32.eval_batch(&state_refs, &mut sc_fp, &mut out);
                    net_vnni.eval_batch(&state_refs, &mut sc_vn, &mut out);
                }
                let reps = if n_ent <= 16 { 12usize } else { 6usize };
                let fp_us = bench_min_us(5, reps * max_b, &mut || {
                    let mut s = 0.0f32;
                    for _ in 0..reps {
                        net_fp32.eval_batch(&state_refs, &mut sc_fp, &mut out);
                        s += out[0].value_unit;
                    }
                    s
                });
                let vn_us = bench_min_us(5, reps * max_b, &mut || {
                    let mut s = 0.0f32;
                    for _ in 0..reps {
                        net_vnni.eval_batch(&state_refs, &mut sc_vn, &mut out);
                        s += out[0].value_unit;
                    }
                    s
                });
                eprint!("M<={cap}:(FP={fp_us:.1},VN={vn_us:.1}) ");
            }
            eprintln!();

            // Sweep B = 1, 2, 4, 8, 16 using default chunk caps.
            let mut sc_fp = CpuV4BatchScratch::for_net(&net_fp32, max_b, n_ent);
            let mut sc_vn = CpuV4VnniBatchScratch::for_net(&net_vnni, max_b, n_ent);
            for &b in &batch_sizes {
                let sub = &state_refs[..b];
                let mut out_b = vec![zero_val; b];
                for _ in 0..6 {
                    net_fp32.eval_batch(sub, &mut sc_fp, &mut out_b);
                    net_vnni.eval_batch(sub, &mut sc_vn, &mut out_b);
                }
                let total_states = if n_ent <= 16 { 192usize } else { 96usize };
                let reps = (total_states / b).max(6);

                let fp_us = bench_min_us(5, reps * b, &mut || {
                    let mut s = 0.0f32;
                    for _ in 0..reps {
                        net_fp32.eval_batch(sub, &mut sc_fp, &mut out_b);
                        s += out_b[b - 1].value_unit;
                    }
                    s
                });
                let vn_us = bench_min_us(5, reps * b, &mut || {
                    let mut s = 0.0f32;
                    for _ in 0..reps {
                        net_vnni.eval_batch(sub, &mut sc_vn, &mut out_b);
                        s += out_b[b - 1].value_unit;
                    }
                    s
                });

                eprintln!(
                    "  B={b:2} (M={:3}): AVX512_packed={fp_us:6.2} us/state ({:.2}x) | AVX512_VNNI={vn_us:5.2} us/state ({:.2}x)",
                    b * n_ent,
                    fp32_single_us / fp_us,
                    vnni_single_us / vn_us,
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave 15B — Algebraic Smolgen GPU Factorization forward + backward parity
    // -----------------------------------------------------------------------

    #[cfg(any(feature = "burn-ndarray", feature = "gpu-cuda"))]
    fn assert_wave15b_smolgen_parity<B: burn_core::tensor::backend::AutodiffBackend>(
        device: &B::Device,
        tol: f32,
        backend_tag: &str,
    ) {
        use burn_core::tensor::{Int, Tensor, TensorData};

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // Cover:
        // 1. Tactical static (non-Smolgen, pb=32, H=3) — verifies static path untouched.
        // 2. Tactical Smolgen (pb=32, H=6).
        // 3. Generic non-tactical Smolgen (pb=12, H=4).
        // 4. Generic non-tactical Smolgen with singleton H=1 (exercises n_heads==1 guard).
        let cfg_static = V4Config::student_96x2().with_smolgen(false);
        let cfg_tact_sg = V4Config::tactical_192x3().with_smolgen(true);
        let cfg_gen_sg = V4Config::for_domain(24, 16, 8, 12, 64, 2, 4, 128, 32).with_smolgen(true);
        let cfg_gen_h1 = V4Config::for_domain(24, 16, 8, 10, 32, 2, 1, 64, 32).with_smolgen(true);

        let configs: [(&str, V4Config); 4] = [
            ("tactical_static_h3", cfg_static),
            ("tactical_smolgen_h6", cfg_tact_sg),
            ("generic_smolgen_h4", cfg_gen_sg),
            ("generic_smolgen_h1", cfg_gen_h1),
        ];

        for (case_idx, (label, cfg)) in configs.iter().enumerate() {
            let cpu = if cfg.has_smolgen {
                make_v4_net_with_active_smolgen(*cfg, 15_200 + case_idx as u64)
            } else {
                make_v4_net_with_active_film(*cfg, 15_200 + case_idx as u64)
            };
            let model = V4Model::<B>::new(*cfg, device)
                .load_weights_from_flat(cpu.weights(), device)
                .expect("load weights into Burn V4Model");

            // Verify exact .cbin weight layout preservation.
            assert_eq!(model.flatten_weights(), cpu.weights());

            // Test N=1 (B=1 & B=4) and N=16 (B=4, with sample-0 CpuV4Net parity).
            for &(b_sz, n_ent) in &[(1usize, 1usize), (4, 1), (4, 16)] {
                let mut rng = SplitMix64::new(
                    15_300 + (case_idx as u64) * 97 + (b_sz as u64) * 13 + n_ent as u64,
                );
                let ent_vec: Vec<f32> = (0..b_sz * n_ent * cfg.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mut mask_vec = vec![1.0f32; b_sz * n_ent];
                if n_ent >= 4 {
                    for bi in 0..b_sz {
                        mask_vec[bi * n_ent + (n_ent - 1)] = 0.0;
                    }
                }
                let max_code = if cfg.pair_buckets == PAIR_BUCKETS_TACTICAL {
                    PAIR_JOINT_COUNT_TACTICAL as i32
                } else {
                    cfg.pair_buckets as i32
                };
                let mut pair_vec: Vec<i32> = (0..b_sz * n_ent * n_ent)
                    .map(|k| {
                        // Exercise negative & above-max clamping + special bit (LSB=1) explicitly.
                        if k == 0 {
                            -7
                        } else if k == 1 {
                            max_code + 53
                        } else {
                            (rng.next_u64() % max_code as u64) as i32
                        }
                    })
                    .collect();
                if n_ent == 1 && b_sz > 1 {
                    pair_vec[0] = -3;
                    pair_vec[1] = max_code + 9;
                }
                let goal_vec: Vec<f32> = (0..b_sz * cfg.goal_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let inv_bn = 1.0f32 / (b_sz * n_ent) as f32;
                let w_out_vec: Vec<f32> = (0..b_sz * n_ent * cfg.d_model)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_bn)
                    .collect();

                let ent_old = Tensor::<B, 3>::from_data(
                    TensorData::new(ent_vec.clone(), [b_sz, n_ent, cfg.entity_dim]),
                    device,
                )
                .require_grad();
                let ent_new = Tensor::<B, 3>::from_data(
                    TensorData::new(ent_vec.clone(), [b_sz, n_ent, cfg.entity_dim]),
                    device,
                )
                .require_grad();
                let mask_t = Tensor::<B, 2>::from_data(
                    TensorData::new(mask_vec.clone(), [b_sz, n_ent]),
                    device,
                );
                let pair_t = Tensor::<B, 3, Int>::from_data(
                    TensorData::new(pair_vec.clone(), [b_sz, n_ent, n_ent]),
                    device,
                );
                let goal_t = Tensor::<B, 2>::from_data(
                    TensorData::new(goal_vec.clone(), [b_sz, cfg.goal_dim]),
                    device,
                );
                let w_out_t = Tensor::<B, 3>::from_data(
                    TensorData::new(w_out_vec, [b_sz, n_ent, cfg.d_model]),
                    device,
                );

                // A. Direct isolated Smolgen algebraic parity (non-zero grads even at N=1 where softmax cancels pair_bias!):
                //    compares old (I @ W1)*g1 + (I @ W2)*g2 vs new I @ (g1*W1 + g2*W2) across all layers.
                if cfg.has_smolgen {
                    let h0_vec: Vec<f32> = (0..b_sz * cfg.d_model)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect();
                    let inv_pb = 1.0f32 / (b_sz * cfg.n_heads * n_ent * n_ent) as f32;
                    let w_pb_vec: Vec<f32> = (0..cfg.n_layers * b_sz * cfg.n_heads * n_ent * n_ent)
                        .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_pb)
                        .collect();
                    let w_pb_t = Tensor::<B, 5>::from_data(
                        TensorData::new(w_pb_vec, [cfg.n_layers, b_sz, cfg.n_heads, n_ent, n_ent]),
                        device,
                    );
                    let h0_old = Tensor::<B, 2>::from_data(
                        TensorData::new(h0_vec.clone(), [b_sz, cfg.d_model]),
                        device,
                    )
                    .require_grad();
                    let h0_new = Tensor::<B, 2>::from_data(
                        TensorData::new(h0_vec, [b_sz, cfg.d_model]),
                        device,
                    )
                    .require_grad();

                    // Old direct path: gather_pair_biases_with_groups(g=1) -> slice 5D -> pb1*g1 + pb2*g2
                    let (pb1_all, pb2_all) =
                        model.gather_pair_biases_with_groups(pair_t.clone(), Some(1));
                    let pb2_all = pb2_all.expect("pb2_all");
                    let mut old_loss: Option<Tensor<B, 1>> = None;
                    let mut old_pb_flat = Vec::new();
                    for (l_idx, layer) in model.layers.iter().enumerate() {
                        let pb1_l = pb1_all
                            .clone()
                            .slice([l_idx..(l_idx + 1), 0..b_sz, 0..cfg.n_heads, 0..n_ent, 0..n_ent])
                            .reshape([b_sz, cfg.n_heads, n_ent, n_ent]);
                        let pb2_l = pb2_all
                            .clone()
                            .slice([l_idx..(l_idx + 1), 0..b_sz, 0..cfg.n_heads, 0..n_ent, 0..n_ent])
                            .reshape([b_sz, cfg.n_heads, n_ent, n_ent]);
                        let sg = layer.smolgen_proj.as_ref().expect("smolgen_proj");
                        let ab = sg.forward(h0_old.clone());
                        let alpha = ab.clone().slice([0..b_sz, 0..cfg.n_heads]).reshape([b_sz, cfg.n_heads, 1, 1]);
                        let beta = ab.slice([0..b_sz, cfg.n_heads..2 * cfg.n_heads]).reshape([b_sz, cfg.n_heads, 1, 1]);
                        let eff = pb1_l * (alpha.tanh() * 0.5 + 1.0) + pb2_l * (beta.tanh() * 0.5);
                        old_pb_flat.extend(eff.clone().into_data().to_vec::<f32>().unwrap());
                        let wl = w_pb_t
                            .clone()
                            .slice([l_idx..(l_idx + 1), 0..b_sz, 0..cfg.n_heads, 0..n_ent, 0..n_ent])
                            .reshape([b_sz, cfg.n_heads, n_ent, n_ent]);
                        let term = (eff * wl).sum();
                        old_loss = Some(match old_loss { Some(acc) => acc + term, None => term });
                    }
                    let d_grads_old = old_loss.unwrap().backward();

                    // New factorized direct path: indicator once -> layer.smolgen_pair_bias_factorized
                    let ind = model
                        .build_pair_indicator(pair_t.clone())
                        .reshape([b_sz, n_ent * n_ent, cfg.pair_buckets]);
                    let pt1 = model.pair_table.val();
                    let pt2 = model.pair_table_dyn.as_ref().unwrap().val();
                    let mut new_loss: Option<Tensor<B, 1>> = None;
                    let mut new_pb_flat = Vec::new();
                    for (l_idx, layer) in model.layers.iter().enumerate() {
                        let w1_l = pt1.clone().slice([l_idx..(l_idx + 1), 0..cfg.n_heads, 0..cfg.pair_buckets]);
                        let w2_l = pt2.clone().slice([l_idx..(l_idx + 1), 0..cfg.n_heads, 0..cfg.pair_buckets]);
                        let eff = layer.smolgen_pair_bias_factorized(
                            h0_new.clone(),
                            n_ent,
                            cfg.n_heads,
                            &ind,
                            w1_l,
                            w2_l,
                        );
                        new_pb_flat.extend(eff.clone().into_data().to_vec::<f32>().unwrap());
                        let wl = w_pb_t
                            .clone()
                            .slice([l_idx..(l_idx + 1), 0..b_sz, 0..cfg.n_heads, 0..n_ent, 0..n_ent])
                            .reshape([b_sz, cfg.n_heads, n_ent, n_ent]);
                        let term = (eff * wl).sum();
                        new_loss = Some(match new_loss { Some(acc) => acc + term, None => term });
                    }
                    let d_grads_new = new_loss.unwrap().backward();

                    let d_fwd = max_diff(&old_pb_flat, &new_pb_flat);
                    let d_h0 = max_diff(
                        &h0_old.grad(&d_grads_old).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &h0_new.grad(&d_grads_new).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    let d_pt_old = model.pair_table.grad(&d_grads_old).unwrap().into_data().to_vec::<f32>().unwrap();
                    let d_pt_new = model.pair_table.grad(&d_grads_new).unwrap().into_data().to_vec::<f32>().unwrap();
                    let d_pt = max_diff(&d_pt_old, &d_pt_new);
                    let ptd = model.pair_table_dyn.as_ref().unwrap();
                    let d_ptd_old = ptd.grad(&d_grads_old).unwrap().into_data().to_vec::<f32>().unwrap();
                    let d_ptd_new = ptd.grad(&d_grads_new).unwrap().into_data().to_vec::<f32>().unwrap();
                    let d_ptd = max_diff(&d_ptd_old, &d_ptd_new);
                    // Ensure N=1 really exercises non-zero gradients in the isolated test.
                    assert!(
                        d_pt_new.iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-6,
                        "isolated pair_table grad unexpectedly zero ({label} B={b_sz} N={n_ent})"
                    );
                    assert!(
                        d_ptd_new.iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-7,
                        "isolated pair_table_dyn grad unexpectedly zero ({label} B={b_sz} N={n_ent})"
                    );
                    let mut d_sw = 0.0f32;
                    let mut d_sb = 0.0f32;
                    for layer in &model.layers {
                        let sg = layer.smolgen_proj.as_ref().unwrap();
                        d_sw = d_sw.max(max_diff(
                            &sg.weight.grad(&d_grads_old).unwrap().into_data().to_vec::<f32>().unwrap(),
                            &sg.weight.grad(&d_grads_new).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ));
                        let sb = sg.bias.as_ref().unwrap();
                        d_sb = d_sb.max(max_diff(
                            &sb.grad(&d_grads_old).unwrap().into_data().to_vec::<f32>().unwrap(),
                            &sb.grad(&d_grads_new).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ));
                    }
                    assert!(d_fwd < tol, "Wave15B isolated [{backend_tag}] {label} B={b_sz} N={n_ent} fwd={d_fwd:.3e}");
                    assert!(d_h0 < tol, "Wave15B isolated [{backend_tag}] {label} B={b_sz} N={n_ent} h0={d_h0:.3e}");
                    assert!(d_pt < tol, "Wave15B isolated [{backend_tag}] {label} B={b_sz} N={n_ent} pt={d_pt:.3e}");
                    assert!(d_ptd < tol, "Wave15B isolated [{backend_tag}] {label} B={b_sz} N={n_ent} ptd={d_ptd:.3e}");
                    assert!(d_sw < tol, "Wave15B isolated [{backend_tag}] {label} B={b_sz} N={n_ent} sw={d_sw:.3e}");
                    assert!(d_sb < tol, "Wave15B isolated [{backend_tag}] {label} B={b_sz} N={n_ent} sb={d_sb:.3e}");
                }

                // B. Full V4Model end-to-end trunk + value + backward parity:
                // Reference OLD formulation: (I @ W1) * g1 + (I @ W2) * g2 via gather_pair_biases (2D g=1) + forward_trunk_with_pair_biases.
                let (old_pb1, old_pb2) = model.gather_pair_biases_with_groups(pair_t.clone(), Some(1));
                let tok_old = model.forward_trunk_with_pair_biases(
                    ent_old.clone(),
                    mask_t.clone(),
                    old_pb1,
                    old_pb2,
                    Some(goal_t.clone()),
                );
                let old_vals = tok_old.clone().into_data().to_vec::<f32>().unwrap();
                let old_hl = model
                    .forward_value(&tok_old)
                    .hl_logits
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let grads_old = (tok_old * w_out_t.clone()).sum().backward();

                // Factorized NEW formulation: model.forward_trunk (I @ (g1*W1 + g2*W2) for Smolgen).
                let tok_new = model.forward_trunk(
                    ent_new.clone(),
                    mask_t,
                    pair_t,
                    Some(goal_t),
                );
                let new_vals = tok_new.clone().into_data().to_vec::<f32>().unwrap();
                let new_hl = model
                    .forward_value(&tok_new)
                    .hl_logits
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let grads_new = (tok_new * w_out_t).sum().backward();

                let fwd_err = max_diff(&old_vals, &new_vals);
                let hl_err = max_diff(&old_hl, &new_hl);

                // Check input entities (x) gradient parity.
                let gx_old = ent_old.grad(&grads_old).expect("x grad old").into_data().to_vec::<f32>().unwrap();
                let gx_new = ent_new.grad(&grads_new).expect("x grad new").into_data().to_vec::<f32>().unwrap();
                let gx_err = max_diff(&gx_old, &gx_new);

                // Check pair_table gradient parity.
                let gpt_old = model.pair_table.grad(&grads_old).expect("pt grad old").into_data().to_vec::<f32>().unwrap();
                let gpt_new = model.pair_table.grad(&grads_new).expect("pt grad new").into_data().to_vec::<f32>().unwrap();
                let gpt_err = max_diff(&gpt_old, &gpt_new);

                // Check enc_linear gradient parity.
                let genc_old = model.enc_linear.weight.grad(&grads_old).expect("enc grad old").into_data().to_vec::<f32>().unwrap();
                let genc_new = model.enc_linear.weight.grad(&grads_new).expect("enc grad new").into_data().to_vec::<f32>().unwrap();
                let genc_err = max_diff(&genc_old, &genc_new);

                let mut gptd_err = 0.0f32;
                let mut gsw_max = 0.0f32;
                let mut gsb_max = 0.0f32;
                if cfg.has_smolgen {
                    let ptd = model.pair_table_dyn.as_ref().expect("pair_table_dyn");
                    let gptd_old = ptd.grad(&grads_old).expect("ptd grad old").into_data().to_vec::<f32>().unwrap();
                    let gptd_new = ptd.grad(&grads_new).expect("ptd grad new").into_data().to_vec::<f32>().unwrap();
                    gptd_err = max_diff(&gptd_old, &gptd_new);

                    for layer in &model.layers {
                        let sg = layer.smolgen_proj.as_ref().expect("smolgen_proj");
                        let gsw_old = sg.weight.grad(&grads_old).expect("sg w grad old").into_data().to_vec::<f32>().unwrap();
                        let gsw_new = sg.weight.grad(&grads_new).expect("sg w grad new").into_data().to_vec::<f32>().unwrap();
                        gsw_max = gsw_max.max(max_diff(&gsw_old, &gsw_new));

                        let sb = sg.bias.as_ref().expect("smolgen bias");
                        let gsb_old = sb.grad(&grads_old).expect("sg b grad old").into_data().to_vec::<f32>().unwrap();
                        let gsb_new = sb.grad(&grads_new).expect("sg b grad new").into_data().to_vec::<f32>().unwrap();
                        gsb_max = gsb_max.max(max_diff(&gsb_old, &gsb_new));
                    }
                }

                // Verify CpuV4Net parity on sample 0 for both N=1 and N=16.
                let clamped_u32_0: Vec<u32> = pair_vec[..n_ent * n_ent]
                    .iter()
                    .map(|&c| c.clamp(0, max_code - 1) as u32)
                    .collect();
                let mut sc = CpuV4Scratch::for_config(cfg, n_ent, 4, 2);
                cpu.forward_trunk(
                    &ent_vec[..n_ent * cfg.entity_dim],
                    &mask_vec[..n_ent],
                    &clamped_u32_0,
                    &goal_vec[..cfg.goal_dim],
                    &mut sc,
                );
                let _ = cpu.forward_value(&mut sc);
                let cpu_hl_err = max_diff(&new_hl[..cfg.hl_bins], sc.hl_logits());
                let cpu_tok_old = max_diff(&old_vals[..n_ent * cfg.d_model], sc.active_tokens());
                let cpu_tok_new = max_diff(&new_vals[..n_ent * cfg.d_model], sc.active_tokens());
                eprintln!(
                    "[Wave15B {backend_tag}] {label} B={b_sz} N={n_ent}: hl={hl_err:.2e} tok={fwd_err:.2e} gx={gx_err:.2e} genc={genc_err:.2e} gpt={gpt_err:.2e} gptd={gptd_err:.2e} gsw={gsw_max:.2e} gsb={gsb_max:.2e} cpu_hl={cpu_hl_err:.2e} cpu_tok(old={cpu_tok_old:.2e}, new={cpu_tok_new:.2e})"
                );
                assert!(
                    hl_err < tol,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} hl_logits drift {hl_err:.3e} >= {tol:.1e}"
                );
                // Raw 3-layer RMSNorm tokens on CUDA can differ by ~1.0e-3 across fused TF32 graphs even when N=1 softmax is constant 1.0.
                let tok_tol = if backend_tag == "CUDA" { tol * 2.0 } else { tol };
                assert!(
                    fwd_err < tok_tol,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} fwd token drift {fwd_err:.3e} >= {tok_tol:.1e}"
                );
                assert!(
                    gx_err < tol,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} x grad drift {gx_err:.3e} >= {tol:.1e}"
                );
                assert!(
                    gpt_err < tol,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} pair_table grad drift {gpt_err:.3e} >= {tol:.1e}"
                );
                assert!(
                    genc_err < tol,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} enc_linear grad drift {genc_err:.3e} >= {tol:.1e}"
                );
                if cfg.has_smolgen {
                    assert!(
                        gptd_err < tol,
                        "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} pair_table_dyn grad drift {gptd_err:.3e} >= {tol:.1e}"
                    );
                    assert!(
                        gsw_max < tol,
                        "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} smolgen_w grad drift {gsw_max:.3e} >= {tol:.1e}"
                    );
                    assert!(
                        gsb_max < tol,
                        "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} smolgen_b grad drift {gsb_max:.3e} >= {tol:.1e}"
                    );
                }
                assert!(
                    cpu_hl_err < tol,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} CpuV4Net hl_logits drift {cpu_hl_err:.3e} >= {tol:.1e}"
                );
                assert!(
                    (cpu_tok_new - cpu_tok_old).abs() < tok_tol && cpu_tok_new < tok_tol * 1.5,
                    "Wave15B [{backend_tag}] {label} B={b_sz} N={n_ent} CpuV4Net token drift old={cpu_tok_old:.3e} new={cpu_tok_new:.3e}"
                );
            }
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave15b_smolgen_factorized_parity_ndarray() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        assert_wave15b_smolgen_parity::<B>(&device, 1e-4, "NdArray");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave15b_smolgen_factorized_parity_cuda() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        assert_wave15b_smolgen_parity::<B>(&device, 1e-3, "CUDA");
    }

    #[test]
    fn wave16_cpu_microkernel_edge_parity() {
        let tiers = v4_supported_tiers();
        let backends = wave8_supported_vnni_backends();
        let mut rng = SplitMix64::new(0x16_ED6E);

        // 1. Register-resident softmax + AVX-512 gather attention across N_CHUNKS boundaries (1..=65)
        //    and out-of-range pair_codes clamping (including > lut_entries and u32::MAX).
        let n_heads = 4usize;
        let hd = 32usize;
        let d = n_heads * hd;
        let lut_entries = 64usize;
        let lut1: Vec<f32> = (0..n_heads * lut_entries).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
        let lut2: Vec<f32> = (0..n_heads * lut_entries).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
        let g1s: Vec<f32> = (0..n_heads).map(|_| rng.next_f32() * 0.6 + 0.2).collect();
        let g2s: Vec<f32> = (0..n_heads).map(|_| rng.next_f32() * 0.6 - 0.3).collect();

        for &n in &[1usize, 5, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65] {
            let n_pad = n.div_ceil(16) * 16;
            let qkv: Vec<f32> = (0..n * 3 * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut pairs: Vec<u32> = (0..n * n)
                .map(|_| (rng.next_u64() % (lut_entries as u64 + 10)) as u32)
                .collect();
            if !pairs.is_empty() {
                pairs[0] = u32::MAX; // unsigned clamp test for _mm512_min_epu32
            }
            let mut mask_bias = vec![0.0f32; n_pad];
            mask_bias[n..n_pad].fill(-1e9);
            if n > 2 {
                mask_bias[n - 1] = -1e9;
            }
            let mut kt = vec![0.0f32; hd * n_pad];
            let mut vh = vec![0.0f32; n * hd];
            let mut probs = vec![0.0f32; 4 * n_pad];

            for &smol in &[false, true] {
                let l2 = if smol {
                    Some((&lut2[..], &g1s[..], &g2s[..]))
                } else {
                    None
                };
                let mut ref_ctx = vec![0.0f32; n * d];
                simd::self_attend_v4(
                    SimdTier::Scalar,
                    n,
                    n_heads,
                    hd,
                    &qkv,
                    &pairs,
                    &lut1,
                    l2,
                    lut_entries,
                    &mask_bias,
                    &mut kt,
                    &mut vh,
                    &mut probs,
                    &mut ref_ctx,
                );
                for &tier in &tiers {
                    if tier == SimdTier::Scalar {
                        continue;
                    }
                    let mut got = vec![0.0f32; n * d];
                    simd::self_attend_v4(
                        tier,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pairs,
                        &lut1,
                        l2,
                        lut_entries,
                        &mask_bias,
                        &mut kt,
                        &mut vh,
                        &mut probs,
                        &mut got,
                    );
                    let err = ref_ctx
                        .iter()
                        .zip(got.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        err < 1e-5,
                        "wave16 self_attend_v4 {tier:?} smol={smol} n={n} err={err}"
                    );
                }
            }
        }

        // 2. 6x64 FP32 packed GEMM and 6x64 VNNI W8/u7 GEMM across all mod-6 row tails (n = 1..=13)
        //    and non-64-aligned output dims (d_out = 64, 80, 128, 192).
        for &d_in in &[16usize, 63, 192] {
            for &d_out in &[64usize, 80, 128, 192] {
                let w: Vec<f32> = (0..d_in * d_out).map(|_| rng.next_f32() - 0.5).collect();
                let b: Vec<f32> = (0..d_out).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
                let wp = simd::pack_matrix_o64(&w, d_in, d_out);
                let wq = v4_vnni::PackedI8Matrix::from_f32(&w, d_in, d_out);

                for n in 1usize..=13 {
                    let x: Vec<f32> = (0..n * d_in).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                    let mut ref_fp = vec![0.0f32; n * d_out];
                    simd::gemm_packed64(
                        SimdTier::Scalar,
                        n,
                        d_in,
                        d_out,
                        &x,
                        wp.as_slice(),
                        &b,
                        &mut ref_fp,
                    );
                    for &tier in &tiers {
                        if tier == SimdTier::Scalar {
                            continue;
                        }
                        let mut got = vec![0.0f32; n * d_out];
                        simd::gemm_packed64(
                            tier,
                            n,
                            d_in,
                            d_out,
                            &x,
                            wp.as_slice(),
                            &b,
                            &mut got,
                        );
                        let err = ref_fp
                            .iter()
                            .zip(got.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            err < 1e-4,
                            "wave16 gemm_packed64 {tier:?} n={n} k={d_in} o={d_out} err={err}"
                        );
                    }

                    let k_pad4 = d_in.div_ceil(4) * 4;
                    let mut u7_ref = vec![0u8; n * k_pad4];
                    let mut sc_ref = vec![0.0f32; n];
                    let mut mn_ref = vec![0.0f32; n];
                    v4_vnni::quantize_activations_u7(
                        VnniBackend::Scalar,
                        n,
                        d_in,
                        &x,
                        &mut u7_ref,
                        &mut sc_ref,
                        &mut mn_ref,
                    );
                    let mut out_ref = vec![0.0f32; n * d_out];
                    v4_vnni::gemm_w8u7(
                        VnniBackend::Scalar,
                        n,
                        &wq,
                        &u7_ref,
                        &sc_ref,
                        &mn_ref,
                        Some(&b),
                        &mut out_ref,
                    );
                    for &bk in &backends {
                        if bk == VnniBackend::Scalar {
                            continue;
                        }
                        let mut u7 = vec![0u8; n * k_pad4];
                        let mut sc = vec![0.0f32; n];
                        let mut mn = vec![0.0f32; n];
                        v4_vnni::quantize_activations_u7(bk, n, d_in, &x, &mut u7, &mut sc, &mut mn);
                        assert_eq!(u7, u7_ref, "wave16 quant_u7 {bk:?} n={n} k={d_in}");
                        let mut out_b = vec![0.0f32; n * d_out];
                        v4_vnni::gemm_w8u7(bk, n, &wq, &u7, &sc, &mn, Some(&b), &mut out_b);
                        assert_eq!(
                            out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "wave16 gemm_w8u7 bit-exact {bk:?} n={n} k={d_in} o={d_out}"
                        );
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave 17 — Grouped-3D/2D Linear, Weight-Sliced QKV/GateUp & Contiguous 3D Attention
    // -----------------------------------------------------------------------

    #[cfg(any(feature = "burn-ndarray", feature = "gpu-cuda"))]
    fn assert_wave17_parity_and_qat_grads<B: burn_core::tensor::backend::AutodiffBackend>(
        device: &B::Device,
        tol: f32,
        backend_tag: &str,
    ) {
        use burn_core::tensor::{Int, Tensor, TensorData};

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // Cover:
        // 1. Compact config at B=64, N=8, A=8 (m=512 -> exercises grouped-3D G=2 path!).
        // 2. Full tactical_192x3 at B=2, N=8, A=6 (m=16 -> exercises pure-2D G=1 path!).
        let compact_base = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 32, 2, 2, 64, 16);
        let tact_base = V4Config::tactical_192x3();

        let cases: [(&str, V4Config, usize, usize, usize, bool); 8] = [
            ("compact_g2_static_fp32", compact_base.with_smolgen(false), 64, 8, 8, false),
            ("compact_g2_smolgen_fp32", compact_base.with_smolgen(true), 64, 8, 8, false),
            ("compact_g2_static_qat", compact_base.with_smolgen(false), 64, 8, 8, true),
            ("compact_g2_smolgen_qat", compact_base.with_smolgen(true), 64, 8, 8, true),
            ("tact192_g1_static_fp32", tact_base.with_smolgen(false), 2, 8, 6, false),
            ("tact192_g1_smolgen_fp32", tact_base.with_smolgen(true), 2, 8, 6, false),
            ("tact192_g1_static_qat", tact_base.with_smolgen(false), 2, 8, 6, true),
            ("tact192_g1_smolgen_qat", tact_base.with_smolgen(true), 2, 8, 6, true),
        ];

        for (case_idx, &(label, cfg, b_sz, n_ent, n_act, qat)) in cases.iter().enumerate() {
            let cpu = if cfg.has_smolgen {
                make_v4_net_with_active_smolgen(cfg, 17_000 + case_idx as u64)
            } else {
                make_v4_net_with_active_film(cfg, 17_000 + case_idx as u64)
            };
            let model = V4Model::<B>::new(cfg, device)
                .load_weights_from_flat(cpu.weights(), device)
                .expect("load weights into V4Model")
                .with_qat(qat);

            // Exact .cbin weight layout + V4GpuEma compatibility check.
            assert_eq!(model.flatten_weights(), cpu.weights());
            if case_idx == 0 || case_idx == 7 {
                let mut ema = V4GpuEma::new(model.clone());
                ema.update(&model, 0.99);
                assert_eq!(ema.to_cpu_v4().param_count(), cpu.param_count());
            }

            let mut rng = SplitMix64::new(17_500 + case_idx as u64 * 97);
            let ent_vec: Vec<f32> = (0..b_sz * n_ent * cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask_vec = vec![1.0f32; b_sz * n_ent];
            for bi in 0..b_sz {
                mask_vec[bi * n_ent + (n_ent - 1)] = 0.0;
            }
            let pair_vec: Vec<i32> = (0..b_sz * n_ent * n_ent)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let goal_vec: Vec<f32> = (0..b_sz * cfg.goal_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let act_vec: Vec<f32> = (0..b_sz * n_act * cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let ai_vec: Vec<i32> = (0..b_sz * n_act)
                .map(|k| if k % 5 == 0 { -1 } else { (k % (n_ent - 1)) as i32 })
                .collect();
            let ti_vec: Vec<i32> = (0..b_sz * n_act)
                .map(|k| if k % 4 == 0 { -1 } else { ((k * 3 + 1) % (n_ent - 1)) as i32 })
                .collect();

            let inv_b = 1.0f32 / b_sz as f32;
            let w_hl_vec: Vec<f32> = (0..b_sz * cfg.hl_bins)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b)
                .collect();
            let w_pol_vec: Vec<f32> = (0..b_sz * n_act)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b)
                .collect();
            let w_q_vec: Vec<f32> = (0..b_sz * n_act)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b)
                .collect();
            let w_surv_vec: Vec<f32> = (0..b_sz * n_ent * 3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b / n_ent as f32)
                .collect();

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent_vec, [b_sz, n_ent, cfg.entity_dim]),
                device,
            );
            let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask_vec, [b_sz, n_ent]), device);
            let pair_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(pair_vec, [b_sz, n_ent, n_ent]),
                device,
            );
            let goal_t =
                Tensor::<B, 2>::from_data(TensorData::new(goal_vec, [b_sz, cfg.goal_dim]), device);
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(act_vec, [b_sz, n_act, cfg.action_dim]),
                device,
            );
            let ai_t =
                Tensor::<B, 2, Int>::from_data(TensorData::new(ai_vec, [b_sz, n_act]), device);
            let ti_t =
                Tensor::<B, 2, Int>::from_data(TensorData::new(ti_vec, [b_sz, n_act]), device);
            let w_hl = Tensor::<B, 2>::from_data(TensorData::new(w_hl_vec, [b_sz, cfg.hl_bins]), device);
            let w_pol = Tensor::<B, 2>::from_data(TensorData::new(w_pol_vec, [b_sz, n_act]), device);
            let w_q = Tensor::<B, 2>::from_data(TensorData::new(w_q_vec, [b_sz, n_act]), device);
            let w_surv =
                Tensor::<B, 3>::from_data(TensorData::new(w_surv_vec, [b_sz, n_ent, 3]), device);

            // Reference pre-Wave-17 3D packed-activation pass + backward.
            let out_ref = model.forward_legacy_3d_ref(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let surv_ref = model.survival_head.forward(out_ref.tokens.clone());
            let ref_hl = out_ref.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let ref_pol = out_ref.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap();
            let ref_q = out_ref.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap();
            let ref_surv = surv_ref.clone().into_data().to_vec::<f32>().unwrap();
            let loss_ref = (out_ref.value.hl_logits * w_hl.clone()).sum()
                + (out_ref.policy_q.policy_logits * w_pol.clone()).sum()
                + (out_ref.policy_q.sibling_q * w_q.clone()).sum()
                + (surv_ref * w_surv.clone()).sum();
            let grads_ref = loss_ref.backward();

            // Wave 17 forward + backward.
            let out_new = model.forward(ent_t, mask_t, pair_t, Some(goal_t), act_t, ai_t, ti_t);
            let surv_new = model.forward_survival(out_new.tokens.clone());
            let new_hl = out_new.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let new_pol = out_new.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap();
            let new_q = out_new.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap();
            let new_surv = surv_new.clone().into_data().to_vec::<f32>().unwrap();
            let loss_new = (out_new.value.hl_logits * w_hl).sum()
                + (out_new.policy_q.policy_logits * w_pol).sum()
                + (out_new.policy_q.sibling_q * w_q).sum()
                + (surv_new * w_surv).sum();
            let grads_new = loss_new.backward();

            let mean_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
                assert_eq!(a.len(), b.len());
                let sum: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs() as f64).sum();
                (sum / a.len().max(1) as f64) as f32
            };
            // On CUDA TF32, multi-layer QAT can flip ~0.1% of downstream `.round()` half-integer
            // boundaries by 1 u7 bin (~1e-2 outlier); exact NdArray FP32 enforces strict <1e-4 max-abs,
            // while CUDA checks strict <1e-3 max-abs on FP32 + isolated QAT ops and mean_abs/cos on multi-layer QAT.
            let multi_layer_cuda_qat = backend_tag == "CUDA" && qat;
            let check_fwd = |name: &str, r: &[f32], n: &[f32]| -> f32 {
                let err = max_diff(r, n);
                let max_mag = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                if multi_layer_cuda_qat {
                    let mae = mean_abs_diff(r, n);
                    let cos = cosine_similarity(r, n);
                    let mae_tol = tol * 20.0 * (1.0 + max_mag);
                    assert!(
                        mae < mae_tol && cos > 0.995,
                        "Wave17 [{backend_tag}] {label} {name} QAT drift mae={mae:.3e} >= {mae_tol:.1e} cos={cos:.6} max={err:.3e}"
                    );
                    mae
                } else {
                    let eff_tol = tol * (1.0 + max_mag);
                    assert!(
                        err < eff_tol,
                        "Wave17 [{backend_tag}] {label} {name} fwd drift {err:.3e} >= {eff_tol:.1e} (max_mag={max_mag:.2e})"
                    );
                    err
                }
            };
            let fwd_err = check_fwd("hl_logits", &ref_hl, &new_hl)
                .max(check_fwd("policy_logits", &ref_pol, &new_pol))
                .max(check_fwd("sibling_q", &ref_q, &new_q))
                .max(check_fwd("survival", &ref_surv, &new_surv));

            let check_param_grad = |name: &str, p_ref: Option<Vec<f32>>, p_new: Option<Vec<f32>>| {
                let gr = p_ref.unwrap_or_else(|| panic!("{label}: missing ref grad for {name}"));
                let gn = p_new.unwrap_or_else(|| panic!("{label}: missing new grad for {name}"));
                assert!(gn.iter().all(|v| v.is_finite()), "{label}: non-finite {name} grad");
                let err = max_diff(&gr, &gn);
                let max_mag = gr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                if multi_layer_cuda_qat {
                    let mae = mean_abs_diff(&gr, &gn);
                    let cos = cosine_similarity(&gr, &gn);
                    let mae_tol = tol * 20.0 * (1.0 + max_mag);
                    assert!(
                        mae < mae_tol && cos > 0.99,
                        "Wave17 [{backend_tag}] {label} {name} QAT grad drift mae={mae:.3e} >= {mae_tol:.1e} cos={cos:.6} max={err:.3e}"
                    );
                    mae
                } else {
                    let eff_tol = tol * (1.0 + max_mag);
                    assert!(
                        err < eff_tol,
                        "Wave17 [{backend_tag}] {label} {name} grad drift {err:.3e} >= {eff_tol:.1e} (max_mag={max_mag:.2e})"
                    );
                    err
                }
            };
            let gvec2 = |p: &burn_core::module::Param<Tensor<B, 2>>, g: &B::Gradients| {
                p.grad(g).map(|t| t.into_data().to_vec::<f32>().unwrap())
            };
            let gvec3 = |p: &burn_core::module::Param<Tensor<B, 3>>, g: &B::Gradients| {
                p.grad(g).map(|t| t.into_data().to_vec::<f32>().unwrap())
            };

            let mut max_g_err = 0.0f32;
            max_g_err = max_g_err.max(check_param_grad(
                "enc_linear",
                gvec2(&model.enc_linear.weight, &grads_ref),
                gvec2(&model.enc_linear.weight, &grads_new),
            ));
            max_g_err = max_g_err.max(check_param_grad(
                "pair_table",
                gvec3(&model.pair_table, &grads_ref),
                gvec3(&model.pair_table, &grads_new),
            ));
            if let Some(ref ptd) = model.pair_table_dyn {
                max_g_err = max_g_err.max(check_param_grad(
                    "pair_table_dyn",
                    gvec3(ptd, &grads_ref),
                    gvec3(ptd, &grads_new),
                ));
            }
            for (li, layer) in model.layers.iter().enumerate() {
                max_g_err = max_g_err.max(check_param_grad(
                    &format!("L{li}.qkv"),
                    gvec2(&layer.qkv.weight, &grads_ref),
                    gvec2(&layer.qkv.weight, &grads_new),
                ));
                max_g_err = max_g_err.max(check_param_grad(
                    &format!("L{li}.o_proj"),
                    gvec2(&layer.o_proj.weight, &grads_ref),
                    gvec2(&layer.o_proj.weight, &grads_new),
                ));
                max_g_err = max_g_err.max(check_param_grad(
                    &format!("L{li}.gate_up"),
                    gvec2(&layer.gate_up.weight, &grads_ref),
                    gvec2(&layer.gate_up.weight, &grads_new),
                ));
                max_g_err = max_g_err.max(check_param_grad(
                    &format!("L{li}.down"),
                    gvec2(&layer.down.weight, &grads_ref),
                    gvec2(&layer.down.weight, &grads_new),
                ));
            }
            for (name, lin) in [
                ("val_fc1", &model.val_fc1),
                ("val_fc2", &model.val_fc2),
                ("act_proj", &model.act_proj),
                ("actor_proj", &model.actor_proj),
                ("target_proj", &model.target_proj),
                ("pol_k", &model.pol_k),
                ("pol_v", &model.pol_v),
                ("pol_o", &model.pol_o),
                ("pol_fc1", &model.pol_fc1),
                ("pol_fc2", &model.pol_fc2),
                ("survival_head", &model.survival_head),
            ] {
                max_g_err = max_g_err.max(check_param_grad(
                    name,
                    gvec2(&lin.weight, &grads_ref),
                    gvec2(&lin.weight, &grads_new),
                ));
            }

            eprintln!(
                "[Wave17 {backend_tag}] {label:25}: fwd_err={fwd_err:.2e} | max_grad_err={max_g_err:.2e}"
            );
        }

        // Strict isolated QAT STE forward + backward parity (<1e-4 NdArray / <1e-3 CUDA) for
        // linear_forward_3d, linear_split_3d (qkv & gate_up), and linear_multi_3d across G=2 & G=1.
        let iso_cfg = compact_base;
        let iso_cpu = make_v4_net_with_active_film(iso_cfg, 17_777);
        let iso_m = V4Model::<B>::new(iso_cfg, device)
            .load_weights_from_flat(iso_cpu.weights(), device)
            .expect("load iso")
            .with_qat(true);
        let mut rng = SplitMix64::new(17_778);
        for &(b_sz, n_ent) in &[(64usize, 8usize), (2usize, 8usize)] {
            let d = iso_cfg.d_model;
            let d_ff = iso_cfg.d_ff;
            let d_pol = iso_cfg.d_pol;
            let inv = 1.0f32 / (b_sz * n_ent) as f32;
            let x_v: Vec<f32> = (0..b_sz * n_ent * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let w3_v: Vec<f32> = (0..b_sz * n_ent * 3 * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * inv).collect();
            let w2_v: Vec<f32> = (0..b_sz * n_ent * 2 * d_ff).map(|_| (rng.next_f32() * 2.0 - 1.0) * inv).collect();
            let wp_v: Vec<f32> = (0..b_sz * n_ent * d_pol).map(|_| (rng.next_f32() * 2.0 - 1.0) * inv).collect();

            let x_r = Tensor::<B, 3>::from_data(TensorData::new(x_v.clone(), [b_sz, n_ent, d]), device).require_grad();
            let x_n = Tensor::<B, 3>::from_data(TensorData::new(x_v, [b_sz, n_ent, d]), device).require_grad();
            let w3 = Tensor::<B, 3>::from_data(TensorData::new(w3_v, [b_sz, n_ent, 3 * d]), device);
            let w2 = Tensor::<B, 3>::from_data(TensorData::new(w2_v, [b_sz, n_ent, 2 * d_ff]), device);
            let wp = Tensor::<B, 3>::from_data(TensorData::new(wp_v, [b_sz, n_ent, d_pol]), device);

            let qkv_r = v4_burn::linear_forward_3d_legacy(&iso_m.layers[0].qkv, x_r.clone(), true);
            let gu_r = v4_burn::linear_forward_3d_legacy(&iso_m.layers[0].gate_up, x_r.clone(), true);
            let pk_r = v4_burn::linear_forward_3d_legacy(&iso_m.pol_k, x_r.clone(), true);
            let pv_r = v4_burn::linear_forward_3d_legacy(&iso_m.pol_v, x_r.clone(), true);
            let l_r = (qkv_r.clone() * w3.clone()).sum()
                + (gu_r.clone() * w2.clone()).sum()
                + ((pk_r.clone() + pv_r.clone()) * wp.clone()).sum();
            let gr = l_r.backward();

            let [q_n, k_n, v_n] = v4_burn::linear_split_3d::<B, 3>(&iso_m.layers[0].qkv, x_n.clone(), true, false, d);
            let qkv_n = Tensor::cat(vec![q_n, k_n, v_n], 2);
            let [g_n, u_n] = v4_burn::linear_split_3d::<B, 2>(&iso_m.layers[0].gate_up, x_n.clone(), true, false, d_ff);
            let gu_n = Tensor::cat(vec![g_n, u_n], 2);
            let [pk_n, pv_n] = v4_burn::linear_multi_3d([&iso_m.pol_k, &iso_m.pol_v], x_n.clone(), true, false);
            let l_n = (qkv_n.clone() * w3).sum()
                + (gu_n.clone() * w2).sum()
                + ((pk_n.clone() + pv_n.clone()) * wp).sum();
            let gn = l_n.backward();

            let iso_fwd = max_diff(
                &qkv_r.into_data().to_vec::<f32>().unwrap(),
                &qkv_n.into_data().to_vec::<f32>().unwrap(),
            )
            .max(max_diff(
                &gu_r.into_data().to_vec::<f32>().unwrap(),
                &gu_n.into_data().to_vec::<f32>().unwrap(),
            ))
            .max(max_diff(
                &pk_r.into_data().to_vec::<f32>().unwrap(),
                &pk_n.into_data().to_vec::<f32>().unwrap(),
            ));
            let iso_gx = max_diff(
                &x_r.grad(&gr).unwrap().into_data().to_vec::<f32>().unwrap(),
                &x_n.grad(&gn).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            let iso_gw = max_diff(
                &iso_m.layers[0].qkv.weight.grad(&gr).unwrap().into_data().to_vec::<f32>().unwrap(),
                &iso_m.layers[0].qkv.weight.grad(&gn).unwrap().into_data().to_vec::<f32>().unwrap(),
            )
            .max(max_diff(
                &iso_m.layers[0].gate_up.weight.grad(&gr).unwrap().into_data().to_vec::<f32>().unwrap(),
                &iso_m.layers[0].gate_up.weight.grad(&gn).unwrap().into_data().to_vec::<f32>().unwrap(),
            ))
            .max(max_diff(
                &iso_m.pol_k.weight.grad(&gr).unwrap().into_data().to_vec::<f32>().unwrap(),
                &iso_m.pol_k.weight.grad(&gn).unwrap().into_data().to_vec::<f32>().unwrap(),
            ));
            eprintln!(
                "[Wave17 {backend_tag}] isolated_qat_ste B={b_sz:2} N={n_ent}: fwd={iso_fwd:.2e} gx={iso_gx:.2e} gw={iso_gw:.2e}"
            );
            assert!(iso_fwd < tol, "Wave17 [{backend_tag}] isolated QAT fwd {iso_fwd:.3e} >= {tol:.1e}");
            assert!(iso_gx < tol, "Wave17 [{backend_tag}] isolated QAT gx {iso_gx:.3e} >= {tol:.1e}");
            assert!(iso_gw < tol, "Wave17 [{backend_tag}] isolated QAT gw {iso_gw:.3e} >= {tol:.1e}");
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave17_ndarray_parity_and_qat_grads() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        assert_wave17_parity_and_qat_grads::<B>(&device, 1e-4, "NdArray");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave17_cuda_parity_and_qat_grads() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        assert_wave17_parity_and_qat_grads::<B>(&device, 1e-3, "CUDA");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 17 synchronized RTX 5070 Ti before/after CUDA release benchmark"]
    #[test]
    fn wave17_cuda_v4_benchmark() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use burn_core::tensor::backend::Backend;
        use burn_core::tensor::{Int, Tensor, TensorData};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();

        let mode_env = std::env::var("CORTEX_W17_MODE").unwrap_or_else(|_| "both".to_string());
        let n_filter: Option<usize> = std::env::var("CORTEX_W17_N")
            .ok()
            .and_then(|s| s.parse().ok());

        let vram = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=utilization.gpu,memory.used,memory.free", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        let bs = 512usize;
        let ba = 16usize;
        let ns: Vec<usize> = match n_filter {
            Some(n) => vec![n],
            None => vec![16, 32, 64],
        };

        for &(has_smolgen, qat) in &[(false, false), (true, false), (false, true), (true, true)] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let model = V4Model::<B>::new(cfg, &device).with_qat(qat);
            let tag = format!(
                "{}_{}",
                if has_smolgen { "smolgen" } else { "static" },
                if qat { "qat" } else { "fp32" }
            );

            for &bn in &ns {
                let mut rng = SplitMix64::new(17_900 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t =
                    Tensor::<B, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<B, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    &device,
                );
                let mask_t =
                    Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<B, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<B, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    &device,
                );
                let ai_t = Tensor::<B, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let ti_t = Tensor::<B, 2, Int>::from_data(
                    TensorData::new(
                        (0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(),
                        [bs, ba],
                    ),
                    &device,
                );
                let t_pol =
                    Tensor::<B, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask =
                    Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let bench_path = |use_wave17: bool, steps: usize| -> (f64, String) {
                    let run_once = || {
                        let o = if use_wave17 {
                            model.forward(
                                ent_t.clone(),
                                mask_t.clone(),
                                pair_t.clone(),
                                Some(goal_t.clone()),
                                act_t.clone(),
                                ai_t.clone(),
                                ti_t.clone(),
                            )
                        } else {
                            model.forward_legacy_3d_ref(
                                ent_t.clone(),
                                mask_t.clone(),
                                pair_t.clone(),
                                Some(goal_t.clone()),
                                act_t.clone(),
                                ai_t.clone(),
                                ti_t.clone(),
                            )
                        };
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        model.pair_table.grad(&grads).unwrap().sum()
                            + model.enc_linear.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].qkv.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].gate_up.weight.grad(&grads).unwrap().sum()
                            + model.pol_fc2.weight.grad(&grads).unwrap().sum()
                    };
                    for _ in 0..3 {
                        let chk = run_once().into_data().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                    }
                    B::sync(&device).expect("sync pre");
                    let t0 = Instant::now();
                    let mut last = None;
                    for _ in 0..steps {
                        last = Some(run_once());
                    }
                    let chk = last.unwrap().into_data().to_vec::<f32>().unwrap()[0];
                    assert!(chk.is_finite());
                    B::sync(&device).expect("sync post");
                    let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
                    (ms, vram())
                };

                let steps = if bn >= 64 { 8usize } else { 12usize };
                match mode_env.as_str() {
                    "wave17" => {
                        let (w17_ms, w17_vram) = bench_path(true, steps);
                        let w17_sps = (bs as f64) * 1e3 / w17_ms;
                        eprintln!(
                            "[Wave17 ONLY {tag:12} B={bs} N={bn:2} A={ba}] wave17={w17_ms:6.2}ms ({w17_sps:7.0} s/s) | gpu=[{w17_vram}]"
                        );
                    }
                    "legacy" => {
                        let (old_ms, old_vram) = bench_path(false, steps);
                        let old_sps = (bs as f64) * 1e3 / old_ms;
                        eprintln!(
                            "[Legacy ONLY {tag:12} B={bs} N={bn:2} A={ba}] legacy={old_ms:6.2}ms ({old_sps:7.0} s/s) | gpu=[{old_vram}]"
                        );
                    }
                    _ => {
                        // Run Wave 17 FIRST so its VRAM reading is clean before legacy 3D allocates its pool.
                        let (w17_ms, w17_vram) = bench_path(true, steps);
                        let (old_ms, old_vram) = bench_path(false, steps);
                        let w17_sps = (bs as f64) * 1e3 / w17_ms;
                        let old_sps = (bs as f64) * 1e3 / old_ms;
                        eprintln!(
                            "[Wave17 SYNC {tag:12} B={bs} N={bn:2} A={ba}] legacy3d={old_ms:6.2}ms ({old_sps:7.0} s/s) -> wave17={w17_ms:6.2}ms ({w17_sps:7.0} s/s) ({:.2}x) | vram: w17=[{w17_vram}] leg=[{old_vram}]",
                            old_ms / w17_ms.max(1e-6),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn v4_wave19_prepacked_kv_and_seed_keyed_trunk_slot() {
        let tiers = v4_supported_tiers();
        let backends = wave8_supported_vnni_backends();
        let mut rng = SplitMix64::new(0x19_C0DE);

        // 1. Direct kernel parity: pack_kv_all_heads + attend_shared_kv_prepacked == attend_shared_kv_batch
        let num_heads = 4usize;
        let head_dim = 32usize;
        let d_pol = num_heads * head_dim;
        for &n_k in &[1usize, 7, 16, 23, 32, 64, 71] {
            let n_q = 13usize;
            let n_pad16 = n_k.div_ceil(16) * 16;
            let q: Vec<f32> = (0..n_q * d_pol).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let k: Vec<f32> = (0..n_k * d_pol).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let v: Vec<f32> = (0..n_k * d_pol).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut mask = vec![1.0f32; n_k];
            if n_k > 2 {
                mask[n_k - 1] = 0.0;
            }
            let mut mask_bias_ref = vec![-1e9f32; n_pad16];
            let mut kt_tmp = vec![0.0f32; head_dim * n_pad16];
            let mut vh_tmp = vec![0.0f32; n_k * head_dim];
            let mut probs = vec![0.0f32; 4 * n_pad16];
            let mut ctx_scalar = vec![0.0f32; n_q * d_pol];
            simd::attend_shared_kv_batch(
                SimdTier::Scalar,
                n_q,
                n_k,
                num_heads,
                head_dim,
                &q,
                &k,
                &v,
                &mask,
                &mut mask_bias_ref,
                &mut kt_tmp,
                &mut vh_tmp,
                &mut probs,
                &mut ctx_scalar,
            );

            for &tier in &tiers {
                let mut ctx_batch = vec![0.0f32; n_q * d_pol];
                simd::attend_shared_kv_batch(
                    tier,
                    n_q,
                    n_k,
                    num_heads,
                    head_dim,
                    &q,
                    &k,
                    &v,
                    &mask,
                    &mut mask_bias_ref,
                    &mut kt_tmp,
                    &mut vh_tmp,
                    &mut probs,
                    &mut ctx_batch,
                );

                let mut mask_bias_pre = vec![-1e9f32; n_pad16];
                let mut kt_all = vec![0.0f32; d_pol * n_pad16];
                let mut vh_all = vec![0.0f32; n_k * d_pol];
                simd::pack_kv_all_heads(
                    tier,
                    n_k,
                    num_heads,
                    head_dim,
                    &k,
                    d_pol,
                    &v,
                    d_pol,
                    &mask,
                    &mut mask_bias_pre,
                    &mut kt_all,
                    &mut vh_all,
                );
                let mut ctx_pre = vec![0.0f32; n_q * d_pol];
                simd::attend_shared_kv_prepacked(
                    tier,
                    n_q,
                    n_k,
                    num_heads,
                    head_dim,
                    &q,
                    &kt_all,
                    &vh_all,
                    &mask_bias_pre,
                    &mut probs,
                    &mut ctx_pre,
                );

                // Bit-exact against same-tier attend_shared_kv_batch
                assert_eq!(
                    ctx_pre.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    ctx_batch.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "prepacked vs batch mismatch for tier={tier:?} n_k={n_k}"
                );
                let max_err = ctx_pre
                    .iter()
                    .zip(ctx_scalar.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "prepacked vs scalar err={max_err} for tier={tier:?} n_k={n_k}"
                );
            }
        }

        // 2. End-to-end forward_trunk_batch -> seed_keyed_trunk_slot -> forward_value + forward_policy_q_into
        //    matches single-state forward_trunk_cached + forward_value + forward_policy_q_into
        let cfg = V4Config::tactical_192x3().with_smolgen(true);
        let net_fp32 = make_v4_net_with_active_film(cfg, 202619);
        let net_vnni_base = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());

        let ns = [12usize, 23, 32, 41];
        let n_act = 16usize;
        let samples: Vec<_> = ns
            .iter()
            .enumerate()
            .map(|(i, &n)| make_v4_inputs(&cfg, n, n_act, 19_000 + i as u64))
            .collect();
        let refs: Vec<V4StateRef<'_>> = samples
            .iter()
            .map(|(ent, mask, pairs, goal, _, _, _)| V4StateRef {
                entities_flat: ent,
                entity_mask: mask,
                pair_codes: pairs,
                goal,
            })
            .collect();

        // FP32 batch -> seed_keyed_trunk_slot parity + cache hit + repeated warm policy parity
        let mut batch_fp = CpuV4BatchScratch::for_net(&net_fp32, refs.len(), 48);
        net_fp32.forward_trunk_batch(&refs, &mut batch_fp);

        let mut sc_seeded = CpuV4Scratch::for_config(&cfg, 48, n_act, 8);
        let mut sc_single = CpuV4Scratch::for_config(&cfg, 48, n_act, 8);
        let mut pol_seed = vec![0.0f32; n_act];
        let mut q_seed = vec![0.0f32; n_act];
        let mut pol_warm = vec![0.0f32; n_act];
        let mut q_warm = vec![0.0f32; n_act];
        let mut pol_ref = vec![0.0f32; n_act];
        let mut q_ref = vec![0.0f32; n_act];

        for (i, (ent, mask, pairs, goal, acts, ai, ti)) in samples.iter().enumerate() {
            let sh = 0xAA00 + i as u64;
            let gh = 0xBB00 + i as u64;
            let h_tok = batch_fp.state_tokens(i);
            let slot_idx = net_fp32.seed_keyed_trunk_slot(&mut sc_seeded, sh, gh, mask.len(), h_tok, mask);
            assert!(!sc_seeded.active_kv_cached());
            let v_seed = net_fp32.forward_value(&mut sc_seeded);
            net_fp32.forward_policy_q_into(acts, ai, ti, &mut sc_seeded, &mut pol_seed, &mut q_seed);
            assert!(sc_seeded.active_kv_cached());

            // Subsequent forward_trunk_cached hits seeded slot & preserves prepacked K_t/V_h!
            let hit = net_fp32.forward_trunk_cached(sh, gh, ent, mask, pairs, goal, &mut sc_seeded);
            assert!(hit, "seeded slot {i} should hit forward_trunk_cached");
            assert!(sc_seeded.active_kv_cached());
            net_fp32.forward_policy_q_into(acts, ai, ti, &mut sc_seeded, &mut pol_warm, &mut q_warm);
            assert_eq!(pol_seed, pol_warm, "warm FP32 policy must match cold policy");
            assert_eq!(q_seed, q_warm, "warm FP32 Q must match cold Q");

            // Re-seeding same key updates the exact same slot in-place
            let slot_idx2 = net_fp32.seed_keyed_trunk_slot(&mut sc_seeded, sh, gh, mask.len(), h_tok, mask);
            assert_eq!(slot_idx2, slot_idx, "re-seeding existing key must reuse slot");

            // Compare against single-state forward_trunk_cached
            let miss = net_fp32.forward_trunk_cached(sh, gh, ent, mask, pairs, goal, &mut sc_single);
            assert!(!miss);
            let v_ref = net_fp32.forward_value(&mut sc_single);
            net_fp32.forward_policy_q_into(acts, ai, ti, &mut sc_single, &mut pol_ref, &mut q_ref);

            assert!(
                (v_seed.value_unit - v_ref.value_unit).abs() < 1e-5,
                "FP32 seeded value diff={}",
                (v_seed.value_unit - v_ref.value_unit).abs()
            );
            for a in 0..n_act {
                assert!(
                    (pol_seed[a] - pol_ref[a]).abs() < 1e-5,
                    "FP32 seeded pol[{a}] diff={}",
                    (pol_seed[a] - pol_ref[a]).abs()
                );
                assert!(
                    (q_seed[a] - q_ref[a]).abs() < 1e-5,
                    "FP32 seeded q[{a}] diff={}",
                    (q_seed[a] - q_ref[a]).abs()
                );
            }
        }

        // VNNI: bit-exact across batch->seed vs single-state AND bit-exact across all VnniBackends!
        type VnniSeedResult = (u32, Vec<u32>, Vec<u32>);
        let mut ref_vnni_results: Option<Vec<VnniSeedResult>> = None;
        for &bk in &backends {
            let net_vnni = net_vnni_base.clone().with_backend(bk);
            let mut batch_vn = CpuV4VnniBatchScratch::for_net(&net_vnni, refs.len(), 48);
            net_vnni.forward_trunk_batch(&refs, &mut batch_vn);

            let mut sc_v_seed = CpuV4VnniScratch::for_config(&cfg, 48, n_act, 8);
            let mut sc_v_single = CpuV4VnniScratch::for_config(&cfg, 48, n_act, 8);
            let mut cur_results = Vec::with_capacity(samples.len());

            for (i, (ent, mask, pairs, goal, acts, ai, ti)) in samples.iter().enumerate() {
                let sh = 0xCC00 + i as u64;
                let gh = 0xDD00 + i as u64;
                let h_tok = batch_vn.state_tokens(i);
                let _ = net_vnni.seed_keyed_trunk_slot(&mut sc_v_seed, sh, gh, mask.len(), h_tok, mask);
                assert!(!sc_v_seed.active_kv_cached());
                let v_seed = net_vnni.forward_value(&mut sc_v_seed);
                net_vnni.forward_policy_q_into(acts, ai, ti, &mut sc_v_seed, &mut pol_seed, &mut q_seed);
                assert!(sc_v_seed.active_kv_cached());

                let hit = net_vnni.forward_trunk_cached(sh, gh, ent, mask, pairs, goal, &mut sc_v_seed);
                assert!(hit, "VNNI seeded slot {i} should hit forward_trunk_cached");
                assert!(sc_v_seed.active_kv_cached());
                net_vnni.forward_policy_q_into(acts, ai, ti, &mut sc_v_seed, &mut pol_warm, &mut q_warm);
                assert_eq!(pol_seed, pol_warm);
                assert_eq!(q_seed, q_warm);

                let miss = net_vnni.forward_trunk_cached(sh, gh, ent, mask, pairs, goal, &mut sc_v_single);
                assert!(!miss);
                let v_ref = net_vnni.forward_value(&mut sc_v_single);
                net_vnni.forward_policy_q_into(acts, ai, ti, &mut sc_v_single, &mut pol_ref, &mut q_ref);

                assert_eq!(
                    v_seed.value_unit.to_bits(),
                    v_ref.value_unit.to_bits(),
                    "VNNI {bk:?} seeded value must be bit-exact vs single"
                );
                assert_eq!(
                    pol_seed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    pol_ref.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "VNNI {bk:?} seeded policy must be bit-exact vs single"
                );
                assert_eq!(
                    q_seed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    q_ref.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "VNNI {bk:?} seeded Q must be bit-exact vs single"
                );
                cur_results.push((
                    v_seed.value_unit.to_bits(),
                    pol_seed.iter().map(|x| x.to_bits()).collect(),
                    q_seed.iter().map(|x| x.to_bits()).collect(),
                ));
            }
            if let Some(ref expected) = ref_vnni_results {
                assert_eq!(
                    &cur_results, expected,
                    "VNNI backend {bk:?} must be bit-exact against Scalar"
                );
            } else {
                ref_vnni_results = Some(cur_results);
            }
        }
    }

    #[ignore = "Run on idle CPU: cargo test -p cortex-nn --release -- --ignored v4_wave19_policy_bench --nocapture"]
    #[test]
    fn v4_wave19_policy_bench() {
        use std::time::Instant;

        let cfg = V4Config::tactical_192x3();
        let net_fp32 = make_v4_net_with_active_film(cfg, 202619);
        let net_vnni = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());
        let n_act = 16usize;

        for &n_ent in &[16usize, 32, 64] {
            let (ent, mask, pairs, goal, acts, ai, ti) =
                make_v4_inputs(&cfg, n_ent, n_act, 19_500 + n_ent as u64);
            let mut out_p = vec![0.0f32; n_act];
            let mut out_q = vec![0.0f32; n_act];
            let iters = 2000usize;

            // FP32 cold (ensure_policy_kv + policy head) & warm (prepacked K_t/V_h hit)
            let mut sc_fp = CpuV4Scratch::for_config(&cfg, n_ent, n_act, 2);
            net_fp32.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_fp);
            for _ in 0..20 {
                sc_fp.slots[0].kv_valid = false;
                net_fp32.forward_policy_q_into(&acts, &ai, &ti, &mut sc_fp, &mut out_p, &mut out_q);
            }
            let t0 = Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..iters {
                sc_fp.slots[0].kv_valid = false;
                net_fp32.forward_policy_q_into(&acts, &ai, &ti, &mut sc_fp, &mut out_p, &mut out_q);
                sink += out_p[0] + out_q[0];
            }
            let fp_cold_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                net_fp32.forward_policy_q_into(&acts, &ai, &ti, &mut sc_fp, &mut out_p, &mut out_q);
                sink += out_p[0] + out_q[0];
            }
            let fp_warm_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // VNNI cold & warm
            let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, n_ent, n_act, 2);
            net_vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_vn);
            for _ in 0..20 {
                sc_vn.v4.slots[0].kv_valid = false;
                net_vnni.forward_policy_q_into(&acts, &ai, &ti, &mut sc_vn, &mut out_p, &mut out_q);
            }
            let t2 = Instant::now();
            for _ in 0..iters {
                sc_vn.v4.slots[0].kv_valid = false;
                net_vnni.forward_policy_q_into(&acts, &ai, &ti, &mut sc_vn, &mut out_p, &mut out_q);
                sink += out_p[0] + out_q[0];
            }
            let vn_cold_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t3 = Instant::now();
            for _ in 0..iters {
                net_vnni.forward_policy_q_into(&acts, &ai, &ti, &mut sc_vn, &mut out_p, &mut out_q);
                sink += out_p[0] + out_q[0];
            }
            let vn_warm_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

            assert!(sink.is_finite());
            eprintln!(
                "[v4_wave19_policy_bench N={n_ent:2} A={n_act}] FP32({:?}) cold={fp_cold_us:6.2} us warm={fp_warm_us:5.2} us (kv_setup={:5.2} us) | VNNI({:?}) cold={vn_cold_us:6.2} us warm={vn_warm_us:5.2} us (kv_setup={:5.2} us)",
                net_fp32.tier(),
                fp_cold_us - fp_warm_us,
                net_vnni.backend(),
                vn_cold_us - vn_warm_us,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Wave 22 — Final-layer H[0] pruning, ACCUMULATE_RESIDUAL & D=192 reg-RMSNorm parity
    // -----------------------------------------------------------------------

    #[test]
    fn wave22_query0_attention_parity_and_edge_cases() {
        let tiers = v4_supported_tiers();
        let mut rng = SplitMix64::new(22_001);

        // 1. Parity vs full self_attend_v4 row 0 across shapes, head_dims, static & Smolgen.
        for &(n_heads, hd) in &[(6usize, 32usize), (4, 16), (3, 48)] {
            let d = n_heads * hd;
            let lut_entries = 64usize;
            let lut1: Vec<f32> = (0..n_heads * lut_entries)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let lut2: Vec<f32> = (0..n_heads * lut_entries)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let g1: Vec<f32> = (0..n_heads).map(|i| 0.7 + 0.1 * i as f32).collect();
            let g2: Vec<f32> = (0..n_heads).map(|i| -0.3 + 0.12 * i as f32).collect();

            for &n in &[1usize, 7, 15, 16, 17, 32, 48, 64, 70] {
                let n_pad16 = n.div_ceil(16) * 16;
                let qkv: Vec<f32> = (0..n * 3 * d)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.8)
                    .collect();
                let pair_codes: Vec<u32> = (0..n * n).map(|k| ((k * 13) % 80) as u32).collect();
                let mut mask_bias = vec![-1e9f32; n_pad16];
                for (j, slot) in mask_bias.iter_mut().take(n).enumerate() {
                    *slot = if j == 0 || j % 5 != 4 { 0.0 } else { -1e9 };
                }

                let mut kt = vec![0.0f32; hd * n_pad16];
                let mut vh = vec![0.0f32; n * hd];
                let mut probs = vec![0.0f32; 4 * n_pad16];
                let mut full_ctx = vec![0.0f32; n * d];
                let mut q0_ctx = vec![0.0f32; d];

                for &smolgen in &[false, true] {
                    let l2 = smolgen.then_some((lut2.as_slice(), g1.as_slice(), g2.as_slice()));
                    for &tier in &tiers {
                        simd::self_attend_v4(
                            tier,
                            n,
                            n_heads,
                            hd,
                            &qkv,
                            &pair_codes,
                            &lut1,
                            l2,
                            lut_entries,
                            &mask_bias,
                            &mut kt,
                            &mut vh,
                            &mut probs,
                            &mut full_ctx,
                        );
                        simd::self_attend_v4_query0(
                            tier,
                            n,
                            n_heads,
                            hd,
                            &qkv,
                            &pair_codes[..n],
                            &lut1,
                            l2,
                            lut_entries,
                            &mask_bias,
                            &mut probs,
                            &mut q0_ctx,
                        );
                        let max_diff = full_ctx[..d]
                            .iter()
                            .zip(q0_ctx.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-5,
                            "self_attend_v4_query0 mismatch {tier:?} H={n_heads} hd={hd} N={n} smolgen={smolgen}: max_diff={max_diff:.3e}"
                        );
                    }
                }
            }
        }

        // 2. Extreme underflow (< -88.0 -> exact 0.0) & NaN propagation across all tiers.
        let n_heads = 2usize;
        let hd = 32usize;
        let d = n_heads * hd;
        let n = 19usize;
        let n_pad16 = n.div_ceil(16) * 16;
        let mut qkv = vec![0.0f32; n * 3 * d];
        for j in 0..n {
            for c in 0..d {
                qkv[j * 3 * d + 2 * d + c] = if j == 0 { 1.0 } else { 100.0 };
            }
        }
        let pair_codes_row0 = vec![0u32; n];
        let mut lut1 = vec![0.0f32; n_heads * 2];
        lut1[0] = 0.0;
        let mut mask_bias = vec![-1e9f32; n_pad16];
        mask_bias[0] = 0.0;
        for slot in mask_bias.iter_mut().take(n).skip(1) {
            *slot = -200.0; // diff = -200 < -88.0 -> exact 0 weight!
        }
        let mut probs = vec![0.0f32; n_pad16];
        let mut out0 = vec![0.0f32; d];
        for &tier in &tiers {
            simd::self_attend_v4_query0(
                tier,
                n,
                n_heads,
                hd,
                &qkv,
                &pair_codes_row0,
                &lut1,
                None,
                2,
                &mask_bias,
                &mut probs,
                &mut out0,
            );
            for (c, &v) in out0.iter().enumerate() {
                assert!(
                    (v - 1.0).abs() < 1e-6,
                    "query0 underflow {tier:?} c={c}: got {v}, expected 1.0"
                );
            }
        }

        // Inject NaN in key 17 and verify NaN propagates across all tiers.
        let mut qkv_nan = qkv.clone();
        qkv_nan[17 * 3 * d + d] = f32::NAN;
        mask_bias[17] = 0.0;
        for &tier in &tiers {
            simd::self_attend_v4_query0(
                tier,
                n,
                n_heads,
                hd,
                &qkv_nan,
                &pair_codes_row0,
                &lut1,
                None,
                2,
                &mask_bias,
                &mut probs,
                &mut out0,
            );
            assert!(
                out0[..hd].iter().all(|v| v.is_nan()),
                "query0 NaN did not propagate for head 0 on {tier:?}"
            );
        }
    }

    #[test]
    fn wave22_accumulate_residual_and_d192_rmsnorm_bit_exact() {
        use crate::v4_vnni::{
            PackedI8Matrix, gemm_w8u7, gemm_w8u7_add_residual, quantize_activations_u7,
            rms_norm_batch_u7, rms_norm_film_batch_u7,
        };

        let backends = wave8_supported_vnni_backends();
        let tiers = v4_supported_tiers();
        let mut rng = SplitMix64::new(22_002);

        // 1. ACCUMULATE_RESIDUAL bit-exact across all backends & vs separate gemm_w8u7 + add.
        for &d_in in &[16usize, 23, 192] {
            let k_pad4 = d_in.div_ceil(4) * 4;
            for &d_out in &[13usize, 16, 24, 32, 48, 64, 77, 192] {
                let w_f32: Vec<f32> = (0..d_in * d_out)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4)
                    .collect();
                let w_q = PackedI8Matrix::from_f32(&w_f32, d_in, d_out);
                let bias: Vec<f32> = (0..d_out)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.25)
                    .collect();

                for &n in &[1usize, 2, 3, 4, 5, 6, 7, 13] {
                    let x_f32: Vec<f32> = (0..n * d_in)
                        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 2.0)
                        .collect();
                    let init_res: Vec<f32> = (0..n * d_out)
                        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 3.0)
                        .collect();
                    let mut x_u7 = vec![0u8; n * k_pad4];
                    let mut x_scales = vec![0.0f32; n];
                    let mut x_mins = vec![0.0f32; n];
                    quantize_activations_u7(
                        VnniBackend::Scalar,
                        n,
                        d_in,
                        &x_f32,
                        &mut x_u7,
                        &mut x_scales,
                        &mut x_mins,
                    );

                    for use_bias in [false, true] {
                        let b_opt = use_bias.then_some(bias.as_slice());
                        let mut ref_tmp = vec![0.0f32; n * d_out];
                        gemm_w8u7(
                            VnniBackend::Scalar,
                            n,
                            &w_q,
                            &x_u7,
                            &x_scales,
                            &x_mins,
                            b_opt,
                            &mut ref_tmp,
                        );
                        let mut ref_res = init_res.clone();
                        for (a, b) in ref_res.iter_mut().zip(ref_tmp.iter()) {
                            *a += *b;
                        }

                        for &backend in &backends {
                            let mut got = init_res.clone();
                            gemm_w8u7_add_residual(
                                backend,
                                n,
                                &w_q,
                                &x_u7,
                                &x_scales,
                                &x_mins,
                                b_opt,
                                &mut got,
                            );
                            for (idx, (g, r)) in got.iter().zip(ref_res.iter()).enumerate() {
                                assert_eq!(
                                    g.to_bits(),
                                    r.to_bits(),
                                    "ACCUMULATE_RESIDUAL mismatch {backend:?} n={n} k={d_in} o={d_out} bias={use_bias} idx={idx}: {g} vs {r}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. D == 192 register-resident RMSNorm(±FiLM) -> u7 bit-exact across ALL VnniBackends
        //    (including constant, +0.0, -0.0, NaN, +Inf, -Inf, subnormal, and extreme rows!).
        let d = 192usize;
        let n_rows = 11usize;
        let mut x = vec![0.0f32; n_rows * d];
        // Row 0: normal random
        for v in &mut x[0..d] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 5.0;
        }
        // Row 1: all +0.0
        x[d..2 * d].fill(0.0);
        // Row 2: all -0.0
        x[2 * d..3 * d].fill(-0.0);
        // Row 3: constant positive
        x[3 * d..4 * d].fill(3.5);
        // Row 4: constant negative
        x[4 * d..5 * d].fill(-2.25);
        // Row 5: single NaN at lane 177
        for v in &mut x[5 * d..6 * d] {
            *v = rng.next_f32() - 0.5;
        }
        x[5 * d + 177] = f32::NAN;
        // Row 6: +Inf at lane 13
        for v in &mut x[6 * d..7 * d] {
            *v = rng.next_f32() - 0.5;
        }
        x[6 * d + 13] = f32::INFINITY;
        // Row 7: -Inf at lane 95
        for v in &mut x[7 * d..8 * d] {
            *v = rng.next_f32() - 0.5;
        }
        x[7 * d + 95] = f32::NEG_INFINITY;
        // Row 8: subnormal tiny values (range <= 1e-12)
        for (j, v) in x[8 * d..9 * d].iter_mut().enumerate() {
            *v = if j % 2 == 0 { 1e-40 } else { -1e-40 };
        }
        // Row 9: extreme ±1e38 values (overflows sum_sq to Inf)
        for (j, v) in x[9 * d..10 * d].iter_mut().enumerate() {
            *v = if j % 2 == 0 { 1e38 } else { -1e38 };
        }
        // Row 10: alternating large finite values near 1e10
        for (j, v) in x[10 * d..11 * d].iter_mut().enumerate() {
            *v = if j % 3 == 0 { 1e9 } else { -5e8 + j as f32 };
        }

        let gamma: Vec<f32> = (0..d).map(|_| 0.5 + rng.next_f32()).collect();
        let film_g: Vec<f32> = (0..d).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
        let film_b: Vec<f32> = (0..d).map(|_| (rng.next_f32() - 0.5) * 0.2).collect();

        for &tier in &tiers {
            let mut row_buf = vec![0.0f32; d];
            let mut ref_u7 = vec![0u8; n_rows * d];
            let mut ref_s = vec![0.0f32; n_rows];
            let mut ref_m = vec![0.0f32; n_rows];
            rms_norm_batch_u7(
                tier,
                VnniBackend::Scalar,
                n_rows,
                d,
                d,
                &x,
                &gamma,
                RMS_NORM_EPS,
                &mut row_buf,
                &mut ref_u7,
                &mut ref_s,
                &mut ref_m,
            );

            let mut ref_fu7 = vec![0u8; n_rows * d];
            let mut ref_fs = vec![0.0f32; n_rows];
            let mut ref_fm = vec![0.0f32; n_rows];
            rms_norm_film_batch_u7(
                tier,
                VnniBackend::Scalar,
                n_rows,
                d,
                d,
                &x,
                &gamma,
                &film_g,
                &film_b,
                RMS_NORM_EPS,
                &mut row_buf,
                &mut ref_fu7,
                &mut ref_fs,
                &mut ref_fm,
            );

            for &backend in &backends {
                let mut got_u7 = vec![0u8; n_rows * d];
                let mut got_s = vec![0.0f32; n_rows];
                let mut got_m = vec![0.0f32; n_rows];
                rms_norm_batch_u7(
                    tier,
                    backend,
                    n_rows,
                    d,
                    d,
                    &x,
                    &gamma,
                    RMS_NORM_EPS,
                    &mut row_buf,
                    &mut got_u7,
                    &mut got_s,
                    &mut got_m,
                );
                assert_eq!(got_u7, ref_u7, "D=192 rms_norm_batch_u7 u7 mismatch {tier:?}/{backend:?}");
                for r in 0..n_rows {
                    assert_eq!(
                        got_s[r].to_bits(),
                        ref_s[r].to_bits(),
                        "D=192 rms_norm scale mismatch {tier:?}/{backend:?} row={r}"
                    );
                    assert_eq!(
                        got_m[r].to_bits(),
                        ref_m[r].to_bits(),
                        "D=192 rms_norm min mismatch {tier:?}/{backend:?} row={r}"
                    );
                }

                let mut got_fu7 = vec![0u8; n_rows * d];
                let mut got_fs = vec![0.0f32; n_rows];
                let mut got_fm = vec![0.0f32; n_rows];
                rms_norm_film_batch_u7(
                    tier,
                    backend,
                    n_rows,
                    d,
                    d,
                    &x,
                    &gamma,
                    &film_g,
                    &film_b,
                    RMS_NORM_EPS,
                    &mut row_buf,
                    &mut got_fu7,
                    &mut got_fs,
                    &mut got_fm,
                );
                assert_eq!(
                    got_fu7, ref_fu7,
                    "D=192 rms_norm_film_batch_u7 u7 mismatch {tier:?}/{backend:?}"
                );
                for r in 0..n_rows {
                    assert_eq!(
                        got_fs[r].to_bits(),
                        ref_fs[r].to_bits(),
                        "D=192 rms_norm_film scale mismatch {tier:?}/{backend:?} row={r}"
                    );
                    assert_eq!(
                        got_fm[r].to_bits(),
                        ref_fm[r].to_bits(),
                        "D=192 rms_norm_film min mismatch {tier:?}/{backend:?} row={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn wave22_single_layer_and_value_only_parity() {
        let tiers = v4_supported_tiers();
        let vnni_backends = wave8_supported_vnni_backends();

        // Cover L = 1 (single-layer edge case!), L = 2, L = 3 × static/Smolgen × ±FiLM.
        let mut cfg_l1_film = V4Config::student_96x2();
        cfg_l1_film.n_layers = 1;
        let mut cfg_l1_nofilm = cfg_l1_film;
        cfg_l1_nofilm.goal_dim = 0;

        let cases: Vec<(&str, CpuV4Net)> = vec![
            ("L1_static_film", make_v4_net_with_active_film(cfg_l1_film, 22_101)),
            (
                "L1_smolgen_film",
                make_v4_net_with_active_smolgen(cfg_l1_film.with_smolgen(true), 22_102),
            ),
            (
                "L1_static_nofilm",
                CpuV4Net::deterministic_init(cfg_l1_nofilm, 22_103).expect("init L1 nofilm"),
            ),
            (
                "L1_smolgen_nofilm",
                make_v4_net_with_active_smolgen(cfg_l1_nofilm.with_smolgen(true), 22_104),
            ),
            (
                "L2_smolgen_film",
                make_v4_net_with_active_smolgen(V4Config::student_128x2().with_smolgen(true), 22_105),
            ),
            (
                "L3_192_smolgen_film",
                make_v4_net_with_active_smolgen(
                    V4Config::tactical_192x3().with_smolgen(true),
                    22_106,
                ),
            ),
        ];

        let mixed_ns = [1usize, 7, 16, 24, 32, 13, 19, 8];
        for (label, base_fp32) in &cases {
            let cfg = *base_fp32.config();
            let states_owned: Vec<_> = mixed_ns
                .iter()
                .enumerate()
                .map(|(i, &n_e)| make_v4_inputs(&cfg, n_e, 4, 22_200 + i as u64))
                .collect();
            let refs: Vec<V4StateRef<'_>> = states_owned
                .iter()
                .map(|(ent, mask, pairs, goal, _, _, _)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            // FP32: eval_value_only & eval_batch vs forward_trunk + forward_value (< 1e-5)
            for &tier in &tiers {
                let net = base_fp32.clone().with_tier(tier);
                let mut sc = CpuV4Scratch::for_config(&cfg, 32, 4, 2);
                let mut b_sc = CpuV4BatchScratch::for_net(&net, 4, 32);
                let mut out_batch = vec![
                    CpuV4Value {
                        value_unit: f32::NAN,
                        aux_probs: [0.0; MAX_V4_AUX_PROBS],
                        aux_probs_len: 0,
                        aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                        aux_scalars_len: 0,
                    };
                    refs.len()
                ];
                net.eval_batch(&refs, &mut b_sc, &mut out_batch);

                for (i, s) in refs.iter().enumerate() {
                    net.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc);
                    let v_full = net.forward_value(&mut sc);
                    let v_only = net.eval_value_only(
                        s.entities_flat,
                        s.entity_mask,
                        s.pair_codes,
                        s.goal,
                        &mut sc,
                    );
                    assert!(
                        (v_only.value_unit - v_full.value_unit).abs() < 1e-5,
                        "Wave22 FP32 eval_value_only {label} {tier:?} i={i}: {} vs {}",
                        v_only.value_unit,
                        v_full.value_unit
                    );
                    assert!(
                        (out_batch[i].value_unit - v_full.value_unit).abs() < 1e-5,
                        "Wave22 FP32 eval_batch {label} {tier:?} i={i}: {} vs {}",
                        out_batch[i].value_unit,
                        v_full.value_unit
                    );
                }
            }

            // VNNI: bit-exact across ALL VnniBackends & between eval_batch and eval_value_only,
            // plus < 1e-5 vs full forward_trunk + forward_value.
            let vnni_base = CpuV4VnniNet::from_cpu_v4(base_fp32.clone());
            let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
            let mut sc_v = CpuV4VnniScratch::for_config(&cfg, 32, 4, 2);
            let mut ref_full = Vec::with_capacity(refs.len());
            let mut ref_only = Vec::with_capacity(refs.len());
            for s in &refs {
                vnni_scalar.forward_trunk(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut sc_v,
                );
                ref_full.push(vnni_scalar.forward_value(&mut sc_v));
                ref_only.push(vnni_scalar.eval_value_only(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut sc_v,
                ));
            }

            for &backend in &vnni_backends {
                let vnni = vnni_base.clone().with_backend(backend);
                let mut vb_sc = CpuV4VnniBatchScratch::for_net(&vnni, 4, 32).with_max_chunk_tokens(48);
                let mut out_batch = vec![
                    CpuV4Value {
                        value_unit: f32::NAN,
                        aux_probs: [0.0; MAX_V4_AUX_PROBS],
                        aux_probs_len: 0,
                        aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                        aux_scalars_len: 0,
                    };
                    refs.len()
                ];
                vnni.eval_batch(&refs, &mut vb_sc, &mut out_batch);
                for (i, s) in refs.iter().enumerate() {
                    let v_only = vnni.eval_value_only(
                        s.entities_flat,
                        s.entity_mask,
                        s.pair_codes,
                        s.goal,
                        &mut sc_v,
                    );
                    assert_eq!(
                        v_only.value_unit.to_bits(),
                        ref_only[i].value_unit.to_bits(),
                        "Wave22 VNNI eval_value_only {label} {backend:?} i={i} not bit-exact"
                    );
                    assert_eq!(
                        out_batch[i].value_unit.to_bits(),
                        ref_only[i].value_unit.to_bits(),
                        "Wave22 VNNI eval_batch {label} {backend:?} i={i} not bit-exact"
                    );
                    assert!(
                        (out_batch[i].value_unit - ref_full[i].value_unit).abs() < 1e-5,
                        "Wave22 VNNI eval_batch vs full trunk {label} {backend:?} i={i}: {} vs {}",
                        out_batch[i].value_unit,
                        ref_full[i].value_unit
                    );
                }
            }
        }
    }

    #[ignore = "Run on idle CPU: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave22_16t_bench -- --ignored --nocapture"]
    #[test]
    fn v4_wave22_16t_bench() {
        use std::sync::Arc;
        use std::time::Instant;

        let cfg = V4Config::tactical_192x3();
        let base = make_v4_net_with_active_film(cfg, 202622);
        let net_vnni = Arc::new(CpuV4VnniNet::from_cpu_v4(base));
        let n_threads = 16usize;

        for &(n_ent, b_sz) in &[(16usize, 8usize), (32usize, 4usize), (32usize, 8usize)] {
            let owned: Vec<_> = (0..b_sz)
                .map(|i| make_v4_inputs(&cfg, n_ent, 4, 22_500 + (n_ent as u64) * 100 + i as u64))
                .collect();
            let owned = Arc::new(owned);
            let iters_per_thread = if n_ent <= 16 { 250usize } else { 120usize };
            let total_states = n_threads * iters_per_thread * b_sz;

            let barrier = Arc::new(std::sync::Barrier::new(n_threads + 1));
            let mut best_us = f64::INFINITY;
            for _round in 0..3 {
                let mut handles = Vec::with_capacity(n_threads);
                for _t in 0..n_threads {
                    let net = Arc::clone(&net_vnni);
                    let st = Arc::clone(&owned);
                    let bar = Arc::clone(&barrier);
                    handles.push(std::thread::spawn(move || {
                        let refs: Vec<V4StateRef<'_>> = st
                            .iter()
                            .map(|(ent, mask, pairs, goal, _, _, _)| V4StateRef {
                                entities_flat: ent,
                                entity_mask: mask,
                                pair_codes: pairs,
                                goal,
                            })
                            .collect();
                        let mut sc = CpuV4VnniBatchScratch::for_net(&net, b_sz, n_ent);
                        let mut out = vec![
                            CpuV4Value {
                                value_unit: 0.0,
                                aux_probs: [0.0; MAX_V4_AUX_PROBS],
                                aux_probs_len: 0,
                                aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                                aux_scalars_len: 0,
                            };
                            b_sz
                        ];
                        for _ in 0..4 {
                            net.eval_batch(&refs, &mut sc, &mut out);
                        }
                        bar.wait();
                        let mut sink = 0.0f32;
                        for _ in 0..iters_per_thread {
                            net.eval_batch(&refs, &mut sc, &mut out);
                            sink += out[0].value_unit;
                        }
                        assert!(sink.is_finite());
                    }));
                }
                barrier.wait();
                let t0 = Instant::now();
                for h in handles {
                    h.join().expect("16T worker join");
                }
                let elapsed_s = t0.elapsed().as_secs_f64();
                let us_per_state = elapsed_s * 1e6 / total_states as f64;
                if us_per_state < best_us {
                    best_us = us_per_state;
                }
            }
            let states_per_s = 1e6 / best_us;
            eprintln!(
                "[v4_wave22_16t_bench 192x3 16T N={n_ent:2} B={b_sz}] VNNI eval_batch: {best_us:.2} us/state ({states_per_s:.0} states/s)"
            );
        }
    }

    #[test]
    fn wave25c_l0_delta_cache_parity_fp32_and_vnni() {
        let tiers = v4_supported_tiers();
        let vnni_backends = wave8_supported_vnni_backends();

        let mut cfg_l1_film = V4Config::student_96x2();
        cfg_l1_film.n_layers = 1;
        let mut cfg_l1_nofilm = cfg_l1_film;
        cfg_l1_nofilm.goal_dim = 0;

        let cases: Vec<(&str, CpuV4Net)> = vec![
            ("L1_static_film", make_v4_net_with_active_film(cfg_l1_film, 25_101)),
            (
                "L1_smolgen_film",
                make_v4_net_with_active_smolgen(cfg_l1_film.with_smolgen(true), 25_102),
            ),
            (
                "L1_static_nofilm",
                CpuV4Net::deterministic_init(cfg_l1_nofilm, 25_103).expect("init L1 nofilm"),
            ),
            (
                "L1_smolgen_nofilm",
                make_v4_net_with_active_smolgen(cfg_l1_nofilm.with_smolgen(true), 25_104),
            ),
            (
                "L2_96_static_film",
                make_v4_net_with_active_film(V4Config::student_96x2(), 25_105),
            ),
            (
                "L2_128_smolgen_film",
                make_v4_net_with_active_smolgen(V4Config::student_128x2().with_smolgen(true), 25_106),
            ),
            (
                "L3_192_static_film",
                make_v4_net_with_active_film(V4Config::tactical_192x3(), 25_107),
            ),
            (
                "L3_192_smolgen_film",
                make_v4_net_with_active_smolgen(
                    V4Config::tactical_192x3().with_smolgen(true),
                    25_108,
                ),
            ),
        ];

        // Build a deterministic transition sequence covering:
        // 0: cold, 1: 0-dirty, 2: 1-dirty, 3: 2-dirty, 4: token-0-dirty (Smolgen!),
        // 5: goal-change, 6: n_entities-change, 7: full-dirty, 8: post-invalidate.
        for (label, base_fp32) in &cases {
            let cfg = *base_fp32.config();
            let n0 = 16usize;
            let a = 8usize;
            let (mut ent, mask, mut pairs, mut goal, acts, ai, ti) =
                make_v4_inputs(&cfg, n0, a, 25_200);
            let mut rng = SplitMix64::new(25_300);

            struct Step {
                tag: &'static str,
                ent: Vec<f32>,
                mask: Vec<f32>,
                pairs: Vec<u32>,
                goal: Vec<f32>,
                goal_hash: u64,
                sigs: Vec<u64>,
                invalidate_before: bool,
                expect_hit: bool,
                expect_dirty: usize,
            }

            let mut sigs: Vec<u64> = (0..n0 as u64).map(|i| 100 + i).collect();
            let mut steps = Vec::new();
            let mut push_step = |tag: &'static str,
                                 ent: &[f32],
                                 mask: &[f32],
                                 pairs: &[u32],
                                 goal: &[f32],
                                 goal_hash: u64,
                                 sigs: &[u64],
                                 invalidate_before: bool,
                                 expect_hit: bool,
                                 expect_dirty: usize| {
                steps.push(Step {
                    tag,
                    ent: ent.to_vec(),
                    mask: mask.to_vec(),
                    pairs: pairs.to_vec(),
                    goal: goal.to_vec(),
                    goal_hash,
                    sigs: sigs.to_vec(),
                    invalidate_before,
                    expect_hit,
                    expect_dirty,
                });
            };

            let mutate_row = |ent: &mut [f32], sigs: &mut [u64], row: usize, rng: &mut SplitMix64| {
                let ed = cfg.entity_dim;
                for v in &mut ent[row * ed..(row + 1) * ed] {
                    *v = rng.next_f32() * 2.0 - 1.0;
                }
                sigs[row] = sigs[row].wrapping_add(1000 + row as u64);
            };

            // Step 0: cold
            push_step("cold", &ent, &mask, &pairs, &goal, 1, &sigs, false, false, 0);
            // Step 1: 0-dirty (same entities & goal, mutated pair_codes to ensure attention runs fresh)
            pairs[3] = (pairs[3] + 17) % (cfg.pair_lut_entries() as u32);
            push_step("0-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 0);
            // Step 2: 1-dirty
            mutate_row(&mut ent, &mut sigs, 5, &mut rng);
            push_step("1-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 1);
            // Step 3: 2-dirty
            mutate_row(&mut ent, &mut sigs, 2, &mut rng);
            mutate_row(&mut ent, &mut sigs, 11, &mut rng);
            push_step("2-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 2);
            // Step 4: token-0-dirty (Smolgen reads H0[0]!)
            mutate_row(&mut ent, &mut sigs, 0, &mut rng);
            push_step("tok0-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 1);
            // Step 5: goal-change
            for g in &mut goal {
                *g = rng.next_f32() * 2.0 - 1.0;
            }
            push_step("goal-change", &ent, &mask, &pairs, &goal, 2, &sigs, false, false, 0);
            // Step 6: n_entities-change (16 -> 11)
            let n1 = 11usize;
            let (mut ent1, mask1, pairs1, _, _, _, _) = make_v4_inputs(&cfg, n1, a, 25_400);
            let mut sigs1: Vec<u64> = (0..n1 as u64).map(|i| 500 + i).collect();
            push_step("n-change", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, false, false, 0);
            // Step 7: full-dirty (all n1 rows changed -> full recompute)
            for r in 0..n1 {
                mutate_row(&mut ent1, &mut sigs1, r, &mut rng);
            }
            push_step("full-dirty", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, false, false, 0);
            // Step 8: 1-dirty after full-dirty, then invalidate -> full recompute
            mutate_row(&mut ent1, &mut sigs1, 0, &mut rng);
            push_step("post-full-1dirty", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, false, true, 1);
            push_step("post-invalidate", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, true, false, 0);

            // 1. FP32 parity across all supported SimdTiers
            for &tier in &tiers {
                let net = base_fp32.clone().with_tier(tier);
                let mut sc_ref = CpuV4Scratch::for_config(&cfg, n0, a, 2);
                let mut sc_inc = CpuV4Scratch::for_config(&cfg, n0, a, 2);
                let mut delta_trunk: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut delta_val: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut delta_shared: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);

                let mut exp_hits = 0u64;
                let mut exp_full = 0u64;
                for st in &steps {
                    if st.invalidate_before {
                        delta_trunk.invalidate();
                        delta_val.invalidate();
                        delta_shared.invalidate();
                    }
                    if st.expect_hit {
                        exp_hits += 1;
                    } else {
                        exp_full += 1;
                    }

                    net.forward_trunk(&st.ent, &st.mask, &st.pairs, &st.goal, &mut sc_ref);
                    let ref_toks = sc_ref.active_tokens().to_vec();
                    let ref_v = net.forward_value(&mut sc_ref);
                    let (ref_p, ref_q) = net.forward_policy_q(&acts, &ai, &ti, &mut sc_ref);
                    let ref_p = ref_p.to_vec();
                    let ref_q = ref_q.to_vec();

                    net.forward_trunk_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_trunk,
                        &mut sc_inc,
                    );
                    assert_eq!(delta_trunk.stats().hits, exp_hits, "{label} {tier:?} {}", st.tag);
                    assert_eq!(
                        delta_trunk.stats().full_recomputes,
                        exp_full,
                        "{label} {tier:?} {}",
                        st.tag
                    );
                    if st.expect_hit {
                        assert_eq!(delta_trunk.dirty_indices().len(), st.expect_dirty);
                    }
                    let inc_toks = sc_inc.active_tokens();
                    assert_eq!(inc_toks.len(), ref_toks.len());
                    let max_tok_diff = inc_toks
                        .iter()
                        .zip(ref_toks.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_tok_diff < 1e-5,
                        "FP32 trunk token diff {label} {tier:?} {}: {max_tok_diff}",
                        st.tag
                    );
                    let inc_v = net.forward_value(&mut sc_inc);
                    assert!(
                        (inc_v.value_unit - ref_v.value_unit).abs() < 1e-5,
                        "FP32 forward_value diff {label} {tier:?} {}: {} vs {}",
                        st.tag,
                        inc_v.value_unit,
                        ref_v.value_unit
                    );
                    let (inc_p, inc_q) = net.forward_policy_q(&acts, &ai, &ti, &mut sc_inc);
                    for i in 0..a {
                        assert!((inc_p[i] - ref_p[i]).abs() < 1e-5);
                        assert!((inc_q[i] - ref_q[i]).abs() < 1e-5);
                    }

                    // eval_value_incremental vs eval_value_only
                    let ref_vo = net.eval_value_only(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        &mut sc_ref,
                    );
                    let inc_vo = net.eval_value_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_val,
                        &mut sc_inc,
                    );
                    assert!(
                        (inc_vo.value_unit - ref_vo.value_unit).abs() < 1e-5,
                        "FP32 eval_value_incremental diff {label} {tier:?} {}: {} vs {}",
                        st.tag,
                        inc_vo.value_unit,
                        ref_vo.value_unit
                    );
                    for i in 0..cfg.aux_probs {
                        assert!((inc_vo.aux_probs[i] - ref_vo.aux_probs[i]).abs() < 1e-5);
                    }
                    for i in 0..cfg.aux_scalars {
                        assert!((inc_vo.aux_scalars[i] - ref_vo.aux_scalars[i]).abs() < 1e-5);
                    }

                    // Interleaved eval_value_incremental -> forward_trunk_incremental sharing one cache (critical for L=1!)
                    let shared_vo = net.eval_value_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_shared,
                        &mut sc_inc,
                    );
                    assert!((shared_vo.value_unit - ref_vo.value_unit).abs() < 1e-5);
                    net.forward_trunk_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_shared,
                        &mut sc_inc,
                    );
                    let shared_v = net.forward_value(&mut sc_inc);
                    assert!((shared_v.value_unit - ref_v.value_unit).abs() < 1e-5);
                }
            }

            // 2. VNNI 0-ULP bit-exact parity across ALL supported VnniBackends!
            let vnni_base = CpuV4VnniNet::from_cpu_v4(base_fp32.clone());
            let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
            let mut sc_sref = CpuV4VnniScratch::for_config(&cfg, n0, a, 2);
            let mut ref_scalar_toks = Vec::with_capacity(steps.len());
            let mut ref_scalar_val = Vec::with_capacity(steps.len());
            let mut ref_scalar_vo = Vec::with_capacity(steps.len());
            for st in &steps {
                vnni_scalar.forward_trunk(&st.ent, &st.mask, &st.pairs, &st.goal, &mut sc_sref);
                ref_scalar_toks.push(sc_sref.active_tokens().to_vec());
                ref_scalar_val.push(vnni_scalar.forward_value(&mut sc_sref));
                ref_scalar_vo.push(vnni_scalar.eval_value_only(
                    &st.ent,
                    &st.mask,
                    &st.pairs,
                    &st.goal,
                    &mut sc_sref,
                ));
            }

            for &backend in &vnni_backends {
                let vnni = vnni_base.clone().with_backend(backend);
                let mut sc_vinc = CpuV4VnniScratch::for_config(&cfg, n0, a, 2);
                let mut delta_trunk: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut delta_val: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut delta_shared: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);

                for (si, st) in steps.iter().enumerate() {
                    if st.invalidate_before {
                        delta_trunk.invalidate();
                        delta_val.invalidate();
                        delta_shared.invalidate();
                    }
                    vnni.forward_trunk_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_trunk,
                        &mut sc_vinc,
                    );
                    let got_toks = sc_vinc.active_tokens();
                    assert_eq!(got_toks.len(), ref_scalar_toks[si].len());
                    for (k, (&a_f, &b_f)) in
                        got_toks.iter().zip(ref_scalar_toks[si].iter()).enumerate()
                    {
                        assert_eq!(
                            a_f.to_bits(),
                            b_f.to_bits(),
                            "VNNI trunk incremental not 0-ULP bit-exact {label} {backend:?} {} idx={k}: {a_f} vs {b_f}",
                            st.tag
                        );
                    }
                    let got_v = vnni.forward_value(&mut sc_vinc);
                    assert_eq!(
                        got_v.value_unit.to_bits(),
                        ref_scalar_val[si].value_unit.to_bits(),
                        "VNNI forward_value incremental not 0-ULP bit-exact {label} {backend:?} {}",
                        st.tag
                    );

                    let got_vo = vnni.eval_value_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_val,
                        &mut sc_vinc,
                    );
                    assert_eq!(
                        got_vo.value_unit.to_bits(),
                        ref_scalar_vo[si].value_unit.to_bits(),
                        "VNNI eval_value_incremental not 0-ULP bit-exact {label} {backend:?} {}",
                        st.tag
                    );
                    for i in 0..cfg.aux_probs {
                        assert_eq!(
                            got_vo.aux_probs[i].to_bits(),
                            ref_scalar_vo[si].aux_probs[i].to_bits()
                        );
                    }
                    for i in 0..cfg.aux_scalars {
                        assert_eq!(
                            got_vo.aux_scalars[i].to_bits(),
                            ref_scalar_vo[si].aux_scalars[i].to_bits()
                        );
                    }

                    // Interleaved shared cache parity (0 ULP even on L=1!)
                    let shared_vo = vnni.eval_value_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_shared,
                        &mut sc_vinc,
                    );
                    assert_eq!(
                        shared_vo.value_unit.to_bits(),
                        ref_scalar_vo[si].value_unit.to_bits()
                    );
                    vnni.forward_trunk_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_shared,
                        &mut sc_vinc,
                    );
                    let shared_v = vnni.forward_value(&mut sc_vinc);
                    assert_eq!(
                        shared_v.value_unit.to_bits(),
                        ref_scalar_val[si].value_unit.to_bits()
                    );
                }
            }
        }
    }

    #[ignore = "Run on idle CPU: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave25c_l0_delta_bench -- --ignored --nocapture"]
    #[test]
    fn v4_wave25c_l0_delta_bench() {
        use std::hint::black_box;

        let models = [
            ("192x3", V4Config::tactical_192x3()),
            ("96x2", V4Config::student_96x2()),
        ];

        for &(m_name, cfg) in &models {
            let net_fp32 = make_v4_net_with_active_film(cfg, 202625);
            let net_vnni = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());
            let ed = cfg.entity_dim;

            for &n_ent in &[16usize, 32, 64] {
                let (ent_a, mask, pairs, goal, _, _, _) =
                    make_v4_inputs(&cfg, n_ent, 4, 25_900 + n_ent as u64);
                let mut ent_b = ent_a.clone();
                for j in 0..ed {
                    ent_b[ed + j] = -ent_a[ed + j] * 0.75 + 0.1;
                    ent_b[2 * ed + j] = -ent_a[2 * ed + j] * 0.75 - 0.1;
                }
                let sigs_a: Vec<u64> = (0..n_ent as u64).collect();
                let mut sigs_b1 = sigs_a.clone();
                sigs_b1[1] = 1_000_001;
                let mut sigs_b2 = sigs_a.clone();
                sigs_b2[1] = 1_000_001;
                sigs_b2[2] = 1_000_002;

                let iters = match (m_name, n_ent) {
                    ("96x2", 16) => 1200usize,
                    ("96x2", 32) => 600,
                    ("96x2", _) => 300,
                    (_, 16) => 400,
                    (_, 32) => 200,
                    _ => 100,
                };
                let rounds = 15usize;

                fn bench_interleaved_3(
                    iters: usize,
                    rounds: usize,
                    mut f0: impl FnMut(usize) -> f32,
                    mut f1: impl FnMut(usize) -> f32,
                    mut f2: impl FnMut(usize) -> f32,
                ) -> (f64, f64, f64) {
                    use std::hint::black_box;
                    use std::time::Instant;
                    let mut sink = 0.0f32;
                    for i in 0..16 {
                        sink += f0(i) + f1(i) + f2(i);
                    }
                    let _ = black_box(sink);
                    let mut best = [f64::INFINITY; 3];
                    for _ in 0..rounds {
                        let t0 = Instant::now();
                        let mut s0 = 0.0f32;
                        for i in 0..iters {
                            s0 += f0(i);
                        }
                        let u0 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                        let _ = black_box(s0);

                        let t1 = Instant::now();
                        let mut s1 = 0.0f32;
                        for i in 0..iters {
                            s1 += f1(i);
                        }
                        let u1 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                        let _ = black_box(s1);

                        let t2 = Instant::now();
                        let mut s2 = 0.0f32;
                        for i in 0..iters {
                            s2 += f2(i);
                        }
                        let u2 = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
                        let _ = black_box(s2);

                        best[0] = best[0].min(u0);
                        best[1] = best[1].min(u1);
                        best[2] = best[2].min(u2);
                    }
                    (best[0], best[1], best[2])
                }

                // VNNI interleaved A/B benchmarks (separate caches so k1 & k2 stay warmed across rounds!)
                let mut sc_v0 = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_v1 = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_v2 = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
                let mut delta_v1: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);
                let mut delta_v2: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);

                let (vnni_trunk_full, vnni_trunk_k1, vnni_trunk_k2) = bench_interleaved_3(
                    iters,
                    rounds,
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_vnni.forward_trunk(black_box(e), &mask, &pairs, &goal, &mut sc_v0);
                        sc_v0.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_vnni.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut delta_v1,
                            &mut sc_v1,
                        );
                        sc_v1.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_vnni.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut delta_v2,
                            &mut sc_v2,
                        );
                        sc_v2.active_tokens()[0]
                    },
                );

                delta_v1.invalidate();
                delta_v2.invalidate();
                let (vnni_val_full, vnni_val_k1, vnni_val_k2) = bench_interleaved_3(
                    iters,
                    rounds,
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_vnni
                            .eval_value_only(black_box(e), &mask, &pairs, &goal, &mut sc_v0)
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_vnni
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut delta_v1,
                                &mut sc_v1,
                            )
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_vnni
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut delta_v2,
                                &mut sc_v2,
                            )
                            .value_unit
                    },
                );

                // FP32 interleaved A/B benchmarks
                let mut sc_f0 = CpuV4Scratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_f1 = CpuV4Scratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_f2 = CpuV4Scratch::for_config(&cfg, n_ent, 4, 2);
                let mut delta_f1: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);
                let mut delta_f2: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);

                let (fp32_trunk_full, fp32_trunk_k1, fp32_trunk_k2) = bench_interleaved_3(
                    iters,
                    rounds,
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_fp32.forward_trunk(black_box(e), &mask, &pairs, &goal, &mut sc_f0);
                        sc_f0.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_fp32.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut delta_f1,
                            &mut sc_f1,
                        );
                        sc_f1.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_fp32.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut delta_f2,
                            &mut sc_f2,
                        );
                        sc_f2.active_tokens()[0]
                    },
                );

                delta_f1.invalidate();
                delta_f2.invalidate();
                let (fp32_val_full, fp32_val_k1, fp32_val_k2) = bench_interleaved_3(
                    iters,
                    rounds,
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_fp32
                            .eval_value_only(black_box(e), &mask, &pairs, &goal, &mut sc_f0)
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_fp32
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut delta_f1,
                                &mut sc_f1,
                            )
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_fp32
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut delta_f2,
                                &mut sc_f2,
                            )
                            .value_unit
                    },
                );

                eprintln!(
                    "[wave25c {m_name:5} N={n_ent:2} VNNI] trunk: full={vnni_trunk_full:6.2}us k1={vnni_trunk_k1:6.2}us ({:.2}x) k2={vnni_trunk_k2:6.2}us ({:.2}x) | val: full={vnni_val_full:6.2}us k1={vnni_val_k1:6.2}us ({:.2}x) k2={vnni_val_k2:6.2}us ({:.2}x)",
                    vnni_trunk_full / vnni_trunk_k1,
                    vnni_trunk_full / vnni_trunk_k2,
                    vnni_val_full / vnni_val_k1,
                    vnni_val_full / vnni_val_k2,
                );
                eprintln!(
                    "[wave25c {m_name:5} N={n_ent:2} FP32] trunk: full={fp32_trunk_full:6.2}us k1={fp32_trunk_k1:6.2}us ({:.2}x) k2={fp32_trunk_k2:6.2}us ({:.2}x) | val: full={fp32_val_full:6.2}us k1={fp32_val_k1:6.2}us ({:.2}x) k2={fp32_val_k2:6.2}us ({:.2}x)",
                    fp32_trunk_full / fp32_trunk_k1,
                    fp32_trunk_full / fp32_trunk_k2,
                    fp32_val_full / fp32_val_k1,
                    fp32_val_full / fp32_val_k2,
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave 26A: Native W4Group32 Direct Nibble-VNNI Microkernel tests & bench
    // -----------------------------------------------------------------------

    #[test]
    fn v4_w4_native_simd_parity_and_cbin_v5_roundtrip() {
        let mut backends = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            backends.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            backends.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            backends.push(VnniBackend::Avx512Vnni);
        }

        // 1. Direct matrix GEMM parity across odd/tail dimensions (M=1,2,3,5,7,13, K=17,32,80,192, O=7,16,32,64,73).
        let mut rng = SplitMix64::new(26_001);
        for &(m, k, o) in &[
            (1usize, 17usize, 7usize),
            (2, 32, 16),
            (3, 80, 32),
            (5, 96, 48),
            (7, 192, 64),
            (13, 100, 73),
        ] {
            let w_f32: Vec<f32> = (0..k * o).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();
            let b_f32: Vec<f32> = (0..o).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1).collect();
            let x_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
            let mat = PackedW4Group32Matrix::from_f32(&w_f32, k, o);

            let k_pad32 = mat.k_pad32();
            let mut x_u7 = vec![0u8; m * k_pad32];
            let mut x_sc = vec![0.0f32; m];
            let mut x_mn = vec![0.0f32; m];
            v4_w4_vnni::quantize_activations_u7_pad32(
                VnniBackend::Scalar,
                m,
                k,
                &x_f32,
                &mut x_u7,
                &mut x_sc,
                &mut x_mn,
            );

            let mut ref_out = vec![0.0f32; m * o];
            v4_w4_vnni::gemm_w4u7(
                VnniBackend::Scalar,
                m,
                &mat,
                &x_u7,
                &x_sc,
                &x_mn,
                Some(&b_f32),
                &mut ref_out,
            );

            let mut ref_res = vec![0.25f32; m * o];
            v4_w4_vnni::gemm_w4u7_add_residual(
                VnniBackend::Scalar,
                m,
                &mat,
                &x_u7,
                &x_sc,
                &x_mn,
                Some(&b_f32),
                &mut ref_res,
            );

            for &backend in &backends {
                let mut got = vec![0.0f32; m * o];
                v4_w4_vnni::gemm_w4u7(
                    backend,
                    m,
                    &mat,
                    &x_u7,
                    &x_sc,
                    &x_mn,
                    Some(&b_f32),
                    &mut got,
                );
                let max_diff = got
                    .iter()
                    .zip(ref_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "W4 GEMM parity fail ({backend:?}, {m}x{k}x{o}): max_diff={max_diff}"
                );

                let mut got_res = vec![0.25f32; m * o];
                v4_w4_vnni::gemm_w4u7_add_residual(
                    backend,
                    m,
                    &mat,
                    &x_u7,
                    &x_sc,
                    &x_mn,
                    Some(&b_f32),
                    &mut got_res,
                );
                let max_res_diff = got_res
                    .iter()
                    .zip(ref_res.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_res_diff < 1e-5,
                    "W4 GEMM residual parity fail ({backend:?}, {m}x{k}x{o}): max_diff={max_res_diff}"
                );
            }
        }

        // 2. Full-network SIMD parity + .cbin v5 W4Group32 native load bit-exactness + eval_batch/eval_value_only parity.
        for &(label, cfg) in &[
            ("192x3_static", V4Config::tactical_192x3()),
            ("192x3_smolgen", V4Config::tactical_192x3().with_smolgen(true)),
            ("96x2_smolgen", V4Config::student_96x2().with_smolgen(true)),
        ] {
            let fp32 = make_v4_net_with_active_film(cfg, 26_100);
            let w4_from_net = CpuV4W4Net::from_v4_net(&fp32);

            // Save .cbin v5 W4Group32 and load via load_cbin_v5_w4_native -> bit-exact with from_v4_net!
            let path = std::env::temp_dir().join(format!("cortex_wave26a_{label}.cbin"));
            fp32.save_cbin_v5_compressed(&path, CbinFormat::W4Group32)
                .expect("save w4g32");
            let w4_loaded = load_cbin_v5_w4_native(&path, Some(cfg.schema_hash))
                .expect("load_cbin_v5_w4_native");
            // Schema mismatch must fail closed.
            assert!(load_cbin_v5_w4_native(&path, Some(cfg.schema_hash ^ 1)).is_err());
            let _ = std::fs::remove_file(&path);

            // Non-W4Group32 (.cbin v5 W8) must fail closed in load_cbin_v5_w4_native.
            let path_w8 = std::env::temp_dir().join(format!("cortex_wave26a_{label}_w8.cbin"));
            fp32.save_cbin_v5_compressed(&path_w8, CbinFormat::W8)
                .expect("save w8");
            assert!(load_cbin_v5_w4_native(&path_w8, Some(cfg.schema_hash)).is_err());
            let _ = std::fs::remove_file(&path_w8);

            let (ent, mask, pairs, goal, acts, ai, ti) = make_v4_inputs(&cfg, 19, 13, 26_200);
            let mut sc_ref = CpuV4W4Scratch::for_config(&cfg, 19, 13, 4);
            let net_ref = w4_from_net.clone().with_backend(VnniBackend::Scalar);
            net_ref.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ref);
            let ref_toks = sc_ref.active_tokens().to_vec();
            let ref_val = net_ref.forward_value(&mut sc_ref);
            let (ref_pol, ref_q) = net_ref.forward_policy_q(&acts, &ai, &ti, &mut sc_ref);
            let ref_pol = ref_pol.to_vec();
            let ref_q = ref_q.to_vec();

            // Verify loaded checkpoint matches from_v4_net bit-for-bit.
            let mut sc_ld = CpuV4W4Scratch::for_config(&cfg, 19, 13, 4);
            let ld_scalar = w4_loaded.clone().with_backend(VnniBackend::Scalar);
            ld_scalar.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ld);
            assert_eq!(sc_ld.active_tokens(), ref_toks.as_slice());
            let ld_val = ld_scalar.forward_value(&mut sc_ld);
            assert_eq!(ld_val.value_unit.to_bits(), ref_val.value_unit.to_bits());

            // Verify every supported SIMD backend matches Scalar reference (< 1e-5, targeting 0 ULP).
            for &backend in &backends {
                let net_b = w4_loaded.clone().with_backend(backend);
                let mut sc_b = CpuV4W4Scratch::for_config(&cfg, 19, 13, 4);
                net_b.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_b);
                let max_tok = sc_b
                    .active_tokens()
                    .iter()
                    .zip(ref_toks.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_tok < 1e-5,
                    "W4 trunk SIMD parity fail ({label} {backend:?}): max_tok={max_tok}"
                );
                let vb = net_b.forward_value(&mut sc_b);
                assert!(
                    (vb.value_unit - ref_val.value_unit).abs() < 1e-5,
                    "W4 val parity fail ({label} {backend:?}): {} vs {}",
                    vb.value_unit,
                    ref_val.value_unit
                );
                let mut pol_b = vec![0.0f32; 13];
                let mut q_b = vec![0.0f32; 13];
                net_b.forward_policy_q_into(&acts, &ai, &ti, &mut sc_b, &mut pol_b, &mut q_b);
                for i in 0..13 {
                    assert!(
                        (pol_b[i] - ref_pol[i]).abs() < 1e-5,
                        "W4 pol parity fail ({label} {backend:?})[{i}]: {} vs {}",
                        pol_b[i],
                        ref_pol[i]
                    );
                    assert!(
                        (q_b[i] - ref_q[i]).abs() < 1e-5,
                        "W4 q parity fail ({label} {backend:?})[{i}]: {} vs {}",
                        q_b[i],
                        ref_q[i]
                    );
                }

                // eval_value_only parity vs forward_trunk + forward_value
                let vo = net_b.eval_value_only(&ent, &mask, &pairs, &goal, &mut sc_b);
                assert!(
                    (vo.value_unit - ref_val.value_unit).abs() < 1e-5,
                    "W4 eval_value_only parity fail ({label} {backend:?}): {} vs {}",
                    vo.value_unit,
                    ref_val.value_unit
                );

                // eval_batch + forward_trunk_batch parity across mixed-N states
                let (e2, m2, p2, g2, _, _, _) = make_v4_inputs(&cfg, 12, 4, 26_201);
                let refs = [
                    V4StateRef {
                        entities_flat: &ent,
                        entity_mask: &mask,
                        pair_codes: &pairs,
                        goal: &goal,
                    },
                    V4StateRef {
                        entities_flat: &e2,
                        entity_mask: &m2,
                        pair_codes: &p2,
                        goal: &g2,
                    },
                ];
                let mut bsc = CpuV4W4BatchScratch::for_net(&net_b, 2, 19);
                let mut bout = vec![vo; 2];
                net_b.eval_batch(&refs, &mut bsc, &mut bout);
                assert!(
                    (bout[0].value_unit - ref_val.value_unit).abs() < 1e-5,
                    "W4 eval_batch[0] parity fail ({label} {backend:?}): {} vs {}",
                    bout[0].value_unit,
                    ref_val.value_unit
                );
                let vo2 = net_b.eval_value_only(&e2, &m2, &p2, &g2, &mut sc_b);
                assert!(
                    (bout[1].value_unit - vo2.value_unit).abs() < 1e-5,
                    "W4 eval_batch[1] parity fail ({label} {backend:?}): {} vs {}",
                    bout[1].value_unit,
                    vo2.value_unit
                );
                net_b.forward_trunk_batch(&refs, &mut bsc);
                let b_tok_diff = bsc
                    .state_tokens(0)
                    .iter()
                    .zip(ref_toks.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    b_tok_diff < 1e-5,
                    "W4 forward_trunk_batch[0] parity fail ({label} {backend:?}): {b_tok_diff}"
                );
            }
        }
    }

    #[test]
    fn v4_w4_native_accuracy_vs_w4_expanded_and_ram() {
        fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            if na > 0.0 && nb > 0.0 {
                dot / (na.sqrt() * nb.sqrt())
            } else {
                1.0
            }
        }

        fn spearman_corr(a: &[f32], b: &[f32]) -> f64 {
            let rank = |xs: &[f32]| -> Vec<f64> {
                let mut idx: Vec<usize> = (0..xs.len()).collect();
                idx.sort_by(|&i, &j| xs[i].total_cmp(&xs[j]));
                let mut r = vec![0.0f64; xs.len()];
                for (pos, &i) in idx.iter().enumerate() {
                    r[i] = pos as f64;
                }
                r
            };
            let ra = rank(a);
            let rb = rank(b);
            let ma = ra.iter().sum::<f64>() / ra.len() as f64;
            let mb = rb.iter().sum::<f64>() / rb.len() as f64;
            let mut num = 0.0f64;
            let mut da = 0.0f64;
            let mut db = 0.0f64;
            for i in 0..ra.len() {
                let xa = ra[i] - ma;
                let xb = rb[i] - mb;
                num += xa * xb;
                da += xa * xa;
                db += xb * xb;
            }
            if da > 0.0 && db > 0.0 {
                num / (da.sqrt() * db.sqrt())
            } else {
                1.0
            }
        }

        // 1. Standard deterministic_init 192x3 accuracy (honest comparison: W8 vs native W4 vs W4->W8 expanded).
        let cfg = V4Config::tactical_192x3();
        let fp32_std = make_v4_net_with_active_film(cfg, 26_300);
        let path_std = std::env::temp_dir().join("cortex_wave26a_acc_std_192x3.cbin");
        fp32_std
            .save_cbin_v5_compressed(&path_std, CbinFormat::W4Group32)
            .expect("save std w4g32");
        let w4_std = load_cbin_v5_w4_native(&path_std, Some(cfg.schema_hash)).expect("w4 std");
        let ex_std = load_cbin_v5_vnni(&path_std, Some(cfg.schema_hash)).expect("ex std");
        let _ = std::fs::remove_file(&path_std);

        // Resident RAM check: native W4Group32 must be substantially smaller than W8 expanded.
        let ram_w4 = w4_std.resident_weight_bytes();
        let ram_w8 = ex_std.resident_bytes();
        let mat_w4 = w4_std.quantized_matrix_bytes();
        eprintln!(
            "[wave26a RAM 192x3] native W4 total={ram_w4} B (matrices={mat_w4} B) vs W8 expanded={ram_w8} B (ratio={:.2}x)",
            ram_w8 as f64 / ram_w4 as f64
        );
        assert!(
            ram_w4 < ram_w8 * 70 / 100,
            "expected native W4 RAM ({ram_w4}) < 70% of W8 ({ram_w8})"
        );
        assert!(
            mat_w4 < 1_048_576,
            "expected 192x3 native W4 matrices ({mat_w4} B) to fit inside 1 MiB L2"
        );

        // Also check 96x2 student RAM.
        let cfg96 = V4Config::student_96x2();
        let fp96 = CpuV4Net::deterministic_init(cfg96, 26_301).expect("96x2");
        let w4_96 = CpuV4W4Net::from_v4_net(&fp96);
        let w8_96 = CpuV4VnniNet::from_cpu_v4(fp96);
        eprintln!(
            "[wave26a RAM 96x2 ] native W4 total={} B (matrices={} B) vs W8={} B (ratio={:.2}x)",
            w4_96.resident_weight_bytes(),
            w4_96.quantized_matrix_bytes(),
            w8_96.resident_bytes(),
            w8_96.resident_bytes() as f64 / w4_96.resident_weight_bytes() as f64
        );

        let eval_acc = |tag: &str, fp32: &CpuV4Net, w4_nat: &CpuV4W4Net, w4_exp: &CpuV4VnniNet| {
            let mut sc_fp = CpuV4Scratch::for_config(&cfg, 24, 16, 2);
            let mut sc_w4 = CpuV4W4Scratch::for_config(&cfg, 24, 16, 2);
            let mut sc_ex = CpuV4VnniScratch::for_config(&cfg, 24, 16, 2);
            let samples = 16usize;
            let (mut ve_w4, mut ve_ex) = (0.0f64, 0.0f64);
            let (mut pc_w4, mut pc_ex) = (0.0f64, 0.0f64);
            let (mut qs_w4, mut qs_ex) = (0.0f64, 0.0f64);
            let (mut tm_w4, mut tm_ex) = (0.0f64, 0.0f64);
            for s in 0..samples {
                let (ent, mask, pairs, goal, acts, ai, ti) =
                    make_v4_inputs(&cfg, 24, 16, 26_400 + s as u64);
                fp32.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_fp);
                let vf = fp32.forward_value(&mut sc_fp);
                let (pf, qf) = fp32.forward_policy_q(&acts, &ai, &ti, &mut sc_fp);

                w4_nat.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w4);
                let vw = w4_nat.forward_value(&mut sc_w4);
                let (pw, qw) = w4_nat.forward_policy_q(&acts, &ai, &ti, &mut sc_w4);

                w4_exp.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ex);
                let ve = w4_exp.forward_value(&mut sc_ex);
                let (pe, qe) = w4_exp.forward_policy_q(&acts, &ai, &ti, &mut sc_ex);

                ve_w4 += (vw.value_unit - vf.value_unit).abs() as f64;
                ve_ex += (ve.value_unit - vf.value_unit).abs() as f64;
                pc_w4 += cosine_sim(pw, pf);
                pc_ex += cosine_sim(pe, pf);
                qs_w4 += spearman_corr(qw, qf);
                qs_ex += spearman_corr(qe, qf);

                let ft = sc_fp.active_tokens();
                tm_w4 += sc_w4
                    .active_tokens()
                    .iter()
                    .zip(ft.iter())
                    .map(|(a, b)| (a - b).abs() as f64)
                    .sum::<f64>()
                    / ft.len() as f64;
                tm_ex += sc_ex
                    .active_tokens()
                    .iter()
                    .zip(ft.iter())
                    .map(|(a, b)| (a - b).abs() as f64)
                    .sum::<f64>()
                    / ft.len() as f64;
            }
            let n = samples as f64;
            let (vm_w4, vm_ex) = (ve_w4 / n, ve_ex / n);
            let (pc_w4, pc_ex) = (pc_w4 / n, pc_ex / n);
            let (qs_w4, qs_ex) = (qs_w4 / n, qs_ex / n);
            let (tm_w4, tm_ex) = (tm_w4 / n, tm_ex / n);
            eprintln!(
                "[wave26a ACC {tag:8}] native W4: val_mae={vm_w4:.5} pol_cos={pc_w4:.5} q_spearman={qs_w4:.5} tok_mae={tm_w4:.5}"
            );
            eprintln!(
                "[wave26a ACC {tag:8}] W4->W8 ex: val_mae={vm_ex:.5} pol_cos={pc_ex:.5} q_spearman={qs_ex:.5} tok_mae={tm_ex:.5}"
            );
            (vm_w4, vm_ex, pc_w4, pc_ex, qs_w4, qs_ex, tm_w4, tm_ex)
        };

        let (vm_w4_s, _vm_ex_s, pc_w4_s, _pc_ex_s, _qs_w4_s, _qs_ex_s, _tm_w4_s, _tm_ex_s) =
            eval_acc("std", &fp32_std, &w4_std, &ex_std);
        assert!(pc_w4_s > 0.96, "std native W4 pol_cos too low: {pc_w4_s}");
        assert!(vm_w4_s < 0.02, "std native W4 val_mae too high: {vm_w4_s}");

        // 2. Multi-scale entity/channel feature test: enc_proj has 1 small-scale entity group
        //    (e.g. coordinates/HP scaled 30x higher in input, weights 30x smaller) alongside a
        //    high-weight group (e.g. 1-hot flags). Per-column W4->W8 expansion collapses the
        //    30x-smaller weight group into ~2 W8 levels, while native W4Group32 preserves exact
        //    per-32-group 4-bit precision across every group!
        let mut w_out = fp32_std.weights().to_vec();
        let layout = cfg.layout();
        {
            for (w_off, d_in, d_out) in [
                (layout.enc_proj.w_off, layout.enc_proj.d_in, layout.enc_proj.d_out),
                (layout.act_proj.w_off, layout.act_proj.d_in, layout.act_proj.d_out),
            ] {
                let mat = &mut w_out[w_off..w_off + d_in * d_out];
                for k in 0..d_in {
                    let scale = if k < 32 { 30.0f32 } else { 0.5f32 };
                    for o in 0..d_out {
                        mat[k * d_out + o] *= scale;
                    }
                }
            }
        }
        let fp32_out = CpuV4Net::from_weights(cfg, w_out).expect("from_weights multiscale");
        let path_out = std::env::temp_dir().join("cortex_wave26a_acc_out_192x3.cbin");
        fp32_out
            .save_cbin_v5_compressed(&path_out, CbinFormat::W4Group32)
            .expect("save out w4g32");
        let w4_out = load_cbin_v5_w4_native(&path_out, Some(cfg.schema_hash)).expect("w4 out");
        let ex_out = load_cbin_v5_vnni(&path_out, Some(cfg.schema_hash)).expect("ex out");
        let _ = std::fs::remove_file(&path_out);

        let mut sc_fp = CpuV4Scratch::for_config(&cfg, 24, 16, 2);
        let mut sc_w4 = CpuV4W4Scratch::for_config(&cfg, 24, 16, 2);
        let mut sc_ex = CpuV4VnniScratch::for_config(&cfg, 24, 16, 2);
        let samples = 16usize;
        let (mut ve_w4, mut ve_ex) = (0.0f64, 0.0f64);
        let (mut pc_w4, mut pc_ex) = (0.0f64, 0.0f64);
        let (mut qs_w4, mut qs_ex) = (0.0f64, 0.0f64);
        let (mut tm_w4, mut tm_ex) = (0.0f64, 0.0f64);
        for s in 0..samples {
            let (mut ent, mask, pairs, goal, mut acts, ai, ti) =
                make_v4_inputs(&cfg, 24, 16, 26_500 + s as u64);
            // Balance input amplitude inversely with group weight scale so all groups contribute equally.
            for t in 0..24 {
                for k in 0..32 {
                    ent[t * cfg.entity_dim + k] *= 1.0 / 30.0;
                }
            }
            for a in 0..16 {
                for k in 0..32 {
                    acts[a * cfg.action_dim + k] *= 1.0 / 30.0;
                }
            }
            fp32_out.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_fp);
            let vf = fp32_out.forward_value(&mut sc_fp);
            let (pf, qf) = fp32_out.forward_policy_q(&acts, &ai, &ti, &mut sc_fp);

            w4_out.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w4);
            let vw = w4_out.forward_value(&mut sc_w4);
            let (pw, qw) = w4_out.forward_policy_q(&acts, &ai, &ti, &mut sc_w4);

            ex_out.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_ex);
            let ve = ex_out.forward_value(&mut sc_ex);
            let (pe, qe) = ex_out.forward_policy_q(&acts, &ai, &ti, &mut sc_ex);

            ve_w4 += (vw.value_unit - vf.value_unit).abs() as f64;
            ve_ex += (ve.value_unit - vf.value_unit).abs() as f64;
            pc_w4 += cosine_sim(pw, pf);
            pc_ex += cosine_sim(pe, pf);
            qs_w4 += spearman_corr(qw, qf);
            qs_ex += spearman_corr(qe, qf);

            let ft = sc_fp.active_tokens();
            tm_w4 += sc_w4
                .active_tokens()
                .iter()
                .zip(ft.iter())
                .map(|(a, b)| (a - b).abs() as f64)
                .sum::<f64>()
                / ft.len() as f64;
            tm_ex += sc_ex
                .active_tokens()
                .iter()
                .zip(ft.iter())
                .map(|(a, b)| (a - b).abs() as f64)
                .sum::<f64>()
                / ft.len() as f64;
        }
        let n = samples as f64;
        let (vm_w4_o, vm_ex_o) = (ve_w4 / n, ve_ex / n);
        let (pc_w4_o, pc_ex_o) = (pc_w4 / n, pc_ex / n);
        let (qs_w4_o, qs_ex_o) = (qs_w4 / n, qs_ex / n);
        let (tm_w4_o, tm_ex_o) = (tm_w4 / n, tm_ex / n);
        eprintln!(
            "[wave26a ACC mscale  ] native W4: val_mae={vm_w4_o:.5} pol_cos={pc_w4_o:.5} q_spearman={qs_w4_o:.5} tok_mae={tm_w4_o:.5}"
        );
        eprintln!(
            "[wave26a ACC mscale  ] W4->W8 ex: val_mae={vm_ex_o:.5} pol_cos={pc_ex_o:.5} q_spearman={qs_ex_o:.5} tok_mae={tm_ex_o:.5}"
        );
        assert!(
            tm_w4_o < tm_ex_o,
            "multiscale native W4Group32 must have strictly lower trunk error than W4->W8 ({tm_w4_o} vs {tm_ex_o})"
        );
        assert!(
            pc_w4_o > pc_ex_o,
            "multiscale native W4Group32 must have strictly higher policy cosine than W4->W8 ({pc_w4_o} vs {pc_ex_o})"
        );
        assert!(
            vm_w4_o < vm_ex_o,
            "multiscale native W4Group32 must have strictly lower val_mae than W4->W8 ({vm_w4_o} vs {vm_ex_o})"
        );
    }

    #[ignore = "Run on idle CPU: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave26a_w4_native_bench -- --ignored --nocapture"]
    #[test]
    fn v4_wave26a_w4_native_bench() {
        use std::hint::black_box;
        use std::sync::{Arc, Barrier};
        use std::time::Instant;

        fn bench_ab(
            iters: usize,
            rounds: usize,
            mut fa: impl FnMut() -> f32,
            mut fb: impl FnMut() -> f32,
        ) -> (f64, f64) {
            let mut warm = 0.0f32;
            for _ in 0..8 {
                warm += fa() + fb();
            }
            let _ = black_box(warm);
            let mut best_a = f64::INFINITY;
            let mut best_b = f64::INFINITY;
            for _ in 0..rounds {
                let t0 = Instant::now();
                let mut sa = 0.0f32;
                for _ in 0..iters {
                    sa += fa();
                }
                let ua = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let _ = black_box(sa);

                let t1 = Instant::now();
                let mut sb = 0.0f32;
                for _ in 0..iters {
                    sb += fb();
                }
                let ub = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let _ = black_box(sb);

                best_a = best_a.min(ua);
                best_b = best_b.min(ub);
            }
            (best_a, best_b)
        }

        let models = [
            ("192x3", V4Config::tactical_192x3()),
            ("96x2", V4Config::student_96x2()),
        ];

        for &(m_name, cfg) in &models {
            let fp32 = make_v4_net_with_active_film(cfg, 26_900);
            let net_w4 = Arc::new(CpuV4W4Net::from_v4_net(&fp32));
            let net_w8 = Arc::new(CpuV4VnniNet::from_cpu_v4(fp32));

            eprintln!(
                "[wave26a RAM {m_name:5}] W4 total={} B (mat={} B) | W8 total={} B | ratio={:.2}x | backend={:?}",
                net_w4.resident_weight_bytes(),
                net_w4.quantized_matrix_bytes(),
                net_w8.resident_bytes(),
                net_w8.resident_bytes() as f64 / net_w4.resident_weight_bytes() as f64,
                net_w4.backend()
            );

            for &n_ent in &[16usize, 32, 64] {
                let a = 16usize;
                let (ent, mask, pairs, goal, acts, ai, ti) =
                    make_v4_inputs(&cfg, n_ent, a, 26_950 + n_ent as u64);

                let iters_1t = match (m_name, n_ent) {
                    ("96x2", 16) => 1200usize,
                    ("96x2", 32) => 600,
                    ("96x2", _) => 300,
                    (_, 16) => 400,
                    (_, 32) => 200,
                    _ => 100,
                };
                let rounds = 15usize;

                let mut sc_w4 = CpuV4W4Scratch::for_config(&cfg, n_ent, a, 2);
                let mut sc_w8 = CpuV4VnniScratch::for_config(&cfg, n_ent, a, 2);
                let mut pol_w8 = vec![0.0f32; a];
                let mut qv_w8 = vec![0.0f32; a];
                let mut pol_w4 = vec![0.0f32; a];
                let mut qv_w4 = vec![0.0f32; a];

                // 1. 1T full trunk + value + policy/Q
                let (w8_full, w4_full) = bench_ab(
                    iters_1t,
                    rounds,
                    || {
                        net_w8.forward_trunk(black_box(&ent), &mask, &pairs, &goal, &mut sc_w8);
                        let v = net_w8.forward_value(&mut sc_w8);
                        net_w8.forward_policy_q_into(&acts, &ai, &ti, &mut sc_w8, &mut pol_w8, &mut qv_w8);
                        v.value_unit + pol_w8[0] + qv_w8[0]
                    },
                    || {
                        net_w4.forward_trunk(black_box(&ent), &mask, &pairs, &goal, &mut sc_w4);
                        let v = net_w4.forward_value(&mut sc_w4);
                        net_w4.forward_policy_q_into(&acts, &ai, &ti, &mut sc_w4, &mut pol_w4, &mut qv_w4);
                        v.value_unit + pol_w4[0] + qv_w4[0]
                    },
                );

                // 2. 1T eval_value_only
                let (w8_vo, w4_vo) = bench_ab(
                    iters_1t,
                    rounds,
                    || {
                        net_w8
                            .eval_value_only(black_box(&ent), &mask, &pairs, &goal, &mut sc_w8)
                            .value_unit
                    },
                    || {
                        net_w4
                            .eval_value_only(black_box(&ent), &mask, &pairs, &goal, &mut sc_w4)
                            .value_unit
                    },
                );

                // 3. 1T eval_batch (B=8 for N=16, B=4 for N=32, B=2 for N=64 -> M=128)
                let batch_b = (128 / n_ent).max(2);
                let refs: Vec<V4StateRef<'_>> = (0..batch_b)
                    .map(|_| V4StateRef {
                        entities_flat: &ent,
                        entity_mask: &mask,
                        pair_codes: &pairs,
                        goal: &goal,
                    })
                    .collect();
                let mut bsc_w4 = CpuV4W4BatchScratch::for_net(&net_w4, batch_b, n_ent);
                let mut bsc_w8 = CpuV4VnniBatchScratch::for_net(&net_w8, batch_b, n_ent);
                let dummy = CpuV4Value {
                    value_unit: 0.0,
                    aux_probs: [0.0; MAX_V4_AUX_PROBS],
                    aux_probs_len: 0,
                    aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                    aux_scalars_len: 0,
                };
                let mut bout_w8 = vec![dummy; batch_b];
                let mut bout_w4 = vec![dummy; batch_b];
                let iters_b = (iters_1t / batch_b).max(30);
                let (w8_bat_tot, w4_bat_tot) = bench_ab(
                    iters_b,
                    rounds,
                    || {
                        net_w8.eval_batch(black_box(&refs), &mut bsc_w8, &mut bout_w8);
                        bout_w8[0].value_unit
                    },
                    || {
                        net_w4.eval_batch(black_box(&refs), &mut bsc_w4, &mut bout_w4);
                        bout_w4[0].value_unit
                    },
                );
                let w8_bat = w8_bat_tot / batch_b as f64;
                let w4_bat = w4_bat_tot / batch_b as f64;

                // 4. 16T multi-core eval_batch throughput (interleaved rounds for fair A/B under load)
                let n_threads = 16usize;
                let iters_16t = (iters_b * 2).max(60);
                let run_16t_once = |use_w4: bool| -> f64 {
                    let barrier = Arc::new(Barrier::new(n_threads));
                    let t_start = Arc::new(std::sync::Mutex::new(None::<Instant>));
                    std::thread::scope(|scope| {
                        for tid in 0..n_threads {
                            let bar = Arc::clone(&barrier);
                            let ts = Arc::clone(&t_start);
                            let nw4 = Arc::clone(&net_w4);
                            let nw8 = Arc::clone(&net_w8);
                            let ent_r = &ent;
                            let mask_r = &mask;
                            let pairs_r = &pairs;
                            let goal_r = &goal;
                            scope.spawn(move || {
                                let lrefs: Vec<V4StateRef<'_>> = (0..batch_b)
                                    .map(|_| V4StateRef {
                                        entities_flat: ent_r,
                                        entity_mask: mask_r,
                                        pair_codes: pairs_r,
                                        goal: goal_r,
                                    })
                                    .collect();
                                let mut lbout = vec![dummy; batch_b];
                                if use_w4 {
                                    let mut lsc = CpuV4W4BatchScratch::for_net(&nw4, batch_b, n_ent);
                                    nw4.eval_batch(&lrefs, &mut lsc, &mut lbout);
                                    bar.wait();
                                    if tid == 0 {
                                        *ts.lock().unwrap() = Some(Instant::now());
                                    }
                                    bar.wait();
                                    let mut s = 0.0f32;
                                    for _ in 0..iters_16t {
                                        nw4.eval_batch(black_box(&lrefs), &mut lsc, &mut lbout);
                                        s += lbout[0].value_unit;
                                    }
                                    let _ = black_box(s);
                                } else {
                                    let mut lsc = CpuV4VnniBatchScratch::for_net(&nw8, batch_b, n_ent);
                                    nw8.eval_batch(&lrefs, &mut lsc, &mut lbout);
                                    bar.wait();
                                    if tid == 0 {
                                        *ts.lock().unwrap() = Some(Instant::now());
                                    }
                                    bar.wait();
                                    let mut s = 0.0f32;
                                    for _ in 0..iters_16t {
                                        nw8.eval_batch(black_box(&lrefs), &mut lsc, &mut lbout);
                                        s += lbout[0].value_unit;
                                    }
                                    let _ = black_box(s);
                                }
                            });
                        }
                    });
                    let elapsed_us = t_start.lock().unwrap().unwrap().elapsed().as_secs_f64() * 1e6;
                    let total_states = (n_threads * iters_16t * batch_b) as f64;
                    elapsed_us / total_states
                };

                let mut w8_16t = f64::INFINITY;
                let mut w4_16t = f64::INFINITY;
                for _ in 0..5 {
                    w8_16t = w8_16t.min(run_16t_once(false));
                    w4_16t = w4_16t.min(run_16t_once(true));
                }

                eprintln!(
                    "[wave26a {m_name:5} N={n_ent:2}] 1T full: W8={w8_full:6.2}us W4={w4_full:6.2}us ({:.2}x) | 1T val: W8={w8_vo:6.2}us W4={w4_vo:6.2}us ({:.2}x) | 1T bat(B={batch_b}): W8={w8_bat:6.2}us W4={w4_bat:6.2}us ({:.2}x) | 16T bat: W8={w8_16t:5.2}us/s ({:.1}k/s) W4={w4_16t:5.2}us/s ({:.1}k/s, {:.2}x)",
                    w8_full / w4_full,
                    w8_vo / w4_vo,
                    w8_bat / w4_bat,
                    1e3 / w8_16t,
                    1e3 / w4_16t,
                    w8_16t / w4_16t,
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave 29A: Fused neg_gsum_x8 in u7 quant + Layer0DeltaCache on CpuV4W4Net
    // -----------------------------------------------------------------------

    #[test]
    fn wave29a_w4_fused_gsum_and_l0_delta_bit_exact_parity() {
        let vnni_backends = wave8_supported_vnni_backends();

        // 1. Direct 0-ULP bit-exact parity of fused quantize_activations_u7_gsum + gemm_w4u7_gsum
        //    vs Wave 26A unfused quantize_activations_u7_pad32 + gemm_w4u7 across ALL 4 backends,
        //    odd/tail dims, constant rows, and NaN rows.
        let mut rng = SplitMix64::new(29_001);
        for &(m, k, o) in &[
            (1usize, 1usize, 7usize),
            (2, 16, 16),
            (3, 17, 16),
            (4, 32, 32),
            (5, 64, 32),
            (7, 80, 48),
            (6, 96, 64),
            (9, 100, 73),
            (8, 192, 64),
            (4, 512, 192),
        ] {
            let w_f32: Vec<f32> = (0..k * o).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();
            let b_f32: Vec<f32> = (0..o).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1).collect();
            let mut x_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
            if m >= 3 {
                // Constant row (inv_scale == 0.0)
                for v in &mut x_f32[k..2 * k] {
                    *v = 1.25;
                }
            }
            if m >= 4 {
                // NaN row (inv_scale == 0.0)
                x_f32[2 * k] = f32::NAN;
            }
            let mat = PackedW4Group32Matrix::from_f32(&w_f32, k, o);
            let k_pad32 = mat.k_pad32();
            let n_groups = mat.n_groups();

            // Reference: Wave 26A unfused Scalar path
            let mut ref_u7 = vec![0u8; m * k_pad32];
            let mut ref_sc = vec![0.0f32; m];
            let mut ref_mn = vec![0.0f32; m];
            v4_w4_vnni::quantize_activations_u7_pad32(
                VnniBackend::Scalar,
                m,
                k,
                &x_f32,
                &mut ref_u7,
                &mut ref_sc,
                &mut ref_mn,
            );
            let mut ref_out = vec![0.0f32; m * o];
            v4_w4_vnni::gemm_w4u7(
                VnniBackend::Scalar,
                m,
                &mat,
                &ref_u7,
                &ref_sc,
                &ref_mn,
                Some(&b_f32),
                &mut ref_out,
            );

            for &backend in &vnni_backends {
                let mut u7 = vec![0xAAu8; m * k_pad32];
                let mut sc = vec![-1.0f32; m];
                let mut mn = vec![-1.0f32; m];
                let mut ng = vec![0x5555_5555i32; m * n_groups];
                v4_w4_vnni::quantize_activations_u7_gsum(
                    backend, m, k, &x_f32, &mut u7, &mut sc, &mut mn, &mut ng,
                );
                assert_eq!(u7, ref_u7, "fused u7 mismatch ({backend:?}, {m}x{k})");
                for r in 0..m {
                    assert_eq!(sc[r].to_bits(), ref_sc[r].to_bits());
                    assert_eq!(mn[r].to_bits(), ref_mn[r].to_bits());
                    for g in 0..n_groups {
                        let exp_sum: i32 = ref_u7[r * k_pad32 + g * 32..r * k_pad32 + (g + 1) * 32]
                            .iter()
                            .map(|&b| b as i32)
                            .sum();
                        assert_eq!(
                            ng[r * n_groups + g],
                            -(exp_sum << 3),
                            "fused neg_gsum mismatch ({backend:?}, {m}x{k}, r={r}, g={g})"
                        );
                    }
                }
                let mut got = vec![0.0f32; m * o];
                v4_w4_vnni::gemm_w4u7_gsum(
                    backend,
                    m,
                    &mat,
                    &u7,
                    &sc,
                    &mn,
                    &ng,
                    Some(&b_f32),
                    &mut got,
                );
                for (idx, (&a_f, &b_f)) in got.iter().zip(ref_out.iter()).enumerate() {
                    assert_eq!(
                        a_f.to_bits(),
                        b_f.to_bits(),
                        "W4 fused-gsum GEMM not 0-ULP bit-exact ({backend:?}, {m}x{k}x{o}, idx={idx}): {a_f} vs {b_f}"
                    );
                }
            }
        }

        // 2. Full CpuV4W4Net Layer0DeltaCache 0-ULP bit-exact parity across:
        //    L=1,2,3 x static/Smolgen x +/-FiLM x all 4 VnniBackends x
        //    cold / 0-dirty / 1-dirty / 2-dirty / tok0-dirty / goal-change / n-change / full-dirty / invalidate / shared-cache!
        let mut cfg_l1_film = V4Config::student_96x2();
        cfg_l1_film.n_layers = 1;
        let mut cfg_l1_nofilm = cfg_l1_film;
        cfg_l1_nofilm.goal_dim = 0;

        let cases: Vec<(&str, CpuV4Net)> = vec![
            ("L1_static_film", make_v4_net_with_active_film(cfg_l1_film, 29_101)),
            (
                "L1_smolgen_film",
                make_v4_net_with_active_smolgen(cfg_l1_film.with_smolgen(true), 29_102),
            ),
            (
                "L1_static_nofilm",
                CpuV4Net::deterministic_init(cfg_l1_nofilm, 29_103).expect("init L1 nofilm"),
            ),
            (
                "L1_smolgen_nofilm",
                make_v4_net_with_active_smolgen(cfg_l1_nofilm.with_smolgen(true), 29_104),
            ),
            (
                "L2_96_static_film",
                make_v4_net_with_active_film(V4Config::student_96x2(), 29_105),
            ),
            (
                "L2_128_smolgen_film",
                make_v4_net_with_active_smolgen(V4Config::student_128x2().with_smolgen(true), 29_106),
            ),
            (
                "L3_192_static_film",
                make_v4_net_with_active_film(V4Config::tactical_192x3(), 29_107),
            ),
            (
                "L3_192_smolgen_film",
                make_v4_net_with_active_smolgen(
                    V4Config::tactical_192x3().with_smolgen(true),
                    29_108,
                ),
            ),
        ];

        for (label, base_fp32) in &cases {
            let cfg = *base_fp32.config();
            let n0 = 16usize;
            let a = 8usize;
            let (mut ent, mask, mut pairs, mut goal, acts, ai, ti) =
                make_v4_inputs(&cfg, n0, a, 29_200);
            let mut rng = SplitMix64::new(29_300);

            struct Step {
                tag: &'static str,
                ent: Vec<f32>,
                mask: Vec<f32>,
                pairs: Vec<u32>,
                goal: Vec<f32>,
                goal_hash: u64,
                sigs: Vec<u64>,
                invalidate_before: bool,
                expect_hit: bool,
                expect_dirty: usize,
            }

            let mut sigs: Vec<u64> = (0..n0 as u64).map(|i| 100 + i).collect();
            let mut steps = Vec::new();
            let mut push_step = |tag: &'static str,
                                 ent: &[f32],
                                 mask: &[f32],
                                 pairs: &[u32],
                                 goal: &[f32],
                                 goal_hash: u64,
                                 sigs: &[u64],
                                 invalidate_before: bool,
                                 expect_hit: bool,
                                 expect_dirty: usize| {
                steps.push(Step {
                    tag,
                    ent: ent.to_vec(),
                    mask: mask.to_vec(),
                    pairs: pairs.to_vec(),
                    goal: goal.to_vec(),
                    goal_hash,
                    sigs: sigs.to_vec(),
                    invalidate_before,
                    expect_hit,
                    expect_dirty,
                });
            };
            let mutate_row = |ent: &mut [f32], sigs: &mut [u64], row: usize, rng: &mut SplitMix64| {
                let ed = cfg.entity_dim;
                for v in &mut ent[row * ed..(row + 1) * ed] {
                    *v = rng.next_f32() * 2.0 - 1.0;
                }
                sigs[row] = sigs[row].wrapping_add(1000 + row as u64);
            };

            push_step("cold", &ent, &mask, &pairs, &goal, 1, &sigs, false, false, 0);
            pairs[3] = (pairs[3] + 17) % (cfg.pair_lut_entries() as u32);
            push_step("0-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 0);
            mutate_row(&mut ent, &mut sigs, 5, &mut rng);
            push_step("1-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 1);
            mutate_row(&mut ent, &mut sigs, 2, &mut rng);
            mutate_row(&mut ent, &mut sigs, 11, &mut rng);
            push_step("2-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 2);
            mutate_row(&mut ent, &mut sigs, 0, &mut rng);
            push_step("tok0-dirty", &ent, &mask, &pairs, &goal, 1, &sigs, false, true, 1);
            for g in &mut goal {
                *g = rng.next_f32() * 2.0 - 1.0;
            }
            push_step("goal-change", &ent, &mask, &pairs, &goal, 2, &sigs, false, false, 0);
            let n1 = 11usize;
            let (mut ent1, mask1, pairs1, _, _, _, _) = make_v4_inputs(&cfg, n1, a, 29_400);
            let mut sigs1: Vec<u64> = (0..n1 as u64).map(|i| 500 + i).collect();
            push_step("n-change", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, false, false, 0);
            for r in 0..n1 {
                mutate_row(&mut ent1, &mut sigs1, r, &mut rng);
            }
            push_step("full-dirty", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, false, false, 0);
            mutate_row(&mut ent1, &mut sigs1, 0, &mut rng);
            push_step("post-full-1dirty", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, false, true, 1);
            push_step("post-invalidate", &ent1, &mask1, &pairs1, &goal, 2, &sigs1, true, false, 0);

            let w4_base = CpuV4W4Net::from_v4_net(base_fp32);
            let w4_scalar = w4_base.clone().with_backend(VnniBackend::Scalar);
            let mut sc_sref = CpuV4W4Scratch::for_config(&cfg, n0, a, 2);
            let mut ref_toks = Vec::with_capacity(steps.len());
            let mut ref_val = Vec::with_capacity(steps.len());
            let mut ref_vo = Vec::with_capacity(steps.len());
            let mut ref_pol = Vec::with_capacity(steps.len());
            let mut ref_q = Vec::with_capacity(steps.len());
            for st in &steps {
                w4_scalar.forward_trunk(&st.ent, &st.mask, &st.pairs, &st.goal, &mut sc_sref);
                ref_toks.push(sc_sref.active_tokens().to_vec());
                ref_val.push(w4_scalar.forward_value(&mut sc_sref));
                let (p, q) = w4_scalar.forward_policy_q(&acts, &ai, &ti, &mut sc_sref);
                ref_pol.push(p.to_vec());
                ref_q.push(q.to_vec());
                ref_vo.push(w4_scalar.eval_value_only(
                    &st.ent,
                    &st.mask,
                    &st.pairs,
                    &st.goal,
                    &mut sc_sref,
                ));
            }

            for &backend in &vnni_backends {
                let net = w4_base.clone().with_backend(backend);
                let mut sc_inc = CpuV4W4Scratch::for_config(&cfg, n0, a, 2);
                let mut delta_trunk: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut delta_val: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut delta_shared: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n0);
                let mut exp_hits = 0u64;
                let mut exp_full = 0u64;

                for (si, st) in steps.iter().enumerate() {
                    if st.invalidate_before {
                        delta_trunk.invalidate();
                        delta_val.invalidate();
                        delta_shared.invalidate();
                    }
                    if st.expect_hit {
                        exp_hits += 1;
                    } else {
                        exp_full += 1;
                    }

                    net.forward_trunk_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_trunk,
                        &mut sc_inc,
                    );
                    assert_eq!(delta_trunk.stats().hits, exp_hits, "{label} {backend:?} {}", st.tag);
                    assert_eq!(
                        delta_trunk.stats().full_recomputes,
                        exp_full,
                        "{label} {backend:?} {}",
                        st.tag
                    );
                    if st.expect_hit {
                        assert_eq!(delta_trunk.dirty_indices().len(), st.expect_dirty);
                    }
                    let got_toks = sc_inc.active_tokens();
                    assert_eq!(got_toks.len(), ref_toks[si].len());
                    for (k, (&a_f, &b_f)) in got_toks.iter().zip(ref_toks[si].iter()).enumerate() {
                        assert_eq!(
                            a_f.to_bits(),
                            b_f.to_bits(),
                            "W4 trunk incremental not 0-ULP bit-exact {label} {backend:?} {} idx={k}: {a_f} vs {b_f}",
                            st.tag
                        );
                    }
                    let got_v = net.forward_value(&mut sc_inc);
                    assert_eq!(
                        got_v.value_unit.to_bits(),
                        ref_val[si].value_unit.to_bits(),
                        "W4 forward_value incremental not 0-ULP bit-exact {label} {backend:?} {}",
                        st.tag
                    );
                    let (got_p, got_q) = net.forward_policy_q(&acts, &ai, &ti, &mut sc_inc);
                    for i in 0..a {
                        assert_eq!(got_p[i].to_bits(), ref_pol[si][i].to_bits());
                        assert_eq!(got_q[i].to_bits(), ref_q[si][i].to_bits());
                    }

                    let got_vo = net.eval_value_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_val,
                        &mut sc_inc,
                    );
                    assert_eq!(
                        got_vo.value_unit.to_bits(),
                        ref_vo[si].value_unit.to_bits(),
                        "W4 eval_value_incremental not 0-ULP bit-exact {label} {backend:?} {}",
                        st.tag
                    );
                    for i in 0..cfg.aux_probs {
                        assert_eq!(
                            got_vo.aux_probs[i].to_bits(),
                            ref_vo[si].aux_probs[i].to_bits()
                        );
                    }
                    for i in 0..cfg.aux_scalars {
                        assert_eq!(
                            got_vo.aux_scalars[i].to_bits(),
                            ref_vo[si].aux_scalars[i].to_bits()
                        );
                    }

                    // Interleaved shared cache (critical for L=1!)
                    let shared_vo = net.eval_value_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_shared,
                        &mut sc_inc,
                    );
                    assert_eq!(
                        shared_vo.value_unit.to_bits(),
                        ref_vo[si].value_unit.to_bits()
                    );
                    net.forward_trunk_incremental(
                        &st.ent,
                        &st.mask,
                        &st.pairs,
                        &st.goal,
                        st.goal_hash,
                        &st.sigs,
                        &mut delta_shared,
                        &mut sc_inc,
                    );
                    let shared_v = net.forward_value(&mut sc_inc);
                    assert_eq!(
                        shared_v.value_unit.to_bits(),
                        ref_val[si].value_unit.to_bits()
                    );
                }
            }
        }
    }

    #[ignore = "Run on idle CPU: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave29a_w4_delta_bench -- --ignored --nocapture"]
    #[test]
    fn v4_wave29a_w4_delta_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. Interleaved A/B microbench: Wave 26A unfused (quant + vpsadbw in GEMM) vs
        //    Wave 29A fused (quant+gsum -> precomputed-gsum GEMM) across representative V4 shapes.
        {
            let backend = active_vnni_backend();
            let mut rng = SplitMix64::new(29_800);
            for &(label, m, k, o) in &[
                ("enc_192_N32", 32usize, 80usize, 192usize),
                ("qkv_192_N32", 32, 192, 576),
                ("down_192_N32", 32, 512, 192),
                ("qkv_96_N32", 32, 96, 288),
                ("down_96_N32", 32, 256, 96),
                ("qkv_192_M128", 128, 192, 576),
                ("down_192_M128", 128, 512, 192),
            ] {
                let w_f32: Vec<f32> = (0..k * o).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();
                let x_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
                let mat = PackedW4Group32Matrix::from_f32(&w_f32, k, o);
                let k_pad32 = mat.k_pad32();
                let n_groups = mat.n_groups();
                let mut u7 = vec![0u8; m * k_pad32];
                let mut sc = vec![0.0f32; m];
                let mut mn = vec![0.0f32; m];
                let mut ng = vec![0i32; m * n_groups];
                let mut out = vec![0.0f32; m * o];
                let iters = if m >= 128 { 600usize } else { 2000 };
                let rounds = 15usize;
                let mut best_old = f64::INFINITY;
                let mut best_new = f64::INFINITY;
                for _ in 0..rounds {
                    let t0 = Instant::now();
                    let mut s0 = 0.0f32;
                    for _ in 0..iters {
                        v4_w4_vnni::quantize_activations_u7_pad32(
                            backend,
                            m,
                            k,
                            black_box(&x_f32),
                            &mut u7,
                            &mut sc,
                            &mut mn,
                        );
                        v4_w4_vnni::gemm_w4u7(backend, m, &mat, &u7, &sc, &mn, None, &mut out);
                        s0 += out[0];
                    }
                    let u0 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    let _ = black_box(s0);

                    let t1 = Instant::now();
                    let mut s1 = 0.0f32;
                    for _ in 0..iters {
                        v4_w4_vnni::quantize_activations_u7_gsum(
                            backend,
                            m,
                            k,
                            black_box(&x_f32),
                            &mut u7,
                            &mut sc,
                            &mut mn,
                            &mut ng,
                        );
                        v4_w4_vnni::gemm_w4u7_gsum(
                            backend, m, &mat, &u7, &sc, &mn, &ng, None, &mut out,
                        );
                        s1 += out[0];
                    }
                    let u1 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    let _ = black_box(s1);

                    best_old = best_old.min(u0);
                    best_new = best_new.min(u1);
                }
                eprintln!(
                    "[wave29a GSUM {label:14}] unfused={best_old:6.2}us fused={best_new:6.2}us ({:.3}x, {:+.1}%)",
                    best_old / best_new,
                    (best_old - best_new) / best_old * 100.0
                );
            }
        }

        // 2. Interleaved A/B: W4 full vs W4 inc(k=1/2) vs W8 full vs W8 inc(k=1/2)
        #[allow(clippy::too_many_arguments)]
        fn bench_interleaved_6(
            iters: usize,
            rounds: usize,
            mut f0: impl FnMut(usize) -> f32,
            mut f1: impl FnMut(usize) -> f32,
            mut f2: impl FnMut(usize) -> f32,
            mut f3: impl FnMut(usize) -> f32,
            mut f4: impl FnMut(usize) -> f32,
            mut f5: impl FnMut(usize) -> f32,
        ) -> [f64; 6] {
            let mut warm = 0.0f32;
            for i in 0..16 {
                warm += f0(i) + f1(i) + f2(i) + f3(i) + f4(i) + f5(i);
            }
            let _ = black_box(warm);
            let mut best = [f64::INFINITY; 6];
            for _ in 0..rounds {
                macro_rules! measure {
                    ($idx:expr, $f:ident) => {{
                        let t = Instant::now();
                        let mut s = 0.0f32;
                        for i in 0..iters {
                            s += $f(i);
                        }
                        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                        let _ = black_box(s);
                        best[$idx] = best[$idx].min(us);
                    }};
                }
                measure!(0, f0);
                measure!(1, f1);
                measure!(2, f2);
                measure!(3, f3);
                measure!(4, f4);
                measure!(5, f5);
            }
            best
        }

        let models = [
            ("192x3", V4Config::tactical_192x3()),
            ("96x2", V4Config::student_96x2()),
        ];

        for &(m_name, cfg) in &models {
            let fp32 = make_v4_net_with_active_film(cfg, 202629);
            let net_w4 = CpuV4W4Net::from_v4_net(&fp32);
            let net_w8 = CpuV4VnniNet::from_cpu_v4(fp32);
            let ed = cfg.entity_dim;

            for &n_ent in &[16usize, 32, 64] {
                let (ent_a, mask, pairs, goal, _, _, _) =
                    make_v4_inputs(&cfg, n_ent, 4, 29_900 + n_ent as u64);
                let mut ent_b = ent_a.clone();
                for j in 0..ed {
                    ent_b[ed + j] = -ent_a[ed + j] * 0.75 + 0.1;
                    ent_b[2 * ed + j] = -ent_a[2 * ed + j] * 0.75 - 0.1;
                }
                let sigs_a: Vec<u64> = (0..n_ent as u64).collect();
                let mut sigs_b1 = sigs_a.clone();
                sigs_b1[1] = 1_000_001;
                let mut sigs_b2 = sigs_a.clone();
                sigs_b2[1] = 1_000_001;
                sigs_b2[2] = 1_000_002;

                let iters = match (m_name, n_ent) {
                    ("96x2", 16) => 1200usize,
                    ("96x2", 32) => 600,
                    ("96x2", _) => 300,
                    (_, 16) => 400,
                    (_, 32) => 200,
                    _ => 100,
                };
                let rounds = 15usize;

                let mut sc_w4_0 = CpuV4W4Scratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_w4_1 = CpuV4W4Scratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_w4_2 = CpuV4W4Scratch::for_config(&cfg, n_ent, 4, 2);
                let mut d_w4_1: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);
                let mut d_w4_2: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);

                let mut sc_w8_0 = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_w8_1 = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
                let mut sc_w8_2 = CpuV4VnniScratch::for_config(&cfg, n_ent, 4, 2);
                let mut d_w8_1: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);
                let mut d_w8_2: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n_ent);

                let tr = bench_interleaved_6(
                    iters,
                    rounds,
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_w4.forward_trunk(black_box(e), &mask, &pairs, &goal, &mut sc_w4_0);
                        sc_w4_0.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_w4.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut d_w4_1,
                            &mut sc_w4_1,
                        );
                        sc_w4_1.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_w4.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut d_w4_2,
                            &mut sc_w4_2,
                        );
                        sc_w4_2.active_tokens()[0]
                    },
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_w8.forward_trunk(black_box(e), &mask, &pairs, &goal, &mut sc_w8_0);
                        sc_w8_0.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_w8.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut d_w8_1,
                            &mut sc_w8_1,
                        );
                        sc_w8_1.active_tokens()[0]
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_w8.forward_trunk_incremental(
                            black_box(e),
                            &mask,
                            &pairs,
                            &goal,
                            42,
                            s,
                            &mut d_w8_2,
                            &mut sc_w8_2,
                        );
                        sc_w8_2.active_tokens()[0]
                    },
                );

                d_w4_1.invalidate();
                d_w4_2.invalidate();
                d_w8_1.invalidate();
                d_w8_2.invalidate();

                let va = bench_interleaved_6(
                    iters,
                    rounds,
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_w4
                            .eval_value_only(black_box(e), &mask, &pairs, &goal, &mut sc_w4_0)
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_w4
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut d_w4_1,
                                &mut sc_w4_1,
                            )
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_w4
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut d_w4_2,
                                &mut sc_w4_2,
                            )
                            .value_unit
                    },
                    |i| {
                        let e = if (i & 1) == 0 { &ent_a } else { &ent_b };
                        net_w8
                            .eval_value_only(black_box(e), &mask, &pairs, &goal, &mut sc_w8_0)
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b1)
                        };
                        net_w8
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut d_w8_1,
                                &mut sc_w8_1,
                            )
                            .value_unit
                    },
                    |i| {
                        let (e, s) = if (i & 1) == 0 {
                            (&ent_a, &sigs_a)
                        } else {
                            (&ent_b, &sigs_b2)
                        };
                        net_w8
                            .eval_value_incremental(
                                black_box(e),
                                &mask,
                                &pairs,
                                &goal,
                                42,
                                s,
                                &mut d_w8_2,
                                &mut sc_w8_2,
                            )
                            .value_unit
                    },
                );

                eprintln!(
                    "[wave29a TRUNK {m_name:5} N={n_ent:2}] W4 full={:6.2}us k1={:6.2}us ({:.2}x) k2={:6.2}us ({:.2}x) | W8 full={:6.2}us k1={:6.2}us k2={:6.2}us | W4k1/W8k1={:.2}x",
                    tr[0],
                    tr[1],
                    tr[0] / tr[1],
                    tr[2],
                    tr[0] / tr[2],
                    tr[3],
                    tr[4],
                    tr[5],
                    tr[4] / tr[1],
                );
                eprintln!(
                    "[wave29a VAL   {m_name:5} N={n_ent:2}] W4 full={:6.2}us k1={:6.2}us ({:.2}x) k2={:6.2}us ({:.2}x) | W8 full={:6.2}us k1={:6.2}us k2={:6.2}us | W4k1/W8k1={:.2}x",
                    va[0],
                    va[1],
                    va[0] / va[1],
                    va[2],
                    va[0] / va[2],
                    va[3],
                    va[4],
                    va[5],
                    va[4] / va[1],
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave 23B: Dynamic-DType BF16 AMP on Autodiff<Cuda<f32>> + Pure Cuda<bf16> Inference
    // -----------------------------------------------------------------------

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_burn_amp_bf16_ndarray_fallback_and_qat_override() {
        use burn_autodiff::Autodiff;
        use burn_core::tensor::{Int, Tensor, TensorData};
        use burn_ndarray::NdArray;

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        for &has_smolgen in &[false, true] {
            let cfg = V4Config {
                entity_dim: 24,
                action_dim: 16,
                goal_dim: 8,
                d_model: 32,
                n_heads: 4,
                n_layers: 2,
                d_ff: 64,
                d_pol: 32,
                n_pol_heads: 4,
                pair_buckets: PAIR_BUCKETS_TACTICAL,
                hl_bins: 21,
                aux_probs: 2,
                aux_scalars: 2,
                has_smolgen,
                schema_hash: 0x23B0,
            };
            let cpu = make_v4_net_with_active_film(cfg, 23_100 + u64::from(has_smolgen));
            let base = V4Model::<B>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load weights");
            assert!(!base.is_amp_bf16());
            assert!(!base.amp_bf16_active());

            let amp = base.clone().with_amp_bf16(true);
            assert!(amp.is_amp_bf16());
            assert!(amp.layers.iter().all(|l| l.is_amp_bf16()));
            assert!(
                !amp.amp_bf16_active(),
                "NdArray lacks accelerated BF16 MMA and must stay FP32"
            );

            let mut amp_qat = amp.clone();
            amp_qat.set_qat(true);
            assert!(!amp_qat.amp_bf16_active(), "QAT must force FP32");

            let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_v4_inputs(&cfg, 8, 6, 23_105);
            let pairs_i32: Vec<i32> = pairs.iter().map(|&c| c as i32).collect();
            let ai_i32: Vec<i32> = a_idx.iter().map(|&x| x as i32).collect();
            let ti_i32: Vec<i32> = t_idx.iter().map(|&x| x as i32).collect();

            let ent_t = Tensor::<B, 3>::from_data(TensorData::new(ent, [1, 8, cfg.entity_dim]), &device);
            let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask, [1, 8]), &device);
            let pair_t = Tensor::<B, 3, Int>::from_data(TensorData::new(pairs_i32, [1, 8, 8]), &device);
            let goal_t = Tensor::<B, 2>::from_data(TensorData::new(goal, [1, cfg.goal_dim]), &device);
            let act_t = Tensor::<B, 3>::from_data(TensorData::new(acts, [1, 6, cfg.action_dim]), &device);
            let ai_t = Tensor::<B, 2, Int>::from_data(TensorData::new(ai_i32, [1, 6]), &device);
            let ti_t = Tensor::<B, 2, Int>::from_data(TensorData::new(ti_i32, [1, 6]), &device);

            let o_fp = base.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let o_amp = amp.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );

            assert_eq!(
                o_fp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap(),
                o_amp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap(),
                "NdArray amp_bf16=true must match FP32 bit-for-bit (smolgen={has_smolgen})"
            );
            assert_eq!(
                o_fp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap(),
                o_amp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap(),
            );
            assert_eq!(
                o_fp.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap(),
                o_amp.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap(),
            );

            let g_fp = (o_fp.value.hl_logits.sum() + o_fp.policy_q.policy_logits.sum()).backward();
            let g_amp = (o_amp.value.hl_logits.sum() + o_amp.policy_q.policy_logits.sum()).backward();
            assert_eq!(
                base.enc_linear.weight.grad(&g_fp).unwrap().into_data().to_vec::<f32>().unwrap(),
                amp.enc_linear.weight.grad(&g_amp).unwrap().into_data().to_vec::<f32>().unwrap(),
            );

            // QAT + amp_bf16(true) matches QAT + amp_bf16(false) bit-for-bit.
            let qat_only = base.clone().with_qat(true);
            let o_q0 = qat_only.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let o_q1 = amp_qat.forward(ent_t, mask_t, pair_t, Some(goal_t), act_t, ai_t, ti_t);
            assert_eq!(
                o_q0.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                o_q1.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
            );
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn v4_burn_cuda_amp_bf16_parity_grads_and_adamw() {
        use std::collections::HashMap;

        use burn_autodiff::Autodiff;
        use burn_core::module::{Module, ModuleMapper, Param, ParamId};
        use burn_core::tensor::{DType, Int, Tensor, TensorData};
        use burn_cuda::{Cuda, CudaDevice};

        type InnerB = Cuda<f32, i32>;
        type B = Autodiff<InnerB>;
        let device = CudaDevice::default();

        for &has_smolgen in &[false, true] {
            let cfg = V4Config {
                entity_dim: 32,
                action_dim: 24,
                goal_dim: 8,
                d_model: 64,
                n_heads: 4,
                n_layers: 2,
                d_ff: 128,
                d_pol: 64,
                n_pol_heads: 4,
                pair_buckets: PAIR_BUCKETS_TACTICAL,
                hl_bins: 21,
                aux_probs: 2,
                aux_scalars: 2,
                has_smolgen,
                schema_hash: 0x23B1,
            };
            let cpu = make_v4_net_with_active_film(cfg, 23_200 + u64::from(has_smolgen));
            let m_fp = V4Model::<B>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load fp32");
            let m_amp = m_fp.clone().with_amp_bf16(true);
            assert!(m_amp.amp_bf16_active(), "RTX 5070 Ti must activate BF16 AMP");
            assert!(m_amp.layers.iter().all(|l| l.amp_bf16_active()));

            let m_qat_amp = m_amp.clone().with_qat(true);
            assert!(!m_qat_amp.amp_bf16_active(), "QAT must force FP32 even when amp_bf16=true");

            let bs = 8usize;
            let n_ent = 12usize;
            let n_act = 10usize;
            let mut ent_all = Vec::with_capacity(bs * n_ent * cfg.entity_dim);
            let mut mask_all = Vec::with_capacity(bs * n_ent);
            let mut pair_all = Vec::with_capacity(bs * n_ent * n_ent);
            let mut goal_all = Vec::with_capacity(bs * cfg.goal_dim);
            let mut act_all = Vec::with_capacity(bs * n_act * cfg.action_dim);
            let mut ai_all = Vec::with_capacity(bs * n_act);
            let mut ti_all = Vec::with_capacity(bs * n_act);
            for bi in 0..bs {
                let (e, m, p, g, a, ai, ti) =
                    make_v4_inputs(&cfg, n_ent, n_act, 23_300 + bi as u64);
                ent_all.extend_from_slice(&e);
                mask_all.extend_from_slice(&m);
                pair_all.extend(p.iter().map(|&c| c as i32));
                goal_all.extend_from_slice(&g);
                act_all.extend_from_slice(&a);
                ai_all.extend(ai.iter().map(|&x| x as i32));
                ti_all.extend(ti.iter().map(|&x| x as i32));
            }

            let ent_t = Tensor::<B, 3>::from_data(TensorData::new(ent_all, [bs, n_ent, cfg.entity_dim]), &device);
            let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask_all, [bs, n_ent]), &device);
            let pair_t = Tensor::<B, 3, Int>::from_data(TensorData::new(pair_all, [bs, n_ent, n_ent]), &device);
            let goal_t = Tensor::<B, 2>::from_data(TensorData::new(goal_all, [bs, cfg.goal_dim]), &device);
            let act_t = Tensor::<B, 3>::from_data(TensorData::new(act_all, [bs, n_act, cfg.action_dim]), &device);
            let ai_t = Tensor::<B, 2, Int>::from_data(TensorData::new(ai_all, [bs, n_act]), &device);
            let ti_t = Tensor::<B, 2, Int>::from_data(TensorData::new(ti_all, [bs, n_act]), &device);

            // 1. Forward parity (AMP-BF16 vs FP32).
            let o_fp = m_fp.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let o_amp = m_amp.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let surv_fp = m_fp.forward_survival(o_fp.tokens.clone());
            let surv_amp = m_amp.forward_survival(o_amp.tokens.clone());

            // Output tensors must remain FP32.
            assert_eq!(o_amp.value.hl_logits.dtype(), DType::F32);
            assert_eq!(o_amp.policy_q.policy_logits.dtype(), DType::F32);
            assert_eq!(o_amp.policy_q.sibling_q.dtype(), DType::F32);
            assert_eq!(surv_amp.dtype(), DType::F32);

            let max_abs = |a: &[f32], b: &[f32]| -> f32 {
                assert_eq!(a.len(), b.len());
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| {
                        assert!(x.is_finite() && y.is_finite());
                        (x - y).abs()
                    })
                    .fold(0.0f32, f32::max)
            };

            let hl_fp = o_fp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let hl_amp = o_amp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let hl_err = max_abs(&hl_fp, &hl_amp);
            let mut val_err = 0.0f32;
            for bi in 0..bs {
                let vf = hl_gauss_expectation(&hl_fp[bi * cfg.hl_bins..(bi + 1) * cfg.hl_bins]);
                let va = hl_gauss_expectation(&hl_amp[bi * cfg.hl_bins..(bi + 1) * cfg.hl_bins]);
                val_err = val_err.max((vf - va).abs());
            }
            let pol_err = max_abs(
                &o_fp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap(),
                &o_amp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap(),
            );
            let q_err = max_abs(
                &o_fp.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap(),
                &o_amp.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap(),
            );
            let aux_p_err = max_abs(
                &o_fp.value.aux_prob_logits.as_ref().unwrap().clone().into_data().to_vec::<f32>().unwrap(),
                &o_amp.value.aux_prob_logits.as_ref().unwrap().clone().into_data().to_vec::<f32>().unwrap(),
            );
            let aux_s_err = max_abs(
                &o_fp.value.aux_scalars.as_ref().unwrap().clone().into_data().to_vec::<f32>().unwrap(),
                &o_amp.value.aux_scalars.as_ref().unwrap().clone().into_data().to_vec::<f32>().unwrap(),
            );
            let surv_err = max_abs(
                &surv_fp.into_data().to_vec::<f32>().unwrap(),
                &surv_amp.clone().into_data().to_vec::<f32>().unwrap(),
            );
            eprintln!(
                "[Wave23B AMP-BF16 smolgen={has_smolgen}] hl_err={hl_err:.2e} val_err={val_err:.2e} pol_err={pol_err:.2e} q_err={q_err:.2e} aux_p={aux_p_err:.2e} aux_s={aux_s_err:.2e} surv={surv_err:.2e}"
            );
            assert!(hl_err < 5e-2, "hl_err={hl_err}");
            assert!(val_err < 2e-2, "val_err={val_err}");
            assert!(pol_err < 5e-2, "pol_err={pol_err}");
            assert!(q_err < 5e-2, "q_err={q_err}");
            assert!(aux_p_err < 5e-2, "aux_p_err={aux_p_err}");
            assert!(aux_s_err < 5e-2, "aux_s_err={aux_s_err}");
            assert!(surv_err < 5e-2, "surv_err={surv_err}");

            // 2. Backward finite non-zero FP32 grads on all layers.
            let loss = (o_amp.value.hl_logits.clone() * o_amp.value.hl_logits).mean()
                + (o_amp.value.aux_prob_logits.unwrap().powf_scalar(2.0)).mean()
                + (o_amp.value.aux_scalars.unwrap().powf_scalar(2.0)).mean()
                + (o_amp.policy_q.policy_logits.clone() * o_amp.policy_q.policy_logits).mean()
                + (o_amp.policy_q.sibling_q.clone() * o_amp.policy_q.sibling_q).mean()
                + (surv_amp.clone() * surv_amp).mean();
            let grads = loss.backward();

            let check_grad = |name: &str, g: Option<Vec<f32>>, dt: DType| {
                assert_eq!(dt, DType::F32, "{name} grad must stay FP32");
                let v = g.unwrap_or_else(|| panic!("missing grad for {name}"));
                assert!(v.iter().all(|x| x.is_finite()), "non-finite grad in {name}");
                let max_g = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                assert!(max_g > 0.0, "zero grad in {name}");
            };
            let grab = |p: &Param<Tensor<B, 2>>| {
                let g = p.grad(&grads).unwrap();
                let dt = g.dtype();
                (Some(g.into_data().to_vec::<f32>().unwrap()), dt)
            };
            let grab1 = |p: &Param<Tensor<B, 1>>| {
                let g = p.grad(&grads).unwrap();
                let dt = g.dtype();
                (Some(g.into_data().to_vec::<f32>().unwrap()), dt)
            };
            let grab3 = |p: &Param<Tensor<B, 3>>| {
                let g = p.grad(&grads).unwrap();
                let dt = g.dtype();
                (Some(g.into_data().to_vec::<f32>().unwrap()), dt)
            };

            let (g, dt) = grab(&m_amp.enc_linear.weight);
            check_grad("enc_linear", g, dt);
            let (g, dt) = grab(&m_amp.film_proj.as_ref().unwrap().weight);
            check_grad("film_proj", g, dt);
            let (g, dt) = grab3(&m_amp.pair_table);
            check_grad("pair_table", g, dt);
            if let Some(ref ptd) = m_amp.pair_table_dyn {
                // Note: pair_table_dyn is gated by tanh(smolgen_proj(h0)) which starts at 0.0
                // when smolgen_proj is zero-init; verify finite FP32 grad exists.
                let gd = ptd.grad(&grads).expect("pair_table_dyn grad");
                assert_eq!(gd.dtype(), DType::F32);
                assert!(gd.into_data().to_vec::<f32>().unwrap().iter().all(|x| x.is_finite()));
            }
            for (li, l) in m_amp.layers.iter().enumerate() {
                let (g, dt) = grab1(&l.norm1.gamma);
                check_grad(&format!("L{li}.norm1"), g, dt);
                let (g, dt) = grab(&l.qkv.weight);
                check_grad(&format!("L{li}.qkv"), g, dt);
                let (g, dt) = grab(&l.o_proj.weight);
                check_grad(&format!("L{li}.o_proj"), g, dt);
                let (g, dt) = grab1(&l.norm2.gamma);
                check_grad(&format!("L{li}.norm2"), g, dt);
                let (g, dt) = grab(&l.gate_up.weight);
                check_grad(&format!("L{li}.gate_up"), g, dt);
                let (g, dt) = grab(&l.down.weight);
                check_grad(&format!("L{li}.down"), g, dt);
                if let Some(ref sg) = l.smolgen_proj {
                    let (g, dt) = grab(&sg.weight);
                    check_grad(&format!("L{li}.smolgen_proj"), g, dt);
                }
            }
            let (g, dt) = grab1(&m_amp.final_norm.gamma);
            check_grad("final_norm", g, dt);
            for (name, lin) in [
                ("val_fc1", &m_amp.val_fc1),
                ("val_fc2", &m_amp.val_fc2),
                ("act_proj", &m_amp.act_proj),
                ("actor_proj", &m_amp.actor_proj),
                ("target_proj", &m_amp.target_proj),
                ("pol_k", &m_amp.pol_k),
                ("pol_v", &m_amp.pol_v),
                ("pol_o", &m_amp.pol_o),
                ("pol_fc1", &m_amp.pol_fc1),
                ("pol_fc2", &m_amp.pol_fc2),
                ("survival_head", &m_amp.survival_head),
            ] {
                let (g, dt) = grab(&lin.weight);
                check_grad(name, g, dt);
            }

            // 3. 10-step FP32-master AdamW convergence check under AMP-BF16 (proves no BF16 ULP stall).
            struct AdamWStep<'a> {
                grads: &'a <B as burn_core::tensor::backend::AutodiffBackend>::Gradients,
                m: &'a mut HashMap<ParamId, Vec<f32>>,
                v: &'a mut HashMap<ParamId, Vec<f32>>,
                step: usize,
                lr: f32,
                wd: f32,
                updated_params: usize,
            }
            impl<'a> ModuleMapper<B> for AdamWStep<'a> {
                fn map_float<const D: usize>(
                    &mut self,
                    param: Param<Tensor<B, D>>,
                ) -> Param<Tensor<B, D>> {
                    let (id, tensor, mapper) = param.consume();
                    assert_eq!(tensor.dtype(), DType::F32, "master param must stay FP32");
                    let Some(grad) = tensor.grad(self.grads) else {
                        return Param::from_mapped_value(id, tensor, mapper);
                    };
                    let dims = tensor.dims();
                    let dev = tensor.device();
                    let mut w = tensor.clone().into_data().to_vec::<f32>().unwrap();
                    let g = grad.into_data().to_vec::<f32>().unwrap();
                    let m = self.m.entry(id).or_insert_with(|| vec![0.0f32; w.len()]);
                    let v = self.v.entry(id).or_insert_with(|| vec![0.0f32; w.len()]);
                    let b1 = 0.9f32;
                    let b2 = 0.999f32;
                    let eps = 1e-8f32;
                    let bc1 = 1.0 - b1.powi(self.step as i32);
                    let bc2 = 1.0 - b2.powi(self.step as i32);
                    let mut moved = false;
                    for i in 0..w.len() {
                        let gi = g[i];
                        assert!(gi.is_finite());
                        m[i] = b1 * m[i] + (1.0 - b1) * gi;
                        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                        let mh = m[i] / bc1;
                        let vh = v[i] / bc2;
                        let next = w[i] * (1.0 - self.lr * self.wd) - self.lr * mh / (vh.sqrt() + eps);
                        if (next - w[i]).abs() > 0.0 {
                            moved = true;
                        }
                        w[i] = next;
                    }
                    if moved {
                        self.updated_params += 1;
                    }
                    let next_t = Tensor::<B, D>::from_data(TensorData::new(w, dims), &dev)
                        .set_require_grad(true);
                    Param::from_mapped_value(id, next_t, mapper)
                }
            }

            let target_hl = Tensor::<B, 2>::from_data(
                TensorData::new(vec![0.5f32; bs * cfg.hl_bins], [bs, cfg.hl_bins]),
                &device,
            );
            let target_pol = Tensor::<B, 2>::from_data(
                TensorData::new(vec![-0.25f32; bs * n_act], [bs, n_act]),
                &device,
            );

            let mut model = m_amp;
            let mut ema = V4GpuEma::new(model.clone());
            let mut adam_m = HashMap::new();
            let mut adam_v = HashMap::new();
            let mut losses = Vec::with_capacity(10);
            let w_before = model.flatten_weights();

            for step in 1..=10 {
                let o = model.forward(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    ai_t.clone(),
                    ti_t.clone(),
                );
                let l_hl = (o.value.hl_logits - target_hl.clone()).powf_scalar(2.0).mean();
                let l_pol = (o.policy_q.policy_logits - target_pol.clone())
                    .powf_scalar(2.0)
                    .mean();
                let l_q = o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let loss = l_hl + l_pol + l_q;
                let lv = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite(), "step {step} non-finite loss");
                losses.push(lv);

                let grads = loss.backward();
                let mut stepper = AdamWStep {
                    grads: &grads,
                    m: &mut adam_m,
                    v: &mut adam_v,
                    step,
                    lr: 3e-3,
                    wd: 1e-2,
                    updated_params: 0,
                };
                model = model.map(&mut stepper);
                assert!(stepper.updated_params >= 20, "step {step} updated_params={}", stepper.updated_params);
                ema.update(&model, 0.99);
            }

            let w_after = model.flatten_weights();
            let max_dw = max_abs(&w_before, &w_after);
            eprintln!(
                "[Wave23B AdamW smolgen={has_smolgen}] loss: {:.4} -> {:.4} | max_dw={:.4e} | ema_steps={}",
                losses[0],
                losses[9],
                max_dw,
                ema.steps()
            );
            assert!(
                losses[9] < losses[0] * 0.6,
                "AdamW under AMP-BF16 did not converge cleanly: {losses:?}"
            );
            assert!(max_dw > 1e-3, "weights stalled: max_dw={max_dw}");
            let mut ema_flat = Vec::new();
            ema.inner().flatten_weights_into(&mut ema_flat);
            assert_eq!(ema_flat.len(), cfg.param_count());
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn v4_burn_cuda_pure_bf16_inference_parity_and_roundtrip() {
        use burn_core::tensor::{DType, Int, Tensor, TensorData, bf16};
        use burn_cuda::{Cuda, CudaDevice};

        type B32 = Cuda<f32, i32>;
        type B16 = Cuda<bf16, i32>;
        let device = CudaDevice::default();

        for &has_smolgen in &[false, true] {
            let cfg = V4Config {
                entity_dim: 32,
                action_dim: 24,
                goal_dim: 8,
                d_model: 64,
                n_heads: 4,
                n_layers: 2,
                d_ff: 128,
                d_pol: 64,
                n_pol_heads: 4,
                pair_buckets: PAIR_BUCKETS_TACTICAL,
                hl_bins: 21,
                aux_probs: 2,
                aux_scalars: 2,
                has_smolgen,
                schema_hash: 0x23B2,
            };
            let cpu = make_v4_net_with_active_film(cfg, 23_400 + u64::from(has_smolgen));
            let m32 = V4Model::<B32>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load f32");

            // Load into pure Cuda<bf16, i32> via both cast_to_bf16_inference AND flatten_weights_into.
            let m16_via_helper = m32.cast_to_bf16_inference(&device);
            let mut flat_buf = Vec::new();
            m32.flatten_weights_into(&mut flat_buf);
            let m16 = V4Model::<B16>::new(cfg, &device)
                .load_weights_from_flat(&flat_buf, &device)
                .expect("load bf16")
                .with_amp_bf16(true);
            assert!(
                !m16.amp_bf16_active(),
                "pure Cuda<bf16> must never activate FP32-AMP casting"
            );
            assert_eq!(m16.enc_linear.weight.val().dtype(), DType::BF16);
            assert_eq!(m16_via_helper.enc_linear.weight.val().dtype(), DType::BF16);

            let bs = 4usize;
            let n_ent = 12usize;
            let n_act = 10usize;
            let mut ent_all = Vec::with_capacity(bs * n_ent * cfg.entity_dim);
            let mut mask_all = Vec::with_capacity(bs * n_ent);
            let mut pair_all = Vec::with_capacity(bs * n_ent * n_ent);
            let mut goal_all = Vec::with_capacity(bs * cfg.goal_dim);
            let mut act_all = Vec::with_capacity(bs * n_act * cfg.action_dim);
            let mut ai_all = Vec::with_capacity(bs * n_act);
            let mut ti_all = Vec::with_capacity(bs * n_act);
            for bi in 0..bs {
                let (e, m, p, g, a, ai, ti) =
                    make_v4_inputs(&cfg, n_ent, n_act, 23_500 + bi as u64);
                ent_all.extend_from_slice(&e);
                mask_all.extend_from_slice(&m);
                pair_all.extend(p.iter().map(|&c| c as i32));
                goal_all.extend_from_slice(&g);
                act_all.extend_from_slice(&a);
                ai_all.extend(ai.iter().map(|&x| x as i32));
                ti_all.extend(ti.iter().map(|&x| x as i32));
            }

            let o32 = m32.forward(
                Tensor::<B32, 3>::from_data(TensorData::new(ent_all.clone(), [bs, n_ent, cfg.entity_dim]), &device),
                Tensor::<B32, 2>::from_data(TensorData::new(mask_all.clone(), [bs, n_ent]), &device),
                Tensor::<B32, 3, Int>::from_data(TensorData::new(pair_all.clone(), [bs, n_ent, n_ent]), &device),
                Some(Tensor::<B32, 2>::from_data(TensorData::new(goal_all.clone(), [bs, cfg.goal_dim]), &device)),
                Tensor::<B32, 3>::from_data(TensorData::new(act_all.clone(), [bs, n_act, cfg.action_dim]), &device),
                Tensor::<B32, 2, Int>::from_data(TensorData::new(ai_all.clone(), [bs, n_act]), &device),
                Tensor::<B32, 2, Int>::from_data(TensorData::new(ti_all.clone(), [bs, n_act]), &device),
            );
            let o16 = m16.forward(
                Tensor::<B16, 3>::from_data(TensorData::new(ent_all.clone(), [bs, n_ent, cfg.entity_dim]), &device),
                Tensor::<B16, 2>::from_data(TensorData::new(mask_all.clone(), [bs, n_ent]), &device),
                Tensor::<B16, 3, Int>::from_data(TensorData::new(pair_all.clone(), [bs, n_ent, n_ent]), &device),
                Some(Tensor::<B16, 2>::from_data(TensorData::new(goal_all.clone(), [bs, cfg.goal_dim]), &device)),
                Tensor::<B16, 3>::from_data(TensorData::new(act_all.clone(), [bs, n_act, cfg.action_dim]), &device),
                Tensor::<B16, 2, Int>::from_data(TensorData::new(ai_all.clone(), [bs, n_act]), &device),
                Tensor::<B16, 2, Int>::from_data(TensorData::new(ti_all.clone(), [bs, n_act]), &device),
            );
            let o16h = m16_via_helper.forward(
                Tensor::<B16, 3>::from_data(TensorData::new(ent_all, [bs, n_ent, cfg.entity_dim]), &device),
                Tensor::<B16, 2>::from_data(TensorData::new(mask_all, [bs, n_ent]), &device),
                Tensor::<B16, 3, Int>::from_data(TensorData::new(pair_all, [bs, n_ent, n_ent]), &device),
                Some(Tensor::<B16, 2>::from_data(TensorData::new(goal_all, [bs, cfg.goal_dim]), &device)),
                Tensor::<B16, 3>::from_data(TensorData::new(act_all, [bs, n_act, cfg.action_dim]), &device),
                Tensor::<B16, 2, Int>::from_data(TensorData::new(ai_all, [bs, n_act]), &device),
                Tensor::<B16, 2, Int>::from_data(TensorData::new(ti_all, [bs, n_act]), &device),
            );

            assert_eq!(o16.value.hl_logits.dtype(), DType::BF16);
            assert_eq!(o16.policy_q.policy_logits.dtype(), DType::BF16);

            let to_f32 = |d: TensorData| d.convert::<f32>().to_vec::<f32>().unwrap();
            let max_abs = |a: &[f32], b: &[f32]| -> f32 {
                assert_eq!(a.len(), b.len());
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| {
                        assert!(x.is_finite() && y.is_finite());
                        (x - y).abs()
                    })
                    .fold(0.0f32, f32::max)
            };

            let hl32 = to_f32(o32.value.hl_logits.into_data());
            let hl16 = to_f32(o16.value.hl_logits.into_data());
            let hl16h = to_f32(o16h.value.hl_logits.into_data());
            assert_eq!(hl16, hl16h, "cast_to_bf16_inference must match load_weights_from_flat");

            let hl_err = max_abs(&hl32, &hl16);
            let mut val_err = 0.0f32;
            for bi in 0..bs {
                let v32 = hl_gauss_expectation(&hl32[bi * cfg.hl_bins..(bi + 1) * cfg.hl_bins]);
                let v16 = hl_gauss_expectation(&hl16[bi * cfg.hl_bins..(bi + 1) * cfg.hl_bins]);
                val_err = val_err.max((v32 - v16).abs());
            }
            let pol_err = max_abs(
                &to_f32(o32.policy_q.policy_logits.into_data()),
                &to_f32(o16.policy_q.policy_logits.into_data()),
            );
            let q_err = max_abs(
                &to_f32(o32.policy_q.sibling_q.into_data()),
                &to_f32(o16.policy_q.sibling_q.into_data()),
            );

            // Roundtrip weights back via flatten_weights_into.
            let mut roundtrip = Vec::new();
            m16.flatten_weights_into(&mut roundtrip);
            assert_eq!(roundtrip.len(), flat_buf.len());
            let w_err = max_abs(&flat_buf, &roundtrip);

            eprintln!(
                "[Wave23B Pure-BF16 smolgen={has_smolgen}] hl_err={hl_err:.2e} val_err={val_err:.2e} pol_err={pol_err:.2e} q_err={q_err:.2e} w_rt_err={w_err:.2e}"
            );
            assert!(hl_err < 5e-2, "hl_err={hl_err}");
            assert!(val_err < 2e-2, "val_err={val_err}");
            assert!(pol_err < 5e-2, "pol_err={pol_err}");
            assert!(q_err < 5e-2, "q_err={q_err}");
            assert!(w_err < 2e-2, "w_rt_err={w_err}");
        }
    }
}
