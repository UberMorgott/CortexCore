//! Overlapped Rayon CPU self-play + async trainer pipeline, stratified catastrophe replay,
//! ReST outcome filtering, clamped `DynamicTaskWeights`, Champion Gating, and JSONL telemetry.

pub mod distill;
pub mod gating;
pub mod infer_server;
pub mod pipeline;
pub mod replay;
pub mod weights;

pub use distill::{
    CalibrationMetrics, CheckpointFormat, DEFAULT_MIN_TEACHER_RATIO, DistillConfig,
    DistillLadderSpec, DistillTeacherTargets, ParetoFrontier, ParetoPoint,
    compute_calibration_metrics, distill_q_mse_f32, distill_value_kl_f32, format_pareto_table,
    masked_softmax_temp, masked_t2_kl_loss_f32, pareto_frontier, select_smallest_within_gate,
};
#[cfg(feature = "burn-backend")]
pub use distill::masked_t2_kl_loss;

pub use gating::{
    ChampionGate, ExperimentLedger, ExperimentRecord, IterTelemetry, TelemetryWriter,
};
pub use infer_server::{
    BatchedInferServer, InferClient, InferServerConfig, InferServerStats, StartupWarmup,
};
pub use pipeline::{
    BatchPrefetcher, BucketStats, CpuNetBench, DEFAULT_PREFETCH_DEPTH, DeviceTarget, DispatchKey,
    DispatchPolicyConfig, GpuTiming, LoadBalancer, OpKind, ReplayRatioConfig, RolloutBatch,
    SelfPlayConfig, bench_cpu_net, can_overlap_next_iter, collect_rollouts_parallel,
    deterministic_iter_seed, effective_lr_cosine_with_rewarm, keep_fast_step_hash,
    run_overlapped_iteration,
};
pub use replay::{
    ReplayBatch, ReplayRing, SiblingPair, SiblingPairBatch, SiblingPairReplay, Transition,
    compute_td_lambda_targets, rest_filter_prior_weight,
};
pub use weights::{DynamicTaskWeights, PRIOR_WEIGHT_MIN, WEIGHT_MAX, WEIGHT_MIN};

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::SplitMix64;

    #[test]
    fn td_lambda_and_rest_filtering_math() {
        let v_ema = [0.1f32, 0.4, -0.2];
        let lam = 0.85f32;
        let td = compute_td_lambda_targets(&v_ema, 0.8, lam, 1.0);
        assert!((td[2] - 0.8).abs() < 1e-6);
        assert!((td[1] - ((1.0 - lam) * (-0.2) + lam * 0.8)).abs() < 1e-6);

        // Truncated constant bootstrap preserves constant value (no fake defeat).
        let trunc = compute_td_lambda_targets(&[0.35; 4], 0.35, 0.85, 1.0);
        assert!(trunc.iter().all(|&x| (x - 0.35).abs() < 1e-6));

        // ReST keeps teacher, winning, or high-scoring episodes; zeroes poor self-play losses.
        assert_eq!(rest_filter_prior_weight(1.0, true, false, 10.0, 38.0), 1.0);
        assert_eq!(rest_filter_prior_weight(1.0, false, true, 20.0, 38.0), 1.0);
        assert_eq!(rest_filter_prior_weight(1.0, false, false, 40.0, 38.0), 1.0);
        assert_eq!(rest_filter_prior_weight(1.0, false, false, 20.0, 38.0), 0.0);
    }

    #[test]
    fn replay_ring_stratifies_prior_and_caps_catastrophe() {
        let mut ring = ReplayRing::new(4, 32, 8, 4, 2, 21, 2, 8);
        for i in 0..80 {
            let has_prior = i % 8 == 0;
            let is_cat = i % 5 == 0;
            ring.push(Transition::new(
                i % 4,
                is_cat,
                vec![0.1; 3 * 8],
                3,
                vec![0.5, 0.5],
                if has_prior { vec![0.2; 2 * 4] } else { Vec::new() },
                if has_prior { 2 } else { 0 },
                if has_prior { vec![0.6, 0.4] } else { Vec::new() },
                if has_prior { 1.0 } else { 0.0 },
                false,
                0.2,
                21,
                vec![0.8, 0.2],
                vec![1.0, 1.0],
            ));
        }
        assert_eq!(ring.len(), 80);
        assert!(ring.catastrophe_len() > 0);

        let mut rng = SplitMix64::new(42);
        let batch = ring.sample_batch(64, &mut rng);
        assert_eq!(batch.batch_size, 64);
        assert_eq!(batch.max_n % 16, 0);
        assert_eq!(batch.max_a, 8);
        assert!(batch.active_counts[0] >= 32.0, "expected >=50% prior-labeled");
    }

    #[test]
    fn dynamic_task_weights_clamps_and_preserves_zero_mask() {
        let mut dw = DynamicTaskWeights::new(4);
        dw.update(&[2.0, 3.0, 0.5, 0.0], &[10.0, 10.0, 10.0, 0.0]);
        assert_eq!(dw.ema()[3], 0.0);

        dw.update(&[1.0, 2.0, 0.4, 0.5], &[10.0, 10.0, 10.0, 5.0]);
        let ema3 = dw.ema()[3];
        for _ in 0..25 {
            dw.update(&[0.02, 2.8, 0.1, 99.0], &[10.0, 10.0, 10.0, 0.0]);
            assert_eq!(dw.ema()[3], ema3);
            assert!(dw.weights()[0] >= PRIOR_WEIGHT_MIN - 1e-5);
            for (i, &w) in dw.weights().iter().enumerate() {
                let lo = if i == 0 { PRIOR_WEIGHT_MIN } else { WEIGHT_MIN };
                assert!((lo - 1e-5..=WEIGHT_MAX + 1e-5).contains(&w));
            }
        }
    }

    #[test]
    fn champion_gate_load_balancer_and_jsonl_telemetry() {
        let mut gate = ChampionGate::new(50.0, 0.5);
        assert!(!gate.check_and_promote(1, 50.4));
        assert!(gate.check_and_promote(2, 51.0));
        assert_eq!(gate.best_iter, 2);
        assert_eq!(gate.promotions, 1);

        let mut lb = LoadBalancer::new(32, 64, 8, 128, 16, 256);
        let r1 = lb.observe_and_rebalance(10.0, 40.0);
        assert!(r1 < 0.8);
        assert!(lb.episodes_per_iter > 32);

        let path = std::env::temp_dir().join("cortex_core_test_metrics.jsonl");
        let _ = std::fs::remove_file(&path);
        let writer = TelemetryWriter::new(&path);
        writer
            .append(&IterTelemetry {
                iter: 1,
                eps_per_s: 300.0,
                eval_score: 65.5,
                best_score: 65.5,
                promoted: true,
                ..Default::default()
            })
            .expect("write jsonl");
        let content = std::fs::read_to_string(&path).expect("read jsonl");
        assert!(content.contains("\"eps_per_s\":300.0"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ewma_load_balancer_guards_tiny_priors_hysteresis_wait_and_fallback() {
        let mut lb = LoadBalancer::new(32, 64, 8, 128, 16, 256);

        // 1. Tiny single-sample prior MUST stay on CpuSimd (never blindly dispatched to GPU).
        let tiny_prior = DispatchKey::new(OpKind::EvalPrior, 1, 16, 16);
        assert_eq!(lb.decide_device(tiny_prior, 0.0, false), DeviceTarget::CpuSimd);
        lb.record_cpu_us(tiny_prior, 12.0);
        lb.record_gpu_timing(
            tiny_prior,
            GpuTiming {
                queue_us: 20.0,
                transfer_us: 35.0,
                exec_us: 40.0,
                return_us: 25.0,
            },
        );
        assert_eq!(lb.decide_device(tiny_prior, 20.0, false), DeviceTarget::CpuSimd);

        // 2. Large batch where GPU total time clearly beats CPU switches to Gpu.
        let big_eval = DispatchKey::new(OpKind::EvalValueAndPrior, 256, 16, 32);
        lb.record_cpu_us(big_eval, 5000.0);
        lb.record_gpu_timing(
            big_eval,
            GpuTiming {
                queue_us: 100.0,
                transfer_us: 150.0,
                exec_us: 800.0,
                return_us: 100.0,
            },
        );
        assert_eq!(lb.decide_device(big_eval, 100.0, false), DeviceTarget::Gpu);

        // 3. Hysteresis deadband prevents flapping when GPU drifts slightly above CPU (< +15%).
        for _ in 0..20 {
            lb.record_gpu_timing(
                big_eval,
                GpuTiming {
                    queue_us: 100.0,
                    transfer_us: 100.0,
                    exec_us: 5000.0,
                    return_us: 100.0,
                },
            );
        }
        assert_eq!(lb.decide_device(big_eval, 100.0, false), DeviceTarget::Gpu);

        // 4. Bounded wait & GPU training reservation force CpuSimd fallback.
        assert_eq!(lb.decide_device(big_eval, 2500.0, false), DeviceTarget::CpuSimd);
        // While GPU training is active (70% reserved -> 600us allowed wait), 800us wait -> CpuSimd.
        assert_eq!(lb.decide_device(big_eval, 800.0, true), DeviceTarget::CpuSimd);

        // 5. Explicit GPU failure/timeout triggers cooldown back to CpuSimd.
        lb.record_gpu_fallback(big_eval);
        assert_eq!(lb.decide_device(big_eval, 50.0, false), DeviceTarget::CpuSimd);
        assert!(lb.bucket_stats(big_eval).unwrap().cooldown_remaining > 0);
    }

    #[test]
    fn experiment_ledger_appends_and_reads_jsonl() {
        let path = std::env::temp_dir().join("cortex_core_test_experiments.jsonl");
        let _ = std::fs::remove_file(&path);
        let ledger = ExperimentLedger::new(&path);

        let rec1 = ExperimentRecord::now("grid_duel_avx512", "v0.2", "Zen-5", "avx512f", 386_359, "test1")
            .with_metric("eval_state_us", 18.5)
            .with_metric("eps_per_s", 420.0);
        let rec2 = ExperimentRecord::now("cuda_b512", "v0.2", "RTX 5070 Ti", "cuda", 447_746, "test2")
            .with_metric("samples_per_s", 21_200.0);

        ledger.append(&rec1).expect("append rec1");
        ledger.append(&rec2).expect("append rec2");

        let rows = ledger.read_all().expect("read_all");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], rec1);
        assert_eq!(rows[1], rec2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn batch_prefetcher_replay_ratio_and_monotonic_bucketing() {
        // 1. BatchPrefetcher preserves exact step order across single-step and multi-step runs.
        let pf = BatchPrefetcher::default();
        let single = pf.run_fold(1, 0usize, |i| i + 10, |idx, b, acc| acc + idx + b);
        assert_eq!(single, 10);

        let sum = pf.run_fold(
            16,
            0usize,
            |i| vec![i; 4],
            |idx, batch, acc| {
                assert_eq!(batch[0], idx);
                acc + batch.iter().sum::<usize>()
            },
        );
        assert_eq!(sum, (0..16usize).sum::<usize>() * 4);

        // 2. ReplayRatioConfig deterministic hash & eval cadence.
        let rr = ReplayRatioConfig {
            fast_sample_rate: 0.25,
            eval_every: 4,
        };
        let kept = (0..2000)
            .filter(|&step| rr.keep_fast_step(12345, step))
            .count();
        assert!(
            (400..=600).contains(&kept),
            "expected ~25% of 2000 steps kept, got {kept}"
        );
        assert_eq!(
            rr.keep_fast_step(12345, 77),
            keep_fast_step_hash(12345, 77, 0.25)
        );
        assert!(rr.should_eval(1, 10));
        assert!(!rr.should_eval(2, 10));
        assert!(rr.should_eval(4, 10));
        assert!(rr.should_eval(8, 10));
        assert!(rr.should_eval(10, 10));

        // 3. Monotonic shape bucketing never shrinks max_n once a larger entity count is seen.
        let mut ring = ReplayRing::new(1, 32, 8, 4, 2, 21, 0, 8);
        ring.push(Transition::new(
            0,
            false,
            vec![0.1; 20 * 8],
            20,
            vec![0.0; 2],
            Vec::new(),
            0,
            Vec::new(),
            0.0,
            false,
            0.1,
            21,
            Vec::new(),
            Vec::new(),
        ));
        let mut rng = SplitMix64::new(9);
        let b1 = ring.sample_batch_monotonic(4, &mut rng);
        assert_eq!(b1.max_n, 32);

        // Overwrite with small 4-entity transitions; monotonic high-water mark holds at 32.
        for _ in 0..40 {
            ring.push(Transition::new(
                0,
                false,
                vec![0.1; 4 * 8],
                4,
                vec![0.0; 2],
                Vec::new(),
                0,
                Vec::new(),
                0.0,
                false,
                0.1,
                21,
                Vec::new(),
                Vec::new(),
            ));
        }
        let b2 = ring.sample_batch_monotonic(4, &mut rng);
        assert_eq!(b2.max_n, 32);
    }
}
