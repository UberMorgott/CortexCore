//! Overlapped Rayon CPU self-play + async trainer pipeline, stratified catastrophe replay,
//! ReST outcome filtering, clamped `DynamicTaskWeights`, Champion Gating, and JSONL telemetry.

pub mod distill;
pub mod gating;
pub mod infer_server;
pub mod pipeline;
pub mod power_ema;
pub mod prune;
pub mod replay;
pub mod weights;

pub use distill::{
    CalibrationMetrics, CheckpointFormat, DAPO_DEFAULT_EPS_HIGH, DAPO_DEFAULT_EPS_LOW,
    DEFAULT_MIN_TEACHER_RATIO, DistillConfig, DistillLadderSpec, DistillTeacherTargets,
    ParetoFrontier, ParetoPoint, compute_calibration_metrics, dapo_clipped_surrogate_loss,
    dapo_clipped_surrogate_loss_checked, distill_q_mse_f32, distill_value_kl_f32,
    filter_zero_variance_group, format_pareto_table, masked_softmax_temp, masked_t2_kl_loss_f32,
    pareto_frontier, select_smallest_within_gate,
};
#[cfg(feature = "burn-backend")]
pub use distill::{
    dapo_clipped_surrogate_loss_burn, dapo_clipped_surrogate_loss_burn_unchecked,
    masked_t2_kl_loss,
};

pub use gating::{
    ChampionGate, ExperimentLedger, ExperimentRecord, IterTelemetry, TelemetryWriter,
};
pub use infer_server::{
    BatchedInferServer, InferClient, InferServerConfig, InferServerStats, StartupWarmup,
};
pub use pipeline::{
    BatchPrefetcher, BucketStats, CpuNetBench, DEFAULT_PREFETCH_DEPTH, DeviceTarget, DispatchKey,
    DispatchPolicyConfig, GpuTiming, LoadBalancer, OpKind, ReplayRatioConfig, RolloutBatch,
    RolloutStats, SelfPlayConfig, WsdLrSchedule, bench_cpu_net, can_overlap_next_iter,
    collect_rollouts_parallel, deterministic_iter_seed, effective_lr_cosine_with_rewarm,
    ingest_batch_drain, keep_fast_step_hash, run_iteration_consuming, run_overlapped_iteration,
};
pub use power_ema::{
    MAX_POWER_EMA_REL_WIDTH, PowerEmaBank, PowerEmaProfile, PowerEmaSnapshot,
    solve_post_hoc_ema_weights, synthesize_post_hoc_ema,
};
pub use prune::{TaylorChannelAccumulator, TaylorPruneConfig, TaylorPruneReport};
pub use replay::{
    ReplayBatch, ReplayRing, ReplayScratch, SiblingPair, SiblingPairBatch, SiblingPairReplay,
    Transition, compute_td_lambda_targets, rest_filter_prior_weight,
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

    #[test]
    fn replay_into_bitwise_rng_tensor_parity_and_rolling_window() {
        let mut ring = ReplayRing::new(4, 64, 8, 4, 2, 21, 2, 8);
        let mut pairs = SiblingPairReplay::new(64, 8, 2, 0.1, 0.1);
        for i in 0..96 {
            let n_ent = if i % 11 == 0 { 20 } else { 3 + (i % 5) };
            let has_prior = i % 3 == 0;
            let is_cat = i % 7 == 0;
            ring.push(Transition::new(
                i % 4,
                is_cat,
                vec![(i as f32 + 1.0) * 0.01; n_ent * 8],
                n_ent,
                vec![0.25, 0.75],
                if has_prior { vec![0.3; 3 * 4] } else { Vec::new() },
                if has_prior { 3 } else { 0 },
                if has_prior { vec![0.5, 0.3, 0.2] } else { Vec::new() },
                if has_prior { 1.0 } else { 0.0 },
                false,
                ((i % 10) as f32 - 4.0) * 0.1,
                21,
                vec![0.7, 0.3],
                vec![1.0, 0.5],
            ));
            pairs.push(SiblingPair {
                good_entities: vec![0.5; n_ent * 8],
                good_num_entities: n_ent,
                bad_entities: vec![-0.2; 4 * 8],
                bad_num_entities: 4,
                goal: vec![0.25, 0.75],
                delta_value: 2.0 + (i % 5) as f32,
                delta_priority: if i % 2 == 0 { 1.0 } else { -1.0 },
            });
        }

        // Bitwise parity between allocating and zero-alloc `_into` across shrinking & growing max_n.
        let mut rng_a = SplitMix64::new(0x1414_BEEF);
        let mut rng_b = SplitMix64::new(0x1414_BEEF);
        let mut out = ReplayBatch::default();
        let mut sc = ReplayScratch::new();
        for &min_n in &[32usize, 0, 48, 0, 16] {
            let ref_b = ring.sample_batch_with_min_n(32, min_n, &mut rng_a);
            ring.sample_batch_with_min_n_into(32, min_n, &mut rng_b, &mut out, &mut sc);
            assert_eq!(out.batch_size, ref_b.batch_size);
            assert_eq!(out.max_n, ref_b.max_n);
            assert_eq!(out.max_a, ref_b.max_a);
            assert_eq!(out.active_counts, ref_b.active_counts);
            assert_eq!(out.entities, ref_b.entities);
            assert_eq!(out.entity_mask, ref_b.entity_mask);
            assert_eq!(out.goal, ref_b.goal);
            assert_eq!(out.actions, ref_b.actions);
            assert_eq!(out.action_mask, ref_b.action_mask);
            assert_eq!(out.target_probs, ref_b.target_probs);
            assert_eq!(out.policy_mask, ref_b.policy_mask);
            assert_eq!(out.hl_targets, ref_b.hl_targets);
            assert_eq!(out.aux_targets, ref_b.aux_targets);
            assert_eq!(out.aux_masks, ref_b.aux_masks);
        }
        assert_eq!(rng_a.next_u64(), rng_b.next_u64(), "RNG state diverged");

        // Same bitwise parity for SiblingPairReplay.
        let mut pb_out = SiblingPairBatch::default();
        for &min_n in &[32usize, 0, 48, 0] {
            let ref_p = pairs.sample_batch_with_min_n(16, min_n, &mut rng_a);
            pairs.sample_batch_with_min_n_into(16, min_n, &mut rng_b, &mut pb_out, &mut sc);
            assert_eq!(pb_out.pair_count, ref_p.pair_count);
            assert_eq!(pb_out.max_n, ref_p.max_n);
            assert_eq!(pb_out.entities, ref_p.entities);
            assert_eq!(pb_out.entity_mask, ref_p.entity_mask);
            assert_eq!(pb_out.goal, ref_p.goal);
            assert_eq!(pb_out.delta_value, ref_p.delta_value);
            assert_eq!(pb_out.target_sign, ref_p.target_sign);
            assert_eq!(pb_out.sign_mask, ref_p.sign_mask);
        }
        assert_eq!(rng_a.next_u64(), rng_b.next_u64(), "Sibling RNG state diverged");

        // Rolling 64-batch window holds spike for 64 draws, then decays back down on draw 65.
        let mut win_ring = ReplayRing::new(1, 16, 8, 4, 2, 21, 0, 8);
        win_ring.push(Transition::new(
            0, false, vec![0.1; 20 * 8], 20, vec![0.0; 2], Vec::new(), 0, Vec::new(), 0.0, false,
            0.1, 21, Vec::new(), Vec::new(),
        ));
        let mut wrng = SplitMix64::new(123);
        let first = win_ring.sample_batch_monotonic_window(4, &mut wrng);
        assert_eq!(first.max_n, 32);
        // Replace all entries with 4-entity transitions.
        for _ in 0..20 {
            win_ring.push(Transition::new(
                0, false, vec![0.1; 4 * 8], 4, vec![0.0; 2], Vec::new(), 0, Vec::new(), 0.0, false,
                0.1, 21, Vec::new(), Vec::new(),
            ));
        }
        // Draws 2..=64 still see the spike in the 64-entry rolling window -> max_n stays 32.
        for _ in 0..63 {
            win_ring.sample_batch_monotonic_window_into(4, &mut wrng, &mut out, &mut sc);
            assert_eq!(out.max_n, 32);
        }
        // Draw 65 evicts slot 0 (20) -> window now has only 4s -> max_n drops to 16.
        win_ring.sample_batch_monotonic_window_into(4, &mut wrng, &mut out, &mut sc);
        assert_eq!(out.max_n, 16);
    }

    #[test]
    fn run_iteration_consuming_matches_run_overlapped_iteration() {
        use cortex_env::{Env, EvalScore, Evaluator, FeatureEncoder, FeatureSchema, TerminalMetrics};
        use cortex_search::BeamConfig;

        #[derive(Clone)]
        struct TinyEnv {
            hp: i32,
            step: u8,
        }
        impl Env for TinyEnv {
            type Action = i32;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<i32>) {
                out.clear();
                if !self.is_terminal() {
                    out.extend_from_slice(&[-1, 1, 2]);
                }
            }
            fn apply(&mut self, a: &i32) -> Result<(), &'static str> {
                self.hp += *a;
                self.step += 1;
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.step >= 4
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics {
                    value: (self.hp as f32 / 10.0).clamp(-1.0, 1.0),
                    score: 50.0 + self.hp as f32 * 5.0,
                    is_win: self.hp >= 4,
                    ..Default::default()
                }
            }
            fn state_hash(&self) -> u64 {
                ((self.hp as i64 as u64) << 8) ^ self.step as u64
            }
            fn default_goal(&self) {}
        }
        struct TinyEnc;
        impl FeatureEncoder<TinyEnv> for TinyEnc {
            fn schema(&self) -> FeatureSchema {
                FeatureSchema::new("tiny_pipe", 4, 2, 2)
            }
            fn encode_state(&self, s: &TinyEnv, _g: &(), e: &mut Vec<f32>, g: &mut Vec<f32>) -> usize {
                e.clear();
                e.extend_from_slice(&[s.hp as f32, s.step as f32, 0.0, 1.0]);
                g.clear();
                g.extend_from_slice(&[1.0, 0.0]);
                1
            }
            fn encode_actions(&self, _s: &TinyEnv, acts: &[i32], out: &mut Vec<f32>) {
                out.clear();
                for &a in acts {
                    out.extend_from_slice(&[a as f32, 1.0]);
                }
            }
        }
        struct TinyEval;
        impl Evaluator<TinyEnv> for TinyEval {
            fn eval_state(&self, s: &TinyEnv, _g: &()) -> EvalScore {
                EvalScore::scalar(s.hp as f32 * 10.0)
            }
            fn prior_actions(&self, _s: &TinyEnv, acts: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                for &a in acts {
                    out.push(a as f32);
                }
            }
        }

        let seeds: Vec<u64> = (1..=16).collect();
        let bcfg = BeamConfig::selfplay_fast();
        let scfg = SelfPlayConfig {
            max_steps: 6,
            value_bins: 11,
            ..Default::default()
        };
        let mut r1 = ReplayRing::new(1, 256, 4, 2, 2, 11, 0, 4);
        let mut p1 = SiblingPairReplay::new(256, 4, 2, 0.1, 0.1);
        let mut r2 = ReplayRing::new(1, 256, 4, 2, 2, 11, 0, 4);
        let mut p2 = SiblingPairReplay::new(256, 4, 2, 0.1, 0.1);

        let (b1, _, _, tr1, sp1) = run_overlapped_iteration(
            false,
            &seeds,
            &|s| TinyEnv { hp: (s % 3) as i32, step: 0 },
            &TinyEnc,
            &TinyEval,
            &bcfg,
            &scfg,
            &mut r1,
            &mut p1,
            |_, _| (),
        );
        let (st2, _, _, tr2, sp2) = run_iteration_consuming(
            false,
            &seeds,
            &|s| TinyEnv { hp: (s % 3) as i32, step: 0 },
            &TinyEnc,
            &TinyEval,
            &bcfg,
            &scfg,
            &mut r2,
            &mut p2,
            |_, _| (),
        );

        assert_eq!(st2.episodes, b1.episodes);
        assert_eq!(st2.wins, b1.wins);
        assert_eq!(st2.full_beam_steps, b1.full_beam_steps);
        assert_eq!(st2.fast_steps, b1.fast_steps);
        assert_eq!(st2.mean_score.to_bits(), b1.mean_score.to_bits());
        assert_eq!(tr2, tr1);
        assert_eq!(sp2, sp1);
        assert_eq!(r2.len(), r1.len());
        assert_eq!(p2.len(), p1.len());
    }

    #[test]
    #[ignore]
    fn wave14_replay_sample_into_bench() {
        let mut ring = ReplayRing::new(4, 1024, 32, 16, 4, 51, 4, 32);
        for i in 0..2048 {
            let n_ent = 12 + (i % 20);
            let has_prior = i % 2 == 0;
            ring.push(Transition::new(
                i % 4,
                i % 15 == 0,
                vec![0.1; n_ent * 32],
                n_ent,
                vec![0.5; 4],
                if has_prior { vec![0.2; 16 * 16] } else { Vec::new() },
                if has_prior { 16 } else { 0 },
                if has_prior { vec![1.0 / 16.0; 16] } else { Vec::new() },
                if has_prior { 1.0 } else { 0.0 },
                false,
                0.25,
                51,
                vec![0.5; 4],
                vec![1.0; 4],
            ));
        }

        let iters = 2000usize;
        let batch_size = 256usize;

        let mut rng_old = SplitMix64::new(42);
        let t0 = std::time::Instant::now();
        let mut acc_old = 0.0f64;
        for _ in 0..iters {
            let b = ring.sample_batch_with_min_n(batch_size, 32, &mut rng_old);
            acc_old += b.entities[0] as f64 + b.active_counts[0] as f64;
        }
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut rng_new = SplitMix64::new(42);
        let mut out = ReplayBatch::default();
        let mut sc = ReplayScratch::new();
        for _ in 0..16 {
            ring.sample_batch_with_min_n_into(batch_size, 32, &mut rng_new, &mut out, &mut sc);
        }
        let mut rng_new = SplitMix64::new(42);
        let t1 = std::time::Instant::now();
        let mut acc_new = 0.0f64;
        for _ in 0..iters {
            ring.sample_batch_with_min_n_into(batch_size, 32, &mut rng_new, &mut out, &mut sc);
            acc_new += out.entities[0] as f64 + out.active_counts[0] as f64;
        }
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert!((acc_old - acc_new).abs() < 1e-6);
        println!(
            "[Wave14 Replay Sample Bench] B=256 N=32 ed=32: old_alloc={:.2} us | new_into={:.2} us | speedup={:.2}x",
            old_us,
            new_us,
            old_us / new_us.max(1e-6)
        );
    }
}
