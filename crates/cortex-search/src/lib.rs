//! Generic deterministic `BeamSearch`, Stochastic PUCT/MCTS (`decision -> chance -> decision`),
//! KataGo Playout Cap Randomization, `HybridEvaluator`, and dual-net `CascadeEvaluator`.

pub mod beam;
pub mod evaluators;
pub mod gumbel;
pub mod mcts;
pub mod reanalyse;

pub use beam::{BeamConfig, BeamScratch, BeamSearch, RootActionStat, SearchResult, SiblingSample};
pub use evaluators::{
    CascadeConfig, CascadeEvaluator, CascadeStats, CascadeStatsSnapshot, CpuNetEvaluator,
    HybridEvaluator,
};
pub use gumbel::{
    GumbelChanceResult, GumbelConfig, GumbelResult, GumbelScratch, GumbelSearch, mctx_completed_q,
    mctx_sigma,
};
pub use mcts::{
    EdgeRange, MctsArena, NONE_ID, NodeId, StochasticActionStat, StochasticMcts,
    StochasticMctsConfig, StochasticSearchResult,
};
pub use reanalyse::{
    CriticalCandidate, ReanalyseCollector, ReanalyseConfig, SliceFailureEntry,
    SliceFailureTracker, SliceStats, prior_top2_prob_gap,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cortex_env::{Env, EvalScore, Evaluator, FeatureEncoder, FeatureSchema, SplitMix64, TerminalMetrics};
    use cortex_nn::{CpuNet, ModelConfig};

    use super::*;

    #[derive(Clone)]
    struct CounterEnv {
        val: i32,
        step: u32,
    }

    impl Env for CounterEnv {
        type Action = i32;
        type Goal = ();

        fn legal_actions(&self) -> Vec<i32> {
            vec![-2, -1, 1, 2, 3]
        }

        fn apply(&mut self, action: &i32) -> Result<(), &'static str> {
            self.val += *action;
            self.step += 1;
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.step >= 3
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            let v = (self.val as f32 / 10.0).clamp(-1.0, 1.0);
            TerminalMetrics {
                value: v,
                score: (v + 1.0) * 50.0,
                is_win: self.val >= 5,
                ..Default::default()
            }
        }

        fn state_hash(&self) -> u64 {
            ((self.val as u64) << 16) ^ (self.step as u64)
        }

        fn default_goal(&self) {}

        fn is_safety_action(&self, action: &i32) -> bool {
            *action == -2
        }
    }

    struct CounterHeur;
    impl Evaluator<CounterEnv> for CounterHeur {
        fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
            EvalScore::scalar(state.val as f32 * 10.0)
        }
        fn prior_actions(&self, _s: &CounterEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            for &a in actions {
                out.push(a as f32);
            }
        }
    }

    struct CounterEnc;
    impl FeatureEncoder<CounterEnv> for CounterEnc {
        fn schema(&self) -> FeatureSchema {
            FeatureSchema::new("counter", 8, 4, 2)
        }
        fn encode_state(
            &self,
            state: &CounterEnv,
            _goal: &(),
            entities_out: &mut Vec<f32>,
            goal_out: &mut Vec<f32>,
        ) -> usize {
            entities_out.clear();
            entities_out.extend_from_slice(&[state.val as f32 / 10.0, state.step as f32 / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            goal_out.clear();
            goal_out.extend_from_slice(&[1.0, 0.0]);
            1
        }
        fn encode_actions(&self, _state: &CounterEnv, actions: &[i32], actions_out: &mut Vec<f32>) {
            actions_out.clear();
            for &a in actions {
                actions_out.extend_from_slice(&[a as f32 / 3.0, 0.0, 0.0, 0.0]);
            }
        }
    }

    #[test]
    fn beam_search_is_deterministic_collects_siblings_and_playout_cap_works() {
        let env = CounterEnv { val: 0, step: 0 };
        let cfg = BeamConfig {
            width: 4,
            depth: 2,
            max_root_expand: 5,
            child_branch: 4,
            ..BeamConfig::default()
        };

        let r1 = BeamSearch::search(&env, &(), &CounterHeur, &cfg);
        let r2 = BeamSearch::search(&env, &(), &CounterHeur, &cfg);
        assert_eq!(r1.best_action, Some(3));
        assert_eq!(r1.best_action, r2.best_action);
        assert_eq!(r1.siblings.len(), 5);
        let prob_sum: f32 = r1.root_policy.iter().map(|s| s.prob).sum();
        assert!((prob_sum - 1.0).abs() < 1e-5);

        // Playout cap fast step (playout_beam_prob = 0.0) runs single prior call without siblings.
        let mut fast_cfg = cfg;
        fast_cfg.playout_beam_prob = 0.0;
        let mut rng = SplitMix64::new(7);
        let fast = BeamSearch::step_with_playout_cap(&env, &(), &CounterHeur, &fast_cfg, false, &mut rng);
        assert!(!fast.used_full_beam);
        assert!(fast.best_action.is_some());
        assert!(fast.siblings.is_empty());
    }

    #[test]
    fn hybrid_evaluator_blends_value_and_uses_neural_priors() {
        let env = CounterEnv { val: 2, step: 1 };
        let schema = CounterEnc.schema();
        let mcfg = ModelConfig {
            entity_dim: schema.entity_dim,
            action_dim: schema.action_dim,
            goal_dim: schema.goal_dim,
            d_model: 32,
            num_heads: 4,
            num_experts: 2,
            value_bins: 21,
            num_aux_heads: 2,
            schema_hash: schema.schema_hash,
        };
        let net = Arc::new(CpuNet::deterministic_init(mcfg, 55).unwrap());
        let nn_eval = CpuNetEvaluator::new(net, CounterEnc, 100.0);

        let h_ev = CounterHeur.eval_state(&env, &());
        let n_ev = nn_eval.eval_state(&env, &());
        let hyb = HybridEvaluator::new(CounterHeur, nn_eval, 0.25);

        let got = hyb.eval_state(&env, &());
        let expected = h_ev.blend(n_ev, 0.25);
        assert!((got.value - expected.value).abs() < 1e-5);

        let acts = env.legal_actions();
        let mut p_hyb = Vec::new();
        let mut p_nn = Vec::new();
        hyb.prior_actions(&env, &acts, &(), &mut p_hyb);
        hyb.neural.prior_actions(&env, &acts, &(), &mut p_nn);
        assert_eq!(p_hyb, p_nn);

        // Verify HybridEvaluator(w == 0.0) skips neural leaf evaluation completely.
        struct CountingNeural(std::sync::atomic::AtomicUsize);
        impl Evaluator<CounterEnv> for CountingNeural {
            fn eval_state(&self, _s: &CounterEnv, _g: &()) -> EvalScore {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                EvalScore::scalar(999.0)
            }
            fn prior_actions(&self, _s: &CounterEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(actions.len(), 0.5);
            }
        }
        let zero_w = HybridEvaluator::new(
            CounterHeur,
            CountingNeural(std::sync::atomic::AtomicUsize::new(0)),
            0.0,
        );
        let s0 = zero_w.eval_state(&env, &());
        assert_eq!(s0.value, h_ev.value);
        let mut batch_out = Vec::new();
        zero_w.eval_states_batch(&[env.clone(), env.clone()], &[(), ()], &mut batch_out);
        assert_eq!(batch_out.len(), 2);
        assert_eq!(
            zero_w.neural.0.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "HybridEvaluator(w==0.0) must never invoke neural.eval_state"
        );
    }

    #[test]
    fn hybrid_evaluator_batch_and_shared_goal_terminal_parity_and_nested_tls() {
        let non_term = CounterEnv { val: 2, step: 1 };
        let term = CounterEnv { val: 6, step: 3 };
        assert!(!non_term.is_terminal());
        assert!(term.is_terminal());

        struct DistinctHeur;
        impl Evaluator<CounterEnv> for DistinctHeur {
            fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
                if state.is_terminal() {
                    EvalScore::with_aux(777.0, 777.0, &[1.0, 0.25])
                } else {
                    EvalScore::with_aux(state.val as f32 * 10.0, state.val as f32 * 10.0, &[0.2, 0.8])
                }
            }
            fn prior_actions(&self, _s: &CounterEnv, a: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 0.0);
            }
        }
        struct DistinctNeural;
        impl Evaluator<CounterEnv> for DistinctNeural {
            fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
                // Intentionally returns a different value even on terminal to verify Hybrid overrides it!
                EvalScore::with_aux(state.val as f32 * -5.0, state.val as f32 * -5.0, &[0.9, 0.1])
            }
            fn prior_actions(&self, _s: &CounterEnv, a: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 1.0);
            }
        }

        let states = [non_term.clone(), term.clone(), CounterEnv { val: -1, step: 2 }, term.clone()];
        let goals = [(), (), (), ()];
        for w in [0.0f32, 0.35, 1.0] {
            let hyb = HybridEvaluator::new(DistinctHeur, DistinctNeural, w);
            let expected: Vec<EvalScore> = states.iter().map(|s| hyb.eval_state(s, &())).collect();

            let mut out_batch = Vec::new();
            hyb.eval_states_batch(&states, &goals, &mut out_batch);
            assert_eq!(out_batch, expected, "eval_states_batch mismatch at w={w}");

            let mut out_shared = Vec::new();
            hyb.eval_states_shared_goal(&states, &(), &mut out_shared);
            assert_eq!(out_shared, expected, "eval_states_shared_goal mismatch at w={w}");

            // Terminal rows MUST always equal heuristic even when w == 1.0.
            let h_term = DistinctHeur.eval_state(&term, &());
            assert_eq!(out_batch[1], h_term);
            assert_eq!(out_shared[3], h_term);
        }

        // Nested HybridEvaluator inside HybridEvaluator must not panic on TLS borrow.
        let inner = HybridEvaluator::new(DistinctHeur, DistinctNeural, 0.4);
        let outer = HybridEvaluator::new(DistinctHeur, inner, 0.5);
        let mut nested_out = Vec::new();
        outer.eval_states_shared_goal(&states, &(), &mut nested_out);
        for (i, s) in states.iter().enumerate() {
            assert_eq!(nested_out[i], outer.eval_state(s, &()));
        }
    }

    #[test]
    fn cpu_net_evaluator_preencode_goal_hash_skips_reencode_and_avoids_stale_hits() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct PreEnc {
            bias: f32,
            enc_calls: Arc<AtomicUsize>,
        }
        impl FeatureEncoder<CounterEnv> for PreEnc {
            fn schema(&self) -> FeatureSchema {
                FeatureSchema::new("counter_pre", 8, 4, 2)
            }
            fn encode_state(
                &self,
                state: &CounterEnv,
                _goal: &(),
                entities_out: &mut Vec<f32>,
                goal_out: &mut Vec<f32>,
            ) -> usize {
                self.enc_calls.fetch_add(1, Ordering::Relaxed);
                entities_out.clear();
                entities_out.extend_from_slice(&[
                    state.val as f32 / 10.0 + self.bias,
                    state.step as f32 / 3.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]);
                goal_out.clear();
                goal_out.extend_from_slice(&[1.0 + self.bias, 0.5]);
                1
            }
            fn encode_actions(&self, _state: &CounterEnv, actions: &[i32], actions_out: &mut Vec<f32>) {
                actions_out.clear();
                for &a in actions {
                    actions_out.extend_from_slice(&[a as f32 / 3.0, 0.0, 0.0, 0.0]);
                }
            }
            fn preencode_goal_hash(&self, _state: &CounterEnv, _goal: &()) -> Option<u64> {
                Some(self.goal_hash(&[1.0 + self.bias, 0.5]))
            }
        }

        let schema = FeatureSchema::new("counter_pre", 8, 4, 2);
        let mcfg = ModelConfig {
            entity_dim: schema.entity_dim,
            action_dim: schema.action_dim,
            goal_dim: schema.goal_dim,
            d_model: 32,
            num_heads: 4,
            num_experts: 2,
            value_bins: 21,
            num_aux_heads: 2,
            schema_hash: schema.schema_hash,
        };
        let net = Arc::new(CpuNet::deterministic_init(mcfg, 77).unwrap());
        let calls1 = Arc::new(AtomicUsize::new(0));
        let calls2 = Arc::new(AtomicUsize::new(0));

        let eval1 = CpuNetEvaluator::new(
            Arc::clone(&net),
            PreEnc {
                bias: 0.0,
                enc_calls: Arc::clone(&calls1),
            },
            100.0,
        );
        // Second evaluator shares the exact same Arc<CpuNet> but has a different encoder bias!
        let eval2 = CpuNetEvaluator::new(
            Arc::clone(&net),
            PreEnc {
                bias: 0.75,
                enc_calls: Arc::clone(&calls2),
            },
            100.0,
        );

        let env = CounterEnv { val: 2, step: 1 };
        let acts = env.legal_actions();

        let v1_a = eval1.eval_state(&env, &());
        assert_eq!(calls1.load(Ordering::Relaxed), 1);
        let mut p1_hit = Vec::new();
        eval1.prior_actions(&env, &acts, &(), &mut p1_hit);
        // Trunk cache hit BEFORE encode_state: calls1 must remain 1!
        assert_eq!(
            calls1.load(Ordering::Relaxed),
            1,
            "preencode_goal_hash should hit trunk cache before encode_state"
        );

        // Switching to eval2 (same net_ptr, same state_hash) MUST NOT return stale eval1 cache.
        let v2 = eval2.eval_state(&env, &());
        assert_eq!(calls2.load(Ordering::Relaxed), 1);
        assert_ne!(v1_a.value.to_bits(), v2.value.to_bits());

        // Switching back to eval1 re-encodes (cache overwritten by eval2) and matches priors bit-for-bit.
        let mut p1_fresh = Vec::new();
        eval1.prior_actions(&env, &acts, &(), &mut p1_fresh);
        assert_eq!(calls1.load(Ordering::Relaxed), 2);
        assert_eq!(p1_hit, p1_fresh, "cached TLS goal must produce identical priors on hit");
    }

    #[test]
    fn cascade_evaluator_top_k_margin_cap_terminal_and_edge_cases() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockDraft {
            calls: Arc<AtomicUsize>,
        }
        impl Evaluator<CounterEnv> for MockDraft {
            fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if state.is_terminal() {
                    EvalScore::scalar(500.0 + state.val as f32)
                } else {
                    EvalScore::scalar(state.val as f32 * 10.0)
                }
            }
            fn prior_actions(&self, _s: &CounterEnv, a: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 1.0);
            }
        }

        struct MockTeacher {
            calls: Arc<AtomicUsize>,
            batch_calls: Arc<AtomicUsize>,
        }
        impl Evaluator<CounterEnv> for MockTeacher {
            fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
                assert!(
                    !state.is_terminal(),
                    "terminal states must NEVER be sent to teacher"
                );
                self.calls.fetch_add(1, Ordering::Relaxed);
                EvalScore::with_aux(state.val as f32 * 10.0 + 1000.0, state.val as f32 * 10.0 + 1000.0, &[0.75])
            }
            fn eval_states_batch(
                &self,
                states: &[CounterEnv],
                goals: &[()],
                out: &mut Vec<EvalScore>,
            ) {
                self.batch_calls.fetch_add(1, Ordering::Relaxed);
                out.clear();
                for (s, g) in states.iter().zip(goals.iter()) {
                    out.push(self.eval_state(s, g));
                }
            }
            fn eval_states_shared_goal(
                &self,
                states: &[CounterEnv],
                goal: &(),
                out: &mut Vec<EvalScore>,
            ) {
                self.batch_calls.fetch_add(1, Ordering::Relaxed);
                out.clear();
                for s in states {
                    out.push(self.eval_state(s, goal));
                }
            }
            fn prior_actions(&self, _s: &CounterEnv, a: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 2.0);
            }
        }

        // Mix of non-terminal (vals: 1, 5, 2, 4, 3, 3.8->use ints: 10, 50, 20, 40, 30, 39, 38) and terminals.
        // Using val as tenths: non-terminal draft priorities = [10, 50, 20, 40, 30, 39, 38, 15].
        let states = [
            CounterEnv { val: 10, step: 1 },  // 0: 100
            CounterEnv { val: 99, step: 3 },  // 1: TERMINAL (draft 599, must NEVER hit teacher)
            CounterEnv { val: 50, step: 1 },  // 2: 500 (top-1)
            CounterEnv { val: 20, step: 1 },  // 3: 200
            CounterEnv { val: 40, step: 1 },  // 4: 400 (top-2 -> threshold = 400)
            CounterEnv { val: 30, step: 1 },  // 5: 300
            CounterEnv { val: 39, step: 1 },  // 6: 390 (within margin 20 of 400)
            CounterEnv { val: 38, step: 1 },  // 7: 380 (within margin 20 of 400)
            CounterEnv { val: -5, step: 3 },  // 8: TERMINAL
            CounterEnv { val: 15, step: 1 },  // 9: 150
        ];
        let goals = [(); 10];

        // 1. Top-2 + margin 20.0 -> promotes indices {2 (500), 4 (400), 6 (390), 7 (380)} in 1 dense teacher batch!
        let d_calls = Arc::new(AtomicUsize::new(0));
        let t_calls = Arc::new(AtomicUsize::new(0));
        let t_batches = Arc::new(AtomicUsize::new(0));
        let cas = CascadeEvaluator::new(
            MockDraft { calls: Arc::clone(&d_calls) },
            MockTeacher { calls: Arc::clone(&t_calls), batch_calls: Arc::clone(&t_batches) },
            CascadeConfig {
                promote_top_k: 2,
                promote_frac: 0.0,
                margin: 20.0,
                max_promote_frac: 1.0,
                use_teacher_priors: true,
                promote_single_state: true,
            },
        );
        let mut out_shared = Vec::new();
        cas.eval_states_shared_goal(&states, &(), &mut out_shared);
        assert_eq!(out_shared.len(), states.len());
        assert_eq!(t_batches.load(Ordering::Relaxed), 1, "teacher must be called in 1 dense batch");
        assert_eq!(t_calls.load(Ordering::Relaxed), 4);
        let snap = cas.stats_snapshot();
        assert_eq!(snap.total_leaves, 10);
        assert_eq!(snap.draft_evals, 10);
        assert_eq!(snap.teacher_evals, 4);
        assert_eq!(snap.terminal_fast_paths, 2);
        assert!((snap.teacher_fraction - 0.4).abs() < 1e-9);

        for (i, s) in states.iter().enumerate() {
            let promoted = matches!(i, 2 | 4 | 6 | 7);
            if s.is_terminal() {
                assert_eq!(out_shared[i].value, 500.0 + s.val as f32);
            } else if promoted {
                assert_eq!(out_shared[i].value, s.val as f32 * 10.0 + 1000.0);
                assert_eq!(out_shared[i].aux_slice(), &[0.75]);
            } else {
                assert_eq!(out_shared[i].value, s.val as f32 * 10.0);
                assert!(out_shared[i].aux_slice().is_empty());
            }
        }

        // eval_states_batch must match eval_states_shared_goal identically.
        let mut out_batch = Vec::new();
        cas.eval_states_batch(&states, &goals, &mut out_batch);
        assert_eq!(out_batch, out_shared);

        // 2. max_promote_frac cap (3/8 = 0.375) must deterministically pick index 6 (390) over 7 (380).
        let cas_cap = CascadeEvaluator::new(
            MockDraft { calls: Arc::new(AtomicUsize::new(0)) },
            MockTeacher { calls: Arc::new(AtomicUsize::new(0)), batch_calls: Arc::new(AtomicUsize::new(0)) },
            CascadeConfig {
                promote_top_k: 2,
                promote_frac: 0.0,
                margin: 20.0,
                max_promote_frac: 0.375, // ceil(8 * 0.375) = 3
                ..CascadeConfig::default()
            },
        );
        let mut out_cap = Vec::new();
        cas_cap.eval_states_shared_goal(&states, &(), &mut out_cap);
        assert_eq!(cas_cap.stats_snapshot().teacher_evals, 3);
        assert_eq!(out_cap[6].value, 1390.0, "higher-scoring margin candidate must win cap");
        assert_eq!(out_cap[7].value, 380.0, "lower-scoring margin candidate must remain draft");

        // 3. k == 0 -> teacher NEVER called.
        let t0_calls = Arc::new(AtomicUsize::new(0));
        let cas_k0 = CascadeEvaluator::new(
            MockDraft { calls: Arc::new(AtomicUsize::new(0)) },
            MockTeacher { calls: Arc::clone(&t0_calls), batch_calls: Arc::new(AtomicUsize::new(0)) },
            CascadeConfig {
                promote_top_k: 0,
                promote_frac: 0.0,
                margin: 100.0,
                ..CascadeConfig::default()
            },
        );
        let mut out_k0 = Vec::new();
        cas_k0.eval_states_shared_goal(&states, &(), &mut out_k0);
        assert_eq!(t0_calls.load(Ordering::Relaxed), 0);
        assert_eq!(cas_k0.stats_snapshot().teacher_evals, 0);

        // 4. promote_frac == 1.0 and k >= len -> matches pure teacher 100% on all non-terminals,
        //    and terminal states still never hit teacher.
        let non_term_only = [
            CounterEnv { val: 1, step: 1 },
            CounterEnv { val: 4, step: 1 },
            CounterEnv { val: -2, step: 2 },
        ];
        for cfg in [
            CascadeConfig { promote_top_k: 0, promote_frac: 1.0, ..CascadeConfig::default() },
            CascadeConfig { promote_top_k: 100, promote_frac: 0.0, ..CascadeConfig::default() },
        ] {
            let pure_t = MockTeacher { calls: Arc::new(AtomicUsize::new(0)), batch_calls: Arc::new(AtomicUsize::new(0)) };
            let cas_all = CascadeEvaluator::new(
                MockDraft { calls: Arc::new(AtomicUsize::new(0)) },
                MockTeacher { calls: Arc::new(AtomicUsize::new(0)), batch_calls: Arc::new(AtomicUsize::new(0)) },
                cfg,
            );
            let mut ref_out = Vec::new();
            let mut got_out = Vec::new();
            pure_t.eval_states_shared_goal(&non_term_only, &(), &mut ref_out);
            cas_all.eval_states_shared_goal(&non_term_only, &(), &mut got_out);
            assert_eq!(got_out, ref_out);
            assert_eq!(cas_all.stats_snapshot().draft_evals, 0, "promote-all non-term skips draft");
            assert_eq!(cas_all.stats_snapshot().teacher_evals, non_term_only.len() as u64);

            // Mixed terminal + non-terminal with promote-all must still skip teacher on terminals.
            let mut mixed_out = Vec::new();
            cas_all.eval_states_shared_goal(&states, &(), &mut mixed_out);
            assert_eq!(mixed_out[1].value, 599.0);
            assert_eq!(mixed_out[8].value, 495.0);
            assert_eq!(mixed_out[0].value, 1100.0);
            let mut mixed_batch = Vec::new();
            cas_all.eval_states_batch(&states, &goals, &mut mixed_batch);
            assert_eq!(mixed_batch, mixed_out);
        }

        // 5. Prior delegation & scalar eval_state flags + stats reset.
        let acts = states[0].legal_actions();
        let mut p_t = Vec::new();
        cas.prior_actions(&states[0], &acts, &(), &mut p_t);
        assert!(p_t.iter().all(|&x| (x - 2.0).abs() < 1e-6));
        assert_eq!(cas.eval_state(&states[0], &()).value, 1100.0);
        assert_eq!(cas.eval_state(&states[1], &()).value, 599.0); // terminal -> draft

        let cas_draft_pri = CascadeEvaluator::new(
            MockDraft { calls: Arc::new(AtomicUsize::new(0)) },
            MockTeacher { calls: Arc::new(AtomicUsize::new(0)), batch_calls: Arc::new(AtomicUsize::new(0)) },
            CascadeConfig {
                use_teacher_priors: false,
                promote_single_state: false,
                ..CascadeConfig::default()
            },
        );
        let mut p_d = Vec::new();
        cas_draft_pri.prior_actions(&states[0], &acts, &(), &mut p_d);
        assert!(p_d.iter().all(|&x| (x - 1.0).abs() < 1e-6));
        assert_eq!(cas_draft_pri.eval_state(&states[0], &()).value, 100.0);
        cas_draft_pri.reset_stats();
        assert_eq!(cas_draft_pri.stats_snapshot(), CascadeStatsSnapshot::default());
    }

    #[test]
    fn cascade_evaluator_beam_search_matches_teacher_with_75pct_fewer_teacher_evals() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingTeacher(AtomicUsize);
        impl Evaluator<CounterEnv> for CountingTeacher {
            fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
                self.0.fetch_add(1, Ordering::Relaxed);
                // True score with fine tactical bonus proportional to val
                EvalScore::scalar(state.val as f32 * 10.0 + (state.val as f32) * 0.25)
            }
            fn prior_actions(&self, _s: &CounterEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                for &a in actions {
                    out.push(a as f32 * 0.5);
                }
            }
        }

        let env = CounterEnv { val: 0, step: 0 };
        let cfg = BeamConfig {
            width: 4,
            depth: 2,
            max_root_expand: 5,
            child_branch: 5,
            ..BeamConfig::default()
        };

        let pure_teacher = CountingTeacher(AtomicUsize::new(0));
        let r_pure = BeamSearch::search(&env, &(), &pure_teacher, &cfg);
        let pure_calls = pure_teacher.0.load(Ordering::Relaxed);

        let cascade = CascadeEvaluator::new(
            CounterHeur,
            CountingTeacher(AtomicUsize::new(0)),
            CascadeConfig {
                promote_top_k: 1,
                promote_frac: 0.25,
                margin: 0.0,
                max_promote_frac: 1.0,
                use_teacher_priors: true,
                promote_single_state: true,
            },
        );
        let r_cas = BeamSearch::search(&env, &(), &cascade, &cfg);
        let cas_calls = cascade.teacher.0.load(Ordering::Relaxed);
        let snap = cascade.stats_snapshot();

        assert_eq!(r_cas.best_action, r_pure.best_action);
        assert_eq!(r_cas.best_action, Some(3));
        assert!(
            cas_calls * 4 <= pure_calls + 4,
            "expected ~75% fewer teacher evals: pure={pure_calls}, cascade={cas_calls}, snap={snap:?}"
        );
        assert!(
            snap.teacher_fraction <= 0.35,
            "expected low teacher_fraction, got {:.3}",
            snap.teacher_fraction
        );
    }

    #[test]
    fn cascade_evaluator_nested_reentrant_tls_safety() {
        struct ScaledEval(f32);
        impl Evaluator<CounterEnv> for ScaledEval {
            fn eval_state(&self, state: &CounterEnv, _goal: &()) -> EvalScore {
                EvalScore::scalar(state.val as f32 * self.0)
            }
            fn prior_actions(&self, _s: &CounterEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(actions.len(), self.0);
            }
        }

        let states: Vec<CounterEnv> = (0..12)
            .map(|i| CounterEnv {
                val: i - 4,
                step: if i == 3 { 3 } else { 1 },
            })
            .collect();
        let goals = vec![(); states.len()];

        // Nest CascadeEvaluator as BOTH draft and teacher to stress re-entrant TLS pooling.
        let inner_draft = CascadeEvaluator::new(
            ScaledEval(1.0),
            ScaledEval(2.0),
            CascadeConfig { promote_top_k: 2, promote_frac: 0.25, ..CascadeConfig::default() },
        );
        let inner_teacher = CascadeEvaluator::new(
            ScaledEval(3.0),
            ScaledEval(10.0),
            CascadeConfig { promote_top_k: 2, promote_frac: 0.5, ..CascadeConfig::default() },
        );
        let outer = CascadeEvaluator::new(
            inner_draft,
            inner_teacher,
            CascadeConfig { promote_top_k: 4, promote_frac: 0.5, ..CascadeConfig::default() },
        );

        let mut out_shared = Vec::new();
        let mut out_batch = Vec::new();
        outer.eval_states_shared_goal(&states, &(), &mut out_shared);
        outer.eval_states_batch(&states, &goals, &mut out_batch);
        assert_eq!(out_shared.len(), states.len());
        assert_eq!(out_batch, out_shared);
        // Highest state (val=7, idx=11) must be promoted through both outer and inner teacher (7 * 10 = 70).
        assert_eq!(out_shared[11].value, 70.0);
        // Lowest non-terminal state (val=-4, idx=0) stays at inner_draft's draft (1.0 * -4 = -4).
        assert_eq!(out_shared[0].value, -4.0);
    }

    #[test]
    #[ignore = "Release Zen-5 benchmark: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-search wave23a_cascade_v4_bench -- --ignored --nocapture"]
    fn wave23a_cascade_v4_bench() {
        use std::hint::black_box;
        use std::sync::Mutex;
        use std::time::Instant;
        use cortex_nn::{
            CpuV4Net, CpuV4Value, CpuV4VnniBatchScratch, CpuV4VnniNet, MAX_V4_AUX_PROBS,
            MAX_V4_AUX_SCALARS, PairBiasSpec, V4Config, V4StateRef, active_vnni_backend,
        };

        #[derive(Clone, Copy)]
        struct BenchV4State {
            idx: usize,
        }
        impl Env for BenchV4State {
            type Action = u8;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<u8>) {
                out.clear();
                out.push(0);
            }
            fn apply(&mut self, _a: &u8) -> Result<(), &'static str> {
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                false
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics::default()
            }
            fn state_hash(&self) -> u64 {
                self.idx as u64
            }
            fn default_goal(&self) {}
        }

        struct BenchBank {
            entities: Vec<Vec<f32>>,
            masks: Vec<Vec<f32>>,
            pairs: Vec<Vec<u32>>,
            goal: Vec<f32>,
        }

        struct V4VnniBenchEval {
            net: Arc<CpuV4VnniNet>,
            bank: Arc<BenchBank>,
            scratch: Mutex<(CpuV4VnniBatchScratch, Vec<CpuV4Value>)>,
        }

        impl V4VnniBenchEval {
            fn new(net: Arc<CpuV4VnniNet>, bank: Arc<BenchBank>, max_b: usize, max_n: usize) -> Self {
                let sc = CpuV4VnniBatchScratch::for_net(&net, max_b, max_n);
                let zero = CpuV4Value {
                    value_unit: 0.0,
                    aux_probs: [0.0; MAX_V4_AUX_PROBS],
                    aux_probs_len: 0,
                    aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                    aux_scalars_len: 0,
                };
                let out = vec![zero; max_b];
                Self {
                    net,
                    bank,
                    scratch: Mutex::new((sc, out)),
                }
            }
        }

        impl Evaluator<BenchV4State> for V4VnniBenchEval {
            fn eval_state(&self, state: &BenchV4State, goal: &()) -> EvalScore {
                let mut out = Vec::with_capacity(1);
                self.eval_states_shared_goal(std::slice::from_ref(state), goal, &mut out);
                out[0]
            }

            fn eval_states_shared_goal(
                &self,
                states: &[BenchV4State],
                _goal: &(),
                out: &mut Vec<EvalScore>,
            ) {
                const MAX_STACK_B: usize = 64;
                assert!(states.len() <= MAX_STACK_B);
                let mut refs = [V4StateRef {
                    entities_flat: &[],
                    entity_mask: &[],
                    pair_codes: &[],
                    goal: &[],
                }; MAX_STACK_B];
                for (dst, s) in refs.iter_mut().zip(states.iter()) {
                    *dst = V4StateRef {
                        entities_flat: &self.bank.entities[s.idx],
                        entity_mask: &self.bank.masks[s.idx],
                        pair_codes: &self.bank.pairs[s.idx],
                        goal: &self.bank.goal,
                    };
                }
                let mut guard = self.scratch.lock().unwrap();
                let (sc, vals) = &mut *guard;
                self.net.eval_batch(&refs[..states.len()], sc, &mut vals[..states.len()]);
                out.clear();
                for v in &vals[..states.len()] {
                    out.push(EvalScore::scalar(v.value_unit * 100.0));
                }
            }

            fn prior_actions(
                &self,
                _s: &BenchV4State,
                actions: &[u8],
                _g: &(),
                out: &mut Vec<f32>,
            ) {
                out.clear();
                out.resize(actions.len(), 0.0);
            }
        }

        let b = 32usize;
        let draft_cfg = V4Config::student_96x2();
        let teacher_cfg = V4Config::tactical_192x3();
        let draft_net = Arc::new(CpuV4VnniNet::from_cpu_v4(
            CpuV4Net::deterministic_init(draft_cfg, 101).unwrap(),
        ));
        let teacher_net = Arc::new(CpuV4VnniNet::from_cpu_v4(
            CpuV4Net::deterministic_init(teacher_cfg, 202).unwrap(),
        ));

        println!(
            "\n=== Wave 23A CascadeEvaluator Zen-5 Benchmark ({}, B={}) ===",
            active_vnni_backend().name(),
            b
        );
        println!(
            "draft=96x2 ({} params) -> teacher=192x3 ({} params)",
            draft_cfg.param_count(),
            teacher_cfg.param_count()
        );

        let states: Vec<BenchV4State> = (0..b).map(|idx| BenchV4State { idx }).collect();

        for &n in &[16usize, 32usize] {
            let mut rng = SplitMix64::new(0xC05C_ADE0 ^ (n as u64));
            let mut entities = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut pairs = Vec::with_capacity(b);
            for _ in 0..b {
                let mut e = Vec::with_capacity(n * 80);
                for _ in 0..(n * 80) {
                    e.push(rng.next_f32() * 2.0 - 1.0);
                }
                entities.push(e);
                masks.push(vec![1.0f32; n]);
                let mut p = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        let code = PairBiasSpec::pack_pair_code(
                            ((i + j) % 16) as u8,
                            ((i ^ j) & 1) as u8,
                            (j & 1) as u8,
                            ((i + j) & 1) as u8,
                            ((i * 3 + j) % 9) as u8,
                            u8::from(i == j),
                        );
                        p.push(code);
                    }
                }
                pairs.push(p);
            }
            let goal = (0..16).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let bank = Arc::new(BenchBank {
                entities,
                masks,
                pairs,
                goal,
            });

            let pure_teacher = V4VnniBenchEval::new(Arc::clone(&teacher_net), Arc::clone(&bank), b, n);
            let pure_draft = V4VnniBenchEval::new(Arc::clone(&draft_net), Arc::clone(&bank), b, n);
            let cascade_25 = CascadeEvaluator::new(
                V4VnniBenchEval::new(Arc::clone(&draft_net), Arc::clone(&bank), b, n),
                V4VnniBenchEval::new(Arc::clone(&teacher_net), Arc::clone(&bank), b, n),
                CascadeConfig {
                    promote_top_k: 4,
                    promote_frac: 0.25,
                    margin: 0.0,
                    ..CascadeConfig::default()
                },
            );
            let cascade_125 = CascadeEvaluator::new(
                V4VnniBenchEval::new(Arc::clone(&draft_net), Arc::clone(&bank), b, n),
                V4VnniBenchEval::new(Arc::clone(&teacher_net), Arc::clone(&bank), b, n),
                CascadeConfig {
                    promote_top_k: 4,
                    promote_frac: 0.125,
                    margin: 0.0,
                    ..CascadeConfig::default()
                },
            );

            let rounds = 5usize;
            let iters = if n == 16 { 40usize } else { 20usize };
            let mut out = Vec::with_capacity(b);

            let bench = |ev: &dyn Evaluator<BenchV4State>, out: &mut Vec<EvalScore>| -> f64 {
                for _ in 0..4 {
                    ev.eval_states_shared_goal(black_box(&states), &(), out);
                    black_box(out.as_slice());
                }
                let mut best = f64::INFINITY;
                for _ in 0..rounds {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        ev.eval_states_shared_goal(black_box(&states), &(), out);
                        black_box(out.as_slice());
                    }
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    if us < best {
                        best = us;
                    }
                }
                best
            };

            let teacher_us = bench(&pure_teacher, &mut out);
            let draft_us = bench(&pure_draft, &mut out);
            cascade_25.reset_stats();
            let cas25_us = bench(&cascade_25, &mut out);
            let snap25 = cascade_25.stats_snapshot();
            cascade_125.reset_stats();
            let cas125_us = bench(&cascade_125, &mut out);
            let snap125 = cascade_125.stats_snapshot();

            println!(
                "N={n:>2} B={b}: pure_192x3={teacher_us:7.1} us ({:5.1} us/leaf) | pure_96x2={draft_us:6.1} us ({:4.1} us/leaf) | \
                 cascade_25%(k=8)={cas25_us:6.1} us ({:.2}x, t_frac={:.3}) | cascade_12.5%(k=4)={cas125_us:6.1} us ({:.2}x, t_frac={:.3})",
                teacher_us / b as f64,
                draft_us / b as f64,
                teacher_us / cas25_us,
                snap25.teacher_fraction,
                teacher_us / cas125_us,
                snap125.teacher_fraction,
            );
        }
    }
}
