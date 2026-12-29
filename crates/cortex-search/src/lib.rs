//! Generic deterministic `BeamSearch`, Stochastic PUCT/MCTS (`decision -> chance -> decision`),
//! KataGo Playout Cap Randomization, and `HybridEvaluator`.

pub mod beam;
pub mod evaluators;
pub mod gumbel;
pub mod mcts;
pub mod reanalyse;

pub use beam::{BeamConfig, BeamScratch, BeamSearch, RootActionStat, SearchResult, SiblingSample};
pub use evaluators::{CpuNetEvaluator, HybridEvaluator};
pub use gumbel::{
    GumbelChanceResult, GumbelConfig, GumbelResult, GumbelSearch, mctx_completed_q, mctx_sigma,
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
}
