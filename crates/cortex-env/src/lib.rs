//! Domain-agnostic environment, feature encoding, evaluation, and PRNG traits for CortexCore.

pub mod memo;
pub mod parity;
pub mod rng;

use core::cmp::Ordering;
use serde::{Deserialize, Serialize};

pub use memo::{AtomicBitMemo, BoundedMemoCache, DEFAULT_MAX_MEMO_ENTRIES};
pub use parity::{
    CoverageTable, DedupMismatch, Fact, FactKind, FactValue, Mismatch, MismatchClass, ParityEnv,
    ParityReport, diff_facts,
};
pub use rng::SplitMix64;

/// Maximum inline auxiliary heads stored per `EvalScore` without heap allocation.
pub const MAX_AUX_HEADS: usize = 16;

/// Explicit tensor feature contract validated at checkpoint load time (`.cbin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureSchema {
    pub entity_dim: usize,
    pub action_dim: usize,
    pub goal_dim: usize,
    pub schema_hash: u64,
}

impl FeatureSchema {
    pub fn new(tag: &str, entity_dim: usize, action_dim: usize, goal_dim: usize) -> Self {
        Self {
            entity_dim,
            action_dim,
            goal_dim,
            schema_hash: fnv1a_schema_hash(tag, entity_dim, action_dim, goal_dim),
        }
    }
}

/// Stable 64-bit FNV-1a hash binding a domain's feature layout to checkpoints.
pub const fn fnv1a_schema_hash(
    tag: &str,
    entity_dim: usize,
    action_dim: usize,
    goal_dim: usize,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let bytes = tag.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    let dims = [entity_dim as u64, action_dim as u64, goal_dim as u64];
    let mut d = 0;
    while d < 3 {
        let mut v = dims[d];
        let mut b = 0;
        while b < 8 {
            h ^= v & 0xff;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            v >>= 8;
            b += 1;
        }
        d += 1;
    }
    h
}

/// Zero-allocation evaluation output returned by heuristic, neural, and hybrid evaluators.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EvalScore {
    /// Primary scalar value (e.g. `[-100, +100]` or domain scale).
    pub value: f32,
    /// Primary ranking score used by search (defaults to `value` if not customized).
    pub priority: f32,
    /// Optional bounded `[0, 1]` auxiliary predictions (probabilities / scalar metrics).
    pub aux: [f32; MAX_AUX_HEADS],
    /// Number of active auxiliary entries in `aux[..aux_len]`.
    pub aux_len: u8,
}

impl Default for EvalScore {
    fn default() -> Self {
        Self::scalar(0.0)
    }
}

impl EvalScore {
    #[inline]
    pub const fn scalar(value: f32) -> Self {
        Self {
            value,
            priority: value,
            aux: [0.0; MAX_AUX_HEADS],
            aux_len: 0,
        }
    }

    #[inline]
    pub fn with_aux(value: f32, priority: f32, aux_slice: &[f32]) -> Self {
        let mut aux = [0.0f32; MAX_AUX_HEADS];
        let len = aux_slice.len().min(MAX_AUX_HEADS);
        aux[..len].copy_from_slice(&aux_slice[..len]);
        Self {
            value,
            priority,
            aux,
            aux_len: len as u8,
        }
    }

    #[inline]
    pub fn aux_slice(&self) -> &[f32] {
        &self.aux[..self.aux_len as usize]
    }

    /// Strict deterministic total-order comparison (`priority`, then `value`).
    #[inline]
    pub fn cmp_priority(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| self.value.total_cmp(&other.value))
    }

    /// Linear blend `(1 - w) * self + w * other`.
    #[inline]
    pub fn blend(self, other: Self, w: f32) -> Self {
        let w = w.clamp(0.0, 1.0);
        let hw = 1.0 - w;
        let len = self.aux_len.max(other.aux_len) as usize;
        let mut aux = [0.0f32; MAX_AUX_HEADS];
        for i in 0..len {
            aux[i] = hw * self.aux[i] + w * other.aux[i];
        }
        Self {
            value: hw * self.value + w * other.value,
            priority: hw * self.priority + w * other.priority,
            aux,
            aux_len: len as u8,
        }
    }
}

/// Terminal episode outcomes consumed by TD(λ), ReST filtering, and replay bucketing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TerminalMetrics {
    /// Normalized terminal return in `[-1.0, 1.0]` for HL-Gauss / TD(λ).
    pub value: f32,
    /// Domain composite score (e.g. `0..100`) used for Champion Gating & ReST filtering.
    pub score: f32,
    /// Optional per-head auxiliary targets in `[0.0, 1.0]`.
    pub aux_targets: Vec<f32>,
    /// Applicability masks (`1.0` active, `0.0` masked out) matching `aux_targets`.
    pub aux_masks: Vec<f32>,
    pub is_win: bool,
    /// Marks rare high-impact failures (e.g. avoidable unit death / craft brick) for catastrophe replay.
    pub is_catastrophe: bool,
    /// Stratified replay bucket index (`0..num_buckets`).
    pub bucket: usize,
}

/// Core domain-agnostic environment contract (deterministic or stochastic).
pub trait Env: Clone + Send + Sync {
    type Action: Clone + PartialEq + Send + Sync;
    type Goal: Clone + Send + Sync;

    /// Primary zero-allocation legal action generator writing into caller-owned `out`.
    /// Domains should override this to avoid per-node heap allocations in hot search loops.
    #[inline]
    fn legal_actions_into(&self, out: &mut Vec<Self::Action>) {
        out.clear();
        out.extend(self.legal_actions());
    }

    /// Convenience allocating wrapper delegating to `legal_actions_into` (or overridden by legacy envs).
    #[inline]
    fn legal_actions(&self) -> Vec<Self::Action> {
        let mut out = Vec::new();
        self.legal_actions_into(&mut out);
        out
    }

    fn apply(&mut self, action: &Self::Action) -> Result<(), &'static str>;
    fn is_terminal(&self) -> bool;
    fn terminal_metrics(&self) -> TerminalMetrics;
    fn state_hash(&self) -> u64;
    fn default_goal(&self) -> Self::Goal;

    /// Optional hook: marks lifesaving/critical actions preserved in `BeamSearch` safety slots.
    #[inline]
    fn is_safety_action(&self, _action: &Self::Action) -> bool {
        false
    }

    /// Optional hook: actor/unit group key for per-actor root diversity quotas in `BeamSearch`.
    #[inline]
    fn action_group_key(&self, _action: &Self::Action) -> Option<u32> {
        None
    }

    /// Optional hook: stratified replay bucket index (`0..num_buckets`).
    #[inline]
    fn outcome_bucket(&self) -> usize {
        0
    }
}

/// Optional extension trait for environments supporting in-place reversible moves
/// for allocation-free tree search (`apply_reversible` / `undo`).
pub trait ReversibleEnv: Env {
    type Undo;

    fn apply_reversible(&mut self, action: &Self::Action) -> Self::Undo;
    fn undo(&mut self, undo: Self::Undo);
}

/// Batch terminal state scorer for external/GPU evaluators (e.g., `.kkrieger`-style render scoring).
pub trait BatchTerminalScorer<E: Env> {
    fn score_batch(&self, states: &[E], out: &mut [f32]);
}

/// Outcome enumeration mode reported by [`ChanceEnv::outcomes_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutcomeMode {
    /// Complete finite outcome distribution written into `out`; search performs exact weighted backup.
    Exact,
    /// Large/intractable outcome space; search samples via [`ChanceEnv::sample_outcome`].
    Sampled,
}

/// Zero-allocation extension trait for stochastic environments (e.g. PoE crafting, dice games)
/// where applying an action branches into weighted chance outcomes applied in-place.
pub trait ChanceEnv: Env {
    /// Lightweight copyable outcome token identifying a chance branch.
    type Outcome: Copy + Eq + std::hash::Hash;

    /// Streams finite `(outcome, prob)` pairs into caller-owned `out` and returns `OutcomeMode::Exact`,
    /// or clears `out` and returns `OutcomeMode::Sampled` when the outcome space is too large to enumerate.
    fn outcomes_into(
        &self,
        action: &Self::Action,
        out: &mut Vec<(Self::Outcome, f32)>,
    ) -> OutcomeMode;

    /// Draws one chance outcome for `action` advancing caller-owned PRNG state `rng`.
    fn sample_outcome(&self, action: &Self::Action, rng: &mut u64) -> Self::Outcome;

    /// Applies `(action, outcome)` in place without allocating a new state.
    fn apply_outcome(&mut self, action: &Self::Action, outcome: Self::Outcome);

    /// Explicit immediate resource cost of taking `action` (e.g. orb/currency cost).
    /// Positive cost reduces net return (`expected_child_value - action_cost`). Defaults to `0.0`.
    #[inline]
    fn action_cost(&self, _action: &Self::Action) -> f32 {
        0.0
    }
}

/// Encodes domain states and candidate actions into flat `f32` entity/action/goal tensors.
///
/// Convention: place a `GlobalSummary` token at entity index `0` so Cross-Attention queries
/// and Soft-MoE residuals always observe macro state deltas.
pub trait FeatureEncoder<E: Env>: Send + Sync {
    fn schema(&self) -> FeatureSchema;

    /// Appends `[num_entities * entity_dim]` floats to `entities_out` (cleared first)
    /// and `[goal_dim]` floats to `goal_out` (cleared first). Returns `num_entities >= 1`.
    fn encode_state(
        &self,
        state: &E,
        goal: &E::Goal,
        entities_out: &mut Vec<f32>,
        goal_out: &mut Vec<f32>,
    ) -> usize;

    /// Writes `[actions.len() * action_dim]` floats to `actions_out` (cleared first).
    fn encode_actions(&self, state: &E, actions: &[E::Action], actions_out: &mut Vec<f32>);

    /// Optional compact hash of `goal` for trunk caching (default FNV-1a over `goal_out` floats).
    fn goal_hash(&self, goal_floats: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &v in goal_floats {
            let bits = v.to_bits() as u64;
            h ^= bits;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    /// Optional fast pre-encode hash of `(state, goal)` allowing `CpuNetEvaluator` to check the
    /// trunk cache before running full `encode_state`. Must change whenever encoded `goal_out`
    /// floats would change; returning `None` falls back to `encode_state` + `goal_hash`.
    #[inline]
    fn preencode_goal_hash(&self, _state: &E, _goal: &E::Goal) -> Option<u64> {
        None
    }
}

/// Unified value + action-prior evaluator implemented by heuristics, `CpuNet`, and hybrids.
pub trait Evaluator<E: Env>: Send + Sync {
    fn eval_state(&self, state: &E, goal: &E::Goal) -> EvalScore;

    fn eval_states_batch(&self, states: &[E], goals: &[E::Goal], out: &mut Vec<EvalScore>) {
        out.clear();
        out.reserve(states.len());
        for (s, g) in states.iter().zip(goals.iter()) {
            out.push(self.eval_state(s, g));
        }
    }

    /// Evaluates a slice of states sharing a single `goal` without per-state `goal.clone()`.
    fn eval_states_shared_goal(&self, states: &[E], goal: &E::Goal, out: &mut Vec<EvalScore>) {
        out.clear();
        out.reserve(states.len());
        for s in states {
            out.push(self.eval_state(s, goal));
        }
    }

    fn prior_actions(
        &self,
        state: &E,
        actions: &[E::Action],
        goal: &E::Goal,
        out: &mut Vec<f32>,
    );
}

/// Domain heuristic oracle providing fast value + single-action prior scoring.
pub trait HeuristicEvaluator<E: Env>: Evaluator<E> {
    fn prior_action(&self, state: &E, action: &E::Action, goal: &E::Goal) -> f32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_hash_changes_with_dims_and_tag() {
        let a = FeatureSchema::new("grid", 16, 8, 4);
        let b = FeatureSchema::new("grid", 16, 8, 4);
        let c = FeatureSchema::new("grid", 17, 8, 4);
        let d = FeatureSchema::new("poe2", 16, 8, 4);
        assert_eq!(a.schema_hash, b.schema_hash);
        assert_ne!(a.schema_hash, c.schema_hash);
        assert_ne!(a.schema_hash, d.schema_hash);
    }

    #[test]
    fn eval_score_blend_and_ordering() {
        let h = EvalScore::with_aux(20.0, 0.4, &[0.2, 0.8]);
        let nn = EvalScore::with_aux(60.0, 0.8, &[0.6, 0.4]);
        let mid = h.blend(nn, 0.25);
        assert!((mid.value - 30.0).abs() < 1e-6);
        assert!((mid.priority - 0.5).abs() < 1e-6);
        assert!((mid.aux[0] - 0.3).abs() < 1e-6);
        assert!((mid.aux[1] - 0.7).abs() < 1e-6);
        assert_eq!(nn.cmp_priority(&h), Ordering::Greater);
    }

    #[derive(Clone)]
    struct TinyRevEnv(i32);

    impl Env for TinyRevEnv {
        type Action = i32;
        type Goal = ();

        fn legal_actions_into(&self, out: &mut Vec<i32>) {
            out.clear();
            out.push(1);
            out.push(-1);
        }

        fn apply(&mut self, action: &i32) -> Result<(), &'static str> {
            self.0 += *action;
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.0.abs() >= 3
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics {
                value: self.0 as f32,
                ..Default::default()
            }
        }

        fn state_hash(&self) -> u64 {
            self.0 as u64
        }

        fn default_goal(&self) {}
    }

    impl ReversibleEnv for TinyRevEnv {
        type Undo = i32;

        fn apply_reversible(&mut self, action: &i32) -> i32 {
            let prev = self.0;
            self.0 += *action;
            prev
        }

        fn undo(&mut self, undo: i32) {
            self.0 = undo;
        }
    }

    struct LinearScorer;
    impl BatchTerminalScorer<TinyRevEnv> for LinearScorer {
        fn score_batch(&self, states: &[TinyRevEnv], out: &mut [f32]) {
            for (s, o) in states.iter().zip(out.iter_mut()) {
                *o = s.0 as f32 * 2.5;
            }
        }
    }

    #[test]
    fn reversible_env_and_batch_terminal_scorer_work() {
        let mut e = TinyRevEnv(1);
        assert_eq!(e.legal_actions(), vec![1, -1]);
        let u = e.apply_reversible(&1);
        assert_eq!(e.0, 2);
        e.undo(u);
        assert_eq!(e.0, 1);

        let batch = [TinyRevEnv(2), TinyRevEnv(-4)];
        let mut scores = [0.0f32; 2];
        LinearScorer.score_batch(&batch, &mut scores);
        assert_eq!(scores, [5.0, -10.0]);
    }
}
