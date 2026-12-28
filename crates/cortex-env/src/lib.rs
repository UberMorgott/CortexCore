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

    fn legal_actions(&self) -> Vec<Self::Action>;

    /// Zero-allocation variant of `legal_actions` writing into a caller-owned buffer.
    /// Domains with hot search loops should override this to avoid per-node heap allocations.
    #[inline]
    fn legal_actions_into(&self, out: &mut Vec<Self::Action>) {
        out.clear();
        out.extend(self.legal_actions());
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

/// Optional extension trait for stochastic environments (e.g. PoE 2 crafting, dice games)
/// where applying an action branches into weighted chance outcomes `(next_state, prob)`.
pub trait ChanceEnv: Env {
    /// Returns `Some(outcomes)` when the chance outcome space is finite/tractable for exact
    /// probability-weighted backup, or `None` when huge so search uses sampled widening.
    fn enumerate_outcomes(&self, action: &Self::Action) -> Option<Vec<(Self, f32)>> {
        let out = self.chance_outcomes(action);
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    /// Convenience finite outcome distribution `(state, probability)` summing to ~1.0.
    /// Override either `chance_outcomes` or `enumerate_outcomes`.
    fn chance_outcomes(&self, _action: &Self::Action) -> Vec<(Self, f32)> {
        Vec::new()
    }

    /// Explicit immediate resource cost of taking `action` (e.g. orb/currency cost).
    /// Positive cost reduces net return (`expected_child_value - action_cost`). Defaults to `0.0`.
    #[inline]
    fn action_cost(&self, _action: &Self::Action) -> f32 {
        0.0
    }

    /// Samples one outcome using `rng`, falling back to `enumerate_outcomes` or `apply`.
    fn sample_outcome(
        &self,
        action: &Self::Action,
        rng: &mut SplitMix64,
    ) -> Result<Self, &'static str> {
        let Some(outcomes) = self.enumerate_outcomes(action) else {
            let mut next = self.clone();
            next.apply(action)?;
            return Ok(next);
        };
        let total: f32 = outcomes.iter().map(|(_, p)| p.max(0.0)).sum();
        if total <= 0.0 {
            return Ok(outcomes.into_iter().next().unwrap().0);
        }
        let mut draw = rng.next_f32() * total;
        let last_idx = outcomes.len() - 1;
        for (idx, (state, prob)) in outcomes.into_iter().enumerate() {
            draw -= prob.max(0.0);
            if draw <= 0.0 || idx == last_idx {
                return Ok(state);
            }
        }
        Err("chance outcome sampling failed")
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
}
