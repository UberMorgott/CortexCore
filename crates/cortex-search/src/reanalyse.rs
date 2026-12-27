//! Domain-agnostic Selective Critical-State Reanalyse (`ReanalyseConfig`, `CriticalCandidate`,
//! `ReanalyseCollector`).
//!
//! Runs cheap prior-only rollouts while collecting a small bounded set of high-leverage states:
//! 1. High prior ambiguity (`top1 - top2` softmax probability gap `<= prior_margin`).
//! 2. Elevated domain criticality/urgency (e.g. close combat, lethal risk, high-value craft step).
//! 3. Pre-failure / pre-death turning points captured from a rolling window immediately before
//!    an adverse event (`mark_failure_event`).
//!
//! At episode end (or checkpoint), `select_critical()` returns the top-`budget` states on which
//! to run deep `BeamSearch` / `StochasticMcts` policy & sibling-ranking reanalyse.

use std::collections::VecDeque;

/// Configuration for selective critical-state reanalyse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReanalyseConfig {
    /// Maximum critical states returned per episode (`0` disables collection).
    pub budget: usize,
    /// Softmax top-1 minus top-2 probability gap threshold below which a state is considered ambiguous.
    pub prior_margin: f32,
    /// Rolling window of recent states retained to boost on `mark_failure_event`.
    pub pre_failure_window: usize,
    /// Priority bonus added to states in the pre-failure window when `mark_failure_event` fires.
    pub pre_failure_boost: f32,
    /// Weight applied to caller-supplied `domain_urgency` (`>= 0.0`).
    pub domain_urgency_weight: f32,
}

impl Default for ReanalyseConfig {
    fn default() -> Self {
        Self {
            budget: 3,
            prior_margin: 0.15,
            pre_failure_window: 2,
            pre_failure_boost: 3.0,
            domain_urgency_weight: 1.0,
        }
    }
}

/// Softmax top-1 minus top-2 probability gap in `[0.0, 1.0]` (zero heap allocations).
///
/// Returns `1.0` when fewer than 2 actions exist (no ambiguity).
#[inline]
pub fn prior_top2_prob_gap(logits: &[f32]) -> f32 {
    if logits.len() < 2 {
        return 1.0;
    }
    let mut max1 = f32::NEG_INFINITY;
    let mut max2 = f32::NEG_INFINITY;
    for &l in logits {
        if l >= max1 {
            max2 = max1;
            max1 = l;
        } else if l > max2 {
            max2 = l;
        }
    }
    if !max1.is_finite() {
        return 0.0;
    }
    let sum_exp: f32 = logits
        .iter()
        .map(|&l| (l - max1).exp())
        .sum::<f32>()
        .max(1e-8);
    let p1 = 1.0 / sum_exp;
    let p2 = (max2 - max1).exp() / sum_exp;
    (p1 - p2).clamp(0.0, 1.0)
}

/// Candidate decision state ranked for deep search reanalyse.
#[derive(Debug, Clone)]
pub struct CriticalCandidate<S> {
    pub step_idx: usize,
    pub state: S,
    pub priority: f32,
    pub prior_gap: f32,
    pub domain_urgency: f32,
}

/// Bounded streaming collector selecting the highest-leverage states from a fast rollout.
#[derive(Debug, Clone)]
pub struct ReanalyseCollector<S> {
    cfg: ReanalyseConfig,
    cand_cap: usize,
    critical: Vec<CriticalCandidate<S>>,
    recent: VecDeque<CriticalCandidate<S>>,
    boosted: Vec<CriticalCandidate<S>>,
}

impl<S: Clone> ReanalyseCollector<S> {
    pub fn new(cfg: ReanalyseConfig) -> Self {
        let cand_cap = if cfg.budget == 0 {
            0
        } else {
            (cfg.budget * 2).max(4)
        };
        Self {
            cfg,
            cand_cap,
            critical: Vec::with_capacity(cand_cap),
            recent: VecDeque::with_capacity(cfg.pre_failure_window),
            boosted: Vec::new(),
        }
    }

    #[inline]
    pub fn config(&self) -> ReanalyseConfig {
        self.cfg
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.cfg.budget > 0
    }

    /// Observes a rollout decision state with its raw prior logits and optional domain urgency (`>= 0.0`).
    pub fn observe_step(
        &mut self,
        step_idx: usize,
        state: S,
        prior_logits: &[f32],
        domain_urgency: f32,
    ) {
        if self.cfg.budget == 0 || prior_logits.len() < 2 {
            return;
        }
        let gap = prior_top2_prob_gap(prior_logits);
        let ambiguous = prior_logits.len() >= 3 && gap <= self.cfg.prior_margin;
        let closeness = if ambiguous && self.cfg.prior_margin > 1e-6 {
            (1.0 - gap / self.cfg.prior_margin).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let urgency = domain_urgency.max(0.0);
        let priority = closeness + urgency * self.cfg.domain_urgency_weight;

        let cand = CriticalCandidate {
            step_idx,
            state,
            priority,
            prior_gap: gap,
            domain_urgency: urgency,
        };

        if self.cfg.pre_failure_window > 0 {
            if self.recent.len() >= self.cfg.pre_failure_window {
                self.recent.pop_front();
            }
            self.recent.push_back(cand.clone());
        }

        if priority > 0.0 {
            push_bounded(&mut self.critical, self.cand_cap, cand);
        }
    }

    /// Snapshots the current rolling window of recent states for pre-failure/pre-death priority boost.
    /// Safe to call on unit loss, HP cliff, craft brick, or episode defeat.
    pub fn mark_failure_event(&mut self) {
        if self.cfg.budget == 0 || self.recent.is_empty() {
            return;
        }
        self.boosted.extend(self.recent.iter().cloned());
    }

    /// Merges critical and pre-failure boosted candidates, returning the top-`budget` states
    /// sorted deterministically by `(priority desc, step_idx asc)`.
    pub fn select_critical(mut self) -> Vec<CriticalCandidate<S>> {
        if self.cfg.budget == 0 {
            return Vec::new();
        }
        let n_boost = self.boosted.len().max(1) as f32;
        for (idx, mut bc) in self.boosted.into_iter().enumerate() {
            // Later steps in the failure window sit closer to the turning point.
            let bonus = self.cfg.pre_failure_boost + (idx as f32) / n_boost;
            if let Some(existing) = self
                .critical
                .iter_mut()
                .find(|c| c.step_idx == bc.step_idx)
            {
                existing.priority += bonus;
            } else {
                bc.priority += bonus;
                self.critical.push(bc);
            }
        }
        self.critical.sort_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| a.step_idx.cmp(&b.step_idx))
        });
        self.critical.truncate(self.cfg.budget);
        self.critical
    }
}

fn push_bounded<S>(cands: &mut Vec<CriticalCandidate<S>>, cap: usize, cand: CriticalCandidate<S>) {
    if cap == 0 {
        return;
    }
    if cands.len() < cap {
        cands.push(cand);
        return;
    }
    if let Some((min_i, min_c)) = cands.iter().enumerate().min_by(|(_, a), (_, b)| {
        a.priority
            .total_cmp(&b.priority)
            .then_with(|| b.step_idx.cmp(&a.step_idx))
    }) && cand.priority > min_c.priority
    {
        cands[min_i] = cand;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_gap_bounds_and_monotonicity() {
        assert_eq!(prior_top2_prob_gap(&[]), 1.0);
        assert_eq!(prior_top2_prob_gap(&[2.5]), 1.0);
        assert!(prior_top2_prob_gap(&[1.0, 1.0, 1.0]).abs() < 1e-6);
        assert!(prior_top2_prob_gap(&[10.0, 0.0, 0.0]) > 0.99);
    }

    #[test]
    fn collector_prioritizes_ambiguous_urgent_and_pre_failure_states() {
        let cfg = ReanalyseConfig {
            budget: 3,
            prior_margin: 0.20,
            pre_failure_window: 2,
            pre_failure_boost: 3.0,
            domain_urgency_weight: 1.0,
        };
        let mut col = ReanalyseCollector::new(cfg);

        // Step 0: confident, low urgency -> ignored.
        col.observe_step(0, "s0", &[8.0, 0.0, 0.0], 0.0);
        // Step 1: highly ambiguous (equal top-2).
        col.observe_step(1, "s1", &[1.0, 0.99, 0.0], 0.0);
        // Step 2: moderate urgency.
        col.observe_step(2, "s2", &[5.0, 0.0, 0.0], 0.4);
        // Step 3: low ambiguity, right before failure.
        col.observe_step(3, "s3", &[6.0, 0.0, 0.0], 0.0);
        // Step 4: turning point immediately before death/failure.
        col.observe_step(4, "s4", &[6.0, 0.0, 0.0], 0.1);
        col.mark_failure_event();

        let picked = col.select_critical();
        assert_eq!(picked.len(), 3);
        // Turning point (step 4) and pre-failure (step 3) must rank above step 1; step 2 evicted by budget=3.
        assert_eq!(picked[0].step_idx, 4);
        assert_eq!(picked[1].step_idx, 3);
        assert_eq!(picked[2].step_idx, 1);
    }
}
