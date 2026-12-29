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

use std::collections::{BTreeMap, VecDeque};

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
    /// Optional domain slice identifier (`0` when unset) for regret-mined replay routing.
    pub slice_key: u64,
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
        self.observe_step_with_slice(step_idx, state, prior_logits, domain_urgency, 0);
    }

    /// Variant of [`Self::observe_step`] tagging the state with a domain `slice_key`.
    pub fn observe_step_with_slice(
        &mut self,
        step_idx: usize,
        state: S,
        prior_logits: &[f32],
        domain_urgency: f32,
        slice_key: u64,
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
            slice_key,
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

/// Default one-sided 95% normal quantile used for Wilson lower confidence bounds.
pub const DEFAULT_WILSON_Z: f64 = 1.645;

/// Plain snapshot entry for one tracked slice in [`SliceFailureTracker`].
///
/// Allows consumers to persist and restore regret-mining statistics without coupling
/// `cortex-search` to a serialization crate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SliceFailureEntry {
    pub slice_key: u64,
    pub episodes: u64,
    pub deaths: u64,
    pub failures: u64,
    pub total_regret: f64,
}

/// Aggregate failure and counterfactual regret statistics for a single domain `slice_key`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SliceStats {
    pub episodes: u64,
    pub deaths: u64,
    pub failures: u64,
    pub total_regret: f64,
}

impl SliceStats {
    #[inline]
    pub fn mean_regret(&self) -> f64 {
        if self.episodes == 0 {
            0.0
        } else {
            self.total_regret / self.episodes as f64
        }
    }

    #[inline]
    pub fn failure_rate(&self) -> f64 {
        if self.episodes == 0 {
            0.0
        } else {
            self.failures.min(self.episodes) as f64 / self.episodes as f64
        }
    }

    #[inline]
    pub fn death_rate(&self) -> f64 {
        if self.episodes == 0 {
            0.0
        } else {
            self.deaths.min(self.episodes) as f64 / self.episodes as f64
        }
    }

    /// Wilson score lower confidence bound for `failures / episodes` at quantile `z`.
    #[inline]
    pub fn wilson_failure_lcb(&self, z: f64) -> f64 {
        wilson_lcb(self.failures, self.episodes, z)
    }

    /// Wilson score lower confidence bound for `deaths / episodes` at quantile `z`.
    #[inline]
    pub fn wilson_death_lcb(&self, z: f64) -> f64 {
        wilson_lcb(self.deaths, self.episodes, z)
    }
}

#[inline]
fn wilson_lcb(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 || successes == 0 {
        return 0.0;
    }
    let n = trials as f64;
    let p = successes.min(trials) as f64 / n;
    let z = z.max(0.0);
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    ((center - margin) / denom).clamp(0.0, 1.0)
}

/// Tracks per-slice failures, deaths, and counterfactual regret across episodes,
/// ranking the worst slices via Wilson LCB × slice frequency for targeted replay mining.
#[derive(Debug, Clone)]
pub struct SliceFailureTracker {
    wilson_z: f64,
    total_episodes: u64,
    slices: BTreeMap<u64, SliceStats>,
}

impl Default for SliceFailureTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SliceFailureTracker {
    pub fn new() -> Self {
        Self::with_wilson_z(DEFAULT_WILSON_Z)
    }

    pub fn with_wilson_z(wilson_z: f64) -> Self {
        Self {
            wilson_z: wilson_z.max(0.0),
            total_episodes: 0,
            slices: BTreeMap::new(),
        }
    }

    /// Records a counterfactual episode outcome for `slice_key`.
    /// Regret is `max(0, best_outcome - played_outcome)`; positive regret or `had_death`
    /// counts as a failure event for Wilson LCB ranking.
    pub fn record_regret(
        &mut self,
        slice_key: u64,
        best_outcome: f64,
        played_outcome: f64,
        had_death: bool,
    ) {
        let regret = if best_outcome.is_finite() && played_outcome.is_finite() {
            (best_outcome - played_outcome).max(0.0)
        } else {
            0.0
        };
        self.record_episode(slice_key, had_death || regret > 0.0, had_death, regret);
    }

    /// Records an episode with explicit failure/death flags and non-negative regret.
    pub fn record_episode(
        &mut self,
        slice_key: u64,
        is_failure: bool,
        had_death: bool,
        regret: f64,
    ) {
        let clean_regret = if regret.is_finite() {
            regret.max(0.0)
        } else {
            0.0
        };
        self.total_episodes += 1;
        let entry = self.slices.entry(slice_key).or_default();
        entry.episodes += 1;
        if had_death {
            entry.deaths += 1;
        }
        if is_failure || had_death {
            entry.failures += 1;
        }
        entry.total_regret += clean_regret;
    }

    /// Merges statistics from another worker tracker into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.total_episodes += other.total_episodes;
        for (&slice_key, other_stats) in &other.slices {
            let entry = self.slices.entry(slice_key).or_default();
            entry.episodes += other_stats.episodes;
            entry.deaths += other_stats.deaths;
            entry.failures += other_stats.failures;
            entry.total_regret += other_stats.total_regret;
        }
    }

    #[inline]
    pub fn total_episodes(&self) -> u64 {
        self.total_episodes
    }

    #[inline]
    pub fn num_slices(&self) -> usize {
        self.slices.len()
    }

    #[inline]
    pub fn stats(&self, slice_key: u64) -> Option<SliceStats> {
        self.slices.get(&slice_key).copied()
    }

    /// Computes the Wilson-shrunk priority score (`frequency * (failure_lcb + death_lcb + shrunk_regret)`).
    pub fn slice_score(&self, slice_key: u64) -> f64 {
        let Some(stats) = self.slices.get(&slice_key) else {
            return 0.0;
        };
        self.score_stats(stats)
    }

    fn score_stats(&self, stats: &SliceStats) -> f64 {
        if self.total_episodes == 0 || stats.episodes == 0 {
            return 0.0;
        }
        let n = stats.episodes as f64;
        let freq = n / self.total_episodes as f64;
        let z = self.wilson_z;
        let failure_lcb = stats.wilson_failure_lcb(z);
        let death_lcb = stats.wilson_death_lcb(z);
        let shrink = n / (n + z * z);
        let regret_lcb = stats.mean_regret() * shrink;
        freq * (failure_lcb + death_lcb + regret_lcb)
    }

    /// Returns up to `top_k` slices with positive failure/regret priority, sorted
    /// deterministically by `(score desc, slice_key asc)`.
    pub fn worst_slices(&self, top_k: usize) -> Vec<(u64, SliceStats, f64)> {
        if top_k == 0 || self.total_episodes == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<(u64, SliceStats, f64)> = self
            .slices
            .iter()
            .filter_map(|(&slice_key, &stats)| {
                let score = self.score_stats(&stats);
                (score > 0.0).then_some((slice_key, stats, score))
            })
            .collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);
        ranked
    }

    /// Exports all tracked slices with `episodes > 0` in deterministic ascending `slice_key` order.
    pub fn snapshot(&self) -> Vec<SliceFailureEntry> {
        self.slices
            .iter()
            .filter_map(|(&slice_key, &st)| {
                (st.episodes > 0).then_some(SliceFailureEntry {
                    slice_key,
                    episodes: st.episodes,
                    deaths: st.deaths,
                    failures: st.failures,
                    total_regret: st.total_regret,
                })
            })
            .collect()
    }

    /// Replaces tracked slice statistics from a previously exported snapshot slice.
    ///
    /// Entries with `episodes == 0` are ignored; counts are clamped to invariants
    /// (`deaths <= failures <= episodes`) and non-finite/negative regrets are clamped to `0.0`.
    pub fn restore_from(&mut self, entries: &[SliceFailureEntry]) {
        self.slices.clear();
        self.total_episodes = 0;
        for e in entries {
            if e.episodes == 0 {
                continue;
            }
            let deaths = e.deaths.min(e.episodes);
            let failures = e.failures.max(deaths).min(e.episodes);
            let regret = if e.total_regret.is_finite() {
                e.total_regret.max(0.0)
            } else {
                0.0
            };
            self.total_episodes = self.total_episodes.saturating_add(e.episodes);
            let dst = self.slices.entry(e.slice_key).or_default();
            dst.episodes = dst.episodes.saturating_add(e.episodes);
            dst.deaths = dst.deaths.saturating_add(deaths);
            dst.failures = dst.failures.saturating_add(failures);
            dst.total_regret += regret;
        }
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
        // Step 1: highly ambiguous (equal top-2), tagged with explicit slice_key.
        col.observe_step_with_slice(1, "s1", &[1.0, 0.99, 0.0], 0.0, 77);
        // Step 2: moderate urgency.
        col.observe_step(2, "s2", &[5.0, 0.0, 0.0], 0.4);
        // Step 3: low ambiguity, right before failure.
        col.observe_step(3, "s3", &[6.0, 0.0, 0.0], 0.0);
        // Step 4: turning point immediately before death/failure.
        col.observe_step_with_slice(4, "s4", &[6.0, 0.0, 0.0], 0.1, 99);
        col.mark_failure_event();

        let picked = col.select_critical();
        assert_eq!(picked.len(), 3);
        // Turning point (step 4) and pre-failure (step 3) must rank above step 1; step 2 evicted by budget=3.
        assert_eq!(picked[0].step_idx, 4);
        assert_eq!(picked[0].slice_key, 99);
        assert_eq!(picked[1].step_idx, 3);
        assert_eq!(picked[1].slice_key, 0);
        assert_eq!(picked[2].step_idx, 1);
        assert_eq!(picked[2].slice_key, 77);
    }

    #[test]
    fn slice_failure_tracker_ranks_by_regret_times_frequency_with_wilson_shrinkage() {
        let mut tracker = SliceFailureTracker::new();

        // Slice 10: 1-sample fluke with high regret (should be damped by Wilson shrinkage + low frequency).
        tracker.record_regret(10, 50.0, 10.0, true);

        // Slice 20: frequent high-regret failure slice (20 eps, 16 failures, regret=15/ep).
        for i in 0..20 {
            if i < 16 {
                tracker.record_regret(20, 40.0, 25.0, i < 8);
            } else {
                tracker.record_regret(20, 40.0, 40.0, false);
            }
        }

        // Slice 30: same frequency as 20, lower regret and no deaths.
        for i in 0..20 {
            if i < 10 {
                tracker.record_regret(30, 12.0, 10.0, false);
            } else {
                tracker.record_regret(30, 12.0, 15.0, false); // played > best -> 0 regret
            }
        }

        // Slice 40: completely healthy slice (0 failures, 0 regret -> excluded from worst_slices).
        for _ in 0..15 {
            tracker.record_regret(40, 20.0, 20.0, false);
        }

        let worst = tracker.worst_slices(5);
        assert_eq!(worst.len(), 3, "healthy slice 40 must be excluded");
        assert_eq!(worst[0].0, 20, "frequent high-regret slice must rank #1");
        assert_eq!(worst[1].0, 30, "frequent moderate-regret slice must outrank 1-sample fluke");
        assert_eq!(worst[2].0, 10, "1-sample fluke must rank last");

        let s20 = tracker.stats(20).unwrap();
        assert_eq!(s20.episodes, 20);
        assert_eq!(s20.failures, 16);
        assert_eq!(s20.deaths, 8);
        assert!((s20.total_regret - 240.0).abs() < 1e-9);
        assert!(s20.wilson_failure_lcb(DEFAULT_WILSON_Z) > 0.6);

        // Verify merge aggregates accurately across workers.
        let mut worker2 = SliceFailureTracker::new();
        worker2.record_regret(30, 100.0, 0.0, true);
        tracker.merge(&worker2);
        assert_eq!(tracker.total_episodes(), 57);
        assert_eq!(tracker.stats(30).unwrap().episodes, 21);
        assert_eq!(tracker.stats(30).unwrap().deaths, 1);

        // Verify snapshot/restore roundtrip reproduces exact stats and ranking.
        let snap = tracker.snapshot();
        assert_eq!(snap.len(), 4);
        assert_eq!(snap[0].slice_key, 10);
        let mut restored = SliceFailureTracker::new();
        restored.record_regret(999, 50.0, 0.0, true); // stale entry must be cleared by restore_from
        restored.restore_from(&snap);
        assert_eq!(restored.total_episodes(), tracker.total_episodes());
        assert_eq!(restored.num_slices(), tracker.num_slices());
        assert_eq!(restored.stats(999), None);
        assert_eq!(restored.worst_slices(5), tracker.worst_slices(5));
        assert_eq!(restored.snapshot(), snap);

        // Verify invariant clamping on malformed restore entries.
        restored.restore_from(&[
            SliceFailureEntry {
                slice_key: 7,
                episodes: 5,
                deaths: 9,
                failures: 2,
                total_regret: f64::NAN,
            },
            SliceFailureEntry {
                slice_key: 8,
                episodes: 0,
                deaths: 1,
                failures: 1,
                total_regret: 10.0,
            },
        ]);
        assert_eq!(restored.total_episodes(), 5);
        assert_eq!(restored.num_slices(), 1);
        let s7 = restored.stats(7).unwrap();
        assert_eq!(s7.deaths, 5);
        assert_eq!(s7.failures, 5);
        assert_eq!(s7.total_regret, 0.0);
    }
}
