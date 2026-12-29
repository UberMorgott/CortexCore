//! Domain-agnostic Sim-to-Real parity oracle (`ParityEnv`, `Fact`, `diff_facts`,
//! `CoverageTable`, and `ParityReport`).
//!
//! Compares simulator-predicted facts against live/real observations using typed comparison
//! semantics (`Exact`, `Set`, `BoundedMax`, `Sampled`), deduplicates recurring root causes,
//! and gates rollout promotion on zero mismatches plus minimum `(action_kind, slice_key)` coverage.

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

use crate::Env;

/// Comparison semantics for a single extracted state/transition fact.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FactKind {
    /// Deterministic value that must match exactly (or within `float_tol` for floats).
    Exact = 0,
    /// Order-independent set represented by a canonical hash or cardinality.
    Set = 1,
    /// Upper bound for a stochastic quantity; triggers an immediate `Stochastic` mismatch
    /// when `observed > predicted + |predicted| * max_bound_slack + 1e-6`.
    BoundedMax = 2,
    /// Single-step stochastic sample deferred to aggregate distribution checks.
    Sampled = 3,
}

/// Compact typed value stored inside a [`Fact`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FactValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Hash(u64),
}

impl FactValue {
    #[inline]
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(v as f64),
            Self::Float(v) => Some(v),
            Self::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
            Self::Hash(_) => None,
        }
    }
}

impl From<i64> for FactValue {
    #[inline]
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<f64> for FactValue {
    #[inline]
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<bool> for FactValue {
    #[inline]
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl fmt::Display for FactValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Hash(h) => write!(f, "0x{h:016x}"),
        }
    }
}

/// Single observable fact emitted by a [`ParityEnv`] or real-world adapter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Fact {
    pub entity: u32,
    pub field: &'static str,
    pub kind: FactKind,
    pub value: FactValue,
}

impl Fact {
    #[inline]
    pub fn new(
        entity: u32,
        field: &'static str,
        kind: FactKind,
        value: impl Into<FactValue>,
    ) -> Self {
        Self {
            entity,
            field,
            kind,
            value: value.into(),
        }
    }

    #[inline]
    pub fn exact(entity: u32, field: &'static str, value: impl Into<FactValue>) -> Self {
        Self::new(entity, field, FactKind::Exact, value)
    }

    #[inline]
    pub fn set_hash(entity: u32, field: &'static str, hash: u64) -> Self {
        Self::new(entity, field, FactKind::Set, FactValue::Hash(hash))
    }

    #[inline]
    pub fn bounded_max(entity: u32, field: &'static str, bound: f64) -> Self {
        Self::new(entity, field, FactKind::BoundedMax, FactValue::Float(bound))
    }

    #[inline]
    pub fn sampled(entity: u32, field: &'static str, value: impl Into<FactValue>) -> Self {
        Self::new(entity, field, FactKind::Sampled, value)
    }
}

/// Root-cause category for a sim-to-real parity discrepancy.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MismatchClass {
    /// Snapshot serialization / schema / missing-fact defect.
    Export = 0,
    /// Action legality differs between simulator and live environment.
    Legality = 1,
    /// Action failed to execute or targeted a different entity/slot in live execution.
    Execution = 2,
    /// Post-action deterministic state or set differs between simulator and live environment.
    Transition = 3,
    /// Stochastic bound violated (e.g. observed damage exceeded simulator max bound).
    Stochastic = 4,
}

impl fmt::Display for MismatchClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Export => "Export",
            Self::Legality => "Legality",
            Self::Execution => "Execution",
            Self::Transition => "Transition",
            Self::Stochastic => "Stochastic",
        };
        f.write_str(label)
    }
}

/// Concrete parity discrepancy produced by [`diff_facts`] or domain legality/execution checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mismatch {
    pub class: MismatchClass,
    pub entity: u32,
    pub field: String,
    pub action_kind: String,
    pub cause: String,
    pub predicted: String,
    pub observed: String,
}

impl Mismatch {
    /// Deduplication key collapsing repeated instances of the same root cause across entities.
    #[inline]
    pub fn dedup_key(&self) -> (MismatchClass, &str, &str, &str) {
        (
            self.class,
            self.field.as_str(),
            self.action_kind.as_str(),
            self.cause.as_str(),
        )
    }
}

/// Extension of [`Env`] supporting snapshot loading, fact extraction, and slice bucketing
/// for sim-to-real parity verification and regret mining.
pub trait ParityEnv: Env {
    type Snapshot;

    fn load_snapshot(snap: &Self::Snapshot) -> Result<Self, String>;
    fn extract_facts(&self, out: &mut Vec<Fact>);
    fn slice_key(&self) -> u64;
}

/// Compares simulator-predicted facts against observed real facts for `action_kind`.
///
/// - `FactKind::Exact`: flags `Transition` if values differ beyond `float_tol`.
/// - `FactKind::BoundedMax`: flags `Stochastic` immediately if
///   `observed > predicted + |predicted| * max_bound_slack + 1e-6`.
/// - `FactKind::Set`: flags `Transition` if hashes or counts differ.
/// - `FactKind::Sampled`: skipped for single-step diffing.
pub fn diff_facts(
    action_kind: &str,
    predicted: &[Fact],
    observed: &[Fact],
    float_tol: f64,
    max_bound_slack: f64,
) -> Vec<Mismatch> {
    let float_tol = float_tol.max(0.0);
    let slack = max_bound_slack.max(0.0);

    let mut obs_index: HashMap<(u32, &'static str), usize> = HashMap::with_capacity(observed.len());
    for (idx, fact) in observed.iter().enumerate() {
        obs_index.insert((fact.entity, fact.field), idx);
    }

    let mut matched_obs = vec![false; observed.len()];
    let mut mismatches = Vec::new();

    for pred in predicted {
        let Some(&obs_idx) = obs_index.get(&(pred.entity, pred.field)) else {
            mismatches.push(Mismatch {
                class: MismatchClass::Export,
                entity: pred.entity,
                field: pred.field.to_string(),
                action_kind: action_kind.to_string(),
                cause: "missing_in_observed".to_string(),
                predicted: pred.value.to_string(),
                observed: "<missing>".to_string(),
            });
            continue;
        };
        matched_obs[obs_idx] = true;
        let obs = &observed[obs_idx];

        if pred.kind != obs.kind {
            mismatches.push(Mismatch {
                class: MismatchClass::Export,
                entity: pred.entity,
                field: pred.field.to_string(),
                action_kind: action_kind.to_string(),
                cause: "kind_mismatch".to_string(),
                predicted: format!("{:?}({})", pred.kind, pred.value),
                observed: format!("{:?}({})", obs.kind, obs.value),
            });
            continue;
        }

        match pred.kind {
            FactKind::Exact => {
                if let Some((class, cause)) = compare_exact(pred.value, obs.value, float_tol) {
                    mismatches.push(Mismatch {
                        class,
                        entity: pred.entity,
                        field: pred.field.to_string(),
                        action_kind: action_kind.to_string(),
                        cause: cause.to_string(),
                        predicted: pred.value.to_string(),
                        observed: obs.value.to_string(),
                    });
                }
            }
            FactKind::BoundedMax => match (pred.value.as_f64(), obs.value.as_f64()) {
                (Some(p), Some(o)) if p.is_finite() && o.is_finite() => {
                    let limit = p + p.abs() * slack + 1e-6;
                    if o > limit {
                        mismatches.push(Mismatch {
                            class: MismatchClass::Stochastic,
                            entity: pred.entity,
                            field: pred.field.to_string(),
                            action_kind: action_kind.to_string(),
                            cause: "bound_exceeded".to_string(),
                            predicted: format!("{p} (limit {limit:.4})"),
                            observed: o.to_string(),
                        });
                    }
                }
                _ => {
                    mismatches.push(Mismatch {
                        class: MismatchClass::Export,
                        entity: pred.entity,
                        field: pred.field.to_string(),
                        action_kind: action_kind.to_string(),
                        cause: "non_numeric_bound".to_string(),
                        predicted: pred.value.to_string(),
                        observed: obs.value.to_string(),
                    });
                }
            },
            FactKind::Set => {
                if let Some((class, cause)) = compare_set(pred.value, obs.value) {
                    mismatches.push(Mismatch {
                        class,
                        entity: pred.entity,
                        field: pred.field.to_string(),
                        action_kind: action_kind.to_string(),
                        cause: cause.to_string(),
                        predicted: pred.value.to_string(),
                        observed: obs.value.to_string(),
                    });
                }
            }
            FactKind::Sampled => {}
        }
    }

    for (idx, obs) in observed.iter().enumerate() {
        if !matched_obs[idx] {
            mismatches.push(Mismatch {
                class: MismatchClass::Export,
                entity: obs.entity,
                field: obs.field.to_string(),
                action_kind: action_kind.to_string(),
                cause: "missing_in_predicted".to_string(),
                predicted: "<missing>".to_string(),
                observed: obs.value.to_string(),
            });
        }
    }

    mismatches
}

fn compare_exact(
    pred: FactValue,
    obs: FactValue,
    float_tol: f64,
) -> Option<(MismatchClass, &'static str)> {
    match (pred, obs) {
        (FactValue::Int(p), FactValue::Int(o)) => {
            (p != o).then_some((MismatchClass::Transition, "exact_mismatch"))
        }
        (FactValue::Bool(p), FactValue::Bool(o)) => {
            (p != o).then_some((MismatchClass::Transition, "exact_mismatch"))
        }
        (FactValue::Hash(p), FactValue::Hash(o)) => {
            (p != o).then_some((MismatchClass::Transition, "exact_mismatch"))
        }
        (FactValue::Float(p), FactValue::Float(o)) => {
            let eq = p == o || (p.is_finite() && o.is_finite() && (p - o).abs() <= float_tol);
            (!eq).then_some((MismatchClass::Transition, "exact_mismatch"))
        }
        (FactValue::Int(p), FactValue::Float(o)) => {
            let eq = o.is_finite() && ((p as f64) - o).abs() <= float_tol;
            (!eq).then_some((MismatchClass::Transition, "exact_mismatch"))
        }
        (FactValue::Float(p), FactValue::Int(o)) => {
            let eq = p.is_finite() && (p - (o as f64)).abs() <= float_tol;
            (!eq).then_some((MismatchClass::Transition, "exact_mismatch"))
        }
        _ => Some((MismatchClass::Export, "value_type_mismatch")),
    }
}

fn compare_set(pred: FactValue, obs: FactValue) -> Option<(MismatchClass, &'static str)> {
    match (pred, obs) {
        (FactValue::Hash(p), FactValue::Hash(o)) => {
            (p != o).then_some((MismatchClass::Transition, "set_mismatch"))
        }
        (FactValue::Int(p), FactValue::Int(o)) => {
            (p != o).then_some((MismatchClass::Transition, "set_count_mismatch"))
        }
        _ => Some((MismatchClass::Export, "value_type_mismatch")),
    }
}

/// Tracks parity observation hit counts across `(action_kind, slice_key)` cells.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageTable {
    cells: BTreeMap<String, BTreeMap<u64, u64>>,
}

impl CoverageTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-registers an expected `(action_kind, slice_key)` cell with `0` hits if absent.
    pub fn register_cell(&mut self, action_kind: impl Into<String>, slice_key: u64) {
        self.cells
            .entry(action_kind.into())
            .or_default()
            .entry(slice_key)
            .or_insert(0);
    }

    /// Increments the hit count for `(action_kind, slice_key)` by 1.
    pub fn record(&mut self, action_kind: &str, slice_key: u64) {
        if let Some(slices) = self.cells.get_mut(action_kind) {
            *slices.entry(slice_key).or_insert(0) += 1;
        } else {
            let mut slices = BTreeMap::new();
            slices.insert(slice_key, 1);
            self.cells.insert(action_kind.to_string(), slices);
        }
    }

    pub fn hits(&self, action_kind: &str, slice_key: u64) -> u64 {
        self.cells
            .get(action_kind)
            .and_then(|slices| slices.get(&slice_key))
            .copied()
            .unwrap_or(0)
    }

    pub fn num_cells(&self) -> usize {
        self.cells.values().map(BTreeMap::len).sum()
    }

    pub fn total_hits(&self) -> u64 {
        self.cells
            .values()
            .flat_map(BTreeMap::values)
            .copied()
            .sum()
    }

    /// Returns all cells whose hit count is strictly below `min_cell_hits`.
    pub fn under_covered(&self, min_cell_hits: u64) -> Vec<(&str, u64, u64)> {
        let mut out = Vec::new();
        for (action_kind, slices) in &self.cells {
            for (&slice_key, &hits) in slices {
                if hits < min_cell_hits {
                    out.push((action_kind.as_str(), slice_key, hits));
                }
            }
        }
        out
    }

    /// Returns `true` iff at least one cell is tracked (when `min_cell_hits > 0`) and
    /// every tracked cell has `>= min_cell_hits` hits.
    pub fn passes_gate(&self, min_cell_hits: u64) -> bool {
        if min_cell_hits == 0 {
            return true;
        }
        let mut any = false;
        for slices in self.cells.values() {
            for &hits in slices.values() {
                any = true;
                if hits < min_cell_hits {
                    return false;
                }
            }
        }
        any
    }
}

/// Deduplicated mismatch record keeping the first concrete example plus total occurrences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupMismatch {
    pub example: Mismatch,
    pub count: u64,
}

/// Aggregated sim-to-real parity report with root-cause deduplication and coverage gating.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityReport {
    pub coverage: CoverageTable,
    entries: BTreeMap<(MismatchClass, String, String, String), DedupMismatch>,
    total_steps: u64,
    total_mismatches: u64,
}

impl ParityReport {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a checked parity step in `coverage` and deduplicates any mismatches found.
    pub fn record_step(
        &mut self,
        action_kind: &str,
        slice_key: u64,
        mismatches: impl IntoIterator<Item = Mismatch>,
    ) {
        self.total_steps += 1;
        self.coverage.record(action_kind, slice_key);
        self.record_mismatches(mismatches);
    }

    /// Deduplicates `mismatches` by [`Mismatch::dedup_key`] without modifying step coverage.
    pub fn record_mismatches(&mut self, mismatches: impl IntoIterator<Item = Mismatch>) {
        for m in mismatches {
            self.total_mismatches += 1;
            let key = (
                m.class,
                m.field.clone(),
                m.action_kind.clone(),
                m.cause.clone(),
            );
            self.entries
                .entry(key)
                .and_modify(|e| e.count += 1)
                .or_insert(DedupMismatch {
                    example: m,
                    count: 1,
                });
        }
    }

    #[inline]
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    #[inline]
    pub fn total_mismatches(&self) -> u64 {
        self.total_mismatches
    }

    #[inline]
    pub fn unique_mismatches(&self) -> usize {
        self.entries.len()
    }

    pub fn mismatches(&self) -> impl Iterator<Item = &DedupMismatch> {
        self.entries.values()
    }

    pub fn count_by_class(&self, class: MismatchClass) -> u64 {
        self.entries
            .values()
            .filter(|e| e.example.class == class)
            .map(|e| e.count)
            .sum()
    }

    /// Gate passes iff zero mismatches occurred and coverage meets `min_cell_hits`.
    pub fn passes_gate(&self, min_cell_hits: u64) -> bool {
        self.total_mismatches == 0 && self.coverage.passes_gate(min_cell_hits)
    }

    /// Formats a concise multi-line summary of parity status, coverage, and top root causes.
    pub fn summary(&self, min_cell_hits: u64) -> String {
        let gate = if self.passes_gate(min_cell_hits) {
            "PASS"
        } else {
            "FAIL"
        };
        let under = self.coverage.under_covered(min_cell_hits).len();
        let mut out = String::new();
        let _ = writeln!(
            out,
            "ParityReport [{gate}]: steps={} cells={} hits={} under_covered(min={min_cell_hits})={} mismatches={} (unique={})",
            self.total_steps,
            self.coverage.num_cells(),
            self.coverage.total_hits(),
            under,
            self.total_mismatches,
            self.unique_mismatches(),
        );
        if self.total_mismatches > 0 {
            let classes = [
                MismatchClass::Export,
                MismatchClass::Legality,
                MismatchClass::Execution,
                MismatchClass::Transition,
                MismatchClass::Stochastic,
            ];
            let _ = write!(out, "  by_class:");
            for class in classes {
                let c = self.count_by_class(class);
                if c > 0 {
                    let _ = write!(out, " {class}={c}");
                }
            }
            let _ = writeln!(out);

            let mut ranked: Vec<&DedupMismatch> = self.entries.values().collect();
            ranked.sort_by_key(|a| std::cmp::Reverse(a.count));
            for entry in ranked.into_iter().take(10) {
                let ex = &entry.example;
                let _ = writeln!(
                    out,
                    "  - [{} x{}] action={} field={} cause={} (e.g. entity={} pred={} obs={})",
                    ex.class,
                    entry.count,
                    ex.action_kind,
                    ex.field,
                    ex.cause,
                    ex.entity,
                    ex.predicted,
                    ex.observed,
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_facts_exact_set_and_sampled_semantics() {
        let pred = vec![
            Fact::exact(1, "hp", 100i64),
            Fact::exact(1, "ap", 2.5f64),
            Fact::exact(1, "alive", true),
            Fact::set_hash(0, "visible_enemies", 0xdead_beef),
            Fact::sampled(1, "hit_roll", 0.42f64),
        ];
        let obs_ok = vec![
            Fact::exact(1, "hp", 100i64),
            Fact::exact(1, "ap", 2.5005f64),
            Fact::exact(1, "alive", true),
            Fact::set_hash(0, "visible_enemies", 0xdead_beef),
            Fact::sampled(1, "hit_roll", 0.99f64),
        ];
        assert!(diff_facts("move", &pred, &obs_ok, 1e-3, 0.05).is_empty());

        let obs_bad = vec![
            Fact::exact(1, "hp", 85i64),
            Fact::exact(1, "ap", 2.0f64),
            Fact::exact(1, "alive", true),
            Fact::set_hash(0, "visible_enemies", 0x1111_2222),
            Fact::sampled(1, "hit_roll", 0.01f64),
        ];
        let mm = diff_facts("shoot", &pred, &obs_bad, 1e-3, 0.05);
        assert_eq!(mm.len(), 3);
        assert!(mm.iter().all(|m| m.class == MismatchClass::Transition));
        assert!(mm.iter().any(|m| m.field == "hp" && m.cause == "exact_mismatch"));
        assert!(mm.iter().any(|m| m.field == "ap" && m.cause == "exact_mismatch"));
        assert!(mm.iter().any(|m| m.field == "visible_enemies" && m.cause == "set_mismatch"));
    }

    #[test]
    fn diff_facts_bounded_max_catches_overflow_on_first_hit() {
        let pred = vec![Fact::bounded_max(7, "damage_dealt", 12.0)];

        // Within predicted bound (including slack): no mismatch.
        let obs_within = vec![Fact::bounded_max(7, "damage_dealt", 12.0)];
        assert!(diff_facts("shoot", &pred, &obs_within, 1e-4, 0.05).is_empty());

        let obs_below = vec![Fact::bounded_max(7, "damage_dealt", 4.0)];
        assert!(diff_facts("shoot", &pred, &obs_below, 1e-4, 0.05).is_empty());

        // Real damage 160 > sim max 12 -> instant Stochastic mismatch on first hit.
        let obs_overflow = vec![Fact::bounded_max(7, "damage_dealt", 160.0)];
        let mm = diff_facts("shoot", &pred, &obs_overflow, 1e-4, 0.05);
        assert_eq!(mm.len(), 1);
        assert_eq!(mm[0].class, MismatchClass::Stochastic);
        assert_eq!(mm[0].cause, "bound_exceeded");
        assert_eq!(mm[0].entity, 7);
        assert_eq!(mm[0].field, "damage_dealt");
    }

    #[test]
    fn diff_facts_detects_missing_and_extra_export_facts() {
        let pred = vec![Fact::exact(1, "hp", 100i64), Fact::exact(2, "hp", 50i64)];
        let obs = vec![Fact::exact(1, "hp", 100i64), Fact::exact(3, "hp", 40i64)];
        let mm = diff_facts("end_turn", &pred, &obs, 1e-4, 0.0);
        assert_eq!(mm.len(), 2);
        assert_eq!(mm[0].class, MismatchClass::Export);
        assert_eq!(mm[0].cause, "missing_in_observed");
        assert_eq!(mm[0].entity, 2);
        assert_eq!(mm[1].class, MismatchClass::Export);
        assert_eq!(mm[1].cause, "missing_in_predicted");
        assert_eq!(mm[1].entity, 3);
    }

    #[test]
    fn parity_report_deduplicates_mismatches_and_gates_coverage() {
        let mut report = ParityReport::new();
        report.coverage.register_cell("shoot", 10);
        report.coverage.register_cell("move", 20);

        // Uncovered cells fail gate even with 0 mismatches.
        assert!(!report.passes_gate(2));

        report.record_step("shoot", 10, Vec::new());
        report.record_step("shoot", 10, Vec::new());
        report.record_step("move", 20, Vec::new());
        assert!(!report.passes_gate(2));
        assert_eq!(report.coverage.under_covered(2), vec![("move", 20, 1)]);

        report.record_step("move", 20, Vec::new());
        assert!(report.passes_gate(2));
        assert!(report.summary(2).contains("ParityReport [PASS]"));

        // Same root cause across 3 entities collapses into 1 deduplicated entry with count=3.
        for entity in [1u32, 2, 3] {
            let mm = diff_facts(
                "shoot",
                &[Fact::bounded_max(entity, "damage_dealt", 12.0)],
                &[Fact::bounded_max(entity, "damage_dealt", 160.0)],
                1e-4,
                0.05,
            );
            report.record_step("shoot", 10, mm);
        }

        assert!(!report.passes_gate(2));
        assert_eq!(report.total_mismatches(), 3);
        assert_eq!(report.unique_mismatches(), 1);
        assert_eq!(report.count_by_class(MismatchClass::Stochastic), 3);
        let summary = report.summary(2);
        assert!(summary.contains("ParityReport [FAIL]"));
        assert!(summary.contains("Stochastic=3"));
        assert!(summary.contains("[Stochastic x3]"));
    }

    #[test]
    fn coverage_table_empty_fails_positive_gate() {
        let cov = CoverageTable::new();
        assert!(cov.passes_gate(0));
        assert!(!cov.passes_gate(1));
    }

    #[test]
    fn parity_env_end_to_end_snapshot_extract_diff_and_report() {
        #[derive(Clone)]
        struct MiniEnv {
            hp: i64,
            max_dmg: f64,
            slice: u64,
        }
        impl Env for MiniEnv {
            type Action = i64;
            type Goal = ();
            fn legal_actions(&self) -> Vec<i64> {
                vec![1]
            }
            fn apply(&mut self, action: &i64) -> Result<(), &'static str> {
                self.hp -= *action;
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.hp <= 0
            }
            fn terminal_metrics(&self) -> crate::TerminalMetrics {
                Default::default()
            }
            fn state_hash(&self) -> u64 {
                self.hp as u64
            }
            fn default_goal(&self) {}
        }
        impl ParityEnv for MiniEnv {
            type Snapshot = (i64, f64, u64);
            fn load_snapshot(snap: &Self::Snapshot) -> Result<Self, String> {
                if snap.0 < 0 {
                    return Err("negative hp".into());
                }
                Ok(Self {
                    hp: snap.0,
                    max_dmg: snap.1,
                    slice: snap.2,
                })
            }
            fn extract_facts(&self, out: &mut Vec<Fact>) {
                out.clear();
                out.push(Fact::exact(1, "hp", self.hp));
                out.push(Fact::bounded_max(1, "damage", self.max_dmg));
            }
            fn slice_key(&self) -> u64 {
                self.slice
            }
        }

        assert!(MiniEnv::load_snapshot(&(-1, 10.0, 5)).is_err());
        let mut sim = MiniEnv::load_snapshot(&(100, 12.0, 5)).unwrap();
        sim.apply(&10).unwrap();

        let mut pred = Vec::new();
        sim.extract_facts(&mut pred);
        let obs = vec![Fact::exact(1, "hp", 90i64), Fact::bounded_max(1, "damage", 11.0)];

        let mut report = ParityReport::new();
        let mm = diff_facts("shoot", &pred, &obs, 1e-4, 0.05);
        report.record_step("shoot", sim.slice_key(), mm);
        assert!(report.passes_gate(1));
    }
}
