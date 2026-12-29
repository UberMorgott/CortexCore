//! Universal domain-agnostic knowledge distillation configuration, teacher targets,
//! temperature-scaled masked KL helpers, and CI-gated compression Pareto frontier selector.

use std::cmp::Ordering;
use std::fmt::{self, Write as _};
use std::io;
use std::path::Path;

use cortex_nn::{CbinFormat, V4Config};
use serde::{Deserialize, Serialize};

#[cfg(feature = "burn-backend")]
pub use cortex_nn::masked_t2_kl_loss;

/// Default strict CI promotion threshold (`eval_ci_lo >= 0.99 * teacher_score`).
pub const DEFAULT_MIN_TEACHER_RATIO: f64 = 0.99;

/// Checkpoint storage format tracked on the compression Pareto frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckpointFormat {
    Fp32,
    W8,
    W4Group32,
}

impl CheckpointFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            CheckpointFormat::Fp32 => "FP32",
            CheckpointFormat::W8 => "W8",
            CheckpointFormat::W4Group32 => "W4Group32",
        }
    }
}

impl From<CbinFormat> for CheckpointFormat {
    fn from(fmt: CbinFormat) -> Self {
        match fmt {
            CbinFormat::W8 => CheckpointFormat::W8,
            CbinFormat::W4Group32 => CheckpointFormat::W4Group32,
        }
    }
}

impl fmt::Display for CheckpointFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Domain-agnostic distillation & quantization-aware fine-tuning configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistillConfig {
    /// Policy distillation softmax temperature `T` (Hinton `T^2`-scaled KL; default `2.0`).
    pub temperature: f32,
    /// Weight on masked temperature-scaled policy KL loss.
    pub kl_weight: f32,
    /// Weight on teacher distributional value matching loss.
    pub val_weight: f32,
    /// Weight on teacher sibling-Q ranking / regression loss.
    pub q_rank_weight: f32,
    /// Weight on ground-truth outcome anchor loss.
    pub gt_weight: f32,
    /// Number of trailing `W8/u7` QAT (STE) fine-tuning steps before compressed export.
    pub qat_steps: usize,
    /// Compressed `.cbin` v5 formats to export & benchmark for every rung on the ladder.
    pub export_formats: Vec<CbinFormat>,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            kl_weight: 1.0,
            val_weight: 1.0,
            q_rank_weight: 0.5,
            gt_weight: 0.25,
            qat_steps: 1000,
            export_formats: vec![CbinFormat::W8, CbinFormat::W4Group32],
        }
    }
}

impl DistillConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(format!("temperature must be finite > 0, got {}", self.temperature));
        }
        for (name, val) in [
            ("kl_weight", self.kl_weight),
            ("val_weight", self.val_weight),
            ("q_rank_weight", self.q_rank_weight),
            ("gt_weight", self.gt_weight),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(format!("{name} must be finite >= 0, got {val}"));
            }
        }
        if self.export_formats.is_empty() {
            return Err("export_formats must contain at least one CbinFormat".into());
        }
        Ok(())
    }
}

/// Domain-agnostic teacher target container for offline or online distillation of any `V4Model`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistillTeacherTargets {
    /// Teacher action policy logits (`[n_actions]`).
    pub policy_logits: Vec<f32>,
    /// Teacher distributional value probabilities (`[hl_bins]`, summing to `1.0`).
    pub value_probs: Vec<f32>,
    /// Teacher sibling-Q predictions (`[n_actions]`).
    pub sibling_q: Vec<f32>,
}

impl DistillTeacherTargets {
    pub fn new(policy_logits: Vec<f32>, value_probs: Vec<f32>, sibling_q: Vec<f32>) -> Self {
        Self {
            policy_logits,
            value_probs,
            sibling_q,
        }
    }
}

/// Automated distillation ladder specification built from any domain's teacher `V4Config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistillLadderSpec {
    pub teacher_name: String,
    pub teacher: V4Config,
    pub students: Vec<(String, V4Config)>,
    pub config: DistillConfig,
}

impl DistillLadderSpec {
    /// Builds the canonical hardware-aligned student ladder (`160x2`, `128x2`, `96x2`)
    /// from `teacher`, preserving `has_smolgen` and all domain dimensions.
    pub fn from_teacher(teacher: V4Config, config: DistillConfig) -> Self {
        let [_, s160, s128, s96] = teacher.distillation_ladder();
        let teacher_name = format!("{}x{}", teacher.d_model, teacher.n_layers);
        let students = vec![
            ("160x2".to_string(), s160),
            ("128x2".to_string(), s128),
            ("96x2".to_string(), s96),
        ];
        Self {
            teacher_name,
            teacher,
            students,
            config,
        }
    }

    /// Returns all rungs `[teacher, students...]` in descending capacity order.
    pub fn all_rungs(&self) -> Vec<(String, V4Config)> {
        let mut out = Vec::with_capacity(1 + self.students.len());
        out.push((self.teacher_name.clone(), self.teacher));
        out.extend(self.students.iter().cloned());
        out
    }
}

/// Computes masked temperature-scaled softmax probabilities over `logits` (`mask[i] > 0` valid).
pub fn masked_softmax_temp(logits: &[f32], action_mask: &[f32], temperature: f32) -> Vec<f32> {
    assert_eq!(logits.len(), action_mask.len());
    let inv_t = 1.0f32 / temperature.max(1e-4);
    let mut max_v = f32::NEG_INFINITY;
    for (&z, &m) in logits.iter().zip(action_mask.iter()) {
        if m > 0.0 {
            let v = z * inv_t;
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !max_v.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for ((&z, &m), dst) in logits.iter().zip(action_mask.iter()).zip(probs.iter_mut()) {
        if m > 0.0 {
            let e = (z * inv_t - max_v).exp();
            *dst = e;
            sum += e;
        }
    }
    let inv_sum = 1.0 / sum.max(1e-20);
    for p in &mut probs {
        *p *= inv_sum;
    }
    probs
}

/// Pure-Rust masked `T^2`-scaled policy KL divergence `T^2 * KL(softmax(z_t / T) || softmax(z_s / T))`.
/// Returns `0.0` when no actions are valid or when valid logits match identically.
pub fn masked_t2_kl_loss_f32(
    student_logits: &[f32],
    teacher_logits: &[f32],
    action_mask: &[f32],
    temperature: f32,
) -> f32 {
    assert_eq!(student_logits.len(), teacher_logits.len());
    assert_eq!(student_logits.len(), action_mask.len());
    let t = temperature.max(1e-4);
    let p_t = masked_softmax_temp(teacher_logits, action_mask, t);
    let p_s = masked_softmax_temp(student_logits, action_mask, t);

    let mut kl = 0.0f32;
    for ((&pt, &ps), &m) in p_t.iter().zip(p_s.iter()).zip(action_mask.iter()) {
        if m > 0.0 && pt > 1e-20 {
            kl += pt * (pt.ln() - ps.max(1e-20).ln());
        }
    }
    (kl * t * t).max(0.0)
}

/// Distributional KL divergence `KL(teacher_value_probs || softmax(student_hl_logits))`.
pub fn distill_value_kl_f32(student_hl_logits: &[f32], teacher_value_probs: &[f32]) -> f32 {
    assert_eq!(student_hl_logits.len(), teacher_value_probs.len());
    let mask = vec![1.0f32; student_hl_logits.len()];
    let p_s = masked_softmax_temp(student_hl_logits, &mask, 1.0);
    let mut kl = 0.0f32;
    for (&pt, &ps) in teacher_value_probs.iter().zip(p_s.iter()) {
        if pt > 1e-20 {
            kl += pt * (pt.ln() - ps.max(1e-20).ln());
        }
    }
    kl.max(0.0)
}

/// Masked MSE between student and teacher sibling-Q predictions (`0.0` if no valid actions).
pub fn distill_q_mse_f32(
    student_q: &[f32],
    teacher_q: &[f32],
    action_mask: &[f32],
) -> f32 {
    assert_eq!(student_q.len(), teacher_q.len());
    assert_eq!(student_q.len(), action_mask.len());
    let mut sum_sq = 0.0f32;
    let mut count = 0.0f32;
    for ((&sq, &tq), &m) in student_q.iter().zip(teacher_q.iter()).zip(action_mask.iter()) {
        if m > 0.0 {
            let d = sq - tq;
            sum_sq += d * d;
            count += 1.0;
        }
    }
    if count > 0.0 { sum_sq / count } else { 0.0 }
}

/// Quantization / student calibration metrics comparing candidate predictions against a reference
/// (e.g. FP32 teacher or unquantized `CpuV4Net`) across any domain's evaluation states.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub n_states: usize,
    pub val_mae: f32,
    pub val_max_err: f32,
    pub pol_cos: f32,
    /// Top-1 policy argmax agreement fraction in `[0.0, 1.0]`.
    pub pol_top1: f64,
    pub q_spearman: f32,
    /// Top-1 sibling-Q argmax agreement fraction in `[0.0, 1.0]`.
    pub q_top1: f64,
}

/// Pure domain-agnostic calibration helper for compressed `.cbin` v5 (`W8` / `W4Group32`) or
/// distilled student models against reference FP32 outputs.
pub fn compute_calibration_metrics<P: AsRef<[f32]>, Q: AsRef<[f32]>>(
    ref_vals: &[f32],
    cand_vals: &[f32],
    ref_pols: &[P],
    cand_pols: &[P],
    ref_qs: &[Q],
    cand_qs: &[Q],
) -> CalibrationMetrics {
    let n_states = ref_vals.len();
    assert_eq!(cand_vals.len(), n_states, "cand_vals length mismatch");
    assert_eq!(ref_pols.len(), n_states, "ref_pols length mismatch");
    assert_eq!(cand_pols.len(), n_states, "cand_pols length mismatch");
    assert_eq!(ref_qs.len(), n_states, "ref_qs length mismatch");
    assert_eq!(cand_qs.len(), n_states, "cand_qs length mismatch");

    if n_states == 0 {
        return CalibrationMetrics::default();
    }

    let mut val_mae_sum = 0.0f64;
    let mut val_max_err = 0.0f32;
    let mut pol_cos_sum = 0.0f64;
    let mut pol_cos_cnt = 0usize;
    let mut pol_top1_hits = 0usize;
    let mut pol_top1_cnt = 0usize;
    let mut q_spear_sum = 0.0f64;
    let mut q_spear_cnt = 0usize;
    let mut q_top1_hits = 0usize;
    let mut q_top1_cnt = 0usize;

    for i in 0..n_states {
        let verr = (cand_vals[i] - ref_vals[i]).abs();
        val_mae_sum += verr as f64;
        val_max_err = val_max_err.max(verr);

        let rp = ref_pols[i].as_ref();
        let cp = cand_pols[i].as_ref();
        if !rp.is_empty() && rp.len() == cp.len() {
            pol_top1_cnt += 1;
            if argmax_slice(cp) == argmax_slice(rp) {
                pol_top1_hits += 1;
            }
            if let Some(c) = cosine_sim_f32(rp, cp) {
                pol_cos_sum += c as f64;
                pol_cos_cnt += 1;
            }
        }

        let rq = ref_qs[i].as_ref();
        let cq = cand_qs[i].as_ref();
        if !rq.is_empty() && rq.len() == cq.len() {
            q_top1_cnt += 1;
            if argmax_slice(cq) == argmax_slice(rq) {
                q_top1_hits += 1;
            }
            if let Some(sp) = spearman_corr_f32(cq, rq) {
                q_spear_sum += sp as f64;
                q_spear_cnt += 1;
            }
        }
    }

    CalibrationMetrics {
        n_states,
        val_mae: (val_mae_sum / n_states as f64) as f32,
        val_max_err,
        pol_cos: if pol_cos_cnt > 0 {
            (pol_cos_sum / pol_cos_cnt as f64) as f32
        } else {
            0.0
        },
        pol_top1: if pol_top1_cnt > 0 {
            pol_top1_hits as f64 / pol_top1_cnt as f64
        } else {
            0.0
        },
        q_spearman: if q_spear_cnt > 0 {
            (q_spear_sum / q_spear_cnt as f64) as f32
        } else {
            0.0
        },
        q_top1: if q_top1_cnt > 0 {
            q_top1_hits as f64 / q_top1_cnt as f64
        } else {
            0.0
        },
    }
}

#[inline]
fn argmax_slice(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[inline]
fn cosine_sim_f32(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        None
    } else {
        Some((dot / denom) as f32)
    }
}

fn ranks_average_ties(xs: &[f32]) -> Vec<f32> {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0f32; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && xs[order[j]].total_cmp(&xs[order[i]]).is_eq() {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j - 1) as f32);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn pearson_corr_f32(xs: &[f32], ys: &[f32]) -> Option<f32> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return None;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my = ys.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut vx = 0.0f64;
    let mut vy = 0.0f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x as f64 - mx;
        let dy = y as f64 - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom < 1e-12 {
        None
    } else {
        Some((cov / denom) as f32)
    }
}

fn spearman_corr_f32(xs: &[f32], ys: &[f32]) -> Option<f32> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return None;
    }
    let rx = ranks_average_ties(xs);
    let ry = ranks_average_ties(ys);
    pearson_corr_f32(&rx, &ry)
}

/// Measured point on the quality-vs-size-vs-latency compression Pareto frontier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub name: String,
    pub params: usize,
    pub format: CheckpointFormat,
    pub disk_bytes: u64,
    pub resident_bytes: usize,
    pub latency_us: f64,
    pub eval_score: f64,
    pub eval_ci_lo: f64,
    pub eval_ci_hi: f64,
    pub teacher_score: f64,
    pub teacher_ratio: f64,
}

impl ParetoPoint {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        params: usize,
        format: CheckpointFormat,
        disk_bytes: u64,
        resident_bytes: usize,
        latency_us: f64,
        eval_score: f64,
        eval_ci_lo: f64,
        eval_ci_hi: f64,
        teacher_score: f64,
    ) -> Self {
        let teacher_ratio = if teacher_score.is_finite() && teacher_score.abs() > 1e-12 {
            eval_score / teacher_score
        } else {
            0.0
        };
        Self {
            name: name.into(),
            params,
            format,
            disk_bytes,
            resident_bytes,
            latency_us,
            eval_score,
            eval_ci_lo,
            eval_ci_hi,
            teacher_score,
            teacher_ratio,
        }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.eval_score.is_finite()
            && self.eval_ci_lo.is_finite()
            && self.eval_ci_hi.is_finite()
            && self.latency_us.is_finite()
            && self.latency_us > 0.0
            && self.disk_bytes > 0
    }

    /// Strict CI promotion gate: `eval_ci_lo >= min_teacher_ratio * teacher_score`.
    #[inline]
    pub fn passes_gate(&self, min_teacher_ratio: f64) -> bool {
        self.is_valid()
            && self.teacher_score.is_finite()
            && min_teacher_ratio.is_finite()
            && self.eval_ci_lo >= min_teacher_ratio * self.teacher_score
    }

    /// Returns `true` iff `self` Pareto-dominates `other` on `(eval_score↑, disk_bytes↓, latency_us↓)`.
    #[inline]
    pub fn dominates(&self, other: &Self) -> bool {
        let ge_score = self.eval_score >= other.eval_score;
        let le_disk = self.disk_bytes <= other.disk_bytes;
        let le_lat = self.latency_us <= other.latency_us;
        let strictly_better = self.eval_score > other.eval_score
            || self.disk_bytes < other.disk_bytes
            || self.latency_us < other.latency_us;
        ge_score && le_disk && le_lat && strictly_better
    }
}

/// Computes the exact non-dominated Pareto frontier over `(eval_score↑, disk_bytes↓, latency_us↓)`,
/// sorted descending by `eval_score` (tie-breaking by smaller `disk_bytes`, faster `latency_us`).
pub fn pareto_frontier(points: &[ParetoPoint]) -> Vec<ParetoPoint> {
    let valid: Vec<&ParetoPoint> = points.iter().filter(|p| p.is_valid()).collect();
    let mut frontier = Vec::new();
    for (i, &cand) in valid.iter().enumerate() {
        let dominated = valid
            .iter()
            .enumerate()
            .any(|(j, &other)| i != j && other.dominates(cand));
        if !dominated {
            frontier.push(cand.clone());
        }
    }
    frontier.sort_by(|a, b| {
        b.eval_score
            .total_cmp(&a.eval_score)
            .then_with(|| a.disk_bytes.cmp(&b.disk_bytes))
            .then_with(|| a.latency_us.total_cmp(&b.latency_us))
            .then_with(|| a.name.cmp(&b.name))
    });
    frontier
}

/// Strict CI-gated promotion selector: returns the smallest (tie-broken by fastest, then highest
/// eval score) candidate whose `eval_ci_lo >= min_teacher_ratio * teacher_score`.
pub fn select_smallest_within_gate(
    points: &[ParetoPoint],
    min_teacher_ratio: f64,
) -> Option<&ParetoPoint> {
    points
        .iter()
        .filter(|p| p.passes_gate(min_teacher_ratio))
        .min_by(|a, b| compare_smallest_fastest(a, b))
}

#[inline]
fn compare_smallest_fastest(a: &ParetoPoint, b: &ParetoPoint) -> Ordering {
    a.disk_bytes
        .cmp(&b.disk_bytes)
        .then_with(|| a.latency_us.total_cmp(&b.latency_us))
        .then_with(|| b.eval_score.total_cmp(&a.eval_score))
        .then_with(|| a.name.cmp(&b.name))
}

/// Formats a compact Markdown comparison table showing all candidates, Pareto frontier membership,
/// and the strict CI-gated promoted artifact.
pub fn format_pareto_table(points: &[ParetoPoint], min_teacher_ratio: f64) -> String {
    let frontier = pareto_frontier(points);
    let promoted = select_smallest_within_gate(points, min_teacher_ratio);

    let mut rows: Vec<&ParetoPoint> = points.iter().collect();
    rows.sort_by(|a, b| {
        b.eval_score
            .total_cmp(&a.eval_score)
            .then_with(|| a.disk_bytes.cmp(&b.disk_bytes))
            .then_with(|| a.latency_us.total_cmp(&b.latency_us))
    });

    let mut out = String::new();
    out.push_str(
        "| Model | Format | Params | Disk (MB) | RAM (MB) | Latency (us) | Eval [95% CI] | Ratio | Pareto | Status |\n",
    );
    out.push_str(
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|\n",
    );

    for p in rows {
        let on_frontier = frontier.iter().any(|f| f == p);
        let is_promoted = promoted.is_some_and(|pr| pr == p);
        let status = if is_promoted {
            "PROMOTED"
        } else if p.passes_gate(min_teacher_ratio) {
            "PASS"
        } else {
            "FAIL"
        };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.3} | {:.3} | {:.1} | {:.2} [{:.2}, {:.2}] | {:.3}x | {} | {} |",
            p.name,
            p.format,
            p.params,
            p.disk_bytes as f64 / 1_000_000.0,
            p.resident_bytes as f64 / 1_000_000.0,
            p.latency_us,
            p.eval_score,
            p.eval_ci_lo,
            p.eval_ci_hi,
            p.teacher_ratio,
            if on_frontier { "YES" } else { "-" },
            status,
        );
    }
    out
}

/// Complete Pareto sweep artifact with raw points, exact non-dominated frontier,
/// CI-gated promoted model, Markdown table formatting, and JSON export.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParetoFrontier {
    pub points: Vec<ParetoPoint>,
    pub frontier: Vec<ParetoPoint>,
    pub min_teacher_ratio: f64,
    pub promoted: Option<ParetoPoint>,
}

impl ParetoFrontier {
    pub fn build(points: Vec<ParetoPoint>, min_teacher_ratio: f64) -> Self {
        let frontier = pareto_frontier(&points);
        let promoted = select_smallest_within_gate(&points, min_teacher_ratio).cloned();
        Self {
            points,
            frontier,
            min_teacher_ratio,
            promoted,
        }
    }

    pub fn from_points(points: Vec<ParetoPoint>) -> Self {
        Self::build(points, DEFAULT_MIN_TEACHER_RATIO)
    }

    pub fn select_smallest_within_gate(&self, min_teacher_ratio: f64) -> Option<&ParetoPoint> {
        select_smallest_within_gate(&self.points, min_teacher_ratio)
    }

    pub fn format_pareto_table(&self) -> String {
        format_pareto_table(&self.points, self.min_teacher_ratio)
    }

    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }

    pub fn write_json(&self, path: impl AsRef<Path>) -> io::Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = self
            .to_json_pretty()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distill_config_ladder_and_pure_math_helpers() {
        let cfg = DistillConfig::default();
        assert_eq!(cfg.temperature, 2.0);
        cfg.validate().expect("default DistillConfig valid");

        // Domain-agnostic ladder preserves Smolgen & custom domain dims.
        let teacher = V4Config::for_domain(32, 24, 8, 16, 192, 3, 6, 512, 128).with_smolgen(true);
        let spec = DistillLadderSpec::from_teacher(teacher, cfg.clone());
        assert_eq!(spec.teacher_name, "192x3");
        assert_eq!(spec.students.len(), 3);
        assert_eq!(spec.all_rungs().len(), 4);
        for (_, rung) in spec.all_rungs() {
            assert_eq!(rung.entity_dim, 32);
            assert_eq!(rung.action_dim, 24);
            assert_eq!(rung.goal_dim, 8);
            assert_eq!(rung.pair_buckets, 16);
            assert!(rung.has_smolgen);
        }

        // Masked T^2 KL: exact 0 on identical valid logits (ignoring masked garbage), > 0 otherwise.
        let t_logits = [1.5f32, -0.5, 0.2, 1e6];
        let s_same = [1.5f32, -0.5, 0.2, -1e6];
        let s_diff = [-0.8f32, 1.1, 0.0, 42.0];
        let mask = [1.0f32, 1.0, 1.0, 0.0];
        assert!(masked_t2_kl_loss_f32(&s_same, &t_logits, &mask, 2.0) < 1e-6);
        let kl_pos = masked_t2_kl_loss_f32(&s_diff, &t_logits, &mask, 2.0);
        assert!(kl_pos.is_finite() && kl_pos > 0.05);
        assert_eq!(masked_t2_kl_loss_f32(&s_diff, &t_logits, &[0.0; 4], 2.0), 0.0);

        // Value KL & masked sibling-Q MSE via DistillTeacherTargets.
        let targets = DistillTeacherTargets::new(
            t_logits.to_vec(),
            vec![0.1, 0.7, 0.2],
            vec![0.5, -0.2, 0.1, 99.0],
        );
        let val_logits_exact: Vec<f32> = targets.value_probs.iter().map(|p| p.ln()).collect();
        assert!(distill_value_kl_f32(&val_logits_exact, &targets.value_probs) < 1e-6);
        assert!(distill_value_kl_f32(&[0.0, 0.0, 0.0], &targets.value_probs) > 0.1);
        assert!(distill_q_mse_f32(&[0.5, -0.2, 0.1, -99.0], &targets.sibling_q, &mask) < 1e-6);
        assert!((distill_q_mse_f32(&[1.5, -0.2, 0.1, -99.0], &targets.sibling_q, &mask) - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn pareto_frontier_ci_gate_markdown_and_json() {
        let teacher_score = 100.0;
        let pts = vec![
            // Teacher FP32 baseline (on frontier: highest score)
            ParetoPoint::new("192x3", 1_570_000, CheckpointFormat::Fp32, 6_400_000, 6_500_000, 180.0, 100.0, 99.4, 100.6, teacher_score),
            // 192x3 W8 (on frontier: faster & smaller than FP32, passes 0.99 CI gate)
            ParetoPoint::new("192x3", 1_570_000, CheckpointFormat::W8, 1_620_000, 2_100_000, 95.0, 99.8, 99.2, 100.4, teacher_score),
            // 160x2 W8 (DOMINATED by 128x2 W4Group32 which has higher score, smaller disk, AND lower latency!)
            ParetoPoint::new("160x2", 820_000, CheckpointFormat::W8, 860_000, 1_100_000, 62.0, 99.5, 98.9, 100.1, teacher_score),
            // 128x2 W4Group32 (on frontier + PASSES strict CI gate: 99.1 >= 99.0 -> MUST BE PROMOTED!)
            ParetoPoint::new("128x2", 500_000, CheckpointFormat::W4Group32, 340_000, 720_000, 42.0, 99.7, 99.1, 100.3, teacher_score),
            // 96x2 W4Group32 (on frontier: smallest & fastest, but FAILS CI gate: 97.8 < 99.0)
            ParetoPoint::new("96x2", 290_000, CheckpointFormat::W4Group32, 210_000, 460_000, 28.0, 98.5, 97.8, 99.2, teacher_score),
        ];

        let pf = ParetoFrontier::from_points(pts);
        assert_eq!(pf.min_teacher_ratio, 0.99);

        // 160x2 W8 is strictly dominated by 128x2 W4Group32 -> excluded from frontier (4 of 5 remain).
        assert_eq!(pf.frontier.len(), 4);
        assert!(!pf.frontier.iter().any(|p| p.name == "160x2"));
        assert!(pf.frontier.iter().any(|p| p.name == "96x2"));

        // Strict CI-gated selector skips 96x2 (ci_lo=97.8 < 99.0) and promotes 128x2 W4Group32.
        let promoted = pf.promoted.as_ref().expect("promoted model");
        assert_eq!(promoted.name, "128x2");
        assert_eq!(promoted.format, CheckpointFormat::W4Group32);
        assert!((promoted.teacher_ratio - 0.997).abs() < 1e-6);

        // Relaxed gate (0.97) promotes 96x2 W4Group32 instead.
        let relaxed = pf.select_smallest_within_gate(0.97).expect("relaxed promoted");
        assert_eq!(relaxed.name, "96x2");

        // Impossible gate (1.05) returns None.
        assert!(pf.select_smallest_within_gate(1.05).is_none());

        // Markdown table + JSON roundtrip.
        let md = pf.format_pareto_table();
        assert!(md.contains("| Model | Format |"));
        assert!(md.contains("PROMOTED"));
        assert!(md.contains("128x2"));
        assert!(md.contains("W4Group32"));

        let json = pf.to_json_pretty().expect("serialize json");
        let parsed: ParetoFrontier = serde_json::from_str(&json).expect("deserialize json");
        assert_eq!(parsed, pf);

        let path = std::env::temp_dir().join("cortex_wave10_pareto.json");
        pf.write_json(&path).expect("write json");
        let on_disk: ParetoFrontier =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read json"))
                .expect("parse json");
        assert_eq!(on_disk, pf);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn calibration_metrics_exact_perturbed_and_empty() {
        // 1. Empty inputs return zeroed default.
        let empty = compute_calibration_metrics::<&[f32], &[f32]>(&[], &[], &[], &[], &[], &[]);
        assert_eq!(empty, CalibrationMetrics::default());

        // 2. Identical candidate & reference yields exact calibration parity.
        let ref_v = [0.25f32, -0.40, 0.80];
        let ref_p = [
            vec![1.0f32, 0.2, -0.5, 0.3],
            vec![-0.1, 2.0, 0.4, 0.0],
            vec![0.1, 0.2, 0.9, -0.3],
        ];
        let ref_q = [
            vec![0.5f32, 0.2, 0.2, -0.1], // includes a tie to test average-tie ranking
            vec![-0.4, 0.9, 0.3, 0.1],
            vec![0.0, 0.3, 0.8, -0.2],
        ];
        let exact = compute_calibration_metrics(&ref_v, &ref_v, &ref_p, &ref_p, &ref_q, &ref_q);
        assert_eq!(exact.n_states, 3);
        assert!(exact.val_mae < 1e-7);
        assert!(exact.val_max_err < 1e-7);
        assert!((exact.pol_cos - 1.0).abs() < 1e-6);
        assert!((exact.pol_top1 - 1.0).abs() < 1e-9);
        assert!((exact.q_spearman - 1.0).abs() < 1e-6);
        assert!((exact.q_top1 - 1.0).abs() < 1e-9);

        // 3. Perturbed candidate: state 0 agrees, state 1 reverses policy & Q ranking.
        let cand_v = [0.35f32, -0.10];
        let cand_p = [vec![2.0f32, 0.4, -1.0], vec![1.0, 0.0, -1.0]];
        let rp2 = [vec![1.0f32, 0.2, -0.5], vec![-1.0, 0.0, 1.0]];
        let rq2 = [vec![0.1f32, 0.5, 0.9], vec![0.1, 0.5, 0.9]];
        let cq2 = [vec![0.2f32, 0.6, 1.0], vec![0.9, 0.5, 0.1]];
        let m = compute_calibration_metrics(&[0.25f32, -0.40], &cand_v, &rp2, &cand_p, &rq2, &cq2);
        assert_eq!(m.n_states, 2);
        assert!((m.val_mae - 0.20).abs() < 1e-5);
        assert!((m.val_max_err - 0.30).abs() < 1e-5);
        assert!(m.pol_cos.abs() < 1e-5, "cos(+1, -1) average must be 0, got {}", m.pol_cos);
        assert!((m.pol_top1 - 0.5).abs() < 1e-9);
        assert!(m.q_spearman.abs() < 1e-5, "spearman(+1, -1) average must be 0, got {}", m.q_spearman);
        assert!((m.q_top1 - 0.5).abs() < 1e-9);
    }
}
