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

/// Default lower clip bound `eps_low` for DAPO asymmetric Clip-Higher (`arXiv:2503.14476`).
pub const DAPO_DEFAULT_EPS_LOW: f32 = 0.20;

/// Default upper clip bound `eps_high` for DAPO asymmetric Clip-Higher (`arXiv:2503.14476`).
pub const DAPO_DEFAULT_EPS_HIGH: f32 = 0.28;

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

/// Validation error returned by checked distillation and calibration helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistillError {
    /// Two input slices had mismatched lengths (outer batch or per-state row).
    LengthMismatch {
        context: &'static str,
        state_index: Option<usize>,
        expected: usize,
        actual: usize,
    },
    /// An active input element was `NaN` or `±Inf` (or a temperature-scaled logit overflowed).
    NonFinite {
        context: &'static str,
        state_index: Option<usize>,
        index: usize,
    },
    /// Softmax temperature was non-finite or `<= 0.0`.
    InvalidTemperature,
}

impl fmt::Display for DistillError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DistillError::LengthMismatch {
                context,
                state_index: Some(s),
                expected,
                actual,
            } => write!(
                f,
                "{context}[{s}] length mismatch: expected {expected}, got {actual}"
            ),
            DistillError::LengthMismatch {
                context,
                state_index: None,
                expected,
                actual,
            } => write!(
                f,
                "{context} length mismatch: expected {expected}, got {actual}"
            ),
            DistillError::NonFinite {
                context,
                state_index: Some(s),
                index,
            } => write!(f, "non-finite value in {context}[{s}][{index}]"),
            DistillError::NonFinite {
                context,
                state_index: None,
                index,
            } => write!(f, "non-finite value in {context}[{index}]"),
            DistillError::InvalidTemperature => {
                f.write_str("temperature must be finite and > 0.0")
            }
        }
    }
}

impl std::error::Error for DistillError {}

/// Caller-owned reusable scratch buffers for zero-allocation distillation KL and calibration.
#[derive(Debug, Clone, Default)]
pub struct DistillScratch {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    order: Vec<usize>,
}

impl DistillScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(max_len: usize) -> Self {
        Self {
            buf_a: Vec::with_capacity(max_len),
            buf_b: Vec::with_capacity(max_len),
            order: Vec::with_capacity(max_len),
        }
    }
}

#[inline]
fn ensure_f32_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    } else {
        buf.truncate(len);
    }
}

#[cold]
#[inline(never)]
fn non_finite_err(context: &'static str, state_index: Option<usize>, index: usize) -> DistillError {
    DistillError::NonFinite {
        context,
        state_index,
        index,
    }
}

#[cold]
#[inline(never)]
fn length_mismatch_err(
    context: &'static str,
    state_index: Option<usize>,
    expected: usize,
    actual: usize,
) -> DistillError {
    DistillError::LengthMismatch {
        context,
        state_index,
        expected,
        actual,
    }
}

#[cold]
#[inline(never)]
fn first_non_finite_err(
    xs: &[f32],
    context: &'static str,
    state_index: Option<usize>,
) -> DistillError {
    let index = xs.iter().position(|v| !v.is_finite()).unwrap_or(0);
    DistillError::NonFinite {
        context,
        state_index,
        index,
    }
}

fn masked_softmax_temp_checked_into(
    logits: &[f32],
    action_mask: &[f32],
    temperature: f32,
    logits_context: &'static str,
    out: &mut Vec<f32>,
) -> Result<bool, DistillError> {
    if logits.len() != action_mask.len() {
        return Err(length_mismatch_err(
            "action_mask",
            None,
            logits.len(),
            action_mask.len(),
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(DistillError::InvalidTemperature);
    }
    let n = logits.len();
    let inv_t = 1.0f32 / temperature.max(1e-4);
    let mut max_v = f32::NEG_INFINITY;
    let mut any_active = false;
    for (idx, (&z, &m)) in logits.iter().zip(action_mask.iter()).enumerate() {
        if !m.is_finite() {
            return Err(non_finite_err("action_mask", None, idx));
        }
        if m > 0.0 {
            let v = z * inv_t;
            if !v.is_finite() {
                return Err(non_finite_err(logits_context, None, idx));
            }
            any_active = true;
            if v > max_v {
                max_v = v;
            }
        }
    }
    ensure_f32_len(out, n);
    if !any_active {
        out.fill(0.0);
        return Ok(false);
    }
    let mut sum = 0.0f32;
    for ((&z, &m), dst) in logits.iter().zip(action_mask.iter()).zip(out.iter_mut()) {
        if m > 0.0 {
            let e = (z * inv_t - max_v).exp();
            *dst = e;
            sum += e;
        } else {
            *dst = 0.0;
        }
    }
    let inv_sum = 1.0 / sum.max(1e-20);
    for p in out.iter_mut() {
        *p *= inv_sum;
    }
    Ok(true)
}

/// Checked zero-allocation masked temperature-scaled softmax over `logits` (`mask[i] > 0` valid).
/// Writes probabilities into `out` (all `0.0` if no actions are active).
pub fn masked_softmax_temp_into(
    logits: &[f32],
    action_mask: &[f32],
    temperature: f32,
    out: &mut Vec<f32>,
) -> Result<(), DistillError> {
    masked_softmax_temp_checked_into(logits, action_mask, temperature, "logits", out)?;
    Ok(())
}

/// Computes masked temperature-scaled softmax probabilities over `logits` (`mask[i] > 0` valid).
///
/// # Panics
/// Panics if lengths mismatch, `temperature` is not finite `> 0`, or any mask / active logit is
/// non-finite. Use [`masked_softmax_temp_into`] for fallible, zero-allocation evaluation.
pub fn masked_softmax_temp(logits: &[f32], action_mask: &[f32], temperature: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(logits.len());
    masked_softmax_temp_into(logits, action_mask, temperature, &mut out)
        .unwrap_or_else(|e| panic!("{e}"));
    out
}

/// Checked zero-allocation masked `T^2`-scaled policy KL divergence
/// `T^2 * KL(softmax(z_t / T) || softmax(z_s / T))` reusing `scratch`.
/// Returns `Ok(0.0)` when no actions are valid or when valid logits match identically.
pub fn masked_t2_kl_loss_f32_with_scratch(
    student_logits: &[f32],
    teacher_logits: &[f32],
    action_mask: &[f32],
    temperature: f32,
    scratch: &mut DistillScratch,
) -> Result<f32, DistillError> {
    if student_logits.len() != teacher_logits.len() {
        return Err(length_mismatch_err(
            "teacher_logits",
            None,
            student_logits.len(),
            teacher_logits.len(),
        ));
    }
    if student_logits.len() != action_mask.len() {
        return Err(length_mismatch_err(
            "action_mask",
            None,
            student_logits.len(),
            action_mask.len(),
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(DistillError::InvalidTemperature);
    }
    let t = temperature.max(1e-4);
    let any_active = masked_softmax_temp_checked_into(
        teacher_logits,
        action_mask,
        t,
        "teacher_logits",
        &mut scratch.buf_a,
    )?;
    if !any_active {
        return Ok(0.0);
    }
    masked_softmax_temp_checked_into(
        student_logits,
        action_mask,
        t,
        "student_logits",
        &mut scratch.buf_b,
    )?;

    let mut kl = 0.0f32;
    for ((&pt, &ps), &m) in scratch
        .buf_a
        .iter()
        .zip(scratch.buf_b.iter())
        .zip(action_mask.iter())
    {
        if m > 0.0 && pt > 1e-20 {
            kl += pt * (pt.ln() - ps.max(1e-20).ln());
        }
    }
    Ok((kl * t * t).max(0.0))
}

/// Pure-Rust masked `T^2`-scaled policy KL divergence `T^2 * KL(softmax(z_t / T) || softmax(z_s / T))`.
/// Returns `0.0` when no actions are valid or when valid logits match identically.
///
/// # Panics
/// Panics on mismatched lengths, invalid `temperature`, or active non-finite values.
/// Use [`masked_t2_kl_loss_f32_with_scratch`] for fallible, zero-allocation evaluation.
pub fn masked_t2_kl_loss_f32(
    student_logits: &[f32],
    teacher_logits: &[f32],
    action_mask: &[f32],
    temperature: f32,
) -> f32 {
    let mut scratch = DistillScratch::new();
    masked_t2_kl_loss_f32_with_scratch(
        student_logits,
        teacher_logits,
        action_mask,
        temperature,
        &mut scratch,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

/// Checked zero-allocation distributional KL divergence
/// `KL(teacher_value_probs || softmax(student_hl_logits))` reusing `scratch`.
pub fn distill_value_kl_f32_with_scratch(
    student_hl_logits: &[f32],
    teacher_value_probs: &[f32],
    scratch: &mut DistillScratch,
) -> Result<f32, DistillError> {
    if student_hl_logits.len() != teacher_value_probs.len() {
        return Err(length_mismatch_err(
            "teacher_value_probs",
            None,
            student_hl_logits.len(),
            teacher_value_probs.len(),
        ));
    }
    let n = student_hl_logits.len();
    if n == 0 {
        return Ok(0.0);
    }

    let mut max_v = f32::NEG_INFINITY;
    for (idx, (&z, &pt)) in student_hl_logits
        .iter()
        .zip(teacher_value_probs.iter())
        .enumerate()
    {
        if !z.is_finite() {
            return Err(non_finite_err("student_hl_logits", None, idx));
        }
        if !pt.is_finite() {
            return Err(non_finite_err("teacher_value_probs", None, idx));
        }
        if z > max_v {
            max_v = z;
        }
    }

    ensure_f32_len(&mut scratch.buf_a, n);
    let mut sum = 0.0f32;
    for (&z, dst) in student_hl_logits.iter().zip(scratch.buf_a.iter_mut()) {
        let e = (z - max_v).exp();
        *dst = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-20);
    let mut kl = 0.0f32;
    for (&pt, ps) in teacher_value_probs.iter().zip(scratch.buf_a.iter_mut()) {
        *ps *= inv_sum;
        if pt > 1e-20 {
            kl += pt * (pt.ln() - (*ps).max(1e-20).ln());
        }
    }
    Ok(kl.max(0.0))
}

/// Distributional KL divergence `KL(teacher_value_probs || softmax(student_hl_logits))`.
///
/// # Panics
/// Panics on mismatched lengths or non-finite values.
/// Use [`distill_value_kl_f32_with_scratch`] for fallible, zero-allocation evaluation.
pub fn distill_value_kl_f32(student_hl_logits: &[f32], teacher_value_probs: &[f32]) -> f32 {
    let mut scratch = DistillScratch::new();
    distill_value_kl_f32_with_scratch(student_hl_logits, teacher_value_probs, &mut scratch)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Checked masked MSE between student and teacher sibling-Q predictions (`0.0` if no valid actions).
pub fn distill_q_mse_f32_checked(
    student_q: &[f32],
    teacher_q: &[f32],
    action_mask: &[f32],
) -> Result<f32, DistillError> {
    if student_q.len() != teacher_q.len() {
        return Err(length_mismatch_err(
            "teacher_q",
            None,
            student_q.len(),
            teacher_q.len(),
        ));
    }
    if student_q.len() != action_mask.len() {
        return Err(length_mismatch_err(
            "action_mask",
            None,
            student_q.len(),
            action_mask.len(),
        ));
    }
    let mut sum_sq = 0.0f32;
    let mut count = 0.0f32;
    for (idx, ((&sq, &tq), &m)) in student_q
        .iter()
        .zip(teacher_q.iter())
        .zip(action_mask.iter())
        .enumerate()
    {
        if !m.is_finite() {
            return Err(non_finite_err("action_mask", None, idx));
        }
        if m > 0.0 {
            if !sq.is_finite() {
                return Err(non_finite_err("student_q", None, idx));
            }
            if !tq.is_finite() {
                return Err(non_finite_err("teacher_q", None, idx));
            }
            let d = sq - tq;
            sum_sq += d * d;
            count += 1.0;
        }
    }
    Ok(if count > 0.0 { sum_sq / count } else { 0.0 })
}

/// Masked MSE between student and teacher sibling-Q predictions (`0.0` if no valid actions).
///
/// # Panics
/// Panics on mismatched lengths or non-finite mask / active values.
/// Use [`distill_q_mse_f32_checked`] for fallible evaluation.
pub fn distill_q_mse_f32(
    student_q: &[f32],
    teacher_q: &[f32],
    action_mask: &[f32],
) -> f32 {
    distill_q_mse_f32_checked(student_q, teacher_q, action_mask).unwrap_or_else(|e| panic!("{e}"))
}

/// Checked zero-allocation DAPO asymmetric clipped surrogate loss (`arXiv:2503.14476`,
/// Clip-Higher `[1 - eps_low, 1 + eps_high]`, typically `[0.80, 1.28]`):
///
/// `loss = mean_{mask_i > 0} (-min(r_i * A_i, clamp(r_i, 1 - eps_low, 1 + eps_high) * A_i))`
/// where `r_i = exp((log_probs[i] - old_log_probs[i]).clamp(-20.0, 20.0))`.
///
/// Returns `Ok(0.0)` when no entries have `mask[i] > 0.0`. Rejects length mismatches, invalid
/// negative/non-finite clip epsilons, and non-finite masks or active entries.
pub fn dapo_clipped_surrogate_loss_checked(
    log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    mask: &[f32],
    eps_low: f32,
    eps_high: f32,
) -> Result<f32, DistillError> {
    let n = log_probs.len();
    if old_log_probs.len() != n {
        return Err(length_mismatch_err(
            "old_log_probs",
            None,
            n,
            old_log_probs.len(),
        ));
    }
    if advantages.len() != n {
        return Err(length_mismatch_err("advantages", None, n, advantages.len()));
    }
    if mask.len() != n {
        return Err(length_mismatch_err("mask", None, n, mask.len()));
    }
    if !eps_low.is_finite() || eps_low < 0.0 {
        return Err(non_finite_err("eps_low", None, 0));
    }
    if !eps_high.is_finite() || eps_high < 0.0 {
        return Err(non_finite_err("eps_high", None, 0));
    }

    let lo = (1.0f64 - eps_low as f64).max(0.0);
    let hi = 1.0f64 + eps_high as f64;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for i in 0..n {
        let m = mask[i];
        if !m.is_finite() {
            return Err(non_finite_err("mask", None, i));
        }
        if m > 0.0 {
            let lp = log_probs[i];
            let olp = old_log_probs[i];
            let adv = advantages[i];
            if !lp.is_finite() {
                return Err(non_finite_err("log_probs", None, i));
            }
            if !olp.is_finite() {
                return Err(non_finite_err("old_log_probs", None, i));
            }
            if !adv.is_finite() {
                return Err(non_finite_err("advantages", None, i));
            }
            let ratio = ((lp as f64) - (olp as f64)).clamp(-20.0, 20.0).exp();
            let clipped = ratio.clamp(lo, hi);
            let surr = (ratio * (adv as f64)).min(clipped * (adv as f64));
            if !surr.is_finite() {
                return Err(non_finite_err("dapo_surrogate", None, i));
            }
            sum += -surr;
            if !sum.is_finite() {
                return Err(non_finite_err("dapo_loss_sum", None, i));
            }
            count += 1;
        }
    }
    if count == 0 {
        return Ok(0.0);
    }
    let loss_f64 = sum / (count as f64);
    let loss_f32 = loss_f64 as f32;
    if !loss_f64.is_finite() || !loss_f32.is_finite() {
        return Err(non_finite_err("dapo_loss", None, 0));
    }
    Ok(loss_f32)
}

/// Pure-Rust zero-allocation DAPO asymmetric clipped surrogate loss (`arXiv:2503.14476`).
///
/// # Panics
/// Panics on length mismatches, invalid clip bounds, or non-finite mask / active inputs.
/// Use [`dapo_clipped_surrogate_loss_checked`] for fallible evaluation.
pub fn dapo_clipped_surrogate_loss(
    log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    mask: &[f32],
    eps_low: f32,
    eps_high: f32,
) -> f32 {
    dapo_clipped_surrogate_loss_checked(
        log_probs,
        old_log_probs,
        advantages,
        mask,
        eps_low,
        eps_high,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

/// Differentiable Burn tensor DAPO asymmetric clipped surrogate loss (`[1 - eps_low, 1 + eps_high]`),
/// without the device-to-host `.into_data()` finite-mask synchronization.
///
/// Caller guarantees `mask` contains only finite values (`NaN`/`±Inf` in `mask` are not checked).
///
/// # Panics
/// Panics if tensor shapes do not match exactly or if `eps_low` / `eps_high` is non-finite or negative.
#[cfg(feature = "burn-backend")]
pub fn dapo_clipped_surrogate_loss_burn_unchecked<B: burn_core::tensor::backend::Backend>(
    log_probs: burn_core::tensor::Tensor<B, 1>,
    old_log_probs: burn_core::tensor::Tensor<B, 1>,
    advantages: burn_core::tensor::Tensor<B, 1>,
    mask: burn_core::tensor::Tensor<B, 1>,
    eps_low: f32,
    eps_high: f32,
) -> burn_core::tensor::Tensor<B, 1> {
    let dims = log_probs.dims();
    assert_eq!(
        old_log_probs.dims(),
        dims,
        "dapo_clipped_surrogate_loss_burn_unchecked: old_log_probs dims {:?} != log_probs dims {:?}",
        old_log_probs.dims(),
        dims
    );
    assert_eq!(
        advantages.dims(),
        dims,
        "dapo_clipped_surrogate_loss_burn_unchecked: advantages dims {:?} != log_probs dims {:?}",
        advantages.dims(),
        dims
    );
    assert_eq!(
        mask.dims(),
        dims,
        "dapo_clipped_surrogate_loss_burn_unchecked: mask dims {:?} != log_probs dims {:?}",
        mask.dims(),
        dims
    );
    assert!(
        eps_low.is_finite() && eps_low >= 0.0,
        "dapo_clipped_surrogate_loss_burn_unchecked: invalid eps_low {eps_low}"
    );
    assert!(
        eps_high.is_finite() && eps_high >= 0.0,
        "dapo_clipped_surrogate_loss_burn_unchecked: invalid eps_high {eps_high}"
    );

    let active_bool = mask.greater_elem(0.0f32);
    let inactive_bool = active_bool.clone().bool_not();
    // Sanitize inactive lanes BEFORE subtraction/exp/mul so `NaN * 0` cannot poison fwd or bwd.
    let safe_lp = log_probs.mask_fill(inactive_bool.clone(), 0.0f32);
    let safe_olp = old_log_probs.mask_fill(inactive_bool.clone(), 0.0f32);
    let safe_adv = advantages.mask_fill(inactive_bool, 0.0f32);

    let lo = (1.0f32 - eps_low).max(0.0);
    let hi = 1.0f32 + eps_high;
    let ratio = (safe_lp - safe_olp).clamp(-20.0f32, 20.0f32).exp();
    let clipped = ratio.clone().clamp(lo, hi);
    let surr1 = ratio * safe_adv.clone();
    let surr2 = clipped * safe_adv;
    let obj = surr1.min_pair(surr2);
    let active = active_bool.float();
    let denom = active.clone().sum().clamp_min(1.0f32);
    // Normalize by active_count BEFORE summing so large finite advantages (e.g. -2e38 x 2)
    // do not overflow FP32 intermediate sum to +Inf.
    ((obj.neg() * active) / denom).sum()
}

/// Differentiable Burn tensor DAPO asymmetric clipped surrogate loss (`[1 - eps_low, 1 + eps_high]`).
///
/// # Panics
/// Panics if tensor shapes do not match exactly (no silent singleton broadcast), if
/// `eps_low` / `eps_high` is non-finite or negative, or if `mask` contains any non-finite entry.
#[cfg(feature = "burn-backend")]
pub fn dapo_clipped_surrogate_loss_burn<B: burn_core::tensor::backend::Backend>(
    log_probs: burn_core::tensor::Tensor<B, 1>,
    old_log_probs: burn_core::tensor::Tensor<B, 1>,
    advantages: burn_core::tensor::Tensor<B, 1>,
    mask: burn_core::tensor::Tensor<B, 1>,
    eps_low: f32,
    eps_high: f32,
) -> burn_core::tensor::Tensor<B, 1> {
    let dims = log_probs.dims();
    assert_eq!(
        old_log_probs.dims(),
        dims,
        "dapo_clipped_surrogate_loss_burn: old_log_probs dims {:?} != log_probs dims {:?}",
        old_log_probs.dims(),
        dims
    );
    assert_eq!(
        advantages.dims(),
        dims,
        "dapo_clipped_surrogate_loss_burn: advantages dims {:?} != log_probs dims {:?}",
        advantages.dims(),
        dims
    );
    assert_eq!(
        mask.dims(),
        dims,
        "dapo_clipped_surrogate_loss_burn: mask dims {:?} != log_probs dims {:?}",
        mask.dims(),
        dims
    );
    assert!(
        eps_low.is_finite() && eps_low >= 0.0,
        "dapo_clipped_surrogate_loss_burn: invalid eps_low {eps_low}"
    );
    assert!(
        eps_high.is_finite() && eps_high >= 0.0,
        "dapo_clipped_surrogate_loss_burn: invalid eps_high {eps_high}"
    );

    // Reject non-finite masks (`NaN`, `+Inf`, `-Inf`) consistently with CPU checked DAPO.
    // Exact IEEE-754 finiteness across F64/F32/BF16/F16: finite `x - x == 0.0`, while `Inf - Inf` and `NaN - NaN` are `NaN != 0.0`.
    if dims[0] > 0 {
        let m = mask.clone().detach();
        let mask_finite = (m.clone() - m).equal_elem(0.0f32);
        let all_finite = mask_finite
            .all()
            .into_data()
            .convert::<bool>()
            .to_vec::<bool>()
            .expect("dapo_clipped_surrogate_loss_burn: mask_finite to_vec")
            .into_iter()
            .all(|v| v);
        assert!(
            all_finite,
            "dapo_clipped_surrogate_loss_burn: non-finite mask entry (NaN or Inf)"
        );
    }

    dapo_clipped_surrogate_loss_burn_unchecked(
        log_probs,
        old_log_probs,
        advantages,
        mask,
        eps_low,
        eps_high,
    )
}

/// DAPO Dynamic Sampling zero-variance rollout group filter (`arXiv:2503.14476`).
///
/// Given a rollout group's scalar rewards `rewards`, computes zero-mean unit-std advantages
/// `(r_i - mean) / std` in-place into caller-owned `adv_out` (0 allocations when
/// `adv_out.capacity() >= rewards.len()`).
///
/// Returns `true` iff the group has `rewards.len() >= 2`, all finite rewards, and reward
/// standard deviation strictly greater than `min_std`. Returns `false` and leaves `adv_out`
/// empty for all-win, all-loss, constant, singleton, empty, or non-finite groups so callers
/// drop zero-advantage rollouts before policy updates.
pub fn filter_zero_variance_group(rewards: &[f32], min_std: f32, adv_out: &mut Vec<f32>) -> bool {
    adv_out.clear();
    let n = rewards.len();
    if n < 2 || !min_std.is_finite() || min_std < 0.0 {
        return false;
    }
    let mut sum = 0.0f64;
    for &r in rewards {
        if !r.is_finite() {
            return false;
        }
        sum += r as f64;
    }
    let mean = sum / (n as f64);
    let mut var_sum = 0.0f64;
    for &r in rewards {
        let d = (r as f64) - mean;
        var_sum += d * d;
    }
    let std = (var_sum / (n as f64)).sqrt();
    if !std.is_finite() || std <= (min_std as f64) {
        return false;
    }
    let inv_std = 1.0 / std;
    adv_out.resize(n, 0.0);
    for (dst, &r) in adv_out.iter_mut().zip(rewards.iter()) {
        *dst = (((r as f64) - mean) * inv_std) as f32;
    }
    true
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

/// Checked zero-allocation calibration helper for compressed `.cbin` v5 (`W8` / `W4Group32`) or
/// distilled student models against reference FP32 outputs, reusing caller-owned `scratch`.
///
/// Rejects outer batch length mismatches, per-state policy/Q row length mismatches, and any
/// non-finite (`NaN`/`±Inf`) values.
pub fn compute_calibration_metrics_with_scratch<P: AsRef<[f32]>, Q: AsRef<[f32]>>(
    ref_vals: &[f32],
    cand_vals: &[f32],
    ref_pols: &[P],
    cand_pols: &[P],
    ref_qs: &[Q],
    cand_qs: &[Q],
    scratch: &mut DistillScratch,
) -> Result<CalibrationMetrics, DistillError> {
    let n_states = ref_vals.len();
    if cand_vals.len() != n_states {
        return Err(length_mismatch_err("cand_vals", None, n_states, cand_vals.len()));
    }
    if ref_pols.len() != n_states {
        return Err(length_mismatch_err("ref_pols", None, n_states, ref_pols.len()));
    }
    if cand_pols.len() != n_states {
        return Err(length_mismatch_err("cand_pols", None, n_states, cand_pols.len()));
    }
    if ref_qs.len() != n_states {
        return Err(length_mismatch_err("ref_qs", None, n_states, ref_qs.len()));
    }
    if cand_qs.len() != n_states {
        return Err(length_mismatch_err("cand_qs", None, n_states, cand_qs.len()));
    }

    if n_states == 0 {
        return Ok(CalibrationMetrics::default());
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
        let rv = ref_vals[i];
        if !rv.is_finite() {
            return Err(non_finite_err("ref_vals", Some(i), i));
        }
        let cv = cand_vals[i];
        if !cv.is_finite() {
            return Err(non_finite_err("cand_vals", Some(i), i));
        }
        let verr = (cv - rv).abs();
        val_mae_sum += verr as f64;
        val_max_err = val_max_err.max(verr);

        let rp = ref_pols[i].as_ref();
        let cp = cand_pols[i].as_ref();
        if rp.len() != cp.len() {
            return Err(length_mismatch_err("policy_row", Some(i), rp.len(), cp.len()));
        }
        if !rp.is_empty() {
            let (top1_hit, cos) = policy_row_stats(rp, cp, i)?;
            pol_top1_cnt += 1;
            if top1_hit {
                pol_top1_hits += 1;
            }
            if let Some(c) = cos {
                pol_cos_sum += c as f64;
                pol_cos_cnt += 1;
            }
        }

        let rq = ref_qs[i].as_ref();
        let cq = cand_qs[i].as_ref();
        if rq.len() != cq.len() {
            return Err(length_mismatch_err("q_row", Some(i), rq.len(), cq.len()));
        }
        let qn = rq.len();
        if qn == 1 {
            if !rq[0].is_finite() {
                return Err(non_finite_err("ref_qs", Some(i), 0));
            }
            if !cq[0].is_finite() {
                return Err(non_finite_err("cand_qs", Some(i), 0));
            }
            q_top1_cnt += 1;
            q_top1_hits += 1;
        } else if qn >= 2 {
            let (r_argmax, r_non_const) =
                ranks_and_argmax_into(rq, "ref_qs", Some(i), &mut scratch.order, &mut scratch.buf_a)?;
            q_top1_cnt += 1;
            if !r_non_const {
                let c_argmax = argmax_and_check_finite(cq, "cand_qs", Some(i))?;
                if c_argmax == r_argmax {
                    q_top1_hits += 1;
                }
            } else {
                let (c_argmax, c_non_const) = ranks_and_argmax_into(
                    cq,
                    "cand_qs",
                    Some(i),
                    &mut scratch.order,
                    &mut scratch.buf_b,
                )?;
                if c_argmax == r_argmax {
                    q_top1_hits += 1;
                }
                if c_non_const
                    && let Some(sp) =
                        pearson_corr_ranks_f32(&scratch.buf_b[..qn], &scratch.buf_a[..qn])
                {
                    q_spear_sum += sp as f64;
                    q_spear_cnt += 1;
                }
            }
        }
    }

    Ok(CalibrationMetrics {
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
    })
}

/// Pure domain-agnostic calibration helper for compressed `.cbin` v5 (`W8` / `W4Group32`) or
/// distilled student models against reference FP32 outputs.
///
/// # Panics
/// Panics if batch or per-state row lengths mismatch, or if any input value is non-finite.
/// Use [`compute_calibration_metrics_with_scratch`] for fallible, zero-allocation evaluation.
pub fn compute_calibration_metrics<P: AsRef<[f32]>, Q: AsRef<[f32]>>(
    ref_vals: &[f32],
    cand_vals: &[f32],
    ref_pols: &[P],
    cand_pols: &[P],
    ref_qs: &[Q],
    cand_qs: &[Q],
) -> CalibrationMetrics {
    let mut scratch = DistillScratch::new();
    compute_calibration_metrics_with_scratch(
        ref_vals,
        cand_vals,
        ref_pols,
        cand_pols,
        ref_qs,
        cand_qs,
        &mut scratch,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

#[inline]
fn argmax_slice(xs: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = xs[0];
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if !v.total_cmp(&best_v).is_lt() {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn argmax_and_check_finite(
    xs: &[f32],
    context: &'static str,
    state_index: Option<usize>,
) -> Result<usize, DistillError> {
    let mut best_i = 0usize;
    let mut best_v = xs[0];
    if !best_v.is_finite() {
        return Err(non_finite_err(context, state_index, 0));
    }
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if !v.is_finite() {
            return Err(non_finite_err(context, state_index, i));
        }
        if !v.total_cmp(&best_v).is_lt() {
            best_v = v;
            best_i = i;
        }
    }
    Ok(best_i)
}

#[inline]
fn policy_row_stats(
    rp: &[f32],
    cp: &[f32],
    state_index: usize,
) -> Result<(bool, Option<f32>), DistillError> {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in rp.iter().zip(cp.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    // Every finite f32 squared in f64 is <= 1.16e77, so na/nb stay finite iff all elements are finite.
    if !na.is_finite() {
        return Err(first_non_finite_err(rp, "ref_pols", Some(state_index)));
    }
    if !nb.is_finite() {
        return Err(first_non_finite_err(cp, "cand_pols", Some(state_index)));
    }
    let top1_hit = argmax_slice(cp) == argmax_slice(rp);
    let denom = (na * nb).sqrt();
    let cos = if denom < 1e-12 {
        None
    } else {
        Some((dot / denom) as f32)
    };
    Ok((top1_hit, cos))
}

fn ranks_and_argmax_into(
    xs: &[f32],
    context: &'static str,
    state_index: Option<usize>,
    order: &mut Vec<usize>,
    ranks: &mut Vec<f32>,
) -> Result<(usize, bool), DistillError> {
    let n = xs.len();
    order.clear();
    order.extend(0..n);
    let ord = order.as_mut_slice();
    ord.sort_unstable_by(|&a, &b| xs[a].total_cmp(&xs[b]));

    // Under IEEE total_cmp, -NaN/-Inf sort first and +Inf/+NaN sort last, so checking both ends
    // guarantees every element in xs is finite.
    let min_val = xs[ord[0]];
    let max_val = xs[ord[n - 1]];
    if !min_val.is_finite() || !max_val.is_finite() {
        return Err(first_non_finite_err(xs, context, state_index));
    }

    let max_bits = max_val.to_bits();
    if min_val.to_bits() == max_bits {
        return Ok((n - 1, false));
    }

    // Preserve Iterator::max_by tie-breaking (last index achieving max_val in total_cmp order).
    let mut best_idx = ord[n - 1];
    let mut k = n - 1;
    while k > 0 && xs[ord[k - 1]].to_bits() == max_bits {
        k -= 1;
        if ord[k] > best_idx {
            best_idx = ord[k];
        }
    }

    ensure_f32_len(ranks, n);
    let ranks_slice = &mut ranks[..n];
    let mut i = 0usize;
    while i < n {
        let first_bits = xs[ord[i]].to_bits();
        let mut j = i + 1;
        while j < n && xs[ord[j]].to_bits() == first_bits {
            j += 1;
        }
        if j == i + 1 {
            ranks_slice[ord[i]] = i as f32;
        } else {
            let avg_rank = 0.5 * ((i + j - 1) as f32);
            for &idx in &ord[i..j] {
                ranks_slice[idx] = avg_rank;
            }
        }
        i = j;
    }

    Ok((best_idx, true))
}

#[inline]
fn pearson_corr_ranks_f32(xs: &[f32], ys: &[f32]) -> Option<f32> {
    let n = xs.len();
    if n != ys.len() || n < 2 {
        return None;
    }
    // Average-tie ranks of 0..n sum to exact n*(n-1)/2 in f64 whenever half-integers fit in f32.
    let (mx, my) = if n <= (1 << 23) {
        let m = 0.5 * ((n - 1) as f64);
        (m, m)
    } else {
        let nf = n as f64;
        (
            xs.iter().map(|&v| v as f64).sum::<f64>() / nf,
            ys.iter().map(|&v| v as f64).sum::<f64>() / nf,
        )
    };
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

    // Old allocating reference implementations kept test-only for bit-exact parity & A/B benchmarking.
    fn ref_old_masked_softmax_temp(logits: &[f32], action_mask: &[f32], temperature: f32) -> Vec<f32> {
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

    fn ref_old_masked_t2_kl(
        student_logits: &[f32],
        teacher_logits: &[f32],
        action_mask: &[f32],
        temperature: f32,
    ) -> f32 {
        let t = temperature.max(1e-4);
        let p_t = ref_old_masked_softmax_temp(teacher_logits, action_mask, t);
        let p_s = ref_old_masked_softmax_temp(student_logits, action_mask, t);
        let mut kl = 0.0f32;
        for ((&pt, &ps), &m) in p_t.iter().zip(p_s.iter()).zip(action_mask.iter()) {
            if m > 0.0 && pt > 1e-20 {
                kl += pt * (pt.ln() - ps.max(1e-20).ln());
            }
        }
        (kl * t * t).max(0.0)
    }

    fn ref_old_value_kl(student_hl_logits: &[f32], teacher_value_probs: &[f32]) -> f32 {
        let mask = vec![1.0f32; student_hl_logits.len()];
        let p_s = ref_old_masked_softmax_temp(student_hl_logits, &mask, 1.0);
        let mut kl = 0.0f32;
        for (&pt, &ps) in teacher_value_probs.iter().zip(p_s.iter()) {
            if pt > 1e-20 {
                kl += pt * (pt.ln() - ps.max(1e-20).ln());
            }
        }
        kl.max(0.0)
    }

    fn ref_old_calibration_metrics<P: AsRef<[f32]>, Q: AsRef<[f32]>>(
        ref_vals: &[f32],
        cand_vals: &[f32],
        ref_pols: &[P],
        cand_pols: &[P],
        ref_qs: &[Q],
        cand_qs: &[Q],
    ) -> CalibrationMetrics {
        fn old_argmax(xs: &[f32]) -> usize {
            xs.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .unwrap_or(0)
        }
        fn old_cos(a: &[f32], b: &[f32]) -> Option<f32> {
            if a.len() != b.len() || a.is_empty() {
                return None;
            }
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            let denom = (na * nb).sqrt();
            if denom < 1e-12 { None } else { Some((dot / denom) as f32) }
        }
        fn old_ranks(xs: &[f32]) -> Vec<f32> {
            let n = xs.len();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
            let mut ranks = vec![0.0f32; n];
            let mut i = 0;
            while i < n {
                let mut j = i + 1;
                while j < n && xs[order[j]].total_cmp(&xs[order[i]]).is_eq() {
                    j += 1;
                }
                let avg = 0.5 * ((i + j - 1) as f32);
                for &idx in &order[i..j] {
                    ranks[idx] = avg;
                }
                i = j;
            }
            ranks
        }
        fn old_spearman(xs: &[f32], ys: &[f32]) -> Option<f32> {
            if xs.len() != ys.len() || xs.len() < 2 {
                return None;
            }
            let rx = old_ranks(xs);
            let ry = old_ranks(ys);
            let n = rx.len() as f64;
            let mx = rx.iter().map(|&v| v as f64).sum::<f64>() / n;
            let my = ry.iter().map(|&v| v as f64).sum::<f64>() / n;
            let (mut cov, mut vx, mut vy) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in rx.iter().zip(ry.iter()) {
                let dx = x as f64 - mx;
                let dy = y as f64 - my;
                cov += dx * dy;
                vx += dx * dx;
                vy += dy * dy;
            }
            let denom = (vx * vy).sqrt();
            if denom < 1e-12 { None } else { Some((cov / denom) as f32) }
        }

        let n_states = ref_vals.len();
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
            let (rp, cp) = (ref_pols[i].as_ref(), cand_pols[i].as_ref());
            if !rp.is_empty() && rp.len() == cp.len() {
                pol_top1_cnt += 1;
                if old_argmax(cp) == old_argmax(rp) {
                    pol_top1_hits += 1;
                }
                if let Some(c) = old_cos(rp, cp) {
                    pol_cos_sum += c as f64;
                    pol_cos_cnt += 1;
                }
            }
            let (rq, cq) = (ref_qs[i].as_ref(), cand_qs[i].as_ref());
            if !rq.is_empty() && rq.len() == cq.len() {
                q_top1_cnt += 1;
                if old_argmax(cq) == old_argmax(rq) {
                    q_top1_hits += 1;
                }
                if let Some(sp) = old_spearman(cq, rq) {
                    q_spear_sum += sp as f64;
                    q_spear_cnt += 1;
                }
            }
        }
        CalibrationMetrics {
            n_states,
            val_mae: (val_mae_sum / n_states as f64) as f32,
            val_max_err,
            pol_cos: if pol_cos_cnt > 0 { (pol_cos_sum / pol_cos_cnt as f64) as f32 } else { 0.0 },
            pol_top1: if pol_top1_cnt > 0 { pol_top1_hits as f64 / pol_top1_cnt as f64 } else { 0.0 },
            q_spearman: if q_spear_cnt > 0 { (q_spear_sum / q_spear_cnt as f64) as f32 } else { 0.0 },
            q_top1: if q_top1_cnt > 0 { q_top1_hits as f64 / q_top1_cnt as f64 } else { 0.0 },
        }
    }

    #[test]
    fn distill_rejects_active_non_finite_and_mismatched_lengths() {
        let mut scratch = DistillScratch::with_capacity(8);
        let mut probs = Vec::with_capacity(8);

        // Active [+Inf, 0.0], [-Inf, 0.0], [NaN, 0.0] MUST be rejected (never fake 0.0 KL).
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let err = masked_softmax_temp_into(&[bad, 0.0], &[1.0, 1.0], 2.0, &mut probs).unwrap_err();
            assert_eq!(
                err,
                DistillError::NonFinite {
                    context: "logits",
                    state_index: None,
                    index: 0,
                }
            );
            let err = masked_t2_kl_loss_f32_with_scratch(
                &[0.0, 0.0],
                &[bad, 0.0],
                &[1.0, 1.0],
                2.0,
                &mut scratch,
            )
            .unwrap_err();
            assert_eq!(
                err,
                DistillError::NonFinite {
                    context: "teacher_logits",
                    state_index: None,
                    index: 0,
                }
            );
            let err = masked_t2_kl_loss_f32_with_scratch(
                &[0.0, bad],
                &[0.5, -0.5],
                &[1.0, 1.0],
                2.0,
                &mut scratch,
            )
            .unwrap_err();
            assert_eq!(
                err,
                DistillError::NonFinite {
                    context: "student_logits",
                    state_index: None,
                    index: 1,
                }
            );
            assert!(distill_value_kl_f32_with_scratch(&[bad, 0.0], &[0.5, 0.5], &mut scratch).is_err());
            assert!(distill_value_kl_f32_with_scratch(&[0.0, 0.0], &[bad, 0.5], &mut scratch).is_err());
            assert!(distill_q_mse_f32_checked(&[bad, 0.0], &[0.0, 0.0], &[1.0, 1.0]).is_err());
            assert!(distill_q_mse_f32_checked(&[0.0, 0.0], &[bad, 0.0], &[1.0, 1.0]).is_err());
            assert!(masked_softmax_temp_into(&[0.0, 0.0], &[bad, 1.0], 2.0, &mut probs).is_err());
            assert!(distill_q_mse_f32_checked(&[0.0, 0.0], &[0.0, 0.0], &[bad, 1.0]).is_err());
        }

        // Scaled-logit overflow (finite logit * inv_t -> +Inf) is also rejected.
        assert!(
            masked_t2_kl_loss_f32_with_scratch(
                &[0.0, 0.0],
                &[1e38, 0.0],
                &[1.0, 1.0],
                1e-4,
                &mut scratch,
            )
            .is_err()
        );

        // Invalid temperatures rejected cleanly.
        for bad_t in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                masked_softmax_temp_into(&[0.0, 1.0], &[1.0, 1.0], bad_t, &mut probs),
                Err(DistillError::InvalidTemperature)
            );
            assert_eq!(
                masked_t2_kl_loss_f32_with_scratch(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 1.0], bad_t, &mut scratch),
                Err(DistillError::InvalidTemperature)
            );
        }

        // Convenience APIs MUST NOT silently return fake 0.0 KL on active [+Inf, 0.0] or NaN.
        assert!(std::panic::catch_unwind(|| {
            masked_t2_kl_loss_f32(&[0.0, 0.0], &[f32::INFINITY, 0.0], &[1.0, 1.0], 2.0)
        })
        .is_err());
        assert!(std::panic::catch_unwind(|| {
            masked_softmax_temp(&[f32::INFINITY, 0.0], &[1.0, 1.0], 2.0)
        })
        .is_err());
        assert!(std::panic::catch_unwind(|| {
            distill_value_kl_f32(&[f32::INFINITY, 0.0], &[0.5, 0.5])
        })
        .is_err());

        // Masked-out slots with non-finite values and masked-empty rows MUST succeed cleanly.
        masked_softmax_temp_into(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], &[0.0, 0.0, 0.0], 2.0, &mut probs)
            .expect("masked-empty succeeds");
        assert_eq!(probs, [0.0, 0.0, 0.0]);
        assert_eq!(
            masked_t2_kl_loss_f32_with_scratch(
                &[f32::NAN, f32::INFINITY],
                &[f32::NEG_INFINITY, f32::NAN],
                &[0.0, 0.0],
                2.0,
                &mut scratch,
            )
            .unwrap(),
            0.0
        );
        assert_eq!(
            distill_q_mse_f32_checked(&[f32::NAN, 1.0], &[f32::INFINITY, 1.0], &[0.0, 1.0]).unwrap(),
            0.0
        );
        assert_eq!(distill_value_kl_f32_with_scratch(&[], &[], &mut scratch).unwrap(), 0.0);

        // Length mismatches on KL/softmax/MSE helpers.
        assert!(masked_softmax_temp_into(&[0.0, 1.0], &[1.0], 1.0, &mut probs).is_err());
        assert!(masked_t2_kl_loss_f32_with_scratch(&[0.0], &[0.0, 1.0], &[1.0], 1.0, &mut scratch).is_err());
        assert!(distill_value_kl_f32_with_scratch(&[0.0], &[0.5, 0.5], &mut scratch).is_err());
        assert!(distill_q_mse_f32_checked(&[0.0], &[0.0, 1.0], &[1.0]).is_err());
    }

    #[test]
    fn calibration_rejects_unequal_rows_and_non_finite_and_handles_edge_cases() {
        let mut scratch = DistillScratch::new();

        // 1. Unequal policy row lengths MUST be rejected (not silently excluded).
        let err = compute_calibration_metrics_with_scratch(
            &[0.1, 0.2],
            &[0.1, 0.2],
            &[vec![1.0, 2.0], vec![1.0, 2.0, 3.0]],
            &[vec![1.0, 2.0], vec![1.0, 2.0]],
            &[vec![0.1, 0.2], vec![0.1, 0.2]],
            &[vec![0.1, 0.2], vec![0.1, 0.2]],
            &mut scratch,
        )
        .unwrap_err();
        assert_eq!(
            err,
            DistillError::LengthMismatch {
                context: "policy_row",
                state_index: Some(1),
                expected: 3,
                actual: 2,
            }
        );

        // 2. Unequal Q row lengths MUST be rejected (including in convenience wrapper).
        let err = compute_calibration_metrics_with_scratch(
            &[0.1, 0.2],
            &[0.1, 0.2],
            &[vec![1.0, 2.0], vec![1.0, 2.0]],
            &[vec![1.0, 2.0], vec![1.0, 2.0]],
            &[vec![0.1, 0.2], vec![0.1, 0.2, 0.3]],
            &[vec![0.1, 0.2], vec![0.1, 0.2, 0.3, 0.4]],
            &mut scratch,
        )
        .unwrap_err();
        assert_eq!(
            err,
            DistillError::LengthMismatch {
                context: "q_row",
                state_index: Some(1),
                expected: 3,
                actual: 4,
            }
        );
        assert!(std::panic::catch_unwind(|| {
            compute_calibration_metrics(
                &[0.1],
                &[0.1],
                &[vec![1.0, 2.0]],
                &[vec![1.0]],
                &[vec![0.1, 0.2]],
                &[vec![0.1, 0.2]],
            )
        })
        .is_err());

        // 3. Non-finite values in any calibration input rejected cleanly (incl. constant-ref + NaN-cand).
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(compute_calibration_metrics_with_scratch(
                &[bad], &[0.0], &[vec![1.0]], &[vec![1.0]], &[vec![1.0]], &[vec![1.0]], &mut scratch
            ).is_err());
            assert!(compute_calibration_metrics_with_scratch(
                &[0.0], &[bad], &[vec![1.0]], &[vec![1.0]], &[vec![1.0]], &[vec![1.0]], &mut scratch
            ).is_err());
            assert!(compute_calibration_metrics_with_scratch(
                &[0.0], &[0.0], &[vec![bad, 1.0]], &[vec![1.0, 1.0]], &[vec![1.0]], &[vec![1.0]], &mut scratch
            ).is_err());
            assert!(compute_calibration_metrics_with_scratch(
                &[0.0], &[0.0], &[vec![1.0, 1.0]], &[vec![1.0, bad]], &[vec![1.0]], &[vec![1.0]], &mut scratch
            ).is_err());
            assert!(compute_calibration_metrics_with_scratch(
                &[0.0], &[0.0], &[vec![1.0]], &[vec![1.0]], &[vec![bad, 1.0]], &[vec![1.0, 2.0]], &mut scratch
            ).is_err());
            assert!(compute_calibration_metrics_with_scratch(
                &[0.0], &[0.0], &[vec![1.0]], &[vec![1.0]], &[vec![1.0, 1.0]], &[vec![1.0, bad]], &mut scratch
            ).is_err());
            assert!(compute_calibration_metrics_with_scratch(
                &[0.0], &[0.0], &[vec![1.0]], &[vec![1.0]], &[vec![bad]], &[vec![1.0]], &mut scratch
            ).is_err());
        }

        // 4. Signed-zero (-0.0 vs +0.0) ordering, constant-row None, ties at max, and empty rows.
        let rv = [0.0f32, 0.5, -0.2, 0.1];
        let cv = [0.0f32, 0.5, -0.2, 0.1];
        let rp = [
            vec![-0.0f32, 0.0, -0.0, 0.0], // signed-zero tie at max -> argmax 3
            vec![],                         // empty row -> skipped
            vec![0.5, 0.5, 0.5],           // constant policy -> argmax 2
            vec![0.2],                      // single action
        ];
        let cp = [
            vec![0.0f32, -0.0, 0.0, -0.0], // argmax 2 != 3
            vec![],
            vec![0.5, 0.5, 0.5],
            vec![0.2],
        ];
        let rq = [
            vec![-0.0f32, 0.0, -0.0, 0.0], // distinct ranks for -0.0 (0.5) vs +0.0 (2.5)
            vec![0.5, 0.5, 0.5, 0.5],      // constant ref -> Spearman None, argmax 3
            vec![0.1, 0.4, 0.4, 0.9],      // ties in middle
            vec![],                         // empty Q row -> skipped
        ];
        let cq = [
            vec![0.0f32, -0.0, 0.0, -0.0], // exact inverse of rq -> Spearman = -1.0
            vec![0.1, 0.2, 0.3, 0.4],      // argmax 3 matches constant ref argmax 3
            vec![0.9, 0.9, 0.9, 0.9],      // constant cand -> Spearman None, argmax 3 matches
            vec![],
        ];
        let got = compute_calibration_metrics_with_scratch(&rv, &cv, &rp, &cp, &rq, &cq, &mut scratch)
            .expect("valid edge-case calibration");
        let expected = ref_old_calibration_metrics(&rv, &cv, &rp, &cp, &rq, &cq);
        assert_eq!(got, expected);
        assert!((got.q_spearman - (-1.0)).abs() < 1e-6);
        assert!((got.q_top1 - (2.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn distill_bit_exact_parity_vs_old_reference() {
        let mut rng = cortex_env::SplitMix64::new(0x5EED_40C0);
        let sample_f32 = |rng: &mut cortex_env::SplitMix64, ties: bool| -> f32 {
            let r = (rng.next_u64() >> 32) as u32;
            if ties {
                match r % 7 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => 0.5,
                    3 => -0.5,
                    4 => 1.0,
                    5 => -1.0,
                    _ => ((r >> 8) as f32 / (u32::MAX >> 8) as f32) * 4.0 - 2.0,
                }
            } else {
                (r as f32 / u32::MAX as f32) * 6.0 - 3.0
            }
        };

        let mut scratch = DistillScratch::new();
        let mut probs = Vec::new();
        for a in [0usize, 1, 2, 4, 16, 64] {
            for temp in [1e-4f32, 0.5, 1.0, 2.0, 4.0] {
                let t_logits: Vec<f32> = (0..a).map(|_| sample_f32(&mut rng, true)).collect();
                let s_logits: Vec<f32> = (0..a).map(|_| sample_f32(&mut rng, true)).collect();
                let mask: Vec<f32> = (0..a).map(|k| if k % 5 == 4 { 0.0 } else { 1.0 }).collect();

                masked_softmax_temp_into(&t_logits, &mask, temp, &mut probs).unwrap();
                let old_probs = ref_old_masked_softmax_temp(&t_logits, &mask, temp);
                assert_eq!(probs.len(), old_probs.len());
                for (p, op) in probs.iter().zip(old_probs.iter()) {
                    assert_eq!(p.to_bits(), op.to_bits(), "softmax parity mismatch at A={a}, T={temp}");
                }

                let kl_new =
                    masked_t2_kl_loss_f32_with_scratch(&s_logits, &t_logits, &mask, temp, &mut scratch)
                        .unwrap();
                let kl_old = ref_old_masked_t2_kl(&s_logits, &t_logits, &mask, temp);
                assert_eq!(kl_new.to_bits(), kl_old.to_bits(), "policy KL parity mismatch at A={a}, T={temp}");
            }

            if a > 0 {
                let s_val: Vec<f32> = (0..a).map(|_| sample_f32(&mut rng, false)).collect();
                let raw: Vec<f32> = (0..a).map(|_| (rng.next_u64() % 100) as f32).collect();
                let sum: f32 = raw.iter().sum::<f32>().max(1.0);
                let t_val: Vec<f32> = raw.into_iter().map(|x| x / sum).collect();
                let vkl_new = distill_value_kl_f32_with_scratch(&s_val, &t_val, &mut scratch).unwrap();
                let vkl_old = ref_old_value_kl(&s_val, &t_val);
                assert_eq!(vkl_new.to_bits(), vkl_old.to_bits(), "value KL parity mismatch at A={a}");
            }
        }

        // Calibration parity over 256 mixed states (varying A = 0, 1, 2, 4, 16, 64 with ties & signed zeros).
        let n_states = 256usize;
        let sizes = [0usize, 1, 2, 4, 16, 64];
        let mut rv = Vec::with_capacity(n_states);
        let mut cv = Vec::with_capacity(n_states);
        let mut rp = Vec::with_capacity(n_states);
        let mut cp = Vec::with_capacity(n_states);
        let mut rq = Vec::with_capacity(n_states);
        let mut cq = Vec::with_capacity(n_states);
        for i in 0..n_states {
            let a = sizes[i % sizes.len()];
            let ties = i % 3 == 0;
            rv.push(sample_f32(&mut rng, false));
            cv.push(sample_f32(&mut rng, false));
            rp.push((0..a).map(|_| sample_f32(&mut rng, ties)).collect::<Vec<_>>());
            cp.push((0..a).map(|_| sample_f32(&mut rng, ties)).collect::<Vec<_>>());
            if i % 11 == 0 && a > 0 {
                rq.push(vec![0.25; a]);
            } else {
                rq.push((0..a).map(|_| sample_f32(&mut rng, ties)).collect::<Vec<_>>());
            }
            if i % 13 == 0 && a > 0 {
                cq.push(vec![-0.5; a]);
            } else {
                cq.push((0..a).map(|_| sample_f32(&mut rng, ties)).collect::<Vec<_>>());
            }
        }
        let got = compute_calibration_metrics_with_scratch(&rv, &cv, &rp, &cp, &rq, &cq, &mut scratch)
            .unwrap();
        let expected = ref_old_calibration_metrics(&rv, &cv, &rp, &cp, &rq, &cq);
        assert_eq!(got.n_states, expected.n_states);
        assert_eq!(got.val_mae.to_bits(), expected.val_mae.to_bits());
        assert_eq!(got.val_max_err.to_bits(), expected.val_max_err.to_bits());
        assert_eq!(got.pol_cos.to_bits(), expected.pol_cos.to_bits());
        assert_eq!(got.pol_top1.to_bits(), expected.pol_top1.to_bits());
        assert_eq!(got.q_spearman.to_bits(), expected.q_spearman.to_bits());
        assert_eq!(got.q_top1.to_bits(), expected.q_top1.to_bits());
    }

    #[test]
    fn dapo_asymmetric_clip_and_zero_variance_group_filter() {
        // 1. Asymmetric clip [1 - 0.20, 1 + 0.28] = [0.80, 1.28]:
        //    Positive advantage with ratio=1.25 is NOT clipped (unlike symmetric PPO 1.20!),
        //    whereas ratio=1.50 IS clipped to 1.28.
        let old_lp = [-1.0f32, -1.0, -1.0, -1.0];
        let lp = [
            -1.0 + 1.25f32.ln(), // r = 1.25, adv = +1.0 -> unclipped: -1.25
            -1.0 + 1.50f32.ln(), // r = 1.50, adv = +1.0 -> clipped to 1.28: -1.28
            -1.0 + 0.60f32.ln(), // r = 0.60, adv = -1.0 -> clipped to 0.80: -min(-0.60, -0.80) = +0.80
            -1.0 + 0.60f32.ln(), // masked out -> ignored (even with huge adv)
        ];
        let adv = [1.0f32, 1.0, -1.0, 999.0];
        let mask = [1.0f32, 1.0, 1.0, 0.0];
        let loss = dapo_clipped_surrogate_loss(
            &lp,
            &old_lp,
            &adv,
            &mask,
            DAPO_DEFAULT_EPS_LOW,
            DAPO_DEFAULT_EPS_HIGH,
        );
        let expected = (-1.25f64 - 1.28 + 0.80) / 3.0;
        assert!(
            (loss as f64 - expected).abs() < 1e-5,
            "DAPO loss={loss}, expected={expected}"
        );

        // Compare against symmetric [0.20, 0.20] to confirm Clip-Higher actually permits r=1.25.
        let sym_loss = dapo_clipped_surrogate_loss(&lp, &old_lp, &adv, &mask, 0.20, 0.20);
        let expected_sym = (-1.20f64 - 1.20 + 0.80) / 3.0;
        assert!((sym_loss as f64 - expected_sym).abs() < 1e-5);
        assert!(loss < sym_loss, "Clip-Higher must yield lower loss on high-ratio positive adv");

        // All-masked returns 0.0; non-finite active rejected cleanly.
        assert_eq!(
            dapo_clipped_surrogate_loss_checked(&[f32::NAN], &[0.0], &[1.0], &[0.0], 0.2, 0.28)
                .unwrap(),
            0.0
        );
        assert!(
            dapo_clipped_surrogate_loss_checked(&[f32::NAN], &[0.0], &[1.0], &[1.0], 0.2, 0.28)
                .is_err()
        );
        assert!(
            dapo_clipped_surrogate_loss_checked(&[0.0], &[0.0, 0.0], &[1.0], &[1.0], 0.2, 0.28)
                .is_err()
        );

        // 2. Burn tensor parity when `burn-ndarray` is enabled.
        #[cfg(feature = "burn-ndarray")]
        {
            use burn_core::tensor::{Tensor, TensorData};
            use burn_ndarray::NdArray;
            type B = NdArray<f32>;
            let dev = Default::default();
            let b_loss = dapo_clipped_surrogate_loss_burn(
                Tensor::<B, 1>::from_data(TensorData::new(lp.to_vec(), [4]), &dev),
                Tensor::<B, 1>::from_data(TensorData::new(old_lp.to_vec(), [4]), &dev),
                Tensor::<B, 1>::from_data(TensorData::new(adv.to_vec(), [4]), &dev),
                Tensor::<B, 1>::from_data(TensorData::new(mask.to_vec(), [4]), &dev),
                DAPO_DEFAULT_EPS_LOW,
                DAPO_DEFAULT_EPS_HIGH,
            )
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0];
            assert!((b_loss - loss).abs() < 1e-6, "Burn DAPO {b_loss} != f32 {loss}");
        }

        // 3. Zero-variance rollout group filter (all-win, all-loss, constant large, NaN, singleton, valid).
        let mut scratch = Vec::with_capacity(16);
        let init_ptr = scratch.as_ptr();
        let init_cap = scratch.capacity();

        assert!(!filter_zero_variance_group(&[1.0, 1.0, 1.0, 1.0], 1e-6, &mut scratch));
        assert!(scratch.is_empty());
        assert!(!filter_zero_variance_group(&[0.0, 0.0, 0.0, 0.0], 1e-6, &mut scratch));
        assert!(scratch.is_empty());
        assert!(!filter_zero_variance_group(&[100.0, 100.0, 100.0], 1e-6, &mut scratch));
        assert!(!filter_zero_variance_group(&[1.0], 1e-6, &mut scratch));
        assert!(!filter_zero_variance_group(&[], 1e-6, &mut scratch));
        assert!(!filter_zero_variance_group(&[0.0, f32::NAN, 1.0], 1e-6, &mut scratch));

        assert!(filter_zero_variance_group(&[0.0, 1.0, 0.0, 1.0], 1e-6, &mut scratch));
        assert_eq!(scratch.len(), 4);
        assert_eq!(scratch.as_ptr(), init_ptr, "zero-alloc scratch reallocated");
        assert_eq!(scratch.capacity(), init_cap);
        let mean: f32 = scratch.iter().sum::<f32>() / 4.0;
        let var: f32 = scratch.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);
        assert!((var - 1.0).abs() < 1e-5);
        assert!((scratch[0] - (-1.0)).abs() < 1e-6);
        assert!((scratch[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    #[ignore = "Wave 40C Zen-5 interleaved native A/B calibration benchmark (1T + 16T)"]
    fn bench_wave40c_distill_calibration_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let n_states = 1024usize;
        let rounds = 9usize;

        for a in [4usize, 16, 64] {
            let mut state = 0x40C0_0001u64 ^ (a as u64);
            let mut next_f32 = || -> f32 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (state >> 32) as u32;
                if u % 17 == 0 {
                    0.25
                } else {
                    (u as f32 / u32::MAX as f32) * 4.0 - 2.0
                }
            };
            let rv: Vec<f32> = (0..n_states).map(|_| next_f32()).collect();
            let cv: Vec<f32> = (0..n_states).map(|_| next_f32()).collect();
            let rp: Vec<Vec<f32>> = (0..n_states).map(|_| (0..a).map(|_| next_f32()).collect()).collect();
            let cp: Vec<Vec<f32>> = (0..n_states).map(|_| (0..a).map(|_| next_f32()).collect()).collect();
            let rq: Vec<Vec<f32>> = (0..n_states).map(|_| (0..a).map(|_| next_f32()).collect()).collect();
            let cq: Vec<Vec<f32>> = (0..n_states).map(|_| (0..a).map(|_| next_f32()).collect()).collect();

            // Verify bit-exact parity before timing.
            let mut check_scratch = DistillScratch::with_capacity(a);
            let m_old = ref_old_calibration_metrics(&rv, &cv, &rp, &cp, &rq, &cq);
            let m_new = compute_calibration_metrics_with_scratch(&rv, &cv, &rp, &cp, &rq, &cq, &mut check_scratch).unwrap();
            assert_eq!(m_old, m_new, "parity mismatch at A={a}");

            let iters = match a {
                4 => 40usize,
                16 => 20usize,
                _ => 8usize,
            };

            for threads in [1usize, 16usize] {
                let mut old_us = Vec::with_capacity(rounds);
                let mut new_us = Vec::with_capacity(rounds);

                for r in 0..rounds {
                    let run_old = || {
                        let t0 = Instant::now();
                        if threads == 1 {
                            for _ in 0..iters {
                                black_box(ref_old_calibration_metrics(&rv, &cv, &rp, &cp, &rq, &cq));
                            }
                        } else {
                            std::thread::scope(|s| {
                                for _ in 0..threads {
                                    s.spawn(|| {
                                        for _ in 0..iters {
                                            black_box(ref_old_calibration_metrics(&rv, &cv, &rp, &cp, &rq, &cq));
                                        }
                                    });
                                }
                            });
                        }
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    let run_new = || {
                        let t0 = Instant::now();
                        if threads == 1 {
                            let mut scratch = DistillScratch::with_capacity(a);
                            for _ in 0..iters {
                                black_box(
                                    compute_calibration_metrics_with_scratch(
                                        &rv, &cv, &rp, &cp, &rq, &cq, &mut scratch,
                                    )
                                    .unwrap(),
                                );
                            }
                        } else {
                            std::thread::scope(|s| {
                                for _ in 0..threads {
                                    s.spawn(|| {
                                        let mut scratch = DistillScratch::with_capacity(a);
                                        for _ in 0..iters {
                                            black_box(
                                                compute_calibration_metrics_with_scratch(
                                                    &rv, &cv, &rp, &cp, &rq, &cq, &mut scratch,
                                                )
                                                .unwrap(),
                                            );
                                        }
                                    });
                                }
                            });
                        }
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };

                    if r % 2 == 0 {
                        old_us.push(run_old());
                        new_us.push(run_new());
                    } else {
                        new_us.push(run_new());
                        old_us.push(run_old());
                    }
                }
                old_us.sort_by(f64::total_cmp);
                new_us.sort_by(f64::total_cmp);
                let med_old = old_us[rounds / 2];
                let med_new = new_us[rounds / 2];
                let speedup = med_old / med_new;
                println!(
                    "WAVE40C_AB threads={threads:>2} A={a:>2} states={n_states} old_us={med_old:8.2} new_us={med_new:8.2} speedup={speedup:5.2}x"
                );
            }
        }
    }

    #[test]
    fn wave45b_cpu_dapo_f64_rejects_overflowing_f32_loss() {
        let err = dapo_clipped_surrogate_loss_checked(
            &[0.0f32],
            &[-20.0f32],
            &[-1e31f32],
            &[1.0f32],
            0.2,
            0.28,
        )
        .expect_err("unrepresentable f32 DAPO loss must return Err(NonFinite), not Ok(+Inf)");
        assert!(matches!(err, DistillError::NonFinite { .. }), "got {err:?}");
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave45b_burn_dapo_sanitizes_inactive_nan_fwd_and_bwd() {
        use burn_autodiff::Autodiff;
        use burn_core::tensor::{Tensor, TensorData};
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let dev = Default::default();

        // Single inactive NaN lane: forward == 0.0 AND gradient == 0.0 (no NaN*0 poisoning).
        let lp = Tensor::<B, 1>::from_data(TensorData::new(vec![0.5f32], [1]), &dev).require_grad();
        let olp = Tensor::<B, 1>::from_data(TensorData::new(vec![f32::INFINITY], [1]), &dev);
        let adv = Tensor::<B, 1>::from_data(TensorData::new(vec![f32::NAN], [1]), &dev);
        let mask = Tensor::<B, 1>::from_data(TensorData::new(vec![0.0f32], [1]), &dev);
        let loss = dapo_clipped_surrogate_loss_burn(lp.clone(), olp, adv, mask, 0.2, 0.28);
        let loss_v = loss.clone().inner().into_data().to_vec::<f32>().unwrap();
        assert_eq!(loss_v, vec![0.0f32]);
        let grads = loss.backward();
        let g_lp = lp.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
        assert_eq!(g_lp, vec![0.0f32]);

        // Mixed active + inactive NaN lanes match CPU checked DAPO and zero inactive grad.
        let lp2 = Tensor::<B, 1>::from_data(TensorData::new(vec![-0.4f32, f32::NAN], [2]), &dev)
            .require_grad();
        let olp2 = Tensor::<B, 1>::from_data(TensorData::new(vec![-0.5f32, f32::NAN], [2]), &dev);
        let adv2 = Tensor::<B, 1>::from_data(TensorData::new(vec![1.25f32, f32::NAN], [2]), &dev);
        let mask2 = Tensor::<B, 1>::from_data(TensorData::new(vec![1.0f32, 0.0f32], [2]), &dev);
        let loss2 = dapo_clipped_surrogate_loss_burn(lp2.clone(), olp2, adv2, mask2, 0.2, 0.28);
        let cpu_ref =
            dapo_clipped_surrogate_loss_checked(&[-0.4], &[-0.5], &[1.25], &[1.0], 0.2, 0.28)
                .unwrap();
        let lv2 = loss2.clone().inner().into_data().to_vec::<f32>().unwrap()[0];
        assert!((lv2 - cpu_ref).abs() < 1e-6, "lv2={lv2} ref={cpu_ref}");
        let grads2 = loss2.backward();
        let g_lp2 = lp2.grad(&grads2).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(g_lp2[0].is_finite() && g_lp2[0] != 0.0);
        assert_eq!(g_lp2[1], 0.0f32);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    #[should_panic(expected = "dims")]
    fn wave45b_burn_dapo_rejects_broadcast_shape_mismatch() {
        use burn_core::tensor::{Tensor, TensorData};
        use burn_ndarray::NdArray;
        type B = NdArray<f32>;
        let dev = Default::default();
        let lp = Tensor::<B, 1>::from_data(TensorData::new(vec![0.1f32, 0.2], [2]), &dev);
        let olp = Tensor::<B, 1>::from_data(TensorData::new(vec![0.1f32], [1]), &dev);
        let adv = Tensor::<B, 1>::from_data(TensorData::new(vec![1.0f32, 1.0], [2]), &dev);
        let mask = Tensor::<B, 1>::from_data(TensorData::new(vec![1.0f32, 1.0], [2]), &dev);
        let _ = dapo_clipped_surrogate_loss_burn(lp, olp, adv, mask, 0.2, 0.28);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    #[should_panic(expected = "invalid eps")]
    fn wave45b_burn_dapo_rejects_negative_or_nan_eps() {
        use burn_core::tensor::{Tensor, TensorData};
        use burn_ndarray::NdArray;
        type B = NdArray<f32>;
        let dev = Default::default();
        let t = Tensor::<B, 1>::from_data(TensorData::new(vec![0.1f32], [1]), &dev);
        let _ = dapo_clipped_surrogate_loss_burn(t.clone(), t.clone(), t.clone(), t, -0.1, 0.2);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave45c_burn_dapo_extreme_finite_adv_avoids_sum_overflow_and_rejects_non_finite_mask() {
        use burn_autodiff::Autodiff;
        use burn_core::tensor::{Tensor, TensorData};
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let dev = Default::default();

        // 1. Two active entries with adv = -2e38, lp = old_lp = 0.0 -> sum would overflow f32
        //    if computed before dividing by active_count; dividing first yields exact 2e38!
        let lp = Tensor::<B, 1>::from_data(TensorData::new(vec![0.0f32, 0.0f32], [2]), &dev)
            .require_grad();
        let olp = Tensor::<B, 1>::from_data(TensorData::new(vec![0.0f32, 0.0f32], [2]), &dev);
        let adv =
            Tensor::<B, 1>::from_data(TensorData::new(vec![-2e38f32, -2e38f32], [2]), &dev);
        let mask = Tensor::<B, 1>::from_data(TensorData::new(vec![1.0f32, 1.0f32], [2]), &dev);
        let loss = dapo_clipped_surrogate_loss_burn(lp.clone(), olp, adv, mask, 0.2, 0.28);
        let burn_val = loss.clone().inner().into_data().to_vec::<f32>().unwrap()[0];
        let cpu_val = dapo_clipped_surrogate_loss_checked(
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[-2e38, -2e38],
            &[1.0, 1.0],
            0.2,
            0.28,
        )
        .unwrap();
        assert_eq!(burn_val, 2e38f32, "expected exact finite 2e38, got {burn_val}");
        assert_eq!(burn_val, cpu_val, "burn {burn_val} != cpu {cpu_val}");
        let grads = loss.backward();
        let g_lp = lp.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(g_lp.iter().all(|v| v.is_finite()), "non-finite grad: {g_lp:?}");

        // 2. Non-finite masks (NaN, +Inf, -Inf) must be rejected consistently with CPU checked DAPO.
        for bad_mask in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let z = Tensor::<NdArray<f32>, 1>::from_data(TensorData::new(vec![0.0f32], [1]), &dev);
                let m = Tensor::<NdArray<f32>, 1>::from_data(TensorData::new(vec![bad_mask], [1]), &dev);
                let _ = dapo_clipped_surrogate_loss_burn(z.clone(), z.clone(), z, m, 0.2, 0.28);
            }));
            assert!(
                res.is_err(),
                "expected panic on non-finite mask {bad_mask}"
            );
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn dapo_burn_unchecked_matches_checked_on_finite_masks() {
        use burn_autodiff::Autodiff;
        use burn_core::tensor::{Tensor, TensorData};
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let dev = Default::default();

        let lp_v = vec![-1.2f32, -0.5, f32::NAN, -2.1, -0.3];
        let olp_v = vec![-1.0f32, -0.8, -0.4, -1.9, -0.7];
        let adv_v = vec![1.5f32, -0.9, f32::INFINITY, 2.0, -1.3];
        let mask_v = vec![1.0f32, 1.0, 0.0, 1.0, 1.0];

        let lp_c = Tensor::<B, 1>::from_data(TensorData::new(lp_v.clone(), [5]), &dev).require_grad();
        let olp_c = Tensor::<B, 1>::from_data(TensorData::new(olp_v.clone(), [5]), &dev);
        let adv_c = Tensor::<B, 1>::from_data(TensorData::new(adv_v.clone(), [5]), &dev);
        let m_c = Tensor::<B, 1>::from_data(TensorData::new(mask_v.clone(), [5]), &dev);
        let loss_c = dapo_clipped_surrogate_loss_burn(lp_c.clone(), olp_c, adv_c, m_c, 0.2, 0.28);
        let val_c = loss_c.clone().inner().into_data().to_vec::<f32>().unwrap()[0];
        let grad_c = lp_c.grad(&loss_c.backward()).unwrap().into_data().to_vec::<f32>().unwrap();

        let lp_u = Tensor::<B, 1>::from_data(TensorData::new(lp_v, [5]), &dev).require_grad();
        let olp_u = Tensor::<B, 1>::from_data(TensorData::new(olp_v, [5]), &dev);
        let adv_u = Tensor::<B, 1>::from_data(TensorData::new(adv_v, [5]), &dev);
        let m_u = Tensor::<B, 1>::from_data(TensorData::new(mask_v, [5]), &dev);
        let loss_u = dapo_clipped_surrogate_loss_burn_unchecked(lp_u.clone(), olp_u, adv_u, m_u, 0.2, 0.28);
        let val_u = loss_u.clone().inner().into_data().to_vec::<f32>().unwrap()[0];
        let grad_u = lp_u.grad(&loss_u.backward()).unwrap().into_data().to_vec::<f32>().unwrap();

        assert_eq!(val_u.to_bits(), val_c.to_bits());
        assert_eq!(
            grad_u.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            grad_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
