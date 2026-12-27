//! Strict Champion Gating and structured JSONL telemetry writer.

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Strict Champion Gate: promotes a new checkpoint only when held-out eval score strictly
/// exceeds `best_score + min_delta`, protecting production weights from late-training drift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChampionGate {
    pub best_score: f32,
    pub best_iter: usize,
    pub min_delta: f32,
    pub promotions: usize,
}

impl Default for ChampionGate {
    fn default() -> Self {
        Self::new(f32::NEG_INFINITY, 0.0)
    }
}

impl ChampionGate {
    pub fn new(initial_best: f32, min_delta: f32) -> Self {
        Self {
            best_score: initial_best,
            best_iter: 0,
            min_delta: min_delta.max(0.0),
            promotions: 0,
        }
    }

    /// Returns `true` if `candidate_score` strictly beats the champion and updates internal state.
    pub fn check_and_promote(&mut self, iter: usize, candidate_score: f32) -> bool {
        if !candidate_score.is_finite() {
            return false;
        }
        let threshold = if self.best_score.is_finite() {
            self.best_score + self.min_delta
        } else {
            f32::NEG_INFINITY
        };
        if candidate_score > threshold {
            self.best_score = candidate_score;
            self.best_iter = iter;
            self.promotions += 1;
            true
        } else {
            false
        }
    }
}

/// Compact per-iteration training & evaluation metrics serialized as one JSONL line.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IterTelemetry {
    pub iter: usize,
    pub eps_per_s: f32,
    pub cpu_rollout_ms: f32,
    pub trainer_ms: f32,
    pub transitions_added: usize,
    pub sibling_pairs_added: usize,
    pub eval_score: f32,
    pub best_score: f32,
    pub win_rate: f32,
    pub loss_total: f32,
    pub loss_prior: f32,
    pub loss_hl: f32,
    pub loss_rank: f32,
    pub moe_entropy: f32,
    pub overlapped: bool,
    pub promoted: bool,
}

/// Append-only JSONL telemetry writer (creates parent directories automatically).
#[derive(Debug, Clone)]
pub struct TelemetryWriter {
    path: PathBuf,
}

impl TelemetryWriter {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, record: &IterTelemetry) -> io::Result<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(record)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        writeln!(file, "{line}")
    }
}
