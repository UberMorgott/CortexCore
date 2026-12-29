//! Minimal end-to-end tactical 5x5 Grid Duel proving the full CortexCore stack:
//! `cortex-env` -> SIMD `cortex-nn` (`.cbin` roundtrip + latency bench) ->
//! `cortex-search` (`BeamSearch` + KataGo Playout Cap + `HybridEvaluator`) ->
//! `cortex-train` (overlapped Rayon self-play + `ReplayRing` + `SiblingPairReplay`
//! + `DynamicTaskWeights` + `ChampionGate` + `LoadBalancer` + JSONL telemetry).

use std::sync::Arc;
use std::time::Duration;

use cortex_env::{Env, EvalScore, Evaluator, FeatureEncoder, FeatureSchema, SplitMix64, TerminalMetrics};
use cortex_nn::{CpuNet, ModelConfig};
use cortex_search::{BeamConfig, CpuNetEvaluator, HybridEvaluator};
use cortex_train::{
    ChampionGate, DynamicTaskWeights, IterTelemetry, LoadBalancer, ReplayBatch, ReplayRing,
    ReplayScratch, SelfPlayConfig, SiblingPairBatch, SiblingPairReplay, TelemetryWriter,
    bench_cpu_net, run_iteration_consuming,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum DuelAction {
    Move(i8, i8),
    Shoot,
    Heal,
}

/// Tiny 5x5 tactical duel: player unit vs deterministic enemy with cover at (2, 2).
#[derive(Clone)]
struct GridDuel {
    px: i8,
    py: i8,
    php: i16,
    ex: i8,
    ey: i8,
    ehp: i16,
    heals: u8,
    turn: u8,
}

impl GridDuel {
    fn from_seed(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self {
            px: rng.gen_range_usize(2) as i8,
            py: rng.gen_range_usize(5) as i8,
            php: 10,
            ex: 3 + rng.gen_range_usize(2) as i8,
            ey: rng.gen_range_usize(5) as i8,
            ehp: 10,
            heals: 1,
            turn: 0,
        }
    }

    fn dist(&self) -> i32 {
        (self.px - self.ex).abs().max((self.py - self.ey).abs()) as i32
    }

    fn in_cover(x: i8, y: i8) -> bool {
        x == 2 && (y == 1 || y == 2 || y == 3)
    }
}

impl Env for GridDuel {
    type Action = DuelAction;
    type Goal = ();

    fn legal_actions(&self) -> Vec<DuelAction> {
        if self.is_terminal() {
            return Vec::new();
        }
        let mut acts = Vec::with_capacity(6);
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (self.px + dx, self.py + dy);
            if (0..5).contains(&nx) && (0..5).contains(&ny) && (nx, ny) != (self.ex, self.ey) {
                acts.push(DuelAction::Move(dx, dy));
            }
        }
        if self.dist() <= 3 {
            acts.push(DuelAction::Shoot);
        }
        if self.heals > 0 && self.php < 10 {
            acts.push(DuelAction::Heal);
        }
        acts
    }

    fn apply(&mut self, action: &DuelAction) -> Result<(), &'static str> {
        match *action {
            DuelAction::Move(dx, dy) => {
                self.px = (self.px + dx).clamp(0, 4);
                self.py = (self.py + dy).clamp(0, 4);
            }
            DuelAction::Shoot => {
                let dmg = if Self::in_cover(self.ex, self.ey) { 2 } else { 4 };
                self.ehp = (self.ehp - dmg).max(0);
            }
            DuelAction::Heal => {
                self.php = (self.php + 4).min(10);
                self.heals = self.heals.saturating_sub(1);
            }
        }
        // Enemy response if still alive.
        if self.ehp > 0 {
            if self.dist() <= 3 {
                let dmg = if Self::in_cover(self.px, self.py) { 1 } else { 3 };
                self.php = (self.php - dmg).max(0);
            } else {
                let step_x = (self.px - self.ex).signum();
                let step_y = (self.py - self.ey).signum();
                let (nx, ny) = (self.ex + step_x, self.ey + step_y);
                if (nx, ny) != (self.px, self.py) {
                    self.ex = nx;
                    self.ey = ny;
                }
            }
        }
        self.turn += 1;
        Ok(())
    }

    fn is_terminal(&self) -> bool {
        self.php <= 0 || self.ehp <= 0 || self.turn >= 14
    }

    fn terminal_metrics(&self) -> TerminalMetrics {
        let win = self.ehp <= 0 && self.php > 0;
        let score = if win {
            60.0 + self.php as f32 * 4.0
        } else {
            (self.php as f32 - self.ehp as f32 + 10.0).clamp(0.0, 40.0)
        };
        let value = (score / 50.0 - 1.0).clamp(-1.0, 1.0);
        TerminalMetrics {
            value,
            score,
            aux_targets: vec![if win { 1.0 } else { 0.0 }, self.php as f32 / 10.0],
            aux_masks: vec![1.0, 1.0],
            is_win: win,
            is_catastrophe: self.php <= 0,
            bucket: 0,
        }
    }

    fn state_hash(&self) -> u64 {
        ((self.heals as u64) << 56)
            ^ ((self.turn as u64) << 48)
            ^ ((self.px as u64) << 40)
            ^ ((self.py as u64) << 32)
            ^ ((self.php as u64) << 24)
            ^ ((self.ex as u64) << 16)
            ^ ((self.ey as u64) << 8)
            ^ (self.ehp as u64)
    }

    fn default_goal(&self) {}

    fn is_safety_action(&self, action: &DuelAction) -> bool {
        matches!(action, DuelAction::Heal)
    }
}

#[derive(Clone, Copy)]
struct DuelEncoder;

impl FeatureEncoder<GridDuel> for DuelEncoder {
    fn schema(&self) -> FeatureSchema {
        FeatureSchema::new("grid_duel_v1", 16, 8, 4)
    }

    fn encode_state(
        &self,
        s: &GridDuel,
        _goal: &(),
        entities_out: &mut Vec<f32>,
        goal_out: &mut Vec<f32>,
    ) -> usize {
        entities_out.clear();
        // Token 0: GlobalSummary (macro HP delta, distance, turn progress, cover advantage).
        entities_out.extend_from_slice(&[
            1.0,
            (s.php - s.ehp) as f32 / 10.0,
            s.dist() as f32 / 4.0,
            s.turn as f32 / 14.0,
            if GridDuel::in_cover(s.px, s.py) { 1.0 } else { 0.0 },
            if GridDuel::in_cover(s.ex, s.ey) { 1.0 } else { 0.0 },
            s.heals as f32,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]);
        // Token 1: Player entity; Token 2: Enemy entity.
        for (tag, x, y, hp) in [(1.0f32, s.px, s.py, s.php), (-1.0f32, s.ex, s.ey, s.ehp)] {
            entities_out.extend_from_slice(&[
                0.0, tag, x as f32 / 4.0, y as f32 / 4.0, hp as f32 / 10.0,
                if GridDuel::in_cover(x, y) { 1.0 } else { 0.0 },
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]);
        }
        goal_out.clear();
        goal_out.extend_from_slice(&[1.0, 0.5, 0.25, 0.0]);
        3
    }

    fn preencode_goal_hash(&self, _state: &GridDuel, _goal: &()) -> Option<u64> {
        Some(self.goal_hash(&[1.0, 0.5, 0.25, 0.0]))
    }

    fn encode_actions(&self, s: &GridDuel, actions: &[DuelAction], out: &mut Vec<f32>) {
        out.clear();
        for a in actions {
            match *a {
                DuelAction::Move(dx, dy) => {
                    let cov = if GridDuel::in_cover(s.px + dx, s.py + dy) { 1.0 } else { 0.0 };
                    out.extend_from_slice(&[1.0, 0.0, 0.0, dx as f32, dy as f32, cov, 0.0, 0.0]);
                }
                DuelAction::Shoot => {
                    out.extend_from_slice(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, s.ehp as f32 / 10.0, 0.0]);
                }
                DuelAction::Heal => {
                    out.extend_from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, s.php as f32 / 10.0, 1.0]);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct DuelHeuristic;

impl Evaluator<GridDuel> for DuelHeuristic {
    fn eval_state(&self, s: &GridDuel, _goal: &()) -> EvalScore {
        if s.is_terminal() {
            let tm = s.terminal_metrics();
            return EvalScore::with_aux(tm.value * 100.0, tm.value * 100.0, &tm.aux_targets);
        }
        let cov_bonus = if GridDuel::in_cover(s.px, s.py) { 10.0 } else { 0.0 };
        let v = (s.php - s.ehp) as f32 * 8.0 + cov_bonus - s.dist() as f32 * 2.5;
        EvalScore::with_aux(v, v, &[0.5, s.php as f32 / 10.0])
    }

    fn prior_actions(&self, s: &GridDuel, actions: &[DuelAction], _g: &(), out: &mut Vec<f32>) {
        out.clear();
        for a in actions {
            let score = match *a {
                DuelAction::Shoot => 3.0,
                DuelAction::Heal if s.php <= 5 => 3.5,
                DuelAction::Heal => 0.2,
                DuelAction::Move(dx, dy) => {
                    if GridDuel::in_cover(s.px + dx, s.py + dy) { 2.0 } else { 0.5 }
                }
            };
            out.push(score);
        }
    }
}

fn main() {
    let schema = DuelEncoder.schema();
    let cfg = ModelConfig::from_schema(schema, 2);
    let net = Arc::new(CpuNet::deterministic_init(cfg, 42).expect("valid config"));

    // 1. Verify .cbin bit-exact save/load + schema_hash check.
    let ckpt = std::env::temp_dir().join("grid_duel_v1.cbin");
    net.save_cbin(&ckpt).expect("save cbin");
    let loaded = CpuNet::load_cbin(&ckpt, Some(schema.schema_hash)).expect("load cbin");
    assert_eq!(loaded.weights(), net.weights());
    let _ = std::fs::remove_file(&ckpt);

    // 2. Micro-benchmark SIMD CpuNet latency (eval_state + batched 16-action prior_actions).
    let bench = bench_cpu_net(&net, 16, 16, 2000);
    println!(
        "[CpuNet Bench] tier={} params={} (N={}, A={}) | eval_state={:.2} us | prior_batch={:.2} us",
        bench.tier.name(),
        bench.param_count,
        bench.n_entities,
        bench.n_actions,
        bench.eval_state_us,
        bench.prior_batch_us,
    );

    // 3. Overlapped Rayon CPU self-play + async trainer loop with KataGo Playout Cap + ReST.
    let nn_eval = CpuNetEvaluator::new(Arc::clone(&net), DuelEncoder, 100.0);
    let hybrid = HybridEvaluator::new(DuelHeuristic, nn_eval, 0.20);
    let beam_cfg = BeamConfig::selfplay_fast();
    let sp_cfg = SelfPlayConfig {
        max_steps: 20,
        value_bins: cfg.value_bins,
        rest_min_score: 40.0,
        ..SelfPlayConfig::default()
    };

    let mut replay = ReplayRing::new(1, 16_384, schema.entity_dim, schema.action_dim, schema.goal_dim, cfg.value_bins, 2, 16);
    let mut pair_replay = SiblingPairReplay::new(8_192, schema.entity_dim, schema.goal_dim, 0.5, 0.5);
    let mut task_weights = DynamicTaskWeights::new(3);
    let mut gate = ChampionGate::default();
    let mut lb = LoadBalancer::new(128, 32, 32, 512, 8, 128);
    let telemetry_path = std::env::temp_dir().join("grid_duel_metrics.jsonl");
    let _ = std::fs::remove_file(&telemetry_path);
    let telemetry = TelemetryWriter::new(&telemetry_path);

    let mut total_ep = 0usize;
    let mut total_cpu_ms = 0.0f32;
    let mut sample_batch = ReplayBatch::default();
    let mut pair_batch = SiblingPairBatch::default();
    let mut replay_scratch = ReplayScratch::new();
    for iter in 1..=4 {
        let seeds: Vec<u64> = (0..lb.episodes_per_iter)
            .map(|i| (iter as u64) * 10_000 + i as u64)
            .collect();
        let overlap = iter >= 2;
        let mut rng = SplitMix64::new(iter as u64 * 97);

        let (batch, (loss_tot, active_masks), train_ms, tr_add, sp_add) = run_iteration_consuming(
            overlap,
            &seeds,
            &GridDuel::from_seed,
            &DuelEncoder,
            &hybrid,
            &beam_cfg,
            &sp_cfg,
            &mut replay,
            &mut pair_replay,
            |ring, pairs| {
                // Sample real fixed-shape GPU batches reusing scratch/output buffers.
                ring.sample_batch_with_min_n_into(64, 0, &mut rng, &mut sample_batch, &mut replay_scratch);
                if !pairs.is_empty() {
                    pairs.sample_batch_with_min_n_into(16, 0, &mut rng, &mut pair_batch, &mut replay_scratch);
                }
                std::thread::sleep(Duration::from_millis(5));
                (0.5 / iter as f32, sample_batch.active_counts)
            },
        );

        task_weights.update(&[loss_tot * 0.6, loss_tot * 0.3, loss_tot * 0.1], &active_masks);
        let promoted = gate.check_and_promote(iter, batch.mean_score);
        let ratio = lb.observe_and_rebalance(batch.elapsed_ms, train_ms);

        telemetry
            .append(&IterTelemetry {
                iter,
                eps_per_s: batch.eps_per_s(),
                cpu_rollout_ms: batch.elapsed_ms,
                trainer_ms: train_ms,
                transitions_added: tr_add,
                sibling_pairs_added: sp_add,
                eval_score: batch.mean_score,
                best_score: gate.best_score,
                win_rate: batch.win_rate(),
                loss_total: loss_tot,
                overlapped: overlap,
                promoted,
                ..Default::default()
            })
            .expect("append telemetry");

        total_ep += batch.episodes;
        total_cpu_ms += batch.elapsed_ms;
        println!(
            "iter={iter} ovl={overlap:<5} ep={} ({:.0} ep/s) | full/fast={}/{} | tr+={tr_add} sib+={sp_add} | score={:.1} win={:.0}% | cpu/tr={ratio:.2} | w={:.2?} {}",
            batch.episodes,
            batch.eps_per_s(),
            batch.full_beam_steps,
            batch.fast_steps,
            batch.mean_score,
            batch.win_rate() * 100.0,
            task_weights.weights(),
            if promoted { "[CHAMPION]" } else { "" },
        );
    }

    let _ = std::fs::remove_file(&telemetry_path);
    println!(
        "[Summary] total_ep={total_ep} avg_throughput={:.0} ep/s | replay={} pairs={} | best_score={:.1}",
        total_ep as f32 / (total_cpu_ms / 1000.0).max(1e-5),
        replay.len(),
        pair_replay.len(),
        gate.best_score,
    );
}
