//! Mandatory Wave-9 acceptance proof tests:
//! 1. 4-stage PoE Crafting Stochastic MDP (`ChanceEnv` with budget-in-state, Alt-spam / Regal /
//!    Exalt / Annul / Vaal / Stop, variable currency costs, rare brick outcome, target-hit reward):
//!    exact Dynamic Programming (Value Iteration) ground truth vs Exact-mode `StochasticMcts` and
//!    `GumbelSearch::search_chance` (`|Q - V*| < 0.02` and exact DP-optimal root action).
//! 2. Sampled-mode with `max_k < num_outcomes` (triggering the aggregate tail bucket) accurately
//!    reflecting a rare 5% catastrophic brick outcome (proving the old `mcts.rs` cap bug is dead).

use cortex_env::{ChanceEnv, Env, EvalScore, Evaluator, OutcomeMode, SplitMix64, TerminalMetrics};
use cortex_search::{GumbelConfig, GumbelSearch, StochasticMcts, StochasticMctsConfig};

// ---------------------------------------------------------------------------
// 4-Stage PoE Crafting Stochastic MDP (Exact DP Ground Truth)
// ---------------------------------------------------------------------------

const MAX_BUDGET: u8 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
enum CraftStage {
    Stage0Base = 0,
    Stage1MagicHit = 1,
    Stage2RareJunk = 2,
    Stage2RareGood = 3,
    Stage3RareReady = 4,
    DoneBase = 5,
    DoneMagic = 6,
    DoneRareJunk = 7,
    DoneRare2 = 8,
    DoneRare3 = 9,
    DoneJackpot = 10,
    DoneBricked = 11,
}

impl CraftStage {
    const NUM_STATES: usize = 12;

    #[inline]
    fn is_terminal(self) -> bool {
        (self as u8) >= (CraftStage::DoneBase as u8)
    }

    #[inline]
    fn terminal_reward(self) -> f32 {
        match self {
            CraftStage::DoneBase => 0.0,
            CraftStage::DoneMagic => 5.0,
            CraftStage::DoneRareJunk => 3.0,
            CraftStage::DoneRare2 => 14.0,
            CraftStage::DoneRare3 => 24.0,
            CraftStage::DoneJackpot => 44.0,
            CraftStage::DoneBricked => -10.0,
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum CraftAction {
    AltSpam = 0,
    Regal = 1,
    Annul = 2,
    Exalt = 3,
    Vaal = 4,
    Stop = 5,
}

impl CraftAction {
    #[inline]
    fn cost_u8(self) -> u8 {
        match self {
            CraftAction::AltSpam => 1,
            CraftAction::Regal => 2,
            CraftAction::Annul => 2,
            CraftAction::Exalt => 3,
            CraftAction::Vaal => 1,
            CraftAction::Stop => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PoeCraftMdp {
    stage: CraftStage,
    budget: u8,
}

impl Env for PoeCraftMdp {
    type Action = CraftAction;
    type Goal = ();

    fn legal_actions_into(&self, out: &mut Vec<CraftAction>) {
        out.clear();
        if self.stage.is_terminal() {
            return;
        }
        match self.stage {
            CraftStage::Stage0Base => {
                if self.budget >= CraftAction::AltSpam.cost_u8() {
                    out.push(CraftAction::AltSpam);
                }
                out.push(CraftAction::Stop);
            }
            CraftStage::Stage1MagicHit => {
                if self.budget >= CraftAction::Regal.cost_u8() {
                    out.push(CraftAction::Regal);
                }
                out.push(CraftAction::Stop);
            }
            CraftStage::Stage2RareJunk => {
                if self.budget >= CraftAction::Annul.cost_u8() {
                    out.push(CraftAction::Annul);
                }
                if self.budget >= CraftAction::Exalt.cost_u8() {
                    out.push(CraftAction::Exalt);
                }
                out.push(CraftAction::Stop);
            }
            CraftStage::Stage2RareGood => {
                if self.budget >= CraftAction::Exalt.cost_u8() {
                    out.push(CraftAction::Exalt);
                }
                out.push(CraftAction::Stop);
            }
            CraftStage::Stage3RareReady => {
                if self.budget >= CraftAction::Vaal.cost_u8() {
                    out.push(CraftAction::Vaal);
                }
                out.push(CraftAction::Stop);
            }
            _ => {}
        }
    }

    fn apply(&mut self, action: &CraftAction) -> Result<(), &'static str> {
        let mut rng = self.state_hash() ^ 0x1234_5678;
        let o = self.sample_outcome(action, &mut rng);
        self.apply_outcome(action, o);
        Ok(())
    }

    fn is_terminal(&self) -> bool {
        self.stage.is_terminal()
    }

    fn terminal_metrics(&self) -> TerminalMetrics {
        let r = self.stage.terminal_reward();
        TerminalMetrics {
            value: r,
            score: r,
            is_win: matches!(self.stage, CraftStage::DoneJackpot | CraftStage::DoneRare3),
            is_catastrophe: self.stage == CraftStage::DoneBricked,
            ..Default::default()
        }
    }

    fn state_hash(&self) -> u64 {
        ((self.stage as u64) << 8) | (self.budget as u64)
    }

    fn default_goal(&self) {}

    fn is_safety_action(&self, action: &CraftAction) -> bool {
        *action == CraftAction::Stop
    }
}

impl ChanceEnv for PoeCraftMdp {
    type Outcome = CraftStage;

    fn action_cost(&self, action: &CraftAction) -> f32 {
        action.cost_u8() as f32
    }

    fn outcomes_into(
        &self,
        action: &CraftAction,
        out: &mut Vec<(CraftStage, f32)>,
    ) -> OutcomeMode {
        out.clear();
        match (self.stage, *action) {
            (CraftStage::Stage0Base, CraftAction::AltSpam) => {
                out.push((CraftStage::Stage1MagicHit, 0.40));
                out.push((CraftStage::Stage0Base, 0.60));
            }
            (CraftStage::Stage0Base, CraftAction::Stop) => out.push((CraftStage::DoneBase, 1.0)),

            (CraftStage::Stage1MagicHit, CraftAction::Regal) => {
                out.push((CraftStage::Stage2RareGood, 0.45));
                out.push((CraftStage::Stage2RareJunk, 0.50));
                out.push((CraftStage::DoneBricked, 0.05));
            }
            (CraftStage::Stage1MagicHit, CraftAction::Stop) => {
                out.push((CraftStage::DoneMagic, 1.0))
            }

            (CraftStage::Stage2RareJunk, CraftAction::Annul) => {
                out.push((CraftStage::Stage1MagicHit, 0.50));
                out.push((CraftStage::Stage0Base, 0.45));
                out.push((CraftStage::DoneBricked, 0.05));
            }
            (CraftStage::Stage2RareJunk, CraftAction::Exalt) => {
                out.push((CraftStage::Stage3RareReady, 0.30));
                out.push((CraftStage::Stage2RareJunk, 0.65));
                out.push((CraftStage::DoneBricked, 0.05));
            }
            (CraftStage::Stage2RareJunk, CraftAction::Stop) => {
                out.push((CraftStage::DoneRareJunk, 1.0))
            }

            (CraftStage::Stage2RareGood, CraftAction::Exalt) => {
                out.push((CraftStage::Stage3RareReady, 0.60));
                out.push((CraftStage::Stage2RareJunk, 0.35));
                out.push((CraftStage::DoneBricked, 0.05));
            }
            (CraftStage::Stage2RareGood, CraftAction::Stop) => {
                out.push((CraftStage::DoneRare2, 1.0))
            }

            (CraftStage::Stage3RareReady, CraftAction::Vaal) => {
                out.push((CraftStage::DoneJackpot, 0.25));
                out.push((CraftStage::DoneRare3, 0.65));
                out.push((CraftStage::DoneBricked, 0.10));
            }
            (CraftStage::Stage3RareReady, CraftAction::Stop) => {
                out.push((CraftStage::DoneRare3, 1.0))
            }

            _ => out.push((self.stage, 1.0)),
        }
        OutcomeMode::Exact
    }

    fn sample_outcome(&self, action: &CraftAction, rng: &mut u64) -> CraftStage {
        let mut u = SplitMix64::step_f32(rng);
        let mut buf = Vec::with_capacity(4);
        self.outcomes_into(action, &mut buf);
        for &(st, p) in &buf {
            u -= p;
            if u <= 0.0 {
                return st;
            }
        }
        buf.last().map_or(self.stage, |&(st, _)| st)
    }

    fn apply_outcome(&mut self, action: &CraftAction, outcome: CraftStage) {
        self.budget = self.budget.saturating_sub(action.cost_u8());
        self.stage = outcome;
    }
}

/// Neutral heuristic: returns exact reward on terminal states and `0.0` on non-terminal states,
/// forcing search to discover multi-stage optimal craft values purely from tree backup.
struct TerminalOnlyEval;

impl Evaluator<PoeCraftMdp> for TerminalOnlyEval {
    fn eval_state(&self, state: &PoeCraftMdp, _goal: &()) -> EvalScore {
        EvalScore::scalar(if state.is_terminal() {
            state.stage.terminal_reward()
        } else {
            0.0
        })
    }

    fn prior_actions(
        &self,
        _state: &PoeCraftMdp,
        actions: &[CraftAction],
        _goal: &(),
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.resize(actions.len(), 0.0);
    }
}

/// Exhaustive Value Iteration DP solver over `(CraftStage, budget <= MAX_BUDGET)`.
fn solve_poe_craft_dp() -> (
    [[f64; (MAX_BUDGET as usize) + 1]; CraftStage::NUM_STATES],
    [[Option<CraftAction>; (MAX_BUDGET as usize) + 1]; CraftStage::NUM_STATES],
) {
    let mut v = [[0.0f64; (MAX_BUDGET as usize) + 1]; CraftStage::NUM_STATES];
    let mut best_a = [[None; (MAX_BUDGET as usize) + 1]; CraftStage::NUM_STATES];

    let all_stages = [
        CraftStage::Stage0Base,
        CraftStage::Stage1MagicHit,
        CraftStage::Stage2RareJunk,
        CraftStage::Stage2RareGood,
        CraftStage::Stage3RareReady,
        CraftStage::DoneBase,
        CraftStage::DoneMagic,
        CraftStage::DoneRareJunk,
        CraftStage::DoneRare2,
        CraftStage::DoneRare3,
        CraftStage::DoneJackpot,
        CraftStage::DoneBricked,
    ];

    for &st in &all_stages {
        if st.is_terminal() {
            for b in 0..=(MAX_BUDGET as usize) {
                v[st as usize][b] = st.terminal_reward() as f64;
            }
        }
    }

    let mut actions = Vec::new();
    let mut outcomes = Vec::new();
    for _ in 0..64 {
        let mut max_diff = 0.0f64;
        for b in 0..=MAX_BUDGET {
            for &st in &all_stages {
                if st.is_terminal() {
                    continue;
                }
                let env = PoeCraftMdp {
                    stage: st,
                    budget: b,
                };
                env.legal_actions_into(&mut actions);
                let mut best_q = f64::NEG_INFINITY;
                let mut chosen = None;
                for &a in &actions {
                    let cost = env.action_cost(&a) as f64;
                    let nb = b.saturating_sub(a.cost_u8()) as usize;
                    assert_eq!(env.outcomes_into(&a, &mut outcomes), OutcomeMode::Exact);
                    let ev: f64 = outcomes
                        .iter()
                        .map(|&(ns, p)| (p as f64) * v[ns as usize][nb])
                        .sum();
                    let q = -cost + ev;
                    if q > best_q {
                        best_q = q;
                        chosen = Some(a);
                    }
                }
                max_diff = max_diff.max((best_q - v[st as usize][b as usize]).abs());
                v[st as usize][b as usize] = best_q;
                best_a[st as usize][b as usize] = chosen;
            }
        }
        if max_diff < 1e-12 {
            break;
        }
    }

    (v, best_a)
}

#[test]
fn exact_mcts_and_gumbel_converge_to_4stage_poe_craft_dp() {
    let (dp_v, dp_a) = solve_poe_craft_dp();

    let test_cases = [
        // Full 4-stage crafting decision from magic base with 6 currency budget:
        (CraftStage::Stage0Base, 6u8, 4500u32),
        // Mid-craft rare decision (Exalt vs Stop with 5 budget):
        (CraftStage::Stage2RareGood, 5u8, 1200u32),
        // Final-stage Vaal-or-Stop (exact Vaal EV = 24.6 vs Stop = 24.0; never max over chance!):
        (CraftStage::Stage3RareReady, 2u8, 256u32),
    ];

    for (stage, budget, sims) in test_cases {
        let root = PoeCraftMdp { stage, budget };
        let exact_v = dp_v[stage as usize][budget as usize];
        let exact_act = dp_a[stage as usize][budget as usize];

        let mcts_cfg = StochasticMctsConfig {
            simulations: sims,
            c_puct: 1.5,
            discount: 1.0,
            max_depth: 16,
            rng_seed: 77,
            ..Default::default()
        };
        let mcts_res = StochasticMcts::search(&root, &(), &TerminalOnlyEval, &mcts_cfg);

        assert_eq!(
            mcts_res.best_action, exact_act,
            "MCTS action mismatch at ({stage:?}, b={budget}): got {:?}, DP={:?}",
            mcts_res.best_action, exact_act
        );
        assert!(
            (mcts_res.best_value as f64 - exact_v).abs() < 0.02,
            "MCTS value mismatch at ({stage:?}, b={budget}): MCTS={:.5}, DP={:.5}",
            mcts_res.best_value,
            exact_v
        );

        let gumbel_cfg = GumbelConfig {
            max_considered_actions: 8,
            num_simulations: sims as usize,
            max_safety_slots: 1,
            ..Default::default()
        };
        let gumbel_res =
            GumbelSearch::search_chance(&root, &(), &TerminalOnlyEval, &gumbel_cfg, &mcts_cfg);

        println!(
            "DP proof ({stage:?}, b={budget}): DP={exact_v:.5} ({exact_act:?}) | MCTS={:.5} ({:?}) | Gumbel={:.5} ({:?})",
            mcts_res.best_value, mcts_res.best_action, gumbel_res.best_value, gumbel_res.best_action
        );

        assert_eq!(
            gumbel_res.best_action, exact_act,
            "Gumbel action mismatch at ({stage:?}, b={budget}): got {:?}, DP={:?}",
            gumbel_res.best_action, exact_act
        );
        assert!(
            (gumbel_res.best_value as f64 - exact_v).abs() < 0.02,
            "Gumbel Q mismatch at ({stage:?}, b={budget}): Gumbel={:.5}, DP={:.5}",
            gumbel_res.best_value,
            exact_v
        );
        let p_sum: f32 = gumbel_res.gumbel.improved_policy.iter().sum();
        assert!((p_sum - 1.0).abs() < 1e-5);
    }

    // Explicit sanity assertion on Stage3RareReady Vaal EV (24.6, NOT 43.0 max over chance).
    let vaal_dp = dp_v[CraftStage::Stage3RareReady as usize][2];
    assert!(
        (vaal_dp - 24.6).abs() < 1e-5,
        "expected Vaal DP 24.6, got {vaal_dp}"
    );
    assert_eq!(
        dp_a[CraftStage::Stage3RareReady as usize][2],
        Some(CraftAction::Vaal)
    );
}

// ---------------------------------------------------------------------------
// Sampled-Mode Tail-Bucket Proof (Kills the old `mcts.rs:728-785` outcome-cap bug)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AltarAction {
    SafeSell,
    RiskyVaalAltar,
}

#[derive(Debug, Clone, Copy)]
struct TailBrickCraftEnv {
    done: bool,
    reward: f32,
    outcome_id: u8,
}

impl Env for TailBrickCraftEnv {
    type Action = AltarAction;
    type Goal = ();

    fn legal_actions_into(&self, out: &mut Vec<AltarAction>) {
        out.clear();
        if !self.done {
            out.push(AltarAction::SafeSell);
            out.push(AltarAction::RiskyVaalAltar);
        }
    }

    fn apply(&mut self, action: &AltarAction) -> Result<(), &'static str> {
        let mut rng = 42;
        let o = self.sample_outcome(action, &mut rng);
        self.apply_outcome(action, o);
        Ok(())
    }

    fn is_terminal(&self) -> bool {
        self.done
    }

    fn terminal_metrics(&self) -> TerminalMetrics {
        TerminalMetrics {
            value: self.reward,
            is_catastrophe: self.reward < -50.0,
            ..Default::default()
        }
    }

    fn state_hash(&self) -> u64 {
        ((self.done as u64) << 8) | (self.outcome_id as u64)
    }

    fn default_goal(&self) {}

    fn is_safety_action(&self, action: &AltarAction) -> bool {
        *action == AltarAction::SafeSell
    }
}

impl ChanceEnv for TailBrickCraftEnv {
    type Outcome = u8;

    fn action_cost(&self, action: &AltarAction) -> f32 {
        match *action {
            AltarAction::SafeSell => 0.0,
            AltarAction::RiskyVaalAltar => 1.0,
        }
    }

    fn outcomes_into(&self, _action: &AltarAction, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
        out.clear();
        OutcomeMode::Sampled
    }

    /// 6 distinct outcomes on `RiskyVaalAltar`:
    /// - outcomes 0..=4 (19% each, 95% total): rewards +14, +15, +16, +17, +18 (mean +16.0).
    /// - outcome 5 (5% rare catastrophic brick): reward -200.0.
    /// Exact true EV = -1.0 + 0.95 * 16.0 + 0.05 * (-200.0) = +4.2 < SafeSell (+10.0).
    /// Without the tail bucket (stopping sampling at max_k=2), EV looks like +15.0 > +10.0!
    fn sample_outcome(&self, action: &AltarAction, rng: &mut u64) -> u8 {
        match *action {
            AltarAction::SafeSell => 0,
            AltarAction::RiskyVaalAltar => {
                let u = SplitMix64::step_f32(rng);
                if u < 0.19 {
                    0
                } else if u < 0.38 {
                    1
                } else if u < 0.57 {
                    2
                } else if u < 0.76 {
                    3
                } else if u < 0.95 {
                    4
                } else {
                    5 // 5% rare catastrophic brick!
                }
            }
        }
    }

    fn apply_outcome(&mut self, action: &AltarAction, outcome: u8) {
        self.done = true;
        self.outcome_id = outcome;
        self.reward = match *action {
            AltarAction::SafeSell => 10.0,
            AltarAction::RiskyVaalAltar => match outcome {
                0 => 14.0,
                1 => 15.0,
                2 => 16.0,
                3 => 17.0,
                4 => 18.0,
                _ => -200.0,
            },
        };
    }
}

struct AltarEval;

impl Evaluator<TailBrickCraftEnv> for AltarEval {
    fn eval_state(&self, s: &TailBrickCraftEnv, _g: &()) -> EvalScore {
        EvalScore::scalar(if s.done { s.reward } else { 0.0 })
    }

    fn prior_actions(
        &self,
        _s: &TailBrickCraftEnv,
        a: &[AltarAction],
        _g: &(),
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.resize(a.len(), 0.0);
    }
}

#[test]
fn sampled_tail_bucket_reflects_rare_catastrophic_brick_below_max_k() {
    let root = TailBrickCraftEnv {
        done: false,
        reward: 0.0,
        outcome_id: 255,
    };

    // Exact true EVs: SafeSell = +10.0, RiskyVaalAltar = +4.2.
    // Force `max_sampled_outcomes = 2 < 6` so outcomes 2..=5 (including the 5% -200 brick!)
    // MUST flow through the aggregate tail bucket (`tail_visits`, `tail_value_sum`).
    let mcts_cfg = StochasticMctsConfig {
        simulations: 3000,
        c_puct: 1.5,
        max_sampled_outcomes: 2,
        pw_c: 2.0,
        pw_alpha: 0.5,
        rng_seed: 2026,
        ..Default::default()
    };

    let mut trials_passed = 0u32;
    let trials = 5u64;
    for t in 0..trials {
        let mut cfg = mcts_cfg;
        cfg.rng_seed = 2026 + t * 97;
        let res = StochasticMcts::search(&root, &(), &AltarEval, &cfg);
        // Once the tail bucket catches the rare 5% -200 brick, PUCT stops wasting sims on RiskyVaalAltar.
        assert!(
            res.tail_hits > 0,
            "expected aggregate tail bucket usage when max_k=2 < 6 (trial {t})"
        );
        assert_eq!(
            res.best_action,
            Some(AltarAction::SafeSell),
            "tail bucket must catch rare 5% -200 brick and pick SafeSell (trial {t})"
        );
        let safe_q = res
            .root_stats
            .iter()
            .find(|s| s.action == AltarAction::SafeSell)
            .unwrap()
            .q_value;
        let risky_q = res
            .root_stats
            .iter()
            .find(|s| s.action == AltarAction::RiskyVaalAltar)
            .unwrap()
            .q_value;
        assert!((safe_q - 10.0).abs() < 1e-4, "safe_q={safe_q}");
        assert!(
            risky_q < safe_q,
            "risky_q={risky_q} failed to drop below SafeSell={safe_q} (buggy no-brick EV is +15.0)"
        );
        trials_passed += 1;
    }
    assert_eq!(trials_passed, trials as u32);

    // Verify MCTS direct unbiased convergence to +4.2 under max_sampled_outcomes = 2
    // (using higher exploration c_puct so RiskyVaalAltar receives hundreds of draws).
    let explore_cfg = StochasticMctsConfig {
        simulations: 3000,
        c_puct: 12.0,
        max_sampled_outcomes: 2,
        pw_c: 2.0,
        pw_alpha: 0.5,
        rng_seed: 2026,
        ..Default::default()
    };
    let mres = StochasticMcts::search(&root, &(), &AltarEval, &explore_cfg);
    let m_risky_q = mres
        .root_stats
        .iter()
        .find(|s| s.action == AltarAction::RiskyVaalAltar)
        .unwrap()
        .q_value;
    assert!(mres.tail_hits > 200, "mcts tail_hits={}", mres.tail_hits);
    assert_eq!(mres.best_action, Some(AltarAction::SafeSell));
    assert!(
        (m_risky_q - 4.2).abs() < 1.8,
        "MCTS sampled risky Q={m_risky_q:.3} should reflect true EV 4.2 (not +15.0)"
    );

    // Gumbel allocates equal sims per survivor in round 0, giving RiskyVaalAltar 1500 draws
    // under max_sampled_outcomes = 2 so we verify exact unbiased Monte Carlo convergence to +4.2.
    let gumbel_cfg = GumbelConfig {
        max_considered_actions: 4,
        num_simulations: 3000,
        max_safety_slots: 1,
        ..Default::default()
    };
    let gres = GumbelSearch::search_chance(&root, &(), &AltarEval, &gumbel_cfg, &mcts_cfg);
    assert!(gres.tail_hits > 500, "gumbel tail_hits={}", gres.tail_hits);
    assert_eq!(gres.best_action, Some(AltarAction::SafeSell));
    let risky_idx = gres
        .actions
        .iter()
        .position(|&a| a == AltarAction::RiskyVaalAltar)
        .unwrap();
    let g_risky_q = gres.gumbel.completed_q[risky_idx];
    println!(
        "Tail-bucket proof (max_k=2 < 6): true_EV=4.200 | MCTS_risky_Q={m_risky_q:.3} (tail_hits={}) | Gumbel_risky_Q={g_risky_q:.3} (tail_hits={}) | winner={:?}",
        mres.tail_hits, gres.tail_hits, gres.best_action
    );
    assert!(
        (g_risky_q - 4.2).abs() < 1.5,
        "Gumbel sampled risky Q={g_risky_q:.3} should reflect true EV 4.2 (not +15.0)"
    );
}
