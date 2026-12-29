//! Counting `GlobalAlloc` integration test proving **0 steady-state heap allocations**
//! across 50 consecutive stochastic MCTS searches reusing `MctsArena` on a 4-stage PoE
//! crafting `ChanceEnv` (both `OutcomeMode::Exact` and `OutcomeMode::Sampled` with tail bucket).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cortex_env::{ChanceEnv, Env, EvalScore, Evaluator, OutcomeMode, SplitMix64, TerminalMetrics};
use cortex_search::{
    GumbelChanceResult, GumbelConfig, GumbelResult, GumbelScratch, GumbelSearch, MctsArena,
    StochasticMcts, StochasticMctsConfig, StochasticSearchResult,
};

struct CountingAlloc;

// These hot paths are synchronous. Exclude allocations on the unrelated
// libtest harness and other concurrent test threads.
thread_local! {
    static ALLOC_COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record_alloc() {
    let _ = ALLOC_COUNT.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
enum Stage {
    Base = 0,
    Magic = 1,
    RareJunk = 2,
    RareGood = 3,
    RareReady = 4,
    DoneBase = 5,
    DoneMagic = 6,
    DoneJunk = 7,
    DoneRare2 = 8,
    DoneRare3 = 9,
    DoneJackpot = 10,
    DoneBricked = 11,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Action {
    AltSpam = 0,
    Regal = 1,
    Annul = 2,
    Exalt = 3,
    Vaal = 4,
    Stop = 5,
}

impl Action {
    #[inline]
    fn cost_u8(self) -> u8 {
        match self {
            Action::AltSpam => 1,
            Action::Regal => 2,
            Action::Annul => 2,
            Action::Exalt => 3,
            Action::Vaal => 1,
            Action::Stop => 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ZeroAllocPoeCraftEnv {
    stage: Stage,
    budget: u8,
    sampled_mode: bool,
}

impl Env for ZeroAllocPoeCraftEnv {
    type Action = Action;
    type Goal = ();

    fn legal_actions_into(&self, out: &mut Vec<Action>) {
        out.clear();
        if self.is_terminal() {
            return;
        }
        match self.stage {
            Stage::Base => {
                if self.budget >= 1 {
                    out.push(Action::AltSpam);
                }
                out.push(Action::Stop);
            }
            Stage::Magic => {
                if self.budget >= 2 {
                    out.push(Action::Regal);
                }
                out.push(Action::Stop);
            }
            Stage::RareJunk => {
                if self.budget >= 2 {
                    out.push(Action::Annul);
                }
                if self.budget >= 3 {
                    out.push(Action::Exalt);
                }
                out.push(Action::Stop);
            }
            Stage::RareGood => {
                if self.budget >= 3 {
                    out.push(Action::Exalt);
                }
                out.push(Action::Stop);
            }
            Stage::RareReady => {
                if self.budget >= 1 {
                    out.push(Action::Vaal);
                }
                out.push(Action::Stop);
            }
            _ => {}
        }
    }

    fn apply(&mut self, action: &Action) -> Result<(), &'static str> {
        let mut rng = self.state_hash() ^ 0x9999;
        let o = self.sample_outcome(action, &mut rng);
        self.apply_outcome(action, o);
        Ok(())
    }

    fn is_terminal(&self) -> bool {
        (self.stage as u8) >= (Stage::DoneBase as u8)
    }

    fn terminal_metrics(&self) -> TerminalMetrics {
        TerminalMetrics {
            value: self.terminal_reward(),
            ..Default::default()
        }
    }

    fn state_hash(&self) -> u64 {
        ((self.stage as u64) << 8) | (self.budget as u64)
    }

    fn default_goal(&self) {}
}

impl ZeroAllocPoeCraftEnv {
    #[inline]
    fn terminal_reward(&self) -> f32 {
        match self.stage {
            Stage::DoneBase => 0.0,
            Stage::DoneMagic => 5.0,
            Stage::DoneJunk => 3.0,
            Stage::DoneRare2 => 14.0,
            Stage::DoneRare3 => 24.0,
            Stage::DoneJackpot => 44.0,
            Stage::DoneBricked => -10.0,
            _ => 0.0,
        }
    }
}

impl ChanceEnv for ZeroAllocPoeCraftEnv {
    type Outcome = Stage;

    fn action_cost(&self, action: &Action) -> f32 {
        action.cost_u8() as f32
    }

    fn outcomes_into(&self, action: &Action, out: &mut Vec<(Stage, f32)>) -> OutcomeMode {
        out.clear();
        if self.sampled_mode {
            return OutcomeMode::Sampled;
        }
        match (self.stage, *action) {
            (Stage::Base, Action::AltSpam) => {
                out.push((Stage::Magic, 0.40));
                out.push((Stage::Base, 0.60));
            }
            (Stage::Base, Action::Stop) => out.push((Stage::DoneBase, 1.0)),
            (Stage::Magic, Action::Regal) => {
                out.push((Stage::RareGood, 0.45));
                out.push((Stage::RareJunk, 0.50));
                out.push((Stage::DoneBricked, 0.05));
            }
            (Stage::Magic, Action::Stop) => out.push((Stage::DoneMagic, 1.0)),
            (Stage::RareJunk, Action::Annul) => {
                out.push((Stage::Magic, 0.50));
                out.push((Stage::Base, 0.45));
                out.push((Stage::DoneBricked, 0.05));
            }
            (Stage::RareJunk, Action::Exalt) => {
                out.push((Stage::RareReady, 0.30));
                out.push((Stage::RareJunk, 0.65));
                out.push((Stage::DoneBricked, 0.05));
            }
            (Stage::RareJunk, Action::Stop) => out.push((Stage::DoneJunk, 1.0)),
            (Stage::RareGood, Action::Exalt) => {
                out.push((Stage::RareReady, 0.60));
                out.push((Stage::RareJunk, 0.35));
                out.push((Stage::DoneBricked, 0.05));
            }
            (Stage::RareGood, Action::Stop) => out.push((Stage::DoneRare2, 1.0)),
            (Stage::RareReady, Action::Vaal) => {
                out.push((Stage::DoneJackpot, 0.25));
                out.push((Stage::DoneRare3, 0.65));
                out.push((Stage::DoneBricked, 0.10));
            }
            (Stage::RareReady, Action::Stop) => out.push((Stage::DoneRare3, 1.0)),
            _ => out.push((self.stage, 1.0)),
        }
        OutcomeMode::Exact
    }

    fn sample_outcome(&self, action: &Action, rng: &mut u64) -> Stage {
        let u = SplitMix64::step_f32(rng);
        match (self.stage, *action) {
            (Stage::Base, Action::AltSpam) => {
                if u < 0.40 {
                    Stage::Magic
                } else {
                    Stage::Base
                }
            }
            (Stage::Base, Action::Stop) => Stage::DoneBase,
            (Stage::Magic, Action::Regal) => {
                if u < 0.45 {
                    Stage::RareGood
                } else if u < 0.95 {
                    Stage::RareJunk
                } else {
                    Stage::DoneBricked
                }
            }
            (Stage::Magic, Action::Stop) => Stage::DoneMagic,
            (Stage::RareJunk, Action::Annul) => {
                if u < 0.50 {
                    Stage::Magic
                } else if u < 0.95 {
                    Stage::Base
                } else {
                    Stage::DoneBricked
                }
            }
            (Stage::RareJunk, Action::Exalt) => {
                if u < 0.30 {
                    Stage::RareReady
                } else if u < 0.95 {
                    Stage::RareJunk
                } else {
                    Stage::DoneBricked
                }
            }
            (Stage::RareJunk, Action::Stop) => Stage::DoneJunk,
            (Stage::RareGood, Action::Exalt) => {
                if u < 0.60 {
                    Stage::RareReady
                } else if u < 0.95 {
                    Stage::RareJunk
                } else {
                    Stage::DoneBricked
                }
            }
            (Stage::RareGood, Action::Stop) => Stage::DoneRare2,
            (Stage::RareReady, Action::Vaal) => {
                if u < 0.25 {
                    Stage::DoneJackpot
                } else if u < 0.90 {
                    Stage::DoneRare3
                } else {
                    Stage::DoneBricked
                }
            }
            (Stage::RareReady, Action::Stop) => Stage::DoneRare3,
            _ => self.stage,
        }
    }

    fn apply_outcome(&mut self, action: &Action, outcome: Stage) {
        self.budget = self.budget.saturating_sub(action.cost_u8());
        self.stage = outcome;
    }
}

struct CraftEval;

impl Evaluator<ZeroAllocPoeCraftEnv> for CraftEval {
    fn eval_state(&self, state: &ZeroAllocPoeCraftEnv, _goal: &()) -> EvalScore {
        EvalScore::scalar(if state.is_terminal() {
            state.terminal_reward()
        } else {
            0.0
        })
    }

    fn prior_actions(
        &self,
        _state: &ZeroAllocPoeCraftEnv,
        actions: &[Action],
        _goal: &(),
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.resize(actions.len(), 0.0);
    }
}

#[test]
fn mcts_arena_zero_heap_allocations_across_50_exact_searches() {

    let root = ZeroAllocPoeCraftEnv {
        stage: Stage::Base,
        budget: 6,
        sampled_mode: false,
    };
    let cfg = StochasticMctsConfig {
        simulations: 256,
        c_puct: 1.5,
        max_depth: 16,
        rng_seed: 1337,
        ..Default::default()
    };

    let mut arena = MctsArena::<ZeroAllocPoeCraftEnv>::new();
    let mut res = StochasticSearchResult::<ZeroAllocPoeCraftEnv>::default();

    // Warm up `MctsArena` and result buffers ONCE.
    StochasticMcts::search_into(&root, &(), &CraftEval, &cfg, &mut arena, &mut res);
    assert!(res.best_action.is_some());
    assert!(res.decision_nodes > 1);

    // Measure allocations across 50 consecutive stochastic MCTS searches.
    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut value_acc = 0.0f64;
    for _ in 0..50 {
        StochasticMcts::search_into(&root, &(), &CraftEval, &cfg, &mut arena, &mut res);
        value_acc += res.best_value as f64;
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    assert!(value_acc.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across 50 consecutive Exact MCTS searches, got {allocs}"
    );
}

#[test]
fn mcts_arena_zero_heap_allocations_across_50_sampled_tail_searches() {

    let root = ZeroAllocPoeCraftEnv {
        stage: Stage::Magic,
        budget: 6,
        sampled_mode: true,
    };
    let base_cfg = StochasticMctsConfig {
        simulations: 256,
        c_puct: 1.5,
        max_depth: 16,
        max_sampled_outcomes: 2, // triggers aggregate tail bucket on 3-outcome Regal/Annul/Exalt/Vaal
        rng_seed: 9001,
        ..Default::default()
    };

    let mut arena = MctsArena::<ZeroAllocPoeCraftEnv>::with_capacity(1024, 4096, 1024, 4096);
    let mut res = StochasticSearchResult::<ZeroAllocPoeCraftEnv>::default();

    // Warm up once before counting.
    StochasticMcts::search_into(&root, &(), &CraftEval, &base_cfg, &mut arena, &mut res);
    assert!(res.best_action.is_some());

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut total_tail_hits = 0u32;
    for i in 0..50u64 {
        let mut cfg = base_cfg;
        cfg.rng_seed = 9001 + i;
        StochasticMcts::search_into(&root, &(), &CraftEval, &cfg, &mut arena, &mut res);
        total_tail_hits = total_tail_hits.saturating_add(res.tail_hits);
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    assert!(
        total_tail_hits > 0,
        "sampled zero-alloc test must exercise aggregate tail bucket"
    );
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across 50 consecutive Sampled+Tail MCTS searches, got {allocs}"
    );
}


#[test]
fn gumbel_search_into_and_search_chance_with_scratch_zero_heap_allocations() {
    let raw_logits = [
        0.5f32, -0.2, 1.1, 0.0, -0.8, 0.3, 0.9, -1.2, 0.4, 0.1, -0.5, 0.7, -0.1, 0.2, -0.3, 0.6,
        -0.4, 0.8, -0.9, 0.15,
    ];
    let gcfg = GumbelConfig {
        max_considered_actions: 16,
        num_simulations: 48,
        max_safety_slots: 3,
        ..Default::default()
    };
    let mut gsc = GumbelScratch::new();
    let mut gres = GumbelResult::default();

    // Warm up GumbelSearch::search_into.
    GumbelSearch::search_into(
        &raw_logits,
        0.2,
        777,
        &gcfg,
        |i| i >= 17,
        |a, sim| ((a * 19 + sim * 11) % 23) as f32 * 0.1 - 0.5,
        &mut gsc,
        &mut gres,
    );
    assert!(gres.best_action.is_some());

    ALLOC_COUNT.with(|count| count.set(Some(0)));
    let mut acc = 0usize;
    for i in 0..100u64 {
        GumbelSearch::search_into(
            &raw_logits,
            0.2,
            777 + i,
            &gcfg,
            |idx| idx >= 17,
            |a, sim| ((a * 19 + sim * 11) % 23) as f32 * 0.1 - 0.5,
            &mut gsc,
            &mut gres,
        );
        acc += gres.best_action.unwrap_or(0);
    }
    let gumbel_allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
    assert!(acc > 0);
    assert_eq!(
        gumbel_allocs, 0,
        "expected 0 heap allocations across 100 warmed GumbelSearch::search_into calls, got {gumbel_allocs}"
    );

    // Warm up GumbelSearch::search_chance_with_scratch (and verify bit-exact parity vs search_chance_into).
    let root = ZeroAllocPoeCraftEnv {
        stage: Stage::Base,
        budget: 6,
        sampled_mode: false,
    };
    let mcfg = StochasticMctsConfig {
        simulations: 64,
        c_puct: 1.5,
        max_depth: 16,
        rng_seed: 2026,
        ..Default::default()
    };
    let gcfg_ch = GumbelConfig {
        max_considered_actions: 8,
        num_simulations: 64,
        max_safety_slots: 1,
        ..Default::default()
    };
    let mut arena = MctsArena::<ZeroAllocPoeCraftEnv>::with_capacity(1024, 4096, 1024, 4096);
    let mut csc = GumbelScratch::new();
    let mut cout = GumbelChanceResult::<ZeroAllocPoeCraftEnv>::default();

    let ref_res =
        GumbelSearch::search_chance_into(&root, &(), &CraftEval, &gcfg_ch, &mcfg, &mut arena);
    GumbelSearch::search_chance_with_scratch(
        &root,
        &(),
        &CraftEval,
        &gcfg_ch,
        &mcfg,
        &mut arena,
        &mut csc,
        &mut cout,
    );
    assert_eq!(cout.best_action, ref_res.best_action);
    assert_eq!(cout.best_value.to_bits(), ref_res.best_value.to_bits());
    assert_eq!(cout.gumbel.visit_counts, ref_res.gumbel.visit_counts);
    assert_eq!(
        cout.gumbel
            .improved_policy
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        ref_res
            .gumbel
            .improved_policy
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );

    ALLOC_COUNT.with(|count| count.set(Some(0)));
    let mut val_acc = 0.0f64;
    for _ in 0..50 {
        GumbelSearch::search_chance_with_scratch(
            &root,
            &(),
            &CraftEval,
            &gcfg_ch,
            &mcfg,
            &mut arena,
            &mut csc,
            &mut cout,
        );
        val_acc += cout.best_value as f64;
    }
    let chance_allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
    assert!(val_acc.is_finite());
    assert_eq!(
        chance_allocs, 0,
        "expected 0 heap allocations across 50 warmed search_chance_with_scratch calls, got {chance_allocs}"
    );
}
