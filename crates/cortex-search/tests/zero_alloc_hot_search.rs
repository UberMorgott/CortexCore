//! Counting `GlobalAlloc` regression test verifying 0 steady-state heap allocations across
//! hot `BeamSearch::search_into`, `BeamSearch::step_with_playout_cap_into`, `AtomicBitMemo`,
//! and SIMD `CpuNet` inference loops.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cortex_env::{AtomicBitMemo, Env, EvalScore, Evaluator, SplitMix64, TerminalMetrics};
use cortex_nn::{CpuNet, CpuScratch, ModelConfig};
use cortex_search::{BeamConfig, BeamScratch, BeamSearch, SearchResult};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn start_counting() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
}

fn stop_counting() -> (usize, usize) {
    COUNTING.store(false, Ordering::SeqCst);
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HotAction {
    StepLeft = 0,
    StepRight = 1,
    Attack = 2,
    Defend = 3,
    Heal = 4,
}

struct HotEnv {
    pos: i32,
    hp: i32,
    enemy_hp: i32,
    step: u8,
    memo: Arc<AtomicBitMemo>,
    /// Owned heap buffer proving `BeamScratch`'s `clone_from` pool eliminates clones.
    history: Vec<u8>,
}

impl Clone for HotEnv {
    fn clone(&self) -> Self {
        let mut history = Vec::with_capacity(self.history.capacity());
        history.extend_from_slice(&self.history);
        Self {
            pos: self.pos,
            hp: self.hp,
            enemy_hp: self.enemy_hp,
            step: self.step,
            memo: Arc::clone(&self.memo),
            history,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.pos = source.pos;
        self.hp = source.hp;
        self.enemy_hp = source.enemy_hp;
        self.step = source.step;
        if !Arc::ptr_eq(&self.memo, &source.memo) {
            self.memo = Arc::clone(&source.memo);
        }
        self.history.clone_from(&source.history);
    }
}

impl HotEnv {
    fn new(memo: Arc<AtomicBitMemo>) -> Self {
        let mut history = Vec::with_capacity(16);
        history.push(0);
        Self {
            pos: 4,
            hp: 10,
            enemy_hp: 10,
            step: 0,
            memo,
            history,
        }
    }
}

impl Env for HotEnv {
    type Action = HotAction;
    type Goal = ();

    fn legal_actions(&self) -> Vec<HotAction> {
        let mut out = Vec::with_capacity(5);
        self.legal_actions_into(&mut out);
        out
    }

    fn legal_actions_into(&self, out: &mut Vec<HotAction>) {
        out.clear();
        if self.is_terminal() {
            return;
        }
        out.push(HotAction::StepLeft);
        out.push(HotAction::StepRight);
        out.push(HotAction::Attack);
        out.push(HotAction::Defend);
        if self.hp < 10 {
            out.push(HotAction::Heal);
        }
    }

    fn apply(&mut self, action: &HotAction) -> Result<(), &'static str> {
        let los = self
            .memo
            .get_or_compute_pair((self.pos & 15) as usize, 8, 16, || (self.pos & 1) == 0);
        match *action {
            HotAction::StepLeft => self.pos = (self.pos - 1).clamp(0, 15),
            HotAction::StepRight => self.pos = (self.pos + 1).clamp(0, 15),
            HotAction::Attack => self.enemy_hp -= if los { 3 } else { 2 },
            HotAction::Defend => self.hp = (self.hp + 1).min(10),
            HotAction::Heal => self.hp = (self.hp + 3).min(10),
        }
        self.step += 1;
        if self.history.len() < self.history.capacity() {
            self.history.push(*action as u8);
        }
        Ok(())
    }

    fn is_terminal(&self) -> bool {
        self.hp <= 0 || self.enemy_hp <= 0 || self.step >= 6
    }

    fn terminal_metrics(&self) -> TerminalMetrics {
        let win = self.enemy_hp <= 0 && self.hp > 0;
        TerminalMetrics {
            value: if win { 1.0 } else { -0.5 },
            score: if win { 80.0 } else { 20.0 },
            is_win: win,
            ..Default::default()
        }
    }

    fn state_hash(&self) -> u64 {
        ((self.pos as u64) << 32)
            ^ ((self.hp as u64) << 24)
            ^ ((self.enemy_hp as u64) << 16)
            ^ (self.step as u64)
    }

    fn default_goal(&self) {}

    fn is_safety_action(&self, action: &HotAction) -> bool {
        matches!(action, HotAction::Heal | HotAction::Defend)
    }
}

struct HotHeur;
impl Evaluator<HotEnv> for HotHeur {
    fn eval_state(&self, s: &HotEnv, _g: &()) -> EvalScore {
        EvalScore::scalar((s.hp - s.enemy_hp) as f32 * 10.0 + s.pos as f32)
    }

    fn prior_actions(&self, _s: &HotEnv, actions: &[HotAction], _g: &(), out: &mut Vec<f32>) {
        out.clear();
        for a in actions {
            out.push(match a {
                HotAction::Attack => 3.0,
                HotAction::Heal => 2.5,
                HotAction::Defend => 1.5,
                HotAction::StepRight => 1.0,
                HotAction::StepLeft => 0.5,
            });
        }
    }
}

#[test]
fn zero_alloc_hot_search_memo_and_simd_eval() {
    assert_eq!(core::mem::size_of::<HotAction>(), 1);
    assert!(core::mem::size_of::<EvalScore>() <= 80);

    let memo = Arc::new(AtomicBitMemo::new_square(16));
    let root = HotEnv::new(Arc::clone(&memo));
    let mut sc = BeamScratch::<HotEnv>::new();
    let mut res = SearchResult::<HotEnv>::default();
    let cfg = BeamConfig {
        width: 4,
        depth: 2,
        safety_slots: 1,
        max_root_expand: 4,
        child_branch: 4,
        dirichlet_alpha: 0.3,
        dirichlet_eps: 0.25,
        sample_temp: 0.5,
        playout_beam_prob: 0.5,
        ..BeamConfig::default()
    };

    // Also include SIMD CpuNet forward + priors in the steady-state zero-alloc check.
    let mcfg = ModelConfig {
        entity_dim: 16,
        action_dim: 8,
        goal_dim: 4,
        d_model: 64,
        num_heads: 4,
        num_experts: 2,
        value_bins: 21,
        num_aux_heads: 2,
        schema_hash: 0x1234_5678,
    };
    let net = CpuNet::deterministic_init(mcfg, 99).unwrap();
    let mut nn_scratch = CpuScratch::for_config(&mcfg, 8);
    let entities = vec![0.25f32; 4 * 16];
    let mask = vec![1.0f32; 4];
    let goal = vec![0.5f32; 4];
    let actions = vec![0.1f32; 5 * 8];
    let mut priors_out = Vec::with_capacity(8);
    let mut rng = SplitMix64::new(77);

    // Warmup scratch buffers, state pool, memo entries, and output Vec capacities.
    for _ in 0..8 {
        BeamSearch::search_into(&root, &(), &HotHeur, &cfg, &mut sc, &mut res);
        BeamSearch::step_with_playout_cap_into(
            &root,
            &(),
            &HotHeur,
            &cfg,
            false,
            &mut rng,
            &mut sc,
            &mut res,
        );
        let _ = net.eval_state_raw(&entities, &mask, &goal, &mut nn_scratch);
        net.forward_priors_scratch(5, &actions, &goal, &mut nn_scratch, &mut priors_out);
    }

    // Steady-state hot loop: MUST allocate 0 times over 200 iterations.
    let mut acc = 0usize;
    start_counting();
    for _ in 0..200 {
        BeamSearch::search_into(&root, &(), &HotHeur, &cfg, &mut sc, &mut res);
        acc += res.nodes_expanded as usize;
        BeamSearch::step_with_playout_cap_into(
            &root,
            &(),
            &HotHeur,
            &cfg,
            false,
            &mut rng,
            &mut sc,
            &mut res,
        );
        acc += res.best_action.is_some() as usize;
        let dec = net.eval_state_raw(&entities, &mask, &goal, &mut nn_scratch);
        net.forward_priors_scratch(5, &actions, &goal, &mut nn_scratch, &mut priors_out);
        acc += (dec.value_unit.is_finite() && priors_out.len() == 5) as usize;
    }
    let (allocs, bytes) = stop_counting();
    assert!(acc > 0);
    assert_eq!(
        allocs, 0,
        "steady-state hot search+memo+SIMD loop allocated {allocs} times ({bytes} bytes)"
    );

    // Deeper multi-layer high-fanout + duplicate-heavy search_into check (exercises compact dedup,
    // touched_slots reset, winner extraction, and state_pool recycling with Vec-backed HotEnv).
    let deep_cfg = BeamConfig {
        width: 8,
        depth: 4,
        safety_slots: 2,
        max_root_expand: 5,
        child_branch: 5,
        dirichlet_alpha: 0.3,
        dirichlet_eps: 0.25,
        sample_temp: 0.5,
        ..BeamConfig::default()
    };
    for _ in 0..6 {
        BeamSearch::search_into(&root, &(), &HotHeur, &deep_cfg, &mut sc, &mut res);
    }
    let mut deep_acc = 0usize;
    start_counting();
    for _ in 0..100 {
        BeamSearch::search_into(
            std::hint::black_box(&root),
            &(),
            &HotHeur,
            &deep_cfg,
            &mut sc,
            &mut res,
        );
        deep_acc += std::hint::black_box(res.nodes_expanded as usize);
    }
    let (deep_allocs, deep_bytes) = stop_counting();
    assert!(deep_acc > 0);
    assert_eq!(
        deep_allocs, 0,
        "deep multi-layer beam search_into allocated {deep_allocs} times ({deep_bytes} bytes)"
    );
    assert_eq!(deep_bytes, 0);
}
