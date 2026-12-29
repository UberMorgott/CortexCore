//! Neural (`CpuNetEvaluator`), residual (`HybridEvaluator`), and dual-net cascade
//! (`CascadeEvaluator`) adapters implementing `Evaluator<E>`.

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::cmp::Ordering as CmpOrdering;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cortex_env::{Env, EvalScore, Evaluator, FeatureEncoder};
use cortex_nn::{CpuNet, CpuScratch};

static NEXT_EVAL_ID: AtomicU64 = AtomicU64::new(1);

struct TlsInfer {
    entities: Vec<f32>,
    mask: Vec<f32>,
    goal: Vec<f32>,
    actions: Vec<f32>,
    scratch: Option<CpuScratch>,
    cache_eval_id: u64,
}

impl Default for TlsInfer {
    fn default() -> Self {
        Self {
            entities: Vec::with_capacity(64 * 64),
            mask: Vec::with_capacity(64),
            goal: Vec::with_capacity(16),
            actions: Vec::with_capacity(64 * 64),
            scratch: None,
            cache_eval_id: 0,
        }
    }
}

thread_local! {
    static TLS_INFER: RefCell<TlsInfer> = RefCell::new(TlsInfer::default());
    static TLS_HYBRID_BUF: RefCell<Vec<EvalScore>> = const { RefCell::new(Vec::new()) };
}

/// Bridges an `Arc<CpuNet>` and domain `FeatureEncoder<E>` into a zero-allocation `Evaluator<E>`
/// with per-thread 1-entry trunk caching keyed by `(eval_id, net_ptr, state_hash, goal_hash)`.
pub struct CpuNetEvaluator<E, F> {
    pub net: Arc<CpuNet>,
    pub encoder: F,
    /// Scales HL-Gauss `[-1, 1]` expectation into the domain's `EvalScore.value` range.
    pub value_scale: f32,
    eval_id: u64,
    _marker: PhantomData<fn() -> E>,
}

impl<E: Env, F: FeatureEncoder<E>> CpuNetEvaluator<E, F> {
    pub fn new(net: Arc<CpuNet>, encoder: F, value_scale: f32) -> Self {
        let schema = encoder.schema();
        assert_eq!(
            net.config().schema_hash,
            schema.schema_hash,
            "CpuNet schema_hash does not match FeatureEncoder schema"
        );
        Self {
            net,
            encoder,
            value_scale,
            eval_id: NEXT_EVAL_ID.fetch_add(1, Ordering::Relaxed),
            _marker: PhantomData,
        }
    }

    fn ensure_trunk<'a>(
        &self,
        state: &E,
        goal: &E::Goal,
        tls: &'a mut TlsInfer,
    ) -> &'a mut CpuScratch {
        let cfg = self.net.config();
        let scratch = tls
            .scratch
            .get_or_insert_with(|| CpuScratch::for_config(cfg, 64));
        scratch.ensure_config(cfg);

        let state_hash = state.state_hash();
        let net_ptr = self.net.weights_ptr();
        let pre_goal_hash = self.encoder.preencode_goal_hash(state, goal);

        if let Some(gh) = pre_goal_hash
            && tls.cache_eval_id == self.eval_id
            && tls.goal.len() == cfg.goal_dim
            && scratch.matches_cache(net_ptr, state_hash, gh)
        {
            return scratch;
        }

        let n_ent = self
            .encoder
            .encode_state(state, goal, &mut tls.entities, &mut tls.goal);
        let goal_hash = pre_goal_hash.unwrap_or_else(|| self.encoder.goal_hash(&tls.goal));

        if tls.cache_eval_id == self.eval_id && scratch.matches_cache(net_ptr, state_hash, goal_hash) {
            return scratch;
        }

        let n = n_ent.max(1);
        if n_ent == 0 {
            tls.entities.resize(cfg.entity_dim, 0.0);
        }
        tls.mask.clear();
        tls.mask.resize(n, 1.0);

        self.net
            .forward_trunk_scratch(&tls.entities, &tls.mask, &tls.goal, scratch);
        scratch.mark_cache(net_ptr, state_hash, goal_hash);
        tls.cache_eval_id = self.eval_id;
        scratch
    }

    #[inline]
    fn eval_state_with_tls(&self, state: &E, goal: &E::Goal, tls: &mut TlsInfer) -> EvalScore {
        if state.is_terminal() {
            let tm = state.terminal_metrics();
            let v = tm.value.clamp(-1.0, 1.0) * self.value_scale;
            return EvalScore::with_aux(v, v, &tm.aux_targets);
        }
        let scratch = self.ensure_trunk(state, goal, tls);
        let dec = self.net.forward_value_scratch(scratch);
        let v = dec.value_unit * self.value_scale;
        EvalScore::with_aux(v, v, &dec.aux[..dec.aux_len as usize])
    }
}

impl<E: Env, F: FeatureEncoder<E>> Evaluator<E> for CpuNetEvaluator<E, F> {
    fn eval_state(&self, state: &E, goal: &E::Goal) -> EvalScore {
        if state.is_terminal() {
            let tm = state.terminal_metrics();
            let v = tm.value.clamp(-1.0, 1.0) * self.value_scale;
            return EvalScore::with_aux(v, v, &tm.aux_targets);
        }
        TLS_INFER.with(|cell| {
            let mut tls = cell.borrow_mut();
            self.eval_state_with_tls(state, goal, &mut tls)
        })
    }

    fn eval_states_batch(&self, states: &[E], goals: &[E::Goal], out: &mut Vec<EvalScore>) {
        out.clear();
        out.reserve(states.len());
        if states.is_empty() {
            return;
        }
        TLS_INFER.with(|cell| {
            let mut tls = cell.borrow_mut();
            for (state, goal) in states.iter().zip(goals.iter()) {
                out.push(self.eval_state_with_tls(state, goal, &mut tls));
            }
        });
    }

    fn eval_states_shared_goal(&self, states: &[E], goal: &E::Goal, out: &mut Vec<EvalScore>) {
        out.clear();
        out.reserve(states.len());
        if states.is_empty() {
            return;
        }
        TLS_INFER.with(|cell| {
            let mut tls = cell.borrow_mut();
            for state in states {
                out.push(self.eval_state_with_tls(state, goal, &mut tls));
            }
        });
    }

    fn prior_actions(
        &self,
        state: &E,
        actions: &[E::Action],
        goal: &E::Goal,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        if actions.is_empty() {
            return;
        }
        TLS_INFER.with(|cell| {
            let tls = &mut *cell.borrow_mut();
            let _ = self.ensure_trunk(state, goal, tls);
            self.encoder.encode_actions(state, actions, &mut tls.actions);
            let scratch = tls.scratch.as_mut().expect("trunk initialized");
            self.net
                .forward_priors_scratch(actions.len(), &tls.actions, &tls.goal, scratch, out);
        });
    }
}

/// Residual hybrid evaluator: 100% neural action priors (`NN_pri`) paired with a smooth
/// `(1 - w) * H_val + w * NN_val` value blend.
#[derive(Debug, Clone)]
pub struct HybridEvaluator<E, H, N> {
    pub heuristic: H,
    pub neural: N,
    pub nn_val_weight: f32,
    _marker: PhantomData<fn() -> E>,
}

impl<E, H, N> HybridEvaluator<E, H, N>
where
    E: Env,
    H: Evaluator<E>,
    N: Evaluator<E>,
{
    pub fn new(heuristic: H, neural: N, nn_val_weight: f32) -> Self {
        Self {
            heuristic,
            neural,
            nn_val_weight: nn_val_weight.clamp(0.0, 1.0),
            _marker: PhantomData,
        }
    }
}

impl<E, H, N> Evaluator<E> for HybridEvaluator<E, H, N>
where
    E: Env,
    H: Evaluator<E>,
    N: Evaluator<E>,
{
    fn eval_state(&self, state: &E, goal: &E::Goal) -> EvalScore {
        let w = self.nn_val_weight;
        if w <= 0.0 || state.is_terminal() {
            return self.heuristic.eval_state(state, goal);
        }
        if w >= 1.0 {
            return self.neural.eval_state(state, goal);
        }
        let h = self.heuristic.eval_state(state, goal);
        let n = self.neural.eval_state(state, goal);
        h.blend(n, w)
    }

    fn eval_states_batch(&self, states: &[E], goals: &[E::Goal], out: &mut Vec<EvalScore>) {
        if states.is_empty() {
            out.clear();
            return;
        }
        let w = self.nn_val_weight;
        if w <= 0.0 || states.iter().all(|s| s.is_terminal()) {
            self.heuristic.eval_states_batch(states, goals, out);
            return;
        }
        if w >= 1.0 {
            self.neural.eval_states_batch(states, goals, out);
            let n = states.len().min(goals.len()).min(out.len());
            for (i, (s, g)) in states[..n].iter().zip(&goals[..n]).enumerate() {
                if s.is_terminal() {
                    out[i] = self.heuristic.eval_state(s, g);
                }
            }
            return;
        }
        self.heuristic.eval_states_batch(states, goals, out);
        // Take reusable buffer before nested evaluator call so no TLS borrow is held across calls.
        let mut nn_out = TLS_HYBRID_BUF.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        self.neural.eval_states_batch(states, goals, &mut nn_out);
        let n = states.len().min(goals.len()).min(out.len()).min(nn_out.len());
        for (i, s) in states[..n].iter().enumerate() {
            if !s.is_terminal() {
                out[i] = out[i].blend(nn_out[i], w);
            }
        }
        TLS_HYBRID_BUF.with(|cell| {
            let mut slot = cell.borrow_mut();
            if nn_out.capacity() > slot.capacity() {
                *slot = nn_out;
            }
        });
    }

    fn eval_states_shared_goal(&self, states: &[E], goal: &E::Goal, out: &mut Vec<EvalScore>) {
        if states.is_empty() {
            out.clear();
            return;
        }
        let w = self.nn_val_weight;
        if w <= 0.0 || states.iter().all(|s| s.is_terminal()) {
            self.heuristic.eval_states_shared_goal(states, goal, out);
            return;
        }
        if w >= 1.0 {
            self.neural.eval_states_shared_goal(states, goal, out);
            for (i, s) in states.iter().enumerate() {
                if s.is_terminal() {
                    out[i] = self.heuristic.eval_state(s, goal);
                }
            }
            return;
        }
        self.heuristic.eval_states_shared_goal(states, goal, out);
        let mut nn_out = TLS_HYBRID_BUF.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        self.neural.eval_states_shared_goal(states, goal, &mut nn_out);
        for (i, s) in states.iter().enumerate() {
            if !s.is_terminal() {
                out[i] = out[i].blend(nn_out[i], w);
            }
        }
        TLS_HYBRID_BUF.with(|cell| {
            let mut slot = cell.borrow_mut();
            if nn_out.capacity() > slot.capacity() {
                *slot = nn_out;
            }
        });
    }

    fn prior_actions(
        &self,
        state: &E,
        actions: &[E::Action],
        goal: &E::Goal,
        out: &mut Vec<f32>,
    ) {
        self.neural.prior_actions(state, actions, goal, out);
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

/// Configuration for [`CascadeEvaluator`], controlling fast-draft to expensive-teacher promotion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeConfig {
    /// Minimum number of top-scoring non-terminal leaves always promoted to `teacher`
    /// (clamped to the batch's non-terminal leaf count). Default: `4`.
    pub promote_top_k: usize,
    /// Fraction of non-terminal leaves promoted to `teacher` in `[0.0, 1.0]`.
    /// Effective base count: `promote_top_k.max((n_non_term as f32 * promote_frac).ceil() as usize).min(n_non_term)`.
    /// Default: `0.25`.
    pub promote_frac: f32,
    /// Additional promotion margin below the `k`-th draft `priority` threshold: any non-terminal leaf
    /// with `draft.priority >= threshold - margin` is also promoted (up to `max_promote_frac`).
    /// Set `<= 0.0` to promote strictly top-`k`. Default: `0.0`.
    pub margin: f32,
    /// Upper cap on the fraction of non-terminal leaves promoted via `margin` expansion in `[0.0, 1.0]`
    /// (always at least `k`). Default: `1.0`.
    pub max_promote_frac: f32,
    /// When `true` (default), `prior_actions` delegates to `teacher`; otherwise to `draft`.
    pub use_teacher_priors: bool,
    /// When `true` (default), scalar `eval_state` on non-terminal states delegates to `teacher`;
    /// otherwise to `draft`. Terminal states always route to `draft`.
    pub promote_single_state: bool,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            promote_top_k: 4,
            promote_frac: 0.25,
            margin: 0.0,
            max_promote_frac: 1.0,
            use_teacher_priors: true,
            promote_single_state: true,
        }
    }
}

impl CascadeConfig {
    /// Computes the deterministic base promotion count `k` for `non_term_count` non-terminal leaves.
    #[inline]
    pub fn effective_top_k(&self, non_term_count: usize) -> usize {
        if non_term_count == 0 {
            return 0;
        }
        let frac = if self.promote_frac.is_finite() {
            self.promote_frac.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let by_frac = if frac <= 0.0 {
            0
        } else if frac >= 1.0 {
            non_term_count
        } else {
            ((non_term_count as f32) * frac).ceil() as usize
        };
        self.promote_top_k.max(by_frac).min(non_term_count)
    }

    #[inline]
    fn effective_max_k(&self, non_term_count: usize, base_k: usize) -> usize {
        if non_term_count == 0 {
            return 0;
        }
        let max_frac = if self.max_promote_frac.is_finite() {
            self.max_promote_frac.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let cap = if max_frac >= 1.0 {
            non_term_count
        } else if max_frac <= 0.0 {
            0
        } else {
            ((non_term_count as f32) * max_frac).ceil() as usize
        };
        cap.max(base_k).min(non_term_count)
    }
}

/// Snapshot of [`CascadeEvaluator`] promotion & terminal fast-path telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CascadeStatsSnapshot {
    pub total_leaves: u64,
    pub draft_evals: u64,
    pub teacher_evals: u64,
    pub terminal_fast_paths: u64,
    pub teacher_fraction: f64,
}

struct CascadeCounters {
    total_leaves: AtomicU64,
    draft_evals: AtomicU64,
    teacher_evals: AtomicU64,
    terminal_fast_paths: AtomicU64,
}

/// Cache-line-isolated `Relaxed` atomic telemetry counters for [`CascadeEvaluator`].
pub struct CascadeStats {
    inner: CachePadded<CascadeCounters>,
}

impl Default for CascadeStats {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for CascadeStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CascadeStats")
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

impl CascadeStats {
    pub const fn new() -> Self {
        Self {
            inner: CachePadded(CascadeCounters {
                total_leaves: AtomicU64::new(0),
                draft_evals: AtomicU64::new(0),
                teacher_evals: AtomicU64::new(0),
                terminal_fast_paths: AtomicU64::new(0),
            }),
        }
    }

    #[inline]
    fn record(&self, total: u64, draft: u64, teacher: u64, terminal: u64) {
        let c = &self.inner.0;
        if total > 0 {
            c.total_leaves.fetch_add(total, Ordering::Relaxed);
        }
        if draft > 0 {
            c.draft_evals.fetch_add(draft, Ordering::Relaxed);
        }
        if teacher > 0 {
            c.teacher_evals.fetch_add(teacher, Ordering::Relaxed);
        }
        if terminal > 0 {
            c.terminal_fast_paths.fetch_add(terminal, Ordering::Relaxed);
        }
    }

    /// Returns a point-in-time snapshot of cascade leaf counts and teacher promotion fraction.
    #[inline]
    pub fn snapshot(&self) -> CascadeStatsSnapshot {
        let c = &self.inner.0;
        let total_leaves = c.total_leaves.load(Ordering::Relaxed);
        let draft_evals = c.draft_evals.load(Ordering::Relaxed);
        let teacher_evals = c.teacher_evals.load(Ordering::Relaxed);
        let terminal_fast_paths = c.terminal_fast_paths.load(Ordering::Relaxed);
        let teacher_fraction = if total_leaves == 0 {
            0.0
        } else {
            teacher_evals as f64 / total_leaves as f64
        };
        CascadeStatsSnapshot {
            total_leaves,
            draft_evals,
            teacher_evals,
            terminal_fast_paths,
            teacher_fraction,
        }
    }

    /// Resets all telemetry counters to zero.
    #[inline]
    pub fn reset(&self) {
        let c = &self.inner.0;
        c.total_leaves.store(0, Ordering::Relaxed);
        c.draft_evals.store(0, Ordering::Relaxed);
        c.teacher_evals.store(0, Ordering::Relaxed);
        c.terminal_fast_paths.store(0, Ordering::Relaxed);
    }
}

struct CascadeScratch<E: Env> {
    idx_buf: Vec<usize>,
    promo_states: Vec<E>,
    promo_goals: Vec<E::Goal>,
    teacher_out: Vec<EvalScore>,
}

impl<E: Env> CascadeScratch<E> {
    #[inline]
    fn new() -> Self {
        Self {
            idx_buf: Vec::new(),
            promo_states: Vec::new(),
            promo_goals: Vec::new(),
            teacher_out: Vec::new(),
        }
    }
}

thread_local! {
    static TLS_CASCADE_SCRATCH: RefCell<Vec<(TypeId, Box<dyn Any>)>> = const { RefCell::new(Vec::new()) };
}

#[cold]
#[inline(never)]
fn init_tls_cascade_slot<E: Env + 'static>(slots: &mut Vec<(TypeId, Box<dyn Any>)>, tid: TypeId) {
    slots.push((tid, Box::new(Vec::<CascadeScratch<E>>::with_capacity(2))));
}

struct CascadeScratchGuard<E: Env + 'static> {
    scratch: Option<CascadeScratch<E>>,
}

impl<E: Env + 'static> CascadeScratchGuard<E> {
    #[inline]
    fn take() -> Self {
        let tid = TypeId::of::<E>();
        let scratch = TLS_CASCADE_SCRATCH.with(|cell| {
            let mut slots = cell.borrow_mut();
            for (t, entry) in slots.iter_mut() {
                if *t == tid
                    && let Some(pool) = entry.downcast_mut::<Vec<CascadeScratch<E>>>()
                {
                    return pool.pop().unwrap_or_else(CascadeScratch::new);
                }
            }
            init_tls_cascade_slot::<E>(&mut slots, tid);
            CascadeScratch::new()
        });
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut CascadeScratch<E> {
        self.scratch.as_mut().expect("cascade scratch present")
    }
}

impl<E: Env + 'static> Drop for CascadeScratchGuard<E> {
    #[inline]
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            let tid = TypeId::of::<E>();
            let _ = TLS_CASCADE_SCRATCH.try_with(|cell| {
                if let Ok(mut slots) = cell.try_borrow_mut() {
                    for (t, entry) in slots.iter_mut() {
                        if *t == tid
                            && let Some(pool) = entry.downcast_mut::<Vec<CascadeScratch<E>>>()
                        {
                            pool.push(scratch);
                            return;
                        }
                    }
                }
            });
        }
    }
}

/// Gathers `src[idx]` into `dst[..indices.len()]` reusing existing slots via `Clone::clone_from`
/// so steady-state batches incur 0 heap allocations even for heap-backed `E` / `E::Goal`.
#[inline]
fn gather_clone_from<T: Clone>(src: &[T], indices: &[usize], dst: &mut Vec<T>) {
    let reuse = dst.len().min(indices.len());
    for (slot, &idx) in dst[..reuse].iter_mut().zip(&indices[..reuse]) {
        slot.clone_from(&src[idx]);
    }
    if indices.len() > reuse {
        dst.reserve(indices.len() - reuse);
        for &idx in &indices[reuse..] {
            dst.push(src[idx].clone());
        }
    }
}

#[inline]
fn cmp_cascade_candidate(out: &[EvalScore], a: usize, b: usize) -> CmpOrdering {
    out[b]
        .priority
        .total_cmp(&out[a].priority)
        .then_with(|| a.cmp(&b))
}

fn select_promoted_indices(cfg: &CascadeConfig, out: &[EvalScore], idx_buf: &mut Vec<usize>) {
    let n_non_term = idx_buf.len();
    let k = cfg.effective_top_k(n_non_term);
    if k == 0 {
        idx_buf.clear();
        return;
    }
    if k >= n_non_term {
        return;
    }

    idx_buf.select_nth_unstable_by(k - 1, |&a, &b| cmp_cascade_candidate(out, a, b));

    let mut promoted_len = k;
    if cfg.margin > 0.0 && cfg.margin.is_finite() {
        let thresh = out[idx_buf[k - 1]].priority;
        let min_score = thresh - cfg.margin;
        for j in k..n_non_term {
            let idx = idx_buf[j];
            if out[idx].priority >= min_score {
                idx_buf.swap(promoted_len, j);
                promoted_len += 1;
            }
        }
        let max_k = cfg.effective_max_k(n_non_term, k);
        if promoted_len > max_k {
            let cap_extra = max_k - k;
            if cap_extra > 0 {
                idx_buf[k..promoted_len].select_nth_unstable_by(cap_extra - 1, |&a, &b| {
                    cmp_cascade_candidate(out, a, b)
                });
            }
            promoted_len = max_k;
        }
    }

    idx_buf.truncate(promoted_len);
    if idx_buf.len() > 1 {
        idx_buf.sort_unstable();
    }
}

/// Zero-alloc dual-net cascade evaluator (`draft` student -> top-`k` + margin `teacher` promotion).
///
/// Evaluates leaf batches first with a fast `draft` evaluator, selects the highest-scoring
/// non-terminal leaves (plus any close candidates within `margin` of the `k`-th threshold) in
/// O(N) via `select_nth_unstable_by`, and re-evaluates only those promoted candidates in a single
/// dense `teacher` batch call, overwriting their `EvalScore` entries in place.
#[derive(Debug)]
pub struct CascadeEvaluator<E, D, T> {
    pub draft: D,
    pub teacher: T,
    pub config: CascadeConfig,
    pub stats: CascadeStats,
    _marker: PhantomData<fn() -> E>,
}

impl<E, D, T> CascadeEvaluator<E, D, T>
where
    E: Env + 'static,
    D: Evaluator<E>,
    T: Evaluator<E>,
{
    pub fn new(draft: D, teacher: T, config: CascadeConfig) -> Self {
        Self {
            draft,
            teacher,
            config,
            stats: CascadeStats::new(),
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn stats_snapshot(&self) -> CascadeStatsSnapshot {
        self.stats.snapshot()
    }

    #[inline]
    pub fn reset_stats(&self) {
        self.stats.reset();
    }
}

impl<E, D, T> Evaluator<E> for CascadeEvaluator<E, D, T>
where
    E: Env + 'static,
    D: Evaluator<E>,
    T: Evaluator<E>,
{
    fn eval_state(&self, state: &E, goal: &E::Goal) -> EvalScore {
        if state.is_terminal() {
            self.stats.record(1, 1, 0, 1);
            return self.draft.eval_state(state, goal);
        }
        if self.config.promote_single_state {
            self.stats.record(1, 0, 1, 0);
            self.teacher.eval_state(state, goal)
        } else {
            self.stats.record(1, 1, 0, 0);
            self.draft.eval_state(state, goal)
        }
    }

    fn eval_states_batch(&self, states: &[E], goals: &[E::Goal], out: &mut Vec<EvalScore>) {
        let n = states.len().min(goals.len());
        if n == 0 {
            out.clear();
            return;
        }
        let states = &states[..n];
        let goals = &goals[..n];

        let mut n_non_term = 0usize;
        for s in states {
            if !s.is_terminal() {
                n_non_term += 1;
            }
        }
        let n_term = n - n_non_term;

        if n_non_term == 0 {
            self.draft.eval_states_batch(states, goals, out);
            self.stats.record(n as u64, n as u64, 0, n as u64);
            return;
        }

        let base_k = self.config.effective_top_k(n_non_term);
        if base_k == 0 {
            self.draft.eval_states_batch(states, goals, out);
            self.stats.record(n as u64, n as u64, 0, n_term as u64);
            return;
        }

        // Promote-all fast path: avoid running draft on non-terminal leaves that will be overwritten.
        if base_k >= n_non_term {
            if n_term == 0 {
                self.teacher.eval_states_batch(states, goals, out);
                self.stats.record(n as u64, 0, n as u64, 0);
                return;
            }
            let mut guard = CascadeScratchGuard::<E>::take();
            let scratch = guard.get_mut();
            scratch.idx_buf.clear();
            scratch.idx_buf.reserve(n_non_term);
            out.resize(n, EvalScore::default());
            for (i, (s, g)) in states.iter().zip(goals.iter()).enumerate() {
                if s.is_terminal() {
                    out[i] = self.draft.eval_state(s, g);
                } else {
                    scratch.idx_buf.push(i);
                }
            }
            gather_clone_from(states, &scratch.idx_buf, &mut scratch.promo_states);
            gather_clone_from(goals, &scratch.idx_buf, &mut scratch.promo_goals);
            self.teacher.eval_states_batch(
                &scratch.promo_states[..n_non_term],
                &scratch.promo_goals[..n_non_term],
                &mut scratch.teacher_out,
            );
            let m = n_non_term.min(scratch.teacher_out.len());
            for (&orig_idx, &score) in scratch.idx_buf[..m].iter().zip(&scratch.teacher_out[..m]) {
                out[orig_idx] = score;
            }
            self.stats
                .record(n as u64, n_term as u64, n_non_term as u64, n_term as u64);
            return;
        }

        self.draft.eval_states_batch(states, goals, out);
        let eff_n = n.min(out.len());

        let mut guard = CascadeScratchGuard::<E>::take();
        let scratch = guard.get_mut();

        scratch.idx_buf.clear();
        scratch.idx_buf.reserve(n_non_term);
        for (i, s) in states[..eff_n].iter().enumerate() {
            if !s.is_terminal() {
                scratch.idx_buf.push(i);
            }
        }
        let eff_term = eff_n - scratch.idx_buf.len();

        select_promoted_indices(&self.config, &out[..eff_n], &mut scratch.idx_buf);
        let promoted_len = scratch.idx_buf.len();
        if promoted_len == 0 {
            self.stats
                .record(eff_n as u64, eff_n as u64, 0, eff_term as u64);
            return;
        }

        gather_clone_from(states, &scratch.idx_buf, &mut scratch.promo_states);
        gather_clone_from(goals, &scratch.idx_buf, &mut scratch.promo_goals);
        self.teacher.eval_states_batch(
            &scratch.promo_states[..promoted_len],
            &scratch.promo_goals[..promoted_len],
            &mut scratch.teacher_out,
        );
        let m = promoted_len.min(scratch.teacher_out.len());
        for (&orig_idx, &score) in scratch.idx_buf[..m].iter().zip(&scratch.teacher_out[..m]) {
            out[orig_idx] = score;
        }
        self.stats
            .record(eff_n as u64, eff_n as u64, promoted_len as u64, eff_term as u64);
    }

    fn eval_states_shared_goal(&self, states: &[E], goal: &E::Goal, out: &mut Vec<EvalScore>) {
        let n = states.len();
        if n == 0 {
            out.clear();
            return;
        }

        let mut n_non_term = 0usize;
        for s in states {
            if !s.is_terminal() {
                n_non_term += 1;
            }
        }
        let n_term = n - n_non_term;

        if n_non_term == 0 {
            self.draft.eval_states_shared_goal(states, goal, out);
            self.stats.record(n as u64, n as u64, 0, n as u64);
            return;
        }

        let base_k = self.config.effective_top_k(n_non_term);
        if base_k == 0 {
            self.draft.eval_states_shared_goal(states, goal, out);
            self.stats.record(n as u64, n as u64, 0, n_term as u64);
            return;
        }

        if base_k >= n_non_term {
            if n_term == 0 {
                self.teacher.eval_states_shared_goal(states, goal, out);
                self.stats.record(n as u64, 0, n as u64, 0);
                return;
            }
            let mut guard = CascadeScratchGuard::<E>::take();
            let scratch = guard.get_mut();
            scratch.idx_buf.clear();
            scratch.idx_buf.reserve(n_non_term);
            out.resize(n, EvalScore::default());
            for (i, s) in states.iter().enumerate() {
                if s.is_terminal() {
                    out[i] = self.draft.eval_state(s, goal);
                } else {
                    scratch.idx_buf.push(i);
                }
            }
            gather_clone_from(states, &scratch.idx_buf, &mut scratch.promo_states);
            self.teacher.eval_states_shared_goal(
                &scratch.promo_states[..n_non_term],
                goal,
                &mut scratch.teacher_out,
            );
            let m = n_non_term.min(scratch.teacher_out.len());
            for (&orig_idx, &score) in scratch.idx_buf[..m].iter().zip(&scratch.teacher_out[..m]) {
                out[orig_idx] = score;
            }
            self.stats
                .record(n as u64, n_term as u64, n_non_term as u64, n_term as u64);
            return;
        }

        self.draft.eval_states_shared_goal(states, goal, out);
        let eff_n = n.min(out.len());

        let mut guard = CascadeScratchGuard::<E>::take();
        let scratch = guard.get_mut();

        scratch.idx_buf.clear();
        scratch.idx_buf.reserve(n_non_term);
        for (i, s) in states[..eff_n].iter().enumerate() {
            if !s.is_terminal() {
                scratch.idx_buf.push(i);
            }
        }
        let eff_term = eff_n - scratch.idx_buf.len();

        select_promoted_indices(&self.config, &out[..eff_n], &mut scratch.idx_buf);
        let promoted_len = scratch.idx_buf.len();
        if promoted_len == 0 {
            self.stats
                .record(eff_n as u64, eff_n as u64, 0, eff_term as u64);
            return;
        }

        gather_clone_from(states, &scratch.idx_buf, &mut scratch.promo_states);
        self.teacher.eval_states_shared_goal(
            &scratch.promo_states[..promoted_len],
            goal,
            &mut scratch.teacher_out,
        );
        let m = promoted_len.min(scratch.teacher_out.len());
        for (&orig_idx, &score) in scratch.idx_buf[..m].iter().zip(&scratch.teacher_out[..m]) {
            out[orig_idx] = score;
        }
        self.stats
            .record(eff_n as u64, eff_n as u64, promoted_len as u64, eff_term as u64);
    }

    fn prior_actions(
        &self,
        state: &E,
        actions: &[E::Action],
        goal: &E::Goal,
        out: &mut Vec<f32>,
    ) {
        if self.config.use_teacher_priors {
            self.teacher.prior_actions(state, actions, goal, out);
        } else {
            self.draft.prior_actions(state, actions, goal, out);
        }
    }
}
