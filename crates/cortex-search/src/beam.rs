//! Deterministic generic `BeamSearch<E>` with KataGo Playout Cap Randomization,
//! Dirichlet root noise, per-actor diversity, safety slots, Depth-0 sibling extraction,
//! reusable `BeamScratch<E>` state/buffer pooling (`clone_from`), open-addressed `u64`
//! deduplication, and `select_nth_unstable_by` partial top-K pruning.

use std::cmp::Ordering;

use cortex_env::{Env, EvalScore, Evaluator, SplitMix64};

const MAX_POOLED_STATES: usize = 128;

#[derive(Debug, Clone, Copy)]
pub struct BeamConfig {
    pub width: usize,
    pub depth: usize,
    pub safety_slots: usize,
    pub max_root_expand: usize,
    pub child_branch: usize,
    pub adaptive_deepen: bool,
    pub deep_width: usize,
    pub deep_depth: usize,
    pub deepen_gap: f32,
    /// Dirichlet root exploration alpha (`0.0` = disabled).
    pub dirichlet_alpha: f32,
    /// Dirichlet mixing epsilon into root priors (`0.0` = disabled).
    pub dirichlet_eps: f32,
    /// Softmax temperature for root action sampling (`0.0` = deterministic greedy).
    pub sample_temp: f32,
    /// Softmax temperature scaling `priority` into clean `root_policy` probabilities.
    pub policy_temp: f32,
    /// KataGo Playout Cap probability of running full `BeamSearch` vs 1-call prior fast step.
    pub playout_beam_prob: f32,
    /// Deterministic PRNG seed for Dirichlet noise & temperature sampling.
    pub rng_seed: u64,
}

impl Default for BeamConfig {
    fn default() -> Self {
        Self {
            width: 8,
            depth: 3,
            safety_slots: 2,
            max_root_expand: 16,
            child_branch: 8,
            adaptive_deepen: false,
            deep_width: 12,
            deep_depth: 4,
            deepen_gap: 2.0,
            dirichlet_alpha: 0.0,
            dirichlet_eps: 0.0,
            sample_temp: 0.0,
            policy_temp: 5.0,
            playout_beam_prob: 0.15,
            rng_seed: 1,
        }
    }
}

impl BeamConfig {
    pub fn selfplay_fast() -> Self {
        Self {
            width: 4,
            depth: 2,
            safety_slots: 2,
            max_root_expand: 14,
            child_branch: 8,
            adaptive_deepen: false,
            dirichlet_alpha: 0.30,
            dirichlet_eps: 0.25,
            sample_temp: 0.50,
            policy_temp: 5.0,
            playout_beam_prob: 0.15,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct RootActionStat<A> {
    pub action: A,
    pub visits: u32,
    pub immediate_eval: EvalScore,
    pub eval: EvalScore,
    /// Clean softmax target probability over backed-up `eval.priority`.
    pub prob: f32,
}

/// Depth-0 post-action child state paired with its evaluation for pairwise `L_rank` supervision.
#[derive(Debug, Clone)]
pub struct SiblingSample<E> {
    pub state: E,
    pub eval: EvalScore,
}

#[derive(Debug, Clone)]
pub struct SearchResult<E: Env> {
    pub best_action: Option<E::Action>,
    pub best_eval: EvalScore,
    pub root_policy: Vec<RootActionStat<E::Action>>,
    /// Depth-0 sibling states collected during full beam search (empty on fast playout-cap steps).
    pub siblings: Vec<SiblingSample<E>>,
    pub nodes_expanded: u32,
    pub deepened: bool,
    pub used_full_beam: bool,
}

impl<E: Env> Default for SearchResult<E> {
    fn default() -> Self {
        Self {
            best_action: None,
            best_eval: EvalScore::default(),
            root_policy: Vec::new(),
            siblings: Vec::new(),
            nodes_expanded: 0,
            deepened: false,
            used_full_beam: false,
        }
    }
}

#[derive(Clone)]
struct BeamNode<E> {
    state: E,
    eval: EvalScore,
    root_idx: usize,
    is_safety: bool,
    hash: u64,
}

/// Reusable scratch buffers and `clone_from` state pool for zero-allocation steady-state `BeamSearch`.
pub struct BeamScratch<E: Env> {
    state_pool: Vec<E>,
    root_legal: Vec<E::Action>,
    child_legal: Vec<E::Action>,
    root_chosen: Vec<(E::Action, bool)>,
    child_chosen: Vec<(E::Action, bool)>,
    priors_buf: Vec<f32>,
    probs_buf: Vec<f32>,
    dir_buf: Vec<f32>,
    scored_root: Vec<(usize, f32, bool, Option<u32>)>,
    scored_child: Vec<(usize, f32, bool)>,
    picked_buf: Vec<bool>,
    seen_groups: Vec<u32>,
    order_buf: Vec<usize>,
    layer_states: Vec<E>,
    layer_evals: Vec<EvalScore>,
    root_meta: Vec<(E::Action, bool)>,
    child_meta: Vec<(usize, bool)>,
    beam: Vec<BeamNode<E>>,
    candidates: Vec<BeamNode<E>>,
    dedup_table: Vec<Option<BeamNode<E>>>,
    unique_nodes: Vec<Option<BeamNode<E>>>,
    unique_order: Vec<(usize, EvalScore, u64, bool)>,
    alt_root_stats: Vec<RootActionStat<E::Action>>,
    alt_siblings: Vec<SiblingSample<E>>,
}

impl<E: Env> Default for BeamScratch<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env> BeamScratch<E> {
    pub fn new() -> Self {
        Self {
            state_pool: Vec::new(),
            root_legal: Vec::new(),
            child_legal: Vec::new(),
            root_chosen: Vec::new(),
            child_chosen: Vec::new(),
            priors_buf: Vec::new(),
            probs_buf: Vec::new(),
            dir_buf: Vec::new(),
            scored_root: Vec::new(),
            scored_child: Vec::new(),
            picked_buf: Vec::new(),
            seen_groups: Vec::new(),
            order_buf: Vec::new(),
            layer_states: Vec::new(),
            layer_evals: Vec::new(),
            root_meta: Vec::new(),
            child_meta: Vec::new(),
            beam: Vec::new(),
            candidates: Vec::new(),
            dedup_table: Vec::new(),
            unique_nodes: Vec::new(),
            unique_order: Vec::new(),
            alt_root_stats: Vec::new(),
            alt_siblings: Vec::new(),
        }
    }

    #[inline]
    fn take_cloned(&mut self, src: &E) -> E {
        if let Some(mut dst) = self.state_pool.pop() {
            dst.clone_from(src);
            dst
        } else {
            src.clone()
        }
    }

    #[inline]
    fn recycle_state(&mut self, s: E) {
        if self.state_pool.len() < MAX_POOLED_STATES {
            self.state_pool.push(s);
        }
    }

    fn recycle_siblings(&mut self, sibs: &mut Vec<SiblingSample<E>>) {
        for s in sibs.drain(..) {
            self.recycle_state(s.state);
        }
    }

    fn recycle_all_active(&mut self) {
        for s in self.layer_states.drain(..) {
            if self.state_pool.len() < MAX_POOLED_STATES {
                self.state_pool.push(s);
            }
        }
        while let Some(n) = self.beam.pop() {
            self.recycle_state(n.state);
        }
        while let Some(n) = self.candidates.pop() {
            self.recycle_state(n.state);
        }
        for slot in &mut self.dedup_table {
            if let Some(n) = slot.take()
                && self.state_pool.len() < MAX_POOLED_STATES
            {
                self.state_pool.push(n.state);
            }
        }
        while let Some(slot) = self.unique_nodes.pop() {
            if let Some(n) = slot {
                self.recycle_state(n.state);
            }
        }
    }
}

pub struct BeamSearch;

impl BeamSearch {
    /// Runs deterministic beam search on `state`, collecting root policy targets and Depth-0 siblings.
    pub fn search<E: Env, V: Evaluator<E>>(
        state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &BeamConfig,
    ) -> SearchResult<E> {
        let mut sc = BeamScratch::new();
        Self::search_with_scratch(state, goal, evaluator, cfg, &mut sc)
    }

    /// Same as `search`, reusing caller-owned `BeamScratch<E>` buffers and state pool.
    pub fn search_with_scratch<E: Env, V: Evaluator<E>>(
        state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &BeamConfig,
        sc: &mut BeamScratch<E>,
    ) -> SearchResult<E> {
        let mut out = SearchResult::default();
        Self::search_into(state, goal, evaluator, cfg, sc, &mut out);
        out
    }

    /// Zero-allocation steady-state beam search writing directly into `out` and recycling
    /// states through `sc`. After warmup, runs with 0 heap allocations for fixed-capacity `Env`s.
    pub fn search_into<E: Env, V: Evaluator<E>>(
        state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &BeamConfig,
        sc: &mut BeamScratch<E>,
        out: &mut SearchResult<E>,
    ) {
        out.best_action = None;
        out.root_policy.clear();
        sc.recycle_siblings(&mut out.siblings);
        out.nodes_expanded = 0;
        out.deepened = false;
        out.used_full_beam = true;

        if state.is_terminal() {
            out.best_eval = evaluator.eval_state(state, goal);
            return;
        }

        state.legal_actions_into(&mut sc.root_legal);
        if sc.root_legal.is_empty() {
            out.best_eval = evaluator.eval_state(state, goal);
            return;
        }

        let mut rng = SplitMix64::new(cfg.rng_seed ^ state.state_hash());
        prefilter_root_actions(
            state,
            sc,
            evaluator,
            goal,
            cfg.max_root_expand.max(1),
            cfg.safety_slots,
            cfg.dirichlet_alpha,
            cfg.dirichlet_eps,
            &mut rng,
        );

        let mut nodes_expanded = run_beam_pass(
            state,
            sc,
            evaluator,
            goal,
            cfg.width,
            cfg.depth,
            cfg,
            &mut out.root_policy,
            &mut out.siblings,
        );

        if out.root_policy.is_empty() {
            out.best_eval = evaluator.eval_state(state, goal);
            out.nodes_expanded = nodes_expanded;
            return;
        }

        let mut deepened = false;
        if cfg.adaptive_deepen && (cfg.deep_width > cfg.width || cfg.deep_depth > cfg.depth) {
            let (top1, top2) = top_two_indices(&out.root_policy);
            let gap = top2.map_or(f32::INFINITY, |i2| {
                (out.root_policy[top1].eval.priority - out.root_policy[i2].eval.priority).abs()
            });
            if gap < cfg.deepen_gap {
                let mut alt_stats = std::mem::take(&mut sc.alt_root_stats);
                let mut alt_sibs = std::mem::take(&mut sc.alt_siblings);
                let deep_nodes = run_beam_pass(
                    state,
                    sc,
                    evaluator,
                    goal,
                    cfg.deep_width.max(cfg.width),
                    cfg.deep_depth.max(cfg.depth),
                    cfg,
                    &mut alt_stats,
                    &mut alt_sibs,
                );
                nodes_expanded = nodes_expanded.saturating_add(deep_nodes);
                if !alt_stats.is_empty() {
                    std::mem::swap(&mut out.root_policy, &mut alt_stats);
                    std::mem::swap(&mut out.siblings, &mut alt_sibs);
                    deepened = true;
                }
                alt_stats.clear();
                sc.recycle_siblings(&mut alt_sibs);
                sc.alt_root_stats = alt_stats;
                sc.alt_siblings = alt_sibs;
            }
        }

        // Clean softmax policy target over backed-up priority (no visit-count bias).
        let tau = cfg.policy_temp.max(1e-4);
        let max_p = out
            .root_policy
            .iter()
            .map(|r| r.eval.priority)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for r in &mut out.root_policy {
            let w = ((r.eval.priority - max_p) / tau).exp();
            r.prob = w;
            sum_exp += w;
        }
        if sum_exp > 0.0 {
            let inv = 1.0 / sum_exp;
            for r in &mut out.root_policy {
                r.prob *= inv;
            }
        }

        let best_idx = if cfg.sample_temp > 0.0 && out.root_policy.len() > 1 {
            sample_top_k(&out.root_policy, tau * cfg.sample_temp, &mut rng, &mut sc.order_buf)
        } else {
            (0..out.root_policy.len())
                .max_by(|&a, &b| cmp_root_stat(&out.root_policy[a], &out.root_policy[b]))
                .unwrap()
        };

        out.best_action = Some(out.root_policy[best_idx].action.clone());
        out.best_eval = out.root_policy[best_idx].eval;
        out.nodes_expanded = nodes_expanded;
        out.deepened = deepened;
        out.used_full_beam = true;
    }

    /// KataGo Playout Cap Randomization step:
    /// - With probability `cfg.playout_beam_prob` (or when `force_full_beam`), runs full `BeamSearch`
    ///   recording clean `root_policy` targets and Depth-0 siblings (`used_full_beam = true`).
    /// - Otherwise runs a single `prior_actions` call with Dirichlet + temperature exploration
    ///   (`used_full_beam = false`), yielding 4-5x faster self-play without polluting policy targets.
    pub fn step_with_playout_cap<E: Env, V: Evaluator<E>>(
        state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &BeamConfig,
        force_full_beam: bool,
        rng: &mut SplitMix64,
    ) -> SearchResult<E> {
        let mut sc = BeamScratch::new();
        let mut out = SearchResult::default();
        Self::step_with_playout_cap_into(state, goal, evaluator, cfg, force_full_beam, rng, &mut sc, &mut out);
        out
    }

    /// Zero-allocation steady-state KataGo Playout Cap step reusing `sc` and `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_playout_cap_into<E: Env, V: Evaluator<E>>(
        state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &BeamConfig,
        force_full_beam: bool,
        rng: &mut SplitMix64,
        sc: &mut BeamScratch<E>,
        out: &mut SearchResult<E>,
    ) {
        let do_full = force_full_beam
            || cfg.playout_beam_prob >= 1.0
            || rng.next_f32() < cfg.playout_beam_prob.clamp(0.0, 1.0);
        if do_full {
            let mut step_cfg = *cfg;
            step_cfg.rng_seed = rng.next_u64();
            Self::search_into(state, goal, evaluator, &step_cfg, sc, out);
            return;
        }

        out.best_action = None;
        out.root_policy.clear();
        sc.recycle_siblings(&mut out.siblings);
        out.nodes_expanded = 0;
        out.deepened = false;
        out.used_full_beam = false;

        let state_eval = evaluator.eval_state(state, goal);
        out.best_eval = state_eval;
        if state.is_terminal() {
            return;
        }
        state.legal_actions_into(&mut sc.root_legal);
        if sc.root_legal.is_empty() {
            return;
        }

        evaluator.prior_actions(state, &sc.root_legal, goal, &mut sc.priors_buf);

        let max_p = sc
            .priors_buf
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let temp = cfg.sample_temp.max(0.25);
        sc.probs_buf.clear();
        let mut sum_p = 0.0f32;
        for &p in &sc.priors_buf {
            let w = ((p - max_p) / temp).exp();
            sc.probs_buf.push(w);
            sum_p += w;
        }
        let inv_sum = 1.0 / sum_p.max(1e-8);
        for p in &mut sc.probs_buf {
            *p *= inv_sum;
        }
        if cfg.dirichlet_eps > 0.0 && cfg.dirichlet_alpha > 0.0 {
            let eps = cfg.dirichlet_eps.clamp(0.0, 1.0);
            rng.sample_dirichlet_into(sc.probs_buf.len(), cfg.dirichlet_alpha, &mut sc.dir_buf);
            for i in 0..sc.probs_buf.len() {
                sc.probs_buf[i] = (1.0 - eps) * sc.probs_buf[i] + eps * sc.dir_buf[i];
            }
        }

        let chosen_idx = if cfg.sample_temp > 0.0 {
            let mut draw = rng.next_f32();
            let mut picked = sc.probs_buf.len() - 1;
            for (i, &p) in sc.probs_buf.iter().enumerate() {
                draw -= p;
                if draw <= 0.0 {
                    picked = i;
                    break;
                }
            }
            picked
        } else {
            (0..sc.probs_buf.len())
                .max_by(|&a, &b| sc.probs_buf[a].total_cmp(&sc.probs_buf[b]))
                .unwrap()
        };

        out.best_action = Some(sc.root_legal[chosen_idx].clone());
        out.nodes_expanded = 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_beam_pass<E: Env, V: Evaluator<E>>(
    root: &E,
    sc: &mut BeamScratch<E>,
    evaluator: &V,
    goal: &E::Goal,
    width: usize,
    depth: usize,
    cfg: &BeamConfig,
    root_stats: &mut Vec<RootActionStat<E::Action>>,
    siblings: &mut Vec<SiblingSample<E>>,
) -> u32 {
    root_stats.clear();
    sc.recycle_siblings(siblings);
    sc.recycle_all_active();
    sc.layer_evals.clear();
    sc.root_meta.clear();
    let mut nodes_expanded = 0u32;

    let child_limit = cfg.child_branch.max(1);

    // Depth 0: expand root actions and evaluate in a single batch.
    let root_len = sc.root_chosen.len();
    for i in 0..root_len {
        let mut next = sc.take_cloned(root);
        let action = sc.root_chosen[i].0.clone();
        let is_safety = sc.root_chosen[i].1;
        if next.apply(&action).is_err() {
            sc.recycle_state(next);
            continue;
        }
        nodes_expanded += 1;
        sc.layer_states.push(next);
        sc.root_meta.push((action, is_safety));
    }

    if sc.layer_states.is_empty() {
        return nodes_expanded;
    }

    evaluator.eval_states_shared_goal(&sc.layer_states, goal, &mut sc.layer_evals);
    debug_assert_eq!(sc.layer_evals.len(), sc.layer_states.len());

    let n_layer = sc.layer_states.len();
    // Drain layer_states/root_meta while borrowing sc.state_pool safely via swap.
    let mut layer_states = std::mem::take(&mut sc.layer_states);
    let mut root_meta = std::mem::take(&mut sc.root_meta);
    for (i, (next, (action, is_safety))) in
        layer_states.drain(..).zip(root_meta.drain(..)).enumerate()
    {
        let ev = sc.layer_evals[i];
        let ridx = root_stats.len();
        root_stats.push(RootActionStat {
            action,
            visits: 1,
            immediate_eval: ev,
            eval: ev,
            prob: 0.0,
        });
        if depth > 1 {
            let sib_state = sc.take_cloned(&next);
            siblings.push(SiblingSample {
                state: sib_state,
                eval: ev,
            });
            sc.beam.push(BeamNode {
                hash: next.state_hash(),
                state: next,
                eval: ev,
                root_idx: ridx,
                is_safety,
            });
        } else {
            siblings.push(SiblingSample {
                state: next,
                eval: ev,
            });
        }
    }
    debug_assert_eq!(n_layer, root_stats.len());
    sc.layer_states = layer_states;
    sc.root_meta = root_meta;

    if root_stats.is_empty() || depth <= 1 {
        return nodes_expanded;
    }

    select_beam_with_safety_in_place(sc, true, width, cfg.safety_slots);

    for d in 1..depth {
        let is_final_depth = d + 1 == depth;
        sc.candidates.clear();
        sc.layer_states.clear();
        sc.child_meta.clear();

        let beam_len = sc.beam.len();
        for bi in 0..beam_len {
            if sc.beam[bi].state.is_terminal() {
                if !is_final_depth {
                    let cloned_state = if let Some(mut dst) = sc.state_pool.pop() {
                        dst.clone_from(&sc.beam[bi].state);
                        dst
                    } else {
                        sc.beam[bi].state.clone()
                    };
                    let n = &sc.beam[bi];
                    sc.candidates.push(BeamNode {
                        state: cloned_state,
                        eval: n.eval,
                        root_idx: n.root_idx,
                        is_safety: n.is_safety,
                        hash: n.hash,
                    });
                }
                continue;
            }
            sc.beam[bi].state.legal_actions_into(&mut sc.child_legal);
            if sc.child_legal.is_empty() {
                if !is_final_depth {
                    let cloned_state = if let Some(mut dst) = sc.state_pool.pop() {
                        dst.clone_from(&sc.beam[bi].state);
                        dst
                    } else {
                        sc.beam[bi].state.clone()
                    };
                    let n = &sc.beam[bi];
                    sc.candidates.push(BeamNode {
                        state: cloned_state,
                        eval: n.eval,
                        root_idx: n.root_idx,
                        is_safety: n.is_safety,
                        hash: n.hash,
                    });
                }
                continue;
            }

            prefilter_child_actions(
                &sc.beam[bi].state,
                &sc.child_legal,
                evaluator,
                goal,
                child_limit,
                cfg.safety_slots,
                &mut sc.priors_buf,
                &mut sc.scored_child,
                &mut sc.picked_buf,
                &mut sc.child_chosen,
            );

            let node_ridx = sc.beam[bi].root_idx;
            let node_safety = sc.beam[bi].is_safety;
            let chosen_len = sc.child_chosen.len();
            for ci in 0..chosen_len {
                let mut next = if let Some(mut dst) = sc.state_pool.pop() {
                    dst.clone_from(&sc.beam[bi].state);
                    dst
                } else {
                    sc.beam[bi].state.clone()
                };
                if next.apply(&sc.child_chosen[ci].0).is_err() {
                    if sc.state_pool.len() < MAX_POOLED_STATES {
                        sc.state_pool.push(next);
                    }
                    continue;
                }
                nodes_expanded += 1;
                sc.layer_states.push(next);
                sc.child_meta.push((node_ridx, node_safety || sc.child_chosen[ci].1));
            }
        }

        while let Some(n) = sc.beam.pop() {
            sc.recycle_state(n.state);
        }

        if !sc.layer_states.is_empty() {
            evaluator.eval_states_shared_goal(&sc.layer_states, goal, &mut sc.layer_evals);
            if is_final_depth {
                // Final depth only updates root stats; skip hashing, candidates, and beam selection.
                for ((next, (ridx, _)), ev) in sc
                    .layer_states
                    .drain(..)
                    .zip(sc.child_meta.drain(..))
                    .zip(sc.layer_evals.iter().copied())
                {
                    root_stats[ridx].visits += 1;
                    if ev.cmp_priority(&root_stats[ridx].eval) == Ordering::Greater {
                        root_stats[ridx].eval = ev;
                    }
                    if sc.state_pool.len() < MAX_POOLED_STATES {
                        sc.state_pool.push(next);
                    }
                }
            } else {
                for ((next, (ridx, is_safety)), ev) in sc
                    .layer_states
                    .drain(..)
                    .zip(sc.child_meta.drain(..))
                    .zip(sc.layer_evals.iter().copied())
                {
                    root_stats[ridx].visits += 1;
                    if ev.cmp_priority(&root_stats[ridx].eval) == Ordering::Greater {
                        root_stats[ridx].eval = ev;
                    }
                    sc.candidates.push(BeamNode {
                        hash: next.state_hash(),
                        state: next,
                        eval: ev,
                        root_idx: ridx,
                        is_safety,
                    });
                }
            }
        }

        if !is_final_depth {
            if sc.candidates.is_empty() {
                break;
            }
            select_beam_with_safety_in_place(sc, false, width, cfg.safety_slots);
        }
    }

    while let Some(n) = sc.beam.pop() {
        sc.recycle_state(n.state);
    }

    nodes_expanded
}

#[inline]
fn cmp_root_stat<A>(a: &RootActionStat<A>, b: &RootActionStat<A>) -> Ordering {
    a.eval
        .cmp_priority(&b.eval)
        .then_with(|| a.immediate_eval.cmp_priority(&b.immediate_eval))
        .then_with(|| a.visits.cmp(&b.visits))
}

fn top_two_indices<A>(stats: &[RootActionStat<A>]) -> (usize, Option<usize>) {
    let mut best = 0usize;
    let mut second: Option<usize> = None;
    for i in 1..stats.len() {
        if cmp_root_stat(&stats[i], &stats[best]) == Ordering::Greater {
            second = Some(best);
            best = i;
        } else if second.is_none_or(|s| cmp_root_stat(&stats[i], &stats[s]) == Ordering::Greater) {
            second = Some(i);
        }
    }
    (best, second)
}

fn sample_top_k<A>(
    stats: &[RootActionStat<A>],
    tau: f32,
    rng: &mut SplitMix64,
    order_buf: &mut Vec<usize>,
) -> usize {
    order_buf.clear();
    order_buf.extend(0..stats.len());
    let k = order_buf.len().min(6);
    if order_buf.len() > k {
        order_buf.select_nth_unstable_by(k - 1, |&a, &b| cmp_root_stat(&stats[b], &stats[a]));
    }
    order_buf[..k].sort_unstable_by(|&a, &b| cmp_root_stat(&stats[b], &stats[a]));
    let top = &order_buf[..k];
    let tau = tau.max(1e-4);
    let max_p = stats[top[0]].eval.priority;

    let mut weights = [0.0f32; 6];
    let mut total = 0.0f32;
    for (slot, &idx) in top.iter().enumerate() {
        let w = ((stats[idx].eval.priority - max_p) / tau).exp();
        weights[slot] = w;
        total += w;
    }
    if total <= 0.0 {
        return top[0];
    }
    let mut r = rng.next_f32() * total;
    for (slot, &idx) in top.iter().enumerate() {
        r -= weights[slot];
        if r <= 0.0 {
            return idx;
        }
    }
    top[k - 1]
}

#[allow(clippy::too_many_arguments)]
fn prefilter_root_actions<E: Env, V: Evaluator<E>>(
    state: &E,
    sc: &mut BeamScratch<E>,
    evaluator: &V,
    goal: &E::Goal,
    limit: usize,
    safety_keep: usize,
    dirichlet_alpha: f32,
    dirichlet_eps: f32,
    rng: &mut SplitMix64,
) {
    sc.root_chosen.clear();
    if sc.root_legal.len() <= limit {
        for a in &sc.root_legal {
            let saf = state.is_safety_action(a);
            sc.root_chosen.push((a.clone(), saf));
        }
        return;
    }

    evaluator.prior_actions(state, &sc.root_legal, goal, &mut sc.priors_buf);

    if dirichlet_eps > 0.0 && dirichlet_alpha > 0.0 {
        let eps = dirichlet_eps.clamp(0.0, 1.0);
        let max_p = sc
            .priors_buf
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        sc.probs_buf.clear();
        let mut sum_p = 0.0f32;
        for &p in &sc.priors_buf {
            let e = ((p - max_p) / 4.0).exp();
            sc.probs_buf.push(e);
            sum_p += e;
        }
        let inv_sum = 1.0 / sum_p.max(1e-8);
        for p in &mut sc.probs_buf {
            *p *= inv_sum;
        }
        rng.sample_dirichlet_into(sc.probs_buf.len(), dirichlet_alpha, &mut sc.dir_buf);
        for i in 0..sc.probs_buf.len() {
            sc.priors_buf[i] = (1.0 - eps) * sc.probs_buf[i] + eps * sc.dir_buf[i];
        }
    }

    sc.scored_root.clear();
    let mut has_any_group = false;
    let mut has_any_safety = false;
    for (i, a) in sc.root_legal.iter().enumerate() {
        let saf = state.is_safety_action(a);
        let grp = state.action_group_key(a);
        has_any_safety |= saf;
        has_any_group |= grp.is_some();
        sc.scored_root.push((
            i,
            sc.priors_buf.get(i).copied().unwrap_or(0.0),
            saf,
            grp,
        ));
    }
    let cmp_root = |a: &(usize, f32, bool, Option<u32>), b: &(usize, f32, bool, Option<u32>)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    if !has_any_group {
        let safety_cap = if has_any_safety {
            safety_keep.min(limit.saturating_sub(1).max(1))
        } else {
            0
        };
        if safety_cap == 0 {
            if limit < sc.scored_root.len() {
                sc.scored_root.select_nth_unstable_by(limit - 1, cmp_root);
            }
            let take = limit.min(sc.scored_root.len());
            sc.scored_root[..take].sort_unstable_by(cmp_root);
            for &(idx, _, saf, _) in &sc.scored_root[..take] {
                sc.root_chosen.push((sc.root_legal[idx].clone(), saf));
            }
        } else {
            let mut saf_n = 0usize;
            for i in 0..sc.scored_root.len() {
                if sc.scored_root[i].2 {
                    sc.scored_root.swap(i, saf_n);
                    saf_n += 1;
                }
            }
            let r = safety_cap.min(saf_n);
            if r > 0 {
                if saf_n > r {
                    sc.scored_root[..saf_n].select_nth_unstable_by(r - 1, cmp_root);
                }
                sc.scored_root[..r].sort_unstable_by(cmp_root);
                for &(idx, _, _, _) in &sc.scored_root[..r] {
                    sc.root_chosen.push((sc.root_legal[idx].clone(), true));
                }
            }
            let rem = limit.saturating_sub(r);
            if rem > 0 && r < sc.scored_root.len() {
                let suffix = &mut sc.scored_root[r..];
                let take = rem.min(suffix.len());
                if suffix.len() > take {
                    suffix.select_nth_unstable_by(take - 1, cmp_root);
                }
                suffix[..take].sort_unstable_by(cmp_root);
                for &(idx, _, saf, _) in &suffix[..take] {
                    sc.root_chosen.push((sc.root_legal[idx].clone(), saf));
                }
            }
        }
        return;
    }

    sc.scored_root.sort_unstable_by(cmp_root);

    sc.picked_buf.clear();
    sc.picked_buf.resize(sc.root_legal.len(), false);
    sc.seen_groups.clear();

    // 1. Per-group #1 action diversity quota (e.g. one best action per active unit).
    for &(idx, _, saf, group) in &sc.scored_root {
        if sc.root_chosen.len() >= limit {
            break;
        }
        if let Some(g) = group
            && !sc.seen_groups.contains(&g)
        {
            sc.seen_groups.push(g);
            sc.picked_buf[idx] = true;
            sc.root_chosen.push((sc.root_legal[idx].clone(), saf));
        }
    }

    // 2. Reserve safety slots.
    let mut safety_taken = sc.root_chosen.iter().filter(|(_, s)| *s).count();
    let safety_cap = safety_keep.min(limit.saturating_sub(1).max(1));
    for &(idx, _, saf, _) in &sc.scored_root {
        if sc.root_chosen.len() >= limit || safety_taken >= safety_cap {
            break;
        }
        if saf && !sc.picked_buf[idx] {
            sc.picked_buf[idx] = true;
            safety_taken += 1;
            sc.root_chosen.push((sc.root_legal[idx].clone(), true));
        }
    }

    // 3. Fill remaining slots by highest prior score.
    for &(idx, _, saf, _) in &sc.scored_root {
        if sc.root_chosen.len() >= limit {
            break;
        }
        if !sc.picked_buf[idx] {
            sc.picked_buf[idx] = true;
            sc.root_chosen.push((sc.root_legal[idx].clone(), saf));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prefilter_child_actions<E: Env, V: Evaluator<E>>(
    state: &E,
    legal: &[E::Action],
    evaluator: &V,
    goal: &E::Goal,
    limit: usize,
    safety_keep: usize,
    priors_buf: &mut Vec<f32>,
    scored_buf: &mut Vec<(usize, f32, bool)>,
    picked_buf: &mut Vec<bool>,
    chosen: &mut Vec<(E::Action, bool)>,
) {
    chosen.clear();
    if legal.len() <= limit {
        for a in legal {
            let saf = state.is_safety_action(a);
            chosen.push((a.clone(), saf));
        }
        return;
    }

    evaluator.prior_actions(state, legal, goal, priors_buf);
    scored_buf.clear();
    for (i, a) in legal.iter().enumerate() {
        scored_buf.push((
            i,
            priors_buf.get(i).copied().unwrap_or(0.0),
            state.is_safety_action(a),
        ));
    }

    let cmp_scored = |a: &(usize, f32, bool), b: &(usize, f32, bool)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    picked_buf.clear();
    picked_buf.resize(legal.len(), false);
    let safety_cap = safety_keep.min(limit.saturating_sub(1).max(1));
    let top_k = (limit * 2).min(scored_buf.len());

    if scored_buf.len() > top_k + 8 {
        // O(N) safety selection + partial top-K pruning via `select_nth_unstable_by` without full sort.
        if safety_cap > 0 {
            let mut saf_len = 0usize;
            let mut saf_top = [(0usize, f32::NEG_INFINITY); 16];
            let cap = safety_cap.min(saf_top.len());
            for &(idx, p, saf) in scored_buf.iter() {
                if !saf {
                    continue;
                }
                let mut pos = saf_len;
                while pos > 0 {
                    let (si, sp) = saf_top[pos - 1];
                    let better =
                        p.total_cmp(&sp).then_with(|| si.cmp(&idx)) == Ordering::Greater;
                    if better {
                        if pos < cap {
                            saf_top[pos] = saf_top[pos - 1];
                        }
                        pos -= 1;
                    } else {
                        break;
                    }
                }
                if pos < cap {
                    saf_top[pos] = (idx, p);
                    if saf_len < cap {
                        saf_len += 1;
                    }
                }
            }
            for &(idx, _) in &saf_top[..saf_len] {
                if chosen.len() >= safety_cap {
                    break;
                }
                picked_buf[idx] = true;
                chosen.push((legal[idx].clone(), true));
            }
        }

        scored_buf.select_nth_unstable_by(top_k - 1, cmp_scored);
        scored_buf[..top_k].sort_unstable_by(cmp_scored);
        for &(idx, _, saf) in &scored_buf[..top_k] {
            if chosen.len() >= limit {
                break;
            }
            if !picked_buf[idx] {
                picked_buf[idx] = true;
                chosen.push((legal[idx].clone(), saf));
            }
        }
        return;
    }

    scored_buf.sort_unstable_by(cmp_scored);
    let mut safety_taken = 0usize;
    for &(idx, _, saf) in scored_buf.iter() {
        if safety_taken >= safety_cap || chosen.len() >= limit {
            break;
        }
        if saf {
            picked_buf[idx] = true;
            safety_taken += 1;
            chosen.push((legal[idx].clone(), true));
        }
    }
    for &(idx, _, saf) in scored_buf.iter() {
        if chosen.len() >= limit {
            break;
        }
        if !picked_buf[idx] {
            picked_buf[idx] = true;
            chosen.push((legal[idx].clone(), saf));
        }
    }
}

/// Deduplicates beam candidates via a reusable open-addressed `u64` table (zero HashMap allocs),
/// ranks deterministically by `(priority desc, value desc, state_hash asc)` with `select_nth_unstable_by`
/// partial top-K pruning, and recycles evicted states into `sc.state_pool`.
fn select_beam_with_safety_in_place<E: Env>(
    sc: &mut BeamScratch<E>,
    from_beam: bool,
    width: usize,
    safety_slots: usize,
) {
    let src_len = if from_beam {
        sc.beam.len()
    } else {
        sc.candidates.len()
    };
    let table_cap = (src_len * 2).max(16).next_power_of_two();
    if sc.dedup_table.len() < table_cap {
        sc.dedup_table.resize_with(table_cap, || None);
    } else {
        for slot in sc.dedup_table[..table_cap].iter_mut() {
            if let Some(n) = slot.take()
                && sc.state_pool.len() < MAX_POOLED_STATES
            {
                sc.state_pool.push(n.state);
            }
        }
    }
    let mask = table_cap - 1;

    let src_vec = if from_beam {
        &mut sc.beam
    } else {
        &mut sc.candidates
    };
    for node in src_vec.drain(..) {
        let mut idx = ((node.hash ^ (node.hash >> 32)) as usize) & mask;
        loop {
            match &mut sc.dedup_table[idx] {
                None => {
                    sc.dedup_table[idx] = Some(node);
                    break;
                }
                Some(existing) if existing.hash == node.hash => {
                    if node.eval.cmp_priority(&existing.eval) == Ordering::Greater {
                        let old = std::mem::replace(existing, node);
                        if sc.state_pool.len() < MAX_POOLED_STATES {
                            sc.state_pool.push(old.state);
                        }
                    } else if sc.state_pool.len() < MAX_POOLED_STATES {
                        sc.state_pool.push(node.state);
                    }
                    break;
                }
                Some(_) => {
                    idx = (idx + 1) & mask;
                }
            }
        }
    }

    sc.unique_nodes.clear();
    sc.unique_order.clear();
    for slot in sc.dedup_table[..table_cap].iter_mut() {
        if let Some(node) = slot.take() {
            let uidx = sc.unique_nodes.len();
            sc.unique_order
                .push((uidx, node.eval, node.hash, node.is_safety));
            sc.unique_nodes.push(Some(node));
        }
    }

    let cmp_ord = |a: &(usize, EvalScore, u64, bool), b: &(usize, EvalScore, u64, bool)| {
        b.1.cmp_priority(&a.1).then_with(|| a.2.cmp(&b.2))
    };
    let n = sc.unique_order.len();
    let width = width.max(1);
    let reserved = safety_slots.min(width);
    sc.beam.clear();

    if n > 0 {
        if reserved == 0 {
            let take = width.min(n);
            if n > take {
                sc.unique_order.select_nth_unstable_by(take - 1, cmp_ord);
            }
            sc.unique_order[..take].sort_unstable_by(cmp_ord);
            for &(uidx, _, _, _) in &sc.unique_order[..take] {
                if let Some(node) = sc.unique_nodes[uidx].take() {
                    sc.beam.push(node);
                }
            }
        } else {
            // Partition safety items first, select top R safety, then top (width - R) from suffix.
            let mut safety_count = 0usize;
            for i in 0..n {
                if sc.unique_order[i].3 {
                    sc.unique_order.swap(safety_count, i);
                    safety_count += 1;
                }
            }
            let r = safety_count.min(reserved);
            if r > 0 {
                if safety_count > r {
                    sc.unique_order[..safety_count].select_nth_unstable_by(r - 1, cmp_ord);
                }
                sc.unique_order[..r].sort_unstable_by(cmp_ord);
                for &(uidx, _, _, _) in &sc.unique_order[..r] {
                    if let Some(node) = sc.unique_nodes[uidx].take() {
                        sc.beam.push(node);
                    }
                }
            }
            let rem = (width - r).min(n - r);
            if rem > 0 {
                let suffix = &mut sc.unique_order[r..n];
                if suffix.len() > rem {
                    suffix.select_nth_unstable_by(rem - 1, cmp_ord);
                }
                suffix[..rem].sort_unstable_by(cmp_ord);
                for &(uidx, _, _, _) in &suffix[..rem] {
                    if let Some(node) = sc.unique_nodes[uidx].take() {
                        sc.beam.push(node);
                    }
                }
            }
        }
    }
    for node in sc.unique_nodes.drain(..).flatten() {
        if sc.state_pool.len() < MAX_POOLED_STATES {
            sc.state_pool.push(node.state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::{SplitMix64, TerminalMetrics};

    #[derive(Clone, Debug)]
    struct GoalCount(usize);

    #[derive(Clone)]
    struct ParityEnv {
        x: i32,
        step: u8,
        max_steps: u8,
    }

    impl Env for ParityEnv {
        type Action = i32;
        type Goal = GoalCount;

        fn legal_actions_into(&self, out: &mut Vec<i32>) {
            out.clear();
            if self.is_terminal() {
                return;
            }
            out.extend_from_slice(&[-3, -1, 0, 1, 2, 3]);
        }

        fn apply(&mut self, action: &i32) -> Result<(), &'static str> {
            self.x += *action;
            self.step += 1;
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.step >= self.max_steps || self.x <= -6 || self.x >= 9
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics {
                value: (self.x as f32 / 10.0).clamp(-1.0, 1.0),
                score: self.x as f32 * 5.0,
                is_win: self.x >= 5,
                ..Default::default()
            }
        }

        fn state_hash(&self) -> u64 {
            ((self.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (self.step as u64)
        }

        fn default_goal(&self) -> GoalCount {
            GoalCount(7)
        }

        fn is_safety_action(&self, action: &i32) -> bool {
            *action == -3 || *action == 0
        }
    }

    struct ParityEval {
        shared_calls: std::sync::atomic::AtomicUsize,
    }

    impl Evaluator<ParityEnv> for ParityEval {
        fn eval_state(&self, state: &ParityEnv, goal: &GoalCount) -> EvalScore {
            let v = (state.x * 4 + goal.0 as i32) as f32 - state.step as f32 * 0.5;
            EvalScore::scalar(v)
        }

        fn eval_states_shared_goal(
            &self,
            states: &[ParityEnv],
            goal: &GoalCount,
            out: &mut Vec<EvalScore>,
        ) {
            self.shared_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            out.clear();
            out.reserve(states.len());
            for s in states {
                out.push(self.eval_state(s, goal));
            }
        }

        fn prior_actions(
            &self,
            _state: &ParityEnv,
            actions: &[i32],
            _goal: &GoalCount,
            out: &mut Vec<f32>,
        ) {
            out.clear();
            for &a in actions {
                out.push(a as f32 * 0.7);
            }
        }
    }

    /// Reference pre-Wave-14 selection: full sort then two-pass reserved safety + fill.
    fn reference_select_beam(
        nodes: Vec<BeamNode<ParityEnv>>,
        width: usize,
        safety_slots: usize,
    ) -> Vec<(u64, EvalScore, bool)> {
        let mut dedup: std::collections::HashMap<u64, BeamNode<ParityEnv>> =
            std::collections::HashMap::new();
        for n in nodes {
            dedup
                .entry(n.hash)
                .and_modify(|e| {
                    if n.eval.cmp_priority(&e.eval) == Ordering::Greater {
                        *e = n.clone();
                    }
                })
                .or_insert(n);
        }
        let mut items: Vec<BeamNode<ParityEnv>> = dedup.into_values().collect();
        items.sort_by(|a, b| {
            b.eval
                .cmp_priority(&a.eval)
                .then_with(|| a.hash.cmp(&b.hash))
        });
        let width = width.max(1);
        let reserved = safety_slots.min(width);
        let mut picked = Vec::new();
        let mut used = vec![false; items.len()];
        for (i, n) in items.iter().enumerate() {
            if picked.len() >= reserved {
                break;
            }
            if n.is_safety {
                used[i] = true;
                picked.push((n.hash, n.eval, n.is_safety));
            }
        }
        for (i, n) in items.iter().enumerate() {
            if picked.len() >= width {
                break;
            }
            if !used[i] {
                used[i] = true;
                picked.push((n.hash, n.eval, n.is_safety));
            }
        }
        picked
    }

    #[test]
    fn select_beam_partitioned_matches_reference_across_all_edge_cases() {
        let mut rng = SplitMix64::new(0xBEEF_1414);
        let mut sc = BeamScratch::<ParityEnv>::new();

        for &n in &[0usize, 1, 3, 8, 25] {
            for &width in &[1usize, 3, 8, 12] {
                for &safety_slots in &[0usize, 1, 3, 8] {
                    for mode in 0..4u8 {
                        let mut nodes: Vec<BeamNode<ParityEnv>> = Vec::with_capacity(n);
                        for i in 0..n {
                            // Include deliberate priority ties & duplicate hashes.
                            let pri = ((rng.next_u64() % 7) as f32) * 1.5;
                            let hash = if i > 0 && rng.next_u64() % 6 == 0 {
                                nodes[i - 1].hash
                            } else {
                                ((i as u64 + 1) * 1009) ^ rng.next_u64()
                            };
                            let is_safety = match mode {
                                0 => false,                   // zero safety
                                1 => true,                    // all safety
                                2 => i % 2 == 0,              // half safety (surplus)
                                _ => rng.next_u64() % 5 == 0, // sparse safety
                            };
                            nodes.push(BeamNode {
                                state: ParityEnv {
                                    x: i as i32,
                                    step: 1,
                                    max_steps: 4,
                                },
                                eval: EvalScore::scalar(pri),
                                root_idx: i % 4,
                                is_safety,
                                hash,
                            });
                        }

                        let expected = reference_select_beam(nodes.clone(), width, safety_slots);
                        sc.candidates = nodes;
                        select_beam_with_safety_in_place(&mut sc, false, width, safety_slots);
                        let got: Vec<(u64, EvalScore, bool)> = sc
                            .beam
                            .iter()
                            .map(|b| (b.hash, b.eval, b.is_safety))
                            .collect();
                        assert_eq!(
                            got, expected,
                            "mismatch for n={n} width={width} safety_slots={safety_slots} mode={mode}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn final_depth_beam_preserves_depth1_siblings_adaptive_deepen_and_shared_goal() {
        let env = ParityEnv {
            x: 0,
            step: 0,
            max_steps: 4,
        };
        let goal = env.default_goal();
        let eval = ParityEval {
            shared_calls: std::sync::atomic::AtomicUsize::new(0),
        };

        // Depth 1 preserves siblings.
        let cfg1 = BeamConfig {
            width: 4,
            depth: 1,
            safety_slots: 1,
            max_root_expand: 6,
            child_branch: 4,
            ..BeamConfig::default()
        };
        let r1 = BeamSearch::search(&env, &goal, &eval, &cfg1);
        assert_eq!(r1.siblings.len(), 6);
        assert_eq!(r1.best_action, Some(3));
        assert!(eval.shared_calls.load(std::sync::atomic::Ordering::Relaxed) >= 1);

        // Depth 3 + adaptive deepening preserves siblings, root stats, and best action.
        let cfg3 = BeamConfig {
            width: 4,
            depth: 3,
            safety_slots: 2,
            max_root_expand: 6,
            child_branch: 4,
            adaptive_deepen: true,
            deep_width: 6,
            deep_depth: 4,
            deepen_gap: 100.0, // force adaptive deepen
            ..BeamConfig::default()
        };
        let r3 = BeamSearch::search(&env, &goal, &eval, &cfg3);
        assert!(r3.deepened);
        assert_eq!(r3.siblings.len(), 6);
        assert_eq!(r3.best_action, Some(3));
        assert!(r3.root_policy.iter().all(|s| s.visits >= 1));
    }
}
