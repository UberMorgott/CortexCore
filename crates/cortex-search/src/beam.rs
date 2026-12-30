//! Deterministic generic `BeamSearch<E>` with KataGo Playout Cap Randomization,
//! Dirichlet root noise, per-actor diversity, safety slots, Depth-0 sibling extraction,
//! reusable `BeamScratch<E>` state/buffer pooling (`clone_from`), open-addressed `u64`
//! deduplication, and `select_nth_unstable_by` partial top-K pruning.

use std::cmp::Ordering;

use cortex_env::{Env, EvalScore, Evaluator, SplitMix64};

const MAX_POOLED_STATES: usize = 128;
const DEDUP_EMPTY: u32 = u32::MAX;

/// Compact open-addressed dedup slot (16B: 4 slots per 64B cache line).
#[derive(Clone, Copy)]
struct DedupSlot {
    hash: u64,
    winner: u32,
    priority: f32,
}

const _: () = assert!(core::mem::size_of::<DedupSlot>() <= 16);

#[derive(Clone, Copy)]
struct CandMeta {
    eval: EvalScore,
    hash: u64,
    root_idx: u32,
    is_safety: bool,
}

/// Compact top-K ranking entry (24B, omitting `EvalScore::aux` payload).
#[derive(Clone, Copy)]
struct UniqueOrderEntry {
    hash: u64,
    priority: f32,
    value: f32,
    cand_idx: u32,
    is_safety: bool,
}

const _: () = assert!(core::mem::size_of::<UniqueOrderEntry>() <= 24);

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
    cand_meta: Vec<CandMeta>,
    dedup_table: Vec<DedupSlot>,
    touched_slots: Vec<u32>,
    unique_order: Vec<UniqueOrderEntry>,
    winner_extract: Vec<(u32, u32)>,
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
            cand_meta: Vec::new(),
            dedup_table: Vec::new(),
            touched_slots: Vec::new(),
            unique_order: Vec::new(),
            winner_extract: Vec::new(),
            alt_root_stats: Vec::new(),
            alt_siblings: Vec::new(),
        }
    }

    #[inline]
    fn take_cloned(&mut self, src: &E) -> E {
        if core::mem::needs_drop::<E>()
            && let Some(mut dst) = self.state_pool.pop()
        {
            dst.clone_from(src);
            dst
        } else {
            src.clone()
        }
    }

    #[inline]
    fn recycle_state(&mut self, s: E) {
        if core::mem::needs_drop::<E>() && self.state_pool.len() < MAX_POOLED_STATES {
            self.state_pool.push(s);
        }
    }

    fn recycle_siblings(&mut self, sibs: &mut Vec<SiblingSample<E>>) {
        if core::mem::needs_drop::<E>() {
            let rem = MAX_POOLED_STATES.saturating_sub(self.state_pool.len());
            if rem > 0 {
                let take = rem.min(sibs.len());
                let split = sibs.len() - take;
                for s in sibs.drain(split..) {
                    self.state_pool.push(s.state);
                }
            }
        }
        sibs.clear();
    }

    fn recycle_all_active(&mut self) {
        recycle_states_into(&mut self.state_pool, &mut self.layer_states);
        recycle_nodes_into(&mut self.state_pool, &mut self.beam);
        recycle_nodes_into(&mut self.state_pool, &mut self.candidates);
        for &slot_idx in &self.touched_slots {
            self.dedup_table[slot_idx as usize].winner = DEDUP_EMPTY;
        }
        self.touched_slots.clear();
        self.cand_meta.clear();
    }
}

#[inline]
fn recycle_states_into<E>(pool: &mut Vec<E>, src: &mut Vec<E>) {
    if core::mem::needs_drop::<E>() {
        let rem = MAX_POOLED_STATES.saturating_sub(pool.len());
        if rem > 0 {
            let take = rem.min(src.len());
            let split = src.len() - take;
            pool.extend(src.drain(split..));
        }
    }
    src.clear();
}

#[inline]
fn recycle_nodes_into<E>(pool: &mut Vec<E>, src: &mut Vec<BeamNode<E>>) {
    if core::mem::needs_drop::<E>() {
        let rem = MAX_POOLED_STATES.saturating_sub(pool.len());
        if rem > 0 {
            let take = rem.min(src.len());
            let split = src.len() - take;
            for n in src.drain(split..) {
                pool.push(n.state);
            }
        }
    }
    src.clear();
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
    if depth <= 1 {
        for (i, (next, (action, _))) in sc
            .layer_states
            .drain(..)
            .zip(sc.root_meta.drain(..))
            .enumerate()
        {
            let ev = sc.layer_evals[i];
            root_stats.push(RootActionStat {
                action,
                visits: 1,
                immediate_eval: ev,
                eval: ev,
                prob: 0.0,
            });
            siblings.push(SiblingSample {
                state: next,
                eval: ev,
            });
        }
        debug_assert_eq!(n_layer, root_stats.len());
        return nodes_expanded;
    }

    sc.cand_meta.clear();
    for (i, (action, is_safety)) in sc.root_meta.drain(..).enumerate() {
        let ev = sc.layer_evals[i];
        let ridx = root_stats.len();
        root_stats.push(RootActionStat {
            action,
            visits: 1,
            immediate_eval: ev,
            eval: ev,
            prob: 0.0,
        });
        let sib_state = if core::mem::needs_drop::<E>()
            && let Some(mut dst) = sc.state_pool.pop()
        {
            dst.clone_from(&sc.layer_states[i]);
            dst
        } else {
            sc.layer_states[i].clone()
        };
        siblings.push(SiblingSample {
            state: sib_state,
            eval: ev,
        });
        sc.cand_meta.push(CandMeta {
            eval: ev,
            hash: sc.layer_states[i].state_hash(),
            root_idx: ridx as u32,
            is_safety,
        });
    }
    debug_assert_eq!(n_layer, root_stats.len());

    if root_stats.is_empty() {
        recycle_states_into(&mut sc.state_pool, &mut sc.layer_states);
        sc.cand_meta.clear();
        return nodes_expanded;
    }

    select_beam_from_cand_meta(sc, width, cfg.safety_slots);

    for d in 1..depth {
        let is_final_depth = d + 1 == depth;
        sc.candidates.clear();
        sc.cand_meta.clear();
        sc.layer_states.clear();
        sc.child_meta.clear();

        let beam_len = sc.beam.len();
        for bi in 0..beam_len {
            if sc.beam[bi].state.is_terminal() {
                if !is_final_depth {
                    let cloned_state = if core::mem::needs_drop::<E>()
                        && let Some(mut dst) = sc.state_pool.pop()
                    {
                        dst.clone_from(&sc.beam[bi].state);
                        dst
                    } else {
                        sc.beam[bi].state.clone()
                    };
                    let n = &sc.beam[bi];
                    sc.cand_meta.push(CandMeta {
                        eval: n.eval,
                        hash: n.hash,
                        root_idx: n.root_idx as u32,
                        is_safety: n.is_safety,
                    });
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
                    let cloned_state = if core::mem::needs_drop::<E>()
                        && let Some(mut dst) = sc.state_pool.pop()
                    {
                        dst.clone_from(&sc.beam[bi].state);
                        dst
                    } else {
                        sc.beam[bi].state.clone()
                    };
                    let n = &sc.beam[bi];
                    sc.cand_meta.push(CandMeta {
                        eval: n.eval,
                        hash: n.hash,
                        root_idx: n.root_idx as u32,
                        is_safety: n.is_safety,
                    });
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
                let mut next = if core::mem::needs_drop::<E>()
                    && let Some(mut dst) = sc.state_pool.pop()
                {
                    dst.clone_from(&sc.beam[bi].state);
                    dst
                } else {
                    sc.beam[bi].state.clone()
                };
                if next.apply(&sc.child_chosen[ci].0).is_err() {
                    if core::mem::needs_drop::<E>() && sc.state_pool.len() < MAX_POOLED_STATES {
                        sc.state_pool.push(next);
                    }
                    continue;
                }
                nodes_expanded += 1;
                sc.layer_states.push(next);
                sc.child_meta.push((node_ridx, node_safety || sc.child_chosen[ci].1));
            }
        }

        recycle_nodes_into(&mut sc.state_pool, &mut sc.beam);

        if !sc.layer_states.is_empty() {
            evaluator.eval_states_shared_goal(&sc.layer_states, goal, &mut sc.layer_evals);
            if is_final_depth {
                // Final depth only updates root stats; skip hashing, candidates, and beam selection.
                for ((ridx, _), ev) in sc
                    .child_meta
                    .drain(..)
                    .zip(sc.layer_evals.iter().copied())
                {
                    root_stats[ridx].visits += 1;
                    if ev.cmp_priority(&root_stats[ridx].eval) == Ordering::Greater {
                        root_stats[ridx].eval = ev;
                    }
                }
                recycle_states_into(&mut sc.state_pool, &mut sc.layer_states);
            } else {
                for ((state, (ridx, is_safety)), ev) in sc
                    .layer_states
                    .iter()
                    .zip(sc.child_meta.drain(..))
                    .zip(sc.layer_evals.iter().copied())
                {
                    root_stats[ridx].visits += 1;
                    if ev.cmp_priority(&root_stats[ridx].eval) == Ordering::Greater {
                        root_stats[ridx].eval = ev;
                    }
                    sc.cand_meta.push(CandMeta {
                        eval: ev,
                        hash: state.state_hash(),
                        root_idx: ridx as u32,
                        is_safety,
                    });
                }
            }
        }

        if !is_final_depth {
            if sc.cand_meta.is_empty() {
                break;
            }
            select_beam_from_cand_meta(sc, width, cfg.safety_slots);
        }
    }

    recycle_nodes_into(&mut sc.state_pool, &mut sc.beam);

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

#[inline]
fn cmp_unique_order(a: &UniqueOrderEntry, b: &UniqueOrderEntry) -> Ordering {
    b.priority
        .total_cmp(&a.priority)
        .then_with(|| b.value.total_cmp(&a.value))
        .then_with(|| a.hash.cmp(&b.hash))
}

/// Deduplicates `sc.cand_meta` (referencing `sc.candidates` + `sc.layer_states`) via a compact
/// 16B open-addressed winner-index table with O(touched) clearing, ranks deterministically by
/// `(priority desc, value desc, state_hash asc)` with `select_nth_unstable_by` partial top-K
/// pruning, moves only winning `<= width` states into `sc.beam`, and recycles evicted states.
fn select_beam_from_cand_meta<E: Env>(
    sc: &mut BeamScratch<E>,
    width: usize,
    safety_slots: usize,
) {
    recycle_nodes_into(&mut sc.state_pool, &mut sc.beam);
    let n_cand = sc.cand_meta.len();
    let n_carried = sc.candidates.len();
    debug_assert_eq!(n_cand, n_carried + sc.layer_states.len());
    debug_assert!(n_cand < DEDUP_EMPTY as usize);
    if n_cand == 0 {
        return;
    }

    let table_cap = (n_cand * 2).max(16).next_power_of_two();
    if sc.dedup_table.len() < table_cap {
        sc.dedup_table.resize(
            table_cap,
            DedupSlot {
                hash: 0,
                winner: DEDUP_EMPTY,
                priority: 0.0,
            },
        );
    }
    let mask = table_cap - 1;
    let table = &mut sc.dedup_table[..table_cap];
    let cand_meta = sc.cand_meta.as_slice();

    sc.touched_slots.clear();
    for (i, meta) in cand_meta.iter().enumerate() {
        let h = meta.hash;
        let pri = meta.eval.priority;
        let mut idx = ((h ^ (h >> 32)) as usize) & mask;
        loop {
            let slot = &mut table[idx];
            if slot.winner == DEDUP_EMPTY {
                slot.hash = h;
                slot.winner = i as u32;
                slot.priority = pri;
                sc.touched_slots.push(idx as u32);
                break;
            }
            if slot.hash == h {
                let better = match pri.total_cmp(&slot.priority) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => {
                        meta.eval
                            .value
                            .total_cmp(&cand_meta[slot.winner as usize].eval.value)
                            == Ordering::Greater
                    }
                };
                if better {
                    slot.winner = i as u32;
                    slot.priority = pri;
                }
                break;
            }
            idx = (idx + 1) & mask;
        }
    }

    // Extract compact ranking entries and reset only touched slots in one pass.
    sc.unique_order.clear();
    for &slot_idx in &sc.touched_slots {
        let slot = &mut table[(slot_idx as usize) & mask];
        let winner = slot.winner;
        slot.winner = DEDUP_EMPTY;
        let meta = &cand_meta[winner as usize];
        sc.unique_order.push(UniqueOrderEntry {
            hash: meta.hash,
            priority: meta.eval.priority,
            value: meta.eval.value,
            cand_idx: winner,
            is_safety: meta.is_safety,
        });
    }
    sc.touched_slots.clear();

    let n = sc.unique_order.len();
    let width = width.max(1);
    let reserved = safety_slots.min(width);
    let total_take = if reserved == 0 {
        let take = width.min(n);
        if n > take {
            sc.unique_order
                .select_nth_unstable_by(take - 1, cmp_unique_order);
        }
        sc.unique_order[..take].sort_unstable_by(cmp_unique_order);
        take
    } else {
        // Partition safety items first, select top R safety, then top (width - R) from suffix.
        let mut safety_count = 0usize;
        for i in 0..n {
            if sc.unique_order[i].is_safety {
                sc.unique_order.swap(safety_count, i);
                safety_count += 1;
            }
        }
        let r = safety_count.min(reserved);
        if r > 0 {
            if safety_count > r {
                sc.unique_order[..safety_count]
                    .select_nth_unstable_by(r - 1, cmp_unique_order);
            }
            sc.unique_order[..r].sort_unstable_by(cmp_unique_order);
        }
        let rem = (width - r).min(n - r);
        if rem > 0 {
            let suffix = &mut sc.unique_order[r..n];
            if suffix.len() > rem {
                suffix.select_nth_unstable_by(rem - 1, cmp_unique_order);
            }
            suffix[..rem].sort_unstable_by(cmp_unique_order);
        }
        r + rem
    };

    // Extract only the `<= width` winning states in descending index order so `swap_remove`
    // never invalidates any remaining winner index, then permute `sc.beam` into rank order.
    sc.winner_extract.clear();
    for (rank, entry) in sc.unique_order[..total_take].iter().enumerate() {
        sc.winner_extract.push((entry.cand_idx, rank as u32));
    }
    sc.winner_extract
        .sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    for &(cand_idx, _) in &sc.winner_extract {
        let ci = cand_idx as usize;
        let meta = sc.cand_meta[ci];
        let state = if ci >= n_carried {
            sc.layer_states.swap_remove(ci - n_carried)
        } else {
            sc.candidates.swap_remove(ci).state
        };
        sc.beam.push(BeamNode {
            state,
            eval: meta.eval,
            root_idx: meta.root_idx as usize,
            is_safety: meta.is_safety,
            hash: meta.hash,
        });
    }
    for i in 0..total_take {
        while sc.winner_extract[i].1 as usize != i {
            let target = sc.winner_extract[i].1 as usize;
            sc.beam.swap(i, target);
            sc.winner_extract.swap(i, target);
        }
    }

    recycle_states_into(&mut sc.state_pool, &mut sc.layer_states);
    recycle_nodes_into(&mut sc.state_pool, &mut sc.candidates);
    sc.cand_meta.clear();
}

/// Test/direct adapter for `select_beam_from_cand_meta` over pre-populated `sc.beam` or `sc.candidates`.
#[cfg(test)]
fn select_beam_with_safety_in_place<E: Env>(
    sc: &mut BeamScratch<E>,
    from_beam: bool,
    width: usize,
    safety_slots: usize,
) {
    recycle_states_into(&mut sc.state_pool, &mut sc.layer_states);
    if from_beam {
        recycle_nodes_into(&mut sc.state_pool, &mut sc.candidates);
        std::mem::swap(&mut sc.beam, &mut sc.candidates);
    }
    sc.cand_meta.clear();
    for n in &sc.candidates {
        sc.cand_meta.push(CandMeta {
            eval: n.eval,
            hash: n.hash,
            root_idx: n.root_idx as u32,
            is_safety: n.is_safety,
        });
    }
    select_beam_from_cand_meta(sc, width, safety_slots);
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

    #[test]
    fn compact_dedup_preserves_first_on_equal_value_tiebreak_collisions_and_eval_batching() {
        // 1. Verify first-on-equal winner (`root_idx` & `is_safety`), strict value tie-break on
        //    equal priority, linear-probing hash collisions, and O(touched) table cleanliness.
        let mut sc = BeamScratch::<ParityEnv>::new();
        let make_node = |x: i32, pri: f32, val: f32, root_idx: usize, is_safety: bool, hash: u64| {
            BeamNode {
                state: ParityEnv {
                    x,
                    step: 1,
                    max_steps: 4,
                },
                eval: EvalScore {
                    value: val,
                    priority: pri,
                    ..EvalScore::default()
                },
                root_idx,
                is_safety,
                hash,
            }
        };

        // Construct hashes that all map to bucket 0 (mask = 15 for table_cap = 16):
        // h ^ (h >> 32) == 0 mod 16 when low 4 bits match bits 32..36.
        let h_a = 0x0000_0000_0000_0010u64;
        let h_b = 0x0000_0000_0000_0020u64;
        let h_c = 0x0000_0000_0000_0030u64;
        sc.beam = vec![
            // First candidate for h_a: pri=5.0, val=1.0, root_idx=10
            make_node(1, 5.0, 1.0, 10, false, h_a),
            // Exact equal duplicate for h_a: MUST keep first (root_idx=10, is_safety=false)
            make_node(2, 5.0, 1.0, 11, true, h_a),
            // Same priority, higher value for h_a: MUST replace (root_idx=12, val=2.0)
            make_node(3, 5.0, 2.0, 12, false, h_a),
            // Same priority, equal higher value for h_a: MUST keep root_idx=12
            make_node(4, 5.0, 2.0, 13, true, h_a),
            // Colliding hash h_b with higher priority
            make_node(5, 8.0, 0.0, 20, false, h_b),
            // Colliding hash h_c with safety flag
            make_node(6, 1.0, 0.0, 30, true, h_c),
        ];
        select_beam_with_safety_in_place(&mut sc, true, 3, 1);

        // Table must be completely cleared via touched_slots after selection.
        assert!(sc.touched_slots.is_empty());
        assert!(sc.dedup_table.iter().all(|s| s.winner == DEDUP_EMPTY));

        assert_eq!(sc.beam.len(), 3);
        // Reserved safety slot first (h_c), then remaining sorted by (priority, value, hash): h_b, h_a.
        assert_eq!(sc.beam[0].hash, h_c);
        assert_eq!(sc.beam[0].root_idx, 30);
        assert_eq!(sc.beam[1].hash, h_b);
        assert_eq!(sc.beam[1].root_idx, 20);
        assert_eq!(sc.beam[2].hash, h_a);
        assert_eq!(sc.beam[2].root_idx, 12);
        assert_eq!(sc.beam[2].eval.value, 2.0);
        assert!(!sc.beam[2].is_safety);

        // 2. Verify duplicate-heavy + unique-heavy multi-layer parity on both large POD and large
        //    heap-backed envs, AND prove evaluator batching sees every expanded child BEFORE dedup.
        struct CountingBatchEval {
            batch_sizes: std::sync::Mutex<Vec<usize>>,
        }
        impl Evaluator<BenchLargePodEnv> for CountingBatchEval {
            fn eval_state(&self, s: &BenchLargePodEnv, _g: &()) -> EvalScore {
                BenchEval.eval_state(s, &())
            }
            fn eval_states_shared_goal(
                &self,
                states: &[BenchLargePodEnv],
                goal: &(),
                out: &mut Vec<EvalScore>,
            ) {
                self.batch_sizes.lock().unwrap().push(states.len());
                out.clear();
                out.reserve(states.len());
                for s in states {
                    out.push(self.eval_state(s, goal));
                }
            }
            fn prior_actions(
                &self,
                s: &BenchLargePodEnv,
                actions: &[i32],
                g: &(),
                out: &mut Vec<f32>,
            ) {
                BenchEval.prior_actions(s, actions, g, out);
            }
        }

        let cfg = BeamConfig {
            width: 8,
            depth: 3,
            safety_slots: 2,
            max_root_expand: 12,
            child_branch: 10,
            dirichlet_alpha: 0.3,
            dirichlet_eps: 0.25,
            sample_temp: 0.4,
            rng_seed: 0x39C0_BEEF,
            ..BeamConfig::default()
        };

        // Dup-heavy (dup_mod = 8 -> massive hash collisions per layer): evaluator must still
        // receive the FULL un-deduped expanded batch at every depth.
        let dup_eval = CountingBatchEval {
            batch_sizes: std::sync::Mutex::new(Vec::new()),
        };
        let dup_root = BenchLargePodEnv::new(8, 6);
        let mut sc_dup = BeamScratch::<BenchLargePodEnv>::new();
        let mut res_dup = SearchResult::<BenchLargePodEnv>::default();
        BeamSearch::search_into(&dup_root, &(), &dup_eval, &cfg, &mut sc_dup, &mut res_dup);
        let batches = dup_eval.batch_sizes.lock().unwrap().clone();
        assert_eq!(batches.len(), 3, "depth=3 must issue 3 batched eval calls");
        assert_eq!(batches[0], 12, "depth-0 batch must contain all 12 root children");
        assert_eq!(
            batches.iter().sum::<usize>() as u32,
            res_dup.nodes_expanded,
            "dedup must NEVER occur before evaluator batching"
        );
        // Repeated call reusing scratch must produce bit-exact identical result.
        let first_action = res_dup.best_action;
        let first_eval = res_dup.best_eval;
        let first_nodes = res_dup.nodes_expanded;
        let first_probs: Vec<u32> = res_dup.root_policy.iter().map(|r| r.prob.to_bits()).collect();
        BeamSearch::search_into(&dup_root, &(), &dup_eval, &cfg, &mut sc_dup, &mut res_dup);
        assert_eq!(res_dup.best_action, first_action);
        assert_eq!(res_dup.best_eval, first_eval);
        assert_eq!(res_dup.nodes_expanded, first_nodes);
        assert_eq!(
            res_dup.root_policy.iter().map(|r| r.prob.to_bits()).collect::<Vec<_>>(),
            first_probs
        );

        // Large heap-backed env parity across fresh vs reused scratch.
        let heap_root = BenchLargeHeapEnv::new(16, 6);
        let r_fresh = BeamSearch::search(&heap_root, &(), &BenchEval, &cfg);
        let mut sc_heap = BeamScratch::<BenchLargeHeapEnv>::new();
        let mut r_reused = SearchResult::<BenchLargeHeapEnv>::default();
        for _ in 0..3 {
            BeamSearch::search_into(&heap_root, &(), &BenchEval, &cfg, &mut sc_heap, &mut r_reused);
        }
        assert_eq!(r_reused.best_action, r_fresh.best_action);
        assert_eq!(r_reused.best_eval, r_fresh.best_eval);
        assert_eq!(r_reused.nodes_expanded, r_fresh.nodes_expanded);
        assert_eq!(r_reused.siblings.len(), r_fresh.siblings.len());
    }

    #[derive(Clone)]
    struct BenchLargePodEnv {
        board: [u64; 256],
        x: i32,
        step: u8,
        max_steps: u8,
        dup_mod: i32,
    }

    impl BenchLargePodEnv {
        fn new(dup_mod: i32, max_steps: u8) -> Self {
            let mut board = [0u64; 256];
            for (i, slot) in board.iter_mut().enumerate() {
                *slot = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            Self {
                board,
                x: 0,
                step: 0,
                max_steps,
                dup_mod,
            }
        }
    }

    impl Env for BenchLargePodEnv {
        type Action = i32;
        type Goal = ();

        fn legal_actions_into(&self, out: &mut Vec<i32>) {
            out.clear();
            if self.is_terminal() {
                return;
            }
            for a in -7..=8 {
                out.push(a);
            }
        }

        fn apply(&mut self, action: &i32) -> Result<(), &'static str> {
            self.step += 1;
            let raw = self.x.wrapping_mul(3).wrapping_add(*action);
            self.x = if self.dup_mod > 0 {
                raw.rem_euclid(self.dup_mod)
            } else {
                raw
            };
            let idx = (self.x.unsigned_abs() as usize) & 255;
            self.board[idx] = (self.x as i64 as u64) ^ ((self.step as u64) << 32);
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.step >= self.max_steps
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics {
                value: (self.x as f32) * 0.01,
                ..Default::default()
            }
        }

        fn state_hash(&self) -> u64 {
            let mut z = ((self.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((self.step as u64) << 48);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^ (z >> 27)
        }

        fn default_goal(&self) {}

        fn is_safety_action(&self, action: &i32) -> bool {
            *action == -7 || *action == 0
        }
    }

    struct BenchLargeHeapEnv {
        board: [u64; 128],
        history: Vec<u8>,
        x: i32,
        step: u8,
        max_steps: u8,
        dup_mod: i32,
    }

    impl Clone for BenchLargeHeapEnv {
        fn clone(&self) -> Self {
            let mut history = Vec::with_capacity(self.history.capacity());
            history.extend_from_slice(&self.history);
            Self {
                board: self.board,
                history,
                x: self.x,
                step: self.step,
                max_steps: self.max_steps,
                dup_mod: self.dup_mod,
            }
        }

        fn clone_from(&mut self, source: &Self) {
            self.board = source.board;
            self.history.clone_from(&source.history);
            self.x = source.x;
            self.step = source.step;
            self.max_steps = source.max_steps;
            self.dup_mod = source.dup_mod;
        }
    }

    impl BenchLargeHeapEnv {
        fn new(dup_mod: i32, max_steps: u8) -> Self {
            let mut history = Vec::with_capacity(16);
            history.push(0);
            Self {
                board: [0x5555_AAAA_1234_5678; 128],
                history,
                x: 0,
                step: 0,
                max_steps,
                dup_mod,
            }
        }
    }

    impl Env for BenchLargeHeapEnv {
        type Action = i32;
        type Goal = ();

        fn legal_actions_into(&self, out: &mut Vec<i32>) {
            out.clear();
            if self.is_terminal() {
                return;
            }
            for a in -7..=8 {
                out.push(a);
            }
        }

        fn apply(&mut self, action: &i32) -> Result<(), &'static str> {
            self.step += 1;
            let raw = self.x.wrapping_mul(3).wrapping_add(*action);
            self.x = if self.dup_mod > 0 {
                raw.rem_euclid(self.dup_mod)
            } else {
                raw
            };
            let idx = (self.x.unsigned_abs() as usize) & 127;
            self.board[idx] = self.x as i64 as u64;
            if self.history.len() < self.history.capacity() {
                self.history.push((*action + 8) as u8);
            }
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.step >= self.max_steps
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics::default()
        }

        fn state_hash(&self) -> u64 {
            let mut z = ((self.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((self.step as u64) << 48);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^ (z >> 27)
        }

        fn default_goal(&self) {}

        fn is_safety_action(&self, action: &i32) -> bool {
            *action == -7 || *action == 0
        }
    }

    #[derive(Clone, Copy)]
    struct BenchSmallEnv {
        x: i32,
        step: u8,
        max_steps: u8,
        dup_mod: i32,
    }

    impl Env for BenchSmallEnv {
        type Action = i32;
        type Goal = ();

        fn legal_actions_into(&self, out: &mut Vec<i32>) {
            out.clear();
            if self.is_terminal() {
                return;
            }
            for a in -7..=8 {
                out.push(a);
            }
        }

        fn apply(&mut self, action: &i32) -> Result<(), &'static str> {
            self.step += 1;
            let raw = self.x.wrapping_mul(5).wrapping_add(*action);
            self.x = if self.dup_mod > 0 {
                raw.rem_euclid(self.dup_mod)
            } else {
                raw
            };
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.step >= self.max_steps
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics::default()
        }

        fn state_hash(&self) -> u64 {
            let mut z = ((self.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((self.step as u64) << 48);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^ (z >> 27)
        }

        fn default_goal(&self) {}

        fn is_safety_action(&self, action: &i32) -> bool {
            *action == -7 || *action == 0
        }
    }

    struct BenchEval;

    impl Evaluator<BenchLargePodEnv> for BenchEval {
        fn eval_state(&self, s: &BenchLargePodEnv, _g: &()) -> EvalScore {
            let v = ((s.x.wrapping_mul(17) ^ 0x5A) & 1023) as f32 * 0.1 - s.step as f32;
            EvalScore::scalar(v)
        }
        fn prior_actions(&self, _s: &BenchLargePodEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            for &a in actions {
                out.push(a as f32 * 0.5);
            }
        }
    }

    impl Evaluator<BenchLargeHeapEnv> for BenchEval {
        fn eval_state(&self, s: &BenchLargeHeapEnv, _g: &()) -> EvalScore {
            let v = ((s.x.wrapping_mul(17) ^ 0x5A) & 1023) as f32 * 0.1 - s.step as f32;
            EvalScore::scalar(v)
        }
        fn prior_actions(&self, _s: &BenchLargeHeapEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            for &a in actions {
                out.push(a as f32 * 0.5);
            }
        }
    }

    impl Evaluator<BenchSmallEnv> for BenchEval {
        fn eval_state(&self, s: &BenchSmallEnv, _g: &()) -> EvalScore {
            let v = ((s.x.wrapping_mul(17) ^ 0x5A) & 1023) as f32 * 0.1 - s.step as f32;
            EvalScore::scalar(v)
        }
        fn prior_actions(&self, _s: &BenchSmallEnv, actions: &[i32], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            for &a in actions {
                out.push(a as f32 * 0.5);
            }
        }
    }

    fn run_beam_bench<E: Env<Goal = ()> + Sync + Send + Clone>(
        name: &str,
        root: &E,
        eval: &impl Evaluator<E>,
        cfg: &BeamConfig,
        iters_1t: usize,
        iters_16t_per_thread: usize,
    ) where
        E::Action: Into<i32> + Copy,
    {
        use std::hint::black_box;
        use std::time::Instant;

        // 1T
        let mut sc = BeamScratch::<E>::new();
        let mut out = SearchResult::<E>::default();
        for _ in 0..8 {
            BeamSearch::search_into(root, &(), eval, cfg, &mut sc, &mut out);
        }
        let mut checksum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters_1t {
            BeamSearch::search_into(black_box(root), &(), eval, cfg, &mut sc, &mut out);
            checksum = checksum.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (out.best_action.unwrap().into() as u64)
                    .wrapping_add((out.best_eval.priority.to_bits() as u64) << 8)
                    .wrapping_add((out.nodes_expanded as u64) << 40);
        }
        let us_1t = t0.elapsed().as_secs_f64() * 1e6 / iters_1t as f64;

        // 16T
        let n_threads = 16usize;
        let t1 = Instant::now();
        let chk_16t: u64 = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                hs.push(s.spawn(|| {
                    let mut sc_t = BeamScratch::<E>::new();
                    let mut out_t = SearchResult::<E>::default();
                    for _ in 0..4 {
                        BeamSearch::search_into(root, &(), eval, cfg, &mut sc_t, &mut out_t);
                    }
                    let mut c = 0u64;
                    for _ in 0..iters_16t_per_thread {
                        BeamSearch::search_into(
                            black_box(root),
                            &(),
                            eval,
                            cfg,
                            &mut sc_t,
                            &mut out_t,
                        );
                        c ^= (out_t.best_action.unwrap().into() as u64)
                            .wrapping_add((out_t.best_eval.priority.to_bits() as u64) << 8)
                            .wrapping_add((out_t.nodes_expanded as u64) << 40);
                    }
                    c
                }));
            }
            hs.into_iter().fold(0u64, |acc, h| acc ^ h.join().unwrap())
        });
        let total_16t = n_threads * iters_16t_per_thread;
        let sps_16t = total_16t as f64 / t1.elapsed().as_secs_f64();
        let _ = black_box(chk_16t);
        eprintln!(
            "[beam_bench {name:20}] 1T={us_1t:8.2} us/search ({:7.1} k/s) | 16T={:8.1} k/s | chk={checksum:#018x}",
            1e3 / us_1t,
            sps_16t * 1e-3,
        );
    }

    #[test]
    #[ignore]
    fn bench_wave39c_beam_dedup_ab() {
        let cfg_large = BeamConfig {
            width: 16,
            depth: 4,
            safety_slots: 2,
            max_root_expand: 16,
            child_branch: 16,
            ..BeamConfig::default()
        };
        let cfg_small = BeamConfig {
            width: 32,
            depth: 4,
            safety_slots: 4,
            max_root_expand: 32,
            child_branch: 16,
            ..BeamConfig::default()
        };

        run_beam_bench(
            "large_pod_dup",
            &BenchLargePodEnv::new(48, 6),
            &BenchEval,
            &cfg_large,
            800,
            400,
        );
        run_beam_bench(
            "large_pod_uniq",
            &BenchLargePodEnv::new(0, 6),
            &BenchEval,
            &cfg_large,
            800,
            400,
        );
        run_beam_bench(
            "large_heap_dup",
            &BenchLargeHeapEnv::new(48, 6),
            &BenchEval,
            &cfg_large,
            800,
            400,
        );
        run_beam_bench(
            "small_high_fanout",
            &BenchSmallEnv {
                x: 0,
                step: 0,
                max_steps: 6,
                dup_mod: 128,
            },
            &BenchEval,
            &cfg_small,
            1200,
            600,
        );
    }
}
