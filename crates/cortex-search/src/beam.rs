//! Deterministic generic `BeamSearch<E>` with KataGo Playout Cap Randomization,
//! Dirichlet root noise, per-actor diversity, safety slots, and Depth-0 sibling extraction.

use std::cmp::Ordering;
use std::collections::HashMap;

use cortex_env::{Env, EvalScore, Evaluator, SplitMix64};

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

#[derive(Clone)]
struct BeamNode<E> {
    state: E,
    eval: EvalScore,
    root_idx: usize,
    is_safety: bool,
    hash: u64,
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
        if state.is_terminal() {
            return SearchResult {
                best_action: None,
                best_eval: evaluator.eval_state(state, goal),
                root_policy: Vec::new(),
                siblings: Vec::new(),
                nodes_expanded: 0,
                deepened: false,
                used_full_beam: true,
            };
        }

        let legal = state.legal_actions();
        if legal.is_empty() {
            return SearchResult {
                best_action: None,
                best_eval: evaluator.eval_state(state, goal),
                root_policy: Vec::new(),
                siblings: Vec::new(),
                nodes_expanded: 0,
                deepened: false,
                used_full_beam: true,
            };
        }

        let mut rng = SplitMix64::new(cfg.rng_seed ^ state.state_hash());
        let root_chosen = prefilter_root_actions(
            state,
            legal,
            evaluator,
            goal,
            cfg.max_root_expand.max(1),
            cfg.safety_slots,
            cfg.dirichlet_alpha,
            cfg.dirichlet_eps,
            &mut rng,
        );

        let (mut root_stats, mut siblings, mut nodes_expanded) =
            run_beam_pass(state, &root_chosen, evaluator, goal, cfg.width, cfg.depth, cfg);

        if root_stats.is_empty() {
            return SearchResult {
                best_action: None,
                best_eval: evaluator.eval_state(state, goal),
                root_policy: Vec::new(),
                siblings: Vec::new(),
                nodes_expanded,
                deepened: false,
                used_full_beam: true,
            };
        }

        let mut deepened = false;
        if cfg.adaptive_deepen && (cfg.deep_width > cfg.width || cfg.deep_depth > cfg.depth) {
            let (top1, top2) = top_two_indices(&root_stats);
            let gap = top2.map_or(f32::INFINITY, |i2| {
                (root_stats[top1].eval.priority - root_stats[i2].eval.priority).abs()
            });
            if gap < cfg.deepen_gap {
                let (deep_stats, deep_sibs, deep_nodes) = run_beam_pass(
                    state,
                    &root_chosen,
                    evaluator,
                    goal,
                    cfg.deep_width.max(cfg.width),
                    cfg.deep_depth.max(cfg.depth),
                    cfg,
                );
                nodes_expanded = nodes_expanded.saturating_add(deep_nodes);
                if !deep_stats.is_empty() {
                    root_stats = deep_stats;
                    siblings = deep_sibs;
                    deepened = true;
                }
            }
        }

        // Clean softmax policy target over backed-up priority (no visit-count bias).
        let tau = cfg.policy_temp.max(1e-4);
        let max_p = root_stats
            .iter()
            .map(|r| r.eval.priority)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for r in &mut root_stats {
            let w = ((r.eval.priority - max_p) / tau).exp();
            r.prob = w;
            sum_exp += w;
        }
        if sum_exp > 0.0 {
            let inv = 1.0 / sum_exp;
            for r in &mut root_stats {
                r.prob *= inv;
            }
        }

        let best_idx = if cfg.sample_temp > 0.0 && root_stats.len() > 1 {
            sample_top_k(&root_stats, tau * cfg.sample_temp, &mut rng)
        } else {
            (0..root_stats.len())
                .max_by(|&a, &b| cmp_root_stat(&root_stats[a], &root_stats[b]))
                .unwrap()
        };

        let best_action = Some(root_stats[best_idx].action.clone());
        let best_eval = root_stats[best_idx].eval;

        SearchResult {
            best_action,
            best_eval,
            root_policy: root_stats,
            siblings,
            nodes_expanded,
            deepened,
            used_full_beam: true,
        }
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
        let do_full = force_full_beam
            || cfg.playout_beam_prob >= 1.0
            || rng.next_f32() < cfg.playout_beam_prob.clamp(0.0, 1.0);
        if do_full {
            let mut step_cfg = *cfg;
            step_cfg.rng_seed = rng.next_u64();
            return Self::search(state, goal, evaluator, &step_cfg);
        }

        let state_eval = evaluator.eval_state(state, goal);
        let legal = state.legal_actions();
        if legal.is_empty() || state.is_terminal() {
            return SearchResult {
                best_action: None,
                best_eval: state_eval,
                root_policy: Vec::new(),
                siblings: Vec::new(),
                nodes_expanded: 0,
                deepened: false,
                used_full_beam: false,
            };
        }

        let mut priors = Vec::with_capacity(legal.len());
        evaluator.prior_actions(state, &legal, goal, &mut priors);

        let max_p = priors.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let temp = cfg.sample_temp.max(0.25);
        let mut probs: Vec<f32> = priors.iter().map(|&p| ((p - max_p) / temp).exp()).collect();
        let sum_p: f32 = probs.iter().sum::<f32>().max(1e-8);
        for p in &mut probs {
            *p /= sum_p;
        }
        if cfg.dirichlet_eps > 0.0 && cfg.dirichlet_alpha > 0.0 {
            let eps = cfg.dirichlet_eps.clamp(0.0, 1.0);
            let dir = rng.sample_dirichlet(probs.len(), cfg.dirichlet_alpha);
            for i in 0..probs.len() {
                probs[i] = (1.0 - eps) * probs[i] + eps * dir[i];
            }
        }

        let chosen_idx = if cfg.sample_temp > 0.0 {
            let mut draw = rng.next_f32();
            let mut picked = probs.len() - 1;
            for (i, &p) in probs.iter().enumerate() {
                draw -= p;
                if draw <= 0.0 {
                    picked = i;
                    break;
                }
            }
            picked
        } else {
            (0..probs.len())
                .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))
                .unwrap()
        };

        SearchResult {
            best_action: Some(legal[chosen_idx].clone()),
            best_eval: state_eval,
            root_policy: Vec::new(),
            siblings: Vec::new(),
            nodes_expanded: 1,
            deepened: false,
            used_full_beam: false,
        }
    }
}

fn run_beam_pass<E: Env, V: Evaluator<E>>(
    root: &E,
    root_chosen: &[(E::Action, bool)],
    evaluator: &V,
    goal: &E::Goal,
    width: usize,
    depth: usize,
    cfg: &BeamConfig,
) -> (Vec<RootActionStat<E::Action>>, Vec<SiblingSample<E>>, u32) {
    let mut root_stats = Vec::with_capacity(root_chosen.len());
    let mut siblings = Vec::with_capacity(root_chosen.len());
    let mut beam: Vec<BeamNode<E>> = Vec::with_capacity(root_chosen.len());
    let mut nodes_expanded = 0u32;

    let child_limit = cfg.child_branch.max(1);
    let layer_cap = root_chosen.len().max(width * child_limit);
    let mut layer_states: Vec<E> = Vec::with_capacity(layer_cap);
    let mut layer_goals: Vec<E::Goal> = Vec::with_capacity(layer_cap);
    let mut layer_evals: Vec<EvalScore> = Vec::with_capacity(layer_cap);
    let mut root_meta: Vec<(E::Action, bool)> = Vec::with_capacity(root_chosen.len());

    // Depth 0: expand root actions and evaluate in a single batch.
    for (action, is_safety) in root_chosen {
        let mut next = root.clone();
        if next.apply(action).is_err() {
            continue;
        }
        nodes_expanded += 1;
        layer_states.push(next);
        layer_goals.push(goal.clone());
        root_meta.push((action.clone(), *is_safety));
    }

    if layer_states.is_empty() {
        return (root_stats, siblings, nodes_expanded);
    }

    evaluator.eval_states_batch(&layer_states, &layer_goals, &mut layer_evals);
    debug_assert_eq!(layer_evals.len(), layer_states.len());

    for ((next, (action, is_safety)), ev) in layer_states
        .drain(..)
        .zip(root_meta.drain(..))
        .zip(layer_evals.iter().copied())
    {
        let ridx = root_stats.len();
        root_stats.push(RootActionStat {
            action,
            visits: 1,
            immediate_eval: ev,
            eval: ev,
            prob: 0.0,
        });
        siblings.push(SiblingSample {
            state: next.clone(),
            eval: ev,
        });
        if depth > 1 {
            beam.push(BeamNode {
                hash: next.state_hash(),
                state: next,
                eval: ev,
                root_idx: ridx,
                is_safety,
            });
        }
    }

    if root_stats.is_empty() || depth <= 1 {
        return (root_stats, siblings, nodes_expanded);
    }

    beam = select_beam_with_safety(beam, width, cfg.safety_slots);
    let mut priors_buf = Vec::new();
    let mut child_meta: Vec<(usize, bool)> = Vec::with_capacity(width * child_limit);

    for _d in 1..depth {
        let mut candidates: Vec<BeamNode<E>> = Vec::with_capacity(beam.len() * child_limit);
        layer_states.clear();
        layer_goals.clear();
        child_meta.clear();

        for node in &beam {
            if node.state.is_terminal() {
                candidates.push(node.clone());
                continue;
            }
            let legal = node.state.legal_actions();
            if legal.is_empty() {
                candidates.push(node.clone());
                continue;
            }
            let chosen = prefilter_child_actions(
                &node.state,
                legal,
                evaluator,
                goal,
                child_limit,
                cfg.safety_slots,
                &mut priors_buf,
            );
            for (action, saf) in chosen {
                let mut next = node.state.clone();
                if next.apply(&action).is_err() {
                    continue;
                }
                nodes_expanded += 1;
                layer_states.push(next);
                layer_goals.push(goal.clone());
                child_meta.push((node.root_idx, node.is_safety || saf));
            }
        }

        if !layer_states.is_empty() {
            evaluator.eval_states_batch(&layer_states, &layer_goals, &mut layer_evals);
            for ((next, (ridx, is_safety)), ev) in layer_states
                .drain(..)
                .zip(child_meta.drain(..))
                .zip(layer_evals.iter().copied())
            {
                root_stats[ridx].visits += 1;
                if ev.cmp_priority(&root_stats[ridx].eval) == Ordering::Greater {
                    root_stats[ridx].eval = ev;
                }
                candidates.push(BeamNode {
                    hash: next.state_hash(),
                    state: next,
                    eval: ev,
                    root_idx: ridx,
                    is_safety,
                });
            }
        }

        if candidates.is_empty() {
            break;
        }
        beam = select_beam_with_safety(candidates, width, cfg.safety_slots);
    }

    (root_stats, siblings, nodes_expanded)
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

fn sample_top_k<A>(stats: &[RootActionStat<A>], tau: f32, rng: &mut SplitMix64) -> usize {
    let mut order: Vec<usize> = (0..stats.len()).collect();
    order.sort_by(|&a, &b| cmp_root_stat(&stats[b], &stats[a]));
    let k = order.len().min(6);
    let top = &order[..k];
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
    legal: Vec<E::Action>,
    evaluator: &V,
    goal: &E::Goal,
    limit: usize,
    safety_keep: usize,
    dirichlet_alpha: f32,
    dirichlet_eps: f32,
    rng: &mut SplitMix64,
) -> Vec<(E::Action, bool)> {
    if legal.len() <= limit {
        return legal
            .into_iter()
            .map(|a| {
                let saf = state.is_safety_action(&a);
                (a, saf)
            })
            .collect();
    }

    let mut rank_scores = Vec::with_capacity(legal.len());
    evaluator.prior_actions(state, &legal, goal, &mut rank_scores);

    if dirichlet_eps > 0.0 && dirichlet_alpha > 0.0 {
        let eps = dirichlet_eps.clamp(0.0, 1.0);
        let max_p = rank_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = rank_scores.iter().map(|&p| ((p - max_p) / 4.0).exp()).collect();
        let sum_p: f32 = probs.iter().sum::<f32>().max(1e-8);
        for p in &mut probs {
            *p /= sum_p;
        }
        let dir = rng.sample_dirichlet(probs.len(), dirichlet_alpha);
        for i in 0..probs.len() {
            rank_scores[i] = (1.0 - eps) * probs[i] + eps * dir[i];
        }
    }

    let mut scored: Vec<(usize, f32, bool, Option<u32>)> = legal
        .iter()
        .enumerate()
        .map(|(i, a)| {
            (
                i,
                rank_scores.get(i).copied().unwrap_or(0.0),
                state.is_safety_action(a),
                state.action_group_key(a),
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut picked = vec![false; legal.len()];
    let mut chosen: Vec<(E::Action, bool)> = Vec::with_capacity(limit);

    // 1. Per-group #1 action diversity quota (e.g. one best action per active unit).
    let mut seen_groups: Vec<u32> = Vec::new();
    for &(idx, _, saf, group) in &scored {
        if chosen.len() >= limit {
            break;
        }
        if let Some(g) = group
            && !seen_groups.contains(&g)
        {
            seen_groups.push(g);
            picked[idx] = true;
            chosen.push((legal[idx].clone(), saf));
        }
    }

    // 2. Reserve safety slots.
    let mut safety_taken = chosen.iter().filter(|(_, s)| *s).count();
    let safety_cap = safety_keep.min(limit.saturating_sub(1).max(1));
    for &(idx, _, saf, _) in &scored {
        if chosen.len() >= limit || safety_taken >= safety_cap {
            break;
        }
        if saf && !picked[idx] {
            picked[idx] = true;
            safety_taken += 1;
            chosen.push((legal[idx].clone(), true));
        }
    }

    // 3. Fill remaining slots by highest prior score.
    for &(idx, _, saf, _) in &scored {
        if chosen.len() >= limit {
            break;
        }
        if !picked[idx] {
            picked[idx] = true;
            chosen.push((legal[idx].clone(), saf));
        }
    }

    chosen
}

fn prefilter_child_actions<E: Env, V: Evaluator<E>>(
    state: &E,
    legal: Vec<E::Action>,
    evaluator: &V,
    goal: &E::Goal,
    limit: usize,
    safety_keep: usize,
    priors_buf: &mut Vec<f32>,
) -> Vec<(E::Action, bool)> {
    if legal.len() <= limit {
        return legal
            .into_iter()
            .map(|a| {
                let saf = state.is_safety_action(&a);
                (a, saf)
            })
            .collect();
    }

    evaluator.prior_actions(state, &legal, goal, priors_buf);
    let mut scored: Vec<(usize, f32, bool)> = legal
        .iter()
        .enumerate()
        .map(|(i, a)| {
            (
                i,
                priors_buf.get(i).copied().unwrap_or(0.0),
                state.is_safety_action(a),
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut picked = vec![false; legal.len()];
    let mut chosen: Vec<(E::Action, bool)> = Vec::with_capacity(limit);
    let safety_cap = safety_keep.min(limit.saturating_sub(1).max(1));
    let mut safety_taken = 0usize;

    for &(idx, _, saf) in &scored {
        if safety_taken >= safety_cap || chosen.len() >= limit {
            break;
        }
        if saf {
            picked[idx] = true;
            safety_taken += 1;
            chosen.push((legal[idx].clone(), true));
        }
    }
    for &(idx, _, saf) in &scored {
        if chosen.len() >= limit {
            break;
        }
        if !picked[idx] {
            picked[idx] = true;
            chosen.push((legal[idx].clone(), saf));
        }
    }
    chosen
}

fn select_beam_with_safety<E: Clone>(
    candidates: Vec<BeamNode<E>>,
    width: usize,
    safety_slots: usize,
) -> Vec<BeamNode<E>> {
    let mut best_by_hash: HashMap<u64, BeamNode<E>> = HashMap::with_capacity(candidates.len());
    for node in candidates {
        match best_by_hash.get_mut(&node.hash) {
            Some(existing) => {
                if node.eval.cmp_priority(&existing.eval) == Ordering::Greater {
                    *existing = node;
                }
            }
            None => {
                best_by_hash.insert(node.hash, node);
            }
        }
    }

    let mut unique: Vec<BeamNode<E>> = best_by_hash.into_values().collect();
    // Deterministic tie-break by state hash after priority/value.
    unique.sort_by(|a, b| {
        b.eval
            .cmp_priority(&a.eval)
            .then_with(|| a.hash.cmp(&b.hash))
    });

    let width = width.max(1);
    let reserved = safety_slots.min(width);
    let mut selected: Vec<BeamNode<E>> = Vec::with_capacity(width);
    let mut picked_hashes: Vec<u64> = Vec::with_capacity(width);

    for node in &unique {
        if selected.len() >= reserved {
            break;
        }
        if node.is_safety {
            picked_hashes.push(node.hash);
            selected.push(node.clone());
        }
    }

    for node in unique {
        if selected.len() >= width {
            break;
        }
        if !picked_hashes.contains(&node.hash) {
            picked_hashes.push(node.hash);
            selected.push(node);
        }
    }
    selected
}
