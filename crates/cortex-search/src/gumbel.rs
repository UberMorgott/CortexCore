//! Gumbel Sequential Halving + Mctx Completed-Q root search planner.
//!
//! Operates directly on raw policy logits (no sibling-Q addition, no simultaneous Dirichlet noise):
//! 1. Samples top `min(K, m)` actions without replacement using seeded `Gumbel(0, 1)` perturbations,
//!    preserving up to `max_safety_slots` distinct domain-tagged safety actions.
//! 2. Runs Sequential Halving over the surviving actions with equal simulations per survivor per
//!    round, calling `eval_action(action_idx, sim_index) -> f32`.
//! 3. Computes exact Mctx completed-Q values (`Vmix` for unvisited actions) and monotonic `sigma(Q)`.
//! 4. Returns the winning action and a noise-free improved policy target
//!    `softmax(log_pi + sigma(Q_completed))`.

use cortex_env::{ChanceEnv, Evaluator, SplitMix64};

use crate::mcts::{MctsArena, StochasticMctsConfig};

/// Configuration for Gumbel Sequential Halving root search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GumbelConfig {
    /// Maximum number of root actions considered (`m`, default `16`).
    pub max_considered_actions: usize,
    /// Total simulation budget across all halving rounds (default `48`).
    pub num_simulations: usize,
    /// Maximum distinct safety-tagged actions reserved in the initial top-`m` set (default `3`).
    pub max_safety_slots: usize,
    /// Mctx visit offset `c_visit` in `sigma(Q) = c_scale * (c_visit + max_N) * ...` (default `50.0`).
    pub c_visit: f32,
    /// Mctx scale `c_scale` in `sigma(Q)` (default `0.1`).
    pub c_scale: f32,
    /// Floor on `max_Q - min_Q` to keep `sigma(Q)` well-conditioned (default `0.05`).
    pub min_q_range: f32,
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            max_considered_actions: 16,
            num_simulations: 48,
            max_safety_slots: 3,
            c_visit: 50.0,
            c_scale: 0.1,
            min_q_range: 0.05,
        }
    }
}

/// Output of `GumbelSearch::search`.
#[derive(Debug, Clone, Default)]
pub struct GumbelResult {
    /// Winning action index (`None` only when `raw_logits` is empty).
    pub best_action: Option<usize>,
    /// Noise-free improved policy target `softmax(log_pi + sigma(Q_completed))` (length `K`).
    pub improved_policy: Vec<f32>,
    /// Per-action simulation visit counts (length `K`).
    pub visit_counts: Vec<u32>,
    /// Per-action completed Q values: mean empirical `Q_a` if visited, `v_mix` otherwise (length `K`).
    pub completed_q: Vec<f32>,
    /// Exact Mctx mixed root value `Vmix`.
    pub v_mix: f32,
    /// Total simulations executed across all Sequential Halving rounds.
    pub total_simulations: usize,
}

/// Computes `log_softmax(raw_logits)` stably.
pub fn log_softmax(raw_logits: &[f32]) -> Vec<f32> {
    if raw_logits.is_empty() {
        return Vec::new();
    }
    let max_l = raw_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = raw_logits
        .iter()
        .map(|&x| ((x - max_l) as f64).exp())
        .sum();
    let lse = max_l as f64 + sum_exp.max(1e-30).ln();
    raw_logits.iter().map(|&x| (x as f64 - lse) as f32).collect()
}

/// Computes `softmax(logits)` stably.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let w = ((x - max_l) as f64).exp();
        out.push(w);
        sum += w;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        out.into_iter().map(|w| (w * inv) as f32).collect()
    } else {
        vec![1.0 / logits.len() as f32; logits.len()]
    }
}

/// Exact Mctx `Vmix` and completed-Q vector:
/// `Vmix = (V_root + sum_N * sum_{visited} pi_tilde_a * Q_a) / (1 + sum_N)`,
/// where `pi_tilde` is `softmax(raw_logits)` renormalized over visited actions (`N_a > 0`).
/// Unvisited actions receive `Vmix`.
pub fn mctx_completed_q(
    v_root: f32,
    raw_logits: &[f32],
    visit_counts: &[u32],
    q_means: &[f32],
) -> (f32, Vec<f32>) {
    let k = raw_logits.len();
    debug_assert_eq!(visit_counts.len(), k);
    debug_assert_eq!(q_means.len(), k);

    let sum_n: u64 = visit_counts.iter().map(|&n| n as u64).sum();
    if sum_n == 0 {
        return (v_root, vec![v_root; k]);
    }

    let mut max_vis_logit = f32::NEG_INFINITY;
    for i in 0..k {
        if visit_counts[i] > 0 && raw_logits[i] > max_vis_logit {
            max_vis_logit = raw_logits[i];
        }
    }

    let mut sum_w = 0.0f64;
    let mut weighted_q = 0.0f64;
    for i in 0..k {
        if visit_counts[i] > 0 {
            let w = ((raw_logits[i] - max_vis_logit) as f64).exp();
            sum_w += w;
            weighted_q += w * q_means[i] as f64;
        }
    }
    let avg_vis_q = if sum_w > 0.0 {
        weighted_q / sum_w
    } else {
        v_root as f64
    };

    let sum_nf = sum_n as f64;
    let v_mix = ((v_root as f64 + sum_nf * avg_vis_q) / (1.0 + sum_nf)) as f32;

    let mut completed = Vec::with_capacity(k);
    for i in 0..k {
        completed.push(if visit_counts[i] > 0 {
            q_means[i]
        } else {
            v_mix
        });
    }
    (v_mix, completed)
}

/// Exact Mctx monotonic transformation:
/// `sigma(Q) = c_scale * (c_visit + max_N) * (Q - min_Q) / max(range_Q, min_q_range)`.
pub fn mctx_sigma(
    completed_q: &[f32],
    max_n: u32,
    c_visit: f32,
    c_scale: f32,
    min_q_range: f32,
) -> Vec<f32> {
    if completed_q.is_empty() {
        return Vec::new();
    }
    let mut min_q = f32::INFINITY;
    let mut max_q = f32::NEG_INFINITY;
    for &q in completed_q {
        if q < min_q {
            min_q = q;
        }
        if q > max_q {
            max_q = q;
        }
    }
    let range_q = (max_q - min_q).max(min_q_range.max(1e-6));
    let scale = (c_scale as f64) * (c_visit as f64 + max_n as f64) / (range_q as f64);
    completed_q
        .iter()
        .map(|&q| (scale * (q as f64 - min_q as f64)) as f32)
        .collect()
}

/// Reusable scratch buffers for zero-allocation steady-state `GumbelSearch`.
#[derive(Debug, Clone, Default)]
pub struct GumbelScratch {
    log_pi: Vec<f32>,
    gumbel: Vec<f32>,
    safety_flags: Vec<bool>,
    order: Vec<usize>,
    survivors: Vec<usize>,
    q_sums: Vec<f64>,
    q_means: Vec<f32>,
    sigma: Vec<f32>,
    softmax_weights: Vec<f64>,
    improved_logits: Vec<f32>,
    raw_logits_copy: Vec<f32>,
}

impl GumbelScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

fn log_softmax_into(raw_logits: &[f32], out: &mut Vec<f32>) {
    out.clear();
    if raw_logits.is_empty() {
        return;
    }
    let max_l = raw_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = raw_logits
        .iter()
        .map(|&x| ((x - max_l) as f64).exp())
        .sum();
    let lse = max_l as f64 + sum_exp.max(1e-30).ln();
    out.reserve(raw_logits.len());
    for &x in raw_logits {
        out.push((x as f64 - lse) as f32);
    }
}

fn softmax_into(logits: &[f32], weights_buf: &mut Vec<f64>, out: &mut Vec<f32>) {
    out.clear();
    if logits.is_empty() {
        return;
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    weights_buf.clear();
    weights_buf.reserve(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let w = ((x - max_l) as f64).exp();
        weights_buf.push(w);
        sum += w;
    }
    out.reserve(logits.len());
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for &w in weights_buf.iter() {
            out.push((w * inv) as f32);
        }
    } else {
        out.resize(logits.len(), 1.0 / logits.len() as f32);
    }
}

fn mctx_completed_q_into(
    v_root: f32,
    raw_logits: &[f32],
    visit_counts: &[u32],
    q_means: &[f32],
    completed_out: &mut Vec<f32>,
) -> f32 {
    let k = raw_logits.len();
    debug_assert_eq!(visit_counts.len(), k);
    debug_assert_eq!(q_means.len(), k);
    completed_out.clear();
    completed_out.reserve(k);

    let sum_n: u64 = visit_counts.iter().map(|&n| n as u64).sum();
    if sum_n == 0 {
        completed_out.resize(k, v_root);
        return v_root;
    }

    let mut max_vis_logit = f32::NEG_INFINITY;
    for i in 0..k {
        if visit_counts[i] > 0 && raw_logits[i] > max_vis_logit {
            max_vis_logit = raw_logits[i];
        }
    }

    let mut sum_w = 0.0f64;
    let mut weighted_q = 0.0f64;
    for i in 0..k {
        if visit_counts[i] > 0 {
            let w = ((raw_logits[i] - max_vis_logit) as f64).exp();
            sum_w += w;
            weighted_q += w * q_means[i] as f64;
        }
    }
    let avg_vis_q = if sum_w > 0.0 {
        weighted_q / sum_w
    } else {
        v_root as f64
    };

    let sum_nf = sum_n as f64;
    let v_mix = ((v_root as f64 + sum_nf * avg_vis_q) / (1.0 + sum_nf)) as f32;

    for i in 0..k {
        completed_out.push(if visit_counts[i] > 0 {
            q_means[i]
        } else {
            v_mix
        });
    }
    v_mix
}

fn mctx_sigma_into(
    completed_q: &[f32],
    max_n: u32,
    c_visit: f32,
    c_scale: f32,
    min_q_range: f32,
    sigma_out: &mut Vec<f32>,
) {
    sigma_out.clear();
    if completed_q.is_empty() {
        return;
    }
    let mut min_q = f32::INFINITY;
    let mut max_q = f32::NEG_INFINITY;
    for &q in completed_q {
        if q < min_q {
            min_q = q;
        }
        if q > max_q {
            max_q = q;
        }
    }
    let range_q = (max_q - min_q).max(min_q_range.max(1e-6));
    let scale = (c_scale as f64) * (c_visit as f64 + max_n as f64) / (range_q as f64);
    sigma_out.reserve(completed_q.len());
    for &q in completed_q {
        sigma_out.push((scale * (q as f64 - min_q as f64)) as f32);
    }
}

/// Output of `GumbelSearch::search_chance` over a stochastic `ChanceEnv` root.
#[derive(Debug, Clone)]
pub struct GumbelChanceResult<E: ChanceEnv> {
    pub actions: Vec<E::Action>,
    pub best_action: Option<E::Action>,
    pub best_value: f32,
    pub gumbel: GumbelResult,
    pub tail_hits: u32,
}

impl<E: ChanceEnv> Default for GumbelChanceResult<E> {
    fn default() -> Self {
        Self {
            actions: Vec::new(),
            best_action: None,
            best_value: 0.0,
            gumbel: GumbelResult::default(),
            tail_hits: 0,
        }
    }
}

/// Generic Gumbel Sequential Halving + Mctx Completed-Q root search planner.
pub struct GumbelSearch;

#[allow(clippy::too_many_arguments)]
fn run_gumbel_halving_into<FS, FQ>(
    raw_logits: &[f32],
    v_root: f32,
    seed: u64,
    cfg: &GumbelConfig,
    skip_singleton: bool,
    is_safety: FS,
    mut step_and_q: FQ,
    sc: &mut GumbelScratch,
    out: &mut GumbelResult,
) where
    FS: Fn(usize) -> bool,
    FQ: FnMut(usize, usize) -> f32,
{
    out.best_action = None;
    out.improved_policy.clear();
    out.visit_counts.clear();
    out.completed_q.clear();
    out.v_mix = v_root;
    out.total_simulations = 0;

    let k = raw_logits.len();
    if k == 0 {
        return;
    }

    log_softmax_into(raw_logits, &mut sc.log_pi);

    if k == 1 && skip_singleton {
        out.best_action = Some(0);
        out.improved_policy.push(1.0);
        out.visit_counts.push(0);
        out.completed_q.push(v_root);
        return;
    }

    // Seeded Gumbel(0, 1) noise: g_a = -ln(-ln(u)), u clamped safely inside (0, 1).
    let mut rng = SplitMix64::new(seed);
    sc.gumbel.clear();
    sc.gumbel.reserve(k);
    for _ in 0..k {
        let u = rng.next_f64_open01().clamp(1e-7, 1.0 - 1e-7);
        sc.gumbel.push((-(-u.ln()).ln()) as f32);
    }

    sc.safety_flags.clear();
    sc.safety_flags.reserve(k);
    for i in 0..k {
        sc.safety_flags.push(is_safety(i));
    }

    if cfg.num_simulations == 0 {
        let best = (0..k)
            .max_by(|&a, &b| {
                (sc.gumbel[a] + sc.log_pi[a])
                    .total_cmp(&(sc.gumbel[b] + sc.log_pi[b]))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();
        out.best_action = Some(best);
        softmax_into(&sc.log_pi, &mut sc.softmax_weights, &mut out.improved_policy);
        out.visit_counts.resize(k, 0);
        out.completed_q.resize(k, v_root);
        return;
    }

    let m_eff = k
        .min(cfg.max_considered_actions.max(1))
        .min(cfg.num_simulations);

    sc.order.clear();
    sc.order.extend(0..k);
    {
        let gumbel = &sc.gumbel;
        let log_pi = &sc.log_pi;
        let cmp_order = |&a: &usize, &b: &usize| {
            (gumbel[b] + log_pi[b])
                .total_cmp(&(gumbel[a] + log_pi[a]))
                .then_with(|| a.cmp(&b))
        };
        if m_eff < k {
            sc.order.select_nth_unstable_by(m_eff - 1, cmp_order);
        }
        sc.order[..m_eff].sort_unstable_by(cmp_order);
    }

    sc.survivors.clear();
    sc.survivors.extend_from_slice(&sc.order[..m_eff]);
    let total_safety = sc.safety_flags.iter().filter(|&&f| f).count();
    let target_safety = total_safety.min(cfg.max_safety_slots).min(m_eff);
    let mut cur_safety = sc
        .survivors
        .iter()
        .filter(|&&a| sc.safety_flags[a])
        .count();

    if cur_safety < target_safety {
        let need = target_safety - cur_safety;
        let rest = &mut sc.order[m_eff..];
        let mut n_saf = 0usize;
        for i in 0..rest.len() {
            if sc.safety_flags[rest[i]] {
                rest.swap(i, n_saf);
                n_saf += 1;
            }
        }
        let take = need.min(n_saf);
        if take > 0 {
            let gumbel = &sc.gumbel;
            let log_pi = &sc.log_pi;
            let cmp_order = |&a: &usize, &b: &usize| {
                (gumbel[b] + log_pi[b])
                    .total_cmp(&(gumbel[a] + log_pi[a]))
                    .then_with(|| a.cmp(&b))
            };
            if take < n_saf {
                rest[..n_saf].select_nth_unstable_by(take - 1, cmp_order);
            }
            rest[..take].sort_unstable_by(cmp_order);
            let mut extra_idx = 0usize;
            for slot in sc.survivors.iter_mut().rev() {
                if cur_safety >= target_safety || extra_idx >= take {
                    break;
                }
                if !sc.safety_flags[*slot] {
                    *slot = rest[extra_idx];
                    extra_idx += 1;
                    cur_safety += 1;
                }
            }
        }
    }

    out.visit_counts.resize(k, 0);
    sc.q_means.clear();
    sc.q_means.resize(k, 0.0);
    let mut total_simulations = 0usize;
    let mut remaining_budget = cfg.num_simulations;
    let mut stats_dirty = true;
    let mut v_mix = v_root;

    if sc.survivors.len() == 1 {
        let a = sc.survivors[0];
        for s in 0..remaining_budget {
            let q_mean = step_and_q(a, s);
            out.visit_counts[a] += 1;
            sc.q_means[a] = q_mean;
            total_simulations += 1;
        }
        stats_dirty = true;
    } else {
        let total_rounds = sc.survivors.len().next_power_of_two().trailing_zeros() as usize;
        for r in 0..total_rounds {
            let rem_rounds = total_rounds - r;
            let cur_k = sc.survivors.len();
            if remaining_budget < cur_k {
                break;
            }
            let sims_per_survivor = (remaining_budget / (rem_rounds * cur_k))
                .max(1)
                .min(remaining_budget / cur_k);

            for _ in 0..sims_per_survivor {
                for si in 0..sc.survivors.len() {
                    let a = sc.survivors[si];
                    let sim_idx = out.visit_counts[a] as usize;
                    let q_mean = step_and_q(a, sim_idx);
                    out.visit_counts[a] += 1;
                    sc.q_means[a] = q_mean;
                    total_simulations += 1;
                    remaining_budget -= 1;
                }
            }

            let max_n = out.visit_counts.iter().copied().max().unwrap_or(0);
            v_mix = mctx_completed_q_into(
                v_root,
                raw_logits,
                &out.visit_counts,
                &sc.q_means,
                &mut out.completed_q,
            );
            mctx_sigma_into(
                &out.completed_q,
                max_n,
                cfg.c_visit,
                cfg.c_scale,
                cfg.min_q_range,
                &mut sc.sigma,
            );
            stats_dirty = false;

            if r + 1 < total_rounds {
                let gumbel = &sc.gumbel;
                let log_pi = &sc.log_pi;
                let sigma = &sc.sigma;
                sc.survivors.sort_unstable_by(|&a, &b| {
                    (gumbel[b] + log_pi[b] + sigma[b])
                        .total_cmp(&(gumbel[a] + log_pi[a] + sigma[a]))
                        .then_with(|| a.cmp(&b))
                });
                sc.survivors.truncate(cur_k.div_ceil(2));
            }
        }
    }

    if stats_dirty {
        let max_n = out.visit_counts.iter().copied().max().unwrap_or(0);
        v_mix = mctx_completed_q_into(
            v_root,
            raw_logits,
            &out.visit_counts,
            &sc.q_means,
            &mut out.completed_q,
        );
        mctx_sigma_into(
            &out.completed_q,
            max_n,
            cfg.c_visit,
            cfg.c_scale,
            cfg.min_q_range,
            &mut sc.sigma,
        );
    }

    let winner = sc
        .survivors
        .iter()
        .copied()
        .max_by(|&a, &b| {
            (sc.gumbel[a] + sc.log_pi[a] + sc.sigma[a])
                .total_cmp(&(sc.gumbel[b] + sc.log_pi[b] + sc.sigma[b]))
                .then_with(|| b.cmp(&a))
        })
        .unwrap();

    sc.improved_logits.clear();
    sc.improved_logits.reserve(k);
    for a in 0..k {
        sc.improved_logits.push(sc.log_pi[a] + sc.sigma[a]);
    }
    softmax_into(
        &sc.improved_logits,
        &mut sc.softmax_weights,
        &mut out.improved_policy,
    );

    out.best_action = Some(winner);
    out.v_mix = v_mix;
    out.total_simulations = total_simulations;
}

impl GumbelSearch {
    /// Runs Gumbel Sequential Halving over `raw_logits.len()` legal actions.
    ///
    /// - `raw_logits`: unnormalized policy prior logits (length `K`).
    /// - `v_root`: root value estimate in the same scale as `eval_action` returns.
    /// - `seed`: deterministic RNG seed for `Gumbel(0, 1)` sampling.
    /// - `is_safety`: returns `true` for domain-tagged safety actions to protect in top-`m`.
    /// - `eval_action(action_idx, sim_index) -> f32`: evaluates action `action_idx` on its
    ///   0-based simulation index `sim_index`, returning an action value sample `Q`.
    pub fn search<FS, FE>(
        raw_logits: &[f32],
        v_root: f32,
        seed: u64,
        cfg: &GumbelConfig,
        is_safety: FS,
        eval_action: FE,
    ) -> GumbelResult
    where
        FS: Fn(usize) -> bool,
        FE: FnMut(usize, usize) -> f32,
    {
        let mut sc = GumbelScratch::new();
        let mut out = GumbelResult::default();
        Self::search_into(
            raw_logits,
            v_root,
            seed,
            cfg,
            is_safety,
            eval_action,
            &mut sc,
            &mut out,
        );
        out
    }

    /// Zero-allocation steady-state variant of [`GumbelSearch::search`] reusing caller-owned
    /// `GumbelScratch` and `GumbelResult` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn search_into<FS, FE>(
        raw_logits: &[f32],
        v_root: f32,
        seed: u64,
        cfg: &GumbelConfig,
        is_safety: FS,
        mut eval_action: FE,
        sc: &mut GumbelScratch,
        out: &mut GumbelResult,
    ) where
        FS: Fn(usize) -> bool,
        FE: FnMut(usize, usize) -> f32,
    {
        let mut q_sums = std::mem::take(&mut sc.q_sums);
        q_sums.clear();
        q_sums.resize(raw_logits.len(), 0.0f64);
        run_gumbel_halving_into(
            raw_logits,
            v_root,
            seed,
            cfg,
            true,
            is_safety,
            |a, sim_idx| {
                let q = eval_action(a, sim_idx);
                q_sums[a] += q as f64;
                (q_sums[a] / (sim_idx + 1) as f64) as f32
            },
            sc,
            out,
        );
        sc.q_sums = q_sums;
    }

    /// Runs Gumbel Sequential Halving over a stochastic `ChanceEnv` root backed by `MctsArena`.
    ///
    /// Each root simulation evaluates its selected action through the chance node using exact
    /// probability-weighted expectations (`OutcomeMode::Exact`) or draw-on-every-visit unbiased
    /// empirical mean + aggregate tail (`OutcomeMode::Sampled`) — never maximizing over chance —
    /// and feeds true expected Q values directly into `mctx_completed_q` and `mctx_sigma`.
    pub fn search_chance<E: ChanceEnv, V: Evaluator<E>>(
        root_state: &E,
        goal: &E::Goal,
        evaluator: &V,
        gumbel_cfg: &GumbelConfig,
        mcts_cfg: &StochasticMctsConfig,
    ) -> GumbelChanceResult<E> {
        let mut arena = MctsArena::with_capacity(
            gumbel_cfg.num_simulations + 16,
            (gumbel_cfg.num_simulations + 16) * 4,
            gumbel_cfg.num_simulations + 16,
            (gumbel_cfg.num_simulations + 16) * 4,
        );
        Self::search_chance_into(root_state, goal, evaluator, gumbel_cfg, mcts_cfg, &mut arena)
    }

    /// Reusable-arena variant of [`GumbelSearch::search_chance`].
    pub fn search_chance_into<E: ChanceEnv, V: Evaluator<E>>(
        root_state: &E,
        goal: &E::Goal,
        evaluator: &V,
        gumbel_cfg: &GumbelConfig,
        mcts_cfg: &StochasticMctsConfig,
        arena: &mut MctsArena<E>,
    ) -> GumbelChanceResult<E> {
        let mut sc = GumbelScratch::new();
        let mut out = GumbelChanceResult::default();
        Self::search_chance_with_scratch(
            root_state,
            goal,
            evaluator,
            gumbel_cfg,
            mcts_cfg,
            arena,
            &mut sc,
            &mut out,
        );
        out
    }

    /// Zero-allocation steady-state variant of [`GumbelSearch::search_chance`] reusing caller-owned
    /// `MctsArena`, `GumbelScratch`, and `GumbelChanceResult` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn search_chance_with_scratch<E: ChanceEnv, V: Evaluator<E>>(
        root_state: &E,
        goal: &E::Goal,
        evaluator: &V,
        gumbel_cfg: &GumbelConfig,
        mcts_cfg: &StochasticMctsConfig,
        arena: &mut MctsArena<E>,
        sc: &mut GumbelScratch,
        out: &mut GumbelChanceResult<E>,
    ) {
        out.actions.clear();
        out.best_action = None;
        out.tail_hits = 0;

        let mut budget_pruned = 0u32;
        let (v_root, k) = arena.init_root(root_state, goal, evaluator, mcts_cfg, &mut budget_pruned);

        if root_state.is_terminal() || k == 0 {
            out.best_value = v_root;
            out.gumbel.best_action = None;
            out.gumbel.improved_policy.clear();
            out.gumbel.visit_counts.clear();
            out.gumbel.completed_q.clear();
            out.gumbel.v_mix = v_root;
            out.gumbel.total_simulations = 0;
            return;
        }

        out.actions.reserve(k);
        for i in 0..k {
            out.actions.push(arena.root_action(i).clone());
        }

        // Copy root priors before mutable arena steps overwrite `arena.scratch_priors`.
        let mut raw_logits = std::mem::take(&mut sc.raw_logits_copy);
        raw_logits.clear();
        raw_logits.reserve(k);
        let raw_slice = arena.root_raw_priors();
        for i in 0..k {
            raw_logits.push(raw_slice.get(i).copied().unwrap_or(0.0));
        }

        let mut rng_state = mcts_cfg.rng_seed ^ root_state.state_hash();
        if rng_state == 0 {
            rng_state = 0x9E37_79B9_7F4A_7C15;
        }
        let gumbel_seed = rng_state ^ 0xA5A5_5A5A_5A5A_5A5A;
        let mut cycles_detected = 0u32;
        let mut tail_hits = 0u32;

        let actions = &out.actions;
        run_gumbel_halving_into(
            &raw_logits,
            v_root,
            gumbel_seed,
            gumbel_cfg,
            false,
            |i| root_state.is_safety_action(&actions[i]),
            |a, _sim_idx| {
                arena.step_simulation(
                    Some(a),
                    goal,
                    evaluator,
                    mcts_cfg,
                    &mut rng_state,
                    &mut cycles_detected,
                    &mut budget_pruned,
                    &mut tail_hits,
                );
                arena.root_edge_q(a)
            },
            sc,
            &mut out.gumbel,
        );
        sc.raw_logits_copy = raw_logits;

        let best_idx = out.gumbel.best_action;
        out.best_action = best_idx.map(|i| out.actions[i].clone());
        out.best_value = best_idx.map_or(v_root, |i| out.gumbel.completed_q[i]);
        out.tail_hits = tail_hits;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_mctx_vmix_completed_q_and_sigma_math() {
        let raw_logits = [1.0f32, 0.0, -1.0, 2.0];
        let v_root = 0.25f32;
        let visits = [3u32, 0, 5, 0];
        let q_means = [0.60f32, 0.0, -0.20, 0.0];

        // Visited actions are 0 (logit 1.0, Q=0.6) and 2 (logit -1.0, Q=-0.2).
        // pi_tilde_0 = exp(1) / (exp(1) + exp(-1)), pi_tilde_2 = exp(-1) / (exp(1) + exp(-1)).
        let e1 = 1.0f64.exp();
        let em1 = (-1.0f64).exp();
        let pi0 = e1 / (e1 + em1);
        let pi2 = em1 / (e1 + em1);
        let sum_n = 8.0f64;
        let expected_vmix = ((v_root as f64 + sum_n * (pi0 * 0.60 + pi2 * (-0.20)))
            / (1.0 + sum_n)) as f32;

        let (vmix, completed) = mctx_completed_q(v_root, &raw_logits, &visits, &q_means);
        assert!(
            (vmix - expected_vmix).abs() < 1e-6,
            "vmix={vmix} expected={expected_vmix}"
        );
        assert_eq!(completed[0], 0.60);
        assert_eq!(completed[1], vmix);
        assert_eq!(completed[2], -0.20);
        assert_eq!(completed[3], vmix);

        let sigma = mctx_sigma(&completed, 5, 50.0, 0.1, 0.05);
        // range_Q = 0.60 - (-0.20) = 0.80 > 0.05
        // scale = 0.1 * (50 + 5) / 0.80 = 6.875
        let scale = 0.1 * 55.0 / 0.80;
        assert!((sigma[2] - 0.0).abs() < 1e-5);
        assert!((sigma[0] - (scale * 0.80) as f32).abs() < 1e-5);
        assert!((sigma[1] - (scale * (vmix - (-0.20)) as f64) as f32).abs() < 1e-5);

        // Verify min_q_range floor (0.05) when all Q values are nearly identical.
        let flat_q = [0.4f32, 0.41, 0.4];
        let flat_sigma = mctx_sigma(&flat_q, 10, 50.0, 0.1, 0.05);
        let expected_hi = (0.1 * 60.0 * (0.01 / 0.05)) as f32;
        assert!((flat_sigma[1] - expected_hi).abs() < 1e-5);
    }

    #[test]
    fn safety_slots_preserved_even_under_hostile_priors() {
        // 32 legal actions; indices 28, 29, 30, 31 are safety actions with terrible raw logits.
        let mut raw_logits = vec![2.0f32; 32];
        raw_logits[28..32].fill(-20.0);
        let cfg = GumbelConfig {
            max_considered_actions: 16,
            num_simulations: 48,
            max_safety_slots: 3,
            ..Default::default()
        };

        let mut max_sim_seen = vec![0usize; 32];
        let res = GumbelSearch::search(
            &raw_logits,
            0.0,
            12345,
            &cfg,
            |i| i >= 28,
            |a, sim_idx| {
                max_sim_seen[a] = max_sim_seen[a].max(sim_idx + 1);
                if a == 30 { 1.0 } else { -0.5 }
            },
        );

        assert_eq!(res.total_simulations, 48);
        let visited_total = res.visit_counts.iter().filter(|&&n| n > 0).count();
        assert_eq!(visited_total, 16, "exactly m=16 actions should be considered");
        let safety_visited = (28..32).filter(|&i| res.visit_counts[i] > 0).count();
        assert_eq!(
            safety_visited, 3,
            "exactly max_safety_slots=3 distinct safety actions must be preserved"
        );
        // Verify sequential sim_index increments cleanly per action.
        for a in 0..32 {
            assert_eq!(max_sim_seen[a], res.visit_counts[a] as usize);
        }
        // Check exact Sequential Halving budget distribution for (m=16, B=48):
        // 8 eliminated after round 0 (1 visit), 4 after round 1 (2 visits),
        // 2 after round 2 (5 visits), 2 finalists (11 visits).
        let mut sorted_v: Vec<u32> = res.visit_counts.iter().copied().filter(|&n| n > 0).collect();
        sorted_v.sort_unstable();
        assert_eq!(
            sorted_v,
            vec![1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 5, 5, 11, 11]
        );
    }

    #[test]
    fn singleton_empty_and_small_k_edge_cases() {
        let cfg = GumbelConfig::default();

        // Empty
        let empty = GumbelSearch::search(&[], 0.1, 1, &cfg, |_| false, |_, _| 0.0);
        assert_eq!(empty.best_action, None);
        assert!(empty.improved_policy.is_empty());

        // Singleton (K=1)
        let mut calls = 0usize;
        let single = GumbelSearch::search(
            &[0.5],
            0.3,
            1,
            &cfg,
            |_| false,
            |_, _| {
                calls += 1;
                0.9
            },
        );
        assert_eq!(single.best_action, Some(0));
        assert_eq!(single.improved_policy, vec![1.0]);
        assert_eq!(calls, 0);

        // Small K=3 with small budget=10: verify clean noise-free improved_policy ranking
        // and majority selection of the clearly best action (1) across seeds.
        let small_cfg = GumbelConfig {
            max_considered_actions: 16,
            num_simulations: 10,
            max_safety_slots: 3,
            ..Default::default()
        };
        let mut wins_1 = 0usize;
        for seed in 1..=12u64 {
            let small = GumbelSearch::search(
                &[0.0, 0.0, 0.0],
                0.0,
                seed,
                &small_cfg,
                |i| i == 2,
                |a, _| match a {
                    0 => -1.0,
                    1 => 0.9,
                    _ => -0.2,
                },
            );
            assert!(small.best_action.is_some());
            if small.best_action == Some(1) {
                wins_1 += 1;
            }
            assert!(small.total_simulations <= 10 && small.total_simulations >= 6);
            let psum: f32 = small.improved_policy.iter().sum();
            assert!((psum - 1.0).abs() < 1e-5);
            assert!(small.improved_policy[1] > small.improved_policy[2]);
            assert!(small.improved_policy[2] > small.improved_policy[0]);
        }
        assert!(wins_1 >= 9, "expected action 1 to win >=9/12 seeds, got {wins_1}");
    }

    #[test]
    fn policy_improvement_over_noisy_prior() {
        // True action values have action 7 clearly best (+0.95), but noisy prior favors action 0.
        let k = 20usize;
        let mut true_q = vec![-0.3f32; k];
        true_q[7] = 0.95;
        true_q[3] = 0.45;
        let mut raw_logits = vec![0.0f32; k];
        raw_logits[0] = 1.6; // wrong prior favorite
        raw_logits[7] = 0.2; // true best has modest prior

        let prior_probs = softmax(&raw_logits);
        let prior_ev: f32 = prior_probs
            .iter()
            .zip(true_q.iter())
            .map(|(p, q)| p * q)
            .sum();

        let cfg = GumbelConfig::default();
        let mut wins = 0usize;
        let mut improved_ev_sum = 0.0f32;
        let trials = 16usize;

        for t in 0..trials {
            let res = GumbelSearch::search(
                &raw_logits,
                -0.1,
                1000 + t as u64,
                &cfg,
                |_| false,
                |a, sim_idx| {
                    // Mild deterministic per-sim stochastic perturbation around true_q.
                    let jitter = (((a * 31 + sim_idx * 17 + t * 13) % 11) as f32 - 5.0) * 0.01;
                    true_q[a] + jitter
                },
            );
            if res.best_action == Some(7) {
                wins += 1;
            }
            let psum: f32 = res.improved_policy.iter().sum();
            assert!((psum - 1.0).abs() < 1e-5);
            let ev: f32 = res
                .improved_policy
                .iter()
                .zip(true_q.iter())
                .map(|(p, q)| p * q)
                .sum();
            assert!(
                ev > prior_ev + 0.3,
                "improved policy EV ({ev}) must strongly beat noisy prior EV ({prior_ev})"
            );
            improved_ev_sum += ev;
        }

        assert!(wins >= 14, "expected best action 7 chosen in >=14/{trials} seeds, got {wins}");
        assert!(improved_ev_sum / trials as f32 > 0.7);
    }

    /// Pre-Wave-14 reference halving implementation for bit-exact parity verification.
    fn reference_gumbel_search<FS, FE>(
        raw_logits: &[f32],
        v_root: f32,
        seed: u64,
        cfg: &GumbelConfig,
        is_safety: FS,
        mut eval_action: FE,
    ) -> GumbelResult
    where
        FS: Fn(usize) -> bool,
        FE: FnMut(usize, usize) -> f32,
    {
        let k = raw_logits.len();
        if k == 0 {
            return GumbelResult {
                best_action: None,
                improved_policy: Vec::new(),
                visit_counts: Vec::new(),
                completed_q: Vec::new(),
                v_mix: v_root,
                total_simulations: 0,
            };
        }
        let log_pi = log_softmax(raw_logits);
        if k == 1 {
            return GumbelResult {
                best_action: Some(0),
                improved_policy: vec![1.0],
                visit_counts: vec![0],
                completed_q: vec![v_root],
                v_mix: v_root,
                total_simulations: 0,
            };
        }
        let mut rng = SplitMix64::new(seed);
        let mut gumbel = Vec::with_capacity(k);
        for _ in 0..k {
            let u = rng.next_f64_open01().clamp(1e-7, 1.0 - 1e-7);
            gumbel.push((-(-u.ln()).ln()) as f32);
        }
        let safety_flags: Vec<bool> = (0..k).map(&is_safety).collect();
        if cfg.num_simulations == 0 {
            let best = (0..k)
                .max_by(|&a, &b| {
                    (gumbel[a] + log_pi[a])
                        .total_cmp(&(gumbel[b] + log_pi[b]))
                        .then_with(|| b.cmp(&a))
                })
                .unwrap();
            return GumbelResult {
                best_action: Some(best),
                improved_policy: softmax(&log_pi),
                visit_counts: vec![0; k],
                completed_q: vec![v_root; k],
                v_mix: v_root,
                total_simulations: 0,
            };
        }
        let m_eff = k
            .min(cfg.max_considered_actions.max(1))
            .min(cfg.num_simulations);
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| {
            (gumbel[b] + log_pi[b])
                .total_cmp(&(gumbel[a] + log_pi[a]))
                .then_with(|| a.cmp(&b))
        });
        let mut survivors: Vec<usize> = order[..m_eff].to_vec();
        let total_safety = safety_flags.iter().filter(|&&f| f).count();
        let target_safety = total_safety.min(cfg.max_safety_slots).min(m_eff);
        let mut cur_safety = survivors.iter().filter(|&&a| safety_flags[a]).count();
        if cur_safety < target_safety {
            let mut extra_safety = order[m_eff..].iter().copied().filter(|&a| safety_flags[a]);
            for slot in survivors.iter_mut().rev() {
                if cur_safety >= target_safety {
                    break;
                }
                if !safety_flags[*slot] {
                    if let Some(sa) = extra_safety.next() {
                        *slot = sa;
                        cur_safety += 1;
                    } else {
                        break;
                    }
                }
            }
        }
        let mut visit_counts = vec![0u32; k];
        let mut q_sums = vec![0.0f64; k];
        let mut q_means = vec![0.0f32; k];
        let mut total_simulations = 0usize;
        let mut remaining_budget = cfg.num_simulations;
        if survivors.len() == 1 {
            let a = survivors[0];
            for s in 0..remaining_budget {
                let q = eval_action(a, s);
                q_sums[a] += q as f64;
                visit_counts[a] += 1;
                q_means[a] = (q_sums[a] / (s + 1) as f64) as f32;
                total_simulations += 1;
            }
        } else {
            let total_rounds = survivors.len().next_power_of_two().trailing_zeros() as usize;
            for r in 0..total_rounds {
                let rem_rounds = total_rounds - r;
                let cur_k = survivors.len();
                if remaining_budget < cur_k {
                    break;
                }
                let sims_per_survivor = (remaining_budget / (rem_rounds * cur_k))
                    .max(1)
                    .min(remaining_budget / cur_k);
                for _ in 0..sims_per_survivor {
                    for &a in &survivors {
                        let sim_idx = visit_counts[a] as usize;
                        let q = eval_action(a, sim_idx);
                        q_sums[a] += q as f64;
                        visit_counts[a] += 1;
                        q_means[a] = (q_sums[a] / (sim_idx + 1) as f64) as f32;
                        total_simulations += 1;
                        remaining_budget -= 1;
                    }
                }
                let max_n = visit_counts.iter().copied().max().unwrap_or(0);
                let (_vmix, completed) =
                    mctx_completed_q(v_root, raw_logits, &visit_counts, &q_means);
                let sigma =
                    mctx_sigma(&completed, max_n, cfg.c_visit, cfg.c_scale, cfg.min_q_range);
                survivors.sort_by(|&a, &b| {
                    (gumbel[b] + log_pi[b] + sigma[b])
                        .total_cmp(&(gumbel[a] + log_pi[a] + sigma[a]))
                        .then_with(|| a.cmp(&b))
                });
                if r + 1 < total_rounds {
                    survivors.truncate(cur_k.div_ceil(2));
                }
            }
        }
        let max_n = visit_counts.iter().copied().max().unwrap_or(0);
        let (v_mix, completed_q) = mctx_completed_q(v_root, raw_logits, &visit_counts, &q_means);
        let sigma = mctx_sigma(&completed_q, max_n, cfg.c_visit, cfg.c_scale, cfg.min_q_range);
        let winner = survivors
            .iter()
            .copied()
            .max_by(|&a, &b| {
                (gumbel[a] + log_pi[a] + sigma[a])
                    .total_cmp(&(gumbel[b] + log_pi[b] + sigma[b]))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();
        let improved_logits: Vec<f32> = (0..k).map(|a| log_pi[a] + sigma[a]).collect();
        GumbelResult {
            best_action: Some(winner),
            improved_policy: softmax(&improved_logits),
            visit_counts,
            completed_q,
            v_mix,
            total_simulations,
        }
    }

    #[test]
    fn gumbel_search_into_matches_reference_bit_for_bit() {
        let mut sc = GumbelScratch::new();
        let mut out = GumbelResult::default();

        for &k in &[0usize, 1, 2, 3, 7, 16, 32] {
            for &sims in &[0usize, 1, 5, 16, 48] {
                let cfg = GumbelConfig {
                    max_considered_actions: 16,
                    num_simulations: sims,
                    max_safety_slots: 3,
                    ..Default::default()
                };
                let logits: Vec<f32> = (0..k)
                    .map(|i| if i % 4 == 0 { 0.5 } else { (i as f32) * 0.1 - 1.0 })
                    .collect();
                for seed in [1u64, 42, 9999] {
                    let expected = reference_gumbel_search(
                        &logits,
                        0.15,
                        seed,
                        &cfg,
                        |i| i >= k.saturating_sub(4),
                        |a, sim| ((a * 17 + sim * 13) % 19) as f32 * 0.1 - 0.5,
                    );
                    GumbelSearch::search_into(
                        &logits,
                        0.15,
                        seed,
                        &cfg,
                        |i| i >= k.saturating_sub(4),
                        |a, sim| ((a * 17 + sim * 13) % 19) as f32 * 0.1 - 0.5,
                        &mut sc,
                        &mut out,
                    );
                    assert_eq!(out.best_action, expected.best_action);
                    assert_eq!(out.total_simulations, expected.total_simulations);
                    assert_eq!(out.visit_counts, expected.visit_counts);
                    assert_eq!(out.v_mix.to_bits(), expected.v_mix.to_bits());
                    assert_eq!(
                        out.completed_q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected
                            .completed_q
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        out.improved_policy
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .improved_policy
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn wave14_gumbel_halving_bench() {
        let k = 32usize;
        let logits: Vec<f32> = (0..k).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let cfg = GumbelConfig {
            max_considered_actions: 16,
            num_simulations: 48,
            max_safety_slots: 3,
            ..Default::default()
        };
        let iters = 20_000usize;

        // Baseline: allocating search (old API).
        let t0 = std::time::Instant::now();
        let mut acc_old = 0usize;
        for i in 0..iters {
            let r = reference_gumbel_search(
                &logits,
                0.0,
                1000 + i as u64,
                &cfg,
                |a| a >= 28,
                |a, sim| ((a * 31 + sim * 7) % 17) as f32 * 0.1,
            );
            acc_old += r.best_action.unwrap_or(0);
        }
        let old_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        // New: zero-alloc search_into reusing GumbelScratch + GumbelResult.
        let mut sc = GumbelScratch::new();
        let mut out = GumbelResult::default();
        for i in 0..64 {
            GumbelSearch::search_into(
                &logits,
                0.0,
                i as u64,
                &cfg,
                |a| a >= 28,
                |a, sim| ((a * 31 + sim * 7) % 17) as f32 * 0.1,
                &mut sc,
                &mut out,
            );
        }
        let t1 = std::time::Instant::now();
        let mut acc_new = 0usize;
        for i in 0..iters {
            GumbelSearch::search_into(
                &logits,
                0.0,
                1000 + i as u64,
                &cfg,
                |a| a >= 28,
                |a, sim| ((a * 31 + sim * 7) % 17) as f32 * 0.1,
                &mut sc,
                &mut out,
            );
            acc_new += out.best_action.unwrap_or(0);
        }
        let new_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(acc_old, acc_new);
        println!(
            "[Wave14 Gumbel Halving Bench] K=32 m=16 B=48: old_ref={:.1} ns | new_into={:.1} ns | speedup={:.2}x",
            old_ns,
            new_ns,
            old_ns / new_ns.max(1e-6)
        );
    }

    #[test]
    #[ignore]
    fn wave37c_gumbel_chance_bench() {
        use crate::mcts::MctsArena;
        use cortex_env::{ChanceEnv, Env, EvalScore, Evaluator, OutcomeMode, TerminalMetrics};

        #[derive(Clone)]
        struct GumbelChanceEnv {
            depth: u8,
            max_depth: u8,
            state_id: u32,
            exact: bool,
        }

        impl Env for GumbelChanceEnv {
            type Action = u8;
            type Goal = ();

            fn legal_actions_into(&self, out: &mut Vec<u8>) {
                out.clear();
                if self.depth < self.max_depth && self.state_id != u32::MAX {
                    for a in 0..16u8 {
                        out.push(a);
                    }
                }
            }
            fn apply(&mut self, action: &u8) -> Result<(), &'static str> {
                self.depth += 1;
                self.state_id = self.state_id.wrapping_mul(31).wrapping_add(*action as u32 + 1);
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.depth >= self.max_depth || self.state_id == u32::MAX
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics {
                    value: if self.state_id == u32::MAX {
                        -50.0
                    } else {
                        ((self.state_id % 97) as f32) * 0.1 - 4.0
                    },
                    ..Default::default()
                }
            }
            fn state_hash(&self) -> u64 {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for b in self.state_id.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                h ^ (self.depth as u64)
            }
            fn default_goal(&self) {}
        }

        impl ChanceEnv for GumbelChanceEnv {
            type Outcome = u8;
            fn action_cost(&self, action: &u8) -> f32 {
                0.5 + (*action as f32) * 0.1
            }
            fn outcomes_into(&self, _action: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
                out.clear();
                if self.exact {
                    for o in 0..8u8 {
                        out.push((o, (o as f32 + 1.0) * 0.1));
                    }
                    OutcomeMode::Exact
                } else {
                    OutcomeMode::Sampled
                }
            }
            fn sample_outcome(&self, _action: &u8, rng: &mut u64) -> u8 {
                (SplitMix64::step_u64(rng) % 24) as u8
            }
            fn apply_outcome(&mut self, action: &u8, outcome: u8) {
                if outcome == 23 {
                    self.state_id = u32::MAX;
                    self.depth = self.max_depth;
                    return;
                }
                self.depth += 1;
                self.state_id = self
                    .state_id
                    .wrapping_mul(131)
                    .wrapping_add((*action as u32) * 17 + (outcome as u32) + 3);
            }
        }

        struct GumbelChanceEval;
        impl Evaluator<GumbelChanceEnv> for GumbelChanceEval {
            fn eval_state(&self, s: &GumbelChanceEnv, _g: &()) -> EvalScore {
                if s.state_id == u32::MAX {
                    EvalScore::scalar(-50.0)
                } else {
                    EvalScore::scalar((((s.state_id ^ 0x5A5A) % 101) as f32) * 0.1 - 5.0)
                }
            }
            fn prior_actions(&self, _s: &GumbelChanceEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                for &act in a {
                    out.push(((act as f32) - 7.5) * 0.15);
                }
            }
        }

        let gcfg = GumbelConfig {
            max_considered_actions: 16,
            num_simulations: 512,
            max_safety_slots: 2,
            ..Default::default()
        };
        let mut arena = MctsArena::<GumbelChanceEnv>::with_capacity(4096, 16384, 4096, 32768);
        let mut sc = GumbelScratch::new();
        let mut out = GumbelChanceResult::<GumbelChanceEnv>::default();
        let trials = 11usize;
        let iters = 40usize;

        for &(label, exact, budget) in &[
            ("Gumbel Exact 16A x 8O B=512", true, None),
            ("Gumbel Sampled 16A x 24O cap=12 B=512 (budget=50)", false, Some(50.0)),
        ] {
            let root = GumbelChanceEnv {
                depth: 0,
                max_depth: 5,
                state_id: 7,
                exact,
            };
            let mcfg = StochasticMctsConfig {
                simulations: 512,
                c_puct: 1.5,
                max_depth: 5,
                max_sampled_outcomes: 12,
                budget,
                rng_seed: 2026,
                ..Default::default()
            };
            for _ in 0..5 {
                GumbelSearch::search_chance_with_scratch(
                    &root,
                    &(),
                    &GumbelChanceEval,
                    &gcfg,
                    &mcfg,
                    &mut arena,
                    &mut sc,
                    &mut out,
                );
            }
            let fp_bits = (
                out.best_action,
                out.best_value.to_bits(),
                out.gumbel.v_mix.to_bits(),
                out.tail_hits,
                out.gumbel.visit_counts.clone(),
            );
            let mut samples = Vec::with_capacity(trials);
            let mut acc = 0.0f64;
            for _ in 0..trials {
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    GumbelSearch::search_chance_with_scratch(
                        &root,
                        &(),
                        &GumbelChanceEval,
                        &gcfg,
                        &mcfg,
                        &mut arena,
                        &mut sc,
                        &mut out,
                    );
                    acc += out.best_value as f64;
                }
                samples.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            std::hint::black_box(acc);
            samples.sort_by(f64::total_cmp);
            println!(
                "[Wave37C {label}] med={:.2} min={:.2} us/search | best={:?} val={:#010x} vmix={:#010x} tail={} visits={:?}",
                samples[trials / 2],
                samples[0],
                fp_bits.0,
                fp_bits.1,
                fp_bits.2,
                fp_bits.3,
                &fp_bits.4[..4]
            );
        }
    }
}
