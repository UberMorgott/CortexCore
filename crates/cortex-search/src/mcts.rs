//! Stochastic PUCT/MCTS (`decision -> chance -> decision`) for `ChanceEnv` domains
//! (e.g. PoE crafting graphs, stochastic shortest path, dice/card tactics).
//!
//! Supports:
//! - Explicit alternating decision nodes (PUCT UCB with NN/heuristic priors) and chance nodes.
//! - Probability-weighted exact Bellman backup when `enumerate_outcomes` returns `Some`.
//! - Sampled progressive widening (`sample_outcome`) when `enumerate_outcomes` returns `None`.
//! - Explicit per-action cost & optional path budget enforcement.
//! - Path cycle detection (analytical self-loop resolution, Bellman fixed-point backup for paid
//!   retry cycles, and hard penalty for zero-cost infinite loops).

use cortex_env::{ChanceEnv, Evaluator, SplitMix64};

#[derive(Debug, Clone, Copy)]
pub struct StochasticMctsConfig {
    pub simulations: u32,
    pub c_puct: f32,
    pub discount: f32,
    /// Softmax temperature converting raw evaluator prior scores into PUCT prior probabilities.
    pub prior_temp: f32,
    /// Softmax temperature converting root Q-values into clean `root_stats[i].prob`.
    pub policy_temp: f32,
    pub max_depth: usize,
    /// Optional cumulative action-cost budget along any decision path (`None` = unbounded SSP).
    pub budget: Option<f32>,
    /// Progressive widening multiplier `k = ceil(pw_c * N^pw_alpha)` for sampled chance nodes.
    pub pw_c: f32,
    /// Progressive widening exponent (`0 < pw_alpha < 1`).
    pub pw_alpha: f32,
    /// Upper cap on distinct sampled outcomes stored per sampled chance node.
    pub max_sampled_outcomes: usize,
    /// Value assigned to unproductive zero-cost (or non-positive-cost) cycles.
    pub zero_cost_cycle_penalty: f32,
    pub rng_seed: u64,
}

impl Default for StochasticMctsConfig {
    fn default() -> Self {
        Self {
            simulations: 512,
            c_puct: 1.5,
            discount: 1.0,
            prior_temp: 1.0,
            policy_temp: 1.0,
            max_depth: 32,
            budget: None,
            pw_c: 2.0,
            pw_alpha: 0.5,
            max_sampled_outcomes: 16,
            zero_cost_cycle_penalty: -1000.0,
            rng_seed: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StochasticActionStat<A> {
    pub action: A,
    pub visits: u32,
    pub q_value: f32,
    pub prior: f32,
    pub cost: f32,
    pub prob: f32,
    pub exact_chance: bool,
}

#[derive(Debug, Clone)]
pub struct StochasticSearchResult<E: ChanceEnv> {
    pub best_action: Option<E::Action>,
    pub best_value: f32,
    pub root_stats: Vec<StochasticActionStat<E::Action>>,
    pub simulations_run: u32,
    pub decision_nodes: usize,
    pub chance_nodes: usize,
    pub cycles_detected: u32,
    pub budget_pruned: u32,
}

struct DecisionNode<E: ChanceEnv> {
    state: E,
    hash: u64,
    is_terminal: bool,
    eval_value: f32,
    visits: u32,
    value_sum: f64,
    bellman_value: f64,
    expanded: bool,
    actions: Vec<E::Action>,
    priors: Vec<f32>,
    costs: Vec<f32>,
    chance_children: Vec<Option<usize>>,
    all_exact: bool,
}

impl<E: ChanceEnv> DecisionNode<E> {
    fn new(state: E, eval_value: f32) -> Self {
        let is_terminal = state.is_terminal();
        let hash = state.state_hash();
        Self {
            state,
            hash,
            is_terminal,
            eval_value,
            visits: 0,
            value_sum: 0.0,
            bellman_value: eval_value as f64,
            expanded: false,
            actions: Vec::new(),
            priors: Vec::new(),
            costs: Vec::new(),
            chance_children: Vec::new(),
            all_exact: true,
        }
    }

    #[inline]
    fn current_value(&self) -> f64 {
        if self.is_terminal || !self.expanded || self.visits == 0 {
            self.eval_value as f64
        } else if self.all_exact {
            self.bellman_value
        } else {
            self.value_sum / self.visits as f64
        }
    }
}

struct ChanceOutcome {
    prob: f32,
    sample_count: u32,
    visits: u32,
    state_hash: u64,
    child_decision: Option<usize>,
    cycle_ancestor: Option<(usize, f32)>,
    is_self_loop: bool,
}

struct ChanceNode {
    action_cost: f32,
    spent_after_action: f32,
    exact: bool,
    visits: u32,
    q_value: f64,
    outcomes: Vec<ChanceOutcome>,
}

/// Stochastic PUCT/MCTS solver alternating decision and chance nodes.
pub struct StochasticMcts;

impl StochasticMcts {
    pub fn search<E: ChanceEnv, V: Evaluator<E>>(
        root_state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
    ) -> StochasticSearchResult<E> {
        let root_eval = eval_leaf(root_state, goal, evaluator);
        if root_state.is_terminal() {
            return StochasticSearchResult {
                best_action: None,
                best_value: root_eval,
                root_stats: Vec::new(),
                simulations_run: 0,
                decision_nodes: 1,
                chance_nodes: 0,
                cycles_detected: 0,
                budget_pruned: 0,
            };
        }

        let mut decisions: Vec<DecisionNode<E>> = Vec::with_capacity(cfg.simulations as usize + 16);
        let mut chances: Vec<ChanceNode> = Vec::with_capacity(cfg.simulations as usize + 16);
        decisions.push(DecisionNode::new(root_state.clone(), root_eval));

        let mut rng = SplitMix64::new(cfg.rng_seed ^ root_state.state_hash());
        let mut cycles_detected = 0u32;
        let mut budget_pruned = 0u32;
        let mut priors_buf = Vec::new();
        let mut eval_buf = Vec::new();

        // Expand root first to see if any affordable legal actions exist.
        expand_decision(
            0,
            0.0,
            goal,
            evaluator,
            cfg,
            &mut decisions,
            &mut priors_buf,
            &mut budget_pruned,
        );
        if decisions[0].actions.is_empty() {
            return StochasticSearchResult {
                best_action: None,
                best_value: root_eval,
                root_stats: Vec::new(),
                simulations_run: 0,
                decision_nodes: decisions.len(),
                chance_nodes: 0,
                cycles_detected: 0,
                budget_pruned,
            };
        }

        // Reusable per-simulation traversal traces.
        let mut dec_path: Vec<(u64, usize, f32)> = Vec::with_capacity(cfg.max_depth + 2);
        let mut edge_trace: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(cfg.max_depth + 1);

        let sims = cfg.simulations.max(1);
        for _ in 0..sims {
            dec_path.clear();
            edge_trace.clear();

            let mut cur_dec = 0usize;
            let mut spent = 0.0f32;
            dec_path.push((decisions[0].hash, 0, 0.0));

            let leaf_val: f64;
            let mut depth = 0usize;

            loop {
                if decisions[cur_dec].is_terminal || depth >= cfg.max_depth {
                    leaf_val = decisions[cur_dec].current_value();
                    break;
                }

                if !decisions[cur_dec].expanded {
                    expand_decision(
                        cur_dec,
                        spent,
                        goal,
                        evaluator,
                        cfg,
                        &mut decisions,
                        &mut priors_buf,
                        &mut budget_pruned,
                    );
                    if decisions[cur_dec].actions.is_empty() {
                        leaf_val = decisions[cur_dec].eval_value as f64;
                        break;
                    }
                    // On first expansion of a non-root node, evaluate immediately and back up
                    // so every newly expanded leaf provides a clean bootstrap before descending.
                    if cur_dec != 0 {
                        leaf_val = decisions[cur_dec].eval_value as f64;
                        break;
                    }
                }

                if decisions[cur_dec].actions.is_empty() {
                    leaf_val = decisions[cur_dec].eval_value as f64;
                    break;
                }

                // 1. PUCT action selection at decision node.
                let act_idx = select_puct_action(&decisions[cur_dec], &chances, cfg.c_puct);
                let action_cost = decisions[cur_dec].costs[act_idx];
                let next_spent = spent + action_cost;

                // 2. Get or create chance node for (cur_dec, act_idx).
                let ch_idx = match decisions[cur_dec].chance_children[act_idx] {
                    Some(idx) => idx,
                    None => {
                        let action = decisions[cur_dec].actions[act_idx].clone();
                        let state_snap = decisions[cur_dec].state.clone();
                        let idx = create_chance_node(
                            cur_dec,
                            &state_snap,
                            &action,
                            action_cost,
                            next_spent,
                            goal,
                            evaluator,
                            cfg,
                            &dec_path,
                            &mut decisions,
                            &mut chances,
                            &mut eval_buf,
                            &mut cycles_detected,
                        );
                        if !chances[idx].exact {
                            decisions[cur_dec].all_exact = false;
                        }
                        decisions[cur_dec].chance_children[act_idx] = Some(idx);
                        idx
                    }
                };

                // 3. Select or sample an outcome at the chance node.
                let out_idx = if chances[ch_idx].exact {
                    if chances[ch_idx].outcomes.is_empty() {
                        leaf_val = decisions[cur_dec].eval_value as f64;
                        break;
                    }
                    select_exact_outcome(&chances[ch_idx])
                } else {
                    let action = decisions[cur_dec].actions[act_idx].clone();
                    let state_snap = decisions[cur_dec].state.clone();
                    match select_or_widen_sampled_outcome(
                        cur_dec,
                        ch_idx,
                        &state_snap,
                        &action,
                        action_cost,
                        next_spent,
                        goal,
                        evaluator,
                        cfg,
                        &dec_path,
                        &mut rng,
                        &mut decisions,
                        &mut chances,
                        &mut cycles_detected,
                    ) {
                        Some(oi) => oi,
                        None => {
                            leaf_val = decisions[cur_dec].eval_value as f64;
                            break;
                        }
                    }
                };

                edge_trace.push((cur_dec, act_idx, ch_idx, out_idx));

                let outcome = &chances[ch_idx].outcomes[out_idx];
                if outcome.is_self_loop {
                    cycles_detected = cycles_detected.saturating_add(1);
                    leaf_val = if action_cost > 0.0 && cfg.budget.is_none() {
                        decisions[cur_dec].current_value()
                    } else {
                        cfg.zero_cost_cycle_penalty as f64
                    };
                    break;
                }
                if let Some((anc_idx, anc_spent)) = outcome.cycle_ancestor {
                    cycles_detected = cycles_detected.saturating_add(1);
                    leaf_val = if next_spent > anc_spent {
                        decisions[anc_idx].current_value()
                    } else {
                        cfg.zero_cost_cycle_penalty as f64
                    };
                    break;
                }

                let next_dec = outcome.child_decision.expect("non-cycle outcome has child");
                cur_dec = next_dec;
                spent = next_spent;
                depth += 1;
                dec_path.push((decisions[cur_dec].hash, cur_dec, spent));
            }

            // Record leaf decision visit (if we ended on a decision node).
            if let Some(&(_, last_dec, _)) = dec_path.last() {
                decisions[last_dec].visits = decisions[last_dec].visits.saturating_add(1);
                decisions[last_dec].value_sum += leaf_val;
            }

            // 4. Backup alternating chance -> decision from leaf back to root.
            for &(dec_idx, _act_idx, ch_idx, out_idx) in edge_trace.iter().rev() {
                chances[ch_idx].visits = chances[ch_idx].visits.saturating_add(1);
                chances[ch_idx].outcomes[out_idx].visits =
                    chances[ch_idx].outcomes[out_idx].visits.saturating_add(1);

                let q = recompute_chance_q(&chances[ch_idx], &decisions, cfg);
                chances[ch_idx].q_value = q;

                let d = &mut decisions[dec_idx];
                d.visits = d.visits.saturating_add(1);
                d.value_sum += q;
                // Update exact Bellman value as max over visited actions.
                let mut best_q = f64::NEG_INFINITY;
                for &ch_opt in &d.chance_children {
                    if let Some(ci) = ch_opt
                        && chances[ci].visits > 0
                        && chances[ci].q_value > best_q
                    {
                        best_q = chances[ci].q_value;
                    }
                }
                if best_q.is_finite() {
                    d.bellman_value = best_q;
                }
            }
        }

        // Build clean root stats & policy probabilities.
        let root = &decisions[0];
        let mut root_stats = Vec::with_capacity(root.actions.len());
        let mut max_q = f32::NEG_INFINITY;
        for i in 0..root.actions.len() {
            let (visits, q_val, exact) = match root.chance_children[i] {
                Some(ci) => (chances[ci].visits, chances[ci].q_value as f32, chances[ci].exact),
                None => (0, root.eval_value - root.costs[i], true),
            };
            if visits > 0 && q_val > max_q {
                max_q = q_val;
            }
            root_stats.push(StochasticActionStat {
                action: root.actions[i].clone(),
                visits,
                q_value: q_val,
                prior: root.priors[i],
                cost: root.costs[i],
                prob: 0.0,
                exact_chance: exact,
            });
        }

        if !max_q.is_finite() {
            max_q = root_stats
                .iter()
                .map(|s| s.q_value)
                .fold(f32::NEG_INFINITY, f32::max);
        }
        let tau = cfg.policy_temp.max(1e-4);
        let mut sum_w = 0.0f32;
        for s in &mut root_stats {
            let w = ((s.q_value - max_q) / tau).exp();
            s.prob = w;
            sum_w += w;
        }
        if sum_w > 0.0 {
            let inv = 1.0 / sum_w;
            for s in &mut root_stats {
                s.prob *= inv;
            }
        }

        let best_idx = (0..root_stats.len())
            .max_by(|&a, &b| {
                // Prefer visited actions; rank by Q-value, then visits, then deterministic index.
                let va = root_stats[a].visits > 0;
                let vb = root_stats[b].visits > 0;
                va.cmp(&vb)
                    .then_with(|| root_stats[a].q_value.total_cmp(&root_stats[b].q_value))
                    .then_with(|| root_stats[a].visits.cmp(&root_stats[b].visits))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();

        StochasticSearchResult {
            best_action: Some(root_stats[best_idx].action.clone()),
            best_value: root_stats[best_idx].q_value,
            root_stats,
            simulations_run: sims,
            decision_nodes: decisions.len(),
            chance_nodes: chances.len(),
            cycles_detected,
            budget_pruned,
        }
    }
}

#[inline]
fn eval_leaf<E: ChanceEnv, V: Evaluator<E>>(state: &E, goal: &E::Goal, evaluator: &V) -> f32 {
    evaluator.eval_state(state, goal).value
}

#[allow(clippy::too_many_arguments)]
fn expand_decision<E: ChanceEnv, V: Evaluator<E>>(
    dec_idx: usize,
    spent: f32,
    goal: &E::Goal,
    evaluator: &V,
    cfg: &StochasticMctsConfig,
    decisions: &mut [DecisionNode<E>],
    priors_buf: &mut Vec<f32>,
    budget_pruned: &mut u32,
) {
    let legal = decisions[dec_idx].state.legal_actions();
    let mut actions = Vec::with_capacity(legal.len());
    let mut costs = Vec::with_capacity(legal.len());
    for a in legal {
        let cost = decisions[dec_idx].state.action_cost(&a);
        if let Some(budget) = cfg.budget
            && spent + cost > budget + 1e-6
        {
            *budget_pruned = budget_pruned.saturating_add(1);
            continue;
        }
        actions.push(a);
        costs.push(cost);
    }

    let mut priors = Vec::with_capacity(actions.len());
    if !actions.is_empty() {
        evaluator.prior_actions(&decisions[dec_idx].state, &actions, goal, priors_buf);
        let tau = cfg.prior_temp.max(1e-4);
        let max_p = priors_buf
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for i in 0..actions.len() {
            let raw = priors_buf.get(i).copied().unwrap_or(0.0);
            let w = ((raw - max_p) / tau).exp();
            priors.push(w);
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for p in &mut priors {
                *p *= inv;
            }
        } else {
            let u = 1.0 / actions.len() as f32;
            priors.fill(u);
        }
    }

    let n = actions.len();
    let node = &mut decisions[dec_idx];
    node.actions = actions;
    node.priors = priors;
    node.costs = costs;
    node.chance_children = vec![None; n];
    node.expanded = true;
}

/// PUCT action selection with MuZero min-max Q normalization so `c_puct` stays scale-invariant.
fn select_puct_action<E: ChanceEnv>(
    node: &DecisionNode<E>,
    chances: &[ChanceNode],
    c_puct: f32,
) -> usize {
    let mut min_q = f64::INFINITY;
    let mut max_q = f64::NEG_INFINITY;
    let mut total_n = 0u32;

    for &ch_opt in &node.chance_children {
        if let Some(ci) = ch_opt {
            let ch = &chances[ci];
            if ch.visits > 0 {
                total_n = total_n.saturating_add(ch.visits);
                if ch.q_value < min_q {
                    min_q = ch.q_value;
                }
                if ch.q_value > max_q {
                    max_q = ch.q_value;
                }
            }
        }
    }

    let sqrt_n = ((total_n.max(1)) as f64).sqrt();
    let q_span = (max_q - min_q).max(1e-5);
    let has_span = max_q.is_finite() && min_q.is_finite() && (max_q - min_q) > 1e-6;

    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;

    for i in 0..node.actions.len() {
        let (n_a, q_norm) = match node.chance_children[i] {
            Some(ci) if chances[ci].visits > 0 => {
                let q = chances[ci].q_value;
                let norm = if has_span {
                    (q - min_q) / q_span
                } else {
                    0.5
                };
                (chances[ci].visits, norm)
            }
            // First-play urgency: slightly optimistic so every action is probed once cleanly.
            _ => (0, 1.0),
        };
        let u = (c_puct as f64) * (node.priors[i] as f64) * sqrt_n / (1.0 + n_a as f64);
        let score = q_norm + u;
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx
}

#[allow(clippy::too_many_arguments)]
fn create_chance_node<E: ChanceEnv, V: Evaluator<E>>(
    parent_dec: usize,
    parent_state: &E,
    action: &E::Action,
    action_cost: f32,
    spent_after_action: f32,
    goal: &E::Goal,
    evaluator: &V,
    cfg: &StochasticMctsConfig,
    dec_path: &[(u64, usize, f32)],
    decisions: &mut Vec<DecisionNode<E>>,
    chances: &mut Vec<ChanceNode>,
    eval_buf: &mut Vec<cortex_env::EvalScore>,
    cycles_detected: &mut u32,
) -> usize {
    let parent_hash = decisions[parent_dec].hash;
    let ch_idx = chances.len();

    if let Some(raw_outcomes) = parent_state.enumerate_outcomes(action) {
        let total_p: f32 = raw_outcomes.iter().map(|(_, p)| p.max(0.0)).sum();
        let inv_p = if total_p > 0.0 { 1.0 / total_p } else { 0.0 };

        // Classify outcomes (normal vs direct self-loop vs ancestor cycle) and batch-eval fresh states.
        let mut fresh_states: Vec<E> = Vec::new();
        let mut fresh_goals: Vec<E::Goal> = Vec::new();
        let mut fresh_map: Vec<usize> = Vec::new();
        let mut outcomes: Vec<ChanceOutcome> = Vec::with_capacity(raw_outcomes.len());

        for (st, p_raw) in raw_outcomes {
            let prob = p_raw.max(0.0) * inv_p;
            if prob <= 0.0 {
                continue;
            }
            let h = st.state_hash();
            // Under finite budget, paid transitions decrease remaining budget so only zero-cost
            // revisits are cycles; under unbounded SSP, any path revisit is a cycle.
            let check_cycle = cfg.budget.is_none() || action_cost <= 0.0;
            if check_cycle && h == parent_hash {
                *cycles_detected = cycles_detected.saturating_add(1);
                outcomes.push(ChanceOutcome {
                    prob,
                    sample_count: 1,
                    visits: 0,
                    state_hash: h,
                    child_decision: None,
                    cycle_ancestor: None,
                    is_self_loop: true,
                });
            } else if check_cycle
                && let Some(&(_, anc_idx, anc_spent)) = dec_path.iter().find(|&&(ah, _, _)| ah == h)
            {
                *cycles_detected = cycles_detected.saturating_add(1);
                outcomes.push(ChanceOutcome {
                    prob,
                    sample_count: 1,
                    visits: 0,
                    state_hash: h,
                    child_decision: None,
                    cycle_ancestor: Some((anc_idx, anc_spent)),
                    is_self_loop: false,
                });
            } else {
                let oi = outcomes.len();
                fresh_map.push(oi);
                fresh_states.push(st);
                fresh_goals.push(goal.clone());
                outcomes.push(ChanceOutcome {
                    prob,
                    sample_count: 1,
                    visits: 0,
                    state_hash: h,
                    child_decision: None,
                    cycle_ancestor: None,
                    is_self_loop: false,
                });
            }
        }

        if !fresh_states.is_empty() {
            evaluator.eval_states_batch(&fresh_states, &fresh_goals, eval_buf);
            for ((st, ev), oi) in fresh_states
                .into_iter()
                .zip(eval_buf.iter().copied())
                .zip(fresh_map)
            {
                let cidx = decisions.len();
                decisions.push(DecisionNode::new(st, ev.value));
                outcomes[oi].child_decision = Some(cidx);
            }
        }

        let ch = ChanceNode {
            action_cost,
            spent_after_action,
            exact: true,
            visits: 0,
            q_value: 0.0,
            outcomes,
        };
        let init_q = recompute_chance_q(&ch, decisions, cfg);
        chances.push(ChanceNode { q_value: init_q, ..ch });
    } else {
        chances.push(ChanceNode {
            action_cost,
            spent_after_action,
            exact: false,
            visits: 0,
            q_value: -(action_cost as f64),
            outcomes: Vec::new(),
        });
    }

    ch_idx
}

/// Deterministic stratified selection proportional to exact outcome probabilities `p_i`.
fn select_exact_outcome(chance: &ChanceNode) -> usize {
    let next_n = (chance.visits + 1) as f32;
    let mut best_i = 0usize;
    let mut best_deficit = f32::NEG_INFINITY;
    for (i, o) in chance.outcomes.iter().enumerate() {
        let deficit = o.prob * next_n - o.visits as f32;
        if deficit > best_deficit {
            best_deficit = deficit;
            best_i = i;
        }
    }
    best_i
}

#[allow(clippy::too_many_arguments)]
fn select_or_widen_sampled_outcome<E: ChanceEnv, V: Evaluator<E>>(
    parent_dec: usize,
    ch_idx: usize,
    parent_state: &E,
    action: &E::Action,
    action_cost: f32,
    _spent_after_action: f32,
    goal: &E::Goal,
    evaluator: &V,
    cfg: &StochasticMctsConfig,
    dec_path: &[(u64, usize, f32)],
    rng: &mut SplitMix64,
    decisions: &mut Vec<DecisionNode<E>>,
    chances: &mut [ChanceNode],
    cycles_detected: &mut u32,
) -> Option<usize> {
    let n_vis = chances[ch_idx].visits;
    let max_k = ((cfg.pw_c * ((n_vis + 1) as f32).powf(cfg.pw_alpha)).ceil() as usize)
        .clamp(1, cfg.max_sampled_outcomes.max(1));

    if chances[ch_idx].outcomes.len() < max_k {
        let sampled = parent_state.sample_outcome(action, rng).ok()?;
        let h = sampled.state_hash();
        // Deduplicate by state_hash and maintain exact empirical frequency via `sample_count`.
        if let Some(pos) = chances[ch_idx]
            .outcomes
            .iter()
            .position(|o| o.state_hash == h)
        {
            chances[ch_idx].outcomes[pos].sample_count =
                chances[ch_idx].outcomes[pos].sample_count.saturating_add(1);
            return Some(pos);
        }

        let parent_hash = decisions[parent_dec].hash;
        let check_cycle = cfg.budget.is_none() || action_cost <= 0.0;
        let outcome = if check_cycle && h == parent_hash {
            *cycles_detected = cycles_detected.saturating_add(1);
            ChanceOutcome {
                prob: 0.0,
                sample_count: 1,
                visits: 0,
                state_hash: h,
                child_decision: None,
                cycle_ancestor: None,
                is_self_loop: true,
            }
        } else if check_cycle
            && let Some(&(_, anc_idx, anc_spent)) = dec_path.iter().find(|&&(ah, _, _)| ah == h)
        {
            *cycles_detected = cycles_detected.saturating_add(1);
            ChanceOutcome {
                prob: 0.0,
                sample_count: 1,
                visits: 0,
                state_hash: h,
                child_decision: None,
                cycle_ancestor: Some((anc_idx, anc_spent)),
                is_self_loop: false,
            }
        } else {
            let ev = eval_leaf(&sampled, goal, evaluator);
            let cidx = decisions.len();
            decisions.push(DecisionNode::new(sampled, ev));
            ChanceOutcome {
                prob: 0.0,
                sample_count: 1,
                visits: 0,
                state_hash: h,
                child_decision: Some(cidx),
                cycle_ancestor: None,
                is_self_loop: false,
            }
        };
        let idx = chances[ch_idx].outcomes.len();
        chances[ch_idx].outcomes.push(outcome);
        return Some(idx);
    }

    // Select existing sampled outcome proportional to empirical `sample_count` (stratified).
    let total_samples: f32 = chances[ch_idx]
        .outcomes
        .iter()
        .map(|o| o.sample_count as f32)
        .sum::<f32>()
        .max(1.0);
    let next_n = (n_vis + 1) as f32;
    let mut best_i = 0usize;
    let mut best_deficit = f32::NEG_INFINITY;
    for (i, o) in chances[ch_idx].outcomes.iter().enumerate() {
        let p_hat = o.sample_count as f32 / total_samples;
        let deficit = p_hat * next_n - o.visits as f32;
        if deficit > best_deficit {
            best_deficit = deficit;
            best_i = i;
        }
    }
    Some(best_i)
}

fn recompute_chance_q<E: ChanceEnv>(
    chance: &ChanceNode,
    decisions: &[DecisionNode<E>],
    cfg: &StochasticMctsConfig,
) -> f64 {
    if chance.outcomes.is_empty() {
        return -(chance.action_cost as f64);
    }
    let gamma = cfg.discount as f64;
    let cost = chance.action_cost as f64;
    let total_w: f64 = if chance.exact {
        chance.outcomes.iter().map(|o| o.prob as f64).sum()
    } else {
        chance.outcomes.iter().map(|o| o.sample_count as f64).sum()
    };
    if total_w <= 0.0 {
        return -cost;
    }

    let mut p_self = 0.0f64;
    let mut ev = 0.0f64;

    for o in &chance.outcomes {
        let w = if chance.exact {
            o.prob as f64 / total_w
        } else {
            o.sample_count as f64 / total_w
        };
        if o.is_self_loop {
            p_self += w;
        } else if let Some((anc_idx, anc_spent)) = o.cycle_ancestor {
            if chance.spent_after_action > anc_spent {
                ev += w * decisions[anc_idx].current_value();
            } else {
                ev += w * (cfg.zero_cost_cycle_penalty as f64);
            }
        } else if let Some(cidx) = o.child_decision {
            ev += w * decisions[cidx].current_value();
        }
    }

    if p_self > 0.0 {
        let denom = 1.0 - gamma * p_self;
        if denom > 1e-6 && cost > 0.0 && cfg.budget.is_none() {
            (-cost + gamma * ev) / denom
        } else {
            cfg.zero_cost_cycle_penalty as f64
        }
    } else {
        -cost + gamma * ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::{Env, EvalScore, TerminalMetrics};

    /// PoE-style stochastic crafting state machine with:
    /// - Direct self-loop (`ChaosSpam` on `Base`)
    /// - Multi-step stochastic cycle (`Base -> Alt -> MagicHit -> Regal -> Bricked -> Scour -> Base`)
    /// - Alternative cycle (`Bricked -> Annul -> {MagicHit, Bricked}`)
    /// - Terminal target (`TargetCraft`, value = `0.0`, so `V*(s) = -E[cost to finish]`).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum CraftState {
        Base = 0,
        MagicHit = 1,
        Bricked = 2,
        TargetCraft = 3,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum CraftAction {
        ChaosSpam, // Base: cost 2.0 -> 10% Target, 90% Base (exact E[cost] = 20.0)
        AltHit,    // Base: cost 7.0 -> 100% MagicHit
        Regal,     // MagicHit: cost 2.0 -> 40% Target, 60% Bricked
        Scour,     // Bricked: cost 1.0 -> 100% Base
        Annul,     // Bricked: cost 2.0 -> 50% MagicHit, 50% Bricked
        ZeroLoop,  // Base: cost 0.0 -> 100% Base (unproductive zero-cost loop!)
    }

    #[derive(Clone)]
    struct PoeCraftEnv {
        st: CraftState,
        annul_cost: f32,
        alt_cost: f32,
        include_zero_loop: bool,
    }

    impl Env for PoeCraftEnv {
        type Action = CraftAction;
        type Goal = ();

        fn legal_actions(&self) -> Vec<CraftAction> {
            match self.st {
                CraftState::Base => {
                    let mut v = vec![CraftAction::ChaosSpam, CraftAction::AltHit];
                    if self.include_zero_loop {
                        v.push(CraftAction::ZeroLoop);
                    }
                    v
                }
                CraftState::MagicHit => vec![CraftAction::Regal],
                CraftState::Bricked => vec![CraftAction::Scour, CraftAction::Annul],
                CraftState::TargetCraft => Vec::new(),
            }
        }

        fn apply(&mut self, action: &CraftAction) -> Result<(), &'static str> {
            match (self.st, *action) {
                (CraftState::Base, CraftAction::AltHit) => self.st = CraftState::MagicHit,
                (CraftState::Bricked, CraftAction::Scour) => self.st = CraftState::Base,
                _ => {}
            }
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.st == CraftState::TargetCraft
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics {
                value: 0.0,
                score: 100.0,
                is_win: true,
                ..Default::default()
            }
        }

        fn state_hash(&self) -> u64 {
            (self.st as u64) + 1
        }

        fn default_goal(&self) {}
    }

    impl ChanceEnv for PoeCraftEnv {
        fn action_cost(&self, action: &CraftAction) -> f32 {
            match *action {
                CraftAction::ChaosSpam => 2.0,
                CraftAction::AltHit => self.alt_cost,
                CraftAction::Regal => 2.0,
                CraftAction::Scour => 1.0,
                CraftAction::Annul => self.annul_cost,
                CraftAction::ZeroLoop => 0.0,
            }
        }

        fn enumerate_outcomes(&self, action: &CraftAction) -> Option<Vec<(Self, f32)>> {
            let mk = |st| Self { st, ..self.clone() };
            let out = match (self.st, *action) {
                (CraftState::Base, CraftAction::ChaosSpam) => {
                    vec![(mk(CraftState::TargetCraft), 0.10), (mk(CraftState::Base), 0.90)]
                }
                (CraftState::Base, CraftAction::AltHit) => vec![(mk(CraftState::MagicHit), 1.0)],
                (CraftState::Base, CraftAction::ZeroLoop) => vec![(mk(CraftState::Base), 1.0)],
                (CraftState::MagicHit, CraftAction::Regal) => {
                    vec![(mk(CraftState::TargetCraft), 0.40), (mk(CraftState::Bricked), 0.60)]
                }
                (CraftState::Bricked, CraftAction::Scour) => vec![(mk(CraftState::Base), 1.0)],
                (CraftState::Bricked, CraftAction::Annul) => {
                    vec![(mk(CraftState::MagicHit), 0.50), (mk(CraftState::Bricked), 0.50)]
                }
                _ => return None,
            };
            Some(out)
        }
    }

    /// Uniform/zero heuristic evaluator (proves MCTS recovers exact SSP cost purely from search!).
    struct ZeroEval;
    impl Evaluator<PoeCraftEnv> for ZeroEval {
        fn eval_state(&self, state: &PoeCraftEnv, _goal: &()) -> EvalScore {
            if state.is_terminal() {
                EvalScore::scalar(0.0)
            } else {
                EvalScore::scalar(-5.0)
            }
        }
        fn prior_actions(&self, _s: &PoeCraftEnv, actions: &[CraftAction], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            out.resize(actions.len(), 0.0);
        }
    }

    /// Exact Dynamic Programming / Value Iteration SSP expected-cost oracle.
    fn exact_ssp_oracle(env: &PoeCraftEnv) -> ([f64; 4], [Option<CraftAction>; 4]) {
        let mut v = [0.0f64; 4];
        let mut best_a = [None; 4];
        let states = [
            CraftState::Base,
            CraftState::MagicHit,
            CraftState::Bricked,
            CraftState::TargetCraft,
        ];
        for _ in 0..5000 {
            let mut max_diff = 0.0f64;
            for &st in &states {
                if st == CraftState::TargetCraft {
                    v[st as usize] = 0.0;
                    continue;
                }
                let s = PoeCraftEnv { st, ..env.clone() };
                let mut best_q = f64::NEG_INFINITY;
                let mut chosen = None;
                for a in s.legal_actions() {
                    if a == CraftAction::ZeroLoop {
                        continue; // zero-cost non-terminating loop is never optimal in SSP
                    }
                    let cost = s.action_cost(&a) as f64;
                    let outs = s.enumerate_outcomes(&a).unwrap();
                    let q = -cost
                        + outs
                            .iter()
                            .map(|(ns, p)| (*p as f64) * v[ns.st as usize])
                            .sum::<f64>();
                    if q > best_q {
                        best_q = q;
                        chosen = Some(a);
                    }
                }
                max_diff = max_diff.max((best_q - v[st as usize]).abs());
                v[st as usize] = best_q;
                best_a[st as usize] = chosen;
            }
            if max_diff < 1e-11 {
                break;
            }
        }
        (v, best_a)
    }

    #[test]
    fn poe_crafting_stochastic_mcts_matches_exact_ssp_dp_oracle() {
        // Regime 1: alt_cost=3, annul_cost=4 => Alt -> Regal -> Scour cycle optimal (-14.0 vs Chaos -20.0).
        let env_scour = PoeCraftEnv {
            st: CraftState::Base,
            alt_cost: 3.0,
            annul_cost: 4.0,
            include_zero_loop: true,
        };
        let (v_oracle1, a_oracle1) = exact_ssp_oracle(&env_scour);
        assert_eq!(a_oracle1[CraftState::Base as usize], Some(CraftAction::AltHit));
        assert!((v_oracle1[CraftState::Base as usize] - (-14.0)).abs() < 1e-6);

        let cfg = StochasticMctsConfig {
            simulations: 600,
            c_puct: 1.5,
            rng_seed: 42,
            ..Default::default()
        };
        let res1 = StochasticMcts::search(&env_scour, &(), &ZeroEval, &cfg);
        assert_eq!(res1.best_action, a_oracle1[CraftState::Base as usize]);
        assert!(
            (res1.best_value as f64 - v_oracle1[CraftState::Base as usize]).abs() < 0.05,
            "MCTS={} vs SSP oracle={}",
            res1.best_value,
            v_oracle1[CraftState::Base as usize]
        );
        // Zero-cost loop must be penalized, Chaos must match -20.0 exactly.
        let chaos_q = res1
            .root_stats
            .iter()
            .find(|s| s.action == CraftAction::ChaosSpam)
            .unwrap()
            .q_value;
        assert!((chaos_q - (-20.0)).abs() < 1e-4, "chaos_q={chaos_q}");
        let zloop_q = res1
            .root_stats
            .iter()
            .find(|s| s.action == CraftAction::ZeroLoop)
            .unwrap()
            .q_value;
        assert!(zloop_q <= -500.0, "zero-cost loop must be penalized, got {zloop_q}");
        assert!(res1.cycles_detected > 0);

        // Regime 2: alt_cost=7, annul_cost=2 => Alt -> Regal -> Annul optimal (-18.0 vs Chaos -20.0 vs Scour -24.0).
        let env_annul = PoeCraftEnv {
            st: CraftState::Base,
            alt_cost: 7.0,
            annul_cost: 2.0,
            include_zero_loop: false,
        };
        let (v_oracle2, a_oracle2) = exact_ssp_oracle(&env_annul);
        assert_eq!(a_oracle2[CraftState::Base as usize], Some(CraftAction::AltHit));
        assert!((v_oracle2[CraftState::Base as usize] - (-18.0)).abs() < 1e-6);

        let res2 = StochasticMcts::search(&env_annul, &(), &ZeroEval, &cfg);
        assert_eq!(res2.best_action, a_oracle2[CraftState::Base as usize]);
        assert!(
            (res2.best_value as f64 - v_oracle2[CraftState::Base as usize]).abs() < 0.05,
            "MCTS={} vs SSP oracle={}",
            res2.best_value,
            v_oracle2[CraftState::Base as usize]
        );

        // Regime 3: alt_cost=12, annul_cost=4 => ChaosSpam (-20.0) beats Alt route (-29.0).
        let env_chaos = PoeCraftEnv {
            st: CraftState::Base,
            alt_cost: 12.0,
            annul_cost: 4.0,
            include_zero_loop: false,
        };
        let (v_oracle3, a_oracle3) = exact_ssp_oracle(&env_chaos);
        assert_eq!(a_oracle3[CraftState::Base as usize], Some(CraftAction::ChaosSpam));
        let res3 = StochasticMcts::search(&env_chaos, &(), &ZeroEval, &cfg);
        assert_eq!(res3.best_action, Some(CraftAction::ChaosSpam));
        assert!((res3.best_value as f64 - v_oracle3[CraftState::Base as usize]).abs() < 1e-4);

        // Budget constraint: budget = 5.0 forbids AltHit (cost 7.0), leaving only ChaosSpam (cost 2.0).
        let budget_cfg = StochasticMctsConfig {
            simulations: 128,
            budget: Some(5.0),
            ..cfg
        };
        let res_b = StochasticMcts::search(&env_annul, &(), &ZeroEval, &budget_cfg);
        assert_eq!(res_b.best_action, Some(CraftAction::ChaosSpam));
        assert!(res_b.budget_pruned > 0);
    }

    /// Huge-outcome-space environment returning `enumerate_outcomes -> None` to verify
    /// progressive widening via `sample_outcome`.
    #[derive(Clone)]
    struct SampledBanditEnv {
        done: bool,
        reward: f32,
        id: u64,
    }

    impl Env for SampledBanditEnv {
        type Action = u8; // 0 = bad arm (E=2.0), 1 = good arm (E=8.0)
        type Goal = ();
        fn legal_actions(&self) -> Vec<u8> {
            if self.done { Vec::new() } else { vec![0, 1] }
        }
        fn apply(&mut self, _a: &u8) -> Result<(), &'static str> {
            self.done = true;
            Ok(())
        }
        fn is_terminal(&self) -> bool {
            self.done
        }
        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics {
                value: self.reward,
                ..Default::default()
            }
        }
        fn state_hash(&self) -> u64 {
            self.id
        }
        fn default_goal(&self) {}
    }

    impl ChanceEnv for SampledBanditEnv {
        fn enumerate_outcomes(&self, _action: &u8) -> Option<Vec<(Self, f32)>> {
            None // Force sampled progressive widening path
        }
        fn action_cost(&self, action: &u8) -> f32 {
            if *action == 0 { 1.0 } else { 2.0 }
        }
        fn sample_outcome(&self, action: &u8, rng: &mut SplitMix64) -> Result<Self, &'static str> {
            // Arm 0: net EV = 3.0 - 1.0 = 2.0; Arm 1: net EV = 10.0 - 2.0 = 8.0.
            let bucket = rng.gen_range_usize(10) as u64;
            let base = if *action == 0 { 3.0 } else { 10.0 };
            let noise = (bucket as f32 - 4.5) * 0.4;
            Ok(Self {
                done: true,
                reward: base + noise,
                id: 100 + (*action as u64) * 32 + bucket,
            })
        }
    }

    struct BanditEval;
    impl Evaluator<SampledBanditEnv> for BanditEval {
        fn eval_state(&self, s: &SampledBanditEnv, _g: &()) -> EvalScore {
            EvalScore::scalar(if s.done { s.reward } else { 0.0 })
        }
        fn prior_actions(&self, _s: &SampledBanditEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            out.resize(a.len(), 0.0);
        }
    }

    #[test]
    fn sampled_widening_mcts_identifies_higher_ev_arm_deterministically() {
        let root = SampledBanditEnv {
            done: false,
            reward: 0.0,
            id: 1,
        };
        let cfg = StochasticMctsConfig {
            simulations: 256,
            rng_seed: 99,
            ..Default::default()
        };
        let r1 = StochasticMcts::search(&root, &(), &BanditEval, &cfg);
        let r2 = StochasticMcts::search(&root, &(), &BanditEval, &cfg);
        assert_eq!(r1.best_action, Some(1));
        assert_eq!(r1.best_action, r2.best_action);
        assert!((r1.best_value - r2.best_value).abs() < 1e-6);
        assert!(r1.root_stats.iter().all(|s| !s.exact_chance));
        assert!((r1.best_value - 8.0).abs() < 1.5, "got {}", r1.best_value);
    }
}
