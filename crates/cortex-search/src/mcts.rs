//! Stochastic PUCT/MCTS (`decision -> chance -> decision`) for zero-alloc `ChanceEnv` domains
//! (e.g. PoE crafting graphs, stochastic shortest path, dice/card tactics).
//!
//! Uses flat SoA reusable arenas (`MctsArena<E>`) for 0 steady-state heap allocations:
//! - Contiguous `states`, `decisions`, `edges`, `chance_nodes`, `chance_outcomes` indexed by `NodeId`.
//! - Exact `f64` probability-weighted Bellman backup on `OutcomeMode::Exact`.
//! - Draw-on-every-visit progressive widening with an aggregate tail bucket (`tail_visits`,
//!   `tail_value_sum`) on `OutcomeMode::Sampled` so rare catastrophic outcomes are never dropped.
//! - Explicit per-action cost, optional path budget enforcement, and cycle handling.

use cortex_env::{ChanceEnv, EvalScore, Evaluator, OutcomeMode};

/// Compact arena index for decision nodes, chance nodes, and outcome slots.
pub type NodeId = u32;
/// Sentinel representing an absent arena index.
pub const NONE_ID: NodeId = u32::MAX;

/// Contiguous slice of decision edges inside `MctsArena::edges`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EdgeRange {
    pub start: u32,
    pub len: u32,
}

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
    /// Upper cap on distinct tracked outcomes per sampled chance node; overflow goes to tail bucket.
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
    pub tail_hits: u32,
}

impl<E: ChanceEnv> Default for StochasticSearchResult<E> {
    fn default() -> Self {
        Self {
            best_action: None,
            best_value: 0.0,
            root_stats: Vec::new(),
            simulations_run: 0,
            decision_nodes: 0,
            chance_nodes: 0,
            cycles_detected: 0,
            budget_pruned: 0,
            tail_hits: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct DecisionSlot {
    hash: u64,
    is_terminal: bool,
    expanded: bool,
    all_exact: bool,
    eval_value: f32,
    visits: u32,
    value_sum: f64,
    bellman_value: f64,
    min_q: f64,
    max_q: f64,
    child_visits: u32,
    edges: EdgeRange,
}

const _: () = assert!(core::mem::size_of::<DecisionSlot>() <= 64);

impl DecisionSlot {
    #[inline]
    fn new(hash: u64, is_terminal: bool, eval_value: f32) -> Self {
        Self {
            hash,
            is_terminal,
            expanded: false,
            all_exact: true,
            eval_value,
            visits: 0,
            value_sum: 0.0,
            bellman_value: eval_value as f64,
            min_q: f64::INFINITY,
            max_q: f64::NEG_INFINITY,
            child_visits: 0,
            edges: EdgeRange::default(),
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

struct EdgeSlot<A> {
    action: A,
    prior: f32,
    cost: f32,
    chance_child: NodeId,
}

#[derive(Clone, Copy)]
struct ChanceNodeSlot {
    action_cost: f32,
    spent_after_action: f32,
    exact: bool,
    visits: u32,
    q_value: f64,
    /// Cached `1.0 / sum(o.prob as f64)` for `OutcomeMode::Exact` (`0.0` if zero mass or sampled).
    inv_mass: f64,
    first_outcome: NodeId,
    last_outcome: NodeId,
    outcome_count: u32,
    // Aggregate tail bucket for Sampled outcomes drawn once `outcome_count >= max_k`.
    tail_visits: u32,
    tail_self_loops: u32,
    tail_value_sum: f64,
}

const _: () = assert!(core::mem::size_of::<ChanceNodeSlot>() <= 64);

#[derive(Clone, Copy)]
struct ChanceOutcomeSlot<O> {
    outcome: O,
    prob: f32,
    sample_count: u32,
    visits: u32,
    child_decision: NodeId,
    cycle_ancestor: NodeId,
    cycle_ancestor_spent: f32,
    is_self_loop: bool,
    next_outcome: NodeId,
}

/// Reusable flat SoA arena for zero-allocation steady-state `StochasticMcts` and `GumbelSearch`.
pub struct MctsArena<E: ChanceEnv> {
    states: Vec<E>,
    num_states: usize,
    decisions: Vec<DecisionSlot>,
    edges: Vec<EdgeSlot<E::Action>>,
    chance_nodes: Vec<ChanceNodeSlot>,
    chance_outcomes: Vec<ChanceOutcomeSlot<E::Outcome>>,
    scratch_actions: Vec<E::Action>,
    scratch_outcomes: Vec<(E::Outcome, f32)>,
    scratch_priors: Vec<f32>,
    scratch_evals: Vec<EvalScore>,
    scratch_path: Vec<(u64, NodeId, f32)>,
    scratch_trace: Vec<(NodeId, u32, NodeId, NodeId)>,
    scratch_fresh_outcomes: Vec<(NodeId, u64)>,
}

impl<E: ChanceEnv> Default for MctsArena<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: ChanceEnv> MctsArena<E> {
    pub fn new() -> Self {
        Self {
            states: Vec::new(),
            num_states: 0,
            decisions: Vec::new(),
            edges: Vec::new(),
            chance_nodes: Vec::new(),
            chance_outcomes: Vec::new(),
            scratch_actions: Vec::new(),
            scratch_outcomes: Vec::new(),
            scratch_priors: Vec::new(),
            scratch_evals: Vec::new(),
            scratch_path: Vec::new(),
            scratch_trace: Vec::new(),
            scratch_fresh_outcomes: Vec::new(),
        }
    }

    pub fn with_capacity(decisions: usize, edges: usize, chances: usize, outcomes: usize) -> Self {
        Self {
            states: Vec::with_capacity(decisions),
            num_states: 0,
            decisions: Vec::with_capacity(decisions),
            edges: Vec::with_capacity(edges),
            chance_nodes: Vec::with_capacity(chances),
            chance_outcomes: Vec::with_capacity(outcomes),
            scratch_actions: Vec::with_capacity(32),
            scratch_outcomes: Vec::with_capacity(32),
            scratch_priors: Vec::with_capacity(32),
            scratch_evals: Vec::with_capacity(32),
            scratch_path: Vec::with_capacity(64),
            scratch_trace: Vec::with_capacity(64),
            scratch_fresh_outcomes: Vec::with_capacity(32),
        }
    }

    /// Resets all active tree lengths to zero while keeping all heap allocations intact.
    pub fn clear(&mut self) {
        self.num_states = 0;
        self.decisions.clear();
        self.edges.clear();
        self.chance_nodes.clear();
        self.chance_outcomes.clear();
        self.scratch_actions.clear();
        self.scratch_outcomes.clear();
        self.scratch_priors.clear();
        self.scratch_evals.clear();
        self.scratch_path.clear();
        self.scratch_trace.clear();
        self.scratch_fresh_outcomes.clear();
    }

    #[inline]
    pub fn decision_count(&self) -> usize {
        self.decisions.len()
    }

    #[inline]
    pub fn chance_count(&self) -> usize {
        self.chance_nodes.len()
    }

    #[inline]
    fn alloc_state_from_ref(&mut self, src: &E) -> usize {
        let id = self.num_states;
        self.num_states += 1;
        if id < self.states.len() {
            self.states[id].clone_from(src);
        } else {
            self.states.push(src.clone());
        }
        id
    }

    #[inline]
    fn alloc_state_clone_from(&mut self, src_idx: usize) -> usize {
        let id = self.num_states;
        self.num_states += 1;
        if id < self.states.len() {
            debug_assert!(src_idx < id);
            let (left, right) = self.states.split_at_mut(id);
            right[0].clone_from(&left[src_idx]);
        } else {
            let cloned = self.states[src_idx].clone();
            self.states.push(cloned);
        }
        id
    }

    #[inline]
    fn push_outcome_slot(&mut self, ch_id: NodeId, slot: ChanceOutcomeSlot<E::Outcome>) -> NodeId {
        let oi = self.chance_outcomes.len() as NodeId;
        self.chance_outcomes.push(slot);
        let ch = &mut self.chance_nodes[ch_id as usize];
        if ch.first_outcome == NONE_ID {
            ch.first_outcome = oi;
        } else {
            self.chance_outcomes[ch.last_outcome as usize].next_outcome = oi;
        }
        ch.last_outcome = oi;
        ch.outcome_count = ch.outcome_count.saturating_add(1);
        oi
    }

    /// Initializes the arena with `root_state`, expands root actions, and returns
    /// `(root_eval, root_edge_count)`. Raw root logits remain in `self.scratch_priors[..k]`.
    pub(crate) fn init_root<V: Evaluator<E>>(
        &mut self,
        root_state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
        budget_pruned: &mut u32,
    ) -> (f32, usize) {
        self.clear();
        let root_eval = eval_leaf(root_state, goal, evaluator);
        let sid = self.alloc_state_from_ref(root_state);
        debug_assert_eq!(sid, 0);
        self.decisions.push(DecisionSlot::new(
            root_state.state_hash(),
            root_state.is_terminal(),
            root_eval,
        ));
        if root_state.is_terminal() {
            return (root_eval, 0);
        }
        self.expand_decision(0, 0.0, goal, evaluator, cfg, budget_pruned);
        (root_eval, self.decisions[0].edges.len as usize)
    }

    #[inline]
    pub(crate) fn root_edge_count(&self) -> usize {
        self.decisions.first().map_or(0, |d| d.edges.len as usize)
    }

    #[inline]
    pub(crate) fn root_action(&self, edge_offset: usize) -> &E::Action {
        let start = self.decisions[0].edges.start as usize;
        &self.edges[start + edge_offset].action
    }

    #[inline]
    pub(crate) fn root_raw_priors(&self) -> &[f32] {
        let k = self.root_edge_count();
        &self.scratch_priors[..k.min(self.scratch_priors.len())]
    }

    #[inline]
    pub(crate) fn root_edge_q(&self, edge_offset: usize) -> f32 {
        let start = self.decisions[0].edges.start as usize;
        let edge = &self.edges[start + edge_offset];
        if edge.chance_child != NONE_ID {
            self.chance_nodes[edge.chance_child as usize].q_value as f32
        } else {
            self.decisions[0].eval_value - edge.cost
        }
    }

    fn expand_decision<V: Evaluator<E>>(
        &mut self,
        dec_id: NodeId,
        spent: f32,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
        budget_pruned: &mut u32,
    ) {
        let d_idx = dec_id as usize;
        self.states[d_idx].legal_actions_into(&mut self.scratch_actions);

        // Filter unaffordable actions in place without extra Vec allocation.
        if let Some(budget) = cfg.budget {
            let state_ref = &self.states[d_idx];
            let mut write = 0usize;
            for read in 0..self.scratch_actions.len() {
                let cost = state_ref.action_cost(&self.scratch_actions[read]);
                if spent + cost > budget + 1e-6 {
                    *budget_pruned = budget_pruned.saturating_add(1);
                } else {
                    if write != read {
                        self.scratch_actions.swap(write, read);
                    }
                    write += 1;
                }
            }
            self.scratch_actions.truncate(write);
        }

        let start = self.edges.len() as u32;
        let n = self.scratch_actions.len();
        if n > 0 {
            evaluator.prior_actions(
                &self.states[d_idx],
                &self.scratch_actions,
                goal,
                &mut self.scratch_priors,
            );
            let tau = cfg.prior_temp.max(1e-4);
            let mut max_p = f32::NEG_INFINITY;
            for i in 0..n {
                let raw = self.scratch_priors.get(i).copied().unwrap_or(0.0);
                if raw > max_p {
                    max_p = raw;
                }
            }
            let mut sum = 0.0f32;
            for i in 0..n {
                let raw = self.scratch_priors.get(i).copied().unwrap_or(0.0);
                let w = ((raw - max_p) / tau).exp();
                let cost = self.states[d_idx].action_cost(&self.scratch_actions[i]);
                let action = self.scratch_actions[i].clone();
                self.edges.push(EdgeSlot {
                    action,
                    prior: w,
                    cost,
                    chance_child: NONE_ID,
                });
                sum += w;
            }
            let edge_slice = &mut self.edges[start as usize..start as usize + n];
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for e in edge_slice {
                    e.prior *= inv;
                }
            } else {
                let u = 1.0 / n as f32;
                for e in edge_slice {
                    e.prior = u;
                }
            }
        }

        let dec = &mut self.decisions[d_idx];
        dec.edges = EdgeRange {
            start,
            len: n as u32,
        };
        dec.expanded = true;
    }

    fn select_puct_edge(&self, dec_id: NodeId, c_puct: f32) -> u32 {
        let dec = &self.decisions[dec_id as usize];
        let range = dec.edges;
        let start = range.start as usize;
        let len = range.len as usize;
        let min_q = dec.min_q;
        let max_q = dec.max_q;
        let total_n = dec.child_visits;

        let sqrt_n = ((total_n.max(1)) as f64).sqrt();
        let q_span = (max_q - min_q).max(1e-5);
        let has_span = max_q.is_finite() && min_q.is_finite() && (max_q - min_q) > 1e-6;

        let mut best_edge = range.start;
        let mut best_score = f64::NEG_INFINITY;

        for offset in 0..len {
            let e = &self.edges[start + offset];
            let (n_a, q_norm) = if e.chance_child != NONE_ID {
                let ch = &self.chance_nodes[e.chance_child as usize];
                if ch.visits > 0 {
                    let norm = if has_span {
                        (ch.q_value - min_q) / q_span
                    } else {
                        0.5
                    };
                    (ch.visits, norm)
                } else {
                    (0, 1.0)
                }
            } else {
                // First-play urgency: probe each unvisited action once cleanly.
                (0, 1.0)
            };
            let u = (c_puct as f64) * (e.prior as f64) * sqrt_n / (1.0 + n_a as f64);
            let score = q_norm + u;
            if score > best_score {
                best_score = score;
                best_edge = range.start + offset as u32;
            }
        }
        best_edge
    }

    #[allow(clippy::too_many_arguments)]
    fn create_chance_node<V: Evaluator<E>>(
        &mut self,
        parent_dec: NodeId,
        edge_idx: u32,
        action_cost: f32,
        spent_after_action: f32,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
        cycles_detected: &mut u32,
    ) -> NodeId {
        let parent_hash = self.decisions[parent_dec as usize].hash;
        let ch_id = self.chance_nodes.len() as NodeId;

        self.scratch_outcomes.clear();
        let mode = self.states[parent_dec as usize]
            .outcomes_into(&self.edges[edge_idx as usize].action, &mut self.scratch_outcomes);

        if mode == OutcomeMode::Exact {
            self.chance_nodes.push(ChanceNodeSlot {
                action_cost,
                spent_after_action,
                exact: true,
                visits: 0,
                q_value: -(action_cost as f64),
                inv_mass: 0.0,
                first_outcome: NONE_ID,
                last_outcome: NONE_ID,
                outcome_count: 0,
                tail_visits: 0,
                tail_self_loops: 0,
                tail_value_sum: 0.0,
            });

            let total_p: f32 = self
                .scratch_outcomes
                .iter()
                .map(|(_, p)| p.max(0.0))
                .sum();
            let inv_p = if total_p > 0.0 { 1.0 / total_p } else { 0.0 };

            let batch_start = self.num_states;
            self.scratch_fresh_outcomes.clear();
            let num_raw = self.scratch_outcomes.len();
            let check_cycle = cfg.budget.is_none() || action_cost <= 0.0;
            let mut exact_mass = 0.0f64;

            for i in 0..num_raw {
                let (outcome, p_raw) = self.scratch_outcomes[i];
                let prob = p_raw.max(0.0) * inv_p;
                if prob <= 0.0 {
                    continue;
                }
                exact_mass += prob as f64;

                let sid = self.alloc_state_clone_from(parent_dec as usize);
                self.states[sid].apply_outcome(&self.edges[edge_idx as usize].action, outcome);
                let h = self.states[sid].state_hash();

                if check_cycle && h == parent_hash {
                    self.num_states -= 1;
                    *cycles_detected = cycles_detected.saturating_add(1);
                    self.push_outcome_slot(
                        ch_id,
                        ChanceOutcomeSlot {
                            outcome,
                            prob,
                            sample_count: 1,
                            visits: 0,
                            child_decision: NONE_ID,
                            cycle_ancestor: NONE_ID,
                            cycle_ancestor_spent: 0.0,
                            is_self_loop: true,
                            next_outcome: NONE_ID,
                        },
                    );
                } else if check_cycle
                    && let Some(&(_, anc_id, anc_spent)) =
                        self.scratch_path.iter().find(|&&(ah, _, _)| ah == h)
                {
                    self.num_states -= 1;
                    *cycles_detected = cycles_detected.saturating_add(1);
                    self.push_outcome_slot(
                        ch_id,
                        ChanceOutcomeSlot {
                            outcome,
                            prob,
                            sample_count: 1,
                            visits: 0,
                            child_decision: NONE_ID,
                            cycle_ancestor: anc_id,
                            cycle_ancestor_spent: anc_spent,
                            is_self_loop: false,
                            next_outcome: NONE_ID,
                        },
                    );
                } else {
                    let oi = self.push_outcome_slot(
                        ch_id,
                        ChanceOutcomeSlot {
                            outcome,
                            prob,
                            sample_count: 1,
                            visits: 0,
                            child_decision: NONE_ID,
                            cycle_ancestor: NONE_ID,
                            cycle_ancestor_spent: 0.0,
                            is_self_loop: false,
                            next_outcome: NONE_ID,
                        },
                    );
                    self.scratch_fresh_outcomes.push((oi, h));
                }
            }

            #[cfg(debug_assertions)]
            {
                let ch_dbg = &self.chance_nodes[ch_id as usize];
                if ch_dbg.outcome_count == 0 {
                    debug_assert_eq!(ch_dbg.first_outcome, NONE_ID);
                    debug_assert_eq!(ch_dbg.last_outcome, NONE_ID);
                } else {
                    let first = ch_dbg.first_outcome as usize;
                    let count = ch_dbg.outcome_count as usize;
                    debug_assert_ne!(ch_dbg.first_outcome, NONE_ID);
                    debug_assert_eq!(first + count, self.chance_outcomes.len());
                    debug_assert_eq!(ch_dbg.last_outcome as usize, first + count - 1);
                    for (offset, slot) in self.chance_outcomes[first..(first + count)]
                        .iter()
                        .enumerate()
                    {
                        let idx = first + offset;
                        let expected_next = if idx + 1 < first + count {
                            (idx + 1) as NodeId
                        } else {
                            NONE_ID
                        };
                        debug_assert_eq!(slot.next_outcome, expected_next);
                    }
                }
            }

            self.chance_nodes[ch_id as usize].inv_mass = if exact_mass > 0.0 {
                1.0 / exact_mass
            } else {
                0.0
            };

            let batch_end = self.num_states;
            let batch_len = batch_end - batch_start;
            if batch_len > 0 {
                evaluator.eval_states_shared_goal(
                    &self.states[batch_start..batch_end],
                    goal,
                    &mut self.scratch_evals,
                );
                debug_assert_eq!(self.scratch_fresh_outcomes.len(), batch_len);
                for k in 0..batch_len {
                    let sid = batch_start + k;
                    let (oi, h) = self.scratch_fresh_outcomes[k];
                    let ev = self.scratch_evals[k].value;
                    let dec_id = self.decisions.len() as NodeId;
                    debug_assert_eq!(dec_id as usize, sid);
                    let is_term = self.states[sid].is_terminal();
                    self.decisions.push(DecisionSlot::new(h, is_term, ev));
                    self.chance_outcomes[oi as usize].child_decision = dec_id;
                }
            }

            let init_q = self.recompute_exact_chance_q(ch_id, cfg);
            self.chance_nodes[ch_id as usize].q_value = init_q;
        } else {
            self.chance_nodes.push(ChanceNodeSlot {
                action_cost,
                spent_after_action,
                exact: false,
                visits: 0,
                q_value: -(action_cost as f64),
                inv_mass: 0.0,
                first_outcome: NONE_ID,
                last_outcome: NONE_ID,
                outcome_count: 0,
                tail_visits: 0,
                tail_self_loops: 0,
                tail_value_sum: 0.0,
            });
        }

        ch_id
    }

    /// Deterministic stratified selection proportional to exact outcome probabilities `p_i`.
    fn select_exact_outcome(&self, ch_id: NodeId) -> NodeId {
        let ch = &self.chance_nodes[ch_id as usize];
        debug_assert!(ch.exact);
        if ch.outcome_count == 0 || ch.first_outcome == NONE_ID {
            return NONE_ID;
        }
        let start = ch.first_outcome as usize;
        let end = start + ch.outcome_count as usize;
        let outcomes = &self.chance_outcomes[start..end];
        let next_n = (ch.visits + 1) as f32;
        let mut best_offset = 0usize;
        let mut best_deficit = f32::NEG_INFINITY;
        for (offset, o) in outcomes.iter().enumerate() {
            let deficit = o.prob * next_n - o.visits as f32;
            if deficit > best_deficit {
                best_deficit = deficit;
                best_offset = offset;
            }
        }
        ch.first_outcome + best_offset as NodeId
    }

    /// Draw-on-every-visit sampled chance step:
    /// - Always draws a fresh outcome via `sample_outcome` (never freezes sampling at `max_k`).
    /// - If already tracked, increments `sample_count` and traverses it.
    /// - If untracked and `outcome_count < max_k`, allocates a new tracked child outcome.
    /// - If untracked and `outcome_count >= max_k`, evaluates and folds into the aggregate tail
    ///   bucket (`tail_visits`, `tail_value_sum`) so rare catastrophic outcomes are never dropped.
    #[allow(clippy::too_many_arguments)]
    fn step_sampled_outcome<V: Evaluator<E>>(
        &mut self,
        parent_dec: NodeId,
        edge_idx: u32,
        ch_id: NodeId,
        action_cost: f32,
        next_spent: f32,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
        rng_state: &mut u64,
        cycles_detected: &mut u32,
        tail_hits: &mut u32,
    ) -> NodeId {
        let sampled = self.states[parent_dec as usize]
            .sample_outcome(&self.edges[edge_idx as usize].action, rng_state);

        // 1. Check if `sampled` is already tracked on this chance node.
        let mut oi = self.chance_nodes[ch_id as usize].first_outcome;
        while oi != NONE_ID {
            let slot = &mut self.chance_outcomes[oi as usize];
            if slot.outcome == sampled {
                slot.sample_count = slot.sample_count.saturating_add(1);
                return oi;
            }
            oi = slot.next_outcome;
        }

        let n_vis = self.chance_nodes[ch_id as usize].visits;
        let max_k = ((cfg.pw_c * ((n_vis + 1) as f32).powf(cfg.pw_alpha)).ceil() as usize)
            .clamp(1, cfg.max_sampled_outcomes.max(1));
        let tracked = self.chance_nodes[ch_id as usize].outcome_count as usize;
        let parent_hash = self.decisions[parent_dec as usize].hash;
        let check_cycle = cfg.budget.is_none() || action_cost <= 0.0;

        // 2. If below progressive-widening cap, create a new tracked child outcome.
        if tracked < max_k {
            let sid = self.alloc_state_clone_from(parent_dec as usize);
            self.states[sid].apply_outcome(&self.edges[edge_idx as usize].action, sampled);
            let h = self.states[sid].state_hash();

            let slot = if check_cycle && h == parent_hash {
                self.num_states -= 1;
                *cycles_detected = cycles_detected.saturating_add(1);
                ChanceOutcomeSlot {
                    outcome: sampled,
                    prob: 0.0,
                    sample_count: 1,
                    visits: 0,
                    child_decision: NONE_ID,
                    cycle_ancestor: NONE_ID,
                    cycle_ancestor_spent: 0.0,
                    is_self_loop: true,
                    next_outcome: NONE_ID,
                }
            } else if check_cycle
                && let Some(&(_, anc_id, anc_spent)) =
                    self.scratch_path.iter().find(|&&(ah, _, _)| ah == h)
            {
                self.num_states -= 1;
                *cycles_detected = cycles_detected.saturating_add(1);
                ChanceOutcomeSlot {
                    outcome: sampled,
                    prob: 0.0,
                    sample_count: 1,
                    visits: 0,
                    child_decision: NONE_ID,
                    cycle_ancestor: anc_id,
                    cycle_ancestor_spent: anc_spent,
                    is_self_loop: false,
                    next_outcome: NONE_ID,
                }
            } else {
                let ev = eval_leaf(&self.states[sid], goal, evaluator);
                let dec_id = self.decisions.len() as NodeId;
                debug_assert_eq!(dec_id as usize, sid);
                let is_term = self.states[sid].is_terminal();
                self.decisions.push(DecisionSlot::new(h, is_term, ev));
                ChanceOutcomeSlot {
                    outcome: sampled,
                    prob: 0.0,
                    sample_count: 1,
                    visits: 0,
                    child_decision: dec_id,
                    cycle_ancestor: NONE_ID,
                    cycle_ancestor_spent: 0.0,
                    is_self_loop: false,
                    next_outcome: NONE_ID,
                }
            };
            return self.push_outcome_slot(ch_id, slot);
        }

        // 3. Cap reached (`tracked >= max_k`): fold sample into the aggregate tail bucket.
        let tmp_id = self.alloc_state_clone_from(parent_dec as usize);
        self.states[tmp_id].apply_outcome(&self.edges[edge_idx as usize].action, sampled);

        if check_cycle {
            let h = self.states[tmp_id].state_hash();
            if h == parent_hash {
                self.num_states -= 1;
                *cycles_detected = cycles_detected.saturating_add(1);
                let ch = &mut self.chance_nodes[ch_id as usize];
                ch.tail_self_loops = ch.tail_self_loops.saturating_add(1);
                *tail_hits = tail_hits.saturating_add(1);
                return NONE_ID;
            } else if let Some(&(_, anc_id, anc_spent)) =
                self.scratch_path.iter().find(|&&(ah, _, _)| ah == h)
            {
                self.num_states -= 1;
                *cycles_detected = cycles_detected.saturating_add(1);
                let v = if next_spent > anc_spent {
                    self.decisions[anc_id as usize].current_value()
                } else {
                    cfg.zero_cost_cycle_penalty as f64
                };
                let ch = &mut self.chance_nodes[ch_id as usize];
                ch.tail_visits = ch.tail_visits.saturating_add(1);
                ch.tail_value_sum += v;
                *tail_hits = tail_hits.saturating_add(1);
                return NONE_ID;
            }
        }
        let v = eval_leaf(&self.states[tmp_id], goal, evaluator) as f64;
        self.num_states -= 1;
        let ch = &mut self.chance_nodes[ch_id as usize];
        ch.tail_visits = ch.tail_visits.saturating_add(1);
        ch.tail_value_sum += v;
        *tail_hits = tail_hits.saturating_add(1);
        NONE_ID
    }

    #[inline]
    fn recompute_exact_chance_q(&self, ch_id: NodeId, cfg: &StochasticMctsConfig) -> f64 {
        let ch = &self.chance_nodes[ch_id as usize];
        let cost = ch.action_cost as f64;
        if ch.inv_mass <= 0.0 || ch.outcome_count == 0 || ch.first_outcome == NONE_ID {
            return -cost;
        }
        let gamma = cfg.discount as f64;
        let inv_w = ch.inv_mass;
        let start = ch.first_outcome as usize;
        let end = start + ch.outcome_count as usize;
        let mut p_self = 0.0f64;
        let mut ev = 0.0f64;
        for o in &self.chance_outcomes[start..end] {
            let w = (o.prob as f64) * inv_w;
            if o.child_decision != NONE_ID {
                ev += w * self.decisions[o.child_decision as usize].current_value();
            } else if o.is_self_loop {
                p_self += w;
            } else if o.cycle_ancestor != NONE_ID {
                if ch.spent_after_action > o.cycle_ancestor_spent {
                    ev += w * self.decisions[o.cycle_ancestor as usize].current_value();
                } else {
                    ev += w * (cfg.zero_cost_cycle_penalty as f64);
                }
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

    #[inline]
    fn recompute_sampled_chance_q(&self, ch_id: NodeId, cfg: &StochasticMctsConfig) -> f64 {
        let ch = &self.chance_nodes[ch_id as usize];
        let cost = ch.action_cost as f64;
        let total_w: f64 = if ch.visits > 0 && ch.visits < u32::MAX {
            #[cfg(debug_assertions)]
            {
                let mut check_sum = (ch.tail_visits as u64) + (ch.tail_self_loops as u64);
                let mut oi = ch.first_outcome;
                while oi != NONE_ID {
                    let o = &self.chance_outcomes[oi as usize];
                    check_sum += o.sample_count as u64;
                    oi = o.next_outcome;
                }
                debug_assert_eq!(
                    ch.visits as u64, check_sum,
                    "sampled chance visits must equal sum(sample_count) + tail_visits + tail_self_loops"
                );
            }
            ch.visits as f64
        } else {
            self.sampled_total_weight_fallback(ch_id)
        };
        if total_w <= 0.0 {
            return -cost;
        }
        let gamma = cfg.discount as f64;
        let inv_w = 1.0 / total_w;
        let mut p_self = (ch.tail_self_loops as f64) * inv_w;
        // Unbiased tail expectation: (tail_visits / total_w) * (tail_value_sum / tail_visits).
        let mut ev = ch.tail_value_sum * inv_w;

        let mut oi = ch.first_outcome;
        while oi != NONE_ID {
            let o = &self.chance_outcomes[oi as usize];
            let w = (o.sample_count as f64) * inv_w;
            if o.child_decision != NONE_ID {
                ev += w * self.decisions[o.child_decision as usize].current_value();
            } else if o.is_self_loop {
                p_self += w;
            } else if o.cycle_ancestor != NONE_ID {
                if ch.spent_after_action > o.cycle_ancestor_spent {
                    ev += w * self.decisions[o.cycle_ancestor as usize].current_value();
                } else {
                    ev += w * (cfg.zero_cost_cycle_penalty as f64);
                }
            }
            oi = o.next_outcome;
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

    #[inline]
    fn recompute_chance_q(&self, ch_id: NodeId, cfg: &StochasticMctsConfig) -> f64 {
        if self.chance_nodes[ch_id as usize].exact {
            self.recompute_exact_chance_q(ch_id, cfg)
        } else {
            self.recompute_sampled_chance_q(ch_id, cfg)
        }
    }

    #[cold]
    #[inline(never)]
    fn sampled_total_weight_fallback(&self, ch_id: NodeId) -> f64 {
        let ch = &self.chance_nodes[ch_id as usize];
        let mut total_w = (ch.tail_visits as f64) + (ch.tail_self_loops as f64);
        let mut oi = ch.first_outcome;
        while oi != NONE_ID {
            let o = &self.chance_outcomes[oi as usize];
            total_w += o.sample_count as f64;
            oi = o.next_outcome;
        }
        total_w
    }

    #[cold]
    #[inline(never)]
    fn rescan_decision_extrema(&self, dec_id: NodeId) -> (f64, f64) {
        let range = self.decisions[dec_id as usize].edges;
        let start = range.start as usize;
        let end = start + range.len as usize;
        let mut min_q = f64::INFINITY;
        let mut max_q = f64::NEG_INFINITY;
        for e in &self.edges[start..end] {
            if e.chance_child != NONE_ID {
                let ch = &self.chance_nodes[e.chance_child as usize];
                if ch.visits > 0 {
                    if ch.q_value < min_q {
                        min_q = ch.q_value;
                    }
                    if ch.q_value > max_q {
                        max_q = ch.q_value;
                    }
                }
            }
        }
        (min_q, max_q)
    }

    /// Executes one full stochastic MCTS simulation from the root.
    /// If `forced_root_offset` is `Some(i)`, forces root action `i` (used by `GumbelSearch::search_chance`)
    /// and returns that root action's updated expected `Q` value.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_simulation<V: Evaluator<E>>(
        &mut self,
        forced_root_offset: Option<usize>,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
        rng_state: &mut u64,
        cycles_detected: &mut u32,
        budget_pruned: &mut u32,
        tail_hits: &mut u32,
    ) -> f64 {
        self.scratch_path.clear();
        self.scratch_trace.clear();

        let mut cur_dec: NodeId = 0;
        let mut spent = 0.0f32;
        self.scratch_path.push((self.decisions[0].hash, 0, 0.0));

        let mut ended_leaf: Option<(NodeId, f64)> = None;
        let mut depth = 0usize;

        loop {
            let dec = self.decisions[cur_dec as usize];
            if dec.is_terminal || depth >= cfg.max_depth {
                ended_leaf = Some((cur_dec, dec.current_value()));
                break;
            }

            if !dec.expanded {
                self.expand_decision(cur_dec, spent, goal, evaluator, cfg, budget_pruned);
                let dec_after = self.decisions[cur_dec as usize];
                if dec_after.edges.len == 0 || cur_dec != 0 {
                    ended_leaf = Some((cur_dec, dec_after.eval_value as f64));
                    break;
                }
            }

            if self.decisions[cur_dec as usize].edges.len == 0 {
                ended_leaf = Some((cur_dec, self.decisions[cur_dec as usize].eval_value as f64));
                break;
            }

            // 1. Select edge: forced at root if provided, else scale-invariant PUCT.
            let edge_idx = if cur_dec == 0
                && let Some(off) = forced_root_offset
            {
                self.decisions[0].edges.start + off as u32
            } else {
                self.select_puct_edge(cur_dec, cfg.c_puct)
            };
            let action_cost = self.edges[edge_idx as usize].cost;
            let next_spent = spent + action_cost;

            // 2. Get or create chance node for `(cur_dec, edge_idx)`.
            let ch_id = if self.edges[edge_idx as usize].chance_child != NONE_ID {
                self.edges[edge_idx as usize].chance_child
            } else {
                let idx = self.create_chance_node(
                    cur_dec,
                    edge_idx,
                    action_cost,
                    next_spent,
                    goal,
                    evaluator,
                    cfg,
                    cycles_detected,
                );
                if !self.chance_nodes[idx as usize].exact {
                    self.decisions[cur_dec as usize].all_exact = false;
                }
                self.edges[edge_idx as usize].chance_child = idx;
                idx
            };

            // 3. Select exact outcome or draw sampled outcome (with tail bucket on cap).
            let out_id = if self.chance_nodes[ch_id as usize].exact {
                if self.chance_nodes[ch_id as usize].first_outcome == NONE_ID {
                    ended_leaf = Some((cur_dec, self.decisions[cur_dec as usize].eval_value as f64));
                    break;
                }
                self.select_exact_outcome(ch_id)
            } else {
                self.step_sampled_outcome(
                    cur_dec,
                    edge_idx,
                    ch_id,
                    action_cost,
                    next_spent,
                    goal,
                    evaluator,
                    cfg,
                    rng_state,
                    cycles_detected,
                    tail_hits,
                )
            };

            self.scratch_trace.push((cur_dec, edge_idx, ch_id, out_id));

            // Tail bucket hit: already folded into `ch_id.tail_*`, back up immediately.
            if out_id == NONE_ID {
                break;
            }

            let outcome = self.chance_outcomes[out_id as usize];
            if outcome.is_self_loop || outcome.cycle_ancestor != NONE_ID {
                *cycles_detected = cycles_detected.saturating_add(1);
                break;
            }

            let next_dec = outcome.child_decision;
            debug_assert_ne!(next_dec, NONE_ID);
            cur_dec = next_dec;
            spent = next_spent;
            depth += 1;
            self.scratch_path
                .push((self.decisions[cur_dec as usize].hash, cur_dec, spent));
        }

        if let Some((leaf_dec, leaf_val)) = ended_leaf {
            let d = &mut self.decisions[leaf_dec as usize];
            d.visits = d.visits.saturating_add(1);
            d.value_sum += leaf_val;
        }

        // 4. Backup alternating chance -> decision from leaf back to root.
        let mut root_q = self.decisions[0].eval_value as f64;
        for i in (0..self.scratch_trace.len()).rev() {
            let (dec_id, _edge_idx, ch_id, out_id) = self.scratch_trace[i];
            let ch = &mut self.chance_nodes[ch_id as usize];
            let old_ch_visits = ch.visits;
            let old_q = ch.q_value;
            ch.visits = old_ch_visits.saturating_add(1);
            if out_id != NONE_ID {
                self.chance_outcomes[out_id as usize].visits =
                    self.chance_outcomes[out_id as usize].visits.saturating_add(1);
            }

            let q = self.recompute_chance_q(ch_id, cfg);
            self.chance_nodes[ch_id as usize].q_value = q;
            if dec_id == 0 {
                root_q = q;
            }

            let (prev_child_visits, prev_min, prev_max) = {
                let d = &self.decisions[dec_id as usize];
                (d.child_visits, d.min_q, d.max_q)
            };
            let new_child_visits = prev_child_visits.saturating_add(1);

            let (min_q, max_q) = if old_ch_visits == 0 {
                if q.is_finite() && !(q == 0.0 && (prev_min == 0.0 || prev_max == 0.0)) {
                    (
                        if q < prev_min { q } else { prev_min },
                        if q > prev_max { q } else { prev_max },
                    )
                } else {
                    self.rescan_decision_extrema(dec_id)
                }
            } else if old_q.to_bits() == q.to_bits() {
                (prev_min, prev_max)
            } else if q.is_finite() {
                if old_ch_visits == prev_child_visits && prev_child_visits < u32::MAX {
                    (q, q)
                } else if old_q.is_finite()
                    && !(old_q == prev_min && q >= old_q)
                    && !(old_q == prev_max && q <= old_q)
                    && !(q == 0.0 && (prev_min == 0.0 || prev_max == 0.0))
                {
                    (
                        if q < prev_min { q } else { prev_min },
                        if q > prev_max { q } else { prev_max },
                    )
                } else {
                    self.rescan_decision_extrema(dec_id)
                }
            } else {
                self.rescan_decision_extrema(dec_id)
            };

            #[cfg(debug_assertions)]
            {
                let range = self.decisions[dec_id as usize].edges;
                let start = range.start as usize;
                let end = start + range.len as usize;
                let mut ref_min = f64::INFINITY;
                let mut ref_max = f64::NEG_INFINITY;
                let mut ref_total_n = 0u32;
                for e in &self.edges[start..end] {
                    if e.chance_child != NONE_ID {
                        let c = &self.chance_nodes[e.chance_child as usize];
                        if c.visits > 0 {
                            ref_total_n = ref_total_n.saturating_add(c.visits);
                            if c.q_value < ref_min {
                                ref_min = c.q_value;
                            }
                            if c.q_value > ref_max {
                                ref_max = c.q_value;
                            }
                        }
                    }
                }
                debug_assert_eq!(new_child_visits, ref_total_n);
                debug_assert_eq!(min_q.to_bits(), ref_min.to_bits());
                debug_assert_eq!(max_q.to_bits(), ref_max.to_bits());
            }

            let d = &mut self.decisions[dec_id as usize];
            d.visits = d.visits.saturating_add(1);
            d.value_sum += q;
            d.min_q = min_q;
            d.max_q = max_q;
            d.child_visits = new_child_visits;
            if max_q.is_finite() {
                d.bellman_value = max_q;
            }
        }

        root_q
    }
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
        let mut arena = MctsArena::with_capacity(
            cfg.simulations as usize + 16,
            (cfg.simulations as usize + 16) * 4,
            cfg.simulations as usize + 16,
            (cfg.simulations as usize + 16) * 4,
        );
        let mut out = StochasticSearchResult::default();
        Self::search_into(root_state, goal, evaluator, cfg, &mut arena, &mut out);
        out
    }

    /// Zero-allocation steady-state search reusing `arena` and `out.root_stats` capacities.
    pub fn search_into<E: ChanceEnv, V: Evaluator<E>>(
        root_state: &E,
        goal: &E::Goal,
        evaluator: &V,
        cfg: &StochasticMctsConfig,
        arena: &mut MctsArena<E>,
        out: &mut StochasticSearchResult<E>,
    ) {
        out.root_stats.clear();
        out.best_action = None;
        out.simulations_run = 0;
        out.cycles_detected = 0;
        out.budget_pruned = 0;
        out.tail_hits = 0;

        let mut budget_pruned = 0u32;
        let (root_eval, num_root_edges) =
            arena.init_root(root_state, goal, evaluator, cfg, &mut budget_pruned);

        if root_state.is_terminal() || num_root_edges == 0 {
            out.best_value = root_eval;
            out.decision_nodes = arena.decisions.len();
            out.chance_nodes = arena.chance_nodes.len();
            out.budget_pruned = budget_pruned;
            return;
        }

        let mut rng_state = cfg.rng_seed ^ root_state.state_hash();
        if rng_state == 0 {
            rng_state = 0x9E37_79B9_7F4A_7C15;
        }
        let mut cycles_detected = 0u32;
        let mut tail_hits = 0u32;

        let sims = cfg.simulations.max(1);
        for _ in 0..sims {
            arena.step_simulation(
                None,
                goal,
                evaluator,
                cfg,
                &mut rng_state,
                &mut cycles_detected,
                &mut budget_pruned,
                &mut tail_hits,
            );
        }

        // Populate `out.root_stats` in place (reusing capacity).
        let root = arena.decisions[0];
        let start = root.edges.start as usize;
        let len = root.edges.len as usize;
        let mut max_q = f32::NEG_INFINITY;

        for offset in 0..len {
            let e = &arena.edges[start + offset];
            let (visits, q_val, exact) = if e.chance_child != NONE_ID {
                let ch = &arena.chance_nodes[e.chance_child as usize];
                (ch.visits, ch.q_value as f32, ch.exact)
            } else {
                (0, root.eval_value - e.cost, true)
            };
            // Compute `max_q` across ALL finite Q-values entering the softmax below (including
            // unvisited edges). Computing `max_q` over visited edges only overflows `f32::exp()`
            // to `+inf` -> `inf * 0.0 = NaN` whenever visited edges take large negative penalties
            // (e.g. `zero_cost_cycle_penalty = -1000.0`) while an unvisited edge stays near `eval_value`.
            if q_val.is_finite() && q_val > max_q {
                max_q = q_val;
            }
            out.root_stats.push(StochasticActionStat {
                action: e.action.clone(),
                visits,
                q_value: q_val,
                prior: e.prior,
                cost: e.cost,
                prob: 0.0,
                exact_chance: exact,
            });
        }

        let tau = cfg.policy_temp.max(1e-4);
        let mut sum_w = 0.0f32;
        if max_q.is_finite() {
            for s in &mut out.root_stats {
                let w = if s.q_value.is_finite() {
                    ((s.q_value - max_q) / tau).exp()
                } else {
                    0.0
                };
                s.prob = w;
                sum_w += w;
            }
        }
        if sum_w.is_finite() && sum_w > 0.0 {
            let inv = 1.0 / sum_w;
            for s in &mut out.root_stats {
                s.prob *= inv;
            }
        } else if !out.root_stats.is_empty() {
            let u = 1.0 / (out.root_stats.len() as f32);
            for s in &mut out.root_stats {
                s.prob = u;
            }
        }

        let best_idx = (0..out.root_stats.len())
            .max_by(|&a, &b| {
                let va = out.root_stats[a].visits > 0;
                let vb = out.root_stats[b].visits > 0;
                va.cmp(&vb)
                    .then_with(|| out.root_stats[a].q_value.total_cmp(&out.root_stats[b].q_value))
                    .then_with(|| out.root_stats[a].visits.cmp(&out.root_stats[b].visits))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();

        out.best_action = Some(out.root_stats[best_idx].action.clone());
        out.best_value = out.root_stats[best_idx].q_value;
        out.simulations_run = sims;
        out.decision_nodes = arena.decisions.len();
        out.chance_nodes = arena.chance_nodes.len();
        out.cycles_detected = cycles_detected;
        out.budget_pruned = budget_pruned;
        out.tail_hits = tail_hits;
    }
}

#[inline]
fn eval_leaf<E: ChanceEnv, V: Evaluator<E>>(state: &E, goal: &E::Goal, evaluator: &V) -> f32 {
    evaluator.eval_state(state, goal).value
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::{Env, EvalScore, SplitMix64, TerminalMetrics};

    /// PoE-style stochastic crafting state machine with:
    /// - Direct self-loop (`ChaosSpam` on `Base`)
    /// - Multi-step stochastic cycle (`Base -> Alt -> MagicHit -> Regal -> Bricked -> Scour -> Base`)
    /// - Alternative cycle (`Bricked -> Annul -> {MagicHit, Bricked}`)
    /// - Terminal target (`TargetCraft`, value = `0.0`, so `V*(s) = -E[cost to finish]`).
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum CraftState {
        Base = 0,
        MagicHit = 1,
        Bricked = 2,
        TargetCraft = 3,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum CraftAction {
        ChaosSpam, // Base: cost 2.0 -> 10% Target, 90% Base (exact E[cost] = 20.0)
        AltHit,    // Base: cost alt_cost -> 100% MagicHit
        Regal,     // MagicHit: cost 2.0 -> 40% Target, 60% Bricked
        Scour,     // Bricked: cost 1.0 -> 100% Base
        Annul,     // Bricked: cost annul_cost -> 50% MagicHit, 50% Bricked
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

        fn legal_actions_into(&self, out: &mut Vec<CraftAction>) {
            out.clear();
            match self.st {
                CraftState::Base => {
                    out.push(CraftAction::ChaosSpam);
                    out.push(CraftAction::AltHit);
                    if self.include_zero_loop {
                        out.push(CraftAction::ZeroLoop);
                    }
                }
                CraftState::MagicHit => out.push(CraftAction::Regal),
                CraftState::Bricked => {
                    out.push(CraftAction::Scour);
                    out.push(CraftAction::Annul);
                }
                CraftState::TargetCraft => {}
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
        type Outcome = CraftState;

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

        fn outcomes_into(
            &self,
            action: &CraftAction,
            out: &mut Vec<(CraftState, f32)>,
        ) -> OutcomeMode {
            out.clear();
            match (self.st, *action) {
                (CraftState::Base, CraftAction::ChaosSpam) => {
                    out.push((CraftState::TargetCraft, 0.10));
                    out.push((CraftState::Base, 0.90));
                }
                (CraftState::Base, CraftAction::AltHit) => out.push((CraftState::MagicHit, 1.0)),
                (CraftState::Base, CraftAction::ZeroLoop) => out.push((CraftState::Base, 1.0)),
                (CraftState::MagicHit, CraftAction::Regal) => {
                    out.push((CraftState::TargetCraft, 0.40));
                    out.push((CraftState::Bricked, 0.60));
                }
                (CraftState::Bricked, CraftAction::Scour) => out.push((CraftState::Base, 1.0)),
                (CraftState::Bricked, CraftAction::Annul) => {
                    out.push((CraftState::MagicHit, 0.50));
                    out.push((CraftState::Bricked, 0.50));
                }
                _ => return OutcomeMode::Sampled,
            }
            OutcomeMode::Exact
        }

        fn sample_outcome(&self, action: &CraftAction, rng: &mut u64) -> CraftState {
            let u = SplitMix64::step_f32(rng);
            match (self.st, *action) {
                (CraftState::Base, CraftAction::ChaosSpam) => {
                    if u < 0.10 {
                        CraftState::TargetCraft
                    } else {
                        CraftState::Base
                    }
                }
                (CraftState::Base, CraftAction::AltHit) => CraftState::MagicHit,
                (CraftState::Base, CraftAction::ZeroLoop) => CraftState::Base,
                (CraftState::MagicHit, CraftAction::Regal) => {
                    if u < 0.40 {
                        CraftState::TargetCraft
                    } else {
                        CraftState::Bricked
                    }
                }
                (CraftState::Bricked, CraftAction::Scour) => CraftState::Base,
                (CraftState::Bricked, CraftAction::Annul) => {
                    if u < 0.50 {
                        CraftState::MagicHit
                    } else {
                        CraftState::Bricked
                    }
                }
                _ => self.st,
            }
        }

        fn apply_outcome(&mut self, _action: &CraftAction, outcome: CraftState) {
            self.st = outcome;
        }
    }

    struct ZeroEval;
    impl Evaluator<PoeCraftEnv> for ZeroEval {
        fn eval_state(&self, state: &PoeCraftEnv, _goal: &()) -> EvalScore {
            if state.is_terminal() {
                EvalScore::scalar(0.0)
            } else {
                EvalScore::scalar(-5.0)
            }
        }
        fn prior_actions(
            &self,
            _s: &PoeCraftEnv,
            actions: &[CraftAction],
            _g: &(),
            out: &mut Vec<f32>,
        ) {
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
        let mut outs = Vec::new();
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
                        continue;
                    }
                    let cost = s.action_cost(&a) as f64;
                    assert_eq!(s.outcomes_into(&a, &mut outs), OutcomeMode::Exact);
                    let q = -cost
                        + outs
                            .iter()
                            .map(|&(ns, p)| (p as f64) * v[ns as usize])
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

        let budget_cfg = StochasticMctsConfig {
            simulations: 128,
            budget: Some(5.0),
            ..cfg
        };
        let res_b = StochasticMcts::search(&env_annul, &(), &ZeroEval, &budget_cfg);
        assert_eq!(res_b.best_action, Some(CraftAction::ChaosSpam));
        assert!(res_b.budget_pruned > 0);
    }

    #[derive(Clone)]
    struct SampledBanditEnv {
        done: bool,
        reward: f32,
        id: u64,
    }

    impl Env for SampledBanditEnv {
        type Action = u8;
        type Goal = ();

        fn legal_actions_into(&self, out: &mut Vec<u8>) {
            out.clear();
            if !self.done {
                out.push(0);
                out.push(1);
            }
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
        type Outcome = u8;

        fn outcomes_into(&self, _action: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
            out.clear();
            OutcomeMode::Sampled
        }
        fn action_cost(&self, action: &u8) -> f32 {
            if *action == 0 { 1.0 } else { 2.0 }
        }
        fn sample_outcome(&self, _action: &u8, rng: &mut u64) -> u8 {
            (SplitMix64::step_u64(rng) % 10) as u8
        }
        fn apply_outcome(&mut self, action: &u8, outcome: u8) {
            let base = if *action == 0 { 3.0 } else { 10.0 };
            let noise = (outcome as f32 - 4.5) * 0.4;
            self.done = true;
            self.reward = base + noise;
            self.id = 100 + (*action as u64) * 32 + outcome as u64;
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
        assert!((r1.best_value - 8.0).abs() < 1e-6 || (r1.best_value - 8.0).abs() < 1.0, "got {}", r1.best_value);
    }

    #[test]
    fn wave14_mcts_exact_backup_and_cached_puct_bit_exact_parity() {
        let root = WideExactEnv {
            depth: 0,
            state_id: 7,
        };
        let cfg = StochasticMctsConfig {
            simulations: 512,
            c_puct: 1.5,
            max_depth: 4,
            rng_seed: 2026,
            ..Default::default()
        };
        let res = StochasticMcts::search(&root, &(), &WideExactEval, &cfg);
        assert_eq!(res.best_action, Some(10));
        // Exact pre-Wave-14 baseline fingerprints verified before editing mcts.rs:
        let fp0: Vec<(u8, u32, u32)> = res.root_stats[..4]
            .iter()
            .map(|s| (s.action, s.visits, s.q_value.to_bits()))
            .collect();
        assert_eq!(
            fp0,
            vec![
                (0, 7, 3199311526),
                (1, 1, 3217543804),
                (2, 11, 3198850670),
                (3, 8, 3214069263),
            ]
        );

        // Zero-mass exact chance node must safely return `-cost`.
        #[derive(Clone)]
        struct ZeroMassEnv;
        impl Env for ZeroMassEnv {
            type Action = u8;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<u8>) {
                out.clear();
                out.push(0);
            }
            fn apply(&mut self, _a: &u8) -> Result<(), &'static str> {
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                false
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics::default()
            }
            fn state_hash(&self) -> u64 {
                1
            }
            fn default_goal(&self) {}
        }
        impl ChanceEnv for ZeroMassEnv {
            type Outcome = u8;
            fn action_cost(&self, _a: &u8) -> f32 {
                3.5
            }
            fn outcomes_into(&self, _a: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
                out.clear();
                out.push((0, 0.0));
                OutcomeMode::Exact
            }
            fn sample_outcome(&self, _a: &u8, _rng: &mut u64) -> u8 {
                0
            }
            fn apply_outcome(&mut self, _a: &u8, _o: u8) {}
        }
        struct FlatEval;
        impl Evaluator<ZeroMassEnv> for FlatEval {
            fn eval_state(&self, _s: &ZeroMassEnv, _g: &()) -> EvalScore {
                EvalScore::scalar(0.0)
            }
            fn prior_actions(&self, _s: &ZeroMassEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 0.0);
            }
        }
        let zcfg = StochasticMctsConfig {
            simulations: 4,
            ..Default::default()
        };
        let zres = StochasticMcts::search(&ZeroMassEnv, &(), &FlatEval, &zcfg);
        assert_eq!(zres.root_stats.len(), 1);
        assert!((zres.root_stats[0].q_value - (-3.5)).abs() < 1e-6);
    }

    #[derive(Clone)]
    struct WideExactEnv {
        depth: u8,
        state_id: u32,
    }

    impl Env for WideExactEnv {
        type Action = u8;
        type Goal = ();

        fn legal_actions_into(&self, out: &mut Vec<u8>) {
            out.clear();
            if self.depth < 4 {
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
            self.depth >= 4
        }
        fn terminal_metrics(&self) -> TerminalMetrics {
            TerminalMetrics {
                value: ((self.state_id % 97) as f32) * 0.1,
                ..Default::default()
            }
        }
        fn state_hash(&self) -> u64 {
            ((self.depth as u64) << 32) | (self.state_id as u64)
        }
        fn default_goal(&self) {}
    }

    impl ChanceEnv for WideExactEnv {
        type Outcome = u8;

        fn action_cost(&self, action: &u8) -> f32 {
            0.25 + (*action as f32) * 0.05
        }

        fn outcomes_into(&self, _action: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
            out.clear();
            // 8 non-uniform exact outcomes summing to 1.0 (unnormalized weights exercise normalization).
            for o in 0..8u8 {
                out.push((o, (o as f32 + 1.0) * 0.1));
            }
            OutcomeMode::Exact
        }

        fn sample_outcome(&self, _action: &u8, rng: &mut u64) -> u8 {
            (SplitMix64::step_u64(rng) % 8) as u8
        }

        fn apply_outcome(&mut self, action: &u8, outcome: u8) {
            self.depth += 1;
            self.state_id = self
                .state_id
                .wrapping_mul(131)
                .wrapping_add((*action as u32) * 17 + (outcome as u32) + 3);
        }
    }

    struct WideExactEval;
    impl Evaluator<WideExactEnv> for WideExactEval {
        fn eval_state(&self, s: &WideExactEnv, _g: &()) -> EvalScore {
            EvalScore::scalar((((s.state_id ^ 0x5A5A) % 101) as f32) * 0.1 - 5.0)
        }
        fn prior_actions(&self, _s: &WideExactEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            for &act in a {
                out.push(((act as f32) - 7.5) * 0.15);
            }
        }
    }

    #[test]
    #[ignore]
    fn wave14_mcts_exact_backup_bench() {
        let root = WideExactEnv {
            depth: 0,
            state_id: 7,
        };
        let cfg = StochasticMctsConfig {
            simulations: 512,
            c_puct: 1.5,
            max_depth: 4,
            rng_seed: 2026,
            ..Default::default()
        };
        let mut arena = MctsArena::<WideExactEnv>::with_capacity(4096, 16384, 4096, 16384);
        let mut res = StochasticSearchResult::<WideExactEnv>::default();
        // Warmup + print exact fingerprint for parity check.
        for _ in 0..5 {
            StochasticMcts::search_into(&root, &(), &WideExactEval, &cfg, &mut arena, &mut res);
        }
        let fingerprint: Vec<(u8, u32, u32)> = res
            .root_stats
            .iter()
            .map(|s| (s.action, s.visits, s.q_value.to_bits()))
            .collect();
        let iters = 200usize;
        let t0 = std::time::Instant::now();
        let mut acc = 0.0f64;
        for _ in 0..iters {
            StochasticMcts::search_into(&root, &(), &WideExactEval, &cfg, &mut arena, &mut res);
            acc += res.best_value as f64;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        std::hint::black_box(acc);
        println!(
            "[Wave14 MCTS Exact Bench] 512 sims (16A x 8O): {:.2} us/search | best={:?} val={:.6} | fp0={:?}",
            us,
            res.best_action,
            res.best_value,
            &fingerprint[..4]
        );
        // Also measure PoE crafting SSP env (with self-loops + multi-step cycles).
        let craft = PoeCraftEnv {
            st: CraftState::Base,
            alt_cost: 3.0,
            annul_cost: 4.0,
            include_zero_loop: true,
        };
        let craft_cfg = StochasticMctsConfig {
            simulations: 600,
            c_puct: 1.5,
            rng_seed: 42,
            ..Default::default()
        };
        let mut c_arena = MctsArena::<PoeCraftEnv>::with_capacity(1024, 4096, 1024, 4096);
        let mut c_res = StochasticSearchResult::<PoeCraftEnv>::default();
        for _ in 0..5 {
            StochasticMcts::search_into(&craft, &(), &ZeroEval, &craft_cfg, &mut c_arena, &mut c_res);
        }
        let t1 = std::time::Instant::now();
        let mut c_acc = 0.0f64;
        for _ in 0..iters {
            StochasticMcts::search_into(&craft, &(), &ZeroEval, &craft_cfg, &mut c_arena, &mut c_res);
            c_acc += c_res.best_value as f64;
        }
        let c_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        std::hint::black_box(c_acc);
        println!(
            "[Wave14 MCTS Craft SSP Bench] 600 sims: {:.2} us/search | best={:?} val={:.6} bits={:#x}",
            c_us,
            c_res.best_action,
            c_res.best_value,
            c_res.best_value.to_bits()
        );
    }

    #[test]
    fn mcts_root_softmax_no_nan_when_visited_edges_hit_large_negative_penalty() {
        // Reproduces PoE2 self-play regression: visited edge hits `zero_cost_cycle_penalty = -1000.0`
        // while another root edge remains unvisited (`visits == 0`, `q = root.eval_value - cost`),
        // which previously overflowed `((q - max_visited) / tau).exp()` to `+inf -> NaN`.
        #[derive(Clone)]
        struct CyclePenaltyEnv(u8);
        impl Env for CyclePenaltyEnv {
            type Action = u8;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<u8>) {
                out.clear();
                if self.0 == 0 {
                    out.push(0);
                    out.push(1);
                }
            }
            fn apply(&mut self, a: &u8) -> Result<(), &'static str> {
                if *a == 1 {
                    self.0 = 2;
                }
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.0 == 2
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics::default()
            }
            fn state_hash(&self) -> u64 {
                self.0 as u64
            }
            fn default_goal(&self) {}
        }
        impl ChanceEnv for CyclePenaltyEnv {
            type Outcome = u8;
            fn action_cost(&self, _a: &u8) -> f32 {
                0.0
            }
            fn outcomes_into(&self, a: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
                out.clear();
                out.push((if *a == 0 { 0 } else { 2 }, 1.0));
                OutcomeMode::Exact
            }
            fn sample_outcome(&self, a: &u8, _rng: &mut u64) -> u8 {
                if *a == 0 { 0 } else { 2 }
            }
            fn apply_outcome(&mut self, _a: &u8, o: u8) {
                self.0 = o;
            }
        }
        struct SkewedPriorEval;
        impl Evaluator<CyclePenaltyEnv> for SkewedPriorEval {
            fn eval_state(&self, _s: &CyclePenaltyEnv, _g: &()) -> EvalScore {
                EvalScore::scalar(0.0)
            }
            fn prior_actions(&self, _s: &CyclePenaltyEnv, acts: &[u8], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                for &a in acts {
                    out.push(if a == 0 { 100.0 } else { -100.0 });
                }
            }
        }

        let cfg = StochasticMctsConfig {
            simulations: 1, // visits action 0 (zero-cost self-loop -> -1000.0), leaves action 1 unvisited (0.0)
            policy_temp: 1.0,
            zero_cost_cycle_penalty: -1000.0,
            rng_seed: 7,
            ..Default::default()
        };
        let res = StochasticMcts::search(&CyclePenaltyEnv(0), &(), &SkewedPriorEval, &cfg);
        assert_eq!(res.root_stats.len(), 2);
        assert_eq!(res.root_stats[0].visits, 1);
        assert_eq!(res.root_stats[1].visits, 0);
        assert!(res.root_stats[0].q_value <= -500.0);
        let sum_p: f32 = res.root_stats.iter().map(|s| s.prob).sum();
        for s in &res.root_stats {
            assert!(
                s.prob.is_finite() && (0.0..=1.0).contains(&s.prob),
                "non-finite prob={} for action={} q={}",
                s.prob,
                s.action,
                s.q_value
            );
        }
        assert!((sum_p - 1.0).abs() < 1e-5, "sum_p={sum_p}");
    }

    #[derive(Clone)]
    struct Wave37cEnv {
        depth: u8,
        max_depth: u8,
        state_id: u32,
        exact_mode: bool,
        allow_cycles: bool,
        zero_cost_action0: bool,
    }

    impl Env for Wave37cEnv {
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
            self.depth = self.depth.saturating_add(1);
            self.state_id = self.state_id.wrapping_mul(31).wrapping_add(*action as u32 + 1);
            Ok(())
        }

        fn is_terminal(&self) -> bool {
            self.depth >= self.max_depth || self.state_id == u32::MAX
        }

        fn terminal_metrics(&self) -> TerminalMetrics {
            let v = if self.state_id == u32::MAX {
                -50.0
            } else {
                ((self.state_id % 97) as f32) * 0.1 - 4.0
            };
            TerminalMetrics {
                value: v,
                ..Default::default()
            }
        }

        fn state_hash(&self) -> u64 {
            // Realistic FNV-1a style mix representing multi-field game/craft state hashing.
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in self.state_id.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            if !self.allow_cycles {
                h ^= self.depth as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        fn default_goal(&self) {}
    }

    impl ChanceEnv for Wave37cEnv {
        type Outcome = u8;

        fn action_cost(&self, action: &u8) -> f32 {
            if self.zero_cost_action0 && *action == 0 {
                0.0
            } else {
                0.5 + (*action as f32) * 0.1
            }
        }

        fn outcomes_into(&self, _action: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
            out.clear();
            if self.exact_mode {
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
            if self.allow_cycles && outcome == 0 {
                // Self-loop: state_id and hash stay unchanged.
                return;
            }
            if self.allow_cycles && outcome == 1 && self.depth > 0 {
                // Ancestor cycle back to root state_id = 7.
                self.state_id = 7;
                self.depth = self.depth.saturating_add(1);
                return;
            }
            if outcome == 23 {
                // Rare catastrophic brick outcome (exercises tail bucket).
                self.state_id = u32::MAX;
                self.depth = self.max_depth;
                return;
            }
            self.depth = self.depth.saturating_add(1);
            self.state_id = self
                .state_id
                .wrapping_mul(131)
                .wrapping_add((*action as u32) * 17 + (outcome as u32) + 3);
        }
    }

    struct Wave37cEval;
    impl Evaluator<Wave37cEnv> for Wave37cEval {
        fn eval_state(&self, s: &Wave37cEnv, _g: &()) -> EvalScore {
            if s.state_id == u32::MAX {
                EvalScore::scalar(-50.0)
            } else {
                EvalScore::scalar((((s.state_id ^ 0x5A5A) % 101) as f32) * 0.1 - 5.0)
            }
        }

        fn prior_actions(&self, _s: &Wave37cEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
            out.clear();
            for &act in a {
                out.push(((act as f32) - 7.5) * 0.15);
            }
        }
    }

    fn fingerprint_result<E: ChanceEnv>(res: &StochasticSearchResult<E>) -> u64
    where
        E::Action: Copy,
    {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(res.best_value.to_bits() as u64);
        mix(res.simulations_run as u64);
        mix(res.decision_nodes as u64);
        mix(res.chance_nodes as u64);
        mix(res.cycles_detected as u64);
        mix(res.budget_pruned as u64);
        mix(res.tail_hits as u64);
        mix(res.root_stats.len() as u64);
        for s in &res.root_stats {
            mix(s.visits as u64);
            mix(s.q_value.to_bits() as u64);
            mix(s.prior.to_bits() as u64);
            mix(s.cost.to_bits() as u64);
            mix(s.prob.to_bits() as u64);
            mix(s.exact_chance as u64);
        }
        h
    }

    #[test]
    fn wave37c_bitwise_differential_parity() {
        // Golden baseline fingerprints captured on unmodified `main @ a11392f` prior to Wave 37C.
        let expected: &[(&'static str, u64, u32, u32, u32)] = &[
            ("wide_exact_2026", 0x5912539405d2bd51, 0x3fb2dd3d, 0, 0),
            ("wide_exact_777", 0x5912539405d2bd51, 0x3fb2dd3d, 0, 0),
            ("craft_unbounded", 0x7eea8a64baaf12c3, 0xc1600000, 450, 0),
            ("craft_b0", 0x03d133e42134bde8, 0xc47a0000, 601, 0),
            ("craft_b1", 0x03d133e42134bde8, 0xc47a0000, 601, 0),
            ("craft_b50", 0x6843d725cdb4f380, 0xc14491c7, 101, 0),
            ("craft_b200", 0x6843d725cdb4f380, 0xc14491c7, 101, 0),
            ("sampled_cap_none", 0xc6d88d6d1673a477, 0x3e3dd08e, 0, 157),
            ("sampled_cap_b0", 0x8dd0003026751fbf, 0xc0933333, 0, 0),
            ("sampled_cap_b1", 0xa0156231f2a32de1, 0x3f3c8255, 0, 198),
            ("sampled_cap_b50", 0xc6d88d6d1673a477, 0x3e3dd08e, 0, 157),
            ("sampled_cap_b200", 0xc6d88d6d1673a477, 0x3e3dd08e, 0, 157),
            ("sampled_cycles_none", 0x78b1861cfa65e76a, 0x4000ea0f, 24, 118),
            ("sampled_cycles_b50", 0x71de6ec0a1409f02, 0xbfcec944, 0, 119),
            ("sampled_cycles_b1", 0x554b5b9bc0301b3e, 0xbfdf8d94, 14, 169),
            ("exact_cycles_none", 0xf61b432002c8f33e, 0x3e26c40e, 318, 0),
            ("exact_cycles_b50", 0xaf3e9df36884cec0, 0x3cfa4fe6, 1, 0),
        ];

        let mut actual: Vec<(&'static str, u64, u32, u32, u32)> = Vec::new();
        for &(name, seed) in &[("wide_exact_2026", 2026u64), ("wide_exact_777", 777u64)] {
            let root = WideExactEnv { depth: 0, state_id: 7 };
            let cfg = StochasticMctsConfig {
                simulations: 512,
                c_puct: 1.5,
                max_depth: 4,
                rng_seed: seed,
                ..Default::default()
            };
            let res = StochasticMcts::search(&root, &(), &WideExactEval, &cfg);
            actual.push((
                name,
                fingerprint_result(&res),
                res.best_value.to_bits(),
                res.cycles_detected,
                res.tail_hits,
            ));
        }

        let craft = PoeCraftEnv {
            st: CraftState::Base,
            alt_cost: 3.0,
            annul_cost: 4.0,
            include_zero_loop: true,
        };
        for &(name, budget) in &[
            ("craft_unbounded", None),
            ("craft_b0", Some(0.0)),
            ("craft_b1", Some(1.0)),
            ("craft_b50", Some(50.0)),
            ("craft_b200", Some(200.0)),
        ] {
            let cfg = StochasticMctsConfig {
                simulations: 600,
                c_puct: 1.5,
                budget,
                rng_seed: 42,
                ..Default::default()
            };
            let res = StochasticMcts::search(&craft, &(), &ZeroEval, &cfg);
            actual.push((
                name,
                fingerprint_result(&res),
                res.best_value.to_bits(),
                res.cycles_detected,
                res.tail_hits,
            ));
        }

        let cases = [
            ("sampled_cap_none", false, false, None, 4usize, 101u64),
            ("sampled_cap_b0", false, false, Some(0.0f32), 4, 101),
            ("sampled_cap_b1", false, false, Some(1.0), 4, 101),
            ("sampled_cap_b50", false, false, Some(50.0), 4, 101),
            ("sampled_cap_b200", false, false, Some(200.0), 4, 101),
            ("sampled_cycles_none", true, true, None, 6, 202),
            ("sampled_cycles_b50", true, true, Some(50.0), 6, 202),
            ("sampled_cycles_b1", true, true, Some(1.0), 6, 202),
            ("exact_cycles_none", true, true, None, 8, 303),
            ("exact_cycles_b50", true, true, Some(50.0), 8, 303),
        ];
        for &(name, allow_cycles, zero_cost0, budget, max_k, seed) in &cases {
            let exact_mode = name.starts_with("exact_");
            let root = Wave37cEnv {
                depth: 0,
                max_depth: 5,
                state_id: 7,
                exact_mode,
                allow_cycles,
                zero_cost_action0: zero_cost0,
            };
            let cfg = StochasticMctsConfig {
                simulations: 256,
                c_puct: 1.5,
                max_depth: 5,
                budget,
                max_sampled_outcomes: max_k,
                rng_seed: seed,
                ..Default::default()
            };
            let res = StochasticMcts::search(&root, &(), &Wave37cEval, &cfg);
            actual.push((
                name,
                fingerprint_result(&res),
                res.best_value.to_bits(),
                res.cycles_detected,
                res.tail_hits,
            ));
        }

        assert_eq!(actual, expected);

        // Verify exact RNG final state & Q-value bits across 256 traced sampled simulations.
        let root = Wave37cEnv {
            depth: 0,
            max_depth: 5,
            state_id: 7,
            exact_mode: false,
            allow_cycles: true,
            zero_cost_action0: true,
        };
        let cfg = StochasticMctsConfig {
            simulations: 256,
            max_depth: 5,
            max_sampled_outcomes: 6,
            rng_seed: 999,
            ..Default::default()
        };
        let mut arena = MctsArena::with_capacity(512, 4096, 512, 4096);
        let mut bp = 0u32;
        arena.init_root(&root, &(), &Wave37cEval, &cfg, &mut bp);
        let mut rng_state = cfg.rng_seed ^ root.state_hash();
        let mut cyc = 0u32;
        let mut th = 0u32;
        let mut last_q = 0.0f64;
        for _ in 0..256 {
            last_q = arena.step_simulation(
                None,
                &(),
                &Wave37cEval,
                &cfg,
                &mut rng_state,
                &mut cyc,
                &mut bp,
                &mut th,
            );
        }
        assert_eq!(rng_state, 0x2f2f6fa2d0637d1b);
        assert_eq!(last_q.to_bits(), 0xc050593e93e38e38);
        assert_eq!((cyc, bp, th), (26, 0, 128));
    }

    #[test]
    fn wave37c_part1_zero_duplicate_hash_and_tail_skip() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone)]
        struct HashCountEnv {
            depth: u8,
            id: u32,
            exact: bool,
            hashes: Arc<AtomicUsize>,
        }
        impl Env for HashCountEnv {
            type Action = u8;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<u8>) {
                out.clear();
                if self.depth == 0 {
                    out.push(0);
                }
            }
            fn apply(&mut self, _a: &u8) -> Result<(), &'static str> {
                self.depth += 1;
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.depth >= 1
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics::default()
            }
            fn state_hash(&self) -> u64 {
                self.hashes.fetch_add(1, Ordering::Relaxed);
                ((self.depth as u64) << 32) | (self.id as u64)
            }
            fn default_goal(&self) {}
        }
        impl ChanceEnv for HashCountEnv {
            type Outcome = u8;
            fn action_cost(&self, _a: &u8) -> f32 {
                1.0
            }
            fn outcomes_into(&self, _a: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
                out.clear();
                if self.exact {
                    for o in 0..5u8 {
                        out.push((o, 0.2));
                    }
                    OutcomeMode::Exact
                } else {
                    OutcomeMode::Sampled
                }
            }
            fn sample_outcome(&self, _a: &u8, rng: &mut u64) -> u8 {
                (SplitMix64::step_u64(rng) % 16) as u8
            }
            fn apply_outcome(&mut self, _a: &u8, o: u8) {
                self.depth += 1;
                self.id = 10 + o as u32;
            }
        }
        struct FlatEval;
        impl Evaluator<HashCountEnv> for FlatEval {
            fn eval_state(&self, s: &HashCountEnv, _g: &()) -> EvalScore {
                EvalScore::scalar(s.id as f32)
            }
            fn prior_actions(&self, _s: &HashCountEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 0.0);
            }
        }

        // Exact: 1 hash in init_root + 1 hash for rng_seed + 5 fresh outcomes (1 each, NOT 2 each!) = 7.
        let h_exact = Arc::new(AtomicUsize::new(0));
        let exact_env = HashCountEnv {
            depth: 0,
            id: 1,
            exact: true,
            hashes: Arc::clone(&h_exact),
        };
        let exact_cfg = StochasticMctsConfig {
            simulations: 8,
            ..Default::default()
        };
        let _ = StochasticMcts::search(&exact_env, &(), &FlatEval, &exact_cfg);
        assert_eq!(
            h_exact.load(Ordering::Relaxed),
            7,
            "fresh exact outcomes must be hashed once each, not twice"
        );

        // Sampled with budget=Some(10.0) and cost=1.0 (> 0) -> !check_cycle -> tail hits skip state_hash()!
        // With max_sampled_outcomes=2: 2 root hashes + 2 tracked outcomes hashed = 4 total even with many tail hits.
        let h_tail = Arc::new(AtomicUsize::new(0));
        let sampled_env = HashCountEnv {
            depth: 0,
            id: 1,
            exact: false,
            hashes: Arc::clone(&h_tail),
        };
        let sampled_cfg = StochasticMctsConfig {
            simulations: 64,
            max_sampled_outcomes: 2,
            budget: Some(10.0),
            rng_seed: 77,
            ..Default::default()
        };
        let res = StochasticMcts::search(&sampled_env, &(), &FlatEval, &sampled_cfg);
        assert!(res.tail_hits >= 40, "expected >=40 tail hits, got {}", res.tail_hits);
        assert_eq!(
            h_tail.load(Ordering::Relaxed),
            4,
            "tail bucket with !check_cycle must skip state_hash() completely"
        );
    }

    #[test]
    fn wave37c_decision_backup_nonfinite_and_signed_zero_edge_cases() {
        // Exercises Part 4 incremental extrema + cold rescan on:
        // - NaN / +inf / -inf evaluator outputs
        // - -0.0 vs +0.0 signed-zero Q ties
        // - inward-moving min/max on multi-child decision nodes
        #[derive(Clone)]
        struct EdgeEnv {
            depth: u8,
            action_taken: u8,
            outcome: u8,
        }
        impl Env for EdgeEnv {
            type Action = u8;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<u8>) {
                out.clear();
                if self.depth < 2 {
                    for a in 0..4u8 {
                        out.push(a);
                    }
                }
            }
            fn apply(&mut self, a: &u8) -> Result<(), &'static str> {
                self.depth += 1;
                self.action_taken = *a;
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.depth >= 2
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics::default()
            }
            fn state_hash(&self) -> u64 {
                ((self.depth as u64) << 16) | ((self.action_taken as u64) << 8) | self.outcome as u64
            }
            fn default_goal(&self) {}
        }
        impl ChanceEnv for EdgeEnv {
            type Outcome = u8;
            fn action_cost(&self, _a: &u8) -> f32 {
                0.0
            }
            fn outcomes_into(&self, _a: &u8, out: &mut Vec<(u8, f32)>) -> OutcomeMode {
                out.clear();
                OutcomeMode::Sampled
            }
            fn sample_outcome(&self, _a: &u8, rng: &mut u64) -> u8 {
                (SplitMix64::step_u64(rng) % 5) as u8
            }
            fn apply_outcome(&mut self, a: &u8, o: u8) {
                self.depth += 1;
                self.action_taken = *a;
                self.outcome = o;
            }
        }
        struct WeirdEval;
        impl Evaluator<EdgeEnv> for WeirdEval {
            fn eval_state(&self, s: &EdgeEnv, _g: &()) -> EvalScore {
                let v = match (s.action_taken, s.outcome) {
                    (0, 0) => -0.0,
                    (1, 0) => 0.0,
                    (2, 0) => f32::NAN,
                    (3, 0) => f32::NEG_INFINITY,
                    (a, o) => (o as f32 - 2.0) * (a as f32 + 1.0),
                };
                EvalScore::scalar(v)
            }
            fn prior_actions(&self, _s: &EdgeEnv, a: &[u8], _g: &(), out: &mut Vec<f32>) {
                out.clear();
                out.resize(a.len(), 0.0);
            }
        }
        let cfg = StochasticMctsConfig {
            simulations: 64,
            max_depth: 2,
            max_sampled_outcomes: 3,
            rng_seed: 1234,
            ..Default::default()
        };
        // In debug builds, the internal debug_assert_eq! in step_simulation verifies
        // min_q.to_bits(), max_q.to_bits(), and child_visits on every single backup!
        let res = StochasticMcts::search(
            &EdgeEnv {
                depth: 0,
                action_taken: 0,
                outcome: 0,
            },
            &(),
            &WeirdEval,
            &cfg,
        );
        assert_eq!(res.root_stats.len(), 4);
    }

    #[test]
    #[ignore]
    fn wave37c_mcts_chance_locality_bench() {
        fn bench_median<F: FnMut() -> f64>(trials: usize, iters_per_trial: usize, mut f: F) -> (f64, f64) {
            let mut samples = Vec::with_capacity(trials);
            let mut acc = 0.0f64;
            for _ in 0..trials {
                let t0 = std::time::Instant::now();
                for _ in 0..iters_per_trial {
                    acc += f();
                }
                samples.push(t0.elapsed().as_secs_f64() * 1e6 / iters_per_trial as f64);
            }
            std::hint::black_box(acc);
            samples.sort_by(f64::total_cmp);
            (samples[trials / 2], samples[0])
        }

        let trials = 11usize;
        let iters = 40usize;
        // 1. Deep Exact MCTS: 16A x 8O, depth 6, 1024 sims (stresses hash dedup, contiguous exact outcomes, decision backup extrema).
        let exact_root = Wave37cEnv {
            depth: 0,
            max_depth: 6,
            state_id: 7,
            exact_mode: true,
            allow_cycles: false,
            zero_cost_action0: false,
        };
        let exact_cfg = StochasticMctsConfig {
            simulations: 1024,
            c_puct: 1.5,
            max_depth: 6,
            rng_seed: 2026,
            ..Default::default()
        };
        let mut arena = MctsArena::<Wave37cEnv>::with_capacity(8192, 32768, 8192, 65536);
        let mut res = StochasticSearchResult::<Wave37cEnv>::default();
        for _ in 0..5 {
            StochasticMcts::search_into(&exact_root, &(), &Wave37cEval, &exact_cfg, &mut arena, &mut res);
        }
        let fp_exact = fingerprint_result(&res);
        let (exact_med, exact_min) = bench_median(trials, iters, || {
            StochasticMcts::search_into(&exact_root, &(), &Wave37cEval, &exact_cfg, &mut arena, &mut res);
            res.best_value as f64
        });
        println!(
            "[Wave37C Deep Exact MCTS] 1024 sims (16A x 8O, d=6): med={:.2} min={:.2} us/search | fp={:#018x}",
            exact_med, exact_min, fp_exact
        );

        // 2. Sampled Chance MCTS (unbounded, cycle-check ON, cap=12, 24 outcomes, 1024 sims).
        let sampled_root = Wave37cEnv {
            depth: 0,
            max_depth: 5,
            state_id: 7,
            exact_mode: false,
            allow_cycles: true,
            zero_cost_action0: false,
        };
        let sampled_cfg_none = StochasticMctsConfig {
            simulations: 1024,
            c_puct: 1.5,
            max_depth: 5,
            max_sampled_outcomes: 12,
            budget: None,
            rng_seed: 2026,
            ..Default::default()
        };
        for _ in 0..5 {
            StochasticMcts::search_into(&sampled_root, &(), &Wave37cEval, &sampled_cfg_none, &mut arena, &mut res);
        }
        let fp_s_none = fingerprint_result(&res);
        let (s_none_med, s_none_min) = bench_median(trials, iters, || {
            StochasticMcts::search_into(&sampled_root, &(), &Wave37cEval, &sampled_cfg_none, &mut arena, &mut res);
            res.best_value as f64
        });
        println!(
            "[Wave37C Sampled MCTS (budget=None)] 1024 sims (16A x 24O cap=12): med={:.2} min={:.2} us/search | tail={} fp={:#018x}",
            s_none_med, s_none_min, res.tail_hits, fp_s_none
        );

        // 3. Sampled Chance MCTS (budget=Some(50.0), cycle-check OFF -> skips tail hash, cap=12, 1024 sims).
        let sampled_cfg_b50 = StochasticMctsConfig {
            budget: Some(50.0),
            ..sampled_cfg_none
        };
        for _ in 0..5 {
            StochasticMcts::search_into(&sampled_root, &(), &Wave37cEval, &sampled_cfg_b50, &mut arena, &mut res);
        }
        let fp_s_b50 = fingerprint_result(&res);
        let (s_b50_med, s_b50_min) = bench_median(trials, iters, || {
            StochasticMcts::search_into(&sampled_root, &(), &Wave37cEval, &sampled_cfg_b50, &mut arena, &mut res);
            res.best_value as f64
        });
        println!(
            "[Wave37C Sampled MCTS (budget=50)] 1024 sims (16A x 24O cap=12): med={:.2} min={:.2} us/search | tail={} fp={:#018x}",
            s_b50_med, s_b50_min, res.tail_hits, fp_s_b50
        );
    }
}
