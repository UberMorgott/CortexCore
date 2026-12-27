//! Stratified ring replay with catastrophe priority, ReST outcome filtering,
//! backward TD(λ) targets, and Depth-0 contrastive sibling pair replay.

use cortex_env::SplitMix64;
use cortex_nn::hl_gauss_target;

/// Backward `TD(λ, γ)` targets in `[-1.0, 1.0]` strictly along actually-played decisions.
/// Sibling / contrastive states MUST NEVER be inserted into `v_ema`.
pub fn compute_td_lambda_targets(
    v_ema: &[f32],
    bootstrap_value: f32,
    lambda: f32,
    gamma: f32,
) -> Vec<f32> {
    let n = v_ema.len();
    if n == 0 {
        return Vec::new();
    }
    let lambda = lambda.clamp(0.0, 1.0);
    let gamma = gamma.clamp(0.0, 1.0);
    let mut targets = vec![0.0f32; n];
    let mut g_next = (gamma * bootstrap_value).clamp(-1.0, 1.0);
    targets[n - 1] = g_next;
    for t in (0..n - 1).rev() {
        let v_next = v_ema[t + 1].clamp(-1.0, 1.0);
        let g_t = (gamma * ((1.0 - lambda) * v_next + lambda * g_next)).clamp(-1.0, 1.0);
        targets[t] = g_t;
        g_next = g_t;
    }
    targets
}

/// ReST (Reinforced Self-Training) outcome filter for policy distillation:
/// teacher episodes keep policy targets unconditionally; self-play episodes retain
/// `prior_weight` only on winning or above-threshold episodes.
#[inline]
pub fn rest_filter_prior_weight(
    step_prior_weight: f32,
    is_teacher: bool,
    is_win: bool,
    score: f32,
    min_score: f32,
) -> f32 {
    if is_teacher || is_win || score >= min_score {
        step_prior_weight
    } else {
        0.0
    }
}

/// Domain-agnostic flat transition stored in `ReplayRing`.
#[derive(Debug, Clone)]
pub struct Transition {
    pub bucket: usize,
    pub is_catastrophe: bool,
    pub entities: Vec<f32>,
    pub num_entities: usize,
    pub goal: Vec<f32>,
    pub actions: Vec<f32>,
    pub num_actions: usize,
    pub root_probs: Vec<f32>,
    /// `1.0` for full-beam policy-labeled steps, `0.0` for fast playout-cap / ReST-filtered steps.
    pub prior_weight: f32,
    pub is_sibling: bool,
    pub value_target: f32,
    pub hl_target: Vec<f32>,
    pub aux_targets: Vec<f32>,
    pub aux_masks: Vec<f32>,
}

impl Transition {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bucket: usize,
        is_catastrophe: bool,
        entities: Vec<f32>,
        num_entities: usize,
        goal: Vec<f32>,
        actions: Vec<f32>,
        num_actions: usize,
        root_probs: Vec<f32>,
        prior_weight: f32,
        is_sibling: bool,
        value_target: f32,
        value_bins: usize,
        aux_targets: Vec<f32>,
        aux_masks: Vec<f32>,
    ) -> Self {
        let value_target = value_target.clamp(-1.0, 1.0);
        Self {
            bucket,
            is_catastrophe,
            entities,
            num_entities,
            goal,
            actions,
            num_actions,
            root_probs,
            prior_weight,
            is_sibling,
            value_target,
            hl_target: hl_gauss_target(value_target, value_bins),
            aux_targets,
            aux_masks,
        }
    }

    #[inline]
    pub fn has_policy_target(&self) -> bool {
        self.prior_weight > 0.0
            && !self.is_sibling
            && self.num_actions > 0
            && !self.root_probs.is_empty()
    }
}

struct RingBucket {
    items: Vec<Transition>,
    prior_slots: Vec<usize>,
    prior_pos: Vec<usize>,
    cap: usize,
    cursor: usize,
}

impl RingBucket {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap.min(2048)),
            prior_slots: Vec::with_capacity(cap.min(512)),
            prior_pos: Vec::with_capacity(cap.min(2048)),
            cap: cap.max(1),
            cursor: 0,
        }
    }

    fn push(&mut self, item: Transition) {
        let has_prior = item.has_policy_target();
        if self.items.len() < self.cap {
            let slot = self.items.len();
            self.items.push(item);
            if has_prior {
                self.prior_pos.push(self.prior_slots.len());
                self.prior_slots.push(slot);
            } else {
                self.prior_pos.push(usize::MAX);
            }
        } else {
            let slot = self.cursor;
            let pos = self.prior_pos[slot];
            if pos != usize::MAX {
                let last_slot = self.prior_slots.pop().unwrap();
                if pos < self.prior_slots.len() {
                    self.prior_slots[pos] = last_slot;
                    self.prior_pos[last_slot] = pos;
                }
                self.prior_pos[slot] = usize::MAX;
            }
            self.items[slot] = item;
            if has_prior {
                self.prior_pos[slot] = self.prior_slots.len();
                self.prior_slots.push(slot);
            }
            self.cursor = (self.cursor + 1) % self.cap;
        }
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn has_prior(&self) -> bool {
        !self.prior_slots.is_empty()
    }

    fn sample<'a>(&'a self, rng: &mut SplitMix64) -> &'a Transition {
        let idx = rng.gen_range_usize(self.items.len());
        &self.items[idx]
    }

    fn sample_prior<'a>(&'a self, rng: &mut SplitMix64) -> &'a Transition {
        let p_idx = rng.gen_range_usize(self.prior_slots.len());
        &self.items[self.prior_slots[p_idx]]
    }
}

/// Packed GPU-ready training batch with fixed shape bucketing (`max_n` multiple of 16, fixed `max_a`)
/// so CUDA/CubeCL compiles and autotunes kernels once without shape-thrashing.
pub struct ReplayBatch {
    pub batch_size: usize,
    pub max_n: usize,
    pub max_a: usize,
    pub entity_dim: usize,
    pub action_dim: usize,
    pub goal_dim: usize,
    pub value_bins: usize,
    pub num_aux_heads: usize,
    pub entities: Vec<f32>,
    pub entity_mask: Vec<f32>,
    pub goal: Vec<f32>,
    pub actions: Vec<f32>,
    pub action_mask: Vec<f32>,
    pub target_probs: Vec<f32>,
    pub policy_mask: Vec<f32>,
    pub hl_targets: Vec<f32>,
    pub aux_targets: Vec<f32>,
    pub aux_masks: Vec<f32>,
    /// Active sample counts for `[prior, hl_value, aux]`.
    pub active_counts: [f32; 3],
}

/// Multi-bucket stratified ring replay with a capped catastrophe priority bucket (<= 5% of batch)
/// and >= 50% prior-labeled transition guarantee for KataGo Playout Cap training.
pub struct ReplayRing {
    buckets: Vec<RingBucket>,
    catastrophe: RingBucket,
    entity_dim: usize,
    action_dim: usize,
    goal_dim: usize,
    value_bins: usize,
    num_aux_heads: usize,
    max_recorded_actions: usize,
    catastrophe_max_pct: usize,
    max_n_high_water: usize,
}

impl ReplayRing {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_buckets: usize,
        cap_per_bucket: usize,
        entity_dim: usize,
        action_dim: usize,
        goal_dim: usize,
        value_bins: usize,
        num_aux_heads: usize,
        max_recorded_actions: usize,
    ) -> Self {
        let nb = num_buckets.max(1);
        Self {
            buckets: (0..nb).map(|_| RingBucket::new(cap_per_bucket)).collect(),
            catastrophe: RingBucket::new(cap_per_bucket),
            entity_dim,
            action_dim,
            goal_dim,
            value_bins,
            num_aux_heads,
            max_recorded_actions: max_recorded_actions.max(1),
            catastrophe_max_pct: 5,
            max_n_high_water: 0,
        }
    }

    pub fn push(&mut self, t: Transition) {
        // Record catastrophe transitions on non-hopeless states (avoid filling buffer with unwinnable junk).
        if t.is_catastrophe && !t.is_sibling && t.value_target >= -0.50 {
            self.catastrophe.push(t.clone());
        }
        let b_idx = t.bucket % self.buckets.len();
        self.buckets[b_idx].push(t);
    }

    pub fn len(&self) -> usize {
        self.buckets.iter().map(RingBucket::len).sum()
    }

    pub fn catastrophe_len(&self) -> usize {
        self.catastrophe.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.iter().all(RingBucket::is_empty) && self.catastrophe.is_empty()
    }

    pub fn sample_batch(&self, batch_size: usize, rng: &mut SplitMix64) -> ReplayBatch {
        self.sample_batch_with_min_n(batch_size, 0, rng)
    }

    /// Samples a batch with monotonic shape bucketing (`max_n` never shrinks below the observed
    /// high-water multiple of 16), preventing CubeCL/CUDA kernel recompilation churn.
    pub fn sample_batch_monotonic(
        &mut self,
        batch_size: usize,
        rng: &mut SplitMix64,
    ) -> ReplayBatch {
        let batch = self.sample_batch_with_min_n(batch_size, self.max_n_high_water, rng);
        self.max_n_high_water = self.max_n_high_water.max(batch.max_n);
        batch
    }

    /// Samples a batch guaranteeing `max_n >= min_max_n` (rounded up to a multiple of 16).
    pub fn sample_batch_with_min_n(
        &self,
        batch_size: usize,
        min_max_n: usize,
        rng: &mut SplitMix64,
    ) -> ReplayBatch {
        let non_empty: Vec<usize> = (0..self.buckets.len())
            .filter(|&i| !self.buckets[i].is_empty())
            .collect();
        let with_prior: Vec<usize> = (0..self.buckets.len())
            .filter(|&i| self.buckets[i].has_prior())
            .collect();
        let has_cat = !self.catastrophe.is_empty();
        assert!(
            !non_empty.is_empty() || has_cat,
            "cannot sample from empty ReplayRing"
        );

        let n_prior = if !with_prior.is_empty() {
            batch_size.div_ceil(2)
        } else {
            0
        };
        let n_cat = if has_cat {
            ((batch_size * self.catastrophe_max_pct) / 100).min(batch_size - n_prior)
        } else {
            0
        };
        let n_general = batch_size - n_prior - n_cat;

        let mut picked: Vec<&Transition> = Vec::with_capacity(batch_size);
        for i in 0..n_prior {
            picked.push(self.buckets[with_prior[i % with_prior.len()]].sample_prior(rng));
        }
        for _ in 0..n_cat {
            picked.push(self.catastrophe.sample(rng));
        }
        for i in 0..n_general {
            if !non_empty.is_empty() {
                picked.push(self.buckets[non_empty[i % non_empty.len()]].sample(rng));
            } else {
                picked.push(self.catastrophe.sample(rng));
            }
        }

        let raw_max_n = picked
            .iter()
            .map(|t| t.num_entities)
            .max()
            .unwrap_or(1)
            .max(min_max_n)
            .max(1);
        let max_n = raw_max_n.div_ceil(16) * 16;
        let max_a = self.max_recorded_actions;
        let b = picked.len();
        let ed = self.entity_dim;
        let ad = self.action_dim;
        let gd = self.goal_dim;
        let vb = self.value_bins;
        let ah = self.num_aux_heads;

        let mut entities = vec![0.0f32; b * max_n * ed];
        let mut entity_mask = vec![0.0f32; b * max_n];
        let mut goal = vec![0.0f32; b * gd];
        let mut actions = vec![0.0f32; b * max_a * ad];
        let mut action_mask = vec![0.0f32; b * max_a];
        let mut target_probs = vec![0.0f32; b * max_a];
        let mut policy_mask = vec![0.0f32; b];
        let mut hl_targets = vec![0.0f32; b * vb];
        let mut aux_targets = vec![0.0f32; b * ah];
        let mut aux_masks = vec![0.0f32; b * ah];
        let mut active_counts = [0.0f32; 3];
        active_counts[1] = b as f32;

        for (bi, tr) in picked.iter().enumerate() {
            let n_ent = tr.num_entities.min(max_n);
            if n_ent > 0 {
                let src_len = (n_ent * ed).min(tr.entities.len());
                let dst_off = bi * max_n * ed;
                entities[dst_off..dst_off + src_len].copy_from_slice(&tr.entities[..src_len]);
                entity_mask[bi * max_n..bi * max_n + n_ent].fill(1.0);
            } else {
                entity_mask[bi * max_n] = 1.0;
            }

            if gd > 0 && tr.goal.len() >= gd {
                goal[bi * gd..(bi + 1) * gd].copy_from_slice(&tr.goal[..gd]);
            }

            let n_act = tr.num_actions.min(tr.root_probs.len()).min(max_a);
            if n_act == 0 {
                // Keep slot 0 unmasked so log_softmax remains finite when policy_mask == 0.
                action_mask[bi * max_a] = 1.0;
            } else {
                let act_floats = (n_act * ad).min(tr.actions.len());
                let dst_off = bi * max_a * ad;
                actions[dst_off..dst_off + act_floats].copy_from_slice(&tr.actions[..act_floats]);
                action_mask[bi * max_a..bi * max_a + n_act].fill(1.0);
                target_probs[bi * max_a..bi * max_a + n_act]
                    .copy_from_slice(&tr.root_probs[..n_act]);
            }

            let pw = if n_act > 0 && !tr.is_sibling {
                tr.prior_weight.max(0.0)
            } else {
                0.0
            };
            policy_mask[bi] = pw;
            active_counts[0] += pw;

            if tr.hl_target.len() == vb {
                hl_targets[bi * vb..(bi + 1) * vb].copy_from_slice(&tr.hl_target);
            }
            if ah > 0 {
                let len = ah.min(tr.aux_targets.len()).min(tr.aux_masks.len());
                aux_targets[bi * ah..bi * ah + len].copy_from_slice(&tr.aux_targets[..len]);
                aux_masks[bi * ah..bi * ah + len].copy_from_slice(&tr.aux_masks[..len]);
                active_counts[2] += tr.aux_masks[..len].iter().sum::<f32>();
            }
        }

        ReplayBatch {
            batch_size: b,
            max_n,
            max_a,
            entity_dim: ed,
            action_dim: ad,
            goal_dim: gd,
            value_bins: vb,
            num_aux_heads: ah,
            entities,
            entity_mask,
            goal,
            actions,
            action_mask,
            target_probs,
            policy_mask,
            hl_targets,
            aux_targets,
            aux_masks,
            active_counts,
        }
    }
}

/// Depth-0 contrastive sibling pair from the same `BeamSearch` root state.
#[derive(Debug, Clone)]
pub struct SiblingPair {
    pub good_entities: Vec<f32>,
    pub good_num_entities: usize,
    pub bad_entities: Vec<f32>,
    pub bad_num_entities: usize,
    pub goal: Vec<f32>,
    pub delta_value: f32,
    pub delta_priority: f32,
}

/// Stacked `[good; bad]` batch (`2 * pair_count` rows) for single-pass GPU `L_rank`.
pub struct SiblingPairBatch {
    pub pair_count: usize,
    pub max_n: usize,
    pub entity_dim: usize,
    pub goal_dim: usize,
    pub entities: Vec<f32>,
    pub entity_mask: Vec<f32>,
    pub goal: Vec<f32>,
    pub delta_value: Vec<f32>,
    pub target_sign: Vec<f32>,
    pub sign_mask: Vec<f32>,
}

/// Compact ring buffer of Depth-0 contrastive sibling pairs for pairwise ranking loss `L_rank`.
pub struct SiblingPairReplay {
    items: Vec<SiblingPair>,
    cap: usize,
    cursor: usize,
    entity_dim: usize,
    goal_dim: usize,
    min_delta_value: f32,
    min_delta_priority: f32,
    max_n_high_water: usize,
}

impl SiblingPairReplay {
    pub fn new(
        cap: usize,
        entity_dim: usize,
        goal_dim: usize,
        min_delta_value: f32,
        min_delta_priority: f32,
    ) -> Self {
        Self {
            items: Vec::with_capacity(cap.min(4096)),
            cap: cap.max(1),
            cursor: 0,
            entity_dim,
            goal_dim,
            min_delta_value,
            min_delta_priority,
            max_n_high_water: 0,
        }
    }

    pub fn push(&mut self, pair: SiblingPair) -> bool {
        if !pair.delta_value.is_finite()
            || !pair.delta_priority.is_finite()
            || (pair.delta_value.abs() < self.min_delta_value
                && pair.delta_priority.abs() < self.min_delta_priority)
        {
            return false;
        }
        if self.items.len() < self.cap {
            self.items.push(pair);
        } else {
            self.items[self.cursor] = pair;
            self.cursor = (self.cursor + 1) % self.cap;
        }
        true
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn sample_batch(&self, pair_batch_size: usize, rng: &mut SplitMix64) -> SiblingPairBatch {
        self.sample_batch_with_min_n(pair_batch_size, 0, rng)
    }

    /// Samples a sibling-pair batch with monotonic shape bucketing (`max_n` never shrinks).
    pub fn sample_batch_monotonic(
        &mut self,
        pair_batch_size: usize,
        rng: &mut SplitMix64,
    ) -> SiblingPairBatch {
        let batch = self.sample_batch_with_min_n(pair_batch_size, self.max_n_high_water, rng);
        self.max_n_high_water = self.max_n_high_water.max(batch.max_n);
        batch
    }

    pub fn sample_batch_with_min_n(
        &self,
        pair_batch_size: usize,
        min_max_n: usize,
        rng: &mut SplitMix64,
    ) -> SiblingPairBatch {
        assert!(!self.items.is_empty(), "empty SiblingPairReplay");
        let p = pair_batch_size.max(1);
        let mut picked: Vec<&SiblingPair> = Vec::with_capacity(p);
        for _ in 0..p {
            picked.push(&self.items[rng.gen_range_usize(self.items.len())]);
        }

        let raw_max_n = picked
            .iter()
            .map(|pr| pr.good_num_entities.max(pr.bad_num_entities))
            .max()
            .unwrap_or(1)
            .max(min_max_n)
            .max(1);
        let max_n = raw_max_n.div_ceil(16) * 16;
        let total_rows = 2 * p;
        let ed = self.entity_dim;
        let gd = self.goal_dim;

        let mut entities = vec![0.0f32; total_rows * max_n * ed];
        let mut entity_mask = vec![0.0f32; total_rows * max_n];
        let mut goal = vec![0.0f32; total_rows * gd];
        let mut delta_value = Vec::with_capacity(p);
        let mut target_sign = Vec::with_capacity(p);
        let mut sign_mask = Vec::with_capacity(p);

        for (i, pr) in picked.iter().enumerate() {
            for (row, obs, n_obs) in [
                (i, &pr.good_entities, pr.good_num_entities),
                (p + i, &pr.bad_entities, pr.bad_num_entities),
            ] {
                let n = n_obs.min(max_n);
                if n > 0 {
                    let len = (n * ed).min(obs.len());
                    let off = row * max_n * ed;
                    entities[off..off + len].copy_from_slice(&obs[..len]);
                    entity_mask[row * max_n..row * max_n + n].fill(1.0);
                } else {
                    entity_mask[row * max_n] = 1.0;
                }
                if gd > 0 && pr.goal.len() >= gd {
                    goal[row * gd..(row + 1) * gd].copy_from_slice(&pr.goal[..gd]);
                }
            }
            delta_value.push(pr.delta_value);
            if pr.delta_priority > 1e-6 {
                target_sign.push(1.0);
                sign_mask.push(1.0);
            } else if pr.delta_priority < -1e-6 {
                target_sign.push(-1.0);
                sign_mask.push(1.0);
            } else {
                target_sign.push(0.0);
                sign_mask.push(0.0);
            }
        }

        SiblingPairBatch {
            pair_count: p,
            max_n,
            entity_dim: ed,
            goal_dim: gd,
            entities,
            entity_mask,
            goal,
            delta_value,
            target_sign,
            sign_mask,
        }
    }
}
