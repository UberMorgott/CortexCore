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
            let next = self.cursor + 1;
            self.cursor = if next == self.cap { 0 } else { next };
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

    fn sample_index(&self, rng: &mut SplitMix64) -> usize {
        rng.gen_range_usize(self.items.len())
    }

    fn sample_prior_index(&self, rng: &mut SplitMix64) -> usize {
        let p_idx = rng.gen_range_usize(self.prior_slots.len());
        self.prior_slots[p_idx]
    }
}

/// Reusable scratch buffers for zero-allocation steady-state `ReplayRing` and `SiblingPairReplay` sampling.
#[derive(Debug, Clone, Default)]
pub struct ReplayScratch {
    non_empty: Vec<usize>,
    with_prior: Vec<usize>,
    /// `(bucket_idx, item_idx)` where `bucket_idx == usize::MAX` selects the catastrophe bucket.
    picked: Vec<(usize, usize)>,
    sibling_picked: Vec<usize>,
}

impl ReplayScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

#[inline]
fn reset_zero_buf(buf: &mut Vec<f32>, len: usize) {
    buf.clear();
    buf.resize(len, 0.0);
}

const ROLLING_MAX_N_WINDOW: usize = 64;

/// Packed GPU-ready training batch with fixed shape bucketing (`max_n` multiple of 16, fixed `max_a`)
/// so CUDA/CubeCL compiles and autotunes kernels once without shape-thrashing.
#[derive(Default)]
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
    max_n_window: [usize; ROLLING_MAX_N_WINDOW],
    max_n_window_len: usize,
    max_n_window_cursor: usize,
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
            max_n_window: [0; ROLLING_MAX_N_WINDOW],
            max_n_window_len: 0,
            max_n_window_cursor: 0,
        }
    }

    pub fn push(&mut self, t: Transition) {
        // Record catastrophe transitions on non-hopeless states (avoid filling buffer with unwinnable junk).
        if t.is_catastrophe && !t.is_sibling && t.value_target >= -0.50 {
            self.catastrophe.push(t.clone());
        }
        let n_buckets = self.buckets.len();
        let b_idx = if t.bucket < n_buckets {
            t.bucket
        } else {
            t.bucket % n_buckets
        };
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

    /// Zero-allocation steady-state variant of [`ReplayRing::sample_batch`].
    pub fn sample_batch_into(
        &self,
        batch_size: usize,
        rng: &mut SplitMix64,
        out: &mut ReplayBatch,
        scratch: &mut ReplayScratch,
    ) {
        self.sample_batch_with_min_n_into(batch_size, 0, rng, out, scratch);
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

    /// Opt-in rolling-window monotonic bucketing: tracks the last 64 raw sampled batch maxima
    /// and rounds their maximum up to a multiple of 16 so transient entity spikes decay gracefully.
    pub fn sample_batch_monotonic_window(
        &mut self,
        batch_size: usize,
        rng: &mut SplitMix64,
    ) -> ReplayBatch {
        let mut out = ReplayBatch::default();
        let mut scratch = ReplayScratch::new();
        self.sample_batch_monotonic_window_into(batch_size, rng, &mut out, &mut scratch);
        out
    }

    /// Zero-allocation steady-state variant of [`ReplayRing::sample_batch_monotonic_window`].
    pub fn sample_batch_monotonic_window_into(
        &mut self,
        batch_size: usize,
        rng: &mut SplitMix64,
        out: &mut ReplayBatch,
        scratch: &mut ReplayScratch,
    ) {
        let raw_max_n = self.pick_batch(batch_size, rng, scratch);
        self.max_n_window[self.max_n_window_cursor] = raw_max_n;
        let next = self.max_n_window_cursor + 1;
        self.max_n_window_cursor = if next == ROLLING_MAX_N_WINDOW { 0 } else { next };
        if self.max_n_window_len < ROLLING_MAX_N_WINDOW {
            self.max_n_window_len += 1;
        }
        let win_max = self.max_n_window[..self.max_n_window_len]
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1);
        let max_n = win_max.div_ceil(16) * 16;
        self.pack_picked(max_n, out, scratch);
    }

    /// Samples a batch guaranteeing `max_n >= min_max_n` (rounded up to a multiple of 16).
    pub fn sample_batch_with_min_n(
        &self,
        batch_size: usize,
        min_max_n: usize,
        rng: &mut SplitMix64,
    ) -> ReplayBatch {
        let mut out = ReplayBatch::default();
        let mut scratch = ReplayScratch::new();
        self.sample_batch_with_min_n_into(batch_size, min_max_n, rng, &mut out, &mut scratch);
        out
    }

    /// Zero-allocation steady-state variant of [`ReplayRing::sample_batch_with_min_n`] reusing
    /// all 10 `ReplayBatch` buffers and `ReplayScratch` with bitwise-identical RNG/sample outputs.
    pub fn sample_batch_with_min_n_into(
        &self,
        batch_size: usize,
        min_max_n: usize,
        rng: &mut SplitMix64,
        out: &mut ReplayBatch,
        scratch: &mut ReplayScratch,
    ) {
        let raw_max_n = self.pick_batch(batch_size, rng, scratch);
        let max_n = raw_max_n.max(min_max_n).max(1).div_ceil(16) * 16;
        self.pack_picked(max_n, out, scratch);
    }

    fn pick_batch(
        &self,
        batch_size: usize,
        rng: &mut SplitMix64,
        scratch: &mut ReplayScratch,
    ) -> usize {
        scratch.non_empty.clear();
        scratch.with_prior.clear();
        for (i, bucket) in self.buckets.iter().enumerate() {
            if !bucket.is_empty() {
                scratch.non_empty.push(i);
            }
            if bucket.has_prior() {
                scratch.with_prior.push(i);
            }
        }
        let has_cat = !self.catastrophe.is_empty();
        assert!(
            !scratch.non_empty.is_empty() || has_cat,
            "cannot sample from empty ReplayRing"
        );

        let n_prior = if !scratch.with_prior.is_empty() {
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

        scratch.picked.clear();
        scratch.picked.reserve(batch_size);
        let mut raw_max_n = 1usize;

        if n_prior > 0 {
            let mut wp_idx = 0usize;
            let wp_len = scratch.with_prior.len();
            for _ in 0..n_prior {
                let b_idx = scratch.with_prior[wp_idx];
                wp_idx += 1;
                if wp_idx == wp_len {
                    wp_idx = 0;
                }
                let item_idx = self.buckets[b_idx].sample_prior_index(rng);
                raw_max_n = raw_max_n.max(self.buckets[b_idx].items[item_idx].num_entities);
                scratch.picked.push((b_idx, item_idx));
            }
        }
        for _ in 0..n_cat {
            let item_idx = self.catastrophe.sample_index(rng);
            raw_max_n = raw_max_n.max(self.catastrophe.items[item_idx].num_entities);
            scratch.picked.push((usize::MAX, item_idx));
        }
        if !scratch.non_empty.is_empty() {
            let mut ne_idx = 0usize;
            let ne_len = scratch.non_empty.len();
            for _ in 0..n_general {
                let b_idx = scratch.non_empty[ne_idx];
                ne_idx += 1;
                if ne_idx == ne_len {
                    ne_idx = 0;
                }
                let item_idx = self.buckets[b_idx].sample_index(rng);
                raw_max_n = raw_max_n.max(self.buckets[b_idx].items[item_idx].num_entities);
                scratch.picked.push((b_idx, item_idx));
            }
        } else {
            for _ in 0..n_general {
                let item_idx = self.catastrophe.sample_index(rng);
                raw_max_n = raw_max_n.max(self.catastrophe.items[item_idx].num_entities);
                scratch.picked.push((usize::MAX, item_idx));
            }
        }
        raw_max_n
    }

    fn pack_picked(&self, max_n: usize, out: &mut ReplayBatch, scratch: &ReplayScratch) {
        let max_a = self.max_recorded_actions;
        let b = scratch.picked.len();
        let ed = self.entity_dim;
        let ad = self.action_dim;
        let gd = self.goal_dim;
        let vb = self.value_bins;
        let ah = self.num_aux_heads;

        reset_zero_buf(&mut out.entities, b * max_n * ed);
        reset_zero_buf(&mut out.entity_mask, b * max_n);
        reset_zero_buf(&mut out.goal, b * gd);
        reset_zero_buf(&mut out.actions, b * max_a * ad);
        reset_zero_buf(&mut out.action_mask, b * max_a);
        reset_zero_buf(&mut out.target_probs, b * max_a);
        reset_zero_buf(&mut out.policy_mask, b);
        reset_zero_buf(&mut out.hl_targets, b * vb);
        reset_zero_buf(&mut out.aux_targets, b * ah);
        reset_zero_buf(&mut out.aux_masks, b * ah);
        let mut active_counts = [0.0f32; 3];
        active_counts[1] = b as f32;

        for (bi, &(b_idx, item_idx)) in scratch.picked.iter().enumerate() {
            let tr = if b_idx == usize::MAX {
                &self.catastrophe.items[item_idx]
            } else {
                &self.buckets[b_idx].items[item_idx]
            };

            let n_ent = tr.num_entities.min(max_n);
            if n_ent > 0 {
                let src_len = (n_ent * ed).min(tr.entities.len());
                let dst_off = bi * max_n * ed;
                out.entities[dst_off..dst_off + src_len].copy_from_slice(&tr.entities[..src_len]);
                out.entity_mask[bi * max_n..bi * max_n + n_ent].fill(1.0);
            } else {
                out.entity_mask[bi * max_n] = 1.0;
            }

            if gd > 0 && tr.goal.len() >= gd {
                out.goal[bi * gd..(bi + 1) * gd].copy_from_slice(&tr.goal[..gd]);
            }

            let n_act = tr.num_actions.min(tr.root_probs.len()).min(max_a);
            if n_act == 0 {
                // Keep slot 0 unmasked so log_softmax remains finite when policy_mask == 0.
                out.action_mask[bi * max_a] = 1.0;
            } else {
                let act_floats = (n_act * ad).min(tr.actions.len());
                let dst_off = bi * max_a * ad;
                out.actions[dst_off..dst_off + act_floats].copy_from_slice(&tr.actions[..act_floats]);
                out.action_mask[bi * max_a..bi * max_a + n_act].fill(1.0);
                out.target_probs[bi * max_a..bi * max_a + n_act]
                    .copy_from_slice(&tr.root_probs[..n_act]);
            }

            let pw = if n_act > 0 && !tr.is_sibling {
                tr.prior_weight.max(0.0)
            } else {
                0.0
            };
            out.policy_mask[bi] = pw;
            active_counts[0] += pw;

            if tr.hl_target.len() == vb {
                out.hl_targets[bi * vb..(bi + 1) * vb].copy_from_slice(&tr.hl_target);
            }
            if ah > 0 {
                let len = ah.min(tr.aux_targets.len()).min(tr.aux_masks.len());
                out.aux_targets[bi * ah..bi * ah + len].copy_from_slice(&tr.aux_targets[..len]);
                out.aux_masks[bi * ah..bi * ah + len].copy_from_slice(&tr.aux_masks[..len]);
                active_counts[2] += tr.aux_masks[..len].iter().sum::<f32>();
            }
        }

        out.batch_size = b;
        out.max_n = max_n;
        out.max_a = max_a;
        out.entity_dim = ed;
        out.action_dim = ad;
        out.goal_dim = gd;
        out.value_bins = vb;
        out.num_aux_heads = ah;
        out.active_counts = active_counts;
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
#[derive(Default)]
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
    max_n_window: [usize; ROLLING_MAX_N_WINDOW],
    max_n_window_len: usize,
    max_n_window_cursor: usize,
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
            max_n_window: [0; ROLLING_MAX_N_WINDOW],
            max_n_window_len: 0,
            max_n_window_cursor: 0,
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
            let next = self.cursor + 1;
            self.cursor = if next == self.cap { 0 } else { next };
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

    /// Zero-allocation steady-state variant of [`SiblingPairReplay::sample_batch`].
    pub fn sample_batch_into(
        &self,
        pair_batch_size: usize,
        rng: &mut SplitMix64,
        out: &mut SiblingPairBatch,
        scratch: &mut ReplayScratch,
    ) {
        self.sample_batch_with_min_n_into(pair_batch_size, 0, rng, out, scratch);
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

    /// Opt-in rolling-window monotonic bucketing over the last 64 raw sampled pair maxima.
    pub fn sample_batch_monotonic_window(
        &mut self,
        pair_batch_size: usize,
        rng: &mut SplitMix64,
    ) -> SiblingPairBatch {
        let mut out = SiblingPairBatch::default();
        let mut scratch = ReplayScratch::new();
        self.sample_batch_monotonic_window_into(pair_batch_size, rng, &mut out, &mut scratch);
        out
    }

    /// Zero-allocation steady-state variant of [`SiblingPairReplay::sample_batch_monotonic_window`].
    pub fn sample_batch_monotonic_window_into(
        &mut self,
        pair_batch_size: usize,
        rng: &mut SplitMix64,
        out: &mut SiblingPairBatch,
        scratch: &mut ReplayScratch,
    ) {
        let raw_max_n = self.pick_pairs(pair_batch_size, rng, scratch);
        self.max_n_window[self.max_n_window_cursor] = raw_max_n;
        let next = self.max_n_window_cursor + 1;
        self.max_n_window_cursor = if next == ROLLING_MAX_N_WINDOW { 0 } else { next };
        if self.max_n_window_len < ROLLING_MAX_N_WINDOW {
            self.max_n_window_len += 1;
        }
        let win_max = self.max_n_window[..self.max_n_window_len]
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1);
        let max_n = win_max.div_ceil(16) * 16;
        self.pack_pairs(max_n, out, scratch);
    }

    pub fn sample_batch_with_min_n(
        &self,
        pair_batch_size: usize,
        min_max_n: usize,
        rng: &mut SplitMix64,
    ) -> SiblingPairBatch {
        let mut out = SiblingPairBatch::default();
        let mut scratch = ReplayScratch::new();
        self.sample_batch_with_min_n_into(pair_batch_size, min_max_n, rng, &mut out, &mut scratch);
        out
    }

    /// Zero-allocation steady-state variant of [`SiblingPairReplay::sample_batch_with_min_n`].
    pub fn sample_batch_with_min_n_into(
        &self,
        pair_batch_size: usize,
        min_max_n: usize,
        rng: &mut SplitMix64,
        out: &mut SiblingPairBatch,
        scratch: &mut ReplayScratch,
    ) {
        let raw_max_n = self.pick_pairs(pair_batch_size, rng, scratch);
        let max_n = raw_max_n.max(min_max_n).max(1).div_ceil(16) * 16;
        self.pack_pairs(max_n, out, scratch);
    }

    fn pick_pairs(
        &self,
        pair_batch_size: usize,
        rng: &mut SplitMix64,
        scratch: &mut ReplayScratch,
    ) -> usize {
        assert!(!self.items.is_empty(), "empty SiblingPairReplay");
        let p = pair_batch_size.max(1);
        scratch.sibling_picked.clear();
        scratch.sibling_picked.reserve(p);
        let mut raw_max_n = 1usize;
        for _ in 0..p {
            let idx = rng.gen_range_usize(self.items.len());
            let pr = &self.items[idx];
            raw_max_n = raw_max_n.max(pr.good_num_entities.max(pr.bad_num_entities));
            scratch.sibling_picked.push(idx);
        }
        raw_max_n
    }

    fn pack_pairs(&self, max_n: usize, out: &mut SiblingPairBatch, scratch: &ReplayScratch) {
        let p = scratch.sibling_picked.len();
        let total_rows = 2 * p;
        let ed = self.entity_dim;
        let gd = self.goal_dim;

        reset_zero_buf(&mut out.entities, total_rows * max_n * ed);
        reset_zero_buf(&mut out.entity_mask, total_rows * max_n);
        reset_zero_buf(&mut out.goal, total_rows * gd);
        out.delta_value.clear();
        out.delta_value.reserve(p);
        out.target_sign.clear();
        out.target_sign.reserve(p);
        out.sign_mask.clear();
        out.sign_mask.reserve(p);

        for (i, &idx) in scratch.sibling_picked.iter().enumerate() {
            let pr = &self.items[idx];
            for (row, obs, n_obs) in [
                (i, &pr.good_entities, pr.good_num_entities),
                (p + i, &pr.bad_entities, pr.bad_num_entities),
            ] {
                let n = n_obs.min(max_n);
                if n > 0 {
                    let len = (n * ed).min(obs.len());
                    let off = row * max_n * ed;
                    out.entities[off..off + len].copy_from_slice(&obs[..len]);
                    out.entity_mask[row * max_n..row * max_n + n].fill(1.0);
                } else {
                    out.entity_mask[row * max_n] = 1.0;
                }
                if gd > 0 && pr.goal.len() >= gd {
                    out.goal[row * gd..(row + 1) * gd].copy_from_slice(&pr.goal[..gd]);
                }
            }
            out.delta_value.push(pr.delta_value);
            if pr.delta_priority > 1e-6 {
                out.target_sign.push(1.0);
                out.sign_mask.push(1.0);
            } else if pr.delta_priority < -1e-6 {
                out.target_sign.push(-1.0);
                out.sign_mask.push(1.0);
            } else {
                out.target_sign.push(0.0);
                out.sign_mask.push(0.0);
            }
        }

        out.pair_count = p;
        out.max_n = max_n;
        out.entity_dim = ed;
        out.goal_dim = gd;
    }
}
