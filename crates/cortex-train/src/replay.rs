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

/// Minimum retained probability mass after action-cap truncation before suppressing policy loss.
pub(crate) const POLICY_CAP_MIN_MASS: f64 = 1e-12;

#[inline]
fn cmp_prob_desc_idx_asc(a: usize, pa: f32, b: usize, pb: f32) -> std::cmp::Ordering {
    // Normalize NaN payloads/signs to +NaN (so any NaN enters retained set and triggers
    // fail-closed suppression) and -0.0 to +0.0 (so zero ties break by original index).
    let pa = if pa.is_nan() {
        f32::NAN
    } else if pa == 0.0 {
        0.0
    } else {
        pa
    };
    let pb = if pb.is_nan() {
        f32::NAN
    } else if pb == 0.0 {
        0.0
    } else {
        pb
    };
    pb.total_cmp(&pa).then_with(|| a.cmp(&b))
}

/// Selects the top-`cap` highest-probability action indices from `probs` (tie-broken by lowest
/// original index, emitted in ascending original-index order in `scratch[..cap]`) without heap
/// allocation once `scratch` is warmed.
///
/// Returns `Some(sum)` when all retained probabilities are finite, non-negative, and have total
/// mass `> 1e-12`; otherwise returns `None` so callers suppress policy loss (`policy_mask = 0.0`).
#[inline]
pub(crate) fn select_top_k_action_indices(
    probs: &[f32],
    cap: usize,
    scratch: &mut Vec<usize>,
) -> Option<f64> {
    debug_assert!(cap > 0 && probs.len() > cap);
    scratch.clear();
    scratch.extend(0..probs.len());
    scratch.select_nth_unstable_by(cap - 1, |&a, &b| {
        cmp_prob_desc_idx_asc(a, probs[a], b, probs[b])
    });
    let kept = &mut scratch[..cap];
    kept.sort_unstable();

    let mut sum = 0.0f64;
    for &idx in kept.iter() {
        let p = probs[idx];
        if !p.is_finite() || p < 0.0 {
            return None;
        }
        sum += p as f64;
    }
    if sum.is_finite() && sum > POLICY_CAP_MIN_MASS {
        Some(sum)
    } else {
        None
    }
}

/// Reusable scratch buffers for zero-allocation steady-state `ReplayRing` and `SiblingPairReplay` sampling.
#[derive(Debug, Clone, Default)]
pub struct ReplayScratch {
    non_empty: Vec<usize>,
    with_prior: Vec<usize>,
    /// `(bucket_idx, item_idx)` where `bucket_idx == usize::MAX` selects the catastrophe bucket.
    picked: Vec<(usize, usize)>,
    /// Scratch index buffer for top-`max_a` action selection when `num_actions > max_a`.
    top_act_indices: Vec<usize>,
    sibling_picked: Vec<usize>,
}

impl ReplayScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Ensures `buf.len() == len` without zero-wiping existing initialized slots (zero heap
/// allocations once capacity >= `len`). Callers MUST overwrite every slot in `0..len` (including
/// any padding tails).
#[inline]
fn ensure_buf_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    } else {
        buf.truncate(len);
    }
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

    fn pack_picked(&self, max_n: usize, out: &mut ReplayBatch, scratch: &mut ReplayScratch) {
        let ReplayScratch {
            picked,
            top_act_indices,
            ..
        } = scratch;
        let max_a = self.max_recorded_actions;
        let b = picked.len();
        let ed = self.entity_dim;
        let ad = self.action_dim;
        let gd = self.goal_dim;
        let vb = self.value_bins;
        let ah = self.num_aux_heads;
        let ent_row_len = max_n * ed;
        let act_row_len = max_a * ad;

        ensure_buf_len(&mut out.entities, b * ent_row_len);
        ensure_buf_len(&mut out.entity_mask, b * max_n);
        ensure_buf_len(&mut out.goal, b * gd);
        ensure_buf_len(&mut out.actions, b * act_row_len);
        ensure_buf_len(&mut out.action_mask, b * max_a);
        ensure_buf_len(&mut out.target_probs, b * max_a);
        ensure_buf_len(&mut out.policy_mask, b);
        ensure_buf_len(&mut out.hl_targets, b * vb);
        ensure_buf_len(&mut out.aux_targets, b * ah);
        ensure_buf_len(&mut out.aux_masks, b * ah);
        let mut active_counts = [0.0f32; 3];
        active_counts[1] = b as f32;

        for (bi, &(b_idx, item_idx)) in picked.iter().enumerate() {
            let tr = if b_idx == usize::MAX {
                &self.catastrophe.items[item_idx]
            } else {
                &self.buckets[b_idx].items[item_idx]
            };

            let n_ent = tr.num_entities.min(max_n);
            let ent_off = bi * ent_row_len;
            let em_off = bi * max_n;
            if n_ent > 0 {
                let src_len = (n_ent * ed).min(tr.entities.len());
                out.entities[ent_off..ent_off + src_len].copy_from_slice(&tr.entities[..src_len]);
                if src_len < ent_row_len {
                    out.entities[ent_off + src_len..ent_off + ent_row_len].fill(0.0);
                }
                out.entity_mask[em_off..em_off + n_ent].fill(1.0);
                if n_ent < max_n {
                    out.entity_mask[em_off + n_ent..em_off + max_n].fill(0.0);
                }
            } else {
                out.entities[ent_off..ent_off + ent_row_len].fill(0.0);
                if max_n > 0 {
                    out.entity_mask[em_off] = 1.0;
                    if max_n > 1 {
                        out.entity_mask[em_off + 1..em_off + max_n].fill(0.0);
                    }
                }
            }

            if gd > 0 {
                let dst = &mut out.goal[bi * gd..(bi + 1) * gd];
                if tr.goal.len() >= gd {
                    dst.copy_from_slice(&tr.goal[..gd]);
                } else {
                    dst.fill(0.0);
                }
            }

            let n_avail = tr.num_actions.min(tr.root_probs.len());
            let act_off = bi * act_row_len;
            let am_off = bi * max_a;
            let pw = if n_avail == 0 {
                // Keep slot 0 unmasked so log_softmax remains finite when policy_mask == 0.
                out.actions[act_off..act_off + act_row_len].fill(0.0);
                out.action_mask[am_off] = 1.0;
                if max_a > 1 {
                    out.action_mask[am_off + 1..am_off + max_a].fill(0.0);
                }
                out.target_probs[am_off..am_off + max_a].fill(0.0);
                0.0
            } else if n_avail <= max_a {
                // Uncapped fast path: exact bitwise parity (no sorting or renormalization).
                let act_floats = (n_avail * ad).min(tr.actions.len());
                out.actions[act_off..act_off + act_floats]
                    .copy_from_slice(&tr.actions[..act_floats]);
                if act_floats < act_row_len {
                    out.actions[act_off + act_floats..act_off + act_row_len].fill(0.0);
                }
                out.action_mask[am_off..am_off + n_avail].fill(1.0);
                if n_avail < max_a {
                    out.action_mask[am_off + n_avail..am_off + max_a].fill(0.0);
                }
                out.target_probs[am_off..am_off + n_avail]
                    .copy_from_slice(&tr.root_probs[..n_avail]);
                if n_avail < max_a {
                    out.target_probs[am_off + n_avail..am_off + max_a].fill(0.0);
                }
                if !tr.is_sibling {
                    tr.prior_weight.max(0.0)
                } else {
                    0.0
                }
            } else {
                // Truncated path: retain top-`max_a` highest-prob actions (lowest-index tie-break)
                // and renormalize retained mass; suppress policy_mask if mass <= 1e-12 or invalid.
                let probs = &tr.root_probs[..n_avail];
                let sum_opt = select_top_k_action_indices(probs, max_a, top_act_indices);
                let kept = &top_act_indices[..max_a];
                if ad > 0 {
                    for (dst_i, &src_i) in kept.iter().enumerate() {
                        let dst_start = act_off + dst_i * ad;
                        let src_start = src_i.saturating_mul(ad);
                        let avail = tr.actions.len().saturating_sub(src_start).min(ad);
                        if avail > 0 {
                            out.actions[dst_start..dst_start + avail]
                                .copy_from_slice(&tr.actions[src_start..src_start + avail]);
                        }
                        if avail < ad {
                            out.actions[dst_start + avail..dst_start + ad].fill(0.0);
                        }
                    }
                }
                out.action_mask[am_off..am_off + max_a].fill(1.0);
                if let Some(sum) = sum_opt {
                    let inv = 1.0 / sum;
                    for (dst_i, &src_i) in kept.iter().enumerate() {
                        let p = probs[src_i];
                        out.target_probs[am_off + dst_i] = if p == 0.0 {
                            0.0
                        } else {
                            (p as f64 * inv) as f32
                        };
                    }
                    if !tr.is_sibling {
                        tr.prior_weight.max(0.0)
                    } else {
                        0.0
                    }
                } else {
                    out.target_probs[am_off..am_off + max_a].fill(0.0);
                    0.0
                }
            };
            out.policy_mask[bi] = pw;
            active_counts[0] += pw;

            if vb > 0 {
                let dst = &mut out.hl_targets[bi * vb..(bi + 1) * vb];
                if tr.hl_target.len() == vb {
                    dst.copy_from_slice(&tr.hl_target);
                } else {
                    dst.fill(0.0);
                }
            }
            if ah > 0 {
                let len = ah.min(tr.aux_targets.len()).min(tr.aux_masks.len());
                let off = bi * ah;
                out.aux_targets[off..off + len].copy_from_slice(&tr.aux_targets[..len]);
                out.aux_masks[off..off + len].copy_from_slice(&tr.aux_masks[..len]);
                if len < ah {
                    out.aux_targets[off + len..off + ah].fill(0.0);
                    out.aux_masks[off + len..off + ah].fill(0.0);
                }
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
        let ent_row_len = max_n * ed;

        ensure_buf_len(&mut out.entities, total_rows * ent_row_len);
        ensure_buf_len(&mut out.entity_mask, total_rows * max_n);
        ensure_buf_len(&mut out.goal, total_rows * gd);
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
                let off = row * ent_row_len;
                let em_off = row * max_n;
                if n > 0 {
                    let len = (n * ed).min(obs.len());
                    out.entities[off..off + len].copy_from_slice(&obs[..len]);
                    if len < ent_row_len {
                        out.entities[off + len..off + ent_row_len].fill(0.0);
                    }
                    out.entity_mask[em_off..em_off + n].fill(1.0);
                    if n < max_n {
                        out.entity_mask[em_off + n..em_off + max_n].fill(0.0);
                    }
                } else {
                    out.entities[off..off + ent_row_len].fill(0.0);
                    if max_n > 0 {
                        out.entity_mask[em_off] = 1.0;
                        if max_n > 1 {
                            out.entity_mask[em_off + 1..em_off + max_n].fill(0.0);
                        }
                    }
                }
                if gd > 0 {
                    let dst = &mut out.goal[row * gd..(row + 1) * gd];
                    if pr.goal.len() >= gd {
                        dst.copy_from_slice(&pr.goal[..gd]);
                    } else {
                        dst.fill(0.0);
                    }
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

#[cfg(test)]
mod wave32b_replay_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    #[ignore = "Wave 32B ReplayRing::pack_picked microbench: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-train wave32b_replay_pack_bench -- --ignored --nocapture"]
    fn wave32b_replay_pack_bench() {
        let batch_size = 512usize;
        let max_n = 64usize;
        let ed = 80usize;
        let ad = 64usize;
        let gd = 16usize;
        let vb = 51usize;
        let ah = 5usize;
        let max_a = 32usize;

        #[inline(never)]
        fn pack_picked_old_reset_zero(
            ring: &ReplayRing,
            max_n: usize,
            out: &mut ReplayBatch,
            scratch: &ReplayScratch,
        ) {
            let reset_zero = |buf: &mut Vec<f32>, len: usize| {
                buf.clear();
                buf.resize(len, 0.0);
            };
            let max_a = ring.max_recorded_actions;
            let b = scratch.picked.len();
            let ed = ring.entity_dim;
            let ad = ring.action_dim;
            let gd = ring.goal_dim;
            let vb = ring.value_bins;
            let ah = ring.num_aux_heads;

            reset_zero(&mut out.entities, b * max_n * ed);
            reset_zero(&mut out.entity_mask, b * max_n);
            reset_zero(&mut out.goal, b * gd);
            reset_zero(&mut out.actions, b * max_a * ad);
            reset_zero(&mut out.action_mask, b * max_a);
            reset_zero(&mut out.target_probs, b * max_a);
            reset_zero(&mut out.policy_mask, b);
            reset_zero(&mut out.hl_targets, b * vb);
            reset_zero(&mut out.aux_targets, b * ah);
            reset_zero(&mut out.aux_masks, b * ah);
            let mut active_counts = [0.0f32; 3];
            active_counts[1] = b as f32;

            for (bi, &(b_idx, item_idx)) in scratch.picked.iter().enumerate() {
                let tr = if b_idx == usize::MAX {
                    &ring.catastrophe.items[item_idx]
                } else {
                    &ring.buckets[b_idx].items[item_idx]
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
                    out.action_mask[bi * max_a] = 1.0;
                } else {
                    let act_floats = (n_act * ad).min(tr.actions.len());
                    let dst_off = bi * max_a * ad;
                    out.actions[dst_off..dst_off + act_floats]
                        .copy_from_slice(&tr.actions[..act_floats]);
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
                    out.aux_targets[bi * ah..bi * ah + len]
                        .copy_from_slice(&tr.aux_targets[..len]);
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

        for &n_ent in &[16usize, 32, 48] {
            let mut ring = ReplayRing::new(4, 256, ed, ad, gd, vb, ah, max_a);
            for i in 0..256 {
                let has_prior = i % 2 == 0;
                let n_act = if has_prior { 12 } else { 0 };
                ring.push(Transition::new(
                    i % 4,
                    i % 16 == 0,
                    vec![0.25 + (i as f32) * 1e-3; n_ent * ed],
                    n_ent,
                    vec![0.5; gd],
                    vec![0.1; n_act * ad],
                    n_act,
                    vec![1.0 / (n_act.max(1) as f32); n_act],
                    if has_prior { 1.0 } else { 0.0 },
                    false,
                    0.1,
                    vb,
                    vec![0.5; ah],
                    vec![1.0; ah],
                ));
            }
            let mut rng = SplitMix64::new(32_900 + n_ent as u64);
            let mut out = ReplayBatch::default();
            let mut scratch = ReplayScratch::new();
            // Warmup
            for _ in 0..5 {
                ring.sample_batch_with_min_n_into(batch_size, max_n, &mut rng, &mut out, &mut scratch);
            }
            let rounds = 15usize;
            let iters = 30usize;
            let mut old_us = Vec::with_capacity(rounds);
            let mut new_us = Vec::with_capacity(rounds);
            for _ in 0..rounds {
                let ta = Instant::now();
                for _ in 0..iters {
                    let raw = ring.pick_batch(batch_size, &mut rng, &mut scratch);
                    let mn = raw.max(max_n).max(1).div_ceil(16) * 16;
                    pack_picked_old_reset_zero(&ring, mn, &mut out, &scratch);
                    black_box(out.entities[0]);
                    black_box(out.entity_mask[max_n - 1]);
                }
                old_us.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tb = Instant::now();
                for _ in 0..iters {
                    ring.sample_batch_with_min_n_into(
                        batch_size,
                        max_n,
                        &mut rng,
                        &mut out,
                        &mut scratch,
                    );
                    black_box(out.entities[0]);
                    black_box(out.entity_mask[max_n - 1]);
                }
                new_us.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            old_us.sort_by(|a, b| a.total_cmp(b));
            new_us.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "  ReplayRing pack_picked (B={batch_size}, max_n={max_n}, ed={ed}, n_ent={n_ent:2}): old={:7.2} (med {:7.2}) -> new={:7.2} (med {:7.2}) us | {:.2}x (med {:.2}x)",
                old_us[0],
                old_us[rounds / 2],
                new_us[0],
                new_us[rounds / 2],
                old_us[0] / new_us[0],
                old_us[rounds / 2] / new_us[rounds / 2],
            );
        }
    }

    #[test]
    fn wave32b_pack_picked_and_pairs_bitwise_identical_with_dirty_reuse() {
        let ed = 16usize;
        let ad = 8usize;
        let gd = 4usize;
        let vb = 21usize;
        let ah = 3usize;
        let max_a = 12usize;

        let mut ring = ReplayRing::new(3, 64, ed, ad, gd, vb, ah, max_a);
        let mut pairs = SiblingPairReplay::new(64, ed, gd, 0.05, 0.05);

        // Include edge cases: n_ent=0, short entities, short goal, n_act=0, short actions,
        // short hl_target, short aux_targets/aux_masks, full rows.
        for i in 0..32usize {
            let n_ent = match i % 5 {
                0 => 0,
                1 => 1,
                2 => 7,
                3 => 16,
                _ => 29,
            };
            let ent_len = if i % 7 == 0 && n_ent > 0 {
                n_ent * ed - 3
            } else {
                n_ent * ed
            };
            let goal_len = if i % 6 == 0 { gd - 2 } else { gd };
            let n_act = match i % 4 {
                0 => 0,
                1 => 1,
                2 => 5,
                _ => max_a,
            };
            let act_len = if i % 8 == 0 && n_act > 0 {
                n_act * ad - 2
            } else {
                n_act * ad
            };
            let aux_len = if i % 5 == 0 { ah - 1 } else { ah };
            let mut tr = Transition::new(
                i % 3,
                i % 9 == 0,
                (0..ent_len).map(|k| ((i * 31 + k) as f32) * 0.01).collect(),
                n_ent,
                (0..goal_len).map(|k| (k as f32) + 0.5).collect(),
                (0..act_len).map(|k| (k as f32) * -0.1).collect(),
                n_act,
                (0..n_act).map(|_| 1.0 / (n_act.max(1) as f32)).collect(),
                if n_act > 0 { 1.0 } else { 0.0 },
                i % 11 == 0,
                ((i % 7) as f32 - 3.0) * 0.25,
                vb,
                (0..aux_len).map(|k| 0.2 * k as f32).collect(),
                vec![1.0; aux_len],
            );
            if i % 10 == 0 {
                tr.hl_target.truncate(vb - 2);
            }
            ring.push(tr);

            pairs.push(SiblingPair {
                good_entities: vec![1.25 + i as f32; ent_len],
                good_num_entities: n_ent,
                bad_entities: vec![-0.75; if i % 4 == 0 { 0 } else { 5 * ed }],
                bad_num_entities: if i % 4 == 0 { 0 } else { 5 },
                goal: vec![0.4; goal_len],
                delta_value: 0.5,
                delta_priority: if i % 3 == 0 { 0.3 } else if i % 3 == 1 { -0.3 } else { 0.0 },
            });
        }

        let poison = f32::from_bits(0x7FC0_1234); // quiet NaN payload to catch ANY missed slot!
        let mut reused = ReplayBatch {
            entities: vec![poison; 64 * 64 * ed],
            entity_mask: vec![poison; 64 * 64],
            goal: vec![poison; 64 * gd],
            actions: vec![poison; 64 * max_a * ad],
            action_mask: vec![poison; 64 * max_a],
            target_probs: vec![poison; 64 * max_a],
            policy_mask: vec![poison; 64],
            hl_targets: vec![poison; 64 * vb],
            aux_targets: vec![poison; 64 * ah],
            aux_masks: vec![poison; 64 * ah],
            ..ReplayBatch::default()
        };
        let mut scratch = ReplayScratch::new();

        for &(b, min_n, seed) in &[(32usize, 32usize, 101u64), (16, 48, 202), (48, 16, 303), (24, 32, 404)] {
            let mut rng_a = SplitMix64::new(seed);
            let mut rng_b = SplitMix64::new(seed);
            let fresh = ring.sample_batch_with_min_n(b, min_n, &mut rng_a);
            ring.sample_batch_with_min_n_into(b, min_n, &mut rng_b, &mut reused, &mut scratch);

            let assert_bits = |name: &str, a: &[f32], b: &[f32]| {
                assert_eq!(a.len(), b.len(), "{name} len mismatch");
                for (k, (&x, &y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{name}[{k}] bit mismatch: {x} vs {y}");
                }
            };
            assert_eq!(reused.batch_size, fresh.batch_size);
            assert_eq!(reused.max_n, fresh.max_n);
            assert_bits("entities", &reused.entities, &fresh.entities);
            assert_bits("entity_mask", &reused.entity_mask, &fresh.entity_mask);
            assert_bits("goal", &reused.goal, &fresh.goal);
            assert_bits("actions", &reused.actions, &fresh.actions);
            assert_bits("action_mask", &reused.action_mask, &fresh.action_mask);
            assert_bits("target_probs", &reused.target_probs, &fresh.target_probs);
            assert_bits("policy_mask", &reused.policy_mask, &fresh.policy_mask);
            assert_bits("hl_targets", &reused.hl_targets, &fresh.hl_targets);
            assert_bits("aux_targets", &reused.aux_targets, &fresh.aux_targets);
            assert_bits("aux_masks", &reused.aux_masks, &fresh.aux_masks);
            assert_bits("active_counts", &reused.active_counts, &fresh.active_counts);
        }

        let mut p_reused = SiblingPairBatch {
            entities: vec![poison; 64 * 64 * ed],
            entity_mask: vec![poison; 64 * 64],
            goal: vec![poison; 64 * gd],
            ..SiblingPairBatch::default()
        };
        for &(p, min_n, seed) in &[(16usize, 32usize, 505u64), (8, 48, 606), (24, 16, 707)] {
            let mut rng_a = SplitMix64::new(seed);
            let mut rng_b = SplitMix64::new(seed);
            let fresh = pairs.sample_batch_with_min_n(p, min_n, &mut rng_a);
            pairs.sample_batch_with_min_n_into(p, min_n, &mut rng_b, &mut p_reused, &mut scratch);
            for (name, a, b) in [
                ("pair.entities", p_reused.entities.as_slice(), fresh.entities.as_slice()),
                ("pair.entity_mask", p_reused.entity_mask.as_slice(), fresh.entity_mask.as_slice()),
                ("pair.goal", p_reused.goal.as_slice(), fresh.goal.as_slice()),
                ("pair.delta_value", p_reused.delta_value.as_slice(), fresh.delta_value.as_slice()),
                ("pair.target_sign", p_reused.target_sign.as_slice(), fresh.target_sign.as_slice()),
                ("pair.sign_mask", p_reused.sign_mask.as_slice(), fresh.sign_mask.as_slice()),
            ] {
                assert_eq!(a.len(), b.len(), "{name} len mismatch");
                for (k, (&x, &y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{name}[{k}] bit mismatch");
                }
            }
        }
    }

    #[test]
    fn wave41b_replay_cap_preserves_mass_alignment_ties_suppression_and_uncapped_parity() {
        let ed = 4usize;
        let ad = 4usize; // [action_id, actor_idx, target_idx, q_target]
        let gd = 2usize;
        let vb = 11usize;
        let ah = 0usize;
        let max_a = 32usize;

        let make_features = |n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n * ad);
            for i in 0..n {
                v.push(i as f32); // action_id
                v.push((i % 7) as f32 + 10.0); // actor_idx
                v.push((i / 7) as f32 + 100.0); // target_idx
                v.push(-0.5 + i as f32 * 0.02); // q_target
            }
            v
        };

        let sample_single = |tr: Transition, cap: usize| -> ReplayBatch {
            let mut ring = ReplayRing::new(1, 4, ed, ad, gd, vb, ah, cap);
            ring.push(tr);
            let mut rng = SplitMix64::new(0x41B0_0001);
            ring.sample_batch(1, &mut rng)
        };

        // 1. 64 equal-probability actions capped at 32 -> retained sum == 1.0, indices 0..32.
        {
            let n = 64usize;
            let tr = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                make_features(n),
                n,
                vec![1.0 / n as f32; n],
                1.0,
                false,
                0.2,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let batch = sample_single(tr, max_a);
            assert_eq!(batch.policy_mask[0], 1.0);
            assert_eq!(batch.active_counts[0], 1.0);
            let sum: f32 = batch.target_probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "expected mass 1.0, got {sum}");
            for slot in 0..max_a {
                assert_eq!(batch.action_mask[slot], 1.0);
                assert!((batch.target_probs[slot] - (1.0 / 32.0)).abs() < 1e-6);
                assert_eq!(batch.actions[slot * ad], slot as f32);
                assert_eq!(batch.actions[slot * ad + 1], (slot % 7) as f32 + 10.0);
                assert_eq!(batch.actions[slot * ad + 2], (slot / 7) as f32 + 100.0);
                assert_eq!(batch.actions[slot * ad + 3], -0.5 + slot as f32 * 0.02);
            }
        }

        // 2. Dominant last action at index 63 capped at 32 -> retained & aligned with features.
        {
            let n = 64usize;
            let mut probs = vec![0.1f32 / 63.0; n];
            probs[63] = 0.9;
            let tr = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                make_features(n),
                n,
                probs.clone(),
                1.0,
                false,
                0.3,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let batch = sample_single(tr, max_a);
            assert_eq!(batch.policy_mask[0], 1.0);
            let sum: f32 = batch.target_probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "expected mass 1.0, got {sum}");

            // Kept indices: 0..31 plus 63 (ascending original-index order -> 63 is at slot 31).
            let dom_slot = 31usize;
            assert_eq!(batch.actions[dom_slot * ad], 63.0);
            assert_eq!(batch.actions[dom_slot * ad + 1], (63 % 7) as f32 + 10.0);
            assert_eq!(batch.actions[dom_slot * ad + 2], (63 / 7) as f32 + 100.0);
            assert_eq!(batch.actions[dom_slot * ad + 3], -0.5 + 63.0 * 0.02);
            let expected_sum = 0.9f64 + 31.0 * ((0.1f32 / 63.0) as f64);
            let expected_dom_p = (0.9f64 / expected_sum) as f32;
            assert!((batch.target_probs[dom_slot] - expected_dom_p).abs() < 1e-6);
            assert!(batch.target_probs[dom_slot] > 0.94);
        }

        // 3. Deterministic tie-break by lowest original index (including -0.0 vs +0.0).
        {
            let probs = vec![0.05, 0.25, 0.25, 0.25, 0.15, 0.05];
            let tr = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                make_features(probs.len()),
                probs.len(),
                probs,
                1.0,
                false,
                0.0,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let batch = sample_single(tr, 2);
            assert_eq!(batch.policy_mask[0], 1.0);
            assert_eq!(batch.actions[0], 1.0);
            assert_eq!(batch.actions[ad], 2.0);
            assert!((batch.target_probs[0] - 0.5).abs() < 1e-6);
            assert!((batch.target_probs[1] - 0.5).abs() < 1e-6);

            // -0.0 at index 0 ties with +0.0 at index 1 and 2; action 3 has mass 1.0 -> keep [0, 3].
            let neg_zero_probs = vec![-0.0f32, 0.0, 0.0, 1.0];
            let tr_z = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                make_features(4),
                4,
                neg_zero_probs,
                1.0,
                false,
                0.0,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let batch_z = sample_single(tr_z, 2);
            assert_eq!(batch_z.policy_mask[0], 1.0);
            assert_eq!(batch_z.actions[0], 0.0);
            assert_eq!(batch_z.actions[ad], 3.0);
            assert_eq!(batch_z.target_probs[0].to_bits(), 0.0f32.to_bits());
            assert_eq!(batch_z.target_probs[1], 1.0);
        }

        // 4. Zero-mass / subnormal / NaN / -NaN / +Inf / negative retained mass -> suppressed.
        let bad_cases: [Vec<f32>; 6] = [
            vec![0.0; 64],
            vec![1e-40; 64],
            vec![1e-14; 64],
            {
                let mut v = vec![1.0 / 64.0; 64];
                v[50] = f32::NAN;
                v
            },
            {
                let mut v = vec![1.0 / 64.0; 64];
                v[50] = -f32::NAN;
                v
            },
            {
                let mut v = vec![-0.2; 64];
                v[0] = 0.5;
                v
            },
        ];
        for (ci, probs) in bad_cases.into_iter().enumerate() {
            let tr = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                make_features(64),
                64,
                probs,
                1.0,
                false,
                0.0,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let batch = sample_single(tr, max_a);
            assert_eq!(
                batch.policy_mask[0], 0.0,
                "bad case {ci} must suppress policy_mask"
            );
            assert_eq!(batch.active_counts[0], 0.0, "bad case {ci} active_counts");
            assert!(
                batch.target_probs.iter().all(|&p| p == 0.0),
                "bad case {ci} must zero target_probs"
            );
            assert!(
                batch.action_mask.iter().all(|&m| m == 1.0),
                "bad case {ci} keeps action_mask finite"
            );
        }

        // 5. Empty row & uncapped (`n_actions <= max_a`) bitwise parity (no sorting/renorm).
        {
            let empty_tr = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                Vec::new(),
                0,
                Vec::new(),
                1.0,
                false,
                0.0,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let eb = sample_single(empty_tr, 4);
            assert_eq!(eb.policy_mask[0], 0.0);
            assert_eq!(eb.action_mask, vec![1.0, 0.0, 0.0, 0.0]);
            assert_eq!(eb.target_probs, vec![0.0, 0.0, 0.0, 0.0]);

            // Uncapped with deliberately unnormalized, unsorted probabilities -> bit-exact parity.
            let raw_probs = vec![0.1234567_f32, 0.4567891_f32, 0.2345678_f32];
            let uncapped_tr = Transition::new(
                0,
                false,
                vec![1.0; ed],
                1,
                vec![0.5; gd],
                make_features(3),
                3,
                raw_probs.clone(),
                1.0,
                false,
                0.0,
                vb,
                Vec::new(),
                Vec::new(),
            );
            let ub = sample_single(uncapped_tr, 4);
            assert_eq!(ub.policy_mask[0], 1.0);
            assert_eq!(ub.action_mask, vec![1.0, 1.0, 1.0, 0.0]);
            for i in 0..3 {
                assert_eq!(ub.target_probs[i].to_bits(), raw_probs[i].to_bits());
                assert_eq!(ub.actions[i * ad], i as f32);
            }
            assert_eq!(ub.target_probs[3].to_bits(), 0.0f32.to_bits());
        }

        // 6. Dirty-buffer reuse & steady-state zero-reallocation under truncation.
        {
            let mut ring = ReplayRing::new(2, 64, ed, ad, gd, vb, ah, max_a);
            for i in 0..32usize {
                let n = if i % 3 == 0 {
                    0
                } else if i % 3 == 1 {
                    16
                } else {
                    64
                };
                let probs = if n == 64 {
                    let mut p = vec![0.05 / 63.0; 64];
                    p[63 - (i % 8)] = 0.95;
                    p
                } else {
                    vec![1.0 / n.max(1) as f32; n]
                };
                ring.push(Transition::new(
                    i % 2,
                    false,
                    vec![1.0; ed],
                    1,
                    vec![0.5; gd],
                    make_features(n),
                    n,
                    probs,
                    if n > 0 { 1.0 } else { 0.0 },
                    false,
                    0.1,
                    vb,
                    Vec::new(),
                    Vec::new(),
                ));
            }

            let poison = f32::from_bits(0x7FC0_41B0);
            let mut out = ReplayBatch {
                entities: vec![poison; 64 * 16 * ed],
                entity_mask: vec![poison; 64 * 16],
                goal: vec![poison; 64 * gd],
                actions: vec![poison; 64 * max_a * ad],
                action_mask: vec![poison; 64 * max_a],
                target_probs: vec![poison; 64 * max_a],
                policy_mask: vec![poison; 64],
                hl_targets: vec![poison; 64 * vb],
                ..ReplayBatch::default()
            };
            let mut scratch = ReplayScratch::new();

            // Warm up and verify bitwise parity vs fresh allocation.
            let mut rng_a = SplitMix64::new(0x41B0_9999);
            let mut rng_b = SplitMix64::new(0x41B0_9999);
            let fresh = ring.sample_batch_with_min_n(32, 16, &mut rng_a);
            ring.sample_batch_with_min_n_into(32, 16, &mut rng_b, &mut out, &mut scratch);
            assert_eq!(out.actions.len(), fresh.actions.len());
            for (a, b) in out.actions.iter().zip(&fresh.actions) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in out.target_probs.iter().zip(&fresh.target_probs) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in out.policy_mask.iter().zip(&fresh.policy_mask) {
                assert_eq!(a.to_bits(), b.to_bits());
            }

            // Record warmed pointers/capacities; 100 consecutive truncated calls must not reallocate.
            let top_ptr = scratch.top_act_indices.as_ptr();
            let top_cap = scratch.top_act_indices.capacity();
            let act_ptr = out.actions.as_ptr();
            let prob_ptr = out.target_probs.as_ptr();
            assert!(top_cap >= 64);
            for _ in 0..100 {
                ring.sample_batch_with_min_n_into(32, 16, &mut rng_b, &mut out, &mut scratch);
                ring.sample_batch_monotonic_window_into(32, &mut rng_b, &mut out, &mut scratch);
            }
            assert_eq!(scratch.top_act_indices.as_ptr(), top_ptr);
            assert_eq!(scratch.top_act_indices.capacity(), top_cap);
            assert_eq!(out.actions.as_ptr(), act_ptr);
            assert_eq!(out.target_probs.as_ptr(), prob_ptr);
        }
    }
}
