//! Overlapped Rayon CPU self-play + async trainer pipeline, CPU↔GPU load balancer,
//! and `CpuNet` micro-benchmark harness.

use std::time::Instant;

use cortex_env::{Env, Evaluator, FeatureEncoder, SplitMix64};
use cortex_nn::{CpuNet, CpuScratch, SimdTier};
use cortex_search::{BeamConfig, BeamScratch, BeamSearch, RootActionStat, SearchResult};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Default bounded channel depth for `BatchPrefetcher` (overlaps CPU batch packing with GPU step).
pub const DEFAULT_PREFETCH_DEPTH: usize = 2;

use crate::replay::{
    ReplayRing, SiblingPair, SiblingPairReplay, Transition, compute_td_lambda_targets,
    rest_filter_prior_weight, select_top_k_action_indices,
};

#[derive(Debug, Clone, Copy)]
pub struct SelfPlayConfig {
    pub max_steps: usize,
    pub td_lambda: f32,
    pub gamma: f32,
    pub value_scale: f32,
    pub value_bins: usize,
    pub rest_min_score: f32,
    pub is_teacher: bool,
    pub min_sibling_delta_val: f32,
    pub min_sibling_delta_pri: f32,
    pub max_recorded_actions: usize,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        Self {
            max_steps: 64,
            td_lambda: 0.85,
            gamma: 0.99,
            value_scale: 100.0,
            value_bins: 51,
            rest_min_score: 38.0,
            is_teacher: false,
            min_sibling_delta_val: 0.5,
            min_sibling_delta_pri: 0.005,
            max_recorded_actions: 32,
        }
    }
}

/// Output of one parallel self-play rollout batch.
pub struct RolloutBatch {
    pub transitions: Vec<Transition>,
    pub sibling_pairs: Vec<SiblingPair>,
    pub episodes: usize,
    pub wins: usize,
    pub mean_score: f32,
    pub full_beam_steps: usize,
    pub fast_steps: usize,
    pub elapsed_ms: f32,
}

impl RolloutBatch {
    pub fn win_rate(&self) -> f32 {
        if self.episodes == 0 {
            0.0
        } else {
            self.wins as f32 / self.episodes as f32
        }
    }

    pub fn eps_per_s(&self) -> f32 {
        let secs = (self.elapsed_ms / 1000.0).max(1e-5);
        self.episodes as f32 / secs
    }
}

/// Lightweight stats-only summary of one rollout batch after draining transitions into replay.
#[derive(Debug, Clone, Copy, Default)]
pub struct RolloutStats {
    pub episodes: usize,
    pub wins: usize,
    pub mean_score: f32,
    pub full_beam_steps: usize,
    pub fast_steps: usize,
    pub elapsed_ms: f32,
}

impl RolloutStats {
    pub fn from_batch(batch: &RolloutBatch) -> Self {
        Self {
            episodes: batch.episodes,
            wins: batch.wins,
            mean_score: batch.mean_score,
            full_beam_steps: batch.full_beam_steps,
            fast_steps: batch.fast_steps,
            elapsed_ms: batch.elapsed_ms,
        }
    }

    pub fn win_rate(&self) -> f32 {
        if self.episodes == 0 {
            0.0
        } else {
            self.wins as f32 / self.episodes as f32
        }
    }

    pub fn eps_per_s(&self) -> f32 {
        let secs = (self.elapsed_ms / 1000.0).max(1e-5);
        self.episodes as f32 / secs
    }
}

struct PendingStep {
    entities: Vec<f32>,
    num_entities: usize,
    goal: Vec<f32>,
    actions: Vec<f32>,
    num_actions: usize,
    root_probs: Vec<f32>,
    prior_weight: f32,
    v_ema_unit: f32,
}

/// Runs `seeds.len()` episodes in parallel across Rayon workers using KataGo Playout Cap
/// Randomization, ReST outcome filtering, backward TD(λ), and Depth-0 sibling pair extraction.
pub fn collect_rollouts_parallel<E, F, V, Mk>(
    seeds: &[u64],
    make_env: &Mk,
    encoder: &F,
    evaluator: &V,
    beam_cfg: &BeamConfig,
    sp_cfg: &SelfPlayConfig,
) -> RolloutBatch
where
    E: Env,
    F: FeatureEncoder<E>,
    V: Evaluator<E>,
    Mk: Fn(u64) -> E + Send + Sync,
{
    let t0 = Instant::now();
    type EpisodeRollout = (Vec<Transition>, Vec<SiblingPair>, bool, f32, usize, usize);
    let per_ep: Vec<EpisodeRollout> = seeds
        .par_iter()
        .map(|&seed| run_single_episode(seed, make_env, encoder, evaluator, beam_cfg, sp_cfg))
        .collect();

    let mut transitions = Vec::new();
    let mut sibling_pairs = Vec::new();
    let mut wins = 0usize;
    let mut score_sum = 0.0f32;
    let mut full_beam_steps = 0usize;
    let mut fast_steps = 0usize;

    for (trs, sibs, won, score, full_s, fast_s) in per_ep {
        transitions.extend(trs);
        sibling_pairs.extend(sibs);
        if won {
            wins += 1;
        }
        score_sum += score;
        full_beam_steps += full_s;
        fast_steps += fast_s;
    }

    let episodes = seeds.len();
    RolloutBatch {
        transitions,
        sibling_pairs,
        episodes,
        wins,
        mean_score: if episodes > 0 {
            score_sum / episodes as f32
        } else {
            0.0
        },
        full_beam_steps,
        fast_steps,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
    }
}

/// Caps `root_policy` to at most `max_recorded_actions` entries.
///
/// - When `root_policy.len() <= max_recorded_actions`: preserves exact action order, probabilities,
///   and `prior_weight = 1.0` with zero sorting or renormalization.
/// - When `root_policy.len() > max_recorded_actions`: deterministically retains the top-`cap`
///   highest-probability actions (tie-break by lowest original index, emitted in ascending
///   original-index order) and renormalizes retained probability mass to `1.0`. If `cap == 0`,
///   or retained mass is `<= 1e-12` / non-finite / negative, zeroes retained probabilities and
///   returns `prior_weight = 0.0` so zero-mass targets never corrupt policy loss.
fn select_capped_root_policy<A: Clone>(
    root_policy: &[RootActionStat<A>],
    max_recorded_actions: usize,
    act_out: &mut Vec<A>,
    prob_scratch: &mut Vec<f32>,
    idx_scratch: &mut Vec<usize>,
) -> (Vec<f32>, f32) {
    act_out.clear();
    let n = root_policy.len();
    if n <= max_recorded_actions {
        act_out.extend(root_policy.iter().map(|r| r.action.clone()));
        let probs: Vec<f32> = root_policy.iter().map(|r| r.prob).collect();
        return (probs, 1.0);
    }
    if max_recorded_actions == 0 {
        return (Vec::new(), 0.0);
    }
    prob_scratch.clear();
    prob_scratch.extend(root_policy.iter().map(|r| r.prob));
    let sum_opt = select_top_k_action_indices(prob_scratch, max_recorded_actions, idx_scratch);
    let kept = &idx_scratch[..max_recorded_actions];
    act_out.extend(kept.iter().map(|&i| root_policy[i].action.clone()));
    if let Some(sum) = sum_opt {
        let inv = 1.0 / sum;
        let probs: Vec<f32> = kept
            .iter()
            .map(|&i| {
                let p = root_policy[i].prob;
                if p == 0.0 {
                    0.0
                } else {
                    (p as f64 * inv) as f32
                }
            })
            .collect();
        (probs, 1.0)
    } else {
        (vec![0.0; max_recorded_actions], 0.0)
    }
}

fn run_single_episode<E, F, V, Mk>(
    seed: u64,
    make_env: &Mk,
    encoder: &F,
    evaluator: &V,
    beam_cfg: &BeamConfig,
    sp_cfg: &SelfPlayConfig,
) -> (Vec<Transition>, Vec<SiblingPair>, bool, f32, usize, usize)
where
    E: Env,
    F: FeatureEncoder<E>,
    V: Evaluator<E>,
    Mk: Fn(u64) -> E + Send + Sync,
{
    let mut state = make_env(seed);
    let goal = state.default_goal();
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678);

    let mut pending: Vec<PendingStep> = Vec::with_capacity(sp_cfg.max_steps);
    let mut v_ema_seq: Vec<f32> = Vec::with_capacity(sp_cfg.max_steps);
    let mut sibling_pairs: Vec<SiblingPair> = Vec::new();
    let mut full_beam_steps = 0usize;
    let mut fast_steps = 0usize;

    let mut ent_buf = Vec::new();
    let mut goal_buf = Vec::new();
    let mut act_buf = Vec::new();
    let mut act_list: Vec<E::Action> = Vec::new();
    let mut root_prob_buf: Vec<f32> = Vec::new();
    let mut top_idx_buf: Vec<usize> = Vec::new();
    let mut good_ent_buf = Vec::new();
    let mut bad_ent_buf = Vec::new();
    let mut tmp_goal_buf = Vec::new();
    let mut beam_scratch = BeamScratch::<E>::new();
    let mut search_res = SearchResult::<E>::default();

    for step_idx in 0..sp_cfg.max_steps {
        if state.is_terminal() {
            break;
        }
        let force_full = step_idx == 0;
        BeamSearch::step_with_playout_cap_into(
            &state,
            &goal,
            evaluator,
            beam_cfg,
            force_full,
            &mut rng,
            &mut beam_scratch,
            &mut search_res,
        );
        let Some(action) = search_res.best_action.clone() else {
            break;
        };

        let num_entities = encoder.encode_state(&state, &goal, &mut ent_buf, &mut goal_buf);
        let v_ema_unit =
            (search_res.best_eval.value / sp_cfg.value_scale.max(1e-3)).clamp(-1.0, 1.0);

        let (actions, num_actions, root_probs, prior_weight) = if search_res.used_full_beam {
            full_beam_steps += 1;
            let (probs, pw) = select_capped_root_policy(
                &search_res.root_policy,
                sp_cfg.max_recorded_actions,
                &mut act_list,
                &mut root_prob_buf,
                &mut top_idx_buf,
            );
            let k = act_list.len();
            if k > 0 {
                encoder.encode_actions(&state, &act_list, &mut act_buf);
            } else {
                act_buf.clear();
            }

            // Extract best vs worst Depth-0 sibling pair for pairwise ranking loss L_rank.
            if search_res.siblings.len() >= 2 {
                let mut best_i = 0usize;
                let mut worst_i = 0usize;
                for i in 1..search_res.siblings.len() {
                    if search_res.siblings[i]
                        .eval
                        .cmp_priority(&search_res.siblings[best_i].eval)
                        .is_gt()
                    {
                        best_i = i;
                    }
                    if search_res.siblings[i]
                        .eval
                        .cmp_priority(&search_res.siblings[worst_i].eval)
                        .is_lt()
                    {
                        worst_i = i;
                    }
                }
                if best_i != worst_i {
                    let dv = search_res.siblings[best_i].eval.value
                        - search_res.siblings[worst_i].eval.value;
                    let dp = search_res.siblings[best_i].eval.priority
                        - search_res.siblings[worst_i].eval.priority;
                    if dv.abs() >= sp_cfg.min_sibling_delta_val
                        || dp.abs() >= sp_cfg.min_sibling_delta_pri
                    {
                        let gn = encoder.encode_state(
                            &search_res.siblings[best_i].state,
                            &goal,
                            &mut good_ent_buf,
                            &mut tmp_goal_buf,
                        );
                        let bn = encoder.encode_state(
                            &search_res.siblings[worst_i].state,
                            &goal,
                            &mut bad_ent_buf,
                            &mut tmp_goal_buf,
                        );
                        sibling_pairs.push(SiblingPair {
                            good_entities: good_ent_buf.clone(),
                            good_num_entities: gn,
                            bad_entities: bad_ent_buf.clone(),
                            bad_num_entities: bn,
                            goal: goal_buf.clone(),
                            delta_value: dv,
                            delta_priority: dp,
                        });
                    }
                }
            }
            (act_buf.clone(), k, probs, pw)
        } else {
            fast_steps += 1;
            (Vec::new(), 0, Vec::new(), 0.0)
        };

        pending.push(PendingStep {
            entities: ent_buf.clone(),
            num_entities,
            goal: goal_buf.clone(),
            actions,
            num_actions,
            root_probs,
            prior_weight,
            v_ema_unit,
        });
        v_ema_seq.push(v_ema_unit);

        if state.apply(&action).is_err() {
            break;
        }
    }

    let tm = state.terminal_metrics();
    let bootstrap = if state.is_terminal() {
        tm.value.clamp(-1.0, 1.0)
    } else {
        (evaluator.eval_state(&state, &goal).value / sp_cfg.value_scale.max(1e-3)).clamp(-1.0, 1.0)
    };
    let td_targets = compute_td_lambda_targets(&v_ema_seq, bootstrap, sp_cfg.td_lambda, sp_cfg.gamma);

    let mut transitions = Vec::with_capacity(pending.len());
    for (step, td_val) in pending.into_iter().zip(td_targets) {
        let eff_pw = rest_filter_prior_weight(
            step.prior_weight,
            sp_cfg.is_teacher,
            tm.is_win,
            tm.score,
            sp_cfg.rest_min_score,
        );
        let _ = step.v_ema_unit;
        transitions.push(Transition::new(
            tm.bucket,
            tm.is_catastrophe,
            step.entities,
            step.num_entities,
            step.goal,
            step.actions,
            step.num_actions,
            step.root_probs,
            eff_pw,
            false,
            td_val,
            sp_cfg.value_bins,
            tm.aux_targets.clone(),
            tm.aux_masks.clone(),
        ));
    }

    (
        transitions,
        sibling_pairs,
        tm.is_win,
        tm.score,
        full_beam_steps,
        fast_steps,
    )
}

/// Runs one iteration of overlapped Rayon CPU self-play + async/GPU trainer via `std::thread::scope`.
///
/// When `overlap == true` (typically iter >= 2 once replay is primed), `collect_rollouts_parallel`
/// runs concurrently with `train_fn` so CPU self-play hides GPU training time (or vice versa),
/// then ingests the new transitions and sibling pairs into replay after both finish.
#[allow(clippy::too_many_arguments)]
pub fn run_overlapped_iteration<E, F, V, Mk, Tr, Out>(
    overlap: bool,
    seeds: &[u64],
    make_env: &Mk,
    encoder: &F,
    evaluator: &V,
    beam_cfg: &BeamConfig,
    sp_cfg: &SelfPlayConfig,
    replay: &mut ReplayRing,
    pair_replay: &mut SiblingPairReplay,
    train_fn: Tr,
) -> (RolloutBatch, Out, f32, usize, usize)
where
    E: Env,
    F: FeatureEncoder<E>,
    V: Evaluator<E>,
    Mk: Fn(u64) -> E + Send + Sync,
    Tr: FnOnce(&ReplayRing, &SiblingPairReplay) -> Out + Send,
{
    let (batch, train_out, train_ms) = if overlap && !replay.is_empty() {
        std::thread::scope(|s| {
            let cpu_handle = s.spawn(|| {
                collect_rollouts_parallel(seeds, make_env, encoder, evaluator, beam_cfg, sp_cfg)
            });
            let t_tr = Instant::now();
            let out = train_fn(replay, pair_replay);
            let tr_ms = t_tr.elapsed().as_secs_f32() * 1000.0;
            let batch = cpu_handle.join().expect("CPU self-play thread panicked");
            (batch, out, tr_ms)
        })
    } else {
        let batch =
            collect_rollouts_parallel(seeds, make_env, encoder, evaluator, beam_cfg, sp_cfg);
        let (tr_added, sp_added) = ingest_batch(&batch, replay, pair_replay);
        let t_tr = Instant::now();
        let out = train_fn(replay, pair_replay);
        let tr_ms = t_tr.elapsed().as_secs_f32() * 1000.0;
        return (batch, out, tr_ms, tr_added, sp_added);
    };

    let (tr_added, sp_added) = ingest_batch(&batch, replay, pair_replay);
    (batch, train_out, train_ms, tr_added, sp_added)
}

/// Consuming stats-only variant of [`run_overlapped_iteration`]: moves transitions and sibling
/// pairs into replay via [`ingest_batch_drain`] instead of cloning them.
#[allow(clippy::too_many_arguments)]
pub fn run_iteration_consuming<E, F, V, Mk, Tr, Out>(
    overlap: bool,
    seeds: &[u64],
    make_env: &Mk,
    encoder: &F,
    evaluator: &V,
    beam_cfg: &BeamConfig,
    sp_cfg: &SelfPlayConfig,
    replay: &mut ReplayRing,
    pair_replay: &mut SiblingPairReplay,
    train_fn: Tr,
) -> (RolloutStats, Out, f32, usize, usize)
where
    E: Env,
    F: FeatureEncoder<E>,
    V: Evaluator<E>,
    Mk: Fn(u64) -> E + Send + Sync,
    Tr: FnOnce(&ReplayRing, &SiblingPairReplay) -> Out + Send,
{
    let (mut batch, train_out, train_ms) = if overlap && !replay.is_empty() {
        std::thread::scope(|s| {
            let cpu_handle = s.spawn(|| {
                collect_rollouts_parallel(seeds, make_env, encoder, evaluator, beam_cfg, sp_cfg)
            });
            let t_tr = Instant::now();
            let out = train_fn(replay, pair_replay);
            let tr_ms = t_tr.elapsed().as_secs_f32() * 1000.0;
            let batch = cpu_handle.join().expect("CPU self-play thread panicked");
            (batch, out, tr_ms)
        })
    } else {
        let mut batch =
            collect_rollouts_parallel(seeds, make_env, encoder, evaluator, beam_cfg, sp_cfg);
        let stats = RolloutStats::from_batch(&batch);
        let (tr_added, sp_added) = ingest_batch_drain(&mut batch, replay, pair_replay);
        let t_tr = Instant::now();
        let out = train_fn(replay, pair_replay);
        let tr_ms = t_tr.elapsed().as_secs_f32() * 1000.0;
        return (stats, out, tr_ms, tr_added, sp_added);
    };

    let stats = RolloutStats::from_batch(&batch);
    let (tr_added, sp_added) = ingest_batch_drain(&mut batch, replay, pair_replay);
    (stats, train_out, train_ms, tr_added, sp_added)
}

/// Moves transitions and sibling pairs out of `batch` into replay via `drain(..)` without cloning.
pub fn ingest_batch_drain(
    batch: &mut RolloutBatch,
    replay: &mut ReplayRing,
    pair_replay: &mut SiblingPairReplay,
) -> (usize, usize) {
    let mut tr_added = 0usize;
    for t in batch.transitions.drain(..) {
        replay.push(t);
        tr_added += 1;
    }
    let mut sp_added = 0usize;
    for p in batch.sibling_pairs.drain(..) {
        if pair_replay.push(p) {
            sp_added += 1;
        }
    }
    (tr_added, sp_added)
}

fn ingest_batch(
    batch: &RolloutBatch,
    replay: &mut ReplayRing,
    pair_replay: &mut SiblingPairReplay,
) -> (usize, usize) {
    let mut tr_added = 0usize;
    for t in &batch.transitions {
        replay.push(t.clone());
        tr_added += 1;
    }
    let mut sp_added = 0usize;
    for p in &batch.sibling_pairs {
        if pair_replay.push(p.clone()) {
            sp_added += 1;
        }
    }
    (tr_added, sp_added)
}

/// Operation class tracked independently by the dynamic CPU↔GPU `LoadBalancer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpKind {
    EvalValue,
    EvalPrior,
    EvalValueAndPrior,
    TrainStep,
}

/// Execution target selected by `LoadBalancer::decide_device`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceTarget {
    CpuSimd,
    Gpu,
}

/// Coarse bucketed key `(op_kind, batch_bucket, entity_bucket, action_bucket)` preventing
/// EWMA cardinality explosion while separating tiny single-sample calls from large batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DispatchKey {
    pub op_kind: OpKind,
    pub batch_bucket: u16,
    pub entity_bucket: u16,
    pub action_bucket: u16,
}

impl DispatchKey {
    #[inline]
    pub fn bucket_pow2(v: usize) -> u16 {
        if v == 0 {
            0
        } else {
            v.next_power_of_two().min(u16::MAX as usize) as u16
        }
    }

    #[inline]
    pub fn new(op_kind: OpKind, batch_size: usize, n_entities: usize, n_actions: usize) -> Self {
        Self {
            op_kind,
            batch_bucket: Self::bucket_pow2(batch_size),
            entity_bucket: Self::bucket_pow2(n_entities),
            action_bucket: Self::bucket_pow2(n_actions),
        }
    }
}

/// Full end-to-end GPU dispatch timing breakdown (microseconds).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GpuTiming {
    pub queue_us: f32,
    pub transfer_us: f32,
    pub exec_us: f32,
    pub return_us: f32,
}

impl GpuTiming {
    #[inline]
    pub fn total_us(self) -> f32 {
        (self.queue_us + self.transfer_us + self.exec_us + self.return_us).max(0.0)
    }
}

/// Dynamic routing parameters guarding against GPU thrashing, small-batch PCIe overhead,
/// and inference starvation of active GPU training.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DispatchPolicyConfig {
    /// EWMA smoothing factor (`0.0 < alpha <= 1.0`).
    pub ewma_alpha: f32,
    /// Required relative speedup margin before flipping `CpuSimd <-> Gpu` (e.g. `0.15` = 15%).
    pub hysteresis: f32,
    /// Maximum acceptable GPU queue wait in microseconds before falling back to `CpuSimd`.
    pub max_gpu_wait_us: f32,
    /// Minimum batch bucket considered for cold-start GPU inference offload.
    pub min_gpu_batch: u16,
    /// Fraction of GPU capacity reserved for training (`0.0..=1.0`); while GPU training is active,
    /// inference waits above `(1 - reserved) * max_gpu_wait_us` stay on CPU SIMD.
    pub gpu_train_reserved_frac: f32,
    /// Number of calls forced to `CpuSimd` after a GPU timeout/error before re-probing.
    pub gpu_cooldown_calls: u32,
}

impl Default for DispatchPolicyConfig {
    fn default() -> Self {
        Self {
            ewma_alpha: 0.25,
            hysteresis: 0.15,
            max_gpu_wait_us: 2000.0,
            min_gpu_batch: 16,
            gpu_train_reserved_frac: 0.70,
            gpu_cooldown_calls: 32,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BucketStats {
    pub cpu_ewma_us: f32,
    pub gpu_ewma_us: f32,
    pub cpu_samples: u32,
    pub gpu_samples: u32,
    pub target: DeviceTarget,
    pub cooldown_remaining: u32,
}

impl Default for BucketStats {
    fn default() -> Self {
        Self {
            cpu_ewma_us: 0.0,
            gpu_ewma_us: 0.0,
            cpu_samples: 0,
            gpu_samples: 0,
            target: DeviceTarget::CpuSimd,
            cooldown_remaining: 0,
        }
    }
}

/// CPU↔GPU load-balancing scheduler combining:
/// 1. Iteration-level wall-time matching (`observe_and_rebalance`) for overlapped self-play & training.
/// 2. Per-`(op_kind, batch_bucket, entity_bucket, action_bucket)` EWMA dynamic routing comparing
///    CPU SIMD latency against full GPU `queue + transfer + exec + return` time with hysteresis,
///    bounded wait, GPU training capacity reservation, and automatic CPU fallback.
#[derive(Debug, Clone)]
pub struct LoadBalancer {
    pub episodes_per_iter: usize,
    pub train_steps: usize,
    pub min_episodes: usize,
    pub max_episodes: usize,
    pub min_train_steps: usize,
    pub max_train_steps: usize,
    cpu_ema_ms: f32,
    gpu_ema_ms: f32,
    pub policy: DispatchPolicyConfig,
    buckets: Vec<(DispatchKey, BucketStats)>,
}

impl LoadBalancer {
    pub fn new(
        episodes_per_iter: usize,
        train_steps: usize,
        min_episodes: usize,
        max_episodes: usize,
        min_train_steps: usize,
        max_train_steps: usize,
    ) -> Self {
        Self {
            episodes_per_iter,
            train_steps,
            min_episodes: min_episodes.max(1),
            max_episodes: max_episodes.max(episodes_per_iter),
            min_train_steps: min_train_steps.max(1),
            max_train_steps: max_train_steps.max(train_steps),
            cpu_ema_ms: 0.0,
            gpu_ema_ms: 0.0,
            policy: DispatchPolicyConfig::default(),
            buckets: Vec::new(),
        }
    }

    #[inline]
    fn bucket_mut(&mut self, key: DispatchKey) -> &mut BucketStats {
        if let Some(pos) = self.buckets.iter().position(|(k, _)| *k == key) {
            &mut self.buckets[pos].1
        } else {
            self.buckets.push((key, BucketStats::default()));
            &mut self.buckets.last_mut().unwrap().1
        }
    }

    pub fn with_policy(mut self, policy: DispatchPolicyConfig) -> Self {
        self.policy = policy;
        self
    }

    /// Updates rolling timings and gently steers `episodes_per_iter` / `train_steps` toward a 1:1
    /// CPU↔GPU wall-time ratio (returns the current `cpu_ema / gpu_ema` utilization ratio).
    pub fn observe_and_rebalance(&mut self, cpu_ms: f32, gpu_ms: f32) -> f32 {
        let cpu = cpu_ms.max(0.05);
        let gpu = gpu_ms.max(0.05);
        if self.cpu_ema_ms <= 0.0 {
            self.cpu_ema_ms = cpu;
            self.gpu_ema_ms = gpu;
        } else {
            self.cpu_ema_ms = 0.7 * self.cpu_ema_ms + 0.3 * cpu;
            self.gpu_ema_ms = 0.7 * self.gpu_ema_ms + 0.3 * gpu;
        }
        let ratio = self.cpu_ema_ms / self.gpu_ema_ms;
        // Deadband [0.80, 1.25] avoids oscillation; adjust conservatively by +/-15%.
        if ratio < 0.80 {
            let next_ep = ((self.episodes_per_iter as f32) * 1.15).ceil() as usize;
            self.episodes_per_iter = next_ep.clamp(self.min_episodes, self.max_episodes);
        } else if ratio > 1.25 {
            let next_st = ((self.train_steps as f32) * 1.15).ceil() as usize;
            if next_st <= self.max_train_steps {
                self.train_steps = next_st.max(self.min_train_steps);
            } else {
                let next_ep = ((self.episodes_per_iter as f32) * 0.88).floor() as usize;
                self.episodes_per_iter = next_ep.clamp(self.min_episodes, self.max_episodes);
            }
        }
        ratio
    }

    /// Records a measured CPU SIMD execution duration (microseconds) for `key`.
    pub fn record_cpu_us(&mut self, key: DispatchKey, cpu_simd_us: f32) {
        let us = cpu_simd_us.max(0.01);
        let alpha = self.policy.ewma_alpha.clamp(0.01, 1.0);
        let st = self.bucket_mut(key);
        if st.cpu_samples == 0 {
            st.cpu_ewma_us = us;
        } else {
            st.cpu_ewma_us = (1.0 - alpha) * st.cpu_ewma_us + alpha * us;
        }
        st.cpu_samples = st.cpu_samples.saturating_add(1);
    }

    /// Records a measured end-to-end GPU dispatch duration (`queue + transfer + exec + return`).
    pub fn record_gpu_timing(&mut self, key: DispatchKey, timing: GpuTiming) {
        let us = timing.total_us().max(0.01);
        let alpha = self.policy.ewma_alpha.clamp(0.01, 1.0);
        let st = self.bucket_mut(key);
        if st.gpu_samples == 0 {
            st.gpu_ewma_us = us;
        } else {
            st.gpu_ewma_us = (1.0 - alpha) * st.gpu_ewma_us + alpha * us;
        }
        st.gpu_samples = st.gpu_samples.saturating_add(1);
    }

    /// Forces immediate `CpuSimd` fallback and sets a cooldown after a GPU timeout/error.
    pub fn record_gpu_fallback(&mut self, key: DispatchKey) {
        let cd = self.policy.gpu_cooldown_calls;
        let st = self.bucket_mut(key);
        st.target = DeviceTarget::CpuSimd;
        st.cooldown_remaining = cd;
    }

    pub fn bucket_stats(&self, key: DispatchKey) -> Option<&BucketStats> {
        self.buckets.iter().find(|(k, _)| *k == key).map(|(_, st)| st)
    }

    /// Selects `DeviceTarget::CpuSimd` or `DeviceTarget::Gpu` for `key` using EWMA latency,
    /// hysteresis, bounded wait, tiny-batch guard, and GPU training capacity reservation.
    pub fn decide_device(
        &mut self,
        key: DispatchKey,
        gpu_queue_wait_us: f32,
        gpu_train_active: bool,
    ) -> DeviceTarget {
        if key.op_kind == OpKind::TrainStep {
            return DeviceTarget::Gpu;
        }

        let policy = self.policy;
        let st = self.bucket_mut(key);

        if st.cooldown_remaining > 0 {
            st.cooldown_remaining -= 1;
            st.target = DeviceTarget::CpuSimd;
            return DeviceTarget::CpuSimd;
        }

        // Enforce GPU training capacity reservation + bounded wait ceiling.
        let allowed_wait = if gpu_train_active {
            let free_frac = (1.0 - policy.gpu_train_reserved_frac.clamp(0.0, 1.0)).max(0.0);
            if free_frac <= 0.01 {
                st.target = DeviceTarget::CpuSimd;
                return DeviceTarget::CpuSimd;
            }
            policy.max_gpu_wait_us * free_frac
        } else {
            policy.max_gpu_wait_us
        };

        if gpu_queue_wait_us > allowed_wait {
            st.target = DeviceTarget::CpuSimd;
            return DeviceTarget::CpuSimd;
        }

        // Guard against blindly dispatching tiny single-sample priors/evals to GPU.
        if key.batch_bucket < policy.min_gpu_batch {
            // Only allow GPU on tiny batches if both sides have real EWMA evidence AND GPU wins clearly.
            if st.cpu_samples == 0 || st.gpu_samples == 0 {
                st.target = DeviceTarget::CpuSimd;
                return DeviceTarget::CpuSimd;
            }
        }

        // Cold-start probe for large batches once CPU baseline is known (or GPU has no samples yet).
        if st.gpu_samples == 0 {
            if key.batch_bucket >= policy.min_gpu_batch && !gpu_train_active {
                return DeviceTarget::Gpu;
            }
            return DeviceTarget::CpuSimd;
        }
        if st.cpu_samples == 0 {
            return DeviceTarget::CpuSimd;
        }

        let est_gpu = st.gpu_ewma_us.max(gpu_queue_wait_us);
        let est_cpu = st.cpu_ewma_us;
        let h = policy.hysteresis.clamp(0.0, 0.9);

        st.target = match st.target {
            DeviceTarget::CpuSimd => {
                if est_gpu < est_cpu * (1.0 - h) {
                    DeviceTarget::Gpu
                } else {
                    DeviceTarget::CpuSimd
                }
            }
            DeviceTarget::Gpu => {
                if est_gpu > est_cpu * (1.0 + h) {
                    DeviceTarget::CpuSimd
                } else {
                    DeviceTarget::Gpu
                }
            }
        };
        st.target
    }
}

/// Measured SIMD `CpuNet` inference micro-benchmark result.
#[derive(Debug, Clone, Copy)]
pub struct CpuNetBench {
    pub tier: SimdTier,
    pub param_count: usize,
    pub eval_state_us: f64,
    pub prior_batch_us: f64,
    pub n_entities: usize,
    pub n_actions: usize,
}

/// Micro-benchmarks `CpuNet::eval_state_raw` and `CpuNet::forward_priors_scratch` in microseconds.
pub fn bench_cpu_net(
    net: &CpuNet,
    n_entities: usize,
    n_actions: usize,
    iters: usize,
) -> CpuNetBench {
    let cfg = net.config();
    let mut rng = SplitMix64::new(0xC0DE_CAFE);
    let entities: Vec<f32> = (0..n_entities * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mask = vec![1.0f32; n_entities];
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32()).collect();
    let actions: Vec<f32> = (0..n_actions * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();

    let mut scratch = CpuScratch::for_config(cfg, n_entities);
    let mut priors = Vec::with_capacity(n_actions);

    // Warmup caches & branch predictors.
    for _ in 0..32 {
        let _ = net.eval_state_raw(&entities, &mask, &goal, &mut scratch);
        net.forward_priors_scratch(n_actions, &actions, &goal, &mut scratch, &mut priors);
    }

    let n = iters.max(1);
    let t_eval = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..n {
        let out = net.eval_state_raw(&entities, &mask, &goal, &mut scratch);
        sink += out.value_unit;
    }
    let eval_state_us = t_eval.elapsed().as_secs_f64() * 1e6 / n as f64;

    let t_pri = Instant::now();
    for _ in 0..n {
        net.forward_priors_scratch(n_actions, &actions, &goal, &mut scratch, &mut priors);
        sink += priors[0];
    }
    let prior_batch_us = t_pri.elapsed().as_secs_f64() * 1e6 / n as f64;
    std::hint::black_box(sink);

    CpuNetBench {
        tier: net.tier(),
        param_count: net.param_count(),
        eval_state_us,
        prior_batch_us,
        n_entities,
        n_actions,
    }
}

/// Deterministic fast-step subsampling hash controlling replay ratio without mutating rollout RNG.
#[inline]
pub fn keep_fast_step_hash(ep_seed: u64, step_idx: usize, rate: f32) -> bool {
    if rate >= 1.0 {
        return true;
    }
    if rate <= 0.0 {
        return false;
    }
    let h = ep_seed
        .wrapping_add((step_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let u = ((h ^ (h >> 31)) as f64) / (u64::MAX as f64);
    u < rate as f64
}

/// Replay-ratio and evaluation cadence controls for high-throughput self-play / reanalyse loops.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReplayRatioConfig {
    /// Fraction in `[0.0, 1.0]` of fast (non-policy-labeled) rollout steps retained in replay.
    /// Prevents fast prior-only rollouts from drowning out policy-labeled search transitions.
    pub fast_sample_rate: f32,
    /// Run held-out evaluation every `eval_every` iterations (plus iter 1 and final iter).
    pub eval_every: usize,
}

impl Default for ReplayRatioConfig {
    fn default() -> Self {
        Self {
            fast_sample_rate: 1.0,
            eval_every: 1,
        }
    }
}

impl ReplayRatioConfig {
    #[inline]
    pub fn keep_fast_step(&self, ep_seed: u64, step_idx: usize) -> bool {
        keep_fast_step_hash(ep_seed, step_idx, self.fast_sample_rate)
    }

    #[inline]
    pub fn should_eval(&self, iter: usize, total_iters: usize) -> bool {
        let cadence = self.eval_every.max(1);
        iter <= 1 || iter >= total_iters || iter.is_multiple_of(cadence)
    }
}

/// Scoped background CPU batch prefetcher overlapping batch packing (step `k + 1`) with
/// GPU forward/backward execution (step `k`) via a bounded `sync_channel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchPrefetcher {
    pub queue_depth: usize,
}

impl Default for BatchPrefetcher {
    fn default() -> Self {
        Self {
            queue_depth: DEFAULT_PREFETCH_DEPTH,
        }
    }
}

impl BatchPrefetcher {
    pub const fn new(queue_depth: usize) -> Self {
        Self { queue_depth }
    }

    /// Runs `steps` training iterations folding `state`, prefetching up to `queue_depth` batches
    /// on a scoped background thread (bypasses threading automatically when `steps <= 1`).
    pub fn run_fold<T, S, Prod, Step>(
        &self,
        steps: usize,
        mut state: S,
        mut producer: Prod,
        mut step_fn: Step,
    ) -> S
    where
        T: Send,
        Prod: FnMut(usize) -> T + Send,
        Step: FnMut(usize, T, S) -> S,
    {
        if steps == 0 {
            return state;
        }
        if steps == 1 {
            let batch = producer(0);
            return step_fn(0, batch, state);
        }

        let depth = self.queue_depth.max(1);
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<T>(depth);
            let packer = s.spawn(move || {
                for step_idx in 0..steps {
                    let batch = producer(step_idx);
                    if tx.send(batch).is_err() {
                        break;
                    }
                }
            });

            for step_idx in 0..steps {
                let batch = rx
                    .recv()
                    .expect("batch prefetcher producer closed channel early");
                state = step_fn(step_idx, batch, state);
            }

            packer.join().expect("batch prefetcher thread panicked");
            state
        })
    }

    /// Convenience variant for consumers that do not thread an owned model state value.
    pub fn run<T, Prod, Cons>(&self, steps: usize, producer: Prod, mut consumer: Cons)
    where
        T: Send,
        Prod: FnMut(usize) -> T + Send,
        Cons: FnMut(usize, T),
    {
        self.run_fold(steps, (), producer, |idx, batch, ()| consumer(idx, batch));
    }
}

/// Warmup–Stable–Decay (`WSD`) learning-rate schedule with `1 - sqrt(t)` cooldown
/// (Hägele et al., NeurIPS 2024, `arXiv:2404.06395`).
///
/// - **Warmup** (`step < warmup_steps`): linear ramp `base_lr * (step + 1) / warmup_steps`.
/// - **Stable plateau** (`warmup_steps <= step < cooldown_start`): constant `base_lr`, allowing
///   arbitrary horizon extension or multi-horizon branching before decay.
/// - **Cooldown** (`step >= cooldown_start` over `0..total_steps`):
///   `min_lr + (base_lr - min_lr) * (1 - sqrt(t))` where
///   `t = ((step - cooldown_start + 1) / cooldown_steps).clamp(0, 1)`, so the final executed step
///   `total_steps - 1` reaches exact `min_lr` (including a 1-step cooldown).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WsdLrSchedule {
    pub warmup_steps: usize,
    pub total_steps: usize,
    /// Fraction of `total_steps` allocated to the trailing `1 - sqrt(t)` cooldown phase (`[0.0, 1.0]`).
    pub cooldown_frac: f64,
    pub base_lr: f64,
    pub min_lr: f64,
}

impl WsdLrSchedule {
    #[inline]
    pub fn new(
        warmup_steps: usize,
        total_steps: usize,
        cooldown_frac: f64,
        base_lr: f64,
        min_lr: f64,
    ) -> Self {
        Self {
            warmup_steps,
            total_steps,
            cooldown_frac,
            base_lr,
            min_lr,
        }
    }

    /// Number of trailing cooldown steps (clamped so cooldown never overlaps warmup).
    #[inline]
    pub fn cooldown_steps(&self) -> usize {
        let total = self.total_steps.max(1);
        let warmup = self.warmup_steps.min(total);
        let frac = if self.cooldown_frac.is_finite() {
            self.cooldown_frac.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let raw = ((total as f64) * frac).round() as usize;
        raw.min(total.saturating_sub(warmup))
    }

    /// Step index at which the `1 - sqrt(t)` cooldown phase begins.
    #[inline]
    pub fn cooldown_start(&self) -> usize {
        self.total_steps.max(1).saturating_sub(self.cooldown_steps())
    }

    /// Evaluates the WSD learning rate at 0-indexed `step`.
    #[inline]
    pub fn lr_at(&self, step: usize) -> f64 {
        let total = self.total_steps.max(1);
        let warmup = self.warmup_steps.min(total);
        let base = if self.base_lr.is_finite() {
            self.base_lr.max(0.0)
        } else {
            0.0
        };
        let min_lr = if self.min_lr.is_finite() {
            self.min_lr.clamp(0.0, base)
        } else {
            0.0
        };

        if warmup > 0 && step < warmup {
            return base * ((step + 1) as f64 / warmup as f64);
        }
        let cd_steps = self.cooldown_steps();
        let cd_start = total.saturating_sub(cd_steps);
        if cd_steps == 0 || step < cd_start {
            return base;
        }
        let t = ((step - cd_start + 1) as f64 / cd_steps as f64).clamp(0.0, 1.0);
        min_lr + (base - min_lr) * (1.0 - t.sqrt())
    }

    /// Evaluates the WSD learning rate with optional post-resume rewarm (`0.25 -> 1.0` ramp).
    #[inline]
    pub fn lr_at_with_rewarm(
        &self,
        step: usize,
        resume_rewarm_start: Option<usize>,
        rewarm_steps: usize,
    ) -> f64 {
        let base = self.lr_at(step);
        if let Some(start) = resume_rewarm_start
            && rewarm_steps > 0
            && step >= start
        {
            let elapsed = step - start;
            if elapsed < rewarm_steps {
                let frac = elapsed as f64 / rewarm_steps as f64;
                return base * (0.25 + 0.75 * frac);
            }
        }
        base
    }
}

/// Cosine learning-rate schedule with linear initial warmup and optional post-resume rewarm.
///
/// - Initial warmup ramps linearly `(step + 1) / warmup_steps` up to `peak_lr`.
/// - Cosine decay anneals from `peak_lr` down to `peak_lr * min_lr_ratio.clamp(0.0, 1.0)`.
/// - When `resume_rewarm_start = Some(start)` and `rewarm_steps > 0`, multiplies the base
///   schedule by `0.25 + 0.75 * ((step - start) / rewarm_steps)` while
///   `start <= step < start + rewarm_steps` so freshly initialized optimizer moments stabilize.
#[inline]
pub fn effective_lr_cosine_with_rewarm(
    step: usize,
    total_steps: usize,
    peak_lr: f64,
    min_lr_ratio: f64,
    warmup_steps: usize,
    resume_rewarm_start: Option<usize>,
    rewarm_steps: usize,
) -> f64 {
    let peak = peak_lr.max(0.0);
    let min_lr = peak * min_lr_ratio.clamp(0.0, 1.0);
    let warmup = warmup_steps.min(total_steps.max(1));
    let base = if warmup > 0 && step < warmup {
        peak * ((step + 1) as f64 / warmup as f64)
    } else {
        let decay_steps = total_steps.saturating_sub(warmup).max(1);
        let prog = ((step.saturating_sub(warmup)) as f64 / decay_steps as f64).clamp(0.0, 1.0);
        min_lr + (peak - min_lr) * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos())
    };
    if let Some(start) = resume_rewarm_start
        && rewarm_steps > 0
        && step >= start
    {
        let elapsed = step - start;
        if elapsed < rewarm_steps {
            let frac = elapsed as f64 / rewarm_steps as f64;
            return base * (0.25 + 0.75 * frac);
        }
    }
    base
}

/// Boundary-drain predicate deciding whether iteration `iter` may overlap iteration `iter + 1`'s
/// CPU collection with iteration `iter`'s GPU training steps.
///
/// Forces a clean synchronous drain (`false`) on disabled async, GPU inference/reanalyse
/// contention, empty replay, final iteration, held-out evaluation, checkpoint save, or
/// curriculum stage boundary (`cur_stage != next_stage`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn can_overlap_next_iter(
    iter: usize,
    total_iters: usize,
    async_enabled: bool,
    gpu_contention: bool,
    replay_empty: bool,
    do_eval: bool,
    do_save_ckpt: bool,
    cur_stage: u8,
    next_stage: u8,
) -> bool {
    async_enabled
        && !gpu_contention
        && !replay_empty
        && (iter + 1) < total_iters
        && !do_eval
        && !do_save_ckpt
        && cur_stage == next_stage
}

/// Deterministic per-iteration seed so iteration `iter` generates identical rollout/reanalyse
/// jobs regardless of whether execution is synchronous or 1-step-lag overlapped.
#[inline]
pub fn deterministic_iter_seed(base_seed: u64, iter: usize) -> u64 {
    let mut z = base_seed
        .wrapping_add((iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ 0xC0FF_0004_5A5A_1234;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_lr_schedule_warmup_decay_and_resume_rewarm() {
        let peak = 4e-4;
        let min_ratio = 0.10;
        let total = 10_000;
        let warmup = 1_000;

        // Warmup ramp from peak/warmup -> peak.
        let lr0 = effective_lr_cosine_with_rewarm(0, total, peak, min_ratio, warmup, None, 256);
        assert!((lr0 - peak / 1000.0).abs() < 1e-12);
        let lr_end_warm =
            effective_lr_cosine_with_rewarm(warmup - 1, total, peak, min_ratio, warmup, None, 256);
        assert!((lr_end_warm - peak).abs() < 1e-12);

        // Cosine midpoint and end floor.
        let mid = warmup + (total - warmup) / 2;
        let lr_mid =
            effective_lr_cosine_with_rewarm(mid, total, peak, min_ratio, warmup, None, 256);
        let expected_mid = peak * (0.5 * (1.0 + min_ratio));
        assert!((lr_mid - expected_mid).abs() < 1e-10);
        let lr_end =
            effective_lr_cosine_with_rewarm(total, total, peak, min_ratio, warmup, None, 256);
        assert!((lr_end - peak * min_ratio).abs() < 1e-12);

        // Resume rewarm ramps 0.25*base -> 0.625*base -> 1.0*base over rewarm_steps.
        let resume_at = 3_000;
        let base_start =
            effective_lr_cosine_with_rewarm(resume_at, total, peak, min_ratio, warmup, None, 256);
        let rw_start = effective_lr_cosine_with_rewarm(
            resume_at,
            total,
            peak,
            min_ratio,
            warmup,
            Some(resume_at),
            256,
        );
        assert!((rw_start - 0.25 * base_start).abs() < 1e-12);

        let base_half = effective_lr_cosine_with_rewarm(
            resume_at + 128,
            total,
            peak,
            min_ratio,
            warmup,
            None,
            256,
        );
        let rw_half = effective_lr_cosine_with_rewarm(
            resume_at + 128,
            total,
            peak,
            min_ratio,
            warmup,
            Some(resume_at),
            256,
        );
        assert!((rw_half - 0.625 * base_half).abs() < 1e-12);

        let base_done = effective_lr_cosine_with_rewarm(
            resume_at + 256,
            total,
            peak,
            min_ratio,
            warmup,
            None,
            256,
        );
        let rw_done = effective_lr_cosine_with_rewarm(
            resume_at + 256,
            total,
            peak,
            min_ratio,
            warmup,
            Some(resume_at),
            256,
        );
        assert!((rw_done - base_done).abs() < 1e-12);
    }

    #[test]
    fn wsd_lr_schedule_warmup_plateau_1_minus_sqrt_cooldown() {
        let sched = WsdLrSchedule::new(1_000, 10_000, 0.20, 4e-4, 4e-5);
        assert_eq!(sched.cooldown_steps(), 2_000);
        assert_eq!(sched.cooldown_start(), 8_000);

        // Warmup ramp.
        assert!((sched.lr_at(0) - 4e-7).abs() < 1e-12);
        assert!((sched.lr_at(999) - 4e-4).abs() < 1e-12);

        // Stable plateau across [1000, 7999].
        assert!((sched.lr_at(1_000) - 4e-4).abs() < 1e-12);
        assert!((sched.lr_at(5_000) - 4e-4).abs() < 1e-12);
        assert!((sched.lr_at(7_999) - 4e-4).abs() < 1e-12);

        // 1 - sqrt(t) cooldown over 0..total_steps: step 8499 -> t = 500/2000 = 0.25 -> 1 - 0.5 = 0.5!
        let lr_qtr = sched.lr_at(8_499);
        let expected_qtr = 4e-5 + (4e-4 - 4e-5) * 0.5;
        assert!((lr_qtr - expected_qtr).abs() < 1e-12);

        // Monotonic non-increasing across cooldown down to exact min_lr on final step total_steps - 1.
        let mut prev = sched.lr_at(7_999);
        for s in (8_000..=9_999).step_by(25) {
            let cur = sched.lr_at(s);
            assert!(cur <= prev + 1e-15, "non-monotonic at step {s}: {cur} > {prev}");
            prev = cur;
        }
        assert!((sched.lr_at(9_999) - 4e-5).abs() < 1e-12);
        assert!((sched.lr_at(10_000) - 4e-5).abs() < 1e-12);
        assert!((sched.lr_at(12_000) - 4e-5).abs() < 1e-12);

        // 1-step cooldown edge case: final executed step total_steps - 1 hits exact min_lr.
        let cd1 = WsdLrSchedule::new(2, 10, 0.10, 1e-3, 1e-4);
        assert_eq!(cd1.cooldown_steps(), 1);
        assert_eq!(cd1.cooldown_start(), 9);
        assert!((cd1.lr_at(8) - 1e-3).abs() < 1e-12);
        assert!((cd1.lr_at(9) - 1e-4).abs() < 1e-12);

        // Post-resume rewarm check.
        let rw0 = sched.lr_at_with_rewarm(4_000, Some(4_000), 100);
        assert!((rw0 - 1e-4).abs() < 1e-12);
        let rw_done = sched.lr_at_with_rewarm(4_100, Some(4_000), 100);
        assert!((rw_done - 4e-4).abs() < 1e-12);

        // Edge case: cooldown_frac == 0 stays flat; warmup == 0 starts at base_lr.
        let flat = WsdLrSchedule::new(0, 100, 0.0, 1e-3, 1e-4);
        assert_eq!(flat.cooldown_steps(), 0);
        assert!((flat.lr_at(0) - 1e-3).abs() < 1e-12);
        assert!((flat.lr_at(100) - 1e-3).abs() < 1e-12);
    }

    #[test]
    fn overlap_boundary_drain_and_deterministic_iter_seed() {
        assert!(can_overlap_next_iter(10, 100, true, false, false, false, false, 1, 1));
        assert!(!can_overlap_next_iter(10, 100, false, false, false, false, false, 1, 1));
        assert!(!can_overlap_next_iter(10, 100, true, true, false, false, false, 1, 1));
        assert!(!can_overlap_next_iter(10, 100, true, false, true, false, false, 1, 1));
        assert!(!can_overlap_next_iter(10, 100, true, false, false, true, false, 1, 1));
        assert!(!can_overlap_next_iter(10, 100, true, false, false, false, true, 1, 1));
        assert!(!can_overlap_next_iter(10, 100, true, false, false, false, false, 1, 2));
        assert!(!can_overlap_next_iter(99, 100, true, false, false, false, false, 1, 1));

        let s1 = deterministic_iter_seed(42, 7);
        let s2 = deterministic_iter_seed(42, 7);
        let s3 = deterministic_iter_seed(42, 8);
        let s4 = deterministic_iter_seed(43, 7);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
        assert_ne!(s1, s4);
    }

    #[test]
    fn wave41b_pipeline_select_capped_root_policy_cases() {
        use cortex_env::EvalScore;

        let make_stats = |probs: &[f32]| -> Vec<RootActionStat<usize>> {
            probs
                .iter()
                .enumerate()
                .map(|(i, &p)| RootActionStat {
                    action: i,
                    visits: 1,
                    immediate_eval: EvalScore::scalar(i as f32),
                    eval: EvalScore::scalar(i as f32),
                    prob: p,
                })
                .collect()
        };

        let mut act_out = Vec::new();
        let mut p_sc = Vec::new();
        let mut i_sc = Vec::new();

        // 1. 64 equal-prob actions capped at 32 -> retained sum == 1.0, actions 0..32.
        let equal_stats = make_stats(&vec![1.0 / 64.0; 64]);
        let (probs, pw) =
            select_capped_root_policy(&equal_stats, 32, &mut act_out, &mut p_sc, &mut i_sc);
        assert_eq!(pw, 1.0);
        assert_eq!(act_out, (0..32).collect::<Vec<_>>());
        assert_eq!(probs.len(), 32);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "expected sum 1.0, got {sum}");
        assert!(probs.iter().all(|&p| (p - (1.0 / 32.0)).abs() < 1e-6));

        // 2. Dominant last action at index 63 capped at 32 -> retained and aligned.
        let mut dom_probs = vec![0.1f32 / 63.0; 64];
        dom_probs[63] = 0.9;
        let dom_stats = make_stats(&dom_probs);
        let (probs, pw) =
            select_capped_root_policy(&dom_stats, 32, &mut act_out, &mut p_sc, &mut i_sc);
        assert_eq!(pw, 1.0);
        assert_eq!(act_out.len(), 32);
        assert_eq!(act_out[31], 63);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "expected sum 1.0, got {sum}");
        let expected_sum = 0.9f64 + 31.0 * ((0.1f32 / 63.0) as f64);
        assert!((probs[31] - (0.9f64 / expected_sum) as f32).abs() < 1e-6);

        // 3. Ties -> deterministic lowest-index tie-break.
        let tie_stats = make_stats(&[0.05, 0.25, 0.25, 0.25, 0.15, 0.05]);
        let (probs, pw) =
            select_capped_root_policy(&tie_stats, 2, &mut act_out, &mut p_sc, &mut i_sc);
        assert_eq!(pw, 1.0);
        assert_eq!(act_out, vec![1, 2]);
        assert!((probs[0] - 0.5).abs() < 1e-6);
        assert!((probs[1] - 0.5).abs() < 1e-6);

        // 4. Zero-mass / subnormal / NaN / cap == 0 -> suppressed (prior_weight = 0.0).
        for bad in [
            vec![0.0; 64],
            vec![1e-40; 64],
            vec![1e-14; 64],
            vec![f32::NAN; 64],
            vec![f32::INFINITY; 64],
        ] {
            let stats = make_stats(&bad);
            let (probs, pw) =
                select_capped_root_policy(&stats, 32, &mut act_out, &mut p_sc, &mut i_sc);
            assert_eq!(pw, 0.0);
            assert_eq!(act_out.len(), 32);
            assert!(probs.iter().all(|&p| p == 0.0));
        }
        let (probs_zero_cap, pw_zero_cap) =
            select_capped_root_policy(&equal_stats, 0, &mut act_out, &mut p_sc, &mut i_sc);
        assert_eq!(pw_zero_cap, 0.0);
        assert!(act_out.is_empty());
        assert!(probs_zero_cap.is_empty());

        // 5. Empty & uncapped bitwise parity (no sorting or renormalization).
        let empty_stats: Vec<RootActionStat<usize>> = Vec::new();
        let (ep, epw) =
            select_capped_root_policy(&empty_stats, 32, &mut act_out, &mut p_sc, &mut i_sc);
        assert!(act_out.is_empty());
        assert!(ep.is_empty());
        assert_eq!(epw, 1.0);

        let raw = [0.111_111_1_f32, 0.333_333_3_f32, 0.222_222_2_f32];
        let uncapped = make_stats(&raw);
        let (up, upw) =
            select_capped_root_policy(&uncapped, 4, &mut act_out, &mut p_sc, &mut i_sc);
        assert_eq!(upw, 1.0);
        assert_eq!(act_out, vec![0, 1, 2]);
        for (a, b) in up.iter().zip(&raw) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn wave41b_collect_rollouts_preserves_mass_and_dominant_last_action_under_cap() {
        use cortex_env::{EvalScore, FeatureSchema, TerminalMetrics};

        #[derive(Clone)]
        struct WideActionEnv {
            done: bool,
            chosen: usize,
        }
        impl Env for WideActionEnv {
            type Action = usize;
            type Goal = ();
            fn legal_actions_into(&self, out: &mut Vec<usize>) {
                out.clear();
                if !self.done {
                    out.extend(0..64);
                }
            }
            fn apply(&mut self, a: &usize) -> Result<(), &'static str> {
                self.chosen = *a;
                self.done = true;
                Ok(())
            }
            fn is_terminal(&self) -> bool {
                self.done
            }
            fn terminal_metrics(&self) -> TerminalMetrics {
                TerminalMetrics {
                    value: 0.5,
                    score: 100.0,
                    is_win: true,
                    ..Default::default()
                }
            }
            fn state_hash(&self) -> u64 {
                ((self.done as u64) << 8) | (self.chosen as u64)
            }
            fn default_goal(&self) {}
        }

        struct WideEnc;
        impl FeatureEncoder<WideActionEnv> for WideEnc {
            fn schema(&self) -> FeatureSchema {
                FeatureSchema::new("wide64", 2, 4, 2)
            }
            fn encode_state(
                &self,
                s: &WideActionEnv,
                _g: &(),
                e: &mut Vec<f32>,
                g: &mut Vec<f32>,
            ) -> usize {
                e.clear();
                e.extend_from_slice(&[s.chosen as f32, 1.0]);
                g.clear();
                g.extend_from_slice(&[1.0, 0.0]);
                1
            }
            fn encode_actions(&self, _s: &WideActionEnv, acts: &[usize], out: &mut Vec<f32>) {
                out.clear();
                for &a in acts {
                    out.extend_from_slice(&[
                        a as f32,
                        (a % 5) as f32 + 10.0,
                        (a / 5) as f32 + 100.0,
                        a as f32 * 0.1,
                    ]);
                }
            }
        }

        struct WideEval {
            dominant_last: bool,
        }
        impl Evaluator<WideActionEnv> for WideEval {
            fn eval_state(&self, s: &WideActionEnv, _g: &()) -> EvalScore {
                if self.dominant_last && s.done && s.chosen == 63 {
                    EvalScore::scalar(10.0)
                } else {
                    EvalScore::scalar(0.0)
                }
            }
            fn prior_actions(
                &self,
                _s: &WideActionEnv,
                acts: &[usize],
                _g: &(),
                out: &mut Vec<f32>,
            ) {
                out.clear();
                out.resize(acts.len(), 0.0);
            }
        }

        let bcfg = BeamConfig {
            width: 64,
            depth: 1,
            max_root_expand: 64,
            child_branch: 64,
            deep_width: 64,
            deep_depth: 1,
            policy_temp: 1.0,
            sample_temp: 0.0,
            playout_beam_prob: 1.0,
            dirichlet_eps: 0.0,
            ..BeamConfig::selfplay_fast()
        };
        let sp_cfg = SelfPlayConfig {
            max_steps: 1,
            max_recorded_actions: 32,
            value_bins: 11,
            ..Default::default()
        };

        // Case A: 64 equal-priority actions capped at 32 -> mass == 1.0 (not 0.5).
        let equal_batch = collect_rollouts_parallel(
            &[1],
            &|_| WideActionEnv { done: false, chosen: 0 },
            &WideEnc,
            &WideEval { dominant_last: false },
            &bcfg,
            &sp_cfg,
        );
        assert_eq!(equal_batch.transitions.len(), 1);
        let tr_eq = &equal_batch.transitions[0];
        assert_eq!(tr_eq.num_actions, 32);
        assert_eq!(tr_eq.prior_weight, 1.0);
        let eq_sum: f32 = tr_eq.root_probs.iter().sum();
        assert!((eq_sum - 1.0).abs() < 1e-5, "equal sum={eq_sum}");

        // Case B: Dominant action 63 capped at 32 -> action 63 retained & aligned with its prob.
        let dom_batch = collect_rollouts_parallel(
            &[1],
            &|_| WideActionEnv { done: false, chosen: 0 },
            &WideEnc,
            &WideEval { dominant_last: true },
            &bcfg,
            &sp_cfg,
        );
        assert_eq!(dom_batch.transitions.len(), 1);
        let tr_dom = &dom_batch.transitions[0];
        assert_eq!(tr_dom.num_actions, 32);
        assert_eq!(tr_dom.prior_weight, 1.0);
        let dom_sum: f32 = tr_dom.root_probs.iter().sum();
        assert!((dom_sum - 1.0).abs() < 1e-5, "dom sum={dom_sum}");
        let (max_slot, &max_p) = tr_dom
            .root_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(max_p > 0.99, "expected dominant prob > 0.99, got {max_p}");
        assert_eq!(tr_dom.actions[max_slot * 4], 63.0);
        assert_eq!(tr_dom.actions[max_slot * 4 + 1], (63 % 5) as f32 + 10.0);
        assert_eq!(tr_dom.actions[max_slot * 4 + 2], (63 / 5) as f32 + 100.0);
        assert_eq!(tr_dom.actions[max_slot * 4 + 3], 63.0 * 0.1);
    }
}
