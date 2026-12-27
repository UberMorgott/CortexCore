//! Neural (`CpuNetEvaluator`) and residual (`HybridEvaluator`) adapters implementing `Evaluator<E>`.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;

use cortex_env::{Env, EvalScore, Evaluator, FeatureEncoder};
use cortex_nn::{CpuNet, CpuScratch};

struct TlsInfer {
    entities: Vec<f32>,
    mask: Vec<f32>,
    goal: Vec<f32>,
    actions: Vec<f32>,
    scratch: Option<CpuScratch>,
}

impl Default for TlsInfer {
    fn default() -> Self {
        Self {
            entities: Vec::with_capacity(64 * 64),
            mask: Vec::with_capacity(64),
            goal: Vec::with_capacity(16),
            actions: Vec::with_capacity(64 * 64),
            scratch: None,
        }
    }
}

thread_local! {
    static TLS_INFER: RefCell<TlsInfer> = RefCell::new(TlsInfer::default());
}

/// Bridges an `Arc<CpuNet>` and domain `FeatureEncoder<E>` into a zero-allocation `Evaluator<E>`
/// with per-thread 1-entry trunk caching keyed by `(net_ptr, state_hash, goal_hash)`.
pub struct CpuNetEvaluator<E, F> {
    pub net: Arc<CpuNet>,
    pub encoder: F,
    /// Scales HL-Gauss `[-1, 1]` expectation into the domain's `EvalScore.value` range.
    pub value_scale: f32,
    _marker: PhantomData<fn() -> E>,
}

impl<E: Env, F: FeatureEncoder<E>> CpuNetEvaluator<E, F> {
    pub fn new(net: Arc<CpuNet>, encoder: F, value_scale: f32) -> Self {
        let schema = encoder.schema();
        assert_eq!(
            net.config().schema_hash,
            schema.schema_hash,
            "CpuNet schema_hash does not match FeatureEncoder schema"
        );
        Self {
            net,
            encoder,
            value_scale,
            _marker: PhantomData,
        }
    }

    fn ensure_trunk<'a>(
        &self,
        state: &E,
        goal: &E::Goal,
        tls: &'a mut TlsInfer,
    ) -> &'a mut CpuScratch {
        let cfg = self.net.config();
        let scratch = tls
            .scratch
            .get_or_insert_with(|| CpuScratch::for_config(cfg, 64));
        scratch.ensure_config(cfg);

        let n_ent = self
            .encoder
            .encode_state(state, goal, &mut tls.entities, &mut tls.goal);
        let goal_hash = self.encoder.goal_hash(&tls.goal);
        let state_hash = state.state_hash();
        let net_ptr = self.net.weights_ptr();

        if scratch.matches_cache(net_ptr, state_hash, goal_hash) {
            return scratch;
        }

        let n = n_ent.max(1);
        if n_ent == 0 {
            tls.entities.resize(cfg.entity_dim, 0.0);
        }
        tls.mask.clear();
        tls.mask.resize(n, 1.0);

        self.net
            .forward_trunk_scratch(&tls.entities, &tls.mask, &tls.goal, scratch);
        scratch.mark_cache(net_ptr, state_hash, goal_hash);
        scratch
    }
}

impl<E: Env, F: FeatureEncoder<E>> Evaluator<E> for CpuNetEvaluator<E, F> {
    fn eval_state(&self, state: &E, goal: &E::Goal) -> EvalScore {
        if state.is_terminal() {
            let tm = state.terminal_metrics();
            let v = tm.value.clamp(-1.0, 1.0) * self.value_scale;
            return EvalScore::with_aux(v, v, &tm.aux_targets);
        }
        TLS_INFER.with(|cell| {
            let mut tls = cell.borrow_mut();
            let scratch = self.ensure_trunk(state, goal, &mut tls);
            let dec = self.net.forward_value_scratch(scratch);
            let v = dec.value_unit * self.value_scale;
            EvalScore::with_aux(v, v, &dec.aux[..dec.aux_len as usize])
        })
    }

    fn prior_actions(
        &self,
        state: &E,
        actions: &[E::Action],
        goal: &E::Goal,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        if actions.is_empty() {
            return;
        }
        TLS_INFER.with(|cell| {
            let tls = &mut *cell.borrow_mut();
            let _ = self.ensure_trunk(state, goal, tls);
            self.encoder.encode_actions(state, actions, &mut tls.actions);
            let scratch = tls.scratch.as_mut().expect("trunk initialized");
            self.net
                .forward_priors_scratch(actions.len(), &tls.actions, &tls.goal, scratch, out);
        });
    }
}

/// Residual hybrid evaluator: 100% neural action priors (`NN_pri`) paired with a smooth
/// `(1 - w) * H_val + w * NN_val` value blend.
#[derive(Debug, Clone)]
pub struct HybridEvaluator<E, H, N> {
    pub heuristic: H,
    pub neural: N,
    pub nn_val_weight: f32,
    _marker: PhantomData<fn() -> E>,
}

impl<E, H, N> HybridEvaluator<E, H, N>
where
    E: Env,
    H: Evaluator<E>,
    N: Evaluator<E>,
{
    pub fn new(heuristic: H, neural: N, nn_val_weight: f32) -> Self {
        Self {
            heuristic,
            neural,
            nn_val_weight: nn_val_weight.clamp(0.0, 1.0),
            _marker: PhantomData,
        }
    }
}

impl<E, H, N> Evaluator<E> for HybridEvaluator<E, H, N>
where
    E: Env,
    H: Evaluator<E>,
    N: Evaluator<E>,
{
    fn eval_state(&self, state: &E, goal: &E::Goal) -> EvalScore {
        let w = self.nn_val_weight;
        if w <= 0.0 || state.is_terminal() {
            return self.heuristic.eval_state(state, goal);
        }
        if w >= 1.0 {
            return self.neural.eval_state(state, goal);
        }
        let h = self.heuristic.eval_state(state, goal);
        let n = self.neural.eval_state(state, goal);
        h.blend(n, w)
    }

    fn eval_states_batch(&self, states: &[E], goals: &[E::Goal], out: &mut Vec<EvalScore>) {
        let w = self.nn_val_weight;
        if w <= 0.0 {
            self.heuristic.eval_states_batch(states, goals, out);
            return;
        }
        if w >= 1.0 {
            self.neural.eval_states_batch(states, goals, out);
            return;
        }
        out.clear();
        out.reserve(states.len());
        for (s, g) in states.iter().zip(goals.iter()) {
            out.push(self.eval_state(s, g));
        }
    }

    fn prior_actions(
        &self,
        state: &E,
        actions: &[E::Action],
        goal: &E::Goal,
        out: &mut Vec<f32>,
    ) {
        self.neural.prior_actions(state, actions, goal, out);
    }
}
