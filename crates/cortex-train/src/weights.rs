//! Clamped GradNorm-style `DynamicTaskWeights` with strict zero-mask preservation.

/// Safe lower/upper bounds preventing multi-task head starvation (learned from Phoenix Point v3).
pub const WEIGHT_MIN: f32 = 0.65;
pub const PRIOR_WEIGHT_MIN: f32 = 1.20;
pub const WEIGHT_MAX: f32 = 1.50;

const EMA_DECAY: f32 = 0.90;
const ALPHA: f32 = 0.5;

/// Dynamic inverse-training-rate task weight balancer across `N` loss heads (head `0` = policy prior).
///
/// Guarantees:
/// - Head `0` stays floored at `prior_min` (default `1.20`) so policy never starves under fast-converging value heads.
/// - All other heads stay clamped to `[WEIGHT_MIN, WEIGHT_MAX]` (`[0.65, 1.50]`).
/// - Mean weight across all heads is projected onto `1.0`.
/// - Zero-mask rule: heads with `active_mask <= 0.0` never update `l0` or loss EMA.
#[derive(Debug, Clone)]
pub struct DynamicTaskWeights {
    weights: Vec<f32>,
    l0: Vec<Option<f32>>,
    ema: Vec<f32>,
    prior_min: f32,
}

impl DynamicTaskWeights {
    pub fn new(num_heads: usize) -> Self {
        Self::with_prior_floor(num_heads, PRIOR_WEIGHT_MIN)
    }

    pub fn with_prior_floor(num_heads: usize, prior_min: f32) -> Self {
        let n = num_heads.max(1);
        let prior_min = prior_min.clamp(WEIGHT_MIN, WEIGHT_MAX);
        let mut weights = vec![1.0f32; n];
        if n > 1 {
            weights[0] = prior_min;
            let other = ((n as f32 - prior_min) / (n - 1) as f32).clamp(WEIGHT_MIN, WEIGHT_MAX);
            for w in &mut weights[1..] {
                *w = other;
            }
        }
        Self {
            weights,
            l0: vec![None; n],
            ema: vec![0.0; n],
            prior_min,
        }
    }

    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    #[inline]
    pub fn ema(&self) -> &[f32] {
        &self.ema
    }

    pub fn update(&mut self, losses: &[f32], active_masks: &[f32]) {
        let n = self.weights.len();
        assert_eq!(losses.len(), n);
        assert_eq!(active_masks.len(), n);

        let mut any_post_init = false;
        for i in 0..n {
            if active_masks[i] <= 0.0 || !losses[i].is_finite() {
                continue;
            }
            let v = losses[i].max(0.0);
            match self.l0[i] {
                None => {
                    let init = v.max(1e-4);
                    self.l0[i] = Some(init);
                    self.ema[i] = init;
                }
                Some(_) => {
                    if v > 0.0 {
                        self.ema[i] = EMA_DECAY * self.ema[i] + (1.0 - EMA_DECAY) * v;
                    }
                    any_post_init = true;
                }
            }
        }

        if !any_post_init || n == 1 {
            return;
        }

        let mut ratios = vec![1.0f32; n];
        for i in 0..n {
            if let Some(l0_i) = self.l0[i] {
                ratios[i] = (self.ema[i] / l0_i).max(1e-4);
            }
        }
        let mean_ratio = (ratios.iter().sum::<f32>() / n as f32).max(1e-6);

        for i in 0..n {
            if self.l0[i].is_some() {
                let lo = if i == 0 { self.prior_min } else { WEIGHT_MIN };
                let r_i = (ratios[i] / mean_ratio).clamp(0.05, 20.0);
                let target_w = self.weights[i] * r_i.powf(ALPHA);
                self.weights[i] =
                    (0.85 * self.weights[i] + 0.15 * target_w).clamp(lo, WEIGHT_MAX);
            }
        }

        for _ in 0..16 {
            let mean_w = (self.weights.iter().sum::<f32>() / n as f32).max(1e-6);
            for (i, w) in self.weights.iter_mut().enumerate() {
                let lo = if i == 0 { self.prior_min } else { WEIGHT_MIN };
                *w = (*w / mean_w).clamp(lo, WEIGHT_MAX);
            }
        }
    }
}
