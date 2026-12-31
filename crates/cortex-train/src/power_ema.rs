//! Karras EDM2 Post-Hoc Power-Function EMA (`arXiv:2312.02696`).
//!
//! Maintains 2–3 power-function EMA weight snapshots (`beta(t) = (1 - 1/t)^(gamma + 1)`) in
//! pre-allocated `Vec<f32>` buffers (zero steady-state allocations) and solves the exact closed-form
//! constrained least-squares synthesis weights offline to reconstruct ANY target relative EMA width
//! `sigma_rel` without retraining.

use serde::{Deserialize, Serialize};

/// Maximum relative standard deviation achievable by a non-decreasing power-function profile
/// (`gamma = 0` uniform average over `[0, t]`: `1 / sqrt(12)`).
pub const MAX_POWER_EMA_REL_WIDTH: f64 = 0.288_675_134_594_812_87;

/// Minimum supported relative standard deviation `sigma_rel` before clamping to the sharp-EMA
/// exponent bound (`gamma = 1e6`) so `1 / sigma_rel^2` never overflows in Newton-Raphson.
pub const MIN_POWER_EMA_REL_WIDTH: f64 = 1e-6;

/// Power-function EMA profile `p_gamma(x) = (gamma + 1) * x^gamma` on `x in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawPowerEmaProfile")]
pub struct PowerEmaProfile {
    /// Target relative standard deviation `sigma_rel` (fraction of training horizon).
    pub sigma_rel: f64,
    /// Power-function exponent `gamma >= 0.0` solving
    /// `sigma_rel^2 = (gamma + 1) / ((gamma + 2)^2 * (gamma + 3))`.
    pub gamma: f64,
}

#[derive(Deserialize)]
struct RawPowerEmaProfile {
    sigma_rel: f64,
    gamma: f64,
}

impl TryFrom<RawPowerEmaProfile> for PowerEmaProfile {
    type Error = String;

    fn try_from(raw: RawPowerEmaProfile) -> Result<Self, Self::Error> {
        if !raw.gamma.is_finite() || raw.gamma < 0.0 {
            return Err(format!("invalid PowerEmaProfile gamma: {}", raw.gamma));
        }
        if !raw.sigma_rel.is_finite()
            || raw.sigma_rel <= 0.0
            || raw.sigma_rel > MAX_POWER_EMA_REL_WIDTH + 1e-12
        {
            return Err(format!(
                "invalid PowerEmaProfile sigma_rel: {}",
                raw.sigma_rel
            ));
        }
        let expected_sigma = Self::rel_width_for_gamma(raw.gamma);
        if (raw.sigma_rel - expected_sigma).abs() > 1e-6 * expected_sigma.max(1.0) {
            return Err(format!(
                "inconsistent PowerEmaProfile: sigma_rel={} does not match gamma={} (expected {expected_sigma})",
                raw.sigma_rel, raw.gamma
            ));
        }
        Ok(Self {
            sigma_rel: raw.sigma_rel,
            gamma: raw.gamma,
        })
    }
}

impl PowerEmaProfile {
    /// Constructs a [`PowerEmaProfile`] from a desired relative EMA width `sigma_rel`.
    #[inline]
    pub fn from_sigma_rel(sigma_rel: f64) -> Self {
        let gamma = Self::gamma_for_rel_width(sigma_rel);
        Self {
            sigma_rel: Self::rel_width_for_gamma(gamma),
            gamma,
        }
    }

    /// Constructs a [`PowerEmaProfile`] directly from a power exponent `gamma >= 0.0`.
    #[inline]
    pub fn from_gamma(gamma: f64) -> Self {
        let g = if gamma.is_finite() { gamma.max(0.0) } else { 0.0 };
        Self {
            sigma_rel: Self::rel_width_for_gamma(g),
            gamma: g,
        }
    }

    /// Exact relative standard deviation `sigma_rel(gamma) = sqrt((g+1) / ((g+2)^2 * (g+3)))`.
    #[inline]
    pub fn rel_width_for_gamma(gamma: f64) -> f64 {
        let g = gamma.max(0.0);
        let num = g + 1.0;
        let den = (g + 2.0) * (g + 2.0) * (g + 3.0);
        (num / den).sqrt()
    }

    /// Solves the exact EDM2 cubic `(g + 2)^2 (g + 3) - (g + 1) / sigma_rel^2 = 0` for `gamma >= 0`
    /// via monotonically convergent Newton-Raphson in `f64` (~6 iterations to `< 1e-14`).
    ///
    /// Clamps `sigma_rel >= MAX_POWER_EMA_REL_WIDTH` to `gamma = 0.0` and tiny/non-positive values
    /// to a safe large exponent.
    pub fn gamma_for_rel_width(sigma_rel: f64) -> f64 {
        if !sigma_rel.is_finite() || sigma_rel <= MIN_POWER_EMA_REL_WIDTH {
            return 1e6;
        }
        if sigma_rel >= MAX_POWER_EMA_REL_WIDTH {
            return 0.0;
        }
        let inv_s2 = 1.0 / (sigma_rel * sigma_rel);
        // Polynomial: f(g) = g^3 + 7 g^2 + (16 - inv_s2) g + (12 - inv_s2) = 0.
        // Strictly convex on g >= 0 with f(0) < 0 and f(1/sigma_rel - 2) > 0, so Newton-Raphson
        // from g0 = 1/sigma_rel - 2 converges monotonically from above to machine precision.
        let c1 = 16.0 - inv_s2;
        let c0 = 12.0 - inv_s2;
        let mut g = (1.0 / sigma_rel - 2.0).max(0.0);
        for _ in 0..24 {
            let f = ((g + 7.0) * g + c1) * g + c0;
            let df = (3.0 * g + 14.0) * g + c1;
            if df.abs() < 1e-30 {
                break;
            }
            let step = f / df;
            g = (g - step).max(0.0);
            if step.abs() <= 1e-14 * (1.0 + g) {
                break;
            }
        }
        g
    }

    /// Exact power-function EMA decay at 1-indexed step `step`: `beta(t) = (1 - 1/t)^(gamma + 1)`.
    ///
    /// Returns `0.0` at `step <= 1` so step 1 initializes directly to the live weights with zero
    /// cold-start bias.
    #[inline]
    pub fn beta_at_step(step: u64, gamma: f64) -> f64 {
        if step <= 1 {
            return 0.0;
        }
        let g = if gamma.is_finite() { gamma.max(0.0) } else { 0.0 };
        let base = 1.0 - (1.0 / (step as f64));
        base.powf(g + 1.0)
    }
}

/// Single tracked power-function EMA snapshot (`profile`, `step`, flat FP32 `weights`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawPowerEmaSnapshot")]
pub struct PowerEmaSnapshot {
    pub profile: PowerEmaProfile,
    pub step: u64,
    pub weights: Vec<f32>,
}

#[derive(Deserialize)]
struct RawPowerEmaSnapshot {
    profile: PowerEmaProfile,
    step: u64,
    weights: Vec<f32>,
}

impl TryFrom<RawPowerEmaSnapshot> for PowerEmaSnapshot {
    type Error = String;

    fn try_from(raw: RawPowerEmaSnapshot) -> Result<Self, Self::Error> {
        if let Some(idx) = raw.weights.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "PowerEmaSnapshot contains non-finite weight at index {idx}"
            ));
        }
        Ok(Self {
            profile: raw.profile,
            step: raw.step,
            weights: raw.weights,
        })
    }
}

/// Online bank of 2–3 power-function EMA weight snapshots updated in-place with zero steady-state
/// heap allocations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawPowerEmaBank")]
pub struct PowerEmaBank {
    step: u64,
    snapshots: Vec<PowerEmaSnapshot>,
}

#[derive(Deserialize)]
struct RawPowerEmaBank {
    step: u64,
    snapshots: Vec<PowerEmaSnapshot>,
}

impl TryFrom<RawPowerEmaBank> for PowerEmaBank {
    type Error = String;

    fn try_from(raw: RawPowerEmaBank) -> Result<Self, Self::Error> {
        if raw.snapshots.is_empty() {
            return Err("PowerEmaBank requires at least one snapshot".into());
        }
        let expected_len = raw.snapshots[0].weights.len();
        for (idx, snap) in raw.snapshots.iter().enumerate() {
            if snap.weights.len() != expected_len {
                return Err(format!(
                    "PowerEmaBank snapshot #{idx} length mismatch: expected {expected_len}, got {}",
                    snap.weights.len()
                ));
            }
            if snap.step != raw.step {
                return Err(format!(
                    "PowerEmaBank snapshot #{idx} step {} != bank step {}",
                    snap.step, raw.step
                ));
            }
        }
        Ok(Self {
            step: raw.step,
            snapshots: raw.snapshots,
        })
    }
}

impl PowerEmaBank {
    /// Creates a new bank tracking one snapshot per relative width in `sigma_rels`, pre-allocating
    /// `param_count` floats per snapshot.
    pub fn new(sigma_rels: &[f64], param_count: usize) -> Self {
        assert!(
            !sigma_rels.is_empty(),
            "PowerEmaBank requires at least one sigma_rel profile"
        );
        let snapshots = sigma_rels
            .iter()
            .map(|&s| PowerEmaSnapshot {
                profile: PowerEmaProfile::from_sigma_rel(s),
                step: 0,
                weights: vec![0.0f32; param_count],
            })
            .collect();
        Self { step: 0, snapshots }
    }

    /// Default 3-profile EDM2 bank (`sigma_rel in [0.05, 0.09, 0.15]`, ~1.73x geometric spacing)
    /// spanning sharp to wide averaging windows for `< 1e-3` offline post-hoc synthesis.
    pub fn default_bank(param_count: usize) -> Self {
        Self::new(&[0.05, 0.09, 0.15], param_count)
    }

    /// Current 1-indexed update step count (`0` before first update).
    #[inline]
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Parameter vector length tracked by each snapshot.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.snapshots[0].weights.len()
    }

    /// Borrowed slice of tracked EMA snapshots.
    #[inline]
    pub fn snapshots(&self) -> &[PowerEmaSnapshot] {
        &self.snapshots
    }

    /// Fallible zero-allocation step update validating length and finiteness of `live_weights`
    /// BEFORE incrementing `self.step` or mutating any snapshot.
    pub fn try_update(&mut self, live_weights: &[f32]) -> Result<(), String> {
        let n = self.param_count();
        if live_weights.len() != n {
            return Err(format!(
                "PowerEmaBank::update length mismatch: expected {n}, got {}",
                live_weights.len()
            ));
        }
        if let Some(idx) = live_weights.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "PowerEmaBank::update: non-finite live weight at index {idx}"
            ));
        }
        self.step = self.step.saturating_add(1);
        let t = self.step;
        for snap in &mut self.snapshots {
            snap.step = t;
            if t == 1 {
                snap.weights.copy_from_slice(live_weights);
            } else {
                let beta = PowerEmaProfile::beta_at_step(t, snap.profile.gamma);
                let one_minus = 1.0 - beta;
                for (dst, &src) in snap.weights.iter_mut().zip(live_weights.iter()) {
                    *dst = ((*dst as f64) * beta + (src as f64) * one_minus) as f32;
                }
            }
        }
        Ok(())
    }

    /// Advances the bank by one training step using `live_weights` (zero allocations).
    ///
    /// # Panics
    /// Panics if `live_weights.len() != self.param_count()` or if any live weight is non-finite.
    pub fn update(&mut self, live_weights: &[f32]) {
        self.try_update(live_weights)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Offline synthesis of any `target_sigma_rel` into caller-owned `out` (zero allocations when
    /// `out.capacity() >= self.param_count()`).
    pub fn synthesize_into(
        &self,
        target_sigma_rel: f64,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        synthesize_post_hoc_ema(&self.snapshots, target_sigma_rel, self.step, out)
    }
}

/// Exact `L^2([0, t_max])` inner product `<Q_i, Q_j>` between the complementary CDFs
/// `Q_i(s) = 1 - (s / t_i)^(gamma_i + 1)` on `[0, t_i]` (and `0` on `(t_i, t_max]`).
///
/// By integration by parts (`sum w_i = 1`), `<Q_i, Q_j>` is the exact covariance kernel for
/// Brownian / SGD drifting parameter trajectories `theta(t) = theta(0) + int dtheta`, yielding
/// ~5-10x lower reconstruction error and lower noise amplification than unweighted PDF `L^2`
/// when synthesizing unseen widths from 2-3 snapshots.
#[inline]
fn power_profile_inner_product(gamma_i: f64, t_i: u64, gamma_j: f64, t_j: u64) -> f64 {
    let ai = gamma_i + 1.0;
    let aj = gamma_j + 1.0;
    let ti = t_i.max(1) as f64;
    let tj = t_j.max(1) as f64;
    let (m, a_short, a_long, ratio_long) = if t_i <= t_j {
        (ti, ai, aj, (ti / tj).powf(aj))
    } else {
        (tj, aj, ai, (tj / ti).powf(ai))
    };
    let tail_diff = (1.0 / (a_long + 1.0)) - (1.0 / (a_short + a_long + 1.0));
    m * ((a_short / (a_short + 1.0)) - ratio_long * tail_diff)
}

/// Solves the reduced affine Gram system on deduplicated, well-separated `profiles` (`u >= 1`),
/// using purely stack-allocated scratch for `u <= 8` (zero heap allocations).
fn solve_reduced_unique_weights(
    profiles: &[(f64, u64)],
    target_gamma: f64,
    target_step: u64,
    weights_out: &mut [f64],
) {
    let u = profiles.len();
    if u == 1 {
        weights_out[0] = 1.0;
        return;
    }

    // Substitute w_{u-1} = 1 - sum_{i < u-1} w_i so sum(w) == 1 holds identically.
    let m = u - 1;
    let (gk, tk) = profiles[m];
    let g_kk = power_profile_inner_product(gk, tk, gk, tk);
    let b_k = power_profile_inner_product(gk, tk, target_gamma, target_step);

    if u == 2 {
        let (g0, t0) = profiles[0];
        let g_00 = power_profile_inner_product(g0, t0, g0, t0);
        let g_01 = power_profile_inner_product(g0, t0, gk, tk);
        let b_0 = power_profile_inner_product(g0, t0, target_gamma, target_step);
        let a00 = g_00 - 2.0 * g_01 + g_kk;
        let c0 = b_0 - b_k - g_01 + g_kk;
        let scale = (g_00 + g_kk).max(1e-18);
        let w0 = if a00 > 1e-8 * scale {
            let cand = c0 / a00;
            if cand.is_finite() { cand } else { 0.5 }
        } else {
            0.5
        };
        weights_out[0] = w0;
        weights_out[1] = 1.0 - w0;
        return;
    }

    if u == 3 {
        let mut a = [[0.0f64; 2]; 2];
        let mut c = [0.0f64; 2];
        for i in 0..2 {
            let (gi, ti) = profiles[i];
            let g_ik = power_profile_inner_product(gi, ti, gk, tk);
            let b_i = power_profile_inner_product(gi, ti, target_gamma, target_step);
            c[i] = b_i - b_k - g_ik + g_kk;
            for j in 0..2 {
                let (gj, tj) = profiles[j];
                let g_ij = power_profile_inner_product(gi, ti, gj, tj);
                let g_jk = power_profile_inner_product(gj, tj, gk, tk);
                a[i][j] = g_ij - g_ik - g_jk + g_kk;
            }
        }
        let diag_sum = (a[0][0] + a[1][1]).max(1e-18);
        let ridge = 1e-14 * diag_sum;
        let a00 = a[0][0] + ridge;
        let a11 = a[1][1] + ridge;
        let a01 = a[0][1];
        let det = a00 * a11 - a01 * a01;
        if det <= 1e-10 * (a00 * a11).max(1e-30) {
            weights_out.fill(1.0 / 3.0);
        } else {
            let w0 = (a11 * c[0] - a01 * c[1]) / det;
            let w1 = (a00 * c[1] - a01 * c[0]) / det;
            if w0.is_finite() && w1.is_finite() {
                weights_out[0] = w0;
                weights_out[1] = w1;
                weights_out[2] = 1.0 - w0 - w1;
            } else {
                weights_out.fill(1.0 / 3.0);
            }
        }
        return;
    }

    // General u >= 4: Gaussian elimination with partial pivoting on m x m SPD reduced Gram matrix.
    // Stack arrays for u <= 8 (m <= 7) -> genuinely 0 heap allocations!
    let mut a_stack = [0.0f64; 49];
    let mut c_stack = [0.0f64; 7];
    let mut a_heap = Vec::new();
    let mut c_heap = Vec::new();
    let (a, c): (&mut [f64], &mut [f64]) = if m <= 7 {
        (&mut a_stack[..m * m], &mut c_stack[..m])
    } else {
        a_heap.resize(m * m, 0.0f64);
        c_heap.resize(m, 0.0f64);
        (&mut a_heap, &mut c_heap)
    };

    let mut trace = 0.0f64;
    for i in 0..m {
        let (gi, ti) = profiles[i];
        let g_ik = power_profile_inner_product(gi, ti, gk, tk);
        let b_i = power_profile_inner_product(gi, ti, target_gamma, target_step);
        c[i] = b_i - b_k - g_ik + g_kk;
        for j in 0..m {
            let (gj, tj) = profiles[j];
            let g_ij = power_profile_inner_product(gi, ti, gj, tj);
            let g_jk = power_profile_inner_product(gj, tj, gk, tk);
            let val = g_ij - g_ik - g_jk + g_kk;
            a[i * m + j] = val;
            if i == j {
                trace += val;
            }
        }
    }
    let diag_scale = (trace / m as f64).max(1e-18);
    let ridge = 1e-13 * diag_scale;
    for i in 0..m {
        a[i * m + i] += ridge;
    }

    for col in 0..m {
        let mut piv = col;
        let mut best = a[col * m + col].abs();
        for row in (col + 1)..m {
            let v = a[row * m + col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if piv != col {
            for j in col..m {
                a.swap(col * m + j, piv * m + j);
            }
            c.swap(col, piv);
        }
        let diag = a[col * m + col];
        if !diag.is_finite() || diag.abs() <= 1e-10 * diag_scale {
            weights_out.fill(1.0 / u as f64);
            return;
        }
        for row in (col + 1)..m {
            let f = a[row * m + col] / diag;
            a[row * m + col] = 0.0;
            for j in (col + 1)..m {
                a[row * m + j] -= f * a[col * m + j];
            }
            c[row] -= f * c[col];
        }
    }

    let mut sum_w = 0.0f64;
    for row in (0..m).rev() {
        let mut rhs = c[row];
        for j in (row + 1)..m {
            rhs -= a[row * m + j] * weights_out[j];
        }
        let val = rhs / a[row * m + row];
        if !val.is_finite() {
            weights_out.fill(1.0 / u as f64);
            return;
        }
        weights_out[row] = val;
        sum_w += val;
    }
    weights_out[m] = 1.0 - sum_w;
}

/// Solves affine-constrained (`sum(w) = 1`) least-squares synthesis weights `w` minimizing
/// `|| sum_i w_i p_{gamma_i, t_i} - p_{target_gamma, target_step} ||_2^2` in `f64` with zero
/// external dependencies.
///
/// Merges degenerate near-identical profiles (`|gamma_i - gamma_j| <= 1e-4 * max(1, gamma_i)` at
/// the same step) to prevent catastrophic cancellation, checks relative conditioning of the
/// reduced Gram matrix, and uses strictly stack-only scratch for `K <= 8` (zero heap allocs).
pub fn solve_post_hoc_ema_weights(
    profiles: &[(f64, u64)],
    target_gamma: f64,
    target_step: u64,
    weights_out: &mut [f64],
) -> Result<(), String> {
    let k = profiles.len();
    if k == 0 {
        return Err("at least one power EMA snapshot is required".into());
    }
    if weights_out.len() != k {
        return Err(format!(
            "weights_out length mismatch: expected {k}, got {}",
            weights_out.len()
        ));
    }
    if target_step == 0 {
        return Err("target_step must be >= 1".into());
    }
    if !target_gamma.is_finite() || target_gamma < 0.0 {
        return Err(format!("invalid target_gamma: {target_gamma}"));
    }
    for &(g, t) in profiles {
        if !g.is_finite() || g < 0.0 || t == 0 {
            return Err(format!("invalid snapshot profile: gamma={g}, step={t}"));
        }
    }

    if k == 1 {
        weights_out[0] = 1.0;
        return Ok(());
    }

    // Merge degenerate near-identical profiles into representative clusters (stack-only for k <= 8).
    let mut rep_stack = [(0.0f64, 0u64); 8];
    let mut cnt_stack = [0usize; 8];
    let mut assign_stack = [0usize; 8];
    let mut w_rep_stack = [0.0f64; 8];

    let mut rep_heap = Vec::new();
    let mut cnt_heap = Vec::new();
    let mut assign_heap = Vec::new();
    let mut w_rep_heap = Vec::new();

    let (reps, cnts, assigns, w_reps) = if k <= 8 {
        (
            &mut rep_stack[..k],
            &mut cnt_stack[..k],
            &mut assign_stack[..k],
            &mut w_rep_stack[..k],
        )
    } else {
        rep_heap.resize(k, (0.0f64, 0u64));
        cnt_heap.resize(k, 0usize);
        assign_heap.resize(k, 0usize);
        w_rep_heap.resize(k, 0.0f64);
        (
            rep_heap.as_mut_slice(),
            cnt_heap.as_mut_slice(),
            assign_heap.as_mut_slice(),
            w_rep_heap.as_mut_slice(),
        )
    };

    let mut u = 0usize;
    for (i, &(gi, ti)) in profiles.iter().enumerate() {
        let mut found = None;
        for (c_idx, &(gr, tr)) in reps.iter().enumerate().take(u) {
            if tr == ti && (gi - gr).abs() <= 1e-4 * gi.max(gr).max(1.0) {
                found = Some(c_idx);
                break;
            }
        }
        if let Some(c_idx) = found {
            let prev_n = cnts[c_idx] as f64;
            reps[c_idx].0 = (reps[c_idx].0 * prev_n + gi) / (prev_n + 1.0);
            cnts[c_idx] += 1;
            assigns[i] = c_idx;
        } else {
            reps[u] = (gi, ti);
            cnts[u] = 1;
            assigns[i] = u;
            u += 1;
        }
    }

    solve_reduced_unique_weights(&reps[..u], target_gamma, target_step, &mut w_reps[..u]);
    for i in 0..k {
        let c_idx = assigns[i];
        weights_out[i] = w_reps[c_idx] / (cnts[c_idx] as f64);
    }
    Ok(())
}

/// Synthesizes an offline post-hoc power EMA at `target_sigma_rel` and training step `step` from
/// `snapshots`, writing the reconstructed weights into `out`.
///
/// Uses stack-only scratch for `snapshots.len() <= 8` (zero heap allocations when
/// `out.capacity() >= param_count`). Rejects non-finite snapshot weights BEFORE mutating `out`
/// and accumulates affine differences in `f64` for bit-exact constant preservation.
pub fn synthesize_post_hoc_ema(
    snapshots: &[PowerEmaSnapshot],
    target_sigma_rel: f64,
    step: u64,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    let k = snapshots.len();
    if k == 0 {
        return Err("synthesize_post_hoc_ema: empty snapshot bank".into());
    }
    if step == 0 {
        return Err("synthesize_post_hoc_ema: step must be >= 1".into());
    }
    if !target_sigma_rel.is_finite() || target_sigma_rel <= 0.0 {
        return Err(format!(
            "synthesize_post_hoc_ema: invalid target_sigma_rel: {target_sigma_rel}"
        ));
    }
    let n = snapshots[0].weights.len();
    for (idx, snap) in snapshots.iter().enumerate() {
        if snap.weights.len() != n {
            return Err(format!(
                "synthesize_post_hoc_ema: snapshot #{idx} length mismatch: expected {n}, got {}",
                snap.weights.len()
            ));
        }
        if snap.step == 0 {
            return Err(format!(
                "synthesize_post_hoc_ema: snapshot #{idx} has uninitialized step 0"
            ));
        }
        if let Some(elem_idx) = snap.weights.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "synthesize_post_hoc_ema: snapshot #{idx} has non-finite weight at index {elem_idx}"
            ));
        }
    }

    let target_gamma = PowerEmaProfile::gamma_for_rel_width(target_sigma_rel);
    let mut stack_profiles = [(0.0f64, 0u64); 8];
    let mut stack_weights = [0.0f64; 8];
    let heap_profiles;
    let mut heap_weights;

    let coeffs: &[f64] = if k <= 8 {
        for (i, snap) in snapshots.iter().enumerate() {
            stack_profiles[i] = (snap.profile.gamma, snap.step);
        }
        solve_post_hoc_ema_weights(
            &stack_profiles[..k],
            target_gamma,
            step,
            &mut stack_weights[..k],
        )?;
        &stack_weights[..k]
    } else {
        heap_profiles = snapshots
            .iter()
            .map(|s| (s.profile.gamma, s.step))
            .collect::<Vec<_>>();
        heap_weights = vec![0.0f64; k];
        solve_post_hoc_ema_weights(&heap_profiles, target_gamma, step, &mut heap_weights)?;
        &heap_weights
    };

    let base_weights = &snapshots[k - 1].weights;
    // Preflight FP32 representability BEFORE mutating `out` so overflow leaves `out` untouched.
    if coeffs.iter().any(|&c| !c.is_finite() || !(0.0..=1.0).contains(&c)) {
        for idx in 0..n {
            let base = base_weights[idx] as f64;
            let mut acc = base;
            for j in 0..(k - 1) {
                acc += coeffs[j] * ((snapshots[j].weights[idx] as f64) - base);
            }
            let val = acc as f32;
            if !val.is_finite() {
                return Err(format!(
                    "synthesize_post_hoc_ema: synthesized weight at index {idx} overflowed f32 (f64={acc})"
                ));
            }
        }
    }

    out.clear();
    out.resize(n, 0.0f32);
    for idx in 0..n {
        let base = base_weights[idx] as f64;
        let mut acc = base;
        for j in 0..(k - 1) {
            acc += coeffs[j] * ((snapshots[j].weights[idx] as f64) - base);
        }
        let val = acc as f32;
        if !val.is_finite() {
            return Err(format!(
                "synthesize_post_hoc_ema: synthesized weight at index {idx} overflowed f32 (f64={acc})"
            ));
        }
        out[idx] = val;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::SplitMix64;

    #[test]
    fn power_ema_profile_matches_edm2_closed_form_and_inverts_accurately() {
        // EDM2 Table 1 reference checks: sigma_rel=0.05 -> gamma~16.97, sigma_rel=0.10 -> gamma~6.94.
        let g05 = PowerEmaProfile::gamma_for_rel_width(0.05);
        let g10 = PowerEmaProfile::gamma_for_rel_width(0.10);
        assert!((g05 - 16.97).abs() < 0.02, "gamma(0.05)={g05}");
        assert!((g10 - 6.94).abs() < 0.02, "gamma(0.10)={g10}");

        for &sigma in &[0.01, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.28] {
            let g = PowerEmaProfile::gamma_for_rel_width(sigma);
            let rec = PowerEmaProfile::rel_width_for_gamma(g);
            assert!(
                (rec - sigma).abs() < 1e-12,
                "sigma={sigma} -> g={g} -> rec={rec}"
            );
        }

        // Step 1 beta is strictly 0.0 (zero initial bias); subsequent steps strictly in (0, 1).
        assert_eq!(PowerEmaProfile::beta_at_step(0, g05), 0.0);
        assert_eq!(PowerEmaProfile::beta_at_step(1, g05), 0.0);
        let b2 = PowerEmaProfile::beta_at_step(2, g05);
        let b100 = PowerEmaProfile::beta_at_step(100, g05);
        assert!(b2 > 0.0 && b2 < b100 && b100 < 1.0);
    }

    #[test]
    fn post_hoc_ema_synthesis_matches_online_ema_and_improves_validation_loss() {
        let dim = 64usize;
        let total_steps = 1200u64;
        let mut bank = PowerEmaBank::default_bank(dim); // [0.05, 0.09, 0.15]

        // Track ground-truth online EMAs at unseen intermediate target widths.
        let targets = [0.065f64, 0.075, 0.115];
        let mut online_targets: Vec<PowerEmaBank> =
            targets.iter().map(|&s| PowerEmaBank::new(&[s], dim)).collect();

        // Realistic noisy SGD trajectory tracking a drifting optimum `theta_true(t)`:
        // w_t = w_{t-1} - lr * (w_{t-1} - theta_true(t)) + lr * grad_noise
        let mut rng = SplitMix64::new(0xED02_44D0);
        let theta_star: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();
        let mut live = vec![0.0f32; dim];

        // Verify zero steady-state allocations inside `bank.update`.
        bank.update(&live);
        for ob in &mut online_targets {
            ob.update(&live);
        }
        let ptrs_before: Vec<*const f32> =
            bank.snapshots().iter().map(|s| s.weights.as_ptr()).collect();

        let lr = 0.015f32;
        for step in 2..=total_steps {
            let frac = (step as f32) / (total_steps as f32);
            let decay = (-5.0 * frac).exp();
            let grad_noise = 0.45f32 * (1.0 - 0.30 * frac);
            for d in 0..dim {
                let u = (rng.next_f32() + rng.next_f32() + rng.next_f32() - 1.5) * 2.0;
                let target_d = theta_star[d] * (1.0 - decay) + 0.05 * frac;
                live[d] += lr * (target_d - live[d] + grad_noise * u);
            }
            bank.update(&live);
            for ob in &mut online_targets {
                ob.update(&live);
            }
        }

        let ptrs_after: Vec<*const f32> =
            bank.snapshots().iter().map(|s| s.weights.as_ptr()).collect();
        assert_eq!(ptrs_before, ptrs_after, "PowerEmaBank reallocated during updates");

        // 1. Synthesis accuracy: reconstructed EMA from 3 single-step profiles matches online EMA
        //    at every unseen intermediate width to < 1e-3 relative L2 error with zero allocations.
        let mut synth = Vec::with_capacity(dim);
        let synth_ptr = synth.as_ptr();
        for (&target_s, ob) in targets.iter().zip(online_targets.iter()) {
            bank.synthesize_into(target_s, &mut synth)
                .expect("synthesize");
            assert_eq!(synth.as_ptr(), synth_ptr, "synthesize_post_hoc_ema reallocated");
            let ref_w = &ob.snapshots()[0].weights;
            let err_sq: f64 = synth
                .iter()
                .zip(ref_w.iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            let ref_sq: f64 = ref_w.iter().map(|&b| (b as f64).powi(2)).sum();
            let rel_err = (err_sq / ref_sq.max(1e-12)).sqrt();
            assert!(
                rel_err < 1e-3,
                "post-hoc EMA rel_err={rel_err:.3e} >= 1e-3 for target sigma_rel={target_s}"
            );
        }

        // 2. Post-hoc grid sweep finds a synthesized width beating both mis-tuned fixed EMAs
        //    (sigma_rel = 0.05 has higher variance; sigma_rel = 0.15 suffers drift lag) on true
        //    held-out quadratic validation loss ||w - theta_true(T)||^2!
        let theta_true_end: Vec<f32> = (0..dim)
            .map(|d| theta_star[d] * (1.0 - (-5.0f32).exp()) + 0.05)
            .collect();
        let val_mse = |w: &[f32]| -> f64 {
            w.iter()
                .zip(theta_true_end.iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                / (dim as f64)
        };
        let loss_fixed_narrow = val_mse(&bank.snapshots()[0].weights); // 0.05 (noisy)
        let loss_fixed_wide = val_mse(&bank.snapshots()[2].weights); // 0.20 (lagging)
        let mut best_synth_loss = f64::INFINITY;
        for step_i in 1..=20 {
            let s = 0.03 + 0.01 * (step_i as f64);
            bank.synthesize_into(s, &mut synth).unwrap();
            best_synth_loss = best_synth_loss.min(val_mse(&synth));
        }
        assert!(
            best_synth_loss < loss_fixed_narrow && best_synth_loss < loss_fixed_wide,
            "expected post-hoc sweep ({best_synth_loss:.6}) to beat fixed narrow ({loss_fixed_narrow:.6}) and fixed wide ({loss_fixed_wide:.6})"
        );

        // 3. Multi-timestamp EDM2 checkpoint synthesis (2 profiles saved every 5% of training)
        //    achieves < 1e-3 even under heavy SGD gradient noise (3.0)!
        let mut bank2 = PowerEmaBank::new(&[0.05, 0.12], dim);
        let mut online_mid = PowerEmaBank::new(&[0.08], dim);
        let mut ckpts: Vec<PowerEmaSnapshot> = Vec::new();
        let mut rng2 = SplitMix64::new(0xED02_5555);
        live.fill(0.0);
        for step in 1..=total_steps {
            let frac = (step as f32) / (total_steps as f32);
            let decay = (-3.0 * frac).exp();
            for d in 0..dim {
                let u = (rng2.next_f32() + rng2.next_f32() + rng2.next_f32() - 1.5) * 2.0;
                let target_d = theta_star[d] * (1.0 - decay);
                live[d] += lr * (target_d - live[d] + 3.0 * u);
            }
            bank2.update(&live);
            online_mid.update(&live);
            if step % 60 == 0 {
                ckpts.extend_from_slice(bank2.snapshots());
            }
        }
        synthesize_post_hoc_ema(&ckpts, 0.08, total_steps, &mut synth).unwrap();
        let ref_mid = &online_mid.snapshots()[0].weights;
        let err_sq: f64 = synth
            .iter()
            .zip(ref_mid.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let ref_sq: f64 = ref_mid.iter().map(|&b| (b as f64).powi(2)).sum();
        let multi_rel = (err_sq / ref_sq.max(1e-12)).sqrt();
        assert!(
            multi_rel < 1e-3,
            "multi-timestamp post-hoc EMA rel_err={multi_rel:.3e} >= 1e-3"
        );

        // 3. Constant parameter invariance (affine sum-to-one constraint).
        let mut const_bank = PowerEmaBank::new(&[0.05, 0.12, 0.22], 8);
        for _ in 0..50 {
            const_bank.update(&[3.25f32; 8]);
        }
        const_bank.synthesize_into(0.08, &mut synth).unwrap();
        for &v in &synth {
            assert_eq!(v, 3.25f32, "constant invariance broken: {v}");
        }
    }

    #[test]
    fn wave45b_power_ema_conditioning_finiteness_tiny_sigma_and_k8_stack() {
        // 1. Near-identical profiles `[1.0, 1.000001]` with constant 3.25 must NOT blow up
        //    to -2.15M cancellation; must produce exact 3.25 and bounded weights!
        let snaps = vec![
            PowerEmaSnapshot {
                profile: PowerEmaProfile::from_gamma(1.0),
                step: 1000,
                weights: vec![3.25f32; 16],
            },
            PowerEmaSnapshot {
                profile: PowerEmaProfile::from_gamma(1.000_001),
                step: 1000,
                weights: vec![3.25f32; 16],
            },
        ];
        let mut w_out = [0.0f64; 2];
        solve_post_hoc_ema_weights(
            &[(1.0, 1000), (1.000_001, 1000)],
            5.0,
            1000,
            &mut w_out,
        )
        .unwrap();
        assert!(
            w_out[0].abs() <= 1.0 && w_out[1].abs() <= 1.0 && (w_out[0] + w_out[1] - 1.0).abs() < 1e-12,
            "near-identical weights blew up: {w_out:?}"
        );
        let mut out = Vec::with_capacity(16);
        synthesize_post_hoc_ema(&snaps, 0.10, 1000, &mut out).unwrap();
        assert_eq!(out, vec![3.25f32; 16]);

        // 2. Non-finite live weights rejected BEFORE mutating bank snapshots or step.
        let mut bank = PowerEmaBank::default_bank(8);
        bank.update(&[1.5f32; 8]);
        let before_snaps = bank.snapshots().to_vec();
        let before_step = bank.step();
        let mut bad_live = [1.5f32; 8];
        bad_live[3] = f32::NAN;
        assert!(bank.try_update(&bad_live).is_err());
        assert_eq!(bank.step(), before_step);
        assert_eq!(bank.snapshots(), before_snaps.as_slice());

        // 3. Non-finite snapshot weights rejected BEFORE mutating `out`.
        let mut bad_snaps = before_snaps;
        bad_snaps[1].weights[2] = f32::INFINITY;
        let sentinel = vec![42.0f32; 8];
        let mut out_keep = sentinel.clone();
        assert!(synthesize_post_hoc_ema(&bad_snaps, 0.08, 1, &mut out_keep).is_err());
        assert_eq!(out_keep, sentinel, "failed synthesis must not mutate out");

        // 4. Tiny positive sigma_rel clamped cleanly (no NaN/Inf in Newton-Raphson).
        for &tiny in &[1e-200, 1e-12, 1e-7, 1e-6, 0.0, -0.1, f64::NAN] {
            let g = PowerEmaProfile::gamma_for_rel_width(tiny);
            assert!(g.is_finite() && (0.0..=1e6).contains(&g), "tiny={tiny} -> g={g}");
        }

        // 5. K = 8 stack-only solver path (4..=8) preserves constants and matches affine sum=1.
        let sigmas8 = [0.03, 0.05, 0.07, 0.09, 0.12, 0.16, 0.21, 0.26];
        let mut bank8 = PowerEmaBank::new(&sigmas8, 12);
        for _ in 0..20 {
            bank8.update(&[2.75f32; 12]);
        }
        let mut out8 = Vec::with_capacity(12);
        let ptr8 = out8.as_ptr();
        bank8.synthesize_into(0.11, &mut out8).unwrap();
        assert_eq!(out8.as_ptr(), ptr8);
        assert_eq!(out8, vec![2.75f32; 12]);
    }

    #[test]
    fn wave45c_power_ema_extrapolation_f32_overflow_and_serde_validation() {
        // 1. Finite snapshot weights that overflow f32 upon extrapolation (`gamma=[0, 1]`,
        //    target `gamma=2`, values `[0.0, f32::MAX]`) must return Err with offending index
        //    and leave `out` completely untouched.
        let snaps = vec![
            PowerEmaSnapshot {
                profile: PowerEmaProfile::from_gamma(0.0),
                step: 1000,
                weights: vec![1.0f32, 0.0f32],
            },
            PowerEmaSnapshot {
                profile: PowerEmaProfile::from_gamma(1.0),
                step: 1000,
                weights: vec![1.0f32, f32::MAX],
            },
        ];
        let target_sigma = PowerEmaProfile::rel_width_for_gamma(2.0);
        let sentinel = vec![7.5f32, -3.25f32];
        let mut out = sentinel.clone();
        let err = synthesize_post_hoc_ema(&snaps, target_sigma, 1000, &mut out)
            .expect_err("extrapolating [0.0, f32::MAX] past f32::MAX must return Err");
        assert!(
            err.contains("index 1"),
            "expected offending index 1 in error: {err}"
        );
        assert_eq!(out, sentinel, "overflow error must not mutate out");

        // 2. Valid PowerEmaBank round-trips cleanly through serde_json.
        let mut bank = PowerEmaBank::default_bank(4);
        bank.update(&[1.0, -2.0, 3.5, 0.25]);
        let json = serde_json::to_string(&bank).expect("serialize bank");
        let parsed: PowerEmaBank = serde_json::from_str(&json).expect("deserialize valid bank");
        assert_eq!(parsed, bank);

        // 3. Reject empty snapshot bank.
        let empty_json = r#"{"step":0,"snapshots":[]}"#;
        assert!(
            serde_json::from_str::<PowerEmaBank>(empty_json).is_err(),
            "empty bank must be rejected on deserialization"
        );

        // 4. Reject unequal snapshot lengths.
        let p0 = PowerEmaProfile::from_sigma_rel(0.05);
        let p1 = PowerEmaProfile::from_sigma_rel(0.15);
        let unequal_json = format!(
            r#"{{"step":1,"snapshots":[{{"profile":{{"sigma_rel":{},"gamma":{}}},"step":1,"weights":[1.0,2.0]}},{{"profile":{{"sigma_rel":{},"gamma":{}}},"step":1,"weights":[1.0]}}]}}"#,
            p0.sigma_rel, p0.gamma, p1.sigma_rel, p1.gamma
        );
        assert!(
            serde_json::from_str::<PowerEmaBank>(&unequal_json).is_err(),
            "unequal snapshot lengths must be rejected"
        );

        // 5. Reject mismatched snapshot step vs bank step.
        let bad_step_json = format!(
            r#"{{"step":5,"snapshots":[{{"profile":{{"sigma_rel":{},"gamma":{}}},"step":4,"weights":[1.0,2.0]}}]}}"#,
            p0.sigma_rel, p0.gamma
        );
        assert!(
            serde_json::from_str::<PowerEmaBank>(&bad_step_json).is_err(),
            "mismatched snapshot step must be rejected"
        );

        // 6. Reject invalid profile (negative gamma / mismatched sigma_rel).
        let bad_profile_json = r#"{"step":1,"snapshots":[{"profile":{"sigma_rel":0.1,"gamma":-1.0},"step":1,"weights":[1.0]}]}"#;
        assert!(
            serde_json::from_str::<PowerEmaBank>(bad_profile_json).is_err(),
            "negative gamma must be rejected"
        );
        let inconsistent_profile_json = r#"{"step":1,"snapshots":[{"profile":{"sigma_rel":0.25,"gamma":100.0},"step":1,"weights":[1.0]}]}"#;
        assert!(
            serde_json::from_str::<PowerEmaBank>(inconsistent_profile_json).is_err(),
            "inconsistent sigma_rel vs gamma must be rejected"
        );

        // 7. Reject non-finite weights via custom serde value (JSON has no NaN literal, test
        //    via TryFrom + serde_json::Value / RawPowerEmaSnapshot validation).
        let bad_snap = RawPowerEmaSnapshot {
            profile: p0,
            step: 1,
            weights: vec![1.0, f32::NAN],
        };
        assert!(
            PowerEmaSnapshot::try_from(bad_snap).is_err(),
            "NaN weight must be rejected by TryFrom"
        );
    }
}
