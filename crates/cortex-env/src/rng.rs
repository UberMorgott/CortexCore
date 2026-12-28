//! Fast, zero-dependency deterministic PRNG (`SplitMix64`) with Gamma and Dirichlet sampling.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        Self::step_u64(&mut self.0)
    }

    /// Advances a raw SplitMix64 `u64` state in place (useful for `ChanceEnv::sample_outcome`).
    #[inline]
    pub fn step_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)` advancing a raw `u64` PRNG state in place.
    #[inline]
    pub fn step_f32(state: &mut u64) -> f32 {
        ((Self::step_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        Self::step_f32(&mut self.0)
    }

    /// Uniform `f64` strictly inside `(0.0, 1.0)`.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Uniform `usize` in `0..upper` (returns 0 if `upper == 0`).
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn next_std_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }

    /// Marsaglia & Tsang `Gamma(alpha, 1)` sampler supporting all `alpha > 0`.
    pub fn next_gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let g = self.next_gamma(alpha + 1.0);
            let u = self.next_f64_open01();
            return g * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_std_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_f64_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v3;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return d * v3;
            }
        }
    }

    /// Samples a `k`-dimensional symmetric `Dirichlet(alpha)` vector into `out` (reusing capacity).
    pub fn sample_dirichlet_into(&mut self, k: usize, alpha: f32, out: &mut Vec<f32>) {
        out.clear();
        if k == 0 {
            return;
        }
        let a = (alpha as f64).max(1e-3);
        out.reserve(k);
        let mut sum = 0.0f64;
        for _ in 0..k {
            let g = self.next_gamma(a);
            out.push(g as f32);
            sum += g;
        }
        if sum <= 0.0 {
            let inv = 1.0 / k as f32;
            out.fill(inv);
            return;
        }
        let inv = (1.0 / sum) as f32;
        for v in out.iter_mut() {
            *v *= inv;
        }
    }

    /// Samples a `k`-dimensional symmetric `Dirichlet(alpha)` vector summing to 1.0.
    pub fn sample_dirichlet(&mut self, k: usize, alpha: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(k);
        self.sample_dirichlet_into(k, alpha, &mut out);
        out
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn splitmix_is_deterministic_and_dirichlet_normalizes() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let d = a.sample_dirichlet(8, 0.3);
        assert_eq!(d.len(), 8);
        let sum: f32 = d.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "dirichlet sum = {sum}");
        assert!(d.iter().all(|&x| x >= 0.0 && x.is_finite()));
    }
}
