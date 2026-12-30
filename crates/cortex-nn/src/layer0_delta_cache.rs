//! NNUE-style zero-allocation exact Layer-0 entity + QKV delta cache.
//!
//! In game-tree / procedural-scene search (MCTS / Beam / AST), parent->child transitions
//! mutate only 1-2 out of `N = 16..64` entities while keeping the goal/FiLM vector unchanged.
//! Caching Layer-0 `enc_w(e_i)` (`H0[i]`), Layer-0 `qkv_w(norm1(±FiLM)(H0[i]))` (`QKV0[i]`),
//! and the goal FiLM vector keyed by `(model_gen, goal_hash, n_entities, entity_sigs[i])` lets
//! incremental evaluation recompute `enc_w`, Layer-0 `norm1(±FiLM)`, and Layer-0 `qkv_w`
//! ONLY on dirty entity rows while running Layer-0 attention and Layers `1..L-1` identically.

use crate::v4_config::V4Config;

/// Telemetry counters for [`Layer0DeltaCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Layer0DeltaCacheStats {
    /// Number of incremental hits that reused cached Layer-0 `H0`, `QKV0`, and FiLM rows.
    pub hits: u64,
    /// Number of full Layer-0 recomputes (cold start, key/size mismatch, or all entities dirty).
    pub full_recomputes: u64,
    /// Cumulative number of entity rows evaluated across all incremental and full calls.
    pub entities_total: u64,
    /// Cumulative number of entity rows reused without recomputing `enc_w`/`norm1`/`qkv_w`.
    pub entities_reused: u64,
}

/// Zero-allocation NNUE-style Layer-0 entity + QKV delta cache for [`crate::CpuV4Net`],
/// [`crate::CpuV4VnniNet`], and [`crate::CpuV4W4Net`].
///
/// `Sig` is a lightweight caller-defined per-entity signature (`Copy + Eq`) that changes
/// whenever any feature of entity slot `i` changes. Models key this cache by their monotonic
/// generation counter, so weight refreshes, clones, tier changes, and same-address replacements
/// invalidate automatically; [`Self::invalidate`] remains available for explicit resets.
#[derive(Debug, Clone)]
pub struct Layer0DeltaCache<Sig: Copy + Eq> {
    pub(crate) valid: bool,
    pub(crate) model_gen: usize,
    pub(crate) goal_hash: u64,
    pub(crate) n_entities: usize,
    pub(crate) d_model: usize,
    pub(crate) entity_dim: usize,
    pub(crate) film_dim: usize,
    pub(crate) sigs: Vec<Sig>,
    /// Cached post-`enc_w` Layer-0 entity embeddings `[max_e * d_model]`.
    pub(crate) h0_enc: Vec<f32>,
    /// Cached post-Layer-0 `qkv_w(norm1(±FiLM)(H0))` projections `[max_e * 3 * d_model]`.
    pub(crate) qkv0: Vec<f32>,
    /// Cached Goal-FiLM modulation vector `[film_dim]` for `goal_hash`.
    pub(crate) film: Vec<f32>,
    /// Indices of entities whose signatures changed since the last cached evaluation.
    pub(crate) dirty_idx: Vec<usize>,
    /// Contiguous gather scratch for dirty entity feature rows `[max_e * entity_dim]`.
    pub(crate) dirty_ent: Vec<f32>,
    /// Contiguous scratch for dirty `enc_w` outputs `[max_e * d_model]`.
    pub(crate) dirty_h0: Vec<f32>,
    /// Contiguous scratch for dirty Layer-0 `qkv_w` outputs `[max_e * 3 * d_model]`.
    pub(crate) dirty_qkv0: Vec<f32>,
    pub(crate) stats: Layer0DeltaCacheStats,
}

impl<Sig: Copy + Eq> Layer0DeltaCache<Sig> {
    /// Pre-allocates all Layer-0 delta cache and dirty-row scratch buffers for `(cfg, max_entities)`
    /// so steady-state incremental evaluations with `n_entities <= max_entities` perform **0 heap allocs**.
    pub fn new(cfg: &V4Config, max_entities: usize) -> Self {
        let max_e = max_entities.max(1);
        let d = cfg.d_model;
        let ed = cfg.entity_dim;
        let film_dim = if cfg.goal_dim > 0 {
            cfg.film_out_dim()
        } else {
            0
        };
        Self {
            valid: false,
            model_gen: 0,
            goal_hash: 0,
            n_entities: 0,
            d_model: d,
            entity_dim: ed,
            film_dim,
            sigs: Vec::with_capacity(max_e),
            h0_enc: vec![0.0; max_e * d],
            qkv0: vec![0.0; max_e * 3 * d],
            film: vec![0.0; film_dim],
            dirty_idx: Vec::with_capacity(max_e),
            dirty_ent: vec![0.0; max_e * ed],
            dirty_h0: vec![0.0; max_e * d],
            dirty_qkv0: vec![0.0; max_e * 3 * d],
            stats: Layer0DeltaCacheStats::default(),
        }
    }

    /// Invalidates cached Layer-0 state while preserving allocated capacities and telemetry stats.
    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.n_entities = 0;
        self.sigs.clear();
        self.dirty_idx.clear();
    }

    /// Returns cumulative hit / full-recompute / entity reuse counters.
    #[inline]
    pub fn stats(&self) -> Layer0DeltaCacheStats {
        self.stats
    }

    /// Resets telemetry counters while keeping the cached Layer-0 state warm.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = Layer0DeltaCacheStats::default();
    }

    /// Indices of dirty entity rows populated by the most recent incremental hit.
    #[inline]
    pub fn dirty_indices(&self) -> &[usize] {
        &self.dirty_idx
    }

    /// Prepares dirty entity row indices for `(model_gen, goal_hash, n, entity_sigs)`.
    ///
    /// Returns `true` on an incremental cache hit with `dirty_indices()` populated
    /// (`dirty_idx.len() < n`, possibly empty if 0 entities changed). Returns `false` on
    /// cold start, `model_gen`/`goal_hash`/`n_entities` mismatch, or when `dirty_idx.len() >= n`
    /// (signaling the caller to run a full Layer-0 recompute into `film`, `h0_enc`, and `qkv0`).
    pub fn prepare_dirty_rows(
        &mut self,
        model_gen: usize,
        goal_hash: u64,
        n: usize,
        entity_sigs: &[Sig],
    ) -> bool {
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(
            entity_sigs.len(),
            n,
            "Layer0DeltaCache: entity_sigs len {} != n_entities {}",
            entity_sigs.len(),
            n
        );
        self.ensure_capacity(n);

        let can_reuse = self.valid
            && self.model_gen == model_gen
            && self.goal_hash == goal_hash
            && self.n_entities == n
            && self.sigs.len() == n;

        if can_reuse {
            self.dirty_idx.clear();
            let cached = &self.sigs[..n];
            let cur = &entity_sigs[..n];
            for (i, (&old_sig, &new_sig)) in cached.iter().zip(cur.iter()).enumerate() {
                if old_sig != new_sig {
                    self.dirty_idx.push(i);
                }
            }
            let dirty = self.dirty_idx.len();
            if dirty < n {
                let sigs_mut = &mut self.sigs[..n];
                for &row in &self.dirty_idx {
                    sigs_mut[row] = cur[row];
                }
                self.stats.hits += 1;
                self.stats.entities_total += n as u64;
                self.stats.entities_reused += (n - dirty) as u64;
                return true;
            }
        }

        self.sigs.clear();
        self.sigs.extend_from_slice(entity_sigs);
        self.dirty_idx.clear();
        self.model_gen = model_gen;
        self.goal_hash = goal_hash;
        self.n_entities = n;
        self.valid = true;
        self.stats.full_recomputes += 1;
        self.stats.entities_total += n as u64;
        false
    }

    #[inline]
    pub(crate) fn ensure_capacity(&mut self, n: usize) {
        let d = self.d_model;
        let ed = self.entity_dim;
        if self.h0_enc.len() >= n * d
            && self.qkv0.len() >= n * 3 * d
            && self.dirty_ent.len() >= n * ed
            && self.dirty_h0.len() >= n * d
            && self.dirty_qkv0.len() >= n * 3 * d
            && self.sigs.capacity() >= n
            && self.dirty_idx.capacity() >= n
        {
            return;
        }
        self.grow_capacity(n);
    }

    #[cold]
    #[inline(never)]
    fn grow_capacity(&mut self, n: usize) {
        let d = self.d_model;
        let ed = self.entity_dim;
        if self.h0_enc.len() < n * d {
            self.h0_enc.resize(n * d, 0.0);
        }
        if self.qkv0.len() < n * 3 * d {
            self.qkv0.resize(n * 3 * d, 0.0);
        }
        if self.dirty_ent.len() < n * ed {
            self.dirty_ent.resize(n * ed, 0.0);
        }
        if self.dirty_h0.len() < n * d {
            self.dirty_h0.resize(n * d, 0.0);
        }
        if self.dirty_qkv0.len() < n * 3 * d {
            self.dirty_qkv0.resize(n * 3 * d, 0.0);
        }
        if self.sigs.capacity() < n {
            self.sigs.reserve(n - self.sigs.len());
        }
        if self.dirty_idx.capacity() < n {
            self.dirty_idx.reserve(n - self.dirty_idx.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer0_delta_cache_prepare_dirty_rows_transitions() {
        let cfg = V4Config::student_96x2();
        let mut cache: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, 4);
        let mut sigs = vec![10u64, 20, 30, 40];

        // 1. Cold start -> full recompute
        assert!(!cache.prepare_dirty_rows(1, 100, 4, &sigs));
        assert!(cache.dirty_indices().is_empty());
        assert_eq!(
            cache.stats(),
            Layer0DeltaCacheStats {
                hits: 0,
                full_recomputes: 1,
                entities_total: 4,
                entities_reused: 0,
            }
        );

        // 2. 0 dirty -> hit, all 4 reused
        assert!(cache.prepare_dirty_rows(1, 100, 4, &sigs));
        assert!(cache.dirty_indices().is_empty());
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().entities_reused, 4);

        // 3. 1 dirty -> hit, 3 reused
        sigs[2] = 31;
        assert!(cache.prepare_dirty_rows(1, 100, 4, &sigs));
        assert_eq!(cache.dirty_indices(), &[2]);
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().entities_reused, 7);

        // 4. 2 dirty -> hit, 2 reused
        sigs[0] = 11;
        sigs[3] = 41;
        assert!(cache.prepare_dirty_rows(1, 100, 4, &sigs));
        assert_eq!(cache.dirty_indices(), &[0, 3]);
        assert_eq!(cache.stats().hits, 3);
        assert_eq!(cache.stats().entities_reused, 9);

        // 5. All 4 dirty -> full recompute fallback
        for s in &mut sigs {
            *s += 1000;
        }
        assert!(!cache.prepare_dirty_rows(1, 100, 4, &sigs));
        assert_eq!(cache.stats().full_recomputes, 2);

        // 6. Goal hash change -> full recompute
        assert!(!cache.prepare_dirty_rows(1, 200, 4, &sigs));
        assert_eq!(cache.stats().full_recomputes, 3);

        // 7. net_ptr change -> full recompute
        assert!(!cache.prepare_dirty_rows(2, 200, 4, &sigs));
        assert_eq!(cache.stats().full_recomputes, 4);

        // 8. n_entities change (and grow beyond max_entities=4) -> full recompute
        let sigs6 = vec![1u64, 2, 3, 4, 5, 6];
        assert!(!cache.prepare_dirty_rows(2, 200, 6, &sigs6));
        assert_eq!(cache.stats().full_recomputes, 5);
        assert!(cache.prepare_dirty_rows(2, 200, 6, &sigs6));
        assert_eq!(cache.stats().hits, 4);

        // 9. invalidate preserves stats, forces next full recompute; reset_stats zeroes counters
        cache.invalidate();
        assert!(!cache.prepare_dirty_rows(2, 200, 6, &sigs6));
        assert_eq!(cache.stats().full_recomputes, 6);
        cache.reset_stats();
        assert_eq!(cache.stats(), Layer0DeltaCacheStats::default());
        assert!(cache.prepare_dirty_rows(2, 200, 6, &sigs6));
        assert_eq!(cache.stats().hits, 1);
    }
}
