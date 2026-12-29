//! Stockfish NNUE-style zero-allocation incremental `N×N` pair-code cache.
//!
//! Caches the previous state's `(context_hash, entity_sigs, pair_codes)` and, when the
//! global context hash and entity count `N` match and strictly fewer than half of the
//! entities changed (`2 * dirty < N`), recomputes **only** the dirty rows and columns
//! in both directions. Otherwise performs a clean full `N×N` recompute via the caller's
//! closure. Zero steady-state heap allocations after warmup.

/// Telemetry counters for [`DirtyPairCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirtyPairCacheStats {
    /// Number of incremental updates that reused clean pair cells.
    pub hits: u64,
    /// Number of full `N×N` recomputes (cold start, context/size change, or `2 * dirty >= N`).
    pub full: u64,
    /// Cumulative number of `(i, j)` pair cells skipped across incremental hits (`(N - dirty)^2`).
    pub cells_saved: u64,
}

/// Generic zero-alloc Stockfish-style incremental `N×N` pair-code cache.
///
/// `Sig` is a lightweight caller-defined per-entity signature (`Copy + PartialEq`) capturing
/// every entity property that can affect pair codes involving that entity. `context_hash`
/// captures global geometry/layout state (e.g. map breaches, cover epoch, graph topology);
/// any change to `context_hash` or `N` triggers a full recompute.
#[derive(Debug, Clone)]
pub struct DirtyPairCache<Sig: Copy + PartialEq> {
    valid: bool,
    context_hash: u64,
    sigs: Vec<Sig>,
    pair_codes: Vec<u32>,
    dirty_indices: Vec<usize>,
    is_dirty: Vec<bool>,
    stats: DirtyPairCacheStats,
}

impl<Sig: Copy + PartialEq> Default for DirtyPairCache<Sig> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Sig: Copy + PartialEq> DirtyPairCache<Sig> {
    /// Creates an empty cache with default initial capacity for 64 entities.
    pub fn new() -> Self {
        Self::with_capacity(64)
    }

    /// Creates an empty cache pre-allocated for up to `max_n` entities (`max_n * max_n` cells).
    pub fn with_capacity(max_n: usize) -> Self {
        Self {
            valid: false,
            context_hash: 0,
            sigs: Vec::with_capacity(max_n),
            pair_codes: Vec::with_capacity(max_n.saturating_mul(max_n)),
            dirty_indices: Vec::with_capacity(max_n.min(32)),
            is_dirty: Vec::with_capacity(max_n),
            stats: DirtyPairCacheStats::default(),
        }
    }

    /// Returns cumulative hit / full-recompute / saved-cell counters.
    #[inline]
    pub fn stats(&self) -> DirtyPairCacheStats {
        self.stats
    }

    /// Resets telemetry counters while keeping the cached pair matrix warm.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = DirtyPairCacheStats::default();
    }

    /// Invalidates the cached pair matrix and resets telemetry counters (retains Vec capacity).
    #[inline]
    pub fn clear(&mut self) {
        self.valid = false;
        self.sigs.clear();
        self.pair_codes.clear();
        self.stats = DirtyPairCacheStats::default();
    }

    /// Returns the most recently computed flat `N×N` pair codes (empty if invalidated/empty).
    #[inline]
    pub fn pair_codes(&self) -> &[u32] {
        &self.pair_codes
    }

    /// Updates and returns the bit-exact flat `N×N` pair-code matrix (`row * N + col`).
    ///
    /// - If `context_hash` or `N` changed, or `2 * dirty >= N`, performs a full `N×N`
    ///   recompute via `compute_pair(i, j)`.
    /// - Otherwise updates **only** dirty rows `i` (`0..N`) and dirty columns `j` (for all
    ///   non-dirty rows `i`), preserving bit-exact asymmetric `(i, j)` and `(j, i)` values.
    pub fn update<F>(&mut self, context_hash: u64, cur_sigs: &[Sig], mut compute_pair: F) -> &[u32]
    where
        F: FnMut(usize, usize) -> u32,
    {
        let n = cur_sigs.len();
        if n == 0 {
            self.valid = false;
            self.sigs.clear();
            self.pair_codes.clear();
            return &self.pair_codes;
        }

        let can_diff = self.valid
            && self.context_hash == context_hash
            && self.sigs.len() == n
            && self.pair_codes.len() == n * n;

        if can_diff {
            self.dirty_indices.clear();
            self.is_dirty.clear();
            self.is_dirty.resize(n, false);
            for i in 0..n {
                if self.sigs[i] != cur_sigs[i] {
                    self.dirty_indices.push(i);
                    self.is_dirty[i] = true;
                }
            }

            let dirty = self.dirty_indices.len();
            if 2 * dirty < n {
                let codes = &mut self.pair_codes[..n * n];
                let is_dirty = &self.is_dirty[..n];
                // Recompute dirty rows `i in dirty_indices` across all columns `j in 0..n`.
                for &i in &self.dirty_indices {
                    let row = &mut codes[i * n..(i + 1) * n];
                    for (j, cell) in row.iter_mut().enumerate() {
                        *cell = compute_pair(i, j);
                    }
                }
                // Recompute dirty columns `j in dirty_indices` for all non-dirty rows `i`.
                for &j in &self.dirty_indices {
                    assert!(j < n);
                    for (i, (&dirty_row, row)) in
                        is_dirty.iter().zip(codes.chunks_exact_mut(n)).enumerate()
                    {
                        if !dirty_row {
                            row[j] = compute_pair(i, j);
                        }
                    }
                }
                let sigs = &mut self.sigs[..n];
                for &d in &self.dirty_indices {
                    sigs[d] = cur_sigs[d];
                }
                let clean = n - dirty;
                self.stats.hits += 1;
                self.stats.cells_saved += (clean * clean) as u64;
                return &self.pair_codes;
            }
        }

        // Full recompute fallback.
        self.pair_codes.resize(n * n, 0);
        for (i, row) in self.pair_codes[..n * n].chunks_exact_mut(n).enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = compute_pair(i, j);
            }
        }
        self.sigs.clear();
        self.sigs.extend_from_slice(cur_sigs);
        self.context_hash = context_hash;
        self.valid = true;
        self.stats.full += 1;
        &self.pair_codes
    }

    /// Convenience wrapper that writes the updated `N×N` pair codes into `out_codes`
    /// without allocating when `out_codes.capacity() >= N * N`.
    pub fn update_into<F>(
        &mut self,
        context_hash: u64,
        cur_sigs: &[Sig],
        out_codes: &mut Vec<u32>,
        compute_pair: F,
    ) where
        F: FnMut(usize, usize) -> u32,
    {
        let codes = self.update(context_hash, cur_sigs, compute_pair);
        out_codes.clear();
        out_codes.extend_from_slice(codes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct DummyEntity {
        x: i16,
        y: i16,
        elev: i8,
        team: u8,
    }

    /// Asymmetric pair code function: (i, j) != (j, i) so both row and col updates are verified.
    fn asym_pair_code(ctx: u64, a: DummyEntity, b: DummyEntity) -> u32 {
        let dx = (a.x - b.x).wrapping_mul(31) as i32;
        let dy = (a.y - b.y).wrapping_mul(17) as i32;
        let de = (a.elev as i32 - b.elev as i32) * 131;
        let tm = ((a.team as u32) << 2) | (b.team as u32);
        ((ctx as u32) ^ (dx as u32).wrapping_add(dy as u32) ^ (de as u32).wrapping_add(tm)) % 2304
    }

    fn full_reference(ctx: u64, entities: &[DummyEntity]) -> Vec<u32> {
        let n = entities.len();
        let mut out = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                out.push(asym_pair_code(ctx, entities[i], entities[j]));
            }
        }
        out
    }

    #[test]
    fn dirty_pair_cache_is_bit_exact_and_tracks_stats() {
        let mut entities: Vec<DummyEntity> = (0..8)
            .map(|i| DummyEntity {
                x: i * 3,
                y: i * 2 + 1,
                elev: (i % 3) as i8,
                team: (i % 2) as u8,
            })
            .collect();
        let ctx1 = 0xAA11_BB22u64;
        let mut cache = DirtyPairCache::with_capacity(16);

        // 1. Cold start -> full recompute (8*8 = 64 calls).
        let mut calls = 0usize;
        let got = cache
            .update(ctx1, &entities, |i, j| {
                calls += 1;
                asym_pair_code(ctx1, entities[i], entities[j])
            })
            .to_vec();
        assert_eq!(got, full_reference(ctx1, &entities));
        assert_eq!(calls, 64);
        assert_eq!(
            cache.stats(),
            DirtyPairCacheStats {
                hits: 0,
                full: 1,
                cells_saved: 0,
            }
        );

        // 2. Zero dirty entities -> 0 calls, 64 cells saved.
        calls = 0;
        let mut out = Vec::with_capacity(64);
        cache.update_into(ctx1, &entities, &mut out, |i, j| {
            calls += 1;
            asym_pair_code(ctx1, entities[i], entities[j])
        });
        assert_eq!(out, full_reference(ctx1, &entities));
        assert_eq!(calls, 0);
        assert_eq!(
            cache.stats(),
            DirtyPairCacheStats {
                hits: 1,
                full: 1,
                cells_saved: 64,
            }
        );

        // 3. Single entity mutated (dirty=1, 2*1 < 8) -> 15 cells recomputed, 49 saved, bit-exact.
        entities[3].x += 5;
        entities[3].elev = 4;
        calls = 0;
        let got = cache
            .update(ctx1, &entities, |i, j| {
                calls += 1;
                asym_pair_code(ctx1, entities[i], entities[j])
            })
            .to_vec();
        assert_eq!(got, full_reference(ctx1, &entities));
        assert_eq!(calls, 2 * 8 - 1);
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().cells_saved, 64 + 49);

        // 4. Three entities mutated (dirty=3, 2*3 = 6 < 8) -> 39 cells recomputed, 25 saved, bit-exact.
        entities[0].y -= 2;
        entities[5].team ^= 1;
        entities[7].x += 1;
        calls = 0;
        let got = cache
            .update(ctx1, &entities, |i, j| {
                calls += 1;
                asym_pair_code(ctx1, entities[i], entities[j])
            })
            .to_vec();
        assert_eq!(got, full_reference(ctx1, &entities));
        assert_eq!(calls, 2 * 3 * 8 - 9);
        assert_eq!(cache.stats().hits, 3);
        assert_eq!(cache.stats().cells_saved, 64 + 49 + 25);

        // 5. Half entities mutated (dirty=4, 2*4 >= 8) -> full recompute fallback.
        for e in &mut entities[0..4] {
            e.x += 10;
        }
        calls = 0;
        let got = cache
            .update(ctx1, &entities, |i, j| {
                calls += 1;
                asym_pair_code(ctx1, entities[i], entities[j])
            })
            .to_vec();
        assert_eq!(got, full_reference(ctx1, &entities));
        assert_eq!(calls, 64);
        assert_eq!(cache.stats().full, 2);

        // 6. Context hash change -> full recompute fallback even if signatures unchanged.
        let ctx2 = ctx1 ^ 1;
        calls = 0;
        let got = cache
            .update(ctx2, &entities, |i, j| {
                calls += 1;
                asym_pair_code(ctx2, entities[i], entities[j])
            })
            .to_vec();
        assert_eq!(got, full_reference(ctx2, &entities));
        assert_eq!(calls, 64);
        assert_eq!(cache.stats().full, 3);

        // 7. Entity count N change -> full recompute fallback.
        entities.pop();
        calls = 0;
        let got = cache
            .update(ctx2, &entities, |i, j| {
                calls += 1;
                asym_pair_code(ctx2, entities[i], entities[j])
            })
            .to_vec();
        assert_eq!(got, full_reference(ctx2, &entities));
        assert_eq!(calls, 49);
        assert_eq!(cache.stats().full, 4);

        // 8. Empty input invalidates cleanly.
        assert!(cache.update(ctx2, &[], |_, _| unreachable!()).is_empty());
        assert!(cache.pair_codes().is_empty());
    }
}
