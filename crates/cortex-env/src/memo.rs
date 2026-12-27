//! Lock-free lazy 2-bit atomic memoization table (`AtomicBitMemo`) and bounded shared FIFO cache
//! (`BoundedMemoCache`) for expensive static pairwise/indexed boolean queries (e.g. LoS/LoF,
//! static reachability, compatibility matrices) across arbitrary map/problem sizes.
//!
//! Each entry uses 2 bits inside `Box<[AtomicU64]>` (`32` entries per `AtomicU64`):
//! - bit 1 (`0b10`): `known`
//! - bit 0 (`0b01`): `value`
//!
//! All loads and stores use `Ordering::Relaxed` with monotonic `fetch_or` updates: once an entry
//! transitions from unknown (`0b00`) to known (`0b10` or `0b11`), its bits never revert, so racing
//! threads computing the same deterministic pure predicate converge to the exact same bit pattern
//! with zero locks and zero steady-state allocations.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Default bounded cache capacity for shared `BoundedMemoCache` instances.
pub const DEFAULT_MAX_MEMO_ENTRIES: usize = 32;

/// Lock-free 2-bit-per-entry (`bit1 = known, bit0 = value`) memo table backed by `Box<[AtomicU64]>`.
#[derive(Debug)]
pub struct AtomicBitMemo {
    len: usize,
    words: Box<[AtomicU64]>,
}

impl AtomicBitMemo {
    /// Allocates a zero-initialized memo table holding `len` boolean entries (`ceil(len / 32) * 8` bytes).
    pub fn new(len: usize) -> Self {
        let num_words = len.div_ceil(32);
        let words = (0..num_words)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { len, words }
    }

    /// Allocates a square `n x n` pairwise memo table.
    pub fn new_square(n: usize) -> Self {
        Self::new(n.saturating_mul(n))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.words.len() * core::mem::size_of::<AtomicU64>()
    }

    /// Reads the cached value for `idx`, or `None` if not yet computed.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<bool> {
        debug_assert!(idx < self.len);
        let word = self.words[idx >> 5].load(Ordering::Relaxed);
        let shift = (idx & 31) << 1;
        let bits = (word >> shift) & 0b11;
        if (bits & 0b10) != 0 {
            Some((bits & 0b01) != 0)
        } else {
            None
        }
    }

    /// Monotonically records `val` for `idx`. Caller must ensure deterministic values per `idx`.
    #[inline]
    pub fn set(&self, idx: usize, val: bool) {
        debug_assert!(idx < self.len);
        let shift = (idx & 31) << 1;
        let bits: u64 = 0b10 | u64::from(val);
        self.words[idx >> 5].fetch_or(bits << shift, Ordering::Relaxed);
    }

    /// Returns the cached boolean for `idx`, or evaluates `compute()`, caches it atomically, and returns it.
    #[inline]
    pub fn get_or_compute(&self, idx: usize, compute: impl FnOnce() -> bool) -> bool {
        if let Some(v) = self.get(idx) {
            return v;
        }
        let v = compute();
        self.set(idx, v);
        v
    }

    /// Convenience helper for `stride`-wide 2D pairwise queries `(a, b)` -> `a * stride + b`.
    #[inline]
    pub fn get_or_compute_pair(
        &self,
        a: usize,
        b: usize,
        stride: usize,
        compute: impl FnOnce() -> bool,
    ) -> bool {
        self.get_or_compute(a * stride + b, compute)
    }
}

/// Thread-safe bounded FIFO cache mapping static problem/map keys `K` to shared `Arc<AtomicBitMemo>`.
///
/// Prevents unbounded RAM growth during multi-map training while letting cloned states and Rayon
/// workers share the exact same populated memo table via `Arc::clone`.
#[derive(Debug)]
pub struct BoundedMemoCache<K> {
    max_entries: usize,
    entries: Mutex<VecDeque<(K, Arc<AtomicBitMemo>)>>,
}

impl<K: Eq> BoundedMemoCache<K> {
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            entries: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    /// Returns the existing `Arc<AtomicBitMemo>` for `key`, or allocates and caches a new one
    /// with `memo_len` entries (evicting the oldest entry if at capacity).
    pub fn get_or_insert(&self, key: K, memo_len: usize) -> Arc<AtomicBitMemo> {
        {
            let cache = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, memo)) = cache.iter().find(|(k, _)| *k == key) {
                return Arc::clone(memo);
            }
        }
        let fresh = Arc::new(AtomicBitMemo::new(memo_len));
        let mut cache = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, memo)) = cache.iter().find(|(k, _)| *k == key) {
            return Arc::clone(memo);
        }
        if cache.len() >= self.max_entries {
            cache.pop_front();
        }
        cache.push_back((key, Arc::clone(&fresh)));
        fresh
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_bit_memo_concurrent_consistency_and_bounded_eviction() {
        let memo = Arc::new(AtomicBitMemo::new_square(64));
        assert_eq!(memo.len(), 4096);
        assert_eq!(memo.byte_size(), 1024);

        let predicate = |a: usize, b: usize| ((a.wrapping_mul(31) ^ b.wrapping_mul(17)) & 3) == 0;

        std::thread::scope(|s| {
            for tid in 0..4usize {
                let m = Arc::clone(&memo);
                s.spawn(move || {
                    for a in 0..64 {
                        for b in 0..64 {
                            let idx = (a + tid) % 64;
                            let got = m.get_or_compute_pair(idx, b, 64, || predicate(idx, b));
                            assert_eq!(got, predicate(idx, b));
                        }
                    }
                });
            }
        });

        for a in 0..64 {
            for b in 0..64 {
                assert_eq!(memo.get(a * 64 + b), Some(predicate(a, b)));
            }
        }

        let cache = BoundedMemoCache::new(2);
        let m1 = cache.get_or_insert(1u64, 64);
        let m1_again = cache.get_or_insert(1u64, 64);
        assert!(Arc::ptr_eq(&m1, &m1_again));
        let _m2 = cache.get_or_insert(2u64, 64);
        let _m3 = cache.get_or_insert(3u64, 64);
        assert_eq!(cache.len(), 2);
        let m1_evicted = cache.get_or_insert(1u64, 64);
        assert!(!Arc::ptr_eq(&m1, &m1_evicted));
    }
}
