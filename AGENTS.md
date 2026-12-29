# CortexCore Engineering & Performance Rules (`AGENTS.md`)

`E:\DEV\CortexCore` is the single source of truth for the neural-search & training core consumed via direct Cargo `path` links by downstream projects (`E:\DEV\PhoenixPoint\AI\cortex-rs`, `E:\DEV\poe`).

## 1. Always-Ready `main`, Worktrees, GitHub Push & Consumer Sync
- **Never leave `E:\DEV\CortexCore` `main` dirty or broken**: develop and benchmark every optimization wave in an isolated temporary worktree under `D:\TMP\temp\wt\cortex-<wave>` so downstream consumers always compile and run against a green `main`.
- **Verify -> Merge -> Push -> Clean up**:
  1. Prove speedup via release benchmarks (`RUSTFLAGS="-C target-cpu=native"` for CPU; synced `B::sync` before/after + grad consumption for GPU). No gain = revert.
  2. Pass all gates (`RUSTFLAGS="-D warnings" cargo test --workspace --all-targets`, `burn-ndarray` on `cortex-nn`/`cortex-train`, `gpu-cuda` when touching GPU code, `v4_zero_alloc`/`search_zero_alloc`/`replay_zero_alloc`, bit-exact VNNI parity).
  3. Commit/merge into `main`, **push immediately to GitHub (`git push origin main`)**, remove the temp worktree + merged branch.
  4. Transparent speedups propagate automatically via `path` deps; whenever a wave adds a new fast API or changes features/deps, notify or update downstream sessions (`PhoenixPoint` `t2x`, `poe` `t4d` via `hc send`).

## 2. Aegis Semantic Engine (Mandatory)
- **Use Aegis MCP tools** (`aegis_query` for definitions/callers/overview/search, `aegis_verify` for fast verification on default-feature paths, `aegis_change` for transactional edits) in `E:\DEV\CortexCore`.
- Workspace is enabled and trusted (`aegis workspace enable` + `aegis trust approve`). Do **not** run `aegis update` (shared `D:\DEV\Aegis\prod` binary).
- Today: scope `aegis_verify` with `paths` on default-feature code (feature-gated `burn_model.rs`/`v4_burn.rs` trigger fail-closed `evidence_debt` until DOGFOOD #299 adds feature matrices; verify Burn files via `cargo test --features burn-ndarray` / `gpu-cuda`).
- **Report every Aegis defect immediately**: any missed symbol, wrong result, crash, slowness, or UX bug -> report exact query + expected vs actual to the live Aegis session (`t4f` via `hc send t4f`), or open an issue on GitHub if `t4f` is unavailable.

## 3. Rust Performance Patterns & Anti-Patterns (Mandatory)
Canonical references on disk:
- `E:\DEV\IssueWatcher\LanguagePRO\rust.md` & `E:\DEV\IssueWatcher\LanguagePRO\rust.rules.toml`
- `D:\DEV\Aegis\docs\dev\rust-perf.md` (verified on `rustc 1.101.0`, reviewed by Codex Astra)

Mandatory rules for all hot paths in `cortex-env`, `cortex-nn`, `cortex-search`, `cortex-train`:
1. **Measure -> Read ASM -> Change -> Measure**: inspect hot loops with `cargo rustc --release -p <crate> --lib -- --emit=asm` (temp `#[inline(never)]`, remove afterwards). Revert any change without measured gain. Flag any std API newer than Rust `1.98`.
2. **Zero-alloc hot paths (`R-A01..A07`, `R-A14`)**: pre-allocate with `with_capacity`, reuse scratch via `.clear()`/`clone_from`, avoid borrow-checker `.clone()`, intermediate `.collect()`, `reserve_exact` in loops, and `remove(0)`/`remove(i)` in loops. Verify `allocs == 0 && bytes == 0` in `--release` with counting `#[global_allocator]` + `black_box`.
3. **Data layout & cache (`R-L01..L07`, `R-A08..A12`)**: keep `#[repr(Rust)]` default; split hot lookup keys from cold buffers (AoS -> SoA); `const { assert!(size_of::<T>() <= ...) }` on hot arena slots; always `#[derive(Clone, Copy)]` together; pad contended cross-thread atomics (`#[repr(align(64))]`); use flat `Vec`/linear scan/bitmask or fast non-crypto hashers for tiny internal keys (keep `SipHash` for untrusted input); prefer `Box<[T]>`/`Arc<[T]>` for immutable owned buffers.
4. **Bounds, division & branches (`R-C01..C05`, `R-C11`)**: eliminate bounds checks safely via slice iterators, upfront `&s[..n]`, release `assert!`, `as_chunks::<N>()`, or `array_windows`; ban runtime integer `/` and `%` in hot loops (use constant divisors, `& (cap - 1)` for power-of-2, branchless/cmov wrap, unsigned `>>`); outline cold grow/error paths with `#[cold] #[inline(never)]` or `core::hint::cold_path()`; use `core::hint::select_unpredictable` only on proven unpredictable branches; use `select_nth_unstable_by` for top-k.
5. **Stable SIMD (`R-C08..C10`)**: detect & dispatch `#[target_feature]` **once per batch/layer**, never per element or per row; always keep an exact scalar fallback; mark same-feature inner leaf helpers `#[inline(always)]` + `#[target_feature]` (rustc 1.101) so LLVM never outlines them across ZMM/YMM boundaries; never use `f32::algebraic_*` in bit-deterministic kernels.
6. **I/O, formatting & concurrency (`R-I01..I05`, `R-T02..T08`)**: no `format!` in hot loops (`write!`/`writeln!` into reused `String`, `core::fmt::NumBuffer` for ints); hoist `String` + `read_line` over `BufRead::lines()`; explicit `BufWriter::flush()?`; keep `Mutex` scopes minimal (no hot global mutex on shared channel sends); prefer `Relaxed`/`Acquire`-`Release` over cargo-cult `SeqCst`; `rayon` only for outer batches.
7. **Dependencies & build safety (`R-B01..B05`)**: never depend on the `burn` umbrella crate (use direct `burn-core`/`burn-nn`/`burn-autodiff` + optional `burn-{ndarray,cuda,wgpu}` so `burn-candle`/`burn-tch`/`burn-dataset`/`rusqlite` stay out of `Cargo.lock`); keep `[workspace.lints.clippy]` perf lints enabled; **never** set `panic = "abort"` (breaks `ffi.rs` `catch_unwind` and worker `JoinHandle::join()`).
