# CortexCore

Reusable, zero-Python **Rust + Burn CUDA + Portable SIMD** AlphaZero / Expert Iteration neural-search and model-compression core. Domain simulators, grammars, and rewards stay in consuming projects behind lean zero-allocation traits so tactical games, stochastic combinatorial planning (e.g. crafting MDPs), and procedural AST synthesis plug directly into Transformer inference, compressed `.cbin` v5 deployment, Gumbel/MCTS search, and overlapped CPU↔GPU training.

## Workspace Crates (Waves 6–10)

| Crate | Purpose |
|---|---|
| **`cortex-env`** | Static-dispatch zero-alloc traits: `Env` (`legal_actions_into`), streamed `ChanceEnv` (`outcomes_into -> Exact \| Sampled`, `sample_outcome`, `apply_outcome`, `action_cost`), `ReversibleEnv` (`apply_undo` / `undo`), `BatchTerminalScorer` (`score_batch`), `FeatureEncoder<E>`, `Evaluator<E>`, `HeuristicEvaluator<E>`, shared lock-free `AtomicBitMemo` / `BoundedMemoCache`, `FeatureSchema` (FNV-1a `schema_hash`), `EvalScore`, and deterministic `SplitMix64` PRNG. |
| **`cortex-nn`** | **V4 Entity Transformer** (`V4Config::for_domain` + hardware-aligned student ladder `160×2 / 128×2 / 96×2`, 2D `PairBias`, Variable-`N` Dual-Basis `Smolgen`, Action-to-Entity Cross-Attention, Sibling Q-Head, training-only `survival_head` at `0 B / 0 ms` serving). **CPU SIMD**: packed FP32 `CpuV4Net` (`AVX-512` & `4×16` `AVX2+FMA`), zero-dup single-resident `CpuV4VnniNet` with universal bit-exact `W8/u7` `i32` accumulators across `Scalar == AVX2 == AVX-VNNI == AVX-512 VNNI`, native compressed `.cbin` v5 (`W8` & `W4Group32`, LUT baked at load), and Stockfish-style zero-alloc `DirtyPairCache<Sig>`. **Burn 0.21 trainer** (`burn-backend`): `V4Model<B>`, `W8/u7` QAT STE, on-device `V4GpuEma<B>`, `masked_t2_kl_loss`, plus legacy `EntitySetSoftMoE` / `CpuNet` / `.cbin` v2 / C-ABI. |
| **`cortex-search`** | `GumbelSearch` (Gumbel Sequential Halving + Mctx Completed-Q + stochastic `search_chance`), `StochasticMcts` (flat SoA `MctsArena` with `0` steady-state heap allocs + aggregate tail bucket for capped chance outcomes), zero-alloc `BeamSearch` (`BeamScratch`, Playout Cap Randomization, Depth-0 siblings), `ReanalyseCollector` + `SliceFailureTracker` (Wilson LCB regret mining + `SliceFailureEntry` snapshot/restore), `CpuNetEvaluator`, and `HybridEvaluator` (`w == 0.0` neural leaf skip). |
| **`cortex-train`** | Overlapped CPU↔GPU pipeline (`run_overlapped_iteration`, `BatchPrefetcher`, `can_overlap_next_iter` boundary drain, `deterministic_iter_seed`, `effective_lr_cosine_with_rewarm`), fixed-shape `BatchedInferServer`, `distill.rs` Pareto factory (`DistillConfig`, `DistillLadderSpec`, `CalibrationMetrics` + `compute_calibration_metrics`, CI-gated `ParetoFrontier`), stratified `ReplayRing` (monotonic shape bucketing), `SiblingPairReplay`, ReST filtering, backward `TD(λ)`, clamped `DynamicTaskWeights`, `ChampionGate`, EWMA `LoadBalancer`, JSONL `TelemetryWriter`, and `ExperimentLedger`. |

## Measured Zen-5 SIMD & `.cbin` v5 Benchmarks (Waves 6–10)

### V4 Transformer `192×3` (`1,572,287` params, `A=16`, AMD Zen-5 release)

| Entities `N` | Scalar (`µs`) | AVX2 `4×16` (`µs`, vs Scalar) | AVX-512 packed FP32 (`µs`, vs Scalar) | AVX-512 VNNI `W8/u7` (`µs`, vs Scalar / vs AVX-512 FP32) |
|---:|---:|---:|---:|---:|
| **`16`** | `2179.4` | `391.9` (`5.56×`) | `229.0` (`9.52×`) | **`108.1`** (`20.16×` / `2.12×`) |
| **`32`** | `3659.1` | `806.2` (`4.54×`) | `497.6` (`7.35×`) | **`275.3`** (`13.29×` / `1.81×`) |
| **`48`** | `5535.0` | `1286.4` (`4.30×`) | `891.3` (`6.21×`) | **`537.3`** (`10.30×` / `1.66×`) |
| **`64`** | `8107.4` | `2039.3` (`3.98×`) | `1309.7` (`6.19×`) | **`968.8`** (`8.37×` / `1.35×`) |

### Native Compressed `.cbin` v5 Artifacts & Student Ladder

| Model / Format | Disk Size (vs `192×3` FP32) | Resident RAM | Notes |
|---|---:|---:|---|
| **`192×3` FP32 (`.cbin` v4)** | `6,455,112 B` (`1.00×`) | `~6.5 MB` | Reference checkpoint |
| **`192×3` `W8/u7` (`.cbin` v5)** | **`1,661,004 B`** (`3.89×`) | `1,867,272 B` | Bit-exact `i32` accumulators across all ISAs; 256-state calibration `val_MAE=0.00933`, `pol_cos=0.997254`, `q_spearman=0.96775` |
| **`192×3` `W4Group32` (`.cbin` v5)** | **`944,844 B`** (`6.83×`) | `1,867,272 B` | `W4` on disk, unpacked to `W8/u7` panels at load (QAT STE recommended before shipping `W4`) |
| **`160×2` / `128×2` / `96×2` (`W4Group32`)** | **`457 KB` / `320 KB` / `194 KB`** | `~0.4–1.0 MB` | Hardware-aligned `head_dim=32` student presets; domain-agnostic `V4Config::for_domain` (e.g. crafting `291 KB`, AST `174 KB`) |

- **Zero-Alloc Search & Exact DP**: `StochasticMcts` (`MctsArena` + aggregate tail bucket) and `GumbelSearch::search_chance` match exact 4-stage crafting MDP DP within `< 1e-5` with **`0` steady-state heap allocations** across 50 searches (`search_zero_alloc.rs`).
- **Overlapped `grid_duel` Benchmark**: Zen-5 `AVX-512` `CpuNet` averages **11,541 ep/s** (**13,267 ep/s** peak); Burn 0.21 CUDA `B=2048` FP32 reaches **`51.8k–53.2k samples/s`**.

## Quickstart

```powershell
# 1. Full workspace CPU tests (zero-dep fast path, 0 warnings)
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace --all-targets

# 2. Burn CPU backend parity + V4GpuEma + QAT STE + distillation tests
cargo test -p cortex-nn --features burn-ndarray
cargo test -p cortex-train --features burn-ndarray

# 3. Release V4 SIMD & W8/u7 micro-benchmark
$env:RUSTFLAGS = "-C target-cpu=native"
cargo test --release -p cortex-nn v4_wave6_simd_bench -- --ignored --nocapture

# 4. Real CUDA verification (requires CUDA toolkit on PATH)
cargo test -p cortex-nn --features gpu-cuda

# 5. End-to-end Grid Duel self-play benchmark
cargo run --release --example grid_duel
```

## Plugging In a New Domain

Implement 3 lean traits in your consumer crate (`your-env`):

1. **`Env` (plus `ChanceEnv` / `ReversibleEnv` / `BatchTerminalScorer` as needed)**:
   - **Tactical / multi-agent games**: deterministic `legal_actions_into()` + `apply()`, `is_safety_action()`, `action_group_key()`, `DirtyPairCache<Sig>` for incremental `N×N` pair codes.
   - **Stochastic combinatorial planning**: implement `ChanceEnv::outcomes_into` (`Exact` probability-weighted backup or `Sampled` progressive widening), `sample_outcome`, `apply_outcome`, and `action_cost` with `StochasticMcts` / `GumbelSearch::search_chance`.
   - **Procedural AST synthesis**: typed-hole AST stack `Env` + `BatchTerminalScorer::score_batch` + `V4Config::for_domain(...)`.
2. **`FeatureEncoder<E>`**:
   - Bind `FeatureSchema::new("my_domain_v1", entity_dim, action_dim, goal_dim)` so `.cbin` checkpoints strictly reject `schema_hash` mismatches.
   - Pin a **`GlobalSummary` token at entity index `0`** so value/Smolgen heads observe macro state deltas.
3. **`Evaluator<E>` (optional heuristic bootstrap)**:
   - Combine a fast heuristic with `HybridEvaluator::new(heuristic, neural, nn_val_weight)` to deploy 100% neural priors (`w == 0.0` skips neural leaf value evaluation completely) and ramp `w: 0.0 -> 1.0`.

## Using CortexCore from Another Repository

```toml
[dependencies]
cortex-env = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-nn = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-search = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-train = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
```

Pin `rev = "<commit-sha>"` for reproducible builds and enable `burn-ndarray` / `gpu-cuda` only in training binaries. Keep domain simulators, datasets, and checkpoints in the consuming repo.

## Documentation

- Architecture & milestone roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)
- Performance benchmarks & RL lessons: [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)
- Append-only experiment ledger: [benchmarks/experiments.jsonl](benchmarks/experiments.jsonl)

Licensed under [MIT](LICENSE).
