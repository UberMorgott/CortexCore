# CortexCore

Reusable, zero-bloat **Rust + CUDA + AVX-512** AlphaZero / Expert Iteration RL core extracted from battle-tested Phoenix Point tactical AI training (`cortex-rs`). Domain logic is decoupled behind lean traits so tactical, discrete, and stochastic crafting/planning environments plug directly into SIMD inference, deterministic beam search, stochastic PUCT/MCTS, and overlapped CPU↔GPU training.

## Workspace Crates (`v0.2.0`)

| Crate | Purpose |
|---|---|
| `cortex-env` | Domain-agnostic traits (`Env`, `ChanceEnv` with `enumerate_outcomes` / `sample_outcome` / `action_cost`, `FeatureEncoder<E>`, `Evaluator<E>`, `HeuristicEvaluator<E>`), `FeatureSchema` with FNV-1a `schema_hash`, zero-alloc `EvalScore`, and deterministic `SplitMix64` PRNG (Gamma + Dirichlet). |
| `cortex-nn` | Configurable `ModelConfig`, versioned `.cbin` v2 checkpoints (`dtype` `f32`/`bf16`, `output_schema`, `payload_len`, strict `feature_schema_hash` verification), legacy Phoenix Point `PPNN v3` (`1,790,996 B`, `447,746` params) importer (`import_legacy_ppnn_v3`), thin domain-agnostic C-ABI (`cortex_nn_init`, `cortex_nn_eval_tensors`, `cortex_nn_free`), zero-dep Zen-5 `AVX-512F+FMA` / `AVX2+FMA` / scalar `CpuNet`, and optional Burn 0.21 GPU/CPU trainer (`EntitySetSoftMoE`, `GpuEma`, factored `forward_prior`, HL-Gauss + `L_rank`). |
| `cortex-search` | Deterministic `BeamSearch` (KataGo Playout Cap Randomization, Dirichlet root noise, safety slots, per-actor diversity, Depth-0 sibling extraction), **Stochastic PUCT/MCTS** (`StochasticMcts`: alternating `decision -> chance -> decision` nodes, exact probability-weighted Bellman backup vs sampled progressive widening, explicit action cost/budget tracking, cycle detection), `CpuNetEvaluator` (TLS trunk cache), and residual `HybridEvaluator`. |
| `cortex-train` | Overlapped Rayon CPU self-play + async trainer pipeline (`run_overlapped_iteration`), stratified `ReplayRing` (catastrophe priority + >=50% prior guarantee + fixed shape bucketing), `SiblingPairReplay`, ReST filtering, backward `TD(λ)`, clamped `DynamicTaskWeights`, `ChampionGate`, **EWMA Dynamic CPU↔GPU `LoadBalancer`** (bucketed `(op_kind, batch, entities, actions)`, hysteresis, bounded wait, GPU training capacity reservation, CPU fallback), JSONL `TelemetryWriter`, append-only `ExperimentLedger` (`benchmarks/experiments.jsonl`), and `bench_cpu_net`. |

## Quickstart

```powershell
# 1. Full workspace CPU tests (zero-dep fast path, 0 warnings)
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace

# 2. Burn CPU backend parity + GpuEma + L_rank autograd tests
cargo test -p cortex-nn --features burn-ndarray

# 3. Real CUDA 13.4 RTX verification (forward/backward + CpuNet parity + GpuEma + B=512 check)
$env:CUDA_PATH = "<your CUDA toolkit directory>"
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
cargo test -p cortex-nn --features gpu-cuda

# 4. End-to-end Grid Duel benchmark with native AVX-512/AVX2 SIMD
$env:RUSTFLAGS = "-C target-cpu=native"
cargo run --release --example grid_duel
```

## Measured Baselines (`v0.2.0`)

- **Zen-5 `AVX-512F+FMA` `CpuNet` (`426,698` params, `N=16, A=16`)**: `23.90 µs` `eval_state`, `0.50 µs` factored 16-action `prior_batch`; `grid_duel` overlapped Rayon self-play averages **7,855 ep/s** (`8,578 ep/s` peak).
- **Stochastic PUCT/MCTS (`StochasticMcts`)**: matches exact Value Iteration SSP expected-cost DP oracle (`< 0.05` error across `-14.0`, `-18.0`, `-20.0` PoE crafting regimes with direct self-loops, multi-step Scour/Annul cycles, zero-cost loop penalties, and finite budget caps).
- **Burn 0.21 CUDA 13.4 (RTX 5070 Ti)**: passes forward/backward, `CpuNet` parity (`< 1e-3`), and `GpuEma` on real RTX 5070 Ti (`24.12 ms/step`, `21,227 samples/s` idle baseline at `B=512`; `595 ms/step` under 100% concurrent game GPU contention).
- **Legacy `PPNN v3` Import**: verified bit-exact synthetic roundtrip (`1,790,996 B`, `447,746` params) plus direct smoke import of production `ppnn-v3-final.bin`.

## Plugging In a New Domain

Implement 3 traits in your domain crate (`your-env`):

1. **`Env` (and `ChanceEnv` for stochastic domains)**:
   - **Tactical combat (Phoenix Point / XCOM)**: deterministic `legal_actions()` + `apply()`, `is_safety_action()`, `action_group_key()`, `outcome_bucket()`.
   - **Stochastic crafting (PoE 2 item crafting)**: implement `ChanceEnv::enumerate_outcomes(&action)` (`Some` for exact probability-weighted backup, `None` + `sample_outcome` for progressive widening) and `action_cost(&action)` for explicit currency cost/budget tracking with `StochasticMcts`.
   - **Trading / scheduling**: encode portfolio/orderbook or job/machine slots as entity tokens, discrete allocations as actions, and regime/budget targets as `Goal`.
2. **`FeatureEncoder<E>`**:
   - Bind `FeatureSchema::new("my_domain_v1", entity_dim, action_dim, goal_dim)` so `.cbin` v2 checkpoints strictly reject `feature_schema_hash` mismatches.
   - Pin a **`GlobalSummary` token at entity index `0`** so Cross-Attention queries and Soft-MoE residuals observe macro state deltas.
3. **`Evaluator<E>` (optional heuristic bootstrap)**:
   - Wrap a fast heuristic with `HybridEvaluator::new(heuristic, CpuNetEvaluator::new(net, encoder, scale), nn_val_weight)` to deploy 100% neural action priors (`NN_pri`) with tunable residual `NN_val`.

## Engineering & Benchmark Ledger

- Performance & RL lessons: [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)
- Append-only experiment ledger: [benchmarks/experiments.jsonl](benchmarks/experiments.jsonl)

## Using CortexCore from another repository

Use the required workspace crates as Cargo git dependencies. For example:

```toml
[dependencies]
cortex-env = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-nn = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
```

For reproducible builds, replace `branch` with `rev` set to a reviewed commit SHA. Enable optional GPU features only in training binaries. Keep domain-specific
simulators, recipe grammars, geometry/renderers, datasets, and model weights
in the consuming project. See [the roadmap](docs/ROADMAP.md) for current
architecture, and [optimization notes](docs/OPTIMIZATIONS.md) for measured
results and pending benchmarks. To additionally smoke-test a local legacy
Phoenix Point checkpoint, set CORTEX_LEGACY_PPNN_V3 to its file path before
running tests; no private models are required for the default test suite.

Licensed under [MIT](LICENSE).
