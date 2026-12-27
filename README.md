# CortexCore

Reusable, zero-bloat **Rust + CUDA + AVX-512** AlphaZero / Expert Iteration RL core extracted from battle-tested Phoenix Point tactical AI training (`cortex-rs`). Domain logic is decoupled behind four lean traits so any discrete, tactical, or stochastic environment plugs directly into SIMD inference, deterministic beam search, and overlapped CPU↔GPU training.

## Workspace Crates

| Crate | Purpose |
|---|---|
| `cortex-env` | Domain-agnostic traits (`Env`, `ChanceEnv`, `FeatureEncoder<E>`, `Evaluator<E>`, `HeuristicEvaluator<E>`), `FeatureSchema` with FNV-1a `schema_hash`, zero-alloc `EvalScore`, and deterministic `SplitMix64` PRNG (Gamma + Dirichlet). |
| `cortex-nn` | Configurable `ModelConfig` (zero hardcoded domain dims), versioned `.cbin` binary checkpoints with `schema_hash` verification, zero-dep SIMD `CpuNet` (Zen-5 `AVX-512F+FMA` / `AVX2+FMA` / scalar fallback), and feature-gated Burn 0.21 GPU/CPU trainer (`EntitySetSoftMoE`, `GpuEma`, factored `forward_prior`, HL-Gauss + `L_rank` losses). |
| `cortex-search` | Deterministic `BeamSearch` with KataGo Playout Cap Randomization (`step_with_playout_cap`), Dirichlet root noise, safety slots, per-actor diversity quotas, Depth-0 sibling extraction, `CpuNetEvaluator` (TLS trunk cache), and residual `HybridEvaluator`. |
| `cortex-train` | Overlapped Rayon CPU self-play + async trainer pipeline (`run_overlapped_iteration`), stratified `ReplayRing` (catastrophe priority + >=50% prior guarantee + fixed shape bucketing), `SiblingPairReplay`, ReST outcome filtering, backward `TD(λ)`, clamped `DynamicTaskWeights`, `ChampionGate`, `LoadBalancer`, JSONL `TelemetryWriter`, and `bench_cpu_net`. |

## Quickstart

```powershell
# Run full workspace unit tests (zero-dep fast CPU path, 0 warnings)
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace

# Run with Burn CPU backend tests (verifies Burn <-> CpuNet bit-parity + GpuEma + L_rank autograd)
cargo test -p cortex-nn --features burn-ndarray

# Verify GPU backend compilation (WGPU or CUDA 13.4)
cargo check -p cortex-nn --features gpu-wgpu
cargo check -p cortex-nn --features gpu-cuda

# Run end-to-end Grid Duel example with native AVX-512/AVX2 SIMD
$env:RUSTFLAGS = "-C target-cpu=native"
cargo run --release --example grid_duel
```

## Plugging In a New Domain

Implement 3 traits in your domain crate (`your-env`):

1. **`Env` (and optionally `ChanceEnv`)**:
   - **Tactical combat (e.g., Phoenix Point / XCOM)**: deterministic `legal_actions()` + `apply()`, `is_safety_action()` for heals/evac/cover, `action_group_key()` for per-soldier diversity, `outcome_bucket()` per mission type.
   - **Stochastic crafting (e.g., PoE 2 item crafting)**: implement `ChanceEnv::chance_outcomes(&action)` returning weighted `(next_item_state, prob)` branches for orb rolls (Regal, Exalt, Chaos, Omen, Vaal) and `terminal_metrics()` mapping expected profit / brick risk into `[-1, 1]`.
   - **Trading / scheduling**: encode portfolio/orderbook or job/machine slots as entity tokens, discrete allocations as actions, and regime/budget targets as the `Goal` vector.
2. **`FeatureEncoder<E>`**:
   - Define `FeatureSchema::new("my_domain_v1", entity_dim, action_dim, goal_dim)` so `.cbin` checkpoints reject schema drift at load time.
   - Place a **`GlobalSummary` token at entity index `0`** so Cross-Attention queries and Soft-MoE residuals always observe macro state deltas (prevents value-head collapse on variable-size entity sets).
   - Use fixed-scale normalization (e.g. fixed tile denominator `/32.0`) rather than per-map `max(W, H)` so features remain scale-invariant across map sizes.
3. **`Evaluator<E>` (optional heuristic bootstrap)**:
   - Wrap your heuristic with `HybridEvaluator::new(heuristic, CpuNetEvaluator::new(net, encoder, scale), nn_val_weight)` to deploy 100% neural action priors (`NN_pri`) with a tunable residual neural value weight (`0.0 -> 1.0`).

## Engineering Ledger

See [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) for every measured speedup (`44.3×` throughput, Zen-5 AVX-512 `CpuNet`, KataGo Playout Cap, Burn CUDA `B=512`) and RL convergence lesson distilled from production training runs.
