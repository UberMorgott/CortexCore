# CortexCore

Reusable, zero-Python **Rust + Burn 0.21 + Portable SIMD + Multi-Vendor GPU** compact neural-model, search, and compression core (`v0.2.0`, Waves 1–47). Domain simulators, grammars, and rewards stay in consuming projects behind zero-allocation traits; default CPU inference builds with **zero Burn/CUDA/wgpu/rayon dependencies** (`default = []`: only `cortex-env` + `serde`).

## Workspace Crates

| Crate | Purpose |
|---|---|
| **`cortex-env`** | Static-dispatch zero-alloc traits: `Env` (`legal_actions_into`), streamed `ChanceEnv` (`Exact \| Sampled`), `ReversibleEnv` (`apply_undo` / `undo`), `BatchTerminalScorer`, `FeatureEncoder<E>`, `Evaluator<E>`, `HeuristicEvaluator<E>`, lock-free `AtomicBitMemo` / `BoundedMemoCache`, `FeatureSchema` (FNV-1a `schema_hash`), `EvalScore`, and deterministic `SplitMix64` PRNG. |
| **`cortex-nn`** | **V4 & DeepSeek-V3 Sparse MoE Transformers** (`CpuV4Net` / `CpuV4VnniNet` / `CpuV4W4Net`, `CpuV4MoeNet` / `CpuV4VnniMoeNet` / `CpuV4W4MoeNet`, `V4Model<B>` / `V4MoeModel<B>`, `.cbin` v5/v6): packed FP32 (`gemm_packed64_add`), 0-ULP bit-exact `W8/u7` & native `W4Group32` across `Scalar == AVX2 == AVX-VNNI == AVX-512 VNNI` (incl. AVX2/AVX-VNNI `n=1` `1×64` GEMV), `Layer0DeltaCache`, `DirtyPairCache<Sig>`, and C-ABI (`ffi.rs`). **Non-Transformer Families**: `DenseFactory` (`SimBaFilm` / `SimBaV2` + F16C/W8/W4 `NNZ` sparse microkernels), `Spatial2d` (`ConservativeFlux` / `DirectResidual` fused 4-row DW3×3 + FiLM strip streaming with 0-ULP AVX-512/AVX2 dispatch), and multiresolution `HashGrid` + tiny MLP. **GPU (`gpu-cuda`, `gpu-wgpu`, `burn-ndarray`)**: Blackwell `sm_120a` FP8/MXFP8 `V4Fp8PreparedInfer`, `AMP-BF16` / pure `Cuda<bf16>` CubeCL kernels (Flash-PairBias, SwiGLU, RMSNorm+FiLM, Sparse MoE), and portable WGPU/Vulkan kernels guarded by `WgpuKernelCaps`. |
| **`cortex-search`** | Zero-alloc `GumbelSearch` (Sequential Halving + Completed-Q + `search_chance`), flat-arena `StochasticMcts` (`MctsArena` + aggregate tail bucket), `BeamSearch`, `CascadeEvaluator` (draft→teacher cascade), `ReanalyseCollector`, `SliceFailureTracker`, and `HybridEvaluator`. |
| **`cortex-train`** | `C-AdamW` / `CWD` (`V4FusedAdamW`), `DAPO` (checked + zero-sync `dapo_clipped_surrogate_loss_burn_unchecked`), `WsdLrSchedule`, `PowerEmaBank`, overlapped CPU↔GPU pipeline, lock-free `BatchedInferServer`, zero-alloc `ReplayRing`, `SiblingPairReplay`, `DistillConfig` / `ParetoFrontier` CI gates, Taylor FFN pruning, `ChampionGate`, and JSONL `ExperimentLedger`. |

## Verified Hardware Highlights (Waves 1–47)

| Workload / Feature | Hardware & Backend | Measured Result |
|---|---|---|
| **V4 `192×3` (`1.57M` params, `N=16 / 64`)** | AMD Ryzen 7 9800X3D (`AVX-512 VNNI` W8) | **`66.2 µs`** (`29.0×` vs Stock Burn) / **`291.6 µs`** (`14.6×`); 16T **`190k s/s`**; `1.66 MB` disk (W4: `945 KB`) |
| **V4 Sparse MoE (`2.68M` params)** | Zen-5 16T VNNI / RTX 5070 Ti CUDA | **`194–202k s/s`** CPU (`1.51 MiB` W4 disk); `-51.6%` GPU VRAM (`2.63 GiB` @ `B=512 N=64`) |
| **`DenseFactory` (`SimBaFilm` / `SimBaV2`, `B=1`)** | Zen-5 (`AVX-512` W8/W4/NNZ) / Core i5-12600K (`AVX2`) | Up to **`223.0×`** (`0.47–0.71 µs`, Zen-5) and **`38.7–67.8×`** (i5-12600K) vs Stock Burn |
| **`Spatial2d` (`256×256×16` 4-row streaming)** | Zen-5 (`AVX-512` / `AVX2` runtime dispatch) | **`-41.0%..-62.5%`** vs W46B Portable, **`-97.1%..-98.3%`** scratch RAM (`0.078 MiB` FP32 Direct, `0.672 MiB` Flux W8) |
| **AVX2 / AVX-VNNI `n=1` `1×64` W8 GEMV** | Zen-5 (`AVX-VNNI`/`AVX2`) / Xeon 4110 (`AVX2`) | **`-32.5%..-37.8%`** (AVX-VNNI), **`-16.3%..-31.2%`** (Zen-5 AVX2), **`-5.2%..-7.0%`** (Xeon AVX2), `0` YMM spills |
| **Blackwell `sm_120a` FP8 / MXFP8 V4 Infer** | NVIDIA RTX 5070 Ti (`V4Fp8PreparedInfer`) | **`1.251×`** `MxBlock32` / **`1.194×`** `Rowwise` E2E geomean (up to **`1.29×`** @ `N=64`, `+1.3 MB` VRAM, `0` losing cases) |

- **Zero-Alloc & Bit-Exact Gates**: `(0, 0)` steady-state heap allocations verified via counting `#[global_allocator]` across V4/MoE/Dense/Spatial2d/HashGrid inference, `StochasticMcts`/`GumbelSearch`, and `ReplayRing`; 0-ULP bit-exact integer parity across `Scalar == AVX2 == AVX-VNNI == AVX-512 VNNI`.

## Quickstart

```powershell
# 1. Full workspace CPU tests (zero-Burn default fast path, 0 warnings)
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace --all-targets

# 2. Burn CPU backend parity + QAT STE + optimizers + distillation tests
cargo test -p cortex-nn --features burn-ndarray
cargo test -p cortex-train --features burn-ndarray

# 3. Real GPU verification (CUDA or portable WGPU/Vulkan)
cargo test -p cortex-nn --features gpu-cuda
cargo test -p cortex-nn --features gpu-wgpu

# 4. Release competitive benchmark suite (Wave 46C)
$env:RUSTFLAGS = "-C target-cpu=native"
cargo run --release -p cortex-nn --features burn-ndarray --example wave46_compete -- --suite all
```

## Plugging In a New Domain

Implement 3 lean traits in your consumer crate (`your-env`):

1. **`Env` (plus `ChanceEnv` / `ReversibleEnv` / `BatchTerminalScorer` as needed)**:
   - Tactical / multi-agent games: deterministic `legal_actions_into()` + `apply()`, `DirtyPairCache<Sig>` for incremental `N×N` pair codes.
   - Stochastic combinatorial planning: `ChanceEnv::outcomes_into` (`Exact` or `Sampled`), `sample_outcome`, `apply_outcome`, and `action_cost`.
   - Procedural / AST synthesis or continuous fields: `V4Config::for_domain(...)`, `DenseFactory`, `Spatial2d`, or `HashGrid`.
2. **`FeatureEncoder<E>`**: bind `FeatureSchema::new("my_domain_v1", ...)` so `.cbin` checkpoints reject `schema_hash` mismatches; pin a `GlobalSummary` token at entity `0` for V4 heads.
3. **`Evaluator<E>`**: wrap heuristics with `HybridEvaluator::new(heuristic, neural, nn_val_weight)` to ramp `w: 0.0 -> 1.0` (`w == 0.0` skips neural leaf value eval).

## Using CortexCore from Another Repository

```toml
[dependencies]
cortex-env = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-nn = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-search = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
cortex-train = { git = "https://github.com/UberMorgott/CortexCore", branch = "main" }
```

Pin `rev = "<commit-sha>"` for reproducible builds and enable `burn-ndarray` / `gpu-cuda` / `gpu-wgpu` only in training or GPU binaries.

## Documentation

- Engineering log & wave-by-wave benchmarks: [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)
- Cross-generation CPU competitive benchmark report: [docs/COMPETITIVE_BENCHMARK_2026.md](docs/COMPETITIVE_BENCHMARK_2026.md)
- Architecture & staged roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)
- Append-only experiment ledger: [benchmarks/experiments.jsonl](benchmarks/experiments.jsonl)

Licensed under [MIT](LICENSE).
