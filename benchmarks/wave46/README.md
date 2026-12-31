# Wave 46C — Clean-Room Competitive Benchmark Harness

Reproducible, zero-external-dependency benchmark and parity suite comparing **CortexCore** CPU inference runtimes against **independent Stock Burn 0.21 (`burn-ndarray`)** FP32 baselines from the exact same deterministic `SplitMix64` canonical weights, plus optional raw fixture export for external out-of-process runners.

## Clean-Room & Provenance Policy

- **Pinned baseline commit & versions** (see [`refs.json`](./refs.json)):
  - CortexCore: `7b2f81d9f51b27e560257ac6f1a5c3f9ff0b9961` (`0.2.0`)
  - Burn: `0.21.0` (`burn-ndarray`, optional feature)
  - CubeCL: `0.10.0` / `cubek`: `0.2.0`
  - External reference tags: `ncnn 20261020`, `ExecuTorch v1.7.0`, `tiny-cuda-nn v2.0`, `Burn v0.21.0`
- **Zero fabricated competitive numbers & zero third-party linkage**:
  - External frameworks (`ncnn`, `ExecuTorch`, `tiny-cuda-nn`) are **never linked** into CortexCore and are reported strictly as `external_unavailable` unless explicitly measured out-of-process against exported canonical fixtures (`--export-fixtures <dir>`).
- **Independent Stock Burn Dense Baseline**:
  - Because `cortex_nn::dense_burn` routes through `v4_burn::linear_forward_2d`, `wave46_compete` builds an independent Stock Burn reference using raw `burn_nn::Linear::forward`, `burn_nn::LayerNorm::forward`, and stock Burn activations (`gelu`, `relu(x)^2`, `sigmoid`) loaded from the **exact same canonical FP32 flat weights**.
  - `Spatial2d` compares against `Spatial2dBurn<NdArray<f32>>`; `V4` compares against `V4Model<NdArray<f32>>`.

## Measurement Protocol

1. **Cold vs. Warmed Separation**:
   - `cold_init_pack_ns`: time to construct/pack weights and allocate scratch from canonical flat FP32 weights.
   - `cold_first_eval_ns`: first cold evaluation latency prior to warmup.
2. **Parity Gate Before Timing**:
   - Every candidate is executed on held-out canonical inputs before any timing is accepted.
   - All outputs must be strictly finite; FP32 variants must satisfy `max_abs_diff <= 1e-4` against the FP32 golden reference; quantized variants report exact `max_abs_err`, `mae`, and `cosine_sim`.
3. **Zero-Alloc & Memory Verification**:
   - Steady-state allocations (`steady_allocs`, `steady_alloc_bytes`) are measured via a dedicated thread-local counting `#[global_allocator]` pass after warmup (strictly `(0, 0)` asserted for CortexCore CPU runtimes; actual allocation count reported for Stock Burn `NdArray`).
   - Resident model bytes (`ram_bytes()` / `resident_bytes()`) and scratch capacity (`ram_bytes()`) are reported per variant.
4. **Warmed Interleaved 5-Round ABBA Timing**:
   - Fast ops: `100` warmups + `1,000` timed samples across `5` interleaved ABBA rounds (`forward` + `reverse` variant order per round to cancel thermal/frequency drift; sub-20 µs kernels batch `inner_reps` calls per sample to avoid QPC quantization noise).
   - Slow ops (e.g., large Burn `NdArray` shapes): `>= 5` warmups and `>= 1.0s` total timed across `5` interleaved ABBA rounds (actual `warmups`, `samples`, and `inner_reps` emitted per row in JSON).
   - Reports `p50_ns`, `p95_ns`, `ns_per_state`, `states_per_s`, and `speedup_vs_baseline`.

## Representative Benchmark Matrix

| Suite | Workload | Shapes / Batch | Variants |
| --- | --- | --- | --- |
| `dense` | CodeDungeon Motion (`96 -> 64x2 -> 48`, `cond=16`) | `SimBaFilm` & `SimBaV2`, `B=1` & `B=64` | Stock Burn FP32, Cortex FP32 / W8 / W4 (`Gelu` & `ReluSq+NNZ`) |
| `dense` | ItemForge Dense (`768 -> 1344 -> 32`, `MlpGelu`) | `B=1` & `B=16`, dense + sparse `75/85/95%` | Stock Burn FP32, Cortex FP32 / W8 / W4 / W8-NNZ |
| `nnz` | NNZ Sparsity Sweep (`192 -> 512`) | `B=1`, `0/50/75/90/95/100%`, clustered & i.i.d. | Stock Burn FP32, Cortex W8 dense/NNZ, W4 dense/NNZ |
| `spatial` | Spatial2d Surface/Fluid (`blocks=2`, `cond=8`, `ZeroPad`) | `16x16x16`, `64x64x32`, `64x64x64`, `256x256x16`, `DirectResidual` & `ConservativeFlux` | Stock Burn `Spatial2dBurn<NdArray>`, Cortex FP32 / W8 / W4 |
| `v4` | V4 Entity Transformer (`192x3`, trunk + value) | `N=16` & `N=64` | Stock Burn `V4Model<NdArray>`, `CpuV4Net` FP32 / `CpuV4VnniNet` W8 / `CpuV4W4Net` W4 |

## Reproduction Commands

```pwsh
# Full clean-room benchmark (Zen-5 native SIMD + Stock Burn NdArray baseline)
pwsh -File benchmarks/wave46/run.ps1 -Mode all -Backend native

# Single suite + JSON artifact output
pwsh -File benchmarks/wave46/run.ps1 -Mode dense -Backend native -JsonOut D:\TMP\temp\wave46_dense.json

# Direct cargo invocation
$env:RUSTFLAGS = "-C target-cpu=native"
cargo run --release -p cortex-nn --features burn-ndarray --example wave46_compete -- --mode all --backend native

# Canonical fixture parity + zero-alloc verification tests
cargo test -p cortex-nn --test wave46_fixture_parity
cargo test -p cortex-nn --features burn-ndarray --test wave46_fixture_parity
```
