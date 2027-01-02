# CortexCore — Universal Compact Neural-Model Factory Blueprint

`CortexCore` is a zero-Python **Rust + Burn + portable SIMD + multi-vendor GPU** factory for building, training, compressing, and serving **specialized, compact neural models across distinct domains** — not an RL tactical/crafting engine only.

We keep the existing **4-crate architecture** (`cortex-env`, `cortex-nn`, `cortex-search`, `cortex-train`) as far as justified, adding small reusable primitives only where real consumers prove a need — **no premature universal abstract framework, no rewrites of working code, and no forcing every domain into one model family or one weight format**.

---

## 1. Core vs. Consumer Boundary & Modular Deployment Contract

| Layer | Owns | Does NOT Own |
|---|---|---|
| **`CortexCore` (4 crates)** | Reusable model families & layers (`V4` Entity/Graph Transformer, Sparse MoE, `DenseFactory` SimBaV2/SimBaFilm, `Spatial2d`, `HashGrid`); pluggable encoders/conditions/decoders/objectives; supervised / self-supervised / distillation / RL training loops; portable CPU SIMD (`default=[]`, 0-ULP `W8/u7` & native `W4Group32`), `burn-ndarray` reference, `gpu-wgpu` (AMD/NVIDIA) & `gpu-cuda` (NVIDIA); versioned schema-hashed `.cbin` artifacts + manifest/I/O contracts; zero-alloc inference, batching, calibration, pruning, and perf telemetry. | Consumer recipes/grammars, deterministic compilers/procedural renderers/physics, datasets, proprietary assets/weights, gameplay rules, reward functions. |
| **Consumer Projects** | Domain state/action/recipe representations, deterministic renderers & gameplay-affecting physics, simulators, datasets, asset pipelines, reward/loss specs, and domain-specific integration harnesses (`PhoenixPoint`, `poe`, `Aegis`, `CodeDungeon`, `ItemForge`, future creative/simulation apps). | Low-level SIMD/CUDA/WGPU kernels, quantized weight packing, `.cbin` binary codecs, generic replay/distillation/optimizer primitives. |

**Modular multi-checkpoint architecture (never one monolithic multimodal model):**
- One reusable `CortexCore` factory/runtime produces **multiple small, specialized checkpoints per domain** with independent versioning, schema-hashed manifests/I/O contracts, independent retraining, and deterministic fallback.
- Related tasks may share a conditioned model family (e.g. a motion model conditioned on morphology, limb count, mass, and action phase), while keeping deployment cadence and versioning decoupled:
  - **Asset / graph recipes**: generated offline or on-demand (pre-encounter).
  - **Motion / animation**: batched per visual tick (`60 Hz`).
  - **Visual environment surrogates**: low/appropriate update rates.
- **Deterministic Core mediation**: all cross-domain interactions pass exclusively through deterministic consumer game/app state (never hidden neural state shared directly between models).

---

## 2. Verified Capabilities Today (`Waves 1–47`)

All numbers below are hardware-measured on AMD Ryzen 7 9800X3D (Zen-5 `AVX-512F+VNNI`), Intel Core i5-12600K (`AVX2+F16C`), 2× Intel Xeon Silver 4110 (mixed `AVX-512` FP32 + `AVX2` VNNI), and NVIDIA RTX 5070 Ti (`sm_120a`, Burn 0.21.0 / CubeCL 0.10.0), zero Burn umbrella crate (`0` CVEs):

1. **`cortex-nn` (`default = []`: zero Burn/CUDA/wgpu/rayon deps — only `cortex-env` + `serde`)**:
   - **V4 Entity/Graph Transformer (`CpuV4Net`, `CpuV4VnniNet`, `CpuV4W4Net`, `V4Model<B>`)**: domain-agnostic `V4Config::for_domain`, generic `PairBias`, Smolgen, Goal-FiLM, fused `gemm_packed64_add`, final-layer `H[0]` value pruning, `Layer0DeltaCache`, `TrunkCache`, thin C-ABI (`ffi.rs`).
   - **Universal Integer CPU Runtime (0-ULP bit-exact across `AVX-512 VNNI == AVX-VNNI == AVX2 == Scalar`, `f16c` & `avx2+fma` guards)**:
     - `W8/u7` (`192×3`: `1.66 MB` disk / `1.87 MB` RAM, `66.2 µs` single / `190k s/s` 16T batched; Wave 47C AVX2/AVX-VNNI `n=1` `1×64` GEMV `-32.5%..-37.8%` AVX-VNNI, `-16.3%..-31.2%` Zen-5 AVX2, `-5.2%..-7.0%` Xeon AVX2, `0` YMM spills).
     - Native `W4Group32` (`192×3`: `945 KB` disk / `1.17 MB` RAM; `96×2`: `194 KB` disk / `270 KB` RAM, `8.76 µs` with `Layer0DeltaCache`).
   - **Full-Trunk DeepSeek-V3 Sparse MoE (`V4MoeModel<B>`, `CpuV4MoeNet`, `CpuV4VnniMoeNet`, `CpuV4W4MoeNet`, `.cbin` v6 `CORTEXM6`)**: `2.68M` params (`1.71×` Dense capacity at `0.75×` active FFN MACs), `194–202k s/s` 16T VNNI, `1.51 MiB` W4 disk, zero-copy `cnt==1` CPU path, `-51.6%` GPU VRAM (`2.63 GiB` @ `B=512 N=64`).
   - **Non-Transformer Families**:
     - **`DenseFactory` (`SimBaFilm`, `SimBaV2`, `dense_net.rs`, `dense_burn.rs`)**: FP32 (`gemm_packed64_add`, `simd::add_inplace`), W8/W4 dense + F16C/W8/W4 `NNZ` activation-sparse microkernels — up to **`223.0×`** on Zen-5 and **`38.7–67.8×`** on Core i5-12600K vs Stock Burn (`B=1`).
     - **`Spatial2d` (`ConservativeFlux`, `DirectResidual`, `spatial2d.rs`)**: Wave 47B/47C fused 4-row DW3×3 (+ FiLM) strip streaming with 0-ULP AVX-512/AVX2 runtime dispatch (`-41.0%..-62.5%` vs W46B Portable, `-9.7%..-13.05%` from `gemm_packed64_add`, `-97.1%..-98.3%` scratch RAM vs full-frame: `0.078 MiB` FP32 Direct, `0.672 MiB` Flux W8, `(0, 0)` allocs).
     - **Multiresolution `HashGrid` + Tiny MLP (`grid.rs`, `burn_grid.rs`)**: 2D/3D coordinate fields (`2.69–12.81×` faster and `-11%..-45.8%` L1 vs Fourier-128, `(0, 0)` CPU allocs).
   - **GPU Backends (`gpu-cuda`, `gpu-wgpu`, `burn-ndarray`)**:
     - **NVIDIA CUDA (`gpu-cuda`)**: fused CubeCL `#[cube]` kernels (`V4RmsNorm`, `SwiGLU`, Flash-PairBias, Sparse MoE, `V4FusedAdamW` / `C-AdamW` / `CWD`), `AMP-BF16` & pure `Cuda<bf16>`, and Wave 45A Blackwell `sm_120a` FP8/MXFP8 `V4Fp8PreparedInfer` (`1.251×` `MxBlock32` / `1.194×` `Rowwise` E2E geomean, `+1.3 MB` VRAM, `0` losing cases).
     - **Portable WGPU/Vulkan (`gpu-wgpu`)**: fused CubeCL kernels + Sparse MoE guarded by centralized `WgpuKernelCaps` (workgroup/SMEM/grid/buffer limits, AD odd-chunk fix, non-AD unpadded inference, live RTX 5070 Ti CUDA & WGPU `C-AdamW`/`CWD` parity PASS).
     - **`burn-ndarray` precision**: IEEE-754 division in `V4RmsNorm` & `dense_burn.rs` (eliminates `macerator` `rcp` drift across Haswell/AVX2/AVX-512).
2. **`cortex-env` & `cortex-search`**: zero-alloc `Env`, `ChanceEnv`, `ReversibleEnv`, `ParityEnv`, flat-arena `BeamSearch`, `StochasticMcts`, `GumbelSearch`, `CascadeEvaluator` (`1.93–2.92×`), `SliceFailureTracker`.
3. **`cortex-train`**: `C-AdamW`/`CWD`, `DAPO` (checked + zero-sync `dapo_clipped_surrogate_loss_burn_unchecked`), `WsdLrSchedule`, `PowerEmaBank`, zero-alloc `ReplayRing`, `BatchedInferServer` (`3.41M req/s` lock-free), `DistillConfig` / `ParetoFrontier` CI gates, Taylor FFN pruning, 1-step-lag overlapped pipeline.
4. **Cross-Domain Proof Already Validated**:
   - **Tactical RL (`PhoenixPoint`)**: V4 `192×3` Smolgen + `AMP-BF16` + `V4FusedAdamW` live in production training.
   - **Stochastic Combinatorial Planning (`PoE2`)**: V4 crafting MDP with `ChanceEnv`, `StochasticMcts`, verified CUDA BF16 smoke (`100%` W8 top-1 agreement on 10k states).
   - **Code-Graph Neural Triage (`Aegis` Tier-2)**: `96×2` (`185 KB` W4 `.cbin` v5, `27.5 µs` median Zen-5) beating linear baseline with paired 95% CI > 0.
   - **Competitive Silicon Verification**: 3-CPU clean-room benchmark suite (`158/158` rows, `120/120` zero-alloc, published in [COMPETITIVE_BENCHMARK_2026.md](COMPETITIVE_BENCHMARK_2026.md)).

---

## 3. Staged Expansion Roadmap (Consumer-Driven)

No domain capability is claimed as working until built, tested, and measured against the validation bar in §4.

### Stage 1 — Core Acceleration, Cross-Vendor GPU & Non-Transformer Primitives *(Completed Waves 33–47)*
- **Completed**: Dual-dtype `BF16/F32` fused CubeCL kernels, portable WGPU/Vulkan kernels + `WgpuKernelCaps` + Sparse MoE, Blackwell `sm_120a` FP8/MXFP8 `V4Fp8PreparedInfer`, `DenseFactory` (`SimBaFilm`/`SimBaV2` + `NNZ`), `Spatial2d` 4-row streaming + runtime AVX-512/AVX2 SIMD, multiresolution `HashGrid`, `C-AdamW`/`CWD`/`DAPO`/`WsdLrSchedule`/`PowerEmaBank`, `gemm_packed64_add`, and AVX2/AVX-VNNI `n=1` `1×64` W8 GEMV.

### Next-Up (Post-Wave 47 Queue)
1. **Blackwell FP8 Expansion**: M-tail predication (`M % 128 != 0`) and Sparse MoE FP8 support for `V4Fp8PreparedInfer`.
2. **Live `wgpu_moe_parity` & AMD RDNA4 Peer Validation**: complete live hardware WGPU Sparse MoE parity and collect AMD RDNA4 peer WGPU evidence.
3. **AVX2 W4 / NNZ Multi-Block Microkernels**: extend Wave 46A/47C register blocking to multi-block AVX2 W4 & NNZ paths.
4. **`PowerEmaBank` SIMD Acceleration**: vectorize `PowerEmaBank` update/synthesis loops for large parameter vectors.
5. **Offline Calibration-Aware W4 Rounding**: evaluate AdaRound / BRECQ-style offline rounding (tracked in `DOT_RESEARCH_INBOX.md`) to lift PTQ `W4Group32` accuracy without requiring full QAT retrains.

### Stage 2 — Optional Pilots *(Candidate Directions Pending Design Review)*
1. **Visual-Only Physics Surrogate Pilot**: compact `Spatial2d` / `HashGrid` surrogate for visual-only surface waves or contact disturbances at low update rates; **all gameplay-affecting physics remain 100% deterministic** in the consumer engine.
2. **Typed Behavior-Graph Proposal Pilot**: offline/pre-encounter typed graph/AST generator or candidate ranker proposing varied enemy graphs within the consumer's exact Brain VM grammar and deterministic simulator invariants (persisting `(graph, seed, model/schema version)` for exact replay).

### Stage 3 — Long-Term Multi-Modal Horizons *(Not Immediate Implementation)*
- **Typed Procedural 3D Recipe Generation**: typed parameter/AST synthesis paired with consumer deterministic compilers & renderers.
- **Learned Material / Texture Synthesis**: compact domain-specialized decoders trained strictly on authorized/original data.
- **Audio / Music / Video Generation**: long-term research horizon only once earlier stages are mature and authorized original datasets exist.

---

## 4. Mandatory Validation Gate (Every Domain & Model Family)
Every new model family, backend, or consumer pilot must pass and log measured evidence in `benchmarks/experiments.jsonl` & `docs/OPTIMIZATIONS.md`:
1. **Quality & Robustness**: paired-seed/bootstrap CI against strong non-neural / linear / deterministic baselines on held-out real task splits.
2. **Memory Footprint**: exact on-disk `.cbin` bytes and resident RAM bytes (W8 & W4 where applicable).
3. **End-to-End Latency**: `p50` and `p95` single/batch inference and full decision/frame latency on target CPU/GPU with **0 steady-state heap allocations** (`#[global_allocator]` counting test in `--release`).
4. **Offline Training Cost**: synced wall-clock `ms/step`, peak VRAM delta, and total convergence budget.
5. **Portability & Cross-Vendor Parity**: `default=[]` zero-dep CPU fallback (0-ULP `VnniBackend` parity, `f16c` safe) + verified `NdArray` vs AMD `gpu-wgpu` vs NVIDIA `gpu-wgpu`/`gpu-cuda` tolerances.

---

## 5. Research Decisions & Rejected Directions
- **MatFormer / Nested Elastic FFN (`arXiv:2310.07707`, Gemma 3n)**: **REJECTED** for `~1.57M` (`tactical_192x3`) models — FFN is only `42–48%` of Zen-5 VNNI latency, capping `25%`-promo cascades at `1.11–1.19×` vs existing `1.93–2.03×` `CascadeEvaluator` (`student_96x2` costs only `264 KiB` W4 RAM), while breaking `PackedI8Matrix`/`PackedW4Group32Matrix` zero-point sums and `V4FusedAdamW` weight decay. Full analysis and revisit criteria (`L >= 8–12, >= 20–50M` params) in [RESEARCH_MATFORMER.md](RESEARCH_MATFORMER.md).
- **Other ASM/A/B-proven drops**: documented per-wave in [OPTIMIZATIONS.md](OPTIMIZATIONS.md) (do not retry without new hardware/algorithmic justification).
