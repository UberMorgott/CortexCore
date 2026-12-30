# CortexCore — Universal Compact Neural-Model Factory Blueprint

`CortexCore` is a zero-Python **Rust + Burn + portable SIMD + multi-vendor GPU** factory for building, training, compressing, and serving **specialized, compact neural models across distinct domains** — not an RL tactical/crafting engine only.

We keep the existing **4-crate architecture** (`cortex-env`, `cortex-nn`, `cortex-search`, `cortex-train`) as far as justified, adding small reusable primitives only where real consumers prove a need — **no premature universal abstract framework, no rewrites of working code, and no forcing every domain into one model family or one weight format**.

---

## 1. Core vs. Consumer Boundary & Modular Deployment Contract

| Layer | Owns | Does NOT Own |
|---|---|---|
| **`CortexCore` (4 crates)** | Reusable model families & layers (`V4` Entity/Graph Transformer, Sparse MoE, and consumer-driven dense/SimBa/FiLM or temporal/conv/attention blocks when needed); pluggable encoders/conditions/decoders/objectives; supervised / self-supervised / distillation / RL training loops; portable CPU SIMD (`default=[]`, 0-ULP `W8/u7` & native `W4Group32`), `burn-ndarray` reference, `gpu-wgpu` (AMD/NVIDIA) & `gpu-cuda` (NVIDIA); versioned schema-hashed `.cbin` artifacts + manifest/I/O contracts; zero-alloc inference, batching, calibration, pruning, and perf telemetry. | Consumer recipes/grammars, deterministic compilers/procedural renderers/physics, datasets, proprietary assets/weights, gameplay rules, reward functions. |
| **Consumer Projects** | Domain state/action/recipe representations, deterministic renderers & gameplay-affecting physics, simulators, datasets, asset pipelines, reward/loss specs, and domain-specific integration harnesses (`PhoenixPoint`, `poe`, `Aegis`, `CodeDungeon`, `ItemForge`, future creative/simulation apps). | Low-level SIMD/CUDA kernels, quantized weight packing, `.cbin` binary codecs, generic replay/distillation/optimizer primitives. |

**Modular multi-checkpoint architecture (never one monolithic multimodal model):**
- One reusable `CortexCore` factory/runtime produces **multiple small, specialized checkpoints per domain** with independent versioning, schema-hashed manifests/I/O contracts, independent retraining, and deterministic fallback.
- Related tasks may share a conditioned model family (e.g. a motion model conditioned on morphology, limb count, mass, and action phase), while keeping deployment cadence and versioning decoupled:
  - **Asset / graph recipes**: generated offline or on-demand (pre-encounter).
  - **Motion / animation**: batched per visual tick (`60 Hz`).
  - **Visual environment surrogates**: low/appropriate update rates.
- **Deterministic Core mediation**: all cross-domain interactions pass exclusively through deterministic consumer game/app state (never hidden neural state shared directly between models).

---

## 2. Verified Capabilities Today (`main @ c4c3a69`, Waves 1–32C)

All numbers below are hardware-measured on AMD Ryzen 7 9800X3D (Zen-5 `AVX-512F+VNNI`) and NVIDIA RTX 5070 Ti (`sm_120`, Burn 0.21.0 / CubeCL 0.10.0), zero Burn umbrella crate (`0` CVEs):

1. **`cortex-nn` (`default = []`: zero Burn/CUDA/wgpu/rayon deps — only `cortex-env` + `serde`)**:
   - **V4 Entity/Graph Transformer (`CpuV4Net`, `CpuV4VnniNet`, `CpuV4W4Net`, `V4Model<B>`)**: domain-agnostic `V4Config::for_domain`, generic `PairBias` (`pair_buckets <= 16` hits Wave 32B 3-cycle AVX-512 `vpermps` `1.15–1.71×`), Smolgen, Goal-FiLM, Wave 22 final-layer `H[0]` value pruning, `Layer0DeltaCache` (`1.08–1.33×`), `TrunkCache`, thin C-ABI (`ffi.rs`).
   - **Universal Integer CPU Runtime (0-ULP bit-exact across `AVX-512 VNNI == AVX-VNNI == AVX2 == Scalar`, `f16c` runtime guard)**:
     - `W8/u7` (`192×3`: `1.66 MB` disk / `1.87 MB` RAM, `64.4 µs` single / `5.27 µs/state` 16T batched = `190k s/s`).
     - Native `W4Group32` (`192×3`: `945 KB` disk / `1.17 MB` RAM fitting Zen-5 1 MiB L2; `96×2`: `194 KB` disk / `270 KB` RAM, `8.76 µs` with `Layer0DeltaCache`).
   - **Full-Trunk DeepSeek-V3 Sparse MoE (`V4MoeModel<B>`, `CpuV4MoeNet`, `CpuV4VnniMoeNet`, `CpuV4W4MoeNet`, `.cbin` v6 `CORTEXM6`)**: `2.68M` params (`1.71×` Dense capacity at `0.75×` active FFN MACs), `194–202k s/s` 16T VNNI (beating `1.57M` Dense), `1.88 MiB` W4 RAM / `1.51 MiB` disk, `Layer0DeltaCache`, zero-host-sync GPU training (`17.9 / 28.0 / 48.9 ms` @ `B=512 N=16/32/64`, `-30..49%` VRAM).
   - **NVIDIA CUDA Acceleration (`gpu-cuda`)**: custom CubeCL `#[cube]` kernels for fused `V4RmsNorm`, `SwiGLU`, `scale_[bias]_mask_softmax`, Wave 24/28 XOR-swizzled Fused-PairBias FlashAttention (`N <= 64, head_dim == 32, pb <= 64`, FP32/BF16 I/O, `<= 48.0 KB` SMEM), `V4FusedAdamW` (`8–11×` faster optimizer + fused EMA), Blackwell `AMP-BF16` & pure `Cuda<bf16, i32>` inference (`25.39 ms/step` / `20.2k s/s` @ `B=512 N=64`, `-4.05 GiB` VRAM @ `B=1024`; `205.7k s/s` pure BF16 inference; verified live in PhoenixPoint PPNN v4.3 at `23.5 ms/step, 3.3 GiB VRAM` and PoE2 CUDA smoke).
2. **`cortex-env` & `cortex-search`**: zero-alloc `Env`, `ChanceEnv`, `ReversibleEnv`, `ParityEnv`, flat-arena `BeamSearch`, `StochasticMcts` (exact/sampled chance nodes + NaN-safe root softmax), `GumbelSearch`, `CascadeEvaluator` (`1.93–2.92×` draft→teacher batch cascade), `SliceFailureTracker`.
3. **`cortex-train`**: zero-alloc `ReplayRing` (Wave 32B zero-overscan `1.75–2.00×`), `BatchedInferServer` (`3.41M req/s` lock-free), `DistillConfig` / `ParetoFrontier` CI gates, Wave 25A Taylor FFN pruning, 1-step-lag overlapped pipeline.
4. **Cross-Domain Proof Already Validated**:
   - **Tactical RL (`PhoenixPoint`)**: V4 `192×3` Smolgen + `AMP-BF16` + Wave 28 + `V4FusedAdamW` live in production training.
   - **Stochastic Combinatorial Planning (`PoE2`)**: V4 crafting MDP with `ChanceEnv`, `StochasticMcts`, zero CVEs, verified CUDA BF16 smoke (`100%` W8 top-1 agreement on 10k states).
   - **Code-Graph Neural Triage & Fail-Fast Ordering (`Aegis` Tier-2)**: `96×2` (`185 KB` W4 `.cbin` v5, `27.5 µs` median Zen-5) beating linear baseline with paired 95% CI > 0 on chronological (`n=383`) and unseen held-out repo (`n=45`) splits.

---

## 3. Staged Expansion Roadmap (Consumer-Driven)

No domain capability is claimed as working until built, tested, and measured against the validation bar in §4.

### Stage 1 — Active Core Acceleration, Cross-Vendor GPU & First Non-Transformer Primitive
1. **Wave 31B (`Fused-Elemwise-CUDA`)**: Dual-dtype `BF16/F32` `SwiGLU` (+ MoE weighted-SwiGLU) and fused `[ResidualAdd] + RMSNorm + [FiLM] + [Cast->BF16]` CubeCL kernels accelerating both `V4Model` and `V4MoeModel` (`AMP-BF16` + pure `Cuda<bf16>`).
2. **Cross-Vendor GPU Parity & Portable CubeCL (`gpu-wgpu` AMD/NVIDIA + `gpu-cuda` NVIDIA + `burn-ndarray` CPU ref)**:
   - Shared opt-in parity fixture (`case_idx=0` `compact_g2_static_fp32`, then `case_idx=4`) comparing `Autodiff<NdArray<f32>>` vs real hardware `gpu-wgpu` (with actual adapter assertion, zero CPU/WARP fallback, separate NVIDIA `gpu-wgpu` vs `gpu-cuda` runs, and **never** inferring ROCm/CUDA compatibility from a WGPU compile).
   - Enable `burn-wgpu/vulkan` (SPIR-V) and port backend-agnostic CubeCL kernels (`V4FusedAdamW`, `SwiGLU`, `RMSNorm`) over `R: CubeRuntime` with strict Wave32/Wave64 & SMEM capability guards (preventing silent Wave64 reduction bugs on AMD GPUs).
3. **First Non-Transformer Proof of Generality — Shared `DenseMlp` / `SimBaFilmNet` Primitive** *(coordinate with `CodeDungeon` & `ItemForge` first; build only where requirements genuinely align)*:
   - Target real consumers: `CodeDungeon` 60 Hz continuous humanoid motion controller (`~15–60K` params, `H=64..128 × 2..3`, continuous pose regression + contact logits, `cd-godot` zero-alloc CPU) and `ItemForge` frozen-base/recipe dense MLP (`768→1344→32`, `batch=1` GEMV).
   - Reuse existing verified `PackedI8Matrix` (`W8/u7`), `PackedW4Group32Matrix` (`W4Group32` `1×64` GEMV), Burn 0.21 supervised/distill objectives (`MSE`/`Huber`/`BCE`), and a clean versioned `.cbin` header without entity-attention overhead.

### Stage 2 — Optional Pilots *(Candidate Directions Pending Design Review)*
1. **Visual-Only Physics Surrogate Pilot**:
   - Compact learned surrogate for **visual-only** surface waves / contact disturbances (water/sand/cloth visuals) driven by deterministic input state at low/appropriate update rates.
   - **Hard invariant**: All gameplay-affecting physics (density, drag, collisions, hitboxes, deterministic simulation) remain 100% deterministic in the consumer engine; the neural surrogate affects rendering only.
   - Add small convolutional / recurrent / temporal blocks to `cortex-nn` only when this pilot demonstrates a clear layout and quality/speed advantage over deterministic approximations.
2. **Typed Behavior-Graph Proposal Pilot (Candidate Direction — Design Review Required Before Implementation)**:
   - For consumers with a canonical behavior-graph VM (e.g. `CodeDungeon` player/enemy "Brain" graph): enemies keep the **exact same graph grammar, VM, and legal actions** — never replacing the Brain VM with an opaque direct tactical NN.
   - Optional `CortexCore` typed graph/AST generator or candidate ranker/search proposes seeded, varied enemy graph patterns conditioned on species, archetype, anatomy, gear, and difficulty — running **offline or pre-encounter** (not per-tick neural execution or online retraining).
   - **Hard deterministic invariants**: enforce legal vocabulary/actions, reachable graph, cost/memory/node limits, zero omniscience, and zero invalid loops; validate every candidate in the deterministic simulator for diversity, fairness, and absence of impossible exploits; persist `(accepted graph, seed, model/schema version)` for exact replay.

### Stage 3 — Long-Term Multi-Modal Horizons *(Not Immediate Implementation)*
- **Typed Procedural 3D Recipe Generation** (items, characters, rigs, environments): typed parameter/AST synthesis paired with consumer deterministic procedural compilers & renderers.
- **Learned Material / Texture / Image Synthesis**: compact domain-specialized generators/decoders (e.g. stylized low-poly/material maps) trained strictly on authorized/original data.
- **Audio / Music / Video Generation** *(long-term research horizon only — no immediate implementation and no unauthorized third-party model/data acquisition)*: modular temporal/diffusion/flow-matching building blocks only once earlier stages are mature and authorized original datasets exist.

---

## 4. Mandatory Validation Gate (Every Domain & Model Family)
Every new model family, backend, or consumer pilot must pass and log measured evidence in `benchmarks/experiments.jsonl` & `docs/OPTIMIZATIONS.md`:
1. **Quality & Robustness**: paired-seed/bootstrap CI against strong non-neural / linear / deterministic baselines on held-out real task splits (no synthetic-only claims).
2. **Memory Footprint**: exact on-disk `.cbin` bytes and resident RAM bytes (W8 & W4 where applicable).
3. **End-to-End Latency**: `p50` and `p95` single/batch inference and full decision/frame latency on target CPU/GPU with **0 steady-state heap allocations** (`#[global_allocator]` counting test in `--release`).
4. **Offline Training Cost**: synced wall-clock `ms/step`, peak VRAM delta, and total convergence budget.
5. **Portability & Cross-Vendor Parity**: `default=[]` zero-dep CPU fallback (0-ULP `VnniBackend` parity, `f16c` safe) + verified `NdArray` vs AMD `gpu-wgpu` vs NVIDIA `gpu-wgpu`/`gpu-cuda` tolerances.

---

## 5. Research Decisions & Rejected Directions
- **MatFormer / Nested Elastic FFN (`arXiv:2310.07707`, Gemma 3n)**: **REJECTED** for `~1.57M` (`tactical_192x3`) models — FFN is only `42–48%` of Zen-5 VNNI latency, capping `25%`-promo cascades at `1.11–1.19×` vs existing `1.93–2.03×` `CascadeEvaluator` (`student_96x2` costs only `264 KiB` W4 RAM), while breaking `PackedI8Matrix`/`PackedW4Group32Matrix` zero-point sums and `V4FusedAdamW` weight decay. Full analysis and revisit criteria (`L >= 8–12, >= 20–50M` params) in [RESEARCH_MATFORMER.md](RESEARCH_MATFORMER.md).
- **Other ASM/A/B-proven drops**: documented per-wave in [OPTIMIZATIONS.md](OPTIMIZATIONS.md) (do not retry without new hardware/algorithmic justification).
