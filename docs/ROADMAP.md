# CortexCore — Universal Neural-Search Core & Compression Roadmap

`CortexCore` is a reusable, domain-agnostic, zero-Python **Rust + Burn CUDA + portable SIMD** neural-search engine designed to power multiple problem families with one shared core (`cortex-env`, `cortex-nn`, `cortex-search`, `cortex-train`).

## 1. Target Problem Families (Domain-Agnostic Contract)

| Domain Family | Example Workloads | Required `CortexCore` Primitives |
|---|---|---|
| **Tactical / Spatial Games** | Phoenix Point + TFTV, Code Dungeon, grid/3D combat | Variable-`N` Entity Transformer + `PairBias` + `Smolgen`, `Beam` / `Gumbel Sequential Halving`, `ParityEnv` Sim-to-Real oracle |
| **Stochastic Combinatorial Optimization** | Path of Exile crafting trees & currency recipes, resource scheduling | Exact stochastic transition `Env` (chance nodes / expected-cost + risk-bounded objectives), `Gumbel Sequential Halving + Completed-Q`, `HL-Gauss` distributional cost/value head |
| **Procedural Synthesis (`.kkrieger`-style)** | Reference-guided procedural 3D/SDF/shader/mesh program generation | Token/AST action-space `Env` (grammar-constrained legal ops), neural value/policy + `Gumbel` / beam program search, visual/perceptual reward + training-only dense auxiliary heads |

**Rule**: Domain-specific rules, game/craft/SDF simulators, and feature extractors live in the consumer repo. All reusable neural blocks, SIMD/VNNI kernels, search algorithms, compression pipelines, async CPU||GPU trainers, and parity/regret tooling live **once** in `CortexCore`.

## 2. Extreme Compression & Speedup Pipeline ("Max Brains, Min Bytes, Any CPU")

Every shipped model follows a strict **quality-gated** compression pipeline (no blind quantization — every stage is gated on top-1/ranking agreement, value MAE, and paired end-to-end task evaluation):

1. **Training-Only Auxiliary Heads (`0 bytes`, `0 ms` at serving)**
   - Attach dense auxiliary supervision heads during GPU training (e.g., per-entity survival/ownership, per-step cost variance, intermediate SDF/visual reconstruction) to accelerate trunk convergence, then **strip them completely** before `.cbin` export.
2. **Teacher → Compact Student Distillation**
   - Train a high-capacity teacher (`v4-192x3+` with `Smolgen` + aux heads) on GPU, then distill into a 2–4× smaller student matching teacher policy logits (KL), distributional value (`HL-Gauss`), and sibling `Q`-ranking — preserving 98–99.5% of task strength at a fraction of FLOPs/size.
3. **Structured Sensitivity Pruning + Recovery Fine-Tune**
   - Score FFN channels and attention heads by Taylor / activation-magnitude sensitivity on real calibration states, prune dead/redundant width cleanly into dense smaller matrices (no sparse-kernel overhead), and run short recovery distillation.
4. **Quantization-Aware Training (QAT) & Packed W8A8 / W4A8 `.cbin` Serialization**
   - **Shipped runtime**: portable `x86-64-v2` DLL with runtime dispatch `AVX-512 VNNI -> AVX-512 FP32 packed -> AVX2 4x16 tiled -> Scalar`.
   - **W8A8 (`v4_vnni.rs`)**: per-output-channel symmetric `i8` weights (`[O/16, K/4, 16, 4]`) + dynamic per-token `u8` activations (`_mm512_dpbusd_epi32`), keeping norms/attention/nonlinearities/heads in FP32. Shrinks `1.57M` weights from `6.3 MB` → **`~1.6 MB`** (`pol_cos=0.99999`, `val_MAE=0.00011` on initial test).
   - **Next (Wave-8)**: QAT straight-through estimator in `v4_burn.rs`, native **quantized `.cbin` on-disk format** (INT8 + optional group-wise INT4 for cold weights + optional `zstd` / entropy framing -> **`~0.8–1.5 MB`** total artifact), and AVX2-VNNI (`_mm256_dpbusd_epi32`) kernel for consumer laptops.
5. **Runtime Search & Feature Speedups**
   - Packed FP32 `[O/64, K, 64]` & tiled AVX2 `4x16` GEMMs (zero-alloc hot path).
   - 64-slot pre-extraction `TrunkCache` + Stockfish-style incremental dirty-flag feature updates.
   - `Gumbel Sequential Halving + Mctx Completed-Q` (2–3× fewer search sims for equal policy improvement) + forced-move early-stop.
   - 1-step-lag Async CPU||GPU trainer + fixed-shape batched GPU inference server (`infer_server.rs`, gated by `LoadBalancer`).
