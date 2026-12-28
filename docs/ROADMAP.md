# CortexCore — Universal Neural-Factory & Compression Master Blueprint

`CortexCore` is a forward-only (zero legacy compat baggage), zero-Python **Rust + Burn CUDA + portable SIMD** neural-search factory for building, accelerating, and maximally compressing *specialized* models across distinct domains. Keep **exactly 4 crates** (`cortex-env`, `cortex-nn`, `cortex-search`, `cortex-train`) — zero generic over-abstraction.

## 1. Universal 4-Crate Contract (Zero-Alloc Hot Loops)

| Crate | Core Responsibility & Upgrades |
|---|---|
| **`cortex-env`** | Static-dispatch traits (`Action: Copy`, required `legal_actions_into` with caller-owned buffers, fixed-array `TerminalMetrics`). Streamed zero-alloc `ChanceEnv` (`type Outcome: Copy`, `outcomes_into -> Exact\|Sampled`, `sample`, `apply_outcome`) + reversible `apply -> Undo / undo` for tree search. `ParityEnv` Sim-to-Real oracle. |
| **`cortex-search`** | Beam, `Gumbel Sequential Halving + Mctx Completed-Q`, PUCT, and probability-weighted chance-node backup (never maximize over chance; fix `mcts.rs:728-785` outcome-cap bug with aggregate tail node). Flat SoA edge/state arenas (`0` steady-state heap allocs). Risk-sensitive planning via remaining-budget state identity + failure-probability backup. `SliceFailureTracker` regret mining. |
| **`cortex-nn`** | Domain-agnostic Entity/Token Transformer + generic `pair_buckets`/LUT (tactical `PairCode` semantics live in consumers, not core) + variable-`N` `Smolgen` + action cross-attention + configurable value/policy/Q/training-only aux heads. Shared canonical layout across Burn CUDA and portable CPU SIMD. |
| **`cortex-train`** | Replay, Reanalyse, 1-step-lag Async CPU\|\|GPU pipeline, `LoadBalancer`, fixed-shape `InferServer` (`B256 x N32/64`), automated Distillation + QAT + Compression Pareto runner, and paired-seed promotion gates. |

**Consumer domains** (all simulators, grammars, renderers, rewards live in consumer repos):
- **Tactical games** (Phoenix Point, Code Dungeon): variable-`N` entity graph + spatial relations + `ParityEnv`.
- **Stochastic combinatorial planning** (PoE crafting trees): item/mod tokens + weighted `ChanceEnv` transitions + budget-in-state `P(success within budget)` + exact DP verification on small graphs.
- **Procedural synthesis (`.kkrieger`-style)**: typed-hole AST stack `Env` + grammar-legal productions + batched GPU terminal scorer (`score_batch(&[E], &mut [f32])`) + external continuous constant fitting + supervised random-program bootstrap before RL.

## 2. Extreme Compression Stack ("Max Brains, Min Bytes, Any CPU")

Order of operations (every stage gated on **paired-seed task strength at equal wall-clock with CI**, p95 latency, disk bytes, and resident RAM — never cosine alone):

1. **Oversized Teacher + Training-Only Aux Heads (`0 B / 0 ms` at serving)**
   - Train high-capacity teacher with masked dense auxiliary heads (unit survival, craft cost/success, intermediate geometry); strip completely on export.
2. **Teacher → Dense Student Distillation Ladder** *(primary source of 3–5× size & speed wins)*
   - Distill `192×3 → 160×2 → 128×2 → 96×2` (hardware-aligned `head_dim=32`) using masked `T²·KL` policy + `HL-Gauss` value + sibling-Q ranking on **student-visited states + `SliceFailureTracker` hard cases**.
   - Apply structured Taylor channel pruning only if the dense student ladder misses a target budget.
3. **One Universal Integer Artifact for EVERY CPU: `W8 / u7` QAT + `W4`-on-Disk**
   - **`u7` activations (`0..127`) × symmetric `i8` weights**: avoids AVX2 `vpmaddubsw` 16-bit saturation (`127*127*2 = 32,258 <= 32,767`), producing **bit-identical `i32` accumulators** across **AVX-512 VNNI → AVX-VNNI (256-bit) → plain AVX2 → Scalar**!
   - PTQ first; apply **QAT (STE with exact deployment rounding/clipping, teacher distillation still ON)** wherever PTQ drops below gate.
   - **Single resident weight representation** (do NOT keep duplicate FP32 `CpuV4Net` copy in RAM; bake LUT at load, do not ship 166 KB LUT on disk).
   - **W4 group-32 on DISK ONLY**, unpacked to W8/u7 panels at load time (fast load, zero slow W4 runtime kernels):
     * `192×3` (1.57M): full FP32 `6.3 MB` → hybrid W8 `~2.3 MB` → full W8 `<= 1.6 MB` → W4-group32 disk **`~1.0 MB`**.
     * Distilled `128×2` student: **`~0.35–0.55 MB`** on disk!
4. **Explicitly Skip (Academic Hype / Low ROI at 0.3–2M scale)**
   - Skip `zstd`/entropy coding on W8 (near-Gaussian weights ≈ 7+ bits, `<10%` gain), unstructured sparsity, ternary/1-bit, W4 runtime compute kernels, MoE, and low-rank SVD on already-small matrices.

## 3. Post-Wave-7 Milestones

- **Wave-8 — Native Compressed Deployment (`.cbin` v5 + QAT + Universal `u7` SIMD)**:
  * Quantized `.cbin` v5 (tensor directory, schema hash, i8 heads + W4-group32 disk payload, single resident RAM representation, LUT baked at load).
  * `W8/u7` STE QAT in `v4_burn.rs`, plus AVX-VNNI (256-bit) + AVX2 `vpmaddubsw` `u7` kernels with identical `i32` accumulators across all ISAs.
  * Gate: trained `192×3` `<= 1.6 MB` (W8) / `<= 1.05 MB` (W4 disk), non-inferior paired eval.
- **Wave-9 — Universal Zero-Alloc Search & Chance Core**:
  * Allocation-free `ChanceEnv` + flat SoA arenas + reversible `Undo` + `mcts.rs` aggregate-tail bug fix + Gumbel over chance nodes + move tactical `PairCode` out of `cortex-nn`.
  * Gate: 0 steady-state allocs in stochastic search; exact match against DP value iteration on a small PoE crafting graph; tactical parity preserved.
- **Wave-10 — Automated Distillation & Pareto Factory**:
  * Automated pipeline: Teacher → Student ladder (`192×3 → 160×2 → 128×2 → 96×2`) → optional structured pruning → PTQ/QAT → W4-disk export → Pareto table (strength vs bytes vs µs) on Phoenix Point AND PoE crafting. Grammar/SDF `.kkrieger` pilot in its own consumer repo.
