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

- **Wave-8 — Native Compressed Deployment (`.cbin` v5 + QAT + Universal `u7` SIMD) — DONE (`45e83b3`)**:
  * Quantized `.cbin` v5 (`W8` & `W4Group32` disk payload, LUT baked at load, schema hash check) + single-resident `CpuV4VnniNet` (duplicate FP32 copy removed).
  * Universal `W8/u7` SIMD across `Scalar == AVX2 == AVX-VNNI == AVX-512 VNNI` with **bit-exact `i32` accumulators (`max_diff == 0.0`)** and `W8/u7` QAT STE in `v4_burn.rs` (`max_diff = 2.98e-7`, `pol_cos = 1.000000`).
  * Verified `192×3` release sizes & speed: **`W8 = 1.584 MiB` (`1,661,004 B`, `3.89×`)**, **`W4Group32 = 0.901 MiB` (`944,844 B`, `6.83×`)**, resident `1,867,272 B` (`1.87 MB`), Zen-5 AVX-512 VNNI **`108.1 µs`** (`20.16×` vs Scalar, `2.12×` vs AVX-512 FP32 at `N=16, A=16`).
- **Wave-9 — Universal Zero-Alloc Search & Chance Core — DONE (`913848f`)**:
  * Zero-alloc `ChanceEnv`, `ReversibleEnv`, `BatchTerminalScorer`, flat SoA `MctsArena` + aggregate tail bucket fix (`mcts.rs`), and stochastic `GumbelSearch::search_chance`.
  * Verified: **`0` steady-state heap allocations** across 50 stochastic searches (`search_zero_alloc.rs`); exact match against 4-stage crafting MDP DP (`|err| < 1e-5`); tactical parity preserved.
- **Wave-10A — Compact Student Ladder, `for_domain`, & Pareto Compression Primitives — DONE (`9a01512` + follow-up primitives)**:
  * Hardware-aligned student presets (`160×2` `W4 = 457 KB`, `128×2` `W4 = 320 KB`, `96×2` `W4 = 194 KB`) and domain-agnostic `V4Config::for_domain` (crafting `291 KB`, procedural AST `174 KB`).
  * `distill.rs` (`DistillConfig`, `DistillLadderSpec`, `masked_t2_kl_loss`, `CalibrationMetrics` + `compute_calibration_metrics`, CI-gated `ParetoFrontier`), plus universal training/inference primitives (`V4GpuEma`, `DirtyPairCache`, `SliceFailureEntry` snapshot/restore, `effective_lr_cosine_with_rewarm`, `can_overlap_next_iter`, `deterministic_iter_seed`).

## 4. Remaining Work

- **Automated End-to-End Distillation / QAT / Pareto Sweep Runner**: Orchestrate Teacher → Student ladder (`192×3 → 160×2 → 128×2 → 96×2`) → QAT STE → `.cbin` v5 export → paired-seed CI evaluation and Pareto report generation in one reproducible command.
- **Optional Structured Taylor Channel Pruning**: Add only if the dense student ladder misses a strict size/latency target.
- **Consumer Domain Pilots**: Run full stochastic crafting MDP and typed-hole AST procedural synthesis pilots in their respective consumer repos.
- **Decouple `PairBiasSpec` from `cortex-nn`**: Move tactical 32-bucket bit-unpacking helpers out of `cortex-nn` into tactical consumers so `cortex-nn` handles purely generic `0..pair_buckets` pair codes.
