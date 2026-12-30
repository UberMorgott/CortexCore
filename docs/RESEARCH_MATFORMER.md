# Research Evaluation: MatFormer / Nested Elastic FFN Training for CortexCore (`tactical_192x3`)

**Status:** **REJECT NOW** for `~1.57M` (`tactical_192x3`) tactical entity policy/value models (do not prototype FFN-only nesting).  
**Date:** 2026-12-30  
**Scope:** Public authorized sources only + static audit against `E:\DEV\CortexCore` (`b605a4d`).

---

## 1. Public Prior Art
- **MatFormer** (Devvrit et al., *MatFormer: Nested Transformer for Elastic Inference*, [arXiv:2310.07707](https://arxiv.org/abs/2310.07707); reference code [github.com/devvrit/matformer](https://github.com/devvrit/matformer)): orders FFN hidden channels by importance so prefix widths (`d_ff/8 ⊂ d_ff/4 ⊂ d_ff/2 ⊂ d_ff`) form nested sub-networks sharing weights, jointly trained via multi-granularity loss or stochastic granularity sampling.
- **Mix'n'Match** (same paper): selects independent FFN widths per layer at inference with zero post-training cost, exposing a smooth latency-accuracy Pareto frontier from one checkpoint.
- **Gemma 3n** ([Google Developers Blog — Introducing Gemma 3n Developer Guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)): applies MatFormer many-in-1 (E4B housing a nested E2B via FFN width scaling + layer skipping) alongside Per-Layer Embeddings (PLE) to fit mobile VRAM constraints (`2–3 GB`).

---

## 2. Existing Overlaps in CortexCore
| Mechanism | Location | What It Already Provides |
|---|---|---|
| `CascadeEvaluator` (Wave 23A) | `crates/cortex-search/src/evaluators.rs` | Zero-alloc `draft -> top-k/margin teacher` batch cascade; **`1.93–2.03×`** (`25%` promo) and **`2.49–2.92×`** (`12.5%` promo) Zen-5 VNNI speedup with `student_96x2 -> tactical_192x3`. |
| Distillation Ladder (Wave 10A/B) | `crates/cortex-train/src/distill.rs`, `v4_config.rs` | Offline `masked_t2_kl_loss` + W8/W4 QAT + `ParetoFrontier` (`>= 0.99×` CI gate) training `160x2 / 128x2 / 96x2` with **0% teacher interference**. |
| Taylor FFN Pruning (Wave 25A) | `crates/cortex-nn/src/v4_prune.rs`, `crates/cortex-train/src/prune.rs` | Post-training FP64 `Σ|w*grad|` structured SwiGLU channel compaction (`d_ff` multiples of 16), zero `.cbin` schema changes. |
| Sparse MoE (Waves 25B/27A/30/30B/32A) | `crates/cortex-nn/src/v4_moe.rs`, `v4_moe_burn.rs` | `1 shared + Top-2/8` (`128/128`) delivers **`1.71×`** params (`2.68M`) at **`0.75×`** active FFN MACs (`194–202k s/s` 16T VNNI, beating Dense; `W4` resident `1.88 MiB`). |
| `Layer0DeltaCache` (Waves 25C/29A/32A) | `crates/cortex-nn/src/layer0_delta_cache.rs` | Exact NNUE-style incremental cache (`h0_enc`, `qkv0`, `film`) across FP32/W8/W4/MoE (`1.08–1.33×` on `k=1..2` dirty entities; `8.76 µs` on `96x2` W4). |
| Native `W8/u7` & `W4Group32` (Waves 8/26A/29A) | `crates/cortex-nn/src/{v4_vnni.rs, v4_w4_vnni.rs}` | `192x3`: `1.87 MB` W8 / `1.17 MB` W4; `student_96x2`: **`392.5 KiB` W8 / `264.1 KiB` W4 RAM (`194 KiB` disk)**. |

---

## 3. Why MatFormer Fails at `~1.57M` Scale (`tactical_192x3`)

### 3.1 Amdahl's Law & Non-FFN Latency Floor
In `V4Config::tactical_192x3` (`d=192, L=3, H=6, d_ff=512, ed=80, ad=64, gd=16, vo=61, d_pol=128`):
- **Parameters (`V4WeightLayout::compute`):** `1,572,287` static (`1,579,811` Smolgen). FFN (`3 * L * d * d_ff`) = **`884,736` (`56.27%`)** — far below 1B–10B LLMs (`65–72%`). Non-FFN is `43.73%` (`attn+norms 28.21%`, `policy 8.90%`, `value 3.11%`, `FiLM 2.49%`, `enc 0.98%`).
- **MACs:** FFN is `57.8–58.8%` of full eval and `57.7–59.9%` of Wave-22 `H[0]`-pruned `eval_batch`.
- **Actual Zen-5 VNNI `W8/u7` latency share is lower (`42.2–48.1%`):** FP32 `self_attend_v4` is `~26.6%` of latency at `N=64` (only `4.8%` of MACs), while `W8/u7` GEMMs run at 4× VNNI throughput. Regressing Wave 25A compacted `d_ff = 512 -> 384 -> 256` (`OPTIMIZATIONS.md` §19):
  - `eval_batch` `N=16×8`: `42.62 -> 32.60 µs/s` ⇒ FFN = **`47.0%`**; `N=32×4`: `93.45 -> 70.97 µs/s` ⇒ FFN = **`48.1%`**; `N=64×2`: `213.22 -> 168.27 µs/s` ⇒ FFN = **`42.2%`**.
- **Optimistic upper bounds (compacted extrapolation; uncompacted prefix slicing is slower):**

| Draft Architecture | Standalone Draft Speedup | 2-Stage Cascade (`p=25%`) | 2-Stage Cascade (`p=12.5%`) | Extra RAM / Disk vs Teacher-Only |
|---|---:|---:|---:|---|
| **MatFormer `192x3` (`d_ff=128`, `-75%` FFN)** | `1.46–1.56×` | **`1.11–1.13×`** | `1.29–1.31×` | `0 B` (+ tiny scale tables) |
| **MatFormer `192x3` (`d_ff=64`, `-87.5%` FFN)** | `1.58–1.73×` | **`1.14–1.19×`** | `1.34–1.40×` | `0 B` (+ tiny scale tables) |
| **Theoretical `d_ff=0` (FFN deleted completely)** | `1.73–1.93×` | `1.21–1.30×` | `1.43–1.56×` | — |
| **Existing `student_96x2` (`CascadeEvaluator`, measured)** | **`3.75–4.59×`** | **`1.93–2.03×`** | **`2.49–2.92×`** | **`264 KiB` W4 RAM / `194 KiB` disk** (`393 KiB` W8) |

At `p >= 35–42%` promotion (e.g. `CascadeConfig::margin > 0`), a MatFormer FFN-only cascade is **slower than running the teacher directly**. Meanwhile, the "weight duplication" MatFormer avoids is only **`264 KiB` W4 RAM / `194 KiB` disk** — and `student_96x2` (`179 KiB` matrices) + `tactical_192x3` (`914 KiB` matrices) execute sequentially in `CascadeEvaluator::eval_states_batch`, both staying L2-hot on Zen-5's 1 MiB L2.

### 3.2 No Multi-Layer Trunk Reuse
- Truncating `FFN_0` (`m < 512`) immediately perturbs `H_1 = H_0' + FFN_0(Norm2_0(H_0'))`, invalidating `Smolgen_1(H_1[0])`, `QKV_1`, `Attn_1`, `FFN_1`, Layer 2, `final_norm`, and policy K/V.
- Caching pre-`FFN_0` `H_0'` (`[B, N, 192]`) saves only `enc + Attn_0` (`~16–18%` of teacher) on the `12.5–25%` promoted leaves (`~2–4.5%` total time) while allocating `1.5 MiB` scratch (`B=32, N=64`) that evicts L2.
- Last-layer-only FFN nesting is already superseded by Wave 22 (`eval_value_only` / `eval_batch` prunes L2 FFN to 1 row `H[0]`, `0.91%` of MACs).
- Even a 1-layer early-exit (`L=0` value head + resume `L=1..2`) caps at `~1.70×` (`p=25%`) — still slower than `student_96x2` (`2.00×`) while limiting the draft to 1 attention hop.

### 3.3 Training Overhead, RL Calibration & Gradient Interference
- **Step overhead & Burn 0.21 CubeCL trap:** Joint multi-granularity loss (`G=3..4`) either triggers `G×` CubeCL matmul shape-bucket churn or masks full `512`-wide tensors (`~2.3–3.0×` step time, erasing Waves 20/23B/24/28 CUDA speedups).
- **Stochastic width sampling vs RL optimizers:** Oscillating loss magnitudes across widths destabilize `DynamicTaskWeights` EMA (`[0.65, 1.50]`, `prior >= 1.20`), and zero-gradient masked tail channels `m..512` still receive decoupled weight decay `p * (1 - lr * wd)` in `V4FusedAdamW` (`v4_optim_cuda.rs`), eroding teacher tail capacity.
- **Shared-norm/head variance conflict:** `L=3` shared `RMSNorm`, Goal-FiLM, 51-bin HL-Gauss value head, and policy cross-attention must fit `2–4×` residual variance shifts across FFN widths; separate calibrated exits add parameters and loss-balancing risk vs zero-interference offline `distill.rs`.

### 3.4 Quantization, Packing & Cache Contract Breakages
- **`PackedI8Matrix` (`v4_vnni.rs:198-262`):** `w_sum_scaled[o] = w_scale[o] * Σ_{k=0..d_ff-1} W_q[k, o]` sums the full `K = d_ff`. Stopping `gemm_w8u7_impl` at `m < d_ff` silently corrupts asymmetric `u7` zero-point subtraction unless per-prefix `w_sum_scaled[tier][o]` tables are stored and weight panel stride (`d_ff`) is decoupled from `x_u7` stride (`m`) across all 4 `VnniBackend`s. Suffix outliers in `m..d_ff` also inflate full-row `w_scale[o]`, degrading INT8 SNR at narrow widths.
- **`PackedW4Group32Matrix` (`v4_w4_vnni.rs:129-236`):** Per-32 `group_scales_f16` avoids cross-`K` scale drift when `m % 32 == 0`, **but** `total_w_sum_scaled[o]` has the identical full-`K` zero-point corruption bug and couples weight stride with `x_u7` & Wave 29A `neg_gsum_x8`.
- **`gate_up` layout (`v4_config.rs:582-593`):** `[gate_0..d_ff | up_0..d_ff]` splits prefix `0..m` into two disjoint column slices (`0..m` and `d_ff..d_ff+m`), requiring two `gemm_*_ob_range` passes and `m % 64 == 0` (W8 `6×64`) / `m % 32 == 0` (W4 `6×32`).
- **`TrunkSlotKey` (`v4_cpu.rs:698-708`):** Keyed only by `(state_hash, goal_hash, net_ptr, valid, keyed)` (`26/32 B`); must include `granularity_id: u32` in the 6 free padding bytes to avoid silent cross-width trunk/policy poisoning (yielding 0% cross-width hit sharing).
- **`Layer0DeltaCache` (`layer0_delta_cache.rs`):** Pre-`FFN_0` (`h0_enc`, `qkv0`, `film`) is invariant to `d_ff`, but `student_96x2` already exploits `Layer0DeltaCache` natively (`8.76 µs` W4 at `N=16`).

---

## 4. Minimal Isolated A/B Protocol (If Ever Revisited)
Only open a prototype worktree if a future CortexCore model scales to **`L >= 8–12`, `>= 20–50M` params** (where multi-checkpoint RAM/shipping is a genuine constraint) and uses **prefix-layer early-exit or all-axis nesting** rather than FFN-only nesting.

- **Arms (identical train/eval seeds, fixed equal GPU wall-clock budget, same W8/W4 QAT export):**
  1. `Teacher-Only` (dense full model).
  2. `Cascade-Dual` (incumbent: full teacher + offline-distilled student under `CascadeEvaluator`, `promote_frac in {0.25, 0.125}` + margin sweep).
  3. `MatFormer-Nested` (joint nested sub-models + separate calibrated value/policy exits, evaluated standalone and in `CascadeEvaluator`).
- **Required Eval Suites (no synthetic-only claims):** `grid_duel` sanity + real downstream held-out eval (`PhoenixPoint` `n >= 120–240` unseen multi-scale maps `offset=10000/20000` + `poe` crafting MDP).
- **Required Metrics:** Draft top-`k` promotion recall (`Recall@k`), `pol_cos` / `pol_top1`, sibling-Q Spearman; value calibration (`ECE`, `Brier` for win & `p_death`, `val_MAE`) per width; real task win/zero-loss/casualty/score; `p50`/`p95` single-eval, batch-eval, and full search decision latency (1T & 16T Zen-5 W8/W4); resident RAM & `.cbin` disk bytes; total GPU training wall-clock & peak VRAM.
- **Falsifiable Go/No-Go Gates (ALL 4 required):**
  1. Standalone draft `<= 0.30×` teacher (`>= 3.3×`) so `25%`-promo cascade reaches `>= 1.85×` (FFN-only MatFormer fails mathematically on `192x3`: `d_ff=0` ceiling is `0.52–0.58×`).
  2. Held-out teacher score & calibration `>= 0.995×` of standalone `Teacher-Only`.
  3. Draft top-`25%` recall & task win/casualty Pareto-dominate `Cascade-Dual` at equal or lower `p95` full decision latency.
  4. Total GPU training wall-clock `<= 1.15×` of `Teacher-Only`.
