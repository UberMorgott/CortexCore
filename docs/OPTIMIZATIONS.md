# CortexCore — Performance & RL Engineering Ledger

Living engineering record of **real measured speedups** and **RL convergence fixes** proven during production development of `cortex-rs` (Phoenix Point Vanilla + TFTV, RTX 5070 Ti + AMD Zen-5 AVX-512, CUDA 13.4, Burn 0.21.0) and distilled directly into `CortexCore`.

---

## 1. Systems & Throughput Optimizations (Measured)

| Optimization | Measured Impact | Mechanism & Rule for Future Domains |
|---|---|---|
| **End-to-end self-play stack** | **44.3× total throughput** (`6.9 -> 305.7 ep/s`) | Cumulative effect of static geometry tables, `O(visited)` scratch resets, AVX-512 `CpuNet`, and KataGo Playout Cap Randomization. |
| **Static precomputed LoS / LoF bitsets** | **18.3× faster** geometry queries (`82 KB` per map) | Precompute all-pairs Line-of-Sight / Line-of-Fire into packed `u64` bitsets once at map load (`<= 82 KB`, fits L2 cache) instead of DDA raycasting inside beam inner loops. |
| **`O(visited)` dirty-list scratch reset** | Eliminates `O(W*H)` memset per BFS | Track touched tile indices in a small `visited` stack and reset only visited entries (`O(visited)`) rather than zeroing full grid arrays on every reachability query. |
| **Zen-5 AVX-512F+FMA `CpuNet`** | **3.75× faster** CPU inference vs scalar | 64-byte aligned weights (`Align64`), 4-row×64-col tiled GEMM (`16–20` ZMM accumulators, zero register spills), fused LayerNorm+GELU, shared `standardize()` across Soft-MoE experts, in-register exact GELU (`A&S 7.1.26 + Cody-Waite expf`, max err `< 5e-7`), and 1-entry TLS trunk cache keyed by `(net_ptr, state_hash, goal_hash)`. |
| **Factored Action Prior Head** | **~3.25× fewer** prior GEMM FLOPs | Split `prior_fc1([actions, state_embed, goal])` into `base = [state_embed, goal] @ W_ctx + bias` computed **once per state**, then `gelu(actions @ W_act + base) @ W2 + b2` across all `A` actions in one fused SIMD / GPU pass. |
| **KataGo Playout Cap Randomization** | **4.56× faster** self-play (**305.7 ep/s** vs `67.1 ep/s` full beam; `780.8 ep/s` prior-only) | Run full `BeamSearch` on step 0 and with probability `p = 0.15` (`prior_weight = 1.0`, collects Depth-0 siblings); run 1-call `prior_actions` + cached trunk value on the other `85%` (`prior_weight = 0.0`). Unbroken `TD(λ)` value chains with zero policy pollution. |
| **Burn 0.21 CUDA `B=512` + Fixed Shape Bucketing** | **21,227 samples/s** (`24.12 ms/step` at `B=512` vs `10,002 samples/s` at `B=256`, **2.12×**) | Round entity padding `max_n` to multiples of `16` and fix `max_a` (e.g. `32`). CubeCL autotunes each shape bucket once instead of recompiling/thrashing kernels on every batch. |
| **On-device `GpuEma` (zero host sync)** | Eliminates per-step PCIe stalls | Run Polyak EMA (`eff_decay = decay.min((1+step)/(10+step))`) strictly on GPU tensors; sync weights to host **once per iteration** to build `CpuNet`. |

---

## 2. RL Convergence & Representation Lessons

1. **`GlobalSummary` Token Pinned at Entity Index `0` (Breaks Value-Head Collapse)**
   - **Failure mode**: Mean-pooling variable-size entity sets diluted 1-step action deltas (moving 1 unit or dealing partial damage barely shifted the pooled mean), collapsing `NN_val` std to near-zero across Depth-0 sibling moves.
   - **Fix**: Pin an explicit `GlobalSummary` token at index `0` carrying macro deltas (team/enemy HP deltas, threat/exposure totals, objective progress, turn budget), and feed `[e0, masked_mean_pool]` into Cross-Attention Query 1 + residual path.

2. **Depth-0 Markovian Sibling Pairwise Ranking Loss (`L_rank`)**
   - **Failure mode**: Episode-level `TD(λ)` assigns nearly identical scalar returns to all sibling moves at the same root, giving weak local move-ordering gradients.
   - **Fix**: Extract contrastive `(good, bad)` Depth-0 child states from the same `BeamSearch` root (strictly **excluded** from the temporal `TD(λ)` chain!), evaluate `[good; bad]` in a single stacked `2*P` GPU pass, and optimize Smooth-L1 delta value + Softplus margin loss (`compute_ranking_loss`).

3. **2-Turn Imminent Risk Calibration (No Long-Horizon Smearing)**
   - **Failure mode**: Supervising immediate risk heads (`p_death`) with whole-episode terminal flags taught the network constant background pessimism even on safe turns.
   - **Fix**: Calibrate short-horizon risk targets against imminent 1–2 turn outcomes and cap catastrophe replay at `<= 5%` of each batch (recording only non-hopeless states so unwinnable junk never floods the buffer).

4. **Scale-Invariant Spatial Features (Fixed-Tile `/32.0` Denominator)**
   - **Failure mode**: Dividing coordinates/distances by per-map `max(W, H)` broke transfer between small `16×16` training maps and large `56×56` real maps (weapon range `12` looked like `0.75` on small maps vs `0.21` on large maps).
   - **Fix**: Normalize all spatial offsets and distances by a fixed physical scale (e.g. `/32.0`, clamped) so weapon/movement geometry is invariant to map dimensions.

5. **ReST (Reinforced Self-Training) Outcome-Filtered Policy Updates**
   - **Failure mode**: Distilling `BeamSearch` priors from losing/low-score self-play episodes reinforced bad tactical habits during early self-play.
   - **Fix**: Keep `prior_weight = 1.0` unconditionally for teacher episodes, and gate self-play policy updates on `is_win || score >= rest_min_score` (`rest_filter_prior_weight`). Losing episodes still train the value head via `TD(λ)` without poisoning the policy head.

6. **Clamped `DynamicTaskWeights` (`[0.65, 1.50]`, `prior >= 1.20`) + Zero-Mask Rule**
   - **Failure mode**: Unclamped GradNorm-style weighting starved converged or fast-dropping heads (dropping policy weight to `0.2×`) and corrupted EMA baselines when optional mission heads had `active_mask == 0`.
   - **Fix**: Clamp non-prior heads to `[0.65, 1.50]`, floor the policy head at `>= 1.20`, project mean weight to `1.0`, and never update `l0` or EMA when `active_mask <= 0`.

7. **Strict Champion Gating + Deterministic Beam Tie-Breaking**
   - **Failure mode**: Overwriting production weights on the final iteration lost peak checkpoints to late-training RL variance; nondeterministic HashMap iteration made held-out eval noisy.
   - **Fix**: Sort deduplicated beam nodes deterministically by `(priority, value, state_hash)` and promote checkpoints strictly when held-out eval beats `best_score + min_delta` (`ChampionGate`).

8. **Residual Hybrid Deployment (`HybridEvaluator`: `100% NN_pri` + `(1-w)*H_val + w*NN_val`)**
   - Neural action priors (`NN_pri`) converge early and dramatically accelerate search pruning; blending residual `NN_val` with a fast domain heuristic lets you ramp `w: 0.0 -> 1.0` safely without regressing production quality.

9. **Sunk-Death / Doomed-Unit Risk Separation (No Post-Casualty Gradient Collapse)**
   - **Failure mode**: Pinning an episode-level casualty risk head (`p_death = 1.0`) permanently once a single unit has already died (or is unavoidably doomed) zeroes out the survival gradient for all remaining live units — and can invert into suicide-reward behavior whenever ending the episode faster reduces remaining turn penalties.
   - **Fix**: Treat already-dead or irreversibly doomed units as sunk cost and track remaining live agents separately via `live_survival_all_prob` (with a small non-zero probability floor) plus an explicit live exposure penalty, keeping a clean, monotonic survival gradient for every still-living agent across the entire episode.

---

## 3. CPU↔GPU Pipelining & Dynamic Routing (`v0.2.0`)

- **When to overlap**: Keep iter 1 sequential (prime `ReplayRing` before the first gradient step). From iter 2 onward, spawn Rayon CPU self-play concurrently with the Burn GPU trainer via `std::thread::scope` (`run_overlapped_iteration`).
- **Iteration-level 1:1 balancing (`LoadBalancer::observe_and_rebalance`)**:
  - If `cpu_rollout_ms < 0.80 * gpu_train_ms`: CPU finishes early — raise `episodes_per_iter` (+15%) to feed fresher on-policy data for free.
  - If `cpu_rollout_ms > 1.25 * gpu_train_ms`: GPU finishes early — raise `train_steps` (+15%) or lower `playout_beam_prob` (e.g. `0.20 -> 0.12`).
- **Per-op EWMA dynamic routing (`LoadBalancer::decide_device`)**:
  - Track EWMA latencies keyed by `(op_kind, batch_bucket, entity_bucket, action_bucket)` comparing CPU SIMD time against full GPU roundtrip (`queue + transfer + exec + return`).
  - Guard against blindly dispatching tiny single-sample priors (`B < min_gpu_batch`) to GPU; apply `±15%` hysteresis to prevent flapping; enforce bounded queue wait (`max_gpu_wait_us`), GPU training capacity reservation (`gpu_train_reserved_frac`), and immediate `CpuSimd` fallback with cooldown on GPU timeouts.
- **Burn 0.21 CUDA default features trap**: Never set `default-features = false` on `burn` when using `gpu-cuda` — doing so silently disables `burn-cuda/default` (`fusion`, `autotune`, `burn-cubecl/default`, `cubecl/default`). Keep `burn` optional in `cortex-nn` with full default features enabled so CPU builds remain zero-dep while CUDA builds retain full fusion/autotune performance.

---

## 4. CortexCore `v0.2.0` Verified Measurements (Recorded in `benchmarks/experiments.jsonl`)

| Benchmark / Verification | Hardware & Backend | Measured Result |
|---|---|---|
| **`grid_duel` `CpuNet` microbench (`426,698` params, `N=16, A=16`)** | AMD Zen-5 (`AVX-512F+FMA`, `-C target-cpu=native`) | `eval_state = 23.90 µs`, factored `prior_batch (A=16) = 0.50 µs` |
| **`grid_duel` overlapped self-play (`512` eps, 4 iters)** | AMD Zen-5 Rayon + `HybridEvaluator` | **7,855 ep/s** average (**8,578 ep/s** peak iter 3) |
| **Stochastic PUCT/MCTS (`StochasticMcts`) vs exact SSP DP oracle** | PoE crafting graph (self-loop + Scour/Annul cycles + zero-loop + budget cap) | Optimal action & expected cost match exact DP oracle (`-14.0`, `-18.0`, `-20.0`) within `< 0.05` at 600 sims |
| **Legacy `PPNN v3` import (`1,790,996 B`, `447,746` params)** | Synthetic fixture + production `ppnn-v3-final.bin` | Bit-exact load into `CpuNet`, `.cbin` v2 F32/BF16 roundtrip, finite value + prior inference |
| **Burn 0.21 CUDA 13.4 (`--features gpu-cuda`)** | NVIDIA RTX 5070 Ti | Forward/backward + `CpuNet` parity (`< 1e-3`) + `GpuEma` pass; `B=512 N=16 A=32`: `24.12 ms/step` (`21,227 samples/s`) idle baseline, `595.19 ms/step` under 100% concurrent PoE2+PP game load |
| **Gentle-LR Multi-Scale Fine-Tune (`37b48dd`)** | RTX 5070 Ti + 9800X3D (`n=60`, `16..70` thin-wall maps) | Avoiding iter-1 prior forgetting on empty replay: `lr=1.0e-4` (vs `3.5e-4`), `ema=0.997`, `steps=180`, `train_beam=6x2 (16/8)`, `playout_beam=0.40`, `teacher=0.40`, `eval=60` lifted TFTV `H_val+NN_pri` `42.7 -> 49.3` (`large >=40`: `16.6 -> 31.6`, `win 6.7% -> 30.0%`) and `Hybrid(w=0.25)` `45.7 -> 48.1` (`+4.4` over Heuristic `43.7`; `zl=31.7%`) in 18m06s |
| **Claude 4-Fix RL + Unbiased `n=120` Gate (`c3f8da0`)** | RTX 5070 Ti + 9800X3D (`n=120`, `offset=10000`, `60 small + 60 large`) | Unified `eval_to_hl`, MC-only fast steps (`boot_w=0`), beam-backed Depth-0 sibling ranking, and per-size-bucket ReST cutoffs (`[38,30,24]`) boosted `corr(H_ps,NN_ps)` **6.8×** (`+0.020 -> +0.136`), `corr(H_val,NN_val)` **4.9×** (`+0.024 -> +0.118`), `p_death` calibration (`0.057 vs 0.062`), and lifted unbiased TFTV `H_val+NN_pri` to **`50.3`** (`win=56.7%`, `Civ=68.1`, `large=33.5` +8.2 pts vs old `25.3`, beating Heuristic `48.4` at **3×** speed vs `w=0.25`) |

---

## 5. Wave-5 Architectural Hyper-Speedup (Measured & Ported to `CortexCore`)

Cumulative Wave-5A + Wave-5B architectural speedups proven on production `cortex-rs` (9800X3D AVX-512 + RTX 5070 Ti CUDA 13.4, multi-scale `16..70` maps) and ported as reusable domain-agnostic primitives into `CortexCore`.

### 5.1 Core Engineering Rules & Ported Primitives

| Rule / Pattern | `CortexCore` Primitive | Verified Evidence & Mechanism |
|---|---|---|
| **Zero-Alloc Hot Loop + Counting `GlobalAlloc` Gate** *(Aegis `rust-perf.md` / CodeDungeon)* | `BeamScratch<E>`, `BeamSearch::search_into`, `Env::legal_actions_into`, `zero_alloc_hot_search.rs` | `#[repr(u8)]` hot enums, explicit `Clone::clone_from` (critical trap: `#[derive(Clone)]` does **not** reuse `Vec` capacity!), TLS/caller scratch state recycle pool, `select_nth_unstable_by` partial top-K pruning, and reusable open-addressed `u64` hash dedup (replaces per-depth `HashMap`). Enforced by a counting `GlobalAlloc` test asserting **0 heap allocations** over 200 steady-state hot iterations. |
| **Shared Bounded Lazy 2-Bit Atomic Memo** | `cortex_env::{AtomicBitMemo, BoundedMemoCache}` | Replaces eager `O(n²)` static precomputation with lazy 2-bit-per-entry `(known, value)` `Box<[AtomicU64]>` (`Relaxed` load / monotonic `fetch_or`, local dirty-corridor bypass on dynamic mutation) shared across threads/clones via `Arc` inside a bounded FIFO cache (`<= 32` maps). Works on arbitrary map sizes with **0 mismatches on >1M checks**. |
| **Per-Actor/Entity Legal-Action Reuse** | `Env::legal_actions_into` + domain span reuse pattern | Cache unmodified actor/entity legal action spans across beam expansion steps and recompute only mutated actors/affected footprints (`0` mismatches across 104 rollouts, **+38%** extra search throughput). |
| **`HybridEvaluator(w == 0.0)` Leaf-Eval Skip** | `cortex_search::HybridEvaluator` | When `nn_val_weight <= 0.0`, skip `neural.eval_state` / `neural.eval_states_batch` completely and call heuristic value directly while keeping 100% `NN_pri` (**3.10×** beam rollout speedup). Verified by call-counting unit test (`0` neural eval calls). |
| **Zen-5 Exact-`f32` SIMD Micro-Kernels** | `cortex_nn::simd` (`gemv_pad16`, `layer_norm_gelu_pool_inplace`, `film_apply`) | 2× K-unrolled AVX-512 `gemv_pad16` (breaks FMA latency chains), fused in-register `layer_norm_gelu_pool_inplace`, and vectorized `film_apply`. **BF16 SIMD caveat**: Zen-5 `avx512bf16` `vdpbf16ps` tested `2.05×` faster in microbench but introduced `0.0125` full-network output drift — reverted; keep exact `f32` on CPU (`< 1e-4` vs scalar). |
| **Zero-Clone Burn Tensors + Cached Constants + Monotonic Bucketing** | `hl_bin_centers_tensor`, `compute_ranking_loss_with_centers`, `ReplayRing::sample_batch_monotonic`, `cubecl.toml` | Pass owned `Vec<f32>` directly into `TensorData::new` (zero `.clone()`), cache `[1, value_bins]` bin centers once per device, ratchet entity bucket `max_n` monotonically to eliminate CubeCL kernel thrashing, and enable `[compilation] cache = "global"` in `cubecl.toml` + `codegen-units = 1`, `lto = "thin"` + `mimalloc` for production binaries. |
| **Background CPU Batch Prefetcher** | `cortex_train::BatchPrefetcher` (`DEFAULT_PREFETCH_DEPTH = 2`) | Scoped producer thread (`std::thread::scope` + `sync_channel(2)`) packs batch `k + 1` on CPU while GPU runs forward/backward step `k` (zero-thread fast-path for `steps <= 1`). |
| **Selective Critical-State Reanalyse + Replay-Ratio Control** | `cortex_search::{ReanalyseConfig, ReanalyseCollector, prior_top2_prob_gap}`, `cortex_train::ReplayRatioConfig` | Run fast prior-only rollouts while tracking top-2 prior ambiguity (`gap <= prior_margin`), domain urgency, and pre-failure/pre-death rolling windows (`mark_failure_event`), then run deep `BeamSearch` only on the top-`budget` (e.g. `3`) critical states per episode. Pair with deterministic `keep_fast_step_hash` (`fast_sample_rate`) and `eval_every` cadence so fast steps never drown policy targets. |
| **Burn 0.21 BF16 Training Caveat** | Default `f32` training in Burn `0.21.0` | Burn `0.21.0` lacks built-in AMP autocast and `f32` master weights for `bf16` AdamW updates (risking small-LR gradient underflow). Keep `f32` as the default training dtype (`B=2048` achieves `51.8k–53.2k s/s` in `f32`, within ~3% of `bf16` `52.3k–55.7k s/s`). |

### 5.2 Wave-5 Before / After Measured Benchmarks

#### CPU Self-Play Rollout Throughput (AMD Ryzen 7 9800X3D Zen-5 AVX-512, multi-scale `16..70` maps)

| Mode | Before (Pre-Wave-5) | After (Wave-5) | Speedup / Notes |
|---|---:|---:|---|
| **Full Beam `4×2`** | `28.30 ep/s` | **`83.25 ep/s`** (warm) / `36.53 ep/s` (cold VisMemo) | **2.94×** warm (`Arc<VisMemo>` + zero-alloc search + actor reuse) |
| **Hybrid `w = 0.0` (`H_val + NN_pri`)** | `28.30 ep/s` | **`87.84 ep/s`** | **3.10×** (skips neural leaf value eval completely) |
| **Playout-Cap `p = 0.15`** | `149.75 ep/s` | **`219.94 ep/s`** | **1.47×** on top of Playout Cap |
| **Selective Reanalyse (`3` critical beams/ep)** | `28.30 ep/s` (full beam) | **`312.57 ep/s`** | **11.0×** vs baseline full beam, **1.42×** vs Playout Cap |
| **Prior-Only Rollout** | `231.95 ep/s` | **`402.33 ep/s`** | **1.73×** (zero-alloc sim + `Arc<VisMemo>` + SIMD) |
| **`CortexCore` `grid_duel` (512 eps, 4 iters)** | `7,855 ep/s` avg (`8,578` peak) | **`11,541 ep/s`** avg (**`13,267`** peak) | **1.47×** avg / **1.55×** peak (`BeamScratch` + open-addressed dedup + fused SIMD + `codegen-units=1`, bit-identical `2743` tr / `834` pairs) |

#### CUDA GPU Training Throughput (NVIDIA RTX 5070 Ti, CUDA 13.4, Burn 0.21.0)

| Batch Size / Dtype | Before | After (Wave-5) | Notes |
|---|---:|---:|---|
| **`B = 512` (`fp32`)** | `14,810 samples/s` | **`21,962 samples/s`** | **1.48×** (`BatchPrefetcher` + zero-clone tensors + cached centers + `cubecl.toml` global cache) |
| **`B = 1024` (`fp32`)** | — | **`29,947–37,570 samples/s`** | Monotonic shape bucketing + `sync_channel(2)` prefetch |
| **`B = 2048` (`fp32`, default)** | — | **`51,817–53,217 samples/s`** | **3.59×** over pre-Wave-5 `B=512` with exact `f32` AdamW |
| **`B = 2048` (`bf16`, experimental)** | — | `52,305–55,665 samples/s` | Not default — Burn 0.21 lacks AMP autocast / `f32` master weights |

#### End-to-End Multi-Scale Campaign Projection (`100,000` battles, maps `16..70`)

- **Pre-Wave-5 baseline**: `~6.5 hours` wall-clock
- **Post-Wave-5 (Selective Reanalyse + `B=2048` CUDA + `BatchPrefetcher` + `--eval-every`)**: **`5.3 minutes`** wall-clock (**~73×** architectural speedup)

### 5.3 Wave-5 98k-Battle CUDA Campaign (`wave5-96k`) & Astra RL Fixes (`b3adf66`)

- **Promoted artifact**: `ppnn-v3-final.bin` (SHA256 `52CF1F1BE115`, `447,746` params, `1,790,996` B), multi-scale `16×16..70×70` TFTV (10 train real maps ×8 D4 + 2 held-out real maps + synthetic).
- **Training setup**: `192 iters × 512 eps` (**`98,304` episodes**), FP32, `B=2048`, `train_steps=48`, `--reanalyse-budget 6`, `--fast-sample-rate 0.25`, `train_beam=6×3`, `hybrid_val_weight=0.10`, `eval_hybrid_val_weight=0.40`, `lr=2e-4`, `teacher_ratio=0.08`, resumed from `6434b4c`.
- **Measured end-to-end throughput** (Ryzen 7 9800X3D + RTX 5070 Ti, CUDA 13.4): **`3.5–4.3 s` per 512-episode iter (`170–224 ep/s` overlapped CPU+GPU)**, `~70–88 ms/step` at `B=2048` FP32.
- **RL bug fixes (Astra `gpt-6.3-astra` review, commit `b3adf66`)**:
  1. **Ranking-target inversion fix**: rank siblings with raw `sib_ev.priority_score(goal, dt)` instead of reconstructing `MultiEval` from compressed `eval_to_hl() * 100` — jumped `corr(H_ps, NN_ps)` **`+0.136 -> +0.387` (pooled `+0.778`)** and `corr(H_val, NN_val)` **`+0.118 -> +0.323` (pooled `+0.685`)**.
  2. **`p_death` target alignment**: played MC `p_death` target now returns `1.0` both pre-death (`<=8` actions / `<=2` turns) and post-death (`>= death_idx`), matching `eval.rs` `any_original_dead => 1.0`.
  3. **Continuous value-observable facing feature**: `EF_SHIELD_ACTIVE = 0.25 + 0.75 * blocked_hostile_frac` removes value-head blindness without changing `ENTITY_FEAT_DIM`.

#### Unbiased Unseen Eval (`n=240` disjoint seeds: `offset=10000` `n=120` + `offset=20000` `n=120`, `beam=8×3`)

| Evaluator | `offset=10000` (`n=120`) | `offset=20000` (`n=120`) | Avg (`n=240`) | Key Breakdown / Δ vs Heuristic |
|---|---:|---:|---:|---|
| **`H_val + H_pri` (upgraded Heuristic)** | `47.3` | `45.9` | **`46.60`** | Baseline |
| **`wave5-96k` `H_val + NN_pri (w=0.0)`** | `48.0` (`small=62.2, large=33.8`) | `51.5` (`small=65.7, large=37.4`) | **`49.75`** | **`+3.15`** pts; `20k`: `win=52.5%, zl=40.8%, evac=92.9%` |
| **`wave5-96k` `Hybrid (w=0.40)`** | `44.9` | `49.5` | **`47.20`** | **`+0.60`** pts (first time `w=0.40` beats Heuristic on unseen seeds); `20k`: `win=49.2%, zl=41.7%, hp=84.0%, evac=93.8%` |

- **Live FFI inference (`real_maps_ffi`, 12 real maps)**: `PPNN-v3 avg=3.49 ms, max=6.12 ms`.

---

## 6. Waves 6–10 Engineering Summary

Architecture, compression, zero-alloc, and DP-proof milestones (verified commits across `CortexCore` and `PhoenixPoint`; no unmeasured runtime claims):

| Wave | Commits | Verified Milestones |
|---|---|---|
| **Wave-6A** | `afe4581` | Packed FP32 `[O/64, K, 64]` AVX-512 GEMM (`CpuV4Net max_diff=2.09e-7`), genuine `4x16` tiled AVX2+FMA GEMM (`max_diff=2.68e-7`), initial `v4_vnni.rs` (`0` allocs). |
| **Wave-6B/C** | `PhoenixPoint` `bbc201b`, `35424c9` | 64-slot pre-extraction `TrunkCache` + `model_gen`, CPU Reanalyse root reuse, split eval (`--full-eval-every 128`), 1-step-lag Async CPU\|\|GPU pipeline, `--rollout-vnni` & `--bench-vnni`. |
| **Wave-7A/B/C** | `14a9870`, `PhoenixPoint` `54e581d`, `c790615` | `Gumbel Sequential Halving + Mctx Completed-Q` (`gumbel.rs`), Variable-`N` Dual-Basis `Smolgen` (`max_diff=1.64e-7`, `0` allocs), training-only `Per-Entity Survival Head` (`0 B / 0 ms` at serving; microbatch grad eq `max_abs_diff=1.196e-6` across `1,572,866` params), fixed-shape `BatchedInferServer` (`infer_server.rs`), KataGo Forced-Move Early-Stop, Stockfish-style incremental `PairCodes` (`1,154` real transitions: `0` mismatches, `79.3%` hit rate, `76.5%` pair cells saved). |
| **Wave-8** | `45e83b3` | Universal `W8/u7` SIMD (`0` diff bit-exact `i32` accumulators & `max_diff==0.0` across `Scalar == Avx2 == AvxVnni == Avx512Vnni`), eliminated duplicate FP32 copy in `CpuV4VnniNet`, native compressed `.cbin` v5 (`192x3`: `W8=1.584 MiB`, `W4Group32=0.901 MiB`, resident `1.87 MB`, `W4_pol_cos=0.9935`), `W8/u7` QAT STE (`max_diff=2.98e-7`, `pol_cos=1.000000`). |
| **Wave-9** | `913848f` | Zero-alloc `ChanceEnv`, `ReversibleEnv`, `BatchTerminalScorer`, flat SoA `MctsArena` + aggregate tail bucket fix (`mcts.rs`), stochastic `GumbelSearch::search_chance`; PoE 4-stage crafting MDP exact DP match (`\|err\| < 1e-5`), `0` steady-state heap allocs across 50 stochastic searches (`search_zero_alloc.rs`). |
| **Wave-10A/B** | `9a01512`, `PhoenixPoint` `ff55ad3` | Hardware-aligned student presets (`160x2` `W4=457 KB`, `128x2` `W4=320 KB`, `96x2` `W4=194 KB`), domain-agnostic `V4Config::for_domain` (PoE craft `291 KB`, `.kkrieger` AST `174 KB`), `distill.rs` (`masked_t2_kl_loss` + CI-gated `ParetoFrontier`), `pp-ffi` native compressed `.cbin` v5 loader (`944 KB` `W4Group32` loaded & decided cleanly), `--qat` & `--export-compressed`. |

### 6.1 Measured Release SIMD & Compressed `.cbin` v5 Benchmarks (Waves 6/8)

Measured with `cargo test --release -p cortex-nn v4_wave6_simd_bench -- --ignored --nocapture` on AMD Zen-5 (`192×3`, `1,572,287` params, `A=16`):

| Entities `N` | Scalar (`µs`) | AVX2 `4×16` (`µs`, vs Scalar) | AVX-512 packed FP32 (`µs`, vs Scalar) | AVX-512 VNNI `W8/u7` (`µs`, vs Scalar / vs AVX-512 FP32) |
|---:|---:|---:|---:|---:|
| **`16`** | `2179.4` | `391.9` (`5.56×`) | `229.0` (`9.52×`) | **`108.1`** (`20.16×` / `2.12×`) |
| **`32`** | `3659.1` | `806.2` (`4.54×`) | `497.6` (`7.35×`) | **`275.3`** (`13.29×` / `1.81×`) |
| **`48`** | `5535.0` | `1286.4` (`4.30×`) | `891.3` (`6.21×`) | **`537.3`** (`10.30×` / `1.66×`) |
| **`64`** | `8107.4` | `2039.3` (`3.98×`) | `1309.7` (`6.19×`) | **`968.8`** (`8.37×` / `1.35×`) |

Trained `192×3` compressed `.cbin` v5 export (generic release compression & calibration):

| Format | Artifact Size (vs FP32) | Resident | Calibration / Throughput Notes |
|---|---:|---:|---|
| **FP32 baseline** | `6,455,112 B` (`1.00×`) | — | Reference checkpoint |
| **`W8/u7` (`.cbin` v5)** | **`1,661,004 B`** (`3.89×`) | `1,867,272 B` | 256-state calibration: `val_MAE=0.00933`, `pol_cos=0.997254`, `q_spearman=0.96775`; `1T=192.5 µs/state (2.06×)`, `16T=23.6 µs/state (2.19×)`, 20-seed paired search `1.68×` wall-clock speedup |
| **`W4Group32` (`.cbin` v5)** | **`944,844 B`** (`6.83×`) | — | PTQ `pol_cos=0.987` (QAT recommended before shipping `W4`) |

---

## 7. Wave 11: Vectorized V4 Attention & Elementwise SIMD Kernels (Measured)

Replaced scalar `self_attend_v4` / `attend_shared_kv_batch` / `silu_inplace` / `dot2_f32` / `rms_norm_inplace` hot paths with 4-query tiled AVX-512 & AVX2 kernels (`pack_kt_vh`, pre-`P×V` probability normalization, exact `exp_neg` underflow `< -88.0 -> 0.0` with `NaN` preservation, release bounds assertions, and zero-key `ctx_batch` clearing).

Measured across 2 runs with `RUSTFLAGS="-C target-cpu=native" cargo test --release -p cortex-nn v4_wave6_simd_bench -- --ignored --nocapture` on AMD Zen-5 (`192×3`, `1,572,287` params, `A=16`):

| Entities `N` | Scalar (`µs`, run1 / run2) | AVX2 `4×16` (`µs`, run1 / run2) | AVX-512 packed FP32 (`µs`, run1 / run2; vs Wave-6/8) | AVX-512 VNNI `W8/u7` (`µs`, run1 / run2; vs Wave-6/8) |
|---:|---:|---:|---:|---:|
| **`16`** | `1445.5` / `1411.0` | `412.5` / `372.5` | `190.7` / `191.1` (`1.20×`) | **`67.1`** / **`72.5`** (`1.55×`) |
| **`32`** | `2961.8` / `3012.5` | `725.1` / `751.6` | `358.0` / `342.4` (`1.42×`) | **`133.4`** / **`133.5`** (`2.06×`) |
| **`48`** | `4912.4` / `4948.8` | `1100.1` / `1124.8` | `543.4` / `579.9` (`1.59×`) | **`207.3`** / **`223.8`** (`2.49×`) |
| **`64`** | `6028.4` / `5904.7` | `1540.2` / `1486.4` | `775.2` / `719.9` (`1.75×`) | **`292.0`** / **`287.9`** (`3.34×`) |


---

## 8. Wave 12 — L1-Fused Norm/SwiGLU→u7 Quantization & VNNI/GEMV Microkernels

Implemented on top of Wave 11 (`14f22b8`) with bit-exact parity (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`, `wave12_w8_u7_edge_shapes_bit_exact`) and zero steady-state allocations (`v4_zero_alloc`):
- **L1-fused row extrema + immediate u7 packing** (`simd.rs`, `v4_vnni.rs`): `rms_norm_row_with_minmax`, `rms_norm_film_row_with_minmax`, and `swiglu_row_with_minmax` (dispatched by `fp32_tier`) emit one L1-hot FP32 row + `(min, max)` directly into `quantize_row_u7_with_extrema` before `qkv`, `gate_up`, and `down`.
- **VNNI GEMM tiling & tail UB fix** (`v4_vnni.rs`): `avx512_vnni::gemm_w8u7_impl` adds 2× K-group unroll with deferred epilogue scale loads plus `2×64` / `4×32` remainders; `avx_vnni` upgraded to `6×16` register tiling; fixed `v_hi > 0` pointer-offset guard in both YMM tails. Software prefetch (`_mm_prefetch`) and `avx2_u7` `5×16` / 2× K-unroll were A/B tested and dropped after regressing on Zen 5.
- **FP32 AVX-512 `n == 1` GEMV fast path** (`simd.rs::avx512::gemm_packed64`): `1×128` two-panel accumulator path (8 ZMMs, shared broadcast) for `film_proj`/`val_fc1`/`val_fc2`.

Same-load A/B release comparison (`v4_wave6_simd_bench`, `-C target-cpu=native`, best-of-3, `192×3`, `A=16`, µs):

| `N` | Wave 11 VNNI (same load) | **Wave 12 VNNI** | Delta | **Wave 12 AVX-512 FP32** | **Wave 12 AVX2** |
|---:|---:|---:|---:|---:|---:|
| **`16`** | `81.7` | **`72.9`** | **`1.12×`** | `199.4` | `378.2` |
| **`32`** | `159.7` | **`146.7`** | **`1.09×`** | `376.3` | `756.9` |
| **`48`** | `251.4` | **`225.6`** | **`1.11×`** | `562.5` | `1178.0` |
| **`64`** | `340.6` | **`316.4`** | **`1.08×`** | `779.7` | `1551.9` |

---

## 9. Wave 13 — Burn 0.21 CUDA Split-K PairBias, Tactical LUT, QAT/EMA Graph Fixes & Multi-Batch `InferServer`

Implemented in `v4_burn.rs`, `infer_server.rs`, and verified on AMD Zen-5 + NVIDIA RTX 5070 Ti (CUDA 13.4, Burn 0.21.0):
- **Constant `[2304, 32]` tactical LUT + 3D Split-K broadcast matmul** (`v4_burn.rs::gather_pair_biases`): replaced 20-op div/mul/equal/cat indicator unpack with 1 untracked `select` from device `tactical_pair_lut` and replaced 2D `[B*N*N, pb] @ [pb, pad_cols]` (single-CTA huge-`K` backward bottleneck) with 3D Split-K broadcast `[g, bnn/g, pb] @ [1, pb, pad_cols]` (`choose_split_k_groups` caps `g <= 256` dividing `b` with `bnn / g >= 2`, falling back to 2D on `n == 1`; avoids `g=512` Smolgen `pad=48` cliff). Verified nonuniform-weight gradients `< 1e-4` (NdArray) / `< 1e-3` (CUDA) vs 2D reference across static, Smolgen, `N=1`, and non-tactical branches.
- **Burn 0.21 Autodiff & host-sync fixes** (`v4_burn.rs`):
  - QAT STE (`fake_quant_act_u7`, `fake_quant_weight_i8`) and `masked_t2_kl_loss` switched from `.detach()` (which preserves `require_grad = true` in Burn 0.21!) to `.set_require_grad(false)` on non-differentiated branches while keeping exact live STE `x + (x_fq - x_off)`.
  - `V4GpuEma::update` strips autodiff tracking via `.set_require_grad(false)` on both EMA and online params (preserves `ParamId`s, warmup, Smolgen, survival; eliminates cross-step autodiff graph accumulation).
  - `flatten_weights_into` batches all GPU→CPU weight downloads into one `Transaction::default().register(...).execute()` (`1.19–1.39 ms` for `1.57M` FP32 params on RTX 5070 Ti, bit-exact `.cbin` order).
- **Multi-batch `BatchedInferServer` & `DispatchKey` consistency** (`infer_server.rs`): added opt-in sorted batch tiers (`start_multi_batch*`, e.g. `[8, 32, 128, 256]` lifting synthetic mixed-wave fill `29.1% -> 70.3%`), aligned queue-overflow `LoadBalancer::record_gpu_fallback` keys to padded `(op_kind, tier_b, bucket_n, 0)` matching GPU timing keys, and hardened timing tests with barriers & Windows-safe deadline margins.

Synchronized (`B::sync(&device)` before/after, grads consumed) RTX 5070 Ti CUDA 13.4 release measurements (`wave13_cuda_v4_benchmark`, `192×3`, `B=512, A=32`):

| Config (`192×3`, `B=512`) | `gather_pair_biases` fwd+bwd (`old2d -> lut2d -> Split-K g=256`) | Full `V4Model` fwd+bwd step (`old -> new`) | Notes |
|---|---:|---:|---|
| **`static`, `N=32`** (`27%` bg GPU) | `20.73 -> 17.45 ->` **`3.04 ms`** (`6.82×`) | `58.50 ->` **`41.24 ms`** (`12,414 s/s`, **`1.42×`**) | `flatten_weights_into(Transaction)`: `1.39 ms` |
| **`static`, `N=64`** (`27%` bg GPU) | `81.40 -> 69.97 ->` **`7.70 ms`** (`10.57×`) | `133.69 ->` **`70.65 ms`** (`7,247 s/s`, **`1.89×`**) | `sk128/256/512`: `7.67 / 7.70 / 7.63 ms` |
| **`smolgen`, `N=32`** (`27%` bg GPU) | `22.51 -> 20.81 ->` **`4.75 ms`** (`4.74×`; `sk128=4.45 ms`) | `184.49 ->` **`153.96 ms`** (`1.20×` @ `g=512`; **`1.36×`** @ `g=256`) | `sk512=16.14 ms` cliff motivated `MAX_G=256` cap |
| **`static`, `N=32 / 64`** (`96%` PoE2 load, `MAX_G=256`) | `81.80 -> 7.38 ms` (**`11.09×`**) / `253.90 -> 22.38 ms` (**`11.35×`**) | `206.81 -> 174.09 ms` (**`1.19×`**) / `498.40 -> 269.38 ms` (**`1.85×`**) | `smolgen N=32/64` gather: `3.94×` / `3.17×` (`9.8 GiB` free VRAM; `smolgen N=64` full step WDDM-spilled under PoE2) |


---

## 10. Wave 14 — Search, Evaluator & Replay/Pipeline Zero-Alloc & Hot-Path Optimizations

Implemented across `cortex-env`, `cortex-search`, and `cortex-train` with bit-exact parity (`select_beam_partitioned_matches_reference_across_all_edge_cases`, `wave14_mcts_exact_backup_and_cached_puct_bit_exact_parity`, `gumbel_search_into_matches_reference_bit_for_bit`, `replay_into_bitwise_rng_tensor_parity_and_rolling_window`, `chance_dp_proof`) and verified **0 steady-state heap allocations** (`search_zero_alloc`, `zero_alloc_hot_search`, `replay_zero_alloc`):
- **Shared-goal batching & pre-encode trunk cache** (`cortex-env/src/lib.rs`, `evaluators.rs`): added `Evaluator::eval_states_shared_goal` (eliminating per-child `goal.clone()` in `BeamSearch` and `MctsArena`), `FeatureEncoder::preencode_goal_hash` checked before `encode_state` in `CpuNetEvaluator::ensure_trunk` (keyed by unique monotonic `eval_id` + `net_ptr` + `state_hash` + `goal_hash`, preserving `tls.goal` for `prior_actions`), and fixed `HybridEvaluator::eval_states_batch`/`eval_states_shared_goal` to batch into reusable TLS-detached buffers while always routing terminal rows to `heuristic` even at `w == 1.0`.
- **Beam final-depth fast path & partitioned safety selection** (`beam.rs`): `run_beam_pass` skips hashing, candidate construction, terminal carry clones, and final selection at `d + 1 == depth` (preserving `depth <= 1` siblings & adaptive deepening); `select_beam_with_safety_in_place` partitions safety items first and uses `select_nth_unstable_by` on both reserved safety and suffix slices.
- **Single-pass MCTS exact backup & PUCT selection** (`mcts.rs`): cached `ChanceNodeSlot::inv_mass` for 1-pass exact `recompute_chance_q` and cached `DecisionSlot::{min_q, max_q, child_visits}` during backup for single-pass `select_puct_edge` (exact bit-identical fingerprints & SSP DP convergence).
- **Zero-alloc Gumbel Sequential Halving** (`gumbel.rs`): added `GumbelScratch`, `GumbelSearch::search_into`, and `GumbelSearch::search_chance_with_scratch` reusing all working/output `Vec`s, caching latest `completed_q`/`v_mix`/`sigma`, and skipping the redundant final survivor sort.
- **Zero-alloc Replay sampling, rolling-window bucketing & consuming pipeline** (`replay.rs`, `pipeline.rs`, `examples/grid_duel.rs`): added `ReplayScratch` + `sample_batch_with_min_n_into` (for both `ReplayRing` and `SiblingPairReplay`), opt-in 64-batch rolling-window `sample_batch_monotonic_window[_into]`, consuming `run_iteration_consuming` / `ingest_batch_drain` (zero transition/pair clones), and fixed `GridDuel::state_hash` to include `heals << 56`.

Release benchmarks (`RUSTFLAGS="-C target-cpu=native"`, AMD Zen-5):

| Benchmark | Before (baseline) | **Wave 14** | Speedup / Notes |
|---|---:|---:|---|
| **`ReplayRing::sample_batch_with_min_n_into`** (`B=256, N=32, ed=32`) | `222.04–237.00 µs` | **`39.18–39.67 µs`** | **`5.67–5.97×`** (`0` steady-state allocs) |
| **`GumbelSearch::search_into`** (`K=32, m=16, B=48`) | `3558.7–4401.9 ns` | **`2635.8–3390.3 ns`** | **`1.30–1.35×`** (`0` steady-state allocs, bit-exact) |
| **`StochasticMcts` exact backup** (`512 sims, 16A×8O`, best / med of 3) | `151.67 / 195.38 µs` | **`136.72 / 166.03 µs`** | **`1.11×` best / `1.18×` med** (bit-exact fp) |
| **`StochasticMcts` Craft SSP** (`600 sims`, best / med of 3) | `34.72 / 40.93 µs` | **`30.06 / 36.95 µs`** | **`1.16×` best / `1.11×` med** (`-14.000000` exact) |
| **`examples/grid_duel`** (`512 ep`, 3 runs, consuming + `heals<<56` fix) | `10526 / 11303 / 11988 ep/s` (`replay=2743`) | `9116 / 9772 / 11062 ep/s` (iter peak `13006 ep/s`, `replay=2758`) | `CpuNet` trunk-dominated; `heals<<56` fixes hash collisions (+15 transitions), zero-clone ingest |

---

## 11. Wave 15A — Multi-State Batched CPU V4 Inference (`CpuV4Net` & `CpuV4VnniNet`)

Implemented zero-alloc multi-state batched inference (`V4StateRef`, `CpuV4BatchScratch`, `CpuV4VnniBatchScratch`, `forward_trunk_batch`, `eval_batch`) concatenating `B` independent states' token rows (`M = Σ N_i`, supporting mixed `N_i`) across all heavy weight matrices (`enc_w`, `qkv_w`, `o_w`, `gate_up_w`, `down_w`, `film_proj`, `val_fc1`, `val_fc2`) with per-state FiLM/Smolgen/PairBias/`self_attend_v4`, internal L2 chunking (`M <= 128` for both FP32 & VNNI), Wave 12 L1-fused row-local `u7` quantization, and token-0 fused final RMSNorm in `eval_batch`:
- **Parity**: `wave15_batch_eval_and_trunk_parity` verifies `B = 0, 1, 3, 4, 8, 13`, mixed `N_i`, internal chunking (`max_batch=4`), static & Smolgen, with/without FiLM — `< 1e-5` on `CpuV4Net` across all `SimdTier`s and **bit-exact (`0` ULP)** on `CpuV4VnniNet` vs single-state across all `VnniBackend`s.
- **Zero-alloc**: `cpu_v4_and_vnni_batch_eval_zero_heap_allocations` proves **0 heap allocations** for warmed `eval_batch` (including chunked `B=10 > max_batch=4`) and `forward_trunk_batch` across static & Smolgen.
- **Chunk-cap sweep (`B=16`, 9800X3D 1 MB L2)**: `M <= 128` selected as default for both FP32 and VNNI (keeps `qkv` + `gate_up` + weight panel L2-hot, divides `N=16`/`N=32` evenly, avoids `M=512` L2 spills).

Release benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave15_batch_bench`, 2 runs, `192×3`, min-of-5 rounds, µs/state):

| Config (`192×3`, µs/state) | Single-loop (r1 / r2) | `B=1` (r1 / r2) | `B=2` (r1 / r2) | `B=4` (r1 / r2) | `B=8` (r1 / r2) | `B=16` (r1 / r2) | Best Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`N=16` `AVX512_packed`** | `177.37 / 180.05` | `165.66 / 173.23` | `168.13 / 165.15` | `157.88 / 167.55` | `159.58 / 166.05` | **`156.43 / 161.77`** | **`1.11–1.13×`** |
| **`N=16` `AVX512_VNNI`** | `62.72 / 62.50` | `61.77 / 64.96` | `60.29 / 61.23` | `59.22 / 60.40` | `57.19 / 60.38` | **`56.87 / 57.44`** | **`1.09–1.10×`** |
| **`N=32` `AVX512_packed`** | `339.64 / 331.96` | `337.59 / 342.51` | `333.05 / 323.89` | **`324.72 / 322.40`** | `332.91 / 331.40` | `325.38 / 332.08` | **`1.03–1.05×`** |
| **`N=32` `AVX512_VNNI`** | `131.06 / 137.43` | `129.84 / 132.01` | `129.62 / 132.42` | **`122.62 / 125.20`** | `124.29 / 124.30` | `128.22 / 125.31` | **`1.07–1.11×`** |

---

## 12. Wave 15B — Algebraic Smolgen GPU Factorization (`v4_burn.rs`)

Eliminated Smolgen's `[L, B, H, N, N]` dual-table materialization, 5D non-aligned slicing (`zeros` + `slice_assign` backward), and `N×N` `sum_dim` gate backward reductions via the exact algebraic identity `g1 * (I @ W1_l) + g2 * (I @ W2_l) == I @ (g1 * W1_l + g2 * W2_l)`:
- **Factorized path** (`forward_trunk_smolgen_factorized` / `smolgen_pair_bias_factorized`): computes the untracked `[B, N*N, pb]` 0/1 indicator once (preserving tactical LUT / generic one-hot clamping & special bit), blends per-layer `[1, H, pb]` basis weights with `[B, H, 1]` gates in bucket space (`384 KB` instead of `12.6 MB`), and executes one unpadded batched GEMM `[B, N*N, pb] @ [B, pb, H]` (`swap_dims(1, 2).reshape([B, H, N, N])`), with singleton guards for `N == 1`, `H == 1`, and `pb == 1`. Static (`has_smolgen == false`) remains untouched on Wave 13 Split-K.
- **Unpadded vs 16-padded A/B** (`B=512`, `192×3`, 3-layer Smolgen fwd+bwd microbench on RTX 5070 Ti): unpadded `H=6` (`10.38 ms` at `N=32`, `25.52 ms` at `N=64`) beat `h_pad=16` (`23.98 ms` / `36.65 ms`, **`2.31×`** at `N=32`, **`1.44×`** at `N=64`) by eliminating 3× per-layer `zeros` + `slice_assign` backward buffers (`~384 MB` saved at `N=64`).
- **Parity**: `wave15b_smolgen_factorized_parity_ndarray` (`< 1e-4`) and `wave15b_smolgen_factorized_parity_cuda` (`< 1e-3`) verify isolated (strictly non-zero grads even at `N=1`) and full-trunk forward + backward gradients (`pair_table`, `pair_table_dyn`, `smolgen_w`, `smolgen_b`, `enc_linear`, `x`) plus `CpuV4Net` parity and exact `.cbin` weight layout across static, tactical Smolgen (`H=6`), generic Smolgen (`H=4`), and singleton-head Smolgen (`H=1`) for `N=1` and `N=16`.

Synchronized (`B::sync` before/after, grads consumed) RTX 5070 Ti CUDA 13.4 release measurements (`wave13_cuda_v4_benchmark`, `192×3`, `B=512, A=32`, `78–89%` concurrent background GPU load):

| Config (`192×3`, `B=512, A=32`) | `static` (Wave 13 Split-K) | **`smolgen` Wave 15B** | Wave 13 5D `smolgen` | VRAM / Behavior |
|---|---:|---:|---:|---|
| **`N=32` full step** (`86%` bg load) | `149.04 ms` (`3435 s/s`) | **`150.69 ms`** (`3398 s/s`, **`+1.1%`** vs static) | `154.60–170.46 ms` (Wave 13 idle: `153.96–184.49 ms`, `+273%` vs static `41.24 ms`) | `11857 MiB` vs `11889 MiB` (`+1.65 ms` over static) |
| **`N=64` full step** (clean process, `71–97%` bg) | `202.91 ms` (`2523 s/s`, `11472 MiB`) | **`202.89 ms`** (`2523 s/s`, **`1.00×`** of static) | **`1710.12 ms`** under `8.43 GiB` free VRAM (WDDM spill, **`8.43×`** slower) | **`11597 MiB` (`+125 MiB` vs static, ZERO WDDM spill)** |
| **`N=64` full step** (`wave13_cuda_v4_benchmark`, `86%` bg) | `242.72 ms` (`11441 MiB`) | **`230.13 ms`** (`2225 s/s`, **`12180 MiB`**, `3816 MiB` free) | **`15947 MiB`** (`49 MiB` free — **`+3.77 GiB`** over Wave 15B; evicts bg app / spills WDDM) | **Saves `3.77 GiB` VRAM** at `N=64`; eliminates WDDM thrash |

---

## 13. Wave 16 — Zen-5 AVX-512 Register-Resident Softmax, Gather PairBias, 4× Unrolled Elementwise & `6×64` GEMMs

Driven by the `5f8d9d5` stage profile (`N=64` VNNI `305 µs`: `self_attend_v4` `26.6%`, `W8/u7` GEMMs `49–59%`, `swiglu+u7` `8.9%`, `norm+u7` `5.4%`), every microkernel sub-optimization was A/B benchmarked on AMD Ryzen 7 9800X3D (`RUSTFLAGS="-C target-cpu=native"`), keeping only measured wins:
- **Kept — Register-resident Softmax (`n_k <= 64`) + Hardware AVX-512 Gather PairBias** (`simd.rs::avx512`):
  - `attend_head_core_reg<BIAS_MODE, N_CHUNKS>` (`N_CHUNKS in 1..=4`) computes `Q@K^T`, bias/mask, row max, `exp_neg_zmm` (preserving exact `< -88.0 -> 0.0` underflow & `NaN`), sum, and pre-`P@V` normalization in ZMM registers, storing normalized `P` once (eliminates 2 full scratch round-trips; also accelerates `attend_shared_kv_batch`).
  - `load_bias_16` uses `_mm512_min_epu32` unsigned clamp + `_mm512_i32gather_ps` / `_mm512_mask_i32gather_ps` (+ FMA for Smolgen, zero stack bounce).
  - Isolated paired A/B (`192×3`, 6 heads × 32, min(med) of 15 rounds): static `N=16/32/48/64` `1.92/6.57/13.22/23.61 ->` **`1.79/5.91/11.40/19.88 µs`** (`-6.8%` to `-15.8%`, `-22.7%` med at `N=64`); Smolgen `2.59/9.18/19.36/34.28 ->` **`2.22/7.18/14.34/26.53 µs`** (`-14.3%` to `-25.9%`).
- **Dropped — `16×16` AVX-512 `pack_kt_vh` transpose**: A/B regressed slightly vs zero-spill `8×8` AVX2 transpose (`1.83/5.94/11.46/19.87` vs `1.79/5.91/11.40/19.88 µs` static) due to ZMM register pressure; kept clean `8×8` transpose.
- **Kept — 4× Unrolled `swiglu` (`silu_zmm_x2` × 2), `rms_norm[_film]`, and `u7` Quantization** (`simd.rs`, `v4_vnni.rs`):
  - `swiglu_row_with_minmax` & `swiglu_into` (`d_ff=512`, `N=64`): `7.24 (7.72) ->` **`5.94 (6.18) µs`** (`-18.0%` min, `-19.9%` med, 100% bit-identical to `swiglu_into`).
  - Shared 4× `sum_sq_zmm` + 4× scale/minmax across all 5 AVX-512 `rms_norm*` entrypoints (and 2× `sum_sq_ymm`/minmax for AVX2): `1.67 (1.68) ->` **`1.39 (1.44) µs`** (`-16.8%`, 100% bit-exact between `*_into` and `*_row_with_minmax`).
  - 4× unrolled `avx512_vnni::quantize_row_u7_known_scale` + 4× min/max scan in `quantize_activations_u7` (`d=512`, `N=64`): `1.25 (1.31) ->` **`1.04 (1.12) µs`** (`-16.8%`, 100% bit-exact across all `VnniBackend`s).
- **Kept — `6×64` AVX-512 VNNI & FP32 Packed GEMMs** (`v4_vnni.rs`, `simd.rs`):
  - `6×64` (`24` ZMM accumulators + `4` weight + `1` broadcast = `29` ZMMs, `0` spills, `33%` fewer weight loads) + `4×64`/`2×64`/`1×64` row tails:
    - FP32 `gemm_packed64` (`4` trunk shapes): wins across all `N=16/32/48/64/128` (`-3.3%` to `-6.4%` 1T; `34.24 -> 28.45 µs/layer` **`-16.9%`** at 16T `N=64`; note `2×64` tail was essential to prevent `N=32`/`128` mod-6 regression).
    - VNNI `gemm_w8u7_impl` (`x`-outer K1, 29 ZMMs): beats `4×64_K2` on `N=16/32/48/64` 1T (`-1%` to `-3%`) and 16T `N=64` (`7.11 -> 6.93 µs/layer` clean; `10.20 -> 8.65 µs/layer` under bg load), 100% bit-exact.
- **Verification**: `$env:RUSTFLAGS="-D warnings"; cargo test --workspace --all-targets` (0 warnings, all tests incl. new `wave16_cpu_microkernel_edge_parity` + 6 `v4_zero_alloc` = `0` allocs) and `cargo test -p cortex-nn --features burn-ndarray` (30 + 6 pass).

Release end-to-end benchmarks (`RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 9800X3D Zen-5, `192×3, A=16`, best of 3 runs for `v4_wave6_simd_bench` and best of 3 runs for `v4_wave15_batch_bench`):

| Benchmark (`192×3`) | `5f8d9d5` Baseline (idle / same-load) | **Wave 16** | Speedup vs idle / same-load |
|---|---:|---:|---:|
| **`v4_wave6_simd_bench` `N=16` VNNI / FP32** | `67.5 / 196.2 µs` (`78.4 / 208.9`) | **`64.4 / 181.2 µs`** | **`-4.6% / -7.6%`** (`-17.9% / -13.3%`) |
| **`v4_wave6_simd_bench` `N=32` VNNI / FP32** | `144.5 / 363.5 µs` (`166.8 / 399.4`) | **`127.6 / 348.3 µs`** | **`-11.7% / -4.2%`** (`-23.5% / -12.8%`) |
| **`v4_wave6_simd_bench` `N=48` VNNI / FP32** | `224.8 / 561.8 µs` (`279.5 / 620.8`) | **`209.6 / 510.8 µs`** | **`-6.8% / -9.1%`** (`-25.0% / -17.7%`) |
| **`v4_wave6_simd_bench` `N=64` VNNI / FP32** | `308.7 / 779.1 µs` (`327.8 / 818.3`) | **`280.0 / 702.2 µs`** | **`-9.3% / -9.9%`** (`-14.6% / -14.2%`) |
| **`v4_wave15_batch_bench` `N=16` VNNI single / best batch** | `62.5 / 56.2 µs` (`64.6 / 61.0`) | **`57.6 / 54.4 µs`** (`B=8`: `60.25`) | **`-7.8% / -3.2%`** (`-10.8% / -10.8%`) |
| **`v4_wave15_batch_bench` `N=32` VNNI single / best batch** | `131.1 / 121.0 µs` (`163.1 / 134.8`) | **`133.7 / 122.2 µs`** (`B=4`: `123.79`) | same-load **`-18.1% / -9.3%`** |

---

## 14. Wave 17 — Burn 0.21 CUDA Grouped-3D/2D Linear, Small-Weight-Sliced `qkv`/`gate_up` & Contiguous 3D Attention (`v4_burn.rs`)

Eliminated Burn 0.21's `[B, D_in, D_out]` per-batch `dW` intermediate explosion (`2.53 GiB/step` at `B=512`), `zeros + slice_assign` activation-slice backward overhead on `qkv`/`gate_up`, and `HighlyPermuted` 4D attention layouts while keeping 100% `.cbin` weight layout, single `Param` weights, `V4GpuEma`, and QAT STE compatibility:
- **A/B 1 — Grouped-3D (`G <= 32`, `>= 256` rows/group) + 2D fallback (`choose_linear_groups`)**:
  - Pure 2D flattening (`G=1`) sped up `N=16` (`31.84 -> 18.43 ms`) and `N=32` (`35.67 -> 29.69 ms`), **but regressed at `N=64`** (`63.57 -> 65.36 ms` FP32; `75.97 -> 79.92 ms` QAT) because huge-K 2D `dW = [192, 32768] @ [32768, 192]` starved RTX 5070 Ti's 70 SMs (~9 CTAs).
  - Grouping `m = B * seq` into `g <= 32` (`m / g >= 256`, falling back to pure 2D `g = 1` on small batches) cuts per-batch `dW` temp buffers **16×** (`512 -> 32`) while launching `>= 288` CTAs. `G=4` (`440 ms` cliff at Smolgen `N=64`) and `G=64` (`221 ms` cliff at Smolgen `N=16`) were dropped; `G=32` beat `G=8`/`G=16` on 9/12 cases with zero cliffs. Applied to all 3D linears (`enc_linear`, `qkv`, `o_proj`, `gate_up`, `down`, `actor_proj`, `target_proj`, `act_proj`, `pol_k`, `pol_v`, `pol_o`, `pol_fc1`, `pol_fc2`, `survival_head`), with `linear_multi_3d` sharing one grouped/QAT-quantized `tokens` view across `[actor_proj, target_proj, pol_k, pol_v]`.
- **A/B 2 — Small-Weight-Slice `qkv` & `gate_up` (`linear_split_3d`)**:
  - Slices tiny `qkv.weight` (`[D, 3*D]`, `442 KB`) and `gate_up.weight` (`[D, 2*D_ff]`, `786 KB`) once (after single shared `fake_quant_weight_i8` / `fake_quant_act_u7` in QAT) instead of slicing huge `[B, N, 3*D]` / `[B, N, 2*D_ff]` activations.
  - On `G=1` flat 2D, weight-slicing regressed slightly due to SM starvation; paired with `G=16/32`, `WBoth` beat `Packed` (`-9.4%` to `-12.0%` at `N=32/64`), `WQkv`-only, and `WGu`-only across the matrix.
- **A/B 3 — Contiguous 3D Attention Head Layout (`reshape([B*H, N, hd])`)**:
  - Collapsing `[B, H, N, hd]` after `swap_dims(1, 2)` into contiguous `[B*H, N, hd]` (with standard 2D `swap_dims(1, 2)` on `k_t`) for both trunk self-attention and policy cross-attention beat 4D permuted attention across the sweep (`-10.5%` to `-13.5%` at `N=16`, `-2.0%` to `-4.1%` at `N=32/64`).
- **Parity**: `wave17_ndarray_parity_and_qat_grads` verifies **bit-exact `0.00e0` forward** and `<= 2.09e-7` gradient diff (`< 1e-4`) across all 8 `(G=2 compact / G=1 tact192 × static / Smolgen × FP32 / QAT)` cases + isolated QAT ops. `wave17_cuda_parity_and_qat_grads` verifies `< 1e-3` FP32 fwd & `<= 5.80e-4` grad diff, strict `< 1e-3` isolated CUDA QAT STE (`fwd <= 4.76e-4`, `gx <= 4.36e-5`, `gw <= 6.76e-5`), and `cos > 0.998` multi-layer CUDA QAT (TF32 `.round()` boundary tolerance).

Synchronized (`B::sync` before/after, grads consumed) RTX 5070 Ti CUDA 13.4 release measurements (`wave17_cuda_v4_benchmark`, `192×3, B=512, A=16`):

| Mode (`192×3, B=512, A=16`) | `N=16` Legacy3D -> **Wave 17** | `N=32` Legacy3D -> **Wave 17** | `N=64` Legacy3D -> **Wave 17** | Peak VRAM Delta (Clean Process) |
|---|---:|---:|---:|---|
| **`static` FP32** | `32.03 ->` **`15.60 ms`** (`32,826 s/s`, **`2.05×`**) | `36.90 ->` **`22.66 ms`** (`22,594 s/s`, **`1.63×`**) | `65.10 ->` **`49.04 ms`** (`10,440 s/s`, **`1.33×`**) | `N=16`: `+2361 -> +1288 MiB` (**`-1.05 GiB`**) |
| **`smolgen` FP32** | `33.61 ->` **`17.06 ms`** (`30,012 s/s`, **`1.97×`**) | `36.04 ->` **`22.79 ms`** (`22,462 s/s`, **`1.58×`**) | `68.75 ->` **`45.03 ms`** (`11,369 s/s`, **`1.53×`**) | Clean `N=64`: `61.71 -> 45.66 ms` (`11,214 s/s`, **`1.35×`**) |
| **`static` QAT** | `36.30 ->` **`19.65 ms`** (`26,061 s/s`, **`1.85×`**) | `42.45 ->` **`28.81 ms`** (`17,773 s/s`, **`1.47×`**) | `73.88 ->` **`59.48 ms`** (`8,608 s/s`, **`1.24×`**) | `N=64` QAT: `+6747 -> +5034 MiB` (**`-1.67 GiB`**) |
| **`smolgen` QAT** | `38.92 ->` **`24.83 ms`** (`20,619 s/s`, **`1.57×`**) | `47.13 ->` **`30.20 ms`** (`16,955 s/s`, **`1.56×`**) | `72.08 ->` **`55.78 ms`** (`9,179 s/s`, **`1.29×`**) | Full-suite peak: `+6939 -> +5034 MiB` (**`-1.86 GiB`**) |

---

## 15. Wave 21 — LanguagePRO Rust Performance Pass (Batched SIMD Dispatch, Leaf Inlining, SoA Trunk Cache, Zero-Alloc FFI & Lock-Free `InferServer`)

Applied the LanguagePRO Rust performance rulebook (`R-C10`, `R-L03`, `R-C03`, `R-C05`, `R-A01`, `R-A02`, `R-C01`, `R-C11`, `R-T02`, `R-L07`, `R-A11`, `R-I01`, `R-I04`, `R-B05`) across `cortex-nn`, `cortex-search`, `cortex-train`, and `cortex-env` (zero edits to `v4_burn.rs` or `crates/cortex-nn/Cargo.toml`):
- **Single-dispatch batched SIMD + `#[inline(always)]` leaf helpers (`simd.rs`, `v4_vnni.rs`, `v4_cpu.rs`)**:
  - Hoisted `for i in 0..n` / `0..chunk_m` loops inside single-dispatch `#[target_feature]` kernels for `rms_norm_batch_into`, `rms_norm_batch_inplace`, `rms_norm_film_batch_into`, `swiglu_batch_into`, `dot2_batch_bias`, and fused `(fp32_tier, vnni_backend)` `rms_norm_batch_u7` / `rms_norm_film_batch_u7` / `swiglu_batch_u7` — eliminating per-row `match tier`/`match backend` and `vzeroupper`/ABI crossings while preserving 100% bit-exact parity across all `VnniBackend`s.
  - Promoted same-feature inner leaf helpers (`gelu_*`, `exp_neg_*`, `silu_*`, `sum_sq_*`, `load_bias_*`, `quantize_row_u7_known_scale_inline`, `store_i32_*`, `store_dequant_*`) from `#[inline]` to `#[inline(always)]` (rustc 1.101).
- **SoA `TrunkSlotKey`, branchless wraps & cold grow paths (`v4_cpu.rs`, `v4_vnni.rs`)**:
  - Split hot cache lookup keys into 32-byte `TrunkSlotKey` (`const { assert!(size_of::<TrunkSlotKey>() <= 32) }`) in parallel `slot_keys: Vec<TrunkSlotKey>` on `CpuV4Scratch` (2 keys/cache-line instead of striding ~208 B `TrunkCacheSlot`), replaced `(idx + 1) % len` with branchless wrap, and marked cold `grow_*` capacity paths `#[cold] #[inline(never)]`.
- **Zero-alloc C-ABI `cortex_nn_eval_tensors` (`cpu_net.rs`, `ffi.rs`)**:
  - Added `CpuNet::forward_priors_into`, reused `mask_buf: Vec<f32>` inside `CortexNnHandle`'s `Mutex<FfiScratch>`, and wrote priors directly into `out_priors` (`cortex_nn_eval_tensors_zero_heap_allocations` = 0 allocs; exact parity verified).
- **Search & replay hot loops (`dirty_pair_cache.rs`, `gumbel.rs`, `beam.rs`, `replay.rs`)**:
  - Upfront `&mut pair_codes[..n * n]` + `chunks_exact_mut(n)` in `dirty_pair_cache.rs`; `select_nth_unstable_by` for top-`m` selection in `gumbel.rs` and ungrouped `beam.rs` preserving exact tie-break order; division-free branchless ring wraps in `replay.rs` (`rng.rs` untouched).
- **Lock-free `BatchedInferServer` + zero-alloc TLS reply channel + cache-line padding (`infer_server.rs`)**:
  - Added `#[repr(align(64))] CachePadded<T>` separating server vs worker counters; gave each `InferClient` its own `SyncSender` (removed global `Mutex` on hot `infer()` send, preserving shutdown/overflow/panic fallback via `AtomicBool` + `InferRequest::drop` + `ReplyToken::drop`); reused per-thread `(SyncSender, Receiver)` in TLS (`infer_server_warmed_client_zero_heap_allocations` = 0 allocs) + server `rx.try_recv()` fast path.
  - Dropped `Mutex + Condvar` reusable `ReplySlot` after benchmark showed Windows kernel-wait regression (`811–1575k` vs `2675–3412k req/s` with TLS `sync_channel(1)`).
- **Cold I/O, flat `LoadBalancer`, workspace clippy perf gate (`pipeline.rs`, `gating.rs`, `distill.rs`, `Cargo.toml`)**:
  - Hoisted `act_list` in `pipeline.rs` + flat `Vec<(DispatchKey, BucketStats)>` in `LoadBalancer`; hoisted `String` + `read_line` in `gating.rs`; `writeln!` in `distill.rs`; enabled `[workspace.lints.clippy]` perf lints (`perf`, `or_fun_call`, `needless_collect`, `assigning_clones`, `format_push_string`) and fixed all workspace clippy warnings (`0` warnings under `-D warnings`).

Release end-to-end benchmarks (`RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 9800X3D Zen-5, `192×3, A=16`; best of 3 runs for `v4_wave6_simd_bench` & `InferServer`, best of 2 runs for `v4_wave15_batch_bench`):

| Benchmark | Baseline | **Wave 21** | Delta |
|---|---:|---:|---:|
| **`v4_wave6_simd_bench` `N=16`** (Scalar / AVX2 / FP32 / VNNI) | `1590.8 / 392.2 / 190.6 / 77.0 µs` | **`1448.8 / 377.4 / 182.3 / 69.4 µs`** | **`-8.9% / -3.8% / -4.4% / -9.9%`** |
| **`v4_wave6_simd_bench` `N=32`** (Scalar / AVX2 / FP32 / VNNI) | `3248.0 / 829.2 / 379.2 / 151.0 µs` | **`2875.7 / 757.0 / 362.7 / 139.7 µs`** | **`-11.5% / -8.7% / -4.4% / -7.5%`** |
| **`v4_wave6_simd_bench` `N=48`** (Scalar / AVX2 / FP32 / VNNI) | `5274.8 / 1177.6 / 563.9 / 236.7 µs` | **`4470.1 / 1152.0 / 534.6 / 214.3 µs`** | **`-15.3% / -2.2% / -5.2% / -9.5%`** |
| **`v4_wave6_simd_bench` `N=64`** (Scalar / AVX2 / FP32 / VNNI) | `7235.8 / 1597.4 / 771.4 / 330.2 µs` | **`6401.2 / 1558.7 / 714.9 / 290.8 µs`** | **`-11.5% / -2.4% / -7.3% / -11.9%`** |
| **`v4_wave15_batch_bench` `N=16`** single / `B=8` / `B=16` (VNNI) | `66.80 / 62.65 / 63.32 µs/s` | **`59.31 / 57.09 / 57.30 µs/s`** | **`-11.2% / -8.9% / -9.5%`** |
| **`v4_wave15_batch_bench` `N=32`** single / `B=4` / `B=16` (VNNI) | `136.86 / 131.05 / 133.88 µs/s` | **`121.03 / 118.00 / 117.46 µs/s`** | **`-11.6% / -10.0% / -12.3%`** |
| **`v4_wave19_policy_bench` `N=16 / 32 / 64`** VNNI cold (warm) | `8.24 (4.25) / 15.60 (5.22) / 22.08 (5.80) µs` | **`6.75 (3.43) / 10.77 (3.84) / 18.28 (4.88) µs`** | **`-18.1%..31.0%`** cold (**`-15.9%..26.4%`** warm) |
| **`InferServer` `workers=4 / 8 / 16`** (0 allocs/call) | `2223.0 / 643.9 / 712.3 k req/s` | **`3411.6 / 689.0 / 789.4 k req/s`** | **`1.53× / 1.07× / 1.11×`** |

---

## 16. Wave 22 — Final-Layer GlobalSummary (`H[0]`) Pruning, Residual-Accumulating VNNI GEMM Epilogue & Register-Resident `D=192` RMSNorm→u7

Implemented CPU algorithmic & microkernel acceleration across `simd.rs`, `v4_cpu.rs`, and `v4_vnni.rs` (zero edits to `v4_burn.rs` or `crates/cortex-nn/Cargo.toml`):
- **Kept — Final-layer `GlobalSummary` (`H[0]`) pruning (`v4_cpu.rs`, `v4_vnni.rs`, `simd.rs`)**:
  - Added single-query `simd::self_attend_v4_query0` (AVX-512 4-key `hd=32` horizontal SIMD dot + gather PairBias + direct `P×V`, AVX2, and Scalar; `O(N)` instead of `O(N²)` with zero `K_t`/`V_h` packing, preserving row-0 `pair_codes`, Smolgen gates from pre-layer `H[0]`, `entity_mask`, `< -88.0 -> 0.0` underflow, and `NaN` propagation).
  - In value-only `eval_batch` (and new single-state `eval_value_only`), layers `0..L-1` run full-token while final layer `L-1` compacts token-0 context & residuals into `val_h0_batch` and runs `o_proj`, `norm2(±FiLM)`, `gate_up`, `SwiGLU`, `down`, and `final_norm` on ONLY `chunk_b` rows (`32×` fewer rows at `N=32`, `-24.9%` trunk MACs).
  - In `CpuV4VnniNet`, added column-block range `gemm_w8u7_ob_range` (`ob_start..ob_end`) so final-layer `qkv` computes `K,V` (`d/16..3d/16`) on `chunk_m` rows and `Q` (`0..d/16`) ONLY on `chunk_b` token-0 rows (zero extra weight copies, bit-exact, `-27.7%` total trunk MACs). Full-token `forward_trunk`, `forward_trunk_cached`, and `forward_trunk_batch` remain 100% unchanged for policy head compatibility.
  - Chunk-cap re-sweep confirmed `M <= 128` remains optimal for `eval_batch` (`N=32` VNNI `93.7 µs/s` vs `96.9–135.7 µs/s` at `192–512`).
- **Kept — Residual-accumulating `W8/u7` GEMM epilogue (`const ACCUMULATE_RESIDUAL: bool`, `v4_vnni.rs`)**:
  - Added compile-time `ACCUMULATE_RESIDUAL` to `gemm_w8u7_impl` / `store_dequant_16` / `store_dequant_8` across all 4 `VnniBackend`s (`gemm_w8u7_add_residual`), writing `out[i] += dequant(acc) (+ bias)` straight into `h_buf` for `o_proj` and `down` (all layers, single & batch) and `v4.q_act` for `pol_o` — eliminating temporary buffer writes + `add_inplace` reads (`96 KiB/layer` saved at `N=32, D=192`) while staying 100% bit-exact (`0` ULP) across all backends and vs separate `gemm + add`.
- **Kept — Register-resident `D == 192` (`12 ZMMs`) AVX-512 `RMSNorm(±FiLM) -> u7` (`v4_vnni.rs`)**:
  - In `fused_u7_batch::avx512_vnni_rms_norm[_film]` when `d == 192`, loads all 192 floats once into 12 ZMM registers (`x0..x11`), preserves exact 4-accumulator `sum_sq_zmm` reduction order, scales by `inv_rms * gamma` (±FiLM), tracks exact `(min, max)` + NaN mask, and stores `u7` straight from ZMMs with zero `H` reread and zero `row_buf` L1 round-trip (100% bit-exact across `Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`, verified on normal/constant/`±0.0`/`NaN`/`±Inf`/subnormal/`±1e38` rows).
- **Dropped — FFN row-blocking (`gate_up -> SwiGLU -> u7`, Astra #4)**:
  - Interleaved A/B microbench (`M = 16/32/48/64/128`, `d=192, d_ff=512`, min-of-9 rounds on Zen-5 1 MB L2): unblocked `11.10 / 22.18 / 33.11 / 47.91 / 88.62 µs` beat `tile=6` (`+0.6% / +4.1% / +21.9% / -1.7% / +7.5%`), `tile=12` (`+0.9% / +1.7% / +1.8% / -4.5% / +7.4%`), and `tile=24` (`-0.9% / +2.3% / +0.8% / -2.3% / +0.4%`) because `[M, 1024]` already fits in Zen-5's 1 MB private L2 while re-reading `192 KiB` `gate_up` weights per tile increases L2 traffic. Dropped cleanly.
- **Verification**: `$env:RUSTFLAGS="-D warnings"; cargo test --workspace --all-targets` (0 warnings, all pass incl. `wave22_query0_attention_parity_and_edge_cases`, `wave22_accumulate_residual_and_d192_rmsnorm_bit_exact`, `wave22_single_layer_and_value_only_parity`), `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo test -p cortex-nn --features burn-ndarray` (36 + 8 pass), and `--release` `v4_zero_alloc` (8/8 pass, `0` allocs incl. `eval_value_only` & `eval_batch`).

Release end-to-end benchmarks (`RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 9800X3D Zen-5, `192×3`; note concurrent background `pp-train` CPU rollout bursts occurred intermittently during `v4_wave6_simd_bench` / `16T` runs; best clean windows reported):

| Benchmark (`192×3`) | `eb38ec0` Wave 21 Idle Baseline (same-load bg) | **Wave 22** | Delta vs Wave 21 Idle (vs same-load) |
|---|---:|---:|---:|
| **`v4_wave15_batch_bench` `N=16` VNNI `B=1 / B=8 / B=16`** | `59.31 (s) / 57.09 / 57.30 µs/s` | **`52.75 / 45.80 / 45.17 µs/s`** (`M<=128`: `46.2`) | **`-11.1% / -19.8% / -21.2%`** (**`1.27×`** at `B=16`) |
| **`v4_wave15_batch_bench` `N=16` FP32 `B=8 / B=16`** | `— / 151.03 µs/s` | **`125.43 / 125.98 µs/s`** | **`-16.6%`** (**`1.20×`**) |
| **`v4_wave15_batch_bench` `N=32` VNNI `B=1 / B=4 / B=16`** | `121.03 (s) / 118.00 / 117.46 µs/s` | **`102.95 / 92.64 / 93.70 µs/s`** (`M<=128`) | **`-14.9% / -21.5% / -20.2%`** (**`1.27×`** at `B=4`) |
| **`v4_wave15_batch_bench` `N=32` FP32 `B=4 / B=16`** | `— / 305.21 µs/s` | **`252.29 / 255.87 µs/s`** | **`-17.3% / -16.2%`** (**`1.21×`**) |
| **`v4_wave22_16t_bench` `16T` VNNI `N=16 B=8` / `N=32 B=8`** | — | **`5.75 µs/s` (`174.0k s/s`) / `12.89 µs/s` (`77.6k s/s`)** | 16-thread value-only throughput (under bg load) |
| **`v4_wave6_simd_bench` `N=16/32/48/64` VNNI (full trunk+pol)** | `69.4 / 139.7 / 214.3 / 290.8 µs` (`111.0 / 222.5 / 260.6 / 538.0` bg) | `77.2 / 147.1 / 257.8 / 325.9 µs` (under `pp-train` bg load) | same-load **`-30%..-39%`** (`N=16/32/64`; full trunk unaffected by pruning) |

---

## 17. Wave 23A — Zero-Alloc Dual-Net `CascadeEvaluator<E, D, T>` (`cortex-search`)

Implemented Stockfish Dual-NNUE / Cascade MCTS leaf batch evaluation in `crates/cortex-search/src/{evaluators.rs, lib.rs}` with **0 steady-state heap allocations** (`search_zero_alloc.rs`, verified for both flat `Copy` and `Vec`-backed `Env`/`Goal` types plus 2-deep nested cascades):
- **API**: `CascadeConfig`, `CascadeStats`, `CascadeStatsSnapshot`, and `CascadeEvaluator<E, D, T>` implementing `Evaluator<E>` (both `eval_states_batch` and `eval_states_shared_goal`, plus configurable `use_teacher_priors` on `prior_actions` and `promote_single_state` on scalar `eval_state`).
- **Mechanism**: evaluates leaf batches with fast `draft`, skips `teacher` completely on terminal states and `k == 0` (and skips `draft` on non-terminal leaves when `k >= n_non_term` / `promote_frac == 1.0`), selects exact deterministic top-`k` + within-`margin` candidates (bounded by `max_promote_frac`) in `O(N)` via `select_nth_unstable_by` (`(priority desc, orig_idx asc)`), gathers promoted states/goals via `Clone::clone_from` into re-entrancy-safe TLS scratch pools (no `RefCell` borrow held across nested calls), invokes `teacher` in **1 dense batch call**, and scatters teacher `EvalScore`s back in place. Cache-line-isolated `CascadeStats` (`#[repr(align(64))]`, `Relaxed` atomics) tracks `total_leaves`, `draft_evals`, `teacher_evals`, `terminal_fast_paths`, and `teacher_fraction`.

Release Zen-5 benchmark (`RUSTFLAGS="-C target-cpu=native"`, `wave23a_cascade_v4_bench`, 2 runs, AVX-512 VNNI `W8/u7`, `B=32`, `student_96x2` `295,007` params -> `tactical_192x3` `1,572,287` params):

| Config (`B=32`, µs/batch, r1 / r2) | Pure `192×3` teacher | Pure `96×2` draft | **Cascade `25%` (`k=8`)** | **Cascade `12.5%` (`k=4`)** |
|---|---:|---:|---:|---:|
| **`N=16`** | `2145.1 / 1992.1` (`67.0 / 62.3 µs/leaf`) | `531.9 / 532.5` (`16.6 µs/leaf`) | **`1076.3 / 1031.2`** (**`1.99× / 1.93×`**) | **`860.3 / 775.7`** (**`2.49× / 2.57×`**) |
| **`N=32`** | `4401.1 / 6307.8` (`137.5 / 197.1 µs/leaf`) | `1115.1 / 1617.8` (`34.8 / 50.6 µs/leaf`) | **`2199.0 / 3108.2`** (**`2.00× / 2.03×`**) | **`1653.4 / 2163.9`** (**`2.66× / 2.92×`**) |

---

## 18. Wave 25C — NNUE-Style Exact Layer-0 Entity + QKV Delta Cache (`cortex-nn`)

Implemented zero-allocation NNUE-style incremental Layer-0 caching (`layer0_delta_cache.rs`, `v4_cpu.rs`, `v4_vnni.rs`) for game-tree / procedural-scene transitions where only `k = 1..2` of `N = 16..64` entities mutate while the goal/FiLM vector stays constant:
- **API**: `Layer0DeltaCache<Sig: Copy + Eq>` (`new`, `invalidate`, `stats`, `reset_stats`, `dirty_indices`, `prepare_dirty_rows`), `Layer0DeltaCacheStats`, plus `forward_trunk_incremental` and `eval_value_incremental` on both `CpuV4Net` and `CpuV4VnniNet`.
- **Mechanism**: keys cached post-`enc_w` embeddings (`h0_enc`), post-Layer-0 `qkv_w(norm1(±FiLM)(h0_enc))` (`qkv0`), and goal FiLM vector (`film`) by `(net_ptr, goal_hash, n_entities, entity_sigs[i])`. On hit (`k < n`), skips `film_proj` and recomputes `enc_w`, Layer-0 `norm1(±FiLM)`, and Layer-0 `qkv_w` ONLY on the `k` dirty rows (zero-gather/scatter direct path for `k == 1`; skip 100% for `k == 0`), passes `&delta.qkv0` and `&delta.film` directly into Layer-0 self-attention (zero 144 KB `qkv` copy; Layer-0 Smolgen reads up-to-date `h0_enc[..d]`), and on `eval_value_incremental` compounds directly with Wave 22's final-layer `H[0]` pruning.
- **Verification**: `wave25c_l0_delta_cache_parity_fp32_and_vnni` verifies cold -> 0-dirty -> 1-dirty -> 2-dirty -> token-0-dirty (Smolgen) -> goal-change -> `n_entities`-change -> full-dirty -> `invalidate` + interleaved `eval_value_incremental`/`forward_trunk_incremental` across `L=1, 2, 3` × static/Smolgen × ±FiLM (`< 1e-5` FP32 across all `SimdTier`s, **0 ULP bit-exact** on `CpuV4VnniNet` across all 4 `VnniBackend`s); `cpu_v4_and_vnni_l0_delta_incremental_zero_heap_allocations` proves **0 heap allocations** in `--release`.

Release Zen-5 interleaved A/B benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave25c_l0_delta_bench`, 2 runs × min-of-15 interleaved rounds, µs; intermittent bg CPU contention noted where r1/r2 diverge):

| Model / Backend / `N` | `forward_trunk` full -> `k=1` / `k=2` (r1; r2) | `eval_value_only` full -> `k=1` / `k=2` (r1; r2) |
|---|---|---|
| **`192×3` VNNI `N=16`** | `90.79 -> 90.20 / 81.46`; `66.88 -> 66.37 / 62.05` (`1.08×`) | `56.33 -> 55.05 / 53.15`; `59.47 -> 50.55 / 56.41` (**`1.18×`**) |
| **`192×3` VNNI `N=32`** | `136.18 -> 122.36 / 127.85` (**`1.11×`**); `133.43 -> 134.63 / 130.37` | `100.39 -> 91.41 / 96.10` (**`1.10×`**); `95.65 -> 88.65 / 88.50` (**`1.08×`**) |
| **`192×3` VNNI `N=64`** | `441.44 -> 457.89 / 360.92`; `297.25 -> 330.05 / 305.06` | `250.51 -> 217.20 / 236.46` (**`1.15×`**); `398.98 -> 343.65 / 402.02` (**`1.16×`**) |
| **`192×3` FP32 `N=16 / 32 / 64`** | `172.70 -> 159.79 / 160.36` (`1.08×`); `341.33 -> 314.11 / 316.97` (`1.09×`); `710.50 -> 665.26 / 661.07` (`1.07×`) | `143.02 -> 129.81 / 131.44` (`1.10×`); `269.46 -> 246.38` (`1.09×`); `570.39 -> 492.18 / 481.41` (**`1.16–1.18×`**) |
| **`96×2` VNNI `N=16`** | `16.46 -> 14.88 / 14.81` (**`1.11×`**); `33.19 -> 22.34 / 28.00` | `11.51 -> 9.71 / 9.65` (**`1.19×`**); `10.59 -> 9.32 / 9.14` (**`1.14–1.16×`**) |
| **`96×2` VNNI `N=32`** | `33.11 -> 30.02 / 29.74` (**`1.10–1.11×`**); `34.75 -> 31.35 / 31.14` (**`1.11–1.12×`**) | `21.16 -> 18.51 / 17.88` (**`1.14–1.18×`**); `45.06 -> 38.04 / 42.58` (**`1.18×`**) |
| **`96×2` VNNI `N=64`** | `77.49 -> 74.41 / 75.17` (`1.04×`); `178.28 -> 163.14 / 155.48` (`1.15×`) | `46.05 -> 39.11 / 41.03` (**`1.18×`**); `55.32 -> 46.27 / 44.41` (**`1.20–1.25×`**) |
| **`96×2` FP32 `N=16 / 32 / 64`** | `35.63 -> 32.15 / 32.25` (`1.11×`); `72.07 -> 64.03 / 63.62` (`1.13×`); `153.09 -> 138.72` (`1.10×`) | `26.85 -> 22.05 / 22.23` (**`1.22×`**); `59.26 -> 52.69 / 45.97` (**`1.29×`**); `95.46 -> 80.03 / 80.65` (**`1.19×`**) |

---

## 19. Wave 25A — Post-Training Structured First-Order Taylor Pruning (`|w * grad|`)

Implemented structured SwiGLU FFN channel pruning across `crates/cortex-nn/src/v4_prune.rs` (zero Burn dependency) and `crates/cortex-train/src/prune.rs`:
- **`cortex-nn::v4_prune`**: `compact_v4_ffn_weights` (rebuilds `V4Config` with uniform `16 <= M <= d_ff`, `M % 16 == 0`, compacts `gate_up[:, j]`, `gate_up[:, d_ff + j]`, and `down[j, :]` per layer, copies all untouched tensors byte-for-byte; zero `.cbin` format change) and `mask_v4_ffn_weights` (in-place zeroing of pruned channels for exact compact-vs-masked parity tests).
- **`cortex-train::prune`**: `TaylorPruneConfig`, `TaylorPruneReport`, and `TaylorChannelAccumulator` (exact FP64 `Σ |w * grad|` accumulation via `accumulate_layer` and single-`Transaction` Burn autodiff `accumulate_v4_model_grads`, atomic finiteness validation, deterministic `O(d_ff)` `select_nth_unstable_by` `(score desc, channel_idx asc)` top-`M` selection sorted ascending, and `prune_flat_weights`).
- **Verification**: `M == F` bit-exact identity, compact-vs-masked FP32 parity `< 1e-5` across static/Smolgen/±FiLM/`eval_batch`, `.cbin` v4 + v5 (`W8` bit-exact & `W4Group32`) round-trips, Burn `Autodiff<NdArray>` `512 -> 384` end-to-end parity `< 1e-5`, and rejection of non-finite/unsorted/duplicate/unaligned inputs.

Release Zen-5 VNNI `W8/u7` benchmark (`RUSTFLAGS="-C target-cpu=native"`, `wave25a_taylor_prune_bench`, 2 interleaved min-of-15 runs, `tactical_192x3`, `A=16`):

| `d_ff` | Params (Δ%) | `.cbin` v5 `W8` / `W4G32` | Resident RAM | Single `N=16 / 32 / 64` µs/s (r1 / r2) | `eval_batch` `N=16×8 / 32×4 / 64×2` µs/s (r1 / r2) |
|---|---:|---:|---:|---:|---:|
| **`512` (base)** | `1,572,287` (`0.0%`) | `1,661,004 / 944,844 B` | `1,867,272 B` | `73.91/76.80` \| `146.96/178.41` \| `316.87/349.22` | `42.62/51.84` \| `93.45/182.36` \| `372.28/213.22` |
| **`384`** | **`1,351,103`** (**`-14.1%`**) | **`1,436,748 / 820,428 B`** | `1,639,944 B` | **`65.44/67.29`** (`1.13–1.14×`) \| **`130.02/144.16`** (`1.13–1.24×`) \| **`283.89/313.38`** (`1.11–1.12×`) | **`38.22/46.76`** (`1.11×`) \| **`82.63/165.45`** (`1.10–1.13×`) \| **`331.48/192.02`** (`1.11–1.12×`) |
| **`256`** | **`1,129,919`** (**`-28.1%`**) | **`1,212,492 / 696,012 B`** | `1,412,616 B` | **`56.88/64.91`** (`1.18–1.30×`) \| **`113.16/128.22`** (`1.30–1.39×`) \| **`249.78/285.72`** (`1.22–1.27×`) | **`32.60/38.65`** (`1.31–1.34×`) \| **`70.97/133.96`** (`1.32–1.36×`) \| **`309.04/168.27`** (`1.20–1.27×`) |

---

## 20. Wave 25B — Optional Fine-Grained Sparse SwiGLU MoE (DeepSeek-V3 `1 Shared + Top-k of K`, Aux-Loss-Free Bias, `.cbin` v6)

Implemented optional DeepSeek-V3 style Sparse SwiGLU MoE in dedicated modules `crates/cortex-nn/src/v4_moe.rs` and `crates/cortex-nn/src/v4_moe_burn.rs` (`#[cfg(feature = "burn-backend")]`), keeping `V4Config`, `v4_burn.rs`, `Cargo.toml`, and all `.cbin` v4/v5 dense paths 100% untouched:
- **Config & Math**: `V4MoeConfig` (via `V4Config::with_moe`), `validate`, param/MAC accounting (`2.25×` expert capacity / `0.75×` active expert width for `K=8, top_k=2, shared=128, expert=128` vs dense `d=192, d_ff=512`), FP32 sigmoid router + aux-loss-free biased Top-`k` selection (deterministic tie-break by smaller expert index) + **unbiased** normalized combine weights (`p_i = s_i / (Σ s_j).max(1e-20)`), masked-token exclusion, and `update_routing_bias` (`b_i += gamma * sign(avg - count_i)`).
- **Zero-Alloc CPU & W8/u7 VNNI**: `CpuV4MoeFfn` (reuses packed FP32 `gemm_packed64` + `swiglu_batch_into`), `CpuV4VnniMoeFfn` (quantizes `x` to `u7` **once** for shared + all routed experts for `4×` smaller gather bandwidth, reuses `PackedI8Matrix` / `gemm_w8u7` / `swiglu_batch_u7`), single-dispatch `scatter_axpy_rows` in strictly ascending expert order (`0..K`), and reusable `CpuV4MoeScratch` (**0 steady-state heap allocations** verified in `--release` `v4_zero_alloc` 10/10).
- **`.cbin` v6 MoE & Burn `V4MoeFfn<B>`**: self-validating `.cbin` v6 header (`CBIN_V6_MOE_VERSION = 6`, routing version, router + frozen `routing_bias`, shared + indexed routed experts; `2,660,500 B` for `d=192, K=8, 128/128`), byte-identical roundtrip + bit-exact FP32/VNNI reload; differentiable Burn `V4MoeFfn<B>` (`NdArray` parity `< 1e-4` vs `CpuV4MoeFfn`, verified non-zero finite gradients on router, shared, selected routed experts & input `x`, single-`Transaction` `to_cpu_moe_ffn` / `to_cpu_vnni_moe_ffn`, `apply_routing_bias_update`).
- **Verification**: `-D warnings` workspace tests (all pass) & clippy (0 warnings), `burn-ndarray` (44 + 10 pass), `CpuV4VnniMoeFfn` **0 ULP bit-exact** across all 4 `VnniBackend`s, aux-loss-free bias convergence test (`max_dev <= 3` from `[64, 64, 0..0]` skew).

Release Zen-5 benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave25b_moe_bench`, 2 runs, `d=192`, dense `d_ff=512` `294,912` params/layer vs Sparse MoE `K=8, top_k=2, shared=128, expert=128` `665,096` params/layer = **`2.25×` capacity**, `222,720` active MACs = **`0.75×`**, `.cbin v6 = 2,660,500 B`):

| Shape (`d=192`, µs/layer, r1 / r2) | Dense-512 FP32 | **MoE `2.25×` FP32** | Dense-512 VNNI | **MoE `2.25×` VNNI** |
|---|---:|---:|---:|---:|
| **`N=16` (1T)** | `47.13 / 33.65` | `53.80 / 37.39` (`0.88× / 0.90×`) | `15.55 / 10.68` | `18.17 / 12.62` (`0.86× / 0.85×`) |
| **`N=32` (1T)** | `166.79 / 70.13` | **`151.27 / 67.93`** (**`1.10× / 1.03×`**) | `52.04 / 22.43` | `54.72 / 24.97` (`0.95× / 0.90×`) |
| **`N=64` (1T)** | `275.45 / 144.84` | **`248.18 / 130.40`** (**`1.11× / 1.11×`**) | `91.26 / 47.98` | **`92.97 / 47.83`** (`0.98× /` **`1.00×`**) |
| **`B=8×N=16` (`M=128`)** | `326.78 / 268.75` | **`273.99 / 223.71`** (**`1.19× / 1.20×`**) | `99.01 / 140.71` | **`92.53 / 115.71`** (**`1.07× / 1.22×`**) |
| **`B=8×N=32` (`M=256`)** | `692.20 / 550.93` | **`554.15`** / `848.81` (**`1.25×`** clean) | `196.82 / 251.53` | `224.78` / **`206.90`** (**`1.22×`** r2) |

---

## 21. Wave 26A — Native `W4Group32` Direct Nibble-VNNI Microkernel (`cortex-nn`)

Implemented native 4-bit `W4Group32` direct nibble-unpacking inference in `crates/cortex-nn/src/v4_w4_vnni.rs` (zero edits to existing `PackedI8Matrix`, `v4_vnni.rs`, `v4_burn.rs`, or `.cbin` v5 format):
- **Layout (`PackedW4Group32Matrix`)**: `[O/16, n_groups, 4 (pairs of 4-K blocks), 16, 4]` 64-byte-aligned nibbles (`256 B` = 4× ZMM loads per 32-element group, packing `kg = 2*p` in low nibble and `kg = 2*p + 1` in high nibble), `[O/16, n_groups, 16]` 32-byte-aligned IEEE-754 `f16` per-group scales (`vcvtph2ps` 1 inst/group), and pre-summed `total_w_sum_scaled[o] = sum_g (scale[g, o] * sum_{k in g} q[k, o])` so activation-min correction is a single epilogue FMA.
- **Algebraic nibble-bias & operand-swap tricks**: encodes `nib = (q + 8) in 0..=15` and initializes each group's `i32` accumulator to `-8 * sum_{k in g} u7[k]` (computed via `vpsadbw` into an uninitialized `< 4 KB` `MaybeUninit<[i32; 768]>` stack buffer — zero `memset`, zero `__chkstk`). Because both `nib in 0..=15` and `u7 in 0..=127` are non-negative, AVX-512 VNNI swaps `_mm512_dpbusd_epi32(acc, w_nib, x_u7)` so LLVM folds every X broadcast into hardware `{1to16}` embedded memory operands (`vpdpbusd offset(xp){1to16}, %zmm_w, %zmm_acc`), and AVX2 accumulates an entire 32-element group in `i16` (`8 * 2 * 127 * 15 = 30,480 <= 32,767`, zero overflow!) before a single `vpmaddwd`.
- **A/B microkernel selection (Zen 5)**: pure-register `6×32` (`12 FP32 + 12 INT32 = 24 ZMM` accumulators, 0 spills, `1×64` fast path) beat stack-accumulated `8×32` by `+6%` on batched `M=128` GEMMs (`0.86–0.88×` vs `0.82×` of W8/u7).
- **Resident RAM**:
  - `192×3`: native W4 = **`1,171,080 B`** (`1.12 MiB`; quantized matrices = **`935,552 B`** = `913.6 KiB`, fits **100% inside Zen 5's 1 MiB L2**) vs W8 expanded = **`1,867,272 B`** (**`1.59×` smaller total / `1.73×` smaller matrices**).
  - `96×2`: native W4 = **`270,472 B`** (`264.1 KiB`; matrices = **`182,912 B`** = `178.6 KiB`) vs W8 = **`401,928 B`** (**`1.49×` smaller total / `1.75×` smaller matrices**).
- **Accuracy vs FP32 (16 states, `192×3`)**:
  - Standard init: native W4 `val_mae=0.00166`, `pol_cos=0.97807`, `q_spearman=0.97537` vs W4->W8 expanded `val_mae=0.00141`, `pol_cos=0.97650`, `q_spearman=0.97592`.
  - Multi-scale feature groups (`30×`, `enc_proj` + `act_proj`): native W4 beats W4->W8 on all 4 metrics — `val_mae=0.00328` vs `0.00410` (`-20.0%`), `pol_cos=0.97046` vs `0.96966`, `q_spearman=0.91526` vs `0.91360`, `tok_mae=0.19809` vs `0.22069` (`-10.2%`).
- **Verification**: `v4_w4_native_simd_parity_and_cbin_v5_roundtrip` (`Scalar` vs `Avx2` vs `AvxVnni` vs `Avx512Vnni` `< 1e-5`, bit-exact `load_cbin_v5_w4_native` vs `from_v4_net`), `v4_w4_native_accuracy_vs_w4_expanded_and_ram`, and `cpu_v4_w4_native_zero_heap_allocations` (**0 heap allocations** in `--release`).

Release Zen-5 interleaved A/B benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave26a_w4_native_bench`, `Avx512Vnni`, `6×32` native W4 vs `6×64` W8/u7, best of 2 interleaved runs under live background load):

| Model / `N` | 1T full (`trunk+val+pol`, W8 / W4) | 1T `eval_value_only` (W8 / W4) | 1T `eval_batch` (W8 / W4 µs/s) | 16T `eval_batch` (W8 / W4 µs/s) |
|---|---:|---:|---:|---:|
| **`192×3` `N=16`** (`B=8`) | `76.90 / 86.27 µs` (`0.89×`) | `49.91 / 51.55 µs` (`0.97×`) | `45.81 / 53.27 µs` (`0.86×`) | `5.91 / 6.94 µs` (`144.0k/s`, `0.85×`) |
| **`192×3` `N=32`** (`B=4`) | `147.66 / 168.38 µs` (`0.88×`) | `101.69 / 110.25 µs` (`0.92×`) | `93.46 / 107.19 µs` (`0.87×`) | `13.47 / 15.28 µs` (`65.4k/s`, `0.88×`) |
| **`192×3` `N=64`** (`B=2`) | `304.96 / 340.74 µs` (`0.90×`) | `213.90 / 245.09 µs` (`0.87×`) | `201.50 / 229.09 µs` (`0.88×`) | `50.81 / 57.26 µs` (`17.5k/s`, `0.89×`) |
| **`96×2` `N=16`** (`B=8`) | `21.06 / 23.66 µs` (`0.89×`) | `10.71 / 12.27 µs` (`0.87×`) | `17.21 / 19.90 µs` (`0.86×`) | `1.37 / 1.70 µs` (`587.4k/s`, `0.81×`) |
| **`96×2` `N=32`** (`B=4`) | `37.75 / 42.57 µs` (`0.89×`) | `40.50 / 48.59 µs` (`0.83×`) | `44.30 / 50.90 µs` (`0.87×`) | `4.86 / 5.19 µs` (`192.5k/s`, `0.94×`) |
| **`96×2` `N=64`** (`B=2`) | **`98.67 / 95.59 µs` (`1.03×`)** | `44.34 / 52.62 µs` (`0.84×`) | `43.89 / 49.11 µs` (`0.89×`) | **`7.94 / 7.33 µs` (`136.5k/s`, `1.08×`)** |

---

## 22. Wave 20 — Custom Fused CubeCL `#[cube]` CUDA Kernels (`v4_cuda_kernels.rs`, `v4_burn.rs`)

Added three zero-fork custom `#[cube]` CUDA kernels submitted asynchronously in-stream via `burn-fusion` (`Operation<FusionCubeRuntime<CudaRuntime>>` + `OperationIr::Custom`) with exact analytic `burn-autodiff` `Backward<Cuda, N>` passes and zero-overhead `TypeId::of::<B>()` dispatch (accelerating both `Autodiff<Cuda>` training and `Cuda` `.valid()` inference while leaving `NdArray`/`Wgpu` fallbacks untouched and adding **0** new transitive crates — `Cargo.lock` stays `0` matches for `burn-candle|burn-tch|rusqlite|libsqlite3|burn-dataset|zstd-safe|\bzip\b|"burn"`):

- **Kept #1 — Fused Attention `scale_[bias]_mask_softmax` (`fwd + bwd`, trunk self-attention & policy cross-attention)**:
  - 1 warp (`CubeDim::new_2d(32, 4)`, 4 warps/CTA) per row via `plane_max`/`plane_sum`, 2D grid `(rows_per_batch.div_ceil(4), batch)` with **zero integer division**, `#[comptime]` register-resident fast paths for `N <= 32` (1 elem/lane) and `N <= 64` (2 elems/lane) plus arbitrary `N > 64` loop.
  - Forward reads `qk`, optional `pair_bias`, and `pad_penalty` once and checkpoints only `P` (eliminating `scores`, `shifted`, `exp`, `sum` checkpoints). Backward computes `d_qk` and `d_bias` in one fused warp pass (`2`-output `CustomOpIr`, or `1`-output for policy cross-attention / untracked bias).
  - Isolated RTX 5070 Ti `B=512` fwd+bwd microbench (min of 20 interleaved rounds): `N=16`: `1.048 -> 1.026 ms` (`1.02×`), `N=32`: `1.496 -> 1.436 ms` (`1.04×`), **`N=64`: `3.470 -> 2.030 ms` (`1.71×`, `-4.32 ms` across 3 layers)**.
- **Kept #2 — Fused `V4RmsNorm` (`fwd + bwd`, all 7 calls/step)**:
  - 1 warp per row (`CubeDim::new_2d(32, 4)`), IEEE-754 `1.0 / (mean_sq + eps).sqrt()` saving compact `[B*N]` `inv_rms` when tracked (skipped for `.valid()` / untracked).
  - Backward launches fused warp-per-row `dx` + 256-chunk 2-stage coalesced `d_gamma` reduction (up to 384 CTAs saturating RTX 5070 Ti's 70 SMs; single-stage for `M <= 32`), eliminating Burn's `gamma.reshape` fusion break and `MeanDim` backward `float_ones` allocation.
  - Isolated RTX 5070 Ti `B=512, D=192` fwd+bwd microbench: **`N=16`: `2.015 -> 1.134 ms` (`1.78×`, `-6.16 ms` across 7 calls)**, **`N=32`: `1.458 -> 1.069 ms` (`1.36×`, `-2.72 ms`)**, **`N=64`: `1.877 -> 1.507 ms` (`1.25×`, `-2.59 ms`)**.
- **Kept #3 — Fused 128-bit `Vector<f32, 4>` `swiglu(gate, up)` (`fwd + bwd`)**:
  - Single-pass `Vector<f32, 4>` (`LDG.E.128`/`STG.E.128`, scalar fallback when `len % 4 != 0`) forward (`g * s * u`) and 2-output backward (`d_gate`, `d_up`) without saving intermediate `sigmoid`/`silu` tensors.
  - Isolated `N=64`: `3.687 -> 3.252 ms` (`1.13×`, `-1.31 ms` across 3 layers); in full-model separate-process benchmarks cuts **`-1,412 MiB` (`-1.38 GiB`) extra VRAM** at `static_fp32 N=64` (`9088 -> 7676 MiB`) and `-1,028 MiB` at `smolgen_fp32 N=64` (`9152 -> 8124 MiB`), while cutting full-step time further (`smolgen_fp32 N=16`: `14.04 -> 13.60 ms`, `static_fp32 N=64`: `45.33 -> 44.13 ms`, `smolgen_fp32 N=64`: `45.50 -> 41.51 ms` / `39.22 ms` multi-step).
- **Parity & Gates**:
  - `wave20_individual_kernel_fwd_bwd_and_valid_parity` (`< 1e-4` fwd/bwd/valid across `N=1,16,32,48,64,70`, non-contiguous `pair_bias`, masked rows, extreme SwiGLU values, 1-stage & 2-stage RmsNorm).
  - `wave20_full_v4_model_parity_across_modes_and_seq_lens` (full `V4Model` static/Smolgen × FP32/QAT × `N=1,16,32,48,64,70` + `.valid()`), plus all existing `gpu-cuda` (`v4_burn_cuda_matches_cpu_and_backprops` `max_abs_diff=2.99e-4`, `wave15b`, `wave17`), `burn-ndarray` (`cortex-nn` + `cortex-train`), and `-D warnings` workspace tests (incl. all `zero_alloc` suites).

Synchronized (`AdCuda::sync` pre/post, grads consumed) RTX 5070 Ti release benchmarks (`192×3, B=512, A=16`; measured under concurrent background `pp-train.exe` holding `~4.8 GiB` VRAM — separate-process VRAM deltas vs `4818 MiB` baseline & quiet-window interleaved/multi-step timings):

| Mode (`192×3, B=512, A=16`) | Wave 17 Baseline | **Wave 20 (`all3`)** | Speedup | Peak VRAM Delta (Clean Process) |
|---|---:|---:|---:|---|
| **`static` FP32 `N=16`** | `18.15 ms` (interleaved) / `15.60 ms` (idle W17) | **`16.39 ms`** (`31,239 s/s`) | **`1.11×`** (interleaved) | `+1219 -> +1066 MiB` (`-153 MiB`) |
| **`static` FP32 `N=64`** | `51.00 ms` (interleaved) / `49.04 ms` (idle W17) | **`44.13 ms`** (`11,602 s/s`) | **`1.16×`** (`1.11×` vs idle W17) | `+4547 -> +2858 MiB` (**`-1,689 MiB` / `-1.65 GiB`**) |
| **`smolgen` FP32 `N=16`** | `15.10 ms` (interleaved) / `17.06 ms` (idle W17) | **`13.60 ms`** (`37,647 s/s`) | **`1.11×`** (`1.25×` vs idle W17) | — |
| **`smolgen` FP32 `N=64`** | `64.36 ms` (same-load) / `45.03 ms` (idle W17) | **`39.22 ms`** (`13,054 s/s`, 94% GPU) | **`1.15×`** vs idle W17 | `+4867 -> +3306 MiB` (**`-1,561 MiB` / `-1.52 GiB`**) |
| **`smolgen` QAT `N=64`** | `73.23 ms` (interleaved) | **`63.21 ms`** (`8,100 s/s`) | **`1.16×`** (interleaved) | Suite peak: `+5253 -> +4396 MiB` (**`-857 MiB`**) |

---

## 23. Wave 29A — Fused `neg_gsum_x8` into `u7` Quantization + `Layer0DeltaCache` on `CpuV4W4Net` (`cortex-nn`)

Built on Wave 26A (`CpuV4W4Net`) and Wave 25C (`Layer0DeltaCache<Sig>`) in `crates/cortex-nn/src/v4_w4_vnni.rs`:
- **Part 1 — Inline `neg_gsum_x8` in `u7` quantization**:
  - Because every `u7` byte is in `0..=127`, adding two 16-byte halves satisfies `a + b <= 254 <= 255` with **zero `u8` overflow** — a single 128-bit `vpaddb + vpsadbw` computes the exact 32-element group sum right while the quantized `XMM` registers are hot at store (`gsum2_store_128` stores 2 groups per `vmovq` with zero GPR transfers and zero L1 reloads).
  - Stored into pre-allocated reusable `act_neg_gsum: Vec<i32>` on `CpuV4W4Scratch` and `CpuV4W4BatchScratch`, eliminating BOTH the extra `vpsadbw` activation pass inside `gemm_w4u7` AND the `GSUM_STACK_CAP = 768` row-chunking loop that previously split `M=128` `down_proj` into 3× weight-reread chunks.
  - Added full SIMD min/max + fused `neg_gsum_x8` for non-32-aligned dims (`entity_dim = 80`, `goal_dim = 16`) and a register-resident 6-ZMM `d == 96` fast path alongside the 12-ZMM `d == 192` path in `rms_norm(_film)_batch_u7_gsum`.
  - **Interleaved A/B microbench (Zen 5, `Avx512Vnni`, 2 runs)**: `enc_192_N32` (`32×80×192`) **`2.82 → 2.01 µs` (`1.404×`, `+28.8%`)**, `qkv_192_M128` **`38.06 → 35.92 µs` (`1.060×`, `+5.6%`)**, `down_192_M128` **`34.09 → 30.68 µs` (`1.111×`, `+10.0%`)**, `qkv_96_N32` `2.79 → 2.75 µs` (`+1.4%`).
  - **Full-net `v4_wave26a_w4_native_bench` improvement vs W26A & W8**: `192×3` 1T batch W4 improved to **`51.75 / 103.79 / 221.39 µs`** (`0.89×–0.91×` of W8, up from `0.86×–0.88×` in W26A); `96×2` 1T batch W4 reached **`9.43 / 19.23 / 43.10 µs`** (**`0.92×–1.02×` of W8**), `96×2 N=32` 1T full **`39.69 µs` (`0.98×` of W8)**, `96×2 N=64` 16T batch **`7.03 µs/s` (`142.2k/s`, `0.94×` of W8)**.
- **Part 2 — Exact `Layer0DeltaCache<Sig>` Incremental Evaluation on `CpuV4W4Net`**:
  - Added `CpuV4W4Net::{forward_trunk_incremental, eval_value_incremental}` mirroring `CpuV4VnniNet`: on hit (`k < n`), skips `film_proj` and recomputes `enc_proj`, Layer-0 `norm1(±FiLM)->u7+gsum`, and Layer-0 `qkv` ONLY on the `k` dirty rows (direct fast path for `k == 1`, 100% skip for `k == 0`), compounding with Wave 22 final-layer `H[0]` pruning in `eval_value_incremental`.
  - **Verification**: `wave29a_w4_fused_gsum_and_l0_delta_bit_exact_parity` proves **0 ULP bit-exact parity** (`to_bits()`) across all 4 `VnniBackend`s (`Scalar`, `Avx2`, `AvxVnni`, `Avx512Vnni`) × odd/tail/constant/NaN rows × `L=1,2,3` × static/Smolgen × `±FiLM` × cold/0-dirty/1-dirty/2-dirty/tok0-dirty/goal-change/`n`-change/full-dirty/invalidate/shared-cache; `cpu_v4_w4_l0_delta_incremental_zero_heap_allocations` proves **0 heap allocations** in `--release`.

Release Zen-5 interleaved A/B incremental benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave29a_w4_delta_bench`, best of 2 independent runs, `Avx512Vnni`):

| Model / `N` | W4 Trunk `full / k=1 / k=2` (µs) | W4 Val `full / k=1 / k=2` (µs) | W4 `val k=1` vs W4 full | W4 `val k=1` vs W8 `val k=1` |
|---|---:|---:|---:|---:|
| **`192×3` `N=16`** | `74.53 / 71.79 / 69.14` | `47.43 / 46.10 / 46.65` | `1.03×`–`1.06×` | `0.96×` (`46.10` vs `44.48 µs`) |
| **`192×3` `N=32`** | `133.58 / 123.01 / 121.24` | `128.36 / 108.94 / 98.67` | **`1.18×`** (`k=2` `1.30×`) | `0.96×` (`108.94` vs `105.01 µs`) |
| **`192×3` `N=64`** | `349.89 / 312.22 / 303.16` | `228.03 / 211.83 / 201.37` | **`1.08×`** (`k=2` `1.13×`) | `0.88×` (`211.83` vs `185.43 µs`) |
| **`96×2` `N=16`** | `33.36 / 29.73 / 27.60` | `11.56 /` **`8.76`** `/ 10.56` | **`1.32×`** | **`1.10×`** (`8.76` vs `9.60 µs`) |
| **`96×2` `N=32`** | `36.89 / 30.55 / 29.23` | `48.94 /` **`37.32`** `/ 45.25` | **`1.31×`**–**`1.33×`** | **`1.04×`** (`37.32` vs `38.80 µs`) |
| **`96×2` `N=64`** | `87.54 / 82.69 / 71.44` | `46.44 /` **`36.50 / 35.98`** | **`1.27×`** (`k=2` **`1.29×`**) | **`1.10×`** (`36.50` vs `40.01 µs`) |

---

## 24. Wave 27A — Device-Resident Zero-Host-Sync Burn `V4MoeFfn<B>` (CUDA + NdArray)

Eliminated the per-layer GPU→CPU→GPU router synchronization stall in `crates/cortex-nn/src/v4_moe_burn.rs` while keeping 100% backwards compatibility with `V4MoeFfn<B>`, `V4MoeExpertBurn<B>`, `to_cpu_moe_ffn`, and `to_cpu_vnni_moe_ffn`:
- **Zero-host-sync API**: added `V4MoeFfn::forward_device(&self, x, entity_mask) -> (Tensor<B, 3>, Tensor<B, 1>)` (0 `.into_data()`/`.to_data()` calls, enforced by `v4_moe_forward_device_static_zero_host_sync_audit`) and `apply_routing_bias_update_device(&mut self, counts_device: &Tensor<B, 1>)` so multi-step GPU loops accumulate `[K]` load counts on-device and sync once per bias update. Existing `V4MoeFfn::forward` delegates to `forward_device` and transfers only the `[K]` count vector at the end.
- **Exact deterministic device Top-`k` routing**: computes strict total-order pairwise ranks `(b_j > b_i) || (b_j == b_i && j < i)` in `O(1)` kernel depth for `K <= 32` (with an exact iterative `max_dim` + `min_dim` fallback for `K > 32`), guaranteeing smaller-index tie-breaking identical to `CpuV4MoeFfn` across NdArray & CUDA regardless of GPU warp reduction order, with `entity_mask <= 0.0` excluded from counts & routed output.
- **Weight-split fused 2D expert GEMMs**: slices tiny `[d, 2*e_ff]` weights into `w_gate`/`w_up` (avoiding activation-slice backward buffers), concatenates experts along the feature axis, and folds the combine sum `Σ_e w_e * (h_e @ W_dn_e)` directly into a single `down` GEMM (`3` total 2D GEMMs for `shared + K` routed experts when `shared_d_ff == expert_d_ff`). A/B on RTX 5070 Ti showed pure 2D weight-split beat grouped-3D (`-9%..-14%` at `T=512`/`8192`) and per-expert dense loops (`1.48×–2.12×`), while avoiding a CubeCL 0.10 4D non-contiguous slice backward `CUDA_ERROR_ILLEGAL_ADDRESS`.
- **Verification**: NdArray (`< 1e-4`) and CUDA (`< 1e-3`) parity vs `CpuV4MoeFfn` across skewed bias, zero-bias all-way tie-breaks (`top_k=1, 2`), masked tokens, `shared_d_ff != expert_d_ff`, finite non-zero gradients on router/shared/active experts/`x`, zero gradients on unselected experts, device count accumulation parity, and static zero-sync audit.

Synced RTX 5070 Ti release benchmark (`wave27a_cuda_v4_moe_benchmark`, `K=8, top_k=2, d=192, ff=128/128`, `fwd+bwd`, `B::sync` pre/post, grads consumed, 2 release runs):

| Shape (`T = B×N`, ms/step, r1 / r2) | Old host-sync `V4MoeFfn` | **Wave 27A `forward_device`** | **Speedup (r1 / r2)** |
|---|---:|---:|---:|
| **`T = 512` (`B=32×N=16`)** | `9.267 / 12.638 ms` | **`3.837 / 4.146 ms`** (`3.033 ms` idle) | **`2.42× / 3.05×`** |
| **`T = 2048` (`B=128×N=16`)** | `11.638 / 9.063 ms` | **`3.964 / 3.905 ms`** (`3.054 ms` idle) | **`2.94× / 2.32×`** |
| **`T = 8192` (`B=256×N=32`)** | `18.682 / 18.832 ms` | **`4.295 / 4.465 ms`** (`4.441 ms` idle) | **`4.35× / 4.22×`** |

---

## 25. Wave 27B — Fused CubeCL `#[cube]` CUDA Optimizer (`V4FusedAdamW`: Per-Param GradNorm Clip + AdamW + Optional EMA)

Implemented a zero-new-dependency fused optimizer in `crates/cortex-nn/src/v4_optim_cuda.rs` (exported via `lib.rs` under `#[cfg(feature = "burn-backend")]` with automatic `TypeId::of::<B::InnerBackend>()` dispatch to CubeCL `#[cube]` CUDA kernels under `#[cfg(feature = "gpu-cuda")]` and an exact generic Burn fallback for `NdArray`/`Wgpu`):

- **Drop-In API (`V4FusedAdamW`, `V4FusedAdamWConfig`, `GradProvider`)**:
  - Preserves exact per-parameter `u64` step counters (`ParamId -> u64`, skips `None` gradients without advancing `step` or mutating `p`/`m`/`v`), decoupled AdamW (`p = p * (1 - lr * wd) - (lr / bc1) * m / (sqrt(v / bc2) + eps)`), per-param L2 gradient clipping (`clip_scale = min(1.0, max_norm / sqrt(norm_sq + 1e-12))`), and optional fused Polyak EMA (`eff_decay = decay.min((1 + step) / (10 + step))`, matching `V4GpuEma::update` on both present and missing gradients).
  - Accepts `loss.backward()` (`B::Gradients`) directly via `step()` (zero `GradientsParams` roundtrip) or any external gradient container via `GradProvider` + `step_with()`.
  - Exposes `state_snapshot`, single-`Transaction` `export_checkpoint` / `load_checkpoint` (portable across fresh `ParamId`s), `sync_ema_from`, `update_ema_into`, `ema_v4_model`, `ema_weights_flat(_into)`, and `to_cpu_v4_ema`.
- **Zero-Host-Sync 128-Bit CubeCL `#[cube]` Kernels (`burn-fusion` `OperationIr::Custom`)**:
  - **Small/medium tensors (`<= 4096` elems, ~half of `V4Model` params)**: single 256-thread CTA (`CubeDim::new_2d(32, 8)`) computes per-param squared L2 norm via warp `plane_sum` + 8-float `SharedMemory`, derives `clip_scale` on-device, and updates `(p, m, v[, ema])` in one launch with L1-resident gradient reuse and zero intermediate buffers.
  - **Large tensors (`> 4096` elems)**: when clipping is active, Stage-1 coalesced `Vector<f32, 4>` reduction writes at most `K <= 32` block partials (`<= 128 B`), and Stage-2 (`fused_adamw_large[_ema]_kernel`) reduces those `<= 32` partials in one warp `plane_sum` at CTA entry (eliminating any Stage-2 reduction kernel and all host syncs) before streaming `(p, g, m, v[, ema])` once in 128-bit `Vector<f32, 4>` (`Vector<f32, 2>` / scalar fallback for tail lengths like `len = 2, 3, 63`).
  - Step-1 `#[comptime] init_mv` skips zero-buffer allocations/reads for `m`/`v`; on step 1 with EMA, passing `p_in` as `ema_in` matches `V4GpuEma::new(init)` + `update` with zero extra copies.
- **Verification**:
  - `v4_optim_ndarray_parity_and_checkpoint_roundtrip` (`burn-ndarray`) and `v4_optim_cuda_scalar_tails_and_edge_cases` (`gpu-cuda`): `< 1e-6` vs CPU FP64/FP32 scalar reference across `len = 1, 2, 3, 63, 256, 4096, 4097, 5003, 16384` × active/inactive/disabled clipping × zero gradients × missing-grad frozen param preservation × checkpoint reload onto fresh `ParamId`s.
  - `v4_optim_cuda_full_v4_model_10step_parity_and_convergence` (`tactical_192x3`, static & Smolgen): 10 consecutive steps converge (`0.1987 -> 0.0303` static, `0.2094 -> 0.0297` Smolgen) with **`w_max_err = 2.24e-8`** and **`ema_max_err = 1.19e-7`** vs unfused reference / `V4GpuEma::update` (strictly `< 1e-6`).

Synchronized (`AdCuda::sync` pre/post) RTX 5070 Ti release benchmarks (`tactical_192x3, B=512, A=16`, 2 independent runs, median ms/step):

| Benchmark (`192×3`, `B=512, A=16`) | (A) `fwd+bwd` (r1 / r2) | (B) Unfused `AdamW+Clip+EMA` (r1 / r2) | **(C) Fused `V4FusedAdamW`** (r1 / r2) | Gain (`B -> C`) |
|---|---:|---:|---:|---:|
| **Isolated `static` (41 params)** | — | `6.181 / 7.006 ms` | **`0.748 / 0.704 ms`** (min `0.645 ms`) | **`8.27× / 9.95×`** (`-5.43 / -6.30 ms`) |
| **Isolated `smolgen` (48 params)** | — | `8.882 / 7.541 ms` | **`1.026 / 0.756 ms`** (min `0.676 ms`) | **`8.66× / 9.97×`** (`-7.86 / -6.78 ms`) |
| **Full `static_fp32 N=16`** | `16.80 / 15.50 ms` | `22.50 / 21.50 ms` | **`17.72 / 15.98 ms`** | **`+21.3% / +25.7%` (`1.27× / 1.35×`)** |
| **Full `static_fp32 N=32`** | `22.60 / 20.36 ms` | `29.26 / 26.44 ms` | **`22.75 / 21.27 ms`** | **`+22.3% / +19.6%` (`1.29× / 1.24×`)** |
| **Full `static_fp32 N=64`** | `42.98 / 44.17 ms` | `48.69 / 49.54 ms` | **`44.67 / 43.48 ms`** | **`+8.2% / +12.2%` (`1.09× / 1.14×`)** |
| **Full `smolgen_fp32 N=16`** | `16.57 / 16.68 ms` | `22.69 / 23.75 ms` | **`16.91 / 16.90 ms`** (`30,296 s/s`) | **`+25.5% / +28.8%` (`1.34× / 1.41×`)** |
| **Full `smolgen_fp32 N=32`** | `21.45 / 20.76 ms` | `26.57 / 27.08 ms` | **`21.52 / 21.72 ms`** (`23,573 s/s`) | **`+19.0% / +19.8%` (`1.23× / 1.25×`)** |
| **Full `smolgen_fp32 N=64`** | `39.26 / 39.90 ms` | `46.18 / 47.06 ms` | **`40.38 / 40.39 ms`** (`12,676 s/s`) | **`+12.6% / +14.2%` (`1.14× / 1.17×`)** |

- **Separate-process peak VRAM delta (`smolgen_fp32, B=512, A=16`)**: `N=16` **`+1,069 -> +965 MiB` (`-104 MiB`)**; `N=64` `+2,624 -> +2,943 MiB` (`+319 MiB` CubeCL pool high-water mark).

---

## 26. Wave 23B — Blackwell Dynamic-DType `BF16` AMP on `Autodiff<Cuda<f32>>` + Pure `Cuda<bf16, i32>` Inference

Implemented zero-new-dependency dynamic-dtype `BF16` AMP training on `Autodiff<Cuda<f32>>` and pure `Cuda<bf16, i32>` GPU Reanalyse inference in `crates/cortex-nn/src/v4_burn.rs`, keeping `V4Config`, `.cbin` v4/v5/v6 formats, `V4Model<B>` generic signature, and `Cargo.toml` 100% untouched:
- **Dynamic-DType `amp_bf16` (`V4Model` & `V4TransformerBlock`)**: added `#[module(skip)] pub amp_bf16: bool` (default `false`) with `with_amp_bf16` / `set_amp_bf16` propagation and cached hardware capability guard (`B::FloatElem::dtype() == DType::F32 && !self.qat && B::dtype_usage(device, DType::BF16).contains(DTypeUsage::Accelerated)`), keeping `NdArray`, QAT, and pure `Cuda<bf16>` 100% unaffected with zero per-step device queries.
- **A/B-Selected Fast Path**: A/B benchmarking on RTX 5070 Ti (`sm_120`) showed shared-`x` BF16 casting (`linear_split_3d` / `linear_multi_3d`) + BF16 linear GEMMs + BF16 attention (`Q@K^T` → FP32 `scores + pair_bias + pad_penalty → softmax` → BF16 `attn@V`) + BF16 pair-bias/Smolgen `indicator@w_eff` + biasless BF16 `gate_up → silu(gate)*up → down` decisively beat linear-only and per-matmul-cast variants on both throughput (`16.16 ms` vs `22.58 ms` at `B=512, N=32`) and VRAM (`-1251 MiB` vs `-259 MiB` at `N=64`) at identical precision (`hl_err ~ 4.4–5.4e-3`, `pol_err ~ 2.8–4.8e-3`).
- **FP32 Precision Invariants**: `val_fc2`, `pol_fc2`, `survival_head`, `smolgen_proj`, `film_proj`, `V4RmsNorm`, FiLM, attention `scores + pair_bias + pad_penalty → softmax`, `hl_gauss`, `masked_t2_kl_loss`, master `Param` weights, `AdamW`, `V4GpuEma`, and `flatten_weights_into` all stay FP32.
- **Pure `Cuda<bf16, i32>` Inference (`V4Model::to_backend_model` / `cast_to_bf16_inference`)**: `V4RmsNorm::forward` and `softmax_f32` promote non-FP32 inputs to `FloatDType::F32` internally and cast back (zero-cost no-op when already `DType::F32`). Explicit `(device, B::FloatElem::dtype())` tensor creation + eager `init_linear` materialization also eliminates Burn 0.21's global `DeviceSettingsRegistry` `F32` lock when `Cuda<bf16>` runs inside an FP32 training process and prevents lazy `Param::uninitialized` RNG divergence on `.clone()`.
- **Verification**: NdArray fallback & QAT override bit-exact (`0.0` diff); CUDA AMP-BF16 forward parity (`hl_err <= 3.17e-3`, `val_err <= 2.10e-4`, `pol_err <= 2.96e-3`, `surv <= 9.96e-3`), finite non-zero FP32 grads on all layers, and 10-step FP32-master AdamW convergence (`0.3270 → 0.0111` static, `0.4544 → 0.0132` Smolgen, `ema_steps=10`); pure `Cuda<bf16>` parity (`hl_err <= 3.90e-3`, `val_err <= 3.24e-4`, `w_rt_err = 4.88e-4`).

Synced RTX 5070 Ti (`sm_120`) release benchmarks (`v4_wave23b_bf16_bench`, subprocess-isolated peak VRAM delta, 2 independent runs, `tactical_192x3`, `A=32`):

| Training (`Autodiff<Cuda<f32>>`) | FP32(TF32) (r1 / r2) | **AMP-BF16** (r1 / r2) | Speedup (clean) | dVRAM FP32 → AMP-BF16 | `hl` / `pol` err |
|---|---:|---:|---:|---:|---:|
| **`static B=512 N=16`** | `12.18 ms` (r1) | `13.12 ms` (r1) | `0.93×` (launch-bound) | `995 → 798 MiB` (**`-197 MiB`**) | `4.40e-3 / 2.78e-3` |
| **`static B=512 N=32`** | `21.07 ms` (r2) | **`17.07 / 16.14 ms`** | **`1.31×`** (`31.7k s/s`) | `2851 → 2211 MiB` (**`-640 MiB, -22%`**) | `5.12e-3 / 4.53e-3` |
| **`static B=512 N=64`** | `47.02 / 46.88 ms` | **`36.67 / 36.36 ms`** | **`1.28× / 1.29×`** | `4389 → 3244 / 3122 MiB` (**`-1145..-1265 MiB, -29%`**) | `4.79e-3 / 4.70e-3` |
| **`static B=1024 N=32`** | `40.02 / 40.03 ms` | **`30.12 ms`** (r1) | **`1.33×`** (`34.0k s/s`) | `4135 → 3239 MiB` (**`-896 MiB, -22%`**) | `5.44e-3 / 3.75e-3` |
| **`static B=2048 N=16`** | `38.11 / 40.49 ms` | **`26.71 / 28.69 ms`** | **`1.43× / 1.41×`** (**`76.7k s/s`**) | `4132 → 3261 MiB` (**`-871 MiB, -21%`**) | `4.80e-3 / 3.51e-3` |
| **`smolgen B=512 N=16`** | `13.29 / 14.38 ms` | `14.84 / 16.61 ms` | `0.90×` (launch-bound) | `997 → 857 / 763 MiB` (**`-140..-260 MiB`**) | `4.40e-3 / 2.78e-3` |
| **`smolgen B=512 N=64`** | `43.74 / 56.85 ms` | **`33.64 / 42.93 ms`** | **`1.30× / 1.32×`** | `4372 → 3362 MiB` (**`-1010..-1032 MiB, -23%`**) | `4.79e-3 / 4.83e-3` |
| **`smolgen B=1024 N=32`** | `38.83 / 50.22 ms` | **`28.16 / 36.08 ms`** | **`1.38× / 1.39×`** (`36.4k s/s`) | `4133 → 3107 MiB` (**`-1026..-1042 MiB, -25%`**) | `5.37e-3 / 3.69e-3` |
| **`smolgen B=2048 N=16`** | `38.26 / 49.17 ms` | **`27.50 / 35.77 ms`** | **`1.39× / 1.37×`** (**`74.5k s/s`**) | `4133 → 3174 MiB` (**`-959..-951 MiB, -23%`**) | `4.80e-3 / 3.51e-3` |

| Pure Inference (`Cuda<f32>` vs `Cuda<bf16>`) | `Cuda<f32>` (r1 / r2) | **`Cuda<bf16>`** (r1 / r2) | Speedup (r1 / r2) | Peak Throughput | dVRAM F32 → BF16 |
|---|---:|---:|---:|---:|---:|
| **`static B=512 N=32`** | `7.28 / 13.56 ms` | `9.26 /` **`4.81 ms`** | `0.79× /` **`1.51×` (clean)** | **`106.5k s/s`** | `1607 → 702 MiB` (`-56%`) |
| **`static B=1024 N=32`** | `16.38 / 13.67 ms` | `16.21 /` **`7.26 ms`** | `1.01× /` **`1.88×`** | **`141.1k s/s`** | `1825 → 1571 MiB` (`-14%`) |
| **`static B=512 N=64`** | `16.32 / 16.56 ms` | **`9.17 / 9.41 ms`** | **`1.78× / 1.76×`** | **`55.8k s/s`** | `1827 → 1561 MiB` (`-15%`) |
| **`static B=1024 N=64`** | `36.17 / 33.89 ms` | **`18.02 / 18.07 ms`** | **`2.01× / 1.88×`** | **`56.8k s/s`** | `6076 → 1962 / 1827 MiB` (**`-4.1 GiB, -68%`**) |
| **`smolgen B=512 N=32`** | `7.43 / 7.45 ms` | `8.00 /` **`4.61 ms`** | `0.93× /` **`1.62×`** | **`111.0k s/s`** | `1571 → 467 MiB` (`-70%`) |
| **`smolgen B=1024 N=32`** | `13.87 / 13.88 ms` | **`7.84 / 7.30 ms`** | **`1.77× / 1.90×`** | **`140.3k s/s`** | `1827 → 1574 MiB` (`-14%`) |
| **`smolgen B=512 N=64`** | `16.69 / 16.09 ms` | **`8.92 / 9.30 ms`** | **`1.87× / 1.73×`** | **`57.4k s/s`** | `4591 → 1490 MiB` (**`-3.1 GiB, -68%`**) |
| **`smolgen B=1024 N=64`** | `49.43 / 35.29 ms` | **`26.37 / 17.81 ms`** | **`1.88× / 1.98×`** | **`57.5k s/s`** | `5989 → 1405 MiB` (**`-4.6 GiB, -77%`**) |

---

## 27. Wave 24 — Single-Block XOR-Swizzled FlashAttention-with-PairBias (`v4_cuda_kernels.rs`, `v4_burn.rs`)

Implemented fused single-block CubeCL `#[cube]` CUDA forward + backward FlashAttention-with-PairBias kernels (`N <= 64, head_dim == 32`, covering 100% of `tactical_192x3` & `student_96x2` production shapes, with automatic fallback to Wave 20 explicit attention for `!cuda || head_dim != 32 || n > 64`) via `burn-fusion` (`OperationIr::Custom`), exact analytic `burn-autodiff` `Backward<Cuda, 4>` / `Backward<Cuda, 3>`, and zero-overhead `TypeId::of::<B>()` dispatch (0 new Cargo dependencies):

- **Zero-transpose `[B, N, H*32]` layout (`try_fused_flash_pair_attn_bnhd`) + `[BH, N, 32]` API (`try_fused_flash_pair_attn`)**:
  - Reads/writes `Q, K, V, O, dQ, dK, dV, dO` directly in `[B, N, D]` (`128 B`/warp coalesced cache-line stride `H*32`), eliminating **24 transpose kernels per step** (`4 fwd + 4 bwd × 3 layers`) and **never materializing `[BH, N, N]` `P`, `scores`, or `dP` in global VRAM**.
  - 2D grid `(n_heads, batch, 1)` eliminates runtime integer division and shares `pad_penalty[b, :]` across heads in L1/L2.
- **Bank-conflict-free XOR-swizzled SMEM & Blackwell `sm_120` tuning (`v1 -> v2 -> v3`)**:
  - `swiz32(r, c) = (r << 5) | (c ^ (r & 31))` on `s_k, s_v` (fwd) and reused `s_a, s_b` (bwd: `K, V` in Phase 1 overwritten with `Q, dO` in Phase 2, 3 `sync_cube()`, 0 `atomicAdd`).
  - 3 comptime tile tiers (`N <= 16`: `5 KB` fwd / `6 KB` bwd; `N <= 32`: `10 KB` / `16 KB`; `N <= 64`: `20 KB` / `48.0 KB` exact), `CubeDim::new_2d(32, 8)` (8 warps/CTA, zero register spills), native 32-bit `u32` block-local indexing, 2-row forward / 2-col backward Phase 2 register tiling, and 4×-unrolled linear `s_p`/`s_ds` `LDS` broadcast (A/B proved `LDS` broadcast + 8 warps beat 16-warp `SHFL.SYNC` register broadcast by `-0.57 ms` at `N=48` and `-0.24 ms` at `N=64` by avoiding MIO `SHFL` bottlenecks and register spilling).
- **Exact `(m, inv_l)` checkpointing (`[BH, N, 2]`)**:
  - Stores per-row `(m, inv_l)` instead of `m + ln(l)`, saving `ln()` in forward and guaranteeing bit-exact `P` recomputation even on all-masked `-1e9f32` rows (where `1 ULP(-1e9) = 128.0` would swallow `ln(l)` in single precision).
  - Achieves **true IEEE FP32 accuracy** vs exact FP64 (`fwd=2.09e-7, dQ=2.02e-7, dK=1.98e-7, dV=2.68e-7, dBias=9.54e-7`, central finite-diff `max_fd=5.00e-5`, full `V4Model` FP32 `worst_grad=3.71e-5`), **~3,000× more accurate** than Burn's TF32 Tensor-Core `cubek-matmul` (`6.56e-4`).

Synchronized (`AdCuda::sync` pre/post, grads consumed, 2 release runs on idle RTX 5070 Ti `1594 MiB / 0%` pre) benchmarks (`192×3, B=512, A=16`):

| Benchmark (`B=512, 192×3`) | Wave 20 (TF32 GEMM + Fused Softmax) | **Wave 24 (`v3` FlashAttn FP32)** | Speedup / Notes |
|---|---:|---:|---|
| **Isolated Attn `N=16`** | `0.713 / 0.834 ms` | **`0.664 / 0.751 ms`** | **`1.07×` min / `1.11×` med** |
| **Isolated Attn `N=32`** | `1.061 / 1.173 ms` | `1.160 / 1.250 ms` | `0.91–0.94×` (FP32 CUDA cores vs TF32 TC) |
| **Isolated Attn `N=48`** | `1.988 / 2.093 ms` | `2.170 / 2.337 ms` | `0.89–0.92×` (`-0.57 ms` vs `v2`) |
| **Isolated Attn `N=64`** | `2.670 / 2.755 ms` | `2.835 / 3.086 ms` | `0.94×` (`-0.42 ms` vs `v1`; pure FP32 `~2e-7`) |
| **Full `smolgen` FP32 `N=16`** | `13.59 ms` | **`12.98 ms`** (`39,447 s/s`) | **`1.05×`** (`1.09×` at `B=256`: `10.69->9.78 ms`) |
| **Full `static` FP32 `N=64`** | `48.04 ms` (sep) / `48.16 ms` (R1) | **`47.24 ms`** (`10,838 s/s`) | **`1.02×`** (`49.69->48.11 ms` med = `1.03×`) |
| **Full `smolgen` FP32 `N=64`** | `41.62 ms` (`6,183 MiB` sep) | **`41.29 ms`** (`12,399 s/s`, `5,063 MiB`) | **`1.01×`**, **`-1,120 MiB` (`-1.09 GiB`) VRAM** |
| **Full `smolgen` QAT `N=16`** | `19.58 ms` | **`18.96 ms`** (`27,006 s/s`) | **`1.03×`** |
| **Full `smolgen` QAT `N=64`** | `48.07 ms` | **`47.18 ms`** (`10,853 s/s`) | **`1.02×`** |

---

## 28. Wave 30 — End-to-End Full-Trunk Sparse MoE Transformer (`V4MoeModel<B>`, `CpuV4MoeNet`, `CpuV4VnniMoeNet`, `.cbin` v6 Full-Model)

Wired Wave 25B (`CpuV4MoeFfn` / `CpuV4VnniMoeFfn`) and Wave 27A (`V4MoeFfn::forward_device`) into a complete end-to-end Sparse MoE Transformer across `crates/cortex-nn/src/{v4_moe.rs, v4_moe_burn.rs, lib.rs}` and `crates/cortex-nn/tests/v4_zero_alloc.rs` (zero edits to `Cargo.toml`, `v4_burn.rs`, `v4_cuda_kernels.rs`, `v4_optim_cuda.rs`, or `v4_w4_vnni.rs`; dense `.cbin` v4/v5 and FFN-only `.cbin` v6 stay 100% backwards-compatible):

- **Full-Trunk CPU & `W8/u7` VNNI (`v4_moe.rs`)**:
  - `CpuV4MoeNet` (FP32) and `CpuV4VnniMoeNet` (single-representation `W8/u7` across `AVX-512 VNNI`, `AVX-VNNI`, `AVX2`, `Scalar`) mirror `CpuV4Net`/`CpuV4VnniNet` (entity encoder, FiLM, PairBias/Smolgen attention, value head, policy/Q cross-attention head, keyed `TrunkCache`) with per-layer `CpuV4MoeFfn` / `CpuV4VnniMoeFfn`.
  - **Wave 22 `H[0]` Value-Only Pruning**: `eval_value_only` prunes the final layer to GlobalSummary token `0` (`gemm_w8u7_ob_range` Q-only on token 0 in VNNI, `O(N)` `self_attend_v4_query0`, 1-row `o_proj`/`norm2`, and routes **only token 0** through the final layer's MoE FFN), cutting `N=16..64` latency by ~`27–33%`.
  - **`.cbin` v6 Full-Model Serialization (`CBIN_V6_MOE_NET_MAGIC = b"CORTEXM6"`)**: `save_cbin_v6_moe_net` / `load_cbin_v6_moe_net` / `load_cbin_v6_vnni_moe_net` / `read_cbin_v6_moe_net_header` store `V4MoeConfig`, all canonical non-FFN trunk/head weights, and per-layer indexed MoE FFN weights + frozen `routing_bias` with schema hash validation, trailing-byte rejection, byte-identical roundtrip, and mutual exclusion from FFN-only `CBIN_V6_MOE_MAGIC` checkpoints.
- **Full-Trunk Burn GPU/NdArray Trainer (`v4_moe_burn.rs`)**:
  - `V4MoeTransformerBlock<B>` + `V4MoeModel<B>`: reuses Wave 20 fused `V4RmsNorm` / `try_fused_swiglu` / `try_fused_scale_mask_softmax`, Wave 24 XOR-swizzled FlashAttention-with-PairBias (`try_fused_flash_pair_attn_bnhd`), and Wave 15B factorized Smolgen with `V4MoeFfn<B>` in every block.
  - **Zero-Host-Sync Training**: `forward_trunk_with_counts` and `forward_with_counts` return `(output, Vec<Tensor<B, 1>>)` with **0 `.into_data()`/`.to_data()` calls** (enforced by `v4_moe_forward_device_static_zero_host_sync_audit`); `apply_routing_bias_updates_device` syncs accumulated `[K]` counts across all layers in **1 batched `Transaction`**.
  - **Single-`Transaction` Export & `V4FusedAdamW` Integration**: `to_cpu_moe_net` exports every trunk, head, and per-layer MoE tensor in **1 `Transaction`** (`to_cpu_vnni_moe_net` / `save_cbin_v6` / `from_cpu_moe_net` / `load_from_cpu_moe_net`), and trains natively with Wave 27B `V4FusedAdamW`.
- **Verification**:
  - `CpuV4VnniMoeNet` **0 ULP bit-exact** across all 4 `VnniBackend`s (`Scalar`, `Avx2`, `AvxVnni`, `Avx512Vnni`) for `forward_trunk`, `forward_value`, `forward_policy_q_into`, and `eval_value_only`; `eval_value_only` matches `forward_trunk + forward_value` (`0` ULP static VNNI, `< 1e-5` Smolgen VNNI & FP32).
  - `V4MoeModel` matches `CpuV4MoeNet` (`< 1e-4` `Autodiff<NdArray>`, `< 1e-3` `Autodiff<Cuda>`), backprops finite non-zero gradients through encoder, FiLM, PairBias/Smolgen, ALL layer routers/shared/active experts, value head, and policy/Q head, and decreases loss over 5 consecutive `V4FusedAdamW` steps with on-device routing bias updates.
  - `cpu_v4_moe_net_and_vnni_zero_heap_allocations` (`--release v4_zero_alloc` 13/13): **0 heap allocations** on repeated static & Smolgen `CpuV4MoeNet` and `CpuV4VnniMoeNet` calls.

Release Zen-5 CPU full-model benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave30_moe_trunk_cpu_bench`, 2 runs, `192×3` dense `1,572,287` params / `1.78 MiB` VNNI vs Sparse MoE `K=8, top_k=2, shared=128, expert=128` **`2,682,839` params = `1.71×` total capacity**, `0.75×` active FFN MACs, `3.04 MiB` VNNI, `A=16`):

| Shape (`192×3, A=16`, µs, r1 / r2) | Dense FP32 | **MoE `1.71×` FP32** | Dense VNNI | **MoE `1.71×` VNNI** |
|---|---:|---:|---:|---:|
| **`N=16` FULL (`trunk+val+pol`)** | `167.95 / 168.66` | **`169.89 / 169.35`** (`0.99× / 1.00×`) | `63.90 / 64.14` | `71.00 / 70.13` (`0.90× / 0.91×`) |
| **`N=16` `eval_value_only`** | `123.20 / 123.63` | **`123.45 / 123.06`** (`1.00× / 1.00×`) | `44.51 / 44.38` | `49.20 / 48.99` (`0.90× / 0.91×`) |
| **`N=32` FULL (`trunk+val+pol`)** | `370.40 / 364.40` | **`339.26 / 336.20`** (**`1.09× / 1.08×`**) | `138.81 / 136.07` | **`134.70`** / `142.60` (`1.03× / 0.95×`) |
| **`N=32` `eval_value_only`** | `259.82 / 262.03` | **`246.27 / 248.13`** (**`1.06× / 1.06×`**) | `95.73 / 96.24` | `104.14` / **`92.52`** (`0.92× / 1.04×`) |
| **`N=64` FULL (`trunk+val+pol`)** | `746.61 / 747.71` | **`698.28 / 681.02`** (**`1.07× / 1.10×`**) | `300.46 / 296.85` | **`300.68`** / `307.27` (`1.00× / 0.97×`) |
| **`N=64` `eval_value_only`** | `518.11 / 537.34` | **`472.83 / 474.69`** (**`1.10× / 1.13×`**) | `214.44 / 194.27` | **`196.61`** / `215.33` (`1.09× / 0.90×`) |

Synced RTX 5070 Ti GPU benchmark (`wave30_cuda_v4_moe_model_benchmark`, `--release --features gpu-cuda`, `B=512, A=16`, `fwd+bwd+V4FusedAdamW` with zero-sync on-device count accumulation):

| Config (`B=512, A=16`) | Params | `N=16` ms/step (`samp/s`) | `N=32` ms/step (`samp/s`) |
|---|---:|---:|---:|
| **`static` `V4MoeModel` + `V4FusedAdamW`** | `2,682,839` (`1.71×`) | **`24.27 ms`** (**`21,096 s/s`**) | **`39.32 ms`** (**`13,020 s/s`**) |
| **`smolgen` `V4MoeModel` + `V4FusedAdamW`** | `2,690,363` (`1.70×`) | **`24.33–24.74 ms`** (**`20,695–21,044 s/s`**) | **`36.88–37.81 ms`** (**`13,542–13,882 s/s`**) |

### Wave 30B — Zero-Alloc Multi-State Batched `eval_batch` & `forward_trunk_batch` for `CpuV4MoeNet` & `CpuV4VnniMoeNet`
- **Multi-State Token Concatenation & Batched Expert Dispatch (`v4_moe.rs`)**:
  - `CpuV4MoeNetBatchScratch` & `CpuV4VnniMoeNetBatchScratch` (`for_net`, `with_max_chunk_tokens`, `set_max_chunk_tokens`, `state_tokens`, `tokens`, `offsets`) + `seed_keyed_trunk_slot` on both `CpuV4MoeNet` and `CpuV4VnniMoeNet` for zero-alloc batched-trunk → cached-policy workflows.
  - `forward_trunk_batch` & `eval_batch` support mixed-`N_i` `&[V4StateRef<'_>]` with automatic chunk rollover (`states.len() > max_batch` with **0 heap allocations**), concatenating all `chunk_m` tokens and `entity_mask`s across states so layers `0..L-1` execute **one batched MoE FFN per layer** (e.g., `B=16 × N=16 → M=256` feeds ~`64` tokens per expert for `K=8, top_k=2`, fully saturating Zen-5's `6×64` AVX-512 microkernels).
  - **Compounded with Wave 22 `H[0]` Pruning**: in `eval_batch` final layer `L-1`, VNNI computes `Q` only on the `chunk_b` token-0 rows (`gemm_w8u7_ob_range`), both FP32 & VNNI run `O(N)` `self_attend_v4_query0`, compact token-0 rows into `val_h0_batch`, and execute final-layer `o_proj` + `norm2(±FiLM)` + `MoE FFN` + `final_norm` + value head on **only `chunk_b` rows**.
  - **Zen-5 Chunk-Cap Sweep (`128` vs `192` vs `256`)**: unlike Dense (`128` optimal), Sparse MoE uses 4× narrower `128`-wide expert buffers and gains 2× better expert weight reuse at `M=256` (~`64` tokens/expert vs `32`), making **`DEFAULT_MOE_FP32_BATCH_CHUNK_TOKENS = 256`** and **`DEFAULT_MOE_VNNI_BATCH_CHUNK_TOKENS = 256`** empirically fastest (`N=16×B=16`: `39.15 / 39.65 µs/state` 1T VNNI, **`4.94 / 4.94 µs/state` = `202.4k states/s`** 16T VNNI).
- **Verification**:
  - `cpu_v4_moe_net_and_vnni_batch_parity`: **0 ULP bit-exact** `CpuV4VnniMoeNet::{eval_batch, forward_trunk_batch, seed_keyed_trunk_slot}` vs single-state across all 4 `VnniBackend`s (`Scalar`, `Avx2`, `AvxVnni`, `Avx512Vnni`) and `< 1e-5` FP32 across all `SimdTier`s on mixed `N_i = [16, 24, 32, 7, 19, 12, 32, 16]`, static & Smolgen, `±FiLM`, `L=1, 2, 3`, and forced chunk rollover (`max_batch=3, cap=48`).
  - `cpu_v4_moe_net_and_vnni_batch_eval_zero_heap_allocations` (`--release v4_zero_alloc` 14/14): **0 heap allocations** on both static & Smolgen `CpuV4MoeNet` & `CpuV4VnniMoeNet` including `10 > max_batch=4` multi-chunk rollover and `seed_keyed_trunk_slot` → `forward_policy_q_into`.

Release Zen-5 1T & 16T interleaved A/B `eval_batch` benchmark (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave30b_moe_batch_cpu_bench`, 2 independent runs, `cap=256`, Dense `192×3` `1,572,287` params vs Sparse MoE `K=8, top_k=2, 128/128` **`2,682,839` params = `1.71×` capacity**):

| Shape (r1 / r2, µs/state & states/s) | 1T Dense FP32 | **1T MoE `1.71×` FP32** | 1T Dense VNNI | **1T MoE `1.71×` VNNI** |
|---|---:|---:|---:|---:|
| **`N=16 × B=8` (`M=128`)** | `121.90 / 124.66` | **`106.56 / 113.90`** (`9.4k/8.8k s/s`, **`1.14×/1.09×`**) | `44.19 / 42.48` | `45.04 / 45.94` (`22.2k/21.8k s/s`, `0.98×/0.92×`) |
| **`N=16 × B=16` (`M=256`)** | `121.24 / 123.74` | **`107.74 / 113.59`** (`9.3k/8.8k s/s`, **`1.13×/1.09×`**) | `42.50 / 43.37` | **`42.88 / 43.53`** (`23.3k/23.0k s/s`, `0.99×/1.00×`) |
| **`N=32 × B=4` (`M=128`)** | `236.46 / 249.34` | **`219.87 / 230.12`** (`4.5k/4.3k s/s`, **`1.08×/1.08×`**) | `87.14 / 85.33` | `88.12 / 93.84` (`11.3k/10.7k s/s`, `0.99×/0.91×`) |
| **`N=32 × B=8` (`M=256`)** | `240.89 / 250.41` | **`230.13 / 231.78`** (`4.3k/4.3k s/s`, **`1.05×/1.08×`**) | `91.73 / 89.91` | `93.10 / 91.97` (`10.7k/10.9k s/s`, `0.99×/0.98×`) |
| **`N=64 × B=2` (`M=128`)** | `483.03 / 513.97` | **`446.86 / 469.22`** (`2.2k/2.1k s/s`, **`1.08×/1.10×`**) | `187.34 / 187.67` | **`188.92 / 189.10`** (`5.3k/5.3k s/s`, `0.99×/0.99×`) |

| Shape (16T, r1 / r2, µs/state & aggregate states/s) | 16T Dense FP32 | **16T MoE `1.71×` FP32** | 16T Dense VNNI | **16T MoE `1.71×` VNNI** |
|---|---:|---:|---:|---:|
| **`N=16 × B=8` (`M=128`)** | `17.00 / 16.72` | **`14.62 / 15.02`** (`68.4k/66.6k s/s`, **`1.16×/1.11×`**) | `5.34 / 5.39` | **`5.22 / 5.28`** (**`191.6k/189.6k s/s`**, **`1.02×/1.02×`**) |
| **`N=16 × B=16` (`M=256`)** | `16.75 / 16.89` | **`14.89 / 14.82`** (`67.2k/67.5k s/s`, **`1.13×/1.14×`**) | `5.45 / 5.27` | **`5.31 / 5.15`** (**`188.2k/194.2k s/s`**, **`1.03×/1.02×`**) |
| **`N=32 × B=4` (`M=128`)** | `32.17 / 32.51` | **`30.48 / 30.16`** (`32.8k/33.2k s/s`, **`1.06×/1.08×`**) | `11.68 / 11.09` | **`11.22 / 10.97`** (**`89.1k/91.1k s/s`**, **`1.04×/1.01×`**) |
| **`N=32 × B=8` (`M=256`)** | `34.03 / 33.63` | **`29.79 / 30.60`** (`33.6k/32.7k s/s`, **`1.14×/1.10×`**) | `11.65 / 11.49` | **`11.09 / 10.97`** (**`90.2k/91.1k s/s`**, **`1.05×/1.05×`**) |
| **`N=64 × B=2` (`M=128`)** | `66.18 / 70.75` | **`58.93 / 64.60`** (`17.0k/15.5k s/s`, **`1.12×/1.10×`**) | `24.88 / 25.07` | **`23.64 / 25.00`** (**`42.3k/40.0k s/s`**, **`1.05×/1.00×`**) |

---

## 29. Wave 28 — Fused In-Kernel `PairBias` (Static + Smolgen, Tactical 30-bit LUT + Generic Direct) & `BF16` I/O inside FlashAttention (`v4_cuda_kernels.rs`, `v4_burn.rs`)

Eliminated `[B, N², 32]` pair-indicator materialization (`256 MiB` at `B=512, N=64`), `[L, B, H, N, N]` `pair_bias` / `dBias` buffers (`144 MiB` across 3 layers), and all `gather_pair_biases` / `indicator @ w_eff` forward+backward GEMMs by fusing Static & Smolgen `PairBias` (both Tactical 30-bit packed LUT and Generic Direct bucket) plus dual-dtype `FP32`/`BF16` I/O directly into Wave 24's single-block XOR-swizzled FlashAttention (`N <= 64, head_dim == 32, pb <= 64`, automatic fallback for `N > 64` or unsupported shapes; 0 new Cargo dependencies, 0 `V4ModelRecord` / `.cbin` changes):

- **30-bit Packed Tactical LUT (`[2304]` `u32`, `9.2 KiB` L1-resident, cached per `CudaDevice`)**:
  - Packs `(b0..b5, has_b5)` into bits `0..30` (bit 31 = `0`), exact bit-for-bit match against `PairBiasSpec::bucket_indices` with `[0, 2303]` / `[0, pb-1]` clamping matching `build_pair_indicator`.
  - Forward loads `s_weff` (`128 B` tactical / `256 B` generic) into zero-bank-conflict SMEM before the existing `sync_cube()` (`0` extra barriers).
- **Zero-Atomic, `<= 48.0 KB` Static-SMEM Backward (`d_weff` Phase 3)**:
  - Phase 1 keeps `w_eff` in warp registers (`r_weff0[, r_weff1]`) and evaluates PairBias via convergent `plane_shuffle` (**`0` SMEM bytes**).
  - After Phase 2 writes `dK`/`dV`, Phase 3 reuses dead `s_a` + `s_b` (`8–16 KB`) as strided per-thread bank-conflict-free bucket histograms (`hist[bucket * stride + local_tid]`, bank `== lane` for every bucket) while `s_ds` remains live in SMEM -> warp `plane_sum` -> coalesced `d_weff[b, h, 0..pb]` (`384 KiB`), with `sum_dim(0)` for Static `B_eff == 1` (`0` atomics, `0` global `dBias`, exact `48.0 KB` SMEM ceiling at `N=64`).
  - Also eliminates a silent Burn 0.21 / CubeCL 0.10 numerical bug in `smolgen_pair_bias_factorized_opts` (`[2, 1024, 32] @ [2, 32, 6]` gave `3.24e-1` error vs `CpuV4Net` at `N=32`, whereas Wave 28 matches `CpuV4Net` to `2.15e-3`).
- **Dual-DType `FP32`/`BF16` I/O (`#[define(F)]`, `#[define(W)]`)**:
  - Casts `Q, K, V, O, dO, dQ, dK, dV` (`F in {F32, BF16}`) and `w_eff, pad_penalty, d_weff` (`W in {F32, BF16}`) at global load/store while keeping ALL SMEM, dot-products, softmax, and `lse` in IEEE `f32`.
  - Accelerates ALL 3 modes: FP32 training (`F=F32, W=F32`), AMP-BF16 training (`F=BF16, W=F32`, keeping `pair_table` & `smolgen_proj` grads FP32), and pure `Cuda<bf16, i32>` inference (`F=BF16, W=BF16`). A/B won across every `(B, N)` shape (`N <= 64`), so BF16 FlashAttn stays enabled across all `N <= 64`.
- **Verification**:
  - Isolated parity vs FP64 across `N in [1, 7, 16, 17, 32, 48, 64]`, `H in [1, 4, 6]`, Tactical + Generic (`pb=1, 13, 32, 48, 64`), Static + Smolgen, OOB/negative codes, all-masked rows: FP32 `fwd=1.79e-7, dQ=1.14e-7, dK=1.26e-7, dV=1.79e-7, dWeff=1.19e-6`; AMP-BF16 `fwd=3.41e-3, grad=1.30e-2`; pure-BF16 `fwd=3.41e-3`; central finite-diff `max_fd=3.50e-5`.
  - Full `V4Model` parity (incl. active non-zero Smolgen LUT2/`smolgen_proj`, QAT, generic `pb=13/48`, `N=70` fallback, `.valid()`, pure `Cuda<bf16>`): FP32 `fwd=1.05e-3, grad=2.18e-5`, AMP-BF16 `fwd=1.61e-2, grad=2.44e-4`, pure-BF16 `3.91e-3`.

Synced RTX 5070 Ti (`sm_120`, 2 release runs, `AdCuda::sync` pre/post, grads consumed, `tactical_192x3, A=16`, separate-process peak VRAM delta):

| Training (`fwd+bwd`, min ms, R1 / R2) | Baseline (W24 FP32 / W23B BF16) | **Wave 28** | Speedup (R1 / R2) | Peak `s/s` | Separate-Process VRAM (Base → W28) |
|---|---:|---:|---:|---:|---|
| **`B=512 static_fp32 N=32`** | `20.28 / 20.11 ms` | **`18.25 / 18.57 ms`** | **`1.11× / 1.08×`** | `28,061` | — |
| **`B=512 static_fp32 N=64`** | `44.57 / 43.76 ms` | **`36.58 / 36.69 ms`** | **`1.22× / 1.19×`** | `13,998` | `4676 → 4504 MiB` (`-172 MiB`) |
| **`B=512 smolgen_fp32 N=32`** | `20.41 / 20.55 ms` | **`19.49 / 19.35 ms`** | **`1.05× / 1.06×`** | `26,463` | — |
| **`B=512 smolgen_fp32 N=64`** | `41.26 / 41.16 ms` | **`37.96 / 37.85 ms`** | **`1.09× / 1.09×`** | `13,527` | `4760 → 4504 MiB` (`-256 MiB`) |
| **`B=512 static_amp_bf16 N=32`** | `15.23 / 15.46 ms` | **`13.76 / 13.61 ms`** | **`1.11× / 1.14×`** | `37,612` | — |
| **`B=512 static_amp_bf16 N=64`** | `33.11 / 32.61 ms` | **`25.71 / 25.58 ms`** | **`1.29× / 1.27×`** | `20,016` | `4760 → 3480 MiB` (**`-1,280 MiB, -45%` dVRAM**) |
| **`B=512 smolgen_amp_bf16 N=32`** | `15.88 / 15.24 ms` | **`15.27 / 14.70 ms`** | **`1.04× / 1.04×`** | `34,837` | — |
| **`B=512 smolgen_amp_bf16 N=64`** | `30.02 / 29.09 ms` | **`26.95 / 27.54 ms`** | **`1.11× / 1.06×`** | `18,998` | `4760 → 3480 MiB` (**`-1,280 MiB, -45%` dVRAM**) |
| **`B=1024 static_fp32 N=32`** | `38.09 / 37.90 ms` | **`34.64 / 34.52 ms`** | **`1.10× / 1.10×`** | `29,666` | — |
| **`B=1024 static_fp32 N=64`** | `84.90 / 84.70 ms` | **`70.86 / 70.74 ms`** | **`1.20× / 1.20×`** | `14,475` | `10616 → 6552 MiB` (**`-4,064 MiB, -47%` dVRAM**) |
| **`B=1024 smolgen_fp32 N=64`** | `78.15 / 78.20 ms` | **`71.74 / 71.81 ms`** | **`1.09× / 1.09×`** | `14,273` | — |
| **`B=1024 static_amp_bf16 N=32`** | `26.46 / 26.93 ms` | **`24.05 / 23.44 ms`** | **`1.10× / 1.15×`** | `43,688` | — |
| **`B=1024 static_amp_bf16 N=64`** | `63.79 / 64.61 ms` | **`50.00 / 50.10 ms`** | **`1.28× / 1.29×`** | `20,479` | — |
| **`B=1024 smolgen_amp_bf16 N=64`** | `57.51 / 57.39 ms` | **`51.29 / 51.11 ms`** | **`1.12× / 1.12×`** | `20,036` | `10104 → 5956 MiB` (**`-4,148 MiB, -51%` dVRAM**) |
| **Combined `W28 + AMP-BF16 + V4FusedAdamW` (`B=512 N=64`, static / smolgen)** | `32.06 / 29.67 ms` (W23B+AdamW); `43.38 / 40.68 ms` (W24 FP32) | **`25.39 / 26.90 ms`** | **`1.26× / 1.10×`** (`1.71× / 1.51×` vs FP32) | **`20,166 / 19,035`** | Full step incl. AdamW + EMA |
| **Combined `W28 + AMP-BF16 + V4FusedAdamW` (`B=1024 N=64`, static / smolgen)** | `63.96 / 56.45 ms` (W23B+AdamW); `84.54 / 77.72 ms` (W24 FP32) | **`49.71 / 51.31 ms`** | **`1.29× / 1.10×`** (`1.70× / 1.51×` vs FP32) | **`20,598 / 19,959`** | Full step incl. AdamW + EMA |

| Pure `Cuda<bf16>` Inference (`A=32`, min ms, R1 / R2) | Wave 23B | **Wave 28** | Speedup (R1 / R2) | Peak `s/s` | Separate-Process VRAM |
|---|---:|---:|---:|---:|---|
| **`B=512 static N=16 / 32 / 64`** | `4.57 / 5.40 / 10.16 ms` | **`4.00 / 5.00 / 7.82 ms`** | **`1.14× / 1.08× / 1.30×`** | `127.9k / 102.5k / 65.5k` | — |
| **`B=512 smolgen N=16 / 32 / 64`** | `4.58 / 5.69 / 10.14 ms` | **`4.38 / 5.35 / 8.00 ms`** | **`1.05× / 1.06× / 1.27×`** | `117.0k / 95.8k / 64.0k` | — |
| **`B=1024 static N=16 / 32 / 64`** | `5.04 / 8.45 / 19.32 ms` | **`4.98 / 7.49 / 14.83 ms`** | **`1.01–1.09× / 1.13–1.14× / 1.30×`** | `205.7k / 136.7k / 69.1k` | `N=64`: `3652 → 3394 MiB` (`-258 MiB`) |
| **`B=1024 smolgen N=16 / 32 / 64`** | `5.44 / 8.53 / 19.02 ms` | **`5.23 / 7.71 / 14.96 ms`** | **`0.99–1.06× / 1.10–1.11× / 1.26–1.28×`** | `195.9k / 132.9k / 68.4k` | `N=64`: `3652 → 3396 MiB` (`-256 MiB`) |

---

## 30. Wave 32A — Native `W4Group32` Sparse MoE + `Layer0DeltaCache` on All 3 MoE Nets (CPU-Only)
- **What changed**:
  - **Native `W4Group32 / u7` Sparse MoE** (`crates/cortex-nn/src/v4_moe.rs`, re-exported in `lib.rs`): added `CpuV4W4MoeFfn`, `CpuV4W4MoeNet`, `CpuV4W4MoeScratch`, `CpuV4W4MoeNetScratch`, and `CpuV4W4MoeNetBatchScratch` reusing `pub(crate)` primitives from `v4_w4_vnni.rs` (`PackedW4Linear`, `PackedW4Group32Matrix`, `gemm_w4u7_*_gsum`, `quantize_activations_u7_gsum`, `rms_norm*_u7_gsum`, `swiglu_batch_u7_gsum`). Quantizes MoE FFN inputs to `(u7, scale, min, neg_gsum_x8)` once per layer, shares them across the shared expert and all routed experts (zero-copy fast path for `cnt == 1`), accumulates routed experts in strictly ascending `0..K` order, and compounds with Wave 22 final-layer `H[0]` pruning (`eval_value_only`, `eval_batch`), `forward_trunk_batch`, and `seed_keyed_trunk_slot`.
  - **Native `.cbin` v6 W4 Full-Model Serialization**: added `CBIN_V6_MOE_NET_FLAG_W4G32` (`1 << 1`) on `CORTEXM6` (`save_cbin_v6_w4_moe_net` / `load_cbin_v6_w4_moe_net` / `CpuV4W4MoeNet::load_cbin_v6` auto-detect), 100% backwards-compatible with existing FP32/VNNI `CORTEXM6` checkpoints, with strict schema hash, payload-size, flag cross-rejection, trailing-byte rejection, and byte-identical roundtrip.
  - **Exact `Layer0DeltaCache` on All 3 MoE Nets**: added `forward_trunk_incremental` and `eval_value_incremental` to `CpuV4MoeNet`, `CpuV4VnniMoeNet`, and `CpuV4W4MoeNet` reusing `layer0_delta_cache::Layer0DeltaCache`, compounding with Wave 22 final-layer `H[0]` pruning.
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace --all-targets`: 0 warnings, all unit & integration tests green.
  - **0 ULP bit-exact** parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`) on `CpuV4W4MoeFfn`, `CpuV4W4MoeNet` (single, `eval_value_only`, `forward_trunk_batch`, `eval_batch` incl. rollover, `seed_keyed_trunk_slot`, `.cbin` v6 W4 reload), and `Layer0DeltaCache` (`CpuV4VnniMoeNet` & `CpuV4W4MoeNet`; `<1e-5` on FP32 `CpuV4MoeNet`) across `L=1,2,3 × static/Smolgen × ±FiLM`.
  - `RUSTFLAGS="-C target-cpu=native -D warnings" cargo test --release -p cortex-nn --test v4_zero_alloc -- --test-threads=1`: **16/16 passed = 0 steady-state heap allocations**.

Zen-5 AVX-512 VNNI 2-run interleaved release benchmarks (`RUSTFLAGS="-C target-cpu=native"`, `v4_wave32a_w4_moe_and_delta_bench`, `192×3` MoE `K=8 top-2 128/128` = `2,682,839` params = `1.71×` dense `1,572,287` params):

| Footprint & Accuracy (64 states, `N=32, A=16`) | Dense W8 (`CpuV4VnniNet`) | MoE W8 (`CpuV4VnniMoeNet`) | **MoE W4 (`CpuV4W4MoeNet`)** | Ratio / Delta |
|---|---:|---:|---:|---|
| **Resident RAM** | `1,867,272 B` | `3,186,216 B` | **`1,974,696 B`** (`1,591,424 B` mats) | **`1.61×` smaller vs MoE W8** (`1.06×` Dense W8 for `1.71×` params) |
| **On-Disk `.cbin` v6** | — | `10,731,676 B` (FP32) | **`1,585,596 B`** (`W4G32`) | **`6.77×` compression** |
| **Quant Accuracy vs FP32 MoE** | — | `val_mae=0.00028`, `pol_cos=0.99913` | **`val_mae=0.00137`, `pol_cos=0.98605`** | `tok_mae=0.10614` vs `0.01977` |

| Throughput (`eval_batch`, `M=256`, R1 / R2 `us/state`) | Dense W8 | MoE W8 | **MoE W4** | Peak MoE W4 `states/s` | W4 vs MoE W8 |
|---|---:|---:|---:|---:|---:|
| **`N=16×B=16` (1T)** | `44.22 / 54.23` | `47.23 / 54.69` | **`55.87 / 58.97`** | `17,900` | `0.85–0.93×` |
| **`N=32×B=8` (1T)** | `142.57 / 110.94` | `130.05 / 111.86` | **`117.60 / 119.33`** | `8,503` | `0.94–1.11×` |
| **`N=64×B=4` (1T)** | `226.88 / 222.61` | `230.15 / 210.63` | **`213.64 / 243.77`** | `4,681` | `0.86–1.08×` |
| **`N=16×B=16` (16T)** | `5.44 / 7.29` | `5.31 / 6.98` | **`6.01 / 7.89`** | **`166,272`** | `0.88×` (`0.90–0.92×` Dense W8) |
| **`N=32×B=8` (16T)** | `11.59 / 14.74` | `10.54 / 14.85` | **`12.34 / 16.19`** | **`81,038`** | `0.85–0.92×` (`0.91–0.94×` Dense W8) |
| **`N=64×B=4` (16T)** | `41.81 / 32.11` | `41.59 / 31.68` | **`44.61 / 33.89`** | **`29,508`** | `0.93×` (`0.94–0.95×` Dense W8) |

| `Layer0DeltaCache` (`eval_value_incremental` vs `eval_value_only`, R1 / R2 `us/state`) | Full | `k=1` dirty | `k=2` dirty | `k=4` dirty | Best Speedup |
|---|---:|---:|---:|---:|---:|
| **`N=16` FP32 / W8 / W4 MoE (R2)** | `136.26 / 51.75 / 51.02` | **`119.08 / 47.13 / 46.57`** | `126.39 / 48.33 / 48.06` | `128.05 / 48.79 / 48.82` | **`1.14× / 1.10× / 1.10×`** (`1.21×` W4 R1) |
| **`N=32` FP32 / W8 / W4 MoE (R2)** | `238.06 / 96.83 / 105.36` | `226.35 / 98.84 / 97.19` | `227.29 / 89.44 / 95.63` | `228.54 / 88.57 / 92.17` | **`1.13× / 1.15× / 1.14×`** (R1–R2) |
| **`N=64` FP32 / W8 / W4 MoE (R2)** | `470.96 / 198.24 / 211.72` | **`419.70 / 185.09 / 195.87`** | `424.51 / 187.45 / 198.66` | `421.18 / 186.30 / 196.71` | **`1.17× / 1.26× / 1.23×`** (R1–R2) |

---

## 31. Wave 32B — CPU AVX-512 Small-LUT `vpermps`, Direct-Dispatch Register-Resident `d_ff=128` SwiGLU & `d={96,128}` RMSNorm, and Zero-Overscan `ReplayRing::pack_picked`

Applied `Measure -> Read ASM -> Change -> Measure` across `crates/cortex-nn/src/{simd.rs, v4_vnni.rs}` and `crates/cortex-train/src/replay.rs` on AMD Ryzen 7 9800X3D (`RUSTFLAGS="-C target-cpu=native"`), keeping every proven speedup and reverting non-winning sub-parts:

- **Kept — `load_bias_16` `vpermps` (`_mm512_permutexvar_ps`) Small-LUT Fast Path (`lut_entries <= 16`) (`simd.rs`)**:
  - `preload_small_lut<BIAS_MODE>` loads `lut1` (and pre-blends `g1*lut1 + g2*lut2` for Smolgen) **once per head** into a single ZMM using fault-suppressing `_mm512_maskz_loadu_ps(u16::MAX >> (15 - max_code), ...)` (zero OOB reads even at `lut_entries == 1` on the last head).
  - Inside `load_bias_16<BIAS_MODE, true>`, `_mm512_permutexvar_ps` / `_mm512_maskz_permutexvar_ps` replaces 1–2× `vgatherdps` (+ per-chunk Smolgen `vmulps + vfmadd213ps`) with a single 3-cycle lane permute (**0 ULP bit-exact** across `lut_entries in 1..=16`, static & Smolgen, OOB & `u32::MAX` codes).
  - Accelerates both `self_attend_v4` (`1.15×–1.35×` static, **`1.34×–1.71×`** Smolgen) and `self_attend_v4_query0` (`1.04×–1.14×` static, **`1.16×–1.24×`** Smolgen), lifting PoE-like `pair_buckets=16` Smolgen `128×2` `N=64` end-to-end `eval_value_only` from `53.65 -> 48.12 µs` (**`1.11×`**).
- **Kept — Zero-Overscan `ReplayRing::pack_picked` & `SiblingPairReplay::pack_pairs` (`replay.rs`)**:
  - Replaced full-buffer `reset_zero_buf` (`clear() + resize(len, 0.0)`, which wiped ~5–10 MiB before immediately overwriting valid rows) with safe `ensure_buf_len` (`if buf.len() < len { buf.resize(len, 0.0) } else { buf.truncate(len) }`) plus per-row tail-only `.fill(0.0)` over `[valid..row_len]` across all 10 `ReplayBatch` and 3 `SiblingPairBatch` buffers.
  - Verified **100% bitwise identical** (`to_bits()`) under quiet-NaN-poisoned reused batches across `n_ent=0`, `n_act=0`, short slices, and shape changes, with **0 steady-state heap allocations** (`replay_zero_alloc`).
- **Kept — Direct-Dispatch Register-Resident AVX-512 `swiglu_batch_u7` (`d_ff == 128`) & `rms_norm[_film]_batch_u7` (`d in {96, 128, 192}`) (`v4_vnni.rs`)**:
  - Dispatches directly from `rms_norm[_film]_batch_u7` / `swiglu_batch_u7` into per-dimension specializations (eliminating double Windows x64 ABI `xmm6..xmm15` save/restore frames).
  - `avx512_vnni_swiglu_reg128`: 8 explicit ZMMs (`0` loop spills, calling `simd::avx512::silu_zmm_x2`) accelerates every MoE expert (`1.00×–1.08×` min / `1.01×–1.14×` med under load; `1.05×–1.15×` across contended runs).
  - `avx512_vnni_rms_norm_reg<6|8|12, FILM>`: exact `sum_sq_zmm` 4-acc + tail order, **0 ULP bit-exact** across all 4 `VnniBackend`s (`Scalar == Avx2 == AvxVnni == Avx512Vnni`), winning `1.01×–1.07×` (`norm`) and `1.04×–1.19×` (`norm+film`) on `d in {96, 128}`.
- **Reverted after ASM + Interleaved A/B (No Gain)**:
  - `swiglu_batch_u7` `d_ff == 256` (16 ZMMs): `silu_zmm_x2` holds ~18 live constants/temps, causing 2 ZMM loop spills (or stack `[__m512; 16]` zero-init if looped) and noisy `0.99×–1.08×` vs 4-wide L1D `row_buf`.
  - `rms_norm[_film]_batch_u7` `d in {160, 256}`: LLVM LICM hoisted all `gamma` (`10..16` ZMMs, `30..48` ZMMs with FiLM) onto `%rsp` before the batch loop, regressing `0.93×–0.99×` vs L1D `row_buf`.
  - `attend_query0_head` register-resident softmax (`n <= 64`): Zen-5 Store-to-Load Forwarding already serves 1–4 `probs_ptr` cache lines (`64–256 B`) from the store queue, while unrolling 4× `dot4_hd32_zmm` + `exp_neg_zmm` regressed `0.85×–0.95×` at `N=32/48/64` (`~1.00×` at `N=16`). Kept compact `attend_query0_head` with `vpermps` small-LUT fast path.

2-run Zen-5 interleaved release A/B summary (`RUSTFLAGS="-C target-cpu=native"`, min / med µs):

| Microbenchmark / End-to-End | Baseline (`old` / `gather`) | **Wave 32B** | Speedup (R1 / R2) |
|---|---:|---:|---:|
| **`self_attend_v4` static `lut=16` (`N=16 / 32 / 48 / 64`)** | `1.86 / 5.84 / 12.53 / 21.48` | **`1.62 / 4.99 / 9.70 / 16.36`** | **`1.15–1.31×` / `1.16–1.35×`** |
| **`self_attend_v4` Smolgen `lut=16` (`N=16 / 32 / 48 / 64`)** | `2.20 / 7.52 / 15.41 / 27.19` | **`1.64 / 5.02 / 9.59 / 16.17`** | **`1.34–1.68×` / `1.34–1.71×`** |
| **`self_attend_v4_query0` static / Smolgen `N=64` (`lut=16`)** | `0.860 / 0.995` | **`0.828 / 0.834`** | **`1.04–1.06×` / `1.19–1.24×`** |
| **PoE `pair_buckets=16` `128×2` `N=64` (`eval_value_only`, static / Smolgen)** | `49.67 / 53.65` | **`48.03 / 48.12`** | **`1.03×` / `1.11×`** |
| **`rms_norm_film_batch_u7` (`d=96 / d=128`, `n=64`)** | `1.593 / 1.821` (R2: `1.651 / 2.337`) | **`1.525 / 1.726`** (R2: `1.538 / 1.965`) | **`1.04–1.05×` / `1.07–1.19×`** |
| **`swiglu_batch_u7` `d_ff=128` (`n=64`, MoE experts)** | `2.288` (R2: `2.975`) | **`2.284`** (R2: **`2.743`**) | **`1.00×` (med `1.01×`) / `1.08×` (med `1.14×`)** |
| **`ReplayRing::pack_picked` (`B=512, max_n=64, ed=80`, `n_ent=16 / 32 / 48`)** | `287.1 / 343.5 / 400.0` | **`164.1 / 181.8 / 203.4`** | **`1.73–1.97×` / `1.75–1.97×`** (med **`2.00×`**) |

---

## 32. Wave 32C — CPU MoE `norm2` + Residual Memory-Pass Fusion & W4 Register-Resident `d_ff=128` SwiGLU / `d={96,128}` RMSNorm

Applied `Measure -> Read ASM -> Change -> Measure` across `crates/cortex-nn/src/{v4_moe.rs, v4_vnni.rs, v4_w4_vnni.rs}` on AMD Ryzen 7 9800X3D (`RUSTFLAGS="-C target-cpu=native"`), keeping every proven speedup and pivoting/reverting sub-parts where ASM + A/B exposed Zen-5 bottlenecks:

- **Kept — Direct-Dispatch Register-Resident AVX-512 `swiglu_batch_u7_gsum` (`d_ff == 128`) & `rms_norm[_film]_batch_u7_gsum` (`d in {96, 128}`) (`v4_w4_vnni.rs`)**:
  - `quant_u7_gsum::avx512::swiglu_reg128`: 8 explicit ZMMs, **`0` ZMM/YMM spills** (`subq $152, %rsp`), `4× vpsadbw` inline `neg_gsum_x8` — exact W4 counterpart of Wave 32B's `avx512_vnni_swiglu_reg128`, accelerating every W4 MoE expert (`1.02–1.03×` idle, `1.07–1.12×` under load; med up to `1.08×`).
  - `quant_u7_gsum::avx512::rms_norm_reg<6|8, FILM>` (`d in {96, 128}`): direct-dispatched with exact `sum_sq_zmm` 4-acc + tail order (**0 ULP bit-exact** across all 4 `VnniBackend`s), winning **`1.02–1.08×`** (`d=128`: `2.183 -> 2.036 us`, `8.677 -> 8.025 us`).
  - **Bug fix caught by Wave 32C tests**: fixed a pre-existing tail-zeroing omission in `quant_u7_gsum::{avx512,avx2}::quantize_row_known_scale_inline` when `d_in % 32 == 0 && k_pad32 > d_in` (padding bytes `d_in..k_pad32` were skipped because `if i < k_pad32` was nested inside `if i < d_in`).
- **Kept — 24 KiB L1D-Tiled `rms_norm[_film]_batch_fp32_and_u7[_gsum]` (`v4_vnni.rs`, `v4_w4_vnni.rs`)**:
  - Produces both exact FP32 `norm2` (for the FP32 MoE router) and quantized `(u7, scale, min[, neg_gsum_x8])` in `tile_rows = (6144 / d).max(16)` chunks (`24 KiB`, 100% resident in L1D even under 2-way SMT with zero extra call overhead for small `n`).
  - **Why L1D-tiled beat single-row register-resident `norm+quant` (`1.3–1.4×` faster!)**: ASM + A/B revealed that fusing `sum_sq -> vsqrtss+vdivss -> norm -> min/max+vdivss -> u7` into a single 200-uop loop body serialized both horizontal reductions per row and triggered LLVM LICM gamma+FiLM stack copies, regressing `0.65–0.90×` vs two short ROB-overlapped loops! L1D-tiling preserves full multi-row ROB overlap while eliminating L2 rereads at `M=256` (`1.03–1.10×`, 0 ULP bit-exact across all 4 `VnniBackend`s).
- **Kept — `forward_add_residual_prequant` on `CpuV4VnniMoeFfn` & `CpuV4W4MoeFfn` Wired Across All 5 Sites per Net (`v4_moe.rs`)**:
  - Consumes pre-quantized `(u7, scale, min[, neg_gsum_x8])` + FP32 router input, fuses shared-expert `down` directly into `h_buf` via `gemm_w8u7_add_residual` / `gemm_w4u7_add_residual_gsum`, adds `cnt == 1` zero-copy fast path to `CpuV4VnniMoeFfn` (matching W4), and scatters routed experts directly into `h_buf` in ascending `0..K` order — eliminating `[M, D]` `ffn_out` write + `simd::add_inplace` (`588 KiB/layer` at `M=256, D=192`) across `forward_trunk`, `eval_value_only`, `forward_trunk_batch`, `eval_batch`, and `Layer0DeltaCache` (`forward_trunk_incremental` / `eval_value_incremental`).
- **Reverted after ASM + Interleaved A/B**:
  - Single-row register-resident `rms_norm_reg<..., WRITE_FP32=true>` (`0.65–0.90×` due to serial ROB latency chains + LICM spills; replaced by 24 KiB L1D-tiling above).
  - W4 `rms_norm_reg<12>` (`d=192`): ASM showed `subq $2488, %rsp` with `72` ZMM LICM gamma+FiLM stack spills, regressing `0.95–0.98×` vs L1D `row_buf` (`d=192` now takes `row_buf`).
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` & `cargo test --workspace --all-targets`: 0 warnings, all tests green.
  - **0 ULP bit-exact** parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`) on all W8/W4 norm/SwiGLU/MoE FFN/net paths, and `<= 1e-5` parity vs old `forward + add_inplace`.
  - `RUSTFLAGS="-C target-cpu=native -D warnings" cargo test --release -p cortex-nn --test v4_zero_alloc -- --test-threads=1`: **16/16 passed = 0 steady-state heap allocations**.

2-run Zen-5 interleaved release A/B summary (`RUSTFLAGS="-C target-cpu=native"`):

| Benchmark (`min` / `med` µs, R1 & R2) | Baseline (`old` / `b605a4d`) | **Wave 32C** | Speedup / Notes |
|---|---:|---:|---|
| **`W4 swiglu_batch_u7_gsum` `d_ff=128` (`n=64 / 256`)** | `2.742 / 10.537` (R2: `2.727 / 11.644`) | **`2.675 / 10.312`** (R2: **`2.644 / 11.582`**) | **`1.02–1.03×`** (`med 1.02–1.07×`; `1.07–1.12×` under load; `0` spills) |
| **`W4 rms_norm[_film]_batch_u7_gsum` `d=96 / 128` (`n=64`)** | `1.873 / 2.183` (FiLM `d=128`: `2.244`) | **`1.800 / 2.036`** (FiLM `d=128`: **`2.109`**) | **`1.04–1.08×`** (`d=128` `n=256`: `8.677 -> 8.025`, **`1.08×`**) |
| **`W8 rms_norm[_film]_batch_fp32_and_u7` `d=192` (`n=256`)** | `8.152 / 9.914` (R2: `7.702 / 9.849`) | **`7.848 / 9.444`** (R2: **`7.484 / 9.461`**) | **`1.03–1.05×`** (`d=128` R2: `5.397 -> 5.014`, **`1.08×`**) |
| **`W4 rms_norm[_film]_batch_fp32_and_u7_gsum` `d=128` (`n=256`)** | `6.499 / 7.693` (R2: `11.803 / 13.542`) | **`5.913 / 7.189`** (R2: **`11.417 / 13.107`**) | **`1.03–1.10×`** (`med 1.06–1.13×`) |
| **Isolated MoE Layer (`norm2+FiLM + FFN + res`, `T=32 / 64 / 256`)** | W8 `22.23 / 43.42 / 173.58`; W4 `47.04 / 185.62` | **W8 `21.44 / 42.75 / 168.97`; W4 `46.79 / 183.40`** | **`1.01–1.04×`** purely from fusion (on top of `swiglu_reg128`) |
| **E2E `CpuV4W4MoeNet` 1T `eval_batch` `N=16×B=16` (`M=256`)** | `53.05 µs` (`18.8k s/s`) | **`47.22 µs`** (**`21.2k s/s`**) | **`1.12×`** (`1T VAL0 W4/DenseW8`: `0.78 -> 0.85×` @ `N=16`, `0.80 -> 0.86×` @ `N=64`) |
| **E2E `CpuV4VnniMoeNet` 16T `eval_batch` `N=16×B=16` (`M=256`)** | `9.82 / 5.70 µs` (`1.00–1.01×` Dense W8) | **`6.30 / 5.60 µs`** (**`178.6k s/s`**) | **`1.11× / 1.19×` faster than unchanged Dense W8** (`6.67 µs` same run) |

---

## 33. Wave 31A — GPU/Burn Sparse MoE Acceleration (Wave 23B `BF16` AMP + Pure `Cuda<bf16>` + Wave 28 Fused `PairBias` FlashAttention) & `H=6` Smolgen Fallback `pad_h` Fix (`v4_moe_burn.rs`, `v4_burn.rs`)

Ported Wave 23B (`amp_bf16`, `with_amp_bf16`/`set_amp_bf16`, `ensure_backend_dtype`, explicit `(device, backend_float_dtype::<B>())`, eager `init_linear`, `to_backend_model`, `cast_to_bf16_inference`, FP32 norms/FiLM/heads/softmax) and Wave 28 (`can_fused_flash_pair_bias`, `try_fused_flash_pair_bias_attn_bnhd`, `forward_trunk_fused_pair_bias`) into `V4MoeModel` / `V4MoeTransformerBlock` / `V4MoeFfn` while fixing Burn 0.21's unpadded `H=6` Smolgen fallback matmul bug in both `v4_burn.rs` and `v4_moe_burn.rs` (zero new dependencies, zero `.cbin` / `V4MoeConfig` changes):

- **Sparse MoE `BF16`/`FP32` Precision Invariants (`v4_moe_burn.rs`)**:
  - `V4MoeFfn::compute_routing_device` keeps router GEMM + bias, `sigmoid`, `routing_bias` (`DType::F32`), `select_top_k_mask_device`, `entity_mask` validity, `counts_dev`, `denom.clamp_min(1e-20f32)`, and `weights` strictly in `DType::F32` — promoting inputs/weights on pure `Cuda<bf16, i32>` so `counts_dev` stays exact above `256` (verified at odd count `307`) and `1e-20` never underflows.
  - `V4MoeFfn::eval_experts_fused` runs `w_gates` / `w_ups` / `w_dns` GEMMs and `silu(gate) * up` in `BF16` under AMP-BF16 or pure `Cuda<bf16, i32>` (concatenating expert weights before a single cast, casting FP32 `weights_all` → `BF16` before combine multiply, and casting output `BF16` → `F32` in AMP-BF16; supports both `shared_d_ff == expert_d_ff` and `shared_d_ff != expert_d_ff`).
  - Zero host syncs preserved across all device-resident paths (`v4_moe_forward_device_static_zero_host_sync_audit` extended to cover `forward_device_opts`, `smolgen_pair_bias_factorized`, `forward_with_fused_pair_bias`, and `forward_trunk_fused_pair_bias`).
- **Burn 0.21 `cubek-matmul` `N > 64` Unpadded `H=6` Smolgen Fallback Bugfix (`v4_burn.rs`, `v4_moe_burn.rs`)**:
  - Right-pads `w_eff.swap_dims(1, 2)` from `n_heads` to `pad_h = n_heads.div_ceil(16) * 16` before `indicator.matmul(...)` and slices `0..n_heads` after in both `V4TransformerBlock::smolgen_pair_bias_factorized_opts` and `V4MoeTransformerBlock::smolgen_pair_bias_factorized` (`N <= 64` CUDA uses Wave 28's fused in-kernel PairBias).
  - Eliminated the `3.24e-1` numerical corruption bug: FP32 parity vs `CpuV4Net` / `CpuV4MoeNet` is now **`2.97e-4` / `3.45e-4`** at `N=32` forced fallback and **`2.60e-4` / `3.11e-4`** at `N=70` (`AMP-BF16` `2.61e-3..3.42e-2`, finite non-zero grads on `pair_table_dyn` & `smolgen_proj`).
- **Verification**:
  - `NdArray` `amp_bf16=true` fallback is bit-exact (`0.0` diff) vs FP32, `to_backend_model` roundtrip bit-exact, `N=70` Smolgen `< 1e-4` vs `CpuV4Net` / `CpuV4MoeNet`.
  - CUDA (`--release --features gpu-cuda --lib -- --test-threads=1`): FP32+W28 `hl <= 3.72e-4, pol <= 2.98e-4`; AMP-BF16+W28 exact-route `hl <= 3.03e-3, pol <= 2.12e-3, q <= 2.04e-3` with finite non-zero FP32 grads on every block/router/expert/pair-table; pure `Cuda<bf16, i32>` exact-route `hl <= 6.02e-3, pol <= 3.15e-3`, exact odd `counts_dev = 307 > 256`; 5-step `V4FusedAdamW` + AMP-BF16 + W28 loss strictly decreases (`0.0978 → 0.0395` static, `0.1195 → 0.0197` Smolgen).

Synced RTX 5070 Ti (`sm_120`, 2 warm release runs, `AdCuda::sync` / `Cuda::sync` pre/post, `V4MoeModel` `192×3, K=8, top_k=2, 128/128, 2.68M` params, `B=512, A=16`, separate-process `nvidia-smi` VRAM delta):

| Training (`fwd+bwd+V4FusedAdamW`, R1 / R2) | Baseline `FP32+W24` | `FP32+W28` | **W31A `AMP-BF16+W28`** | Speedup (`Base → W31A`) | Peak `samp/s` | Separate-Process dVRAM (`Base → W31A`) |
|---|---:|---:|---:|---:|---:|---|
| **`static N=16`** | `22.00 / 30.66 ms` | `21.69 / 22.40 ms` | **`17.87 / 18.67 ms`** | **`1.23× / 1.64×`** | **`28,645`** | — |
| **`static N=32`** | `35.82 / 37.23 ms` | `33.99 / 35.33 ms` | **`28.03 / 28.15 ms`** | **`1.28× / 1.32×`** | **`18,268`** | `3,221 → 1,639 MiB` (**`-1,582 MiB, -49%`**) |
| **`static N=64`** | `70.48 / 72.06 ms` | `63.07 / 64.84 ms` | **`48.90 / 50.46 ms`** | **`1.44× / 1.43×`** | **`10,471`** | `4,984 → 3,345 MiB` (**`-1,639 MiB, -33%`**) |
| **`smolgen N=16`** | `23.02 / 23.83 ms` | `22.40 / 23.07 ms` | **`19.17 / 19.52 ms`** | **`1.20× / 1.22×`** | **`26,704`** | — |
| **`smolgen N=32`** | `37.36 / 37.73 ms` | `35.53 / 36.68 ms` | **`28.82 / 30.50 ms`** | **`1.30× / 1.24×`** | **`17,766`** | — |
| **`smolgen N=64`** | `70.99 / 72.60 ms` | `64.21 / 65.87 ms` | **`50.86 / 52.31 ms`** | **`1.40× / 1.39×`** | **`10,067`** | `4,808 → 3,372 MiB` (**`-1,436 MiB, -30%`**) |

| Pure Inference (`B=512, A=16`, R1 / R2) | `Cuda<f32>` + W24 | **W31A `Cuda<bf16>` + W28** | Speedup (R1 / R2) | Peak `samp/s` | Separate-Process dVRAM (`F32 → BF16`) |
|---|---:|---:|---:|---:|---|
| **`static N=16`** | `6.62 / 7.05 ms` | **`5.85 / 6.23 ms`** | **`1.13× / 1.13×`** | **`87,490`** | — |
| **`static N=32`** | `10.53 / 10.68 ms` | **`7.57 / 7.78 ms`** | **`1.39× / 1.37×`** | **`67,621`** | — |
| **`static N=64`** | `20.87 / 21.32 ms` | **`12.32 / 12.58 ms`** | **`1.69× / 1.69×`** | **`41,555`** | `1,872 → 1,570 MiB` (`-302 MiB`) |
| **`smolgen N=16`** | `6.88 / 7.04 ms` | **`6.40 / 6.39 ms`** | **`1.08× / 1.10×`** | **`80,079`** | — |
| **`smolgen N=32`** | `10.95 / 11.23 ms` | **`8.01 / 8.08 ms`** | **`1.37× / 1.39×`** | **`63,911`** | — |
| **`smolgen N=64`** | `21.72 / 22.22 ms` | **`12.60 / 12.85 ms`** | **`1.72× / 1.73×`** | **`40,644`** | `1,569 → 1,571 MiB` (pool parity) |

---

## 34. Wave 31B — GPU/Burn Fused Dual-Dtype `{F32, BF16}` SwiGLU, MoE Weighted-SwiGLU & `[ResidualAdd] + RMSNorm + [FiLM] + [Cast->BF16/F32]` CubeCL CUDA Kernels (`v4_cuda_kernels.rs`, `v4_burn.rs`, `v4_moe_burn.rs`)

Eliminated the remaining `burn-fusion` barriers and BF16 fallback gaps across sub-layer transitions and SwiGLU FFNs in **both** `V4Model` (`1.57M`) and `V4MoeModel` (`2.68M`) via three custom CubeCL `#[cube]` CUDA kernels (0 new deps, 0 `.cbin` / config changes, 0 host syncs):

- **Kernel #3 (Generalized) — Dual-Dtype `{F32, BF16}` SwiGLU (`try_fused_swiglu`)**:
  - Generalized via `<F: Float, N: Size>` + `#[define(F)] _dt: StorageType` using 128-bit `Vector<bf16, 8>` / `Vector<f32, 4>` loads/stores (`4/2/1` fallback) with exact IEEE `f32` internal `silu(g) * u` forward & analytic backward across `AdCuda`, `Cuda`, and pure `Cuda<bf16, i32>` (`0.00e0` error on BF16 rounded inputs; `9.54e-7` fwd / `4.77e-7` grad on FP32).
  - Alone yields **`1.01–1.06×`** on `V4Model` training and **`1.03–1.31×`** on pure `Cuda<bf16>` inference.
- **Kernel #6 — Fused MoE Weighted-SwiGLU (`try_fused_moe_weighted_swiglu`)**:
  - Computes `F(silu(gate[t, e, c]) * up[t, e, c] * w_f32[t, e])` with `prepend_one` folding the shared expert (`e == 0`, implicit `w = 1.0`) directly into routed slots (`e >= 1`, `weights[t, e - 1]`), eliminating `[T, K+1, e_ff]` `swiglu` intermediates, `Tensor::ones`, `Tensor::cat`, and `weights.cast(BF16)`.
  - Forward short-circuits `w == 0.0` rows without reading `gate`/`up` or evaluating `exp()` (skipping 66% of MoE expert rows for `K=8, top_k=2`); backward accumulates exact FP32 `d_w[t, k]` via single-pass warp `plane_sum` (0 atomics; `4.77e-7` fwd, `1.43e-6` `d_w`, `4.36e-5` central FD).
  - Alone yields **`1.03–1.07×`** on `V4MoeModel` training and drives the massive **`-1.31..-1.44 GiB` (`-38%..-41%`)** training VRAM reduction at `N=64`.
- **Kernel #7 — Fused `[ResidualAdd(BF16/F32->F32)] + RMSNorm + [FiLM] + [Cast->BF16/F32]` (`try_fused_res_rmsnorm_film`, `try_fused_rmsnorm_film`, `try_fused_res_rmsnorm_only`, plus dual-dtype `try_fused_rmsnorm`)**:
  - Eliminates `o_proj`/`down`/`moe` BF16→F32 output casts (`linear_forward_3d_impl(..., out_bf16)`), residual add, `V4RmsNorm`, FiLM `(1 + fg) * h + fb`, and F32→BF16 activation casts across every sub-layer boundary (including pure `Cuda<bf16, i32>` `V4RmsNorm`!).
  - Register-resident `D <= 256` forward (0 reloads of `x`/`res`; dedicated branchless `D == 192` tier; skips `x_sum` write on `final_norm` inference) + single-pass CTA-per-batch backward fusing `d_x`, complete `d_film[b, 0..2D]`, and `d_gamma_partials[b, 0..D]` using algebraic factorization `A[b, c] = Σ_n dy * inv_r * x_sum` (`d_fg = gamma * A`, `d_gamma_partial = (1 + fg) * A`, 30 FP32 regs/thread, 0 spills, 0 atomics; `4.77e-7` fwd, `3.81e-6` grad, `8.01e-5` central FD).
  - Preserves exact **Smolgen invariant** by returning `(x_sum, y)` so Smolgen reads pre-`norm1` `h0 = x_sum[:, 0:1, :]`, and keeps `V4MoeFfn` router strictly FP32 (`out_bf16 = false` on `norm2` under AMP-BF16).
  - Alone yields **`1.04–1.09×`** on training and **`1.06–1.20×`** on pure `Cuda<bf16>` inference.
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `burn-ndarray` `v4_moe` (16+4 pass, `v4_moe_forward_device_static_zero_host_sync_audit` pass), `v4_burn_amp_bf16`, and release `gpu-cuda` `--no-run` (`0` warnings).
  - CUDA parity: `wave31b_isolated_fp64_and_fd_parity`, `wave31b_full_v4_model_parity`, `wave31b_cuda_v4_moe_parity`, `wave20_individual_kernel_fwd_bwd_and_valid_parity`, and `wave28_full_v4_model_parity_across_all_modes_and_seq_lens` all PASS.

Synced RTX 5070 Ti (`sm_120`, 2 warm release interleaved A/B runs + separate-process `nvidia-smi` VRAM deltas, `B=512, A=16`, `AMP-BF16 + W28 + V4FusedAdamW` & pure `Cuda<bf16>`):

| Benchmark (`B=512, A=16`, min / med ms) | Baseline (`W28`/`W31A`) | **Wave 31B (`all`)** | Speedup (med / iso) | Peak `samp/s` | Separate-Process dVRAM (`N=64`) |
|---|---:|---:|---:|---:|---|
| **`V4Model` Train `static N=16`** | `12.40 / 13.71 ms` | **`11.66 / 12.16 ms`** | **`1.13×`** | **`43,911`** | — |
| **`V4Model` Train `static N=32`** | `16.11 / 17.13 ms` | **`15.23 / 15.52 ms`** | **`1.10×`** | **`33,618`** | — |
| **`V4Model` Train `static N=64` (iso)** | `25.41 ms` | **`23.24 ms`** | **`1.09×`** | **`22,033`** | `1,608 → 1,349 MiB` (**`-259 MiB, -16.1%`**) |
| **`V4Model` Train `smolgen N=16`** | `13.55 / 14.90 ms` | **`12.85 / 13.53 ms`** | **`1.10×`** | **`39,844`** | — |
| **`V4Model` Train `smolgen N=32`** | `17.96 / 18.27 ms` | **`15.52 / 17.00 ms`** | **`1.07×`** (`1.16×` min) | **`32,990`** | — |
| **`V4Model` Train `smolgen N=64`** | `27.27 / 27.41 ms` | **`24.68 / 24.96 ms`** | **`1.10×`** | **`20,746`** | `1,582 → 1,349 MiB` (**`-233 MiB, -14.7%`**) |
| **`V4Model` Pure `BF16` `static N=16 / 32 / 64(iso)`** | `5.61 / 6.59 / 9.11 ms` | **`4.67 / 6.07 / 7.70 ms`** | **`1.20× / 1.09× / 1.18×`** | **`66,463`** (`N=64`) | `552 → 550 MiB` (pool parity) |
| **`V4Model` Pure `BF16` `smolgen N=16 / 32 / 64`** | `6.28 / 5.70 / 8.66 ms` | **`5.13 / 5.15 / 8.12 ms`** | **`1.23× / 1.11× / 1.07×`** | **`115,315`** (`N=16`) | — |
| **`V4MoeModel` Train `static N=16`** | `18.90 / 19.91 ms` | **`17.16 / 18.00 ms`** | **`1.11×`** | **`29,837`** | — |
| **`V4MoeModel` Train `static N=32`** | `27.94 / 28.68 ms` | **`24.98 / 25.73 ms`** | **`1.11×`** | **`20,496`** | — |
| **`V4MoeModel` Train `static N=64` (R1 / R2)** | `49.82 / 50.18 ms` | **`44.48 / 45.07 ms`** (min `43.92`) | **`1.12× / 1.11×`** | **`11,658`** | `3,471 → 2,036 MiB` (**`-1,435 MiB, -41.3%`**) |
| **`V4MoeModel` Train `smolgen N=16`** | `20.41 / 21.54 ms` | **`19.20 / 20.22 ms`** (R2 min `18.21`) | **`1.07×`** | **`28,116`** | — |
| **`V4MoeModel` Train `smolgen N=32`** | `28.60 / 30.18 ms` | **`25.85 / 27.17 ms`** | **`1.11×`** | **`19,807`** | — |
| **`V4MoeModel` Train `smolgen N=64` (R1 / R2)** | `51.41 / 51.54 ms` | **`46.91 / 46.30 ms`** (min `44.61`) | **`1.10× / 1.11×`** | **`11,477`** | `3,460 → 2,150 MiB` (**`-1,310 MiB, -37.9%`**) |
| **`V4MoeModel` Pure `BF16` `static N=64(iso)` / `smolgen N=16`** | `16.59 / 8.59 ms` | **`15.97 / 7.73 ms`** | **`1.04× / 1.11×`** | **`32,055` / `69,945`** | `1,534 → 1,553 MiB` (pool parity) |

---

## 35. Wave 33B — Standalone Safe Zero-Alloc Quantized Dense Linear Primitives (`QuantLinearW8`, `QuantLinearW4`, `QuantLinearScratch`)

- **Goal**: Expose the crate's bit-exact `W8/u7` (`PackedI8Matrix`) and native `W4Group32/u7` (`PackedW4Group32Matrix`) VNNI kernels as standalone, zero-`unsafe`, zero-allocation dense linear primitives (`crates/cortex-nn/src/dense_quant.rs`, re-exported from `cortex_nn`) for non-V4 MLPs and embeddings (ItemForge `768 -> 1344 -> 32` batch=1 GEMV; CodeDungeon `96 -> 128 -> 48` batch=1..64 motion MLP) with zero transformer overhead.
- **API**:
  - `QuantLinearScratch`: caller-owned reusable `u7` / `x_scale` / `x_min` / `x_neg_gsum` scratch (`for_dims`, `ensure_capacity` with `#[cold] #[inline(never)]` grow path, `quantize_w8`, `quantize_w4`, plus `*_with_backend` for parity tests) allowing shared-input multi-projection layers to quantize once and reuse across projections.
  - `QuantLinearW8` & `QuantLinearW4`: symmetric API (`try_from_f32_row_major`, `from_f32_row_major`, `in_dim`, `out_dim`, `ram_bytes`, `forward`, `forward_add_residual`, `forward_prequant`, `forward_prequant_add_residual`, plus `*_with_backend` guarded by runtime CPU feature checks).
- **Verification**:
  - **0 `unsafe`** in `crates/cortex-nn/src/dense_quant.rs`; **0 kernel edits** to `v4_vnni.rs` / `v4_w4_vnni.rs`.
  - **0-ULP bit-exact `to_bits()` parity** across all 4 `VnniBackend`s (`Scalar == Avx2 == AvxVnni == Avx512Vnni`) across `rows ∈ {1, 3, 7, 16, 64}`, `in_dim ∈ {13, 32, 96, 768}`, `out_dim ∈ {7, 32, 48, 64, 128, 1344}`, with/without bias, direct + residual + prequant.
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --all-targets`, and `cargo test --release -p cortex-nn --test v4_zero_alloc` (**17/17 = 0 heap allocations**, incl. `quant_linear_w8_and_w4_zero_heap_allocations` on ItemForge `768->1344 b=1` and CodeDungeon `96->128 b=64`).

Zen-5 AMD Ryzen 7 9800X3D (`RUSTFLAGS="-C target-cpu=native"`, 2 interleaved release runs, `FP32` = `simd::gemm_packed64` AVX-512F+FMA vs `QuantLinearW8` & `QuantLinearW4` AVX-512 VNNI **including `u7` activation quantization**):

| Shape (`rows × in → out`) | FP32 p50 (R1 / R2) | **W8 p50 (R1 / R2)** | **W8 Speedup** | **W4 p50 (R1 / R2)** | **W4 Speedup** | RAM (`FP32 → W8 / W4`) | MAE / Cos (`W8` \| `W4`) |
|---|---:|---:|---:|---:|---:|---|---|
| **ItemForge `1 × 768 → 1344`** | `37.33 / 37.04 us` (p95 `51.06 / 46.72`) | **`8.68 / 8.66 us`** (p95 `9.85 / 9.44`) | **`4.30× / 4.28×`** | **`5.13 / 5.32 us`** (p95 `6.90 / 6.80`) | **`7.28× / 6.96×`** | `4.13 MB → 1.05 MB (3.94×) / 591 KB (6.99×)` | `0.00118 / 0.99996` \| `0.00934 / 0.99786` |
| **CodeDungeon `1 × 96 → 128`** | `0.191 / 0.215 us` | **`0.096 / 0.098 us`** | **`1.98× / 2.20×`** | **`0.096 / 0.108 us`** | **`1.98× / 2.00×`** | `49.7 KB → 13.8 KB (3.59×) / 7.9 KB (6.26×)` | `0.00122 / 0.99996` \| `0.01006 / 0.99731` |
| **CodeDungeon `64 × 96 → 128`** | `6.96 / 7.15 us` (`0.109 / 0.112 us/u`) | **`2.86 / 3.43 us`** (`0.045 / 0.054 us/u`) | **`2.44× / 2.08×`** | **`3.92 / 4.09 us`** (`0.061 / 0.064 us/u`) | **`1.78× / 1.75×`** | `49.7 KB → 13.8 KB (3.59×) / 7.9 KB (6.26×)` | `0.00113 / 0.99997` \| `0.00913 / 0.99793` |
| **CodeDungeon `1 × 128 → 48`** | `0.258 / 0.264 us` | **`0.093 / 0.093 us`** | **`2.76× / 2.84×`** | **`0.090 / 0.101 us`** | **`2.86× / 2.62×`** | `33.0 KB → 6.7 KB (4.90×) / 3.8 KB (8.58×)` | `0.00095 / 0.99998` \| `0.00962 / 0.99771` |
| **CodeDungeon `64 × 128 → 48`** | `5.04 / 4.98 us` (`0.079 / 0.078 us/u`) | **`2.44 / 2.24 us`** (`0.038 / 0.035 us/u`) | **`2.07× / 2.23×`** | **`2.68 / 2.38 us`** (`0.042 / 0.037 us/u`) | **`1.88× / 2.09×`** | `33.0 KB → 6.7 KB (4.90×) / 3.8 KB (8.58×)` | `0.00113 / 0.99997` \| `0.00934 / 0.99780` |

---

## 36. Wave 34C — Blackwell `sm_120` Tensor-Core `mma.m16n8k16` BF16 Fused-PairBias FlashAttention (`v4_cuda_kernels.rs`)

- **Goal**: Replace Wave 28's scalar FP32 CUDA-core matmuls inside `flash_fused_pair_attn_{fwd,bwd}` when `F == BF16` (`AMP-BF16` training & pure `Cuda<bf16, i32>` inference on `V4Model` & `V4MoeModel`) with Blackwell native Tensor-Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + `ldmatrix.sync.aligned.m8n8.x4{.trans}` while keeping Wave 28's IEEE-FP32 kernel 100% untouched for `F == F32`.
- **Architecture (`crates/cortex-nn/src/v4_cuda_kernels.rs` only; zero edits to `v4_burn.rs`, `v4_moe_burn.rs`, `Cargo.toml`)**:
  - **Runtime Capability Guard**: dispatches to `flash_fused_pair_attn_mma_{fwd,bwd}_kernel` when `q_dtype == DType::BF16` and `client_supports_bf16_mma` (`ldmatrix(BF16)` + `mma(16×8×16, BF16×BF16→F32)`), cleanly falling back to Wave 28 scalar kernel on `< sm_80` or `F == F32`.
  - **Forward (`flash_fused_pair_attn_mma_fwd_kernel`, `10.25 KB` SMEM at `N=64` vs Wave 28's `20.1 KB`)**:
    - `num_tiles = N.div_ceil(16) ∈ {1, 2, 3, 4}` warps/CTA (`CubeDim::new_2d(32, num_tiles)` -> zero idle warps for every `N ∈ 1..=64`, zero-padded `K/V` and `-3.4e38` mask for `col >= N`).
    - Loads `Q` directly into `A`-fragment registers (0 SMEM), `K/V` into 16-byte-aligned padded-stride (`40 bf16 = 80 B = 20` banks, **0-way bank conflicts**) SMEM, computes `S = Q @ K^T` via `mma.m16n8k16` (`ldmatrix.x4`), applies exact FP32 `scale + pad_penalty + PairBias` (30-bit packed Tactical LUT / Generic Direct) and **2-shuffle register-resident FP32 softmax** (only `plane_shuffle_xor` masks `2, 1`, saving exact FP32 `(m, inv_l)`), packs `P -> bf16` directly in registers (FlashAttention-2 zero-SMEM-staging layout!), runs `O = P @ V` via `mma.m16n8k16` (`ldmatrix.x4.trans`), and writes `O` straight from registers (only **1 `sync_cube()`** total!).
  - **Backward (`flash_fused_pair_attn_mma_bwd_kernel`, `32.1 KB` SMEM at `N=64, pb=32` vs Wave 28's `48.0 KB` → `3 CTAs/SM` vs `2`)**:
    - Runs all 5 GEMMs (`Q@K^T`, `dO@V^T`, `dS@K`, `dS^T@Q`, `P^T@dO`) on BF16→F32 Tensor Cores (`ldmatrix.x4` / `ldmatrix.x4.trans`, 0-way bank conflicts via strides `40` and `16*num_tiles + 8`), keeps exact FP32 `D_i` (2-shuffle) & softmax backward, and computes Phase-3 `d_weff` via zero-atomic, bank-conflict-free warp-0 FP32 histogram (`s_hist` `4 KB` for `pb<=32` / `8 KB` for `pb<=64`, zero extra `sync_cube()` after Phase 2).
- **Verification**:
  - `wave34c_cmma_flash_pair_bias_isolated_and_full_model_parity`: isolated AMP-BF16 vs Wave 28 across `N ∈ {1, 7, 16, 17, 32, 35, 48, 64}`, Tactical (`pb=32`) & Generic (`pb=13, 48, 64`), Static & Smolgen, masked + all-masked rows (`fwd=3.91e-3, dQ=1.95e-3, dK=1.95e-3, dV=7.81e-3, dWeff=1.62e-2`, finite non-zero grads), pure `Cuda<bf16>` (`3.91e-3`), and full `V4Model` + `V4MoeModel` (`< 3e-2`).
  - `wave28_*` & `wave31b_*` full CUDA regression (FP32 `1.79e-7` untouched, AMP-BF16 `4.20e-3` vs FP64, full `V4Model` AMP-BF16 `1.48e-2` / grad `2.75e-4` / pure-BF16 `1.95e-3`, `V4MoeModel` + `V4FusedAdamW` PASS).

Synced RTX 5070 Ti (`sm_120`, 2 release runs, interleaved `w28` vs `fwd`-only vs `all` = `fwd+bwd`, `tactical_192x3, A=16`; note: Run 2 and `B=1024`/`V4MoeModel` ran under `-Class shared` alongside concurrent GPU processes consuming `~10.8 GiB` VRAM, so uncontended Run 1 `B=512` medians and cross-run min latencies are shown):

| Benchmark (`W28+31B` → `W34C fwd` → **`W34C all`**) | Wave 28+31B (`min / med`) | W34C `fwd`-only (`min / med`) | **W34C `all` (`min / med`)** | Speedup (`all` vs `w28`) |
|---|---:|---:|---:|---:|
| **Micro-Attn `B=512 N=16` (R1 / R2)** | `0.80 / 1.08` \| `1.14 / 3.90 ms` | `0.72 / 1.14` \| `1.02 / 5.25 ms` | **`0.59 / 1.09`** \| **`0.64 / 1.09 ms`** | **`1.36× / 1.78×` min** |
| **Micro-Attn `B=512 N=32` (R1 / R2)** | `0.98 / 1.41` \| `1.36 / 1.55 ms` | `1.22 / 1.60` \| `0.98 / 1.33 ms` | **`0.82 / 1.22`** \| **`0.80 / 1.26 ms`** | **`1.15× / 1.23×` med** |
| **Micro-Attn `B=512 N=64` (R1 / R2)** | `2.93 / 4.17` \| `2.75 / 3.06 ms` | `2.45 / 3.41` \| `2.52 / 2.90 ms` | **`2.24 / 3.16`** \| **`2.31 / 2.68 ms`** | **`1.32× / 1.14×` med** |
| **`V4Model` Train `B=512 static N=32` (R1)** | `12.27 / 12.87 ms` | `12.13 / 12.59 ms` (`1.02×`) | **`11.67 / 12.07 ms`** (`42.4k s/s`) | **`1.07×` med** |
| **`V4Model` Train `B=512 static N=64` (R1)** | `22.44 / 23.10 ms` | `21.95 / 22.33 ms` (`1.03×`) | **`20.80 / 21.59 ms`** (`23.7k s/s`) | **`1.07×` med (`-1.51 ms`)** |
| **`V4Model` Train `B=512 smolgen N=32` (R1 / R2)** | `13.16 / 13.51` \| `14.12 / 14.84 ms` | `12.96 / 13.87` \| `13.60 / 14.80 ms` | **`12.70 / 13.08`** \| **`13.44 / 14.16 ms`** | **`1.03× / 1.05×` med** |
| **`V4Model` Train `B=512 smolgen N=64` (R1 / R2 min)** | `23.69 / 24.44` \| `25.91 ms` | `23.06 / 23.57` \| `24.98 ms` | **`22.33 / 22.72`** \| **`23.55 ms`** (`22.5k s/s`) | **`1.08×` med (`-1.72 ms`)** |
| **`V4Model` Pure `BF16` `B=512 static N=16 / 32 / 64` (R1)** | `4.54 / 5.19 / 8.18 ms` | — | **`4.22 / 4.70 / 7.62 ms`** (min `6.61` @ `N=64`) | **`1.07× / 1.10× / 1.07×`** |
| **`V4Model` Pure `BF16` `B=512 smolgen N=16 / 64` (R1)** | `5.10 / 7.85 ms` | — | **`4.46 / 7.36 ms`** | **`1.14× / 1.07×`** |
| **`V4Model` Train `B=1024 static / smolgen N=64` (R1)** | `101.8/108.0` \| `111.8/133.0 ms` | `97.9/103.8` \| `99.7/119.7 ms` | **`91.2/99.0`** \| **`104.4/115.9 ms`** (R2 min `43.56`) | **`1.09× / 1.15×` med** |
| **`V4Model` Pure `BF16` `B=1024 static / smolgen N=64` (R1)** | `27.70 / 31.70` \| `27.23 / 33.27 ms` | — | **`26.65 / 29.25`** \| **`27.56 / 30.65 ms`** | **`1.08× / 1.09×` med** |
| **`V4MoeModel` Train `B=512 static / smolgen N=64` (min)** | `50.08` \| `51.87 ms` (R2) | `50.48` \| `49.87 ms` | **`47.70`** \| **`49.20 ms`** (med `1.10×` R1 / `1.13×` R2) | **`1.05× / 1.05×` min (`-2.4..-2.7 ms`)** |

---

## 37. Wave 34A — Cross-Vendor `gpu-wgpu` Vulkan SPIR-V + Portable Wave32/Wave64-Safe CubeCL `V4FusedAdamW`

- **Goal**: Enable native Vulkan SPIR-V compilation on `gpu-wgpu` (with automatic WGSL fallback on DX12/Metal) and generalize `V4FusedAdamW` (`crates/cortex-nn/src/v4_optim_cuda.rs`) from `CudaRuntime`-only to generic `R: CubeRuntime` (`CudaRuntime` + `WgpuRuntime`) with **zero Warp-32 assumptions** (safe on AMD Wave64, NVIDIA/AMD/Apple Wave32, and Intel Xe16).
- **Changes**:
  - `crates/cortex-nn/Cargo.toml`: Added internal `gpu-cubecl` feature (`cubecl`, `burn-cubecl`, `burn-fusion`, `burn-ir`, `burn-tensor`), stripped hardcoded `cuda` from `cubecl`'s default features so `gpu-wgpu` pulls `cubecl/wgpu` + `burn-wgpu/vulkan` (`cubecl-spirv 0.10.0`) with **zero `cubecl-cuda`**, **zero forbidden crates** (`burn-candle`/`burn-tch`/`burn-dataset`/`rusqlite`/`libsqlite3-sys`), and **100% zero-dep `default = []`**.
  - `crates/cortex-nn/src/v4_optim_cuda.rs`: Generalized `FusedAdamWOp`, `FusedEmaOnlyOp`, `step_param_cube`, and `ema_only_cube` to `R: CubeRuntime`, dispatching `Cuda`, `Wgpu<f32, i32, u32>`, and `Vulkan` (`Wgpu<f32, i32, u8>`). Replaced all Wave32-assuming `CubeDim::new_2d(32, 8)` + `plane_sum` reductions (`block_sum_256_broadcast`, `block_sum_256_to_lane0`, `load_clip_scale_from_partials`) with uniform-control-flow `CubeDim::new_1d(256)` `SharedMemory<f32>` binary tree reductions (**0 `plane_sum` calls** — eliminates AMD Wave64 2× double-counting). Added per-instance `with_cubecl_fused` / `set_cubecl_fused` / `is_cubecl_fused` for clean A/B fallback comparison.
  - `crates/cortex-nn/tests/cross_vendor_parity.rs`: Added `cross_vendor_wgpu_10step_fused_adamw_ema_parity` (`NdArray` vs `WGPU-fused` vs `WGPU-fallback` + `V4GpuEma`, plus 1.57M `tactical_192x3` 10-step convergence & missing-grad `fused_ema_only_kernel`) and `cross_vendor_wgpu_v4_fused_adamw_ab_bench` (2-run synced `B=128,512 × N=16,32` A/B benchmark).
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p cortex-nn --features burn-ndarray v4_optim`, `RUSTFLAGS="-D warnings" cargo check -p cortex-nn --features burn-ndarray,gpu-wgpu,gpu-cuda --tests`.
  - WGPU Vulkan SPIR-V parity (`NVIDIA GeForce RTX 5070 Ti`, Vulkan `driver="NVIDIA" driver_info="617.14"`, `cubecl_spirv::compiler::SpirvCompiler`): scalar tails/edge-cases `< 1e-6`, 10-step compact `NdArray` vs `WGPU-fused` `w_max=2.24e-8 / ema_max=1.19e-7`, 10-step 1.57M `tactical_192x3` `WGPU-fused` vs fallback `w_max=9.54e-7 / ema_max=8.34e-7` (loss `0.2084 → 0.0161`), `cross_vendor_wgpu_{compact_g2,tact192_g1}` **0 bit diffs across 2 fresh runs**. *(Note: WGPU/Vulkan parity validates WebGPU/Vulkan SPIR-V compute on the reported hardware adapter only and never implies ROCm or CUDA compatibility.)*
  - CUDA zero-regression parity (`CudaDevice(0)`): `v4_optim_cuda_*` 10-step `w_max=2.24e-8 / ema_max=1.19e-7` (`smolgen=false/true`), `cross_vendor_cuda_*` **0 bit diffs repeatability**.

Clean solo GPU 2-run synced A/B benchmarks (`NVIDIA GeForce RTX 5070 Ti`, `V4Model tactical_192x3`, `1,572,287` params, `A=16`, `clip=1.0`, `ema=0.995`):

| Workload (`WGPU Vulkan SPIR-V` \| `CUDA` regression check) | Fallback min / med (R1 \| R2) | **Fused CubeCL min / med (R1 \| R2)** | **Med Speedup (R1 \| R2)** | Throughput |
|---|---|---|---|---|
| **WGPU Isolated `V4FusedAdamW` (41 params)** | `5.89 / 12.28 ms` \| `5.36 / 11.45 ms` | **`0.92 / 1.46 ms`** \| **`1.11 / 1.74 ms`** | **`8.41×`** \| **`6.57×`** | `-10.82 / -9.71 ms/step` |
| **WGPU Full `B=128 N=16`** | `33.88 / 45.17 ms` \| `19.36 / 50.26 ms` | **`15.39 / 32.22 ms`** \| **`13.56 / 20.90 ms`** | **`1.40×`** \| **`2.41×`** | `3,972` \| `6,126 samples/s` |
| **WGPU Full `B=128 N=32`** | `30.44 / 54.10 ms` \| `21.32 / 62.54 ms` | **`21.35 / 35.24 ms`** \| **`18.16 / 40.23 ms`** | **`1.54×`** \| **`1.55×`** | `3,632` \| `3,181 samples/s` |
| **WGPU Full `B=512 N=16`** | `33.79 / 68.63 ms` \| `33.69 / 51.23 ms` | **`32.21 / 46.19 ms`** \| **`31.82 / 38.61 ms`** | **`1.49×`** \| **`1.33×`** | `11,085` \| `13,262 samples/s` |
| **WGPU Full `B=512 N=32`** | `46.50 / 58.84 ms` \| `44.79 / 50.71 ms` | **`46.49 / 50.48 ms`** \| **`42.59 / 47.82 ms`** | **`1.17×`** \| **`1.06×`** | `10,142` \| `10,707 samples/s` |
| **CUDA Regression Check Isolated `static` / `smolgen`** | `10.14 / 19.11 ms` \| `9.26 / 15.54 ms` | **`0.74 / 1.47 ms`** \| **`1.18 / 2.26 ms`** | **`12.97×`** \| **`6.88×`** | Zero regression |
| **CUDA Regression Check Full `B=512 N=16/32/64 static`** | `30.02 / 44.09 / 49.66 ms` med | **`13.51 / 21.16 / 37.97 ms` med** | **`2.22× / 2.08× / 1.31×`** | Zero regression |

---

## 38. Wave 34B — GPU/Burn Fused CubeCL Sparse MoE Top-K Routing & Interleaved `gate_up` Weighted-SwiGLU (`v4_moe_cuda.rs`, `v4_moe_burn.rs`)

Eliminated the ~17-op Burn routing chain + `[T, K, K]` 3D pairwise tie-break materialization per MoE layer AND eliminated `2*(K+1)` expert weight slices + redundant `Tensor::cat` + duplicate `gate`/`up` GEMMs in `V4MoeFfn` via a dedicated CubeCL CUDA module `crates/cortex-nn/src/v4_moe_cuda.rs` (0 new deps, 0 `.cbin` v6 / Burn `Record` changes, 0 host syncs):

- **Kernel #1 — Fused Sparse MoE Top-K Routing (`try_fused_moe_routing`)**:
  - Replaces `sigmoid` + `routing_bias` add + `[T, K, K]` pairwise rank matrix + mask broadcast + `sum_dim(0)` counts + `selected_scores / denom.clamp_min(1e-20)` with a single `burn-fusion` `OperationIr::Custom` forward op and 1-launch analytic `Backward<Cuda, 1>` across `Autodiff<Cuda>`, `Cuda`, and `Cuda<bf16, i32>` (`1 <= K <= 32, 1 <= top_k <= 8`).
  - Pure register-only fast paths for `top_k == 1` and `top_k == 2` (exact deterministic lowest-index tie-breaking via `idx == k || b > best`), SMEM-backed exact `3 <= top_k < k` & `top_k >= k` paths, native `{F32, BF16}` mask support (`> 0.0` valid), and warp-uniform `plane_sum(u32)` + 2-stage atomic-free exact integer `counts_dev: [K]` (`F32`, exact above 256 verified at odd `307`).
  - Saves only a compact `[T]` `U32` `sel_bits` bitmask for backward (`128 KB` at `T=32,768`), computing exact `(dw - dot_w) * w * (1 - s)` for `denom > 1e-20` and exact clamp derivative `dw * (s * 1e20) * (1 - s)` for `denom <= 1e-20` (`9.46e-8` fwd / `6.02e-8` bwd vs FP64, `2.14e-5` central FD).
  - Isolated 3-layer microbenchmark (`K=8, top_k=2`, fwd+bwd): **`1.87–2.04×`** at `T=8,192` (`1.65–1.88 → 0.88–0.92 ms`), **`1.63–2.24×`** at `T=16,384` (`2.25–3.04 → 1.36–1.39 ms`), **`1.40–1.46×`** at `T=32,768` (`3.86–3.95 → 2.71–2.75 ms`); standalone full-model gain **`1.03–1.19×`**.
- **Kernel #2 — Fused Interleaved `gate_up` MoE Weighted-SwiGLU (`try_fused_moe_weighted_swiglu_interleaved`)**:
  - Concatenates the `K+1` (or `K`) `[d, 2*e_ff]` `gate_up` weights once (`Tensor::cat(w_gus, 1)`), performs **1** larger GEMM producing contiguous `[T, E, 2*e_ff]`, and consumes `[gate | up]` per expert row in 128-bit `Vector<bf16, 8>` / `Vector<f32, 4>` with `w == 0.0` short-circuit and warp `plane_sum` exact FP32 `d_w` (`1.97e-7` fwd / `3.81e-7` bwd vs FP64). Eliminates `18` weight slices, `1` 9-way `cat`, `1` BF16 weight cast, and `3` GEMMs (1 fwd + 2 bwd) per MoE layer.
- **Verification**:
  - `wave34b_isolated_routing_fp64_and_fd_parity` (`K ∈ {4,8,16,32} × top_k ∈ {1,2,4}`, exact ties, zero-mask, `denom < 1e-20`, odd `307 > 256`, `T=4097` multi-CTA), `wave34b_cuda_v4_moe_parity` (FP32, AMP-BF16, pure `Cuda<bf16>`, static+Smolgen, 5-step `V4FusedAdamW`), `wave31b_cuda_v4_moe_parity` regression, `burn-ndarray` `v4_moe` (incl. `v4_moe_forward_device_static_zero_host_sync_audit`), and `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` all PASS.

Synced RTX 5070 Ti (`sm_120`, 2 warm release interleaved A/B runs + separate-process `nvidia-smi` VRAM deltas, `V4MoeModel` `192×3, K=8, top_k=2, 128/128, 2.68M` params, `B=512, A=16`, `AMP-BF16 + W28 + W31B + V4FusedAdamW` & pure `Cuda<bf16>`):

| Benchmark (`B=512, A=16`, min / med ms) | Baseline (`W31B`) | `+route` | **`Wave 34B (all)`** | Speedup (R1 / R2 / iso) | Peak `samp/s` | Separate-Process dVRAM (`N=64`) |
|---|---:|---:|---:|---:|---:|---|
| **Train `static N=16` (R1 / R2)** | `30.03 / 23.14 ms` | `25.32 / 21.38 ms` | **`23.28 / 18.11 ms`** (min `15.85`) | **`1.29× / 1.28×`** | **`32,303`** | — |
| **Train `static N=32` (R1 / R2)** | `36.45 / 32.25 ms` | `37.78 / 31.08 ms` | **`34.92 / 26.41 ms`** (min `22.44`) | **`1.04× / 1.22×`** | **`22,816`** | — |
| **Train `static N=64` (R1 / R2 / iso)** | `48.44 / 53.91 / 49.82 ms` | `47.72 / 54.28 / 47.05 ms` | **`39.00 / 44.80 / 39.14 ms`** (min `37.46`) | **`1.24× / 1.20× / 1.27×`** | **`13,668`** | `4,185 → 4,175 MiB` after (`-10 MiB`, pool parity) |
| **Train `smolgen N=16` (R1 / R2)** | `20.55 / 24.63 ms` | `18.88 / 22.23 ms` | **`16.28 / 19.21 ms`** (min `15.13`) | **`1.26× / 1.28×`** | **`33,840`** | — |
| **Train `smolgen N=32` (R1 / R2)** | `28.35 / 33.85 ms` | `27.62 / 33.05 ms` | **`22.95 / 27.23 ms`** (min `22.19`) | **`1.24× / 1.24×`** | **`23,073`** | — |
| **Train `smolgen N=64` (R1 / R2 / iso)** | `48.59 / 57.77 / 48.73 ms` | `47.37 / 56.16 / 49.39 ms` | **`39.58 / 45.89 / 40.36 ms`** (min `39.16`) | **`1.23× / 1.26× / 1.21×`** | **`13,075`** | `2,147 → 2,093 MiB` (**`-54 MiB`**) |
| **Pure `BF16` `static N=16 / 32 / 64(iso)`** | `9.49 / 9.17 / 12.48 ms` | `8.68 / 8.63 / — ms` | **`6.61 / 6.80 / 9.38 ms`** (min `4.82`) | **`1.44× / 1.35× / 1.33×`** | **`106,224` / `54,592`** | `1,558 → 1,596 MiB` (pool parity) |
| **Pure `BF16` `smolgen N=16 / 32 / 64`** | `7.71 / 9.79 / 13.87 ms` | `8.09 / 9.23 / 13.71 ms` | **`6.17 / 7.09 / 10.87 ms`** (min `5.08`) | **`1.25× / 1.38× / 1.28×`** | **`100,787` / `51,874`** | — |

---

## 39. Wave 35B — Single-GEMM Packed `qkv` FlashAttention & Packed `gate_up` SwiGLU (`V4Model` CUDA)

- **Goal**: Eliminate the 3-way `qkv` and 2-way `gate_up` `linear_split_3d_impl` weight-sliced GEMM splits in Dense `V4Model` CUDA layers (`crates/cortex-nn/src/v4_burn.rs`), cutting +9 fwd GEMMs, +18 bwd GEMMs, +15 weight slices/bwd `slice_assign`s, +9 `[B,N,D]` `dX` adds, +9 Split-K reductions, and 3×/2× redundant global reads of `h1`/`h2` across 3 layers.
- **Changes**:
  - **Part A (`try_fused_swiglu_packed`, `crates/cortex-nn/src/v4_cuda_kernels.rs`)**: Added dual-dtype `{F32, BF16}` 128-bit coalesced `Vector<bf16,8>` / `Vector<f32,4>` (with `4/2/1` fallback) packed SwiGLU (`[B, N, 2*d_ff] -> [B, N, d_ff]`) using a 2D CTA grid `(rows_blocks, col_blocks)` (zero integer `/` or `%`) and fused `Backward<Cuda, 1>` writing directly into contiguous `d_gu: [B, N, 2*d_ff]`. Wired into `V4TransformerBlock::forward_after_norm1_{eff,fused}_pair_bias` via a single `linear_forward_3d_impl(&self.gate_up, ...)`.
  - **Part B (`try_fused_flash_pair_bias_attn_packed_qkv`, `crates/cortex-nn/src/v4_cuda_kernels.rs`)**: Parameterized all 4 existing FlashPairBias kernels (Wave 34C Blackwell BF16 MMA `flash_fused_pair_attn_mma_{fwd,bwd}_kernel` and Wave 28 FP32 `flash_fused_pair_attn_{fwd,bwd}_kernel`) with `#[comptime] packed_qkv: bool` (zero code duplication, zero `__restrict__` aliasing UB, cached 1-element dummy scalars for dead args, upfront `pair_codes`/`pad_penalty`/`k`/`v` shape validation). Reads `Q/K/V` directly from `[B, N, 3*D]` (`row_stride = 3*D`, offsets `h*32`, `D+h*32`, `2*D+h*32`) and writes `dQ/dK/dV` directly into contiguous `d_qkv: [B, N, 3*D]` (`Backward<Cuda, 2>`). Existing unpacked `try_fused_flash_pair_bias_attn_bnhd` kept intact for `v4_moe_burn.rs` and Wave 28/34C tests.
  - **Runtime/Test A/B switch**: `set_wave35b_packed_mode(0=off, 1=gate_up, 2=qkv, 3=both)` proving both sub-parts individually win on RTX 5070 Ti.
- **Verification**:
  - Isolated parity (`wave35b_packed_swiglu_and_qkv_isolated_parity_and_fd`): SwiGLU-packed F32 vs FP64 `2.38e-7 / 2.38e-7`, BF16 `1.22e-2 / 9.26e-3`, central FD `3.14e-6`; QKV-packed F32 vs FP64 `1.19e-7 / 8.94e-8 / 4.21e-7`, **AMP-BF16 vs unpacked Wave 34C `0.00e0 / 0.00e0 / 0.00e0`**, **pure-BF16 `0.00e0`**, central FD `1.71e-5` across `N ∈ {1,7,16,32,64}`, tactical (`pb=32`) & generic (`pb=64`), static & Smolgen, masked & all-masked rows.
  - Full `V4Model` parity (`wave35b_full_v4_model_parity_and_5step_adamw`): FP32 `2.35e-4 / 2.84e-5`, AMP-BF16 `0.00e0 / 4.88e-4`, pure-BF16 `0.00e0`, 5-step `V4FusedAdamW` convergence loss diff `6.16e-5` (`static` & `smolgen`). All `wave28_*`, `wave31b_*`, `wave34c_*` regressions PASS.

Clean solo RTX 5070 Ti 2-run synced A/B benchmarks (`V4Model tactical_192x3`, `1,572,287` params, `A=16`, AMP-BF16 + `V4FusedAdamW` & pure `Cuda<bf16>`, `13%` idle pre-bench):

| Workload (min / med ms, R1 \| R2) | `off` (Wave 34C) | `gu` (Part A) | `qkv` (Part B) | **`both` (Wave 35B)** | **Med Speedup (`both`)** |
|---|---|---|---|---|---|
| **Train `B=512 static N=16`** | `9.78/10.94` \| `10.42/11.00` | `9.54/10.33` \| `10.36/12.77` | `8.95/10.07` \| `9.45/10.51` | **`8.74/9.80`** \| **`9.06/10.70`** | **`1.12×` \| `1.03×`** |
| **Train `B=512 static N=32`** | `13.06/13.95` \| `13.07/14.23` | `12.01/12.99` \| `12.71/13.41` | `12.26/13.06` \| `12.12/12.75` | **`11.55/12.37`** \| **`12.07/12.66`** | **`1.13×` \| `1.12×`** (`-1.57 ms`) |
| **Train `B=512 static N=64`** | `22.97/24.21` \| `22.54/24.24` | `22.68/23.49` \| `22.68/24.44` | `21.93/22.99` \| `22.81/23.78` | **`21.59/23.00`** \| **`22.20/22.79`** | **`1.05×` \| `1.06×`** (`-1.21..-1.45 ms`) |
| **Train `B=512 smolgen N=16`** | `10.91/11.81` \| `11.01/12.08` | `10.38/11.57` \| `10.54/11.28` | `10.01/10.72` \| `10.01/10.74` | **`9.58/10.70`** \| **`10.16/10.55`** | **`1.10×` \| `1.14×`** (`-1.11..-1.53 ms`) |
| **Train `B=512 smolgen N=32`** | `13.90/14.49` \| `14.34/14.92` | `13.49/14.36` \| `13.95/14.58` | `13.01/13.63` \| `13.45/13.86` | **`12.37/13.55`** \| **`12.63/13.70`** | **`1.07×` \| `1.09×`** (`-0.94..-1.22 ms`) |
| **Train `B=512 smolgen N=64`** | `23.87/25.06` \| `24.76/25.39` | `23.39/24.61` \| `23.94/24.90` | `23.04/24.09` \| `23.23/23.73` | **`22.77/24.24`** \| **`23.16/23.99`** | **`1.03×` \| `1.06×`** (`-0.82..-1.40 ms`) |
| **Train `B=1024 static N=16 / 64`** | `13.84 / 45.60` \| `13.83 / 44.34` | `13.11 / 44.05` \| `13.26 / 42.17` | `12.83 / 43.46` \| `12.73 / 42.28` | **`12.55 / 42.67`** \| **`12.22 / 41.18`** | **`1.10-1.13×` \| `1.07-1.08×`** (`-3.16 ms`) |
| **Train `B=1024 smolgen N=16 / 64`** | `15.58 / 45.50` \| `15.27 / 45.85` | `14.46 / 44.95` \| `14.66 / 44.52` | `14.17 / 45.07` \| `13.96 / 44.07` | **`13.55 / 43.06`** \| **`13.69 / 43.18`** | **`1.12-1.15×` \| `1.06×`** (`-2.67 ms`) |
| **Pure `BF16` `B=512 static N=16 / 32`** | `4.58 / 5.04` \| `4.10 / 5.14` | `4.33 / 5.61` \| `4.14 / 5.26` | `4.20 / 4.67` \| `3.75 / 4.66` | **`3.75 / 4.57`** \| **`4.07 / 4.65`** | **`1.22× / 1.10×`** \| **`1.01× / 1.11×`** |
| **Pure `BF16` `B=512 smolgen N=16 / 64`** | `5.01 / 7.92` \| `5.00 / 8.24` | `4.59 / 8.14` \| `4.65 / 7.75` | `4.54 / 7.73` \| `4.18 / 7.75` | **`4.44 / 7.70`** \| **`4.11 / 7.80`** | **`1.13-1.22×` \| `1.03-1.06×`** |

- **Separate-process `nvidia-smi` VRAM Delta (`B=512, N=64`, AMP-BF16 train)**:
  - `static`: `off = 1347 MiB`, `qkv = 1326 MiB` (**`-21 MiB`**), `gu = 2115 MiB` (`+768 MiB`), `both = 2046 MiB` (`+699 MiB`).
  - `smolgen`: `off = 1349 MiB`, `qkv = 1340 MiB` (**`-9 MiB`**), `gu = 2115 MiB` (`+766 MiB`), `both = 2115 MiB` (`+766 MiB`).
  - **Root cause of `+768 MiB` in `gu` at `B=512, N=64`**: `gu: [512, 64, 1024]` BF16 is exact `64 MiB`, crossing CubeCL's `32 MiB` pool bucket (shared by `gate`/`up`/`swiglu`/`d_swiglu` in `off`), triggering new `256 MiB` allocator slabs (`3 × 256 = 768 MiB`). At `N <= 32`, `gu <= 32 MiB` stays in the `32 MiB` bucket.

---

## 40. Wave 35D — Zero-Sync GPU Sparse Top-K Grouped BF16 Tensor-Core MoE + Split-K + Zero-Weight Backward Skip (2026-12-30)

Eliminated the **66.7% zero-weighted routed expert FLOPs & activation VRAM** (`K=8, top_k=2` -> `3.0×` fewer total MoE FLOPs, `4.0×` fewer routed FLOPs) and backward `dW` SM starvation in `V4MoeFfn` via custom CubeCL `mma.m16n8k16` grouped BF16→F32 Tensor-Core kernels and `cubek`-safe Split-K in `crates/cortex-nn/src/{v4_moe_cuda,v4_moe_burn}.rs` (**0 new deps, 0 `.cbin` v6 / Burn `Record` changes, 0 host syncs**):

- **Part 1 — Zero-Weight Backward Skip + `cubek`-Safe Split-K (`v4_moe_cuda.rs`, `v4_moe_burn.rs`)**:
  - `moe_weighted_swiglu_interleaved_bwd_kernel` skips `w == 0.0` routed rows cleanly (`skip_zero_w_bwd = true` on routed path; bit-exact `d_logits` & `d_gate_up` verified including `denom < 1e-20` and `score == 0.0`), avoiding `66.7%` of `gate_up`/`dy` reads on the FP32 / dense fallback path.
  - Leaf-`Param` `is_require_grad()`-gated Split-K (`choose_moe_split_k_groups`, strictly rejecting `K_group % 64 == 32` for BF16 and `K_group % 32 == 16` for F32/TF32 to guard against `cubek-matmul 0.2.0` ghost K-stage OOB NaN boundaries) on `router`, separate `shared` expert (`max_g=16, min_rows=512`), and dense fallback (`max_g=8, min_rows=2048`), with zero 3D overhead on pure inference. Standalone Part 1 speeds up `N=32/64` training by **`1.09–1.16×`**.
- **Part 2 — Zero-Sync GPU Sparse Top-K Grouped BF16 Tensor-Core MoE (`try_fused_moe_sparse_routed_bf16`)**:
  - Separates the always-active `shared` expert (Split-K `gate_up` -> fused unweighted interleaved SwiGLU `try_fused_swiglu_interleaved` -> Split-K `down`, staying BF16) from the `K` routed experts.
  - **Zero-host-sync deterministic index compaction**: atomic-free 3-kernel radix block-count (`S1`) + 1-warp prefix sum (`S2`: `expert_offsets[K+1]`, `tile_offsets[K+1]`, `block_offsets`) + warp `plane_exclusive_sum` scatter (`S3`: `perm_tok`, `perm_w`, `tok_pos`, `tok_k`) runs 100% on GPU (`0` `.into_data()` calls).
  - **Custom Blackwell `mma.sync.aligned.m16n8k16` (BF16→F32) + `ldmatrix.x4` Grouped GEMMs** (`BM=64, BN=64, BK=32`, 4 warps/CTA, 128-bit `Vector<bf16, 8>` loads, bank-conflict-free padded SMEM strides `40`/`72`):
    - `grouped_gemm_mn_kernel`: handles all 4 activation GEMMs (`gate_up` fwd with direct `x[perm_tok[p]]` gather, `down` fwd, `d_h` bwd with direct `d_y[perm_tok[p]]` gather, `d_x` bwd) using dynamic `tile_offsets` lookup (naturally skips empty experts `count[k] == 0` with zero wasted CTAs).
    - `grouped_gemm_dw_kernel` + `moe_splitk_reduce_bf16_kernel`: computes `dW_gu` & `dW_dn` with Split-K (`1..=8` splits, FP32 partial reduction, exact `0.0` grads on empty experts) saturating RTX 5070 Ti SMs.
    - `moe_sparse_weighted_swiglu_{fwd,bwd}_kernel` + `moe_sparse_scatter_dw_kernel` + `moe_sparse_unpermute_add_kernel`: operates strictly on `active_tot <= T * top_k` pairs with zero-atomic unpermute + fused shared-expert add (`BF16` or `F32` output).
  - *Note for Wave 36*: `S1`/`S3` currently scan `weights` twice (~10 µs/layer) to keep the sparse op modular from `try_fused_moe_routing`; reusing `sel_bits` directly is a clean follow-up.
- **Verification**:
  - `wave35d_isolated_sparse_moe_parity`: PASS (`y=3.91e-3, dx=1.95e-3, dw=0.00e0, dwgu=7.81e-3, dwdn=3.91e-3, dys=0.00e0`, non-mult-64 `48/32` & `80/48`, `T=1`, all-masked `T=19`, empty experts first/middle/last with exact `0.0` grads, Split-K `T=2048`, `out_bf16={true,false}`, pure `Cuda<bf16>`).
  - `wave35d_cuda_v4_moe_parity`, `wave34b_cuda_v4_moe_parity`, `wave31b_cuda_v4_moe_parity`, `wave34b_isolated_routing_fp64_and_fd_parity`, `burn-ndarray` `v4_moe` (16 passed incl. `v4_moe_forward_device_static_zero_host_sync_audit` = 0 syncs), and `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` ALL PASS.

Synced solo RTX 5070 Ti (`sm_120`, 2 release interleaved A/B runs + separate-process `nvidia-smi` VRAM deltas, `V4MoeModel` `192×3, K=8, top_k=2, 128/128, 2.68M` params, `B=512, A=16`, `AMP-BF16 + W28 + W31B + W34B + V4FusedAdamW` & pure `Cuda<bf16>`):

| Benchmark (`B=512, A=16`, med ms: R1 / R2) | Wave 34B (`c15e589`) | Part 1 (`skip0+SplitK`) | **Wave 35D (`all`)** | Speedup (R1 / R2) | Peak `samp/s` | Separate-Process dVRAM (`N=64`) |
|---|---:|---:|---:|---:|---:|---|
| **Train `static N=16`** | `22.96 / 18.19 ms` | `21.99 / 17.80 ms` | **`20.73 / 19.56 ms`** (min `14.00`) | `1.11× / 0.93×` (min `1.38× / 1.05×`) | **`36,571`** | — |
| **Train `static N=32`** | `30.67 / 22.37 ms` | `27.33 / 20.56 ms` | **`22.61 / 16.73 ms`** (min `15.34`) | **`1.36× / 1.34×`** | **`33,377`** | — |
| **Train `static N=64`** | `37.45 / 37.45 ms` | `34.27 / 33.36 ms` | **`26.39 / 26.28 ms`** (min **`24.81`**) | **`1.42× / 1.43×`** (**`-11.17 ms`**) | **`20,637`** | `2,218 → 1,302 MiB` (**`-916 MiB`**, `-41.3%`) |
| **Train `smolgen N=16`** | `64.76 / 17.58 ms` | `63.83 / 16.65 ms` | **`56.30 / 16.66 ms`** (min `15.24`) | **`1.15× / 1.06×`** | **`33,596`** | — |
| **Train `smolgen N=32`** | `30.66 / 22.95 ms` | `28.21 / 20.57 ms` | **`24.20 / 18.89 ms`** (min `16.99`) | **`1.27× / 1.21×`** | **`30,135`** | — |
| **Train `smolgen N=64`** | `50.48 / 38.44 ms` | `43.36 / 34.97 ms` | **`37.57 / 28.48 ms`** (min **`26.99`**) | **`1.34× / 1.35×`** (**`-9.96 ms`**) | **`18,970`** | `~2,093 → 1,414 MiB` (**`-679 MiB`**, `-32.4%`) |
| **Pure `BF16` `static N=16 / 32 / 64` (R2)** | `5.82 / 7.05 / 9.82 ms` | `5.65 / 7.47 / 9.86 ms` | **`5.84 / 6.69 / 8.42 ms`** (min `7.27`, iso `8.49`) | `1.00× / 1.05× /` **`1.17×`** | **`60,322`** (`N=64` iso) | `1,564 → 533 MiB` (**`-1,031 MiB`**, `-65.9%`) |
| **Pure `BF16` `smolgen N=16 / 32 / 64` (R2)** | `6.08 / 7.17 / 10.26 ms` | `6.28 / 7.23 / 10.12 ms` | **`6.08 / 6.67 / 8.87 ms`** (min `8.16`) | `1.00× / 1.07× /` **`1.16×`** | **`62,745`** | — |
| **ISO MoE-FFN ×3L `T=16k / 32k` (R1)** | `17.62 / 30.49 ms` | `13.21 / 19.89 ms` | **`9.49 / 8.37 ms`** | **`1.86× / 3.64×`** | — | — |

---

## 41. Wave 35A — Cross-Vendor `gpu-wgpu` Portable Fused `SwiGLU` + `[ResidualAdd]+RMSNorm+[FiLM]` (`v4_wgpu_kernels.rs`)

- **Goal**: Port fused F32 `SwiGLU` and `[ResidualAdd]+RMSNorm+[FiLM]` (forward + exact analytic backward) to cross-vendor `gpu-wgpu` (`WgpuRuntime`: Vulkan SPIR-V + WGSL fallback) with **zero Warp-32 / `plane_sum` / `plane_shuffle` assumptions** so every kernel is 100% portable across AMD RDNA Wave64, NVIDIA/AMD/Apple Wave32, and Intel Xe16 while leaving the `gpu-cuda` path completely untouched.
- **Changes**:
  - NEW `crates/cortex-nn/src/v4_wgpu_kernels.rs` (gated `#[cfg(feature = "gpu-wgpu")]`):
    - **Fused F32 `SwiGLU`** (`try_wgpu_fused_swiglu`): `Vector<f32, 4/2/1>` coalesced grid-stride (`<= 65,535` WGs × 256 threads) forward + 3 specialized analytic backward kernels (`bwd_2`, `bwd_gate`, `bwd_up`) via `burn-fusion` `Operation<FusionCubeRuntime<WgpuRuntime>>` and generic `Backward<Wgpu<f32, i32, BT>, 2>` supporting both `Wgpu<f32, i32, u32>` and `Vulkan` (`Wgpu<f32, i32, u8>`) in `Autodiff` and plain inference modes.
    - **Fused F32 `[ResidualAdd]+RMSNorm+[FiLM]`** (`try_wgpu_fused_rmsnorm`, `try_wgpu_fused_rmsnorm_film`, `try_wgpu_fused_res_rmsnorm_film`, `try_wgpu_fused_res_rmsnorm_only`):
      - Forward (`D <= 256`): 1D `CubeDim::new_1d(64)` (1 WG per `(batch, tok)`, `1..=4` registers/lane, branchless `exact_d` tiers for `D ∈ {64, 128, 192, 256}`), portable 64-wide `SharedMemory<f32>` binary tree reduction (`block_sum_64_broadcast`, strictly uniform `sync_cube()`), zero global reloads, skips `x_sum` write on `final_norm` inference, returns `(x_sum, y)` preserving exact Smolgen pre-`norm1` `h0 = x_sum[:, 0:1, :]`.
      - Backward (`D <= 256`): single-pass CTA-per-batch 1D `CubeDim::new_1d(256)` (`4 × 64` groups, uniform `tok_base` loop across all 256 threads, 4 parallel 64-wide `SharedMemory<f32>` dot trees with race-free barriers + cross-group SMEM reduction for `d_film` and `d_gamma_partials` via algebraic factorization `A[b, c] = Σ_n dy * inv_r * x_sum`, zero atomics) + 1D `CubeDim::new_1d(64)` Stage-2 `d_gamma` reduction (`block_sum_64_to_lane0`, skipped when `B == 1`).
    - Runtime toggle (`set_wgpu_elemwise_switches(swiglu, rmsnorm)` in `v4_burn.rs`) for clean in-process parity & A/B benchmarking.
  - `crates/cortex-nn/src/lib.rs`: added `#[cfg(feature = "gpu-wgpu")] pub(crate) mod v4_wgpu_kernels;`.
  - `crates/cortex-nn/src/v4_burn.rs`: minimal post-CUDA dispatch hooks in `V4RmsNorm::forward`, `apply_rmsnorm_film`, `apply_res_rmsnorm_film`, `apply_res_rmsnorm_only`, and `apply_swiglu` (`gpu-cuda` path 100% untouched; `default = []` 0 Burn/CubeCL deps & `Cargo.lock` untouched).
  - `crates/cortex-nn/tests/cross_vendor_parity.rs`: added `cross_vendor_wgpu_wave35a_v4_model_and_10step_parity` (`compact_g2` & `tactical_192x3`, `static` & `smolgen`, fwd/valid/grads/10-step `V4FusedAdamW` vs `NdArray` and vs WGPU unfused fallback) and `cross_vendor_wgpu_wave35a_ab_bench` (2-run synced solo GPU A/B bench across `base` / `swiglu` / `norm` / `both`).
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo check -p cortex-nn --features burn-ndarray,gpu-wgpu,gpu-cuda --tests` (plus `gpu-wgpu`-only and `gpu-cuda`-only), `cargo test --workspace --all-targets` (`default = []` 0 Burn/CubeCL deps).
  - Isolated WGPU Vulkan SPIR-V parity (`wgpu_wave35a_isolated_swiglu_and_rmsnorm_film_parity` across `D ∈ {32, 33, 64, 65, 96, 128, 191, 192, 256}`, `N ∈ {1, 7, 16, 32, 64}`, `±FiLM`, `±Res`, all-zero inputs, `Wgpu<u32>` + `Vulkan<u8>` + plain inference + central FD): `swiglu` (`fwd=4.77e-7, dg=1.79e-7, du=2.38e-7`), `norm_film` (`fwd=9.54e-7, xsum=0.00e0, dx=3.05e-5, dg=2.86e-6, df=2.86e-6`), `central_FD=1.83e-4`.
  - Full `V4Model` parity (`compact_g2` & `tactical_192x3`, `static` & `smolgen`, 10-step `V4FusedAdamW`): WGPU-fused vs unfused `fwd <= 2.03e-6`, `valid <= 2.03e-6`, `train_vs_valid = 0.00e0`, `grad <= 3.58e-7` (including non-zero `smolgen_proj` grads), `loss9 <= 1.56e-7`, `w10_mae <= 7.08e-8`, `ema10_mae <= 7.11e-8`; `cross_vendor_wgpu_{compact_g2,tact192_g1}` **0-bit repeatability** across 2 fresh runs. *(Note: WGPU/Vulkan parity validates WebGPU/Vulkan SPIR-V compute on the reported NVIDIA RTX 5070 Ti Vulkan adapter only and never implies ROCm or CUDA compatibility.)*

Clean solo GPU 2-run synced A/B benchmarks (`NVIDIA GeForce RTX 5070 Ti`, Vulkan driver `NVIDIA 617.14`, `cubecl_spirv::compiler::SpirvCompiler`, `V4Model tactical_192x3`, `A=16`, `V4FusedAdamW` ON in all modes; `base` = Wave 34A):

| Workload (`WGPU Vulkan SPIR-V`, min / med ms) | `base` (W34A, R1 \| R2) | `swiglu` (med R1 \| R2) | `norm` (med R1 \| R2) | **`both` (min / med R1 \| R2)** | **Med Speedup (R1 \| R2)** | Peak `samp/s` |
|---|---|---|---|---|---|---:|
| **Train `static B=128 N=16` (R2 steady)** | `16.95 / 24.02 ms` | `15.76 ms` (`1.52×`) | `14.82 ms` (`1.62×`) | **`12.46 / 18.02 ms`** | **`1.33×`** (`1.36×` min) | `7,104` |
| **Train `static B=128 N=32`** | `17.44` \| `17.95 ms` | `17.24` \| `17.09 ms` | `15.38` \| `16.28 ms` | **`15.75/16.10`** \| **`15.12/15.41 ms`** | **`1.08×`** \| **`1.16×`** | `8,304` |
| **Train `static B=128 N=64`** | `25.78` \| `27.16 ms` | `24.78` \| `28.91 ms` | `23.61` \| `24.80 ms` | **`22.38/23.87`** \| **`23.17/24.08 ms`** | **`1.08×`** \| **`1.13×`** | `5,363` |
| **Train `static B=512 N=16`** | `25.20` \| `28.06 ms` | `26.41` \| `30.62 ms` | `23.11` \| `31.38 ms` | **`21.23/23.81`** \| **`22.42/23.43 ms`** | **`1.06×`** \| **`1.20×`** | **`21,848`** |
| **Train `static B=512 N=32`** | `42.90` \| `43.06 ms` | `43.18` \| `43.00 ms` | `41.86` \| `41.86 ms` | **`40.72/41.53`** \| **`41.02/41.24 ms`** | **`1.03×`** \| **`1.04×`** | **`12,416`** |
| **Train `static B=512 N=64`** | `77.15` \| `83.08 ms` | `77.31` \| `78.14 ms` | `81.95` \| `77.31 ms` | **`69.96/71.74`** \| **`73.14/78.21 ms`** | **`1.08×`** \| **`1.06×`** | **`7,137`** |
| **Train `smolgen B=128 N=16`** | `17.82` \| `19.53 ms` | `23.56` \| `18.46 ms` | `19.16` \| `17.68 ms` | **`16.22/17.65`** \| **`15.23/16.59 ms`** | **`1.01×`** \| **`1.18×`** | `7,717` |
| **Train `smolgen B=512 N=16`** | `29.35` \| `30.35 ms` | `30.04` \| `29.92 ms` | `28.09` \| `27.70 ms` | **`25.48/28.85`** \| **`26.57/27.26 ms`** | **`1.02×`** \| **`1.11×`** | **`18,785`** |
| **Train `smolgen B=512 N=32`** | `54.60` \| `53.83 ms` | `53.74` \| `53.76 ms` | `53.89` \| `53.99 ms` | **`51.27/52.83`** \| **`50.14/51.53 ms`** | **`1.03×`** \| **`1.04×`** | **`9,935`** |
| **Train `smolgen B=512 N=64`** | `96.68` \| `89.46 ms` | `98.87` \| `87.34 ms` | `97.20` \| `83.44 ms` | **`86.93/93.88`** \| **`76.83/83.49 ms`** | **`1.03×`** \| **`1.07×`** | **`6,133`** |
| **Infer `static B=512 N=16 / 64`** | `12.55 (R2)` \| `26.51 (R1)` | `13.96` \| `25.83 ms` | `14.80` \| `24.53 ms` | **`7.13/10.12`** \| **`23.79/24.97 ms`** | **`1.24×`** \| **`1.06×`** | `65,855` |
| **Infer `smolgen B=128 N=16 / 64`** | `6.66 (R1)` \| `10.59 (R2)` | `5.60` \| `9.27 ms` | `6.01` \| `10.30 ms` | **`4.44/5.04`** \| **`8.49/9.34 ms`** | **`1.32×`** \| **`1.13×`** | `25,405` |
| **Infer `smolgen B=512 N=16 / 32 / 64` (R2)** | `7.33 / 14.80 / 28.21 ms` | `7.52 / 14.91 / 28.49` | `7.83 / 14.30 / 26.24` | **`7.11 / 14.15 / 26.78 ms`** | **`1.03× / 1.05× / 1.05×`** | **`72,020`** |


---

## 42. Wave 36C — Universal Compact Factory Primitives (`DenseMlp`, `SimBaFilmNet`, `CpuDenseNet`, `CDNS` v1 `.cbin`)

- **Goal**: Provide standalone, zero-Transformer-overhead compact dense primitives for consumer domains (`CodeDungeon` 60 Hz conditioned motion residuals & `ItemForge` procedural recipe MLPs) with zero Burn/CubeCL in `default = []`, zero `unsafe` in runtime glue, caller-owned zero-alloc CPU scratch, and Burn 0.21 training parity (`NdArray`, `Wgpu`/`Vulkan`, `Cuda`).
- **Changes**:
  - NEW `crates/cortex-nn/src/dense_net.rs` (always compiled under `default = []`, **0 `unsafe`**): `DenseArch::{MlpGelu, SimBaFilm}`, `DenseQuantMode::{Fp32, W8, W4Group32}` (body quantized; biases, LayerNorm, FiLM, and output head always FP32), `DenseConfig` (overflow-safe `validate`, `checked_param_count`, `expected_payload_len`, `compute_schema_hash` via `cortex_env::fnv1a_schema_hash`), `DenseCbinHeader` + `CDNS` v1 48-byte LE binary format (`parse_dense_cbin_header`, `read_dense_cbin_header`, `write_cbin`, `save_cbin`, `from_cbin_bytes`, `load_cbin` with strict magic/version/unknown-flags/schema_hash/exact-payload-length/finite/FP16-scale-overflow validation), and `CpuDenseNet` + `CpuDenseScratch` reusing `QuantLinearW8`, `QuantLinearW4`, `QuantLinearScratch`, and `simd::gemm_packed64` / `layer_norm_inplace` / `film_apply` / `gelu_inplace`.
  - NEW `crates/cortex-nn/src/dense_burn.rs` (`#[cfg(feature = "burn-backend")]`): `DenseMlp<B>` and `SimBaFilmNet<B>` (reusing `burn_model::SimBaResBlock`), with `flatten_weights`, `export_cpu_dense`, `save_cbin`, `load_from_fp32_weights`, and `load_from_cpu_dense` (keeping loss functions consumer-side).
  - Minimal `pub(crate)` codec visibility/helpers in `v4_vnni.rs` (`write_w8`/`read_w8`/`w_scale_slice`) and `dense_quant.rs` (`write_w8_weights`/`read_w8`/`write_w4_group32_weights`/`read_w4_group32`/`has_all_finite_scales`/`with_bias`), additive re-exports in `lib.rs`, and `cpu_dense_net_mlp_and_simba_film_zero_heap_allocations` in `tests/v4_zero_alloc.rs`. V4/MoE/CUDA files, `Cargo.toml`, and `Cargo.lock` 100% untouched.
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo test --workspace --all-targets` (all pass), `cargo test -p cortex-nn --features burn-ndarray --lib -- dense` (9/9 pass: `< 1e-5` Burn `NdArray` vs `CpuDenseNet(Fp32)`, **0-ULP** `Scalar == Avx2 == AvxVnni == Avx512Vnni` for `W8` & `W4Group32`, bit-exact `CDNS` v1 roundtrip + corruption/FP16-overflow rejection, 3-step `Autodiff<NdArray>` finite loss drop), `cargo check -p cortex-nn --features burn-ndarray,gpu-wgpu,gpu-cuda --tests` (pass), `cargo test --release -p cortex-nn --test v4_zero_alloc` (**18/18 pass, 0 allocs** across FP32/W8/W4 × `B=1/64`), `default = []` 0 Burn/CubeCL deps, `Cargo.lock` 0 forbidden crates.

Release Zen-5 benchmarks (`RUSTFLAGS="-C target-cpu=native"`, `wave36c_dense_factory_bench`, 2 independent runs, `Avx512` + `Avx512Vnni`, AMD Ryzen 7 9800X3D):

| Model / Shape / Batch | Mode | p50 (R1 / R2) | p95 (R1 / R2) | Speedup vs FP32 | RAM / `.cbin` | MAE / Cos vs FP32 |
|---|---|---:|---:|---:|---:|---:|
| **CodeDungeon `SimBaFilm` `96→64→48` (`c=16, b=2`, `45k`) `B=1`** | FP32 / **W8** / **W4G32** | `1.19/1.05` \| **`0.58/0.75`** \| **`0.71/0.50 µs`** | `1.33/1.24` \| `0.81/0.79` \| `0.72/0.62 µs` | `1.40–2.05×` / `1.68–2.09×` | `184/180` \| **`71/65`** \| **`52/46 KB`** | `0.0162/0.9998` \| `0.1352/0.9880` |
| **CodeDungeon `SimBaFilm` `96→64→48` `B=64`** (`64u` total) | FP32 / **W8** / **W4G32** | `25.9/23.7` \| **`20.1/15.6`** \| **`21.5/17.5 µs`** (`0.24–0.34 µs/u`) | `41.9/27.5` \| `21.8/17.9` \| `24.0/19.2 µs` | **`1.29–1.52×`** / `1.20–1.36×` | **`2.59×`** / **`3.52×`** RAM | `0.0137/0.9999` \| `0.0921/0.9941` |
| **CodeDungeon `SimBaFilm` `96→128→48` (`c=16, b=3`, `222k`) `B=1`** | FP32 / **W8** / **W4G32** | `5.76/5.18` \| **`1.93/1.80`** \| **`1.56/1.46 µs`** | `6.25/5.46` \| `2.29/2.02` \| `1.75/1.49 µs` | `2.87–2.99×` / **`3.54–3.70×`** | `895/887` \| **`279/265`** \| **`182/169 KB`** | `0.0141/0.9999` \| `0.1214/0.9915` |
| **CodeDungeon `SimBaFilm` `96→128→48` `B=64`** (`64u` total) | FP32 / **W8** / **W4G32** | `115.1/110.7` \| **`53.0/50.7`** \| **`61.4/53.9 µs`** (`0.79–0.96 µs/u`) | `126.7/120.1` \| `59.1/58.1` \| `69.7/65.4 µs` | **`2.17–2.18×`** / **`1.88–2.05×`** | **`3.21×`** / **`4.91×`** RAM | `0.0182/0.9998` \| `0.1128/0.9928` |
| **ItemForge `DenseMlp` `768→1344→32` (`b=1`, `1.08M`) `B=1`** | FP32 / **W8** / **W4G32** | `35.88/32.68` \| **`9.45/10.71`** \| **`6.61/6.48 µs`** | `38.76/35.21` \| `10.92/11.22` \| `7.73/7.64 µs` | **`3.05–3.80×`** / **`5.04–5.43×`** | `4.48/4.31` \| **`1.39/1.22`** \| **`0.94/0.76 MB`** | `0.0023/0.99996` \| `0.0211/0.9971` |
| **ItemForge `DenseMlp` `768→1344→32` `B=16`** | FP32 / **W8** / **W4G32** | `125.7/121.8` \| **`43.9/42.2`** \| **`45.3/44.1 µs`** | `154.1/130.1` \| `45.2/44.8` \| `50.5/53.8 µs` | **`2.86–2.88×`** / `2.76–2.78×` | **`3.22×`** / **`4.79×`** RAM | `0.0029/0.99996` \| `0.0220/0.9977` |

---

## 43. Wave 35C — Fused CUDA `extract_row0`, Smolgen Blend, Policy `gather_pair_add`, & Blackwell Tensor-Core Rectangular Policy Cross-Attention (`v4_policy_cuda.rs`, `v4_burn.rs`)

- **Goal**: Eliminate the remaining outside-trunk bottlenecks on `V4Model` (`crates/cortex-nn/src/v4_burn.rs`):
  1. `tokens[:, 0:1, :]` in `forward_value` and 3× `x[:, 0:1, :]` in Smolgen previously materialized 4× `[B, N, D]` zero-fill + `slice_assign` + full-tensor add chains in backward.
  2. `forward_policy_q` recomputed `pad_penalty_2d`, built two `[B, A, N]` one-hot masks, ran 2× dense batched gather-GEMMs with 4× BF16↔F32 casts, and ran unfused Policy Cross-Attention (6× `reshape+swap_dims` contiguous copies, 4× BF16↔F32 casts, materialized `[B*H, A, N]` scores/probs, and pure-BF16 `try_fused_scale_mask_softmax` bypass).
- **Architecture (`crates/cortex-nn/src/v4_policy_cuda.rs` + minimal hooks in `v4_burn.rs` & `lib.rs`; zero edits to `v4_cuda_kernels.rs`, `v4_moe_burn.rs`, `Cargo.toml`)**:
  - **`try_fused_extract_row0`**: Vectorized `[B, N, D] -> [B, D]` forward; backward probes `burn_autodiff::grads::Gradients::remove::<Cuda>(&probe)` + `can_mut() && is_contiguous()` to accumulate `d_y` directly in-place onto row 0 of an existing `d_x` buffer (**0 `[B, N, D]` temp allocations**), falling back to a single fused zero+row0-write kernel when `d_x` does not yet exist.
  - **`try_fused_smolgen_blend`**: Single-kernel fused `[B, 2*H]` tanh-gate + `[1, H, pb]` dual-basis blend (1 fwd + 2 zero-atomic bwd kernels), active for `AMP-BF16` & pure `Cuda<bf16>` (`use_bf16 || ab.dtype() == DType::BF16`; kept on unfused FP32 path so `wave31b_full_v4_model_parity` stays strictly inside its `1e-3` TF32 tolerance).
  - **`pad_penalty_2d` reuse**: Computed once in `V4Model::forward` and passed into both `forward_trunk` and `forward_policy_q_with_pad_penalty` (preserving all public signatures).
  - **`try_fused_gather_pair_add`**: Single-op fused `act_e + gather(actor_e, actor_idx) + gather(target_e, target_idx)` with explicit upfront `assert_eq!` shape validation, OOB/negative sentinel zero-masking, zero-copy `d_act_e` pass-through, and a single zero-atomic backward kernel accumulating both `d_actor_e` and `d_target_e` (register-resident `D <= 256` + general `D > 256`, chunked 64-int SMEM for arbitrary `A`). Keeps the shared 4-way `linear_multi_3d_impl([actor_proj, target_proj, pol_k, pol_v], tokens)` intact while eliminating `n_range`, `actor_oh`, `target_oh`, 2× dense gather-GEMMs, 4× casts, and 2× `+`.
    - *A/B-proven revert*: Pre-projection 2-op `try_fused_gather_tokens` (before `actor_proj` / `target_proj`) **regressed** on RTX 5070 Ti (`0.86×–0.97×` at `N=16/32/64 A=16`) because splitting `linear_multi_3d_impl` + running 2 separate `d_tokens [B,N,192]` scatter-adds cost more than the Tensor-Core matmul savings, so it was reverted and deleted in favor of `try_fused_gather_pair_add`.
  - **`try_fused_policy_cross_attn`**: Rectangular `[B, A, H*32] × [B, N, H*32] -> [B, A, H*32]` (`1 <= A, N <= 64`, `head_dim == 32`, dual-dtype `{F32, BF16}` plus mixed AMP-BF16 `Q=F32, K/V/O=BF16` with `F32` `pol_logits`/`q_pred` preserved). Uses Blackwell Tensor-Core `mma.sync.aligned.m16n8k16` + `ldmatrix.x4{.trans}` for `BF16` when supported, and XOR-swizzled bank-conflict-free IEEE-FP32 scalar fallback otherwise.
  - **Runtime A/B Toggle**: `wave35c_mode` (`0=off`, `1=row0+smolgen_blend`, `2=policy_gather+cross_attn`, `3=both`, also configurable via `W35C_MODE` env var).
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo check -p cortex-nn --features gpu-cuda --lib --tests`, `cargo test -p cortex-nn --features burn-ndarray v4_burn` (3/3 PASS).
  - **Isolated CUDA parity** (`N, A ∈ {1, 7, 16, 32, 64}`, masked/all-masked, negative/OOB/duplicate/all-invalid indices, `A > 64`, `D > 256`): `row0` (`0.00e0` fwd / `5.96e-8` bwd), `smolgen_blend` (`5.96e-8` / `9.54e-7`), `gather_pair_add` (`2.38e-7` / `4.77e-7`), `cross_attn` (`FP32 1.19e-7 / 2.98e-7`, `AMP-BF16 4.12e-3 / 9.02e-3`, `pure-BF16 4.12e-3`).
  - **Full `V4Model` parity (seeded non-zero FiLM + Smolgen weights, `192×3`)**: `FP32` (`out=2.24e-4`, `grad=4.86e-5`), `AMP-BF16` (`out=1.33e-3`, `grad=5.49e-4`), `pure-BF16` (`out=5.37e-3`), + 5-step `V4FusedAdamW` PASS.
  - **Zero regressions**: `wave28_` (2/2 PASS), `wave31b_` (3/3 PASS incl. `wave31b_full_v4_model_parity` & `V4MoeModel`), `wave34c_` (1/1 PASS).

Clean solo GPU 2-run synced RTX 5070 Ti A/B benchmarks (`V4Model tactical_192x3`, `B=512`, `W28+31B+34C+V4FusedAdamW` baseline = `off`, medians across R1 | R2):

| Workload (`B=512`) | `off` med (R1 \| R2) | `row0` med (R1 \| R2) | `pol` med (R1 \| R2) | **`both` med (R1 \| R2)** | **`both` Speedup (R1 \| R2)** |
|---|---:|---:|---:|---:|---:|
| **Micro Policy Head `N=32 A=16`** | `2.80 \| 3.02 ms` | — | — | **`2.46 \| 2.31 ms`** | **`1.14× \| 1.30×`** |
| **Micro Policy Head `N=64 A=16`** | `3.40 \| 3.42 ms` | — | — | **`2.50 \| 2.58 ms`** | **`1.36× \| 1.32×`** |
| **Micro Policy Head `N=64 A=32`** | `3.50 \| 2.86 ms` | — | — | **`3.03 \| 2.48 ms`** | **`1.15× \| 1.16×`** |
| **AMP-BF16 Train `static N=16 A=16`** | `10.39 \| 10.14 ms` | `9.73 \| 10.39 ms` | `10.18 \| 10.04 ms` | **`9.71 \| 9.77 ms`** | **`1.07× \| 1.04×`** |
| **AMP-BF16 Train `static N=64 A=16`** | `23.01 \| 23.00 ms` | `23.55 \| 22.96 ms` | `22.98 \| 22.55 ms` | **`23.17 \| 22.45 ms`** (min `21.87 \| 21.60`) | **`0.99× \| 1.02×`** (sep `1.07×`) |
| **AMP-BF16 Train `smolgen N=16 A=16`** | `13.85 \| 12.25 ms` | `10.35 \| 10.93 ms` | `11.86 \| 12.96 ms` | **`9.90 \| 12.20 ms`** (min `9.42 \| 9.16`) | **`1.40× \| 1.00×`** (min `1.16×`) |
| **AMP-BF16 Train `smolgen N=32 A=16`** | `14.55 \| 16.97 ms` | `13.53 \| 13.62 ms` | `13.96 \| 15.26 ms` | **`13.49 \| 13.92 ms`** | **`1.08× \| 1.22×`** |
| **AMP-BF16 Train `smolgen N=64 A=16`** | `24.73 \| 24.34 ms` | `23.52 \| 23.08 ms` | `24.14 \| 23.61 ms` | **`23.08 \| 22.79 ms`** | **`1.07× \| 1.07×`** (`-1.55..-1.65 ms`) |
| **AMP-BF16 Train `smolgen N=16 A=32`** | `14.25 \| 12.57 ms` | `12.84 \| 10.56 ms` | `13.63 \| 11.21 ms` | **`11.74 \| 11.12 ms`** | **`1.21× \| 1.13×`** |
| **AMP-BF16 Train `smolgen N=32 A=32`** | `16.56 \| 14.65 ms` | `15.25 \| 14.12 ms` | `15.52 \| 13.58 ms` | **`14.45 \| 13.48 ms`** | **`1.15× \| 1.09×`** |
| **AMP-BF16 Train `smolgen N=64 A=32`** | `24.86 \| 24.64 ms` | `24.20 \| 23.51 ms` | `24.38 \| 24.33 ms` | **`23.45 \| 23.28 ms`** | **`1.06× \| 1.06×`** (`-1.36..-1.41 ms`) |
| **Pure-BF16 Infer `smolgen N=16 A=16`** | `4.51 \| 4.86 ms` | `4.28 \| 4.74 ms` | `4.24 \| 4.95 ms` | **`3.87 \| 3.82 ms`** | **`1.17× \| 1.27×`** |
| **Pure-BF16 Infer `smolgen N=64 A=16`** | `7.77 \| 7.94 ms` | `7.39 \| 7.37 ms` | `7.81 \| 7.42 ms` | **`7.23 \| 7.02 ms`** | **`1.07× \| 1.13×`** |
| **Pure-BF16 Infer `smolgen N=64 A=32`** | `7.72 \| 7.84 ms` | `7.39 \| 7.82 ms` | `7.66 \| 7.74 ms` | **`7.14 \| 7.28 ms`** | **`1.08× \| 1.08×`** |

Separate-process steady-state throughput & `nvidia-smi` VRAM delta (`B=512, N=64, A=16`, solo RTX 5070 Ti):

| Mode (`B=512 N=64 A=16`) | `off` ms (s/s) | **`both` ms (s/s)** | **Speedup** | `nvidia-smi` VRAM Δ (`off → both`) |
|---|---:|---:|---:|---|
| **AMP-BF16 Train `static`** | `22.50 ms` (`22,757`) | **`20.94 ms` (`24,453`)** | **`1.07×` (`-1.56 ms`)** | `1368 → 1359 MiB` (`-9 MiB`) |
| **AMP-BF16 Train `smolgen`** | `22.53 ms` (`22,723`) | **`21.51 ms` (`23,807`)** | **`1.05×` (`-1.02 ms`)** | `1335 → 1389 MiB` (`+54 MiB` pool HWM) |
| **Pure-BF16 Infer `static`** | `6.48 ms` (`79,031`) | **`5.40 ms` (`94,832`)** | **`1.20×` (`-1.08 ms`)** | `585 → 625 MiB` (pool parity; prior solo run `573 → 511 MiB`, `-62 MiB`) |
| **Pure-BF16 Infer `smolgen`** | `5.92 ms` (`86,494`) | **`5.44 ms` (`94,172`)** | **`1.09×` (`-0.48 ms`)** | `561 → 579 MiB` (Smolgen infer tax eliminated to **`+0.04 ms`** vs static) |

*(Note: Although `try_fused_extract_row0` eliminates transient `[B, N, D]` zero-fill/slice-assign backward allocations in-place, CubeCL's steady-state VRAM pool high-water mark at `B=512 N=64` is governed by the 3-layer trunk `dW`/FFN buffers, so process-level `nvidia-smi` delta remains roughly pool-neutral.)*

---

## 44. Wave 36B — Multi-Tensor Grouped `V4FusedAdamW` + CubeCL `max_bindings` Guard + Wave 34C MMA Bwd 4-Warp `d_weff` & `bf16x2` I/O (`v4_optim_cuda.rs`, `v4_cuda_kernels.rs`)

- **Goal**: Eliminate small-tensor host launch overhead in CUDA `V4FusedAdamW` (`41–100` params/step), guard CubeCL storage-buffer binding limits across CUDA & WGPU/Vulkan, and accelerate Wave 34C Blackwell `mma.m16n8k16` FlashPairBias backward Phase-3 `d_weff` + global BF16 I/O while validating `pb=64 / N=63` edge cases against FP64.
- **Changes** *(only `v4_optim_cuda.rs`, `v4_cuda_kernels.rs`, `benchmarks/experiments.jsonl`, `docs/OPTIMIZATIONS.md`; `v4_burn.rs`, `v4_moe_*.rs`, `Cargo.toml`, `Cargo.lock` 100% untouched)*:
  - **Part B1 — Binding-Limit Guard + CUDA Grouped Small-Tensor `V4FusedAdamW`** (`crates/cortex-nn/src/v4_optim_cuda.rs`):
    - **Binding-limit guard (CUDA + WGPU/Vulkan)**: queries `R::client(&device).properties().hardware.max_bindings` (`1024` on CUDA; `max_storage_buffers_per_shader_stage - 1` on WGPU/Vulkan) before submitting single-tensor (`7/9` small, `8/10` large, `3` EMA-only) or grouped (`7G/9G`) ops, cleanly falling back to generic Burn on tight adapters without crashing.
    - **Zero-reshape CUDA grouped launch (`G=8, len <= 65536`)**: collects rank-erased `FusionTensor`s via `ModuleVisitor` (0 `.reshape()` fusion IR ops, flat traversal-order `Vec<Option<SlotAction>>` instead of `HashMap`), buckets eligible CUDA F32 small params by `(device, vec_size, init_mv)`, and launches `1` CTA (`256` threads) per parameter (`CubeCount::Static(G, 1, 1)`) via distinctly named `fused_adamw_grouped[_ema]_w36b_kernel` (`Sequence<Array<Vector<f32, N>>>`, single shared 2 KiB SMEM reused across slots, independent per-slot `step_size`/`inv_bc2`/`len_vec`, full P0 IEEE-754 integer-bit NaN/Inf + `|g| < 2^60` overflow guards). Large tensors (`len > 65536`) and WGPU/Vulkan Wave64 paths stay on the portable path.
  - **Part B2 — Wave 34C MMA Bwd Multi-Warp Phase-3 `d_weff` + `bf16x2` I/O + `pb=64/N=63` Parity** (`crates/cortex-nn/src/v4_cuda_kernels.rs`):
    - Distinctly named `flash_fused_pair_attn_mma_bwd_v2_w36b_kernel` (busting CubeCL 0.10.0 on-disk PTX cache):
      - **Multi-warp Phase-3 `d_weff` histogram**: `hist_warps = min(num_tiles, 4)` for `pb <= 32` and capped at `2` for `pb > 32` (keeping SMEM `<= 44.25 KiB`, never aliasing BF16/F32 SMEM), independent `[bucket][warp][lane]` FP32 slots, unconditional `sync_cube()`, distributed cross-warp bucket reduction in fixed warp order `w = 0..hist_warps`.
      - **Aligned 32-bit `Vector<bf16, Const<2>>` I/O**: halves global load/store instructions for `Q`, `K`, `V`, `Out`, `dO`, `dQ`, `dK`, `dV` across both packed QKV and unpacked BNHD layouts while preserving guarded tail rows (`r < N`).
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --all-targets`, `cargo test -p cortex-nn --features burn-ndarray --lib -- v4_optim`, `cargo check -p cortex-nn --features burn-ndarray,gpu-wgpu,gpu-cuda --tests`, `cargo check -p cortex-nn --features gpu-cuda` ALL PASS.
  - GPU parity (`--release --features gpu-cuda`): `v4_optim_cuda_` **5/5 PASS** (incl. `v4_optim_cuda_binding_limit_guard_fallback` at simulated limits `6/8/10`, `v4_optim_cuda_grouped_parity_and_edge_cases` `< 1e-7` vs `G=1` across 10-step `V4Model` & `V4MoeModel`, frozen/thawed `bc1`/`bc2`, missing-grad EMA-only, single-slot NaN/±Inf/`1e20`/zero, checkpoint resume), `wave36b_w34c_edge_and_dweff_parity` (`N ∈ {15,31,33,47,63} × pb ∈ {32,33,64}` × repeated buckets × cancellation-sensitive `d_weff` × static/Smolgen × packed/unpacked × `d_weff`-only vs FP64: `qkv=2.54e-3`, `dweff=1.68e-2`, `dweff_only=0.00e0`, **`bf16x2` vs scalar = `0.00e0` bit-exact**), plus full regressions `wave34c_`, `wave35b_` (2/2), `wave28_` (2/2), `wave31b_` (2/2) ALL PASS.

Synced solo RTX 5070 Ti (`sm_120`, 2 release interleaved A/B runs, `B=512, A=16`, `AMP-BF16 + W28 + W31B + W34C + W35B + V4FusedAdamW`):

| Sub-Part / Workload (`med ms`: R1 \| R2) | Baseline | **Wave 36B Winner** | Speedup (R1 \| R2) | Kept? |
|---|---|---|---:|---|
| **B1 Iso `V4FusedAdamW` `MoE_static` (`93` p)** | `G1`: `2.269 \| 2.273 ms` | **`G8_64k`: `1.848 \| 1.998 ms`** (`G4_64k` R2 `1.821`) | **`1.23× \| 1.14×`** (`1.25×` `G4`) | **KEPT (`G=8, <=64k`)** |
| **B1 Iso `V4FusedAdamW` `MoE_smolgen` (`100` p)** | `G1`: `2.317 \| 2.315 ms` | **`G8_64k`: `1.804 \| 1.926 ms`** (min `1.630`) | **`1.28× \| 1.20×`** | **KEPT** |
| **B1 Full `V4_static N=16 / 32 / 64` (R2)** | `G1`: `9.60 / 11.00 / 19.26 ms` | **`G8`: `9.03 / 10.69 / 19.06 ms`** (min `18.97`) | **`1.06× / 1.03× / 1.01×`** (R1 `N=64` `1.15×`) | **KEPT** |
| **B1 Full `MoE_static N=16 / 32 / 64`** | `G1`: `13.85(R2) / 16.38(R1) / 25.24(R1)` | **`G8`: `13.04 / 15.68 / 25.05 ms`** (min `24.40`) | **`1.06× / 1.04× / 1.01×`** | **KEPT** |
| **B1 Full `MoE_smolgen N=16 / 32 / 64`** | `G1`: `15.91 / 18.61(R2) / 27.55\|27.63` | **`G8`: `15.24 / 17.73 / 26.66\|27.02 ms`** | **`1.04× / 1.05× / 1.03×\|1.02×`** | **KEPT** |
| **B2 Micro `pb=32` packed `N=32 / 64`** | `h1_s`: `1.16\|1.18` / `2.47\|2.51 ms` | **`h4_v2`: `1.05\|1.06` / `1.96\|1.94 ms`** (min `1.57`) | **`1.10–1.11×` / `1.26–1.29×`** | **KEPT (`4w + bf16x2`)** |
| **B2 Micro `pb=32` unpacked `N=32 / 64`** | `h1_s`: `1.21\|1.26` / `2.45\|2.46 ms` | **`h4_v2`: `1.07\|1.13` / `1.99\|1.98 ms`** | **`1.13–1.11×` / `1.24×`** | **KEPT** |
| **B2 Micro `pb=64` generic `N=64` (`2w` cap)** | `h1_s`: `1.98 \| 1.91 ms` | **`h4_v2`: `1.61 \| 1.59 ms`** (min `1.16`) | **`1.23× \| 1.20×`** | **KEPT (`<=44.25 KiB`)** |
| **B2 Full `V4_static N=32 / 64` (G1 fixed)** | `h1_s`: `11.78\|11.71` / `22.17\|21.50 ms` | **`h4_v2`: `11.56\|11.25` / `19.33\|19.26 ms`** | **`1.02–1.04×` / `1.15–1.12×`** (`-2.2..-2.8 ms`) | **KEPT** |
| **B2 Full `V4_smolgen N=32 / 64` (G1 fixed)** | `h1_s`: `12.89\|12.98` / `22.17\|22.01 ms` | **`h4_v2`: `12.40\|12.15` / `21.14\|21.16 ms`** | **`1.04–1.07×` / `1.05–1.04×`** | **KEPT** |

---

## 45. Wave 37C — MCTS & Gumbel Chance Backup Locality & Zero-Redundant-Hash (`cortex-search`)

- **Problem**: Profiling & audit of `crates/cortex-search/src/mcts.rs` (shared by `StochasticMcts::search_into` and `GumbelSearch::search_chance_with_scratch`) exposed four avoidable hot-path costs per simulation:
  1. `create_chance_node` computed `state_hash()` twice for every fresh exact outcome, and `step_sampled_outcome` hashed temporary tail states even when `!check_cycle` (`budget.is_some() && action_cost > 0.0`).
  2. `select_exact_outcome` and `recompute_chance_q` walked exact outcomes via `o.next_outcome` linked pointer chasing despite exact outcomes being allocated consecutively in `chance_outcomes`.
  3. Sampled `recompute_chance_q` scanned the entire outcome linked list twice (first to sum `sample_count` + tail counts, then to accumulate expected value).
  4. Decision backup unconditionally rescanned all sibling edges (`O(A)`) on every backup step to recompute `child_visits`, `min_q`, `max_q`, and `bellman_value`.
- **Changes (`crates/cortex-search/src/mcts.rs`)** — **all 4 parts kept**, `DecisionSlot` & `ChanceNodeSlot` const-asserted `<= 64 B` (1 cache line):
  1. **Zero duplicate hashing**: widened preallocated `scratch_fresh_outcomes: Vec<(NodeId, u64)>` (0 steady-state allocs) to carry each fresh outcome's hash into `DecisionSlot::new`; gated tail-bucket `state_hash()` inside `if check_cycle`.
  2. **Contiguous exact-outcome iteration**: iterate `&self.chance_outcomes[first..first + count]` in `select_exact_outcome` and dedicated `recompute_exact_chance_q` (checking `o.child_decision != NONE_ID` first; verified 32-byte linear stride with hoisted slice check in Zen-5 ASM), guarded by a debug contiguity invariant assertion; sampled nodes retain linked traversal.
  3. **O(1) sampled chance denominator**: `recompute_sampled_chance_q` uses `ch.visits as f64` directly when `0 < ch.visits < u32::MAX` (exact in `f64` for all `u32`), with `#[cold] #[inline(never)] sampled_total_weight_fallback` for zero/saturation and `debug_assert_eq!` proving `ch.visits == sum(sample_count) + tail_visits + tail_self_loops` across all sampled tests.
  4. **Incremental decision backup extrema & visits**: maintains `child_visits = prev.saturating_add(1)` and `(min_q, max_q, bellman_value)` incrementally on first-visit, unchanged-Q, sole-visited-child, and non-inward updates; outlines `#[cold] #[inline(never)] rescan_decision_extrema` strictly for inward extremum moves or non-finite / signed-zero edge cases (`debug_assert_eq!` verifies exact `to_bits()` parity against full scan on every backup).
- **Verification**:
  - Bit-exact `to_bits()` differential parity across 17 golden `a11392f` scenarios (exact SSP oracle, wide exact, sampled cap + tail catastrophes, cycles, self-loops, zero-mass, `budget ∈ {None, 0, 1, 50, 200}`, explicit `step_simulation` final RNG state) + hash-call count test + non-finite/signed-zero edge-case test.
  - Zero steady-state heap allocations in `--release`: `search_zero_alloc` (4/4 PASS, 0 allocs) & `zero_alloc_hot_search` (1/1 PASS, 0 allocs).
  - Full workspace gates: `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` & `RUSTFLAGS="-D warnings" cargo test --workspace --all-targets` PASS.

2-run Zen-5 (`AMD Ryzen 7 9800X3D`, `RUSTFLAGS="-C target-cpu=native"`) before (`a11392f`) vs after (`Wave 37C`) benchmarks:

| Workload | Baseline R1 \| R2 (`med` / `min`) | Wave 37C R1 \| R2 (`med` / `min`) | **Speedup (`med` / `min`)** |
|---|---:|---:|---:|
| **Wave14 MCTS Exact (`512 sims`, 16A×8O)** | `146.72 \| 136.71 us` | **`104.07 \| 120.90 us`** | **`1.26×`** |
| **Wave14 MCTS Craft SSP (`600 sims`)** | `34.37 \| 30.23 us` | **`27.86 \| 27.86 us`** | **`1.16×`** |
| **Deep Exact MCTS (`1024 sims`, 16A×8O, d=6)** | `307.98 \| 286.26` (`min 273.91`) | **`230.11 \| 241.99`** (`min 228.05`) | **`1.26×` / `1.20×`** |
| **Sampled MCTS `budget=None` (`1024 sims`, 16A×24O cap=12)** | `163.43 \| 158.69` (`min 155.24`) | **`135.11 \| 134.40`** (`min 132.32`) | **`1.20×` / `1.17×`** |
| **Sampled MCTS `budget=50` (`1024 sims`, 16A×24O cap=12)** | `177.15 \| 178.47` (`min 168.53`) | **`146.33 \| 147.04`** (`min 144.48`) | **`1.21×` / `1.17×`** |
| **Gumbel Exact (`B=512`, 16A×8O)** | `110.21 \| 120.25` (`min 106.71`) | **`94.37 \| 94.22`** (`min 89.78`) | **`1.22×` / `1.19×`** |
| **Gumbel Sampled `budget=50` (`B=512`, 16A×24O cap=12)** | `63.46 \| 64.56` (`min 62.48`) | **`54.08 \| 56.61`** (`min 52.96`) | **`1.16×` / `1.18×`** |

---

## 46. Wave 37B — Zen-5 Narrow FP32 Head Microkernels (`8x/4x/2x/1x` × `{48, 32, 16}` in `simd.rs`)

- **Goal**: Eliminate redundant multi-pass `K` traversals and `B=1` accumulator serialization in `simd.rs::avx512::gemm_packed64` for narrow FP32 output heads (`ItemForge 1344→32`, `CodeDungeon 64/128→48`, `V4 192→32/48`, `MoE Router 192→16`) with **0-ULP bit-exact parity**, **zero `.cbin` changes**, and **zero ZMM/GPR stack spills**.
- **Kept — Part 1 (`crates/cortex-nn/src/simd.rs`)**:
  - Replaced the per-16-column `while sub + 16 <= rem` remainder loop in `avx512::gemm_packed64` with three `#[inline(always)]` `#[target_feature(enable = "avx512f,fma")]` single-K-pass helpers: `gemm_packed_tail48` (`8x48 / 4x48 / 2x48 / 1x48`), `gemm_packed_tail32` (`8x32 / 4x32 / 2x32 / 1x32`), and `gemm_packed_tail16` (`8x16 / 4x16 / 2x16 / 1x16`), keeping the exact scalar `1..15`-col remainder and `O64` weight layout untouched.
  - Reloading `b0..b2` outside the inner `K` loop in `8x48` keeps peak live ZMMs `<= 28 <= 32`; `8x` row blocking cuts weight traffic by 33% on `B=16` (`1344→32`: 2 passes vs 3 for `6x32` and 4 for `4x32`) and saturates Zen-5's 2× 512-bit FMA pipes on `8x16` (`{1to16}` embedded broadcasts).
  - **Native release ASM audit** (`cargo rustc --release -p cortex-nn --lib -- --emit=asm`, `RUSTFLAGS="-C target-cpu=native"`): **`0` ZMM stack spills and `0` GPR stack spills across all `21` inner FMA loops** in `avx512::gemm_packed64`.
- **Reverted — Part 2 (Compact `O16` MoE Router Packing in `v4_moe.rs`)**:
  - Prototyped `[K, 16]` router packing for `K <= 16` (`48 KiB → 12 KiB` per layer, `-108 KiB` RAM on `192×3` MoE). Isolated `192→16` microbench beat `O64_8x16` by `1.62×` at `B=1` (`0.157→0.097 µs`) and `1.05×` at `B=64..256` (`5.75→5.48 µs`), **but** once Part 1's `8x16` tail already accelerated `O64 192→16` by `1.60×`, the remaining `O64 → O16` router savings (`0.09–0.80 µs` across 3 layers = `~0.12%` of total MoE latency) produced **zero measurable end-to-end gain** on 2-run `v4_wave30b_moe_batch_cpu_bench` and `v4_wave32a_w4_moe_and_delta_bench` (1T & 16T). Reverted per `AGENTS.md` (*No gain = revert*); `v4_moe.rs` remains untouched.
- **Verification**:
  - **0-ULP bit-exact parity** (`wave37b_gemm_packed64_narrow_bit_exact_parity`): PASS across all `1,568` combinations `M ∈ {1,2,3,4,5,7,16,64} × K ∈ {1,15,16,64,128,192,1344} × O ∈ {1,15,16,31,32,33,47,48,49,63,64,65,96,112} × (±bias)` against the pre-Wave-37B AVX-512 kernel.
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `RUSTFLAGS="-D warnings" cargo test --workspace --all-targets` (all pass), `cargo test --release -p cortex-nn --test v4_zero_alloc` (**18/18 = 0 allocs**).

2-run Zen-5 interleaved A/B microbench (`wave37b_narrow_fp32_head_bench`, `RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 9800X3D):

| Shape | Batch `B` | Old med (R1 / R2) | New med (R1 / R2) | New min (R1 / R2) | Speedup (med / min) |
|---|---:|---:|---:|---:|---:|
| **`ItemForge 1344→32`** | `1` | `2.035 / 2.023 µs` | **`1.071 / 1.056 µs`** | `1.054 / 1.050 µs` | **`1.90–1.92×`** / `1.92×` |
| **`ItemForge 1344→32`** | `16` | `8.274 / 8.248 µs` | **`4.692 / 4.739 µs`** | `4.393 / 4.228 µs` | **`1.74–1.76×`** / **`1.87–1.94×`** |
| **`CodeDungeon 64→48`** | `1` | `0.091 / 0.091 µs` | **`0.058 / 0.058 µs`** | `0.057 / 0.058 µs` | **`1.55–1.56×`** / `1.55×` |
| **`CodeDungeon 64→48`** | `64` | `2.008 / 2.006 µs` | **`1.241 / 1.240 µs`** | `1.235 / 1.235 µs` | **`1.62×`** / `1.60–1.61×` |
| **`CodeDungeon 128→48`** | `1` | `0.207 / 0.205 µs` | **`0.107 / 0.107 µs`** | `0.107 / 0.107 µs` | **`1.92–1.93×`** / `1.92×` |
| **`CodeDungeon 128→48`** | `64` | `4.404 / 4.362 µs` | **`2.486 / 2.418 µs`** | `2.420 / 2.411 µs` | **`1.77–1.80×`** / `1.81×` |
| **`V4 192→32`** | `1 / 4 / 16 / 64` | `0.254 / 0.297 / 1.154 / 4.608 µs` | **`0.157 / 0.202 / 0.620 / 2.471 µs`** | `0.157 / 0.198 / 0.612 / 2.438 µs` | **`1.61–1.64× / 1.42–1.47× / 1.86–1.87× / 1.86–1.88×`** |
| **`V4 192→48`** | `1 / 4 / 16 / 64` | `0.361 / 0.438 / 1.713 / 6.845 µs` | **`0.158 / 0.271 / 0.920 / 3.713 µs`** | `0.157 / 0.242 / 0.907 / 3.603 µs` | **`2.23–2.28× / 1.62–1.64× / 1.86× / 1.84–1.86×`** |
| **`MoE Router 192→16`** | `16 / 64 / 256` | `0.581 / 2.293 / 9.105 µs` | **`0.372 / 1.435 / 5.604 µs`** | `0.362 / 1.409 / 5.575 µs` | **`1.50–1.56× / 1.60–1.61× / 1.61–1.62×`** |

2-run end-to-end `wave36c_dense_factory_bench` impact (output heads remain FP32, so quantized `W8`/`W4G32` models gain directly):

| Model / Batch | Mode | Before p50 (R1 / R2) | After p50 (R1 / R2) | Speedup (best-of-2 / avg) |
|---|---|---:|---:|---:|
| **`ItemForge 768→1344→32` `B=1`** | `W8` / `W4G32` | `10.52 / 9.33` \| `6.88 / 6.34 µs` | **`8.30 / 8.32`** \| **`5.44 / 6.72 µs`** | **`1.12–1.27×`** (`1.19×` avg) / **`1.16×`** best |
| **`ItemForge 768→1344→32` `B=16`** | `W8` / `W4G32` | `44.05 / 41.17` \| `45.58 / 43.51 µs` | **`37.75 / 37.27`** \| **`39.41 / 40.11 µs`** | **`1.10–1.17×`** (`1.14×` avg) / **`1.10–1.12×`** |
| **`CodeDungeon 96→64→48` `B=1`** | `W8` / `W4G32` | `0.801 / 0.570` \| `0.567 / 0.514 µs` | **`0.546 / 0.541`** \| **`0.461 / 0.461 µs`** | **`1.05–1.47×`** / **`1.11–1.23×`** |
| **`CodeDungeon 96→128→48` `B=64`** | `FP32` / `W8` / `W4G32` | `110.9/105.3` \| `56.5/50.2` \| `59.8/54.0 µs` | **`101.8/102.3`** \| **`47.7/47.1`** \| **`51.5/50.7 µs`** | **`1.06×`** / **`1.13×`** / **`1.11×`** |

---

## 47. Wave 37A — Universal Factory (`DenseMlp`, `SimBaFilmNet`) & Legacy (`SimBaResBlock`, `EntitySetSoftMoE`) `cubek-matmul 0.2.0` GPU Safety & Cross-Vendor Runtime Parity

- **Goal**: Close the remaining unguarded `Linear::forward` / raw `matmul` paths in `dense_burn.rs` and `burn_model.rs` exposed by Codex Astra's `a11392f` audit (e.g. CodeDungeon `SimBaFilmNet 96→64→48` BF16 `K=96` fwd & F32 `K=48` dX, ItemForge `DenseMlp 768→1344→32` BF16 `K=32` dX, odd-`stage_k` `dW` at `B=48/96/544`, and legacy 4D attention matmuls), prevent silent FiLM condition/goal row slicing, and verify runtime parity across `NdArray`, `WGPU/Vulkan`, and `CUDA` (F32 + BF16) under NaN-poisoned VRAM.
- **Changes**:
  - `crates/cortex-nn/src/dense_burn.rs`: routed all projections in `DenseMlp::forward` (`hidden_layers`, `head`) and `SimBaFilmNet::forward` (`in_proj`, `film_linear`, `head`) through `crate::v4_burn::linear_forward_2d(..., false, false)` (zero overhead on safe shapes & non-CubeCL backends); added strict `assert_eq!(c.dims(), [b, self.config.cond_dim])` before FiLM projection so excess/mismatched condition rows panic instead of silently slicing; added `.convert::<f32>()` in `push_linear`/`push_layer_norm` for BF16 `flatten_weights()` compatibility.
  - `crates/cortex-nn/src/burn_model.rs`: routed `SimBaResBlock::forward` (`fc1`, `fc2`) and all `EntitySetSoftMoE` projections (`enc_linear`, `k_proj`, `v_proj` via `linear_forward_3d`; `q1_proj`, `o1_proj`, `q2_proj`, `o2_proj`, `film_linear`, `router`, `val_fc1`, `val_fc2`, `prior_fc2` via `linear_forward_2d`; factored `forward_prior` `ctx @ w_ctx` & `actions @ w_act` via `cubek_safe_matmul_2d`); flattened 4D cross-attention matmuls (`q1@k_t`, `attn1@v`, `q2@k_t`, `attn2@v`) to `[B*H, ...]` through `cubek_safe_matmul_3d`; added `assert_eq!(g.dims(), [b, self.config.goal_dim])` before goal FiLM; added `.convert::<f32>()` in `push_linear`/`push_layer_norm`.
  - `crates/cortex-nn/tests/cross_vendor_parity.rs`: added `cross_vendor_dense_factory_cpu_parity` (default `burn-ndarray` repeatability, `CpuDenseNet`/`CpuNet` parity, and `cond`/`goal` mismatch panic coverage), `cross_vendor_wgpu_dense_factory_parity`, and `cross_vendor_cuda_dense_factory_and_legacy_p0_parity` across hazardous `B ∈ {1, 48, 64, 96, 512, 544}` covering forward, input/condition gradients, every parameter gradient, 3 optimizer updates, explicit finite-before-reduction assertions, and VRAM NaN/1e30 poisoning.
- **Verification**:
  - CPU gates: `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo test --workspace --all-targets` (all pass), `cargo test -p cortex-nn --features burn-ndarray --test cross_vendor_parity` (2/2 pass), `cargo test -p cortex-nn --features burn-ndarray --lib -- dense` (9/9 pass) + `burn_model_matches_cpu_net` (1/1 pass), `cargo check -p cortex-nn --features burn-ndarray,gpu-wgpu,gpu-cuda --tests` (pass).
  - GPU runtime parity on `NVIDIA GeForce RTX 5070 Ti` (all 54/54 model×batch×backend cases pass with **`non_finite = 0`** under NaN-poisoned VRAM; WGPU/Vulkan parity validates WebGPU/Vulkan SPIR-V on the reported adapter only):

| Backend (Poisoned VRAM, `B ∈ {1,48,64,96,512,544}`) | Model | `non_finite` | Peak `fwd` err | Peak `in_g` err | Peak `p_g` err | Peak 3-step `w_mae` / `w_max` |
|---|---|---:|---:|---:|---:|---:|
| **WGPU Vulkan SPIR-V F32** (`V4FusedAdamW` ×3) | `DenseMlp 768→1344→32` | **0** | `4.92e-7` | `9.90e-10` | `2.05e-8` | `7.36e-10` / `2.60e-6` |
| **WGPU Vulkan SPIR-V F32** (`V4FusedAdamW` ×3) | `SimBaFilmNet 96→64→48` | **0** | `9.54e-7` | `8.38e-9` | `1.93e-8` | `4.29e-8` / `1.71e-4` |
| **WGPU Vulkan SPIR-V F32** (`V4FusedAdamW` ×3) | `EntitySetSoftMoE d=48` | **0** | `1.43e-6` | `1.01e-8` | `1.02e-7` | `6.04e-8` / `7.41e-5` |
| **CUDA F32 / TF32** (`V4FusedAdamW` ×3) | `DenseMlp 768→1344→32` | **0** | `1.44e-4` | `2.53e-7` | `5.28e-6` | `8.71e-7` / `1.89e-3` |
| **CUDA F32 / TF32** (`V4FusedAdamW` ×3) | `SimBaFilmNet 96→64→48` | **0** | `1.50e-3` | `6.01e-6` | `2.62e-5` | `1.58e-6` / `1.95e-3` |
| **CUDA F32 / TF32** (`V4FusedAdamW` ×3) | `EntitySetSoftMoE d=48` | **0** | `2.83e-3` | `1.47e-5` | `8.37e-5` | `1.42e-5` / `2.91e-3` |
| **CUDA BF16-cast** (`SGD` ×3, `DType::BF16`) | `DenseMlp 768→1344→32` | **0** | `2.37e-3` | `1.26e-5` | `1.37e-4` | `2.83e-5` / `2.39e-4` |
| **CUDA BF16-cast** (`SGD` ×3, `DType::BF16`) | `SimBaFilmNet 96→64→48` | **0** | `2.17e-2` | `3.43e-4` | `8.15e-4` | `1.10e-4` / `1.05e-3` |
| **CUDA BF16-cast** (`SGD` ×3, `DType::BF16`) | `EntitySetSoftMoE d=48` | **0** | `6.96e-2` | `4.19e-4` | `2.17e-3` | `8.76e-5` / `1.26e-3` |
---

## 48. Wave 36A — CUDA MoE Packed QKV + Fused Expert Weight Pack/Cast + `V4MoePreparedInfer` + Top-K Sum-Order & Unequal-Width `out_bf16` Fixes (`v4_moe_burn.rs`, `v4_moe_cuda.rs`)

- **Goal**: Eliminate the remaining per-layer launch/memory bottlenecks around Wave 35D's Sparse Top-K Grouped BF16 Tensor-Core MoE (`qkv` split overhead, per-layer `Tensor::stack` + BF16 weight cast/unstack, pure-inference weight repacking) and close Codex Astra's `6113960` correctness audit items (`3 <= top_k < K` clamp sum-order alignment, `s_ff != e_ff` AMP `out_bf16` contract) while preserving canonical `routed: Vec<V4MoeExpertBurn<B>>` `Record` paths, `ParamId`s, `.cbin` v6, P0 `cubek_safe_matmul_*` guards, and 0 host syncs.
- **Kept Winners**:
  - **Part A1 — Packed QKV in `V4MoeTransformerBlock` (`v4_moe_burn.rs`)**: mirrored Wave 35B (`linear_forward_3d_impl(&self.qkv, ...)` → `try_fused_flash_pair_bias_attn_packed_qkv`) inside `V4MoeTransformerBlock::forward_with_fused_pair_bias` with split fallback, leaving materialized attention untouched (**`1.03–1.15×`** standalone on train, **`1.03–1.11×`** on pure BF16 infer).
  - **Part A2 — Fused Expert Weight Pack+Cast (`v4_moe_cuda.rs`, `v4_moe_burn.rs`) + `V4MoePreparedInfer`**:
    - `try_fused_pack_routed_weights_bf16` (`moe_pack_weights_bf16_w36a_kernel` + `moe_unpack_weights_bwd_w36a_kernel` via CubeCL `Sequence<Array<Vector<F, N>>>`, 1 coalesced launch per `<= 8` experts, custom `Backward<Cuda, K>` for `1 <= K <= 32` supporting frozen-expert subsets): replaces `K` unsqueezes + `Tensor::cat` + `.cast(BF16)` (and backward cast + `K` slices) with **1 kernel launch** (`K=8`: **`1.29–1.44×`** isolated 3-layer pack+cast, **`1.03–1.17×`** standalone train, **`1.06–1.16×`** standalone pure BF16 infer, **`0 B`** extra backward state).
    - Opt-in immutable inference-only `V4MoePreparedInfer<B>` (`V4MoeModel::prepare_cuda_inference()`, explicitly panics on `Autodiff` training backends, never caches by `ParamId`): pre-packs `[K, D, 2*e_ff]` & `[K, e_ff, D]` BF16 weights + shared BF16 weights once (**`1.13–1.36×`** pure BF16 infer, **`90,932 s/s`** at `static N=64`).
  - **Part A3 Correctness Fixes**:
    - General Top-K (`3 <= top_k < K`) ascending expert-index denominator sum in `moe_routing_fwd_w36a_v2_kernel` matching `moe_routing_bwd_kernel` bit-for-bit across the `1e-20` clamp boundary.
    - Fixed latent `K == 32` `CUDA_ERROR_ILLEGAL_ADDRESS` in `moe_sparse_prefix_sum_w36a_kernel` (32-lane CTA never reached `lane == 32`; now writes final sentinel `k` from lane `0`).
    - Unequal-width `s_ff != e_ff` AMP `out_bf16` contract in `V4MoeFfn::eval_experts_fused_core_in`: sums `y_shared + y_routed` in FP32 and casts once to BF16 iff `use_bf16_amp && out_bf16` (preserving FP32 router).
- **Dropped After A/B**:
  - **`active_bits` routing metadata reuse (`m4_ab`)**: A/B tested on RTX 5070 Ti (`0.92–1.01×` across all 12 train/infer workloads) — `weights: [T, K]` (`<= 1 MiB`) is already L2-hot after routing, so extra `burn-fusion` handle registration + U32 allocation overhead exceeded the weight-scan savings. Reverted completely so `A1 + A2` (`m3_all`) runs faster without it.
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --all-targets`, `cargo test -p cortex-nn --features burn-ndarray --lib -- v4_moe` (16/16 pass incl. expanded `v4_moe_forward_device_static_zero_host_sync_audit`), and all 7 release GPU parity/regression tests (`wave36a_isolated_pack_routing_sum_order_parity` [`K=1..32`, unaligned, frozen, `top_k=3,8`, `K=32` bit 31, ties, clamp `±1 ULP`, underflow, all-masked, empty experts], `wave36a_cuda_v4_moe_parity` [unequal `out_bf16`, FP32/AMP-BF16/pure-BF16/`PreparedInfer`, 5-step `V4FusedAdamW`], `wave35d_*`, `wave34b_*`, `wave31b_*`) ALL PASS.

Synced solo RTX 5070 Ti (`sm_120`, 2 release interleaved A/B runs + separate-process `nvidia-smi` VRAM deltas, `V4MoeModel 192×3, K=8, top_k=2, 128/128, 2.68M` params, `B=512, A=16`, `AMP-BF16 + V4FusedAdamW` & pure `Cuda<bf16>`):

| Workload (`B=512, A=16`, med ms: R1 / R2) | Baseline `d685f7c` (`m0`) | `m1` (A1 QKV) | `m2` (A2 Pack) | **Wave 36A `m3` (A1+A2)** | **`V4MoePreparedInfer`** | Speedup (R1 / R2) | Separate-Process dVRAM (`N=64`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **ISO Pack+Cast ×3L `K=8` (fwd+bwd)** | `1.715 / 1.785 ms` | — | **`1.193 / 1.379 ms`** | — | — | **`1.44× / 1.29×`** | — |
| **Train `static N=16`** | `12.84 / 13.91 ms` | `12.34 / 12.87` | `12.63 / 12.49` | **`10.46 / 11.52 ms`** (min `10.00`) | — | **`1.23× / 1.21×`** | — |
| **Train `static N=32`** | `15.32 / 16.03 ms` | `13.92 / 14.38` | `14.03 / 14.65` | **`13.11 / 13.75 ms`** (min `12.89`) | — | **`1.17× / 1.17×`** | — |
| **Train `static N=64`** | `24.41 / 25.23 ms` | `23.80 / 23.84` | `23.59 / 24.00` | **`22.65 / 22.97 ms`** (iso `22.63`, `22.6k s/s`) | — | **`1.08× / 1.10×`** | `1,347 → 1,347 MiB` (**`0 MiB`**) |
| **Train `smolgen N=16`** | `15.38 / 15.20 ms` | `13.35 / 14.34` | `13.18 / 13.07` | **`12.53 / 12.37 ms`** (min `11.10`) | — | **`1.23× / 1.23×`** | — |
| **Train `smolgen N=32`** | `17.61 / 17.50 ms` | `15.53 / 15.59` | `15.88 / 15.35` | **`14.59 / 14.43 ms`** (min `14.10`) | — | **`1.21× / 1.21×`** | — |
| **Train `smolgen N=64`** | `26.45 / 26.89 ms` | `25.02 / 24.94` | `24.95 / 24.97` | **`24.75 / 24.42 ms`** (iso `24.94`, `20.5k s/s`) | — | **`1.07× / 1.10×`** | `1,348 → 1,347 MiB` (**`-1 MiB`**) |
| **Pure `BF16` `static N=16`** | `4.02 / 4.29 ms` | `3.67 / 4.03` | `4.09 / 4.03` | **`3.35 / 3.55 ms`** | **`3.06 / 3.26 ms`** | `1.20/1.21×` \| **`1.32/1.31×`** | — |
| **Pure `BF16` `static N=32`** | `4.98 / 4.85 ms` | `4.52 / 4.60` | `4.44 / 4.42` | **`4.03 / 4.28 ms`** | **`3.79 / 3.92 ms`** | `1.24/1.13×` \| **`1.31/1.24×`** | — |
| **Pure `BF16` `static N=64`** | `7.01 / 7.08 ms` | `6.82 / 6.91` | `6.63 / 6.66` | **`6.40 / 6.45 ms`** (iso `5.97`, `85.8k s/s`) | **`6.22 / 6.19 ms`** (iso **`5.63`**, **`90.9k s/s`**) | `1.09/1.10×` \| **`1.13/1.14×`** (`1.23×` iso) | `545 → 538` (`-7 MiB`) / `prep 547 MiB` (`+2 MiB`) |
| **Pure `BF16` `smolgen N=16`** | `4.71 / 4.73 ms` | `4.41 / 4.26` | `4.07 / 4.12` | **`3.92 / 3.76 ms`** | **`3.73 / 3.48 ms`** | `1.20/1.26×` \| **`1.26/1.36×`** | — |
| **Pure `BF16` `smolgen N=32`** | `5.31 / 5.22 ms` | `5.33 / 4.94` | `4.80 / 4.71` | **`4.68 / 4.51 ms`** | **`4.36 / 4.32 ms`** | `1.13/1.16×` \| **`1.22/1.21×`** | — |
| **Pure `BF16` `smolgen N=64`** | `7.47 / 7.61 ms` | `7.14 / 7.40` | `6.99 / 7.10` | **`6.79 / 6.88 ms`** | **`6.60 / 6.61 ms`** | `1.10/1.11×` \| **`1.13/1.15×`** | — |


---

## 49. Wave 38D — Zen-5 `SimBaFilm` Out-of-Place `LayerNorm` + `u7` Fusion & 2-Wide AVX-512 GELU (`dense_net.rs`, `dense_quant.rs`, `simd.rs`, `v4_vnni.rs`, `v4_w4_vnni.rs`)

- **Goal**: Eliminate the residual `copy_from_slice` + extra extrema rescan inside `SimBaFilm` blocks (`dense_net.rs`) on CPU inference while preserving zero `unsafe` in `dense_net.rs`/`dense_quant.rs`, zero-alloc (`18/18 v4_zero_alloc`), `default=[]` (0 Burn/CubeCL), and 0-ULP parity across all SIMD tiers & `VnniBackend`s.
- **Kept (Part D1)**:
  - **FP32 `SimBaFilm`**: `simd::layer_norm_batch_out` (`layer_norm_batch_out_reg::<4/6/8/12>` for `d ∈ {64, 96, 128, 192}`) normalizes directly from immutable residual `buf_a` with zero `copy_from_slice`.
  - **W8 / W4Group32 `SimBaFilm`**: single-pass register-resident `layer_norm_reg::<4/6/8>` for `B=1` on Zen-5 (`Avx512` + `Avx512Vnni`), and 2-stage ROB-optimal `layer_norm_batch_out_with_minmax` → Pass-2-only `quantize_batch_u7[_gsum]_known_extrema` → `forward_prequant` for `B>=2` and general widths (preserving W4 `neg_gsum_x8`, zero extra scratch RAM).
  - **2-wide AVX-512 GELU**: `simd::avx512::gelu_zmm_x2` in `gelu_inplace` (0-ULP bit-exact with `gelu_zmm`, `0` register spills).
- **Reverted (Part D2 — Fused `GELU + extrema + u7`)**:
  - Both register-resident `gelu_reg::<4/8>` (spilled 3 ZMMs + re-broadcast 18 constants/row) and 2-stage `gelu_inplace_batch_with_minmax` + `quantize_known_extrema` regressed `-2%..-11.5%` on `B=1,4` `SimBa 96×64` vs flat `gelu_zmm_x2` + 4-wide L1D `quantize_activations_u7`. Reverted cleanly per no-gain rule.
- **ASM & Verification**:
  - Native Zen-5 release ASM (`RUSTFLAGS="-C target-cpu=native" --emit=asm`): **0 register spills**, **0 `memset` / `panic_bounds_check` calls** inside hot loops.
  - `wave38d_old_vs_new_bitwise_parity_all_tiers_backends_and_edges`: **0-ULP** old vs new & `Scalar == Avx2 == AvxVnni == Avx512Vnni` across `Scalar/Avx2/Avx512`, `SimBaFilm`/`MlpGelu`, odd dims, constant rows, `-0.0`, `1e-12`, `NaN`/`±Inf`, CDNS v1 roundtrip; `18/18 v4_zero_alloc = 0`.

2-run Zen-5 interleaved A/B (`old` unfused vs `new` Wave 38D, `Avx512`+`Avx512Vnni`, `p50` µs):

| Workload | Mode | Run 1 (`old → new`, speedup) | Run 2 (`old → new`, speedup) |
|---|---|---|---|
| **`SimBa 96×64×48 b2` 1T `B=1`** | FP32 / **W8** / **W4G32** | `1.064→1.051` (`1.012×`) / **`0.547→0.486`** (**`1.124×`**) / `0.464→0.440` (`1.056×`) | `1.020→1.048` (`0.973×`) / **`0.541→0.512`** (**`1.058×`**) / `0.456→0.467` (`0.978×`) |
| **`SimBa 96×64×48 b2` 1T `B=4`** | FP32 / **W8** / **W4G32** | `2.255→2.214` (`1.019×`) / **`1.302→1.259`** (**`1.034×`**) / `1.096→1.079` (`1.016×`) | `1.614→1.583` (`1.020×`) / **`1.065→1.015`** (**`1.049×`**) / `1.083→1.064` (`1.018×`) |
| **`SimBa 96×64×48 b2` 1T `B=64`** | FP32 / W8 / W4G32 | `23.66→23.37` (`1.013×`) / `15.23→15.32` (`0.994×`) / `16.66→16.48` (`1.011×`) | `22.88→22.53` (`1.015×`) / `14.83→14.86` (`0.998×`) / `16.15→16.25` (`0.993×`) |
| **`SimBa 96×128×48 b3` 1T `B=1`** | FP32 / **W8** / **W4G32** | `4.448→4.566` (`0.974×`) / **`1.798→1.728`** (**`1.041×`**) / `1.418→1.381` (`1.027×`) | `3.923→3.998` (`0.981×`) / **`1.753→1.704`** (**`1.029×`**) / `1.408→1.396` (`1.009×`) |
| **`SimBa 96×128×48 b3` 1T `B=64`** | FP32 / W8 / W4G32 | `104.3→103.5` (`1.008×`) / `47.17→47.65` (`0.990×`) / `51.69→51.03` (`1.013×`) | `102.9→101.8` (`1.011×`) / `47.31→47.87` (`0.988×`) / `50.15→50.73` (`0.988×`) |


---

## 50. Wave 38B — CUDA `V4MoeModel` & `V4MoePreparedInfer` Complete Wave 35C Parity (`v4_moe_burn.rs`, `v4_moe_cuda.rs`, `v4_policy_cuda.rs`)

- **Goal**: Bring `V4MoeModel` and immutable `V4MoePreparedInfer` to full Wave 35C parity (zero new production GPU kernels, zero `Record`/`ParamId`/`.cbin` v6/Cargo changes, zero host syncs) while cleaning all `--features gpu-cuda` Clippy warnings in owned files.
- **Changes**:
  - Wired all 5 Wave 35C outside-trunk & policy-head CUDA fusions into shared `forward_with_counts_impl` / `forward_trunk_with_counts_pad_impl` for both `V4MoeModel` and `V4MoePreparedInfer`:
    1. `try_fused_extract_row0` (value head & Smolgen `h0`),
    2. `try_fused_smolgen_blend` (AMP-BF16 & pure `Cuda<bf16>`, keeping FP32 unfused parity),
    3. Single `pad_penalty_2d` computation reused across trunk & policy head while preserving original `entity_mask` for MoE router & routing counts,
    4. `try_fused_gather_pair_add` (upfront `[B, A]` actor/target shape checks, delayed one-hot fallback, negative/OOB=0 & duplicate-index grad accumulation),
    5. `try_fused_policy_cross_attn` (Blackwell MMA rectangular cross-attention with `A>64`/`N>64` fallback).
  - Added independent 4-bit ablation toggles (`W38B_ROW0_SMOLGEN_MASK`, `W38B_POLICY_MASK`, `W38B_DEFAULT_MASK`) in `v4_moe_cuda.rs` and fixed remaining `gpu-cuda` Clippy lints across all 3 owned files (**0 warnings**).
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo check -p cortex-nn --features burn-ndarray,gpu-wgpu,gpu-cuda --tests`, `cargo test -p cortex-nn --features burn-ndarray --lib -- v4_moe` (16/16 incl. zero-host-sync audit), `wave38b_cuda_v4_moe_parity` (FP32/AMP-BF16/pure-BF16/bit-identical `V4MoePreparedInfer`/negative+OOB+duplicate indices/`A=70`/`N=70`/5-step `V4FusedAdamW`), plus `wave36a_*` (2/2), `wave35d_*` (2/2), `wave35c_*` (2/2) ALL PASS.

2-run synced solo RTX 5070 Ti interleaved A/B (`V4MoeModel 192×3, K=8, top_k=2, 128/128, 2.68M` params, `B=512, A=16`, median ms: R1 / R2):

| Workload | `base` (ms) | `r0_sg` (ms) | `pol` (ms) | **Wave 38B `all` (ms)** | Speedup (R1 / R2) | Separate-Process dVRAM (`N=64`) |
|---|---:|---:|---:|---:|---:|---|
| **Train `static N=16`** | `10.41 / 10.35` | `10.70 / 9.76` | `10.13 / 9.25` | **`9.01 / 9.07`** | **`1.15× / 1.14×`** | — |
| **Train `static N=32`** | `11.74 / 11.85` | `11.86 / 11.78` | `11.44 / 11.63` | **`11.54 / 11.50`** | **`1.02× / 1.03×`** | — |
| **Train `static N=64`** | `20.41 / 20.44` | `20.32 / 20.45` | `20.00 / 19.95` | **`20.34 / 20.38`** (iso `19.39`) | `1.00× / 1.00×` (min `1.02×`) | `1,383 → 1,348 MiB` (**`-35 MiB`**) |
| **Train `smolgen N=16`** | `10.68 / 10.48` | `9.69 / 11.69` | `10.12 / 12.12` | **`9.52 / 9.62`** | **`1.12× / 1.09×`** | — |
| **Train `smolgen N=32`** | `13.17 / 13.31` | `12.13 / 12.73` | `12.51 / 12.77` | **`12.15 / 11.68`** | **`1.08× / 1.14×`** | — |
| **Train `smolgen N=64`** | `21.79 / 21.87` | `20.64 / 20.67` | `21.13 / 21.31` | **`20.27 / 20.23`** | **`1.07× / 1.08×`** | `1,471 → 1,361 MiB` (**`-110 MiB`**) |
| **Pure `BF16` `static N=64`** | `7.55 / 6.48` | `6.87 / 6.41` | `6.61 / 6.20` | **`7.06 / 6.22`** | **`1.07× / 1.04×`** | — |
| **Pure `BF16` `smolgen N=64`** | `6.85 / 6.89` | `6.52 / 6.59` | `6.64 / 6.68` | **`6.32 / 6.30`** (iso **`5.82`**, `87.9k s/s`) | **`1.08× / 1.09×`** | `587 → 545 MiB` (**`-42 MiB`**) |
| **`PreparedInfer` `static N=64`** | `6.28 / 6.20` | `6.17 / 6.24` | `5.94 / 5.89` | **`5.85 / 5.87`** | **`1.07× / 1.06×`** | — |
| **`PreparedInfer` `smolgen N=64`** | `6.54 / 6.58` | `6.28 / 6.41` | `6.24 / 6.29` | **`5.99 / 6.07`** (iso **`5.48`**, **`93.5k s/s`**) | **`1.09× / 1.08×`** | `544 → 547 MiB` (`+3 MiB`) |


---

## 51. Wave 38A — Portable Cross-Vendor `gpu-wgpu` / Vulkan SPIR-V Fused PairBias FlashAttention (`v4_wgpu_kernels.rs`, `v4_burn.rs`, `tests/cross_vendor_parity.rs`)

- **Goal**: Eliminate post-P0 WGPU Autodiff's **16× attention GEMM padding amplification** (`64×32×64` / `64×64×32` padded to `128³` = `192 MiB`/output at `B=512, H=6`) and the `256 MiB` `[B*N*N, 32]` tactical indicator buffer on cross-vendor WebGPU / Vulkan SPIR-V (`AMD RDNA Wave64` + `NVIDIA` + `Apple` + `Intel`) while leaving the `gpu-cuda` path 100% untouched.
- **Architecture**:
  - **`v4_wgpu_kernels.rs`**: Portable FP32 `hd=32, N<=64, pb<=64` packed-QKV PairBias FlashAttention (`wgpu_flash_pair_attn_fwd_w38a_kernel`, `wgpu_flash_pair_attn_bwd_w38a_kernel`, `wgpu_flash_dweff_reduce_w38a_kernel`):
    - Exact integer tactical pair-code unpack (0 LUT storage binding; `wgpu_wave38a_tactical_magic_div9_exact` verified across all `0..2304`), direct static broadcast & Smolgen per-batch `weff` lookup, stable online softmax, recomputed backward, separate per-batch `d_weff` reduction.
    - Strictly portable SPIR-V/WGSL compute: 1D `SharedMemory<f32>` binary reduction trees + uniform `sync_cube()`, **ZERO `plane_sum`/`plane_shuffle`/fixed subgroup width assumptions, ZERO float atomics**, `12.5 KiB` fwd SMEM (`bk_mode=1` for 16 KiB WebGPU floor) / `22.5 KiB` (`bk_mode=2` for 48 KiB Vulkan), `13.75 KiB` bwd SMEM, guarded by `hardware.max_bindings`, `max_shared_memory_size`, dtype (`F32`), and shape with P0-safe fallback.
  - **`v4_burn.rs`**: Wired WGPU fused PairBias trunk (`forward_trunk_wgpu_fused_pair_bias` + `forward_after_norm1_wgpu_fused_pair_bias`) + runtime A/B switch (`set_wgpu_flash_attn_switch`) + cleaned owned Clippy warnings.
  - **`tests/cross_vendor_parity.rs`**: Added `cross_vendor_wgpu_wave38a_v4_model_and_10step_parity`, `cross_vendor_wgpu_wave38a_ab_bench`, `cross_vendor_wgpu_wave38a_vram_probe`, and cleaned owned Clippy warnings (**0 warnings** in all 3 owned files under `--features gpu-wgpu`).
- **Adapter & Honesty Note**: Validated live on `NVIDIA GeForce RTX 5070 Ti` (`Vulkan`, `NVIDIA 617.14`, `max_bindings=524287`, `max_smem=49152`, `SpirvCompiler`) only; WGPU/Vulkan parity validates the reported adapter and never implies AMD ROCm or CUDA compatibility.
- **Verification**:
  - Isolated 15-config parity (`N ∈ {1,15,16,31,32,63,64}`, tactical + generic `pb<=48`, static + Smolgen, masked & all-masked, simulated 16 KiB WebGPU 2-tile online softmax, `Wgpu<u32>`/`Vulkan<u8>`/plain, partial grads, guard fallback): `fwd=1.19e-7`, `dqkv=2.44e-6`, `dweff=5.69e-5`, `central_FD=8.24e-5`.
  - Full `V4Model` N-sweep: vs WGPU-unfused `fwd<=1.49e-6`, `grad<=1.19e-7`; vs CPU NdArray `fwd<=1.84e-4`, `grad<=1.41e-5`.
  - 10-step `V4FusedAdamW` + EMA (`tact192` static & Smolgen `N=32, 64`): vs WGPU-unfused `w10_mae<=4.78e-9`, `ema10_mae<=4.35e-9`; vs CPU NdArray `w10_mae<=3.45e-7`, `ema10_mae<=3.15e-7`; Wave 33A repeatability/reload `0` bit mismatches.

2-run synced interleaved A/B on `NVIDIA RTX 5070 Ti` Vulkan SPIR-V (`V4Model 192×3`, post-P0 W34A+W35A unfused `base` vs **Wave 38A**, median ms: R1 / R2):

| Workload (`V4Model 192×3`, Vulkan SPIR-V) | `base` (ms, R1 / R2) | **Wave 38A** (ms, R1 / R2) | Speedup (R1 / R2) | CubeCL Reserved VRAM (`B=512 N=64`) |
|---|---:|---:|---:|---|
| **Train `static B=128 N=16 / N=64`** | `28.64/24.08` \| `44.59/45.19` | **`13.91/12.83`** \| **`26.15/26.90`** | **`2.06/1.88×`** \| **`1.71/1.68×`** | — |
| **Train `static B=512 N=16`** | `79.78 / 79.64` | **`34.07 / 34.40`** | **`2.34× / 2.32×`** | — |
| **Train `static B=512 N=32`** | `109.55 / 109.55` | **`46.15 / 46.31`** | **`2.37× / 2.37×`** | — |
| **Train `static B=512 N=64`** | `140.66 / 140.27` | **`69.81 / 70.01`** | **`2.02× / 2.00×`** | `10,868.4 → 3,370.3 MiB` (**`-7,498.1 MiB` / `3.22×` lower**) |
| **Infer `static B=512 N=64`** | `36.33 / 35.96` | **`18.73 / 19.24`** | **`1.94× / 1.87×`** | — |
| **Train `smolgen B=512 N=32`** | `115.24 / 115.17` | **`44.05 / 44.14`** | **`2.62× / 2.61×`** | — |
| **Train `smolgen B=512 N=64`** | `173.83 / 216.34` | **`71.00 / 79.04`** | **`2.45× / 2.74×`** | `14,867.2 → 3,362.4 MiB` (**`-11,504.8 MiB` / `4.42×` lower**) |
| **Infer `smolgen B=512 N=64`** | `53.10 / 52.94` | **`19.44 / 19.48`** | **`2.73× / 2.72×`** | — |


---

## 52. Wave 38C — Shared CUDA MMA Forward `bf16x2` I/O + Unified `V4FusedAdamW` Overflow Guard + GPU Clippy Hygiene (`v4_cuda_kernels.rs`, `v4_optim_cuda.rs`, `lib.rs`)

- **Goal**: Unify the `V4FusedAdamW` Burn-fallback vs CubeCL overflow-guard discrepancy (`1e18` vs `2^60`), port Wave 36B's aligned `bf16x2` I/O to Wave 34C MMA forward, A/B-test static tactical `[H, 2304]` FP32 PairBias pre-expansion, and clean all `--features gpu-cuda` / `--features gpu-wgpu` Clippy warnings in owned files.
- **Kept**:
  - **Part C1 (`v4_optim_cuda.rs`)**: Unified overflow threshold & comparator across Burn fallback and all 6 CubeCL kernels (`*_w38c_kernel`) to shared `MAX_SAFE_GRAD_FOR_SQ = 1e18f32` (`abs_bits <= MAX_SAFE_GRAD_FOR_SQ_BITS`) and `MAX_SAFE_GRAD_SQ = 1e36f32`. Verified exact agreement across Burn fallback == G1 == G8 == binding-limit(6) on adjacent representable `f32` straddle values (`1e18`, `next_up(1e18)`, `1.1e18`, `2^60`), EMA on/off, clip off/`1e20`/`1.0`.
  - **Part C2 (`v4_cuda_kernels.rs`)**: Ported aligned `bf16x2` (`Vector<bf16, Const<2>>`) Q/K/V/O loads & stores into `flash_fused_pair_attn_mma_fwd_v2_w38c_kernel` (packed & unpacked, guarded tails, 40-BF16 SMEM stride, ascending MMA order; `0.00e0` bit-exact vs scalar).
  - **Clippy Hygiene**: **0 warnings** in `v4_cuda_kernels.rs`, `v4_optim_cuda.rs`, and `lib.rs` under both `--features gpu-cuda` and `--features gpu-wgpu`.
- **Reverted**:
  - **Part C3 (`v4_cuda_kernels.rs`)**: Static tactical `[H, 2304]` FP32 table pre-expansion achieved `0.00e0` parity but **regressed `-13%..-22%`** on `MICRO-FWD` (`pb32_unp N=64`: `0.45→0.57 / 0.47→0.60 ms`) and `-2%..-19%` on `MICRO-F+B` because the existing 9 KiB `packed_lut` + 128 B `s_weff` already hide behind MMA while a 54 KiB expansion adds launch overhead and L1 pressure. Reverted cleanly.
- **Verification**: 15/15 CUDA parity/regression tests (`wave38c_mma_fwd_bf16x2_parity` across `N ∈ {15,31,33,47,63,64} × pb ∈ {32,33,64}`, `v4_optim_cuda_threshold_straddle_parity`, `wave36b_*`, `wave35b_*`, `wave34c_*`, `wave31b_*`, `wave28_*`) + 3/3 `burn-ndarray` + full workspace + `v4_zero_alloc` ALL PASS.

2-run synced solo RTX 5070 Ti interleaved A/B (`base` scalar fwd vs **Wave 38C `c2`** `bf16x2` fwd, grads consumed):

| Workload (`B=512, H=6, D=32`) | `base` (ms, R2) | **Wave 38C `c2`** (ms, R2) | Speedup (R2 / R1) |
|---|---:|---:|---:|
| **`MICRO-FWD` `pb32_unp N=32 / N=64`** | `0.27 / 0.48` | **`0.24 / 0.46`** | **`1.118× / 1.061×`** |
| **`MICRO-FWD` `pb32_pck N=32 / N=64`** | `0.23 / 0.47` | **`0.21 / 0.44`** | **`1.082× / 1.066×`** |
| **`MICRO-FWD` `pb64_unp N=32 / N=64`** | `0.21 / 0.36` | **`0.20 / 0.33`** | **`1.069× / 1.087×`** |
| **Pure `BF16` `V4Model` Infer `static N=16/32/64`** | `N=64: 5.74` | **`N=64: 5.58`** | **`1.024 / 1.017 / 1.028×`** (11/12 cells win) |
| **Pure `BF16` `V4Model` Infer `smolgen N=16/32/64`** | — | — | **`1.027 / 1.018 / 1.006×`** |
| **AMP `BF16` `V4Model` Train `N=32/64`** | — | — | **`1.012–1.019×`** (`static N=32`, `smolgen N=32/64`) |


---

## 53. Wave 39C — Zen-5 Beam Search Compact Dedup Locality & `InferServer` Deadline Fairness (`beam.rs`, `infer_server.rs`)

- **Goal**: Eliminate large-state `Option<BeamNode<E>>` moves and full-table clearing scans in `cortex-search/src/beam.rs` AND fix cold-bucket deadline starvation under continuous hot-bucket traffic in `cortex-train/src/infer_server.rs` (100% CPU-only, 0 allocs).
- **Changes**:
  - **Part C1 (`beam.rs`)**: Replaced `Option<BeamNode<E>>` dedup table & `unique_nodes` moves with 16B `DedupSlot { hash, winner, priority }` (`assert!(size_of <= 16)`), single-pass `O(touched)` `touched_slots` extract+clear, 24B `UniqueOrderEntry` (`assert!(size_of <= 24)`), direct descending `swap_remove` winner extraction + in-place rank permutation, and `needs_drop::<E>()`-guarded `state_pool` recycling. Preserves exact collision probing, first-on-equal winner, value tie-break, safety slots, and post-batching dedup.
  - **Zen-5 Native ASM**: `select_beam_from_cand_meta::<HotEnv>` probe loop is 10 instructions, 16B stride (`shlq $4`), 0 bounds checks, 0 memmoves, 0 hot allocs, AVX-512 `vmovdqu64` table init.
  - **Part C2 (`infer_server.rs`)**: Replaced unbounded `try_recv() -> continue` with bounded `drain_quota = max_batch.clamp(1, 64)` and immediate post-full-batch-flush / post-quota `earliest` deadline check + `flush_expired` (plus post-`recv_timeout` full-flush check), eliminating cold-bucket starvation with zero extra clock reads when no sibling bucket is pending.
- **Verification**:
  - `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace --all-targets` PASS (incl. exact dedup/tie-break/collision/post-batching parity + 2 sustained hot/cold starvation regressions: `max_cold = 11.65 ms` across 180 hot / 8 cold batches, `0` overflow).
  - Release zero-alloc: `search_zero_alloc` (4/4), `zero_alloc_hot_search` (1/1 incl. depth-4 high-fanout), `replay_zero_alloc` (2/2) — **ALL 0 heap allocations**.

2-run interleaved Zen-5 native A/B (`RUSTFLAGS="-C target-cpu=native"`):

| Workload | Baseline R1 / R2 (1T) | **Wave 39C R1 / R2 (1T)** | **1T Gain** | Baseline R1 / R2 (16T) | **Wave 39C R1 / R2 (16T)** | **16T Gain** |
|---|---:|---:|---:|---:|---:|---:|
| **`large_pod_dup` (2KB, w=16, d=4, b=16)** | `93.49 / 82.84 µs` | **`46.53 / 49.14 µs`** | **`1.84×`** | `83.8 / 79.8 k/s` | **`146.4 / 124.8 k/s`** | **`1.66×`** |
| **`large_pod_uniq` (2KB, w=16, d=4, b=16)** | `80.29 / 88.31 µs` | **`38.57 / 43.23 µs`** | **`2.06×`** | `73.1 / 75.6 k/s` | **`149.2 / 121.5 k/s`** | **`1.82×`** |
| **`large_heap_dup` (1KB+Vec, w=16, d=4)** | `78.21 / 82.76 µs` | **`55.71 / 64.08 µs`** | **`1.34×`** | `84.8 / 73.3 k/s` | **`96.1 / 100.2 k/s`** | **`1.24×`** |
| **`small_high_fanout` (16B, w=32, d=4)** | `20.12 / 21.72 µs` | **`15.58 / 17.84 µs`** | **`1.25×`** | `298.3 / 248.6 k/s` | **`334.0 / 285.1 k/s`** | **`1.13×`** |

`infer_mixed_bench` (12 hot + 2 cold workers, `max_wait=1.5 ms`, `fixed_batch=8`, `200 µs` batch):
- `cold_p99`: `75,977 / 18,739 µs` → **`2,199 / 2,025 µs`** (**`8.5×–34.5×` lower**); `cold_p50`: `2,086/2,087 → 2,010/1,993 µs`; `fill`: **`94.2%`** (unchanged); `total`: `152.7/145.3 → 89.5/89.7 ms` (**`1.66×` faster**); `overflow = 0`.


---

## 54. Wave 40A — CPU Monotonic Cache Coherence, Transactional Zero-Alloc Refresh & FFI Bounds Hardening (`v4_cpu.rs`, `v4_vnni.rs`, `v4_w4_vnni.rs`, `v4_moe.rs`, `layer0_delta_cache.rs`, `simd.rs`, `ffi.rs`)

- **Goal**: Close subtle pointer-aliasing cache coherence hazards, partial-mutation refresh bugs, and release-mode SIMD/FFI bounds checks across all 6 CPU inference models (`CpuV4Net`, `CpuV4VnniNet`, `CpuV4W4Net`, `CpuV4MoeNet`, `CpuV4VnniMoeNet`, `CpuV4W4MoeNet`) + `Layer0DeltaCache` + `ffi.rs`.
- **Changes**:
  - **Monotonic `model_gen`**: Replaced `self as *const _ as usize` pointer identity with shared monotonic `next_model_gen() -> usize` (`AtomicUsize::fetch_add(1, Relaxed)` ONLY on construction, manual `Clone`, successful weight refresh, tier/backend change, and `layer_ffn_mut` — **0 per-eval atomics**; `TrunkSlotKey <= 32B`). Added `kv_model_gen` validation before lazy K/V reuse in `ensure_policy_kv` across all 6 models.
  - **Transactional & Zero-Alloc Refresh**: Preflighted length + full finiteness BEFORE any mutation or `model_gen` bump in `update_weights_inplace` and all constructors, preserving previous weights & generation on `Err`. Cached `V4WeightLayout` inside `CpuV4Net` and `CpuV4VnniNet`, eliminating **24 → 0 heap allocations** across 4 warmed `update_weights_inplace` refreshes.
  - **Release Bounds & FFI Hardening**: Upgraded input/output slice checks from `debug_assert!` to release-mode `assert!` before `unsafe` SIMD calls; added `checked_mul` + `<= isize::MAX / size_of::<f32>()` validation in `ffi.rs::cortex_nn_eval_tensors` returning `CORTEX_NN_ERR_ARGS` on overflow without writing outputs.
- **Verification (`server` `D:\aegis-stand`, `rustc 1.101.0`)**: `clippy -D warnings` PASS, `75/75` `cortex-nn` tests PASS (incl. encoder refresh, MoE `routing_bias_mut` winner flip, same-address `Box` replacement, `Clone`, transactional non-finite rejection, malformed bounds, FFI overflow), **`19/19` release `v4_zero_alloc = 0` allocs** (incl. `wave40a_warmed_weight_refresh_and_inference_zero_heap_allocations`).

---

## 55. Wave 40B — Gumbel Completed-Q Weight Reuse Across Sequential Halving Rounds (`gumbel.rs`)

- **Goal**: Eliminate redundant per-round `f64::exp` and full-`K` scans in `GumbelSearch` (`crates/cortex-search/src/gumbel.rs`), cutting `64 → 16` completed-Q exponentials on `K=32, m=16, B=48` with 0 new `GumbelScratch` fields and 0 heap allocations.
- **Changes**:
  - Reused existing `sc.order` (ascending visited action indices) and `sc.softmax_weights` (shifted unnormalized `exp((raw_logits[a] - max_vis_logit) as f64)`) once visited membership stabilizes after the first complete round (`r = 0` or singleton `m_eff = 1`), recomputing `weighted_q` in identical ascending action order (including eliminated actions) and materializing `out.completed_q` / `sc.improved_logits` once post-loop.
- **Verification (`server` `D:\aegis-stand`, `-C target-cpu=native`)**:
  - **`K=32, m=16, B=48`** (2 runs): `4be4579` scratch `5,823.9 / 5,763.2 ns` → **`4,541.5 / 4,598.7 ns`** (**`1.25×–1.28×`** faster vs previous scratch; **`1.61×–1.64×`** vs reference `7,466.6 / 7,391.3 ns`).
  - **100% bit-exact (`to_bits()`) parity** across `K ∈ {32,128,512} × m ∈ {4,16,32}`, safety injection, insufficient budgets, ties, signed zeros, and chance search (`val=0x3f30a6e2`, `vmix=0xc002bd34`).
  - `search_zero_alloc` (4/4) & `zero_alloc_hot_search` (1/1) = **0 heap allocations**.

---

## 56. Wave 40C — Allocation-Free `DistillScratch` Calibration & Non-Finite / Length Rejection (`distill.rs`)

- **Goal**: Fix silent `[+Inf, 0]` → `0.0` fake KL and silent unequal-row drops in `crates/cortex-train/src/distill.rs`, and eliminate 2–4 per-row heap allocations in policy KL, value KL, and Spearman rank correlation.
- **Changes**:
  - Added typed `DistillError` (`LengthMismatch`, `NonFinite`, `InvalidTemperature`), reusable caller-owned `DistillScratch` (`buf_a`, `buf_b`, `order`), and checked/scratch APIs (`masked_softmax_temp_into`, `masked_t2_kl_loss_f32_with_scratch`, `distill_value_kl_f32_with_scratch`, `distill_q_mse_f32_checked`, `compute_calibration_metrics_with_scratch`) using `sort_unstable_by(total_cmp)` with exact average-tie Spearman ranks, closed-form rank mean, exact `f32` KL, and `f64` Pearson accumulation.
- **Verification (`server` `D:\aegis-stand`, `-C target-cpu=native`, 1,024 states, 2 interleaved runs)**:
  - `replay_zero_alloc` **3/3 = 0 allocs** (incl. `distill_scratch_warmed_zero_heap_allocations`).

| Workload (`1,024` states, 2 runs) | Old allocating (`R1 / R2 µs`) | **Wave 40C `DistillScratch` (`R1 / R2 µs`)** | **Speedup** |
|---|---:|---:|---:|
| **`A=4` 1T / 16T** | `453.7 / 451.1` \| `1,034.9 / 1,033.5` | **`148.1 / 143.6`** \| **`292.2 / 292.3`** | **`3.06–3.14×`** \| **`3.54×`** |
| **`A=16` 1T / 16T** | `1,137.4 / 1,128.3` \| `2,137.4 / 2,113.5` | **`713.3 / 712.0`** \| **`1,362.2 / 1,355.6`** | **`1.58–1.59×`** \| **`1.56–1.57×`** |
| **`A=64` 1T / 16T** | `4,667.8 / 4,723.6` \| `7,765.4 / 7,751.6` | **`4,068.8 / 4,047.0`** \| **`7,084.3 / 7,027.5`** | **`1.15–1.17×`** \| **`1.10×`** |


---

## 57. Wave 41B — Policy Probability Mass Preservation Under Action Caps (`pipeline.rs`, `replay.rs`)

- **Goal**: Fix silent target probability mass loss when wide root searches (`n_actions > cap`) are truncated by `max_recorded_actions` in `pipeline.rs` or `max_actions` in `replay.rs` (e.g. 64 equal-probability actions capped at 32 previously gave target sum `0.5`, and a dominant action past index `cap` left ~`0.0` target mass with `policy_mask = 1.0`).
- **Changes**:
  - **Uncapped fast path (`n_actions <= cap`)**: 100% bitwise parity — zero sorting, zero renormalization, zero overhead.
  - **Truncated path (`n_actions > cap`)**: Shared `select_top_k_action_indices` (`select_nth_unstable_by` + `sort_unstable`, deterministic lowest-index tie-break, reusing per-episode buffers in `pipeline.rs` & `ReplayScratch::top_act_indices` in `replay.rs`) retains the exact top-`cap` actions in ascending original-index order with aligned `action_dim` features and probabilities, renormalizing retained mass in `f64` to sum `1.0`.
  - **Zero-mass / invalid suppression**: If retained mass `<= 1e-12`, non-finite, negative, or `cap == 0`, zeros retained probabilities and suppresses `prior_weight = 0.0` / `policy_mask = 0.0`.
- **Verification**: `clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo test -p cortex-train --all-targets` (**30/30 PASS** incl. 64→32 mass, dominant index 63 alignment, ties, zero/subnormal/NaN/negative suppression, dirty-buffer NaN-poison reuse, 200-call zero-reallocation under truncation), `replay_zero_alloc` (**3/3 = 0 allocs**).


---

## 58. Wave 41A — `.cbin` v5/v6 Non-Finite Validation & Fallible W4 FP16 Scale-Overflow Hardening (`v4_vnni.rs`, `v4_w4_vnni.rs`, `v4_moe.rs`)

- **Goal**: Close all remaining `.cbin` v5/v6 FP32 remainder non-finite acceptance holes, MoE constructor non-finite inputs, and fallible W4 FP16 group-scale overflow panics while keeping valid checkpoint bytes & inference bits 100% unchanged.
- **Changes**:
  - **`.cbin` v5/v6 FP32 remainder validation**: Added `read_finite_f32_vec` (`v4_vnni.rs`, returning `io::ErrorKind::InvalidData` on any `NaN`/`±Inf` or byte-len overflow) across `load_cbin_v5_vnni`, `load_cbin_v5_w4_native`, `load_cbin_v6_w4_moe_net`, `load_cbin_v6_moe_net`, `CpuV4MoeFfn::read_payload_from`, and `CpuV4W4MoeFfn::read_w4_payload_from`; hardened save paths against non-finite inputs & FP16 scale overflow.
  - **MoE constructor finiteness**: Added upfront `check_finite_slice` checks in `CpuV4MoeFfn::from_parts` and per-layer `routing_bias` / FFN dim checks in `CpuV4MoeNet::from_parts`, `CpuV4VnniMoeNet::from_parts`, and `CpuV4W4MoeNet::from_parts`.
  - **Fallible W4 FP16 scale-overflow conversion**: Added `try_from_concat4_f32`, `PackedW4Linear::try_from_f32`, `CpuV4W4Net::try_from_v4_net`, `CpuV4W4MoeFfn::try_from_fp32`, `CpuV4MoeFfn::try_to_w4`, `CpuV4W4MoeNet::try_from_fp32`, and `CpuV4MoeNet::try_to_w4`, routing all `Result`-returning W4 / W4-MoE constructors & loaders through fallible conversion (finite `1e6f32` scale overflow now returns `Err` / `InvalidData` with 0 panics).
- **Verification**: `clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo test -p cortex-nn --all-targets` (**78/78 PASS** incl. 3 new `wave41a_*` tests + 3 `#[should_panic]` tests), `v4_zero_alloc` (**19/19 = 0 allocs**), valid `.cbin` v5/v6 bytes & outputs bit-identical.


---

## 59. Wave 39D — CUDA 1-Warp Rectangular Policy Cross-Attention & Vectorized Sparse MoE Unpermute (`v4_policy_cuda.rs`, `v4_moe_cuda.rs`)

- **Goal**: Reduce SMEM footprint & barrier overhead in CUDA rectangular policy cross-attention for `A <= 16` (`num_q_tiles == 1`), and vectorize Sparse MoE unpermute/add stores (`bf16x8` / `2x f32x4`) with bit-exact parity.
- **Changes**:
  - **Part D1 (`v4_policy_cuda.rs`)**: Added `policy_cross_attn_mma_fwd_1w_v8_w39d_kernel` (`CubeDim(32,1)`, single stride-40 `16x40` SMEM tile = `1.28 KiB` vs `10.24 KiB` at `N=64`, `sync_plane()` only, `bf16x8` K/V loads, `Vector<Q,Const<2>>` Q, `bf16x2` O) dispatched for `num_q_tiles == 1` (`A <= 16`). Backward untouched. *(Dropped slower `1w_v2` `bf16x2` K/V prototype.)*
  - **Part D2 (`v4_moe_cuda.rs`)**: Added `moe_sparse_unpermute_add_bf16_w39d_kernel` (`Vector<bf16,Const<8>>` 128-bit store) and `moe_sparse_unpermute_add_f32_w39d_kernel` (`2x Vector<f32,Const<4>>`), preserving FP32 accumulation, ascending slot order, and `0xFFFF_FFFF` sentinel; scalar kernel retained `#[cfg(test)]` only.
- **Parity & Gates**:
  - `wave39d_rectangular_policy_cross_attn_parity` (36 edge shapes `A∈{1,7,15,16,17,32} × N∈{15,16,31,32,63,64}`, partial + all-masked): **BIT-EXACT** vs baseline on AMP fwd+bwd & pure-BF16.
  - `wave39d_sparse_moe_unpermute_vec_parity` (`D∈{16,48,80,192,256,384}`, `top_k∈{1,2,3,8}`, `add_shared∈{F,T}`, BF16/F32, sentinels, ascending order, full `try_fused_moe_sparse_routed_bf16` fwd+bwd): **BIT-EXACT**.
  - Existing `wave35c_` (2/2), `wave35d_` (2/2), `wave36a_` (2/2), `wave38b_` (1/1) ALL PASS; 0 Clippy warnings across workspace, `gpu-cuda` lib, and `burn-ndarray,gpu-cuda` all-targets.
- **2-Run Synced Solo RTX 5070 Ti Interleaved A/B (`B=512, A=16, D=192`, `min / med`)**:

| Workload | Baseline (`R1` \| `R2`) | **Wave 39D (`R1` \| `R2`)** | **Speedup** |
|---|---:|---:|---:|
| **`ISO-XATTN FWD N=16`** (`µs`) | `28.1/60.4` \| `26.9/51.0` | **`22.9/41.3`** \| **`20.3/40.0`** | **`1.28–1.46×` med** (`1.23–1.33×` min) |
| **`ISO-XATTN FWD N=32`** (`µs`) | `47.4/128.6` \| `28.1/83.6` | **`48.5/79.0`** \| **`26.6/83.5`** | **`1.00–1.63×` med** (`1.06×` min R2) |
| **`ISO-XATTN FWD N=64`** (`µs`) | `43.2/98.8` \| `40.9/130.8` | **`41.4/101.2`** \| **`33.4/158.4`** | **`1.04–1.22×` min** (WDDM jitter on med) |
| **`ISO-UNPERM bf16+sh N=16/32/64`** (min `µs`) | `21.8 / 33.3 / 52.5` (R1)<br>`22.0 / 33.0 / 51.7` (R2) | **`11.9 / 15.7 / 23.2`** (R1)<br>**`12.5 / 15.8 / 22.6`** (R2) | **`1.76–2.29×` min** (`1.03–1.52×` med) |
| **`ISO-UNPERM bf16_dx N=16/32/64`** (min `µs`) | `21.8 / 33.5 / 55.8` (R1)<br>`21.5 / 34.0 / 55.7` (R2) | **`10.9 / 14.6 / 21.8`** (R1)<br>**`10.1 / 15.2 / 21.9`** (R2) | **`2.00–2.56×` min** (`1.10–1.95×` med) |
| **`ISO-UNPERM f32+sh N=16/32/64`** (min `µs`) | `17.1 / 27.4 / 47.6` (R1)<br>`17.2 / 26.2 / 43.6` (R2) | **`14.0 / 22.6 / 45.0`** (R1)<br>**`13.2 / 19.7 / 43.2`** (R2) | **`1.01–1.33×` min** (`1.07–1.17×` med N=64) |
| **`V4MoeModel INFER N=16/64`** (shared weights, med `ms`) | `33.57 / 22.13` (R1)<br>`12.39 / 26.01` (R2) | **`26.58 / 21.33`** (R1)<br>**`8.85 / 22.58`** (R2) | **`1.26–1.40×`** (`N=16`), **`1.04–1.15×`** (`N=64`) |


---

## 60. Wave 39A — Portable WGPU Policy Head (`gather_pair_add`, `policy_cross_attn`), Outside-Trunk (`extract_row0`, `smolgen_blend`), 38A Safety Fixes & Full Multi-Feature Clippy Zero-Warning Gate (`v4_wgpu_kernels.rs`, `v4_burn.rs`, `burn_model.rs`, `cross_vendor_parity.rs`)

- **Goal**: Extend portable cross-vendor `gpu-wgpu` / Vulkan SPIR-V fusion beyond trunk FlashAttention into the policy head (`gather_pair_add`, `policy_cross_attn`) and outside-trunk (`extract_row0`, `smolgen_blend`), close Wave 38A numerical/grid safety edges, and eliminate the last 3 pre-existing Clippy warnings in `burn_model.rs`.
- **Changes**:
  - **Wave 38A safety fixes (`v4_wgpu_kernels.rs`)**: Aligned `acc * scale` order in `wgpu_flash_pair_attn_{fwd,bwd}_w39a_kernel`, bumped kernel/op names (`*_w39a_kernel`), flattened Stage-2 static `d_weff` reduction to 2D grid `(n_heads, pb, 1)` with `checked_mul` and `pb <= max_cnt_y` guard; wrapped test helper `init_wgpu_device()` in `OnceLock<WgpuDevice>`.
  - **Part A1 (`try_wgpu_fused_gather_pair_add`, `try_wgpu_fused_policy_cross_attn`)**: Portable FP32 CubeCL kernels with 16 KiB WebGPU SMEM & storage-binding guards (`A/N=70` graceful fallback), bit-exact `0.00e0` gather fwd+bwd (incl. duplicate and negative/OOB indices), `xattn` `fwd=8.94e-8`, `fd=2.14e-5`.
  - **Part A2 (`try_wgpu_fused_extract_row0`, `try_wgpu_fused_smolgen_blend`)**: Bit-exact `0.00e0` row-0 extraction with in-place `can_mut()` grad add, `smolgen_blend` `3.81e-6`, beating A1 on 41/48 Smolgen measurements with `0.0 MiB` VRAM overhead.
  - **`burn_model.rs` cleanup**: Fixed last 3 pre-existing Clippy warnings (`enumerate().skip(1)`, `.slice(0..p)` / `.slice(p..total_rows)`).
- **Adapter note**: Validated on `NVIDIA GeForce RTX 5070 Ti` (`Vulkan`, driver `617.14`, `cubecl_spirv::SpirvCompiler`) only — never implies AMD ROCm or CUDA compatibility; portable SPIR-V source awaits AMD RX 9070 XT validation.
- **Parity**:
  - Isolated: 38A 15-config (`fwd=1.49e-7 dqkv=2.45e-6 dweff=5.67e-5 FD=8.27e-5`), 38A stress (`fwd=2.09e-7`), 39A `gather` `0.00e0`, `xattn` `fwd=8.94e-8 FD=2.14e-5`, `row0` `0.00e0`, `smolgen_blend` `3.81e-6`.
  - End-to-end `V4Model` A/N sweep `{1,15,16,31,32,63,64,70}` + 10-step `V4FusedAdamW` + EMA (`tactical_192x3`, static & Smolgen): vs WGPU-unfused `w10_mae <= 4.01e-9`, `ema10_mae <= 3.66e-9`; vs CPU `w10_mae <= 3.56e-7`, `ema10_mae <= 3.26e-7`.
- **2-Run Synced Solo RTX 5070 Ti Vulkan Interleaved 3-Way A/B (`V4Model 192x3`, medians `R1 / R2` ms)**:

| Mode | Shape `(B, N, A)` | W38A Base Train | **W39A A1+A2 Train** | **Train Speedup** | W38A Base Infer | **W39A A1+A2 Infer** | **Infer Speedup** |
|---|---|---:|---:|---:|---:|---:|---:|
| `static` | `128, 16, 16` | `15.37 / 15.94` | **`11.02 / 11.47`** | **`1.39× / 1.39×`** | `4.06 / 3.50` | **`3.40 / 3.39`** | **`1.20× / 1.03×`** |
| `static` | `512, 16, 16` | `44.52 / 43.26` | **`26.98 / 27.31`** | **`1.65× / 1.58×`** | `10.06 / 9.98` | **`7.45 / 7.57`** | **`1.35× / 1.32×`** |
| `static` | `512, 16, 32` | `33.27 / 32.50` | **`20.73 / 20.57`** | **`1.60× / 1.58×`** | `10.09 / 8.04` | **`7.16 / 6.09`** | **`1.41× / 1.32×`** |
| `static` | `512, 32, 16` | `56.09 / 47.59` | **`42.24 / 35.68`** | **`1.33× / 1.33×`** | `13.02 / 11.46` | **`9.54 / 9.45`** | **`1.37× / 1.21×`** |
| `static` | `512, 64, 16` | `101.98 / 102.05` | **`86.04 / 86.56`** | **`1.19× / 1.18×`** | `20.74 / 19.48` | **`18.77 / 17.88`** | **`1.11× / 1.09×`** |
| `static` | `512, 64, 32` | `72.71 / 72.91` | **`60.85 / 60.91`** | **`1.19× / 1.20×`** | `19.59 / 19.50` | **`17.53 / 17.31`** | **`1.12× / 1.13×`** |
| `smolgen` | `128, 16, 32` | `13.58 / 13.45` | **`10.60 / 10.89`** | **`1.28× / 1.24×`** (`A2` `+15–23%`) | `4.63 / 5.51` | **`4.07 / 4.10`** | **`1.14× / 1.35×`** (`A2` `+29–30%`) |
| `smolgen` | `512, 16, 16` | `32.42 / 32.51` | **`20.54 / 20.93`** | **`1.58× / 1.55×`** | `8.13 / 9.01` | **`6.33 / 6.46`** | **`1.28× / 1.39×`** |
| `smolgen` | `512, 32, 16` | `48.03 / 48.15` | **`36.04 / 36.03`** | **`1.33× / 1.34×`** | `11.98 / 11.69` | **`9.81 / 9.61`** | **`1.22× / 1.22×`** |
| `smolgen` | `512, 32, 32` | `48.94 / 48.64` | **`36.68 / 36.37`** | **`1.33× / 1.34×`** | `12.71 / 12.54` | **`9.69 / 9.84`** | **`1.31× / 1.27×`** |
| `smolgen` | `512, 64, 16` | `73.29 / 73.78` | **`61.62 / 61.46`** | **`1.19× / 1.20×`** | `20.33 / 20.40` | **`17.53 / 17.94`** | **`1.16× / 1.14×`** |
| `smolgen` | `512, 64, 32` | `75.38 / 126.92*` | **`62.10 / 96.12*`** | **`1.21× / 1.32×`** | `34.29 / 34.14` | **`30.33 / 29.28`** | **`1.13× / 1.17×`** |

- **Separate-process CubeCL reserved VRAM (`B=512, N=64, A=16`, `V4Model 192x3`)**:
  - `static`: `3,370.3 MiB → 2,120.7 MiB` (**`-1,249.6 MiB / -37.1%`**; cumulative vs pre-38A: `10.87 GiB → 2.12 GiB` = **`5.13×` lower**).
  - `smolgen`: `3,362.4 MiB → 2,112.8 MiB` (**`-1,249.6 MiB / -37.2%`**; cumulative vs pre-38A: `14.87 GiB → 2.11 GiB` = **`7.04×` lower**).


---

## 61. Wave 39B — Portable WGPU `V4MoeModel` FlashPairBias & Adapter Storage-Limit Guard (`v4_moe_burn.rs`, `wgpu_moe_parity.rs`)

- **Goal**: Bring portable cross-vendor `gpu-wgpu` / Vulkan SPIR-V FlashPairBias attention (`can_wgpu_fused_flash_pair_bias` + `try_wgpu_fused_flash_pair_bias_attn_packed_qkv`) to `V4MoeModel` and protect 128 MiB storage-buffer adapters with a zero-overhead token-chunking guard.
- **Changes**:
  - **Kept — Part B1 (WGPU FlashPairBias + Storage-Limit Guard)**: Wired `V4MoeModel::forward_trunk_wgpu_fused_pair_bias` & `V4MoeTransformerBlock::forward_with_wgpu_fused_pair_bias` (CUDA path 100% untouched), plus `wgpu_moe_max_storage_buffer_bytes` (`max_page_size`) P0-128-aligned token-chunking guard in `V4MoeFfn::eval_experts_fused_core_in` (0 overhead when within limit; protects 128 MiB adapters at `B=512, N=64`).
  - **Reverted — Part B2 (Standalone WGPU Expert SwiGLU)**: Independent A/B proved standalone `try_wgpu_fused_swiglu` before `* weights_all` gave `0.0 MiB` VRAM delta (`2945.1` vs `2945.1 MiB`) and `0.85–1.03×` because it broke `burn-fusion`'s single-pass `silu(gate) * up * weights` fusion into two global-memory passes. Reverted cleanly per "no gain = revert".
- **Adapter note**: Validated on `NVIDIA GeForce RTX 5070 Ti` (`Vulkan`, driver `617.14`, `max_storage=3998.8 MiB`) only — never implies AMD ROCm or CUDA compatibility; portable SPIR-V source awaits AMD RX 9070 XT validation.
- **Parity (`wgpu_moe_parity.rs`)**:
  - `wgpu_wave39b_moe_ffn_edge_parity`: `V4MoeExpertBurn`, `K=1` validate rejection, `K∈{2,8,32} × top_k∈{1,2,8}`, equal & unequal `s_ff != e_ff`, frozen experts on `Vulkan<u8>`, all-masked & empty experts, deterministic ties, exact device routing counts (`fwd<=7.45e-8`, `grad<=1.21e-6` vs CPU), storage-limit 16 KiB chunking (`fwd=0.00e0`, `dx=3.73e-9`).
  - `wgpu_wave39b_v4_moe_model_5step_adamw_parity`: `192x3 K=8 top_k=2` static (`128/128`) & Smolgen (`128/128` + unequal `128/64`), `Wgpu<u32>` + `Vulkan<u8>` + `.valid()`, 5-step `V4FusedAdamW` + `apply_routing_bias_updates_device`: exact routing counts & `routing_bias`; vs unfused WGPU `w5_mae<=4.41e-9`; vs CPU `w5_mae<=3.30e-6`.
- **2-Run Synced Solo RTX 5070 Ti Vulkan Interleaved A/B (`V4MoeModel 192x3 K=8 top_k=2 128/128`, medians `R1 / R2` ms)**:

| Mode | Shape `(B, N)` | Train Base → **W39B** (`R1 / R2`) | **Train Speedup** | Infer Base → **W39B** (`R1 / R2`) | **Infer Speedup** |
|---|---|---:|---:|---:|---:|
| `static` | `128, 16` | `48.17→30.16` \| `46.99→29.85` | **`1.60× / 1.57×`** | `7.97→5.64` \| `10.75→7.79` | **`1.41× / 1.38×`** |
| `static` | `256, 16` | `50.54→28.30` \| `51.47→28.30` | **`1.79× / 1.82×`** | `10.10→7.07` \| `12.49→10.06` | **`1.43× / 1.24×`** |
| `static` | `256, 64` | `149.46→92.85` \| `127.05→71.54` | **`1.61× / 1.78×`** | `30.07→18.60` \| `32.30→20.83` | **`1.62× / 1.55×`** |
| `static` | `512, 16` | `134.86→69.17` \| `132.89→67.26` | **`1.95× / 1.98×`** | `23.32→16.10` \| `23.53→15.74` | **`1.45× / 1.49×`** |
| `static` | `512, 32` | `179.13→107.24` \| `176.12→105.33` | **`1.67× / 1.67×`** | `25.99→17.15` \| `26.17→19.14` | **`1.52× / 1.37×`** |
| `smolgen` | `128, 64` | `77.08→45.87` \| `92.52→56.91` | **`1.68× / 1.63×`** | `24.59→14.39` \| `24.68→14.25` | **`1.71× / 1.73×`** |
| `smolgen` | `256, 32` | `113.70→62.15` \| `99.35→54.17` | **`1.83× / 1.83×`** | `19.00→11.93` \| `24.66→14.59` | **`1.59× / 1.69×`** |
| `smolgen` | `256, 64` | `131.76→76.36` \| `123.14→76.68` | **`1.73× / 1.61×`** | `33.10→18.56` \| `32.34→17.82` | **`1.78× / 1.81×`** |
| `smolgen` | `512, 16` | `109.37→54.46` \| `96.72→49.23` | **`2.01× / 1.96×`** | `17.49→11.12` \| `19.98→11.65` | **`1.57× / 1.71×`** |
| `smolgen` | `512, 32` | `153.72→77.35` \| `274.25→149.86` | **`1.99× / 1.83×`** | `51.39→26.72` \| `52.00→26.94` | **`1.92× / 1.93×`** |

- **Separate-process CubeCL reserved VRAM (`192x3 K=8 top_k=2 128/128`, `N=64`)**:
  - `B=256 static/smolgen`: `8,194.0 MiB → 2,945.1 MiB` (**`-5,248.9 MiB / -5.13 GiB / -64.1%`**).
  - `B=512 static`: `12,864.4 MiB → 5,428.7 MiB` (**`-7,435.7 MiB / -7.26 GiB / -57.8%`**).


---

## 62. Wave 42C — Standalone Feature-Matrix Compilation & Zero-Warning Clippy Hygiene (`v4_burn.rs`)

- **Goal**: Ensure every single Burn backend feature (`burn-ndarray`, `gpu-cuda`, `gpu-wgpu`) compiles and passes `clippy --all-targets -- -D warnings` independently (not just under combined feature unification).
- **Changes (`crates/cortex-nn/src/v4_burn.rs`, `+8/-6`)**:
  - Widened 6 `#[cfg(all(test, feature = "burn-ndarray"))]` helper gates (`linear_split_3d`, `linear_multi_3d`, `linear_forward_3d_legacy`, `smolgen_pair_bias_factorized`, `forward_with_eff_pair_bias_legacy_3d`, `forward_legacy_3d_ref`) to `#[cfg(all(test, any(feature = "burn-ndarray", feature = "gpu-cuda")))]` so standalone `--features gpu-cuda` test targets compile cleanly.
  - Added `#[allow(clippy::extra_unused_type_parameters)]` on `is_cubek_gpu_backend` and `is_cubek_autodiff_backend` (matching `is_cubek_cuda_backend`) for standalone `--features burn-ndarray` Clippy `-D warnings`.
- **Verification**: Independent `cargo test --no-run` + `cargo clippy --all-targets -- -D warnings` PASS across `burn-ndarray`, `gpu-cuda`, `gpu-wgpu`, combined `burn-ndarray,gpu-wgpu,gpu-cuda`, and workspace default, plus `v4_burn` NdArray tests (4/4 PASS).


---

## 63. Wave 42A — Portable WGPU `V4MoeModel` Policy Head & Outside-Trunk Parity (`v4_moe_burn.rs`, `wgpu_moe_parity.rs`)

- **Goal**: Wire Wave 39A's 4 portable WGPU/SPIR-V helpers (`try_wgpu_fused_gather_pair_add`, `try_wgpu_fused_policy_cross_attn`, `try_wgpu_fused_extract_row0`, `try_wgpu_fused_smolgen_blend`) into `V4MoeModel` with zero new GPU kernels while preserving original `entity_mask` routing counts and CUDA paths untouched.
- **Changes (`v4_moe_burn.rs`, `wgpu_moe_parity.rs`)**:
  - Wired portable WGPU `smolgen_blend` and `extract_row0` right after CUDA rejection across Smolgen fused trunk, factorized fallback, and value head.
  - Mirrored `v4_burn.rs` CUDA → WGPU → guarded Burn fallback for policy `gather_pair_add` and `policy_cross_attn`, keeping independent fallbacks (so `gather` stays fused when `xattn` falls back at `A/N > 64` or `hd != 32`).
  - Preserved original `entity_mask` for router (`mask > 0`) and exact device routing counts.
- **Adapter note**: Validated on `NVIDIA GeForce RTX 5070 Ti` (`0x10de:0x2c05`, Vulkan driver `617.14`, `max_storage=3998.8 MiB`) only — never implies AMD ROCm or CUDA compatibility; portable SPIR-V source awaits AMD RX 9070 XT validation.
- **Parity (`wgpu_moe_parity.rs`)**:
  - `wgpu_wave42a_v4_moe_policy_and_outside_edge_parity` (10 cases: `A/N∈{1,15,16,31,32,63,64,70}`, `A=70`/`hd=16` independent fallback, dup/neg/OOB indices, partial/all-masked, unequal `s_ff!=e_ff`, frozen experts, switch isolation `gather=0.00e0`, `xattn=4.47e-8`, `row0+smolgen=1.19e-7`): worst vs WGPU-unfused `fwd=1.49e-7 grad=5.96e-8`, `Vulkan<u8>` `fwd=1.49e-7 grad=5.96e-8`, vs CPU `fwd=3.36e-5 grad=2.01e-5`; exact routing counts.
  - `wgpu_wave42a_v4_moe_5step_adamw_parity` (`192x3 K=8 top_k=2 128/128`): vs WGPU-unfused `w5_mae=3.92e-9`, vs CPU `w5_mae=1.96e-7`, exact counts & 5-step `routing_bias`; existing Wave 39B tests PASS.
- **2-Run Synced Interleaved 3-Way A/B (`V4MoeModel 192x3 K=8 top_k=2 128/128`, FlashPairBias ON, identical `m0.clone()`, medians `R1 / R2`)**:

| Mode & Shape `(B, N, A)` | Train Base (`ms`) | **Train A1+A2 Speedup (`R1 / R2`)** | Infer Base (`ms`) | **Infer A1+A2 Speedup (`R1 / R2`)** |
|---|---:|---:|---:|---:|
| `static 128×16×16` | `17.69 / 17.72` | **`1.200× / 1.208×`** | `5.16 / 5.50` | **`1.126× / 1.215×`** |
| `static 256×64×16` | `75.78 / 76.80` | **`1.093× / 1.092×`** | `16.74 / 16.89` | **`1.052× / 1.076×`** |
| `static 512×16×16` | `48.20 / 47.94` | **`1.305× / 1.300×`** | `10.56 / 10.82` | **`1.188× / 1.183×`** |
| `static 512×32×16` | `81.46 / 80.27*` | **`1.181× / 1.162×*`** | `19.66 / 17.53` | **`1.107× / 1.121×`** |
| `static 512×64×16` | `137.95 / 137.58` | **`1.095× / 1.091×`** | `30.52 / 30.54` | **`1.085× / 1.071×`** |
| `smolgen 128×16×16` | `20.74 / 20.78` | **`1.169× / 1.182×`** (`A2` `+3–12%`) | `7.77 / 7.21` | **`1.132× / 1.079×`** |
| `smolgen 256×64×16` | `77.57 / 76.54` | **`1.089× / 1.080×`** | `17.78 / 17.68` | **`1.066× / 1.059×`** |
| `smolgen 512×16×16` | `48.04 / 48.65` | **`1.286× / 1.273×`** | `11.82 / 12.81` | **`1.137× / 1.226×`** |
| `smolgen 512×32×16` | `91.56* / 85.75` | **`1.022×* / 1.142×`** | `19.69 / 20.29` | **`1.121× / 1.124×`** |
| `smolgen 512×64×16` | `140.07 / 139.09` | **`1.100× / 1.074×`** | `31.77 / 31.86` | **`1.065× / 1.080×`** |

- **Separate-process CubeCL reserved VRAM (`B=512, N=64, A=16`)**: `5,428.7 MiB` static / `5,428.8 MiB` smolgen (`0.0 MiB` delta; MoE expert buffers set allocator pool high-water mark).


---

## 64. Wave 43C — Universal Compact Factory: `Spatial2d` 3×3 Depthwise Stencil + 1×1 Pointwise + FiLM (`spatial2d.rs`, `spatial2d_burn.rs`)

- **Goal**: Add a reusable, zero-alloc 2D spatial/surface neural primitive (`HxWxC` fields for learned fluid/sand/cloth/surface residuals) to the Universal Compact Factory with zero new dependencies and zero Burn/CubeCL in `default=[]`.
- **Changes**:
  - **`spatial2d.rs` (0 `unsafe`, `default=[]`)**: `Spatial2dConfig` (`channels`, `blocks`, `cond_dim`, `Spatial2dBoundary::{ZeroPad, ClampEdge}`, `schema_hash`), `CpuSpatial2dNet` (`Spatial2dQuantMode::{Fp32, PointwiseW8}`), `Spatial2dScratch`, `forward_into` (direct channel-vectorized NHWC depthwise 3×3 cross-correlation splitting branch-free interior from borders + fused `(1+γ)z+β` FiLM/SiLU + residual `PW1×1` reusing `QuantLinearW8` `W8/u7`), and versioned `CSP2` v1 `.cbin` codec with non-finite/schema/corruption rejection.
  - **`spatial2d_burn.rs` (`#[cfg(feature = "burn-backend")]`)**: Differentiable `Spatial2dBurn<B>` with NHWC public API, identity FiLM zero-init, `load_from_fp32_weights`, `flatten_weights`, `export_cpu`, and `save_cbin`.
- **Parity & Zero-Alloc (`spatial2d_parity.rs`, `spatial2d_zero_alloc.rs`)**:
  - `CpuSpatial2dNet` FP32 vs `f64` ref: `1.192e-7`; Scalar vs AVX2/AVX-512: `2.384e-7`; `PointwiseW8` across all `VnniBackend` tiers: **0-ULP bit-exact**.
  - `Spatial2dBurn<NdArray>` vs `CpuSpatial2dNet` FP32: `2.384e-7`; central FD grads (`ZeroPad`/`ClampEdge`): `dX 5.25e-7/8.46e-7`, `dCond 1.08e-6/6.21e-7`, `dDW 1.41e-6/2.28e-6`, `dPW 1.74e-6/1.51e-6`; 3-step AdamW `0.7726 → 0.6513 → 0.6081`.
  - `C=64` `PointwiseW8`: **`-62.7%` weight payload**, 1-step MAE `0.00027` (`cos=1.000000`), 16-step rollout MAE `0.00240`.
  - `--release` `spatial2d_zero_alloc`: **0 heap allocs / 0 bytes** across FP32 & W8, `cond=None/Some`, `ZeroPad/ClampEdge`.
- **60 Hz Zen-5 1T Microbenchmark (`blocks=2, cond_dim=8, ZeroPad`, `RUSTFLAGS="-C target-cpu=native"`, `--release`)**:

| Shape `(H×W×C)` | Mode | Run 1 / Run 2 (`ms`) | **Throughput (FPS)** | **60 Hz Budget** | **Model RAM (KB)** |
|---|---|---:|---:|---:|---:|
| `32×32×16` | `FP32` | `0.0326 / 0.0301` | **`33,196`** | **`0.18%`** | `11.6` |
| `32×32×16` | `PointwiseW8` | `0.0381 / 0.0368` | **`27,148`** | **`0.22%`** | `4.4` |
| `64×64×32` | `FP32` | `0.2498 / 0.2427` | **`4,120`** | **`1.46%`** | `23.2` |
| `64×64×32` | `PointwiseW8` | `0.2338 / 0.2468` | **`4,278`** | **`1.40%`** | `9.8` |
| `64×64×64` | `FP32` | `0.5753 / 0.5810` | **`1,738`** | **`3.45%`** | `46.5` |
| `64×64×64` | `PointwiseW8` | `0.4736 / 0.4935` | **`2,112`** | **`2.84%`** | `23.5` |


---

## 65. Wave 44E — Parameter-Free Opt-In Adaptive Shared-Weight Recursive Refinement (`TRM`-Style V4 Unroll) (`v4_cpu.rs`, `v4_vnni.rs`, `v4_w4_vnni.rs`, `v4_burn.rs`)

- **Goal**: Enable test-time recursive refinement (`h_1 = F(z)`, `h_t = F(0.5·z + 0.5·h_{t-1})`, `K ∈ 1..=4`) reusing existing `V4` trunk & head weights with **zero new parameters, zero `.cbin` schema changes, zero allocations, and 100% `K=1` bit-exact parity**.
- **Changes**:
  - **CPU (`v4_cpu.rs`, `v4_vnni.rs`, `v4_w4_vnni.rs`)**: Added `V4Refinement` (`new`/`fixed`/`adaptive`/`should_continue`), `V4AdaptiveOutput`, raw top1-top2 logit margin (`policy_top2_margin`) & normalized HL-Gauss entropy (`hl_normalized_entropy`) triggers, extracted `run_blocks_inplace` across FP32/W8/W4, and added zero-alloc `forward_adaptive_into` reusing unkeyed slot 0 (`keyed=false, kv_valid=false, kv_model_gen=0` so keyed trunk caches & `Layer0DeltaCache` remain 100% uncontaminated).
  - **Burn (`v4_burn.rs`)**: Factored `PreparedTrunk<B>` across CUDA fused / WGPU fused / factorized Smolgen / static fallback (recomputing Smolgen per pass from current global token and preserving pending-FFN residual flushes), added `V4Model::forward_recursive_passes` (supporting full BPTT and detached recurrence while keeping encoder `z` differentiable) and `recursive_deep_supervision_weights`.
- **Parity, Zero-Alloc & Adversarial Gate (`v4_recursive_cpu.rs`, `v4_recursive_burn.rs`)**:
  - `K=1` CPU (`--release`, 6/6): **100% `to_bits()` bit-exact** (value, HL, aux, policy, Q) across FP32/W8/W4, static & Smolgen, `N∈{1,16,63,64}`, `A∈{0,1,8,16}`, masks & ties; W8/W4 SIMD == `Scalar` bit-exact across `K=1..=3`.
  - `--release` zero-alloc: **0 heap allocs / 0 bytes** for warmed `K=1`, `K=3` fixed, and `K=1..4` adaptive across FP32/W8/W4; keyed trunk cache uncontaminated.
  - Burn `V4Model<NdArray>` vs `CpuV4Net` (`K=1..=4`, static & Smolgen): max abs `5.797e-6`; shared-weight FD gradients (`K=2, 3`, Smolgen): worst abs `2.0966e-5`.
  - **Astra Multi-Hop Adversarial Gate** (1-layer V4, 80 AdamW steps, `K=3` deep supervision, held-out `B=64` 3-hop pointer chain): `K=1` CE=`1.0986` (`34.4%` acc) → **`K=2` CE=`0.0000` (`100.0%`)** → **`K=3` CE=`0.0000` (`100.0%`)**.
  - All 5 Clippy `-D warnings` feature-matrix gates + `v4_zero_alloc --release` PASS.


---

## 66. Wave 44B — `SimBaV2` Hyperspherical RL, `ReLU²` NNZ Activation-Sparse Zen-5 AVX-512 VNNI & Factorized Hypernetwork Modulation (`dense_net.rs`, `dense_quant.rs`, `simd.rs`, `dense_burn.rs`)

- **Goal**: Bring 3 Tier-1 Frontier 2026 breakthroughs to CortexCore's compact dense runtime (`default=[]`, 0 new deps, 0-ULP parity, 0 heap allocs): Stockfish-NNUE-style NNZ chunk-skipping on Zen-5 `vpdpbusd`, ICML'25 `SimBaV2` hyperspherical residual blocks, and factorized low-rank hypernetwork modulation (`W0 x + U(g(c) ⊙ V x)`).
- **Changes**:
  - **Part B1 — `ReLU²` + NNZ Activation-Sparse AVX-512 VNNI (`simd.rs`, `dense_quant.rs`, `dense_net.rs`)**: Added `DenseActivation::ReluSq` and `QuantLinearW8`/`QuantLinearW4` `forward_nnz[_add_residual]` / `forward_prequant_nnz[_add_residual]` using `_mm512_cmpgt_epu8_mask` / `_mm512_test_epi32_mask` into reusable `QuantLinearScratch::nnz_idx` to skip zero 4-byte activation chunks in `vpdpbusd`. **0-ULP bit-exact** vs dense across `Scalar == AVX2 == AVX-VNNI == AVX-512 VNNI`, sparsities `0%..100%`, odd/tail dims.
  - **Part B2 — `DenseArch::SimBaV2` (`dense_net.rs`, `dense_burn.rs`)**: Hyperspherical L2-normalized encoder (`c_shift=3.0` + `c_anchor_proj` preserving physical magnitude), LERP residual `normalize((1-α)x + αh)`, optional FiLM, `project_weights_unit_sphere()` preserving `ParamId`s, FP32/W8/W4 CPU parity (`<1e-5` vs `SimBaV2Net<NdArray>`, central FD grads PASS on all 9 param groups, `CDNS` roundtrip).
  - **Part B3 — `FactorizedModulator` (`dense_quant.rs`)**: Prepacked `QuantLinearW8` `W0` + low-rank `V [r, in]`, `U [out, r]` + cached slow context gate `g(c)`, `<1e-4` vs FP64 ref, dense vs NNZ **0-ULP** across all backends, only **`+3.4%`** overhead at `r=4` (`6.18 → 6.39 µs` on `768→1344 B=1`).
- **Zen-5 9800X3D 2-Run Interleaved A/B (`--release -C target-cpu=native`, 1T, p50 `µs`)**:

| Shape / Batch | Sparsity | **W8 Dense → NNZ (4B-clust \| i.i.d.)** | **W4 Dense → NNZ (4B-clust \| i.i.d.)** |
|---|---|---:|---:|
| `192→512` `B=1` | `75% / 85% / 95%` | **`4.39× / 6.77× / 12.93×`** (`2.09 / 2.41 / 6.66×`) | **`2.01× / 2.62× / 6.86×`** (`1.13 / 1.15 / 2.28×`) |
| `512→192` `B=1` | `75% / 85% / 95%` | **`3.24× / 4.08× / 6.47×`** (`1.60 / 2.06 / 4.73×`) | **`1.31× / 1.58× / 2.76×`** (`0.84 / 0.92 / 1.51×`) |
| `768→1344` `B=1` | `75% / 85% / 95%` | **`4.89× / 7.02× / 18.23×`** (`1.52 / 2.03 / 6.20×`) | **`1.65× / 2.24× / 3.93×`** (`1.08 / 1.16 / 2.02×`) |
| `768→1344` `B=4` | `75% / 85% / 95%` | **`1.21× / 2.15× / 5.91×`** (`0.97 / 0.97 / 1.72×`) | **`0.98× / 1.34× / 3.37×`** (`0.97 / 0.98 / 1.22×`) |
| `SimBaV2 96→128→48` | e2e `Gelu→ReluSq+NNZ` | W8 `B=1`: `1.86→1.71 µs` (**`1.09×`**) | W8 `B=4`: `3.25→2.93 µs` (**`1.11×`**) |

- **Zero-Alloc & Gates**: `--release` `v4_zero_alloc` (`wave44b_nnz_simbav2_modulator_zero_alloc`) = **0 allocs / 0 bytes**; all 5 Clippy `-D warnings` feature-matrix gates PASS.


---

## 67. Wave 44C — `Spatial2d` Conservative-Flux PDE-NCA (`div(F)=0`), Closed-Loop Rollout & Rollout-Aware W8/W4 QAT (`spatial2d.rs`, `spatial2d_burn.rs`)

- **Goal**: Eliminate autoregressive rollout drift and mass explosion in 2D learned physics/surface surrogates via exact finite-volume flux conservation (`Spatial2dStepMode::ConservativeFlux`), randomized perturbed closed-loop rollout training, and rollout-aware `W8`/`W4Group32` QAT.
- **Changes**:
  - **Part C1 — `Spatial2dStepMode::ConservativeFlux` (`spatial2d.rs`, `spatial2d_burn.rs`)**: Lax-Friedrichs shared-face flux splitting (`4·C` final PW: `F_x(y,x+½)=0.5*(fx_p(y,x)-fx_m(y,x+1))`, `F_y(y+½,x)=0.5*(fy_p(y,x)-fy_m(y+1,x))`, zero outer-wall flux, zero checkerboard null-space), encoded in `CSP2` v1 header byte 11 (backward-compatible), branch-free `c16` CPU kernel & differentiable Burn mirror (`max_fp32_vs_f64=1.192e-7`, `burn_vs_cpu=2.384e-7`, FD grads `<=2.53e-6`).
  - **Part C2 — `PointwiseW4` + Rollout-Aware QAT + Closed-Loop Trainer**: Added `Spatial2dQuantMode::PointwiseW4` (`QuantLinearW4`, 0-ULP bit-exact across all VNNI tiers), `Spatial2dBurn::forward_with_qat` (`W8` & `W4Group32` weight STE + `u7` act STE), and `spatial2d_rollout_loss<B>` (randomized horizon + mass-preserving Gaussian perturbation).
- **Exact Mass Conservation (`ConservativeFlux`)**:
  - CPU (`FP32`/`W8`/`W4`, `1×1..16×16`): 16s `1.05e-7` | 64s `2.93e-7` | **256s `1.62e-6`** (`<1e-5`).
  - Burn (`NdArray`, `FP32`/QAT W8/QAT W4): 16s `5.63e-8` | 64s `1.12e-7` | **256s `8.20e-7`** (`<1e-6`).
- **2D Conservative Diffusion-Wave PDE A/B (`16×16×16, blocks=2`, unseen initial conditions)**:

| Variant | 16-step MSE / MAE | **64-step MSE / MAE** | **64-step Mass Drift** |
|---|---:|---:|---:|
| `DirectResidual` 1-step FP32 | `0.2407 / 0.3362` | `5.3480 / 1.4964` | `2.564` (256%) |
| `ConservativeFlux` 1-step FP32 | `0.0143 / 0.0841` | `0.3975 / 0.3056` | **`7.22e-8`** |
| `ConservativeFlux` Closed-Loop FP32 | `0.0129 / 0.0812` | `0.3749 / 0.2843` | **`7.21e-8`** |
| `ConservativeFlux` PTQ W8 → **QAT W8** | `0.0812 → 0.0753` MAE | `0.3729 →` **`0.2704`** MSE (**`19.8×`** vs Direct!) | **`5.23e-8`** |
| `ConservativeFlux` PTQ W4 → **QAT W4** | `0.0823 → 0.0758` MAE | `0.4524 →` **`0.3099`** MSE (`-31.5%` vs PTQ) | **`4.74e-8`** |

- **Zen-5 1T 60 Hz Bench (`--release -C target-cpu=native`, `blocks=2, cond=8`)**: `32×32×16` Flux W8 **`24,404 FPS` (`0.25%` 60 Hz, `5.7 KB`)**; `64×64×32` Flux W8 **`3,479 FPS` (`1.72%`, `13.9 KB`)**; `64×64×64` Flux W8/W4 **`1,659 / 1,506 FPS` (`3.62% / 3.98%`, `37.8 / 27.8 KB`)**; `--release spatial2d_zero_alloc` = **0 allocs / 0 bytes**; all 5 Clippy `-D warnings` gates PASS.


---

## 68. Wave 43B — Native Blackwell `sm_120a` FP8 (`e4m3`) & MXFP8 (`ue8m0`) Tensor Core MMA Spike (`tests/cuda_fp8_spike.rs`)

- **Goal**: Prove whether native Blackwell `sm_120a` FP8 (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) and block-scaled MXFP8 (`kind::mxf8f6f4.block_scale.scale_vec::1X` + `ue8m0`) directly via pinned `cubecl 0.10.0` (0 new deps) clear Astra's `>=1.20×` conversion-inclusive speedup bar over Burn/cubek `BF16`.
- **Hardware & Capability Proof (`RTX 5070 Ti`, `sm_120a`, 70 SMs, `101,376 B` SMEM)**:
  - `mma(e4m3×e4m3→f32, 16×8×32) = true` (32 configs), `scaled_mma(e4m3×e4m3+ue8m0→f32, 16×8×32, 1X) = true` (27 configs), `ldmatrix(e4m3) = false` (worked around via zero-bank-conflict XOR-swizzled manual SMEM `Vector<e4m3, 4>` loads).
  - **Tile Parity vs exact CPU FP8/MXFP8 reference**: 1-tile `16×8×32` **`0.000e0` bit-exact (`cos=1.000000000`)** for BOTH unscaled FP8 & MXFP8; multi-tile `128×192×192` **`1.907e-6` (`cos=1.000000000`)**; vs exact FP32 (`512×192×576`): FP8 `cos=0.999315`, MXFP8 `cos=0.999283`.
- **2-Run Interleaved Synced Medians vs Burn/cubek `BF16` (`µs` avg & speedup)**:

| Shape `(M, K, N)` | BF16 (`µs` / TF/s) | **FP8 Prepacked** | **FP8 ActQ (Infer)** | **FP8 DynTr** | **MXFP8 Prepacked** | **MXFP8 DynTr** |
|---|---:|---:|---:|---:|---:|---:|
| `(8192, 192, 576)` | `128.3` (14.1) | `48.8` (**`2.63×`**) | `67.5` (**`1.90×`**) | `71.8` (**`1.79×`**) | `42.2` (**`3.04×`**) | `68.0` (**`1.89×`**) |
| `(32768, 192, 576)` | `226.4` (32.0) | `119.1` (**`1.90×`**) | `175.5` (**`1.29×`**) | `190.3` (`1.19×`) | `119.8` (**`1.89×`**) | `176.7` (**`1.28×`**) |
| `(32768, 192, 192)` | `142.6` (16.9) | `64.9` (**`2.20×`**) | `116.1` (**`1.23×`**) | `126.8` (`1.12×`) | `50.8` (**`2.81×`**) | `109.8` (**`1.30×`**) |
| `(32768, 256, 1024)` | `411.9` (41.7) | `223.9` (**`1.84×`**) | `277.6` (**`1.48×`**) | `286.4` (**`1.44×`**) | `240.8` (**`1.71×`**) | `337.1` (**`1.22×`**) |
| `(16384, 512, 512)` | `234.8` (36.6) | `121.5` (**`1.93×`**) | `164.4` (**`1.43×`**) | `178.9` (**`1.31×`**) | `125.2` (**`1.88×`**) | `211.0` (`1.11×`) |

- **Verdict — GO**: Clears `>=1.20×` conversion-inclusive bar across all 5 shapes for inference (`FP8-ActQ` **`1.23–1.90×`**, geomean **`1.45×`**) and dynamic training (geomean **`1.34–1.35×`**), with raw prepacked GEMM hitting **`1.84–3.04×`** (up to **76.7 TF/s** vs 41.7 BF16). All 3 Clippy `-D warnings` feature-matrix gates PASS.


---

## 69. Wave 44D — Next-Gen Training Toolkit: `C-AdamW` + `CWD`, `WsdLrSchedule` (`1-sqrt`), `DAPO` Clip-Higher & Karras EDM2 `PowerEmaBank` (`v4_optim_cuda.rs`, `pipeline.rs`, `distill.rs`, `power_ema.rs`)

- **Goal**: Add proven 2024–2026 training convergence accelerators with zero extra VRAM/deps (`C-AdamW`, `CWD`, `WSD`, `DAPO`, Karras EDM2 Post-Hoc Power EMA) and run a rigorous 5-seed matched-budget bake-off against standard `AdamW` and `MuonHybrid`.
- **Changes**:
  - **`v4_optim_cuda.rs`**: Added `cautious: bool` (`C-AdamW`, `arXiv:2411.16085`, `CAUTIOUS_AGREE_FLOOR = 1e-3`, reusing `partials` with 0 extra bindings) and `cautious_wd: bool` (`CWD`, `arXiv:2510.12402`, decoupled WD only where `u * param >= 0`) across Burn fallback + fused CUDA/WGPU CubeCL kernels (`*_w44d_kernel`); `false/false` remains 100% bit-exact with Wave 38C.
  - **`pipeline.rs`**: Added `WsdLrSchedule` (linear warmup + constant plateau + `1 - sqrt(t)` warmdown + optional resume rewarm, `< 1e-12` parity).
  - **`distill.rs`**: Added `dapo_clipped_surrogate_loss[_checked|_burn]` (asymmetric `[0.20, 0.28]` Clip-Higher) + 0-alloc `filter_zero_variance_group`.
  - **`power_ema.rs`**: Added Karras EDM2 (`arXiv:2312.02696`) `PowerEmaProfile` (`< 1e-12` cubic inversion), zero-alloc `PowerEmaBank`, and closed-form stack-only offline synthesis (`< 1e-3` rel L2 on unseen widths, beats both fixed narrow/wide EMAs on held-out val MSE).
- **Honest 5-Seed Matched-Budget Bake-Off (`V4Model 32×2`, 31,329 params, 50 steps, WSD `1-sqrt`, `burn-ndarray` release)**:

| Arm | Val Loss (`mean ± std`) | Steps-to-Target (`n/5`) | Wall (`ms`) | Paired `ΔLoss` vs AdamW |
|---|---:|---:|---:|---:|
| `AdamW` | `0.0915 ± 0.0105` | `29.0 ± 8.2` (4/5) | `222.7 ± 14.1` | baseline |
| **`C-AdamW`** | **`0.0752 ± 0.0091`** | **`27.6 ± 11.6` (5/5)** | **`218.9 ± 13.3`** | **`-0.0163 ± 0.0044` (`-17.8%`, `>3.6σ`)** |
| **`C-AdamW + CWD`** | **`0.0751 ± 0.0091`** | **`27.6 ± 11.6` (5/5)** | **`222.4 ± 15.1`** | **`-0.0164 ± 0.0045` (`-17.9%`, `>3.6σ`)** |
| `MuonHybrid` (NS-5, QKV/GU split) | `0.0930 ± 0.0175` | `24.7 ± 4.1` (3/5) | `325.6 ± 18.5` | `+0.0015 ± 0.0108` (`+46%` wall — kept in harness only) |

- **Verification**: `v4_optim_ndarray_cautious_and_cwd_parity` (`< 1e-5` across all 4 combos × `[3..5003]` × clip/EMA/edge cases), live RTX 5070 Ti CUDA & WGPU parity tests, `nextgen_optim_bakeoff` debug+release, and all 5 Clippy `-D warnings` feature-matrix gates PASS.


---

## 70. Wave 43A — Portable WGPU / Vulkan SPIR-V Sparse Grouped Expert MoE FFN (Forward + Autodiff Backward) (`v4_wgpu_kernels.rs`, `v4_moe_burn.rs`, `wgpu_moe_parity.rs`)

- **Goal**: Replace WGPU dense `[T, K+1, ...]` expert evaluation (wasting ~67% compute & ~2–3 GiB VRAM at `K=8, top_k=2`) with a 100% wave-agnostic (`0 plane_*`, `0` float atomics, `0` host readbacks, `<=12.6 KiB` SMEM `<= 16 KiB` WebGPU floor) portable sparse grouped MoE FFN with full differentiable Burn autodiff backward.
- **Changes**:
  - **Stage A0 + A1 (`v4_wgpu_kernels.rs`)**: 3-pass 64-thread device scan/prefix/tile-table/scatter + `BM=64, BN=64, BK=16` (`16×16` WG, `vec4` loads, `SA_STRIDE=66`) grouped Gate+Up with fused epilogue `silu(gate)*up*perm_w` + grouped Down + ascending-slot unpermute+add + deterministic bounded Split-K `dW` / `dX` / `dWeight` backward (zero empty-expert grads, frozen-expert preservation, per-intermediate storage-binding guards with automatic chunking/dense fallback).
  - **Integration (`v4_moe_burn.rs`)**: Dispatched before dense chunking in BOTH `gpu-wgpu`-only and combined `gpu-cuda,gpu-wgpu` builds (CUDA path 100% untouched; canonical per-expert `Param`s & `.cbin` untouched).
- **Adapter note**: Validated on `NVIDIA GeForce RTX 5070 Ti` (`Vulkan`, driver `617.14`, `max_storage=3998.8 MiB`) only — never implies AMD ROCm or CUDA compatibility; portable SPIR-V source awaits AMD RX 9070 XT validation.
- **Stage A0 Isolated `V4MoeFfn` (`T=32768, D=192, F=128, K=8, top_k=2`)**: **`97.1%–100.1%` of dense cubek FP32 GF/s**, **`3.88–4.00×` routed** (`4.55 → 1.13 ms`, up to `8,618 GF/s`), **`2.39–2.56×` full `V4MoeFfn`**, VRAM `1,327.7 → 328.0 MiB` (**`-75.3% / 4.05×` lower**).
- **Parity (`Wgpu<u32>` & `Vulkan<u8>`)**: 10 FFN configs `fwd<=3.73e-8, dx<=2.05e-8, drw<=2.05e-8, dr<=1.56e-7`, Central FD `6.82e-6`, 5 frozen-expert modes + `512 KiB`/`16 KiB`/`64 B` storage guards PASS, 5-step `V4FusedAdamW` `w5_mae<=1.16e-8` with exact `counts`/`routing_bias`; all Wave 39B/42A regressions PASS.
- **2-Run Synced Interleaved Full `V4MoeModel` (`192×3 K=8 top_k=2 128/128`, Flash+Policy+Outside ON, identical `m0.clone()`)**:

| Mode & Shape `(B×N×A)` | Train Dense → **Sparse** (`med R1; R2`) | **Train Speedup** | Infer Dense → **Sparse** (`med R1 / R2`) | **Infer Speedup** |
|---|---:|---:|---:|---:|
| `static 256×64×16` | `63.14→48.98` ; `62.94→49.13 ms` | **`1.289× / 1.281×`** | `15.34→8.80` / `15.36→8.65 ms` | **`1.744× / 1.775×`** |
| `static 512×16×16` | `35.12→29.34` ; `35.04→28.77 ms` | **`1.197× / 1.218×`** | `9.19→5.94` / `8.63→5.53 ms` | **`1.546× / 1.561×`** |
| `static 512×32×16` | `62.86→48.66` ; `62.62→48.78 ms` | **`1.292× / 1.284×`** | `15.03→8.40` / `15.22→8.54 ms` | **`1.790× / 1.783×`** |
| `static 512×64×16` | `123.15→98.39` ; `122.83→97.41 ms` | **`1.252× / 1.261×`** | `27.71→15.49` / `27.81→15.53 ms` | **`1.789× / 1.791×`** |
| `smolgen 256×64×16` | `63.96→50.44` ; `64.17→49.86 ms` | **`1.268× / 1.287×`** | `15.71→9.45` / `16.12→9.04 ms` | **`1.662× / 1.784×`** |
| `smolgen 512×16×16` | `35.63→29.04` ; `35.93→29.51 ms` | **`1.227× / 1.217×`** | `9.51→5.77` / `9.55→6.30 ms` | **`1.648× / 1.516×`** |
| `smolgen 512×32×16` | `63.39→49.30` ; `63.06→49.92* ms` | **`1.286× / 1.263×*`** | `15.93→8.95` / `15.72→9.04 ms` | **`1.780× / 1.738×`** |
| `smolgen 512×64×16` | `129.51→97.54*` ; `123.04→97.59* ms` | **`1.328×* / 1.261×*`** | `28.29→15.65` / `28.32→16.00 ms` | **`1.807× / 1.770×`** |

- **Separate-Process Full `V4MoeModel` CubeCL Reserved VRAM (`B=512, N=64, A=16`)**:
  - `static`: `5,428.7 MiB → 2,628.2 MiB` (**`-2,800.5 MiB / -2.73 GiB / -51.6% / 2.07×` lower**; cumulative vs pre-39B: `12,864.4 → 2,628.2 MiB` = **`4.89×` lower, `-10.0 GiB` saved!**).
  - `smolgen`: `5,428.8 MiB → 2,628.3 MiB` (**`-2,800.5 MiB / -2.73 GiB / -51.6% / 2.07×` lower**).


---

## 71. Wave 45B — Audit Hardening Across Waves 44F, 44D & 43A WGPU Sparse MoE (`af93c56`)

- **Goal**: Resolve all adversarial audit findings across Wave 44F (recursive V4 / Spatial2d), Wave 44D (`C-AdamW` / `CWD`, `WsdLrSchedule`, `DAPO`, `PowerEmaBank`), and Wave 43A WGPU Sparse MoE.
- **Changes**:
  - **`v4_vnni.rs`, `v4_cpu.rs`, `v4_w4_vnni.rs`**: Tightened recursive refinement invariants, cache-key hygiene, and VNNI/FP32 edge checks.
  - **`v4_optim_cuda.rs`, `v4_moe_burn.rs`, `v4_wgpu_kernels.rs`**: Hardened `C-AdamW`/`CWD` CubeCL kernels, WGPU MoE fallback paths, and `wgpu_moe_parity.rs` edge coverage.
  - **`pipeline.rs`, `distill.rs`, `power_ema.rs`**: Hardened `WsdLrSchedule`, `DAPO` checked/Burn loss validation, and `PowerEmaBank` synthesis/serialization edge cases (`spatial2d_parity.rs`, `nextgen_optim_bakeoff.rs`).


---

## 72. Wave 46A & Wave 46F — Clean-Room `ncnn`-Inspired AVX2/FMA/F16C/AVX-VNNI Microkernels & Audit Hardening (`4a53044`, `ca84eae`)

- **Goal**: Bring register-blocked AVX2/FMA/F16C dense and activation-sparse (`NNZ`) microkernels to `simd.rs` with 0-ULP `Scalar` parity and zero inner-loop YMM spills, then resolve all Wave 46A/46D audit findings (Wave 46F: 1 P0, 4 P1, 5 P2).
- **Changes (`simd.rs`, `v4_vnni.rs`, `v4_w4_vnni.rs`, `wave46a_avx2.rs`)**:
  - Added F16C `_mm256_cvtph_ps` W4 NNZ microkernels (**`2.48–4.73×`** faster on AVX2), W8 dense `4×16`/`1×64` + W8 NNZ `1×64`/`1×32`/`1×16` (**`1.12–2.32×`**), `B=1` FP32 narrow-head kernels (**`1.43–2.23×`**), lifting end-to-end `DenseFactory 96→64→48` by **`1.31–1.43×`** on AVX2.
  - Fixed latent AVX-VNNI `_mm256_dpbusd_avx_epi32` SIGILL by gating strictly on `avxvnni` rather than plain `avx2`; verified **0-ULP bit-exact** parity vs `Scalar` and **0 inner-loop YMM spills** in release ASM.
  - Wave 46F (`ca84eae`): hardened `V4` VNNI/W4 backend setters, SIMD bounds checks, and `wave46_hashgrid` / `wave46d_hashgrid_parity.rs` edge cases.


---

## 73. Wave 46B — `Spatial2d` Lifetime-Bounded 4-Row Strip Streaming (`dcbe5d1`)

- **Goal**: Capture the peak-RAM benefit of static buffer planning (ExecuTorch track) without adding an unsafe byte arena by streaming `Spatial2d` depthwise/FiLM/pointwise passes in 4-row strips.
- **Changes (`spatial2d.rs`, `wave46b_spatial_stream.rs`)**:
  - Replaced full-frame intermediate scratch with bounded 4-row strip buffers (`0 unsafe`, `0` steady-state heap allocs).
  - **`256×256×16` `ConservativeFlux` scratch**: W8/W4 **`26.00 → 4.59 MiB` (`4,817,152 B`, `-82.3%`)**; FP32 **`20.00 → 4.50 MiB` (`4,718,848 B`, `-77.5%`)**; **`64×64×64` Flux**: **`-72.5%`** (`1.54 MiB` W8/W4, `1.50 MiB` FP32).
  - **Verification**: `4,556/4,556` **0-bit exact parity** vs `forward_into_full_frame_ref`, worst 256-step relative mass drift **`3.019e-7`** (`< 1e-5`), `(0, 0)` steady-state allocs across all shapes/modes/precisions including `256×256×16`.


---

## 74. Wave 46D — Clean-Room Multiresolution `HashGrid` + Tiny MLP (`8acbe8a`, `ca84eae`)

- **Goal**: Evaluate a clean-room 2D/3D multiresolution `HashGrid` + tiny MLP (`W=32`) inspired by `tiny-cuda-nn v2.0` on coordinate-field workloads (explicitly distinct from wide `768→1344` dense models).
- **Verified Results (`AMD Ryzen 7 9800X3D`, FP32 1T CPU infer, `burn-ndarray` 600-step `V4FusedAdamW` train, `8,192` held-out)**:
  - **3D CSG/SDF** (`HashGrid(T=2K)+MLP32`, `100,196 B` logical / `114,404 B` resident vs `Fourier-128` `157,700 B` / `189,956 B`): **`-45.8%` L1** (`0.01346 → 0.00730`), **`-45.0%` RMSE** (`0.01786 → 0.00983`), **`+9.95 pp` IoU** (`85.41% → 95.36%`), `99.58%` sign accuracy, **`2.69–5.01×`** faster (`B=1..65536`; `5.01×` at `B=4096`).
  - **2D Material** (`HashGrid(T=4K)+MLP32`, `112,684 B` / `126,636 B` vs `Fourier-128` `150,540 B` / `181,772 B`): **`-11.1%` L1** (`0.06242 → 0.05552`), **`-8.3%` RMSE**, **`6.37–12.81×`** faster vs `Fourier-128` (`3.67–4.36×` vs `Fourier-64`, `10.64×` at `B=4096`).
  - **Zero-Alloc & Caveat**: `(0, 0)` steady-state CPU allocs (2D `B=64` & 3D `B=4096`), default 3D grid `831,568 B` (`0.793 MiB <= 1.0 MiB`); explicit caveat that GPU `burn-cubecl` `select_assign` backward currently scales serially per feature on large batches.


---

## 75. Wave 46E — Centralized `WgpuKernelCaps` Device Capability Dispatch Guards (`4db5a0a`)

- **Goal**: Prevent invalid WGPU/Vulkan compute dispatches on constrained WebGPU/iGPU adapters by unifying capability checks across all 7 custom fused kernel families (`v4_wgpu_kernels.rs`).
- **Changes**:
  - Added pure, testable `WgpuKernelCaps` (`from_device`, `launch_ok`, `can_swiglu`, `can_rmsnorm`, `can_flash_pair_bias`, `can_gather_pair_add`, `can_policy_cross_attn`, `can_extract_row0`, `can_smolgen_blend`, `moe_sparse_max_chunk_tokens`) enforcing workgroup dimensions, invocations, shared memory, grid limits, binding counts, F32 storage support, and buffer byte limits with automatic fallback to stock Burn ops.
  - Added **6 synthetic device-profile boundary unit tests** covering modern/WebGPU profiles, weak 128-invocation / 8 KiB SMEM iGPUs, disabled F32 storage, exact workgroup/SMEM/grid/storage boundaries, and overflow/zero-dim rejection.


---

## 76. Waves 46C, 45C & 46H — Clean-Room Competitive Benchmark Harness, Runtime ISA/Audit Hardening & Cross-Generation Silicon Sweep (`db273ae`, `1293cb7`, `011c8e0`)

- **Goal**: Build a zero-external-dependency competitive benchmark & parity suite (`wave46_compete`, `wave46_fixture_parity`, `benchmarks/wave46/{refs.json,run.ps1,README.md}`), resolve all 15 Wave 45C/46C audit findings, and publish cross-generation CPU silicon results in [`COMPETITIVE_BENCHMARK_2026.md`](./COMPETITIVE_BENCHMARK_2026.md).
- **Changes**:
  - **Wave 46C (`db273ae`)**: Independent Stock Burn `0.21.0` (`burn-ndarray`) FP32 baselines from identical `SplitMix64` weights across 158 rows (`dense`, `nnz`, `spatial`, `v4`), cold/warmed separation, pre-timing parity gates, TLS zero-alloc check, and `--export-fixtures` SHA-256/FNV-1a manifests (`ncnn`/`ExecuTorch`/`tiny-cuda-nn` strictly `external_unavailable`).
  - **Wave 45C (`1293cb7`)**: Hardened MoE CPU ISA setter guards (`with_tier`/`with_fp32_tier`/`with_backend` rejecting unsupported tiers on live hardware), WGPU MoE chunking invariants, `v4_optim_cuda.rs`, `DAPO`, `PowerEmaBank`, and Wave 46C ABBA `>= 1.0s` floor + `git_head`/`Cargo.lock` provenance + resident vs construction-peak RAM accounting.
  - **Wave 46H (`011c8e0`)**: Exact IEEE-754 `(m - m) == 0.0` DAPO mask finiteness across `F64`/`F32`/`BF16`/`F16`, symmetric ABBA timing snapshot, and per-run fixture overwrite dedup.
- **3-CPU Verified Silicon Summary (`d309d93`, `158/158` rows `>=1.0s` & `>=5` ABBA rounds, `120/120` CortexCore rows `0` allocs, `FP32 max_err <= 2.73e-5`, `W8 cos >= 0.999801`, `W4 cos >= 0.991563`)**:
  - **Intel Core i5-12600K (`Avx2`+`F16C`, uncontended)**: Dense `B=1` **`38.7–67.8×`**, `B=64` **`3.0–5.1×`**; Wide `768→1344→32` `B=1` **`17.1–48.6×`**, sparse W8-NNZ **`1.49–1.74×`** over W8-Dense; `Spatial2d` **`4.65–12.99×`**; `V4 192×3` **`3.44–4.72×`** (`N=16`, W4 `679.85 µs`) & **`2.15–2.76×`** (`N=64`, W4 `2,942.30 µs`).
  - **2× Intel Xeon Silver 4110 (mixed `Avx512` FP32 + `Avx2` VNNI, uncontended)**: Dense `B=1` **`63.3–86.0×`**, `B=64` **`4.35–8.62×`**; Wide `768→1344→32` `B=1` **`17.8–96.9×`**; `Spatial2d` **`8.27–25.41×`**; `V4 192×3` **`8.90–11.81×`** (`N=16`, W8 `913.70 µs`) & **`4.76–6.38×`** (`N=64`, W8 `3,750.50 µs`).
  - **AMD Ryzen 7 9800X3D (`Avx512` + `Avx512Vnni`, `-C target-cpu=native`, clean re-capture `2b2dfae` / `0` training jobs)**: Dense `B=1` up to **`223.0×`** (`SimBaFilm ReluSq W8-NNZ 0.53 µs`, `SimBaFilm GELU W4 0.47 µs / 217.9×`, `W8 0.48 µs / 212.8×`, `SimBaV2 GELU W4 0.71 µs / 190.2×`), `B=64` W8 **`11.9–19.3×`**, `Spatial2d 256×256×16 Flux` **`2.41 ms` (`27.7×`)**, `V4 192×3 N=16` **`66.2 µs` W8 (`29.0×`)** & `N=64` **`291.6 µs` W8 (`14.6×`)**, **`0`** calling-thread allocs (`FP32 max_err <= 1.97e-6`, `W8 cos >= 0.999801`, `W4 cos >= 0.991563`).


---

## 77. Wave 45A + Wave 45A-Fix — Production Blackwell `sm_120a` FP8/MXFP8 V4 Prepared Inference (`64ddd2b`, `ef53fc6`, `2bf1bd3`)

- **Goal**: Promote Wave 43B's Blackwell `sm_120a` FP8 (`e4m3`) & MXFP8 (`ue8m0`) MMA spike into an immutable, zero-new-dep prepared inference API (`V4Fp8PreparedInfer`) with strict capability/config/finiteness guards and transparent BF16 fallback.
- **Changes (`crates/cortex-nn/src/v4_fp8_cuda.rs`, `v4_burn.rs`, `lib.rs`, `tests/v4_fp8_cuda.rs`)**:
  - **Wave 45A (`64ddd2b`)**: Added `V4Fp8PreparedInfer` (`V4Model<CudaBf16>::prepare_fp8_inference` / `V4Model<CudaF32>::prepare_fp8_inference`) accelerating all 4 `V4` trunk projections (`QKV 192→576`, `O 192→192`, `GU 192→1024`, `Down 512→192`) in `Rowwise` FP8 and `MxBlock32` MXFP8 modes. Enforces exact CC 12.0 (`sm_120`), CubeCL MMA feature checks, non-finite weight rejection, bit-level IEEE-754 activation finiteness propagation, and unchecked-launch shape whitelists (`M % 128 == 0`, `K % 64 == 0`, `O % 64 == 0`).
  - **Wave 45A-Fix (`ef53fc6` / `2bf1bd3`)**: Resolved all 4 review findings (1 P1 + 3 P2): `PreparedTrunk::CudaFused` eligibility guard (`head_dim == 32`, `1 <= pair_buckets <= 64`, `1 <= n_heads <= 65_535`) before allocating FP8 weight packs, `CudaF32` QAT fallback preserving `active_mode() == None` with zero FP8 VRAM allocated, runtime fallback documentation for `N > 64`, and deterministic zero-init of all 4 `ue8m0` scale lanes in `mxfp8_tiled_gemm_w45a2_kernel`.
- **Verified Live `NVIDIA GeForce RTX 5070 Ti` (`sm_120a`) Results**:
  - **4 Trunk Projections**: All win (**`1.04–1.63×`**, `cos = 0.9993`).
  - **6-Case 2-Run Interleaved E2E `V4Model 192×3` (`B=512, A=16`)**: **Rowwise `1.194×` geomean**, **MxBlock32 `1.251×` geomean** (up to **`1.29×`** at `N=64`, **0 losing cases**, `+1.3 MB` live VRAM, `1.5–2.2 ms` warm prepare, exact `408` FP8 dispatches/case).
  - **10,240-State Quality Gate**: **3/3 GPU tests PASS** (exact `240` dispatches, full finiteness checks; `Top-1 >= 98%`, `gap>=0.2 100%`, `KL ~0.0003`, `Val MAE ~0.0015–0.0017`; real-replay PTQ validation advised before switching non-QAT checkpoints).
  - **Live Optimizer Parity**: `v4_optim_wgpu_cautious_and_cwd_parity` & `v4_optim_cuda_cautious_and_cwd_parity` BOTH PASS (AMD RDNA4 peer WGPU evidence remains pending external peer run).


---

## 78. Wave 47A + 47B + 47C — Full-Repo Audit Fixes, `Spatial2d` Fused 4-Row DW3×3 + Runtime AVX-512/AVX2 SIMD, `gemm_packed64_add`, and AVX2/AVX-VNNI `n=1` `1×64` W8 GEMV (`fda38fc`, `91998ba`, `a211558`)

- **Wave 47A — Precision, SIMD Soundness, WGPU MoE Chunking & Zero-Sync DAPO (`fda38fc`)**:
  - **IEEE-754 Division over `.recip()` (`v4_burn.rs`, `dense_burn.rs`)**: Replaced `.recip()` in `V4RmsNorm::forward` and `dense_burn.rs` with true IEEE-754 division, eliminating `macerator 0.3.4` unrefined 12/14-bit `rcp` drift on `burn-ndarray` and fixing all 3 AVX2 Haswell failures (`109/109` + `188/188` PASS).
  - **SIMD Soundness (`v4_vnni.rs`, `v4_w4_vnni.rs`)**: Tightened `has_avx512_vnni()` to require `avx2` + `fma` alongside `avx512vnni`; split `define_avx2_w4_gemm_w4u7!` along `R-C09` target-feature boundaries.
  - **WGPU Sparse MoE (`v4_wgpu_kernels.rs`, `v4_moe_burn.rs`)**: Fixed `WgpuKernelCaps` autodiff odd-chunk handling and enabled unpadded non-AD inference.
  - **Training & CPU Micro-Cleanups (`distill.rs`, `dense_net.rs`, `v4_moe.rs`)**: Added zero-host-sync `dapo_clipped_surrogate_loss_burn_unchecked`; switched `dense_net.rs` residual add to `simd::add_inplace` and `CpuV4MoeFfn` single-expert (`cnt == 1`) path to zero-copy.
- **Wave 47B — `Spatial2d` Fused 4-Row DW3×3 Strip Streaming + Runtime AVX-512/AVX2 SIMD (`91998ba`)**:
  - **Bounded Strip Scratch (`spatial2d.rs`)**: Fused 4-row DW3×3 (+ FiLM) strip streaming shrunk `scratch.z` to 4 rows + 1-row `halo_row` for `DirectResidual` and **0 halo copy** for `ConservativeFlux`.
  - **0-ULP Runtime SIMD Dispatch**: Explicit AVX-512 / AVX2 runtime dispatch verified with `scalar_ss=0`, `vfmadd=0`, `Scalar == Avx2 == Avx512 == FullRef` (**`4,556 + 324` cases 0-bit exact parity**), and **`(0, 0)`** steady-state heap allocations.
  - **Measured AMD Zen-5 Summary (`spatial2d.rs`, `wave46b_spatial_stream`)**:

| Metric / Workload | Measured Wave 47B Result | Baseline Comparison |
|---|---|---|
| Latency vs W46B Portable | **`-41.0% .. -62.5%`** | Wave 46B Portable 4-row streaming |
| Latency vs W46B Native | **`-10.3% .. -43.5%`** | Wave 46B `-C target-cpu=native` |
| Scratch RAM (`256×256×16` `DirectResidual`) | **`0.141 MiB`** (Wave 47C FP32: **`0.078 MiB`**) | **`-97.1% .. -98.3%`** vs Full-Frame ref |
| Scratch RAM (`256×256×16` `ConservativeFlux` W8) | **`0.672 MiB`** | **`-97.1% .. -98.3%`** vs Full-Frame ref |

- **Wave 47C — `simd::gemm_packed64_add` + AVX2/AVX-VNNI `n=1` `1×64` W8 GEMV (`a211558`)**:
  - **Fused Residual Accumulate (`simd.rs`, `v4_cpu.rs`, `spatial2d.rs`, `dense_net.rs`)**: Added 0-ULP `simd::gemm_packed64_add` (`<const ADD_RESIDUAL: bool>`) and wired it across 11 `v4_cpu.rs` sites, `dense_net.rs`, and `spatial2d.rs` FP32 `DirectResidual` (eliminating `pw_tmp` → **`0.078 MiB`** scratch). Measured **`-9.7% .. -13.05%`** on `Spatial2d` and **`-2.5% .. -3.14%`** on V4 `o_proj`.
  - **AVX2 / AVX-VNNI `n == 1` W8 GEMV (`v4_vnni.rs`)**: Added register-blocked `1×64` / `1×32` / `1×16` W8 GEMV kernels with **`0` YMM spills** in release ASM: **`-32.5% .. -37.8%`** on Zen-5 AVX-VNNI, **`-16.3% .. -31.2%`** on Zen-5 AVX2, and **`-5.2% .. -7.0%`** on Xeon Silver 4110 AVX2.


