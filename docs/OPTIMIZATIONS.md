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
