# CortexCore 2026 Competitive Benchmark & Clean-Room Architecture Report

**Scope**: Publication-grade, reproducible evaluation of **CortexCore `0.2.0`** CPU inference runtimes, memory/streaming primitives, neural coordinate fields, and portable GPU dispatch guards against **Stock Burn `0.21.0` (`burn-ndarray`)** and clean-room architectural comparisons across four industry reference tracks (**Tencent/ncnn `20261020`**, **PyTorch ExecuTorch `v1.7.0`**, **NVlabs/tiny-cuda-nn `v2.0`**, and **Stock Burn `0.21.0` / CubeCL `0.10.0`**).

**Data Integrity Statement**: Every latency, memory, parity, and allocation figure in this report is taken verbatim from verified JSON/text artifacts produced by the CortexCore Wave 46 benchmark suite (`wave46_compete`, `wave46_hashgrid`) and recorded GPU validation runs in [`OPTIMIZATIONS.md`](./OPTIMIZATIONS.md). Zero external C++ frameworks are linked; unmeasured external runtimes are reported explicitly as `external_unavailable`, and pending GPU validations are marked explicitly as pending.

---

## 1. Executive Summary & Clean-Room Architecture Decisions

CortexCore evaluated four industry runtimes across Waves 46A–46H and implemented independent, clean-room Rust solutions where measured workload profiles justified the complexity — and explicitly rejected abstractions that did not beat CortexCore's existing zero-allocation design.

| Reference Track | Clean-Room Decision | Shipped Wave(s) & Commits | Verified Outcome |
|---|---|---|---|
| **Tencent/ncnn** (`20261020`) | **ACCEPTED** AVX2/FMA/F16C microkernel register blocking & centralized Vulkan/WGPU capability gating | **Wave 46A** (`4a53044` + `ca84eae`), **Wave 46E** (`4db5a0a`) | F16C `_mm256_cvtph_ps` W4 NNZ **`2.48–4.73×`**, W8 dense `4×16`/`1×64` + W8 NNZ `1×64`/`1×32`/`1×16` **`1.12–2.32×`**, `B=1` FP32 head **`1.43–2.23×`**, `DenseFactory 96→64→48` **`1.31–1.43×`** AVX2; **0-ULP** vs `Scalar`; **0 inner-loop YMM spills**; fixed latent AVX-VNNI `_mm256_dpbusd_avx_epi32` SIGILL; centralized `WgpuKernelCaps` across all 7 fused WGPU kernel families + 6 synthetic device-profile boundary tests |
| **PyTorch ExecuTorch** (`v1.7.0`) | **REJECTED** generic unsafe `StaticArenaPlan`; **ACCEPTED** lifetime-bounded 4-row strip streaming in `Spatial2d` | **Wave 46B** (`dcbe5d1`) | Caller-owned typed scratch already achieves **`0` steady-state allocs** with `0 unsafe`; targeted 4-row strip streaming cuts `256×256×16` `ConservativeFlux` W8/W4 scratch **`-82.3%`** (`26.00 → 4.59 MiB`, `4,817,152 B`) and `64×64×64` by **`-72.5%`**; `4,556/4,556` **0-bit exact parity**; `3.019e-7` 256-step mass drift (`<1e-5`); `0 unsafe`, `(0, 0)` allocs |
| **NVlabs/tiny-cuda-nn** (`v2.0`) | **ACCEPTED** clean-room 2D/3D multiresolution `HashGrid` + tiny MLP (`16/32/64/128`) for coordinate fields (explicitly distinct from wide `768→1344` dense models) | **Wave 46D** (`8acbe8a` + `ca84eae`) | 3D CSG/SDF (`100,196 B` logical / `114,404 B` resident): **`-45.8%` L1**, **`-45.0%` RMSE**, **`+9.95 pp` IoU** (`95.36%`), **`2.69–5.01×`** faster vs equal/larger-byte `Fourier-128` (`B=1..65536`); 2D Material: **`-11.1%` L1**, **`6.37–12.81×`** vs `Fourier-128` (`3.67–4.36×` vs `Fourier-64`); `(0, 0)` CPU allocs; `burn-ndarray` training verified with explicit `burn-cubecl` `select_assign` GPU backward scalability caveat |
| **Stock Burn `0.21.0` / CubeCL `0.10.0`** | **BUILT** identical-weight competitive harness & strict parity/provenance suite | **Wave 46C + 45C + 46H** (`db273ae` + `1293cb7` + `011c8e0`) | **158 benchmark rows** (`120` CortexCore + `38` Stock Burn `NdArray`) verified across 3 x86-64 CPU generations: **`0/120`** CortexCore steady-state allocs (vs `18–1,355` in Burn), **`3.0–96.9×`** uncontended speedups on Dense/Spatial/V4 (`up to 587×` on `192→512` NNZ), strict pre-timing parity gates |

### Key Architectural Takeaways
1. **End-to-End Discipline Over Microkernel Cherry-Picking**: Every competitive ratio below reflects full forward evaluation (layer norm, activations, quantization/prequantization, residual paths, FP32 output heads, attention/stencil passes) loaded from identical deterministic `SplitMix64` FP32 weights.
2. **Typed Caller-Owned Scratch Beats Untyped Byte Arenas in Safe Rust**: Evaluating ExecuTorch's static byte-arena planner showed no allocation advantage over CortexCore's typed scratch structs (`0` steady-state heap allocations across all 120 CPU variants) while avoiding raw pointer aliasing and alignment boilerplate. Targeted algorithmic streaming (`Spatial2d` 4-row strips, Wave 46B) captured the real peak-RAM win (`-82.3%` scratch) with zero `unsafe`.
3. **Workload-Matched Representation (`HashGrid` vs Dense MLP)**: Multiresolution hash grids excel on low-dimensional spatial/coordinate fields (`2D`/`3D` SDFs and procedural materials) with tiny MLPs (`W=32`), slashing error and compute simultaneously, whereas wide tabular/embedding models (`768→1344→32`) remain governed by quantized GEMM + `ReLU²` NNZ chunk skipping.

---

## 2. Methodology, Pinned References & Reproducibility

### Pinned Provenance
- **CPU 3-Generation Sweep Commit**: `d309d936cd9d3d275a14d3bee3f6cc7fd26a466a` (`d309d93`, Wave 45C + 46C-Fix)
- **Wave 46H Micro-Polish Commit**: `49bfb3e` (`011c8e0`: exact IEEE-754 `(m - m) == 0.0` DAPO mask finiteness across `F64`/`F32`/`BF16`/`F16`, symmetric ABBA snapshot, per-run fixture overwrite)
- **Workspace Dependencies**: `burn-ndarray 0.21.0`, `cubecl 0.10.0`, `cubek 0.2.0`
- **`Cargo.lock` SHA-256** (recorded by harness on Zen-5 capture): `1d4419b10acd56d4b929a20945c0c677a0fa357714d09b8376fae3d7c8742782`
- **Reference Manifest**: [`benchmarks/wave46/refs.json`](../benchmarks/wave46/refs.json)

### Measurement Protocol
1. **Independent Stock Burn Baseline**: Dense baselines construct raw `burn_nn::Linear::forward`, `burn_nn::LayerNorm::forward`, and stock Burn activations (`gelu`, `relu(x)^2`, `sigmoid`) from the exact canonical FP32 flat weight vector (bypassing `cortex_nn::dense_burn` fused wrappers). `Spatial2d` uses `Spatial2dBurn<NdArray<f32>>`; `V4` uses `V4Model<NdArray<f32>>`.
2. **Cold vs. Warmed Separation**: `cold_init_pack_ns` (model packing + scratch init) and `cold_first_eval_ns` (first uncached forward call) are measured before parity extraction and warmup.
3. **Mandatory Pre-Timing Parity Gates** (verified on all 158 rows across all 3 CPUs):
   - All outputs strictly finite.
   - `FP32`: `max_abs_err <= 1e-4` (worst observed across all 3 CPUs: **`2.73e-5`**).
   - `W8`: `cosine_sim >= 0.95` (minimum observed across all 3 CPUs: **`0.999801`**).
   - `W4`: `cosine_sim >= 0.90` (minimum observed across all 3 CPUs: **`0.991563`**).
4. **Interleaved ABBA Warmed Timing**: Every candidate executes **`>= 5` ABBA rounds** (alternating forward and reverse variant order to cancel thermal/frequency drift) with dynamic inner-repetition scaling enforcing a verified **`>= 1.0s` timed elapsed floor** per candidate (`158/158` rows verified on all 3 CPUs). Both `p50` and `p95` latencies are reported in microseconds (`µs`).
5. **Allocation Counter Scope & Memory Accounting**:
   - Steady-state allocations (`calling_thread_steady_allocs`, `calling_thread_steady_alloc_bytes`) are measured via a thread-local counting `#[global_allocator]` after warmup (**scope: calling-thread TLS only — Rayon worker threads are outside TLS scope**, which applies to Stock Burn `NdArray` parallel kernels). CortexCore CPU runtimes run single-threaded and record **`0` allocs / `0 B`** across all `120/120` rows on all 3 CPUs.
   - `model_ram_bytes_kind` distinguishes `"resident"` weight footprints from `"construction_peak"` (`CpuV4Net` FP32 reports `12,749,628 B` `construction_peak` vs `6,289,148 B` `resident` for Burn `V4Model`; `CpuV4VnniNet` W8 is `1,867,272 B` `resident` and `CpuV4W4Net` W4 is `1,171,080 B` `resident`). Unmeasured Burn scratch RAM is emitted as `null` (never `0`).
6. **External C++ Runtimes (`external_unavailable`) & Fixture Export**:
   - `ncnn 20261020`, `ExecuTorch v1.7.0`, and `tiny-cuda-nn v2.0` are never linked into CortexCore and are reported as `external_unavailable`. External runners can evaluate identical binary weights, inputs, and golden outputs using the deterministic fixture exporter:

```pwsh
# Run full in-process competitive benchmark (native SIMD + Stock Burn NdArray)
pwsh -File benchmarks/wave46/run.ps1 -Mode all -Backend native -JsonOut ./wave46_compete.json

# Export complete canonical fixtures + SHA-256/FNV-1a manifests for external runners
cargo run --release -p cortex-nn --features burn-ndarray --example wave46_compete -- --mode all --export-fixtures ./wave46_fixtures

# Run Wave 46D clean-room HashGrid + tiny MLP benchmark
$env:RUSTFLAGS = "-C target-cpu=native"
cargo run --release -p cortex-nn --features burn-ndarray --example wave46_hashgrid
```

---

## 3. Cross-Generation CPU Hardware Results (Real Silicon)

### Hardware & Live ISA Validation Matrix

| Public CPU SKU | Logical Threads | Active FP32 Tier | Active VNNI Tier | Host Load State | Live ISA Guard Validation |
|---|---:|---|---|---|---|
| **Intel Core i5-12600K** | 16 | `Avx2` | `Avx2` (+ `F16C`) | **Uncontended** (primary Burn speedup baseline) | Verified `Avx2` + `F16C` dispatch; live rejection of unsupported `Avx512`, `AvxVnni`, and `Avx512Vnni` via MoE/VNNI `with_tier` / `with_fp32_tier` / `with_backend` guards |
| **2× Intel Xeon Silver 4110** | 32 | `Avx512` | `Avx2` | **Uncontended** (mixed-ISA baseline) | Verified mixed-ISA split dispatch (`Avx512` FP32 + `Avx2` VNNI without AVX-512 VNNI) |
| **AMD Ryzen 7 9800X3D** | 16 | `Avx512` | `Avx512Vnni` | **Contended host\*** (`-C target-cpu=native`) | Verified full Zen-5 `Avx512` + `Avx512Vnni` (`vpdpbusd`) dispatch; `0` steady-state allocs |

> **\*Zen-5 Host Contention Disclosure**: During the `AMD Ryzen 7 9800X3D` run, a concurrent local training process shared CPU cores. Multi-threaded Stock Burn `NdArray` Rayon worker pools suffered heavy scheduling contention (elevating Stock Burn `p50`/`p95` and artificially inflating raw Zen-5 speedup ratios), whereas single-threaded CortexCore runtimes stayed sub-microsecond to low-millisecond. Accordingly, **all headline speedup claims versus Stock Burn are anchored on the uncontended `Intel Core i5-12600K` and `2× Intel Xeon Silver 4110` systems**; Ryzen 7 9800X3D columns report exact measured CortexCore latencies and Zen-5 ISA scaling alongside the contended Burn numbers marked with `*`.

### 3.1 Compact Dense Control Networks (`96 → 64×2 → 48`, `cond=16`, `B=1` & `B=64`)

All CortexCore variants record **`0` calling-thread steady-state allocations (`0 B`)** across all 3 CPUs; Stock Burn `NdArray` allocates **`208–218`** blocks/call on `SimBaFilm` (`192 KB – 880 KB`) and **`475–490`** blocks/call on `SimBaV2` (`202 KB – 1.18 MB`).

| Workload & Variant | Model / Scratch RAM | Parity (`MAE` / `cos`) | i5-12600K `p50/p95` (`cold`) | i5 vs Burn | Xeon 4110 `p50/p95` (`cold`) | Xeon vs Burn | Ryzen 9800X3D `p50/p95` (`cold`) |
|---|---|---|---:|---:|---:|---:|---:|
| **SimBaFilm GELU `B=1`** Stock Burn FP32 | `180.2 KB` / `null` | `2.60e-7` / `1.000000` | `145.89 / 149.23 µs` (`1299.3`) | `1.00×` | `334.35 / 630.75 µs` (`26833.6`) | `1.00×` | `308.28 / 804.54* µs` (`744.9`) |
| └ Cortex FP32 | `184.3 KB` / `1.0 KB` | `3.20e-7` / `1.000000` | `3.77 / 3.83 µs` (`17.7`) | **`38.68×`** | `4.65 / 5.50 µs` (`53.5`) | **`71.84×`** | `1.47 / 3.19 µs` (`13.0`) |
| └ Cortex W8 | `71.1 KB` / `1.3 KB` | `1.34e-2` / `0.999875` | `2.99 / 3.03 µs` (`17.3`) | **`48.79×`** | `4.53 / 4.85 µs` (`85.7`) | **`73.80×`** | `0.90 / 1.74 µs` (`27.8`) |
| └ Cortex W4 | `52.3 KB` / `1.3 KB` | `6.65e-2` / `0.996437` | `2.94 / 2.99 µs` (`19.7`) | **`49.70×`** | `5.28 / 5.63 µs` (`115.1`) | **`63.30×`** | `0.83 / 1.99 µs` (`23.9`) |
| **SimBaFilm ReluSq `B=1`** Stock Burn FP32 | `180.2 KB` / `null` | `2.41e-7` / `1.000000` | `142.76 / 149.42 µs` (`302.3`) | `1.00×` | `333.53 / 571.60 µs` (`516.4`) | `1.00×` | `180.24 / 618.49* µs` (`201.3`) |
| └ Cortex FP32 | `184.3 KB` / `1.0 KB` | `3.54e-7` / `1.000000` | `3.41 / 3.52 µs` (`14.4`) | **`41.91×`** | `4.37 / 5.14 µs` (`38.0`) | **`76.37×`** | `1.37 / 3.37 µs` (`4.4`) |
| └ Cortex W8-NNZ | `71.1 KB` / `1.3 KB` | `1.42e-2` / `0.999851` | `2.59 / 2.66 µs` (`29.0`) | **`55.10×`** | `4.16 / 4.42 µs` (`74.1`) | **`80.16×`** | `0.83 / 1.77 µs` (`21.7`) |
| └ Cortex W4-NNZ | `52.3 KB` / `1.3 KB` | `8.28e-2` / `0.994523` | `2.66 / 2.74 µs` (`11.1`) | **`53.72×`** | `5.24 / 5.55 µs` (`22.0`) | **`63.66×`** | `0.86 / 1.86 µs` (`6.2`) |
| **SimBaFilm GELU `B=64`** Stock Burn FP32 | `180.2 KB` / `null` | `3.37e-7` / `1.000000` | `567.80 / 589.65 µs` (`1202.0`) | `1.00×` | `1196.30 / 1765.90 µs` (`1502.4`) | `1.00×` | `297.00 / 1002.30* µs` (`744.3`) |
| └ Cortex FP32 | `184.3 KB` / `65.5 KB` | `3.44e-7` / `1.000000` | `143.23 / 146.10 µs` (`148.1`) | **`3.96×`** | `179.83 / 188.22 µs` (`191.0`) | **`6.65×`** | `31.08 / 97.36 µs` (`41.6`) |
| └ Cortex W8 | `71.1 KB` / `82.4 KB` | `1.36e-2` / `0.999873` | `158.86 / 161.50 µs` (`162.2`) | **`3.57×`** | `175.75 / 185.15 µs` (`183.0`) | **`6.81×`** | `21.77 / 68.02 µs` (`31.2`) |
| └ Cortex W4 | `52.3 KB` / `82.4 KB` | `8.92e-2` / `0.994438` | `135.15 / 137.74 µs` (`139.2`) | **`4.20×`** | `205.72 / 217.82 µs` (`222.4`) | **`5.82×`** | `25.10 / 103.57 µs` (`39.6`) |
| **SimBaFilm ReluSq `B=64`** Stock Burn FP32 | `180.2 KB` / `null` | `4.06e-7` / `1.000000` | `407.07 / 419.03 µs` (`772.4`) | `1.00×` | `871.60 / 1236.60 µs` (`1829.1`) | `1.00×` | `462.50 / 1008.06* µs` (`653.6`) |
| └ Cortex FP32 | `184.3 KB` / `65.5 KB` | `3.92e-7` / `1.000000` | `118.13 / 119.64 µs` (`123.6`) | **`3.45×`** | `157.01 / 160.84 µs` (`169.9`) | **`5.55×`** | `25.73 / 116.65 µs` (`30.4`) |
| └ Cortex W8-NNZ | `71.1 KB` / `82.4 KB` | `1.68e-2` / `0.999801` | `134.85 / 136.74 µs` (`139.8`) | **`3.02×`** | `158.27 / 166.09 µs` (`170.0`) | **`5.51×`** | `20.10 / 42.60 µs` (`22.3`) |
| └ Cortex W4-NNZ | `52.3 KB` / `82.4 KB` | `1.10e-1` / `0.991563` | `114.59 / 116.18 µs` (`122.8`) | **`3.55×`** | `200.36 / 212.88 µs` (`221.7`) | **`4.35×`** | `26.18 / 60.26 µs` (`28.3`) |
| **SimBaV2 GELU `B=1`** Stock Burn FP32 | `178.9 KB` / `null` | `3.48e-8` / `1.000000` | `186.10 / 248.78 µs` (`577.2`) | `1.00×` | `381.70 / 754.90 µs` (`1212.5`) | `1.00×` | `135.70 / 227.70* µs` (`2081.6`) |
| └ Cortex FP32 | `183.0 KB` / `1.4 KB` | `3.60e-8` / `1.000000` | `3.86 / 3.92 µs` (`8.2`) | **`48.15×`** | `4.85 / 6.09 µs` (`33.1`) | **`78.63×`** | `1.43 / 6.19 µs` (`6.3`) |
| └ Cortex W8 | `69.8 KB` / `1.7 KB` | `1.37e-3` / `0.999927` | `3.04 / 3.09 µs` (`5.0`) | **`61.14×`** | `4.58 / 4.83 µs` (`13.5`) | **`83.26×`** | `0.90 / 4.69 µs` (`4.4`) |
| └ Cortex W4 | `51.0 KB` / `1.7 KB` | `7.44e-3` / `0.998063` | `3.01 / 3.05 µs` (`5.2`) | **`61.85×`** | `5.43 / 5.71 µs` (`11.4`) | **`70.27×`** | `0.84 / 3.13 µs` (`4.2`) |
| **SimBaV2 ReluSq `B=1`** Stock Burn FP32 | `178.9 KB` / `null` | `3.76e-8` / `1.000000` | `179.68 / 244.74 µs` (`322.0`) | `1.00×` | `371.20 / 705.03 µs` (`572.6`) | `1.00×` | `193.50 / 1820.10* µs` (`215.3`) |
| └ Cortex FP32 | `183.0 KB` / `1.4 KB` | `3.99e-8` / `1.000000` | `3.44 / 3.49 µs` (`6.9`) | **`52.17×`** | `4.45 / 4.93 µs` (`14.8`) | **`83.44×`** | `1.40 / 6.84 µs` (`4.5`) |
| └ Cortex W8-NNZ | `69.8 KB` / `1.7 KB` | `1.10e-3` / `0.999967` | `2.65 / 2.69 µs` (`22.8`) | **`67.81×`** | `4.31 / 4.73 µs` (`54.8`) | **`86.04×`** | `0.92 / 2.87 µs` (`22.9`) |
| └ Cortex W4-NNZ | `51.0 KB` / `1.7 KB` | `1.11e-2` / `0.996046` | `2.71 / 2.74 µs` (`5.5`) | **`66.21×`** | `5.36 / 5.70 µs` (`12.4`) | **`69.23×`** | `0.97 / 2.27 µs` (`6.7`) |
| **SimBaV2 GELU `B=64`** Stock Burn FP32 | `178.9 KB` / `null` | `3.76e-8` / `1.000000` | `707.75 / 728.65 µs` (`1106.8`) | `1.00×` | `1603.00 / 2356.50 µs` (`1783.6`) | `1.00×` | `614.13 / 1929.63* µs` (`517.8`) |
| └ Cortex FP32 | `183.0 KB` / `90.4 KB` | `3.43e-8` / `1.000000` | `144.80 / 147.56 µs` (`150.1`) | **`4.89×`** | `186.07 / 190.12 µs` (`199.3`) | **`8.62×`** | `31.05 / 68.28 µs` (`29.9`) |
| └ Cortex W8 | `69.8 KB` / `107.3 KB` | `1.21e-3` / `0.999938` | `161.79 / 164.77 µs` (`165.1`) | **`4.37×`** | `188.35 / 198.25 µs` (`196.7`) | **`8.51×`** | `23.03 / 44.82 µs` (`22.8`) |
| └ Cortex W4 | `51.0 KB` / `107.3 KB` | `7.90e-3` / `0.997427` | `138.11 / 140.12 µs` (`141.6`) | **`5.12×`** | `221.46 / 257.14 µs` (`234.5`) | **`7.24×`** | `25.29 / 58.38 µs` (`20.7`) |
| **SimBaV2 ReluSq `B=64`** Stock Burn FP32 | `178.9 KB` / `null` | `3.62e-8` / `1.000000` | `598.85 / 621.80 µs` (`750.3`) | `1.00×` | `1273.90 / 1789.40 µs` (`2405.7`) | `1.00×` | `690.70 / 3215.40* µs` (`991.6`) |
| └ Cortex FP32 | `183.0 KB` / `90.4 KB` | `3.32e-8` / `1.000000` | `119.94 / 121.26 µs` (`125.4`) | **`4.99×`** | `167.20 / 173.48 µs` (`285.4`) | **`7.62×`** | `27.72 / 195.17 µs` (`50.5`) |
| └ Cortex W8-NNZ | `69.8 KB` / `107.3 KB` | `1.11e-3` / `0.999950` | `137.61 / 139.32 µs` (`142.2`) | **`4.35×`** | `171.27 / 181.72 µs` (`286.2`) | **`7.44×`** | `24.38 / 99.03 µs` (`32.0`) |
| └ Cortex W4-NNZ | `51.0 KB` / `107.3 KB` | `7.44e-3` / `0.997734` | `117.53 / 119.00 µs` (`124.5`) | **`5.10×`** | `214.98 / 226.22 µs` (`372.9`) | **`5.93×`** | `29.69 / 115.73 µs` (`32.6`) |

### 3.2 Wide MLP (`768 → 1344 → 32`, Dense & Sparse `75%/85%/95%`) + `192 → 512` NNZ Sparsity Sweep

In the sparse `768→1344→32` benchmark, `cortex_w8_dense` and `cortex_w8_nnz` share the **exact same FP32 output head** and produce **0-ULP bit-identical outputs** (`cos = 0.999983 / 0.999966 / 0.999981`). Stock Burn allocates `39–41` blocks/call (`4.33–4.70 MB`); CortexCore allocates **`0`**.

| Workload & Variant | Model / Scratch RAM | Parity (`MAE` / `cos`) | i5-12600K `p50/p95` (`cold`) | i5 vs Burn | Xeon 4110 `p50/p95` (`cold`) | Xeon vs Burn | Ryzen 9800X3D `p50/p95` (`cold`) |
|---|---|---|---:|---:|---:|---:|---:|
| **Wide Dense `B=1`** Stock Burn FP32 | `4.31 MB` / `null` | `2.65e-7` / `1.000000` | `1810.80 / 1896.80 µs` (`2501.6`) | `1.00×` | `5312.60 / 7502.00 µs` (`6975.1`) | `1.00×` | `8554.00 / 23171.20* µs` (`20277.9`) |
| └ Cortex FP32 | `4.48 MB` / `10.8 KB` | `2.37e-7` / `1.000000` | `105.63 / 108.58 µs` (`226.6`) | **`17.14×`** | `299.00 / 307.03 µs` (`412.5`) | **`17.77×`** | `38.28 / 106.81 µs` (`152.3`) |
| └ Cortex W8 | `1.39 MB` / `12.1 KB` | `2.44e-3` / `0.999981` | `41.89 / 43.03 µs` (`65.4`) | **`43.23×`** | `68.85 / 101.25 µs` (`138.5`) | **`77.16×`** | `11.02 / 27.99 µs` (`29.8`) |
| └ Cortex W4 | `935.6 KB` / `12.1 KB` | `2.82e-2` / `0.997627` | `37.28 / 38.23 µs` (`53.7`) | **`48.57×`** | `54.84 / 57.30 µs` (`102.8`) | **`96.88×`** | `6.60 / 13.86 µs` (`24.9`) |
| **Wide Dense `B=16`** Stock Burn FP32 | `4.31 MB` / `null` | `2.85e-7` / `1.000000` | `2147.40 / 2340.20 µs` (`2893.4`) | `1.00×` | `6301.90 / 8796.20 µs` (`7949.1`) | `1.00×` | `14459.40 / 23773.90* µs` (`22034.3`) |
| └ Cortex FP32 | `4.48 MB` / `172.0 KB` | `1.81e-7` / `1.000000` | `708.85 / 724.40 µs` (`833.4`) | **`3.03×`** | `881.00 / 1110.30 µs` (`1625.3`) | **`7.15×`** | `135.16 / 320.21 µs` (`1564.7`) |
| └ Cortex W8 | `1.39 MB` / `194.2 KB` | `2.94e-3` / `0.999952` | `646.80 / 660.10 µs` (`669.2`) | **`3.32×`** | `608.10 / 647.65 µs` (`1043.5`) | **`10.36×`** | `43.49 / 145.89 µs` (`89.5`) |
| └ Cortex W4 | `935.6 KB` / `194.2 KB` | `2.20e-2` / `0.997362` | `485.00 / 493.63 µs` (`505.4`) | **`4.43×`** | `682.60 / 716.55 µs` (`1162.0`) | **`9.23×`** | `51.03 / 188.42 µs` (`99.6`) |
| **Wide Sparse 75% `B=1`** W8-Dense → **W8-NNZ** | `1.22 MB` / `6.8 KB` | `4.11e-3` / `0.999983` | `80.10 → 53.92 µs` (**`1.49×`**) | **`33.71×`** | `133.87 → 105.37 µs` (**`1.27×`**) | **`52.54×`** | `31.30 → 23.52 µs` (**`1.33×`**) |
| **Wide Sparse 85% `B=1`** W8-Dense → **W8-NNZ** | `1.22 MB` / `6.8 KB` | `2.50e-3` / `0.999966` | `80.01 → 48.08 µs` (**`1.66×`**) | **`37.84×`** | `133.18 → 97.11 µs` (**`1.37×`**) | **`55.80×`** | `30.20 → 23.59 µs` (**`1.28×`**) |
| **Wide Sparse 95% `B=1`** W8-Dense → **W8-NNZ** | `1.22 MB` / `6.8 KB` | `1.62e-3` / `0.999981` | `80.05 → 46.28 µs` (**`1.73×`**) | **`39.25×`** | `134.10 → 95.45 µs` (**`1.40×`**) | **`58.53×`** | `31.29 → 22.74 µs` (**`1.38×`**) |
| **Wide Sparse 75% `B=16`** W8-Dense → **W8-NNZ** | `1.22 MB` / `108.2 KB` | `3.88e-3` / `0.999982` | `1276.90 → 854.40 µs` (**`1.49×`**) | **`2.62×`** | `1741.90 → 1570.60 µs` (**`1.11×`**) | **`3.93×`** | `408.30 → 391.40 µs` (`1.04×`) |
| **Wide Sparse 85% `B=16`** W8-Dense → **W8-NNZ** | `1.22 MB` / `108.2 KB` | `2.66e-3` / `0.999982` | `1276.20 → 789.80 µs` (**`1.62×`**) | **`2.76×`** | `1844.50 → 1622.20 µs` (**`1.14×`**) | **`3.77×`** | `390.20 → 371.20 µs` (`1.05×`) |
| **Wide Sparse 95% `B=16`** W8-Dense → **W8-NNZ** | `1.22 MB` / `108.2 KB` | `1.40e-3` / `0.999982` | `1275.60 → 731.15 µs` (**`1.74×`**) | **`2.92×`** | `1748.80 → 1461.50 µs` (**`1.20×`**) | **`4.34×`** | `370.57 → 343.47 µs` (`1.08×`) |

#### `192 → 512` `B=1` NNZ Activation-Sparsity Sweep (`W8`: `104.4 KB`, `W4`: `59.4 KB`, `376 B` scratch, `0` allocs)

Stock Burn `FP32` baseline on `192→512`: i5 `87.36–243.77 µs`, Xeon `220.83–827.10 µs` (`395.3 KB` RAM, `18` allocs / `398.4 KB`/call). W8-NNZ and W4-NNZ are **0-ULP bit-exact** against their dense counterparts (`W8 cos >= 0.999977`, `W4 cos >= 0.997240`).

| Pattern & Sparsity | i5-12600K W8 Dense→NNZ (`ratio`) | i5-12600K W4 Dense→NNZ (`ratio`) | Xeon 4110 W8 Dense→NNZ (`ratio`) | Xeon 4110 W4 Dense→NNZ (`ratio`) | Ryzen 9800X3D W8 Dense→NNZ (`ratio`) | Ryzen 9800X3D W4 Dense→NNZ (`ratio`) |
|---|---:|---:|---:|---:|---:|---:|
| **Clustered `0%`** | `3.71 → 3.74 µs` (`0.99×`) | `3.39 → 3.46 µs` (`0.98×`) | `2.66 → 2.73 µs` (`0.98×`) | `3.47 → 3.56 µs` (`0.97×`) | `0.71 → 0.73 µs` (`0.96×`) | `0.60 → 0.68 µs` (`0.88×`) |
| **Clustered `50%`** | `3.71 → 1.89 µs` (**`1.96×`**) | `3.39 → 3.38 µs` (`1.00×`) | `2.66 → 1.75 µs` (**`1.53×`**) | `3.48 → 4.58 µs` (`0.76×`) | `0.70 → 0.36 µs` (**`1.94×`**) | `0.58 → 0.58 µs` (`1.01×`) |
| **Clustered `75%`** | `3.71 → 1.09 µs` (**`3.40×`**) | `3.39 → 2.41 µs` (**`1.41×`**) | `2.67 → 1.08 µs` (**`2.47×`**) | `3.46 → 3.34 µs` (`1.03×`) | `0.69 → 0.20 µs` (**`3.41×`**) | `0.53 → 0.44 µs` (**`1.21×`**) |
| **Clustered `90%`** | `3.71 → 0.64 µs` (**`5.78×`**) | `3.40 → 1.71 µs` (**`1.99×`**) | `2.68 → 0.69 µs` (**`3.89×`**) | `3.44 → 2.49 µs` (**`1.38×`**) | `0.69 → 0.15 µs` (**`4.69×`**) | `0.53 → 0.30 µs` (**`1.76×`**) |
| **Clustered `95%`** | `3.71 → 0.49 µs` (**`7.50×`**) | `3.39 → 1.16 µs` (**`2.91×`**) | `2.68 → 0.55 µs` (**`4.91×`**) | `3.45 → 1.70 µs` (**`2.04×`**) | `0.70 → 0.13 µs` (**`5.33×`**) | `0.59 → 0.23 µs` (**`2.50×`**) |
| **Clustered `100%`** | `3.66 → 0.22 µs` (**`16.45×`**) | `3.34 → 0.47 µs` (**`7.19×`**) | `2.63 → 0.46 µs` (**`5.74×`**) | `3.39 → 0.86 µs` (**`3.94×`**) | `0.73 → 0.10 µs` (**`7.06×`**) | `0.58 → 0.11 µs` (**`5.13×`**) |
| **i.i.d. `75%`** | `3.71 → 2.81 µs` (**`1.32×`**) | `3.40 → 3.46 µs` (`0.98×`) | `2.66 → 2.39 µs` (**`1.11×`**) | `3.46 → 3.59 µs` (`0.96×`) | `0.71 → 0.52 µs` (**`1.37×`**) | `0.60 → 0.61 µs` (`0.99×`) |
| **i.i.d. `90%`** | `3.71 → 1.17 µs` (**`3.18×`**) | `3.40 → 2.73 µs` (**`1.24×`**) | `2.66 → 1.13 µs` (**`2.35×`**) | `3.42 → 3.82 µs` (`0.90×`) | `0.66 → 0.21 µs` (**`3.11×`**) | `0.51 → 0.46 µs` (**`1.12×`**) |
| **i.i.d. `95%`** | `3.71 → 1.00 µs` (**`3.70×`**) | `3.39 → 2.12 µs` (**`1.60×`**) | `2.70 → 1.00 µs` (**`2.68×`**) | `3.41 → 2.98 µs` (**`1.14×`**) | `0.68 → 0.20 µs` (**`3.33×`**) | `0.54 → 0.37 µs` (**`1.46×`**) |
| **i.i.d. `100%`** | `3.66 → 0.22 µs` (**`16.47×`**) | `3.34 → 0.47 µs` (**`7.18×`**) | `2.60 → 0.44 µs` (**`5.93×`**) | `3.37 → 0.86 µs` (**`3.91×`**) | `0.71 → 0.10 µs` (**`7.05×`**) | `0.50 → 0.13 µs` (**`3.98×`**) |

### 3.3 `Spatial2d` Stencil & Conservative-Flux Fields (Post-Wave-46B 4-Row Strip Streaming)

Wave 46B's lifetime-bounded 4-row strip streaming slashes `256×256×16` `ConservativeFlux` scratch from **`26.00 → 4.59 MiB` (`-82.3%`)** on W8/W4 and **`20.00 → 4.50 MiB` (`-77.5%`)** on FP32 while keeping **`0` steady-state allocations** (vs `169–288` allocations totaling **`395 KB – 197.3 MB`** per call in Stock Burn `Spatial2dBurn<NdArray>`).

| Workload & Variant | Model / Scratch RAM (Post-46B) | Parity (`MAE` / `cos`) | i5-12600K `p50/p95` (`cold`) | i5 vs Burn | Xeon 4110 `p50/p95` (`cold`) | Xeon vs Burn | Ryzen 9800X3D `p50/p95` (`cold`) |
|---|---|---|---:|---:|---:|---:|---:|
| **`16×16×16` Direct** Stock Burn FP32 | `5.8 KB` / `null` (`395 KB`/call) | `7.65e-9` / `1.000000` | `420.95 / 447.45 µs` (`927.1`) | `1.00×` | `1577.00 / 2063.30 µs` (`4776.0`) | `1.00×` | `261.80 / 1980.60* µs` (`3235.1`) |
| └ Cortex FP32 / W8 / W4 | `11.9 / 4.5 / 4.4 KB` \| `20.7–22.8 KB` | `cos >= 0.999979` | `32.40 / 40.53 / 44.54 µs` | **`12.99 / 10.39 / 9.45×`** | `62.06 / 83.15 / 99.62 µs` | **`25.41 / 18.96 / 15.83×`** | `10.29 / 15.13 / 15.87 µs` |
| **`16×16×16` Flux** Stock Burn FP32 | `9.0 KB` / `null` (`798 KB`/call) | `5.03e-9` / `1.000000` | `451.05 / 502.30 µs` (`617.7`) | `1.00×` | `1687.90 / 2168.80 µs` (`2013.4`) | `1.00×` | `380.60 / 2636.80* µs` (`1607.7`) |
| └ Cortex FP32 / W8 / W4 | `12.1 / 5.8 / 5.7 KB` \| `49.4–55.6 KB` | `cos >= 0.999993` | `42.25 / 52.43 / 59.48 µs` | **`10.68 / 8.60 / 7.58×`** | `79.17 / 100.31 / 128.70 µs` | **`21.32 / 16.83 / 13.12×`** | `13.47 / 14.40 / 20.26 µs` |
| **`64×64×32` Direct** Stock Burn FP32 | `15.6 KB` / `null` (`12.1 MB`/call) | `9.54e-9` / `1.000000` | `10849.0 / 11212.8 µs` (`10784.9`) | `1.00×` | `22919.7 / 35121.9 µs` (`29479.2`) | `1.00×` | `96364.4 / 115826.9* µs` |
| └ Cortex FP32 / W8 / W4 | `23.8 / 10.0 / 8.8 KB` \| `549–558 KB` | `cos >= 0.999973` | `1058.4 / 1288.5 / 1204.0 µs` | **`10.25 / 8.42 / 9.01×`** | `2069.7 / 2420.2 / 2746.8 µs` | **`11.07 / 9.47 / 8.34×`** | `345.18 / 397.97 / 379.82 µs` |
| **`64×64×32` Flux** Stock Burn FP32 | `28.3 KB` / `null` (`24.7 MB`/call) | `6.96e-9` / `1.000000` | `12326.7 / 12854.9 µs` (`12491.3`) | `1.00×` | `31935.5 / 42694.8 µs` (`29757.9`) | `1.00×` | `6531.6 / 92714.7* µs` |
| └ Cortex FP32 / W8 / W4 | `32.4 / 14.2 / 11.3 KB` \| `787–812 KB` | `cos >= 0.999990` | `1602.9 / 1904.1 / 1704.9 µs` | **`7.69 / 6.47 / 7.23×`** | `2944.8 / 3113.9 / 3648.7 µs` | **`10.84 / 10.26 / 8.75×`** | `400.40 / 387.20 / 413.80 µs` |
| **`64×64×64` Direct** Stock Burn FP32 | `47.6 KB` / `null` (`24.3 MB`/call) | `1.13e-8` / `1.000000` | `21625.7 / 21920.6 µs` (`21457.4`) | `1.00×` | `48027.5 / 70415.9 µs` (`57016.9`) | `1.00×` | `117559.1 / 201779.4* µs` |
| └ Cortex FP32 | `47.6 KB` / `1.06 MiB` (`1,115,136 B`) | `2.23e-8` / `1.000000` | `2909.1 / 2943.2 µs` (`2992.1`) | **`7.43×`** | `4473.1 / 4738.5 µs` (`4567.1`) | **`10.74×`** | `811.30 / 2339.00 µs` (`2501.0`) |
| └ Cortex W8 | `24.1 KB` / `1.04 MiB` (`1,088,512 B`) | `5.29e-4` / `0.999999` | `3045.4 / 3087.8 µs` (`3095.6`) | **`7.10×`** | `4583.3 / 4822.2 µs` (`4625.4`) | **`10.48×`** | `615.30 / 1768.35 µs` (`1991.5`) |
| └ Cortex W4 | `20.0 KB` / `1.04 MiB` (`1,088,512 B`) | `3.35e-3` / `0.999974` | `2963.5 / 3041.3 µs` (`3006.8`) | **`7.30×`** | `5504.4 / 5756.4 µs` (`5531.4`) | **`8.73×`** | `685.15 / 1643.75 µs` (`587.1`) |
| **`64×64×64` Flux** Stock Burn FP32 | `97.5 KB` / `null` (`49.5 MB`/call) | `8.60e-9` / `1.000000` | `23801.3 / 24297.9 µs` (`24318.8`) | `1.00×` | `66780.6 / 75810.5 µs` (`61359.1`) | `1.00×` | `105081.8 / 155696.0* µs` |
| └ Cortex FP32 | `97.5 KB` / `1.50 MiB` (`1,573,888 B`) | `1.37e-8` / `1.000000` | `4823.6 / 4911.8 µs` (`4874.8`) | **`4.93×`** | `7409.8 / 7951.3 µs` (`7609.6`) | **`9.01×`** | `1389.60 / 2905.00 µs` (`2003.1`) |
| └ Cortex W8 | `38.7 KB` / `1.54 MiB` (`1,612,800 B`) | `3.33e-4` / `1.000000` | `5121.4 / 5180.5 µs` (`5147.3`) | **`4.65×`** | `6728.5 / 7028.0 µs` (`8002.6`) | **`9.93×`** | `870.60 / 2460.80 µs` (`793.0`) |
| └ Cortex W4 | `28.4 KB` / `1.54 MiB` (`1,612,800 B`) | `2.11e-3` / `0.999990` | `4518.1 / 4567.8 µs` (`4618.7`) | **`5.27×`** | `8076.4 / 8630.3 µs` (`8069.3`) | **`8.27×`** | `1120.70 / 1818.95 µs` (`1378.3`) |
| **`256×256×16` Direct** Stock Burn FP32 | `5.8 KB` / `null` (`96.6 MB`/call) | `8.48e-9` / `1.000000` | `99301.5 / 99741.7 µs` (`99733.3`) | `1.00×` | `217910.2 / 266601.9 µs` (`202832.1`) | `1.00×` | `1129853.6 / 1615621.6* µs` |
| └ Cortex FP32 | `11.9 KB` / `4.06 MiB` (`4,260,096 B`) | `2.08e-8` / `1.000000` | `7940.7 / 8034.1 µs` (`8156.3`) | **`12.51×`** | `11078.1 / 11576.0 µs` (`11418.5`) | **`19.67×`** | `2059.30 / 5617.40 µs` (`1993.8`) |
| └ Cortex W8 | `4.5 KB` / `4.09 MiB` (`4,292,864 B`) | `4.23e-4` / `1.000000` | `9357.4 / 9434.4 µs` (`9502.0`) | **`10.61×`** | `15355.7 / 15709.4 µs` (`15468.0`) | **`14.19×`** | `3144.30 / 6587.30 µs` (`3078.1`) |
| └ Cortex W4 | `4.4 KB` / `4.09 MiB` (`4,292,864 B`) | `3.38e-3` / `0.999973` | `11626.7 / 11700.4 µs` (`11726.4`) | **`8.54×`** | `20334.4 / 22777.6 µs` (`20484.6`) | **`10.72×`** | `3605.10 / 7442.30 µs` (`3646.4`) |
| **`256×256×16` Flux** Stock Burn FP32 | `9.0 KB` / `null` (`197.3 MB`/call) | `5.77e-9` / `1.000000` | `119748.0 / 119833.1 µs` (`119036.2`) | `1.00×` | `306485.1 / 356964.9 µs` (`286326.6`) | `1.00×` | `1085985.0 / 1913352.0* µs` |
| └ Cortex FP32 | `12.1 KB` / `4.50 MiB` (`4,718,848 B`) | `1.24e-8` / `1.000000` | `10488.8 / 10637.7 µs` (`10619.2`) | **`11.42×`** | `14954.1 / 17498.3 µs` (`14991.4`) | **`20.50×`** | `3115.60 / 6169.30 µs` (`2949.3`) |
| └ Cortex W8 | `5.8 KB` / `4.59 MiB` (`4,817,152 B`) | `2.43e-4` / `1.000000` | `12445.6 / 12573.7 µs` (`12630.9`) | **`9.62×`** | `19883.2 / 20272.4 µs` (`19581.5`) | **`15.41×`** | `3939.00 / 7556.70 µs` (`2654.8`) |
| └ Cortex W4 | `5.7 KB` / `4.59 MiB` (`4,817,152 B`) | `1.82e-3` / `0.999992` | `14921.5 / 15034.1 µs` (`15036.8`) | **`8.03×`** | `27539.4 / 28373.7 µs` (`26658.3`) | **`11.13×`** | `4746.70 / 7817.80 µs` (`3502.6`) |

### 3.4 `V4` Entity Transformer (`192 × 3`, Trunk + Value Head, `N=16` & `N=64`)

Stock Burn `V4Model<NdArray>` performs **`1,351–1,355` steady-state calling-thread allocations per call** (`12.04 MB` at `N=16`, `23.35 MB` at `N=64`); all CortexCore `V4` runtimes perform **`0` allocations (`0 B`)**.

| Workload & Variant | Model RAM (Kind) / Scratch | Parity (`MAE` / `cos`) | i5-12600K `p50/p95` (`cold`) | i5 vs Burn | Xeon 4110 `p50/p95` (`cold`) | Xeon vs Burn | Ryzen 9800X3D `p50/p95` (`cold`) |
|---|---|---|---:|---:|---:|---:|---:|
| **`V4 192×3 N=16`** Stock Burn FP32 | `6.29 MB` (`resident`) / `null` | `8.41e-8` / `1.000000` | `3211.20 / 3332.80 µs` (`5132.6`) | `1.00×` | `10793.80 / 13317.00 µs` (`12043.5`) | `1.00×` | `37121.30 / 47508.70* µs` (`47795.8`) |
| └ `CpuV4Net` FP32 | `12.75 MB` (`peak`) / `279.3 KB` | `5.55e-8` / `1.000000` | `934.20 / 954.55 µs` (`1163.4`) | **`3.44×`** | `1212.60 / 1487.50 µs` (`1512.7`) | **`8.90×`** | `180.48 / 514.64 µs` (`287.1`) |
| └ `CpuV4VnniNet` W8 | `1.87 MB` (`resident`) / `287.6 KB` | `2.50e-3` / `0.999956` | `886.60 / 905.30 µs` (`958.3`) | **`3.62×`** | `913.70 / 963.70 µs` (`1081.4`) | **`11.81×`** | **`72.87 / 181.53 µs`** (`165.4`) |
| └ `CpuV4W4Net` W4 | `1.17 MB` (`resident`) / `288.6 KB` | `2.33e-2` / `0.996023` | **`679.85 / 694.15 µs`** (`736.4`) | **`4.72×`** | `983.50 / 1048.80 µs` (`1100.0`) | **`10.97×`** | `80.64 / 228.37 µs` (`148.6`) |
| **`V4 192×3 N=64`** Stock Burn FP32 | `6.29 MB` (`resident`) / `null` | `1.92e-6` / `1.000000` | `8112.10 / 8908.60 µs` (`10103.0`) | `1.00×` | `23934.00 / 27572.50 µs` (`24432.6`) | `1.00×` | `99255.40 / 121568.80* µs` (`82990.2`) |
| └ `CpuV4Net` FP32 | `12.75 MB` (`peak`) / `1.08 MB` | `3.95e-8` / `1.000000` | `3766.90 / 3882.00 µs` (`3995.0`) | **`2.15×`** | `5023.50 / 5336.90 µs` (`6333.0`) | **`4.76×`** | `1077.55 / 2478.85 µs` (`849.8`) |
| └ `CpuV4VnniNet` W8 | `1.87 MB` (`resident`) / `1.11 MB` | `2.38e-3` / `0.999938` | `3769.60 / 3815.60 µs` (`3797.0`) | **`2.15×`** | `3750.50 / 3878.40 µs` (`3850.1`) | **`6.38×`** | **`380.37 / 1103.80 µs`** (`408.2`) |
| └ `CpuV4W4Net` W4 | `1.17 MB` (`resident`) / `1.12 MB` | `1.35e-2` / `0.998438` | **`2942.30 / 2997.10 µs`** (`2961.5`) | **`2.76×`** | `4165.20 / 4288.90 µs` (`4367.0`) | **`5.75×`** | `453.80 / 1140.50 µs` (`1911.1`) |

**Cross-ISA Architectural Insight**: On `Intel Core i5-12600K` (`Avx2` + `F16C`, no `AVX-512 VNNI`), `CpuV4W4Net` (`679.85 µs` `N=16`, `2,942.30 µs` `N=64`) outperforms `CpuV4VnniNet` W8 (`886.60 / 3,769.60 µs`) because 4-bit weights cut memory traffic in half (`1.17 MB` vs `1.87 MB`) while Wave 46A's F16C scale unpacking keeps compute light. On `AMD Ryzen 7 9800X3D` (`Avx512Vnni`), native 512-bit `vpdpbusd` makes W8 fastest (`72.87 µs` `N=16`, `380.37 µs` `N=64`).

---

## 4. Wave 46D: Clean-Room Multiresolution `HashGrid` + Tiny MLP

Measured on `AMD Ryzen 7 9800X3D` (FP32, 1T CPU inference; `burn-ndarray` training with `V4FusedAdamW`, `wd=1e-5`, `clip=1.0`, `600` steps, `batch=512`, `8,192` held-out test points). Default 3D `HashGrid` (`L=8, F=2, R0=8, g=2, log2_cap=14`) occupies **`831,568 B` (`0.793 MiB <= 1.0 MiB`)**. Warmed CPU `encode_into + CpuDenseNet` steady-state heap allocations: **`(0, 0)`** on both 2D (`B=64`) and 3D (`B=4096`).

> **GPU Training Scalability Caveat**: Training parity and convergence are verified on `burn-ndarray` (CPU). On GPU (`burn-cubecl`), `select_assign` backward currently scales serially per feature on large batches; GPU HashGrid training requires a dedicated scatter-add backward kernel before high-throughput GPU adoption.

### Held-Out Accuracy & Memory Footprint

| Task & Model | Logical Bytes | Resident Bytes | Held-Out L1 | Held-Out RMSE | Near-Surface L1 | IoU | Sign Acc | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Task 1 — 2D Procedural Material (3 ch)** | | | | | | | | |
| **`HashGrid(T=4K)+MLP32`** | **`112,684 B`** | **`126,636 B`** | **`0.05552`** | **`0.08559`** | — | — | — | `4.76 s` |
| `Fourier(8f)+MLP64×3` | `42,508 B` | `58,124 B` | `0.07235` | `0.10480` | — | — | — | `11.43 s` |
| `Fourier(8f)+MLP128×3` | `150,540 B` | `181,772 B` | `0.06242` | `0.09337` | — | — | — | `3.33 s` |
| *Delta vs Equal/Larger-Byte `Fourier-128`* | **`-25.1%`** | **`-30.3%`** | **`-11.1%`** | **`-8.3%`** | — | — | — | — |
| **Task 2 — 3D CSG/SDF (`box ∪ sphere \ torus \ hole`)** | | | | | | | | |
| **`HashGrid(T=2K)+MLP32`** | **`100,196 B`** | **`114,404 B`** | **`0.00730`** | **`0.00983`** | **`0.00606`** | **`95.36%`** | **`99.58%`** | `9.42 s` |
| `Fourier(8f)+MLP64×3` | `46,084 B` | `62,212 B` | `0.01424` | `0.01875` | `0.01526` | `85.57%` | `98.62%` | `13.02 s` |
| `Fourier(8f)+MLP128×3` | `157,700 B` | `189,956 B` | `0.01346` | `0.01786` | `0.01462` | `85.41%` | `98.60%` | `19.37 s` |
| *Delta vs Equal/Larger-Byte `Fourier-128`* | **`-36.5%`** | **`-39.8%`** | **`-45.8%`** | **`-45.0%`** | **`-58.5%`** | **`+9.95 pp`** | **`+0.98 pp`** | — |

### Single-Thread CPU Throughput (`AMD Ryzen 7 9800X3D`, FP32, End-to-End & Encoder-Only)

| Task & Batch | `HG-Enc` (`µs`) | **`HG+MLP32` (`µs`)** | **`HG+MLP32` (`Mpts/s`)** | `F-Enc` (`µs`) | `F-MLP64` (`µs` / `Mpts/s`) | `F-MLP128` (`µs` / `Mpts/s`) | **Speedup vs `F64`** | **Speedup vs `F128`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D Material `B=1`** | `0.06` | **`0.24`** | **`4.14`** | `0.20` | `1.03` / `0.97` | `1.58` / `0.63` | **`4.28×`** | **`6.55×`** |
| **2D Material `B=64`** | `2.29` | **`10.23`** | **`6.26`** | `11.85` | `39.62` / `1.62` | `65.19` / `0.98` | **`3.87×`** | **`6.37×`** |
| **2D Material `B=4096`** | `134.38` | **`618.02`** | **`6.63`** | `1322.52` | `2691.56` / `1.52` | `6572.91` / `0.62` | **`4.36×`** | **`10.64×`** |
| **2D Material `B=16384`** | `631.88` | **`2618.80`** | **`6.26`** | `5011.13` | `9731.14` / `1.68` | `33535.16` / `0.49` | **`3.72×`** | **`12.81×`** |
| **2D Material `B=65536`** | `2297.51` | **`11265.77`** | **`5.82`** | `19857.55` | `41292.32` / `1.59` | `91581.91` / `0.72` | **`3.67×`** | **`8.13×`** |
| **3D CSG/SDF `B=1`** | `0.13` | **`0.70`** | **`1.42`** | `0.17` | `1.79` / `0.56` | `2.51` / `0.40` | **`2.55×`** | **`3.57×`** |
| **3D CSG/SDF `B=64`** | `6.77` | **`23.58`** | **`2.71`** | `9.46` | `69.38` / `0.92` | `95.51` / `0.67` | **`2.94×`** | **`4.05×`** |
| **3D CSG/SDF `B=4096`** | `454.03` | **`1415.04`** | **`2.89`** | `1476.99` | `5552.29` / `0.74` | `7089.06` / `0.58` | **`3.92×`** | **`5.01×`** |
| **3D CSG/SDF `B=16384`** | `2389.23` | **`6850.99`** | **`2.39`** | `8308.77` | `20594.14` / `0.80` | `28962.76` / `0.57` | **`3.01×`** | **`4.23×`** |
| **3D CSG/SDF `B=65536`** | `12778.74` | **`24631.56`** | **`2.66`** | `38664.45` | `78721.60` / `0.83` | `66233.81` / `0.99` | **`3.20×`** | **`2.69×`** |

---

## 5. GPU Status & Pending Validation

### Verified `NVIDIA GeForce RTX 5070 Ti` Results (Cited from [`OPTIMIZATIONS.md`](./OPTIMIZATIONS.md))
- **Wave 43A — Portable WGPU / Vulkan SPIR-V Sparse Grouped `V4MoeModel` (`192×3, K=8, top_k=2`)**:
  - Full training: **`1.20–1.29×`** faster (`123.15 → 97.41 ms` at `512×64×16` static); full inference: **`1.52–1.81×`** faster (`27.81 → 15.53 ms` static, `28.29 → 15.65 ms` smolgen); isolated routed FFN **`3.88–4.00×`** (`97.1%–100.1%` of dense `cubek` FP32 GF/s).
  - Separate-process CubeCL reserved VRAM (`B=512, N=64, A=16`): **`5,428.7 → 2,628.2 MiB` (`-2.73 GiB / -51.6% / 2.07×` lower**; cumulative **`4.89×` lower / `-10.0 GiB`** vs pre-Wave-39B).
  - **Portable SPIR-V Discipline**: `0 plane_*` subgroup intrinsics, `0` float atomics, `0` host readbacks, `<= 12.6 KiB` SMEM (`<= 16 KiB` WebGPU floor), centralized `WgpuKernelCaps` dispatch guards (Wave 46E) covering all 7 fused kernel families.
- **Wave 43B — Native Blackwell `sm_120a` FP8 (`e4m3`) & MXFP8 (`ue8m0`) MMA Spike**:
  - Prepacked GEMM: **`1.84–3.04×`** vs Burn/cubek `BF16` (up to **`76.7 TF/s`** vs `41.7 TF/s`); conversion-inclusive inference (`FP8-ActQ`): **`1.23–1.90×` (`1.45×` geomean)**; dynamic training (`FP8` / `MXFP8`): **`1.34–1.35×` geomean**; 1-tile `16×8×32` **`0.000e0`** bit-exact vs CPU FP8/MXFP8 reference.
- **Wave 44D — Next-Gen Training Toolkit (`C-AdamW` + `CWD`, `WsdLrSchedule`, `DAPO`, Karras `PowerEmaBank`)**:
  - 5-seed matched-budget bake-off (`V4Model 32×2`): `C-AdamW` / `C-AdamW+CWD` cut val loss **`-17.8% / -17.9%`** (`>3.6σ`, `5/5` vs `4/5` solved) at ~0% wall overhead; live RTX 5070 Ti CUDA & WGPU parity verified.

### Pending Hardware Validations (Explicitly Unclaimed)
- **AMD RDNA4 WGPU / Vulkan Peer Run**: Portable SPIR-V source and `WgpuKernelCaps` guards (Wave 46E) are validated statically and via 6 synthetic device-profile boundary unit tests; live AMD RDNA4 WGPU execution metrics await an external peer hardware run and are never inferred from NVIDIA Vulkan results.
- **Wave 45A Blackwell FP8 Production Integration & Wave 45B/46E Live RTX 5070 Ti WGPU Re-Run**: Queued behind active GPU training runs; all Wave 45B/45C/46E CUDA & WGPU code compiles cleanly with `-D warnings` and passes CPU/synthetic capability tests.
