//! Wave 46C — Clean-Room Competitive Benchmark Harness
//! (CortexCore vs Independent Stock Burn 0.21 NdArray + Canonical Fixture Export).
//!
//! Run:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p cortex-nn --features burn-ndarray --example wave46_compete -- --mode all --backend native
//!   cargo run --release -p cortex-nn --example wave46_compete -- --mode dense --backend scalar

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cortex_env::SplitMix64;
use cortex_nn::dense_net::DenseActivation;
use cortex_nn::math::gelu_f32;
use cortex_nn::spatial2d::Spatial2dStepMode;
use cortex_nn::{
    CpuDenseNet, CpuSpatial2dNet, CpuV4Net, CpuV4Scratch, CpuV4Value, CpuV4VnniNet,
    CpuV4VnniScratch, CpuV4W4Net, CpuV4W4Scratch, DenseArch, DenseConfig, DenseQuantMode,
    PairBiasSpec, QuantLinearScratch, QuantLinearW4, QuantLinearW8, SimdTier, Spatial2dBoundary,
    Spatial2dConfig, Spatial2dQuantMode, V4Config, VnniBackend, active_tier, active_vnni_backend,
    has_avx2_u7,
};

// ---------------------------------------------------------------------------
// Global Counting Allocator (inactive during timing, active during alloc audit)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

fn record_alloc(bytes: usize) {
    let _ = TRACK.try_with(|cell| {
        if let Some((cnt, tot)) = cell.get() {
            cell.set(Some((cnt + 1, tot + bytes)));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn track_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK.with(|c| c.set(Some((0, 0))));
    let res = f();
    let (cnt, bytes) = TRACK.with(|c| c.replace(None).unwrap());
    (res, cnt, bytes)
}

// ---------------------------------------------------------------------------
// CLI & Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    All,
    Dense,
    Spatial,
    V4,
    Nnz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendSelect {
    Native,
    Avx2,
    Scalar,
}

impl BackendSelect {
    fn resolve(self) -> (SimdTier, VnniBackend, &'static str) {
        match self {
            Self::Native => (active_tier(), active_vnni_backend(), "native"),
            Self::Avx2 => {
                assert!(
                    matches!(active_tier(), SimdTier::Avx2 | SimdTier::Avx512),
                    "AVX2 not supported on this CPU"
                );
                assert!(has_avx2_u7(), "AVX2 VNNI emulation not supported on this CPU");
                (SimdTier::Avx2, VnniBackend::Avx2, "avx2")
            }
            Self::Scalar => (SimdTier::Scalar, VnniBackend::Scalar, "scalar"),
        }
    }
}

struct CliArgs {
    mode: BenchMode,
    backend: BackendSelect,
    json_out: Option<PathBuf>,
    export_fixtures: Option<PathBuf>,
}

fn parse_args() -> CliArgs {
    let mut mode = BenchMode::All;
    let mut backend = BackendSelect::Native;
    let mut json_out = None;
    let mut export_fixtures = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--mode" => {
                let val = it.next().expect("--mode requires a value");
                mode = match val.as_str() {
                    "all" => BenchMode::All,
                    "dense" => BenchMode::Dense,
                    "spatial" => BenchMode::Spatial,
                    "v4" => BenchMode::V4,
                    "nnz" => BenchMode::Nnz,
                    other => panic!("unsupported --mode {other} (use all|dense|spatial|v4|nnz)"),
                };
            }
            "--backend" => {
                let val = it.next().expect("--backend requires a value");
                backend = match val.as_str() {
                    "native" => BackendSelect::Native,
                    "avx2" => BackendSelect::Avx2,
                    "scalar" => BackendSelect::Scalar,
                    other => panic!("unsupported --backend {other} (use native|avx2|scalar)"),
                };
            }
            "--json-out" => {
                json_out = Some(PathBuf::from(it.next().expect("--json-out requires a path")));
            }
            "--export-fixtures" => {
                export_fixtures = Some(PathBuf::from(
                    it.next().expect("--export-fixtures requires a directory"),
                ));
            }
            other => panic!("unknown argument: {other}"),
        }
    }
    CliArgs {
        mode,
        backend,
        json_out,
        export_fixtures,
    }
}

// ---------------------------------------------------------------------------
// Deterministic Generators, Parity Metrics, & Fixture Export
// ---------------------------------------------------------------------------

fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

fn gen_sparse_relu_sq(
    rng: &mut SplitMix64,
    rows: usize,
    in_dim: usize,
    sparsity: f32,
    clustered: bool,
) -> Vec<f32> {
    let mut x = vec![0.0f32; rows * in_dim];
    if sparsity >= 1.0 {
        return x;
    }
    for r in 0..rows {
        let row = &mut x[r * in_dim..(r + 1) * in_dim];
        if clustered {
            let mut k = 0usize;
            while k < in_dim {
                let active = sparsity <= 0.0 || rng.next_f32() >= sparsity;
                let end = (k + 4).min(in_dim);
                if active {
                    for slot in &mut row[k..end] {
                        let v = 0.05 + rng.next_f32() * 2.0;
                        *slot = v * v;
                    }
                }
                k = end;
            }
        } else {
            for slot in row.iter_mut() {
                if sparsity <= 0.0 || rng.next_f32() >= sparsity {
                    let v = 0.05 + rng.next_f32() * 2.0;
                    *slot = v * v;
                }
            }
        }
    }
    x
}

fn parity_metrics(cand: &[f32], golden: &[f32]) -> (f32, f32, f32) {
    assert_eq!(cand.len(), golden.len(), "output length mismatch");
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (i, (&a, &b)) in cand.iter().zip(golden.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite output at index {i}: cand={a}, golden={b}"
        );
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let mae = (sum_abs / cand.len().max(1) as f64) as f32;
    let cosine = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    };
    (max_abs, mae, cosine)
}

fn maybe_export_f32_blob(dir: Option<&Path>, name: &str, data: &[f32]) {
    if let Some(root) = dir {
        fs::create_dir_all(root).expect("create fixture dir");
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(root.join(format!("{name}.f32le")), bytes).expect("write fixture blob");
    }
}

// ---------------------------------------------------------------------------
// Interleaved 5-Round ABBA Benchmark Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BenchRow {
    suite: String,
    workload: String,
    variant: String,
    states_per_call: usize,
    cold_init_pack_ns: u64,
    cold_first_eval_ns: u64,
    warmups: usize,
    samples: usize,
    inner_reps: usize,
    p50_ns: f64,
    p95_ns: f64,
    ns_per_state: f64,
    states_per_s: f64,
    speedup_vs_baseline: f64,
    steady_allocs: usize,
    steady_alloc_bytes: usize,
    model_ram_bytes: usize,
    scratch_ram_bytes: usize,
    max_abs_err: f32,
    mae: f32,
    cosine_sim: f32,
}

struct Candidate<'a> {
    variant: String,
    assert_zero_alloc: bool,
    fp32_strict_parity: bool,
    cold_init_pack_ns: u64,
    model_ram_bytes: usize,
    scratch_ram_bytes: usize,
    eval_vec: Box<dyn FnMut() -> Vec<f32> + 'a>,
    run_once: Box<dyn FnMut() -> f32 + 'a>,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_abba_group(
    suite: &str,
    workload: &str,
    states_per_call: usize,
    golden: &[f32],
    candidates: &mut [Candidate<'_>],
) -> Vec<BenchRow> {
    assert!(!candidates.is_empty());
    let n = candidates.len();

    // 1. Cold first eval + Parity Gate BEFORE accepting any timing.
    let mut cold_first = vec![0u64; n];
    let mut parity = vec![(0.0f32, 0.0f32, 1.0f32); n];
    for (i, cand) in candidates.iter_mut().enumerate() {
        let t0 = Instant::now();
        let out = (cand.eval_vec)();
        cold_first[i] = t0.elapsed().as_nanos() as u64;
        let (max_err, mae, cos) = parity_metrics(&out, golden);
        if cand.fp32_strict_parity {
            assert!(
                max_err <= 1e-4,
                "PARITY GATE FAILED [{suite} / {workload} / {}]: max_abs_err={max_err} > 1e-4",
                cand.variant
            );
        } else {
            assert!(
                cos >= 0.85 || (mae < 1e-3 && max_err < 1e-2),
                "QUANT PARITY GATE FAILED [{suite} / {workload} / {}]: cos={cos:.4} mae={mae:.4}",
                cand.variant
            );
        }
        parity[i] = (max_err, mae, cos);
    }

    // 2. Probe single-eval time per candidate to choose adaptive warmup/sample budget.
    let mut warmups_per = vec![0usize; n];
    let mut samples_per_round = vec![0usize; n];
    let mut inner_reps = vec![1usize; n];
    const ROUNDS: usize = 5;

    for (i, cand) in candidates.iter_mut().enumerate() {
        // One quick untimed warmup before probe to skip lazy page faults.
        black_box((cand.run_once)());
        let tp = Instant::now();
        black_box((cand.run_once)());
        let probe_ns = tp.elapsed().as_nanos().max(1) as u64;

        let w = if probe_ns < 500_000 {
            100usize
        } else {
            (100_000_000u64 / probe_ns).clamp(5, 100) as usize
        };
        let reps = if probe_ns < 20_000 {
            (20_000u64 / probe_ns).clamp(1, 64) as usize
        } else {
            1usize
        };
        let sample_ns = probe_ns * reps as u64;
        // Fast ops: 200 samples/round * 5 rounds = 1,000 samples.
        // Slow ops: target >= 1.0s total (200ms/round across 5 ABBA rounds, min 2 samples/round).
        let spr = if probe_ns < 500_000 {
            200usize
        } else {
            (200_000_000u64 / sample_ns.max(1)).clamp(2, 200) as usize
        };

        warmups_per[i] = w;
        inner_reps[i] = reps;
        samples_per_round[i] = spr;

        // Warmup now.
        let mut sink = 0.0f32;
        for _ in 0..w {
            sink += (cand.run_once)();
        }
        black_box(sink);
    }

    // 3. Dedicated warmed allocation audit via CountingAlloc (strictly outside timed loop).
    let mut steady_allocs = vec![(0usize, 0usize); n];
    for (i, cand) in candidates.iter_mut().enumerate() {
        let audit_iters = if samples_per_round[i] >= 20 { 8usize } else { 2usize };
        let (sink, allocs, bytes) = track_allocs(|| {
            let mut s = 0.0f32;
            for _ in 0..audit_iters {
                s += (cand.run_once)();
            }
            s
        });
        black_box(sink);
        if cand.assert_zero_alloc {
            assert_eq!(
                (allocs, bytes),
                (0, 0),
                "ZERO-ALLOC GATE FAILED [{suite} / {workload} / {}]: observed ({allocs} allocs, {bytes} bytes)",
                cand.variant
            );
        }
        steady_allocs[i] = (allocs / audit_iters, bytes / audit_iters);
    }

    // 4. Five interleaved ABBA rounds (forward 0..n half-round, reverse n..0 half-round).
    let mut all_samples: Vec<Vec<f64>> = (0..n)
        .map(|i| Vec::with_capacity(ROUNDS * samples_per_round[i]))
        .collect();

    for _round in 0..ROUNDS {
        // A-pass: 0..n
        for i in 0..n {
            let half_a = samples_per_round[i].div_ceil(2);
            let reps = inner_reps[i];
            let cand = &mut candidates[i];
            let buf = &mut all_samples[i];
            for _ in 0..half_a {
                let t0 = Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..reps {
                    sink += (cand.run_once)();
                }
                let dt = t0.elapsed().as_nanos() as f64 / reps as f64;
                black_box(sink);
                buf.push(dt);
            }
        }
        // B-pass: (0..n).rev()
        for i in (0..n).rev() {
            let half_b = samples_per_round[i] / 2;
            let reps = inner_reps[i];
            let cand = &mut candidates[i];
            let buf = &mut all_samples[i];
            for _ in 0..half_b {
                let t0 = Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..reps {
                    sink += (cand.run_once)();
                }
                let dt = t0.elapsed().as_nanos() as f64 / reps as f64;
                black_box(sink);
                buf.push(dt);
            }
        }
    }

    let mut p50s = vec![0.0f64; n];
    let mut p95s = vec![0.0f64; n];
    for i in 0..n {
        all_samples[i].sort_by(f64::total_cmp);
        p50s[i] = percentile_sorted(&all_samples[i], 0.50);
        p95s[i] = percentile_sorted(&all_samples[i], 0.95);
    }
    let baseline_p50 = p50s[0].max(1e-9);

    let mut rows = Vec::with_capacity(n);
    for (i, cand) in candidates.iter().enumerate() {
        let ns_per_state = p50s[i] / states_per_call.max(1) as f64;
        let states_per_s = 1e9 / ns_per_state.max(1e-9);
        rows.push(BenchRow {
            suite: suite.to_string(),
            workload: workload.to_string(),
            variant: cand.variant.clone(),
            states_per_call,
            cold_init_pack_ns: cand.cold_init_pack_ns,
            cold_first_eval_ns: cold_first[i],
            warmups: warmups_per[i],
            samples: all_samples[i].len(),
            inner_reps: inner_reps[i],
            p50_ns: p50s[i],
            p95_ns: p95s[i],
            ns_per_state,
            states_per_s,
            speedup_vs_baseline: baseline_p50 / p50s[i].max(1e-9),
            steady_allocs: steady_allocs[i].0,
            steady_alloc_bytes: steady_allocs[i].1,
            model_ram_bytes: cand.model_ram_bytes,
            scratch_ram_bytes: cand.scratch_ram_bytes,
            max_abs_err: parity[i].0,
            mae: parity[i].1,
            cosine_sim: parity[i].2,
        });
    }
    rows
}

// ---------------------------------------------------------------------------
// Independent Raw Stock Burn 0.21 Baselines (burn-ndarray ONLY)
// ---------------------------------------------------------------------------

#[cfg(feature = "burn-ndarray")]
mod stock_burn {
    use burn_core::module::Param;
    use burn_core::tensor::activation::{gelu, relu, sigmoid};
    use burn_core::tensor::{Int, Tensor, TensorData};
    use burn_ndarray::{NdArray, NdArrayDevice};
    use burn_nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
    use cortex_nn::config::LAYER_NORM_EPS;
    use cortex_nn::dense_net::{DenseActivation, SIMBAV2_NORM_EPS};
    use cortex_nn::math::{hl_gauss_expectation, sigmoid_f32};
    use cortex_nn::{
        DenseArch, DenseConfig, Spatial2dBurn, Spatial2dConfig, V4Config, V4Model,
    };

    pub type BurnCpu = NdArray<f32>;

    fn load_linear(
        d_in: usize,
        d_out: usize,
        flat: &[f32],
        cursor: &mut usize,
        device: &NdArrayDevice,
    ) -> Linear<BurnCpu> {
        let mut lin = LinearConfig::new(d_in, d_out).init::<BurnCpu>(device);
        let w_len = d_in * d_out;
        let w_t = Tensor::<BurnCpu, 2>::from_data(
            TensorData::new(flat[*cursor..*cursor + w_len].to_vec(), [d_in, d_out]),
            device,
        );
        *cursor += w_len;
        let b_t = Tensor::<BurnCpu, 1>::from_data(
            TensorData::new(flat[*cursor..*cursor + d_out].to_vec(), [d_out]),
            device,
        );
        *cursor += d_out;
        lin.weight = Param::initialized(lin.weight.id, w_t);
        let b_id = lin.bias.as_ref().expect("bias").id;
        lin.bias = Some(Param::initialized(b_id, b_t));
        lin
    }

    fn load_layer_norm(
        dim: usize,
        flat: &[f32],
        cursor: &mut usize,
        device: &NdArrayDevice,
    ) -> LayerNorm<BurnCpu> {
        let mut ln = LayerNormConfig::new(dim)
            .with_epsilon(LAYER_NORM_EPS as f64)
            .init::<BurnCpu>(device);
        let g_t = Tensor::<BurnCpu, 1>::from_data(
            TensorData::new(flat[*cursor..*cursor + dim].to_vec(), [dim]),
            device,
        );
        *cursor += dim;
        let b_t = Tensor::<BurnCpu, 1>::from_data(
            TensorData::new(flat[*cursor..*cursor + dim].to_vec(), [dim]),
            device,
        );
        *cursor += dim;
        ln.gamma = Param::initialized(ln.gamma.id, g_t);
        let b_id = ln.beta.as_ref().expect("beta").id;
        ln.beta = Some(Param::initialized(b_id, b_t));
        ln
    }

    #[inline]
    fn apply_act(act: DenseActivation, x: Tensor<BurnCpu, 2>) -> Tensor<BurnCpu, 2> {
        match act {
            DenseActivation::Gelu => gelu(x),
            DenseActivation::ReluSq => {
                let r = relu(x);
                r.clone() * r
            }
        }
    }

    #[inline]
    fn l2_norm_rows(x: Tensor<BurnCpu, 2>) -> Tensor<BurnCpu, 2> {
        let scale = x.clone().abs().max_dim(1).clamp_min(1.0f32);
        let xs = x / scale.clone();
        let inv = scale.recip();
        let eps = inv.clone() * inv * SIMBAV2_NORM_EPS;
        let norm = ((xs.clone() * xs.clone()).sum_dim(1) + eps).sqrt();
        xs / norm
    }

    pub struct StockBurnMlpBody {
        act: DenseActivation,
        hidden: Vec<Linear<BurnCpu>>,
        head: Linear<BurnCpu>,
    }

    pub struct StockBurnSimBaFilmBody {
        h: usize,
        act: DenseActivation,
        in_proj: Linear<BurnCpu>,
        film: Option<Linear<BurnCpu>>,
        blocks: Vec<(LayerNorm<BurnCpu>, Linear<BurnCpu>, Linear<BurnCpu>)>,
        final_norm: LayerNorm<BurnCpu>,
        head: Linear<BurnCpu>,
    }

    pub struct StockBurnSimBaV2Body {
        h: usize,
        act: DenseActivation,
        c_shift: Tensor<BurnCpu, 2>,
        c_anchor: Tensor<BurnCpu, 2>,
        in_proj: Linear<BurnCpu>,
        film: Option<Linear<BurnCpu>>,
        blocks: Vec<(Linear<BurnCpu>, Linear<BurnCpu>, Tensor<BurnCpu, 2>)>,
        head: Linear<BurnCpu>,
    }

    pub enum StockBurnDense {
        Mlp(Box<StockBurnMlpBody>),
        SimBaFilm(Box<StockBurnSimBaFilmBody>),
        SimBaV2(Box<StockBurnSimBaV2Body>),
    }

    impl StockBurnDense {
        pub fn from_canonical_flat(cfg: DenseConfig, act: DenseActivation, flat: &[f32]) -> Self {
            let device = NdArrayDevice::Cpu;
            let mut cursor = 0usize;
            let h = cfg.hidden_dim;
            let wide = h * 2;
            let model = match cfg.arch {
                DenseArch::MlpGelu => {
                    let mut hidden = Vec::with_capacity(cfg.blocks);
                    for b_idx in 0..cfg.blocks {
                        let d_in = if b_idx == 0 { cfg.input_dim } else { h };
                        hidden.push(load_linear(d_in, h, flat, &mut cursor, &device));
                    }
                    let head = load_linear(h, cfg.output_dim, flat, &mut cursor, &device);
                    Self::Mlp(Box::new(StockBurnMlpBody { act, hidden, head }))
                }
                DenseArch::SimBaFilm => {
                    let in_proj = load_linear(cfg.input_dim, h, flat, &mut cursor, &device);
                    let film = (cfg.cond_dim > 0)
                        .then(|| load_linear(cfg.cond_dim, wide, flat, &mut cursor, &device));
                    let mut blocks = Vec::with_capacity(cfg.blocks);
                    for _ in 0..cfg.blocks {
                        let ln = load_layer_norm(h, flat, &mut cursor, &device);
                        let fc1 = load_linear(h, wide, flat, &mut cursor, &device);
                        let fc2 = load_linear(wide, h, flat, &mut cursor, &device);
                        blocks.push((ln, fc1, fc2));
                    }
                    let final_norm = load_layer_norm(h, flat, &mut cursor, &device);
                    let head = load_linear(h, cfg.output_dim, flat, &mut cursor, &device);
                    Self::SimBaFilm(Box::new(StockBurnSimBaFilmBody {
                        h,
                        act,
                        in_proj,
                        film,
                        blocks,
                        final_norm,
                        head,
                    }))
                }
                DenseArch::SimBaV2 => {
                    let c_shift = Tensor::<BurnCpu, 2>::from_data(
                        TensorData::new(vec![flat[cursor]], [1, 1]),
                        &device,
                    );
                    cursor += 1;
                    let c_anchor = Tensor::<BurnCpu, 2>::from_data(
                        TensorData::new(flat[cursor..cursor + h].to_vec(), [1, h]),
                        &device,
                    );
                    cursor += h;
                    let in_proj = load_linear(cfg.input_dim, h, flat, &mut cursor, &device);
                    let film = (cfg.cond_dim > 0)
                        .then(|| load_linear(cfg.cond_dim, wide, flat, &mut cursor, &device));
                    let mut blocks = Vec::with_capacity(cfg.blocks);
                    for _ in 0..cfg.blocks {
                        let fc1 = load_linear(h, wide, flat, &mut cursor, &device);
                        let fc2 = load_linear(wide, h, flat, &mut cursor, &device);
                        let alpha_logit = Tensor::<BurnCpu, 2>::from_data(
                            TensorData::new(vec![flat[cursor]], [1, 1]),
                            &device,
                        );
                        cursor += 1;
                        blocks.push((fc1, fc2, alpha_logit));
                    }
                    let head = load_linear(h, cfg.output_dim, flat, &mut cursor, &device);
                    Self::SimBaV2(Box::new(StockBurnSimBaV2Body {
                        h,
                        act,
                        c_shift,
                        c_anchor,
                        in_proj,
                        film,
                        blocks,
                        head,
                    }))
                }
            };
            assert_eq!(cursor, flat.len());
            model
        }

        pub fn forward(
            &self,
            x: Tensor<BurnCpu, 2>,
            cond: Option<Tensor<BurnCpu, 2>>,
        ) -> Tensor<BurnCpu, 2> {
            match self {
                Self::Mlp(body) => {
                    let mut cur = x;
                    for lin in &body.hidden {
                        cur = apply_act(body.act, lin.forward(cur));
                    }
                    body.head.forward(cur)
                }
                Self::SimBaFilm(body) => {
                    let [rows, _] = x.dims();
                    let h = body.h;
                    let mut cur = body.in_proj.forward(x);
                    if let (Some(fl), Some(c)) = (&body.film, cond) {
                        let f = fl.forward(c);
                        let gamma = f.clone().slice([0..rows, 0..h]);
                        let beta = f.slice([0..rows, h..(2 * h)]);
                        cur = (gamma + 1.0) * cur + beta;
                    }
                    for (ln, fc1, fc2) in &body.blocks {
                        let n = ln.forward(cur.clone());
                        let u = apply_act(body.act, fc1.forward(n));
                        cur = cur + fc2.forward(u);
                    }
                    body.head.forward(body.final_norm.forward(cur))
                }
                Self::SimBaV2(body) => {
                    let [rows, _] = x.dims();
                    let h = body.h;
                    let x_max = x.clone().abs().max_dim(1);
                    let c_max = body.c_shift.clone().abs().expand([rows, 1]);
                    let scale = Tensor::cat(vec![x_max, c_max], 1).max_dim(1).clamp_min(1.0f32);
                    let xs = x / scale.clone();
                    let cs = body.c_shift.clone() / scale.clone();
                    let inv = scale.recip();
                    let eps = inv.clone() * inv * SIMBAV2_NORM_EPS;
                    let denom = ((xs.clone() * xs.clone()).sum_dim(1)
                        + cs.clone() * cs.clone()
                        + eps)
                        .sqrt();
                    let mut cur = l2_norm_rows(
                        body.in_proj.forward(xs / denom.clone())
                            + (cs / denom) * body.c_anchor.clone(),
                    );
                    if let (Some(fl), Some(c)) = (&body.film, cond) {
                        let f = fl.forward(c);
                        let gamma = f.clone().slice([0..rows, 0..h]);
                        let beta = f.slice([0..rows, h..(2 * h)]);
                        cur = l2_norm_rows((gamma + 1.0) * cur + beta);
                    }
                    for (fc1, fc2, alpha_logit) in &body.blocks {
                        let u = apply_act(body.act, fc1.forward(cur.clone()));
                        let hh = l2_norm_rows(fc2.forward(u));
                        let alpha = sigmoid(alpha_logit.clone());
                        let one_minus = alpha.clone().neg().add_scalar(1.0);
                        cur = l2_norm_rows(cur * one_minus + hh * alpha);
                    }
                    body.head.forward(cur)
                }
            }
        }
    }

    pub fn build_stock_linear(
        w: &[f32],
        b: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> Linear<BurnCpu> {
        let device = NdArrayDevice::Cpu;
        let mut flat = Vec::with_capacity(w.len() + b.len());
        flat.extend_from_slice(w);
        flat.extend_from_slice(b);
        let mut cursor = 0usize;
        load_linear(in_dim, out_dim, &flat, &mut cursor, &device)
    }

    pub fn build_spatial2d(cfg: Spatial2dConfig, flat: &[f32]) -> Spatial2dBurn<BurnCpu> {
        let device = NdArrayDevice::Cpu;
        Spatial2dBurn::<BurnCpu>::new(cfg, &device)
            .load_from_fp32_weights(flat, &device)
            .expect("load spatial2d burn")
    }

    pub fn build_v4(cfg: V4Config, flat: &[f32]) -> V4Model<BurnCpu> {
        let device = NdArrayDevice::Cpu;
        V4Model::<BurnCpu>::new(cfg, &device)
            .load_weights_from_flat(flat, &device)
            .expect("load v4 burn")
    }

    pub fn tensor_2d(data: &[f32], rows: usize, cols: usize) -> Tensor<BurnCpu, 2> {
        Tensor::from_data(TensorData::new(data.to_vec(), [rows, cols]), &NdArrayDevice::Cpu)
    }

    pub fn tensor_3d(data: &[f32], d0: usize, d1: usize, d2: usize) -> Tensor<BurnCpu, 3> {
        Tensor::from_data(
            TensorData::new(data.to_vec(), [d0, d1, d2]),
            &NdArrayDevice::Cpu,
        )
    }

    pub fn tensor_3d_i32(data: &[u32], d0: usize, d1: usize, d2: usize) -> Tensor<BurnCpu, 3, Int> {
        let v: Vec<i32> = data.iter().map(|&c| c as i32).collect();
        Tensor::from_data(TensorData::new(v, [d0, d1, d2]), &NdArrayDevice::Cpu)
    }

    pub fn tensor_4d(
        data: &[f32],
        b: usize,
        h: usize,
        w: usize,
        c: usize,
    ) -> Tensor<BurnCpu, 4> {
        Tensor::from_data(
            TensorData::new(data.to_vec(), [b, h, w, c]),
            &NdArrayDevice::Cpu,
        )
    }

    pub fn eval_v4_decoded(
        model: &V4Model<BurnCpu>,
        ent: Tensor<BurnCpu, 3>,
        mask: Tensor<BurnCpu, 2>,
        pc: Tensor<BurnCpu, 3, Int>,
        goal: Tensor<BurnCpu, 2>,
    ) -> Vec<f32> {
        let trunk = model.forward_trunk(ent, mask, pc, Some(goal));
        let val = model.forward_value(&trunk);
        let hl = val.hl_logits.into_data().to_vec::<f32>().expect("hl");
        let mut out = vec![hl_gauss_expectation(&hl)];
        if let Some(ap) = val.aux_prob_logits {
            for logit in ap.into_data().to_vec::<f32>().expect("aux_p") {
                out.push(sigmoid_f32(logit));
            }
        }
        if let Some(as_) = val.aux_scalars {
            out.extend(as_.into_data().to_vec::<f32>().expect("aux_s"));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Suite 1: Dense (CodeDungeon Motion + ItemForge Dense)
// ---------------------------------------------------------------------------

fn run_dense_suite(
    tier: SimdTier,
    backend: VnniBackend,
    export_dir: Option<&Path>,
    rows_out: &mut Vec<BenchRow>,
) {
    // 1A. CodeDungeon Motion: 96 -> 64x2 -> 48, cond=16, SimBaFilm & SimBaV2, B=1 & B=64
    let cd_specs = [
        ("codedungeon_simba_film", DenseArch::SimBaFilm, 460101u64, 460102u64),
        ("codedungeon_simba_v2", DenseArch::SimBaV2, 460111u64, 460112u64),
    ];
    for (arch_name, arch, w_seed, x_seed) in cd_specs {
        let cfg = DenseConfig {
            arch,
            input_dim: 96,
            hidden_dim: 64,
            output_dim: 48,
            cond_dim: 16,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash(arch_name, 1),
        };
        let base = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, w_seed).expect("init");
        let flat = base.to_fp32_weights().expect("flat");
        maybe_export_f32_blob(export_dir, &format!("{arch_name}_weights"), &flat);

        for (act_tag, act) in [("gelu", DenseActivation::Gelu), ("relusq", DenseActivation::ReluSq)]
        {
            let mut x_rng = SplitMix64::new(x_seed);
            for &batch in &[1usize, 64usize] {
                let x = gen_vec(&mut x_rng, batch * cfg.input_dim, 1.0);
                let cond = gen_vec(&mut x_rng, batch * cfg.cond_dim, 0.75);
                if act == DenseActivation::Gelu {
                    maybe_export_f32_blob(export_dir, &format!("{arch_name}_b{batch}_x"), &x);
                    maybe_export_f32_blob(export_dir, &format!("{arch_name}_b{batch}_cond"), &cond);
                }

                // Golden scalar FP32 reference.
                let ref_net = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::Fp32, &flat)
                    .expect("ref")
                    .with_activation(act)
                    .with_fp32_tier(SimdTier::Scalar);
                let mut ref_sc = ref_net.scratch(batch);
                let mut golden = vec![0.0f32; batch * cfg.output_dim];
                ref_net
                    .forward_into(&x, Some(&cond), batch, &mut ref_sc, &mut golden)
                    .expect("golden");

                let workload = format!("{arch_name}_{act_tag}_b{batch}");
                let mut cands: Vec<Candidate<'_>> = Vec::new();

                #[cfg(feature = "burn-ndarray")]
                {
                    let t0 = Instant::now();
                    let burn_net = stock_burn::StockBurnDense::from_canonical_flat(cfg, act, &flat);
                    let init_ns = t0.elapsed().as_nanos() as u64;
                    let x_t = stock_burn::tensor_2d(&x, batch, cfg.input_dim);
                    let c_t = stock_burn::tensor_2d(&cond, batch, cfg.cond_dim);
                    let burn_net_ref = std::rc::Rc::new(burn_net);
                    let b1 = burn_net_ref.clone();
                    let x1 = x_t.clone();
                    let c1 = c_t.clone();
                    let b2 = burn_net_ref;
                    cands.push(Candidate {
                        variant: "stock_burn_fp32".into(),
                        assert_zero_alloc: false,
                        fp32_strict_parity: true,
                        cold_init_pack_ns: init_ns,
                        model_ram_bytes: flat.len() * 4,
                        scratch_ram_bytes: 0,
                        eval_vec: Box::new(move || {
                            b1.forward(x1.clone(), Some(c1.clone()))
                                .into_data()
                                .to_vec::<f32>()
                                .expect("f32")
                        }),
                        run_once: Box::new(move || {
                            let d = b2.forward(x_t.clone(), Some(c_t.clone())).into_data();
                            let sl = d.as_slice::<f32>().expect("f32");
                            black_box(sl[0] + sl[sl.len() - 1])
                        }),
                    });
                }

                let quant_specs: [(&str, DenseQuantMode, bool); 3] = [
                    ("cortex_fp32", DenseQuantMode::Fp32, true),
                    (
                        if act == DenseActivation::ReluSq {
                            "cortex_w8_nnz"
                        } else {
                            "cortex_w8"
                        },
                        DenseQuantMode::W8,
                        false,
                    ),
                    (
                        if act == DenseActivation::ReluSq {
                            "cortex_w4_nnz"
                        } else {
                            "cortex_w4"
                        },
                        DenseQuantMode::W4Group32,
                        false,
                    ),
                ];

                for (vname, qmode, strict) in quant_specs {
                    let t0 = Instant::now();
                    let net = CpuDenseNet::from_fp32_weights(cfg, qmode, &flat)
                        .expect("cpu dense")
                        .with_activation(act)
                        .with_fp32_tier(tier)
                        .with_backend(backend);
                    let sc = net.scratch(batch);
                    let init_ns = t0.elapsed().as_nanos() as u64;
                    let m_bytes = net.ram_bytes();
                    let s_bytes = sc.ram_bytes();
                    let net_rc = std::rc::Rc::new(net);
                    let sc_cell = std::rc::Rc::new(std::cell::RefCell::new(sc));
                    let out_cell = std::rc::Rc::new(std::cell::RefCell::new(vec![
                        0.0f32;
                        batch * cfg.output_dim
                    ]));
                    let x_ref = &x;
                    let c_ref = &cond;
                    let n1 = net_rc.clone();
                    let sc1 = sc_cell.clone();
                    let o1 = out_cell.clone();
                    cands.push(Candidate {
                        variant: vname.into(),
                        assert_zero_alloc: true,
                        fp32_strict_parity: strict,
                        cold_init_pack_ns: init_ns,
                        model_ram_bytes: m_bytes,
                        scratch_ram_bytes: s_bytes,
                        eval_vec: Box::new(move || {
                            let mut sc_b = sc1.borrow_mut();
                            let mut out_b = o1.borrow_mut();
                            n1.forward_into(x_ref, Some(c_ref), batch, &mut sc_b, &mut out_b)
                                .expect("eval");
                            out_b.clone()
                        }),
                        run_once: Box::new(move || {
                            let mut sc_b = sc_cell.borrow_mut();
                            let mut out_b = out_cell.borrow_mut();
                            net_rc
                                .forward_into(
                                    black_box(x_ref),
                                    Some(black_box(c_ref)),
                                    batch,
                                    &mut sc_b,
                                    &mut out_b,
                                )
                                .expect("run");
                            black_box(out_b[0] + out_b[out_b.len() - 1])
                        }),
                    });
                }

                let rows = run_abba_group("dense", &workload, batch, &golden, &mut cands);
                rows_out.extend(rows);
            }
        }
    }

    // 1B. ItemForge Dense: 768 -> 1344 -> 32, B=1 & B=16, FP32 / W8 / W4 + W8-NNZ @ 75/85/95%
    let if_cfg = DenseConfig {
        arch: DenseArch::MlpGelu,
        input_dim: 768,
        hidden_dim: 1344,
        output_dim: 32,
        cond_dim: 0,
        blocks: 1,
        schema_hash: DenseConfig::compute_schema_hash("w46_if_dense", 1),
    };
    let if_base =
        CpuDenseNet::deterministic_init(if_cfg, DenseQuantMode::Fp32, 460201).expect("if init");
    let if_flat = if_base.to_fp32_weights().expect("if flat");
    maybe_export_f32_blob(export_dir, "itemforge_dense_weights", &if_flat);

    let fc1_w_len = if_cfg.input_dim * if_cfg.hidden_dim;
    let fc1_w = &if_flat[0..fc1_w_len];
    let fc1_b = &if_flat[fc1_w_len..fc1_w_len + if_cfg.hidden_dim];
    let head_off = fc1_w_len + if_cfg.hidden_dim;
    let head_w = &if_flat[head_off..head_off + if_cfg.hidden_dim * if_cfg.output_dim];
    let head_b = &if_flat[head_off + if_cfg.hidden_dim * if_cfg.output_dim..];

    let mut if_rng = SplitMix64::new(460202);
    for &batch in &[1usize, 16usize] {
        // Dense input pass: Stock Burn FP32 vs Cortex FP32 / W8 / W4.
        let x_dense = gen_vec(&mut if_rng, batch * if_cfg.input_dim, 1.0);
        maybe_export_f32_blob(export_dir, &format!("itemforge_dense_b{batch}_x"), &x_dense);

        let ref_net = CpuDenseNet::from_fp32_weights(if_cfg, DenseQuantMode::Fp32, &if_flat)
            .expect("if ref")
            .with_fp32_tier(SimdTier::Scalar);
        let mut ref_sc = ref_net.scratch(batch);
        let mut golden = vec![0.0f32; batch * if_cfg.output_dim];
        ref_net
            .forward_into(&x_dense, None, batch, &mut ref_sc, &mut golden)
            .expect("if golden");

        let workload = format!("itemforge_768_1344_32_b{batch}");
        let mut cands: Vec<Candidate<'_>> = Vec::new();

        #[cfg(feature = "burn-ndarray")]
        {
            let t0 = Instant::now();
            let burn_net = stock_burn::StockBurnDense::from_canonical_flat(
                if_cfg,
                DenseActivation::Gelu,
                &if_flat,
            );
            let init_ns = t0.elapsed().as_nanos() as u64;
            let x_t = stock_burn::tensor_2d(&x_dense, batch, if_cfg.input_dim);
            let b_rc = std::rc::Rc::new(burn_net);
            let b1 = b_rc.clone();
            let x1 = x_t.clone();
            cands.push(Candidate {
                variant: "stock_burn_fp32".into(),
                assert_zero_alloc: false,
                fp32_strict_parity: true,
                cold_init_pack_ns: init_ns,
                model_ram_bytes: if_flat.len() * 4,
                scratch_ram_bytes: 0,
                eval_vec: Box::new(move || {
                    b1.forward(x1.clone(), None)
                        .into_data()
                        .to_vec::<f32>()
                        .expect("f32")
                }),
                run_once: Box::new(move || {
                    let d = b_rc.forward(x_t.clone(), None).into_data();
                    let sl = d.as_slice::<f32>().expect("f32");
                    black_box(sl[0] + sl[sl.len() - 1])
                }),
            });
        }

        for (vname, qmode, strict) in [
            ("cortex_fp32", DenseQuantMode::Fp32, true),
            ("cortex_w8", DenseQuantMode::W8, false),
            ("cortex_w4", DenseQuantMode::W4Group32, false),
        ] {
            let t0 = Instant::now();
            let net = CpuDenseNet::from_fp32_weights(if_cfg, qmode, &if_flat)
                .expect("if cpu")
                .with_fp32_tier(tier)
                .with_backend(backend);
            let sc = net.scratch(batch);
            let init_ns = t0.elapsed().as_nanos() as u64;
            let m_bytes = net.ram_bytes();
            let s_bytes = sc.ram_bytes();
            let net_rc = std::rc::Rc::new(net);
            let sc_cell = std::rc::Rc::new(std::cell::RefCell::new(sc));
            let out_cell = std::rc::Rc::new(std::cell::RefCell::new(vec![
                0.0f32;
                batch * if_cfg.output_dim
            ]));
            let x_ref = &x_dense;
            let n1 = net_rc.clone();
            let sc1 = sc_cell.clone();
            let o1 = out_cell.clone();
            cands.push(Candidate {
                variant: vname.into(),
                assert_zero_alloc: true,
                fp32_strict_parity: strict,
                cold_init_pack_ns: init_ns,
                model_ram_bytes: m_bytes,
                scratch_ram_bytes: s_bytes,
                eval_vec: Box::new(move || {
                    let mut sc_b = sc1.borrow_mut();
                    let mut out_b = o1.borrow_mut();
                    n1.forward_into(x_ref, None, batch, &mut sc_b, &mut out_b)
                        .expect("eval");
                    out_b.clone()
                }),
                run_once: Box::new(move || {
                    let mut sc_b = sc_cell.borrow_mut();
                    let mut out_b = out_cell.borrow_mut();
                    net_rc
                        .forward_into(black_box(x_ref), None, batch, &mut sc_b, &mut out_b)
                        .expect("run");
                    black_box(out_b[0] + out_b[out_b.len() - 1])
                }),
            });
        }

        let rows = run_abba_group("dense", &workload, batch, &golden, &mut cands);
        rows_out.extend(rows);

        // ItemForge Sparse W8-NNZ @ 75 / 85 / 95% (fc1 768->1344 W8-NNZ + GELU + head 1344->32 FP32)
        for &sp in &[0.75f32, 0.85, 0.95] {
            let x_sp = gen_sparse_relu_sq(&mut if_rng, batch, if_cfg.input_dim, sp, true);
            let mut golden_sp = vec![0.0f32; batch * if_cfg.output_dim];
            ref_net
                .forward_into(&x_sp, None, batch, &mut ref_sc, &mut golden_sp)
                .expect("if sp golden");

            let sp_pct = (sp * 100.0).round() as usize;
            let wl = format!("itemforge_sparse_{sp_pct}pct_b{batch}");
            let mut scands: Vec<Candidate<'_>> = Vec::new();

            #[cfg(feature = "burn-ndarray")]
            {
                let t0 = Instant::now();
                let burn_net = stock_burn::StockBurnDense::from_canonical_flat(
                    if_cfg,
                    DenseActivation::Gelu,
                    &if_flat,
                );
                let init_ns = t0.elapsed().as_nanos() as u64;
                let x_t = stock_burn::tensor_2d(&x_sp, batch, if_cfg.input_dim);
                let b_rc = std::rc::Rc::new(burn_net);
                let b1 = b_rc.clone();
                let x1 = x_t.clone();
                scands.push(Candidate {
                    variant: "stock_burn_fp32".into(),
                    assert_zero_alloc: false,
                    fp32_strict_parity: true,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: if_flat.len() * 4,
                    scratch_ram_bytes: 0,
                    eval_vec: Box::new(move || {
                        b1.forward(x1.clone(), None)
                            .into_data()
                            .to_vec::<f32>()
                            .expect("f32")
                    }),
                    run_once: Box::new(move || {
                        let d = b_rc.forward(x_t.clone(), None).into_data();
                        let sl = d.as_slice::<f32>().expect("f32");
                        black_box(sl[0] + sl[sl.len() - 1])
                    }),
                });
            }

            // Dense W8 baseline via CpuDenseNet
            {
                let t0 = Instant::now();
                let net_w8 = CpuDenseNet::from_fp32_weights(if_cfg, DenseQuantMode::W8, &if_flat)
                    .expect("if w8")
                    .with_fp32_tier(tier)
                    .with_backend(backend);
                let sc = net_w8.scratch(batch);
                let init_ns = t0.elapsed().as_nanos() as u64;
                let m_bytes = net_w8.ram_bytes();
                let s_bytes = sc.ram_bytes();
                let net_rc = std::rc::Rc::new(net_w8);
                let sc_cell = std::rc::Rc::new(std::cell::RefCell::new(sc));
                let out_cell = std::rc::Rc::new(std::cell::RefCell::new(vec![
                    0.0f32;
                    batch * if_cfg.output_dim
                ]));
                let x_ref = &x_sp;
                let n1 = net_rc.clone();
                let sc1 = sc_cell.clone();
                let o1 = out_cell.clone();
                scands.push(Candidate {
                    variant: "cortex_w8_dense".into(),
                    assert_zero_alloc: true,
                    fp32_strict_parity: false,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: m_bytes,
                    scratch_ram_bytes: s_bytes,
                    eval_vec: Box::new(move || {
                        let mut sc_b = sc1.borrow_mut();
                        let mut out_b = o1.borrow_mut();
                        n1.forward_into(x_ref, None, batch, &mut sc_b, &mut out_b)
                            .expect("eval");
                        out_b.clone()
                    }),
                    run_once: Box::new(move || {
                        let mut sc_b = sc_cell.borrow_mut();
                        let mut out_b = out_cell.borrow_mut();
                        net_rc
                            .forward_into(black_box(x_ref), None, batch, &mut sc_b, &mut out_b)
                            .expect("run");
                        black_box(out_b[0] + out_b[out_b.len() - 1])
                    }),
                });
            }

            // Sparse W8-NNZ: QuantLinearW8::forward_nnz (768->1344) -> GELU -> head (1344->32)
            {
                let t0 = Instant::now();
                let fc1 = QuantLinearW8::from_f32_row_major(
                    fc1_w,
                    Some(fc1_b),
                    if_cfg.input_dim,
                    if_cfg.hidden_dim,
                );
                let head = QuantLinearW8::from_f32_row_major(
                    head_w,
                    Some(head_b),
                    if_cfg.hidden_dim,
                    if_cfg.output_dim,
                );
                let qsc = QuantLinearScratch::for_dims(batch, if_cfg.hidden_dim);
                let hid = vec![0.0f32; batch * if_cfg.hidden_dim];
                let out = vec![0.0f32; batch * if_cfg.output_dim];
                let init_ns = t0.elapsed().as_nanos() as u64;
                let m_bytes = fc1.ram_bytes() + head.ram_bytes();
                let s_bytes = qsc.ram_bytes() + hid.capacity() * 4;
                let state = std::rc::Rc::new(std::cell::RefCell::new((qsc, hid, out)));
                let fc1_rc = std::rc::Rc::new(fc1);
                let head_rc = std::rc::Rc::new(head);
                let x_ref = &x_sp;
                let st1 = state.clone();
                let f1 = fc1_rc.clone();
                let h1 = head_rc.clone();
                scands.push(Candidate {
                    variant: "cortex_w8_nnz".into(),
                    assert_zero_alloc: true,
                    fp32_strict_parity: false,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: m_bytes,
                    scratch_ram_bytes: s_bytes,
                    eval_vec: Box::new(move || {
                        let (qsc, hid, out) = &mut *st1.borrow_mut();
                        f1.forward_nnz_with_backend(x_ref, batch, qsc, hid, backend);
                        for v in hid.iter_mut() {
                            *v = gelu_f32(*v);
                        }
                        h1.forward_with_backend(hid, batch, qsc, out, backend);
                        out.clone()
                    }),
                    run_once: Box::new(move || {
                        let (qsc, hid, out) = &mut *state.borrow_mut();
                        fc1_rc.forward_nnz_with_backend(
                            black_box(x_ref),
                            batch,
                            qsc,
                            hid,
                            backend,
                        );
                        for v in hid.iter_mut() {
                            *v = gelu_f32(*v);
                        }
                        head_rc.forward_with_backend(hid, batch, qsc, out, backend);
                        black_box(out[0] + out[out.len() - 1])
                    }),
                });
            }

            let rows = run_abba_group("dense", &wl, batch, &golden_sp, &mut scands);
            rows_out.extend(rows);
        }
    }
}

// ---------------------------------------------------------------------------
// Suite 2: NNZ Sparsity Sweep (192 -> 512, 0/50/75/90/95/100%, clustered & i.i.d.)
// ---------------------------------------------------------------------------

fn run_nnz_suite(
    backend: VnniBackend,
    export_dir: Option<&Path>,
    rows_out: &mut Vec<BenchRow>,
) {
    let (in_dim, out_dim, batch) = (192usize, 512usize, 1usize);
    let mut w_rng = SplitMix64::new(460301);
    let w = gen_vec(&mut w_rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
    let b = gen_vec(&mut w_rng, out_dim, 0.05);
    maybe_export_f32_blob(export_dir, "nnz_192_512_w", &w);
    maybe_export_f32_blob(export_dir, "nnz_192_512_b", &b);

    let mut x_rng = SplitMix64::new(460302);
    for &(pat_name, clustered) in &[("clustered", true), ("iid", false)] {
        for &sp in &[0.0f32, 0.50, 0.75, 0.90, 0.95, 1.00] {
            let x = gen_sparse_relu_sq(&mut x_rng, batch, in_dim, sp, clustered);
            // Exact scalar FP32 golden reference for y = x @ W + b.
            let mut golden = vec![0.0f32; batch * out_dim];
            for r in 0..batch {
                for o in 0..out_dim {
                    let mut acc = b[o];
                    for k in 0..in_dim {
                        acc += x[r * in_dim + k] * w[k * out_dim + o];
                    }
                    golden[r * out_dim + o] = acc;
                }
            }

            let sp_pct = (sp * 100.0).round() as usize;
            let workload = format!("nnz_192_512_{pat_name}_{sp_pct}pct");
            let mut cands: Vec<Candidate<'_>> = Vec::new();

            #[cfg(feature = "burn-ndarray")]
            {
                let t0 = Instant::now();
                let lin = stock_burn::build_stock_linear(&w, &b, in_dim, out_dim);
                let init_ns = t0.elapsed().as_nanos() as u64;
                let x_t = stock_burn::tensor_2d(&x, batch, in_dim);
                let l_rc = std::rc::Rc::new(lin);
                let l1 = l_rc.clone();
                let x1 = x_t.clone();
                cands.push(Candidate {
                    variant: "stock_burn_fp32".into(),
                    assert_zero_alloc: false,
                    fp32_strict_parity: true,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: (w.len() + b.len()) * 4,
                    scratch_ram_bytes: 0,
                    eval_vec: Box::new(move || {
                        l1.forward(x1.clone())
                            .into_data()
                            .to_vec::<f32>()
                            .expect("f32")
                    }),
                    run_once: Box::new(move || {
                        let d = l_rc.forward(x_t.clone()).into_data();
                        let sl = d.as_slice::<f32>().expect("f32");
                        black_box(sl[0] + sl[sl.len() - 1])
                    }),
                });
            }

            for &(vname, is_nnz) in &[("cortex_w8_dense", false), ("cortex_w8_nnz", true)] {
                let t0 = Instant::now();
                let lin = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
                let sc = QuantLinearScratch::for_dims(batch, in_dim);
                let init_ns = t0.elapsed().as_nanos() as u64;
                let m_bytes = lin.ram_bytes();
                let s_bytes = sc.ram_bytes();
                let l_rc = std::rc::Rc::new(lin);
                let st = std::rc::Rc::new(std::cell::RefCell::new((
                    sc,
                    vec![0.0f32; batch * out_dim],
                )));
                let x_ref = &x;
                let l1 = l_rc.clone();
                let st1 = st.clone();
                cands.push(Candidate {
                    variant: vname.into(),
                    assert_zero_alloc: true,
                    fp32_strict_parity: false,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: m_bytes,
                    scratch_ram_bytes: s_bytes,
                    eval_vec: Box::new(move || {
                        let (sc_b, out_b) = &mut *st1.borrow_mut();
                        if is_nnz {
                            l1.forward_nnz_with_backend(x_ref, batch, sc_b, out_b, backend);
                        } else {
                            l1.forward_with_backend(x_ref, batch, sc_b, out_b, backend);
                        }
                        out_b.clone()
                    }),
                    run_once: Box::new(move || {
                        let (sc_b, out_b) = &mut *st.borrow_mut();
                        if is_nnz {
                            l_rc.forward_nnz_with_backend(
                                black_box(x_ref),
                                batch,
                                sc_b,
                                out_b,
                                backend,
                            );
                        } else {
                            l_rc.forward_with_backend(
                                black_box(x_ref),
                                batch,
                                sc_b,
                                out_b,
                                backend,
                            );
                        }
                        black_box(out_b[0] + out_b[out_b.len() - 1])
                    }),
                });
            }

            for &(vname, is_nnz) in &[("cortex_w4_dense", false), ("cortex_w4_nnz", true)] {
                let t0 = Instant::now();
                let lin = QuantLinearW4::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
                let sc = QuantLinearScratch::for_dims(batch, in_dim);
                let init_ns = t0.elapsed().as_nanos() as u64;
                let m_bytes = lin.ram_bytes();
                let s_bytes = sc.ram_bytes();
                let l_rc = std::rc::Rc::new(lin);
                let st = std::rc::Rc::new(std::cell::RefCell::new((
                    sc,
                    vec![0.0f32; batch * out_dim],
                )));
                let x_ref = &x;
                let l1 = l_rc.clone();
                let st1 = st.clone();
                cands.push(Candidate {
                    variant: vname.into(),
                    assert_zero_alloc: true,
                    fp32_strict_parity: false,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: m_bytes,
                    scratch_ram_bytes: s_bytes,
                    eval_vec: Box::new(move || {
                        let (sc_b, out_b) = &mut *st1.borrow_mut();
                        if is_nnz {
                            l1.forward_nnz_with_backend(x_ref, batch, sc_b, out_b, backend);
                        } else {
                            l1.forward_with_backend(x_ref, batch, sc_b, out_b, backend);
                        }
                        out_b.clone()
                    }),
                    run_once: Box::new(move || {
                        let (sc_b, out_b) = &mut *st.borrow_mut();
                        if is_nnz {
                            l_rc.forward_nnz_with_backend(
                                black_box(x_ref),
                                batch,
                                sc_b,
                                out_b,
                                backend,
                            );
                        } else {
                            l_rc.forward_with_backend(
                                black_box(x_ref),
                                batch,
                                sc_b,
                                out_b,
                                backend,
                            );
                        }
                        black_box(out_b[0] + out_b[out_b.len() - 1])
                    }),
                });
            }

            let rows = run_abba_group("nnz", &workload, batch, &golden, &mut cands);
            rows_out.extend(rows);
        }
    }
}

// ---------------------------------------------------------------------------
// Suite 3: Spatial2d Surface/Fluid
// ---------------------------------------------------------------------------

fn run_spatial_suite(
    tier: SimdTier,
    backend: VnniBackend,
    export_dir: Option<&Path>,
    rows_out: &mut Vec<BenchRow>,
) {
    let shapes = [
        (16usize, 16usize, 16usize),
        (64usize, 64usize, 32usize),
        (64usize, 64usize, 64usize),
        (256usize, 256usize, 16usize),
    ];

    for (si, &(h, w, c)) in shapes.iter().enumerate() {
        for (mi, &(m_tag, step_mode)) in [
            ("direct", Spatial2dStepMode::DirectResidual),
            ("flux", Spatial2dStepMode::ConservativeFlux),
        ]
        .iter()
        .enumerate()
        {
            let mut cfg = Spatial2dConfig {
                channels: c,
                blocks: 2,
                cond_dim: 8,
                boundary: Spatial2dBoundary::ZeroPad,
                step_mode,
                schema_hash: 0,
            };
            cfg.schema_hash = cfg.compute_schema_hash("w46_spatial");

            let base = CpuSpatial2dNet::deterministic_init(
                cfg,
                Spatial2dQuantMode::Fp32,
                460400 + (si * 10 + mi) as u64,
            )
            .expect("spatial init");
            let flat = base.to_fp32_weights().expect("spatial flat");
            let mut rng = SplitMix64::new(460450 + (si * 10 + mi) as u64);
            let x = gen_vec(&mut rng, h * w * c, 1.0);
            let cond = gen_vec(&mut rng, cfg.cond_dim, 0.5);

            let workload = format!("spatial2d_{h}x{w}x{c}_{m_tag}");
            maybe_export_f32_blob(export_dir, &format!("{workload}_weights"), &flat);
            maybe_export_f32_blob(export_dir, &format!("{workload}_x"), &x);

            let ref_net = CpuSpatial2dNet::from_fp32_weights(cfg, &flat, Spatial2dQuantMode::Fp32)
                .expect("ref")
                .with_fp32_tier(SimdTier::Scalar);
            let mut ref_sc = ref_net.scratch_for(1, h, w);
            let mut golden = vec![0.0f32; x.len()];
            ref_net
                .forward_into(&x, 1, h, w, Some(&cond), &mut golden, &mut ref_sc)
                .expect("spatial golden");

            let mut cands: Vec<Candidate<'_>> = Vec::new();

            #[cfg(feature = "burn-ndarray")]
            {
                let t0 = Instant::now();
                let burn_net = stock_burn::build_spatial2d(cfg, &flat);
                let init_ns = t0.elapsed().as_nanos() as u64;
                let x_t = stock_burn::tensor_4d(&x, 1, h, w, c);
                let c_t = stock_burn::tensor_2d(&cond, 1, cfg.cond_dim);
                let b_rc = std::rc::Rc::new(burn_net);
                let b1 = b_rc.clone();
                let x1 = x_t.clone();
                let c1 = c_t.clone();
                cands.push(Candidate {
                    variant: "stock_burn_fp32".into(),
                    assert_zero_alloc: false,
                    fp32_strict_parity: true,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: flat.len() * 4,
                    scratch_ram_bytes: 0,
                    eval_vec: Box::new(move || {
                        b1.forward(x1.clone(), Some(c1.clone()))
                            .into_data()
                            .to_vec::<f32>()
                            .expect("f32")
                    }),
                    run_once: Box::new(move || {
                        let d = b_rc.forward(x_t.clone(), Some(c_t.clone())).into_data();
                        let sl = d.as_slice::<f32>().expect("f32");
                        black_box(sl[0] + sl[sl.len() - 1])
                    }),
                });
            }

            for (vname, qmode, strict) in [
                ("cortex_fp32", Spatial2dQuantMode::Fp32, true),
                ("cortex_w8", Spatial2dQuantMode::PointwiseW8, false),
                ("cortex_w4", Spatial2dQuantMode::PointwiseW4, false),
            ] {
                let t0 = Instant::now();
                let net = CpuSpatial2dNet::from_fp32_weights(cfg, &flat, qmode)
                    .expect("spatial cpu")
                    .with_fp32_tier(tier)
                    .with_backend(backend);
                let sc = net.scratch_for(1, h, w);
                let init_ns = t0.elapsed().as_nanos() as u64;
                let m_bytes = net.ram_bytes();
                let s_bytes = sc.ram_bytes();
                let net_rc = std::rc::Rc::new(net);
                let st = std::rc::Rc::new(std::cell::RefCell::new((sc, vec![0.0f32; x.len()])));
                let x_ref = &x;
                let c_ref = &cond;
                let n1 = net_rc.clone();
                let st1 = st.clone();
                cands.push(Candidate {
                    variant: vname.into(),
                    assert_zero_alloc: true,
                    fp32_strict_parity: strict,
                    cold_init_pack_ns: init_ns,
                    model_ram_bytes: m_bytes,
                    scratch_ram_bytes: s_bytes,
                    eval_vec: Box::new(move || {
                        let (sc_b, out_b) = &mut *st1.borrow_mut();
                        n1.forward_into(x_ref, 1, h, w, Some(c_ref), out_b, sc_b)
                            .expect("eval");
                        out_b.clone()
                    }),
                    run_once: Box::new(move || {
                        let (sc_b, out_b) = &mut *st.borrow_mut();
                        net_rc
                            .forward_into(
                                black_box(x_ref),
                                1,
                                h,
                                w,
                                Some(black_box(c_ref)),
                                out_b,
                                sc_b,
                            )
                            .expect("run");
                        black_box(out_b[0] + out_b[out_b.len() - 1])
                    }),
                });
            }

            let rows = run_abba_group("spatial", &workload, 1, &golden, &mut cands);
            rows_out.extend(rows);
        }
    }
}

// ---------------------------------------------------------------------------
// Suite 4: V4 Entity Transformer (192x3, N=16 & N=64, trunk + value)
// ---------------------------------------------------------------------------

fn unpack_v4_value(v: CpuV4Value) -> Vec<f32> {
    let mut out = vec![v.value_unit];
    out.extend_from_slice(&v.aux_probs[..v.aux_probs_len as usize]);
    out.extend_from_slice(&v.aux_scalars[..v.aux_scalars_len as usize]);
    out
}

fn run_v4_suite(
    tier: SimdTier,
    backend: VnniBackend,
    export_dir: Option<&Path>,
    rows_out: &mut Vec<BenchRow>,
) {
    let cfg = V4Config::tactical_192x3();
    let base = CpuV4Net::deterministic_init(cfg, 460501).expect("v4 init");
    let flat = base.weights().to_vec();
    maybe_export_f32_blob(export_dir, "v4_192x3_weights", &flat);

    for (ni, &n_ent) in [16usize, 64usize].iter().enumerate() {
        let mut rng = SplitMix64::new(460550 + ni as u64);
        let entities = gen_vec(&mut rng, n_ent * cfg.entity_dim, 0.8);
        let mut mask = vec![1.0f32; n_ent];
        mask[n_ent - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n_ent * n_ent)
            .map(|k| {
                PairBiasSpec::pack_pair_code(
                    (k % 16) as u8,
                    ((k / 3) % 2) as u8,
                    ((k / 5) % 2) as u8,
                    ((k / 7) % 2) as u8,
                    (k % 9) as u8,
                    if k % 17 == 0 { 1 } else { 0 },
                )
            })
            .collect();
        let goal = gen_vec(&mut rng, cfg.goal_dim, 0.6);

        let workload = format!("v4_192x3_n{n_ent}");
        maybe_export_f32_blob(export_dir, &format!("{workload}_entities"), &entities);

        let ref_net = CpuV4Net::from_weights(cfg, flat.clone())
            .expect("v4 ref")
            .with_tier(SimdTier::Scalar);
        let mut ref_sc = CpuV4Scratch::for_config(&cfg, n_ent, 1, 1);
        ref_net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut ref_sc);
        let golden = unpack_v4_value(ref_net.forward_value(&mut ref_sc));

        let mut cands: Vec<Candidate<'_>> = Vec::new();

        #[cfg(feature = "burn-ndarray")]
        {
            let t0 = Instant::now();
            let burn_net = stock_burn::build_v4(cfg, &flat);
            let init_ns = t0.elapsed().as_nanos() as u64;
            let ent_t = stock_burn::tensor_3d(&entities, 1, n_ent, cfg.entity_dim);
            let mask_t = stock_burn::tensor_2d(&mask, 1, n_ent);
            let pc_t = stock_burn::tensor_3d_i32(&pair_codes, 1, n_ent, n_ent);
            let goal_t = stock_burn::tensor_2d(&goal, 1, cfg.goal_dim);
            let b_rc = std::rc::Rc::new(burn_net);
            let b1 = b_rc.clone();
            let (e1, m1, p1, g1) = (ent_t.clone(), mask_t.clone(), pc_t.clone(), goal_t.clone());
            cands.push(Candidate {
                variant: "stock_burn_fp32".into(),
                assert_zero_alloc: false,
                fp32_strict_parity: true,
                cold_init_pack_ns: init_ns,
                model_ram_bytes: flat.len() * 4,
                scratch_ram_bytes: 0,
                eval_vec: Box::new(move || {
                    stock_burn::eval_v4_decoded(&b1, e1.clone(), m1.clone(), p1.clone(), g1.clone())
                }),
                run_once: Box::new(move || {
                    let trunk = b_rc.forward_trunk(
                        ent_t.clone(),
                        mask_t.clone(),
                        pc_t.clone(),
                        Some(goal_t.clone()),
                    );
                    let val = b_rc.forward_value(&trunk);
                    let d = val.hl_logits.into_data();
                    let sl = d.as_slice::<f32>().expect("f32");
                    black_box(sl[0] + sl[sl.len() - 1])
                }),
            });
        }

        // CpuV4Net FP32
        {
            let t0 = Instant::now();
            let (net, _, m_bytes) = track_allocs(|| {
                CpuV4Net::from_weights(cfg, flat.clone())
                    .expect("v4 fp32")
                    .with_tier(tier)
            });
            let (sc, _, s_bytes) = track_allocs(|| CpuV4Scratch::for_config(&cfg, n_ent, 1, 1));
            let init_ns = t0.elapsed().as_nanos() as u64;
            let net_rc = std::rc::Rc::new(net);
            let sc_cell = std::rc::Rc::new(std::cell::RefCell::new(sc));
            let (e_ref, m_ref, p_ref, g_ref) = (&entities, &mask, &pair_codes, &goal);
            let n1 = net_rc.clone();
            let sc1 = sc_cell.clone();
            cands.push(Candidate {
                variant: "cortex_v4_fp32".into(),
                assert_zero_alloc: true,
                fp32_strict_parity: true,
                cold_init_pack_ns: init_ns,
                model_ram_bytes: m_bytes,
                scratch_ram_bytes: s_bytes,
                eval_vec: Box::new(move || {
                    let mut sc_b = sc1.borrow_mut();
                    n1.forward_trunk(e_ref, m_ref, p_ref, g_ref, &mut sc_b);
                    unpack_v4_value(n1.forward_value(&mut sc_b))
                }),
                run_once: Box::new(move || {
                    let mut sc_b = sc_cell.borrow_mut();
                    net_rc.forward_trunk(
                        black_box(e_ref),
                        black_box(m_ref),
                        black_box(p_ref),
                        black_box(g_ref),
                        &mut sc_b,
                    );
                    black_box(net_rc.forward_value(&mut sc_b).value_unit)
                }),
            });
        }

        // CpuV4VnniNet W8
        {
            let t0 = Instant::now();
            let net = CpuV4VnniNet::from_weights(cfg, &flat)
                .expect("v4 w8")
                .with_fp32_tier(tier)
                .with_backend(backend);
            let (sc, _, s_bytes) =
                track_allocs(|| CpuV4VnniScratch::for_config(&cfg, n_ent, 1, 1));
            let init_ns = t0.elapsed().as_nanos() as u64;
            let m_bytes = net.resident_bytes();
            let net_rc = std::rc::Rc::new(net);
            let sc_cell = std::rc::Rc::new(std::cell::RefCell::new(sc));
            let (e_ref, m_ref, p_ref, g_ref) = (&entities, &mask, &pair_codes, &goal);
            let n1 = net_rc.clone();
            let sc1 = sc_cell.clone();
            cands.push(Candidate {
                variant: "cortex_v4_w8".into(),
                assert_zero_alloc: true,
                fp32_strict_parity: false,
                cold_init_pack_ns: init_ns,
                model_ram_bytes: m_bytes,
                scratch_ram_bytes: s_bytes,
                eval_vec: Box::new(move || {
                    let mut sc_b = sc1.borrow_mut();
                    n1.forward_trunk(e_ref, m_ref, p_ref, g_ref, &mut sc_b);
                    unpack_v4_value(n1.forward_value(&mut sc_b))
                }),
                run_once: Box::new(move || {
                    let mut sc_b = sc_cell.borrow_mut();
                    net_rc.forward_trunk(
                        black_box(e_ref),
                        black_box(m_ref),
                        black_box(p_ref),
                        black_box(g_ref),
                        &mut sc_b,
                    );
                    black_box(net_rc.forward_value(&mut sc_b).value_unit)
                }),
            });
        }

        // CpuV4W4Net W4
        {
            let t0 = Instant::now();
            let net = CpuV4W4Net::from_weights(cfg, &flat)
                .expect("v4 w4")
                .with_fp32_tier(tier)
                .with_backend(backend);
            let (sc, _, s_bytes) =
                track_allocs(|| CpuV4W4Scratch::for_config(&cfg, n_ent, 1, 1));
            let init_ns = t0.elapsed().as_nanos() as u64;
            let m_bytes = net.resident_bytes();
            let net_rc = std::rc::Rc::new(net);
            let sc_cell = std::rc::Rc::new(std::cell::RefCell::new(sc));
            let (e_ref, m_ref, p_ref, g_ref) = (&entities, &mask, &pair_codes, &goal);
            let n1 = net_rc.clone();
            let sc1 = sc_cell.clone();
            cands.push(Candidate {
                variant: "cortex_v4_w4".into(),
                assert_zero_alloc: true,
                fp32_strict_parity: false,
                cold_init_pack_ns: init_ns,
                model_ram_bytes: m_bytes,
                scratch_ram_bytes: s_bytes,
                eval_vec: Box::new(move || {
                    let mut sc_b = sc1.borrow_mut();
                    n1.forward_trunk(e_ref, m_ref, p_ref, g_ref, &mut sc_b);
                    unpack_v4_value(n1.forward_value(&mut sc_b))
                }),
                run_once: Box::new(move || {
                    let mut sc_b = sc_cell.borrow_mut();
                    net_rc.forward_trunk(
                        black_box(e_ref),
                        black_box(m_ref),
                        black_box(p_ref),
                        black_box(g_ref),
                        &mut sc_b,
                    );
                    black_box(net_rc.forward_value(&mut sc_b).value_unit)
                }),
            });
        }

        let rows = run_abba_group("v4", &workload, 1, &golden, &mut cands);
        rows_out.extend(rows);
    }
}

// ---------------------------------------------------------------------------
// Reporting (Markdown Table + Machine-Readable JSON)
// ---------------------------------------------------------------------------

fn format_markdown(
    backend_label: &str,
    tier: SimdTier,
    vnni: VnniBackend,
    has_burn: bool,
    rows: &[BenchRow],
) -> String {
    let mut s = String::with_capacity(8192);
    let _ = writeln!(s, "# Wave 46C — Clean-Room Competitive Benchmark Report");
    let _ = writeln!(
        s,
        "- Base commit: `7b2f81d9f51b27e560257ac6f1a5c3f9ff0b9961` | Burn: `0.21.0` (`burn-ndarray={has_burn}`) | CubeCL: `0.10.0` | cubek: `0.2.0`"
    );
    let _ = writeln!(
        s,
        "- Backend: `{backend_label}` (`fp32_tier={tier:?}`, `vnni={vnni:?}`) | External refs (`ncnn 20261020`, `ExecuTorch v1.7.0`, `tiny-cuda-nn v2.0`): `external_unavailable`"
    );
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "| Suite | Workload | Variant | p50 (µs) | p95 (µs) | ns/state | states/s | Speedup | Allocs | Model KB | Scratch KB | MAE | Cos |"
    );
    let _ = writeln!(
        s,
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for r in rows {
        let _ = writeln!(
            s,
            "| {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.0} | {:.2}x | {} | {:.1} | {:.1} | {:.2e} | {:.5} |",
            r.suite,
            r.workload,
            r.variant,
            r.p50_ns / 1e3,
            r.p95_ns / 1e3,
            r.ns_per_state,
            r.states_per_s,
            r.speedup_vs_baseline,
            r.steady_allocs,
            r.model_ram_bytes as f64 / 1024.0,
            r.scratch_ram_bytes as f64 / 1024.0,
            r.mae,
            r.cosine_sim
        );
    }
    s
}

fn format_json(
    backend_label: &str,
    tier: SimdTier,
    vnni: VnniBackend,
    has_burn: bool,
    rows: &[BenchRow],
) -> String {
    let mut s = String::with_capacity(16384);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"schema_version\": 1,");
    let _ = writeln!(s, "  \"wave\": \"46C\",");
    let _ = writeln!(
        s,
        "  \"base_commit\": \"7b2f81d9f51b27e560257ac6f1a5c3f9ff0b9961\","
    );
    let _ = writeln!(s, "  \"burn_version\": \"0.21.0\",");
    let _ = writeln!(s, "  \"burn_ndarray_enabled\": {has_burn},");
    let _ = writeln!(s, "  \"cubecl_version\": \"0.10.0\",");
    let _ = writeln!(s, "  \"cubek_version\": \"0.2.0\",");
    let _ = writeln!(s, "  \"backend\": \"{backend_label}\",");
    let _ = writeln!(s, "  \"fp32_tier\": \"{tier:?}\",");
    let _ = writeln!(s, "  \"vnni_backend\": \"{vnni:?}\",");
    let _ = writeln!(s, "  \"external_references\": {{");
    let _ = writeln!(s, "    \"ncnn_20261020\": \"external_unavailable\",");
    let _ = writeln!(s, "    \"executorch_v1_7_0\": \"external_unavailable\",");
    let _ = writeln!(s, "    \"tiny_cuda_nn_v2_0\": \"external_unavailable\"");
    let _ = writeln!(s, "  }},");
    let _ = writeln!(s, "  \"results\": [");
    for (idx, r) in rows.iter().enumerate() {
        let comma = if idx + 1 == rows.len() { "" } else { "," };
        let _ = writeln!(
            s,
            "    {{\"suite\":\"{}\",\"workload\":\"{}\",\"variant\":\"{}\",\"states_per_call\":{},\"cold_init_pack_ns\":{},\"cold_first_eval_ns\":{},\"warmups\":{},\"samples\":{},\"inner_reps\":{},\"p50_ns\":{:.2},\"p95_ns\":{:.2},\"ns_per_state\":{:.2},\"states_per_s\":{:.2},\"speedup_vs_baseline\":{:.4},\"steady_allocs\":{},\"steady_alloc_bytes\":{},\"model_ram_bytes\":{},\"scratch_ram_bytes\":{},\"max_abs_err\":{:.6e},\"mae\":{:.6e},\"cosine_sim\":{:.6}}}{comma}",
            r.suite,
            r.workload,
            r.variant,
            r.states_per_call,
            r.cold_init_pack_ns,
            r.cold_first_eval_ns,
            r.warmups,
            r.samples,
            r.inner_reps,
            r.p50_ns,
            r.p95_ns,
            r.ns_per_state,
            r.states_per_s,
            r.speedup_vs_baseline,
            r.steady_allocs,
            r.steady_alloc_bytes,
            r.model_ram_bytes,
            r.scratch_ram_bytes,
            r.max_abs_err,
            r.mae,
            r.cosine_sim
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

fn main() {
    let args = parse_args();
    let (tier, vnni, backend_label) = args.backend.resolve();
    let has_burn = cfg!(feature = "burn-ndarray");
    let export_dir = args.export_fixtures.as_deref();

    let mut rows = Vec::new();
    match args.mode {
        BenchMode::All => {
            run_dense_suite(tier, vnni, export_dir, &mut rows);
            run_nnz_suite(vnni, export_dir, &mut rows);
            run_spatial_suite(tier, vnni, export_dir, &mut rows);
            run_v4_suite(tier, vnni, export_dir, &mut rows);
        }
        BenchMode::Dense => run_dense_suite(tier, vnni, export_dir, &mut rows),
        BenchMode::Nnz => run_nnz_suite(vnni, export_dir, &mut rows),
        BenchMode::Spatial => run_spatial_suite(tier, vnni, export_dir, &mut rows),
        BenchMode::V4 => run_v4_suite(tier, vnni, export_dir, &mut rows),
    }

    let md = format_markdown(backend_label, tier, vnni, has_burn, &rows);
    let json = format_json(backend_label, tier, vnni, has_burn, &rows);

    println!("{md}");
    if let Some(ref out_path) = args.json_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).expect("create json output parent dir");
        }
        fs::write(out_path, &json).expect("write json output");
        eprintln!("[wave46_compete] wrote JSON report to {}", out_path.display());
    } else {
        println!("```json\n{json}```");
    }
}
