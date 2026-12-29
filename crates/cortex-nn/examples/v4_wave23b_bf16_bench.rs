//! Wave 23B RTX 5070 Ti benchmark (subprocess-isolated per config for clean peak VRAM delta &
//! zero CubeCL pool fragmentation across shapes):
//! - Dynamic-DType BF16 AMP on `Autodiff<Cuda<f32>>` vs FP32 (TF32) training step
//! - Pure `Cuda<bf16, i32>` vs `Cuda<f32, i32>` inference throughput (GPU Reanalyse)
//!
//! Run with:
//! `cargo run --release -p cortex-nn --features gpu-cuda --example v4_wave23b_bf16_bench`

#[cfg(not(feature = "gpu-cuda"))]
fn main() {
    eprintln!("Run with `--features gpu-cuda`");
}

#[cfg(feature = "gpu-cuda")]
fn main() {
    use std::process::Command;

    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--worker") {
        run_worker(&args[2..]);
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");

    println!("=== Wave 23B RTX 5070 Ti Benchmark (subprocess-isolated VRAM & timings) ===");
    if let Some((u, m)) = query_gpu() {
        println!("[GPU start] util={u}% vram={m} MiB");
    }

    println!("\n--- PART 1: Training Step FP32(TF32) vs AMP-BF16 (Autodiff<Cuda<f32>>, tactical_192x3, A=32) ---");
    let train_shapes: &[(&str, usize, usize, usize)] = &[
        ("static", 512, 16, 20),
        ("static", 512, 32, 15),
        ("static", 512, 64, 12),
        ("static", 1024, 32, 12),
        ("static", 2048, 16, 12),
        ("smolgen", 512, 16, 20),
        ("smolgen", 512, 32, 15),
        ("smolgen", 512, 64, 12),
        ("smolgen", 1024, 32, 12),
        ("smolgen", 2048, 16, 12),
    ];

    for &(tag, bs, bn, iters) in train_shapes {
        let mut fp32_ms = 0.0f64;
        let mut fp32_dvram = 0i64;
        println!("\n[{tag} B={bs} N={bn} A=32]");
        for &mode in &["fp32", "amp_bf16"] {
            wait_gpu_idle();
            let out = Command::new(&exe)
                .args([
                    "--worker",
                    "train",
                    tag,
                    &bs.to_string(),
                    &bn.to_string(),
                    &iters.to_string(),
                    mode,
                ])
                .output()
                .expect("spawn train worker");
            assert!(
                out.status.success(),
                "train {tag} B={bs} N={bn} {mode} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let parts: Vec<&str> = line.split_whitespace().collect();
            assert!(parts.len() >= 6 && parts[0] == "RESULT", "unexpected: {line}");
            let ms: f64 = parts[1].parse().unwrap();
            let dvram: i64 = parts[2].parse().unwrap();
            let peak_vram: i64 = parts[3].parse().unwrap();
            let hl_err: f32 = parts[4].parse().unwrap();
            let pol_err: f32 = parts[5].parse().unwrap();
            if mode == "fp32" {
                fp32_ms = ms;
                fp32_dvram = dvram;
            }
            let spd = fp32_ms / ms;
            let sps = (bs as f64) * 1e3 / ms;
            let vram_diff = dvram - fp32_dvram;
            println!(
                "  {mode:10}: {ms:7.3} ms/step ({spd:5.2}x) | {sps:8.0} samp/s | dVRAM={dvram:5} MiB ({vram_diff:+5} MiB, peak={peak_vram}) | hl={hl_err:.2e} pol={pol_err:.2e}"
            );
        }
    }

    println!("\n--- PART 2: Pure Inference Cuda<f32> vs Cuda<bf16> (tactical_192x3, A=32) ---");
    for &(tag, bs, bn, iters) in &[
        ("static", 512usize, 32usize, 30usize),
        ("static", 1024, 32, 25),
        ("static", 512, 64, 25),
        ("static", 1024, 64, 15),
        ("smolgen", 512, 32, 30),
        ("smolgen", 1024, 32, 25),
        ("smolgen", 512, 64, 25),
        ("smolgen", 1024, 64, 15),
    ] {
        let mut f32_res = (0.0f64, 0i64);
        let mut bf16_res = (0.0f64, 0i64);
        for &dtype in &["f32", "bf16"] {
            wait_gpu_idle();
            let out = Command::new(&exe)
                .args([
                    "--worker",
                    "infer",
                    tag,
                    &bs.to_string(),
                    &bn.to_string(),
                    &iters.to_string(),
                    dtype,
                ])
                .output()
                .expect("spawn infer worker");
            assert!(
                out.status.success(),
                "infer {tag} B={bs} N={bn} {dtype} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let parts: Vec<&str> = line.split_whitespace().collect();
            let ms: f64 = parts[1].parse().unwrap();
            let dvram: i64 = parts[2].parse().unwrap();
            if dtype == "f32" {
                f32_res = (ms, dvram);
            } else {
                bf16_res = (ms, dvram);
            }
        }
        println!(
            "[{tag:7} infer B={bs:4} N={bn:2}] F32={:6.3} ms ({:7.0} s/s, dVRAM={:4} MiB) | BF16={:6.3} ms ({:7.0} s/s, dVRAM={:4} MiB) | speedup={:.2}x",
            f32_res.0,
            (bs as f64) * 1e3 / f32_res.0,
            f32_res.1,
            bf16_res.0,
            (bs as f64) * 1e3 / bf16_res.0,
            bf16_res.1,
            f32_res.0 / bf16_res.0,
        );
    }
}

#[cfg(feature = "gpu-cuda")]
fn query_gpu() -> Option<(u64, i64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = s.trim().split(',').map(|x| x.trim()).collect();
    if parts.len() >= 2 {
        Some((parts[0].parse().ok()?, parts[1].parse().ok()?))
    } else {
        None
    }
}

#[cfg(feature = "gpu-cuda")]
fn wait_gpu_idle() {
    for _ in 0..40 {
        if let Some((util, _)) = query_gpu()
            && util <= 15
        {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

#[cfg(feature = "gpu-cuda")]
fn run_worker(args: &[String]) {
    use std::time::Instant;

    use burn_autodiff::Autodiff;
    use burn_core::tensor::backend::Backend;
    use burn_core::tensor::{Int, Tensor, TensorData, bf16};
    use burn_cuda::{Cuda, CudaDevice};
    use cortex_env::SplitMix64;
    use cortex_nn::{CpuV4Net, PAIR_JOINT_COUNT_TACTICAL, V4Config, V4Model};

    let kind = args[0].as_str();
    let has_smolgen = args[1] == "smolgen";
    let bs: usize = args[2].parse().unwrap();
    let bn: usize = args[3].parse().unwrap();
    let iters: usize = args[4].parse().unwrap();
    let mode = args[5].as_str();
    let ba = 32usize;

    let base_vram = query_gpu().map(|(_, m)| m).unwrap_or(0);
    let device = CudaDevice::default();
    let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

    let mut rng = SplitMix64::new(23_000 + (bs as u64) * 31 + bn as u64);
    let codes: Vec<i32> = (0..bs * bn * bn)
        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
        .collect();
    let ent_v: Vec<f32> = (0..bs * bn * cfg.entity_dim)
        .map(|_| (rng.next_f32() - 0.5) * 0.5)
        .collect();
    let mask_v = vec![1.0f32; bs * bn];
    let goal_v = vec![0.25f32; bs * cfg.goal_dim];
    let act_v = vec![0.1f32; bs * ba * cfg.action_dim];
    let ai_v: Vec<i32> = (0..bs * ba).map(|k| (k % bn) as i32).collect();
    let ti_v: Vec<i32> = (0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect();

    if kind == "train" {
        type TrainB = Autodiff<Cuda<f32, i32>>;

        let cpu_w = CpuV4Net::deterministic_init(cfg, 23_123).expect("init");
        let base_model = V4Model::<TrainB>::new(cfg, &device)
            .load_weights_from_flat(cpu_w.weights(), &device)
            .expect("load");
        let use_amp = mode == "amp_bf16";
        let model = base_model.with_amp_bf16(use_amp);

        let ent_t = Tensor::<TrainB, 3>::from_data(TensorData::new(ent_v, [bs, bn, cfg.entity_dim]), &device);
        let mask_t = Tensor::<TrainB, 2>::from_data(TensorData::new(mask_v, [bs, bn]), &device);
        let pair_t = Tensor::<TrainB, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
        let goal_t = Tensor::<TrainB, 2>::from_data(TensorData::new(goal_v, [bs, cfg.goal_dim]), &device);
        let act_t = Tensor::<TrainB, 3>::from_data(TensorData::new(act_v, [bs, ba, cfg.action_dim]), &device);
        let ai_t = Tensor::<TrainB, 2, Int>::from_data(TensorData::new(ai_v, [bs, ba]), &device);
        let ti_t = Tensor::<TrainB, 2, Int>::from_data(TensorData::new(ti_v, [bs, ba]), &device);

        for _ in 0..4 {
            let o = model.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let loss = o.value.hl_logits.mean()
                + o.policy_q.policy_logits.mean()
                + o.policy_q.sibling_q.mean();
            let grads = loss.backward();
            let g = model.enc_linear.weight.grad(&grads).expect("enc grad");
            let chk = g.sum().into_data().to_vec::<f32>().unwrap()[0];
            assert!(chk.is_finite());
        }

        TrainB::sync(&device).expect("sync before");
        let t0 = Instant::now();
        let mut last_g = None;
        for _ in 0..iters {
            let o = model.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let loss = o.value.hl_logits.mean()
                + o.policy_q.policy_logits.mean()
                + o.policy_q.sibling_q.mean();
            let grads = loss.backward();
            let g = model.enc_linear.weight.grad(&grads).expect("enc grad");
            last_g = Some(g.sum());
        }
        let chk = last_g.unwrap().into_data().to_vec::<f32>().unwrap()[0];
        assert!(chk.is_finite());
        TrainB::sync(&device).expect("sync after");
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let peak_vram = query_gpu().map(|(_, m)| m).unwrap_or(base_vram);

        let (hl_err, pol_err) = if !use_amp {
            (0.0f32, 0.0f32)
        } else {
            let ref_m = model.clone().with_amp_bf16(false);
            let b_chk = 4usize.min(bs);
            let o_bf = model.forward(
                ent_t.clone().slice([0..b_chk, 0..bn, 0..cfg.entity_dim]),
                mask_t.clone().slice([0..b_chk, 0..bn]),
                pair_t.clone().slice([0..b_chk, 0..bn, 0..bn]),
                Some(goal_t.clone().slice([0..b_chk, 0..cfg.goal_dim])),
                act_t.clone().slice([0..b_chk, 0..ba, 0..cfg.action_dim]),
                ai_t.clone().slice([0..b_chk, 0..ba]),
                ti_t.clone().slice([0..b_chk, 0..ba]),
            );
            let o_fp = ref_m.forward(
                ent_t.slice([0..b_chk, 0..bn, 0..cfg.entity_dim]),
                mask_t.slice([0..b_chk, 0..bn]),
                pair_t.slice([0..b_chk, 0..bn, 0..bn]),
                Some(goal_t.slice([0..b_chk, 0..cfg.goal_dim])),
                act_t.slice([0..b_chk, 0..ba, 0..cfg.action_dim]),
                ai_t.slice([0..b_chk, 0..ba]),
                ti_t.slice([0..b_chk, 0..ba]),
            );
            let hl_bf = o_bf.value.hl_logits.into_data().to_vec::<f32>().unwrap();
            let hl_fp = o_fp.value.hl_logits.into_data().to_vec::<f32>().unwrap();
            let p_bf = o_bf.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
            let p_fp = o_fp.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
            let he = hl_bf.iter().zip(hl_fp.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let pe = p_bf.iter().zip(p_fp.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            (he, pe)
        };

        println!(
            "RESULT {ms:.6} {} {peak_vram} {hl_err:.6e} {pol_err:.6e}",
            (peak_vram - base_vram).max(0)
        );
    } else if mode == "f32" {
        type B = Cuda<f32, i32>;
        let m = V4Model::<B>::new(cfg, &device);
        let ent = Tensor::<B, 3>::from_data(TensorData::new(ent_v, [bs, bn, cfg.entity_dim]), &device);
        let mask = Tensor::<B, 2>::from_data(TensorData::new(mask_v, [bs, bn]), &device);
        let pair = Tensor::<B, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
        let goal = Tensor::<B, 2>::from_data(TensorData::new(goal_v, [bs, cfg.goal_dim]), &device);
        let act = Tensor::<B, 3>::from_data(TensorData::new(act_v, [bs, ba, cfg.action_dim]), &device);
        let ai = Tensor::<B, 2, Int>::from_data(TensorData::new(ai_v, [bs, ba]), &device);
        let ti = Tensor::<B, 2, Int>::from_data(TensorData::new(ti_v, [bs, ba]), &device);

        for _ in 0..4 {
            let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
            let _ = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap();
        }
        B::sync(&device).expect("sync before");
        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..iters {
            let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
            last = Some(o.value.hl_logits.sum() + o.policy_q.policy_logits.sum());
        }
        let chk = last.unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
        assert!(chk.is_finite());
        B::sync(&device).expect("sync after");
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let peak_vram = query_gpu().map(|(_, m)| m).unwrap_or(base_vram);
        println!("RESULT {ms:.6} {}", (peak_vram - base_vram).max(0));
    } else {
        type B = Cuda<bf16, i32>;
        let m = V4Model::<B>::new(cfg, &device);
        let ent = Tensor::<B, 3>::from_data(TensorData::new(ent_v, [bs, bn, cfg.entity_dim]), &device);
        let mask = Tensor::<B, 2>::from_data(TensorData::new(mask_v, [bs, bn]), &device);
        let pair = Tensor::<B, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
        let goal = Tensor::<B, 2>::from_data(TensorData::new(goal_v, [bs, cfg.goal_dim]), &device);
        let act = Tensor::<B, 3>::from_data(TensorData::new(act_v, [bs, ba, cfg.action_dim]), &device);
        let ai = Tensor::<B, 2, Int>::from_data(TensorData::new(ai_v, [bs, ba]), &device);
        let ti = Tensor::<B, 2, Int>::from_data(TensorData::new(ti_v, [bs, ba]), &device);

        for _ in 0..4 {
            let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
            let _ = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap();
        }
        B::sync(&device).expect("sync before");
        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..iters {
            let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
            last = Some(o.value.hl_logits.sum() + o.policy_q.policy_logits.sum());
        }
        let chk = last.unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
        assert!(chk.is_finite());
        B::sync(&device).expect("sync after");
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let peak_vram = query_gpu().map(|(_, m)| m).unwrap_or(base_vram);
        println!("RESULT {ms:.6} {}", (peak_vram - base_vram).max(0));
    }
}
