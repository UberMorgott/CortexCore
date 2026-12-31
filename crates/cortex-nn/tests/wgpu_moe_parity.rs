//! Wave 39B: Portable WGPU (`Wgpu` / `Vulkan`) `V4MoeModel` FlashPairBias parity,
//! edge-case coverage, adapter `max_storage_buffer_binding_size` chunking guard, 5-step
//! `V4FusedAdamW` convergence, 2-run synced interleaved A/B benchmarks, and separate-process
//! CubeCL reserved VRAM probes.
//!
//! Honest adapter note: passing these tests validates Burn/CubeCL WGPU/Vulkan compute execution
//! on the reported hardware adapter (NVIDIA Vulkan on this workstation) only; it never implies
//! AMD ROCm or CUDA compatibility.

#![cfg(all(feature = "burn-ndarray", feature = "gpu-wgpu"))]

use std::sync::OnceLock;
use std::time::Instant;

use burn_autodiff::Autodiff;
use burn_autodiff::checkpoint::strategy::NoCheckpointing;
use burn_core::module::{AutodiffModule, Module, ModuleVisitor, Param};
use burn_core::tensor::backend::{AutodiffBackend, Backend};
use burn_core::tensor::{Int, Tensor, TensorData};
use burn_ndarray::{NdArray, NdArrayDevice};
use burn_nn::Linear;
use burn_wgpu::graphics::AutoGraphicsApi;
use burn_wgpu::{RuntimeOptions, Vulkan, Wgpu, WgpuDevice, init_setup};
use cortex_env::SplitMix64;
use cortex_nn::v4_burn::{
    set_wgpu_elemwise_switches, set_wgpu_flash_attn_switch, set_wgpu_policy_switches,
};
use cortex_nn::v4_moe::{CpuV4MoeNet, CpuV4MoeScratch};
use cortex_nn::v4_moe_burn::{
    set_wgpu_moe_flash_pair_bias_switch, set_wgpu_moe_max_storage_bytes_override,
    set_wgpu_moe_sparse_enabled, wgpu_moe_max_storage_buffer_bytes,
    wgpu_moe_sparse_dispatch_count,
};
use cortex_nn::{
    PAIR_BUCKETS_TACTICAL, PAIR_JOINT_COUNT_TACTICAL, V4Config, V4FusedAdamWConfig, V4MoeConfig,
    V4MoeFfn, V4MoeModel, masked_t2_kl_loss,
};

type CpuAd = Autodiff<NdArray<f32>, NoCheckpointing>;
type WgpuAd = Autodiff<Wgpu<f32, i32, u32>, NoCheckpointing>;
type WgpuPlain = Wgpu<f32, i32, u32>;
type VulkanAd = Autodiff<Vulkan<f32, i32>, NoCheckpointing>;
type VulkanPlain = Vulkan<f32, i32>;

struct WgpuHardwareHandle {
    device: WgpuDevice,
    adapter_desc: String,
    max_storage_bytes: u64,
}

fn init_wgpu_gpu() -> &'static WgpuHardwareHandle {
    static HANDLE: OnceLock<WgpuHardwareHandle> = OnceLock::new();
    HANDLE.get_or_init(|| {
        let device = WgpuDevice::default();
        let setup = init_setup::<AutoGraphicsApi>(&device, RuntimeOptions::default());
        let info = setup.adapter.get_info();
        let device_type = format!("{:?}", info.device_type);
        let backend = format!("{:?}", info.backend);
        let adapter_desc = format!(
            "adapter=\"{}\" vendor=0x{:04x} device=0x{:04x} type={} backend={} driver=\"{}\" driver_info=\"{}\"",
            info.name,
            info.vendor,
            info.device,
            device_type,
            backend,
            info.driver,
            info.driver_info
        );
        let max_storage_bytes = wgpu_moe_max_storage_buffer_bytes::<WgpuPlain>(&device)
            .expect("WgpuDevice must report max_page_size");
        eprintln!(
            "[Wave39B WGPU] {adapter_desc} | max_storage_buffer_bytes={} ({:.1} MiB) | note=NVIDIA Vulkan only, never implies AMD ROCm/CUDA",
            max_storage_bytes,
            max_storage_bytes as f64 / (1024.0 * 1024.0),
        );
        assert!(
            device_type == "DiscreteGpu" || device_type == "IntegratedGpu",
            "WGPU adapter must be a hardware GPU, got {device_type} ({adapter_desc})"
        );
        assert_ne!(backend, "Noop", "WGPU backend must not be Noop");
        let name_lc = info.name.to_ascii_lowercase();
        for forbidden in ["warp", "llvmpipe", "swiftshader", "lavapipe", "software"] {
            assert!(
                !name_lc.contains(forbidden),
                "WGPU selected software adapter matching '{forbidden}' ({adapter_desc})"
            );
        }
        WgpuHardwareHandle {
            device,
            adapter_desc,
            max_storage_bytes,
        }
    })
}

struct Wave39bGuard;
impl Drop for Wave39bGuard {
    fn drop(&mut self) {
        set_wgpu_elemwise_switches(true, true);
        set_wgpu_flash_attn_switch(true);
        set_wgpu_policy_switches(true, true, true);
        set_wgpu_moe_flash_pair_bias_switch(true);
        set_wgpu_moe_sparse_enabled(true);
        set_wgpu_moe_max_storage_bytes_override(0);
    }
}

fn rand_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    (0..len)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

#[inline]
fn max_finite(a: f32, b: f32) -> f32 {
    assert!(
        a.is_finite() && b.is_finite(),
        "non-finite error value: a={a}, b={b}"
    );
    a.max(b)
}

fn counts_f32_to_u64_exact(vals: Vec<f32>, label: &str) -> Vec<u64> {
    vals.into_iter()
        .enumerate()
        .map(|(i, v)| {
            assert!(
                v.is_finite() && v >= 0.0 && (v - v.round()).abs() <= 1e-4,
                "[{label}] routing count[{i}] is not a non-negative exact integer: {v}"
            );
            v.round() as u64
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: x={x}, y={y}");
        m = max_finite(m, (x - y).abs());
    }
    m
}

fn mae_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value: x={x}, y={y}");
            (x - y).abs()
        })
        .sum::<f32>()
        / a.len().max(1) as f32
}

fn push_param_grad<B: AutodiffBackend, const D: usize>(
    out: &mut Vec<(String, Vec<f32>)>,
    name: String,
    param: &Param<Tensor<B, D>>,
    grads: &B::Gradients,
) {
    let g = param
        .grad(grads)
        .unwrap_or_else(|| panic!("missing grad for {name}"))
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("f32 grad");
    assert!(g.iter().all(|v| v.is_finite()), "non-finite grad for {name}");
    out.push((name, g));
}

fn push_linear_grads<B: AutodiffBackend>(
    out: &mut Vec<(String, Vec<f32>)>,
    name: &str,
    lin: &Linear<B>,
    grads: &B::Gradients,
) {
    push_param_grad(out, format!("{name}.weight"), &lin.weight, grads);
    if let Some(ref b) = lin.bias {
        push_param_grad(out, format!("{name}.bias"), b, grads);
    }
}

fn collect_moe_model_grads<B: AutodiffBackend>(
    model: &V4MoeModel<B>,
    grads: &B::Gradients,
) -> Vec<(String, Vec<f32>)> {
    let mut out = Vec::new();
    push_linear_grads(&mut out, "enc_linear", &model.enc_linear, grads);
    if let Some(ref fp) = model.film_proj {
        push_linear_grads(&mut out, "film_proj", fp, grads);
    }
    push_param_grad(&mut out, "pair_table".to_string(), &model.pair_table, grads);
    if let Some(ref ptd) = model.pair_table_dyn {
        push_param_grad(&mut out, "pair_table_dyn".to_string(), ptd, grads);
    }
    for (li, layer) in model.layers.iter().enumerate() {
        push_param_grad(&mut out, format!("L{li}.norm1.gamma"), &layer.norm1.gamma, grads);
        push_linear_grads(&mut out, &format!("L{li}.qkv"), &layer.qkv, grads);
        push_linear_grads(&mut out, &format!("L{li}.o_proj"), &layer.o_proj, grads);
        push_param_grad(&mut out, format!("L{li}.norm2.gamma"), &layer.norm2.gamma, grads);
        if let Some(ref sg) = layer.smolgen_proj {
            push_linear_grads(&mut out, &format!("L{li}.smolgen_proj"), sg, grads);
        }
        push_linear_grads(&mut out, &format!("L{li}.moe.router"), &layer.moe.router, grads);
        push_linear_grads(&mut out, &format!("L{li}.moe.shared.gu"), &layer.moe.shared.gate_up, grads);
        push_linear_grads(&mut out, &format!("L{li}.moe.shared.dn"), &layer.moe.shared.down, grads);
        for (ei, exp) in layer.moe.routed.iter().enumerate() {
            push_linear_grads(&mut out, &format!("L{li}.moe.r{ei}.gu"), &exp.gate_up, grads);
            push_linear_grads(&mut out, &format!("L{li}.moe.r{ei}.dn"), &exp.down, grads);
        }
    }
    push_param_grad(&mut out, "final_norm.gamma".to_string(), &model.final_norm.gamma, grads);
    for (name, lin) in [
        ("val_fc1", &model.val_fc1),
        ("val_fc2", &model.val_fc2),
        ("act_proj", &model.act_proj),
        ("actor_proj", &model.actor_proj),
        ("target_proj", &model.target_proj),
        ("pol_k", &model.pol_k),
        ("pol_v", &model.pol_v),
        ("pol_o", &model.pol_o),
        ("pol_fc1", &model.pol_fc1),
        ("pol_fc2", &model.pol_fc2),
        ("survival_head", &model.survival_head),
    ] {
        push_linear_grads(&mut out, name, lin, grads);
    }
    out
}

fn compare_grads(a: &[(String, Vec<f32>)], b: &[(String, Vec<f32>)]) -> (f32, String) {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    for ((na, va), (nb, vb)) in a.iter().zip(b.iter()) {
        assert_eq!(na, nb);
        let err = max_abs_diff(va, vb);
        if err > worst {
            worst = err;
            worst_name.clone_from(na);
        }
    }
    (worst, worst_name)
}

fn flatten_model_params<B: Backend>(model: &V4MoeModel<B>) -> Vec<f32> {
    struct Collector(Vec<f32>);
    impl<B: Backend> ModuleVisitor<B> for Collector {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let v = param
                .val()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("param f32");
            self.0.extend_from_slice(&v);
        }
    }
    let mut c = Collector(Vec::new());
    model.visit(&mut c);
    c.0
}

fn build_active_cpu_moe_net(cfg: V4MoeConfig, seed: u64) -> CpuV4MoeNet {
    let cdev = NdArrayDevice::default();
    let mut m = V4MoeModel::<CpuAd>::new(cfg, &cdev).expect("init V4MoeModel");
    let base = cfg.base;
    let mut rng = SplitMix64::new(seed);
    let mut fill = |len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
    };
    let pt_len = base.n_layers * base.n_heads * base.pair_buckets;
    m.pair_table = Param::initialized(
        m.pair_table.id,
        Tensor::<CpuAd, 3>::from_data(
            TensorData::new(fill(pt_len, 0.18), [base.n_layers, base.n_heads, base.pair_buckets]),
            &cdev,
        )
        .require_grad(),
    );
    if let Some(ref ptd) = m.pair_table_dyn {
        m.pair_table_dyn = Some(Param::initialized(
            ptd.id,
            Tensor::<CpuAd, 3>::from_data(
                TensorData::new(fill(pt_len, 0.14), [base.n_layers, base.n_heads, base.pair_buckets]),
                &cdev,
            )
            .require_grad(),
        ));
    }
    if let Some(ref mut fp) = m.film_proj {
        let fd = base.film_out_dim();
        fp.weight = Param::initialized(
            fp.weight.id,
            Tensor::<CpuAd, 2>::from_data(
                TensorData::new(fill(base.goal_dim * fd, 0.05), [base.goal_dim, fd]),
                &cdev,
            )
            .require_grad(),
        );
    }
    for (li, layer) in m.layers.iter_mut().enumerate() {
        if let Some(ref mut sg) = layer.smolgen_proj {
            let sg_out = 2 * base.n_heads;
            sg.weight = Param::initialized(
                sg.weight.id,
                Tensor::<CpuAd, 2>::from_data(
                    TensorData::new(fill(base.d_model * sg_out, 0.05), [base.d_model, sg_out]),
                    &cdev,
                )
                .require_grad(),
            );
        }
        for (ei, rb) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
            *rb = ((ei as f32) - (cfg.num_routed_experts as f32) * 0.5 + (li as f32) * 0.25) * 0.03;
        }
    }
    m.to_cpu_moe_net()
}

fn set_det_survival_head<B: AutodiffBackend>(
    model: &mut V4MoeModel<B>,
    sw: &[f32],
    sb: &[f32],
    device: &B::Device,
) {
    let w_dims = model.survival_head.weight.val().dims();
    model.survival_head.weight = Param::initialized(
        model.survival_head.weight.id,
        Tensor::<B, 2>::from_data(TensorData::new(sw.to_vec(), w_dims), device).require_grad(),
    );
    if let Some(ref bp) = model.survival_head.bias {
        let b_dims = bp.val().dims();
        model.survival_head.bias = Some(Param::initialized(
            bp.id,
            Tensor::<B, 1>::from_data(TensorData::new(sb.to_vec(), b_dims), device).require_grad(),
        ));
    }
}

/// Comprehensive `V4MoeFfn` WGPU/Vulkan edge-case parity:
/// - `K ∈ {1, 8, 32}`, `top_k ∈ {1, 2, 8}`
/// - Equal & unequal `s_ff != e_ff`
/// - Frozen experts (partial routed, shared-only, all experts frozen)
/// - All-masked batch item & all-masked entire batch + empty experts
/// - Deterministic smaller-index ties
/// - Exact device routing counts vs CPU `NdArray` & unfused WGPU
/// - Adapter `max_storage_buffer_binding_size` chunking & fallback guard
#[test]
#[ignore = "Wave 39B: Live WGPU/Vulkan V4MoeFfn edge-case parity; run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave39b_moe_ffn_edge_parity() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);

    let hw = init_wgpu_gpu();
    let wdev = &hw.device;
    let cdev = NdArrayDevice::default();

    assert!(hw.max_storage_bytes >= 128 * 1024 * 1024);

    // 0. Standalone single-expert `V4MoeExpertBurn::forward` parity (K=1 expert SwiGLU path)
    //    + verify `V4MoeConfig::validate()` rejects K=1 (`num_routed_experts < 2`).
    {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        assert!(base_cfg.with_moe(1, 1, 64, 64).validate().is_err());

        let (m, d, d_ff) = (24usize, 64usize, 96usize);
        let gu_v = rand_vec(d * 2 * d_ff, 39_050, 0.2);
        let dn_v = rand_vec(d_ff * d, 39_051, 0.2);
        let x_v = rand_vec(m * d, 39_052, 0.7);
        let wl_v = rand_vec(m * d, 39_053, 0.3);

        let build_exp = |dev: &WgpuDevice| -> cortex_nn::V4MoeExpertBurn<WgpuAd> {
            let mut e = cortex_nn::V4MoeExpertBurn::<WgpuAd>::new(d, d_ff, dev);
            e.gate_up.weight = Param::initialized(
                e.gate_up.weight.id,
                Tensor::<WgpuAd, 2>::from_data(TensorData::new(gu_v.clone(), [d, 2 * d_ff]), dev)
                    .require_grad(),
            );
            e.down.weight = Param::initialized(
                e.down.weight.id,
                Tensor::<WgpuAd, 2>::from_data(TensorData::new(dn_v.clone(), [d_ff, d]), dev)
                    .require_grad(),
            );
            e
        };
        let run_exp = |dev: &WgpuDevice| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let exp = build_exp(dev);
            let x = Tensor::<WgpuAd, 2>::from_data(TensorData::new(x_v.clone(), [m, d]), dev)
                .require_grad();
            let wl = Tensor::<WgpuAd, 2>::from_data(TensorData::new(wl_v.clone(), [m, d]), dev);
            let y = exp.forward(x.clone(), d_ff);
            let y_v = y.clone().inner().into_data().to_vec::<f32>().unwrap();
            let g = (y * wl).sum().backward();
            let dx = x.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dgu = exp.gate_up.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            (y_v, dx, dgu)
        };
        let (yf, dxf, dguf) = run_exp(wdev);
        let mut exp_c = cortex_nn::V4MoeExpertBurn::<CpuAd>::new(d, d_ff, &cdev);
        exp_c.gate_up.weight = Param::initialized(
            exp_c.gate_up.weight.id,
            Tensor::<CpuAd, 2>::from_data(TensorData::new(gu_v, [d, 2 * d_ff]), &cdev)
                .require_grad(),
        );
        exp_c.down.weight = Param::initialized(
            exp_c.down.weight.id,
            Tensor::<CpuAd, 2>::from_data(TensorData::new(dn_v, [d_ff, d]), &cdev).require_grad(),
        );
        let xc = Tensor::<CpuAd, 2>::from_data(TensorData::new(x_v, [m, d]), &cdev).require_grad();
        let wlc = Tensor::<CpuAd, 2>::from_data(TensorData::new(wl_v, [m, d]), &cdev);
        let yc = exp_c.forward(xc.clone(), d_ff);
        let yu = yc.clone().inner().into_data().to_vec::<f32>().unwrap();
        let gc = (yc * wlc).sum().backward();
        let dxu = xc.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
        let dguu = exp_c.gate_up.weight.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(max_abs_diff(&yf, &yu) < 2e-4, "single-expert fwd mismatch");
        assert!(max_abs_diff(&dxf, &dxu) < 5e-4, "single-expert dx mismatch");
        assert!(max_abs_diff(&dguf, &dguu) < 5e-4, "single-expert dgu mismatch");
    }

    // 1. Sweep K ∈ {2, 8, 32}, top_k ∈ {1, 2, 8}, equal & unequal s_ff != e_ff, partial/all-masked, empty experts.
    #[allow(clippy::type_complexity)]
    let cases: &[(&str, usize, usize, usize, usize, bool, bool, u64)] = &[
        // (label, K, top_k, s_ff, e_ff, skew_empty_experts, all_masked_batch, seed)
        ("k2_tk1_eq", 2, 1, 64, 64, false, false, 39_101),
        ("k2_tk2_uneq", 2, 2, 96, 64, false, false, 39_100),
        ("k8_tk1_eq", 8, 1, 128, 128, true, false, 39_102),
        ("k8_tk2_eq_allmask", 8, 2, 128, 128, true, true, 39_103),
        ("k8_tk8_eq", 8, 8, 64, 64, false, false, 39_104),
        ("k8_tk2_uneq_128_64", 8, 2, 128, 64, true, false, 39_105),
        ("k8_tk2_uneq_64_128", 8, 2, 64, 128, false, false, 39_106),
        ("k32_tk1_eq", 32, 1, 32, 32, true, false, 39_107),
        ("k32_tk2_uneq", 32, 2, 64, 32, true, false, 39_108),
        ("k32_tk8_eq", 32, 8, 32, 32, false, false, 39_109),
    ];

    for &(label, k, top_k, s_ff, e_ff, skew_empty, all_masked, seed) in cases {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(k, top_k, s_ff, e_ff);
        let d = base_cfg.d_model;
        let (b, n) = (3usize, 12usize);
        let t = b * n;

        let mut ffn_c = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap();
        if skew_empty && k >= 4 {
            // Force some experts to be heavily favored and others completely empty (0 tokens).
            for (ei, rb) in ffn_c.routing_bias_mut().iter_mut().enumerate() {
                *rb = if ei < top_k { 4.0 } else if ei >= k - 2 { -8.0 } else { 0.0 };
            }
        }
        let cpu_ffn = ffn_c.to_cpu_moe_ffn();

        let x_v = rand_vec(t * d, seed, 0.7);
        let w_loss_v = rand_vec(t * d, seed + 1, 0.3);
        let mut mask_v = vec![1.0f32; t];
        if all_masked {
            mask_v.fill(0.0);
        } else {
            // Batch 0 all-masked, batch 1 partial-masked, batch 2 active.
            for v in mask_v.iter_mut().take(n) {
                *v = 0.0;
            }
            mask_v[n + n - 1] = 0.0;
            mask_v[n + n - 2] = 0.0;
        }

        // Reference CPU Burn + CpuV4MoeFfn
        let x_c = Tensor::<CpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), &cdev)
            .require_grad();
        let m_c = Tensor::<CpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &cdev);
        let wl_c = Tensor::<CpuAd, 3>::from_data(TensorData::new(w_loss_v.clone(), [b, n, d]), &cdev);
        let (y_c, cnt_c) = ffn_c.forward_device(x_c.clone(), Some(&m_c));
        let y_c_v = y_c.clone().inner().into_data().to_vec::<f32>().unwrap();
        let cnt_c_u64 = counts_f32_to_u64_exact(
            cnt_c.inner().into_data().to_vec::<f32>().unwrap(),
            label,
        );
        let g_c = (y_c * wl_c).sum().backward();
        let dx_c = x_c.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();
        let drw_c = ffn_c.router.weight.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();
        let dsg_c = ffn_c.shared.gate_up.weight.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();
        let dr0_c = ffn_c.routed[0].gate_up.weight.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();
        let drlast_c = ffn_c.routed[k - 1].gate_up.weight.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();

        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);
        let mut y_cpu_raw = vec![0.0f32; t * d];
        let mut cnt_cpu_raw = vec![0u64; k];
        cpu_ffn.forward(&x_v, Some(&mask_v), &mut y_cpu_raw, Some(&mut cnt_cpu_raw), &mut sc);
        assert_eq!(cnt_c_u64, cnt_cpu_raw, "[{label}] CPU burn vs CpuV4MoeFfn counts");

        // Run WGPU vs CPU NdArray
        let ffn_w = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
            .unwrap()
            .load_from_cpu_ffn(&cpu_ffn, wdev);
        let x_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
            .require_grad();
        let m_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
        let wl_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(w_loss_v.clone(), [b, n, d]), wdev);
        let (y_w, cnt_w) = ffn_w.forward_device(x_w.clone(), Some(&m_w));
        let yf = y_w.clone().inner().into_data().to_vec::<f32>().unwrap();
        let cf = counts_f32_to_u64_exact(
            cnt_w.inner().into_data().to_vec::<f32>().unwrap(),
            label,
        );
        let g_w = (y_w * wl_w).sum().backward();
        let dxf = x_w.grad(&g_w).unwrap().into_data().to_vec::<f32>().unwrap();
        let drwf = ffn_w.router.weight.grad(&g_w).unwrap().into_data().to_vec::<f32>().unwrap();
        let dsgf = ffn_w.shared.gate_up.weight.grad(&g_w).unwrap().into_data().to_vec::<f32>().unwrap();
        let dr0f = ffn_w.routed[0].gate_up.weight.grad(&g_w).unwrap().into_data().to_vec::<f32>().unwrap();
        let drlf = ffn_w.routed[k - 1].gate_up.weight.grad(&g_w).unwrap().into_data().to_vec::<f32>().unwrap();

        assert_eq!(cf, cnt_cpu_raw, "[{label}] WGPU counts mismatch");
        if all_masked {
            assert!(cf.iter().all(|&c| c == 0), "[{label}] all-masked counts must be 0");
            assert!(drlf.iter().all(|&v| v.abs() < 1e-6), "[{label}] all-masked routed grad must be 0");
        } else if skew_empty && k >= 4 {
            assert_eq!(cf[k - 1], 0, "[{label}] expected empty expert k-1");
            assert!(drlf.iter().all(|&v| v.abs() < 1e-6), "[{label}] empty expert grad must be 0");
        }

        let ef_c = max_abs_diff(&yf, &y_c_v);
        let g_fc = max_finite(
            max_finite(
                max_finite(max_abs_diff(&dxf, &dx_c), max_abs_diff(&drwf, &drw_c)),
                max_abs_diff(&dsgf, &dsg_c),
            ),
            max_finite(max_abs_diff(&dr0f, &dr0_c), max_abs_diff(&drlf, &drlast_c)),
        );
        eprintln!(
            "[Wave39B FFN {label:18}] K={k:2} top_k={top_k} {s_ff:3}/{e_ff:3} | vs CPU: fwd={ef_c:.2e} grad={g_fc:.2e} | counts_sum={}",
            cf.iter().sum::<u64>()
        );
        assert!(ef_c < 2e-4, "[{label}] fwd vs cpu={ef_c:.2e}");
        assert!(g_fc < 5e-4, "[{label}] grad vs cpu={g_fc:.2e}");
    }

    // 2. Deterministic ties on WGPU (all-zero router -> exact smaller-index selection 0..top_k).
    {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, 128, 64);
        let mut ffn_w = V4MoeFfn::<WgpuAd>::new(&cfg, wdev).unwrap();
        ffn_w.router.weight = Param::from_tensor(Tensor::<WgpuAd, 2>::zeros([64, 8], wdev));
        ffn_w.router.bias = Some(Param::from_tensor(Tensor::<WgpuAd, 1>::zeros([8], wdev)));
        let x_v = rand_vec(2 * 10 * 64, 39_201, 0.7);
        let mut m_v = vec![1.0f32; 20];
        m_v[9] = 0.0;
        m_v[19] = 0.0;
        let x_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [2, 10, 64]), wdev);
        let m_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [2, 10]), wdev);
        let (y_w, c_w) = ffn_w.forward_device(x_w, Some(&m_w));
        let counts = counts_f32_to_u64_exact(
            c_w.inner().into_data().to_vec::<f32>().unwrap(),
            "det_tie",
        );
        assert_eq!(counts, vec![18, 18, 0, 0, 0, 0, 0, 0], "deterministic tie-break failed");
        let cpu_ffn = ffn_w.to_cpu_moe_ffn();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, 20);
        let mut y_cpu = vec![0.0f32; 20 * 64];
        cpu_ffn.forward(&x_v, Some(&m_v), &mut y_cpu, None, &mut sc);
        let tie_err = max_abs_diff(&y_w.inner().into_data().to_vec::<f32>().unwrap(), &y_cpu);
        assert!(tie_err < 2e-4, "deterministic tie fwd err={tie_err:.2e}");
    }

    // 3. Frozen experts (partial routed frozen, shared frozen, all experts frozen) on Vulkan<u8> + Wgpu<u32>.
    for &(freeze_mode, s_ff, e_ff) in &[
        ("partial_routed_eq", 64usize, 64usize),
        ("partial_routed_uneq", 96, 64),
        ("shared_frozen_uneq", 96, 64),
        ("all_experts_frozen", 64, 64),
    ] {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, s_ff, e_ff);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        let x_v = rand_vec(2 * 8 * 64, 39_300, 0.7);
        let wl_v = rand_vec(2 * 8 * 64, 39_301, 0.4);
        let m_v = vec![1.0f32; 16];

        let apply_freeze = |ffn: &mut V4MoeFfn<VulkanAd>| {
            let freeze_lin = |lin: &mut Linear<VulkanAd>| {
                let w = lin.weight.val().set_require_grad(false);
                lin.weight = Param::initialized(lin.weight.id, w);
            };
            match freeze_mode {
                "partial_routed_eq" | "partial_routed_uneq" => {
                    for exp in ffn.routed.iter_mut().take(4) {
                        freeze_lin(&mut exp.gate_up);
                        freeze_lin(&mut exp.down);
                    }
                }
                "shared_frozen_uneq" => {
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                }
                "all_experts_frozen" => {
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                    for exp in &mut ffn.routed {
                        freeze_lin(&mut exp.gate_up);
                        freeze_lin(&mut exp.down);
                    }
                }
                _ => unreachable!(),
            }
        };
        let apply_freeze_cpu = |ffn: &mut V4MoeFfn<CpuAd>| {
            let freeze_lin = |lin: &mut Linear<CpuAd>| {
                let w = lin.weight.val().set_require_grad(false);
                lin.weight = Param::initialized(lin.weight.id, w);
            };
            match freeze_mode {
                "partial_routed_eq" | "partial_routed_uneq" => {
                    for exp in ffn.routed.iter_mut().take(4) {
                        freeze_lin(&mut exp.gate_up);
                        freeze_lin(&mut exp.down);
                    }
                }
                "shared_frozen_uneq" => {
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                }
                "all_experts_frozen" => {
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                    for exp in &mut ffn.routed {
                        freeze_lin(&mut exp.gate_up);
                        freeze_lin(&mut exp.down);
                    }
                }
                _ => unreachable!(),
            }
        };

        let mut ffn_vk = V4MoeFfn::<VulkanAd>::new(&cfg, wdev)
            .unwrap()
            .load_from_cpu_ffn(&cpu_ffn, wdev);
        apply_freeze(&mut ffn_vk);
        let x_vk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(x_v.clone(), [2, 8, 64]), wdev)
            .require_grad();
        let m_vk = Tensor::<VulkanAd, 2>::from_data(TensorData::new(m_v.clone(), [2, 8]), wdev);
        let wl_vk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(wl_v.clone(), [2, 8, 64]), wdev);
        let (y_vk, _) = ffn_vk.forward_device(x_vk.clone(), Some(&m_vk));
        let yf = y_vk.clone().inner().into_data().to_vec::<f32>().unwrap();
        let g_vk = (y_vk * wl_vk).sum().backward();
        let dxf = x_vk.grad(&g_vk).unwrap().into_data().to_vec::<f32>().unwrap();
        let drwf = ffn_vk.router.weight.grad(&g_vk).unwrap().into_data().to_vec::<f32>().unwrap();
        let dsgf = ffn_vk.shared.gate_up.weight.grad(&g_vk).map(|t| t.into_data().to_vec::<f32>().unwrap());
        let dr7f = ffn_vk.routed[7].gate_up.weight.grad(&g_vk).map(|t| t.into_data().to_vec::<f32>().unwrap());

        let mut ffn_cpu = V4MoeFfn::<CpuAd>::new(&cfg, &cdev)
            .unwrap()
            .load_from_cpu_ffn(&cpu_ffn, &cdev);
        apply_freeze_cpu(&mut ffn_cpu);
        let x_c = Tensor::<CpuAd, 3>::from_data(TensorData::new(x_v, [2, 8, 64]), &cdev)
            .require_grad();
        let m_c = Tensor::<CpuAd, 2>::from_data(TensorData::new(m_v, [2, 8]), &cdev);
        let wl_c = Tensor::<CpuAd, 3>::from_data(TensorData::new(wl_v, [2, 8, 64]), &cdev);
        let (y_c, _) = ffn_cpu.forward_device(x_c.clone(), Some(&m_c));
        let yu = y_c.clone().inner().into_data().to_vec::<f32>().unwrap();
        let g_c = (y_c * wl_c).sum().backward();
        let dxu = x_c.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();
        let drwu = ffn_cpu.router.weight.grad(&g_c).unwrap().into_data().to_vec::<f32>().unwrap();
        let dsgu = ffn_cpu.shared.gate_up.weight.grad(&g_c).map(|t| t.into_data().to_vec::<f32>().unwrap());
        let dr7u = ffn_cpu.routed[7].gate_up.weight.grad(&g_c).map(|t| t.into_data().to_vec::<f32>().unwrap());

        assert!(max_abs_diff(&yf, &yu) < 2e-4, "[{freeze_mode}] fwd mismatch");
        assert!(max_abs_diff(&dxf, &dxu) < 5e-4, "[{freeze_mode}] dx mismatch");
        assert!(max_abs_diff(&drwf, &drwu) < 5e-4, "[{freeze_mode}] router grad mismatch");
        assert_eq!(dsgf.is_some(), dsgu.is_some(), "[{freeze_mode}] shared grad presence");
        if let (Some(a), Some(b)) = (dsgf, dsgu) {
            assert!(max_abs_diff(&a, &b) < 5e-4, "[{freeze_mode}] shared grad mismatch");
        }
        assert_eq!(dr7f.is_some(), dr7u.is_some(), "[{freeze_mode}] r7 grad presence");
        if let (Some(a), Some(b)) = (dr7f, dr7u) {
            assert!(max_abs_diff(&a, &b) < 5e-4, "[{freeze_mode}] r7 grad mismatch");
        }
        eprintln!("[Wave39B Frozen {freeze_mode:20}] Vulkan<u8> vs CPU PASS");
    }

    // 4. Adapter `max_storage_buffer_binding_size` chunking & unsupported-shape rejection parity.
    //    For T=512 ([16, 32, 64]), K=8, top_k=2, d=64, s_ff=64/96, e_ff=64:
    //    - cubek-128-row-padded router_w [128, 128]*4 = 64 KiB, single_expert_w = 64 KiB,
    //      io [512, 64]*4 = 128 KiB, w_gu_stack = 256 KiB (sparse row = 1 KiB -> max_chunk=256),
    //      router/per-expert row = 512 B (192 KiB -> max_rows=384 -> 2 chunks).
    {
        let (b, n, d) = (16usize, 32usize, 64usize);
        let x_v = rand_vec(b * n * d, 39_400, 0.5);
        let wl_v = rand_vec(b * n * d, 39_401, 0.25);
        let m_v = vec![1.0f32; b * n];

        // (a) Valid chunked limits: sparse 2-chunk (256 KiB) and per-expert 2-chunk (192 KiB).
        for &(label, s_ff, e_ff, override_bytes, expect_sparse_min_dispatches) in &[
            ("chunk_eq_256KiB", 64usize, 64usize, 262_144u64, 2u64),
            ("chunk_uneq_256KiB", 96, 64, 262_144u64, 2u64),
            ("chunk_eq_192KiB", 64, 64, 196_608u64, 0u64),
            ("chunk_uneq_192KiB", 96, 64, 196_608u64, 0u64),
        ] {
            let base_cfg =
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, d, 2, 2, 128, 32);
            let cfg = base_cfg.with_moe(8, 2, s_ff, e_ff);
            let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();

            set_wgpu_moe_flash_pair_bias_switch(true);
            set_wgpu_moe_sparse_enabled(true);
            set_wgpu_moe_max_storage_bytes_override(0);
            let ffn_ref = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let x_ref =
                Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
                    .require_grad();
            let m_ref = Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
            let wl_ref =
                Tensor::<WgpuAd, 3>::from_data(TensorData::new(wl_v.clone(), [b, n, d]), wdev);
            let (y_ref, _) = ffn_ref.forward_device(x_ref.clone(), Some(&m_ref));
            let y_ref_v = y_ref.clone().inner().into_data().to_vec::<f32>().unwrap();
            let g_ref = (y_ref * wl_ref).sum().backward();
            let dx_ref = x_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap();
            let dsg_ref = ffn_ref
                .shared
                .gate_up
                .weight
                .grad(&g_ref)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap();

            set_wgpu_moe_max_storage_bytes_override(override_bytes);
            let before = wgpu_moe_sparse_dispatch_count();
            let ffn_lim = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let x_lim =
                Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
                    .require_grad();
            let m_lim = Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
            let wl_lim =
                Tensor::<WgpuAd, 3>::from_data(TensorData::new(wl_v.clone(), [b, n, d]), wdev);
            let (y_lim, _) = ffn_lim.forward_device(x_lim.clone(), Some(&m_lim));
            let y_lim_v = y_lim.clone().inner().into_data().to_vec::<f32>().unwrap();
            let g_lim = (y_lim * wl_lim).sum().backward();
            let dx_lim = x_lim.grad(&g_lim).unwrap().into_data().to_vec::<f32>().unwrap();
            let dsg_lim = ffn_lim
                .shared
                .gate_up
                .weight
                .grad(&g_lim)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let dispatches = wgpu_moe_sparse_dispatch_count().saturating_sub(before);
            set_wgpu_moe_max_storage_bytes_override(0);

            if expect_sparse_min_dispatches > 0 {
                assert!(
                    dispatches >= expect_sparse_min_dispatches,
                    "[{label}] expected >= {expect_sparse_min_dispatches} chunked sparse dispatches, got {dispatches}"
                );
            } else {
                assert_eq!(
                    dispatches, 0,
                    "[{label}] expected 0 sparse dispatches under cap {override_bytes}B, got {dispatches}"
                );
            }
            let e_y = max_abs_diff(&y_ref_v, &y_lim_v);
            let e_dx = max_abs_diff(&dx_ref, &dx_lim);
            let e_sg = max_abs_diff(&dsg_ref, &dsg_lim);
            eprintln!(
                "[Wave39B StorageGuard {label:20}] limit={override_bytes}B dispatches={dispatches} | fwd={e_y:.2e} dx={e_dx:.2e} dsg={e_sg:.2e}"
            );
            assert!(
                e_y < 1e-4 && e_dx < 2e-4 && e_sg < 2e-4,
                "[{label}] parity failed: fwd={e_y:.2e} dx={e_dx:.2e} dsg={e_sg:.2e}"
            );
        }

        // (b) Unsupported limits (16 KiB and 64 B cannot fit the 64 KiB cubek-128-row-padded
        //     router/single-expert weight): must reject explicitly instead of silently exceeding cap.
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, d, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, 64, 64);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        for &(label, override_bytes) in &[
            ("unsupported_16KiB", 16_384u64),
            ("unsupported_64B", 64u64),
        ] {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                set_wgpu_moe_flash_pair_bias_switch(true);
                set_wgpu_moe_sparse_enabled(true);
                set_wgpu_moe_max_storage_bytes_override(override_bytes);
                let ffn_lim = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
                    .unwrap()
                    .load_from_cpu_ffn(&cpu_ffn, wdev);
                let x_lim = Tensor::<WgpuAd, 3>::from_data(
                    TensorData::new(x_v.clone(), [b, n, d]),
                    wdev,
                )
                .require_grad();
                let m_lim =
                    Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
                let _ = ffn_lim.forward_device(x_lim, Some(&m_lim));
            }));
            set_wgpu_moe_max_storage_bytes_override(0);
            assert!(
                res.is_err(),
                "[{label}] limit={override_bytes}B must reject unsupported shape instead of silently exceeding cap"
            );
            eprintln!(
                "[Wave39B StorageGuard {label:20}] limit={override_bytes}B rejected unsupported shape PASS"
            );
        }
    }
}

/// Full `V4MoeModel` static & Smolgen parity (Wave 39B WGPU FlashPairBias vs unfused WGPU & CPU
/// `NdArray`) with 5-step `V4FusedAdamW` + device routing bias updates.
#[test]
#[ignore = "Wave 39B: Full V4MoeModel WGPU/Vulkan 5-step V4FusedAdamW parity vs unfused WGPU & CPU; run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave39b_v4_moe_model_5step_adamw_parity() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);

    let hw = init_wgpu_gpu();
    let wdev = &hw.device;
    let cdev = NdArrayDevice::default();

    let opt_cfg = V4FusedAdamWConfig::new()
        .with_beta1(0.9)
        .with_beta2(0.999)
        .with_eps(1e-8)
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let cases: &[(&str, V4MoeConfig, usize, usize, usize, bool, u64)] = &[
        (
            "tact192_static_eq_n32",
            V4Config::tactical_192x3().with_smolgen(false).with_moe(8, 2, 128, 128),
            3,
            32,
            8,
            false,
            39_501,
        ),
        (
            "tact192_smolgen_eq_n32",
            V4Config::tactical_192x3().with_smolgen(true).with_moe(8, 2, 128, 128),
            3,
            32,
            8,
            true,
            39_502,
        ),
        (
            "tact192_smolgen_uneq_n16",
            V4Config::tactical_192x3().with_smolgen(true).with_moe(8, 2, 128, 64),
            2,
            16,
            6,
            false,
            39_503,
        ),
    ];

    for &(label, cfg, b, n, a, all_mask_b0, seed) in cases {
        let base = cfg.base;
        let init_cpu = build_active_cpu_moe_net(cfg, seed);
        let surv_w = rand_vec(base.d_model * 3, seed + 10, 0.1);
        let surv_b = rand_vec(3, seed + 11, 0.05);

        let ent_v = rand_vec(b * n * base.entity_dim, seed + 20, 0.5);
        let mut mask_v = vec![1.0f32; b * n];
        for bi in 0..b {
            if all_mask_b0 && bi == 0 {
                for j in 0..n {
                    mask_v[bi * n + j] = 0.0;
                }
            } else {
                mask_v[bi * n + (n - 1)] = 0.0;
            }
        }
        let mut rng = SplitMix64::new(seed + 21);
        let pair_v: Vec<i32> = (0..b * n * n)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let goal_v = rand_vec(b * base.goal_dim, seed + 22, 0.5);
        let act_v = rand_vec(b * a * base.action_dim, seed + 23, 0.5);
        let ai_v: Vec<i32> = (0..b * a).map(|k| if k % 5 == 0 { -1 } else { (k % (n - 1)) as i32 }).collect();
        let ti_v: Vec<i32> = (0..b * a).map(|k| if k % 4 == 0 { -1 } else { ((k + 2) % (n - 1)) as i32 }).collect();
        let t_pol_v = rand_vec(b * a, seed + 24, 1.0);
        let a_mask_v = vec![1.0f32; b * a];

        #[allow(clippy::type_complexity)]
        let run_5steps = |flash_on: bool| -> (Vec<f32>, Vec<Vec<u64>>, Vec<(String, Vec<f32>)>, Vec<f32>, Vec<Vec<f32>>, f32, Vec<f32>) {
            set_wgpu_moe_flash_pair_bias_switch(flash_on);
            let mut m = V4MoeModel::<WgpuAd>::from_cpu_moe_net(&init_cpu, wdev);
            set_det_survival_head(&mut m, &surv_w, &surv_b, wdev);
            let mut opt = opt_cfg.init::<WgpuAd>();

            let ent = Tensor::<WgpuAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), wdev);
            let mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
            let pair = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
            let goal = Tensor::<WgpuAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), wdev);
            let act = Tensor::<WgpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), wdev);
            let ai = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
            let ti = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
            let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
            let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

            // Step 0 + plain valid() inference check
            let (val_toks, _) = m.valid().forward_trunk_with_counts(
                ent.clone().inner(),
                mask.clone().inner(),
                pair.clone().inner(),
                Some(goal.clone().inner()),
            );
            let val_v = val_toks.into_data().to_vec::<f32>().unwrap();

            let (o0, lc0) = m.forward_with_counts(
                ent.clone(),
                mask.clone(),
                pair.clone(),
                Some(goal.clone()),
                act.clone(),
                ai.clone(),
                ti.clone(),
            );
            let fwd0 = o0.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
            let counts0 = counts_ad_to_u64(&lc0);
            let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o0.value.hl_logits.powf_scalar(2.0).mean()
                + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
            let g0 = l0.backward();
            let grads0 = collect_moe_model_grads(&m, &g0);
            m = opt.step(4e-4, m, g0);
            m.apply_routing_bias_updates_device(&lc0);

            let mut loss4 = 0.0f32;
            for step in 1..5 {
                let (o, lc) = m.forward_with_counts(
                    ent.clone(),
                    mask.clone(),
                    pair.clone(),
                    Some(goal.clone()),
                    act.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 4 {
                    loss4 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                m = opt.step(4e-4, m, g);
                m.apply_routing_bias_updates_device(&lc);
            }
            let w5 = flatten_model_params(&m);
            let rb5: Vec<Vec<f32>> = m.layers.iter().map(|l| l.moe.routing_bias().to_vec()).collect();
            (fwd0, counts0, grads0, w5, rb5, loss4, val_v)
        };

        // CPU NdArray 5-step reference
        let (fwd_c, counts_c, grads_c, w5_c, rb5_c, loss4_c) = {
            let mut m = V4MoeModel::<CpuAd>::from_cpu_moe_net(&init_cpu, &cdev);
            set_det_survival_head(&mut m, &surv_w, &surv_b, &cdev);
            let mut opt = opt_cfg.init::<CpuAd>();

            let ent = Tensor::<CpuAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), &cdev);
            let mask = Tensor::<CpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &cdev);
            let pair = Tensor::<CpuAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &cdev);
            let goal = Tensor::<CpuAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), &cdev);
            let act = Tensor::<CpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), &cdev);
            let ai = Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), &cdev);
            let ti = Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), &cdev);
            let t_pol = Tensor::<CpuAd, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), &cdev);
            let a_mask = Tensor::<CpuAd, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), &cdev);

            let (o0, lc0) = m.forward_with_counts(
                ent.clone(),
                mask.clone(),
                pair.clone(),
                Some(goal.clone()),
                act.clone(),
                ai.clone(),
                ti.clone(),
            );
            let fwd0 = o0.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
            let counts0 = counts_ad_to_u64(&lc0);
            let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o0.value.hl_logits.powf_scalar(2.0).mean()
                + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
            let g0 = l0.backward();
            let grads0 = collect_moe_model_grads(&m, &g0);
            m = opt.step(4e-4, m, g0);
            m.apply_routing_bias_updates_device(&lc0);

            let mut loss4 = 0.0f32;
            for step in 1..5 {
                let (o, lc) = m.forward_with_counts(
                    ent.clone(),
                    mask.clone(),
                    pair.clone(),
                    Some(goal.clone()),
                    act.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 4 {
                    loss4 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                m = opt.step(4e-4, m, g);
                m.apply_routing_bias_updates_device(&lc);
            }
            let rb5: Vec<Vec<f32>> = m.layers.iter().map(|l| l.moe.routing_bias().to_vec()).collect();
            (fwd0, counts0, grads0, flatten_model_params(&m), rb5, loss4)
        };

        let (fwd_u, cnt_u, grads_u, w5_u, rb5_u, loss4_u, val_u) = run_5steps(false);
        assert_eq!(cnt_u, counts_c, "[{label}] unfused WGPU vs CPU counts");
        assert_eq!(rb5_u, rb5_c, "[{label}] unfused WGPU vs CPU 5-step routing_bias");

        let (fwd_f, cnt_f, grads_f, w5_f, rb5_f, loss4_f, val_f) = run_5steps(true);
        assert_eq!(cnt_f, cnt_u, "[{label}] routing counts vs unfused WGPU");
        assert_eq!(cnt_f, counts_c, "[{label}] routing counts vs CPU");
        assert_eq!(rb5_f, rb5_u, "[{label}] 5-step routing_bias vs unfused WGPU");
        assert_eq!(rb5_f, rb5_c, "[{label}] 5-step routing_bias vs CPU");

        let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
        let val_fu = max_abs_diff(&val_f, &val_u);
        let (grad_fu, worst_fu) = compare_grads(&grads_f, &grads_u);
        let w5_fu_mae = mae_diff(&w5_f, &w5_u);
        let l4_fu = (loss4_f - loss4_u).abs();

        let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
        let (grad_fc, worst_fc) = compare_grads(&grads_f, &grads_c);
        let w5_fc_mae = mae_diff(&w5_f, &w5_c);
        let l4_fc = (loss4_f - loss4_c).abs();

        eprintln!(
            "[Wave39B 5-step {label} flash_b1] vs WGPU-unfused: fwd={fwd_fu:.2e} val={val_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) l4={l4_fu:.2e} w5_mae={w5_fu_mae:.2e} | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc}) l4={l4_fc:.2e} w5_mae={w5_fc_mae:.2e}"
        );
        assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
        assert!(val_fu < 2e-4, "[{label}] val_fu={val_fu:.2e}");
        assert!(grad_fu < 3e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
        assert!(l4_fu < 2e-4, "[{label}] l4_fu={l4_fu:.2e}");
        assert!(w5_fu_mae < 3e-5, "[{label}] w5_fu_mae={w5_fu_mae:.2e}");

        assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
        assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
        assert!(l4_fc < 5e-4, "[{label}] l4_fc={l4_fc:.2e}");
        assert!(w5_fc_mae < 5e-5, "[{label}] w5_fc_mae={w5_fc_mae:.2e}");

        // Also smoke-check Vulkan<u8> plain on Wave 39B FlashPairBias.
        set_wgpu_moe_flash_pair_bias_switch(true);
        let mv = V4MoeModel::<VulkanPlain>::from_cpu_moe_net(&init_cpu, wdev);
        let (tok_vk, lc_vk) = mv.forward_trunk_with_counts(
            Tensor::<VulkanPlain, 3>::from_data(TensorData::new(ent_v, [b, n, base.entity_dim]), wdev),
            Tensor::<VulkanPlain, 2>::from_data(TensorData::new(mask_v, [b, n]), wdev),
            Tensor::<VulkanPlain, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), wdev),
            Some(Tensor::<VulkanPlain, 2>::from_data(TensorData::new(goal_v, [b, base.goal_dim]), wdev)),
        );
        let vk_err = max_abs_diff(&tok_vk.into_data().to_vec::<f32>().unwrap(), &fwd_c);
        assert!(vk_err < 5e-4, "[{label}] VulkanPlain err={vk_err:.2e}");
        let vk_counts = counts_to_u64(&lc_vk);
        assert_eq!(vk_counts, counts_c, "[{label}] VulkanPlain counts mismatch");
    }
}

/// 2-run synced interleaved WGPU/Vulkan A/B benchmark for `V4MoeModel` (`192x3 K=8 top_k=2 128/128`):
/// compares `base` (unfused attn, W35A RMSNorm ON) vs `w39b` (Wave 39B FlashPairBias) across static
/// & Smolgen, train + infer.
#[test]
#[ignore = "Wave 39B: 2-run synced interleaved WGPU/Vulkan A/B benchmark (base vs W39B FlashPairBias); run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave39b_ab_bench() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);

    let hw = init_wgpu_gpu();
    let dev = &hw.device;
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let batches: Vec<usize> = std::env::var("W39B_BATCHES")
        .ok()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![128, 256]);
    let ns: Vec<usize> = std::env::var("W39B_NS")
        .ok()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![16, 32, 64]);

    let modes: &[(&str, bool)] = &[("base", false), ("w39b", true)];

    eprintln!(
        "[Wave39B A/B Bench] {} | max_storage={:.1} MiB | batches={batches:?} ns={ns:?} | note=NVIDIA Vulkan only, never implies AMD ROCm/CUDA",
        hw.adapter_desc,
        hw.max_storage_bytes as f64 / (1024.0 * 1024.0),
    );

    let ba = 16usize;
    for &(mode_label, smolgen) in &[("static", false), ("smolgen", true)] {
        let cfg = V4Config::tactical_192x3()
            .with_smolgen(smolgen)
            .with_moe(8, 2, 128, 128);
        let base = cfg.base;

        for &bs in &batches {
            for &bn in &ns {
                let mut rng = SplitMix64::new(39_800 + (bs as u64) * 31 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
                let ent_t = Tensor::<WgpuAd, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * base.entity_dim], [bs, bn, base.entity_dim]),
                    dev,
                );
                let mask_t = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
                let goal_t = Tensor::<WgpuAd, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * base.goal_dim], [bs, base.goal_dim]),
                    dev,
                );
                let act_t = Tensor::<WgpuAd, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * base.action_dim], [bs, ba, base.action_dim]),
                    dev,
                );
                let ai_t = Tensor::<WgpuAd, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    dev,
                );
                let ti_t = Tensor::<WgpuAd, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    dev,
                );
                let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
                let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

                // --- Training A/B ---
                let mut models: Vec<Option<V4MoeModel<WgpuAd>>> = (0..2)
                    .map(|_| Some(V4MoeModel::<WgpuAd>::new(cfg, dev).unwrap()))
                    .collect();
                let mut opts: Vec<_> = (0..2).map(|_| opt_cfg.init::<WgpuAd>()).collect();

                for _ in 0..2 {
                    for (mi, &(_, fl)) in modes.iter().enumerate() {
                        set_wgpu_moe_flash_pair_bias_switch(fl);
                        let m = models[mi].take().unwrap();
                        let (o, lc) = m.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        std::hint::black_box(&lc);
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let g = l.backward();
                        models[mi] = Some(opts[mi].step(4e-4, m, g));
                    }
                }
                WgpuAd::sync(dev).expect("train warmup sync");

                for run in 1..=2usize {
                    let rounds = 4usize;
                    let mut times = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
                    for r in 0..rounds {
                        for step_off in 0..2usize {
                            let mi = (r + run + step_off) % 2;
                            let (_, fl) = modes[mi];
                            set_wgpu_moe_flash_pair_bias_switch(fl);
                            WgpuAd::sync(dev).unwrap();
                            let t0 = Instant::now();
                            let m = models[mi].take().unwrap();
                            let (o, lc) = m.forward_with_counts(
                                ent_t.clone(),
                                mask_t.clone(),
                                pair_t.clone(),
                                Some(goal_t.clone()),
                                act_t.clone(),
                                ai_t.clone(),
                                ti_t.clone(),
                            );
                            std::hint::black_box(&lc);
                            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                + o.value.hl_logits.mean()
                                + o.policy_q.sibling_q.mean();
                            let g = l.backward();
                            models[mi] = Some(opts[mi].step(4e-4, m, g));
                            WgpuAd::sync(dev).unwrap();
                            times[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let meds: Vec<f64> = times
                        .iter_mut()
                        .map(|v| {
                            v.sort_by(|a, b| a.total_cmp(b));
                            (v[rounds / 2 - 1] + v[rounds / 2]) * 0.5
                        })
                        .collect();
                    let mins: Vec<f64> = times.iter().map(|v| v[0]).collect();
                    eprintln!(
                        "[Wave39B Train R{run} {mode_label:7} B={bs:3} N={bn:2}] base={:.2}ms | w39b={:.2}ms ({:.2}x, min {:.2}x, {:.0} s/s)",
                        meds[0],
                        meds[1],
                        meds[0] / meds[1],
                        mins[0] / mins[1],
                        (bs as f64) * 1000.0 / meds[1],
                    );
                }

                // --- Pure Inference A/B (plain Wgpu<f32, i32>) ---
                let m_inf = models[1].as_ref().unwrap().valid();
                let ent_i = ent_t.inner();
                let mask_i = mask_t.inner();
                let pair_i = pair_t.inner();
                let goal_i = goal_t.inner();
                let act_i = act_t.inner();
                let ai_i = ai_t.inner();
                let ti_i = ti_t.inner();

                for &(_, fl) in modes {
                    set_wgpu_moe_flash_pair_bias_switch(fl);
                    for _ in 0..2 {
                        let (o, lc) = m_inf.forward_with_counts(
                            ent_i.clone(),
                            mask_i.clone(),
                            pair_i.clone(),
                            Some(goal_i.clone()),
                            act_i.clone(),
                            ai_i.clone(),
                            ti_i.clone(),
                        );
                        std::hint::black_box((&o.policy_q.policy_logits, &lc));
                    }
                }
                WgpuPlain::sync(dev).expect("infer warmup sync");

                for run in 1..=2usize {
                    let rounds = 6usize;
                    let mut times = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
                    for r in 0..rounds {
                        for step_off in 0..2usize {
                            let mi = (r + run + step_off) % 2;
                            let (_, fl) = modes[mi];
                            set_wgpu_moe_flash_pair_bias_switch(fl);
                            WgpuPlain::sync(dev).unwrap();
                            let t0 = Instant::now();
                            let (o, lc) = m_inf.forward_with_counts(
                                ent_i.clone(),
                                mask_i.clone(),
                                pair_i.clone(),
                                Some(goal_i.clone()),
                                act_i.clone(),
                                ai_i.clone(),
                                ti_i.clone(),
                            );
                            std::hint::black_box((&o.policy_q.policy_logits, &lc));
                            WgpuPlain::sync(dev).unwrap();
                            times[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let meds: Vec<f64> = times
                        .iter_mut()
                        .map(|v| {
                            v.sort_by(|a, b| a.total_cmp(b));
                            (v[rounds / 2 - 1] + v[rounds / 2]) * 0.5
                        })
                        .collect();
                    let mins: Vec<f64> = times.iter().map(|v| v[0]).collect();
                    eprintln!(
                        "[Wave39B Infer R{run} {mode_label:7} B={bs:3} N={bn:2}] base={:.2}ms | w39b={:.2}ms ({:.2}x, min {:.2}x, {:.0} s/s)",
                        meds[0],
                        meds[1],
                        meds[0] / meds[1],
                        mins[0] / mins[1],
                        (bs as f64) * 1000.0 / meds[1],
                    );
                }

                let w_check = flatten_model_params(models[1].as_ref().unwrap());
                assert!(w_check.iter().all(|v| v.is_finite()), "non-finite post-bench weights");
            }
        }
    }
}

/// Separate-process CubeCL reserved VRAM probe for `V4MoeModel` (`192x3 K=8 top_k=2 128/128`).
/// Configure via env vars: `W39B_FLASH=0|1`, `W39B_SMOLGEN=0|1`, `W39B_B=256`, `W39B_N=64`.
#[test]
#[ignore = "Wave 39B: Separate-process CubeCL reserved VRAM probe; run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave39b_vram_probe() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);

    let flash_on = std::env::var("W39B_FLASH").map(|v| v != "0").unwrap_or(true);
    let smolgen = std::env::var("W39B_SMOLGEN").map(|v| v == "1").unwrap_or(false);
    let bs: usize = std::env::var("W39B_B").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let bn: usize = std::env::var("W39B_N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let ba = 16usize;

    set_wgpu_moe_flash_pair_bias_switch(flash_on);
    let hw = init_wgpu_gpu();
    let dev = &hw.device;

    let cfg = V4Config::tactical_192x3()
        .with_smolgen(smolgen)
        .with_moe(8, 2, 128, 128);
    let base = cfg.base;
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let mut rng = SplitMix64::new(39_999);
    let codes: Vec<i32> = (0..bs * bn * bn)
        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
        .collect();
    let pair_t = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
    let ent_t = Tensor::<WgpuAd, 3>::from_data(
        TensorData::new(vec![0.1f32; bs * bn * base.entity_dim], [bs, bn, base.entity_dim]),
        dev,
    );
    let mask_t = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
    let goal_t = Tensor::<WgpuAd, 2>::from_data(
        TensorData::new(vec![0.25f32; bs * base.goal_dim], [bs, base.goal_dim]),
        dev,
    );
    let act_t = Tensor::<WgpuAd, 3>::from_data(
        TensorData::new(vec![0.1f32; bs * ba * base.action_dim], [bs, ba, base.action_dim]),
        dev,
    );
    let ai_t = Tensor::<WgpuAd, 2, Int>::from_data(
        TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
        dev,
    );
    let ti_t = Tensor::<WgpuAd, 2, Int>::from_data(
        TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
        dev,
    );
    let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
    let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

    let mut model = V4MoeModel::<WgpuAd>::new(cfg, dev).unwrap();
    let mut opt = opt_cfg.init::<WgpuAd>();
    for _ in 0..3 {
        let (o, lc) = model.forward_with_counts(
            ent_t.clone(),
            mask_t.clone(),
            pair_t.clone(),
            Some(goal_t.clone()),
            act_t.clone(),
            ai_t.clone(),
            ti_t.clone(),
        );
        std::hint::black_box(&lc);
        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
            + o.value.hl_logits.mean()
            + o.policy_q.sibling_q.mean();
        let g = l.backward();
        model = opt.step(4e-4, model, g);
        WgpuAd::sync(dev).unwrap();
    }

    let client = <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev);
    let mem = client.memory_usage().expect("wgpu memory_usage");
    let reserved_mib = mem.bytes_reserved as f64 / (1024.0 * 1024.0);
    let in_use_mib = mem.bytes_in_use as f64 / (1024.0 * 1024.0);
    let finite = flatten_model_params(&model)
        .iter()
        .all(|x| x.is_finite());
    eprintln!(
        "[Wave39B VRAM Probe] flash_on={flash_on} smolgen={smolgen} B={bs} N={bn} cubecl_reserved={reserved_mib:.1} MiB cubecl_in_use={in_use_mib:.1} MiB allocs={} finite={finite}",
        mem.number_allocs
    );
    assert!(finite, "non-finite weights in VRAM probe");
}

// ============================================================================
// Wave 42A: Portable WGPU `V4MoeModel` Policy Head + Outside-Trunk Parity & A/B
// ============================================================================

fn collect_moe_model_grads_present<B: AutodiffBackend>(
    model: &V4MoeModel<B>,
    grads: &B::Gradients,
) -> Vec<(String, Option<Vec<f32>>)> {
    fn push_opt<B: AutodiffBackend, const D: usize>(
        out: &mut Vec<(String, Option<Vec<f32>>)>,
        name: String,
        param: &Param<Tensor<B, D>>,
        grads: &B::Gradients,
    ) {
        let g = param.grad(grads).map(|t| {
            let v = t
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32 grad");
            assert!(v.iter().all(|x| x.is_finite()), "non-finite grad for {name}");
            v
        });
        out.push((name, g));
    }
    fn push_lin_opt<B: AutodiffBackend>(
        out: &mut Vec<(String, Option<Vec<f32>>)>,
        name: &str,
        lin: &Linear<B>,
        grads: &B::Gradients,
    ) {
        push_opt(out, format!("{name}.weight"), &lin.weight, grads);
        if let Some(ref b) = lin.bias {
            push_opt(out, format!("{name}.bias"), b, grads);
        }
    }

    let mut out = Vec::new();
    push_lin_opt(&mut out, "enc_linear", &model.enc_linear, grads);
    if let Some(ref fp) = model.film_proj {
        push_lin_opt(&mut out, "film_proj", fp, grads);
    }
    push_opt(&mut out, "pair_table".to_string(), &model.pair_table, grads);
    if let Some(ref ptd) = model.pair_table_dyn {
        push_opt(&mut out, "pair_table_dyn".to_string(), ptd, grads);
    }
    for (li, layer) in model.layers.iter().enumerate() {
        push_opt(&mut out, format!("L{li}.norm1.gamma"), &layer.norm1.gamma, grads);
        push_lin_opt(&mut out, &format!("L{li}.qkv"), &layer.qkv, grads);
        push_lin_opt(&mut out, &format!("L{li}.o_proj"), &layer.o_proj, grads);
        push_opt(&mut out, format!("L{li}.norm2.gamma"), &layer.norm2.gamma, grads);
        if let Some(ref sg) = layer.smolgen_proj {
            push_lin_opt(&mut out, &format!("L{li}.smolgen_proj"), sg, grads);
        }
        push_lin_opt(&mut out, &format!("L{li}.moe.router"), &layer.moe.router, grads);
        push_lin_opt(&mut out, &format!("L{li}.moe.shared.gu"), &layer.moe.shared.gate_up, grads);
        push_lin_opt(&mut out, &format!("L{li}.moe.shared.dn"), &layer.moe.shared.down, grads);
        for (ei, exp) in layer.moe.routed.iter().enumerate() {
            push_lin_opt(&mut out, &format!("L{li}.moe.r{ei}.gu"), &exp.gate_up, grads);
            push_lin_opt(&mut out, &format!("L{li}.moe.r{ei}.dn"), &exp.down, grads);
        }
    }
    push_opt(&mut out, "final_norm.gamma".to_string(), &model.final_norm.gamma, grads);
    for (name, lin) in [
        ("val_fc1", &model.val_fc1),
        ("val_fc2", &model.val_fc2),
        ("act_proj", &model.act_proj),
        ("actor_proj", &model.actor_proj),
        ("target_proj", &model.target_proj),
        ("pol_k", &model.pol_k),
        ("pol_v", &model.pol_v),
        ("pol_o", &model.pol_o),
        ("pol_fc1", &model.pol_fc1),
        ("pol_fc2", &model.pol_fc2),
        ("survival_head", &model.survival_head),
    ] {
        push_lin_opt(&mut out, name, lin, grads);
    }
    out
}

fn compare_grads_opt(
    a: &[(String, Option<Vec<f32>>)],
    b: &[(String, Option<Vec<f32>>)],
) -> (f32, String) {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    for ((na, va), (nb, vb)) in a.iter().zip(b.iter()) {
        assert_eq!(na, nb);
        assert_eq!(
            va.is_some(),
            vb.is_some(),
            "grad presence mismatch for {na}: a={} b={}",
            va.is_some(),
            vb.is_some()
        );
        if let (Some(xa), Some(xb)) = (va, vb) {
            let err = max_abs_diff(xa, xb);
            if err > worst {
                worst = err;
                worst_name.clone_from(na);
            }
        }
    }
    (worst, worst_name)
}

fn freeze_moe_experts<B: AutodiffBackend>(model: &mut V4MoeModel<B>, mode: u8) {
    let freeze_lin = |lin: &mut Linear<B>| {
        let w = lin.weight.val().set_require_grad(false);
        lin.weight = Param::initialized(lin.weight.id, w);
    };
    for layer in &mut model.layers {
        match mode {
            0 => {}
            1 => {
                // Freeze first half of routed experts.
                let half = layer.moe.routed.len() / 2;
                for exp in layer.moe.routed.iter_mut().take(half) {
                    freeze_lin(&mut exp.gate_up);
                    freeze_lin(&mut exp.down);
                }
            }
            2 => {
                // Freeze shared expert.
                freeze_lin(&mut layer.moe.shared.gate_up);
                freeze_lin(&mut layer.moe.shared.down);
            }
            _ => unreachable!(),
        }
    }
}

fn counts_to_u64<B: Backend>(lc: &[Tensor<B, 1>]) -> Vec<Vec<u64>> {
    lc.iter()
        .enumerate()
        .map(|(li, c)| {
            counts_f32_to_u64_exact(
                c.clone()
                    .into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("counts f32"),
                &format!("layer_{li}"),
            )
        })
        .collect()
}

fn counts_ad_to_u64<B: AutodiffBackend>(lc: &[Tensor<B, 1>]) -> Vec<Vec<u64>> {
    lc.iter()
        .enumerate()
        .map(|(li, c)| {
            counts_f32_to_u64_exact(
                c.clone()
                    .inner()
                    .into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("counts f32"),
                &format!("ad_layer_{li}"),
            )
        })
        .collect()
}

/// Wave 42A edge-case parity for `V4MoeModel` Policy Head + Outside-Trunk on both
/// `Wgpu<f32, i32, u32>` and `Vulkan<f32, i32, u8>`:
/// - `A/N ∈ {1, 15, 16, 31, 32, 63, 64, 70}` (including `A/N > 64` xattn fallback while
///   `gather_pair_add` remains fused, and `pol_head_dim != 32` independent fallback)
/// - Duplicate & negative/OOB `actor_idx` / `target_idx`
/// - Partial-masked, batch-0 all-masked, and entire-batch all-masked
/// - Static & Smolgen, equal & unequal `s_ff != e_ff`, frozen experts
/// - Independent switch isolation (`gather`-only, `xattn`-only, `row0+smolgen`-only)
/// - Exact device routing counts + fwd/val/grad parity vs unfused WGPU and CPU `NdArray`.
#[test]
#[ignore = "Wave 42A: V4MoeModel WGPU/Vulkan policy head + outside-trunk edge parity; run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave42a_v4_moe_policy_and_outside_edge_parity() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_moe_flash_pair_bias_switch(true);

    let hw = init_wgpu_gpu();
    let wdev = &hw.device;
    let cdev = NdArrayDevice::default();

    eprintln!(
        "[Wave42A Edge Parity] {} | note=RTX 5070 Ti Vulkan SPIR-V validation only, never implies AMD ROCm/CUDA",
        hw.adapter_desc
    );

    // (label, cfg, b, n, a, mask_mode [0=partial, 1=b0_allmask, 2=all_allmask], freeze_mode [0=none, 1=half_routed, 2=shared], seed)
    #[allow(clippy::type_complexity)]
    let cases: &[(&str, V4MoeConfig, usize, usize, usize, u8, u8, u64)] = &[
        (
            "an_1x1_static_allmask",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(false)
                .with_moe(4, 2, 64, 64),
            2,
            1,
            1,
            2,
            0,
            42_101,
        ),
        (
            "an_15x16_smolgen_uneq",
            V4Config::for_domain(12, 10, 6, 16, 64, 2, 2, 128, 32)
                .with_smolgen(true)
                .with_moe(6, 2, 96, 64),
            2,
            15,
            16,
            0,
            0,
            42_102,
        ),
        (
            "an_16x31_static_frz_r",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(false)
                .with_moe(8, 2, 96, 64),
            2,
            16,
            31,
            0,
            1,
            42_103,
        ),
        (
            "an_31x32_smolgen_b0mask",
            V4Config::for_domain(12, 10, 6, 48, 64, 2, 2, 128, 32)
                .with_smolgen(true)
                .with_moe(6, 2, 64, 96),
            2,
            31,
            32,
            1,
            2,
            42_104,
        ),
        (
            "an_32x63_smolgen",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(true)
                .with_moe(4, 2, 64, 64),
            2,
            32,
            63,
            0,
            0,
            42_105,
        ),
        (
            "an_63x64_static_b0mask",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(false)
                .with_moe(4, 2, 64, 64),
            2,
            63,
            64,
            1,
            0,
            42_106,
        ),
        (
            "an_64x16_smolgen_uneq",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(true)
                .with_moe(8, 2, 96, 64),
            2,
            64,
            16,
            0,
            0,
            42_107,
        ),
        (
            "an_70x70_fb_smolgen",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(true)
                .with_moe(4, 2, 64, 64),
            2,
            70,
            70,
            0,
            0,
            42_108,
        ),
        (
            "an_16x70_xattn_fb_only",
            V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                .with_smolgen(true)
                .with_moe(4, 2, 64, 64),
            2,
            16,
            70,
            0,
            0,
            42_109,
        ),
        (
            "hd16_xattn_fb_gather_on",
            V4Config {
                n_pol_heads: 4,
                d_pol: 64, // pol_head_dim = 16 != 32 -> xattn falls back while gather stays fused
                ..V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 64)
                    .with_smolgen(true)
            }
            .with_moe(4, 2, 64, 64),
            2,
            16,
            16,
            0,
            0,
            42_110,
        ),
    ];

    let mut worst_fu_fwd = 0.0f32;
    let mut worst_fu_val = 0.0f32;
    let mut worst_fu_grad = 0.0f32;
    let mut worst_fc_fwd = 0.0f32;
    let mut worst_fc_grad = 0.0f32;
    let mut worst_vk_fwd = 0.0f32;
    let mut worst_vk_grad = 0.0f32;

    for &(label, cfg, b, n, a, mask_mode, freeze_mode, seed) in cases {
        let base = cfg.base;
        let init_cpu = build_active_cpu_moe_net(cfg, seed);
        let mut rng = SplitMix64::new(seed ^ 0xA5A5);
        let ent_v = rand_vec(b * n * base.entity_dim, seed + 1, 0.5);
        let mut mask_v = vec![1.0f32; b * n];
        match mask_mode {
            0 => {
                if n >= 2 {
                    for bi in 0..b {
                        mask_v[bi * n + (n - 1)] = 0.0;
                    }
                }
            }
            1 => {
                mask_v[..n].fill(0.0);
                if n >= 2 {
                    for bi in 1..b {
                        mask_v[bi * n + (n - 1)] = 0.0;
                    }
                }
            }
            2 => mask_v.fill(0.0),
            _ => unreachable!(),
        }
        let code_mod = if base.pair_buckets == PAIR_BUCKETS_TACTICAL {
            PAIR_JOINT_COUNT_TACTICAL as u64
        } else {
            base.pair_buckets as u64
        };
        let pair_v: Vec<i32> = (0..b * n * n)
            .map(|_| (rng.next_u64() % code_mod) as i32)
            .collect();
        let goal_v = rand_vec(b * base.goal_dim, seed + 2, 0.5);
        let act_v = rand_vec(b * a * base.action_dim, seed + 3, 0.5);
        // Deliberately include duplicate indices, negative (-1, -5), and OOB (>= n).
        let ai_v: Vec<i32> = (0..b * a)
            .map(|k| {
                if k % 7 == 0 {
                    -1
                } else if k % 11 == 0 {
                    (n as i32) + 3
                } else if k % 4 == 0 {
                    0
                } else {
                    (k % n) as i32
                }
            })
            .collect();
        let ti_v: Vec<i32> = (0..b * a)
            .map(|k| {
                if k % 6 == 0 {
                    -5
                } else if k % 13 == 0 {
                    n as i32
                } else if k % 5 == 0 {
                    (n - 1) as i32
                } else {
                    ((k + 1) % n) as i32
                }
            })
            .collect();
        let surv_w = rand_vec(base.d_model * 3, seed + 4, 0.1);
        let surv_b = rand_vec(3, seed + 5, 0.05);

        #[allow(clippy::type_complexity)]
        let run_wgpu = |g_on: bool,
                        x_on: bool,
                        r_on: bool|
         -> (
            Vec<f32>,
            Vec<f32>,
            Vec<Vec<u64>>,
            Vec<Vec<u64>>,
            Vec<(String, Option<Vec<f32>>)>,
        ) {
            set_wgpu_policy_switches(g_on, x_on, r_on);
            let mut m = V4MoeModel::<WgpuAd>::from_cpu_moe_net(&init_cpu, wdev);
            set_det_survival_head(&mut m, &surv_w, &surv_b, wdev);
            freeze_moe_experts(&mut m, freeze_mode);
            let ent = Tensor::<WgpuAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), wdev);
            let mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
            let pair = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
            let goal = Tensor::<WgpuAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), wdev);
            let act = Tensor::<WgpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), wdev);
            let ai = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
            let ti = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);

            let (o, lc) = m.forward_with_counts(
                ent.clone(),
                mask.clone(),
                pair.clone(),
                Some(goal.clone()),
                act.clone(),
                ai.clone(),
                ti.clone(),
            );
            let mut fwd = o.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
            fwd.extend(o.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
            fwd.extend(o.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
            let cnt = counts_ad_to_u64(&lc);

            let (ov, lcv) = m.valid().forward_with_counts(
                ent.inner(),
                mask.inner(),
                pair.inner(),
                Some(goal.inner()),
                act.inner(),
                ai.inner(),
                ti.inner(),
            );
            let mut val = ov.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
            val.extend(ov.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap());
            val.extend(ov.value.hl_logits.into_data().to_vec::<f32>().unwrap());
            let cnt_v = counts_to_u64(&lcv);

            let loss = o.policy_q.policy_logits.powf_scalar(2.0).mean()
                + o.value.hl_logits.powf_scalar(2.0).mean()
                + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
            let g = loss.backward();
            let grads = collect_moe_model_grads_present(&m, &g);
            (fwd, val, cnt, cnt_v, grads)
        };

        let (fwd_u, val_u, cnt_u, cnt_vu, grads_u) = run_wgpu(false, false, false);
        let (fwd_f, val_f, cnt_f, cnt_vf, grads_f) = run_wgpu(true, true, true);
        assert_eq!(cnt_f, cnt_u, "[{label}] routing counts vs unfused WGPU");
        assert_eq!(cnt_vf, cnt_vu, "[{label}] plain valid() routing counts vs unfused WGPU");
        assert_eq!(cnt_vf, cnt_f, "[{label}] plain valid() routing counts vs AD");

        // Independent switch isolation on representative Smolgen case (`an_64x16_smolgen_uneq`).
        if label == "an_64x16_smolgen_uneq" {
            for &(sw_name, g_on, x_on, r_on) in &[
                ("gather-only", true, false, false),
                ("xattn-only", false, true, false),
                ("row0+smolgen-only", false, false, true),
            ] {
                let (fs, vs, cs, cvs, gs) = run_wgpu(g_on, x_on, r_on);
                assert_eq!(cs, cnt_u, "[Switch {sw_name}] counts mismatch");
                assert_eq!(cvs, cnt_vu, "[Switch {sw_name}] valid counts mismatch");
                let ef = max_abs_diff(&fs, &fwd_u);
                let ev = max_abs_diff(&vs, &val_u);
                let (eg, wg) = compare_grads_opt(&gs, &grads_u);
                eprintln!("[Wave42A Switch {sw_name:18}] fwd={ef:.2e} val={ev:.2e} grad={eg:.2e} ({wg}) counts=EXACT");
                assert!(ef < 2e-4 && ev < 2e-4 && eg < 2e-4, "[Switch {sw_name}] err");
            }
        }

        // Vulkan<u8> (both AD and plain) check on every case.
        set_wgpu_policy_switches(true, true, true);
        let mut mv = V4MoeModel::<VulkanAd>::from_cpu_moe_net(&init_cpu, wdev);
        set_det_survival_head(&mut mv, &surv_w, &surv_b, wdev);
        freeze_moe_experts(&mut mv, freeze_mode);
        let ent_vk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), wdev);
        let mask_vk = Tensor::<VulkanAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
        let pair_vk = Tensor::<VulkanAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
        let goal_vk = Tensor::<VulkanAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), wdev);
        let act_vk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), wdev);
        let ai_vk = Tensor::<VulkanAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
        let ti_vk = Tensor::<VulkanAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
        let (ovk, lcvk) = mv.forward_with_counts(
            ent_vk.clone(),
            mask_vk.clone(),
            pair_vk.clone(),
            Some(goal_vk.clone()),
            act_vk.clone(),
            ai_vk.clone(),
            ti_vk.clone(),
        );
        let mut fwd_vk = ovk.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
        fwd_vk.extend(ovk.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
        fwd_vk.extend(ovk.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
        let cnt_vk = counts_ad_to_u64(&lcvk);
        let (ovk_p, lcvk_p) = mv.valid().forward_with_counts(
            ent_vk.inner(),
            mask_vk.inner(),
            pair_vk.inner(),
            Some(goal_vk.inner()),
            act_vk.inner(),
            ai_vk.inner(),
            ti_vk.inner(),
        );
        let mut val_vk = ovk_p.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
        val_vk.extend(ovk_p.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap());
        val_vk.extend(ovk_p.value.hl_logits.into_data().to_vec::<f32>().unwrap());
        let cnt_vk_p = counts_to_u64(&lcvk_p);
        let lvk = ovk.policy_q.policy_logits.powf_scalar(2.0).mean()
            + ovk.value.hl_logits.powf_scalar(2.0).mean()
            + ovk.policy_q.sibling_q.powf_scalar(2.0).mean()
            + mv.forward_survival(ovk.tokens).powf_scalar(2.0).mean();
        let gvk = lvk.backward();
        let grads_vk = collect_moe_model_grads_present(&mv, &gvk);

        // CPU NdArray reference
        let mut mc = V4MoeModel::<CpuAd>::from_cpu_moe_net(&init_cpu, &cdev);
        set_det_survival_head(&mut mc, &surv_w, &surv_b, &cdev);
        freeze_moe_experts(&mut mc, freeze_mode);
        let (oc, lcc) = mc.forward_with_counts(
            Tensor::<CpuAd, 3>::from_data(TensorData::new(ent_v, [b, n, base.entity_dim]), &cdev),
            Tensor::<CpuAd, 2>::from_data(TensorData::new(mask_v, [b, n]), &cdev),
            Tensor::<CpuAd, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), &cdev),
            Some(Tensor::<CpuAd, 2>::from_data(TensorData::new(goal_v, [b, base.goal_dim]), &cdev)),
            Tensor::<CpuAd, 3>::from_data(TensorData::new(act_v, [b, a, base.action_dim]), &cdev),
            Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(ai_v, [b, a]), &cdev),
            Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(ti_v, [b, a]), &cdev),
        );
        let mut fwd_c = oc.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
        fwd_c.extend(oc.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
        fwd_c.extend(oc.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
        let cnt_c = counts_ad_to_u64(&lcc);
        let lc_loss = oc.policy_q.policy_logits.powf_scalar(2.0).mean()
            + oc.value.hl_logits.powf_scalar(2.0).mean()
            + oc.policy_q.sibling_q.powf_scalar(2.0).mean()
            + mc.forward_survival(oc.tokens).powf_scalar(2.0).mean();
        let gc = lc_loss.backward();
        let grads_c = collect_moe_model_grads_present(&mc, &gc);

        assert_eq!(cnt_f, cnt_c, "[{label}] Wgpu<u32> routing counts vs CPU");
        assert_eq!(cnt_vk, cnt_c, "[{label}] Vulkan<u8> AD routing counts vs CPU");
        assert_eq!(cnt_vk_p, cnt_c, "[{label}] Vulkan<u8> plain routing counts vs CPU");

        let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
        let val_fu = max_abs_diff(&val_f, &val_u);
        let (grad_fu, worst_fu) = compare_grads_opt(&grads_f, &grads_u);
        let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
        let (grad_fc, worst_fc) = compare_grads_opt(&grads_f, &grads_c);
        let fwd_vk_u = max_finite(max_abs_diff(&fwd_vk, &fwd_u), max_abs_diff(&val_vk, &val_u));
        let (grad_vk_u, worst_vk) = compare_grads_opt(&grads_vk, &grads_u);

        worst_fu_fwd = max_finite(worst_fu_fwd, fwd_fu);
        worst_fu_val = max_finite(worst_fu_val, val_fu);
        worst_fu_grad = max_finite(worst_fu_grad, grad_fu);
        worst_fc_fwd = max_finite(worst_fc_fwd, fwd_fc);
        worst_fc_grad = max_finite(worst_fc_grad, grad_fc);
        worst_vk_fwd = max_finite(worst_vk_fwd, fwd_vk_u);
        worst_vk_grad = max_finite(worst_vk_grad, grad_vk_u);

        eprintln!(
            "[Wave42A Edge {label:24}] vs WGPU-unfused: fwd={fwd_fu:.2e} val={val_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) | Vulkan<u8>: fwd={fwd_vk_u:.2e} grad={grad_vk_u:.2e} ({worst_vk}) | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc}) | counts=EXACT"
        );
        assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
        assert!(val_fu < 2e-4, "[{label}] val_fu={val_fu:.2e}");
        assert!(grad_fu < 3e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
        assert!(fwd_vk_u < 2e-4, "[{label}] fwd_vk_u={fwd_vk_u:.2e}");
        assert!(grad_vk_u < 3e-4, "[{label}] grad_vk_u={grad_vk_u:.2e} ({worst_vk})");
        assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
        assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
    }
    eprintln!(
        "[Wave42A Edge Summary] worst vs WGPU-unfused: fwd={worst_fu_fwd:.2e} val={worst_fu_val:.2e} grad={worst_fu_grad:.2e} | worst Vulkan<u8>: fwd={worst_vk_fwd:.2e} grad={worst_vk_grad:.2e} | worst vs CPU: fwd={worst_fc_fwd:.2e} grad={worst_fc_grad:.2e}"
    );
}

/// Wave 42A 5-step `V4FusedAdamW` + `apply_routing_bias_updates_device` parity on
/// `V4MoeModel 192x3 K=8 top_k=2` (static & Smolgen, `N=32/64, A=16/32`) holding
/// FlashPairBias ON and comparing Wave 42A ON vs unfused WGPU and CPU `NdArray`.
#[test]
#[ignore = "Wave 42A: 5-step V4FusedAdamW + routing_bias parity (static & Smolgen, N=32/64, A=16/32); run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave42a_v4_moe_5step_adamw_parity() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_moe_flash_pair_bias_switch(true);

    let hw = init_wgpu_gpu();
    let wdev = &hw.device;
    let cdev = NdArrayDevice::default();

    let opt_cfg = V4FusedAdamWConfig::new()
        .with_beta1(0.9)
        .with_beta2(0.999)
        .with_eps(1e-8)
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let cases: &[(&str, V4MoeConfig, usize, usize, usize, u64)] = &[
        (
            "tact192_static_n32_a16",
            V4Config::tactical_192x3().with_smolgen(false).with_moe(8, 2, 128, 128),
            3,
            32,
            16,
            42_501,
        ),
        (
            "tact192_smolgen_n32_a32",
            V4Config::tactical_192x3().with_smolgen(true).with_moe(8, 2, 128, 128),
            3,
            32,
            32,
            42_502,
        ),
        (
            "tact192_static_n64_a16",
            V4Config::tactical_192x3().with_smolgen(false).with_moe(8, 2, 128, 128),
            2,
            64,
            16,
            42_503,
        ),
        (
            "tact192_smolgen_n64_a32",
            V4Config::tactical_192x3().with_smolgen(true).with_moe(8, 2, 128, 128),
            2,
            64,
            32,
            42_504,
        ),
    ];

    for &(label, cfg, b, n, a, seed) in cases {
        let base = cfg.base;
        let init_cpu = build_active_cpu_moe_net(cfg, seed);
        let surv_w = rand_vec(base.d_model * 3, seed + 10, 0.1);
        let surv_b = rand_vec(3, seed + 11, 0.05);

        let ent_v = rand_vec(b * n * base.entity_dim, seed + 20, 0.5);
        let mut mask_v = vec![1.0f32; b * n];
        for bi in 0..b {
            mask_v[bi * n + (n - 1)] = 0.0;
        }
        let mut rng = SplitMix64::new(seed + 21);
        let pair_v: Vec<i32> = (0..b * n * n)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let goal_v = rand_vec(b * base.goal_dim, seed + 22, 0.5);
        let act_v = rand_vec(b * a * base.action_dim, seed + 23, 0.5);
        let ai_v: Vec<i32> = (0..b * a)
            .map(|k| if k % 9 == 0 { -1 } else { (k % (n - 1)) as i32 })
            .collect();
        let ti_v: Vec<i32> = (0..b * a)
            .map(|k| if k % 7 == 0 { (n as i32) + 1 } else { ((k + 2) % (n - 1)) as i32 })
            .collect();
        let t_pol_v = rand_vec(b * a, seed + 24, 1.0);
        let a_mask_v = vec![1.0f32; b * a];

        #[allow(clippy::type_complexity)]
        let run_5steps_wgpu = |w42a_on: bool| -> (
            Vec<f32>,
            Vec<Vec<u64>>,
            Vec<(String, Vec<f32>)>,
            Vec<f32>,
            Vec<Vec<f32>>,
            f32,
            Vec<f32>,
        ) {
            set_wgpu_policy_switches(w42a_on, w42a_on, w42a_on);
            let mut m = V4MoeModel::<WgpuAd>::from_cpu_moe_net(&init_cpu, wdev);
            set_det_survival_head(&mut m, &surv_w, &surv_b, wdev);
            let mut opt = opt_cfg.init::<WgpuAd>();

            let ent = Tensor::<WgpuAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), wdev);
            let mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
            let pair = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
            let goal = Tensor::<WgpuAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), wdev);
            let act = Tensor::<WgpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), wdev);
            let ai = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
            let ti = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
            let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
            let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

            let (ov, _) = m.valid().forward_with_counts(
                ent.clone().inner(),
                mask.clone().inner(),
                pair.clone().inner(),
                Some(goal.clone().inner()),
                act.clone().inner(),
                ai.clone().inner(),
                ti.clone().inner(),
            );
            let mut val_v = ov.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
            val_v.extend(ov.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap());
            val_v.extend(ov.value.hl_logits.into_data().to_vec::<f32>().unwrap());

            let (o0, lc0) = m.forward_with_counts(
                ent.clone(),
                mask.clone(),
                pair.clone(),
                Some(goal.clone()),
                act.clone(),
                ai.clone(),
                ti.clone(),
            );
            let mut fwd0 = o0.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
            fwd0.extend(o0.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
            fwd0.extend(o0.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
            let counts0 = counts_ad_to_u64(&lc0);
            let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o0.value.hl_logits.powf_scalar(2.0).mean()
                + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
            let g0 = l0.backward();
            let grads0 = collect_moe_model_grads(&m, &g0);
            m = opt.step(4e-4, m, g0);
            m.apply_routing_bias_updates_device(&lc0);

            let mut loss4 = 0.0f32;
            for step in 1..5 {
                let (o, lc) = m.forward_with_counts(
                    ent.clone(),
                    mask.clone(),
                    pair.clone(),
                    Some(goal.clone()),
                    act.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 4 {
                    loss4 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                m = opt.step(4e-4, m, g);
                m.apply_routing_bias_updates_device(&lc);
            }
            let w5 = flatten_model_params(&m);
            let rb5: Vec<Vec<f32>> = m.layers.iter().map(|l| l.moe.routing_bias().to_vec()).collect();
            (fwd0, counts0, grads0, w5, rb5, loss4, val_v)
        };

        // CPU NdArray 5-step reference
        let (fwd_c, counts_c, grads_c, w5_c, rb5_c, loss4_c) = {
            let mut m = V4MoeModel::<CpuAd>::from_cpu_moe_net(&init_cpu, &cdev);
            set_det_survival_head(&mut m, &surv_w, &surv_b, &cdev);
            let mut opt = opt_cfg.init::<CpuAd>();

            let ent = Tensor::<CpuAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), &cdev);
            let mask = Tensor::<CpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &cdev);
            let pair = Tensor::<CpuAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &cdev);
            let goal = Tensor::<CpuAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), &cdev);
            let act = Tensor::<CpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), &cdev);
            let ai = Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), &cdev);
            let ti = Tensor::<CpuAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), &cdev);
            let t_pol = Tensor::<CpuAd, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), &cdev);
            let a_mask = Tensor::<CpuAd, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), &cdev);

            let (o0, lc0) = m.forward_with_counts(
                ent.clone(),
                mask.clone(),
                pair.clone(),
                Some(goal.clone()),
                act.clone(),
                ai.clone(),
                ti.clone(),
            );
            let mut fwd0 = o0.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
            fwd0.extend(o0.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
            fwd0.extend(o0.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
            let counts0 = counts_ad_to_u64(&lc0);
            let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o0.value.hl_logits.powf_scalar(2.0).mean()
                + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
            let g0 = l0.backward();
            let grads0 = collect_moe_model_grads(&m, &g0);
            m = opt.step(4e-4, m, g0);
            m.apply_routing_bias_updates_device(&lc0);

            let mut loss4 = 0.0f32;
            for step in 1..5 {
                let (o, lc) = m.forward_with_counts(
                    ent.clone(),
                    mask.clone(),
                    pair.clone(),
                    Some(goal.clone()),
                    act.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 4 {
                    loss4 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                m = opt.step(4e-4, m, g);
                m.apply_routing_bias_updates_device(&lc);
            }
            let rb5: Vec<Vec<f32>> = m.layers.iter().map(|l| l.moe.routing_bias().to_vec()).collect();
            (fwd0, counts0, grads0, flatten_model_params(&m), rb5, loss4)
        };

        let (fwd_u, cnt_u, grads_u, w5_u, rb5_u, loss4_u, val_u) = run_5steps_wgpu(false);
        let (fwd_f, cnt_f, grads_f, w5_f, rb5_f, loss4_f, val_f) = run_5steps_wgpu(true);

        assert_eq!(cnt_f, cnt_u, "[{label}] routing counts vs unfused WGPU");
        assert_eq!(cnt_f, counts_c, "[{label}] routing counts vs CPU");
        assert_eq!(rb5_f, rb5_u, "[{label}] 5-step routing_bias vs unfused WGPU");
        assert_eq!(rb5_f, rb5_c, "[{label}] 5-step routing_bias vs CPU");

        let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
        let val_fu = max_abs_diff(&val_f, &val_u);
        let (grad_fu, worst_fu) = compare_grads(&grads_f, &grads_u);
        let w5_fu_mae = mae_diff(&w5_f, &w5_u);
        let l4_fu = (loss4_f - loss4_u).abs();

        let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
        let (grad_fc, worst_fc) = compare_grads(&grads_f, &grads_c);
        let w5_fc_mae = mae_diff(&w5_f, &w5_c);
        let l4_fc = (loss4_f - loss4_c).abs();

        eprintln!(
            "[Wave42A 5-step {label:23}] vs WGPU-unfused: fwd={fwd_fu:.2e} val={val_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) l4={l4_fu:.2e} w5_mae={w5_fu_mae:.2e} | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc}) l4={l4_fc:.2e} w5_mae={w5_fc_mae:.2e} | counts/rb5=EXACT"
        );
        assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
        assert!(val_fu < 2e-4, "[{label}] val_fu={val_fu:.2e}");
        assert!(grad_fu < 3e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
        assert!(l4_fu < 2e-4, "[{label}] l4_fu={l4_fu:.2e}");
        assert!(w5_fu_mae < 3e-5, "[{label}] w5_fu_mae={w5_fu_mae:.2e}");
        assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
        assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
        assert!(l4_fc < 5e-4, "[{label}] l4_fc={l4_fc:.2e}");
        assert!(w5_fc_mae < 5e-5, "[{label}] w5_fc_mae={w5_fc_mae:.2e}");
    }
}

/// Wave 42A 2-run synced interleaved 3-way A/B benchmark for `V4MoeModel 192x3 K=8 top_k=2 128/128`:
/// holds FlashPairBias ON for ALL 3 arms with identical cloned initial weights (`m0.clone()`),
/// comparing:
/// - `base`:  `policy=off, outside=off`
/// - `a1`:    `policy=on,  outside=off`
/// - `a1_a2`: `policy=on,  outside=on`
#[test]
#[ignore = "Wave 42A: 2-run synced interleaved 3-way A/B benchmark (base vs A1 vs A1+A2 on V4MoeModel); run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave42a_v4_moe_ab_bench() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_moe_flash_pair_bias_switch(true);

    let hw = init_wgpu_gpu();
    let dev = &hw.device;
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let shapes: &[(usize, usize, usize)] = &[
        (128, 16, 16),
        (256, 64, 16),
        (512, 16, 16),
        (512, 32, 16),
        (512, 64, 16),
    ];
    let switches_3 = [
        (false, false, false), // base
        (true, true, false),   // a1 (policy head)
        (true, true, true),    // a1_a2 (policy head + outside-trunk)
    ];

    eprintln!(
        "[Wave42A A/B Bench] {} | max_storage={:.1} MiB | FlashPairBias=ON | note=RTX 5070 Ti Vulkan SPIR-V validation only, never implies AMD ROCm/CUDA",
        hw.adapter_desc,
        hw.max_storage_bytes as f64 / (1024.0 * 1024.0),
    );

    for &(mode_label, smolgen) in &[("static", false), ("smolgen", true)] {
        let cfg = V4Config::tactical_192x3()
            .with_smolgen(smolgen)
            .with_moe(8, 2, 128, 128);
        let base = cfg.base;

        for &(bs, bn, ba) in shapes {
            let mut rng = SplitMix64::new(42_800 + (bs as u64) * 31 + (bn as u64) * 7 + ba as u64);
            let codes: Vec<i32> = (0..bs * bn * bn)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let pair_t = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
            let ent_t = Tensor::<WgpuAd, 3>::from_data(
                TensorData::new(vec![0.1f32; bs * bn * base.entity_dim], [bs, bn, base.entity_dim]),
                dev,
            );
            let mask_t = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
            let goal_t = Tensor::<WgpuAd, 2>::from_data(
                TensorData::new(vec![0.25f32; bs * base.goal_dim], [bs, base.goal_dim]),
                dev,
            );
            let act_t = Tensor::<WgpuAd, 3>::from_data(
                TensorData::new(vec![0.1f32; bs * ba * base.action_dim], [bs, ba, base.action_dim]),
                dev,
            );
            let ai_t = Tensor::<WgpuAd, 2, Int>::from_data(
                TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                dev,
            );
            let ti_t = Tensor::<WgpuAd, 2, Int>::from_data(
                TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                dev,
            );
            let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
            let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

            // Identical cloned initial weights across all 3 arms.
            let m0 = V4MoeModel::<WgpuAd>::new(cfg, dev).unwrap();
            let mut models: [Option<V4MoeModel<WgpuAd>>; 3] =
                [Some(m0.clone()), Some(m0.clone()), Some(m0)];
            let mut opts = [
                opt_cfg.init::<WgpuAd>(),
                opt_cfg.init::<WgpuAd>(),
                opt_cfg.init::<WgpuAd>(),
            ];

            // Warmup all 3 arms.
            for _ in 0..2 {
                for (mi, &(g, x, rs)) in switches_3.iter().enumerate() {
                    set_wgpu_policy_switches(g, x, rs);
                    let m = models[mi].take().unwrap();
                    let (o, lc) = m.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        ai_t.clone(),
                        ti_t.clone(),
                    );
                    std::hint::black_box(&lc);
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean();
                    let grad = l.backward();
                    models[mi] = Some(opts[mi].step(4e-4, m, grad));
                }
            }
            WgpuAd::sync(dev).expect("train warmup sync");

            // 2 full interleaved training runs.
            for run in 1..=2usize {
                let rounds = 5usize;
                let mut ms: [Vec<f64>; 3] = [
                    Vec::with_capacity(rounds),
                    Vec::with_capacity(rounds),
                    Vec::with_capacity(rounds),
                ];
                for r in 0..rounds {
                    for step_off in 0..3usize {
                        let mi = (r + run + step_off) % 3;
                        let (g, x, rs) = switches_3[mi];
                        set_wgpu_policy_switches(g, x, rs);
                        WgpuAd::sync(dev).unwrap();
                        let t0 = Instant::now();
                        let m = models[mi].take().unwrap();
                        let (o, lc) = m.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        std::hint::black_box(&lc);
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grad = l.backward();
                        models[mi] = Some(opts[mi].step(4e-4, m, grad));
                        WgpuAd::sync(dev).unwrap();
                        ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for v in &mut ms {
                    v.sort_by(|a, b| a.total_cmp(b));
                }
                let med0 = ms[0][rounds / 2];
                let med1 = ms[1][rounds / 2];
                let med2 = ms[2][rounds / 2];
                eprintln!(
                    "[Wave42A Train R{run} {mode_label:7} B={bs:3} N={bn:2} A={ba:2}] base={:.2}/{:.2}ms | A1={:.2}/{:.2}ms ({:.3}x) | A1+A2={:.2}/{:.2}ms ({:.3}x, A2/A1={:.3}x, {:.0} s/s)",
                    ms[0][0], med0,
                    ms[1][0], med1, med0 / med1,
                    ms[2][0], med2, med0 / med2, med1 / med2,
                    (bs as f64) * 1000.0 / med2,
                );
            }

            // Pure Inference A/B (plain Wgpu<f32, i32, u32>).
            let m_inf = models[2].as_ref().unwrap().valid();
            let ent_i = ent_t.inner();
            let mask_i = mask_t.inner();
            let pair_i = pair_t.inner();
            let goal_i = goal_t.inner();
            let act_i = act_t.inner();
            let ai_i = ai_t.inner();
            let ti_i = ti_t.inner();

            for &(g, x, rs) in &switches_3 {
                set_wgpu_policy_switches(g, x, rs);
                for _ in 0..2 {
                    let (o, lc) = m_inf.forward_with_counts(
                        ent_i.clone(),
                        mask_i.clone(),
                        pair_i.clone(),
                        Some(goal_i.clone()),
                        act_i.clone(),
                        ai_i.clone(),
                        ti_i.clone(),
                    );
                    std::hint::black_box((&o.policy_q.policy_logits, &lc));
                }
            }
            WgpuPlain::sync(dev).expect("infer warmup sync");

            for run in 1..=2usize {
                let rounds = 6usize;
                let mut ms: [Vec<f64>; 3] = [
                    Vec::with_capacity(rounds),
                    Vec::with_capacity(rounds),
                    Vec::with_capacity(rounds),
                ];
                for r in 0..rounds {
                    for step_off in 0..3usize {
                        let mi = (r + run + step_off) % 3;
                        let (g, x, rs) = switches_3[mi];
                        set_wgpu_policy_switches(g, x, rs);
                        WgpuPlain::sync(dev).unwrap();
                        let t0 = Instant::now();
                        let (o, lc) = m_inf.forward_with_counts(
                            ent_i.clone(),
                            mask_i.clone(),
                            pair_i.clone(),
                            Some(goal_i.clone()),
                            act_i.clone(),
                            ai_i.clone(),
                            ti_i.clone(),
                        );
                        std::hint::black_box((&o.policy_q.policy_logits, &lc));
                        WgpuPlain::sync(dev).unwrap();
                        ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for v in &mut ms {
                    v.sort_by(|a, b| a.total_cmp(b));
                }
                let med0 = (ms[0][rounds / 2 - 1] + ms[0][rounds / 2]) * 0.5;
                let med1 = (ms[1][rounds / 2 - 1] + ms[1][rounds / 2]) * 0.5;
                let med2 = (ms[2][rounds / 2 - 1] + ms[2][rounds / 2]) * 0.5;
                eprintln!(
                    "[Wave42A Infer R{run} {mode_label:7} B={bs:3} N={bn:2} A={ba:2}] base={:.2}/{:.2}ms | A1={:.2}/{:.2}ms ({:.3}x) | A1+A2={:.2}/{:.2}ms ({:.3}x, A2/A1={:.3}x, {:.0} s/s)",
                    ms[0][0], med0,
                    ms[1][0], med1, med0 / med1,
                    ms[2][0], med2, med0 / med2, med1 / med2,
                    (bs as f64) * 1000.0 / med2,
                );
            }

            let w_check = flatten_model_params(models[2].as_ref().unwrap());
            assert!(w_check.iter().all(|v| v.is_finite()), "non-finite post-bench weights");
            drop((
                models, opts, m_inf, ent_i, mask_i, pair_i, goal_i, act_i, ai_i, ti_i, t_pol,
                a_mask,
            ));
            let _ = WgpuAd::sync(dev);
            <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev).memory_cleanup();
        }
    }
}

/// Wave 42A separate-process CubeCL reserved VRAM probe for `V4MoeModel 192x3 K=8 top_k=2 128/128`.
/// Configure via env vars: `W42A_MODE=base|a1|a1_a2`, `W42A_SMOLGEN=0|1`, `W42A_B=512`, `W42A_N=64`, `W42A_A=16`.
#[test]
#[ignore = "Wave 42A: Separate-process CubeCL reserved VRAM probe (base vs a1 vs a1_a2); run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave42a_v4_moe_vram_probe() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_moe_flash_pair_bias_switch(true);

    let mode = std::env::var("W42A_MODE").unwrap_or_else(|_| "a1_a2".to_string());
    let (g_on, x_on, rs_on) = match mode.as_str() {
        "base" => (false, false, false),
        "a1" => (true, true, false),
        "a1_a2" => (true, true, true),
        other => panic!("unknown W42A_MODE={other} (expected base|a1|a1_a2)"),
    };
    set_wgpu_policy_switches(g_on, x_on, rs_on);

    let smolgen = std::env::var("W42A_SMOLGEN").map(|v| v == "1").unwrap_or(false);
    let bs: usize = std::env::var("W42A_B").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let bn: usize = std::env::var("W42A_N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let ba: usize = std::env::var("W42A_A").ok().and_then(|v| v.parse().ok()).unwrap_or(16);

    let hw = init_wgpu_gpu();
    let dev = &hw.device;

    let cfg = V4Config::tactical_192x3()
        .with_smolgen(smolgen)
        .with_moe(8, 2, 128, 128);
    let base = cfg.base;
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let mut rng = SplitMix64::new(42_999);
    let codes: Vec<i32> = (0..bs * bn * bn)
        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
        .collect();
    let pair_t = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
    let ent_t = Tensor::<WgpuAd, 3>::from_data(
        TensorData::new(vec![0.1f32; bs * bn * base.entity_dim], [bs, bn, base.entity_dim]),
        dev,
    );
    let mask_t = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
    let goal_t = Tensor::<WgpuAd, 2>::from_data(
        TensorData::new(vec![0.25f32; bs * base.goal_dim], [bs, base.goal_dim]),
        dev,
    );
    let act_t = Tensor::<WgpuAd, 3>::from_data(
        TensorData::new(vec![0.1f32; bs * ba * base.action_dim], [bs, ba, base.action_dim]),
        dev,
    );
    let ai_t = Tensor::<WgpuAd, 2, Int>::from_data(
        TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
        dev,
    );
    let ti_t = Tensor::<WgpuAd, 2, Int>::from_data(
        TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
        dev,
    );
    let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
    let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

    let mut model = V4MoeModel::<WgpuAd>::new(cfg, dev).unwrap();
    let mut opt = opt_cfg.init::<WgpuAd>();
    for _ in 0..3 {
        let (o, lc) = model.forward_with_counts(
            ent_t.clone(),
            mask_t.clone(),
            pair_t.clone(),
            Some(goal_t.clone()),
            act_t.clone(),
            ai_t.clone(),
            ti_t.clone(),
        );
        std::hint::black_box(&lc);
        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
            + o.value.hl_logits.mean()
            + o.policy_q.sibling_q.mean();
        let g = l.backward();
        model = opt.step(4e-4, model, g);
        WgpuAd::sync(dev).unwrap();
    }

    let client = <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev);
    let mem = client.memory_usage().expect("wgpu memory_usage");
    let reserved_mib = mem.bytes_reserved as f64 / (1024.0 * 1024.0);
    let in_use_mib = mem.bytes_in_use as f64 / (1024.0 * 1024.0);
    let finite = flatten_model_params(&model)
        .iter()
        .all(|x| x.is_finite());
    eprintln!(
        "[Wave42A VRAM Probe] mode={mode:5} smolgen={smolgen} B={bs} N={bn} A={ba} cubecl_reserved={reserved_mib:.1} MiB cubecl_in_use={in_use_mib:.1} MiB allocs={} finite={finite}",
        mem.number_allocs
    );
    assert!(finite, "non-finite weights in VRAM probe");
}

// ============================================================================
// Wave 43A (Stage A1 + Autodiff Backward): Full V4MoeModel Sparse MoE Parity,
// 2-Run Synced Interleaved Train/Infer A/B, and Separate-Process VRAM Probes
// ============================================================================

/// Wave 43A full differentiable parity for portable WGPU sparse grouped MoE:
/// - `V4MoeFfn` sweep: `K ∈ {2, 8, 32}`, `top_k ∈ {1, 2, 4}`, equal & unequal `s_ff != e_ff`,
///   empty experts, all-masked batch, deterministic ties -> sparse vs dense WGPU & CPU `NdArray`.
/// - Frozen experts: partial routed, shared-only, all experts frozen, and inputs-frozen/routed-only
///   on `Vulkan<u8>` & `Wgpu<u32>`.
/// - Storage-limit override: sparse token chunking (`512 KiB`), dense fallback (`16 KiB`), sub-row (`64 B`).
/// - Central Finite-Difference gradient check on `V4MoeFfn` (`x`, `router`, `routed.gate_up`, `routed.down`).
/// - Full `V4MoeModel` 5-step `V4FusedAdamW` + `apply_routing_bias_updates_device` across
///   `Wgpu<u32>` & `Vulkan<u8>` (static + smolgen, equal + unequal `s_ff != e_ff`).
#[test]
#[ignore = "Wave 43A: Full V4MoeFfn + V4MoeModel WGPU/Vulkan sparse MoE fwd/bwd/FD/5-step AdamW parity; run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave43a_v4_moe_sparse_full_parity() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_policy_switches(true, true, true);
    set_wgpu_moe_flash_pair_bias_switch(true);
    set_wgpu_moe_sparse_enabled(true);
    set_wgpu_moe_max_storage_bytes_override(0);

    let hw = init_wgpu_gpu();
    let wdev = &hw.device;
    let cdev = NdArrayDevice::default();

    // 1. V4MoeFfn sweep: K ∈ {2, 8, 32}, top_k ∈ {1, 2, 4}, equal & unequal s_ff != e_ff,
    //    empty experts, all-masked, large T > 1024 (multi-block scan + Split-K dW).
    #[allow(clippy::type_complexity)]
    let ffn_cases: &[(&str, usize, usize, usize, usize, usize, usize, bool, bool, u64)] = &[
        // (label, B, N, K, top_k, s_ff, e_ff, skew_empty, all_masked, seed)
        ("k2_tk1_eq", 3, 12, 2, 1, 64, 64, false, false, 43_101),
        ("k2_tk2_uneq", 3, 12, 2, 2, 96, 64, false, false, 43_102),
        ("k8_tk1_eq_empty", 4, 16, 8, 1, 128, 128, true, false, 43_103),
        ("k8_tk2_allmask", 3, 12, 8, 2, 128, 128, true, true, 43_104),
        ("k8_tk2_uneq_128_64", 4, 16, 8, 2, 128, 64, true, false, 43_105),
        ("k8_tk4_uneq_64_128", 4, 16, 8, 4, 64, 128, false, false, 43_106),
        ("k32_tk1_empty", 3, 16, 32, 1, 64, 64, true, false, 43_107),
        ("k32_tk2_uneq", 3, 16, 32, 2, 96, 64, true, false, 43_108),
        ("k32_tk4_eq", 3, 16, 32, 4, 64, 64, false, false, 43_109),
        // Cross-32-chunk expert counts (`k_base = 0, 32`) + iterative top-k selection (K > 32)
        ("k33_tk2_cross_chunk", 3, 16, 33, 2, 64, 64, true, false, 43_111),
        ("k64_tk2_cross_chunk", 3, 16, 64, 2, 64, 64, true, false, 43_112),
        // Multi-block scan (T=1280 > 1024) + Split-K dW (>1024 active rows)
        ("k8_tk2_splitk_t1280", 40, 32, 8, 2, 64, 64, true, false, 43_110),
    ];

    for &(label, b, n, k, top_k, s_ff, e_ff, skew_empty, all_masked, seed) in ffn_cases {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(k, top_k, s_ff, e_ff);
        let d = base_cfg.d_model;
        let t = b * n;

        let mut ffn_c = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap();
        if k == 33 {
            // Force selected experts `{0, 32}` so the second 32-expert scan block (`k_base = 32`)
            // is actively exercised while expert `1` stays empty.
            for (ei, rb) in ffn_c.routing_bias_mut().iter_mut().enumerate() {
                *rb = if ei == 0 || ei == 32 {
                    6.0
                } else if ei == 1 {
                    -8.0
                } else {
                    0.0
                };
            }
        } else if k == 64 {
            // Force selected experts `{31, 63}` spanning both scan blocks (`k_base = 0` and `32`)
            // while expert `0` stays empty.
            for (ei, rb) in ffn_c.routing_bias_mut().iter_mut().enumerate() {
                *rb = if ei == 31 || ei == 63 {
                    6.0
                } else if ei == 0 {
                    -8.0
                } else {
                    0.0
                };
            }
        } else if skew_empty && k >= 4 {
            for (ei, rb) in ffn_c.routing_bias_mut().iter_mut().enumerate() {
                *rb = if ei < top_k { 4.0 } else if ei >= k - 2 { -8.0 } else { 0.0 };
            }
        }
        let cpu_ffn = ffn_c.to_cpu_moe_ffn();

        let x_v = rand_vec(t * d, seed, 0.5);
        let wl_v = rand_vec(t * d, seed + 1, 0.25);
        let mut mask_v = vec![1.0f32; t];
        if all_masked {
            mask_v.fill(0.0);
        } else {
            for v in mask_v.iter_mut().take(n) {
                *v = 0.0;
            }
            mask_v[n + n - 1] = 0.0;
        }

        let run_wgpu = |sparse: bool| {
            set_wgpu_moe_sparse_enabled(sparse);
            let before_cnt = wgpu_moe_sparse_dispatch_count();
            let ffn_w = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let x_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
                .require_grad();
            let m_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
            let wl_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wl_v.clone(), [b, n, d]), wdev);
            let (y_w, cnt_w) = ffn_w.forward_device(x_w.clone(), Some(&m_w));
            let yv = y_w.clone().inner().into_data().to_vec::<f32>().unwrap();
            let cv = counts_f32_to_u64_exact(
                cnt_w.inner().into_data().to_vec::<f32>().unwrap(),
                label,
            );
            let g = (y_w * wl_w).sum().backward();
            let dx = x_w.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let drw = ffn_w.router.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dsg = ffn_w.shared.gate_up.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dsd = ffn_w.shared.down.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dr0g = ffn_w.routed[0].gate_up.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dr0d = ffn_w.routed[0].down.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let drlg = ffn_w.routed[k - 1].gate_up.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let drld = ffn_w.routed[k - 1].down.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let after_cnt = wgpu_moe_sparse_dispatch_count();
            if sparse {
                assert!(
                    after_cnt > before_cnt,
                    "[{label}] expected WGPU sparse MoE kernel to actually dispatch (before={before_cnt}, after={after_cnt})"
                );
            } else {
                assert_eq!(
                    after_cnt, before_cnt,
                    "[{label}] dense baseline must not dispatch WGPU sparse MoE kernel"
                );
            }
            (yv, cv, dx, drw, dsg, dsd, dr0g, dr0d, drlg, drld)
        };

        let (yd, cd, dxd, drwd, dsgd, dsdd, dr0gd, dr0dd, drlgd, drldd) = run_wgpu(false);
        let (ys, cs, dxs, drws, dsgs, dsds, dr0gs, dr0ds, drlgs, drlds) = run_wgpu(true);
        set_wgpu_moe_sparse_enabled(true);

        assert_eq!(cs, cd, "[{label}] sparse vs dense counts mismatch");
        if all_masked {
            assert!(cs.iter().all(|&c| c == 0));
            assert!(drlgs.iter().all(|&v| v == 0.0) && drlds.iter().all(|&v| v == 0.0));
        } else if k == 33 {
            assert!(
                cs[0] > 0 && cs[32] > 0,
                "[{label}] expected forced experts {{0, 32}} active across both scan blocks, got cs[0]={}, cs[32]={}",
                cs[0],
                cs[32]
            );
            assert_eq!(cs[1], 0, "[{label}] expected empty expert 1");
            assert!(
                drlgs.iter().any(|&v| v != 0.0) && drlds.iter().any(|&v| v != 0.0),
                "[{label}] expected non-zero gradients on second-block expert 32"
            );
        } else if k == 64 {
            assert!(
                cs[31] > 0 && cs[63] > 0,
                "[{label}] expected forced experts {{31, 63}} active across both scan blocks, got cs[31]={}, cs[63]={}",
                cs[31],
                cs[63]
            );
            assert_eq!(cs[0], 0, "[{label}] expected empty expert 0");
            assert!(
                dr0gs.iter().all(|&v| v == 0.0) && dr0ds.iter().all(|&v| v == 0.0),
                "[{label}] expected zero gradients on empty expert 0"
            );
            assert!(
                drlgs.iter().any(|&v| v != 0.0) && drlds.iter().any(|&v| v != 0.0),
                "[{label}] expected non-zero gradients on second-block expert 63"
            );
        } else if skew_empty && k >= 4 {
            assert_eq!(cs[k - 1], 0, "[{label}] expected empty expert k-1");
            assert!(drlgs.iter().all(|&v| v == 0.0) && drlds.iter().all(|&v| v == 0.0));
        }

        let e_fwd = max_abs_diff(&ys, &yd);
        let e_dx = max_abs_diff(&dxs, &dxd);
        let e_drw = max_abs_diff(&drws, &drwd);
        let e_ds = max_finite(max_abs_diff(&dsgs, &dsgd), max_abs_diff(&dsds, &dsdd));
        let e_dr = max_finite(
            max_finite(max_abs_diff(&dr0gs, &dr0gd), max_abs_diff(&dr0ds, &dr0dd)),
            max_finite(max_abs_diff(&drlgs, &drlgd), max_abs_diff(&drlds, &drldd)),
        );
        eprintln!(
            "[W43A FFN {label:20}] K={k:2} tk={top_k} {s_ff:3}/{e_ff:3} T={t:4} | fwd={e_fwd:.2e} dx={e_dx:.2e} drw={e_drw:.2e} ds={e_ds:.2e} dr={e_dr:.2e}"
        );
        let gtol = if t >= 1024 { 2e-3 } else { 3e-4 };
        assert!(e_fwd < 2e-4, "[{label}] fwd err={e_fwd:.2e}");
        assert!(e_dx < gtol && e_drw < gtol && e_ds < gtol && e_dr < gtol, "[{label}] grad err exceeded {gtol:.1e}");
    }

    // 1b. Router-only NaN weight propagation parity with FINITE shared expert output
    //     (so bypassed routed NaN cannot hide behind shared expert NaN) + single-token isolation.
    {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, 64, 64);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        let (b, n, d) = (2usize, 8usize, 64usize);
        let x_clean = rand_vec(b * n * d, 43_199, 0.5);
        let m_v = vec![1.0f32; b * n];

        // First verify shared expert output on clean finite `x_clean` is 100% finite.
        {
            let ffn_chk = V4MoeFfn::<WgpuPlain>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let xf = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(x_clean.clone(), [b * n, d]), wdev);
            let y_shared = ffn_chk
                .shared
                .forward(xf, 64)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert!(
                y_shared.iter().all(|v| v.is_finite()),
                "shared expert output must be strictly finite for router-only NaN test"
            );
        }

        // Inject NaN ONLY into router.bias[0] while keeping x_clean and shared/routed experts finite.
        let eval_router_nan = |sparse: bool| -> Vec<f32> {
            set_wgpu_moe_sparse_enabled(sparse);
            let before = wgpu_moe_sparse_dispatch_count();
            let mut ffn = V4MoeFfn::<WgpuPlain>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let mut rb = vec![0.0f32; 8];
            rb[0] = f32::NAN;
            ffn.router.bias = Some(Param::from_tensor(Tensor::<WgpuPlain, 1>::from_data(
                TensorData::new(rb, [8]),
                wdev,
            )));
            let xt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(x_clean.clone(), [b, n, d]), wdev);
            let mt = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
            let (yt, _) = ffn.forward_device(xt, Some(&mt));
            let out = yt.into_data().to_vec::<f32>().unwrap();
            let after = wgpu_moe_sparse_dispatch_count();
            if sparse {
                assert!(after > before, "router-only NaN propagation test must dispatch sparse kernel");
            }
            out
        };

        let y_dense_rnan = eval_router_nan(false);
        let y_sparse_rnan = eval_router_nan(true);
        set_wgpu_moe_sparse_enabled(true);

        assert!(
            y_dense_rnan.iter().all(|v| v.is_nan()),
            "dense reference must propagate router-only NaN even with finite shared expert"
        );
        assert!(
            y_sparse_rnan.iter().all(|v| v.is_nan()),
            "sparse kernel must propagate router-only NaN even with finite shared expert (cannot hide behind shared NaN)"
        );

        // Also check single-token input NaN isolation (token 3 NaN, all other tokens match dense).
        let mut x_v = x_clean;
        x_v[3 * d] = f32::NAN;
        let eval_tok_nan = |sparse: bool| -> Vec<f32> {
            set_wgpu_moe_sparse_enabled(sparse);
            let before = wgpu_moe_sparse_dispatch_count();
            let ffn = V4MoeFfn::<WgpuPlain>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let xt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev);
            let mt = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
            let (yt, _) = ffn.forward_device(xt, Some(&mt));
            let out = yt.into_data().to_vec::<f32>().unwrap();
            let after = wgpu_moe_sparse_dispatch_count();
            if sparse {
                assert!(after > before, "token NaN isolation test must dispatch sparse kernel");
            }
            out
        };

        let y_dense = eval_tok_nan(false);
        let y_sparse = eval_tok_nan(true);
        set_wgpu_moe_sparse_enabled(true);

        assert!(
            y_dense[3 * d..(3 + 1) * d].iter().all(|v| v.is_nan()),
            "dense reference should propagate NaN on poisoned token 3"
        );
        assert!(
            y_sparse[3 * d..(3 + 1) * d].iter().all(|v| v.is_nan()),
            "sparse kernel must propagate NaN on poisoned token 3"
        );
        for tok in 0..(b * n) {
            if tok == 3 {
                continue;
            }
            let e = max_abs_diff(&y_sparse[tok * d..(tok + 1) * d], &y_dense[tok * d..(tok + 1) * d]);
            assert!(e < 2e-4, "clean token {tok} mismatch in NaN routing test: {e:.2e}");
        }
        eprintln!("[W43A Router-Only & Token NaN Propagation] sparse == dense PASS");
    }

    // 1c. Grid-stride weighted-SwiGLU backward (`m_cap = 66_048 > 65_535` grid_x cap) verifying
    //     shared-memory reuse barrier (`sync_cube()`) in `wgpu_moe_sparse_weighted_swiglu_w45b_bwd_kernel`!
    {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(4, 2, 16, 16);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        let (b, n, d) = (1032usize, 32usize, 64usize); // T = 33_024 -> m_cap = 66_048 > 65_535!
        let t = b * n;
        let x_v = rand_vec(t * d, 43_250, 0.3);
        let wl_v = rand_vec(t * d, 43_251, 0.15);
        let run_gs = |sparse: bool| {
            set_wgpu_moe_sparse_enabled(sparse);
            let before = wgpu_moe_sparse_dispatch_count();
            let ffn = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let xt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
                .require_grad();
            let wlt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wl_v.clone(), [b, n, d]), wdev);
            let (yt, _) = ffn.forward_device(xt.clone(), None);
            let g = (yt * wlt).sum().backward();
            let drw = ffn.router.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let after = wgpu_moe_sparse_dispatch_count();
            if sparse {
                assert!(after > before, "grid-stride bwd test must dispatch sparse kernel");
            }
            drw
        };
        let drw_d = run_gs(false);
        let drw_s = run_gs(true);
        set_wgpu_moe_sparse_enabled(true);
        let err = max_abs_diff(&drw_s, &drw_d);
        eprintln!("[W43A Grid-Stride SwiGLU Bwd m_cap=66048 > 65535] drw_err={err:.2e}");
        assert!(err < 1e-2, "grid-stride SwiGLU bwd drw mismatch: {err:.2e}");
    }

    // 2. Deterministic ties (all-zero router -> exact smaller-index selection 0..top_k)
    {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, 128, 64);
        let mut ffn_w = V4MoeFfn::<WgpuAd>::new(&cfg, wdev).unwrap();
        ffn_w.router.weight = Param::from_tensor(Tensor::<WgpuAd, 2>::zeros([64, 8], wdev));
        ffn_w.router.bias = Some(Param::from_tensor(Tensor::<WgpuAd, 1>::zeros([8], wdev)));
        let x_v = rand_vec(2 * 10 * 64, 43_201, 0.7);
        let mut m_v = vec![1.0f32; 20];
        m_v[9] = 0.0;
        m_v[19] = 0.0;
        let x_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [2, 10, 64]), wdev);
        let m_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [2, 10]), wdev);
        let (y_w, c_w) = ffn_w.forward_device(x_w, Some(&m_w));
        let counts = counts_f32_to_u64_exact(
            c_w.inner().into_data().to_vec::<f32>().unwrap(),
            "det_tie",
        );
        assert_eq!(counts, vec![18, 18, 0, 0, 0, 0, 0, 0], "deterministic tie-break failed");
        let cpu_ffn = ffn_w.to_cpu_moe_ffn();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, 20);
        let mut y_cpu = vec![0.0f32; 20 * 64];
        cpu_ffn.forward(&x_v, Some(&m_v), &mut y_cpu, None, &mut sc);
        let tie_err = max_abs_diff(&y_w.inner().into_data().to_vec::<f32>().unwrap(), &y_cpu);
        assert!(tie_err < 2e-4, "deterministic tie err={tie_err:.2e}");
    }

    // 3. Frozen experts on Vulkan<u8> (partial routed, shared frozen, all experts frozen, x+router frozen)
    for &(freeze_mode, s_ff, e_ff) in &[
        ("partial_routed_eq", 64usize, 64usize),
        ("partial_routed_uneq", 96, 64),
        ("shared_frozen_uneq", 96, 64),
        ("all_experts_frozen", 64, 64),
        ("inputs_frozen_routed", 64, 64),
    ] {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, s_ff, e_ff);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        let x_v = rand_vec(2 * 8 * 64, 43_300, 0.7);
        let wl_v = rand_vec(2 * 8 * 64, 43_301, 0.4);
        let m_v = vec![1.0f32; 16];

        let run_vk = |sparse: bool| {
            set_wgpu_moe_sparse_enabled(sparse);
            let mut ffn = V4MoeFfn::<VulkanAd>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let freeze_lin = |lin: &mut Linear<VulkanAd>| {
                let w = lin.weight.val().set_require_grad(false);
                lin.weight = Param::initialized(lin.weight.id, w);
                if let Some(ref b) = lin.bias {
                    let bv = b.val().set_require_grad(false);
                    lin.bias = Some(Param::initialized(b.id, bv));
                }
            };
            let track_x = freeze_mode != "inputs_frozen_routed";
            match freeze_mode {
                "partial_routed_eq" | "partial_routed_uneq" => {
                    for exp in ffn.routed.iter_mut().take(4) {
                        freeze_lin(&mut exp.gate_up);
                        freeze_lin(&mut exp.down);
                    }
                }
                "shared_frozen_uneq" => {
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                }
                "all_experts_frozen" => {
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                    for exp in &mut ffn.routed {
                        freeze_lin(&mut exp.gate_up);
                        freeze_lin(&mut exp.down);
                    }
                }
                "inputs_frozen_routed" => {
                    freeze_lin(&mut ffn.router);
                    freeze_lin(&mut ffn.shared.gate_up);
                    freeze_lin(&mut ffn.shared.down);
                }
                _ => unreachable!(),
            }
            let mut x_t = Tensor::<VulkanAd, 3>::from_data(TensorData::new(x_v.clone(), [2, 8, 64]), wdev);
            if track_x {
                x_t = x_t.require_grad();
            }
            let m_t = Tensor::<VulkanAd, 2>::from_data(TensorData::new(m_v.clone(), [2, 8]), wdev);
            let wl_t = Tensor::<VulkanAd, 3>::from_data(TensorData::new(wl_v.clone(), [2, 8, 64]), wdev);
            let (y, _) = ffn.forward_device(x_t.clone(), Some(&m_t));
            let yv = y.clone().inner().into_data().to_vec::<f32>().unwrap();
            let g = (y * wl_t).sum().backward();
            (
                yv,
                x_t.grad(&g).map(|t| t.into_data().to_vec::<f32>().unwrap()),
                ffn.router.weight.grad(&g).map(|t| t.into_data().to_vec::<f32>().unwrap()),
                ffn.shared.gate_up.weight.grad(&g).map(|t| t.into_data().to_vec::<f32>().unwrap()),
                ffn.routed[0].gate_up.weight.grad(&g).map(|t| t.into_data().to_vec::<f32>().unwrap()),
                ffn.routed[7].gate_up.weight.grad(&g).map(|t| t.into_data().to_vec::<f32>().unwrap()),
            )
        };

        let (yd, dxd, drd, dsd, dr0d, dr7d) = run_vk(false);
        let (ys, dxs, drs, dss, dr0s, dr7s) = run_vk(true);
        set_wgpu_moe_sparse_enabled(true);

        assert!(max_abs_diff(&ys, &yd) < 2e-4, "[{freeze_mode}] fwd mismatch");
        for (name, a, b) in [
            ("dx", dxs, dxd),
            ("router", drs, drd),
            ("shared", dss, dsd),
            ("r0", dr0s, dr0d),
            ("r7", dr7s, dr7d),
        ] {
            assert_eq!(a.is_some(), b.is_some(), "[{freeze_mode}] {name} presence mismatch");
            if let (Some(va), Some(vb)) = (a, b) {
                assert!(max_abs_diff(&va, &vb) < 4e-4, "[{freeze_mode}] {name} grad mismatch");
            }
        }
        eprintln!("[W43A Frozen {freeze_mode:22}] Vulkan<u8> sparse vs dense PASS");
    }

    // 4. Storage-limit override: verify valid chunked paths (sparse, dense, per-expert) AND
    //    explicitly reject unsupported shapes (never silently exceed advertised storage cap!).
    {
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(8, 2, 64, 64);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        // T = 640, D = 64, K = 8, s_ff = e_ff = 64:
        // - io [640, 64] = 160 KiB, router_w [128, 128] = 64 KiB, single_expert_w [128, 128] = 64 KiB
        // - w_gu_stack = 256 KiB, dense_static_cat = 320 KiB, gu_perm = 640 KiB
        let (b, n, d) = (20usize, 32usize, 64usize);
        let x_v = rand_vec(b * n * d, 43_400, 0.5);
        let wl_v = rand_vec(b * n * d, 43_401, 0.25);
        let m_v = vec![1.0f32; b * n];

        let run_lim = |ov: u64, sparse_en: bool| {
            set_wgpu_moe_sparse_enabled(sparse_en);
            set_wgpu_moe_max_storage_bytes_override(ov);
            let before = wgpu_moe_sparse_dispatch_count();
            let ffn = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            let x = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
                .require_grad();
            let m = Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
            let wl = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wl_v.clone(), [b, n, d]), wdev);
            let (y, _) = ffn.forward_device(x.clone(), Some(&m));
            let yv = y.clone().inner().into_data().to_vec::<f32>().unwrap();
            let g = (y * wl).sum().backward();
            let dx = x.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dr0 = ffn.routed[0].gate_up.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let after = wgpu_moe_sparse_dispatch_count();
            set_wgpu_moe_max_storage_bytes_override(0);
            set_wgpu_moe_sparse_enabled(true);
            (yv, dx, dr0, after.saturating_sub(before))
        };
        let (y_ref, dx_ref, dr0_ref, _) = run_lim(0, true);

        // Valid chunked limits:
        // - 512 KiB: sparse token chunking (256 KiB weights fit, 640 KiB gu_perm chunked -> sparse dispatches >= 2)
        // - 384 KiB (sparse off): dense chunking (320 KiB static cat fits, 1600 KiB dense acts chunked)
        // - 200 KiB: per-expert chunking (256 KiB sparse & 320 KiB dense exceed cap -> 0 sparse dispatches; 160 KiB io & 64 KiB single expert fit!)
        for &(label, override_bytes, sparse_en, expect_sparse_min_dispatches) in &[
            ("sparse_chunk_512KiB", 512 * 1024u64, true, 2u64),
            ("dense_chunk_384KiB", 384 * 1024u64, false, 0u64),
            ("per_expert_chunk_200KiB", 200 * 1024u64, true, 0u64),
        ] {
            let (y_lim, dx_lim, dr0_lim, dispatches) = run_lim(override_bytes, sparse_en);
            if expect_sparse_min_dispatches > 0 {
                assert!(
                    dispatches >= expect_sparse_min_dispatches,
                    "[{label}] expected >= {expect_sparse_min_dispatches} chunked sparse dispatches, got {dispatches}"
                );
            } else {
                assert_eq!(
                    dispatches, 0,
                    "[{label}] expected 0 sparse dispatches under cap {override_bytes}B, got {dispatches}"
                );
            }
            let ey = max_abs_diff(&y_ref, &y_lim);
            let edx = max_abs_diff(&dx_ref, &dx_lim);
            let edr0 = max_abs_diff(&dr0_ref, &dr0_lim);
            eprintln!("[W43A StorageGuard {label:24}] limit={override_bytes}B dispatches={dispatches} | fwd={ey:.2e} dx={edx:.2e} dr0={edr0:.2e}");
            assert!(ey < 2e-4 && edx < 3e-4 && edr0 < 5e-4);
        }

        // Unsupported limits (16 KiB and 64 B cannot fit 160 KiB io or 64 KiB single expert weight):
        // must fail explicitly rather than silently exceeding the advertised storage cap.
        for &(label, override_bytes) in &[
            ("unsupported_16KiB", 16 * 1024u64),
            ("unsupported_64B", 64u64),
        ] {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = run_lim(override_bytes, true);
            }));
            set_wgpu_moe_max_storage_bytes_override(0);
            set_wgpu_moe_sparse_enabled(true);
            assert!(
                res.is_err(),
                "[{label}] limit={override_bytes}B must reject unsupported shape instead of silently exceeding cap"
            );
            eprintln!("[W43A StorageGuard {label:24}] limit={override_bytes}B rejected unsupported shape PASS");
        }
    }

    // 5. Central Finite-Difference gradient check on V4MoeFfn (x, router.weight, routed[0].gate_up, routed[0].down)
    {
        set_wgpu_moe_sparse_enabled(true);
        let base_cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32);
        let cfg = base_cfg.with_moe(4, 2, 64, 64);
        let (b, n, d) = (2usize, 8usize, 64usize);
        let cpu_ffn = V4MoeFfn::<CpuAd>::new(&cfg, &cdev).unwrap().to_cpu_moe_ffn();
        let x_v = rand_vec(b * n * d, 43_450, 0.5);
        let wl_v = rand_vec(b * n * d, 43_451, 0.5);
        let m_v = vec![1.0f32; b * n];

        let ffn_ad = V4MoeFfn::<WgpuAd>::new(&cfg, wdev)
            .unwrap()
            .load_from_cpu_ffn(&cpu_ffn, wdev);
        let x_ad = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), wdev)
            .require_grad();
        let m_ad = Tensor::<WgpuAd, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
        let wl_ad = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wl_v.clone(), [b, n, d]), wdev);
        let (y_ad, _) = ffn_ad.forward_device(x_ad.clone(), Some(&m_ad));
        let g_ad = (y_ad * wl_ad).sum().backward();
        let ad_dx = x_ad.grad(&g_ad).unwrap().into_data().to_vec::<f32>().unwrap();
        let ad_drw = ffn_ad.router.weight.grad(&g_ad).unwrap().into_data().to_vec::<f32>().unwrap();
        let ad_gu0 = ffn_ad.routed[0].gate_up.weight.grad(&g_ad).unwrap().into_data().to_vec::<f32>().unwrap();
        let ad_dn0 = ffn_ad.routed[0].down.weight.grad(&g_ad).unwrap().into_data().to_vec::<f32>().unwrap();

        let eval_loss = |xv: &[f32], rw: &[f32], gu0: &[f32], dn0: &[f32]| -> f64 {
            let mut ffn = V4MoeFfn::<WgpuPlain>::new(&cfg, wdev)
                .unwrap()
                .load_from_cpu_ffn(&cpu_ffn, wdev);
            ffn.router.weight = Param::initialized(
                ffn.router.weight.id,
                Tensor::<WgpuPlain, 2>::from_data(TensorData::new(rw.to_vec(), [d, 4]), wdev),
            );
            ffn.routed[0].gate_up.weight = Param::initialized(
                ffn.routed[0].gate_up.weight.id,
                Tensor::<WgpuPlain, 2>::from_data(TensorData::new(gu0.to_vec(), [d, 128]), wdev),
            );
            ffn.routed[0].down.weight = Param::initialized(
                ffn.routed[0].down.weight.id,
                Tensor::<WgpuPlain, 2>::from_data(TensorData::new(dn0.to_vec(), [64, d]), wdev),
            );
            let xt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(xv.to_vec(), [b, n, d]), wdev);
            let mt = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(m_v.clone(), [b, n]), wdev);
            let (yt, _) = ffn.forward_device(xt, Some(&mt));
            yt.into_data()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(wl_v.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum()
        };

        let rw0 = ffn_ad.router.weight.val().inner().into_data().to_vec::<f32>().unwrap();
        let gu0 = ffn_ad.routed[0].gate_up.weight.val().inner().into_data().to_vec::<f32>().unwrap();
        let dn0 = ffn_ad.routed[0].down.weight.val().inner().into_data().to_vec::<f32>().unwrap();
        let h_fd = 1e-3f32;
        let mut max_fd = 0.0f32;
        for &idx in &[0usize, 73, x_v.len() - 1] {
            let (mut p, mut m) = (x_v.clone(), x_v.clone());
            p[idx] += h_fd;
            m[idx] -= h_fd;
            let num = ((eval_loss(&p, &rw0, &gu0, &dn0) - eval_loss(&m, &rw0, &gu0, &dn0)) / (2.0 * h_fd as f64)) as f32;
            max_fd = max_finite(max_fd, (num - ad_dx[idx]).abs());
        }
        for &idx in &[0usize, 13, rw0.len() - 1] {
            let (mut p, mut m) = (rw0.clone(), rw0.clone());
            p[idx] += h_fd;
            m[idx] -= h_fd;
            let num = ((eval_loss(&x_v, &p, &gu0, &dn0) - eval_loss(&x_v, &m, &gu0, &dn0)) / (2.0 * h_fd as f64)) as f32;
            max_fd = max_finite(max_fd, (num - ad_drw[idx]).abs());
        }
        for &idx in &[0usize, 131, gu0.len() - 1] {
            let (mut p, mut m) = (gu0.clone(), gu0.clone());
            p[idx] += h_fd;
            m[idx] -= h_fd;
            let num = ((eval_loss(&x_v, &rw0, &p, &dn0) - eval_loss(&x_v, &rw0, &m, &dn0)) / (2.0 * h_fd as f64)) as f32;
            max_fd = max_finite(max_fd, (num - ad_gu0[idx]).abs());
        }
        for &idx in &[0usize, 99, dn0.len() - 1] {
            let (mut p, mut m) = (dn0.clone(), dn0.clone());
            p[idx] += h_fd;
            m[idx] -= h_fd;
            let num = ((eval_loss(&x_v, &rw0, &gu0, &p) - eval_loss(&x_v, &rw0, &gu0, &m)) / (2.0 * h_fd as f64)) as f32;
            max_fd = max_finite(max_fd, (num - ad_dn0[idx]).abs());
        }
        eprintln!("[W43A Central FD V4MoeFfn] max_fd_err={max_fd:.2e}");
        assert!(max_fd < 5e-3, "W43A central FD err={max_fd:.2e}");
    }

    // 6. Full V4MoeModel 5-step V4FusedAdamW + apply_routing_bias_updates_device (Wgpu<u32> + Vulkan<u8>)
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_beta1(0.9)
        .with_beta2(0.999)
        .with_eps(1e-8)
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let model_cases: &[(&str, V4MoeConfig, usize, usize, usize, bool, u64)] = &[
        (
            "tact192_static_eq_n32",
            V4Config::tactical_192x3().with_smolgen(false).with_moe(8, 2, 128, 128),
            3,
            32,
            8,
            false,
            43_501,
        ),
        (
            "tact192_smolgen_eq_n32",
            V4Config::tactical_192x3().with_smolgen(true).with_moe(8, 2, 128, 128),
            3,
            32,
            8,
            true,
            43_502,
        ),
        (
            "tact192_smolgen_uneq_n16",
            V4Config::tactical_192x3().with_smolgen(true).with_moe(8, 2, 128, 64),
            2,
            16,
            6,
            false,
            43_503,
        ),
    ];

    for &(label, cfg, b, n, a, all_mask_b0, seed) in model_cases {
        let base = cfg.base;
        let init_cpu = build_active_cpu_moe_net(cfg, seed);
        let surv_w = rand_vec(base.d_model * 3, seed + 10, 0.1);
        let surv_b = rand_vec(3, seed + 11, 0.05);

        let ent_v = rand_vec(b * n * base.entity_dim, seed + 20, 0.5);
        let mut mask_v = vec![1.0f32; b * n];
        for bi in 0..b {
            if all_mask_b0 && bi == 0 {
                for j in 0..n {
                    mask_v[bi * n + j] = 0.0;
                }
            } else {
                mask_v[bi * n + (n - 1)] = 0.0;
            }
        }
        let mut rng = SplitMix64::new(seed + 21);
        let pair_v: Vec<i32> = (0..b * n * n)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let goal_v = rand_vec(b * base.goal_dim, seed + 22, 0.5);
        let act_v = rand_vec(b * a * base.action_dim, seed + 23, 0.5);
        let ai_v: Vec<i32> = (0..b * a)
            .map(|k| if k % 7 == 0 { -1 } else { (rng.next_u64() % n as u64) as i32 })
            .collect();
        let ti_v: Vec<i32> = (0..b * a)
            .map(|k| if k % 9 == 0 { -1 } else { (rng.next_u64() % n as u64) as i32 })
            .collect();
        let mut t_pol_v = vec![0.0f32; b * a];
        for bi in 0..b {
            let mut s = 0.0f32;
            for j in 0..a {
                let v = 0.1 + rng.next_f32();
                t_pol_v[bi * a + j] = v;
                s += v;
            }
            for j in 0..a {
                t_pol_v[bi * a + j] /= s;
            }
        }
        let a_mask_v = vec![1.0f32; b * a];

        let run_5steps_backend = |sparse: bool, use_vulkan: bool| {
            set_wgpu_moe_sparse_enabled(sparse);
            if use_vulkan {
                let mut m = V4MoeModel::<VulkanAd>::from_cpu_moe_net(&init_cpu, wdev);
                set_det_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let mut opt = opt_cfg.init::<VulkanAd>();
                let ent = Tensor::<VulkanAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), wdev);
                let mask = Tensor::<VulkanAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<VulkanAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<VulkanAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), wdev);
                let act = Tensor::<VulkanAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), wdev);
                let ai = Tensor::<VulkanAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<VulkanAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
                let t_pol = Tensor::<VulkanAd, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
                let a_mask = Tensor::<VulkanAd, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

                let (o0, lc0) = m.forward_with_counts(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let mut fwd0 = o0.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
                fwd0.extend(o0.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
                fwd0.extend(o0.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
                let cnt0 = counts_ad_to_u64(&lc0);
                let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o0.value.hl_logits.powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
                let g0 = l0.backward();
                let grads0 = collect_moe_model_grads(&m, &g0);
                m = opt.step(4e-4, m, g0);
                m.apply_routing_bias_updates_device(&lc0);
                let mut loss4 = 0.0f32;
                for step in 1..5 {
                    let (o, lc) = m.forward_with_counts(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                        + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                    if step == 4 {
                        loss4 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                    }
                    let g = l.backward();
                    m = opt.step(4e-4, m, g);
                    m.apply_routing_bias_updates_device(&lc);
                }
                let rb5: Vec<Vec<f32>> = m.layers.iter().map(|l| l.moe.routing_bias().to_vec()).collect();
                (fwd0, cnt0, grads0, flatten_model_params(&m), rb5, loss4)
            } else {
                let mut m = V4MoeModel::<WgpuAd>::from_cpu_moe_net(&init_cpu, wdev);
                set_det_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let mut opt = opt_cfg.init::<WgpuAd>();
                let ent = Tensor::<WgpuAd, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base.entity_dim]), wdev);
                let mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<WgpuAd, 2>::from_data(TensorData::new(goal_v.clone(), [b, base.goal_dim]), wdev);
                let act = Tensor::<WgpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base.action_dim]), wdev);
                let ai = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<WgpuAd, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
                let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
                let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

                let (o0, lc0) = m.forward_with_counts(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let mut fwd0 = o0.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
                fwd0.extend(o0.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
                fwd0.extend(o0.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
                let cnt0 = counts_ad_to_u64(&lc0);
                let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o0.value.hl_logits.powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
                let g0 = l0.backward();
                let grads0 = collect_moe_model_grads(&m, &g0);
                m = opt.step(4e-4, m, g0);
                m.apply_routing_bias_updates_device(&lc0);
                let mut loss4 = 0.0f32;
                for step in 1..5 {
                    let (o, lc) = m.forward_with_counts(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                        + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                    if step == 4 {
                        loss4 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                    }
                    let g = l.backward();
                    m = opt.step(4e-4, m, g);
                    m.apply_routing_bias_updates_device(&lc);
                }
                let rb5: Vec<Vec<f32>> = m.layers.iter().map(|l| l.moe.routing_bias().to_vec()).collect();
                (fwd0, cnt0, grads0, flatten_model_params(&m), rb5, loss4)
            }
        };

        let (fwd_d, cnt_d, grads_d, w5_d, rb5_d, loss4_d) = run_5steps_backend(false, false);
        let (fwd_s, cnt_s, grads_s, w5_s, rb5_s, loss4_s) = run_5steps_backend(true, false);
        let (fwd_vk, cnt_vk, grads_vk, w5_vk, rb5_vk, loss4_vk) = run_5steps_backend(true, true);
        set_wgpu_moe_sparse_enabled(true);

        assert_eq!(cnt_s, cnt_d, "[{label}] Wgpu sparse vs dense counts");
        assert_eq!(cnt_vk, cnt_d, "[{label}] Vulkan sparse vs dense counts");
        assert_eq!(rb5_s, rb5_d, "[{label}] Wgpu sparse vs dense 5-step routing_bias");
        assert_eq!(rb5_vk, rb5_d, "[{label}] Vulkan sparse vs dense 5-step routing_bias");

        let fwd_err = max_finite(max_abs_diff(&fwd_s, &fwd_d), max_abs_diff(&fwd_vk, &fwd_d));
        let (grad_err, worst_g) = compare_grads(&grads_s, &grads_d);
        let (grad_vk_err, _) = compare_grads(&grads_vk, &grads_d);
        let w5_mae = max_finite(mae_diff(&w5_s, &w5_d), mae_diff(&w5_vk, &w5_d));
        let l4_err = max_finite((loss4_s - loss4_d).abs(), (loss4_vk - loss4_d).abs());

        eprintln!(
            "[W43A 5-step {label:23}] Wgpu+Vulkan sparse vs dense: fwd={fwd_err:.2e} grad={grad_err:.2e} (vk={grad_vk_err:.2e}, {worst_g}) l4={l4_err:.2e} w5_mae={w5_mae:.2e} | counts/rb5=EXACT"
        );
        assert!(fwd_err < 2e-4, "[{label}] fwd_err={fwd_err:.2e}");
        assert!(grad_err < 3e-4 && grad_vk_err < 3e-4, "[{label}] grad_err={grad_err:.2e}");
        assert!(l4_err < 2e-4, "[{label}] l4_err={l4_err:.2e}");
        assert!(w5_mae < 3e-5, "[{label}] w5_mae={w5_mae:.2e}");
    }
}

/// Wave 43A 2-run synced interleaved A/B benchmark for full `V4MoeModel 192x3 K=8 top_k=2 128/128`:
/// FlashPairBias + Policy + Outside-Trunk ON for BOTH arms, identical cloned initial weights (`m0.clone()`),
/// toggling `set_wgpu_moe_sparse_enabled(false)` (dense) vs `true` (sparse).
#[test]
#[ignore = "Wave 43A: 2-run synced interleaved full V4MoeModel Train+Infer A/B (dense vs sparse); run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave43a_v4_moe_sparse_ab_bench() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_policy_switches(true, true, true);
    set_wgpu_moe_flash_pair_bias_switch(true);
    set_wgpu_moe_max_storage_bytes_override(0);

    let hw = init_wgpu_gpu();
    let dev = &hw.device;
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let shapes: &[(usize, usize, usize)] = &[
        (256, 64, 16),
        (512, 16, 16),
        (512, 32, 16),
        (512, 64, 16),
    ];

    eprintln!(
        "[Wave43A Full V4MoeModel A/B] {} | max_storage={:.1} MiB | Flash+Policy+Outside=ON | note=RTX 5070 Ti Vulkan SPIR-V only, never implies AMD ROCm/CUDA",
        hw.adapter_desc,
        hw.max_storage_bytes as f64 / (1024.0 * 1024.0),
    );

    for &(mode_label, smolgen) in &[("static", false), ("smolgen", true)] {
        let cfg = V4Config::tactical_192x3()
            .with_smolgen(smolgen)
            .with_moe(8, 2, 128, 128);
        let base = cfg.base;

        for &(bs, bn, ba) in shapes {
            let mut rng = SplitMix64::new(43_800 + (bs as u64) * 31 + (bn as u64) * 7 + ba as u64);
            let codes: Vec<i32> = (0..bs * bn * bn)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let pair_t = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
            let ent_t = Tensor::<WgpuAd, 3>::from_data(
                TensorData::new(vec![0.1f32; bs * bn * base.entity_dim], [bs, bn, base.entity_dim]),
                dev,
            );
            let mask_t = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
            let goal_t = Tensor::<WgpuAd, 2>::from_data(
                TensorData::new(vec![0.25f32; bs * base.goal_dim], [bs, base.goal_dim]),
                dev,
            );
            let act_t = Tensor::<WgpuAd, 3>::from_data(
                TensorData::new(vec![0.1f32; bs * ba * base.action_dim], [bs, ba, base.action_dim]),
                dev,
            );
            let ai_t = Tensor::<WgpuAd, 2, Int>::from_data(
                TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                dev,
            );
            let ti_t = Tensor::<WgpuAd, 2, Int>::from_data(
                TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                dev,
            );
            let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
            let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

            // Identical cloned initial weights across dense (0) & sparse (1).
            let m0 = V4MoeModel::<WgpuAd>::new(cfg, dev).unwrap();
            let mut models: [Option<V4MoeModel<WgpuAd>>; 2] = [Some(m0.clone()), Some(m0)];
            let mut opts = [opt_cfg.init::<WgpuAd>(), opt_cfg.init::<WgpuAd>()];

            for _ in 0..2 {
                for (mi, sparse) in [false, true].into_iter().enumerate() {
                    set_wgpu_moe_sparse_enabled(sparse);
                    let m = models[mi].take().unwrap();
                    let (o, lc) = m.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        ai_t.clone(),
                        ti_t.clone(),
                    );
                    std::hint::black_box(&lc);
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean();
                    let grad = l.backward();
                    models[mi] = Some(opts[mi].step(4e-4, m, grad));
                }
            }
            WgpuAd::sync(dev).expect("train warmup sync");

            for run in 1..=2usize {
                let rounds = 5usize;
                let mut ms: [Vec<f64>; 2] = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
                for r in 0..rounds {
                    for step_off in 0..2usize {
                        let mi = (r + run + step_off) % 2;
                        set_wgpu_moe_sparse_enabled(mi == 1);
                        WgpuAd::sync(dev).unwrap();
                        let t0 = Instant::now();
                        let m = models[mi].take().unwrap();
                        let (o, lc) = m.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        std::hint::black_box(&lc);
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grad = l.backward();
                        models[mi] = Some(opts[mi].step(4e-4, m, grad));
                        WgpuAd::sync(dev).unwrap();
                        ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for v in &mut ms {
                    v.sort_by(|a, b| a.total_cmp(b));
                }
                let med_d = ms[0][rounds / 2];
                let med_s = ms[1][rounds / 2];
                eprintln!(
                    "[W43A Train R{run} {mode_label:7} B={bs:3} N={bn:2} A={ba:2}] dense={:.2}/{:.2}ms | sparse={:.2}/{:.2}ms | speedup={:.3}x ({:.0} s/s)",
                    ms[0][0], med_d, ms[1][0], med_s, med_d / med_s, (bs as f64) * 1000.0 / med_s,
                );
            }

            // Pure Inference A/B (plain Wgpu<f32, i32, u32>)
            let m_inf = models[1].as_ref().unwrap().valid();
            let ent_i = ent_t.inner();
            let mask_i = mask_t.inner();
            let pair_i = pair_t.inner();
            let goal_i = goal_t.inner();
            let act_i = act_t.inner();
            let ai_i = ai_t.inner();
            let ti_i = ti_t.inner();

            for sparse in [false, true] {
                set_wgpu_moe_sparse_enabled(sparse);
                for _ in 0..2 {
                    let (o, lc) = m_inf.forward_with_counts(
                        ent_i.clone(),
                        mask_i.clone(),
                        pair_i.clone(),
                        Some(goal_i.clone()),
                        act_i.clone(),
                        ai_i.clone(),
                        ti_i.clone(),
                    );
                    std::hint::black_box((&o.policy_q.policy_logits, &lc));
                }
            }
            WgpuPlain::sync(dev).expect("infer warmup sync");

            for run in 1..=2usize {
                let rounds = 6usize;
                let mut ms: [Vec<f64>; 2] = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
                for r in 0..rounds {
                    for step_off in 0..2usize {
                        let mi = (r + run + step_off) % 2;
                        set_wgpu_moe_sparse_enabled(mi == 1);
                        WgpuPlain::sync(dev).unwrap();
                        let t0 = Instant::now();
                        let (o, lc) = m_inf.forward_with_counts(
                            ent_i.clone(),
                            mask_i.clone(),
                            pair_i.clone(),
                            Some(goal_i.clone()),
                            act_i.clone(),
                            ai_i.clone(),
                            ti_i.clone(),
                        );
                        std::hint::black_box((&o.policy_q.policy_logits, &lc));
                        WgpuPlain::sync(dev).unwrap();
                        ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for v in &mut ms {
                    v.sort_by(|a, b| a.total_cmp(b));
                }
                let med_d = (ms[0][rounds / 2 - 1] + ms[0][rounds / 2]) * 0.5;
                let med_s = (ms[1][rounds / 2 - 1] + ms[1][rounds / 2]) * 0.5;
                eprintln!(
                    "[W43A Infer R{run} {mode_label:7} B={bs:3} N={bn:2} A={ba:2}] dense={:.2}/{:.2}ms | sparse={:.2}/{:.2}ms | speedup={:.3}x ({:.0} s/s)",
                    ms[0][0], med_d, ms[1][0], med_s, med_d / med_s, (bs as f64) * 1000.0 / med_s,
                );
            }

            let w_check = flatten_model_params(models[1].as_ref().unwrap());
            assert!(w_check.iter().all(|v| v.is_finite()), "non-finite post-bench weights");
            drop((
                models, opts, m_inf, ent_i, mask_i, pair_i, goal_i, act_i, ai_i, ti_i, t_pol,
                a_mask,
            ));
            let _ = WgpuAd::sync(dev);
            <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev).memory_cleanup();
        }
    }
}

/// Wave 43A separate-process CubeCL reserved VRAM probe for full `V4MoeModel 192x3 K=8 top_k=2 128/128`.
/// Configure via `W43A_MODE=dense|sparse`, `W43A_SMOLGEN=0|1`, `W43A_B=512`, `W43A_N=64`, `W43A_A=16`.
#[test]
#[ignore = "Wave 43A: Separate-process CubeCL reserved VRAM probe for full V4MoeModel (dense vs sparse); run with --ignored --nocapture --test-threads=1"]
fn wgpu_wave43a_v4_moe_sparse_vram_probe() {
    let _guard = Wave39bGuard;
    set_wgpu_elemwise_switches(true, true);
    set_wgpu_flash_attn_switch(true);
    set_wgpu_policy_switches(true, true, true);
    set_wgpu_moe_flash_pair_bias_switch(true);
    set_wgpu_moe_max_storage_bytes_override(0);

    let mode = std::env::var("W43A_MODE").unwrap_or_else(|_| "sparse".to_string());
    let sparse = match mode.as_str() {
        "dense" => false,
        "sparse" => true,
        other => panic!("unknown W43A_MODE={other} (expected dense|sparse)"),
    };
    set_wgpu_moe_sparse_enabled(sparse);

    let smolgen = std::env::var("W43A_SMOLGEN").map(|v| v == "1").unwrap_or(false);
    let bs: usize = std::env::var("W43A_B").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let bn: usize = std::env::var("W43A_N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let ba: usize = std::env::var("W43A_A").ok().and_then(|v| v.parse().ok()).unwrap_or(16);

    let hw = init_wgpu_gpu();
    let dev = &hw.device;

    let cfg = V4Config::tactical_192x3()
        .with_smolgen(smolgen)
        .with_moe(8, 2, 128, 128);
    let base = cfg.base;
    let opt_cfg = V4FusedAdamWConfig::new()
        .with_weight_decay(1e-4)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None);

    let mut rng = SplitMix64::new(43_999);
    let codes: Vec<i32> = (0..bs * bn * bn)
        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
        .collect();
    let pair_t = Tensor::<WgpuAd, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
    let ent_t = Tensor::<WgpuAd, 3>::from_data(
        TensorData::new(vec![0.1f32; bs * bn * base.entity_dim], [bs, bn, base.entity_dim]),
        dev,
    );
    let mask_t = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
    let goal_t = Tensor::<WgpuAd, 2>::from_data(
        TensorData::new(vec![0.25f32; bs * base.goal_dim], [bs, base.goal_dim]),
        dev,
    );
    let act_t = Tensor::<WgpuAd, 3>::from_data(
        TensorData::new(vec![0.1f32; bs * ba * base.action_dim], [bs, ba, base.action_dim]),
        dev,
    );
    let ai_t = Tensor::<WgpuAd, 2, Int>::from_data(
        TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
        dev,
    );
    let ti_t = Tensor::<WgpuAd, 2, Int>::from_data(
        TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
        dev,
    );
    let t_pol = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
    let a_mask = Tensor::<WgpuAd, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

    let mut model = V4MoeModel::<WgpuAd>::new(cfg, dev).unwrap();
    let mut opt = opt_cfg.init::<WgpuAd>();
    for _ in 0..3 {
        let (o, lc) = model.forward_with_counts(
            ent_t.clone(),
            mask_t.clone(),
            pair_t.clone(),
            Some(goal_t.clone()),
            act_t.clone(),
            ai_t.clone(),
            ti_t.clone(),
        );
        std::hint::black_box(&lc);
        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
            + o.value.hl_logits.mean()
            + o.policy_q.sibling_q.mean();
        let g = l.backward();
        model = opt.step(4e-4, model, g);
        WgpuAd::sync(dev).unwrap();
    }

    let client = <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev);
    let mem = client.memory_usage().expect("wgpu memory_usage");
    let reserved_mib = mem.bytes_reserved as f64 / (1024.0 * 1024.0);
    let in_use_mib = mem.bytes_in_use as f64 / (1024.0 * 1024.0);
    let finite = flatten_model_params(&model)
        .iter()
        .all(|x| x.is_finite());
    eprintln!(
        "[W43A FullVRAM] mode={mode:6} smolgen={smolgen} B={bs} N={bn} A={ba} cubecl_reserved={reserved_mib:.1} MiB cubecl_in_use={in_use_mib:.1} MiB allocs={} finite={finite}",
        mem.number_allocs
    );
    assert!(finite, "non-finite weights in VRAM probe");
}
