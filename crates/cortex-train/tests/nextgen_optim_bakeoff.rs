//! Wave 44D: Controlled 5-Seed Matched-Budget Optimizer Bake-Off on compact 2-layer `V4Model`
//! (regression HL-Gauss value + sibling-Q + masked policy KL task) comparing:
//!   - Arm 1: Standard `V4FusedAdamW`
//!   - Arm 2: `C-AdamW` (`cautious = true`)
//!   - Arm 3: `C-AdamW + CWD` (`cautious = true, cautious_wd = true`)
//!   - Arm 4: `Muon Hybrid` (5-step Newton-Schulz on 2D transformer hidden matrices with explicit
//!     QKV 3-way & Gate/Up 2-way splits + Moonlight RMS scaling + `V4FusedAdamW` on 1D/heads)

#[cfg(feature = "burn-ndarray")]
mod bakeoff {
    use std::collections::{HashMap, HashSet};
    use std::time::Instant;

    use burn_autodiff::Autodiff;
    use burn_core::module::{Module, ModuleMapper, Param, ParamId};
    use burn_core::tensor::backend::AutodiffBackend;
    use burn_core::tensor::{Int, Tensor, TensorData};
    use burn_ndarray::{NdArray, NdArrayDevice};
    use cortex_env::SplitMix64;
    use cortex_nn::{
        GradProvider, PAIR_JOINT_COUNT_TACTICAL, V4Config, V4FusedAdamW, V4FusedAdamWConfig,
        V4Model, masked_t2_kl_loss,
    };
    use cortex_train::WsdLrSchedule;

    type Inner = NdArray<f32>;
    type B = Autodiff<Inner>;

    /// Quintic Newton-Schulz / Polar-Express 5-step orthogonalization (`X_{k+1} = a X + (b A + c A^2) X`).
    /// Transposes tall matrices (`m > n`) so Gram matrix `A = X X^T` is always `min(m, n) x min(m, n)`.
    fn newton_schulz_5(g: Tensor<Inner, 2>) -> Tensor<Inner, 2> {
        const A: f32 = 3.4445;
        const B_COEF: f32 = -4.7750;
        const C: f32 = 2.0315;

        let [m, n] = g.dims();
        let transposed = m > n;
        let mut x = if transposed { g.transpose() } else { g };
        let norm = x.clone().square().sum().sqrt() + 1e-7f32;
        x = x / norm.unsqueeze::<2>();
        for _ in 0..5 {
            let a_mat = x.clone().matmul(x.clone().transpose());
            let b_mat = a_mat.clone() * B_COEF + a_mat.clone().matmul(a_mat) * C;
            x = x.clone() * A + b_mat.matmul(x);
        }
        if transposed { x.transpose() } else { x }
    }

    /// Splits a 2D weight `[d_in, k * d_out]` into `k` column chunks, orthogonalizes each
    /// independently (preventing Q/K/V or Gate/Up cross-coupling), and re-concatenates.
    fn orthogonalize_split_cols(g: Tensor<Inner, 2>, splits: usize) -> Tensor<Inner, 2> {
        if splits <= 1 {
            return newton_schulz_5(g);
        }
        let [rows, cols] = g.dims();
        debug_assert_eq!(cols % splits, 0);
        let chunk = cols / splits;
        let mut parts = Vec::with_capacity(splits);
        for s in 0..splits {
            let sub = g.clone().slice([0..rows, (s * chunk)..((s + 1) * chunk)]);
            parts.push(newton_schulz_5(sub));
        }
        Tensor::cat(parts, 1)
    }

    #[derive(Clone, Copy)]
    enum MuonRole {
        Full2d,
        SplitQkv,
        SplitGateUp,
    }

    /// Clean Muon Hybrid optimizer:
    /// - 2D transformer hidden weights (`qkv` split 3-way, `w_gate_up` split 2-way, `out_proj`,
    ///   `w_down`) use Nesterov momentum + 5-step Newton-Schulz orthogonalization + Moonlight
    ///   aspect-ratio RMS scaling `0.2 * sqrt(max(r, c))` + decoupled weight decay.
    /// - All 1D params (RMSNorm, biases), input projections, and output heads use `V4FusedAdamW`.
    struct MuonHybrid {
        muon_roles: HashMap<ParamId, MuonRole>,
        muon_buf: HashMap<ParamId, Tensor<Inner, 2>>,
        momentum: f32,
        weight_decay: f32,
        max_grad_norm: Option<f32>,
        adamw: V4FusedAdamW<B>,
    }

    impl MuonHybrid {
        fn new(model: &V4Model<B>, adamw_cfg: V4FusedAdamWConfig, momentum: f32) -> Self {
            let mut muon_roles = HashMap::new();
            for blk in &model.layers {
                muon_roles.insert(blk.qkv.weight.id, MuonRole::SplitQkv);
                muon_roles.insert(blk.o_proj.weight.id, MuonRole::Full2d);
                muon_roles.insert(blk.gate_up.weight.id, MuonRole::SplitGateUp);
                muon_roles.insert(blk.down.weight.id, MuonRole::Full2d);
            }
            Self {
                muon_roles,
                muon_buf: HashMap::new(),
                momentum,
                weight_decay: adamw_cfg.weight_decay,
                max_grad_norm: adamw_cfg.max_grad_norm,
                adamw: adamw_cfg.init::<B>(),
            }
        }

        fn step(&mut self, lr: f64, model: V4Model<B>, mut grads: <B as AutodiffBackend>::Gradients) -> V4Model<B> {
            // 1. Apply Muon updates to tracked 2D hidden matrices (consuming their grads).
            struct MuonMapper<'a> {
                roles: &'a HashMap<ParamId, MuonRole>,
                buf: &'a mut HashMap<ParamId, Tensor<Inner, 2>>,
                grads: &'a mut <B as AutodiffBackend>::Gradients,
                lr: f64,
                momentum: f32,
                weight_decay: f32,
                max_grad_norm: Option<f32>,
            }
            impl ModuleMapper<B> for MuonMapper<'_> {
                fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
                    if D != 2 {
                        return param;
                    }
                    let Some(&role) = self.roles.get(&param.id) else {
                        return param;
                    };
                    let (id, tensor, mapper) = param.consume();
                    let Some(grad) = tensor.grad_remove(self.grads) else {
                        return Param::from_mapped_value(id, tensor, mapper);
                    };
                    let req = tensor.is_require_grad();
                    let dims = tensor.dims();
                    let p2: Tensor<Inner, 2> = tensor.inner().reshape([dims[0], dims[1]]);
                    let mut g2: Tensor<Inner, 2> = grad.reshape([dims[0], dims[1]]);

                    if let Some(max_norm) = self.max_grad_norm {
                        let norm = (g2.clone().square().sum() + 1e-12f32).sqrt();
                        let scale = (norm.recip() * max_norm).clamp_max(1.0f32);
                        g2 = g2 * scale.unsqueeze::<2>();
                    }

                    let b_new = if let Some(b_prev) = self.buf.remove(&id) {
                        b_prev * self.momentum + g2.clone()
                    } else {
                        g2.clone()
                    };
                    let u_in = g2 + b_new.clone() * self.momentum;
                    self.buf.insert(id, b_new);

                    let splits = match role {
                        MuonRole::Full2d => 1,
                        MuonRole::SplitQkv => 3,
                        MuonRole::SplitGateUp => 2,
                    };
                    let ortho = orthogonalize_split_cols(u_in, splits);
                    let sub_cols = dims[1] / splits;
                    // Moonlight RMS-matched scaling: per-entry update RMS ~= 0.2 matching AdamW.
                    let rms_scale = 0.2f32 * (dims[0].max(sub_cols) as f32).sqrt();
                    let wd_scale = (1.0f64 - self.lr * (self.weight_decay as f64)) as f32;
                    let p_new = p2 * wd_scale - ortho * ((self.lr as f32) * rms_scale);
                    let mut out = Tensor::<B, D>::from_inner(p_new.reshape(dims));
                    if req {
                        out = out.require_grad();
                    }
                    Param::from_mapped_value(id, out, mapper)
                }
            }

            let mut mm = MuonMapper {
                roles: &self.muon_roles,
                buf: &mut self.muon_buf,
                grads: &mut grads,
                lr,
                momentum: self.momentum,
                weight_decay: self.weight_decay,
                max_grad_norm: self.max_grad_norm,
            };
            let model = model.map(&mut mm);

            // 2. Remaining parameters (1D norms, biases, embeddings, heads) step via V4FusedAdamW.
            struct SkipMuonGrads<'a> {
                skip: HashSet<ParamId>,
                grads: &'a mut <B as AutodiffBackend>::Gradients,
            }
            impl GradProvider<B> for SkipMuonGrads<'_> {
                fn take_grad<const D: usize>(
                    &mut self,
                    id: ParamId,
                    tensor: &Tensor<B, D>,
                ) -> Option<Tensor<Inner, D>> {
                    if self.skip.contains(&id) {
                        None
                    } else {
                        tensor.grad_remove(self.grads)
                    }
                }
            }
            let skip: HashSet<ParamId> = self.muon_roles.keys().copied().collect();
            let mut prov = SkipMuonGrads {
                skip,
                grads: &mut grads,
            };
            self.adamw.step_with(lr, model, &mut prov)
        }
    }

    fn compact_v4_cfg() -> V4Config {
        let mut cfg = V4Config::tactical_192x3().with_smolgen(false);
        cfg.entity_dim = 16;
        cfg.action_dim = 8;
        cfg.goal_dim = 4;
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.d_ff = 64;
        cfg.d_pol = 32;
        cfg.n_pol_heads = 2;
        cfg.hl_bins = 21;
        cfg
    }

    fn rand_vec(n: usize, rng: &mut SplitMix64, scale: f32) -> Vec<f32> {
        (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
    }

    struct BatchData {
        ent: Tensor<B, 3>,
        mask: Tensor<B, 2>,
        pairs: Tensor<B, 3, Int>,
        goal: Tensor<B, 2>,
        acts: Tensor<B, 3>,
        ai: Tensor<B, 2, Int>,
        ti: Tensor<B, 2, Int>,
        target_pol: Tensor<B, 2>,
        action_mask: Tensor<B, 2>,
        target_hl: Tensor<B, 2>,
        target_q: Tensor<B, 2>,
    }

    #[allow(clippy::too_many_arguments)]
    fn make_teacher_batch(
        cfg: &V4Config,
        teacher: &V4Model<B>,
        bs: usize,
        n_ent: usize,
        n_act: usize,
        seed: u64,
        noise_scale: f32,
        device: &NdArrayDevice,
    ) -> BatchData {
        let mut rng = SplitMix64::new(seed);
        let ent = Tensor::<B, 3>::from_data(
            TensorData::new(rand_vec(bs * n_ent * cfg.entity_dim, &mut rng, 0.9), [bs, n_ent, cfg.entity_dim]),
            device,
        );
        let mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * n_ent], [bs, n_ent]), device);
        let codes: Vec<i32> = (0..bs * n_ent * n_ent)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let pairs = Tensor::<B, 3, Int>::from_data(TensorData::new(codes, [bs, n_ent, n_ent]), device);
        let goal = Tensor::<B, 2>::from_data(
            TensorData::new(rand_vec(bs * cfg.goal_dim, &mut rng, 0.8), [bs, cfg.goal_dim]),
            device,
        );
        let acts = Tensor::<B, 3>::from_data(
            TensorData::new(rand_vec(bs * n_act * cfg.action_dim, &mut rng, 0.9), [bs, n_act, cfg.action_dim]),
            device,
        );
        let ai = Tensor::<B, 2, Int>::from_data(
            TensorData::new((0..bs * n_act).map(|k| (k % n_ent) as i32).collect::<Vec<_>>(), [bs, n_act]),
            device,
        );
        let ti = Tensor::<B, 2, Int>::from_data(
            TensorData::new((0..bs * n_act).map(|k| ((k + 2) % n_ent) as i32).collect::<Vec<_>>(), [bs, n_act]),
            device,
        );
        let action_mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * n_act], [bs, n_act]), device);

        let t_out = teacher.forward(
            ent.clone(),
            mask.clone(),
            pairs.clone(),
            Some(goal.clone()),
            acts.clone(),
            ai.clone(),
            ti.clone(),
        );
        let mut pol_v = t_out.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
        let mut hl_v = t_out.value.hl_logits.into_data().to_vec::<f32>().unwrap();
        let mut q_v = t_out.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap();
        if noise_scale > 0.0 {
            for x in &mut pol_v {
                *x += (rng.next_f32() * 2.0 - 1.0) * noise_scale;
            }
            for x in &mut hl_v {
                *x += (rng.next_f32() * 2.0 - 1.0) * noise_scale;
            }
            for x in &mut q_v {
                *x += (rng.next_f32() * 2.0 - 1.0) * noise_scale;
            }
        }
        BatchData {
            ent,
            mask,
            pairs,
            goal,
            acts,
            ai,
            ti,
            target_pol: Tensor::<B, 2>::from_data(TensorData::new(pol_v, [bs, n_act]), device),
            action_mask,
            target_hl: Tensor::<B, 2>::from_data(TensorData::new(hl_v, [bs, cfg.hl_bins]), device),
            target_q: Tensor::<B, 2>::from_data(TensorData::new(q_v, [bs, n_act]), device),
        }
    }

    fn compute_loss(model: &V4Model<B>, batch: &BatchData) -> Tensor<B, 1> {
        let out = model.forward(
            batch.ent.clone(),
            batch.mask.clone(),
            batch.pairs.clone(),
            Some(batch.goal.clone()),
            batch.acts.clone(),
            batch.ai.clone(),
            batch.ti.clone(),
        );
        let pol_kl = masked_t2_kl_loss(
            out.policy_q.policy_logits,
            batch.target_pol.clone(),
            batch.action_mask.clone(),
            1.5,
        );
        let val_mse = (out.value.hl_logits - batch.target_hl.clone()).powf_scalar(2.0).mean();
        let q_mse = (out.policy_q.sibling_q - batch.target_q.clone()).powf_scalar(2.0).mean();
        pol_kl + val_mse + q_mse
    }

    fn eval_loss_scalar(model: &V4Model<B>, batch: &BatchData) -> f64 {
        compute_loss(model, batch).into_data().to_vec::<f32>().unwrap()[0] as f64
    }

    fn seeded_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
    }

    #[derive(Clone, Copy)]
    enum Arm {
        AdamW,
        CautiousAdamW,
        CautiousAdamWCwd,
        MuonHybrid,
    }

    impl Arm {
        fn name(self) -> &'static str {
            match self {
                Arm::AdamW => "AdamW",
                Arm::CautiousAdamW => "C-AdamW",
                Arm::CautiousAdamWCwd => "C-AdamW+CWD",
                Arm::MuonHybrid => "MuonHybrid",
            }
        }
    }

    struct ArmRun {
        final_val_loss: f64,
        steps_to_target: Option<usize>,
        wall_ms: f64,
    }

    fn mean_std(vals: &[f64]) -> (f64, f64) {
        let n = vals.len().max(1) as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
        (mean, var.sqrt())
    }

    #[test]
    fn muon_polar_express_orthogonality_and_qkv_split() {
        let dev = Default::default();
        let mut rng = SplitMix64::new(0x44D0_AABB);

        // 1. 5-step Newton-Schulz orthogonalizes ill-conditioned 2D matrices accurately.
        for &(m, n) in &[(16usize, 16usize), (16, 32), (32, 16)] {
            let raw = rand_vec(m * n, &mut rng, 1.5);
            let g = Tensor::<Inner, 2>::from_data(TensorData::new(raw, [m, n]), &dev);
            let x = newton_schulz_5(g);
            assert_eq!(x.dims(), [m, n]);
            let gram = if m <= n {
                x.clone().matmul(x.transpose())
            } else {
                x.clone().transpose().matmul(x)
            };
            let r = m.min(n);
            let g_vec = gram.into_data().to_vec::<f32>().unwrap();
            let mut err_sq = 0.0f64;
            let mut off_diag_sq = 0.0f64;
            for i in 0..r {
                for j in 0..r {
                    let v = g_vec[i * r + j] as f64;
                    let target = if i == j { 1.0 } else { 0.0 };
                    let d = v - target;
                    err_sq += d * d;
                    if i != j {
                        off_diag_sq += v * v;
                    }
                }
            }
            let rel_err = (err_sq / r as f64).sqrt();
            let off_rms = (off_diag_sq / (r * (r - 1)) as f64).sqrt();
            // Quintic Muon NS-5 maps singular values into ~[0.68, 1.15] with near-zero off-diagonals.
            assert!(
                rel_err < 0.40 && off_rms < 0.08,
                "Newton-Schulz orthogonality failed for {m}x{n}: rel_err={rel_err:.4}, off_rms={off_rms:.4}"
            );
        }

        // 2. QKV 3-way split orthogonalizes each [d, d] slice independently (each chunk has X^T X ~= I).
        let d = 16usize;
        let qkv = Tensor::<Inner, 2>::from_data(
            TensorData::new(rand_vec(d * 3 * d, &mut rng, 1.0), [d, 3 * d]),
            &dev,
        );
        let qkv_split = orthogonalize_split_cols(qkv.clone(), 3);
        let qkv_joint = newton_schulz_5(qkv);
        for chunk in 0..3 {
            let sub = qkv_split.clone().slice([0..d, (chunk * d)..((chunk + 1) * d)]);
            let gram = sub.clone().matmul(sub.transpose());
            let gv = gram.into_data().to_vec::<f32>().unwrap();
            let diag_mean: f64 = (0..d).map(|i| gv[i * d + i] as f64).sum::<f64>() / d as f64;
            assert!(
                (0.70..=1.20).contains(&diag_mean),
                "QKV split chunk {chunk} diag mean={diag_mean:.4}"
            );
        }
        // Joint [d, 3d] has chunk Frobenius norm^2 ~= d/3 instead of d, confirming split is active!
        let joint_sub = qkv_joint.slice([0..d, 0..d]);
        let joint_norm_sq = joint_sub.square().sum().into_data().to_vec::<f32>().unwrap()[0] as f64;
        assert!(
            joint_norm_sq < (d as f64) * 0.65,
            "expected joint [d,3d] slice energy ~d/3, got {joint_norm_sq:.2}"
        );
    }

    #[test]
    fn wave44d_five_seed_matched_budget_optimizer_bakeoff() {
        let device = Default::default();
        let cfg = compact_v4_cfg();
        let param_count = cfg.param_count();

        let seeds: [u64; 5] = [101, 202, 303, 404, 505];
        let total_steps = 50usize;
        let eval_every = 2usize;
        let bs = 16usize;
        let n_ent = 6usize;
        let n_act = 6usize;
        let n_train_batches = 8usize;
        let base_lr = 4e-3f64;
        let sched = WsdLrSchedule::new(5, total_steps, 0.25, base_lr, base_lr * 0.1);

        let arms = [
            Arm::AdamW,
            Arm::CautiousAdamW,
            Arm::CautiousAdamWCwd,
            Arm::MuonHybrid,
        ];
        let mut results: Vec<Vec<ArmRun>> = (0..arms.len()).map(|_| Vec::new()).collect();

        for &seed in &seeds {
            // Identical teacher, training batches, val batch, and initial student weights per seed.
            let teacher_w = seeded_weights(param_count, seed ^ 0x7EAC_0001, 0.40);
            let teacher = V4Model::<B>::new(cfg, &device)
                .load_weights_from_flat(&teacher_w, &device)
                .expect("load teacher");
            let init_w = seeded_weights(param_count, seed ^ 0x570D_0002, 0.20);

            let train_batches: Vec<BatchData> = (0..n_train_batches)
                .map(|bi| {
                    make_teacher_batch(
                        &cfg,
                        &teacher,
                        bs,
                        n_ent,
                        n_act,
                        seed * 1000 + bi as u64,
                        0.10,
                        &device,
                    )
                })
                .collect();
            let val_batch =
                make_teacher_batch(&cfg, &teacher, 24, n_ent, n_act, seed * 1000 + 999, 0.0, &device);

            // Compute initial val loss and set target threshold = 20% of initial val loss.
            let probe = V4Model::<B>::new(cfg, &device)
                .load_weights_from_flat(&init_w, &device)
                .expect("load init");
            let init_val_loss = eval_loss_scalar(&probe, &val_batch);
            let target_val_loss = init_val_loss * 0.20;

            for (arm_i, &arm) in arms.iter().enumerate() {
                let mut model = V4Model::<B>::new(cfg, &device)
                    .load_weights_from_flat(&init_w, &device)
                    .expect("load init");

                let base_cfg = V4FusedAdamWConfig::new()
                    .with_beta1(0.9)
                    .with_beta2(0.999)
                    .with_eps(1e-8)
                    .with_weight_decay(1e-2)
                    .with_max_grad_norm(Some(1.0));

                enum OptState {
                    Adam(V4FusedAdamW<B>),
                    Muon(MuonHybrid),
                }
                let mut opt = match arm {
                    Arm::AdamW => OptState::Adam(base_cfg.init::<B>()),
                    Arm::CautiousAdamW => OptState::Adam(base_cfg.with_cautious(true).init::<B>()),
                    Arm::CautiousAdamWCwd => {
                        OptState::Adam(base_cfg.with_cautious(true).with_cautious_wd(true).init::<B>())
                    }
                    Arm::MuonHybrid => OptState::Muon(MuonHybrid::new(&model, base_cfg, 0.90)),
                };

                let mut steps_to_target = None;
                let mut train_secs = 0.0f64;
                for step in 0..total_steps {
                    let step_t0 = Instant::now();
                    let lr = sched.lr_at(step);
                    let batch = &train_batches[step % n_train_batches];
                    let loss = compute_loss(&model, batch);
                    let grads = loss.backward();
                    model = match &mut opt {
                        OptState::Adam(o) => o.step(lr, model, grads),
                        OptState::Muon(o) => o.step(lr, model, grads),
                    };
                    train_secs += step_t0.elapsed().as_secs_f64();
                    if steps_to_target.is_none()
                        && ((step + 1) % eval_every == 0 || step + 1 == total_steps)
                    {
                        let vl = eval_loss_scalar(&model, &val_batch);
                        if vl <= target_val_loss {
                            steps_to_target = Some(step + 1);
                        }
                    }
                }
                let wall_ms = train_secs * 1000.0;
                let final_val_loss = eval_loss_scalar(&model, &val_batch);
                assert!(
                    final_val_loss.is_finite() && final_val_loss < init_val_loss * 0.65,
                    "arm={} seed={seed} failed to converge: init={init_val_loss:.4} final={final_val_loss:.4}",
                    arm.name()
                );

                // Verify MuonHybrid actually partitioned 2D hidden params (8 matrices for 2 layers).
                if let OptState::Muon(ref mh) = opt {
                    assert_eq!(mh.muon_roles.len(), 8);
                }

                results[arm_i].push(ArmRun {
                    final_val_loss,
                    steps_to_target,
                    wall_ms,
                });
            }
        }

        // Report honest 5-seed paired statistics.
        println!("\n=== Wave 44D 5-Seed Matched-Budget Optimizer Bake-Off (V4Model 32x2, {param_count} params, {total_steps} steps, WSD 1-sqrt) ===");
        println!("| Arm           | Val Loss (mean ± std) | Steps-to-Target (mean ± std, n/5) | Wall ms (mean ± std) | Paired ΔLoss vs AdamW |");
        println!("|---------------|-----------------------|-----------------------------------|----------------------|-----------------------|");
        let base_losses: Vec<f64> = results[0].iter().map(|r| r.final_val_loss).collect();
        for (arm_i, &arm) in arms.iter().enumerate() {
            let losses: Vec<f64> = results[arm_i].iter().map(|r| r.final_val_loss).collect();
            let walls: Vec<f64> = results[arm_i].iter().map(|r| r.wall_ms).collect();
            let solved_steps: Vec<f64> = results[arm_i]
                .iter()
                .filter_map(|r| r.steps_to_target.map(|s| s as f64))
                .collect();
            let (lm, ls) = mean_std(&losses);
            let (wm, ws) = mean_std(&walls);
            let step_str = if solved_steps.is_empty() {
                "N/A (0/5)".to_string()
            } else {
                let (sm, ss) = mean_std(&solved_steps);
                format!("{sm:5.1} ± {ss:4.1} ({}/5)", solved_steps.len())
            };
            let deltas: Vec<f64> = losses
                .iter()
                .zip(base_losses.iter())
                .map(|(a, b)| a - b)
                .collect();
            let (dm, ds) = mean_std(&deltas);
            let delta_str = if arm_i == 0 {
                "baseline".to_string()
            } else {
                format!("{dm:+.4} ± {ds:.4}")
            };
            println!(
                "| {:13} | {:8.4} ± {:8.4}   | {:33} | {:8.1} ± {:8.1}  | {:21} |",
                arm.name(),
                lm,
                ls,
                step_str,
                wm,
                ws,
                delta_str
            );
        }
    }
}

#[cfg(not(feature = "burn-ndarray"))]
#[test]
fn wave44d_bakeoff_requires_burn_ndarray_feature() {
    // Non-Burn workspace gate smoke check: verify WSD + PowerEmaBank + DAPO compile & run cleanly.
    let sched = cortex_train::WsdLrSchedule::new(10, 100, 0.2, 1e-3, 1e-4);
    assert!((sched.lr_at(9) - 1e-3).abs() < 1e-12);
    let mut bank = cortex_train::PowerEmaBank::default_bank(4);
    bank.update(&[1.0, 2.0, 3.0, 4.0]);
    let mut out = Vec::new();
    bank.synthesize_into(0.08, &mut out).unwrap();
    assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
}
