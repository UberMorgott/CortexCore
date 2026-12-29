//! Post-training structured SwiGLU FFN channel compaction and masking for PPNN v4 models.
//!
//! Operates directly on canonical flat `f32` `V4WeightLayout` buffers with zero Burn dependency.
//! Compacted weights produce a standard `V4Config` with smaller `d_ff` (multiple of 16 >= 16)
//! that round-trips unchanged through `CpuV4Net`, `CpuV4VnniNet`, `.cbin` v4/v5 (`W8`/`W4Group32`),
//! and Burn `V4Model::load_weights_from_flat`.

use crate::config::LinearSlice;
use crate::v4_config::{MatrixSlice, V4Config, V4WeightLayout, VecSlice};

fn validate_keep_per_layer(
    cfg: &V4Config,
    flat_weights: &[f32],
    keep_per_layer: &[Vec<usize>],
) -> Result<usize, String> {
    cfg.validate()?;
    let layout = cfg.layout();
    if flat_weights.len() != layout.total_params {
        return Err(format!(
            "flat_weights len ({}) != expected V4WeightLayout::total_params ({})",
            flat_weights.len(),
            layout.total_params
        ));
    }
    if keep_per_layer.len() != cfg.n_layers {
        return Err(format!(
            "keep_per_layer len ({}) != cfg.n_layers ({})",
            keep_per_layer.len(),
            cfg.n_layers
        ));
    }

    let target_d_ff = keep_per_layer[0].len();
    if target_d_ff < 16 || !target_d_ff.is_multiple_of(16) || target_d_ff > cfg.d_ff {
        return Err(format!(
            "target_d_ff ({target_d_ff}) must be a multiple of 16 in 16..={}",
            cfg.d_ff
        ));
    }

    for (layer_idx, keep) in keep_per_layer.iter().enumerate() {
        if keep.len() != target_d_ff {
            return Err(format!(
                "layer {layer_idx}: keep len ({}) != layer 0 len ({target_d_ff}); all layers must share uniform d_ff",
                keep.len()
            ));
        }
        let mut prev: Option<usize> = None;
        for &ch in keep {
            if ch >= cfg.d_ff {
                return Err(format!(
                    "layer {layer_idx}: channel index {ch} >= cfg.d_ff ({})",
                    cfg.d_ff
                ));
            }
            if let Some(p) = prev
                && ch <= p
            {
                return Err(format!(
                    "layer {layer_idx}: keep indices must be strictly ascending and unique (saw {ch} after {p})"
                ));
            }
            prev = Some(ch);
        }
    }

    Ok(target_d_ff)
}

#[inline]
fn copy_mat(src: &[f32], dst: &mut [f32], old: MatrixSlice, new: MatrixSlice) {
    debug_assert_eq!(old.d_in, new.d_in);
    debug_assert_eq!(old.d_out, new.d_out);
    let len = old.d_in * old.d_out;
    dst[new.w_off..new.w_off + len].copy_from_slice(&src[old.w_off..old.w_off + len]);
}

#[inline]
fn copy_lin(src: &[f32], dst: &mut [f32], old: LinearSlice, new: LinearSlice) {
    debug_assert_eq!(old.d_in, new.d_in);
    debug_assert_eq!(old.d_out, new.d_out);
    let w_len = old.d_in * old.d_out;
    dst[new.w_off..new.w_off + w_len].copy_from_slice(&src[old.w_off..old.w_off + w_len]);
    dst[new.b_off..new.b_off + old.d_out].copy_from_slice(&src[old.b_off..old.b_off + old.d_out]);
}

#[inline]
fn copy_vec(src: &[f32], dst: &mut [f32], old: VecSlice, new: VecSlice) {
    debug_assert_eq!(old.len, new.len);
    dst[new.off..new.off + old.len].copy_from_slice(&src[old.off..old.off + old.len]);
}

/// Structurally compacts per-layer SwiGLU FFN channels (`gate_up` columns and `down` rows)
/// from `cfg.d_ff` down to uniform `M = keep_per_layer[0].len()` (`16 <= M <= cfg.d_ff`, `M % 16 == 0`).
///
/// Every non-FFN parameter is copied byte-for-byte into the rebuilt `V4WeightLayout`.
pub fn compact_v4_ffn_weights(
    cfg: &V4Config,
    flat_weights: &[f32],
    keep_per_layer: &[Vec<usize>],
) -> Result<(V4Config, Vec<f32>), String> {
    let new_d_ff = validate_keep_per_layer(cfg, flat_weights, keep_per_layer)?;
    let mut new_cfg = *cfg;
    new_cfg.d_ff = new_d_ff;
    new_cfg.validate()?;

    let old_layout = V4WeightLayout::compute(*cfg);
    let new_layout = V4WeightLayout::compute(new_cfg);
    let mut out = vec![0.0f32; new_layout.total_params];

    copy_mat(flat_weights, &mut out, old_layout.enc_proj, new_layout.enc_proj);
    if let (Some(old_fl), Some(new_fl)) = (old_layout.film_proj, new_layout.film_proj) {
        copy_lin(flat_weights, &mut out, old_fl, new_fl);
    }
    copy_vec(flat_weights, &mut out, old_layout.pair_table, new_layout.pair_table);

    let d_model = cfg.d_model;
    let old_d_ff = cfg.d_ff;
    let old_gu_cols = 2 * old_d_ff;
    let new_gu_cols = 2 * new_d_ff;

    for ((old_l, new_l), keep) in old_layout
        .layers
        .iter()
        .zip(new_layout.layers.iter())
        .zip(keep_per_layer.iter())
    {
        copy_vec(flat_weights, &mut out, old_l.norm1, new_l.norm1);
        copy_mat(flat_weights, &mut out, old_l.qkv, new_l.qkv);
        copy_mat(flat_weights, &mut out, old_l.o_proj, new_l.o_proj);
        copy_vec(flat_weights, &mut out, old_l.norm2, new_l.norm2);

        // gate_up: [d_model, 2 * d_ff] — channel j is col j (gate) and col d_ff + j (up).
        let old_gu = &flat_weights[old_l.gate_up.w_off..old_l.gate_up.w_off + d_model * old_gu_cols];
        let new_gu = &mut out[new_l.gate_up.w_off..new_l.gate_up.w_off + d_model * new_gu_cols];
        for (src_row, dst_row) in old_gu
            .chunks_exact(old_gu_cols)
            .zip(new_gu.chunks_exact_mut(new_gu_cols))
        {
            let (dst_gate, dst_up) = dst_row.split_at_mut(new_d_ff);
            for (dst_j, &src_j) in keep.iter().enumerate() {
                dst_gate[dst_j] = src_row[src_j];
                dst_up[dst_j] = src_row[old_d_ff + src_j];
            }
        }

        // down: [d_ff, d_model] — channel j is row j.
        let old_dn = &flat_weights[old_l.down.w_off..old_l.down.w_off + old_d_ff * d_model];
        let new_dn = &mut out[new_l.down.w_off..new_l.down.w_off + new_d_ff * d_model];
        for (dst_row, &src_j) in new_dn.chunks_exact_mut(d_model).zip(keep.iter()) {
            let src_start = src_j * d_model;
            dst_row.copy_from_slice(&old_dn[src_start..src_start + d_model]);
        }
    }

    copy_vec(flat_weights, &mut out, old_layout.final_norm, new_layout.final_norm);
    copy_lin(flat_weights, &mut out, old_layout.val_fc1, new_layout.val_fc1);
    copy_lin(flat_weights, &mut out, old_layout.val_fc2, new_layout.val_fc2);
    copy_lin(flat_weights, &mut out, old_layout.act_proj, new_layout.act_proj);
    copy_mat(flat_weights, &mut out, old_layout.actor_proj, new_layout.actor_proj);
    copy_mat(flat_weights, &mut out, old_layout.target_proj, new_layout.target_proj);
    copy_mat(flat_weights, &mut out, old_layout.pol_k, new_layout.pol_k);
    copy_mat(flat_weights, &mut out, old_layout.pol_v, new_layout.pol_v);
    copy_lin(flat_weights, &mut out, old_layout.pol_o, new_layout.pol_o);
    copy_lin(flat_weights, &mut out, old_layout.pol_fc1, new_layout.pol_fc1);
    copy_lin(flat_weights, &mut out, old_layout.pol_fc2, new_layout.pol_fc2);

    if let (Some(old_ptd), Some(new_ptd)) = (old_layout.pair_table_dyn, new_layout.pair_table_dyn) {
        copy_vec(flat_weights, &mut out, old_ptd, new_ptd);
    }
    for (&old_sg, &new_sg) in old_layout
        .smolgen_projs
        .iter()
        .zip(new_layout.smolgen_projs.iter())
    {
        copy_lin(flat_weights, &mut out, old_sg, new_sg);
    }

    Ok((new_cfg, out))
}

/// Zeros pruned SwiGLU FFN channels in-place within the original `cfg.d_ff` weight layout.
///
/// Because `silu(0) == 0`, evaluating a masked model is mathematically identical to evaluating
/// the corresponding [`compact_v4_ffn_weights`] model (up to FP32 summation order).
pub fn mask_v4_ffn_weights(
    cfg: &V4Config,
    flat_weights: &[f32],
    keep_per_layer: &[Vec<usize>],
) -> Result<Vec<f32>, String> {
    let _ = validate_keep_per_layer(cfg, flat_weights, keep_per_layer)?;
    let layout = V4WeightLayout::compute(*cfg);
    let mut out = flat_weights.to_vec();

    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let gu_cols = 2 * d_ff;
    let mut keep_mask = vec![false; d_ff];

    for (layer, keep) in layout.layers.iter().zip(keep_per_layer.iter()) {
        keep_mask.fill(false);
        for &ch in keep {
            keep_mask[ch] = true;
        }

        let gu = &mut out[layer.gate_up.w_off..layer.gate_up.w_off + d_model * gu_cols];
        for row in gu.chunks_exact_mut(gu_cols) {
            let (gate_row, up_row) = row.split_at_mut(d_ff);
            for (j, &kept) in keep_mask.iter().enumerate() {
                if !kept {
                    gate_row[j] = 0.0;
                    up_row[j] = 0.0;
                }
            }
        }

        let dn = &mut out[layer.down.w_off..layer.down.w_off + d_ff * d_model];
        for (row, &kept) in dn.chunks_exact_mut(d_model).zip(keep_mask.iter()) {
            if !kept {
                row.fill(0.0);
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v4_config::{CbinFormat, PairBiasSpec};
    use crate::v4_cpu::{CpuV4BatchScratch, CpuV4Net, CpuV4Scratch, V4StateRef};
    use crate::v4_vnni::{CpuV4VnniNet, CpuV4VnniScratch, load_cbin_v5_vnni};
    use cortex_env::SplitMix64;

    fn make_active_net(cfg: V4Config, seed: u64) -> CpuV4Net {
        let base = CpuV4Net::deterministic_init(cfg, seed).expect("init");
        let mut w = base.weights().to_vec();
        let layout = cfg.layout();
        let mut rng = SplitMix64::new(seed ^ 0x5A17_F11A);
        if let Some(fl) = layout.film_proj {
            for v in &mut w[fl.w_off..fl.w_off + fl.d_in * fl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.08;
            }
            for v in &mut w[fl.b_off..fl.b_off + fl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.04;
            }
        }
        if let Some(ptd) = layout.pair_table_dyn {
            for v in &mut w[ptd.off..ptd.off + ptd.len] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.15;
            }
        }
        for sg in &layout.smolgen_projs {
            for v in &mut w[sg.w_off..sg.w_off + sg.d_in * sg.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.10;
            }
            for v in &mut w[sg.b_off..sg.b_off + sg.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
            }
        }
        CpuV4Net::from_weights(cfg, w).expect("from_weights")
    }

    #[allow(clippy::type_complexity)]
    fn make_inputs(
        cfg: &V4Config,
        n_ent: usize,
        n_act: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<i16>, Vec<i16>) {
        let mut rng = SplitMix64::new(seed);
        let entities: Vec<f32> = (0..n_ent * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n_ent];
        if n_ent >= 4 {
            mask[n_ent - 1] = 0.0;
        }
        let mut pair_codes = Vec::with_capacity(n_ent * n_ent);
        for i in 0..n_ent {
            for j in 0..n_ent {
                pair_codes.push(PairBiasSpec::pack_pair_code(
                    ((i * 5 + j * 3) % 16) as u8,
                    ((i + j) % 2) as u8,
                    ((i * 2 + j) % 2) as u8,
                    ((i ^ j) % 2) as u8,
                    ((i + 2 * j) % 9) as u8,
                    if i == j || i == 0 || j == 0 { 1 } else { 0 },
                ));
            }
        }
        let goal: Vec<f32> = (0..cfg.goal_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actions: Vec<f32> = (0..n_act * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let valid_n = n_ent.saturating_sub(1).max(1);
        let actor_idx: Vec<i16> = (0..n_act)
            .map(|a| if a % 4 == 0 { -1 } else { (a % valid_n) as i16 })
            .collect();
        let target_idx: Vec<i16> = (0..n_act)
            .map(|a| if a % 3 == 0 { -1 } else { ((a * 2 + 1) % valid_n) as i16 })
            .collect();
        (entities, mask, pair_codes, goal, actions, actor_idx, target_idx)
    }

    #[test]
    fn compact_identity_m_equals_f_is_bit_exact() {
        for &(has_smolgen, goal_dim) in &[(false, 16usize), (true, 0usize)] {
            let mut cfg = V4Config::student_96x2().with_smolgen(has_smolgen);
            cfg.goal_dim = goal_dim;
            cfg.schema_hash = 0x1234_5678_9ABC_DEF0;
            let net = make_active_net(cfg, 42 + goal_dim as u64);
            let keep: Vec<Vec<usize>> = (0..cfg.n_layers)
                .map(|_| (0..cfg.d_ff).collect())
                .collect();

            let (new_cfg, compacted) =
                compact_v4_ffn_weights(&cfg, net.weights(), &keep).expect("compact identity");
            let masked =
                mask_v4_ffn_weights(&cfg, net.weights(), &keep).expect("mask identity");

            assert_eq!(new_cfg, cfg);
            assert_eq!(compacted, net.weights());
            assert_eq!(masked, net.weights());
        }
    }

    #[test]
    fn compact_matches_masked_fp32_static_smolgen_film_and_eval_batch() {
        let configs = [
            (false, 16usize),
            (false, 0usize),
            (true, 16usize),
            (true, 0usize),
        ];

        for (case_idx, &(has_smolgen, goal_dim)) in configs.iter().enumerate() {
            let mut cfg = V4Config::for_domain(24, 16, goal_dim, 32, 64, 3, 2, 128, 32)
                .with_smolgen(has_smolgen);
            cfg.aux_probs = 3;
            cfg.aux_scalars = 2;
            cfg.schema_hash = 0xBEEF_0000 + case_idx as u64;

            let net = make_active_net(cfg, 100 + case_idx as u64);
            // Distinct non-contiguous 64-channel subsets per layer (from 128 -> 64).
            let keep_per_layer: Vec<Vec<usize>> = vec![
                (0..64).map(|i| i * 2).collect(),
                (0..64).map(|i| i * 2 + 1).collect(),
                (0..32).chain(64..96).collect(),
            ];

            let (new_cfg, compacted) =
                compact_v4_ffn_weights(&cfg, net.weights(), &keep_per_layer).expect("compact");
            let masked =
                mask_v4_ffn_weights(&cfg, net.weights(), &keep_per_layer).expect("mask");

            assert_eq!(new_cfg.d_ff, 64);
            assert_eq!(new_cfg.schema_hash, cfg.schema_hash);
            assert_eq!(new_cfg.has_smolgen, cfg.has_smolgen);
            assert_eq!(new_cfg.goal_dim, cfg.goal_dim);

            let net_compact = CpuV4Net::from_weights(new_cfg, compacted).expect("compact net");
            let net_masked = CpuV4Net::from_weights(cfg, masked).expect("masked net");

            let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_inputs(&cfg, 12, 10, 777 + case_idx as u64);
            let mut sc_c = CpuV4Scratch::for_config(&new_cfg, 12, 10, 2);
            let mut sc_m = CpuV4Scratch::for_config(&cfg, 12, 10, 2);

            net_compact.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_c);
            net_masked.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_m);
            let vc = net_compact.forward_value(&mut sc_c);
            let vm = net_masked.forward_value(&mut sc_m);
            let mut max_diff = (vc.value_unit - vm.value_unit).abs();
            for (&a, &b) in sc_c.hl_logits().iter().zip(sc_m.hl_logits().iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            let (pc, qc) = net_compact.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc_c);
            let (pm, qm) = net_masked.forward_policy_q(&acts, &a_idx, &t_idx, &mut sc_m);
            for (&a, &b) in pc.iter().zip(pm.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            for (&a, &b) in qc.iter().zip(qm.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff < 1e-5,
                "case {case_idx} (smolgen={has_smolgen}, goal={goal_dim}) single max_diff={max_diff}"
            );

            // Multi-state mixed-N eval_batch parity.
            let in1 = make_inputs(&cfg, 7, 4, 801 + case_idx as u64);
            let in2 = make_inputs(&cfg, 15, 4, 802 + case_idx as u64);
            let in3 = make_inputs(&cfg, 9, 4, 803 + case_idx as u64);
            let refs = [
                V4StateRef {
                    entities_flat: &in1.0,
                    entity_mask: &in1.1,
                    pair_codes: &in1.2,
                    goal: &in1.3,
                },
                V4StateRef {
                    entities_flat: &in2.0,
                    entity_mask: &in2.1,
                    pair_codes: &in2.2,
                    goal: &in2.3,
                },
                V4StateRef {
                    entities_flat: &in3.0,
                    entity_mask: &in3.1,
                    pair_codes: &in3.2,
                    goal: &in3.3,
                },
            ];
            let mut bsc_c = CpuV4BatchScratch::for_net(&net_compact, 4, 16);
            let mut bsc_m = CpuV4BatchScratch::for_net(&net_masked, 4, 16);
            let zero_val = crate::v4_cpu::CpuV4Value {
                value_unit: 0.0,
                aux_probs: [0.0; crate::v4_config::MAX_V4_AUX_PROBS],
                aux_probs_len: 0,
                aux_scalars: [0.0; crate::v4_config::MAX_V4_AUX_SCALARS],
                aux_scalars_len: 0,
            };
            let mut out_c = [zero_val; 3];
            let mut out_m = [zero_val; 3];
            net_compact.eval_batch(&refs, &mut bsc_c, &mut out_c);
            net_masked.eval_batch(&refs, &mut bsc_m, &mut out_m);
            for (s, (a, b)) in out_c.iter().zip(out_m.iter()).enumerate() {
                let d = (a.value_unit - b.value_unit).abs();
                assert!(
                    d < 1e-5,
                    "case {case_idx} batch state {s} value diff={d}"
                );
            }
        }
    }

    #[test]
    fn compact_roundtrips_vnni_and_cbin_v4_v5_w8_w4g32() {
        for &has_smolgen in &[false, true] {
            let mut cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            cfg.schema_hash = if has_smolgen { 0xCAFE_0002 } else { 0xCAFE_0001 };
            let net = make_active_net(cfg, 2025 + has_smolgen as u64);
            let keep: Vec<Vec<usize>> = (0..cfg.n_layers)
                .map(|l| (0..384).map(|i| (i + l * 32) % 512).collect::<Vec<_>>())
                .map(|mut v| {
                    v.sort_unstable();
                    v
                })
                .collect();

            let (new_cfg, compacted) =
                compact_v4_ffn_weights(&cfg, net.weights(), &keep).expect("compact 512->384");
            assert_eq!(new_cfg.d_ff, 384);

            let fp32 = CpuV4Net::from_weights(new_cfg, compacted).expect("from_weights");
            let vnni = CpuV4VnniNet::from_cpu_v4(fp32.clone());

            let tag = if has_smolgen { "smol" } else { "stat" };
            let p_v4 = std::env::temp_dir().join(format!("cortex_wave25a_{tag}_v4.cbin"));
            let p_w8 = std::env::temp_dir().join(format!("cortex_wave25a_{tag}_w8.cbin"));
            let p_w4 = std::env::temp_dir().join(format!("cortex_wave25a_{tag}_w4.cbin"));

            fp32.save_cbin_v4(&p_v4).expect("save v4");
            let fp32_re = CpuV4Net::load_cbin_v4(&p_v4, Some(cfg.schema_hash)).expect("load v4");
            assert_eq!(fp32_re.config(), &new_cfg);
            assert_eq!(fp32_re.weights(), fp32.weights());

            fp32.save_cbin_v5_compressed(&p_w8, CbinFormat::W8)
                .expect("save v5 w8");
            let vnni_w8 = load_cbin_v5_vnni(&p_w8, Some(cfg.schema_hash)).expect("load v5 w8");
            assert_eq!(vnni_w8.config(), &new_cfg);

            fp32.save_cbin_v5_compressed(&p_w4, CbinFormat::W4Group32)
                .expect("save v5 w4");
            let vnni_w4 = load_cbin_v5_vnni(&p_w4, Some(cfg.schema_hash)).expect("load v5 w4");
            assert_eq!(vnni_w4.config(), &new_cfg);

            let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_inputs(&new_cfg, 16, 12, 999);
            let mut sv1 = CpuV4VnniScratch::for_config(&new_cfg, 16, 12, 2);
            let mut sv2 = CpuV4VnniScratch::for_config(&new_cfg, 16, 12, 2);
            let mut sv4 = CpuV4VnniScratch::for_config(&new_cfg, 16, 12, 2);

            vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sv1);
            let val1 = vnni.forward_value(&mut sv1);
            let (pol1, q1) = vnni.forward_policy_q(&acts, &a_idx, &t_idx, &mut sv1);

            vnni_w8.forward_trunk(&ent, &mask, &pairs, &goal, &mut sv2);
            let val2 = vnni_w8.forward_value(&mut sv2);
            let (pol2, q2) = vnni_w8.forward_policy_q(&acts, &a_idx, &t_idx, &mut sv2);

            assert_eq!(val1.value_unit.to_bits(), val2.value_unit.to_bits());
            assert_eq!(pol1, pol2);
            assert_eq!(q1, q2);

            vnni_w4.forward_trunk(&ent, &mask, &pairs, &goal, &mut sv4);
            let val4 = vnni_w4.forward_value(&mut sv4);
            let (pol4, q4) = vnni_w4.forward_policy_q(&acts, &a_idx, &t_idx, &mut sv4);
            assert!(val4.value_unit.is_finite());
            assert!(pol4.iter().all(|x| x.is_finite()));
            assert!(q4.iter().all(|x| x.is_finite()));

            let _ = std::fs::remove_file(&p_v4);
            let _ = std::fs::remove_file(&p_w8);
            let _ = std::fs::remove_file(&p_w4);
        }
    }

    #[test]
    fn compact_and_mask_reject_invalid_inputs() {
        let cfg = V4Config::for_domain(16, 8, 4, 32, 32, 2, 2, 64, 16);
        let w = vec![0.0f32; cfg.param_count()];

        // M == 0
        assert!(compact_v4_ffn_weights(&cfg, &w, &[vec![], vec![]]).is_err());
        // M % 16 != 0
        assert!(compact_v4_ffn_weights(&cfg, &w, &[
            (0..24).collect(),
            (0..24).collect(),
        ]).is_err());
        // M > F
        assert!(compact_v4_ffn_weights(&cfg, &w, &[
            (0..80).collect(),
            (0..80).collect(),
        ]).is_err());
        // Mismatched layer widths
        assert!(compact_v4_ffn_weights(&cfg, &w, &[
            (0..32).collect(),
            (0..16).collect(),
        ]).is_err());
        // Wrong layer count
        assert!(compact_v4_ffn_weights(&cfg, &w, &[(0..32).collect()]).is_err());
        // Unsorted
        let mut unsorted: Vec<usize> = (0..32).collect();
        unsorted.swap(3, 4);
        assert!(compact_v4_ffn_weights(&cfg, &w, &[unsorted.clone(), (0..32).collect()]).is_err());
        assert!(mask_v4_ffn_weights(&cfg, &w, &[unsorted, (0..32).collect()]).is_err());
        // Duplicate
        let mut dup: Vec<usize> = (0..32).collect();
        dup[5] = 4;
        assert!(compact_v4_ffn_weights(&cfg, &w, &[dup, (0..32).collect()]).is_err());
        // Out of range
        let mut oob: Vec<usize> = (0..32).collect();
        oob[31] = 64;
        assert!(compact_v4_ffn_weights(&cfg, &w, &[oob, (0..32).collect()]).is_err());
        // Wrong flat len
        assert!(compact_v4_ffn_weights(&cfg, &w[..w.len() - 1], &[
            (0..32).collect(),
            (0..32).collect(),
        ]).is_err());
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn compact_roundtrips_burn_v4_model() {
        use crate::v4_burn::V4Model;
        use burn_core::tensor::{Int, Tensor, TensorData};
        use burn_ndarray::NdArray;

        type B = NdArray<f32>;
        let device = Default::default();
        let cfg = V4Config::for_domain(16, 8, 4, 32, 32, 2, 2, 64, 16).with_smolgen(true);
        let net = make_active_net(cfg, 404);
        let keep = vec![
            (0..32).map(|i| i * 2).collect::<Vec<_>>(),
            (0..32).map(|i| i * 2 + 1).collect::<Vec<_>>(),
        ];
        let (new_cfg, compacted) =
            compact_v4_ffn_weights(&cfg, net.weights(), &keep).expect("compact");
        let masked = mask_v4_ffn_weights(&cfg, net.weights(), &keep).expect("mask");

        let m_compact = V4Model::<B>::new(new_cfg, &device)
            .load_weights_from_flat(&compacted, &device)
            .expect("load compact");
        let m_masked = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(&masked, &device)
            .expect("load masked");

        let (ent, mask, pairs, goal, acts, a_idx, t_idx) = make_inputs(&cfg, 6, 4, 505);
        let ent_t = Tensor::<B, 3>::from_data(TensorData::new(ent, [1, 6, cfg.entity_dim]), &device);
        let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask, [1, 6]), &device);
        let pairs_t = Tensor::<B, 3, Int>::from_data(
            TensorData::new(pairs.into_iter().map(|c| c as i64).collect::<Vec<_>>(), [1, 6, 6]),
            &device,
        );
        let goal_t = Tensor::<B, 2>::from_data(TensorData::new(goal, [1, cfg.goal_dim]), &device);
        let acts_t = Tensor::<B, 3>::from_data(TensorData::new(acts, [1, 4, cfg.action_dim]), &device);
        let a_t = Tensor::<B, 2, Int>::from_data(
            TensorData::new(a_idx.into_iter().map(|i| i as i64).collect::<Vec<_>>(), [1, 4]),
            &device,
        );
        let t_t = Tensor::<B, 2, Int>::from_data(
            TensorData::new(t_idx.into_iter().map(|i| i as i64).collect::<Vec<_>>(), [1, 4]),
            &device,
        );

        let oc = m_compact.forward(
            ent_t.clone(),
            mask_t.clone(),
            pairs_t.clone(),
            Some(goal_t.clone()),
            acts_t.clone(),
            a_t.clone(),
            t_t.clone(),
        );
        let om = m_masked.forward(ent_t, mask_t, pairs_t, Some(goal_t), acts_t, a_t, t_t);

        let diff_max = |a: Vec<f32>, b: Vec<f32>| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let d_hl = diff_max(
            oc.value.hl_logits.into_data().to_vec().unwrap(),
            om.value.hl_logits.into_data().to_vec().unwrap(),
        );
        let d_pol = diff_max(
            oc.policy_q.policy_logits.into_data().to_vec().unwrap(),
            om.policy_q.policy_logits.into_data().to_vec().unwrap(),
        );
        let d_q = diff_max(
            oc.policy_q.sibling_q.into_data().to_vec().unwrap(),
            om.policy_q.sibling_q.into_data().to_vec().unwrap(),
        );
        assert!(d_hl < 1e-5 && d_pol < 1e-5 && d_q < 1e-5, "burn diffs: hl={d_hl} pol={d_pol} q={d_q}");
    }
}
