//! Thin, domain-agnostic C-ABI for loading `.cbin` (or legacy `PPNN v3`) models and running
//! zero-allocation SIMD inference over flat encoded entity/action/goal tensors.

use std::ffi::{CStr, c_char};
use std::fs::File;
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use crate::config::CBIN_MAGIC;
use crate::cpu_net::{CpuNet, CpuScratch};
use crate::legacy::{PPNN_MAGIC, import_legacy_ppnn_v3};

pub const CORTEX_NN_OK: i32 = 0;
pub const CORTEX_NN_ERR_NULL: i32 = -1;
pub const CORTEX_NN_ERR_IO: i32 = -2;
pub const CORTEX_NN_ERR_ARGS: i32 = -3;
pub const CORTEX_NN_ERR_SCHEMA: i32 = -4;
pub const CORTEX_NN_ERR_PANIC: i32 = -5;

struct FfiScratch {
    scratch: CpuScratch,
    mask_buf: Vec<f32>,
}

/// Opaque C-ABI handle owning a `CpuNet` and reusable `CpuScratch` + mask buffer protected by a `Mutex`.
pub struct CortexNnHandle {
    net: CpuNet,
    state: Mutex<FfiScratch>,
}

/// Initializes an opaque `CortexNnHandle` from a `.cbin` (v1/v2) or legacy `PPNN v3` file path.
///
/// - `model_path`: NUL-terminated UTF-8 file path.
/// - `expected_schema_hash`: expected `feature_schema_hash` when `enforce_schema_hash != 0`.
/// - `enforce_schema_hash`: non-zero to strictly reject schema hash mismatches.
/// - `out_handle`: receives newly allocated opaque handle on `CORTEX_NN_OK`; caller must free with `cortex_nn_free`.
///
/// # Safety
/// `model_path` must be a valid NUL-terminated C string and `out_handle` a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_nn_init(
    model_path: *const c_char,
    expected_schema_hash: u64,
    enforce_schema_hash: u8,
    out_handle: *mut *mut CortexNnHandle,
) -> i32 {
    if model_path.is_null() || out_handle.is_null() {
        return CORTEX_NN_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let c_str = unsafe { CStr::from_ptr(model_path) };
        let Ok(path_str) = c_str.to_str() else {
            return CORTEX_NN_ERR_ARGS;
        };

        let mut magic = [0u8; 4];
        let Ok(mut f) = File::open(path_str) else {
            return CORTEX_NN_ERR_IO;
        };
        if f.read_exact(&mut magic).is_err() {
            return CORTEX_NN_ERR_IO;
        }
        drop(f);

        let expected = (enforce_schema_hash != 0).then_some(expected_schema_hash);
        let net = if magic == CBIN_MAGIC {
            match CpuNet::load_cbin(path_str, expected) {
                Ok(n) => n,
                Err(e) => {
                    let msg = e.to_string();
                    return if msg.contains("schema_hash mismatch") {
                        CORTEX_NN_ERR_SCHEMA
                    } else {
                        CORTEX_NN_ERR_IO
                    };
                }
            }
        } else if magic == PPNN_MAGIC {
            match import_legacy_ppnn_v3(path_str) {
                Ok(n) => {
                    if let Some(exp) = expected
                        && n.config().schema_hash != exp
                    {
                        return CORTEX_NN_ERR_SCHEMA;
                    }
                    n
                }
                Err(_) => return CORTEX_NN_ERR_IO,
            }
        } else {
            return CORTEX_NN_ERR_IO;
        };

        let scratch = CpuScratch::for_config(net.config(), 64);
        let boxed = Box::new(CortexNnHandle {
            net,
            state: Mutex::new(FfiScratch {
                scratch,
                mask_buf: vec![1.0f32; 64],
            }),
        });
        unsafe {
            *out_handle = Box::into_raw(boxed);
        }
        CORTEX_NN_OK
    }));
    res.unwrap_or(CORTEX_NN_ERR_PANIC)
}

/// Evaluates flat encoded tensors (`entities`, `entity_mask`, `goal`, optional `actions`) through `handle`.
///
/// - `entities`: `[num_entities * entity_dim]` row-major `f32` buffer (`num_entities >= 1`).
/// - `entity_mask`: optional `[num_entities]` `f32` mask (pass null for all-ones mask).
/// - `goal`: `[goal_len]` `f32` buffer (may be null only when `goal_dim == 0`).
/// - `actions`: optional `[num_actions * action_dim]` buffer when `num_actions > 0`.
/// - `out_value`: receives decoded HL-Gauss scalar value in `[-1.0, 1.0]` (non-null).
/// - `out_aux`: optional buffer of length `aux_cap` receiving up to `min(aux_cap, num_aux_heads)` sigmoid aux values.
/// - `out_priors`: buffer of length `num_actions` receiving raw action prior logits (required when `num_actions > 0`).
///
/// # Safety
/// All non-null pointers must reference valid readable/writable buffers of the declared lengths.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cortex_nn_eval_tensors(
    handle: *mut CortexNnHandle,
    entities: *const f32,
    entity_mask: *const f32,
    num_entities: usize,
    goal: *const f32,
    goal_len: usize,
    actions: *const f32,
    num_actions: usize,
    out_value: *mut f32,
    out_aux: *mut f32,
    aux_cap: usize,
    out_priors: *mut f32,
) -> i32 {
    if handle.is_null() || entities.is_null() || out_value.is_null() {
        return CORTEX_NN_ERR_NULL;
    }
    if num_entities == 0 {
        return CORTEX_NN_ERR_ARGS;
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        const MAX_F32_SLICE_LEN: usize = (isize::MAX as usize) / core::mem::size_of::<f32>();

        let h = unsafe { &*handle };
        let cfg = h.net.config();
        if goal_len != cfg.goal_dim {
            return CORTEX_NN_ERR_ARGS;
        }
        if cfg.goal_dim > 0 && goal.is_null() {
            return CORTEX_NN_ERR_NULL;
        }
        if num_actions > 0 && (actions.is_null() || out_priors.is_null()) {
            return CORTEX_NN_ERR_NULL;
        }

        let Some(ent_len) = num_entities.checked_mul(cfg.entity_dim) else {
            return CORTEX_NN_ERR_ARGS;
        };
        if num_entities > MAX_F32_SLICE_LEN
            || ent_len > MAX_F32_SLICE_LEN
            || cfg.goal_dim > MAX_F32_SLICE_LEN
        {
            return CORTEX_NN_ERR_ARGS;
        }
        let act_len = if num_actions > 0 {
            let Some(len) = num_actions.checked_mul(cfg.action_dim) else {
                return CORTEX_NN_ERR_ARGS;
            };
            if num_actions > MAX_F32_SLICE_LEN || len > MAX_F32_SLICE_LEN {
                return CORTEX_NN_ERR_ARGS;
            }
            len
        } else {
            0
        };

        let ent_slice = unsafe { core::slice::from_raw_parts(entities, ent_len) };
        let goal_slice = if cfg.goal_dim == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(goal, cfg.goal_dim) }
        };

        let Ok(mut state) = h.state.lock() else {
            return CORTEX_NN_ERR_PANIC;
        };
        let FfiScratch { scratch, mask_buf } = &mut *state;
        let mask_slice = if entity_mask.is_null() {
            if mask_buf.len() < num_entities {
                mask_buf.resize(num_entities, 1.0);
            }
            &mask_buf[..num_entities]
        } else {
            unsafe { core::slice::from_raw_parts(entity_mask, num_entities) }
        };

        let dec = h
            .net
            .eval_state_raw(ent_slice, mask_slice, goal_slice, scratch);
        unsafe {
            *out_value = dec.value_unit;
        }
        if !out_aux.is_null() && aux_cap > 0 {
            let k = aux_cap.min(dec.aux_len as usize);
            let aux_dst = unsafe { core::slice::from_raw_parts_mut(out_aux, k) };
            aux_dst.copy_from_slice(&dec.aux[..k]);
        }

        if num_actions > 0 {
            let act_slice = unsafe { core::slice::from_raw_parts(actions, act_len) };
            let pri_dst = unsafe { core::slice::from_raw_parts_mut(out_priors, num_actions) };
            h.net
                .forward_priors_into(num_actions, act_slice, goal_slice, scratch, pri_dst);
        }

        CORTEX_NN_OK
    }));
    res.unwrap_or(CORTEX_NN_ERR_PANIC)
}

/// Frees an opaque `CortexNnHandle` previously returned by `cortex_nn_init` (no-op on null).
///
/// # Safety
/// `handle` must be null or a live pointer created by `cortex_nn_init` and not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_nn_free(handle: *mut CortexNnHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(handle));
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use cortex_env::{FeatureSchema, SplitMix64};
    use std::ffi::CString;

    #[test]
    fn cortex_nn_eval_tensors_exact_parity_null_and_explicit_mask() {
        let cfg = ModelConfig::from_schema(FeatureSchema::new("ffi_test", 16, 12, 4), 2);
        let net = CpuNet::deterministic_init(cfg, 202621).expect("init CpuNet");
        let path = std::env::temp_dir().join("cortex_wave21_ffi_parity.cbin");
        net.save_cbin(&path).expect("save cbin");

        let c_path = CString::new(path.to_str().unwrap()).expect("cstr");
        let mut handle: *mut CortexNnHandle = core::ptr::null_mut();
        let rc = unsafe { cortex_nn_init(c_path.as_ptr(), cfg.schema_hash, 1, &mut handle) };
        assert_eq!(rc, CORTEX_NN_OK);
        assert!(!handle.is_null());

        let mut rng = SplitMix64::new(777);
        let n_ent = 10usize;
        let n_act = 12usize;
        let entities: Vec<f32> = (0..n_ent * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mask_ones = vec![1.0f32; n_ent];
        let mut mask_partial = vec![1.0f32; n_ent];
        mask_partial[n_ent - 1] = 0.0;
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..n_act * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();

        let mut ref_scratch = CpuScratch::for_config(&cfg, n_ent);
        let ref_ones = net.eval_state_raw(&entities, &mask_ones, &goal, &mut ref_scratch);
        let mut ref_priors_ones = Vec::new();
        net.forward_priors_scratch(n_act, &actions, &goal, &mut ref_scratch, &mut ref_priors_ones);

        // 1. Null mask path (reuses handle.state.mask_buf, writes directly into out_priors).
        let mut val_out = 0.0f32;
        let mut aux_out = [0.0f32; 2];
        let mut pri_out = vec![0.0f32; n_act];
        let rc = unsafe {
            cortex_nn_eval_tensors(
                handle,
                entities.as_ptr(),
                core::ptr::null(),
                n_ent,
                goal.as_ptr(),
                goal.len(),
                actions.as_ptr(),
                n_act,
                &mut val_out,
                aux_out.as_mut_ptr(),
                aux_out.len(),
                pri_out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, CORTEX_NN_OK);
        assert_eq!(val_out.to_bits(), ref_ones.value_unit.to_bits());
        assert_eq!(aux_out[0].to_bits(), ref_ones.aux[0].to_bits());
        assert_eq!(aux_out[1].to_bits(), ref_ones.aux[1].to_bits());
        assert_eq!(
            pri_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_priors_ones.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 2. Explicit mask path.
        let ref_part = net.eval_state_raw(&entities, &mask_partial, &goal, &mut ref_scratch);
        let mut ref_priors_part = Vec::new();
        net.forward_priors_scratch(n_act, &actions, &goal, &mut ref_scratch, &mut ref_priors_part);
        let rc = unsafe {
            cortex_nn_eval_tensors(
                handle,
                entities.as_ptr(),
                mask_partial.as_ptr(),
                n_ent,
                goal.as_ptr(),
                goal.len(),
                actions.as_ptr(),
                n_act,
                &mut val_out,
                aux_out.as_mut_ptr(),
                aux_out.len(),
                pri_out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, CORTEX_NN_OK);
        assert_eq!(val_out.to_bits(), ref_part.value_unit.to_bits());
        assert_eq!(
            pri_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_priors_part.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        unsafe { cortex_nn_free(handle) };
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cortex_nn_eval_tensors_rejects_overflow_counts_without_writing_outputs() {
        const MAX_F32_SLICE_LEN: usize = (isize::MAX as usize) / core::mem::size_of::<f32>();

        let cfg = ModelConfig::from_schema(FeatureSchema::new("ffi_overflow_test", 16, 12, 4), 2);
        let net = CpuNet::deterministic_init(cfg, 202640).expect("init CpuNet");
        let path = std::env::temp_dir().join("cortex_wave40a_ffi_overflow.cbin");
        net.save_cbin(&path).expect("save cbin");

        let c_path = CString::new(path.to_str().unwrap()).expect("cstr");
        let mut handle: *mut CortexNnHandle = core::ptr::null_mut();
        let rc = unsafe { cortex_nn_init(c_path.as_ptr(), cfg.schema_hash, 1, &mut handle) };
        assert_eq!(rc, CORTEX_NN_OK);

        let entities = vec![0.25f32; 2 * cfg.entity_dim];
        let mask = [1.0f32; 2];
        let goal = vec![0.1f32; cfg.goal_dim];
        let actions = vec![0.5f32; 2 * cfg.action_dim];
        let sentinel = -1234.5f32;

        // 1. Overflowing or > isize::MAX/4 entity counts must return CORTEX_NN_ERR_ARGS cleanly.
        let bad_entity_counts = [
            usize::MAX,
            MAX_F32_SLICE_LEN + 1,
            (MAX_F32_SLICE_LEN / cfg.entity_dim) + 1,
        ];
        for bad_n in bad_entity_counts {
            let mut val_out = sentinel;
            let mut aux_out = [sentinel; 2];
            let mut pri_out = [sentinel; 2];
            let rc = unsafe {
                cortex_nn_eval_tensors(
                    handle,
                    entities.as_ptr(),
                    mask.as_ptr(),
                    bad_n,
                    goal.as_ptr(),
                    goal.len(),
                    actions.as_ptr(),
                    2,
                    &mut val_out,
                    aux_out.as_mut_ptr(),
                    aux_out.len(),
                    pri_out.as_mut_ptr(),
                )
            };
            assert_eq!(rc, CORTEX_NN_ERR_ARGS, "num_entities={bad_n} must fail");
            assert_eq!(val_out.to_bits(), sentinel.to_bits());
            assert_eq!(aux_out[0].to_bits(), sentinel.to_bits());
            assert_eq!(pri_out[0].to_bits(), sentinel.to_bits());
        }

        // 2. Overflowing or > isize::MAX/4 action counts must return CORTEX_NN_ERR_ARGS before writing outputs.
        let bad_action_counts = [
            usize::MAX,
            MAX_F32_SLICE_LEN + 1,
            (MAX_F32_SLICE_LEN / cfg.action_dim) + 1,
        ];
        for bad_a in bad_action_counts {
            let mut val_out = sentinel;
            let mut aux_out = [sentinel; 2];
            let mut pri_out = [sentinel; 2];
            let rc = unsafe {
                cortex_nn_eval_tensors(
                    handle,
                    entities.as_ptr(),
                    mask.as_ptr(),
                    2,
                    goal.as_ptr(),
                    goal.len(),
                    actions.as_ptr(),
                    bad_a,
                    &mut val_out,
                    aux_out.as_mut_ptr(),
                    aux_out.len(),
                    pri_out.as_mut_ptr(),
                )
            };
            assert_eq!(rc, CORTEX_NN_ERR_ARGS, "num_actions={bad_a} must fail");
            assert_eq!(val_out.to_bits(), sentinel.to_bits());
            assert_eq!(aux_out[0].to_bits(), sentinel.to_bits());
            assert_eq!(pri_out[0].to_bits(), sentinel.to_bits());
        }

        // 3. Handle remains usable for valid calls afterwards.
        let mut val_out = sentinel;
        let mut aux_out = [sentinel; 2];
        let mut pri_out = [sentinel; 2];
        let rc = unsafe {
            cortex_nn_eval_tensors(
                handle,
                entities.as_ptr(),
                mask.as_ptr(),
                2,
                goal.as_ptr(),
                goal.len(),
                actions.as_ptr(),
                2,
                &mut val_out,
                aux_out.as_mut_ptr(),
                aux_out.len(),
                pri_out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, CORTEX_NN_OK);
        assert!(val_out.is_finite());

        unsafe { cortex_nn_free(handle) };
        let _ = std::fs::remove_file(&path);
    }
}
