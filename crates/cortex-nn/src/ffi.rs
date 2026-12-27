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

/// Opaque C-ABI handle owning a `CpuNet` and a reusable `CpuScratch` protected by a `Mutex`.
pub struct CortexNnHandle {
    net: CpuNet,
    scratch: Mutex<CpuScratch>,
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
            scratch: Mutex::new(scratch),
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

        let ent_slice =
            unsafe { core::slice::from_raw_parts(entities, num_entities * cfg.entity_dim) };
        let goal_slice = if cfg.goal_dim == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(goal, cfg.goal_dim) }
        };

        let owned_mask;
        let mask_slice = if entity_mask.is_null() {
            owned_mask = vec![1.0f32; num_entities];
            owned_mask.as_slice()
        } else {
            unsafe { core::slice::from_raw_parts(entity_mask, num_entities) }
        };

        let Ok(mut scratch) = h.scratch.lock() else {
            return CORTEX_NN_ERR_PANIC;
        };
        let dec = h
            .net
            .eval_state_raw(ent_slice, mask_slice, goal_slice, &mut scratch);
        unsafe {
            *out_value = dec.value_unit;
        }
        if !out_aux.is_null() && aux_cap > 0 {
            let k = aux_cap.min(dec.aux_len as usize);
            let aux_dst = unsafe { core::slice::from_raw_parts_mut(out_aux, k) };
            aux_dst.copy_from_slice(&dec.aux[..k]);
        }

        if num_actions > 0 {
            let act_slice =
                unsafe { core::slice::from_raw_parts(actions, num_actions * cfg.action_dim) };
            let mut priors = Vec::with_capacity(num_actions);
            h.net.forward_priors_scratch(
                num_actions,
                act_slice,
                goal_slice,
                &mut scratch,
                &mut priors,
            );
            let pri_dst = unsafe { core::slice::from_raw_parts_mut(out_priors, num_actions) };
            pri_dst.copy_from_slice(&priors);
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
