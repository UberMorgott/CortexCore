//! PPNN v4 Transformer + 2D PairBias + Action Cross-Attention + Sibling Q-Head configuration,
//! factorized `PairBiasSpec` with baked joint LUT, canonical weight layout, and `.cbin` v4 I/O.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::LinearSlice;

pub const CBIN_V4_MAGIC: [u8; 4] = *b"CBIN";
pub const CBIN_V4_VERSION: u32 = 4;
pub const CBIN_V5_VERSION: u32 = 5;
pub const CBIN_V5_FLAG_SMOLGEN: u32 = 1 << 0;
pub const CBIN_V5_FLAG_FMT_MASK: u32 = 0b11 << 1;
pub const CBIN_V5_FLAG_FMT_W8: u32 = 1 << 1;
pub const CBIN_V5_FLAG_FMT_W4G32: u32 = 2 << 1;
pub const RMS_NORM_EPS: f32 = 1e-6;

/// On-disk weight compression format for `.cbin` v5 deployment checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbinFormat {
    /// Symmetric per-output-channel INT8 (`-127..=127`) + `f32` scales + compact FP32 remainder.
    W8,
    /// Symmetric signed INT4 (`-7..=7`, packed 2/byte, group size 32 with IEEE-754 `f16` scales)
    /// on disk only; unpacked directly into `W8/u7` packed runtime panels at load time.
    W4Group32,
}

impl CbinFormat {
    #[inline]
    pub const fn to_v5_flag(self) -> u32 {
        match self {
            CbinFormat::W8 => CBIN_V5_FLAG_FMT_W8,
            CbinFormat::W4Group32 => CBIN_V5_FLAG_FMT_W4G32,
        }
    }

    #[inline]
    pub const fn from_v5_flags(flags: u32) -> Option<Self> {
        match flags & CBIN_V5_FLAG_FMT_MASK {
            CBIN_V5_FLAG_FMT_W8 => Some(CbinFormat::W8),
            CBIN_V5_FLAG_FMT_W4G32 => Some(CbinFormat::W4Group32),
            _ => None,
        }
    }
}

/// Converts an IEEE-754 `f32` to IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7C00 | ((mant >> 13) as u16) | 1;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u32) << 10;
        let round_bit = 1u32 << 12;
        let rem = mant & 0x1FFF;
        let mut h_mant = mant >> 13;
        if rem > round_bit || (rem == round_bit && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | ((h_exp + h_mant) as u16);
    }
    if unbiased >= -25 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full_mant & mask;
        let mut h_mant = full_mant >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    sign
}

/// Converts an IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1F {
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Factorized tactical pair-bias bucket layout:
/// `dist[0..16] + los[16..18] + lof[18..20] + faction[20..22] + elev[22..31] + special[31]`.
pub const PAIR_BUCKETS_TACTICAL: usize = 32;
/// Total distinct joint combinations (`16 * 2 * 2 * 2 * 9 * 2 = 2304`) for 1-lookup baked CPU LUT.
pub const PAIR_JOINT_COUNT_TACTICAL: usize = 16 * 2 * 2 * 2 * 9 * 2;

pub const MAX_V4_AUX_PROBS: usize = 16;
pub const MAX_V4_AUX_SCALARS: usize = 16;

/// Additive factorized 2D pair-bias specification and dense joint code packer (`0..2304`).
///
/// Bucket assignment (`32` additive buckets total):
/// - `dist`: `0..16` (16 distance bins) -> bucket `dist`
/// - `los`: `0..2` (line-of-sight flag) -> bucket `16 + los`
/// - `lof`: `0..2` (line-of-fire flag) -> bucket `18 + lof`
/// - `faction`: `0..2` (ally vs enemy) -> bucket `20 + faction`
/// - `elev`: `0..9` (relative elevation `-4..=+4`) -> bucket `22 + elev`
/// - `special`: `0..2` (1 = self/global/special pair) -> adds bucket `31` when `1`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairBiasSpec;

impl PairBiasSpec {
    pub const DIST_BINS: u32 = 16;
    pub const LOS_BINS: u32 = 2;
    pub const LOF_BINS: u32 = 2;
    pub const FACTION_BINS: u32 = 2;
    pub const ELEV_BINS: u32 = 9;
    pub const SPECIAL_BINS: u32 = 2;
    pub const JOINT_COUNT: usize = PAIR_JOINT_COUNT_TACTICAL;
    pub const BUCKET_COUNT: usize = PAIR_BUCKETS_TACTICAL;

    /// Packs `(dist, los, lof, faction, elev, special)` into a dense joint code in `0..2304`.
    /// Out-of-range inputs are clamped to their valid upper bound.
    #[inline]
    pub const fn pack_pair_code(
        dist: u8,
        los: u8,
        lof: u8,
        faction: u8,
        elev: u8,
        special: u8,
    ) -> u32 {
        let d = if (dist as u32) < Self::DIST_BINS {
            dist as u32
        } else {
            Self::DIST_BINS - 1
        };
        let s = if los > 0 { 1 } else { 0 };
        let f = if lof > 0 { 1 } else { 0 };
        let fac = if faction > 0 { 1 } else { 0 };
        let e = if (elev as u32) < Self::ELEV_BINS {
            elev as u32
        } else {
            Self::ELEV_BINS - 1
        };
        let sp = if special > 0 { 1 } else { 0 };
        ((((d * 2 + s) * 2 + f) * 2 + fac) * 9 + e) * 2 + sp
    }

    #[inline]
    pub const fn pack_pair_code_array(fields: [u8; 6]) -> u32 {
        Self::pack_pair_code(
            fields[0], fields[1], fields[2], fields[3], fields[4], fields[5],
        )
    }

    /// Unpacks a dense joint code (`0..2304`) back into `[dist, los, lof, faction, elev, special]`.
    #[inline]
    pub const fn unpack_pair_code(code: u32) -> [u8; 6] {
        let c = if (code as usize) < Self::JOINT_COUNT {
            code
        } else {
            (Self::JOINT_COUNT - 1) as u32
        };
        let special = (c % 2) as u8;
        let t1 = c / 2;
        let elev = (t1 % 9) as u8;
        let t2 = t1 / 9;
        let faction = (t2 % 2) as u8;
        let t3 = t2 / 2;
        let lof = (t3 % 2) as u8;
        let t4 = t3 / 2;
        let los = (t4 % 2) as u8;
        let dist = (t4 / 2) as u8;
        [dist, los, lof, faction, elev, special]
    }

    /// Returns the 5 mandatory bucket indices and optional 6th (`special` = bucket 31).
    #[inline]
    pub const fn bucket_indices(code: u32) -> ([usize; 5], Option<usize>) {
        let [dist, los, lof, faction, elev, special] = Self::unpack_pair_code(code);
        let base = [
            dist as usize,
            16 + los as usize,
            18 + lof as usize,
            20 + faction as usize,
            22 + elev as usize,
        ];
        let sp = if special != 0 { Some(31) } else { None };
        (base, sp)
    }

    /// Bakes `[n_layers, n_heads, pair_buckets]` additive weights into a 1-lookup joint LUT
    /// `[n_layers * n_heads * lut_entries]`.
    pub fn bake_lut(
        pair_table: &[f32],
        n_layers: usize,
        n_heads: usize,
        pair_buckets: usize,
    ) -> Vec<f32> {
        let lh = n_layers * n_heads;
        assert_eq!(pair_table.len(), lh * pair_buckets);
        if pair_buckets != Self::BUCKET_COUNT {
            return pair_table.to_vec();
        }
        let mut lut = vec![0.0f32; lh * Self::JOINT_COUNT];
        Self::bake_lut_into(pair_table, n_layers, n_heads, pair_buckets, &mut lut);
        lut
    }

    /// Zero-allocation in-place variant of `bake_lut`.
    pub fn bake_lut_into(
        pair_table: &[f32],
        n_layers: usize,
        n_heads: usize,
        pair_buckets: usize,
        dst: &mut [f32],
    ) {
        let lh = n_layers * n_heads;
        assert_eq!(pair_table.len(), lh * pair_buckets);
        if pair_buckets != Self::BUCKET_COUNT {
            assert_eq!(dst.len(), pair_table.len());
            dst.copy_from_slice(pair_table);
            return;
        }
        assert_eq!(dst.len(), lh * Self::JOINT_COUNT);
        for idx in 0..lh {
            let src = &pair_table[idx * pair_buckets..(idx + 1) * pair_buckets];
            let out = &mut dst[idx * Self::JOINT_COUNT..(idx + 1) * Self::JOINT_COUNT];
            for code in 0..Self::JOINT_COUNT {
                let ([b0, b1, b2, b3, b4], b5) = Self::bucket_indices(code as u32);
                let mut sum = src[b0] + src[b1] + src[b2] + src[b3] + src[b4];
                if let Some(sp) = b5 {
                    sum += src[sp];
                }
                out[code] = sum;
            }
        }
    }
}

/// Configurable PPNN v4 Transformer + 2D PairBias + Action Cross-Attention + Sibling Q-Head config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct V4Config {
    pub entity_dim: usize,
    pub action_dim: usize,
    pub goal_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub d_pol: usize,
    pub n_pol_heads: usize,
    pub pair_buckets: usize,
    pub hl_bins: usize,
    pub aux_probs: usize,
    pub aux_scalars: usize,
    pub schema_hash: u64,
    /// Enables Variable-`N` Smolgen (dynamic dual-basis PairBias modulated by global token `h_0`).
    #[serde(default)]
    pub has_smolgen: bool,
}

impl V4Config {
    /// Tactical 3-layer preset (`d_model=192, n_heads=6, n_layers=3, d_ff=512, d_pol=128`).
    pub const fn tactical_192x3() -> Self {
        Self {
            entity_dim: 80,
            action_dim: 64,
            goal_dim: 16,
            d_model: 192,
            n_heads: 6,
            n_layers: 3,
            d_ff: 512,
            d_pol: 128,
            n_pol_heads: 4,
            pair_buckets: PAIR_BUCKETS_TACTICAL,
            hl_bins: 51,
            aux_probs: 5,
            aux_scalars: 5,
            schema_hash: 0,
            has_smolgen: false,
        }
    }

    /// Tactical 2-layer wider preset (`d_model=256, n_heads=8, n_layers=2, d_ff=640, d_pol=128`).
    pub const fn tactical_256x2() -> Self {
        Self {
            entity_dim: 80,
            action_dim: 64,
            goal_dim: 16,
            d_model: 256,
            n_heads: 8,
            n_layers: 2,
            d_ff: 640,
            d_pol: 128,
            n_pol_heads: 4,
            pair_buckets: PAIR_BUCKETS_TACTICAL,
            hl_bins: 51,
            aux_probs: 5,
            aux_scalars: 5,
            schema_hash: 0,
            has_smolgen: false,
        }
    }

    /// Compact hardware-aligned student preset (`d_model=160, n_layers=2, n_heads=5, head_dim=32, d_ff=384, d_pol=96`).
    pub const fn student_160x2() -> Self {
        Self::tactical_192x3().with_arch(160, 5, 2, 384, 96, 3)
    }

    /// Compact hardware-aligned student preset (`d_model=128, n_layers=2, n_heads=4, head_dim=32, d_ff=320, d_pol=96`).
    pub const fn student_128x2() -> Self {
        Self::tactical_192x3().with_arch(128, 4, 2, 320, 96, 3)
    }

    /// Ultra-compact hardware-aligned student preset (`d_model=96, n_layers=2, n_heads=3, head_dim=32, d_ff=256, d_pol=64`).
    pub const fn student_96x2() -> Self {
        Self::tactical_192x3().with_arch(96, 3, 2, 256, 64, 2)
    }

    /// Domain-agnostic constructor for arbitrary entity/action/global/pair-bucket graphs
    /// (e.g., PoE crafting mod graphs with `pair_buckets=16` or `.kkrieger` AST frontiers with `pair_buckets=8`).
    #[allow(clippy::too_many_arguments)]
    pub const fn for_domain(
        entity_dim: usize,
        action_dim: usize,
        global_dim: usize,
        pair_buckets: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        d_ff: usize,
        d_pol: usize,
    ) -> Self {
        let n_pol_heads = if d_pol >= 32 && d_pol % 32 == 0 {
            d_pol / 32
        } else if d_pol >= 16 && d_pol % 16 == 0 {
            d_pol / 16
        } else {
            1
        };
        Self {
            entity_dim,
            action_dim,
            goal_dim: global_dim,
            d_model,
            n_heads,
            n_layers,
            d_ff,
            d_pol,
            n_pol_heads,
            pair_buckets,
            hl_bins: 51,
            aux_probs: 0,
            aux_scalars: 0,
            schema_hash: 0,
            has_smolgen: false,
        }
    }

    /// Returns the 4-rung hardware-aligned distillation ladder
    /// `[tactical_192x3, student_160x2, student_128x2, student_96x2]`,
    /// preserving `self`'s `has_smolgen` flag and all domain dimensions.
    pub const fn distillation_ladder(&self) -> [Self; 4] {
        [
            self.with_arch(192, 6, 3, 512, 128, 4),
            self.with_arch(160, 5, 2, 384, 96, 3),
            self.with_arch(128, 4, 2, 320, 96, 3),
            self.with_arch(96, 3, 2, 256, 64, 2),
        ]
    }

    #[inline]
    const fn with_arch(
        mut self,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        d_pol: usize,
        n_pol_heads: usize,
    ) -> Self {
        self.d_model = d_model;
        self.n_heads = n_heads;
        self.n_layers = n_layers;
        self.d_ff = d_ff;
        self.d_pol = d_pol;
        self.n_pol_heads = n_pol_heads;
        self
    }

    #[inline]
    pub const fn with_smolgen(mut self, enabled: bool) -> Self {
        self.has_smolgen = enabled;
        self
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    #[inline]
    pub const fn pol_head_dim(&self) -> usize {
        self.d_pol / self.n_pol_heads
    }

    #[inline]
    pub const fn val_out_dim(&self) -> usize {
        self.hl_bins + self.aux_probs + self.aux_scalars
    }

    #[inline]
    pub const fn film_out_dim(&self) -> usize {
        4 * self.n_layers * self.d_model
    }

    #[inline]
    pub const fn pair_lut_entries(&self) -> usize {
        if self.pair_buckets == PAIR_BUCKETS_TACTICAL {
            PAIR_JOINT_COUNT_TACTICAL
        } else {
            self.pair_buckets
        }
    }

    #[inline]
    pub const fn baked_pair_lut_single_len(&self) -> usize {
        self.n_layers * self.n_heads * self.pair_lut_entries()
    }

    #[inline]
    pub const fn baked_pair_lut_len(&self) -> usize {
        let single = self.baked_pair_lut_single_len();
        if self.has_smolgen { single * 2 } else { single }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.entity_dim == 0 || self.action_dim == 0 {
            return Err("entity_dim and action_dim must be > 0".into());
        }
        if self.d_model < 16 || self.d_model % 16 != 0 {
            return Err(format!("d_model ({}) must be a multiple of 16 >= 16", self.d_model));
        }
        if self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err(format!(
                "n_heads ({}) must divide d_model ({})",
                self.n_heads, self.d_model
            ));
        }
        if self.n_layers == 0 {
            return Err("n_layers must be > 0".into());
        }
        if self.d_ff < 16 || self.d_ff % 16 != 0 {
            return Err(format!("d_ff ({}) must be a multiple of 16 >= 16", self.d_ff));
        }
        if self.d_pol < 16 || self.d_pol % 16 != 0 {
            return Err(format!("d_pol ({}) must be a multiple of 16 >= 16", self.d_pol));
        }
        if self.n_pol_heads == 0 || self.d_pol % self.n_pol_heads != 0 {
            return Err(format!(
                "n_pol_heads ({}) must divide d_pol ({})",
                self.n_pol_heads, self.d_pol
            ));
        }
        if self.pair_buckets == 0 {
            return Err("pair_buckets must be > 0".into());
        }
        if self.hl_bins < 3 {
            return Err(format!("hl_bins ({}) must be >= 3", self.hl_bins));
        }
        if self.aux_probs > MAX_V4_AUX_PROBS {
            return Err(format!(
                "aux_probs ({}) exceeds MAX_V4_AUX_PROBS ({MAX_V4_AUX_PROBS})",
                self.aux_probs
            ));
        }
        if self.aux_scalars > MAX_V4_AUX_SCALARS {
            return Err(format!(
                "aux_scalars ({}) exceeds MAX_V4_AUX_SCALARS ({MAX_V4_AUX_SCALARS})",
                self.aux_scalars
            ));
        }
        Ok(())
    }

    pub fn layout(&self) -> V4WeightLayout {
        V4WeightLayout::compute(*self)
    }

    pub fn param_count(&self) -> usize {
        self.layout().total_params
    }
}

/// Bias-free matrix slice `[d_in, d_out]` inside the canonical flat v4 parameter buffer.
#[derive(Debug, Clone, Copy)]
pub struct MatrixSlice {
    pub w_off: usize,
    pub d_in: usize,
    pub d_out: usize,
}

/// Vector slice `[len]` inside the canonical flat v4 parameter buffer.
#[derive(Debug, Clone, Copy)]
pub struct VecSlice {
    pub off: usize,
    pub len: usize,
}

/// Flat parameter offsets for one Pre-RMSNorm Self-Attention + SwiGLU FFN Transformer block.
#[derive(Debug, Clone, Copy)]
pub struct V4LayerLayout {
    pub norm1: VecSlice,
    pub qkv: MatrixSlice,
    pub o_proj: MatrixSlice,
    pub norm2: VecSlice,
    pub gate_up: MatrixSlice,
    pub down: MatrixSlice,
}

/// Canonical flat `f32` parameter layout shared identically by Burn `V4Model` and `CpuV4Net`.
#[derive(Debug, Clone)]
pub struct V4WeightLayout {
    pub enc_proj: MatrixSlice,
    pub film_proj: Option<LinearSlice>,
    pub pair_table: VecSlice,
    pub layers: Vec<V4LayerLayout>,
    pub final_norm: VecSlice,
    pub val_fc1: LinearSlice,
    pub val_fc2: LinearSlice,
    pub act_proj: LinearSlice,
    pub actor_proj: MatrixSlice,
    pub target_proj: MatrixSlice,
    pub pol_k: MatrixSlice,
    pub pol_v: MatrixSlice,
    pub pol_o: LinearSlice,
    pub pol_fc1: LinearSlice,
    pub pol_fc2: LinearSlice,
    /// Optional trailing Smolgen dynamic pair-bias basis (`[n_layers * n_heads * pair_buckets]`).
    pub pair_table_dyn: Option<VecSlice>,
    /// Optional trailing per-layer Smolgen projections (`Linear(d_model -> 2 * n_heads)`).
    pub smolgen_projs: Vec<LinearSlice>,
    pub total_params: usize,
}

impl V4WeightLayout {
    pub fn compute(cfg: V4Config) -> Self {
        let mut off = 0usize;
        let mat = |off: &mut usize, d_in: usize, d_out: usize| -> MatrixSlice {
            let w_off = *off;
            *off += d_in * d_out;
            MatrixSlice { w_off, d_in, d_out }
        };
        let lin = |off: &mut usize, d_in: usize, d_out: usize| -> LinearSlice {
            let w_off = *off;
            *off += d_in * d_out;
            let b_off = *off;
            *off += d_out;
            LinearSlice {
                w_off,
                b_off,
                d_in,
                d_out,
            }
        };
        let vec_sl = |off: &mut usize, len: usize| -> VecSlice {
            let start = *off;
            *off += len;
            VecSlice { off: start, len }
        };

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let d_pol = cfg.d_pol;

        let enc_proj = mat(&mut off, cfg.entity_dim, d);
        let film_proj = if cfg.goal_dim > 0 {
            Some(lin(&mut off, cfg.goal_dim, cfg.film_out_dim()))
        } else {
            None
        };
        let pair_table = vec_sl(&mut off, cfg.n_layers * cfg.n_heads * cfg.pair_buckets);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(V4LayerLayout {
                norm1: vec_sl(&mut off, d),
                qkv: mat(&mut off, d, 3 * d),
                o_proj: mat(&mut off, d, d),
                norm2: vec_sl(&mut off, d),
                gate_up: mat(&mut off, d, 2 * d_ff),
                down: mat(&mut off, d_ff, d),
            });
        }

        let final_norm = vec_sl(&mut off, d);
        let val_fc1 = lin(&mut off, d, d);
        let val_fc2 = lin(&mut off, d, cfg.val_out_dim());

        let act_proj = lin(&mut off, cfg.action_dim, d_pol);
        let actor_proj = mat(&mut off, d, d_pol);
        let target_proj = mat(&mut off, d, d_pol);
        let pol_k = mat(&mut off, d, d_pol);
        let pol_v = mat(&mut off, d, d_pol);
        let pol_o = lin(&mut off, d_pol, d_pol);
        let pol_fc1 = lin(&mut off, d_pol, d_pol);
        let pol_fc2 = lin(&mut off, d_pol, 2);

        let (pair_table_dyn, smolgen_projs) = if cfg.has_smolgen {
            let ptd = vec_sl(&mut off, cfg.n_layers * cfg.n_heads * cfg.pair_buckets);
            let mut projs = Vec::with_capacity(cfg.n_layers);
            for _ in 0..cfg.n_layers {
                projs.push(lin(&mut off, d, 2 * cfg.n_heads));
            }
            (Some(ptd), projs)
        } else {
            (None, Vec::new())
        };

        Self {
            enc_proj,
            film_proj,
            pair_table,
            layers,
            final_norm,
            val_fc1,
            val_fc2,
            act_proj,
            actor_proj,
            target_proj,
            pol_k,
            pol_v,
            pol_o,
            pol_fc1,
            pol_fc2,
            pair_table_dyn,
            smolgen_projs,
            total_params: off,
        }
    }
}

/// Parsed `.cbin` v4 checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CbinV4Header {
    pub version: u32,
    pub config: V4Config,
    pub param_count: u32,
    pub baked_lut_len: u32,
}

/// Writes a `.cbin` v4 binary checkpoint (`MAGIC = b"CBIN"`, `version = 4`, full `V4Config`
/// header, exact FP32 weights, and baked pair-bias joint LUT).
pub fn save_cbin_v4(
    path: impl AsRef<Path>,
    cfg: &V4Config,
    weights: &[f32],
    baked_lut: &[f32],
) -> io::Result<()> {
    cfg.validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let expected_params = cfg.param_count();
    if weights.len() != expected_params {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("v4 weight len {} != expected {}", weights.len(), expected_params),
        ));
    }
    let expected_lut = cfg.baked_pair_lut_len();
    if baked_lut.len() != expected_lut {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "v4 baked_lut len {} != expected {}",
                baked_lut.len(),
                expected_lut
            ),
        ));
    }
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    let version = if cfg.has_smolgen {
        CBIN_V5_VERSION
    } else {
        CBIN_V4_VERSION
    };
    w.write_all(&CBIN_V4_MAGIC)?;
    w.write_all(&version.to_le_bytes())?;
    for v in [
        cfg.entity_dim,
        cfg.action_dim,
        cfg.goal_dim,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.d_ff,
        cfg.d_pol,
        cfg.n_pol_heads,
        cfg.pair_buckets,
        cfg.hl_bins,
        cfg.aux_probs,
        cfg.aux_scalars,
    ] {
        w.write_all(&(v as u32).to_le_bytes())?;
    }
    w.write_all(&cfg.schema_hash.to_le_bytes())?;
    if version == CBIN_V5_VERSION {
        let flags = if cfg.has_smolgen {
            CBIN_V5_FLAG_SMOLGEN
        } else {
            0
        };
        w.write_all(&flags.to_le_bytes())?;
    }
    w.write_all(&(weights.len() as u32).to_le_bytes())?;
    w.write_all(&(baked_lut.len() as u32).to_le_bytes())?;
    for &f in weights {
        w.write_all(&f.to_le_bytes())?;
    }
    for &f in baked_lut {
        w.write_all(&f.to_le_bytes())?;
    }
    w.flush()
}

fn read_v4_header_from<R: Read>(r: &mut R) -> io::Result<CbinV4Header> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != CBIN_V4_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .cbin v4 magic header (expected CBIN)",
        ));
    }
    let read_u32 = |r: &mut R| -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut R| -> io::Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };

    let version = read_u32(r)?;
    if version != CBIN_V4_VERSION && version != CBIN_V5_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unsupported .cbin v4/v5 version {version}, expected {CBIN_V4_VERSION} or {CBIN_V5_VERSION}"
            ),
        ));
    }

    let entity_dim = read_u32(r)? as usize;
    let action_dim = read_u32(r)? as usize;
    let goal_dim = read_u32(r)? as usize;
    let d_model = read_u32(r)? as usize;
    let n_heads = read_u32(r)? as usize;
    let n_layers = read_u32(r)? as usize;
    let d_ff = read_u32(r)? as usize;
    let d_pol = read_u32(r)? as usize;
    let n_pol_heads = read_u32(r)? as usize;
    let pair_buckets = read_u32(r)? as usize;
    let hl_bins = read_u32(r)? as usize;
    let aux_probs = read_u32(r)? as usize;
    let aux_scalars = read_u32(r)? as usize;
    let schema_hash = read_u64(r)?;

    let has_smolgen = if version == CBIN_V5_VERSION {
        let flags = read_u32(r)?;
        if (flags & CBIN_V5_FLAG_FMT_MASK) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "compressed .cbin v5 checkpoint requires load_cbin_v5_vnni",
            ));
        }
        if (flags & !CBIN_V5_FLAG_SMOLGEN) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .cbin v5 feature flags: {flags:#x}"),
            ));
        }
        (flags & CBIN_V5_FLAG_SMOLGEN) != 0
    } else {
        false
    };

    let config = V4Config {
        entity_dim,
        action_dim,
        goal_dim,
        d_model,
        n_heads,
        n_layers,
        d_ff,
        d_pol,
        n_pol_heads,
        pair_buckets,
        hl_bins,
        aux_probs,
        aux_scalars,
        schema_hash,
        has_smolgen,
    };
    config
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let param_count = read_u32(r)?;
    let expected_params = config.param_count();
    if param_count as usize != expected_params {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("v4 param_count mismatch: header={param_count}, expected={expected_params}"),
        ));
    }
    let baked_lut_len = read_u32(r)?;
    let expected_lut = config.baked_pair_lut_len();
    if baked_lut_len as usize != expected_lut {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("v4 baked_lut_len mismatch: header={baked_lut_len}, expected={expected_lut}"),
        ));
    }

    Ok(CbinV4Header {
        version,
        config,
        param_count,
        baked_lut_len,
    })
}

/// Inspects `.cbin` v4 header metadata without loading payloads.
pub fn read_cbin_v4_header(path: impl AsRef<Path>) -> io::Result<CbinV4Header> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    read_v4_header_from(&mut r)
}

/// Reads a `.cbin` v4 checkpoint returning `(V4Config, weights, baked_pair_lut)`.
pub fn load_cbin_v4(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<(V4Config, Vec<f32>, Vec<f32>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let hdr = read_v4_header_from(&mut r)?;

    if let Some(exp) = expected_schema_hash
        && hdr.config.schema_hash != exp
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v4 schema_hash mismatch: checkpoint={:#018x}, expected={exp:#018x}",
                hdr.config.schema_hash
            ),
        ));
    }

    let read_f32_vec = |r: &mut BufReader<File>, count: usize| -> io::Result<Vec<f32>> {
        let mut raw = vec![0u8; count * 4];
        r.read_exact(&mut raw)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    };

    let weights = read_f32_vec(&mut r, hdr.param_count as usize)?;
    let baked_lut = read_f32_vec(&mut r, hdr.baked_lut_len as usize)?;

    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing bytes after .cbin v4 payload",
        ));
    }
    Ok((hdr.config, weights, baked_lut))
}

/// Parsed `.cbin` v5 compressed (`W8` or `W4Group32`) checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CbinV5CompressedHeader {
    pub version: u32,
    pub config: V4Config,
    pub format: CbinFormat,
    pub n_quant_matrices: u32,
    pub fp32_remainder_len: u32,
}

/// Canonical count of quantized matrices in a compressed `.cbin` v5 checkpoint:
/// `enc_proj`, optional `film_proj`, `4 * n_layers` trunk GEMMs, `val_fc1`,
/// `act_proj`, `actor_proj`, `target_proj`, `pol_k`, `pol_v`, `pol_o`, `pol_fc1`.
#[inline]
pub const fn v5_compressed_quant_matrix_count(cfg: &V4Config) -> usize {
    1 + (if cfg.goal_dim > 0 { 1 } else { 0 }) + 4 * cfg.n_layers + 1 + 7
}

/// Canonical count of `f32` remainder elements stored uncompressed in `.cbin` v5:
/// compact `pair_table` (+ optional `pair_table_dyn`), norms, final small output heads
/// (`val_fc2`, `pol_fc2`), all biases, and optional `smolgen_projs`.
#[inline]
pub const fn v5_compressed_fp32_remainder_len(cfg: &V4Config) -> usize {
    let d = cfg.d_model;
    let d_pol = cfg.d_pol;
    let lh_pb = cfg.n_layers * cfg.n_heads * cfg.pair_buckets;
    let pair_len = if cfg.has_smolgen { lh_pb * 2 } else { lh_pb };
    let film_b = if cfg.goal_dim > 0 {
        cfg.film_out_dim()
    } else {
        0
    };
    let norms = (2 * cfg.n_layers + 1) * d;
    let smolgen = if cfg.has_smolgen {
        cfg.n_layers * (d * 2 * cfg.n_heads + 2 * cfg.n_heads)
    } else {
        0
    };
    let val_out = cfg.val_out_dim();
    let val_head = d + d * val_out + val_out;
    let pol_head = 3 * d_pol + d_pol * 2 + 2;
    pair_len + film_b + norms + smolgen + val_head + pol_head
}

pub(crate) fn write_cbin_v5_compressed_header<W: Write>(
    w: &mut W,
    cfg: &V4Config,
    format: CbinFormat,
) -> io::Result<()> {
    cfg.validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    w.write_all(&CBIN_V4_MAGIC)?;
    w.write_all(&CBIN_V5_VERSION.to_le_bytes())?;
    for v in [
        cfg.entity_dim,
        cfg.action_dim,
        cfg.goal_dim,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.d_ff,
        cfg.d_pol,
        cfg.n_pol_heads,
        cfg.pair_buckets,
        cfg.hl_bins,
        cfg.aux_probs,
        cfg.aux_scalars,
    ] {
        w.write_all(&(v as u32).to_le_bytes())?;
    }
    w.write_all(&cfg.schema_hash.to_le_bytes())?;
    let flags = (if cfg.has_smolgen {
        CBIN_V5_FLAG_SMOLGEN
    } else {
        0
    }) | format.to_v5_flag();
    w.write_all(&flags.to_le_bytes())?;
    w.write_all(&(v5_compressed_quant_matrix_count(cfg) as u32).to_le_bytes())?;
    w.write_all(&(v5_compressed_fp32_remainder_len(cfg) as u32).to_le_bytes())?;
    Ok(())
}

pub(crate) fn read_cbin_v5_compressed_header_from<R: Read>(
    r: &mut R,
) -> io::Result<CbinV5CompressedHeader> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != CBIN_V4_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .cbin v5 compressed magic header (expected CBIN)",
        ));
    }
    let read_u32 = |r: &mut R| -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut R| -> io::Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };

    let version = read_u32(r)?;
    if version != CBIN_V5_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected .cbin v5 compressed version {CBIN_V5_VERSION}, got {version}"),
        ));
    }

    let entity_dim = read_u32(r)? as usize;
    let action_dim = read_u32(r)? as usize;
    let goal_dim = read_u32(r)? as usize;
    let d_model = read_u32(r)? as usize;
    let n_heads = read_u32(r)? as usize;
    let n_layers = read_u32(r)? as usize;
    let d_ff = read_u32(r)? as usize;
    let d_pol = read_u32(r)? as usize;
    let n_pol_heads = read_u32(r)? as usize;
    let pair_buckets = read_u32(r)? as usize;
    let hl_bins = read_u32(r)? as usize;
    let aux_probs = read_u32(r)? as usize;
    let aux_scalars = read_u32(r)? as usize;
    let schema_hash = read_u64(r)?;
    let flags = read_u32(r)?;

    let known_mask = CBIN_V5_FLAG_SMOLGEN | CBIN_V5_FLAG_FMT_MASK;
    if (flags & !known_mask) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .cbin v5 compressed feature flags: {flags:#x}"),
        ));
    }
    let format = CbinFormat::from_v5_flags(flags).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("not a compressed .cbin v5 checkpoint (flags={flags:#x})"),
        )
    })?;
    let has_smolgen = (flags & CBIN_V5_FLAG_SMOLGEN) != 0;

    let config = V4Config {
        entity_dim,
        action_dim,
        goal_dim,
        d_model,
        n_heads,
        n_layers,
        d_ff,
        d_pol,
        n_pol_heads,
        pair_buckets,
        hl_bins,
        aux_probs,
        aux_scalars,
        schema_hash,
        has_smolgen,
    };
    config
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let n_quant_matrices = read_u32(r)?;
    let expected_q = v5_compressed_quant_matrix_count(&config);
    if n_quant_matrices as usize != expected_q {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("v5 compressed n_quant_matrices mismatch: {n_quant_matrices} != {expected_q}"),
        ));
    }
    let fp32_remainder_len = read_u32(r)?;
    let expected_fp32 = v5_compressed_fp32_remainder_len(&config);
    if fp32_remainder_len as usize != expected_fp32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("v5 compressed fp32_remainder_len mismatch: {fp32_remainder_len} != {expected_fp32}"),
        ));
    }

    Ok(CbinV5CompressedHeader {
        version,
        config,
        format,
        n_quant_matrices,
        fp32_remainder_len,
    })
}

/// Inspects a compressed `.cbin` v5 (`W8` or `W4Group32`) header without loading payloads.
pub fn read_cbin_v5_compressed_header(path: impl AsRef<Path>) -> io::Result<CbinV5CompressedHeader> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    read_cbin_v5_compressed_header_from(&mut r)
}
