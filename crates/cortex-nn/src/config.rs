//! Configurable `ModelConfig`, canonical flat parameter layout, and `.cbin` binary checkpoints.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use cortex_env::{FeatureSchema, MAX_AUX_HEADS};
use serde::{Deserialize, Serialize};

pub const CBIN_MAGIC: [u8; 4] = *b"CTXC";
pub const CBIN_VERSION: u32 = 1;
pub const LAYER_NORM_EPS: f32 = 1e-5;
pub const HL_VMIN: f32 = -1.0;
pub const HL_VMAX: f32 = 1.0;

/// Domain-agnostic configuration for `EntitySetSoftMoE` and SIMD `CpuNet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub entity_dim: usize,
    pub action_dim: usize,
    pub goal_dim: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_experts: usize,
    pub value_bins: usize,
    pub num_aux_heads: usize,
    pub schema_hash: u64,
}

impl ModelConfig {
    /// Builds a standard config (`d_model=128`, `num_heads=4`, `num_experts=4`, `value_bins=51`)
    /// bound to a domain's `FeatureSchema`.
    pub const fn from_schema(schema: FeatureSchema, num_aux_heads: usize) -> Self {
        Self {
            entity_dim: schema.entity_dim,
            action_dim: schema.action_dim,
            goal_dim: schema.goal_dim,
            d_model: 128,
            num_heads: 4,
            num_experts: 4,
            value_bins: 51,
            num_aux_heads,
            schema_hash: schema.schema_hash,
        }
    }

    #[inline]
    pub const fn mlp_dim(&self) -> usize {
        2 * self.d_model
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }

    #[inline]
    pub const fn value_out_dim(&self) -> usize {
        self.value_bins + self.num_aux_heads
    }

    #[inline]
    pub const fn router_in_dim(&self) -> usize {
        self.d_model + self.goal_dim
    }

    #[inline]
    pub const fn prior_in_dim(&self) -> usize {
        self.action_dim + self.d_model + self.goal_dim
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.entity_dim == 0 || self.action_dim == 0 {
            return Err("entity_dim and action_dim must be > 0".into());
        }
        if self.d_model < 16 || self.d_model % 16 != 0 {
            return Err(format!(
                "d_model ({}) must be a multiple of 16 >= 16",
                self.d_model
            ));
        }
        if self.num_heads == 0 || self.d_model % self.num_heads != 0 {
            return Err(format!(
                "num_heads ({}) must divide d_model ({})",
                self.num_heads, self.d_model
            ));
        }
        if self.num_experts == 0 {
            return Err("num_experts must be > 0".into());
        }
        if self.value_bins < 3 {
            return Err(format!("value_bins ({}) must be >= 3", self.value_bins));
        }
        if self.num_aux_heads > MAX_AUX_HEADS {
            return Err(format!(
                "num_aux_heads ({}) exceeds MAX_AUX_HEADS ({MAX_AUX_HEADS})",
                self.num_aux_heads
            ));
        }
        Ok(())
    }

    /// Exact number of `f32` parameters in the canonical flat weight layout.
    pub fn param_count(&self) -> usize {
        self.layout().total_params
    }

    pub fn layout(&self) -> WeightLayout {
        WeightLayout::compute(*self)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LinearSlice {
    pub w_off: usize,
    pub b_off: usize,
    pub d_in: usize,
    pub d_out: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerNormSlice {
    pub g_off: usize,
    pub b_off: usize,
    pub d: usize,
}

/// Canonical flat f32 parameter offsets shared identically by Burn `EntitySetSoftMoE` and SIMD `CpuNet`.
#[derive(Debug, Clone)]
pub struct WeightLayout {
    pub enc_linear: LinearSlice,
    pub enc_norm: LayerNormSlice,
    pub k_proj: LinearSlice,
    pub v_proj: LinearSlice,
    pub q1_proj: LinearSlice,
    pub o1_proj: LinearSlice,
    pub attn1_norm: LayerNormSlice,
    pub q2_proj: LinearSlice,
    pub o2_proj: LinearSlice,
    pub attn2_norm: LayerNormSlice,
    pub film_linear: Option<LinearSlice>,
    pub router: LinearSlice,
    pub experts_norm: Vec<LayerNormSlice>,
    pub experts_fc1: Vec<LinearSlice>,
    pub experts_fc2: Vec<LinearSlice>,
    pub final_norm: LayerNormSlice,
    pub val_fc1: LinearSlice,
    pub val_fc2: LinearSlice,
    pub prior_fc1: LinearSlice,
    pub prior_fc2: LinearSlice,
    pub total_params: usize,
}

impl WeightLayout {
    pub fn compute(cfg: ModelConfig) -> Self {
        let mut off = 0usize;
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
        let ln = |off: &mut usize, d: usize| -> LayerNormSlice {
            let g_off = *off;
            *off += d;
            let b_off = *off;
            *off += d;
            LayerNormSlice { g_off, b_off, d }
        };

        let d = cfg.d_model;
        let mlp = cfg.mlp_dim();

        let enc_linear = lin(&mut off, cfg.entity_dim, d);
        let enc_norm = ln(&mut off, d);
        let k_proj = lin(&mut off, d, d);
        let v_proj = lin(&mut off, d, d);
        let q1_proj = lin(&mut off, 2 * d, d);
        let o1_proj = lin(&mut off, d, d);
        let attn1_norm = ln(&mut off, d);
        let q2_proj = lin(&mut off, d, d);
        let o2_proj = lin(&mut off, d, d);
        let attn2_norm = ln(&mut off, d);
        let film_linear = if cfg.goal_dim > 0 {
            Some(lin(&mut off, cfg.goal_dim, 2 * d))
        } else {
            None
        };
        let router = lin(&mut off, cfg.router_in_dim(), cfg.num_experts);

        let mut experts_norm = Vec::with_capacity(cfg.num_experts);
        let mut experts_fc1 = Vec::with_capacity(cfg.num_experts);
        let mut experts_fc2 = Vec::with_capacity(cfg.num_experts);
        for _ in 0..cfg.num_experts {
            experts_norm.push(ln(&mut off, d));
            experts_fc1.push(lin(&mut off, d, mlp));
            experts_fc2.push(lin(&mut off, mlp, d));
        }

        let final_norm = ln(&mut off, d);
        let val_fc1 = lin(&mut off, d, d);
        let val_fc2 = lin(&mut off, d, cfg.value_out_dim());
        let prior_fc1 = lin(&mut off, cfg.prior_in_dim(), d);
        let prior_fc2 = lin(&mut off, d, 1);

        Self {
            enc_linear,
            enc_norm,
            k_proj,
            v_proj,
            q1_proj,
            o1_proj,
            attn1_norm,
            q2_proj,
            o2_proj,
            attn2_norm,
            film_linear,
            router,
            experts_norm,
            experts_fc1,
            experts_fc2,
            final_norm,
            val_fc1,
            val_fc2,
            prior_fc1,
            prior_fc2,
            total_params: off,
        }
    }
}

/// Writes a versioned `.cbin` binary checkpoint containing `ModelConfig`, `schema_hash`, and flat LE `f32` weights.
pub fn save_cbin(path: impl AsRef<Path>, cfg: &ModelConfig, weights: &[f32]) -> io::Result<()> {
    cfg.validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let expected = cfg.param_count();
    if weights.len() != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("weight len {} != expected {}", weights.len(), expected),
        ));
    }
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&CBIN_MAGIC)?;
    w.write_all(&CBIN_VERSION.to_le_bytes())?;
    for v in [
        cfg.entity_dim,
        cfg.action_dim,
        cfg.goal_dim,
        cfg.d_model,
        cfg.num_heads,
        cfg.num_experts,
        cfg.value_bins,
        cfg.num_aux_heads,
    ] {
        w.write_all(&(v as u32).to_le_bytes())?;
    }
    w.write_all(&cfg.schema_hash.to_le_bytes())?;
    w.write_all(&(weights.len() as u32).to_le_bytes())?;
    for &f in weights {
        w.write_all(&f.to_le_bytes())?;
    }
    w.flush()
}

/// Reads and validates a `.cbin` checkpoint; if `expected_schema_hash` is `Some`, enforces exact schema match.
pub fn load_cbin(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<(ModelConfig, Vec<f32>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != CBIN_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .cbin magic header (expected CTXC)",
        ));
    }

    let read_u32 = |r: &mut BufReader<File>| -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };

    let version = read_u32(&mut r)?;
    if version != CBIN_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .cbin version {version}, expected {CBIN_VERSION}"),
        ));
    }

    let entity_dim = read_u32(&mut r)? as usize;
    let action_dim = read_u32(&mut r)? as usize;
    let goal_dim = read_u32(&mut r)? as usize;
    let d_model = read_u32(&mut r)? as usize;
    let num_heads = read_u32(&mut r)? as usize;
    let num_experts = read_u32(&mut r)? as usize;
    let value_bins = read_u32(&mut r)? as usize;
    let num_aux_heads = read_u32(&mut r)? as usize;

    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let schema_hash = u64::from_le_bytes(b8);

    if let Some(exp) = expected_schema_hash
        && schema_hash != exp
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("schema_hash mismatch: checkpoint={schema_hash:#018x}, expected={exp:#018x}"),
        ));
    }

    let cfg = ModelConfig {
        entity_dim,
        action_dim,
        goal_dim,
        d_model,
        num_heads,
        num_experts,
        value_bins,
        num_aux_heads,
        schema_hash,
    };
    cfg.validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let count = read_u32(&mut r)? as usize;
    let expected = cfg.param_count();
    if count != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("param_count mismatch: checkpoint={count}, expected={expected}"),
        ));
    }

    let mut raw = vec![0u8; count * 4];
    r.read_exact(&mut raw)?;
    let mut weights = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(4) {
        weights.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((cfg, weights))
}
