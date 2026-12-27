//! Legacy Phoenix Point `PPNN v3` (`1,790,996 B`, `447,746` params) direct weight importer.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use cortex_env::fnv1a_schema_hash;

use crate::config::ModelConfig;
use crate::cpu_net::CpuNet;

pub const PPNN_MAGIC: [u8; 4] = *b"PPNN";
pub const PPNN_V3_VERSION: u32 = 3;
pub const PPNN_V3_PARAMS: usize = 447_746;
pub const PPNN_V3_HEADER_BYTES: usize = 12;
pub const PPNN_V3_FILE_BYTES: usize = PPNN_V3_HEADER_BYTES + PPNN_V3_PARAMS * 4;

/// Exact `ModelConfig` matching Phoenix Point's `PPNN v3` (`TacticalNet` v3) tensor layout.
pub const fn legacy_ppnn_v3_config() -> ModelConfig {
    ModelConfig {
        entity_dim: 80,
        action_dim: 64,
        goal_dim: 16,
        d_model: 128,
        num_heads: 4,
        num_experts: 4,
        value_bins: 51,
        num_aux_heads: 10, // 5 aux_probs + 5 aux_scalars
        schema_hash: fnv1a_schema_hash("ppnn_v3", 80, 64, 16),
    }
}

/// Imports a legacy Phoenix Point `PPNN v3` binary weight file (`1,790,996 B`, `447,746` f32 params)
/// directly into a CortexCore SIMD `CpuNet`.
pub fn import_legacy_ppnn_v3(path: impl AsRef<Path>) -> io::Result<CpuNet> {
    let cfg = legacy_ppnn_v3_config();
    debug_assert_eq!(cfg.param_count(), PPNN_V3_PARAMS);

    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != PPNN_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid legacy PPNN magic header (expected PPNN)",
        ));
    }

    let mut buf4 = [0u8; 4];
    r.read_exact(&mut buf4)?;
    let version = u32::from_le_bytes(buf4);
    if version != PPNN_V3_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported PPNN version {version}, expected {PPNN_V3_VERSION}"),
        ));
    }

    r.read_exact(&mut buf4)?;
    let count = u32::from_le_bytes(buf4) as usize;
    if count != PPNN_V3_PARAMS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected PPNN v3 param count {count}, expected {PPNN_V3_PARAMS}"),
        ));
    }

    let mut raw = vec![0u8; count * 4];
    r.read_exact(&mut raw)?;

    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing bytes in legacy PPNN v3 file",
        ));
    }

    let mut weights = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(4) {
        weights.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    CpuNet::from_weights(cfg, weights).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Writes flat weights in legacy `PPNN v3` wire format (useful for fixtures & interop).
pub fn write_legacy_ppnn_v3(path: impl AsRef<Path>, weights: &[f32]) -> io::Result<()> {
    if weights.len() != PPNN_V3_PARAMS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected {PPNN_V3_PARAMS} weights, got {}", weights.len()),
        ));
    }
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&PPNN_MAGIC)?;
    w.write_all(&PPNN_V3_VERSION.to_le_bytes())?;
    w.write_all(&(PPNN_V3_PARAMS as u32).to_le_bytes())?;
    for &f in weights {
        w.write_all(&f.to_le_bytes())?;
    }
    w.flush()
}
