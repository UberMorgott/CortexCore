//! Clean-room CPU multiresolution spatial `HashGrid` encoder (2D & 3D).
//!
//! Zero external dependencies beyond `cortex_env` (for deterministic `SplitMix64` init),
//! zero `unsafe`, zero integer `%`/`/` in hot loops, exact dense addressing when
//! `(R_l + 1)^D <= T`, and deterministic 31-bit-safe spatial hashing masked with `T - 1`
//! otherwise. Designed to feed directly into `cortex_nn::CpuDenseNet` with 0 steady-state
//! heap allocations.

use cortex_env::SplitMix64;

/// Maximum supported per-level grid resolution (`stride = R + 1 <= 65_535`) so every
/// intermediate hash product stays strictly non-negative inside signed 32-bit integers
/// (guarantees identical bit-exact hashing across CPU `u32` and Burn `i32`/`i64` backends).
pub const MAX_GRID_RESOLUTION: usize = 65_534;

/// Independent clean-room odd prime multipliers (`< 2^15`, so `65535 * P < i32::MAX`).
pub const HASH_P1: u32 = 29_989;
pub const HASH_P2: u32 = 22_543;
pub const HASH_P3: u32 = 18_719;
pub const HASH_MIX: u32 = 26_543;

/// Tile size (in rows) for L1/L2-cache-friendly `level`-outer / `row`-inner encoding.
const ENCODE_ROW_TILE: usize = 256;

/// Configuration for a multiresolution spatial `HashGrid`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HashGridConfig {
    /// Spatial dimensionality (`2` or `3`).
    pub dims: usize,
    /// Number of multiresolution levels (default `8`).
    pub levels: usize,
    /// Feature width per level (default `2`).
    pub features: usize,
    /// Coarsest level cell resolution `R_0` (default `8`; vertices along each axis = `R_0 + 1`).
    pub base_resolution: usize,
    /// Per-level geometric resolution growth factor `R_l = floor(R_0 * growth^l)` (default `2.0`).
    pub growth: f32,
    /// Base-2 log of maximum per-level hash table capacity `T = 1 << log2_capacity` (default `14`).
    pub log2_capacity: u32,
    /// When `true`, applies `C^1` cubic Hermite smoothstep `t^2 * (3 - 2t)` to cell fractions
    /// (useful for smooth SDF normals).
    pub smoothstep: bool,
}

impl Default for HashGridConfig {
    fn default() -> Self {
        Self {
            dims: 3,
            levels: 8,
            features: 2,
            base_resolution: 8,
            growth: 2.0,
            log2_capacity: 14,
            smoothstep: false,
        }
    }
}

/// Precomputed layout metadata for a single multiresolution level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelLayout {
    pub resolution: usize,
    pub max_idx: u32,
    pub stride: u32,
    pub plane_stride: u32,
    pub offset: usize,
    pub entries: usize,
    pub mask: u32,
    pub is_hashed: bool,
}

impl HashGridConfig {
    /// Validates configuration invariants and builds checked per-level table layouts.
    pub fn build_layout(&self) -> Result<(Vec<LevelLayout>, usize), String> {
        if self.dims != 2 && self.dims != 3 {
            return Err(format!("HashGrid dims must be 2 or 3, got {}", self.dims));
        }
        if self.levels == 0 || self.levels > 32 {
            return Err(format!("HashGrid levels must be in 1..=32, got {}", self.levels));
        }
        if self.features == 0 || self.features > 16 {
            return Err(format!(
                "HashGrid features must be in 1..=16, got {}",
                self.features
            ));
        }
        if self.base_resolution == 0 || self.base_resolution > MAX_GRID_RESOLUTION {
            return Err(format!(
                "HashGrid base_resolution must be in 1..={MAX_GRID_RESOLUTION}, got {}",
                self.base_resolution
            ));
        }
        if !self.growth.is_finite() || self.growth < 1.0 {
            return Err(format!(
                "HashGrid growth must be finite and >= 1.0, got {}",
                self.growth
            ));
        }
        if self.log2_capacity == 0 || self.log2_capacity > 24 {
            return Err(format!(
                "HashGrid log2_capacity must be in 1..=24, got {}",
                self.log2_capacity
            ));
        }

        let capacity = 1usize << self.log2_capacity;
        let mask = (capacity - 1) as u32;
        let mut levels = Vec::with_capacity(self.levels);
        let mut offset = 0usize;

        for l in 0..self.levels {
            let scaled = (self.base_resolution as f64) * (self.growth as f64).powi(l as i32);
            if !scaled.is_finite() || scaled > MAX_GRID_RESOLUTION as f64 {
                return Err(format!(
                    "HashGrid level {l} resolution ({scaled}) exceeds MAX_GRID_RESOLUTION ({MAX_GRID_RESOLUTION})"
                ));
            }
            let resolution = (scaled.floor() as usize).max(1);
            let stride = resolution + 1;
            let dense = checked_pow_usize(stride, self.dims);
            let (is_hashed, entries) = match dense {
                Some(n) if n <= capacity => (false, n),
                _ => (true, capacity),
            };
            let next_offset = offset
                .checked_add(entries)
                .ok_or_else(|| "HashGrid total_entries overflow".to_string())?;
            if next_offset > i32::MAX as usize {
                return Err(format!(
                    "HashGrid total_entries ({next_offset}) exceeds i32::MAX"
                ));
            }
            let stride_u32 = stride as u32;
            let plane_stride = if self.dims == 3 && !is_hashed {
                stride_u32.checked_mul(stride_u32).unwrap_or(0)
            } else {
                0
            };
            levels.push(LevelLayout {
                resolution,
                max_idx: (resolution - 1) as u32,
                stride: stride_u32,
                plane_stride,
                offset,
                entries,
                mask: if is_hashed { mask } else { 0 },
                is_hashed,
            });
            offset = next_offset;
        }

        let _ = offset
            .checked_mul(self.features)
            .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
            .ok_or_else(|| "HashGrid FP32 table byte length overflow".to_string())?;

        Ok((levels, offset))
    }

    #[inline]
    pub const fn output_dim(&self) -> usize {
        self.levels * self.features
    }

    /// Exact FP32 embedding table size in bytes.
    pub fn table_bytes(&self) -> Result<usize, String> {
        let (_, total_entries) = self.build_layout()?;
        Ok(total_entries * self.features * core::mem::size_of::<f32>())
    }
}

#[inline]
fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.checked_mul(base)?;
    }
    Some(acc)
}

/// Deterministic 31-bit-safe spatial hash mixer (0 integer `%`, bit-identical on `u32`/`i32`/`i64`).
#[inline(always)]
pub const fn mix_hash_u32(h: u32, mask: u32) -> u32 {
    let h = h ^ (h >> 11);
    let h = ((h & 0xFFFF).wrapping_mul(HASH_MIX)) ^ (h >> 16);
    h & mask
}

#[inline(always)]
pub const fn hash2d_u32(ix: u32, iy: u32, mask: u32) -> u32 {
    mix_hash_u32(ix.wrapping_mul(HASH_P1) ^ iy.wrapping_mul(HASH_P2), mask)
}

#[inline(always)]
pub const fn hash3d_u32(ix: u32, iy: u32, iz: u32, mask: u32) -> u32 {
    mix_hash_u32(
        ix.wrapping_mul(HASH_P1) ^ iy.wrapping_mul(HASH_P2) ^ iz.wrapping_mul(HASH_P3),
        mask,
    )
}

#[inline(always)]
fn apply_interp<const SMOOTH: bool>(t: f32) -> f32 {
    if SMOOTH {
        t * t * (3.0 - 2.0 * t)
    } else {
        t
    }
}

/// Zero-allocation CPU multiresolution `HashGrid` encoder.
#[derive(Debug, Clone)]
pub struct CpuHashGrid {
    config: HashGridConfig,
    levels: Box<[LevelLayout]>,
    total_entries: usize,
    table: Box<[f32]>,
}

impl CpuHashGrid {
    /// Constructs a `CpuHashGrid` from a flat `[total_entries * features]` FP32 embedding table.
    pub fn from_table(config: HashGridConfig, table: &[f32]) -> Result<Self, String> {
        let (levels, total_entries) = config.build_layout()?;
        let expected = total_entries * config.features;
        if table.len() != expected {
            return Err(format!(
                "HashGrid table length mismatch: got {}, expected {expected}",
                table.len()
            ));
        }
        if !table.iter().all(|v| v.is_finite()) {
            return Err("HashGrid table contains non-finite FP32 value".into());
        }
        Ok(Self {
            config,
            levels: levels.into_boxed_slice(),
            total_entries,
            table: Box::<[f32]>::from(table),
        })
    }

    /// Deterministic uniform initialization in `[-init_scale, init_scale]`.
    pub fn deterministic_init(
        config: HashGridConfig,
        seed: u64,
        init_scale: f32,
    ) -> Result<Self, String> {
        if !init_scale.is_finite() || init_scale < 0.0 {
            return Err(format!("invalid init_scale: {init_scale}"));
        }
        let (levels, total_entries) = config.build_layout()?;
        let mut rng = SplitMix64::new(seed);
        let mut table = Vec::with_capacity(total_entries * config.features);
        for _ in 0..(total_entries * config.features) {
            table.push((rng.next_f32() * 2.0 - 1.0) * init_scale);
        }
        Ok(Self {
            config,
            levels: levels.into_boxed_slice(),
            total_entries,
            table: table.into_boxed_slice(),
        })
    }

    #[inline]
    pub const fn config(&self) -> &HashGridConfig {
        &self.config
    }

    #[inline]
    pub fn levels(&self) -> &[LevelLayout] {
        &self.levels
    }

    #[inline]
    pub const fn total_entries(&self) -> usize {
        self.total_entries
    }

    #[inline]
    pub const fn output_dim(&self) -> usize {
        self.config.output_dim()
    }

    #[inline]
    pub fn table(&self) -> &[f32] {
        &self.table
    }

    /// Resident FP32 embedding table bytes.
    #[inline]
    pub fn table_bytes(&self) -> usize {
        self.table.len() * core::mem::size_of::<f32>()
    }

    /// Zero-allocation forward encoding: maps normalized coordinates `coords[..rows * dims]` in
    /// `[0.0, 1.0]^D` into `out[..rows * levels * features]`.
    ///
    /// Shared finite-domain contract with `HashGridBurn::try_forward`: every coordinate must be
    /// finite and within `[0.0, 1.0]` (`NaN`, `±Inf`, `< 0.0`, and `> 1.0` return `Err`).
    pub fn encode_into(&self, coords: &[f32], rows: usize, out: &mut [f32]) -> Result<(), String> {
        let dims = self.config.dims;
        let out_dim = self.output_dim();
        let need_in = rows
            .checked_mul(dims)
            .ok_or_else(|| "rows * dims overflow".to_string())?;
        if coords.len() < need_in {
            return Err(format!(
                "coords slice too short: {} < rows*dims={need_in}",
                coords.len()
            ));
        }
        let need_out = rows
            .checked_mul(out_dim)
            .ok_or_else(|| "rows * output_dim overflow".to_string())?;
        if out.len() < need_out {
            return Err(format!(
                "out slice too short: {} < rows*output_dim={need_out}",
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(());
        }

        let in_sl = &coords[..need_in];
        // Branchless vectorized finiteness + [0.0, 1.0] bounds check (NaN fails both comparisons).
        let mut all_valid = true;
        for &v in in_sl {
            all_valid &= (0.0..=1.0).contains(&v);
        }
        if !all_valid {
            return Err("HashGrid coordinates must be finite and in [0.0, 1.0]".into());
        }

        let out_sl = &mut out[..need_out];
        match (dims, self.config.features, self.config.smoothstep) {
            (2, 2, false) => self.encode_2d_f2::<false>(in_sl, rows, out_sl),
            (2, 2, true) => self.encode_2d_f2::<true>(in_sl, rows, out_sl),
            (3, 2, false) => self.encode_3d_f2::<false>(in_sl, rows, out_sl),
            (3, 2, true) => self.encode_3d_f2::<true>(in_sl, rows, out_sl),
            (2, _, false) => self.encode_2d_generic::<false>(in_sl, rows, out_sl),
            (2, _, true) => self.encode_2d_generic::<true>(in_sl, rows, out_sl),
            (3, _, false) => self.encode_3d_generic::<false>(in_sl, rows, out_sl),
            (3, _, true) => self.encode_3d_generic::<true>(in_sl, rows, out_sl),
            _ => unreachable!("validated dims in {{2, 3}}"),
        }
        Ok(())
    }

    fn encode_2d_f2<const SMOOTH: bool>(&self, coords: &[f32], rows: usize, out: &mut [f32]) {
        let out_dim = self.output_dim();
        let pairs = self.table.as_chunks::<2>().0;
        let coord_pairs = coords.as_chunks::<2>().0;

        let mut row_start = 0usize;
        while row_start < rows {
            let chunk = (rows - row_start).min(ENCODE_ROW_TILE);
            let c_tile = &coord_pairs[row_start..row_start + chunk];
            let o_tile = &mut out[row_start * out_dim..(row_start + chunk) * out_dim];

            for (l_idx, lv) in self.levels.iter().enumerate() {
                let res_f = lv.resolution as f32;
                let max_idx = lv.max_idx;
                let tbl = &pairs[lv.offset..lv.offset + lv.entries];
                let f_off = l_idx * 2;

                if !lv.is_hashed {
                    let stride = lv.stride;
                    for (r, &[x, y]) in c_tile.iter().enumerate() {
                        let px = x * res_f;
                        let py = y * res_f;
                        let ix0 = (px as u32).min(max_idx);
                        let iy0 = (py as u32).min(max_idx);
                        let fx = apply_interp::<SMOOTH>(px - ix0 as f32);
                        let fy = apply_interp::<SMOOTH>(py - iy0 as f32);
                        let w0x = 1.0 - fx;
                        let w0y = 1.0 - fy;

                        let row0 = (ix0 * stride + iy0) as usize;
                        let row1 = row0 + stride as usize;
                        let v00 = tbl[row0];
                        let v01 = tbl[row0 + 1];
                        let v10 = tbl[row1];
                        let v11 = tbl[row1 + 1];

                        let w00 = w0x * w0y;
                        let w01 = w0x * fy;
                        let w10 = fx * w0y;
                        let w11 = fx * fy;
                        let dst = &mut o_tile[r * out_dim + f_off..r * out_dim + f_off + 2];
                        dst[0] = v00[0] * w00 + v01[0] * w01 + v10[0] * w10 + v11[0] * w11;
                        dst[1] = v00[1] * w00 + v01[1] * w01 + v10[1] * w10 + v11[1] * w11;
                    }
                } else {
                    let mask = lv.mask;
                    for (r, &[x, y]) in c_tile.iter().enumerate() {
                        let px = x * res_f;
                        let py = y * res_f;
                        let ix0 = (px as u32).min(max_idx);
                        let iy0 = (py as u32).min(max_idx);
                        let fx = apply_interp::<SMOOTH>(px - ix0 as f32);
                        let fy = apply_interp::<SMOOTH>(py - iy0 as f32);
                        let w0x = 1.0 - fx;
                        let w0y = 1.0 - fy;

                        let hx0 = ix0.wrapping_mul(HASH_P1);
                        let hx1 = hx0.wrapping_add(HASH_P1);
                        let hy0 = iy0.wrapping_mul(HASH_P2);
                        let hy1 = hy0.wrapping_add(HASH_P2);

                        let v00 = tbl[mix_hash_u32(hx0 ^ hy0, mask) as usize];
                        let v01 = tbl[mix_hash_u32(hx0 ^ hy1, mask) as usize];
                        let v10 = tbl[mix_hash_u32(hx1 ^ hy0, mask) as usize];
                        let v11 = tbl[mix_hash_u32(hx1 ^ hy1, mask) as usize];

                        let w00 = w0x * w0y;
                        let w01 = w0x * fy;
                        let w10 = fx * w0y;
                        let w11 = fx * fy;
                        let dst = &mut o_tile[r * out_dim + f_off..r * out_dim + f_off + 2];
                        dst[0] = v00[0] * w00 + v01[0] * w01 + v10[0] * w10 + v11[0] * w11;
                        dst[1] = v00[1] * w00 + v01[1] * w01 + v10[1] * w10 + v11[1] * w11;
                    }
                }
            }
            row_start += chunk;
        }
    }

    fn encode_3d_f2<const SMOOTH: bool>(&self, coords: &[f32], rows: usize, out: &mut [f32]) {
        let out_dim = self.output_dim();
        let pairs = self.table.as_chunks::<2>().0;
        let coord_triples = coords.as_chunks::<3>().0;

        let mut row_start = 0usize;
        while row_start < rows {
            let chunk = (rows - row_start).min(ENCODE_ROW_TILE);
            let c_tile = &coord_triples[row_start..row_start + chunk];
            let o_tile = &mut out[row_start * out_dim..(row_start + chunk) * out_dim];

            for (l_idx, lv) in self.levels.iter().enumerate() {
                let res_f = lv.resolution as f32;
                let max_idx = lv.max_idx;
                let tbl = &pairs[lv.offset..lv.offset + lv.entries];
                let f_off = l_idx * 2;

                if !lv.is_hashed {
                    let stride = lv.stride;
                    let plane = lv.plane_stride;
                    for (r, &[x, y, z]) in c_tile.iter().enumerate() {
                        let px = x * res_f;
                        let py = y * res_f;
                        let pz = z * res_f;
                        let ix0 = (px as u32).min(max_idx);
                        let iy0 = (py as u32).min(max_idx);
                        let iz0 = (pz as u32).min(max_idx);
                        let fx = apply_interp::<SMOOTH>(px - ix0 as f32);
                        let fy = apply_interp::<SMOOTH>(py - iy0 as f32);
                        let fz = apply_interp::<SMOOTH>(pz - iz0 as f32);
                        let w0x = 1.0 - fx;
                        let w0y = 1.0 - fy;
                        let w0z = 1.0 - fz;

                        let p00 = (ix0 * plane + iy0 * stride + iz0) as usize;
                        let p01 = p00 + stride as usize;
                        let p10 = p00 + plane as usize;
                        let p11 = p10 + stride as usize;

                        let v000 = tbl[p00];
                        let v001 = tbl[p00 + 1];
                        let v010 = tbl[p01];
                        let v011 = tbl[p01 + 1];
                        let v100 = tbl[p10];
                        let v101 = tbl[p10 + 1];
                        let v110 = tbl[p11];
                        let v111 = tbl[p11 + 1];

                        let w00 = w0x * w0y;
                        let w01 = w0x * fy;
                        let w10 = fx * w0y;
                        let w11 = fx * fy;
                        let dst = &mut o_tile[r * out_dim + f_off..r * out_dim + f_off + 2];
                        dst[0] = (v000[0] * w0z + v001[0] * fz) * w00
                            + (v010[0] * w0z + v011[0] * fz) * w01
                            + (v100[0] * w0z + v101[0] * fz) * w10
                            + (v110[0] * w0z + v111[0] * fz) * w11;
                        dst[1] = (v000[1] * w0z + v001[1] * fz) * w00
                            + (v010[1] * w0z + v011[1] * fz) * w01
                            + (v100[1] * w0z + v101[1] * fz) * w10
                            + (v110[1] * w0z + v111[1] * fz) * w11;
                    }
                } else {
                    let mask = lv.mask;
                    for (r, &[x, y, z]) in c_tile.iter().enumerate() {
                        let px = x * res_f;
                        let py = y * res_f;
                        let pz = z * res_f;
                        let ix0 = (px as u32).min(max_idx);
                        let iy0 = (py as u32).min(max_idx);
                        let iz0 = (pz as u32).min(max_idx);
                        let fx = apply_interp::<SMOOTH>(px - ix0 as f32);
                        let fy = apply_interp::<SMOOTH>(py - iy0 as f32);
                        let fz = apply_interp::<SMOOTH>(pz - iz0 as f32);
                        let w0x = 1.0 - fx;
                        let w0y = 1.0 - fy;
                        let w0z = 1.0 - fz;

                        let hx0 = ix0.wrapping_mul(HASH_P1);
                        let hx1 = hx0.wrapping_add(HASH_P1);
                        let hy0 = iy0.wrapping_mul(HASH_P2);
                        let hy1 = hy0.wrapping_add(HASH_P2);
                        let hz0 = iz0.wrapping_mul(HASH_P3);
                        let hz1 = hz0.wrapping_add(HASH_P3);

                        let h00 = hx0 ^ hy0;
                        let h01 = hx0 ^ hy1;
                        let h10 = hx1 ^ hy0;
                        let h11 = hx1 ^ hy1;

                        let v000 = tbl[mix_hash_u32(h00 ^ hz0, mask) as usize];
                        let v001 = tbl[mix_hash_u32(h00 ^ hz1, mask) as usize];
                        let v010 = tbl[mix_hash_u32(h01 ^ hz0, mask) as usize];
                        let v011 = tbl[mix_hash_u32(h01 ^ hz1, mask) as usize];
                        let v100 = tbl[mix_hash_u32(h10 ^ hz0, mask) as usize];
                        let v101 = tbl[mix_hash_u32(h10 ^ hz1, mask) as usize];
                        let v110 = tbl[mix_hash_u32(h11 ^ hz0, mask) as usize];
                        let v111 = tbl[mix_hash_u32(h11 ^ hz1, mask) as usize];

                        let w00 = w0x * w0y;
                        let w01 = w0x * fy;
                        let w10 = fx * w0y;
                        let w11 = fx * fy;
                        let dst = &mut o_tile[r * out_dim + f_off..r * out_dim + f_off + 2];
                        dst[0] = (v000[0] * w0z + v001[0] * fz) * w00
                            + (v010[0] * w0z + v011[0] * fz) * w01
                            + (v100[0] * w0z + v101[0] * fz) * w10
                            + (v110[0] * w0z + v111[0] * fz) * w11;
                        dst[1] = (v000[1] * w0z + v001[1] * fz) * w00
                            + (v010[1] * w0z + v011[1] * fz) * w01
                            + (v100[1] * w0z + v101[1] * fz) * w10
                            + (v110[1] * w0z + v111[1] * fz) * w11;
                    }
                }
            }
            row_start += chunk;
        }
    }

    fn encode_2d_generic<const SMOOTH: bool>(&self, coords: &[f32], rows: usize, out: &mut [f32]) {
        let f = self.config.features;
        let out_dim = self.output_dim();
        let coord_pairs = coords.as_chunks::<2>().0;

        for (r, &[x, y]) in coord_pairs.iter().take(rows).enumerate() {
            let out_row = &mut out[r * out_dim..(r + 1) * out_dim];
            for (l_idx, lv) in self.levels.iter().enumerate() {
                let res_f = lv.resolution as f32;
                let px = x * res_f;
                let py = y * res_f;
                let ix0 = (px as u32).min(lv.max_idx);
                let iy0 = (py as u32).min(lv.max_idx);
                let fx = apply_interp::<SMOOTH>(px - ix0 as f32);
                let fy = apply_interp::<SMOOTH>(py - iy0 as f32);
                let w0x = 1.0 - fx;
                let w0y = 1.0 - fy;
                let (w00, w01, w10, w11) = (w0x * w0y, w0x * fy, fx * w0y, fx * fy);

                let (c00, c01, c10, c11) = if !lv.is_hashed {
                    let row0 = (ix0 * lv.stride + iy0) as usize;
                    let row1 = row0 + lv.stride as usize;
                    (row0, row0 + 1, row1, row1 + 1)
                } else {
                    let hx0 = ix0.wrapping_mul(HASH_P1);
                    let hx1 = hx0.wrapping_add(HASH_P1);
                    let hy0 = iy0.wrapping_mul(HASH_P2);
                    let hy1 = hy0.wrapping_add(HASH_P2);
                    (
                        mix_hash_u32(hx0 ^ hy0, lv.mask) as usize,
                        mix_hash_u32(hx0 ^ hy1, lv.mask) as usize,
                        mix_hash_u32(hx1 ^ hy0, lv.mask) as usize,
                        mix_hash_u32(hx1 ^ hy1, lv.mask) as usize,
                    )
                };

                let base = lv.offset * f;
                let tbl = &self.table[base..base + lv.entries * f];
                let dst = &mut out_row[l_idx * f..(l_idx + 1) * f];
                let s00 = &tbl[c00 * f..(c00 + 1) * f];
                let s01 = &tbl[c01 * f..(c01 + 1) * f];
                let s10 = &tbl[c10 * f..(c10 + 1) * f];
                let s11 = &tbl[c11 * f..(c11 + 1) * f];
                for k in 0..f {
                    dst[k] = s00[k] * w00 + s01[k] * w01 + s10[k] * w10 + s11[k] * w11;
                }
            }
        }
    }

    fn encode_3d_generic<const SMOOTH: bool>(&self, coords: &[f32], rows: usize, out: &mut [f32]) {
        let f = self.config.features;
        let out_dim = self.output_dim();
        let coord_triples = coords.as_chunks::<3>().0;

        for (r, &[x, y, z]) in coord_triples.iter().take(rows).enumerate() {
            let out_row = &mut out[r * out_dim..(r + 1) * out_dim];
            for (l_idx, lv) in self.levels.iter().enumerate() {
                let res_f = lv.resolution as f32;
                let px = x * res_f;
                let py = y * res_f;
                let pz = z * res_f;
                let ix0 = (px as u32).min(lv.max_idx);
                let iy0 = (py as u32).min(lv.max_idx);
                let iz0 = (pz as u32).min(lv.max_idx);
                let fx = apply_interp::<SMOOTH>(px - ix0 as f32);
                let fy = apply_interp::<SMOOTH>(py - iy0 as f32);
                let fz = apply_interp::<SMOOTH>(pz - iz0 as f32);
                let (w0x, w0y, w0z) = (1.0 - fx, 1.0 - fy, 1.0 - fz);
                let (w00, w01, w10, w11) = (w0x * w0y, w0x * fy, fx * w0y, fx * fy);

                let idx: [usize; 8] = if !lv.is_hashed {
                    let p00 = (ix0 * lv.plane_stride + iy0 * lv.stride + iz0) as usize;
                    let p01 = p00 + lv.stride as usize;
                    let p10 = p00 + lv.plane_stride as usize;
                    let p11 = p10 + lv.stride as usize;
                    [p00, p00 + 1, p01, p01 + 1, p10, p10 + 1, p11, p11 + 1]
                } else {
                    let hx0 = ix0.wrapping_mul(HASH_P1);
                    let hx1 = hx0.wrapping_add(HASH_P1);
                    let hy0 = iy0.wrapping_mul(HASH_P2);
                    let hy1 = hy0.wrapping_add(HASH_P2);
                    let hz0 = iz0.wrapping_mul(HASH_P3);
                    let hz1 = hz0.wrapping_add(HASH_P3);
                    let (h00, h01, h10, h11) = (hx0 ^ hy0, hx0 ^ hy1, hx1 ^ hy0, hx1 ^ hy1);
                    [
                        mix_hash_u32(h00 ^ hz0, lv.mask) as usize,
                        mix_hash_u32(h00 ^ hz1, lv.mask) as usize,
                        mix_hash_u32(h01 ^ hz0, lv.mask) as usize,
                        mix_hash_u32(h01 ^ hz1, lv.mask) as usize,
                        mix_hash_u32(h10 ^ hz0, lv.mask) as usize,
                        mix_hash_u32(h10 ^ hz1, lv.mask) as usize,
                        mix_hash_u32(h11 ^ hz0, lv.mask) as usize,
                        mix_hash_u32(h11 ^ hz1, lv.mask) as usize,
                    ]
                };

                let base = lv.offset * f;
                let tbl = &self.table[base..base + lv.entries * f];
                let dst = &mut out_row[l_idx * f..(l_idx + 1) * f];
                let s000 = &tbl[idx[0] * f..(idx[0] + 1) * f];
                let s001 = &tbl[idx[1] * f..(idx[1] + 1) * f];
                let s010 = &tbl[idx[2] * f..(idx[2] + 1) * f];
                let s011 = &tbl[idx[3] * f..(idx[3] + 1) * f];
                let s100 = &tbl[idx[4] * f..(idx[4] + 1) * f];
                let s101 = &tbl[idx[5] * f..(idx[5] + 1) * f];
                let s110 = &tbl[idx[6] * f..(idx[6] + 1) * f];
                let s111 = &tbl[idx[7] * f..(idx[7] + 1) * f];
                for k in 0..f {
                    dst[k] = (s000[k] * w0z + s001[k] * fz) * w00
                        + (s010[k] * w0z + s011[k] * fz) * w01
                        + (s100[k] * w0z + s101[k] * fz) * w10
                        + (s110[k] * w0z + s111[k] * fz) * w11;
                }
            }
        }
    }
}

/// Maximum number of dyadic Fourier frequencies supported (`pi * 2^0 .. pi * 2^15`).
pub const MAX_FOURIER_FREQS: usize = 16;

/// Validates Fourier encoder dimensions (`dims >= 1`, `num_freqs in 1..=16`) and returns
/// checked `(out_dim, need_in, need_out)` products. Shared identically by CPU and Burn encoders.
pub fn validate_fourier_shape(
    rows: usize,
    dims: usize,
    num_freqs: usize,
) -> Result<(usize, usize, usize), String> {
    if dims == 0 {
        return Err("Fourier dims must be >= 1, got 0".into());
    }
    if num_freqs == 0 || num_freqs > MAX_FOURIER_FREQS {
        return Err(format!(
            "num_freqs must be in 1..={MAX_FOURIER_FREQS}, got {num_freqs}"
        ));
    }
    let out_dim = dims
        .checked_mul(num_freqs)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "Fourier out_dim overflow".to_string())?;
    let need_in = rows
        .checked_mul(dims)
        .ok_or_else(|| "Fourier rows * dims overflow".to_string())?;
    let need_out = rows
        .checked_mul(out_dim)
        .ok_or_else(|| "Fourier rows * out_dim overflow".to_string())?;
    Ok((out_dim, need_in, need_out))
}

/// Zero-allocation dyadic Fourier coordinate encoder (`sin`/`cos` at `pi * 2^k`, `k in 0..num_freqs`).
/// Emits `[rows, dims * num_freqs * 2]` ordered `[coord_0: (sin f0, cos f0, ...), coord_1: ...]`.
pub fn encode_fourier_into(
    coords: &[f32],
    rows: usize,
    dims: usize,
    num_freqs: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let (out_dim, need_in, need_out) = validate_fourier_shape(rows, dims, num_freqs)?;
    if coords.len() < need_in || out.len() < need_out {
        return Err("Fourier encoder slice too short".into());
    }
    if rows == 0 {
        return Ok(());
    }
    let mut freqs = [0.0f32; MAX_FOURIER_FREQS];
    for (k, slot) in freqs.iter_mut().take(num_freqs).enumerate() {
        *slot = core::f32::consts::PI * ((1u32 << k) as f32);
    }

    for r in 0..rows {
        let src = &coords[r * dims..(r + 1) * dims];
        let dst = &mut out[r * out_dim..(r + 1) * out_dim];
        let mut o = 0usize;
        for &c in src {
            for &freq in &freqs[..num_freqs] {
                let (s, cs) = (c * freq).sin_cos();
                dst[o] = s;
                dst[o + 1] = cs;
                o += 2;
            }
        }
    }
    Ok(())
}
