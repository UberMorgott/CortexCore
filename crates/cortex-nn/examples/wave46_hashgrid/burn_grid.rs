//! Differentiable Burn 0.21 `HashGridBurn<B>` + `HashGridMlpBurn<B>` matching `CpuHashGrid`.
//!
//! Uses a single trainable flattened `Param<Tensor<B, 2>>` (`[total_entries, features]`),
//! a single batched `table.select(0, grand_idx)` gather across all levels/corners (so backward
//! runs a single `float_select_add` scatter-sum that accurately accumulates colliding/repeated
//! vertex gradients with zero float atomics), and differentiable bilinear/trilinear interpolation
//! weights (supporting exact `dL/d(coords)`, including one-sided endpoint derivatives at `0.0`
//! and `1.0`).
//!
//! Shared finite-domain contract with `CpuHashGrid::encode_into`: coordinates MUST be finite and
//! in `[0.0, 1.0]^D` (`NaN`, `±Inf`, `< 0.0`, and `> 1.0` are rejected via `Err` in `try_forward`
//! and panic in `forward`). All coordinate/index arithmetic is forced to `DType::F32` before
//! multiplication, floor, and integer conversion so BF16/FP16 backends can never round `max_idx`
//! upward into an out-of-bounds dense gather index.
//!
//! Backend scope note: Wave 46D training benchmarks target `burn-ndarray` (CPU). On GPU
//! `burn-cubecl`, `select_assign` backward currently scales serially per feature on large batches.

use burn_core as burn;
use burn_core::module::{Module, Param};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{DType, ElementConversion, FloatDType, Int, Tensor, TensorData};
use cortex_nn::DenseMlp;

use super::grid::{
    CpuHashGrid, HASH_MIX, HASH_P1, HASH_P2, HASH_P3, HashGridConfig, LevelLayout,
    validate_fourier_shape,
};

#[inline]
fn dtype_to_float_dtype(dt: DType) -> FloatDType {
    match dt {
        DType::F64 => FloatDType::F64,
        DType::F32 => FloatDType::F32,
        DType::Flex32 => FloatDType::Flex32,
        DType::F16 => FloatDType::F16,
        DType::BF16 => FloatDType::BF16,
        _ => FloatDType::F32,
    }
}

#[inline]
fn smoothstep_tensor<B: Backend>(t: Tensor<B, 1>) -> Tensor<B, 1> {
    let t2 = t.clone() * t.clone();
    t2 * (t.neg() * 2.0 + 3.0)
}

#[inline]
fn mix_hash_burn<B: Backend>(h: Tensor<B, 1, Int>, mask: u32) -> Tensor<B, 1, Int> {
    let h_s11 = h
        .clone()
        .bitwise_right_shift_scalar(11i32.elem::<B::IntElem>());
    let h = h.bitwise_xor(h_s11);
    let lo = h
        .clone()
        .bitwise_and_scalar(0xFFFFi32.elem::<B::IntElem>())
        .mul_scalar((HASH_MIX as i32).elem::<B::IntElem>());
    let hi = h.bitwise_right_shift_scalar(16i32.elem::<B::IntElem>());
    lo.bitwise_xor(hi)
        .bitwise_and_scalar((mask as i32).elem::<B::IntElem>())
}

/// Trainable Burn multiresolution `HashGrid` backed by a single flat `Param<Tensor<B, 2>>`.
#[derive(Module, Debug)]
pub struct HashGridBurn<B: Backend> {
    #[module(skip)]
    pub config: HashGridConfig,
    #[module(skip)]
    pub levels: Vec<LevelLayout>,
    #[module(skip)]
    pub total_entries: usize,
    /// Flattened trainable embedding table `[total_entries, features]`.
    pub table: Param<Tensor<B, 2>>,
}

impl<B: Backend> HashGridBurn<B> {
    /// Deterministic uniform initialization matching [`CpuHashGrid::deterministic_init`].
    pub fn new_seeded(
        config: HashGridConfig,
        seed: u64,
        init_scale: f32,
        device: &B::Device,
    ) -> Result<Self, String> {
        let cpu = CpuHashGrid::deterministic_init(config, seed, init_scale)?;
        Ok(Self::from_cpu(&cpu, device))
    }

    /// Creates a trainable Burn grid initialized from an existing [`CpuHashGrid`].
    pub fn from_cpu(cpu: &CpuHashGrid, device: &B::Device) -> Self {
        let config = *cpu.config();
        let levels = cpu.levels().to_vec();
        let total_entries = cpu.total_entries();
        let tensor = Tensor::<B, 2>::from_data(
            TensorData::new(cpu.table().to_vec(), [total_entries, config.features]),
            device,
        )
        .require_grad();
        Self {
            config,
            levels,
            total_entries,
            table: Param::from_tensor(tensor),
        }
    }

    /// Exports the current embedding table to a zero-alloc [`CpuHashGrid`].
    pub fn to_cpu(&self) -> Result<CpuHashGrid, String> {
        let val = self.table.val();
        let val_f32 = if val.dtype() == DType::F32 {
            val
        } else {
            val.cast(FloatDType::F32)
        };
        let data = val_f32
            .into_data()
            .to_vec::<f32>()
            .map_err(|e| format!("HashGridBurn::to_cpu failed: {e:?}"))?;
        CpuHashGrid::from_table(self.config, &data)
    }

    /// Checked differentiable multiresolution encoding `[rows, dims]` -> `[rows, levels * features]`.
    ///
    /// Enforces the exact same finite `[0.0, 1.0]^D` domain contract as [`CpuHashGrid::encode_into`],
    /// guards empty batches (`rows == 0`) before any gather/scatter op, and forces FP32 coordinate
    /// and index arithmetic so BF16/FP16 backends can never produce OOB dense indices.
    pub fn try_forward(&self, coords: Tensor<B, 2>) -> Result<Tensor<B, 2>, String> {
        let [n, dims] = coords.dims();
        if dims != self.config.dims {
            return Err(format!(
                "HashGridBurn::forward coords dim mismatch: got {dims}, expected {}",
                self.config.dims
            ));
        }
        let l_count = self.levels.len();
        let f = self.config.features;
        let out_dim = l_count
            .checked_mul(f)
            .ok_or_else(|| "HashGridBurn output_dim overflow".to_string())?;
        let table = self.table.val();
        let table_dt = table.dtype();

        if n == 0 {
            let z = Tensor::<B, 2>::zeros([0, out_dim], &coords.device());
            return Ok(if z.dtype() == table_dt {
                z
            } else {
                z.cast(dtype_to_float_dtype(table_dt))
            });
        }

        // Force FP32 coordinate/index math so BF16/FP16 can never round max_idx upward to OOB.
        let coords_f32 = if coords.dtype() == DType::F32 {
            coords
        } else {
            coords.cast(FloatDType::F32)
        };

        // Validate finite [0.0, 1.0] domain on detached FP32 coords without clamping the autodiff
        // tensor (so exact one-sided endpoint derivatives at 0.0 and 1.0 are preserved).
        let c_det = coords_f32.clone().detach();
        let in_domain = c_det
            .clone()
            .greater_equal_elem(0.0f32)
            .bool_and(c_det.lower_equal_elem(1.0f32));
        if !in_domain.all().into_scalar().elem::<bool>() {
            return Err("HashGrid coordinates must be finite and in [0.0, 1.0]".into());
        }

        let corners = 1usize << dims;
        let x = coords_f32.clone().slice([0..n, 0..1]).reshape([n]);
        let y = coords_f32.clone().slice([0..n, 1..2]).reshape([n]);
        let z_opt = (dims == 3).then(|| coords_f32.slice([0..n, 2..3]).reshape([n]));

        let mut all_indices: Vec<Tensor<B, 1, Int>> = Vec::with_capacity(l_count * corners);
        let mut all_weights: Vec<Tensor<B, 1>> = Vec::with_capacity(l_count * corners);

        let zero_int = 0i32.elem::<B::IntElem>();
        let one_int = 1i32.elem::<B::IntElem>();
        let p1_int = (HASH_P1 as i32).elem::<B::IntElem>();
        let p2_int = (HASH_P2 as i32).elem::<B::IntElem>();
        let p3_int = (HASH_P3 as i32).elem::<B::IntElem>();

        for lv in &self.levels {
            let res_f = lv.resolution as f32;
            let max_f = lv.max_idx as f32;
            let max_int = (lv.max_idx as i32).elem::<B::IntElem>();
            let off_int = (lv.offset as i32).elem::<B::IntElem>();

            let px = x.clone() * res_f;
            let ix0_f = px.clone().detach().floor().clamp(0.0, max_f);
            let ix0 = ix0_f.clone().int().clamp(zero_int, max_int);
            let fx = px - ix0_f;
            let fx = if self.config.smoothstep {
                smoothstep_tensor(fx)
            } else {
                fx
            };
            let w0x = fx.clone().neg() + 1.0;

            let py = y.clone() * res_f;
            let iy0_f = py.clone().detach().floor().clamp(0.0, max_f);
            let iy0 = iy0_f.clone().int().clamp(zero_int, max_int);
            let iy1 = iy0.clone().add_scalar(one_int);
            let fy = py - iy0_f;
            let fy = if self.config.smoothstep {
                smoothstep_tensor(fy)
            } else {
                fy
            };
            let w0y = fy.clone().neg() + 1.0;

            let w00 = w0x.clone() * w0y.clone();
            let w01 = w0x * fy.clone();
            let w10 = fx.clone() * w0y;
            let w11 = fx * fy;

            if dims == 2 {
                if !lv.is_hashed {
                    let stride_int = (lv.stride as i32).elem::<B::IntElem>();
                    let r0 = ix0.mul_scalar(stride_int).add_scalar(off_int);
                    let r1 = r0.clone().add_scalar(stride_int);
                    all_indices.push(r0.clone() + iy0.clone());
                    all_indices.push(r0 + iy1.clone());
                    all_indices.push(r1.clone() + iy0);
                    all_indices.push(r1 + iy1);
                } else {
                    let hx0 = ix0.mul_scalar(p1_int);
                    let hx1 = hx0.clone().add_scalar(p1_int);
                    let hy0 = iy0.mul_scalar(p2_int);
                    let hy1 = hy0.clone().add_scalar(p2_int);
                    all_indices.push(
                        mix_hash_burn(hx0.clone().bitwise_xor(hy0.clone()), lv.mask)
                            .add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(hx0.bitwise_xor(hy1.clone()), lv.mask).add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(hx1.clone().bitwise_xor(hy0), lv.mask).add_scalar(off_int),
                    );
                    all_indices
                        .push(mix_hash_burn(hx1.bitwise_xor(hy1), lv.mask).add_scalar(off_int));
                }
                all_weights.push(w00);
                all_weights.push(w01);
                all_weights.push(w10);
                all_weights.push(w11);
            } else {
                let z = z_opt.as_ref().expect("3D z tensor");
                let pz = z.clone() * res_f;
                let iz0_f = pz.clone().detach().floor().clamp(0.0, max_f);
                let iz0 = iz0_f.clone().int().clamp(zero_int, max_int);
                let iz1 = iz0.clone().add_scalar(one_int);
                let fz = pz - iz0_f;
                let fz = if self.config.smoothstep {
                    smoothstep_tensor(fz)
                } else {
                    fz
                };
                let w0z = fz.clone().neg() + 1.0;

                if !lv.is_hashed {
                    let stride_int = (lv.stride as i32).elem::<B::IntElem>();
                    let plane_int = (lv.plane_stride as i32).elem::<B::IntElem>();
                    let p0 = ix0.mul_scalar(plane_int).add_scalar(off_int);
                    let p1 = p0.clone().add_scalar(plane_int);
                    let r0 = iy0.mul_scalar(stride_int);
                    let r1 = r0.clone().add_scalar(stride_int);
                    let b00 = p0.clone() + r0.clone();
                    let b01 = p0 + r1.clone();
                    let b10 = p1.clone() + r0;
                    let b11 = p1 + r1;

                    all_indices.push(b00.clone() + iz0.clone());
                    all_indices.push(b00 + iz1.clone());
                    all_indices.push(b01.clone() + iz0.clone());
                    all_indices.push(b01 + iz1.clone());
                    all_indices.push(b10.clone() + iz0.clone());
                    all_indices.push(b10 + iz1.clone());
                    all_indices.push(b11.clone() + iz0);
                    all_indices.push(b11 + iz1);
                } else {
                    let hx0 = ix0.mul_scalar(p1_int);
                    let hx1 = hx0.clone().add_scalar(p1_int);
                    let hy0 = iy0.mul_scalar(p2_int);
                    let hy1 = hy0.clone().add_scalar(p2_int);
                    let hz0 = iz0.mul_scalar(p3_int);
                    let hz1 = hz0.clone().add_scalar(p3_int);

                    let h00 = hx0.clone().bitwise_xor(hy0.clone());
                    let h01 = hx0.bitwise_xor(hy1.clone());
                    let h10 = hx1.clone().bitwise_xor(hy0);
                    let h11 = hx1.bitwise_xor(hy1);

                    all_indices.push(
                        mix_hash_burn(h00.clone().bitwise_xor(hz0.clone()), lv.mask)
                            .add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(h00.bitwise_xor(hz1.clone()), lv.mask).add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(h01.clone().bitwise_xor(hz0.clone()), lv.mask)
                            .add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(h01.bitwise_xor(hz1.clone()), lv.mask).add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(h10.clone().bitwise_xor(hz0.clone()), lv.mask)
                            .add_scalar(off_int),
                    );
                    all_indices.push(
                        mix_hash_burn(h10.bitwise_xor(hz1.clone()), lv.mask).add_scalar(off_int),
                    );
                    all_indices
                        .push(mix_hash_burn(h11.clone().bitwise_xor(hz0), lv.mask).add_scalar(off_int));
                    all_indices
                        .push(mix_hash_burn(h11.bitwise_xor(hz1), lv.mask).add_scalar(off_int));
                }

                all_weights.push(w00.clone() * w0z.clone());
                all_weights.push(w00 * fz.clone());
                all_weights.push(w01.clone() * w0z.clone());
                all_weights.push(w01 * fz.clone());
                all_weights.push(w10.clone() * w0z.clone());
                all_weights.push(w10 * fz.clone());
                all_weights.push(w11.clone() * w0z);
                all_weights.push(w11 * fz);
            }
        }

        // Single batched table select across all levels & corners -> single scatter-add in backward.
        let grand_idx = Tensor::cat(all_indices, 0);
        let grand_w = Tensor::cat(all_weights, 0).reshape([l_count, corners, n, 1]);
        let gathered = table
            .select(0, grand_idx)
            .reshape([l_count, corners, n, f]);
        let gathered_f32 = if table_dt == DType::F32 {
            gathered
        } else {
            gathered.cast(FloatDType::F32)
        };
        let out_f32 = (gathered_f32 * grand_w)
            .sum_dim(1)
            .reshape([l_count, n, f])
            .swap_dims(0, 1)
            .reshape([n, out_dim]);
        Ok(if table_dt == DType::F32 {
            out_f32
        } else {
            out_f32.cast(dtype_to_float_dtype(table_dt))
        })
    }

    /// Differentiable multiresolution encoding `[rows, dims]` -> `[rows, levels * features]`.
    pub fn forward(&self, coords: Tensor<B, 2>) -> Tensor<B, 2> {
        self.try_forward(coords)
            .expect("HashGridBurn::forward failed")
    }
}

/// Joint trainable `HashGridBurn` + `DenseMlp` neural field module.
#[derive(Module, Debug)]
pub struct HashGridMlpBurn<B: Backend> {
    pub grid: HashGridBurn<B>,
    pub mlp: DenseMlp<B>,
}

impl<B: Backend> HashGridMlpBurn<B> {
    pub fn try_forward(&self, coords: Tensor<B, 2>) -> Result<Tensor<B, 2>, String> {
        let enc = self.grid.try_forward(coords)?;
        Ok(self.mlp.forward(enc))
    }

    pub fn forward(&self, coords: Tensor<B, 2>) -> Tensor<B, 2> {
        let enc = self.grid.forward(coords);
        self.mlp.forward(enc)
    }
}

/// Checked differentiable dyadic Fourier feature encoder sharing exact validation (`1..=16`
/// frequencies and checked shape products) with [`super::grid::encode_fourier_into`].
pub fn try_encode_fourier_burn<B: Backend>(
    coords: Tensor<B, 2>,
    num_freqs: usize,
) -> Result<Tensor<B, 2>, String> {
    let [n, dims] = coords.dims();
    let (out_dim, _, _) = validate_fourier_shape(n, dims, num_freqs)?;
    let device = coords.device();
    let orig_dt = coords.dtype();
    if n == 0 {
        let z = Tensor::<B, 2>::zeros([0, out_dim], &device);
        return Ok(if z.dtype() == orig_dt {
            z
        } else {
            z.cast(dtype_to_float_dtype(orig_dt))
        });
    }
    let coords_f32 = if orig_dt == DType::F32 {
        coords
    } else {
        coords.cast(FloatDType::F32)
    };
    let mut freqs = Vec::with_capacity(num_freqs);
    for k in 0..num_freqs {
        freqs.push(core::f32::consts::PI * ((1u32 << k) as f32));
    }
    let freq_t =
        Tensor::<B, 3>::from_data(TensorData::new(freqs, [1, 1, num_freqs]), &device);
    let freq_f32 = if freq_t.dtype() == DType::F32 {
        freq_t
    } else {
        freq_t.cast(FloatDType::F32)
    };
    let angles = coords_f32.unsqueeze_dim::<3>(2) * freq_f32; // [n, dims, num_freqs]
    let sin = angles.clone().sin().unsqueeze_dim::<4>(3);
    let cos = angles.cos().unsqueeze_dim::<4>(3);
    let out_f32 = Tensor::cat(vec![sin, cos], 3).reshape([n, out_dim]);
    Ok(if orig_dt == DType::F32 {
        out_f32
    } else {
        out_f32.cast(dtype_to_float_dtype(orig_dt))
    })
}

/// Differentiable dyadic Fourier feature encoder matching [`super::grid::encode_fourier_into`].
pub fn encode_fourier_burn<B: Backend>(
    coords: Tensor<B, 2>,
    num_freqs: usize,
) -> Tensor<B, 2> {
    try_encode_fourier_burn(coords, num_freqs)
        .expect("encode_fourier_burn failed")
}
