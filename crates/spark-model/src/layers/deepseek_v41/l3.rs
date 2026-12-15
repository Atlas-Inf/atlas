// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 native block-scaled (`mxf8f6f4`) L1 (FP8 8×64) and L3 (FP4 16×64)
//! tiled GEMV and MoE launchers (`dsv41_l3.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::parts::PARTS;
use super::shape::Shape;
use super::weights::Slice;

/// Maximum decode/verify/multi-seq row count handled by the SM121 L1/L3 decode
/// kernels (`dsv41_fp8_gemv_mx`, `dsv41_moe_up_mx`, `dsv41_moe_down_mx`).
pub const L3_DECODE_MAX_M: usize = 16;

/// Shared memory size for `dsv41_mxg_l3` (36,352 B -> 2 blocks/SM).
pub const MXG_L3_SHARED: u32 = 36_864;

/// Byte size of `Dsv41MoeUnion` in `dsv41_l3.cu` (generous aligned upper bound).
const MOE_UNION_BYTES: usize = 16 * 1024;

/// Maximum unique routed experts tracked in `Dsv41MoeUnion` (`16 * 8`).
const MAX_ACTIVE_EXPERTS: usize = 128;

/// Whether L1/L3 SM121 tiling is enabled (default ON; disable with
/// `ATLAS_DSV41_NO_L3=1` for diagnostics/reference comparisons).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_L3").is_none())
}

/// Whether to force FP32 gather+round instead of BF16 `all_reduce_bf16` on
/// decode/verify (`ATLAS_DSV41_EXACT_F32_REDUCE=1`).
pub fn exact_f32_reduce() -> bool {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXACT.get_or_init(|| std::env::var_os("ATLAS_DSV41_EXACT_F32_REDUCE").is_some())
}

/// Output layout mode for `dsv41_fp8_gemv_mx`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GemvOutMode {
    Bf16RowMajor = 0,
    F32RowMajor = 1,
    Bf16SublayerParts = 2,
}

#[derive(Clone, Copy)]
pub struct L3Kernels {
    pub tile_fp4: KernelHandle,
    pub tile_fp8: KernelHandle,
    pub act_quant_mx: KernelHandle,
    pub act_quant_pieces_mx: KernelHandle,
    pub fp8_gemv_mx: KernelHandle,
    pub fp8_gemv_two_mx: KernelHandle,
    pub fp8_gemv_groups_mx: KernelHandle,
    pub fp8_gemv_groups_mx_q: KernelHandle,
    pub fp8_gemv_bf16_l1: KernelHandle,
    pub moe_union: KernelHandle,
    pub moe_up_mx: KernelHandle,
    pub moe_down_mx: KernelHandle,
    pub moe_union_wide: KernelHandle,
    pub moe_up_mx_wide: KernelHandle,
    pub moe_down_wide_mx: KernelHandle,
    pub pairs_sum_parts: KernelHandle,
    pub mxg_l3: KernelHandle,
    pub unpack_qk_parts: KernelHandle,
    pub parts_rows: KernelHandle,
}

impl L3Kernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let k = |name: &str| gpu.kernel("dsv41_l3", name);
        Ok(Self {
            tile_fp4: k("dsv41_tile_fp4")?,
            tile_fp8: k("dsv41_tile_fp8")?,
            act_quant_mx: k("dsv41_act_quant_mx")?,
            act_quant_pieces_mx: k("dsv41_act_quant_pieces_mx")?,
            fp8_gemv_mx: k("dsv41_fp8_gemv_mx")?,
            fp8_gemv_two_mx: k("dsv41_fp8_gemv_two_mx")?,
            fp8_gemv_groups_mx: k("dsv41_fp8_gemv_groups_mx")?,
            fp8_gemv_groups_mx_q: k("dsv41_fp8_gemv_groups_mx_q")?,
            fp8_gemv_bf16_l1: k("dsv41_fp8_gemv_bf16_l1")?,
            moe_union: k("dsv41_moe_union")?,
            moe_up_mx: k("dsv41_moe_up_mx")?,
            moe_down_mx: k("dsv41_moe_down_mx")?,
            moe_union_wide: k("dsv41_moe_union_wide")?,
            moe_up_mx_wide: k("dsv41_moe_up_mx_wide")?,
            moe_down_wide_mx: k("dsv41_moe_down_wide_mx")?,
            pairs_sum_parts: k("dsv41_pairs_sum_parts")?,
            mxg_l3: k("dsv41_mxg_l3")?,
            unpack_qk_parts: k("dsv41_unpack_qk_parts")?,
            parts_rows: gpu.kernel("dsv41_draft", "dsv41_parts_rows")?,
        })
    }
}

/// Working scratch buffers for SM121 L1/L3 decode (`1 <= M <= 16`) and wide
/// MoE (`17 <= M <= 128`).
pub struct L3Scratch {
    pub act_q: DevicePtr,
    pub act_sf: DevicePtr,
    /// Fused `wo_a` MXFP8 output `[16, (o_groups/4) * o_rank]` directly for `wo_b`.
    pub o_low_q: DevicePtr,
    pub o_low_sf: DevicePtr,
    pub moe_union: DevicePtr,
    pub inner_q: DevicePtr,
    pub inner_sf: DevicePtr,
    pub shared_q: DevicePtr,
    pub shared_sf: DevicePtr,
    pub wide_pair_out: DevicePtr,
    pub qk_parts: DevicePtr,
}

impl L3Scratch {
    pub fn alloc(gpu: &dyn GpuBackend, s: &Shape) -> Result<Self> {
        let group_in = s.heads / s.o_groups * super::ops::HEAD_DIM;
        let max_k = s.hidden.max((s.o_groups / PARTS) * group_in).max(s.q_rank);
        let o_low_k = (s.o_groups / PARTS) * s.o_rank;
        let inter_part = s.inter / PARTS;
        let qk_part = (s.q_rank + super::ops::HEAD_DIM) / PARTS;
        let act_rows = super::l3_wide::L3_WIDE_MAX_M;
        let inner_slots =
            (MAX_ACTIVE_EXPERTS * L3_DECODE_MAX_M).max(super::l3_wide::L3_WIDE_MAX_PAIRS);
        Ok(Self {
            act_q: gpu.alloc(act_rows * max_k)?,
            act_sf: gpu.alloc(act_rows * (max_k / 32))?,
            o_low_q: gpu.alloc(L3_DECODE_MAX_M * o_low_k)?,
            o_low_sf: gpu.alloc(L3_DECODE_MAX_M * (o_low_k / 32))?,
            moe_union: gpu.alloc(MOE_UNION_BYTES)?,
            inner_q: gpu.alloc(inner_slots * inter_part)?,
            inner_sf: gpu.alloc(inner_slots * (inter_part / 32))?,
            shared_q: gpu.alloc(L3_DECODE_MAX_M * inter_part)?,
            shared_sf: gpu.alloc(L3_DECODE_MAX_M * (inter_part / 32))?,
            wide_pair_out: gpu.alloc(super::l3_wide::L3_WIDE_MAX_PAIRS * s.hidden * 2)?,
            qk_parts: gpu.alloc(PARTS * L3_DECODE_MAX_M * qk_part * 2)?,
        })
    }
}

/// Tile row-major FP4 `[n, k/2]` + scales `[n, k/32]` into L3 (`16×64`).
#[allow(clippy::too_many_arguments)]
pub fn tile_fp4(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src_data: DevicePtr,
    src_scales: DevicePtr,
    dst_data: DevicePtr,
    dst_scales: DevicePtr,
    n: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        n.is_multiple_of(16) && cols.is_multiple_of(64),
        "dsv41_tile_fp4: [{n}, {cols}]"
    );
    KernelLaunch::new(gpu, k.tile_fp4)
        .grid([(n / 16) as u32, (cols / 64) as u32, 1])
        .block([32, 1, 1])
        .arg_ptr(src_data)
        .arg_ptr(src_scales)
        .arg_ptr(dst_data)
        .arg_ptr(dst_scales)
        .arg_u32(n as u32)
        .arg_u32(cols as u32)
        .launch(stream)
}

/// Tile row-major FP8 `[n, k]` + scales `[n, k/32]` into L1 (`8×64`).
#[allow(clippy::too_many_arguments)]
pub fn tile_fp8(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src_data: DevicePtr,
    src_scales: DevicePtr,
    dst_data: DevicePtr,
    dst_scales: DevicePtr,
    n: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        n.is_multiple_of(8) && cols.is_multiple_of(64),
        "dsv41_tile_fp8: [{n}, {cols}]"
    );
    KernelLaunch::new(gpu, k.tile_fp8)
        .grid([(n / 8) as u32, (cols / 64) as u32, 1])
        .block([32, 1, 1])
        .arg_ptr(src_data)
        .arg_ptr(src_scales)
        .arg_ptr(dst_data)
        .arg_ptr(dst_scales)
        .arg_u32(n as u32)
        .arg_u32(cols as u32)
        .launch(stream)
}

/// Allocate and tile an FP8 slice `[n, cols]` into L1 layout.
pub fn alloc_l1_fp8(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src: Slice,
    n: usize,
    cols: usize,
    stream: u64,
) -> Result<Slice> {
    let data = gpu.alloc(n * cols)?;
    let scales = gpu.alloc(n * cols / 32)?;
    tile_fp8(gpu, k, src.data, src.scales, data, scales, n, cols, stream)?;
    Ok(Slice { data, scales })
}

/// Allocate and tile `groups` contiguous FP8 blocks, each `[n, cols]`, into L1.
pub fn alloc_l1_fp8_groups(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src: Slice,
    groups: usize,
    n: usize,
    cols: usize,
    stream: u64,
) -> Result<Slice> {
    let data = gpu.alloc(groups * n * cols)?;
    let scales = gpu.alloc(groups * n * cols / 32)?;
    for g in 0..groups {
        let d_off = g * n * cols;
        let s_off = d_off / 32;
        tile_fp8(
            gpu,
            k,
            src.data.offset(d_off),
            src.scales.offset(s_off),
            data.offset(d_off),
            scales.offset(s_off),
            n,
            cols,
            stream,
        )?;
    }
    Ok(Slice { data, scales })
}

/// Quantize `x` (`[m, cols]` BF16) to MXFP8 E4M3 codes + E8M0 scales.
#[allow(clippy::too_many_arguments)]
pub fn act_quant_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    x: DevicePtr,
    codes: DevicePtr,
    scales: DevicePtr,
    m: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    ensure!(cols.is_multiple_of(32), "dsv41_act_quant_mx: cols {cols}");
    let blocks = m * (cols / 32);
    KernelLaunch::new(gpu, k.act_quant_mx)
        .grid([div_ceil(blocks as u32, 8), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(codes)
        .arg_ptr(scales)
        .arg_u32(m as u32)
        .arg_u32(cols as u32)
        .launch(stream)
}

/// SM121 L1 FP8 GEMV for `1 <= m <= 16`.
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    w_l1: Slice,
    out: DevicePtr,
    m: usize,
    n: usize,
    cols: usize,
    out_stride: usize,
    mode: GemvOutMode,
    stream: u64,
) -> Result<()> {
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m) && n.is_multiple_of(8) && cols.is_multiple_of(64),
        "dsv41_fp8_gemv_mx: m={m} n={n} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemv_mx)
        .grid([(n / 8) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_ptr(w_l1.data)
        .arg_ptr(w_l1.scales)
        .arg_ptr(out)
        .arg_u32(m as u32)
        .arg_u32(n as u32)
        .arg_u32(cols as u32)
        .arg_u32(out_stride as u32)
        .arg_u32(mode as u32)
        .launch(stream)
}

/// Fused two-projection SM121 L1 FP8 GEMV (`1 <= m <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv_two_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    a: (Slice, DevicePtr, usize, usize),
    b: (Slice, DevicePtr, usize, usize),
    m: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    let (wa, out_a, na, stride_a) = a;
    let (wb, out_b, nb, stride_b) = b;
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m)
            && na.is_multiple_of(8)
            && nb.is_multiple_of(8)
            && cols.is_multiple_of(64),
        "dsv41_fp8_gemv_two_mx: m={m} na={na} nb={nb} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemv_two_mx)
        .grid([((na + nb) / 8) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_ptr(wa.data)
        .arg_ptr(wa.scales)
        .arg_ptr(out_a)
        .arg_u32(na as u32)
        .arg_ptr(wb.data)
        .arg_ptr(wb.scales)
        .arg_ptr(out_b)
        .arg_u32(nb as u32)
        .arg_u32(m as u32)
        .arg_u32(cols as u32)
        .arg_u32(stride_a as u32)
        .arg_u32(stride_b as u32)
        .launch(stream)
}

/// Block-diagonal SM121 L1 FP8 GEMV (`wo_a`, `1 <= m <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv_groups_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    w_l1: Slice,
    out: DevicePtr,
    m: usize,
    groups: usize,
    n: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m) && n.is_multiple_of(8) && cols.is_multiple_of(64),
        "dsv41_fp8_gemv_groups_mx: m={m} groups={groups} n={n} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemv_groups_mx)
        .grid([(n / 8) as u32, groups as u32, 1])
        .block([128, 1, 1])
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_ptr(w_l1.data)
        .arg_ptr(w_l1.scales)
        .arg_ptr(out)
        .arg_u32(m as u32)
        .arg_u32(groups as u32)
        .arg_u32(n as u32)
        .arg_u32(cols as u32)
        .launch(stream)
}

/// Fused block-diagonal L1 FP8 GEMV (`wo_a`) outputting MXFP8 codes+scales directly.
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv_groups_mx_q(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    w_l1: Slice,
    out_q: DevicePtr,
    out_sf: DevicePtr,
    m: usize,
    groups: usize,
    n: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m) && n.is_multiple_of(32) && cols.is_multiple_of(64),
        "dsv41_fp8_gemv_groups_mx_q: m={m} groups={groups} n={n} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemv_groups_mx_q)
        .grid([(n / 32) as u32, groups as u32, 1])
        .block([512, 1, 1])
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_ptr(w_l1.data)
        .arg_ptr(w_l1.scales)
        .arg_ptr(out_q)
        .arg_ptr(out_sf)
        .arg_u32(m as u32)
        .arg_u32(groups as u32)
        .arg_u32(n as u32)
        .arg_u32(cols as u32)
        .launch(stream)
}

#[path = "l3_moe.rs"]
mod moe_ops;
pub use moe_ops::{moe_decode_mx, unpack_qk_parts};

#[cfg(test)]
#[path = "l3_test_gpu.rs"]
mod test_gpu;

#[cfg(test)]
#[path = "l3_test_prefill_gpu.rs"]
mod test_prefill_gpu;

#[cfg(test)]
#[path = "l3_test_bw_gpu.rs"]
mod test_bw_gpu;

#[cfg(test)]
#[path = "l3_test_b3_gpu.rs"]
mod test_b3_gpu;

#[cfg(test)]
#[path = "l3_test_b3_bench_gpu.rs"]
mod test_b3_bench_gpu;

#[cfg(test)]
#[path = "l3_test_b3_real_gpu.rs"]
mod test_b3_real_gpu;
