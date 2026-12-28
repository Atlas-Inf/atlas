// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 native block-scaled (`mxf8f6f4`) L1 (FP8 8×64) and L3 (FP4 16×64)
//! tiled GEMV and MoE launchers (`dsv41_l3.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::parts::Held;
#[cfg(test)]
use super::parts::PARTS;
use super::shape::Shape;
use super::weights::Slice;

/// Maximum decode/verify row count handled by the 1..=16 SM121 L1/L3 decode
/// kernels (`dsv41_fp8_gemv_mx`, `dsv41_moe_up_mx`, `dsv41_moe_down_mx`).
pub const L3_DECODE_MAX_M: usize = 16;
pub use super::l3_wide::L3_WIDE_L1_MAX_M;

/// Shared memory size for `dsv41_mxg_l3` (36,352 B -> 2 blocks/SM).
pub const MXG_L3_SHARED: u32 = 36_864;

/// Byte size of `Dsv41MoeWideUnion` in `dsv41_l3.cu` (generous aligned upper bound;
/// ~36.1 KiB for 512 experts and 4096 pairs up to M=640).
const MOE_UNION_BYTES: usize = 40 * 1024;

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

/// Number of `wq_b` query heads stolen by Rank 0 from EACH of Rank 1 and Rank 2
/// on 3-rank (`16/24/24`) GB10 deployments (`ATLAS_DSV41_TP3_QTAIL_HEADS`,
/// `0..=8`, default `7` -> `30/17/17` heads balancing total attention weights
/// `38.54 vs 39.45 MB/layer` within 2.3%; crediting `knapcio/ds41-fast`
/// `DS41_TP3_QTAIL_HEADS` for the TP=3 uneven-head rebalancing technique).
pub fn tp3_qtail_heads() -> usize {
    static HEADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HEADS.get_or_init(|| {
        std::env::var("ATLAS_DSV41_TP3_QTAIL_HEADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|h| h.min(8))
            .unwrap_or(0)
    })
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
    pub build_scale_code: KernelHandle,
    pub build_scale_code_compact: KernelHandle,
    pub tile_fp8: KernelHandle,
    pub act_quant_mx: KernelHandle,
    pub act_quant_pieces_mx: KernelHandle,
    pub fp8_gemv_mx: KernelHandle,
    pub fp8_gemv_mx_w4: KernelHandle,
    pub fp8_gemv_mx_w4_n16: KernelHandle,
    pub fp8_gemv_mx_n32: KernelHandle,
    pub fp8_gemv_two_mx: KernelHandle,
    pub fp8_gemv_two_mx_ks3: KernelHandle,
    pub fp8_gemv_groups_mx: KernelHandle,
    pub fp8_gemv_groups_mx_q: KernelHandle,
    pub fp8_gemv_groups_mx_q_ks4: KernelHandle,
    pub fp8_gemm_mx_wide: KernelHandle,
    pub fp8_gemm_mx_wide_n32: KernelHandle,
    pub fp8_gemm_two_mx_wide: KernelHandle,
    pub fp8_gemm_groups_mx_q_wide: KernelHandle,
    pub fp8_gemm_groups_mx_q_wide_ks4: KernelHandle,
    pub fp8_gemv_bf16_l1: KernelHandle,
    pub fp8_gemv_bf16_l1_wide: KernelHandle,
    pub moe_union: KernelHandle,
    pub moe_pick_union: KernelHandle,
    pub moe_up_mx: KernelHandle,
    pub moe_shared_up_ks3: KernelHandle,
    pub moe_down_mx: KernelHandle,
    pub moe_down_w9_mx: KernelHandle,
    pub moe_down_w12_mx: KernelHandle,
    pub moe_union_wide: KernelHandle,
    pub moe_pick_union_wide: KernelHandle,
    pub moe_shared_up_mx_wide: KernelHandle,
    pub moe_up_mx_wide: KernelHandle,
    pub moe_down_wide_mx: KernelHandle,
    pub moe_down_wide_k12_mx: KernelHandle,
    pub moe_down_w9_wide_mx: KernelHandle,
    pub moe_down_w12_wide_mx: KernelHandle,
    pub pairs_sum_parts: KernelHandle,
    pub mxg_l3: KernelHandle,
    pub unpack_qk_parts: KernelHandle,
    pub rows_to_parts: KernelHandle,
    pub parts_rows: KernelHandle,
    pub l2pf: KernelHandle,
}

impl L3Kernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let k = |name: &str| gpu.kernel("dsv41_l3", name);
        Ok(Self {
            tile_fp4: k("dsv41_tile_fp4")?,
            build_scale_code: k("dsv41_build_scale_code")?,
            build_scale_code_compact: k("dsv41_build_scale_code_compact")?,
            tile_fp8: k("dsv41_tile_fp8")?,
            act_quant_mx: k("dsv41_act_quant_mx")?,
            act_quant_pieces_mx: k("dsv41_act_quant_pieces_mx")?,
            fp8_gemv_mx: k("dsv41_fp8_gemv_mx")?,
            fp8_gemv_mx_w4: k("dsv41_fp8_gemv_mx_w4")?,
            fp8_gemv_mx_w4_n16: k("dsv41_fp8_gemv_mx_w4_n16")?,
            fp8_gemv_mx_n32: k("dsv41_fp8_gemv_mx_n32")?,
            fp8_gemv_two_mx: k("dsv41_fp8_gemv_two_mx")?,
            fp8_gemv_two_mx_ks3: k("dsv41_fp8_gemv_two_mx_ks3")?,
            fp8_gemv_groups_mx: k("dsv41_fp8_gemv_groups_mx")?,
            fp8_gemv_groups_mx_q: k("dsv41_fp8_gemv_groups_mx_q")?,
            fp8_gemv_groups_mx_q_ks4: k("dsv41_fp8_gemv_groups_mx_q_ks4")?,
            fp8_gemm_mx_wide: k("dsv41_fp8_gemm_mx_wide")?,
            fp8_gemm_mx_wide_n32: k("dsv41_fp8_gemm_mx_wide_n32")?,
            fp8_gemm_two_mx_wide: k("dsv41_fp8_gemm_two_mx_wide")?,
            fp8_gemm_groups_mx_q_wide: k("dsv41_fp8_gemm_groups_mx_q_wide")?,
            fp8_gemm_groups_mx_q_wide_ks4: k("dsv41_fp8_gemm_groups_mx_q_wide_ks4")?,
            fp8_gemv_bf16_l1: k("dsv41_fp8_gemv_bf16_l1")?,
            fp8_gemv_bf16_l1_wide: k("dsv41_fp8_gemv_bf16_l1_wide")?,
            moe_union: k("dsv41_moe_union")?,
            moe_pick_union: k("dsv41_moe_pick_union")?,
            moe_up_mx: k("dsv41_moe_up_mx")?,
            moe_shared_up_ks3: k("dsv41_moe_shared_up_ks3")?,
            moe_down_mx: k("dsv41_moe_down_mx")?,
            moe_down_w9_mx: k("dsv41_moe_down_w9_mx")?,
            moe_down_w12_mx: k("dsv41_moe_down_w12_mx")?,
            moe_union_wide: k("dsv41_moe_union_wide")?,
            moe_pick_union_wide: k("dsv41_moe_pick_union_wide")?,
            moe_shared_up_mx_wide: k("dsv41_moe_shared_up_mx_wide")?,
            moe_up_mx_wide: k("dsv41_moe_up_mx_wide")?,
            moe_down_wide_mx: k("dsv41_moe_down_wide_mx")?,
            moe_down_wide_k12_mx: k("dsv41_moe_down_wide_k12_mx")?,
            moe_down_w9_wide_mx: k("dsv41_moe_down_w9_wide_mx")?,
            moe_down_w12_wide_mx: k("dsv41_moe_down_w12_wide_mx")?,
            pairs_sum_parts: k("dsv41_pairs_sum_parts")?,
            mxg_l3: k("dsv41_mxg_l3")?,
            unpack_qk_parts: k("dsv41_unpack_qk_parts")?,
            rows_to_parts: k("dsv41_rows_to_parts")?,
            parts_rows: gpu.kernel("dsv41_draft", "dsv41_parts_rows")?,
            l2pf: k("dsv41_l2pf")?,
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
    /// `[512, 64]` u16 lookup `(active_expert, row) -> pair_id` (`64 KiB`, L2-hot).
    pub wide_row_pair: DevicePtr,
    pub qk_parts: DevicePtr,
    /// TP=3 QTAIL broadcast buffer `[2, L3_WIDE_L1_MAX_M, 8, 512]` BF16 (`1 MiB`)
    /// carrying Rank 0's stolen `wq_b` tail heads for Ranks 1 and 2.
    pub q_tail: DevicePtr,
    /// Self-resetting K-split partials (`512 KiB`) & atomic arrival counters (`1 KiB`).
    pub ks_partials: DevicePtr,
    pub ks_counters: DevicePtr,
    /// Device-side 64-bit live-row mask (`8 B`) read by `dsv41_moe_union*` and
    /// `dsv41_moe_pick_union` inside captured CUDA graphs (`u64::MAX` = all live).
    pub live_mask: DevicePtr,
    pub live_mask_host: std::sync::atomic::AtomicU64,
}

impl L3Scratch {
    pub fn alloc(gpu: &dyn GpuBackend, s: &Shape) -> Result<Self> {
        Self::alloc_for(gpu, s, Held::ALL)
    }

    pub fn alloc_for(gpu: &dyn GpuBackend, s: &Shape, held: Held) -> Result<Self> {
        let group_in = s.heads / s.o_groups * super::ops::HEAD_DIM;
        let max_groups = held
            .range()
            .map(|p| held.group_range(s.o_groups, p).len())
            .max()
            .unwrap_or(1);
        let max_k = s.hidden.max(max_groups * group_in).max(s.q_rank);
        let o_low_k = max_groups * s.o_rank;
        let inter_part = held.part_even(s.inter);
        let qk_part = held.padded_row_stride(s.q_rank, 8)
            + held.padded_row_stride(super::ops::HEAD_DIM, 8);
        let act_rows = super::l3_wide::L3_WIDE_MAX_M;
        let inner_slots =
            (MAX_ACTIVE_EXPERTS * L3_DECODE_MAX_M).max(super::l3_wide::L3_WIDE_MAX_PAIRS);
        let ks_counters = gpu.alloc(1024)?;
        gpu.memset(ks_counters, 0, 1024)?;
        let live_mask = gpu.alloc(8)?;
        gpu.memset(live_mask, 0xFF, 8)?;
        let q_tail = if held.is_three() && held.count == 1 && tp3_qtail_heads() > 0 {
            gpu.alloc(2 * L3_WIDE_L1_MAX_M * 8 * super::ops::HEAD_DIM * 2)?
        } else {
            DevicePtr::NULL
        };
        Ok(Self {
            act_q: gpu.alloc(act_rows * max_k)?,
            act_sf: gpu.alloc(act_rows * (max_k / 32))?,
            o_low_q: gpu.alloc(L3_WIDE_L1_MAX_M * o_low_k)?,
            o_low_sf: gpu.alloc(L3_WIDE_L1_MAX_M * (o_low_k / 32))?,
            moe_union: gpu.alloc(MOE_UNION_BYTES)?,
            inner_q: gpu.alloc(inner_slots * inter_part)?,
            inner_sf: gpu.alloc(inner_slots * (inter_part / 32))?,
            shared_q: gpu.alloc(L3_WIDE_L1_MAX_M * inter_part)?,
            shared_sf: gpu.alloc(L3_WIDE_L1_MAX_M * (inter_part / 32))?,
            wide_pair_out: gpu.alloc(super::l3_wide::L3_WIDE_MAX_PAIRS * s.hidden * 2)?,
            wide_row_pair: gpu.alloc(super::l3_wide::L3_WIDE_MAX_EXPERTS * L3_WIDE_L1_MAX_M * 2)?,
            qk_parts: gpu.alloc(held.total * L3_WIDE_L1_MAX_M * qk_part * 2)?,
            q_tail,
            ks_partials: gpu.alloc(64 * 4 * 64 * 32 * 4)?,
            ks_counters,
            live_mask,
            live_mask_host: std::sync::atomic::AtomicU64::new(u64::MAX),
        })
    }

    /// Update the GPU-resident 64-bit live-row mask on `stream` only when changed.
    pub fn set_live_mask(&self, gpu: &dyn GpuBackend, mask: u64, stream: u64) -> Result<()> {
        if self
            .live_mask_host
            .swap(mask, std::sync::atomic::Ordering::AcqRel)
            != mask
        {
            gpu.copy_h2d_async(&mask.to_le_bytes(), self.live_mask, stream)?;
        }
        Ok(())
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

/// Allocate `bytes` from the GB10 display carveout when available and large
/// enough to avoid 64 KiB alignment waste (`>= 256 KiB`), otherwise system RAM.
pub fn alloc_prefer_carveout(gpu: &dyn GpuBackend, bytes: usize) -> Result<DevicePtr> {
    const MIN_CARVEOUT_ALLOC: usize = 256 << 10;
    if bytes >= MIN_CARVEOUT_ALLOC
        && gpu.carveout_capacity() >= bytes.next_multiple_of(64 << 10)
        && let Ok(ptr) = gpu.alloc_carveout(bytes)
    {
        return Ok(ptr);
    }
    gpu.alloc(bytes)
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
    alloc_l1_fp8_padded(gpu, k, src, n, n, cols, stream)
}

/// Allocate `[padded_n, cols]` in L1 layout, tiling `src_n` valid rows (`src_n % 8 == 0`,
/// `src_n <= padded_n`) and zero-filling the padded tail tiles (`[src_n..padded_n)`).
pub fn alloc_l1_fp8_padded(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src: Slice,
    src_n: usize,
    padded_n: usize,
    cols: usize,
    stream: u64,
) -> Result<Slice> {
    ensure!(
        src_n <= padded_n && src_n.is_multiple_of(8) && padded_n.is_multiple_of(8),
        "alloc_l1_fp8_padded: src_n={src_n} padded_n={padded_n}"
    );
    let data = alloc_prefer_carveout(gpu, padded_n * cols)?;
    let scales = gpu.alloc(padded_n * cols / 32)?;
    if src_n < padded_n {
        gpu.memset_zero_async(data.offset(src_n * cols), (padded_n - src_n) * cols, stream)?;
        gpu.memset_zero_async(
            scales.offset(src_n * cols / 32),
            (padded_n - src_n) * cols / 32,
            stream,
        )?;
    }
    if src_n > 0 {
        tile_fp8(gpu, k, src.data, src.scales, data, scales, src_n, cols, stream)?;
    }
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
    let data = alloc_prefer_carveout(gpu, groups * n * cols)?;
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
    if m > L3_DECODE_MAX_M {
        return super::l3_wide::fp8_gemm_mx_wide(
            gpu, k, act_q, act_sf, w_l1, out, m, n, cols, out_stride, mode, stream,
        );
    }
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m) && n.is_multiple_of(8) && cols.is_multiple_of(64),
        "dsv41_fp8_gemv_mx: m={m} n={n} k={cols}"
    );
    let (kern, grid_x, block_x) = if m == 1 && n >= 1024 && cols >= 2048 {
        (k.fp8_gemv_mx_w4, (n / 8) as u32, 128u32)
    } else if n >= 1024 && cols >= 2048 {
        (k.fp8_gemv_mx, (n / 8) as u32, 256u32)
    } else if m >= 8 && cols <= 768 && n.is_multiple_of(32) {
        (k.fp8_gemv_mx_n32, (n / 32) as u32, 128u32)
    } else if cols < 1536 && n.is_multiple_of(16) {
        (k.fp8_gemv_mx_w4_n16, (n / 16) as u32, 128u32)
    } else {
        (k.fp8_gemv_mx_w4, (n / 8) as u32, 128u32)
    };
    KernelLaunch::new(gpu, kern)
        .grid([grid_x, 1, 1])
        .block([block_x, 1, 1])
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
    if m > L3_DECODE_MAX_M {
        return super::l3_wide::fp8_gemm_two_mx_wide(gpu, k, act_q, act_sf, a, b, m, cols, stream);
    }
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
        .grid([(na / 8 + nb / 8) as u32, 1, 1])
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
    if m > L3_DECODE_MAX_M {
        return super::l3_wide::fp8_gemm_groups_mx_q_wide(
            gpu, k, act_q, act_sf, w_l1, out_q, out_sf, m, groups, n, cols, stream,
        );
    }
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

pub use super::l3_wide::{
    build_scale_code, build_scale_code_compact_mat, compact_scales_enabled, rows_to_parts,
    scale_code_enabled, scale_code_mat_stride,
};

#[path = "l3_moe.rs"]
mod moe_ops;
pub use moe_ops::{
    fp8_gemv_groups_mx, fp8_gemv_groups_mx_q_ks4, fp8_gemv_two_mx_ks3, moe_decode_mx,
    moe_decode_mx_ready, moe_decode_mx_ready_split, moe_pick_union, moe_shared_up_mx,
    route_and_union_l3, route_scores_l3, unpack_qk_parts,
};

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
