// SPDX-License-Identifier: AGPL-3.0-only

//! 100% GPU-resident Wide SM121 L3 MoE launchers (`17 <= M <= 256`, zero host
//! sync, zero 128-row padding waste, single `all_reduce_bf16`), handing larger
//! multi-prompt prefills to the CUDA 13.5 `PREFILL_FAST` + `w1w3_ef` pipeline
//! (informed by GB10 SM121 prefill/wide-M studies in `knapcio/ds41-fast` and
//! `christopherowen/spark-ds41f`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::l3::{GemvOutMode, L3_DECODE_MAX_M, L3Kernels, L3Scratch};
use super::parts::PARTS;
use super::shape::Shape;
use super::weights::{ExpertSlab, Slice};

/// Maximum row count served by the Wide SM121 L1 FP8 GEMM kernels (`17 <= M <= 64`).
pub const L3_WIDE_L1_MAX_M: usize = 64;

/// Maximum row count served by the 100% GPU-resident Wide L3 MoE kernels.
/// Covers all C=1..C=16 multi-seq verify (`M <= 128`) and single-prompt short
/// prefill (`<= 256`), while handing multi-prompt prefill (`C=2` 296 / `C=4`
/// 593 / `C=8` 1192 rows) to CUDA 13.5 `PREFILL_FAST` + `w1w3_ef`.
pub const L3_WIDE_MAX_M: usize = 256;

/// Maximum `(row, chosen_expert)` pairs supported by `Dsv41MoeWideUnion` (`256 * 6 = 1536 <= 2048`).
pub const L3_WIDE_MAX_PAIRS: usize = 2048;

/// Minimum row count `M` to prefer expert-major W2 (`dsv41_moe_down_wide_mx` /
/// `dsv41_moe_down_wide_k12_mx`, 271.5 GB/s contiguous DRAM streaming) over
/// N-major fused W2 (`dsv41_moe_down_w9_wide_mx`).
/// Override with `ATLAS_DSV41_WIDE_EM_MIN_M` (default `1`).
pub fn wide_em_min_m() -> usize {
    static MIN_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("ATLAS_DSV41_WIDE_EM_MIN_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
    })
}

/// Minimum row count `M` (`1..=17`, default `17`) at which `block_moe` dispatches
/// to expert-major `moe_l3_wide` (271.5 GB/s contiguous W2 + overlapped `shared_w2`)
/// instead of N-major `moe_l3_step` (`dsv41_moe_down_w9/w12_mx`).
/// Override with `ATLAS_DSV41_WIDE_MOE_MIN_M`.
pub fn wide_moe_min_m() -> usize {
    static MIN_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("ATLAS_DSV41_WIDE_MOE_MIN_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(1, L3_DECODE_MAX_M + 1))
            .unwrap_or(L3_DECODE_MAX_M + 1)
    })
}

/// Maximum experts supported by `Dsv41MoeWideUnion`.
pub const L3_WIDE_MAX_EXPERTS: usize = 512;

/// Whether the 100% GPU-resident Wide L3 MoE path is enabled (default ON;
/// disable with `ATLAS_DSV41_NO_L3_WIDE=1` for A/B comparisons).
pub fn wide_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_L3_WIDE").is_none())
}

/// Fused top-k pick + `Dsv41MoeWideUnion` build in 1 CTA (`1 <= m <= 64`).
/// `part_e == 0`: contiguous `[m, experts]`; `part_e > 0`: TP-gathered `[PARTS, m, part_e]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_pick_union_wide(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    scores: DevicePtr,
    bias: DevicePtr,
    bias_vl: DevicePtr,
    token_ids: DevicePtr,
    image_token_id: u32,
    row_pair: DevicePtr,
    m: usize,
    part_e: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    ensure!(
        (1..=L3_WIDE_L1_MAX_M).contains(&m) && s.experts <= L3_WIDE_MAX_EXPERTS && s.top_k <= 8,
        "dsv41_moe_pick_union_wide: m={m} experts={} top_k={}",
        s.experts,
        s.top_k
    );
    KernelLaunch::new(gpu, k.moe_pick_union_wide)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(scores)
        .arg_ptr(bias)
        .arg_ptr(bias_vl)
        .arg_ptr(token_ids)
        .arg_u32(image_token_id)
        .arg_ptr(sc.moe_union)
        .arg_ptr(row_pair)
        .arg_u32(m as u32)
        .arg_u32(s.experts as u32)
        .arg_u32(s.top_k as u32)
        .arg_f32(s.route_scale)
        .arg_u32(part_e as u32)
        .arg_ptr(sc.live_mask)
        .launch(stream)
}

/// Routed Wide SM121 L3 MoE (`17 <= m <= 640`) assuming `sc.moe_union` is
/// already populated (either by `moe_union_wide` or overlapped `moe_pick_union_wide`).
#[allow(clippy::too_many_arguments)]
pub fn moe_wide_routed_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    shared_out: DevicePtr,
    out_parts: DevicePtr,
    m: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    let (slab_data, slab_scales) = slab.layout();
    let inter_part = (slab_data * 2) / s.hidden;
    let pairs = m * s.top_k;
    let max_active = pairs.min(s.experts);
    let null = DevicePtr::NULL;
    KernelLaunch::new(gpu, k.moe_up_mx_wide)
        .grid([(inter_part / 32) as u32, max_active as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_f32(s.swiglu_limit)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
        .launch(stream)?;
    let (down_kern, down_blk) = if inter_part == 768 {
        (k.moe_down_wide_k12_mx, 256u32)
    } else {
        (k.moe_down_wide_mx, 192u32)
    };
    KernelLaunch::new(gpu, down_kern)
        .grid([(s.hidden / 32) as u32, max_active as u32, 1])
        .block([down_blk, 1, 1])
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(sc.wide_pair_out)
        .arg_u32(s.hidden as u32)
        .arg_u32(inter_part as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.pairs_sum_parts)
        .grid([div_ceil((m * (s.hidden / 8)) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(sc.wide_pair_out)
        .arg_ptr(sc.moe_union)
        .arg_ptr(shared_out)
        .arg_ptr(out_parts)
        .arg_u32(m as u32)
        .arg_u32(s.top_k as u32)
        .arg_u32(s.hidden as u32)
        .launch(stream)
}

/// Routed Wide SM121 L3 MoE (`17 <= m <= 128`): GPU CSR union -> fused
/// `w1/w3 + SwiGLU + MXFP8` -> register-resident `w2` -> `pairs_sum_parts`
/// combining `shared_out [m, hidden]` directly into `SublayerParts [4, m, hidden/4]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_wide_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    chosen: DevicePtr,
    weights: DevicePtr,
    shared_out: DevicePtr,
    out_parts: DevicePtr,
    m: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    let (slab_data, _) = slab.layout();
    let inter_part = (slab_data * 2) / s.hidden;
    let pairs = m * s.top_k;
    ensure!(
        (1..=L3_WIDE_MAX_M).contains(&m)
            && pairs <= L3_WIDE_MAX_PAIRS
            && s.experts <= L3_WIDE_MAX_EXPERTS
            && slab.l3
            && inter_part.is_multiple_of(64)
            && s.hidden.is_multiple_of(64)
            && (s.hidden / PARTS).is_multiple_of(8),
        "dsv41_moe_wide_mx: m={m} pairs={pairs} experts={} l3={} inter_part={inter_part} hidden={}",
        s.experts,
        slab.l3,
        s.hidden
    );
    KernelLaunch::new(gpu, k.moe_union_wide)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(chosen)
        .arg_ptr(weights)
        .arg_ptr(sc.moe_union)
        .arg_ptr(DevicePtr::NULL)
        .arg_u32(m as u32)
        .arg_u32(s.top_k as u32)
        .arg_u32(s.experts as u32)
        .arg_ptr(sc.live_mask)
        .launch(stream)?;
    moe_wide_routed_mx(gpu, k, sc, slab, shared_out, out_parts, m, s, stream)
}

    /// Run M-split fused L1 shared-expert gate/up + SwiGLU -> MXFP8 (`17 <= m <= 64`).
#[allow(clippy::too_many_arguments)]
pub fn moe_shared_up_wide_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    shared_l1: [Slice; 3],
    m: usize,
    inter_part: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, k.moe_shared_up_mx_wide)
        .grid([(inter_part / 32) as u32, div_ceil(m as u32, 16), 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(shared_l1[0].data)
        .arg_ptr(shared_l1[0].scales)
        .arg_ptr(shared_l1[1].data)
        .arg_ptr(shared_l1[1].scales)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_f32(s.swiglu_limit)
        .launch(stream)
}

/// Routed + fused-down half of [`moe_wide_fused_mx`] assuming `sc.moe_union`,
/// `sc.wide_row_pair`, and `sc.shared_q`/`sc.shared_sf` are already populated.
#[allow(clippy::too_many_arguments)]
pub fn moe_wide_fused_routed_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    shared_l1: [Slice; 3],
    out_parts: DevicePtr,
    m: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    let (slab_data, slab_scales) = slab.layout();
    let inter_part = (slab_data * 2) / s.hidden;
    let max_active = (m * s.top_k).min(s.experts);
    let null = DevicePtr::NULL;
    KernelLaunch::new(gpu, k.moe_up_mx_wide)
        .grid([(inter_part / 32) as u32, max_active as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_f32(s.swiglu_limit)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
        .launch(stream)?;
    let (down_kern, down_blk) = if inter_part == 768 {
        (k.moe_down_w12_wide_mx, 384u32)
    } else {
        (k.moe_down_w9_wide_mx, 288u32)
    };
    KernelLaunch::new(gpu, down_kern)
        .grid([(s.hidden / 16) as u32, 1, 1])
        .block([down_blk, 1, 1])
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(sc.wide_row_pair)
        .arg_ptr(shared_l1[2].data)
        .arg_ptr(shared_l1[2].scales)
        .arg_ptr(out_parts)
        .arg_u32(m as u32)
        .arg_u32(s.hidden as u32)
        .arg_u32(inter_part as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
        .launch(stream)
}

/// Fused routed (L3 FP4) + shared (L1 FP8) Wide SM121 L3 MoE (`17 <= m <= 64`,
/// `inter_part == 576 | 768`) in 4 launches with zero `wide_pair_out` DRAM
/// traffic: `moe_union_wide` (with `sc.live_mask` DeadRows skipping + `wide_row_pair`)
/// -> M-split `moe_shared_up_mx_wide` -> pure-routed `moe_up_mx_wide` -> fused
/// `moe_down_w9_wide_mx` / `moe_down_w12_wide_mx` directly into `SublayerParts`.
#[allow(clippy::too_many_arguments)]
pub fn moe_wide_fused_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    shared_l1: [Slice; 3],
    chosen: DevicePtr,
    weights: DevicePtr,
    out_parts: DevicePtr,
    m: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    let (slab_data, slab_scales) = slab.layout();
    let inter_part = (slab_data * 2) / s.hidden;
    let pairs = m * s.top_k;
    ensure!(
        (L3_DECODE_MAX_M + 1..=L3_WIDE_L1_MAX_M).contains(&m)
            && pairs <= L3_WIDE_MAX_PAIRS
            && s.experts <= L3_WIDE_MAX_EXPERTS
            && slab.l3
            && matches!(inter_part, 576 | 768)
            && s.hidden.is_multiple_of(64),
        "dsv41_moe_wide_fused_mx: m={m} pairs={pairs} inter_part={inter_part} hidden={}",
        s.hidden
    );
    KernelLaunch::new(gpu, k.moe_union_wide)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(chosen)
        .arg_ptr(weights)
        .arg_ptr(sc.moe_union)
        .arg_ptr(sc.wide_row_pair)
        .arg_u32(m as u32)
        .arg_u32(s.top_k as u32)
        .arg_u32(s.experts as u32)
        .arg_ptr(sc.live_mask)
        .launch(stream)?;
    let max_active = pairs.min(s.experts);
    let null = DevicePtr::NULL;
    KernelLaunch::new(gpu, k.moe_shared_up_mx_wide)
        .grid([(inter_part / 32) as u32, div_ceil(m as u32, 16), 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(shared_l1[0].data)
        .arg_ptr(shared_l1[0].scales)
        .arg_ptr(shared_l1[1].data)
        .arg_ptr(shared_l1[1].scales)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_f32(s.swiglu_limit)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.moe_up_mx_wide)
        .grid([(inter_part / 32) as u32, max_active as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_f32(s.swiglu_limit)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
        .launch(stream)?;
    let (down_kern, down_blk) = if inter_part == 768 {
        (k.moe_down_w12_wide_mx, 384u32)
    } else {
        (k.moe_down_w9_wide_mx, 288u32)
    };
    KernelLaunch::new(gpu, down_kern)
        .grid([(s.hidden / 16) as u32, 1, 1])
        .block([down_blk, 1, 1])
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(sc.wide_row_pair)
        .arg_ptr(shared_l1[2].data)
        .arg_ptr(shared_l1[2].scales)
        .arg_ptr(out_parts)
        .arg_u32(m as u32)
        .arg_u32(s.hidden as u32)
        .arg_u32(inter_part as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
        .launch(stream)
}

/// Wide SM121 L1 FP8 GEMM (`17 <= m <= 64`, 4 M-tiles reading weights once).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_mx_wide(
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
        (1..=L3_WIDE_L1_MAX_M).contains(&m) && n.is_multiple_of(8) && cols.is_multiple_of(64),
        "dsv41_fp8_gemm_mx_wide: m={m} n={n} k={cols}"
    );
    static WIDE_N32_MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let max_k = *WIDE_N32_MAX_K.get_or_init(|| {
        std::env::var("ATLAS_DSV41_WIDE_N32_MAX_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4096)
    });
    let (kern, grid_x) = if n >= 2048 && n.is_multiple_of(32) && cols < max_k {
        (k.fp8_gemm_mx_wide_n32, (n / 32) as u32)
    } else {
        (k.fp8_gemm_mx_wide, (n / 8) as u32)
    };
    KernelLaunch::new(gpu, kern)
        .grid([grid_x, 1, 1])
        .block([128, 1, 1])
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

/// Wide fused two-projection SM121 L1 FP8 GEMM (`17 <= m <= 64`).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_two_mx_wide(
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
        (1..=L3_WIDE_L1_MAX_M).contains(&m)
            && na.is_multiple_of(8)
            && nb.is_multiple_of(8)
            && cols.is_multiple_of(64),
        "dsv41_fp8_gemm_two_mx_wide: m={m} na={na} nb={nb} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemm_two_mx_wide)
        .grid([((na / 8) + (nb / 8)) as u32, 1, 1])
        .block([128, 1, 1])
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

/// Wide fused block-diagonal L1 FP8 GEMM (`wo_a`, `17 <= m <= 64`) outputting MXFP8.
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_groups_mx_q_wide(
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
        (1..=L3_WIDE_L1_MAX_M).contains(&m) && n.is_multiple_of(32) && cols.is_multiple_of(64),
        "dsv41_fp8_gemm_groups_mx_q_wide: m={m} groups={groups} n={n} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemm_groups_mx_q_wide)
        .grid([(n / 32) as u32, groups as u32, 1])
        .block([256, 1, 1])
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

/// Wide K-split=4 block-diagonal L1 FP8 GEMM (`wo_a`, `1 <= m <= 64`) outputting MXFP8.
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_groups_mx_q_wide_ks4(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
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
        (1..=L3_WIDE_L1_MAX_M).contains(&m)
            && n.is_multiple_of(32)
            && cols.is_multiple_of(64)
            && groups * (n / 32) <= 64,
        "dsv41_fp8_gemm_groups_mx_q_wide_ks4: m={m} groups={groups} n={n} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemm_groups_mx_q_wide_ks4)
        .grid([(n / 32) as u32, groups as u32, 4])
        .block([128, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(w_l1.data)
        .arg_ptr(w_l1.scales)
        .arg_ptr(sc.ks_partials)
        .arg_ptr(sc.ks_counters)
        .arg_ptr(out_q)
        .arg_ptr(out_sf)
        .arg_u32(m as u32)
        .arg_u32(groups as u32)
        .arg_u32(n as u32)
        .arg_u32(cols as u32)
        .launch(stream)
}

/// Pack row-major `[m, n]` BF16 into `SublayerParts` `[4, m, n/4]` BF16.
pub fn rows_to_parts(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src: DevicePtr,
    out_parts: DevicePtr,
    m: usize,
    n: usize,
    stream: u64,
) -> Result<()> {
    ensure!(n.is_multiple_of(32), "dsv41_rows_to_parts: n={n}");
    let vecs = (m * (n / 8)) as u32;
    KernelLaunch::new(gpu, k.rows_to_parts)
        .grid([div_ceil(vecs, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src)
        .arg_ptr(out_parts)
        .arg_u32(m as u32)
        .arg_u32(n as u32)
        .launch(stream)
}

/// Whether 1-bit lossless E8M0 scale codes for routed L3 experts are enabled
/// (default ON; disable with `ATLAS_DSV41_NO_SCALECODE=1`).
pub fn scale_code_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_SCALECODE").is_none())
}

/// Whether raw 8-bit E8M0 scales are omitted from L3 routed expert slabs and
/// replaced by 1-bit scale codes + compact exception pool (default ON when
/// `scale_code_enabled()`, saving ~9.7 GiB/Spark on TP=3; set
/// `ATLAS_DSV41_RAW_SCALES=1` to keep raw scales for diagnostics).
pub fn compact_scales_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| scale_code_enabled() && std::env::var_os("ATLAS_DSV41_RAW_SCALES").is_none())
}

/// Build 1-bit scale code + compact exception tiles for ONE L3 tiled matrix
/// from its temporary tiled scale buffer `src_scales` (`slab_scales` bytes).
#[allow(clippy::too_many_arguments)]
pub fn build_scale_code_compact_mat(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    src_scales: DevicePtr,
    scale_code_mat: DevicePtr,
    exc_pool: DevicePtr,
    exc_counter: DevicePtr,
    slab_scales: usize,
    max_exc_tiles: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        slab_scales.is_multiple_of(32),
        "dsv41_build_scale_code_compact: scales={slab_scales}"
    );
    KernelLaunch::new(gpu, k.build_scale_code_compact)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src_scales)
        .arg_ptr(scale_code_mat)
        .arg_ptr(exc_pool)
        .arg_ptr(exc_counter)
        .arg_u32(slab_scales as u32)
        .arg_u32(max_exc_tiles as u32)
        .launch(stream)
}

/// Aligned byte stride per `(expert, mat)` matrix in a 1-bit scale-code buffer.
pub fn scale_code_mat_stride(slab_scales: usize) -> usize {
    let num_tiles = slab_scales >> 5;
    let codes_bytes = (num_tiles * 4).next_multiple_of(16);
    let flags_bytes = (num_tiles.div_ceil(32) * 4).next_multiple_of(16);
    16 + codes_bytes + flags_bytes
}

/// Allocate and build 1-bit lossless scale codes for all `num_experts * 3`
/// matrices of an L3 `ExpertSlab` in one GPU launch.
pub fn build_scale_code(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    slab: &ExpertSlab,
    num_experts: usize,
    stream: u64,
) -> Result<(DevicePtr, usize)> {
    let (slab_data, slab_scales) = slab.layout();
    ensure!(
        slab.l3 && slab_scales.is_multiple_of(32),
        "dsv41_build_scale_code: l3={} scales={slab_scales}",
        slab.l3
    );
    let mat_stride = scale_code_mat_stride(slab_scales);
    let buf = gpu.alloc(num_experts * 3 * mat_stride)?;
    KernelLaunch::new(gpu, k.build_scale_code)
        .grid([(num_experts * 3) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(slab.base)
        .arg_ptr(buf)
        .arg_u32(num_experts as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_u32(mat_stride as u32)
        .launch(stream)?;
    Ok((buf, mat_stride))
}

#[cfg(test)]
#[path = "l3_test_wide_gpu.rs"]
mod test_wide_gpu;

#[cfg(test)]
#[path = "l3_test_multi_attn_gpu.rs"]
mod test_multi_attn_gpu;
