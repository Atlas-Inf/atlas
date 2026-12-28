// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L3 MoE decode/verify and TP-split QK unpack launchers (`dsv41_l3.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::shape::Shape;
use super::super::weights::{ExpertSlab, Slice};
use super::{L3_DECODE_MAX_M, L3Kernels, L3Scratch, MAX_ACTIVE_EXPERTS};

/// Compute `experts` router gate scores (`1 <= m <= 64`) into `scores`.
#[allow(clippy::too_many_arguments)]
pub fn route_scores_l3(
    gpu: &dyn GpuBackend,
    moe_k: &super::super::moe::MoeKernels,
    x: DevicePtr,
    gate_row_major: DevicePtr,
    gate_l2: Option<DevicePtr>,
    scores: DevicePtr,
    m: usize,
    experts: usize,
    hidden: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        (1..=super::L3_WIDE_L1_MAX_M).contains(&m)
            && experts.is_multiple_of(8)
            && hidden.is_multiple_of(64),
        "route_scores_l3: m={m} experts={experts} hidden={hidden}"
    );
    let (kern, grid_x, grid_y, blk_x, weight) = if (1..=6).contains(&m) && hidden.is_multiple_of(8) {
        (
            moe_k.scores_vec_bf16,
            experts as u32,
            1u32,
            128u32,
            gate_row_major,
        )
    } else if let Some(l2) = gate_l2 {
        (
            moe_k.scores_tc_tiled,
            (experts / 8) as u32,
            div_ceil(m as u32, 16),
            256u32,
            l2,
        )
    } else {
        ensure!(
            m <= L3_DECODE_MAX_M,
            "route_scores_l3: m={m} requires gate_l2"
        );
        (
            moe_k.scores_tc,
            (experts / 8) as u32,
            1u32,
            256u32,
            gate_row_major,
        )
    };
    KernelLaunch::new(gpu, kern)
        .grid([grid_x, grid_y, 1])
        .block([blk_x, 1, 1])
        .arg_ptr(x)
        .arg_ptr(weight)
        .arg_ptr(scores)
        .arg_u32(hidden as u32)
        .arg_u32(experts as u32)
        .arg_u32(m as u32)
        .launch(stream)
}

/// Compute router gate scores (`1 <= m <= 16`) followed by fused
/// `dsv41_moe_pick_union` directly into `sc.moe_union`.
#[allow(clippy::too_many_arguments)]
pub fn route_and_union_l3(
    gpu: &dyn GpuBackend,
    moe_k: &super::super::moe::MoeKernels,
    k: &L3Kernels,
    sc: &L3Scratch,
    x: DevicePtr,
    gate_row_major: DevicePtr,
    gate_l2: Option<DevicePtr>,
    bias: DevicePtr,
    bias_vl: DevicePtr,
    token_ids: DevicePtr,
    scores: DevicePtr,
    m: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    route_scores_l3(
        gpu,
        moe_k,
        x,
        gate_row_major,
        gate_l2,
        scores,
        m,
        s.experts,
        s.hidden,
        stream,
    )?;
    moe_pick_union(
        gpu,
        k,
        sc,
        scores,
        bias,
        bias_vl,
        token_ids,
        s.image_token_id,
        m,
        0,
        s,
        stream,
    )
}

/// Fused top-k pick + `Dsv41MoeUnion` build in 1 CTA (`1 <= m <= 16`).
/// `part_e == 0`: contiguous `[m, experts]`; `part_e > 0`: TP-gathered `[PARTS, m, part_e]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_pick_union(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    scores: DevicePtr,
    bias: DevicePtr,
    bias_vl: DevicePtr,
    token_ids: DevicePtr,
    image_token_id: u32,
    m: usize,
    part_e: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m) && s.experts <= 512 && s.top_k <= 8,
        "dsv41_moe_pick_union: m={m} experts={} top_k={}",
        s.experts,
        s.top_k
    );
    KernelLaunch::new(gpu, k.moe_pick_union)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(scores)
        .arg_ptr(bias)
        .arg_ptr(bias_vl)
        .arg_ptr(token_ids)
        .arg_u32(image_token_id)
        .arg_ptr(sc.moe_union)
        .arg_u32(m as u32)
        .arg_u32(s.experts as u32)
        .arg_u32(s.top_k as u32)
        .arg_f32(s.route_scale)
        .arg_u32(part_e as u32)
        .arg_ptr(sc.live_mask)
        .launch(stream)
}

/// Full SM121 L3 MoE decode/verify (`1 <= m <= 16`): union + fused up/SwiGLU +
/// fused ascending-expert down projection directly into `out`.
#[allow(clippy::too_many_arguments)]
pub fn moe_decode_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    shared_l1: [Slice; 3],
    chosen: DevicePtr,
    weights: DevicePtr,
    out: DevicePtr,
    m: usize,
    s: &Shape,
    out_f32: bool,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, k.moe_union)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(chosen)
        .arg_ptr(weights)
        .arg_ptr(sc.moe_union)
        .arg_u32(m as u32)
        .arg_u32(s.top_k as u32)
        .arg_u32(s.experts as u32)
        .arg_ptr(sc.live_mask)
        .launch(stream)?;
    moe_decode_mx_ready(gpu, k, sc, slab, shared_l1, out, m, s, out_f32, stream)
}

/// Launch ONLY the shared expert `w1/w3 + SwiGLU -> shared_q/shared_sf` using
/// K-split=3 (`18 * 3 = 54` CTAs across all 48 SMs), overlapped with split route.
#[allow(clippy::too_many_arguments)]
pub fn moe_shared_up_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    shared_l1: [Slice; 3],
    m: usize,
    inter_part: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    let blks = inter_part / 32;
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m)
            && inter_part.is_multiple_of(32)
            && s.hidden.is_multiple_of(64)
            && blks <= 64,
        "dsv41_moe_shared_up_ks3: m={m} inter_part={inter_part} hidden={}",
        s.hidden
    );
    KernelLaunch::new(gpu, k.moe_shared_up_ks3)
        .grid([blks as u32, 3, 1])
        .block([128, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(shared_l1[0].data)
        .arg_ptr(shared_l1[0].scales)
        .arg_ptr(shared_l1[1].data)
        .arg_ptr(shared_l1[1].scales)
        .arg_ptr(sc.ks_partials)
        .arg_ptr(sc.ks_counters)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_f32(s.swiglu_limit)
        .launch(stream)
}

/// SM121 L3 MoE up+SwiGLU+down when `sc.moe_union` is already populated.
/// When `skip_shared` is true, `shared_q/shared_sf` was already computed on `stream`.
#[allow(clippy::too_many_arguments)]
pub fn moe_decode_mx_ready(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    shared_l1: [Slice; 3],
    out: DevicePtr,
    m: usize,
    s: &Shape,
    out_f32: bool,
    stream: u64,
) -> Result<()> {
    moe_decode_mx_ready_split(
        gpu, k, sc, slab, shared_l1, out, m, s, out_f32, false, stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_decode_mx_ready_split(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    slab: &ExpertSlab,
    shared_l1: [Slice; 3],
    out: DevicePtr,
    m: usize,
    s: &Shape,
    out_f32: bool,
    skip_shared: bool,
    stream: u64,
) -> Result<()> {
    let (slab_data, slab_scales) = slab.layout();
    let inter_part = (slab_data * 2) / s.hidden;
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m)
            && slab.l3
            && inter_part.is_multiple_of(64)
            && s.hidden.is_multiple_of(64),
        "dsv41_moe_decode_mx: m={m} l3={} inter_part={inter_part} hidden={}",
        slab.l3,
        s.hidden
    );
    let max_routed = (m * s.top_k).min(s.experts).min(MAX_ACTIVE_EXPERTS);
    let null = DevicePtr::NULL;
    let (grid_y, sw1_d, sw1_s, sw3_d, sw3_s) = if skip_shared {
        (max_routed as u32, null, null, null, null)
    } else {
        (
            (max_routed + 1) as u32,
            shared_l1[0].data,
            shared_l1[0].scales,
            shared_l1[1].data,
            shared_l1[1].scales,
        )
    };
    KernelLaunch::new(gpu, k.moe_up_mx)
        .grid([(inter_part / 32) as u32, grid_y, 1])
        .block([128, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(sw1_d)
        .arg_ptr(sw1_s)
        .arg_ptr(sw3_d)
        .arg_ptr(sw3_s)
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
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
    let (down_kern, down_grid, down_blk, down_flags) = if inter_part == 576
        && s.hidden.is_multiple_of(16)
    {
        (
            k.moe_down_w9_mx,
            (s.hidden / 16) as u32,
            288u32,
            u32::from(out_f32) | (u32::from(skip_shared) << 1),
        )
    } else if inter_part == 768 && s.hidden.is_multiple_of(16) {
        (
            k.moe_down_w12_mx,
            (s.hidden / 16) as u32,
            384u32,
            u32::from(out_f32) | (u32::from(skip_shared) << 1),
        )
    } else {
        (
            k.moe_down_mx,
            (s.hidden / 16) as u32,
            96u32,
            u32::from(out_f32),
        )
    };
    KernelLaunch::new(gpu, down_kern)
        .grid([down_grid, 1, 1])
        .block([down_blk, 1, 1])
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(shared_l1[2].data)
        .arg_ptr(shared_l1[2].scales)
        .arg_ptr(out)
        .arg_u32(m as u32)
        .arg_u32(s.hidden as u32)
        .arg_u32(inter_part as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_u32(down_flags)
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
        .arg_ptr(slab.scale_exc)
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
        .grid([div_ceil(n as u32, 16), groups as u32, 1])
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

/// K-split=3 fused two-projection L1 FP8 GEMV (`1 <= m <= 16`, `na/8 + nb/8 <= 256`).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv_two_mx_ks3(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    a: (Slice, DevicePtr, usize, usize),
    b: (Slice, DevicePtr, usize, usize),
    m: usize,
    cols: usize,
    stream: u64,
) -> Result<()> {
    let (wa, out_a, na, stride_a) = a;
    let (wb, out_b, nb, stride_b) = b;
    let blks = na / 8 + nb / 8;
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m)
            && na.is_multiple_of(8)
            && nb.is_multiple_of(8)
            && cols.is_multiple_of(64)
            && blks <= 256,
        "dsv41_fp8_gemv_two_mx_ks3: m={m} na={na} nb={nb} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemv_two_mx_ks3)
        .grid([blks as u32, 3, 1])
        .block([128, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(wa.data)
        .arg_ptr(wa.scales)
        .arg_ptr(out_a)
        .arg_u32(na as u32)
        .arg_ptr(wb.data)
        .arg_ptr(wb.scales)
        .arg_ptr(out_b)
        .arg_u32(nb as u32)
        .arg_ptr(sc.ks_partials)
        .arg_ptr(sc.ks_counters)
        .arg_u32(m as u32)
        .arg_u32(cols as u32)
        .arg_u32(stride_a as u32)
        .arg_u32(stride_b as u32)
        .launch(stream)
}

/// K-split=4 fused block-diagonal L1 FP8 GEMV (`wo_a` -> MXFP8, `1 <= m <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemv_groups_mx_q_ks4(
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
    if m > L3_DECODE_MAX_M {
        return super::super::l3_wide::fp8_gemm_groups_mx_q_wide_ks4(
            gpu, k, sc, w_l1, out_q, out_sf, m, groups, n, cols, stream,
        );
    }
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m)
            && n.is_multiple_of(32)
            && cols.is_multiple_of(64)
            && groups * (n / 32) <= 64,
        "dsv41_fp8_gemv_groups_mx_q_ks4: m={m} groups={groups} n={n} k={cols}"
    );
    KernelLaunch::new(gpu, k.fp8_gemv_groups_mx_q_ks4)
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

/// Unpack TP-split `wq_a + wkv` gathered buffer `[parts, m, qa_part + kv_part]`
/// BF16 into `q_low [m, q_rank]` and `key [m, kv_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn unpack_qk_parts(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    qk_parts: DevicePtr,
    q_low: DevicePtr,
    key: DevicePtr,
    m: usize,
    qa_part: usize,
    kv_part: usize,
    parts: usize,
    q_rank: usize,
    kv_dim: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        qa_part.is_multiple_of(8)
            && kv_part.is_multiple_of(8)
            && q_rank.is_multiple_of(8)
            && kv_dim.is_multiple_of(8),
        "dsv41_unpack_qk_parts: qa={qa_part} kv={kv_part} q_rank={q_rank} kv_dim={kv_dim}"
    );
    let total8 = parts * m * ((qa_part + kv_part) / 8);
    KernelLaunch::new(gpu, k.unpack_qk_parts)
        .grid([div_ceil(total8 as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(qk_parts)
        .arg_ptr(q_low)
        .arg_ptr(key)
        .arg_u32(m as u32)
        .arg_u32(qa_part as u32)
        .arg_u32(kv_part as u32)
        .arg_u32(parts as u32)
        .arg_u32(q_rank as u32)
        .arg_u32(kv_dim as u32)
        .launch(stream)
}
