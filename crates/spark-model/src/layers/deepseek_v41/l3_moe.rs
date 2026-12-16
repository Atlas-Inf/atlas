// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L3 MoE decode/verify and TP-split QK unpack launchers (`dsv41_l3.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::parts::PARTS;
use super::super::shape::Shape;
use super::super::weights::{ExpertSlab, Slice};
use super::{L3_DECODE_MAX_M, L3Kernels, L3Scratch, MAX_ACTIVE_EXPERTS};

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
    ensure!(
        (1..=L3_DECODE_MAX_M).contains(&m)
            && s.experts.is_multiple_of(8)
            && s.hidden.is_multiple_of(64),
        "route_and_union_l3: m={m} experts={} hidden={}",
        s.experts,
        s.hidden
    );
    if (1..=6).contains(&m) && s.hidden.is_multiple_of(8) {
        KernelLaunch::new(gpu, moe_k.scores_vec_bf16)
            .grid([s.experts as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(x)
            .arg_ptr(gate_row_major)
            .arg_ptr(scores)
            .arg_u32(s.hidden as u32)
            .arg_u32(s.experts as u32)
            .arg_u32(m as u32)
            .launch(stream)?;
    } else {
        let (kern, weight) = match gate_l2 {
            Some(l2) => (moe_k.scores_tc_tiled, l2),
            None => (moe_k.scores_tc, gate_row_major),
        };
        KernelLaunch::new(gpu, kern)
            .grid([(s.experts / 8) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(weight)
            .arg_ptr(scores)
            .arg_u32(s.hidden as u32)
            .arg_u32(s.experts as u32)
            .arg_u32(m as u32)
            .launch(stream)?;
    }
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
        s,
        stream,
    )
}

/// Fused top-k pick + `Dsv41MoeUnion` build in 1 CTA (`1 <= m <= 16`).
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
        .launch(stream)?;
    moe_decode_mx_ready(gpu, k, sc, slab, shared_l1, out, m, s, out_f32, stream)
}

/// Launch ONLY the shared expert `w1/w3 + SwiGLU -> shared_q/shared_sf` (18 CTAs,
/// router-independent) so it can overlap with router `scores` + `moe_pick_union`.
#[allow(clippy::too_many_arguments)]
pub fn moe_shared_up_mx(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    sc: &L3Scratch,
    shared_l1: [Slice; 3],
    m: usize,
    s: &Shape,
    stream: u64,
) -> Result<()> {
    let inter_part = s.inter / PARTS;
    let null = DevicePtr::NULL;
    KernelLaunch::new(gpu, k.moe_up_mx)
        .grid([(inter_part / 32) as u32, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(null)
        .arg_ptr(null)
        .arg_ptr(shared_l1[0].data)
        .arg_ptr(shared_l1[0].scales)
        .arg_ptr(shared_l1[1].data)
        .arg_ptr(shared_l1[1].scales)
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_ptr(sc.shared_q)
        .arg_ptr(sc.shared_sf)
        .arg_u32(m as u32)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_u64(0)
        .arg_u32(0)
        .arg_u32(0)
        .arg_f32(s.swiglu_limit)
        .arg_ptr(null)
        .arg_u32(0)
        .launch(stream)
}

/// SM121 L3 MoE up+SwiGLU+down when `sc.moe_union` is already populated.
/// When `shared_done` is Some(stream_join), skips shared in `moe_up_mx` and
/// invokes `shared_done` right before `moe_down_w9_mx`.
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
        gpu, k, sc, slab, shared_l1, out, m, s, out_f32, None, stream,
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
    join_shared: Option<&dyn Fn() -> Result<()>>,
    stream: u64,
) -> Result<()> {
    let inter_part = s.inter / PARTS;
    let (slab_data, slab_scales) = slab.layout();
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
    let (grid_y, sw1_d, sw1_s, sw3_d, sw3_s) = if join_shared.is_some() {
        (
            max_routed as u32,
            DevicePtr::NULL,
            DevicePtr::NULL,
            DevicePtr::NULL,
            DevicePtr::NULL,
        )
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
        .launch(stream)?;
    if let Some(join) = join_shared {
        join()?;
    }
    let (down_kern, down_grid, down_blk) = if inter_part == 576 && s.hidden.is_multiple_of(32) {
        (k.moe_down_w9_mx, (s.hidden / 32) as u32, 288u32)
    } else {
        (k.moe_down_mx, (s.hidden / 16) as u32, 96u32)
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
        .arg_u32(u32::from(out_f32))
        .arg_ptr(slab.scale_code)
        .arg_u32(slab.code_mat_stride as u32)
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

/// Unpack TP-split `wq_a + wkv` gathered buffer `[4, m, qa_part + kv_part]`
/// BF16 into `q_low [m, 4 * qa_part]` and `key [m, 4 * kv_part]`.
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
    stream: u64,
) -> Result<()> {
    ensure!(
        qa_part.is_multiple_of(8) && kv_part.is_multiple_of(8),
        "dsv41_unpack_qk_parts: qa={qa_part} kv={kv_part}"
    );
    let total8 = PARTS * m * ((qa_part + kv_part) / 8);
    KernelLaunch::new(gpu, k.unpack_qk_parts)
        .grid([div_ceil(total8 as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(qk_parts)
        .arg_ptr(q_low)
        .arg_ptr(key)
        .arg_u32(m as u32)
        .arg_u32(qa_part as u32)
        .arg_u32(kv_part as u32)
        .launch(stream)
}

/// Whether 1-bit lossless E8M0 scale codes for routed L3 experts are enabled
/// (default ON; disable with `ATLAS_DSV41_NO_SCALECODE=1`).
pub fn scale_code_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_SCALECODE").is_none())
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
