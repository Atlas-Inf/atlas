// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L3 MoE decode/verify and TP-split QK unpack launchers (`dsv41_l3.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::parts::PARTS;
use super::super::shape::Shape;
use super::super::weights::{ExpertSlab, Slice};
use super::{L3_DECODE_MAX_M, L3Kernels, L3Scratch, MAX_ACTIVE_EXPERTS};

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
    let max_routed = (m * s.top_k).min(s.experts).min(MAX_ACTIVE_EXPERTS);
    KernelLaunch::new(gpu, k.moe_up_mx)
        .grid([(inter_part / 32) as u32, (max_routed + 1) as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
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
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_f32(s.swiglu_limit)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.moe_down_mx)
        .grid([(s.hidden / 32) as u32, 1, 1])
        .block([192, 1, 1])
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
