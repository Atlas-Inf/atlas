// SPDX-License-Identifier: AGPL-3.0-only

//! 100% GPU-resident Wide SM121 L3 MoE launchers (`17 <= M <= 128`, zero host
//! sync, zero 128-row padding waste, single `all_reduce_bf16`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::l3::{L3_DECODE_MAX_M, L3Kernels, L3Scratch};
use super::parts::PARTS;
use super::shape::Shape;
use super::weights::ExpertSlab;

/// Maximum row count served by the 100% GPU-resident Wide L3 MoE kernels.
pub const L3_WIDE_MAX_M: usize = 128;

/// Maximum `(row, chosen_expert)` pairs supported by `Dsv41MoeWideUnion` (`128 * 8`).
pub const L3_WIDE_MAX_PAIRS: usize = 1024;

/// Maximum experts supported by `Dsv41MoeWideUnion`.
pub const L3_WIDE_MAX_EXPERTS: usize = 512;

/// Whether the 100% GPU-resident Wide L3 MoE path is enabled (default ON;
/// disable with `ATLAS_DSV41_NO_L3_WIDE=1` for A/B comparisons).
pub fn wide_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_L3_WIDE").is_none())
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
    let inter_part = s.inter / PARTS;
    let (slab_data, slab_scales) = slab.layout();
    let pairs = m * s.top_k;
    ensure!(
        (L3_DECODE_MAX_M + 1..=L3_WIDE_MAX_M).contains(&m)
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
        .arg_u32(m as u32)
        .arg_u32(s.top_k as u32)
        .arg_u32(s.experts as u32)
        .launch(stream)?;
    let max_active = pairs.min(s.experts);
    KernelLaunch::new(gpu, k.moe_up_mx_wide)
        .grid([(inter_part / 32) as u32, max_active as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(sc.act_q)
        .arg_ptr(sc.act_sf)
        .arg_ptr(slab.base)
        .arg_ptr(sc.moe_union)
        .arg_ptr(sc.inner_q)
        .arg_ptr(sc.inner_sf)
        .arg_u32(inter_part as u32)
        .arg_u32(s.hidden as u32)
        .arg_u64(slab.stride() as u64)
        .arg_u32(slab_data as u32)
        .arg_u32(slab_scales as u32)
        .arg_f32(s.swiglu_limit)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.moe_down_wide_mx)
        .grid([(s.hidden / 32) as u32, max_active as u32, 1])
        .block([192, 1, 1])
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

#[cfg(test)]
#[path = "l3_test_wide_gpu.rs"]
mod test_wide_gpu;

#[cfg(test)]
#[path = "l3_test_multi_attn_gpu.rs"]
mod test_multi_attn_gpu;
