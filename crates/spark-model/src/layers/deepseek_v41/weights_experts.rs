// SPDX-License-Identifier: AGPL-3.0-only

//! A block's routed experts from a checkpoint: the part of each that a rank
//! computes, in one slab a part (`weights.rs`).

use anyhow::{Context, Result, ensure};
use spark_runtime::fast_weights::{SliceAxis, with_deferred_slice};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use super::l3::{self, L3Kernels};
use super::parts::{self, PartKernels};
use super::shape::Shape;
use super::weights::ExpertSlab;

/// Part `part` of `total` of one routed-expert tensor `name` (`[rows,
/// row_bytes]` bytes) into `dst`: `1 / total` of its rows or of its columns.
/// The tensor is read from disk where the loader left it there, and from the
/// device otherwise.
#[allow(clippy::too_many_arguments)]
fn expert_part(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    name: &str,
    rows: usize,
    row_bytes: usize,
    axis: SliceAxis,
    part: usize,
    total: usize,
    dst: DevicePtr,
    stream: u64,
) -> Result<()> {
    if !store.contains(name) {
        return with_deferred_slice(store, name, rows, row_bytes, axis, part, total, |bytes| {
            gpu.copy_h2d(bytes, dst)
        });
    }
    let whole = store.get(name)?;
    ensure!(
        whole.shape == [rows, row_bytes] && whole.dtype.byte_size() == 1,
        "{name}: {:?} {:?}, expected [{rows}, {row_bytes}] bytes",
        whole.dtype,
        whole.shape
    );
    match axis {
        SliceAxis::Rows => {
            let bytes = rows / total * row_bytes;
            gpu.synchronize(stream)?;
            gpu.copy_d2d(whole.ptr.offset(part * bytes), dst, bytes)
        }
        SliceAxis::Cols => {
            let width = row_bytes / total;
            parts::slice_columns(
                gpu,
                kernels.slice,
                whole.ptr,
                dst,
                rows,
                row_bytes,
                part * width,
                width,
                stream,
            )
        }
    }
}

/// Part `part` of `total` of every routed expert of the block named `layer`.
#[allow(clippy::too_many_arguments)]
pub(super) fn expert_slab(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    l3_kernels: &L3Kernels,
    shape: &Shape,
    layer: &str,
    part: usize,
    total: usize,
    stream: u64,
) -> Result<ExpertSlab> {
    let (inter, hidden) = (shape.inter, shape.hidden);
    ensure!(
        inter.is_multiple_of(total * 32) && hidden.is_multiple_of(32),
        "deepseek_v41: experts [{inter}, {hidden}] do not split in {total} parts"
    );
    let inter_part = inter / total;
    let use_l3 = l3::enabled() && inter_part.is_multiple_of(64) && hidden.is_multiple_of(64);
    let data_bytes = inter_part * hidden / 2;
    let scale_bytes = inter_part * hidden / 32;
    let mut slab = ExpertSlab {
        base: gpu.alloc(shape.experts * 3 * (data_bytes + scale_bytes))?,
        data: data_bytes,
        scales: scale_bytes,
        l3: use_l3,
        scale_code: DevicePtr::NULL,
        code_mat_stride: 0,
    };
    let staging = if use_l3 {
        Some((gpu.alloc(data_bytes)?, gpu.alloc(scale_bytes)?))
    } else {
        None
    };
    for expert in 0..shape.experts {
        let prefix = format!("{layer}.ffn.experts.{expert}");
        for (projection, name, rows, columns, axis) in [
            (0, "w1", inter, hidden, SliceAxis::Rows),
            (1, "w3", inter, hidden, SliceAxis::Rows),
            (2, "w2", hidden, inter, SliceAxis::Cols),
        ] {
            let slice = slab.slice(expert, projection);
            let (dst_d, dst_s) = staging.unwrap_or((slice.data, slice.scales));
            for (tensor, row_bytes, dst) in [
                ("weight", columns / 2, dst_d),
                ("scale", columns / 32, dst_s),
            ] {
                expert_part(
                    store,
                    gpu,
                    kernels,
                    &format!("{prefix}.{name}.{tensor}"),
                    rows,
                    row_bytes,
                    axis,
                    part,
                    total,
                    dst,
                    stream,
                )
                .with_context(|| format!("{prefix}.{name}.{tensor}"))?;
            }
            if staging.is_some() {
                let (nr, nc) = if projection < 2 {
                    (inter_part, hidden)
                } else {
                    (hidden, inter_part)
                };
                l3::tile_fp4(
                    gpu,
                    l3_kernels,
                    dst_d,
                    dst_s,
                    slice.data,
                    slice.scales,
                    nr,
                    nc,
                    stream,
                )?;
            }
        }
    }
    if use_l3 && l3::scale_code_enabled() {
        let (sc_buf, sc_stride) =
            l3::build_scale_code(gpu, l3_kernels, &slab, shape.experts, stream)?;
        slab.scale_code = sc_buf;
        slab.code_mat_stride = sc_stride;
    }
    gpu.synchronize(stream)?;
    if let Some((tmp_d, tmp_s)) = staging {
        gpu.free(tmp_d)?;
        gpu.free(tmp_s)?;
    }
    Ok(slab)
}

/// Free the store's own copies of a block's routed experts, where it has
/// them on the device: the slabs hold every byte of them.
pub(super) fn release_experts(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    layer: &str,
    experts: usize,
) -> Result<()> {
    for expert in 0..experts {
        for projection in ["w1", "w2", "w3"] {
            for tensor in ["weight", "scale"] {
                let name = format!("{layer}.ffn.experts.{expert}.{projection}.{tensor}");
                if store.contains(&name) {
                    store.reclaim(gpu, &name)?;
                }
            }
        }
    }
    Ok(())
}
