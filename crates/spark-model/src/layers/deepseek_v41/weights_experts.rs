// SPDX-License-Identifier: AGPL-3.0-only

//! A block's routed experts from a checkpoint: the part of each that a rank
//! computes, in one slab a part (`weights.rs`).

use anyhow::{Context, Result, ensure};
use spark_runtime::fast_weights::{Limits, SliceAxis, SliceBytes, read_ahead, read_deferred_slice};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use super::l3::{self, L3Kernels};
use super::parts::{self, PartKernels};
use super::shape::Shape;
use super::weights::ExpertSlab;

/// How far the reads of a block's experts run ahead of the device, which takes
/// them one at a time. On GB10 a TP3 rank's reads of a layer take 3.5 s one at
/// a time and 0.6 s eight at a time; sixteen are no faster and hold more.
const READ_AHEAD: Limits = Limits {
    readers: 8,
    items: 64,
    bytes: 256 << 20,
};

/// One tensor of a routed expert: `[rows, row_bytes]` bytes, of which a part
/// keeps rows or columns.
struct ExpertTensor {
    name: String,
    rows: usize,
    row_bytes: usize,
    axis: SliceAxis,
}

/// Every tensor of the routed experts of the block named `layer`, in the order
/// the slab takes them: by expert, then `w1`, `w3`, `w2`, then weight, scale.
fn expert_tensors(layer: &str, experts: usize, inter: usize, hidden: usize) -> Vec<ExpertTensor> {
    let mut out = Vec::with_capacity(experts * 6);
    for expert in 0..experts {
        for (w, rows, columns, axis) in [
            ("w1", inter, hidden, SliceAxis::Rows),
            ("w3", inter, hidden, SliceAxis::Rows),
            ("w2", hidden, inter, SliceAxis::Cols),
        ] {
            for (tensor, row_bytes) in [("weight", columns / 2), ("scale", columns / 32)] {
                out.push(ExpertTensor {
                    name: format!("{layer}.ffn.experts.{expert}.{w}.{tensor}"),
                    rows,
                    row_bytes,
                    axis,
                });
            }
        }
    }
    out
}

/// Part `part` of `total` of one routed-expert tensor into `dst`: `1 / total`
/// of its rows or of its columns. `read` is that part where the loader left
/// the tensor on disk; without it the tensor is on the device.
#[allow(clippy::too_many_arguments)]
fn expert_part(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    tensor: &ExpertTensor,
    read: Option<SliceBytes>,
    part: usize,
    total: usize,
    dst: DevicePtr,
    stream: u64,
) -> Result<()> {
    if let Some(bytes) = read {
        return gpu.copy_h2d((*bytes).as_ref(), dst);
    }
    let &ExpertTensor {
        ref name,
        rows,
        row_bytes,
        axis,
    } = tensor;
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
    let compact_scales = use_l3 && l3::compact_scales_enabled() && !layer.starts_with("mtp.");
    let data_bytes = inter_part * hidden / 2;
    let scale_bytes = inter_part * hidden / 32;
    let slab_scales = if compact_scales { 0 } else { scale_bytes };
    let mat_stride = if compact_scales {
        l3::scale_code_mat_stride(scale_bytes)
    } else {
        0
    };
    let max_exc_tiles = if compact_scales {
        shape.experts * 3 * (scale_bytes / 32)
    } else {
        0
    };
    let mut slab = ExpertSlab {
        base: gpu.alloc(shape.experts * 3 * (data_bytes + slab_scales))?,
        data: data_bytes,
        scales: slab_scales,
        l3: use_l3,
        scale_code: if compact_scales {
            gpu.alloc(shape.experts * 3 * mat_stride)?
        } else {
            DevicePtr::NULL
        },
        scale_exc: DevicePtr::NULL,
        code_mat_stride: mat_stride,
    };
    let staging = if use_l3 {
        let tiled_s = if compact_scales {
            gpu.alloc(scale_bytes)?
        } else {
            DevicePtr::NULL
        };
        Some((gpu.alloc(data_bytes)?, gpu.alloc(scale_bytes)?, tiled_s))
    } else {
        None
    };
    let compact_tmp = if compact_scales {
        let exc_staging = gpu.alloc(max_exc_tiles * 32)?;
        let exc_counter = gpu.alloc(4)?;
        gpu.memset_zero_async(exc_counter, 4, stream)?;
        Some((exc_staging, exc_counter))
    } else {
        None
    };
    let tensors = expert_tensors(layer, shape.experts, inter, hidden);
    let read = |i: usize| -> Result<Option<SliceBytes>> {
        let t = &tensors[i];
        if store.contains(&t.name) {
            return Ok(None);
        }
        read_deferred_slice(store, &t.name, t.rows, t.row_bytes, t.axis, part, total).map(Some)
    };
    let take = |i: usize, bytes: Option<SliceBytes>| -> Result<()> {
        let (expert, projection, is_scale) = (i / 6, i % 6 / 2, i % 2 == 1);
        let slice = slab.slice(expert, projection);
        let (dst_d, dst_s, tiled_s) =
            staging.unwrap_or((slice.data, slice.scales, DevicePtr::NULL));
        let dst = if is_scale { dst_s } else { dst_d };
        expert_part(
            store,
            gpu,
            kernels,
            &tensors[i],
            bytes,
            part,
            total,
            dst,
            stream,
        )
        .with_context(|| tensors[i].name.clone())?;
        if !is_scale || staging.is_none() {
            return Ok(());
        }
        let (nr, nc) = if projection < 2 {
            (inter_part, hidden)
        } else {
            (hidden, inter_part)
        };
        let tile_scales_dst = if compact_scales {
            tiled_s
        } else {
            slice.scales
        };
        l3::tile_fp4(
            gpu,
            l3_kernels,
            dst_d,
            dst_s,
            slice.data,
            tile_scales_dst,
            nr,
            nc,
            stream,
        )?;
        if let Some((exc_staging, exc_counter)) = compact_tmp {
            let mat_idx = expert * 3 + projection;
            l3::build_scale_code_compact_mat(
                gpu,
                l3_kernels,
                tile_scales_dst,
                slab.scale_code.offset(mat_idx * mat_stride),
                exc_staging,
                exc_counter,
                scale_bytes,
                max_exc_tiles,
                stream,
            )?;
        }
        Ok(())
    };
    // A column slice is taken from the whole matrix, so that is what it holds.
    let bytes = |i: usize| match tensors[i].axis {
        SliceAxis::Rows => tensors[i].rows / total * tensors[i].row_bytes,
        SliceAxis::Cols => tensors[i].rows * tensors[i].row_bytes,
    };
    read_ahead(READ_AHEAD, tensors.len(), bytes, read, take)?;
    if let Some((exc_staging, exc_counter)) = compact_tmp {
        gpu.synchronize(stream)?;
        let mut raw_cnt = [0u8; 4];
        gpu.copy_d2h(exc_counter, &mut raw_cnt)?;
        let total_exc = u32::from_le_bytes(raw_cnt) as usize;
        ensure!(
            total_exc <= max_exc_tiles,
            "deepseek_v41: compact scale exception overflow {total_exc} > {max_exc_tiles}"
        );
        let exc_bytes = total_exc.max(1) * 32;
        let scale_exc = gpu.alloc(exc_bytes)?;
        if total_exc > 0 {
            gpu.copy_d2d(exc_staging, scale_exc, total_exc * 32)?;
        }
        slab.scale_exc = scale_exc;
        gpu.free(exc_staging)?;
        gpu.free(exc_counter)?;
        if layer == "layers.0" || layer == "mtp.0" {
            let raw_mib = (shape.experts * 3 * scale_bytes) as f64 / (1024.0 * 1024.0);
            let compact_mib =
                (shape.experts * 3 * mat_stride + exc_bytes) as f64 / (1024.0 * 1024.0);
            let pct = total_exc as f64 * 100.0 / max_exc_tiles.max(1) as f64;
            tracing::info!(
                "DeepSeek-V4.1 {layer}: compact L3 scales {raw_mib:.1} MiB -> {compact_mib:.1} MiB \
                 ({total_exc}/{max_exc_tiles} exc tiles, {pct:.2}%)"
            );
        }
    } else if use_l3 && l3::scale_code_enabled() {
        let (sc_buf, sc_stride) =
            l3::build_scale_code(gpu, l3_kernels, &slab, shape.experts, stream)?;
        slab.scale_code = sc_buf;
        slab.code_mat_stride = sc_stride;
        gpu.synchronize(stream)?;
    } else {
        gpu.synchronize(stream)?;
    }
    if let Some((tmp_d, tmp_s, tiled_s)) = staging {
        gpu.free(tmp_d)?;
        gpu.free(tmp_s)?;
        if !tiled_s.is_null() {
            gpu.free(tiled_s)?;
        }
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

#[cfg(test)]
#[path = "weights_experts_tests.rs"]
mod tests;
