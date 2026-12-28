// SPDX-License-Identifier: AGPL-3.0-only

//! A projection held by its input's columns (`parts.rs`): a part is every
//! row's values of a quarter of the input, with their scales. A rank whose
//! own output is that quarter projects it without waiting for the others',
//! and the ranks add what each found.

use std::ops::Range;

use anyhow::{Result, ensure};
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::WeightStore;

use super::parts::{self, Held, PARTS, PartKernels};
use super::weights::{Fp8Proj, Parted, Slice, fp8};

/// The parts `held` of `whole` by arbitrary column ranges `range_fn(part)`,
/// each `[n, width]` with scales `[n, width / 32]`, in allocations of their
/// own. Supports both equal splits and uneven splits (e.g. `2 / 3 / 3`
/// `o_groups` on 3 ranks).
pub(super) fn columns_ranges<F>(
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    whole: &Fp8Proj,
    held: Held,
    range_fn: F,
    stream: u64,
) -> Result<Parted>
where
    F: Fn(usize) -> Range<usize>,
{
    let (n, k) = (whole.n, whole.k);
    let mut out = [None; PARTS];
    for part in held.range() {
        let range = range_fn(part);
        let width = range.len();
        ensure!(
            range.end <= k && range.start.is_multiple_of(32) && width.is_multiple_of(32),
            "columns {range:?} of {k} are not whole 32-column scale blocks"
        );
        let (data, scales) = (gpu.alloc(n * width)?, gpu.alloc(n * width / 32)?);
        parts::slice_columns(
            gpu,
            kernels.slice,
            whole.w.data,
            data,
            n,
            k,
            range.start,
            width,
            stream,
        )?;
        parts::slice_columns(
            gpu,
            kernels.slice,
            whole.w.scales,
            scales,
            n,
            k / 32,
            range.start / 32,
            width / 32,
            stream,
        )?;
        out[part] = Some(Slice { data, scales });
    }
    gpu.synchronize(stream)?;
    Ok(out)
}

/// The parts `held` of `whole` by its columns, each `[n, k / held.total]` with
/// scales `[n, k / held.total / 32]`, in allocations of their own.
#[allow(dead_code)]
pub(super) fn columns(
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    whole: &Fp8Proj,
    held: Held,
    stream: u64,
) -> Result<Parted> {
    let k = whole.k;
    ensure!(
        k.is_multiple_of(held.total * 32),
        "{k} columns do not split in {} parts of whole scale blocks",
        held.total
    );
    columns_ranges(
        gpu,
        kernels,
        whole,
        held,
        |part| held.even_range(k, part),
        stream,
    )
}

/// [`columns_ranges`] of the projection named `prefix` in `store`. It reads
/// the store's copy of the whole, so it comes before whatever lets that go
/// ([`fp8_held`](super::weights::fp8_held)).
pub(super) fn fp8_columns_ranges<F>(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    prefix: &str,
    held: Held,
    range_fn: F,
    stream: u64,
) -> Result<Parted>
where
    F: Fn(usize) -> Range<usize>,
{
    let whole = fp8(store, gpu, prefix)?;
    let out = columns_ranges(gpu, kernels, &whole, held, range_fn, stream);
    // The whole's scales by rows were made for this.
    gpu.free(whole.w.scales)?;
    out
}

/// [`columns`] of the projection named `prefix` in `store`.
#[allow(dead_code)]
pub(super) fn fp8_columns(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    prefix: &str,
    held: Held,
    stream: u64,
) -> Result<Parted> {
    let whole = fp8(store, gpu, prefix)?;
    let out = columns(gpu, kernels, &whole, held, stream);
    gpu.free(whole.w.scales)?;
    out
}

/// Let go of what [`columns`] allocated.
pub(super) fn free_columns(gpu: &dyn GpuBackend, parts: &Parted) -> Result<()> {
    for part in parts.iter().flatten() {
        gpu.free(part.data)?;
        gpu.free(part.scales)?;
    }
    Ok(())
}
