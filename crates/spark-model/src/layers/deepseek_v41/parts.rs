// SPDX-License-Identifier: AGPL-3.0-only

//! The wide projections in four parts.
//!
//! Row-split projections (`wq_b`, `wo_a`, `w1`, `w3`) compute a quarter of the
//! output from the whole input; column-split projections (`wo_b`, `w2`,
//! `shared_w2`, `engram.wkv`) multiply a rank's local quarter of the input
//! columns and reduce once across ranks. A rank holds `PARTS / world`
//! consecutive parts.

use std::ops::Range;

use anyhow::{Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::weights::Slice;

pub const PARTS: usize = 4;
/// Rows of activations one launch of a projection takes; more go in turns,
/// and a row's bytes do not depend on which rows share its launch.
pub const TILE: usize = 8;
/// The widest row a kernel that stages its weights has room for
/// (`F4_MAX_BLOCKS` scale blocks in `dsv41_tc.cuh`).
pub const STAGED_K: usize = 8192;
/// Rows of FP32 partials the ranks gather at once: a batch of more takes
/// turns, which bounds the scratch a row of them needs.
pub const PARTIAL_ROWS: usize = 64;

/// The parts one rank computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub first: usize,
    pub count: usize,
    /// Total parts across the cluster (`4` for world sizes 1/2/4, `3` for 3-rank).
    pub total: usize,
}

impl Held {
    /// A rank alone holds every part.
    pub const ALL: Self = Self {
        first: 0,
        count: PARTS,
        total: PARTS,
    };

    pub fn of_rank(rank: usize, world: usize) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 3 | 4) && rank < world,
            "deepseek_v41: rank {rank} of {world}; the parts split over 1, 2, 3 or 4 ranks"
        );
        if world == 3 {
            return Ok(Self {
                first: rank,
                count: 1,
                total: 3,
            });
        }
        let count = PARTS / world;
        Ok(Self {
            first: rank * count,
            count,
            total: PARTS,
        })
    }

    pub fn range(&self) -> Range<usize> {
        self.first..self.first + self.count
    }

    pub fn holds(&self, part: usize) -> bool {
        self.range().contains(&part)
    }

    /// True when this rank holds every part (single-rank execution).
    pub fn is_whole(&self) -> bool {
        self.count == self.total
    }

    /// True on the 3-rank (`world_size == 3`) sharding layout.
    pub fn is_three(&self) -> bool {
        self.total == 3
    }

    /// Number of ranks participating in collectives.
    pub fn ranks(&self) -> usize {
        self.total / self.count
    }

    /// Width of one evenly-split part (`whole / self.total`).
    pub fn part_even(&self, whole: usize) -> usize {
        debug_assert!(whole.is_multiple_of(self.total));
        whole / self.total
    }

    /// Range of evenly-split part `part`.
    pub fn even_range(&self, whole: usize, part: usize) -> Range<usize> {
        let w = self.part_even(whole);
        part * w..(part + 1) * w
    }

    /// Combined range held by this rank along an evenly-split axis.
    pub fn held_even_range(&self, whole: usize) -> Range<usize> {
        let w = self.part_even(whole);
        self.first * w..(self.first + self.count) * w
    }

    /// `o_groups` range for `part`. On 3 ranks with 8 groups, splits `2 / 3 / 3`
    /// (`0..2`, `2..5`, `5..8`) so Rank 0's smaller attention shard offsets its
    /// Vision Tower VRAM.
    pub fn group_range(&self, total_groups: usize, part: usize) -> Range<usize> {
        if self.total == 3 && total_groups == 8 {
            const EDGES: [usize; 4] = [0, 2, 5, 8];
            return EDGES[part]..EDGES[part + 1];
        }
        let base = total_groups / self.total;
        let rem = total_groups % self.total;
        let start = |p: usize| p * base + p.min(rem);
        start(part)..start(part + 1)
    }

    /// Combined `o_groups` range held by this rank.
    pub fn held_group_range(&self, total_groups: usize) -> Range<usize> {
        let lo = self.group_range(total_groups, self.first).start;
        let hi = self
            .group_range(total_groups, self.first + self.count - 1)
            .end;
        lo..hi
    }

    /// Attention head range for `part` (whole `o_groups` multiples).
    pub fn heads_range(
        &self,
        total_heads: usize,
        total_groups: usize,
        part: usize,
    ) -> Range<usize> {
        let per_group = total_heads / total_groups;
        let g = self.group_range(total_groups, part);
        g.start * per_group..g.end * per_group
    }

    /// Combined attention head range held by this rank.
    pub fn held_heads_range(&self, total_heads: usize, total_groups: usize) -> Range<usize> {
        let per_group = total_heads / total_groups;
        let g = self.held_group_range(total_groups);
        g.start * per_group..g.end * per_group
    }

    /// Vocab range for `part`, aligned to 128-row tiles where possible
    /// (`129280` on 3 ranks -> `43008 / 43136 / 43136`, placing the smaller
    /// shard on Rank 0 to offset Vision Tower VRAM).
    pub fn vocab_range(&self, vocab: usize, part: usize) -> Range<usize> {
        if vocab.is_multiple_of(self.total) {
            return self.even_range(vocab, part);
        }
        let align = if vocab.is_multiple_of(128) {
            128
        } else if vocab.is_multiple_of(16) {
            16
        } else {
            1
        };
        let blocks = vocab / align;
        let base = blocks / self.total;
        let rem = blocks % self.total;
        let extra = self.total - rem;
        let start_blk = |p: usize| p * base + p.saturating_sub(extra);
        start_blk(part) * align..start_blk(part + 1) * align
    }

    /// Combined vocab range held by this rank.
    pub fn held_vocab_range(&self, vocab: usize) -> Range<usize> {
        let lo = self.vocab_range(vocab, self.first).start;
        let hi = self.vocab_range(vocab, self.first + self.count - 1).end;
        lo..hi
    }

    /// Largest single-part vocab shard across `0..self.total`.
    pub fn max_vocab_part(&self, vocab: usize) -> usize {
        (0..self.total)
            .map(|p| self.vocab_range(vocab, p).len())
            .max()
            .unwrap_or(0)
    }

    /// Equal-stride padded partition width (multiple of `align`) so `total`
    /// parts cover `whole` (`5120` on 3 ranks with `align = 16` -> `1712`).
    pub fn padded_row_stride(&self, whole: usize, align: usize) -> usize {
        if whole.is_multiple_of(self.total) && (whole / self.total).is_multiple_of(align) {
            return whole / self.total;
        }
        whole.div_ceil(self.total).div_ceil(align) * align
    }

    /// Row range of part `part` under [`Self::padded_row_stride`] (`0..1712`,
    /// `1712..3424`, `3424..5120` for `5120` on 3 ranks).
    pub fn padded_row_range(&self, whole: usize, align: usize, part: usize) -> Range<usize> {
        let stride = self.padded_row_stride(whole, align);
        (part * stride).min(whole)..((part + 1) * stride).min(whole)
    }

    /// Combined row range held by this rank under [`Self::padded_row_stride`].
    pub fn held_padded_row_range(&self, whole: usize, align: usize) -> Range<usize> {
        let lo = self.padded_row_range(whole, align, self.first).start;
        let hi = self
            .padded_row_range(whole, align, self.first + self.count - 1)
            .end;
        lo..hi
    }
}

#[derive(Clone, Copy)]
pub struct PartKernels {
    /// FP4 weights, BF16 rows out; and the same with the FP32 sum unrounded.
    pub fp4: KernelHandle,
    pub fp4_f32: KernelHandle,
    /// FP8 weights with a scale per row and 32 columns.
    pub fp8: KernelHandle,
    pub fp8_f32: KernelHandle,
    pub fp8_f32_staged: KernelHandle,
    /// The same, rounding their input to FP8 on the way in.
    pub fp8_q: KernelHandle,
    pub fp8_f32_q: KernelHandle,
    /// Two FP8 projections of one vector in a launch, and a block-diagonal
    /// one.
    pub fp8_two: KernelHandle,
    pub fp8_groups: KernelHandle,
    /// An FP8 projection of an input in pieces, and the same rounding it.
    pub fp8_pieces: KernelHandle,
    pub fp8_pieces_q: KernelHandle,
    pub round: KernelHandle,
    pub round_n: KernelHandle,
    pub slots_sum: KernelHandle,
    pub slots_sum_f32: KernelHandle,
    pub slice: KernelHandle,
}

impl PartKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let tc = |name: &str| gpu.kernel("dsv41_tc", name);
        let parts = |name: &str| gpu.kernel("dsv41_parts", name);
        Ok(Self {
            fp4: tc("dsv41_fp4_gemv_tc8")?,
            fp4_f32: tc("dsv41_fp4_gemv_tc8_f32")?,
            fp8: tc("dsv41_fp8_gemv_tc8")?,
            fp8_f32: tc("dsv41_fp8_gemv_tc8_f32")?,
            fp8_f32_staged: tc("dsv41_fp8_gemv_tc8_f32_staged")?,
            fp8_q: tc("dsv41_fp8_gemv_tc8_q")?,
            fp8_f32_q: tc("dsv41_fp8_gemv_tc8_f32_q")?,
            fp8_two: tc("dsv41_fp8_gemv_two")?,
            fp8_groups: tc("dsv41_fp8_gemv_groups")?,
            fp8_pieces: tc("dsv41_fp8_gemv_pieces")?,
            fp8_pieces_q: tc("dsv41_fp8_gemv_pieces_q")?,
            round: parts("dsv41_parts_round")?,
            round_n: parts("dsv41_parts_round_n")?,
            slots_sum: parts("dsv41_slots_sum")?,
            slots_sum_f32: parts("dsv41_slots_sum_f32")?,
            slice: parts("dsv41_slice_columns")?,
        })
    }
}

/// `rows` vectors `x` (`[rows, k]` BF16) through a tensor-core projection `w`
/// (`[n, k]`, FP4 or FP8 by `kernel`) under `scales` (`[n, k / 32]` E8M0),
/// into `out` (BF16 or FP32 by `kernel`: `out_bytes` a value), whose rows are
/// `out_stride` values apart, `n` of each written. `x` is FP8-rounded
/// already, or with a `_q` kernel as it was computed.
#[allow(clippy::too_many_arguments)]
pub fn project_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w: DevicePtr,
    scales: DevicePtr,
    out: DevicePtr,
    out_bytes: usize,
    out_stride: usize,
    rows: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    ensure!(k.is_multiple_of(32), "dsv41_gemv_tc: k {k}");
    for first in (0..rows).step_by(TILE) {
        KernelLaunch::new(gpu, kernel)
            .grid([div_ceil(n as u32, 16), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x.offset(first * k * 2))
            .arg_ptr(w)
            .arg_ptr(scales)
            .arg_ptr(out.offset(first * out_stride * out_bytes))
            .arg_u32((rows - first).min(TILE) as u32)
            .arg_u32(n as u32)
            .arg_u32(k as u32)
            .arg_u32(out_stride as u32)
            .launch(stream)?;
    }
    Ok(())
}

/// [`project_rows`] of one vector.
#[allow(clippy::too_many_arguments)]
pub fn project(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w: DevicePtr,
    scales: DevicePtr,
    out: DevicePtr,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    // One row: the width of a value does not enter.
    project_rows(gpu, kernel, x, w, scales, out, 0, n, 1, n, k, stream)
}

/// A projection's weights, rows and output, as `dsv41_fp8_gemv_two` takes
/// each of its two.
fn projection<'a>(
    launch: KernelLaunch<'a>,
    (w, n, out): (Slice, usize, DevicePtr),
) -> KernelLaunch<'a> {
    launch
        .arg_ptr(w.data)
        .arg_ptr(w.scales)
        .arg_ptr(out)
        .arg_u32(n as u32)
}

/// Two FP8 projections of the same `rows` FP8-rounded vectors `x` (`[rows,
/// k]` BF16) in one launch a tile of rows, each as [`project_rows`] would
/// compute it: `a` and `b` are `(weights, n, output [rows, n])`.
#[allow(clippy::too_many_arguments)]
pub fn project_two(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    a: (Slice, usize, DevicePtr),
    b: (Slice, usize, DevicePtr),
    k: usize,
    rows: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        k.is_multiple_of(32) && k <= STAGED_K,
        "dsv41_fp8_gemv_two: k {k}"
    );
    let blocks = div_ceil(a.1 as u32, 16) + div_ceil(b.1 as u32, 16);
    for first in (0..rows).step_by(TILE) {
        let from = |(w, n, out): (Slice, usize, DevicePtr)| (w, n, out.offset(first * n * 2));
        let launch = KernelLaunch::new(gpu, kernel)
            .grid([blocks, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x.offset(first * k * 2));
        projection(projection(launch, from(a)), from(b))
            .arg_u32(k as u32)
            .arg_u32((rows - first).min(TILE) as u32)
            .launch(stream)?;
    }
    Ok(())
}

/// A block-diagonal FP8 projection, a launch a tile of rows: group `g` of
/// `groups` is `out[row][g]` (`[n]` BF16) = `w[g]` (`[n, k]`) times
/// `x[row][g]` (`[k]` BF16, FP8-rounded already). `w` holds the groups one
/// after another, `x` and `out` a row's groups one after another.
#[allow(clippy::too_many_arguments)]
pub fn project_groups(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w: Slice,
    out: DevicePtr,
    rows: usize,
    groups: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    ensure!(k.is_multiple_of(32), "dsv41_fp8_gemv_groups: k {k}");
    for first in (0..rows).step_by(TILE) {
        KernelLaunch::new(gpu, kernel)
            .grid([div_ceil(n as u32, 32), groups as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(x.offset(first * groups * k * 2))
            .arg_ptr(w.data)
            .arg_ptr(w.scales)
            .arg_ptr(out.offset(first * groups * n * 2))
            .arg_u32(n as u32)
            .arg_u32(k as u32)
            .arg_u32((rows - first).min(TILE) as u32)
            .launch(stream)?;
    }
    Ok(())
}

/// Rows `first..first + rows` of `out` = the sum of their four `parts`,
/// added in part order and rounded. A part is `[rows, n]` FP32 and the next
/// starts `stride` values on; `out` is BF16 in the four parts a projection
/// cut by rows leaves, each `[out_rows, n / PARTS]`.
#[allow(clippy::too_many_arguments)]
pub fn round(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    parts: DevicePtr,
    out: DevicePtr,
    stride: usize,
    rows: usize,
    n: usize,
    first: usize,
    out_rows: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        n.is_multiple_of(16) && stride.is_multiple_of(4),
        "dsv41_parts_round: n {n} stride {stride}"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((rows * (n / 4)) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(parts)
        .arg_ptr(out)
        .arg_u32(rows as u32)
        .arg_u32(n as u32)
        .arg_u32(stride as u32)
        .arg_u32(first as u32)
        .arg_u32(out_rows as u32)
        .launch(stream)
}

/// Same as [`round`], summing `num_parts` FP32 partial arrays into the 4
/// sublayer output stripes `[4, out_rows, n / 4]`.
#[allow(clippy::too_many_arguments)]
pub fn round_n(
    gpu: &dyn GpuBackend,
    kernels: &PartKernels,
    parts: DevicePtr,
    out: DevicePtr,
    stride: usize,
    rows: usize,
    n: usize,
    first: usize,
    out_rows: usize,
    num_parts: usize,
    stream: u64,
) -> Result<()> {
    if num_parts == PARTS {
        return round(
            gpu,
            kernels.round,
            parts,
            out,
            stride,
            rows,
            n,
            first,
            out_rows,
            stream,
        );
    }
    ensure!(
        n.is_multiple_of(16) && stride.is_multiple_of(4) && num_parts > 0,
        "dsv41_parts_round_n: n {n} stride {stride} num_parts {num_parts}"
    );
    KernelLaunch::new(gpu, kernels.round_n)
        .grid([div_ceil((rows * (n / 4)) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(parts)
        .arg_ptr(out)
        .arg_u32(rows as u32)
        .arg_u32(n as u32)
        .arg_u32(stride as u32)
        .arg_u32(first as u32)
        .arg_u32(out_rows as u32)
        .arg_u32(num_parts as u32)
        .launch(stream)
}

/// `rows` vectors through FP8 projection `w` (`[n, k]`) whose input the
/// ranks gathered: `x` is in pieces of `piece` values a vector, a piece's
/// vectors one after another and the next piece `piece_stride` values on.
/// `out` is BF16, its rows `out_stride` values apart and `n` of each
/// written. `kernel` says whether the input is rounded to FP8 on the way in.
#[allow(clippy::too_many_arguments)]
pub fn project_pieces(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w: Slice,
    out: DevicePtr,
    out_stride: usize,
    rows: usize,
    n: usize,
    k: usize,
    piece: usize,
    piece_stride: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        k.is_multiple_of(32) && piece.is_multiple_of(64) && k.is_multiple_of(piece),
        "dsv41_fp8_gemv_pieces: k {k} in pieces of {piece}"
    );
    for first in (0..rows).step_by(TILE) {
        KernelLaunch::new(gpu, kernel)
            .grid([div_ceil(n as u32, 16), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x.offset(first * piece * 2))
            .arg_ptr(w.data)
            .arg_ptr(w.scales)
            .arg_ptr(out.offset(first * out_stride * 2))
            .arg_u32((rows - first).min(TILE) as u32)
            .arg_u32(n as u32)
            .arg_u32(k as u32)
            .arg_u32(out_stride as u32)
            .arg_u32(piece as u32)
            .arg_u32(piece as u32)
            .arg_u64(piece_stride as u64)
            .launch(stream)?;
    }
    Ok(())
}

/// The MoE's output `y` (`[rows, n]` BF16) from its experts' (`out`, `[rows,
/// slots, n]` BF16): the slots added in FP32 in slot order, and the sum
/// rounded. With `shared` (`[rows, n]` BF16, else null) the last slot is
/// read from there.
#[allow(clippy::too_many_arguments)]
pub fn slots_sum(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    out: DevicePtr,
    shared: DevicePtr,
    shared_stride: usize,
    shared_col: usize,
    y: DevicePtr,
    rows: usize,
    slots: usize,
    n: usize,
    accumulate: bool,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((rows * n) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(out)
        .arg_ptr(y)
        .arg_u32(slots as u32)
        .arg_u32(n as u32)
        .arg_u32(rows as u32)
        .arg_ptr(shared)
        .arg_u32(shared_stride as u32)
        .arg_u32(shared_col as u32)
        .arg_u32(u32::from(accumulate))
        .launch(stream)
}

/// FP32 partial sum across `slots` of `[rows, slots, n]` FP32 into `y`
/// (`[rows, n]` FP32), for column-split `w2`.
#[allow(clippy::too_many_arguments)]
pub fn slots_sum_f32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    out: DevicePtr,
    y: DevicePtr,
    rows: usize,
    slots: usize,
    n: usize,
    stream: u64,
) -> Result<()> {
    ensure!(n.is_multiple_of(4), "dsv41_slots_sum_f32: n {n}");
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((rows * (n / 4)) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(out)
        .arg_ptr(y)
        .arg_u32(slots as u32)
        .arg_u32(n as u32)
        .arg_u32(rows as u32)
        .launch(stream)
}

/// In-place BF16 AllReduce for column-split MoE: single call on 4 ranks,
/// 4 MiB chunks on 2 ranks to fit `recv_buffer`.
pub fn all_reduce_bf16(
    comm: Option<&dyn CommBackend>,
    held: Held,
    base: DevicePtr,
    bytes: usize,
    stream: u64,
) -> Result<()> {
    let Some(comm) = comm.filter(|_| !held.is_whole() && bytes > 0) else {
        return Ok(());
    };
    if held.ranks() > 2 {
        return comm.all_reduce_async(base.0, bytes, stream);
    }
    const CHUNK: usize = 4 * 1024 * 1024;
    let mut off = 0usize;
    while off < bytes {
        let len = (bytes - off).min(CHUNK);
        comm.all_reduce_async(base.offset(off).0, len, stream)?;
        off += len;
    }
    Ok(())
}

/// `dst` (`[rows, width]` bytes) = columns `first..first + width` of `src`
/// (`[rows, src_stride]` bytes).
#[allow(clippy::too_many_arguments)]
pub fn slice_columns(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    rows: usize,
    src_stride: usize,
    first: usize,
    width: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((rows * width) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u32(rows as u32)
        .arg_u32(src_stride as u32)
        .arg_u32(first as u32)
        .arg_u32(width as u32)
        .launch(stream)
}

/// Bring the other ranks' parts of `base` here, and this rank's there. A
/// part starts every `stride` bytes and `bytes` of it are in use. `recv` is
/// scratch of `PARTS * bytes`, for the transport that cannot gather in place.
#[allow(clippy::too_many_arguments)]
pub fn gather(
    gpu: &dyn GpuBackend,
    comm: Option<&dyn CommBackend>,
    held: Held,
    base: DevicePtr,
    recv: DevicePtr,
    stride: usize,
    bytes: usize,
    stream: u64,
) -> Result<()> {
    let Some(comm) = comm.filter(|_| !held.is_whole()) else {
        return Ok(());
    };
    let (mine, stride) = (held.count * bytes, held.count * stride);
    ensure!(
        held.count == 1 || stride == mine,
        "deepseek_v41: a rank that holds {} parts gathers whole parts",
        held.count
    );
    let ranks = held.ranks();
    let rank = held.first / held.count;
    if ranks == 2 && comm.supports_exchange_async(mine.min(4 * 1024 * 1024)) {
        const CHUNK: usize = 4 * 1024 * 1024;
        let (src, dst) = (base.offset(rank * stride), base.offset((1 - rank) * stride));
        if (0..mine).step_by(CHUNK).try_fold(true, |ok, off| {
            let len = (mine - off).min(CHUNK);
            Ok::<_, anyhow::Error>(
                ok && comm.exchange_async(
                    src.offset(off).0,
                    dst.offset(off).0,
                    len,
                    false,
                    stream,
                )?,
            )
        })? {
            return Ok(());
        }
    }
    if comm.supports_gather_async(mine) && comm.gather_async(base.0, stride as i64, mine, stream)? {
        return Ok(());
    }
    gpu.synchronize(stream)?;
    comm.all_gather(base.offset(rank * stride).0, recv.0, mine)?;
    for r in 0..ranks {
        gpu.copy_d2d(recv.offset(r * mine), base.offset(r * stride), mine)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "parts_test_gpu.rs"]
mod test_gpu;
