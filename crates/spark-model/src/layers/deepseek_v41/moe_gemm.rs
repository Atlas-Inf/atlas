// SPDX-License-Identifier: AGPL-3.0-only

//! The routed experts of a large batch on the block-scaled tensor cores.
//!
//! The grouped kernels of `moe_grouped.rs` take an expert's rows 32 at a time,
//! each time reading the batch's activations again for every 16 rows of its
//! weights, and widen both operands to BF16 to multiply them: some 12 TFLOPS
//! however large the batch. This hardware multiplies the two formats as they
//! are (`dsv41_mxg.cu`): the rows' activations rounded to E4M3 codes by the
//! model's own rule, against the expert's FP4 weights where the loader put
//! them. A launch takes every (expert, 128 of its pairs, 128 of its weight
//! rows) at once.
//!
//! A launch streams every chosen expert's weights from memory, which no
//! batch makes quicker, so this pays from some thousands of rows up
//! ([`expert_gemm_rows`]). The products are the row-at-a-time kernels'; the
//! FP32 sums are in another order.

use std::ops::Range;

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::l3::{self, L3_DECODE_MAX_M, MXG_L3_SHARED};
use super::moe_grouped::Plan;
use super::moe_prefill::PrefillMoe;
use super::parts::{Held, PARTS};
use super::shape::Shape;
use super::weights::ExpertSlab;

/// The fewest rows a batch's routed experts go through these with, unless
/// `ATLAS_DSV41_EXPERT_GEMM_ROWS` names another (0 for never).
const EXPERT_GEMM_ROWS: usize = 129;

/// A tile's pairs, a block's threads and its shared memory
/// (`MXG_THREADS`, `MXG_SHARED` in `dsv41_mxg.cu`).
const TILE: usize = 128;
const SHARED: u32 = 49_664;

/// That number as this process has it.
pub fn expert_gemm_rows() -> usize {
    std::env::var("ATLAS_DSV41_EXPERT_GEMM_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            if l3::enabled() {
                L3_DECODE_MAX_M + 1
            } else {
                EXPERT_GEMM_ROWS
            }
        })
}

/// A plan's pairs as the tiles of a launch: up to `TILE` of an expert's
/// run of pairs each.
pub struct Runs {
    /// `[tiles, 3]` u32: expert, first pair, pairs.
    tiles: Vec<u32>,
    /// `[rows, top_k]` i32: pair index for `(row, slot)`.
    pair_of: Vec<i32>,
    pairs: usize,
}

impl Runs {
    /// `plan` is of `rows` rows, each with `top_k` chosen experts among its
    /// `slots` outputs.
    pub fn new(plan: &Plan, rows: usize, top_k: usize, slots: usize) -> Self {
        let mut runs: Vec<[usize; 3]> = Vec::new();
        for tile in plan.tiles.chunks_exact(3) {
            let (expert, first, count) = (tile[0] as usize, tile[1] as usize, tile[2] as usize);
            match runs.last_mut() {
                Some(run) if run[0] == expert => run[2] += count,
                _ => runs.push([expert, first, count]),
            }
        }
        let mut tiles = Vec::new();
        for [expert, first, count] in runs {
            for at in (0..count).step_by(TILE) {
                tiles.extend([expert, first + at, (count - at).min(TILE)].map(|v| v as u32));
            }
        }
        let mut pair_of = vec![0i32; rows * top_k];
        for (pair, &out) in plan.out_row.iter().enumerate() {
            let out = out as usize;
            pair_of[out / slots * top_k + out % slots] = pair as i32;
        }
        Self {
            tiles,
            pair_of,
            pairs: plan.pairs(),
        }
    }

    fn tile_count(&self) -> usize {
        self.tiles.len() / 3
    }

    pub fn pairs(&self) -> usize {
        self.pairs
    }
}

/// One part of a batch's hidden activations as a rank sends it: the pairs'
/// codes, their scales, and then the shared expert's rows the same way,
/// codes and then scales ([`Self::shared_rows`]).
#[derive(Clone, Copy)]
pub struct Sent {
    /// Bytes of a part, and from one part to the next.
    pub bytes: usize,
    /// Where the scales and the shared expert's rows start in a part.
    pub scales: usize,
    pub shared: usize,
}

impl Sent {
    pub fn new(pairs: usize, rows: usize, part_rows: usize) -> Self {
        // Each on a 16-byte boundary, which the copies want.
        let scales = pairs * part_rows;
        let shared = scales + (pairs * part_rows / 32).next_multiple_of(16);
        Self {
            bytes: (shared + rows * part_rows + rows * part_rows / 32).next_multiple_of(16),
            scales,
            shared,
        }
    }

    /// The shared expert's `rows` rows of a part, from [`Self::shared`] on.
    #[allow(dead_code)]
    pub fn shared_rows(&self, rows: usize, part_rows: usize) -> super::gemm::Sent {
        super::gemm::Sent {
            groups: 1,
            piece: part_rows,
            bytes: self.bytes,
            scales: rows * part_rows,
        }
    }
}

/// One launch's two halves of 64 weight rows a block: where each half's
/// projection is in an expert, how far apart the blocks' rows and the
/// halves' are, and where each half's outputs go.
struct Halves {
    projections: [usize; 2],
    row_step: usize,
    half_row: usize,
    out: [DevicePtr; 2],
    /// The halves are a gate and an up projection, and the launch leaves
    /// their activation in codes instead.
    act: Option<Act>,
}

/// Where a launch leaves the pairs' hidden activations, and what it makes
/// them with: `codes` (`[pairs, part_rows]` E4M3), `scales` (`[pairs,
/// part_rows / 32]` E8M0), a pair's weight (`[pairs]` FP32) and the SwiGLU
/// clamp.
#[derive(Clone, Copy)]
pub struct Act {
    pub codes: DevicePtr,
    pub scales: DevicePtr,
    pub weights: DevicePtr,
    pub limit: f32,
}

/// The kernels and working buffers of these launches, for batches of up to
/// `rows` rows.
pub struct ExpertGemm {
    quant: KernelHandle,
    multiply: KernelHandle,
    multiply_l3: KernelHandle,
    pairs_sum: KernelHandle,
    pub(super) pairs_sum_rs_fused: KernelHandle,
    /// The batch's input as E4M3 codes, `[rows, hidden]`; and its scales
    /// `[rows, hidden / 32]` on the way in.
    codes: DevicePtr,
    sf: DevicePtr,
    pub(super) tiles: DevicePtr,
    pub(super) pair_of: DevicePtr,
    /// `[pairs, hidden / PARTS]` BF16 stripe output in pair order.
    pub(super) pair_out: DevicePtr,
    /// Fast GPU-planned, L2-banded prefill MoE path on L3 slabs.
    pub(super) prefill: Option<PrefillMoe>,
    /// The fewest rows of a batch this takes.
    pub from: usize,
    /// Kept for span tests (`moe_spans.rs`).
    #[allow(dead_code)]
    pub first_span: usize,
    pairs: usize,
    max_tiles: usize,
}

impl ExpertGemm {
    pub fn alloc(gpu: &dyn GpuBackend, s: &Shape, rows: usize) -> Result<Self> {
        Self::alloc_with_alias(gpu, s, rows, Held::ALL, None)
    }

    /// Like [`Self::alloc`], optionally aliasing `codes` and `sf` into a dead
    /// attention scratch region (`alias = Some((ptr, bytes))`, e.g. `sc.q`)
    /// since MoE and Attention phases never overlap.
    pub fn alloc_with_alias(
        gpu: &dyn GpuBackend,
        s: &Shape,
        rows: usize,
        held: Held,
        alias: Option<(DevicePtr, usize)>,
    ) -> Result<Self> {
        let (pairs, part_rows, part_n) =
            (rows * s.top_k, held.part_even(s.inter), s.hidden / PARTS);
        ensure!(
            s.hidden.is_multiple_of(128)
                && s.inter.is_multiple_of(128)
                && part_rows.is_multiple_of(64)
                && part_n.is_multiple_of(128),
            "deepseek_v41: experts [{}, {}] are not the tensor-core kernel's",
            s.inter,
            s.hidden
        );
        // An expert's run ends in at most one tile that is not full.
        let max_tiles = s.experts + pairs / TILE;
        let prefill = PrefillMoe::try_alloc(gpu, s, rows, held)?;
        let pair_out = if prefill.is_some() && rows > 4096 {
            DevicePtr::NULL
        } else {
            gpu.alloc(pairs * part_n * 2)?
        };
        let codes_bytes = rows.next_multiple_of(held.total) * s.hidden;
        let sf_bytes = pairs * s.inter / 32;
        let align256 = |n: usize| n.next_multiple_of(256);
        let (codes, sf) = match alias {
            Some((base, cap)) if align256(codes_bytes) + sf_bytes <= cap => {
                (base, base.offset(align256(codes_bytes)))
            }
            _ => (gpu.alloc(codes_bytes)?, gpu.alloc(sf_bytes)?),
        };
        Ok(Self {
            quant: gpu.kernel("dsv41_mx", "dsv41_mx_quant")?,
            multiply: gpu.kernel("dsv41_mxg", "dsv41_mxg")?,
            multiply_l3: gpu.kernel("dsv41_l3", "dsv41_mxg_l3")?,
            pairs_sum: gpu.kernel("dsv41_mx", "dsv41_pairs_sum")?,
            pairs_sum_rs_fused: gpu.kernel("dsv41_mx", "dsv41_pairs_sum_rs_fused")?,
            // Rows gathered a part each fill whole parts.
            codes,
            sf,
            tiles: gpu.alloc(max_tiles * 3 * 4)?,
            pair_of: gpu.alloc(pairs * 4)?,
            pair_out,
            prefill,
            from: expert_gemm_rows(),
            first_span: spans::first_span(),
            pairs,
            max_tiles,
        })
    }

    /// Put `runs` on the device synchronously (used by tests).
    #[cfg(test)]
    pub fn upload(&self, gpu: &dyn GpuBackend, runs: &Runs) -> Result<()> {
        self.upload_async(gpu, runs, gpu.default_stream())?;
        gpu.synchronize(gpu.default_stream())
    }

    /// Put `runs` on the device asynchronously on `stream`.
    pub fn upload_async(&self, gpu: &dyn GpuBackend, runs: &Runs, stream: u64) -> Result<()> {
        ensure!(
            runs.pairs <= self.pairs && runs.tile_count() <= self.max_tiles,
            "deepseek_v41: {} pairs in {} tiles, room for {} in {}",
            runs.pairs,
            runs.tile_count(),
            self.pairs,
            self.max_tiles
        );
        let mut tiles = Vec::with_capacity(runs.tiles.len() * 4);
        for &r in &runs.tiles {
            tiles.extend_from_slice(&r.to_le_bytes());
        }
        let mut pair_of = Vec::with_capacity(runs.pair_of.len() * 4);
        for &p in &runs.pair_of {
            pair_of.extend_from_slice(&p.to_le_bytes());
        }
        gpu.copy_h2d_async(&tiles, self.tiles, stream)?;
        gpu.copy_h2d_async(&pair_of, self.pair_of, stream)
    }

    /// Rows `first..first + rows` of the batch's input as codes and scales,
    /// rounded to FP8: `x` is those rows' `k` values each (BF16). Every
    /// row's are in place before [`Self::project_in`]: rounded here, or a
    /// rank's own rows here and the others' gathered ([`Self::input`]).
    pub fn round_rows(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        first: usize,
        rows: usize,
        k: usize,
        stream: u64,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.quant)
            .grid([div_ceil((rows * k / 32) as u32, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(self.codes.offset(first * k))
            .arg_ptr(self.sf.offset(first * k / 32))
            .arg_u32(rows as u32)
            .arg_u32(k as u32)
            .arg_u32(k as u32)
            .arg_u32(0)
            .arg_u64(0)
            .arg_u32(0)
            .launch(stream)
    }

    /// The batch's input as [`Self::round_rows`] leaves it: codes, `hidden`
    /// bytes a row, and scales, `hidden / 32`. Half the bytes of its values,
    /// and what the ranks gather of each other's rows.
    pub fn input(&self) -> (DevicePtr, DevicePtr) {
        (self.codes, self.sf)
    }

    /// One launch of `tiles` of the tiles through `n` weight rows of `k`
    /// values of their experts. A pair's codes are row `a_rows[pair]` of `codes`, or
    /// the pair's own with no `a_rows`, in pieces of `piece[0]` values
    /// `piece[1]` bytes apart, or in one run when that is 0; its outputs are
    /// `out_stride` values after the pair's before.
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        tiles: Range<usize>,
        codes: DevicePtr,
        sf: DevicePtr,
        piece: [usize; 2],
        a_rows: DevicePtr,
        halves: Halves,
        row_byte_off: [usize; 2],
        n: usize,
        k: usize,
        out_stride: usize,
        stream: u64,
    ) -> Result<()> {
        if tiles.is_empty() {
            return Ok(());
        }
        let (data, scales) = slab.layout();
        let at = |projection: usize| (projection * (data + scales)) as u32;
        let [p0, p1] = halves.projections;
        let act = halves.act;
        let (kern, blk, shm) = if slab.l3 {
            (self.multiply_l3, 256u32, MXG_L3_SHARED)
        } else {
            (self.multiply, TILE as u32, SHARED)
        };
        let mut launch = KernelLaunch::new(gpu, kern)
            .grid([(n / halves.row_step) as u32, tiles.len() as u32, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(codes)
            .arg_ptr(sf)
            .arg_ptr(a_rows)
            .arg_ptr(slab.base)
            .arg_ptr(self.tiles.offset(tiles.start * 3 * 4))
            .arg_ptr(halves.out[0])
            .arg_ptr(halves.out[1])
            .arg_u64(slab.stride() as u64)
            .arg_u32(at(p0) + row_byte_off[0] as u32)
            .arg_u32(at(p1) + row_byte_off[0] as u32)
            .arg_u32(at(p0) + data as u32 + row_byte_off[1] as u32)
            .arg_u32(at(p1) + data as u32 + row_byte_off[1] as u32)
            .arg_u32(halves.row_step as u32)
            .arg_u32(halves.half_row as u32)
            .arg_u32(k as u32)
            .arg_u32(out_stride as u32)
            .arg_u32(piece[0] as u32)
            .arg_u64(piece[1] as u64)
            .arg_ptr(act.map_or(DevicePtr::NULL, |act| act.codes))
            .arg_ptr(act.map_or(DevicePtr::NULL, |act| act.scales))
            .arg_ptr(act.map_or(DevicePtr::NULL, |act| act.weights))
            .arg_f32(act.map_or(0.0, |act| act.limit))
            .arg_u32(n as u32);
        if slab.l3 {
            launch = launch
                .arg_ptr(slab.scale_code)
                .arg_ptr(slab.scale_exc)
                .arg_u32(slab.code_mat_stride as u32)
                .arg_u32(p0 as u32)
                .arg_u32(p1 as u32)
                .arg_u32((row_byte_off[0] >> 9) as u32)
                .arg_u32(data as u32);
        }
        launch.launch(stream)
    }

    /// The way in, of the pairs of `tiles`: `gate_up` gets a pair's
    /// `part_rows` gate values and, `pairs * part_rows` values on, its up
    /// values (BF16), from the batch's input in codes
    /// ([`Self::round_rows`]); `row_of` is each pair's row. With `act` the
    /// launch leaves the pairs' activation in codes instead ([`Act`]),
    /// those `moe_grouped::activate_codes` makes of `gate_up`, which it
    /// then does not write.
    #[allow(clippy::too_many_arguments)]
    pub fn project_in(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        runs: &Runs,
        tiles: Range<usize>,
        row_of: DevicePtr,
        gate_up: DevicePtr,
        act: Option<Act>,
        part_rows: usize,
        hidden: usize,
        stream: u64,
    ) -> Result<()> {
        // A block's two halves are the same 64 rows of the gate and of the
        // up projection, which read the same codes.
        let halves = Halves {
            projections: [0, 1],
            row_step: 64,
            half_row: 0,
            out: [gate_up, gate_up.offset(runs.pairs * part_rows * 2)],
            act,
        };
        self.launch(
            gpu,
            slab,
            tiles,
            self.codes,
            self.sf,
            [0, 0],
            row_of,
            halves,
            [0, 0],
            part_rows,
            hidden,
            part_rows,
            stream,
        )
    }

    /// Striped column-split down projection: writes `[pairs, hidden / PARTS]`
    /// BF16 into `self.pair_out` for `stripe`.
    #[allow(clippy::too_many_arguments)]
    pub fn project_out(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        span: &Span,
        inner: DevicePtr,
        sent: Sent,
        part_rows: usize,
        hidden: usize,
        stripe: usize,
        stream: u64,
    ) -> Result<()> {
        let part_n = hidden / PARTS;
        if span.pairs.is_empty() {
            return Ok(());
        }
        let row_start = stripe * part_n;
        let row_byte_off = [row_start * (part_rows / 2), row_start * (part_rows / 32)];
        let halves = Halves {
            projections: [2, 2],
            row_step: 128,
            half_row: 64,
            out: [self.pair_out, self.pair_out],
            act: None,
        };
        self.launch(
            gpu,
            slab,
            span.tiles.clone(),
            inner,
            inner.offset(sent.scales),
            [0, 0],
            DevicePtr::NULL,
            halves,
            row_byte_off,
            part_n,
            part_rows,
            part_n,
            stream,
        )
    }

    /// Sum `self.pair_out` (`[pairs, n]` BF16) + `shared` into `y` (`[rows, n]`
    /// BF16) using 8-wide vectorized `dsv41_pairs_sum` (bit-exact FP32 sum order).
    #[allow(clippy::too_many_arguments)]
    pub fn sum(
        &self,
        gpu: &dyn GpuBackend,
        shared: DevicePtr,
        shared_stride: usize,
        shared_col: usize,
        y: DevicePtr,
        rows: usize,
        top_k: usize,
        n: usize,
        accumulate: bool,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            n.is_multiple_of(8) && shared_stride.is_multiple_of(8) && shared_col.is_multiple_of(8),
            "dsv41_pairs_sum: n {n}, shared_stride {shared_stride}, shared_col {shared_col}"
        );
        KernelLaunch::new(gpu, self.pairs_sum)
            .grid([div_ceil((rows * (n / 8)) as u32, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(self.pair_out)
            .arg_ptr(self.pair_of)
            .arg_ptr(shared)
            .arg_ptr(y)
            .arg_u32(top_k as u32)
            .arg_u32(n as u32)
            .arg_u32(rows as u32)
            .arg_u32(shared_stride as u32)
            .arg_u32(shared_col as u32)
            .arg_u32(u32::from(accumulate))
            .launch(stream)
    }
}

#[path = "moe_spans.rs"]
mod spans;
pub use spans::Span;

#[cfg(test)]
#[path = "moe_gemm_test_gpu.rs"]
mod test_gpu;
