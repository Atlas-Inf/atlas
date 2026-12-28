// SPDX-License-Identifier: AGPL-3.0-only

//! The token with the largest logit of each of a step's rows, without the
//! whole head (`dsv41_head.cu`): a rank reads the FP8 copy of its quarter of
//! the head, half the bytes, and the head itself only for the tokens the
//! copy cannot rule out ([`head_bound`](super::head_bound)). The pick is the
//! token `argmax_bf16` finds in the whole head's row, by the head's own
//! bytes; nothing else of the row is computed, so a step that wants more
//! than its largest logit runs the head.

use anyhow::{Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

pub use super::head_bound::{HeadFp4, HeadFp6};
use super::head_bound::row_bounds;
use super::l3::{self, L3Kernels};
use super::parts::{self, Held, PARTS, PartKernels};
use super::weights::Slice;
use crate::weight_map::Mxfp8Weight;

/// Rows a pick takes: covers decode, DSpark verify, 127-draft copy spec, and
/// batched C=16 multi-sequence verify.
pub const ROWS: usize = 128;
/// Blocks that add a row's kept tokens, four tokens each at a time: one or
/// two tokens are kept of most rows, and of a flat row the whole part, which
/// this many blocks a row read about as fast as the head is read whole.
const BLOCKS: usize = 48;
/// Threads of a block that scans a part's tokens (`DSV41_HEAD_THREADS`).
const SCAN: u32 = 1024;
/// Bytes of a part's lower bounds, and of its blocks' best, of every row.
const LOW: usize = ROWS * 8;
const FOUND: usize = ROWS * BLOCKS * 8;
/// Head rows whose bounds the host computes at a time.
const LOAD_ROWS: usize = 2048;

#[derive(Clone, Copy)]
struct HeadKernels {
    coarse: KernelHandle,
    coarse_l1: KernelHandle,
    coarse_l1_wide: KernelHandle,
    low: KernelHandle,
    keep: KernelHandle,
    fp6_act: KernelHandle,
    fp4_screen: KernelHandle,
    fp4_screen_wide: KernelHandle,
    fp4_screen_wide64: KernelHandle,
    fp6_screen: KernelHandle,
    fp6_screen_wide: KernelHandle,
    fp6_screen_wide64: KernelHandle,
    fp6_keep: KernelHandle,
    exact: KernelHandle,
    pick: KernelHandle,
}

pub struct HeadPick {
    kernels: HeadKernels,
    held: Held,
    /// Tokens of a part, starting global token ID of `held.first`, and hidden width.
    n: usize,
    first_tok: usize,
    hidden: usize,
    /// The head's rows of the parts held, BF16, and their FP8 copy (row-major + L1 tiled).
    head: DevicePtr,
    copy: Mxfp8Weight,
    copy_l1: Option<Slice>,
    /// Shared MXFP6 E2M3 table + exact Cauchy-Schwarz bounds (131 MB/rank).
    fp6: Option<HeadFp6>,
    /// Optional 0-ULP certified MXFP4 E2M1 table + Cauchy-Schwarz bounds (110 MB TP=3 / 83 MB TP=4).
    fp4: Option<HeadFp4>,
    /// 2x residual MXFP8 activation scratch (`[ROWS * 2, hidden]` + scales + norms).
    fp6_act_q: DevicePtr,
    fp6_act_sf: DevicePtr,
    fp6_norms: DevicePtr,
    /// `[held, n]` FP32: a token's bound (unused when `fp6` is active).
    bound: DevicePtr,
    /// `[held, ROWS, n]`: a row's coarse logits (FP32) and kept tokens.
    coarse: DevicePtr,
    list: DevicePtr,
    /// `[held, ROWS]`: how many tokens a row keeps.
    count: DevicePtr,
    /// Every part's [`LOW`] and [`FOUND`], as the ranks gather them.
    low: DevicePtr,
    found: DevicePtr,
    recv: DevicePtr,
    /// `[ROWS]` u32: the picks.
    picked: DevicePtr,
}

impl HeadPick {
    /// `head` and `copy` are the rows of the parts `held`, `n` tokens a
    /// part: builds `HeadFp6` on SM121 when no shared table is supplied.
    pub fn load(
        gpu: &dyn GpuBackend,
        head: DevicePtr,
        copy: Mxfp8Weight,
        held: Held,
        n: usize,
        hidden: usize,
    ) -> Result<Self> {
        Self::load_with_fp6(gpu, head, copy, held, n, hidden, None)
    }

    /// Like [`Self::load`], optionally reusing a `HeadFp6` already quantized by `Draft`.
    pub fn load_with_fp6(
        gpu: &dyn GpuBackend,
        head: DevicePtr,
        copy: Mxfp8Weight,
        held: Held,
        n: usize,
        hidden: usize,
        shared_fp6: Option<HeadFp6>,
    ) -> Result<Self> {
        Self::load_with_fp6_at(gpu, head, copy, held, n, held.first * n, hidden, shared_fp6)
    }

    /// Like [`Self::load_with_fp6`], with explicit starting global token ID
    /// `first_tok` for uneven vocab shards (e.g. `43008 / 43136 / 43136` on 3 ranks).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_fp6_at(
        gpu: &dyn GpuBackend,
        head: DevicePtr,
        copy: Mxfp8Weight,
        held: Held,
        n: usize,
        first_tok: usize,
        hidden: usize,
        shared_fp6: Option<HeadFp6>,
    ) -> Result<Self> {
        Self::load_with_cert_at(
            gpu, head, copy, held, n, first_tok, hidden, shared_fp6, None,
        )
    }

    /// Like [`Self::load_with_fp6_at`], also accepting a shared 0-ULP certified
    /// [`HeadFp4`] table (`ATLAS_DSV41_HEAD_FP4=1`, credited to `knapcio/ds41-fast`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_cert_at(
        gpu: &dyn GpuBackend,
        head: DevicePtr,
        copy: Mxfp8Weight,
        held: Held,
        n: usize,
        first_tok: usize,
        hidden: usize,
        shared_fp6: Option<HeadFp6>,
        shared_fp4: Option<HeadFp4>,
    ) -> Result<Self> {
        ensure!(
            !copy.tiled && hidden.is_multiple_of(32) && n.is_multiple_of(16),
            "deepseek_v41: the head's pick over {n} tokens a part of {hidden} values"
        );
        let rows = held.count * n;
        let stream = gpu.default_stream();
        gpu.synchronize(stream)?;
        let of = |name: &str| gpu.kernel("dsv41_head", name);
        let l3_k = L3Kernels::load(gpu)?;
        let prefer_fp4 = std::env::var("ATLAS_DSV41_HEAD_FP4").as_deref() == Ok("1");
        let fp4 = if prefer_fp4 {
            if let Some(shared) = shared_fp4 {
                Some(shared)
            } else if l3::enabled() && n.is_multiple_of(16) && hidden.is_multiple_of(64) {
                Some(HeadFp4::build(gpu, head, rows, hidden, stream)?)
            } else {
                None
            }
        } else {
            None
        };
        let fp6 = if fp4.is_some() {
            None
        } else if let Some(shared) = shared_fp6 {
            Some(shared)
        } else if l3::enabled() && n.is_multiple_of(16) && hidden.is_multiple_of(64) {
            Some(HeadFp6::build(gpu, head, rows, hidden, stream)?)
        } else {
            None
        };
        let (fp6_act_q, fp6_act_sf, fp6_norms, bound, copy_l1) = if fp4.is_some() || fp6.is_some() {
            (
                gpu.alloc(ROWS * 2 * hidden)?,
                gpu.alloc(ROWS * 2 * (hidden / 32))?,
                gpu.alloc(ROWS * 8)?,
                DevicePtr::NULL,
                None,
            )
        } else {
            let mut bounds = Vec::with_capacity(rows);
            let (mut w, mut codes, mut scales) = (Vec::new(), Vec::new(), Vec::new());
            for first in (0..rows).step_by(LOAD_ROWS) {
                let some = (rows - first).min(LOAD_ROWS);
                w.resize(some * hidden * 2, 0u8);
                codes.resize(some * hidden, 0u8);
                scales.resize(some * hidden / 32, 0u8);
                gpu.copy_d2h(head.offset(first * hidden * 2), &mut w)?;
                gpu.copy_d2h(copy.data.offset(first * hidden), &mut codes)?;
                gpu.copy_d2h(copy.scales.offset(first * hidden / 32), &mut scales)?;
                let w: Vec<u16> = w
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                bounds.extend(row_bounds(&w, &codes, &scales, hidden));
            }
            let bound = gpu.alloc(rows * 4)?;
            let bytes: Vec<u8> = bounds.iter().flat_map(|b| b.to_le_bytes()).collect();
            gpu.copy_h2d(&bytes, bound)?;
            let copy_l1 = if l3::enabled() && n.is_multiple_of(8) && hidden.is_multiple_of(64) {
                let src = Slice {
                    data: copy.data,
                    scales: copy.scales,
                };
                let tiled = l3::alloc_l1_fp8(gpu, &l3_k, src, rows, hidden, stream)?;
                gpu.synchronize(stream)?;
                Some(tiled)
            } else {
                None
            };
            (
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                bound,
                copy_l1,
            )
        };
        Ok(Self {
            kernels: HeadKernels {
                coarse: PartKernels::load(gpu)?.fp8_f32_staged,
                coarse_l1: l3_k.fp8_gemv_bf16_l1,
                coarse_l1_wide: l3_k.fp8_gemv_bf16_l1_wide,
                low: of("dsv41_head_low")?,
                keep: of("dsv41_head_keep")?,
                fp6_act: of("dsv41_head_act_2x_mx")?,
                fp4_screen: of("dsv41_head_fp4_screen")?,
                fp4_screen_wide: of("dsv41_head_fp4_screen_wide")?,
                fp4_screen_wide64: of("dsv41_head_fp4_screen_wide64")?,
                fp6_screen: of("dsv41_head_fp6_screen")?,
                fp6_screen_wide: of("dsv41_head_fp6_screen_wide")?,
                fp6_screen_wide64: of("dsv41_head_fp6_screen_wide64")?,
                fp6_keep: of("dsv41_head_fp6_keep")?,
                exact: of("dsv41_head_exact")?,
                pick: of("dsv41_head_pick")?,
            },
            held,
            n,
            first_tok,
            hidden,
            head,
            copy,
            copy_l1,
            fp6,
            fp4,
            fp6_act_q,
            fp6_act_sf,
            fp6_norms,
            bound,
            coarse: gpu.alloc(held.count * ROWS * n * 4)?,
            list: gpu.alloc(held.count * ROWS * n * 4)?,
            count: gpu.alloc(held.count * ROWS * 4)?,
            low: gpu.alloc(PARTS * LOW)?,
            found: gpu.alloc(PARTS * FOUND)?,
            recv: gpu.alloc(PARTS * FOUND)?,
            picked: gpu.alloc(ROWS * 4)?,
        })
    }

    /// The token with the largest logit of each of the `rows` rows of `x`
    /// (`[rows, hidden]` BF16, as the head reads them), queued on `stream`:
    /// `[rows]` u32 on the device, the same on every rank. With `mark`, the
    /// rows of logits the step leaves uncomputed are marked so
    /// ([`Mark::read`]).
    pub fn pick(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        x: DevicePtr,
        rows: usize,
        mark: Option<Mark>,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            (1..=ROWS).contains(&rows),
            "deepseek_v41: the head's pick of {rows} rows"
        );
        let (k, n, hidden) = (&self.kernels, self.n, self.hidden);
        let (rows32, n32, hidden32) = (rows as u32, n as u32, hidden as u32);
        let own = |i: usize| {
            (
                self.coarse.offset(i * ROWS * n * 4),
                self.bound.offset(i * n * 4),
                self.list.offset(i * ROWS * n * 4),
                self.count.offset(i * ROWS * 4),
            )
        };
        let low_bytes = if self.fp4.is_some() || self.fp6.is_some() {
            rows * 4
        } else {
            rows * 8
        };
        let found_bytes = rows * BLOCKS * 8;
        if let Some(fp4) = self.fp4 {
            KernelLaunch::new(gpu, k.fp6_act)
                .grid([rows32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x)
                .arg_ptr(self.fp6_act_q)
                .arg_ptr(self.fp6_act_sf)
                .arg_ptr(self.fp6_norms)
                .arg_ptr(self.low)
                .arg_ptr(self.count)
                .arg_u32(rows32)
                .arg_u32(hidden32)
                .arg_u32(self.held.first as u32)
                .arg_u32(self.held.count as u32)
                .arg_u32(ROWS as u32)
                .launch(stream)?;
            let part_tiles = (n / 16) * (hidden / 64);
            let grid_x = (n / 16) as u32;
            for (i, part) in self.held.range().enumerate() {
                let (coarse, _, _, _) = own(i);
                let w_data = fp4.data.offset(i * part_tiles * 512);
                let w_sf = fp4.sf.offset(i * part_tiles * 32);
                let b_part = fp4.bounds.offset(i * n * 8);
                for start in (0..rows).step_by(64) {
                    let m = (rows - start).min(64);
                    let kern = if m <= 8 {
                        k.fp4_screen
                    } else if m <= 32 {
                        k.fp4_screen_wide
                    } else {
                        k.fp4_screen_wide64
                    };
                    KernelLaunch::new(gpu, kern)
                        .grid([grid_x, 1, 1])
                        .block([128, 1, 1])
                        .arg_ptr(self.fp6_act_q.offset(start * 2 * hidden))
                        .arg_ptr(self.fp6_act_sf.offset(start * 2 * (hidden / 32)))
                        .arg_ptr(w_data)
                        .arg_ptr(w_sf)
                        .arg_ptr(b_part)
                        .arg_ptr(self.fp6_norms.offset(start * 8))
                        .arg_ptr(coarse.offset(start * n * 4))
                        .arg_ptr(self.low.offset((part * rows + start) * 4))
                        .arg_u32(m as u32)
                        .arg_u32(n32)
                        .arg_u32(hidden32)
                        .launch(stream)?;
                }
            }
        } else if let Some(fp6) = self.fp6 {
            KernelLaunch::new(gpu, k.fp6_act)
                .grid([rows32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x)
                .arg_ptr(self.fp6_act_q)
                .arg_ptr(self.fp6_act_sf)
                .arg_ptr(self.fp6_norms)
                .arg_ptr(self.low)
                .arg_ptr(self.count)
                .arg_u32(rows32)
                .arg_u32(hidden32)
                .arg_u32(self.held.first as u32)
                .arg_u32(self.held.count as u32)
                .arg_u32(ROWS as u32)
                .launch(stream)?;
            let part_tiles = (n / 16) * (hidden / 64);
            let grid_x = (n / 16) as u32;
            for (i, part) in self.held.range().enumerate() {
                let (coarse, _, _, _) = own(i);
                let w_lo = fp6.lo.offset(i * part_tiles * 512);
                let w_hi = fp6.hi.offset(i * part_tiles * 256);
                let w_sf = fp6.sf.offset(i * part_tiles * 32);
                let b_part = fp6.bounds.offset(i * n * 8);
                for start in (0..rows).step_by(64) {
                    let m = (rows - start).min(64);
                    let kern = if m <= 8 {
                        k.fp6_screen
                    } else if m <= 32 {
                        k.fp6_screen_wide
                    } else {
                        k.fp6_screen_wide64
                    };
                    KernelLaunch::new(gpu, kern)
                        .grid([grid_x, 1, 1])
                        .block([128, 1, 1])
                        .arg_ptr(self.fp6_act_q.offset(start * 2 * hidden))
                        .arg_ptr(self.fp6_act_sf.offset(start * 2 * (hidden / 32)))
                        .arg_ptr(w_lo)
                        .arg_ptr(w_hi)
                        .arg_ptr(w_sf)
                        .arg_ptr(b_part)
                        .arg_ptr(self.fp6_norms.offset(start * 8))
                        .arg_ptr(coarse.offset(start * n * 4))
                        .arg_ptr(self.low.offset((part * rows + start) * 4))
                        .arg_u32(m as u32)
                        .arg_u32(n32)
                        .arg_u32(hidden32)
                        .launch(stream)?;
                }
            }
        } else {
            for (i, part) in self.held.range().enumerate() {
                let (coarse, bound, _, count) = own(i);
                let at = i * n * hidden;
                if let Some(l1) = self.copy_l1 {
                    for start in (0..rows).step_by(64) {
                        let m = (rows - start).min(64);
                        let (kern, grid_x) = if m <= l3::L3_DECODE_MAX_M {
                            (k.coarse_l1, n.div_ceil(16) as u32)
                        } else {
                            (k.coarse_l1_wide, (n / 8) as u32)
                        };
                        KernelLaunch::new(gpu, kern)
                            .grid([grid_x, 1, 1])
                            .block([128, 1, 1])
                            .arg_ptr(x.offset(start * hidden * 2))
                            .arg_ptr(l1.data.offset(at))
                            .arg_ptr(l1.scales.offset(at / 32))
                            .arg_ptr(coarse.offset(start * n * 4))
                            .arg_u32(m as u32)
                            .arg_u32(n32)
                            .arg_u32(hidden32)
                            .arg_u32(n32)
                            .launch(stream)?;
                    }
                } else {
                    parts::project_rows(
                        gpu,
                        k.coarse,
                        x,
                        self.copy.data.offset(at),
                        self.copy.scales.offset(at / 32),
                        coarse,
                        4,
                        n,
                        rows,
                        n,
                        hidden,
                        stream,
                    )?;
                }
                KernelLaunch::new(gpu, k.low)
                    .grid([rows32, 1, 1])
                    .block([SCAN, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(coarse)
                    .arg_ptr(bound)
                    .arg_ptr(self.low.offset(part * low_bytes))
                    .arg_ptr(count)
                    .arg_u32(n32)
                    .arg_u32(hidden32)
                    .launch(stream)?;
            }
        }
        parts::gather(
            gpu, comm, self.held, self.low, self.recv, low_bytes, low_bytes, stream,
        )?;
        for (i, part) in self.held.range().enumerate() {
            let (coarse, bound, list, count) = own(i);
            if let Some(cert_bounds) = self.fp4.map(|f| f.bounds).or_else(|| self.fp6.map(|f| f.bounds)) {
                KernelLaunch::new(gpu, k.fp6_keep)
                    .grid([rows32, 1, 1])
                    .block([SCAN, 1, 1])
                    .arg_ptr(coarse)
                    .arg_ptr(cert_bounds.offset(i * n * 8))
                    .arg_ptr(self.fp6_norms)
                    .arg_ptr(self.low)
                    .arg_ptr(list)
                    .arg_ptr(count)
                    .arg_u32(n32)
                    .arg_u32(self.held.total as u32)
                    .arg_u32(rows32)
                    .launch(stream)?;
            } else {
                KernelLaunch::new(gpu, k.keep)
                    .grid([rows32, 1, 1])
                    .block([SCAN, 1, 1])
                    .arg_ptr(coarse)
                    .arg_ptr(bound)
                    .arg_ptr(self.low)
                    .arg_ptr(list)
                    .arg_ptr(count)
                    .arg_u32(n32)
                    .arg_u32(self.held.total as u32)
                    .arg_u32(rows32)
                    .launch(stream)?;
            }
            KernelLaunch::new(gpu, k.exact)
                .grid([BLOCKS as u32, rows32, 1])
                .block([256, 1, 1])
                .arg_ptr(x)
                .arg_ptr(self.head.offset(i * n * hidden * 2))
                .arg_ptr(list)
                .arg_ptr(count)
                .arg_ptr(self.found.offset(part * found_bytes))
                .arg_u32(n32)
                .arg_u32(hidden32)
                .arg_u32((self.first_tok + i * n) as u32)
                .launch(stream)?;
        }
        parts::gather(
            gpu,
            comm,
            self.held,
            self.found,
            self.recv,
            found_bytes,
            found_bytes,
            stream,
        )?;
        KernelLaunch::new(gpu, k.pick)
            .grid([1, 1, 1])
            .block([rows32, 1, 1])
            .arg_ptr(self.found)
            .arg_ptr(self.picked)
            .arg_ptr(mark.map_or(DevicePtr::NULL, |m| m.logits))
            .arg_u32(rows32)
            .arg_u32(BLOCKS as u32)
            .arg_u32(self.held.total as u32)
            .arg_u32(rows32)
            .arg_u32(mark.map_or(0, |m| m.vocab as u32))
            .arg_u32(mark.map_or(0, |m| m.step))
            .launch(stream)?;
        Ok(self.picked)
    }
}

impl HeadPick {
    /// Device buffer `[ROWS]` u32 holding the last pick's argmax token IDs.
    pub fn picked(&self) -> DevicePtr {
        self.picked
    }

    /// How many tokens each of the last pick's `rows` rows kept, over the
    /// parts held: what the head itself was read for. Waits for the stream.
    pub fn kept(&self, gpu: &dyn GpuBackend, rows: usize) -> Result<Vec<u32>> {
        let mut bytes = vec![0u8; self.held.count * ROWS * 4];
        gpu.copy_d2h(self.count, &mut bytes)?;
        let count = |i: usize| u32::from_le_bytes([0, 1, 2, 3].map(|b| bytes[4 * i + b]));
        Ok((0..rows)
            .map(|row| (0..self.held.count).map(|i| count(i * ROWS + row)).sum())
            .collect())
    }
}

/// How a pick marks the rows of logits it did not compute: where they are,
/// `vocab` BF16 values a row, and which step picks.
#[derive(Clone, Copy)]
pub struct Mark {
    pub logits: DevicePtr,
    pub vocab: usize,
    pub step: u32,
}

impl Mark {
    /// Bytes of a row's mark, at its start.
    pub const BYTES: usize = 16;

    /// The token a row's first bytes say `step` picked, if they are that
    /// step's mark (`DSV41_HEAD_MARK`) and not logits or another step's.
    pub fn read(bytes: &[u8; Self::BYTES], step: u32) -> Option<u32> {
        let word = |i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        let pair = |i: usize| u32::from(word(i)) | u32::from(word(i + 1)) << 16;
        ((0..4).all(|i| word(i) == 0x7fc1 + i as u16) && pair(4) == step).then(|| pair(6))
    }
}

#[cfg(test)]
#[path = "head_test_gpu.rs"]
mod test_gpu;
