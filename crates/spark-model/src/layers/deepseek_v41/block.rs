// SPDX-License-Identifier: AGPL-3.0-only
//! One DeepSeek-V4.1 block on a batch of rows of one sequence: one for a
//! decode step, up to `shape::ROWS` consecutive positions of a prefill
//! chunk. A row's bytes do not depend on the rows beside it: every kernel
//! here computes a row from that row alone, and the projections take the
//! rows of a batch a tile at a time. A Hyper-Connection site is two
//! launches and the experts are three (`hc::site`, `moe::experts`); each is
//! held to the bytes of the plain kernels it stands for, which replay the
//! reference a step at a time.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::gemm::{GEMM_ROWS, GemmWeights};
use super::hc::{self, HcSite, SiteOut, SublayerParts};
use super::owned::Owned;
use super::parts::{Held, PARTS};
use super::profile;
pub use super::shape::{BlockKernels, Scratch, Shape};
pub use super::state::{CompressedKeys, Handoff, SeqState};
use super::weights::BlockWeights;
use crate::layers::ops::rms_norm;
use crate::weight_map::DenseWeight;

/// The pieces every block of a model shares.
#[derive(Clone)]
pub struct Shared {
    pub shape: Shape,
    /// The parts of the wide projections this rank computes.
    pub held: Held,
    pub kernels: BlockKernels,
    pub scratch: Arc<Scratch>,
    pub handoff: Arc<Mutex<Handoff>>,
}

/// A layer's part in the two-level top-k: the candidate source keeps the
/// best blocks of compressed positions, and the index sources after it
/// choose only inside them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Candidates {
    None,
    Source,
    Reader,
}

pub struct Block {
    pub index: usize,
    /// This layer's compression ratio: 0 for a window-only layer.
    pub ratio: usize,
    pub candidates: Candidates,
    /// `[rope / 2]` FP32 radians per position: the base ladder on a
    /// window-only layer, the compressed one elsewhere.
    pub freqs: DevicePtr,
    pub weights: BlockWeights,
    /// The FP8 projections as GEMM operands, for batches of
    /// [`GEMM_ROWS`] rows or more; without them
    /// every batch goes eight rows a launch.
    pub gemm: Option<GemmWeights>,
    /// The attention on tensor cores at every row count (`ops::sparse_attn`'s
    /// `batch`): a decode step, a verify's rows and a prefill's batch are then
    /// one arithmetic, which a verify needs of the first two. Without it a
    /// block attends a row at a time in the reference's order.
    pub tensor_cores: bool,
    pub shared: Shared,
}

impl Block {
    pub(super) fn norm(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        weight: DevicePtr,
        out: DevicePtr,
        rows: usize,
        width: usize,
        stream: u64,
    ) -> Result<()> {
        let weight = DenseWeight { weight };
        rms_norm(
            gpu,
            self.shared.kernels.rms_norm,
            x,
            &weight,
            out,
            rows as u32,
            width as u32,
            self.shared.shape.norm_eps,
            stream,
        )
    }

    /// `out` (`[rows, n]` FP32, not rounded) = `x` (`[rows, k]` BF16) through
    /// `w` (`[n, k]` BF16): a thread a product-run for a few rows, a GEMM
    /// for a batch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_f32(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        rows: usize,
        n: usize,
        k: usize,
        stream: u64,
    ) -> Result<()> {
        if self.gemm.is_some() && rows >= GEMM_ROWS {
            let (m, n, k) = (rows as u32, n as u32, k as u32);
            return crate::layers::ops::bf16_gemm_f32out(x, w.0, out, m, n, k, stream);
        }
        let kernel = self.shared.kernels.side.gemv_f32;
        super::side::gemv_f32_rows(gpu, kernel, x, w, out, rows, n, k, stream)
    }

    /// One Hyper-Connection site of `rows` tokens (`hc::site`): the sublayer
    /// `before` into the stream, then the input of the next, collapsed with
    /// `pre_in`, in `scratch.normed` and `scratch.quantized`. With `own`,
    /// of the rows this rank keeps the stream of, and no others: every
    /// buffer is a row a token, so those rows are where they would be.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn site(
        &self,
        gpu: &dyn GpuBackend,
        weights: &HcSite,
        before: Option<SublayerParts>,
        rows: usize,
        streams: DevicePtr,
        pre_in: DevicePtr,
        pre_out: DevicePtr,
        norm_weight: DevicePtr,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let (at, rows) = own.map_or((0, rows), |own| (own.first, own.count));
        if rows == 0 {
            return Ok(());
        }
        let (row, mix) = (at * s.hidden * 2, at * s.hc.copies * 4);
        let (streams, pre_in, pre_out) = (
            streams.offset(row * s.hc.copies),
            pre_in.offset(mix),
            pre_out.offset(mix),
        );
        let (post, comb) = (sc.post.offset(mix), sc.comb.offset(mix * s.hc.copies));
        // A part of the sublayer before is a run of rows: a later row is
        // the same number of values on in each.
        let before = before.map(|b| SublayerParts {
            parts: b.parts.offset(row / PARTS),
            rows: b.rows,
        });
        let out = SiteOut {
            collapsed: sc.x.offset(row),
            normed: sc.normed.offset(row),
            quantized: sc.quantized.offset(row),
            partials: sc.hc_partials,
        };
        // A batch's mix is a GEMM against the site's weights in three BF16
        // shares.
        let split = self
            .gemm
            .as_ref()
            .filter(|_| rows >= GEMM_ROWS)
            .map(|g| g.hc[usize::from(before.is_some())]);
        profile::stage(gpu, stream, "site", || match split {
            Some(split) => hc::site_rows(
                gpu,
                &k.hc,
                &s.hc,
                weights,
                split,
                before,
                streams,
                pre_in,
                pre_out,
                post,
                comb,
                norm_weight,
                out,
                sc.hc_sums,
                rows,
                stream,
            ),
            None => {
                let mx_out = (own.is_none() && self.l1_for(rows).is_some())
                    .then_some((sc.l3.act_q, sc.l3.act_sf));
                hc::site_mx(
                    gpu,
                    &k.hc,
                    &s.hc,
                    weights,
                    before,
                    streams,
                    pre_in,
                    pre_out,
                    post,
                    comb,
                    norm_weight,
                    out,
                    mx_out,
                    rows,
                    stream,
                )
            }
        })
    }

    /// The attention's output for a batch of `rows`, as the parts
    /// [`Block::attention`] leaves.
    pub(super) fn attention_parts(&self, rows: usize) -> SublayerParts {
        SublayerParts {
            parts: self.shared.scratch.attn_out,
            rows,
        }
    }

    /// The attention sublayer of `rows` tokens from row `row` of a pass, up
    /// to its output in [`Block::attention_parts`]. Its site collapses with
    /// `pre`, the coefficients of the site before, and leaves its own in
    /// scratch.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        state: &mut SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        skip_compress: bool,
        stream: u64,
    ) -> Result<()> {
        let (sc, w) = (&self.shared.scratch, &self.weights);
        anyhow::ensure!(
            (1..=sc.rows).contains(&rows),
            "layer {}: {rows} rows in a batch of at most {}",
            self.index,
            sc.rows
        );
        self.site(
            gpu,
            &w.hc_attn,
            None,
            rows,
            streams,
            pre,
            sc.site_pre,
            w.attn.norm,
            own,
            stream,
        )?;
        self.attention_mx(
            gpu,
            row,
            rows,
            state,
            position,
            comm,
            own,
            skip_compress,
            own.is_none() && self.l1_for(rows).is_some(),
            stream,
        )
    }

    /// The rest of the block: the attention's output into the stream, the
    /// FFN, collapsed with the attention site's pre, and its output into the
    /// stream. `pre` is left holding the FFN site's. `comm` reaches the
    /// other ranks when the routed experts are split over them.
    pub(super) fn finish(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
        );
        self.site(
            gpu,
            &w.hc_ffn,
            Some(self.attention_parts(rows)),
            rows,
            streams,
            sc.site_pre,
            pre,
            w.moe.norm,
            own,
            stream,
        )?;
        self.moe_with_mx(
            gpu,
            rows,
            token_ids,
            comm,
            own,
            own.is_none() && self.l1_for(rows).is_some(),
            stream,
        )?;
        // The MoE's output into the stream: of the rows kept here.
        let (at, kept) = own.map_or((0, rows), |own| (own.first, own.count));
        if kept == 0 {
            return Ok(());
        }
        let (row, mix) = (at * s.hidden * 2, at * s.hc.copies * 4);
        let parts = self.moe_parts(rows);
        profile::stage(gpu, stream, "expand", || {
            hc::expand_parts(
                gpu,
                k.hc.expand_parts,
                &s.hc,
                SublayerParts {
                    parts: parts.parts.offset(row / PARTS),
                    rows: parts.rows,
                },
                streams.offset(row * s.hc.copies),
                sc.post.offset(mix),
                sc.comb.offset(mix * s.hc.copies),
                kept,
                stream,
            )
        })
    }

    /// Run the block on `rows` consecutive tokens of a sequence, from
    /// `position`, which are rows `row..` of a pass. `streams` is their
    /// `[rows, copies, hidden]` BF16 stream, updated in place. `pre` is
    /// `[rows, copies]` FP32: the coefficients this block's attention is
    /// collapsed with on entry, the ones the next block's is on return.
    /// With `own`, the stream and `pre` are this rank's for its rows of the
    /// batch alone (`Owned`), on entry and on return.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        state: &mut SeqState,
        position: usize,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        self.forward_rows_with(
            gpu, row, rows, streams, pre, state, position, token_ids, comm, own, false, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows_with(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        state: &mut SeqState,
        position: usize,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        skip_compress: bool,
        stream: u64,
    ) -> Result<()> {
        self.attend(
            gpu,
            row,
            rows,
            streams,
            pre,
            state,
            position,
            comm,
            own,
            skip_compress,
            stream,
        )?;
        self.finish(gpu, rows, streams, pre, token_ids, comm, own, stream)
    }
}

#[cfg(test)]
impl Block {
    /// The attention output of a batch of one token: its parts follow one
    /// another, so it is one run.
    pub(super) fn attention_out(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<DevicePtr> {
        gpu.synchronize(stream)?;
        Ok(self.shared.scratch.attn_out)
    }

    /// Stand `output` (`[hidden]` BF16, as bytes) in for the attention
    /// output of a batch of one token.
    pub(super) fn set_attention_out(&self, gpu: &dyn GpuBackend, output: &[u8]) -> Result<()> {
        gpu.synchronize(gpu.default_stream())?;
        gpu.copy_h2d(output, self.shared.scratch.attn_out)
    }
}

#[cfg(test)]
#[path = "block_test_gpu.rs"]
mod test_gpu;
