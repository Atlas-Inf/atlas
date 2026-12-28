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
use super::hc::SublayerParts;
use super::owned::Owned;
use super::parts::Held;
pub use super::shape::{BlockKernels, Scratch, Shape};
use super::state::PendingExpand;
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
    /// This layer's `(wq_b, wo_a, wo_b)` ranges for L2PF during `qk_gather`.
    pub(super) attn_l2pf: [(DevicePtr, usize); 4],
    /// This layer's `(gate, shared_w1, shared_w3, shared_w2)` ranges for L2PF during attn AR.
    pub(super) ffn_l2pf: [(DevicePtr, usize); 4],
    /// Next layer's L1 `(wq_a, wkv, wq_b)` weight ranges for side-stream L2PF.
    pub(super) next_l2pf: [(DevicePtr, usize); 4],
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
        super::side::gemv_f32_dispatch(
            gpu,
            &self.shared.kernels.side,
            x,
            w,
            out,
            rows,
            n,
            k,
            stream,
        )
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
        run_output_proj: bool,
        stream: u64,
    ) -> Result<()> {
        let (sc, w) = (&self.shared.scratch, &self.weights);
        anyhow::ensure!(
            (1..=sc.rows).contains(&rows),
            "layer {}: {rows} rows in a batch of at most {}",
            self.index,
            sc.rows
        );
        let pending = self
            .shared
            .handoff
            .lock()
            .expect("handoff")
            .pending_expand
            .take();
        let kept = own.map_or(rows, |o| o.count);
        let before = match pending {
            Some(p)
                if p.rows == rows
                    && p.streams == streams
                    && p.own == own
                    && self.gemm.is_some()
                    && kept >= GEMM_ROWS =>
            {
                Some(self.moe_parts(rows))
            }
            Some(p) => {
                self.run_expand_parts(gpu, p.rows, p.streams, p.own, stream)?;
                None
            }
            None => None,
        };
        let fused_mx = self.site_for(
            gpu,
            &w.hc_attn,
            false,
            true,
            before,
            rows,
            streams,
            pre,
            sc.site_pre,
            w.attn.norm,
            own,
            stream,
        )?;
        let pre_q = fused_mx || (own.is_none() && self.l1_for(rows).is_some());
        if let Some(o) = own
            && self.can_enc_cqsp64(rows, own)
        {
            return self.attention_enc_cqsp64(
                gpu,
                row,
                rows,
                state,
                position,
                comm,
                o,
                skip_compress,
                pre_q,
                run_output_proj,
                stream,
            );
        }
        self.attention_mx(
            gpu,
            row,
            rows,
            state,
            position,
            comm,
            own,
            skip_compress,
            pre_q,
            None,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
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
        self.finish_with_defer(gpu, rows, streams, pre, token_ids, comm, own, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_with_defer(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        defer_expand: bool,
        stream: u64,
    ) -> Result<()> {
        let (sc, w) = (&self.shared.scratch, &self.weights);
        let fused_mx = self.site_for(
            gpu,
            &w.hc_ffn,
            true,
            true,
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
            fused_mx || (own.is_none() && self.l1_for(rows).is_some()),
            stream,
        )?;
        let kept = own.map_or(rows, |own| own.count);
        if defer_expand && self.gemm.is_some() && kept >= GEMM_ROWS {
            self.shared.handoff.lock().expect("handoff").pending_expand =
                Some(PendingExpand { rows, streams, own });
            return Ok(());
        }
        self.run_expand_parts(gpu, rows, streams, own, stream)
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
            gpu, row, rows, streams, pre, state, position, token_ids, comm, own, false, false,
            stream,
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
        defer_expand: bool,
        stream: u64,
    ) -> Result<()> {
        if self.can_async_hc(rows, own) {
            self.flush_pending_expand(gpu, stream)?;
            self.site_prep_mx(
                gpu,
                None,
                rows,
                streams,
                pre,
                self.weights.attn.norm,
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
                true,
                Some(streams),
                stream,
            )?;
            return self.finish_overlapped(gpu, rows, streams, pre, token_ids, comm, stream);
        }
        if let Some(o) = own
            && self.can_pipe_cqsp64_moe(rows, own, comm)
        {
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
                false,
                stream,
            )?;
            return self.finish_cqsp64_pipelined(
                gpu,
                rows,
                streams,
                pre,
                token_ids,
                comm,
                o,
                defer_expand,
                stream,
            );
        }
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
            true,
            stream,
        )?;
        self.finish_with_defer(
            gpu,
            rows,
            streams,
            pre,
            token_ids,
            comm,
            own,
            defer_expand,
            stream,
        )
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
