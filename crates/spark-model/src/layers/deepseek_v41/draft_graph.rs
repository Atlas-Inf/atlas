// SPDX-License-Identifier: AGPL-3.0-only

//! Single-CUDA-graph body of [`Draft::pass`]: captures stages 0..2, collapse,
//! norm, FP4 L3 head, all 5 FP8 Markov rounds with 8-byte RDMA gathers, close,
//! and GPU confidence head into one graph per sequence.

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::super::draft_ops;
use super::super::draft_seq::{self, DraftSeq};
use super::super::hc;
use super::super::l3;
use super::super::parts;
use super::super::profile;
use super::Draft;

/// Kill switch: `ATLAS_DSV41_NO_GRAPHS=1` disables DeepSeek-V4.1 CUDA graphs.
pub(crate) fn graphs_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("ATLAS_DSV41_NO_GRAPHS").as_deref() == Ok("1"))
}

impl Draft {
    /// Whether this pass can replay the graph-captured body.
    pub(super) fn can_graph_body(&self, rows: usize) -> bool {
        !graphs_disabled()
            && !profile::active()
            && self.has_fast_head()
            && self.markov_head_fp8.is_some()
            && rows <= l3::L3_DECODE_MAX_M
    }

    /// Run the post-ingest draft body through the per-sequence CUDA graph cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass_body_graphed(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        token: u32,
        len: usize,
        rows: usize,
        seq: &DraftSeq,
        stream: u64,
    ) -> Result<()> {
        let forgotten = draft_seq::drain_forgotten_ids();
        if !forgotten.is_empty() {
            self.graphs.evict(gpu, |&(id, _)| forgotten.contains(&id));
            self.tree_head_graphs
                .evict(gpu, |&(id, _)| forgotten.contains(&id));
        }
        let mut pos_bytes = [0u8; 64];
        for r in 0..rows {
            pos_bytes[r * 4..r * 4 + 4].copy_from_slice(&((len + r) as u32).to_le_bytes());
        }
        gpu.copy_h2d_async(
            &pos_bytes[..rows * 4],
            self.stages[0].shared.scratch.step_positions,
            stream,
        )?;
        gpu.copy_h2d_async(&token.to_le_bytes(), self.buffers.step_token, stream)?;
        self.stages[0]
            .shared
            .scratch
            .beside
            .join_bg_if_dirty(gpu, stream)?;
        self.graphs
            .run_with((seq.seq_id, rows), gpu, comm, stream, |c| {
                self.pass_body_dev(gpu, c, &seq.windows, rows, stream)
            })
    }

    /// Graph-capturable body: ZERO host scalars (`token`, `len`), ZERO host syncs.
    fn pass_body_dev(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        windows: &[DevicePtr],
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let hidden = s.hidden;
        hc::start(
            gpu,
            &k.hc,
            &s.hc,
            b.embeds_single,
            b.streams,
            b.pre,
            rows,
            stream,
        )?;
        let can_fuse = self.stages.iter().all(|st| st.can_async_hc(rows, None));
        let last_stage = self.stages.len().saturating_sub(1);
        for (i, (stage, window)) in self.stages.iter().zip(windows).enumerate() {
            stage.forward_drafts_prepared_dev(
                gpu,
                rows,
                b.streams,
                b.pre,
                *window,
                can_fuse && i > 0,
                can_fuse && i < last_stage,
                comm,
                stream,
            )?;
        }
        self.stages[0]
            .shared
            .scratch
            .beside
            .join_bg_if_dirty(gpu, stream)?;
        hc::collapse(
            gpu,
            k.hc.collapse,
            &s.hc,
            b.streams,
            b.pre,
            b.x,
            rows,
            stream,
        )?;
        self.norm(gpu, b.x, self.norm, b.normed, rows, stream)?;
        let (m, bytes) = (&self.markov, self.markov.max_bytes_top2(self.held));
        let logits = |part: usize| self.part_logits(part, rows);
        let m_fp8 = self
            .markov_head_fp8
            .expect("can_graph_body checked markov_head_fp8");
        let sc = &self.stages[0].shared.scratch.l3;
        l3::act_quant_mx(
            gpu,
            &self.kernels.l3,
            b.normed,
            sc.act_q,
            sc.act_sf,
            rows,
            hidden,
            stream,
        )?;
        self.project_head_l3(gpu, rows, logits, stream)?;
        let total_parts = self.held.total;
        let winner = |row: usize| b.winners.offset(row * total_parts * 16);
        let none = DevicePtr::NULL;
        for row in 0..rows {
            let (before, chosen, margin_out, before_count, tok_ptr) = match row {
                0 => (none, none, none, 0, b.step_token),
                _ => (
                    winner(row - 1),
                    b.drafts.offset((row - 1) * 4),
                    b.margins.offset((row - 1) * 4),
                    total_parts,
                    none,
                ),
            };
            for (i, part) in self.held.range().enumerate() {
                let range = m.part_range(self.held, part);
                let part_n = range.len();
                let (of_row, mine) = (
                    logits(part).offset(row * part_n * 4),
                    b.found.offset(i * bytes),
                );
                let at = self.part_vocab_offset(part) * m.rank;
                draft_ops::markov_round_fp8_top2_ptr_range(
                    gpu,
                    &self.own,
                    m,
                    range.clone(),
                    m_fp8.data.offset(at),
                    m_fp8.scales.offset(at / 32),
                    of_row,
                    before,
                    mine,
                    chosen,
                    margin_out,
                    before_count,
                    0,
                    tok_ptr,
                    stream,
                )?;
                let last_tok_ptr = if row == 0 {
                    b.step_token
                } else {
                    b.drafts.offset((row - 1) * 4)
                };
                draft_ops::markov_reduce_top2(
                    gpu,
                    &self.own,
                    mine,
                    winner(row).offset(part * 16),
                    m.candidates_for(part_n),
                    b.normed.offset(row * hidden * 2),
                    self.head_bf16.offset(range.start * hidden * 2),
                    m.head.offset(range.start * m.rank * 2),
                    m.embed,
                    last_tok_ptr,
                    0,
                    range,
                    hidden,
                    m.rank,
                    m.vocab,
                    draft_ops::markov_rescore_k(),
                    stream,
                )?;
            }
            parts::gather(gpu, comm, self.held, winner(row), b.recv, 16, 16, stream)?;
        }
        let last = b.drafts.offset((rows - 1) * 4);
        draft_ops::markov_close_top2(
            gpu,
            &self.own,
            winner(rows - 1),
            total_parts,
            last,
            b.margins.offset((rows - 1) * 4),
            stream,
        )?;
        if let Some(conf_w) = self.conf_w {
            draft_ops::draft_confidence_ptr_margin(
                gpu,
                &self.own,
                b.x,
                m.embed,
                conf_w,
                b.drafts,
                b.conf,
                rows,
                0,
                b.step_token,
                hidden,
                m.rank,
                m.vocab,
                b.margins,
                super::super::draft_head::margin_gain(),
                stream,
            )?;
        }
        Ok(())
    }
}
