// SPDX-License-Identifier: AGPL-3.0-only

//! Bodies behind `impl Model for TransformerModel` entry points that grew
//! GLM/vision/distributed logic: prefill stream selection + fallible eager
//! drafter capture, the vision slice base, the native-only MTP guard and
//! GLM capability predicates.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::super::types::TransformerModel;
use crate::traits::SequenceState;

#[cfg(test)]
#[path = "prefill_stream_tests.rs"]
mod prefill_stream_tests;

impl TransformerModel {
    pub(super) fn set_vision_slice_base_entry(
        seq: &mut SequenceState,
        row_base: usize,
        grid_base: usize,
        owned_images: usize,
        slice_rows: usize,
    ) {
        seq.vision.row_base = row_base;
        seq.vision.grid_base = grid_base;
        seq.vision.owned_images = owned_images;
        seq.vision.slice_rows = slice_rows;
    }

    pub(super) fn prefill_entry(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
    ) -> Result<DevicePtr> {
        // Full prefill computes on default; its eager consumer must follow it.
        // qwen4_exp BF16 h-state: a sequence resuming prefill after decoding
        // holds BF16 in its slots; widen back to FP32 before any FP32 kernel.
        self.ssm_h_bf16_to_f32_dispatch(seq)?;
        let stream = self.gpu.default_stream();
        // Window-bounded KV lends one forward's rows at a time (`kv_window`),
        // so a whole prompt (a preempted request's resume) runs as chunks.
        if self.kv_window.is_active() && tokens.len() > 1 {
            let chunk = self.buffers.max_batch_tokens();
            return self.prefill_by_chunks(tokens, seq, chunk, stream);
        }
        self.stamp_overlay_route(seq.adapter_slot);

        (|| {
            let logits = self.prefill_dispatch(tokens, seq, stream)?;
            // Ported from Enntity/atlas e7d4e1a (AGPL-3.0-only).
            self.try_mtp_prompt_absorb(seq, tokens, stream);
            self.try_eager_drafter_prefill(seq, true, stream)?;
            Ok(logits)
        })()
    }

    pub(super) fn prefill_chunk_entry(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        // Distributed dispatch uses default for command/collective ordering.
        // Keep capture consumption and scratch reuse on that same stream.
        let stream = if self.multi_rank_protocol_active() {
            self.gpu.default_stream()
        } else {
            stream
        };
        self.stamp_overlay_route(seq.adapter_slot);
        // Chunk 0 keys a vision prompt for the prefix cache (`vision_cache`);
        // a retried chunk 0 keeps the key its lookup used.
        if chunk_start == 0 && !seq.prefix_lookup_applied {
            self.stamp_vision_cache_key(tokens, seq);
        }

        (|| {
            let logits = self.prefill_chunk_dispatch(
                tokens,
                seq,
                chunk_start,
                chunk_len,
                is_last_chunk,
                stream,
            )?;
            self.try_mtp_prompt_absorb(seq, tokens, stream);
            self.try_eager_drafter_prefill(seq, is_last_chunk, stream)?;
            // The prompt is in: its pixels are done (`SeqVision::items`).
            if is_last_chunk {
                seq.vision.items = Vec::new();
            }
            Ok(logits)
        })()
    }

    pub(super) fn prefill_twophase_entry(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_size: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let stream = if self.multi_rank_protocol_active() {
            self.gpu.default_stream()
        } else {
            stream
        };
        self.stamp_overlay_route(seq.adapter_slot);

        (|| {
            let logits = self.prefill_twophase_dispatch(tokens, seq, chunk_size, stream)?;
            self.try_mtp_prompt_absorb(seq, tokens, stream);
            self.try_eager_drafter_prefill(seq, true, stream)?;
            Ok(logits)
        })()
    }

    pub(super) fn has_shared_prompt_capture_impl(&self) -> bool {
        // Only the MTP drafter's prompt capture is shared; DFlash captures
        // into per-sequence proposer state.
        !self.mtp_prefill_hidden.is_null()
    }

    /// Refuse an MTP propose on a native-only (`disable_mtp`) sequence.
    pub(super) fn ensure_mtp_propose_allowed(&self, seq: &SequenceState) -> Result<()> {
        anyhow::ensure!(
            !seq.disable_mtp,
            "MTP propose invoked for native-only sequence"
        );
        Ok(())
    }

    /// Whether a verify of K tokens is one pass of K rows through every
    /// layer's own batched decode (`decode_batched_is_native`), with no
    /// per-width graph or per-row staging: the eager verify then serves
    /// every width.
    pub(super) fn verifies_in_one_pass(&self) -> bool {
        self.layers
            .first()
            .is_some_and(|l| l.decode_batched_is_native())
    }

    pub(super) fn supports_chunked_mla_impl(&self) -> bool {
        // DeepSeek-V4.1 keeps a sequence's window, compressed keys and
        // Engram history in its layers' own state, which a later chunk reads
        // as a decode step does.
        if self.config.model_type == "deepseek_v41" {
            return true;
        }
        // Ling's MLA prompt kernel reads the paged keys and values written
        // by earlier chunks. Its KDA state also persists across those chunks.
        self.config.model_type == "bailing_moe_v3_vl"
            || (self.config.model_type == "glm5_next"
                && self.config.index_kpool > 0
                && self.config.index_topk > 0)
    }

    /// Ling A16's verify rows use the same row-independent arithmetic as serial
    /// decode (KDA per-row recurrence, absorbed MLA decode, row-independent
    /// projections and FFN), so MTP speculation is lossless inside `<think>`.
    pub(super) fn ling_verify_bit_exact(&self) -> bool {
        self.config.model_type == "bailing_moe_v3_vl"
            && !self.layers.is_empty()
            && !self
                .layers
                .iter()
                .any(|l| l.multi_seq_decode_graph_unsupported())
    }
}
