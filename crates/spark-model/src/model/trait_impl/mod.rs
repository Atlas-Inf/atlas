// SPDX-License-Identifier: AGPL-3.0-only

//! `impl Model for TransformerModel` — thin trait impl that delegates to
//! `<method>_dispatch` helpers split across sibling files for the ≤500
//! LoC cap. Each sibling adds methods to the `TransformerModel`
//! inherent impl. The trait impl below is purely one-line delegators.

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_cache::PagedKvCache;

use super::types::{PinnedMetaStaging, TransformerModel};
use crate::layer::{AttnMetadataDev, LayerState};
use crate::speculative::DraftProposer;
use crate::traits::{ChunkedPrefillPageMetadata, Model, PrefillSlice, SequenceState};
use crate::weight_map::{DenseWeight, MtpWeights};

mod async_chkpt;
mod aux_reuse;
mod batch_fast_check;
mod decode_a;
mod decode_a2;
mod decode_a3;
mod decode_a_diag;
mod decode_b;
mod decode_b2;
mod decode_canonical;
mod decode_checkpoint;
mod decode_graph_key;
mod decode_position;
mod drafter_anchor;
pub(super) mod drafter_prefill;
mod entry;
mod ep_misc;
pub(in crate::model) mod ep_verify_batch;
mod exact_verify_check;
pub(crate) mod finish_leaf;
pub(crate) mod gdn_commit_fuse;
mod graph_borrow;
mod kda_commit;
mod lm_head_batched;
pub(crate) use lm_head_batched::lm_head_batch_gemv_enabled;
mod lm_head_dp4a;
mod meta;
mod meta_argmax;
mod mtp_stream_rows;
mod native_mtp_context;
mod prefill_a;
pub(in crate::model) mod prefill_b;
mod prefill_c;
mod prefill_d;
mod sequence;
mod speculative;
pub(in crate::model) mod ssm_fault_in;
mod ssm_h_bf16;
mod verify_a;
mod verify_b;
mod verify_c;
mod verify_c2;
mod verify_d;
mod verify_d_serial;
mod verify_e;
pub(in crate::model) mod verify_e2;
mod verify_fused;
mod verify_layer_trace;
pub(in crate::model) mod verify_rows;
mod verify_tree;
mod verify_tree_check;

impl Model for TransformerModel {
    fn verify_logits_argmax_only(&self) -> bool {
        self.glm_verify_logits_argmax_only()
    }

    fn verify_split_sampling(&self) -> bool {
        self.glm_verify_sample_supported()
    }

    fn verify_local_candidates(&self) -> bool {
        !self.glm_verify_sample_supported() && self.local_verify_candidates_on()
    }

    fn supports_gpu_sample_batch(&self) -> bool {
        self.supports_gpu_sample_batch_impl()
    }

    fn sample_logits_batch(
        &self,
        reqs: &[crate::layers::ops::GpuSampleRow<'_>],
    ) -> Result<Vec<u32>> {
        self.sample_logits_batch_impl(reqs)
    }

    fn verify_split_candidates(
        &self,
        rows: usize,
        temperature: f32,
        specials: &[u32],
    ) -> Result<Vec<crate::model::SplitRow>> {
        if !self.glm_verify_sample_supported() && self.local_verify_candidates_on() {
            return self.local_verify_candidates(rows, temperature, specials);
        }
        self.glm_verify_candidates(rows, temperature, specials)
    }

    fn verify_split_full_rows(&self, rows: usize, out: &mut [u8]) -> Result<()> {
        if !self.glm_verify_sample_supported() && self.local_verify_candidates_on() {
            return self.local_verify_full_rows(rows, out);
        }
        self.glm_verify_full_rows(rows, out)
    }

    fn lightning_dspark_product_policy(
        &self,
    ) -> Option<&crate::layers::dflash_head::LightningDsparkProductPolicy> {
        self.lightning_dspark_identity.policy()
    }

    fn teardown(&mut self) -> Result<()> {
        self.release_pools()
    }

    /// Poll this model's own InnerQ driver. A miss is logged, never fatal — it
    /// is a diagnostic lever, not part of serving.
    #[cfg(feature = "cuda")]
    fn poll_innerq(&self) {
        if let Some(driver) = self.innerq.as_ref()
            && let Err(e) = driver.maybe_finalize(128)
        {
            tracing::warn!("InnerQ maybe_finalize failed: {e:#}");
        }
    }

    fn vision_row_limits(&self) -> (usize, usize) {
        let b = self.vision_row_bounds();
        (b.window, b.request)
    }

    fn prepare_vision_embed(
        &self,
        seq: &mut SequenceState,
        images: Vec<crate::VisionItem>,
    ) -> Result<()> {
        self.prepare_vision_embed_dispatch(seq, images)
    }
    fn prepare_vision_embed_for_chunked(
        &self,
        seq: &mut SequenceState,
        images: Vec<crate::VisionItem>,
    ) -> Result<()> {
        self.prepare_vision_embed_deferred_dispatch(seq, images)
    }
    fn stage_vision_grids(&self, seq: &mut SequenceState, images: &[crate::VisionItem]) {
        self.stage_vision_grids_dispatch(seq, images);
    }
    fn prepare_vision_embed_batched(
        &self,
        per_request: &[Vec<crate::VisionItem>],
    ) -> Result<Vec<(usize, usize, usize, usize)>> {
        self.prepare_vision_embed_batched_dispatch(per_request)
    }
    fn set_vision_slice_base(
        &self,
        seq: &mut SequenceState,
        row_base: usize,
        grid_base: usize,
        owned_images: usize,
        slice_rows: usize,
    ) {
        Self::set_vision_slice_base_entry(seq, row_base, grid_base, owned_images, slice_rows);
    }
    fn ep_broadcast_vision_state_for_seq(
        &self,
        seq: &SequenceState,
        seq_id: u32,
        enabled: bool,
        row_base: usize,
        grid_base: usize,
        owned_images: usize,
        slice_rows: usize,
    ) -> Result<()> {
        self.ep_broadcast_vision_state_for_seq_dispatch(
            seq,
            seq_id,
            enabled,
            row_base,
            grid_base,
            owned_images,
            slice_rows,
        )
    }
    // The four prefill entry points each end with `try_eager_drafter_prefill`:
    // the whole-prompt drafter capture is a single shared slot, so it must be
    // consumed while THIS sequence still owns it — one tick later, at the
    // first propose, a concurrent sequence's prefill has already restarted it
    // and every sequence but the last-prefilled drafts blind. See
    // `drafter_prefill.rs`. Kill switch `ATLAS_NO_MTP_EAGER_DRAFTER`.
    fn tokens_contain_vision_pad(&self, tokens: &[u32]) -> bool {
        self.tokens_have_vision_pad(tokens)
    }
    fn prefill(&self, tokens: &[u32], seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        self.gdn_fuse_flush_all()?;
        self.prefill_entry(tokens, seq)
    }
    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        self.gdn_fuse_flush_all()?;
        self.prefill_chunk_entry(tokens, seq, chunk_start, chunk_len, is_last_chunk, stream)
    }
    fn prefill_slices(&self) -> bool {
        self.pass_slices()
    }
    fn prefill_chunk_slice(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        stream: u64,
        layers: Option<usize>,
    ) -> Result<crate::traits::ChunkStep> {
        use crate::traits::ChunkStep;
        use prefill_b::pass_slice;
        self.gdn_fuse_flush_all()?;
        let _budget = pass_slice::begin(layers.filter(|_| self.pass_slices()));
        match self.prefill_chunk_entry(tokens, seq, chunk_start, chunk_len, is_last_chunk, stream) {
            Ok(logits) => Ok(ChunkStep::Done(logits)),
            Err(e) if e.is::<pass_slice::PassPaused>() => Ok(ChunkStep::Paused {
                ran: layers.unwrap_or(0),
            }),
            Err(e) => Err(e),
        }
    }
    fn prefill_twophase(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_size: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        self.gdn_fuse_flush_all()?;
        self.prefill_twophase_entry(tokens, seq, chunk_size, stream)
    }
    fn decode(&self, token: u32, seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        self.gdn_fuse_flush_all()?;
        self.stamp_overlay_route(seq.adapter_slot);
        self.stamp_decode_moe_single(seq.adapter_slot);
        let logits = self.decode_dispatch(token, seq, _stream)?;
        // The decode left this token's hidden stack in the shared DFlash
        // capture row; a sequence with a row of its own keeps it there.
        crate::layers::dflash_head::keep_own_capture(
            seq.proposer_state.as_deref_mut(),
            self.dflash_hidden_save,
            seq.seq_len,
            self.gpu.as_ref(),
        )?;
        self.finish_leaf_after_decode(seq);
        Ok(logits)
    }
    fn decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        stream: u64,
    ) -> Result<DevicePtr> {
        self.gdn_fuse_flush_all()?;
        self.stamp_overlay_route_batch(seqs);
        self.stamp_decode_moe_batch(seqs);
        let r = self.decode_batch_dispatch(tokens, seqs, stream);
        if r.is_err() {
            // A mid-capture refuse (MoE LoRA router/mixed/non-active) in the
            // batched-decode compute leaves the capture stream recording; release
            // it so the caller's sequence cleanup doesn't hit
            // STREAM_CAPTURE_UNSUPPORTED and poison every later op (a single
            // refused concurrent request would otherwise brick the server). The
            // batched path captures on the default stream (decode_a2).
            self.gpu.abort_capture_if_active(self.gpu.default_stream());
        } else {
            seqs.iter().for_each(|s| self.finish_leaf_after_decode(s));
        }
        r
    }
    fn mixed_forward(
        &self,
        decode_tokens: &[u32],
        decode_seqs: &mut [&mut SequenceState],
        prefill_tokens: &[u32],
        prefill_seq: &mut SequenceState,
        prefill_chunk_start: usize,
        prefill_chunk_len: usize,
        prefill_is_last: bool,
        stream: u64,
    ) -> Result<crate::traits::MixedForwardResult> {
        self.gdn_fuse_flush_all()?;
        // Mixed decode+prefill batch spans multiple adapters ⇒ mark mixed so the
        // overlay hooks skip (per-token seq_slot routing is SOLID Incr-4).
        self.overlay_route_slot
            .store(i32::MIN, std::sync::atomic::Ordering::Relaxed);
        // Decode portion: Skip only if every decode seq is base, else refuse.
        self.stamp_decode_moe_batch(decode_seqs);
        let r = self.mixed_forward_dispatch(
            decode_tokens,
            decode_seqs,
            prefill_tokens,
            prefill_seq,
            prefill_chunk_start,
            prefill_chunk_len,
            prefill_is_last,
            stream,
        );
        if r.is_err() {
            // Same brick guard as decode_batch: a refuse in the captured decode
            // portion must not leave the default stream recording.
            self.gpu.abort_capture_if_active(self.gpu.default_stream());
        }
        let out = r?;
        // Ported from Enntity/atlas 166e2b1, e7d4e1a (AGPL-3.0-only).
        self.try_mtp_prompt_absorb(prefill_seq, prefill_tokens, stream);
        self.try_eager_drafter_prefill(prefill_seq, prefill_is_last, stream)?;
        Ok(out)
    }

    /// Q12 Phase 4b override. The concrete dispatcher routes ineligible
    /// batches to its sequential path before state mutation. Errors from an
    /// admitted kernel batch must propagate: retrying sequentially can
    /// reapply prefix-cache and KV state.
    fn prefill_batch_chunk(
        &self,
        streams: &mut [PrefillSlice<'_>],
        stream: u64,
    ) -> Result<Vec<DevicePtr>> {
        self.prefill_batch_chunk_rows(streams, stream, 0)
    }
    fn score_requests(
        &self,
        reqs: &[crate::traits::ScoreInput<'_>],
        stream: u64,
    ) -> Result<Vec<Vec<crate::traits::ScoreBranchProbs>>> {
        self.score_requests_impl(reqs, stream)
    }
    fn score_capacity(&self) -> (usize, usize) {
        self.score_capacity_impl()
    }
    fn score_pack(
        &self,
        tokens: &[u32],
        images: &[crate::VisionItem],
        prefix_bidir: bool,
        limit: usize,
        stream: u64,
    ) -> Result<crate::traits::ScorePackInfo> {
        let spec = crate::traits::ScorePackSpec {
            tokens,
            images,
            prefix_bidir,
        };
        let mut out = self.score_packs_impl(&[spec], limit, stream);
        out.pop().expect("one pack")
    }
    fn score_packs(
        &self,
        specs: &[crate::traits::ScorePackSpec<'_>],
        limit: usize,
        stream: u64,
    ) -> Vec<Result<crate::traits::ScorePackInfo>> {
        self.score_packs_impl(specs, limit, stream)
    }
    fn score_pack_by_id(&self, id: u64, limit: usize, stream: u64) -> Result<bool> {
        self.score_pack_by_id_impl(id, limit, stream)
    }
    fn score_packs_prefetch(&self, packs: &[crate::traits::ScorePackKey<'_>]) -> (Vec<bool>, bool) {
        self.score_packs_prefetch_impl(packs)
    }
    fn score_packs_wait(&self, timeout: std::time::Duration) {
        self.store_wait(timeout)
    }
    fn supports_prefill_multi(&self) -> bool {
        self.prefill_multi_supported()
    }
    fn prefill_multi(
        &self,
        streams: &mut [PrefillSlice<'_>],
        stream: u64,
    ) -> Result<Vec<DevicePtr>> {
        self.prefill_multi_head(streams, stream)
    }
    /// Mixed-step variant: shift the finishing streams' logits rows clear of
    /// the decode lanes. See the trait docs for the aliasing this prevents.
    fn prefill_batch_chunk_rows(
        &self,
        streams: &mut [PrefillSlice<'_>],
        stream: u64,
        row_base: usize,
    ) -> Result<Vec<DevicePtr>> {
        self.gdn_fuse_flush_all()?;
        self.prefill_batch_chunk_dispatch(streams, stream, row_base)
    }
    fn vocab_size(&self) -> usize {
        self.vocab_size_dispatch()
    }
    fn set_active_lora(&mut self, name: &str) -> Result<()> {
        self.rotate_lora_to(name)
    }
    fn adapter_id_for(&self, slot: i32) -> u64 {
        self.adapter_id_for_slot(slot)
    }
    fn acquire_adapter_slot(&self, slot: i32) -> i32 {
        TransformerModel::acquire_adapter_slot(self, slot)
    }
    fn release_adapter_slot(&self, resolved: i32) {
        TransformerModel::release_adapter_slot(self, resolved)
    }
    fn swap_lora_from_disk(
        &mut self,
        dir: &std::path::Path,
        name: &str,
        slot: usize,
    ) -> Result<()> {
        // Disk staging is plain file I/O and is portable; only the PEER path
        // needs RDMA. Still cuda-gated, since it lands into a device pool.
        #[cfg(feature = "cuda")]
        {
            self.swap_lora_slot_from_disk(dir, name, slot)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dir, name, slot);
            anyhow::bail!("LoRA disk swap requires the cuda feature")
        }
    }
    fn promote_lora_from_peer(
        &mut self,
        peer_addr: &str,
        adapter_id: &str,
        name: &str,
        peft: atlas_core::config::PeftAdapterConfig,
    ) -> Result<(usize, Option<String>)> {
        #[cfg(all(feature = "cuda", unix))]
        {
            self.promote_lora_slot_from_peer(peer_addr, adapter_id, name, peft)
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            let _ = (peer_addr, adapter_id, name, peft);
            anyhow::bail!("LoRA peer promotion stages over RDMA (rdma-core); unix-only")
        }
    }
    fn promote_lora_from_disk(
        &mut self,
        dir: &std::path::Path,
        name: &str,
    ) -> Result<(usize, Option<String>)> {
        #[cfg(feature = "cuda")]
        {
            self.promote_lora_slot_from_disk(dir, name)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dir, name);
            anyhow::bail!("LoRA disk promotion requires the cuda feature")
        }
    }
    fn high_speed_swap_dims(&self) -> Option<spark_storage::ModelDims> {
        self.high_speed_swap_dims_dispatch()
    }
    fn normalize_ssm_states(&self, seq: &SequenceState, stream: u64) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.normalize_ssm_states_dispatch(seq, stream)
    }

    fn align_prefill_chunk(&self, offset: usize, len: usize, total: usize) -> usize {
        if self.config.model_type == "deepseek_v41" && offset + len < total {
            let cap = crate::layers::deepseek_v41::batch_rows();
            let mut aligned = len.min(cap);
            if self.config.ep_world_size == 3 && aligned >= 1024 {
                // Keep non-last TP=3 chunks on LCM(owned_align(3)=24, block=16)=48
                // so every full chunk runs as 1 owned pass with `defer_expand=true`
                // (eliminating the trailing 8-row pass + 20x standalone expand_parts).
                aligned -= aligned % 48;
            }
            if aligned > 0 && aligned < len {
                return aligned;
            }
        }
        if self.prefill_grid() == 0
            || offset + len >= total
            || std::env::var("ATLAS_PREFILL_CHUNK_ALIGN").as_deref() == Ok("0")
        {
            return len;
        }
        spark_runtime::prefill_grid::cuts().align_chunk(offset, len, total)
    }

    fn normalize_after_chunk(&self, seq: &SequenceState, chunk_end: usize) -> bool {
        // The cold run clamp-normalizes the SSM state at every scheduler chunk
        // end. A warm run restored at `marconi_skip_to` must not normalize at
        // chunk ends BELOW the anchor: the restored state already holds those
        // (it was saved by a cold run that applied them), so normalizing again
        // changes it. A chunk ending exactly at the anchor still normalizes —
        // the snapshot there was saved before the cold run's normalize.
        // `ATLAS_NORM_ALL_CHUNKS=1` restores the old always-normalize.
        // Only under the grid (`--exact-prefix-cache`); otherwise main's
        // always-normalize.
        self.prefill_grid() == 0
            || chunk_end >= seq.marconi_skip_to
            || std::env::var("ATLAS_NORM_ALL_CHUNKS").as_deref() == Ok("1")
    }
    fn bind_gpu_to_thread(&self) -> Result<()> {
        self.bind_gpu_to_thread_dispatch()
    }
    fn alloc_sequence(&self) -> Result<SequenceState> {
        self.alloc_sequence_dispatch()
    }
    fn copy_logits_to_host(&self, logits_ptr: DevicePtr, dst: &mut [u8]) -> Result<()> {
        self.copy_logits_to_host_dispatch(logits_ptr, dst)
    }
    fn logits_ptr_is_fp32(&self, logits_ptr: DevicePtr) -> bool {
        self.logits_ptr_is_fp32_dispatch(logits_ptr)
    }
    fn logits_buffer_ptr(&self) -> DevicePtr {
        self.logits_buffer_ptr_dispatch()
    }
    fn argmax_on_device(&self, logits_ptr: DevicePtr, _stream: u64) -> Result<u32> {
        self.argmax_on_device_dispatch(logits_ptr, _stream)
    }
    fn argmax_batch(&self, logits_ptr: DevicePtr, n: usize, _stream: u64) -> Result<Vec<u32>> {
        self.argmax_batch_dispatch(logits_ptr, n, _stream)
    }
    fn hidden_after_norm(&self) -> DevicePtr {
        self.hidden_after_norm_dispatch()
    }
    fn decode_verify(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<Vec<u32>> {
        self.ssm_pool.require_verify_rollback_supported()?;
        self.mark_gdn_deferred_commit(seq, tokens.len())?;
        let r = self.decode_verify_dispatch(tokens, seq, stream);
        if r.is_err() {
            // Same brick guard as decode_batch: a refuse mid-verify-capture
            // (MTP/spec) must not leave the default stream recording. No-op when
            // not capturing. Verify captures on default_stream (verify_a/b/…).
            self.gpu.abort_capture_if_active(self.gpu.default_stream());
        }
        r
    }
    fn checkpoint_ssm_states(&self, seq: &mut SequenceState) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.checkpoint_ssm_states_dispatch(seq)
    }
    fn rollback_ssm_states(&self, seq: &mut SequenceState, num_accepted: usize) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.rollback_ssm_states_dispatch(seq, num_accepted)
    }
    fn has_ssm_layers(&self) -> bool {
        self.ssm_pool.num_ssm_layers > 0
    }
    fn mtp_slot_draft_capacity(&self, slot_idx: usize) -> usize {
        self.ssm_pool.verify_draft_capacity(slot_idx)
    }
    fn decode_rollback_ring_slots(&self) -> usize {
        if self.ssm_snapshots.decode_rollback_enabled() {
            self.ssm_snapshots.decode_ring_slots
        } else {
            0
        }
    }
    fn save_decode_ssm_snapshot(&self, seq: &SequenceState, ring_slot: usize) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.save_decode_ssm_snapshot_dispatch(seq, ring_slot)
    }
    fn restore_decode_ssm_snapshot(&self, seq: &SequenceState, ring_slot: usize) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.restore_decode_ssm_snapshot_dispatch(seq, ring_slot)
    }
    fn requires_aux_state(&self) -> bool {
        TransformerModel::requires_aux_state(self)
    }
    fn save_decode_aux_snapshot(&self, seq: &SequenceState, ring_slot: usize) -> Result<()> {
        if !TransformerModel::requires_aux_state(self) {
            return Ok(());
        }
        let stream = self.gpu.default_stream();
        let key = (seq.slot_idx, ring_slot);
        // Take the slot's previous blob set OUT of the map so
        // `collect_aux_states_into` can refill its Vecs in place — after
        // warm-up the ring stops allocating per boundary token entirely.
        let mut blobs = self
            .decode_aux_snapshots
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&key)
            .unwrap_or_default();
        self.collect_aux_states_into(seq, stream, &mut blobs)?;
        // The blobs are read back on `stream`: make them host-complete now,
        // since they are restored from an unrelated later point in time.
        self.gpu.synchronize(stream)?;
        self.decode_aux_snapshots
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key, blobs);
        Ok(())
    }
    fn restore_decode_aux_snapshot(&self, seq: &mut SequenceState, ring_slot: usize) -> Result<()> {
        if !TransformerModel::requires_aux_state(self) {
            return Ok(());
        }
        // Apply while HOLDING the map lock instead of cloning the blobs
        // (multi-MB copies per restore were part of the RSS churn). Safe
        // here: the save path never holds the lock across GPU work — it
        // removes, collects, re-inserts — so this lock cannot deadlock
        // against a concurrent save.
        let map = self
            .decode_aux_snapshots
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let blobs = map.get(&(seq.slot_idx, ring_slot)).ok_or_else(|| {
            anyhow::anyhow!(
                "no decode aux snapshot for slot {} ring {ring_slot}",
                seq.slot_idx
            )
        })?;
        let stream = self.gpu.default_stream();
        self.apply_aux_states(seq, blobs, stream)
    }
    fn generate_speculative(
        &self,
        prompt_tokens: &[u32],
        params: &spark_runtime::sampler::SamplingParams,
        num_drafts: usize,
    ) -> Result<crate::engine::GenerateResult> {
        self.gdn_fuse_flush_all()?;
        self.generate_speculative_dispatch(prompt_tokens, params, num_drafts)
    }
    fn verify_context_limit(&self) -> Option<usize> {
        // Also under a parallel comm: a single sequence's verify window is
        // served per row on every rank (the QSA selection is replicated
        // compute, the per-row attention uses the rank's own heads), and
        // `decode_a2` sends concurrent decode with an active row per-seq.
        self.layers
            .iter()
            .filter_map(|l| l.verify_context_limit())
            .min()
    }
    fn verify_context_limit_multi_seq(&self) -> Option<usize> {
        // ATLAS_QWEN4EXP_BATCH_FAST: rows of several sequences are served per
        // row past the bound too (`multi_seq/guard.rs`), so a multi-sequence
        // verify has the single-sequence limit.
        if self.levers.qwen4exp_batch_fast {
            return self.verify_context_limit();
        }
        self.layers
            .iter()
            .filter_map(|l| l.verify_context_limit_multi_seq())
            .min()
    }
    fn verify_max_drafts(&self) -> Option<usize> {
        // No DFlash drafter and no lever: the built-in MTP head on
        // Qwen4-35B-A3B (h=2048) measured its optimum at K=3 on GB10 (K=2 and
        // K=4 both slower); effective_verify_max_drafts consults the layers'
        // own ceiling below.
        if self.levers.qwen4exp_mtp_depth.is_none()
            && !self.dflash_drafter()
            && self.config.model_type == "qwen4_exp"
            && self.config.hidden_size == 2048
            && self.levers.qwen4exp_exact_verify
            && self.levers.qwen4exp_batch_fast
        {
            return super::exact_verify::max_drafts(&self.levers, false, Some(2));
        }
        let layers = self
            .layers
            .iter()
            .filter_map(|l| l.verify_max_drafts())
            .min();
        let ceiling = super::qwen4exp_mtp_depth::effective_verify_max_drafts(
            &self.config.model_type,
            self.dflash_drafter(),
            self.levers.qwen4exp_mtp_depth,
            layers,
        );
        // ATLAS_EXACT_VERIFY: at most the widest exact verify (`exact_verify.rs`).
        super::exact_verify::max_drafts(&self.levers, self.dflash_drafter(), ceiling)
    }
    fn verify_bit_exact(&self) -> bool {
        super::exact_verify::verify_bit_exact(&self.levers) || self.ling_verify_bit_exact()
    }
    fn batch_verify_bit_exact(&self) -> bool {
        // qwen4_exp's exact batching lane, or qwen3_5's batch lever
        // (`exact_verify.rs`, "Several sequences"), or Ling A16 whose verify
        // rows run the same row-independent arithmetic as decode.
        self.levers.qwen4exp_exact_verify && self.levers.qwen4exp_batch_fast
            || self.levers.dense_batch_exact
            || self.ling_verify_bit_exact()
    }
    fn has_proposer(&self) -> bool {
        self.has_proposer_dispatch()
    }
    fn has_self_speculative(&self) -> bool {
        self.has_self_speculative_dispatch()
    }
    fn decode_draft(&self, token: u32, seq: &mut SequenceState, stream: u64) -> Result<DevicePtr> {
        self.gdn_fuse_flush_all()?;
        self.decode_draft_dispatch(token, seq, stream)
    }
    fn cache_sequence(&self, seq: &SequenceState) {
        self.gdn_fuse_flush_all_logged();
        self.cache_sequence_dispatch(seq)
    }
    fn decode_marconi_checkpoint(&self, seq: &mut SequenceState) {
        self.decode_marconi_checkpoint_dispatch(seq)
    }
    fn free_sequence(&self, seq: &mut SequenceState) -> Result<()> {
        self.free_sequence_dispatch(seq, true)
    }
    fn decode_verify_graphed(
        &self,
        tokens: &[u32; 2],
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 2]> {
        self.ssm_pool.require_verify_rollback_supported()?;
        self.mark_gdn_deferred_commit(seq, tokens.len())?;
        if self.verifies_in_one_pass() {
            let rows = self.decode_verify_dispatch(&tokens[..], seq, _stream)?;
            return Ok([rows[0], rows[1]]);
        }
        if self.native_glm_mtp_enabled() {
            let allow = self.take_verify_row_masks(2)?;
            let rows = self.decode_verify_graphed_kgamma_dispatch(tokens, seq, _stream, allow)?;
            anyhow::ensure!(
                rows.len() == 2,
                "native GLM K2 verifier returned {} rows",
                rows.len()
            );
            return Ok([rows[0], rows[1]]);
        }
        self.decode_verify_graphed_dispatch(tokens, seq, _stream)
    }
    fn decode_verify_graphed_k3(
        &self,
        tokens: &[u32; 3],
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 3]> {
        self.ssm_pool.require_verify_rollback_supported()?;
        self.mark_gdn_deferred_commit(seq, tokens.len())?;
        if self.verifies_in_one_pass() {
            let rows = self.decode_verify_dispatch(&tokens[..], seq, _stream)?;
            return Ok([rows[0], rows[1], rows[2]]);
        }
        self.decode_verify_graphed_k3_dispatch(tokens, seq, _stream)
    }
    fn decode_verify_graphed_k4(
        &self,
        tokens: &[u32; 4],
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 4]> {
        self.ssm_pool.require_verify_rollback_supported()?;
        self.mark_gdn_deferred_commit(seq, tokens.len())?;
        if self.verifies_in_one_pass() {
            let rows = self.decode_verify_dispatch(&tokens[..], seq, _stream)?;
            return Ok([rows[0], rows[1], rows[2], rows[3]]);
        }
        self.decode_verify_graphed_k4_dispatch(tokens, seq, _stream)
    }
    fn can_batch_glm_long_verify_rows(&self, owners: usize, rows: usize) -> bool {
        self.can_batch_glm_long_verify_impl(owners, rows)
    }
    fn decode_verify_glm_long_owner_rows(
        &self,
        rows: usize,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
    ) -> Result<Vec<u32>> {
        self.decode_verify_glm_long_owners_impl(rows, tokens, seqs, None)
    }
    fn decode_verify_glm_long_owner_rows_masked(
        &self,
        rows: usize,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        masks: &[u32],
    ) -> Result<Vec<u32>> {
        self.decode_verify_glm_long_owners_impl(rows, tokens, seqs, Some(masks))
    }
    fn has_shared_prompt_capture(&self) -> bool {
        self.has_shared_prompt_capture_impl()
    }
    fn packed_prefill_admits(&self, prompt: &[u32], adapter_id: u64) -> bool {
        self.glm_packed_admits(prompt, adapter_id)
    }
    fn packed_prefill_capacity(&self) -> (usize, usize) {
        if self.glm_packed_supported() {
            self.glm_packed_capacity()
        } else {
            (0, 0)
        }
    }
    fn prefill_packed(
        &self,
        prompts: &[&[u32]],
        seqs: &mut [&mut SequenceState],
    ) -> Result<Vec<DevicePtr>> {
        self.prefill_packed_impl(prompts, seqs)
    }
    fn can_fuse_glm_prefill_verify(
        &self,
        prompt: &[u32],
        seq: &SequenceState,
        chunk_len: usize,
        owners: usize,
        rows: usize,
    ) -> bool {
        self.glm_fused_chunk_supported(prompt, seq, chunk_len, owners, rows)
    }
    fn prefill_chunk_with_glm_owner_rows(
        &self,
        prompt: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        rows: usize,
        tokens: &[u32],
        owners: &mut [&mut SequenceState],
    ) -> Result<(DevicePtr, Vec<u32>)> {
        self.prefill_chunk_with_glm_owners_impl(
            prompt,
            seq,
            chunk_start,
            chunk_len,
            rows,
            tokens,
            owners,
        )
    }
    fn begin_glm_long_owner_tail(&self, slot: u32, owner: usize, tokens: &[u32]) -> Result<()> {
        self.begin_glm_long_owner_tail_impl(slot, owner, tokens)
    }
    fn can_batch_verify(&self, ks: &[usize]) -> bool {
        self.can_batch_verify_dispatch(ks)
    }
    fn verify_batch_max_seqs(&self) -> usize {
        self.verify_batch_seq_cap()
    }
    fn decode_verify_batched(
        &self,
        tokens: &[u32],
        ks: &[usize],
        seqs: &mut [&mut SequenceState],
        _stream: u64,
    ) -> Result<Vec<u32>> {
        self.decode_verify_batched_masked(tokens, ks, u64::MAX, seqs, _stream)
    }
    fn decode_verify_batched_masked(
        &self,
        tokens: &[u32],
        ks: &[usize],
        live_mask: u64,
        seqs: &mut [&mut SequenceState],
        _stream: u64,
    ) -> Result<Vec<u32>> {
        self.ssm_pool.require_verify_rollback_supported()?;
        anyhow::ensure!(
            ks.len() == seqs.len(),
            "decode_verify_batched: {} depths for {} sequences",
            ks.len(),
            seqs.len()
        );
        // Rank-local, and it can fail: before the broadcast, so a failure
        // never leaves the worker inside the verify's collectives.
        for (seq, &k) in seqs.iter_mut().zip(ks) {
            self.mark_gdn_deferred_commit(seq, k)?;
        }
        // Over a TP pair the worker runs the same forward (`ep_verify_batch`).
        self.ep_broadcast_verify_batch(tokens, ks, live_mask, seqs)?;
        self.decode_verify_batched_dispatch(tokens, ks, live_mask, seqs, _stream)
    }
    fn ep_broadcast_verify_verdicts(&self, accepted: &[u32]) -> Result<()> {
        self.ep_broadcast_verify_verdicts_impl(accepted)
    }
    fn stash_verify_hidden_rows(&self, rows: &[usize], _stream: u64) -> Result<()> {
        self.stash_verify_hidden_rows_dispatch(rows, _stream)
    }
    fn save_hidden_for_mtp_from_stash(&self, idx: usize, _stream: u64) -> Result<()> {
        self.save_hidden_for_mtp_from_stash_dispatch(idx, _stream)
    }
    fn run_mtp_propose_batched(
        &self,
        tokens: &[u32],
        positions: &[usize],
        stash_idx: &[usize],
        num_drafts: usize,
        seqs: &mut [&mut SequenceState],
        _stream: u64,
        out_conf: Option<&mut Vec<Vec<f32>>>,
        grammar_bitmasks: Option<&[Option<Vec<i32>>]>,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        self.run_mtp_propose_batched_dispatch(
            tokens,
            positions,
            stash_idx,
            num_drafts,
            seqs,
            out_conf,
            grammar_bitmasks,
        )
    }
    fn mtp_propose_batch_max(&self) -> usize {
        match &self.proposer {
            Some(p) => p.propose_batch_max(&self.buffers, &self.config),
            None => 1,
        }
    }
    fn mtp_propose_batch_min(&self) -> usize {
        match &self.proposer {
            Some(p) => p.propose_batch_min(),
            None => 2,
        }
    }
    fn mtp_group_begin(&self, members: usize, drafts: usize) -> bool {
        self.proposer
            .as_ref()
            .is_some_and(|p| p.group_begin(members, drafts))
    }
    fn mtp_group_finish(&self) -> Result<Vec<Vec<u32>>> {
        match &self.proposer {
            Some(p) => p.group_finish(self.gpu.as_ref(), self.gpu.default_stream()),
            None => Ok(Vec::new()),
        }
    }
    fn dflash_tree_supported(&self) -> bool {
        self.dflash_tree_supported_impl()
    }
    fn dflash_draft_tree(
        &self,
        rows: usize,
    ) -> Result<Option<crate::speculative::draft_tree::DraftTree>> {
        match &self.proposer {
            Some(p) => p.draft_tree(self.gpu.as_ref(), rows),
            None => Ok(None),
        }
    }
    fn decode_verify_dflash_tree(
        &self,
        tree: &crate::speculative::draft_tree::DraftTree,
        seq: &mut SequenceState,
    ) -> Result<Vec<u32>> {
        self.decode_verify_dflash_tree_impl(tree, seq)
    }
    fn dflash_tree_gather_rows(&self, rows: &[usize]) -> Result<()> {
        self.dflash_tree_gather_rows_impl(rows)
    }
    fn commit_dflash_tree(&self, seq: &mut SequenceState, path: &[usize]) -> Result<()> {
        self.commit_dflash_tree_impl(seq, path)
    }
    fn decode_verify_graphed_kgamma(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Vec<u32>> {
        // Taken first, so staged row masks never outlive the verify they
        // were staged for (`glm_verify_masks`).
        let allow = self.take_verify_row_masks(tokens.len())?;
        self.ssm_pool.require_verify_rollback_supported()?;
        // ATLAS_EXACT_VERIFY_CHECK (qwen3_5): serial reference rows first,
        // compared after the forward (`exact_verify_check.rs`); masked rows
        // are not serial decode's, so a masked verify is not checked.
        let serial = match allow {
            None => self.kgamma_serial_rows(tokens, seq)?,
            Some(_) => None,
        };
        let seq_len = seq.seq_len;
        self.mark_gdn_deferred_commit(seq, tokens.len())?;
        if self.verifies_in_one_pass() {
            return self.decode_verify_dispatch(tokens, seq, _stream);
        }
        let rows = self.decode_verify_graphed_kgamma_dispatch(tokens, seq, _stream, allow)?;
        if let Some(serial) = serial {
            self.exact_verify_compare(serial, seq_len)?;
        }
        Ok(rows)
    }
    fn decode_and_verify_fused(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Vec<u32>> {
        self.ssm_pool.require_verify_rollback_supported()?;
        self.mark_gdn_deferred_commit(seq, tokens.len())?;
        self.decode_and_verify_fused_dispatch(tokens, seq, _stream)
    }
    fn save_hidden_for_catchup(&self, token_idx: usize, pos: usize) -> Result<()> {
        self.save_hidden_for_catchup_dispatch(token_idx, pos)
    }

    fn select_mtp_stream_row(&self, row: usize) -> Result<()> {
        self.select_mtp_stream_row_dispatch(row)
    }
    fn stage_mtp_absorb(
        &self,
        seq: &mut SequenceState,
        row: usize,
        accepted: &[u32],
    ) -> Result<()> {
        self.stage_mtp_absorb_dispatch(seq, row, accepted)
    }
    fn save_hidden_for_mtp(&self, token_idx: usize, _stream: u64) -> Result<()> {
        self.save_hidden_for_mtp_dispatch(token_idx, _stream)
    }
    fn native_mtp_bootstrap_enabled(&self) -> bool {
        self.native_glm_mtp_enabled()
    }
    fn native_mtp_enabled(&self) -> bool {
        self.native_glm_mtp_enabled()
    }
    fn native_prefix_admission_blocks(
        &self,
        owner: &SequenceState,
        tokens: &[u32],
        session_hash: u64,
        private_blocks: usize,
    ) -> Result<Option<usize>> {
        self.native_prefix_admission_blocks_impl(owner, tokens, session_hash, private_blocks)
    }
    fn save_native_mtp_prompt_hidden(&self, seq: &SequenceState) -> Result<()> {
        self.save_native_mtp_prompt_hidden_dispatch(seq)
    }
    fn save_dflash_hidden_for_propose(&self, token_idx: usize, _stream: u64) -> Result<()> {
        self.save_dflash_hidden_dispatch(token_idx, _stream)
    }

    fn dflash_accept_append(&self, seq: &mut SequenceState) -> Result<()> {
        let base = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let prop = match seq.proposer_state.as_mut() {
            Some(p) => p.as_mut(),
            None => return Ok(()),
        };
        let d = prop
            .as_any_mut()
            .downcast_mut::<crate::layers::DflashProposerState>()
            .ok_or_else(|| anyhow::anyhow!("not DFlash proposer state"))?;
        let n_layers = self.dflash_capture_layers.len();
        if n_layers == 0 || d.ctx_hidden_acc.0 == 0 {
            return Ok(());
        }
        let ctx_slot_bytes = n_layers * self.config.hidden_size * 2;
        let save_1 = base.offset(ctx_slot_bytes);
        let dst = d.ctx_hidden_acc.offset(d.ctx_len * ctx_slot_bytes);
        self.gpu
            .copy_d2d_async(save_1, dst, ctx_slot_bytes, self.gpu.default_stream())?;
        d.ctx_positions.push((seq.seq_len as i32).saturating_sub(1));
        d.ctx_len += 1;
        Ok(())
    }

    fn dflash_eagle_accept_append(&self, seq: &mut SequenceState) -> Result<()> {
        let base = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let prop = match seq.proposer_state.as_mut() {
            Some(p) => p.as_mut(),
            None => return Ok(()),
        };
        let d = prop
            .as_any_mut()
            .downcast_mut::<crate::layers::DflashProposerState>()
            .ok_or_else(|| anyhow::anyhow!("not DFlash proposer state"))?;
        let n_layers = self.dflash_capture_layers.len();
        if n_layers == 0 || d.ctx_hidden_acc.0 == 0 {
            return Ok(());
        }
        let ctx_slot_bytes = n_layers * self.config.hidden_size * 2;
        let stream = self.gpu.default_stream();
        let pos_row0 = (seq.seq_len as i32).saturating_sub(2);
        let pos_row1 = (seq.seq_len as i32).saturating_sub(1);
        // Row 0 @ N
        let save_0 = base;
        let dst_0 = d.ctx_hidden_acc.offset(d.ctx_len * ctx_slot_bytes);
        self.gpu
            .copy_d2d_async(save_0, dst_0, ctx_slot_bytes, stream)?;
        d.ctx_positions.push(pos_row0);
        d.ctx_len += 1;
        // Row 1 @ N+1
        let save_1 = base.offset(ctx_slot_bytes);
        let dst_1 = d.ctx_hidden_acc.offset(d.ctx_len * ctx_slot_bytes);
        self.gpu
            .copy_d2d_async(save_1, dst_1, ctx_slot_bytes, stream)?;
        d.ctx_positions.push(pos_row1);
        d.ctx_len += 1;
        d.skip_next_decode_append = true;
        Ok(())
    }

    fn dflash_eagle_kgamma_append(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
        base_pos: usize,
    ) -> Result<()> {
        let base = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let prop = match seq.proposer_state.as_mut() {
            Some(p) => p.as_mut(),
            None => return Ok(()),
        };
        let d = prop
            .as_any_mut()
            .downcast_mut::<crate::layers::DflashProposerState>()
            .ok_or_else(|| anyhow::anyhow!("not DFlash proposer state"))?;
        let n_layers = self.dflash_capture_layers.len();
        if n_layers == 0 || d.ctx_hidden_acc.0 == 0 {
            return Ok(());
        }
        let ctx_slot_bytes = n_layers * self.config.hidden_size * 2;
        let stream = self.gpu.default_stream();
        for t in 0..=num_accepted {
            let row = base.offset(t * ctx_slot_bytes);
            let dst = d.ctx_hidden_acc.offset(d.ctx_len * ctx_slot_bytes);
            self.gpu.copy_d2d_async(row, dst, ctx_slot_bytes, stream)?;
            let pos = (base_pos + t) as i32;
            d.ctx_positions.push(pos);
            d.ctx_len += 1;
        }
        d.skip_next_decode_append = true;
        Ok(())
    }

    fn commit_ctx(
        &self,
        seq: &mut SequenceState,
        num_committed: usize,
        base_pos: usize,
    ) -> Result<()> {
        if num_committed == 0 {
            return Ok(());
        }
        let base = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let prop = match seq.proposer_state.as_mut() {
            Some(p) => p.as_mut(),
            None => return Ok(()),
        };
        // Graceful no-op for non-DFlash proposers (shared bootstrap path).
        let d = match prop
            .as_any_mut()
            .downcast_mut::<crate::layers::DflashProposerState>()
        {
            Some(d) => d,
            None => return Ok(()),
        };
        let n_layers = self.dflash_capture_layers.len();
        if n_layers == 0 {
            return Ok(());
        }
        let ctx_slot_bytes = n_layers * self.config.hidden_size * 2;
        let stream = self.gpu.default_stream();
        // ctx_window=0 disables ctx conditioning entirely: the slide math
        // below would keep 0 rows yet still append, overflowing the cap.
        if d.max_ctx_len == 0 {
            return Ok(());
        }

        // Watermark slide FIRST, on the ctx_len (row-index) axis. If the
        // incoming rows would exceed capacity, keep the NEWEST rows and drop
        // the oldest (mirrors dflash_serial_ctx_append). keep is clamped so
        // drop_n >= keep — the single D2D copy's src/dst can never overlap.
        // ctx_committed resets to 0 (next propose re-precomputes the slid
        // rows chunk-wise); ctx_positions values (absolute RoPE positions)
        // are preserved by the drain, so stamps stay exact across the slide.
        if d.ctx_len + num_committed > d.max_ctx_len {
            let keep = (d.max_ctx_len / 2).min(d.max_ctx_len.saturating_sub(num_committed));
            let drop_n = d.ctx_len.saturating_sub(keep);
            if drop_n > 0 {
                let src = d.ctx_hidden_acc.offset(drop_n * ctx_slot_bytes);
                let dst0 = d.ctx_hidden_acc.offset(0);
                self.gpu
                    .copy_d2d_async(src, dst0, keep * ctx_slot_bytes, stream)?;
                d.ctx_positions.drain(..drop_n);
                d.ctx_len = keep;
                d.ctx_committed = 0;
                tracing::info!(
                    "DFlash UNIFIED_CTX watermark: slid ctx window (dropped {} oldest, keep {})",
                    drop_n,
                    keep,
                );
            }
        }

        // Append num_committed rows at the TAIL (ctx_len axis). dst uses
        // ctx_len (acc row index); base_pos stamps ctx_positions (RoPE axis).
        // Conflating the two axes is the DDD §4.1 landmine: they coincide
        // only until the first slide — and the sliding prompts ARE the reds.
        debug_assert_eq!(d.ctx_positions.len(), d.ctx_len);
        for t in 0..num_committed {
            let row = base.offset(t * ctx_slot_bytes);
            let dst = d.ctx_hidden_acc.offset(d.ctx_len * ctx_slot_bytes);
            self.gpu.copy_d2d_async(row, dst, ctx_slot_bytes, stream)?;
            d.ctx_positions.push((base_pos + t) as i32);
            d.ctx_len += 1;
        }
        // Freshest ctx slot = row (num_committed-1) = the bonus generator
        // (EAGLE order, matches kgamma_append). Block the next propose()'s
        // internal decode-append so this capture is never double-appended.
        d.skip_next_decode_append = true;

        // One-shot activation log so A/B runs can confirm the path is live.
        if self.stats.once("log:dflash_unified_ctx") {
            tracing::info!(
                "DFlash UNIFIED_CTX ACTIVE: first commit_ctx rows={} base_pos={} ctx_len={}",
                num_committed,
                base_pos,
                d.ctx_len,
            );
        }
        Ok(())
    }

    fn preserve_dflash_save_front(&self, k: usize, stream: u64) -> Result<()> {
        TransformerModel::preserve_dflash_save_front(self, k, stream)
    }

    fn pack_dflash_save_seq(&self, seq_i: usize, k: usize, stream: u64) -> Result<()> {
        TransformerModel::pack_dflash_save_seq(self, seq_i, k, stream)
    }

    fn restore_dflash_save_front(&self, k: usize, stream: u64) -> Result<()> {
        TransformerModel::restore_dflash_save_front(self, k, stream)
    }

    fn dflash_serial_ctx_append(&self, seq: &mut SequenceState) -> Result<()> {
        // Ctx-holes fix: append the serial-decoded token's captured hidden.
        // The decode layer loop (decode_a.rs try_dflash_capture) already
        // filled `dflash_hidden_save` row 0 with this token's per-layer
        // hiddens — the same [slot0|..|slot4] layout as one accumulator row.
        let base = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let prop = match seq.proposer_state.as_mut() {
            Some(p) => p.as_mut(),
            None => return Ok(()),
        };
        // Graceful no-op for non-DFlash proposers (this bootstrap path is
        // shared with EAGLE/MTP, unlike the DFlash-only eagle append above).
        let d = match prop
            .as_any_mut()
            .downcast_mut::<crate::layers::DflashProposerState>()
        {
            Some(d) => d,
            None => return Ok(()),
        };
        // ctx_window=0 disables ctx conditioning (see commit_ctx).
        if d.max_ctx_len == 0 {
            return Ok(());
        }
        let n_layers = self.dflash_capture_layers.len();
        if n_layers == 0 {
            return Ok(());
        }
        let ctx_slot_bytes = n_layers * self.config.hidden_size * 2;
        let stream = self.gpu.default_stream();
        // Bounded watermark: accumulator full → slide the window. Keep the
        // NEWEST keep = max/2 rows, drop the oldest (dropping the newest
        // would starve the drafter of exactly the tokens that drive
        // acceptance — the 846-token think overrun). drop_n >= keep holds
        // whenever ctx_len >= max_ctx_len, so src/dst regions of the single
        // D2D copy can never overlap — no ring arithmetic, no status-1.
        // ctx_committed resets to 0: the next propose re-precomputes the
        // slid rows chunk-wise (ctx_window rows/pass) and rewrites their
        // paged K/V at the new slot indices; ctx_positions values (absolute
        // positions) are preserved by the drain, so RoPE stamps stay exact.
        if d.ctx_len >= d.max_ctx_len {
            let keep = d.max_ctx_len / 2;
            let drop_n = d.ctx_len - keep;
            let src = d.ctx_hidden_acc.offset(drop_n * ctx_slot_bytes);
            let dst0 = d.ctx_hidden_acc.offset(0);
            self.gpu
                .copy_d2d_async(src, dst0, keep * ctx_slot_bytes, stream)?;
            d.ctx_positions.drain(..drop_n);
            d.ctx_len = keep;
            d.ctx_committed = 0;
            tracing::info!(
                "DFlash SERIAL_APPEND watermark: slid ctx window (dropped {} oldest, keep {})",
                drop_n,
                keep,
            );
        }
        let dst = d.ctx_hidden_acc.offset(d.ctx_len * ctx_slot_bytes);
        self.gpu.copy_d2d_async(base, dst, ctx_slot_bytes, stream)?;
        // One-shot activation log so A/B runs can confirm the fix is live.
        if self.stats.once("log:dflash_serial_append") {
            tracing::info!(
                "DFlash SERIAL_APPEND ACTIVE: first serial ctx append at ctx_len={} pos={}",
                d.ctx_len,
                seq.seq_len.saturating_sub(1),
            );
        }
        // Position convention: decode() advanced seq_len past the token we
        // just processed, so its true absolute position is seq_len - 1 —
        // identical to propose.rs's `position.saturating_sub(1)` stamp.
        debug_assert_eq!(d.ctx_positions.len(), d.ctx_len);
        d.ctx_positions.push(seq.seq_len.saturating_sub(1) as i32);
        d.ctx_len += 1;
        // The latest capture is now in ctx; a propose() firing later (e.g.
        // adaptive re-probe) must not decode-append it again.
        d.skip_next_decode_append = true;
        Ok(())
    }
    fn run_mtp_propose(
        &self,
        token: u32,
        position: usize,
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Option<u32>> {
        self.ensure_mtp_propose_allowed(seq)?;
        self.run_mtp_propose_dispatch(token, position, seq, _stream)
    }
    fn run_mtp_propose_multi(
        &self,
        token: u32,
        position: usize,
        num_drafts: usize,
        seq: &mut SequenceState,
        _stream: u64,
        grammar_bitmask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        self.ensure_mtp_propose_allowed(seq)?;
        self.run_mtp_propose_multi_dispatch(
            token,
            position,
            num_drafts,
            seq,
            _stream,
            grammar_bitmask,
        )
    }
    fn read_deferred_draft_token(&self) -> Result<u32> {
        self.read_deferred_draft_token_dispatch()
    }
    fn trim_proposer_state(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
        _stream: u64,
    ) -> Result<()> {
        self.trim_proposer_state_dispatch(seq, num_accepted, _stream)
    }
    fn repair_mtp_after_verify(
        &self,
        accepted_draft: u32,
        position: usize,
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<()> {
        self.repair_mtp_after_verify_dispatch(accepted_draft, position, seq, stream)
    }
    fn repair_mtp_after_verify_row(
        &self,
        accepted_draft: u32,
        position: usize,
        target_row: usize,
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<()> {
        self.repair_mtp_after_verify_row_dispatch(accepted_draft, position, target_row, seq, stream)
    }
    fn compact_sequence(&self, seq: &mut SequenceState, new_slot: usize) -> Result<bool> {
        self.gdn_fuse_flush_all()?;
        self.compact_sequence_dispatch(seq, new_slot)
    }
    fn detach_slot_for_reuse(&self, seq: &mut SequenceState) {
        self.gdn_fuse_flush_all_logged();
        self.detach_slot_for_reuse_dispatch(seq)
    }
    fn save_sequence_state(
        &self,
        seq: &SequenceState,
        writer: &mut dyn std::io::Write,
    ) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.save_sequence_state_dispatch(seq, writer)
    }
    fn restore_sequence_state(
        &self,
        seq: &mut SequenceState,
        num_blocks: usize,
        reader: &mut dyn std::io::Read,
    ) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.restore_sequence_state_dispatch(seq, num_blocks, reader)
    }
    fn swap_resumable(&self) -> bool {
        // The spill image holds no GLM semantic-index pools or tails, nor
        // window-bounded rows.
        self.kv_cache.lock().sparse_index_config().is_none() && !self.kv_window.is_active()
    }
    fn num_free_blocks(&self) -> usize {
        self.num_free_blocks_dispatch()
    }
    fn num_total_blocks(&self) -> usize {
        self.num_total_blocks_dispatch()
    }
    fn reclaim_prefix_blocks(&self, num_blocks: usize) -> usize {
        self.reclaim_prefix_blocks_dispatch(num_blocks)
    }
    fn cached_prefix_blocks(&self, tokens: &[u32], adapter_slot: i32) -> usize {
        self.cached_prefix_blocks_dispatch(tokens, adapter_slot)
    }
    fn start_checkpoint_async(&self, seq: &mut SequenceState) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.start_checkpoint_async_dispatch(seq)
    }
    fn start_rollback_and_checkpoint_async(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
    ) -> Result<()> {
        self.gdn_fuse_flush_all()?;
        self.start_rollback_and_checkpoint_async_dispatch(seq, num_accepted)
    }
    fn sync_secondary(&self) -> Result<()> {
        // The scheduler's step-start wait: a verify may take the pending
        // GDN commit, so this does not flush it (`gdn_commit_fuse`).
        self.wait_secondary_dispatch()
    }
    fn commit_accepted_prefix(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
        k: usize,
    ) -> Result<()> {
        self.commit_accepted_prefix_dispatch(seq, num_accepted, k)?;
        self.capture_native_mtp_committed(seq, num_accepted)
    }
    fn ep_worker_step(&self, slots: &mut [Option<SequenceState>]) -> Result<bool> {
        self.ep_worker_step_dispatch(slots)
    }
    fn is_ep(&self) -> bool {
        self.is_ep_dispatch()
    }
    fn hc_mult(&self) -> usize {
        self.config.hc_mult
    }

    fn is_mla(&self) -> bool {
        self.is_mla_dispatch()
    }
    fn supports_chunked_mla(&self) -> bool {
        self.supports_chunked_mla_impl()
    }

    fn kv_block_size(&self) -> Option<usize> {
        Some(self.kv_cache.lock().block_size())
    }
    fn prefill_row_multiple(&self) -> usize {
        self.glm_sp_row_multiple()
    }
    fn pc_inflight_min_tokens(&self) -> Option<usize> {
        self.pc_inflight_min_dispatch()
    }
    fn decode_logits_fp32(&self) -> bool {
        self.decode_logits_fp32_dispatch()
    }
    fn decode_logits_ptr(&self) -> DevicePtr {
        self.decode_logits_ptr_dispatch()
    }
    fn ep_broadcast_cmd(&self, cmd: u32) -> Result<()> {
        self.ep_broadcast_cmd_dispatch(cmd)
    }
    fn ep_broadcast_cmd_for_seq(&self, seq_id: u32, cmd: u32) -> Result<()> {
        // Routes to the helper added in 21e2130. Behaviour depends on the
        // ep_protocol_v2 field set at construction from ATLAS_EP_PROTOCOL.
        self.ep_broadcast_seq_and_cmd(seq_id, cmd, self.ep_protocol_v2)
    }
    fn ep_protocol_v2(&self) -> bool {
        self.ep_protocol_v2
    }
    fn ep_broadcast_tokens(&self, tokens: &[u32]) -> Result<Vec<u32>> {
        self.ep_broadcast_tokens_dispatch(tokens)
    }
    fn prepare_verify_row_masks(&self, rows: usize, masks: &[u32]) -> Result<()> {
        self.upload_row_masks(rows, masks)
    }
    fn send_verify_row_masks(&self, rows: usize) -> Result<()> {
        self.send_row_masks(rows)
    }
    fn default_stream(&self) -> u64 {
        self.default_stream_dispatch()
    }
    fn create_stream(&self) -> Result<u64> {
        self.create_stream_dispatch()
    }
    fn create_event(&self) -> Result<u64> {
        self.create_event_dispatch()
    }
    fn record_event(&self, event: u64, stream: u64) -> Result<()> {
        self.record_event_dispatch(event, stream)
    }
    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
        self.stream_wait_event_dispatch(stream, event)
    }
    fn synchronize(&self, stream: u64) -> Result<()> {
        self.synchronize_dispatch(stream)
    }
}

impl TransformerModel {
    /// Collect chunk-boundary aux layer state (PLE, QSA) for a Marconi
    /// snapshot. Returns the blobs to attach; empty when no layer carries
    /// aux state.
    pub(in crate::model) fn collect_aux_states(
        &self,
        seq: &SequenceState,
        stream: u64,
    ) -> Result<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::new();
        self.collect_aux_states_into(seq, stream, &mut out)?;
        Ok(out)
    }

    /// [`Self::collect_aux_states`] into caller-owned `out`: entries whose
    /// layer index is unchanged keep their `Vec<u8>` allocation across
    /// saves, so the decode-rollback ring and Marconi slots stop
    /// re-allocating the aux blobs on every boundary.
    pub(in crate::model) fn collect_aux_states_into(
        &self,
        seq: &SequenceState,
        stream: u64,
        out: &mut Vec<(u32, Vec<u8>)>,
    ) -> Result<()> {
        // every prefix snapshot collects here: pin the window it resumes from
        self.kv_window.queue_pin(seq);
        crate::layers::aux_d2h::begin_d2h_batch(self.gpu.as_ref(), stream)?;
        let res = aux_reuse::collect_aux_reuse_into(out, self.layers.len(), |i, buf| {
            self.layers[i as usize].snapshot_aux_into(
                seq.layer_states[i as usize].as_ref(),
                buf,
                self.gpu.as_ref(),
                stream,
            )
        });
        let fin = crate::layers::aux_d2h::finish_d2h_batch(self.gpu.as_ref(), stream);
        res?;
        fin
    }

    /// Whether restoring a snapshot WITHOUT aux blobs would be unsound for
    /// this model (some layer carries per-sequence aux state).
    pub(in crate::model) fn requires_aux_state(&self) -> bool {
        self.layers.iter().any(|l| l.has_aux_state())
    }

    /// Apply a snapshot's aux blobs to the owning layers.
    pub(in crate::model) fn apply_aux_states(
        &self,
        seq: &mut SequenceState,
        blobs: &[(u32, Vec<u8>)],
        stream: u64,
    ) -> Result<()> {
        for (i, blob) in blobs {
            self.layers[*i as usize].restore_aux(
                seq.layer_states[*i as usize].as_mut(),
                blob,
                self.gpu.as_ref(),
                stream,
            )?;
        }
        crate::layers::aux_d2h::finish_h2d_batch(self.gpu.as_ref(), stream)?;
        Ok(())
    }
}
