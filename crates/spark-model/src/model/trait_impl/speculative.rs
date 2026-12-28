// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, bail};
use atlas_core::config::{LayerType, ModelConfig};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::{DevicePtr, GpuBackend, GraphHandle, KernelHandle};
use spark_runtime::kv_cache::PagedKvCache;

use super::super::block_mgmt::{
    apply_evicted_blocks, ensure_blocks_through_decode, ensure_blocks_through_prefill,
    extract_layer_refs, reuse_prefix_match_disk_ids,
};
use super::super::ssm_pool::SsmStatePool;
use super::super::ssm_snapshot::SsmSnapshotPool;
use super::super::types::{PinnedMetaStaging, TransformerModel};
use crate::layer::{
    AttnMetadataDev, ForwardContext, GdnPrefillBuffers, LayerState, SsmLayerState, TransformerLayer,
};
use crate::layers::ops;
use crate::speculative::DraftProposer;
use crate::traits::{ChunkedPrefillPageMetadata, Model, SequenceState};
use crate::weight_map::{DenseWeight, MtpWeights, QuantizedWeight};

#[path = "mtp_hidden.rs"]
mod mtp_hidden;

impl TransformerModel {
    pub(super) fn generate_speculative_dispatch(
        &self,
        prompt_tokens: &[u32],
        params: &spark_runtime::sampler::SamplingParams,
        num_drafts: usize,
    ) -> Result<crate::engine::GenerateResult> {
        // Self-speculative mode: draft via layer-skipping (no MTP weights needed)
        if self.self_speculative {
            // The draft pass runs the attention layers, which advance any
            // per-sequence aux state (QSA indexer, PLE history); this loop
            // rewinds only `seq_len`, so the verify would lose sync.
            anyhow::ensure!(
                !TransformerModel::requires_aux_state(self),
                "self-speculative decoding is not supported on a model with per-sequence aux state"
            );
            let mut seq = self.alloc_sequence()?;
            let stream = self.gpu.default_stream();
            let result = self.generate_self_speculative_inner(
                prompt_tokens,
                params,
                num_drafts,
                &mut seq,
                stream,
            );
            self.free_sequence(&mut seq)?;
            return result;
        }

        let proposer = match &self.proposer {
            Some(p) => p.clone(),
            None => {
                // Fallback to regular generation
                return crate::engine::generate(self, prompt_tokens, params);
            }
        };

        let mut seq = self.alloc_sequence()?;
        let stream = self.gpu.default_stream();

        let result = self.generate_speculative_inner(
            prompt_tokens,
            params,
            num_drafts,
            &proposer,
            &mut seq,
            stream,
        );

        self.free_sequence(&mut seq)?;

        result
    }

    pub(super) fn has_proposer_dispatch(&self) -> bool {
        self.proposer.is_some() || self.self_speculative
    }

    pub(super) fn has_self_speculative_dispatch(&self) -> bool {
        self.self_speculative
    }

    pub(super) fn decode_draft_dispatch(
        &self,
        token: u32,
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<DevicePtr> {
        TransformerModel::decode_draft(self, token, seq, stream)
    }

    /// Give the drafter its prompt context on the FIRST propose of a sequence.
    ///
    /// COLD turn: the whole-prompt capture covers the prompt, so run the
    /// classic `prefill_drafter`. WARM turn: the capture never covers it (a
    /// reused prefix computes nothing), which is the context-blindness defect
    /// — adopt the previous turn's drafter KV and append only the new span.
    ///
    /// Extracted from `run_mtp_propose_inner` so `impl_b3.rs` does not grow
    /// past its size budget.
    pub(in crate::model) fn ensure_drafter_context(
        &self,
        proposer: &dyn DraftProposer,
        seq: &mut SequenceState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> anyhow::Result<()> {
        if self.native_glm_mtp {
            return self.ensure_native_mtp_context(proposer, seq, ctx, stream);
        }
        // Disjoint field borrows: the proposer state is mutated while the
        // token slice is read. Destructuring is what makes that legal, and it
        // avoids cloning a 12k-token vector on every propose.
        let capture_gen = seq.mtp_capture_gen;
        let SequenceState {
            tokens: seq_tokens,
            prompt_len,
            proposer_state,
            ..
        } = seq;
        let Some(prop_state) = proposer_state.as_mut() else {
            return Ok(());
        };
        // ATLAS_QWEN4EXP_MTP_PREFILL: the sampled token of the prompt's last row.
        // Ported from Enntity/atlas e7d4e1a (AGPL-3.0-only).
        proposer.prompt_tail_token(prop_state.as_mut(), seq_tokens);
        let prompt_len = *prompt_len;
        // ATLAS_MTP_DRAFTER_PREFILL: on the FIRST propose of a sequence,
        // batch-prefill the drafter's KV over the prompt (fresh-state check
        // and quant support live inside prefill_drafter; it fast-returns 0 on
        // every later call). Requires the capture to cover the full prompt —
        // a COLD turn satisfies that; a WARM turn never does, which is the
        // context-blindness defect ATLAS_MTP_CARRY_DRAFTER closes below.
        if !self.mtp_prefill_hidden.is_null() {
            let p = prompt_len;
            let captured = self
                .mtp_prefill_capture_len
                .load(std::sync::atomic::Ordering::Relaxed);
            // Ownership check: the shared capture must still be THIS
            // sequence's (stamp == current generation). At C>=2 the seqs
            // prefill back-to-back before any propose, so without this the
            // first propose of every seq but the LAST-prefilled would build
            // drafter KV from its own tokens paired with a DIFFERENT
            // sequence's hiddens. Blind (skip) beats poisoned.
            let owns_capture = capture_gen != 0
                && capture_gen
                    == self
                        .mtp_prefill_capture_gen
                        .load(std::sync::atomic::Ordering::Relaxed);
            let cold_prefill_ok = p >= 2 && captured >= p && seq_tokens.len() >= p && owns_capture;
            let carry_on = crate::model::mtp_carry::mtp_carry_drafter_enabled(&self.levers);
            // Both branches below are FIRST-PROPOSE only: `prefill_drafter`
            // enforces that itself (`mtp_state.seq_len != row_base` fast-return),
            // and the carry must not re-run once the drafter owns rows.
            let first_propose = proposer.drafter_rows(prop_state.as_mut()) == 0;
            if cold_prefill_ok {
                // A cold turn builds its own rows, so any carried entry is
                // dead. It MUST be released here: the drafter KV pool holds
                // exactly `max_seq_len / block_size + 1` blocks — one
                // sequence's worth — so a carried entry left alive would
                // starve this prefill's `alloc_block` calls.
                if carry_on && let Some(old) = self.mtp_carry.lock().take() {
                    proposer.free_drafter_kv(&old.block_table);
                }
                if let Err(e) = proposer.prefill_drafter(
                    &seq_tokens[..p],
                    self.mtp_prefill_hidden,
                    prop_state.as_mut(),
                    ctx,
                    stream,
                ) {
                    tracing::warn!("MTP drafter prefill failed (continuing without): {e:#}");
                }
            } else if carry_on && first_propose && p >= 2 {
                // WARM turn: adopt the previous turn's drafter KV and append
                // only this turn's newly-computed span. See `try_carry_drafter`.
                let outcome = self.try_carry_drafter(
                    proposer,
                    seq_tokens,
                    p,
                    prop_state.as_mut(),
                    ctx,
                    stream,
                );
                if crate::model::mtp_carry::mtp_carry_debug() {
                    tracing::info!(
                        "MTP_CARRY adopt: prompt_len={p} store={:?} -> {outcome}",
                        *self.mtp_store_range.lock(),
                    );
                }
            }
        }
        Ok(())
    }

    /// ATLAS_MTP_CARRY_DRAFTER: give the drafter this turn's prompt context on
    /// the FIRST propose of a sequence, by adopting the previous turn's
    /// drafter KV and appending only the span this turn actually computed.
    ///
    /// Why not just re-run `prefill_drafter`: measured 1136 ms over 11,947
    /// rows on GB10 (2026-07-21) against a 1134 ms warm TTFT — a full rebuild
    /// spends more TTFT than the ~10% acceptance gain returns on the scored
    /// workload. The append here is proportional to the NEW tokens.
    ///
    /// Conventions (see `mtp_carry` module docs): pair key `k` is
    /// `(embed(t_{k+1}), hidden_k)` with RoPE `k + 1`; `mtp_prefill_hidden`
    /// row `i` is `hidden_i`. Rows are compacted, so a skipped key leaves no
    /// hole — only a missing row, which is the steady state of this row space
    /// anyway.
    ///
    /// Returns the outcome for logging. Never fails the propose: every branch
    /// degrades to "drafter has fewer rows", which costs acceptance, not
    /// correctness, because the target verifies every draft.
    pub(in crate::model) fn try_carry_drafter(
        &self,
        proposer: &dyn DraftProposer,
        seq_tokens: &[u32],
        prompt_len: usize,
        prop_state: &mut dyn crate::speculative::ProposerState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> crate::model::mtp_carry::CarryOutcome {
        use crate::model::mtp_carry::{CarryOutcome, hidden_row_offset, plan_append};
        let prompt = &seq_tokens[..prompt_len.min(seq_tokens.len())];
        let Some(entry) = self.mtp_carry.lock().take() else {
            return CarryOutcome::NoCarry;
        };
        let Some((rows, last_key)) = entry.usable_by(prompt) else {
            let common = entry.common_prefix_len(prompt);
            proposer.free_drafter_kv(&entry.block_table);
            return CarryOutcome::PrefixMismatch {
                common,
                entry_rows: entry.rows,
            };
        };
        // `install_drafter_kv` takes ownership on success only; keep a copy of
        // the ids so a refused install frees them instead of leaking.
        let block_ids = entry.block_table.clone();
        if !proposer.install_drafter_kv(prop_state, entry.block_table, rows, Some(last_key)) {
            // Fresh-state precondition violated (the drafter already has rows).
            // Nothing owns these blocks now, so release them here.
            proposer.free_drafter_kv(&block_ids);
            return CarryOutcome::NoCarry;
        }
        let (lo, hi) = *self.mtp_store_range.lock();
        let Some(plan) = plan_append(last_key, prompt.len(), lo, hi) else {
            return CarryOutcome::NoHiddens;
        };
        // `drafter_rows_impl` reads `tokens[r + 1]` and `hiddens` row `r` for
        // row r, and RoPE `pos_base + r`. Row r must be pair key
        // `first_key + r`, i.e. `(embed(t_{first_key+r+1}), hidden_{first_key+r})`
        // at RoPE `first_key + r + 1`.
        let tokens = &prompt[plan.first_key..];
        let hiddens = hidden_row_offset(
            self.mtp_prefill_hidden,
            plan.first_key,
            self.config.hidden_size,
        );
        match proposer.catchup_drafter(
            tokens,
            hiddens,
            rows,
            plan.first_key + 1,
            prop_state,
            ctx,
            stream,
        ) {
            Ok(appended) => CarryOutcome::Adopted {
                rows,
                appended,
                first_key: plan.first_key,
            },
            Err(e) => {
                tracing::warn!("MTP carry append failed (drafter keeps carried rows): {e:#}");
                CarryOutcome::Adopted {
                    rows,
                    appended: 0,
                    first_key: plan.first_key,
                }
            }
        }
    }

    pub(super) fn save_hidden_for_mtp_dispatch(
        &self,
        token_idx: usize,
        _stream: u64,
    ) -> Result<()> {
        let stream = self.gpu.default_stream();
        let h = self.config.hidden_size;
        // GLM consumes post-final-norm; other families retain raw hidden.
        // The verifier's SSM commit touches only state-pool H/conv storage,
        // so both source tensors are still live when this copy is queued.
        mtp_hidden::copy_target_hidden_row(
            self.gpu.as_ref(),
            &self.config.model_type,
            self.buffers.hidden_states(),
            self.buffers.norm_output(),
            self.mtp_hidden_save,
            h,
            token_idx,
            stream,
        )?;
        self.last_mtp_hidden_idx
            .store(token_idx, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Stage mHC stream row `row` into row 0 for the drafter. See
    /// `Model::select_mtp_stream_row`. `ATLAS_MTP_STREAM_ROW_FIX=0` restores
    /// the always-row-0 read, for A/B against the acceptance it costs.
    pub(super) fn select_mtp_stream_row_dispatch(&self, row: usize) -> Result<()> {
        if row == 0 {
            return Ok(());
        }
        // DIAGNOSTIC (`ATLAS_MTP_STREAM_ROW_MAX`): apply the selection only up
        // to this row. Exists to separate two explanations for K=3 losing
        // greedy exactness while K=2 keeps it — is row 2's copy itself wrong,
        // or is the K=3 verify simply not draft-invariant, so that ANY change
        // to the proposed drafts moves the output? Setting this to 1 keeps the
        // copy K=2 validated and drops only row 2.
        if row > Self::stream_row_max_inner() {
            return Ok(());
        }
        // `hc_streams` is [M, hc, H] FP32 (buffers::sizes -- m*hc*h*4), so a
        // row is one contiguous hc*H span and rows never overlap.
        let Some(row_bytes) = self.mtp_stream_row_bytes() else {
            return Ok(());
        };
        let src = self.buffers.hc_streams().offset(row * row_bytes);
        let dst = self.buffers.hc_streams();
        let stream = self.gpu.default_stream();
        self.gpu.copy_d2d_async(src, dst, row_bytes, stream)?;
        Ok(())
    }

    /// Batched-verify Phase 2: copy the model-specific hidden row `rows[i]` (the
    /// accepted position of sequence i in the just-run batched verify
    /// forward) into stash slot i, BEFORE any propose clobbers the shared
    /// `hidden_states` buffer (every drafter `forward_one` writes into it —
    /// mtp_multi.rs). Same model-specific representation contract as
    /// `save_hidden_for_mtp_dispatch`.
    pub(super) fn stash_verify_hidden_rows_dispatch(
        &self,
        rows: &[usize],
        _stream: u64,
    ) -> Result<()> {
        if self.config.model_type == "deepseek_v41" {
            return Ok(());
        }
        anyhow::ensure!(
            !self.verify_hidden_stash.is_null(),
            "stash_verify_hidden_rows: verify_hidden_stash not allocated (no MTP proposer)"
        );
        let stash_cap = crate::layer::verify_batch_max_seqs();
        anyhow::ensure!(
            rows.len() <= stash_cap,
            "stash_verify_hidden_rows: {} rows exceeds the {}-slot stash",
            rows.len(),
            stash_cap
        );
        let stream = self.gpu.default_stream();
        let h = self.config.hidden_size;
        let bf16 = 2usize; // both target representations are BF16
        for (i, &row) in rows.iter().enumerate() {
            let dst = self.verify_hidden_stash.offset(i * h * bf16);
            mtp_hidden::copy_target_hidden_row(
                self.gpu.as_ref(),
                &self.config.model_type,
                self.buffers.hidden_states(),
                self.buffers.norm_output(),
                dst,
                h,
                row,
                stream,
            )?;
        }
        // Same rows, the stream highway. Staged together with the hiddens and
        // restored together, so the two inputs can never name different
        // positions. See `Model::select_mtp_stream_row`.
        if let Some(row_bytes) = self.mtp_stream_row_bytes()
            && !self.verify_stream_stash.is_null()
        {
            for (i, &row) in rows.iter().enumerate() {
                let src = self.buffers.hc_streams().offset(row * row_bytes);
                let dst = self.verify_stream_stash.offset(i * row_bytes);
                self.gpu.copy_d2d_async(src, dst, row_bytes, stream)?;
            }
        }
        Ok(())
    }

    /// Highest verify row the stream selection is applied to
    /// (`ATLAS_MTP_STREAM_ROW_MAX`, default unbounded). Diagnostic only.
    fn stream_row_max_inner() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("ATLAS_MTP_STREAM_ROW_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX)
        })
    }

    /// Bytes per `hc_streams` row (`hc * hidden * 4`), or `None` when this
    /// model has no highway or the fix is disabled via
    /// `ATLAS_MTP_STREAM_ROW_FIX=0`.
    ///
    /// Deliberately does NOT require `verify_stream_stash`: qwen4_exp installs
    /// its proposer AFTER construction, so every `proposer.is_some()`-gated
    /// buffer is NULL for it — including that stash. Gating the LIVE row
    /// selection on the stash silently disabled the whole fix on the only
    /// model that needs it. Stash callers check the pointer themselves.
    pub(super) fn mtp_stream_row_bytes(&self) -> Option<usize> {
        let hc = self.config.hc_mult.max(self.config.hc_count);
        if hc == 0 || std::env::var("ATLAS_MTP_STREAM_ROW_FIX").ok().as_deref() == Some("0") {
            return None;
        }
        Some(
            hc * self.config.hidden_size
                * crate::layers::ops::hc_elem_bytes(&self.config.model_type),
        )
    }

    /// Batched-verify Phase 3: stash slot `idx` → `mtp_hidden_save` (the MTP
    /// head's input). Stashed-row variant of `save_hidden_for_mtp_dispatch`
    /// for verdicts applied AFTER a propose has overwritten the live rows.
    pub(super) fn save_hidden_for_mtp_from_stash_dispatch(
        &self,
        idx: usize,
        _stream: u64,
    ) -> Result<()> {
        if self.config.model_type == "deepseek_v41" {
            return Ok(());
        }
        anyhow::ensure!(
            !self.verify_hidden_stash.is_null(),
            "save_hidden_for_mtp_from_stash: verify_hidden_stash not allocated"
        );
        let stash_cap = crate::layer::verify_batch_max_seqs();
        anyhow::ensure!(
            idx < stash_cap,
            "save_hidden_for_mtp_from_stash: idx {idx} >= {}",
            stash_cap
        );
        let stream = self.gpu.default_stream();
        let h = self.config.hidden_size;
        let bf16 = 2usize;
        let src = self.verify_hidden_stash.offset(idx * h * bf16);
        self.gpu
            .copy_d2d_async(src, self.mtp_hidden_save, h * bf16, stream)?;
        // Restore this sequence's stream row into `hc_streams` row 0, which is
        // where a pre-mixer drafter reads its input from.
        self.restore_stream_rows_from_stash(&[idx])
    }

    /// ATLAS_MTP_CATCHUP: ring-capture the final hidden of a serially
    /// decoded token (position `pos`), keeping the ring's position range
    /// contiguous (a gap resets the range to just this row).
    pub(super) fn save_hidden_for_catchup_dispatch(
        &self,
        token_idx: usize,
        pos: usize,
    ) -> Result<()> {
        if self.mtp_catchup_ring.is_null() {
            return Ok(());
        }
        let ring_rows = super::super::types::MTP_CATCHUP_RING_ROWS;
        let stream = self.gpu.default_stream();
        let h = self.config.hidden_size;
        let bf16 = 2usize;
        let src = self.buffers.hidden_states().offset(token_idx * h * bf16);
        let dst = self.mtp_catchup_ring.offset((pos % ring_rows) * h * bf16);
        self.gpu.copy_d2d_async(src, dst, h * bf16, stream)?;
        if crate::speculative::mtp_refeed_debug() {
            self.gpu.synchronize(stream)?;
            let fp_src = crate::speculative::hidden_fingerprint(self.gpu.as_ref(), src, h);
            let fp_dst = crate::speculative::hidden_fingerprint(self.gpu.as_ref(), dst, h);
            tracing::info!(
                "REFEED_DBG ring_write label={pos} row={token_idx} slot={} \
                 fp_src={fp_src:016x} fp_dst={fp_dst:016x} match={}",
                pos % ring_rows,
                fp_src == fp_dst,
            );
        }
        let mut meta = self.mtp_catchup_meta.lock();
        let (start, count) = *meta;
        *meta = if count > 0 && pos == start + count {
            // Contiguous append; cap the range at ring capacity by advancing
            // the start once the ring wraps (oldest row overwritten).
            if count == ring_rows {
                (start + 1, ring_rows)
            } else {
                (start, count + 1)
            }
        } else {
            (pos, 1)
        };
        Ok(())
    }

    pub(super) fn run_mtp_propose_dispatch(
        &self,
        token: u32,
        position: usize,
        seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Option<u32>> {
        let drafts = self.run_mtp_propose_multi(token, position, 1, seq, 0, None)?;
        Ok(drafts.into_iter().next())
    }

    pub(super) fn run_mtp_propose_multi_dispatch(
        &self,
        token: u32,
        position: usize,
        num_drafts: usize,
        seq: &mut SequenceState,
        _stream: u64,
        grammar_bitmask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        // MTP loads ALL experts on every rank — no EP all_reduce needed.
        // Rank 1 does not participate in MTP propose.
        self.run_mtp_propose_inner(token, position, num_drafts, seq, grammar_bitmask)
    }

    /// Batched cross-sequence propose (batched K=4 verify path). Target
    /// hiddens are read DIRECTLY from the verify stash rows (`stash_idx[i]`),
    /// so the single-slot `mtp_hidden_save` is never involved. The catchup /
    /// refeed / carry blocks of `run_mtp_propose_inner` are force-disabled in
    /// multi-seq MTP mode (the only mode that reaches this path), so skipping
    /// them here matches the per-seq behavior at cap > 1 exactly.
    pub(super) fn run_mtp_propose_batched_dispatch(
        &self,
        tokens: &[u32],
        positions: &[usize],
        stash_idx: &[usize],
        num_drafts: usize,
        seqs: &mut [&mut SequenceState],
        out_conf: Option<&mut Vec<Vec<f32>>>,
        grammar_bitmasks: Option<&[Option<Vec<i32>>]>,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        let proposer = match &self.proposer {
            Some(p) => p.as_ref(),
            None => return Ok(None),
        };
        // The confidence clamp is a per-seq propose feature; keep semantics
        // by falling back whenever it is armed.
        if crate::speculative::draft_conf_tau() > 0.0 {
            return Ok(None);
        }
        let is_dsv41 = self.config.model_type == "deepseek_v41";
        if !is_dsv41 && self.verify_hidden_stash.is_null() {
            return Ok(None);
        }
        if is_dsv41 {
            crate::layers::deepseek_v41::draft_seq::select_batch_from_seqs(seqs);
        }
        let stream = self.gpu.default_stream();
        let ctx = ForwardContext {
            ssm_batch: None,
            buffers: &self.buffers,
            gpu: self.gpu.as_ref(),
            config: &self.config,
            dispatch: &self.dispatch,
            // Route-aware v0: base (Skip) proceeds free; an active adapter is
            // rejected before the fold on these multi-seq/speculative paths
            // (reject_decode_lora), so Fold is inert here.
            moe_lora_route: self.decode_moe_route(),
            derived: &self.derived,
            levers: &self.levers,
            stats: &self.stats,
            attn_metadata: None,
            profile: false,
            comm: None,
            graph_capture: false,
            gdn_exact_replay: false,
            token_ids: None,
            host_token_ids: None,
            routed_lora_layers: None,
            midchunk_capture: None,
        };
        // First-propose drafter context (cold-turn prefill); fast no-op on
        // every later call — same as the per-seq path.
        for seq in seqs.iter_mut() {
            self.ensure_drafter_context(proposer, seq, &ctx, stream)?;
        }
        let h = self.config.hidden_size;
        // DFlash drafts from the 5-layer target stack: read the seq's own
        // region of dflash_hidden_save ([i*kmax .. i*kmax+ks), written by
        // try_dflash_capture_batched during the batched verify) at the
        // accepted row. The 1-hidden stash row is NOT the stack — reading
        // ctx_slot_bytes (5 hiddens) from it let each seq's ctx append
        // pick up the NEXT seqs' stash slots (garbage ctx → accept 0).
        // MTP/EAGLE proposers keep the stash path (single hidden).
        let hiddens: Vec<spark_runtime::gpu::DevicePtr> = if is_dsv41 {
            vec![spark_runtime::gpu::DevicePtr::NULL; tokens.len()]
        } else {
            match self.dflash_hidden_save {
                Some(base) if !self.dflash_capture_layers.is_empty() => {
                    let kmax = self.dflash_hidden_save_rows;
                    let slot_bytes = self.dflash_capture_layers.len() * h * 2;
                    seqs.iter()
                        .map(|seq| -> Result<spark_runtime::gpu::DevicePtr> {
                            let acc = seq
                                .proposer_state
                                .as_ref()
                                .and_then(|s| {
                                    s.as_any()
                                        .downcast_ref::<crate::layers::DflashProposerState>()
                                })
                                .map(|d| d.last_num_accepted)
                                .unwrap_or(0)
                                .min(kmax.saturating_sub(1));
                            // The region this step's verify captured into: the
                            // sequence's live slot (`dflash_hidden_save_slot`).
                            let slot = seq.dflash_hidden_save_slot()?;
                            anyhow::ensure!(
                                slot < self.dflash_hidden_save_nseq,
                                "DFlash re-propose owner slot {slot} exceeds capacity {}",
                                self.dflash_hidden_save_nseq
                            );
                            Ok(base.offset((slot * kmax + acc) * slot_bytes))
                        })
                        .collect::<Result<Vec<_>>>()?
                }
                _ => {
                    // A pre-mixer drafter reads its rows' streams, not the hidden.
                    self.restore_stream_rows_from_stash(stash_idx)?;
                    stash_idx
                        .iter()
                        .map(|&i| self.verify_hidden_stash.offset(i * h * 2))
                        .collect()
                }
            }
        };
        let mut states: Vec<&mut dyn crate::speculative::ProposerState> = Vec::new();
        let mut expected_owners = Vec::with_capacity(seqs.len());
        for seq in seqs.iter_mut() {
            let expected = seq.expected_dspark_owner()?;
            match seq.proposer_state.as_mut() {
                Some(s) => {
                    if let Some(dstate) = s
                        .as_any_mut()
                        .downcast_mut::<crate::layers::DflashProposerState>()
                    {
                        dstate
                            .lifecycle
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "DFlash batched proposer state has no generation owner"
                                )
                            })?
                            .validate_access(expected)?;
                    }
                    expected_owners.push(expected);
                    states.push(s.as_mut());
                }
                None => return Ok(None),
            }
        }
        // ATLAS_GLM_DRAFT_TP_BATCH: a batched propose that swaps halves with
        // the worker carries the communicator, and is announced with its rows
        // right before it runs.
        let grammar = grammar_bitmasks.is_some_and(|m| m.iter().any(Option::is_some));
        let split = self.draft_split_batch(proposer, tokens.len(), grammar);
        if let Some((comm, rows)) = split {
            // ATLAS_GLM_DRAFT_TP_CTX: with the rows ride its context rows.
            let seqs: Vec<_> = states
                .iter()
                .zip(&hiddens)
                .zip(positions)
                .map(|((state, &stack), &position)| (&**state, Some(stack), position))
                .collect();
            let ctx_rows = proposer.rank_split_ctx(comm, &seqs);
            self.announce_draft_split_rows(rows, tokens.len(), ctx_rows)?;
        }
        // ATLAS_QWEN4EXP_MTP_DRAFT_TP: a qwen4_exp batched propose whose draft
        // head the worker shares, announced with its plan.
        let tp = match split {
            Some(_) => None,
            None => self.announce_draft_tp(proposer, tokens.len(), num_drafts, grammar, &ctx)?,
        };
        let ctx = ForwardContext {
            comm: split.map(|(comm, _)| comm).or(tp),
            ..ctx
        };
        proposer.propose_batch(
            tokens,
            &hiddens,
            positions,
            num_drafts,
            &mut states,
            Some(&expected_owners),
            &ctx,
            stream,
            out_conf,
            grammar_bitmasks,
        )
    }

    pub(super) fn read_deferred_draft_token_dispatch(&self) -> Result<u32> {
        let proposer = match &self.proposer {
            Some(p) => p.as_ref(),
            None => return Ok(0),
        };
        proposer.read_deferred_draft_token(self.gpu.as_ref())
    }

    pub(super) fn trim_proposer_state_dispatch(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
        _stream: u64,
    ) -> Result<()> {
        let proposer = match &self.proposer {
            Some(p) => p.as_ref(),
            None => return Ok(()),
        };
        let stream = self.gpu.default_stream();
        let expected = seq.expected_dspark_owner()?;
        if let Some(ref mut state) = seq.proposer_state {
            if let Some(dstate) = state
                .as_any_mut()
                .downcast_mut::<crate::layers::DflashProposerState>()
            {
                dstate
                    .lifecycle
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DFlash trim state has no generation owner"))?
                    .validate_access(expected)?;
            }
            proposer.after_verify(num_accepted, Some(expected), state.as_mut(), stream)?;
            // The verify left this sequence's own rows in the capture buffer.
            crate::layers::dflash_head::note_own_capture(state.as_mut());
        }
        Ok(())
    }
}
