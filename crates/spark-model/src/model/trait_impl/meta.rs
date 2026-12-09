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
use crate::layers::dflash_head::{CaptureDescriptor, DflashProposerState, SequenceGeneration};
use crate::layers::ops;
use crate::speculative::DraftProposer;
use crate::traits::{ChunkedPrefillPageMetadata, Model, SequenceState};
use crate::weight_map::{DenseWeight, MtpWeights, QuantizedWeight};

mod grid;
mod kv_cap;

impl TransformerModel {
    pub(super) fn vocab_size_dispatch(&self) -> usize {
        self.config.vocab_size
    }

    pub(super) fn high_speed_swap_dims_dispatch(&self) -> Option<spark_storage::ModelDims> {
        // Only attention models have a meaningful sense of K/V blocks; SSM-
        // only models would need a different orchestrator. We expose dims
        // unconditionally and let the scheduler decide whether to install,
        // gated by the user's --high-speed-swap CLI choice.
        //
        // KV paging identity (ATLAS_KV_PAGING): the SAME config-derived
        // fingerprint the SSM tier uses (quant identity + geometry + the
        // ATLAS_MODEL_ID salt), via the KV convention (blob_bytes = 0).
        // Underivable ⇒ None with a loud warn; the flag-ON connect then fails
        // fast with an actionable error unless ATLAS_KV_PAGING_NS is set. Every
        // other path ignores the field (default-off ⇒ unread).
        let model_fp = match crate::model::ssm_tier::ModelFingerprint::derive_kv(&self.config) {
            Ok(fp) => Some(fp.nonzero()),
            Err(e) => {
                tracing::warn!(
                    "KV paging fingerprint underivable ({e:#}); ATLAS_KV_PAGING=1 \
                     will fail fast unless ATLAS_KV_PAGING_NS is set"
                );
                None
            }
        };
        Some(spark_storage::ModelDims {
            num_layers: self.config.num_hidden_layers as u32,
            max_blocks_per_layer: self.max_blocks_per_seq,
            num_q_heads: self.config.num_attention_heads as u16,
            num_kv_heads: self.config.num_key_value_heads as u16,
            head_dim: self.config.head_dim as u16,
            block_size: self.kv_cache.lock().block_size() as u16,
            model_fp,
        })
    }

    /// Storage dtype of this sequence's SSM h-state (`ATLAS_SSM_H_FP16`).
    ///
    /// Read from the sequence's own first SSM layer state, which the decode
    /// mixer flips on its first decode step — so this is the invariant itself,
    /// not an assumption about it. Every layer of a sequence converts on the
    /// same step, so the first is representative.
    pub(super) fn seq_ssm_h_is_f16(&self, seq: &SequenceState) -> bool {
        seq.layer_states
            .iter()
            .find_map(|ls| ls.as_any().downcast_ref::<SsmLayerState>())
            .is_some_and(|s| s.h_is_f16)
    }

    /// Narrow this sequence's SSM h-state to FP16 (`ATLAS_SSM_H_FP16`), once.
    ///
    /// ★ MUST be called from the model's decode entry points, OUTSIDE the CUDA
    /// graph region. Launching it from inside the layer puts the conversion
    /// into the captured graph, which then re-converts the already-FP16 state
    /// on every replay — fluent-but-degenerate output that the host-side
    /// `h_is_f16` flag cannot prevent, because the flag correctly says
    /// "converted" while the graph replays the launch anyway.
    ///
    /// No-op when the flag is absent or the sequence is already converted, so
    /// it is safe (and cheap) to call on every decode step.
    /// ★ The stream is NOT a parameter. Every decode entry point reassigns its
    /// working stream to `default_stream()` before compute, and the staging
    /// buffer below is a SINGLE shared allocation — so issuing the conversion
    /// on a caller-supplied stream both (a) leaves it unordered against the
    /// decode kernels that read the state and (b) lets two sequences'
    /// conversions interleave through the same scratch. That produced NaN
    /// h-states on a concurrency-dependent subset of sequences (7/16 at C=16,
    /// 6/128 at C=128; clean at C<=8), surfacing as `"In!!!!!!"` completions
    /// cut at 49 tokens. Taking the stream from the backend makes the whole
    /// sequence of conversions self-serialising and ordered ahead of decode.
    pub(crate) fn ssm_h_to_f16_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        let stream = self.gpu.default_stream();
        if !crate::layers::qwen3_ssm::ssm_h_fp16_enabled() || self.ssm_pool.num_ssm_layers == 0 {
            return Ok(());
        }
        let h_bytes = self.ssm_pool.h_bytes;
        let f16_bytes = h_bytes / 2;
        let mut pending = false;
        for ls in seq.layer_states.iter() {
            if let Some(s) = ls.as_any().downcast_ref::<SsmLayerState>()
                && !s.h_is_f16
            {
                pending = true;
                break;
            }
        }
        if !pending {
            return Ok(());
        }
        if self.ssm_h_f32_to_f16_kernel.0 == 0 {
            bail!(
                "ATLAS_SSM_H_FP16: ssm_h_dtype::ssm_h_state_f32_to_f16 did not resolve on this                  target — refusing to run the FP16 decode kernels over an FP32 pool"
            );
        }
        let scratch = match self.ssm_h_f16_scratch.get() {
            Some(p) => *p,
            None => {
                let p = self.gpu.alloc(f16_bytes)?;
                let _ = self.ssm_h_f16_scratch.set(p);
                p
            }
        };
        for ls in seq.layer_states.iter_mut() {
            let Some(s) = ls.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            if s.h_is_f16 {
                continue;
            }
            crate::layers::ops::ssm_h_state_f32_to_f16(
                self.gpu.as_ref(),
                self.ssm_h_f32_to_f16_kernel,
                s.h_state,
                scratch,
                (h_bytes / 4) as u64,
                stream,
            )?;
            self.gpu
                .copy_d2d_async(scratch, s.h_state, f16_bytes, stream)?;
            s.h_is_f16 = true;
        }
        Ok(())
    }

    /// Whether this sequence's SSM h-state is stored BF16 (qwen4_exp
    /// `h_is_bf16`). Read from the layer state — the single source of truth.
    pub(super) fn seq_ssm_h_is_bf16(&self, seq: &SequenceState) -> bool {
        seq.layer_states
            .iter()
            .find_map(|ls| ls.as_any().downcast_ref::<SsmLayerState>())
            .is_some_and(|s| s.h_is_bf16)
    }

    /// Narrow this sequence's SSM h-state to BF16 (qwen4_exp `h_is_bf16`),
    /// once. Same contract as `ssm_h_to_f16_dispatch`: called at decode entry
    /// points OUTSIDE the CUDA-graph region, on `default_stream()`, and a
    /// no-op unless the arm resolved (`self.qwen4exp_h_bf16`).
    pub(crate) fn ssm_h_to_bf16_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        let stream = self.gpu.default_stream();
        if !self.qwen4exp_h_bf16 || self.ssm_pool.num_ssm_layers == 0 {
            return Ok(());
        }
        let h_bytes = self.ssm_pool.h_bytes;
        let bf16_bytes = h_bytes / 2;
        let mut pending = false;
        for ls in seq.layer_states.iter() {
            if let Some(s) = ls.as_any().downcast_ref::<SsmLayerState>()
                && !s.h_is_bf16
            {
                pending = true;
                break;
            }
        }
        if !pending {
            return Ok(());
        }
        if self.ssm_h_f32_to_bf16_kernel.0 == 0 {
            bail!(
                "qwen4_exp BF16 h-state: ssm_h_dtype::ssm_h_state_f32_to_bf16 did not resolve                  on this target — refusing to run the BF16 decode kernels over an FP32 pool"
            );
        }
        let scratch = match self.ssm_h_bf16_scratch.get() {
            Some(p) => *p,
            None => {
                let p = self.gpu.alloc(h_bytes)?;
                let _ = self.ssm_h_bf16_scratch.set(p);
                p
            }
        };
        for ls in seq.layer_states.iter_mut() {
            let Some(s) = ls.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            if s.h_is_bf16 {
                continue;
            }
            crate::layers::ops::ssm_h_state_f32_to_bf16(
                self.gpu.as_ref(),
                self.ssm_h_f32_to_bf16_kernel,
                s.h_state,
                scratch,
                (h_bytes / 4) as u64,
                stream,
            )?;
            self.gpu
                .copy_d2d_async(scratch, s.h_state, bf16_bytes, stream)?;
            s.h_is_bf16 = true;
        }
        Ok(())
    }

    /// Widen this sequence's SSM h-state back to FP32 (the decode -> prefill
    /// edge of `h_is_bf16`). The inverse of `ssm_h_to_bf16_dispatch`, through
    /// the same scratch: BF16 (first `h_bytes / 2` of the slot) -> FP32
    /// scratch -> FP32 slot. Idempotent; no-op when the arm is off or the
    /// sequence is already FP32.
    pub(crate) fn ssm_h_bf16_to_f32_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        let stream = self.gpu.default_stream();
        if !self.qwen4exp_h_bf16 || self.ssm_pool.num_ssm_layers == 0 {
            return Ok(());
        }
        let h_bytes = self.ssm_pool.h_bytes;
        let mut pending = false;
        for ls in seq.layer_states.iter() {
            if let Some(s) = ls.as_any().downcast_ref::<SsmLayerState>()
                && s.h_is_bf16
            {
                pending = true;
                break;
            }
        }
        if !pending {
            return Ok(());
        }
        if self.ssm_h_bf16_to_f32_kernel.0 == 0 {
            bail!(
                "qwen4_exp BF16 h-state: ssm_h_dtype::ssm_h_state_bf16_to_f32 did not resolve                  on this target — refusing to run the FP32 prefill kernels over a BF16 slot"
            );
        }
        let scratch = match self.ssm_h_bf16_scratch.get() {
            Some(p) => *p,
            None => {
                let p = self.gpu.alloc(h_bytes)?;
                let _ = self.ssm_h_bf16_scratch.set(p);
                p
            }
        };
        for ls in seq.layer_states.iter_mut() {
            let Some(s) = ls.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            if !s.h_is_bf16 {
                continue;
            }
            crate::layers::ops::ssm_h_state_bf16_to_f32(
                self.gpu.as_ref(),
                self.ssm_h_bf16_to_f32_kernel,
                s.h_state,
                scratch,
                (h_bytes / 4) as u64,
                stream,
            )?;
            self.gpu
                .copy_d2d_async(scratch, s.h_state, h_bytes, stream)?;
            s.h_is_bf16 = false;
        }
        Ok(())
    }

    pub(super) fn normalize_ssm_states_dispatch(
        &self,
        seq: &SequenceState,
        stream: u64,
    ) -> Result<()> {
        use spark_runtime::kernel_args::KernelLaunch;

        // GLM's reference KDA recurrence does not clamp its recurrent state.
        // Keep the upstream policy unless this semantic experiment explicitly
        // opts out; never change normalization for another model family.
        if self.config.model_type == "glm5_next"
            && std::env::var("ATLAS_GLM_SSM_NORMALIZE").as_deref() == Ok("0")
        {
            return Ok(());
        }

        let num_ssm = self.ssm_pool.num_ssm_layers;
        if num_ssm == 0 || self.ssm_state_norm_kernel.0 == 0 {
            return Ok(());
        }
        // Stage 1 leaves prefill FP32 end-to-end and this normalize only ever
        // runs on a PREFILLING sequence (its one decode-path caller is gated on
        // `mamba_num_heads > 0`, which is 0 for GDN), so the FP16 arm is not
        // reached today. It is selected from the real invariant rather than
        // hardcoded so stage 2 — native FP16 prefill writes — does not have to
        // reopen this dispatch.
        let norm_k = if self.seq_ssm_h_is_f16(seq) {
            if self.ssm_state_norm_f16_kernel.0 == 0 {
                anyhow::bail!(
                    "ATLAS_SSM_H_FP16: ssm_state_norm::ssm_state_clamp_norm_fused_f16 did not                      resolve, refusing to clamp an FP16 state through the FP32 kernel"
                );
            }
            self.ssm_state_norm_f16_kernel
        } else {
            self.ssm_state_norm_kernel
        };
        let slot = seq.slot_idx;

        // Build pointer table: [layer_0_h_state, layer_1_h_state, ...]
        let ptrs: Vec<u64> = (0..num_ssm)
            .map(|i| self.ssm_pool.h_state(i, slot).0)
            .collect();
        // SAFETY: the length is derived from `ptrs` itself —
        // `ptrs.len() * size_of::<u64>()` — over the `Vec<u64>` the `collect`
        // above just materialised (`len == num_ssm`, every element written by
        // the map, no `with_capacity` gap).
        let ptr_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8) };
        self.gpu
            .copy_h2d_async(ptr_bytes, self.ssm_norm_ptrs_buf, stream)?;

        let (num_heads, k_dim, v_dim) = self.config.ssm_state_norm_dims();

        KernelLaunch::new(self.gpu.as_ref(), norm_k)
            .grid([num_heads as u32, num_ssm as u32, 1])
            .block([v_dim as u32, 1, 1])
            .arg_ptr(self.ssm_norm_ptrs_buf)
            .arg_u32(num_heads as u32)
            .arg_u32(k_dim as u32)
            .arg_u32(v_dim as u32)
            .launch(stream)?;

        Ok(())
    }

    pub(super) fn bind_gpu_to_thread_dispatch(&self) -> Result<()> {
        self.gpu.bind_to_thread()
    }

    pub(super) fn alloc_sequence_dispatch(&self) -> Result<SequenceState> {
        self.alloc_sequence_reset(true)
    }

    /// [`Self::alloc_sequence_dispatch`]; `reset = false` skips zeroing the
    /// slot's SSM state (a score pass zeroes or overwrites what it reads, and
    /// the slot's next owner resets it on claim).
    pub(super) fn alloc_sequence_reset(&self, reset: bool) -> Result<SequenceState> {
        // Claim via the RAII guard so the slot is returned to the pool on EVERY
        // sequence-exit path (normal finish, abort/cancel, decode error,
        // swap-out failure, panic). The explicit `free_sequence`/
        // `compact_sequence` paths neutralize the guard so release is
        // exactly-once. `slot_idx` is derived from the guard (SSOT for the
        // owned index lives in the guard until an explicit path takes it).
        let t_alloc = std::time::Instant::now();
        let slot_guard = self.ssm_pool.claim_guarded()?;
        let slot = slot_guard
            .idx()
            .expect("claim_guarded returns a guard owning a slot");
        // A slot released by its guard (abort, panic) skipped `free`: drop any
        // commit its last sequence left pending, or a flush would land it on
        // this one (ATLAS_QWEN4EXP_GDN_COMMIT_FUSE).
        self.gdn_fuse_drop_slot(slot);
        let t_claim = t_alloc.elapsed();
        // NOTE: `reset_slot` below zeroes h_state + conv_state + intermediates +
        // checkpoints — a strict superset of `zero_slot` (h+conv only). The
        // intervening layer_states construction only assigns pool pointers and
        // never writes the state, so the earlier `zero_slot` was redundant work.
        // ATLAS_MTP_DRAFTER_PREFILL: a fresh sequence invalidates the
        // whole-prompt hidden capture — without this, a warm-restored prefill
        // (no chunks computed) would pair the NEW prompt's tokens with the
        // PREVIOUS sequence's captured hiddens in the drafter prefill.
        self.mtp_prefill_capture_len
            .store(0, std::sync::atomic::Ordering::Relaxed);
        // ATLAS_MTP_CARRY_DRAFTER: the position-indexed hidden interval is
        // per-sequence by construction. Resetting it here is what makes the
        // carry path immune to the latent cross-sequence stale-hidden bug that
        // the legacy `captured >= prompt_len` guard still has: a warm-turn
        // append can only ever read rows THIS sequence's prefill wrote.
        *self.mtp_store_range.lock() = (0, 0);

        // Build layer states: SSM layers point into the pool (fixed addresses),
        // attention layers use their own alloc_state (EmptyLayerState).
        // When MTP is available, pre-allocate checkpoint + K=2 intermediate
        // buffers so CUDA graph capture doesn't trigger lazy allocation.
        let mut ssm_layer_idx = 0usize;
        let mut layer_states: Vec<Box<dyn LayerState>> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                // Layer-independent (one FP32 staging blob per SLOT), so it is
                let stage = self.ssm_pool.h_prefill_stage(slot);
                let mut ssm_state = SsmLayerState {
                    h_state: self.ssm_pool.h_state(ssm_layer_idx, slot),
                    conv_state: self.ssm_pool.conv_state(ssm_layer_idx, slot),
                    h_state_checkpoint: None,
                    conv_state_checkpoint: None,
                    h_state_intermediates: Vec::new(),
                    kda_records: spark_runtime::gpu::DevicePtr::NULL,
                    conv_state_intermediates: Vec::new(),
                    gdn_commit_qkv: DevicePtr(0),
                    gdn_commit_gb: DevicePtr(0),
                    gdn_commit_pending: false,
                    gdn_fuse_n: DevicePtr::NULL,
                    // A freshly allocated slot has just been zeroed, and zero
                    // is zero in both formats. Which format it then HOLDS is
                    // decided by the pool width, not by the phase: under the
                    // stage-3 f16-SIZED pool the slot is physically 2
                    // bytes/element and prefill stages its FP32 work
                    // elsewhere, so the slot is FP16 from here on and the
                    // decode mixer has nothing to do. Under an FP32-sized
                    // pool prefill writes FP32 in place and FP32 is the truth
                    // until the mixer converts.
                    h_is_f16: stage.is_some(),
                    h_is_bf16: false,
                    h_prefill_stage: stage,
                    ple: None,
                };

                self.ssm_pool
                    .attach_verify_rollback(ssm_layer_idx, slot, &mut ssm_state);

                layer_states.push(Box::new(ssm_state));
                ssm_layer_idx += 1;
            } else {
                layer_states.push(layer.alloc_state(self.gpu.as_ref())?);
            }
        }

        let t_layers = t_alloc.elapsed();

        // Zero SSM states for the new sequence.
        // Synchronous reset: memset + stream sync ensures zero is visible
        // before any subsequent kernel reads the state.
        if reset {
            self.ssm_pool.reset_slot(slot, self.gpu.as_ref())?;
            // Double-check: explicit sync to guarantee zero is complete
            self.gpu.synchronize(self.gpu.default_stream())?;
        }
        let t_reset = t_alloc.elapsed();

        let dspark_generation = super::super::dspark_generation::next_dspark_generation(
            &self.dspark_sequence_generation,
        )?;
        let dspark_owner = SequenceGeneration::new(slot, dspark_generation)?;

        // Allocate proposer state and bind DSpark ownership before it can be used.
        let mut proposer_state = match &self.proposer {
            Some(p) => Some(p.alloc_state(self.gpu.as_ref())?),
            None => None,
        };
        if let Some(dstate) = proposer_state
            .as_mut()
            .and_then(|state| state.as_any_mut().downcast_mut::<DflashProposerState>())
        {
            dstate.lifecycle = Some(CaptureDescriptor::bind(
                dspark_owner,
                0,
                0,
                self.dflash_hidden_save_rows,
                dstate.ctx_slot_bytes,
            )?);
        }
        let t_proposer = t_alloc.elapsed();

        // No graph invalidation needed — pool addresses are stable across sequences.

        // Phase 6.1.d critical fix: pre-size disk_last_offloaded_per_layer
        // to the model's attention-layer count. The vector stays empty
        // when HSS isn't engaged (cache_blocks_per_seq is None) — the
        // helper short-circuits before reading from it. Sized here once
        // so the layer-0 offload helper doesn't need to grow a Vec on
        // every sequence's first decode step.
        let num_attn_layers = self.config.num_attention_layers();
        let t_total = t_alloc.elapsed();
        if std::env::var_os("ATLAS_PROFILE_ALLOC_SEQ").is_some() {
            tracing::info!(
                "alloc_seq profile: claim={:?} layers={:?} reset={:?} proposer={:?} seqstate={:?} total={:?}",
                t_claim,
                t_layers.saturating_sub(t_claim),
                t_reset.saturating_sub(t_layers),
                t_proposer.saturating_sub(t_reset),
                t_total.saturating_sub(t_proposer),
                t_total,
            );
        }
        Ok(SequenceState {
            disable_mtp: false,
            eos_ban: crate::traits::EosBan::default(),
            adapter_id: 0,
            adapter_slot: -1,          // default: defer to installed active adapter
            acquired_adapter_slot: -1, // Task #25: no ref held until prefill acquires
            src_lang_id: 0,            // NLLB-only per-request lang (0 = deployment default)
            tgt_lang_id: 0,
            num_beams: 1,
            length_penalty: 1.0,
            early_stopping: false,
            tokens: Vec::new(),
            block_table: Vec::new(),
            seq_len: 0,
            layer_states,
            proposer_state,
            slot_idx: slot,
            ssm_slot: Some(slot_guard),
            marconi_skip_to: 0,
            marconi_exact_snap: None,
            session_hash: 0,
            mtp_capture_gen: 0,
            dspark_owner: Some(dspark_owner),
            chunked_prefill_meta: None,
            cached_prefix_tokens: 0,
            cached_prefix_blocks: 0,
            prefix_ref_tokens: Vec::new(),
            vision_cache_key: Vec::new(),
            vision: Default::default(),
            prefix_lookup_applied: false,
            prefix_lookup_skip: false,
            pc_branch_at: None,
            pc_plant_at: None,
            paused_pass: None,
            finish_leaf: Default::default(),
            kv_valid_tokens: 0,
            last_decode_ckpt_block: 0,
            prompt_len: 0,
            collect_prompt_logprobs: None,
            prompt_logprobs: Vec::new(),
            disk_block_ids: Vec::new(),
            disk_last_offloaded_per_layer: vec![0; num_attn_layers],
            window_held: 0..0,
        })
    }

    pub(super) fn copy_logits_to_host_dispatch(
        &self,
        logits_ptr: DevicePtr,
        dst: &mut [u8],
    ) -> Result<()> {
        // A row a step picked from without computing is computed first.
        self.head_whole_for_read(logits_ptr)?;
        self.gpu.copy_d2h(logits_ptr, dst)
    }

    pub(super) fn logits_ptr_is_fp32_dispatch(&self, logits_ptr: DevicePtr) -> bool {
        self.use_fp32_logits && logits_ptr.0 == self.logits_fp32_buf.0
    }

    pub(super) fn logits_buffer_ptr_dispatch(&self) -> DevicePtr {
        self.buffers.logits()
    }

    pub(super) fn argmax_on_device_dispatch(
        &self,
        logits_ptr: DevicePtr,
        _stream: u64,
    ) -> Result<u32> {
        // A row a step picked from without computing says its argmax.
        if let Some(picked) = self.head_picked(logits_ptr, 1)? {
            return Ok(picked[0]);
        }
        // Use backend's default stream (same as decode) to avoid implicit
        // sync overhead from legacy default stream (handle 0).
        let stream = self.gpu.default_stream();
        // Use first 4 bytes of scratch buffer for the u32 output
        let out_ptr = self.buffers.scratch();
        // Dispatch by buffer dtype: when the logits pointer is the model's
        // FP32 scratch (single-token decode lm_head with use_fp32_logits),
        // run argmax_fp32; otherwise the buffer is BF16 (prefill /
        // batched-decode / non-Gemma-4 paths) and argmax_bf16 applies.
        // The kernel arg layout is identical (ptr, ptr, u32), so dispatch
        // is just a kernel-handle swap.
        let is_fp32 = self.use_fp32_logits && logits_ptr.0 == self.logits_fp32_buf.0;
        let kernel = if is_fp32 {
            self.argmax_logits_kernel
        } else {
            self.argmax_kernel
        };
        ops::argmax_bf16(
            self.gpu.as_ref(),
            kernel,
            logits_ptr,
            out_ptr,
            self.config.vocab_size as u32,
            stream,
        )?;
        // D2H: copy 4 bytes (single u32) instead of vocab_size*2 = 304KB
        let mut buf = [0u8; 4];
        self.gpu.copy_d2h(out_ptr, &mut buf)?;
        let gpu_token = u32::from_le_bytes(buf);

        Ok(gpu_token)
    }
}
