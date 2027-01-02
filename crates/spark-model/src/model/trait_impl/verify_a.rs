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
use super::super::ssm_batched_copy::{StateCopy, run_ssm_state_copies};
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

#[path = "verify_a_decode_snapshot.rs"]
mod decode_snapshot;

impl TransformerModel {
    pub(super) fn decode_verify_dispatch(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<Vec<u32>> {
        let k = tokens.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        if k == 1 {
            let logits = self.decode(tokens[0], seq, stream)?;
            let tok = self.argmax_on_device(logits, stream)?;
            return Ok(vec![tok]);
        }

        // GEMM-batched verification: process all K tokens per-layer,
        // using GEMM for weight-heavy projections to amortize bandwidth.
        let stream = self.gpu.default_stream();
        let h = self.config.hidden_size;
        let bf16 = 2usize;
        let fp32 = 2usize;

        let hidden = self.buffers.hidden_states(); // [K, H]
        let residual = self.buffers.residual(); // [K, H]

        let mut kv_cache = self.kv_cache.lock();

        // Every position's block before any layer runs: a refusal must leave
        // the sequence as it was, and the layers ahead of the first attention
        // one advance their state.
        let bs = kv_cache.block_size();
        for t in 0..k {
            self.reserve_decode_blocks(seq, (seq.seq_len + t) / bs, &mut kv_cache, stream)?;
        }

        // ── Embed all K tokens into hidden[K, H] ──
        for (t, &token) in tokens.iter().enumerate() {
            let h_t = hidden.offset(t * h * fp32);
            self.embed(token, h_t, stream)?;
        }

        // ── Per-layer processing ──
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_type = self.config.layer_type(i);

            if layer_type == atlas_core::config::LayerType::FullAttention
                && !layer.decode_batched_is_native()
            {
                // Attention layers: sequential per-token (need per-token metadata)
                for t in 0..k {
                    let pos = seq.seq_len + t;

                    // Upload per-token attention metadata
                    let meta_base = self.buffers.scratch().offset(32768);
                    let max_blocks = seq.block_table.len() as u32;
                    let pos_val = pos as u32;
                    self.gpu
                        .copy_h2d_async(&pos_val.to_le_bytes(), meta_base, stream)?;
                    let block_idx = seq
                        .physical_block_for(pos / bs)
                        .unwrap_or(self.dummy_kv_block);
                    let global_slot = (block_idx as i64) * (bs as i64) + ((pos % bs) as i64);
                    self.gpu.copy_h2d_async(
                        &global_slot.to_le_bytes(),
                        meta_base.offset(8),
                        stream,
                    )?;
                    let actual_seq_len = (pos + 1) as i32;
                    self.gpu.copy_h2d_async(
                        &actual_seq_len.to_le_bytes(),
                        meta_base.offset(16),
                        stream,
                    )?;
                    let bt_i32: Vec<i32> = seq.block_table.iter().map(|&b| b as i32).collect();
                    // SAFETY: the length is derived from the source itself —
                    // `bt_i32.len() * 4 == size_of_val(&bt_i32[..])` — and
                    // `bt_i32` is a fresh `collect()` on the line above, so
                    // all `len` elements are initialised and nothing past
                    // `len` (the `Vec`'s spare capacity) is read. `i32` is
                    // POD, and `bt_i32` outlives the H2D enqueue below.
                    let bt_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(bt_i32.as_ptr() as *const u8, bt_i32.len() * 4)
                    };
                    self.gpu
                        .copy_h2d_async(bt_bytes, meta_base.offset(256), stream)?;

                    // Request-scoped LoRA routing (eager per-token verify). One
                    // sequence → one adapter for all K tokens; 1-elem buffer at
                    // the free +128 gap (layout slot@+8/seq_len@+16/bt@+256).
                    // Eager path, so no capture concern. `DevicePtr(0)` (no
                    // pool) → installed-pair fallback.
                    let seq_slot = self.upload_seq_slot_uniform(
                        seq.adapter_slot,
                        1,
                        meta_base.offset(128),
                        stream,
                    )?;

                    let attn_metadata = AttnMetadataDev {
                        positions: meta_base,
                        positions_h: meta_base,
                        positions_w: meta_base,
                        slot: meta_base.offset(8),
                        seq_len: meta_base.offset(16),
                        block_table: meta_base.offset(256),
                        max_blocks_per_seq: max_blocks,
                        num_seqs: 1,
                        seq_slot,
                        moe_row_adapter: spark_runtime::gpu::DevicePtr::NULL,
                    };

                    let ctx = ForwardContext {
                        ssm_batch: None,
                        buffers: &self.buffers,
                        gpu: self.gpu.as_ref(),
                        config: &self.config,
                        dispatch: &self.dispatch,
                        derived: &self.derived,
                        levers: &self.levers,
                        stats: &self.stats,
                        attn_metadata: Some(attn_metadata),
                        profile: false,
                        comm: self.comm_ref(),
                        graph_capture: false,
                        gdn_exact_replay: false,
                        token_ids: None,
                        host_token_ids: Some(&tokens[t..t + 1]),
                        routed_lora_layers: None, // #30: verify decode; no prefill route.
                        midchunk_capture: None,
                        moe_lora_route: self.decode_moe_route(), // route-aware: base(Skip) decodes; adapter refuses
                    };

                    let h_t = hidden.offset(t * h * fp32);
                    let r_t = residual.offset(t * h * fp32);
                    layer.decode(
                        h_t,
                        r_t,
                        seq.layer_states[i].as_mut(),
                        &mut kv_cache,
                        pos,
                        &mut seq.block_table,
                        &mut seq.disk_block_ids,
                        &mut seq.disk_last_offloaded_per_layer,
                        &ctx,
                        stream,
                    )?;
                }
            } else {
                // SSM layers: GEMM-batched via decode_batched override
                let ctx = ForwardContext {
                    ssm_batch: None,
                    buffers: &self.buffers,
                    gpu: self.gpu.as_ref(),
                    config: &self.config,
                    dispatch: &self.dispatch,
                    derived: &self.derived,
                    levers: &self.levers,
                    stats: &self.stats,
                    attn_metadata: None,
                    profile: false,
                    comm: self.comm_ref(),
                    graph_capture: false,
                    gdn_exact_replay: false,
                    token_ids: None,
                    // The K-token window `decode_batched` scans. Eager path, so
                    // PLE may do its own host hash — but it still needs the ids,
                    // and reading them back from the device is what this avoids.
                    host_token_ids: Some(&tokens[..k]),
                    routed_lora_layers: None, // #30: verify decode; no prefill route.
                    midchunk_capture: None,
                    moe_lora_route: self.decode_moe_route(), // route-aware: base(Skip) decodes; adapter refuses
                };

                layer.decode_batched(
                    hidden,
                    residual,
                    k,
                    seq.layer_states[i].as_mut(),
                    &mut kv_cache,
                    seq.seq_len,
                    &mut seq.block_table,
                    &mut seq.disk_block_ids,
                    &mut seq.disk_last_offloaded_per_layer,
                    &ctx,
                    stream,
                )?;
            }
        }

        // ── Final norm for K tokens ──
        let normed = self.buffers.norm_output();
        self.final_norm_rows(hidden, normed, k as u32, stream)?;

        // ── LM head for K tokens → logits[K, vocab] ──
        // In a share a rank where the ranks hold the head so (`head_shares`):
        // serial decode's bytes, and a quarter of the head to read.
        // Or, where the ranks pick (`head_pick`), each row's argmax alone.
        let picked = self.head_picks_in_shares(normed, k, stream)?;
        if picked.is_none() && !self.head_rows_in_shares(normed, k, stream)? {
            self.lm_head_batched(normed, k as u32, self.buffers.logits(), stream)?;
        }

        // ── Argmax per token ──
        let vocab = self.config.vocab_size;
        let mut results = Vec::with_capacity(k);
        for t in (0..k).filter(|_| picked.is_none()) {
            let logits_t = self.buffers.logits().offset(t * vocab * bf16);
            let out_ptr = self.buffers.scratch().offset(t * 4);
            ops::argmax_bf16(
                self.gpu.as_ref(),
                self.argmax_kernel,
                logits_t,
                out_ptr,
                vocab as u32,
                stream,
            )?;
        }
        // D2H: copy all K argmax results at once
        let mut buf = vec![0u8; k * 4];
        self.gpu
            .copy_d2h(picked.unwrap_or(self.buffers.scratch()), &mut buf)?;
        for t in 0..k {
            let tok =
                u32::from_le_bytes([buf[t * 4], buf[t * 4 + 1], buf[t * 4 + 2], buf[t * 4 + 3]]);
            results.push(tok);
        }

        // Push ALL tokens and advance seq_len by K. See `decode_verify_graphed`
        // for rationale — the prior `seq_len += k-1 / skip tokens[0]` semantic
        // had an off-by-one that misaligned positions across iterations and
        // broke 80B-nvfp4-mtp fib on the argmax-edge final token.
        for &token in tokens {
            seq.tokens.push(token);
        }
        seq.seq_len += k;

        Ok(results)
    }

    pub(super) fn checkpoint_ssm_states_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        use crate::layer::SsmLayerState;

        // Every verify defers its commit: the live state is its own
        // checkpoint until the verdict commits (`ssm_pool::defer_only`).
        if self.ssm_pool.defer_only() {
            return Ok(());
        }

        let stream = self.gpu.default_stream();
        let mut h_plan = Vec::with_capacity(self.ssm_pool.num_ssm_layers);
        let mut conv_plan = Vec::with_capacity(self.ssm_pool.num_ssm_layers);
        for (i, layer_state) in seq.layer_states.iter_mut().enumerate() {
            if self.config.layer_type(i) == atlas_core::config::LayerType::LinearAttention {
                let ssm = layer_state
                    .as_any_mut()
                    .downcast_mut::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;

                // Determine sizes from config
                // STORAGE width of pool h regions (SSOT: ssm_pool /
                // ssm_reserve::ssm_h_stored_bytes) — FP32 today; halves
                // under the stage-3 f16-sized pool so these copies can
                // never overrun a narrow slot.
                let h_bytes = self.ssm_pool.h_stored_bytes;
                // Mamba-2 vs GDN: SSOT is config.ssm_conv_state_bytes(). The GDN
                // nk*kd*2+nv*vd formula is 0 on Nemotron-H (no linear_* heads),
                // which made MTP reject a no-op copy and leave live SSM state on
                // the rejected draft.
                let conv_bytes = self.config.ssm_conv_state_bytes();

                // Lazy alloc checkpoint buffers
                if ssm.h_state_checkpoint.is_none() {
                    ssm.h_state_checkpoint = Some(self.gpu.alloc(h_bytes)?);
                }
                if ssm.conv_state_checkpoint.is_none() {
                    ssm.conv_state_checkpoint = Some(self.gpu.alloc(conv_bytes)?);
                }

                // D2D copy: state → checkpoint
                h_plan.push(StateCopy {
                    src: ssm.h_state,
                    dst: ssm.h_state_checkpoint.unwrap(),
                    bytes: h_bytes,
                });
                conv_plan.push(StateCopy {
                    src: ssm.conv_state,
                    dst: ssm.conv_state_checkpoint.unwrap(),
                    bytes: conv_bytes,
                });
            }
        }
        run_ssm_state_copies(self.gpu.as_ref(), &h_plan, &conv_plan, stream)?;
        self.gpu.synchronize(stream)?;
        Ok(())
    }

    pub(super) fn rollback_ssm_states_dispatch(
        &self,
        seq: &mut SequenceState,
        num_accepted: usize,
    ) -> Result<()> {
        use crate::layer::SsmLayerState;

        // KDA records: the verify left h_state untouched. Fold the accepted
        // rows in, or on a full reject restore conv alone from its checkpoint.
        if self.ssm_pool.kda_record_row_bytes != 0 {
            let stream = self.gpu.default_stream();
            if num_accepted > 0 {
                return self.commit_kda_records(seq, 0..num_accepted, true, stream);
            }
            let conv_bytes = self.config.ssm_conv_state_bytes();
            let mut conv_plan = Vec::new();
            for (i, layer_state) in seq.layer_states.iter_mut().enumerate() {
                if self.config.layer_type(i) != atlas_core::config::LayerType::LinearAttention {
                    continue;
                }
                let ssm = layer_state
                    .as_any_mut()
                    .downcast_mut::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;
                if let Some(ckpt) = ssm.conv_state_checkpoint {
                    conv_plan.push(StateCopy {
                        src: ckpt,
                        dst: ssm.conv_state,
                        bytes: conv_bytes,
                    });
                }
            }
            return run_ssm_state_copies(self.gpu.as_ref(), &[], &conv_plan, stream);
        }

        // PRE-VALIDATION PASS — no GPU work is enqueued until every SSM layer
        // is known to be restorable. Bailing part-way through the copy loop
        // below would leave the first N layers rewound and the rest advanced
        // past the accepted boundary: a MIXED state, which is strictly worse
        // than the uniform corruption it is meant to prevent and much harder
        // to reason about. Validate first, then copy unconditionally.
        if num_accepted > 0 {
            for (i, layer_state) in seq.layer_states.iter().enumerate() {
                if self.config.layer_type(i) != atlas_core::config::LayerType::LinearAttention {
                    continue;
                }
                let ssm = layer_state
                    .as_any()
                    .downcast_ref::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;
                // Deferred-commit layers keep h_state at H0 (no intermediates).
                if !ssm.gdn_commit_pending && num_accepted > ssm.h_state_intermediates.len() {
                    anyhow::bail!(
                        "rollback_ssm_states: cannot restore SSM to N={num_accepted} \
                         (layer {i}): only {} per-token intermediate(s) available. \
                         With no intermediates this is the self-speculative / ngram \
                         path — use --speculative (MTP) or --num-drafts 1 for SSM \
                         models. With too few, the MTP h-intermediate pool \
                         (num_drafts per slot, tiered — K-1 snapshots for a \
                         K-row verify) is smaller than this rollback target. \
                         No rollback copies were enqueued.",
                        ssm.h_state_intermediates.len(),
                    );
                }
            }
        }

        let stream = self.gpu.default_stream();
        let mut h_plan = Vec::with_capacity(self.ssm_pool.num_ssm_layers);
        let mut conv_plan = Vec::with_capacity(self.ssm_pool.num_ssm_layers);
        // ATLAS_QWEN4EXP_EXACT_DEFER: h and conv replayed from H0, one launch.
        let mut exact_layers = Vec::new();
        let exact = self.gdn_pending_is_exact();
        for (i, layer_state) in seq.layer_states.iter_mut().enumerate() {
            if self.config.layer_type(i) == atlas_core::config::LayerType::LinearAttention {
                let ssm = layer_state
                    .as_any_mut()
                    .downcast_mut::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;
                if exact && ssm.gdn_commit_pending && num_accepted > 0 {
                    ssm.gdn_commit_pending = false;
                    exact_layers.push(self.gdn_exact_commit_entry(i, ssm));
                    continue;
                }

                // Pool h STORAGE width (SSOT: ssm_reserve::ssm_h_stored_bytes).
                let h_bytes = self.ssm_pool.h_stored_bytes;
                // Mamba-2 vs GDN: SSOT is config.ssm_conv_state_bytes(). The GDN
                // nk*kd*2+nv*vd formula is 0 on Nemotron-H (no linear_* heads),
                // which made MTP reject a no-op copy and leave live SSM state on
                // the rejected draft.
                let conv_bytes = self.config.ssm_conv_state_bytes();

                if num_accepted == 0 {
                    // A deferred verify left the state as it was; any other
                    // needs the checkpoint `defer_only` pools do not hold.
                    anyhow::ensure!(
                        ssm.gdn_commit_pending || ssm.h_state_checkpoint.is_some(),
                        "rollback_ssm_states: full reject of a stored verify at layer {i} \
                         with no checkpoint (deferred-commit pools; ATLAS_VERIFY_POOL_STORE=1 \
                         allocates them)"
                    );
                    ssm.gdn_commit_pending = false;
                    // Restore to pre-verification checkpoint
                    if let Some(ckpt) = ssm.h_state_checkpoint {
                        h_plan.push(StateCopy {
                            src: ckpt,
                            dst: ssm.h_state,
                            bytes: h_bytes,
                        });
                    }
                    if let Some(ckpt) = ssm.conv_state_checkpoint {
                        conv_plan.push(StateCopy {
                            src: ckpt,
                            dst: ssm.conv_state,
                            bytes: conv_bytes,
                        });
                    }
                } else if ssm.gdn_commit_pending || num_accepted <= ssm.h_state_intermediates.len()
                {
                    // Deferred-commit layers replay the prefix from the
                    // `_defer`-untouched H0; others index the intermediate.
                    let idx = num_accepted - 1;
                    if ssm.gdn_commit_pending {
                        ssm.gdn_commit_pending = false;
                        self.commit_gdn_deferred(i, ssm, num_accepted, stream)?;
                    } else {
                        h_plan.push(StateCopy {
                            src: ssm.h_state_intermediates[idx],
                            dst: ssm.h_state,
                            bytes: h_bytes,
                        });
                    }
                    conv_plan.push(StateCopy {
                        src: ssm.conv_state_intermediates[idx],
                        dst: ssm.conv_state,
                        bytes: conv_bytes,
                    });
                } else {
                    // Unreachable: the pre-validation pass above already
                    // bailed for every `num_accepted > intermediates.len()`,
                    // and `num_accepted == 0` took the first branch. Kept as
                    // a hard error rather than a silent fallthrough — the
                    // original code returned Ok(()) here, leaving h_state and
                    // conv_state ADVANCED past the last accepted token with
                    // no error and no log line, which corrupts every
                    // subsequent decode and surfaces much later as gibberish.
                    unreachable!(
                        "rollback_ssm_states: layer {i} passed pre-validation but \
                         num_accepted={num_accepted} exceeds {} intermediates",
                        ssm.h_state_intermediates.len(),
                    );
                }
                // `num_accepted == num_tokens` (full accept) never reaches
                // here: callers guard it (`seq.seq_len > expected_seq_len`),
                // and it would otherwise be swallowed by the branch above.
            }
        }
        // Enqueued only after every layer validated AND planned — the
        // pre-validation pass above already guarantees no bail can happen
        // here, and building the plan first makes that structural rather
        // than argued: a partially-rewound MIXED state is unrepresentable.
        let h_bf16 = self.seq_ssm_h_is_bf16(seq);
        if !exact_layers.is_empty() {
            self.commit_gdn_exact(&exact_layers, num_accepted, h_bf16, stream)?;
        }
        run_ssm_state_copies(self.gpu.as_ref(), &h_plan, &conv_plan, stream)?;
        // No synchronize needed: rollback copies and subsequent operations
        // are on the same CUDA stream, so ordering is guaranteed.
        Ok(())
    }
}
