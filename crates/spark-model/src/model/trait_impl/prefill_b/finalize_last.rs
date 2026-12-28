// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 5+6+7+8 — last-chunk finalization:
//!   • final RMS-norm on the last token's hidden state
//!   • LM head → logits buffer
//!   • diagnostic dumps (long-context / Gemma4 paths)
//!   • prefix-cache insert + Marconi snapshot save (with reclaim retry)
//!   • DFlash ctx-len bookkeeping

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::super::types::TransformerModel;
use crate::layers::ops;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Q12 Path B: stream-offset-aware finalize for the kernel-batched
    /// orchestrator. `hidden_stream_offset_tokens` is `b * chunk_len`
    /// where `b` is the stream's index in the batched dispatch.
    /// All other args identical to `prefill_b_finalize_last`.
    pub(in crate::model) fn prefill_b_finalize_last_at(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        kv_cache: &mut PagedKvCache,
        chunk_start: usize,
        chunk_len: usize,
        proc_count: usize,
        hidden_stream_offset_tokens: usize,
        logits_row: usize,
        // The last row's logits, when the caller projected them already
        // (`multi`: every sequence's row of a multi-sequence pass at once).
        logits_in: Option<DevicePtr>,
        stream: u64,
    ) -> Result<DevicePtr> {
        let h = self.config.hidden_size;
        let fp32 = 2usize;
        let hidden = self.buffers.hidden_states();
        let bs = kv_cache.block_size();

        if std::env::var("ATLAS_SSM_SAVE_DUMP").is_ok() {
            self.ssm_pool.debug_state_checksum(
                seq.slot_idx,
                self.gpu.as_ref(),
                stream,
                &format!("final_state@{}", tokens.len()),
            );
            // PER-LAYER KV fingerprint over the WHOLE block table, split at the
            // reused-prefix / recomputed-suffix boundary (`marconi_skip_to`
            // tokens → `/bs` blocks). On cache-OFF, `marconi_skip_to==0` so all
            // blocks are "suffix" (cold recompute). On cache-ON chained,
            // `[0, boundary)` are reused-prefix blocks carried from a prior turn
            // and `[boundary, end)` are recomputed. Compare cold-vs-chained
            // per (layer, region) to localize the first divergent K/V.
            let boundary_idx = seq.marconi_skip_to / bs;
            kv_cache.debug_kv_checksum_per_layer(
                &seq.block_table,
                boundary_idx,
                self.gpu.as_ref(),
                stream,
                &format!("final@{}/skip{}", tokens.len(), seq.marconi_skip_to),
            );
            // Per-LOGICAL-BLOCK fingerprint of a FIXED ABSOLUTE window
            // (logical blocks 250..266 — straddles the 4097/bs=256 restore
            // boundary) for L0 AND L9 so OFF and ON dump the SAME logical
            // positions and a per-position aliasing bug (identical region SUM
            // but wrong block→position mapping) is directly comparable.
            let _ = boundary_idx;
            let lo = 250usize.min(seq.block_table.len());
            let hi = 266usize.min(seq.block_table.len());
            if hi > lo {
                for layer_idx in [0usize, 9usize] {
                    kv_cache.debug_kv_per_block(
                        layer_idx,
                        &seq.block_table[lo..hi],
                        self.gpu.as_ref(),
                        stream,
                        &format!(
                            "abswin@{}/skip{}/lo{}",
                            tokens.len(),
                            seq.marconi_skip_to,
                            lo
                        ),
                    );
                }
            }
            let tail_lo = seq.block_table.len().saturating_sub(3);
            kv_cache.debug_kv_per_block(
                0,
                &seq.block_table[tail_lo..],
                self.gpu.as_ref(),
                stream,
                &format!("tail@{}/lo{}", tokens.len(), tail_lo),
            );
            tracing::warn!(
                "ATLAS_BTBL[final@{}/skip{}] nblk={} bt={:?}",
                tokens.len(),
                seq.marconi_skip_to,
                seq.block_table.len(),
                seq.block_table,
            );
        }

        // ── 6. Final norm on LAST token only ──
        let last_token_offset = hidden_stream_offset_tokens + proc_count - 1;
        let last_hidden = hidden.offset(last_token_offset * h * fp32);
        let normed = self.buffers.norm_output();
        self.final_norm_rows(last_hidden, normed, 1, stream)?;

        // ATLAS_LAYER_H_PREFILL: post-final-norm sum (pairs with the
        // per-layer ATLAS_LAYER_HP lines).
        if std::env::var("ATLAS_LAYER_H_PREFILL").as_deref() == Ok("1") {
            self.gpu.synchronize(stream)?;
            let mut hb = vec![0u8; h * 2];
            if self.gpu.copy_d2h(normed, &mut hb).is_ok() {
                let mut s_ = 0f64;
                for c in hb.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64;
                    if v.is_finite() {
                        s_ += v.abs();
                    }
                }
                tracing::warn!("ATLAS_LAYER_HP FINAL last_sabs={s_:.6} all_sabs={s_:.6}");
            }
        }

        // Diagnostic: post-norm hidden state
        if std::env::var("ATLAS_DIAG_GEMMA4").is_ok_and(|v| v == "1" || v == "true") {
            self.gpu.synchronize(stream)?;
            let (vals, norm) = self.readback_bf16(normed, h.min(16))?;
            tracing::warn!(
                "DIAG post-norm: norm={norm:.4} first2={:.4?}",
                &vals[..2.min(vals.len())]
            );
        }

        // Per-layer divergence dump: final-norm output (input to lm_head).
        if let Ok(dir) = std::env::var("ATLAS_NEMO_DUMP")
            && !dir.is_empty()
        {
            self.gpu.synchronize(stream)?;
            let (vals, _) = self.readback_bf16(normed, h)?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::create_dir_all(&dir).ok();
            std::fs::write(
                std::path::Path::new(&dir).join("atlas_final_norm.bin"),
                &bytes,
            )
            .ok();
        }

        // ── 6b. Marconi exact-hit fixup ──
        // On an exact full-prompt leaf hit the last prompt token was re-run
        // for logits (proc_range Compute{N-1, 1}). For SSM layers that re-run
        // applies the last token's recurrent update a second time on top of
        // the restored state@N → double-advance, corrupting both the logits
        // computed above and the pool state decode will read. Undo it:
        //   (1) re-restore the pristine SSM state@N from the snapshot, and
        //   (2) overwrite `normed` with the snapshot's stashed last-token
        //       post-norm hidden so `lm_head` emits the correct first token.
        //   (3) re-apply its aux state (`exact_direct.rs`).
        // The redundant 1-token forward is otherwise harmless (its KV write
        // duplicates already-cached values).
        if let Some(snap_id) = seq.marconi_exact_snap {
            // When `prefill_b_exact_direct` skipped the 1-token forward pass
            // (`proc_count == 1 && exact_direct() && has_hidden(snap_id)`),
            // neither SSM nor aux state was double-advanced — skip the
            // redundant second 33 MB H2D aux restore and just restore `normed`.
            let skipped_forward = proc_count == 1
                && seq.collect_prompt_logprobs.is_none()
                && crate::model::mtp_carry::exact_direct()
                && self.ssm_snapshots.has_hidden(snap_id);
            if !skipped_forward {
                self.ssm_snapshots.restore(
                    snap_id,
                    seq.slot_idx,
                    &self.ssm_pool,
                    self.gpu.as_ref(),
                    stream,
                )?;
                self.exact_hit_reapply_aux(seq, snap_id, stream)?;
            }
            if self.ssm_snapshots.has_hidden(snap_id) {
                self.ssm_snapshots
                    .restore_hidden(snap_id, normed, self.gpu.as_ref(), stream)?;
            } else {
                // Leaf snapshots always stash the hidden; absence means a
                // non-leaf snapshot was matched at full length. Fail loud
                // rather than silently emit double-advanced logits.
                tracing::warn!(
                    "Marconi exact hit on snapshot {snap_id} without stashed hidden — \
                     first-token logits may be degraded (SSM state restored)"
                );
            }
        }

        // ── 7. LM head on last token → logits ──
        // Co-dispatched streams must each write their OWN logits row, else all
        // streams' first token collapses to one shared buffer (cross-request
        // contamination). Row 0 (single-stream + batched stream 0) keeps the
        // byte-identical `lm_head` GEMV path; rows >0 write to their own offset.
        let logits_ptr = if let Some(ptr) = logits_in {
            ptr
        } else if logits_row == 0 {
            if self.config.model_type == "deepseek_v41" {
                self.lm_head_tp(normed, stream)?;
            } else {
                self.lm_head(normed, stream)?;
            }
            self.decode_logits_ptr()
        } else {
            let v = self.config.vocab_size;
            let dst = self.buffers.logits().offset(logits_row * v * 2);
            self.lm_head_batched(normed, 1, dst, stream)?;
            dst
        };
        if !self.use_fp32_logits {
            // ATLAS_GLM_DET_TRACE: the last prompt position's BF16 logits.
            let (det, row) = (
                crate::det_trace::on_stream(self.gpu.as_ref(), stream),
                (proc_count - 1, 1),
            );
            det.tap("logits", logits_ptr, row, self.config.vocab_size * 2);
        }

        if std::env::var("ATLAS_LAYER_H_PREFILL").as_deref() == Ok("1") {
            self.gpu.synchronize(stream)?;
            let v_sz = self.config.vocab_size;
            let mut lb = vec![0u8; v_sz * 2];
            if self.gpu.copy_d2h(logits_ptr, &mut lb).is_ok() {
                let mut top: Vec<(u32, f32)> = Vec::with_capacity(5);
                for (i, c) in lb.chunks_exact(2).enumerate() {
                    let v = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    if v.is_finite() && (top.len() < 5 || v > top[4].1) {
                        top.push((i as u32, v));
                        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                        top.truncate(5);
                    }
                }
                tracing::warn!("ATLAS_LAYER_HP LOGITS top5={top:?}");
            }
        }

        // Per-layer divergence dump: full logits vector + top-10 token IDs.
        if let Ok(dir) = std::env::var("ATLAS_NEMO_DUMP")
            && !dir.is_empty()
        {
            self.gpu.synchronize(stream)?;
            let n_logits = self.config.vocab_size;
            let mut buf = vec![0u8; n_logits * 2];
            self.gpu.copy_d2h(self.buffers.logits(), &mut buf)?;
            let logit_vals: Vec<f32> = buf
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect();
            let lbytes: Vec<u8> = logit_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::create_dir_all(&dir).ok();
            std::fs::write(std::path::Path::new(&dir).join("atlas_logits.bin"), &lbytes).ok();
            let mut idx: Vec<usize> = (0..logit_vals.len()).collect();
            idx.sort_by(|&a, &b| logit_vals[b].partial_cmp(&logit_vals[a]).unwrap());
            let top: Vec<(usize, f32)> = idx.iter().take(10).map(|&i| (i, logit_vals[i])).collect();
            tracing::info!("ATLAS_NEMO_DUMP: top-10 logits = {top:?}");
        }

        // Diagnostic: logits stats
        if std::env::var("ATLAS_DIAG_GEMMA4").is_ok_and(|v| v == "1" || v == "true") {
            self.gpu.synchronize(stream)?;
            let logits_ptr = self.buffers.logits();
            let n_logits = self.config.vocab_size;
            let mut buf = vec![0u8; n_logits * 2];
            self.gpu.copy_d2h(logits_ptr, &mut buf)?;
            let logit_vals: Vec<f32> = buf
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect();
            let max = logit_vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let min = logit_vals.iter().cloned().fold(f32::INFINITY, f32::min);
            let nan_count = logit_vals.iter().filter(|v| v.is_nan()).count();
            let mut idx: Vec<usize> = (0..logit_vals.len()).collect();
            idx.sort_by(|&a, &b| {
                logit_vals[b]
                    .partial_cmp(&logit_vals[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let top5: Vec<(usize, f32)> = idx.iter().take(5).map(|&i| (i, logit_vals[i])).collect();
            tracing::warn!(
                "DIAG logits[0..{}]: max={max:.4} min={min:.4} nan={nan_count} top5={top5:?}",
                n_logits,
            );
        }

        // ── 8. Insert into prefix cache + Marconi snapshot ──
        //
        // Stale-V cap: only COMPLETE blocks whose K/V was fully written this
        // (or a prior valid) prefill may be cached. `seq.kv_valid_tokens` is
        // the contiguous prefix length with guaranteed-written KV; any trailing
        // complete block past it (e.g. left stale by the `proc_count == 1`
        // last-chunk decode shortcut) is excluded so a future turn never reads
        // donor/zeroed V from it. When the whole prompt's complete blocks are
        // valid we keep the full token range, which keys the leaf snapshot;
        // the insert publishes its complete blocks only, never the partly
        // filled frontier block this sequence goes on to decode into.
        // Otherwise we truncate to the block-aligned valid prefix AND drop the
        // SSM snapshot attach (the snapshot, keyed at full prompt length,
        // would be unreachable through the shortened tree and would only
        // orphan a pool slot).
        let full_blocks = tokens.len() / bs;
        let valid_blocks = seq.kv_valid_tokens / bs;
        // R11 fix 1: the pass grid caps this further, with no leaf snapshot.
        let (cache_blocks, cap_applied, grid_cap) =
            self.grid_cap_blocks(full_blocks.min(valid_blocks), full_blocks, tokens.len(), bs);
        let cache_tokens_len = if cap_applied {
            cache_blocks * bs
        } else {
            tokens.len()
        };
        let cache_tokens = &tokens[..cache_tokens_len];
        let cache_block_table = &seq.block_table[..cache_blocks.min(seq.block_table.len())];
        let cache_disk_block_ids = if seq.disk_block_ids.is_empty() {
            &seq.disk_block_ids[..]
        } else {
            &seq.disk_block_ids[..cache_blocks.min(seq.disk_block_ids.len())]
        };
        if cap_applied && !grid_cap {
            tracing::warn!(
                "Prefix-cache stale-V cap: caching {} of {} complete blocks \
                 (kv_valid_tokens={} < prompt_len={}); trailing blocks had \
                 unwritten K/V and are excluded",
                cache_blocks,
                full_blocks,
                seq.kv_valid_tokens,
                tokens.len(),
            );
        }

        if seq.marconi_exact_snap.is_some() {
            // nothing to save (handled in the exact-hit fixup above)
        } else if self.config.model_type == "deepseek_v41"
            && self.ssm_snapshots.is_enabled()
            && crate::model::mtp_carry::marconi_exact()
            && crate::model::mtp_carry::exact_direct()
            && tokens.len() >= 1024
            && let Some(key) = self.pc_key(seq, tokens).filter(|_| !self.hss_window_slid(seq))
        {
            // Save exact full-prompt leaf snapshot (aux + post-final-norm hidden)
            // into `ssm_snapshots.exact_leaves` so exact replays of ANY length
            // resume in ~10 ms with 0 forward layers. Also insert complete blocks
            // into the radix cache if needed.
            if cache_blocks > 0 {
                let acquired = self.prefix_cache.insert(
                    &key[..cache_tokens_len],
                    cache_block_table,
                    cache_disk_block_ids,
                    bs,
                    seq.cached_prefix_tokens.min(cache_tokens_len),
                    seq.adapter_id,
                );
                super::super::super::block_mgmt::cache_acquires_refs(&acquired, kv_cache);
            }
            let snap_result = match self.ssm_snapshots.save(
                seq.slot_idx,
                seq.session_hash,
                self.seq_ssm_h_is_f16(seq),
                self.seq_ssm_h_is_bf16(seq),
                &self.ssm_pool,
                self.gpu.as_ref(),
                stream,
            ) {
                Ok(Some(id)) => Some(id),
                Ok(None) => {
                    if self.ssm_snapshots.reclaim_from_cache(
                        self.prefix_cache.as_ref(),
                        kv_cache,
                        self.ssm_tier_store.as_deref(),
                        self.gpu.as_ref(),
                    ) {
                        self.ssm_snapshots
                            .save(
                                seq.slot_idx,
                                seq.session_hash,
                                self.seq_ssm_h_is_f16(seq),
                                self.seq_ssm_h_is_bf16(seq),
                                &self.ssm_pool,
                                self.gpu.as_ref(),
                                stream,
                            )
                            .ok()
                            .flatten()
                    } else {
                        None
                    }
                }
                Err(e) => {
                    tracing::warn!("DeepSeek-V4.1 exact leaf save error: {e}");
                    None
                }
            };
            if let Some(snap_id) = snap_result {
                let mut aux = self.ssm_snapshots.take_aux(snap_id);
                self.collect_aux_states_into(seq, stream, &mut aux)?;
                // DeepSeek-V4.1 single-pass in-pass `tail_cut`: synthesize the
                // intermediate checkpoint at `cut` from `aux` already on CPU +
                // one batched 5 MB D2H of the 40 captured `tail_window` rings
                // (eliminates the ~106 ms 2nd pass + 2nd compressed-KV D2H).
                let proc_start = chunk_start + chunk_len - proc_count;
                if let Some(cut) = crate::layers::deepseek_v41::tail::inpass_cut_here()
                    .filter(|&c| !aux.is_empty() && c > proc_start && c < tokens.len())
                    && seq.kv_valid_tokens / bs >= cut / bs
                {
                    let mut win_blobs: Vec<Vec<u8>> = (0..self.layers.len()).map(|_| Vec::new()).collect();
                    crate::layers::aux_d2h::begin_d2h_batch(self.gpu.as_ref(), stream)?;
                    let mut win_ok = true;
                    for (i, layer) in self.layers.iter().enumerate() {
                        if !layer.snapshot_inpass_tail_window_into(
                            &mut win_blobs[i],
                            self.gpu.as_ref(),
                            stream,
                        )? {
                            win_ok = false;
                            break;
                        }
                    }
                    crate::layers::aux_d2h::finish_d2h_batch(self.gpu.as_ref(), stream)?;
                    if win_ok {
                        let cut_snap = match self.ssm_snapshots.save(
                            seq.slot_idx,
                            seq.session_hash,
                            self.seq_ssm_h_is_f16(seq),
                            self.seq_ssm_h_is_bf16(seq),
                            &self.ssm_pool,
                            self.gpu.as_ref(),
                            stream,
                        ) {
                            Ok(Some(id)) => Some(id),
                            Ok(None) => {
                                if self.ssm_snapshots.reclaim_from_cache(
                                    self.prefix_cache.as_ref(),
                                    kv_cache,
                                    self.ssm_tier_store.as_deref(),
                                    self.gpu.as_ref(),
                                ) {
                                    self.ssm_snapshots
                                        .save(
                                            seq.slot_idx,
                                            seq.session_hash,
                                            self.seq_ssm_h_is_f16(seq),
                                            self.seq_ssm_h_is_bf16(seq),
                                            &self.ssm_pool,
                                            self.gpu.as_ref(),
                                            stream,
                                        )
                                        .ok()
                                        .flatten()
                                } else {
                                    None
                                }
                            }
                            Err(_) => None,
                        };
                        if let Some(cut_snap_id) = cut_snap {
                            let mut cut_aux = self.ssm_snapshots.take_aux(cut_snap_id);
                            cut_aux.resize_with(aux.len(), || (0, Vec::new()));
                            let mut synth_ok = true;
                            for (idx, (layer_idx, exact_blob)) in aux.iter().enumerate() {
                                cut_aux[idx].0 = *layer_idx;
                                if let Err(e) = crate::layers::deepseek_v41::layer::slice_aux_to_cut(
                                    exact_blob,
                                    cut,
                                    &win_blobs[*layer_idx as usize],
                                    &mut cut_aux[idx].1,
                                ) {
                                    tracing::warn!("in-pass tail_cut synth layer {layer_idx}: {e:#}");
                                    synth_ok = false;
                                    break;
                                }
                            }
                            if synth_ok {
                                self.ssm_snapshots.set_aux(cut_snap_id, cut_aux);
                                if self.register_intermediate_checkpoint(
                                    tokens,
                                    seq,
                                    kv_cache,
                                    cut,
                                    cut_snap_id,
                                    false,
                                ) {
                                    tracing::info!(
                                        "In-pass DeepSeek-V4.1 tail_cut checkpoint saved at token {} (snapshot_id {}, block {})",
                                        cut,
                                        cut_snap_id,
                                        cut / bs,
                                    );
                                }
                            } else {
                                self.ssm_snapshots.free(cut_snap_id);
                            }
                        }
                    }
                }
                if !aux.is_empty() {
                    self.ssm_snapshots.set_aux(snap_id, aux);
                }
                self.ssm_snapshots
                    .save_hidden(snap_id, normed, self.gpu.as_ref(), stream)?;
                self.ssm_snapshots
                    .register_exact_leaf(key.into_owned(), seq.adapter_id, snap_id);
                tracing::info!(
                    "Saved DeepSeek-V4.1 exact-direct leaf snapshot {} for {} tokens",
                    snap_id,
                    tokens.len(),
                );
            }
        } else if cache_blocks == 0 {
            // Nothing safe to cache (no complete block has fully-written KV).
        } else if cap_applied {
            // Cap forced — never attach the full-length snapshot to a
            // truncated tree (would be unreachable + leak a pool slot).
            if let Some(key) = self.pc_key(seq, cache_tokens)
                && !self.hss_window_slid(seq)
            {
                let acquired = self.prefix_cache.insert(
                    &key,
                    cache_block_table,
                    cache_disk_block_ids,
                    bs,
                    seq.cached_prefix_tokens.min(cache_tokens_len),
                    seq.adapter_id,
                );
                super::super::super::block_mgmt::cache_acquires_refs(&acquired, kv_cache);
            }
        } else if self.ssm_snapshots.is_enabled()
            && !crate::model::mtp_carry::marconi_prefill_only()
        {
            if std::env::var("ATLAS_SSM_SAVE_DUMP").is_ok() {
                self.ssm_pool.debug_state_checksum(
                    seq.slot_idx,
                    self.gpu.as_ref(),
                    stream,
                    &format!("leaf_save@{}", tokens.len()),
                );
            }
            let snap_result = match self.ssm_snapshots.save(
                seq.slot_idx,
                seq.session_hash,
                self.seq_ssm_h_is_f16(seq),
                self.seq_ssm_h_is_bf16(seq),
                &self.ssm_pool,
                self.gpu.as_ref(),
                stream,
            ) {
                Ok(Some(id)) => Some(id),
                Ok(None) => {
                    tracing::debug!("Snapshot pool full, reclaiming...");
                    if self.ssm_snapshots.reclaim_from_cache(
                        self.prefix_cache.as_ref(),
                        kv_cache,
                        self.ssm_tier_store.as_deref(),
                        self.gpu.as_ref(),
                    ) {
                        self.ssm_snapshots
                            .save(
                                seq.slot_idx,
                                seq.session_hash,
                                self.seq_ssm_h_is_f16(seq),
                                self.seq_ssm_h_is_bf16(seq),
                                &self.ssm_pool,
                                self.gpu.as_ref(),
                                stream,
                            )
                            .ok()
                            .flatten()
                    } else {
                        tracing::debug!("Reclaim failed — no evictable snapshots");
                        None
                    }
                }
                Err(e) => {
                    tracing::warn!("SSM snapshot save error: {e}");
                    None
                }
            };
            if let Some(snap_id) = snap_result {
                let key = self
                    .pc_key(seq, tokens)
                    .filter(|_| !self.hss_window_slid(seq));
                if let Some(key) = key {
                    tracing::info!(
                        "Saved SSM snapshot {} for {} tokens ({} blocks) [chunk]",
                        snap_id,
                        tokens.len(),
                        seq.block_table.len(),
                    );
                    // Chunk-boundary aux layer state (PLE history/conv, QSA
                    // indexer keys) rides the snapshot — a restore without it
                    // would serve the previous request's lexical state, so
                    // aux-carrying models decline aux-less slots on restore.
                    let mut aux = self.ssm_snapshots.take_aux(snap_id);
                    // ATLAS_QWEN4EXP_CKPT_AUX_SHARE: the mid-chunk finalize read these.
                    if !super::qwen4exp_ckpt::take_pass_aux(seq.slot_idx, seq.seq_len, &mut aux) {
                        self.collect_aux_states_into(seq, stream, &mut aux)?;
                    }
                    if !aux.is_empty() {
                        self.ssm_snapshots.set_aux(snap_id, aux);
                    }
                    // Stash the last-token post-norm hidden so a future exact
                    // full-prompt hit can emit the first token's logits without
                    // re-running the last token through the SSM layers. `normed`
                    // still holds the post-final-norm last-token hidden here
                    // (lm_head reads it without mutating).
                    self.ssm_snapshots
                        .save_hidden(snap_id, normed, self.gpu.as_ref(), stream)?;
                    let (displaced, acquired) = self.prefix_cache.insert_with_snapshot(
                        &key,
                        &seq.block_table,
                        &seq.disk_block_ids,
                        bs,
                        snap_id,
                        seq.session_hash,
                        seq.cached_prefix_tokens,
                        seq.adapter_id,
                    );
                    super::super::super::block_mgmt::cache_acquires_refs(&acquired, kv_cache);
                    if let Some(old) = displaced {
                        self.ssm_snapshots.free(old);
                    }
                    // ATLAS_DFLASH_WARM_CTX=restore (Enntity/atlas
                    // 5573f4d5): the drafter rows up to the prompt leaf.
                    self.dflash_warm_save(seq, &key, stream)?;
                } else {
                    // A placeholder the content key does not cover (an
                    // image-tainted snapshot under a colliding key), or HSS
                    // slid (`block_table` no longer parallels the token
                    // stream, see `hss_window_slid`): either way we decline
                    // the radix insert, and the snapshot is only reachable
                    // through those nodes — so free it rather than leak a
                    // pool slot.
                    self.ssm_snapshots.free(snap_id);
                }
            } else if let Some(key) = self.pc_key(seq, tokens)
                && !self.hss_window_slid(seq)
            {
                let acquired = self.prefix_cache.insert(
                    &key,
                    &seq.block_table,
                    &seq.disk_block_ids,
                    bs,
                    seq.cached_prefix_tokens,
                    seq.adapter_id,
                );
                super::super::super::block_mgmt::cache_acquires_refs(&acquired, kv_cache);
            }
        } else if let Some(key) = self.pc_key(seq, tokens)
            && !self.hss_window_slid(seq)
        {
            let acquired = self.prefix_cache.insert(
                &key,
                &seq.block_table,
                &seq.disk_block_ids,
                bs,
                seq.cached_prefix_tokens,
                seq.adapter_id,
            );
            super::super::super::block_mgmt::cache_acquires_refs(&acquired, kv_cache);
        }

        // DFlash: advance ctx_len after the LAST chunk of chunked prefill.
        self.update_dflash_ctx_len_after_prefill(seq, chunk_start, chunk_len)?;

        Ok(logits_ptr)
    }
}

#[path = "finalize_last/wrapper.rs"]
mod wrapper;
