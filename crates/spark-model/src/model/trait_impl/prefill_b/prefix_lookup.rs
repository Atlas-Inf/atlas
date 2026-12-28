// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 2: prefix-cache lookup + EP-sync of matched count + Marconi
//! SSM snapshot restore. Returns (kv_write_start, marconi_skip).

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use anyhow::Result;
use spark_runtime::kv_cache::PagedKvCache;
use spark_runtime::prefix_cache::PrefixMatch;

use super::super::super::prefix_share::{adopt_prefix_match, cap_prefix_match};
use super::super::super::types::TransformerModel;
use crate::traits::{PrefillSlice, SequenceState};

impl TransformerModel {
    pub(in crate::model) fn prefill_b_prefix_lookup(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        total: usize,
        kv_cache: &mut PagedKvCache,
        stream: u64,
        reserved_match: Option<PrefixMatch>,
    ) -> Result<(usize, bool)> {
        let bs = kv_cache.block_size();
        // Retry re-entry (scheduler preempt-and-retry on KV exhaustion): chunk 0
        // already acquired this sequence's prefix — it `inc_ref`d each matched
        // block and pushed it onto `block_table` BEFORE the allocation that
        // failed. Re-running would push those blocks a second time and take a
        // second radix ref that nothing releases. Replay the original decision.
        if chunk_start == 0 && seq.prefix_lookup_applied {
            tracing::debug!(
                "prefix lookup re-entered at chunk 0 (retry): replaying \
                 skip_to={} skip={} without re-acquiring the cached prefix",
                seq.marconi_skip_to,
                seq.prefix_lookup_skip,
            );
            return Ok((seq.marconi_skip_to, seq.prefix_lookup_skip));
        }
        if chunk_start == 0 {
            // Prompt-logprob collection needs a live hidden row for EVERY
            // position — a cache/Marconi skip would leave gaps. Force the
            // full-recompute path (documented perf cost, scoring calls only).
            let reserved = reserved_match.is_some();
            // ATLAS_GLM_DET_TRACE=1 traces every request as a full recompute.
            let det_recompute = crate::det_trace::begin_request(seq.slot_idx);
            // The radix sees the vision-keyed prompt (`vision_cache`); a
            // placeholder the key does not cover keeps the prompt uncached.
            let key = self.pc_key(seq, tokens);
            let key_tokens: &[u32] = key.as_deref().unwrap_or(tokens);
            let ep_active = self.multi_rank_protocol_active();
            // DeepSeek-V4.1 exact full-prompt direct hit: any prompt length
            // (block-aligned or not) resumes directly from its saved aux +
            // stashed post-final-norm hidden with 0 forward layers (~10 ms).
            // NOTE: On EP/TP>1, `ep_min_u32` MUST run unconditionally on all
            // ranks whenever the feature flags match — never gate the collective
            // on rank-0-only state such as `seq.collect_prompt_logprobs` (workers
            // leave it `None`, which would shift every subsequent `ep_min_u32`
            // off by one and corrupt `reserve_prefill_blocks`).
            if self.config.model_type == "deepseek_v41"
                && !reserved
                && self.ssm_snapshots.is_enabled()
                && crate::model::mtp_carry::marconi_exact()
                && crate::model::mtp_carry::exact_direct()
            {
                let local_snap = if key.is_some()
                    && seq.collect_prompt_logprobs.is_none()
                    && !det_recompute
                {
                    self.ssm_snapshots
                        .lookup_exact_leaf(key_tokens, seq.adapter_id)
                } else {
                    None
                };
                let agreed = if ep_active {
                    self.ep_min_u32(u32::from(local_snap.is_some()))? == 1
                } else {
                    local_snap.is_some()
                };
                if agreed && let Some(snap_id) = local_snap {
                    if let Some(res) = self
                        .ssm_snapshots
                        .with_aux(snap_id, |aux| self.apply_aux_states(seq, aux, stream))
                    {
                        res?;
                    }
                    seq.prompt_len = total;
                    seq.prefix_ref_tokens.clear();
                    seq.cached_prefix_tokens = 0;
                    seq.cached_prefix_blocks = 0;
                    seq.marconi_exact_snap = Some(snap_id);
                    seq.marconi_skip_to = total;
                    seq.prefix_lookup_skip = true;
                    seq.prefix_lookup_applied = true;
                    tracing::info!(
                        "DeepSeek-V4.1 exact-direct leaf hit: {total} tokens (snapshot {snap_id})"
                    );
                    return Ok((total, true));
                }
            }
            let mut prefix_match = if key.is_none()
                || seq.collect_prompt_logprobs.is_some()
                || self.mla_prefill_needs_full_recompute()
                || (det_recompute && !reserved)
            {
                PrefixMatch::empty()
            } else if let Some(prefix_match) = reserved_match {
                prefix_match
            } else {
                // NVMe spill tier: page the on-disk continuation back in so
                // the resident-only lookup below sees it (no-op when off).
                self.nvme_restore_prefix(key_tokens, seq, kv_cache, stream);
                self.prefix_cache.lookup_whole_blocks(
                    key_tokens,
                    bs,
                    seq.session_hash,
                    seq.adapter_id,
                )
            };
            // F83 (2026-04-30): on EP>1, head and worker have
            // independent local prefix caches whose match counts can
            // diverge (eviction order differences, async insert
            // timing). If we proceed with different `matched` per
            // rank, the chunked prefill computes different proc_count
            // values → MoE allreduce sizes mismatch → collective
            // deadlock. Sync via 2 rooted broadcasts (one per rank,
            // accumulating min): both ranks agree on the min match.
            // If `matched_min < local_matched`, release the extra
            // matched blocks (the lookup inc_ref'd them — undo so
            // they're not leaked) and re-walk for the agreed count.
            // F83 (2026-04-30): UNCONDITIONAL on EP-active, even if
            // local matched_tokens == 0. Both ranks must call
            // ep_min_u32 so the rooted broadcasts on each rank find a
            // matching receiver. Earlier (fix53) the call was gated by
            // `matched_tokens > 0`, which deadlocked when head matched
            // but worker didn't: head broadcast had no receiver.
            // Calling unconditionally on EP active fixes that — when
            // either side has matched=0 the agreed value is 0 and we
            // simply fall through to the no-cache path on both sides.
            // EP *or* pure TP: any multi-rank world must agree on `matched`
            // (rank-local prefix caches can diverge in either topology).
            if ep_active && !reserved {
                let local = prefix_match.matched_tokens as u32;
                let agreed = self.ep_min_u32(local)? as usize;
                if agreed < prefix_match.matched_tokens {
                    prefix_match = cap_prefix_match(
                        self.prefix_cache.as_ref(),
                        key_tokens,
                        bs,
                        seq.session_hash,
                        seq.adapter_id,
                        prefix_match,
                        agreed,
                    );
                    tracing::info!(
                        "F83 EP-cache-sync: local_matched={local} agreed_matched={agreed} \
                         (cap to min across ranks)"
                    );
                } else if local > 0 || agreed > 0 {
                    tracing::debug!(
                        "F83 EP-cache-sync: local_matched={local} agreed_matched={agreed} (no cap)"
                    );
                }
            }
            // An aux-state model's exact replay of a block-aligned prompt would
            // anchor on the leaf at its end, which is declined as an exact hit:
            // look up one block short so the tail checkpoint anchors it.
            if self.config.aux_prefix_state()
                && !reserved
                && let Some(cap) = super::pc_policy::exact_replay_cap(
                    prefix_match.matched_tokens,
                    total,
                    bs,
                    crate::model::mtp_carry::marconi_exact(),
                )
            {
                prefix_match = cap_prefix_match(
                    self.prefix_cache.as_ref(),
                    key_tokens,
                    bs,
                    seq.session_hash,
                    seq.adapter_id,
                    prefix_match,
                    cap,
                );
            }
            let mut matched = prefix_match.matched_tokens;
            // Stash the matched prefix so `free_sequence` can release the radix
            // refs the lookup just bumped even if this prefill fails to allocate
            // its suffix before `seq.tokens` is populated (else those nodes leak
            // and the block pool progressively wedges). Cleared on the no-match
            // path so a later cache-less turn on the same seq doesn't over-release.
            if matched > 0 {
                seq.prefix_ref_tokens = key_tokens[..matched].to_vec();
            } else {
                seq.prefix_ref_tokens.clear();
            }
            seq.prompt_len = total;
            adopt_prefix_match(seq, &prefix_match, kv_cache)?;
            // Issue #31: the prefix cache stores per-layer K/V on disk for every
            // matched block (that's the radix-tree invariant — blocks with a
            // non-MAX `disk_block_id` are fully offloaded across every attention
            // layer). Advance every layer's offload cursor to match the new
            // `disk_block_ids.len()` so the slide-before-alloc loop in
            // `block_mgmt::ensure_blocks_through_prefill` doesn't bail later
            // when it discovers `disk_last_offloaded[L] < window_start`. Without
            // this, gbanyan's repro (long prompt + prefix-caching + HSS) tripped
            // `offload_layer_kv` on the first attn layer with `attn_layer_idx=0,
            // logical_pos=0, window_start>0` because the cached blocks pushed
            // `disk_block_ids` and `block_table` forward without notifying the
            // layer cursors.
            let new_total = seq.disk_block_ids.len() as u32;
            for cursor in seq.disk_last_offloaded_per_layer.iter_mut() {
                if *cursor < new_total {
                    *cursor = new_total;
                }
            }
            // Marconi: restore SSM snapshot if available.
            // With intermediate checkpoints, ssm_snapshot_tokens may be less than
            // matched_tokens. We skip SSM computation only up to ssm_snapshot_tokens
            // and recompute SSM for tokens between the checkpoint and
            // matched_tokens. KV for that replay window is NOT rewritten — the
            // layer_kv_write_start floor (forward_layers.rs) skips writes below
            // cached_prefix_tokens, so the shared prefix-cache blocks keep the
            // original values (a non-bit-equal rewrite would poison them).
            // Phase 1b spill-tier fault-in: fold a resident hit with a
            // faulted-back spilled anchor; see `ssm_fault_in::eff_ssm_snapshot`.
            let (eff_snapshot, eff_snapshot_tokens) =
                self.eff_ssm_snapshot(&prefix_match, seq.session_hash, stream);
            // Multi-rank + ATLAS_GLM_PC_EVICT/BRANCH: every rank restores at
            // one agreed depth or none does (`pc_policy`). Otherwise unchanged.
            let (eff_snapshot, eff_snapshot_tokens, eff_is_tail) = self.pc_agree_restore(
                key_tokens,
                seq,
                &prefix_match,
                matched,
                total,
                (eff_snapshot, eff_snapshot_tokens),
            )?;

            // Native MTP: every rank agrees the predictor prefix exists before
            // any rank restores target state (`native_mtp_prefix`).
            let native_ready = !self.native_glm_mtp || {
                let depth = eff_snapshot
                    .filter(|&id| {
                        self.marconi_restorable(
                            id,
                            eff_snapshot_tokens,
                            eff_is_tail,
                            matched,
                            total,
                            seq,
                        )
                    })
                    .map_or(0, |_| eff_snapshot_tokens);
                self.restore_native_mtp_prefix(tokens, seq, depth, stream)?
            };

            let mut skip = if let Some(snap_id) = eff_snapshot {
                let snap_tok = eff_snapshot_tokens;
                // Exact full-prompt hit on a hiddenless snapshot (finish
                // leaves never stash a hidden): the exact-snap fixup cannot
                // produce the first token's logits, so fall through to the
                // no-snapshot full-recompute path. Only affects identical
                // retried prompts; multi-turn warm hits have matched < total.
                // The bypass must be decided HERE, not after the restore below.
                // It used to be checked ~80 lines further down, where it set
                // `skip = false` to force a full recompute — but by then
                // `restore()` had ALREADY overwritten the SSM pool with the
                // snapshot state, so the "full recompute" ran on top of a
                // restored (non-zero) starting state and the flag did the
                // opposite of what it documents (measured: 2/10 -> 5/10
                // distinct warm completions with the old position).
                //
                // BYPASS IS THE DEFAULT. The exact-full-prompt shortcut is UNSOUND BY
                // CONSTRUCTION, not merely buggy: computing the last token needs
                // SSM state@(N-1), the snapshot holds state@N, and the recurrence
                // is not invertible, so state@(N-1) cannot be recovered. The path
                // therefore re-runs token N-1 from state@N (a deliberate
                // "double-advance"), patches the SSM state back afterwards — and
                // leaves the KV it wrote for position N-1 CORRUPTED, in a block
                // SHARED with the prefix cache. `ctx.gdn_exact_replay`'s own doc
                // in layer.rs describes this same poisoning for the GDN path.
                // `ATLAS_MARCONI_EXACT=1` re-enables it for A/B.
                // Session gate applies ONLY to TAIL snapshots (their state
                // bleeds past the exact prefix). Exact / is_tail_sibling
                // snapshots are content-addressed by the verified token prefix
                // and safe cross-session — matching the KV radix. Gating them on
                // the (unstable) session_hash is what rejected every valid warm-
                // turn anchor and forced recompute-all. See lookup_tiered.
                // Below `marconi_min_tokens()` the snapshot restore costs more in lost
                // drafter acceptance than the skipped prefill saves — see the helper.
                // Aux-carrying models (PLE/QSA) decline aux-less slots —
                // e.g. mid-chunk tail captures — rather than restore a
                // stale lexical state. See prefill_a. The whole gate is
                // `pc_policy::marconi_restorable`.
                if native_ready
                    && self.marconi_restorable(snap_id, snap_tok, eff_is_tail, matched, total, seq)
                    // R11 fix 7: MTP output equals cold only with the cold
                    // drafter context; decline a hit that cannot rebuild it.
                    && self.mtp_anchor_available(snap_id, tokens, snap_tok)
                    // R11 fix 2: reuse KV only up to the snapshot depth. Runs
                    // BEFORE the restore so a declined cap leaves the pool
                    // untouched (full recompute from a clean state). A no-op
                    // under the multi-rank protocol, so ranks cannot diverge.
                    && self.prefill_b_cap_kv_to_snapshot(
                        tokens,
                        seq,
                        prefix_match.matched_blocks.len(),
                        snap_tok,
                        &mut matched,
                        kv_cache,
                    )
                    // and only with the window rows the resume reads
                    && self.kv_window_adopt(seq, snap_tok, kv_cache, stream)
                {
                    // Cross-stream ordering: the snapshot we are about to read
                    // was SAVED on the default stream (decode_marconi_checkpoint
                    // / finish_leaf_snapshot / prefill_save_snapshot), but this
                    // RESTORE runs on the prefill stream. Under concurrent
                    // batched traffic the save's D2D can still be in flight when
                    // this restore reads the slot — yielding torn/stale SSM
                    // recurrent state and diverging the warm decode. Wait for
                    // all snapshot saves recorded so far before reading.
                    self.wait_snapshot_saves_dispatch(stream)?;
                    self.ssm_snapshots.restore(
                        snap_id,
                        seq.slot_idx,
                        &self.ssm_pool,
                        self.gpu.as_ref(),
                        stream,
                    )?;
                    if let Some(res) = self
                        .ssm_snapshots
                        .with_aux(snap_id, |aux| self.apply_aux_states(seq, aux, stream))
                    {
                        res?;
                    }
                    self.mtp_anchor_restore(seq, snap_id, stream)?;
                    if std::env::var("ATLAS_SSM_SAVE_DUMP").is_ok() {
                        self.ssm_pool.debug_state_checksum(
                            seq.slot_idx,
                            self.gpu.as_ref(),
                            stream,
                            &format!("restore@{snap_tok}"),
                        );
                    }
                    if snap_tok < matched {
                        // Report the REAL SSM replay length. The suffix
                        // prefill resumes at `marconi_skip_to == snap_tok`
                        // and runs the recurrence forward to `total`, so the
                        // replay is `total - snap_tok`. This line used to
                        // print `matched - snap_tok`, which silently omits
                        // the whole `[matched, total)` suffix — on a warm
                        // agentic turn that suffix IS the new user message,
                        // so the logged cost understated the true replay by
                        // exactly the part that grows with the conversation.
                        // Both numbers are printed: the anchor->match gap is
                        // the part attributable to snapshot granularity, the
                        // total is what actually runs.
                        tracing::info!(
                            "Marconi intermediate hit: restored from checkpoint at token {} \
                             (skipping {} tokens, replaying {} SSM tokens to reach {}; \
                             {} of those are the anchor->match gap to {})",
                            snap_tok,
                            snap_tok,
                            total.saturating_sub(snap_tok),
                            total,
                            matched.saturating_sub(snap_tok),
                            matched,
                        );
                    } else {
                        tracing::info!(
                            "Marconi SSM cache hit: {} tokens skipped ({} blocks), \
                             snapshot {}, replaying {} SSM tokens to reach {}",
                            matched,
                            prefix_match.matched_blocks.len(),
                            snap_id,
                            total.saturating_sub(snap_tok),
                            total,
                        );
                        // Exact full-prompt leaf hit (snap_tok == matched ==
                        // total): the last prompt token is re-run for logits,
                        // double-advancing the SSM recurrent state. Flag it so
                        // finalize_last re-restores state@N and emits the first
                        // token from the snapshot's stashed hidden. Only when
                        // the whole prompt matched — a shorter-than-total match
                        // (matched < total) continues forward correctly.
                        if matched == total {
                            seq.marconi_exact_snap = Some(snap_id);
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            // CBD probe (env-gated, default OFF = current behavior): bypass the
            // exact-leaf-hit snapshot shortcut + marconi_exact_snap fixup, routing
            // exact full-prompt hits through full recompute (the proven-correct
            // cache-off-equivalent). Isolates whether the exact-snap stashed-hidden
            // path degrades output quality (cache-ON ws ~23% vs cache-OFF ~60% with
            // give-ups already eliminated). If ws climbs with this set, that path
            // is the residual bug.
            if skip
                && prefix_match.ssm_snapshot_tokens == matched
                && matched == total
                && !crate::model::mtp_carry::marconi_exact()
            {
                skip = false;
                seq.marconi_exact_snap = None;
                tracing::info!(
                    "exact-leaf snapshot shortcut bypassed (default; ATLAS_MARCONI_EXACT=1 re-enables) \
                     for {matched}-token full hit — recomputing all KV+SSM"
                );
            }
            // SSM layers, or per-sequence state that rides aux snapshots alone
            let has_ssm = self.config.snapshot_prefix_state();
            if matched > 0 && !skip && has_ssm {
                tracing::info!(
                    "Prefix cache hit: {} tokens ({} blocks) but no SSM snapshot — recomputing all KV",
                    matched,
                    prefix_match.matched_blocks.len(),
                );
            } else if matched > 0 && !skip {
                // F82 (2026-04-30): non-SSM cache-hit skip path.
                skip = true;
                tracing::info!(
                    "Prefix cache hit: {} tokens ({} blocks) reused (F82+F83: non-SSM cache-hit skip)",
                    matched,
                    prefix_match.matched_blocks.len(),
                );
            }
            // For SSM models: use ssm_snapshot_tokens (not matched) as skip point.
            // Exception: when the snapshot covers the ENTIRE matched prefix
            // (snap_tok == matched) AND the whole prompt matched
            // (matched == total), the restored recurrent state is already
            // at token `total`, so we can skip all tokens (the exact-hit
            // fixup in finalize_last handles the redundant last-token re-run).
            //
            // CRITICAL (warm-hit SSM corruption fix): when an *intermediate*
            // checkpoint matched at full prompt length (snap_tok < matched
            // == total — e.g. the leaf snapshot was evicted from the
            // 16-slot pool under agentic churn, leaving only a block-aligned
            // checkpoint), the restored recurrent state is at token
            // `snap_tok`, NOT `total`. Skipping to `total` here would leave
            // the SSM h_state/conv_state stale by (total - snap_tok) tokens
            // while positions/KV advance to `total`, so the first decoded
            // token reads a misaligned recurrent state → garbage → immediate
            // stop (empty completion). We MUST skip only to `snap_tok` so the
            // suffix-prefill recomputes SSM over [snap_tok, total), exactly
            // like the `matched < total` intermediate path. The redundant KV
            // writes for [snap_tok, matched) are harmless (they duplicate
            // already-cached values).
            //
            // For pure attention (MLA/GQA): use matched tokens directly.
            //
            // CRITICAL (tier fault-in skip fix): use the EFFECTIVE snapshot
            // depth, not the resident-only `ssm_snapshot_tokens`. When the
            // anchor was SPILLED and faulted back in above, the resident field
            // is 0 and the real depth lives in `ssm_snapshot_tier_tokens` (both
            // folded into `eff_snapshot_tokens`). Using the raw field here would
            // make `snap_tok = 0 → skip_tokens = 0` for every tier restore, so
            // the suffix prefill re-runs the SSM over the ENTIRE prefix — the
            // restore completes but skips nothing, making a warm fault-in slower
            // than a plain recompute. `eff_snapshot_tokens` makes the skip point
            // equal the restored state depth.
            let snap_tok = eff_snapshot_tokens;
            let skip_tokens = if skip && !has_ssm {
                matched
            } else if skip && matched == total && snap_tok == matched {
                matched
            } else if skip {
                snap_tok
            } else {
                0
            };
            // ATLAS_GLM_NVME_KEEP: kept records of the blocks this pass
            // recomputes in place are stale from here on (no-op otherwise).
            self.nvme_forget_rewritten(key_tokens, seq.adapter_id, skip_tokens, matched, bs);
            self.pc_plan_branch(key_tokens, seq, matched, skip_tokens, bs)?;
            self.finish_leaf_restored(key_tokens, seq, skip_tokens, bs, stream)?;
            // ATLAS_DFLASH_WARM_CTX (Enntity/atlas 5573f4d5): where the
            // drafter's window may start, and its stored rows under the
            // restore point.
            self.dflash_warm_begin(seq, key.as_deref(), skip_tokens, total, stream)?;
            // Encode the vision items this prefill computes (`vision_cache`).
            self.vision_resolve_deferred(
                seq,
                tokens,
                skip_tokens.min(total.saturating_sub(1)),
                chunk_start + chunk_len,
                stream,
            )?;
            seq.marconi_skip_to = skip_tokens;
            seq.prefix_lookup_skip = skip;
            seq.prefix_lookup_applied = true;
            Ok((skip_tokens, skip))
        } else if seq.marconi_skip_to > 0 {
            // Chunk 1+: inherit skip info from chunk 0's prefix cache lookup.
            Ok((seq.marconi_skip_to, true))
        } else {
            Ok((0, false))
        }
    }
}

#[path = "prefix_lookup/reserve.rs"]
mod reserve;
