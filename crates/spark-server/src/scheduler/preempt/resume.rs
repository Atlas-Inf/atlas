// SPDX-License-Identifier: AGPL-3.0-only

use super::super::*;
use super::PREEMPT_IMMUNITY_TOKENS;
use spark_model::traits::ChunkStep;

/// How a parked request's history is prefilled again: in chunks of at most
/// `max_tokens`, on the prompt stream, as its prompt was.
#[derive(Clone, Copy)]
pub(in crate::scheduler) struct RebuildPrefill {
    pub max_tokens: usize,
    pub stream: u64,
    pub event: u64,
}

impl RebuildPrefill {
    /// The history outgrows one chunk as easily as a prompt does, so it takes
    /// the prompt's route: the same cuts, the same commands to an EP worker
    /// and the same normalization between chunks.
    fn run(
        self,
        model: &dyn Model,
        tokens: &[u32],
        seq: &mut SequenceState,
        disable_mtp: bool,
    ) -> Result<()> {
        // As in `run_standard`: MLA without a paged prompt kernel takes the
        // whole prompt in one chunk.
        let whole = self.max_tokens == 0 || (model.is_mla() && !model.supports_chunked_mla());
        let cap = if whole { tokens.len() } else { self.max_tokens };
        let mut offset = 0;
        while offset < tokens.len() {
            let (len, last) = next_chunk(model, offset, tokens.len(), cap);
            let end = offset + len;
            let step = prefill_preempt::send_and_run(
                model,
                tokens,
                seq,
                disable_mtp,
                offset,
                end,
                last,
                self.stream,
                None,
            )?;
            anyhow::ensure!(
                matches!(step, ChunkStep::Done(_)),
                "an unsliced prefill chunk paused"
            );
            if offset == 0 {
                prefill_normalization::initial(model, seq)?;
            } else if model.normalize_after_chunk(seq, end) {
                prefill_normalization::continuation(model, seq, self.stream)?;
            }
            offset = end;
        }
        // Decode runs on the default stream: order it after the last chunk.
        model.record_event(self.event, self.stream)?;
        model.stream_wait_event(model.default_stream(), self.event)
    }
}

/// Resume a requeued victim by re-prefilling its token history.
///
/// Rebuilds KV and SSM state for `tokens` (prompt + processed output) on a
/// freshly allocated sequence; `a.last_token` — already streamed to the
/// client — stays the pending decode input, so nothing is re-sampled or
/// re-emitted and the stream continues exactly where it paused. The prefill
/// logits are discarded for the same reason. On error the client has
/// already been notified and freed — the caller just logs.
pub(in crate::scheduler) fn resume_preempted_seq(
    model: &dyn Model,
    p: PreemptedSeq,
    prefill: RebuildPrefill,
) -> Result<ActiveSeq> {
    let PreemptedSeq { mut a, tokens } = p;
    let mut seq = match model.alloc_sequence() {
        Ok(s) => s,
        Err(e) => {
            send_error_to_sink(&mut a.sink, &format!("preempt-resume alloc failed: {e:#}"));
            return Err(e);
        }
    };
    seq.session_hash = a.session_hash;
    seq.disable_mtp = a.disable_mtp;
    seq.adapter_slot = a.seq.adapter_slot;
    // Task #24/#25 parity with the swap-in path: keep the STABLE adapter_id
    // stamped at the original prefill and re-acquire the slot ref released
    // by the preempt-time free. (Preempted seqs also hold the LoRA
    // quiescence gate in `run`, so the adapter cannot rotate in between.)
    seq.adapter_id = a.seq.adapter_id;
    seq.acquired_adapter_slot = model.acquire_adapter_slot(a.seq.adapter_slot);

    if let Err(e) = prefill.run(model, &tokens, &mut seq, a.disable_mtp) {
        a.seq = seq;
        send_error(
            model,
            &mut a,
            &format!("preempt-resume re-prefill failed: {e:#}"),
        );
        return Err(e);
    }
    // NOTE: `seq.prompt_len` now spans the WHOLE history — deliberately left
    // as prefill stamped it, because it must describe what prefill actually
    // ref-bumped for `cache_sequence`'s prompt/generated split; restoring
    // the original prompt length would double-bump the pre-preemption
    // output blocks at finish and pin them forever. The min_tokens floor is
    // an absolute position, so it carries over to the new owner unchanged.
    a.seq.eos_ban.arm(&mut seq);
    a.seq = seq;
    // The rollback ring's GPU snapshots died with the old slot; start empty
    // (identical to the disk-swap resume path).
    a.ssm_rollback_ring = SsmDecodeRing::new(model.decode_rollback_ring_slots());
    a.preempt_immune_until_tokens = a.output_tokens.len() + PREEMPT_IMMUNITY_TOKENS;
    Ok(a)
}

/// Swapped sequences released their GPU ownership when spilled. Remove dead
/// buffered callers and their spill files before restoring any GPU state.
pub(in crate::scheduler) fn discard_disconnected_swapped(
    swapped: &mut Vec<SwappedSeq>,
    spill: &mut KvSpillManager,
) {
    swapped.retain(|s| {
        if !s.a.sink.receiver_closed() {
            return true;
        }
        if let Err(e) = spill.remove_file(s.swap_id) {
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
            {
                return false;
            }
            tracing::warn!("discard disconnected spill: {e:#}");
            // Retain ownership so a later sweep can retry cleanup. The
            // swap-in selector excludes closed sinks even on cleanup failure.
            return true;
        }
        false
    });
}

/// Blocks to leave free when a parked request rejoins `running` others: room
/// for each of them, and for it, to write [`PREEMPT_IMMUNITY_TOKENS`] more.
/// With less, the next step runs dry again, the request goes straight back
/// out, and the pool spends its time moving it instead of decoding. Alone it
/// needs none: nothing else will free blocks, so it must not wait for them.
pub(super) fn resume_headroom(running: usize, block_size: usize) -> usize {
    match running {
        0 => 0,
        n => (n + 1) * (PREEMPT_IMMUNITY_TOKENS / block_size.max(1) + 1),
    }
}

/// Free blocks, after asking the prefix cache for what is missing to `want`.
///
/// The cache holds one ref per radix node and never volunteers its blocks.
/// Evicting N nodes frees fewer than N blocks when a live sequence still
/// holds one, so keep asking until `want` is met or nothing is evictable;
/// each pass frees at least one block or returns 0, so this terminates.
pub(super) fn free_blocks_reclaiming(model: &dyn Model, want: usize) -> usize {
    let mut free = model.num_free_blocks();
    while free < want && model.reclaim_prefix_blocks(want - free) > 0 {
        free = model.num_free_blocks();
    }
    free
}

/// Bring parked requests back, the saved ones first, while KV blocks and batch
/// slots allow, leaving `owed` blocks for the prompts still loading: a request
/// resumed into those would only be paused again.
#[allow(clippy::too_many_arguments)]
pub(in crate::scheduler) fn resume_parked(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    swapped: &mut Vec<SwappedSeq>,
    preempted: &mut Vec<PreemptedSeq>,
    spill: Option<&mut KvSpillManager>,
    max_batch_size: usize,
    block_size: usize,
    prefill: RebuildPrefill,
    owed: usize,
) {
    if let Some(spill) = spill {
        resume_swapped_seqs(
            model,
            active,
            swapped,
            spill,
            max_batch_size,
            block_size,
            owed,
        );
    }
    resume_preempted_seqs(
        model,
        active,
        preempted,
        max_batch_size,
        block_size,
        prefill,
        owed,
    );
}

/// Restore swapped requests, smallest first, while KV blocks and batch slots
/// allow, beside the `owed` blocks.
pub(in crate::scheduler) fn resume_swapped_seqs(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    swapped: &mut Vec<SwappedSeq>,
    spill: &mut KvSpillManager,
    max_batch_size: usize,
    block_size: usize,
    owed: usize,
) {
    discard_disconnected_swapped(swapped, spill);
    while active.len() < max_batch_size {
        let Some((idx, blocks)) = swapped
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.a.sink.receiver_closed())
            .map(|(i, s)| (i, s.num_blocks))
            .min_by_key(|&(_, n)| n)
        else {
            return;
        };
        let want = blocks + owed + resume_headroom(active.len(), block_size);
        if free_blocks_reclaiming(model, want) < want {
            return;
        }
        let began = Instant::now();
        match super::super::lifecycle::resume_swapped_seq(model, swapped.remove(idx), spill) {
            Ok(a) => {
                tracing::info!(
                    "Swap-in: restored seq (seq_len={}, blocks={}) in {} ms",
                    a.seq.seq_len,
                    a.seq.block_table.len(),
                    began.elapsed().as_millis(),
                );
                active.push(a);
            }
            Err(e) => {
                tracing::error!("Swap-in failed: {e:#}");
                return;
            }
        }
    }
}

/// Resume requeued victims while KV blocks and batch slots allow.
///
/// Cheapest-first (fewest blocks to re-prefill). Gated on the history
/// fitting with one block of growth headroom, reclaiming from the prefix
/// cache exactly like the swap-in loop — cached blocks never volunteer
/// themselves (see `reclaim_prefix_blocks` docs) — and on the `owed` blocks
/// staying free.
pub(in crate::scheduler) fn resume_preempted_seqs(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    preempted: &mut Vec<PreemptedSeq>,
    max_batch_size: usize,
    block_size: usize,
    prefill: RebuildPrefill,
    owed: usize,
) {
    // GPU ownership was released at preemption. Drop disconnected callers
    // before reclaiming cache blocks or rebuilding their entire history.
    preempted.retain(|p| !p.a.sink.receiver_closed());
    while !preempted.is_empty() && active.len() < max_batch_size {
        let Some((idx, needed)) = preempted
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.tokens.len() / block_size.max(1) + 1))
            .min_by_key(|&(_, n)| n)
        else {
            return;
        };
        // Alone it still gets one growth block: resuming into an exactly-full
        // pool would just re-preempt on the next decode step.
        let want = needed + owed + resume_headroom(active.len(), block_size).max(1);
        let total = model.num_total_blocks();
        if total > 0 && needed + 1 > total {
            // Can never fit — erroring is honest; queueing forever is not.
            let mut p = preempted.remove(idx);
            send_error_to_sink(
                &mut p.a.sink,
                &format!(
                    "preempted sequence needs {} KV blocks but the pool has {total}; \
                     cannot resume",
                    needed + 1,
                ),
            );
            continue;
        }
        if free_blocks_reclaiming(model, want) < want {
            return;
        }
        let p = preempted.remove(idx);
        let n_tokens = p.tokens.len();
        match resume_preempted_seq(model, p, prefill) {
            Ok(a) => {
                tracing::info!(
                    "Preempt-resume: re-prefilled {n_tokens} tokens \
                     ({} generated so far), decode continues",
                    a.output_tokens.len(),
                );
                active.push(a);
            }
            Err(e) => tracing::error!("Preempt-resume failed: {e:#}"),
        }
    }
}
