// SPDX-License-Identifier: AGPL-3.0-only
//! Batched prefix-match reservations (extracted; identical content).

use super::*;
use crate::model::trait_impl::prefill_b::batch_kernel;

impl TransformerModel {
    /// Acquire all cache matches before the batched path mutates any sequence
    /// or KV state. On rejection, roll back exactly the references acquired by
    /// this pass; a later cache insertion cannot make that rollback touch a
    /// deeper node.
    pub(in crate::model) fn prefill_b_reserve_batched_prefix_matches(
        &self,
        streams: &[PrefillSlice<'_>],
        block_size: usize,
    ) -> Option<Vec<PrefixMatch>> {
        if !self.prefix_cache.is_active() || streams.first()?.chunk_start != 0 {
            return Some(Vec::new());
        }
        // A stream that ran out of blocks after its lookup already holds its
        // match; only the per-stream path replays that lookup.
        if streams.iter().any(|s| s.seq.prefix_lookup_applied) {
            tracing::debug!(
                target: "atlas::q12",
                "batched prefix reservation declined: a retried stream already \
                 holds its match — falling back to per-stream"
            );
            return None;
        }
        // A multi-rank prefix match needs the normal EP min-reduction, which
        // is not safe inside this transactional admission.
        if self.multi_rank_protocol_active() {
            tracing::info!(
                target: "atlas::q12",
                "batched prefix reservation declined: multi-rank world needs \
                 the EP min-reduction — falling back to per-stream"
            );
            return None;
        }

        let mut matches = Vec::with_capacity(streams.len());
        for slice in streams {
            let seq = &*slice.seq;
            if self.tokens_have_vision_pad(slice.prompt_tokens)
                || seq.collect_prompt_logprobs.is_some()
            {
                tracing::info!(
                    target: "atlas::q12",
                    "batched prefix reservation declined: vision pads or \
                     prompt-logprob collection — falling back to per-stream"
                );
                self.release_batched_prefix_reservations(streams, &matches, block_size);
                return None;
            }
            matches.push(self.prefix_cache.lookup_whole_blocks(
                slice.prompt_tokens,
                block_size,
                seq.session_hash,
                seq.adapter_id,
            ));
        }

        // Hybrid-SSM models: a WARM prefix match implies a KV/Marconi skip
        // whose recurrent-state interplay this transactional admission does
        // not handle (the v1 rule). But a model-level blanket veto rejected
        // COLD batches too, which serialized every chunk-0 wave on hybrid
        // checkpoints — the entire measured C=32/C=128 prefill ramp
        // (2026-08-16 stackval: every wave logged "cache plan not admitted").
        // An all-cold reservation (matched_tokens == 0 everywhere) acquires
        // no blocks, restores no snapshot and skips nothing — provably the
        // same state as the cache-inactive admission above, which has always
        // admitted hybrid models. Warm hybrid batches keep falling back to
        // the per-stream path, whose restore logic is established.
        if !batch_kernel::batched_reserve_hybrid_ssm_ok(
            &matches,
            self.config.snapshot_prefix_state(),
        ) {
            tracing::info!(
                target: "atlas::q12",
                "batched prefix reservation declined: hybrid-SSM model with a \
                 warm prefix match — falling back to per-stream"
            );
            self.release_batched_prefix_reservations(streams, &matches, block_size);
            return None;
        }

        if !batch_kernel::cache_batch_matches_compatible(&matches, streams[0].chunk_len) {
            tracing::info!(
                target: "atlas::q12",
                "batched prefix reservation declined: prefix matches not \
                 batch-compatible — falling back to per-stream"
            );
            self.release_batched_prefix_reservations(streams, &matches, block_size);
            return None;
        }
        Some(matches)
    }

    /// Evict until the whole group's chunks fit. Setting the streams up
    /// allocates one by one, and an `Err` from an admitted batch fails every
    /// request in it, so the room is settled first; `false` sends the group to
    /// the per-stream path, where a request that runs out is paused and
    /// retried alone. `reserved` is pinned, so this cannot evict it.
    pub(in crate::model) fn prefill_b_make_group_room(
        &self,
        streams: &[PrefillSlice<'_>],
        reserved: &[PrefixMatch],
        kv_cache: &mut PagedKvCache,
    ) -> bool {
        let bs = kv_cache.block_size();
        let needed: usize = streams
            .iter()
            .enumerate()
            .map(|(b, s)| {
                // A match not yet in the table; later chunks hold theirs.
                let matched = reserved.get(b).map_or(0, |m| m.matched_blocks.len());
                (s.chunk_start + s.chunk_len)
                    .div_ceil(bs)
                    .saturating_sub(s.seq.block_table.len() + matched)
            })
            .sum();
        // One eviction can free nothing when a live sequence holds the block.
        while kv_cache.num_free_blocks() < needed {
            let evicted = self.prefix_cache.evict(needed - kv_cache.num_free_blocks());
            if evicted.is_empty() {
                tracing::debug!(
                    target: "atlas::q12",
                    n = streams.len(),
                    needed,
                    free = kv_cache.num_free_blocks(),
                    "Q12 kernel-batched declined: the group needs more KV than \
                     is reclaimable — falling back to per-stream"
                );
                return false;
            }
            self.apply_evicted(evicted, kv_cache);
        }
        true
    }

    /// Give back every match in `matches` that no sequence took over.
    pub(in crate::model) fn release_batched_prefix_reservations(
        &self,
        streams: &[PrefillSlice<'_>],
        matches: &[PrefixMatch],
        block_size: usize,
    ) {
        for (slice, prefix_match) in streams.iter().zip(matches) {
            if prefix_match.matched_tokens > 0 {
                self.prefix_cache.release_matched(
                    slice.prompt_tokens,
                    block_size,
                    prefix_match.matched_tokens,
                    slice.seq.adapter_id,
                );
            }
        }
    }
}
