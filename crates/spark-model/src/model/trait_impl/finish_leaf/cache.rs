// SPDX-License-Identifier: AGPL-3.0-only

//! What a finished sequence leaves in the prefix cache, and the radix
//! references it holds when it is freed.

use super::super::super::types::TransformerModel;
use crate::traits::SequenceState;

/// What `cache_sequence` does with a finished sequence's blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FinishCache {
    /// Every rank caches its mirror (the flag).
    Mirrored,
    /// This rank caches it: a single-rank world.
    Local,
    /// No rank does.
    Skip,
}

/// `cache_sequence` runs on the head only. In a multi-rank world without the
/// flag its insert used to give the head alone a node for every block of the
/// output. The agreed match of the next turn cannot use them (the worker
/// holds none), so the blocks sat in the head's pool until evicted. And when
/// the next turn's history reproduced the output (a tool turn, or a client
/// that sends the reasoning back), that turn's prefill insert found those
/// nodes and kept their blocks, so from the turn after that the head
/// attended the rows decode had written while the worker attended its own
/// prefill of the same positions. A multi-rank world therefore caches a
/// finished sequence on every rank or on none.
///
/// This holds for every multi-rank model, and `Skip` leaves out all of the
/// head's finish-time caching: the radix insert and, where decode
/// checkpoints are on (`ATLAS_MARCONI_PREFILL_ONLY` off), the finish
/// snapshot the head alone used to register.
pub(super) fn finish_cache(multi_rank: bool, leaf: bool) -> FinishCache {
    match (leaf, multi_rank) {
        (true, _) => FinishCache::Mirrored,
        (false, true) => FinishCache::Skip,
        (false, false) => FinishCache::Local,
    }
}

impl TransformerModel {
    /// `cache_sequence` on the head: carry out [`finish_cache`]. `false`
    /// leaves the insert to the caller (a single-rank world).
    pub(in super::super) fn finish_cache_multi_rank(&self, seq: &SequenceState, bs: usize) -> bool {
        match finish_cache(self.multi_rank_protocol_active(), self.leaf_on()) {
            FinishCache::Mirrored => self.finish_leaf_cache(seq, bs),
            FinishCache::Skip => {}
            FinishCache::Local => return false,
        }
        true
    }

    /// The tokens whose radix nodes `free_sequence` releases: exactly those the
    /// sequence took references on (`SequenceState::radix_held`). Releasing
    /// over all it decoded instead, when it was not cached at the end, takes
    /// the cache's own reference from any node another request put on the same
    /// tokens (a retried earlier turn, once the conversation has moved on),
    /// and a node without references ends every later match.
    ///
    /// A prefill that matched a prefix, then failed to allocate its suffix,
    /// never populated `seq.tokens`; the stashed prefix covers what it holds.
    /// Both are in cache-key form (`vision_cache`).
    pub(in crate::model) fn radix_held_tokens<'a>(
        &self,
        seq: &'a SequenceState,
    ) -> std::borrow::Cow<'a, [u32]> {
        let held = seq.radix_held();
        if seq.tokens.len() < held {
            return std::borrow::Cow::Borrowed(&seq.prefix_ref_tokens);
        }
        self.pc_key_tokens(seq, &seq.tokens[..held])
    }
}

#[cfg(test)]
#[path = "../finish_cache_tests.rs"]
mod tests;
