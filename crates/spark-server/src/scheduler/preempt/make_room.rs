// SPDX-License-Identifier: AGPL-3.0-only

//! Room for prompts, made once per tick before any of them runs.
//!
//! A prompt that ran out of KV blocks half way used to end in an error for
//! somebody: the chunk path failed the largest running request, a step fusing
//! prompts with decode failed the prompts (after its decode half had already
//! advanced the running requests, whose tokens were then lost), and a request
//! decoding alone beside a prompt failed itself. Pausing a running request
//! up front loses nobody, and those steps then find the blocks they need.

use super::super::admission::blocks_for_tokens;
use super::super::*;
use super::{choose_decode_victim, free_blocks_reclaiming};

/// Blocks the loading prompts have yet to allocate. With `windowed` KV
/// (`--high-speed-swap`) a prompt never holds all of its blocks at once, so
/// they are not counted.
pub(in crate::scheduler) fn owed_to_prefills(
    model: &dyn Model,
    prefilling: &[PrefillInProgress],
    block_size: usize,
    windowed: bool,
) -> usize {
    if windowed {
        return 0;
    }
    prefilling
        .iter()
        .map(|p| match p.seq.block_table.len() {
            // Not started: the prefix cache may still hand it some.
            0 => swap_gate::blocks_for_admission(
                model,
                &p.prompt_tokens,
                p.seq.adapter_slot,
                block_size,
            ),
            held => blocks_for_tokens(p.prompt_tokens.len(), block_size).saturating_sub(held),
        })
        .sum()
}

/// Blocks the running requests need for their next step of up to `drafts`
/// draft tokens each.
fn next_step_blocks(active: &[ActiveSeq], drafts: usize, block_size: usize) -> usize {
    active
        .iter()
        .filter(|a| !a.finished)
        .map(|a| {
            blocks_for_tokens(a.seq.seq_len + drafts.min(a.remaining), block_size)
                .saturating_sub(a.seq.block_table.len())
        })
        .sum()
}

/// Pause running requests until the prompts' `owed` blocks and the next
/// decode step fit. The prefix cache gives up its blocks first: they are an
/// optimization, a paused request is work to redo.
#[allow(clippy::too_many_arguments)]
pub(in crate::scheduler) fn make_room(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    owed: usize,
    drafts: usize,
    mut spill: Option<&mut KvSpillManager>,
    swapped: &mut Vec<SwappedSeq>,
    preempted: &mut Vec<PreemptedSeq>,
    block_size: usize,
) {
    // No paged KV pool: nothing to make room in.
    if model.num_total_blocks() == 0 {
        return;
    }
    loop {
        let want = owed + next_step_blocks(active, drafts, block_size);
        if free_blocks_reclaiming(model, want) >= want {
            return;
        }
        let Some(victim) = choose_decode_victim(model, active, spill.is_some()) else {
            return;
        };
        let a = &active[victim];
        tracing::warn!(
            "KV cache too full for the prompts being loaded: preempting slot={} \
             ({} blocks, {} tokens generated) for later RESUME",
            a.seq.slot_idx,
            a.seq.block_table.len(),
            a.output_tokens.len(),
        );
        lifecycle::park_running(
            model,
            active,
            victim,
            spill.as_deref_mut(),
            swapped,
            preempted,
        );
    }
}
