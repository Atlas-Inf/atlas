// SPDX-License-Identifier: AGPL-3.0-only

//! Prompts set up as one group, through the real entry point: whatever stops
//! the group, its cached prefix survives and every block comes back. (The
//! fixture's layer has no batched kernel, so no group here runs to the end.)

use super::fixture::{CALLER, Fixture};
use super::ownership::{BS, fixture};
use crate::model::trait_impl::prefill_b::batch_kernel::KernelBatchResult;
use crate::traits::{Model, PrefillSlice, SequenceState};

const POOL: usize = 14;

/// A model whose cache holds one block, `[1, 2, 3, 4]`. No snapshots: a match
/// that carries one is never batched.
fn cached() -> Fixture {
    let mut f = fixture(POOL);
    f.model.ssm_snapshots.num_slots = 0;
    let mut seq = Fixture::sequence();
    f.model
        .prefill_chunk(&[1, 2, 3, 4], &mut seq, 0, BS, true, CALLER)
        .unwrap();
    f.model.free_sequence(&mut seq).unwrap();
    assert_eq!(f.model.kv_cache.lock().num_free_blocks(), POOL - 1);
    f
}

/// A prompt of `len` tokens that starts with the cached block.
fn prompt(id: u32, len: usize) -> Vec<u32> {
    let own = (0..4).map(|i| 10 * id + i);
    (1..=4).chain(own).take(len).collect()
}

/// Take blocks until `free` are left.
fn leave_free(f: &Fixture, free: usize) -> Vec<u32> {
    let mut kv = f.model.kv_cache.lock();
    let n = kv.num_free_blocks() - free;
    (0..n).map(|_| kv.alloc_block().unwrap()).collect()
}

/// `Some(true)` ran, `Some(false)` declined, `None` failed.
fn group(
    f: &Fixture,
    prompts: &[Vec<u32>],
    seqs: &mut [SequenceState],
    start: usize,
) -> Option<bool> {
    let mut slices: Vec<PrefillSlice<'_>> = prompts
        .iter()
        .zip(seqs)
        .map(|(tokens, seq)| PrefillSlice {
            prompt_tokens: tokens,
            seq,
            chunk_start: start,
            chunk_len: tokens.len() - start,
            is_last_chunk: true,
        })
        .collect();
    f.model
        .prefill_batch_chunk_kernel_batched(&mut slices, CALLER, 0)
        .ok()
        .map(|r| matches!(r, KernelBatchResult::Completed(_)))
}

/// Everyone leaves: the cache can give up every block it holds.
fn assert_all_come_back(f: &Fixture, seqs: &mut [SequenceState], taken: &[u32]) {
    for seq in seqs {
        f.model.free_sequence(seq).unwrap();
    }
    let evicted = f.model.prefix_cache.evict(usize::MAX);
    let mut kv = f.model.kv_cache.lock();
    f.model.apply_evicted(evicted, &mut kv);
    kv.free_blocks(taken);
    assert_eq!(
        f.model.prefix_cache.stats().0,
        0,
        "a cached block is pinned"
    );
    assert_eq!(kv.num_free_blocks(), POOL);
}

#[test]
fn a_prompt_that_fails_gives_back_what_the_later_ones_held() {
    let f = cached();
    // The second leaves fewer tokens to compute, which the group refuses.
    let prompts = [prompt(1, 8), prompt(2, 7), prompt(3, 8)];
    let mut seqs: Vec<_> = prompts.iter().map(|_| Fixture::sequence()).collect();
    assert_eq!(group(&f, &prompts, &mut seqs, 0), None);
    assert_all_come_back(&f, &mut seqs, &[]);
}

#[test]
fn a_retried_prompt_keeps_the_match_it_has() {
    let f = cached();
    let prompts = [prompt(1, 8), prompt(2, 8)];
    let mut seqs = [Fixture::sequence(), Fixture::sequence()];
    // Its first try takes the match, then finds no block for the rest.
    let held = f
        .model
        .prefix_cache
        .lookup_whole_blocks(&prompts[0], BS, 0, 0);
    let taken = leave_free(&f, 0);
    let first = f
        .model
        .prefill_chunk(&prompts[0], &mut seqs[0], 0, 8, true, CALLER);
    assert!(first.is_err());
    assert!(seqs[0].prefix_lookup_applied);
    f.model
        .prefix_cache
        .release_matched(&prompts[0], BS, held.matched_tokens, 0);
    f.model.kv_cache.lock().free_blocks(&taken);
    assert_eq!(group(&f, &prompts, &mut seqs, 0), Some(false));
    assert_eq!(seqs[0].block_table.len(), 1);
    assert_all_come_back(&f, &mut seqs, &[]);
}

#[test]
fn making_room_keeps_the_prefix_the_group_reuses() {
    let f = cached();
    let prompts = [prompt(1, 8), prompt(2, 8)];
    let mut seqs = [Fixture::sequence(), Fixture::sequence()];
    let taken = leave_free(&f, 1);
    assert_eq!(group(&f, &prompts, &mut seqs, 0), Some(false));
    let matched = f.model.prefix_cache.peek_matched_tokens(&prompts[0], BS, 0);
    assert_eq!(matched, BS, "the cached prefix was evicted");
    assert_all_come_back(&f, &mut seqs, &taken);
}

#[test]
fn a_later_chunk_does_not_count_its_cached_blocks_twice() {
    let f = cached();
    let prompts = [prompt(1, 8), prompt(2, 8)];
    let mut seqs = [Fixture::sequence(), Fixture::sequence()];
    for (tokens, seq) in prompts.iter().zip(&mut seqs) {
        f.model
            .prefill_chunk(tokens, seq, 0, BS, false, CALLER)
            .unwrap();
        assert_eq!(seq.block_table.len(), 1);
    }
    let taken = leave_free(&f, 1);
    assert_eq!(group(&f, &prompts, &mut seqs, BS), Some(false));
    assert_all_come_back(&f, &mut seqs, &taken);
}
