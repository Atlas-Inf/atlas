// SPDX-License-Identifier: AGPL-3.0-only

//! `make_room` and the resume pass beside loading prompts. The rules were
//! model-checked over every order of arrivals, hang-ups and ticks of small
//! pools; `nobody_fails_or_waits_forever` runs the real functions on random
//! larger ones.

use super::super::admission::blocks_for_tokens;
use super::super::lifecycle::park_running;
use super::super::preempt::{choose_decode_victim, make_room, owed_to_prefills, resume_parked};
use super::super::types::{PreemptedSeq, SwappedSeq};
use super::queue_first_chunk::{Tick, request};
use super::*;

fn pool(total: usize) -> PreemptStubModel {
    PreemptStubModel {
        ep: true,
        counts_blocks: true,
        total_blocks: total,
        free_blocks: AtomicUsize::new(total),
        ..Default::default()
    }
}

/// `active_seq` holding `blocks` blocks of `model`'s pool, about to fill them.
fn running(
    model: &PreemptStubModel,
    slot: usize,
    out: usize,
    blocks: usize,
) -> (ActiveSeq, crate::scheduler::test_support::RespRx) {
    let (mut a, rx) = active_seq(slot, out);
    a.seq.tokens = vec![7; blocks * 16 - 1];
    a.seq.seq_len = blocks * 16 - 1;
    assert!(model.take_blocks(&mut a.seq, blocks));
    (a, rx)
}

fn room(model: &PreemptStubModel, active: &mut Vec<ActiveSeq>, owed: usize) -> Vec<PreemptedSeq> {
    let (mut swapped, mut parked) = (Vec::new(), Vec::new());
    make_room(model, active, owed, 0, None, &mut swapped, &mut parked, 16);
    parked
}

#[test]
fn a_prompt_pauses_the_least_advanced_request_and_fails_nobody() {
    let model = pool(10);
    let (a, mut ra) = running(&model, 0, 9, 4);
    let (b, mut rb) = running(&model, 1, 3, 4);
    let mut active = vec![a, b];
    let parked = room(&model, &mut active, 5);
    assert_eq!((active.len(), parked.len()), (1, 1));
    assert_eq!(parked[0].a.output_tokens.len(), 3);
    assert!(ra.try_recv().is_err() && rb.try_recv().is_err());
}

#[test]
fn a_prompt_that_fits_pauses_nobody() {
    let model = pool(10);
    let (a, _ra) = running(&model, 0, 9, 4);
    let mut active = vec![a];
    // The request fills its last block this step, so it needs no new one.
    assert!(room(&model, &mut active, 6).is_empty());
    // One token on it does, and that block is no longer spare.
    active[0].seq.seq_len += 1;
    assert_eq!(room(&model, &mut active, 6).len(), 1);
}

#[test]
fn cached_blocks_go_before_a_running_request() {
    let model = pool(10);
    let (a, _ra) = running(&model, 0, 9, 4);
    model.free_blocks.store(2, Ordering::SeqCst);
    model.reclaimable.store(4, Ordering::SeqCst);
    assert!(room(&model, &mut vec![a], 6).is_empty());
}

#[test]
fn a_model_without_a_block_pool_pauses_nobody() {
    let model = PreemptStubModel::default();
    let (a, _ra) = active_seq(0, 3);
    assert!(room(&model, &mut vec![a], 100).is_empty());
}

#[test]
fn a_resume_leaves_the_loading_prompts_their_blocks() {
    for (owed, back) in [(0, 1), (7, 1), (8, 0)] {
        let model = pool(10);
        let (mut a, _rx) = active_seq(0, 4);
        a.seq.tokens = vec![7; 20]; // 2 blocks, and one to grow
        let mut parked = vec![preempt_requeue(&model, a)];
        let mut active = Vec::new();
        resume_preempted_seqs(&model, &mut active, &mut parked, 8, 16, REBUILD, owed);
        assert_eq!(active.len(), back, "owed {owed}");
    }
}

/// xorshift: a case is reproduced by its number.
struct Rand(u64);
impl Rand {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn resume(
    model: &PreemptStubModel,
    t: &mut Tick,
    swapped: &mut Vec<SwappedSeq>,
    parked: &mut Vec<PreemptedSeq>,
    spill: &mut Option<KvSpillManager>,
) {
    let owed = owed_to_prefills(model, &t.prefilling, 16, false);
    resume_parked(
        model,
        &mut t.active,
        swapped,
        parked,
        spill.as_mut(),
        8,
        16,
        REBUILD,
        owed,
    );
}

/// The scheduler loop's order of phases over a pool that is too small for all
/// requests at once, though big enough for each: prompts of several one-block
/// chunks, prompt-only admission, swap space that is off, short or ample, and
/// callers that hang up while loading.
fn case(seed: u64) {
    let mut r = Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let total = 6 + r.below(30);
    let model = pool(total);
    let dir = tempfile::tempdir().unwrap();
    let mut spill =
        (r.below(3) > 0).then(|| KvSpillManager::new(dir.path().to_path_buf(), 1 << 20).unwrap());
    let mut waiting: Vec<_> = (0..2 + r.below(4))
        .map(|_| {
            let prompt = 1 + r.below((total - 3) * 16);
            let reply = 1 + r.below((total - 2) * 16 - prompt);
            (prompt, reply)
        })
        .collect();
    // Tokens per step: one, or a whole block so that every step needs one.
    let stride = [1, 16][r.below(2)];
    let mut rxs = Vec::new();
    let mut t = Tick::new(&model, false, false);
    let (mut swapped, mut parked): (Vec<SwappedSeq>, Vec<PreemptedSeq>) = Default::default();
    let mut replies = std::collections::HashMap::new();

    for tick in 0.. {
        assert!(tick < 20_000, "case {seed}: a request waits forever");
        // Prompt-only admission (`ATLAS_KV_ADMIT_WATERMARK=0`), as the gate.
        let held: usize = (t.active.iter().map(|a| a.seq.seq_len + 1))
            .chain(t.prefilling.iter().map(|p| p.prompt_tokens.len()))
            .chain(swapped.iter().map(|s| s.seq_len + 1))
            .chain(parked.iter().map(|p| p.tokens.len() + 1))
            .map(|n| blocks_for_tokens(n, 16))
            .sum();
        let fits = waiting
            .last()
            .is_some_and(|w| held == 0 || held + blocks_for_tokens(w.0, 16) <= total);
        let new = (fits && r.below(4) == 0).then(|| waiting.pop().unwrap());
        let nothing_runs = t.active.is_empty() && t.prefilling.is_empty();
        if new.is_none() && nothing_runs && swapped.is_empty() && parked.is_empty() {
            if waiting.is_empty() {
                break;
            }
            continue;
        }

        let owed = owed_to_prefills(&model, &t.prefilling, 16, false)
            + new.map_or(0, |(prompt, _)| blocks_for_tokens(prompt, 16));
        if new.is_some() || !t.prefilling.is_empty() {
            make_room(
                &model,
                &mut t.active,
                owed,
                0,
                spill.as_mut(),
                &mut swapped,
                &mut parked,
                16,
            );
        }
        let mut reqs = Vec::new();
        if let Some((prompt, reply)) = new {
            let (req, rx) = request(prompt);
            replies.insert(prompt, reply);
            rxs.push(Some(rx));
            reqs.push(req);
        }
        t.admit(reqs);
        if !t.prefilling.is_empty() && r.below(40) == 0 {
            // Some caller hangs up; a running or parked one is dropped at
            // its own next check.
            let i = r.below(rxs.len());
            rxs[i] = None;
        }
        t.step();
        t.active.retain_mut(|a| {
            let gone = a.sink.receiver_closed();
            if gone {
                model.free_sequence(&mut a.seq).unwrap();
            }
            !gone
        });

        // An idle tick resumes before it decodes.
        if t.active.is_empty() {
            resume(&model, &mut t, &mut swapped, &mut parked, &mut spill);
        }
        // A decode step: a block for whoever fills one, pausing as it must.
        let need = |active: &[ActiveSeq]| -> usize {
            (active.iter())
                .map(|a| blocks_for_tokens(a.seq.seq_len, 16) - a.seq.block_table.len())
                .sum()
        };
        while need(&t.active) > model.num_free_blocks() {
            assert!(t.active.len() > 1, "case {seed}: a lone request would fail");
            let v = choose_decode_victim(&model, &t.active, spill.is_some()).unwrap();
            park_running(
                &model,
                &mut t.active,
                v,
                spill.as_mut(),
                &mut swapped,
                &mut parked,
            );
        }
        for a in &mut t.active {
            let blocks = blocks_for_tokens(a.seq.seq_len, 16);
            assert!(model.take_blocks(&mut a.seq, blocks));
            a.seq.tokens.extend(std::iter::repeat_n(7, stride));
            a.seq.seq_len += stride;
            a.output_tokens.extend(std::iter::repeat_n(7, stride));
        }
        t.active.retain_mut(|a| {
            let prompt = a.seq.seq_len + 1 - a.output_tokens.len();
            let done = a.output_tokens.len() > replies[&prompt];
            if done {
                model.free_sequence(&mut a.seq).unwrap();
            }
            !done
        });
        resume(&model, &mut t, &mut swapped, &mut parked, &mut spill);
    }
    assert_eq!(model.num_free_blocks(), total, "case {seed}: blocks leaked");
    for rx in rxs.iter_mut().flatten() {
        assert!(
            !matches!(rx.try_recv(), Ok(Err(_))),
            "case {seed}: a request failed"
        );
    }
}

#[test]
fn nobody_fails_or_waits_forever() {
    (1..=2_000).for_each(case);
}
