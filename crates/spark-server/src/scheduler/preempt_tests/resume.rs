// SPDX-License-Identifier: AGPL-3.0-only

//! Requeue → resume round-trip tests. Split from `preempt_tests.rs` (500-LoC cap).

use super::*;

#[test]
fn buffered_disconnect_drops_parked_history_without_reprefill() {
    let model = PreemptStubModel {
        total_blocks: 100,
        free_blocks: AtomicUsize::new(100),
        ..Default::default()
    };
    let (a, rx) = active_seq(3, 6);
    let mut parked = vec![preempt_requeue(&model, a)];
    drop(rx);
    let mut active = vec![];
    resume_preempted_seqs(&model, &mut active, &mut parked, 8, 16);
    assert!(parked.is_empty());
    assert!(active.is_empty());
    assert!(model.prefilled.lock().unwrap().is_empty());
    assert_eq!(*model.freed_slots.lock().unwrap(), vec![3]);
}

#[test]
fn buffered_disconnect_removes_spill_without_restoration() {
    let model = PreemptStubModel::default();
    let (a, rx) = active_seq(3, 6);
    let dir = tempfile::tempdir().unwrap();
    let mut spill = KvSpillManager::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
    let saved = match spill_out_sequence(&model, a, &mut spill) {
        Ok(saved) => saved,
        Err((_active, error)) => panic!("spill failed: {error:#}"),
    };
    let swap_id = saved.swap_id;
    assert!(spill.open_file(swap_id).is_ok());
    drop(rx);
    let mut parked = vec![saved];
    super::super::preempt::discard_disconnected_swapped(&mut parked, &mut spill);
    assert!(parked.is_empty());
    assert!(spill.open_file(swap_id).is_err());
    assert_eq!(*model.freed_slots.lock().unwrap(), vec![3]);
}

#[test]
fn buffered_disconnect_keeps_failed_spill_cleanup_for_retry() {
    let model = PreemptStubModel::default();
    let (a, rx) = active_seq(3, 6);
    let dir = tempfile::tempdir().unwrap();
    let mut spill = KvSpillManager::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
    let saved = match spill_out_sequence(&model, a, &mut spill) {
        Ok(saved) => saved,
        Err((_active, error)) => panic!("spill failed: {error:#}"),
    };
    let file = std::fs::read_dir(dir.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    std::fs::create_dir(&file).unwrap(); // remove_file must fail on a directory.
    drop(rx);
    let mut parked = vec![saved];
    super::super::preempt::discard_disconnected_swapped(&mut parked, &mut spill);
    assert_eq!(parked.len(), 1, "retain cleanup ownership on I/O failure");
    std::fs::remove_dir(&file).unwrap();
    std::fs::write(&file, bytes).unwrap();
    super::super::preempt::discard_disconnected_swapped(&mut parked, &mut spill);
    assert!(
        parked.is_empty(),
        "retry cleanup when the file is removable"
    );
    assert_eq!(*model.freed_slots.lock().unwrap(), vec![3]);
}

// ── requeue → resume round trip ──────────────────────────────────────────

#[test]
fn resume_reprefills_exact_history_and_preserves_stream_state() {
    let model = PreemptStubModel::default();
    let (mut a, _rx) = active_seq(3, 6);
    a.disable_mtp = true;
    let last_token = a.last_token;
    let out_before = a.output_tokens.clone();
    let remaining_before = a.remaining;
    let history = a.seq.tokens.clone();

    let p = preempt_requeue(&model, a);
    assert_eq!(p.tokens, history);
    assert_eq!(*model.freed_slots.lock().unwrap(), vec![3]);

    let resumed = resume_preempted_seq(&model, p).expect("resume succeeds");
    // The re-prefill processed EXACTLY the retained history — the pending
    // last_token is decoded next, not re-prefilled and never re-emitted.
    assert_eq!(*model.prefilled.lock().unwrap(), vec![history.clone()]);
    assert_eq!(resumed.seq.tokens, history);
    assert_eq!(resumed.seq.seq_len, history.len());
    assert_eq!(resumed.last_token, last_token);
    assert_eq!(resumed.output_tokens, out_before);
    assert_eq!(resumed.remaining, remaining_before);
    assert!(resumed.disable_mtp);
    assert!(resumed.seq.disable_mtp);
    assert!(!resumed.finished);
    // Starvation guard armed.
    assert_eq!(
        resumed.preempt_immune_until_tokens,
        out_before.len() + PREEMPT_IMMUNITY_TOKENS
    );
}

#[test]
fn swap_resume_restores_native_only_sequence_fence() {
    let model = PreemptStubModel::default();
    let (mut a, _rx) = active_seq(3, 6);
    a.disable_mtp = true;
    let dir = std::env::temp_dir().join(format!(
        "atlas_preempt_swap_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut spill = KvSpillManager::new(dir, 1024 * 1024).unwrap();
    let swapped = match spill_out_sequence(&model, a, &mut spill) {
        Ok(swapped) => swapped,
        Err((_active, error)) => panic!("swap out failed: {error:#}"),
    };
    let resumed = resume_swapped_seq(&model, swapped, &mut spill).unwrap();
    assert!(resumed.disable_mtp);
    assert!(resumed.seq.disable_mtp);
}

/// A JSON grammar that has accepted `{"a"`.
fn half_a_json_object() -> crate::grammar::GrammarState {
    let mut engine = crate::scheduler::test_support::grammar_engine();
    let schema = r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}"#;
    let compiled = engine.compile_json_schema(schema).unwrap();
    let mut state = crate::grammar::GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    for b in br#"{"a""# {
        assert!(state.accept_token(u32::from(*b)));
    }
    state
}

/// When the pool runs dry and every request is a tool call, one of them is
/// paused and the rest go on; none is failed.
#[test]
fn a_batch_of_tool_calls_survives_an_empty_pool() {
    let dir = tempfile::tempdir().unwrap();
    for swap in [false, true] {
        let model = PreemptStubModel::failing(1);
        let (mut a0, _r0) = active_seq(0, 7);
        let (mut a1, _r1) = active_seq(1, 3);
        a0.grammar_state = Some(half_a_json_object());
        a1.grammar_state = Some(half_a_json_object());
        let mut active = vec![a0, a1];
        let (mut swapped, mut preempted) = (Vec::new(), Vec::new());
        let mut spill = KvSpillManager::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        let spill = swap.then_some(&mut spill);
        let logits =
            decode_batch_with_preemption(&model, &mut active, spill, &mut swapped, &mut preempted);
        assert!(logits.is_some(), "swap={swap}");
        assert_eq!(active.len(), 1, "swap={swap}");
        assert_eq!(
            (swapped.len(), preempted.len()),
            (swap as usize, !swap as usize)
        );
        let grammar = match (swapped.pop(), preempted.pop()) {
            (Some(s), _) => s.a.grammar_state,
            (_, Some(p)) => resume_preempted_seq(&model, p).unwrap().grammar_state,
            _ => None,
        };
        assert!(grammar.unwrap().accept_token(u32::from(b':')));
    }
}

/// A swap to disk is a pause: the request comes back with the settings and the
/// place in its reply it left with.
#[test]
fn a_swapped_request_comes_back_as_it_left() {
    let model = PreemptStubModel::default();
    let (mut a, _rx) = active_seq(3, 6);
    a.grammar_state = Some(half_a_json_object());
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    a.cancel_flag = Some(cancel.clone());
    a.lz_penalty = 0.4;
    a.repetition_penalty_window = 64;
    a.inside_tool_body = true;
    a.tool_body_streak_tokens = 9;
    a.inside_parameter_body = true;
    a.param_body_chars_emitted = 12;
    a.content_started = true;
    a.content_tokens = 5;
    a.prose_tokens_since_last_tool = 5;
    a.pending_drafts = vec![1, 2];
    let (history, output, last) = (a.seq.tokens.clone(), a.output_tokens.clone(), a.last_token);

    let dir = tempfile::tempdir().unwrap();
    let mut spill = KvSpillManager::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
    let Ok(swapped) = spill_out_sequence(&model, a, &mut spill) else {
        panic!("swap out failed");
    };
    let mut b = resume_swapped_seq(&model, swapped, &mut spill).unwrap();

    assert_eq!(b.seq.tokens, history);
    assert_eq!((b.output_tokens.clone(), b.last_token), (output, last));
    assert_eq!((b.lz_penalty, b.repetition_penalty_window), (0.4, 64));
    assert!(b.inside_tool_body && b.inside_parameter_body && b.content_started);
    let counts = (b.tool_body_streak_tokens, b.param_body_chars_emitted);
    assert_eq!(counts, (9, 12));
    assert_eq!((b.content_tokens, b.prose_tokens_since_last_tool), (5, 5));
    // Its grammar goes on from the middle of the object.
    let grammar = b.grammar_state.as_mut().unwrap();
    assert!(!grammar.accept_token(u32::from(b'{')));
    assert!(grammar.accept_token(u32::from(b':')));
    // Cancelling the request still reaches it.
    cancel.store(true, Ordering::SeqCst);
    assert!(b.cancel_flag.as_ref().unwrap().load(Ordering::SeqCst));
    // Drafts were for the step it was taken out of.
    assert!(b.pending_drafts.is_empty());
    let immune = b.output_tokens.len() + PREEMPT_IMMUNITY_TOKENS;
    assert_eq!(b.preempt_immune_until_tokens, immune);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

/// A swap file that cannot be read back ends the request: its client is told,
/// and the sequence allocated for it is freed.
#[test]
fn a_failed_swap_in_tells_the_client_and_frees_the_sequence() {
    let model = PreemptStubModel::default();
    let (a, mut rx) = active_seq(3, 6);
    let dir = tempfile::tempdir().unwrap();
    let mut spill = KvSpillManager::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
    let Ok(swapped) = spill_out_sequence(&model, a, &mut spill) else {
        panic!("swap out failed");
    };
    for file in std::fs::read_dir(dir.path()).unwrap() {
        std::fs::remove_file(file.unwrap().path()).unwrap();
    }
    assert!(resume_swapped_seq(&model, swapped, &mut spill).is_err());
    let told = rx.try_recv().expect("the client is told");
    let Err(told) = told else {
        panic!("an error, not a reply");
    };
    assert!(told.to_string().contains("swap-in failed"), "{told:#}");
    // Slot 3 at the swap out, slot 0 for the sequence that failed to restore.
    assert_eq!(*model.freed_slots.lock().unwrap(), vec![3, 0]);
}

#[test]
fn resume_loop_gates_on_blocks_and_reclaims_from_prefix_cache() {
    let model = PreemptStubModel {
        total_blocks: 100,
        free_blocks: AtomicUsize::new(0),
        reclaimable: AtomicUsize::new(50),
        ..Default::default()
    };
    let (a, _rx) = active_seq(0, 4);
    let p = {
        let mut history_seq = a;
        history_seq.seq.tokens = (0..32).collect(); // 32-token history
        preempt_requeue(&model, history_seq)
    };
    let mut preempted = vec![p];
    let mut active = Vec::new();
    // block_size 16 → needs 32/16+1 = 3 blocks (+1 headroom = 4): free 0,
    // but 50 reclaimable → the loop must ASK the prefix cache and resume.
    resume_preempted_seqs(&model, &mut active, &mut preempted, 8, 16);
    assert_eq!(active.len(), 1);
    assert!(preempted.is_empty());

    // With nothing free AND nothing reclaimable, it stays parked (no error).
    let model2 = PreemptStubModel {
        total_blocks: 100,
        ..Default::default()
    };
    let (a2, mut rx2) = active_seq(0, 4);
    let p2 = preempt_requeue(&model2, a2);
    let mut preempted2 = vec![p2];
    let mut active2 = Vec::new();
    resume_preempted_seqs(&model2, &mut active2, &mut preempted2, 8, 16);
    assert!(active2.is_empty());
    assert_eq!(preempted2.len(), 1);
    assert!(matches!(
        rx2.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
}

/// A parked request rejoins running ones only when all of them have room to
/// go on: otherwise the pool runs dry at the next step and it goes straight
/// back out, over and over. Alone it rejoins as soon as it fits.
#[test]
fn a_parked_request_waits_for_room_to_grow() {
    // Two requests, 64 tokens each, in blocks of 16: 2 * (4 + 1).
    let (blocks, room) = (3, 10);
    for swap in [false, true] {
        for (running, free, back) in [
            (1, blocks, false),
            (1, blocks + room - 1, false),
            (1, blocks + room, true),
            // The rebuild path keeps one block for a lone request.
            (0, blocks + usize::from(!swap), true),
        ] {
            let model = PreemptStubModel {
                total_blocks: 100,
                free_blocks: AtomicUsize::new(free),
                ..Default::default()
            };
            let (other, _rx0) = active_seq(1, 4);
            let mut active: Vec<_> = Some(other).into_iter().take(running).collect();
            let (mut a, _rx) = active_seq(0, 4);
            a.seq.tokens = (0..32).collect();
            if swap {
                let dir = tempfile::tempdir().unwrap();
                let mut spill = KvSpillManager::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
                let Ok(mut parked) = spill_out_sequence(&model, a, &mut spill) else {
                    panic!("swap out failed");
                };
                parked.num_blocks = blocks;
                let mut parked = vec![parked];
                resume_swapped_seqs(&model, &mut active, &mut parked, &mut spill, 8, 16);
            } else {
                let mut parked = vec![preempt_requeue(&model, a)];
                resume_preempted_seqs(&model, &mut active, &mut parked, 8, 16);
            }
            let case = (swap, running, free);
            assert_eq!(active.len(), running + usize::from(back), "{case:?}");
        }
    }
}

#[test]
fn resume_loop_errors_out_a_sequence_that_can_never_fit() {
    let model = PreemptStubModel {
        total_blocks: 2, // pool smaller than the history
        ..Default::default()
    };
    let (a, mut rx) = active_seq(0, 4);
    let p = {
        let mut s = a;
        s.seq.tokens = (0..64).collect();
        preempt_requeue(&model, s)
    };
    let mut preempted = vec![p];
    let mut active = Vec::new();
    resume_preempted_seqs(&model, &mut active, &mut preempted, 8, 16);
    assert!(preempted.is_empty() && active.is_empty());
    // The client is told, not left hanging forever.
    assert!(rx.try_recv().expect("error delivered").is_err());
}

#[test]
fn spill_pool_runs_only_for_models_that_resume_a_swap() {
    let resumable = PreemptStubModel::default();
    assert!(spill_pool_enabled(&resumable, 3));
    assert!(!spill_pool_enabled(&resumable, 0));
    // The trait default, which TransformerModel also reports for a GLM
    // semantic-index cache: its spill image carries no index pools or tails,
    // so a swapped-in sequence would select over another owner's keys.
    // Admission then waits for blocks and decode preemption requeues.
    let cannot = super::super::cancel_test_model::TestModel {
        tokens: vec![],
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    assert!(!spill_pool_enabled(&cannot, 3));
}
