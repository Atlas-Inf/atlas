// SPDX-License-Identifier: AGPL-3.0-only

//! What is kept beside `output_tokens` must match it token for token: the
//! logprobs, the grammar's history and the generation budget.

use super::process_decode_logits;
use crate::api::TokenLogprobs;
use crate::api::inference_types::StreamEvent;
use crate::grammar::GrammarState;
use crate::scheduler::cancel_test_model::{SCRIPT, Script, TestModel};
use crate::scheduler::emit_step::emit_token;
use crate::scheduler::rollback::{RollbackOutcome, rollback_to_boundary};
use crate::scheduler::sched_ctx::SchedCtx;
use crate::scheduler::test_support::{GRAMMAR_VOCAB, grammar_engine, test_seq};
use crate::scheduler::types::{ActiveSeq, ResponseSink};
use spark_runtime::gpu::DevicePtr;

const END: u32 = 101;
const CLOSE: u32 = b'x' as u32;

fn model() -> TestModel {
    TestModel {
        tokens: vec![],
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    }
}

/// A run that picks the raw top token, past every mask.
fn sched() -> SchedCtx {
    let mut levers = crate::scheduler::levers::SchedLevers::defaults();
    levers.force_temp_zero = true;
    let mut sched = SchedCtx::for_test();
    sched.levers = std::sync::Arc::new(levers);
    sched
}

/// A live blocking sequence after `output` (the response receiver is leaked:
/// a dropped one reads as a client disconnect).
fn seq(output: Vec<u32>, remaining: usize) -> ActiveSeq {
    let (mut a, rx) = test_seq(output, remaining, None, 400);
    std::mem::forget(rx);
    a.finished = false;
    a.think_ended = true;
    a.min_tokens = 0;
    a.eos_tokens = vec![END];
    a.tools_present = true;
    a.tool_call_end_token = Some(CLOSE);
    a
}

/// Decode `tok` through the plain path.
fn decode(a: ActiveSeq, tok: u32, sched: &SchedCtx) -> ActiveSeq {
    let mut row = vec![0.0; GRAMMAR_VOCAB];
    row[tok as usize] = 5.0;
    SCRIPT.with(|s| {
        *s.borrow_mut() = Some(Script {
            rows: vec![row],
            cursor: 0,
        })
    });
    let mut rows = vec![a];
    process_decode_logits(
        &model(),
        &mut rows,
        DevicePtr::NULL,
        std::time::Instant::now(),
        None,
        None,
        None,
        Some(CLOSE),
        false,
        sched,
    );
    rows.pop().unwrap()
}

fn lp(token_id: u32) -> TokenLogprobs {
    TokenLogprobs {
        token_id,
        logprob: -1.0,
        top: vec![],
    }
}

fn logprob_ids(a: &ActiveSeq) -> Vec<u32> {
    a.logprobs_data.iter().map(|l| l.token_id).collect()
}

/// A JSON matcher inside an open string, and the tokens that led there.
fn open_string() -> (GrammarState, Vec<u32>) {
    let mut engine = grammar_engine();
    let compiled = engine.compile_json_grammar().unwrap();
    let mut gs = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    let output = vec![b'{' as u32, b'"' as u32];
    assert!(output.iter().all(|&t| gs.accept_token(t)));
    (gs, output)
}

#[test]
fn a_discarded_end_token_leaves_no_logprob_in_plain_decode() {
    let mut a = seq(vec![], 20);
    a.top_logprobs = Some(1);
    a.min_tokens = 5;
    let sched = sched();
    for tok in [41, END, 42] {
        a = decode(a, tok, &sched);
    }
    assert_eq!(a.output_tokens, [41, 42]);
    assert_eq!(logprob_ids(&a), [41, 42]);
}

#[test]
fn a_discarded_end_token_leaves_no_logprob_in_speculative_decode() {
    let mut a = seq(vec![], 20);
    a.min_tokens = 5;
    for tok in [41, END, 42] {
        emit_token(&mut a, tok, Some(lp(tok)), &sched());
    }
    assert_eq!(a.output_tokens, [41, 42]);
    assert_eq!(logprob_ids(&a), [41, 42]);
}

#[test]
fn a_streamed_token_never_carries_another_tokens_logprobs() {
    let mut a = seq(vec![], 20);
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    a.sink = ResponseSink::Streaming(tx);
    emit_token(&mut a, 41, Some(lp(41)), &sched());
    emit_token(&mut a, 42, None, &sched());
    assert!(matches!(
        rx.try_recv(),
        Ok(StreamEvent::TokenWithLogprobs(41, l)) if l.token_id == 41
    ));
    assert!(matches!(rx.try_recv(), Ok(StreamEvent::Token(42))));
}

#[test]
fn a_rollback_drops_the_logprobs_of_the_dropped_tokens() {
    let mut a = seq((1000..1020).collect(), 20);
    a.logprobs_data = a.output_tokens.iter().map(|&t| lp(t)).collect();
    let mut sched = sched();
    let mut mask = vec![false; GRAMMAR_VOCAB];
    mask[1005] = true;
    sched.masks.boundary = Some(mask.into());
    let outcome = rollback_to_boundary(&mut a, 4, &model(), &sched, 0);
    assert!(matches!(
        outcome,
        RollbackOutcome::RolledBack { dropped: 14 }
    ));
    assert_eq!(logprob_ids(&a), a.output_tokens);
}

#[test]
fn a_tool_call_closed_by_the_last_budgeted_token_ends_the_reply() {
    let a = decode(seq(vec![41], 1), CLOSE, &sched());
    assert_eq!(a.output_tokens, [41, CLOSE]);
    assert!(a.finished, "max_tokens is spent");
    let a = decode(seq(vec![41], 2), CLOSE, &sched());
    assert!(!a.finished, "a tool turn goes on past a closed call");
}

#[test]
fn the_grammar_reads_a_tool_call_close_once() {
    let (gs, output) = open_string();
    let mut a = seq(output, 20);
    a.grammar_state = Some(gs);
    let a = decode(a, CLOSE, &sched());
    let steps = a.grammar_state.as_ref().unwrap().num_history_steps();
    assert_eq!(steps, a.output_tokens.len());
}

/// The prose budget fires on a token the grammar has read and the output
/// never gets: the rollback must take it back too.
#[test]
fn a_prose_rollback_leaves_the_grammar_at_the_boundary() {
    let (gs, output) = open_string();
    let mut a = seq(output, 400);
    a.grammar_state = Some(gs);
    a.tool_request = true;
    let mut sched = sched();
    sched.watchdog.max_inter_tool_prose = 100;
    let mut mask = vec![false; GRAMMAR_VOCAB];
    mask[b'.' as usize] = true;
    sched.masks.boundary = Some(mask.into());
    for i in 0..101u32 {
        let tok = if i == 10 { b'.' as u32 } else { 97 + i % 23 };
        a = decode(a, tok, &sched);
    }
    assert_eq!(a.rollback_count, 1);
    assert_eq!(a.output_tokens.len(), 13);
    let steps = a.grammar_state.as_ref().unwrap().num_history_steps();
    assert_eq!(steps, a.output_tokens.len());
}
