// SPDX-License-Identifier: AGPL-3.0-only

//! `thinking_rows_raw`: when the grammarless GPU-argmax verify arm may serve
//! a greedy span inside `<think>` — only when no pipeline stage can act on it
//! (no forced `</think>` injector, no watchdog, the thinking budget out of
//! reach for the whole span, and no non-final EOS implicitly closing think
//! under `honor_eos_inside_thinking`).

use super::selection::{fast, thinking_rows_raw};
use super::selection_io::CopyFailurePolicy;
use crate::scheduler::cancel_test_model::TestModel;
use crate::scheduler::logit_processors::LogitsContext;
use crate::scheduler::sched_ctx::SchedCtx;
use crate::scheduler::test_support::{GRAMMAR_EOS, THINK_END, THINK_START, test_seq};
use crate::scheduler::types::ActiveSeq;

const EOS_TOK: u32 = 151645;
const TOOL_START: u32 = 151657;

/// A greedy, grammarless sequence `inside_thinking` with the reasoning floor
/// already behind it (the A4 `</think>` bias is a live stage below
/// `min_reasoning_floor`, so `thinking_tokens` starts past 16).
fn thinking_seq() -> ActiveSeq {
    let (mut a, rx) = test_seq(vec![300, 301], 400, None, 40);
    std::mem::forget(rx);
    a.finished = false;
    a.min_tokens = 0;
    a.enable_thinking = true;
    a.inside_thinking = true;
    a.think_start_token = Some(THINK_START);
    a.think_end_token = Some(THINK_END);
    a.tool_call_start_token = Some(TOOL_START);
    a.thinking_tokens = 40;
    a
}

fn ctx(s: &SchedCtx) -> LogitsContext<'_> {
    s.verify_logits_ctx(Some(THINK_END), Some(THINK_START), Some(TOOL_START), None)
}

/// Watchdog-quiet context: `disable_watchdogs` masks both auto-watchdogs.
fn quiet_ctx(s: &SchedCtx) -> LogitsContext<'_> {
    let mut c = ctx(s);
    c.sampling.disable_watchdogs = true;
    c
}

#[test]
fn admits_quiet_span_with_room() {
    let s = SchedCtx::for_test();
    let a = thinking_seq();
    assert!(thinking_rows_raw(&a, &quiet_ctx(&s), &[100, 200, 300]));
    // A budget stays clear while the whole span fits under it.
    let mut b = thinking_seq();
    b.thinking_budget = Some(100);
    assert!(thinking_rows_raw(&b, &quiet_ctx(&s), &[1; 4]));
}

#[test]
fn rejects_force_end_thinking() {
    let s = SchedCtx::for_test();
    let mut a = thinking_seq();
    a.force_end_thinking = true;
    assert!(!thinking_rows_raw(&a, &quiet_ctx(&s), &[100]));
}

#[test]
fn watchdogs_gate_unless_disabled() {
    let s = SchedCtx::for_test();
    let a = thinking_seq();
    let mut c = ctx(&s);
    // Confidence early-stop reads logits and always blocks GPU argmax.
    c.watchdog.confidence_early_stop = true;
    c.watchdog.enable_think_loop_watchdog = false;
    assert!(!thinking_rows_raw(&a, &c, &[100]));
    // Think-loop watchdog only inspects token IDs on non-final stride rows:
    // a 1-row span or non-looping multi-row span stays on the GPU fast path.
    c.watchdog.confidence_early_stop = false;
    c.watchdog.enable_think_loop_watchdog = true;
    assert!(thinking_rows_raw(&a, &c, &[100]));
    assert!(thinking_rows_raw(&a, &c, &[100, 200, 300, 400]));
    // disable_watchdogs overrides both, including F2.
    c.watchdog.confidence_early_stop = true;
    c.sampling.disable_watchdogs = true;
    assert!(thinking_rows_raw(&a, &c, &[100]));
}

#[test]
fn think_loop_watchdog_blocks_only_when_non_final_row_triggers() {
    let s = SchedCtx::for_test();
    let mut c = ctx(&s);
    c.watchdog.confidence_early_stop = false;
    c.watchdog.enable_think_loop_watchdog = true;
    c.watchdog.think_loop_min_repeats = 3;

    // Build a 48-token history ending with 3x repeat of [10, 11, 12, 13].
    let mut a = thinking_seq();
    a.output_tokens = (1000u32..1036).collect();
    for _ in 0..3 {
        a.output_tokens.extend_from_slice(&[10, 11, 12, 13]);
    }
    // Row 0 advances thinking_tokens from 47 -> 48 (stride hit) and inspects
    // prior = 48 tokens (exact loop). Non-final row 0 would arm force_end_thinking
    // before row 1, so thinking_rows_raw must stand down.
    a.thinking_tokens = 47;
    assert!(!thinking_rows_raw(&a, &c, &[99, 100]));
    // Same history with k=1 (final row only): row 0 is already picked before commit,
    // so GPU argmax is still exact and emit_token arms force_end_thinking afterward.
    assert!(thinking_rows_raw(&a, &c, &[99]));

    // Loop completes mid-span: 2 repeats + 3 tokens in output_tokens, 4th token
    // arrives at argmax_ids[0], and row 1 lands on thinking_tokens=56 (stride hit).
    let mut b = thinking_seq();
    b.output_tokens = (1000u32..1040).collect();
    b.output_tokens
        .extend_from_slice(&[10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12]);
    b.thinking_tokens = 54;
    // row 0 -> 55 (not stride), row 1 -> 56 (stride, prior includes argmax_ids[0]=13 -> 3x loop!)
    assert!(!thinking_rows_raw(&b, &c, &[13, 99, 100]));
    // Non-looping argmax_ids[0]=777 breaks the repeat -> stays on GPU fast path.
    assert!(thinking_rows_raw(&b, &c, &[777, 99, 100]));
    // Loop hits only on final row (k=2 -> row 1 is final): safe for GPU fast path.
    assert!(thinking_rows_raw(&b, &c, &[13, 99]));
}

#[test]
fn budget_boundary_is_exact() {
    let s = SchedCtx::for_test();
    let mut a = thinking_seq();
    a.thinking_tokens = 40;
    a.thinking_budget = Some(44);
    // 40 + 4 == budget: the close lands inside the span — reject.
    assert!(!thinking_rows_raw(&a, &quiet_ctx(&s), &[1; 4]));
    // 40 + 3 < budget: the close stays out of reach — admit.
    assert!(thinking_rows_raw(&a, &quiet_ctx(&s), &[1; 3]));
}

#[test]
fn honor_eos_only_matters_before_the_last_row() {
    let s = SchedCtx::for_test();
    let a = thinking_seq();
    assert!(a.eos_tokens.contains(&EOS_TOK));
    let mut c = quiet_ctx(&s);
    c.watchdog.honor_eos_inside_thinking = true;
    // A non-final EOS would close thinking mid-span — reject.
    assert!(!thinking_rows_raw(&a, &c, &[EOS_TOK, 42]));
    // EOS at the final row is the span's own close — admit.
    assert!(thinking_rows_raw(&a, &c, &[42, EOS_TOK]));
    // Without the honor rule EOS rows change nothing — admit anywhere.
    c.watchdog.honor_eos_inside_thinking = false;
    assert!(thinking_rows_raw(&a, &c, &[EOS_TOK, 42]));
}

/// The end-to-end arm: an eligible inside-`<think>` span is served by the
/// GPU fast path — `host_logits = false` makes any D2H fall over, so
/// `Some(argmax_ids)` back proves the span never touched the host pipeline.
#[test]
fn fast_serves_eligible_think_span_on_gpu() {
    let s = SchedCtx::for_test();
    let model = TestModel {
        tokens: Vec::new(),
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    let mut a = thinking_seq();
    let c = quiet_ctx(&s);
    let ids = [100u32, 200, 300];
    let picks = fast(
        &model,
        &ids,
        &mut a,
        &c,
        0,
        CopyFailurePolicy::LegacyFallback,
    )
    .unwrap();
    assert_eq!(picks.as_deref(), Some(&ids[..]));
}

/// `</think>` (the think-end token) and `<tool_call>` inside thinking are
/// structural ids `raw_pick_masked` sends to the host — the arm stands down
/// and the span goes to the slow path (`None` from `fast`).
#[test]
fn fast_stands_down_on_structural_ids() {
    let s = SchedCtx::for_test();
    let model = TestModel {
        tokens: Vec::new(),
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    for ids in [&[100u32, THINK_END][..], &[100, TOOL_START][..]] {
        let mut a = thinking_seq();
        let c = quiet_ctx(&s);
        let picks = fast(
            &model,
            ids,
            &mut a,
            &c,
            0,
            CopyFailurePolicy::LegacyFallback,
        )
        .unwrap();
        assert!(picks.is_none(), "ids {ids:?} must not take the GPU arm");
    }
}

/// A span the watchdog or the injector could still act on stays on the slow
/// path even inside `<think>`.
#[test]
fn fast_stands_down_when_a_stage_can_act() {
    let s = SchedCtx::for_test();
    let model = TestModel {
        tokens: Vec::new(),
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    let ids = [100u32, 200];
    // Watchdogs live (defaults: confidence early-stop on).
    let mut a = thinking_seq();
    let c = ctx(&s);
    assert!(
        fast(
            &model,
            &ids,
            &mut a,
            &c,
            0,
            CopyFailurePolicy::LegacyFallback
        )
        .unwrap()
        .is_none()
    );
    // Forced `</think>` armed on a neutral greedy grammarless sequence:
    // the GPU fast path replays `ForcedThinkEndInjector` without reading logits,
    // deferring when not at a sentence boundary and recording `PickEffects`.
    let mut a = thinking_seq();
    a.force_end_thinking = true;
    let c = quiet_ctx(&s);
    let got = fast(
        &model,
        &ids,
        &mut a,
        &c,
        0,
        CopyFailurePolicy::LegacyFallback,
    )
    .unwrap();
    assert_eq!(got.as_deref(), Some(&ids[..]));
    // Applying the recorded PickEffects advances `sentence_defer_count` just like slow().
    assert_eq!(a.sentence_defer_count, 0);
    crate::scheduler::emit_step::PickEffects::apply(&mut a, ids[0]);
    assert_eq!(a.sentence_defer_count, 1);
    crate::scheduler::emit_step::PickEffects::apply(&mut a, ids[1]);
    assert_eq!(a.sentence_defer_count, 2);

    // Forced `</think>` armed with sentence boundary on token `ids[0]`:
    // row 0 defers (ticks defer count), row 1 injects `THINK_END`, row 2 continues post-think.
    let mut a2 = thinking_seq();
    a2.force_end_thinking = true;
    let mut c2 = quiet_ctx(&s);
    let mut bmask = vec![false; 512];
    bmask[100] = true;
    c2.boundary_mask = Some(std::sync::Arc::from(bmask));
    let ids3 = [100u32, 200, 300];
    let got2 = fast(
        &model,
        &ids3,
        &mut a2,
        &c2,
        0,
        CopyFailurePolicy::LegacyFallback,
    )
    .unwrap();
    assert_eq!(got2.as_deref(), Some(&[100u32, THINK_END, 300][..]));

    // Thinking budget hit mid-span (`thinking_tokens=40`, `budget=41`):
    // row 0 hits budget and arms `force_end_thinking`; row 1 sees boundary on 100 and injects `THINK_END`.
    let mut a3 = thinking_seq();
    a3.thinking_budget = Some(41);
    let got3 = fast(
        &model,
        &ids3,
        &mut a3,
        &c2,
        0,
        CopyFailurePolicy::LegacyFallback,
    )
    .unwrap();
    assert_eq!(got3.as_deref(), Some(&[100u32, THINK_END, 300][..]));
}

/// Outside `<think>` the arm's reach is unchanged: an ordinary greedy
/// grammarless span still takes the GPU path.
#[test]
fn fast_still_serves_outside_think() {
    let s = SchedCtx::for_test();
    let model = TestModel {
        tokens: Vec::new(),
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    let mut a = thinking_seq();
    a.inside_thinking = false;
    let c = ctx(&s);
    let ids = [100u32, 200];
    let picks = fast(
        &model,
        &ids,
        &mut a,
        &c,
        0,
        CopyFailurePolicy::LegacyFallback,
    )
    .unwrap();
    assert_eq!(picks.as_deref(), Some(&ids[..]));
}

/// A thinking sequence that also carries a compiled response-format grammar.
fn thinking_seq_with_grammar() -> ActiveSeq {
    use crate::api::GrammarSpec;
    use crate::scheduler::emit_step::compile_grammar_state;
    use crate::scheduler::test_support::grammar_engine;
    use crate::scheduler::types::ResponseSink;
    let mut a = thinking_seq();
    a.grammar_state = compile_grammar_state(
        &mut Some(grammar_engine()),
        &Some(GrammarSpec::JsonObject),
        &[GRAMMAR_EOS],
        true,
        None,
        Some(TOOL_START),
        &mut ResponseSink::Blocking(None),
    )
    .unwrap();
    a
}

/// The grammar arm inside `<think>`: the span is served by the GPU fast path
/// and the matcher is never touched (no bitmask fill, no speculative
/// `accept_token` advance).
#[test]
fn fast_serves_grammar_think_span_without_touching_matcher() {
    let s = SchedCtx::for_test();
    let model = TestModel {
        tokens: Vec::new(),
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    let mut a = thinking_seq_with_grammar();
    assert!(a.grammar_state.is_some());
    let before = a.grammar_state.as_ref().map(|gs| gs.num_history_steps());
    let mut c = quiet_ctx(&s);
    c.sampling.fast_greedy_grammar = true;
    let ids = [b'h' as u32, b'm' as u32, b'm' as u32];
    let picks = fast(
        &model,
        &ids,
        &mut a,
        &c,
        0,
        CopyFailurePolicy::LegacyFallback,
    )
    .unwrap();
    assert_eq!(picks.as_deref(), Some(&ids[..]));
    assert_eq!(
        before,
        a.grammar_state.as_ref().map(|gs| gs.num_history_steps()),
        "the matcher must not advance inside <think>"
    );
}

/// Same arm stands down on a structural id in the span and on a live
/// watchdog — either one keeps the span on the slow path.
#[test]
fn grammar_arm_stands_down_on_think_end_or_live_watchdogs() {
    let s = SchedCtx::for_test();
    let model = TestModel {
        tokens: Vec::new(),
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: None,
    };
    // THINK_END in the span: `raw_pick_masked` sends the row to the host.
    let mut a = thinking_seq_with_grammar();
    let mut c = quiet_ctx(&s);
    c.sampling.fast_greedy_grammar = true;
    let ids = [100u32, THINK_END];
    assert!(
        fast(
            &model,
            &ids,
            &mut a,
            &c,
            0,
            CopyFailurePolicy::LegacyFallback
        )
        .unwrap()
        .is_none()
    );
    // Live watchdogs (defaults) gate `thinking_rows_raw` — slow path.
    let mut a = thinking_seq_with_grammar();
    let mut c = ctx(&s);
    c.sampling.fast_greedy_grammar = true;
    let ids = [100u32, 200];
    assert!(
        fast(
            &model,
            &ids,
            &mut a,
            &c,
            0,
            CopyFailurePolicy::LegacyFallback
        )
        .unwrap()
        .is_none()
    );
}
