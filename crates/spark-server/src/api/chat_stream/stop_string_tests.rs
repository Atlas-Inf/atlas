// SPDX-License-Identifier: AGPL-3.0-only
//! A streamed reply ends like a blocking one while the tool-call detector is
//! running: same text and calls when a stop string cuts it, no call sent
//! twice, and no generation past a cut.

use super::*;
use crate::api::chat_blocking::{cut_to_client, decode_response_text, stop_match_corrected};
use crate::api::chat_blocking_choice::build_choice_message;
use crate::api::chat_stream::handle_done::handle_done;
use crate::api::inference_impl::stop_watch;

const LESS_THAN: u32 = 30;
const BASIC: u32 = 54;
const PERIOD_NEWLINE: u32 = 55;
const BARE_CALL: [u32; 2] = [56, 57];
const END_OF_TURN: u32 = 22;
const NO_STOP: &str = "never there";

#[derive(Debug, PartialEq)]
struct Reply {
    text: String,
    calls: Vec<(String, serde_json::Value)>,
    stop: Option<String>,
    finish: ir::FinishReason,
}

/// Text without its whitespace: the blocking reply trims around calls.
fn squeezed(text: &str) -> String {
    text.split_whitespace().collect()
}

fn stopping_at(stop: &str) -> ir::ChatRequest {
    let mut request = request();
    request.stop = vec![stop.to_string()];
    request
}

fn streamed(app: &Arc<AppState>, tokens: &[u32], stop: &str, end: &str) -> Reply {
    let (ctx, mut state, mut deltas) =
        stream_for_request(app.clone(), true, tokens.to_vec(), stopping_at(stop));
    deltas.extend(handle_done(
        &mut state,
        &ctx,
        end.into(),
        tokens.len(),
        1.0,
        1.0,
        0,
        0,
        0,
    ));
    let (mut text, mut calls) = (String::new(), Vec::new());
    let (mut matched, mut finish) = (None, ir::FinishReason::Error);
    for delta in deltas {
        match delta {
            ir::StreamDelta::Content { text: piece, .. } => text.push_str(&piece),
            ir::StreamDelta::ToolCallStart { name, .. } => calls.push((name, String::new())),
            ir::StreamDelta::ToolCallArgs { fragment, .. } => {
                calls.last_mut().unwrap().1.push_str(&fragment)
            }
            ir::StreamDelta::Finish {
                matched_stop,
                reason,
                ..
            } => (matched, finish) = (matched_stop, reason),
            _ => {}
        }
    }
    Reply {
        text: squeezed(&text),
        calls: calls
            .into_iter()
            .map(|(name, args)| (name, serde_json::from_str(&args).unwrap_or_default()))
            .collect(),
        stop: matched,
        finish,
    }
}

fn blocking(app: &Arc<AppState>, tokens: &[u32], stop: &str, end: &str) -> Reply {
    let request = stopping_at(stop);
    let mut watch = stop_watch(app, &request.stop).unwrap();
    // The scheduler ends the reply on the token that completes the stop.
    let hit = (1..=tokens.len()).find(|&n| watch.hit(&tokens[..n], !tokens[..n].contains(&END)));
    let mut response = response(tokens[..hit.unwrap_or(tokens.len())].to_vec());
    response.stop_matched = hit.is_some();
    response.finish_reason = if hit.is_some() { "stop" } else { end }.into();
    if hit.is_none() && end == "stop" {
        // It keeps the end token too; the stream never sees that one.
        response.output_tokens.push(END_OF_TURN);
    }
    let (reasoning, text) = decode_response_text(app, &response, true, true, false);
    let (reasoning, text, matched) = cut_to_client(&response, &request.stop, true, reasoning, text);
    let choice = build_choice_message(app, &request, &response, reasoning, text, true, None, 0);
    Reply {
        text: squeezed(&choice.content.unwrap_or_default()),
        calls: choice
            .tool_calls
            .into_iter()
            .map(|call| (call.name, call.arguments))
            .collect(),
        finish: stop_match_corrected(choice.finish_reason, matched.is_some()),
        stop: matched,
    }
}

fn qwen() -> Arc<AppState> {
    app_for_model("qwen4_exp", tool_parser::ToolCallFormat::Qwen3Coder)
}

/// The detector holds a last `c` back (it may open `call:`), and a stop string
/// that ends the next token must not send that token's text ahead of it.
#[test]
fn text_before_a_stop_string_keeps_its_order() {
    let reply = streamed(&qwen(), &[1, END, BASIC, PERIOD_NEWLINE], "\n", "stop");
    assert_eq!(reply.text, "basic.");
    assert_eq!(reply.stop.as_deref(), Some("\n"));
}

/// The last bytes of `</tool_call>` may still be held for the stop string.
#[test]
fn a_call_that_ends_the_reply_is_sent_when_stop_strings_are_set() {
    let reply = streamed(&qwen(), &[1, END, TOOL, 31, 11], NO_STOP, "stop");
    assert_eq!(reply.calls.len(), 1, "{reply:?}");
    assert_eq!(reply.finish, ir::FinishReason::ToolCalls);
}

/// A stop string or the token limit inside a call: the call goes out with all
/// its arguments or not at all, and never as text.
#[test]
fn a_call_that_was_cut_off_is_sent_whole_or_not_at_all() {
    let call = [1, END, TOOL, 31, 11];
    for (tokens, stop, calls) in [
        (&call[..], "Oslo", 0),
        (&call[..], "</parameter>", 0),
        (&call[..], "</function>", 0),
        (&call[..], "</tool_call>", 1),
        (&call[..3], NO_STOP, 0),
        (&call[..4], NO_STOP, 1),
    ] {
        let live = streamed(&qwen(), tokens, stop, "length");
        assert_eq!(live.calls.len(), calls, "stop={stop:?} {live:?}");
        assert_eq!(live.text, "", "stop={stop:?}");
        let whole = blocking(&qwen(), tokens, stop, "length");
        assert_eq!(live, whole, "stop={stop:?}");
    }
}

/// Without the tool guard (the default) a call streams as it is written, so
/// part of it may be out when the reply is cut. It must not be completed.
#[test]
fn a_call_that_was_cut_off_while_streaming_is_left_open() {
    let mut app = qwen();
    Arc::get_mut(&mut app).unwrap().tool_guard.enabled = false;
    let call = [1, END, TOOL, 31, 11];
    for (tokens, stop, finish) in [
        (&call[..], "Oslo", ir::FinishReason::Stop),
        (&call[..], "</parameter>", ir::FinishReason::Stop),
        (&call[..3], NO_STOP, ir::FinishReason::Length),
    ] {
        let live = streamed(&app, tokens, stop, "length");
        assert!(
            live.calls.iter().all(|(_, args)| args.is_null()),
            "{live:?}"
        );
        assert_eq!(live.finish, finish, "stop={stop:?}");
        let whole = blocking(&app, tokens, stop, "length");
        assert_eq!((whole.calls.len(), whole.finish), (0, finish));
    }
    let whole = streamed(&app, &call, NO_STOP, "length");
    assert_eq!(whole.calls[0].1["city"], "Oslo");
    assert_eq!(whole.finish, ir::FinishReason::ToolCalls);
}

/// A call without arguments or `<tool_call>` around it. Its header used to go
/// out, then the whole call again: the guard saw the first one never end.
#[test]
fn a_bare_call_without_arguments_is_sent_once() {
    let tokens = [&[1, END], &BARE_CALL[..]].concat();
    let live = streamed(&qwen(), &tokens, NO_STOP, "stop");
    assert_eq!(live.calls.len(), 1, "{live:?}");
    assert_eq!(live, blocking(&qwen(), &tokens, NO_STOP, "stop"));
}

/// Past the call limit nothing more is sent, so nothing more is generated.
#[test]
fn a_reply_cut_at_the_call_limit_stops_generating() {
    let (mut ctx, mut state, _) = stream_for_request(qwen(), true, vec![1, END], request());
    ctx.max_tool_calls_per_response = 0;
    for token in [TOOL, 31] {
        handle_token(&mut state, &ctx, token);
    }
    assert!(state.stop_string_triggered);
    assert!(state.cancel_flag.load(Ordering::Acquire));
}

#[test]
fn a_stop_string_cuts_a_streamed_reply_like_a_blocking_one() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut below = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as usize % n
    };
    let app = qwen();
    // `42`, `ordinary`, a newline, `é`, ` word `, `basic`, `.` and a newline, `<`.
    let prose = [14, 16, 43, 49, 50, BASIC, PERIOD_NEWLINE, LESS_THAN];
    for _ in 0..3_000 {
        let mut tokens = vec![1, END];
        for _ in 0..1 + below(6) {
            tokens.push(prose[below(prose.len())]);
        }
        if below(3) == 0 {
            tokens.extend([43, TOOL, 31, 11]);
        }
        let stop = ["\n", ".\n", "word", "42", "Oslo", "</tool_call>", NO_STOP][below(7)];
        let end = ["stop", "length"][below(2)];
        assert_eq!(
            streamed(&app, &tokens, stop, end),
            blocking(&app, &tokens, stop, end),
            "tokens={tokens:?} stop={stop:?} end={end}"
        );
    }
}
