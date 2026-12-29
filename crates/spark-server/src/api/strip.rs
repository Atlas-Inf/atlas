// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Json, Response, Sse};
use futures::StreamExt;
use std::sync::Arc;
use tokio_stream::wrappers::ReceiverStream;

use crate::AppState;
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, ModelInfo, ModelListResponse, Usage,
};
use crate::tool_parser;

// Sibling-cluster items hoisted from the original `api.rs`. These uses
// give every sub-file access to helpers that the un-split file took for
// granted via single-module visibility.
use super::chat::chat_completions_inner;
use super::compact::{compact_messages, openai_error_response, openai_error_response_with_param};
use super::completions::not_supported;
use super::inference_impl::{extract_thinking, strip_stop_sequences, tokenize_stop_sequences};
use super::inference_types::{
    GrammarSpec, InferenceRequest, InferenceResponse, StreamEvent, TokenLogprobs,
};
use super::sanitizer::{
    F7_STALL_REFUSE_THRESHOLD, F7_STALL_WARN_THRESHOLD, F7StallBuckets, ToolKind, classify_tool,
    extract_bash_final_action, primary_arg_for_tool, sanitize_content_chunk,
};

// Re-export sibling helpers via crate::api::* for short paths.
use super::inference_types::*;
use super::sanitizer::*;

pub(crate) fn strip_thinking_tags(text: &str) -> String {
    let default_parser = crate::reasoning_parser::ReasoningFormat::Qwen.into_parser();
    extract_thinking(text, false, false, Some(&*default_parser)).1
}

/// Residual thinking-marker scrub for the assistant `content` channel.
///
/// The model's chat template opens `<think>` on the generation turn, and the
/// model closes it by emitting `</think>` (token id 19 for Laguna). It may emit
/// the close MORE THAN ONCE — observed live: `[19, …answer…, 19, …answer…]` for
/// "What is 17*23?", where the model declines to reason, closes immediately,
/// answers, then closes and answers again. The split only consumes the FIRST
/// close, so any later one lands in `content` verbatim.
///
/// The streaming path already removed these inline
/// (`chat_stream/handle_token.rs`); this is that logic hoisted so the blocking
/// path shares one implementation. Semantics are preserved exactly: drop every
/// occurrence and `trim_start` what follows, so `"…391.</think>17 × 23"` becomes
/// `"…391.17 × 23"` rather than leaving a ragged gap.
///
/// A marker in a tool call's arguments is what the call writes, so it stays.
///
/// NOTE this only removes COMPLETE markers. Splitting reasoning from content is
/// the caller's job; this is defense-in-depth for markers that survive it.
pub(crate) fn scrub_think_markers(text: &str) -> String {
    const MARKERS: [&str; 5] = [
        "</think>",
        "</thinking>",
        "<thinking>",
        "</analysis>",
        "<analysis>",
    ];
    let mut out = text.to_string();
    for tag in MARKERS {
        while let Some(pos) = crate::reasoning_parser::find_outside_calls(&out, tag) {
            out = format!("{}{}", &out[..pos], out[pos + tag.len()..].trim_start());
        }
    }
    out
}

#[cfg(test)]
mod scrub_think_tests {
    use super::scrub_think_markers;

    /// The blocking path scrubs before it parses the calls.
    #[test]
    fn keeps_markers_in_tool_call_arguments() {
        let call = |body: &str| {
            format!(
                "<tool_call>\n<function=Write>\n<parameter=content>\n{body}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        let body = "a </think> b <analysis>c</analysis>";
        let scrubbed = scrub_think_markers(&format!("ok</think> {}", call(body)));
        assert_eq!(scrubbed, format!("ok{}", call(body)));
        let calls = crate::tool_parser::parse_tool_calls(&scrubbed).1;
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["content"], body);
    }

    #[test]
    fn removes_second_close_left_by_the_split() {
        // The exact live regression: model emits close, answers, closes, answers.
        assert_eq!(
            scrub_think_markers("17 × 23 = 391.</think>17 × 23 = 391."),
            "17 × 23 = 391.17 × 23 = 391."
        );
    }

    #[test]
    fn trims_whitespace_after_a_removed_marker() {
        assert_eq!(scrub_think_markers("</think>\n\n  hello"), "hello");
    }

    #[test]
    fn removes_every_occurrence_not_just_the_first() {
        assert_eq!(scrub_think_markers("a</think>b</think>c"), "abc");
    }

    #[test]
    fn leaves_ordinary_content_untouched() {
        let s = "Merge sort splits [38, 27] then merges. O(n log n).";
        assert_eq!(scrub_think_markers(s), s);
    }

    #[test]
    fn does_not_eat_partial_or_lookalike_markers() {
        // An incomplete marker is not a complete one; leave it for the caller.
        assert_eq!(
            scrub_think_markers("think about </thin"),
            "think about </thin"
        );
    }
}

/// Remove an unparsed tool-shaped suffix when no real call was produced.
/// A bare opener in prose is not enough: require call syntax after it, and
/// preserve quoted/code examples. This also runs for requests without tools.
pub(crate) fn strip_orphan_tool_markup(text: &str) -> String {
    strip_orphan_tool_markup_with_literal_state(
        text,
        &crate::literal_xml::LiteralXmlState::default(),
    )
}

/// Streaming variant of [`strip_orphan_tool_markup`]. The caller owns the
/// lexical state and feeds the accepted text through the normal sanitizer
/// afterward; this helper only classifies opener positions and never mutates
/// the state itself.
pub(crate) fn strip_orphan_tool_markup_with_literal_state(
    text: &str,
    literal_state: &crate::literal_xml::LiteralXmlState,
) -> String {
    const OPENERS: [&str; 2] = ["<tool_call>", "<function="];
    // Trim ONLY when an orphan opener was actually found and cut. The no-match
    // path must pass the text through byte-identical: this function runs
    // per-delta on the streaming content path (handle_token.rs), and a bare
    // `.trim_end()` there silently deletes any delta that is entirely trailing
    // whitespace — e.g. Qwen's standalone `Ġ` space token before a digit
    // (" 7" -> ""), collapsing "ACK 7741-C" to "ACK7741-C" and "1.\n2.\n3." to
    // one line. The blocking path calls this once over the whole message where
    // the trim was harmless; per-delta it is destructive. Regression from
    // #473 (680b3a568). Pinned by orphan_tool_tests below.
    let mut state = *literal_state;
    let mut remaining = text;
    let mut offset = 0;
    while let Some((position, len)) =
        crate::literal_xml::first_marker_outside_literal(remaining, state, &OPENERS)
    {
        let tail = remaining[position + len..].trim_start();
        let function_marker = remaining[position..].starts_with("<function=");
        let name_end = tail
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')))
            .unwrap_or(tail.len());
        let after_name = tail[name_end..].trim_start();
        let call_syntax = function_marker
            || tail.starts_with("<function")
            || tail.starts_with("<invoke ")
            || tail.starts_with('{')
            || (name_end > 0
                && ["<arg_key>", "</tool_call>", "(", "{"]
                    .iter()
                    .any(|suffix| after_name.starts_with(suffix)));
        if call_syntax {
            return text[..offset + position].trim_end().to_string();
        }
        let consumed = position + len;
        state.feed(&remaining[..consumed]);
        remaining = &remaining[consumed..];
        offset += consumed;
    }
    text.to_string()
}

/// Remove structural XML fragments left around a validated call while
/// preserving the same markers when they occur in quoted or fenced examples.
pub(crate) fn strip_tool_markup_preserving_literals(text: &str) -> String {
    let masked = crate::literal_xml::mask_literal_markers(
        text,
        &[
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "<function ",
            "<|function=",
            "<|function ",
            "<parameter=",
            "</function>",
            "</parameter>",
        ],
    );
    let mut cleaned = masked;
    for tag in ["</parameter>", "</function>", "</tool_call>", "<tool_call>"] {
        cleaned = cleaned.replace(tag, "");
    }
    for opener in [
        "<function=",
        "<function ",
        "<|function=",
        "<|function ",
        "<parameter=",
    ] {
        while let Some(start) = cleaned.find(opener) {
            let end = cleaned[start..]
                .find('>')
                .map(|position| start + position + 1)
                .unwrap_or(cleaned.len());
            cleaned = format!("{}{}", &cleaned[..start], &cleaned[end..]);
        }
    }
    crate::literal_xml::unmask_literal_markers(&cleaned)
}

#[cfg(test)]
mod orphan_tool_tests {
    use super::strip_orphan_tool_markup;

    #[test]
    fn cuts_the_live_leak() {
        let s = "You are the story you keep telling yourself.\
                 <tool_call>catch_error({'error': {'message': \"nope\"}})";
        assert_eq!(
            strip_orphan_tool_markup(s),
            "You are the story you keep telling yourself."
        );
    }

    #[test]
    fn cuts_at_function_opener() {
        assert_eq!(
            strip_orphan_tool_markup("Here you go.<function=foo>{}</function>"),
            "Here you go."
        );
    }

    #[test]
    fn leaves_quoted_and_fenced_markers_untouched() {
        let quoted = "The tag is `<tool_call>` and this is prose.";
        assert_eq!(strip_orphan_tool_markup(quoted), quoted);
        let fenced = "```xml\n<tool_call>\n```";
        assert_eq!(strip_orphan_tool_markup(fenced), fenced);
    }

    #[test]
    fn finds_real_opener_after_literal_marker() {
        let text = "The tag is `<tool_call>`; <tool_call>real</tool_call>";
        assert_eq!(strip_orphan_tool_markup(text), "The tag is `<tool_call>`;");
    }

    #[test]
    fn structured_scrub_keeps_literal_xml_when_real_call_is_present() {
        let text = "The example is `<tool_call>`; <tool_call><function=real>\
                    <parameter=x>ok</parameter></function></tool_call>";
        assert_eq!(
            super::strip_tool_markup_preserving_literals(text),
            "The example is `<tool_call>`; ok"
        );
    }

    #[test]
    fn preserves_unquoted_bare_marker_and_later_prose() {
        let text = "The delimiter <tool_call> opens a tool invocation. END.";
        assert_eq!(strip_orphan_tool_markup(text), text);
        assert_eq!(strip_orphan_tool_markup("<tool_call>"), "<tool_call>");
        assert_eq!(
            strip_orphan_tool_markup("Mention <tool_call> here; <tool_call>real</tool_call>"),
            "Mention <tool_call> here;"
        );
    }

    #[test]
    fn leaves_clean_content_untouched() {
        let s = "The sky is blue due to Rayleigh scattering.";
        assert_eq!(strip_orphan_tool_markup(s), s);
    }

    #[test]
    fn does_not_trip_on_the_word_function() {
        // Only the control markers "<tool_call>" / "<function=" cut; prose is safe.
        let s = "You can call a function to do that.";
        assert_eq!(strip_orphan_tool_markup(s), s);
    }

    /// PINS the streaming-detok space-drop bug (wt/repair-479).
    ///
    /// `chat_stream/handle_token.rs` applies this function PER STREAM DELTA
    /// on no-tools requests. Qwen's ByteLevel BPE pretokenizer (`\p{N}` with
    /// no leading-space alternative) emits the space before any digit as a
    /// standalone `Ġ` token, so the whole delta is `" "`. The unconditional
    /// `trim_end()` on the no-opener path deletes it, streaming
    /// `"ACK7741-C and7 sections"` where non-streaming decode yields
    /// `"ACK 7741-C and 7 sections"` (reproduced live 2026-08-15,
    /// Qwen3.6-35B-A3B-FP8, temp 0). Same mechanism eats standalone `ĊĊ`
    /// paragraph-break deltas and CJK inter-word `Ġ` deltas. When no opener
    /// is present the input must pass through byte-identical.
    ///
    /// EXPECTED TO FAIL until the no-match arm stops trimming.
    #[test]
    fn no_opener_passes_through_byte_identical_including_whitespace() {
        // The standalone space token before a digit — the live repro.
        assert_eq!(strip_orphan_tool_markup(" "), " ");
        // Standalone paragraph-break token (`ĊĊ`).
        assert_eq!(strip_orphan_tool_markup("\n\n"), "\n\n");
        // A delta that merely ENDS in whitespace must keep it: the next
        // delta ("7", "3", …) concatenates directly after these bytes.
        assert_eq!(strip_orphan_tool_markup("found "), "found ");
    }
}
