// SPDX-License-Identifier: AGPL-3.0-only

//! Mistral `[TOOL_CALLS]` parsing — split from `group_b` for the file-size
//! cap. Self-contained: one parser family, no shared fixtures.

use super::super::*;

#[test]
fn parse_mistral_single_call() {
    let input = "[TOOL_CALLS]get_weather[ARGS]{\"location\":\"Paris\"}";
    let (c, calls) = parse_tool_calls(input);
    assert!(c.is_none());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["location"], "Paris");
}

#[test]
fn parse_mistral_multiple_calls() {
    let input = "[TOOL_CALLS]search[ARGS]{\"q\":\"rust\"}[TOOL_CALLS]summarize[ARGS]{\"text\":\"found it\"}";
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].function.name, "search");
    assert_eq!(calls[1].function.name, "summarize");
    let a1: serde_json::Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
    assert_eq!(a1["text"], "found it");
}

#[test]
fn parse_mistral_with_leading_content() {
    let input = "Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}";
    let (c, calls) = parse_tool_calls(input);
    assert_eq!(c.unwrap(), "Let me check.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
}

/// A stream reports the same calls as the whole reply, each started, filled and
/// ended under its own index, wherever the text is cut into pieces.
#[test]
fn a_streamed_mistral_call_matches_the_whole_reply() {
    for input in [
        "[TOOL_CALLS]get_time[ARGS]{}",
        "[TOOL_CALLS]get_time[ARGS]{}[TOOL_CALLS]search[ARGS]{\"q\":\"rust\"}",
        "[TOOL_CALLS]browser:search[ARGS]{\"q\":\"rust\"}",
        "[TOOL_CALLS] search [ARGS]\n{ \"q\": \"a } b\" }",
    ] {
        let (_, whole) = parse_tool_calls(input);
        let whole: Vec<_> = whole
            .into_iter()
            .map(|tc| (tc.function.name, tc.function.arguments))
            .collect();
        assert!(!whole.is_empty(), "{input}");
        for size in 1..=input.len() {
            let mut det = StreamingToolDetector::new();
            let mut out = Vec::new();
            for piece in input.as_bytes().chunks(size) {
                out.extend(det.process(std::str::from_utf8(piece).unwrap()));
            }
            out.extend(det.flush());
            let mut calls: Vec<(String, String)> = Vec::new();
            let mut ended = 0;
            for o in out {
                match o {
                    DetectorOutput::ToolCallStart { name, idx, .. } => {
                        assert_eq!(idx, calls.len(), "{input} in {size}s");
                        calls.push((name, String::new()));
                    }
                    DetectorOutput::ToolCallDelta { args, idx } => calls[idx].1 += &args,
                    DetectorOutput::ToolCallEnd { idx } => {
                        assert_eq!(idx, ended, "{input} in {size}s");
                        ended += 1;
                    }
                    DetectorOutput::ToolCall(..) | DetectorOutput::ToolCallArgsFragment { .. } => {
                        panic!("{input} in {size}s")
                    }
                    DetectorOutput::Content(c) => assert_eq!(c.trim(), "", "{input} in {size}s"),
                }
            }
            assert_eq!(calls, whole, "{input} in {size}s");
            assert_eq!(ended, calls.len(), "{input} in {size}s");
        }
    }
}

// MTP / speculative-decode fragmentation robustness tests live in
// the sibling `streaming_frag.rs` module to keep this file under the
// 500-LoC cap.
