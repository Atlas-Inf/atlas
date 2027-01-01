// SPDX-License-Identifier: AGPL-3.0-only

//! Blocking (non-streaming) `/v1/chat/completions` path. Extracted from
//! `chat_completions_inner` (refactor wave-4e) to keep `chat.rs` under
//! the 500 LoC cap. Supports `n >= 1` (multiple choices per request) by
//! looping the scheduler send + decode + tool-parse pipeline once per
//! choice index.

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};

use crate::AppState;
use crate::ir;
use crate::tool_parser;

use super::chat_blocking_choice::{build_choice_message, build_logprobs, native_opener_opens_call};
use super::compact::openai_error_response;
use super::inference_impl::{extract_thinking, strip_stop_sequences};
use super::inference_types::{GrammarSpec, InferenceRequest};

pub(super) struct BlockingPathArgs {
    pub state: Arc<AppState>,
    pub req: crate::ir::ChatRequest,
    pub req_ctx: Option<axum::extract::Extension<crate::rate_limiter::RequestContext>>,
    pub prompt_tokens: Vec<u32>,
    pub session_hash: u64,
    /// M2 per-request LoRA routing: resolved adapter slot (`-1` = defer to active).
    pub adapter_slot: i32,
    /// Resolved source-language token id (0 = deployment default).
    pub src_lang_id: u32,
    /// Resolved target-language token id (0 = deployment default).
    pub tgt_lang_id: u32,
    /// NLLB beam search: beams per request (1 = greedy).
    pub num_beams: u32,
    /// NLLB beam search: length penalty.
    pub length_penalty: f32,
    /// NLLB beam search: early stopping.
    pub early_stopping: bool,
    pub image_pixels: Vec<spark_model::VisionItem>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub top_n_sigma: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: u32,
    pub lz_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub stop_tokens: Vec<u32>,
    pub enable_thinking: bool,
    pub thinking_budget: Option<u32>,
    /// `chat_template_kwargs.force_nonempty_content`.
    pub force_nonempty_content: bool,
    pub tools_active: bool,
    pub tool_choice_required: bool,
    pub suppress_tool_call: bool,
    pub grammar_spec: Option<GrammarSpec>,
    pub top_logprobs: Option<u8>,
    pub timeout_at: Option<std::time::Instant>,
    pub cwd_hint: Option<String>,
    pub prompt_len: usize,
}

pub(super) async fn run_blocking_path(args: BlockingPathArgs) -> super::chat::ChatOutcome {
    let BlockingPathArgs {
        state,
        req,
        req_ctx,
        prompt_tokens,
        session_hash,
        adapter_slot,
        src_lang_id,
        tgt_lang_id,
        num_beams,
        length_penalty,
        early_stopping,
        mut image_pixels,
        max_tokens,
        temperature,
        top_k,
        top_p,
        top_n_sigma,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
        dry_multiplier,
        dry_base,
        dry_allowed_length,
        lz_penalty,
        logit_bias,
        stop_tokens,
        enable_thinking,
        thinking_budget,
        force_nonempty_content,
        tools_active,
        tool_choice_required,
        suppress_tool_call,
        grammar_spec,
        top_logprobs,
        timeout_at,
        cwd_hint,
        prompt_len,
    } = args;

    let n = req.n.max(1);
    let mut all_choices: Vec<ir::Choice> = Vec::with_capacity(n);
    let mut total_completion_tokens = 0usize;
    let mut first_ttft = 0.0f64;
    let mut last_decode_time_ms = 0.0f64;
    let mut total_reasoning_tokens = 0u32;
    let mut total_cached_prompt_tokens = 0u32;
    let mut total_accepted_prediction_tokens = 0usize;

    // Arc-wrap the prompt tokens ONCE. Per-choice scheduler requests
    // and the Tier 5c retry path all share the same Arc — no Vec<u32>
    // deep clones (~40 KB on a typical long-context opencode prompt).
    let prompt_tokens = std::sync::Arc::new(prompt_tokens);

    for choice_idx in 0..n {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let request = InferenceRequest::Blocking {
            prompt_tokens: prompt_tokens.clone(),
            session_hash,
            adapter_slot,
            src_lang_id,
            tgt_lang_id,
            num_beams,
            length_penalty,
            early_stopping,
            // VisionItem clones share the pixel storage and in-flight permit.
            // Keep the images present for every serial choice; move the final
            // vector so n=1 and the last choice avoid an extra Vec clone.
            image_pixels: if choice_idx + 1 == n {
                std::mem::take(&mut image_pixels)
            } else {
                image_pixels.clone()
            },
            max_tokens,
            min_tokens: req.min_tokens,
            ignore_eos: req.ignore_eos,
            temperature,
            top_k,
            top_p,
            top_n_sigma,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            lz_penalty,
            logit_bias: logit_bias.clone(),
            stop_tokens: stop_tokens.clone(),
            enable_thinking,
            thinking_budget,
            force_nonempty_content,
            repetition_detection: req.repetition_detection,
            require_tool_call: tool_choice_required,
            tools_present: tools_active,
            suppress_tool_call,
            disable_mtp: req.disable_mtp,
            grammar_spec: grammar_spec.clone(),
            seed: req.seed.map(|s| s.wrapping_add(choice_idx as u64)),
            top_logprobs,
            prompt_logprobs: None,
            echo: false,
            timeout_at,
            response_tx: super::BlockingTx::new(
                tx,
                super::inference_impl::stop_watch(&state, &req.stop),
            ),
        };

        if state.request_tx.send(request).await.is_err() {
            return super::chat::ChatOutcome::Http(openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Scheduler queue full".to_string(),
            ));
        }

        let response = match rx.await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                return super::chat::ChatOutcome::Http(
                    super::inference_types::inference_error_response(&e),
                );
            }
            Err(_) => {
                return super::chat::ChatOutcome::Http(openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Inference cancelled".to_string(),
                ));
            }
        };

        if choice_idx == 0 {
            first_ttft = response.time_to_first_token_ms;
        }
        last_decode_time_ms = response.decode_time_ms;

        let num_completion = response.output_tokens.len();
        total_completion_tokens += num_completion;
        total_reasoning_tokens += response.reasoning_tokens;
        total_accepted_prediction_tokens += response.accepted_prediction_tokens;
        // cached_prompt_tokens is a per-request prefix-cache hit count; for
        // n>1 we only charge once (same prompt reused).
        total_cached_prompt_tokens = total_cached_prompt_tokens.max(response.cached_prompt_tokens);

        let (reasoning_content_i, output_text_i) = decode_response_text(
            &state,
            &response,
            enable_thinking,
            tools_active,
            force_nonempty_content,
        );
        let (reasoning_content_i, output_text_i, matched_stop) = cut_to_client(
            &response,
            &req.stop,
            tools_active && state.tool_guard.enabled,
            reasoning_content_i,
            output_text_i,
        );

        let mut choice = build_choice_message(
            &state,
            &req,
            &response,
            reasoning_content_i,
            output_text_i,
            tools_active,
            cwd_hint.as_deref(),
            choice_idx,
        );
        choice.index = choice_idx;
        choice.matched_stop = matched_stop;
        choice.finish_reason =
            stop_match_corrected(choice.finish_reason, choice.matched_stop.is_some());
        if choice.finish_reason != ir::FinishReason::ContentFilter {
            choice.logprobs = build_logprobs(&state, &response);
        }
        all_choices.push(choice);
    }

    finalize_response(
        state,
        req_ctx,
        all_choices,
        total_completion_tokens,
        first_ttft,
        last_decode_time_ms,
        total_reasoning_tokens,
        total_cached_prompt_tokens,
        total_accepted_prediction_tokens,
        prompt_len,
    )
}

/// The decoded reply up to the client's stop string, and the string that
/// matched. With `guard_calls`, a call the reply was cut off in goes too: as
/// in the stream, a call is sent with all its arguments or not at all.
pub(super) fn cut_to_client(
    response: &super::inference_types::InferenceResponse,
    stops: &[String],
    guard_calls: bool,
    reasoning: Option<String>,
    text: String,
) -> (Option<String>, String, Option<String>) {
    let (mut text, mut matched) = super::inference_impl::strip_stop_sequences_matched(text, stops);
    if matched.is_none()
        && response.stop_matched
        && let Some((at, stop)) = trimmed_stop(&text, stops)
    {
        text.truncate(at);
        matched = Some(stop.to_string());
    }
    let cut_short = ir::is_cut_short(&response.finish_reason);
    if !guard_calls || !(cut_short || matched.is_some()) {
        return (reasoning, text, matched);
    }
    let whole = crate::tool_parser::without_cut_off_call;
    text.truncate(whole(&text).len());
    let reasoning = reasoning.map(|r| if cut_short { whole(&r).to_string() } else { r });
    (reasoning, text, matched)
}

/// The stop string that ended the reply when decoding trimmed its whitespace
/// off the text (`".\n"` at the end, `"\nUser:"` at the start), and where the
/// rest of it starts.
fn trimmed_stop<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let stops = || stops.iter().map(String::as_str).filter(|s| !s.is_empty());
    stops()
        .filter_map(|s| Some((text.strip_suffix(s.trim_end())?.len(), s)))
        .min_by_key(|&(at, _)| at)
        .or_else(|| {
            stops()
                .find(|s| text.starts_with(s.trim_start()))
                .map(|s| (0, s))
        })
}

/// Decode `(reasoning_content, output_text)` from the scheduler's
/// response. When `enable_thinking=true`, split at the first `</think>`
/// token. When `enable_thinking=false`, decode all output_tokens as
/// content — mirrors streaming's `thinking_done = !enable_thinking`
/// init in chat_stream/state.rs and recovers the answer Qwen3.x emits
/// inside `<think>...</think>` when it ignores a closed-thinking
/// prefill (issue #40).
pub(super) fn decode_response_text(
    state: &AppState,
    response: &super::inference_types::InferenceResponse,
    enable_thinking: bool,
    tools_active: bool,
    force_nonempty_content: bool,
) -> (Option<String>, String) {
    let output_tokens = if response.stop_matched {
        &response.output_tokens
    } else {
        output_tokens_without_stop(&response.output_tokens, response.finish_reason.as_str())
    };
    let rewritten = state.inkling_markers.map(|m| {
        m.turn(enable_thinking)
            .map_all(output_tokens, &state.tokenizer)
    });
    let output_tokens = rewritten.as_deref().unwrap_or(output_tokens);
    // GLM's native tool opener also closes reasoning, but belongs to the tool
    // parser. Prefer the FIRST boundary; a later </think> must not swallow the
    // tool call. This never scans arbitrary reasoning text for call syntax.
    let native_split = if enable_thinking && tools_active {
        state.glm_tool_boundary.and_then(|opener| {
            output_tokens
                .iter()
                .enumerate()
                .filter(|(_, token)| **token == opener)
                .find_map(|(pos, _)| {
                    if output_tokens[..pos]
                        .iter()
                        .any(|token| Some(*token) == state.think_end_token_id)
                    {
                        return None;
                    }
                    native_opener_opens_call(state, output_tokens, pos)
                        .then_some((&output_tokens[..pos], &output_tokens[pos..]))
                })
        })
    } else {
        None
    };
    if let Some((thinking_tokens, content_tokens)) = native_split.or_else(|| {
        state.think_end_token_id.and_then(|think_tok| {
            split_at_first_think_end(output_tokens, think_tok, enable_thinking)
        })
    }) {
        let reasoning = if !thinking_tokens.is_empty() {
            state
                .tokenizer
                .decode(thinking_tokens)
                .ok()
                .map(|s| {
                    super::strip::strip_leading_think_start(
                        &s,
                        state.reasoning_parser.as_deref().map(|p| p.start_tag()),
                    )
                })
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        // The split consumes only the FIRST close. Laguna emits the close
        // more than once (observed: [19, answer, 19, answer] for a question
        // it declines to reason about), so scrub any survivor — the
        // streaming path has always done this, the blocking path did not,
        // which is why stream:false leaked '</think>' into content while
        // stream:true did not.
        let content = super::strip::scrub_think_markers(
            state
                .tokenizer
                .decode(content_tokens)
                .unwrap_or_default()
                .trim_start(),
        );
        return (reasoning, content);
    }
    if state.think_end_token_id.is_some() {
        // Fallback: the exact close TOKEN was not found. That does not mean
        // the model never closed — it routinely spells the close as ordinary
        // BPE tokens instead of id 19, because the scheduler masks id 19:
        // PostCloseThinkMask pins logits[19] = -inf once think_ended is set,
        // and MidWordThinkEndMask masks it at ~93% of thinking positions. Both
        // push probability mass onto the text spelling ["</", "think", ">"],
        // which decodes byte-identically and is invisible to every `== 19`
        // comparison in the stack.
        //
        // So fall back to the STRING-level reasoning parser rather than
        // dumping everything into content. It is configured for this model and
        // was previously unreachable here (the `else` below only runs when
        // think_end_token_id is None), and it handles the unterminated case by
        // routing the chain of thought to reasoning instead of content.
        let text = state.tokenizer.decode(output_tokens).unwrap_or_default();
        let (reasoning, content) = extract_thinking(
            &text,
            enable_thinking,
            force_nonempty_content,
            state.reasoning_parser.as_deref(),
        );
        (reasoning, super::strip::scrub_think_markers(&content))
    } else {
        let text = state.tokenizer.decode(output_tokens).unwrap_or_default();
        extract_thinking(
            &text,
            enable_thinking,
            force_nonempty_content,
            state.reasoning_parser.as_deref(),
        )
    }
}

/// Split native reasoning from assistant content at the first end marker.
/// Any later marker belongs to post-reasoning output and must not move an
/// already-complete answer or tool call back into the reasoning channel.
fn split_at_first_think_end(
    tokens: &[u32],
    think_end_token: u32,
    enable_thinking: bool,
) -> Option<(&[u32], &[u32])> {
    if !enable_thinking {
        return None;
    }

    let pos = tokens.iter().position(|&token| token == think_end_token)?;
    Some((&tokens[..pos], &tokens[pos + 1..]))
}

/// The scheduler retains a terminal stop token in blocking output for usage
/// accounting. Do not expose its decoded text when a tokenizer does not mark
/// that EOS token as special (Laguna's `</assistant>` is one such token).
fn output_tokens_without_stop<'a>(tokens: &'a [u32], finish_reason: &str) -> &'a [u32] {
    if finish_reason == "stop" {
        tokens.split_last().map_or(tokens, |(_, visible)| visible)
    } else {
        tokens
    }
}

/// Recover tool calls from reasoning for legacy parsers that depend on F7.
/// Poolside v1 uses native interleaved reasoning: only post-reasoning content
/// is executable, so an envelope in the reasoning channel remains trace text.
pub(super) fn extract_hoisted_tool_calls(
    reasoning_content: Option<&str>,
    parser_name: Option<&str>,
) -> (Option<String>, Vec<tool_parser::ToolCall>) {
    let Some(reasoning) = reasoning_content else {
        return (None, Vec::new());
    };
    if matches!(parser_name, Some("poolside_v1" | "hy4")) {
        return (Some(reasoning.to_string()), Vec::new());
    }

    tool_parser::parse_tool_calls(reasoning)
}

/// Merge calls recovered from reasoning with calls in assistant content.
///
/// Some reasoning models emit the same native tool envelope immediately
/// before and after their final `</think>`. Prefer the content copy in that
/// case, while preserving intentional repeated calls within either channel.
pub(super) fn merge_hoisted_tool_calls(
    mut hoisted: Vec<tool_parser::ToolCall>,
    parsed: Vec<tool_parser::ToolCall>,
) -> Vec<tool_parser::ToolCall> {
    hoisted.retain(|candidate| {
        !parsed.iter().any(|call| {
            call.function.name == candidate.function.name
                && call.function.arguments == candidate.function.arguments
        })
    });
    hoisted.extend(parsed);
    hoisted
}

#[path = "chat_blocking/tail2.rs"]
mod tail2;
pub(crate) use tail2::*;

#[path = "chat_blocking/tail.rs"]
mod tail;
pub(crate) use tail::*;

/// OpenAI contract: a response ended by a client stop sequence is
/// `finish_reason="stop"`, never `"length"`. A match the scheduler could
/// not see (the first token, or content behind a close it did not
/// recognise) is only found in the text, so this corrects "length" — EOS
/// already reports "stop", and "timeout"/"tool_calls" keep outranking a
/// stop match (same precedence as the streaming resolver in
/// `chat_stream::handle_done::resolve_wire_finish_reason`).
pub(super) fn stop_match_corrected(fr: ir::FinishReason, stop_matched: bool) -> ir::FinishReason {
    if stop_matched && fr == ir::FinishReason::Length {
        ir::FinishReason::Stop
    } else {
        fr
    }
}

#[cfg(test)]
mod trimmed_stop_tests {
    use super::trimmed_stop;

    #[test]
    fn a_stop_string_is_found_without_its_trimmed_whitespace() {
        for (text, stops, found) in [
            ("It is blue.", vec![".\n"], Some((10, ".\n"))),
            ("It is blue.", vec!["\n", ".\n"], Some((10, ".\n"))),
            ("It is blue.", vec!["\n"], Some((11, "\n"))),
            ("User:", vec!["\nUser:"], Some((0, "\nUser:"))),
            ("", vec!["\n"], Some((0, "\n"))),
            ("It is blue.", vec!["", "\nUser:"], None),
        ] {
            let stops: Vec<String> = stops.into_iter().map(String::from).collect();
            assert_eq!(trimmed_stop(text, &stops), found, "{text:?} {stops:?}");
        }
    }
}

#[cfg(test)]
mod stop_match_corrected_tests {
    use super::stop_match_corrected;
    use crate::ir::{FINISH_REASON_TIMEOUT, FinishReason};

    #[test]
    fn matched_stop_corrects_length_to_stop() {
        assert_eq!(
            stop_match_corrected(FinishReason::Length, true),
            FinishReason::Stop
        );
    }

    #[test]
    fn everything_else_passes_through() {
        // No match ⇒ a real budget stop stays "length".
        assert_eq!(
            stop_match_corrected(FinishReason::Length, false),
            FinishReason::Length
        );
        // A match never rewrites tool_calls or the timeout contract.
        assert_eq!(
            stop_match_corrected(FinishReason::ToolCalls, true),
            FinishReason::ToolCalls
        );
        assert_eq!(
            stop_match_corrected(FinishReason::Other(FINISH_REASON_TIMEOUT.into()), true),
            FinishReason::Other(FINISH_REASON_TIMEOUT.into())
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        extract_hoisted_tool_calls, merge_hoisted_tool_calls, output_tokens_without_stop,
        split_at_first_think_end,
    };
    use crate::tool_parser::{FunctionCall, ToolCall};

    fn tool_call(id: &str, city: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: format!(r#"{{"city":"{city}"}}"#),
            },
        }
    }

    #[test]
    fn duplicate_call_across_reasoning_and_content_is_emitted_once() {
        let merged = merge_hoisted_tool_calls(
            vec![tool_call("reasoning", "Boston")],
            vec![tool_call("content", "Boston")],
        );

        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].id, "content");
    }

    #[test]
    fn distinct_calls_across_reasoning_and_content_are_preserved() {
        let merged = merge_hoisted_tool_calls(
            vec![tool_call("reasoning", "Boston")],
            vec![tool_call("content", "Seattle")],
        );

        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn blocking_decode_excludes_terminal_stop_token() {
        let tokens = [10, 11, 24];

        assert_eq!(output_tokens_without_stop(&tokens, "stop"), &[10, 11]);
        assert_eq!(output_tokens_without_stop(&tokens, "length"), &tokens);
    }

    #[test]
    fn blocking_thinking_split_uses_first_end_token() {
        let tokens = [10, 19, 20, 19, 30];

        let split = split_at_first_think_end(&tokens, 19, true);

        assert_eq!(split, Some((&[10][..], &[20, 19, 30][..])));
        assert_eq!(split_at_first_think_end(&tokens, 19, false), None);
    }

    #[test]
    fn poolside_tool_call_in_reasoning_is_not_hoisted() {
        let reasoning = "plan <tool_call>write_file<arg_key>path</arg_key>\
            <arg_value>/tmp/x</arg_value></tool_call> more";

        for parser in ["poolside_v1", "hy4"] {
            let (preserved, calls) = extract_hoisted_tool_calls(Some(reasoning), Some(parser));

            assert_eq!(preserved.as_deref(), Some(reasoning));
            assert!(calls.is_empty());
        }
    }

    #[test]
    fn non_poolside_tool_call_in_reasoning_is_still_hoisted() {
        let reasoning =
            r#"plan <tool_call>{"name":"get_weather","arguments":{"city":"Boston"}}</tool_call>"#;

        let (_scrubbed, calls) = extract_hoisted_tool_calls(Some(reasoning), Some("hermes"));

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }
}

#[cfg(test)]
#[path = "chat_blocking_vision_tests.rs"]
mod vision_fanout_tests;
