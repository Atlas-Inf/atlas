// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer recipient prefixes never leak into streaming channels.

use super::{ctx::StreamCtx, handle_token::handle_token, state::StreamState};
use crate::{AppState, ir, tool_parser};
use std::sync::{Arc, atomic::AtomicBool};

const EOM: u32 = 1;
const TO_PREFIX: u32 = 2;
const SELF_MESSAGE: u32 = 3;
const THINK: u32 = 4;
const ASSISTANT_TO: u32 = 5;
const USER_MESSAGE: u32 = 6;
const ANSWER: u32 = 7;

fn muse_app() -> Arc<AppState> {
    let dir = tempfile::tempdir().unwrap();
    let words = [
        "[UNK]",
        "<|eom|>",
        " to=",
        "self<|message|>",
        "think",
        "assistant to=",
        "user<|message|>",
        "answer",
    ];
    let vocab = words
        .iter()
        .enumerate()
        .map(|(i, w)| (w.to_string(), i as u32))
        .collect();
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(vocab)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut inner = tokenizers::Tokenizer::new(model);
    inner.with_decoder(Some(tokenizers::decoders::fuse::Fuse::new()));
    inner
        .save(dir.path().join("tokenizer.json"), false)
        .unwrap();
    let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
        dir.path(),
        0,
        true,
        "muse_glimmer",
        "",
        None,
        false,
        false,
    )
    .unwrap();
    Arc::new(AppState {
        tool_call_parser: Some(Arc::from(
            tool_parser::ToolCallFormat::PoolsideV1.into_parser(),
        )),
        reasoning_parser: Some(crate::reasoning_parser::ReasoningFormat::Muse.into_parser()),
        think_end_token_id: Some(EOM),
        ..crate::api::test_app_state::app_state(tokenizer)
    })
}

fn stream_muse(enable_thinking: bool, tokens: &[u32]) -> Vec<ir::StreamDelta> {
    let state = muse_app();
    let ctx = StreamCtx {
        _active_guard: crate::metrics::ActiveRequestGuard::new(),
        state: state.clone(),
        model: "fixture".into(),
        id: "fixture".into(),
        prompt_len: 1,
        enable_thinking,
        tool_defs_for_backfill: vec![],
        cwd_for_normalize: None,
        stop_strings: vec![],
        tool_retry_enabled: false,
        prompt_tokens: Arc::new(vec![]),
        prompt_vocab: Arc::default(),
        grammar_spec: None,
        max_tokens: 192,
        timeout_at: None,
        stop_string_buffer_len: 0,
        leak_markers: state
            .tool_call_parser
            .as_ref()
            .unwrap()
            .leak_markers()
            .for_literal_xml(state.tokenizer.glm_tool_markup_as_text),
        role_literal_leaks: state.tokenizer.filters_bare_role_literals(),
        wants_typed_arguments: true,
        max_tool_calls_per_response: 12,
        min_tokens: 0,
        req_return_token_ids: false,
        req_stream_tool_arguments: false,
        req_ctx: None,
        dump_seq: None,
    };
    let mut stream = StreamState::new(
        false,
        enable_thinking,
        Arc::new(AtomicBool::new(false)),
        vec![],
    );
    let mut deltas = vec![];
    for token in tokens {
        deltas.extend(handle_token(&mut stream, &ctx, *token));
    }
    deltas
}

fn channel(deltas: &[ir::StreamDelta], reasoning: bool) -> String {
    deltas
        .iter()
        .filter_map(|delta| match (reasoning, delta) {
            (true, ir::StreamDelta::Reasoning { text, .. })
            | (false, ir::StreamDelta::Content { text, .. }) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn muse_streaming_strips_split_self_and_user_recipient_prefixes() {
    let deltas = stream_muse(
        true,
        &[
            TO_PREFIX,
            SELF_MESSAGE,
            THINK,
            EOM,
            ASSISTANT_TO,
            USER_MESSAGE,
            ANSWER,
        ],
    );
    let reasoning = channel(&deltas, true);
    let content = channel(&deltas, false);
    assert_eq!(reasoning, "think", "{deltas:?}");
    assert_eq!(content, "answer", "{deltas:?}");
    for text in [&reasoning, &content] {
        assert!(!text.contains("to=self"), "{text}");
        assert!(!text.contains("to=user"), "{text}");
        assert!(!text.contains("<|message|>"), "{text}");
    }
}

#[test]
fn muse_thinking_off_prompt_opened_user_prefix_does_not_leak() {
    let deltas = stream_muse(false, &[TO_PREFIX, USER_MESSAGE, ANSWER]);
    let content = channel(&deltas, false);
    assert_eq!(content, "answer", "{deltas:?}");
    assert!(!content.contains("to=user"), "{content}");
    assert!(!content.contains("<|message|>"), "{content}");
}
