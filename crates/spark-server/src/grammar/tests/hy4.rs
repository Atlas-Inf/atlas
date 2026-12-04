// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use xgrammar::{CompiledGrammar, GrammarMatcher};

const VALUE_CLOSE: &str = "</arg_value:opensource>";

fn hy4_vocab() -> Vec<String> {
    let mut vocab = test_vocab();
    for tag in [
        "tool_call:opensource",
        "tool_calls:opensource",
        "arg_key:opensource",
        "arg_value:opensource",
    ] {
        vocab.push(format!("<{tag}>"));
        vocab.push(format!("</{tag}>"));
    }
    vocab
}

fn compile(use_triggers: bool) -> CompiledGrammar {
    GrammarEngine::new(&hy4_vocab(), &[130])
        .unwrap()
        .compile_poolside_family_tool_grammar(
            &test_tool_defs(),
            use_triggers,
            &HY4_TAGS,
            VALUE_CLOSE,
        )
        .expect("compile must succeed")
}

fn accepts(compiled: &CompiledGrammar, input: &str) -> bool {
    let mut matcher =
        GrammarMatcher::new(compiled, None, true, -1).expect("GrammarMatcher::new failed");
    matcher.accept_string(input, false) && matcher.is_terminated()
}

fn call(location: &str) -> String {
    format!(
        "<tool_call:opensource>get_weather<arg_key:opensource>location</arg_key:opensource>\
         <arg_value:opensource>{location}{VALUE_CLOSE}</tool_call:opensource>"
    )
}

#[test]
fn hy4_auto_grammar_accepts_native_parallel_envelope() {
    let block = format!(
        "<tool_calls:opensource>{}{}</tool_calls:opensource>",
        call("Paris"),
        call("Tokyo")
    );

    assert!(accepts(&compile(true), &block));
    assert!(accepts(&compile(true), "Hey! How's it going?"));
}

#[test]
fn hy4_auto_grammar_rejects_unknown_argument_key() {
    let bad = "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>\
               <arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource>";

    assert!(!accepts(&compile(true), bad));
}

#[test]
fn hy4_forced_grammar_requires_enveloped_call() {
    let forced = compile(false);
    let block = format!(
        "<tool_calls:opensource>{}</tool_calls:opensource>",
        call("Paris")
    );

    assert!(accepts(&forced, &block));
    assert!(!accepts(&forced, "Hey! How's it going?"));
    assert!(!accepts(&forced, &call("Paris")));
}

#[test]
fn poolside_forced_grammar_keeps_bare_call_frame() {
    let mut engine = GrammarEngine::new(&test_vocab(), &[130]).unwrap();
    let forced = engine
        .compile_poolside_v1_tool_grammar(&test_tool_defs(), false, "</arg_value>")
        .expect("compile must succeed");
    let call = "<tool_call>get_weather<arg_key>location</arg_key>\
                <arg_value>Boston</arg_value></tool_call>";

    assert!(accepts(&forced, call));
}

#[test]
fn hy4_auto_grammar_admits_atomic_arg_key_after_tool_name() {
    let vocab = hy4_vocab();
    let call_open_id = vocab
        .iter()
        .position(|t| t == "<tool_call:opensource>")
        .unwrap() as u32;
    let call_close_id = vocab
        .iter()
        .position(|t| t == "</tool_call:opensource>")
        .unwrap() as u32;
    let calls_open_id = vocab
        .iter()
        .position(|t| t == "<tool_calls:opensource>")
        .unwrap() as u32;
    let arg_key_open_id = vocab
        .iter()
        .position(|t| t == "<arg_key:opensource>")
        .unwrap() as u32;
    assert_eq!(arg_key_open_id, 135);

    let mut tools = test_tool_defs();
    tools.push(ToolDefinition {
        tool_type: "function".to_string(),
        function: crate::tool_parser::FunctionDefinition {
            name: "ping".to_string(),
            description: None,
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {}
            })),
        },
    });

    let mut engine = GrammarEngine::new(&vocab, &[130]).unwrap();
    let compiled = engine
        .compile_poolside_family_tool_grammar(&tools, true, &HY4_TAGS, VALUE_CLOSE)
        .expect("compile must succeed");
    let mut state = GrammarState::new(&compiled, engine.vocab_size()).unwrap();

    // Accept `<tool_calls:opensource><tool_call:opensource>` as atomic tokens,
    // followed by the tool name bytes `get_weather`.
    assert!(state.accept_token(calls_open_id));
    assert!(state.accept_token(call_open_id));
    for &b in b"get_weather" {
        assert!(state.accept_token(u32::from(b)));
    }

    state.fill_bitmask();
    assert!(
        state.is_token_allowed(arg_key_open_id),
        "atomic <arg_key:opensource> token (id {arg_key_open_id}) must be allowed immediately after tool name"
    );
    assert!(state.accept_token(arg_key_open_id));

    // Parameterless tool (`ping`) must admit the atomic `</tool_call:opensource>` closer.
    let mut ping_state = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    assert!(ping_state.accept_token(calls_open_id));
    assert!(ping_state.accept_token(call_open_id));
    for &b in b"ping" {
        assert!(ping_state.accept_token(u32::from(b)));
    }
    ping_state.fill_bitmask();
    assert!(
        ping_state.is_token_allowed(call_close_id),
        "atomic </tool_call:opensource> token must be allowed after parameterless tool name"
    );
    assert!(ping_state.accept_token(call_close_id));

    // Unknown tool names after `<tool_call:opensource>` must be rejected once
    // the shared opener trigger engages.
    let mut bad_state = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    assert!(bad_state.accept_token(calls_open_id));
    assert!(bad_state.accept_token(call_open_id));
    bad_state.fill_bitmask();
    assert!(
        !bad_state.is_token_allowed(u32::from(b'u')),
        "unregistered tool prefix must be masked after <tool_call:opensource>"
    );
    assert!(!bad_state.accept_token(u32::from(b'u')));
}
