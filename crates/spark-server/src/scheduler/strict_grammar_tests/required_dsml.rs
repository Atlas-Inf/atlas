// SPDX-License-Identifier: AGPL-3.0-only

//! A forced DeepSeek call is armed strict: DSML has no opener token, so the
//! tool-turn guards cannot see its body and would cut a long argument as
//! prose, and a refusal must never fall back to free text.

use super::tool_or_json::tools;
use super::*;
use crate::scheduler::types::tool_request_for;
use crate::tool_parser::{DeepseekDsmlParser, ToolCallParser};

fn spec(parser: DeepseekDsmlParser, use_triggers: bool) -> GrammarSpec {
    GrammarSpec::ToolCall {
        tools: tools(),
        parser: std::sync::Arc::new(parser),
        use_triggers,
    }
}

#[test]
fn a_forced_dsml_call_is_strict_with_thinking_on_and_off() {
    for parser in [|| DeepseekDsmlParser::V4, || DeepseekDsmlParser::V41] {
        for opens_in_thinking in [false, true] {
            let mut gs = compile(spec(parser(), false), opens_in_thinking).unwrap();
            assert!(gs.is_strict());
            assert!(!tool_request_for(Some(&gs), false), "never prose-budgeted");
            // Thinking on: the grammar starts after `</think>`.
            assert_eq!(gs.masks_first_token(), !opens_in_thinking);
            assert!(gs.fill_bitmask());
            assert!(gs.is_token_allowed(b'\n' as u32), "the call's blank line");
            assert!(!gs.is_token_allowed(b'P' as u32), "prose");
            assert!(!gs.is_token_allowed(EOS), "an empty answer");
        }
    }
}

#[test]
fn an_auto_dsml_request_decodes_without_a_grammar() {
    assert!(compile(spec(DeepseekDsmlParser::V41, true), false).is_none());
}

#[test]
fn a_forced_call_that_cannot_be_armed_is_refused_not_answered() {
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let mut sink = ResponseSink::Blocking(Some(tx));
    let err = compile_grammar_state(
        &mut None,
        &Some(spec(DeepseekDsmlParser::V41, false)),
        &[EOS],
        false,
        None,
        None,
        &mut sink,
    )
    .err()
    .expect("an unarmable forced call is an error");
    assert!(format!("{err:#}").contains("tool_choice"), "{err:#}");
    let sent = rx.try_recv().expect("client is told").err().unwrap();
    assert!(sent.is::<crate::api::InvalidRequestError>());
}

#[test]
fn only_dsml_arms_a_forced_call_strict() {
    assert!(DeepseekDsmlParser::V41.strict_required_grammar());
    assert!(!crate::tool_parser::PoolsideV1Parser.strict_required_grammar());
}

/// DFlash/DSpark drafts under the grammar, from inside `<think>` through the
/// whole call: every row carries its own mask, and a bad draft ends the span.
#[test]
fn a_drafted_forced_call_is_verified_row_by_row() {
    use crate::scheduler::strict_spec::row_masks;
    let mut vocab: Vec<String> = (0u8..128).map(|b| (b as char).to_string()).collect();
    vocab.extend(["｜DSML｜", "<think>", "</think>", "<eos>"].map(String::from));
    let (bar, start, end, eos) = (128u32, 129u32, 130u32, 131u32);
    let ids = |text: &str| -> Vec<u32> {
        let parts: Vec<Vec<u32>> = text
            .split("｜DSML｜")
            .map(|part| part.bytes().map(u32::from).collect())
            .collect();
        parts.join(&bar)
    };
    for parser in [DeepseekDsmlParser::V4, DeepseekDsmlParser::V41] {
        let mut engine = crate::grammar::GrammarEngine::new(&vocab, &[eos as i32]).unwrap();
        let tools = tools();
        let compiled = parser
            .compile_tool_grammar(&mut engine, &tools, false)
            .unwrap()
            .unwrap();
        let mut gs = GrammarState::new(&compiled, engine.vocab_size())
            .unwrap()
            .strict_output(true);
        let call = crate::tool_parser::IncomingToolCall {
            id: None,
            function: crate::tool_parser::IncomingFunction {
                name: tools[0].function.name.clone(),
                arguments: r#"{"location":"Paris"}"#.into(),
            },
        };
        let call = ids(&format!("\n\n{}", parser.format_tool_calls(&[call])));
        let words = vocab.len().div_ceil(32);
        let mut verify = |drafts: &[u32]| {
            let v = row_masks(&mut gs, true, (Some(start), Some(end)), drafts, vocab.len());
            assert_eq!(gs.num_history_steps(), 0, "the walk is rolled back");
            let v = v.unwrap();
            let legal = v.masks.chunks(words).map(|row| {
                (0..vocab.len() as u32)
                    .filter(|&t| row[t as usize / 32] >> (t % 32) & 1 == 1)
                    .collect::<Vec<u32>>()
            });
            (legal.collect::<Vec<_>>(), v.drafts)
        };
        let thought = [ids("ok"), vec![end]].concat();
        let drafts = [thought.clone(), call.clone()].concat();
        let (rows, kept) = verify(&drafts);
        assert_eq!(kept, drafts, "a legal call loses no draft");
        assert!(rows[..3].iter().all(|row| row.len() == vocab.len()));
        for (row, token) in rows[3..].iter().zip(&call) {
            assert!(row.contains(token));
            assert!(![start, end, eos].iter().any(|t| row.contains(t)));
        }
        assert_eq!(rows.last().unwrap(), &[eos], "one call, then the end");
        // Prose after `</think>`: the span ends there, its bonus row masked.
        let (rows, kept) = verify(&[thought.clone(), ids("Paris")].concat());
        assert_eq!(kept, thought);
        assert_eq!(rows.last().unwrap(), &[b'\n' as u32]);
    }
}
