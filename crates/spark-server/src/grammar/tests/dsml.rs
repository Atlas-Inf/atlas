// SPDX-License-Identifier: AGPL-3.0-only

//! The forced DSML call of both DeepSeek dialects. What the grammar admits is
//! judged by the parser that reads it: a call the parser drops was not forced.

use super::*;
use crate::tool_parser::{IncomingFunction, IncomingToolCall, ToolCallFormat, parse_tool_calls};
use serde_json::{Value, json};
use xgrammar::{CompiledGrammar, GrammarMatcher};

const DIALECTS: [ToolCallFormat; 2] = [ToolCallFormat::DeepseekV4, ToolCallFormat::DeepseekV41];
const EOS: u32 = 130;

fn tool(name: &str, parameters: Value) -> ToolDefinition {
    serde_json::from_value(json!({
        "type": "function",
        "function": {"name": name, "parameters": parameters}
    }))
    .unwrap()
}

fn engine() -> GrammarEngine {
    let mut vocab = test_vocab();
    vocab.extend(
        [
            "｜DSML｜",
            "｜",
            "</",
            "\n\n",
            "\">\n",
            "\">",
            " name=\"",
            "\" string=\"",
            "true",
            "false",
        ]
        .map(String::from),
    );
    GrammarEngine::new(&vocab, &[EOS as i32]).unwrap()
}

fn forced(format: ToolCallFormat, tools: &[ToolDefinition]) -> CompiledGrammar {
    format
        .into_parser()
        .compile_tool_grammar(&mut engine(), tools, false)
        .expect("a forced DSML call has a grammar")
        .expect("compile must succeed")
}

/// The call as the checkpoint writes it: after the blank line that ends the
/// (here empty) answer text.
fn written(format: ToolCallFormat, name: &str, args: &Value) -> String {
    let call = IncomingToolCall {
        id: None,
        function: IncomingFunction {
            name: name.into(),
            arguments: args.to_string(),
        },
    };
    format!("\n\n{}", format.into_parser().format_tool_calls(&[call]))
}

fn accepts(compiled: &CompiledGrammar, text: &str) -> bool {
    let mut matcher = GrammarMatcher::new(compiled, None, true, -1).unwrap();
    matcher.accept_string(text, false) && matcher.is_terminated()
}

/// `args` as the only call `text` parses to.
fn parsed(text: &str) -> Option<(String, Value)> {
    let (content, calls) = parse_tool_calls(text);
    match &calls[..] {
        [call] if content.is_none() => Some((
            call.function.name.clone(),
            serde_json::from_str(&call.function.arguments).unwrap(),
        )),
        _ => None,
    }
}

/// Which of `args` the forced call to a tool with `parameters` can express.
fn takes(parameters: Value, args: Value) -> bool {
    let verdicts = DIALECTS.map(|format| {
        let compiled = forced(format, &[tool("f", parameters.clone())]);
        let text = written(format, "f", &args);
        assert_eq!(parsed(&text), Some(("f".into(), args.clone())), "fixture");
        accepts(&compiled, &text)
    });
    assert_eq!(verdicts[0], verdicts[1], "the dialects differ in tags only");
    verdicts[0]
}

fn plan() -> Value {
    json!({
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "mode": {"type": "string", "enum": ["fast", "slow"]},
            "count": {"type": "integer"},
            "steps": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "kind": {"type": "string", "enum": ["read", "write"]},
                    "meta": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                             "required": ["ok"]}
                },
                "required": ["id", "kind", "meta"]
            }},
            "note": {"type": "string"}
        },
        "required": ["title", "mode", "steps"]
    })
}

#[test]
fn a_forced_call_takes_nested_objects_enums_and_raw_strings() {
    let steps = json!([{"id": 1, "kind": "read", "meta": {"ok": true}}]);
    for title in [
        "Plan",
        "",
        "if a < b {\n\t\"x\" </div> <｜DSML｜",
        "ends with <",
        "日本語",
    ] {
        assert!(
            takes(
                plan(),
                json!({"title": title, "mode": "fast", "steps": steps})
            ),
            "{title:?}"
        );
    }
    let full = json!({"title": "t", "mode": "slow", "count": 3, "steps": [], "note": "n"});
    assert!(takes(plan(), full));
    // A key left out, a value outside its enum, a wrong type at any depth.
    for args in [
        json!({"title": "t", "mode": "fast"}),
        json!({"title": "t", "mode": "medium", "steps": []}),
        json!({"title": 4, "mode": "fast", "steps": []}),
        json!({"title": "t", "mode": "fast", "count": "3", "steps": []}),
        json!({"title": "t", "mode": "fast", "steps": [{"id": 1, "kind": "x", "meta": {"ok": true}}]}),
        json!({"title": "t", "mode": "fast", "steps": [{"id": 1, "kind": "read", "meta": {}}]}),
        json!({"title": "t", "mode": "fast", "steps": [], "extra": 1}),
    ] {
        assert!(!takes(plan(), args.clone()), "{args}");
    }
}

#[test]
fn only_one_call_of_an_offered_tool_ends_a_forced_turn() {
    let tools = [
        tool(
            "files::read",
            json!({"type": "object", "properties": {"path": {"type": "string"}},
                                    "required": ["path"]}),
        ),
        tool("now", json!({"type": "object", "properties": {}})),
        ToolDefinition {
            function: crate::tool_parser::FunctionDefinition {
                name: "ping".into(),
                description: None,
                parameters: None,
            },
            tool_type: "function".into(),
        },
    ];
    for (format, other) in [(DIALECTS[0], DIALECTS[1]), (DIALECTS[1], DIALECTS[0])] {
        let compiled = forced(format, &tools);
        let read = written(format, "files::read", &json!({"path": "/tmp/x"}));
        for text in [
            &read,
            &written(format, "now", &json!({})),
            &written(format, "ping", &json!({})),
        ] {
            assert!(accepts(&compiled, text), "{text}");
        }
        for text in [
            "Paris is lovely in the spring.".to_string(),
            format!("I will read it.{read}"),
            format!("{read}{read}"),
            format!("{read}\nDone."),
            written(format, "write", &json!({"path": "/tmp/x"})),
            written(format, "now", &json!({"path": "/tmp/x"})),
            written(other, "files::read", &json!({"path": "/tmp/x"})),
        ] {
            assert!(!accepts(&compiled, &text), "{text}");
        }
    }
}

/// The parser drops a call whose parameter repeats, whose `string="false"`
/// value is no JSON, or whose value holds an outer closing tag.
#[test]
fn a_call_the_parser_would_drop_is_not_admitted() {
    let parameters = json!({"type": "object", "required": ["s", "n"],
        "properties": {"s": {"type": "string"}, "n": {"type": "integer"}}});
    for format in DIALECTS {
        let compiled = forced(format, &[tool("f", parameters.clone())]);
        let good = written(format, "f", &json!({"s": "x", "n": 7}));
        assert!(accepts(&compiled, &good));
        let s_line = good.lines().find(|l| l.contains("name=\"s\"")).unwrap();
        let closing = good.lines().rev().take(2).map(String::from);
        let mut broken = vec![
            good.replace(s_line, &format!("{s_line}\n{s_line}")),
            good.replace(">7<", ">seven<"),
            good.replace("string=\"false\"", "string=\"true\""),
        ];
        broken.extend(closing.map(|tag| good.replace(">x<", &format!(">{tag}<"))));
        for text in broken {
            assert_ne!(text, good);
            assert_eq!(parsed(&text).filter(|(_, a)| a["n"] == 7), None, "{text}");
            assert!(!accepts(&compiled, &text), "{text}");
        }
    }
}

#[test]
fn a_value_with_several_types_is_written_as_the_one_it_has() {
    let nullable = |s: Value| json!({"type": "object", "properties": {"v": s}, "required": ["v"]});
    for schema in [
        json!({"type": ["string", "null"]}),
        json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
        json!({"oneOf": [{"const": "a"}, {"type": "string"}, {"type": "string"}, {"type": "null"}]}),
        json!({"enum": ["a", null]}),
    ] {
        assert!(
            takes(nullable(schema.clone()), json!({"v": "a"})),
            "{schema}"
        );
        assert!(
            takes(nullable(schema.clone()), json!({"v": null})),
            "{schema}"
        );
        assert!(
            !takes(nullable(schema.clone()), json!({"v": 1})),
            "{schema}"
        );
    }
    assert!(takes(nullable(json!({"const": 5})), json!({"v": 5})));
    assert!(!takes(nullable(json!({"const": 5})), json!({"v": 6})));
    // A property that names no type takes any value.
    for v in [
        json!("text"),
        json!(1.5),
        json!([1, "a"]),
        json!({"a": {"b": null}}),
        json!(true),
    ] {
        assert!(takes(
            nullable(json!({"description": "any"})),
            json!({"v": v})
        ));
    }
}

#[test]
fn an_open_schema_takes_parameters_it_does_not_name() {
    let open = json!({"type": "object"});
    assert!(takes(open.clone(), json!({})));
    assert!(takes(open, json!({"q": "x", "$top": 3})));
    let typed = json!({"type": "object", "properties": {"id": {"type": "integer"}},
        "required": ["id"], "additionalProperties": {"type": "string"}});
    assert!(takes(typed.clone(), json!({"id": 1})));
    assert!(takes(typed.clone(), json!({"id": 1, "tag": "x", "b": "y"})));
    assert!(!takes(typed.clone(), json!({"id": 1, "tag": 2})));
    assert!(!takes(typed, json!({"tag": "x"})));
}

/// A type that refers to itself twice doubles with every level it is inlined.
#[test]
fn a_self_referencing_schema_compiles_and_still_binds() {
    let tree = json!({
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Node"}, "color": {"$ref": "#/$defs/Color"}},
        "required": ["root", "color"],
        "$defs": {
            "Color": {"type": "string", "enum": ["red", "blue"]},
            "Node": {"type": "object", "required": ["value"], "properties": {
                "value": {"type": "integer"},
                "left": {"$ref": "#/$defs/Node"},
                "right": {"$ref": "#/$defs/Node"}
            }}
        }
    });
    let started = std::time::Instant::now();
    let deep =
        json!({"value": 1, "right": {"value": 2, "right": {"value": 3, "left": {"value": 4}}}});
    assert!(takes(tree.clone(), json!({"root": deep, "color": "red"})));
    assert!(!takes(
        tree.clone(),
        json!({"root": {"value": 1, "right": {"value": "2"}}, "color": "red"})
    ));
    assert!(!takes(
        tree,
        json!({"root": {"value": 1}, "color": "green"})
    ));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
}

/// References past the inlined ones, to definitions of every shape.
#[test]
fn a_schema_of_many_references_compiles() {
    let mut properties = serde_json::Map::new();
    for i in 0..40 {
        properties.insert(format!("c{i}"), json!({"$ref": "#/$defs/Color"}));
    }
    properties.insert("any".into(), json!({"$ref": "#/$defs/Any"}));
    let schema = json!({"type": "object", "properties": properties, "required": ["c39", "any"],
        "$defs": {"Color": {"enum": ["red", "blue"]}, "Any": true}});
    for any in [json!("text"), json!({"a": [1]})] {
        assert!(takes(
            schema.clone(),
            json!({"c0": "red", "c39": "blue", "any": any})
        ));
    }
    assert!(!takes(schema, json!({"c39": "green", "any": 1})));
}

/// `tool_choice: "auto"` decodes as it did before the forced grammar.
#[test]
fn auto_keeps_no_grammar() {
    for format in DIALECTS {
        assert!(
            format
                .into_parser()
                .compile_tool_grammar(&mut engine(), &test_tool_defs(), true)
                .is_none()
        );
    }
}

/// Any path of legal tokens ends in one call the parser reads, with every
/// required parameter: random tokens, then the raw string closed and the rest
/// completed.
#[test]
fn every_path_of_legal_tokens_is_one_readable_call() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut pick = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let parameters = json!({"type": "object", "required": ["mode", "title", "steps"],
        "properties": {
            "mode": {"enum": ["fast", 2]},
            "title": {"type": "string"},
            "dry": {"type": "boolean"},
            "steps": plan()["properties"]["steps"]
    }});
    for format in DIALECTS {
        let mut engine = engine();
        let compiled = format
            .into_parser()
            .compile_tool_grammar(&mut engine, &[tool("f", parameters.clone())], false)
            .unwrap()
            .unwrap();
        let vocab = compiled.tokenizer_info().clone();
        let sample = written(format, "f", &json!({"title": ""}));
        let (_, tail) = sample.split_once("string=\"true\">").unwrap();
        let param_close = tail.lines().next().unwrap();
        for walk in 0..60 {
            let mut gs = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
            let mut bytes: Vec<u8> = Vec::new();
            let random = pick(400);
            for step in 0.. {
                let text = String::from_utf8(bytes.clone()).unwrap();
                let titled = text.split_once("name=\"title\" string=\"true\">");
                if gs.stop_legal(&[EOS]) {
                    break;
                }
                if step >= random && titled.is_some_and(|(_, t)| !t.contains(param_close)) {
                    for c in param_close.chars() {
                        let tok = (0..engine.vocab_size() as u32)
                            .find(|&t| {
                                vocab.decoded_vocab()[t as usize] == c.to_string().as_bytes()
                            })
                            .unwrap();
                        assert!(gs.accept_token(tok), "walk {walk}: {text}");
                    }
                    bytes.extend(param_close.as_bytes());
                    continue;
                }
                if step >= random && titled.is_some() {
                    let close = gs.completion_token_ids(4096).expect("a legal close exists");
                    for tok in close {
                        assert!(gs.accept_token(tok as u32));
                        bytes.extend(vocab.decoded_vocab()[tok as usize].iter());
                    }
                    break;
                }
                assert!(gs.fill_bitmask());
                let legal: Vec<u32> = (0..engine.vocab_size() as u32)
                    .filter(|&t| t != EOS && gs.is_token_allowed(t))
                    .collect();
                assert!(!legal.is_empty(), "walk {walk} is stuck: {text}");
                let tok = legal[pick(legal.len())];
                assert!(gs.accept_token(tok));
                bytes.extend(vocab.decoded_vocab()[tok as usize].iter());
            }
            let text = String::from_utf8(bytes).unwrap();
            let (name, args) = parsed(&text).unwrap_or_else(|| panic!("walk {walk}: {text}"));
            assert_eq!(name, "f");
            assert!(args["mode"] == "fast" || args["mode"] == 2, "{text}");
            assert!(
                args["steps"].is_array() && args["title"].is_string(),
                "{text}"
            );
        }
    }
}

/// The blank line before the block is no answer text.
#[test]
fn a_streamed_forced_call_leaks_no_text() {
    use crate::tool_parser::{DetectorOutput, StreamingToolDetector};
    for format in DIALECTS {
        let text = written(format, "f", &json!({"path": "/tmp/x"}));
        for width in [1, 3, 64] {
            let mut detector = StreamingToolDetector::new();
            let chars: Vec<char> = text.chars().collect();
            let mut outputs: Vec<DetectorOutput> = chars
                .chunks(width)
                .flat_map(|c| detector.process(&c.iter().collect::<String>()))
                .collect();
            outputs.extend(detector.flush());
            let mut calls = 0;
            for output in outputs {
                match output {
                    DetectorOutput::Content(c) => assert_eq!(c, "", "width {width}"),
                    DetectorOutput::ToolCall(..) => calls += 1,
                    _ => {}
                }
            }
            assert_eq!(calls, 1, "width {width}");
        }
    }
}
