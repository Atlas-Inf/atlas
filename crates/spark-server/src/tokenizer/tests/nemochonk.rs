// SPDX-License-Identifier: AGPL-3.0-only

use super::super::chat_render::{RenderFlags, render_chat};
use super::super::jinja_helpers;
use crate::reasoning_parser::ReasoningFormat;
use base64::Engine as _;
use serde_json::json;

fn render_nemochonk(
    messages: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    flags: RenderFlags<'_>,
) -> anyhow::Result<String> {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../jinja-templates/nemochonk_nano.jinja"
    ))
    .expect("bundled NemoChonk override template must be present");
    let converted = jinja_helpers::convert_python_jinja_to_minijinja(&raw);
    let env = jinja_helpers::build_jinja_env(&converted).expect("template compiles");
    render_chat(&env, messages, tools, flags)
}

fn user(text: &str) -> serde_json::Value {
    json!({"role": "user", "content": text})
}

#[test]
fn nemochonk_reasoning_effort_levels_render_model_settings() {
    for effort in ["none", "low", "high", "max"] {
        let rendered = render_nemochonk(
            &[user("Hello")],
            None,
            RenderFlags {
                enable_thinking: true,
                reasoning_effort: Some(effort),
                ..Default::default()
            },
        )
        .unwrap();
        let suffix = if effort == "none" {
            "[THINK][/THINK]"
        } else {
            ""
        };
        assert_eq!(
            rendered,
            format!(
                "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]Hello[/INST]{suffix}"
            )
        );
    }
}

#[test]
fn nemochonk_medium_maps_to_high_and_unset_defaults_high() {
    for flags in [
        RenderFlags {
            enable_thinking: true,
            reasoning_effort: Some("medium"),
            ..Default::default()
        },
        RenderFlags {
            enable_thinking: true,
            ..Default::default()
        },
    ] {
        let rendered = render_nemochonk(&[user("Hello")], None, flags).unwrap();
        assert!(
            rendered.contains(r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#)
        );
    }
    let rendered = render_nemochonk(&[user("Hello")], None, RenderFlags::default()).unwrap();
    assert!(rendered.contains(r#"[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]"#));
}

#[test]
fn nemochonk_enable_thinking_false_without_effort_defaults_none() {
    let rendered = render_nemochonk(
        &[user("Hello")],
        None,
        RenderFlags {
            enable_thinking: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rendered.contains(r#"[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]"#));
}

#[test]
fn nemochonk_wire_efforts_normalize_to_checkpoint_vocabulary() {
    for (wire, expected) in [("minimal", "low"), ("xhigh", "max"), ("max", "max")] {
        let rendered = render_nemochonk(
            &[user("Hello")],
            None,
            RenderFlags {
                enable_thinking: true,
                reasoning_effort: Some(wire),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rendered.contains(&format!(
            r#"[MODEL_SETTINGS]{{"reasoning_effort": "{expected}"}}[/MODEL_SETTINGS]"#
        )));
    }
}

#[test]
fn nemochonk_system_prompt_precedes_model_settings() {
    let messages = [json!({"role": "system", "content": "sys"}), user("Hello")];
    let rendered = render_nemochonk(
        &messages,
        None,
        RenderFlags {
            enable_thinking: true,
            reasoning_effort: Some("high"),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        rendered,
        "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
    );
}

#[test]
fn nemochonk_multiturn_thinking_matches_v15_markup() {
    let messages = [
        user("think"),
        json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "because"},
            {"type": "text", "text": "answer"},
        ]}),
        user("next"),
    ];
    let rendered = render_nemochonk(
        &messages,
        None,
        RenderFlags {
            enable_thinking: true,
            reasoning_effort: Some("high"),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        rendered,
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]think[/INST][THINK]because[/THINK]answer</s>[INST]next[/INST]"
    );
}

#[test]
fn nemochonk_tools_and_results_match_v15_spacing() {
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    })];
    let messages = [
        user("weather?"),
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
        }]}),
        json!({"role": "tool", "content": "sunny"}),
        user("thanks"),
    ];
    let rendered = render_nemochonk(
        &messages,
        Some(&tools),
        RenderFlags {
            enable_thinking: true,
            reasoning_effort: Some("high"),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        rendered,
        "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]weather?[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]sunny[/TOOL_RESULTS][INST]thanks[/INST]"
    );
}

#[test]
fn nemochonk_rejects_unknown_effort_and_images() {
    let err = render_nemochonk(
        &[user("Hello")],
        None,
        RenderFlags {
            enable_thinking: true,
            reasoning_effort: Some("bogus"),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("reasoning_effort must be one of"));

    let err = render_nemochonk(
        &[json!({"role": "user", "content": [{"type": "image", "url": "x"}]})],
        None,
        RenderFlags::default(),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("Only text chunks"));
}

fn write_nemochonk_tekken_fixture(dir: &std::path::Path) {
    let mut vocab = Vec::new();
    for rank in 0u8..=u8::MAX {
        vocab.push(json!({
            "rank": rank,
            "token_bytes": base64::engine::general_purpose::STANDARD.encode([rank]),
        }));
    }
    for (rank, bytes) in [(256u32, b"ab".as_slice()), (257, b"abc".as_slice())] {
        vocab.push(json!({
            "rank": rank,
            "token_bytes": base64::engine::general_purpose::STANDARD.encode(bytes),
        }));
    }
    let document = json!({
        "config": {
            "pattern": "\\S+|\\s+",
            "default_vocab_size": 266,
            "default_num_special_tokens": 8,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<s>", "is_control": true},
            {"rank": 1, "token_str": "</s>", "is_control": true},
            {"rank": 2, "token_str": "[INST]", "is_control": true},
            {"rank": 3, "token_str": "[/INST]", "is_control": true},
            {"rank": 4, "token_str": "[THINK]", "is_control": false},
            {"rank": 5, "token_str": "[/THINK]", "is_control": false},
            {"rank": 6, "token_str": "[TOOL_CALLS]", "is_control": true},
            {"rank": 7, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
        ],
    });
    std::fs::write(
        dir.join("tekken.json"),
        serde_json::to_vec(&document).unwrap(),
    )
    .unwrap();
}

fn load_nemochonk_fixture() -> (tempfile::TempDir, super::super::ChatTokenizer) {
    let dir = tempfile::tempdir().unwrap();
    write_nemochonk_tekken_fixture(dir.path());
    let tokenizer = super::super::ChatTokenizer::from_model_dir(
        dir.path(),
        1,
        true,
        "nemochonk_nano",
        "",
        None,
        false,
        false,
    )
    .unwrap();
    (dir, tokenizer)
}

#[test]
fn nemochonk_mistral_control_tokens_resolve_as_single_tokens() {
    let (_dir, tokenizer) = load_nemochonk_fixture();
    let parser = ReasoningFormat::Mistral.into_parser();
    assert_eq!(parser.start_token_id(&tokenizer), Some(4));
    assert_eq!(parser.end_token_id(&tokenizer), Some(5));
    assert_eq!(tokenizer.encode("[TOOL_CALLS]").unwrap(), vec![6]);
}

#[test]
fn nemochonk_repo_root_none_uses_bundled_jinja_fallback() {
    let (_dir, tokenizer) = load_nemochonk_fixture();
    assert!(tokenizer.chat_template.contains("[INST]"));
    assert!(!tokenizer.chat_template.contains("<|im_start|>"));
    let rendered = render_chat(
        &tokenizer.jinja_env,
        &[user("Hello")],
        None,
        RenderFlags {
            enable_thinking: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rendered.contains("[INST]Hello[/INST]"));
    assert!(!rendered.contains("<|im_start|>"));
}
