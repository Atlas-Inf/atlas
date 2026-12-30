// SPDX-License-Identifier: AGPL-3.0-only

use super::super::chat_render::{RenderFlags, render_chat};
use super::super::jinja_helpers;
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
        assert_eq!(
            rendered,
            format!(
                "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]Hello[/INST]"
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
            reasoning_effort: Some("xhigh"),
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
