// SPDX-License-Identifier: AGPL-3.0-only

//! Local-only check for the published Muse Glimmer chat template.
//!
//! The checkpoint's template uses HF `{% generation %}` blocks, `namespace`,
//! `tojson`, and `raise_exception`. This test exercises the same minijinja
//! path the server uses when `/tmp/glimmer-meta` has the published files.

use std::path::Path;

use super::super::chat_render::{RenderFlags, render_chat};
use super::super::jinja_helpers;
use super::*;

const BUNDLED_MUSE_GLIMMER: &str =
    include_str!("../../../../../jinja-templates/muse_glimmer.jinja");

fn muse_tools() -> Vec<serde_json::Value> {
    vec![json!({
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
    })]
}

fn muse_turns() -> Vec<serde_json::Value> {
    vec![
        json!({"role": "user", "content": "weather?"}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_0", "content": "sunny"}),
        json!({"role": "user", "content": "thanks"}),
    ]
}

fn render_bundled(effort: &str) -> String {
    let converted = jinja_helpers::convert_python_jinja_to_minijinja(BUNDLED_MUSE_GLIMMER);
    let env = jinja_helpers::build_jinja_env(&converted).expect("template compiles");
    render_chat(
        &env,
        &muse_turns(),
        Some(&muse_tools()),
        RenderFlags {
            enable_thinking: true,
            reasoning_effort: Some(effort),
            ..Default::default()
        },
    )
    .expect("template renders")
}

#[test]
fn bundled_muse_template_compiles_and_renders_tool_turns_and_efforts() {
    for (effort, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
        let rendered = render_bundled(effort);
        assert!(
            rendered.contains(&format!("Reasoning strength: {strength}.")),
            "{effort}: {rendered}"
        );
        assert!(
            rendered.contains("<|start|>tool get_weather<|message|>"),
            "{effort}: {rendered}"
        );
        assert!(
            rendered.ends_with("<|start|>assistant"),
            "{effort}: {rendered}"
        );
    }
}

#[test]
fn upstream_namespace_conditional_is_normalized_before_compiling() {
    let upstream = BUNDLED_MUSE_GLIMMER.replace(
        "namespace(name=tcid or '')",
        "namespace(name=tcid if tcid else '')",
    );
    assert!(upstream.contains("namespace(name=tcid if tcid else '')"));
    let converted = jinja_helpers::convert_python_jinja_to_minijinja(&upstream);
    assert!(converted.contains("namespace(name=tcid or '')"));
    jinja_helpers::build_jinja_env(&converted).expect("upstream-shaped template compiles");
}

#[test]
fn renders_published_muse_template_when_present() {
    let dir = Path::new("/tmp/glimmer-meta");
    if !dir.join("tokenizer.json").exists() || !dir.join("chat_template.jinja").exists() {
        return;
    }
    let tok =
        ChatTokenizer::from_model_dir(dir, 200001, true, "muse_glimmer", "", None, false, false)
            .expect("load Muse tokenizer");
    let messages = vec![json!({"role": "user", "content": "Say hello."})];
    let ids = tok
        .apply_chat_template_jinja_with_effort(&messages, None, true, false, Some("xhigh"), None)
        .expect("render Muse template");
    assert!(!ids.is_empty());
    let text = tok.decode(&ids).unwrap();
    assert!(text.contains("Reasoning strength: 512."), "{text}");
    assert!(text.ends_with("<|start|>assistant"), "{text}");
}
