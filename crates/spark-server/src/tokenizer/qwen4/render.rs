// SPDX-License-Identifier: AGPL-3.0-only

//! The render half of the checkpoint's `encoding_qwen4.py`
//! (`Qwen4ChatEncoder.encode` and the `_*` helpers it calls).

use anyhow::{Result, bail};

use super::{
    EncodeSegment, as_text, dt, effective_effort, normalize_messages, py_dumps, reasoning_to_text,
    sp,
};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";
const VISION: [&str; 3] = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
const VIDEO: [&str; 3] = ["<|vision_start|>", "<|video_pad|>", "<|vision_end|>"];
const AUDIO: [&str; 3] = ["<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"];

/// `_normalize_tools`: wrap bare function schemas in
/// `{"type": "function", "function": ...}`.
fn normalize_tools(tools: Option<&[serde_json::Value]>) -> Result<Vec<serde_json::Value>> {
    let mut out = Vec::new();
    for t in tools.unwrap_or(&[]) {
        if !t.is_object() {
            bail!("unsupported tool spec: {t}");
        }
        if t.get("type").and_then(|v| v.as_str()) == Some("function") && t.get("function").is_some()
        {
            out.push(t.clone());
        } else if let Some(f) = t.get("function") {
            out.push(serde_json::json!({"type": "function", "function": f}));
        } else {
            out.push(serde_json::json!({"type": "function", "function": t}));
        }
    }
    Ok(out)
}

/// `_render_content`: text is data; media parts are single special-token
/// marker triples; any other content value is `json.dumps`'d as data.
fn render_content(
    segs: &mut Vec<EncodeSegment>,
    content: Option<&serde_json::Value>,
) -> Result<()> {
    match content {
        None | Some(serde_json::Value::Null) => Ok(()),
        Some(serde_json::Value::String(s)) => {
            dt(segs, s.clone());
            Ok(())
        }
        Some(serde_json::Value::Array(parts)) => {
            for part in parts {
                if let Some(s) = part.as_str() {
                    dt(segs, s.to_string());
                    continue;
                }
                let ptype = part.get("type").and_then(|t| t.as_str());
                match ptype {
                    Some("text") => dt(
                        segs,
                        part.get("text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("")
                            .to_string(),
                    ),
                    Some("image" | "image_url") => sp(segs, VISION.concat()),
                    Some("video" | "video_url") => sp(segs, VIDEO.concat()),
                    Some("audio" | "audio_url") => sp(segs, AUDIO.concat()),
                    other => bail!("unsupported content part type: {other:?}"),
                }
            }
            Ok(())
        }
        Some(other) => {
            dt(segs, py_dumps(other)?);
            Ok(())
        }
    }
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools: &[serde_json::Value]) -> Result<()> {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        dt(segs, py_dumps(t)?);
        sp(segs, "\n");
    }
    sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    sp(segs, format!("{TOOL_CALL_O}\n"));
    dt(
        segs,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n",
    );
    sp(segs, TOOL_CALL_C);
    Ok(())
}

/// `_normalize_arguments`: a JSON string parses to its value (invalid JSON
/// is an error — `strict_arguments`), an object's items expand in order, a
/// list expands each dict's items.
fn normalize_arguments(arguments: Option<&serde_json::Value>) -> Result<Vec<(String, String)>> {
    let pairs = |v: &serde_json::Value| -> Result<Vec<(String, String)>> {
        match v {
            serde_json::Value::Object(map) => map
                .iter()
                .map(|(k, v)| Ok((k.clone(), as_text(v)?)))
                .collect(),
            _ => bail!("unsupported arguments type"),
        }
    };
    let Some(args) = arguments else {
        return Ok(Vec::new());
    };
    match args {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::String(s) => {
            let s = s.trim();
            if s.is_empty() {
                return Ok(Vec::new());
            }
            match serde_json::from_str::<serde_json::Value>(s) {
                Ok(v) => normalize_arguments(Some(&v)),
                Err(_) => bail!("tool arguments not valid JSON: {args}"),
            }
        }
        serde_json::Value::Object(_) => pairs(args),
        serde_json::Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                if !item.is_object() {
                    bail!("list argument element must be dict, got {item}");
                }
                out.extend(pairs(item)?);
            }
            Ok(out)
        }
        _ => bail!("unsupported arguments type"),
    }
}

/// One `<tool_call>` block (`_tool_call_segments`): the delimiters are
/// control tokens; the whole XML-ish body is one data segment so its token
/// ids are those of continuously tokenized text.
fn tool_call_segments(segs: &mut Vec<EncodeSegment>, tc: &serde_json::Value) -> Result<()> {
    let (name, arguments) = if tc.get("function").is_some_and(|f| f.is_object()) {
        let f = &tc["function"];
        (
            f.get("name").and_then(|n| n.as_str()).unwrap_or(""),
            f.get("arguments"),
        )
    } else {
        (
            tc.get("name").and_then(|n| n.as_str()).unwrap_or(""),
            tc.get("arguments"),
        )
    };
    let mut body = format!("<function={name}>\n");
    for (k, v) in normalize_arguments(arguments)? {
        body.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    body.push_str("</function>\n");
    sp(segs, format!("{TOOL_CALL_O}\n"));
    dt(segs, body);
    sp(segs, TOOL_CALL_C);
    Ok(())
}

fn role(m: &serde_json::Value) -> &str {
    m.get("role").and_then(|r| r.as_str()).unwrap_or("")
}

/// `Qwen4ChatEncoder.encode`: messages + tools -> the segment list. When
/// `allow_continue_final` and the last input message is `assistant`, the
/// turn is left open (no `<|im_end|>`, no generation prompt).
pub(crate) fn encode_segments(
    messages: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    preserve_thinking: Option<bool>,
    allow_continue_final: bool,
) -> Result<Vec<EncodeSegment>> {
    let effort = effective_effort(enable_thinking, reasoning_effort)?;
    let continue_final =
        allow_continue_final && messages.last().is_some_and(|m| role(m) == "assistant");
    let mut msgs = normalize_messages(messages, preserve_thinking)?;
    let tools = normalize_tools(tools)?;

    // Reasoning effort instructions open the conversation; tools attach to
    // message 0, which is now always a system turn.
    msgs.insert(
        0,
        serde_json::json!({"role": "system", "content": format!("Reasoning effort is set to {effort}.")}),
    );

    let mut segs = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        match role(m) {
            "system" => {
                sp(&mut segs, format!("{IM_START}system\n"));
                let mut content_segs = Vec::new();
                render_content(&mut content_segs, m.get("content"))?;
                let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                segs.extend(content_segs);
                if i == 0 && !tools.is_empty() {
                    // Zero-text cache anchors take no separator.
                    if has_text {
                        sp(&mut segs, "\n\n");
                    }
                    render_tools_block(&mut segs, &tools)?;
                }
                sp(&mut segs, format!("{IM_END}\n"));
            }
            "user" => {
                sp(&mut segs, format!("{IM_START}user\n"));
                render_content(&mut segs, m.get("content"))?;
                sp(&mut segs, format!("{IM_END}\n"));
            }
            "tool" => {
                sp(&mut segs, format!("{IM_START}tool\n"));
                render_content(&mut segs, m.get("content"))?;
                // Association ids and legacy wrappers are not rendered.
                sp(&mut segs, format!("\n{IM_END}\n"));
            }
            "assistant" => {
                sp(&mut segs, format!("{IM_START}assistant\n"));
                let mut content_block = Vec::new();
                render_content(&mut content_block, m.get("content"))?;
                // Canonicalize only the outer data-text boundaries of the
                // content, stopping at the first media/control segment.
                for segment in &mut content_block {
                    if segment.text.is_empty() {
                        continue;
                    }
                    if segment.allow_special {
                        break;
                    }
                    segment.text = segment.text.trim_start().to_string();
                    if !segment.text.is_empty() {
                        break;
                    }
                }
                for segment in content_block.iter_mut().rev() {
                    if segment.text.is_empty() {
                        continue;
                    }
                    if segment.allow_special {
                        break;
                    }
                    segment.text = segment.text.trim_end().to_string();
                    if !segment.text.is_empty() {
                        break;
                    }
                }
                sp(&mut segs, THINK_O);
                dt(
                    &mut segs,
                    reasoning_to_text(m.get("reasoning_content"))?
                        .trim()
                        .to_string(),
                );
                sp(&mut segs, THINK_C);
                segs.extend(content_block);
                for tc in m
                    .get("tool_calls")
                    .and_then(|t| t.as_array())
                    .cloned()
                    .unwrap_or_default()
                {
                    tool_call_segments(&mut segs, &tc)?;
                }
                if !(continue_final && i == msgs.len() - 1) {
                    sp(&mut segs, IM_END);
                    sp(&mut segs, "\n");
                }
            }
            other => bail!("unsupported message role: {other:?}"),
        }
    }

    if !continue_final {
        // Generation prompt. Adaptive mode: with thinking off the think
        // block is pre-closed (deliberately no padding newline).
        sp(&mut segs, format!("{IM_START}assistant\n"));
        sp(&mut segs, THINK_O);
        if effort == "off" {
            sp(&mut segs, THINK_C);
        }
    }
    Ok(segs)
}
