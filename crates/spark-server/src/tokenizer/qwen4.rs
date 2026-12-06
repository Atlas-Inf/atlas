// SPDX-License-Identifier: AGPL-3.0-only

//! Checkpoint-native Qwen4 chat protocol encoding.
//!
//! A faithful port of the checkpoint's `encoding_qwen4.py`
//! (`Qwen4ChatEncoder`): the rendered conversation is an ordered list of
//! [`EncodeSegment`]s, each tagged `allow_special`. Only protocol
//! delimiters are encoded with special tokens recognized; message and
//! tool-call data encodes on a plain (added-token-free) tokenizer, so data
//! cannot inject control tokens.

use anyhow::{Result, bail};

/// One contiguous chunk of the rendered conversation: `text` encoded with
/// special tokens recognized only when `allow_special`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

fn sp(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text,
            allow_special: true,
        });
    }
}

fn dt(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text,
            allow_special: false,
        });
    }
}

/// `json.dumps(v, ensure_ascii=False)`: `", "` / `": "` separators, keys in
/// insertion order, non-ASCII kept.
fn py_dumps(v: &serde_json::Value) -> Result<String> {
    let mut buf = Vec::new();
    let mut ser =
        serde_json::Serializer::with_formatter(&mut buf, super::jinja_helpers::PythonJsonFormatter);
    serde::Serialize::serialize(v, &mut ser)?;
    Ok(String::from_utf8(buf)?)
}

/// `str` verbatim, anything else `json.dumps` (the encoder's `_as_text`).
fn as_text(v: &serde_json::Value) -> Result<String> {
    match v {
        serde_json::Value::String(s) => Ok(s.clone()),
        other => py_dumps(other),
    }
}

/// The encoder's `THINKING_MAPPING`: `(enable_thinking, reasoning_effort)`
/// -> effective effort, where the upstream `"none"` spells `"off"` and
/// conflicting controls are rejected like `normalize_thinking_controls`.
fn effective_effort(enable_thinking: bool, reasoning_effort: Option<&str>) -> Result<&'static str> {
    let effort = match reasoning_effort {
        None => None,
        Some("none") => Some("off"),
        Some(e @ ("xhigh" | "high" | "low" | "off")) => Some(e),
        Some(other) => bail!(
            "unsupported reasoning_effort value: {other:?}, expected one of \
             (\"xhigh\", \"high\", \"low\", \"off\")"
        ),
    };
    match (enable_thinking, effort) {
        (false, None | Some("off")) => Ok("off"),
        (true, None) => Ok("high"),
        (true, Some("xhigh")) => Ok("xhigh"),
        (true, Some("high")) => Ok("high"),
        (true, Some("low")) => Ok("low"),
        (false, Some(_)) | (true, Some(_)) => bail!(
            "conflict thinking settings: enable_thinking={enable_thinking} \
             reasoning_effort={reasoning_effort:?}"
        ),
    }
}

/// `reasoning_content` -> the think block's inner text (`_reasoning_to_text`):
/// str verbatim, parts list concatenated (`text` parts by their text, any
/// other part stringified as data), anything else `json.dumps`, null -> "".
fn reasoning_to_text(reasoning: Option<&serde_json::Value>) -> Result<String> {
    match reasoning {
        None | Some(serde_json::Value::Null) => Ok(String::new()),
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(serde_json::Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    serde_json::Value::String(s) => out.push_str(s),
                    serde_json::Value::Object(map)
                        if map.get("type").is_none_or(|t| t.as_str() == Some("text")) =>
                    {
                        out.push_str(map.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                    }
                    other => out.push_str(&py_dumps(other)?),
                }
            }
            Ok(out)
        }
        Some(other) => py_dumps(other),
    }
}

/// Message normalization shared by rendering (`normalize_messages`):
/// `developer` -> `system`, `reasoning` -> `reasoning_content`,
/// `preserve_thinking == Some(false)` clears reasoning on assistant turns
/// strictly before the last user turn, then tool results are reordered.
fn normalize_messages(
    messages: &[serde_json::Value],
    preserve_thinking: Option<bool>,
) -> Result<Vec<serde_json::Value>> {
    let mut msgs = messages.to_vec();
    for m in &mut msgs {
        let Some(map) = m.as_object_mut() else {
            bail!("unsupported message: {m}");
        };
        if map.get("role").and_then(|r| r.as_str()) == Some("developer") {
            map.insert("role".into(), serde_json::Value::from("system"));
        }
        let role = map.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            bail!(
                "unsupported message role: {role:?}, expected (\"system\", \"user\", \"assistant\", \"tool\")"
            );
        }
        if !map.contains_key("reasoning_content")
            && let Some(r) = map.remove("reasoning")
        {
            map.insert("reasoning_content".into(), r);
        }
    }

    if preserve_thinking == Some(false) {
        // A tool or system message does not begin a new user task; with no
        // user turn, retain all reasoning rather than guess a boundary.
        let last_user = msgs
            .iter()
            .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"));
        if let Some(last_user) = last_user {
            for m in &mut msgs[..last_user] {
                if m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                    m["reasoning_content"] = serde_json::json!([]);
                }
            }
        }
    }
    reorder_tool_results(msgs)
}

/// `tool_calls[*].id` -> (1-based position, function name). Malformed or
/// id-less entries are skipped; a duplicate id keeps its first occurrence.
fn tool_call_id_index(
    tool_calls: Option<&serde_json::Value>,
) -> std::collections::HashMap<String, (usize, serde_json::Value)> {
    let mut index = std::collections::HashMap::new();
    let Some(list) = tool_calls.and_then(|t| t.as_array()) else {
        return index;
    };
    for (position, tc) in list.iter().enumerate() {
        let Some(id) = tc.get("id") else { continue };
        let key = match id {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        if index.contains_key(&key) {
            continue;
        }
        let name = tc
            .get("function")
            .filter(|f| f.is_object())
            .and_then(|f| f.get("name"))
            .or_else(|| tc.get("name"))
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        index.insert(key, (position + 1, name));
    }
    index
}

/// `_reorder_tool_results`: each run of consecutive `tool` messages is
/// stably sorted to the preceding assistant's `tool_calls` order, matched
/// by `tool_call_id` (falling back to `id`). A run with any unresolved
/// member keeps its original order.
fn reorder_tool_results(messages: Vec<serde_json::Value>) -> Result<Vec<serde_json::Value>> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index = std::collections::HashMap::new();
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        let role = m.get("role").and_then(|r| r.as_str());
        if role == Some("assistant") {
            id_index = tool_call_id_index(m.get("tool_calls"));
            out.push(m.clone());
            i += 1;
            continue;
        }
        if role != Some("tool") {
            out.push(m.clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, serde_json::Value, serde_json::Value)> = Vec::new();
        let mut unresolved = false;
        while i < messages.len() && messages[i].get("role").and_then(|r| r.as_str()) == Some("tool")
        {
            let tm = messages[i].clone();
            let off = run.len();
            let cid = tm.get("tool_call_id").or_else(|| tm.get("id"));
            let matched = cid.and_then(|c| {
                let key = match c {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                id_index.get(&key)
            });
            match matched {
                None => {
                    unresolved = true;
                    run.push((None, off, tm, serde_json::Value::Null));
                }
                Some((pos, name)) => run.push((Some(*pos), off, tm, name.clone())),
            }
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|t| t.2));
        } else {
            run.sort_by_key(|t| (t.0, t.1));
            for (_, _, mut tool_message, name) in run {
                // The matched call is authoritative (metadata only; the
                // fields are not rendered by the tool turn).
                if !name.is_null()
                    && let Some(map) = tool_message.as_object_mut()
                {
                    map.insert("tool".into(), name.clone());
                    if map.contains_key("name") {
                        map.insert("name".into(), name);
                    }
                }
                out.push(tool_message);
            }
        }
    }
    Ok(out)
}

mod render;

pub(crate) use render::encode_segments;
