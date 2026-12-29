// SPDX-License-Identifier: AGPL-3.0-only
#![allow(unused_imports, dead_code)]

use super::*;

/// Parse all Mistral native tool calls from a completed response text.
/// Returns `(content_before_first_call, tool_calls)`.
pub(super) fn parse_mistral_native_calls(text: &str) -> (Option<String>, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut content: Option<String> = None;
    let first_tag = match text.find(MISTRAL_TOOL_CALLS_TAG) {
        Some(p) => p,
        None => return (None, calls),
    };
    let before = text[..first_tag].trim();
    if !before.is_empty() {
        content = Some(before.to_string());
    }
    // Split on the tag; first element is empty (everything before the first tag
    // was already captured as content). Remaining elements are each call's
    // `name[ARGS]{json}` segment.
    let segments = text[first_tag..].split(MISTRAL_TOOL_CALLS_TAG).skip(1);
    for segment in segments {
        if segment.trim().is_empty() {
            continue;
        }
        if let Some(tc) = parse_mistral_native_call(segment) {
            calls.push(tc);
        }
    }
    (content, calls)
}

/// Format a JSON value in Gemma-4 native notation.
pub(super) fn format_gemma4_value(out: &mut String, val: &serde_json::Value) {
    match val {
        serde_json::Value::String(s) => {
            out.push_str("<|\"|>");
            out.push_str(s);
            out.push_str("<|\"|>");
        }
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                format_gemma4_value(out, item);
            }
            out.push(']');
        }
        serde_json::Value::Object(obj) => {
            out.push('{');
            let mut first = true;
            for (key, v) in obj {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(key);
                out.push(':');
                format_gemma4_value(out, v);
            }
            out.push('}');
        }
    }
}

/// Parse a Gemma-4 native tool call: `call:fn_name{key:val,...}`
/// Converts native `<|"|>` delimited values to JSON.
pub(super) fn parse_gemma4_native_call(text: &str) -> Option<ToolCall> {
    let text = text.trim();
    // Accept both `call:` and `_call:` (sentencepiece `▁call:` → `_call:` in some tokenizer decodes)
    let rest = text
        .strip_prefix("call:")
        .or_else(|| text.strip_prefix("_call:"))?;
    let brace_pos = rest.find('{')?;
    let name = normalize_tool_name(&rest[..brace_pos]);
    if name.is_empty() {
        return None;
    }

    // Extract the arguments between { and the last }
    let args_str = &rest[brace_pos..];
    // Convert native format to JSON:
    // 1. Replace <|"|> with "
    // 2. Quote unquoted keys
    let json_str = gemma4_to_json(args_str);
    let arguments = if let Ok(_v) = serde_json::from_str::<serde_json::Value>(&json_str) {
        json_str
    } else {
        // Fallback: try to salvage partial content
        "{}".to_string()
    };

    Some(ToolCall {
        id: next_tool_call_id(),
        call_type: "function".into(),
        function: FunctionCall { name, arguments },
    })
}

/// Convert Gemma-4 native `{key:<|"|>val<|"|>,...}` to JSON `{"key":"val",...}`.
///
/// A `<|"|>` string is raw text up to the next `<|"|>`, as the chat template
/// renders it, so whatever it holds is escaped. A plain `"` string is JSON
/// already (the grammar-constrained form) and passes through.
pub(super) fn gemma4_to_json(native: &str) -> String {
    const QUOTE: &str = "<|\"|>";
    let mut out = String::with_capacity(native.len() + 32);
    let mut rest = native;
    while let Some(c) = rest.chars().next() {
        let taken = if let Some(value) = rest.strip_prefix(QUOTE) {
            // An unterminated string stays open, which the caller's parse rejects.
            let (len, closed) = value
                .find(QUOTE)
                .map_or((value.len(), 0), |p| (p, QUOTE.len()));
            let json = serde_json::Value::from(&value[..len]).to_string();
            out.push_str(if closed > 0 {
                &json
            } else {
                &json[..json.len() - 1]
            });
            QUOTE.len() + len + closed
        } else if c == '"' {
            let mut escaped = false;
            let end = rest[1..].find(|c| {
                let close = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                close
            });
            let len = end.map_or(rest.len(), |p| p + 2);
            out.push_str(&rest[..len]);
            len
        } else if c.is_alphanumeric() || matches!(c, '_' | '-') {
            let len = rest
                .find(|c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '+' | '.'))
                .unwrap_or(rest.len());
            let word = &rest[..len];
            // A key or an unknown bare word is a string; a number or a
            // keyword is a value of its own.
            if rest[len..].starts_with(':')
                || serde_json::from_str::<serde_json::Value>(word).is_err()
            {
                out.push_str(&serde_json::Value::from(word).to_string());
            } else {
                out.push_str(word);
            }
            len
        } else {
            out.push(c);
            c.len_utf8()
        };
        rest = &rest[taken..];
    }
    out
}

/// Shared tool_choice instruction appended to all system prompts.
pub(super) fn append_tool_choice_instruction(prompt: &mut String, tool_choice: &ToolChoice) {
    match tool_choice {
        ToolChoice::Mode(s) if s == "required" => {
            prompt.push_str(
                "\n\n<IMPORTANT>\nYou MUST call at least one function. \
                 Do NOT respond with text — respond ONLY with a <tool_call> block.\n</IMPORTANT>",
            );
        }
        ToolChoice::Specific { function } => {
            prompt.push_str(&format!(
                "\n\n<IMPORTANT>\nYou MUST call the '{}' function. \
                 Do NOT respond with text — respond ONLY with a <tool_call> block \
                 calling '{}'.\n</IMPORTANT>",
                function.name, function.name,
            ));
        }
        _ => {}
    }
}

/// Render the `<tools>` body for a parser's `system_prompt()`.
///
/// When TSCG is enabled for this model (`levers.tscg`), returns the
/// compact function-signature block. Otherwise calls `render_json` —
/// the parser's existing JSON serialization — so the TSCG-off path is
/// byte-identical to before this helper existed.
pub(super) fn tool_list_body(
    tools: &[ToolDefinition],
    levers: &super::PromptLevers,
    render_json: impl FnOnce() -> String,
) -> String {
    if levers.tscg {
        crate::tscg::compile_tools(tools)
    } else {
        render_json()
    }
}

// ── Output parsing (format-agnostic) ──
