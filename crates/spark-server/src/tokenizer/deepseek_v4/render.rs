// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::preprocess::{last_user_index, opens_assistant_turn, role};
use super::{
    ASSISTANT, BOS, DSML, Dialect, EOS, LATEST_REMINDER, SYSTEM, THINK_END, THINK_START, USER,
    dsml_tags, v41,
};
use crate::tokenizer::qwen4::EncodeSegment;

pub(super) fn push_special(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: true,
        });
    }
}

pub(super) fn push_data(segs: &mut Vec<EncodeSegment>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = segs.last_mut()
        && !last.allow_special
    {
        last.text.push_str(text);
        return;
    }
    segs.push(EncodeSegment {
        text: text.to_string(),
        allow_special: false,
    });
}

fn push_assistant(segs: &mut Vec<EncodeSegment>, text: &str, dialect: Dialect) {
    match dialect {
        Dialect::V41 => v41::push_assistant_content(segs, text),
        Dialect::V4 => push_data(segs, text),
    }
}

/// `effort` is the reasoning-effort text that opens a thinking prompt, or "".
pub(super) fn render_segments(
    messages: &[Value],
    thinking: bool,
    drop_thinking: bool,
    dialect: Dialect,
    effort: &str,
) -> Result<Vec<EncodeSegment>> {
    let turn = Turn {
        thinking,
        drop_thinking,
        dialect,
        // With no user message, every message counts as after the last one,
        // as the reference's index of -1 makes it.
        after_last_user: last_user_index(messages, dialect).map_or(0, |index| index + 1),
    };
    let mut segs = Vec::with_capacity(messages.len() * 6 + 4);
    push_special(&mut segs, BOS);
    for index in 0..messages.len() {
        render_message(index, messages, turn, effort, &mut segs)?;
    }
    Ok(segs)
}

#[derive(Clone, Copy)]
struct Turn {
    thinking: bool,
    drop_thinking: bool,
    dialect: Dialect,
    /// The first index past the last message that starts a turn.
    after_last_user: usize,
}

fn render_message(
    index: usize,
    messages: &[Value],
    turn: Turn,
    effort: &str,
    segs: &mut Vec<EncodeSegment>,
) -> Result<()> {
    let Turn {
        thinking,
        drop_thinking,
        dialect,
        after_last_user,
    } = turn;
    let message = &messages[index];
    let message_role =
        role(message).with_context(|| format!("{} message is missing role", dialect.name()))?;
    if index == 0 {
        if dialect == Dialect::V41 && (!effort.is_empty() || message_role == "system") {
            push_special(segs, SYSTEM);
        }
        push_data(segs, effort);
    }

    let content = content_text(message.get("content"))?;
    match message_role {
        "system" => {
            if dialect == Dialect::V41 && index > 0 {
                push_special(segs, SYSTEM);
            }
            push_data(segs, &content);
            append_tools_and_format(segs, message, dialect)?;
        }
        "developer" => {
            if content.is_empty() {
                bail!("DeepSeek-V4 developer message requires content");
            }
            push_special(segs, USER);
            push_data(segs, &content);
            append_tools_and_format(segs, message, dialect)?;
        }
        "user" => {
            push_special(segs, USER);
            if let Some(blocks) = message
                .get("content_blocks")
                .and_then(Value::as_array)
                .filter(|blocks| dialect == Dialect::V4 || !blocks.is_empty())
            {
                for (i, block) in blocks.iter().enumerate() {
                    if i > 0 {
                        push_data(segs, "\n\n");
                    }
                    render_content_block(block, segs)?;
                }
            } else {
                push_data(segs, &content);
            }
        }
        "latest_reminder" => {
            push_special(segs, LATEST_REMINDER);
            push_data(segs, &content);
        }
        "tool" => bail!("DeepSeek-V4 tool messages must be merged before rendering"),
        "assistant" => {
            let previous_has_task = index > 0 && messages[index - 1].get("task").is_some();
            if thinking && !previous_has_task && (!drop_thinking || index >= after_last_user) {
                let reasoning = message
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                push_assistant(segs, reasoning, dialect);
                push_special(segs, THINK_END);
            }
            push_assistant(segs, &content, dialect);
            if let Some(calls) = message.get("tool_calls").and_then(Value::as_array)
                && !calls.is_empty()
            {
                push_data(segs, "\n\n");
                render_tool_calls(calls, dialect, segs)?;
            }
            if !message
                .get("wo_eos")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                push_special(segs, EOS);
            }
        }
        other => bail!("unsupported {} message role '{other}'", dialect.name()),
    }

    let next_role = messages.get(index + 1).and_then(role);
    if index + 1 < messages.len() && !matches!(next_role, Some("assistant" | "latest_reminder")) {
        return Ok(());
    }

    if let Some(task) = message.get("task").and_then(Value::as_str) {
        let task_token = match task {
            "action" => "<｜action｜>",
            "query" => "<｜query｜>",
            "authority" => "<｜authority｜>",
            "domain" => "<｜domain｜>",
            "title" => "<｜title｜>",
            "read_url" => "<｜read_url｜>",
            other => bail!("invalid DeepSeek-V4 task '{other}'"),
        };
        if task == "action" {
            push_special(segs, ASSISTANT);
            push_special(segs, if thinking { THINK_START } else { THINK_END });
        }
        push_special(segs, task_token);
    } else if opens_assistant_turn(index, message, dialect) {
        push_special(segs, ASSISTANT);
        push_special(
            segs,
            if thinking && (!drop_thinking || index + 1 >= after_last_user) {
                THINK_START
            } else {
                THINK_END
            },
        );
    }
    Ok(())
}

fn append_tools_and_format(
    segs: &mut Vec<EncodeSegment>,
    message: &Value,
    dialect: Dialect,
) -> Result<()> {
    if let Some(tools) = message.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        push_data(segs, "\n\n");
        render_tools(tools, dialect, segs)?;
    }
    if let Some(response_format) = message.get("response_format") {
        push_data(
            segs,
            "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
        );
        push_data(segs, &python_json(response_format)?);
    }
    Ok(())
}

fn render_tools(tools: &[Value], dialect: Dialect, segs: &mut Vec<EncodeSegment>) -> Result<()> {
    let schemas = tools
        .iter()
        .map(|tool| match dialect {
            Dialect::V4 => python_json(
                tool.get("function")
                    .context("DeepSeek-V4 tools must use OpenAI function format")?,
            ),
            Dialect::V41 => python_json(&v41::tool_schema(tool)?),
        })
        .collect::<Result<Vec<_>>>()?
        .join("\n");
    let (calls, invoke, parameter) = dsml_tags(dialect);
    push_data(
        segs,
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<",
    );
    push_special(segs, DSML);
    push_data(segs, &format!("{calls}>\" block like the following:\n\n<"));
    push_special(segs, DSML);
    push_data(segs, &format!("{calls}>\n<"));
    push_special(segs, DSML);
    push_data(segs, &format!("{invoke} name=\"$TOOL_NAME\">\n<"));
    push_special(segs, DSML);
    push_data(
        segs,
        &format!("{parameter} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</"),
    );
    push_special(segs, DSML);
    push_data(segs, &format!("{parameter}>\n...\n</"));
    push_special(segs, DSML);
    push_data(segs, &format!("{invoke}>\n<"));
    push_special(segs, DSML);
    push_data(segs, &format!("{invoke} name=\"$TOOL_NAME2\">\n...\n</"));
    push_special(segs, DSML);
    push_data(segs, &format!("{invoke}>\n</"));
    push_special(segs, DSML);
    push_data(
        segs,
        &format!(
            "{calls}>\n\n\
             String parameters should be specified as is and set `string=\"true\"`. \
             For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
             If thinking_mode is enabled (triggered by "
        ),
    );
    push_special(segs, THINK_START);
    push_data(segs, "), you MUST output your complete reasoning inside ");
    push_special(segs, THINK_START);
    push_data(segs, "...");
    push_special(segs, THINK_END);
    push_data(
        segs,
        " BEFORE any tool calls or final response.\n\nOtherwise, output directly after ",
    );
    push_special(segs, THINK_END);
    push_data(
        segs,
        &format!(
            " with tool calls or final response.\n\n\
             ### Available Tool Schemas\n\n\
             {schemas}\n\n\
             You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
        ),
    );
    Ok(())
}

fn render_tool_calls(
    calls: &[Value],
    dialect: Dialect,
    segs: &mut Vec<EncodeSegment>,
) -> Result<()> {
    let (calls_tag, invoke, parameter) = dsml_tags(dialect);
    push_data(segs, "<");
    push_special(segs, DSML);
    push_data(segs, &format!("{calls_tag}>\n"));
    for (ci, call) in calls.iter().enumerate() {
        if ci > 0 {
            push_data(segs, "\n");
        }
        let function = call.get("function").unwrap_or(call);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .with_context(|| format!("{} tool call is missing function.name", dialect.name()))?;
        let name = match dialect {
            Dialect::V4 => name.to_string(),
            Dialect::V41 => v41::qualified_tool_name(
                name,
                // The reference's `call namespace or function namespace`.
                call.get("namespace")
                    .filter(|namespace| v41::truthy(Some(namespace)))
                    .or_else(|| function.get("namespace")),
            )?,
        };
        let given = function
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        // Arguments may arrive as JSON text; V4.1 also accepts text encoded
        // twice, and wraps whatever is still not an object.
        let mut arguments = given.clone();
        for _ in 0..(if dialect == Dialect::V41 { 2 } else { 1 }) {
            let Value::String(raw) = &arguments else {
                break;
            };
            match serde_json::from_str(raw) {
                Ok(parsed) => arguments = parsed,
                Err(_) => break,
            }
        }
        let unparsed_text = given.is_string() && given == arguments;
        if !arguments.is_object() && (dialect == Dialect::V41 || unparsed_text) {
            arguments = serde_json::json!({"arguments": given});
        }
        let object = arguments
            .as_object()
            .context("DeepSeek-V4 tool arguments must be a JSON object")?;
        push_data(segs, "<");
        push_special(segs, DSML);
        push_data(segs, &format!("{invoke} name=\"{name}\">\n"));
        for (pi, (key, value)) in object.iter().enumerate() {
            if pi > 0 {
                push_data(segs, "\n");
            }
            let (is_string, rendered) = match value {
                Value::String(s) => ("true", s.clone()),
                other => ("false", python_json(other)?),
            };
            push_data(segs, "<");
            push_special(segs, DSML);
            push_data(segs, &format!("{parameter} name=\""));
            push_assistant(segs, key, dialect);
            push_data(segs, &format!("\" string=\"{is_string}\">"));
            push_assistant(segs, &rendered, dialect);
            push_data(segs, "</");
            push_special(segs, DSML);
            push_data(segs, &format!("{parameter}>"));
        }
        push_data(segs, "\n</");
        push_special(segs, DSML);
        push_data(segs, &format!("{invoke}>"));
    }
    push_data(segs, "\n</");
    push_special(segs, DSML);
    push_data(segs, &format!("{calls_tag}>"));
    Ok(())
}

fn push_text_block(block: &Value, segs: &mut Vec<EncodeSegment>) -> Result<()> {
    if block
        .get(v41::IMAGE_BLOCK_MARKER)
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        push_special(segs, v41::IMAGE);
    } else {
        push_data(segs, &content_text(block.get("text"))?);
    }
    Ok(())
}

fn render_content_block(block: &Value, segs: &mut Vec<EncodeSegment>) -> Result<()> {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => push_text_block(block, segs),
        Some("tool_result") => {
            push_data(segs, "<tool_result>");
            match block.get("content") {
                Some(Value::Array(parts)) => {
                    for (i, part) in parts.iter().enumerate() {
                        if i > 0 {
                            push_data(segs, "\n\n");
                        }
                        match part.get("type").and_then(Value::as_str) {
                            Some("text") => push_text_block(part, segs)?,
                            Some(kind) => push_data(segs, &format!("[Unsupported {kind}]")),
                            None => push_data(segs, "[Unsupported unknown]"),
                        }
                    }
                }
                other => push_data(segs, &content_text(other)?),
            }
            push_data(segs, "</tool_result>");
            Ok(())
        }
        Some(kind) => {
            push_data(segs, &format!("[Unsupported {kind}]"));
            Ok(())
        }
        None => {
            push_data(segs, "[Unsupported unknown]");
            Ok(())
        }
    }
}

fn content_text(content: Option<&Value>) -> Result<String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        (part.get("image").is_some() || part.get("image_url").is_some())
                            .then(|| "[Image]".to_string())
                    })
                    .context("unexpected DeepSeek-V4 content item")
            })
            .collect::<Result<Vec<_>>>()
            .map(|parts| parts.join("")),
        Some(_) => bail!("unexpected DeepSeek-V4 content type"),
    }
}

pub(super) fn python_json(value: &Value) -> Result<String> {
    Ok(match value {
        Value::Null => "null".to_string(),
        Value::Bool(v) => v.to_string(),
        Value::Number(v) => v.to_string(),
        Value::String(v) => serde_json::to_string(v)?,
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_json)
                .collect::<Result<Vec<_>>>()?
                .join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| Ok(format!(
                    "{}: {}",
                    serde_json::to_string(key)?,
                    python_json(value)?
                )))
                .collect::<Result<Vec<_>>>()?
                .join(", ")
        ),
    })
}
