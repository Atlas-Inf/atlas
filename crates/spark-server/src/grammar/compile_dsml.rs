// SPDX-License-Identifier: AGPL-3.0-only

//! Grammar of a forced DSML call (DeepSeek-V4 and V4.1): exactly one call to
//! one of the offered tools, as the checkpoint writes it.
//!
//! The parser drops a call whose parameter repeats, whose `string="false"`
//! value is no JSON, or whose value holds an outer closing tag. So the schema's
//! parameters come in its order, each once; a value that is not a string is
//! held to its schema as JSON; and a raw string may not spell those tags.

use std::cell::Cell;

use serde_json::{Value, json};
use xgrammar::CompiledGrammar;

use super::compile_misc::MAX_SCHEMA_TEXT_BYTES;
use super::compile_tools::{schema_has_no_parameters, schema_has_required_parameters};
use super::engine::{GrammarEngine, GrammarError};
use super::schema::{resolve_local_ref, sanitize_schema_inlining};
use crate::tool_parser::{Dsml, ToolDefinition};

/// References inlined per tool, so that a parameter's own type shows. The JSON
/// converter resolves the rest: 256 copies of a self-referencing type take it
/// most of a second, on the scheduler thread.
const INLINED_REFS: u32 = 32;

/// Keywords the JSON converter reads a value's type off when `type` is absent.
const SHAPE_KEYWORDS: [&str; 6] = [
    "$ref",
    "allOf",
    "properties",
    "additionalProperties",
    "items",
    "prefixItems",
];

impl GrammarEngine {
    /// Compile the forced call of `tools` in the dialect `dsml` spells.
    pub fn compile_required_dsml_grammar(
        &mut self,
        tools: &[ToolDefinition],
        dsml: &Dsml,
    ) -> Result<CompiledGrammar, GrammarError> {
        let text_left = Cell::new(MAX_SCHEMA_TEXT_BYTES);
        let no_parameters = json!({"type": "object", "properties": {}});
        let mut calls = Vec::with_capacity(tools.len());
        for tool in tools {
            let name = &tool.function.name;
            let schema = tool.function.parameters.as_ref().unwrap_or(&no_parameters);
            let Some(root) = sanitize_schema_inlining(schema, INLINED_REFS) else {
                tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                continue;
            };
            let call = Call {
                dsml,
                root: &root,
                text_left: &text_left,
            };
            calls.push(json!({
                "type": "tag",
                // The blank line the checkpoint ends its answer text with.
                "begin": format!("\n\n{}\n{}{name}\">\n", dsml.open, dsml.invoke_open),
                // Asked of the raw schema: sanitizing opens an empty object.
                "content": call.parameters(schema_has_no_parameters(schema))?,
                "end": format!("{}\n{}", dsml.invoke_close, dsml.close),
            }));
        }
        if calls.is_empty() {
            return Err(GrammarError::NoTools);
        }
        let format = json!({"format": {"type": "or", "elements": calls}}).to_string();
        self.compiler
            .compile_structural_tag_json(&format)
            .map_err(GrammarError::Compilation)
    }
}

/// One tool's call: its dialect and its sanitized parameter schema.
struct Call<'a> {
    dsml: &'a Dsml,
    root: &'a Value,
    /// Schema text the whole grammar may still convert, bounded as a
    /// `response_format` schema's is.
    text_left: &'a Cell<usize>,
}

impl Call<'_> {
    /// The parameter lines; `closed`: the tool takes none.
    fn parameters(&self, closed: bool) -> Result<Value, GrammarError> {
        let root = self.root;
        let param_open = self.dsml.param_open;
        let mut lines = Vec::new();
        if !schema_has_required_parameters(root) {
            // The checkpoint's blank line in a call without parameters.
            lines.push(json!({"type": "regex", "pattern": "\\n?"}));
        }
        let properties = root.get("properties").and_then(Value::as_object);
        let required = root.get("required").and_then(Value::as_array);
        for (name, property) in properties.into_iter().flatten() {
            // A reference sanitizing left in place.
            let target = property
                .get("$ref")
                .and_then(Value::as_str)
                .and_then(|reference| resolve_local_ref(reference, root));
            let line = json!({"type": "sequence", "elements": [
                {"type": "const_string", "value": format!("{param_open}{name}\" string=\"")},
                {"type": "or", "elements": self.value_forms(target.as_ref().unwrap_or(property))?},
                {"type": "const_string", "value": "\n"},
            ]});
            lines.push(if required.is_some_and(|r| r.contains(&json!(name))) {
                line
            } else {
                json!({"type": "or", "elements": [line, {"type": "const_string", "value": ""}]})
            });
        }
        let any = json!({});
        let unnamed = match root.get("additionalProperties") {
            _ if closed => None,
            Some(Value::Bool(false)) => None,
            Some(schema @ Value::Object(_)) => Some(schema),
            None if properties.is_some_and(|p| !p.is_empty()) => None,
            _ => Some(&any),
        };
        if let Some(schema) = unnamed {
            lines.push(
                json!({"type": "tags_with_separator", "separator": "", "tags": [{
                    "type": "tag",
                    "begin": param_open,
                    "content": {"type": "sequence", "elements": [
                        {"type": "regex", "pattern": "[^\"<>\\n]+"},
                        {"type": "const_string", "value": "\" string=\""},
                        {"type": "or", "elements": self.value_forms(schema)?},
                    ]},
                    "end": "\n",
                }]}),
            );
        }
        Ok(json!({"type": "sequence", "elements": lines}))
    }

    /// The ways to write a value of `schema`, from its `string=` flag through
    /// its closing tag: a string raw, anything else as JSON. A raw string is held
    /// to no `pattern`, `format` or length.
    fn value_forms(&self, schema: &Value) -> Result<Vec<Value>, GrammarError> {
        let any = json!({});
        // A definition may be just `true`.
        let schema = if schema.is_object() { schema } else { &any };
        let values = match schema.get("const") {
            Some(value) => Some(std::slice::from_ref(value)),
            None => schema
                .get("enum")
                .and_then(Value::as_array)
                .map(Vec::as_slice),
        };
        if let Some(values) = values {
            let (strings, others): (Vec<&Value>, Vec<&Value>) =
                values.iter().partition(|value| value.is_string());
            let mut forms = Vec::new();
            if !strings.is_empty() {
                let literals: Vec<Value> = strings
                    .into_iter()
                    .map(|text| json!({"type": "const_string", "value": text}))
                    .collect();
                forms.push(self.form(true, json!({"type": "or", "elements": literals})));
            }
            if !others.is_empty() {
                forms.push(self.json_form(json!({"enum": others}))?);
            }
            return Ok(forms);
        }
        if let Some(options) = ["anyOf", "oneOf"]
            .iter()
            .find_map(|key| schema.get(key)?.as_array())
        {
            let mut forms = Vec::new();
            for option in options {
                forms.extend(self.value_forms(option)?);
            }
            return Ok(forms);
        }
        let types = match schema.get("type") {
            Some(Value::Array(types)) => types.clone(),
            Some(name) => vec![name.clone()],
            None if SHAPE_KEYWORDS.iter().any(|key| schema.get(key).is_some()) => vec![],
            None => ["string", "object", "array", "number", "boolean", "null"]
                .map(Value::from)
                .to_vec(),
        };
        let others: Vec<&Value> = types.iter().filter(|name| *name != "string").collect();
        if others.len() == types.len() {
            return Ok(vec![self.json_form(schema.clone())?]);
        }
        let text = json!({
            "type": "any_text",
            "excludes": [self.dsml.invoke_close, self.dsml.close],
        });
        let mut forms = vec![self.form(true, text)];
        if !others.is_empty() {
            let mut schema = schema.clone();
            schema["type"] = json!(others);
            forms.push(self.json_form(schema)?);
        }
        Ok(forms)
    }

    fn form(&self, string: bool, content: Value) -> Value {
        json!({
            "type": "tag",
            "begin": format!("{string}\">"),
            "content": content,
            "end": self.dsml.param_close,
        })
    }

    /// A value written as JSON, under the `response_format` rules.
    fn json_form(&self, mut schema: Value) -> Result<Value, GrammarError> {
        if schema.to_string().contains("\"$ref\"") {
            for key in ["$defs", "definitions"] {
                if let Some(definitions) = self.root.get(key) {
                    schema[key] = definitions.clone();
                }
            }
        }
        let size = schema.to_string().len();
        let Some(left) = self.text_left.get().checked_sub(size) else {
            return Err(GrammarError::InvalidSchema(format!(
                "the tools' parameters are over the {MAX_SCHEMA_TEXT_BYTES}-byte limit"
            )));
        };
        self.text_left.set(left);
        let content = json!({
            "type": "json_schema",
            "json_schema": schema,
            "max_whitespace_cnt": GrammarEngine::MAX_JSON_SCHEMA_WHITESPACE,
        });
        Ok(self.form(false, content))
    }
}
