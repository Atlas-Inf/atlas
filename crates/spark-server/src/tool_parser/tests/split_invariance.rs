// SPDX-License-Identifier: AGPL-3.0-only

//! Random Qwen3-Coder tool calls with awkward argument text: the streaming
//! detector (however the text is split) and the blocking parser must both
//! return exactly the calls that were rendered.

use super::super::*;
use super::streaming_frag::write_and_bash_tools;
use super::streaming_leak::stream_through_pipeline_with;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }
}

const PIECES: &[&str] = &[
    "a",
    " ",
    "x = 1",
    "\n",
    "\n    ",
    "\t",
    "\"name\": \"x\"",
    "call:foo{",
    "é",
    "日本",
    "🩸",
    "<div>",
    "</div>",
    "<",
    ">",
    "</",
    "\\n",
    "\"",
    "'",
    "`",
    "```",
    "{",
    "}",
    "[1]",
    "&lt;",
    "<parameter>",
    "<tool>",
    "</think>",
    "<think>",
    "<function",
    "</param",
    "null",
    "true",
    "12",
];

const MARKUP: &[&str] = &[
    "<function=x>",
    "<parameter=y>",
    "</parameter>",
    "</function>",
];

type Call = (String, serde_json::Value);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wire {
    Qwen3Coder,
    Hermes,
    Gemma4,
}

fn call(rng: &mut Rng, wire: Wire, text: &mut String) -> Call {
    let (name, keys): (_, &[&str]) = if rng.below(2) == 0 {
        ("Write", &["file_path", "content"])
    } else {
        ("Bash", &["command"])
    };
    let args: serde_json::Map<String, serde_json::Value> = keys
        .iter()
        .map(|key| {
            // The XML format cannot carry its own markup inside a value.
            let markup = if wire == Wire::Qwen3Coder {
                0
            } else {
                MARKUP.len()
            };
            let value = (0..1 + rng.below(8)).map(|_| {
                let i = rng.below(PIECES.len() + markup);
                PIECES.get(i).unwrap_or_else(|| &MARKUP[i - PIECES.len()])
            });
            (key.to_string(), value.copied().collect::<String>().into())
        })
        .collect();
    match wire {
        Wire::Qwen3Coder => {
            text.push_str(&format!("<tool_call>\n<function={name}>\n"));
            for (key, value) in &args {
                let value = value.as_str().unwrap();
                text.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
            }
            text.push_str("</function>\n</tool_call>\n");
        }
        Wire::Hermes => text.push_str(&format!(
            "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {}}}\n</tool_call>\n",
            serde_json::Value::from(args.clone())
        )),
        Wire::Gemma4 => {
            text.push_str(&format!("<|tool_call>call:{name}"));
            format_gemma4_value(text, &args.clone().into());
            text.push_str("<tool_call|>");
        }
    }
    (name.to_string(), args.into())
}

fn case(rng: &mut Rng, wire: Wire) -> (String, Vec<Call>) {
    let mut text = String::new();
    if rng.below(2) == 0 {
        text.push_str("I will do it.\n\n");
    }
    let calls = (0..1 + rng.below(3))
        .map(|_| call(rng, wire, &mut text))
        .collect();
    (text, calls)
}

fn json(calls: impl IntoIterator<Item = (String, String)>) -> Vec<Call> {
    calls
        .into_iter()
        .map(|(n, a)| {
            (
                n,
                serde_json::from_str(&a).unwrap_or(serde_json::Value::String(a)),
            )
        })
        .collect()
}

#[test]
fn qwen3_coder_calls_survive_any_text_and_any_split() {
    round_trip(Wire::Qwen3Coder);
}

#[test]
fn hermes_calls_survive_any_text_and_any_split() {
    round_trip(Wire::Hermes);
}

#[test]
fn gemma4_calls_survive_any_text_and_any_split() {
    round_trip(Wire::Gemma4);
}

fn round_trip(wire: Wire) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..5_000 {
        let (text, want) = case(&mut rng, wire);
        let blocking = parse_tool_calls(&text).1;
        let blocking = blocking
            .into_iter()
            .map(|c| (c.function.name, c.function.arguments));
        assert_eq!(json(blocking), want, "blocking: {text:?}");

        let chars: Vec<char> = text.chars().collect();
        let max = 1 + rng.below(12);
        let mut chunks = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + 1 + rng.below(max)).min(chars.len());
            chunks.push(chars[i..end].iter().collect::<String>());
            i = end;
        }
        let chunks: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let (calls, content) = stream_through_pipeline_with(
            match wire {
                Wire::Qwen3Coder => Qwen3CoderParser.leak_markers(),
                Wire::Hermes => HermesParser.leak_markers(),
                Wire::Gemma4 => Gemma4Parser.leak_markers(),
            },
            StreamingToolDetector::new_with_tools(write_and_bash_tools()),
            &chunks,
        );
        assert_eq!(json(calls), want, "streaming: {chunks:?}");
        assert!(
            ["", "I will do it."].contains(&content.trim()),
            "{content:?}"
        );
    }
}

/// Numbers and keywords keep their type and a non-ASCII value leaves the keys
/// after it alone.
#[test]
fn gemma4_values_keep_their_types() {
    let text = "<|tool_call>call:f{city:<|\"|>São Paulo<|\"|>,days:5,lat:-23.5,\
                deep:{on:true,tags:[<|\"|>a \"b\"<|\"|>,null]}}<tool_call|>";
    let calls = parse_tool_calls(text).1;
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
        serde_json::json!({"city": "São Paulo", "days": 5, "lat": -23.5,
            "deep": {"on": true, "tags": ["a \"b\"", null]}})
    );
}
