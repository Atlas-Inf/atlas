// SPDX-License-Identifier: AGPL-3.0-only

//! Calls a reply ended inside of: a token limit, a deadline or a client stop
//! string can cut one anywhere. Parsing what is left gives a call that looks
//! whole but lacks what was never written, so a half-written file would be
//! saved empty.

use super::*;
use crate::literal_xml::{LiteralXmlState, first_marker_outside_literal};

const CLOSE: &str = "</tool_call>";

/// Whether an unclosed call's body lacks some of its arguments. Only the
/// closing tag may be missing.
fn lacks_arguments(body: &str) -> bool {
    let body = body.trim();
    if is_json_call(body) {
        find_balanced_json_end(body).is_none()
    } else if "<function".starts_with(body) {
        true
    } else if body.starts_with("<function") {
        !body.ends_with("</function>")
    } else {
        body.contains("<arg_key>")
    }
}

/// `text` without the call it was cut off in, if that call lacks arguments.
pub fn without_cut_off_call(text: &str) -> &str {
    let mut literal = LiteralXmlState::default();
    let mut rest = text;
    while let Some((start, len)) =
        first_marker_outside_literal(rest, literal, &["<tool_call>", "<function="])
    {
        let (body, end) = if rest[start..].starts_with("<tool_call>") {
            let body = &rest[start + len..];
            (body, call_close(body).map(|at| at + CLOSE.len()))
        } else {
            let body = &rest[start..];
            let close = "</function>";
            (body, body.find(close).map(|at| at + close.len()))
        };
        if end.is_none() && lacks_arguments(body) {
            return &text[..text.len() - rest.len() + start];
        }
        literal.feed(&rest[..start]);
        rest = &body[end.unwrap_or(0)..];
    }
    text
}

/// Whether JSON text ends inside a string.
fn ends_in_json_string(json: &str) -> bool {
    let (mut inside, mut escaped) = (false, false);
    for byte in json.bytes() {
        match byte {
            _ if escaped => escaped = false,
            b'\\' => escaped = inside,
            b'"' => inside = !inside,
            _ => {}
        }
    }
    inside
}

/// Where a call's `</tool_call>` starts. In an argument that is still open
/// the tag is text, as in a file that describes this format.
pub(super) fn call_close(body: &str) -> Option<usize> {
    body.match_indices(CLOSE).map(|(at, _)| at).find(|&at| {
        let head = &body[..at];
        if is_json_call(head) {
            let _ = ends_in_json_string(head);
            return true;
        }
        head.rfind("<parameter=") <= head.rfind("</parameter>")
            || head.trim_end().ends_with("</function>")
    })
}

impl StreamingToolDetector {
    /// Whether the text so far ends inside a call that lacks arguments.
    pub fn in_cut_off_call(&self) -> bool {
        (self.inside_tag || self.current_tc_name.is_some()) && lacks_arguments(&self.buffer)
    }

    /// Whether the open call has a closing tag that reads as argument text,
    /// because the model never closed the argument.
    pub fn has_unused_close(&self) -> bool {
        self.inside_tag && self.buffer.contains(CLOSE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_call_that_lacks_arguments_is_dropped() {
        let whole = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>";
        for (text, kept) in [
            ("no call", "no call"),
            (whole, whole),
            ("x <tool_call>\n<function=f>\n<parameter=a>\n1", "x "),
            (
                "x <tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n",
                "x ",
            ),
            ("x <tool_call>", "x "),
            ("x <tool_call>\n<func", "x "),
            ("x <function=f><parameter=a>1", "x "),
            ("x <tool_call>{\"name\": \"f\", \"argum", "x "),
            ("x <tool_call>f<arg_key>a</arg_key><arg_value>1", "x "),
            ("<tool_call> opens a call", "<tool_call> opens a call"),
            (
                "`<tool_call><function=f>` is how",
                "`<tool_call><function=f>` is how",
            ),
        ] {
            assert_eq!(without_cut_off_call(text), kept);
        }
        let two = format!("{whole}\n</tool_call>\n{whole}\n</tool_call>\n<tool_call>\n<function=f");
        assert_eq!(
            without_cut_off_call(&two),
            two.strip_suffix("<tool_call>\n<function=f").unwrap()
        );
    }

    #[test]
    fn a_closing_tag_in_a_json_string_is_text() {
        let body = "say \"</tool_call>\" \\ then </tool_call> { end";
        let json = serde_json::json!({"name": "Write", "arguments": {"content": body}});
        let call = format!("<tool_call>\n{json}\n</tool_call>");
        let (content, whole) = parse_tool_calls(&format!("{call}\n{call}"));
        assert_eq!((content, whole.len()), (None, 2));
        for size in 1..30 {
            let mut detector = StreamingToolDetector::new();
            let (mut args, mut ends) = (String::new(), 0);
            let text = format!("{call}\n{call}");
            let mut outputs = Vec::new();
            for chunk in text.as_bytes().chunks(size) {
                outputs.extend(detector.process(std::str::from_utf8(chunk).unwrap()));
            }
            outputs.extend(detector.flush());
            for output in outputs {
                match output {
                    DetectorOutput::ToolCallArgsFragment { fragment, .. } => {
                        args.push_str(&fragment)
                    }
                    DetectorOutput::ToolCallDelta { args: whole, .. } => args.push_str(&whole),
                    DetectorOutput::ToolCallEnd { .. } => {
                        let parsed: serde_json::Value = serde_json::from_str(&args).unwrap();
                        assert_eq!(parsed["content"], body, "size={size}");
                        args.clear();
                        ends += 1;
                    }
                    DetectorOutput::ToolCall(call, _) => {
                        let parsed: serde_json::Value =
                            serde_json::from_str(&call.function.arguments).unwrap();
                        assert_eq!(parsed["content"], body, "size={size}");
                        ends += 1;
                    }
                    DetectorOutput::Content(text) => assert_eq!(text.trim(), "", "size={size}"),
                    _ => {}
                }
            }
            assert_eq!(ends, 2, "size={size}");
        }
    }

    #[test]
    fn a_closing_tag_in_an_argument_is_text() {
        let body = "a <tool_call> b </tool_call> c";
        let call = format!(
            "<tool_call>\n<function=Write>\n<parameter=content>\n{body}\n</parameter>\n</function>\n</tool_call>"
        );
        for size in 1..20 {
            let mut detector = StreamingToolDetector::new();
            let (mut args, mut ends) = (String::new(), 0);
            let bytes: Vec<String> = call
                .as_bytes()
                .chunks(size)
                .map(|c| String::from_utf8(c.to_vec()).unwrap())
                .collect();
            let mut outputs: Vec<_> = bytes.iter().flat_map(|c| detector.process(c)).collect();
            outputs.extend(detector.flush());
            for output in outputs {
                match output {
                    DetectorOutput::ToolCallArgsFragment { fragment, .. } => {
                        args.push_str(&fragment)
                    }
                    DetectorOutput::ToolCallDelta { args: whole, .. } => args.push_str(&whole),
                    DetectorOutput::ToolCallEnd { .. } => ends += 1,
                    DetectorOutput::Content(text) => assert_eq!(text.trim(), "", "size={size}"),
                    _ => {}
                }
            }
            assert_eq!(ends, 1, "size={size}");
            let args: serde_json::Value = serde_json::from_str(&args).unwrap();
            assert_eq!(args["content"], body, "size={size}");
        }
    }
}
