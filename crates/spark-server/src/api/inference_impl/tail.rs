// SPDX-License-Identifier: AGPL-3.0-only

/// The stop strings that have to end a request as a token: those the decoded
/// text never shows, such as `<|im_end|>`. Every other one is matched in the
/// text, however many tokens it takes, so that the reply is known to have been
/// cut there: a tool call it cuts is dropped, and the match is reported.
pub(crate) fn tokenize_stop_sequences(
    tokenizer: &crate::tokenizer::ChatTokenizer,
    stops: &[String],
) -> Vec<u32> {
    let mut tokens = Vec::new();
    for s in stops {
        match tokenizer.encode(s) {
            Ok(ids) if ids.len() == 1 => {
                if tokenizer.decode(&ids).is_ok_and(|text| text.is_empty()) {
                    tokens.push(ids[0]);
                }
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("Failed to tokenize stop '{}': {e}", s),
        }
    }
    tokens.sort_unstable();
    tokens.dedup();
    tokens
}

/// The stop watch of a buffered request, `None` without stop strings.
pub(crate) fn stop_watch(
    state: &std::sync::Arc<crate::AppState>,
    stops: &[String],
) -> Option<crate::api::blocking_tx::StopWatch> {
    let state = state.clone();
    crate::api::blocking_tx::StopWatch::new(
        stops,
        Box::new(move |toks, prefix, read| state.tokenizer.incremental_decode(toks, prefix, read)),
    )
}

/// Cut the output text at its first stop sequence.
/// Per OpenAI spec, returned text must not contain the stop sequence.
pub(crate) fn strip_stop_sequences(text: String, stops: &[String]) -> String {
    strip_stop_sequences_matched(text, stops).0
}

/// [`strip_stop_sequences`], also reporting WHICH stop sequence matched
/// (feeds Anthropic's `stop_sequence` response field via the IR's
/// `matched_stop`).
pub(crate) fn strip_stop_sequences_matched(
    mut text: String,
    stops: &[String],
) -> (String, Option<String>) {
    if let Some((at, s)) = first_stop(&text, stops) {
        text.truncate(at);
        return (text, Some(s.to_string()));
    }
    (text, None)
}

/// Where the first stop sequence in `text` starts, and which one it is. Of
/// several at one position (`["</answer", "</answer>"]`) the longest wins.
pub(crate) fn first_stop<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| Some((text.find(s.as_str())?, s.as_str())))
        .min_by_key(|(at, s)| (*at, std::cmp::Reverse(s.len())))
}

/// Extract `<think>...</think>` reasoning from model output.
///
/// Returns `(reasoning_content, response_content)`.
/// - `enable_thinking=true`: reasoning extracted into first element, response in second.
/// - `enable_thinking=false`: reasoning discarded (None), only response returned.
pub(crate) fn extract_thinking(
    text: &str,
    enable_thinking: bool,
    force_nonempty_content: bool,
    parser: Option<&dyn crate::reasoning_parser::ReasoningParser>,
) -> (Option<String>, String) {
    let (reasoning, content) = if let Some(p) = parser {
        p.extract_thinking(text, enable_thinking)
    } else {
        (None, text.to_string())
    };
    // vLLM `force_nonempty_content` (deepseek_r1): an all-reasoning output
    // (unclosed think block) is returned as `content` so the response body
    // is never empty. Reasoning stays populated.
    if force_nonempty_content
        && content.is_empty()
        && let Some(r) = reasoning.clone()
    {
        return (reasoning, r);
    }
    (reasoning, content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stop_sequences_never_match() {
        for (text, stops, expected_text, expected_stop) in [
            ("hello", vec![""], "hello", None),
            ("", vec![""], "", None),
            ("hello", vec!["", "STOP"], "hello", None),
            ("helloSTOP", vec!["", "STOP"], "hello", Some("STOP")),
            ("helloSTOP", vec!["STOP", ""], "hello", Some("STOP")),
            ("helloSTOP", vec!["", "TOP", "STOP"], "hello", Some("STOP")),
            ("hello", vec![], "hello", None),
            ("a STOP b STOP", vec!["STOP"], "a ", Some("STOP")),
            ("x two one", vec!["one", "two"], "x ", Some("two")),
            ("x </a> y", vec!["</a", "</a>"], "x ", Some("</a>")),
        ] {
            let stops: Vec<String> = stops.into_iter().map(String::from).collect();
            assert_eq!(
                strip_stop_sequences_matched(text.into(), &stops),
                (expected_text.into(), expected_stop.map(String::from)),
                "text={text:?}, stops={stops:?}"
            );
            assert_eq!(strip_stop_sequences(text.into(), &stops), expected_text);
        }
    }

    #[test]
    fn only_a_stop_string_the_text_never_shows_ends_as_a_token() {
        let dir = tempfile::tempdir().unwrap();
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{"id": 2, "content": "<|im_end|>", "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "print": 1, "<|im_end|>": 2}}
        });
        std::fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
        let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
            dir.path(),
            2,
            true,
            "glm5_next",
            "",
            None,
            false,
            false,
        )
        .unwrap();
        assert_eq!(tokenizer.encode("print").unwrap(), [1]);
        let stops = ["print", "<|im_end|>", "print print", ""].map(String::from);
        assert_eq!(tokenize_stop_sequences(&tokenizer, &stops), [2]);
    }
}
