// SPDX-License-Identifier: AGPL-3.0-only
//! A client gets the same reasoning and answer streamed and not: random
//! replies through both paths, with the words the stream's leak filters look
//! for used as ordinary text.

use super::*;
use crate::api::chat_blocking::decode_response_text;
use crate::api::chat_stream::handle_done::handle_done;

/// `plan`, `42`, `ordinary`, a newline, `é`, ` word `, a React fragment.
const PROSE: [u32; 7] = [1, 14, 16, 43, 49, 50, 53];
const ROLES: [u32; 3] = [25, 47, 48];
const OPEN_QUOTE: u32 = 51;
const CLOSE_QUOTE: u32 = 52;

#[test]
fn a_streamed_reply_reads_like_a_blocking_one() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut below = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as usize % n
    };
    for model in ["qwen4_exp", "qwen3", "glm5_next"] {
        let app = app_for_model(model, tool_parser::ToolCallFormat::Qwen3Coder);
        for _ in 0..2_000 {
            let mut text = || {
                let mut out = vec![1];
                for _ in 0..below(6) {
                    if below(3) == 0 {
                        out.extend([OPEN_QUOTE, ROLES[below(3)], CLOSE_QUOTE]);
                    } else {
                        out.push(PROSE[below(PROSE.len())]);
                    }
                }
                out
            };
            let tokens = [text(), vec![END], text()].concat();
            let (reasoning, content) =
                decode_response_text(&app, &response(tokens.clone()), true, false, false);
            let n = tokens.len();
            let (ctx, mut state, mut deltas) = stream_for_app(app.clone(), false, tokens);
            deltas.extend(handle_done(
                &mut state,
                &ctx,
                "stop".into(),
                n,
                1.0,
                1.0,
                0,
                0,
                0,
            ));
            let (mut thought, mut answer) = (String::new(), String::new());
            for delta in &deltas {
                match delta {
                    ir::StreamDelta::Reasoning { text, .. } => thought.push_str(text),
                    ir::StreamDelta::Content { text, .. } => answer.push_str(text),
                    _ => {}
                }
            }
            assert_eq!(
                thought.trim(),
                reasoning.unwrap_or_default().trim(),
                "{model}"
            );
            assert_eq!(answer.trim(), content.trim(), "{model}");
        }
    }
}
