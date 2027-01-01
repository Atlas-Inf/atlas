// SPDX-License-Identifier: AGPL-3.0-only

//! Tokenizer wrapper using HuggingFace tokenizers + minijinja chat template.
//!
//! Loads the model's official Jinja template from `tokenizer_config.json` and
//! renders it with minijinja for byte-exact alignment with the model's training
//! format. No fallback — if there's no Jinja template, the model is misconfigured.

use anyhow::Result;
use tokenizers::Tokenizer;

/// F76 (2026-04-29): pre-parse `tool_calls[*].function.arguments` from
/// OpenAI's wire format (JSON-encoded string) into the JSON value the
/// model's chat template expects. MiniMax M2.7's template iterates
/// `tool_call.function.arguments.items()` which crashes on a string.
/// We rebuild the message list with parsed arguments where present,
/// leaving every other field untouched. Returns a fresh Vec rather
/// than mutating the caller's slice.
fn normalize_tool_call_arguments(messages: &[serde_json::Value]) -> Vec<serde_json::Value> {
    let mut total_parsed = 0usize;
    let mut total_seen = 0usize;
    let out: Vec<_> = messages
        .iter()
        .map(|msg| {
            let mut msg = msg.clone();
            let Some(tool_calls) = msg.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
                return msg;
            };
            for tc in tool_calls.iter_mut() {
                let Some(function) = tc.get_mut("function") else {
                    continue;
                };
                let Some(args) = function.get_mut("arguments") else {
                    continue;
                };
                total_seen += 1;
                let parsed_owned = if let Some(s) = args.as_str() {
                    serde_json::from_str::<serde_json::Value>(s).ok()
                } else {
                    None
                };
                if let Some(parsed) = parsed_owned {
                    *args = parsed;
                    total_parsed += 1;
                }
                // If parse fails or args wasn't a string, leave as-is —
                // template may handle via tojson, or surface the
                // original error for the operator.
            }
            msg
        })
        .collect();
    if total_seen > 0 {
        tracing::debug!(
            "F76 normalize: {}/{} tool_call arguments parsed string→dict",
            total_parsed,
            total_seen,
        );
    }
    out
}

/// Wraps a HuggingFace tokenizer with Jinja chat template support.
mod chat_impl;
mod chat_render;
mod deepseek_v4;
pub mod engram_dsv41;
mod hf_tags;
pub(crate) mod hy4;
mod ids_only;
mod jinja_helpers;
mod large_encode;
mod message_preprocess;
mod py_tojson;
pub(crate) mod qwen4;
pub(crate) mod tekken;

pub(crate) use message_preprocess::{
    autoclose_assistant_think, remap_developer_role, resolve_think_control,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatEncoding {
    Jinja,
    /// The checkpoint's own encoder, not a chat template.
    Deepseek(deepseek_v4::Dialect),
    /// Qwen4's segment-aware `encoding_qwen4.py`: protocol delimiters encode
    /// as special tokens, data encodes on a plain tokenizer.
    Qwen4,
}

pub struct ChatTokenizer {
    tokenizer: Tokenizer,
    /// The `tokenizer.json` model without its added tokens: data segments of
    /// the Qwen4 encoding render special-looking substrings as ordinary BPE
    /// tokens. `None` for encodings that never need it.
    plain_tokenizer: Option<Tokenizer>,
    /// Shared by every caller of this tokenizer; limits only large CPU encodes.
    large_encode_gate: Option<std::sync::Arc<large_encode::Gate>>,
    /// Explicitly skip unused token spellings and offsets during serving encode.
    ids_only: bool,
    eos_token_id: u32,
    supports_thinking: bool,
    /// GLM/Qwen register tool-envelope XML as added tokens. Incoming prose
    /// needs the tokenizer-side sentinel escape; other families retain their
    /// prompt bytes. Ported from Enntity/atlas b1b53814 (AGPL-3.0-only).
    pub(crate) glm_tool_markup_as_text: bool,
    /// Tool results reach the template with their `tool_call_id`, as vLLM
    /// passes them (DeepSeek-V4's encoder; GLM-5.3's template orders
    /// parallel results by it). Other families keep their prompt bytes.
    pub(crate) tool_call_ids_in_template: bool,
    chat_encoding: ChatEncoding,
    /// Compiled Jinja chat template (from tokenizer_config.json).
    #[allow(dead_code)]
    chat_template: String,
    /// Precompiled minijinja environment (avoids re-creating + re-compiling each call).
    jinja_env: minijinja::Environment<'static>,
    /// OpenAI-variant template: gates historical `<think>` wrappers on enable_thinking.
    /// Falls back to jinja_env if no openai/ variant exists.
    openai_jinja_env: Option<minijinja::Environment<'static>>,
    /// nemotron_h_omni (`<image>`, `<img>`, `</img>`) ids, or None for other models.
    omni_image_tokens: Option<(u32, u32, u32)>,
    /// MODEL.toml `[behavior].verbatim_prompt`: render as transformers does
    /// (spaced `tojson`, the template's own effort default).
    verbatim_prompt: bool,
    /// True when the loaded chat template spells disabled reasoning effort as
    /// `"off"` instead of `"none"` (Qwen4-35B-A3B's `chat_template.jinja`
    /// accepts only `('xhigh', 'high', 'low', 'off')` and raises on `"none"`).
    effort_uses_off: bool,
}

/// One GLM-5 multimodal placeholder after CPU preprocessing. The chat
/// template emits one compact marker per media item; the tokenizer expands
/// it to the exact number of encoder rows before the prompt reaches prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Glm5VisionKind {
    Image,
    Video,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Glm5VisionPlaceholder {
    pub(crate) kind: Glm5VisionKind,
    pub(crate) pad_count: usize,
    pub(crate) per_frame_pad_count: usize,
    pub(crate) timestamps: Vec<f32>,
    /// Expansion family: GLM-5's begin/end-of-image video frames, or
    /// Qwen3-VL's nested per-group timestamp + start/end markers. Homogeneous
    /// within a request — a checkpoint's processor is one or the other.
    pub(crate) qwen3vl: bool,
}

/// One compact Qwen vision marker after CPU preprocessing. Qwen3.8's
/// processor expands a video marker into one timestamped vision range per
/// temporal group; images keep the ordinary single range shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QwenVisionKind {
    Image,
    Video,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QwenVisionPlaceholder {
    pub(crate) kind: QwenVisionKind,
    pub(crate) pad_count: usize,
    pub(crate) per_frame_pad_count: usize,
    pub(crate) timestamps: Vec<f32>,
}

/// One MiniCPM-V image after CPU preprocessing: the pads of its overview crop
/// and of each slice, `slice_cols` slices to a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MiniCpmVisionPlaceholder {
    pub(crate) overview_pads: usize,
    pub(crate) slice_pads: Vec<usize>,
    pub(crate) slice_cols: usize,
}

impl MiniCpmVisionPlaceholder {
    pub(crate) fn pad_count(&self) -> usize {
        self.overview_pads + self.slice_pads.iter().sum::<usize>()
    }
}

/// Wrapper around tokenizers::DecodeStream that hides the generic parameters.
/// O(1) per step vs O(n) for full re-decode.
pub struct StreamingDecoder<'a> {
    hy4: bool,
    inner: tokenizers::DecodeStream<
        'a,
        tokenizers::models::ModelWrapper,
        tokenizers::normalizers::NormalizerWrapper,
        tokenizers::pre_tokenizers::PreTokenizerWrapper,
        tokenizers::processors::PostProcessorWrapper,
        tokenizers::decoders::DecoderWrapper,
    >,
}

impl StreamingDecoder<'_> {
    /// Feed one token. Returns Some(text) when valid UTF-8 is ready.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        self.inner
            .step(id)
            .map(|chunk| chunk.map(|s| hy4::canonical(s, self.hy4)))
            .map_err(|e| anyhow::anyhow!("Streaming decode error: {e}"))
    }
}

#[cfg(test)]
mod tests;
