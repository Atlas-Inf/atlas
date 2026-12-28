// SPDX-License-Identifier: AGPL-3.0-only

//! `impl ChatTokenizer` body.

use anyhow::Result;
use std::path::Path;
use tokenizers::Tokenizer;

mod glm5_vision;
mod glm_tool_markup;
mod qwen3vl_vision;
mod qwen_vision;
mod vision_markup;

use super::{
    ChatEncoding, ChatTokenizer, StreamingDecoder, autoclose_assistant_think,
    normalize_tool_call_arguments, remap_developer_role, resolve_think_control,
};

/// Run Atlas's cross-cutting message preprocessing (formerly encoded in
/// per-model jinja overrides) so it applies to EVERY model's own template:
///   1. parse stringified `tool_calls[*].function.arguments` (F76),
///   2. auto-close an unclosed `<think>` before a `<tool_call>` in
///      assistant history,
///   3. strip inline `<|think_on|>`/`<|think_off|>` control tokens and
///      resolve the effective `enable_thinking`.
///
/// Returns the rewritten messages plus the thinking flag to render with
/// (the inline control tokens override the caller's value when present).
pub(crate) fn preprocess_for_render(
    messages: &[serde_json::Value],
    enable_thinking: bool,
) -> (Vec<serde_json::Value>, bool) {
    // F76: stringified tool-call args → dicts (see normalize_tool_call_arguments).
    let prepared = normalize_tool_call_arguments(messages);
    // Behavior 0: developer→system role remap (model templates reject `developer`;
    // folds developer+system into one leading system message).
    let mut prepared = remap_developer_role(prepared);
    // Behavior 1: auto-close dangling <think> before <tool_call> in history.
    autoclose_assistant_think(&mut prepared);
    // Behavior 2: resolve + strip inline think-control tokens.
    let (prepared, control_override) = resolve_think_control(&prepared);
    let effective_thinking = control_override.unwrap_or(enable_thinking);
    (prepared, effective_thinking)
}

impl ChatTokenizer {
    /// Returns a borrowed reference to the underlying HF tokenizer (for
    /// callers that need to drive low-level encode/decode directly).
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    /// One past the largest valid token id. `Tokenizer::get_vocab_size(true)`
    /// builds the whole vocabulary map (~45 ms at 248k entries) on every
    /// call; this reads the base size and the added tokens only.
    pub fn vocab_size(&self) -> u32 {
        let base = self.tokenizer.get_vocab_size(false) as u32;
        let added = self.tokenizer.get_added_tokens_decoder();
        added.keys().map(|&id| id + 1).fold(base, u32::max)
    }

    /// Bare-role literal filtering applies only when the model does NOT
    /// encode tool markup as text (Enntity/atlas 1c1a8fee, AGPL-3.0-only).
    pub(crate) fn filters_bare_role_literals(&self) -> bool {
        !self.glm_tool_markup_as_text && self.tokenizer.token_to_id("<|im_start|>").is_some()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if super::hy4::is_native(&self.tokenizer)
            && let Some(id) = super::hy4::think_alias(&self.tokenizer, text)
        {
            return Ok(vec![id]);
        }
        // HF's normalized splits/offsets can consume hundreds of MiB for a
        // long prompt. Acquire before touching the tokenizer and retain the
        // permit until the Encoding is dropped, including on error/unwind.
        let _permit = self
            .large_encode_gate
            .as_ref()
            .and_then(|gate| gate.acquire(text.len()));
        let encoding = super::ids_only::encode(&self.tokenizer, text, self.ids_only)
            .map_err(|e| anyhow::anyhow!("Tokenizer encode error: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// [`Self::encode`] on the added-token-free tokenizer (the Qwen4
    /// encoding's data segments): special-looking substrings stay ordinary
    /// BPE tokens. Falls back to `tokenizer` when no plain tokenizer loaded.
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let _permit = self
            .large_encode_gate
            .as_ref()
            .and_then(|gate| gate.acquire(text.len()));
        let tokenizer = self.plain_tokenizer.as_ref().unwrap_or(&self.tokenizer);
        let encoding = super::ids_only::encode(tokenizer, text, self.ids_only)
            .map_err(|e| anyhow::anyhow!("Tokenizer encode error: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The Qwen4 segment encoding concatenated: `allow_special` segments
    /// through the full tokenizer, data segments through the plain one.
    fn encode_segments(&self, segs: &[super::qwen4::EncodeSegment]) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for seg in segs {
            out.extend(if seg.allow_special {
                self.encode(&seg.text)?
            } else {
                self.encode_plain(&seg.text)?
            });
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let native = super::hy4::is_native(&self.tokenizer);
        self.tokenizer
            .decode(ids, !native)
            .map(|s| super::hy4::canonical(s, native))
            .map_err(|e| anyhow::anyhow!("Tokenizer decode error: {e}"))
    }

    /// Decode without stripping special tokens. Use when tool calling is active —
    /// some tokenizers register `<tool_call>` as a special token, and skip_special
    /// would strip it, breaking tool call detection.
    pub fn decode_with_special(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map(|s| super::hy4::canonical(s, super::hy4::is_native(&self.tokenizer)))
            .map_err(|e| anyhow::anyhow!("Tokenizer decode error: {e}"))
    }

    /// Incremental detokenizer (vLLM `detokenize_incrementally` scheme).
    /// Returns the newly-STABLE decoded bytes of `toks` since the last call and
    /// advances the offsets. Only the suffix window `toks[prefix_offset..]` is
    /// decoded each call (a handful of tokens since the last stable boundary),
    /// so streaming a full response is O(n) rather than re-decoding the whole
    /// history every token (O(n²)).
    ///
    /// Byte-identical to `decode(&all_toks)` + `trim_end_matches('\u{FFFD}')`
    /// for byte-level BPE and SentencePiece tokenizers: a token's decoded bytes
    /// do not depend on tokens before it, so `decode(toks[prefix_offset..])` is
    /// exactly the corresponding suffix of `decode(toks)`. A token whose window
    /// decode ends in U+FFFD (incomplete multibyte) is held back — the offsets
    /// stay put, so the window naturally extends until a later token completes
    /// the codepoint (same deferral the old `trim_end_matches` did). Uses the
    /// skip-special-tokens `decode`, matching the full-decode it replaces.
    pub fn incremental_decode(
        &self,
        toks: &[u32],
        prefix_offset: &mut usize,
        read_offset: &mut usize,
    ) -> String {
        // Guard against stale offsets after an `all_toks` reset.
        if *read_offset > toks.len() || *prefix_offset > *read_offset {
            *prefix_offset = 0;
            *read_offset = 0;
        }
        let prefix_text = self
            .decode(&toks[*prefix_offset..*read_offset])
            .unwrap_or_default();
        let new_text = self.decode(&toks[*prefix_offset..]).unwrap_or_default();
        if new_text.len() > prefix_text.len()
            && !new_text.ends_with('\u{FFFD}')
            && let Some(delta) = new_text.get(prefix_text.len()..)
        {
            let delta = delta.to_string();
            *prefix_offset = *read_offset;
            *read_offset = toks.len();
            return delta;
        }
        // Incomplete multibyte at the tail (or a non-boundary split): hold this
        // token; the offsets stay put so the next call retries with more context.
        String::new()
    }

    /// Create a stateful streaming decoder wrapper. Each `step(token_id)` returns
    /// `Ok(Some(chunk))` when enough bytes have accumulated for valid UTF-8,
    /// or `Ok(None)` for incomplete multi-byte sequences.
    pub fn streaming_decoder(&self, skip_special_tokens: bool) -> StreamingDecoder<'_> {
        StreamingDecoder {
            hy4: super::hy4::is_native(&self.tokenizer),
            inner: self.tokenizer.decode_stream(skip_special_tokens),
        }
    }

    /// Apply the Jinja chat template and encode to token IDs.
    ///
    /// `messages`: Vec of serde_json::Value objects with `role`, `content`,
    ///             and optionally `tool_calls`, `reasoning_content`.
    /// `tools`: Optional tool definitions (passed to Jinja context).
    /// `enable_thinking`: Controls `<think>` generation prompt behavior.
    pub fn apply_chat_template_jinja(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
        disable_tool_steering: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_jinja_with_effort(
            messages,
            tools,
            enable_thinking,
            disable_tool_steering,
            None,
            None,
        )
    }

    pub fn apply_chat_template_jinja_with_effort(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
        disable_tool_steering: bool,
        reasoning_effort: Option<&str>,
        preserve_thinking: Option<bool>,
    ) -> Result<Vec<u32>> {
        if let ChatEncoding::Deepseek(dialect) = self.chat_encoding {
            if dialect == super::deepseek_v4::Dialect::V41 {
                let segs = super::deepseek_v4::encode_segments(
                    dialect,
                    messages,
                    tools,
                    enable_thinking,
                    reasoning_effort,
                )?;
                return self.encode_segments(&segs);
            }
            let rendered = super::deepseek_v4::encode_messages(
                dialect,
                messages,
                tools,
                enable_thinking,
                reasoning_effort,
            )?;
            return self.encode(&rendered);
        }
        if self.chat_encoding == ChatEncoding::Qwen4 {
            let segs = super::qwen4::encode_segments(
                messages,
                tools,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
                true, // the Jinja path continues an open assistant turn
            )?;
            return self.encode_segments(&segs);
        }

        let rendered = super::chat_render::render_chat(
            &self.jinja_env,
            messages,
            tools,
            super::chat_render::RenderFlags {
                enable_thinking,
                disable_tool_steering,
                reasoning_effort,
                template_effort_default: self.verbatim_prompt,
                effort_uses_off: self.effort_uses_off,
                preserve_thinking,
                allow_continue_final: true,
            },
        )?;

        // Debug: log the tail of the rendered template for the first few requests.
        // Use floor_char_boundary to avoid panicking on multi-byte UTF-8 (e.g. Swedish å ä ö).
        if rendered.len() < 2000 {
            let tail_start = rendered.floor_char_boundary(rendered.len().saturating_sub(200));
            tracing::info!(
                "Jinja rendered ({} chars): {:?}",
                rendered.len(),
                &rendered[tail_start..]
            );
        }

        self.encode_rendered(&rendered)
    }

    /// Apply the OpenAI-variant template (if available), falling back to the default.
    /// The OpenAI variant gates historical `<think>` wrappers on enable_thinking,
    /// preventing the model from learning a "always think" pattern during tool use.
    pub fn apply_chat_template_openai(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
        disable_tool_steering: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_openai_with_effort(
            messages,
            tools,
            enable_thinking,
            disable_tool_steering,
            None,
            None,
        )
    }

    pub fn apply_chat_template_openai_with_effort(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
        disable_tool_steering: bool,
        reasoning_effort: Option<&str>,
        preserve_thinking: Option<bool>,
    ) -> Result<Vec<u32>> {
        if self.chat_encoding == ChatEncoding::Qwen4 {
            let segs = super::qwen4::encode_segments(
                messages,
                tools,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
                false, // the OpenAI path always adds the generation prompt
            )?;
            return self.encode_segments(&segs);
        }
        if matches!(self.chat_encoding, ChatEncoding::Deepseek(_)) {
            return self.apply_chat_template_jinja_with_effort(
                messages,
                tools,
                enable_thinking,
                disable_tool_steering,
                reasoning_effort,
                preserve_thinking,
            );
        }
        if let Some(ref env) = self.openai_jinja_env {
            // Same render core as apply_chat_template_jinja, minus the
            // continue-final diagnostic (this path always adds the
            // generation prompt, preserving historical behavior).
            let rendered = super::chat_render::render_chat(
                env,
                messages,
                tools,
                super::chat_render::RenderFlags {
                    enable_thinking,
                    disable_tool_steering,
                    reasoning_effort,
                    template_effort_default: self.verbatim_prompt,
                    effort_uses_off: self.effort_uses_off,
                    preserve_thinking,
                    allow_continue_final: false,
                },
            )
            .map_err(|e| anyhow::anyhow!("Failed to render OpenAI Jinja template: {e}"))?;
            self.encode_rendered(&rendered)
        } else {
            self.apply_chat_template_jinja_with_effort(
                messages,
                tools,
                enable_thinking,
                disable_tool_steering,
                reasoning_effort,
                preserve_thinking,
            )
        }
    }

    /// Legacy apply_chat_template for callers that pass (role, content) tuples.
    /// Converts to JSON messages and delegates to apply_chat_template_jinja.
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        enable_thinking: bool,
        _image_pad_counts: &[usize],
    ) -> Result<Vec<u32>> {
        let json_messages: Vec<serde_json::Value> = messages
            .iter()
            .map(|(role, content)| {
                serde_json::json!({
                    "role": role,
                    "content": content,
                })
            })
            .collect();

        self.apply_chat_template_jinja(&json_messages, None, enable_thinking, false)
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn think_end_token_id(&self) -> Option<u32> {
        if !self.supports_thinking {
            return None;
        }
        match self.encode("</think>") {
            Ok(ids) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        }
    }

    pub fn supports_thinking(&self) -> bool {
        self.supports_thinking
    }

    pub fn uses_deepseek_v4_encoding(&self) -> bool {
        matches!(self.chat_encoding, ChatEncoding::Deepseek(_))
    }

    /// Encode the `<|image_pad|>` placeholder token and return its ID.
    /// Returns `None` when the tokenizer doesn't have this token (text-only
    /// models). Cheap to call repeatedly — the underlying tokenizer caches
    /// single-token encodes.
    pub fn image_pad_token_id(&self) -> Option<u32> {
        // Qwen's spelling, Inkling 2's image token, or DeepSeek-V4.1's image placeholder.
        [
            "<|image_pad|>",
            atlas_core::config::INKLING2_IMAGE_TOKEN,
            "<｜deepseek_image｜>",
        ]
        .into_iter()
        .find_map(|t| self.encode(t).ok().filter(|ids| ids.len() == 1))
        .map(|ids| ids[0])
    }

    /// `<|video_pad|>`, the temporal sibling. `None` on a tokenizer without
    /// it — every text-only model, and any VL model that predates video.
    pub fn video_pad_token_id(&self) -> Option<u32> {
        self.encode("<|video_pad|>")
            .ok()
            .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None })
    }

    /// Post-process a rendered token sequence to expand `<|image_pad|>`
    /// placeholders. The Qwen3-VL / Qwen3.6 chat template emits exactly one
    /// `<|image_pad|>` per image, but the vision encoder produces
    /// `grid_h * grid_w` patches per image. At embed-injection time the
    /// server expects one pad token per patch so each patch's embedding
    /// lands at the right hidden-state position — this helper does the
    /// fan-out.
    ///
    /// `pad_counts[i]` is the number of patches the i-th image produces.
    /// Extra or missing `<|image_pad|>` occurrences (vs `pad_counts.len()`)
    /// pass through unchanged, matching counts are replicated in place.
    pub fn expand_vision_pads(&self, tokens: Vec<u32>, pad_counts: &[usize]) -> Vec<u32> {
        if pad_counts.is_empty() || pad_counts.iter().all(|&c| c <= 1) {
            return tokens;
        }
        if let Some((img, start, end)) = self.omni_image_tokens {
            return expand_omni_pads(tokens, pad_counts, img, start, end);
        }
        let image_pad = self.image_pad_token_id();
        let video_pad = self.video_pad_token_id();
        if image_pad.is_none() && video_pad.is_none() {
            return tokens;
        }
        let extra: usize = pad_counts.iter().map(|c| c.saturating_sub(1)).sum();
        let mut out = Vec::with_capacity(tokens.len() + extra);
        let mut img_idx = 0usize;
        for t in tokens {
            let pad_id = t;
            if Some(t) == image_pad || Some(t) == video_pad {
                let count = pad_counts.get(img_idx).copied().unwrap_or(1).max(1);
                for _ in 0..count {
                    out.push(pad_id);
                }
                img_idx += 1;
            } else {
                out.push(t);
            }
        }
        out
    }
}

#[path = "chat_impl/load.rs"]
mod load;

#[path = "chat_impl/omni_pads.rs"]
mod omni_pads;
pub(crate) use omni_pads::*;
