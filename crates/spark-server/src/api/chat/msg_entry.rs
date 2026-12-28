// SPDX-License-Identifier: AGPL-3.0-only
//
// `MsgEntry` + the pre-loop builder that turns the inbound
// `ChatCompletionRequest.messages` into the local representation
// used by every downstream phase (json_messages, loop detector,
// task pin, observation mask, …).
//
// Lifted out of `chat::chat_completions_inner` (wave 4g) so the
// orchestrator stays under the 500-LoC cap.

use axum::http::StatusCode;
use axum::response::Response;

use atlas_core::config::VisionConfig;

use crate::ir::{ContentPart, ImageData, MediaKind, Message, Role};

use super::super::compact::openai_error_response;
use crate::tokenizer::{Glm5VisionPlaceholder, MiniCpmVisionPlaceholder, QwenVisionPlaceholder};

mod glm5_vision;
mod media;

#[path = "msg_entry/tail.rs"]
pub(super) mod tail;
#[cfg(test)]
use glm5_vision::checked_glm5_video_timestamps;

/// What the request path needs to decode a video: the operator's subprocess
/// policy and the sampling rate. Bundled so the signature does not grow two
/// more positional parameters that are always passed together.
pub(crate) struct VideoDecode<'a> {
    pub(crate) ffmpeg: &'a spark_model::video_decode_ffmpeg::FfmpegPolicy,
    pub(crate) fps: f32,
}

/// One rendered content item: text prose or a media marker. The parts keep
/// the client's interleaving; the template JSON and the encoder inputs are
/// both built from this one sequence.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum MsgContentPart {
    Text(String),
    Media(MediaKind),
}

/// Per-message data used by every downstream phase (json_messages, loop
/// detector, task pin, observation mask, …). `pub(super)` so
/// `chat::chat_completions_inner` and the other `chat/*` sub-files can
/// read every field.
pub(crate) struct MsgEntry {
    pub(super) role: String,
    pub(super) parts: Vec<MsgContentPart>,
    /// Structured tool_calls for the Jinja template (arguments
    /// pre-parsed to dicts).
    pub(super) tool_calls: Option<Vec<serde_json::Value>>,
    /// Links a tool-result message to the assistant call it answers.
    pub(super) tool_call_id: Option<String>,
    /// Historical reasoning trace from a prior assistant turn (the
    /// `<think>...</think>` body). Forwarded from `IncomingMessage`
    /// and passed to the Jinja template so the template can
    /// rehydrate the historical `<think>` block. Empty/None ⇒ no
    /// `<think>` block emitted for this message — prevents the
    /// empty-`<think></think>` poisoning pattern that triggers
    /// premature `<|im_end|>` (vLLM/SGLang #131, MLC commit d75d64e).
    pub(super) reasoning_content: Option<String>,
}

impl MsgEntry {
    /// All text parts joined in content order (media parts carry no prose).
    pub(super) fn text(&self) -> String {
        text_of_parts(&self.parts)
    }

    /// Media kinds in content order — the same order `collect_message_media`
    /// appends encoder items and pad counts.
    pub(super) fn media_kinds(&self) -> Vec<MediaKind> {
        self.parts
            .iter()
            .filter_map(|p| match p {
                MsgContentPart::Media(kind) => Some(*kind),
                MsgContentPart::Text(_) => None,
            })
            .collect()
    }

    /// Append prompt-pipeline text (hints, environment blocks) without
    /// disturbing media positions: it lands on the trailing text part, or
    /// becomes a new trailing text part after any trailing media.
    pub(super) fn append_text(&mut self, suffix: &str) {
        append_text_part(&mut self.parts, suffix);
    }

    /// Replace this entry's prose while keeping media parts in place. Used
    /// by duplicate-error masking, where the whole observation is swapped
    /// for a short pointer to the newest copy.
    pub(super) fn set_text(&mut self, text: String) {
        set_text_part(&mut self.parts, text);
    }
}

fn content_parts(m: &Message) -> Vec<MsgContentPart> {
    let mut parts = Vec::with_capacity(m.content.len());
    for part in &m.content {
        match part {
            ContentPart::Text(t) => {
                if t.is_empty() {
                    continue;
                }
                match parts.last_mut() {
                    Some(MsgContentPart::Text(last)) => last.push_str(t),
                    _ => parts.push(MsgContentPart::Text(t.clone())),
                }
            }
            ContentPart::Image(_) => parts.push(MsgContentPart::Media(MediaKind::Image)),
            ContentPart::Video(_) => parts.push(MsgContentPart::Media(MediaKind::Video)),
        }
    }
    parts
}

fn text_of_parts(parts: &[MsgContentPart]) -> String {
    parts
        .iter()
        .filter_map(|p| match p {
            MsgContentPart::Text(t) => Some(t.as_str()),
            MsgContentPart::Media(_) => None,
        })
        .collect()
}

fn append_text_part(parts: &mut Vec<MsgContentPart>, suffix: &str) {
    if suffix.is_empty() {
        return;
    }
    match parts.last_mut() {
        Some(MsgContentPart::Text(last)) => last.push_str(suffix),
        _ => parts.push(MsgContentPart::Text(suffix.to_string())),
    }
}

fn prefix_text_part(parts: &mut Vec<MsgContentPart>, prefix: &str) {
    if prefix.is_empty() {
        return;
    }
    match parts
        .iter_mut()
        .find(|p| matches!(p, MsgContentPart::Text(_)))
    {
        Some(MsgContentPart::Text(first)) => first.insert_str(0, prefix),
        _ => parts.push(MsgContentPart::Text(prefix.to_string())),
    }
}

fn set_text_part(parts: &mut Vec<MsgContentPart>, text: String) {
    let first_text = parts
        .iter()
        .position(|p| matches!(p, MsgContentPart::Text(_)));
    parts.retain(|p| !matches!(p, MsgContentPart::Text(_)));
    if text.is_empty() {
        return;
    }
    let part = MsgContentPart::Text(text);
    match first_text {
        Some(i) => parts.insert(i.min(parts.len()), part),
        None => parts.push(part),
    }
}

/// Outputs of [`build_msg_entries_admitted`]. Bundled as a struct because
/// the caller threads each field through five later phases.
pub(super) struct BuildOut {
    pub(super) messages: Vec<MsgEntry>,
    pub(super) cwd_hint: Option<String>,
    pub(super) image_pixels: Vec<spark_model::VisionItem>,
    pub(super) image_pad_counts: Vec<usize>,
    /// GLM-5-specific placeholder geometry. Empty for Qwen/text families;
    /// the template renderer uses this to expand GLM's image/video marker
    /// triples after Jinja rendering.
    pub(super) vision_placeholders: Vec<Glm5VisionPlaceholder>,
    /// Qwen3.8-specific placeholder geometry. Empty for GLM/text families;
    /// the renderer uses this to split each video into timestamped frame
    /// ranges after Jinja rendering.
    pub(super) qwen_vision_placeholders: Vec<QwenVisionPlaceholder>,
    /// MiniCPM-V-specific crop layout of each image. Empty for every other
    /// family.
    pub(super) minicpmv_placeholders: Vec<MiniCpmVisionPlaceholder>,
}

/// Bytes of data URIs (base64, about 4/3 of the fetched bytes) the remote
/// fetches of one request may bring in: the size of the largest request
/// body, so fetching cannot multiply it.
const REMOTE_FETCH_TOTAL_MAX: usize = 32 << 20;

/// Charge `len` data-URI bytes to a request's remote fetches.
#[allow(clippy::result_large_err)]
fn charge_fetched(fetched: &mut usize, len: usize) -> Result<(), Response> {
    *fetched += len;
    if *fetched > REMOTE_FETCH_TOTAL_MAX {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "this request's media URLs fetch more than {} MiB of data URIs, the \
                 per-request limit; send fewer or smaller media",
                REMOTE_FETCH_TOTAL_MAX >> 20
            ),
        ));
    }
    Ok(())
}

/// One media item on its way to the vision path: what it is, and the
/// encoder-input string it resolved to (always a data: URI or raw base64 by
/// the time it is in here — remote URLs are fetched or refused at
/// collection time).
struct MediaInput {
    kind: MediaKind,
    uri: String,
}

/// Append every media part on `m` to `media` **in content order**, growing
/// `image_pad_counts` in lockstep (each pad count is filled in later by the
/// preprocessor). Shared by the tool-message branch and the normal branch so
/// media rides every role uniformly — including tool results, the motivating
/// case for issue #165.
#[allow(clippy::result_large_err)]
fn collect_message_media(
    m: &Message,
    media: &mut Vec<MediaInput>,
    image_pad_counts: &mut Vec<usize>,
    remote: &super::remote_image::RemoteImagePolicy,
    fetched: &mut usize,
) -> Result<(), Response> {
    // ORDER IS A CONTRACT, and the order is the CLIENT'S. The template emits
    // one marker per media item in the order they appear in the content
    // array, and `expand_vision_pads` walks pad tokens left to right
    // consuming one count each — so this one pass, `MsgEntry::parts` and the
    // preprocessing loop below must all traverse `m.content` the same way.
    // Grouping by modality anywhere in that chain shows the model the items
    // in an order the caller never wrote, and does it silently: every count
    // still agrees with every other one.
    for part in &m.content {
        let (kind, data) = match part {
            ContentPart::Image(src) => (MediaKind::Image, &src.data),
            ContentPart::Video(src) => (MediaKind::Video, &src.data),
            ContentPart::Text(_) => continue,
        };
        media.push(MediaInput {
            kind,
            uri: resolve_media_uri(kind, data, remote, fetched)?,
        });
        image_pad_counts.push(0);
    }
    Ok(())
}

/// Resolve one media source to an encoder-input string, applying the
/// operator's remote-fetch policy. Shared by both modalities because the
/// policy and its failure modes are identical — only the noun in the message
/// differs.
#[allow(clippy::result_large_err)]
fn resolve_media_uri(
    kind: MediaKind,
    data: &ImageData,
    remote: &super::remote_image::RemoteImagePolicy,
    fetched: &mut usize,
) -> Result<String, Response> {
    let noun = match kind {
        MediaKind::Image => "image",
        MediaKind::Video => "video",
    };
    match data {
        ImageData::Base64(s) => Ok(s.clone()),
        // Neither the encoder nor the video decoder fetches remote URLs
        // itself. Either the operator has granted this server the
        // capability, in which case the URL is resolved to a data: URI here,
        // or it has not, in which case this is a 400 naming the flag. What
        // must not happen is feeding the URL string onward: it would reach
        // the base64 decoder and fail with a confusing "base64 decode
        // failed" (PCND: fail fast, with the real reason).
        ImageData::Url(url) => {
            let shown: String = url.chars().take(120).collect();
            if !remote.enabled {
                return Err(openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "{noun} URLs are not fetched by this server (got '{shown}'); \
                         send the {noun} as a base64 data: URI, or start the server \
                         with --vision-allow-remote-images to enable fetching"
                    ),
                ));
            }
            let remote_kind = match kind {
                MediaKind::Image => super::remote_image::RemoteMediaKind::Image,
                MediaKind::Video => super::remote_image::RemoteMediaKind::Video,
            };
            match super::remote_image::fetch_media_as_data_uri(url, remote, remote_kind) {
                Ok(data_uri) => {
                    charge_fetched(fetched, data_uri.len())?;
                    Ok(data_uri)
                }
                Err(why) => {
                    // The reason is surfaced rather than flattened to "could
                    // not fetch": the operator turned this on deliberately,
                    // and "resolves to a private address" and "exceeds the
                    // size cap" call for different fixes.
                    tracing::warn!("remote {noun} fetch refused: {shown}: {why}");
                    Err(openai_error_response(
                        StatusCode::BAD_REQUEST,
                        format!("could not fetch {noun} URL '{shown}': {why}"),
                    ))
                }
            }
        }
    }
}

/// [`build_msg_entries_admitted`] without vision bounds (tests).
#[cfg(test)]
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub(super) fn build_msg_entries(
    vision_config: Option<&VisionConfig>,
    vision_max_pixels: Option<usize>,
    remote_images: &super::remote_image::RemoteImagePolicy,
    video: &VideoDecode<'_>,
    input: &[Message],
    tools_active: bool,
    levers: &super::levers::ChatLevers,
    preserve_developer_role: bool,
) -> Result<BuildOut, Response> {
    build_msg_entries_admitted(
        vision_config,
        vision_max_pixels,
        remote_images,
        video,
        input,
        tools_active,
        levers,
        preserve_developer_role,
        super::vision_admit::AdmitCtx::default(),
    )
}

/// `build_msg_entries` under the server's vision bounds: each item is sized
/// from its header and admitted (`vision_admit`) before it is decoded.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub(super) fn build_msg_entries_admitted(
    vision_config: Option<&VisionConfig>,
    vision_max_pixels: Option<usize>,
    remote_images: &super::remote_image::RemoteImagePolicy,
    video: &VideoDecode<'_>,
    input: &[Message],
    tools_active: bool,
    levers: &super::levers::ChatLevers,
    preserve_developer_role: bool,
    admit: super::vision_admit::AdmitCtx<'_>,
) -> Result<BuildOut, Response> {
    // The item count is checked before any media is fetched or read.
    let parts = || input.iter().flat_map(|m| &m.content);
    let n_media = parts()
        .filter(|p| matches!(p, ContentPart::Image(_) | ContentPart::Video(_)))
        .count();
    let has_video = parts().any(|p| matches!(p, ContentPart::Video(_)));
    let admission = super::vision_admit::Admission::begin(admit, n_media, has_video)?;
    let mut fetched = 0usize;
    let mut messages: Vec<MsgEntry> = Vec::with_capacity(input.len());
    let mut media: Vec<MediaInput> = Vec::new();
    let mut image_pad_counts: Vec<usize> = Vec::new();
    let mut vision_placeholders: Vec<Glm5VisionPlaceholder> = Vec::new();
    let mut qwen_vision_placeholders: Vec<QwenVisionPlaceholder> = Vec::new();
    let mut minicpmv_placeholders: Vec<MiniCpmVisionPlaceholder> = Vec::new();
    let mut consecutive_tool_errors: u32 = 0;
    // BW1 bash-wandering watchdog: tally tool-call productivity across the
    // conversation so a steering nudge can fire if the agent explores/runs
    // many commands without ever writing the deliverable (gap #9).
    let mut total_tool_calls: usize = 0;
    let mut productive_tool_calls: usize = 0;
    // P1-6 (2026-07-09): (index into `messages`, pre-hint original
    // text) for every tool-result entry, for duplicate-error masking
    // after the loop. Comparison must see the ORIGINAL text — the
    // injected hints vary with the escalation counter and would break
    // exact-match grouping.
    let mut tool_result_originals: Vec<(usize, String)> = Vec::new();
    // Atlas's prompt aids below (tool-result markers and hints, the cwd hint,
    // the content-free system drop); none for a verbatim-prompt model.
    let aids = !levers.verbatim_prompt;

    // F6 (2026-05-26): `last_query_index` was previously used to gate
    // an empty `<think>\n\n</think>\n\n` injection for historical
    // assistant turns. The Jinja template already does this gating
    // itself (via its own `ns.last_query_index` computation) and the
    // injection here was the source of empty-think poisoning. Removed.
    for m in input.iter() {
        let mut parts = content_parts(m);
        // F6: a failed tool result (Anthropic `is_error`, carried as
        // `Message::tool_error`) gets an explicit ASCII marker — chat-tuned
        // models have no structural error concept and otherwise hallucinate
        // success over error text. Rendered here (not in the adapters) so
        // every surface gets identical prompt bytes, and applied before the
        // error-hint scan below so hints see the final text.
        if m.tool_error && aids {
            prefix_text_part(&mut parts, "[tool error]\n");
        }

        // Preserve structured tool_calls for the Jinja template.
        // Always extract from assistant messages — past turns may
        // carry tool_calls that the template MUST render even when
        // the current request didn't pass `tools`. `tc.arguments` is
        // already structured JSON in the IR (parsed at the adapter
        // boundary), so we forward it directly.
        let tool_calls_json = if m.role == Role::Assistant && !m.tool_calls.is_empty() {
            let parsed: Vec<serde_json::Value> = m
                .tool_calls
                .iter()
                .map(|tc| {
                    serde_json::json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments
                        }
                    })
                })
                .collect();
            Some(parsed)
        } else {
            None
        };

        // BW1: tally tool-call productivity (write/edit/build-run vs explore).
        if m.role == Role::Assistant && !m.tool_calls.is_empty() {
            for tc in &m.tool_calls {
                total_tool_calls += 1;
                if crate::hint_injector::tool_call_is_productive(&tc.name, &tc.arguments) {
                    productive_tool_calls += 1;
                }
            }
        }

        // Tool-response messages: pass raw content; Jinja template
        // handles `<tool_response>` wrapping and consecutive
        // grouping.
        if tools_active && m.role == Role::Tool {
            let text = text_of_parts(&parts);
            // P1-6 (2026-07-09): record the pre-hint original at the
            // index this entry is about to occupy.
            tool_result_originals.push((messages.len(), text.clone()));
            if aids && crate::hint_injector::looks_like_error(&text) {
                consecutive_tool_errors += 1;
                if let Some(hint) = crate::hint_injector::hint_for(&text, consecutive_tool_errors) {
                    append_text_part(&mut parts, &hint);
                }
            } else {
                consecutive_tool_errors = 0;
            }
            messages.push(MsgEntry {
                role: "tool".into(),
                parts,
                tool_calls: None,
                tool_call_id: m.tool_call_id.clone(),
                reasoning_content: None,
            });
            collect_message_media(
                m,
                &mut media,
                &mut image_pad_counts,
                remote_images,
                &mut fetched,
            )?;
            continue;
        }

        // Wave 3 (2026-05-26): `ATLAS_STRIP_REASONING_HISTORY=1` drops
        // historical reasoning_content entirely. Matches MLC commit
        // d75d64e (Apr 2026) `strip_reasoning_in_history` for qwen3,
        // whose PR description matches Atlas's Wave-1 failure mode
        // verbatim: echoing prior `<think>` traces makes the next turn
        // emit `<|im_end|>` prematurely AND seeds loop-attractor drift
        // on prior-failed-attempt token patterns (the `lean://` loop
        // observed in the Wave-1 opencode probe).
        let strip_reasoning = std::env::var("ATLAS_STRIP_REASONING_HISTORY")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        // OpenAI's `developer` role is the successor of `system` (o-series
        // clients send it). Normalize at build time so every downstream
        // system-message scan (cwd hint, CWD injection, vacuous-strip) and
        // the template see one canonical role — previously the mapping
        // happened only at JSON render time, so `developer` messages
        // bypassed those scans.
        let role = match &m.role {
            Role::Other(r) if r == "developer" && !preserve_developer_role => "system".to_string(),
            r => r.as_wire().to_string(),
        };
        messages.push(MsgEntry {
            role,
            parts,
            tool_calls: tool_calls_json,
            tool_call_id: m.tool_call_id.clone(),
            // F1: forward reasoning_content for assistant messages only.
            // Wave 3: when strip_reasoning=true, drop it for ALL turns,
            // forcing the template back to the pre-F1 "clean content
            // only" rendering shape — but without re-introducing the
            // empty-`<think>\n\n</think>\n\n` poisoning, because F6's
            // template change skips the wrapper when reasoning_content
            // is empty.
            reasoning_content: if m.role == Role::Assistant && !strip_reasoning {
                m.reasoning
                    .as_ref()
                    .map(|r| r.text.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            },
        });
        collect_message_media(
            m,
            &mut media,
            &mut image_pad_counts,
            remote_images,
            &mut fetched,
        )?;
    }

    // P1-6 (2026-07-09): duplicate-error observation masking
    // (arXiv:2508.21433 pattern). Feeding an identical error text back
    // verbatim N times reinforces the failing-call attractor (45k
    // collapse: 6x "BadResource: FileSystem.readFile (/home/nologik)").
    // Mask the OLDER occurrences of a repeated error-shaped tool
    // result, keeping only the NEWEST verbatim (hints attach to the
    // newest, which is preserved untouched). Kill-switch
    // ATLAS_NO_ERROR_DEDUP=1 restores verbatim history. MUST run
    // before the vacuous-system removal below — the recorded indices
    // refer to the un-shifted `messages` vec.
    if tools_active && aids && !error_dedup_disabled() {
        for (idx, replacement) in tail::duplicate_error_masks(&tool_result_originals) {
            messages[idx].set_text(replacement);
        }
    }

    // Extract working directory from the system message if present.
    let cwd_hint: Option<String> = messages.iter().find(|m| m.role == "system").and_then(|m| {
        let text = m.text();
        for line in text.lines() {
            let lower = line.to_lowercase();
            if (lower.contains("working directory")
                || lower.contains("working_directory")
                || lower.contains("cwd:"))
                && let Some(pos) = line.find(':')
            {
                let path = line[pos + 1..]
                    .trim()
                    .trim_matches(|c| c == '`' || c == '"' || c == '\'');
                if !path.is_empty() {
                    return Some(path.to_string());
                }
            }
        }
        None
    });

    // Inject CWD hint into the system message (NOT tool definitions —
    // those go to the Jinja template).
    if tools_active
        && aids
        && !levers.disable_cwd_hint_injection
        && let Some(ref cwd) = cwd_hint
    {
        let hints = format!("\n<environment>\nworking_directory: {cwd}\n</environment>");
        if let Some(first) = messages.first_mut()
            && first.role == "system"
        {
            first.append_text(&hints);
        }
    }

    // Neutralize a content-free leading system message. Clients (notably
    // Open WebUI's empty RAG/context template) inject a system message
    // carrying NO instruction — e.g. `"User Context:\n\n"` (trims to the
    // bare label `User Context:`). Models react to a content-free system
    // directive by producing terse / prematurely-terminated output
    // (isolated 2026-05-17: removing it 3x'd generation length on the
    // 3D-chess prompt). We can't fix the client, so Atlas adapts: treat
    // such a message as absent so a degenerate client prompt can't poison
    // generation. Conservative — only an empty body or a single short
    // bare `Label:` line qualifies; any substantive prompt is untouched.
    if aids
        && messages
            .first()
            .is_some_and(|m| m.role == "system" && tail::is_vacuous_system_content(&m.text()))
    {
        let removed = messages.remove(0);
        let dropped = removed.text();
        tracing::info!(
            dropped = %dropped.trim(),
            "Dropped content-free client system message (would bias the model toward terse output)"
        );
    }

    // Preprocess the media. One shared fail-fast point: if media was
    // supplied but the model has no vision encoder, reject the request
    // (issue #165) instead of silently dropping the user's input with a
    // 200 — the old text-only behavior lost images without any signal.
    //
    // ONE loop over the collected sequence, dispatching per item, so
    // `image_pixels[i]`, `image_pad_counts[i]` and the i-th rendered marker
    // are the same item by construction. Preprocessing images and videos in
    // separate passes would re-introduce the grouping this fix removed.
    let mut image_pixels: Vec<spark_model::VisionItem> = Vec::new();
    if !media.is_empty() {
        let Some(vcfg) = vision_config else {
            return Err(openai_error_response(
                StatusCode::BAD_REQUEST,
                "this model does not accept image or video input (no vision config)".to_string(),
            ));
        };
        image_pixels = media::preprocess_media(
            &media,
            vcfg,
            vision_max_pixels,
            video,
            admission,
            &mut image_pad_counts,
            &mut vision_placeholders,
            &mut qwen_vision_placeholders,
            &mut minicpmv_placeholders,
        )?;
    }

    // BW1 bash-wandering watchdog: if the agent has run many tool calls with
    // no productive file output, append a steering nudge to the most recent
    // tool response (what the model reads just before its next action). Gated
    // by ATLAS_BASH_WANDER_WATCHDOG (PCND, default-off).
    if tools_active
        && aids
        && let Some(hint) = crate::hint_injector::bash_wander_hint(
            total_tool_calls,
            productive_tool_calls,
            levers.bash_wander,
        )
        && let Some(last_tool) = messages.iter_mut().rev().find(|e| e.role == "tool")
    {
        last_tool.append_text(&hint);
    }

    Ok(BuildOut {
        messages,
        cwd_hint,
        image_pixels,
        image_pad_counts,
        vision_placeholders,
        qwen_vision_placeholders,
        minicpmv_placeholders,
    })
}

/// True when a system message carries no actual instruction and should
/// be treated as absent. Conservative by design — a substantive prompt
/// must never be stripped:
///   * empty / whitespace-only body, OR
///   * a single short bare label line ending in ':' with nothing after
///     it (e.g. `User Context:`, `Context:`, `System:`) — the residue
///     of an empty client template (Open WebUI's RAG/context block).
/// Anything multi-line, or with any text past the colon, is a real
/// prompt and returns false.
/// P1-6 (2026-07-09): kill-switch — `ATLAS_NO_ERROR_DEDUP=1` restores
/// verbatim duplicate-error history (disables the masking pass).
fn error_dedup_disabled() -> bool {
    std::env::var("ATLAS_NO_ERROR_DEDUP").as_deref() == Ok("1")
}

/// P1-6 (2026-07-09): duplicate-error observation masking.
///
/// Input: `(message_index, original_pre_hint_text)` for every
/// tool-result entry, in conversation order. Output: `(message_index,
/// replacement_text)` for the OLDER members of each duplicate-error
/// group; the newest member of each group stays verbatim. Two
/// tool results are duplicates when BOTH are error-shaped
/// (`crate::hint_injector::looks_like_error`) AND either equal after
/// trim or Jaccard >= 0.9 over 4-gram shingles (the loop_detector
/// measure — SSOT). Successful outputs never participate: identical
/// success observations (e.g. repeated `ls`) are legitimate.
#[cfg(test)]
#[path = "msg_entry_tests.rs"]
mod msg_entry_tests;

// A sibling file rather than a module inside `msg_entry_tests.rs`: these cases
// carried that file past the 500-LoC cap.
#[cfg(test)]
#[path = "msg_entry_media_order_tests.rs"]
mod msg_entry_media_order_tests;
