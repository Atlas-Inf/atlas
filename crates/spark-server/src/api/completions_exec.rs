// SPDX-License-Identifier: AGPL-3.0-only

//! Blocking execution loop for legacy `/v1/completions`: batched prompts
//! × `n` choices, sequential scheduler requests (mirrors the chat n>1
//! loop in `chat_blocking.rs`), prompt-major choice indices
//! (`index = prompt_i * n + n_i`), summed usage.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use std::sync::Arc;

use crate::AppState;
use crate::openai::{CompletionChoice, CompletionRequest, CompletionResponse, Usage};

use super::compact::openai_error_response;
use super::completions_logprobs::build_completion_logprobs;
use super::inference_impl::strip_stop_sequences_matched;
use super::inference_types::{InferenceRequest, RepetitionDetectionParams};
use super::strip::strip_thinking_tags;

pub(super) fn validate_logit_bias(
    bias: Option<&std::collections::HashMap<String, f64>>,
) -> Result<(), Box<Response>> {
    if let Some(map) = bias {
        for (key, value) in map {
            if key.parse::<u32>().is_err() {
                return Err(Box::new(super::compact::openai_error_response_with_param(
                    StatusCode::BAD_REQUEST,
                    format!("Invalid logit_bias token ID key '{key}': expected a u32"),
                    Some("logit_bias"),
                    None,
                )));
            }
            if !(-100.0..=100.0).contains(value) {
                return Err(Box::new(super::compact::openai_error_response_with_param(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Invalid logit_bias value {value} for token ID '{key}': expected a number between -100 and 100"
                    ),
                    Some("logit_bias"),
                    None,
                )));
            }
        }
    }
    Ok(())
}

/// Sampling/request parameters resolved once by the handler and shared
/// by every choice in the request.
pub(super) struct CompletionParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub top_n_sigma: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub stop_tokens: Vec<u32>,
    pub repetition_detection: Option<RepetitionDetectionParams>,
    /// Clamped `logprobs` (OpenAI integer form). Drives generated-token
    /// logprobs always, and prompt logprobs when `echo` is set.
    pub logprobs_k: Option<u8>,
    /// M2 per-request LoRA routing: resolved adapter slot (`-1` = defer to
    /// the installed active adapter).
    pub adapter_slot: i32,
    /// Resolved source-language token id (0 = deployment default).
    pub src_lang_id: u32,
    /// Resolved target-language token id (0 = deployment default).
    pub tgt_lang_id: u32,
    /// NLLB beam search: beams per request (1 = greedy).
    pub num_beams: u32,
    /// NLLB beam search: length penalty.
    pub length_penalty: f32,
    /// NLLB beam search: early stopping.
    pub early_stopping: bool,
}

/// Run every (prompt × n) choice sequentially and assemble the response.
pub(super) async fn run_blocking(
    state: Arc<AppState>,
    req: &CompletionRequest,
    prompts: Vec<Vec<u32>>,
    p: CompletionParams,
) -> Response {
    // n is validated to 1..=128 at the handler entry. The capacity is a
    // HINT clamped independently of user input (the vec grows amortized
    // past it) so no request can size an allocation directly.
    let n = req.n.clamp(1, 128);
    let mut choices: Vec<CompletionChoice> =
        Vec::with_capacity(prompts.len().saturating_mul(n).min(1024));
    let mut sum_prompt = 0usize;
    let mut sum_completion = 0usize;
    let mut sum_cached = 0usize;
    let mut sum_reasoning = 0usize;
    let mut sum_accepted = 0usize;
    let mut last_ttft = 0.0f64;
    let mut last_tps = 0.0f64;

    for (prompt_i, prompt_tokens) in prompts.iter().enumerate() {
        sum_prompt += prompt_tokens.len();
        let mut prompt_cached = 0;
        for n_i in 0..n {
            let timeout_at = match state.request_deadline(req.timeout) {
                Ok(at) => at,
                Err(msg) => return openai_error_response(StatusCode::BAD_REQUEST, msg.into()),
            };
            let (tx, rx) = tokio::sync::oneshot::channel();
            let session_hash = crate::session_manager::compute_session_hash(prompt_tokens);
            let request = InferenceRequest::Blocking {
                prompt_tokens: Arc::new(prompt_tokens.clone()),
                session_hash,
                adapter_slot: p.adapter_slot,
                src_lang_id: p.src_lang_id,
                tgt_lang_id: p.tgt_lang_id,
                num_beams: p.num_beams,
                length_penalty: p.length_penalty,
                early_stopping: p.early_stopping,
                image_pixels: Vec::new(),
                max_tokens: req.max_tokens,
                min_tokens: 0,
                ignore_eos: req.ignore_eos,
                temperature: p.temperature,
                top_k: p.top_k,
                top_p: p.top_p,
                top_n_sigma: p.top_n_sigma,
                min_p: p.min_p,
                repetition_penalty: p.repetition_penalty,
                presence_penalty: p.presence_penalty,
                frequency_penalty: p.frequency_penalty,
                // Legacy /v1/completions path doesn't have tool semantics,
                // so no DRY (would dampen legitimate long-repeated prose).
                dry_multiplier: 0.0,
                dry_base: 1.75,
                dry_allowed_length: 2,
                lz_penalty: 0.0,
                logit_bias: p.logit_bias.clone(),
                stop_tokens: p.stop_tokens.clone(),
                enable_thinking: false,
                force_nonempty_content: false,
                thinking_budget: None,
                repetition_detection: p.repetition_detection,
                require_tool_call: false,
                tools_present: false,
                suppress_tool_call: false,
                disable_mtp: req.disable_mtp,
                grammar_spec: None,
                // Distinct choices need distinct sampling streams; same
                // offset scheme as chat_blocking's n>1 loop.
                seed: req
                    .seed
                    .map(|s| s.wrapping_add((prompt_i * n + n_i) as u64)),
                top_logprobs: p.logprobs_k,
                prompt_logprobs: if req.echo { p.logprobs_k } else { None },
                echo: req.echo,
                timeout_at,
                response_tx: super::BlockingTx::new(
                    tx,
                    super::inference_impl::stop_watch(&state, &req.stop),
                ),
            };

            if state.request_tx.send(request).await.is_err() {
                return openai_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Scheduler queue full".to_string(),
                );
            }
            let mut response = match rx.await {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    return openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Inference error: {e}"),
                    );
                }
                Err(_) => {
                    return openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Inference cancelled".to_string(),
                    );
                }
            };

            let completion_text = match state.tokenizer.decode(&response.output_tokens) {
                Ok(t) => t,
                Err(e) => {
                    return openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Decode error: {e}"),
                    );
                }
            };
            // Strips apply to the COMPLETION only; echoed prompt text is
            // returned verbatim per the legacy spec.
            let (completion_text, matched) =
                strip_stop_sequences_matched(completion_text, &req.stop);
            if matched.is_some() && response.finish_reason == "length" {
                response.finish_reason = "stop".into();
            }
            let completion_text = strip_thinking_tags(&completion_text);
            let text = if req.echo {
                let prompt_text = state.tokenizer.decode(prompt_tokens).unwrap_or_default();
                format!("{prompt_text}{completion_text}")
            } else {
                completion_text
            };

            let logprobs = p.logprobs_k.map(|_| {
                let decode = |id: u32| state.tokenizer.decode(&[id]).unwrap_or_default();
                build_completion_logprobs(
                    &decode,
                    req.echo,
                    prompt_tokens,
                    &response.prompt_logprobs,
                    &response.output_tokens,
                    &response.logprobs,
                )
            });

            sum_completion += response.output_tokens.len();
            prompt_cached = prompt_cached.max(response.cached_prompt_tokens);
            sum_reasoning += response.reasoning_tokens as usize;
            sum_accepted += response.accepted_prediction_tokens;
            last_ttft = response.time_to_first_token_ms;
            last_tps = if response.decode_time_ms > 0.0 {
                (response.output_tokens.len().saturating_sub(1)) as f64
                    / (response.decode_time_ms / 1000.0)
            } else {
                0.0
            };

            choices.push(assemble_choice(
                req,
                prompt_i * n + n_i,
                text,
                logprobs,
                response,
            ));
        }
        sum_cached += prompt_cached as usize;
    }

    let usage = Usage {
        prompt_tokens: sum_prompt,
        completion_tokens: sum_completion,
        total_tokens: sum_prompt + sum_completion,
        prompt_tokens_details: Some(crate::openai::PromptTokensDetails {
            cached_tokens: sum_cached,
            audio_tokens: 0,
        }),
        completion_tokens_details: Some(crate::openai::CompletionTokensDetails {
            reasoning_tokens: sum_reasoning,
            audio_tokens: 0,
            accepted_prediction_tokens: sum_accepted,
            rejected_prediction_tokens: 0,
        }),
        time_to_first_token_ms: last_ttft,
        response_tokens_per_second: last_tps,
    };

    Json(CompletionResponse::from_choices(
        &state.model_name,
        choices,
        usage,
    ))
    .into_response()
}

/// Assemble after text processing, retaining the scheduler's exact IDs when
/// requested. Generated IDs never include an echoed prompt or reconstructed
/// text, which can omit special tokens or merge byte pieces.
fn assemble_choice(
    req: &CompletionRequest,
    index: usize,
    text: String,
    logprobs: Option<crate::openai::CompletionLogprobs>,
    response: super::inference_types::InferenceResponse,
) -> CompletionChoice {
    CompletionChoice {
        index,
        text,
        finish_reason: response.finish_reason,
        token_ids: req.return_token_ids.then_some(response.output_tokens),
        logprobs,
    }
}

#[cfg(test)]
#[path = "completions_token_ids_tests.rs"]
mod token_ids_tests;

#[cfg(test)]
#[path = "completions_spec_policy_tests.rs"]
mod spec_policy_tests;

#[cfg(test)]
#[path = "completions_stream_error_tests.rs"]
mod stream_error_tests;

#[cfg(test)]
#[path = "logit_bias_tests.rs"]
mod logit_bias_tests;
