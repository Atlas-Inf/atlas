// SPDX-License-Identifier: AGPL-3.0-only

//! Shared `#[cfg(test)]` fixtures for the scheduler tests.
//!
//! The scheduler's existing unit tests all test PURE cores (see
//! `rollback_tests.rs`, `emit_step.rs::cc6_envelope_streak_tests`)
//! precisely because no `ActiveSeq` fixture existed. That is fine for a
//! pure predicate, but it cannot catch a guard whose bug is in the
//! ORDER of statements inside `emit_token` — which is exactly the
//! `think_skip_count` reset. This module supplies one real `ActiveSeq`
//! so behavioural tests can drive the real entry point.
//!
//! SSOT: one fixture for every scheduler test that needs an `ActiveSeq`;
//! new call sites extend this, they do not copy it.

use super::types::{ActiveSeq, ResponseSink};
use super::{DEFAULT_LZ_PENALTY, SsmDecodeRing};
use crate::api::InferenceResponse;
use anyhow::Result;
use spark_model::traits::SequenceState;
use std::time::Instant;

pub(super) const EOS: &[u32] = &[151645];
const TOOL_END: Option<u32> = Some(151658);

pub(super) type RespRx = tokio::sync::oneshot::Receiver<Result<InferenceResponse>>;

/// A real `ActiveSeq` with a blocking oneshot sink. `min_tokens` is
/// deliberately set to a value DIFFERENT from `remaining` (7) so a
/// call-site mutation that passes the wrong field flips a test red. Keep the
/// returned receiver alive during emission; dropping it cancels the request.
pub(super) fn test_seq(
    output_tokens: Vec<u32>,
    remaining: usize,
    guard_stop: Option<&'static str>,
    seq_len: usize,
) -> (ActiveSeq, RespRx) {
    let mut seq = SequenceState::host_only(0);
    seq.seq_len = seq_len;
    test_owned_seq(seq, output_tokens, remaining, guard_stop)
}

/// Consumes one real owner; never replaces a live state with a placeholder.
pub(super) fn test_owned_seq(
    seq: SequenceState,
    output_tokens: Vec<u32>,
    remaining: usize,
    guard_stop: Option<&'static str>,
) -> (ActiveSeq, RespRx) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let now = Instant::now();
    let a = ActiveSeq {
        seq,
        session_hash: 0,
        last_token: output_tokens.last().copied().unwrap_or(0),
        output_tokens,
        remaining,
        min_tokens: 7,
        eos_tokens: EOS.to_vec(),
        finished: true,
        engine_error: None,
        guard_stop,
        param_close_pending: 0,
        sink: ResponseSink::Blocking(Some(tx.into())),
        cancel_flag: None,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 0.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        repetition_penalty_window: 256,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        lz_penalty: DEFAULT_LZ_PENALTY,
        dry_multiplier: 0.0,
        dry_base: 0.0,
        dry_allowed_length: 0,
        dry_sequence_breakers: Vec::new(),
        logit_bias: Vec::new(),
        inside_thinking: false,
        enable_thinking: false,
        thinking_budget: None,
        repetition_detection: None,
        spontaneous_think_budget: 0,
        thinking_tokens: 0,
        force_end_thinking: false,
        think_force_closed: false,
        sentence_defer_count: 0,
        consecutive_confident: 0,
        in_code_fence: false,
        think_end_token: None,
        think_start_token: None,
        think_ended: false,
        think_just_ended: false,
        post_think_emitted: 0,
        spec_adapt: Default::default(),
        think_skip_count: 0,
        tool_call_end_token: TOOL_END,
        require_tool_call: false,
        tool_request: false,
        tools_present: false,
        tool_call_start_token: None,
        tool_call_opened: false,
        inside_tool_body: false,
        tool_call_completed: false,
        post_completion_tool_opens: 0,
        tool_body_streak_tokens: 0,
        inside_parameter_body: false,
        param_body_chars_emitted: 0,
        suppress_tool_call: false,
        disable_mtp: false,
        mtp_acct: Default::default(),
        content_started: false,
        content_tokens: 0,
        prose_tokens_since_last_tool: 0,
        think_watchdog_fires: 0,
        loop_steers: 0,
        loop_steer_max: 0,
        rollback_count: 0,
        ssm_rollback_ring: SsmDecodeRing::new(0),
        grammar_state: None,
        pending_drafts: Vec::new(),
        pending_draft_conf: Vec::new(),
        last_token_time: now,
        request_start: now,
        decode_start: now,
        seed: None,
        top_logprobs: None,
        logprobs_data: Vec::new(),
        timeout_at: None,
        adaptive: crate::adaptive_sampler::AdaptiveSamplingState::new(0.0),
        cached_prompt_tokens: 0,
        preempt_immune_until_tokens: 0,
    };
    (a, rx)
}

/// Inkling 2's turn markers (`crate::inkling_turn`), at ids inside the
/// 2048-token test vocabulary: the scheduler only compares ids.
pub(super) mod inkling {
    use super::{ActiveSeq, RespRx, test_seq};
    use crate::scheduler::sched_ctx::SchedCtx;

    /// `<|message_model|>`: opens every block.
    pub const MESSAGE: u32 = 1101;
    /// `<|content_text|>`.
    pub const TEXT: u32 = 1104;
    /// `<|content_model_end_sampling|>`: the end token.
    pub const EOS: u32 = 1106;
    /// `<|content_thinking|>`: the scheduler's think start.
    pub const THINKING: u32 = 1108;
    /// `<|end_message|>`: closes every block; the scheduler's think end.
    pub const END: u32 = 1110;
    /// `<|content_invoke_tool_json|>`.
    pub const TOOL_JSON: u32 = 1149;

    /// A run serving Inkling: `<|message_model|>` opens the blocks.
    pub fn sched() -> SchedCtx {
        let mut s = SchedCtx::for_test();
        s.limits.message_open = Some(MESSAGE);
        s
    }

    /// A turn as promotion leaves it (`an_inkling_turn_is_promoted_between_blocks`):
    /// the header emitted, no block open or closed, the request's budget, the
    /// server ceiling Inkling's MODEL.toml sets.
    pub fn seq(enable_thinking: bool, thinking_budget: Option<u32>) -> (ActiveSeq, RespRx) {
        let (mut a, rx) = test_seq(vec![MESSAGE], 1000, None, 40);
        a.finished = false;
        a.min_tokens = 0;
        a.eos_tokens = vec![EOS];
        a.enable_thinking = enable_thinking;
        a.thinking_budget = thinking_budget;
        a.spontaneous_think_budget = 8192;
        a.inside_thinking = false;
        a.think_ended = false;
        a.think_end_token = Some(END);
        a.think_start_token = Some(THINKING);
        (a, rx)
    }
}

/// Grammar fixtures share one vocabulary: a token per ASCII byte, `<eos>`,
/// `<think>`, `</think>`, `<tool_call>`, padded to the 2048-token test
/// model's vocabulary.
pub(super) const GRAMMAR_VOCAB: usize = 2048;
pub(super) const GRAMMAR_EOS: u32 = 128;
pub(super) const THINK_START: u32 = 1000;
pub(super) const THINK_END: u32 = 1001;
/// Also the test model's raw top (`strict_grammar_tests/decode.rs`
/// `RAW_TOP`), so a sampled first token can be the native tool opener.
pub(super) const GRAMMAR_TOOL_CALL: u32 = 203;

pub(super) fn grammar_engine() -> crate::grammar::GrammarEngine {
    let vocab: Vec<String> = (0..GRAMMAR_VOCAB as u32)
        .map(|t| match t {
            0..128 => (t as u8 as char).to_string(),
            GRAMMAR_EOS => "<eos>".into(),
            THINK_START => "<think>".into(),
            THINK_END => "</think>".into(),
            GRAMMAR_TOOL_CALL => "<tool_call>".into(),
            _ => format!("<pad{t}>"),
        })
        .collect();
    crate::grammar::GrammarEngine::new(&vocab, &[GRAMMAR_EOS as i32]).unwrap()
}

/// A 3-token, 600-max-token request with neutral sampling; `$extra` supplies
/// the variant's channel (and a streaming request's cancel flag).
macro_rules! test_request {
    ($variant:ident, $($extra:tt)*) => {
        InferenceRequest::$variant {
            prompt_tokens: std::sync::Arc::new(vec![1, 2, 3]),
            session_hash: 0,
            adapter_slot: -1,
            src_lang_id: 0,
            tgt_lang_id: 0,
            num_beams: 1,
            length_penalty: 1.0,
            early_stopping: false,
            force_nonempty_content: false,
            image_pixels: vec![],
            max_tokens: 600,
            min_tokens: 0,
            ignore_eos: false,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            top_n_sigma: 0.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            lz_penalty: 0.0,
            logit_bias: vec![],
            stop_tokens: vec![],
            enable_thinking: false,
            thinking_budget: None,
            repetition_detection: None,
            require_tool_call: false,
            tools_present: true,
            suppress_tool_call: false,
            disable_mtp: false,
            grammar_spec: None,
            seed: Some(1),
            top_logprobs: None,
            prompt_logprobs: None,
            echo: false,
            timeout_at: None,
            $($extra)*
        }
    };
}
pub(super) use test_request;
