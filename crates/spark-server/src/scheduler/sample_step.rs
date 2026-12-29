// SPDX-License-Identifier: AGPL-3.0-only

//! Token sampling helpers (resample + sample + grammar-constrained sample).

use super::*;

/// A4 POST_THINK_MIN_REASONING floor width, installed once at scheduler
/// boot from MODEL.toml `[behavior].min_reasoning_floor_tokens`. Default 16
/// preserves the historical constant for every model that does not set the
/// key; 0 disables the floor.
static MIN_REASONING_FLOOR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(16);

/// Install the per-model A4 floor (called from `WatchdogCfg::from_behavior`).
pub fn set_min_reasoning_floor(v: u32) {
    MIN_REASONING_FLOOR.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn min_reasoning_floor() -> u32 {
    MIN_REASONING_FLOOR.load(std::sync::atomic::Ordering::Relaxed)
}

/// Which decode position a [`penalty_params_for`] /
/// [`crate::scheduler::logit_processors::process_position_logits`] call is
/// building for. The single discriminant that distinguishes the non-MTP
/// final-decode site (`decode_logits_seq::process_seq_logits`) from the MTP
/// verify / bootstrap sites — replacing the two divergent inline
/// `SamplingParams { .. }` literals (and the two divergent stage blocks)
/// with one SSOT.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PositionKind {
    FinalDecode,
    Verify,
}

impl PositionKind {
    /// AdaDec diagnostic path label — only tags the env-gated
    /// `ATLAS_ADADEC_DIAGNOSTIC` JSONL record; never alters a transform.
    pub(super) fn adadec_label(self) -> &'static str {
        match self {
            PositionKind::FinalDecode => "decode",
            PositionKind::Verify => "verify",
        }
    }
}

/// #192: penalty history for the CURRENT tool-call segment — the token
/// history slice that repetition / presence / frequency / LZ / DRY penalties
/// see, cut to AFTER the last completed `</tool_call>`.
///
/// With parallel tool calls the full-generation history compounds the
/// repetition penalty on the SECOND call's structural scaffold: the divide is
/// per OCCURRENCE (`logit /= rep_penalty` once per history hit, so 1.1^k), and
/// by call 2 the exact scaffold tokens from call 1 (`\n`=198, `</`=510,
/// `>`=29, `<tool_call>`) are crushed and lose to space-prefixed BPE variants
/// (` </`=672, ` >`=835) — breaking the close literal and garbling the call
/// (live 2026-07-02, hermes on Qwen3.6-27B: call 2 = `Berlin </ parameter >`
/// drift, and the penalized inter-call `<tool_call>`/`\n` suppressed the
/// third call outright). Scoping the history to the current segment gives
/// every call the same penalty landscape the FIRST call had — the one the
/// presets were tuned on — while keeping the intra-call anti-attractor role
/// (A1) fully intact. Whole-block call repetition is still bounded by the
/// post-completion open cap and the loop watchdogs.
///
/// No completed call in the history (single-call turns, plain chat,
/// `tool_call_end_token=None`) => the full history, byte-identical to the
/// previous behavior.
pub(super) fn penalty_history_scope(
    output_tokens: &[u32],
    tool_call_end_token: Option<u32>,
) -> &[u32] {
    match tool_call_end_token.and_then(|t| output_tokens.iter().rposition(|&x| x == t)) {
        Some(p) => &output_tokens[p + 1..],
        None => output_tokens,
    }
}

/// #192: drop the standing `<tool_call>` OPENER nudge while INSIDE a tool
/// body. `sampling_setup` arms a +3.0 exponential-decay bias on the opener
/// for tools-active requests to encourage a call to START; inside a body it
/// is pure distortion — observed live (2026-07-02, hermes): at a borderline
/// mid-value position it flipped the argmax to a spurious re-open
/// (`... </ parameter > \n<tool_call> ...`), garbling the second parallel
/// call. Negative (anti-repeat, -5/-10) opener values still apply everywhere.
/// Pure over the bias vec so it is unit-testable without an `ActiveSeq`.
pub(super) fn strip_in_tool_opener_bias(
    logit_bias: &mut Vec<(u32, f32)>,
    in_tool: bool,
    opener: Option<u32>,
) {
    if !in_tool {
        return;
    }
    let Some(tc_open) = opener else {
        return;
    };
    logit_bias.retain(|&(id, delta)| id != tc_open || delta <= 0.0);
}

/// Speculative `inside_tool_body` transition for the verify per-row loop —
/// mirrors the opener/closer rules of `update_tool_param_state` (emit path)
/// so row i sees the flag serial decode would hold after rows 0..i-1.
/// Pure over scalars for unit testing; the loop rolls the flag back after
/// the block, and emit re-advances accepted rows for real.
pub(super) fn advance_in_tool_flag(
    inside_thinking: bool,
    cur: bool,
    tok: u32,
    opener: Option<u32>,
    closer: Option<u32>,
) -> bool {
    if inside_thinking {
        return cur;
    }
    if opener == Some(tok) {
        true
    } else if closer == Some(tok) {
        false
    } else {
        cur
    }
}

/// P1-4 (2026-07-09): the min_p actually handed to the sampler at the sites
/// that previously passed hardcoded `0.0` literals — the caller's resolved
/// value (request value, already floored by MODEL.toml `min_p_floor` in
/// `sampling_setup`), or `0.0` under the kill-switch.
///
/// Those literals bypassed the exact FP8/NVFP4 argmax-flip safety net the
/// floor exists for. Threading the resolved value is the SSOT wiring fix and
/// is on by default; `ATLAS_NO_MTP_MINP=1` restores the literals. The switch
/// is `SchedLevers::mtp_minp`, read off the run's levers rather than a static.
pub(super) fn effective_min_p(
    min_p: f32,
    levers: &crate::scheduler::logit_processors::SamplingLevers,
) -> f32 {
    if levers.mtp_minp { min_p } else { 0.0 }
}

/// Build the penalty/bias-carrying [`SamplingParams`] for one sequence —
/// the SINGLE source of truth for the repetition / presence / frequency /
/// LZ / DRY penalty gates + the A4 floor shared by the non-MTP decode path
/// and the MTP bootstrap + verify paths (the root-cause fix for
/// repetition_penalty / dry never reaching MTP-emitted tokens).
///
/// SSOT: the in-tool DRY gate (`dry_multiplier` zeroed inside a tool body)
/// and the grammar LZ gate (`lz_penalty` zeroed when a grammar is active)
/// are computed once here and match the pre-unification `process_seq_logits`
/// literal exactly.
///
/// Position-specific inputs:
///  * `FinalDecode` → the caller passes the effective `temperature`, the
///    per-token `seed` and the base `logit_bias` (`ActiveSeq.logit_bias`,
///    cloned) it computed for this step.
///  * `Verify` → the MTP/DFlash verify bootstrap emission is a penalty-aware
///    greedy ARGMAX, so callers pass `temperature = 0.0`, `seed = None`, and
///    the sequence's own base bias (`a.logit_bias`) — the same bias vec
///    FinalDecode would apply at this position. Passing an empty vec used to
///    suppress the `<tool_call>` opener nudge inside speculative verify and
///    was the root cause of spec-on != spec-off on tool-call workloads.
pub(super) fn penalty_params_for(
    a: &ActiveSeq,
    kind: PositionKind,
    temperature: f32,
    seed: Option<u64>,
    base_logit_bias: Vec<(u32, f32)>,
) -> SamplingParams {
    penalty_params_for_with_floor(
        a,
        kind,
        temperature,
        seed,
        base_logit_bias,
        min_reasoning_floor(),
    )
}

/// The params of a verify or bootstrap position: plain decode's at
/// temperature 0, the request's `logit_bias` included (verify used to drop
/// it, so a biased request picked differently speculating than decoding).
pub(super) fn verify_penalty_params(a: &ActiveSeq) -> SamplingParams {
    penalty_params_for(a, PositionKind::Verify, 0.0, None, a.logit_bias.clone())
}

/// Shared parameter construction with the already-resolved model floor.
/// The production wrapper reads its existing boot-installed value; tests can
/// exercise another model's policy without changing that process-wide value.
pub(super) fn penalty_params_for_with_floor(
    a: &ActiveSeq,
    kind: PositionKind,
    temperature: f32,
    seed: Option<u64>,
    base_logit_bias: Vec<(u32, f32)>,
    floor: u32,
) -> SamplingParams {
    // `Verify` positions are a penalty-aware greedy ARGMAX, so the contract
    // is temperature 0.0, no seed. The base bias is the sequence's own
    // (a.logit_bias — must match FinalDecode at the same position). Pin it so
    // a future caller can't silently pass stochastic params on the
    // speculative path. The A4 floor below is appended for BOTH kinds
    // (intended delta).
    debug_assert!(
        kind != PositionKind::Verify || (temperature == 0.0 && seed.is_none()),
        "Verify positions must pass temperature=0.0, seed=None"
    );
    let in_tool = a.inside_tool_body && !a.inside_thinking;
    let mut logit_bias = base_logit_bias;

    // #192: the `<tool_call>` opener nudge must not act INSIDE a tool body
    // (spurious mid-value re-open — see `strip_in_tool_opener_bias`).
    strip_in_tool_opener_bias(&mut logit_bias, in_tool, a.tool_call_start_token);

    // A4 (2026-05-26) POST_THINK_MIN_REASONING floor — moved here from the
    // inline `process_seq_logits` block (STEP 3). Suppress the `</think>`
    // token until at least MIN_REASONING_TOKENS thinking tokens have been
    // emitted, closing the reasoning-collapse cascade documented in
    // research2_probe_forensics.md (reasoning_content length decays 233→0
    // chars over 14 assistant turns). When the model emits a vanishingly
    // short `<think>` block, the downstream tool emission lacks planning
    // context and drifts to phantom paths / leaked control characters.
    //
    // Bias is -8.0 (firm but not infinite). If `reasoning_budget` is set
    // very small (<16) the request opted out of meaningful thinking and the
    // floor doesn't apply.
    //
    // R3: A4 is appended as a `logit_bias` ENTRY (NOT a pre-penalty direct
    // mask) so the `apply_penalties_and_bias` ordering stays byte-identical
    // on the non-MTP path. INTENDED DELTA: because the builder is now the
    // SSOT for BOTH paths, A4 is ALSO active on the MTP verify path (where
    // it was previously dead — the verify path never ran the inline floor).
    // Floor width is per-model (MODEL.toml `[behavior].min_reasoning_floor_tokens`,
    // installed at boot via `set_min_reasoning_floor`): 16 is the historical
    // constant; 0 disables. A model with card-native brief thinking
    // (reasoning_effort=low closes its think at ~10 tokens) must not have
    // `</think>` suppressed — the turn-ending mass reroutes to
    // <|im_end|>/<|im_start|> and sampled runs EOS inside think (empty
    // body) or simulate new template turns (measured on qwen4_exp,
    // 2026-08-26, via ATLAS_LOGIT_DUMP).
    if floor > 0
        && a.inside_thinking
        && a.thinking_tokens < floor
        && a.thinking_budget.unwrap_or(floor) >= floor
        && let Some(end_tok) = a.think_end_token
    {
        logit_bias.push((end_tok, -8.0f32));
    }

    SamplingParams {
        temperature,
        top_k: a.top_k,
        top_p: a.top_p,
        top_n_sigma: a.top_n_sigma,
        min_p: a.min_p,
        logit_bias,
        // A1: full penalty INSIDE tool body too (stops attractor patterns:
        // mismatched-paren runaway, `lean://` prefix loop, same-tool-call
        // repetition). Matches `process_seq_logits`.
        repetition_penalty: a.repetition_penalty,
        repetition_penalty_window: a.repetition_penalty_window,
        presence_penalty: a.presence_penalty,
        frequency_penalty: a.frequency_penalty,
        lz_penalty: if a.grammar_state.is_some() {
            0.0
        } else {
            a.lz_penalty
        },
        // DRY stays disabled inside the tool body (its short n-gram window
        // fights legitimate JSON structural repetition `","`/`":"`).
        dry_multiplier: if in_tool { 0.0 } else { a.dry_multiplier },
        dry_base: a.dry_base,
        dry_allowed_length: a.dry_allowed_length,
        dry_sequence_breakers: a.dry_sequence_breakers.clone(),
        max_tokens: 0,
        stop_token_ids: Vec::new(),
        seed,
    }
}

/// Re-sample verify tokens from the logits buffer when temperature > 0.
///
/// After `decode_verify_graphed`, the logits buffer still contains valid
/// BF16 logits for each verified position (`[k, vocab_size]`). The CUDA
/// graph bakes in argmax, but when the request has temperature > 0 we need
/// stochastic sampling. This copies the logits to host and samples per
/// position, returning the temperature-sampled tokens.
///
/// Falls back to `argmax_tokens` if the D2H copy fails.
///
/// P1-3 (2026-07-09): SUPERSEDED (still dead code). This standalone helper
/// sampled the RAW verify logits, so a resurrected call here would bypass
/// the grammar bitmask + pipeline masks. Its sampling logic now lives
/// INSIDE the pipeline path (`verify_pipeline_helper::verify_pick_with_pipeline`,
/// step 4a) where it runs over the already-masked-and-penalised logits —
/// the pick is grammar-legal by construction. Kept for reference only.
#[allow(dead_code)]
pub fn verify_resample(model: &dyn Model, argmax_tokens: &[u32], temperature: f32) -> Vec<u32> {
    if temperature == 0.0 {
        return argmax_tokens.to_vec();
    }
    let k = argmax_tokens.len();
    let vocab = model.vocab_size();
    let total_bytes = k * vocab * 2;
    let mut buf = vec![0u8; total_bytes];
    if model
        .copy_logits_to_host(model.logits_buffer_ptr(), &mut buf)
        .is_err()
    {
        return argmax_tokens.to_vec();
    }
    let params = SamplingParams {
        temperature,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 0.0,
        min_p: 0.0,
        logit_bias: Vec::new(),
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty_window: 0,
        lz_penalty: DEFAULT_LZ_PENALTY,
        dry_multiplier: DEFAULT_DRY_MULTIPLIER,
        dry_base: DEFAULT_DRY_BASE,
        dry_allowed_length: DEFAULT_DRY_ALLOWED_LENGTH,
        dry_sequence_breakers: Vec::new(),
        max_tokens: 0,
        stop_token_ids: Vec::new(),
        seed: None,
    };
    (0..k)
        .map(|i| {
            let slice = &buf[i * vocab * 2..(i + 1) * vocab * 2];
            sample_with_params(slice, &params)
        })
        .collect()
}

/// The sampler seed of one output position. Mixing the request seed first keeps
/// nearby seeds (and the choices of one `n > 1` request) on unrelated streams:
/// `seed + position` would give seed 8 the draws of seed 7, one token later.
pub(super) fn step_seed(seed: Option<u64>, position: usize) -> Option<u64> {
    // SplitMix64's finaliser.
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    seed.map(|s| mix(s).wrapping_add(position as u64))
}

/// The request's sampling settings as its first token needs them (penalties
/// have no history yet).
pub struct FirstTokenParams<'a> {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub top_n_sigma: f32,
    /// RESOLVED min_p: the request's value with the MODEL.toml floor applied.
    pub min_p: f32,
    /// Never sampled (`min_tokens_ban::first_token_suppress`).
    pub suppress_ids: &'a [u32],
    pub logit_bias: &'a [(u32, f32)],
    /// `logit_bias` may hold the `<tool_call>` opener nudge of a request with
    /// tools, meant for later positions: its boosts are then left out.
    pub tools_present: bool,
    pub seed: Option<u64>,
    pub top_logprobs: Option<u8>,
}

/// [`sample_first_token`] for a prompt whose prefill just completed; keeps the
/// token's logprobs for the promotion.
pub fn sample_prefill_token(
    model: &dyn Model,
    logits: DevicePtr,
    p: &mut PrefillInProgress,
    levers: &crate::scheduler::logit_processors::SamplingLevers,
) -> Result<u32> {
    let (tok, logprobs) = sample_first_token(
        model,
        logits,
        &FirstTokenParams {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            top_n_sigma: p.top_n_sigma,
            min_p: p.min_p,
            suppress_ids: &crate::scheduler::min_tokens_ban::first_token_suppress(
                &p.eos_tokens,
                p.min_tokens,
            ),
            logit_bias: &p.logit_bias,
            tools_present: p.tools_present,
            seed: p.seed,
            top_logprobs: p.top_logprobs,
        },
        p.grammar_state.as_mut(),
        levers,
    )?;
    p.first_logprobs = logprobs;
    Ok(tok)
}

/// The first token as a stream event, with its logprobs when there are any.
pub fn first_token_event(tok: u32, logprobs: Option<&crate::api::TokenLogprobs>) -> StreamEvent {
    match logprobs {
        Some(lp) => StreamEvent::TokenWithLogprobs(tok, lp.clone()),
        None => StreamEvent::Token(tok),
    }
}

/// Sample the FIRST generated token from the prefill's final logits, outside
/// the per-step decode loop, and its logprobs when the request wants them.
///
/// An active grammar masks the token and then advances past it (`#131`), as
/// the decode loop does for every later one. A strict grammar whose response
/// opens inside `<think>` starts after `</think>`: this token is reasoning
/// (`GrammarState::masks_first_token`).
pub fn sample_first_token(
    model: &dyn Model,
    logits: DevicePtr,
    p: &FirstTokenParams,
    mut grammar_state: Option<&mut GrammarState>,
    levers: &crate::scheduler::logit_processors::SamplingLevers,
) -> Result<(u32, Option<crate::api::TokenLogprobs>)> {
    let masks = grammar_state
        .as_deref()
        .is_some_and(GrammarState::masks_first_token);
    let (tok, logprobs) = pick_first_token(
        model,
        logits,
        p,
        grammar_state.as_deref_mut().filter(|_| masks),
        levers,
    )?;
    if let Some(gs) = grammar_state {
        // A native tool opener ends the reasoning as the grammar's first output
        // token (`GrammarState::opens_output`): the matcher sees it. A tool
        // grammar that refuses a token it masked keeps going; the emit path
        // disengages it on any later desync.
        let feeds = masks || gs.opens_output(tok);
        if feeds && !gs.accept_token(tok) && (gs.is_strict() || !masks) {
            anyhow::bail!(crate::scheduler::emit_step::strict_refusal(tok, 0));
        }
    }
    Ok((tok, logprobs))
}

fn pick_first_token(
    model: &dyn Model,
    logits: DevicePtr,
    p: &FirstTokenParams,
    mut grammar_state: Option<&mut GrammarState>,
    levers: &crate::scheduler::logit_processors::SamplingLevers,
) -> Result<(u32, Option<crate::api::TokenLogprobs>)> {
    let logit_bias: Vec<(u32, f32)> = p
        .logit_bias
        .iter()
        .copied()
        .filter(|&(_, bias)| bias < 0.0 || !p.tools_present)
        .collect();
    // On-GPU greedy pick: with nothing to add to the row, its argmax is the
    // answer whenever the grammar allows it. A union's pending branch is chosen
    // by mass over the full row (`GrammarState::choose_branch`).
    let greedy = p.temperature == 0.0 || levers.force_temp_zero;
    if greedy && p.suppress_ids.is_empty() && logit_bias.is_empty() && p.top_logprobs.is_none() {
        match grammar_state.as_deref_mut() {
            None => return Ok((model.argmax_on_device(logits, 0)?, None)),
            Some(gs) if levers.fast_greedy_grammar && !gs.branch_pending() => {
                let top1 = model.argmax_on_device(logits, 0)?;
                if gs.is_terminated() || {
                    gs.fill_bitmask();
                    gs.is_token_allowed(top1)
                } {
                    return Ok((top1, None));
                }
            }
            Some(_) => {}
        }
    }
    let vocab_size = model.vocab_size();
    // Gemma-4 dense produces FP32 logits (its top-1/top-2 margin sits on a BF16
    // representable boundary); every other path BF16.
    let mut row: Vec<f32> = if model.logits_ptr_is_fp32(logits) {
        let mut buf = vec![0u8; vocab_size * 4];
        model.copy_logits_to_host(logits, &mut buf)?;
        buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else {
        let mut buf = vec![0u8; vocab_size * 2];
        model.copy_logits_to_host(logits, &mut buf)?;
        buf.chunks_exact(2)
            .map(|c| bf16_to_f32(c[0], c[1]))
            .collect()
    };
    // Raw-logits dump for numerics triage (`ATLAS_DUMP_LOGITS_PATH=/dir`):
    // appends this row as flat FP32. The reporting APIs only expose
    // post-softmax values, which cannot tell flat from mis-scaled from stale.
    if let Ok(dir) = std::env::var("ATLAS_DUMP_LOGITS_PATH") {
        use std::io::Write;
        let path = std::path::Path::new(&dir).join("logits_stok.bin");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = f.write_all(&bytes);
        }
    }
    for &id in p.suppress_ids {
        if let Some(v) = row.get_mut(id as usize) {
            *v = f32::NEG_INFINITY;
        }
    }
    if let Some(gs) = grammar_state {
        gs.fill_bitmask();
        gs.choose_branch(&row);
        gs.apply_bitmask_to_logits(&mut row);
    }
    let mut params = SamplingParams {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        top_n_sigma: p.top_n_sigma,
        min_p: effective_min_p(p.min_p, levers),
        logit_bias,
        seed: step_seed(p.seed, 0),
        ..SamplingParams::greedy(0)
    };
    // Into the row itself, so that the logprobs include it.
    apply_penalties_and_bias(&mut row, &params, &[]);
    params.logit_bias.clear();
    let tok = if greedy {
        // First-wins on exact ties, like the GPU argmax and every verify pick.
        spark_runtime::sampler::argmax_first_wins_f32(&row)
    } else {
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        sample_with_params(&bytes, &params)
    };
    let logprobs = p
        .top_logprobs
        .map(|k| extract_logprobs_from_f32(&row, tok, k as usize));
    Ok((tok, logprobs))
}

#[cfg(test)]
mod penalty_scope_tests {
    //! #192: the per-tool-call-segment penalty history scope and the in-tool
    //! opener-bias strip — the two levers that stop Atlas's own sampling
    //! machinery from garbling the SECOND parallel tool call (live 2026-07-02,
    //! hermes on Qwen3.6-27B-NVFP4: call 2 scaffold flipped to space-prefixed
    //! BPE variants `Berlin </ parameter >` + a spurious mid-value
    //! `<tool_call>` re-open; the third call was penalty-suppressed outright).
    use super::{penalty_history_scope, strip_in_tool_opener_bias};

    const CLOSE: u32 = 248059; // </tool_call>

    #[test]
    fn scope_without_completed_call_is_full_history() {
        let toks = vec![1, 2, 3, 4];
        assert_eq!(penalty_history_scope(&toks, Some(CLOSE)), &toks[..]);
        // No configured end token (legacy/none) — also full history.
        assert_eq!(penalty_history_scope(&toks, None), &toks[..]);
    }

    #[test]
    fn scope_cuts_after_last_completed_call() {
        //             call 1                 sep  call 2 (open)
        let toks = vec![10, 11, 12, CLOSE, 198, 20, 21];
        assert_eq!(penalty_history_scope(&toks, Some(CLOSE)), &[198, 20, 21]);
        // Two completed calls — only the segment after the LAST close counts.
        let toks = vec![10, CLOSE, 198, 20, CLOSE, 30];
        assert_eq!(penalty_history_scope(&toks, Some(CLOSE)), &[30]);
        // Close is the final token — the next position starts a fresh segment.
        let toks = vec![10, 11, CLOSE];
        assert_eq!(penalty_history_scope(&toks, Some(CLOSE)), &[] as &[u32]);
    }

    /// The live failure mechanism, demonstrated at the sampler level: the
    /// repetition penalty divides PER OCCURRENCE, so a structural token used
    /// k times across previous calls is at 1/1.1^k by the next call — enough
    /// to lose to an unpenalized space-prefixed variant. The scoped history
    /// restores the first-call landscape.
    #[test]
    fn scoped_history_prevents_cross_call_penalty_compounding() {
        use crate::scheduler::{SamplingParams, apply_penalties_and_bias};
        const NL: u32 = 198; // '\n' — exact scaffold token
        const NL_VARIANT: u32 = 695; // ' \n' — space-prefixed BPE variant

        let params = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            top_n_sigma: 0.0,
            min_p: 0.0,
            logit_bias: Vec::new(),
            // MODEL.toml [sampling.tools] default for Qwen3.6-27B.
            repetition_penalty: 1.1,
            repetition_penalty_window: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            lz_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_sequence_breakers: Vec::new(),
            max_tokens: 0,
            stop_token_ids: Vec::new(),
            seed: None,
        };

        // Call 1 used '\n' six times; the variant never appeared. The model
        // slightly prefers the exact token (as at T=0 on the real scaffold).
        let full_history: Vec<u32> = vec![NL; 6]
            .into_iter()
            .chain([10, 11, CLOSE, NL]) // close + separator newline
            .collect();

        let mut logits = vec![0.0f32; 1000];
        logits[NL as usize] = 10.0;
        logits[NL_VARIANT as usize] = 8.5;
        apply_penalties_and_bias(&mut logits, &params, &full_history);
        assert!(
            logits[NL_VARIANT as usize] > logits[NL as usize],
            "unscoped: 1.1^7 compounding must flip the scaffold token (the bug): {} vs {}",
            logits[NL as usize],
            logits[NL_VARIANT as usize],
        );

        let mut logits = vec![0.0f32; 1000];
        logits[NL as usize] = 10.0;
        logits[NL_VARIANT as usize] = 8.5;
        let scoped = penalty_history_scope(&full_history, Some(CLOSE));
        assert_eq!(scoped, &[NL], "segment = separator newline only");
        apply_penalties_and_bias(&mut logits, &params, scoped);
        assert!(
            logits[NL as usize] > logits[NL_VARIANT as usize],
            "scoped: one occurrence must NOT flip the scaffold token: {} vs {}",
            logits[NL as usize],
            logits[NL_VARIANT as usize],
        );
    }

    #[test]
    fn opener_bias_stripped_only_inside_tool_body() {
        const OPEN: u32 = 248058; // <tool_call>
        // Inside a body: the +3.0 nudge goes, negative anti-repeat stays,
        // unrelated entries stay.
        let mut bias = vec![(OPEN, 3.0f32), (42, -8.0f32)];
        strip_in_tool_opener_bias(&mut bias, true, Some(OPEN));
        assert_eq!(bias, vec![(42, -8.0f32)]);

        let mut bias = vec![(OPEN, -5.0f32)];
        strip_in_tool_opener_bias(&mut bias, true, Some(OPEN));
        assert_eq!(bias, vec![(OPEN, -5.0f32)], "anti-repeat bias survives");

        // Outside a body: untouched.
        let mut bias = vec![(OPEN, 3.0f32)];
        strip_in_tool_opener_bias(&mut bias, false, Some(OPEN));
        assert_eq!(bias, vec![(OPEN, 3.0f32)]);

        // No opener token configured: untouched.
        let mut bias = vec![(OPEN, 3.0f32)];
        strip_in_tool_opener_bias(&mut bias, true, None);
        assert_eq!(bias, vec![(OPEN, 3.0f32)]);
    }
}
