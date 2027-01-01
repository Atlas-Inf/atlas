// SPDX-License-Identifier: AGPL-3.0-only

//! One chunk of a loading prompt, the same whether the prompt loads alone,
//! beside others or beside running requests: its reply must not depend on
//! what else the server is doing.

use spark_model::traits::Model;

use super::super::types::PrefillInProgress;

/// The next chunk of `p`, at most `cap` tokens: `(tokens, is_last)`.
pub(super) fn chunk_of(model: &dyn Model, p: &PrefillInProgress, cap: usize) -> (usize, bool) {
    let total = p.prompt_tokens.len();
    let remaining = total - p.chunk_offset;
    // MLA correctness gate: Atlas has no `prefill_attention_paged_mla_*`
    // kernel; the existing MLA prefill at qwen3_attention/prefill.rs:1723
    // only attends over the current chunk's K/V, so multi-chunk prefill
    // silently corrupts attention output. Force single-chunk until a
    // paged-MLA prefill kernel lands. Hurts cold TTFT on long MLA
    // prompts but preserves correctness. Ling and GLM-5 read earlier chunks
    // and chunk normally.
    let mut len = if model.is_mla() && !model.supports_chunked_mla() {
        remaining
    } else {
        remaining.min(cap)
    };
    // Land a chunk boundary on `ssm_tail_boundary` so the SSM snapshot saved
    // there is exactly what the NEXT turn's block-floored `matched_tokens`
    // looks up — otherwise the warm restore falls back to the coarse
    // --ssm-checkpoint-interval grid and replays ~254 SSM tokens per turn.
    // Suppressed when mid-chunk capture is ON (it captures in-pass, no clamp
    // needed) and when the abandoned ATLAS_SSM_TAIL_CKPT is OFF (default).
    if spark_runtime::ssm_tail_ckpt_enabled()
        && !spark_runtime::ssm_tail_midchunk_enabled()
        && let Some(bs) = model.kv_block_size()
        && let Some(tb) = spark_runtime::ssm_tail_boundary(total, bs)
        && p.chunk_offset < tb
        && p.chunk_offset + len > tb
    {
        len = tb - p.chunk_offset;
    }
    super::super::next_chunk(model, p.chunk_offset, total, len)
}

/// `p`'s chunk of `len` tokens ran on `stream`: move past it, and normalize
/// the SSM states it left to prevent state drift (R11 fix 4: except chunks
/// wholly below a restored anchor).
pub(super) fn end_chunk(model: &dyn Model, p: &mut PrefillInProgress, len: usize, stream: u64) {
    p.chunk_offset += len;
    if model.normalize_after_chunk(&p.seq, p.chunk_offset)
        && let Err(e) = super::super::prefill_normalization::continuation(model, &p.seq, stream)
    {
        tracing::warn!("SSM state normalization failed: {e:#}");
    }
}
