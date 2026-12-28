// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 2b: compute the effective processing range within this chunk
//! after Marconi/prefix-cache skip. May early-return when the entire
//! chunk is covered by cache and is_last_chunk == false.

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::super::super::types::TransformerModel;
use crate::layers::ops;
use crate::traits::{Model, SequenceState};

pub(in crate::model) enum ProcRange {
    /// Process this many tokens; phase 3+ run normally.
    Compute {
        proc_start: usize,
        proc_count: usize,
        effective_seq_len_start: usize,
    },
    /// Whole chunk cached and not last — caller returns immediately.
    EarlyReturn(DevicePtr),
}

impl TransformerModel {
    pub(in crate::model) fn prefill_b_proc_range(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        kv_write_start: usize,
        marconi_skip: bool,
        hidden_dst: DevicePtr,
        stream: u64,
    ) -> Result<ProcRange> {
        let h = self.config.hidden_size;
        // DEFECT 1 fix: re-embed into the caller-provided per-stream hidden slot
        // (the proc_off slot in the kernel-batched path), NOT the offset-0 base
        // buffer. Single-stream / per-stream-fallback callers pass the base
        // (`buffers.hidden_states()`) ⇒ byte-identical.
        let hidden = hidden_dst;

        // Stale-V prefix-cache fix: track the contiguous prefix (from token 0)
        // whose paged K/V is guaranteed fully written for this sequence.
        //   • At chunk 0 the reused prefix-cache match (`kv_write_start` tokens
        //     when `marconi_skip`) is the only pre-validated KV; reset the
        //     accumulator to it (0 on a cold prefill).
        //   • Each chunk that runs the real prefill path writes KV for
        //     `[effective_seq_len_start, effective_seq_len_start + proc_count)`,
        //     extending the contiguous valid prefix to its end.
        //   • The `proc_count == 1` last-chunk decode shortcut writes only the
        //     single re-embedded last token and therefore does NOT extend the
        //     contiguous valid prefix past `kv_write_start` — any trailing
        //     complete blocks it "treats as cached" but never wrote must not be
        //     inserted into the prefix cache (handled by the insert-side cap in
        //     `finalize_last`/`save_checkpoint`).
        if chunk_start == 0 {
            seq.kv_valid_tokens = if marconi_skip { kv_write_start } else { 0 };
        }

        if marconi_skip && kv_write_start > chunk_start {
            // Skip cached tokens within this chunk
            let skip_in_chunk = (kv_write_start - chunk_start).min(chunk_len);
            if skip_in_chunk >= chunk_len {
                // Entire chunk is cached — skip computation, just update state.
                // Don't add tokens here; the normal path at step 5 handles it.
                seq.seq_len = chunk_start + chunk_len;
                if is_last_chunk {
                    // Need to process at least the last token for logits.
                    // Re-embed just the last token into hidden[0].
                    let last_tok = tokens[chunk_start + chunk_len - 1];
                    // SAFETY: 4 == `size_of::<u32>()` bytes over the single,
                    // fully initialised `last_tok` local on the line above (an
                    // in-bounds copy out of `tokens`).
                    let last_tok_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(&last_tok as *const u32 as *const u8, 4)
                    };
                    let token_id_dev = self.buffers.scratch();
                    self.gpu
                        .copy_h2d_async(last_tok_bytes, token_id_dev, stream)?;
                    if self.has_ngram_embedding() {
                        let last = chunk_start + chunk_len;
                        let cs = last.saturating_sub(self.ngram_lookbehind() + 1);
                        self.embed_tokens_fused(&tokens[cs..last], 1, hidden, stream)?;
                    } else {
                        ops::batched_embed(
                            self.gpu.as_ref(),
                            self.batched_embed_kernel,
                            token_id_dev,
                            self.embed_tokens.weight,
                            hidden,
                            1,
                            h as u32,
                            stream,
                        )?;
                    }
                    self.scale_embeddings(hidden, 1usize, stream)?;
                    let last = chunk_start + chunk_len - 1;
                    self.splice_vision_rows(seq, tokens, last, 1, hidden, stream)?;
                    Ok(ProcRange::Compute {
                        proc_start: chunk_start + chunk_len - 1,
                        proc_count: 1,
                        effective_seq_len_start: chunk_start + chunk_len - 1,
                    })
                } else {
                    Ok(ProcRange::EarlyReturn(DevicePtr::NULL))
                }
            } else {
                // Re-embed only uncached portion
                let uncached_start = chunk_start + skip_in_chunk;
                let uncached_count = chunk_len - skip_in_chunk;
                let uncached_tokens = &tokens[uncached_start..uncached_start + uncached_count];
                // SAFETY: `uncached_tokens` is sliced on the line above with an
                // END bound of `uncached_start + uncached_count`, so its length
                // IS `uncached_count` (an out-of-range range panics in that
                // slice index first) and the byte length is
                // `uncached_tokens.len() * size_of::<u32>()` over a live `&[u32]`.
                let token_ids_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        uncached_tokens.as_ptr() as *const u8,
                        uncached_count * 4,
                    )
                };
                let token_ids_dev = self.buffers.scratch();
                self.gpu
                    .copy_h2d_async(token_ids_bytes, token_ids_dev, stream)?;
                if self.has_ngram_embedding() {
                    let cs = uncached_start.saturating_sub(self.ngram_lookbehind());
                    self.embed_tokens_fused(
                        &tokens[cs..uncached_start + uncached_count],
                        uncached_count,
                        hidden,
                        stream,
                    )?;
                } else {
                    ops::batched_embed(
                        self.gpu.as_ref(),
                        self.batched_embed_kernel,
                        token_ids_dev,
                        self.embed_tokens.weight,
                        hidden,
                        uncached_count as u32,
                        h as u32,
                        stream,
                    )?;
                }
                self.scale_embeddings(hidden, uncached_count, stream)?;
                // The re-embed starts mid-prompt: a vision prompt served
                // from the cache still needs its uncached placeholders
                // overlaid, or they reach the model as raw token embeddings.
                self.splice_vision_rows(
                    seq,
                    tokens,
                    uncached_start,
                    uncached_count,
                    hidden,
                    stream,
                )?;
                // Real prefill path: KV written for [uncached_start, end).
                seq.kv_valid_tokens = seq.kv_valid_tokens.max(uncached_start + uncached_count);
                Ok(ProcRange::Compute {
                    proc_start: uncached_start,
                    proc_count: uncached_count,
                    effective_seq_len_start: uncached_start,
                })
            }
        } else {
            // Full-chunk prefill path: KV written for [chunk_start, end).
            seq.kv_valid_tokens = seq.kv_valid_tokens.max(chunk_start + chunk_len);
            Ok(ProcRange::Compute {
                proc_start: chunk_start,
                proc_count: chunk_len,
                effective_seq_len_start: chunk_start,
            })
        }
    }

    /// Resolve the fast-skip end for an `EarlyReturn` cached chunk on this model.
    pub(super) fn prefill_fast_skip_end(
        &self,
        seq: &SequenceState,
        chunk_end: usize,
        kv_write_start: usize,
        total: usize,
        bs: usize,
    ) -> usize {
        let eligible = self.prefill_grid() == 0
            && seq.collect_prompt_logprobs.is_none()
            && seq.hss_window_start() == 0
            && seq.vision.items.is_empty()
            && seq.vision.grids.is_empty();
        fast_skip_end(
            chunk_end,
            kv_write_start,
            total,
            seq.block_table.len() * bs,
            seq.pc_branch_at,
            bs,
            self.prefill_row_multiple(),
            eligible,
        )
    }
}

/// Fast-forward target for an `EarlyReturn` cached chunk: jumps straight to
/// the aligned prefix-cache skip boundary (`< total`, `<= adopted_tokens`,
/// `<= branch_at`) so long Marconi hits skip dummy no-op chunks in one step
/// across all ranks identically.
#[allow(clippy::too_many_arguments)]
pub(super) fn fast_skip_end(
    chunk_end: usize,
    kv_write_start: usize,
    total: usize,
    adopted_tokens: usize,
    branch_at: Option<usize>,
    bs: usize,
    row_multiple: usize,
    eligible: bool,
) -> usize {
    if !eligible || kv_write_start <= chunk_end || total <= 1 {
        return chunk_end;
    }
    let mut end = kv_write_start
        .min(total.saturating_sub(1))
        .min(adopted_tokens);
    if let Some(at) = branch_at.filter(|&a| a > chunk_end) {
        end = end.min(at);
    }
    let bs = bs.max(1);
    let rm = row_multiple.max(1);
    let (mut a, mut b) = (bs, rm);
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    let align = (bs / a).saturating_mul(rm).max(1);
    if align > 1 {
        end = (end / align) * align;
    }
    end.max(chunk_end)
}

#[cfg(test)]
mod tests {
    use super::fast_skip_end;

    #[test]
    fn fast_skip_jumps_past_dummy_cached_chunks() {
        // 667,424-token prompt hitting Marconi checkpoint at 665,664 (chunk 0 = 10,240).
        assert_eq!(
            fast_skip_end(10_240, 665_664, 667_424, 665_664, None, 16, 1, true),
            665_664
        );
        // Exact full-prompt match stays strictly < total, aligned down to block size.
        assert_eq!(
            fast_skip_end(10_240, 32_768, 32_768, 32_768, None, 16, 1, true),
            32_752
        );
        // Planned branch checkpoint ahead of chunk_end caps the jump.
        assert_eq!(
            fast_skip_end(10_240, 40_960, 45_000, 40_960, Some(24_576), 16, 1, true),
            24_576
        );
        // Adopted KV blocks and eligibility gate bound the jump cleanly.
        assert_eq!(
            fast_skip_end(10_240, 40_960, 45_000, 32_768, None, 16, 1, true),
            32_768
        );
        assert_eq!(
            fast_skip_end(10_240, 665_664, 667_424, 665_664, None, 16, 1, false),
            10_240
        );
    }
}
