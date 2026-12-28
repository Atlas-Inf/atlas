// SPDX-License-Identifier: AGPL-3.0-only

use spark_model::traits::SequenceState;

/// Usage at promotion after successful prefill. DeepSeek V4.1 can resume a
/// whole prompt from its exact leaf (hidden + aux, agreed across ranks).
/// That path deliberately owns no radix blocks, so cached_prefix_tokens must
/// stay zero for KV accounting. A partial checkpoint alone proves no full hit.
pub(super) fn cached_tokens(seq: &SequenceState) -> u32 {
    if seq.cached_prefix_tokens == 0
        && seq.prefix_lookup_applied
        && seq.prefix_lookup_skip
        && seq.marconi_exact_snap.is_some()
        && seq.marconi_skip_to == seq.prompt_len
        && seq.collect_prompt_logprobs.is_none()
    {
        seq.prompt_len as u32
    } else {
        seq.cached_prefix_tokens as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_leaf() -> SequenceState {
        let mut seq = SequenceState::host_only(0);
        seq.prompt_len = 22155;
        seq.prefix_lookup_applied = true;
        seq.prefix_lookup_skip = true;
        seq.marconi_exact_snap = Some(0);
        seq.marconi_skip_to = seq.prompt_len;
        seq
    }

    #[test]
    fn unaligned_exact_leaf_counts_all_tokens_without_claiming_radix_blocks() {
        let seq = exact_leaf();
        assert_eq!(cached_tokens(&seq), 22155);
        assert_eq!(seq.cached_prefix_tokens, 0);
        assert_eq!(seq.cached_prefix_blocks, 0);
        assert!(seq.prefix_ref_tokens.is_empty());
    }

    #[test]
    fn cold_partial_and_recomputed_prompts_do_not_claim_full_reuse() {
        let mut seq = SequenceState::host_only(0);
        seq.prompt_len = 22155;
        assert_eq!(cached_tokens(&seq), 0);
        seq.cached_prefix_tokens = 19344;
        assert_eq!(cached_tokens(&seq), 19344);

        let mut seq = exact_leaf();
        seq.marconi_skip_to = 19344;
        assert_eq!(cached_tokens(&seq), 0);
        seq.marconi_skip_to = seq.prompt_len;
        seq.marconi_exact_snap = None;
        assert_eq!(cached_tokens(&seq), 0);

        let mut seq = exact_leaf();
        seq.collect_prompt_logprobs = Some(0);
        assert_eq!(cached_tokens(&seq), 0);
        seq.collect_prompt_logprobs = None;
        seq.prefix_lookup_skip = false;
        assert_eq!(cached_tokens(&seq), 0);
    }
}
