// SPDX-License-Identifier: AGPL-3.0-only

//! Initial issued chunk budget, separate from the larger allocation envelope.

pub(super) fn initial_chunk_budget(
    configured: usize,
    arena: usize,
    idle: bool,
    glm_c4_sparse: bool,
) -> usize {
    // Decode-row allocation headroom is not part of the qualified sparse
    // prefill budget. Keep issued geometry independent of idle/busy admission.
    if glm_c4_sparse {
        return configured.min(arena);
    }
    if idle { arena } else { configured }
}

/// Apply `ATLAS_DECODE_SHARE_MAX_CHUNK` to chunk 1 when another sequence is
/// actively decoding and this prompt carries no image pixels (vision prompts
/// require their pad runs to fit inside one chunk).
pub(super) fn capped_initial_chunk_budget(
    configured: usize,
    arena: usize,
    idle: bool,
    glm_c4_sparse: bool,
    cap_for_active_decoders: bool,
) -> usize {
    capped_initial_chunk_budget_for(
        configured,
        arena,
        idle,
        glm_c4_sparse,
        cap_for_active_decoders,
        usize::MAX,
    )
}

pub(super) fn capped_initial_chunk_budget_for(
    configured: usize,
    arena: usize,
    idle: bool,
    glm_c4_sparse: bool,
    cap_for_active_decoders: bool,
    prompt_len: usize,
) -> usize {
    let base = initial_chunk_budget(configured, arena, idle, glm_c4_sparse);
    match super::super::phase_continue_prefills::decode_share::max_chunk_while_decoding_for(
        cap_for_active_decoders,
        prompt_len,
    ) {
        Some(cap) => base.min(cap),
        None => base,
    }
}

#[cfg(test)]
mod tests {
    use super::{capped_initial_chunk_budget, initial_chunk_budget};

    #[test]
    fn capped_budget_matches_base_when_env_unset_or_no_active_decoders() {
        assert_eq!(
            capped_initial_chunk_budget(16384, 16384, true, false, false),
            16384
        );
        assert_eq!(
            capped_initial_chunk_budget(16384, 16384, false, false, true),
            16384
        );
    }

    #[test]
    fn sparse_glm_idle_and_busy_respect_configured_budget() {
        for (configured, arena) in [(1024, 1028), (256, 260), (4, 8), (1, 5)] {
            for idle in [false, true] {
                assert_eq!(
                    initial_chunk_budget(configured, arena, idle, true),
                    configured,
                    "selected issued chunk must not borrow decode capacity: configured={configured}, arena={arena}, idle={idle}",
                );
            }
        }
        for idle in [false, true] {
            assert_eq!(initial_chunk_budget(1024, 512, idle, true), 512);
        }
    }

    #[test]
    fn ordinary_or_sparse_off_preserves_existing_solo_expansion() {
        for (configured, arena) in [(1024, 1028), (256, 260), (4, 8), (1, 5)] {
            assert_eq!(initial_chunk_budget(configured, arena, true, false), arena);
            assert_eq!(
                initial_chunk_budget(configured, arena, false, false),
                configured
            );
        }
    }
}
