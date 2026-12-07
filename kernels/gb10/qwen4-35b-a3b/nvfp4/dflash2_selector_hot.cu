// SPDX-License-Identifier: AGPL-3.0-only
//
// Hot-vocab DFlash2 confidence candidate selector for Qwen4-35B-A3B
// (`ATLAS_DFLASH_HOT_VOCAB=<N>`): scans only the N hot logits rows
// (`[0..hot_split)` U `[full_vocab - tail..full_vocab)`), maps each column
// back to its exact full-vocab token ID in Step 1, and walks the full
// 248,077-row bilinear codebooks identically to `dflash2_selector_conf`.
#define DF2_SEL_CONF 1
#define DF2_SEL_HOT_VOCAB 1
#define dflash2_candidate_selector dflash2_candidate_selector_hot_conf
#define dflash2_candidate_selector_batched_conf dflash2_candidate_selector_batched_hot_conf
#define dflash2_selector_topk dflash2_selector_topk_hot_unused
#define dflash2_selector_walk dflash2_selector_walk_hot_unused
#define dflash2_selector_walk_ranks dflash2_selector_walk_ranks_hot_unused
#include "../../common/dflash2_candidate_selector.cu"
