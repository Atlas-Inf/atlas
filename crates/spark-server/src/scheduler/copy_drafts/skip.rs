// SPDX-License-Identifier: AGPL-3.0-only

//! Drafter-skipping copies (`ATLAS_DFLASH_COPY_SKIP_PROPOSE=1`): a
//! prompt-lookup copy fills the verify width instead of running the
//! drafter, on the rounds where one exists.

use std::sync::OnceLock;

use spark_model::speculative::draft_tree::DraftTree;
use spark_model::traits::Model;

use super::super::ActiveSeq;
use super::{Context, Index, Settings, copy_after_ext, copy_for, settings};

/// DeepSeek-V4.1 adaptive wide copy-draft knobs (`ATLAS_DSV41_COPY_DRAFTS=0`
/// disables; on by default when the model supports >= 32 verified drafts).
struct Dsv41Copy {
    enabled: bool,
    start: usize,
    settings: Settings,
}

fn dsv41_settings() -> &'static Dsv41Copy {
    static S: OnceLock<Dsv41Copy> = OnceLock::new();
    S.get_or_init(|| {
        let enabled = std::env::var("ATLAS_DSV41_COPY_DRAFTS").as_deref() != Ok("0");
        let num = |name: &str, default: usize, ok: &dyn Fn(usize) -> bool| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .filter(|&v| ok(v))
                .unwrap_or(default)
        };
        let match_len = num("ATLAS_DSV41_COPY_MATCH", 12, &|v| (2..=64).contains(&v));
        let max = num("ATLAS_DSV41_COPY_MAX", 127, &|v| (1..=127).contains(&v));
        let start = num("ATLAS_DSV41_COPY_START", 7, &|v| (1..=max).contains(&v));
        let reply_match = num("ATLAS_DSV41_COPY_REPLY_MATCH", 20, &|v| {
            v == 0 || (v > match_len && v <= 64)
        });
        let miss_max = num("ATLAS_DSV41_COPY_MISS_MAX", 8, &|v| v <= max);
        Dsv41Copy {
            enabled,
            start,
            settings: Settings {
                match_len,
                max,
                reply_match,
                miss_max,
            },
        }
    })
}

/// Propose an adaptive wide prompt/reply copy (`64 -> 127` drafts) on
/// DeepSeek-V4.1 in place of running DSpark. Returns `true` when copy drafts
/// were installed, skipping DSpark for the round.
pub(crate) fn propose_dsv41(model: &dyn Model, a: &mut ActiveSeq) -> bool {
    propose_dsv41_capped(model, a, usize::MAX)
}

/// Like [`propose_dsv41`], capped at `max_k` drafts (used on `C=2..8` batches
/// so verified prompt/reply copies ride inside the step's ladder width without
/// bloating `r_total`, marked with `COPY_CONF` so DeadRows keeps them live).
pub(crate) fn propose_dsv41_capped(model: &dyn Model, a: &mut ActiveSeq, max_k: usize) -> bool {
    let Some(cap) = model.verify_max_drafts().filter(|&m| m >= 32) else {
        return false;
    };
    let cfg = dsv41_settings();
    if !cfg.enabled
        || max_k == 0
        || a.grammar_state.is_some()
        || a.seq.tokens.len() < cfg.settings.match_len
    {
        return false;
    }
    let cap = cap.min(cfg.settings.max).min(max_k);
    let copy_st = &a.spec_adapt.copy;
    let streak = copy_st.streak.min(3);
    // On a file rewrite, a 1-word edit in the middle of a 64/127-token copy still
    // accepts 32+ tokens (`last_accepted * 2 >= last_drafted`). Keep ramping up to
    // `cap` (`64 -> 127`) instead of collapsing back to `miss_max` or stalling at 64.
    let partial_hit = copy_st.last_drafted >= 32
        && copy_st.last_accepted.saturating_mul(2) >= copy_st.last_drafted;
    let k = if copy_st.missed && !partial_hit {
        cfg.settings.miss_max.min(cap).max(1)
    } else if partial_hit {
        cfg.start
            .max(copy_st.last_drafted)
            .saturating_mul(2)
            .min(cap)
    } else {
        let ramp = [cfg.start, 23, 63, 127][streak as usize];
        ramp.max(cfg.start).min(cap)
    };
    let mut s = cfg.settings;
    if partial_hit {
        s.miss_max = 0;
    }
    match copy_for(a, &s, k) {
        Some((copy, copy_conf)) if !copy.is_empty() => {
            a.pending_draft_conf = vec![copy_conf; copy.len()];
            a.pending_drafts = copy;
            true
        }
        _ => false,
    }
}

/// DeepSeek-V4.1 hybrid copy-grafting settings (`ATLAS_DSV41_COPY_GRAFT=0`
/// disables; enabled by default alongside DSpark).
struct Dsv41Graft {
    enabled: bool,
    tail_prompt_match: usize,
    tail_reply_match: usize,
    tail_max_extra: usize,
    tree_prompt_match: usize,
    tree_reply_match: usize,
    tree_max_branch: usize,
}

fn dsv41_graft_settings() -> &'static Dsv41Graft {
    static S: OnceLock<Dsv41Graft> = OnceLock::new();
    S.get_or_init(|| {
        let enabled = std::env::var("ATLAS_DSV41_COPY_GRAFT").as_deref() != Ok("0");
        let num = |name: &str, default: usize, ok: &dyn Fn(usize) -> bool| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .filter(|&v| ok(v))
                .unwrap_or(default)
        };
        Dsv41Graft {
            enabled,
            tail_prompt_match: num("ATLAS_DSV41_GRAFT_TAIL_MATCH", 5, &|v| (4..=32).contains(&v)),
            tail_reply_match: num("ATLAS_DSV41_GRAFT_TAIL_REPLY_MATCH", 6, &|v| {
                (4..=32).contains(&v)
            }),
            tail_max_extra: num("ATLAS_DSV41_GRAFT_TAIL_MAX", 8, &|v| (1..=14).contains(&v)),
            tree_prompt_match: num("ATLAS_DSV41_GRAFT_TREE_MATCH", 4, &|v| (4..=32).contains(&v)),
            tree_reply_match: num("ATLAS_DSV41_GRAFT_TREE_REPLY_MATCH", 5, &|v| {
                (4..=32).contains(&v)
            }),
            tree_max_branch: num("ATLAS_DSV41_GRAFT_TREE_MAX", 4, &|v| (1..=8).contains(&v)),
        }
    })
}

/// Zero-downside CPU tail-grafting onto DSpark's linear draft chain:
/// looks up the suffix of `[committed..., drafts...]` in the committed history
/// (`prompt >= 5`, `reply >= 6`) and appends up to `min(cap - drafts.len(), 8)`
/// continuation tokens (`< 1 us` CPU, preserves DSpark's entire prefix intact).
pub(crate) fn graft_tail_dsv41(
    model: &dyn Model,
    a: &mut ActiveSeq,
    drafts: &mut Vec<u32>,
    cap: usize,
) -> usize {
    if model.verify_max_drafts().is_none_or(|m| m < 32) {
        return 0;
    }
    let cfg = dsv41_graft_settings();
    let cap = cap.min(15);
    if !cfg.enabled || a.grammar_state.is_some() || drafts.is_empty() || drafts.len() >= cap {
        return 0;
    }
    let room = (cap - drafts.len()).min(cfg.tail_max_extra);
    let ctx = Context {
        history: &a.seq.tokens,
        pending: a.last_token,
    };
    let prompt = ctx.len().saturating_sub(a.output_tokens.len());
    let state = &mut a.spec_adapt.copy;
    let index = state.graft_index.get_or_insert_with(|| Index::new(4, prompt));
    let Some(at) = index.find_ext(ctx, drafts, room, cfg.tail_prompt_match, cfg.tail_reply_match)
    else {
        return 0;
    };
    let ext = copy_after_ext(ctx, drafts, at, room);
    let vocab = model.vocab_size() as u32;
    let valid: Vec<u32> = ext.into_iter().take_while(|&t| t < vocab).collect();
    if valid.is_empty() {
        return 0;
    }
    let added = valid.len();
    drafts.extend_from_slice(&valid);
    state.graft_tail_rounds += 1;
    state.graft_tail_tokens += added as u64;
    added
}

/// Insert a copy continuation `copy` into a pre-order [`DraftTree`] starting at
/// root `0`, walking any matching prefix and splicing the non-overlapping suffix
/// right at the end of the divergence node's subtree so DFS pre-order and
/// distinct-sibling invariants remain 100% intact.
pub(crate) fn graft_branch_into_tree(
    tree: &mut DraftTree,
    copy: &[u32],
    max_rows: usize,
) -> usize {
    if copy.is_empty() || tree.rows() == 0 || tree.rows() >= max_rows {
        return 0;
    }
    let mut cur = 0usize;
    let mut matched = 0usize;
    while matched < copy.len() {
        let want = copy[matched];
        if let Some(child) =
            (cur + 1..tree.rows()).find(|&r| tree.parent[r] == cur as i32 && tree.tokens[r] == want)
        {
            cur = child;
            matched += 1;
        } else {
            break;
        }
    }
    let rem = &copy[matched..];
    if rem.is_empty() {
        return 0;
    }
    let room = max_rows.saturating_sub(tree.rows());
    let add = rem.len().min(room);
    if add == 0 {
        return 0;
    }
    // End of `cur`'s contiguous DFS subtree: first row > cur with depth <= depth[cur].
    let cur_depth = tree.depth[cur];
    let ins = ((cur + 1)..tree.rows())
        .find(|&r| tree.depth[r] <= cur_depth)
        .unwrap_or(tree.rows());
    // Shift existing parents that point to rows >= ins.
    for p in &mut tree.parent[ins..] {
        if *p >= ins as i32 {
            *p += add as i32;
        }
    }
    let mut new_toks = Vec::with_capacity(add);
    let mut new_pars = Vec::with_capacity(add);
    let mut new_deps = Vec::with_capacity(add);
    for (j, &tok) in rem[..add].iter().enumerate() {
        new_toks.push(tok);
        new_pars.push(if j == 0 {
            cur as i32
        } else {
            (ins + j - 1) as i32
        });
        new_deps.push(cur_depth.saturating_add((j + 1) as u8));
    }
    tree.tokens.splice(ins..ins, new_toks);
    tree.parent.splice(ins..ins, new_pars);
    tree.depth.splice(ins..ins, new_deps);
    debug_assert!(tree.validate().is_ok());
    add
}

/// Graft a copy branch (`prompt >= 4`, `reply >= 5`, up to 4 nodes) into an
/// existing branching `DraftTree` whenever spare rows remain (`< max_rows`).
pub(crate) fn graft_tree_dsv41(
    model: &dyn Model,
    a: &mut ActiveSeq,
    tree: &mut DraftTree,
    max_rows: usize,
) -> usize {
    if model.verify_max_drafts().is_none_or(|m| m < 32) {
        return 0;
    }
    let cfg = dsv41_graft_settings();
    // Stay inside the M<=8 L3 half-tile when grafting into a compact prose tree
    // so zero-cost copy branches never trigger the M=8 -> M=9+ verify cliff.
    let tile_cap = if tree.rows() <= 8 {
        8
    } else {
        spark_model::speculative::draft_tree::MAX_ROWS
    };
    let max_rows = max_rows.min(tile_cap);
    if !cfg.enabled || a.grammar_state.is_some() || tree.rows() >= max_rows {
        return 0;
    }
    let want = (max_rows - tree.rows()).min(cfg.tree_max_branch);
    let ctx = Context {
        history: &a.seq.tokens,
        pending: a.last_token,
    };
    let prompt = ctx.len().saturating_sub(a.output_tokens.len());
    let state = &mut a.spec_adapt.copy;
    let index = state.graft_index.get_or_insert_with(|| Index::new(4, prompt));
    let Some(at) = index.find_ext(ctx, &[], want, cfg.tree_prompt_match, cfg.tree_reply_match)
    else {
        return 0;
    };
    let vocab = model.vocab_size() as u32;
    let copy: Vec<u32> = copy_after_ext(ctx, &[], at, want)
        .into_iter()
        .take_while(|&t| t < vocab)
        .collect();
    let added = graft_branch_into_tree(tree, &copy, max_rows);
    if added > 0 {
        state.graft_tree_rounds += 1;
        state.graft_tree_nodes += added as u64;
    }
    added
}

/// Replace `a`'s next DFlash2 drafts with a context copy, skipping the
/// drafter for the round (`ATLAS_DFLASH_COPY_DRAFTS=1` +
/// `ATLAS_DFLASH_COPY_SKIP_PROPOSE=1`, default off). The copy is up to
/// `max_cap` drafts long (the 16-row verify fits 15 + the bonus). Returns
/// whether a copy was installed; `false` means run the drafter.
pub(crate) fn propose_dflash(a: &mut ActiveSeq, max_cap: usize) -> bool {
    static SKIP: OnceLock<bool> = OnceLock::new();
    if !*SKIP.get_or_init(|| std::env::var("ATLAS_DFLASH_COPY_SKIP_PROPOSE").as_deref() == Ok("1"))
    {
        return false;
    }
    let Some(s) = settings() else {
        return false;
    };
    if a.grammar_state.is_some() {
        return false;
    }
    match copy_for(a, s, s.max.min(max_cap)) {
        Some((copy, copy_conf)) if !copy.is_empty() => {
            a.pending_draft_conf = vec![copy_conf; copy.len()];
            a.pending_drafts = copy;
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod graft_tests {
    use super::*;

    #[test]
    fn graft_branch_preserves_preorder_and_distinct_siblings() {
        // Root 0 (tok 100) -> child 1 (tok 10, depth 1) -> child 2 (tok 20, depth 2)
        //                  -> child 3 (tok 30, depth 1) -> child 4 (tok 40, depth 2)
        let mut tree = DraftTree {
            tokens: vec![100, 10, 20, 30, 40],
            parent: vec![-1, 0, 1, 0, 3],
            depth: vec![0, 1, 2, 1, 2],
        };
        tree.validate().unwrap();

        // 1) Branch matching child 1 (tok 10) then diverging (tok 21, 22):
        // must splice right after row 2 (end of row 1's subtree), shifting rows 3..4!
        let added = graft_branch_into_tree(&mut tree, &[10, 21, 22], 16);
        assert_eq!(added, 2);
        tree.validate().unwrap();
        assert_eq!(tree.tokens, vec![100, 10, 20, 21, 22, 30, 40]);
        assert_eq!(tree.parent, vec![-1, 0, 1, 1, 3, 0, 5]);
        assert_eq!(tree.depth, vec![0, 1, 2, 2, 3, 1, 2]);

        // 2) Branch diverging immediately at root 0 (tok 50, 51): appends at end.
        let added2 = graft_branch_into_tree(&mut tree, &[50, 51], 16);
        assert_eq!(added2, 2);
        tree.validate().unwrap();
        assert_eq!(tree.rows(), 9);
        assert_eq!(tree.parent[7], 0);
        assert_eq!(tree.parent[8], 7);

        // 3) Full overlap with existing path [10, 21] -> 0 nodes added.
        assert_eq!(graft_branch_into_tree(&mut tree, &[10, 21], 16), 0);
        tree.validate().unwrap();

        // 4) Respects max_rows cap.
        let added3 = graft_branch_into_tree(&mut tree, &[60, 61, 62, 63], 11);
        assert_eq!(added3, 2);
        assert_eq!(tree.rows(), 11);
        tree.validate().unwrap();
    }

    #[test]
    fn index_find_ext_matches_committed_plus_draft_tail() {
        // Prompt: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], then reply ending with [1, 2, 3] + drafts [4, 5].
        let history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 98, 1, 2];
        let ctx = Context {
            history: &history,
            pending: 3,
        };
        let mut idx = Index::new(4, 10);
        let at = idx.find_ext(ctx, &[4, 5], 4, 5, 6).expect("should match 1..=5 in prompt");
        assert_eq!(at, 4);
        assert_eq!(copy_after_ext(ctx, &[4, 5], at, 4), vec![6, 7, 8, 9]);

        // Same pattern inside reply (starts at index 10 >= prompt=10) requires 6 tokens:
        let hist2 = [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 1, 2, 3, 4, 5, 6, 7, 8, 99, 1, 2];
        let ctx2 = Context {
            history: &hist2,
            pending: 3,
        };
        let mut idx2 = Index::new(4, 10);
        // Only 5 tokens match ([1,2,3,4,5]) -> rejected because reply_match=6!
        assert!(idx2.find_ext(ctx2, &[4, 5], 3, 5, 6).is_none());
        // 6 tokens match ([1,2,3,4,5,6]) -> accepted!
        let at2 = idx2.find_ext(ctx2, &[4, 5, 6], 2, 5, 6).expect("6-tok reply match");
        assert_eq!(copy_after_ext(ctx2, &[4, 5, 6], at2, 2), vec![7, 8]);
    }
}
