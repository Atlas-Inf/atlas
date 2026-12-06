// SPDX-License-Identifier: AGPL-3.0-only

//! Drafter-skipping copies (`ATLAS_DFLASH_COPY_SKIP_PROPOSE=1`): a
//! prompt-lookup copy fills the verify width instead of running the
//! drafter, on the rounds where one exists.

use std::sync::OnceLock;

use super::super::ActiveSeq;
use super::{copy_for, settings};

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
