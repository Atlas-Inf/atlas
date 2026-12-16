// SPDX-License-Identifier: AGPL-3.0-only

//! Drafter-skipping copies (`ATLAS_DFLASH_COPY_SKIP_PROPOSE=1`): a
//! prompt-lookup copy fills the verify width instead of running the
//! drafter, on the rounds where one exists.

use std::sync::OnceLock;

use spark_model::traits::Model;

use super::super::ActiveSeq;
use super::{Settings, copy_for, settings};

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
    let Some(cap) = model.verify_max_drafts().filter(|&m| m >= 32) else {
        return false;
    };
    let cfg = dsv41_settings();
    if !cfg.enabled || a.grammar_state.is_some() || a.seq.tokens.len() < cfg.settings.match_len {
        return false;
    }
    let cap = cap.min(cfg.settings.max);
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
