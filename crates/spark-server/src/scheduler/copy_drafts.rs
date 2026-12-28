// SPDX-License-Identifier: AGPL-3.0-only

//! Prompt-lookup ("copy") drafts beside DFlash2 (`ATLAS_DFLASH_COPY_DRAFTS=1`).
//!
//! When the context's last `match` tokens occurred earlier in the prompt or
//! reply, the tokens that followed that occurrence are verified in place of the
//! drafter's block. Every row still verifies against the target's own pick.
//!
//! - **Index.** Incremental host n-gram index (at most [`MAX_INDEXED`]
//!   positions, [`INDEX_BUDGET`] per step); rolled back on rewrite.
//! - **Proposal.** Dual-SAM longest-suffix ranking over up to [`MAX_HOPS`]
//!   earlier occurrences, preferring full continuations and latest ties.
//! - **Merge.** Copies carry [`COPY_CONF`] (prompt) or [`COPY_REPLY_CONF`]
//!   (reply). Knobs: `ATLAS_DFLASH_COPY_MATCH` (default 8),
//!   `ATLAS_DFLASH_COPY_MAX`, `ATLAS_DFLASH_COPY_REPLY_MATCH`,
//!   `ATLAS_DFLASH_COPY_MISS_MAX`.
//!
//! Prior art: MiaAI-Lab TensorFold patches 0007/0032 (Apache-2.0, ashhart;
//! `docs/glm-prior-art.md`), extended with incremental indexing, overlap
//! continuation, calibrated copy bins, and Dual-SAM longest-suffix ranking.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use super::ActiveSeq;
use super::dflash_conf_width::{COPY_CONF, COPY_REPLY_CONF, is_copy};
use super::dflash_width::MAX_DRAFTS;

pub(super) mod mtp;
pub(super) mod skip;

/// Positions indexed at most: the 512K context limit (a longer context
/// copies from its first 512K positions).
const MAX_INDEXED: usize = 1 << 19;
/// Positions one offer indexes at most, so a long prompt is indexed over
/// its first steps instead of stalling one: 0.2–0.3 ms a step, the first
/// (which allocates the index) up to about 1 ms, on an Apple M-series core;
/// on a GB10 host core 8.5 ms over the 32 steps of a 512K prompt, the first
/// 2.5 ms, and 0.1 µs a decode step (`copy_drafts_timing`, 2026-10-08).
const INDEX_BUDGET: usize = 1 << 14;
/// Earlier occurrences a proposal checks at most (Dual-SAM longest-suffix walk).
const MAX_HOPS: usize = 256;
/// Maximum backwards suffix extension checked when ranking candidate matches.
const MAX_SUFFIX_EXTEND: usize = 64;
const NONE: u32 = u32::MAX;

/// The copy-draft knobs; `None` from [`settings`] with copy drafts off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    match_len: usize,
    max: usize,
    reply_match: usize,
    miss_max: usize,
}

impl Settings {
    /// The knobs with DFlash2's copy drafts on, from `var` (an environment
    /// lookup); `None` unless `ATLAS_DFLASH_COPY_DRAFTS=1`.
    fn parse(var: impl Fn(&str) -> Option<String>) -> Option<Self> {
        if var("ATLAS_DFLASH_COPY_DRAFTS").as_deref() != Some("1") {
            return None;
        }
        Some(Self::knobs(var))
    }

    /// Parse the knobs from `var`; out-of-range values take their defaults.
    fn knobs(var: impl Fn(&str) -> Option<String>) -> Self {
        let num = |name: &str, default: usize, ok: &dyn Fn(usize) -> bool| {
            var(name)
                .and_then(|v| v.trim().parse().ok())
                .filter(|&v| ok(v))
                .unwrap_or(default)
        };
        let match_len = num("ATLAS_DFLASH_COPY_MATCH", 8, &|v| (2..=64).contains(&v));
        // Cap is the verify's draft budget: up to 15 at the 16-row width
        // when ATLAS_DFLASH_COPY_SKIP_PROPOSE fills it with copies (the
        // drafter's 7 is unrelated). Default stays MAX_DRAFTS.
        let max = num("ATLAS_DFLASH_COPY_MAX", MAX_DRAFTS, &|v| {
            (1..=15).contains(&v)
        });
        Self {
            match_len,
            max,
            reply_match: num("ATLAS_DFLASH_COPY_REPLY_MATCH", 0, &|v| {
                v > match_len && v <= 64
            }),
            miss_max: num("ATLAS_DFLASH_COPY_MISS_MAX", 0, &|v| v <= max),
        }
    }
}

fn settings() -> Option<&'static Settings> {
    static S: OnceLock<Option<Settings>> = OnceLock::new();
    S.get_or_init(|| Settings::parse(|name| std::env::var(name).ok()))
        .as_ref()
}

/// The knobs whichever lane reads them (the MTP lane is switched by its
/// lever, [`mtp`]).
fn knobs() -> &'static Settings {
    static S: OnceLock<Settings> = OnceLock::new();
    S.get_or_init(|| Settings::knobs(|name| std::env::var(name).ok()))
}

/// A request's context: the committed tokens, then the pending one.
#[derive(Clone, Copy)]
struct Context<'a> {
    history: &'a [u32],
    pending: u32,
}

impl Context<'_> {
    fn len(&self) -> usize {
        self.history.len() + 1
    }

    fn at(&self, i: usize) -> u32 {
        self.history.get(i).copied().unwrap_or(self.pending)
    }

    /// Key of the `n` tokens ending at `end`.
    fn key(&self, end: usize, n: usize) -> u32 {
        let h = crate::ngram::hash_tokens((end + 1 - n..=end).map(|i| self.at(i)));
        (h ^ (h >> 32)) as u32
    }

    /// Whether the `n` tokens ending at `a` equal those ending at `b`.
    fn same(&self, a: usize, b: usize, n: usize) -> bool {
        a + 1 >= n && b + 1 >= n && (0..n).all(|i| self.at(a - i) == self.at(b - i))
    }
}

/// The gram table's hasher. Its keys are FNV-1a hashes already, so one
/// multiply spreads them over the bits the table reads (the bucket from the
/// low bits, the tag from the top seven) without SipHash's cost.
#[derive(Default)]
struct KeyHasher(u64);

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        // Only `u32` keys reach the table; other input still hashes.
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(MIX);
        }
    }

    fn write_u32(&mut self, key: u32) {
        self.0 = u64::from(key).wrapping_mul(MIX);
    }
}

/// One request's n-gram index: the newest end of each gram, and per end
/// the previous end of the same gram.
#[derive(Debug, Default)]
struct Index {
    n: usize,
    /// Context positions before this are the prompt.
    prompt: usize,
    head: HashMap<u32, u32, BuildHasherDefault<KeyHasher>>,
    prev: Vec<u32>,
    /// Grams ending before this position are indexed.
    indexed: usize,
    /// Key of the gram ending at `indexed - 1` (detects a rewrite).
    check: u32,
}

impl Index {
    fn new(n: usize, prompt: usize) -> Self {
        Self {
            n: n.max(1),
            prompt,
            ..Self::default()
        }
    }

    /// Index the grams that have a token after it (end before the last
    /// position), [`INDEX_BUDGET`] at most, from scratch when the indexed
    /// part was rewritten.
    fn sync(&mut self, ctx: Context) {
        let n = self.n;
        let last = ctx.len() - 1;
        if self.indexed > 0 && (self.indexed > last || ctx.key(self.indexed - 1, n) != self.check) {
            *self = Self::new(n, self.prompt);
        }
        let end = last
            .min(MAX_INDEXED)
            .min(self.indexed.max(n - 1) + INDEX_BUDGET);
        if end < n {
            return;
        }
        if self.indexed == 0 {
            // Room for the whole context up front: a table that grew while
            // indexing a long prompt would rehash on the step's critical path.
            let room = last.min(MAX_INDEXED);
            self.head.reserve(room);
            self.prev.reserve_exact(room);
        }
        if self.prev.len() < end {
            // Doubling, but never past what can be indexed.
            let room = end.max(2 * self.prev.len()).min(MAX_INDEXED);
            self.prev.reserve_exact(room - self.prev.len());
            self.prev.resize(end, NONE);
        }
        for e in self.indexed.max(n - 1)..end {
            let key = ctx.key(e, n);
            self.prev[e] = self.head.insert(key, e as u32).unwrap_or(NONE);
            self.check = key;
        }
        self.indexed = self.indexed.max(end);
    }

    /// Whether the occurrence of a gram ending at `e` starts inside the reply.
    fn in_reply(&self, e: usize) -> bool {
        e + 1 >= self.prompt + self.n
    }

    /// Whether the occurrence ending at `e` matches the context's tail,
    /// with `reply_match` tokens when it starts inside the reply.
    fn matches(&self, ctx: Context, e: usize, reply_match: usize) -> bool {
        let tail = ctx.len() - 1;
        let n = if reply_match > self.n && self.in_reply(e) {
            reply_match
        } else {
            self.n
        };
        ctx.same(e, tail, n)
    }

    /// The end of the earlier occurrence of the context's last `n` tokens to
    /// copy `k` drafts after (Dual-SAM longest-suffix ranking over up to
    /// [`MAX_HOPS`] occurrences, preferring full continuations and latest ties).
    fn find(&mut self, ctx: Context, k: usize, reply_match: usize) -> Option<usize> {
        let len = ctx.len();
        if k == 0 || len <= self.n {
            return None;
        }
        self.sync(ctx);
        let tail = len - 1;
        let mut e = self
            .head
            .get(&ctx.key(tail, self.n))
            .copied()
            .unwrap_or(NONE);
        let mut best_full: Option<(usize, usize)> = None;
        let mut best_short: Option<(usize, usize)> = None;
        for _ in 0..MAX_HOPS {
            if e == NONE {
                break;
            }
            let at = e as usize;
            if self.matches(ctx, at, reply_match) {
                let mut mlen = self.n;
                let max_ext = at.min(tail).min(MAX_SUFFIX_EXTEND);
                while mlen < max_ext && ctx.at(at - mlen) == ctx.at(tail - mlen) {
                    mlen += 1;
                }
                if at + k < len {
                    if best_full.is_none_or(|(best_len, _)| mlen > best_len) {
                        best_full = Some((mlen, at));
                        if mlen >= MAX_SUFFIX_EXTEND {
                            break;
                        }
                    }
                } else if best_short.is_none_or(|(best_len, _)| mlen > best_len) {
                    best_short = Some((mlen, at));
                }
            }
            e = self.prev[at];
        }
        best_full.or(best_short).map(|(_, at)| at)
    }

    /// Like [`Self::find`], matching the suffix of `[ctx..., extra...]` against
    /// ONLY the committed prefix `ctx` (never indexing speculative `extra`),
    /// requiring `prompt_match` tokens in the prompt or `reply_match` in the reply.
    fn find_ext(
        &mut self,
        ctx: Context,
        extra: &[u32],
        k: usize,
        prompt_match: usize,
        reply_match: usize,
    ) -> Option<usize> {
        let ctx_len = ctx.len();
        let ext_len = ctx_len + extra.len();
        if k == 0 || ctx_len <= self.n || ext_len < self.n {
            return None;
        }
        self.sync(ctx);
        let ext_at = |i: usize| -> u32 {
            if i < ctx_len {
                ctx.at(i)
            } else {
                extra[i - ctx_len]
            }
        };
        let tail = ext_len - 1;
        let h = crate::ngram::hash_tokens((tail + 1 - self.n..=tail).map(ext_at));
        let key = (h ^ (h >> 32)) as u32;
        let mut e = self.head.get(&key).copied().unwrap_or(NONE);
        let mut best_full: Option<(usize, usize)> = None;
        let mut best_short: Option<(usize, usize)> = None;
        for _ in 0..MAX_HOPS {
            if e == NONE {
                break;
            }
            let at = e as usize;
            let req = if reply_match > prompt_match && self.in_reply(at) {
                reply_match
            } else {
                prompt_match
            }
            .max(self.n);
            if at + 1 >= req
                && ext_len >= req
                && (0..req).all(|i| ctx.at(at - i) == ext_at(tail - i))
            {
                let mut mlen = req;
                let max_ext = at.min(tail).min(MAX_SUFFIX_EXTEND);
                while mlen < max_ext && ctx.at(at - mlen) == ext_at(tail - mlen) {
                    mlen += 1;
                }
                if at + k < ctx_len {
                    if best_full.is_none_or(|(best_len, _)| mlen > best_len) {
                        best_full = Some((mlen, at));
                        if mlen >= MAX_SUFFIX_EXTEND {
                            break;
                        }
                    }
                } else if best_short.is_none_or(|(best_len, _)| mlen > best_len) {
                    best_short = Some((mlen, at));
                }
            }
            e = self.prev[at];
        }
        best_full.or(best_short).map(|(_, at)| at)
    }
}

/// Like [`copy_after`], reading `k` continuation tokens after `e` over
/// `[ctx..., extra...]` (and continuing over the copy itself if needed).
fn copy_after_ext(ctx: Context, extra: &[u32], e: usize, k: usize) -> Vec<u32> {
    let ctx_len = ctx.len();
    let ext_len = ctx_len + extra.len();
    let mut out = Vec::with_capacity(k);
    for p in e + 1..e + 1 + k {
        let token = if p < ctx_len {
            ctx.at(p)
        } else if p < ext_len {
            extra[p - ctx_len]
        } else {
            out[p - ext_len]
        };
        out.push(token);
    }
    out
}

/// The `k` tokens after position `e`, continuing over the copy itself past
/// the context's end.
fn copy_after(ctx: Context, e: usize, k: usize) -> Vec<u32> {
    let len = ctx.len();
    let mut out = Vec::with_capacity(k);
    for p in e + 1..e + 1 + k {
        let token = if p < len { ctx.at(p) } else { out[p - len] };
        out.push(token);
    }
    out
}

/// Put `copy` (whose drafts carry `copy_conf`) in place of DFlash2's
/// `drafts` with confidences `conf`, unless it is empty or DFlash2's block
/// already starts with it. Returns whether it did.
fn merge(copy: &[u32], copy_conf: f32, drafts: &mut Vec<u32>, conf: &mut Vec<f32>) -> bool {
    if copy.is_empty() || drafts.starts_with(copy) {
        return false;
    }
    drafts.clear();
    drafts.extend_from_slice(copy);
    conf.clear();
    conf.resize(copy.len(), copy_conf);
    true
}

/// A request's copy-draft state, embedded in its `AdaptState`.
#[derive(Debug, Default)]
pub(crate) struct CopyState {
    index: Option<Index>,
    /// Dedicated n=4 index for zero-downside DeepSeek-V4.1 tail & tree grafting.
    graft_index: Option<Index>,
    /// Context length of the last offer (one offer a round).
    offered: usize,
    /// The last settled copy round kept fewer than all of its drafts.
    missed: bool,
    /// Consecutive full-accept copy rounds (used to ramp wide DeepSeek-V4.1 copies).
    pub(super) streak: u32,
    /// Drafted/accepted counts of the last copy round (for DeepSeek-V4.1 partial-hit ramp).
    pub(super) last_drafted: usize,
    pub(super) last_accepted: usize,
    /// The copy confidence of the drafts the running MTP verify carries,
    /// `None` when the head drafted them ([`mtp::begin_verify`]).
    verifying: Option<f32>,
    /// Copy rounds, drafts and accepted drafts: of the prompt, of the reply.
    rounds: [u64; 2],
    drafted: [u64; 2],
    accepted: [u64; 2],
    /// DeepSeek-V4.1 hybrid copy-grafting counters (tail extensions & tree branches).
    pub(super) graft_tail_rounds: u64,
    pub(super) graft_tail_tokens: u64,
    pub(super) graft_tree_rounds: u64,
    pub(super) graft_tree_nodes: u64,
}

impl CopyState {
    /// The state a preempted request resumes with: the index and counters are
    /// host-side and its context is unchanged, so only the offer is renewed.
    pub(super) fn resumed(self) -> Self {
        Self {
            offered: 0,
            verifying: None,
            ..self
        }
    }

    /// Copy rounds, drafts and accepted drafts (of the prompt, of the
    /// reply), and whether the last round missed.
    #[cfg(test)]
    pub(super) fn tally(&self) -> ([u64; 2], [u64; 2], [u64; 2], bool) {
        (self.rounds, self.drafted, self.accepted, self.missed)
    }
}

/// Offer a copy in place of `a`'s pending DFlash2 drafts (no-op with copy
/// drafts off).
pub(super) fn offer(a: &mut ActiveSeq) {
    if let Some(s) = settings() {
        offer_with(a, s);
    }
}

fn offer_with(a: &mut ActiveSeq, s: &Settings) {
    if a.grammar_state.is_some() || a.pending_drafts.is_empty() {
        return;
    }
    let len = a.seq.tokens.len() + 1;
    let state = &mut a.spec_adapt.copy;
    if state.offered == len {
        return;
    }
    state.offered = len;
    let k = s.max.min(a.pending_drafts.len());
    if let Some((copy, copy_conf)) = copy_for(a, s, k) {
        merge(
            &copy,
            copy_conf,
            &mut a.pending_drafts,
            &mut a.pending_draft_conf,
        );
    }
}

/// The copy of `k` drafts `a`'s context holds (fewer after a miss, under
/// the miss knob) and the confidence its drafts carry; none when its last
/// `match` tokens never occurred before.
fn copy_for(a: &mut ActiveSeq, s: &Settings, mut k: usize) -> Option<(Vec<u32>, f32)> {
    let ctx = Context {
        history: &a.seq.tokens,
        pending: a.last_token,
    };
    let state = &mut a.spec_adapt.copy;
    if state.missed && s.miss_max > 0 {
        k = k.min(s.miss_max);
    }
    let prompt = ctx.len().saturating_sub(a.output_tokens.len());
    let index = state
        .index
        .get_or_insert_with(|| Index::new(s.match_len, prompt));
    let at = index.find(ctx, k, s.reply_match)?;
    let copy_conf = if index.in_reply(at) {
        COPY_REPLY_CONF
    } else {
        COPY_CONF
    };
    Some((copy_after(ctx, at, k), copy_conf))
}

/// After `a`'s pending drafts were cut, cut a copy's confidences with them.
/// A drafter's are left as they were (stale), as before copies existed.
pub(super) fn cut_conf(a: &mut ActiveSeq) {
    if is_copy(&a.pending_draft_conf) {
        a.pending_draft_conf.truncate(a.pending_drafts.len());
    }
}

/// Book a verify of `drafted` drafts with confidences `conf` that accepted
/// `accepted`; only copy rounds count.
pub(super) fn settle(state: &mut CopyState, conf: &[f32], drafted: usize, accepted: usize) {
    if !is_copy(conf) {
        return;
    }
    let source = usize::from(conf[0] >= COPY_REPLY_CONF);
    state.missed = accepted < drafted;
    state.last_drafted = drafted;
    state.last_accepted = accepted;
    state.streak = if state.missed {
        0
    } else {
        state.streak.saturating_add(1)
    };
    state.rounds[source] += 1;
    state.drafted[source] += drafted as u64;
    state.accepted[source] += accepted as u64;
}

/// The request's copy line after its `Done:` line (copy rounds or grafts).
pub(super) fn log_done(state: &CopyState) {
    if state.rounds.iter().any(|&r| r > 0)
        || state.graft_tail_rounds > 0
        || state.graft_tree_rounds > 0
    {
        let [p, r] = [0, 1].map(|i| (state.rounds[i], state.drafted[i], state.accepted[i]));
        tracing::info!(
            "COPY DRAFTS prompt rounds={} drafted={} accepted={} reply rounds={} drafted={} accepted={} graft_tail={}/{} graft_tree={}/{}",
            p.0,
            p.1,
            p.2,
            r.0,
            r.1,
            r.2,
            state.graft_tail_rounds,
            state.graft_tail_tokens,
            state.graft_tree_rounds,
            state.graft_tree_nodes,
        );
    }
}

#[cfg(test)]
#[path = "copy_drafts_tests.rs"]
mod tests;
