// SPDX-License-Identifier: AGPL-3.0-only

//! DFlash verify width from the drafter's own confidence
//! (`ATLAS_DFLASH_CONF_WIDTH=1`).
//!
//! `dflash_width` sizes a verify from acceptance history, so it verifies the
//! same rows whether or not the drafter was sure of this block: prose pays
//! for rows that are rejected, and a sure run inside prose is cut short. The
//! DFlash2 selector reports, per draft, the log-probability of its pick among
//! the candidates it scored; it rides with the drafts in
//! `ActiveSeq::pending_draft_conf` and is cut with them. A calibration table
//! learned while serving turns that into the chance the target accepts the
//! draft once it accepted the ones before it; the running
//! product is the draft's survival. The step verifies the width that
//! maximizes the owners' expected tokens less the price of its rows, a row
//! being worth `ATLAS_DFLASH_CONF_TAU` tokens (default 0.3): for one owner
//! that cuts the draft at the first position whose survival is below it.
//! Rows are priced with today's step cost ([`step_ms`]); the throughput-
//! optimal price per row is the tokens per millisecond the step achieves
//! times the row's cost, 0.21..0.38 tokens across prose, code and four
//! streams, over which the gain simulated from logged acceptance is flat
//! within half a point, so one fixed price serves them all.
//!
//! Verification is exact at any width, so only the rows per step change.
//! The drafter has already run; the cut rows are simply never launched.
//!
//! Where a batch may hold dead rows (the chain, and the pair under
//! `ATLAS_GLM_PAIR_LIVE_WIDTHS`: `dflash_width::LiveLane`) each owner
//! verifies its own number of drafts instead, admitted best survival first
//! while the step's expected tokens per millisecond grow
//! ([`Policy::choose_live`], [`Policy::choose_live_pair`]).
//!
//! The table cannot drift: every cell decays each verify of its kind back
//! towards its confidence bin's rate over all depths (the first draft is
//! verified at any confidence, so every bin stays observed), and every
//! `ATLAS_DFLASH_CONF_PROBE`-th step (default 64, 0 = never) verifies the
//! full width, which observes the positions the rule had cut. Copied drafts
//! (`copy_drafts`) are a kind of their own: their verifies decay and probe
//! only the copy bins, and the drafter's only the drafter's.
//!
//! `ATLAS_DFLASH_CONF_LOG=1` logs each verify's confidences beside its
//! outcome (with or without the width rule) for offline fitting.
//!
//! Prior art: the design follows knapcio's draft-shape truncation
//! `GLM_DRAFT_TRUNC` (knapcio, <https://github.com/knapcio/GLM-5.3-Flash-4x-DGX-Spark-TP4>,
//! `overlay/glm_draft_trunc.py` @ 982e258): the selector's log max softmax
//! per draft, a table of acceptance per draft position and confidence bin,
//! expected tokens as the sum of running survival products, and one uniform
//! width maximizing expected tokens less a per-row price. Ideas, no code.
//! Ours: the online decayed calibration pooled over depths, the fixed `TAU`
//! price, and the periodic full-width probe. `EDGES` and `PRIOR` come from
//! that repository's measured table (MIT): see their doc comments and
//! docs/glm-prior-art.md.

use std::sync::{Mutex, OnceLock};

use super::dflash_width::MAX_DRAFTS;

/// Confidence bin edges (log-probability of the pick); bin `b` holds
/// confidences in `[EDGES[b - 1], EDGES[b])`. These are the upper ten edges
/// (`edges[7..]`) of knapcio's `overlay/glm_bav_table_seg.json`
/// (<https://github.com/knapcio/GLM-5.3-Flash-4x-DGX-Spark-TP4> @ d80f4fd;
/// Copyright (c) 2026 knapcio, MIT; notice in docs/glm-prior-art.md).
const EDGES: [f32; 10] = [
    -1.5, -1.0, -0.7, -0.5, -0.35, -0.22, -0.12, -0.06, -0.03, -0.01,
];
/// The confidences a draft copied from the context carries (`copy_drafts`):
/// above any log-probability, so copies bin apart from the drafter's picks
/// and are priced by their own measured acceptance, one bin for copies of
/// the prompt and one for copies of the reply (which measure far apart).
pub(crate) const COPY_CONF: f32 = 1.0;
pub(crate) const COPY_REPLY_CONF: f32 = 2.0;
const COPY_BIN: usize = EDGES.len() + 1;
const COPY_REPLY_BIN: usize = COPY_BIN + 1;
const BINS: usize = COPY_REPLY_BIN + 1;
/// Acceptance per bin before any verify: a drafter's top-1 probability
/// overstates acceptance (knapcio's calibration of this drafter, the same
/// table as `EDGES`, reads 0.96 only above p = 0.99), so the prior is a
/// rounded reading of that table's first-position row (`g[0][7..]`). Serving
/// replaces it within a few hundred verifies.
///
/// The copy bins' priors are per-draft rates (each draft's chance once the
/// ones before it were kept) read from MiaAI-Lab's TensorFold recipe, which
/// measured the share of copied drafts kept over 39 live code replies at five
/// drafts a round (patch 0032; see `copy_drafts`): 74% for copies of the
/// prompt and 23% for copies of the reply. A per-draft rate `p` keeps
/// `(p + p^2 + .. + p^5) / 5` of five drafts: 0.74 at `p` = 0.90 and 0.23 at
/// `p` = 0.55. Not yet measured on this engine.
const PRIOR: [f32; BINS] = [
    0.12, 0.16, 0.25, 0.35, 0.42, 0.48, 0.55, 0.62, 0.68, 0.76, 0.95, 0.90, 0.55,
];
/// Pseudo-observations behind the prior in a bin's all-depth rate, and
/// behind that rate in one depth's cell.
const PRIOR_WEIGHT: f32 = 8.0;
const POOL_WEIGHT: f32 = 8.0;
/// Per-verify decay of the cells a verify belongs to (about the last two
/// hundred of its kind).
const DECAY: f32 = 0.995;

fn bin(conf: f32) -> usize {
    if conf >= COPY_REPLY_CONF {
        COPY_REPLY_BIN
    } else if conf >= COPY_CONF {
        COPY_BIN
    } else {
        EDGES.iter().filter(|&&edge| conf >= edge).count()
    }
}

/// Whether drafts with confidences `conf` were copied from the context
/// (`copy_drafts`) rather than proposed by the drafter.
pub(crate) fn is_copy(conf: &[f32]) -> bool {
    conf.first().is_some_and(|&c| c >= COPY_CONF)
}

/// Decayed acceptance counts per draft position and confidence bin.
#[derive(Clone, Debug)]
pub(crate) struct Calibration {
    verified: [[f32; BINS]; MAX_DRAFTS],
    accepted: [[f32; BINS]; MAX_DRAFTS],
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            verified: [[0.0; BINS]; MAX_DRAFTS],
            accepted: [[0.0; BINS]; MAX_DRAFTS],
        }
    }
}

impl Calibration {
    /// Chance the target accepts draft `depth` at confidence bin `b`, given
    /// it accepted every draft before it.
    fn rate(&self, depth: usize, b: usize) -> f32 {
        let column =
            |counts: &[[f32; BINS]; MAX_DRAFTS]| counts.iter().map(|row| row[b]).sum::<f32>();
        let pooled = (column(&self.accepted) + PRIOR_WEIGHT * PRIOR[b])
            / (column(&self.verified) + PRIOR_WEIGHT);
        (self.accepted[depth][b] + POOL_WEIGHT * pooled) / (self.verified[depth][b] + POOL_WEIGHT)
    }

    /// Survival of each draft: the chance it and every draft before it are
    /// accepted. Non-increasing, so a cut keeps a prefix.
    pub(crate) fn survival(&self, conf: &[f32]) -> [f32; MAX_DRAFTS] {
        let mut out = [0.0; MAX_DRAFTS];
        let mut alive = 1.0;
        for (depth, &c) in conf.iter().take(MAX_DRAFTS).enumerate() {
            alive *= self.rate(depth, bin(c));
            out[depth] = alive;
        }
        out
    }

    /// One verify of the first `drafted` drafts that accepted `accepted`.
    /// Position `j` is observed only when every earlier draft was accepted.
    /// A drafter's verify decays the drafter's bins, a copy's only its own
    /// copy bin: neither kind fades or moves the other's evidence.
    pub(crate) fn record(&mut self, conf: &[f32], drafted: usize, accepted: usize) {
        let decayed = if is_copy(conf) {
            let b = bin(conf[0]);
            b..b + 1
        } else {
            0..COPY_BIN
        };
        for cells in [&mut self.verified, &mut self.accepted] {
            for row in cells.iter_mut() {
                row[decayed.clone()]
                    .iter_mut()
                    .for_each(|cell| *cell *= DECAY);
            }
        }
        let observed = drafted.min(accepted + 1).min(MAX_DRAFTS);
        for (depth, &c) in conf.iter().take(observed).enumerate() {
            if c.is_finite() {
                self.verified[depth][bin(c)] += 1.0;
                if depth < accepted {
                    self.accepted[depth][bin(c)] += 1.0;
                }
            }
        }
    }
}

/// Tokens one verify row must be expected to yield, and the step period of
/// the full-width verify.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    pub(crate) tau: f32,
    pub(crate) probe: u64,
}

pub(crate) const DEFAULT_PARAMS: Params = Params {
    tau: 0.3,
    probe: 64,
};

/// Step ms for `owners` owners verifying `rows` rows each, from the release
/// engine's nsys step profile of 2026-09-30 (GLM-5.3 Flash TP2 GB10, prose,
/// rank 0 step period by verify rows): one owner 44.4 ms + 5.68 ms a row
/// (3..=8 rows; 5.3 ms of each row is MoE), four owners 109.8 ms + 3.2 ms an
/// owner-row (16..=32 rows). Two and three owners interpolate; more than four
/// keep four's per-row cost. A lone owner's 2-row verify takes the slower
/// fused path the 2026-09-28 sweep measured (10.3 ms over its 3-row one),
/// except on the pair under expert TP, where it stays on the row line
/// (`dflash_width::lone_two_on_row_line`). A batch
/// past the 32-row verify budget never runs. Only differences between widths
/// at one owner count decide a width. On the TP4 chain the chain's measured
/// costs price the rows (`dflash_width::chain_step_ms`).
pub(super) fn step_ms(owners: usize, rows: usize) -> f32 {
    use super::dflash_width::{chain_step_ms, lone_two_on_row_line, on_chain};
    if on_chain() {
        return chain_step_ms(owners, rows);
    }
    pair_step_ms(owners, rows, lone_two_on_row_line())
}

/// [`step_ms`] off the chain; `row_line` is
/// `dflash_width::lone_two_on_row_line`.
fn pair_step_ms(owners: usize, rows: usize, row_line: bool) -> f32 {
    let owners = owners.max(1);
    if owners * rows > spark_model::layer::glm_long_owner::ROW_BUDGET {
        return f32::INFINITY;
    }
    if owners == 1 && rows == 2 && !row_line && !no_k2_penalty() {
        return pair_step_ms(1, 3, row_line) + super::dflash_width::LONE_TWO_ROWS_MS;
    }
    let t = (owners - 1) as f32 / 3.0;
    let base = 44.4 + (109.8 - 44.4) * t;
    let per_row = 5.68 + (3.2 - 5.68) * t.min(1.0);
    base + per_row * (owners * rows) as f32
}

/// Milliseconds one more row costs a lone owner: the row `tau` prices.
fn row_ms() -> f32 {
    step_ms(1, 4) - step_ms(1, 3)
}

/// The calibration and the verify counters behind the periodic full width:
/// one for verifies with drafter owners, one for verifies of copies alone,
/// so copies never move the drafter's probe schedule.
#[derive(Default)]
pub(crate) struct Policy {
    pub(crate) calibration: Calibration,
    steps: u64,
    copy_steps: u64,
}

impl Policy {
    /// Drafts per owner (1..=`max`) for owners with these confidences
    /// verifying together; `None` when any owner's drafts are not measured
    /// (the caller's policy stands).
    pub(crate) fn choose<'a>(
        &mut self,
        owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
        max: usize,
        params: Params,
    ) -> Option<usize> {
        let max = max.min(MAX_DRAFTS);
        if self.probe(owners.clone(), max, params)? {
            return Some(max);
        }
        let n = owners.len();
        let price = params.tau / row_ms();
        let mut expected = n as f32;
        let (mut width, mut value) = (1, f32::NEG_INFINITY);
        for w in 1..=max {
            expected += owners
                .clone()
                .map(|conf| self.calibration.survival(&conf[..max])[w - 1])
                .sum::<f32>();
            let v = expected - price * step_ms(n, w + 1);
            if v > value {
                (width, value) = (w, v);
            }
        }
        Some(width)
    }

    /// Count one verify of these owners; `Some(true)` when it is a
    /// full-width probe, `None` when any owner's first `max` drafts are not
    /// measured (the caller's policy stands).
    fn probe<'a>(
        &mut self,
        mut owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
        max: usize,
        params: Params,
    ) -> Option<bool> {
        let measured =
            |conf: &[f32]| conf.len() >= max && conf[..max].iter().all(|c| c.is_finite());
        if max == 0 || owners.len() == 0 || !owners.clone().all(measured) {
            return None;
        }
        let steps = if owners.all(is_copy) {
            &mut self.copy_steps
        } else {
            &mut self.steps
        };
        *steps += 1;
        Some(params.probe > 0 && steps.is_multiple_of(params.probe))
    }

    /// With dead rows (the chain): the batch width and each owner's drafts.
    /// Each owner verifies its first draft; its later drafts are admitted
    /// best survival first while the step's expected tokens per millisecond
    /// ([`super::dflash_width::chain_step_ms_live`]) grow, and the width is
    /// the most any owner verifies. A draft past an owner's count is a dead
    /// row: it costs the batch little more than its share of the width.
    pub(crate) fn choose_live<'a>(
        &mut self,
        owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
        max: usize,
        params: Params,
    ) -> Option<(usize, Vec<usize>)> {
        self.choose_live_at(owners, max, params, super::dflash_width::chain_step_ms_live)
    }

    /// [`Self::choose_live`] on the pair (`ATLAS_GLM_PAIR_LIVE_WIDTHS`): the
    /// same rule at the pair's step costs
    /// (`dflash_pair_live::step_ms_live`).
    pub(crate) fn choose_live_pair<'a>(
        &mut self,
        owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
        max: usize,
        params: Params,
    ) -> Option<(usize, Vec<usize>)> {
        self.choose_live_at(owners, max, params, super::dflash_pair_live::step_ms_live)
    }

    /// [`Self::choose_live`] with the step cost supplied:
    /// `step_ms_live(owners, rows, live)` is the step's milliseconds for
    /// `owners` owners of `rows` rows each, `live` of those rows live.
    fn choose_live_at<'a>(
        &mut self,
        owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
        max: usize,
        params: Params,
        step_ms_live: fn(usize, usize, usize) -> f32,
    ) -> Option<(usize, Vec<usize>)> {
        let max = max.min(MAX_DRAFTS);
        let n = owners.len();
        if self.probe(owners.clone(), max, params)? {
            return Some((max, vec![max; n]));
        }
        let survival: Vec<[f32; MAX_DRAFTS]> = owners
            .map(|conf| self.calibration.survival(&conf[..max]))
            .collect();
        // Owner-major, depth ascending; a stable sort keeps an owner's equal
        // survivals in depth order, so every owner admits a prefix.
        let mut slots: Vec<(usize, usize)> =
            (0..n).flat_map(|o| (1..max).map(move |d| (o, d))).collect();
        slots.sort_by(|a, b| survival[b.0][b.1].total_cmp(&survival[a.0][a.1]));
        let mut counts = vec![1; n];
        let mut expected = n as f32 + survival.iter().map(|s| s[0]).sum::<f32>();
        let rate = |counts: &[usize], expected: f32| {
            let width = counts.iter().copied().max().unwrap_or(1);
            let live = counts.iter().sum::<usize>() + n;
            expected / step_ms_live(n, width + 1, live)
        };
        let mut best = (rate(&counts, expected), counts.clone());
        for (o, d) in slots {
            counts[o] += 1;
            expected += survival[o][d];
            let r = rate(&counts, expected);
            if r > best.0 {
                best = (r, counts.clone());
            }
        }
        let width = best.1.iter().copied().max().unwrap_or(1);
        Some((width, best.1))
    }
}

fn flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// `ATLAS_DFLASH_CONF_NO_K2_PENALTY=1`: drop GLM-5.3's +10.3 ms `LONE_TWO_ROWS_MS`
/// surcharge on 2-row (`w=1`) verifies for models like Qwen4-35B-A3B whose 2-row
/// verify sits cleanly on the linear step-cost line.
fn no_k2_penalty() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("ATLAS_DFLASH_CONF_NO_K2_PENALTY"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("ATLAS_DFLASH_CONF_WIDTH"))
}

fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("ATLAS_DFLASH_CONF_LOG"))
}

fn params() -> Params {
    static P: OnceLock<Params> = OnceLock::new();
    *P.get_or_init(|| {
        let parsed = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse().ok());
        Params {
            tau: parsed("ATLAS_DFLASH_CONF_TAU")
                .filter(|tau: &f32| tau.is_finite() && *tau >= 0.0)
                .unwrap_or(DEFAULT_PARAMS.tau),
            probe: std::env::var("ATLAS_DFLASH_CONF_PROBE")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(DEFAULT_PARAMS.probe),
        }
    })
}

fn policy() -> std::sync::MutexGuard<'static, Policy> {
    static POLICY: OnceLock<Mutex<Policy>> = OnceLock::new();
    POLICY
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// [`Policy::choose`] on the serving policy; `None` with the rule off.
pub(crate) fn choose<'a>(
    owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
    max: usize,
) -> Option<usize> {
    if !enabled() {
        return None;
    }
    policy().choose(owners, max, params())
}

/// [`Policy::choose_live`] (or, on the pair, [`Policy::choose_live_pair`])
/// on the serving policy; `None` with the rule off.
pub(crate) fn choose_live<'a>(
    owners: impl ExactSizeIterator<Item = &'a [f32]> + Clone,
    max: usize,
    lane: super::dflash_width::LiveLane,
) -> Option<(usize, Vec<usize>)> {
    use super::dflash_width::LiveLane;
    if !enabled() {
        return None;
    }
    match lane {
        LiveLane::Chain => policy().choose_live(owners, max, params()),
        LiveLane::Pair => policy().choose_live_pair(owners, max, params()),
    }
}

/// Feed one owner's verify outcome to the calibration (`conf` is the
/// drafter's confidence in the drafts that owner held).
pub(crate) fn record(conf: &[f32], drafted: usize, accepted: usize) {
    if log_enabled() {
        tracing::info!("DFLASH CONF drafted={drafted} accepted={accepted} conf={conf:.3?}");
    }
    if enabled() && conf.len() >= drafted {
        policy().calibration.record(conf, drafted, accepted);
    }
}

#[cfg(test)]
#[path = "dflash_conf_width_tests.rs"]
mod tests;
