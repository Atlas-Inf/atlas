// SPDX-License-Identifier: AGPL-3.0-only

//! The end of a draft pass, on the host of the rank that serves the
//! request: the confidence head's reading of each draft, and how many of
//! them are worth verifying (`DSparkBlock.forward_head` in the release's
//! `inference/model.py`). The drafts themselves are chosen on the device
//! (`dsv41_markov_round`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::cache_recipe::bf16_to_f32;

/// The confidence head, and the Markov embeddings it reads, on the host.
pub struct HostHead {
    /// `[vocab, rank]` BF16: a token's Markov embedding.
    embed: Vec<u16>,
    rank: usize,
    /// `[hidden + rank]`: the confidence head's one row.
    confidence: Vec<f32>,
    hidden: usize,
}

fn host_bf16(store: &WeightStore, gpu: &dyn GpuBackend, name: &str) -> Result<Vec<u16>> {
    let t = store.get(name)?;
    ensure!(
        t.dtype == WeightDtype::BF16,
        "{name}: {:?}, expected BF16",
        t.dtype
    );
    let mut bytes = vec![0u8; t.num_elements() * 2];
    gpu.copy_d2h(t.ptr, &mut bytes)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

impl HostHead {
    /// The heads of the draft stage named `stage`.
    pub fn load(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        stage: &str,
        hidden: usize,
        vocab: usize,
        rank: usize,
    ) -> Result<Self> {
        let embed = host_bf16(store, gpu, &format!("{stage}.markov_head.embed.weight"))?;
        let name = format!("{stage}.confidence_head.proj.weight");
        let confidence = host_bf16(store, gpu, &name)?;
        ensure!(
            embed.len() == vocab * rank && confidence.len() == hidden + rank,
            "{stage}: Markov embeddings of {} values and a confidence head of {}, for {vocab} tokens of rank {rank} and hidden {hidden}",
            embed.len(),
            confidence.len()
        );
        // Nothing reads the confidence head on the device.
        store.reclaim(gpu, &name)?;
        Ok(Self::new(
            embed,
            rank,
            confidence.into_iter().map(bf16_to_f32).collect(),
            hidden,
        ))
    }

    pub fn new(embed: Vec<u16>, rank: usize, confidence: Vec<f32>, hidden: usize) -> Self {
        Self {
            embed,
            rank,
            confidence,
            hidden,
        }
    }

    /// For each of `drafts`, the confidence head's logit that it is accepted
    /// given that the ones before it were: from the row the draft was read
    /// from (`x`, `[rows, hidden]` BF16, before the norm) and the Markov
    /// embedding of the token before it, which for the first is `token`.
    /// Shorter than `drafts` where a token is not the head's or `x` ends.
    pub fn confidence(&self, token: u32, drafts: &[u32], x: &[u16]) -> Vec<f32> {
        let (of_x, of_before) = self.confidence.split_at(self.hidden);
        let before = std::iter::once(token).chain(drafts.iter().copied());
        before
            .zip(x.chunks_exact(self.hidden))
            .take(drafts.len())
            .map_while(|(before, x)| {
                let at = before as usize * self.rank;
                let embed = self.embed.get(at..at + self.rank)?;
                let seen: f32 = x.iter().zip(of_x).map(|(&a, w)| bf16_to_f32(a) * w).sum();
                let said: f32 = embed
                    .iter()
                    .zip(of_before)
                    .map(|(&a, w)| bf16_to_f32(a) * w)
                    .sum();
                Some(seen + said)
            })
            .collect()
    }
}

/// Gain applied to `ln(1 + clamp(top1 - top2, 0, 64))` inside GPU DSpark
/// confidence (`ATLAS_DSV41_MARGIN_GAIN`, default `2.0`; set `0` to disable
/// margin fusion and fall back to raw confidence-head calibration).
pub fn margin_gain() -> f32 {
    static GAIN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN.get_or_init(|| {
        std::env::var("ATLAS_DSV41_MARGIN_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && (0.0..=8.0).contains(&v))
            .unwrap_or(2.0)
    })
}

/// Empirical per-position log-odds calibration intercepts for DSpark's
/// scalar confidence head WITHOUT top-2 margin (`margin_gain == 0.0`).
const CONF_CALIB_BIAS: [f32; 5] = [-0.52, -0.64, -0.96, -0.85, -0.74];

/// Empirical slope & per-position log-odds intercepts for DSpark's margin-
/// enhanced feature `raw_conf + 2.0 * ln(1 + clamp(margin, 0, 64))`
/// on DeepSeek-V4.1-Flash (positions `0..=4`, reusing `-2.23` for `>= 5`).
const MARGIN_CALIB_SLOPE: f32 = 0.67;
const MARGIN_CALIB_BIAS: [f32; 5] = [-1.41, -1.79, -2.25, -2.25, -2.23];

fn conf_calib_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_CONF_CALIB").as_deref() != Ok("0"))
}

fn online_calib_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_ONLINE_CALIB").as_deref() != Ok("0"))
}

/// Static empirical prior logit before online Newton-IRLS residual adjustment.
#[inline]
fn static_conf_logit(pos: usize, feat: f32) -> f32 {
    if !conf_calib_enabled() {
        return feat;
    }
    if margin_gain() > 0.0 {
        MARGIN_CALIB_SLOPE * feat + MARGIN_CALIB_BIAS[pos.min(MARGIN_CALIB_BIAS.len() - 1)]
    } else {
        feat + CONF_CALIB_BIAS[pos.min(CONF_CALIB_BIAS.len() - 1)]
    }
}

/// Lock-free published parameters `(w, b[0..5])` for `z = w * z0 + b[pos]`.
struct OnlineParams {
    w: std::sync::atomic::AtomicU32,
    b: [std::sync::atomic::AtomicU32; 5],
}

impl OnlineParams {
    const fn new() -> Self {
        Self {
            w: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            b: [
                std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
                std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
                std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
                std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
                std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
            ],
        }
    }

    #[inline]
    fn load(&self) -> (f32, [f32; 5]) {
        use std::sync::atomic::Ordering::Relaxed;
        let w = f32::from_bits(self.w.load(Relaxed));
        let b = [
            f32::from_bits(self.b[0].load(Relaxed)),
            f32::from_bits(self.b[1].load(Relaxed)),
            f32::from_bits(self.b[2].load(Relaxed)),
            f32::from_bits(self.b[3].load(Relaxed)),
            f32::from_bits(self.b[4].load(Relaxed)),
        ];
        (w, b)
    }

    fn store(&self, w: f32, b: [f32; 5]) {
        use std::sync::atomic::Ordering::Relaxed;
        self.w.store(w.to_bits(), Relaxed);
        for i in 0..5 {
            self.b[i].store(b[i].to_bits(), Relaxed);
        }
    }
}

static ONLINE_PARAMS: OnlineParams = OnlineParams::new();

const ONLINE_RING_CAP: usize = 512;
const ONLINE_REFIT_EVERY: usize = 64;

struct OnlineCalibState {
    ring: Vec<(u8, f32, u8)>,
    cursor: usize,
    since_refit: usize,
    w: f32,
    b: [f32; 5],
}

impl OnlineCalibState {
    fn new() -> Self {
        Self {
            ring: Vec::with_capacity(ONLINE_RING_CAP),
            cursor: 0,
            since_refit: 0,
            w: 1.0,
            b: [0.0; 5],
        }
    }

    fn push(&mut self, pos: u8, z0: f32, accepted: bool) {
        if !z0.is_finite() {
            return;
        }
        let sample = (pos.min(4), z0.clamp(-10.0, 10.0), u8::from(accepted));
        if self.ring.len() < ONLINE_RING_CAP {
            self.ring.push(sample);
        } else {
            self.ring[self.cursor] = sample;
            self.cursor = (self.cursor + 1) % ONLINE_RING_CAP;
        }
        self.since_refit += 1;
        if self.ring.len() >= ONLINE_REFIT_EVERY && self.since_refit >= ONLINE_REFIT_EVERY {
            self.since_refit = 0;
            self.refit_irls();
        }
    }

    /// 4-iteration ridge-regularized 6-parameter Newton-IRLS fit for
    /// `logit(P(y=1 | z0, pos)) = w * z0 + b[pos]` anchored to `(w=1.0, b=0.0)`.
    fn refit_irls(&mut self) {
        const LAMBDA_W: f64 = 24.0;
        const LAMBDA_B: f64 = 10.0;
        let mut theta = [
            self.w as f64,
            self.b[0] as f64,
            self.b[1] as f64,
            self.b[2] as f64,
            self.b[3] as f64,
            self.b[4] as f64,
        ];
        for _ in 0..4 {
            let mut g = [0.0f64; 6];
            let mut h = [[0.0f64; 6]; 6];
            g[0] = -LAMBDA_W * (theta[0] - 1.0);
            h[0][0] = LAMBDA_W;
            for p in 0..5 {
                g[1 + p] = -LAMBDA_B * theta[1 + p];
                h[1 + p][1 + p] = LAMBDA_B;
            }
            for &(pos, z0_f, y_u) in &self.ring {
                let p_idx = pos as usize;
                let z0 = z0_f as f64;
                let y = y_u as f64;
                let eta = (theta[0] * z0 + theta[1 + p_idx]).clamp(-16.0, 16.0);
                let prob = 1.0 / (1.0 + (-eta).exp());
                let diff = y - prob;
                let wt = (prob * (1.0 - prob)).max(1e-6);
                g[0] += diff * z0;
                g[1 + p_idx] += diff;
                h[0][0] += wt * z0 * z0;
                h[0][1 + p_idx] += wt * z0;
                h[1 + p_idx][0] += wt * z0;
                h[1 + p_idx][1 + p_idx] += wt;
            }
            let Some(delta) = solve_6x6(h, g) else {
                break;
            };
            theta[0] = (theta[0] + delta[0].clamp(-0.35, 0.35)).clamp(0.45, 2.0);
            for p in 0..5 {
                theta[1 + p] = (theta[1 + p] + delta[1 + p].clamp(-0.6, 0.6)).clamp(-2.5, 2.5);
            }
        }
        self.w = theta[0] as f32;
        for p in 0..5 {
            self.b[p] = theta[1 + p] as f32;
        }
    }
}

fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if max_v < 1e-12 || !max_v.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..6 {
            let f = a[r][col] / diag;
            if f == 0.0 {
                continue;
            }
            for c in col..6 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 6];
    for r in (0..6).rev() {
        let mut s = b[r];
        for c in (r + 1)..6 {
            s -= a[r][c] * x[c];
        }
        let v = s / a[r][r];
        if !v.is_finite() {
            return None;
        }
        x[r] = v;
    }
    Some(x)
}

fn online_state() -> &'static std::sync::Mutex<OnlineCalibState> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<OnlineCalibState>> =
        std::sync::OnceLock::new();
    STATE.get_or_init(|| std::sync::Mutex::new(OnlineCalibState::new()))
}

/// Record one single-sequence on-policy verify outcome for online IRLS calibration
/// (`raw_feats` are raw GPU confidence features before `calibrate_conf_logit`).
/// Only drafts `0..=num_accepted` are observed conditional on prior acceptance.
pub fn record_single_verify(raw_feats: &[f32], num_accepted: usize) {
    if !conf_calib_enabled() || !online_calib_enabled() || raw_feats.is_empty() {
        return;
    }
    let mut st = online_state().lock().expect("dsv41 online calibrator");
    let obs = (num_accepted + 1).min(raw_feats.len());
    for (j, &feat) in raw_feats.iter().take(obs).enumerate() {
        let z0 = static_conf_logit(j, feat);
        st.push(j.min(4) as u8, z0, j < num_accepted);
    }
    ONLINE_PARAMS.store(st.w, st.b);
}

/// Record one batched-verify sequence's on-policy outcome for online IRLS calibration
/// (`lps` are per-draft log-probabilities emitted by `draft_batch`; copy drafts `> 0.0`
/// are skipped). Only drafts `0..=num_accepted` (clamped by `live_limit`) are observed.
pub fn record_batch_verify_lps(lps: &[f32], live_limit: usize, num_accepted: usize) {
    if !conf_calib_enabled() || !online_calib_enabled() || lps.is_empty() || live_limit == 0 {
        return;
    }
    let (cur_w, cur_b) = ONLINE_PARAMS.load();
    let inv_w = 1.0 / cur_w.max(0.25);
    let obs = (num_accepted + 1).min(live_limit).min(lps.len());
    let mut st = online_state().lock().expect("dsv41 online calibrator");
    for (j, &lp) in lps.iter().take(obs).enumerate() {
        if lp > 0.0 || !lp.is_finite() {
            continue;
        }
        let p = lp.exp().clamp(1e-4, 1.0 - 1e-4);
        let z_cal = (p / (1.0 - p)).ln();
        let z0 = (z_cal - cur_b[j.min(4)]) * inv_w;
        st.push(j.min(4) as u8, z0, j < num_accepted);
    }
    ONLINE_PARAMS.store(st.w, st.b);
}

/// Apply empirical per-position log-odds calibration + online Newton-IRLS residual
/// adjustment to a DSpark confidence feature at 0-based draft position `pos`.
#[inline]
pub fn calibrate_conf_logit(pos: usize, feat: f32) -> f32 {
    let z0 = static_conf_logit(pos, feat);
    if !conf_calib_enabled() || !online_calib_enabled() {
        return z0;
    }
    let (w, b) = ONLINE_PARAMS.load();
    w * z0 + b[pos.min(4)]
}

/// Default `(base_ms, row_ms)` for closed-form expected-throughput gating
/// (`gate_choice`), overrideable via `ATLAS_DSV41_GATE_MS=base,row`.
const DEFAULT_BASE_MS: f32 = 24.0;
const DEFAULT_ROW_MS: f32 = 2.2;

fn gate_params() -> (f32, f32) {
    static PARAMS: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *PARAMS.get_or_init(|| {
        std::env::var("ATLAS_DSV41_GATE_MS")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse::<f32>().ok()?, b.trim().parse::<f32>().ok()?))
            })
            .filter(|&(a, b)| a > 0.0 && b > 0.0)
            .unwrap_or((DEFAULT_BASE_MS, DEFAULT_ROW_MS))
    })
}

fn floor_override() -> Option<f32> {
    static SAID: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *SAID.get_or_init(|| {
        std::env::var("ATLAS_DSV41_DRAFT_FLOOR")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

/// How many drafts to verify by maximizing exact expected throughput:
/// `argmax_{k in 0..=most} (1 + sum_{j<k} S_j) / (base_ms + row_ms * k^0.84)`,
/// where `S_j = prod_{i<=j} sigmoid(confidence[i])`.
pub fn worth_rate(confidence: &[f32], most: usize, base_ms: f32, row_ms: f32) -> usize {
    let limit = confidence.len().min(most);
    let mut best_k = 0usize;
    let mut best_rate = 1.0f32 / base_ms;
    let mut survives = 1.0f32;
    let mut exp_tokens = 1.0f32;
    for (i, &logit) in confidence.iter().take(limit).enumerate() {
        survives *= 1.0 / (1.0 + (-logit).exp());
        exp_tokens += survives;
        let k = i + 1;
        let rate = exp_tokens / (base_ms + row_ms * (k as f32).powf(0.84));
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

/// Expected tokens `1 + sum_{j<keep} S_j` and cumulative survival `S_{keep}`
/// after keeping `keep` drafts with per-step confidence logits `confidence`.
pub fn chain_prefix_stats(confidence: &[f32], keep: usize) -> (f32, f32) {
    let mut survives = 1.0f32;
    let mut exp_tokens = 1.0f32;
    for &logit in confidence.iter().take(keep) {
        survives *= 1.0 / (1.0 + (-logit).exp());
        exp_tokens += survives;
    }
    (exp_tokens, survives)
}

/// Optimal suffix extension `(keep_extra, new_exp_tok, new_surv)` continuing
/// from an already-selected prefix of `prefix_len` drafts (`prefix_exp_tok`,
/// `prefix_surv`) under the same concave verify-cost model as [`worth_rate`].
pub fn worth_rate_suffix(
    prefix_exp_tok: f32,
    prefix_surv: f32,
    prefix_len: usize,
    suffix_conf: &[f32],
    most_extra: usize,
    base_ms: f32,
    row_ms: f32,
) -> (usize, f32, f32) {
    let limit = suffix_conf.len().min(most_extra);
    let mut best_extra = 0usize;
    let mut best_exp = prefix_exp_tok;
    let mut best_surv = prefix_surv;
    let base_cost = base_ms + row_ms * (prefix_len as f32).powf(0.84);
    let mut best_rate = prefix_exp_tok / base_cost;
    let mut survives = prefix_surv;
    let mut exp_tokens = prefix_exp_tok;
    for (i, &logit) in suffix_conf.iter().take(limit).enumerate() {
        survives *= 1.0 / (1.0 + (-logit).exp());
        exp_tokens += survives;
        let extra = i + 1;
        let k = prefix_len + extra;
        let rate = exp_tokens / (base_ms + row_ms * (k as f32).powf(0.84));
        if rate > best_rate {
            best_rate = rate;
            best_extra = extra;
            best_exp = exp_tokens;
            best_surv = survives;
        }
    }
    (best_extra, best_exp, best_surv)
}

/// Gate chained Pass #2/#3 suffix drafts continuing from a committed prefix.
pub fn gate_suffix_choice(
    prefix_exp_tok: f32,
    prefix_surv: f32,
    prefix_len: usize,
    suffix_conf: &[f32],
    most_extra: usize,
) -> (usize, f32, f32) {
    let cal: Vec<f32> = suffix_conf
        .iter()
        .take(most_extra)
        .enumerate()
        .map(|(j, &z)| calibrate_conf_logit(j, z))
        .collect();
    if let Some(floor) = floor_override() {
        let mut survives = prefix_surv;
        let mut exp_tokens = prefix_exp_tok;
        let mut keep = 0usize;
        for &logit in &cal {
            let next_s = survives * (1.0 / (1.0 + (-logit).exp()));
            if next_s < floor {
                break;
            }
            survives = next_s;
            exp_tokens += survives;
            keep += 1;
        }
        return (keep, exp_tokens, survives);
    }
    let (base_ms, row_ms) = gate_params();
    worth_rate_suffix(
        prefix_exp_tok,
        prefix_surv,
        prefix_len,
        &cal,
        most_extra,
        base_ms,
        row_ms,
    )
}

/// Choose draft count using `ATLAS_DSV41_DRAFT_FLOOR` if explicitly set, or
/// exact batch-aware expected-throughput gating (`worth_rate`) otherwise.
///
/// At `batch == 1`, verify cost grows linearly (`base_ms + k * row_ms`).
/// At `batch >= 2`, sequences share dense weights and the MoE expert union
/// grows sublinearly (`r^0.85`), so marginal draft cost is much lower than
/// `B * row_ms` (`wide64`: ~1.2–1.5 ms/row vs ~2.8 ms/row at `B == 1`).
pub fn gate_choice(confidence: &[f32], most: usize, batch: usize) -> usize {
    if let Some(floor) = floor_override() {
        return worth(confidence, floor, most);
    }
    let (base_ms, row_ms) = gate_params();
    let min_k = usize::from(most > 0 && !confidence.is_empty());
    let cal: Vec<f32> = confidence
        .iter()
        .enumerate()
        .map(|(j, &z)| calibrate_conf_logit(j, z))
        .collect();
    if batch <= 1 {
        return worth_rate(&cal, most, base_ms, row_ms).max(min_k);
    }
    let b = batch as f32;
    let batch_base = base_ms * (1.0 + 0.35 * (b - 1.0));
    let batch_row = row_ms * b.powf(0.45);
    worth_rate(&cal, most, batch_base, batch_row).max(min_k)
}

/// How many of a pass's drafts to verify: while the chance that a draft
/// and all before it are accepted stays at `floor` or above, and at most
/// `most`. A verified row costs a row of the model, and a refused one buys
/// nothing.
pub fn worth(confidence: &[f32], floor: f32, most: usize) -> usize {
    let mut survives = 1.0f32;
    confidence
        .iter()
        .take(most)
        .take_while(|&&logit| {
            survives *= 1.0 / (1.0 + (-logit).exp());
            survives >= floor
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::{HostHead, worth, worth_rate};

    /// BF16 bits of a value BF16 holds exactly.
    fn bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    /// Three tokens of rank 2 and hidden 2.
    fn head() -> HostHead {
        let embed = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]];
        let flat = embed.iter().flatten().map(|&v| bf16(v)).collect();
        HostHead::new(flat, 2, vec![1.0, 0.0, 0.5, -3.0], 2)
    }

    #[test]
    fn a_drafts_confidence_reads_its_row_and_the_token_before() {
        let x: Vec<u16> = [2.0, 9.0, 1.0, 9.0, 4.0, 9.0].map(bf16).to_vec();
        // x . [1, 0], and the embedding of the token before . [0.5, -3]:
        // token 0 before the first draft, then drafts 1 and 2.
        assert_eq!(
            head().confidence(0, &[1, 2, 0], &x),
            vec![2.0 + 0.5, 1.0 - 3.0, 4.0 + 1.0 - 6.0]
        );
    }

    #[test]
    fn confidence_ends_where_a_token_or_a_row_is_missing() {
        let x: Vec<u16> = [0.0; 4].map(bf16).to_vec();
        // Two rows of x for three drafts.
        assert_eq!(head().confidence(0, &[1, 2, 0], &x).len(), 2);
        // The second draft follows a token the head does not hold.
        assert_eq!(head().confidence(0, &[9, 1], &x).len(), 1);
        assert!(head().confidence(9, &[1], &x).is_empty());
    }

    #[test]
    fn drafts_are_verified_while_they_are_likely_to_stand() {
        // Chances 0.88, 0.73, 0.5: together 0.88, 0.64, 0.32.
        let confidence = [2.0, 1.0, 0.0, 5.0];
        assert_eq!(worth(&confidence, 0.5, 5), 2);
        assert_eq!(worth(&confidence, 0.3, 5), 4);
        assert_eq!(worth(&confidence, 0.3, 3), 3);
        assert_eq!(worth(&confidence, 0.9, 5), 0);
        assert_eq!(worth(&[], 0.1, 5), 0);
    }

    #[test]
    fn expected_rate_gate_adapts_cutoff_to_cumulative_survival() {
        // High survival: strong drafts kept, low marginal tail (p=0.27) dropped at TP=4 curve.
        assert_eq!(worth_rate(&[4.0, 4.0, 4.0, -1.0], 4, 14.5, 3.3), 3);
        // Low survival: weak first draft (p=0.10 < 3.3/14.5=0.23) rejected; p=0.35 kept.
        assert_eq!(worth_rate(&[-2.2], 4, 14.5, 3.3), 0);
        assert_eq!(worth_rate(&[-0.6], 4, 14.5, 3.3), 1);
        // Strong 7-draft chain keeps all 7.
        assert_eq!(worth_rate(&[3.0; 7], 7, 14.5, 3.3), 7);
    }

    #[test]
    fn suffix_rate_gate_extends_hot_chains_and_stops_on_cliff() {
        use super::{chain_prefix_stats, worth_rate_suffix};
        let (exp5, surv5) = chain_prefix_stats(&[3.0; 5], 5);
        assert!(surv5 > 0.75);
        // Hot suffix: keeps all 5 extra drafts (5 -> 10).
        let (extra, exp10, surv10) = worth_rate_suffix(exp5, surv5, 5, &[3.0; 5], 5, 30.0, 2.0);
        assert_eq!(extra, 5);
        assert!(exp10 > exp5 + 3.0);
        assert!(surv10 > 0.55);
        // Cliff after 2 strong suffix tokens: keeps exactly 2 (5 -> 7).
        let (extra2, _, _) =
            worth_rate_suffix(exp5, surv5, 5, &[3.0, 3.0, -3.0, 3.0, 3.0], 5, 30.0, 2.0);
        assert_eq!(extra2, 2);
        // Cold prefix: rejects suffix cleanly.
        let (extra0, _, _) = worth_rate_suffix(2.0, 0.05, 5, &[3.0; 5], 5, 30.0, 2.0);
        assert_eq!(extra0, 0);
    }

    #[test]
    fn online_irls_calibrator_tracks_systematic_acceptance_shift() {
        let mut st = super::OnlineCalibState::new();
        // True acceptance is shifted +1.2 logits above prior (`z_true = z0 + 1.2`).
        for i in 0..256 {
            let pos = (i % 5) as u8;
            let z0 = -1.5 + ((i % 7) as f32) * 0.4;
            let p_true = 1.0 / (1.0 + (-(z0 + 1.2)).exp());
            let accepted = ((i * 37) % 100) as f32 / 100.0 < p_true;
            st.push(pos, z0, accepted);
        }
        let avg_b: f32 = st.b.iter().sum::<f32>() / 5.0;
        assert!(
            avg_b > 0.5 && avg_b < 1.8 && st.w > 0.5 && st.w < 1.8,
            "expected positive bias shift ~+1.2, got w={} b={:?}",
            st.w,
            st.b
        );
    }
}
