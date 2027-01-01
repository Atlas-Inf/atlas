// SPDX-License-Identifier: AGPL-3.0-only
//! Shared verification for static and continuously admitted requests. Prefill in reverse
//! order using the original graphs. Retire finished slots without moving
//! caches or executing dummy rows. One CUDA graph per live width and regime.
use super::*;
use suffix::SuffixCache;

pub(super) fn emit(lane: usize, chunk: &[u32]) {
    println!("{}", json!({"lane":lane,"chunk":chunk}));
}

const DRAFT_OFF_BYTES: usize = 128 * 4;
const OUT_OFF_BYTES: usize = 256 * 4;
const HIST_CAP: usize = 4096;

fn mtp_k_limit() -> usize {
    std::env::var("NANO_MTP_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(7, |k| k.min(7))
}

fn mtp_adaptive() -> bool {
    match std::env::var("NANO_MTP_ADAPT").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => std::env::var_os("NANO_MTP_K").is_none(),
    }
}

fn mtp_tree_enabled(strict: bool) -> bool {
    match std::env::var("NANO_MTP_TREE").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => strict || mtp_tree_spec_override().is_some(),
    }
}

fn mtp_tree_spec_override() -> Option<(usize, usize, usize)> {
    let raw = std::env::var("NANO_MTP_TREE_SPEC").ok()?;
    let parts: Vec<usize> = raw
        .split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .collect();
    if parts.len() == 3 {
        let (b, d, s) = (parts[0], parts[1], parts[2]);
        if (1..=2).contains(&b) && (1..=7).contains(&d) && (3..=16).contains(&s) {
            return Some((b, d, s));
        }
    }
    None
}

fn df2_greedy_enabled() -> bool {
    std::env::var("NANO_DF2_GREEDY").as_deref() != Ok("0")
}

fn df2_adapt_greedy_enabled() -> bool {
    std::env::var("NANO_DF2_ADAPT_GREEDY").as_deref() != Ok("0")
}

const MTP_TREE_TAG: u16 = 0x1000;

fn mtp_tree_mode(beam_w: usize, depth: usize, s: usize) -> u16 {
    MTP_TREE_TAG | ((beam_w as u16) << 8) | ((depth as u16) << 4) | ((s - 1) as u16)
}

fn decode_mtp_tree_mode(mode: u16) -> Option<(u32, u32, u32)> {
    if (mode & 0xF000) == MTP_TREE_TAG {
        let b = u32::from((mode >> 8) & 0xF);
        let d = u32::from((mode >> 4) & 0xF);
        let s = u32::from(mode & 0xF) + 1;
        Some((b, d, s))
    } else {
        None
    }
}

fn suffix_enabled() -> bool {
    std::env::var("NANO_SUFFIX").as_deref() != Ok("0")
}

fn hybrid_enabled() -> bool {
    suffix_enabled() && std::env::var("NANO_MTP_HYBRID").as_deref() == Ok("1")
}

fn mtp_batch_k(n: usize, strict: bool, has_e3: bool) -> usize {
    if n == 2 {
        std::env::var("NANO_MTP_C2_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if has_e3 { 3 } else { 2 })
            .clamp(1, 3)
    } else if n <= 4 {
        std::env::var("NANO_MTP_C4_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 3)
    } else if n <= 8 {
        std::env::var("NANO_MTP_C8_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if strict { 2 } else { 1 })
            .clamp(1, 3)
    } else {
        1
    }
}

fn df2_batch_k(n: usize) -> usize {
    if n == 2 {
        std::env::var("NANO_DF2_BATCH_C2_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 7)
    } else if n <= 4 {
        std::env::var("NANO_DF2_BATCH_C4_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 7)
    } else {
        std::env::var("NANO_DF2_BATCH_C8_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 7)
    }
}

impl Engine<'_> {
    fn verify_df2_lanes_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(n)?;
        stage(
            "nano_lanes_pack_suffix_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k, 0],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, k)
    }
    fn verify_df2_tree(&self, indexed: bool, s: u32, sample: bool) -> Result<()> {
        let g = self.gpu;
        let df2 = self
            .dflash2
            .as_ref()
            .context("verify_df2_tree without dflash2")?;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_tree_pack",
            1,
            1,
            32,
            &[self.token(), self.pos(), self.tree_meta],
            &[s],
        )?;
        self.trunk(s, indexed)?;
        if sample {
            self.score_df2_tree_sample(s, self.tree_meta, df2.spec_buf, self.win_path)?;
        } else {
            self.score(0, s, true, VOCAB, false)?;
            stage(
                "nano_tree_pick_greedy",
                1,
                1,
                32,
                &[self.token(), self.pos(), self.tree_meta, self.win_path],
                &[s],
            )?;
        }
        stage(
            "nano_tree_commit_snap",
            256,
            1,
            256,
            &[
                self.recurrent,
                self.saved,
                self.k_snap,
                self.win_path,
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        stage(
            if self.fp8_kv {
                "nano_tree_commit_kv_fp8"
            } else {
                "nano_tree_commit_kv"
            },
            8,
            16,
            256,
            &[self.kv, self.tree_kv, self.pos(), self.win_path, self.token()],
            &[self.cap],
        )?;
        launch(
            g,
            "dflash2_nano",
            "df2_gather_taps",
            [16, 5, 1],
            256,
            &[df2.tap_buf, self.win_path, self.token()],
            &[],
        )?;
        // Prime P-1 (prev[slot], anchor) AND P..P+a-1 in one prime(s) pass,
        // eliminating the separate prime(1) launch while keeping MTP layer-0 KV 100% synced.
        stage(
            "nano_tree_prep_prime_all",
            1,
            1,
            256,
            &[
                self.mtp_hidden_src(),
                self.slot(25),
                self.slot(18),
                self.token(),
                self.pos(),
                self.win_path,
            ],
            &[s],
        )?;
        self.prime_from(self.slot(18), s)
    }

    /// In-graph Dynamic Beam Tree-MTP (single-lane greedy, B in 1..=2, D in 1..=7, S in 3..=16).
    fn verify_mtp_tree(&mut self, indexed: bool, beam_w: u32, depth: u32, s: u32) -> Result<()> {
        let g = self.gpu;
        let top_ids = self.mtp_tree_buf.offset(384 * 4);
        let top_probs = self.mtp_tree_buf.offset(448 * 4);
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        // Step 0: m=1 normal MTP write into permanent mtp_kv[P-1].
        self.tree_mode = false;
        self.tree_kv_off = 0;
        stage(
            "nano_lanes_input",
            1,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.draft_step_topk(indexed, 196608, 1, top_ids, top_probs)?;
        let next_beam = if depth > 1 { beam_w } else { 0 };
        stage(
            "nano_mtp_tree_step_init",
            1,
            1,
            256,
            &[
                self.slot(2),
                self.token(),
                self.pos(),
                self.mtp_tree_buf,
                self.tree_meta,
            ],
            &[next_beam],
        )?;
        for step_idx in 1..depth {
            self.tree_mode = true;
            self.tree_kv_off = (step_idx - 1) * beam_w;
            self.draft_step_topk(indexed, 65536, beam_w, top_ids, top_probs)?;
            let expand_next = u32::from(step_idx + 1 < depth);
            stage(
                "nano_mtp_tree_step_advance",
                1,
                1,
                256,
                &[
                    self.slot(2),
                    self.token(),
                    self.pos(),
                    self.mtp_tree_buf,
                    self.tree_meta,
                ],
                &[beam_w, step_idx, expand_next],
            )?;
        }
        let advance_p = u32::from(depth == 1);
        stage(
            "nano_mtp_tree_build_final",
            1,
            1,
            32,
            &[self.token(), self.pos(), self.mtp_tree_buf, self.tree_meta],
            &[s, advance_p],
        )?;
        self.tree_mode = true;
        self.tree_kv_off = 0;
        self.trunk(s, indexed)?;
        self.score(0, s, true, VOCAB, false)?;
        stage(
            "nano_tree_pick_greedy",
            1,
            1,
            32,
            &[self.token(), self.pos(), self.tree_meta, self.win_path],
            &[s],
        )?;
        stage(
            "nano_tree_commit_snap",
            256,
            1,
            256,
            &[
                self.recurrent,
                self.saved,
                self.k_snap,
                self.win_path,
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        stage(
            if self.fp8_kv {
                "nano_tree_commit_kv_fp8"
            } else {
                "nano_tree_commit_kv"
            },
            8,
            16,
            256,
            &[self.kv, self.tree_kv, self.pos(), self.win_path, self.token()],
            &[self.cap],
        )?;
        let prime_k = depth.min(s - 1);
        stage(
            "nano_tree_prep_prime",
            1,
            1,
            256,
            &[
                self.mtp_hidden_src(),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
                self.win_path,
            ],
            &[prime_k + 1],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            prime_k as usize * 6144,
            g.default_stream(),
        )?;
        self.tree_mode = false;
        self.tree_kv_off = 0;
        self.prime(prime_k)
    }

    fn verify_df2_sample_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let s = k + 1;
        let spec_buf = self
            .dflash2
            .as_ref()
            .context("verify_df2_sample_k without dflash2")?
            .spec_buf;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            1,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(1)?;
        stage(
            "nano_lanes_pack_df2",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[k],
        )?;
        self.trunk(s, indexed)?;
        self.score_df2_spec_sample(k, spec_buf)?;
        stage(
            "nano_lanes_commit_snap",
            256,
            1,
            256,
            &[
                self.recurrent,
                self.saved,
                self.k_snap,
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        stage(
            "nano_df2_prep_prime",
            1,
            1,
            256,
            &[
                self.mtp_hidden_src(),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
            ],
            &[k],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            k as usize * 6144,
            g.default_stream(),
        )?;
        self.prime(k)
    }

    fn verify_df2_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let s = k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            1,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(1)?;
        stage(
            "nano_lanes_pack_df2",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[k],
        )?;
        self.trunk(s, indexed)?;
        self.score(0, s, true, VOCAB, false)?;
        stage(
            "nano_lanes_pick_df2",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[k],
        )?;
        stage(
            "nano_lanes_commit_snap",
            256,
            1,
            256,
            &[
                self.recurrent,
                self.saved,
                self.k_snap,
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        stage(
            "nano_df2_prep_prime",
            1,
            1,
            256,
            &[
                self.mtp_hidden_src(),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
            ],
            &[k],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            k as usize * 6144,
            g.default_stream(),
        )?;
        self.prime(k)
    }

    fn verify_lanes_commit_and_prime(&self, n: u32, k: u32) -> Result<()> {
        let g = self.gpu;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_pick_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k],
        )?;
        stage(
            "nano_lanes_commit_snap",
            256,
            n,
            256,
            &[
                self.recurrent,
                self.saved,
                self.k_snap,
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        stage(
            "nano_lanes_hidden_k",
            n,
            1,
            256,
            &[
                self.mtp_hidden_src(),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
            ],
            &[k],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            (n * k) as usize * 6144,
            g.default_stream(),
        )?;
        self.prime(n * k)
    }

    fn verify_lanes_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        for step_idx in 0..k {
            let dv = if step_idx == 0 { 196608 } else { 65536 };
            self.draft_step(indexed, dv)?;
            if step_idx + 1 < k {
                stage(
                    "nano_lanes_draft_next",
                    1,
                    1,
                    32,
                    &[self.token(), self.pos()],
                    &[n, step_idx],
                )?;
            }
        }
        stage(
            "nano_lanes_pack_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, k)
    }

    /// Tier-0 zero-draft suffix bypass: skips all MTP draft passes, primes position `pos-1`
    /// in MTP KV so contiguity is preserved, then target-verifies `k` host-proposed suffix tokens.
    fn verify_lanes_suffix_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(n)?;
        stage(
            "nano_lanes_pack_suffix_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k, 0],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, k)
    }

    /// Tier-1 hybrid MTP + in-graph GPU suffix tail extension: runs `draft_k` (2 or 3) MTP
    /// steps, scans each lane's recent 4K token history on GPU (~3 us) to append up to
    /// `total_k - draft_k` free suffix tokens, then verifies all `total_k + 1` rows in one pass.
    fn verify_lanes_hybrid_k(&self, indexed: bool, draft_k: u32, total_k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = total_k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        for step_idx in 0..draft_k {
            let dv = if step_idx == 0 { 196608 } else { 65536 };
            self.draft_step(indexed, dv)?;
            if step_idx + 1 < draft_k {
                stage(
                    "nano_lanes_draft_next",
                    1,
                    1,
                    32,
                    &[self.token(), self.pos()],
                    &[n, step_idx],
                )?;
            }
        }
        stage(
            "nano_lanes_extend_suffix_k",
            n,
            1,
            256,
            &[self.token(), self.pos(), self.hist_toks, self.hist_lens],
            &[draft_k, total_k],
        )?;
        stage(
            "nano_lanes_pack_suffix_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, total_k, draft_k - 1],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, total_k)
    }

    fn verify_lanes(&self, indexed: bool) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let stage = |name, blocks, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, 1, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.draft(indexed)?;
        stage("nano_lanes_pair", 1, 32, &[self.token(), self.pos()], &[n])?;
        self.trunk(n * 2, indexed)?;
        self.score(0, n * 2, true, VOCAB, false)?;
        stage("nano_lanes_pick", 1, 32, &[self.token(), self.pos()], &[n])?;
        stage(
            "nano_lanes_hidden",
            n,
            256,
            &[
                self.mtp_hidden_src(),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            n as usize * 6144,
            g.default_stream(),
        )?;
        // The next draft replaces this slot on a miss. Prior positions
        // are immutable. No rejected proposal can enter the visible prefix.
        self.prime(n)
    }

    fn verify_lanes_direct(&self, indexed: bool, sample: bool) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let stage = |name, blocks, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, 1, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(n)?;
        stage("nano_lanes_step1", 1, 32, &[self.token(), self.pos()], &[n])?;
        self.trunk(n, indexed)?;
        if sample {
            self.score_sample(0, n)?;
        } else {
            self.score(0, n, true, VOCAB, false)?;
        }
        stage(
            "nano_lanes_save_hidden",
            n,
            256,
            &[self.mtp_hidden_src(), self.slot(25), self.pos()],
            &[],
        )
    }
    /// CUDA-graphable 1-token-per-lane prompt-end / warm-replay pass (`p[0] = -1, step = 1`).
    /// Replaces ungraphed `run_packed` (`seg_count = 1`) for `ready.len() <= 8`, cutting
    /// 32K warm replay from ~24 ms (prefill kernels + eager launches) to ~11 ms (0.01 s).
    pub(super) fn verify_prompt_end(&self, indexed: bool, sample: bool) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        self.trunk(n, indexed)?;
        if sample {
            self.score_sample(0, n)?;
        } else {
            self.score(0, n, true, VOCAB, false)?;
        }
        launch(
            g,
            "nano",
            "nano_lanes_save_hidden",
            [n, 1, 1],
            256,
            &[self.mtp_hidden_src(), self.slot(25), self.pos()],
            &[],
        )
    }
}

pub(super) struct Lane {
    pub(super) req: Request,
    pub(super) ids: Vec<u32>,
    pub(super) ttft: f64,
    pub(super) end: f64,
    pub(super) drafted: usize,
    pub(super) accepted: usize,
    pub(super) parity: u8,
    pub(super) mtp_k: usize,
    pub(super) streak: u8,
    pub(super) miss_streak: u8,
    pub(super) suffix: SuffixCache,
    pub(super) suffix_cooldown: u8,
    pub(super) hist_synced: usize,
    pub(super) df2_ema: f32,
    pub(super) acc_ema: f32,
    pub(super) tri_ema: f32,
    pub(super) use_df2_greedy: bool,
}

impl Lane {
    pub(super) fn new(req: Request, ids: Vec<u32>, ttft: f64) -> Self {
        let mut suffix = SuffixCache::from_prompt(&req.ids);
        for &tok in &ids {
            suffix.push(tok);
        }
        Self {
            req,
            ids,
            ttft,
            end: ttft,
            drafted: 0,
            accepted: 0,
            parity: 0,
            mtp_k: 3,
            streak: 0,
            miss_streak: 0,
            suffix,
            suffix_cooldown: 0,
            hist_synced: 0,
            df2_ema: 2.5,
            acc_ema: 1.60,
            tri_ema: 2.50,
            use_df2_greedy: false,
        }
    }

    #[inline]
    pub(super) fn push_token(&mut self, tok: u32) {
        self.ids.push(tok);
        self.suffix.push(tok);
    }

    pub(super) fn active(&self) -> bool {
        self.ids.len() < self.req.max_tokens && self.ids.last() != Some(&self.req.eos)
    }

    fn position(&self) -> usize {
        self.req.ids.len() + self.ids.len() - 1
    }

    fn sync_device_hist(
        &mut self,
        gpu: &dyn GpuBackend,
        hist_toks: P,
        hist_lens: P,
        slot: usize,
    ) -> Result<()> {
        if hist_toks.0 == 0 {
            return Ok(());
        }
        let tail = self.suffix.tail_slice(HIST_CAP);
        let cur_len = tail.len();
        if cur_len == 0 {
            return Ok(());
        }
        let base = hist_toks.offset(slot * HIST_CAP * 4);
        let need_full = self.hist_synced == 0
            || cur_len < self.hist_synced
            || (cur_len == HIST_CAP && self.hist_synced >= HIST_CAP);
        if need_full {
            // Re-upload full tail on first use or every 256 tokens once saturated at 4096.
            if self.hist_synced == 0 || cur_len < self.hist_synced || self.ids.len() % 256 < 8 {
                let bytes: Vec<u8> = tail.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.copy_h2d(&bytes, base)?;
                gpu.copy_h2d(&(cur_len as u32).to_le_bytes(), hist_lens.offset(slot * 4))?;
                self.hist_synced = cur_len;
            }
        } else if cur_len > self.hist_synced {
            let delta = &tail[self.hist_synced..cur_len];
            let bytes: Vec<u8> = delta.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.copy_h2d(&bytes, base.offset(self.hist_synced * 4))?;
            gpu.copy_h2d(&(cur_len as u32).to_le_bytes(), hist_lens.offset(slot * 4))?;
            self.hist_synced = cur_len;
        }
        Ok(())
    }
}

impl Session<'_> {
    pub(super) fn ensure_lane_graph(&mut self, n: usize, indexed: bool, mode: u16) -> Result<Option<GraphHandle>> {
        let g = self.engine.gpu;
        let stream = g.default_stream();
        let prof_all = std::env::var("NANO_PROFILE").as_deref() == Ok("2");
        if g.debug_sync_kernels() || prof_all {
            return Ok(None);
        }
        let key = (n, indexed, mode);
        if let Some(&handle) = self.lane_graphs.get(&key) {
            return Ok(Some(handle));
        }
        let mtp_tree = decode_mtp_tree_mode(mode);
        let step = if let Some((_, _, s)) = mtp_tree {
            s
        } else {
            match mode {
                3..=8 => u32::from(mode),
                11..=16 => u32::from(mode - 8),
                121..=128 => u32::from(mode - 112),
                20 | 21 => 8,
                22 => 4,
                31..=45 => u32::from(mode - 29),
                51..=65 => u32::from(mode - 49),
                71..=85 => u32::from(mode - 69),
                91..=105 => u32::from(mode - 89),
                111..=117 => u32::from(mode - 109),
                1 => 2,
                _ => 1,
            }
        };
        let is_df2_tree = (71..=85).contains(&mode) || (91..=105).contains(&mode);
        let is_df2 = (31..=45).contains(&mode)
            || (51..=65).contains(&mode)
            || is_df2_tree
            || (111..=117).contains(&mode)
            || matches!(mode, 203 | 204)
            || (mode == 2 && self.engine.dflash2.is_some() && n <= dflash2::DF2_BATCH_MAX)
            || (n == 1
                && self.engine.dflash2.is_some()
                && (df2_greedy_enabled() || df2_adapt_greedy_enabled())
                && matches!(mode, 1 | 3..=8 | 11..=16 | 121..=128));
        self.engine.parallel = n as u32;
        self.engine.mtp_step = step;
        self.engine.tree_mode = is_df2_tree;
        self.engine.tree_kv_off = 0;
        if is_df2 {
            self.engine.capture_taps = true;
            self.engine.capture_tap_off = 0;
            self.engine.capture_tap_cnt = step * n as u32;
        }
        let capture = (|| -> Result<GraphHandle> {
            g.begin_capture(stream)?;
            if let Some((b, d, s)) = mtp_tree {
                self.engine.verify_mtp_tree(indexed, b, d, s)?;
            } else {
                match mode {
                    3..=8 => self.engine.verify_lanes_k(indexed, u32::from(mode - 1))?,
                    11..=16 => self.engine.verify_lanes_suffix_k(indexed, u32::from(mode - 9))?,
                    121..=128 => self.engine.verify_df2_k(indexed, u32::from(mode - 113))?,
                    20 => self.engine.verify_lanes_hybrid_k(indexed, 2, 7)?,
                    21 => self.engine.verify_lanes_hybrid_k(indexed, 3, 7)?,
                    22 => self.engine.verify_lanes_hybrid_k(indexed, 2, 3)?,
                    31..=45 => self.engine.verify_df2_k(indexed, u32::from(mode - 30))?,
                    51..=65 => self.engine.verify_df2_sample_k(indexed, u32::from(mode - 50))?,
                    71..=85 => self.engine.verify_df2_tree(indexed, u32::from(mode - 69), false)?,
                    91..=105 => self.engine.verify_df2_tree(indexed, u32::from(mode - 89), true)?,
                    111..=117 => self.engine.verify_df2_lanes_k(indexed, u32::from(mode - 110))?,
                    201 | 203 => self.engine.verify_prompt_end(indexed, false)?,
                    202 | 204 => self.engine.verify_prompt_end(indexed, true)?,
                    1 => self.engine.verify_lanes(indexed)?,
                    2 => self.engine.verify_lanes_direct(indexed, true)?,
                    _ => self.engine.verify_lanes_direct(indexed, false)?,
                }
            }
            g.end_capture(stream)
        })();
        if capture.is_err() {
            g.abort_capture_if_active(stream);
        }
        self.engine.tree_mode = false;
        self.engine.tree_kv_off = 0;
        self.engine.capture_taps = false;
        self.engine.capture_tap_off = 0;
        self.engine.capture_tap_cnt = 0;
        self.engine.parallel = 0;
        self.engine.mtp_step = 1;
        let handle = capture?;
        self.lane_graphs.insert(key, handle);
        Ok(Some(handle))
    }

    pub(super) fn lane_graph(&mut self, n: usize, indexed: bool, mode: u16) -> Result<()> {
        let g = self.engine.gpu;
        let stream = g.default_stream();
        if let Some(handle) = self.ensure_lane_graph(n, indexed, mode)? {
            return g.launch_graph(handle, stream);
        }
        let mtp_tree = decode_mtp_tree_mode(mode);
        let step = if let Some((_, _, s)) = mtp_tree {
            s
        } else {
            match mode {
                3..=8 => u32::from(mode),
                11..=16 => u32::from(mode - 8),
                121..=128 => u32::from(mode - 112),
                20 | 21 => 8,
                22 => 4,
                31..=45 => u32::from(mode - 29),
                51..=65 => u32::from(mode - 49),
                71..=85 => u32::from(mode - 69),
                91..=105 => u32::from(mode - 89),
                111..=117 => u32::from(mode - 109),
                1 => 2,
                _ => 1,
            }
        };
        let is_df2_tree = (71..=85).contains(&mode) || (91..=105).contains(&mode);
        let is_df2 = (31..=45).contains(&mode)
            || (51..=65).contains(&mode)
            || is_df2_tree
            || (111..=117).contains(&mode)
            || matches!(mode, 203 | 204)
            || (mode == 2 && self.engine.dflash2.is_some() && n <= dflash2::DF2_BATCH_MAX)
            || (n == 1
                && self.engine.dflash2.is_some()
                && (df2_greedy_enabled() || df2_adapt_greedy_enabled())
                && matches!(mode, 1 | 3..=8 | 11..=16 | 121..=128));
        self.engine.parallel = n as u32;
        self.engine.mtp_step = step;
        self.engine.tree_mode = is_df2_tree;
        self.engine.tree_kv_off = 0;
        if is_df2 {
            self.engine.capture_taps = true;
            self.engine.capture_tap_off = 0;
            self.engine.capture_tap_cnt = step * n as u32;
        }
        let res = profile::run(step * n as u32, stream, || {
            if let Some((b, d, s)) = mtp_tree {
                return self.engine.verify_mtp_tree(indexed, b, d, s);
            }
            match mode {
                3..=8 => self.engine.verify_lanes_k(indexed, u32::from(mode - 1)),
                11..=16 => self.engine.verify_lanes_suffix_k(indexed, u32::from(mode - 9)),
                121..=128 => self.engine.verify_df2_k(indexed, u32::from(mode - 113)),
                20 => self.engine.verify_lanes_hybrid_k(indexed, 2, 7),
                21 => self.engine.verify_lanes_hybrid_k(indexed, 3, 7),
                22 => self.engine.verify_lanes_hybrid_k(indexed, 2, 3),
                31..=45 => self.engine.verify_df2_k(indexed, u32::from(mode - 30)),
                51..=65 => self.engine.verify_df2_sample_k(indexed, u32::from(mode - 50)),
                71..=85 => self.engine.verify_df2_tree(indexed, u32::from(mode - 69), false),
                91..=105 => self.engine.verify_df2_tree(indexed, u32::from(mode - 89), true),
                111..=117 => self.engine.verify_df2_lanes_k(indexed, u32::from(mode - 110)),
                201 | 203 => self.engine.verify_prompt_end(indexed, false),
                202 | 204 => self.engine.verify_prompt_end(indexed, true),
                1 => self.engine.verify_lanes(indexed),
                2 => self.engine.verify_lanes_direct(indexed, true),
                _ => self.engine.verify_lanes_direct(indexed, false),
            }
        });
        self.engine.tree_mode = false;
        self.engine.tree_kv_off = 0;
        self.engine.capture_taps = false;
        self.engine.capture_tap_off = 0;
        self.engine.capture_tap_cnt = 0;
        self.engine.parallel = 0;
        self.engine.mtp_step = 1;
        res
    }

    pub(super) fn verify_rows(
        &mut self,
        live: &mut [(usize, usize, Instant, &mut Lane)],
    ) -> Result<()> {
        let bank = 9 * self.engine.cap as usize;
        let g = self.engine.gpu;
        let n = live.len();
        let any_sample = live.iter().any(|(_, _, _, l)| l.req.sample.is_some());
        let min_headroom = live
            .iter()
            .map(|(_, _, _, l)| (self.engine.cap as usize).saturating_sub(l.position() + 1))
            .min()
            .unwrap_or(0);
        let max_k = mtp_k_limit();
        let max_rows = 32usize.min(self.engine.width);
        let single = n == 1;
        let adapt = mtp_adaptive() && single;
        let use_suffix = suffix_enabled() && !any_sample && n <= 8 && max_k > 0;

        // </think> (token 35) speculative truncation guard: avoid wasting long draft bursts
        // right across the end-of-reasoning transition where next-token entropy spikes.
        let at_think_end = single && live[0].3.ids.last() == Some(&35);
        // Tier-0 zero-draft consensus suffix bypass (when every live lane has a >=2-token match).
        let mut suffix_bypass_k: usize = 0;
        let mut suffix_drafts: Vec<Vec<u32>> = Vec::new();
        if use_suffix && !at_think_end {
            let max_suf_k = if single {
                15.min(max_rows.saturating_sub(1))
            } else if n <= 4 {
                (max_rows / n).saturating_sub(1).min(5)
            } else {
                (max_rows / n).saturating_sub(1).min(3)
            };
            let max_suf_k = max_suf_k.min(min_headroom);
            if max_suf_k >= 2 && live.iter().all(|(_, _, _, l)| l.suffix_cooldown == 0) {
                let mut all_hit = true;
                let mut min_len = max_suf_k;
                suffix_drafts.reserve(n);
                for (_, _, _, l) in live.iter() {
                    let (prop, mlen) = l.suffix.propose(max_suf_k);
                    let ok = if single {
                        (mlen >= 4 && prop.len() >= 2)
                            || (mlen == 3 && prop.len() >= 3)
                            || (mlen == 2 && prop.len() >= 3)
                    } else {
                        (mlen >= 4 && prop.len() >= 2) || (mlen == 3 && prop.len() >= 3)
                    };
                    if !ok {
                        all_hit = false;
                        break;
                    }
                    min_len = min_len.min(prop.len());
                    suffix_drafts.push(prop);
                }
                if all_hit && min_len >= 2 {
                    suffix_bypass_k = min_len;
                }
            }
        }

        let df2_prof = std::env::var("NANO_DF2_PROFILE").as_deref() == Ok("1");
        let t_df2_propose = if df2_prof { Some(Instant::now()) } else { None };
        let mut is_df2 = false;
        let mut is_df2_batch = false;
        let mut is_df2_sample = false;
        let mut is_df2_tree = false;
        let mut df2_tree_s = 0usize;
        let mut df2_batch_k_used = 0usize;
        let mut df2_drafts: Vec<u32> = Vec::new();
        let suf_min_k = std::env::var("NANO_DF2_SUFFIX_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(5);
        let allow_df2_greedy = (df2_greedy_enabled()
            || (df2_adapt_greedy_enabled() && live[0].3.use_df2_greedy))
            && (suf_min_k == 0 || suffix_bypass_k < suf_min_k);
        if single
            && min_headroom >= 1
            && (live[0].3.req.sample.is_some() || allow_df2_greedy)
            && let Some(df2) = &self.engine.dflash2
        {
            let slot = live[0].0;
            let l = &live[0].3;
            let sample_ok = l.req.sample.is_none() || !self.engine.cert_q.is_null();
            if sample_ok && slot < df2.lane_ctx_len.len() && df2.lane_ctx_len[slot] == l.position()
            {
                let anchor = *l.ids.last().unwrap();
                if df2.tree_rows >= 4 {
                    let base_s = if l.req.sample.is_none()
                        && std::env::var_os("NANO_DF2_TREE").is_none()
                    {
                        if let Some(fixed) = std::env::var("NANO_DF2_GREEDY_S")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                        {
                            fixed
                        } else if df2.adapt_tree {
                            let s_low = std::env::var("NANO_DF2_S_LOW")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(5);
                            let s_mid = std::env::var("NANO_DF2_S_MID")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(8);
                            let s_high = std::env::var("NANO_DF2_S_HIGH")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(16);
                            let mid_ema = std::env::var("NANO_DF2_MID_EMA")
                                .ok()
                                .and_then(|v| v.parse::<f32>().ok())
                                .unwrap_or(2.0);
                            let high_ema = std::env::var("NANO_DF2_HIGH_EMA")
                                .ok()
                                .and_then(|v| v.parse::<f32>().ok())
                                .unwrap_or(3.2);
                            if l.df2_ema >= high_ema {
                                s_high
                            } else if l.df2_ema >= mid_ema {
                                s_mid
                            } else {
                                s_low
                            }
                        } else {
                            8
                        }
                    } else if df2.adapt_tree {
                        if l.df2_ema >= 2.5 {
                            8usize
                        } else {
                            6usize
                        }
                    } else {
                        df2.tree_rows
                    };
                    let want_s = base_s.min(max_rows).min(min_headroom + 1).min(16);
                    let max_d = min_headroom.min(want_s - 1).min(15);
                    if want_s >= 2 && max_d >= 1 {
                        let s = df2.propose_tree(
                            g,
                            self.engine.w.at("tok_embeddings.weight"),
                            self.engine.cert_q,
                            self.engine.cert_scale,
                            self.engine.w.at("output.weight"),
                            self.engine.cert_q4 && !self.engine.cert_dp,
                            slot,
                            anchor,
                            want_s,
                            max_d,
                            l.req.sample.map(|sp| sp[0]),
                            self.engine.tree_meta,
                        )?;
                        df2_tree_s = s;
                        is_df2 = true;
                        is_df2_tree = true;
                        is_df2_sample = l.req.sample.is_some();
                    }
                } else {
                    let want_k = df2
                        .df2_k
                        .min(min_headroom)
                        .min(max_rows.saturating_sub(1))
                        .min(15);
                    if want_k >= 1 {
                        if let Some(sp) = l.req.sample {
                            df2_drafts = df2.propose_stochastic(
                                g,
                                self.engine.w.at("tok_embeddings.weight"),
                                self.engine.cert_q,
                                self.engine.cert_scale,
                                self.engine.w.at("output.weight"),
                                self.engine.cert_q4 && !self.engine.cert_dp,
                                slot,
                                anchor,
                                want_k,
                                sp,
                            )?;
                            is_df2 = true;
                            is_df2_sample = true;
                        } else {
                            let chain = df2.propose_chain(
                                g,
                                self.engine.w.at("tok_embeddings.weight"),
                                self.engine.cert_q,
                                self.engine.cert_scale,
                                self.engine.w.at("output.weight"),
                                self.engine.cert_q4 && !self.engine.cert_dp,
                                slot,
                                anchor,
                                l.req.eos,
                            )?;
                            df2_drafts = chain[..want_k].to_vec();
                            is_df2 = true;
                        }
                    }
                }
            }
        } else if !single
            && !any_sample
            && std::env::var("NANO_DF2_BATCH").as_deref() == Ok("1")
            && min_headroom >= 1
            && let Some(df2) = &self.engine.dflash2
            && n <= df2.batch_max_lanes
        {
            let all_ready = live.iter().all(|(slot, _, _, l)| {
                *slot < df2.lane_ctx_len.len() && df2.lane_ctx_len[*slot] == l.position()
            });
            if all_ready {
                let want_k = df2_batch_k(n)
                    .min(min_headroom)
                    .min((max_rows / n).saturating_sub(1))
                    .min((32 / n).saturating_sub(1))
                    .min(df2.batch_blk.saturating_sub(1))
                    .min(7);
                if want_k >= 1 {
                    let lane_pairs: Vec<(usize, u32)> = live
                        .iter()
                        .map(|(slot, _, _, l)| (*slot, *l.ids.last().unwrap()))
                        .collect();
                    df2.propose_batch_greedy(
                        g,
                        self.engine.w.at("tok_embeddings.weight"),
                        self.engine.cert_q,
                        self.engine.cert_scale,
                        self.engine.w.at("output.weight"),
                        self.engine.cert_q4 && !self.engine.cert_dp,
                        &lane_pairs,
                        want_k,
                        self.engine.token(),
                    )?;
                    df2_batch_k_used = want_k;
                    is_df2_batch = true;
                }
            }
        }

        let mut is_hybrid = false;
        let mut is_mtp_tree = false;
        let mut mtp_tree_depth = 0usize;
        let (target_k, mode): (usize, u16) = if is_df2_batch {
            (df2_batch_k_used, (110 + df2_batch_k_used) as u16)
        } else if is_df2_tree {
            let k = df2_tree_s - 1;
            let m = if is_df2_sample {
                (89 + df2_tree_s) as u16
            } else {
                (69 + df2_tree_s) as u16
            };
            (k, m)
        } else if is_df2 {
            let k = df2_drafts.len();
            let m = if is_df2_sample {
                (50 + k) as u16
            } else {
                (30 + k) as u16
            };
            (k, m)
        } else if any_sample || n > self.mtp_max_lanes || max_k == 0 {
            (0, if any_sample { 2 } else { 0 })
        } else if suffix_bypass_k >= 2 {
            let sm = if single && suffix_bypass_k >= 8 {
                (113 + suffix_bypass_k) as u16
            } else {
                (suffix_bypass_k + 9) as u16
            };
            (suffix_bypass_k, sm)
        } else if single
            && mtp_tree_enabled(self.engine.w.nv4.is_empty())
            && !self.engine.mtp_tree_buf.is_null()
            && min_headroom >= 2
            && max_rows >= 3
        {
            let (b, d, s) = if let Some(spec) = mtp_tree_spec_override() {
                spec
            } else if live[0].3.df2_ema >= 2.65 || live[0].3.streak >= 2 {
                (1, 7, 8)
            } else {
                (2, 3, 8)
            };
            let max_s = max_rows.min(min_headroom + 1).min(16);
            let d = d.min(max_k).clamp(1, 7);
            let max_cands = 1 + 4 + (d - 1) * b * 4;
            let s = s.min(max_s).min(max_cands);
            if s >= 3 {
                is_mtp_tree = true;
                mtp_tree_depth = d;
                (s - 1, mtp_tree_mode(b, d, s))
            } else {
                let k = 1.min(min_headroom);
                (k, k as u16)
            }
        } else if single {
            let mut want = if adapt {
                live[0].3.mtp_k.clamp(1, max_k)
            } else {
                max_k
            };
            if at_think_end {
                want = want.min(2);
            }
            // Tier-1 in-graph hybrid: when adaptive depth reaches >= 3 (or fixed max_k >= 3),
            // run MTP-3 + 4 free GPU suffix slots in the exact same m=8 tc8 tile!
            if hybrid_enabled() && want >= 3 && min_headroom >= 7 && max_rows >= 8 {
                is_hybrid = true;
                (7, 21)
            } else {
                let k = want
                    .min(7)
                    .min(max_rows.saturating_sub(1))
                    .min(min_headroom);
                let m = if k >= 2 { (k + 1) as u16 } else { k as u16 };
                (k, m)
            }
        } else if n <= 8 {
            let strict = self.engine.w.nv4.is_empty();
            let has_e3 = !self.engine.e3_fused.is_null();
            let bk = mtp_batch_k(n, strict, has_e3)
                .min(max_k)
                .min((max_rows / n).saturating_sub(1))
                .min(min_headroom);
            if hybrid_enabled() && n <= 4 && bk == 2 && min_headroom >= 3 && 4 * n <= max_rows {
                // Batched Tier-1 hybrid for C=2..4: MTP-2 + 1 free GPU suffix slot = K=3!
                is_hybrid = true;
                (3, 22)
            } else {
                let m = if bk >= 2 { (bk + 1) as u16 } else { bk as u16 };
                (bk, m)
            }
        } else {
            let k = 1.min(min_headroom);
            (k, k as u16)
        };

        if is_df2_sample {
            let [temp, min_p] = live[0].3.req.sample.unwrap();
            let mut pbuf = Vec::with_capacity((target_k + 1) * 16);
            for _ in 0..=target_k {
                pbuf.extend_from_slice(&temp.to_le_bytes());
                pbuf.extend_from_slice(&min_p.to_le_bytes());
                pbuf.extend_from_slice(&0u64.to_le_bytes());
            }
            g.copy_h2d(&pbuf, self.engine.sample_params)?;
        } else if any_sample {
            let specs: Vec<_> = live.iter().map(|(_, _, _, l)| l.req.sample).collect();
            let params = sampling::pack_params(&specs)?;
            g.copy_h2d(&params, self.engine.sample_params)?;
        }
        if is_df2 && !is_df2_tree {
            let dbytes: Vec<u8> = df2_drafts.iter().flat_map(|v| v.to_le_bytes()).collect();
            g.copy_h2d(&dbytes, self.engine.token().offset(DRAFT_OFF_BYTES))?;
        } else if !is_df2 && !is_df2_batch && suffix_bypass_k >= 2 {
            if single && suffix_bypass_k >= 8 {
                let dbytes: Vec<u8> = suffix_drafts[0][..suffix_bypass_k]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.copy_h2d(&dbytes, self.engine.token().offset(DRAFT_OFF_BYTES))?;
            } else {
                let mut dwords = vec![0u32; n * 8];
                for (li, prop) in suffix_drafts.iter().enumerate() {
                    for j in 0..suffix_bypass_k {
                        dwords[li * 8 + j] = prop[j];
                    }
                }
                let dbytes: Vec<u8> = dwords.into_iter().flat_map(u32::to_le_bytes).collect();
                g.copy_h2d(&dbytes, self.engine.token().offset(DRAFT_OFF_BYTES))?;
            }
        } else if is_hybrid {
            let hist_toks = self.engine.hist_toks;
            let hist_lens = self.engine.hist_lens;
            for (slot, _, _, l) in live.iter_mut() {
                l.sync_device_hist(g, hist_toks, hist_lens, *slot)?;
            }
        }

        let mut cmd = Vec::with_capacity(2 + 4 * n);
        cmd.extend([u32::MAX, bank as u32]);
        let mut indexed = false;
        for &(i, _, _, ref l) in live.iter() {
            let pos = l.position();
            indexed |= pos + target_k + 1 > 2048;
            cmd.extend([
                i as u32,
                (pos - 1) as u32,
                *l.ids.last().unwrap(),
                u32::from(l.parity),
            ]);
        }
        let bytes: Vec<_> = cmd.into_iter().flat_map(u32::to_le_bytes).collect();
        g.copy_h2d(&bytes, self.engine.pos())?;
        let propose_ms = t_df2_propose.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let t_df2_verify = if df2_prof && (is_df2 || is_df2_batch || is_mtp_tree) {
            Some(Instant::now())
        } else {
            None
        };
        self.lane_graph(n, indexed, mode)?;

        if is_mtp_tree {
            let mut row = [0u8; 17 * 4];
            g.copy_d2h(self.engine.token().offset(OUT_OFF_BYTES), &mut row)?;
            let verify_ms = t_df2_verify.map(|t| t.elapsed().as_secs_f64() * 1000.0);
            let read = |i: usize| u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
            let accepted = read(0) as usize;
            ensure!(
                accepted <= mtp_tree_depth && accepted <= target_k,
                "invalid Tree-MTP accept count"
            );
            let (_, tag, start, ref mut l) = live[0];
            let begin = l.ids.len();
            l.drafted += mtp_tree_depth;
            l.df2_ema = 0.65 * l.df2_ema + 0.35 * (accepted as f32);
            if accepted >= 3 {
                l.streak = l.streak.saturating_add(1);
            } else {
                l.streak = 0;
            }
            let y0 = read(1);
            ensure!(y0 < VOCAB, "invalid Tree-MTP logits");
            l.push_token(y0);
            for j in 1..=accepted {
                if !l.active() {
                    break;
                }
                let yj = read(1 + j);
                ensure!(yj < VOCAB, "invalid Tree-MTP logits");
                l.accepted += 1;
                l.push_token(yj);
            }
            l.end = start.elapsed().as_secs_f64();
            if l.req.stream {
                emit(tag, &l.ids[begin..]);
            }
            if let Some(ms) = verify_ms {
                let (b, d, s) = decode_mtp_tree_mode(mode).unwrap_or((0, 0, 0));
                eprintln!(
                    "MTP_TREE_PROF b={} d={} s={} acc={} ema={:.2} round_ms={:.2}",
                    b, d, s, accepted, l.df2_ema, ms
                );
            }
            return Ok(());
        }

        if is_df2_batch {
            let mut results = [0u8; 8 * 64];
            g.copy_d2h(
                self.engine.token().offset(OUT_OFF_BYTES),
                &mut results[..n * 64],
            )?;
            let verify_ms = t_df2_verify.map(|t| t.elapsed().as_secs_f64() * 1000.0);
            let mut ingest_items = Vec::with_capacity(n);
            let mut tot_acc = 0usize;
            for (li, ((slot, tag, start, l), row)) in live
                .iter_mut()
                .zip(results.chunks_exact(64))
                .enumerate()
            {
                let read = |i: usize| u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
                let accepted = read(0) as usize;
                ensure!(accepted <= target_k, "invalid batched DFlash2 accept count");
                tot_acc += accepted;
                let begin = l.ids.len();
                l.drafted += target_k;
                let y0 = read(1);
                ensure!(y0 < VOCAB, "invalid batched DFlash2 logits");
                l.push_token(y0);
                for j in 1..=accepted {
                    if !l.active() {
                        break;
                    }
                    let yj = read(1 + j);
                    ensure!(yj < VOCAB, "invalid batched DFlash2 logits");
                    l.accepted += 1;
                    l.push_token(yj);
                }
                if accepted == 1 {
                    l.parity ^= 1;
                }
                l.end = start.elapsed().as_secs_f64();
                if l.req.stream {
                    emit(*tag, &l.ids[begin..]);
                }
                ingest_items.push((*slot, li * (target_k + 1), accepted + 1));
            }
            let t_ing = if df2_prof { Some(Instant::now()) } else { None };
            if let Some(df2) = &mut self.engine.dflash2 {
                df2.ingest_taps_batch(g, &ingest_items)?;
            }
            if let Some(t0) = t_ing {
                g.synchronize(g.default_stream())?;
                eprintln!(
                    "DF2_BATCH_PROF n={} k={} mean_acc={:.2} propose_ms={:.2} verify_ms={:.2} ingest_ms={:.2}",
                    n,
                    target_k,
                    tot_acc as f64 / n as f64,
                    propose_ms.unwrap_or(0.0),
                    verify_ms.unwrap_or(0.0),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
            return Ok(());
        }

        if is_df2 {
            let mut row = [0u8; 17 * 4];
            g.copy_d2h(self.engine.token().offset(OUT_OFF_BYTES), &mut row)?;
            let verify_ms = t_df2_verify.map(|t| t.elapsed().as_secs_f64() * 1000.0);
            let read = |i: usize| u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
            let accepted = read(0) as usize;
            ensure!(accepted <= target_k, "invalid DFlash2 accept count");
            let (slot, tag, start, ref mut l) = live[0];
            let begin = l.ids.len();
            l.drafted += target_k;
            l.df2_ema = 0.70 * l.df2_ema + 0.30 * (accepted as f32);
            let y0 = read(1);
            ensure!(y0 < VOCAB, "invalid DFlash2 logits");
            l.push_token(y0);
            for j in 1..=accepted {
                if !l.active() {
                    break;
                }
                let yj = read(1 + j);
                ensure!(yj < VOCAB, "invalid DFlash2 logits");
                l.accepted += 1;
                l.push_token(yj);
            }
            if !is_df2_sample && !df2_greedy_enabled() && l.use_df2_greedy {
                let off_acc = std::env::var("NANO_DF2_OFF_ACC")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(2.75);
                if l.df2_ema < off_acc {
                    l.use_df2_greedy = false;
                    l.streak = 0;
                    l.acc_ema = 1.2;
                    l.tri_ema = 2.0;
                    l.mtp_k = 3;
                }
            }
            if !is_df2_tree && accepted == 1 {
                l.parity ^= 1;
            }
            l.end = start.elapsed().as_secs_f64();
            if l.req.stream {
                emit(tag, &l.ids[begin..]);
            }
            let t_ing = if df2_prof { Some(Instant::now()) } else { None };
            if let Some(df2) = &mut self.engine.dflash2 {
                let src_off = if is_df2_tree { 16 } else { 0 };
                df2.ingest_taps(g, slot, src_off, accepted + 1)?;
            }
            if let Some(t0) = t_ing {
                g.synchronize(g.default_stream())?;
                let ing_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut cbytes = vec![0u8; (target_k + 1) * 8];
                g.copy_d2h(self.engine.slot(22), &mut cbytes)?;
                let mut ov = 0usize;
                let mut max_c = 0u32;
                for ch in cbytes.chunks_exact(8) {
                    let c0 = u32::from_le_bytes(ch[0..4].try_into().unwrap());
                    let c1 = u32::from_le_bytes(ch[4..8].try_into().unwrap());
                    if c1 == u32::MAX {
                        ov += 1;
                    } else {
                        max_c = max_c.max(c0 + c1);
                    }
                }
                eprintln!(
                    "DF2_PROF k={} samp={} acc={} propose_ms={:.2} verify_ms={:.2} ingest_ms={:.2} cert_ov={}/{} max_cand={}",
                    target_k,
                    is_df2_sample,
                    accepted,
                    propose_ms.unwrap_or(0.0),
                    verify_ms.unwrap_or(0.0),
                    ing_ms,
                    ov,
                    target_k + 1,
                    max_c
                );
            }
            return Ok(());
        }
        if target_k == 0 {
            let mut results = [0u8; 32 * 4];
            g.copy_d2h(self.engine.token(), &mut results[..n * 4])?;
            let mut sync_items = Vec::new();
            for (li, ((slot, tag, start, l), row)) in
                live.iter_mut().zip(results.chunks_exact(4)).enumerate()
            {
                let first = u32::from_le_bytes(row.try_into()?);
                ensure!(first < VOCAB, "invalid batch logits");
                let begin = l.ids.len();
                l.push_token(first);
                l.end = start.elapsed().as_secs_f64();
                if l.req.stream {
                    emit(*tag, &l.ids[begin..]);
                }
                if mode == 2 && n <= dflash2::DF2_BATCH_MAX {
                    sync_items.push((*slot, li, l.position()));
                }
            }
            if !sync_items.is_empty()
                && let Some(df2) = &mut self.engine.dflash2
            {
                let ingest: Vec<(usize, usize, usize)> = sync_items
                    .into_iter()
                    .filter(|&(slot, _, pos)| {
                        slot < df2.lane_ctx_len.len() && df2.lane_ctx_len[slot] + 1 == pos
                    })
                    .map(|(slot, li, _)| (slot, li, 1))
                    .collect();
                if !ingest.is_empty() {
                    df2.ingest_taps_batch(g, &ingest)?;
                }
            }
            return Ok(());
        }
        if single && !is_df2 && suffix_bypass_k >= 8 {
            let mut row = [0u8; 17 * 4];
            g.copy_d2h(self.engine.token().offset(OUT_OFF_BYTES), &mut row)?;
            let read = |i: usize| u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
            let accepted = read(0) as usize;
            ensure!(accepted <= target_k, "invalid long suffix accept count");
            let (slot, tag, start, ref mut l) = live[0];
            let begin = l.ids.len();
            l.drafted += target_k;
            let y0 = read(1);
            ensure!(y0 < VOCAB, "invalid long suffix logits");
            l.push_token(y0);
            for j in 1..=accepted {
                if !l.active() {
                    break;
                }
                let yj = read(1 + j);
                ensure!(yj < VOCAB, "invalid long suffix logits");
                l.accepted += 1;
                l.push_token(yj);
            }
            if accepted == 1 {
                l.parity ^= 1;
            }
            l.suffix_cooldown = if accepted == 0 { 1 } else { 0 };
            l.end = start.elapsed().as_secs_f64();
            if l.req.stream {
                emit(tag, &l.ids[begin..]);
            }
            let sync_info = l.active().then(|| (slot, l.ids.len() - begin, l.position()));
            if (df2_greedy_enabled() || df2_adapt_greedy_enabled())
                && let Some((slot, emitted, pos)) = sync_info
                && let Some(df2) = &mut self.engine.dflash2
                && slot < df2.lane_ctx_len.len()
                && df2.lane_ctx_len[slot] + emitted == pos
            {
                df2.ingest_taps(g, slot, 0, emitted)?;
            }
            return Ok(());
        }
        if target_k >= 2 {
            let mut results = [0u8; 16 * 64];
            g.copy_d2h(
                self.engine.token().offset(OUT_OFF_BYTES),
                &mut results[..n * 64],
            )?;
            let mut single_sync: Option<(usize, usize, usize)> = None;
            for ((slot, tag, start, l), row) in live.iter_mut().zip(results.chunks_exact(64)) {
                let read = |i: usize| u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
                let accepted = read(0) as usize;
                ensure!(accepted <= target_k, "invalid MTP-K accept count");
                let y = [
                    read(1),
                    read(2),
                    read(3),
                    read(4),
                    read(5),
                    read(6),
                    read(7),
                    read(8),
                ];
                for &tok in &y[..=target_k] {
                    ensure!(tok < VOCAB, "invalid batch logits");
                }
                let begin = l.ids.len();
                l.drafted += target_k;
                l.push_token(y[0]);
                for &bonus in &y[1..=accepted] {
                    if !l.active() {
                        break;
                    }
                    l.accepted += 1;
                    l.push_token(bonus);
                }
                if accepted == 1 {
                    // Row 1 was written directly to alt (zero-copy commit).
                    l.parity ^= 1;
                }
                if suffix_bypass_k >= 2 {
                    if accepted == 0 {
                        l.suffix_cooldown = 1;
                    } else {
                        l.suffix_cooldown = 0;
                    }
                } else {
                    l.suffix_cooldown = l.suffix_cooldown.saturating_sub(1);
                    if adapt {
                        if is_hybrid {
                            l.streak = 0;
                            l.mtp_k = if accepted >= 2 {
                                3.min(max_k)
                            } else if accepted == 1 {
                                2.min(max_k)
                            } else {
                                1
                            };
                        } else if std::env::var("NANO_MTP_EMA").as_deref() != Ok("0") {
                            let trials = accepted + usize::from(accepted < target_k);
                            l.acc_ema = 0.78 * l.acc_ema + 0.22 * (accepted as f32);
                            l.tri_ema = 0.78 * l.tri_ema + 0.22 * (trials.max(1) as f32);
                            let p_hat = (l.acc_ema / l.tri_ema.max(1e-3)).clamp(0.05, 0.96);
                            let t_base = std::env::var("NANO_MTP_TBASE")
                                .ok()
                                .and_then(|v| v.parse::<f32>().ok())
                                .unwrap_or(16.0);
                            let t_step = std::env::var("NANO_MTP_TSTEP")
                                .ok()
                                .and_then(|v| v.parse::<f32>().ok())
                                .unwrap_or(3.3);
                            let (mut best_k, mut best_tps) = (1usize, 0.0f32);
                            let mut p_pow = 1.0f32;
                            let mut e_tok = 1.0f32;
                            for k_cand in 1..=max_k {
                                p_pow *= p_hat;
                                e_tok += p_pow;
                                let tps = e_tok / (t_base + t_step * (k_cand as f32));
                                if tps > best_tps {
                                    best_tps = tps;
                                    best_k = k_cand;
                                }
                            }
                            l.mtp_k = best_k;
                            let on_p = std::env::var("NANO_DF2_ON_P")
                                .ok()
                                .and_then(|v| v.parse::<f32>().ok())
                                .unwrap_or(0.80);
                            if p_hat >= on_p {
                                l.streak = l.streak.saturating_add(1);
                            } else {
                                l.streak = 0;
                            }
                            if df2_adapt_greedy_enabled()
                                && self.engine.dflash2.is_some()
                                && !l.use_df2_greedy
                                && l.ids.len() >= 16
                                && l.streak >= 3
                            {
                                l.use_df2_greedy = true;
                                l.df2_ema = 2.95;
                            }
                        } else if accepted == target_k {
                            l.streak = 0;
                            l.miss_streak = 0;
                            l.mtp_k = (l.mtp_k + 1).min(max_k);
                        } else if accepted == 0 {
                            l.streak = 0;
                            l.miss_streak = l.miss_streak.saturating_add(1);
                            if l.miss_streak >= 2 {
                                l.mtp_k = 1;
                            } else {
                                l.mtp_k = l.mtp_k.saturating_sub(1).max(2).min(max_k);
                            }
                        } else {
                            l.streak = 0;
                            l.miss_streak = 0;
                            l.mtp_k = (accepted + 1).clamp(2, max_k);
                        }
                    }
                }
                l.end = start.elapsed().as_secs_f64();
                if l.req.stream {
                    emit(*tag, &l.ids[begin..]);
                }
                if single && l.active() {
                    single_sync = Some((*slot, l.ids.len() - begin, l.position()));
                }
            }
            if (df2_greedy_enabled() || df2_adapt_greedy_enabled())
                && let Some((slot, emitted, pos)) = single_sync
                && let Some(df2) = &mut self.engine.dflash2
                && slot < df2.lane_ctx_len.len()
                && df2.lane_ctx_len[slot] + emitted == pos
            {
                df2.ingest_taps(g, slot, 0, emitted)?;
            }
            return Ok(());
        }
        let mut results = [0u8; 32 * 12];
        g.copy_d2h(
            self.engine.token().offset(OUT_OFF_BYTES),
            &mut results[..n * 12],
        )?;
        let mut single_sync: Option<(usize, usize, usize)> = None;
        for ((slot, tag, start, l), row) in live.iter_mut().zip(results.chunks_exact(12)) {
            let first = u32::from_le_bytes(row[..4].try_into()?);
            let bonus = u32::from_le_bytes(row[4..8].try_into()?);
            let proposal = u32::from_le_bytes(row[8..].try_into()?);
            ensure!(
                first < VOCAB && bonus < VOCAB && proposal < VOCAB,
                "invalid batch logits"
            );
            let begin = l.ids.len();
            l.drafted += 1;
            l.suffix_cooldown = l.suffix_cooldown.saturating_sub(1);
            l.push_token(first);
            if l.active() && first == proposal {
                l.accepted += 1;
                l.push_token(bonus);
                // Accepted: switch active state bank to alt (zero rollback copy on miss!).
                l.parity ^= 1;
                if adapt {
                    l.miss_streak = 0;
                    l.acc_ema = 0.78 * l.acc_ema + 0.22;
                    l.tri_ema = 0.78 * l.tri_ema + 0.22;
                    l.mtp_k = 2.min(max_k);
                    l.streak = 0;
                }
            } else if adapt {
                l.miss_streak = l.miss_streak.saturating_add(1);
                l.acc_ema *= 0.78;
                l.tri_ema = 0.78 * l.tri_ema + 0.22;
                let p_hat = l.acc_ema / l.tri_ema.max(1e-3);
                l.mtp_k = if p_hat >= 0.45 { 2.min(max_k) } else { 1 };
                l.streak = 0;
            }
            l.end = start.elapsed().as_secs_f64();
            if l.req.stream {
                emit(*tag, &l.ids[begin..]);
            }
            if single && l.active() {
                single_sync = Some((*slot, l.ids.len() - begin, l.position()));
            }
        }
        if (df2_greedy_enabled() || df2_adapt_greedy_enabled())
            && let Some((slot, emitted, pos)) = single_sync
            && let Some(df2) = &mut self.engine.dflash2
            && slot < df2.lane_ctx_len.len()
            && df2.lane_ctx_len[slot] + emitted == pos
        {
            df2.ingest_taps(g, slot, 0, emitted)?;
        }
        Ok(())
    }

    pub(super) fn batch(&mut self, requests: Vec<Request>) -> Result<serde_json::Value> {
        ensure!(
            self.engine.capacity > 1 && (2..=self.engine.capacity).contains(&requests.len()),
            "batch exceeds slots"
        );
        for r in &requests {
            validate(&r.ids, r.max_tokens, self.engine.cap as usize)?;
            ensure!(
                !r.logprobs
                    && r.sample.is_none()
                    && r.eos <= VOCAB
                    && r.mtp
                    && r.screen
                    && !r.cache
                    && !r.serial,
                "batch requires screened uncached MTP"
            );
        }
        let g = self.engine.gpu;
        let stream = g.default_stream();
        let bank = 9 * self.engine.cap as usize;
        let mut lanes: Vec<_> = requests
            .into_iter()
            .map(|req| Lane::new(req, Vec::new(), 0.))
            .collect();
        let start = Instant::now();
        for (i, l) in lanes.iter_mut().enumerate().rev() {
            let prompt_len = l.req.ids.len();
            let stream_out = l.req.stream;
            let one = self.run(Request {
                images: std::mem::take(&mut l.req.images),
                logprobs: false,
                cache_salt: None,
                sample: None,
                ids: l.req.ids.clone(),
                ids_b64: None,
                max_tokens: 1,
                eos: l.req.eos,
                screen: true,
                cache: false,
                serial: false,
                mtp: true,
                stream: false,
            })?;
            let token = one["ids"][0].as_u64().context("missing first token")? as u32;
            let e = &self.engine;
            if i != 0 {
                let row_b = e.kv_row_bytes();
                let copy_b = e.kv_copy_bytes(prompt_len);
                g.copy_d2d_async(e.recurrent, e.recurrent.offset(i * REC), REC, stream)?;
                for j in 0..9 {
                    let from = e.kv.offset(j * e.cap as usize * row_b);
                    g.copy_d2d_async(
                        from,
                        from.offset(i * bank * row_b),
                        copy_b,
                        stream,
                    )?;
                }
            }
            g.copy_d2d_async(e.mtp_hidden_src(), e.slot(25).offset(i * 6144), 6144, stream)?;
            l.push_token(token);
            l.ttft = start.elapsed().as_secs_f64();
            l.end = l.ttft;
            if stream_out {
                emit(i, &l.ids);
            }
        }
        loop {
            let live: Vec<_> = lanes
                .iter()
                .enumerate()
                .filter(|(_, l)| l.active())
                .map(|(i, _)| i)
                .collect();
            if live.is_empty() {
                break;
            }
            let mut rows: Vec<_> = lanes
                .iter_mut()
                .enumerate()
                .filter(|(_, l)| l.active())
                .map(|(i, l)| (i, i, start, l))
                .collect();
            self.verify_rows(&mut rows)?;
        }
        g.synchronize(stream)?;
        Ok(json!({"batch":lanes.iter().map(|l|json!({
            "ids":l.ids,"prompt":l.req.ids.len(),"cached":0,"ttft_s":l.ttft,
            "elapsed_s":l.end,"drafted":l.drafted,"accepted":l.accepted,
            "decode_tps":(l.ids.len()-1) as f64/(l.end-l.ttft).max(1e-9),
        })).collect::<Vec<_>>()}))
    }
}
