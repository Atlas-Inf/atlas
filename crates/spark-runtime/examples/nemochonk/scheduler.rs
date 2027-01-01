// SPDX-License-Identifier: AGPL-3.0-only
//! An owner tick accepts new requests, advances bounded prefill work and
//! verifies the live rows. A slot retains its immutable prompt KV and a
//! recurrent checkpoint after the request leaves the decode graph.
use super::*;
use lanes::Lane;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
#[path = "spill.rs"]
mod spill;
#[path = "scheduler_tests.rs"]
#[cfg(test)]
mod tests;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Arrival {
    tag: usize,
    scope: Option<String>,
    req: Request,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tick {
    tick: Vec<Arrival>,
    #[serde(default)]
    cancel: Vec<usize>,
}
use spill::Key;
struct Work<'g> {
    tag: usize,
    start: Instant,
    admission_s: f64,
    lane: Lane,
    cached: usize,
    pos: usize,
    from_disk: bool,
    joined: bool,
    peak: usize,
    placement: Option<vision::Placement<'g>>,
    vision_s: f64,
    vision_images: usize,
    vision_skipped: usize,
    vision_hits: usize,
    vision_encoded: usize,
}
struct Slot<'g> {
    job: Option<Work<'g>>,
    key: Option<Key>,
    snapshot: P,
    touched: u64,
    mtp_primed: bool,
}
pub(super) struct Scheduler<'g> {
    slots: Vec<Slot<'g>>,
    queue: VecDeque<Arrival>,
    epoch: u64,
    limit: usize,
    quantum: usize,
    disk: Option<spill::Disk>,
}
impl<'g> Scheduler<'g> {
    pub fn new(s: &Session<'g>, limit: usize) -> Result<Self> {
        let e = &s.engine;
        let mut slots = Vec::new();
        if e.pool.is_some() {
            for _ in 0..e.banks {
                slots.push(Slot {
                    job: None,
                    key: None,
                    snapshot: e.gpu.alloc(REC)?,
                    touched: 0,
                    mtp_primed: false,
                });
            }
        }
        let default_quantum = if e.w.nv4.is_empty() { 4096 } else { 18432 };
        let quantum = std::env::var("NANO_PREFILL_QUANTUM")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(default_quantum)
            .clamp(128.min(e.width), e.width);
        Ok(Self {
            slots,
            queue: VecDeque::new(),
            epoch: 0,
            limit,
            quantum,
            disk: spill::Disk::open()?,
        })
    }
    fn spill(&mut self, s: &Session<'_>, i: usize) {
        let slot = &mut self.slots[i];
        let primed = slot.mtp_primed;
        slot.mtp_primed = false;
        if let (Some(d), Some(k)) = (&mut self.disk, slot.key.take())
            && primed
            && let Err(err) = d.save(&s.engine, i, slot.snapshot, &k)
        {
            eprintln!("Nano cache write skipped: {err:#}");
        }
    }
    fn resize(s: &mut Session<'_>, i: usize, n: usize) -> Result<()> {
        let e = &mut s.engine;
        e.pool
            .as_mut()
            .context("missing virtual KV")?
            .resize(e.gpu, i, n)
    }
    fn victim(&self, except: usize, pool: &pages::Pool) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(j, v)| *j != except && v.job.is_none() && pool.size(*j) > 0)
            .min_by_key(|(_, v)| v.touched)
            .map(|(j, _)| j)
    }
    fn room(&mut self, s: &mut Session<'_>, i: usize, n: usize) -> Result<bool> {
        loop {
            let p = s.engine.pool.as_ref().context("dynamic KV disabled")?;
            if pages::fits(p.limit, p.used() - p.size(i), n, 0) {
                return Ok(true);
            }
            let Some(j) = self.victim(i, p) else {
                return Ok(false);
            };
            self.spill(s, j);
            Self::resize(s, j, 0)?;
        }
    }
    fn admit(&mut self, s: &mut Session<'g>) -> Result<()> {
        while let Some(a) = self.queue.front() {
            if self.slots.iter().filter(|slot| slot.job.is_some()).count() >= s.engine.capacity {
                break;
            }
            let req = &a.req;
            let n = req.ids.len() + req.max_tokens;
            let key_ids = vision::cache_key(&req.ids, &req.images)?;
            let key = Key::new(a.scope.as_deref(), &key_ids);
            let Some((i, cached)) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, v)| v.job.is_none())
                .map(|(i, v)| {
                    (
                        i,
                        if v.mtp_primed || req.max_tokens == 1 {
                            v.key
                                .as_ref()
                                .map_or(0, |k| k.matches(a.scope.as_deref(), &key.ids))
                        } else {
                            0
                        },
                    )
                })
                .max_by_key(|(i, hit)| {
                    (
                        *hit,
                        self.slots[*i].key.is_none(),
                        std::cmp::Reverse(self.slots[*i].touched),
                        std::cmp::Reverse(*i),
                    )
                })
            else {
                break;
            };
            let occupied = self.slots.iter().any(|v| v.job.is_some());
            if !self.room(s, i, n)? {
                break;
            }
            let mut a = self.queue.pop_front().unwrap();
            s.tower.unpin_images(&a.req.images);
            let start = Instant::now();
            if cached == 0 {
                self.spill(s, i);
            }
            Self::resize(s, i, n)?;
            let e = &s.engine;
            let g = e.gpu;
            let slot = &mut self.slots[i];

            let mut pos = cached;
            if pos > 0
                && pos <= 512
                && a.req.max_tokens > 1
                && let Some(df2) = &s.engine.dflash2
                && !df2.has_prefix(i, pos)
            {
                // Previous long generation wrapped DFlash2's circular KV cache over [0..pos);
                // re-prefill this small (<= 512 tok, ~4 ms) prompt prefix so DFlash2 keeps full
                // prompt context instead of losing ~25-30 tok/s across the entire generation.
                pos = 0;
            }
            if pos == 0
                && let Some(d) = &mut self.disk
            {
                match d.restore(e, i, slot.snapshot, &key) {
                    Ok(hit) => pos = hit,
                    Err(err) => eprintln!("Nano cold fallback: {err:#}"),
                }
            }
            let vision_images = a.req.images.len();
            let (placement, vision_s, vision_skipped, vision_hits, vision_encoded) =
                if vision_images > 0 {
                    let prep = s.tower.prepare_from(g, &a.req.images, &a.req.ids, pos)?;
                    a.req.images.clear();
                    (
                        prep.placement,
                        prep.vision_s,
                        prep.skipped,
                        prep.hits,
                        prep.encoded,
                    )
                } else {
                    (None, 0.0, 0, 0, 0)
                };
            let state = e.recurrent.offset(i * REC);
            if pos > 0 {
                g.copy_d2d_async(slot.snapshot, state, REC, g.default_stream())?;
            } else {
                g.memset_async(state, 0, REC, g.default_stream())?;
            }
            if let Some(df2) = &mut s.engine.dflash2 {
                if pos == 0 {
                    df2.reset_lane(i);
                } else {
                    df2.restore_prefix(i, pos, cached > 0);
                }
            }
            slot.key = Some(key);
            if pos == 0 {
                slot.mtp_primed = false;
            } else if cached == 0 {
                slot.mtp_primed = true;
            }
            slot.job = Some(Work {
                tag: a.tag,
                start,
                admission_s: start.elapsed().as_secs_f64(),
                lane: Lane::new(a.req, Vec::new(), 0.),
                cached: pos,
                pos,
                from_disk: pos > 0 && cached == 0,
                joined: occupied,
                peak: 1,
                placement,
                vision_s,
                vision_images,
                vision_skipped,
                vision_hits,
                vision_encoded,
            });
        }
        Ok(())
    }
    fn run_packed(
        s: &mut Session<'g>,
        toks: &[u32],
        pos_cmd: &[u32],
        segs: &[[usize; 4]],
        seg_ends: &[(usize, bool)],
        seg_images: &[vision::Splice],
        prime_toks: Option<&[u32]>,
        score: u8,
    ) -> Result<()> {
        let g = s.engine.gpu;
        let m = toks.len() as u32;
        s.upload(toks)?;
        let pos_bytes: Vec<u8> = pos_cmd.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.copy_h2d(&pos_bytes, s.engine.pos())?;
        let seg_bytes: Vec<u8> = segs
            .iter()
            .flat_map(|&[slot, _, tok0, len]| [slot as u32, tok0 as u32, len as u32, 0u32])
            .flat_map(u32::to_le_bytes)
            .collect();
        g.copy_h2d(&seg_bytes, s.engine.segs_dev)?;
        let spos_bytes: Vec<u8> = segs
            .iter()
            .flat_map(|&[_, pos_start, _, _]| (pos_start as u32).to_le_bytes())
            .collect();
        g.copy_h2d(&spos_bytes, s.engine.segs_dev.offset(64 * 16))?;
        let indexed = segs.iter().any(|&[_, pos, _, len]| pos + len > 2048);
        let max_len = segs.iter().map(|s| s[3]).max().unwrap_or(0) as u32;
        // Plan per-segment DFlash2 tap capture: skip tokens more than DF2_MAX_CTX before
        // prompt end, and share DF2_TAP_CAP across all segments finishing near their ends.
        let mut df2_plan: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        s.engine.capture_tap_spans.clear();
        if let Some(df2) = &s.engine.dflash2 {
            let prefill_ctx: usize = std::env::var("NANO_DF2_PREFILL_CTX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(512)
                .min(df2.max_ctx);
            let mut wants = Vec::with_capacity(segs.len());
            for (&[_, pos_start, _, len], &(req_len, needs_df2)) in segs.iter().zip(seg_ends) {
                if !needs_df2 || prefill_ctx == 0 {
                    wants.push(0);
                    continue;
                }
                let rem_after = req_len.saturating_sub(pos_start + len);
                let want = if rem_after >= prefill_ctx {
                    0
                } else {
                    (prefill_ctx - rem_after).min(len)
                };
                wants.push(want);
            }
            let total_want: usize = wants.iter().sum();
            let active_cnt = wants.iter().filter(|&&w| w > 0).count();
            let cap_each = if total_want > dflash2::DF2_TAP_CAP && active_cnt > 0 {
                dflash2::DF2_TAP_CAP / active_cnt
            } else {
                dflash2::DF2_TAP_CAP
            };
            let mut dst_off = 0usize;
            for (&[slot, pos_start, tok0, len], want) in segs.iter().zip(wants) {
                let take = want.min(cap_each);
                if take > 0 {
                    let src_off = tok0 + (len - take);
                    s.engine
                        .capture_tap_spans
                        .push((src_off as u32, dst_off as u32, take as u32));
                }
                df2_plan.push((slot, pos_start, len, dst_off, take));
                dst_off += take;
            }
            if !s.engine.capture_tap_spans.is_empty() {
                s.engine.capture_taps = true;
            }
        }
        s.engine.seg_count = segs.len() as u32;
        s.engine.seg_max_len = max_len;
        s.engine.seg_meta.clear();
        s.engine.seg_meta.extend_from_slice(segs);
        s.engine.skip_e3_fuse = prime_toks.is_none() && seg_ends.iter().all(|&(_, need)| !need);
        s.engine.skip_last_ffn = score == 0 && prime_toks.is_none() && !s.engine.capture_taps;
        let res = profile::run(m, g.default_stream(), || {
            s.engine.trunk_impl(m, indexed, seg_images)
        });
        s.engine.skip_last_ffn = false;
        s.engine.skip_e3_fuse = false;
        s.engine.capture_taps = false;
        s.engine.capture_tap_off = 0;
        s.engine.capture_tap_cnt = 0;
        s.engine.capture_tap_spans.clear();
        s.engine.seg_count = 0;
        s.engine.seg_max_len = 0;
        s.engine.seg_meta.clear();
        res?;
        if !df2_plan.is_empty()
            && let Some(df2) = &mut s.engine.dflash2
        {
            let total_take: usize = df2_plan.iter().map(|&(_, _, _, _, t)| t).sum();
            let mut batch_small = total_take > 0
                && total_take <= 64
                && df2_plan.iter().filter(|&&(_, _, _, _, t)| t > 0).count() > 1;
            if batch_small {
                let mut items = Vec::new();
                for &(slot, pos_start, len, dst_off, take) in &df2_plan {
                    if take == 0 {
                        df2.set_lane_window(slot, pos_start + len);
                    } else {
                        if take < len || df2.lane_ctx_len[slot] != pos_start {
                            df2.set_lane_window(slot, pos_start + len - take);
                        }
                        items.push((slot, dst_off, take));
                    }
                }
                df2.ingest_taps_batch(g, &items)?;
            } else {
                for &(slot, pos_start, len, dst_off, take) in &df2_plan {
                    if take == 0 {
                        df2.set_lane_window(slot, pos_start + len);
                    } else {
                        if take < len || df2.lane_ctx_len[slot] != pos_start {
                            df2.set_lane_window(slot, pos_start + len - take);
                        }
                        df2.ingest_taps(g, slot, dst_off, take)?;
                    }
                }
            }
            let _ = &mut batch_small;
        }
        if let Some(pt) = prime_toks {
            s.upload(pt)?;
            s.engine.prime_from(s.engine.mtp_hidden_src(), m)?;
        }
        if score == 1 {
            s.engine.score(0, m, true, VOCAB, false)?;
        } else if score == 2 {
            s.engine.score_sample(0, m)?;
        }
        Ok(())
    }
    fn prefill_packed(&mut self, s: &mut Session<'g>, budget: usize) -> Result<()> {
        let bank = 9 * s.engine.cap as usize;
        let mut left = budget;
        while left > 0 {
            let mut active = Vec::new();
            for (i, slot) in self.slots.iter().enumerate() {
                if let Some(w) = &slot.job
                    && w.lane.ids.is_empty()
                {
                    let end = w.lane.req.ids.len() - 1;
                    if w.pos < end {
                        let stop = slot.key.as_ref().unwrap().ids.len() - 1;
                        let target = if w.pos < stop { stop } else { end };
                        active.push((i, w.pos, target, stop, w.tag));
                    }
                }
            }
            if active.is_empty() {
                break;
            }
            let cap = left.min(s.engine.width);
            // Shortest-remaining-prefill-first with FIFO arrival tie-break:
            // equal-depth staggered streams never invert or starve behind later arrivals.
            active.sort_by_key(|&(_, p, t, _, tag)| (t - p, tag));
            let mut take = vec![0usize; active.len()];
            let mut rem = cap;
            let mut finished_any = false;
            for (k, &(_, p, t, stop, _)) in active.iter().enumerate() {
                if rem == 0 {
                    break;
                }
                let end = self.slots[active[k].0].job.as_ref().unwrap().lane.req.ids.len() - 1;
                let need = t - p;
                // Once at least one prompt finishes its FULL prefill in this tick, avoid tacking
                // on a partial slice of another long prompt — flush the ready prompt's TTFT first.
                if finished_any && need > rem {
                    break;
                }
                let add = need.min(rem);
                take[k] = add;
                rem -= add;
                if p + add == end {
                    finished_any = true;
                } else if k == 0 && p + add == stop && stop < end && rem >= (end - stop) {
                    // Active prompt 0 just reached its prefix-cache snapshot boundary (`stop`) with
                    // only a tiny tail (`end - stop`, typically <= 256 tokens) left to complete.
                    // Break so the next `while left > 0` iteration finishes prompt 0 immediately
                    // in this same tick instead of burning `rem` on a second prompt first.
                    break;
                }
            }
            let total_m: usize = take.iter().sum();
            let mut toks = Vec::with_capacity(total_m);
            let mut prime = Vec::with_capacity(total_m);
            let mut pos_cmd = Vec::with_capacity(2 + 2 * total_m);
            pos_cmd.extend([(-100i32) as u32, bank as u32]);
            let mut segs = Vec::with_capacity(active.len());
            let mut seg_ends = Vec::with_capacity(active.len());
            let mut seg_images = Vec::new();
            for (&(i, p, _, _, _), &len) in active.iter().zip(&take) {
                if len == 0 {
                    continue;
                }
                let tok0 = toks.len();
                let w = self.slots[i].job.as_ref().unwrap();
                let req = &w.lane.req;
                let ids = &req.ids;
                toks.extend_from_slice(&ids[p..p + len]);
                prime.extend_from_slice(&ids[p + 1..p + len + 1]);
                for r in 0..len {
                    pos_cmd.extend([i as u32, (p + r) as u32]);
                }
                segs.push([i, p, tok0, len]);
                seg_ends.push((ids.len(), req.max_tokens > 1));
                if let Some(pl) = &w.placement
                    && let Some(splice) = pl.splice(p, tok0, len)
                {
                    seg_images.push(splice);
                }
            }
            let need_prime = seg_ends.iter().any(|&(_, need)| need);
            Self::run_packed(
                s,
                &toks,
                &pos_cmd,
                &segs,
                &seg_ends,
                &seg_images,
                if need_prime { Some(&prime) } else { None },
                0,
            )?;
            let g = s.engine.gpu;
            let stream = g.default_stream();
            for (&(i, _, _, stop, _), &len) in active.iter().zip(&take) {
                if len == 0 {
                    continue;
                }
                let slot = &mut self.slots[i];
                let w = slot.job.as_mut().unwrap();
                w.pos += len;
                if w.pos == stop {
                    slot.mtp_primed = w.lane.req.max_tokens > 1;
                    g.copy_d2d_async(
                        s.engine.recurrent.offset(i * REC),
                        slot.snapshot,
                        REC,
                        stream,
                    )?;
                }
            }
            left -= total_m;
            // Yield back to emit first tokens immediately whenever a prompt just completed
            // prefill, instead of starting another full prompt's prefill before flushing TTFT.
            if finished_any {
                break;
            }
        }
        // Batch all newly completed prompts' final tokens into one trunk + head pass.
        let mut ready = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(w) = &slot.job
                && w.lane.ids.is_empty()
                && w.pos == w.lane.req.ids.len() - 1
            {
                ready.push((i, w.pos));
            }
        }
        if !ready.is_empty() {
            let specs: Vec<_> = ready
                .iter()
                .map(|&(i, _)| self.slots[i].job.as_ref().unwrap().lane.req.sample)
                .collect();
            let any_sample = specs.iter().any(Option::is_some);
            if any_sample {
                let p = sampling::pack_params(&specs)?;
                s.engine.gpu.copy_h2d(&p, s.engine.sample_params)?;
            }
            let use_graph = ready.len() <= 8
                && s.engine.e3_taps.is_null()
                && !s.engine.gpu.debug_sync_kernels();
            if use_graph {
                let n = ready.len();
                let mut toks = Vec::with_capacity(n);
                let mut pos_cmd = Vec::with_capacity(2 + 4 * n);
                pos_cmd.extend([(-1i32) as u32, bank as u32]);
                let mut indexed = false;
                let mut need_df2 = false;
                for &(i, end) in &ready {
                    let req = &self.slots[i].job.as_ref().unwrap().lane.req;
                    toks.push(req.ids[end]);
                    pos_cmd.extend([i as u32, end as u32, 0u32, 0u32]);
                    if end + 1 > 2048 {
                        indexed = true;
                    }
                    if req.max_tokens > 1 {
                        need_df2 = true;
                    }
                }
                need_df2 &= s.engine.dflash2.is_some();
                s.upload(&toks)?;
                let pos_bytes: Vec<u8> = pos_cmd.iter().flat_map(|v| v.to_le_bytes()).collect();
                s.engine.gpu.copy_h2d(&pos_bytes, s.engine.pos())?;
                let mode: u16 = match (any_sample, need_df2) {
                    (false, false) => 201,
                    (true, false) => 202,
                    (false, true) => 203,
                    (true, true) => 204,
                };
                s.lane_graph(n, indexed, mode)?;
                if let Some(df2) = &mut s.engine.dflash2 {
                    let g = s.engine.gpu;
                    for (k, &(i, end)) in ready.iter().enumerate() {
                        let req = &self.slots[i].job.as_ref().unwrap().lane.req;
                        if req.max_tokens <= 1 {
                            df2.set_lane_window(i, end + 1);
                        } else {
                            if df2.lane_ctx_len[i] != end {
                                df2.set_lane_window(i, end);
                            }
                            df2.ingest_taps(g, i, k, 1)?;
                        }
                    }
                }
            } else {
                let mut toks = Vec::with_capacity(ready.len());
                let mut pos_cmd = Vec::with_capacity(2 + 2 * ready.len());
                pos_cmd.extend([(-100i32) as u32, bank as u32]);
                let mut segs = Vec::with_capacity(ready.len());
                let mut seg_ends = Vec::with_capacity(ready.len());
                for (k, &(i, end)) in ready.iter().enumerate() {
                    let req = &self.slots[i].job.as_ref().unwrap().lane.req;
                    let ids = &req.ids;
                    toks.push(ids[end]);
                    pos_cmd.extend([i as u32, end as u32]);
                    segs.push([i, end, k, 1]);
                    seg_ends.push((ids.len(), req.max_tokens > 1));
                }
                Self::run_packed(
                    s,
                    &toks,
                    &pos_cmd,
                    &segs,
                    &seg_ends,
                    &[],
                    None,
                    if any_sample { 2 } else { 1 },
                )?;
                let g = s.engine.gpu;
                let stream = g.default_stream();
                for (k, &(i, _)) in ready.iter().enumerate() {
                    g.copy_d2d_async(
                        s.engine.mtp_hidden_src().offset(k * 6144),
                        s.engine.slot(25).offset(i * 6144),
                        6144,
                        stream,
                    )?;
                }
            }
            let g = s.engine.gpu;
            let mut raw = vec![0u8; ready.len() * 4];
            g.copy_d2h(s.engine.token(), &mut raw)?;
            for (&(i, _), chunk) in ready.iter().zip(raw.chunks_exact(4)) {
                let token = u32::from_le_bytes(chunk.try_into()?);
                ensure!(token < VOCAB, "invalid first token");
                let w = self.slots[i].job.as_mut().unwrap();
                // copy_d2h synchronized default_stream; release temporary prefill vision buffers now.
                w.placement = None;
                let l = &mut w.lane;
                l.push_token(token);
                l.ttft = w.start.elapsed().as_secs_f64();
                l.end = l.ttft;
                if l.req.stream {
                    lanes::emit(w.tag, &[token]);
                }
            }
        }
        Ok(())
    }
    fn advance(&mut self, s: &mut Session<'g>, mut tick: Tick) -> Result<serde_json::Value> {
        ensure!(
            !self.slots.is_empty(),
            "continuous mode requires dynamic KV"
        );
        ensure!(self.queue.len() + tick.tick.len() <= 128, "queue full");
        for a in &mut tick.tick {
            let r = &mut a.req;
            validate(&r.ids, r.max_tokens, self.limit)?;
            ensure!(
                !r.logprobs
                    && !r.serial
                    && !r.cache
                    && r.eos <= VOCAB
                    && ((r.mtp && r.screen && r.sample.is_none()) || r.sample.is_some()),
                "incompatible request"
            );
            ensure!(
                a.scope
                    .as_ref()
                    .is_none_or(|v| !v.is_empty() && v.len() <= 256),
                "bad session scope"
            );
            if !r.images.is_empty() {
                vision::prepare_images(&mut r.images, &r.ids, &s.tower)?;
            }
        }
        for a in &tick.tick {
            s.tower.pin_images(&a.req.images);
        }
        self.queue.extend(tick.tick);
        s.prefix.clear();
        s.placement = None;
        let mut done = Vec::new();
        for tag in tick.cancel {
            done.extend(self.cancel(s, tag)?);
        }
        self.admit(s)?;
        let active = self
            .slots
            .iter()
            .filter_map(|v| v.job.as_ref())
            .any(|w| !w.lane.ids.is_empty());
        let budget = if active { self.quantum } else { s.engine.width };
        self.prefill_packed(s, budget)?;
        let prefill_pending = self
            .slots
            .iter()
            .filter_map(|v| v.job.as_ref())
            .any(|w| w.lane.ids.is_empty());
        // If a stream just emitted its first token (often `[THINK]`, token 34) while another
        // prompt is queued to prefill, give it 2 decode steps so visible text flushes before
        // the next multi-thousand-token prefill chunk starts.
        let freshly_started = self
            .slots
            .iter()
            .filter_map(|v| v.job.as_ref())
            .any(|w| w.lane.ids.len() == 1);
        let decode_burst = if prefill_pending {
            if freshly_started { 2 } else { 1 }
        } else {
            4
        };
        for _ in 0..decode_burst {
            let mut rows = Vec::new();
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if let Some(w) = &mut slot.job
                    && !w.lane.ids.is_empty()
                    && w.lane.active()
                {
                    rows.push((i, w.tag, w.start, &mut w.lane));
                }
            }
            if rows.is_empty() {
                break;
            }
            let width = rows.len();
            s.verify_rows(&mut rows)?;
            for w in self.slots.iter_mut().filter_map(|v| v.job.as_mut()) {
                if !w.lane.ids.is_empty() {
                    w.peak = w.peak.max(width);
                }
            }
        }
        for i in 0..self.slots.len() {
            if self.slots[i]
                .job
                .as_ref()
                .is_some_and(|w| !w.lane.ids.is_empty() && !w.lane.active())
            {
                done.push(self.retire(s, i)?);
            }
        }
        let pool = s.engine.pool.as_ref().unwrap();
        Ok(json!({"done":done,"kv_mapped_tokens":pool.used(),"queued":self.queue.len()}))
    }
}
#[path = "driver.rs"]
mod driver;
#[path = "retire.rs"]
mod retire;
