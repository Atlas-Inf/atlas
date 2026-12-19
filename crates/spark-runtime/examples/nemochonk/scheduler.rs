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
}
use spill::Key;
struct Work {
    tag: usize,
    start: Instant,
    admission_s: f64,
    lane: Lane,
    cached: usize,
    pos: usize,
    from_disk: bool,
    joined: bool,
    peak: usize,
}
struct Slot {
    job: Option<Work>,
    key: Option<Key>,
    snapshot: P,
    touched: u64,
}
pub(super) struct Scheduler {
    slots: Vec<Slot>,
    queue: VecDeque<Arrival>,
    epoch: u64,
    limit: usize,
    quantum: usize,
    disk: Option<spill::Disk>,
}
impl Scheduler {
    pub fn new(s: &Session<'_>, limit: usize) -> Result<Self> {
        let e = &s.engine;
        let mut slots = Vec::new();
        if e.pool.is_some() {
            for _ in 0..e.banks {
                slots.push(Slot {
                    job: None,
                    key: None,
                    snapshot: e.gpu.alloc(REC)?,
                    touched: 0,
                });
            }
        }
        let quantum = std::env::var("NANO_PREFILL_QUANTUM")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(2048)
            .clamp(128, e.width);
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
        if let (Some(d), Some(k)) = (&mut self.disk, slot.key.take())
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
    fn admit(&mut self, s: &mut Session<'_>) -> Result<()> {
        while let Some(a) = self.queue.front() {
            if self.slots.iter().filter(|slot| slot.job.is_some()).count() >= s.engine.capacity {
                break;
            }
            let req = &a.req;
            let n = req.ids.len() + req.max_tokens;
            let key = Key::new(a.scope.as_deref(), &req.ids);
            let Some((i, cached)) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, v)| v.job.is_none())
                .map(|(i, v)| {
                    (
                        i,
                        v.key
                            .as_ref()
                            .map_or(0, |k| k.matches(a.scope.as_deref(), &key.ids)),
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
            let a = self.queue.pop_front().unwrap();
            let start = Instant::now();
            if cached == 0 {
                self.spill(s, i);
            }
            Self::resize(s, i, n)?;
            let e = &s.engine;
            let g = e.gpu;
            let slot = &mut self.slots[i];

            let mut pos = cached;
            if pos == 0
                && let Some(d) = &mut self.disk
            {
                match d.restore(e, i, slot.snapshot, &key) {
                    Ok(hit) => pos = hit,
                    Err(err) => eprintln!("Nano cold fallback: {err:#}"),
                }
            }
            let state = e.recurrent.offset(i * REC);
            if pos > 0 {
                g.copy_d2d_async(slot.snapshot, state, REC, g.default_stream())?;
            } else {
                g.memset_async(state, 0, REC, g.default_stream())?;
            }
            slot.key = Some(key);
            slot.job = Some(Work {
                tag: a.tag,
                start,
                admission_s: start.elapsed().as_secs_f64(),
                lane: Lane {
                    req: a.req,
                    ids: Vec::new(),
                    ttft: 0.,
                    end: 0.,
                    drafted: 0,
                    accepted: 0,
                    parity: 0,
                },
                cached: pos,
                pos,
                from_disk: pos > 0 && cached == 0,
                joined: occupied,
                peak: 1,
            });
        }
        Ok(())
    }
    fn run_packed(
        s: &mut Session<'_>,
        toks: &[u32],
        pos_cmd: &[u32],
        segs: &[[usize; 4]],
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
        s.engine.seg_count = segs.len() as u32;
        s.engine.seg_max_len = max_len;
        s.engine.seg_meta.clear();
        s.engine.seg_meta.extend_from_slice(segs);
        let res = profile::run(m, g.default_stream(), || s.engine.trunk(m, indexed));
        s.engine.seg_count = 0;
        s.engine.seg_max_len = 0;
        s.engine.seg_meta.clear();
        res?;
        if let Some(pt) = prime_toks {
            s.upload(pt)?;
            s.engine.prime(m)?;
        }
        if score == 1 {
            s.engine.score(0, m, true, VOCAB, false)?;
        } else if score == 2 {
            s.engine.score_sample(0, m)?;
        }
        Ok(())
    }
    fn prefill_packed(&mut self, s: &mut Session<'_>, budget: usize) -> Result<()> {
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
                        active.push((i, w.pos, target, stop));
                    }
                }
            }
            if active.is_empty() {
                break;
            }
            let cap = left.min(s.engine.width);
            let mut take = vec![0usize; active.len()];
            let mut rem = cap;
            while rem > 0 {
                let need: usize = active
                    .iter()
                    .enumerate()
                    .filter(|(k, (_, p, t, _))| take[*k] < t - p)
                    .count();
                if need == 0 {
                    break;
                }
                let share = (rem / need).max(1);
                let mut moved = 0;
                for (k, &(_, p, t, _)) in active.iter().enumerate() {
                    if rem == 0 {
                        break;
                    }
                    let add = (t - p - take[k]).min(share).min(rem);
                    take[k] += add;
                    rem -= add;
                    moved += add;
                }
                if moved == 0 {
                    break;
                }
            }
            let total_m: usize = take.iter().sum();
            let mut toks = Vec::with_capacity(total_m);
            let mut prime = Vec::with_capacity(total_m);
            let mut pos_cmd = Vec::with_capacity(2 + 2 * total_m);
            pos_cmd.extend([(-100i32) as u32, bank as u32]);
            let mut segs = Vec::with_capacity(active.len());
            for (&(i, p, _, _), &len) in active.iter().zip(&take) {
                if len == 0 {
                    continue;
                }
                let tok0 = toks.len();
                let ids = &self.slots[i].job.as_ref().unwrap().lane.req.ids;
                toks.extend_from_slice(&ids[p..p + len]);
                prime.extend_from_slice(&ids[p + 1..p + len + 1]);
                for r in 0..len {
                    pos_cmd.extend([i as u32, (p + r) as u32]);
                }
                segs.push([i, p, tok0, len]);
            }
            Self::run_packed(s, &toks, &pos_cmd, &segs, Some(&prime), 0)?;
            let g = s.engine.gpu;
            let stream = g.default_stream();
            for (&(i, _, _, stop), &len) in active.iter().zip(&take) {
                if len == 0 {
                    continue;
                }
                let slot = &mut self.slots[i];
                let w = slot.job.as_mut().unwrap();
                w.pos += len;
                if w.pos == stop {
                    g.copy_d2d_async(
                        s.engine.recurrent.offset(i * REC),
                        slot.snapshot,
                        REC,
                        stream,
                    )?;
                }
            }
            left -= total_m;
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
            let mut toks = Vec::with_capacity(ready.len());
            let mut pos_cmd = Vec::with_capacity(2 + 2 * ready.len());
            pos_cmd.extend([(-100i32) as u32, bank as u32]);
            let mut segs = Vec::with_capacity(ready.len());
            for (k, &(i, end)) in ready.iter().enumerate() {
                let ids = &self.slots[i].job.as_ref().unwrap().lane.req.ids;
                toks.push(ids[end]);
                pos_cmd.extend([i as u32, end as u32]);
                segs.push([i, end, k, 1]);
            }
            let specs: Vec<_> = ready
                .iter()
                .map(|&(i, _)| self.slots[i].job.as_ref().unwrap().lane.req.sample)
                .collect();
            let any_sample = specs.iter().any(Option::is_some);
            if any_sample {
                let p = sampling::pack_params(&specs)?;
                s.engine.gpu.copy_h2d(&p, s.engine.sample_params)?;
            }
            Self::run_packed(
                s,
                &toks,
                &pos_cmd,
                &segs,
                None,
                if any_sample { 2 } else { 1 },
            )?;
            let g = s.engine.gpu;
            let stream = g.default_stream();
            for (k, &(i, _)) in ready.iter().enumerate() {
                g.copy_d2d_async(
                    s.engine.slot(2).offset(k * 6144),
                    s.engine.slot(25).offset(i * 6144),
                    6144,
                    stream,
                )?;
            }
            let mut raw = vec![0u8; ready.len() * 4];
            g.copy_d2h(s.engine.token(), &mut raw)?;
            for (&(i, _), chunk) in ready.iter().zip(raw.chunks_exact(4)) {
                let token = u32::from_le_bytes(chunk.try_into()?);
                ensure!(token < VOCAB, "invalid first token");
                let w = self.slots[i].job.as_mut().unwrap();
                let l = &mut w.lane;
                l.ids.push(token);
                l.ttft = w.start.elapsed().as_secs_f64();
                l.end = l.ttft;
                if l.req.stream {
                    lanes::emit(w.tag, &[token]);
                }
            }
        }
        Ok(())
    }
    fn advance(&mut self, s: &mut Session<'_>, tick: Tick) -> Result<serde_json::Value> {
        ensure!(
            !self.slots.is_empty(),
            "continuous mode requires dynamic KV"
        );
        ensure!(self.queue.len() + tick.tick.len() <= 128, "queue full");
        for a in &tick.tick {
            let r = &a.req;
            validate(&r.ids, r.max_tokens, self.limit)?;
            ensure!(
                r.images.is_empty()
                    && !r.logprobs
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
        }
        self.queue.extend(tick.tick);
        s.prefix.clear();
        s.placement = None;
        self.admit(s)?;
        let active = self
            .slots
            .iter()
            .filter_map(|v| v.job.as_ref())
            .any(|w| !w.lane.ids.is_empty());
        let budget = if active { self.quantum } else { s.engine.width };
        self.prefill_packed(s, budget)?;
        let mut done = Vec::new();
        for _ in 0..4 {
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
            let slot = &mut self.slots[i];
            if !slot
                .job
                .as_ref()
                .is_some_and(|w| !w.lane.ids.is_empty() && !w.lane.active())
            {
                continue;
            }
            let w = slot.job.take().unwrap();
            let l = w.lane;
            self.epoch += 1;
            slot.touched = self.epoch;
            let keep = slot.key.as_ref().unwrap().ids.len() - 1;
            if keep == 0 {
                slot.key = None;
            }
            Self::resize(s, i, keep)?;
            done.push(json!({"tag":w.tag,"row":{"ids":l.ids,"prompt":l.req.ids.len(),"cached":w.cached,"cache_source":if w.from_disk{"nvme"}else if w.cached>0{"device"}else{"cold"},"joined":w.joined,"peak_lanes":w.peak,"admission_s":w.admission_s,"ttft_s":l.ttft,"elapsed_s":l.end,"drafted":l.drafted,"accepted":l.accepted,"decode_tps":(l.ids.len()-1) as f64/(l.end-l.ttft).max(1e-9)}}));
        }
        let pool = s.engine.pool.as_ref().unwrap();
        Ok(json!({"done":done,"kv_mapped_tokens":pool.used(),"queued":self.queue.len()}))
    }
}
#[path = "driver.rs"]
mod driver;
