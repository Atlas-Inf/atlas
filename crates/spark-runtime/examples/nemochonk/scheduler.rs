// SPDX-License-Identifier: AGPL-3.0-only
//! An owner tick accepts new requests, advances bounded prefill work and
//! verifies the live rows. A slot retains its immutable prompt KV and a
//! recurrent checkpoint after the request leaves the decode graph.
use super::*;
use lanes::Lane;
use sha2::{Digest, Sha256};
use speculation::Phase;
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

struct Key {
    scope: [u8; 32],
    ids: Vec<u32>,
}
fn scope_id(scope: Option<&str>) -> [u8; 32] {
    Sha256::digest(scope.unwrap_or("").as_bytes()).into()
}
impl Key {
    fn new(scope: Option<&str>, ids: &[u32]) -> Self {
        // MTP key at p also incorporates x[p+1]. Match that token but
        // recompute its target row. A closed thinking block can disappear
        // when the assistant reply is rendered back into the chat template.
        let n = if ids.ends_with(&[34, 35]) && ids.len() > 3 {
            ids.len() - 2
        } else {
            ids.len()
        };
        Self {
            scope: scope_id(scope),
            ids: ids[..n].to_vec(),
        }
    }
    fn matches(&self, scope: Option<&str>, ids: &[u32]) -> usize {
        if self.scope == scope_id(scope) && ids.starts_with(&self.ids) {
            self.ids.len() - 1
        } else {
            0
        }
    }
}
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
    graphs: [Option<GraphHandle>; GRAPH_COUNT],
}
pub(super) struct Scheduler {
    slots: Vec<Slot>,
    queue: VecDeque<Arrival>,
    epoch: u64,
    limit: usize,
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
                    graphs: [None; GRAPH_COUNT],
                });
            }
        }
        Ok(Self {
            slots,
            queue: VecDeque::new(),
            epoch: 0,
            limit,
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
    // No KV copy. Prompt graphs reference each bank directly, and the
    // decode graphs work on the entire reservation using live lane indices.
    fn bind(
        s: &mut Session<'_>,
        i: usize,
        graphs: &mut [Option<GraphHandle>; GRAPH_COUNT],
    ) -> (P, P, P) {
        let e = &mut s.engine;
        let saved = (e.kv, e.recurrent, e.saved);
        e.kv = e.kv.offset(i * 9 * e.cap as usize * 1280);
        e.recurrent = e.recurrent.offset(i * REC);
        e.saved = e.saved.offset(i * REC);
        std::mem::swap(graphs, &mut s.graphs);
        saved
    }
    fn unbind(
        s: &mut Session<'_>,
        original: (P, P, P),
        graphs: &mut [Option<GraphHandle>; GRAPH_COUNT],
    ) {
        (s.engine.kv, s.engine.recurrent, s.engine.saved) = original;
        std::mem::swap(graphs, &mut s.graphs);
    }
    fn prefill(&mut self, s: &mut Session<'_>, i: usize, quantum: usize) -> Result<()> {
        let slot = &mut self.slots[i];
        let Some(w) = slot.job.as_mut() else {
            return Ok(());
        };
        if !w.lane.ids.is_empty() {
            return Ok(());
        }
        let l = &mut w.lane;
        let e = &mut s.engine;
        let g = e.gpu;
        let original = Self::bind(s, i, &mut slot.graphs);
        let result = (|| -> Result<()> {
            let ids = &l.req.ids;
            let stop = slot.key.as_ref().unwrap().ids.len() - 1;
            let end = ids.len() - 1;
            let mut left = quantum;
            while w.pos < end {
                let next = if w.pos < stop { stop } else { end };
                let m = s.engine.tile((next - w.pos).min(left));
                s.upload(&ids[w.pos..w.pos + m])?;
                s.step(w.pos, m as u32, None, false)?;
                s.upload(&ids[w.pos + 1..w.pos + m + 1])?;
                s.phase(w.pos, Phase::Prime(m as u32))?;
                w.pos += m;
                left -= m;
                if w.pos == stop {
                    g.copy_d2d_async(s.engine.recurrent, slot.snapshot, REC, g.default_stream())?;
                }
                if left == 0 && w.pos < end {
                    return Ok(());
                }
            }
            s.upload(&ids[end..])?;
            s.step(end, 1, Some(true), false)?;
            let token = s.read_token(0)?;
            g.copy_d2d_async(
                s.engine.slot(2),
                s.engine.slot(25).offset(i * 6144),
                6144,
                g.default_stream(),
            )?;
            l.ids.push(token);
            l.ttft = w.start.elapsed().as_secs_f64();
            l.end = l.ttft;
            if l.req.stream {
                lanes::emit(w.tag, &[token]);
            }
            Ok(())
        })();
        Self::unbind(s, original, &mut slot.graphs);
        result
    }
    fn advance(&mut self, s: &mut Session<'_>, tick: Tick) -> Result<serde_json::Value> {
        ensure!(
            !self.slots.is_empty(),
            "continuous mode requires dynamic KV"
        );
        ensure!(self.queue.len() + tick.tick.len() <= 64, "queue full");
        for a in &tick.tick {
            let r = &a.req;
            validate(&r.ids, r.max_tokens, self.limit)?;
            ensure!(
                r.mtp
                    && r.screen
                    && r.images.is_empty()
                    && !r.logprobs
                    && !r.serial
                    && !r.cache
                    && r.eos <= VOCAB
                    && r.sample.is_none(),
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
        let quantum = if active { 512 } else { s.engine.width };
        for i in 0..self.slots.len() {
            self.prefill(s, i, quantum)?;
        }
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
