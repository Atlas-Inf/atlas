// SPDX-License-Identifier: AGPL-3.0-only
//! Shared verification for static and continuously admitted requests. Prefill in reverse
//! order using the original graphs. Retire finished slots without moving
//! caches or executing dummy rows. One CUDA graph per live width and regime.
use super::*;
pub(super) fn emit(lane: usize, chunk: &[u32]) {
    println!("{}", json!({"lane":lane,"chunk":chunk}));
}

impl Engine<'_> {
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
        self.score(0, n * 2, true, VOCAB)?;
        stage("nano_lanes_pick", 1, 32, &[self.token(), self.pos()], &[n])?;
        stage(
            "nano_lanes_hidden",
            n,
            256,
            &[
                self.slot(2),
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
}
pub(super) struct Lane {
    pub(super) req: Request,
    pub(super) ids: Vec<u32>,
    pub(super) ttft: f64,
    pub(super) end: f64,
    pub(super) drafted: usize,
    pub(super) accepted: usize,
}
impl Lane {
    pub(super) fn active(&self) -> bool {
        self.ids.len() < self.req.max_tokens && self.ids.last() != Some(&self.req.eos)
    }
    fn position(&self) -> usize {
        self.req.ids.len() + self.ids.len() - 1
    }
}
impl Session<'_> {
    fn lane_graph(&mut self, n: usize, indexed: bool) -> Result<()> {
        let idx = 13 + (n - 1) * 2 + usize::from(indexed);
        let g = self.engine.gpu;
        let stream = g.default_stream();
        if self.graphs[idx].is_none() {
            self.engine.parallel = n as u32;
            let capture = (|| -> Result<GraphHandle> {
                g.begin_capture(stream)?;
                self.engine.verify_lanes(indexed)?;
                g.end_capture(stream)
            })();
            self.engine.parallel = 0;
            self.graphs[idx] = Some(capture?);
        }
        g.launch_graph(self.graphs[idx].unwrap(), stream)
    }

    pub(super) fn verify_rows(
        &mut self,
        live: &mut [(usize, usize, Instant, &mut Lane)],
    ) -> Result<()> {
        let bank = 9 * self.engine.cap as usize;
        let g = self.engine.gpu;
        let stream = g.default_stream();
        let mut cmd = vec![u32::MAX, bank as u32];
        let mut indexed = false;
        for &(i, _, _, ref l) in live.iter() {
            let pos = l.position();
            indexed |= pos + 2 > 2048;
            cmd.extend([i as u32, (pos - 1) as u32, *l.ids.last().unwrap()]);
        }
        let bytes: Vec<_> = cmd.into_iter().flat_map(u32::to_le_bytes).collect();
        g.copy_h2d(&bytes, self.engine.pos())?;
        self.lane_graph(live.len(), indexed)?;
        let mut results = [0u8; 48];
        g.copy_d2h(
            self.engine.token().offset(64),
            &mut results[..live.len() * 12],
        )?;
        for ((i, tag, start, l), row) in live.iter_mut().zip(results.chunks_exact(12)) {
            let first = u32::from_le_bytes(row[..4].try_into()?);
            let bonus = u32::from_le_bytes(row[4..8].try_into()?);
            let proposal = u32::from_le_bytes(row[8..].try_into()?);
            ensure!(
                first < VOCAB && bonus < VOCAB && proposal < VOCAB,
                "invalid batch logits"
            );
            let begin = l.ids.len();
            l.drafted += 1;
            l.ids.push(first);
            if l.active() {
                if first == proposal {
                    l.accepted += 1;
                    l.ids.push(bonus);
                } else {
                    let e = &self.engine;
                    g.copy_d2d_async(
                        e.saved.offset(*i * REC),
                        e.recurrent.offset(*i * REC),
                        REC,
                        stream,
                    )?;
                }
            }
            l.end = start.elapsed().as_secs_f64();
            if l.req.stream {
                emit(*tag, &l.ids[begin..]);
            }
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
            .map(|req| Lane {
                req,
                ids: Vec::new(),
                ttft: 0.,
                end: 0.,
                accepted: 0,
                drafted: 0,
            })
            .collect();
        let start = Instant::now();
        for (i, l) in lanes.iter_mut().enumerate().rev() {
            let r = &mut l.req;
            let one = self.run(Request {
                images: std::mem::take(&mut r.images),
                logprobs: false,
                cache_salt: None,
                sample: None,
                ids: r.ids.clone(),
                max_tokens: 1,
                eos: r.eos,
                screen: true,
                cache: false,
                serial: false,
                mtp: true,
                stream: false,
            })?;
            let token = one["ids"][0].as_u64().context("missing first token")? as u32;
            let e = &self.engine;
            if i != 0 {
                g.copy_d2d_async(e.recurrent, e.recurrent.offset(i * REC), REC, stream)?;
                for j in 0..9 {
                    let from = e.kv.offset(j * e.cap as usize * 1280);
                    g.copy_d2d_async(
                        from,
                        from.offset(i * bank * 1280),
                        r.ids.len() * 1280,
                        stream,
                    )?;
                }
            }
            g.copy_d2d_async(e.slot(2), e.slot(25).offset(i * 6144), 6144, stream)?;
            l.ids.push(token);
            l.ttft = start.elapsed().as_secs_f64();
            l.end = l.ttft;
            if r.stream {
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
