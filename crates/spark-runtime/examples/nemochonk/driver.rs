// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
impl<'g> Scheduler<'g> {
    pub fn prepare(&mut self, s: &mut Session<'g>) -> Result<()> {
        if self.slots.is_empty()
            || s.engine.gpu.debug_sync_kernels()
            || std::env::var("NANO_PRECAPTURE").as_deref() == Ok("0")
        {
            return Ok(());
        }
        // Pre-capture the hot decode and prompt-end lane graphs at startup (without
        // launching them) so Round 1 of replay, decode, staggered C4, and C8 pays zero
        // lazy CUDA-graph capture stall.
        let cap = s.engine.capacity;
        let has_df2 = s.engine.dflash2.is_some();
        for indexed in [false, true] {
            let _ = s.ensure_lane_graph(1, indexed, 201);
            if has_df2 {
                let _ = s.ensure_lane_graph(1, indexed, 203);
                for mode in [74u16, 77u16, 85u16] {
                    let _ = s.ensure_lane_graph(1, indexed, mode);
                }
            }
        }
        for n in [1usize, 2, 3, 4] {
            if n <= cap {
                let _ = s.ensure_lane_graph(n, false, 1);
                let _ = s.ensure_lane_graph(n, true, 1);
            }
        }
        if 2 <= cap {
            let _ = s.ensure_lane_graph(2, false, 3);
        }
        if 8 <= cap {
            let _ = s.ensure_lane_graph(8, false, 1);
            let _ = s.ensure_lane_graph(8, false, 0);
            let _ = s.ensure_lane_graph(8, false, 201);
            if has_df2 {
                let _ = s.ensure_lane_graph(8, false, 203);
            }
        }
        if !s.engine.codes.is_null() || !s.engine.cert_q.is_null() {
            s.capturing = true;
            let _ = s.step(0, 1, Some(true), false);
            let _ = s.step(4096, 1, Some(true), false);
            s.capturing = false;
        }
        Ok(())
    }
    fn legacy(&mut self, s: &mut Session<'_>, rs: &[Request]) -> Result<()> {
        ensure!(
            !rs.is_empty() && rs.len() <= s.engine.capacity,
            "invalid legacy batch"
        );
        ensure!(
            self.queue.is_empty() && self.slots.iter().all(|v| v.job.is_none()),
            "drain live requests first"
        );
        for r in rs {
            validate(&r.ids, r.max_tokens, self.limit)?
        }
        if self.slots.is_empty() {
            return Ok(());
        }
        let mut sizes: Vec<_> = rs.iter().map(|r| r.ids.len() + r.max_tokens).collect();
        // The legacy batch pre-fills each request in bank zero.
        sizes[0] = *sizes.iter().max().unwrap();
        let total: usize = sizes.iter().map(|n| pages::rounded(*n)).sum();
        ensure!(
            total <= s.engine.pool.as_ref().unwrap().limit,
            "batch exceeds physical KV budget"
        );
        for i in 0..sizes.len() {
            self.spill(s, i);
            if i != 0 || sizes.len() > 1 {
                Self::resize(s, i, 0)?;
            }
        }
        for j in sizes.len()..self.slots.len() {
            let pool = s.engine.pool.as_ref().unwrap();
            if pool.used() - pool.size(0) + total > pool.limit {
                self.spill(s, j);
                Self::resize(s, j, 0)?;
            }
        }
        for (i, n) in sizes.into_iter().enumerate() {
            Self::resize(s, i, n)?;
        }
        Ok(())
    }
    fn dispatch(&mut self, s: &mut Session<'g>, line: &str) -> Result<serde_json::Value> {
        let mut out = if line.trim_start().starts_with('[') {
            let mut rs: Vec<Request> = serde_json::from_str(line)?;
            for r in &mut rs {
                r.decode_ids()?;
            }
            self.legacy(s, &rs)?;
            s.batch(rs)?
        } else {
            #[derive(Deserialize)]
            #[serde(untagged)]
            enum Command {
                Step(Tick),
                Single(Request),
            }
            match serde_json::from_str(line)? {
                Command::Step(mut t) => {
                    for a in &mut t.tick {
                        a.req.decode_ids()?;
                    }
                    self.advance(s, t)?
                }
                Command::Single(mut r) => {
                    r.decode_ids()?;
                    self.legacy(s, std::slice::from_ref(&r))?;
                    s.run(r)?
                }
            }
        };
        let (vc, ve) = s.tower.take_cache_delta();
        if let Some(obj) = out.as_object_mut() {
            if !vc.is_empty() {
                obj.insert("vision_cached".into(), json!(vc));
            }
            if !ve.is_empty() {
                obj.insert("vision_evicted".into(), json!(ve));
            }
        }
        Ok(out)
    }
    pub fn serve(&mut self, s: &mut Session<'g>) -> Result<()> {
        for line in io::stdin().lock().lines() {
            match self.dispatch(s, &line?) {
                Ok(v) => println!("{v}"),
                Err(err) => {
                    // A partial forward can dirty any active lane. Never serve a
                    // checkpoint whose matching recurrent state is uncertain.
                    let _ = s.engine.gpu.synchronize(s.engine.gpu.default_stream());
                    s.prefix.clear();
                    s.placement = None;
                    s.tower.clear_cache();
                    self.queue.clear();
                    for slot in &mut self.slots {
                        slot.job = None;
                        slot.key = None;
                    }
                    if let Some(p) = &mut s.engine.pool {
                        for i in 0..self.slots.len() {
                            p.resize(s.engine.gpu, i, 0)?;
                        }
                    }
                    println!("{}", json!({"error":format!("{err:#}")}));
                }
            }
        }
        let g = s.engine.gpu;
        g.synchronize(g.default_stream())?;
        for i in 0..self.slots.len() {
            if self.slots[i].job.is_none() {
                self.spill(s, i)
            }
        }
        for graph in s.graphs.iter().flatten() {
            g.destroy_graph(*graph)?;
        }
        for graph in s.lane_graphs.values() {
            g.destroy_graph(*graph)?;
        }
        Ok(())
    }
}
