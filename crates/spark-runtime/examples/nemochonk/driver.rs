// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
impl Scheduler {
    // Capture against the stable virtual addresses before announcing readiness.
    // Do not launch kernels or commit physical pages for inactive histories.
    pub fn prepare(&mut self, s: &mut Session<'_>) -> Result<()> {
        if s.engine.gpu.debug_sync_kernels() {
            return Ok(());
        }
        s.capturing = true;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let original = Self::bind(s, i, &mut slot.graphs);
            for pos in [0, 2048] {
                if pos >= self.limit {
                    continue;
                }
                s.step(pos, 1, Some(true), false)?;
                for n in [1, 8, 32] {
                    if n > s.engine.width || pos + n > self.limit {
                        continue;
                    }
                    s.step(pos, n as u32, None, false)?;
                    if pos == 0 {
                        s.phase(0, Phase::Prime(n as u32))?;
                    }
                }
            }
            Self::unbind(s, original, &mut slot.graphs);
        }
        s.capturing = false;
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
    fn dispatch(&mut self, s: &mut Session<'_>, line: &str) -> Result<serde_json::Value> {
        if line.trim_start().starts_with('[') {
            let rs: Vec<Request> = serde_json::from_str(line)?;
            self.legacy(s, &rs)?;
            return s.batch(rs);
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Command {
            Step(Tick),
            Single(Request),
        }
        match serde_json::from_str(line)? {
            Command::Step(t) => self.advance(s, t),
            Command::Single(r) => {
                self.legacy(s, std::slice::from_ref(&r))?;
                s.run(r)
            }
        }
    }
    pub fn serve(&mut self, s: &mut Session<'_>) -> Result<()> {
        for line in io::stdin().lock().lines() {
            match self.dispatch(s, &line?) {
                Ok(v) => println!("{v}"),
                Err(err) => {
                    // A partial forward can dirty any active lane. Never serve a
                    // checkpoint whose matching recurrent state is uncertain.
                    s.prefix.clear();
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
            for graph in self.slots[i].graphs.iter().flatten() {
                g.destroy_graph(*graph)?;
            }
        }
        for graph in s.graphs.iter().flatten() {
            g.destroy_graph(*graph)?;
        }
        Ok(())
    }
}
