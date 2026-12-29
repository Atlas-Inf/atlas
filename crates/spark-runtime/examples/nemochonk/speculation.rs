// SPDX-License-Identifier: AGPL-3.0-only
//! One-token speculative decoding. At position p the target consumes x[p],
//! and the draft cache consumes (target_hidden[p-1], x[p]). On a miss, only
//! the first target row commits. KV beyond the valid position is overwritten.
use super::*;
pub(super) enum Phase {
    Prime(u32),
    Accept,
    Verify(bool, u32),
}
impl Session<'_> {
    pub(super) fn phase(&mut self, pos: usize, phase: Phase) -> Result<()> {
        let e = &self.engine;
        let g = e.gpu;
        let s = g.default_stream();
        if let Phase::Verify(_, token) = phase {
            let mut cmd = [0; 12];
            cmd[..4].copy_from_slice(&((pos - 1) as u32).to_le_bytes());
            cmd[4..8].copy_from_slice(&(pos as u32).to_le_bytes());
            cmd[8..].copy_from_slice(&token.to_le_bytes());
            g.copy_h2d(&cmd, e.pos())?;
        } else if let Phase::Prime(_) = phase {
            g.copy_h2d(&(pos as u32).to_le_bytes(), e.pos())?;
        }
        let indexed = pos + 2 > 2048;
        let idx = match phase {
            Phase::Accept => 12,
            Phase::Prime(8) => 3,
            Phase::Prime(32) if !e.wide(32) => 23,
            Phase::Prime(1) => 4,
            Phase::Prime(n) => return e.prime_from(e.mtp_hidden_src(), n),
            Phase::Verify(screen, _) => (if indexed { 10 } else { 5 }) + usize::from(screen),
        };
        let dispatch = || match phase {
            Phase::Prime(n) => e.prime_from(e.mtp_hidden_src(), n),
            Phase::Accept => {
                // The verifier left the draft id at token[2] and the
                // accepted position in cmd[0]. No host upload is needed.
                g.copy_d2d_async(e.token().offset(8), e.token(), 4, s)?;
                e.prime_from(e.mtp_hidden_src(), 1)?;
                g.copy_d2d_async(e.slot(25), e.slot(2), 6144, s)
            }
            Phase::Verify(screen, _) => {
                g.copy_d2d_async(e.pos().offset(8), e.token(), 4, s)?;
                e.draft(indexed)?;
                launch(
                    g,
                    "nano",
                    "nano_pair_input",
                    [1, 1, 1],
                    32,
                    &[e.token(), e.pos()],
                    &[],
                )?;
                e.verify_pair(screen, indexed)
            }
        };
        if g.debug_sync_kernels() {
            return dispatch();
        }
        if self.graphs[idx].is_none() {
            g.begin_capture(s)?;
            dispatch()?;
            self.graphs[idx] = Some(g.end_capture(s)?);
        }
        if self.capturing {
            return Ok(());
        }
        g.launch_graph(self.graphs[idx].unwrap(), s)
    }
    pub(super) fn upload(&self, ids: &[u32]) -> Result<()> {
        ensure!(ids.len() <= self.engine.width, "oversized input tile");
        // Both the host and CUDA device use little-endian u32.
        #[cfg(target_endian = "little")]
        {
            // SAFETY: immutable view of initialized u32s with identical lifetime,
            // u8 is less aligned. copy_h2d completes before the slice expires.
            let bytes = unsafe {
                std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), std::mem::size_of_val(ids))
            };
            self.engine.gpu.copy_h2d(bytes, self.engine.token())
        }
        #[cfg(target_endian = "big")]
        bail!("little-endian host required")
    }
    pub(super) fn read_token(&self, index: usize) -> Result<u32> {
        let mut b = [0; 4];
        self.engine
            .gpu
            .copy_d2h(self.engine.token().offset(index * 4), &mut b)?;
        let x = u32::from_le_bytes(b);
        ensure!(x < VOCAB, "invalid next token");
        Ok(x)
    }
    pub(super) fn speculate(&mut self, r: Request) -> Result<serde_json::Value> {
        ensure!(
            !self.engine.saved.is_null() && !r.serial && !r.cache,
            "MTP needs draft weights, graphs and an uncached request"
        );
        let g = self.engine.gpu;
        let stream = g.default_stream();
        self.prefix.clear();
        let start = Instant::now();
        g.memset_async(self.engine.recurrent, 0, REC, stream)?;
        let n = r.ids.len();
        let mut pos = 0;
        while pos + 1 < n {
            let m = self.engine.tile(n - 1 - pos);
            self.upload(&r.ids[pos..pos + m])?;
            self.step(pos, m as u32, None, false)?;
            self.upload(&r.ids[pos + 1..pos + m + 1])?;
            self.phase(pos, Phase::Prime(m as u32))?;
            pos += m;
        }
        self.upload(&r.ids[pos..])?;
        self.step(pos, 1, Some(r.screen), false)?;
        let mut x = self.read_token(0)?;
        let mut ids = vec![x];
        if r.stream {
            lanes::emit(0, &ids);
        }
        let ttft = start.elapsed().as_secs_f64();
        if r.screen && !self.engine.count_routes {
            g.copy_d2d_async(self.engine.mtp_hidden_src(), self.engine.slot(25), 6144, stream)?;
            let mut lane = lanes::Lane::new(r, ids, ttft);
            while lane.active() {
                let mut rows = [(0, 0, start, &mut lane)];
                self.verify_rows(&mut rows)?;
            }
            g.synchronize(stream)?;
            let elapsed = start.elapsed().as_secs_f64();
            return Ok(json!({
                "ids": lane.ids,
                "prompt": n,
                "cached": 0,
                "ttft_s": ttft,
                "elapsed_s": elapsed,
                "drafted": lane.drafted,
                "accepted": lane.accepted,
                "decode_tps": (lane.ids.len() - 1) as f64 / (elapsed - ttft).max(1e-9),
            }));
        }
        pos += 1;
        let (mut proposed, mut accepted) = (0, 0);
        let mut shared = 0usize;
        while ids.len() < r.max_tokens && x != r.eos {
            if ids.len() + 1 == r.max_tokens {
                self.upload(&[x])?;
                self.step(pos, 1, Some(r.screen), false)?;
                ids.push(self.read_token(0)?);
                if r.stream {
                    lanes::emit(0, &ids[ids.len() - 1..]);
                }
                break;
            }
            // A single round trip returns the proposal plus both target choices.
            self.phase(pos, Phase::Verify(r.screen, x))?;
            let mut results = [0; 12];
            g.copy_d2h(self.engine.token(), &mut results)?;
            let bonus = u32::from_le_bytes(results[..4].try_into()?);
            let first = u32::from_le_bytes(results[4..8].try_into()?);
            let d = u32::from_le_bytes(results[8..].try_into()?);
            ensure!(
                first < VOCAB && d < VOCAB && bonus < VOCAB,
                "non-finite speculative logits"
            );
            if self.engine.count_routes {
                let mut routes = [0u8; 28 * 80];
                g.copy_d2h(self.engine.slot(16), &mut routes)?;
                for layer in routes.chunks_exact(80) {
                    let (a, b) = layer.split_at(40);
                    shared += a
                        .chunks_exact(4)
                        .filter(|x| b.chunks_exact(4).any(|y| *x == y))
                        .count();
                }
            }
            proposed += 1;
            let begin = ids.len();
            ids.push(first);
            if first == r.eos {
                if r.stream {
                    lanes::emit(0, &ids[begin..]);
                }
                break;
            }
            if first == d {
                accepted += 1;
                x = bonus;
                ids.push(x);
                self.phase(pos, Phase::Accept)?;
                pos += 2;
            } else {
                g.copy_d2d_async(self.engine.saved, self.engine.recurrent, REC, stream)?;
                x = first;
                pos += 1;
            }
            if r.stream {
                lanes::emit(0, &ids[begin..]);
            }
        }
        g.synchronize(stream)?;
        let elapsed = start.elapsed().as_secs_f64();
        let mut result = json!({"ids":ids,"prompt":n,"cached":0,"ttft_s":ttft,"elapsed_s":elapsed,
        "drafted":proposed,"accepted":accepted,"decode_tps":(ids.len()-1) as f64/(elapsed-ttft).max(1e-9)});
        if self.engine.count_routes {
            result["shared_expert_slots"] = json!(shared);
            result["second_expert_slots"] = json!(proposed * 28 * 10);
        }
        Ok(result)
    }
}
