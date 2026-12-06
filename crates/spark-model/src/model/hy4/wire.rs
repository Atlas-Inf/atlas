// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
pub(super) const MULTI_PROPOSE: u32 = 14;
pub(super) const ALLOC: u32 = 1;
pub(super) const ROW: u32 = 2;
pub(super) const FREE: u32 = 3;
pub(super) const STOP: u32 = u32::MAX;
impl Hy4Model {
    pub(super) fn eager_stream(&self, caller: u64) -> Result<u64> {
        let gpu = self.borrow_owner().gpu.as_ref();
        let stream = gpu.default_stream();
        if caller != stream {
            gpu.synchronize(caller)?;
        }
        Ok(stream)
    }
    pub(super) fn send(&self, words: [u32; 4]) -> Result<()> {
        let s = self.borrow_owner();
        let r = self.borrow_dependent();
        if let Some(c) = s.comm.as_deref().filter(|c| c.world_size() > 1) {
            ensure!(c.rank() == 0, "Hy4 command sender must be rank zero");
            if (1..=c.command_words_max()).contains(&words.len()) {
                s.gpu.synchronize(s.gpu.default_stream())?;
                return c.send_command_words(&words);
            }
            s.gpu.copy_h2d(
                &words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
                r.command,
            )?;
            c.broadcast(r.command.0, 4, 0)?;
            c.broadcast(r.command.offset(4).0, 12, 0)?;
        }
        Ok(())
    }
    pub(super) fn worker(&self) -> Result<bool> {
        let s = self.borrow_owner();
        let r = self.borrow_dependent();
        let c = s
            .comm
            .as_deref()
            .context("Hy4 worker communicator missing")?;
        ensure!(
            c.world_size() > 1 && c.rank() != 0,
            "Hy4 worker rank mismatch"
        );
        let words: [u32; 4] = if c.command_words_max() >= 4 {
            let mut words = [0u32; 4];
            c.recv_command_words(&mut words)?;
            s.gpu.synchronize(s.gpu.default_stream())?;
            words
        } else {
            c.receive_idle_command_word(r.command.0)?;
            c.broadcast(r.command.offset(4).0, 12, 0)?;
            let mut bytes = [0; 16];
            s.gpu.copy_d2h(r.command, &mut bytes)?;
            let mut words = [0u32; 4];
            for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                *word = u32::from_le_bytes(chunk.try_into().unwrap());
            }
            words
        };
        let slot = words[1] as usize;
        let stream = s.gpu.default_stream();
        match words[0] {
            draft::PROPOSE => {
                r.propose(s, slot, words[2], words[3] as usize, stream)?;
            }
            speculation::CHECKPOINT => {
                r.checkpoint(slot, words[2] as usize, stream)?;
            }
            speculation::COMMIT => {
                r.commit(s, slot, words[2] as usize, words[3] as usize, stream)?;
            }
            prefix_cache::PREFIX_SAVE => {
                r.save_prefix(s, slot, words[2] as usize, stream)?;
            }
            prefix_cache::PREFIX_RESTORE => {
                r.restore_prefix(slot, words[2] as usize, words[3] as usize, stream)?;
            }
            ALLOC => {
                let requests = r.requests.lock();
                if let Some(request) = requests.get(&slot) {
                    ensure!(
                        request.borrow_dependent().history.is_empty(),
                        "Hy4 cannot reallocate an active worker slot"
                    );
                } else {
                    drop(requests);
                    r.allocate(s, slot)?;
                }
            }
            ROW => {
                let requests = r.requests.lock();
                let request = requests.get(&slot).context("Hy4 worker slot missing")?;
                ensure!(
                    request.borrow_dependent().history.len() == words[3] as usize,
                    "Hy4 worker position mismatch"
                );
                drop(requests);
                r.row(s, slot, words[2], stream)?;
            }
            batch::BATCH | batch::LAST | batch::VERIFY => {
                let count = words[2] as usize;
                // VERIFY reads the decode-sized workspace, BATCH/LAST the wide
                // prefill workspace; both ranks must agree on the buffer.
                let ws = if words[0] == batch::VERIFY {
                    &r.multi
                } else {
                    &r.prefill
                };
                ensure!(
                    count > 0 && count <= ws.capacity,
                    "Hy4 worker batch geometry"
                );
                {
                    let requests = r.requests.lock();
                    let request = requests
                        .get(&slot)
                        .context("Hy4 worker batch slot missing")?;
                    ensure!(
                        request.borrow_dependent().history.len() == words[3] as usize,
                        "Hy4 worker batch position mismatch"
                    );
                }
                c.broadcast(ws.tokens.0, count * 4, 0)?;
                let mut bytes = vec![0; count * 4];
                s.gpu.copy_d2h(ws.tokens, &mut bytes)?;
                let tokens = bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                r.rows(s, slot, &tokens, words[0], stream)?;
            }
            MULTI_PROPOSE => {
                let lanes = words[1] as usize;
                let count = words[2] as usize;
                let payload_words = words[3] as usize;
                ensure!(
                    (2..=crate::layers::hy4::dfly::LANES).contains(&lanes)
                        && (1..=8).contains(&count)
                        && payload_words == 2 * lanes
                        && payload_words <= r.prefill.capacity,
                    "Hy4 worker multi-propose geometry"
                );
                let payload: Vec<u32> = if (1..=c.command_words_max()).contains(&payload_words) {
                    let mut buf = vec![0u32; payload_words];
                    c.recv_command_words(&mut buf)?;
                    s.gpu.synchronize(s.gpu.default_stream())?;
                    buf
                } else {
                    c.broadcast(r.prefill.tokens.0, payload_words * 4, 0)?;
                    let mut bytes = vec![0u8; payload_words * 4];
                    s.gpu.copy_d2h(r.prefill.tokens, &mut bytes)?;
                    bytes
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                        .collect()
                };
                let slots: Vec<usize> = (0..lanes).map(|i| payload[2 * i] as usize).collect();
                let bonuses: Vec<u32> = (0..lanes).map(|i| payload[2 * i + 1]).collect();
                r.propose_multi(s, &slots, &bonuses, count, stream)?;
            }
            multi_seq::MULTI_DECODE | multi_seq::MULTI_VERIFY => {
                let seq_count = words[1] as usize;
                let total_rows = words[2] as usize;
                let payload_words = words[3] as usize;
                ensure!(
                    seq_count > 1
                        && seq_count <= r.max_batch
                        && total_rows >= seq_count
                        && total_rows <= r.multi.capacity
                        && payload_words == 3 * seq_count + total_rows
                        && payload_words <= r.prefill.capacity,
                    "Hy4 worker multi-seq geometry"
                );
                let payload: Vec<u32> = if (1..=c.command_words_max()).contains(&payload_words) {
                    let mut buf = vec![0u32; payload_words];
                    c.recv_command_words(&mut buf)?;
                    s.gpu.synchronize(s.gpu.default_stream())?;
                    buf
                } else {
                    c.broadcast(r.prefill.tokens.0, payload_words * 4, 0)?;
                    let mut bytes = vec![0u8; payload_words * 4];
                    s.gpu.copy_d2h(r.prefill.tokens, &mut bytes)?;
                    bytes
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                        .collect()
                };
                let flat_tokens = &payload[3 * seq_count..];
                s.gpu.copy_h2d(
                    &flat_tokens
                        .iter()
                        .flat_map(|t| t.to_le_bytes())
                        .collect::<Vec<_>>(),
                    r.multi.tokens,
                )?;
                let mut spans = Vec::with_capacity(seq_count);
                let mut off = 0usize;
                for i in 0..seq_count {
                    let seq_slot = payload[3 * i] as usize;
                    let k = payload[3 * i + 1] as usize;
                    let pos = payload[3 * i + 2] as usize;
                    ensure!(
                        k > 0 && off + k <= flat_tokens.len(),
                        "Hy4 worker multi-seq span bounds"
                    );
                    spans.push((seq_slot, pos, &flat_tokens[off..off + k]));
                    off += k;
                }
                ensure!(off == flat_tokens.len(), "Hy4 worker multi-seq span sum");
                r.rows_multi(s, &spans, flat_tokens, words[0], stream)?;
            }
            FREE => {
                s.gpu.synchronize(stream)?;
                r.requests.lock().remove(&slot);
            }
            STOP => return Ok(false),
            op => anyhow::bail!("Hy4 unknown eager command {op}"),
        }
        Ok(true)
    }
    pub(super) fn forward_token(
        &self,
        token: u32,
        seq: &mut crate::traits::SequenceState,
        stream: u64,
    ) -> Result<DevicePtr> {
        let s = self.borrow_owner();
        let r = self.borrow_dependent();
        let stream = self.eager_stream(stream)?;
        {
            let requests = r.requests.lock();
            let request = requests
                .get(&seq.slot_idx)
                .context("Hy4 sequence not allocated")?;
            ensure!(
                request.borrow_dependent().history.len() == seq.seq_len
                    && seq.seq_len < s.max_seq
                    && (token as usize) < s.config.vocab_size,
                "Hy4 sequence position/token mismatch"
            );
        }
        let control = crate::layers::hy4::timing::enabled().then(std::time::Instant::now);
        self.send([
            ROW,
            u32::try_from(seq.slot_idx)?,
            token,
            u32::try_from(seq.seq_len)?,
        ])?;
        if let Some(start) = control {
            tracing::info!(
                "HY4_CONTROL position={} broadcasts_ms={:.6}",
                seq.seq_len,
                start.elapsed().as_secs_f64() * 1000.,
            );
        }
        let ptr = r.row(s, seq.slot_idx, token, stream)?;
        r.verify_logits
            .store(false, std::sync::atomic::Ordering::Relaxed);
        r.head_rows.store(0, std::sync::atomic::Ordering::Relaxed);
        seq.tokens.push(token);
        seq.seq_len += 1;
        Ok(ptr)
    }
}
