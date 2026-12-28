// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-rank agreement and batched window-key ingest for batched DSpark propose.

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::GpuBackend;

use super::super::cache_recipe::WINDOW;
use super::super::draft_ops;
use super::super::draft_seq::{DraftSeq, Plan, slot_runs};
use super::super::l3;
use super::super::ops;
use super::super::parts;
use super::{Draft, MAX_BATCH, WORD};

/// Per-sequence metadata agreed between rank 0 and workers for one batched pass.
pub(super) type BatchItem = (usize, u32, usize);

impl Draft {
    /// Agree on a batched pass (`0` = abort/fallback; `(rows, active_markov, items)`
    /// with `2..=MAX_BATCH` items of `(batch_idx, token, len)`).
    pub(super) fn agree_batch(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        said: Option<Option<(usize, usize, &[BatchItem])>>,
        stream: u64,
    ) -> Result<Option<(usize, usize, Vec<BatchItem>)>> {
        let Some(comm) = comm.filter(|_| !self.held.is_whole()) else {
            return Ok(said.flatten().map(|(r, m, s)| (r, m, s.to_vec())));
        };
        const MAX_WORDS: usize = 1 + 3 * MAX_BATCH;
        let encode = |v: Option<(usize, usize, &[BatchItem])>| -> [u32; MAX_WORDS] {
            let mut w = [0u32; MAX_WORDS];
            if let Some((rows, active_markov, items)) = v {
                w[0] = ((items.len() as u32) << 16)
                    | ((active_markov as u32 & 0xFF) << 8)
                    | (rows as u32 & 0xFF);
                for (i, &(idx, tok, len)) in items.iter().enumerate() {
                    w[1 + 3 * i] = idx as u32;
                    w[1 + 3 * i + 1] = tok;
                    w[1 + 3 * i + 2] = len as u32;
                }
            }
            w
        };
        let decode = |w: &[u32]| -> Option<(usize, usize, Vec<BatchItem>)> {
            let n = (w[0] >> 16) as usize;
            let active_markov = ((w[0] >> 8) & 0xFF) as usize;
            let rows = (w[0] & 0xFF) as usize;
            if n == 0 || rows == 0 || active_markov == 0 {
                return None;
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push((
                    w[1 + 3 * i] as usize,
                    w[1 + 3 * i + 1],
                    w[1 + 3 * i + 2] as usize,
                ));
            }
            Some((rows, active_markov, out))
        };
        if comm.command_words_max() >= MAX_WORDS {
            let mut words = [0u32; MAX_WORDS];
            if let Some(said) = said {
                words = encode(said);
                comm.send_command_words(&words)?;
            } else {
                comm.recv_command_words(&mut words)?;
            }
            return Ok(decode(&words));
        }
        let word = self.buffers.word.at;
        let mut bytes = [0u8; WORD];
        gpu.synchronize(stream)?;
        if let Some(said) = said {
            for (at, value) in encode(said).into_iter().enumerate() {
                bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            gpu.copy_h2d(&bytes, word)?;
        }
        comm.broadcast(word.0, bytes.len(), 0)?;
        let raw = self.buffers.word.read(gpu, stream)?;
        let words: Vec<u32> = (0..MAX_WORDS)
            .map(|at| u32::from_le_bytes([0, 1, 2, 3].map(|b| raw[at * 4 + b])))
            .collect();
        Ok(decode(&words))
    }

    /// Batched ingest for `seqs`/`plans`: when total new rows across all `B`
    /// sequences fit inside `L3_DECODE_MAX_M` (the steady-state verify path),
    /// reads `main_proj` and each stage's `wkv` ONCE for the whole group.
    pub(super) fn ingest_batch(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        seqs: &[&DraftSeq],
        plans: &[Plan],
        stream: u64,
    ) -> Result<()> {
        let total: usize = plans.iter().map(|p| p.ingest.len()).sum();
        if total == 0 {
            return Ok(());
        }
        let use_batched_l1 = (1..=WINDOW).contains(&total)
            && self.held.range().all(|p| self.main_proj_l1[p].is_some());
        if !use_batched_l1 {
            for (seq, plan) in seqs.iter().zip(plans) {
                self.ingest(gpu, comm, seq, plan, stream)?;
            }
            return Ok(());
        }
        let (b, k) = (&self.buffers, &self.kernels);
        let (hidden, wide) = (self.shape.hidden, self.targets * self.shape.hidden);
        let stride_n = self.held.padded_row_stride(hidden, 16);
        let mut done = 0usize;
        for (seq, plan) in seqs.iter().zip(plans) {
            for (slot, count) in slot_runs(&plan.ingest) {
                l3::act_quant_mx(
                    gpu,
                    &k.l3,
                    seq.means.offset(slot * wide * 2),
                    b.means_q.offset(done * wide),
                    b.means_sf.offset(done * (wide / 32)),
                    count,
                    wide,
                    stream,
                )?;
                done += count;
            }
        }
        for part in self.held.range() {
            let w_l1 = self.main_proj_l1[part].expect("held L1 main_proj");
            let r = self.held.padded_row_range(hidden, 16, part);
            for row0 in (0..total).step_by(l3::L3_WIDE_L1_MAX_M) {
                let sub = (total - row0).min(l3::L3_WIDE_L1_MAX_M);
                let out = b.projected.offset((part * total + row0) * stride_n * 2);
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    b.means_q.offset(row0 * wide),
                    b.means_sf.offset(row0 * (wide / 32)),
                    w_l1,
                    out,
                    sub,
                    r.len(),
                    wide,
                    stride_n,
                    l3::GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            }
        }
        let bytes = total * stride_n * 2;
        parts::gather(
            gpu,
            comm,
            self.held,
            b.projected,
            b.recv,
            bytes,
            bytes,
            stream,
        )?;
        if self.held.is_three() {
            draft_ops::rows_of_parts_clip(
                gpu,
                &self.own,
                b.projected,
                b.main,
                total,
                stride_n,
                self.held.total,
                hidden,
                stream,
            )?;
        } else {
            draft_ops::rows_of_parts(gpu, &self.own, b.projected, b.main, total, stride_n, stream)?;
        }
        self.norm(gpu, b.main, self.main_norm, b.main_normed, total, stream)?;
        let use_keys_mx = (1..=l3::L3_WIDE_L1_MAX_M).contains(&total)
            && self.stages.iter().all(|st| st.l1_for(total).is_some());
        if use_keys_mx {
            let sc = &self.stages[0].shared.scratch.l3;
            l3::act_quant_mx(
                gpu,
                &k.l3,
                b.main_normed,
                sc.act_q,
                sc.act_sf,
                total,
                hidden,
                stream,
            )?;
        } else {
            ops::fp8_quant_dequant(
                gpu,
                k.cache.fp8_quant_dequant,
                b.main_normed,
                b.main_normed,
                total * hidden,
                stream,
            )?;
        }
        let mut spans = Vec::with_capacity(seqs.len());
        for (stage_idx, stage) in self.stages.iter().enumerate() {
            spans.clear();
            for (seq, plan) in seqs.iter().zip(plans) {
                spans.push((seq.windows[stage_idx], plan.ingest.start, plan.ingest.len()));
            }
            stage.main_keys_batch_mx(
                gpu,
                b.main_normed,
                total,
                &spans,
                b.keys,
                b.keys_normed,
                use_keys_mx,
                stream,
            )?;
        }
        Ok(())
    }
}
