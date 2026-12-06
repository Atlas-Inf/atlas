// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use crate::layers::hy4::batch::{self, MAX_ROWS};
use crate::layers::hy4::timing;
use crate::traits::SequenceState;
use spark_runtime::kernel_args::KernelLaunch;
use std::sync::atomic::Ordering;

pub(super) const MULTI_DECODE: u32 = 12;
pub(super) const MULTI_VERIFY: u32 = 13;

/// `ATLAS_HY4_MULTI_SEQ_BATCH`: shared-trunk multi-sequence `decode_batch`
/// (`MULTI_DECODE`) and `decode_verify_batched` (`MULTI_VERIFY`). Default ON
/// (`!= "0"`); setting `=0` restores the per-sequence loop for A/B testing.
pub(super) fn enabled() -> bool {
    std::env::var("ATLAS_HY4_MULTI_SEQ_BATCH").ok().as_deref() != Some("0")
}

impl Runtime<'_> {
    pub(super) fn rows_multi(
        &self,
        s: &Shared,
        spans: &[(usize, usize, &[u32])],
        flat_tokens: &[u32],
        op: u32,
        stream: u64,
    ) -> Result<DevicePtr> {
        let w = &self.multi;
        let total_rows = flat_tokens.len();
        ensure!(
            spans.len() > 1
                && spans.len() <= self.max_batch
                && total_rows >= spans.len()
                && total_rows <= w.capacity
                && matches!(op, MULTI_DECODE | MULTI_VERIFY)
                && spans.iter().map(|(_, _, t)| t.len()).sum::<usize>() == total_rows,
            "Hy4 invalid multi-seq batch geometry"
        );
        for i in 0..spans.len() {
            ensure!(
                !spans[i].2.is_empty()
                    && (op != MULTI_DECODE || spans[i].2.len() == 1)
                    && (op != MULTI_VERIFY || spans[i].2.len() <= MAX_ROWS)
                    && spans[i + 1..].iter().all(|other| other.0 != spans[i].0),
                "Hy4 duplicate or out-of-range multi-seq span"
            );
        }
        let mut requests = self.requests.lock();
        let mut offsets = Vec::with_capacity(spans.len());
        let mut histories = Vec::with_capacity(spans.len());
        let mut positions_per_seq = Vec::with_capacity(spans.len());
        let mut cur_off = 0usize;
        for &(slot, pos, toks) in spans {
            let cell = requests
                .get(&slot)
                .context("Hy4 multi-seq request slot missing")?;
            let data = cell.borrow_dependent();
            ensure!(
                !data.poisoned
                    && data.history.len() == pos
                    && pos.checked_add(toks.len()).is_some_and(|n| n <= s.max_seq)
                    && toks.iter().all(|t| (*t as usize) < s.config.vocab_size),
                "Hy4 multi-seq state/position/token mismatch"
            );
            let mut h_seq = data.history.clone();
            h_seq.extend_from_slice(toks);
            histories.push(h_seq);
            positions_per_seq.push(
                (pos..pos + toks.len())
                    .map(|p| [p as i64; 3])
                    .collect::<Vec<_>>(),
            );
            offsets.push(cur_off);
            cur_off += toks.len();
        }
        let result = (|| -> Result<DevicePtr> {
            let gpu = s.gpu.as_ref();
            let h = s.config.hidden_size;
            let row_span = timing::span("other", stream)?;
            KernelLaunch::new(
                gpu,
                gpu.op_cache()
                    .kernel(gpu, "hy4_model", "hy4_model_batch_embed")?,
            )
            .grid([(4 * h).div_ceil(256) as u32, total_rows as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(self.embed)
            .arg_ptr(w.tokens)
            .arg_ptr(w.highway)
            .arg_u32(h as u32)
            .launch(stream)?;
            for (layer_idx, layer_cell) in self.layers.iter().enumerate() {
                let b = layer_cell.borrow_dependent();
                if b.engram.is_some() {
                    let _engram = timing::span("engram", stream)?;
                    for (idx, &(slot, pos, _)) in spans.iter().enumerate() {
                        let row_off = offsets[idx];
                        let cell = requests
                            .get_mut(&slot)
                            .context("Hy4 multi-seq slot missing")?;
                        cell.with_dependent_mut(|owner, data| {
                            let e = owner.layers[layer_idx]
                                .borrow_dependent()
                                .engram
                                .as_ref()
                                .context("Hy4 batch Engram layer")?;
                            e.forward_batch(
                                w.highway.offset(row_off * 4 * h * 2),
                                &histories[idx],
                                pos,
                                data.engram.as_mut().context("Hy4 batch Engram scratch")?,
                                s.comm.as_deref(),
                                stream,
                            )
                        })?;
                    }
                }
                let hc = timing::span("ihc_norms", stream)?;
                b.hc_attn.collapse_norm(
                    gpu,
                    w.highway,
                    b.input_norm,
                    w.normed,
                    w.post,
                    total_rows as u32,
                    stream,
                )?;
                drop(hc);
                let attn = timing::span("attention", stream)?;
                for (idx, &(slot, _, toks)) in spans.iter().enumerate() {
                    let row_off = offsets[idx];
                    let cell = requests
                        .get_mut(&slot)
                        .context("Hy4 multi-seq slot missing")?;
                    cell.with_dependent_mut(|_, data| -> Result<()> {
                        let state = &mut data.layers[layer_idx];
                        if op == MULTI_VERIFY && data.checkpoint.is_some() {
                            state.attn.begin_prefix(toks.len(), stream)?;
                        }
                        state.attn.forward(
                            w.normed.offset(row_off * h * 2),
                            w.output.offset(row_off * h * 2),
                            &positions_per_seq[idx],
                            s.comm.as_deref(),
                            stream,
                        )
                    })?;
                }
                drop(attn);
                let hc = timing::span("ihc_norms", stream)?;
                if total_rows <= 8 && h <= 4096 {
                    b.hc_mlp.scatter_collapse_norm(
                        gpu,
                        w.output,
                        w.highway,
                        w.post,
                        b.mlp_norm,
                        w.normed,
                        total_rows as u32,
                        stream,
                    )?;
                } else {
                    b.hc_attn.scatter(
                        gpu,
                        [w.output, w.highway, w.post, w.highway],
                        total_rows as u32,
                        stream,
                    )?;
                    b.hc_mlp.collapse_norm(
                        gpu,
                        w.highway,
                        b.mlp_norm,
                        w.normed,
                        w.post,
                        total_rows as u32,
                        stream,
                    )?;
                }
                drop(hc);
                {
                    let first_slot = spans[0].0;
                    let cell = requests
                        .get_mut(&first_slot)
                        .context("Hy4 multi-seq slot missing")?;
                    cell.with_dependent_mut(|owner, data| {
                        owner.layers[layer_idx].borrow_dependent().ffn.forward(
                            w.normed,
                            w.output,
                            total_rows as u32,
                            &mut data.ffn,
                            s.comm.as_deref(),
                            stream,
                        )
                    })?;
                }
                let _hc = timing::span("ihc_norms", stream)?;
                b.hc_mlp.scatter(
                    gpu,
                    [w.output, w.highway, w.post, w.highway],
                    total_rows as u32,
                    stream,
                )?;
            }
            let hc = timing::span("ihc_norms", stream)?;
            self.head.collapse_norm(
                gpu,
                w.highway,
                self.final_norm,
                w.normed,
                DevicePtr::NULL,
                total_rows as u32,
                stream,
            )?;
            drop(hc);
            let target_logits = if op == MULTI_DECODE {
                self.batch_logits
            } else {
                w.logits
            };
            let head = timing::span("lm_head", stream)?;
            batch::gemm(
                gpu,
                [
                    w.normed,
                    self.vocab.weight,
                    DevicePtr::NULL,
                    target_logits.offset(self.vocab.start * 4),
                ],
                [
                    self.vocab.rows,
                    h,
                    total_rows,
                    1,
                    0,
                    0,
                    h,
                    s.config.vocab_size,
                    h,
                ],
                [0, 1],
                stream,
            )?;
            drop(head);
            let _gather = timing::span("logits_gather", stream)?;
            for row in 0..total_rows {
                self.vocab.gather(
                    s,
                    target_logits.offset(row * s.config.vocab_size * 4),
                    stream,
                )?;
            }
            drop(_gather);
            for (idx, &(slot, pos, toks)) in spans.iter().enumerate() {
                let row_off = offsets[idx];
                let cell = requests
                    .get_mut(&slot)
                    .context("Hy4 multi-seq slot missing")?;
                cell.with_dependent_mut(|_, data| -> Result<()> {
                    if data.draft.is_some() {
                        let hidden = w.normed.offset((row_off + toks.len() - 1) * h * 2);
                        self.capture_draft(data, hidden, stream)?;
                        if op == MULTI_VERIFY && data.checkpoint.is_some() {
                            self.capture_draft_prefix(
                                data,
                                w.normed.offset(row_off * h * 2),
                                pos,
                                toks.len(),
                                stream,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
            drop(row_span);
            gpu.synchronize(stream)?;
            Ok(target_logits)
        })();
        if result.is_ok() {
            for &(slot, _, toks) in spans {
                if let Some(cell) = requests.get_mut(&slot) {
                    cell.with_dependent_mut(|_, data| data.history.extend_from_slice(toks));
                }
            }
            self.verify_logits
                .store(op == MULTI_VERIFY, Ordering::Relaxed);
            self.head_rows.store(
                if op == MULTI_VERIFY { total_rows } else { 0 },
                Ordering::Relaxed,
            );
        } else {
            for &(slot, _, _) in spans {
                if let Some(cell) = requests.get_mut(&slot) {
                    cell.with_dependent_mut(|_, data| data.poisoned = true);
                }
            }
        }
        result
    }
}

impl Hy4Model {
    pub(super) fn can_batch_verify_ks(&self, ks: &[usize]) -> bool {
        let s = self.borrow_owner();
        let r = self.borrow_dependent();
        let max_single = MAX_ROWS.min(s.max_seq);
        let total: usize = ks.iter().sum();
        enabled()
            && ks.len() > 1
            && ks.len() <= r.max_batch
            && total <= r.multi.capacity
            && ks.iter().all(|&k| (1..=max_single).contains(&k))
    }

    pub(super) fn forward_multi_seq(
        &self,
        tokens: &[u32],
        ks: &[usize],
        seqs: &mut [&mut SequenceState],
        op: u32,
        stream: u64,
    ) -> Result<DevicePtr> {
        let s = self.borrow_owner();
        let r = self.borrow_dependent();
        let stream = self.eager_stream(stream)?;
        let total_rows = tokens.len();
        ensure!(
            ks.len() > 1
                && ks.len() == seqs.len()
                && ks.len() <= r.max_batch
                && total_rows <= r.multi.capacity
                && ks.iter().sum::<usize>() == total_rows,
            "Hy4 multi-seq input bounds"
        );
        let mut spans: Vec<(usize, usize, &[u32])> = Vec::with_capacity(seqs.len());
        let mut payload: Vec<u32> = Vec::with_capacity(3 * seqs.len() + total_rows);
        let mut off = 0usize;
        {
            let requests = r.requests.lock();
            for (i, (seq, &k)) in seqs.iter().zip(ks.iter()).enumerate() {
                let slice = &tokens[off..off + k];
                off += k;
                ensure!(
                    !slice.is_empty()
                        && (op != MULTI_DECODE || k == 1)
                        && (op != MULTI_VERIFY || k <= MAX_ROWS.min(s.max_seq))
                        && seqs[i + 1..]
                            .iter()
                            .all(|other| other.slot_idx != seq.slot_idx)
                        && seq.seq_len.checked_add(k).is_some_and(|n| n <= s.max_seq)
                        && slice.iter().all(|t| (*t as usize) < s.config.vocab_size),
                    "Hy4 multi-seq sequence bounds"
                );
                let req = requests
                    .get(&seq.slot_idx)
                    .context("Hy4 multi-seq slot not allocated")?;
                ensure!(
                    !req.borrow_dependent().poisoned
                        && req.borrow_dependent().history.len() == seq.seq_len,
                    "Hy4 multi-seq position mismatch"
                );
                spans.push((seq.slot_idx, seq.seq_len, slice));
                payload.push(u32::try_from(seq.slot_idx)?);
                payload.push(u32::try_from(k)?);
                payload.push(u32::try_from(seq.seq_len)?);
            }
        }
        payload.extend_from_slice(tokens);
        s.gpu.copy_h2d(
            &tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect::<Vec<_>>(),
            r.multi.tokens,
        )?;
        self.send([
            op,
            u32::try_from(seqs.len())?,
            u32::try_from(total_rows)?,
            u32::try_from(payload.len())?,
        ])?;
        if let Some(c) = s.comm.as_deref().filter(|c| c.world_size() > 1) {
            if (1..=c.command_words_max()).contains(&payload.len()) {
                c.send_command_words(&payload)?;
            } else {
                s.gpu.copy_h2d(
                    &payload
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<_>>(),
                    r.prefill.tokens,
                )?;
                c.broadcast(r.prefill.tokens.0, payload.len() * 4, 0)?;
            }
        }
        let ptr = r.rows_multi(s, &spans, tokens, op, stream)?;
        let mut off = 0usize;
        for (seq, &k) in seqs.iter_mut().zip(ks.iter()) {
            seq.tokens.extend_from_slice(&tokens[off..off + k]);
            seq.seq_len += k;
            off += k;
        }
        Ok(ptr)
    }
}
