// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use crate::traits::SequenceState;
use std::sync::atomic::Ordering;

pub(crate) fn subtile_step(left: usize, width: usize) -> usize {
    if left <= width {
        left
    } else {
        forward::tile(left, width)
    }
}

pub(crate) fn lane_pos_words(lanes: &[(usize, usize, u32)], kv_stride: usize) -> Vec<i32> {
    let mut words = Vec::with_capacity(2 + 4 * lanes.len());
    words.push(-1);
    words.push(kv_stride as i32);
    for &(slot, pos, token) in lanes {
        words.extend([slot as i32, pos as i32, token as i32, 0]);
    }
    words
}

pub(crate) fn decode_lane_limit(accelerated: bool) -> usize {
    if accelerated { 32 } else { 8 }
}

impl NemoChonkModel {
    pub(crate) fn forward_decode_single(&self, token: u32, seq: &mut SequenceState) -> Result<P> {
        ensure!(token < VOCAB, "invalid NemoChonk decode token");
        let graphs_enabled = self.with_runtime(|_, r| Ok(r.decode_graphs.is_enabled()))?;
        if !graphs_enabled {
            return self.forward_chunk(&[token], seq, true);
        }
        let slot = seq.slot_idx;
        let pos = seq.seq_len;
        self.with_runtime(|owner, r| {
            ensure!(slot < owner.max_batch, "NemoChonk slot out of range");
            ensure!(
                pos.checked_add(1).is_some_and(|n| n <= owner.max_seq),
                "NemoChonk context exhausted"
            );
            ensure!(
                r.engine.capacity >= owner.max_batch,
                "NemoChonk decode workspace is smaller than resident slots"
            );
            let gpu = owner.gpu.as_ref();
            let stream = gpu.default_stream();
            gpu.copy_h2d_async(&token.to_le_bytes(), r.engine.token(), stream)?;
            let pos_words = lane_pos_words(&[(slot, pos, token)], r.engine.kv_stride());
            let pos_bytes: Vec<u8> = pos_words.iter().flat_map(|x| x.to_le_bytes()).collect();
            gpu.copy_h2d_async(&pos_bytes, r.engine.pos(), stream)?;
            r.engine.active_slot.store(0, Ordering::Relaxed);
            r.engine.parallel = 1;
            r.engine.mtp_step = 1;
            r.engine.visible = (pos + 1) as u32;
            r.engine.skip_last_ffn = false;
            r.engine.skip_e3_fuse = true;
            let indexed = pos + 1 > 2048;
            let result = {
                let runtime::Runtime {
                    engine,
                    decode_graphs,
                    logits,
                    mx_lm_head,
                    ..
                } = r;
                let result = decode_graphs.run_or_capture(gpu, stream, (1, indexed), || {
                    engine.trunk(1, indexed)?;
                    logits::emit_logits_with(engine, *mx_lm_head, engine.slot(2), 1, *logits)
                });
                engine.parallel = 0;
                engine.mtp_step = 0;
                engine.skip_e3_fuse = false;
                result.map(|used| (used, *logits))
            };
            let (used_graph, logits) = result?;
            if !used_graph {
                gpu.synchronize(stream)?;
            }
            Ok(logits)
        })
    }

    pub(crate) fn forward_decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
    ) -> Result<P> {
        ensure!(
            !tokens.is_empty() && tokens.len() == seqs.len(),
            "invalid NemoChonk decode batch"
        );
        let lanes: Vec<(usize, usize, u32)> = tokens
            .iter()
            .zip(seqs.iter())
            .map(|(&tok, seq)| (seq.slot_idx, seq.seq_len, tok))
            .collect();
        self.with_runtime(|owner, r| {
            ensure!(
                tokens.len() <= owner.max_batch,
                "NemoChonk decode batch exceeds resident slots"
            );
            for &(slot, pos, tok) in &lanes {
                ensure!(tok < VOCAB, "invalid NemoChonk decode token");
                ensure!(slot < owner.max_batch, "NemoChonk slot out of range");
                ensure!(pos < owner.max_seq, "NemoChonk context exhausted");
            }
            let gpu = owner.gpu.as_ref();
            let stream = gpu.default_stream();
            let lane_limit = decode_lane_limit(r.engine.accelerated);
            let mut all_graphed = true;
            for chunk_start in (0..tokens.len()).step_by(lane_limit) {
                let chunk_end = (chunk_start + lane_limit).min(tokens.len());
                let b = chunk_end - chunk_start;
                let chunk_lanes = &lanes[chunk_start..chunk_end];
                r.engine.active_slot.store(0, Ordering::Relaxed);
                r.engine.parallel = b as u32;
                r.engine.mtp_step = 1;
                let token_bytes: Vec<u8> = tokens[chunk_start..chunk_end]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                gpu.copy_h2d_async(&token_bytes, r.engine.token(), stream)?;
                let pos_words = lane_pos_words(chunk_lanes, r.engine.kv_stride());
                let pos_bytes: Vec<u8> = pos_words.iter().flat_map(|x| x.to_le_bytes()).collect();
                gpu.copy_h2d_async(&pos_bytes, r.engine.pos(), stream)?;
                let max_vis = chunk_lanes
                    .iter()
                    .map(|&(_, pos, _)| pos + 1)
                    .max()
                    .unwrap_or(0);
                r.engine.visible = max_vis as u32;
                r.engine.skip_last_ffn = false;
                r.engine.skip_e3_fuse = true;
                let indexed = max_vis > 2048;
                let dst = r
                    .batch_logits
                    .offset(chunk_start * VOCAB as usize * r.logits_elem_bytes);
                let use_graph =
                    chunk_start == 0 && (2..=32).contains(&b) && r.decode_graphs.is_enabled();
                let result = if use_graph {
                    let runtime::Runtime {
                        engine,
                        decode_graphs,
                        batch_logits,
                        mx_lm_head,
                        ..
                    } = r;
                    decode_graphs.run_or_capture(gpu, stream, (b as u32, indexed), || {
                        engine.trunk(b as u32, indexed)?;
                        logits::emit_logits_with(
                            engine,
                            *mx_lm_head,
                            engine.slot(2),
                            b as u32,
                            *batch_logits,
                        )
                    })
                } else {
                    r.engine
                        .trunk(b as u32, indexed)
                        .and_then(|_| r.emit_logits(r.engine.slot(2), b as u32, dst))
                        .map(|_| false)
                };
                r.engine.parallel = 0;
                r.engine.mtp_step = 0;
                r.engine.skip_e3_fuse = false;
                all_graphed &= result?;
            }
            if !all_graphed {
                gpu.synchronize(stream)?;
            }
            Ok(r.batch_logits)
        })?;
        for (&tok, seq) in tokens.iter().zip(seqs.iter_mut()) {
            seq.tokens.push(tok);
            seq.seq_len += 1;
        }
        self.with_runtime(|_, r| Ok(r.batch_logits))
    }
}
