// SPDX-License-Identifier: AGPL-3.0-only

//! Per-query PREFILL selection for the QSA indexer (#753 stage 2), split
//! from `qsa.rs` for the ≤500 LoC cap. Child module of `qsa` (via
//! `#[path]`) so the indexer's private fields and `QsaState` stay
//! reachable without widening their visibility.

use anyhow::Result;
use spark_runtime::buffers::QSA_SELECT_SCRATCH_ROWS;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::{QsaIndexer, QsaSeqState};

impl QsaIndexer {
    /// Stage 2: per-query prefill selection for ANY prefill chunk. Chunk
    /// rows whose GLOBAL position (`seq_start + row`) is at or past the
    /// inert bound get their ATTENTION CONTEXT rows (pre-gate, pre-o_proj)
    /// overwritten with attention over exactly their reference-selected
    /// set, read straight from the paged KV cache — which at this point
    /// holds every prior chunk plus this one (section-7 writes precede
    /// attention). Rows below the bound keep the dense output, which is
    /// provably identical there. Requires `prefill_ingest` to have run for
    /// this chunk (the ingest hook precedes the attention call).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_select(
        &self,
        st: &mut QsaSeqState,
        normed: DevicePtr,
        q_roped: DevicePtr,
        attn_ctx: DevicePtr,
        k_pool: DevicePtr,
        v_pool: DevicePtr,
        seq_block_table: &[u32],
        seq_start: usize,
        num_tokens: usize,
        nq: u32,
        block_size: u32,
        inv_sqrt_d: f32,
        scratch: DevicePtr,
        sp_ctx: Option<&crate::layer::ForwardContext>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let bound = self.inert_bound(); // first selective GLOBAL position
        let total = seq_start + num_tokens;
        if total <= bound {
            return Ok(());
        }
        if super::no_prefill_select() {
            return Ok(());
        }
        let diag = {
            static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *D.get_or_init(|| std::env::var("ATLAS_QSA_S2_DIAG").as_deref() == Ok("1"))
        };
        // Diagnostic: park the DENSE context of the LAST row before the
        // overwrite; log cosine(dense, selected) after. Selected attends
        // 2048 of the visible tokens, so a healthy overwrite is close to
        // dense (cos ~0.9+); garbage means a layout/addressing defect.
        let q_row = nq as usize * self.hd_attn as usize;
        let mut dense_last = Vec::new();
        if diag {
            dense_last = vec![0u8; q_row * 2];
            gpu.copy_d2h_on_stream(
                attn_ctx.offset((num_tokens - 1) * q_row * 2),
                &mut dense_last,
                stream,
            )?;
            // Norm probes: an INERT row (dense output must be real there no
            // matter what), the first selective row, and the last row —
            // separates wrong-buffer from wrong-offset in one run.
            let probe = |row: usize| -> Result<f64> {
                let mut b = vec![0u8; q_row * 2];
                gpu.copy_d2h_on_stream(attn_ctx.offset(row * q_row * 2), &mut b, stream)?;
                Ok(b.chunks_exact(2)
                    .map(|c| {
                        let v =
                            f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64;
                        v * v
                    })
                    .sum::<f64>()
                    .sqrt())
            };
            tracing::warn!(
                "QSA S2 DIAG norms: row100={:.3} first_sel(row {bound})={:.3} last={:.3} q_row={q_row}",
                probe(100)?,
                probe(bound)?,
                probe(num_tokens - 1)?
            );
            // Boundary bisect: dense-ctx and roped-q norms across 2040..2056.
            let probe_at = |base: DevicePtr, row: usize| -> Result<f64> {
                let mut b = vec![0u8; q_row * 2];
                gpu.copy_d2h_on_stream(base.offset(row * q_row * 2), &mut b, stream)?;
                Ok(b.chunks_exact(2)
                    .map(|c| {
                        let v =
                            f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64;
                        v * v
                    })
                    .sum::<f64>()
                    .sqrt())
            };
            let mut ctx_line = String::new();
            let mut q_line = String::new();
            for row in [128usize, 256, 512, 768, 1024, 1280, 1536, 1792, 1900, 2000] {
                ctx_line += &format!(" {row}:{:.2}", probe_at(attn_ctx, row)?);
            }
            tracing::warn!("QSA S2 DIAG wide:{ctx_line}");
            ctx_line = String::new();
            for row in (2040..2056).step_by(2) {
                ctx_line += &format!(" {row}:{:.2}", probe_at(attn_ctx, row)?);
                q_line += &format!(" {row}:{:.2}", probe_at(q_roped, row)?);
            }
            tracing::warn!("QSA S2 DIAG ctx rows:{ctx_line}");
            tracing::warn!("QSA S2 DIAG   q rows:{q_line}");
        }
        // Upload the real physical block table for the FULL context (a
        // selective query attends blocks from every prior chunk).
        let pages_needed = total.div_ceil(block_size as usize);
        anyhow::ensure!(
            seq_block_table.len() >= pages_needed,
            "QSA: block table has {} pages for {} tokens",
            seq_block_table.len(),
            pages_needed
        );
        let tbytes: Vec<u8> = seq_block_table[..pages_needed]
            .iter()
            .flat_map(|b| (*b as i32).to_le_bytes())
            .collect();
        gpu.copy_h2d_async(&tbytes, self.prefill_table_dev, stream)?;
        let block_table_dev = self.prefill_table_dev;
        let row_cap = QSA_SELECT_SCRATCH_ROWS; // shared with sizes.rs qsa_select_scratch
        let ratio = self.ratio as usize;
        let topk = self.block_topk as usize;
        let heads = self.n_heads as usize;
        let hd = self.hd as usize;
        let qkw = self.qk_width();

        // Scratch layout (per-call score stride; always <= the sizes.rs
        // allowance because total context never exceeds max_seq_len).
        let stride = total.div_ceil(ratio);
        let qk_buf = scratch;
        let qpost = scratch.offset(row_cap * qkw * 2);
        let scores = qpost.offset(row_cap * heads * hd * 4);
        let lists = scores.offset(row_cap * stride * 4);

        // First selective GLOBAL position, and its chunk-local row.
        let first_sel_pos = bound.max(seq_start);
        let n_sel_total = total - first_sel_pos;
        let slabs: Vec<(usize, usize)> = (0..n_sel_total)
            .step_by(row_cap)
            .map(|slab| (first_sel_pos + slab, row_cap.min(n_sel_total - slab)))
            .collect();
        let bufs = SlabBufs {
            qk_buf,
            qpost,
            scores,
            stride,
            normed,
            seq_start,
            prof: std::cell::Cell::new(super::qsa_free::qsa_prof_start(num_tokens, gpu, stream)?),
        };
        // ATLAS_QWEN4EXP_PREFILL_QSA_SPLIT: under SP each rank selects every
        // other slab and the pair swaps the lists (`qsa_select_sp`).
        let attend = |first_pos: usize, rows: usize, lists: DevicePtr| {
            self.prefill_attend_slab(
                gpu,
                q_roped,
                attn_ctx,
                k_pool,
                v_pool,
                block_table_dev,
                lists,
                first_pos - seq_start,
                q_row,
                rows,
                first_pos,
                topk,
                block_size,
                nq,
                inv_sqrt_d,
                stream,
            )?;
            super::qsa_free::qsa_prof_mark(&bufs.prof, gpu, stream, rows, "attend")
        };
        let sp_ctx = sp_ctx.filter(|_| {
            crate::layers::glm_sp::current().is_some_and(|sp| sp.total() == num_tokens)
        });
        if !self.prefill_select_split(st, &bufs, &slabs, sp_ctx, gpu, stream, &attend)? {
            for &(first_pos, rows) in &slabs {
                self.prefill_slab_lists(st, &bufs, first_pos, rows, lists, gpu, stream)?;
                attend(first_pos, rows, lists)?;
            }
        }
        if diag {
            let mut sel_last = vec![0u8; q_row * 2];
            gpu.copy_d2h_on_stream(
                attn_ctx.offset((num_tokens - 1) * q_row * 2),
                &mut sel_last,
                stream,
            )?;
            let f = |b: &[u8]| -> Vec<f32> {
                b.chunks_exact(2)
                    .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                    .collect()
            };
            let (a, b) = (f(&dense_last), f(&sel_last));
            let dot: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            tracing::warn!(
                "QSA S2 DIAG: last-row ctx dense-vs-selected cos={:.6} |dense|={:.3} |sel|={:.3}",
                dot / (na * nb).max(1e-30),
                na,
                nb
            );
        }
        tracing::debug!(
            "QSA prefill select: {} selective rows over {} tokens",
            n_sel_total,
            num_tokens
        );
        Ok(())
    }
}

/// Scratch of the slab loop, shared by every slab.
pub(super) struct SlabBufs {
    pub qk_buf: DevicePtr,
    pub qpost: DevicePtr,
    pub scores: DevicePtr,
    pub stride: usize,
    pub normed: DevicePtr,
    pub seq_start: usize,
    /// `ATLAS_QWEN4EXP_PREFILL_PROF=1` stage clock (`qsa_free::qsa_prof_start`).
    pub prof: std::cell::Cell<Option<std::time::Instant>>,
}
