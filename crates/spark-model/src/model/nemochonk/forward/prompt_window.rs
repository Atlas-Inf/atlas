// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn fp8_window_index(
        &self,
        q: P,
        g: P,
        cache: P,
        ids: P,
        pos_ptr: P,
        pos_end: u32,
        span: u32,
        len: u32,
        max_win: u32,
    ) -> Result<()> {
        let t = |i| self.slot(i);
        let stride = span.next_multiple_of(64);
        // Pre-quantize Q[len, 4, 128] BF16 -> FP8 ONCE into free slots 14 & 15!
        self.op(
            "nano_quant_idx_q_fp8",
            len,
            1,
            1,
            128,
            &[q, g, t(14), t(15)],
            &[],
        )?;
        let use_u8 = std::env::var("NANO_IDX_U8").as_deref() != Ok("0");
        let score_bytes = self.score_count * 4;
        let elem_bytes: usize = if use_u8 { 1 } else { 2 };
        let cap_elems = score_bytes / elem_bytes;
        let cap_win = (cap_elems as u32 / stride).max(1);
        // Keep scores_u8 L2-hot (16 MiB) at <=32K, and >=512 rows at 64K-262K to amortize IK_fp8 DRAM.
        let min_win: u32 = std::env::var("NANO_IDX_MIN_WIN")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(512);
        let l2_mb: usize = std::env::var("NANO_IDX_WINDOW_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(16);
        let l2_win = ((l2_mb << 20) / elem_bytes) as u32 / stride;
        let raw_win = l2_win.max(min_win).min(cap_win);
        let window = ((raw_win / 64) * 64)
            .max(raw_win.min(64))
            .max(1)
            .min(cap_win)
            .min(max_win);
        let (idx_k, sel_k, sel_threads) = if use_u8 {
            (
                "nano_index_kloop_u8_fp8_kv",
                "nano_window_select_u8",
                256u32,
            )
        } else {
            (
                "nano_index_kloop_fp8_kv",
                "nano_window_select_bf16",
                1024u32,
            )
        };
        for start in (0..len).step_by(window as usize) {
            let rows = (len - start).min(window);
            let nblks = (pos_end - len + start + rows).div_ceil(64);
            if use_u8 {
                profile::mark(idx_k)?;
                KernelLaunch::new(self.gpu, self.gpu.kernel("nano", idx_k)?)
                    .grid([nblks.div_ceil(16), rows.div_ceil(64), 1])
                    .block([256, 1, 1])
                    .shared_mem(55296)
                    .arg_ptr(t(14))
                    .arg_ptr(t(15))
                    .arg_ptr(cache)
                    .arg_ptr(self.scores)
                    .arg_ptr(self.blk_max)
                    .arg_ptr(pos_ptr)
                    .arg_u32(stride)
                    .arg_u32(start)
                    .arg_u32(rows)
                    .launch(self.gpu.default_stream())?;
            } else {
                self.op(
                    idx_k,
                    nblks.div_ceil(16),
                    rows.div_ceil(64),
                    1,
                    256,
                    &[t(14), t(15), cache, self.scores, self.blk_max, pos_ptr],
                    &[stride, start, rows],
                )?;
            }
            self.op(
                sel_k,
                rows,
                1,
                1,
                sel_threads,
                &[self.scores, self.blk_max, ids, pos_ptr],
                &[stride, start],
            )?;
        }
        Ok(())
    }

    pub(super) fn window_index(&self, cache: P, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        // Only the currently visible keys need scores. The KV stride stays fixed.
        let span = self.visible.min(self.cap);
        if self.fp8_kv {
            return self.fp8_window_index(
                t(11),
                t(9),
                cache,
                t(12),
                self.pos(),
                span,
                span,
                m,
                self.width as u32,
            );
        }
        let window = ((32 << 20) / span).min(self.width as u32);
        let fp8_idx =
            !self.w.nv4.is_empty() && std::env::var("NANO_FP8_INDEXER").as_deref() == Ok("1");
        for start in (0..m).step_by(window as usize) {
            let rows = (m - start).min(window);
            let fast_idx = self.accelerated;
            let kname = if fast_idx && fp8_idx {
                "nano_index_tile64_fp8"
            } else if fast_idx {
                "nano_index_tile64"
            } else {
                "nano_index_tile"
            };
            self.op(
                kname,
                (span - m + start + window.min(m - start)).div_ceil(64),
                rows.div_ceil(if fast_idx { 64 } else { 16 }),
                1,
                if fast_idx { 256 } else { 128 },
                &[t(11), t(9), cache, self.scores, self.pos()],
                &[span, start, rows],
            )?;
            self.op(
                "nano_window_select",
                rows,
                1,
                1,
                1024,
                &[self.scores, t(12), self.pos()],
                &[span, start],
            )?;
        }
        Ok(())
    }

    pub(super) fn window_index_seg(
        &self,
        cache: P,
        pos_start: u32,
        tok0: u32,
        len: u32,
        seg_idx: usize,
    ) -> Result<()> {
        let t = |i| self.slot(i);
        let span = (pos_start + len).min(self.cap);
        let pos_ptr = self.segs_dev.offset(64 * 16 + seg_idx * 4);
        let q = t(11).offset(tok0 as usize * 512 * 2);
        let g = t(9).offset(tok0 as usize * 4 * 2);
        let ids = t(12).offset(tok0 as usize * 2048 * 4);
        if self.fp8_kv {
            return self.fp8_window_index(
                q,
                g,
                cache,
                ids,
                pos_ptr,
                pos_start + len,
                span,
                len,
                len,
            );
        }
        let window = ((32 << 20) / span).min(len);
        let fp8_idx =
            !self.w.nv4.is_empty() && std::env::var("NANO_FP8_INDEXER").as_deref() == Ok("1");
        for start in (0..len).step_by(window as usize) {
            let rows = (len - start).min(window);
            let fast_idx = self.accelerated;
            let kname = if fast_idx && fp8_idx {
                "nano_index_tile64_fp8"
            } else if fast_idx {
                "nano_index_tile64"
            } else {
                "nano_index_tile"
            };
            self.op(
                kname,
                (pos_start + start + rows).div_ceil(64),
                rows.div_ceil(if fast_idx { 64 } else { 16 }),
                1,
                if fast_idx { 256 } else { 128 },
                &[q, g, cache, self.scores, pos_ptr],
                &[span, start, rows],
            )?;
            self.op(
                "nano_window_select",
                rows,
                1,
                1,
                1024,
                &[self.scores, ids, pos_ptr],
                &[span, start],
            )?;
        }
        Ok(())
    }
}
