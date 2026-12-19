// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
impl Engine<'_> {
    pub(super) fn sparse(&self, a: &str, m: u32, idx: usize, indexed: bool) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{a}.indexer.{k}"));
        let cache = self.kv.offset(idx * self.cap as usize * 1280);
        self.qkv(a, m, [4096, 256, 256])?;
        for (k, n, i) in [("indexer.wk", 128, 8), ("indexer.weights_proj", 4, 9)] {
            if i == 9 && !indexed {
                continue;
            }
            self.proj(&format!("{a}.{k}.weight"), t(2), t(i), m, n, 3072)?;
        }
        self.op(
            "nano_ln",
            m,
            1,
            1,
            256,
            &[t(8), w("k_norm.weight"), w("k_norm.bias"), t(8)],
            &[128],
        )?;
        self.op(
            "nano_cache",
            m,
            1,
            1,
            256,
            &[t(6), t(7), t(8), cache, self.pos()],
            &[],
        )?;
        if indexed {
            self.op(
                "nano_ln",
                m,
                1,
                1,
                256,
                &[
                    t(2),
                    w("q_input_norm.weight"),
                    w("q_input_norm.bias"),
                    t(10),
                ],
                &[3072],
            )?;
            self.proj(
                &format!("{a}.indexer.wq_b.weight"),
                t(10),
                t(11),
                m,
                512,
                3072,
            )?;
            if self.seg_count > 0 {
                for (seg_idx, &[slot, pos_start, tok0, len]) in self.seg_meta.iter().enumerate() {
                    if pos_start + len > 2048 {
                        let bank = cache.offset(slot * 9 * self.cap as usize * 1280);
                        self.window_index_seg(
                            bank,
                            pos_start as u32,
                            tok0 as u32,
                            len as u32,
                            seg_idx,
                        )?;
                    }
                }
            } else if self.wide(m) {
                self.window_index(cache, m)?;
            } else {
                self.op(
                    "nano_scores",
                    256,
                    m,
                    1,
                    256,
                    &[t(11), t(9), cache, self.scores, self.pos()],
                    &[self.cap],
                )?;
                self.op(
                    "nano_select",
                    m,
                    1,
                    1,
                    1024,
                    &[self.scores, t(12), self.pos()],
                    &[self.cap],
                )?;
            }
        }
        if !self.w.nv4.is_empty() && (self.wide(m) || self.seg_count > 0) {
            self.op(
                "nano_online_mqa",
                1,
                m,
                1,
                256,
                &[t(5), cache, t(12), self.pos(), t(17)],
                &[],
            )?;
        } else if self.wide(m) {
            for start in (0..m as usize).step_by(MQA_WINDOW) {
                let rows = (m as usize - start).min(MQA_WINDOW) as u32;
                let pos = self.pos().offset((start / MQA_WINDOW) * 4);
                self.op(
                    "nano_prompt_mqa",
                    16,
                    rows,
                    1,
                    256,
                    &[
                        t(5).offset(start * 8192),
                        cache,
                        t(12).offset(start * 8192),
                        pos,
                        t(13),
                    ],
                    &[],
                )?;
                self.op(
                    "nano_merge",
                    16 * rows,
                    1,
                    1,
                    256,
                    &[t(13), pos, t(17).offset(start * 8192)],
                    &[],
                )?;
            }
        } else {
            self.op(
                "nano_mqa",
                16,
                16,
                m,
                256,
                &[t(5), cache, t(12), self.pos(), t(13)],
                &[],
            )?;
            self.op(
                "nano_merge",
                16 * m,
                1,
                1,
                256,
                &[t(13), self.pos(), t(17)],
                &[],
            )?;
        }
        self.proj(&format!("{a}.wo.weight"), t(17), t(4), m, 3072, 4096)
    }
}
