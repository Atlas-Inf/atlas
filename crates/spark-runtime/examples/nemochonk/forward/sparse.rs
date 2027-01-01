// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
impl Engine<'_> {
    pub(super) fn sparse(&self, a: &str, m: u32, idx: usize, indexed: bool) -> Result<()> {
        self.sparse_prequant(a, m, idx, indexed, false)
    }
    pub(super) fn sparse_prequant(
        &self,
        a: &str,
        m: u32,
        idx: usize,
        indexed: bool,
        prequant_mx: bool,
    ) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{a}.indexer.{k}"));
        let row_b = self.kv_row_bytes();
        let cache = self.kv.offset(idx * self.cap as usize * row_b);
        let fused_qkv_mx = !self.tree_mode
            && self.fp8_kv
            && self.wide(m)
            && self.w.sparse_qkv_fused.contains_key(a)
            && !self.gpu.debug_sync_kernels();
        if fused_qkv_mx {
            profile::mark("mx_qkv")?;
            if !prequant_mx {
                self.quantize_input(t(2), m, 3072)?;
            }
            self.mx_product(self.w.sparse_qkv_fused[a], t(5), [m, 4608, 3072])?;
        } else {
            let _ = self.qkv(a, m, [4096, 256, 256])?;
        }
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
        if self.tree_mode {
            if self.fp8_kv {
                let tkv = self.tree_kv.offset(idx * 64 * 768);
                self.op(
                    "nano_cache_tree_fp8",
                    m,
                    1,
                    1,
                    256,
                    &[t(6), t(7), t(8), tkv],
                    &[self.tree_kv_off],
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
                    self.op(
                        "nano_scores_tree_fp8_grouped",
                        256,
                        1,
                        1,
                        256,
                        &[t(11), t(9), cache, tkv, self.scores, self.pos(), self.tree_meta],
                        &[self.cap, m],
                    )?;
                    self.op(
                        "nano_select_tree",
                        m,
                        1,
                        1,
                        1024,
                        &[self.scores, t(12), self.pos(), self.tree_meta],
                        &[self.cap],
                    )?;
                }
                if std::env::var("NANO_MQA_DEC_TC").as_deref() != Ok("0") {
                    self.op(
                        "nano_mqa_tree_fp8_tc",
                        16,
                        m,
                        1,
                        256,
                        &[t(5), cache, tkv, t(12), self.pos(), self.tree_meta, t(13)],
                        &[],
                    )?;
                } else {
                    self.op(
                        "nano_mqa_tree_fp8_kv",
                        16,
                        16,
                        m,
                        256,
                        &[t(5), cache, tkv, t(12), self.pos(), self.tree_meta, t(13)],
                        &[],
                    )?;
                }
                self.op(
                    "nano_merge_tree",
                    16 * m,
                    1,
                    1,
                    256,
                    &[t(13), self.pos(), self.tree_meta, t(17)],
                    &[],
                )?;
                return self.proj(&format!("{a}.wo.weight"), t(17), t(4), m, 3072, 4096);
            }
            let tkv = self.tree_kv.offset(idx * 16 * 1280);
            let tkv_dst = tkv.offset(self.tree_kv_off as usize * 1280);
            self.op(
                "nano_cache_tree",
                m,
                1,
                1,
                256,
                &[t(6), t(7), t(8), tkv_dst],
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
                self.op(
                    "nano_scores_tree",
                    256,
                    m,
                    1,
                    256,
                    &[t(11), t(9), cache, tkv, self.scores, self.pos(), self.tree_meta],
                    &[self.cap],
                )?;
                self.op(
                    "nano_select_tree",
                    m,
                    1,
                    1,
                    1024,
                    &[self.scores, t(12), self.pos(), self.tree_meta],
                    &[self.cap],
                )?;
            }
            self.op(
                "nano_mqa_tree",
                16,
                16,
                m,
                256,
                &[t(5), cache, tkv, t(12), self.pos(), self.tree_meta, t(13)],
                &[],
            )?;
            self.op(
                "nano_merge_tree",
                16 * m,
                1,
                1,
                256,
                &[t(13), self.pos(), self.tree_meta, t(17)],
                &[],
            )?;
            return self.proj(&format!("{a}.wo.weight"), t(17), t(4), m, 3072, 4096);
        }
        if fused_qkv_mx {
            self.op(
                "nano_cache_fp8_strided",
                m,
                1,
                1,
                256,
                &[t(5), t(8), cache, self.pos()],
                &[],
            )?;
        } else {
            self.op(
                if self.fp8_kv {
                    "nano_cache_fp8"
                } else {
                    "nano_cache"
                },
                m,
                1,
                1,
                256,
                &[t(6), t(7), t(8), cache, self.pos()],
                &[],
            )?;
        }
        if indexed {
            let wqb_key = format!("{a}.indexer.wq_b.weight");
            if self.wide(m)
                && !self.gpu.debug_sync_kernels()
                && let Some(&wqb_mx) = self.w.fp8.get(&wqb_key)
            {
                self.op(
                    "nano_ln_mxfp8",
                    m.next_multiple_of(128),
                    1,
                    1,
                    192,
                    &[
                        t(2),
                        w("q_input_norm.weight"),
                        w("q_input_norm.bias"),
                        t(14),
                        t(15),
                    ],
                    &[m],
                )?;
                profile::mark("mx_proj")?;
                self.mx_product(wqb_mx, t(11), [m, 512, 3072])?;
            } else {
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
                self.proj(&wqb_key, t(10), t(11), m, 512, 3072)?;
            }
            if self.seg_count > 0 {
                for (seg_idx, &[slot, pos_start, tok0, len]) in self.seg_meta.iter().enumerate() {
                    if pos_start + len > 2048 {
                        let bank = cache.offset(slot * 9 * self.cap as usize * row_b);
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
                if self.fp8_kv {
                    let (groups, step) = if self.parallel > 0 && m / self.parallel <= 16 {
                        (self.parallel, (m / self.parallel).max(1))
                    } else {
                        (m.div_ceil(16), 16.min(m))
                    };
                    self.op(
                        "nano_scores_fp8_grouped",
                        256,
                        groups,
                        1,
                        256,
                        &[t(11), t(9), cache, self.scores, self.pos()],
                        &[self.cap, step, m],
                    )?;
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
                }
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
        if self.accelerated && (self.wide(m) || (self.seg_count > 0 && m >= 16)) {
            let use_q4 = self.fp8_kv && std::env::var("NANO_MQA_Q4").as_deref() == Ok("1");
            let wo_key = format!("{a}.wo.weight");
            if self.fp8_kv
                && self.wide(m)
                && self.seg_count <= 1
                && self.w.fp8.contains_key(&wo_key)
                && !self.gpu.debug_sync_kernels()
            {
                let (q4_cache, q4_pos) = if self.seg_count == 1 {
                    let slot = self.seg_meta[0][0];
                    (
                        cache.offset(slot * 9 * self.cap as usize * row_b),
                        self.segs_dev.offset(64 * 16),
                    )
                } else {
                    (cache, self.pos())
                };
                if use_q4 {
                    let mqa_k = if fused_qkv_mx {
                        "nano_online_mqa_fp8_q4_mxfp8_strided"
                    } else {
                        "nano_online_mqa_fp8_q4_mxfp8"
                    };
                    self.op(
                        mqa_k,
                        1,
                        m.next_multiple_of(128) / 4,
                        1,
                        256,
                        &[t(5), q4_cache, t(12), q4_pos, t(14), t(15)],
                        &[m],
                    )?;
                } else {
                    let mqa_k = if fused_qkv_mx {
                        "nano_online_mqa_fp8_mxfp8_strided"
                    } else {
                        "nano_online_mqa_fp8_mxfp8"
                    };
                    self.op(
                        mqa_k,
                        1,
                        m.next_multiple_of(128),
                        1,
                        256,
                        &[t(5), cache, t(12), self.pos(), t(14), t(15)],
                        &[m],
                    )?;
                }
                profile::mark("mx_proj")?;
                return self.mx_product(self.w.fp8[&wo_key], t(4), [m, 3072, 4096]);
            }
            if use_q4 && self.seg_count > 0 && !fused_qkv_mx {
                for (seg_idx, &[slot, _pos_start, tok0, len]) in self.seg_meta.iter().enumerate() {
                    let bank = cache.offset(slot * 9 * self.cap as usize * row_b);
                    let pos_ptr = self.segs_dev.offset(64 * 16 + seg_idx * 4);
                    self.op(
                        "nano_online_mqa_fp8_q4",
                        1,
                        (len as u32).div_ceil(4),
                        1,
                        256,
                        &[
                            t(5).offset(tok0 * 4096 * 2),
                            bank,
                            t(12).offset(tok0 * 2048 * 4),
                            pos_ptr,
                            t(17).offset(tok0 * 4096 * 2),
                        ],
                        &[len as u32],
                    )?;
                }
            } else if use_q4 && self.seg_count == 0 && !fused_qkv_mx {
                self.op(
                    "nano_online_mqa_fp8_q4",
                    1,
                    m.div_ceil(4),
                    1,
                    256,
                    &[t(5), cache, t(12), self.pos(), t(17)],
                    &[m],
                )?;
            } else {
                if self.fp8_kv
                    && self.wide(m)
                    && self.w.fp8.contains_key(&wo_key)
                    && !self.gpu.debug_sync_kernels()
                {
                    let mqa_k = if fused_qkv_mx {
                        "nano_online_mqa_fp8_mxfp8_strided"
                    } else {
                        "nano_online_mqa_fp8_mxfp8"
                    };
                    self.op(
                        mqa_k,
                        1,
                        m.next_multiple_of(128),
                        1,
                        256,
                        &[t(5), cache, t(12), self.pos(), t(14), t(15)],
                        &[m],
                    )?;
                    profile::mark("mx_proj")?;
                    return self.mx_product(self.w.fp8[&wo_key], t(4), [m, 3072, 4096]);
                }
                self.op(
                    if self.fp8_kv {
                        "nano_online_mqa_fp8"
                    } else {
                        "nano_online_mqa"
                    },
                    1,
                    m,
                    1,
                    256,
                    &[t(5), cache, t(12), self.pos(), t(17)],
                    &[],
                )?;
            }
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
            if self.fp8_kv && std::env::var("NANO_MQA_DEC_TC").as_deref() != Ok("0") {
                self.op(
                    "nano_mqa_fp8_kv_tc",
                    16,
                    m,
                    1,
                    256,
                    &[t(5), cache, t(12), self.pos(), t(13)],
                    &[],
                )?;
            } else {
                self.op(
                    if self.fp8_kv {
                        "nano_mqa_fp8_kv"
                    } else {
                        "nano_mqa"
                    },
                    16,
                    16,
                    m,
                    256,
                    &[t(5), cache, t(12), self.pos(), t(13)],
                    &[],
                )?;
            }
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
