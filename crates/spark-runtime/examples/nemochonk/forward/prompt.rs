// SPDX-License-Identifier: AGPL-3.0-only
//! TP1 prompt workspace. Keep the exact packed expert layout for both paths.
use super::*;
// Keep attention partials small enough to reuse soon after they are written.
// Each entry in the position buffer gives the first token of one window.
pub(crate) const MQA_WINDOW: usize = 512;
pub(crate) fn tile(left: usize, width: usize) -> usize {
    if width >= 256 && left > width && left - width < 128 {
        return width - 128;
    }
    if left < 128 {
        left.min(8)
    } else {
        left.min(width)
    }
}
// Slab bytes per token indexed by scratch slot. KV score windows are separate.
// Leave each slot at least as large as the original eight-row decode workspace.
pub(crate) fn layout(width: usize, nv4: bool, cert: bool) -> ([usize; 26], usize) {
    let mut offset = 0;
    let mut slots = [0; 26];
    for (i, b) in [
        4,
        18432,
        6144,
        6144,
        6144,
        24576,
        18432,
        9216,
        1536,
        if nv4 { 4096 * 10 * 33 / 32 } else { 81920 },
        15360,
        6144,
        8192,
        16896 * 2, // convolution outputs share this slot with MQA partials
        12288,
        768,
        if nv4 { 1536 } else { 0 },
        8192,
        6144,
        12288,
        64,
        0,
        0,
        0,
        6144,
        0,
    ]
    .into_iter()
    .enumerate()
    {
        slots[i] = offset;
        let mut capacity = (width * b).max(SLOT);
        if nv4 && i == 9 {
            capacity = capacity.max(width.min(64) * 81920);
        }
        if nv4 && i == 16 {
            capacity = capacity.max(width.next_multiple_of(128) * 1536);
        }
        if i == 13 {
            // Cover 64-row Q2/certified head scan and split MQA partials.
            let partial_rows = if nv4 || cert {
                64
            } else {
                width.min(MQA_WINDOW)
            };
            capacity = capacity.max(partial_rows * 16 * 16 * 258 * 4);
            if cert {
                capacity = capacity.max(64 * VOCAB as usize * 4);
            } else if nv4 {
                capacity = capacity.max(64 * VOCAB as usize * 2);
            }
        }
        offset += capacity.next_multiple_of(256);
    }
    debug_assert!(slots[1] >= (MAX_PROMPT_TILE + 2 + 2 * MAX_PROMPT_TILE) * 4);
    (slots, offset)
}
pub(super) fn max_tiles(m: u32) -> u32 {
    (m * 10).div_ceil(64) + 512
}
pub(crate) fn group(g: &dyn GpuBackend, ids: P, tmp: P, m: u32, width: u32) -> Result<()> {
    let slots = m * 10;
    let grid = [slots.div_ceil(256), 1, 1];
    g.memset_async(tmp, 0, 512 * 4, g.default_stream())?;
    launch(g, "nano", "nano_count", grid, 256, &[ids, tmp], &[slots])?;
    launch(g, "nano", "nano_scan", [1, 1, 1], 512, &[tmp], &[width])?;
    launch(
        g,
        "nano",
        "nano_scatter",
        grid,
        256,
        &[ids, tmp],
        &[slots, max_tiles(m)],
    )
}
pub(crate) fn grouped(g: &dyn GpuBackend, ptrs: [P; 5], m: u32, down: u32) -> Result<()> {
    let channels = if down == 1 { 768 } else { 4096 };
    launch(
        g,
        "nano",
        "nano_grouped",
        [channels / 128, max_tiles(m), 1],
        256,
        &ptrs,
        &[down],
    )
}
impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    fn fp8_window_index(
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
            ("nano_index_kloop_u8_fp8_kv", "nano_window_select_u8", 256u32)
        } else {
            ("nano_index_kloop_fp8_kv", "nano_window_select_bf16", 1024u32)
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
        let fp8_idx = !self.w.nv4.is_empty()
            && std::env::var("NANO_FP8_INDEXER").as_deref() == Ok("1");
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
        let fp8_idx = !self.w.nv4.is_empty()
            && std::env::var("NANO_FP8_INDEXER").as_deref() == Ok("1");
        for start in (0..len).step_by(window as usize) {
            let rows = (len - start).min(window);
            self.op(
                if fp8_idx {
                    "nano_index_tile64_fp8"
                } else {
                    "nano_index_tile64"
                },
                (pos_start + start + rows).div_ceil(64),
                rows.div_ceil(64),
                1,
                256,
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
    pub(super) fn expert_pair(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        profile::mark("route_sort")?;
        if self.accelerated {
            let moe_tc_max_m: u32 = std::env::var("NANO_MOE_TC_MAX_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(256);
            if self.wide(m) && m > moe_tc_max_m {
                if !self.w.nv4.is_empty() {
                    group(self.gpu, t(6), t(20), m, 128)?;
                    return self.expert_w4a8(f, m);
                }
                group(self.gpu, t(6), t(20), m, 64)?;
                for (k, i, j, down) in [("w1", 8, 9, 0u32), ("w2", 9, 10, 1)] {
                    let weight = w(&format!("experts.{k}.weight"));
                    let scale = w(&format!("experts.{k}.weight_scale"));
                    profile::mark(if down == 0 {
                        "expert_up"
                    } else {
                        "expert_down"
                    })?;
                    if down == 1 && self.w.w2_col {
                        launch(
                            self.gpu,
                            "nano",
                            "nano_grouped_down_col",
                            [768 / 128, max_tiles(m), 1],
                            256,
                            &[t(i), weight, scale, t(20), t(j)],
                            &[],
                        )?;
                    } else if down == 0 && self.w.w1_s_tiled {
                        launch(
                            self.gpu,
                            "nano",
                            "nano_grouped_up_st",
                            [4096 / 128, max_tiles(m), 1],
                            256,
                            &[t(i), weight, scale, t(20), t(j)],
                            &[],
                        )?;
                    } else {
                        grouped(self.gpu, [t(i), weight, scale, t(20), t(j)], m, down)?;
                    }
                }
                return Ok(());
            }
            for base in (0..m as usize).step_by(64) {
                let rows = (m as usize - base).min(64) as u32;
                let ids_p = t(6).offset(base * 10 * 4);
                let x_p = t(8).offset(base * 768 * 2);
                let out_p = t(10).offset(base * 10 * 768 * 2);
                self.op("nano_moe_plan", 1, 1, 1, 512, &[ids_p, t(20)], &[rows * 10])?;
                {
                    let weight = w("experts.w1.weight");
                    let scale = w("experts.w1.weight_scale");
                    let spectral_max_m: u32 = std::env::var("NANO_SPECTRAL_MAX_M")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(8);
                    if self.w.spectral_c > 0.0
                        && m <= spectral_max_m
                        && let Some(&(v_basis, p16)) = self.w.spectral_w1.get(f)
                    {
                        let spec_tok = t(20).offset(16384);
                        profile::mark("nano_spectral_proj_x")?;
                        KernelLaunch::new(
                            self.gpu,
                            self.gpu.kernel("nano", "nano_spectral_proj_x")?,
                        )
                        .grid([rows, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(x_p)
                        .arg_ptr(v_basis)
                        .arg_ptr(spec_tok)
                        .arg_f32(self.w.spectral_c)
                        .arg_f32(self.w.spectral_tau_z)
                        .launch(self.gpu.default_stream())?;
                        self.op(
                            "nano_moe_tc_w1_spectral_nt1",
                            192,
                            1,
                            1,
                            256,
                            &[x_p, weight, scale, p16, spec_tok, t(20), t(9)],
                            &[],
                        )?;
                    } else {
                        self.op(
                            if self.w.w1_s_tiled {
                                "nano_moe_tc_w1_nt1_st"
                            } else {
                                "nano_moe_tc_w1_nt1"
                            },
                            192,
                            1,
                            1,
                            256,
                            &[x_p, weight, scale, t(20), t(9)],
                            &[],
                        )?;
                    }
                    if rows > 8 {
                        self.op(
                            if self.w.w1_s_tiled {
                                "nano_moe_tc_heavy_st"
                            } else {
                                "nano_moe_tc_heavy"
                            },
                            192,
                            1,
                            1,
                            256,
                            &[x_p, weight, scale, t(20), t(9)],
                            &[0],
                        )?;
                    }
                }
                {
                    let weight = w("experts.w2.weight");
                    let scale = w("experts.w2.weight_scale");
                    if self.w.w2_col {
                        if std::env::var("NANO_SPARSE_W2_V2").as_deref() != Ok("0") {
                            let use_v3 = rows > 2
                                && std::env::var("NANO_SPARSE_W2_V3").as_deref() != Ok("0");
                            self.op(
                                if use_v3 {
                                    "nano_moe_sparse_w2_v3"
                                } else {
                                    "nano_moe_sparse_w2_v2"
                                },
                                192,
                                1,
                                1,
                                256,
                                &[t(9), weight, scale, t(20), out_p],
                                &[],
                            )?;
                        } else {
                            self.op(
                                "nano_moe_sparse_w2_c1",
                                192,
                                1,
                                1,
                                256,
                                &[t(9), weight, scale, t(20), out_p],
                                &[],
                            )?;
                            if rows > 1 {
                                self.op(
                                    "nano_moe_sparse_w2_multi",
                                    192,
                                    1,
                                    1,
                                    256,
                                    &[t(9), weight, scale, t(20), out_p],
                                    &[],
                                )?;
                            }
                        }
                    } else {
                        self.op(
                            "nano_moe_tc_w2_nt1",
                            192,
                            1,
                            1,
                            256,
                            &[t(9), weight, scale, t(20), out_p],
                            &[],
                        )?;
                        if rows > 8 {
                            self.op(
                                "nano_moe_tc_heavy",
                                192,
                                1,
                                1,
                                256,
                                &[t(9), weight, scale, t(20), out_p],
                                &[1],
                            )?;
                        }
                    }
                }
            }
            return Ok(());
        }
        if m > 8 {
            group(self.gpu, t(6), t(20), m, 64)?;
        }
        for (k, n, i, j, down) in [("w1", 4096, 8, 9, 0), ("w2", 768, 9, 10, 1)] {
            let weight = w(&format!("experts.{k}.weight"));
            let scale = w(&format!("experts.{k}.weight_scale"));
            if m > 8 {
                profile::mark(if down == 0 {
                    "expert_up"
                } else {
                    "expert_down"
                })?;
                grouped(self.gpu, [t(i), weight, scale, t(20), t(j)], m, down)?;
            } else {
                self.op(
                    "nano_expert",
                    n / 8,
                    m * 10,
                    1,
                    256,
                    &[t(i), weight, scale, t(6), t(j)],
                    &[down],
                )?;
            }
        }
        Ok(())
    }
}

impl Engine<'_> {
    // Short decode and verification tiles share one GLM launch across Q/K/V (+ wo_gate on GDP).
    // Returns true when GDP wo_gate (slot 10) was fused into the call.
    pub(super) fn qkv(&self, a: &str, m: u32, ns: [u32; 3]) -> Result<bool> {
        self.qkv_prequant(a, m, ns, false)
    }
    pub(super) fn qkv_prequant(
        &self,
        a: &str,
        m: u32,
        ns: [u32; 3],
        prequant: bool,
    ) -> Result<bool> {
        let keys = ["wq", "wk", "wv"].map(|k| format!("{a}.{k}.weight"));
        if self.wide(m) && self.w.fp8.contains_key(&keys[0]) {
            // One E4M3 conversion for all Q/K/V matrices. In GDP the gate
            // consumes the same input, before any other MX product.
            profile::mark("mx_qkv")?;
            self.quantize_input(self.slot(2), m, 3072)?;
            for (j, key) in keys.iter().enumerate() {
                self.mx_product(self.w.fp8[key], self.slot(5 + j), [m, ns[j], 3072])?;
            }
            if ns[0] == 3072 {
                self.mx_product(
                    self.w.fp8[&format!("{a}.wo_gate.weight")],
                    self.slot(10),
                    [m, 1536, 3072],
                )?;
                return Ok(true);
            }
            return Ok(false);
        }
        if self.w.nv4.contains_key(&keys[0]) || self.w.nv4_tiled.contains_key(&keys[0]) {
            return self.nv_qkv(&keys, m, ns, prequant);
        }
        if !self.wide(m) && self.w.tiled && self.w.mx.contains_key(&keys[0]) {
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let name = if rows <= 8 {
                    "mxfp8_gemv_tc8_multi_tiled"
                } else if rows <= 16 {
                    "mxfp8_gemv_tc16_multi_tiled"
                } else {
                    "mxfp8_gemv_tc32_multi_tiled"
                };
                let h = self.gpu.kernel("mxfp8_gemv", name)?;
                let mut l = KernelLaunch::new(self.gpu, h)
                    .grid([ns.iter().sum::<u32>() / 16, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.slot(2).offset(base * 3072 * 2));
                for (j, key) in keys.iter().enumerate() {
                    l = l
                        .arg_ptr(self.w.at(key))
                        .arg_ptr(self.w.mx[key])
                        .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                        .arg_u32(ns[j]);
                }
                l.arg_u32(rows)
                    .arg_u32(3072)
                    .arg_u32(0)
                    .arg_u32(0)
                    .launch(self.gpu.default_stream())?;
            }
            return Ok(false);
        }
        if !self.wide(m)
            && self.accelerated
            && m > 8
            && ns[0] == 3072
            && !self.w.mx.contains_key(&keys[0])
            && !self.w.nv4.contains_key(&keys[0])
        {
            profile::mark("bf16_proj")?;
            let gate = format!("{a}.wo_gate.weight");
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let kn = if rows <= 8 {
                    "nano_bf16_tc8_parts4"
                } else if rows <= 16 {
                    "nano_bf16_tc16_parts4"
                } else {
                    "nano_bf16_tc32_parts4"
                };
                let mut l = KernelLaunch::new(self.gpu, self.gpu.kernel("nano", kn)?)
                    .grid([(ns.iter().sum::<u32>() + 1536) / 16, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.slot(2).offset(base * 3072 * 2))
                    .arg_u32(rows)
                    .arg_u32(3072);
                let mut offset = 0u32;
                for (j, key) in keys.iter().enumerate() {
                    l = l
                        .arg_ptr(self.w.at(key))
                        .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                        .arg_u32(ns[j]);
                    if j > 0 {
                        l = l.arg_u32(offset);
                    }
                    offset += ns[j] / 16;
                }
                l.arg_ptr(self.w.at(&gate))
                    .arg_ptr(self.slot(10).offset(base * 1536 * 2))
                    .arg_u32(1536)
                    .arg_u32(offset)
                    .launch(self.gpu.default_stream())?;
            }
            return Ok(true);
        }
        for (j, key) in keys.iter().enumerate() {
            self.proj(key, self.slot(2), self.slot(5 + j), m, ns[j], 3072)?;
        }
        Ok(false)
    }
}
