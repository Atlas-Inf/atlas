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
pub(crate) fn layout(width: usize, nv4: bool) -> ([usize; 26], usize) {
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
        if i == 13 {
            // Cover 64-row Q2 head scan and split MQA partials.
            let partial_rows = if nv4 { 64 } else { width.min(MQA_WINDOW) };
            capacity = capacity.max(partial_rows * 16 * 16 * 258 * 4);
            if nv4 {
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
    pub(super) fn window_index(&self, cache: P, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        // Only the currently visible keys need scores. The KV stride stays fixed.
        let span = self.visible.min(self.cap);
        let window = ((32 << 20) / span).min(self.width as u32);
        for start in (0..m).step_by(window as usize) {
            let rows = (m - start).min(window);
            let fast_idx = !self.w.nv4.is_empty();
            self.op(
                if fast_idx {
                    "nano_index_tile64"
                } else {
                    "nano_index_tile"
                },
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
        let window = ((32 << 20) / span).min(len);
        let pos_ptr = self.segs_dev.offset(64 * 16 + seg_idx * 4);
        let q = t(11).offset(tok0 as usize * 512 * 2);
        let g = t(9).offset(tok0 as usize * 4 * 2);
        let ids = t(12).offset(tok0 as usize * 2048 * 4);
        for start in (0..len).step_by(window as usize) {
            let rows = (len - start).min(window);
            self.op(
                "nano_index_tile64",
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
        if !self.w.nv4.is_empty() {
            if self.wide(m) {
                group(self.gpu, t(6), t(20), m, 128)?;
                return self.expert_w4a8(f, m);
            }
            self.op("nano_moe_plan", 1, 1, 1, 512, &[t(6), t(20)], &[m * 10])?;
            for (k, i, j, down) in [("w1", 8, 9, 0u32), ("w2", 9, 10, 1)] {
                let weight = w(&format!("experts.{k}.weight"));
                let scale = w(&format!("experts.{k}.weight_scale"));
                self.op(
                    "nano_moe_tc",
                    192,
                    1,
                    1,
                    256,
                    &[t(i), weight, scale, t(20), t(j)],
                    &[down],
                )?;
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
    // Short decode and verification tiles share one GLM launch across Q/K/V.
    pub(super) fn qkv(&self, a: &str, m: u32, ns: [u32; 3]) -> Result<()> {
        let keys = ["wq", "wk", "wv"].map(|k| format!("{a}.{k}.weight"));
        if self.w.nv4.contains_key(&keys[0]) {
            return self.nv_qkv(&keys, m, ns);
        }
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
            }
            return Ok(());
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
            return Ok(());
        }
        for (j, key) in keys.iter().enumerate() {
            self.proj(key, self.slot(2), self.slot(5 + j), m, ns[j], 3072)?;
        }
        Ok(())
    }
}
