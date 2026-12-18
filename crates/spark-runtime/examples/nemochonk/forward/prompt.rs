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
        if nv4 { 4096 * 10 * 9 / 16 } else { 81920 },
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
            capacity = capacity.max(width.min(32) * 81920);
        }
        if i == 13 {
            // Even the online mode runs the original split MQA on 1..8 rows.
            // Cover 32-row attention and eight full-vocabulary scans even at width eight.
            let partial_rows = if nv4 { 32 } else { width.min(MQA_WINDOW) };
            capacity = capacity.max(partial_rows * 16 * 16 * 258 * 4);
        }
        offset += capacity.next_multiple_of(256);
    }
    debug_assert!(slots[1] >= (MAX_PROMPT_TILE + MAX_PROMPT_TILE.div_ceil(MQA_WINDOW)) * 4);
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
            self.op(
                "nano_index_tile",
                (span - m + start + window.min(m - start)).div_ceil(64),
                rows.div_ceil(16),
                1,
                128,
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
    pub(super) fn expert_pair(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        profile::mark("route_sort")?;
        let compact = !self.w.nv4.is_empty() && (4..=32).contains(&m);
        if compact {
            self.op("nano_short_plan", 1, 1, 1, 512, &[t(6), t(20)], &[m * 10])?;
        } else if m > 8 {
            group(
                self.gpu,
                t(6),
                t(20),
                m,
                if self.w.nv4.is_empty() { 64 } else { 128 },
            )?;
        }
        for (k, n, i, j, down) in [("w1", 4096, 8, 9, 0), ("w2", 768, 9, 10, 1)] {
            let weight = w(&format!("experts.{k}.weight"));
            let scale = w(&format!("experts.{k}.weight_scale"));
            if compact {
                self.op(
                    "nano_short_expert",
                    n / 8,
                    m * 10,
                    1,
                    256,
                    &[t(i), weight, scale, t(20), t(j)],
                    &[down],
                )?;
            } else if m > 8 {
                profile::mark(if down == 0 {
                    "expert_up"
                } else {
                    "expert_down"
                })?;
                if self.w.nv4.is_empty() {
                    grouped(self.gpu, [t(i), weight, scale, t(20), t(j)], m, down)?;
                } else {
                    let sf = self.w.nv4[&format!("{f}.experts.{k}.weight_scale")];
                    let inner = if down == 0 { 768 } else { 4096 };
                    if down == 0 {
                        self.nv_quant(t(i), m, inner)?;
                    }
                    self.nv_tile([weight, sf, t(j)], [m, n, inner], down + 1)?;
                }
            } else {
                self.op(
                    if m == 2 && !self.w.nv4.is_empty() {
                        "nano_expert_pair"
                    } else {
                        "nano_expert"
                    },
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
        if m > 8 && self.w.fp8.contains_key(&keys[0]) {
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
        if m <= 8 && self.w.tiled && self.w.mx.contains_key(&keys[0]) {
            let h = self
                .gpu
                .kernel("mxfp8_gemv", "mxfp8_gemv_tc8_multi_tiled")?;
            let mut l = KernelLaunch::new(self.gpu, h)
                .grid([ns.iter().sum::<u32>() / 16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(self.slot(2));
            for (j, key) in keys.iter().enumerate() {
                l = l
                    .arg_ptr(self.w.at(key))
                    .arg_ptr(self.w.mx[key])
                    .arg_ptr(self.slot(5 + j))
                    .arg_u32(ns[j]);
            }
            return l
                .arg_u32(m)
                .arg_u32(3072)
                .arg_u32(0)
                .arg_u32(0)
                .launch(self.gpu.default_stream());
        }
        for (j, key) in keys.iter().enumerate() {
            self.proj(key, self.slot(2), self.slot(5 + j), m, ns[j], 3072)?;
        }
        Ok(())
    }
}
