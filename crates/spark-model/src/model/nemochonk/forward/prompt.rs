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
