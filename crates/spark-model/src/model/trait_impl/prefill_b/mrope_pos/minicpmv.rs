// SPDX-License-Identifier: AGPL-3.0-only

//! MiniCPM-V 4.7's canvas MRoPE (`mrope_mode: canvas`), a port of the
//! reference `MiniCPMV4_7Model.get_rope_index`.
//!
//! A picture is a **frame**: a thumbnail crop, optionally followed by the
//! high-resolution **slices** that tile it. All of a frame's crops share one
//! `[H, W]` canvas at one temporal position: slices sit at their place in the
//! tiling, the thumbnail is stretched over the whole canvas, and the marker
//! tokens around each crop pin its corners. Frames separated only by markers
//! and newlines (how a clip emits its frames) form a **group**. Everything
//! else is ordinary 1-D text.
//!
//! The layout is read off the tokens, so it needs the complete prompt.

use std::ops::Range;

use anyhow::Result;
use atlas_core::config::ModelConfig;

use crate::request_local::request_local;

/// The marker tokens the canvas is anchored on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CanvasMarkers {
    pub image_start: u32,
    pub image_end: u32,
    pub slice_start: u32,
    pub slice_end: u32,
    pub newline: u32,
}

impl CanvasMarkers {
    /// The checkpoint's markers; `None` for any other model family.
    pub(crate) fn of(config: &ModelConfig) -> Option<Self> {
        let v = config.vision.as_ref()?;
        let m = v.minicpmv?;
        Some(Self {
            image_start: v.image_start_token_id,
            image_end: v.image_end_token_id,
            slice_start: m.slice_start_token_id,
            slice_end: m.slice_end_token_id,
            newline: m.newline_token_id,
        })
    }

    fn structural(&self, tok: u32) -> bool {
        [
            self.image_start,
            self.image_end,
            self.slice_start,
            self.slice_end,
        ]
        .contains(&tok)
    }
}

struct Frame {
    thumb: Range<usize>,
    slices: Vec<Range<usize>>,
    /// One past the markers that close the frame.
    end: usize,
}

struct Group {
    /// The `<image>` marker that opens the group's first frame.
    start: usize,
    frames: Vec<Frame>,
}

/// Maximal runs of one pad token: each is one crop.
fn crops(tokens: &[u32], image_pad: u32, video_pad: u32) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        if tok != image_pad && tok != video_pad {
            continue;
        }
        match out.last_mut() {
            Some(run) if run.end == i && tokens[i - 1] == tok => run.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

fn groups(tokens: &[u32], crops: Vec<Range<usize>>, m: &CanvasMarkers) -> Result<Vec<Group>> {
    let mut out: Vec<Group> = Vec::new();
    let mut previous_end = 0;
    for crop in crops {
        let end = crop.end;
        let marker = crop.start.checked_sub(1).map(|i| tokens[i]);
        match (marker, out.last_mut().and_then(|g| g.frames.last_mut())) {
            (Some(tok), Some(frame)) if tok == m.slice_start => frame.slices.push(crop),
            (Some(tok), _) if tok == m.image_start => {
                let start = crop.start - 1;
                let adjacent = !out.is_empty()
                    && tokens[previous_end..start]
                        .iter()
                        .all(|&t| m.structural(t) || t == m.newline);
                let frame = Frame {
                    thumb: crop,
                    slices: Vec::new(),
                    end: 0,
                };
                match out.last_mut() {
                    Some(group) if adjacent => group.frames.push(frame),
                    _ => out.push(Group {
                        start,
                        frames: vec![frame],
                    }),
                }
            }
            _ => {
                return Err(request_local(format!(
                    "vision pad run at token {} is not opened by an image or slice marker",
                    crop.start
                )));
            }
        }
        previous_end = end;
    }
    for frame in out.iter_mut().flat_map(|g| g.frames.iter_mut()) {
        let last = frame.slices.last().unwrap_or(&frame.thumb).end;
        let markers = tokens[last..].iter().take_while(|&&t| m.structural(t));
        frame.end = last + markers.count();
    }
    Ok(out)
}

/// `torch.linspace(0, canvas - 1, n).round()`: single precision, filled from
/// both ends, ties to even.
fn stretch(canvas: usize, n: usize) -> Vec<u32> {
    let last = canvas.saturating_sub(1) as f32;
    let step = if n > 1 { last / (n - 1) as f32 } else { 0.0 };
    (0..n)
        .map(|i| {
            let v = if i < n / 2 || n == 1 {
                step * i as f32
            } else {
                last - step * (n - 1 - i) as f32
            };
            v.round_ties_even() as u32
        })
        .collect()
}

/// `(rows, cols)` of a frame's slices: a gap wider than `</slice><slice>`
/// holds the newline that ends the first row.
fn slice_layout(slices: &[Range<usize>]) -> (usize, usize) {
    let cols = slices
        .windows(2)
        .position(|w| w[1].start - w[0].end > 2)
        .map_or(slices.len(), |k| k + 1);
    if slices.len().is_multiple_of(cols) {
        (slices.len() / cols, cols)
    } else {
        (1, slices.len())
    }
}

/// Append the canvas positions of the whole prompt `tokens` to `t`/`h`/`w`.
/// `grids` holds this request's `(1, rows, cols)` token grid per crop, in
/// prompt order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_minicpmv(
    tokens: &[u32],
    grids: &[(usize, usize, usize)],
    markers: &CanvasMarkers,
    image_pad: u32,
    video_pad: u32,
    t: &mut Vec<u32>,
    h: &mut Vec<u32>,
    w: &mut Vec<u32>,
) -> Result<()> {
    let crops = crops(tokens, image_pad, video_pad);
    if crops.len() != grids.len()
        || crops
            .iter()
            .zip(grids)
            .any(|(c, &(_, gh, gw))| c.len() != gh * gw)
    {
        return Err(request_local(format!(
            "the prompt's {} vision pad runs do not match its {} crop grids",
            crops.len(),
            grids.len()
        )));
    }
    let mut grids = grids.iter().map(|&(_, gh, gw)| (gh, gw));
    let mut next_grid = || grids.next().expect("one grid per crop, checked above");

    let mut pos = [0u32; 3].map(|_| vec![0u32; tokens.len()]);
    let text = |pos: &mut [Vec<u32>; 3], span: Range<usize>, base: u32| {
        for axis in pos.iter_mut() {
            for (k, p) in axis[span.clone()].iter_mut().enumerate() {
                *p = base + k as u32;
            }
        }
    };
    let mut current = 0u32;
    let mut cursor = 0usize;
    for group in groups(tokens, crops, markers)? {
        if group.start > cursor {
            text(&mut pos, cursor..group.start, current);
            current += (group.start - cursor) as u32;
        }
        cursor = group.start;
        for frame in &group.frames {
            let start = frame.thumb.start - 1;
            // Text between two frames of a group; the extra step keeps the
            // next frame's `<image>` off the last of it.
            if start > cursor {
                text(&mut pos, cursor..start, current);
                current += (start - cursor) as u32 + 1;
            }
            let origin = current;
            let thumb = next_grid();
            let slice_grids: Vec<_> = frame.slices.iter().map(|_| next_grid()).collect();
            let (rows, cols) = match frame.slices.as_slice() {
                [] => (0, 1),
                slices => slice_layout(slices),
            };
            let (slice_h, slice_w) = slice_grids.first().copied().unwrap_or((0, 0));
            let (canvas_h, canvas_w) = match slice_grids.first() {
                Some(_) => (rows * slice_h, cols * slice_w),
                None => thumb,
            };

            for axis in pos.iter_mut() {
                axis[start..frame.end].fill(origin);
            }
            let mut pin = |at: usize, dh: usize, dw: usize| {
                pos[1][at] = origin + dh as u32;
                pos[2][at] = origin + dw as u32;
            };
            if frame.thumb.end < frame.end {
                pin(frame.thumb.end, canvas_h, canvas_w);
            }
            for (k, (slice, &(gh, gw))) in frame.slices.iter().zip(&slice_grids).enumerate() {
                let (dh, dw) = ((k / cols) * slice_h, (k % cols) * slice_w);
                pin(slice.start - 1, dh, dw);
                if slice.end < frame.end {
                    pin(slice.end, dh + gh - 1, dw + gw - 1);
                }
                for (i, at) in slice.clone().enumerate() {
                    pin(at, dh + i / gw, dw + i % gw);
                }
            }
            // The newline ending a row of slices sits past its right edge.
            for (k, pair) in frame.slices.windows(2).enumerate() {
                if pair[1].start - pair[0].end > 2 {
                    for at in pair[0].end + 1..pair[1].start - 1 {
                        pin(at, (k / cols + 1) * slice_h - 1, cols * slice_w);
                    }
                }
            }
            let (row_at, col_at) = (stretch(canvas_h, thumb.0), stretch(canvas_w, thumb.1));
            for (i, at) in frame.thumb.clone().enumerate() {
                pin(
                    at,
                    row_at[i / thumb.1] as usize,
                    col_at[i % thumb.1] as usize,
                );
            }
            let halo = origin.saturating_sub(1);
            pos[1][start] = halo;
            pos[2][start] = halo;

            current = origin + canvas_h.max(canvas_w) as u32 + 1;
            cursor = frame.end;
        }
    }
    text(&mut pos, cursor..tokens.len(), current);
    let [pt, ph, pw] = pos;
    t.extend(pt);
    h.extend(ph);
    w.extend(pw);
    Ok(())
}

/// What decode adds to the sequence length to get the next token's position
/// (the reference's `rope_deltas`).
pub(crate) fn minicpmv_rope_delta(
    prompt: &[u32],
    grids: &[(usize, usize, usize)],
    markers: &CanvasMarkers,
    image_pad: u32,
    video_pad: u32,
) -> Result<i32> {
    let (mut t, mut h, mut w) = (Vec::new(), Vec::new(), Vec::new());
    build_minicpmv(
        prompt, grids, markers, image_pad, video_pad, &mut t, &mut h, &mut w,
    )?;
    let max = t.iter().chain(&h).chain(&w).copied().max();
    Ok(max.map_or(0, |m| m as i32 + 1 - prompt.len() as i32))
}

#[cfg(test)]
#[path = "minicpmv_tests.rs"]
mod tests;
