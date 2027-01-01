// SPDX-License-Identifier: AGPL-3.0-only

//! MiniCPM-V 4.7's image processor (`MiniCPMV4_6ImageProcessor`,
//! `downsample_mode: 16x`).
//!
//! One image becomes several crops: an **overview** resized to about 448x448
//! pixels, and, when the image is larger than that, up to `max_slice_nums`
//! **slices** of about 448x448 each, cut from the image resized to a
//! `rows x cols` tiling. Every side is a multiple of 56 pixels, one vision
//! token per 56x56 tile.

use super::*;

/// `scale_resolution`: the side of the square a crop's area is fitted to.
const SCALE_RESOLUTION: f64 = 448.0;

/// Patches one crop may have, and so the tower's buffer size. A crop is about
/// 1024 patches; only an extreme strip (a side ratio past 250) needs more.
pub const MINICPMV_MAX_CROP_PATCHES: usize = 2048;

/// How one image is cut. Sides are `(height, width)` in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    overview: (u32, u32),
    /// `(rows, cols)`, both 0 when the image is not sliced.
    grid: (usize, usize),
    /// The size the image is resized to before it is cut into `grid`.
    refined: (u32, u32),
}

impl Layout {
    fn of(h: u32, w: u32, max_slices: usize, unit: usize) -> Self {
        let grid = slice_grid(h, w, max_slices);
        let (hf, wf) = (h as f64, w as f64);
        let Some((rows, cols)) = grid else {
            return Self {
                overview: best_size(hf, wf, unit, true),
                grid: (0, 0),
                refined: (0, 0),
            };
        };
        let cell = best_size(
            snap(hf, rows) as f64 / rows as f64,
            snap(wf, cols) as f64 / cols as f64,
            unit,
            true,
        );
        Self {
            overview: best_size(hf, wf, unit, false),
            grid: (rows, cols),
            refined: (cell.0 * rows as u32, cell.1 * cols as u32),
        }
    }

    /// Each crop's size: the overview, then the slices in raster order.
    fn crops(&self) -> Vec<(u32, u32)> {
        let (rows, cols) = self.grid;
        let mut out = vec![self.overview];
        if rows * cols > 0 {
            let slice = (self.refined.0 / rows as u32, self.refined.1 / cols as u32);
            out.extend(std::iter::repeat_n(slice, rows * cols));
        }
        out
    }
}

/// `ensure_divide`: the multiple of `unit` nearest `length` (ties to even),
/// at least one `unit`.
fn snap(length: f64, unit: usize) -> u32 {
    ((length / unit as f64).round_ties_even() as u32 * unit as u32).max(unit as u32)
}

/// `find_best_resize`.
fn best_size(mut h: f64, mut w: f64, unit: usize, allow_upscale: bool) -> (u32, u32) {
    if h * w > SCALE_RESOLUTION * SCALE_RESOLUTION || allow_upscale {
        let aspect = w / h;
        h = (SCALE_RESOLUTION / aspect.sqrt()).trunc();
        w = (h * aspect).trunc();
    }
    (snap(h, unit), snap(w, unit))
}

/// `get_sliced_grid`: `(rows, cols)` whose aspect is nearest the image's, or
/// `None` when the image fits one crop.
fn slice_grid(h: u32, w: u32, max_slices: usize) -> Option<(usize, usize)> {
    let log_ratio = (w as f64 / h as f64).ln();
    let ratio = w as f64 * h as f64 / (SCALE_RESOLUTION * SCALE_RESOLUTION);
    let multiple = (ratio.ceil() as usize).min(max_slices);
    if multiple <= 1 {
        return None;
    }
    let (mut best, mut min_error) = ((1, 1), f64::INFINITY);
    for n in [multiple - 1, multiple, multiple + 1] {
        if n == 1 || n > max_slices {
            continue;
        }
        for rows in (1..=n).filter(|r| n.is_multiple_of(*r)) {
            let cols = n / rows;
            let error = (log_ratio - (cols as f64 / rows as f64).ln()).abs();
            if error < min_error || (error == min_error && rows > best.0) {
                best = (rows, cols);
                min_error = error;
            }
        }
    }
    Some(best)
}

/// An image whose crops are known and whose pixels are not yet decoded.
pub struct ProbedSlices {
    header: probe::Header,
    layout: Layout,
    patch_size: usize,
}

/// One crop, ready for the encoder: `(pixels, grid_h, grid_w)`.
pub type Crop = (Vec<f32>, usize, usize);

/// Read `data_uri`'s header and fix the crops its decode will produce.
pub fn probe_slices(data_uri: &str, vcfg: &VisionConfig) -> Result<ProbedSlices> {
    validate_geometry(vcfg)?;
    let family = vcfg
        .minicpmv
        .context("image slicing needs a MiniCPM-V vision config")?;
    let header = probe::read_header(data_uri)?;
    let layout = Layout::of(
        header.height,
        header.width,
        family.max_slice_nums,
        vcfg.patch_size * vcfg.spatial_merge_size,
    );
    let probed = ProbedSlices {
        header,
        layout,
        patch_size: vcfg.patch_size,
    };
    for (gh, gw) in probed.patch_grids() {
        ensure!(
            gh * gw <= MINICPMV_MAX_CROP_PATCHES,
            "a {}x{} image is too narrow: its {gh}x{gw}-patch crop exceeds the encoder's {}",
            probed.header.width,
            probed.header.height,
            MINICPMV_MAX_CROP_PATCHES
        );
    }
    Ok(probed)
}

impl ProbedSlices {
    /// Patch grid of each crop: the overview, then the slices.
    pub fn patch_grids(&self) -> Vec<(usize, usize)> {
        let ps = self.patch_size;
        self.layout
            .crops()
            .iter()
            .map(|&(h, w)| (h as usize / ps, w as usize / ps))
            .collect()
    }

    /// Slices per row; 0 when the image is not sliced.
    pub fn slice_cols(&self) -> usize {
        self.layout.grid.1
    }

    /// Decode, resize and patch every crop, in [`Self::patch_grids`] order.
    pub fn preprocess(self, vcfg: &VisionConfig) -> Result<Vec<Crop>> {
        let _slot = probe::decode_slot(self.header.decoded_bytes);
        let img = decode_bytes(&self.header.bytes, self.header.fmt)?.into_rgb8();
        ensure!(
            (img.width(), img.height()) == (self.header.width, self.header.height),
            "decoded image {}x{} disagrees with its header's {}x{}",
            img.width(),
            img.height(),
            self.header.width,
            self.header.height
        );
        let resize = |(h, w): (u32, u32)| {
            image::imageops::resize(&img, w, h, image::imageops::FilterType::CatmullRom)
        };
        let mut out = vec![patches(&resize(self.layout.overview), vcfg)];
        let (rows, cols) = self.layout.grid;
        if rows * cols > 0 {
            let refined = resize(self.layout.refined);
            let (h, w) = (
                self.layout.refined.0 / rows as u32,
                self.layout.refined.1 / cols as u32,
            );
            for r in 0..rows as u32 {
                for c in 0..cols as u32 {
                    let slice = image::imageops::crop_imm(&refined, c * w, r * h, w, h).to_image();
                    out.push(patches(&slice, vcfg));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "minicpmv_tests.rs"]
mod tests;
