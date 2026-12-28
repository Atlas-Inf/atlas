// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 image preprocessor (`inference/image_processor.py`).
//!
//! Computes the exact aspect-preserving pixel canvas `(best_height, best_width)`
//! bounded by `min_pixels` and `max_image_tokens`, resizes and center-pads the
//! image onto `(127, 127, 127)` matching PIL `ImageOps.pad`, normalizes to
//! `[-1, 1]`, and packs `[n_vit_h * n_vit_w, 3 * patch_size²]` patches in
//! `(ph, pw, c, py, px)` order.

use anyhow::{Context, Result, ensure};
use atlas_core::config::VisionConfig;
use image::{Rgb, RgbImage};

/// Total LLM tokens occupied by an image whose aligner grid is `n_llm_h × n_llm_w`:
/// `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`.
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

fn llm_grid(
    best_height: usize,
    best_width: usize,
    patch_size: usize,
    downsample_ratio: usize,
) -> (usize, usize) {
    (
        (best_height / patch_size).div_ceil(downsample_ratio),
        (best_width / patch_size).div_ceil(downsample_ratio),
    )
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = height as f64 / width as f64;
    let max_w_float = ((max_n_token - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token - 2) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, max_n_token.saturating_sub(3).max(1) * cell);
    }
    let beta = (max_w_float.floor() * cell as f64 / width as f64)
        .min(max_h_float.floor() * cell as f64 / height as f64);
    let bh = ((height as f64 * beta / patch_size as f64).floor() as usize).max(1) * patch_size;
    let bw = ((width as f64 * beta / patch_size as f64).floor() as usize).max(1) * patch_size;
    (bh, bw)
}

/// Exact port of `plan_image_grid` + `safe_resize` in `inference/image_processor.py`.
/// Returns `(n_llm_h, n_llm_w, best_height, best_width)`.
pub(crate) fn plan_image_grid(
    vcfg: &VisionConfig,
    orig_h: u32,
    orig_w: u32,
) -> Result<(usize, usize, usize, usize)> {
    ensure!(orig_h > 0 && orig_w > 0, "empty image");
    let dv = vcfg
        .deepseek_v41
        .as_ref()
        .context("deepseek_v41 image preprocessor requires deepseek_v41 vision config")?;
    let p = vcfg.patch_size;
    let r = vcfg.spatial_merge_size;
    let mut width = orig_w as usize;
    let mut height = orig_h as usize;
    if let Some(max_ratio) = dv.max_wh_ratio
        && width > height.saturating_mul(max_ratio)
    {
        width = height.saturating_mul(max_ratio);
    }
    let area = width.saturating_mul(height);
    if area > 0 && area < dv.min_pixels {
        let ratio = (dv.min_pixels as f64 / area as f64).sqrt();
        width = ((width as f64 * ratio) as usize).max(1);
        height = ((height as f64 * ratio) as usize).max(1);
    }
    let mut best_width = width.div_ceil(p) * p;
    let mut best_height = height.div_ceil(p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_height, best_width, p, r);
    if num_image_tokens(n_llm_h, n_llm_w) > dv.max_image_tokens {
        (best_height, best_width) = solve_resize_ratio(height, width, p, r, dv.max_image_tokens);
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, p, r);
        ensure!(
            num_image_tokens(n_llm_h, n_llm_w) <= dv.max_image_tokens,
            "deepseek_v41 image grid {n_llm_h}x{n_llm_w} exceeds max_image_tokens {}",
            dv.max_image_tokens
        );
    }
    Ok((n_llm_h, n_llm_w, best_height, best_width))
}

/// Target canvas `(best_height, best_width)` in pixels.
pub(crate) fn target_size(vcfg: &VisionConfig, orig_h: u32, orig_w: u32) -> Result<(u32, u32)> {
    let (_, _, bh, bw) = plan_image_grid(vcfg, orig_h, orig_w)?;
    Ok((bh as u32, bw as u32))
}

/// Exact match to PIL `ImageOps.pad(img, (best_w, best_h), BICUBIC, color=(127, 127, 127))`.
fn pad_contain_rgb(img: &RgbImage, best_w: u32, best_h: u32) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let im_ratio = w as f64 / h as f64;
    let dest_ratio = best_w as f64 / best_h as f64;
    let (rw, rh) = if (im_ratio - dest_ratio).abs() < 1e-12 {
        (best_w, best_h)
    } else if im_ratio > dest_ratio {
        let new_h = ((h as f64 / w as f64) * best_w as f64).round_ties_even() as u32;
        (best_w, new_h.clamp(1, best_h))
    } else {
        let new_w = ((w as f64 / h as f64) * best_h as f64).round_ties_even() as u32;
        (new_w.clamp(1, best_w), best_h)
    };
    let resized = if (rw, rh) == (w, h) {
        img.clone()
    } else {
        image::imageops::resize(img, rw, rh, image::imageops::FilterType::CatmullRom)
    };
    if (rw, rh) == (best_w, best_h) {
        return resized;
    }
    let mut canvas = RgbImage::from_pixel(best_w, best_h, Rgb([127, 127, 127]));
    let x0 = if rw != best_w {
        ((best_w - rw) as f64 * 0.5).round_ties_even() as u32
    } else {
        0
    };
    let y0 = if rh != best_h {
        ((best_h - rh) as f64 * 0.5).round_ties_even() as u32
    } else {
        0
    };
    image::imageops::replace(&mut canvas, &resized, i64::from(x0), i64::from(y0));
    canvas
}

/// Resize/pad `img` and pack normalized patches `[n_vit_h * n_vit_w, 3 * p * p]`.
pub(crate) fn patchify(vcfg: &VisionConfig, img: &RgbImage) -> Result<(Vec<f32>, usize, usize)> {
    let dv = vcfg
        .deepseek_v41
        .as_ref()
        .context("deepseek_v41 patchify requires deepseek_v41 vision config")?;
    let (_, _, best_h, best_w) = plan_image_grid(vcfg, img.height(), img.width())?;
    let prepared = if dv
        .max_wh_ratio
        .is_some_and(|mr| img.width() as usize >= mr.saturating_mul(img.height() as usize))
    {
        image::imageops::resize(
            img,
            best_w as u32,
            best_h as u32,
            image::imageops::FilterType::CatmullRom,
        )
    } else {
        pad_contain_rgb(img, best_w as u32, best_h as u32)
    };
    let p = vcfg.patch_size;
    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let patch_dim = 3 * p * p;
    let mut pixels = vec![0.0f32; n_vit_h * n_vit_w * patch_dim];
    for ph in 0..n_vit_h {
        for pw in 0..n_vit_w {
            let base = (ph * n_vit_w + pw) * patch_dim;
            for c in 0..3usize {
                let c_off = base + c * p * p;
                for py in 0..p {
                    let y = (ph * p + py) as u32;
                    for px in 0..p {
                        let x = (pw * p + px) as u32;
                        let v = prepared.get_pixel(x, y)[c] as f32 / 255.0;
                        pixels[c_off + py * p + px] = (v - 0.5) / 0.5;
                    }
                }
            }
        }
    }
    Ok((pixels, n_vit_h, n_vit_w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::config::DeepseekV41VisionConfig;

    fn vcfg() -> VisionConfig {
        VisionConfig {
            patch_size: 14,
            spatial_merge_size: 3,
            temporal_patch_size: 1,
            hidden_size: 1024,
            num_heads: 16,
            intermediate_size: 2816,
            out_hidden_size: 5120,
            deepseek_v41: Some(DeepseekV41VisionConfig {
                rope_theta: 10_000.0,
                max_image_tokens: 1024,
                min_pixels: 544 * 544,
                max_wh_ratio: None,
            }),
            ..crate::vision_preprocess::fixtures::qwen_config()
        }
    }

    #[test]
    fn small_image_upscales_to_min_pixels_and_stays_within_budget() {
        let v = vcfg();
        // 100x100 -> upscaled to 544x544 -> ceil(544/14)*14 = 546x546 (39x39 patches, 13x13 llm grid)
        let (lh, lw, bh, bw) = plan_image_grid(&v, 100, 100).unwrap();
        assert_eq!((bh, bw), (546, 546));
        assert_eq!((lh, lw), (13, 13));
        assert_eq!(num_image_tokens(lh, lw), 13 * 14 + 2);
    }

    #[test]
    fn large_image_shrinks_within_1024_tokens() {
        let v = vcfg();
        let (lh, lw, bh, bw) = plan_image_grid(&v, 2000, 3000).unwrap();
        assert!(bh % 14 == 0 && bw % 14 == 0);
        assert!(num_image_tokens(lh, lw) <= 1024);
        assert!(num_image_tokens(lh, lw) > 850);
    }

    #[test]
    fn patchify_packs_channel_first_patches_with_gray_pad() {
        let v = vcfg();
        let mut img = RgbImage::from_pixel(546, 546, Rgb([255, 0, 128]));
        img.put_pixel(15, 2, Rgb([0, 255, 0])); // ph=0, pw=1, py=2, px=1
        let (px, gh, gw) = patchify(&v, &img).unwrap();
        assert_eq!((gh, gw), (39, 39));
        let patch_dim = 3 * 14 * 14;
        assert_eq!(px.len(), 39 * 39 * patch_dim);
        // Patch (0, 1), pixel (py=2, px=1): R=-1, G=+1, B=-1
        let base = patch_dim;
        assert!((px[base + 2 * 14 + 1] - (-1.0)).abs() < 1e-6);
        assert!((px[base + 196 + 2 * 14 + 1] - 1.0).abs() < 1e-6);
        assert!((px[base + 392 + 2 * 14 + 1] - (-1.0)).abs() < 1e-6);
    }
}
