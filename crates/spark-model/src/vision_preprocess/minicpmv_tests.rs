// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use atlas_core::config::MiniCpmVisionConfig;

fn config(max_slice_nums: usize) -> VisionConfig {
    VisionConfig {
        patch_size: 14,
        temporal_patch_size: 1,
        spatial_merge_size: 4,
        minicpmv: Some(MiniCpmVisionConfig {
            insert_layer: 6,
            position_side: 70,
            slice_start_token_id: 88,
            slice_end_token_id: 89,
            newline_token_id: 198,
            max_slice_nums,
        }),
        ..fixtures::qwen_config()
    }
}

/// `[h, w, max_slices, overview h, w, rows, cols, refined h, w]` from the
/// reference processor (transformers `image_processing_pil_minicpmv4_6`).
#[test]
fn layouts_match_the_reference() {
    let cases: Vec<[u32; 9]> =
        serde_json::from_str(include_str!("testdata/minicpmv_slices.json")).unwrap();
    assert_eq!(cases.len(), 63);
    for [h, w, max, oh, ow, rows, cols, rh, rw] in cases {
        assert_eq!(
            Layout::of(h, w, max as usize, 56),
            Layout {
                overview: (oh, ow),
                grid: (rows as usize, cols as usize),
                refined: (rh, rw),
            },
            "{w}x{h}, at most {max} slices"
        );
    }
}

fn png(w: u32, h: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> String {
    let img = RgbImage::from_fn(w, h, |x, y| Rgb(pixel(x, y)));
    let mut bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    fixtures::data_uri("image/png", bytes.get_ref())
}

#[test]
fn slices_are_the_image_in_raster_order() {
    // Four flat quadrants: 2x2 slices, one colour each.
    let uri = png(896, 896, |x, y| {
        [
            if x < 448 { 0 } else { 255 },
            if y < 448 { 0 } else { 255 },
            0,
        ]
    });
    let vcfg = config(9);
    let probed = probe_slices(&uri, &vcfg).unwrap();
    assert_eq!(probed.slice_cols(), 2);
    let grids = probed.patch_grids();
    assert_eq!(grids, vec![(32, 32); 5]);
    let crops = probed.preprocess(&vcfg).unwrap();
    assert_eq!(crops.len(), 5);
    let area = 14 * 14;
    for (k, (pixels, gh, gw)) in crops.iter().enumerate() {
        assert_eq!(pixels.len(), gh * gw * 3 * area);
        if k > 0 {
            // The slice's centre patch, away from the resampled edges.
            let patch = &pixels[(16 * gw + 16) * 3 * area..][..3 * area];
            let want = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]][k - 1];
            assert_eq!([patch[0], patch[area]], want, "slice {k}");
            assert_eq!(patch[2 * area], -1.0);
        }
    }
}

#[test]
fn a_small_image_is_one_upscaled_crop() {
    let vcfg = config(9);
    let probed = probe_slices(&png(100, 50, |_, _| [9, 9, 9]), &vcfg).unwrap();
    assert_eq!((probed.slice_cols(), probed.patch_grids().len()), (0, 1));
    let (gh, gw) = probed.patch_grids()[0];
    assert!(gh.is_multiple_of(4) && gw.is_multiple_of(4) && gh * gw > 900);
}

#[test]
fn a_strip_past_the_encoder_and_the_unsliced_path_are_refused() {
    let vcfg = config(9);
    let strip = png(4000, 1, |_, _| [0, 0, 0]);
    let err = probe_slices(&strip, &vcfg).err().unwrap().to_string();
    assert!(err.contains("too narrow"), "{err}");
    let square = png(64, 64, |_, _| [0, 0, 0]);
    assert!(probe_image(&square, &vcfg, None).is_err());
    assert!(probe_slices(&square, &fixtures::qwen_config()).is_err());
}
