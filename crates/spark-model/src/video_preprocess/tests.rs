// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for video decode, frame sampling and temporal grouping.
//!
//! The sampling arithmetic is where a video's token count comes from, so it is
//! tested as arithmetic — directly, at the boundaries — rather than only
//! through a decoded fixture.

use super::*;
use crate::video_decode_ffmpeg::FfmpegPolicy;

/// The default: no subprocess. Every GIF case must pass without it, which is
/// the guarantee that the pure-Rust path is not quietly depending on ffmpeg.
#[allow(dead_code)]
fn no_ffmpeg() -> FfmpegPolicy {
    FfmpegPolicy::default()
}

#[allow(dead_code)]
fn cfg() -> VisionConfig {
    VisionConfig {
        is_bailing_vl: false,
        is_glm5_next: false,
        is_qwen3vl_video: false,
        is_inkling2: false,
        in_channels: 3,
        depth: 2,
        hidden_size: 32,
        num_heads: 2,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        intermediate_size: 64,
        out_hidden_size: 32,
        projection_intermediate_size: 0,
        rms_norm_eps: 1e-6,
        swiglu_limit: 0.0,
        deepstack_visual_indexes: vec![],
        image_pad_token_id: 248_056,
        video_pad_token_id: 248_057,
        image_start_token_id: 0,
        image_end_token_id: 0,
        video_start_token_id: 0,
        video_end_token_id: 0,
        max_pixels: None,
        token_budgets: Default::default(),
        min_pixels: None,
        video_pixels: None,
        omni: None,
        deepseek_v41: None,
    }
}

// ── sampling ─────────────────────────────────────────────────────────────

/// The count must be a whole number of temporal groups whenever one full
/// group is achievable — a partial group has no representation in the patch
/// tensor, so an odd count at tp=2 is a latent shape bug.
///
/// The one exception is a clip with FEWER frames than a single group. There,
/// sampling reports honestly what it has (see
/// `one_frame_cannot_make_a_group_at_tp2`) and `preprocess_video` is what
/// refuses it. Rounding 1 frame down to 0 here would turn a describable error
/// — "this clip is too short" — into an empty selection that the caller has
/// to reverse-engineer. Writing this invariant without the exception is what
/// caught the disagreement between the two tests.
#[test]
fn the_frame_count_is_always_a_whole_number_of_groups() {
    const TP: usize = 2;
    for n in 1..64usize {
        for fps in [1.0f32, 2.0, 5.0, 7.5, 30.0] {
            let got = sample_indices(n, 30.0, fps, 4, 768, TP);
            if n < TP {
                assert_eq!(got.len(), n, "n={n}: too short for a group, report as-is");
                continue;
            }
            assert_eq!(
                got.len() % TP,
                0,
                "n={n} fps={fps} produced {} frames, not a whole number of groups",
                got.len()
            );
            assert!(got.len() >= TP, "n={n} fps={fps} dropped below one group");
            assert!(got.len() <= n, "n={n} fps={fps} sampled more than it had");
        }
    }
}

#[test]
fn indices_are_in_range_and_non_decreasing() {
    let got = sample_indices(100, 30.0, 2.0, 4, 768, 2);
    assert!(!got.is_empty());
    for w in got.windows(2) {
        assert!(w[0] <= w[1], "indices went backwards: {got:?}");
    }
    assert!(*got.last().unwrap() < 100);
}

/// A 30 fps, 100-frame clip is 3.33 s; at 2 fps that is ~7 frames, rounded
/// down to 6 for three whole groups.
#[test]
fn a_clip_is_sampled_to_the_requested_rate() {
    let got = sample_indices(100, 30.0, 2.0, 4, 768, 2);
    assert_eq!(got.len(), 6, "got {got:?}");
    // Spread across the whole clip, not clustered at the start.
    assert_eq!(got[0], 0);
    assert_eq!(*got.last().unwrap(), 99);
}

/// Never upsample. Asking 30 fps of a clip that only has 4 frames must return
/// those 4, not 4 repeated — repeats inflate the token count with no new
/// information, and the model would be charged for frames that do not exist.
#[test]
fn a_short_clip_is_never_padded_up_to_the_minimum() {
    let got = sample_indices(4, 2.0, 30.0, 16, 768, 2);
    assert_eq!(got.len(), 4);
    assert_eq!(got, vec![0, 1, 2, 3]);
}

#[test]
fn the_max_frames_ceiling_is_honoured() {
    let got = sample_indices(10_000, 30.0, 30.0, 4, 768, 2);
    assert_eq!(got.len(), 768);
}

/// A degenerate rate must not divide by zero or return nothing; it falls back
/// to the checkpoint default rather than failing the request.
#[test]
fn zero_and_nonfinite_rates_fall_back_rather_than_exploding() {
    for (native, target) in [
        (0.0f32, 2.0f32),
        (30.0, 0.0),
        (f32::NAN, 2.0),
        (30.0, f32::INFINITY),
    ] {
        let got = sample_indices(20, native, target, 4, 768, 2);
        assert!(!got.is_empty(), "native={native} target={target} gave none");
        assert_eq!(got.len() % 2, 0);
    }
}

#[test]
fn an_empty_clip_samples_to_nothing() {
    assert!(sample_indices(0, 30.0, 2.0, 4, 768, 2).is_empty());
}

/// A single frame cannot fill a tp=2 group. Sampling reports what it has and
/// `preprocess_video` is what refuses it — checked here so the two stay
/// consistent.
#[test]
fn one_frame_cannot_make_a_group_at_tp2() {
    let got = sample_indices(1, 30.0, 2.0, 4, 768, 2);
    assert_eq!(got.len(), 1, "sampling reports the single frame it has");
    assert!(got.len() < 2, "and it is short of one tp=2 group");
}

#[test]
fn glm5_sampling_plans_whole_temporal_groups() {
    // The old sampler asked ffmpeg for an odd count and then duplicated the
    // last frame so `group_indices` had a full pair. Duplicating charged the
    // model for a frame it could not learn from. The split now is: the planner
    // chooses how many frames to take, and the group step keeps whole pairs of
    // them. So the contract to hold is that grouping never drops a frame the
    // planner asked the decoder for, and that a short clip still yields at
    // least one group.
    for (duration, native, target) in [(2.5, 10.0, 2.0), (1.0, 8.0, 2.0), (300.0, 8.0, 2.0)] {
        let want = crate::video_sample::wanted_frames(duration, native, target, 2_048, DEFAULT_FPS);
        assert!(want >= 1, "planner returned no frames for {duration}s");
        let plan = crate::video_sample::sample_plan(want, duration).expect("plan");
        assert_eq!(plan.times.len(), want);
        let grouped = group_indices(plan.times.len(), 2);
        assert!(!grouped.is_empty(), "one group at tp=2 needs two frames");
        // At most the odd trailing frame is dropped, and the planner's count
        // was available to the caller to round before it got here.
        assert!(
            plan.times.len() - grouped.len() <= 1,
            "grouping dropped {} of {} planned frames",
            plan.times.len() - grouped.len(),
            plan.times.len()
        );
    }
}

// ── decode + grouping, against a real generated GIF ──────────────────────

/// Build an animated GIF of `n` solid-color frames at `size`x`size`.
#[allow(dead_code)]
fn make_gif(n: u16, size: u16) -> String {
    use image::codecs::gif::GifEncoder;
    use image::{Delay, Frame, RgbaImage};
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut enc = GifEncoder::new(&mut buf);
        for i in 0..n {
            // Distinct color per frame so a frame-ordering bug is visible in
            // the pixel data rather than invisible.
            let v = (20 + (i as u32 * 37) % 200) as u8;
            let img = RgbaImage::from_pixel(
                size as u32,
                size as u32,
                // `255 - v` with v <= 219, not `200 - v`: v exceeds 200 from
                // frame 5 on and the subtraction underflowed in debug builds.
                image::Rgba([v, 40, 255 - v, 255]),
            );
            let mut f = Frame::from_parts(img, 0, 0, Delay::from_numer_denom_ms(100, 1));
            f = Frame::from_parts(f.into_buffer(), 0, 0, Delay::from_numer_denom_ms(100, 1));
            enc.encode_frame(f).expect("encode frame");
        }
    }
    use base64::Engine as _;
    format!(
        "data:image/gif;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&buf)
    )
}

/// A GIF whose frames all declare a 0 ms delay carries no timeline of its
/// own; the sampler must see the duration the fallback rate implies
/// (`count / DEFAULT_FPS`, issue #352), not 0 seconds — which made the
/// `unwrap_or(cap)` floor read a frame cap as seconds and collapse the plan.
#[test]
fn a_zero_delay_gif_samples_the_fallback_timeline() {
    use base64::Engine as _;
    use image::codecs::gif::GifEncoder;
    use image::{Delay, Frame, RgbaImage};
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut enc = GifEncoder::new(&mut buf);
        for i in 0..8u16 {
            let v = (20 + (i as u32 * 37) % 200) as u8;
            let img = RgbaImage::from_pixel(64, 64, image::Rgba([v, 40, 255 - v, 255]));
            let f = Frame::from_parts(img, 0, 0, Delay::from_numer_denom_ms(0, 1));
            enc.encode_frame(f).expect("encode frame");
        }
    }
    let uri = format!(
        "data:image/gif;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&buf)
    );
    // 8 frames at the 2 fps fallback = a 4-second clip. The buggy path gave
    // the sampler 0 s and the plan collapsed to ~a frame; the fix spans the
    // whole clip the same way the 8-frame/4 s MP4 fixture does.
    let (frames, timestamps) = decode_frames(&uri, 10.0, &no_ffmpeg()).expect("decode");
    assert!(
        frames.len() > 1,
        "zero-delay GIF collapsed to {} frame(s)",
        frames.len()
    );
    assert_eq!(timestamps.len(), frames.len());
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    assert_eq!(v.grid_t, 4, "8 frames at tp=2 = 4 temporal groups");
}

#[test]
fn an_animated_gif_decodes_to_its_frames() {
    let uri = make_gif(6, 64);
    let (frames, timestamps) = decode_frames(&uri, 10.0, &no_ffmpeg()).expect("decode");
    assert_eq!(frames.len(), 6);
    // PER-FRAME timestamps, not one nominal fps for the whole clip: the decoder
    // reports where each returned frame actually sits so the sample plan can
    // span the full duration instead of the leading seconds.
    assert_eq!(timestamps.len(), frames.len(), "one timestamp per frame");
    // 100 ms per frame → 10 fps.
    let steps: Vec<f32> = timestamps.windows(2).map(|w| w[1] - w[0]).collect();
    let mean_step = steps.iter().sum::<f32>() / steps.len() as f32;
    assert!(
        (mean_step - 0.1).abs() < 0.02,
        "timestamps were {timestamps:?}"
    );
}

/// The shape contract the encoder depends on: one buffer per temporal group,
/// each exactly `grid_h * grid_w * (C * tp * patch²)` long.
#[test]
fn grouping_produces_correctly_shaped_buffers() {
    let uri = make_gif(8, 64);
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    assert_eq!(v.grid_h, 4, "64px / 16 = 4 patches");
    assert_eq!(v.grid_w, 4);
    assert_eq!(v.grid_t, 4, "8 frames at tp=2 = 4 groups");
    assert_eq!(v.groups.len(), 4);
    let expect = v.grid_h * v.grid_w * 3 * 2 * 16 * 16;
    for (i, g) in v.groups.iter().enumerate() {
        assert_eq!(g.len(), expect, "group {i} is the wrong length");
    }
}

#[test]
fn qwen_odd_clip_repeats_only_the_final_temporal_slot() {
    let uri = make_gif(3, 64);
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    assert_eq!(
        v.grid_t, 2,
        "Qwen patchify pads 3 frames to two temporal groups"
    );
    assert_eq!(v.groups.len(), 2);
    let ps = 16usize;
    let last = &v.groups[1];
    assert_eq!(
        last[0],
        last[ps * ps],
        "only the final temporal slot is padded"
    );
    assert!((v.timestamps[1] - 0.2).abs() < 0.001, "{:?}", v.timestamps);
}

#[test]
fn qwen_video_timestamps_average_each_temporal_pair() {
    let uri = make_gif(4, 64);
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    assert_eq!(v.grid_t, 2);
    assert_eq!(v.timestamps.len(), 2);
    assert!((v.timestamps[0] - 0.05).abs() < 0.001, "{:?}", v.timestamps);
    assert!((v.timestamps[1] - 0.25).abs() < 0.001, "{:?}", v.timestamps);
}

/// Token accounting, which is what the prompt-side pad run must match.
#[test]
fn pad_count_is_groups_times_the_merged_plane() {
    let uri = make_gif(8, 64);
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    // 4 groups × (4/2 × 4/2) = 4 × 4 = 16
    assert_eq!(v.pad_count(2), 16);
    assert_eq!(v.pad_count(1), 4 * 16);
}

/// Distinct frames must land in distinct temporal slots. If the grouping ever
/// duplicated one frame across the tp axis — the way a STILL deliberately
/// does — a video would silently become a slideshow of doubled stills, and
/// every shape check above would still pass.
#[test]
fn the_two_frames_of_a_group_are_actually_different() {
    let uri = make_gif(4, 64);
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    let ps = 16usize;
    let g = &v.groups[0];
    // Offsets of t=0 and t=1 within channel 0 of patch 0.
    let a = g[0];
    let b = g[ps * ps];
    assert_ne!(
        a, b,
        "t=0 and t=1 hold identical pixels — the frames were duplicated, not paired"
    );
}

/// Consecutive groups must differ too: group 1 must not be a copy of group 0.
#[test]
fn consecutive_groups_hold_different_frames() {
    let uri = make_gif(4, 64);
    let v = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("preprocess");
    assert_eq!(v.groups.len(), 2);
    assert_ne!(v.groups[0][0], v.groups[1][0], "group 1 repeated group 0");
}

/// The area bound applies to video exactly as it does to stills — a video is
/// far more expensive per item, so a bound that silently did not apply here
/// would be the worse omission.
#[test]
fn the_area_bound_shrinks_the_grid() {
    let uri = make_gif(4, 256);
    let big = preprocess_video(&uri, &cfg(), None, 10.0, &no_ffmpeg()).expect("unbounded");
    let small = preprocess_video(&uri, &cfg(), Some(64 * 64), 10.0, &no_ffmpeg()).expect("bounded");
    assert!(
        small.grid_h < big.grid_h,
        "bound {}x{} did not shrink {}x{}",
        small.grid_h,
        small.grid_w,
        big.grid_h,
        big.grid_w
    );
    assert_eq!(
        small.grid_t, big.grid_t,
        "the bound is spatial, not temporal"
    );
}

// ── refusals ─────────────────────────────────────────────────────────────

/// An mp4 must be named, not misparsed. The error tells the operator what to
/// do, because "not a decodable animation" leaves them guessing at whether
/// the file is corrupt.
#[test]
fn an_mp4_is_refused_by_name_with_a_conversion_hint() {
    use base64::Engine as _;
    let uri = format!(
        "data:video/mp4;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(b"\x00\x00\x00\x20ftypmp42")
    );
    let err = format!("{:#}", decode_frames(&uri, 10.0, &no_ffmpeg()).unwrap_err());
    assert!(err.contains("mp4"), "{err}");
    assert!(err.contains("ffmpeg"), "no conversion hint: {err}");
}

#[test]
fn garbage_is_an_error_not_a_panic() {
    assert!(decode_frames("data:video/gif;base64,bm90LWEtZ2lm", 10.0, &no_ffmpeg()).is_err());
    assert!(decode_frames("!!! not base64 !!!", 10.0, &no_ffmpeg()).is_err());
}

#[test]
fn invalid_geometry_is_refused_before_dividing_by_it() {
    let uri = make_gif(4, 64);
    let mut c = cfg();
    c.temporal_patch_size = 0;
    assert!(preprocess_video(&uri, &c, None, 10.0, &no_ffmpeg()).is_err());
    let mut c = cfg();
    c.patch_size = 0;
    assert!(preprocess_video(&uri, &c, None, 10.0, &no_ffmpeg()).is_err());
}

#[test]
fn gif_respects_explicit_aggregate_decode_budget() {
    let uri = make_gif(4, 64);
    let mut policy = no_ffmpeg();
    policy.max_total_decoded_pixels = Some(4 * 64 * 64);
    assert!(decode_frames(&uri, 10.0, &policy).is_ok());
    policy.max_total_decoded_pixels = Some(4 * 64 * 64 - 1);
    let error = format!("{:#}", decode_frames(&uri, 10.0, &policy).unwrap_err());
    assert!(error.contains("decoded-image budget"), "{error}");
}

// ── GLM-5.3: the reference sampler and processor ─────────────────────────
// (Enntity/atlas f3f3876b.)

fn glm_cfg() -> VisionConfig {
    VisionConfig {
        is_bailing_vl: false,
        is_glm5_next: true,
        patch_size: 14,
        ..cfg()
    }
}

/// The reference pads one sampled frame into a temporal pair rather than
/// refusing it; Qwen keeps the short-clip refusal above.
#[test]
fn a_glm_single_sample_is_padded_to_a_temporal_group() {
    let video = preprocess_video(&make_gif(1, 64), &glm_cfg(), None, 10.0, &no_ffmpeg())
        .expect("the reference pads a sampled frame");
    assert_eq!(video.grid_t, 1);
    assert_eq!(video.timestamps, vec![0.0]);
}

/// A 2.5 s GIF at 10 fps samples frames [0, 6, 12, 18, 24] (the reference
/// returns them with the last repeated to fill the third pair), resized as one
/// five-frame volume: 64x64 is under the 16-token minimum, so it is upscaled
/// onto an 84x84 canvas. Each group is stamped with its first frame's whole
/// second.
#[test]
fn a_glm_clip_takes_the_reference_frames_canvas_and_timestamps() {
    let v = preprocess_video(&make_gif(25, 64), &glm_cfg(), None, 2.0, &no_ffmpeg()).unwrap();
    assert_eq!((v.grid_t, v.grid_h, v.grid_w), (3, 6, 6));
    assert_eq!(v.timestamps, vec![0.0, 1.0, 2.0]);
    let last = &v.groups[2];
    // Frame 24 twice: each patch's two temporal slices are equal.
    let patch_dim = 3 * 2 * 14 * 14;
    for patch in last.chunks(patch_dim) {
        for c in 0..3 {
            let slice = |t: usize| &patch[c * 392 + t * 196..c * 392 + (t + 1) * 196];
            assert_eq!(slice(0), slice(1));
        }
    }
    // Under one second still samples (one frame, padded to a pair); under
    // half a second samples nothing, as in the reference.
    let short = preprocess_video(&make_gif(9, 64), &glm_cfg(), None, 2.0, &no_ffmpeg()).unwrap();
    assert_eq!(
        (short.grid_t, short.grid_h, short.timestamps.len()),
        (1, 12, 1)
    );
    let err = preprocess_video(&make_gif(3, 64), &glm_cfg(), None, 2.0, &no_ffmpeg()).unwrap_err();
    assert!(format!("{err:#}").contains("too short"), "{err:#}");
}

#[test]
fn glm_video_volume_bound_counts_the_padded_final_group() {
    let uri = make_gif(25, 64);
    let mut policy = no_ffmpeg();
    policy.max_total_decoded_pixels = Some(6 * 84 * 84);
    assert!(preprocess_video(&uri, &glm_cfg(), None, 2.0, &policy).is_ok());
    policy.max_total_decoded_pixels = Some(6 * 84 * 84 - 1);
    let error = preprocess_video(&uri, &glm_cfg(), None, 2.0, &policy).unwrap_err();
    assert!(error.to_string().contains("volume bound"), "{error:#}");
}
