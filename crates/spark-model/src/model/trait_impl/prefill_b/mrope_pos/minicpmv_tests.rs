// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

const IMAGE_PAD: u32 = 56;
const VIDEO_PAD: u32 = 57;
const MARKERS: CanvasMarkers = CanvasMarkers {
    image_start: 78,
    image_end: 79,
    slice_start: 88,
    slice_end: 89,
    newline: 198,
};

/// One prompt and the reference `get_rope_index`'s answer for it
/// (transformers `minicpmv4_7`, `testdata/minicpmv_canvas.json`).
#[derive(serde::Deserialize)]
struct Case {
    name: String,
    tokens: Vec<u32>,
    grids: Vec<(usize, usize, usize)>,
    t: Vec<u32>,
    h: Vec<u32>,
    w: Vec<u32>,
    delta: i32,
}

fn walk(tokens: &[u32], grids: &[(usize, usize, usize)]) -> Result<[Vec<u32>; 3]> {
    let [mut t, mut h, mut w] = [const { Vec::new() }; 3];
    build_minicpmv(
        tokens, grids, &MARKERS, IMAGE_PAD, VIDEO_PAD, &mut t, &mut h, &mut w,
    )?;
    Ok([t, h, w])
}

#[test]
fn positions_match_the_reference() {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("testdata/minicpmv_canvas.json")).unwrap();
    assert_eq!(cases.len(), 12);
    for c in cases {
        let [t, h, w] = walk(&c.tokens, &c.grids).unwrap();
        assert_eq!(t, c.t, "{}: T", c.name);
        assert_eq!(h, c.h, "{}: H", c.name);
        assert_eq!(w, c.w, "{}: W", c.name);
        let delta =
            minicpmv_rope_delta(&c.tokens, &c.grids, &MARKERS, IMAGE_PAD, VIDEO_PAD).unwrap();
        assert_eq!(delta, c.delta, "{}: delta", c.name);
    }
}

/// The layouts of huggingface/transformers#52100: a newline after a frame is
/// text, not part of the canvas.
#[test]
fn a_newline_after_a_frame_is_text() {
    let (s, e, n) = (MARKERS.image_start, MARKERS.image_end, MARKERS.newline);
    let (i, v) = (IMAGE_PAD, VIDEO_PAD);
    let image = [1, s, i, i, i, i, e, n, 2, 3];
    assert_eq!(
        walk(&image, &[(1, 2, 2)]).unwrap(),
        [
            vec![0, 1, 1, 1, 1, 1, 1, 4, 5, 6],
            vec![0, 0, 1, 1, 2, 2, 3, 4, 5, 6],
            vec![0, 0, 1, 2, 1, 2, 3, 4, 5, 6],
        ]
    );
    let clip = [1, s, v, v, v, v, e, n, s, v, v, v, v, e, 2];
    assert_eq!(
        walk(&clip, &[(1, 2, 2), (1, 2, 2)]).unwrap(),
        [
            vec![0, 1, 1, 1, 1, 1, 1, 4, 6, 6, 6, 6, 6, 6, 9],
            vec![0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 6, 7, 7, 8, 9],
            vec![0, 0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 6, 7, 8, 9],
        ]
    );
}

#[test]
fn text_only_is_linear() {
    let [t, h, w] = walk(&[5, 6, 7], &[]).unwrap();
    assert_eq!((t, h, w), (vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]));
}

#[test]
fn a_prompt_that_disagrees_with_its_grids_is_refused() {
    let prompt = [1, 78, 56, 56, 79];
    assert!(walk(&prompt, &[(1, 1, 2)]).is_ok());
    // Wrong run length, missing grid, spare grid, no marker, leading pad.
    assert!(walk(&prompt, &[(1, 2, 2)]).is_err());
    assert!(walk(&prompt, &[]).is_err());
    assert!(walk(&prompt, &[(1, 1, 2), (1, 1, 1)]).is_err());
    assert!(walk(&[1, 56, 56], &[(1, 1, 2)]).is_err());
    assert!(walk(&[56, 56, 79], &[(1, 1, 2)]).is_err());
    // A slice before any image.
    assert!(walk(&[88, 56, 89], &[(1, 1, 1)]).is_err());
}
