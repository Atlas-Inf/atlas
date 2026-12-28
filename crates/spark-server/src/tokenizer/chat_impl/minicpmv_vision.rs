// SPDX-License-Identifier: AGPL-3.0-only

//! MiniCPM-V 4.7 image placeholder expansion for rendered chat prompts.
//!
//! The shipped template writes one bare `<|image_pad|>` per image. The
//! checkpoint's processor replaces the `i`-th with
//!
//! ```text
//! <image_id>i</image_id><image>PADS</image>
//! <slice>PADS</slice><slice>PADS</slice>\n<slice>...     (one line per row)
//! ```
//!
//! (written without a break between the two), and the model's canvas
//! positions are read back off exactly these markers.

use anyhow::{Result, bail, ensure};

use super::super::{ChatTokenizer, MiniCpmVisionPlaceholder};

struct Ids {
    pad: u32,
    image: (u32, u32),
    slice: (u32, u32),
    newline: u32,
}

impl ChatTokenizer {
    pub(crate) fn expand_minicpmv_vision_placeholders(
        &self,
        tokens: Vec<u32>,
        placeholders: &[MiniCpmVisionPlaceholder],
    ) -> Result<Vec<u32>> {
        let single = |text: &str| -> Result<u32> {
            match self.encode(text)?.as_slice() {
                [id] => Ok(*id),
                ids => bail!("MiniCPM-V marker {text:?} is {} tokens, not one", ids.len()),
            }
        };
        let ids = Ids {
            pad: single("<|image_pad|>")?,
            image: (single("<image>")?, single("</image>")?),
            slice: (single("<slice>")?, single("</slice>")?),
            newline: single("\n")?,
        };
        expand(&tokens, placeholders, &ids, |i| {
            self.encode(&format!("<image_id>{i}</image_id>"))
        })
    }
}

fn expand(
    tokens: &[u32],
    placeholders: &[MiniCpmVisionPlaceholder],
    ids: &Ids,
    mut image_id: impl FnMut(usize) -> Result<Vec<u32>>,
) -> Result<Vec<u32>> {
    let rendered = tokens.iter().filter(|&&t| t == ids.pad).count();
    ensure!(
        rendered == placeholders.len(),
        "the rendered prompt has {rendered} image placeholders for {} images",
        placeholders.len()
    );
    let pads: usize = placeholders.iter().map(|p| p.pad_count() + 16).sum();
    let mut out = Vec::with_capacity(tokens.len() + pads);
    let crop = |out: &mut Vec<u32>, (open, close): (u32, u32), pads: usize| {
        out.push(open);
        out.extend(std::iter::repeat_n(ids.pad, pads));
        out.push(close);
    };
    let mut images = placeholders.iter().enumerate();
    for &tok in tokens {
        if tok != ids.pad {
            out.push(tok);
            continue;
        }
        let (i, p) = images.next().expect("counted above");
        out.extend(image_id(i)?);
        crop(&mut out, ids.image, p.overview_pads);
        for (k, &pads) in p.slice_pads.iter().enumerate() {
            if k > 0 && k.is_multiple_of(p.slice_cols) {
                out.push(ids.newline);
            }
            crop(&mut out, ids.slice, pads);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: Ids = Ids {
        pad: 56,
        image: (78, 79),
        slice: (88, 89),
        newline: 198,
    };

    fn run(tokens: &[u32], placeholders: &[MiniCpmVisionPlaceholder]) -> Result<Vec<u32>> {
        expand(tokens, placeholders, &IDS, |i| Ok(vec![90, i as u32, 91]))
    }

    fn image(overview: usize, slices: usize, cols: usize) -> MiniCpmVisionPlaceholder {
        MiniCpmVisionPlaceholder {
            overview_pads: overview,
            slice_pads: vec![1; slices],
            slice_cols: cols,
        }
    }

    #[test]
    fn each_image_gets_its_id_overview_and_rows_of_slices() {
        let got = run(&[1, 56, 2, 56, 3], &[image(2, 0, 0), image(1, 4, 2)]).unwrap();
        assert_eq!(
            got,
            [
                1, 90, 0, 91, 78, 56, 56, 79, 2, // image 0, no slices
                90, 1, 91, 78, 56, 79, // image 1's overview
                88, 56, 89, 88, 56, 89, 198, 88, 56, 89, 88, 56, 89, // 2x2 slices
                3
            ]
        );
    }

    #[test]
    fn a_placeholder_count_that_disagrees_is_refused() {
        assert!(run(&[1, 56], &[]).is_err());
        assert!(run(&[1], &[image(1, 0, 0)]).is_err());
    }
}
