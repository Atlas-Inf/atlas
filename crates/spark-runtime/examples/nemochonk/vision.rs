// SPDX-License-Identifier: AGPL-3.0-only
//! Lazy Pixtral tower for the Nano checkpoint. Reuse the Qwen ViT kernels and
//! Atlas GEMMs. One image per attention matrix, one head of scratch at a time.
use super::*;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use spark_runtime::cublaslt::{
    bf16_gemm_act_weight_t as gemm, bf16_gemm_act_weight_t_f32out as scores,
};
use std::{collections::HashMap, fs::File, path::PathBuf};

const MAX_IMAGES: usize = 4;
const SIDE: usize = 110;
const FEATURES: usize = MAX_IMAGES * SIDE * SIDE / 4;
const VIT: &str = "vision_encoder";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Image {
    rows: usize,
    cols: usize,
    // BF16 in little-endian hex, [patch_y, patch_x, channel, dy, dx].
    patches: String,
}

fn locations(ids: &[u32], images: &[Image]) -> Result<Vec<i32>> {
    ensure!(
        (1..=MAX_IMAGES).contains(&images.len()),
        "expected 1..4 images"
    );
    let mut map = vec![-1; ids.len()];
    let mut it = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| matches!(**id, 10 | 12 | 13));
    let mut next = 0;
    for image in images {
        for d in [image.rows, image.cols] {
            ensure!((2..=SIDE).contains(&d) && d % 2 == 0, "invalid patch grid");
        }
        ensure!(
            image.patches.len() == image.rows * image.cols * 588 * 4,
            "bad patch length"
        );
        let mut at = None;
        for y in 0..image.rows / 2 {
            for x in 0..=image.cols / 2 {
                let (pos, &id) = it.next().context("missing image token")?;
                let expected = if x < image.cols / 2 {
                    10
                } else if y + 1 == image.rows / 2 {
                    13
                } else {
                    12
                };
                ensure!(
                    id == expected && at.is_none_or(|i| i == pos),
                    "image layout mismatch"
                );
                at = Some(pos + 1);
                if id == 10 {
                    map[pos] = next;
                    next += 1;
                }
            }
        }
    }
    ensure!(it.next().is_none(), "unmatched image tokens");
    Ok(map)
}

struct Allocation<'g>(&'g dyn GpuBackend, P);
impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        let _ = self.0.free(self.1);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub first: usize,
    pub end: usize,
    features: P,
    map: P,
}
impl Placement {
    pub fn insert(self, g: &dyn GpuBackend, pos: usize, m: u32, res: P) -> Result<()> {
        launch(
            g,
            VIT,
            "pixtral_insert",
            [m, 1, 1],
            256,
            &[self.features, self.map, res],
            &[pos as u32],
        )
    }
}

pub(super) struct Tower<'g> {
    path: PathBuf,
    weights: HashMap<String, P>,
    storage: Option<Allocation<'g>>,
}
impl<'g> Tower<'g> {
    pub fn new(root: &Path) -> Self {
        Self {
            path: root.join("consolidated-00003-of-00004.safetensors"),
            weights: HashMap::new(),
            storage: None,
        }
    }

    fn load(&mut self, g: &'g dyn GpuBackend) -> Result<P> {
        if let Some(buf) = &self.storage {
            return Ok(buf.1);
        }
        let file = File::open(&self.path)?;
        // SAFETY: the owner keeps the checkpoint immutable throughout inference.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let shard = SafeTensors::deserialize(&mmap)?;
        let mut keys = Vec::new();
        let mut expect = |name: &str, dims: &[usize]| -> Result<()> {
            let key = format!("{name}.weight");
            let t = shard.tensor(&key)?;
            ensure!(
                t.dtype() == Dtype::BF16 && t.shape() == dims,
                "invalid {key}"
            );
            keys.push((name.to_owned(), t));
            Ok(())
        };
        expect("vision_encoder.patch_conv", &[2048, 3, 14, 14])?;
        expect("vision_encoder.ln_pre", &[2048])?;
        for i in 0..30 {
            let layer = format!("vision_encoder.transformer.layers.{i}");
            for norm in ["attention_norm", "ffn_norm"] {
                expect(&format!("{layer}.{norm}"), &[2048])?;
            }
            for p in ["wq", "wk", "wv", "wo"] {
                expect(&format!("{layer}.attention.{p}"), &[2048, 2048])?;
            }
            for (p, dims) in [
                ("w1", [6144, 2048]),
                ("w3", [6144, 2048]),
                ("w2", [2048, 6144]),
            ] {
                expect(&format!("{layer}.feed_forward.{p}"), &dims)?;
            }
        }
        expect("pre_mm_projector_norm", &[2048])?;
        expect("patch_merger.merging_layer", &[2048, 8192])?;
        expect("vision_language_adapter.w_in", &[3072, 2048])?;
        expect("vision_language_adapter.w_out", &[3072, 3072])?;
        let mut offset = FEATURES * 6144 + 4 * 1048576;
        let bytes = keys.iter().map(|(_, t)| t.data().len()).sum::<usize>() + offset;
        let buf = Allocation(g, g.alloc(bytes)?);
        let mut weights = HashMap::new();
        for (name, t) in keys {
            let dst = buf.1.offset(offset);
            g.copy_h2d(t.data(), dst)?;
            weights.insert(name, dst);
            offset += t.data().len();
        }
        let base = buf.1;
        self.weights = weights;
        self.storage = Some(buf);
        Ok(base)
    }

    pub fn prepare(
        &mut self,
        g: &'g dyn GpuBackend,
        images: &[Image],
        ids: &[u32],
    ) -> Result<Placement> {
        let map = locations(ids, images)?;
        let first = map
            .iter()
            .position(|&x| x >= 0)
            .context("no image positions")?;
        let end = map.iter().rposition(|&x| x >= 0).unwrap() + 1;
        let features = self.load(g)?;
        let loc = features.offset(FEATURES * 6144);
        g.copy_h2d(
            &map.into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
            loc,
        )?;
        let mut dst = features;
        for image in images {
            self.encode(g, image, dst)?;
            dst = dst.offset(image.cols * image.rows / 4 * 6144);
        }
        Ok(Placement {
            first,
            end,
            features,
            map: loc,
        })
    }

    fn encode(&self, g: &dyn GpuBackend, image: &Image, dst: P) -> Result<()> {
        let rows = image.rows * image.cols;
        let m = rows as u32;
        let w = image.cols as u32;
        let n = m * 2048;
        let pitch = rows * 2048 * 2;
        // Slots 0..8: residual, norm, three projections, rotated Q/K,
        // transposed V and the packed attention output. Reuse 2..7 for FFN.
        let scratch = Allocation(g, g.alloc(9 * pitch + 6 * rows * rows)?);
        let slot = |i: usize| scratch.1.offset(i * pitch);
        let wt = |key: &str| self.weights[key];
        let stream = g.default_stream();
        let mm = |x: P, weight: P, y: P, n, k| gemm(x.0, weight.0, y.0, m, n, k, stream);
        let norm = |x: P, key: &str, y: P| {
            launch(
                g,
                "rms_norm_vanilla",
                "rms_norm_vanilla",
                [m, 1, 1],
                1024,
                &[x, wt(key), y],
                &[2048, 1e-5f32.to_bits()],
            )
        };
        let op = |name: &str, blocks, ptrs: &[P], dims: &[u32]| {
            launch(g, VIT, name, [blocks, 1, 1], 256, ptrs, dims)
        };
        let digit = |b: u8| -> Result<u8> {
            match b {
                b'0'..=b'9' => Ok(b - b'0'),
                b'a'..=b'f' => Ok(b - b'a' + 10),
                _ => bail!("invalid patch data"),
            }
        };
        let patches = image
            .patches
            .as_bytes()
            .chunks_exact(2)
            .map(|b| Ok(digit(b[0])? * 16 + digit(b[1])?))
            .collect::<Result<Vec<u8>>>()?;
        ensure!(
            patches
                .chunks_exact(2)
                .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80),
            "non-finite patch"
        );
        g.copy_h2d(&patches, slot(0))?;
        mm(slot(0), wt("vision_encoder.patch_conv"), slot(1), 2048, 588)?;
        norm(slot(1), "vision_encoder.ln_pre", slot(0))?;
        let logits = slot(9);
        let probs = logits.offset(rows * rows * 4);
        for i in 0..30 {
            let layer = format!("vision_encoder.transformer.layers.{i}");
            let weight = |name: &str| wt(&format!("{layer}.{name}"));
            norm(slot(0), &format!("{layer}.attention_norm"), slot(1))?;
            for (j, p) in ["attention.wq", "attention.wk", "attention.wv"]
                .iter()
                .enumerate()
            {
                mm(slot(1), weight(p), slot(2 + j), 2048, 2048)?;
            }
            launch(
                g,
                VIT,
                "pixtral_split",
                [m, 16, 1],
                64,
                &[slot(2), slot(3), slot(4), slot(5), slot(6), slot(7)],
                &[m, w],
            )?;
            for h in 0..16 {
                let head = |idx| slot(idx).offset(h * rows * 256).0;
                scores(head(5), head(6), logits.0, m, m, 128, stream)?;
                op("vit_softmax_rows", m, &[logits, probs], &[m, 128])?;
                gemm(probs.0, head(7), slot(2).0, m, 128, m, stream)?;
                op(
                    "vit_scatter_head",
                    (m * 128).div_ceil(256),
                    &[slot(2), slot(8).offset(h * 256)],
                    &[m, 128, 2048],
                )?;
            }
            mm(slot(8), weight("attention.wo"), slot(1), 2048, 2048)?;
            op("vision_add_inplace", n / 256, &[slot(0), slot(1)], &[n])?;
            norm(slot(0), &format!("{layer}.ffn_norm"), slot(1))?;
            mm(slot(1), weight("feed_forward.w1"), slot(2), 6144, 2048)?;
            mm(slot(1), weight("feed_forward.w3"), slot(5), 6144, 2048)?;
            op("pixtral_gate", 3 * n / 256, &[slot(2), slot(5)], &[])?;
            mm(slot(5), weight("feed_forward.w2"), slot(1), 2048, 6144)?;
            op("vision_add_inplace", n / 256, &[slot(0), slot(1)], &[n])?;
        }
        norm(slot(0), "pre_mm_projector_norm", slot(1))?;
        op("pixtral_merge", m / 4, &[slot(1), slot(2)], &[w])?;
        gemm(
            slot(2).0,
            wt("patch_merger.merging_layer").0,
            slot(1).0,
            m / 4,
            2048,
            8192,
            stream,
        )?;
        gemm(
            slot(1).0,
            wt("vision_language_adapter.w_in").0,
            slot(2).0,
            m / 4,
            3072,
            2048,
            stream,
        )?;
        op("vision_gelu", m * 3, &[slot(2)], &[m * 768])?;
        gemm(
            slot(2).0,
            wt("vision_language_adapter.w_out").0,
            dst.0,
            m / 4,
            3072,
            3072,
            stream,
        )?;
        g.synchronize(stream)
    }
}

#[test]
fn validates_patch_geometry_and_separators() {
    let mut imgs = [Image {
        rows: 4,
        cols: 2,
        patches: "0000".repeat(8 * 588),
    }];
    assert_eq!(
        locations(&[1, 10, 12, 10, 13, 5], &imgs).unwrap(),
        [-1, 0, -1, 1, -1, -1]
    );
    for bad in [
        &[10, 13, 10, 13][..],
        &[10, 12, 7, 10, 13],
        &[10, 12, 10],
        &[10, 12, 10, 13, 10],
    ] {
        assert!(locations(bad, &imgs).is_err());
    }
    imgs[0].cols = usize::MAX;
    assert!(locations(&[10], &imgs).is_err());
}

#[test]
#[ignore = "requires idle SM121"]
fn device_patch_merge_and_placement() -> Result<()> {
    use super::tests::{bf, put};
    use half::bf16;
    let g = backend()?;
    // A rectangular grid exposes any swap of dy, dx or the channel axis.
    let src: Vec<_> = (0..8 * 2048)
        .map(|i| (i / 2048 * 16 + i % 13) as f32)
        .collect();
    let x = bf(&g, &src)?;
    let y = g.alloc(src.len() * 2)?;
    launch(&g, VIT, "pixtral_merge", [2, 1, 1], 256, &[x, y], &[4])?;
    let mut data = vec![0; src.len() * 2];
    g.copy_d2h(y, &mut data)?;
    let read = |d: &[u8], i: usize| bf16::from_le_bytes([d[2 * i], d[2 * i + 1]]).to_f32();
    for i in 0..src.len() {
        let patch = (i / 8192) * 2 + (i % 4) / 2 * 4 + i % 2;
        assert_eq!(read(&data, i), src[patch * 2048 + i % 8192 / 4]);
    }
    let map = put(
        &g,
        &[-1i32, 1, -1, 0, -1]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let placement = Placement {
        features: x,
        map,
        first: 1,
        end: 4,
    };
    let out = g.alloc(3 * 3 * 6144)?;
    g.memset(out, 0, 3 * 3 * 6144)?;
    placement.insert(&g, 1, 3, out)?;
    data.resize(3 * 3 * 6144, 0);
    g.copy_d2h(out, &mut data)?;
    for i in 0..3 * 3 * 3072 {
        let want = match i / 9216 {
            0 => src[3072 + i % 3072],
            1 => 0.,
            _ => src[i % 3072],
        };
        assert_eq!(read(&data, i), want);
    }
    Ok(())
}
