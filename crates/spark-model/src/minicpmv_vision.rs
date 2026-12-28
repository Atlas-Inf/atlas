// SPDX-License-Identifier: AGPL-3.0-only

//! MiniCPM-V 4.7's vision tower (`model.vision_tower.*`, `model.merger.*`;
//! transformers `MiniCPMV4_7VisionModel` + `MiniCPMV4_7Merger`, `16x`): one
//! image token per 56x56 pixel tile of a crop.
//!
//! ```text
//! patches [n, 3*14*14] -> Linear + learned position (nearest cell of the
//!   70x70 table)
//! 7 x  { x += out(attn(LN(x)));  x += fc2(gelu_tanh(fc1(LN(x)))) }
//! window merger: tokens regrouped into 2x2 windows
//!   x += out(attn within each window(LN(x)))
//!   -> mean(window) + linear_2(gelu_tanh(linear_1(LN(window concat))))
//! 20 x the same layer over the n/4 merged tokens
//! post LN -> 2x2 concat [4*1152] -> LN -> linear_1 -> gelu_erf -> linear_2
//! ```
//!
//! Every crop is encoded on its own: attention never crosses crops.

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::weights::WeightStore;

use crate::vision_preprocess::MINICPMV_MAX_CROP_PATCHES;

/// Image tokens `buf_out` holds: what one prefill chunk may need. A crop is
/// about 64 tokens and a fully sliced image about 640.
const OUT_ROWS: usize = 16_384;

/// Side of each of the two merges.
const MERGE: usize = 2;
const MERGE2: usize = MERGE * MERGE;

/// The input widths `dense_gemm_bf16_pipelined` reads whole: gfx1151's port
/// loads eight columns at a time and drops a shorter tail, and a patch has
/// 3*14*14 = 588 values. Patch rows and weights are zero-padded to this.
const GEMM_K_ALIGN: usize = 8;

/// A tensor pair: weight and bias.
type Pair = (DevicePtr, DevicePtr);

struct Attention {
    norm: Pair,
    /// Q, K and V rows stacked as the kernels' `[3 * hidden, hidden]`.
    qkv: Pair,
    out: Pair,
}

struct Block {
    attn: Attention,
    norm2: Pair,
    fc1: Pair,
    fc2: Pair,
}

/// LayerNorm, then two linears around a GELU, over a 2x2 concatenation.
struct Projector {
    norm: Pair,
    linear_1: Pair,
    linear_2: Pair,
    inter: usize,
}

struct Kernels {
    norm: KernelHandle,
    gemm: KernelHandle,
    add_bias: KernelHandle,
    add: KernelHandle,
    gelu: KernelHandle,
    gelu_erf: KernelHandle,
    deinterleave: KernelHandle,
    attention: KernelHandle,
    concat: KernelHandle,
    window_attention: KernelHandle,
    window_mean: KernelHandle,
}

pub struct MiniCpmVisionTower {
    /// Patch projection, `[hidden, patch_stride]`.
    patch: Pair,
    /// The learned `[side*side, hidden]` position table, BF16 on the host.
    positions: Vec<u8>,
    side: usize,
    blocks: Vec<Block>,
    insert_layer: usize,
    window_attn: Attention,
    window_proj: Projector,
    post_norm: Pair,
    merger: Projector,
    k: Kernels,
    buf_pixels: DevicePtr,
    buf_pos: DevicePtr,
    buf_x: DevicePtr,
    buf_y: DevicePtr,
    buf_window: DevicePtr,
    buf_mlp: DevicePtr,
    buf_qkv: DevicePtr,
    buf_q: DevicePtr,
    buf_k: DevicePtr,
    /// The identity rotation: this tower has no RoPE.
    buf_cos: DevicePtr,
    buf_sin: DevicePtr,
    /// `[OUT_ROWS, out_hidden]` BF16: the packed image tokens, the splice source.
    pub buf_out: DevicePtr,
    pub out_hidden_size: usize,
    hidden: usize,
    heads: usize,
    inter: usize,
    patch_dim: usize,
    /// `patch_dim` rounded up to [`GEMM_K_ALIGN`].
    patch_stride: usize,
    eps: f32,
}

/// Shape-checked access to the checkpoint's BF16 tensors.
struct Loader<'a> {
    store: &'a WeightStore,
    gpu: &'a dyn GpuBackend,
}

impl Loader<'_> {
    fn dev(&self, name: &str, shape: &[usize]) -> Result<DevicePtr> {
        let t = self.store.get(name)?;
        ensure!(
            t.shape == shape && t.dtype == spark_runtime::weights::WeightDtype::BF16,
            "{name} is {:?} {:?}, expected BF16 {shape:?}",
            t.dtype,
            t.shape
        );
        Ok(t.ptr)
    }

    fn host(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let ptr = self.dev(name, shape)?;
        let mut bytes = vec![0u8; shape.iter().product::<usize>() * 2];
        self.gpu.copy_d2h(ptr, &mut bytes)?;
        Ok(bytes)
    }

    fn norm(&self, name: &str, n: usize) -> Result<Pair> {
        Ok((
            self.dev(&format!("{name}.weight"), &[n])?,
            self.dev(&format!("{name}.bias"), &[n])?,
        ))
    }

    fn linear(&self, name: &str, n: usize, k: usize) -> Result<Pair> {
        Ok((
            self.dev(&format!("{name}.weight"), &[n, k])?,
            self.dev(&format!("{name}.bias"), &[n])?,
        ))
    }

    /// `norm` and `self_attn` of one layer, Q/K/V stacked into one tensor.
    fn attention(&self, layer: &str, hidden: usize) -> Result<Attention> {
        let (mut weight, mut bias) = (Vec::new(), Vec::new());
        for part in ["q_proj", "k_proj", "v_proj"] {
            let name = format!("{layer}.self_attn.{part}");
            weight.extend(self.host(&format!("{name}.weight"), &[hidden, hidden])?);
            bias.extend(self.host(&format!("{name}.bias"), &[hidden])?);
        }
        let attn = Attention {
            norm: self.norm(&format!("{layer}.layer_norm1"), hidden)?,
            qkv: (upload(self.gpu, &weight)?, upload(self.gpu, &bias)?),
            out: self.linear(&format!("{layer}.self_attn.out_proj"), hidden, hidden)?,
        };
        // The stacked copy replaces these.
        for part in ["q_proj", "k_proj", "v_proj"] {
            for kind in ["weight", "bias"] {
                self.store
                    .reclaim(self.gpu, &format!("{layer}.self_attn.{part}.{kind}"))?;
            }
        }
        Ok(attn)
    }

    fn projector(&self, name: &str, input: usize, output: usize) -> Result<Projector> {
        let shape = &self.store.get(&format!("{name}.linear_1.weight"))?.shape;
        let inter = *shape.first().context("linear_1 has no shape")?;
        Ok(Projector {
            norm: self.norm(&format!("{name}.pre_norm"), input)?,
            linear_1: self.linear(&format!("{name}.linear_1"), inter, input)?,
            linear_2: self.linear(&format!("{name}.linear_2"), output, inter)?,
            inter,
        })
    }
}

/// `bytes`, rows of `row` bytes, with every row zero-padded to `stride`.
fn pad_rows(bytes: &[u8], row: usize, stride: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / row * stride);
    for r in bytes.chunks_exact(row) {
        out.extend_from_slice(r);
        out.resize(out.len() + stride - row, 0);
    }
    out
}

fn upload(gpu: &dyn GpuBackend, bytes: &[u8]) -> Result<DevicePtr> {
    let ptr = gpu.alloc(bytes.len())?;
    gpu.copy_h2d(bytes, ptr)?;
    Ok(ptr)
}

impl MiniCpmVisionTower {
    pub fn new(store: &WeightStore, config: &ModelConfig, gpu: &dyn GpuBackend) -> Result<Self> {
        let v = config.vision.as_ref().context("no vision config")?;
        let family = v.minicpmv.context("not a MiniCPM-V vision config")?;
        let (hidden, heads, inter) = (v.hidden_size, v.num_heads, v.intermediate_size);
        // `vit_flash_attention_d72` and the wide `vision_layer_norm_to`.
        ensure!(
            hidden == heads * 72 && hidden >= 1024 && hidden.is_multiple_of(32),
            "MiniCPM-V vision kernels need 72-wide heads, got {hidden}/{heads}"
        );
        let patch_dim = v.in_channels * v.patch_size * v.patch_size;
        let patch_stride = patch_dim.next_multiple_of(GEMM_K_ALIGN);
        let side = family.position_side;
        let load = Loader { store, gpu };
        let tower = "model.vision_tower";
        let blocks = (0..v.depth)
            .map(|i| -> Result<Block> {
                let layer = format!("{tower}.encoder.layers.{i}");
                Ok(Block {
                    attn: load.attention(&layer, hidden)?,
                    norm2: load.norm(&format!("{layer}.layer_norm2"), hidden)?,
                    fc1: load.linear(&format!("{layer}.mlp.fc1"), inter, hidden)?,
                    fc2: load.linear(&format!("{layer}.mlp.fc2"), hidden, inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let window = format!("{tower}.vit_merger");
        let window_proj = load.projector(&window, MERGE2 * hidden, hidden)?;
        let merger = load.projector("model.merger.mlp.0", MERGE2 * hidden, config.hidden_size)?;

        let p_max = MINICPMV_MAX_CROP_PATCHES;
        // Values each MLP output needs, per patch of the crop.
        let mlp_width = inter
            .max(window_proj.inter.div_ceil(MERGE2))
            .max(merger.inter.div_ceil(MERGE2 * MERGE2));
        let head_dim = hidden / heads;
        let rotation = |value: f32| -> Result<DevicePtr> {
            let bits = half::bf16::from_f32(value).to_le_bytes();
            upload(gpu, &bits.repeat(p_max * head_dim))
        };
        let ve = "vision_encoder";
        let own = "minicpmv_vision";
        let rows = |width: usize| gpu.alloc(p_max * width * 2);
        let embeddings = format!("{tower}.embeddings");
        Ok(Self {
            patch: (
                upload(
                    gpu,
                    &pad_rows(
                        &load.host(
                            &format!("{embeddings}.patch_embedding.weight"),
                            &[hidden, v.in_channels, v.patch_size, v.patch_size],
                        )?,
                        patch_dim * 2,
                        patch_stride * 2,
                    ),
                )?,
                load.dev(&format!("{embeddings}.patch_embedding.bias"), &[hidden])?,
            ),
            positions: load.host(
                &format!("{embeddings}.position_embedding.weight"),
                &[side * side, hidden],
            )?,
            side,
            blocks,
            insert_layer: family.insert_layer,
            window_attn: load.attention(&window, hidden)?,
            window_proj,
            post_norm: load.norm(&format!("{tower}.post_layernorm"), hidden)?,
            merger,
            k: Kernels {
                norm: gpu.kernel(ve, "vision_layer_norm_to")?,
                gemm: gpu.kernel("gemm", "dense_gemm_bf16_pipelined")?,
                add_bias: gpu.kernel(ve, "vision_add_bias")?,
                add: gpu.kernel(ve, "vision_add_inplace")?,
                gelu: gpu.kernel(ve, "vision_gelu")?,
                gelu_erf: gpu.kernel(own, "minicpmv_gelu_erf")?,
                deinterleave: gpu.kernel(ve, "vit_rope_deinterleave")?,
                attention: gpu.kernel(ve, "vit_flash_attention_d72")?,
                concat: gpu.kernel(ve, "vision_spatial_merge")?,
                window_attention: gpu.kernel(own, "minicpmv_window_attention")?,
                window_mean: gpu.kernel(own, "minicpmv_window_mean")?,
            },
            buf_pixels: rows(patch_stride)?,
            buf_pos: rows(hidden)?,
            buf_x: rows(hidden)?,
            buf_y: rows(hidden)?,
            buf_window: rows(hidden)?,
            buf_mlp: rows(mlp_width)?,
            buf_qkv: rows(3 * hidden)?,
            buf_q: rows(hidden)?,
            buf_k: rows(hidden)?,
            buf_cos: rotation(1.0)?,
            buf_sin: rotation(0.0)?,
            buf_out: gpu.alloc(OUT_ROWS * config.hidden_size * 2)?,
            out_hidden_size: config.hidden_size,
            hidden,
            heads,
            inter,
            patch_dim,
            patch_stride,
            eps: v.rms_norm_eps as f32,
        })
    }

    /// Image tokens `buf_out` holds.
    pub fn output_rows(&self) -> usize {
        OUT_ROWS
    }

    /// Encode every `(pixels, grid_h, grid_w)` crop into `buf_out`, packed in
    /// order; per crop `(rows, cols, tokens)`.
    pub fn forward_batched(
        &self,
        crops: &[(&[f32], usize, usize)],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<Vec<(usize, usize, usize)>> {
        let side = MERGE * MERGE;
        let mut out = Vec::with_capacity(crops.len());
        let mut row = 0;
        for &(pixels, gh, gw) in crops {
            let tokens = (gh / side) * (gw / side);
            ensure!(
                row + tokens <= OUT_ROWS,
                "the images of one prefill chunk need more than the tower's {OUT_ROWS} tokens"
            );
            self.encode(gpu, pixels, (gh, gw), row, stream)?;
            out.push((gh / side, gw / side, tokens));
            row += tokens;
        }
        Ok(out)
    }
}

#[path = "minicpmv_vision/encode.rs"]
mod encode;
