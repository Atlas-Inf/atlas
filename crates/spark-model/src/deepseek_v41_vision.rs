// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 Vision Tower (`vision.*`, `aligner.*`, `image_start`,
//! `image_newline`, `image_end`; reference `inference/vision.py` and
//! `inference/model.py`).
//!
//! ```text
//! patches [n, 3*14*14] -> Linear(588 -> 1024, bias)
//! 32 x {
//!   x += wo(SDPA_flash(2D_RoPE(wqkv(RMSNorm(x)))))
//!   x += w2(SwiGLU(w1(RMSNorm(x))))
//! }
//! -> RMSNorm -> pad & 3x3 F.unfold ((c, dr, dc) order) [n_llm, 9216]
//! -> aligner.w1 -> GELU(erf) -> aligner.w2 [n_llm, 5120]
//! -> [image_start] + ([row] + [image_newline]) * n_llm_h + [image_end]
//! ```

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};
use spark_runtime::weights::{WeightDtype, WeightStore};

/// Minimum multi-image capacity for `buf_out` when `max_batch_tokens` is small
/// or unset (e.g. standalone unit tests); production serves size `buf_out` to
/// cover any prefill chunk of up to `config.max_batch_tokens` tokens plus two
/// boundary-straddling max-size images (`required_output_rows`).
const OUT_IMAGES: usize = 8;
const VIS_THREADS: u32 = 256;

struct Block {
    norm1: DevicePtr,
    wqkv: (DevicePtr, DevicePtr),
    wo: (DevicePtr, DevicePtr),
    norm2: DevicePtr,
    mlp_w1: DevicePtr,
    mlp_w2: DevicePtr,
}

struct Kernels {
    gemm_tc: KernelHandle,
    gemm_tc_epi: KernelHandle,
    gemm_scalar: KernelHandle,
    rmsnorm: KernelHandle,
    add_bias: KernelHandle,
    rope_split: KernelHandle,
    sdpa_flash: KernelHandle,
    swiglu: KernelHandle,
    unfold: KernelHandle,
    gelu: KernelHandle,
    assemble: KernelHandle,
}

struct EncoderState {
    patch_proj: (DevicePtr, DevicePtr),
    blocks: Vec<Block>,
    final_norm: DevicePtr,
    aligner_w1: (DevicePtr, DevicePtr),
    aligner_w2: (DevicePtr, DevicePtr),
    image_start: DevicePtr,
    image_newline: DevicePtr,
    image_end: DevicePtr,
    k: Kernels,
    buf_pixels: DevicePtr,
    buf_x: DevicePtr,
    buf_norm: DevicePtr,
    buf_qkv: DevicePtr,
    buf_q: DevicePtr,
    buf_k: DevicePtr,
    buf_o: DevicePtr,
    buf_mlp_up: DevicePtr,
    buf_mlp_act: DevicePtr,
    buf_cos: DevicePtr,
    buf_sin: DevicePtr,
    buf_zero_bias: DevicePtr,
    p_max: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    inter: usize,
    patch_dim: usize,
    downsample: usize,
    rope_theta: f64,
    eps: f32,
}

pub struct DeepseekV41VisionTower {
    enc: Option<EncoderState>,
    /// `[out_rows, out_hidden]` BF16: packed full image spans (including
    /// `image_start` / `image_newline` / `image_end` delimiters).
    pub buf_out: DevicePtr,
    pub out_hidden_size: usize,
    out_rows: usize,
    downsample: usize,
}

impl DeepseekV41VisionTower {
    /// Merged rows `buf_out` must hold so any prefill chunk of up to
    /// `max_batch_tokens` tokens (plus up to two boundary-straddling max-size
    /// images) fits without tripping `vision_limits::worst_chunk_rows`. Keeps
    /// the historical `OUT_IMAGES * max_image_tokens` floor when
    /// `max_batch_tokens` is small or unset (`0`).
    pub fn required_output_rows(max_image_tokens: usize, max_batch_tokens: usize) -> usize {
        let min_rows = OUT_IMAGES.saturating_mul(max_image_tokens);
        if max_batch_tokens == 0 {
            return min_rows;
        }
        min_rows.max(max_batch_tokens.saturating_add(max_image_tokens.saturating_mul(2)))
    }

    pub fn new(store: &WeightStore, config: &ModelConfig, gpu: &dyn GpuBackend) -> Result<Self> {
        let v = config
            .vision
            .as_ref()
            .filter(|v| v.is_deepseek_v41())
            .context("deepseek_v41 vision tower needs deepseek_v41 config.vision")?;
        let dv = v
            .deepseek_v41
            .as_ref()
            .context("deepseek_v41 vision config missing")?;
        let (hidden, heads, inter, downsample) = (
            v.hidden_size,
            v.num_heads,
            v.intermediate_size,
            v.spatial_merge_size,
        );
        let head_dim = hidden / heads;
        ensure!(
            head_dim == 64 && heads * head_dim == hidden,
            "deepseek_v41 vision kernels expect head_dim=64, got {hidden}/{heads}"
        );
        let patch_dim = v.in_channels * v.patch_size * v.patch_size;
        let out_hidden = config.hidden_size;
        let aligner_in = hidden * downsample * downsample;

        let dev = |name: &str, shape: &[usize]| -> Result<DevicePtr> {
            let t = store.get(name)?;
            ensure!(
                t.dtype == WeightDtype::BF16 && t.shape == shape,
                "{name}: {:?} {:?}, expected BF16 {shape:?}",
                t.dtype,
                t.shape
            );
            Ok(t.ptr)
        };
        let pair = |name: &str, n: usize, k: usize| -> Result<(DevicePtr, DevicePtr)> {
            Ok((
                dev(&format!("{name}.weight"), &[n, k])?,
                dev(&format!("{name}.bias"), &[n])?,
            ))
        };

        let patch_proj = pair("vision.patch_embed.proj", hidden, patch_dim)?;
        let mut blocks = Vec::with_capacity(v.depth);
        for i in 0..v.depth {
            let b = format!("vision.blocks.{i}");
            blocks.push(Block {
                norm1: dev(&format!("{b}.norm1.weight"), &[hidden])?,
                wqkv: pair(&format!("{b}.attn.wqkv"), 3 * hidden, hidden)?,
                wo: pair(&format!("{b}.attn.wo"), hidden, hidden)?,
                norm2: dev(&format!("{b}.norm2.weight"), &[hidden])?,
                mlp_w1: dev(&format!("{b}.mlp.w1.weight"), &[2 * inter, hidden])?,
                mlp_w2: dev(&format!("{b}.mlp.w2.weight"), &[hidden, inter])?,
            });
        }
        let final_norm = dev("vision.norm.weight", &[hidden])?;
        let aligner_w1 = pair("aligner.w1", out_hidden, aligner_in)?;
        let aligner_w2 = pair("aligner.w2", out_hidden, out_hidden)?;
        let image_start = dev("image_start", &[out_hidden])?;
        let image_newline = dev("image_newline", &[out_hidden])?;
        let image_end = dev("image_end", &[out_hidden])?;

        let max_image_tokens = dv.max_image_tokens;
        let p_max = max_image_tokens * downsample * downsample;
        let out_rows = Self::required_output_rows(max_image_tokens, config.max_batch_tokens);
        let mlp_up_elems = (p_max * 2 * inter)
            .max(max_image_tokens * aligner_in)
            .max(max_image_tokens * out_hidden);
        let mlp_act_elems = (p_max * inter).max(max_image_tokens * out_hidden);

        let m = "dsv41_vision";
        let k = Kernels {
            gemm_tc: gpu.kernel("gemm", "dense_gemm_bf16_pipelined")?,
            gemm_tc_epi: gpu.kernel("gemm", "dense_gemm_bf16_pipelined_epi")?,
            gemm_scalar: gpu.kernel("gemm", "dense_gemm_bf16")?,
            rmsnorm: gpu.kernel(m, "dsv41_vis_rmsnorm")?,
            add_bias: gpu.kernel(m, "dsv41_vis_add_bias")?,
            rope_split: gpu.kernel(m, "dsv41_vis_rope_split_qkv")?,
            sdpa_flash: gpu.kernel(m, "dsv41_vis_sdpa_flash")?,
            swiglu: gpu.kernel(m, "dsv41_vis_swiglu")?,
            unfold: gpu.kernel(m, "dsv41_vis_unfold_3x3")?,
            gelu: gpu.kernel(m, "dsv41_vis_gelu")?,
            assemble: gpu.kernel(m, "dsv41_vis_assemble_span")?,
        };

        tracing::info!(
            "DeepSeek-V4.1 Vision Tower loaded: {} blocks, hidden={}, heads={}, inter={}, patch={}x{}, downsample={}x{}, max_patches={}, out_rows={}",
            v.depth,
            hidden,
            heads,
            inter,
            v.patch_size,
            v.patch_size,
            downsample,
            downsample,
            p_max,
            out_rows,
        );

        let buf_zero_bias = gpu.alloc(hidden * 2)?;
        gpu.memset(buf_zero_bias, 0, hidden * 2)?;
        Ok(Self {
            enc: Some(EncoderState {
                patch_proj,
                blocks,
                final_norm,
                aligner_w1,
                aligner_w2,
                image_start,
                image_newline,
                image_end,
                k,
                buf_pixels: gpu.alloc(p_max * patch_dim * 2)?,
                buf_x: gpu.alloc(p_max * hidden * 2)?,
                buf_norm: gpu.alloc(p_max * hidden * 2)?,
                buf_qkv: gpu.alloc(p_max * 3 * hidden * 2)?,
                buf_q: gpu.alloc(p_max * hidden * 2)?,
                buf_k: gpu.alloc(p_max * hidden * 2)?,
                buf_o: gpu.alloc(p_max * hidden * 2)?,
                buf_mlp_up: gpu.alloc(mlp_up_elems * 2)?,
                buf_mlp_act: gpu.alloc(mlp_act_elems * 2)?,
                buf_cos: gpu.alloc(p_max * (head_dim / 2) * 4)?,
                buf_sin: gpu.alloc(p_max * (head_dim / 2) * 4)?,
                buf_zero_bias,
                p_max,
                hidden,
                heads,
                head_dim,
                inter,
                patch_dim,
                downsample,
                rope_theta: dv.rope_theta,
                eps: v.rms_norm_eps as f32,
            }),
            buf_out: gpu.alloc(out_rows * out_hidden * 2)?,
            out_hidden_size: out_hidden,
            out_rows,
            downsample,
        })
    }

    /// Receive-only buffer for non-zero EP/TP worker ranks: workers receive
    /// rank-0 encoded embeddings via `EP_CMD_VISION_STATE` and never run the
    /// ViT/Aligner, saving ~1.3 GiB VRAM per worker.
    pub fn new_recv_only(config: &ModelConfig, gpu: &dyn GpuBackend) -> Result<Self> {
        let v = config
            .vision
            .as_ref()
            .filter(|v| v.is_deepseek_v41())
            .context("deepseek_v41 vision tower needs deepseek_v41 config.vision")?;
        let dv = v
            .deepseek_v41
            .as_ref()
            .context("deepseek_v41 vision config missing")?;
        let out_hidden = config.hidden_size;
        let max_image_tokens = dv.max_image_tokens;
        let out_rows = Self::required_output_rows(max_image_tokens, config.max_batch_tokens);
        tracing::info!(
            "DeepSeek-V4.1 Vision Tower (worker receive-only): out_rows={}, out_hidden={} (~{} MiB)",
            out_rows,
            out_hidden,
            (out_rows * out_hidden * 2) >> 20
        );
        Ok(Self {
            enc: None,
            buf_out: gpu.alloc(out_rows * out_hidden * 2)?,
            out_hidden_size: out_hidden,
            out_rows,
            downsample: v.spatial_merge_size,
        })
    }

    /// Maximum total prompt image-span rows `buf_out` holds per encode.
    pub fn output_rows(&self) -> usize {
        self.out_rows
    }

    /// Encode every `(pixels, grid_h, grid_w)` into `buf_out` in order.
    /// Returns `(h', w', merged_p) = (1, tokens, tokens)` per image so
    /// `(t, h', w') == (1, 1, tokens)` and `merged_p == tokens` across prefix
    /// cache keying and multi-rank EP vision transport.
    pub fn forward_batched(
        &self,
        images: &[(&[f32], usize, usize)],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<Vec<(usize, usize, usize)>> {
        let mut out = Vec::with_capacity(images.len());
        let mut row = 0usize;
        for &(pixels, gh, gw) in images {
            let n_llm_h = gh.div_ceil(self.downsample);
            let n_llm_w = gw.div_ceil(self.downsample);
            let tokens = n_llm_h * (n_llm_w + 1) + 2;
            ensure!(
                row + tokens <= self.output_rows(),
                "request's images need {} tokens, exceeding tower capacity {}",
                row + tokens,
                self.output_rows()
            );
            self.encode(gpu, pixels, gh, gw, row, stream)?;
            out.push((1, tokens, tokens));
            row += tokens;
        }
        Ok(out)
    }

    fn gemm(
        enc: &EncoderState,
        gpu: &dyn GpuBackend,
        a: DevicePtr,
        w: DevicePtr,
        c: DevicePtr,
        mnk: [usize; 3],
        stream: u64,
    ) -> Result<()> {
        let [m, n, k] = mnk;
        if k.is_multiple_of(32) && n.is_multiple_of(8) {
            KernelLaunch::new(gpu, enc.k.gemm_tc)
                .grid([div_ceil(n as u32, 128), div_ceil(m as u32, 128), 1])
                .block([256, 1, 1])
                .arg_ptr(a)
                .arg_ptr(w)
                .arg_ptr(c)
                .arg_u32(m as u32)
                .arg_u32(n as u32)
                .arg_u32(k as u32)
                .launch(stream)
        } else {
            KernelLaunch::new(gpu, enc.k.gemm_scalar)
                .grid([div_ceil(n as u32, 16), div_ceil(m as u32, 16), 1])
                .block([16, 16, 1])
                .arg_ptr(a)
                .arg_ptr(w)
                .arg_ptr(c)
                .arg_u32(m as u32)
                .arg_u32(n as u32)
                .arg_u32(k as u32)
                .launch(stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_epi(
        enc: &EncoderState,
        gpu: &dyn GpuBackend,
        a: DevicePtr,
        w: DevicePtr,
        c: DevicePtr,
        bias: DevicePtr,
        resid: DevicePtr,
        mnk: [usize; 3],
        stream: u64,
    ) -> Result<()> {
        let [m, n, k] = mnk;
        if k.is_multiple_of(32) && n.is_multiple_of(8) {
            KernelLaunch::new(gpu, enc.k.gemm_tc_epi)
                .grid([div_ceil(n as u32, 128), div_ceil(m as u32, 128), 1])
                .block([256, 1, 1])
                .arg_ptr(a)
                .arg_ptr(w)
                .arg_ptr(c)
                .arg_ptr(bias)
                .arg_ptr(resid)
                .arg_u32(m as u32)
                .arg_u32(n as u32)
                .arg_u32(k as u32)
                .arg_u32(0)
                .launch(stream)
        } else {
            Self::gemm(enc, gpu, a, w, c, mnk, stream)?;
            if !bias.is_null() {
                KernelLaunch::new(gpu, enc.k.add_bias)
                    .grid([div_ceil((m * n) as u32, VIS_THREADS), 1, 1])
                    .block([VIS_THREADS, 1, 1])
                    .arg_ptr(c)
                    .arg_ptr(bias)
                    .arg_u32(m as u32)
                    .arg_u32(n as u32)
                    .launch(stream)?;
            }
            Ok(())
        }
    }

    fn linear(
        enc: &EncoderState,
        gpu: &dyn GpuBackend,
        a: DevicePtr,
        wb: (DevicePtr, DevicePtr),
        c: DevicePtr,
        mnk: [usize; 3],
        stream: u64,
    ) -> Result<()> {
        Self::gemm_epi(enc, gpu, a, wb.0, c, wb.1, DevicePtr::NULL, mnk, stream)
    }

    fn rmsnorm(
        enc: &EncoderState,
        gpu: &dyn GpuBackend,
        src: DevicePtr,
        w: DevicePtr,
        dst: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, enc.k.rmsnorm)
            .grid([rows as u32, 1, 1])
            .block([VIS_THREADS, 1, 1])
            .arg_ptr(src)
            .arg_ptr(w)
            .arg_ptr(dst)
            .arg_u32(rows as u32)
            .arg_u32(enc.hidden as u32)
            .arg_f32(enc.eps)
            .launch(stream)
    }
}

#[path = "deepseek_v41_vision/encode.rs"]
mod encode;

#[cfg(test)]
#[path = "deepseek_v41_vision/test_gpu.rs"]
mod test_gpu;

#[cfg(test)]
#[path = "deepseek_v41_vision/window_tests.rs"]
mod window_tests;
