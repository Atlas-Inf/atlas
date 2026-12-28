// SPDX-License-Identifier: AGPL-3.0-only

//! Forward pass of one image through DeepSeek-V4.1's ViT + 3×3 Aligner +
//! delimiter assembly (`image_start`, `image_newline`, `image_end`).

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{Block, DeepseekV41VisionTower, EncoderState, VIS_THREADS};

fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        let bits = half::bf16::from_f32(x).to_bits();
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Exact port of `get_vision_cos_sin` in `inference/vision.py`:
/// `[n_h * n_w, head_dim / 2]` FP32 (first quarter = row angles, second quarter = col angles).
fn vision_cos_sin(n_h: usize, n_w: usize, head_dim: usize, theta: f64) -> (Vec<u8>, Vec<u8>) {
    let rope_dim = head_dim / 2;
    let quarter = rope_dim / 2;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| (1.0 / theta.powf((2 * i) as f64 / rope_dim as f64)) as f32)
        .collect();
    let total = n_h * n_w * rope_dim * 4;
    let mut cos = Vec::with_capacity(total);
    let mut sin = Vec::with_capacity(total);
    for r in 0..n_h {
        let rf = r as f32;
        for c in 0..n_w {
            let cf = c as f32;
            for &f in &inv_freq {
                let a = rf * f;
                cos.extend_from_slice(&a.cos().to_le_bytes());
                sin.extend_from_slice(&a.sin().to_le_bytes());
            }
            for &f in &inv_freq {
                let a = cf * f;
                cos.extend_from_slice(&a.cos().to_le_bytes());
                sin.extend_from_slice(&a.sin().to_le_bytes());
            }
        }
    }
    (cos, sin)
}

impl DeepseekV41VisionTower {
    pub(super) fn encode(
        &self,
        gpu: &dyn GpuBackend,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
        out_row: usize,
        stream: u64,
    ) -> Result<()> {
        let enc = self
            .enc
            .as_ref()
            .context("deepseek_v41 vision encode called on receive-only worker rank")?;
        let n = grid_h * grid_w;
        ensure!(
            n > 0 && n <= enc.p_max,
            "deepseek_v41 vision grid {grid_h}x{grid_w} ({n} patches) exceeds p_max {}",
            enc.p_max
        );
        ensure!(
            pixels.len() == n * enc.patch_dim,
            "deepseek_v41 vision image has {} floats, expected {}",
            pixels.len(),
            n * enc.patch_dim
        );
        // Drain earlier image kernels before overwriting shared scratch via H2D.
        gpu.synchronize(stream)?;
        gpu.copy_h2d(&f32_to_bf16_bytes(pixels), enc.buf_pixels)?;
        let (cos, sin) = vision_cos_sin(grid_h, grid_w, enc.head_dim, enc.rope_theta);
        gpu.copy_h2d(&cos, enc.buf_cos)?;
        gpu.copy_h2d(&sin, enc.buf_sin)?;

        // 1. Patch projection: [n, patch_dim] -> [n, hidden]
        Self::linear(
            enc,
            gpu,
            enc.buf_pixels,
            enc.patch_proj,
            enc.buf_x,
            [n, enc.hidden, enc.patch_dim],
            stream,
        )?;

        // 2. 32 ViT blocks (pre-RMSNorm, 2D RoPE bidirectional FlashAttention, SwiGLU)
        for block in &enc.blocks {
            Self::run_block(enc, gpu, block, n, stream)?;
        }

        // 3. Final ViT RMSNorm
        Self::rmsnorm(enc, gpu, enc.buf_x, enc.final_norm, enc.buf_norm, n, stream)?;

        // 4. 3x3 padded F.unfold -> buf_mlp_up [n_llm, aligner_in]
        let r = enc.downsample;
        let n_llm_h = grid_h.div_ceil(r);
        let n_llm_w = grid_w.div_ceil(r);
        let n_llm = n_llm_h * n_llm_w;
        let aligner_in = enc.hidden * r * r;
        let unfold_total = (n_llm * aligner_in) as u32;
        KernelLaunch::new(gpu, enc.k.unfold)
            .grid([div_ceil(unfold_total, VIS_THREADS), 1, 1])
            .block([VIS_THREADS, 1, 1])
            .arg_ptr(enc.buf_norm)
            .arg_ptr(enc.buf_mlp_up)
            .arg_u32(grid_h as u32)
            .arg_u32(grid_w as u32)
            .arg_u32(enc.hidden as u32)
            .arg_u32(r as u32)
            .launch(stream)?;

        // 5. Aligner MLP: w1 -> GELU(erf) -> w2
        Self::linear(
            enc,
            gpu,
            enc.buf_mlp_up,
            enc.aligner_w1,
            enc.buf_mlp_act,
            [n_llm, self.out_hidden_size, aligner_in],
            stream,
        )?;
        let h1_elems = (n_llm * self.out_hidden_size) as u32;
        KernelLaunch::new(gpu, enc.k.gelu)
            .grid([div_ceil(h1_elems, VIS_THREADS), 1, 1])
            .block([VIS_THREADS, 1, 1])
            .arg_ptr(enc.buf_mlp_act)
            .arg_u32(h1_elems)
            .launch(stream)?;
        Self::linear(
            enc,
            gpu,
            enc.buf_mlp_act,
            enc.aligner_w2,
            enc.buf_mlp_up,
            [n_llm, self.out_hidden_size, self.out_hidden_size],
            stream,
        )?;

        // 6. Assemble [image_start] + ([row] + [image_newline]) * n_llm_h + [image_end]
        let total_tokens = n_llm_h * (n_llm_w + 1) + 2;
        let dst = self.buf_out.offset(out_row * self.out_hidden_size * 2);
        KernelLaunch::new(gpu, enc.k.assemble)
            .grid([
                div_ceil(self.out_hidden_size as u32, VIS_THREADS),
                total_tokens as u32,
                1,
            ])
            .block([VIS_THREADS, 1, 1])
            .arg_ptr(enc.buf_mlp_up)
            .arg_ptr(enc.image_start)
            .arg_ptr(enc.image_newline)
            .arg_ptr(enc.image_end)
            .arg_ptr(dst)
            .arg_u32(n_llm_h as u32)
            .arg_u32(n_llm_w as u32)
            .arg_u32(self.out_hidden_size as u32)
            .launch(stream)
    }

    fn run_block(
        enc: &EncoderState,
        gpu: &dyn GpuBackend,
        b: &Block,
        seq: usize,
        stream: u64,
    ) -> Result<()> {
        let hid = enc.hidden;
        // Attention sublayer
        Self::rmsnorm(enc, gpu, enc.buf_x, b.norm1, enc.buf_norm, seq, stream)?;
        Self::linear(
            enc,
            gpu,
            enc.buf_norm,
            b.wqkv,
            enc.buf_qkv,
            [seq, 3 * hid, hid],
            stream,
        )?;
        let half = (enc.head_dim / 2) as u32;
        KernelLaunch::new(gpu, enc.k.rope_split)
            .grid([
                div_ceil(seq as u32 * half, VIS_THREADS),
                enc.heads as u32,
                1,
            ])
            .block([VIS_THREADS, 1, 1])
            .arg_ptr(enc.buf_qkv)
            .arg_ptr(enc.buf_q)
            .arg_ptr(enc.buf_k)
            .arg_ptr(enc.buf_cos)
            .arg_ptr(enc.buf_sin)
            .arg_u32(seq as u32)
            .arg_u32(enc.heads as u32)
            .arg_u32(enc.head_dim as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, enc.k.sdpa_flash)
            .grid([div_ceil(seq as u32, 64), enc.heads as u32, 1])
            .block([128, 1, 1])
            .arg_ptr(enc.buf_q)
            .arg_ptr(enc.buf_k)
            .arg_ptr(enc.buf_qkv)
            .arg_ptr(enc.buf_o)
            .arg_u32(seq as u32)
            .arg_u32(enc.heads as u32)
            .launch(stream)?;
        // Fused wo + bias + residual directly into buf_x (single FP32->BF16 rounding).
        Self::gemm_epi(
            enc,
            gpu,
            enc.buf_o,
            b.wo.0,
            enc.buf_x,
            b.wo.1,
            enc.buf_x,
            [seq, hid, hid],
            stream,
        )?;

        // SwiGLU MLP sublayer (bias-free) with fused residual into buf_x.
        Self::rmsnorm(enc, gpu, enc.buf_x, b.norm2, enc.buf_norm, seq, stream)?;
        Self::gemm(
            enc,
            gpu,
            enc.buf_norm,
            b.mlp_w1,
            enc.buf_mlp_up,
            [seq, 2 * enc.inter, hid],
            stream,
        )?;
        KernelLaunch::new(gpu, enc.k.swiglu)
            .grid([div_ceil((seq * enc.inter) as u32, VIS_THREADS), 1, 1])
            .block([VIS_THREADS, 1, 1])
            .arg_ptr(enc.buf_mlp_up)
            .arg_ptr(enc.buf_mlp_act)
            .arg_u32(seq as u32)
            .arg_u32(enc.inter as u32)
            .launch(stream)?;
        Self::gemm_epi(
            enc,
            gpu,
            enc.buf_mlp_act,
            b.mlp_w2,
            enc.buf_x,
            enc.buf_zero_bias,
            enc.buf_x,
            [seq, hid, enc.inter],
            stream,
        )
    }
}
