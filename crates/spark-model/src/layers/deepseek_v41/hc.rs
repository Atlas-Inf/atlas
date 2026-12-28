// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 Hyper-Connections (`dsv41_hc.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

/// The `pre` layer 0's attention is collapsed with: the first copy alone.
pub const IDENTITY_PRE: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// A block is this many values of a token, in all its copies.
const THREADS: u32 = 256;
/// `dsv41_hc_site_finish` runs a token on one block this wide.
const FINISH_THREADS: u32 = 256;
const MAX_COPIES: usize = 4;
/// The sums a block leaves the mix: its rows, and the sum of squares.
const MIX_SUMS: usize = (2 + MAX_COPIES) * MAX_COPIES + 1;

#[derive(Clone, Copy)]
pub struct HcKernels {
    mix_sums: KernelHandle,
    mix_finish: KernelHandle,
    pub collapse: KernelHandle,
    start: KernelHandle,
    pub expand: KernelHandle,
    pub expand_parts: KernelHandle,
    site_sums: KernelHandle,
    site_sums_batch: KernelHandle,
    site_sums_warp: KernelHandle,
    site_sums_v4: KernelHandle,
    site_finish: KernelHandle,
    prep_mx: KernelHandle,
    mix_fast: KernelHandle,
    mix_finish_fast: KernelHandle,
    mix_fused: KernelHandle,
    site_rows: KernelHandle,
    pub(super) site_rows_fused: KernelHandle,
    pub(super) site_rows_fused_nt2: KernelHandle,
    pub(super) site_rows_fused_nt4: KernelHandle,
    mix_rows: KernelHandle,
}

impl HcKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let kernel = |name: &str| gpu.kernel("dsv41_hc", name);
        Ok(Self {
            mix_sums: kernel("dsv41_hc_mix_sums")?,
            mix_finish: kernel("dsv41_hc_mix_finish")?,
            collapse: kernel("dsv41_hc_collapse")?,
            start: kernel("dsv41_hc_start")?,
            expand: kernel("dsv41_hc_expand")?,
            expand_parts: kernel("dsv41_hc_expand_parts")?,
            site_sums: kernel("dsv41_hc_site_sums")?,
            site_sums_batch: kernel("dsv41_hc_site_sums_batch")?,
            site_sums_warp: kernel("dsv41_hc_site_sums_warp")?,
            site_sums_v4: kernel("dsv41_hc_site_sums_v4")?,
            site_finish: kernel("dsv41_hc_site_finish")?,
            prep_mx: kernel("dsv41_hc_prep_mx")?,
            mix_fast: kernel("dsv41_hc_mix_fast")?,
            mix_finish_fast: kernel("dsv41_hc_mix_finish_fast")?,
            mix_fused: kernel("dsv41_hc_mix_fused")?,
            site_rows: kernel("dsv41_hc_site_rows")?,
            site_rows_fused: kernel("dsv41_hc_site_rows_fused")?,
            site_rows_fused_nt2: kernel("dsv41_hc_site_rows_fused_nt2")?,
            site_rows_fused_nt4: kernel("dsv41_hc_site_rows_fused_nt4")?,
            mix_rows: kernel("dsv41_hc_mix_rows")?,
        })
    }
}

/// One site's learned mixing weights, all FP32: `fn_` `[(2 + hc) * hc, hc *
/// hidden]`, `scale` `[3]`, `base` `[(2 + hc) * hc]`.
#[derive(Clone, Copy)]
pub struct HcSite {
    pub fn_: DevicePtr,
    pub scale: DevicePtr,
    pub base: DevicePtr,
}

/// The stream's geometry and the two constants of the mix.
#[derive(Clone, Copy)]
pub struct HcShape {
    pub hidden: usize,
    pub copies: usize,
    pub sinkhorn_iters: usize,
    pub norm_eps: f32,
    pub hc_eps: f32,
}

impl HcShape {
    /// The blocks of one token, and the grid of `tokens`.
    fn blocks(&self) -> u32 {
        self.hidden as u32 / THREADS
    }

    fn grid(&self, tokens: usize) -> [u32; 3] {
        [self.blocks(), tokens as u32, 1]
    }

    /// Bytes of scratch for mix partial sums (room for 1-warp CTAs up to 16 tokens).
    pub fn partials(&self, tokens: usize) -> usize {
        let blocks = (tokens * self.blocks() as usize)
            .max(tokens.min(16) * (self.hidden / 32))
            .max(tokens.min(64) * (self.hidden / 128));
        blocks * MIX_SUMS * 4
    }

    fn check(&self) -> Result<()> {
        ensure!(
            self.copies <= MAX_COPIES && self.hidden.is_multiple_of(THREADS as usize),
            "dsv41_hc: {} copies of {}",
            self.copies,
            self.hidden
        );
        Ok(())
    }
}

/// A site's coefficients from `streams` (`[tokens, copies, hidden]` BF16):
/// `pre` and `post` `[tokens, copies]`, `comb` `[tokens, copies, copies]`,
/// FP32. Two launches; `partials` is scratch of [`HcShape::partials`] bytes.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    site: &HcSite,
    streams: DevicePtr,
    partials: DevicePtr,
    pre: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    shape.check()?;
    KernelLaunch::new(gpu, kernels.mix_sums)
        .grid(shape.grid(tokens))
        .block([THREADS, 1, 1])
        .arg_ptr(streams)
        .arg_ptr(site.fn_)
        .arg_ptr(partials)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .launch(stream)?;
    KernelLaunch::new(gpu, kernels.mix_finish)
        .grid([tokens as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(partials)
        .arg_ptr(site.scale)
        .arg_ptr(site.base)
        .arg_ptr(pre)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(shape.sinkhorn_iters as u32)
        .arg_f32(shape.norm_eps)
        .arg_f32(shape.hc_eps)
        .launch(stream)
}

/// `y` (`[tokens, hidden]` BF16) = the copies of `streams` weighted by `pre`.
pub fn collapse(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    shape: &HcShape,
    streams: DevicePtr,
    pre: DevicePtr,
    y: DevicePtr,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid(shape.grid(tokens))
        .block([THREADS, 1, 1])
        .arg_ptr(streams)
        .arg_ptr(pre)
        .arg_ptr(y)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .launch(stream)
}

/// `out` = a sublayer's output `x` (`[tokens, hidden]` BF16) spread over the
/// copies by `post`, plus `residual` mixed through `comb`. `out` may be
/// `residual`.
#[allow(clippy::too_many_arguments)]
pub fn expand(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    shape: &HcShape,
    x: DevicePtr,
    residual: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    out: DevicePtr,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid(shape.grid(tokens))
        .block([THREADS, 1, 1])
        .arg_ptr(x)
        .arg_ptr(residual)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_ptr(out)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .launch(stream)
}

/// A sublayer's output as the four parts it was computed in (`parts.rs`):
/// `[PARTS, rows, hidden / PARTS]` BF16, a part a quarter of every token's
/// values, with room for `rows` tokens in a part.
#[derive(Clone, Copy)]
pub struct SublayerParts {
    pub parts: DevicePtr,
    pub rows: usize,
}

/// [`expand`] of `tokens` tokens in place from a sublayer's parts.
#[allow(clippy::too_many_arguments)]
pub fn expand_parts(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    shape: &HcShape,
    x: SublayerParts,
    streams: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    let grid_x = if shape.hidden.is_multiple_of(32) && shape.copies <= 4 {
        div_ceil((shape.hidden / 8) as u32, THREADS)
    } else {
        shape.blocks()
    };
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, tokens as u32, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(x.parts)
        .arg_ptr(streams)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(x.rows as u32)
        .launch(stream)
}

/// The vectors a site leaves for its sublayer, `[tokens, hidden]` BF16 each: the
/// collapsed stream, its norm, and the norm's FP8 form. `partials` is the
/// mix's scratch ([`HcShape::partials`] bytes).
#[derive(Clone, Copy)]
pub struct SiteOut {
    pub collapsed: DevicePtr,
    pub normed: DevicePtr,
    pub quantized: DevicePtr,
    pub partials: DevicePtr,
}

#[allow(clippy::too_many_arguments)]
pub fn site(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    weights: &HcSite,
    before: Option<SublayerParts>,
    streams: DevicePtr,
    pre_in: DevicePtr,
    pre_out: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    norm_weight: DevicePtr,
    out: SiteOut,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    site_mx(
        gpu,
        kernels,
        shape,
        weights,
        before,
        streams,
        pre_in,
        pre_out,
        post,
        comb,
        norm_weight,
        out,
        None,
        tokens,
        stream,
    )
}

/// [`site`] with optional fused MXFP8 E4M3+E8M0 output `(act_q, act_sf)`.
#[allow(clippy::too_many_arguments)]
pub fn site_mx(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    weights: &HcSite,
    before: Option<SublayerParts>,
    streams: DevicePtr,
    pre_in: DevicePtr,
    pre_out: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    norm_weight: DevicePtr,
    out: SiteOut,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    shape.check()?;
    ensure!(
        shape.hidden.is_multiple_of(64),
        "dsv41_hc_site: hidden {}",
        shape.hidden
    );
    let before = before.unwrap_or(SublayerParts {
        parts: DevicePtr::NULL,
        rows: 0,
    });
    let use_v4 = tokens <= 16 && shape.hidden.is_multiple_of(64) && shape.copies == 4;
    let use_warp = !use_v4 && tokens <= 16;
    let partial_mode: u32 = if use_v4 {
        2
    } else if use_warp {
        1
    } else {
        0
    };
    let (kern, grid, blk) = if use_v4 {
        (
            kernels.site_sums_v4,
            [(shape.hidden / 64) as u32, 1, div_ceil(tokens as u32, 8)],
            256,
        )
    } else if use_warp {
        (
            kernels.site_sums_warp,
            [(shape.hidden / 32) as u32, div_ceil(tokens as u32, 8), 1],
            32,
        )
    } else if tokens > 1 {
        (
            kernels.site_sums_batch,
            [shape.blocks(), div_ceil(tokens as u32, 8), 1],
            THREADS,
        )
    } else {
        (kernels.site_sums, shape.grid(tokens), THREADS)
    };
    let mut launch = KernelLaunch::new(gpu, kern)
        .grid(grid)
        .block([blk, 1, 1])
        .arg_ptr(before.parts)
        .arg_ptr(streams)
        .arg_ptr(weights.fn_)
        .arg_ptr(pre_in)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_ptr(out.collapsed)
        .arg_ptr(out.partials)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(before.rows as u32);
    if use_v4 || use_warp || tokens > 1 {
        launch = launch.arg_u32(tokens as u32);
    }
    launch.launch(stream)?;
    let (act_q, act_sf) = mx_out.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
    KernelLaunch::new(gpu, kernels.site_finish)
        .grid([2, tokens as u32, 1])
        .block([FINISH_THREADS, 1, 1])
        .arg_ptr(out.partials)
        .arg_ptr(weights.scale)
        .arg_ptr(weights.base)
        .arg_ptr(pre_out)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_ptr(norm_weight)
        .arg_ptr(out.collapsed)
        .arg_ptr(out.normed)
        .arg_ptr(out.quantized)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(shape.sinkhorn_iters as u32)
        .arg_f32(shape.norm_eps)
        .arg_f32(shape.hc_eps)
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_u32(partial_mode)
        .launch(stream)
}

/// The rows of a site's mix: `pre`, `post` and `comb`.
pub fn mix_rows(copies: usize) -> usize {
    (2 + copies) * copies
}

/// [`site`] for a batch with the mix as a GEMM against `split`. Optional `mx`
/// `(gemm_q, gemm_sf, raw_sf, inner_pad)` emits MXFP8 codes/scales directly.
#[allow(clippy::too_many_arguments)]
pub fn site_rows(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    weights: &HcSite,
    split: DevicePtr,
    before: Option<SublayerParts>,
    streams: DevicePtr,
    pre_in: DevicePtr,
    pre_out: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    norm_weight: DevicePtr,
    out: SiteOut,
    sums: DevicePtr,
    mx: Option<(DevicePtr, DevicePtr, DevicePtr, usize)>,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    shape.check()?;
    ensure!(
        shape.hidden.is_multiple_of(64),
        "dsv41_hc_site_rows: hidden {}",
        shape.hidden
    );
    let (parts, part_rows) = match before {
        Some(before) => (before.parts, before.rows),
        None => (DevicePtr::NULL, 0),
    };
    let (gemm_q, gemm_sf, raw_sf, inner_pad) =
        mx.unwrap_or((DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, 0));
    let blk = if shape.copies == 4
        && shape.hidden.is_multiple_of(32)
        && (shape.hidden / 8) <= 640
        && (shape.hidden / 8).is_multiple_of(32)
    {
        (shape.hidden / 8) as u32
    } else {
        FINISH_THREADS
    };
    KernelLaunch::new(gpu, kernels.site_rows)
        .grid([tokens as u32, 1, 1])
        .block([blk, 1, 1])
        .arg_ptr(streams)
        .arg_ptr(parts)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_u32(part_rows as u32)
        .arg_ptr(pre_in)
        .arg_ptr(norm_weight)
        .arg_ptr(out.collapsed)
        .arg_ptr(out.normed)
        .arg_ptr(out.quantized)
        .arg_ptr(out.partials)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_f32(shape.norm_eps)
        .arg_ptr(gemm_q)
        .arg_ptr(gemm_sf)
        .arg_ptr(raw_sf)
        .arg_u32(inner_pad as u32)
        .launch(stream)?;
    let (m, n) = (tokens as u32, 3 * mix_rows(shape.copies) as u32);
    let k = (shape.copies * shape.hidden) as u32;
    crate::layers::ops::bf16_gemm_f32out(streams, split.0, sums, m, n, k, stream)?;
    KernelLaunch::new(gpu, kernels.mix_rows)
        .grid([tokens as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(sums)
        .arg_ptr(out.partials)
        .arg_ptr(weights.scale)
        .arg_ptr(weights.base)
        .arg_ptr(pre_out)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(shape.sinkhorn_iters as u32)
        .arg_f32(shape.norm_eps)
        .arg_f32(shape.hc_eps)
        .launch(stream)
}

#[path = "hc_start.rs"]
mod hc_start;
pub use hc_start::{
    mix_fast, mix_fused, pack_split_swz, prep_mx, site_rows_fused, split_fn, start,
};

#[cfg(test)]
#[path = "hc_test_gpu.rs"]
mod test_gpu;
