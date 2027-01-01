// SPDX-License-Identifier: AGPL-3.0-only

//! One crop through the tower.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{Attention, Block, MERGE, MERGE2, MiniCpmVisionTower, Pair, Projector, pad_rows};
use crate::vision_preprocess::MINICPMV_MAX_CROP_PATCHES;

/// The position-table row or column of patch `index` on an axis of `size`
/// patches: `bucketize(index / size, [1/side, 2/side, ...], right=True)` in
/// the reference's single precision.
fn position_cell(index: usize, size: usize, side: usize) -> usize {
    let at = index as f32 / size as f32;
    (1..side)
        .take_while(|&b| (b as f64 / side as f64) as f32 <= at)
        .count()
}

/// The position rows of a `grid` of patches, raster order, BF16 bytes.
fn position_rows(table: &[u8], side: usize, grid: (usize, usize)) -> Vec<u8> {
    let row_bytes = table.len() / (side * side);
    let cols: Vec<usize> = (0..grid.1)
        .map(|c| position_cell(c, grid.1, side))
        .collect();
    let mut out = Vec::with_capacity(grid.0 * grid.1 * row_bytes);
    for r in 0..grid.0 {
        let base = position_cell(r, grid.0, side) * side;
        for c in &cols {
            out.extend_from_slice(&table[(base + c) * row_bytes..][..row_bytes]);
        }
    }
    out
}

/// The GPU and stream one encode runs on.
#[derive(Clone, Copy)]
struct On<'a> {
    gpu: &'a dyn GpuBackend,
    stream: u64,
}

impl MiniCpmVisionTower {
    /// `pixels` `[grid_h * grid_w, patch_dim]` in raster order; writes
    /// `grid_h * grid_w / 16` rows of `buf_out` from `out_row`.
    pub(super) fn encode(
        &self,
        gpu: &dyn GpuBackend,
        pixels: &[f32],
        (gh, gw): (usize, usize),
        out_row: usize,
        stream: u64,
    ) -> Result<()> {
        let (n, hidden) = (gh * gw, self.hidden);
        ensure!(
            (1..=MINICPMV_MAX_CROP_PATCHES).contains(&n)
                && gh.is_multiple_of(MERGE2)
                && gw.is_multiple_of(MERGE2),
            "crop of {gh}x{gw} patches does not fit the tower ({MINICPMV_MAX_CROP_PATCHES} patches, sides a multiple of {MERGE2})"
        );
        ensure!(
            pixels.len() == n * self.patch_dim,
            "crop has {} pixel values, expected {}",
            pixels.len(),
            n * self.patch_dim
        );
        let on = On { gpu, stream };
        // The uploads are host copies into scratch the previous crop's
        // kernels may still be reading.
        gpu.synchronize(stream)?;
        let mut bytes = Vec::with_capacity(pixels.len() * 2);
        for v in pixels {
            bytes.extend_from_slice(&half::bf16::from_f32(*v).to_le_bytes());
        }
        let rows = pad_rows(&bytes, self.patch_dim * 2, self.patch_stride * 2);
        gpu.copy_h2d(&rows, self.buf_pixels)?;
        gpu.copy_h2d(
            &position_rows(&self.positions, self.side, (gh, gw)),
            self.buf_pos,
        )?;
        let x = self.buf_x;
        self.linear(
            on,
            self.buf_pixels,
            self.patch,
            x,
            [n, hidden, self.patch_stride],
        )?;
        self.add(on, x, self.buf_pos, n * hidden)?;

        let (mut n, mut grid) = (n, (gh, gw));
        for (i, block) in self.blocks.iter().enumerate() {
            self.block(on, block, n)?;
            if i == self.insert_layer {
                self.window_merge(on, grid)?;
                (n, grid) = (n / MERGE2, (grid.0 / MERGE, grid.1 / MERGE));
            }
        }

        self.layer_norm(on, x, self.buf_y, self.post_norm, [n, hidden])?;
        self.concat(on, self.buf_y, self.buf_window, grid)?;
        let out = self.buf_out.offset(out_row * self.out_hidden_size * 2);
        let tokens = n / MERGE2;
        self.project(
            on,
            &self.merger,
            self.k.gelu_erf,
            out,
            [tokens, self.out_hidden_size],
        )
    }

    /// `x += out(attn(LN(x)));  x += fc2(gelu(fc1(LN(x))))` over `n` tokens.
    fn block(&self, on: On, b: &Block, n: usize) -> Result<()> {
        let (hidden, x, y) = (self.hidden, self.buf_x, self.buf_y);
        self.layer_norm(on, x, y, b.attn.norm, [n, hidden])?;
        self.qkv(on, &b.attn, n)?;
        let (s, h, d) = (n as u32, self.heads as u32, (hidden / self.heads) as u32);
        KernelLaunch::new(on.gpu, self.k.deinterleave)
            .grid([div_ceil(s * d, 256), h, 1])
            .block([256, 1, 1])
            .arg_ptr(self.buf_qkv)
            .arg_ptr(self.buf_q)
            .arg_ptr(self.buf_k)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(self.buf_cos)
            .arg_ptr(self.buf_sin)
            .arg_u32(s)
            .arg_u32(h)
            .arg_u32(d)
            .launch(on.stream)?;
        KernelLaunch::new(on.gpu, self.k.attention)
            .grid([div_ceil(s, 64), h, 1])
            .block([128, 1, 1])
            .arg_ptr(self.buf_q)
            .arg_ptr(self.buf_k)
            .arg_ptr(self.buf_qkv)
            .arg_ptr(y)
            .arg_u32(s)
            .arg_u32(h)
            .launch(on.stream)?;
        self.add_projected(on, &b.attn, x, n)?;

        self.layer_norm(on, x, y, b.norm2, [n, hidden])?;
        self.linear(on, y, b.fc1, self.buf_mlp, [n, self.inter, hidden])?;
        self.elementwise(on, self.k.gelu, &[self.buf_mlp], n * self.inter)?;
        self.linear(on, self.buf_mlp, b.fc2, y, [n, hidden, self.inter])?;
        self.add(on, x, y, n * hidden)
    }

    /// The window merger: `buf_x`'s `grid` of tokens becomes a quarter as many.
    fn window_merge(&self, on: On, grid: (usize, usize)) -> Result<()> {
        let (hidden, x, y, w) = (self.hidden, self.buf_x, self.buf_y, self.buf_window);
        let n = grid.0 * grid.1;
        let windows = n / MERGE2;
        // Regrouped, a window's four tokens are adjacent rows, which is also
        // its concatenation read as one row four times as wide.
        self.concat(on, x, w, grid)?;
        self.layer_norm(on, w, y, self.window_attn.norm, [n, hidden])?;
        self.qkv(on, &self.window_attn, n)?;
        KernelLaunch::new(on.gpu, self.k.window_attention)
            .grid([windows as u32, 1, 1])
            .block([(MERGE2 * self.heads) as u32, 1, 1])
            .arg_ptr(self.buf_qkv)
            .arg_ptr(y)
            .arg_u32(windows as u32)
            .arg_u32(self.heads as u32)
            .arg_u32((hidden / self.heads) as u32)
            .launch(on.stream)?;
        self.add_projected(on, &self.window_attn, w, n)?;

        KernelLaunch::new(on.gpu, self.k.window_mean)
            .grid([div_ceil((windows * hidden) as u32, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(w)
            .arg_ptr(x)
            .arg_u32(windows as u32)
            .arg_u32(hidden as u32)
            .launch(on.stream)?;
        self.project(on, &self.window_proj, self.k.gelu, y, [windows, hidden])?;
        self.add(on, x, y, windows * hidden)
    }

    /// `out = linear_2(gelu(linear_1(LN(buf_window))))`, `[rows, width]`.
    fn project(
        &self,
        on: On,
        p: &Projector,
        gelu: KernelHandle,
        out: DevicePtr,
        [rows, width]: [usize; 2],
    ) -> Result<()> {
        let input = MERGE2 * self.hidden;
        let (w, y, mlp) = (self.buf_window, self.buf_y, self.buf_mlp);
        self.layer_norm(on, w, y, p.norm, [rows, input])?;
        self.linear(on, y, p.linear_1, mlp, [rows, p.inter, input])?;
        self.elementwise(on, gelu, &[mlp], rows * p.inter)?;
        self.linear(on, mlp, p.linear_2, out, [rows, width, p.inter])
    }

    /// `buf_qkv = qkv(buf_y)`.
    fn qkv(&self, on: On, a: &Attention, n: usize) -> Result<()> {
        let mnk = [n, 3 * self.hidden, self.hidden];
        self.linear(on, self.buf_y, a.qkv, self.buf_qkv, mnk)
    }

    /// `x += out_proj(buf_y)`.
    fn add_projected(&self, on: On, a: &Attention, x: DevicePtr, n: usize) -> Result<()> {
        let mnk = [n, self.hidden, self.hidden];
        self.linear(on, self.buf_y, a.out, self.buf_mlp, mnk)?;
        self.add(on, x, self.buf_mlp, n * self.hidden)
    }

    /// Each 2x2 block of `grid`'s tokens concatenated: `[n/4, 4*hidden]`.
    fn concat(&self, on: On, src: DevicePtr, dst: DevicePtr, grid: (usize, usize)) -> Result<()> {
        let width = (MERGE2 * self.hidden) as u32;
        KernelLaunch::new(on.gpu, self.k.concat)
            .grid([(grid.0 * grid.1 / MERGE2) as u32, 1, 1])
            .block([width.min(1024), 1, 1])
            .arg_ptr(src)
            .arg_ptr(dst)
            .arg_u32(grid.0 as u32)
            .arg_u32(grid.1 as u32)
            .arg_u32(self.hidden as u32)
            .arg_u32(MERGE as u32)
            .launch(on.stream)
    }

    /// `c = a @ w^T + b`, `mnk` = rows, output width, input width.
    fn linear(
        &self,
        on: On,
        a: DevicePtr,
        (w, b): Pair,
        c: DevicePtr,
        mnk: [usize; 3],
    ) -> Result<()> {
        let [m, n, k] = mnk.map(|v| v as u32);
        KernelLaunch::new(on.gpu, self.k.gemm)
            .grid([div_ceil(n, 128), div_ceil(m, 128), 1])
            .block([256, 1, 1])
            .arg_ptr(a)
            .arg_ptr(w)
            .arg_ptr(c)
            .arg_u32(m)
            .arg_u32(n)
            .arg_u32(k)
            .launch(on.stream)?;
        KernelLaunch::new(on.gpu, self.k.add_bias)
            .grid([div_ceil(m * n, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(c)
            .arg_ptr(b)
            .arg_u32(m)
            .arg_u32(n)
            .launch(on.stream)
    }

    fn layer_norm(
        &self,
        on: On,
        src: DevicePtr,
        dst: DevicePtr,
        (w, b): Pair,
        [rows, width]: [usize; 2],
    ) -> Result<()> {
        KernelLaunch::new(on.gpu, self.k.norm)
            .grid([rows as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(src)
            .arg_ptr(dst)
            .arg_ptr(w)
            .arg_ptr(b)
            .arg_u32(rows as u32)
            .arg_u32(width as u32)
            .arg_f32(self.eps)
            .launch(on.stream)
    }

    fn add(&self, on: On, dst: DevicePtr, src: DevicePtr, n: usize) -> Result<()> {
        self.elementwise(on, self.k.add, &[dst, src], n)
    }

    fn elementwise(&self, on: On, k: KernelHandle, ptrs: &[DevicePtr], n: usize) -> Result<()> {
        let mut launch = KernelLaunch::new(on.gpu, k)
            .grid([div_ceil(n as u32, 256), 1, 1])
            .block([256, 1, 1]);
        for &p in ptrs {
            launch = launch.arg_ptr(p);
        }
        launch.arg_u32(n as u32).launch(on.stream)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "gpu_tests.rs"]
mod gpu_tests;
