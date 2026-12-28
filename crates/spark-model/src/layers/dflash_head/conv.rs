// SPDX-License-Identifier: AGPL-3.0-only

//! DFlash2 grouped dynamic causal convolution over `kernel_size` taps.
//!
//! Wraps attention and MLP sublayers:
//! - `prepare`: projects input states through `kernel_projection` to generate
//!   dynamic kernel coefficients (`[2 (input/output), kernel_size,
//!   num_groups]` per row) and applies input convolution on `input_buf`.
//! - `finish`: applies output convolution on `sublayer_out` using the saved
//!   output dynamic kernel coefficients.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use crate::weight_map::{DenseWeight, Mxfp8Weight, QuantizedWeight};

/// A smaller copy of `kernel_projection` the delta GEMM reads instead
/// (`ATLAS_DFLASH_CONV_TWIN`, `twins.rs`). It changes drafts only.
#[derive(Clone, Copy, Debug)]
pub enum ConvTwin {
    Nvfp4(QuantizedWeight),
    Mxfp8(Mxfp8Weight),
}

#[derive(Clone)]
pub struct Dflash2Conv {
    pub base_kernel: DenseWeight,
    pub kernel_projection: DenseWeight,
    /// `kernel_projection`'s twin, when one was installed.
    pub twin: Option<ConvTwin>,
    pub num_groups: usize,
    pub group_size: usize,
    pub kernel_size: usize,
    pub hidden_size: usize,
}

impl Dflash2Conv {
    pub fn new(
        base_kernel: DenseWeight,
        kernel_projection: DenseWeight,
        hidden_size: usize,
        group_size: usize,
        kernel_size: usize,
    ) -> Self {
        let num_groups = hidden_size / group_size.max(1);
        Self {
            base_kernel,
            kernel_projection,
            twin: None,
            num_groups,
            group_size,
            kernel_size,
            hidden_size,
        }
    }

    /// Project input states to dynamic kernel delta and apply input-side convolution.
    /// Returns the device pointer to the output-side dynamic coefficients.
    /// `gemm` computes `dst[m,n] = src[m,k] · w[n,k]^T` (out_stride = n);
    /// callers route small m through `drafter_dense_gemm` so γ-row
    /// projections can take the batched GEMV arm.
    pub fn prepare(
        &self,
        gpu: &dyn GpuBackend,
        gemm: &dyn Fn(DevicePtr, &DenseWeight, DevicePtr, u32, u32, u32) -> Result<()>,
        conv_kernel: Option<KernelHandle>,
        input_buf: DevicePtr,
        delta_buf: DevicePtr,
        out_buf: DevicePtr,
        gamma: u32,
        stream: u64,
    ) -> Result<DevicePtr> {
        self.project_deltas(gemm, input_buf, delta_buf, gamma)?;
        self.apply_input(
            gpu,
            conv_kernel,
            input_buf,
            delta_buf,
            out_buf,
            gamma,
            stream,
        )
    }

    /// Elements of one row's dynamic coefficients, `[2, kernel_size, num_groups]`.
    pub fn delta_row_elems(&self) -> usize {
        2 * self.kernel_size * self.num_groups
    }

    /// Byte offset of a row's output-side coefficients within its delta row.
    pub fn output_delta_offset(&self) -> usize {
        self.kernel_size * self.num_groups * 2
    }

    /// `delta_buf[rows, 2 * kernel_size * num_groups] = input_buf ·
    /// kernel_projectionᵀ` — the dynamic coefficients of `rows` consecutive
    /// rows. A batched caller projects every sequence's block in one GEMM
    /// (the weight read once) and then applies the conv per block.
    pub fn project_deltas(
        &self,
        gemm: &dyn Fn(DevicePtr, &DenseWeight, DevicePtr, u32, u32, u32) -> Result<()>,
        input_buf: DevicePtr,
        delta_buf: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        let total_dynamic_dims = self.delta_row_elems() as u32;
        gemm(
            input_buf,
            &self.kernel_projection,
            delta_buf,
            rows,
            total_dynamic_dims,
            self.hidden_size as u32,
        )
    }

    /// The input-side conv of one `gamma`-row block whose coefficients
    /// [`Self::project_deltas`] already wrote to `delta_buf`. Returns the
    /// output-side coefficients for [`Self::finish`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_input(
        &self,
        gpu: &dyn GpuBackend,
        conv_kernel: Option<KernelHandle>,
        input_buf: DevicePtr,
        delta_buf: DevicePtr,
        out_buf: DevicePtr,
        gamma: u32,
        stream: u64,
    ) -> Result<DevicePtr> {
        self.apply_input_batched(
            gpu,
            conv_kernel,
            input_buf,
            delta_buf,
            out_buf,
            gamma,
            1,
            stream,
        )
    }

    /// [`Self::apply_input`] over `batch_size` contiguous `gamma`-row blocks:
    /// `blockIdx.y` selects the block, so the per-block launch is the same
    /// kernel with `grid.y = batch_size` and each block reads its own slice
    /// of `input_buf` / `delta_buf` and writes its own `out_buf` slice.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_input_batched(
        &self,
        gpu: &dyn GpuBackend,
        conv_kernel: Option<KernelHandle>,
        input_buf: DevicePtr,
        delta_buf: DevicePtr,
        out_buf: DevicePtr,
        gamma: u32,
        batch_size: u32,
        stream: u64,
    ) -> Result<DevicePtr> {
        let h = self.hidden_size as u32;
        let input_base_kernel = self.base_kernel.weight;
        let input_delta = delta_buf;

        if let Some(k) = conv_kernel {
            let total_elems = gamma * h;
            let block_size = 256u32;
            let grid_size = total_elems.div_ceil(block_size);
            KernelLaunch::new(gpu, k)
                .grid([grid_size, batch_size, 1])
                .block([block_size, 1, 1])
                .arg_ptr(out_buf)
                .arg_ptr(input_buf)
                .arg_ptr(input_delta)
                .arg_ptr(input_base_kernel)
                .arg_u32(gamma)
                .arg_u32(h)
                .arg_u32(self.group_size as u32)
                .arg_u32(self.num_groups as u32)
                .arg_u32(self.kernel_size as u32)
                .launch(stream)?;
        }

        let output_delta = delta_buf.offset(self.output_delta_offset());
        Ok(output_delta)
    }

    /// Apply output-side convolution on sublayer output.
    pub fn finish(
        &self,
        gpu: &dyn GpuBackend,
        conv_kernel: Option<KernelHandle>,
        sublayer_out: DevicePtr,
        output_delta: DevicePtr,
        out_buf: DevicePtr,
        gamma: u32,
        stream: u64,
    ) -> Result<()> {
        self.finish_batched(
            gpu,
            conv_kernel,
            sublayer_out,
            output_delta,
            out_buf,
            gamma,
            1,
            stream,
        )
    }

    /// [`Self::finish`] over `batch_size` contiguous `gamma`-row blocks;
    /// `output_delta` already points at block 0's output-side coefficients;
    /// each block's sit `blockIdx.y * K * (2 * taps * num_groups)` elements
    /// later.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_batched(
        &self,
        gpu: &dyn GpuBackend,
        conv_kernel: Option<KernelHandle>,
        sublayer_out: DevicePtr,
        output_delta: DevicePtr,
        out_buf: DevicePtr,
        gamma: u32,
        batch_size: u32,
        stream: u64,
    ) -> Result<()> {
        let h = self.hidden_size as u32;
        // base_kernel [2, kernel_size, hidden]: the output side is row 1.
        let output_base_kernel = self
            .base_kernel
            .weight
            .offset(self.kernel_size * self.hidden_size * 2);

        if let Some(k) = conv_kernel {
            let total_elems = gamma * h;
            let block_size = 256u32;
            let grid_size = total_elems.div_ceil(block_size);
            KernelLaunch::new(gpu, k)
                .grid([grid_size, batch_size, 1])
                .block([block_size, 1, 1])
                .arg_ptr(out_buf)
                .arg_ptr(sublayer_out)
                .arg_ptr(output_delta)
                .arg_ptr(output_base_kernel)
                .arg_u32(gamma)
                .arg_u32(h)
                .arg_u32(self.group_size as u32)
                .arg_u32(self.num_groups as u32)
                .arg_u32(self.kernel_size as u32)
                .launch(stream)?;
        }
        Ok(())
    }
}
