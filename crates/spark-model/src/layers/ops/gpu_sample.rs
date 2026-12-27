// SPDX-License-Identifier: AGPL-3.0-only

//! GPU-side batched BF16 sampling and TP head-share unpack kernel launchers
//! (`kernels/gb10/common/sample_bf16.cu`).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// Per-row sampling request passed from the scheduler to `Model::sample_logits_batch`.
#[derive(Clone, Copy, Debug)]
pub struct GpuSampleRow<'a> {
    /// Row index within the model's BF16 logits buffer.
    pub row_idx: usize,
    /// Temperature (`<= 0.0` performs exact greedy argmax).
    pub temperature: f32,
    /// Top-k cutoff (`0` = disabled).
    pub top_k: u32,
    /// Top-p nucleus cutoff (`>= 1.0` = disabled).
    pub top_p: f32,
    /// Top-n-sigma noise filter (`<= 0.0` = disabled).
    pub top_n_sigma: f32,
    /// Min-p floor (`<= 0.0` = disabled).
    pub min_p: f32,
    /// Deterministic RNG seed for this row.
    pub seed: u64,
    /// Up to 4 token IDs masked to `-inf` (`u32::MAX` = unused slot).
    pub ban_ids: [u32; 4],
    /// Optional XGrammar bitmask (`ceil(vocab / 32)` `i32` words; bit set = allowed).
    pub bitmask: Option<&'a [i32]>,
}

/// Device-side ABI matching `struct SampleRowDesc` in `sample_bf16.cu` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SampleRowDesc {
    pub seed: u64,
    pub bitmask: u64,
    pub row_idx: u32,
    pub top_k: u32,
    pub inv_temp: f32,
    pub top_p: f32,
    pub top_n_sigma: f32,
    pub min_p: f32,
    pub ban_ids: [u32; 4],
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<SampleRowDesc>() == 64);

impl SampleRowDesc {
    /// Convert a host [`GpuSampleRow`] + uploaded bitmask device address into
    /// the 64-byte device descriptor.
    pub fn from_row(row: &GpuSampleRow<'_>, bitmask_ptr: u64) -> Self {
        let inv_temp = if row.temperature > 0.0 {
            1.0 / row.temperature
        } else {
            0.0
        };
        Self {
            seed: row.seed,
            bitmask: bitmask_ptr,
            row_idx: row.row_idx as u32,
            top_k: row.top_k,
            inv_temp,
            top_p: row.top_p,
            top_n_sigma: row.top_n_sigma,
            min_p: row.min_p,
            ban_ids: row.ban_ids,
            _pad: [0; 2],
        }
    }

    /// Serialize `descs` into contiguous little-endian bytes for H2D upload.
    pub fn encode_slice(descs: &[Self], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(descs.len() * 64);
        for d in descs {
            out.extend_from_slice(&d.seed.to_le_bytes());
            out.extend_from_slice(&d.bitmask.to_le_bytes());
            out.extend_from_slice(&d.row_idx.to_le_bytes());
            out.extend_from_slice(&d.top_k.to_le_bytes());
            out.extend_from_slice(&d.inv_temp.to_le_bytes());
            out.extend_from_slice(&d.top_p.to_le_bytes());
            out.extend_from_slice(&d.top_n_sigma.to_le_bytes());
            out.extend_from_slice(&d.min_p.to_le_bytes());
            for id in d.ban_ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
            for p in d._pad {
                out.extend_from_slice(&p.to_le_bytes());
            }
        }
    }
}

/// Scatter rank-major gathered LM-head shards `[world, rows, share]` into
/// row-major `[rows, vocab]` BF16 logits in one launch.
#[allow(clippy::too_many_arguments)]
pub fn head_shares_unpack_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    rows: u32,
    share: u32,
    vocab: u32,
    world: u32,
    stream: u64,
) -> Result<()> {
    let grid_x = share.div_ceil(2048);
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, rows, world])
        .block([256, 1, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u32(rows)
        .arg_u32(share)
        .arg_u32(vocab)
        .arg_u32(world)
        .launch(stream)
}

/// Batched GPU BF16 sampling: one 1024-thread CTA per descriptor in `descs`.
#[allow(clippy::too_many_arguments)]
pub fn sample_bf16_batch(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    logits: DevicePtr,
    descs: DevicePtr,
    out_tokens: DevicePtr,
    n_rows: u32,
    vocab: u32,
    row_stride: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([n_rows, 1, 1])
        .block([1024, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(descs)
        .arg_ptr(out_tokens)
        .arg_u32(vocab)
        .arg_u32(row_stride)
        .launch(stream)
}
