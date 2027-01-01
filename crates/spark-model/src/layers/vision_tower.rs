// SPDX-License-Identifier: AGPL-3.0-only

//! `VisionTower` — the model-side handle on a vision encoder family:
//! the Qwen-VL tower (`VisionEncoder`), the omni RADIO tower
//! (`RadioVisionTower`), Inkling 2's (`Inkling2VisionTower`) or MiniCPM-V's
//! (`MiniCpmVisionTower`). The prefill splice sites stay one-liners via
//! `forward_batched` / `out_row` / `out_hidden_size` on the enum.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use crate::inkling2_vision::Inkling2VisionTower;
use crate::minicpmv_vision::MiniCpmVisionTower;
use crate::radio_tower::RadioVisionTower;

use super::{LingVisionTower, VisionEncoder};

pub enum VisionTower {
    Qwen(Box<VisionEncoder>),
    Ling(Box<LingVisionTower>),
    Radio(Box<RadioVisionTower>),
    Inkling2(Box<Inkling2VisionTower>),
    MiniCpmV(Box<MiniCpmVisionTower>),
}

impl VisionTower {
    /// Packed merged-token output rows (`[total_merged, out_hidden]` BF16).
    pub fn out_row(&self) -> DevicePtr {
        match self {
            VisionTower::Qwen(v) => v.buf_out,
            VisionTower::Ling(v) => v.out_row(),
            VisionTower::Radio(r) => r.buf_out,
            VisionTower::Inkling2(t) => t.buf_out,
            VisionTower::MiniCpmV(t) => t.buf_out,
        }
    }

    /// Bytes the native GLM tower borrows per encode (0 for any other).
    pub fn lent_scratch_bytes(&self) -> usize {
        match self {
            VisionTower::Qwen(v) => v.lent_scratch_bytes(),
            VisionTower::Ling(_)
            | VisionTower::Radio(_)
            | VisionTower::Inkling2(_)
            | VisionTower::MiniCpmV(_) => 0,
        }
    }

    /// See [`VisionEncoder::attach_lent_scratch`].
    pub fn attach_lent_scratch(&mut self, base: DevicePtr, borrowed: bool) -> Result<()> {
        match self {
            VisionTower::Qwen(v) => v.attach_lent_scratch(base, borrowed),
            VisionTower::Ling(_)
            | VisionTower::Radio(_)
            | VisionTower::Inkling2(_)
            | VisionTower::MiniCpmV(_) => {
                anyhow::bail!("this vision tower takes no lent scratch")
            }
        }
    }

    /// Whether each encode borrows the model arena's lendable span.
    pub fn borrows_arena(&self) -> bool {
        matches!(self, VisionTower::Qwen(v) if v.borrows_arena())
    }

    /// Whether this is the native GLM tower.
    pub fn is_glm(&self) -> bool {
        matches!(self, VisionTower::Qwen(v) if v.glm.is_some())
    }

    pub fn out_hidden_size(&self) -> usize {
        match self {
            VisionTower::Qwen(v) => v.out_hidden_size,
            VisionTower::Ling(v) => v.out_hidden_size(),
            VisionTower::Radio(r) => r.out_hidden_size,
            VisionTower::Inkling2(t) => t.out_hidden_size,
            VisionTower::MiniCpmV(t) => t.out_hidden_size,
        }
    }

    /// Forward vision items while preserving temporal groups — the
    /// per-item shim the EP vision splice paths use (`VisionEncoder::
    /// forward_items` semantics on either tower).
    pub fn forward_items(
        &self,
        items: &[&crate::VisionItem],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<Vec<(usize, usize, usize)>> {
        match self {
            VisionTower::Qwen(v) => v.forward_items(items, gpu, stream),
            VisionTower::Ling(v) => v.forward_items(items, gpu, stream),
            VisionTower::Radio(_) | VisionTower::Inkling2(_) | VisionTower::MiniCpmV(_) => {
                let mut images = Vec::new();
                for item in items {
                    for group in item.groups.iter() {
                        images.push((group.as_slice(), item.grid_h, item.grid_w));
                    }
                }
                self.forward_batched(&images, gpu, stream)
            }
        }
    }

    /// Merged rows `out_row` can hold for one request — the splice/wire
    /// bound (`VisionEncoder::output_rows` semantics; Radio's merged rows
    /// are p_max/4 per its buffer geometry).
    pub fn output_rows(&self) -> usize {
        match self {
            VisionTower::Qwen(v) => v.output_rows(),
            VisionTower::Ling(v) => v.output_rows(),
            VisionTower::Radio(r) => r.p_max / 4,
            VisionTower::Inkling2(t) => t.output_rows(),
            VisionTower::MiniCpmV(t) => t.output_rows(),
        }
    }

    /// Encode every `(pixels, grid_h, grid_w)` item into the packed
    /// `out_row` buffer; returns per-item `(h', w', merged_p)`.
    pub fn forward_batched(
        &self,
        images: &[(&[f32], usize, usize)],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<Vec<(usize, usize, usize)>> {
        match self {
            VisionTower::Qwen(v) => v.forward_batched(images, gpu, stream),
            VisionTower::Ling(v) => v.forward_batched(images, gpu, stream),
            VisionTower::Radio(r) => r.forward_batched(images, gpu, stream),
            VisionTower::Inkling2(t) => t.forward_batched(images, gpu, stream),
            VisionTower::MiniCpmV(t) => t.forward_batched(images, gpu, stream),
        }
    }
}
