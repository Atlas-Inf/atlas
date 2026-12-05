// SPDX-License-Identifier: AGPL-3.0-only

//! The fused BF16 MoE constructor for a BF16 MTP head (split out of
//! `new.rs` for the 500-LoC cap).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use spark_runtime::gpu::KernelHandle;

use super::{MtpBf16FusedMoe, MtpFastArgmax, MtpHead, MtpQuantization, ProjectionWeight};

impl MtpHead {
    /// The fused BF16 MoE for a BF16 head (`ATLAS_MTP_BF16_FUSED_MOE=0`
    /// keeps the per-expert loop): every routed expert BF16, the shared
    /// expert BF16 at the routed width (one launch serves both), the two
    /// kernels loaded.
    pub(super) fn bf16_fused_moe(
        gpu: &dyn GpuBackend,
        quant: MtpQuantization,
        lightning: bool,
        inter: usize,
        shared_inter: usize,
        experts: Option<&[(ProjectionWeight, ProjectionWeight, ProjectionWeight)]>,
        shared: Option<&(ProjectionWeight, ProjectionWeight, ProjectionWeight)>,
    ) -> Result<Option<MtpBf16FusedMoe>> {
        if std::env::var("ATLAS_MTP_BF16_FUSED_MOE").ok().as_deref() == Some("0")
            || !matches!(quant, MtpQuantization::Bf16)
            || lightning
            || inter != shared_inter
        {
            return Ok(None);
        }
        let (Some(experts), Some(shared)) = (experts, shared) else {
            return Ok(None);
        };
        if !matches!(
            shared,
            (
                ProjectionWeight::Bf16(_),
                ProjectionWeight::Bf16(_),
                ProjectionWeight::Bf16(_)
            )
        ) {
            return Ok(None);
        }
        let mut tables = [Vec::new(), Vec::new(), Vec::new()];
        for (g, u, d) in experts {
            let (ProjectionWeight::Bf16(g), ProjectionWeight::Bf16(u), ProjectionWeight::Bf16(d)) =
                (g, u, d)
            else {
                return Ok(None);
            };
            for (t, w) in tables.iter_mut().zip([g, u, d]) {
                t.extend_from_slice(&w.weight.0.to_le_bytes());
            }
        }
        let gate_up_k = crate::layers::try_kernel(
            gpu,
            "moe_shared_expert_fused_bf16",
            "moe_expert_gate_up_shared_bf16",
        );
        let silu_down_k = crate::layers::try_kernel(
            gpu,
            "moe_shared_expert_fused_bf16",
            "moe_expert_silu_down_shared_bf16",
        );
        if gate_up_k.0 == 0 || silu_down_k.0 == 0 {
            tracing::warn!("MTP BF16 fused MoE: kernels missing; keeping the per-expert loop");
            return Ok(None);
        }
        let mut ptrs = [DevicePtr::NULL; 3];
        for (dst, t) in ptrs.iter_mut().zip(&tables) {
            *dst = gpu.alloc(t.len())?;
            gpu.copy_h2d(t, *dst)?;
        }
        tracing::info!(
            "MTP BF16 fused MoE: {} experts via moe_expert_*_shared_bf16 (no host sync per draft)",
            experts.len()
        );
        Ok(Some(MtpBf16FusedMoe {
            gate_ptrs: ptrs[0],
            up_ptrs: ptrs[1],
            down_ptrs: ptrs[2],
            gate_up_k,
            silu_down_k,
        }))
    }
}

pub(super) fn resolve_fast_argmax(gpu: &dyn GpuBackend) -> Option<MtpFastArgmax> {
    if std::env::var("ATLAS_FAST_ARGMAX").ok().as_deref() == Some("1") {
        let sliced = gpu
            .kernel("argmax", "argmax_bf16_sliced")
            .unwrap_or(KernelHandle(0));
        let merge = gpu
            .kernel("argmax", "argmax_bf16_sliced_merge")
            .unwrap_or(KernelHandle(0));
        match gpu.alloc(128) {
            Ok(partials) if sliced.0 != 0 && merge.0 != 0 => {
                tracing::info!("ATLAS_FAST_ARGMAX=1: 16-CTA sliced argmax for the MTP head");
                Some(MtpFastArgmax {
                    sliced,
                    merge,
                    partials,
                })
            }
            _ => {
                tracing::warn!("ATLAS_FAST_ARGMAX=1 ignored: target lacks argmax_bf16_sliced");
                None
            }
        }
    } else {
        None
    }
}
