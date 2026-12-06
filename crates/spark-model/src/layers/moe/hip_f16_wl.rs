// SPDX-License-Identifier: AGPL-3.0-only

//! Compact GPU worklist + Vec-LDS 4×-reuse NVFP4 MoE prefill path (`strix-hip`).
//!
//! Replaces the 40 per-chunk host `exact_tiles` syncs and ~75% dead CTAs with
//! a 1-CTA GPU worklist (`moe_build_m64_worklist`) feeding bit-identical
//! `N128` fused gate+up+SiLU and double-buffered `N256` down WMMA kernels.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::MoeLayer;
use crate::layer::ForwardContext;

impl MoeLayer {
    /// Whether the bit-exact compact-worklist `f16a_wl` MoE prefill kernels
    /// apply to this layer and chunk (`strix-hip` NVFP4 transposed layout).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hip_f16_wl_eligible(
        &self,
        num_tokens: usize,
        h: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        ctx: &ForwardContext,
    ) -> bool {
        if !cfg!(atlas_hip)
            || !self.moe_f16_prefill
            || self.experts_scale_kind != crate::weight_map::WeightQuantFormat::Nvfp4
            || self.gate_ptrs_t.is_none()
            || self.up_ptrs_t.is_none()
            || self.down_ptrs_t.is_none()
            || self.nvfp4_mmq_layout
            || self.down_fp4
            || self.nvfp4_down_m32
            || super::forward_prefill_routed::prefill_fp8_down()
            || !self.gate_up_lora_free()
            || self.lora.is_some()
            || self.btile_storage.is_published()
            || ctx.graph_capture
            || num_experts == 0
            || num_experts > 1024
            || !inter.is_multiple_of(128)
            || !h.is_multiple_of(256)
            || !h.is_multiple_of(64)
            || !inter.is_multiple_of(64)
            || num_tokens < 64
        {
            return false;
        }
        let max_wl = (num_tokens * top_k as usize) / 64 + num_experts as usize;
        let need_bytes = (max_wl + 4) * 4;
        if need_bytes > ctx.buffers.sizes().moe_router_in_f32
            || ctx.buffers.moe_router_in_f32().is_null()
        {
            return false;
        }
        let k_wl =
            crate::layers::try_shipped_kernel(ctx.gpu, "moe_w4a16", "moe_build_m64_worklist");
        let k_gu = crate::layers::try_shipped_kernel(
            ctx.gpu,
            "moe_w4a16",
            "moe_w4a16_fused_gate_up_silu_t_f16a_wl",
        );
        let k_dn = crate::layers::try_shipped_kernel(
            ctx.gpu,
            "moe_w4a16",
            "moe_w4a16_grouped_gemm_ptrtable_t_f16a_wl",
        );
        k_wl.0 != 0 && k_gu.0 != 0 && k_dn.0 != 0
    }

    /// Execute worklist build -> fused gate+up+SiLU -> down with zero host syncs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hip_f16_wl(
        &self,
        expert_input: DevicePtr,
        expert_offsets: DevicePtr,
        sorted_token_ids: DevicePtr,
        num_tokens: usize,
        h: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let gp = self.gate_ptrs_t.as_ref().expect("checked in eligible");
        let up = self.up_ptrs_t.as_ref().expect("checked in eligible");
        let dp = self.down_ptrs_t.as_ref().expect("checked in eligible");

        let k_wl =
            crate::layers::try_shipped_kernel(ctx.gpu, "moe_w4a16", "moe_build_m64_worklist");
        let k_gu = crate::layers::try_shipped_kernel(
            ctx.gpu,
            "moe_w4a16",
            "moe_w4a16_fused_gate_up_silu_t_f16a_wl",
        );
        let k_dn = crate::layers::try_shipped_kernel(
            ctx.gpu,
            "moe_w4a16",
            "moe_w4a16_grouped_gemm_ptrtable_t_f16a_wl",
        );

        let wl_count = ctx.buffers.moe_router_in_f32();
        let wl_items = wl_count.offset(16);
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "strix-hip: MoE prefill compact worklist (N128 GU + N256 DB down, 0 host syncs) active"
            );
        }
        let max_wl = ((num_tokens * top_k as usize) / 64 + num_experts as usize) as u32;
        let expert_gate_out = ctx.buffers.expert_gate_out();
        let expert_down_out = ctx.buffers.expert_down_out();

        KernelLaunch::new(ctx.gpu, k_wl)
            .grid([1, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(expert_offsets)
            .arg_ptr(wl_items)
            .arg_ptr(wl_count)
            .arg_u32(num_experts)
            .launch(stream)?;

        KernelLaunch::new(ctx.gpu, k_gu)
            .grid([inter / 128, max_wl, 1])
            .block([256, 1, 1])
            .arg_ptr(expert_input)
            .arg_ptr(gp.packed_ptrs)
            .arg_ptr(gp.scale_ptrs)
            .arg_ptr(gp.scale2_vals)
            .arg_ptr(up.packed_ptrs)
            .arg_ptr(up.scale_ptrs)
            .arg_ptr(up.scale2_vals)
            .arg_ptr(expert_gate_out)
            .arg_ptr(expert_offsets)
            .arg_ptr(sorted_token_ids)
            .arg_ptr(wl_items)
            .arg_ptr(wl_count)
            .arg_u32(inter)
            .arg_u32(h)
            .launch(stream)?;

        KernelLaunch::new(ctx.gpu, k_dn)
            .grid([h / 256, max_wl, 1])
            .block([256, 1, 1])
            .arg_ptr(expert_gate_out)
            .arg_ptr(dp.packed_ptrs)
            .arg_ptr(dp.scale_ptrs)
            .arg_ptr(dp.scale2_vals)
            .arg_ptr(expert_down_out)
            .arg_ptr(expert_offsets)
            .arg_ptr(wl_items)
            .arg_ptr(wl_count)
            .arg_u32(h)
            .arg_u32(inter)
            .launch(stream)?;

        Ok(())
    }
}
