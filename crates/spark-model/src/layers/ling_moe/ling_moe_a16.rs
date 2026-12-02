// SPDX-License-Identifier: AGPL-3.0-only

//! BF16-activation / NVFP4-weight Ling FFN path.
//!
//! Primitive's Ling-3.2-air-NVFP4A16 checkpoint leaves the router and shared
//! expert dense, while all routed expert matrices are resident compressed-
//! tensors NVFP4.  Keep this path separate from the original FP8 pager so a
//! format mismatch cannot silently reinterpret a packed tensor.

use crate::layers::moe::ExpertPtrTable;
use anyhow::{Result, ensure};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::{EXPERTS, LingMoeFfn, TOP_K, ops, routed_swiglu_limit, shared_swiglu_limit};
use crate::layer::ForwardContext;

impl LingMoeFfn {
    pub(super) fn grouped_a16_prefill(
        &self,
        input: DevicePtr,
        ids: DevicePtr,
        weights: DevicePtr,
        rows: u32,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        let [sort, gemm, unpermute] = self
            .kernels
            .grouped_a16
            .expect("A16 grouped kernels loaded");
        let tables = self.a16_tables.as_ref().expect("A16 expert tables loaded");
        let expanded = rows as usize * TOP_K;
        // Routing has consumed the FP32 logits. Reuse that allocation for the
        // permutation, while retaining the chosen ids and weights in gate_logits.
        ensure!(
            (expanded * 3 + EXPERTS + 1) * 4 <= ctx.buffers.sizes().gate_logits_f32,
            "Ling A16 sort workspace too small"
        );
        let sorted = ctx.buffers.gate_logits_f32();
        let expert_ids = sorted.offset(expanded * 4);
        let offsets = expert_ids.offset(expanded * 4);
        let inverse = offsets.offset((EXPERTS + 1) * 4);
        ops::moe_sort_by_expert(
            ctx.gpu,
            sort,
            ids,
            sorted,
            expert_ids,
            offsets,
            inverse,
            expanded as u32,
            EXPERTS as u32,
            TOP_K as u32,
            stream,
        )?;
        let tiles = inverse.offset(expanded * 4);
        let max_tiles = expanded.div_ceil(128) + EXPERTS;
        if let Some([_, plan, _]) = self.kernels.grouped_w4a4 {
            ensure!(
                (expanded * 3 + EXPERTS + 1 + max_tiles + 1) * 4
                    <= ctx.buffers.sizes().gate_logits_f32,
                "Ling expert tile workspace too small"
            );
            KernelLaunch::new(ctx.gpu, plan)
                .grid([1, 1, 1])
                .block([EXPERTS as u32, 1, 1])
                .arg_ptr(offsets)
                .arg_ptr(tiles)
                .arg_u32(EXPERTS as u32)
                .launch(stream)?;
        }
        let quantize = |x, storage: DevicePtr, count: usize, k: usize| -> Result<[DevicePtr; 3]> {
            let scales = storage.offset(count * k / 2);
            let outer = scales.offset(count * k / 16);
            if let Some([quant, _, _]) = self.kernels.grouped_w4a4 {
                KernelLaunch::new(ctx.gpu, quant)
                    .grid([count.div_ceil(8) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(storage)
                    .arg_ptr(scales)
                    .arg_ptr(outer)
                    .arg_u32(count as u32)
                    .arg_u32(k as u32)
                    .launch(stream)?;
            }
            Ok([storage, scales, outer])
        };
        let chunks = expanded.div_ceil(EXPERTS * 16).clamp(1, 4) as u32;
        let project = |x,
                       q: [DevicePtr; 3],
                       table: &ExpertPtrTable,
                       permutation,
                       output,
                       n: usize,
                       k: usize| {
            if let Some([_, _, lowp]) = self.kernels.grouped_w4a4 {
                return KernelLaunch::new(ctx.gpu, lowp)
                    .grid([(n / 128) as u32, max_tiles as u32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(q[0])
                    .arg_ptr(q[1])
                    .arg_ptr(q[2])
                    .arg_ptr(table.packed_ptrs)
                    .arg_ptr(table.scale_ptrs)
                    .arg_ptr(table.scale2_vals)
                    .arg_ptr(output)
                    .arg_ptr(offsets)
                    .arg_ptr(tiles)
                    .arg_ptr(permutation)
                    .arg_u32(n as u32)
                    .arg_u32(k as u32)
                    .launch(stream);
            }
            // strix-hip's ling_a16_grouped is a WMMA tile of 64 rows x 128 outputs at
            // 256 threads (ling_a16_grouped.cu); gb10's covers 32 outputs at 128.
            let (cols, threads) = if cfg!(atlas_hip) { (128, 256) } else { (32, 128) };
            KernelLaunch::new(ctx.gpu, gemm)
                .grid([n.div_ceil(cols) as u32, chunks, EXPERTS as u32])
                .block([threads, 1, 1])
                .arg_ptr(x)
                .arg_ptr(table.packed_ptrs)
                .arg_ptr(table.scale_ptrs)
                .arg_ptr(table.scale2_vals)
                .arg_ptr(permutation)
                .arg_ptr(offsets)
                .arg_ptr(output)
                .arg_u32(n as u32)
                .arg_u32(k as u32)
                .launch(stream)
        };
        let gate = ctx.buffers.expert_gate_out();
        let up = ctx.buffers.expert_up_out();
        // The routed down output is dead until both input projections finish.
        let q = quantize(
            input,
            ctx.buffers.expert_down_out(),
            rows as usize,
            self.hidden,
        )?;
        project(
            input,
            q,
            &tables.gate,
            sorted,
            gate,
            self.intermediate,
            self.hidden,
        )?;
        project(
            input,
            q,
            &tables.up,
            sorted,
            up,
            self.intermediate,
            self.hidden,
        )?;
        ops::ling_silu_mul_bf16(
            ctx.gpu,
            self.kernels.silu_bf16.expect("A16 SwiGLU"),
            gate,
            up,
            gate,
            expanded as u32,
            self.intermediate as u32,
            routed_swiglu_limit(self.layer_idx),
            stream,
        )?;
        let routed = ctx.buffers.expert_down_out();
        // SwiGLU consumed the up buffer, so it can hold the quantized down input.
        let q = quantize(gate, up, expanded, self.intermediate)?;
        project(
            gate,
            q,
            &tables.down,
            DevicePtr::NULL,
            routed,
            self.hidden,
            self.intermediate,
        )?;
        ops::moe_unpermute_reduce_indexed(
            ctx.gpu,
            unpermute,
            routed,
            ctx.buffers.moe_output(),
            inverse,
            weights,
            self.hidden as u32,
            rows,
            TOP_K as u32,
            stream,
        )?;
        ops::residual_add(
            ctx.gpu,
            self.kernels.residual_add,
            ctx.buffers.moe_output(),
            ctx.buffers.attn_output(),
            self.hidden as u32 * rows,
            stream,
        )
    }

    pub(super) fn forward_a16(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(ctx.config.model_type == "bailing_moe_v3_vl");
        ensure!(ctx.config.hidden_size == self.hidden);
        let silu_kernel = self
            .kernels
            .silu_bf16
            .ok_or_else(|| anyhow::anyhow!("Ling A16 BF16 SwiGLU kernel is unavailable"))?;

        let [gate, up, down] = self
            .shared_decode
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Ling A16 shared projections missing"))?;
        // These projections only select BF16 or weight-only NVFP4. Neither
        // requires a dynamic input quantization workspace.
        let scratch = crate::layers::ling_projection::LingProjectionScratch::new(
            DevicePtr::NULL,
            0,
            DevicePtr::NULL,
            0,
        );
        gate.forward(
            ctx.gpu,
            input,
            ctx.buffers.expert_gate_out(),
            1,
            scratch,
            stream,
        )?;
        up.forward(
            ctx.gpu,
            input,
            ctx.buffers.expert_up_out(),
            1,
            scratch,
            stream,
        )?;
        ops::ling_silu_mul_bf16(
            ctx.gpu,
            silu_kernel,
            ctx.buffers.expert_gate_out(),
            ctx.buffers.expert_up_out(),
            self.activation_bf16,
            1,
            self.intermediate as u32,
            shared_swiglu_limit(self.layer_idx),
            stream,
        )?;
        down.forward(
            ctx.gpu,
            self.activation_bf16,
            ctx.buffers.attn_output(),
            1,
            scratch,
            stream,
        )?;

        let ids = ctx.buffers.scratch();
        let weights = ids.offset(8 * std::mem::size_of::<i32>());
        ensure!(ctx.buffers.scratch_bytes() >= 8 * 8 * std::mem::size_of::<u32>());
        ops::dense_gemv_bf16_fp32out(
            ctx.gpu,
            self.kernels.router_gemv,
            input,
            &self.router,
            ctx.buffers.gate_logits_f32(),
            512,
            self.hidden as u32,
            stream,
        )?;
        ops::ling_grouped_top8(
            ctx.gpu,
            self.kernels.router,
            ctx.buffers.gate_logits_f32(),
            self.expert_bias,
            ids,
            weights,
            stream,
        )?;
        let tables = self
            .a16_tables
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Ling A16 pointer tables are unavailable"))?;
        let gate_out = self.a16_gate_up;
        let up_out = gate_out.offset(8 * self.intermediate * std::mem::size_of::<u16>());
        ops::moe_expert_gemv_gate_up(
            ctx.gpu,
            self.kernels
                .moe_gate_up
                .ok_or_else(|| anyhow::anyhow!("Ling A16 gate/up kernel is unavailable"))?,
            input,
            tables.gate.packed_ptrs,
            tables.gate.scale_ptrs,
            tables.gate.scale2_vals,
            gate_out,
            tables.up.packed_ptrs,
            tables.up.scale_ptrs,
            tables.up.scale2_vals,
            up_out,
            ids,
            self.intermediate as u32,
            self.hidden as u32,
            8,
            stream,
        )?;
        // The gate output is safe to reuse in-place: every thread reads its
        // gate/up pair before writing the same activation element.
        ops::ling_silu_mul_bf16(
            ctx.gpu,
            silu_kernel,
            gate_out,
            up_out,
            gate_out,
            8,
            self.intermediate as u32,
            routed_swiglu_limit(self.layer_idx),
            stream,
        )?;
        ops::moe_expert_gemv(
            ctx.gpu,
            self.kernels
                .moe_down
                .ok_or_else(|| anyhow::anyhow!("Ling A16 down kernel is unavailable"))?,
            gate_out,
            tables.down.packed_ptrs,
            tables.down.scale_ptrs,
            tables.down.scale2_vals,
            ctx.buffers.expert_down_out(),
            ids,
            self.hidden as u32,
            self.intermediate as u32,
            8,
            self.intermediate as u32,
            1,
            stream,
        )?;
        ops::ling_weighted_sum(
            ctx.gpu,
            self.kernels.weighted_sum,
            ctx.buffers.expert_down_out(),
            weights,
            ctx.buffers.moe_output(),
            self.hidden as u32,
            8,
            stream,
        )?;
        ops::residual_add(
            ctx.gpu,
            self.kernels.residual_add,
            ctx.buffers.moe_output(),
            ctx.buffers.attn_output(),
            self.hidden as u32,
            stream,
        )?;
        Ok(ctx.buffers.moe_output())
    }
}
