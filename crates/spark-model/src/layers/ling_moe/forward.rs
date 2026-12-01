// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use spark_runtime::kernel_args::KernelLaunch;

impl LingMoeFfn {
    /// Batched A16 prefill.  Shared BF16 projections use tensor-core GEMM;
    /// routed NVFP4 projections reuse the existing device-pointer GEMV with
    /// its token dimension in `grid.z`, so no expert ids or weights cross the
    /// host boundary.
    pub(super) fn forward_a16_prefill(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        ensure!(self.a16, "Ling A16 prefill called for strict FP8 weights");
        ensure!(
            num_tokens > 0,
            "Ling A16 prefill requires at least one token"
        );
        ensure!(ctx.config.model_type == "bailing_moe_v3_vl");
        ensure!(ctx.config.hidden_size == self.hidden);
        let rows = u32::try_from(num_tokens)
            .map_err(|_| anyhow::anyhow!("Ling A16 prefill row count exceeds CUDA launch range"))?;
        let silu_kernel = self
            .kernels
            .silu_bf16
            .ok_or_else(|| anyhow::anyhow!("Ling A16 BF16 SwiGLU kernel is unavailable"))?;
        let expert_kernel = self
            .kernels
            .moe_wide
            .ok_or_else(|| anyhow::anyhow!("Ling A16 batched expert GEMV kernel is unavailable"))?;
        let blend_kernel = self
            .kernels
            .blend_rows
            .ok_or_else(|| anyhow::anyhow!("batched MoE blend kernel is unavailable"))?;
        let tables = self
            .a16_tables
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Ling A16 pointer tables are unavailable"))?;
        let [gate, up, down] = self
            .shared_decode
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Ling A16 shared projections missing"))?;
        let scratch = crate::layers::ling_projection::LingProjectionScratch::new(
            DevicePtr::NULL,
            0,
            DevicePtr::NULL,
            0,
        );

        let bf16 = std::mem::size_of::<u16>();
        let inter_bytes = num_tokens
            .checked_mul(self.intermediate)
            .and_then(|n| n.checked_mul(bf16))
            .ok_or_else(|| anyhow::anyhow!("Ling A16 shared activation size overflow"))?;
        let route_inter_bytes = num_tokens
            .checked_mul(TOP_K)
            .and_then(|n| n.checked_mul(self.intermediate))
            .and_then(|n| n.checked_mul(bf16))
            .ok_or_else(|| anyhow::anyhow!("Ling A16 routed activation size overflow"))?;
        let hidden_bytes = num_tokens
            .checked_mul(self.hidden)
            .and_then(|n| n.checked_mul(bf16))
            .ok_or_else(|| anyhow::anyhow!("Ling A16 hidden size overflow"))?;
        let route_down_bytes = num_tokens
            .checked_mul(TOP_K)
            .and_then(|n| n.checked_mul(self.hidden))
            .and_then(|n| n.checked_mul(bf16))
            .ok_or_else(|| anyhow::anyhow!("Ling A16 routed down size overflow"))?;
        let route_meta_bytes = num_tokens
            .checked_mul(TOP_K)
            .and_then(|n| n.checked_mul(2 * std::mem::size_of::<u32>()))
            .ok_or_else(|| anyhow::anyhow!("Ling A16 route metadata size overflow"))?;
        let sizes = ctx.buffers.sizes();
        ensure!(
            inter_bytes <= sizes.expert_gate_out && inter_bytes <= sizes.expert_up_out,
            "Ling A16 shared activation arena is too small for {num_tokens} rows"
        );
        ensure!(
            route_inter_bytes <= sizes.expert_gate_out && route_inter_bytes <= sizes.expert_up_out,
            "Ling A16 routed activation arena is too small for {num_tokens} rows"
        );
        ensure!(
            route_down_bytes <= sizes.expert_down_out,
            "Ling A16 routed output arena is too small for {num_tokens} rows"
        );
        ensure!(
            hidden_bytes <= sizes.attn_output && hidden_bytes <= sizes.moe_output,
            "Ling A16 hidden arena is too small for {num_tokens} rows"
        );
        ensure!(
            route_meta_bytes <= sizes.gate_logits,
            "Ling A16 route metadata arena is too small for {num_tokens} rows"
        );

        // Shared expert first.  Its gate/up buffers are intentionally reused
        // for routed rows after the down GEMM has consumed the activation.
        gate.forward(
            ctx.gpu,
            input,
            ctx.buffers.expert_gate_out(),
            rows,
            scratch,
            stream,
        )?;
        up.forward(
            ctx.gpu,
            input,
            ctx.buffers.expert_up_out(),
            rows,
            scratch,
            stream,
        )?;
        ops::ling_silu_mul_bf16(
            ctx.gpu,
            silu_kernel,
            ctx.buffers.expert_gate_out(),
            ctx.buffers.expert_up_out(),
            ctx.buffers.expert_gate_out(),
            rows,
            self.intermediate as u32,
            shared_swiglu_limit(self.layer_idx),
            stream,
        )?;
        down.forward(
            ctx.gpu,
            ctx.buffers.expert_gate_out(),
            ctx.buffers.attn_output(),
            rows,
            scratch,
            stream,
        )?;

        // Keep routing entirely on device.  The existing Ling router block
        // indexes logits by blockIdx.x, so launching one block per row gives
        // exactly the one-token tie-breaking implementation for every row.
        // Up to 8 rows use single-launch batched GEMV (row-invariant with
        // serial decode); from 9 rows up use cuBLASLt BF16→FP32 GEMM so wider
        // verify batches read the router matrix once instead of twice.
        if rows <= ops::DENSE_GEMV_BATCHM_MAX_M {
            ops::dense_gemv_batchm(
                ctx.gpu,
                self.kernels.router_batch_gemv.expect("A16 batched router"),
                input,
                &self.router,
                ctx.buffers.gate_logits_f32(),
                rows,
                EXPERTS as u32,
                self.hidden as u32,
                EXPERTS as u32,
                stream,
            )?;
        } else {
            ops::bf16_gemm_f32out(
                input,
                self.router.weight.0,
                ctx.buffers.gate_logits_f32(),
                rows,
                EXPERTS as u32,
                self.hidden as u32,
                stream,
            )?;
        }
        let ids = ctx.buffers.gate_logits();
        let weights = ids.offset(num_tokens * TOP_K * std::mem::size_of::<u32>());
        ops::ling_grouped_top8_rows(
            ctx.gpu,
            self.kernels.router,
            ctx.buffers.gate_logits_f32(),
            self.expert_bias,
            ids,
            weights,
            rows,
            stream,
        )?;

        if rows >= 33 {
            return self.grouped_a16_prefill(input, ids, weights, rows, ctx, stream);
        }
        // At most one slot per token can route to an expert. The union kernel
        // owns room for 32 such matches for each of Ling's 512 experts.
        static UNION_MIN_ROWS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let union_min = *UNION_MIN_ROWS.get_or_init(|| {
            std::env::var("ATLAS_LING_UNION_MIN_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| (1..=32).contains(&v))
                .unwrap_or(2)
        });
        let union = self.kernels.decode_union.filter(|_| {
            (union_min..=32).contains(&rows)
                && (1 + EXPERTS * (2 + 2 * 32)) * 4 <= sizes.gate_logits_f32
        });
        let workspace = ctx.buffers.gate_logits_f32();
        if let Some((plan, _)) = union {
            ops::moe_union_match(ctx.gpu, plan, ids, workspace, rows, TOP_K as u32, stream)?;
        }
        let project = |x, table: &ExpertPtrTable, output, n, k, stride| {
            if let Some((_, super::UnionProjection::Tensor(kernel))) = union {
                KernelLaunch::new(ctx.gpu, kernel)
                    .grid([n / 16, (rows * TOP_K as u32).min(EXPERTS as u32), 1])
                    .block([if k < 2048 { 128 } else { 256 }, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(table.packed_ptrs)
                    .arg_ptr(table.scale_ptrs)
                    .arg_ptr(table.scale2_vals)
                    .arg_ptr(output)
                    .arg_ptr(workspace)
                    .arg_u32(n)
                    .arg_u32(k)
                    .arg_u32(TOP_K as u32)
                    .arg_u32(stride)
                    .launch(stream)
            } else if let Some((_, super::UnionProjection::Scalar(kernel))) = union {
                ops::moe_expert_gemv_wide_grouped_u(
                    ctx.gpu,
                    kernel,
                    x,
                    table.packed_ptrs,
                    table.scale_ptrs,
                    table.scale2_vals,
                    output,
                    workspace,
                    n,
                    k,
                    TOP_K as u32,
                    stride,
                    rows,
                    false,
                    stream,
                )
            } else {
                ops::moe_expert_gemv_wide(
                    ctx.gpu,
                    expert_kernel,
                    x,
                    table.packed_ptrs,
                    table.scale_ptrs,
                    table.scale2_vals,
                    output,
                    ids,
                    n,
                    k,
                    TOP_K as u32,
                    stride,
                    rows,
                    stream,
                )
            }
        };
        project(
            input,
            &tables.gate,
            ctx.buffers.expert_gate_out(),
            self.intermediate as u32,
            self.hidden as u32,
            0,
        )?;
        project(
            input,
            &tables.up,
            ctx.buffers.expert_up_out(),
            self.intermediate as u32,
            self.hidden as u32,
            0,
        )?;
        let routed_rows = rows
            .checked_mul(TOP_K as u32)
            .ok_or_else(|| anyhow::anyhow!("Ling A16 routed row count overflow"))?;
        ops::ling_silu_mul_bf16(
            ctx.gpu,
            silu_kernel,
            ctx.buffers.expert_gate_out(),
            ctx.buffers.expert_up_out(),
            ctx.buffers.expert_gate_out(),
            routed_rows,
            self.intermediate as u32,
            routed_swiglu_limit(self.layer_idx),
            stream,
        )?;
        project(
            ctx.buffers.expert_gate_out(),
            &tables.down,
            ctx.buffers.expert_down_out(),
            self.hidden as u32,
            self.intermediate as u32,
            self.intermediate as u32,
        )?;
        // A null gate weight selects the common kernel's always-on shared
        // branch.  This is Ling's residual separation: shared output is added
        // here, while the caller adds the FFN output to the transformer
        // residual exactly once.
        ops::moe_weighted_sum_blend_rows(
            ctx.gpu,
            blend_kernel,
            ctx.buffers.moe_output(),
            ctx.buffers.expert_down_out(),
            weights,
            ctx.buffers.attn_output(),
            DevicePtr::NULL,
            DevicePtr::NULL,
            self.hidden as u32,
            TOP_K as u32,
            0,
            rows,
            self.hidden as u32,
            stream,
        )?;
        Ok(())
    }

    pub fn forward_token_major_decode(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        self.forward_prefill(input, num_tokens, ctx, stream)
    }

    pub fn forward_atomic_c4_decode(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        self.forward_prefill(input, num_tokens, ctx, stream)
    }

    pub fn forward_k2(
        &self,
        _input: DevicePtr,
        _ctx: &ForwardContext<'_>,
        _stream: u64,
    ) -> Result<()> {
        bail!("Ling native FFN does not support K=2 verify yet")
    }

    pub fn forward_k3(
        &self,
        _input: DevicePtr,
        _ctx: &ForwardContext<'_>,
        _stream: u64,
    ) -> Result<()> {
        bail!("Ling native FFN does not support K=3 verify yet")
    }

    pub(super) fn gemm(
        &self,
        ctx: &ForwardContext<'_>,
        weight: &Fp8Weight,
        input: DevicePtr,
        scale: DevicePtr,
        output: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        ops::fp8_gemm_t_blockscaled(
            ctx.gpu,
            self.kernels.gemm,
            input,
            scale,
            weight.weight,
            weight.row_scale,
            output,
            1,
            weight.n,
            weight.k,
            stream,
        )
    }

    pub(super) fn stage_projection(
        &self,
        ctx: &ForwardContext<'_>,
        source: &LingProjection,
        stream: u64,
    ) -> Result<Fp8Weight> {
        if let Some(weight) = source.resident() {
            return Ok(weight);
        }
        let LingProjection::Paged {
            weight,
            scale,
            n,
            k,
        } = source
        else {
            unreachable!()
        };
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| anyhow::anyhow!("Ling paging reader poisoned"))?;
        let weight_page = reader.e4m3_weight(weight)?;
        ensure!(weight_page.len() == n * k && weight_page.len() <= self.stage.weight_bytes);
        ctx.gpu.copy_h2d(weight_page.bytes(), self.stage.weight)?;
        let scale_page = reader.page(scale)?;
        let input_dtype = match scale.dtype {
            WeightDtype::BF16 => 0,
            WeightDtype::FP32 => 1,
            other => bail!("Ling deferred scale has unsupported dtype {other:?}"),
        };
        ensure!(scale_page.len() <= self.stage.raw_scale_bytes);
        ctx.gpu.copy_h2d(scale_page.bytes(), self.stage.raw_scale)?;
        let scale_elements = (n / GROUP) * (k / GROUP);
        ensure!(scale_elements == self.stage.scale_elements);
        ops::widen_block_scale_f32(
            ctx.gpu,
            self.kernels.widen,
            self.stage.raw_scale,
            self.stage.scale_f32,
            scale_elements as u32,
            input_dtype,
            stream,
        )?;
        Ok(Fp8Weight {
            weight: self.stage.weight,
            row_scale: self.stage.scale_f32,
            n: (*n).try_into()?,
            k: (*k).try_into()?,
            scale_format: WeightQuantFormat::Fp8BlockScaled,
        })
    }
}
