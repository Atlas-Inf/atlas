// SPDX-License-Identifier: AGPL-3.0-only

//! N-token prefill body for [`super::super::Qwen3AttentionLayer`],
//! split out of the trait impl for file-size budget. Trait impl delegates
//! to [`Qwen3AttentionLayer::prefill_inner`].

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::Qwen3AttentionLayer;
use super::diag_norm;
use crate::layer::{BatchedAttnMetadata, ForwardContext, LayerState};
use crate::layers::ops;

#[path = "prefill_multi.rs"]
mod prefill_multi;
impl Qwen3AttentionLayer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_inner(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache,
        seq_len_start: usize,
        block_table: &mut Vec<u32>,
        disk_block_ids: &mut Vec<u32>,
        disk_last_offloaded_per_layer: &mut Vec<u32>,
        kv_write_start: usize,
        // Q12 Path B: when Some, the attention compute step uses the
        // batched paged-prefill kernel. Stacked-input semantics apply —
        // `num_tokens` must equal `batched_meta.total_tokens` and the
        // hidden/residual buffers contain N streams' data concatenated
        // at offsets `b * chunk_len * H * dtype`.
        batched_meta: Option<&BatchedAttnMetadata>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // DeepSeek-V4: Manifold-Constrained Hyper-Connections (mHC).
        if self.hc.is_some() {
            return self.prefill_inner_hc(
                hidden,
                residual,
                num_tokens,
                state,
                kv_cache,
                seq_len_start,
                block_table,
                disk_block_ids,
                disk_last_offloaded_per_layer,
                kv_write_start,
                batched_meta,
                ctx,
                stream,
            );
        }

        let h = ctx.config.hidden_size;
        let eps = ctx.config.rms_norm_eps as f32;
        let n = num_tokens as u32;
        let bf16 = 2usize;

        // ATLAS_OP_DUMP hook: pre-input-norm hidden state (input to layer).
        if num_tokens > 0 {
            super::super::op_dump::dump_bf16(
                ctx.gpu,
                hidden,
                (num_tokens - 1) * h * bf16,
                h,
                self.attn_layer_idx,
                "input_norm_in",
                stream,
            )?;
        }

        // ── 1. RMS norm + residual for N tokens ──
        self.value_residual_capture(ctx.gpu, hidden, num_tokens, h, stream)?;
        let normed = ctx.buffers.norm_output();
        ops::rms_norm_residual(
            ctx.gpu,
            self.rms_norm_residual_k,
            hidden,
            &self.input_norm,
            normed,
            residual,
            n,
            h as u32,
            eps,
            stream,
        )
        .map_err(|e| anyhow::anyhow!("rms_norm_residual failed: {e}"))?;
        // ATLAS_OP_DUMP hook: post-input-norm (input to Q/K/V GEMM).
        if num_tokens > 0 {
            super::super::op_dump::dump_bf16(
                ctx.gpu,
                normed,
                (num_tokens - 1) * h * bf16,
                h,
                self.attn_layer_idx,
                "input_norm_out",
                stream,
            )?;
        }

        // DIAGNOSTIC: dump norms for L0 and L35 of Mistral
        let is_mistral_diag = ctx.profile
            && ctx.config.model_type == "mistral"
            && (self.attn_layer_idx == 0 || self.attn_layer_idx == 35);
        if is_mistral_diag {
            diag_norm(
                ctx.gpu,
                hidden,
                h,
                stream,
                &format!("L{} hidden_in", self.attn_layer_idx),
            );
            diag_norm(
                ctx.gpu,
                normed,
                h,
                stream,
                &format!("L{} normed", self.attn_layer_idx),
            );
        }

        // ── 2. Attention ──
        // Q12 Path B: batched mode requires seq_len_start > 0 (paged path).
        // NOTE: batched FLASH (reusing the kernel's blockIdx.z batch dim) was
        // tried and FAILED for large prefill chunks — numerically off + ~7x
        // slower (the kernel's batch dim is not compatible with the co-dispatch
        // stacking at large seq_len). So batched chunk-0 still uses paged.
        let allow_batched_first_chunk =
            batched_meta.is_some() && crate::layers::ops::prefill_batched_first_chunk_enabled();
        if batched_meta.is_some() && seq_len_start == 0 && !allow_batched_first_chunk {
            anyhow::bail!(
                "prefill_inner: batched mode requires seq_len_start > 0 (paged path); \
                 got seq_len_start=0. Caller must fall back to per-stream for this chunk."
            );
        }
        let attn_out = if seq_len_start == 0 && !allow_batched_first_chunk {
            // Chunk 0 (or non-chunked): Flash Attention on contiguous Q/K/V.
            self.prefill_attention_with_cache_skip(
                state,
                normed,
                num_tokens,
                kv_write_start,
                block_table,
                kv_cache,
                None,
                ctx,
                stream,
            )?
        } else {
            // Chunk 1+: GEMM-batched Q/K/V + per-token paged decode attention.
            // batched_meta is threaded so prefill_attention_paged uses the
            // batched kernel + block_table_ptrs when set.
            self.prefill_attention_paged(
                state,
                normed,
                num_tokens,
                seq_len_start,
                kv_cache,
                block_table,
                disk_block_ids,
                disk_last_offloaded_per_layer,
                batched_meta,
                kv_write_start,
                ctx,
                stream,
            )?
        };

        // (Two earlier attempts to overlap the lazy down transpose on
        // `prefill_stream` regressed cold TTFT by 30 % — both when
        // overlapping with compute-bound MoE GEMMs AND when overlapping
        // with the TP allreduce window. GB10 either has SM-contention
        // costs from the second stream or stream-event sync overhead
        // that exceeds the transpose savings. Keeping the synchronous
        // path in `forward_prefill` for now.)
        // TP all-reduce on attn_out after o_proj (Megatron row-parallel
        // pattern). When tp_world_size==1 this is a no-op. The o_proj GEMM
        // produced this rank's partial output on the full hidden dim; the
        // reduction across TP ranks gives the full attention output ready
        // for the residual add.
        if ctx.config.tp_world_size > 1
            && let Some(comm) = ctx.comm
        {
            let bytes = num_tokens * h * 2; // BF16
            let _t0 = if ctx.profile {
                ctx.gpu.synchronize(stream)?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            comm.all_reduce_async(attn_out.0, bytes, stream)?;
            if let Some(t0) = _t0 {
                ctx.gpu.synchronize(stream)?;
                tracing::info!(
                    "  TP allreduce (attn out) N={} L{:02}: {}µs",
                    num_tokens,
                    self.attn_layer_idx,
                    t0.elapsed().as_micros(),
                );
            }
        }

        // Phase 6.2.a: after prefill writes K/V to the cache, mirror every
        // new block to disk so future decode steps can read them via the
        // orchestrator. Sliding-window eviction is NOT triggered here —
        // prefill grows HBM monotonically; the cap kicks in during decode.
        // For prefill writes that exceed cache_blocks_per_seq in one shot
        // (long single-chunk prompts), the user must size cache_blocks_per_seq
        // to fit the prefill. Phase 6.2.b will route chunked-prefill reads
        // through the orchestrator and remove this constraint.
        if batched_meta.is_some() && self.high_speed_swap_engaged(kv_cache) {
            anyhow::bail!(
                "prefill_inner: batched mode does not support HSS-engaged layers \
                 (layer {}). Caller should fall back to per-stream for this chunk.",
                self.attn_layer_idx
            );
        }
        if self.high_speed_swap_engaged(kv_cache) {
            let nq = self
                .num_q_heads_override
                .unwrap_or(ctx.config.num_attention_heads) as u32;
            let nkv = self
                .num_kv_heads_override
                .unwrap_or(ctx.config.num_key_value_heads) as u32;
            let hd = self.head_dim_override.unwrap_or(ctx.config.head_dim) as u32;
            let bs = kv_cache.block_size();
            let _ = nq; // silence unused
            self.high_speed_swap_offload_new_blocks(
                kv_cache,
                block_table,
                disk_block_ids,
                disk_last_offloaded_per_layer,
                ctx,
                stream,
                nkv,
                hd,
                bs,
            )?;
            // Touch nq once to keep the existing variable binding's compile error away.
            let _ = nq;
        }

        // DIAGNOSTIC: attention output for L0 and L35
        if is_mistral_diag {
            diag_norm(
                ctx.gpu,
                attn_out,
                h,
                stream,
                &format!("L{} attn_out", self.attn_layer_idx),
            );
        }

        // ── 3. Post-attention norm (Gemma-4: normalize attn output before residual add) ──
        if let Some(ref post_norm) = self.post_attn_out_norm {
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                attn_out,
                post_norm,
                attn_out,
                n,
                h as u32,
                self.post_norm_eps_or(eps),
                stream,
            )?;
        }

        // ── 4. Batched residual + pre-FFN norm + FFN ──
        if self.ffn.is_none() {
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                hidden,
                attn_out,
                (num_tokens * h) as u32,
                stream,
            )?;
            return Ok(());
        }

        ops::residual_add_rms_norm(
            ctx.gpu,
            self.residual_add_rms_norm_k,
            hidden,
            attn_out,
            &self.post_attn_norm,
            ctx.buffers.norm_output(),
            residual,
            n,
            h as u32,
            eps,
            stream,
        )
        .map_err(|e| anyhow::anyhow!("residual_add_rms_norm failed: n={n} h={h}: {e}"))?;
        // ATLAS_OP_DUMP hook: post-attn-norm output = input to MoE FFN.
        if num_tokens > 0 {
            super::super::op_dump::dump_bf16(
                ctx.gpu,
                ctx.buffers.norm_output(),
                (num_tokens - 1) * h * bf16,
                h,
                self.attn_layer_idx,
                "post_attn_norm_out",
                stream,
            )?;
        }

        // HOST-TIME split (ATLAS_PREFILL_HOST_TIMING=1): isolate the FFN/MoE
        // half of this layer from the attention half. No synchronize — see
        // prefill_b/forward_layers.rs for why.
        let t_ffn = (std::env::var("ATLAS_PREFILL_HOST_TIMING").as_deref() == Ok("1"))
            .then(std::time::Instant::now);
        // LongCat shortcut MoE (producer): run BEFORE the dense FFN (both
        // write moe_output), fold zero-experts, stash into the carry buffer.
        if let (Some(moe_ffn), Some((carry, cap))) = (&self.moe_ffn, self.shortcut_carry_out)
            && self.pre_moe_norm.is_none()
        {
            anyhow::ensure!(
                num_tokens <= cap,
                "shortcut carry capacity {cap} < prefill chunk {num_tokens}"
            );
            moe_ffn
                .forward_prefill(ctx.buffers.norm_output(), num_tokens, ctx, stream)
                .map_err(|e| anyhow::anyhow!("shortcut moe forward_prefill failed: {e}"))?;
            let moe_out = ctx.buffers.moe_output();
            if let crate::layers::FfnComponent::Moe(m) = moe_ffn {
                m.apply_zero_expert(
                    moe_out,
                    ctx.buffers.norm_output(),
                    num_tokens as u32,
                    ctx,
                    stream,
                )?;
            }
            // ATLAS_OP_DUMP hook: the SHORTCUT MoE output (zero-experts already
            // folded in), captured before the dense FFN reuses this buffer.
            // Distinct from "moe_out" below, which is the dense FFN delta.
            if num_tokens > 0 {
                super::super::op_dump::dump_bf16(
                    ctx.gpu,
                    moe_out,
                    (num_tokens - 1) * h * bf16,
                    h,
                    self.attn_layer_idx,
                    "shortcut_moe_out",
                    stream,
                )?;
            }
            ctx.gpu
                .copy_d2d_async(moe_out, carry, num_tokens * h * 2, stream)?;
        }
        self.ffn
            .forward_prefill(ctx.buffers.norm_output(), num_tokens, ctx, stream)
            .map_err(|e| anyhow::anyhow!("ffn.forward_prefill failed: {e}"))?;
        if let Some(t) = t_ffn {
            crate::layers::qwen3_attention::add_ffn_host_us(t.elapsed().as_micros() as u64);
        }

        let dense_out = ctx.buffers.moe_output();
        // ATLAS_OP_DUMP hook: MoE output (sum of all weighted expert outputs).
        // For Qwen3.6-A3B at full-attention layers, dense_out holds the
        // post-FFN delta to add to the residual. This is the "MoE block
        // output" comparable against HF `mlp.forward` last-token output.
        if num_tokens > 0 {
            super::super::op_dump::dump_bf16(
                ctx.gpu,
                dense_out,
                (num_tokens - 1) * h * bf16,
                h,
                self.attn_layer_idx,
                "moe_out",
                stream,
            )?;
        }

        // DIAGNOSTIC: MoE output for L0 and L35
        if is_mistral_diag {
            diag_norm(
                ctx.gpu,
                dense_out,
                h,
                stream,
                &format!("L{} moe_out", self.attn_layer_idx),
            );
        }

        // Gemma-4 26B MoE dual FFN (prefill): match HF Gemma4TextDecoderLayer.forward
        if let (Some(moe_ffn), Some(_pre_norm), Some(post_norm), Some(dense_norm)) = (
            &self.moe_ffn,
            &self.pre_moe_norm,
            &self.post_moe_out_norm,
            &self.post_dense_ffn_norm,
        ) {
            // 1. Norm dense MLP output with post_feedforward_layernorm_1
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                dense_out,
                dense_norm,
                dense_out,
                n,
                h as u32,
                eps,
                stream,
            )?;

            // 2. Save normed dense_out to scratch
            let scratch = ctx.buffers.attn_output();
            let nbytes = num_tokens * h * 2;
            ctx.gpu.copy_d2d_async(dense_out, scratch, nbytes, stream)?;

            // 3. MoE path: pass raw residual (router has internal norm+scale)
            moe_ffn
                .forward_prefill(hidden, num_tokens, ctx, stream)
                .map_err(|e| anyhow::anyhow!("moe_ffn.forward_prefill failed: {e}"))?;
            let moe_out = ctx.buffers.moe_output();
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                moe_out,
                post_norm,
                moe_out,
                n,
                h as u32,
                eps,
                stream,
            )?;

            // 4. Combine: dense_normed + moe_normed → moe_out
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                moe_out,
                scratch,
                (num_tokens * h) as u32,
                stream,
            )?;

            // 5. post_feedforward_layernorm on combined
            if let Some(ref combined_norm) = self.post_ffn_out_norm {
                ops::rms_norm(
                    ctx.gpu,
                    self.rms_norm_w_k,
                    moe_out,
                    combined_norm,
                    moe_out,
                    n,
                    h as u32,
                    self.post_norm_eps_or(eps),
                    stream,
                )?;
            }

            // 6. Residual add
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                hidden,
                moe_out,
                (num_tokens * h) as u32,
                stream,
            )?;
        } else {
            // Non-MoE: post_ffn_out_norm on dense output, then residual add
            if let Some(ref post_norm) = self.post_ffn_out_norm {
                ops::rms_norm(
                    ctx.gpu,
                    self.rms_norm_w_k,
                    dense_out,
                    post_norm,
                    dense_out,
                    n,
                    h as u32,
                    self.post_norm_eps_or(eps),
                    stream,
                )?;
            }
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                hidden,
                dense_out,
                (num_tokens * h) as u32,
                stream,
            )
            .map_err(|e| anyhow::anyhow!("residual_add failed: n={num_tokens} h={h}: {e}"))?;
            // LongCat shortcut MoE (consumer): add the paired previous
            // sublayer's stashed output at the end of THIS sublayer.
            if let Some((carry, cap)) = self.shortcut_carry_in {
                anyhow::ensure!(
                    num_tokens <= cap,
                    "shortcut carry capacity {cap} < prefill chunk {num_tokens}"
                );
                ops::residual_add(
                    ctx.gpu,
                    self.residual_add_k,
                    hidden,
                    carry,
                    (num_tokens * h) as u32,
                    stream,
                )?;
            }
        }

        // Gemma-4: hidden *= layer_scalar at end of layer (applied to ALL tokens)
        if let Some(scalar) = self.layer_scalar {
            self.apply_layer_scalar(ctx.gpu, hidden, num_tokens * h, scalar, stream)?;
        }

        // DIAGNOSTIC: residual after L0 and L35
        if is_mistral_diag {
            diag_norm(
                ctx.gpu,
                hidden,
                h,
                stream,
                &format!("L{} residual", self.attn_layer_idx),
            );
        }

        Ok(())
    }

    /// HC-enabled prefill inner.  `hc_streams` holds the persistent
    /// multi-stream state; `hidden` is single-stream scratch.
    #[allow(clippy::too_many_arguments)]
    fn prefill_inner_hc(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        num_tokens: usize,
        state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache,
        seq_len_start: usize,
        block_table: &mut Vec<u32>,
        disk_block_ids: &mut Vec<u32>,
        disk_last_offloaded_per_layer: &mut Vec<u32>,
        kv_write_start: usize,
        batched_meta: Option<&BatchedAttnMetadata>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let h = ctx.config.hidden_size;
        let eps = ctx.config.rms_norm_eps as f32;
        // Sequence-parallel prefill (`layers::glm_sp`): the seam ops (`n`)
        // run this rank's rows, compacted at row 0 of the highway and
        // `hidden`; attention and the FFN keep every row (`num_tokens`).
        let sp = crate::layers::glm_sp::current().filter(|sp| num_tokens == sp.total());
        let local = |x: DevicePtr| sp.map_or(x, |sp| sp.local(x, ctx.config.hidden_size));
        let n = sp.map_or(num_tokens, |sp| sp.rows) as u32;
        let hc = self.hc.as_ref().unwrap();
        let hc_mult = hc.hc_mult as u32;
        let (is_first_layer, is_last_layer) = self.hc_prefill_layer_bounds(hc, ctx);
        let hc_streams = ctx.buffers.hc_streams();
        let post = ctx.buffers.hc_post();
        let comb = ctx.buffers.hc_comb();
        // Opt-in ONLY: each diag is a full-stream synchronize + D2H, and the
        // old `attn_layer_idx == 0 ||` paid that on EVERY prefill chunk (and
        // on decode it silently invalidated CUDA graph capture — see
        // decode_inner.rs).
        let diag_all =
            std::env::var("ATLAS_DIAG_V4_ALL_LAYERS").is_ok_and(|v| v == "1" || v == "true");
        let diag_this = diag_all;
        // ATLAS_PROFILE_PREFILL steps; `attn` also logs `attn.*` parts.
        let mut prof = crate::layers::prefill_profile::start(ctx, stream)?;
        let step = |prof: &mut Option<std::time::Instant>, label: &str| {
            crate::layers::prefill_profile::step(ctx, stream, prof, "MLA", label)
        };

        anyhow::ensure!(
            sp.is_none() || !(is_first_layer || (is_last_layer && hc.head.is_none())),
            "SP prefill expects a later first layer and a last layer with an hc_head"
        );
        if is_first_layer {
            ops::qwen4exp_prefill_seam::clear_pending();
            ops::hc_expand(
                ctx.gpu,
                self.hc_expand_k,
                hidden,
                hc_streams,
                n,
                h as u32,
                hc_mult,
                stream,
            )?;
        }

        // Bisect taps (ATLAS_QWEN4EXP_DUMP): the GDN ladder verifies clean,
        // so the attention layers are the remaining unverified compute. On
        // the 3:1 interleave attention layer k is MODEL layer 4k+3.
        let model_layer = self.attn_layer_idx * 4 + 3;
        crate::layers::ple::dump::tap_highway(
            ctx.gpu,
            hc_streams,
            model_layer,
            "attn_in",
            num_tokens,
            (hc_mult as usize) * h,
            stream,
        );

        // ── Attention sublayer ── (with the previous layer's deferred post
        // fused in, ATLAS_QWEN4EXP_PREFILL_HC)
        // Qwen hands the collapse's rows straight to the block (no input
        // norm): copied into `normed` and gathered, slab by slab under
        // ATLAS_QWEN4EXP_PREFILL_SP_PIPE (`layers::qwen4exp_sp_pipe`).
        let normed = ctx.buffers.norm_output();
        let block_norm = ops::HcVariant::of(hc).applies_block_input_norm();
        let attn_norm = (block_norm && !diag_this)
            .then(|| self.hc_prefill_norm(&self.input_norm, local(normed), ctx))
            .flatten();
        // The four-rank MLA quant gather: the rows are gathered cast for q_a
        // and kv_a instead (`prefill/paged_glm_sp_gather.rs`), each block as
        // the seam norms it.
        let cast = match sp {
            Some(sp) => self.sp_mla_cast(sp, num_tokens, diag_this, ctx)?,
            None => None,
        };
        let cast_rows = |block| match cast {
            Some(c) => self.sp_mla_cast_rows(normed, c, block, ctx, stream),
            None => Ok(()),
        };
        let extra = cast.map(|c| {
            let [(ptr, width), also] = c.tensors(h);
            super::super::SeamGather {
                ptr,
                width,
                also: Some(also),
                group: crate::layers::SEAM_GATHER_GROUP,
                rows: &cast_rows,
            }
        });
        // ATLAS_GLM_SP_GATHER_OVERLAP: pre, norm and gather a row block at a time.
        let attn_overlapped = self.hc_seam_overlapped_glm(
            hc,
            &hc.attn,
            &self.input_norm,
            (false, cast.is_none()),
            false,
            extra,
            hidden,
            normed,
            sp,
            diag_this,
            ctx,
            stream,
        )?;
        let mut attn_normed = false;
        let mut collapse = || -> Result<()> {
            if !ops::qwen4exp_prefill_seam::pre_with_pending(
                ctx.gpu,
                self.hc_post_k,
                hc,
                &hc.attn,
                hc_streams,
                hidden,
                post,
                ctx.buffers.hc_lowrank_scratch(),
                n,
                h as u32,
                eps,
                stream,
            )? {
                attn_normed =
                    self.hc_pre_prefill_site(&hc.attn, hc, hidden, n, attn_norm, ctx, stream)?;
            }
            Ok(())
        };
        if attn_overlapped {
            // GLM's seam has already normalized and gathered every row.
        } else if block_norm {
            collapse()?;
        } else {
            // ATLAS_QWEN4EXP_PREFILL_W8A8: the collapse also writes its rows
            // of the q/k/v input as MXFP8 where it can (`mx8.rs`).
            let row0 = sp.map_or(0, |sp| sp.row0);
            let mx = self.w8a8_producer(ctx, normed, num_tokens, row0, n as usize)?;
            crate::layers::qwen4exp_sp_pipe::collapse_and_gather(
                sp,
                normed,
                Some(hidden),
                n as usize,
                h,
                ctx,
                stream,
                collapse,
            )?;
            if let Some(p) = mx {
                p.finish();
            }
        }
        // ATLAS_GLM_DET_TRACE stages; `det_rows` are the seam (local) rows.
        let det = crate::det_trace::on_stream(ctx.gpu, stream);
        let det_rows = (sp.map_or(0, |sp| sp.row0), n as usize);
        det.tap("in", hidden, det_rows, h * 2);
        if diag_this {
            super::diag_norm(
                ctx.gpu,
                hidden,
                h,
                stream,
                &format!("V4-prefill L{} hc_pre-attn", self.attn_layer_idx),
            );
            super::diag_norm_f32(
                ctx.gpu,
                post,
                (n as usize) * (hc_mult as usize),
                stream,
                &format!("V4-prefill L{} post-attn", self.attn_layer_idx),
            );
            super::diag_norm_f32(
                ctx.gpu,
                comb,
                (n as usize) * (hc_mult as usize) * (hc_mult as usize),
                stream,
                &format!("V4-prefill L{} comb-attn", self.attn_layer_idx),
            );
        }

        // Qwen: `hc_pre`'s grouped `hc_norm` IS this layer's input norm. The
        // checkpoint has no per-layer `input_layernorm` and the loader's
        // ones-placeholder would NOT make a second RMS an identity, so the
        // collapse's output went straight to the block above.
        if block_norm && !attn_overlapped {
            if !attn_normed {
                ops::rms_norm(
                    ctx.gpu,
                    self.rms_norm_w_k,
                    hidden,
                    &self.input_norm,
                    local(normed),
                    n,
                    h as u32,
                    eps,
                    stream,
                )?;
            }
            match (sp, cast) {
                (_, Some(c)) => self.sp_mla_cast_gather_whole(normed, c, ctx, stream)?,
                (Some(sp), None) => sp.all_gather(normed, h, ctx, stream)?,
                (None, None) => {}
            }
        }

        step(&mut prof, "hc_attn_norm")?;

        // QSA indexer ingest: park this chunk's raw indexer keys (the
        // indexer consumes the same block input the attention does). Decode
        // steps select against these; prefill queries beyond the inert bound
        // still run dense (one-time WARN inside).
        if let Some(ref qsa) = self.qsa {
            let st = crate::layers::qwen3_attention::helpers::qsa_seq_state(qsa, state, ctx.gpu)?;
            qsa.prefill_ingest(st, normed, num_tokens, seq_len_start, ctx.gpu, stream)?;
        }

        if batched_meta.is_some() && seq_len_start == 0 {
            anyhow::bail!(
                "prefill_inner_hc: batched mode requires seq_len_start > 0; \
                 got seq_len_start=0."
            );
        }
        let glm_paged = self.glm_paged_prefill(ctx);
        // ATLAS_QWEN4EXP_PREFILL_SP_RS_PIPE: the o_proj may reduce-scatter.
        let rs_offer = sp.map(|_| crate::layers::qwen4exp_sp_pipe::RsOffer::new());
        // ATLAS_QWEN4EXP_PREFILL_ROWINV: the paged path from the first chunk
        // on, so a row attends through the same kernels in any chunk.
        let rowinv = crate::layers::ops::qwen4exp_rowinv::active();
        let cast_scope = cast.map(super::super::prefill::MlaCast::enter);
        let attn_out = if seq_len_start == 0 && !glm_paged && !rowinv {
            self.prefill_attention_with_cache_skip(
                state,
                normed,
                num_tokens,
                kv_write_start,
                block_table,
                kv_cache,
                None, // batched_meta: single-stream (seq_len_start == 0)
                ctx,
                stream,
            )?
        } else {
            self.prefill_attention_paged(
                state,
                normed,
                num_tokens,
                seq_len_start,
                kv_cache,
                block_table,
                disk_block_ids,
                disk_last_offloaded_per_layer,
                batched_meta,
                kv_write_start,
                ctx,
                stream,
            )?
        };

        drop(cast_scope);
        step(&mut prof, "attn")?;
        det.tap("attn", attn_out, (0, num_tokens), h * 2);
        // ATLAS_GLM_SP_GATHER_OVERLAP: reduce, post + pre, norm and gather a
        // row block at a time (GLM's attention output is `norm_output`, the
        // FFN input it becomes); all of it is timed as `tp_reduce`.
        // ATLAS_GLM_SP_MLA_OPROJ_A2A: this rank's rows of the attention
        // output are already whole (`paged_glm_a2a.rs`).
        let whole = crate::layers::glm_sp::take_attn_whole();
        // The FFN input's gather, unless the FFN gathers it itself.
        let ffn_gather = !sp.is_some_and(|sp| self.ffn.sp_gathers_own_input(sp, ctx));
        // Its quantized rows instead, gathered as each block is normed.
        let route = |block| match sp {
            Some(sp) => self.ffn.sp_route_rows(attn_out, sp, block, ctx, stream),
            None => Ok(()),
        };
        let staging = match sp.filter(|_| !ffn_gather && !self.ffn.is_none()) {
            Some(sp) => self.ffn.sp_route_staging(sp, ctx)?,
            None => None,
        };
        let extra = staging.map(|(ptr, width)| super::super::SeamGather {
            ptr,
            width,
            also: None,
            group: crate::layers::SEAM_GATHER_GROUP,
            rows: &route,
        });
        let ffn_overlapped = !self.ffn.is_none()
            && self.hc_seam_overlapped_glm(
                hc,
                &hc.ffn,
                &self.post_attn_norm,
                (true, ffn_gather),
                whole,
                extra,
                hidden,
                ctx.buffers.norm_output(),
                sp,
                diag_this,
                ctx,
                stream,
            )?;
        if ffn_overlapped || whole {
            // GLM's seam includes the reduction and the FFN input gather.
        } else if crate::layers::glm_sp_overlap::join_ahead_of(attn_out, ctx, stream)? {
            // The four-rank o_proj ahead: the o_proj reduced its blocks
            // already (`prefill/paged_glm_oproj_ahead.rs`).
        } else if let Some(sp) = sp {
            if !rs_offer.is_some_and(|o| o.taken()) {
                sp.reduce_scatter(attn_out, h, ctx, stream)?;
            }
        } else if ctx.config.tp_world_size > 1
            && let Some(comm) = ctx.comm
        {
            let bytes = num_tokens * h * 2;
            comm.all_reduce_async(attn_out.0, bytes, stream)?;
        }
        step(&mut prof, "tp_reduce")?;
        det.tap("attn_red", local(attn_out), det_rows, h * 2);

        if batched_meta.is_some() && self.high_speed_swap_engaged(kv_cache) {
            anyhow::bail!(
                "prefill_inner_hc: batched mode does not support HSS-engaged layers \
                 (layer {})",
                self.attn_layer_idx
            );
        }
        if self.high_speed_swap_engaged(kv_cache) {
            let nkv = self
                .num_kv_heads_override
                .unwrap_or(ctx.config.num_key_value_heads) as u32;
            let hd = self.head_dim_override.unwrap_or(ctx.config.head_dim) as u32;
            let bs = kv_cache.block_size();
            self.high_speed_swap_offload_new_blocks(
                kv_cache,
                block_table,
                disk_block_ids,
                disk_last_offloaded_per_layer,
                ctx,
                stream,
                nkv,
                hd,
                bs,
            )?;
        }

        if crate::layers::qwen3_attention::last_layer_crop::skip_all() {
            return Ok(());
        }
        if crate::layers::qwen3_attention::last_layer_crop::last_row_only()
            && is_last_layer
            && num_tokens > 1
            && !diag_this
            && sp.is_none()
            && batched_meta.is_none()
            && !ffn_overlapped
            && !self.ffn.is_none()
            && self.post_attn_out_norm.is_none()
            && self.post_ffn_out_norm.is_none()
        {
            return self.prefill_last_layer_tail_row(
                hc, attn_out, hc_streams, post, comb, hidden, num_tokens, h, hc_mult, eps,
                block_norm, ctx, stream,
            );
        }

        if let Some(ref post_norm) = self.post_attn_out_norm {
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                attn_out,
                post_norm,
                attn_out,
                n,
                h as u32,
                self.post_norm_eps_or(eps),
                stream,
            )?;
        }

        if self.ffn.is_none() {
            ops::hc_post_site(
                ctx.gpu,
                self.hc_post_k,
                hc,
                attn_out,
                hc_streams,
                post,
                comb,
                hc_streams,
                n,
                h as u32,
                stream,
            )?;
            if is_last_layer && let Some(ref head) = hc.head {
                ops::hc_head_site(
                    ctx.gpu,
                    self.hc_head_k,
                    hc_streams,
                    head,
                    hc,
                    hidden,
                    ctx.buffers.hc_lowrank_scratch(),
                    n,
                    h as u32,
                    eps,
                    stream,
                )?;
            } else if is_last_layer && ctx.config.model_type == "glm5_next" {
                self.hc_contract_prefill(hc_streams, hidden, n, hc_mult, ctx, stream)?;
            }
            return Ok(());
        }

        // As at the attention site: Qwen's FFN-site collapse output goes
        // straight to the FFN, copied and gathered (slab by slab under
        // ATLAS_QWEN4EXP_PREFILL_SP_PIPE).
        let normed2 = ctx.buffers.norm_output();
        let ffn_norm = (block_norm && !diag_this)
            .then(|| self.hc_prefill_norm(&self.post_attn_norm, local(normed2), ctx))
            .flatten();
        let mut ffn_normed = false;
        let mut collapse = || -> Result<()> {
            let seam = self.hc_post_pre_prefill_seam(
                hc,
                local(attn_out),
                hidden,
                n,
                diag_this,
                ffn_norm,
                ctx,
                stream,
            )?;
            if !seam.ran() {
                ops::hc_post_site(
                    ctx.gpu,
                    self.hc_post_k,
                    hc,
                    local(attn_out),
                    hc_streams,
                    post,
                    comb,
                    hc_streams,
                    n,
                    h as u32,
                    stream,
                )?;
            }
            if diag_this {
                super::diag_norm_f32(
                    ctx.gpu,
                    hc_streams,
                    h,
                    stream,
                    &format!("V4-prefill L{} hc_post-attn", self.attn_layer_idx),
                );
                super::diag_norm_f32(
                    ctx.gpu,
                    hc_streams,
                    (n as usize) * (hc_mult as usize) * h,
                    stream,
                    &format!(
                        "V4-prefill L{} hc_post-attn ALL_STREAMS",
                        self.attn_layer_idx
                    ),
                );
            }

            step(&mut prof, "hc_attn_post")?;
            crate::layers::ple::dump::tap_highway(
                ctx.gpu,
                hc_streams,
                model_layer,
                "post_attn",
                num_tokens,
                (hc_mult as usize) * h,
                stream,
            );

            // ── FFN sublayer ──
            ffn_normed = if seam.ran() {
                seam.normed()
            } else {
                self.hc_pre_prefill_site(&hc.ffn, hc, hidden, n, ffn_norm, ctx, stream)?
            };
            if diag_this {
                super::diag_norm(
                    ctx.gpu,
                    hidden,
                    h,
                    stream,
                    &format!("V4-prefill L{} hc_pre-ffn", self.attn_layer_idx),
                );
                super::diag_norm_f32(
                    ctx.gpu,
                    post,
                    (n as usize) * (hc_mult as usize),
                    stream,
                    &format!("V4-prefill L{} post-ffn", self.attn_layer_idx),
                );
                super::diag_norm_f32(
                    ctx.gpu,
                    comb,
                    (n as usize) * (hc_mult as usize) * (hc_mult as usize),
                    stream,
                    &format!("V4-prefill L{} comb-ffn", self.attn_layer_idx),
                );
            }
            Ok(())
        };
        if ffn_overlapped {
            // The overlapped GLM seam already completed this site.
        } else if block_norm {
            collapse()?;
        } else {
            // ATLAS_QWEN4EXP_PREFILL_SP_ROUTE: this rank's rows route first.
            let ffn_row0 = sp.map_or(0, |sp| sp.row0);
            let ffn_mx = if !diag_this {
                self.ffn
                    .w8a8_producer(ctx, normed2, num_tokens, ffn_row0, n as usize)?
            } else {
                None
            };
            let route = |s| sp.map_or(Ok(()), |sp| self.ffn.route_local_rows(normed2, sp, ctx, s));
            crate::layers::qwen4exp_sp_pipe::collapse_and_gather_then(
                sp,
                normed2,
                Some(hidden),
                [n as usize, h],
                ctx,
                stream,
                collapse,
                route,
            )?;
            if let Some(p) = ffn_mx {
                p.finish();
            }
        }

        // Qwen: the FFN site's own `hc_pre` already normed this, exactly as
        // the attention site's did. There is no `post_attention_layernorm` in
        // the checkpoint.
        if block_norm && !ffn_overlapped {
            if !ffn_normed {
                ops::rms_norm(
                    ctx.gpu,
                    self.rms_norm_w_k,
                    hidden,
                    &self.post_attn_norm,
                    local(normed2),
                    n,
                    h as u32,
                    eps,
                    stream,
                )?;
            }
            if let Some(sp) = sp.filter(|_| ffn_gather) {
                sp.all_gather(normed2, h, ctx, stream)?;
            }
        }

        step(&mut prof, "hc_ffn_norm")?;
        let dense_out = match sp {
            Some(sp) => self.ffn.forward_prefill_sp(normed2, sp, ctx, stream),
            None => self
                .ffn
                .forward_prefill(normed2, num_tokens, ctx, stream)
                .map(|()| ctx.buffers.moe_output()),
        }
        .map_err(|e| anyhow::anyhow!("ffn.forward_prefill (HC) failed: {e}"))?;

        step(&mut prof, "ffn")?;
        // A pending MoE output seam (`layers::glm_sp_moe_seam`) runs whole
        // unless this layer leaves its post to the next one too.
        if diag_this || is_last_layer || self.post_ffn_out_norm.is_some() {
            crate::layers::glm_sp_moe_seam::flush(ctx, stream)?;
        }
        if let Some(ref post_norm) = self.post_ffn_out_norm {
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                dense_out,
                post_norm,
                dense_out,
                n,
                h as u32,
                self.post_norm_eps_or(eps),
                stream,
            )?;
        }

        // ATLAS_QWEN4EXP_PREFILL_HC: left to the next layer's collapse
        // (never from the last layer, never under diagnostics). Under SP the
        // pending post holds this rank's rows, which the next layer's
        // collapse runs on too.
        let deferred = !diag_this
            && !is_last_layer
            && ops::qwen4exp_prefill_seam::defer_post(ctx.gpu, hc, dense_out, n, h as u32);
        if !deferred && !crate::layers::glm_sp_moe_seam::defer_post(self.hc_post_k) {
            ops::hc_post_site(
                ctx.gpu,
                self.hc_post_k,
                hc,
                dense_out,
                hc_streams,
                post,
                comb,
                hc_streams,
                n,
                h as u32,
                stream,
            )?;
        }
        if diag_this {
            super::diag_norm_f32(
                ctx.gpu,
                hc_streams,
                h,
                stream,
                &format!("V4-prefill L{} hc_post-ffn", self.attn_layer_idx),
            );
            super::diag_norm_f32(
                ctx.gpu,
                hc_streams,
                (n as usize) * (hc_mult as usize) * h,
                stream,
                &format!(
                    "V4-prefill L{} hc_post-ffn ALL_STREAMS",
                    self.attn_layer_idx
                ),
            );
        }

        step(&mut prof, "hc_ffn_post")?;
        if is_last_layer && let Some(ref head) = hc.head {
            // Under SP: this rank's rows of the contracted `hidden`, which
            // the model all-gathers after the last layer.
            ops::hc_head_site(
                ctx.gpu,
                self.hc_head_k,
                hc_streams,
                head,
                hc,
                local(hidden),
                ctx.buffers.hc_lowrank_scratch(),
                n,
                h as u32,
                eps,
                stream,
            )?;
            if diag_this {
                super::diag_norm(
                    ctx.gpu,
                    hidden,
                    (n as usize) * h,
                    stream,
                    &format!("V4-prefill L{} hc_head", self.attn_layer_idx),
                );
            }
        } else if is_last_layer && ctx.config.model_type == "glm5_next" {
            self.hc_contract_prefill(hc_streams, hidden, n, hc_mult, ctx, stream)?;
        } else if is_last_layer {
            tracing::warn!(
                "V4-prefill L{}: hc_head SKIPPED (no head weights)",
                self.attn_layer_idx
            );
        }

        Ok(())
    }
}
