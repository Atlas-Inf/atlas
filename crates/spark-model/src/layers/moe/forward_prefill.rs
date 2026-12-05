// SPDX-License-Identifier: AGPL-3.0-only

//! MoeLayer::forward_prefill.

use super::*;

impl MoeLayer {
    /// N-token prefill via grouped GEMM: sort-by-expert → tensor-core GEMM per expert.
    ///
    /// Each expert's weight matrix is loaded once (not per-token), cutting LPDDR5X
    /// reads from ~6 GB (GEMV) to ~150 MB (grouped GEMM) at N=1024.
    ///
    /// Pipeline: gate → topK → sort → grouped gate/up GEMM → SiLU → grouped down GEMM
    ///           → unpermute + weighted reduce → shared expert blend.
    /// Shared expert uses checkpoint-native BF16 when installed, otherwise W4A16.
    #[allow(unused_assignments)]
    pub fn forward_prefill(
        &self,
        input: DevicePtr, // [num_tokens, H] BF16 — normed MoE input
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.try_forward_exl3(input, num_tokens, ctx, stream)? {
            return Ok(());
        }
        self.forward_prefill_impl(input, num_tokens, ctx, stream, false)
    }

    /// Internal entry used by the exact GLM K=5 verifier to leave the shared
    /// expert blend for the immediately following hyperconnection post-step.
    /// Normal prefill and every other model always pass `false` through the
    /// public wrapper above.
    #[allow(unused_assignments)]
    pub(super) fn forward_prefill_mode(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
        defer_shared_hc: bool,
    ) -> Result<()> {
        // ATLAS_GLM_FP4L_DECODE_A16: a prompt chunk with verify rows runs
        // each half on its own lane; decode and verify rows take W4A16 (BF16
        // activations), as the reference's non-prompt rows.
        if self.forward_prefill_mixed(input, num_tokens, ctx, stream, defer_shared_hc)? {
            return Ok(());
        }
        let _a16 = super::decode_a16::A16Scope::enter(self.a16_stream_fits(
            num_tokens as u32,
            ctx.config.hidden_size as u32,
            ctx.config.routed_inter_local() as u32,
        ));
        if super::decode_a16::A16Scope::lane() == super::decode_a16::Activations::A16Grouped
            && ctx
                .gpu
                .op_cache()
                .first_shape("moe:decode_a16_grouped", num_tokens as u32, 0, 0)
        {
            tracing::info!(
                "ATLAS_GLM_FP4L_DECODE_A16: rows={num_tokens} on the grouped W4A16 path (the stream twins do not take them)"
            );
        }
        self.btile_input_guard(input, num_tokens, ctx, stream)?;
        anyhow::ensure!(
            !self.btile_storage.is_published() || self.nvfp4_prequant_moe,
            "B-tile BF16 grouped reader unsupported"
        );
        // Native-HIP (gfx1151) has NO ported grouped-GEMM MoE path:
        // moe_fp8_grouped_gemm is a compile stub (kernels/strix-hip/.../
        // moe_fp8_grouped_gemm.cu writes nothing) and the grouped prefill
        // pipeline launches additional kernels that are null on the HIP module
        // set → cuLaunchKernel hipErrorInvalidHandle at layer 0 for any prefill
        // chunk >64 tokens. forward_batched is the correct, complete per-token
        // path (its kernels are all bit-exact-verified on HIP) — route there for
        // ALL token counts on atlas_hip. SCALE keeps grouped (its symlinked
        // grouped GEMM is real via PTX-recompile); NVIDIA byte-unchanged.
        //
        // EXCEPTION: the FP8 routed grouped GEMM (moe_fp8_grouped_gemm) has now
        // been ported to HIP WMMA (kernels/strix-hip/common/moe_fp8_grouped_gemm.cu
        // — weight-stationary per-expert, register-prefetch double-buffered, two-
        // level FP32 block-scale accumulation matching the GB10/oracle numerics),
        // so long FP8 prefills (>64 tokens) take the grouped path on atlas_hip too
        // — amortizing the ~50 GB/layer per-token weight re-streaming of
        // forward_batched. The BF16-dequant grouped GEMM is NOT ported (its
        // strix-hip kernel is still absent), so its branch stays HIP-batched.
        let hip_force_batched = cfg!(atlas_hip);
        // FP8 grouped path is HIP-ready (kernel ported); do not force-batch it.
        let hip_force_batched_fp8 = false;

        // Feature-1 MoE LoRA: the router/expert fold is wired into ALL THREE
        // grouped prefill bodies (nvfp4 below, bf16 in forward_prefill_bf16, fp8 in
        // forward_prefill_fp8) — they write the same sorted BF16 `expert_down_out`,
        // so one device kernel (`moe_lora_grouped_down`) folds every base. The
        // SHORT-prefill / missing-grouped-kernel / HIP-forced fallback to
        // `forward_batched` is NO LONGER uncovered (SOLID Incr-4): it folds the
        // routed-expert gate/up + down delta PER TOKEN via
        // `apply_expert_lora_decode_{gateup,down}`. A prefill `ForwardContext`
        // always carries `moe_row_adapter == NULL` (only batched DECODE uploads a
        // per-row map), so those hooks take the single-active fallback — the
        // request-granularity `moe_route_gate` folds all `top_k` slots of every
        // token, which is exactly `num_tokens` independent replays of the C=1
        // decode fold (GPU-validated bit-clean). Hence NO refuse here: a
        // single-active short prefill folds correctly, a base/non-active request
        // (`Skip`) folds nothing and stays byte-identical, and the requests that
        // still cannot be served refuse downstream in `forward_batched` at the
        // correct granularity — the router (`mlp.gate`) delta now folds on the
        // batched path via `apply_router_lora_batched` (SOLID Incr-4), and
        // mixed/packed or non-active adapters refuse via `moe_route_gate` `Refuse`.
        // (The device per-row prefill map for a MIXED short-prefill batch is the
        // Incr-3 follow-up: `build_moe_row_adapter_host`, still refused for now.)

        // BF16 experts (FP8-dequant-on-load path): same dispatch shape as
        // FP8 — grouped GEMM for long prefills, fused per-token for short.
        if self.bf16_gate_weight_ptrs.is_some() {
            if self.moe_bf16_grouped_gemm_k.0 != 0 && num_tokens > 64 && !hip_force_batched {
                return self.forward_prefill_bf16(input, num_tokens, ctx, stream);
            }
            return self.forward_batched(input, num_tokens, ctx, stream);
        }

        // FP8 experts: use grouped GEMM for long prefills (>64 tokens). For
        // short prefills (2..=64 tokens, e.g. warm prefix-cache replay tails
        // and short prompts), route through persistent FP8 TC3 `forward_rows`
        // when eligible instead of serial per-token GEMV (`forward_batched`).
        if self.fp8_gate_weight_ptrs.is_some() {
            if self.moe_fp8_grouped_gemm_k.0 != 0 && num_tokens > 64 && !hip_force_batched_fp8 {
                return self.forward_prefill_fp8(input, num_tokens, ctx, stream);
            }
            if num_tokens >= 2
                && self.rows_pair_eligible(num_tokens, ctx)
                && self
                    .forward_rows(input, num_tokens, None, ctx, stream)?
                    .is_some()
            {
                return Ok(());
            }
            return self.forward_batched(input, num_tokens, ctx, stream);
        }

        // NVFP4 experts on native HIP: below ATLAS_HIP_MOE_GROUPED_MIN_TOKENS
        // route to the per-token batched path, like the bf16/fp8 arms above.
        // cfg gate: NVIDIA byte-unchanged.
        //
        // Default 256. It was 1024, from a winbox crossover (2026-09-20) taken when
        // a grouped call cost ~15 ms nearly flat in N; #155's F16 grouped twins made
        // it cheap, and the per-token path then cost ~7 s for one 423-row chunk
        // (one warm agent turn). Cold TTFT, Flash-Next NVFP4, framework gfx1151
        // Linux, 2026-10-27 (f46), 1024 -> 256: 470 tok 8.36 -> 1.06 s, 649 tok
        // 11.61 -> 1.30 s; 1035 / 1676 tok unchanged.
        // Why not lower: 64 also wins below 256 tokens (132 tok 2.50 -> 0.81 s) but
        // its agentic-webserver runs scored 45/50 and 47/50 webserver_ok, every
        // failure "no Cargo.toml was written" (f47, f53), against 50/50 at 1024
        // (f51). 256 scored 49/50 / 50/50 with no such failure, Sigma wall
        // 15,441 -> 13,049 s and median TTFT 5.08 -> 3.65 s (f57).
        if cfg!(atlas_hip) {
            static HIP_NVFP4_GROUPED_MIN_TOKENS: std::sync::OnceLock<usize> =
                std::sync::OnceLock::new();
            // Unit tests drive this dispatch through a recording backend and
            // assert the grouped path (the GB10 dispatch); the production
            // threshold is a serving choice measured on hardware, so under
            // cfg(test) the default is 1 (the env var still overrides). With
            // 1024, six GLM MoE tests failed or hung on HIP builds.
            let min = *HIP_NVFP4_GROUPED_MIN_TOKENS.get_or_init(|| {
                std::env::var("ATLAS_HIP_MOE_GROUPED_MIN_TOKENS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(if cfg!(test) { 1 } else { 256 })
            });
            if num_tokens < min {
                return self.forward_batched(input, num_tokens, ctx, stream);
            }
        }

        self.forward_prefill_grouped(input, num_tokens, defer_shared_hc, ctx, stream)
    }

    /// ATLAS_HIP_MOE_ROWS_GROUPED_MIN (default 12, `0` = off): the row count
    /// at which `forward_rows` on native HIP hands the batch to the grouped
    /// prefill body — every active expert read once instead of once per
    /// 8-row lane. `.max(9)` keeps plain C1–C8 decode and the K=2 verify
    /// arms on their proven paths byte-for-byte.
    fn hip_rows_grouped_min() -> usize {
        static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN.get_or_init(
            || match std::env::var("ATLAS_HIP_MOE_ROWS_GROUPED_MIN").as_deref() {
                Ok("0") => usize::MAX,
                Ok(v) => v.parse().unwrap_or(12).max(9),
                Err(_) => 12,
            },
        )
    }

    /// Whether a wide `forward_rows` batch on native HIP takes the grouped
    /// prefill body instead of the per-8-row lanes: only the NVFP4/F16
    /// grouped twins with none of the hooks the row lanes cover, and no EP
    /// (`forward_rows`' own reduce tail is skipped by the early return).
    pub(super) fn rows_grouped_eligible(&self, rows: usize, ctx: &ForwardContext) -> bool {
        cfg!(atlas_hip)
            && rows >= Self::hip_rows_grouped_min()
            && !self.rows_pair_eligible(rows, ctx)
            && self.bf16_gate_weight_ptrs.is_none()
            && self.fp8_gate_weight_ptrs.is_none()
            && self.moe_f16_prefill
            && !self.btile_storage.is_published()
            && !self.nvfp4_mmq_layout
            && self.lora.is_none()
            && self.pre_expert_norm.is_none()
            && self.weights.router_pre_norm.is_none()
            && self.tid2eid_dev.is_none()
            && self.correction_bias_dev.is_none()
            && ctx.comm.is_none()
    }

    /// The grouped-GEMM prefill body: transpose → shared expert → route and
    /// sort → grouped gate/up → SiLU → grouped down → unpermute + blend.
    /// `forward_prefill_mode` lands here after its early arms; `forward_rows`
    /// reaches it via `rows_grouped_eligible` (always `defer_shared_hc`
    /// false there — the GLM K=5 deferral is prefill-only).
    #[allow(unused_assignments)]
    pub(super) fn forward_prefill_grouped(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        defer_shared_hc: bool,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // Lazy down_proj transpose: synchronous on the compute stream.
        // (See `kick_off_lazy_transpose` for an attempted overlap path
        // that regressed by 30 % on GB10 — SM contention dominated the
        // overlap savings, so the synchronous path is the shipped one.)
        let _t_xpose = if ctx.profile && self.down_t_scratch_packed.is_some() {
            ctx.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        self.transpose_down_into_scratch(ctx, stream)?;
        if let Some(t0) = _t_xpose {
            ctx.gpu.synchronize(stream)?;
            tracing::info!(
                "  MoE prefill [lazy_transpose_down] N={}: {}µs",
                num_tokens,
                t0.elapsed().as_micros(),
            );
        }

        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.routed_inter_local() as u32;
        let shared_inter = ctx.config.shared_expert_intermediate_size as u32;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok as u32;
        let n = num_tokens as u32;
        let total_expanded = n * top_k;

        // Profile helper macro
        #[allow(unused_macros)]
        macro_rules! prof {
            ($label:expr) => {
                if ctx.profile {
                    ctx.gpu.synchronize(stream)?;
                    let _t = std::time::Instant::now();
                    tracing::info!("  MoE prefill [{}] N={}", $label, num_tokens);
                }
            };
        }
        #[allow(unused_assignments)]
        let mut t0 = if ctx.profile {
            ctx.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else if num_tokens >= 2000
            && std::env::var("ATLAS_QWEN4EXP_PREFILL_PROF").as_deref() == Ok("1")
            && {
                static L: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(30);
                L.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0
            }
        {
            ctx.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        macro_rules! prof_step {
            ($label:expr) => {
                if let Some(t) = t0.take() {
                    ctx.gpu.synchronize(stream)?;
                    let elapsed = t.elapsed().as_micros();
                    tracing::info!("  MoE prefill [{}] N={}: {}µs", $label, num_tokens, elapsed);
                    t0 = Some(std::time::Instant::now());
                }
            };
        }

        // ── Shared expert ──
        // Shared expert only reads `input` and writes to separate buffers
        // (ssm_deinterleaved, ssm_qkvz, attn_output) — no data conflict
        // with the routed expert path.  In profile mode, run sequentially
        // on the default stream for accurate per-step timing.
        //
        // Skip entirely when shared_inter == 0 (models without a shared expert,
        // e.g. Qwen3-VL-30B which has no shared_expert_intermediate_size).
        // Launching kernels with N=0 produces CUDA_ERROR_INVALID_VALUE (grid.x=0).
        let has_shared = shared_inter > 0;
        let is_ep_prefill = ctx.comm.is_some() && ctx.config.ep_world_size > 1;
        let defer_shared_hc = defer_shared_hc
            && !crate::layers::canonical_verify::enabled()
            && has_shared
            && is_ep_prefill
            && num_tokens == 5
            && ctx.config.model_type == "glm5_next";
        // Overlapping shared and routed GEMMs regresses on unified-memory GB10
        // because both streams compete for LPDDR5X bandwidth. In EP mode there
        // is a better pairing: defer the shared GEMMs until routed work is done,
        // then overlap them with the routed-output NCCL all-reduce. Keep graph
        // capture and profiling sequential; both require deterministic stream
        // ownership/timing.
        // Sequence-parallel prefill (`layers::glm_sp`): routed experts run every
        // row; the shared expert and its blend run only this rank's rows, and
        // the EP all-reduce becomes a reduce-scatter into them.
        let sp = crate::layers::glm_sp::current()
            .filter(|sp| is_ep_prefill && num_tokens == sp.total())
            .map(|sp| self.q38_sp_rows(sp, h, shared_inter, ctx));
        // `full_shared` (qwen4_exp): every row, as unsplit; only the blend
        // takes the local rows (`forward_prefill_finish`).
        let (shared_in, shared_n) = match sp {
            Some(sp) if !sp.full_shared => (sp.local(input, h as usize), sp.rows as u32),
            _ => (input, n),
        };
        // Not in a packed prefill (`glm_packed_scope`): a choice made from the
        // pass height, kept off so a lone prompt and a pack run alike.
        // An MXFP8 shared expert under EP is this rank's slice
        // (`shared_mxfp8.rs`): its partial over every row joins the routed sum
        // before the reduce (`split`).
        let mx_split = has_shared && is_ep_prefill && self.shared_joins_reduce();
        let overlap_shared_reduce = has_shared
            && is_ep_prefill
            && !crate::layers::glm_packed_scope::active()
            && !mx_split
            && num_tokens > 64
            && !ctx.graph_capture
            && !ctx.profile
            && forward_pair_shared::shared_reduce_overlap_requested();

        // `ATLAS_GLM_SHARED_TP_SPLIT=1`: with rows replicated on both ranks
        // (decode / verify), each rank computes half the shared expert's
        // intermediate columns and blends that partial before the EP
        // all-reduce, which sums the halves; each rank reads half the weights.
        let split_eligible = has_shared
            && !crate::layers::glm_packed_scope::active()
            && is_ep_prefill
            && sp.is_none()
            && !overlap_shared_reduce
            && !defer_shared_hc;
        // ATLAS_GLM_FP4L_SHARED_FP8: the native split on the FP8 block twins.
        let native_split = split_eligible && self.shared_native_split_ready(ctx, n, shared_inter);
        let split = mx_split
            || native_split
            || (split_eligible && self.shared_native.is_none() && self.shared_split_ready(ctx, n));
        // Under SP with the reduce-scatter pipe, the shared expert of this
        // rank's rows runs while that exchange is on the wire
        // (`forward_prefill_finish`, `defer_shared_to_rs`).
        let defer_shared =
            !split && self.defer_shared_to_rs(sp, has_shared, overlap_shared_reduce, h, ctx);
        if mx_split {
            // Every row (an SP chunk's too): the slice's partial of each.
            self.run_shared_expert_prefill(input, n, h, shared_inter, stream, stream, false, ctx)?;
        } else if native_split {
            let touch = self.router_touch(n, h, inter, ctx);
            self.run_shared_native_split(input, n, h, shared_inter, touch, ctx, stream)?;
        } else if split {
            self.run_shared_split(input, n, h, shared_inter, ctx, stream)?;
        } else if has_shared && !overlap_shared_reduce && !defer_shared {
            self.run_shared_expert_prefill(
                shared_in,
                shared_n,
                h,
                shared_inter,
                stream,
                stream,
                false,
                ctx,
            )?;
        }
        prof_step!("shared_expert");

        // ── Routed expert path on default stream ──

        // ATLAS_GLM_DET_TRACE stages before routing (the rest are in forward_prefill_finish).
        let det = crate::det_trace::on_stream(ctx.gpu, stream);
        let row = h as usize * 2;
        det.tap("moe_in", input, (0, num_tokens), row);
        // 1-3. Router GEMM, top-k, sort by expert (route_fuse.rs), or under
        // the four-rank chain's quant gather, this rank's rows routed and quantized,
        // then gathered (sp_quant_gather.rs).
        let quant_gather = crate::layers::glm_sp::current()
            .filter(|&sp| num_tokens == sp.total() && self.sp_quant_gather(sp, ctx));
        let routes = match quant_gather {
            Some(sp) => self.route_sp_quantized(input, sp, ctx, stream)?,
            None => self.route_and_sort(input, [n, h, inter], det, ctx, stream)?,
        };
        let super::route_fuse::Routes {
            indices: indices_dev,
            weights: weights_dev,
            sorted_token_ids,
            expert_offsets,
            token_to_perm,
            prerouted,
        } = routes;
        prof_step!("route");

        // 3.5. Pre-expert norm: norm the input for expert dispatch (Gemma-4 26B).
        // Router already used the raw input for routing; now norm for experts.
        // IMPORTANT: write to scratch (ssm_deinterleaved), NOT in-place — `input` is
        // the residual and must be preserved for the subsequent residual add.
        let expert_input = if let Some(ref norm_w) = self.pre_expert_norm {
            let normed_buf = ctx.buffers.ssm_deinterleaved();
            let n_tokens = num_tokens as u32;
            let eps = ctx.config.rms_norm_eps as f32;
            ops::rms_norm(
                ctx.gpu,
                self.pre_expert_norm_k,
                input,
                norm_w,
                normed_buf,
                n_tokens,
                h,
                eps,
                stream,
            )?;
            normed_buf
        } else {
            input
        };
        prof_step!("pre_expert_norm");

        // 4-6. Routed grouped-GEMM phase (grid sizing → grouped gate+up
        // GEMM → SiLU → grouped down GEMM). Hoisted to forward_prefill_routed.rs
        // to keep this file under the 500 LoC cap; behavior identical.
        let e4m3_scales = self.run_routed_grouped_gemm(
            expert_input,
            expert_offsets,
            sorted_token_ids,
            n,
            h,
            inter,
            num_experts,
            top_k,
            num_tokens,
            num_experts as usize,
            prerouted,
            quant_gather.is_some(),
            &mut t0,
            ctx,
            stream,
        )?;
        let expert_down_out = ctx.buffers.expert_down_out();
        self.forward_prefill_finish(
            input,
            expert_down_out,
            expert_offsets,
            sorted_token_ids,
            total_expanded,
            token_to_perm,
            indices_dev,
            weights_dev,
            h,
            n,
            top_k,
            num_tokens,
            has_shared,
            false,
            sp,
            split,
            overlap_shared_reduce,
            shared_in,
            shared_n,
            defer_shared_hc,
            e4m3_scales,
            ctx,
            stream,
        )?;

        Ok(())
    }
}
