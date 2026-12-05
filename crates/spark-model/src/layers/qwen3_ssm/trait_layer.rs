// SPDX-License-Identifier: AGPL-3.0-only

//! `TransformerLayer` impl for [`Qwen3SsmLayer`] — the trait surface that
//! forwards into the `trait_*` sibling modules holding the actual phases.
//! Split out of `mod.rs` to keep it under the 500-LoC cap.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::PagedKvCache;

use super::Qwen3SsmLayer;
use crate::layer::{ForwardContext, GdnPrefillBuffers, LayerState, TransformerLayer};

impl TransformerLayer for Qwen3SsmLayer {
    fn gdn_commit_kernel(&self) -> spark_runtime::gpu::KernelHandle {
        self.gdn_commit_k
    }

    fn gdn_deferred_wyn(
        &self,
        levers: &crate::layers::ops::ModelLevers,
        num_tokens: usize,
    ) -> bool {
        // Mirrors the conditions every wyN arm checks before dispatching
        // (verify-exact bypasses the arm entirely; wyN has no FP16-h-state
        // twin). The intermediates-layout requirement is per-SEQUENCE and
        // checked by the caller (`SsmLayerState::h_inter_pool_layout`).
        !super::verify_exact_for(levers)
            && !super::ssm_h_fp16_enabled()
            && self.wyn_kernel(num_tokens, levers.gdn_wyn).is_some()
            && Self::gdn_defer_active(
                levers.gdn_deferred_commit,
                num_tokens,
                if (5..=16).contains(&num_tokens) {
                    self.gdn_wyn_defer_k[num_tokens - 5]
                } else {
                    spark_runtime::gpu::KernelHandle(0)
                },
                self.gdn_commit_k,
            )
    }

    fn gdn_exact_defer(
        &self,
        gpu: &dyn GpuBackend,
        levers: &crate::layers::ops::ModelLevers,
        config: &atlas_core::config::ModelConfig,
        num_tokens: usize,
    ) -> bool {
        self.exact_defer_arm(gpu, levers, config, num_tokens)
            || self.q38_defer_arm(gpu, levers, config, num_tokens)
    }

    fn gdn_conv_weight(&self) -> DevicePtr {
        self.ssm.conv1d.weight
    }

    // ── MoE layout transposes ───────────────────────────────────────────
    // qwen4_exp is 36 gated-delta-net layers + 12 full-attention layers, and
    // EVERY one of them carries a 512-expert MoE block. Only
    // `Qwen3AttentionLayer` used to override these, and the trait defaults are
    // `Ok(())` -- a SILENT no-op -- so the factory transpose pass built the
    // `_t` tables for 12 of 48 layers and skipped 36 with no log line.
    //
    // Measured before this fix (nsys, unified layout on): the transposed
    // kernels ran exactly 24 gate_up + 24 down = 12 layers x 2, while the
    // untransposed `moe_w4a16_grouped_gemm_ptrtable` still took 216 launches
    // and 38% of GPU time. TTFT barely moved because 75% of the MoE work never
    // left the slow path.
    //
    // All five are forwarded so every m2_setup tier (full / gate_up+scratch /
    // unified / hybrid) reaches the SSM layers, not just the one we happen to
    // run today.

    fn transpose_moe_for_prefill(
        &mut self,
        gpu: &dyn GpuBackend,
        config: &atlas_core::config::ModelConfig,
    ) -> Result<()> {
        if let crate::layers::FfnComponent::Moe(moe) = &mut self.ffn {
            moe.transpose_for_prefill(gpu, config)?;
        }
        Ok(())
    }

    fn transpose_moe_gate_up_for_prefill(
        &mut self,
        gpu: &dyn GpuBackend,
        config: &atlas_core::config::ModelConfig,
    ) -> Result<()> {
        if let crate::layers::FfnComponent::Moe(moe) = &mut self.ffn {
            moe.transpose_gate_up_for_prefill(gpu, config)?;
        }
        Ok(())
    }

    fn set_moe_down_transpose_scratch(
        &mut self,
        scratch_packed: DevicePtr,
        scratch_scale: DevicePtr,
        packed_ptrs_t: DevicePtr,
        scale_ptrs_t: DevicePtr,
    ) {
        if let crate::layers::FfnComponent::Moe(moe) = &mut self.ffn {
            moe.set_down_transpose_scratch(
                scratch_packed,
                scratch_scale,
                packed_ptrs_t,
                scale_ptrs_t,
            );
        }
    }

    fn transpose_moe_for_prefill_unified(
        &mut self,
        gpu: &dyn GpuBackend,
        config: &atlas_core::config::ModelConfig,
    ) -> Result<Vec<DevicePtr>> {
        if let crate::layers::FfnComponent::Moe(moe) = &mut self.ffn {
            return moe.transpose_for_prefill_unified(gpu, config);
        }
        Ok(Vec::new())
    }

    fn transpose_moe_for_prefill_hybrid(
        &mut self,
        gpu: &dyn GpuBackend,
        config: &atlas_core::config::ModelConfig,
    ) -> Result<()> {
        if let crate::layers::FfnComponent::Moe(moe) = &mut self.ffn {
            moe.transpose_for_prefill_hybrid(gpu, config)?;
        }
        Ok(())
    }

    /// Downcast hook so the LoRA install walk can reach this layer's MoE FFN
    /// (Feature-1: routed-expert/router deltas exist on GDN layers too).
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    /// PLE's host half (hash + NVMe fault-in + slot upload), hoisted before
    /// graph replay/capture. No-op on the 47 layers without a PLE site.
    fn decode_prestage(
        &self,
        token: u32,
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        if let Some(ple) = self.ple.as_ref() {
            let st = ple_seq_state(ple, state, gpu)?;
            ple.prestage(st, &[token], gpu, stream)?;
        }
        Ok(())
    }

    fn verify_prestage(
        &self,
        tokens: &[u32],
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        if let Some(ple) = self.ple.as_ref() {
            let st = ple_seq_state(ple, state, gpu)?;
            ple.prestage(st, tokens, gpu, stream)?;
        }
        Ok(())
    }

    /// PLE's prefill-side NVMe warm — the row ids are known once the prompt
    /// exists, so the cache starts filling while the earlier chunks compute.
    /// No-op on the 47 layers without a PLE site.
    fn prefill_warm(
        &self,
        prompt: &[u32],
        from: usize,
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
    ) -> Result<()> {
        if let Some(ple) = self.ple.as_ref() {
            let st = ple_seq_state(ple, state, gpu)?;
            ple.prefill_warm(st, prompt, from)?;
        }
        Ok(())
    }

    fn has_aux_state(&self) -> bool {
        self.ple.is_some()
    }

    /// K=2 and K=3 are the verify widths this layer's mHC batched decode
    /// actually has MoE arms for (`forward_k2`/`forward_k3`); K=4..8 goes
    /// through `try_forward_km`, which is dense-only, and a dense FFN can
    /// also fall back to `forward_prefill` at any K. So a 512-expert MoE
    /// under the highway tops out at K=3 — two drafts. Off the highway the
    /// batched path stages per row and nothing here bounds it.
    ///
    /// Reported rather than discovered: `trait_decode_batched_hc` bails on
    /// an unservable K, and that bail reaches the scheduler as a verify
    /// error, which finishes the request. `--num-drafts 3` on this model
    /// used to kill every request after one token that way.
    fn verify_max_drafts(&self) -> Option<usize> {
        if self.hc.is_none() || self.ffn.is_dense() {
            return None;
        }
        // The ceiling this returns is already tunable: `ATLAS_MTP_MAX_DRAFTS`
        // below (default 1 = two verify rows) lifts it without a rebuild, and
        // the scheduler's own `--num-drafts` / `ATLAS_MTP_K_LADDER` decide how
        // many drafts are actually proposed. So the only thing that ever made
        // K>=4 unreachable was the MoE arm refusing the width — see
        // `trait_decode_batched_hc`, which now routes K=4..8 through
        // `forward_batched` instead of bailing. A verify error there finishes
        // the request, so the previous refusal silently truncated answers
        // rather than merely speculating less.
        //
        // Everything below this line was measured on ONE GB10 with 256-TOKEN
        // COMPLETIONS. That regime is where the ceiling came from: `fwd` grows
        // +29.78 ms from K=2 to K=3 there, out of a 786.9 us/layer verify, and
        // that growth is what made K=3 lose. At long context the forward
        // instead measures flat in row count (`fwd` ~= 106 ms at both 3 and 12
        // rows), so the row penalty that decided that comparison is the part
        // least likely to transfer. Re-measure on the target workload before
        // treating any of it as a recommendation.
        // ONE draft (K=2 verify rows), not two. Two reasons, both measured on
        // one GB10 with 256-token completions, agg tok/s:
        //
        //   arm        C=1     C=2    tok/step  greedy text vs plain decode
        //   base      17.74   26.93     1.000   (reference)
        //   K=2       21.73   25.39     1.774   IDENTICAL
        //   K=3       20.16   24.92     2.420   DIFFERS
        //
        // 1. K=3 IS SLOWER. Acceptance genuinely improves — 1.774 -> 2.420
        //    tokens per step, and 2.504 with the gate forced — but the third
        //    verify row costs more than the extra 0.65 tokens buys. This holds
        //    after the small-M MoE substitution that cut the verify's dominant
        //    term 14x, so it is not the MoE.
        //
        // 2. K=3 IS NOT OUTPUT-EXACT as it stands. At temperature 0
        //    speculation must be indistinguishable from serial decode. K=2
        //    reproduces it byte for byte; K=3 does not. Localized to ONE row
        //    of the stream-row selection (`Model::select_mtp_stream_row`) by
        //    `ATLAS_MTP_STREAM_ROW_MAX`, two prompts, sha of the completion:
        //
        //      arm                        exact   p1      tok/step
        //      rows 0,1,2 (as shipped)     NO     0.795     2.402
        //      row 1 only                  yes    0.603     2.069
        //      no selection at all         yes    0.576     2.017
        //      K=2                         yes    0.843     1.843
        //
        //    Dropping ONLY row 2 restores exactness, so this is not a general
        //    draft-invariance problem — row 2's copy specifically is wrong.
        //    (`ATLAS_QWEN4EXP_HC_SMALL_M_FFN=0` still diverges, so the MoE
        //    substitution is exonerated.) The selection is what lifted K=2
        //    acceptance 0.69 -> 0.83: right for the row it was validated on,
        //    wrong for row 2.
        //
        // AND FIXING ROW 2 WOULD NOT CHANGE THE ANSWER, which is why the clamp
        // is here rather than a TODO. The exact K=3 was benched:
        //
        //      arm                        C=1     C=2
        //      K=3 exact (row 1 only)    16.91   22.88
        //      K=3 as shipped (inexact)  20.16   24.92
        //      K=2                       21.67   25.41
        //
        // K=2 wins on throughput against BOTH, including against a K=3 with
        // strictly better tokens/step. The extra verify row costs more than
        // the extra tokens return on this model, so the acceptance gain is
        // real and irrelevant.
        //
        // HOW MUCH MORE ACCEPTANCE WOULD K=3 NEED? At its measured step cost
        // (119.1 ms vs K=2's 85.0 ms) K=3 must reach 2.582 tokens/step to TIE
        // K=2. Under 1 + p + p^2 that is a per-draft acceptance of
        //
        //     p = 0.853
        //
        // and K=2's own measured first-draft acceptance is p1 = 0.843. So a
        // perfect row-2 fix — one lifting K=3's drafting all the way to K=2's
        // quality — lands at 2.554 tok/step, 21.43 tok/s, still under K=2's
        // 21.67. K=3 would have to draft BETTER than K=2 does merely to draw.
        // And 1 + p + p^2 is optimistic: it assumes the second draft position
        // accepts at the first's rate, when later positions always accept
        // less, so the real requirement is higher still.
        //
        // WHY THE THIRD ROW COSTS WHAT IT DOES — MEASURED, and NOT the expert
        // union this comment used to blame. That story predicted the verify FFN
        // would scale with the union of activated experts,
        // 512*(1-(1-10/512)^R): 19.8 experts at R=2, 29.4 at R=3, ratio 1.485.
        // Profiling the verify (`ATLAS_QWEN4EXP_VERIFY_PROF=1`, mean us per
        // layer call) says otherwise:
        //
        //     stage          K=2      K=3     ratio
        //     moe          287.6    374.1     1.30
        //     hc_pre_attn  184.9    184.5     1.00
        //     hc_pre_ffn   183.8    184.5     1.00
        //     gdn_block     16.8     17.0     1.01
        //     TOTAL        698.9    786.9     1.126
        //
        // MoE scales 1.30x, not 1.485x, and the whole SSM verify only 1.126x —
        // BELOW the 1.354 token ratio. On the SSM half alone K=3 would win.
        //
        // WHERE IT ACTUALLY GOES (`ATLAS_MTP_TIMING=1`, per step):
        //
        //     phase        K=2       K=3       delta
        //     fwd        73.54 ms  103.32 ms  +29.78   (90% of it)
        //     propose     3.64 ms    7.27 ms   +3.63   (the 2nd draft pass)
        //     d2h         1.98 ms    1.67 ms   -0.31
        //     step_mtp   80.01 ms  113.07 ms  +33.06
        //
        // and the 36 SSM layers are only +3.17 ms of that +29.78 forward. So
        // +26.6 ms — 80% of the whole K=3 penalty — is the NON-SSM half of the
        // forward: 12 attention layers, the LM head over 3 rows instead of 2,
        // and the embedding. That half scales 1.55x where the SSM half scales
        // 1.126x, and nothing here explains why yet.
        //
        // ★ CORRECTION — THE "PER-ROW ATTENTION" STORY WAS READ FROM THE WRONG
        // FILE, and everything built on it below the line is withdrawn.
        //
        // `verify_a.rs::decode_verify_dispatch` does run the full-attention
        // layers `for t in 0..k`, and that is what I attributed K=3's cost to.
        // But K=3 does NOT go through it. It goes through
        // `verify_c.rs::decode_verify_graphed_k3_dispatch`, which batches the
        // attention layers across the verify rows already:
        //
        //     // k ROWS of ONE sequence, not k sequences: per-sequence
        //     // aux state (the QSA indexer) must advance once per row
        //     // against this sequence's own state. See `decode_multi_seq_rows`.
        //     layer.decode_multi_seq_rows(hidden, residual, k, ...)
        //
        // So there is NO per-row attention duplication in the K=3 path, the
        // +8.2 ms attributed to it does not exist, and the "12-of-48 layers"
        // framing is wrong. It also explains the batched-verify null result
        // trivially — attention was already batched, so relaxing five gates to
        // reach `decode_verify_batched_dispatch` could not have changed it —
        // and it explains the 64 equal call counts: that probe sits in
        // `decode_inner_hc`, the SINGLE-TOKEN path, which the verify does not
        // use. It was never measuring the verify.
        //
        // WHAT SURVIVES, all directly measured:
        //
        //     K=2 step 80.01 ms @ 1.715 tok/step | K=3 113.07 @ 2.323
        //     token ratio 1.3545 -> break-even 108.38 ms -> SHORT BY 4.69 ms
        //
        //     +3.2 ms   36 SSM verify layers   (VERIFY_PROF, 698.9 -> 786.9 us)
        //     +3.6 ms   drafter second propose (MTP_TIMING, 3.64 -> 7.27 ms)
        //     +26.3 ms  everything else in the forward — UNATTRIBUTED
        //
        // The unattributed term is now larger, not smaller, than when this
        // comment claimed to have explained it. It is not the expert union
        // (MoE scales 1.30x, measured), not per-row attention (does not
        // happen), and not the drafter (timed). Nobody should propose a fifth
        // THE TAIL IS RULED OUT. A probe inside `verify_c`'s own forward gives,
        // per K=3 verify, norm 9 us / lm_head 1508 us / argmax 289 us — about
        // 1.8 ms total, matching the ~3.17 ms roofline figure the batched
        // NVFP4 GEMV is documented at, and far too small to be the +26.3 ms.
        // So it is not the LM head, not the argmax, and not the final norm.
        //
        // The same probe read `layers=0us`, which is not a measurement but a
        // broken bucket — the layer-loop accumulator never fired — and an
        // earlier arrangement of it reported an 84 ms "tail" that was purely a
        // bucket-boundary artifact, its last accumulator absorbing everything
        // unbucketed. Both readings were discarded and the probe reverted
        // rather than left in tree producing plausible-looking wrong numbers.
        //
        // So: +26.3 ms of K=3's +33.1 ms step is still unattributed, and the
        // list of things it is NOT is now expert-union bandwidth, per-row
        // weight re-streaming, per-row layer re-execution, a 12-of-48 batching
        // gap, and the lm_head/argmax tail. Whoever picks this up should
        // instrument `verify_c`'s layer loop with a bucket that is verified to
        // fire before trusting anything it prints.
        //
        // FOUR mechanisms have now been asserted in this file and refuted:
        // expert-union bandwidth, per-row weight re-streaming, per-row layer
        // re-execution, and a 12-of-48 batching gap. Three were refuted by
        // measurement and this one by reading the right file. That record is
        // the most useful thing here.
        //
        // The batched-verify experiment was reverted; the diagnostics it needed
        // (`ATLAS_QWEN4EXP_VERIFY_PROF`, `ATLAS_QWEN4EXP_ATTN_PROF`,
        // `ATLAS_MTP_MAX_DRAFTS`, the K=3 stepper's timing records) are kept.
        Some(
            std::env::var("ATLAS_MTP_MAX_DRAFTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(1),
        )
    }

    fn rollback_aux_verify(
        &self,
        state: &mut dyn LayerState,
        num_accepted: usize,
        k: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let Some(ple) = self.ple.as_ref() else {
            return Ok(());
        };
        let Some(ssm) = state
            .as_any_mut()
            .downcast_mut::<crate::layer::SsmLayerState>()
        else {
            return Ok(());
        };
        if let Some(st) = ssm.ple.as_mut() {
            ple.rollback_verify(st, num_accepted, k, gpu, stream)?;
        }
        Ok(())
    }

    /// PLE's per-seq host hash on the hc multi-seq decode path is
    /// capture-illegal (pageable reads); the single-decode path prestages
    /// around it, the batched path does not — veto batched graphs.
    fn decode_graph_unsupported(&self) -> bool {
        self.ple.is_some()
    }

    fn snapshot_aux(
        &self,
        state: &dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<Option<Vec<u8>>> {
        let Some(ple) = self.ple.as_ref() else {
            return Ok(None);
        };
        let ssm = state
            .as_any()
            .downcast_ref::<crate::layer::SsmLayerState>()
            .ok_or_else(|| anyhow::anyhow!("PLE host layer state is not SsmLayerState"))?;
        match ssm.ple.as_ref() {
            Some(st) => Ok(Some(ple.snapshot_aux(st, gpu, stream)?)),
            // Sequence never ran this layer (snapshot before first pass):
            // nothing to carry, and restore-side declines aux-less slots.
            None => Ok(None),
        }
    }

    fn snapshot_aux_into(
        &self,
        state: &dyn LayerState,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        let Some(ple) = self.ple.as_ref() else {
            return Ok(false);
        };
        let ssm = state
            .as_any()
            .downcast_ref::<crate::layer::SsmLayerState>()
            .ok_or_else(|| anyhow::anyhow!("PLE host layer state is not SsmLayerState"))?;
        match ssm.ple.as_ref() {
            Some(st) => {
                ple.snapshot_aux_into(st, buf, gpu, stream)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn restore_aux(
        &self,
        state: &mut dyn LayerState,
        blob: &[u8],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let ple = self
            .ple
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("restore_aux: no PLE on this layer"))?;
        let st = ple_seq_state(ple, state, gpu)?;
        ple.restore_aux(st, blob, gpu, stream)
    }

    fn decode_prestage_rearm(&self, state: &mut dyn LayerState) {
        if let Some(ple) = self.ple.as_ref()
            && let Some(ssm) = state
                .as_any_mut()
                .downcast_mut::<crate::layer::SsmLayerState>()
            && let Some(st) = ssm.ple.as_mut()
        {
            ple.rearm(st);
        }
    }

    fn decode(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache,
        seq_len: usize,
        block_table: &mut Vec<u32>,
        disk_block_ids: &mut Vec<u32>,
        disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.hc.is_some() {
            return self.decode_inner_hc(hidden, state, ctx, stream);
        }
        self.decode_inner(
            hidden,
            residual,
            state,
            kv_cache,
            seq_len,
            block_table,
            disk_block_ids,
            disk_last_offloaded_per_layer,
            ctx,
            stream,
        )
    }

    fn decode_batched(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        state: &mut dyn LayerState,
        _kv_cache: &mut PagedKvCache,
        _seq_len: usize,
        _block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // Under an mHC highway `decode_batched_inner` brackets the shared
        // conv/GDN body with hc_pre/hc_post instead of its own residual
        // bookkeeping (#753 item B) — no refusal needed.
        self.decode_batched_inner(
            hidden,
            residual,
            num_tokens,
            super::trait_decode_batched::GdnStates::Single(state),
            ctx,
            stream,
        )
    }

    fn decode_verify_multi<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        n_seqs: usize,
        ks: &[usize],
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        _kv_cache: &mut PagedKvCache,
        wy_tables: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        anyhow::ensure!(
            states.len() == n_seqs && ks.len() == n_seqs,
            "decode_verify_multi: states/ks/n mismatch"
        );
        let num_tokens: usize = ks.iter().sum();
        self.decode_batched_inner(
            hidden,
            residual,
            num_tokens,
            super::trait_decode_batched::GdnStates::Multi {
                states,
                ks,
                wy_tables,
            },
            ctx,
            stream,
        )
    }

    fn decode_multi_seq<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_seqs: usize,
        active_seqs: usize,
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        kv_cache: &mut PagedKvCache,
        seq_lens: &[usize],
        block_tables: &[Vec<u32>],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.hc.is_some() {
            // #753 item B milestone 2: the highway replaces the residual the
            // non-hc path folds into its fused norm kernels; run the
            // hc-bracketed variant instead of refusing.
            return self.decode_multi_seq_inner_hc(
                hidden,
                num_seqs,
                active_seqs,
                states,
                ctx,
                stream,
            );
        }
        self.decode_multi_seq_inner(
            hidden,
            residual,
            num_seqs,
            states,
            kv_cache,
            seq_lens,
            block_tables,
            ctx,
            stream,
        )
    }

    fn prefill(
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
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // Under an mHC highway the residual bookkeeping is completely
        // different — the highway IS the residual — so this is a second entry
        // path, not a flag on the first. See `trait_prefill_hc.rs`.
        if self.hc.is_some() {
            return self.prefill_inner_hc(hidden, num_tokens, state, seq_len_start, ctx, stream);
        }
        self.prefill_inner(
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
            ctx,
            stream,
        )
    }

    fn prefill_multi(&self, pass: &mut crate::layer::MultiPass<'_, '_>) -> Result<()> {
        self.prefill_multi_hc(pass)
    }

    fn is_ssm_layer(&self) -> bool {
        self.is_ssm_layer_inner()
    }

    fn prefill_reads_residual(&self) -> bool {
        // rms_norm_residual and residual_add_rms_norm only write it; the mHC
        // paths are not audited for this.
        self.hc.is_some()
    }

    fn prefill_phase1(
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
        gdn_bufs: &GdnPrefillBuffers,
        token_offset: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_phase1_inner(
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
            gdn_bufs,
            token_offset,
            ctx,
            stream,
        )
    }

    fn prefill_phase1_proj_batched(
        &self,
        hidden_stacked: DevicePtr,
        residual_stacked: DevicePtr,
        total_tokens: usize,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_phase1_proj_batched_inner(
            hidden_stacked,
            residual_stacked,
            total_tokens,
            gdn_bufs,
            ctx,
            stream,
        )
    }

    fn prefill_phase1_conv1d_one(
        &self,
        state: &mut dyn LayerState,
        token_offset: usize,
        len: usize,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_phase1_conv1d_one_inner(state, token_offset, len, gdn_bufs, ctx, stream)
    }

    fn score_conv1d(
        &self,
        tables: [DevicePtr; 2],
        row0: usize,
        gdn_bufs: &GdnPrefillBuffers,
        batch: u32,
        cu_seqlens: DevicePtr,
        max_len: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        self.try_conv1d_varlen(
            tables, row0, gdn_bufs, batch, cu_seqlens, max_len, ctx, stream,
        )
    }

    fn score_gdn_scan(
        &self,
        h_ptrs: DevicePtr,
        h_init: DevicePtr,
        gdn_bufs: &GdnPrefillBuffers,
        batch: u32,
        cu_seqlens: DevicePtr,
        max_len: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let scan = super::gdn_chunk_tc::ChunkTcScan {
            h_state: h_ptrs,
            h_state_is_table: true,
            batch,
            seq_len: max_len,
            cu_seqlens: Some(cu_seqlens),
            h_init,
        };
        self.try_gdn_chunk_tc(gdn_bufs, scan, ctx, stream)
    }

    fn prefill_phase1_l2_batched(
        &self,
        total_tokens: usize,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_phase1_l2_batched_inner(total_tokens, gdn_bufs, ctx, stream)
    }

    fn prefill_gdn_full(
        &self,
        state: &mut dyn LayerState,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_gdn_full_inner(state, gdn_bufs, ctx, stream)
    }

    fn prefill_gdn_full_batched(
        &self,
        h_state_ptrs: DevicePtr,
        gdn_bufs: &GdnPrefillBuffers,
        batch_size: u32,
        chunk_len: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_gdn_full_batched_inner(
            h_state_ptrs,
            gdn_bufs,
            batch_size,
            chunk_len,
            ctx,
            stream,
        )
    }

    fn prefill_gdn_full_batched_fla_varlen(
        &self,
        h_state_ptrs: DevicePtr,
        gdn_bufs: &GdnPrefillBuffers,
        batch_size: u32,
        cu_seqlens: DevicePtr,
        max_num_chunks: u32,
        total_nt: usize,
        max_seqlen: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        self.prefill_gdn_full_batched_fla_varlen_inner(
            h_state_ptrs,
            gdn_bufs,
            batch_size,
            cu_seqlens,
            max_num_chunks,
            total_nt,
            max_seqlen,
            ctx,
            stream,
        )
    }

    fn prefill_phase3(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        gdn_bufs: &GdnPrefillBuffers,
        token_offset: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.prefill_phase3_inner(
            hidden,
            residual,
            num_tokens,
            gdn_bufs,
            token_offset,
            ctx,
            stream,
        )
    }

    fn alloc_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        self.alloc_state_inner(gpu)
    }

    /// Release the PLE carry. The h/conv states are pool slots that
    /// `free_sequence` releases separately; this is only the `gpu.alloc` the
    /// carry owns.
    fn free_state(&self, gpu: &dyn GpuBackend, state: &mut dyn LayerState) -> Result<()> {
        if self.ple.is_none() {
            return Ok(());
        }
        let Some(ssm) = state
            .as_any_mut()
            .downcast_mut::<crate::layer::SsmLayerState>()
        else {
            return Ok(());
        };
        if let Some(st) = ssm.ple.as_mut() {
            crate::layers::ple::PleLayer::free_seq_state(st, gpu)?;
        }
        Ok(())
    }

    fn hc_attn_pre_readout(
        &self,
        gpu: &dyn GpuBackend,
        streams: DevicePtr,
        y_out: DevicePtr,
        post_out: DevicePtr,
        comb_out: DevicePtr,
        scratch: DevicePtr,
        num_rows: u32,
        hidden_size: u32,
        norm_eps: f32,
        hc_rows: u32,
        stream: u64,
    ) -> Result<bool> {
        let Some(ref hc) = self.hc else {
            return Ok(false);
        };
        if hc.attn.lowrank.is_none() {
            return Ok(false);
        }
        crate::layers::ops::hc_pre_site_rows(
            gpu,
            self.hc_pre_k,
            streams,
            &hc.attn,
            hc,
            y_out,
            post_out,
            comb_out,
            scratch,
            num_rows,
            hidden_size,
            norm_eps,
            hc_rows,
            stream,
        )?;
        Ok(true)
    }
}

/// The PLE per-seq carry from a sequence's [`SsmLayerState`], lazily created
/// on first use. Errors if the state is not an `SsmLayerState`.
fn ple_seq_state<'a>(
    ple: &crate::layers::ple::PleLayer,
    state: &'a mut dyn LayerState,
    gpu: &dyn GpuBackend,
) -> Result<&'a mut crate::layers::ple::PleSeqState> {
    let ssm = state
        .as_any_mut()
        .downcast_mut::<crate::layer::SsmLayerState>()
        .ok_or_else(|| anyhow::anyhow!("PLE host layer state is not SsmLayerState"))?;
    if ssm.ple.is_none() {
        ssm.ple = Some(ple.new_seq_state(gpu)?);
    }
    Ok(ssm.ple.as_mut().expect("just created"))
}
