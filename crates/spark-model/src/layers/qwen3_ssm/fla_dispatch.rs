// SPDX-License-Identifier: AGPL-3.0-only

//! FLA chunked GDN prefill dispatch for the `atlas_scale` (gfx1151) target.
//!
//! Hoisted so `trait_prefill_recur.rs` / `trait_prefill_gdn.rs` stay under the
//! 500-LoC cap — both `cfg!(atlas_scale)` arms call this one gate + launch.
//! The ported kernels live in `kernels/strix-hip/common/gated_delta_rule_fla.cu`
//! (scalar Gram / register-S spine / slim fwd_o — all under the 64KB LDS cap).

use super::*;

impl Qwen3SsmLayer {
    /// Try the FLA chunked path (recompute_wu → chunk_delta_h_vfused → fwd_o).
    /// `Ok(true)` = dispatched; `Ok(false)` = a gate missed, caller falls back
    /// to split4. Gates: not exact-replay (Marconi restores keep split4's
    /// token-sequential scan — FLA's 64-token regrouping drifts vs a
    /// snapshot-anchored pass), 128-dim heads, allocated scratch, and the three
    /// ported kernels resolved. The spine handle required is the FUSED one —
    /// on gfx1151 the ksplit fallback's ~99KB double-buffer cannot launch under
    /// the LDS cap, so `use_fused` is unconditional in `ops::gdn_prefill_fla`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fla_gdn_prefill_atlas_scale(
        &self,
        ctx: &ForwardContext,
        h_state: DevicePtr,
        q_ptr: DevicePtr,
        k_ptr: DevicePtr,
        v_ptr: DevicePtr,
        gate_ptr: DevicePtr,
        beta_ptr: DevicePtr,
        out_ptr: DevicePtr,
        total: u32,
        nk: usize,
        nv: usize,
        kd: usize,
        vd: usize,
        conv_dim: usize,
        gb_stride: u32,
        stream: u64,
    ) -> Result<bool> {
        // Runtime off-switch for the new path: ATLAS_GDN_FLA_GFX=0 keeps the
        // proven split4 kernel. A bring-up on real silicon needs a same-binary
        // A/B; a recompile cannot distinguish kernel from harness.
        if std::env::var("ATLAS_GDN_FLA_GFX").ok().as_deref() == Some("0") {
            return Ok(false);
        }
        let fla_scratch = ctx.buffers.gdn_fla_scratch();
        if ctx.gdn_exact_replay
            || kd != 128
            || vd != 128
            || fla_scratch.0 == 0
            || self.gdn_prefill_fla_recompute_wu_k.0 == 0
            || self.gdn_prefill_fla_chunk_delta_h_fused_k.0 == 0
            || self.gdn_prefill_fla_chunk_fwd_o_k.0 == 0
        {
            return Ok(false);
        }
        // One-time positive signal — the spine name is the most consequential
        // fact in a GDN measurement (see init.rs); a silent fallback here would
        // make an A/B unfalsifiable.
        if ctx.stats.once("log:gdn_fla_chunked") {
            tracing::info!(
                "GDN prefill: FLA chunked path ACTIVE (atlas_scale port: recompute_wu → chunk_delta_h_vfused → chunk_fwd_o)"
            );
        }
        let num_chunks = total.div_ceil(64);
        let nt = num_chunks as usize;
        let w_out = fla_scratch;
        let u_out = w_out.offset(nt * nv * 64 * kd * 2);
        let s_out = u_out.offset(nt * nv * 64 * vd * 2);
        let uc_out = s_out.offset(nt * nv * kd * vd * 2);
        let gc_out = uc_out.offset(nt * nv * 64 * vd * 2);
        ops::gdn_prefill_fla(
            ctx.gpu,
            self.gdn_prefill_fla_recompute_wu_k,
            self.gdn_prefill_fla_chunk_delta_h_k,
            self.gdn_prefill_fla_chunk_delta_h_tc_vblock_k,
            self.gdn_prefill_fla_chunk_delta_h_fused_k,
            self.gdn_prefill_fla_chunk_delta_h_tma_k,
            self.gdn_prefill_fla_chunk_fwd_o_k,
            h_state,
            q_ptr,
            k_ptr,
            v_ptr,
            gate_ptr,
            beta_ptr,
            out_ptr,
            w_out,
            u_out,
            s_out,
            uc_out,
            gc_out,
            1,
            total,
            num_chunks,
            nk as u32,
            nv as u32,
            kd as u32,
            vd as u32,
            conv_dim as u32,
            conv_dim as u32,
            gb_stride,
            false, // single-stream: contiguous h_state (not a pointer table)
            spark_runtime::gpu::DevicePtr::NULL, // cu_seqlens (unused)
            spark_runtime::gpu::DevicePtr::NULL, // cu_chunks (unused)
            false, // not varlen
            ctx.profile,
            stream,
        )?;
        Ok(true)
    }

    /// Single-launch register-resident fused GDN prefill (`l2_norm` + GDN +
    /// `gated_rms_norm`) followed by `out_proj` on native HIP (`gfx1151`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_prefill_gdn_regfused_hip(
        &self,
        segs: &mut [(usize, usize, &mut dyn LayerState)],
        bufs: [DevicePtr; 4], // [conv_out, deinterleaved, gates, gdn_out]
        num_tokens: usize,
        midcap_idx: Option<usize>,
        ssm_layer_idx: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<Option<DevicePtr>> {
        let [conv_out_buf, deinterleaved, gates_buf, gdn_out_buf] = bufs;
        let (nk, kd) = (
            ctx.config.linear_num_key_heads,
            ctx.config.linear_key_head_dim,
        );
        let (nv, vd) = (
            ctx.config.linear_num_value_heads,
            ctx.config.linear_value_head_dim,
        );
        let conv_dim = nk * kd * 2 + nv * vd;
        let qkvz_size = ctx.config.ssm_qkvz_size();
        let gate_stride = nv * 2;
        let eps = ctx.config.rms_norm_eps as f32;
        if !cfg!(atlas_hip)
            || kd != 128
            || vd != 128
            || nk == 0
            || !nv.is_multiple_of(nk)
            || std::env::var("ATLAS_GDN_FLA_GFX").ok().as_deref() == Some("0")
        {
            return Ok(None);
        }
        let k_fused = crate::layers::try_shipped_kernel(
            ctx.gpu,
            "gated_delta_rule_regresident",
            "gated_delta_rule_prefill_regfused",
        );
        if k_fused.0 == 0 {
            return Ok(None);
        }
        let sigmoid_gate = match ctx.config.output_gate_type.as_str() {
            "sigmoid" => 1u32,
            "silu" | "swish" => 0u32,
            _ => return Ok(None),
        };
        if ctx.stats.once("log:gdn_regfused_hip") {
            tracing::info!(
                "GDN prefill: fused register-resident path ACTIVE (strix-hip: l2_norm + reg-GDN + gated_rms_norm)"
            );
        }

        let bf16 = 2usize;
        let fp32 = 4usize;
        let key_dim = nk * kd;
        let value_dim = nv * vd;
        let z_base = deinterleaved.offset((key_dim * 2 + value_dim) * bf16);
        let launch_span = |h_state: DevicePtr, start: usize, len: u32| -> Result<()> {
            if len == 0 {
                return Ok(());
            }
            spark_runtime::kernel_args::KernelLaunch::new(ctx.gpu, k_fused)
                .grid([nv as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(h_state)
                .arg_ptr(conv_out_buf.offset(start * conv_dim * bf16))
                .arg_ptr(z_base.offset(start * qkvz_size * bf16))
                .arg_ptr(gates_buf.offset(start * gate_stride * fp32))
                .arg_ptr(self.ssm.norm.weight)
                .arg_ptr(gdn_out_buf.offset(start * value_dim * bf16))
                .arg_u32(len)
                .arg_u32(nk as u32)
                .arg_u32(nv as u32)
                .arg_u32(conv_dim as u32)
                .arg_u32(qkvz_size as u32)
                .arg_u32(gate_stride as u32)
                .arg_f32(1e-6)
                .arg_f32(eps)
                .arg_u32(sigmoid_gate)
                .launch(stream)
        };

        let mut prof_t = if ctx.profile {
            ctx.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        if segs.len() == 1
            && let (Some(cap), Some(idx)) = (ctx.midchunk_capture.as_ref(), midcap_idx)
        {
            let points = cap.points(idx, num_tokens);
            if !points.is_empty() {
                let ssm_state = super::trait_prefill_multi::ssm_state_of(&mut *segs[0].2)?;
                let mut start = 0usize;
                for (cl, (h_dst, _)) in points {
                    launch_span(ssm_state.h_state, start, (cl - start) as u32)?;
                    ctx.gpu
                        .copy_d2d_async(ssm_state.h_state, h_dst, cap.h_bytes, stream)?;
                    start = cl;
                }
                launch_span(ssm_state.h_state, start, (num_tokens - start) as u32)?;
                if crate::layers::qwen4exp_ckpt::active() {
                    crate::layers::qwen4exp_ckpt::h_captured();
                }
            } else {
                for (row0, rows, state) in segs.iter_mut() {
                    let ssm_state = super::trait_prefill_multi::ssm_state_of(&mut **state)?;
                    launch_span(ssm_state.h_state, *row0, *rows as u32)?;
                }
            }
        } else {
            for (row0, rows, state) in segs.iter_mut() {
                let ssm_state = super::trait_prefill_multi::ssm_state_of(&mut **state)?;
                launch_span(ssm_state.h_state, *row0, *rows as u32)?;
            }
        }
        if let Some(t0) = prof_t.take() {
            ctx.gpu.synchronize(stream)?;
            tracing::info!(
                "  SSM prefill [gdn_regfused] N={}: {}us",
                num_tokens,
                t0.elapsed().as_micros()
            );
            prof_t = Some(std::time::Instant::now());
        }

        let out_proj_buf = ctx.buffers.moe_output();
        self.prefill_block_out_proj(
            gdn_out_buf,
            out_proj_buf,
            num_tokens,
            value_dim,
            ctx.config.hidden_size,
            num_tokens as u32,
            ssm_layer_idx,
            bf16,
            ctx,
            stream,
        )?;
        if let Some(t0) = prof_t {
            ctx.gpu.synchronize(stream)?;
            tracing::info!(
                "  SSM prefill [out_proj] N={}: {}us",
                num_tokens,
                t0.elapsed().as_micros()
            );
        }
        Ok(Some(out_proj_buf))
    }
}
