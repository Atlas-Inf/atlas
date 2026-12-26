// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-sequence batched decode entry for `deepseek_v41::Layer`.

use anyhow::{Context, Result};
use spark_runtime::gpu::DevicePtr;

use super::super::hc;
use super::super::profile;
use super::super::state::SeqState;
use super::Layer;
use crate::layer::{ForwardContext, LayerState};

impl Layer {
    /// Decode `active` concurrent sequences (1 token each, rows `0..active` in
    /// `hidden`) in ONE batched weight sweep across this layer.
    pub(super) fn run_multi_seq<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        active: usize,
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        seq_lens: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let (gpu, shared) = (ctx.gpu, &self.block.shared);
        let mut seq_states: Vec<&mut SeqState> = states[..active]
            .iter_mut()
            .map(|s| {
                s.as_any_mut()
                    .downcast_mut::<SeqState>()
                    .context("deepseek_v41: multi_seq state type mismatch")
            })
            .collect::<Result<_>>()?;
        let positions = &seq_lens[..active];
        // Past `L3_DECODE_MAX_M` (16), route single-token multi-seq decode through the
        // unified ragged-row wide path (`forward_multi_seq_rows`, which uses `site_prep_mx`,
        // `front_multi_rows`, `attn_splitk_multi_h24`, and overlapped `moe_l3_wide`) instead
        // of the legacy <=16 `forward_multi_seq` path.
        if active > super::super::l3::L3_DECODE_MAX_M {
            if self.first {
                self.set_live_mask(gpu, u64::MAX, stream)?;
            }
            let ks = vec![1usize; active];
            return self.run_multi_seq_rows_inner(
                hidden,
                active,
                &mut seq_states,
                &ks,
                positions,
                ctx,
                stream,
            );
        }
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();

        if self.first {
            shared.scratch.flip_multi_meta_bank();
            {
                let mut h = shared.handoff.lock().expect("handoff");
                h.pending_expand = None;
                h.flag_base = usize::MAX;
            }
            profile::pass_begins();
            hc::start(
                gpu,
                &shared.kernels.hc,
                &shared.shape.hc,
                hidden,
                streams,
                pre,
                active,
                stream,
            )?;
        }
        if let Some(ahead) = &self.ahead {
            self.look_ahead_multi(ahead, &mut seq_states, positions, ctx, stream)?;
        }
        if self.lookup.is_some() || self.target.is_some() {
            self.block.flush_pending_expand(gpu, stream)?;
        }
        if let Some(lookup) = &self.lookup {
            self.look_up_multi(lookup, streams, &mut seq_states, positions, ctx, stream)?;
        }
        if let Some(target) = &self.target {
            target.take_multi(gpu, &shared.shape, streams, &seq_states, positions, stream)?;
        }
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        self.block.forward_multi_seq(
            gpu,
            active,
            streams,
            pre,
            &mut seq_states,
            positions,
            comm,
            stream,
        )?;
        for (i, st) in seq_states.iter_mut().enumerate() {
            st.len = positions[i] + 1;
        }
        if self.last {
            self.block.join_l2pf_bg(gpu, stream)?;
            hc::collapse(
                gpu,
                shared.kernels.hc.collapse,
                &shared.shape.hc,
                streams,
                pre,
                hidden,
                active,
                stream,
            )?;
            (0..active).for_each(|_| profile::token_done());
            profile::pass_ends(gpu, stream)?;
        }
        Ok(())
    }

    /// Verify/decode `num_rows` ragged seq-major rows across `states.len()`
    /// concurrent sequences (`row_owner[r]` names the owning sequence and
    /// `seq_lens[r]` its token position) in ONE batched weight sweep.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_multi_seq_rows<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        num_rows: usize,
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        row_owner: &[usize],
        seq_lens: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let n = states.len();
        anyhow::ensure!(
            n >= 1 && row_owner.len() == num_rows && seq_lens.len() == num_rows,
            "deepseek_v41 multi_seq_rows: n={n} num_rows={num_rows} owners={} lens={}",
            row_owner.len(),
            seq_lens.len()
        );
        let mut ks = vec![0usize; n];
        let mut start_positions = vec![0usize; n];
        let mut r = 0usize;
        for i in 0..n {
            anyhow::ensure!(
                r < num_rows && row_owner[r] == i,
                "deepseek_v41 multi_seq_rows: expected contiguous seq-major row_owner at seq {i}"
            );
            start_positions[i] = seq_lens[r];
            let mut k = 0usize;
            while r < num_rows && row_owner[r] == i {
                anyhow::ensure!(
                    seq_lens[r] == start_positions[i] + k,
                    "deepseek_v41 multi_seq_rows: non-contiguous positions for seq {i}"
                );
                k += 1;
                r += 1;
            }
            ks[i] = k;
        }
        anyhow::ensure!(
            r == num_rows,
            "deepseek_v41 multi_seq_rows: trailing rows past {n} sequences"
        );

        let mut seq_states: Vec<&mut SeqState> = states
            .iter_mut()
            .map(|s| {
                s.as_any_mut()
                    .downcast_mut::<SeqState>()
                    .context("deepseek_v41: multi_seq_rows state type mismatch")
            })
            .collect::<Result<_>>()?;
        self.run_multi_seq_rows_inner(
            hidden,
            num_rows,
            &mut seq_states,
            &ks,
            &start_positions,
            ctx,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_multi_seq_rows_inner(
        &self,
        hidden: DevicePtr,
        num_rows: usize,
        seq_states: &mut [&mut SeqState],
        ks: &[usize],
        start_positions: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let (gpu, shared) = (ctx.gpu, &self.block.shared);
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();

        if self.first {
            shared.scratch.flip_multi_meta_bank();
            {
                let mut h = shared.handoff.lock().expect("handoff");
                h.pending_expand = None;
                h.flag_base = usize::MAX;
            }
            profile::pass_begins();
            hc::start(
                gpu,
                &shared.kernels.hc,
                &shared.shape.hc,
                hidden,
                streams,
                pre,
                num_rows,
                stream,
            )?;
        }
        if let Some(ahead) = &self.ahead {
            self.look_ahead_multi_rows(ahead, seq_states, ks, start_positions, ctx, stream)?;
        }
        if self.lookup.is_some() || self.target.is_some() {
            self.block.flush_pending_expand(gpu, stream)?;
        }
        if let Some(lookup) = &self.lookup {
            self.look_up_multi_rows(
                lookup,
                streams,
                seq_states,
                ks,
                start_positions,
                ctx,
                stream,
            )?;
        }
        if let Some(target) = &self.target {
            target.take_multi_rows(
                gpu,
                &shared.shape,
                streams,
                seq_states,
                ks,
                start_positions,
                stream,
            )?;
        }
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        self.block.forward_multi_seq_rows(
            gpu,
            num_rows,
            streams,
            pre,
            seq_states,
            ks,
            start_positions,
            !self.last,
            comm,
            stream,
        )?;
        for (i, st) in seq_states.iter_mut().enumerate() {
            st.len = start_positions[i] + ks[i];
        }
        if self.last {
            self.block.join_l2pf_bg(gpu, stream)?;
            self.block.flush_pending_expand(gpu, stream)?;
            hc::collapse(
                gpu,
                shared.kernels.hc.collapse,
                &shared.shape.hc,
                streams,
                pre,
                hidden,
                num_rows,
                stream,
            )?;
            (0..num_rows).for_each(|_| profile::token_done());
            profile::pass_ends(gpu, stream)?;
        }
        Ok(())
    }

    /// Multi-sequence batched short-prompt prefill (`TransformerLayer::prefill_multi`).
    pub(super) fn run_prefill_multi(
        &self,
        pass: &mut crate::layer::MultiPass<'_, '_>,
    ) -> Result<()> {
        let n = pass.segs.len();
        if n == 0 || pass.total == 0 {
            return Ok(());
        }
        if n == 1 {
            let seg = &mut pass.segs[0];
            return self.run(
                pass.hidden,
                seg.rows,
                seg.state,
                seg.start,
                seg.ctx,
                pass.stream,
            );
        }
        let mut ks = Vec::with_capacity(n);
        let mut start_positions = Vec::with_capacity(n);
        let mut seq_states: Vec<&mut SeqState> = Vec::with_capacity(n);
        for seg in pass.segs.iter_mut() {
            ks.push(seg.rows);
            start_positions.push(seg.start);
            seq_states.push(
                seg.state
                    .as_any_mut()
                    .downcast_mut::<SeqState>()
                    .context("deepseek_v41: prefill_multi state type mismatch")?,
            );
        }
        self.run_multi_seq_rows_inner(
            pass.hidden,
            pass.total,
            &mut seq_states,
            &ks,
            &start_positions,
            pass.ctx,
            pass.stream,
        )
    }
}
