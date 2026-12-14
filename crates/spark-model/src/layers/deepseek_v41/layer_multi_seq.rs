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
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();

        if self.first {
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
}
