// SPDX-License-Identifier: AGPL-3.0-only

//! The draft head as the engine's proposer: the rank that serves a request
//! starts a pass, the others serve their part of it, and the first ends it
//! on its host with the drafts worth verifying.

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::draft::{Draft, MAX_SINGLE_ROWS};
use super::draft_head::gate_choice;
use super::draft_seq::tap;
use super::parts::PARTS;
use crate::layer::ForwardContext;
use crate::layers::dflash_head::SequenceGeneration;
use crate::model::DraftAssist;
use crate::speculative::{DraftProposer, ProposerState};

/// Per-sequence proposer state: remembers the previous step's accepted draft
/// count so single-sequence DSpark stays on its 5-row native block during low-
/// acceptance prose and upshifts to `MAX_SINGLE_ROWS` (7) on high-acceptance bursts.
#[derive(Default)]
struct Dsv41ProposerState {
    last_accepted: usize,
}

impl ProposerState for Dsv41ProposerState {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl DraftProposer for Draft {
    fn alloc_state(&self, _gpu: &dyn GpuBackend) -> Result<Box<dyn ProposerState>> {
        Ok(Box::new(Dsv41ProposerState::default()))
    }

    /// Every pass of a model on more than one rank is the ranks' together.
    fn rank_split_ready(&self, _comm: &dyn CommBackend, _grammar: bool) -> bool {
        self.held.count < PARTS
    }

    fn propose_batch_max(
        &self,
        _buffers: &spark_runtime::buffers::BufferArena,
        _config: &atlas_core::config::ModelConfig,
    ) -> usize {
        if self.can_propose_batch() {
            super::draft::MAX_BATCH
        } else {
            1
        }
    }

    fn propose_batch_min(&self) -> usize {
        2
    }

    fn rank_split_batch_rows(
        &self,
        _comm: &dyn CommBackend,
        n: usize,
        grammar: bool,
    ) -> Option<usize> {
        (!grammar
            && self.held.count < PARTS
            && self.can_propose_batch()
            && (2..=super::draft::MAX_BATCH).contains(&n))
        .then_some(n * self.rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_batch(
        &self,
        last_tokens: &[u32],
        _target_hiddens: &[DevicePtr],
        positions: &[usize],
        num_drafts: usize,
        _states: &mut [&mut dyn ProposerState],
        _expected_owners: Option<&[SequenceGeneration]>,
        ctx: &ForwardContext,
        stream: u64,
        out_conf: Option<&mut Vec<Vec<f32>>>,
        grammar_bitmasks: Option<&[Option<Vec<i32>>]>,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        self.propose_batch_impl(
            last_tokens,
            positions,
            num_drafts,
            ctx.gpu,
            ctx.comm,
            stream,
            out_conf,
            grammar_bitmasks,
        )
    }

    fn propose(
        &self,
        last_token: u32,
        _target_hidden: DevicePtr,
        position: usize,
        num_drafts: usize,
        state: &mut dyn ProposerState,
        _expected_owner: Option<SequenceGeneration>,
        ctx: &ForwardContext,
        stream: u64,
        _draft_embed_target: Option<DevicePtr>,
        grammar_bitmask: Option<&[i32]>,
        _target_hidden_stack: Option<DevicePtr>,
    ) -> Result<Vec<u32>> {
        let (gpu, comm) = (ctx.gpu, ctx.comm);
        // The other ranks were told of a pass only if one was announced.
        if self.held.count < PARTS && comm.is_none() {
            return Ok(Vec::new());
        }
        // Adaptive 2-tier DSpark width: native 5-row block on prose/cold steps,
        // 7 rows on warm/hot streaks (`M <= 8` verify keeps L3 `hi_m == false`).
        let last_accepted = state
            .as_any()
            .downcast_ref::<Dsv41ProposerState>()
            .map_or(0, |s| s.last_accepted);
        let active_rows = match last_accepted {
            0..=1 => self.rows,
            _ => MAX_SINGLE_ROWS,
        }
        .min(num_drafts)
        .max(1);
        // No pass for a sequence whose layers have not just run, nor under a
        // grammar, which the head knows nothing of, nor from a token the
        // model does not have: the other ranks are told only of a pass that
        // every rank can run.
        let drafts = grammar_bitmask.is_none() && self.holds(last_token);
        let seq = tap().current().filter(|_| drafts);
        let batch_idx = tap().selected_batch_idx();
        let plan = seq
            .as_ref()
            .and_then(|seq| seq.lock().expect("draft sequence").plan(position));
        let said = plan
            .as_ref()
            .map(|_| (last_token, position, batch_idx, active_rows));
        self.agree(gpu, comm, Some(said), stream)?;
        let (Some(seq), Some(plan)) = (seq, plan) else {
            return Ok(Vec::new());
        };
        if self.tree_enabled() {
            let mut chain = {
                let mut seq = seq.lock().expect("draft sequence");
                self.pass_tree(
                    gpu,
                    comm,
                    last_token,
                    position,
                    active_rows,
                    &mut seq,
                    &plan,
                    stream,
                )?
            };
            let most = num_drafts.min(active_rows);
            chain.truncate(most);
            // If the selected optimal tree is a pure chain, trim `chain` to its
            // throughput-optimal depth and drop `last_tree` so chain verify runs graphed.
            let mut stashed = self.last_tree.lock().expect("dsv41 last_tree");
            if let Some(t) = stashed.as_ref()
                && t.is_chain()
            {
                chain.truncate(t.rows().saturating_sub(1).min(most));
                *stashed = None;
            }
            return Ok(chain);
        }
        {
            let mut seq = seq.lock().expect("draft sequence");
            self.pass(
                gpu,
                comm,
                last_token,
                position,
                active_rows,
                &mut seq,
                &plan,
                stream,
            )?;
        }
        let (drafts, mut confidence) = self.read(gpu, active_rows, stream)?;
        // A row that found no token ends the drafts.
        let mut drafts: Vec<u32> = drafts.into_iter().take_while(|&t| self.holds(t)).collect();
        confidence.truncate(drafts.len());
        let most = num_drafts.min(active_rows);
        drafts.truncate(gate_choice(&confidence, most, 1));
        tracing::debug!(
            "DSpark: {} of {most} drafts (rows={active_rows}) offered after {position} tokens, confidence {confidence:?}",
            drafts.len()
        );
        Ok(drafts)
    }

    fn after_verify(
        &self,
        num_accepted: usize,
        _expected_owner: Option<SequenceGeneration>,
        state: &mut dyn ProposerState,
        _stream: u64,
    ) -> Result<()> {
        if let Some(s) = state.as_any_mut().downcast_mut::<Dsv41ProposerState>() {
            s.last_accepted = num_accepted;
        }
        Ok(())
    }

    fn draft_tree(
        &self,
        _gpu: &dyn GpuBackend,
        rows: usize,
    ) -> Result<Option<crate::speculative::draft_tree::DraftTree>> {
        Ok(self.take_last_tree(rows))
    }
}

impl DraftAssist for Draft {
    /// This rank's part of the pass the first rank announced.
    fn serve(
        &self,
        gpu: &dyn GpuBackend,
        comm: &dyn CommBackend,
        stream: u64,
        word: u32,
        _extra: Option<u32>,
    ) -> Result<()> {
        if word > 0 {
            return self.serve_batch(gpu, comm, stream);
        }
        let Some((token, len, batch_idx, active_rows)) =
            self.agree(gpu, Some(comm), None, stream)?
        else {
            return Ok(());
        };
        let seq = match batch_idx {
            Some(idx) => tap().batch_at(idx),
            None => tap().current(),
        }
        .context("deepseek_v41: a draft pass for a sequence no layer of this rank has run")?;
        let mut seq = seq.lock().expect("draft sequence");
        let plan = seq.plan(len).with_context(|| {
            format!("deepseek_v41: a draft pass after {len} tokens, which this rank's layers have not run")
        })?;
        if self.tree_enabled() {
            let _ = self.pass_tree(
                gpu,
                Some(comm),
                token,
                len,
                active_rows,
                &mut seq,
                &plan,
                stream,
            )?;
            return Ok(());
        }
        self.pass(
            gpu,
            Some(comm),
            token,
            len,
            active_rows,
            &mut seq,
            &plan,
            stream,
        )
    }
}
