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
use crate::layer::ForwardContext;
use crate::layers::dflash_head::SequenceGeneration;
use crate::model::DraftAssist;
use crate::speculative::{DraftProposer, ProposerState};

/// Minimum prior accepted drafts to take the single-CUDA-graph exact linear
/// path instead of `pass_tree` (avoids the ungraphed depth-0 sync + H2D bubble
/// on locked-in code/JSON streaks while keeping tree branching on prose).
fn hot_linear_min_lever() -> usize {
    static MIN_ACC: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_ACC.get_or_init(|| {
        std::env::var("ATLAS_DSV41_HOT_LINEAR_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(6)
    })
}

/// Maximum chained in-distribution `block_size=5` DSpark passes (`1..=3`,
/// default `1`: single-pass adaptive `5 -> 7 -> 11` with `[t0, N×(k-1)]` + CPU
/// `graft_tail` up to 15; `2..=3` enables single-anchor 5-row chaining).
pub(super) fn chain_passes_lever() -> usize {
    static PASSES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| {
        std::env::var("ATLAS_DSV41_CHAIN_PASSES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 3))
            .unwrap_or(1)
    })
}

/// Per-sequence proposer state: remembers the previous step's accepted draft
/// count so single-sequence DSpark stays on its 5-row native block during low-
/// acceptance prose and upshifts on high-acceptance bursts when chaining is off.
#[derive(Default)]
struct Dsv41ProposerState {
    last_accepted: usize,
    last_feats: Vec<f32>,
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
        !self.held.is_whole()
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
            && !self.held.is_whole()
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
        if !self.held.is_whole() && comm.is_none() {
            return Ok(Vec::new());
        }
        // Adaptive Pass #1 width: keep DSpark 100% in-distribution at `self.rows` (5)
        // for prose and normal code (`last_accepted <= 4`, preserving p1 = 0.953 / 0.798),
        // and upshift to 7 rows ONLY on locked-in structured/boilerplate streaks
        // (`last_accepted >= 5`, where all 5 Pass #1 drafts stood verbatim and 1-pass
        // `M = 8` achieves ~0.92 acc[5] without Pass #2 blind-gap latency).
        // When `max_passes >= 2` and Pass #1 finishes hot, single-anchor Pass #2/#3
        // chains `5 -> 10 -> 15` (or `7 -> 12 -> 15`) inside `M <= 16` graphed verify.
        let max_total = num_drafts.min(MAX_SINGLE_ROWS).max(1);
        let max_passes = if self.tree_enabled() {
            chain_passes_lever()
        } else {
            1
        };
        let last_accepted = state
            .as_any()
            .downcast_ref::<Dsv41ProposerState>()
            .map_or(0, |s| s.last_accepted);
        // Keep Pass #1 100% in-distribution at `dspark_block_size = 5` whenever
        // multi-pass chaining is enabled (`5 -> 10 -> 15` on hot streaks, zero
        // OOD stretch on prose); in 1-pass mode, retain the adaptive `5 -> 7`
        // burst expansion inside `M <= 8` L3 MoE.
        let active_rows = if max_passes >= 2 {
            self.rows
        } else {
            static UPSHIFT_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let upshift_min = *UPSHIFT_MIN.get_or_init(|| {
                std::env::var("ATLAS_DSV41_UPSHIFT_MIN")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(3)
            });
            static HOT_MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let hot_max = *HOT_MAX.get_or_init(|| {
                std::env::var("ATLAS_DSV41_HOT_MAX_ROWS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .map(|v| v.clamp(5, MAX_SINGLE_ROWS))
                    .unwrap_or(11)
            });
            if last_accepted >= 11 && hot_max >= 15 {
                15.min(MAX_SINGLE_ROWS)
            } else if last_accepted >= 7 && hot_max >= 11 {
                11.min(MAX_SINGLE_ROWS)
            } else if last_accepted >= upshift_min && hot_max >= 7 {
                7.min(MAX_SINGLE_ROWS)
            } else {
                self.rows
            }
        }
        .min(max_total)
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
        let use_linear_fast = self.tree_enabled()
            && max_passes == 1
            && last_accepted >= hot_linear_min_lever();
        let pass_mode = if use_linear_fast { 0 } else { max_passes };
        let said = plan.as_ref().map(|_| {
            (
                last_token,
                position,
                batch_idx,
                active_rows,
                max_total,
                pass_mode,
            )
        });
        self.agree(gpu, comm, Some(said), stream)?;
        let (Some(seq), Some(plan)) = (seq, plan) else {
            return Ok(Vec::new());
        };
        if self.tree_enabled() && pass_mode > 0 {
            let mut chain = {
                let mut seq = seq.lock().expect("draft sequence");
                self.pass_tree(
                    gpu,
                    comm,
                    last_token,
                    position,
                    active_rows,
                    max_total,
                    max_passes,
                    true,
                    &mut seq,
                    &plan,
                    stream,
                )?
            };
            let most = num_drafts.min(MAX_SINGLE_ROWS);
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
            if let Some(s) = state.as_any_mut().downcast_mut::<Dsv41ProposerState>() {
                let mut feats = self
                    .last_linear_feats
                    .lock()
                    .expect("dsv41 linear feats")
                    .clone();
                feats.truncate(chain.len());
                s.last_feats = feats;
            }
            return Ok(chain);
        }
        *self.last_tree.lock().expect("dsv41 last_tree") = None;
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
        let keep = gate_choice(&confidence, most, 1);
        drafts.truncate(keep);
        if let Some(s) = state.as_any_mut().downcast_mut::<Dsv41ProposerState>() {
            s.last_feats = confidence[..keep].to_vec();
        }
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
            if !s.last_feats.is_empty() {
                super::draft_head::record_single_verify(&s.last_feats, num_accepted);
                s.last_feats.clear();
            }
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
        let Some((token, len, batch_idx, active_rows, max_total, max_passes)) =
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
        if self.tree_enabled() && max_passes > 0 {
            let _ = self.pass_tree(
                gpu,
                Some(comm),
                token,
                len,
                active_rows,
                max_total,
                max_passes,
                false,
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
