// SPDX-License-Identifier: AGPL-3.0-only

//! Scheduler: batched concurrent decode on a single GPU thread.
//! Architecture:
//! - Receiver thread: blocks on request channel, pushes to pending queue,
//!   signals condvar (instantaneous wake, zero polling).
//! - Scheduler thread: prefills new requests sequentially, then runs
//!   batched decode steps via `model.decode_batch()` — weights loaded once
//!   per step for all active sequences.
//!
//! When idle (no active sequences): blocks on condvar (zero CPU).
//! When busy: drains pending queue (mutex lock) after each decode step.

// ── Submodules (split for ≤500 LoC files) ──────────────────────────────────
mod adaptive_rung;
mod adaptive_spec;
mod admission;
mod beam_prefill;
mod cached_usage;
#[cfg(test)]
mod cancel_test_model;
mod confidence;
pub(crate) mod copy_drafts;
mod decode_logits_content;
mod decode_logits_seq;
mod decode_logits_step;
mod decode_step;
mod dflash_conf_width;
mod dflash_pair_live;
mod dflash_width;
pub(crate) use dflash_width::{set_pair_expert_tp, set_verify_ranks};
#[cfg(test)]
mod dspark_fail_closed_tests;
mod emit_step;
mod fast_greedy;
#[cfg(test)]
mod finish_guard_tests;
mod first_token_thinking;
mod helpers;
mod hy4_width;
mod lifecycle;
#[cfg(test)]
mod lifecycle_cache_tests;
#[cfg(test)]
mod lifecycle_tests;
mod logit_dump;
mod logit_processors;
mod logprobs;
pub mod loop_steer;
mod min_tokens_ban;
mod mod_helpers;
pub use mod_helpers::capture_runtime_handle;
pub mod dumps;
pub mod levers;
pub mod limits;
mod mtp_accept_debug;
mod mtp_bootstrap_step;
mod mtp_dcut;
mod mtp_deep_depth;
mod mtp_depth_ladder;
mod mtp_gate;
mod mtp_step;
mod mtp_step_trace;
pub(crate) mod mtp_timing;
#[cfg(test)]
mod ngram_accounting_tests;
mod phase_continue_prefills;
mod phase_promote_prefills;
mod phase_start_prefills;
mod preempt;
#[cfg(test)]
mod preempt_tests;
mod prefill_a_step;
mod prefill_a_step_params;
mod prefill_b_step;
mod prefill_burst;
mod prefill_multi;
mod prefill_normalization;
mod prefill_preempt;
mod repetition;
mod rollback;
mod sample_step;
pub mod sched_ctx;
pub mod score;
mod shared_prefix;
#[cfg(test)]
mod slot_compaction_tests;
pub mod snapshot;
mod spec_capacity;
pub mod spec_stats;
mod spec_step;
mod ssm_decode_ring;
mod strict_spec;
mod swap_gate;
mod teardown;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod think_skip_tests;
pub(crate) mod tool_markers;
mod ttft_trace;
mod types;
#[cfg(test)]
mod verify_bias_tests;
#[cfg(test)]
mod verify_commit_tests;
mod verify_dflash_batch_step;
mod verify_dflash_step;
mod verify_k2_step;
mod verify_k3_step;
mod verify_k4_batch_step;
mod verify_k4_step;
mod verify_k4_verdict;
mod verify_pipeline_helper;
mod vision_release;
pub mod vocab_masks;

use beam_prefill::resolve_beam_hyp;
use confidence::*;
use decode_logits_content::*;
use decode_logits_seq::*;
use decode_logits_step::*;
use decode_step::*;
use emit_step::*;
pub use helpers::WatchdogParams;
pub(crate) use helpers::parse_disable_watchdogs;
pub use helpers::resolve_content_loop_watchdog;
use helpers::*;
pub use helpers::{CONTENT_LOOP_PERIOD_MAX, CONTENT_LOOP_PERIOD_MIN};
use lifecycle::*;
use logprobs::*;
use mod_helpers::*;
use mtp_bootstrap_step::*;
use mtp_step::*;
use phase_continue_prefills::{SpecStep, continue_in_progress_prefills};
use phase_start_prefills::start_new_requests;
use prefill_a_step::*;
use prefill_b_step::*;
use repetition::*;
use rollback::{RollbackOutcome, rollback_to_boundary};
use sample_step::*;
use spec_step::*;
use ssm_decode_ring::SsmDecodeRing;
use types::*;
use verify_dflash_batch_step::*;
use verify_dflash_step::*;
use verify_k2_step::*;
use verify_k3_step::*;
use verify_k4_batch_step::*;
use verify_k4_step::*;
use verify_k4_verdict::*;
// verify_pipeline_helper is referenced via fully-qualified
// `crate::scheduler::verify_pipeline_helper::...` from sibling step
// files (verify_k2/k3/k4/dflash + spec_step), so no `use` import.

// Re-exports threaded through `use super::*;` in sibling step files —
// keep these imports here even though `run` itself doesn't reference all
// of them directly (see scheduler/decode_step.rs etc.).
use anyhow::Result;
use parking_lot::{Condvar, Mutex};
use spark_model::traits::{Model, SequenceState};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_spill::KvSpillManager;
use spark_runtime::sampler::{
    SamplingParams, apply_penalties_and_bias, sample_with_params, sample_with_params_history,
};

use std::sync::Arc;
use std::time::Instant;

use crate::api::{GrammarSpec, InferenceRequest, InferenceResponse, StreamEvent};
use crate::grammar::{GrammarEngine, GrammarState};
use crate::ngram::NgramProposer;
use crate::scheduling_policy::SchedulingPolicy;

/// A runtime LoRA adapter control command, applied by the scheduler at a
/// QUIESCENT point (no in-flight decode) so it never races a graph replay or a
/// live delta read.
pub enum LoraCommand {
    /// Rotate the globally-active adapter to a RESIDENT slot by NAME.
    Rotate(String),
    /// Dynamically LOAD the adapter at `dir` into pool `slot` (pool-size-1
    /// per-request weight change) and make it that slot's resident adapter.
    LoadIntoSlot {
        name: String,
        dir: std::path::PathBuf,
        slot: usize,
    },
    /// Task #27: demand-driven RDMA PROMOTE of a stageable-but-not-resident
    /// adapter from the peer into a cache pool slot (victim chosen on the model
    /// thread), then make it active. The chosen slot + any evicted name flow
    /// back through the ack. `peft` supplies the r/alpha the peer manifest lacks.
    Promote {
        peer_addr: String,
        adapter_id: String,
        name: String,
        peft: atlas_core::config::PeftAdapterConfig,
    },
    /// No-RDMA sibling of [`Self::Promote`]: demand-driven DISK promote of a
    /// stageable-but-not-resident adapter loaded from `dir` into a cache pool
    /// slot (victim chosen on the model thread), then made active. The chosen
    /// slot + any evicted name flow back through the ack. No `peft`: the disk
    /// swap re-parses the dir's `adapter_config.json`.
    PromoteDisk {
        name: String,
        dir: std::path::PathBuf,
    },
}

/// Successful result of a [`LoraCommand`] applied at quiescence. Rotate/Load
/// return [`LoraAck::Done`]; a Promote returns the resolved cache slot (which the
/// HTTP miss path uses as the request's `adapter_slot`) and any evicted adapter
/// name (so the caller drops its stale name->slot overlay entry).
#[derive(Debug, Clone)]
pub enum LoraAck {
    Done,
    Promoted {
        slot: usize,
        evicted: Option<String>,
    },
}

/// A LoRA control command plus the oneshot ack the HTTP handler awaits
/// (`Ok(ack)` on success, `Err(reason)` on unknown adapter / rotation not armed /
/// load failure / pool full).
pub type LoraRotation = (
    LoraCommand,
    tokio::sync::oneshot::Sender<Result<LoraAck, String>>,
);

/// Run the scheduler loop on the current thread.
#[allow(clippy::too_many_arguments)]
/// How many concurrent sequences may speculate. Default 16, override with
/// `ATLAS_MTP_MAX_SEQS` (`=1` restores the single-sequence-only gate).
///
/// `step_mtp` is index-correct over the active slice, so raising this runs
/// MTP over n sequences per step. With the batched K=4 verify wired
/// (`verify_k4_batch_step.rs`), verify-ready K=4 grammarless sequences are
/// verified in ONE eager n*4-row forward (weights read once); anything the
/// model can't batch (EP, HSS, LoRA, grammar, non-uniform K, DFlash) falls
/// back to the serialized per-seq loop that MEASURED (2026-07-27) collapses
/// throughput: cap=4 at C=4 25.8 vs 48.5 MTP-off. Kill switch for A/B:
/// `ATLAS_NO_MTP_BATCH_VERIFY` (presence) forces that serialized loop.
fn mtp_max_seqs() -> usize {
    // SSOT moved to `spark_model::speculative::mtp_max_seqs()` (batched-MTP
    // E1/E2): the model-side single-sequence MTP structures (catchup ring,
    // refeed labels, carry slot) gate on the SAME value the scheduler gates
    // dispatch on. Same parse; default 16 since 2026-07-29 (was 8, and 1
    // before the batched multi-seq verify + propose in
    // `verify_k4_batch_step.rs` removed the serialization that made cap=1
    // mandatory — C=4 cap=4: 25.8 serialized -> 49.0 batched vs 48.5
    // MTP-off). `ATLAS_MTP_MAX_SEQS=8` restores the round-3 cap, `=1` the
    // old single-sequence-only gate.
    spark_model::speculative::mtp_max_seqs()
}

pub fn run(
    mut model: Box<dyn Model>,
    request_rx: tokio::sync::mpsc::Receiver<InferenceRequest>,
    rotation_rx: tokio::sync::mpsc::Receiver<LoraRotation>,
    score_rx: tokio::sync::mpsc::Receiver<score::ScoreJob>,
    eos_tokens: Vec<u32>,
    max_batch_size: usize,
    use_speculative: bool,
    dflash_verify_raw_argmax: bool,
    num_drafts: usize,
    policy: Box<dyn SchedulingPolicy>,
    max_prefill_tokens: usize,
    max_batch_tokens: usize,
    use_self_speculative: bool,
    use_ngram_speculative: bool,
    ngram_cache_path: Option<std::path::PathBuf>,
    swap_space_gb: usize,
    high_speed_swap_cfg: Option<spark_storage::HighSpeedSwapConfig>,
    block_size: usize,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    mut grammar_engine: Option<GrammarEngine>,
    adaptive_sampling: bool,
    mut session_manager: crate::session_manager::SessionSsmManager,
    spontaneous_think_budget: u32,
    // Per-token masks for THIS model's vocabulary. Carried rather than read
    // from a process-wide static: they are indexed by token id and are
    // meaningless against a different tokenizer.
    vocab_masks: crate::scheduler::vocab_masks::VocabMasks,
    // This model's hard stops: two tokenizer-resolved token ids and the
    // served-context ceiling. Carried for the same reason as `vocab_masks`.
    limits: crate::scheduler::limits::SchedLimits,
    // This model's MODEL.toml `[behavior]` watchdog tunables.
    watchdog: crate::scheduler::helpers::WatchdogParams,
    // Shared with the dashboard, which toggles the loop watchdog mid-run.
    levers: std::sync::Arc<crate::scheduler::levers::SchedLevers>,
    // Shared with the dashboard, which polls it for the queue/KV display.
    snapshot: std::sync::Arc<crate::scheduler::snapshot::SnapshotCell>,
) {
    // Everything this run needs that is derived from the model rather than the
    // request. The levers were twenty-odd `ATLAS_*` statics; they are resolved
    // once here and read through `sched` from every step function.
    let sched =
        crate::scheduler::sched_ctx::SchedCtx::new(vocab_masks, levers, snapshot, limits, watchdog);
    model
        .bind_gpu_to_thread()
        .expect("Failed to bind CUDA context to scheduler thread");
    let use_mtp = use_speculative && model.has_proposer();
    let num_drafts = if use_mtp || use_self_speculative || use_ngram_speculative {
        num_drafts.max(1)
    } else {
        0
    };
    let chunked = max_prefill_tokens > 0;
    // Throughput-aware MTP gate: when MTP is requested, measure the verify-step
    // cost multiplier over the first decode steps of the first lone-sequence
    // session and auto-disable MTP if it is provably net-negative. Only armed
    // for the pure-MTP path (not ngram/self/dflash, which have their own
    // economics and proposers).
    let mut mtp_gate = if use_mtp && !sched.levers.mtp_gate_force {
        Some(mtp_gate::MtpGate::new(num_drafts))
    } else {
        if use_mtp && sched.levers.mtp_gate_force {
            tracing::warn!(
                "--mtp-gate force: MTP throughput gate DISARMED (diagnostic; \
                 verify runs even where the gate would measure it net-negative)"
            );
        }
        None
    };
    let mut ngram_proposer = if use_ngram_speculative {
        // Chains cap at the model's verify width (mHC highway has MoE arms
        // for K=2/3 only → flash-next verifies K=3 max) and at K=4 hard.
        let chain_cap = num_drafts.min(model.verify_max_drafts().unwrap_or(3)).min(
            if model.eager_prompt_lookup() {
                usize::MAX
            } else {
                3
            },
        );
        Some(if model.eager_prompt_lookup() {
            NgramProposer::new(4)
                .with_chain_and_cache(chain_cap, None)
                .prompt_lookup_only()
        } else {
            NgramProposer::new(4).with_chain_and_cache(chain_cap, ngram_cache_path)
        })
    } else {
        None
    };
    tracing::info!(
        "Scheduler started (batched mode, max_batch={max_batch_size}, mtp={}, ngram={}, num_drafts={num_drafts}, policy={}, chunked_prefill={}, max_prefill_tokens={})",
        use_mtp,
        use_ngram_speculative,
        policy.name(),
        chunked,
        if chunked { max_prefill_tokens } else { 0 },
    );
    // MTP verify-pool slot coverage (bs>32 reserve diet): spec dispatch is
    // additionally gated on every active slot being < this cap — the SAME
    // number `SsmStatePool::new` sizes the intermediate/checkpoint pools to
    // and preflight reserves for (SSOT: `ssm_reserve::mtp_state_slots`).
    // Only SSM models have those pools; pure-attention models keep spec
    // ungated. Equals max_batch at bs<=32 (guard vacuous). Read once at
    // startup like every other env-derived policy value.
    let spec_slot_cap = if model.has_ssm_layers() {
        spark_model::ssm_reserve::mtp_state_slots(max_batch_size)
    } else {
        max_batch_size
    };
    if spec_slot_cap < max_batch_size {
        tracing::info!(
            "MTP verify pools cover {spec_slot_cap}/{max_batch_size} SSM slots — \
             sequences on uncovered slots plain-decode until compaction moves them \
             down (kill switch ATLAS_MTP_POOL_FULL_WIDTH restores full width)"
        );
    }

    // Holo "always-on fused mixed step" gate (default OFF). When OFF the
    // scheduler behaves EXACTLY as today (binary should_prefill, no slice
    // budget). When ON, an active decode + an in-progress prefill always
    // takes a fused mixed step sized by the policy's prefill_slice_budget
    // so decode never starves during a prefill burst. Read once at startup.
    let always_mixed = std::env::var("ATLAS_HOLO_ALWAYS_MIXED")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if always_mixed {
        tracing::info!("ATLAS_HOLO_ALWAYS_MIXED=on: fused mixed step always-on (slice-budget)");
    }

    // Depth-aware admission watermark (PCND: explicit default = the served
    // context ceiling, i.e. reserve each request's own max_tokens; see
    // `admission` module docs and ATLAS_KV_ADMIT_WATERMARK).
    let admit_watermark = admission::resolve_admit_watermark(sched.limits.max_seq_len);
    let mut prefix_admit = shared_prefix::SharedPrefix::default();
    let mut burst = prefill_burst::PrefillBurst::new(prefill_burst::BurstConfig::from_env());

    let pending = Arc::new((
        Mutex::new(PendingQueue {
            requests: Vec::new(),
            closed: false,
            rotations: Vec::new(),
            scores: Vec::new(),
        }),
        Condvar::new(),
    ));

    // Receiver thread: blocks on channel, signals scheduler via condvar.
    let p = Arc::clone(&pending);
    std::thread::spawn(move || {
        let mut rx = request_rx;
        while let Some(req) = rx.blocking_recv() {
            if ttft_trace::enabled() {
                ttft_trace::arrive(&req.prompt_tokens_arc());
            }
            p.0.lock().requests.push(req);
            p.1.notify_one();
        }
        p.0.lock().closed = true;
        p.1.notify_one();
    });

    // Rotation receiver thread: LoRA adapter-rotation control requests land in
    // `pending.rotations` (never the sequence queue) and wake the scheduler via
    // the SAME condvar. The scheduler applies them at a quiescent point.
    let pr = Arc::clone(&pending);
    std::thread::spawn(move || {
        let mut rx = rotation_rx;
        while let Some(rot) = rx.blocking_recv() {
            pr.0.lock().rotations.push(rot);
            pr.1.notify_one();
        }
    });

    // Score receiver thread: `/v1/score` jobs land in `pending.scores` (a
    // bounded backlog, see `score::admit`) and run at the same quiescent
    // point as rotations (see `score.rs`).
    let ps = Arc::clone(&pending);
    std::thread::spawn(move || {
        let mut rx = score_rx;
        while let Some(job) = rx.blocking_recv() {
            if score::admit(&mut ps.0.lock().scores, job) {
                ps.1.notify_one();
            }
        }
    });

    // Dedicated CUDA stream + event for prefill compute-copy overlap.
    let prefill_stream = model
        .create_stream()
        .expect("Failed to create prefill CUDA stream");
    let prefill_event = model
        .create_event()
        .expect("Failed to create prefill CUDA event");

    let mut active: Vec<ActiveSeq> = Vec::new();
    let mut prefilling: Vec<PrefillInProgress> = Vec::new();
    let mut swapped: Vec<SwappedSeq> = Vec::new();
    let mut preempted: Vec<PreemptedSeq> = Vec::new();
    let spill_pool = preempt::spill_pool_enabled(&*model, swap_space_gb);
    let mut spill_manager: Option<KvSpillManager> = if spill_pool {
        let max_bytes = swap_space_gb as u64 * 1024 * 1024 * 1024;
        // Per-PROCESS directory. `KvSpillManager::new` wipes stale `swap_*` files
        // on construction, which is correct for a restart and correct across a
        // hot-swap (the old scheduler is joined before the new one is built, so
        // they never overlap) — but a SHARED path means two `spark serve`
        // processes on one box wipe each other's live spill files. That is a
        // pre-existing hazard this work surfaced rather than introduced.
        let spill_dir = std::env::temp_dir().join(format!("atlas-swap-{}", std::process::id()));
        match KvSpillManager::new(spill_dir.clone(), max_bytes) {
            Ok(mgr) => {
                tracing::info!("Swap space: {swap_space_gb} GB at {}", spill_dir.display());
                Some(mgr)
            }
            Err(e) => {
                tracing::error!("Failed to initialize swap space: {e:#}");
                None
            }
        }
    } else {
        None
    };

    install_high_speed_swap(&*model, high_speed_swap_cfg);

    let mut snapshot_steps: u64 = 0;
    loop {
        // ── Latched GPU fault: stop scheduling, NOW ──
        // A destroyed CUDA context is not a per-request failure: every later
        // driver call in this process returns the same sticky status, so
        // continuing to loop only produced hours of 500s with the port open
        // and ~100 GB held (D-4 aftermath — the latch fired, the 503s and the
        // exit path in `main.rs` were both correct, and this loop never gave
        // control back to them). Mark every in-flight sequence an engine error
        // and break: the drain below the loop finishes them with reason
        // "error" and releases the model, and `main.rs` exits
        // `EXIT_GPU_FAULT` off the same latch.
        if let Some(reason) = atlas_core::fault::global().fault() {
            tracing::error!(
                "GPU fault latched — scheduler stopping: {reason}; \
                 finishing {} active sequence(s) with an engine error",
                active.len()
            );
            for a in active.iter_mut() {
                if a.engine_error.is_none() {
                    a.engine_error = Some(format!("gpu_fault: {reason}"));
                }
                a.finished = true;
            }
            break;
        }
        // ── Drain pending → start prefill (chunked or full) ──
        // The `t_loop_*` brackets attribute the out-of-step GAP the
        // ATLAS_MTP_TIMING summary reports (see mtp_timing::Phase::Gap): each
        // records one scheduler-tick section. `record` no-ops when the env is
        // unset; the Instant::now() reads are the documented residual cost.
        let t_loop = std::time::Instant::now();
        // A prefill pass paused between layers (`layer_yield`) holds the
        // arena until it ends: nothing is admitted meanwhile, as nothing was
        // while its chunk ran whole. Requests wait in `pending`.
        let pass_paused = prefilling.iter().any(|p| p.paused.is_some());
        let new_reqs = if pass_paused {
            Vec::new()
        } else {
            drain_pending_requests(
                &pending,
                &active,
                &prefilling,
                &*policy,
                max_batch_size,
                model.has_shared_prompt_capture(),
                // Parked sequences (spilled or requeued) are waiting on blocks,
                // not on new requests — never block on the request condvar while
                // any exist, or an empty active set would strand them forever.
                !(swapped.is_empty() && preempted.is_empty()),
            )
        };
        // ── Depth-aware admission: queue what cannot fit its decode depth ──
        // (admit-then-preempt was the C=128 thrash; see `admission` docs).
        let new_reqs = admission::gate_admissions(
            &*model,
            &pending,
            new_reqs,
            &active,
            &prefilling,
            &swapped,
            &preempted,
            admit_watermark,
            sched.limits.max_seq_len,
            block_size,
        );
        // ── Shared-prefix admission: hold requests that share a long prefix
        // with a prefill in flight until it plants a checkpoint there
        // (`ATLAS_GLM_PC_INFLIGHT`; a no-op otherwise). ──
        let (new_reqs, pc_plants) = shared_prefix::admit(
            &*model,
            &pending,
            new_reqs,
            &mut prefilling,
            chunked,
            &mut prefix_admit,
        );
        sched.timing.record(mtp_timing::Phase::LoopDrain, t_loop);

        // ── Publish the observability snapshot (one uncontended lock + a
        // ~72-byte memcpy per tick; see scheduler/snapshot.rs). ──
        snapshot_steps += 1;
        let t_loop = std::time::Instant::now();
        {
            let (mtp_mode, delivered_tps) = match mtp_gate.as_ref() {
                Some(g) => g.observe(),
                None => (snapshot::MtpModeSnap::Off, 0.0),
            };
            sched.snapshot.publish(snapshot::SchedulerSnapshot {
                active_seqs: active.len() as u32,
                prefilling_seqs: prefilling.len() as u32,
                swapped_seqs: (swapped.len() + preempted.len()) as u32,
                pending_len: new_reqs.len() as u32,
                kv_blocks_free: model.num_free_blocks() as u32,
                kv_blocks_total: model.num_total_blocks() as u32,
                ssm_slots_used: session_manager.session_count() as u32,
                ssm_slots_total: session_manager.total_slots() as u32,
                mtp_mode,
                delivered_tps,
                steps_total: snapshot_steps,
                published_at: std::time::Instant::now(),
            });
        }
        sched.timing.record(mtp_timing::Phase::LoopSnapshot, t_loop);

        // ── Apply queued LoRA adapter rotations at a QUIESCENT point ──
        // Only when nothing is in flight (no active decode, no in-progress
        // prefill, no just-drained request, AND no sequence spilled to disk) so
        // the re-point/promote never races a live delta read or a graph replay.
        // `swapped` MUST be empty too: a spilled sequence has RELEASED its adapter
        // ref (#25), so without this gate a Promote/swap could evict/re-stage the
        // slot its KV was computed under and corrupt it on resume (#27 FINDING 1 /
        // #31). Otherwise the commands stay queued and retry once the batch drains.
        if active.is_empty()
            && prefilling.is_empty()
            && new_reqs.is_empty()
            && swapped.is_empty()
            && preempted.is_empty()
        {
            let rotations = std::mem::take(&mut pending.0.lock().rotations);
            for (cmd, ack) in rotations {
                let res = match cmd {
                    LoraCommand::Rotate(name) => {
                        let r = model
                            .set_active_lora(&name)
                            .map(|()| LoraAck::Done)
                            .map_err(|e| format!("{e:#}"));
                        if let Err(ref e) = r {
                            tracing::warn!("LoRA rotation to '{name}' failed: {e}");
                        }
                        r
                    }
                    LoraCommand::LoadIntoSlot { name, dir, slot } => {
                        let r = model
                            .swap_lora_from_disk(&dir, &name, slot)
                            .map(|()| LoraAck::Done)
                            .map_err(|e| format!("{e:#}"));
                        if let Err(ref e) = r {
                            tracing::warn!("LoRA disk swap '{name}' -> slot {slot} failed: {e}");
                        }
                        r
                    }
                    LoraCommand::Promote {
                        peer_addr,
                        adapter_id,
                        name,
                        peft,
                    } => {
                        let r = model
                            .promote_lora_from_peer(&peer_addr, &adapter_id, &name, peft)
                            .map(|(slot, evicted)| LoraAck::Promoted { slot, evicted })
                            .map_err(|e| format!("{e:#}"));
                        if let Err(ref e) = r {
                            tracing::warn!("LoRA promote '{name}' failed: {e}");
                        }
                        r
                    }
                    LoraCommand::PromoteDisk { name, dir } => {
                        let r = model
                            .promote_lora_from_disk(&dir, &name)
                            .map(|(slot, evicted)| LoraAck::Promoted { slot, evicted })
                            .map_err(|e| format!("{e:#}"));
                        if let Err(ref e) = r {
                            tracing::warn!("LoRA disk-promote '{name}' failed: {e}");
                        }
                        r
                    }
                };
                let _ = ack.send(res);
            }
            // One score pass per quiescent tick; the rest stay queued.
            if !pending.0.lock().scores.is_empty() {
                let budget =
                    score::ScoreBudget::new(model.score_capacity(), max_batch_size, block_size)
                        .with_vision_rows(model.vision_row_limits().0);
                // Wait for pack reads (bounded) while too few are ready. The
                // queue is taken out of its lock while the model is asked
                // (reads, host allocations), so handlers never wait on it;
                // jobs admitted meanwhile go behind it (the backlog bound can
                // be passed by those few).
                let give_up = std::time::Instant::now() + score::READ_WAIT;
                let jobs = loop {
                    let mut queue = std::mem::take(&mut pending.0.lock().scores);
                    score::prune(&mut queue);
                    let (ready, reading) = score::readiness(&*model, &queue);
                    let reading = reading && std::time::Instant::now() < give_up;
                    let jobs = score::take_tick(&mut queue, &budget, &ready, reading);
                    {
                        let mut p = pending.0.lock();
                        queue.append(&mut p.scores);
                        p.scores = queue;
                    }
                    match jobs {
                        Some(jobs) => break jobs,
                        None => model.score_packs_wait(std::time::Duration::from_millis(20)),
                    }
                };
                score::run_jobs(&*model, jobs, prefill_stream, &budget);
            }
        }
        if new_reqs.is_empty() && active.is_empty() && prefilling.is_empty() {
            // Receiver thread was closed (shutdown).
            let pending_closed = pending.0.lock().closed;
            if pending_closed {
                break;
            }
        }

        // ── Swap-out: evict active sequences to disk when blocks run low ──
        if let Some(ref mut spill) = spill_manager {
            for req in &new_reqs {
                // Only the blocks this request will allocate: its cached prefix
                // is handed over by the lookup (`swap_gate`).
                let blocks_needed = swap_gate::blocks_for_admission(
                    &*model,
                    &req.prompt_tokens_arc(),
                    req.adapter_slot(),
                    block_size,
                );
                // Reclaim from the prefix cache BEFORE paying disk I/O for a live
                // sequence. Cached blocks are a pure optimization; a swapped-out
                // sequence is in-flight work that costs a write now and a read
                // plus realloc later. This gate reads `num_free_blocks()`, which
                // counts only UNHELD blocks — and the cache legitimately pins
                // everything it caches, so "free" sits near zero on a warm server
                // while thousands of blocks remain reclaimable. Measured at C=4 on
                // a 8869-block pool: 10 swap-outs of ~40-block sequences followed
                // by 16 swap-ins, all of it avoidable churn.
                loop {
                    let free = model.num_free_blocks();
                    if free >= blocks_needed
                        || model.reclaim_prefix_blocks(blocks_needed - free) == 0
                    {
                        break;
                    }
                }
                while model.num_free_blocks() < blocks_needed && !active.is_empty() {
                    let victim_idx = active
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| a.grammar_state.is_none())
                        .max_by_key(|(_, a)| a.seq.block_table.len())
                        .map(|(i, _)| i);
                    let Some(victim_idx) = victim_idx else {
                        tracing::warn!("No swappable sequences (all grammar-active)");
                        break;
                    };
                    match swap_out_sequence(&*model, &mut active, victim_idx, spill) {
                        Ok(s) => {
                            tracing::info!(
                                "Swap-out: evicted seq (seq_len={}, blocks={}) to disk",
                                s.seq_len,
                                s.num_blocks,
                            );
                            swapped.push(s);
                        }
                        Err(e) => {
                            tracing::error!("Swap-out failed: {e:#}");
                            break;
                        }
                    }
                }
            }
        }

        // Every finished prefill passed through `active`: its pixels (and
        // their in-flight vision permits) are no longer needed.
        vision_release::release_prefilled_pixels(&mut active);

        // ── Start new requests ──
        let t_loop = std::time::Instant::now();
        let prefill_queue_was_empty = prefilling.is_empty();
        let active_before = active.len();
        let in_flight_before = active_before + prefilling.len();
        let decoding_before = !active.is_empty();
        ttft_trace::begin_tick();
        start_new_requests(
            &*model,
            &sched,
            new_reqs,
            pc_plants,
            chunked,
            always_mixed,
            max_prefill_tokens,
            max_batch_tokens,
            &eos_tokens,
            prefill_stream,
            prefill_event,
            &mut grammar_engine,
            spontaneous_think_budget,
            think_end_token,
            think_start_token,
            tool_call_start_token,
            tool_call_end_token,
            &mut active,
            &mut prefilling,
        );
        sched.timing.record(mtp_timing::Phase::LoopAdmit, t_loop);
        // ── ATLAS_PREFILL_BURST: more short prompts already waiting → drain
        // them before this tick's decode (`prefill_burst`; off by default). ──
        if burst.enabled() {
            let (pending_n, pending_tokens) = prefill_burst::pending_load(&pending);
            let in_flight = active.len() + prefilling.len();
            let view = prefill_burst::TickView {
                admitted: in_flight.saturating_sub(in_flight_before),
                pending: pending_n,
                pending_tokens,
                prefilling: prefilling.len(),
                in_flight,
                max_batch: max_batch_size,
            };
            if burst.hold(Instant::now(), &view) {
                continue;
            }
        }

        // ── Continue in-progress prefills ──
        let t_loop = std::time::Instant::now();
        let mut step_trace = mtp_step_trace::begin(&active);
        let mut rode: Vec<usize> = Vec::new();
        let spec_step = SpecStep {
            num_drafts: model
                .verify_max_drafts()
                .map_or(num_drafts, |max| num_drafts.min(max)),
            dflash_verify_raw_argmax: use_mtp && dflash_verify_raw_argmax,
        };
        // A new prompt's first chunk ran inline just above. Under EP, or
        // while sequences were decoding, end the tick before its second
        // chunk: decoders get their step, and prompts that arrived during
        // the first chunk are admitted at the next boundary (two
        // back-to-back 8K chunks held both ~6 s under EP; on Inkling 2 Mini
        // a stream beside a 32K-token prompt waited 3.47 s for two 8K
        // chunks, 2.09 s for one).
        // (ATLAS_GLM_WARM_CHUNK_RUN: not when that chunk computed nothing.
        // ATLAS_GLM_PREFILL_YIELD_MS: nor when it queued its first chunk for
        // the continue phase, which then ran nothing yet.)
        let head_just_started =
            (model.is_ep() || decoding_before || phase_continue_prefills::decode_share::enabled())
                && ((decoding_before && active.len() > active_before)
                    || (prefill_queue_was_empty
                        && prefilling.first().is_some_and(|p| {
                            !phase_continue_prefills::follows_first_chunk(p)
                                && !phase_continue_prefills::layer_yield::queued(
                                    &sched.levers,
                                    &*model,
                                    p,
                                )
                        })));
        let did_mixed_step = !head_just_started
            && continue_in_progress_prefills(
                &*model,
                &*policy,
                &mut active,
                &mut prefilling,
                max_prefill_tokens,
                max_batch_tokens,
                always_mixed,
                prefill_stream,
                prefill_event,
                use_mtp,
                use_self_speculative,
                use_ngram_speculative,
                think_end_token,
                think_start_token,
                tool_call_start_token,
                tool_call_end_token,
                adaptive_sampling,
                &sched,
                &spec_step,
                &mut rode,
            );
        sched.timing.record(mtp_timing::Phase::LoopPrefill, t_loop);
        if did_mixed_step {
            mtp_step_trace::note_kind("mixed");
        }
        mtp_step_trace::note_rode(&rode);

        if active.is_empty() {
            phase_continue_prefills::decode_share::note_idle();
            // Every sequence can be parked (decode-preempted/spilled) with
            // nothing new admitted; the resume passes at the tail of the
            // loop sit AFTER decode, which this `continue` skips — so give
            // requeued victims their resume chance here or an otherwise
            // idle server would strand them.
            // Not beside a paused prefill pass: a resume prefills, on its arena.
            if !preempted.is_empty() && !prefilling.iter().any(|p| p.paused.is_some()) {
                preempt::resume_preempted_seqs(
                    &*model,
                    &mut active,
                    &mut preempted,
                    max_batch_size,
                    block_size,
                );
            }
            if active.is_empty() {
                continue;
            }
        }

        // Owners whose verify rode this tick's prefill chunk already stepped;
        // they rejoin before retirement.
        let rode_seqs: Vec<ActiveSeq> = if rode.is_empty() {
            Vec::new()
        } else {
            let (rode_seqs, rest) = std::mem::take(&mut active)
                .into_iter()
                .partition(|a| rode.contains(&a.seq.slot_idx));
            active = rest;
            rode_seqs
        };

        // Skip decode when mixed_forward already processed decode logits.
        mtp_step_trace::mark_decode(&mut step_trace, &active);
        let ttft_step = ttft_trace::step_begin();
        if !did_mixed_step && !active.is_empty() {
            phase_continue_prefills::decode_share::note_decode_step();
            // Ensure any in-flight prefill work on the prefill stream is complete
            // before decode starts on the default stream.
            if !prefilling.is_empty() {
                let _ = model.record_event(prefill_event, prefill_stream);
                let _ = model.stream_wait_event(model.default_stream(), prefill_event);
            }

            // Build the verify-time LogitsContext once per step: the
            // tokenizer special-token IDs the verify pipeline needs to
            // run the same 8-stage logits processors the non-MTP path
            // applies (mid-word/post-close/tool-during-think/forced-
            // think-end/pin-tool-call/forced-token/grammar). Without
            // this context the MTP/spec verify path emits unmasked
            // GPU-argmax tokens (Phase C-2 root cause, 2026-05-24).
            let verify_ctx = sched.verify_logits_ctx(
                think_end_token,
                think_start_token,
                tool_call_start_token,
                tool_call_end_token,
            );
            // Spec-resume guard (ATLAS_DFLASH_RESUME_GUARD=N, default 0 = off):
            // keep the first N post-`</think>` tokens on plain serial decode.
            // The T=0 verify-vs-decode low-margin flips measured 2026-07-07
            // concentrate in the answer's opening tokens; serial-decoding that
            // window sidesteps them while leaving the high-accept answer body
            // speculated. N=0 preserves exact prior behavior.
            let dflash_resume_guard = sched.levers.dflash_resume_guard;
            // ATLAS_DFLASH_SPEC_THINK=1: DFlash raw-argmax may speculate
            // inside `<think>`. Standard MTP already verifies during think.
            // DFlash raw-argmax does not run ForcedThinkEnd, so it stays
            // serial-in-think unless this lever is on. Resume guard still
            // serial-decodes the spec-entry window. A bit-exact verify
            // (`ATLAS_QWEN4EXP_EXACT_VERIFY=1`, or `ATLAS_EXACT_VERIFY=1` on
            // qwen3_5, DFlash included) counts as the opt-in for a single
            // sequence: speculating there is lossless.
            let dflash_spec_think = mtp_gate::spec_think_for(
                sched.levers.dflash_spec_think,
                model.verify_bit_exact(),
                model.batch_verify_bit_exact(),
                active.len(),
            );
            // Strict structured-output sequences speculate too where the
            // verify grammar-masks row by row (`strict_spec::enabled`: the GLM
            // split head's DFlash lane, or any full-logits verify). Anywhere
            // else they stay serial.
            let strict_spec =
                strict_spec::enabled(&sched.levers, &*model, dflash_verify_raw_argmax);
            // Spec dispatch additionally requires every active sequence's
            // SSM slot to be covered by the MTP verify state pools
            // (intermediates + checkpoints), which are sized to
            // `ssm_reserve::mtp_state_slots(max_batch_size)` slots — the
            // bs>32 reserve diet. Vacuously true at bs<=32 (slots are
            // always < bs <= cap). At bs>32 a transiently high-slotted
            // sequence (LIFO free-list claim after churn) plain-decodes
            // until retirement-time compaction migrates it under the cap;
            // the `else` branch below already clears its stale drafts.
            // Kill switch ATLAS_MTP_POOL_FULL_WIDTH (presence) restores
            // full-width pools and makes this guard vacuous at any bs.
            let spec_slots_covered = active.iter().all(|a| a.seq.slot_idx < spec_slot_cap);
            // WIDTH half of the runtime speculation regime (wave 47). The
            // depth once engaged is `adaptive_rung::drafts_for`; whether we
            // engage at all is this predicate, and it is what lets ONE serve
            // cover the whole concurrency ladder. Recorded (not decided) in
            // `adaptive_rung` so both halves of the regime report from one
            // place — no parallel accounting, the value below is the one the
            // dispatch chain actually uses.
            let spec_width_ok = active.len() <= mtp_max_seqs()
                && (!dflash_verify_raw_argmax || dflash_width::spec_width_ok(active.len()))
                // a batch held to plain decode (`adaptive_spec::judge_narrow`)
                && !(dflash_verify_raw_argmax && adaptive_spec::plain_hold_step(&mut active));
            // Conservative bound: multi-sequence verify batches and the
            // n-gram lane stop at the QSA inert bound. A sequence speculating
            // ALONE on the MTP lane may go past it when the model serves an
            // active selection per row (`verify_context_limit` -> `None`).
            let verify_ctx_limit_batched = model.verify_context_limit_multi_seq();
            let verify_ctx_limit = mtp_gate::qsa_latch::mtp_verify_limit(
                active.len(),
                model.verify_context_limit(),
                verify_ctx_limit_batched,
            );
            // D-2a latch: a sequence admitted just BELOW the bound gets a
            // verify step that ingests num_drafts + 1 rows ACROSS it, so the
            // NEXT verify runs with an ACTIVE QSA selection on the batched
            // ms path — which refuses it and finishes the request. Decline
            // MTP for any sequence whose next verify could land at/past the
            // bound; the `disable_mtp` flag makes the log fire once per
            // sequence and the serial lane serves active QSA per-seq.
            for a in active.iter_mut() {
                if !a.disable_mtp
                    && verify_ctx_limit.is_some_and(|lim| {
                        mtp_gate::qsa_latch::crosses_inert_bound(a.seq.seq_len, num_drafts, lim)
                    })
                {
                    a.disable_mtp = true;
                    tracing::info!(
                        "mtp declined: qsa_active seq_len={} num_drafts={} lim={}",
                        a.seq.seq_len,
                        num_drafts,
                        verify_ctx_limit.unwrap_or(0),
                    );
                }
            }
            if use_mtp {
                adaptive_rung::note_width_regime(active.len(), spec_width_ok);
            }
            // Past the QSA inert bound the verify paths refuse an ACTIVE
            // selection (VerifyUnsupportedWithActiveQsa) and a verify error
            // finishes the request — the ngram lane declines to serial the
            // same way the MTP lane does. Pending drafts are dropped: they
            // were never forwarded, so discarding them needs no rewind.
            if use_ngram_speculative
                && active.len() == 1
                && verify_ctx_limit_batched.is_some_and(|lim| active[0].seq.seq_len >= lim)
                && !active[0].pending_drafts.is_empty()
            {
                active[0].pending_drafts.clear();
                active[0].pending_draft_conf.clear();
            }
            // Sampled requests decline the ngram lane: the verify pick is
            // drawn from the sampled distribution, so a deterministic
            // n-gram draft can only match by coincidence — pure verify
            // overhead (measured −4% tok/s at temp 0.8 on Flash-Next).
            // pending_drafts can only have been set under this same gate,
            // so a non-greedy seq never carries drafts to drain.
            // A requested-but-declined ngram lane is otherwise INVISIBLE: the
            // QSA-inert-bound reason fires on every long prompt, silently, and
            // a serve where the lane never ran is indistinguishable from one
            // whose table never learned anything. That ambiguity is what made
            // the 2026-09-15 nvidia pack read as "engages, accepts ~nothing"
            // (jobqueue 082: 0 proposals in 995 BFCL requests, every one
            // admitted past `lim`). Probe only — the dispatch chain below is
            // unchanged, so a serve running both `--speculative` and
            // `--ngram-speculative` still falls through to MTP.
            if use_ngram_speculative
                && active.len() == 1
                && !spec_step::admission::ngram(
                    &active[0],
                    spec_slots_covered,
                    verify_ctx_limit_batched,
                )
            {
                tracing::debug!(
                    "ngram declined: grammar={} temp={} logprobs={:?} slots_covered={} seq_len={} lim={}",
                    active[0].grammar_state.is_some(),
                    active[0].temperature,
                    active[0].top_logprobs,
                    spec_slots_covered,
                    active[0].seq.seq_len,
                    verify_ctx_limit_batched.unwrap_or(0),
                );
            }
            if use_ngram_speculative
                && (active.len() == 1 || model.eager_prompt_lookup())
                && active.iter().all(|a| {
                    spec_step::admission::ngram(a, spec_slots_covered, verify_ctx_limit_batched)
                })
            {
                // N-gram speculative: CPU proposer + CUDA-graphed K=2 verify.
                if let Some(ref mut proposer) = ngram_proposer {
                    // Same accept accounting the serial and verify arms do.
                    // WITHOUT this the lane is invisible to `a.mtp_acct`, so
                    // the per-request Done line reports `serial=0.00 mtp=0.00
                    // p1=0.000 mean_na=0.000 tok_step=1.000` no matter what
                    // the lane actually accepted — the zero is the DEFAULT of
                    // an un-fed counter, not a measurement. That vacuous line
                    // is what made the 2026-09-15 nvidia pack read "engages,
                    // accepts ~nothing" while the lane's own debug lines
                    // showed na=1 on 93 of 143 proposals (jobqueue 074). It
                    // is raw verify telemetry. Completion usage separately
                    // counts accepted draft tokens retained by emission.
                    //
                    // Deliberately NOT `mtp_accept_debug::record`: that
                    // histogram steers `adaptive_rung`'s MTP dispatch width,
                    // and mixing n-gram verifies into it would steer one
                    // lane's regime from the other's statistics.
                    let lens_before: Vec<usize> = active.iter().map(|a| a.seq.seq_len).collect();
                    step_ngram(
                        &*model,
                        &mut active,
                        &sched,
                        proposer,
                        adaptive_sampling,
                        &verify_ctx,
                    );
                    for (a, before) in active.iter_mut().zip(lens_before) {
                        a.mtp_acct
                            .record_verify_emitted(a.seq.seq_len.saturating_sub(before));
                    }
                }
            } else if use_self_speculative
                && active.len() == 1
                && spec_step::admission::self_spec(&active[0], spec_slots_covered)
            {
                // Self-speculative: draft via layer-skipping, verify with full model.
                // Clamped to the active slot's tiered verify capacity, like
                // the MTP lane (see `spec_capacity`).
                let nd = spec_capacity::clamp_drafts_to_slot_capacity(
                    num_drafts,
                    active
                        .iter()
                        .map(|a| model.mtp_slot_draft_capacity(a.seq.slot_idx)),
                );
                step_self_spec(&*model, &mut active, &sched, nd, &verify_ctx);
            } else if use_mtp
                && spec_width_ok
                && spec_slots_covered
                // Past this the batched verify refuses an ACTIVE QSA
                // selection, and a verify error finishes the request — 10 of
                // them died that way in a BFCL subset run before this gate.
                // Declining here just decodes the sequence serially instead.
                && verify_ctx_limit
                    .is_none_or(|lim| active.iter().all(|a| a.seq.seq_len < lim))
                // Never run a verify row at a position the serial path would
                // never reach: a row AT the context ceiling is refused
                // mid-forward by state sized to --max-seq-len, which ends the
                // request as "error" on its last "length" step. Declining
                // decodes serially into the existing force-stop.
                && active.iter().all(|a| {
                    mtp_gate::ceiling::verify_rows_fit(
                        a.seq.seq_len,
                        num_drafts,
                        sched.limits.max_seq_len,
                    )
                })
                && (
                    // Both lanes stay serial inside `<think>` unless
                    // ATLAS_DFLASH_SPEC_THINK=1. Resume guard still
                    // serial-decodes the spec-entry window. EVERY active
                    // sequence must be eligible, not just active[0].
                    active.iter().all(|a| {
                        mtp_gate::seq_spec_eligible(
                            a,
                            dflash_spec_think,
                            dflash_resume_guard,
                            dflash_verify_raw_argmax,
                            strict_spec,
                        )
                    })
                )
            {
                // Throughput-arbitrated MTP gate: EVERY batch step is timed
                // and reported at its real delivered token count, and the
                // gate picks whichever mode (MTP verify vs plain decode)
                // DELIVERS more tokens/sec —
                // with hysteresis, dwell, and periodic probing of the other
                // mode. Both step types emit real, correct tokens, so
                // arbitration never wastes work. See mtp_gate module docs for
                // why component-time economics were replaced (webserver_ok
                // A/B 2026-07-20: always-on Σ1028s/10-10 vs timing-gated
                // Σ1846s/9-10).
                if let Some(gate) = mtp_gate.as_mut() {
                    if gate.maybe_remeasure(active[0].seq.seq_len) {
                        for a in active.iter_mut() {
                            a.mtp_acct.note_regime_reprobe();
                        }
                    }
                    gate.note_depth(active[0].seq.seq_len);
                    // Spec-entry pin: the first N post-`</think>` tokens run
                    // the verify path even when the gate's arbitration says
                    // Serial, so the answer OPENING cannot flip between the
                    // serial and batch-K forwards on wall-clock luck (see
                    // `mtp_gate::entry_pin_forces_verify` for the measured
                    // flip evidence). Pinned steps are deliberately NOT
                    // recorded: charging verify walls to a Serial-mode
                    // accumulator would corrupt the arbitration baselines,
                    // and ≤N unmeasured steps per sequence merely delay the
                    // reprobe cadence by the same handful of tokens.
                    let min_post_think_emitted = active
                        .iter()
                        .map(|a| a.post_think_emitted)
                        .min()
                        .unwrap_or(u32::MAX);
                    if mtp_gate::entry_pin_forces_verify(min_post_think_emitted)
                        && gate.next_step() == mtp_gate::GateStep::MeasureDecode
                    {
                        let lens_before: Vec<usize> =
                            active.iter().map(|a| a.seq.seq_len).collect();
                        step_mtp(
                            &*model,
                            &mut active,
                            &sched,
                            num_drafts,
                            &verify_ctx,
                            dflash_verify_raw_argmax,
                        );
                        for (a, &b) in active.iter_mut().zip(lens_before.iter()) {
                            a.mtp_acct
                                .record_verify_emitted(a.seq.seq_len.saturating_sub(b));
                        }
                    } else {
                        match gate.next_step() {
                            mtp_gate::GateStep::MeasureDecode => {
                                mtp_step_trace::note_kind("gate");
                                let t0 = std::time::Instant::now();
                                step_decode_only(
                                    &*model,
                                    &mut active,
                                    think_end_token,
                                    think_start_token,
                                    tool_call_start_token,
                                    tool_call_end_token,
                                    adaptive_sampling,
                                    &sched,
                                    spill_manager.as_mut(),
                                    &mut swapped,
                                    &mut preempted,
                                );
                                // A plain decode step emits ONE token PER
                                // ACTIVE SEQUENCE. Charging 1 regardless of
                                // width under-read the serial EWMA ~n× at
                                // batch n (the verify arm below was already
                                // multi-seq summed), biasing arbitration
                                // toward Mtp exactly under concurrency.
                                gate.record_decode(t0.elapsed(), active.len());
                                for a in active.iter_mut() {
                                    a.mtp_acct.record_serial();
                                }
                                // ATLAS_MTP_CATCHUP: ring the serially decoded
                                // token's hidden so the next MTP re-probe can
                                // batch-feed the drafter over the serial gap
                                // (no-op when the feature is off).
                                //
                                // LABEL CONVENTION (off-by-one fixed 2026-07-21).
                                // The reader feeds drafter pair key `k` from ring
                                // label `k + 1`, because pair key k is
                                // `(embed(t_{k+1}), hidden_k)` — so label n must
                                // hold `hidden_{n-1}`, the hidden that PREDICTED
                                // token n. `step_decode_only` forwards
                                // `last_token` at the OLD `seq_len` and only then
                                // pushes that input token and increments
                                // (`decode_a2.rs` / `decode_b.rs`: `tokens.push`
                                // + `seq_len += 1`). So the hidden now in row 0 is
                                // `hidden_{seq_len - 1}` and its label is
                                // `seq_len`, not `seq_len - 1`.
                                //
                                // This previously wrote `seq_len - 1`, which handed
                                // every serially-fed pair key the hidden of the
                                // NEXT position. It is the same quantity the K=3
                                // re-feed labels `base + t + 1` for verify row t at
                                // position `base + t` — that convention is verified
                                // by dumped hidden fingerprints (93/93 cross-step,
                                // see `speculative::mtp_refeed_accepted_enabled`),
                                // so the serial hook was the side that disagreed.
                                //
                                // Multi-seq guard (batched-MTP E2): the catchup
                                // ring is a SINGLE-sequence structure (one ring,
                                // one label space). With n active sequences the
                                // hidden in row 0 belongs to an arbitrary member
                                // of the batch, so ringing it would interleave
                                // unrelated hiddens under one label space.
                                // (`mtp_catchup_enabled` is also force-off when
                                // ATLAS_MTP_MAX_SEQS > 1 — this guard keeps the
                                // save itself single-seq-only regardless.)
                                if active.len() == 1
                                    && let Err(e) =
                                        model.save_hidden_for_catchup(0, active[0].seq.seq_len)
                                {
                                    tracing::warn!("save_hidden_for_catchup: {e:#}");
                                }
                            }
                            mtp_gate::GateStep::MeasureVerify => {
                                // A bootstrap-only step (no pending drafts) emits
                                // 1 token and proposes; its cost is charged to the
                                // MTP mode — proposing IS part of what MTP costs.
                                // Sum over ALL speculating sequences: the gate arbitrates
                                // on tokens-per-second, so counting only active[0]
                                // under-reports MTP's throughput by a factor of n and
                                // biases the gate toward serial decode.
                                let lens_before: Vec<usize> =
                                    active.iter().map(|a| a.seq.seq_len).collect();
                                let t0 = std::time::Instant::now();
                                step_mtp(
                                    &*model,
                                    &mut active,
                                    &sched,
                                    num_drafts,
                                    &verify_ctx,
                                    dflash_verify_raw_argmax,
                                );
                                let emitted: usize = active
                                    .iter()
                                    .zip(lens_before.iter())
                                    .map(|(a, &b)| a.seq.seq_len.saturating_sub(b))
                                    .sum();
                                gate.record_verify_step(t0.elapsed(), emitted, active.len());
                                for (a, &b) in active.iter_mut().zip(lens_before.iter()) {
                                    a.mtp_acct
                                        .record_verify_emitted(a.seq.seq_len.saturating_sub(b));
                                }
                            }
                        }
                    }
                    // One-time transition work when the gate switches to
                    // Serial: drop pending drafts and order the draft-head
                    // state resync before the next plain decode reads it.
                    // Serial->Mtp needs nothing (the next MTP step
                    // bootstraps from empty pending_drafts).
                    if gate.take_fresh_decision() == Some(mtp_gate::GateDecision::DisableMtp) {
                        for a in active.iter_mut() {
                            a.pending_drafts.clear();
                            a.pending_draft_conf.clear();
                        }
                        if let Err(e) = model.sync_secondary() {
                            tracing::error!("mtp-gate→decode sync_secondary: {e:#}");
                        }
                    }
                } else {
                    // Gate bypassed (ATLAS_MTP_GATE_FORCE=1): plain MTP.
                    let lens_before: Vec<usize> = active.iter().map(|a| a.seq.seq_len).collect();
                    step_mtp(
                        &*model,
                        &mut active,
                        &sched,
                        num_drafts,
                        &verify_ctx,
                        dflash_verify_raw_argmax,
                    );
                    for (a, &b) in active.iter_mut().zip(lens_before.iter()) {
                        a.mtp_acct
                            .record_verify_emitted(a.seq.seq_len.saturating_sub(b));
                    }
                }
            } else {
                // Batch decode (no MTP). Clear stale drafts when transitioning out of MTP mode.
                if use_mtp || use_self_speculative || use_ngram_speculative {
                    for a in active.iter_mut() {
                        a.pending_drafts.clear();
                        a.pending_draft_conf.clear();
                    }
                    // MTP→decode-only transition: the last verify commit's
                    // live-state restore runs async on the secondary stream;
                    // order it before this decode reads h_state/conv_state
                    // (GPU-side event wait, zero CPU cost).
                    if let Err(e) = model.sync_secondary() {
                        tracing::error!("mtp→decode sync_secondary: {e:#}");
                    }
                }
                step_decode_only(
                    &*model,
                    &mut active,
                    think_end_token,
                    think_start_token,
                    tool_call_start_token,
                    tool_call_end_token,
                    adaptive_sampling,
                    &sched,
                    spill_manager.as_mut(),
                    &mut swapped,
                    &mut preempted,
                );
                for a in active.iter_mut() {
                    a.mtp_acct.record_serial();
                }
            }
        }

        // A speculative step refused for KV (agreed, rolled back on every
        // rank) preempts a victim here instead of failing its sequences.
        preempt::requeue_kv_refusals(
            &*model,
            &mut active,
            spill_manager.as_mut(),
            &mut swapped,
            &mut preempted,
        );
        active.extend(rode_seqs);
        mtp_step_trace::finish(step_trace, &active);
        ttft_trace::step_end(ttft_step, &active);

        let t_loop = std::time::Instant::now();
        // Deadline sweep BEFORE retirement, so a timed-out sequence retires
        // on this same iteration. Placed here rather than in a decode step
        // because the MTP/speculative path does not run `process_decode_logits`.
        enforce_request_deadlines(&mut active);
        retire_finished_sequences(&*model, &mut active, sched.limits.max_seq_len);
        sched.timing.record(mtp_timing::Phase::LoopRetire, t_loop);

        // ── Swap-in: resume swapped sequences when blocks free up ──
        let t_loop = std::time::Instant::now();
        // Not beside a paused prefill pass, which admits nothing either.
        let pass_paused = prefilling.iter().any(|p| p.paused.is_some());
        if let Some(ref mut spill) = spill_manager
            && !pass_paused
        {
            preempt::discard_disconnected_swapped(&mut swapped, spill);
            let mut resumed_any = true;
            while resumed_any && !swapped.is_empty() && active.len() < max_batch_size {
                resumed_any = false;
                let mut free = model.num_free_blocks();
                // Nothing fits: the blocks this sequence needs may be sitting in
                // the prefix cache, which holds one ref per radix node and so
                // never volunteers them. Prefill and decode reclaim implicitly
                // (`try_alloc` → evict → retry); swap-in gates on free blocks
                // BEFORE restoring, so it has to ask. Without this a swapped-out
                // sequence waits forever on capacity that is reclaimable but not
                // free — the scheduler goes idle with clients still connected.
                if let Some(smallest) = swapped
                    .iter()
                    .filter(|s| !s.sink.receiver_closed())
                    .map(|s| s.num_blocks)
                    .min()
                    && smallest > free
                {
                    // Evicting N radix nodes frees FEWER than N blocks whenever a
                    // live sequence still holds one (eviction returns only the
                    // cache's own ref), so a single pass sized to the shortfall
                    // undershoots and the gate below still fails — measured as
                    // "reclaimed 303 ... to restore a 305-block sequence" with
                    // zero restores. Keep asking until the sequence fits or the
                    // cache has nothing evictable left; each pass either frees at
                    // least one block or returns 0, so this terminates.
                    let was = free;
                    let mut total = 0usize;
                    while free < smallest {
                        let got = model.reclaim_prefix_blocks(smallest - free);
                        if got == 0 {
                            break;
                        }
                        total += got;
                        free = model.num_free_blocks();
                    }
                    if total > 0 {
                        tracing::info!(
                            "Swap-in: reclaimed {total} block(s) from the prefix cache for a \
                             {smallest}-block sequence (free {was} -> {free})",
                        );
                    }
                }
                if let Some(idx) = swapped
                    .iter()
                    .position(|s| !s.sink.receiver_closed() && s.num_blocks <= free)
                {
                    let s = swapped.remove(idx);
                    match resume_swapped_seq(think_end_token, think_start_token, &*model, s, spill)
                    {
                        Ok(a) => {
                            tracing::info!(
                                "Swap-in: restored seq (seq_len={}, blocks={})",
                                a.seq.seq_len,
                                a.seq.block_table.len(),
                            );
                            active.push(a);
                            resumed_any = true;
                        }
                        Err(e) => {
                            tracing::error!("Swap-in failed: {e:#}");
                        }
                    }
                }
            }
        }
        // ── Resume requeued (decode-preempted) sequences when blocks free ──
        if !pass_paused {
            preempt::resume_preempted_seqs(
                &*model,
                &mut active,
                &mut preempted,
                max_batch_size,
                block_size,
            );
        }
        sched.timing.record(mtp_timing::Phase::LoopSwap, t_loop);
    }

    // Periodic session eviction: free SSM snapshots for expired sessions.
    {
        let freed_slots = session_manager.evict_expired();
        if !freed_slots.is_empty() {
            tracing::info!(
                "Session eviction: freed {} SSM snapshot slot(s), {} sessions active",
                freed_slots.len(),
                session_manager.session_count()
            );
        }
    }

    // Drain any remaining active sequences on shutdown.
    for mut a in active {
        finish_sequence(&*model, &mut a, sched.limits.max_seq_len);
    }
    if let Some(ref mut spill) = spill_manager {
        for s in swapped {
            let _ = spill.remove_file(s.swap_id);
        }
    }
    for mut p in preempted {
        send_error_to_sink(
            &mut p.a.sink,
            "server shutting down before preempted resume",
        );
    }
    for p in prefilling {
        let mut seq = p.seq;
        let _ = model.free_sequence(&mut seq);
        let _ = model.ep_broadcast_cmd_for_seq(seq.slot_idx as u32, 0xFFFFFFF1);
    }
    // Shutdown applies to every slot the worker has; seq_id is ignored.
    crate::ep_peer_lifeline::expect_peer_exit();
    let _ = model.ep_broadcast_cmd_for_seq(0, 0xFFFFFFFF);

    // Release the model's device memory HERE, in order and able to report a
    // failure, before the `Box` drops.
    //
    // This is the point the whole `ModelResource`/`Teardown` mechanism was
    // built for, and until now nothing called it: `Model::teardown` had no
    // caller anywhere in production, so the ordered release was dead code and
    // every allocation fell through to the backend's `Drop` sweep — thousands
    // of them per swap (3370, then 3973, on two successful swaps). The sweep is
    // the intended BACKSTOP for what no owner claims, not the mechanism. `Drop`
    // is neither ordered nor able to fail, which is precisely why `Teardown`
    // exists.
    //
    // Every sequence above has been freed and no request can arrive — but that
    // is HOST-side quiescence, and it is not the quiescence a free needs.
    //
    // `Model::teardown`'s contract says it runs "after the scheduler has
    // drained AND THE STREAM IS SYNCHRONISED". Draining was honoured; the
    // synchronise was not, and nothing else supplied it. Every launch above
    // (`finish_sequence`, `free_sequence`, the decode loop, the EP broadcasts)
    // is ASYNCHRONOUS: it returns once the work is queued, not once the GPU has
    // run it. So teardown could start freeing pools while kernels were still
    // reading them, and on GB10 a freed mapping is unmapped, not merely reused.
    //
    // That is not theoretical. A hot-swap on 2026-08-07 took
    //   NVRM: Xid 31, name=atlas-swap
    //   MMU Fault: ENGINE GRAPHICS GPC0 ... FAULT_PTE ACCESS_TYPE_VIRT_READ
    // — a graphics-engine read of an address with no page table entry, on the
    // thread that drives swap → join → teardown. A kernel reading memory this
    // function had already handed back is exactly that fault.
    //
    // Synchronise BOTH streams the scheduler submits to. The decode path uses
    // the default stream; prefill has its own since the compute/copy overlap
    // (`prefill_stream` above), and work outstanding on either one can still be
    // touching the pools. A failure here is reported and teardown proceeds
    // regardless: refusing to free would leak the whole model, and a stream
    // that cannot be synchronised is already in a state teardown will not
    // improve — but the operator needs it in the log either way.
    let streams = [
        ("default", model.default_stream()),
        ("prefill", prefill_stream),
    ];
    let unsynced = teardown::quiesce_streams(&streams, |s| model.synchronize(s));
    for name in unsynced {
        tracing::error!(
            "could not synchronise the {name} stream before teardown — freeing \
             anyway, but device memory may still be in use"
        );
    }
    // ★ These two must stay adjacent and in this order. See `teardown`.
    if let Err(e) = model.teardown() {
        tracing::error!("model teardown reported a failure: {e:#}");
    }
    tracing::info!("Scheduler stopped");
}
