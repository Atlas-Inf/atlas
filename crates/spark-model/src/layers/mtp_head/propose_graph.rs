// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_MTP_PROPOSE_GRAPH=1` (default off): replay the multi-draft
//! `MtpHead::propose` as a single CUDA graph.
//!
//! The eager path launches ~65 kernels per draft (embed, norms, proj, attn,
//! MoE, lm head, argmax) plus a per-draft metadata H2D — about 2.8-3.1 ms of
//! wall time against ~1.85 ms of GPU work at `--num-drafts=2`, the gap being
//! launch latency and host bookkeeping. The whole chain is a fixed launch
//! sequence whose per-call data all lives in device-visible locations, so it
//! captures cleanly once per `(num_drafts, target_hidden, kv dtype)` and each
//! propose then pays one meta H2D batch + one `launch_graph` + one 4·N D2H.
//!
//! Per call, OUTSIDE the graph (host, every `propose`):
//!   1. `kv_cache` grows `state.block_table` to cover `seq_len + num_drafts`.
//!   2. One attention-metadata slab per draft `i` is packed into the shared
//!      scratch at `MTP_META_OFFSET + i * MTP_META_SLAB_BYTES` — fixed
//!      offsets, so the captured kernels read `meta_base_i.offset(16)`
//!      (seq_len) and `meta_base_i.offset(256)` (block table) exactly as the
//!      eager path reads its single slab.
//!   3. `last_token` is uploaded to `draft_token_id_dev` offset 0.
//!
//! Inside the graph (recorded once): draft 0 gathers its embedding from
//! `draft_token_id_dev` via `embed_from_argmax`; every draft then runs the
//! same `forward_one` kernel sequence on its own slab, and the device-chain
//! branch (`chain_slot`, already the ATLAS_MTP_DEVICE_CHAIN mechanism)
//! gathers the next draft's embedding and parks the id at
//! `draft_token_id_dev[4*(i+1)]`. The captured block-table bound is the
//! slab's fixed capacity (`slab_max_blocks`) — the kernels bound their reads
//! by the per-slab `seq_len`, so a larger bound only widens an index range
//! that is never entered.
//!
//! After replay (host): `state.seq_len += num_drafts`, `last_pair_key` and
//! `last_num_drafted` take the same values the eager loop leaves, and one
//! `copy_d2h` of `4*num_drafts` bytes returns the ids.
//!
//! Falls back to the eager loop on any error — capture failures abort the
//! partial capture (`abort_capture_if_active`) so the stream is not left
//! recording. Declines (caller-side) under a grammar bitmask, a staged
//! `draft_embed_target`, `draft_conf_tau() > 0`, `shadow_topk > 0`,
//! `num_drafts` outside `2..=4`, or a scratch too small for the slabs.

use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

use anyhow::{Context as _, Result};
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GraphHandle};

use super::{CHAIN_LAST, MtpHead, MtpProposerState};
use crate::layer::ForwardContext;
use crate::layers::mtp_meta::{MTP_META_HEADER_BYTES, MTP_META_OFFSET, pack_mtp_attn_meta};
use crate::layers::ops;

/// Per-draft metadata slab stride inside the shared scratch. Fixed so a
/// replayed graph's slab addresses never move; sized so the block table fits
/// at any context the model serves.
pub(crate) const MTP_META_SLAB_BYTES: usize = 32768;

/// Static per-draft inputs a captured `forward_one` reads instead of its
/// host-side metadata upload.
pub(crate) struct GraphStep {
    /// This draft's pre-uploaded slab (`scratch + MTP_META_OFFSET + i·SLAB`).
    pub meta_base: DevicePtr,
    /// Block-table bound baked into the attention launch: the slab capacity,
    /// not the live table length (which varies per call).
    pub max_blocks: u32,
}

/// `ATLAS_MTP_PROPOSE_GRAPH=1` (default off).
pub(super) fn propose_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("ATLAS_MTP_PROPOSE_GRAPH").ok().as_deref() == Some("1");
        if on {
            tracing::info!(
                "ATLAS_MTP_PROPOSE_GRAPH: multi-draft MTP propose replays one CUDA graph"
            );
        }
        on
    })
}

/// Instantiated graphs, keyed so a new `target_hidden` pointer or draft
/// count captures fresh rather than replaying stale addresses. Entries live
/// for the head's lifetime (graph execs die with the CUDA context).
pub(in crate::layers) struct ProposeGraphs {
    map: Mutex<HashMap<(usize, u64, bool), GraphHandle>>,
}

impl ProposeGraphs {
    pub(in crate::layers) fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
    }
}

/// Block-table capacity one slab holds, in entries.
fn slab_max_blocks() -> u32 {
    ((MTP_META_SLAB_BYTES - MTP_META_HEADER_BYTES) / 4) as u32
}

impl MtpHead {
    /// Whether `num_drafts` slabs fit the shared scratch.
    pub(crate) fn propose_graph_fits(&self, ctx: &ForwardContext, num_drafts: usize) -> bool {
        ctx.buffers.scratch_bytes() >= MTP_META_OFFSET + num_drafts * MTP_META_SLAB_BYTES
    }

    /// The graphed `propose`: host setup, replay, host state + readback.
    /// `state` is the proposer's own; on any error it is left with only the
    /// (harmless) extra `block_table` growth — the eager fallback then runs
    /// the propose untouched.
    pub(crate) fn propose_graphed(
        &self,
        last_token: u32,
        target_hidden: DevicePtr,
        position: usize,
        num_drafts: usize,
        state: &mut MtpProposerState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<Vec<u32>> {
        // 1. Grow the drafter KV to cover every draft row this graph writes.
        let bs;
        {
            let mut kv_cache = self.kv_cache_lock();
            bs = kv_cache.block_size();
            let blocks_needed = (state.seq_len + num_drafts - 1) / bs + 1;
            while state.block_table.len() < blocks_needed {
                state.block_table.push(kv_cache.alloc_block()?);
            }
        }

        // 2. Pack + upload one slab per draft, and the seed token id.
        for i in 0..num_drafts {
            let sl = state.seq_len + i;
            let block_idx = state.block_table[sl / bs];
            let global_slot = (block_idx as i64) * (bs as i64) + ((sl % bs) as i64);
            let meta_buf = pack_mtp_attn_meta(
                (position + i) as u32,
                global_slot,
                (sl + 1) as i32,
                &state.block_table,
                MTP_META_SLAB_BYTES,
            )?;
            ctx.gpu.copy_h2d_async(
                &meta_buf,
                ctx.buffers
                    .scratch()
                    .offset(MTP_META_OFFSET + i * MTP_META_SLAB_BYTES),
                stream,
            )?;
        }
        ctx.gpu
            .copy_h2d_async(&last_token.to_le_bytes(), self.draft_token_id_dev, stream)?;

        // 3. Replay (capturing on first call for this key).
        let key = (num_drafts, target_hidden.0, self.kv_bf16);
        let graph = {
            let cache = self.propose_graphs.map.lock();
            match cache.get(&key) {
                Some(&g) => g,
                None => {
                    drop(cache);
                    self.capture_propose(num_drafts, target_hidden, state, ctx, stream)?
                }
            }
        };
        ctx.gpu.launch_graph(graph, stream)?;

        // 4. Host state: the values the eager loop leaves after `num_drafts`
        //    `forward_one` calls (seq_len advanced per draft, pair key of the
        //    last row).
        state.seq_len += num_drafts;
        state.last_pair_key = Some((position + num_drafts - 1).saturating_sub(1));
        state.last_num_drafted = num_drafts;

        let mut buf = vec![0u8; 4 * num_drafts];
        ctx.gpu
            .copy_d2h(self.draft_token_id_dev.offset(4), &mut buf)?;
        Ok(buf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Record `num_drafts` `forward_one` bodies (plus draft 0's device-side
    /// embed gather) into one graph and cache it. On capture error the
    /// partial capture is aborted so the stream returns to normal mode.
    fn capture_propose(
        &self,
        num_drafts: usize,
        target_hidden: DevicePtr,
        state: &mut MtpProposerState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<GraphHandle> {
        ctx.gpu.begin_capture(stream).context("begin_capture")?;
        let r = self.capture_body(num_drafts, target_hidden, state, ctx, stream);
        self.chain_slot.store(0, Relaxed);
        self.chain_embed_ready.store(false, Relaxed);
        if let Err(e) = r {
            ctx.gpu.abort_capture_if_active(stream);
            return Err(e);
        }
        let graph = ctx.gpu.end_capture(stream).context("end_capture")?;
        self.propose_graphs
            .map
            .lock()
            .insert((num_drafts, target_hidden.0, self.kv_bf16), graph);
        Ok(graph)
    }

    /// The recorded kernel sequence: `embed_from_argmax` for draft 0, then a
    /// `forward_one` per draft whose argmax either gathers the next embed or
    /// (last draft) copies the id out — the `chain_slot` branch of
    /// `forward_one` does both exactly as `ATLAS_MTP_DEVICE_CHAIN`.
    fn capture_body(
        &self,
        num_drafts: usize,
        target_hidden: DevicePtr,
        state: &mut MtpProposerState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let h = ctx.config.hidden_size as u32;
        let scratch = ctx.buffers.scratch();
        for i in 0..num_drafts {
            let last = i + 1 == num_drafts;
            self.chain_slot
                .store((i as u32 + 1) | if last { CHAIN_LAST } else { 0 }, Relaxed);
            self.chain_embed_ready.store(true, Relaxed);
            if i == 0 {
                // Draft 0's input embedding: gather the seed token's row.
                // `token_id_out` writes the same value it just read — the
                // seed slot at offset 0 stays the seed.
                ops::embed_from_argmax(
                    ctx.gpu,
                    self.embed_from_argmax_k,
                    self.draft_token_id_dev,
                    self.embed_tokens.weight,
                    ctx.buffers.ssm_qkvz(),
                    self.draft_token_id_dev,
                    h,
                    stream,
                )?;
            }
            let step = GraphStep {
                meta_base: scratch.offset(MTP_META_OFFSET + i * MTP_META_SLAB_BYTES),
                max_blocks: slab_max_blocks(),
            };
            let hidden = if i == 0 {
                target_hidden
            } else {
                ctx.buffers.hidden_states()
            };
            self.forward_one(0, hidden, 0, state, ctx, stream, None, None, Some(&step))?;
        }
        Ok(())
    }
}
