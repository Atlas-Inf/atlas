// SPDX-License-Identifier: AGPL-3.0-only

//! `TransformerLayer` trait — composable per-layer forward/decode hooks.

use anyhow::Result;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::PagedKvCache;

use super::{BatchedAttnMetadata, ForwardContext, GdnPrefillBuffers, LayerState, MultiPass};

mod default_loops;

/// Batched-verify WY pointer-table layout (SSOT — writer:
/// `TransformerModel::upload_verify_wy_tables`, reader: the qwen3_ssm
/// `GdnStates::Multi` batched conv+WY arm).
///
/// Per GDN layer, four device pointer tables laid back-to-back:
/// `[h_state | Hi0 | Hi1 | Hi2]`, each `VERIFY_WY_TABLE_SEQS` u64 entries
/// (one per batched-verify sequence, unused tail entries zero). The
/// per-layer slice handed to `decode_verify_multi` is
/// `VERIFY_WY_LAYER_STRIDE_BYTES` long. At K<4 only the first `k` tables
/// are filled (`[h | Hi_0..Hi_{k-2}]`); the layout/strides are constant so
/// the reader's offsets never depend on the ladder step.
///
/// 32 (2026-07-30, spec at n=32): THE batched-verify sequence envelope —
/// the stash slots, the `can_batch_verify` n-cap and these tables are all
/// sized from this one const. History: 4 → 16 (at 4 the upload returned
/// NULL for every n>4 batch, silently declining the cross-sequence conv+WY
/// fast path at exactly the concurrencies it was built for) → 32 (the
/// 32:1 ladder rung: n=32 × k=2 = 64 verify rows; kernels index a table by
/// sequence and receive each table's base pointer separately, so widening
/// is a pure host-side layout change). 48 GDN layers x 16 tables x 32
/// entries x 8 B = 192 KB.
pub const VERIFY_WY_TABLE_SEQS: usize = 32;

/// Maximum sequences admitted in one batched verify chunk.
/// Defaults to [`VERIFY_WY_TABLE_SEQS`] (32) so existing profiles and tests are
/// untouched; widens to 64 under `ATLAS_QWEN4EXP_WIDE_FAST=1` so C=48 (96 rows
/// at 1 draft) executes in ONE target forward instead of splitting 32+16.
pub fn verify_batch_max_seqs() -> usize {
    if crate::layers::ops::qwen4exp_w8a8::wide_fast() {
        64
    } else {
        VERIFY_WY_TABLE_SEQS
    }
}

/// The decode rows of a [`TransformerLayer::decode_rows_kv_only`] call:
/// `n` rows of `hidden` / `residual` scratch, row `i` at KV row `seq_lens[i]`.
/// (Ported from Enntity/atlas 030ec26, AGPL-3.0-only.)
#[derive(Clone, Copy)]
pub struct KvRows<'a> {
    pub hidden: DevicePtr,
    pub residual: DevicePtr,
    pub n: usize,
    pub seq_lens: &'a [usize],
    pub stream: u64,
}
/// Tables per GDN layer: h_state + Hi0..Hi14 (K=16 verify → 15
/// intermediates). wy2..4 read only the first `k` slabs and wyN reads only
/// slabs 0 (h) and 1 (Hi_0 base) — the extra slabs exist so the
/// `k <= TABLES_PER_LAYER` upload gate admits the wide-K fills.
pub const VERIFY_WY_TABLES_PER_LAYER: usize = 16;
/// Bytes between consecutive tables within a layer slice.
pub const VERIFY_WY_TABLE_STRIDE_BYTES: usize = VERIFY_WY_TABLE_SEQS * 8;
/// Bytes between consecutive GDN layers' table slices.
pub const VERIFY_WY_LAYER_STRIDE_BYTES: usize =
    VERIFY_WY_TABLES_PER_LAYER * VERIFY_WY_TABLE_STRIDE_BYTES;

pub trait TransformerLayer: Send + Sync {
    /// Long-context verify of several owners, `rows` rows each, in one
    /// traversal (`glm_long_owner`). Unsupported layers refuse before any work.
    fn decode_glm_long_owners(
        &self,
        _owners: &mut [super::glm_long_owner::GlmLongOwner<'_>],
        _cache: &mut PagedKvCache,
        _stage: &super::glm_long_owner::GlmLongStage,
        _ctx: &ForwardContext<'_>,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("GLM long-context owner-batched verify is unsupported for this layer")
    }

    /// A prefill chunk of `num_tokens` rows at arena rows `[0, num_tokens)`
    /// that DFlash verify owners ride (`glm_long_owner`): owner `o`'s rows sit
    /// at `num_tokens + o * rows`. Row-local work runs once over every row;
    /// each sequence advances only its own state. Unsupported layers refuse
    /// before any work.
    #[allow(clippy::too_many_arguments)]
    fn prefill_with_glm_passengers(
        &self,
        _hidden: DevicePtr,
        _num_tokens: usize,
        _state: &mut dyn LayerState,
        _seq_len_start: usize,
        _passengers: &mut [super::glm_long_owner::GlmLongOwner<'_>],
        _cache: &mut PagedKvCache,
        _ctx: &ForwardContext<'_>,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("GLM fused prefill + verify is unsupported for this layer")
    }

    /// Packed multi-prompt prefill (`glm_packed`): `owners` tile arena rows
    /// `[0, total)`, each a whole new prompt. Row-local work runs once over
    /// every row; each prompt advances only its own state. Unsupported layers
    /// refuse before any work.
    fn prefill_glm_packed(
        &self,
        _hidden: DevicePtr,
        _total: usize,
        _owners: &mut [super::glm_packed::GlmPackedOwner<'_>],
        _cache: &mut PagedKvCache,
        _ctx: &ForwardContext<'_>,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("GLM packed prefill is unsupported for this layer")
    }

    /// True when this layer's PREFILL attends only over the tokens it is
    /// handed, so a prefix-cache skip would hide the cached prefix from
    /// attention entirely. MLA layers on the paged path do; everything else
    /// reads the paged cache and is unaffected.
    fn uses_local_mla_prefill(&self) -> bool {
        false
    }

    /// `&dyn Any` downcast hook for runtime-only fast paths (e.g. piecewise
    /// CUDA graph capture on DeepSeek-V4.1). Default `None`.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// `&mut dyn Any` downcast hook for post-construction weight overlays (e.g.
    /// the LoRA install walk). Default `None`; overlay-capable layers override.
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }

    /// Host-side "this layer's wyN verify runs deferred" at `num_tokens` —
    /// the same gate the layer's dispatch arms use, but pure and callable
    /// OUTSIDE `begin_capture`, so `gdn_commit_pending` can be assigned at
    /// the verify entry and stay correct on graph replay. Default: non-GDN
    /// layers never defer.
    fn gdn_deferred_wyn(
        &self,
        _levers: &crate::layers::ops::ModelLevers,
        _num_tokens: usize,
    ) -> bool {
        false
    }

    /// `ATLAS_QWEN4EXP_EXACT_DEFER`: whether this layer's exact verify at
    /// `num_tokens` rows a sequence runs deferred
    /// (`layers/ops/qwen4exp_gdn_defer.rs`). Host-side and pure like
    /// [`Self::gdn_deferred_wyn`], for the same reason. Default: never.
    fn gdn_exact_defer(
        &self,
        _gpu: &dyn spark_runtime::gpu::GpuBackend,
        _levers: &crate::layers::ops::ModelLevers,
        _config: &atlas_core::config::ModelConfig,
        _num_tokens: usize,
    ) -> bool {
        false
    }

    /// The conv1d weight the exact deferred commit replays with. NULL on
    /// non-GDN layers.
    fn gdn_conv_weight(&self) -> spark_runtime::gpu::DevicePtr {
        spark_runtime::gpu::DevicePtr::NULL
    }

    /// `gated_delta_rule_commit` handle for the deferred-commit accept path
    /// (ATLAS_GDN_DEFERRED_COMMIT). KernelHandle(0) on non-GDN layers; the
    /// accept path only consults it when the layer's `gdn_commit_pending`
    /// state flag is set.
    fn gdn_commit_kernel(&self) -> spark_runtime::gpu::KernelHandle {
        spark_runtime::gpu::KernelHandle(0)
    }

    /// Whether this layer's ONLINE FP8-KV calibration has frozen its scale.
    /// `None` = this layer runs no online calibration (non-attention layer,
    /// static checkpoint scales, or a non-FP8 KV dtype). The scheduler's
    /// graph-suppression gate keys off this rather than a token count: the
    /// scale freezes on the FIRST observe, so waiting `calibration_tokens`
    /// tokens would run ~256+ eager steps for a calibration that finished
    /// immediately.
    fn fp8_calibration_frozen(&self) -> Option<bool> {
        None
    }

    /// Read-only capability check before a KV-only caller mutates scratch or
    /// temporarily overwrites a reference cache prefix. No GPU work is allowed.
    fn supports_mla_kv_only(&self) -> bool {
        false
    }

    /// Populate only this layer's compressed MLA K/V cache for a batch of
    /// already-combined MTP inputs. This deliberately skips Q projection,
    /// attention, output projection, and FFN work: an autoregressive draft
    /// layer's cached K/V depends only on its normalized input row.
    ///
    /// `slots` is a device array of `num_tokens` physical paged-cache slots.
    /// The default declines the optimization; MLA attention layers override.
    fn prefill_mla_kv_only(
        &self,
        _hidden: DevicePtr,
        _num_tokens: usize,
        _kv_cache: &mut PagedKvCache,
        _slots: DevicePtr,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Hoisted per-step HOST work for layers that do host-side computation
    /// at decode (PLE: n-gram hash + NVMe fault-in + slot upload). The
    /// scheduler calls this every single-token decode step BEFORE any CUDA
    /// graph replay/capture — the same phasing as the `token_ids` upload —
    /// so the captured graph contains only kernels over stable device
    /// buffers. Layers with no host-side decode work keep the no-op default.
    fn decode_prestage(
        &self,
        _token: u32,
        _state: &mut dyn LayerState,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    /// The K-token form, for a speculative VERIFY step: the whole draft
    /// window is staged in one call, before capture/replay, exactly as
    /// `decode_prestage` stages the single decode token. Layers with no
    /// host-side decode work keep the no-op default.
    fn verify_prestage(
        &self,
        _tokens: &[u32],
        _state: &mut dyn LayerState,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    /// Re-arm consumed prestage state so a failed CUDA-graph capture attempt
    /// can re-run the SAME step eagerly. Must be idempotent, and must not
    /// recompute (PLE's history already advanced in `decode_prestage`).
    fn decode_prestage_rearm(&self, _state: &mut dyn LayerState) {}

    /// Prefill-side warm for layers whose row ids are a pure host function
    /// of the prompt (PLE). Called once per prefill dispatch — before the
    /// layer loop — with the FULL prompt and `from`, the first position this
    /// call will process, so the layer can stream its NVMe-resident rows
    /// into cache while the earlier chunks and layers compute instead of
    /// faulting them on the gather's critical path. Chunked callers invoke
    /// it per chunk; the layer paces and deduplicates internally. Default
    /// no-op: layers with no host-faulted table have nothing to warm.
    fn prefill_warm(
        &self,
        _prompt: &[u32],
        _from: usize,
        _state: &mut dyn LayerState,
        _gpu: &dyn GpuBackend,
    ) -> Result<()> {
        Ok(())
    }

    /// True when this layer's decode can NEVER be captured into a CUDA
    /// graph — e.g. the QSA indexer's host top-k round trip, whose captured
    /// dense fallback would silently replay WRONG attention once selection
    /// activates. The scheduler ORs this across layers once and keeps the
    /// whole model eager.
    fn decode_graph_unsupported(&self) -> bool {
        false
    }

    /// Like [`Self::decode_graph_unsupported`], for the batched decode and
    /// verify graphs only: a layer whose per-sequence state reaches its
    /// kernels through a table that only single-sequence decode refreshes
    /// before replay (Inkling 2's conv states) vetoes those, not the C1 graph.
    fn batched_decode_graph_unsupported(&self) -> bool {
        self.decode_graph_unsupported()
    }

    /// Like [`Self::batched_decode_graph_unsupported`], for the multi-sequence
    /// decode graphs only (one token per sequence), which call
    /// [`Self::multi_seq_prestage`] before every capture and replay.
    fn multi_seq_decode_graph_unsupported(&self) -> bool {
        self.batched_decode_graph_unsupported()
    }

    /// Host work before a multi-sequence decode step's graph capture, replay or
    /// eager run: `states` are the step's sequences, rows past them up to
    /// `padded_n` are graph padding. A layer whose kernels reach per-sequence
    /// state through a device table refreshes it here. Default no-op.
    fn multi_seq_prestage(
        &self,
        _states: &mut [&mut dyn LayerState],
        _padded_n: usize,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    /// True when [`Self::decode_graph_unsupported`] is an indexer whose only
    /// step-dependent work, inside its inert bound, is the ingest a staged
    /// run splits off (`layers/qsa_staged.rs`): the qwen4_exp piecewise
    /// graphs may then capture this layer on a step whose rows are all
    /// inert (`ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE=1`).
    fn qsa_inert_capturable(&self) -> bool {
        false
    }

    /// Finish the staged ingest of rows `row..row + count` at positions
    /// `pos..pos + count` into `state` (the rows' owner) after a staged run;
    /// `pitched`: as one pitched copy (`QsaIndexer::commit_staged_rows`).
    /// Only layers that [`Self::qsa_inert_capturable`] stage anything.
    #[allow(clippy::too_many_arguments)]
    fn qsa_commit_staged(
        &self,
        _state: &mut dyn LayerState,
        _row: usize,
        _pos: usize,
        _count: usize,
        _pitched: bool,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("qsa_commit_staged on a layer without an indexer")
    }

    /// Marconi aux state: host-serialized per-layer SEQUENCE state that must
    /// travel with an SSM snapshot for a prefix-cache hit to be complete —
    /// PLE's n-gram history + conv state, QSA's ingested indexer keys.
    /// Without these a restored prefix would silently serve the PREVIOUS
    /// request's lexical state. Called at chunk-boundary snapshot saves;
    /// any D2H inside must be stream-ordered (`copy_d2h_on_stream`).
    /// Default: the layer carries no aux sequence state.
    fn snapshot_aux(
        &self,
        _state: &dyn LayerState,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// [`Self::snapshot_aux`] into a caller-owned buffer — returns `true`
    /// when this layer produced a blob. Aux-carrying layers override it so
    /// per-save buffers survive ring-slot / snapshot-slot reuse instead of
    /// re-allocating multi-MB Vecs on every boundary (the alloc/free churn
    /// measured as serve-RSS growth in jobs 043/058). The default routes
    /// through `snapshot_aux`, so layers that haven't been updated keep
    /// working — with the old allocation behaviour.
    fn snapshot_aux_into(
        &self,
        state: &dyn LayerState,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        match self.snapshot_aux(state, gpu, stream)? {
            Some(blob) => {
                *buf = blob;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Read this layer's 128-row BF16 window ring captured in-pass at `tail_cut`
    /// (DeepSeek-V4.1 single-pass tail capture). Returns `false` on other layers.
    fn snapshot_inpass_tail_window_into(
        &self,
        _buf: &mut Vec<u8>,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<bool> {
        Ok(false)
    }

    /// True when this layer WOULD produce aux state — restore sites use it
    /// to decline snapshots that lack aux rather than restore a stale mix.
    fn has_aux_state(&self) -> bool {
        false
    }

    /// Device bytes per token of per-sequence state this layer keeps OUTSIDE
    /// the paged KV pool and grows with the sequence (the QSA indexer carry).
    /// The KV budget charges it per pool token, so the pool is sized for the
    /// state that rides along with its tokens.
    fn aux_bytes_per_token(&self) -> usize {
        0
    }

    /// Fixed device bytes allocated up front per sequence slot outside the
    /// paged KV pool (independent of sequence length). Subtracted from the KV
    /// budget for `max_batch_size` slots so worker startup allocations fit
    /// cleanly inside the budget.
    fn aux_bytes_per_sequence(&self) -> usize {
        0
    }

    /// Grow that state to hold positions `0..tokens`. Called with the block
    /// reservation, before the forward pass, so running out of memory here is
    /// an agreed, retryable refusal on every rank (`kv_admission`) instead of
    /// a mid-forward error on one.
    fn reserve_aux(
        &self,
        _state: &mut dyn LayerState,
        _tokens: usize,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    /// Longest visible context at which this layer can serve a BATCHED
    /// (K-token) verify, if it is bounded at all.
    ///
    /// The QSA indexer is bounded: below its inert bound the selection is
    /// provably all-visible and `decode_select` returns `None`, so the
    /// batched multi-row attention path is exact. Above it selection goes
    /// ACTIVE and that path refuses — correctly, it cannot serve a per-row
    /// selection — but the refusal reaches the scheduler as a verify error,
    /// and a verify error finishes the request. So eligibility has to be
    /// decided BEFORE the step is dispatched, not discovered inside it.
    fn verify_context_limit(&self) -> Option<usize> {
        None
    }

    /// `verify_context_limit` for a batched verify whose rows span SEVERAL
    /// sequences, and for any lane that must stay conservative. The per-row
    /// QSA phase serves ONE sequence's window, so a layer that lifts the
    /// single-sequence limit still reports its inert bound here.
    fn verify_context_limit_multi_seq(&self) -> Option<usize> {
        self.verify_context_limit()
    }

    /// Whether [`Self::decode_batched`] is this layer's own K-token pass even
    /// though it is an attention layer: the eager verify then hands it the
    /// K rows at once instead of decoding them one by one. Default: no.
    fn decode_batched_is_native(&self) -> bool {
        false
    }

    /// Deepest `num_drafts` this layer can serve in a BATCHED verify, if it
    /// is bounded at all. The verify runs `K = num_drafts + 1` rows.
    ///
    /// The width half of the same story `verify_context_limit` tells about
    /// depth: the mHC highway's batched decode has a FIXED set of K-shaped
    /// MoE arms (`forward_k2`/`forward_k3`, and `forward_km` for K=4..8 on
    /// dense FFNs only). Ask a 512-expert MoE under the highway for K=4 and
    /// it refuses — correctly, it has no per-row staging — but the refusal
    /// arrives as a verify error, and a verify error finishes the request.
    /// A `--num-drafts` the model cannot serve must therefore be clamped
    /// BEFORE dispatch, not discovered inside the step.
    fn verify_max_drafts(&self) -> Option<usize> {
        None
    }

    /// Rewind that aux state to the `num_kept` verify tokens that were
    /// accepted. A layer whose aux state advances per token MUST implement
    /// this: the verify scanned K tokens, and the rejected tail would
    /// otherwise stay in the committed state — the exact silent divergence
    /// speculative decoding is supposed to be free of.
    fn rollback_aux_verify(
        &self,
        _state: &mut dyn LayerState,
        _num_accepted: usize,
        _k: usize,
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    /// Restore the aux state captured by [`Self::snapshot_aux`] on a
    /// prefix-cache hit, BEFORE the resumed prefill runs.
    fn restore_aux(
        &self,
        _state: &mut dyn LayerState,
        _blob: &[u8],
        _gpu: &dyn GpuBackend,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("restore_aux on a layer with no aux state")
    }

    /// Decode one token through this layer, modifying `hidden` in-place.
    ///
    /// # Arguments
    /// * `hidden` - [1, hidden_size] BF16, read and written
    /// * `residual` - [1, hidden_size] BF16, scratch for residual stream
    /// * `state` - Per-layer state (empty for attention, SSM state for recurrent)
    /// * `kv_cache` - Paged KV cache (may be mutated for block allocation)
    /// * `seq_len` - Current sequence length (for position encoding + cache)
    /// * `block_table` - Sequence's block table (may grow if new blocks needed)
    /// * `ctx` - Shared forward context (buffers, gpu, config)
    /// * `stream` - CUDA stream handle
    fn decode(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache,
        seq_len: usize,
        block_table: &mut Vec<u32>,
        // `--high-speed-swap` disk-side IDs parallel to `block_table` (Phase
        // 6.1.c). Layer-agnostic: the same ID indexes a slot in every
        // layer's on-disk file. Empty when the feature is disabled.
        disk_block_ids: &mut Vec<u32>,
        // Per-layer offload progress (Phase 6.1.d critical fix). Layer L
        // reads/writes `disk_last_offloaded_per_layer[L]`. Each layer's
        // offload runs independently because each layer writes its own
        // K/V to a separate region of the on-disk file. Empty when HSS
        // is disabled; SSM/MoE layers ignore it.
        disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()>;

    /// Prefill N tokens through this layer using GEMM-batched projections.
    ///
    /// Used during prompt processing: reads weight matrices once for all N
    /// tokens (GEMM M=N) instead of N separate GEMV calls. Attention uses
    /// Flash Attention on contiguous Q/K/V. SSM/GDN recurrence remains
    /// sequential per-token.
    ///
    /// # Arguments
    /// * `hidden` - [N, hidden_size] BF16, read and written
    /// * `residual` - [N, hidden_size] BF16, scratch for residual stream
    /// * `num_tokens` - Number of tokens (N)
    /// * `state` - Per-layer state (SSM state updated sequentially)
    /// * `kv_cache` - Paged KV cache (attention layers write K/V for all N)
    /// * `seq_len_start` - Sequence position of first token (usually 0)
    /// * `block_table` - Block table for KV cache (pre-allocated for N tokens)
    /// * `ctx` - Shared forward context (buffers, gpu, config)
    /// * `stream` - CUDA stream handle
    ///
    /// Default: falls back to sequential single-token decode calls.
    ///
    /// `kv_write_start`: number of tokens whose KV cache entries are already
    /// populated (prefix caching). Attention layers skip KV writes for
    /// positions `< kv_write_start`. SSM layers ignore this (recurrent).
    /// One prefill pass over several sequences' rows (`ATLAS_QWEN4EXP_PREFILL_MULTI`):
    /// `segs` lie back to back in `hidden` (`total` rows). The row-wise work
    /// runs once over every row, the per-sequence work (recurrences, PLE,
    /// attention) per segment, each row's bytes those of its own sequence's
    /// single-sequence row-invariant prefill. Default: unsupported.
    fn prefill_multi(&self, pass: &mut MultiPass<'_, '_>) -> Result<()> {
        super::multi_seg::unsupported(pass)
    }

    #[allow(clippy::too_many_arguments)]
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
        _kv_write_start: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        default_loops::prefill_default(
            self,
            hidden,
            residual,
            num_tokens,
            state,
            kv_cache,
            seq_len_start,
            block_table,
            disk_block_ids,
            disk_last_offloaded_per_layer,
            ctx,
            stream,
        )
    }

    /// Two-phase SSM prefill — Phase 1: projections and GDN input staging.
    ///
    /// Runs RMS norm, QKVZ projection, BA+gates, conv1d, and L2 norm for a
    /// chunk of `num_tokens` tokens, then copies the GDN inputs (packed QKV,
    /// gate/beta, Z) into the full-sequence `gdn_bufs` at `token_offset`.
    ///
    /// Does NOT run the GDN recurrence — that happens in `prefill_gdn_full`
    /// after all chunks have staged their inputs.
    ///
    /// Attention layers: default falls back to full `prefill` (no phasing).
    #[allow(clippy::too_many_arguments)]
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
        // Default: fall back to full prefill (attention layers, non-SSM layers)
        let _ = (gdn_bufs, token_offset);
        self.prefill(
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

    /// M1 large-M batched Phase-1: token-parallel projections (RMS/QKVZ/BA-gates)
    /// over ALL stacked tokens in one large-M GEMM each. SSM-only; the caller
    /// runs `prefill_phase1_conv1d_one` per request then `prefill_phase1_l2_batched`.
    fn prefill_phase1_proj_batched(
        &self,
        hidden_stacked: DevicePtr,
        residual_stacked: DevicePtr,
        total_tokens: usize,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let _ = (
            hidden_stacked,
            residual_stacked,
            total_tokens,
            gdn_bufs,
            ctx,
            stream,
        );
        anyhow::bail!("prefill_phase1_proj_batched: only implemented for SSM layers")
    }

    /// M1: per-request conv1d tail (advances per-request conv_state), reading the
    /// request's slice of the stacked QKVZ scratch and writing into gdn_bufs.qkv.
    fn prefill_phase1_conv1d_one(
        &self,
        state: &mut dyn LayerState,
        token_offset: usize,
        len: usize,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let _ = (state, token_offset, len, gdn_bufs, ctx, stream);
        anyhow::bail!("prefill_phase1_conv1d_one: only implemented for SSM layers")
    }

    /// M1: batched L2 norm over the full stacked QKV buffer after all per-request
    /// conv1d tails have written their slices.
    fn prefill_phase1_l2_batched(
        &self,
        total_tokens: usize,
        gdn_bufs: &GdnPrefillBuffers,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let _ = (total_tokens, gdn_bufs, ctx, stream);
        anyhow::bail!("prefill_phase1_l2_batched: only implemented for SSM layers")
    }

    /// Two-phase SSM prefill — Phase 2: GDN recurrence on the full sequence.
    ///
    /// Runs the WY4-persistent GDN kernel over all `total_len` tokens in
    /// `gdn_bufs` in a single launch. The kernel reads packed QKV and
    /// gate/beta from the full-sequence buffers and writes the GDN output.
    ///
    /// Only meaningful for SSM layers. Attention layers return `Ok(())`.
    fn prefill_gdn_full(
        &self,
        _state: &mut dyn LayerState,
        _gdn_bufs: &GdnPrefillBuffers,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        Ok(()) // No-op for attention layers
    }

    /// Q12 Path B: batched attention prefill across N stacked-input streams.
    ///
    /// Runs the full attention-layer prefill (rms_norm + residual, QKV proj,
    /// RoPE, KV-write, batched attention compute, O proj, post-attn norm,
    /// FFN, final residual) over `num_tokens = batch_size * chunk_len`
    /// stacked tokens, using `batched_meta` for per-stream metadata
    /// resolution.
    ///
    /// Default impl returns Err — only `Qwen3AttentionLayer` overrides.
    /// SSM/dense layers don't override (they have their own batched paths
    /// or work without batched metadata).
    ///
    /// Caller (model-level `prefill_attn_batched_layer`) is responsible for
    /// ensuring all streams share the same chunk_len, seq_len_start
    /// (q_offset), and that the layer is not MLA / not HDIM=512 / not HSS-
    /// engaged. The override bails Err if any unsupported case is detected.
    fn prefill_inner_batched_q12(
        &self,
        _hidden_stacked: DevicePtr,
        _residual_stacked: DevicePtr,
        _num_tokens: usize,
        _kv_cache: &mut PagedKvCache,
        _seq_len_start: usize,
        _batched_meta: &BatchedAttnMetadata,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("prefill_inner_batched_q12: not implemented for this layer type")
    }

    /// Q12 Path B: batched GDN recurrence across N streams.
    ///
    /// Runs the same WY32 / persistent / split4 GDN kernel as
    /// `prefill_gdn_full` but with `batch_size = batch_size` and
    /// `h_state_ptrs` pointing to a device array of N per-stream h_state
    /// pointers (staged by `TransformerModel::stage_h_state_ptrs`).
    /// `gdn_bufs.qkv` / `gate_beta` / `output` are stacked across N
    /// streams contiguously: each stream's data lives at
    /// `b * chunk_len * conv_dim` (BF16) within the buffer.
    ///
    /// Default impl returns `Err` — the SSM layer override implements the
    /// actual batched dispatch using the kernel handles loaded in
    /// commit `8d07ca4`. Attention layers don't override (they don't
    /// have a GDN step).
    fn prefill_gdn_full_batched(
        &self,
        _h_state_ptrs: DevicePtr,
        _gdn_bufs: &GdnPrefillBuffers,
        _batch_size: u32,
        _chunk_len: u32,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!(
            "prefill_gdn_full_batched: layer does not implement batched GDN \
             — caller should fall back to per-stream prefill_gdn_full"
        )
    }

    /// VARLEN batched GDN: process ragged co-dispatch lengths via `cu_seqlens` in
    /// ONE `gdn_prefill_fla(batch=N, is_varlen)` call (replaces the non-uniform
    /// per-request loop → fills chunk_delta_h's 32→32N CTAs). Returns `Ok(true)`
    /// if it ran, `Ok(false)` if not eligible (caller falls back to the loop).
    /// Default (non-SSM layers, or FLA disabled): `Ok(false)`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_gdn_full_batched_fla_varlen(
        &self,
        _h_state_ptrs: DevicePtr,
        _gdn_bufs: &GdnPrefillBuffers,
        _batch_size: u32,
        _cu_seqlens: DevicePtr,
        _max_num_chunks: u32,
        _total_nt: usize,
        _max_seqlen: u32,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Score pass: conv1d for `batch` streams laid out by the device
    /// `cu_seqlens` (rebased to `gdn_bufs`, whose rows start at pass row
    /// `row0`), each stream's window read from the conv state in the device
    /// table `inits` and written to the one in `states`. `Ok(false)`: no such
    /// launch here; the caller keeps `prefill_phase1_conv1d_one`. Default:
    /// `Ok(false)`.
    #[allow(clippy::too_many_arguments)]
    fn score_conv1d(
        &self,
        _tables: [DevicePtr; 2],
        _row0: usize,
        _gdn_bufs: &GdnPrefillBuffers,
        _batch: u32,
        _cu_seqlens: DevicePtr,
        _max_len: u32,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Score pass: one GDN scan over `batch` streams laid out by the device
    /// `cu_seqlens` (rebased to `gdn_bufs`), states advanced through the
    /// device table `h_ptrs`, each entry state read from the table `h_init`
    /// (`NULL`: from `h_ptrs`). `Ok(false)`: no single-launch scan here; the
    /// caller keeps its own path. Default: `Ok(false)`.
    #[allow(clippy::too_many_arguments)]
    fn score_gdn_scan(
        &self,
        _h_ptrs: DevicePtr,
        _h_init: DevicePtr,
        _gdn_bufs: &GdnPrefillBuffers,
        _batch: u32,
        _cu_seqlens: DevicePtr,
        _max_len: u32,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Two-phase SSM prefill — Phase 3: post-GDN processing.
    ///
    /// Reads GDN output and Z gate from `gdn_bufs` at `token_offset`,
    /// then runs gated RMS norm, output projection, residual add, and MoE
    /// for the chunk of `num_tokens` tokens.
    ///
    /// Only meaningful for SSM layers. Attention layers return `Ok(())`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_phase3(
        &self,
        _hidden: DevicePtr,
        _residual: DevicePtr,
        _num_tokens: usize,
        _gdn_bufs: &GdnPrefillBuffers,
        _token_offset: usize,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        Ok(()) // No-op for attention layers
    }

    /// Returns true if this layer is an SSM layer (supports two-phase prefill).
    ///
    /// When true, the model loop can use `prefill_phase1` / `prefill_gdn_full` /
    /// `prefill_phase3` instead of the monolithic `prefill`.
    fn is_ssm_layer(&self) -> bool {
        false
    }

    /// Whether this layer's `prefill_inner_batched_q12` applies
    /// `BatchedAttnMetadata::state_end` (the `prefix_bidir` score mask)
    /// rather than reading every stream causally. A score pass refuses a
    /// bidirectional request unless every non-SSM layer does. Default: false.
    fn honours_state_end(&self) -> bool {
        false
    }

    /// Whether this layer's batched prefill (`prefill_inner_batched_q12`,
    /// `prefill_phase1_proj_batched`, `prefill_phase3`) reads the `residual`
    /// buffer back. When no layer does, a score pass aliases it to `hidden`
    /// (the norms' residual copy then rewrites the bytes they just wrote).
    /// Default: true.
    fn prefill_reads_residual(&self) -> bool {
        true
    }

    /// Allocate the transposed MoE expert weights used by the coalesced
    /// prefill GEMM kernels. Called as a post-load pass from `factory::build`
    /// after LM-head NVFP4 quantization has freed BF16 headroom, so
    /// memory-tight EP configurations (e.g. MiniMax M2.7-NVFP4 EP=2) can
    /// fit the transpose that layer-0 preflight would otherwise reject.
    ///
    /// Default: no-op (non-MoE layers, and MoE layers whose loader already
    /// called `MoeLayer::transpose_for_prefill` inline during construction).
    fn transpose_moe_for_prefill(
        &mut self,
        _gpu: &dyn GpuBackend,
        _config: &ModelConfig,
    ) -> Result<()> {
        Ok(())
    }

    /// Like `transpose_moe_for_prefill` but only transposes the gate+up
    /// projections (skips the down projection), reducing the transpose cost
    /// from 3× to 2× per expert. Used as a memory-tight fallback by the
    /// MiniMax loader when full transpose doesn't fit.
    fn transpose_moe_gate_up_for_prefill(
        &mut self,
        _gpu: &dyn GpuBackend,
        _config: &ModelConfig,
    ) -> Result<()> {
        Ok(())
    }

    /// Wire a shared per-prefill `down_proj` transpose scratch into this
    /// layer's MoE block. Used as a memory-tight alternative to the
    /// persistent down transpose: factory allocates one shared scratch,
    /// every MoE layer reuses it layer-by-layer during sequential
    /// prefill. No-op for non-MoE layers and MoE layers that already
    /// have a persistent transposed down.
    fn set_moe_down_transpose_scratch(
        &mut self,
        _scratch_packed: DevicePtr,
        _scratch_scale: DevicePtr,
        _packed_ptrs_t: DevicePtr,
        _scale_ptrs_t: DevicePtr,
    ) {
    }

    /// Phase 8a unified-layout MoE transpose: build persistent transposed
    /// gate/up/down for all experts and free the untransposed copies.
    /// Phased flow keeps memory budget tight enough for MiniMax M2.7 EP=2.
    /// After this call, the untransposed-layout decode kernels can no
    /// longer execute correctly — `MoeLayer::use_t_layout_for_decode()` must
    /// gate dispatch to the `_t` decode kernels. Returns the original
    /// pointers it freed, which the weight store must stop tracking (#122).
    /// Default no-op.
    fn transpose_moe_for_prefill_unified(
        &mut self,
        _gpu: &dyn GpuBackend,
        _config: &ModelConfig,
    ) -> Result<Vec<DevicePtr>> {
        Ok(Vec::new())
    }

    /// Block C Path 2 hybrid-layout MoE transpose: build persistent
    /// transposed gate/up/down alongside the untransposed originals (no
    /// frees). Doubles MoE-weight memory but recovers the ~15 % decode
    /// regression of pure unified mode — decode + MTP verify dispatch
    /// keeps using the warp-reduction kernels on the originals while
    /// prefill (forward_batched) routes through transposed kernels.
    /// Caller must verify enough free memory before invocation. Default
    /// no-op for non-MoE layers.
    fn transpose_moe_for_prefill_hybrid(
        &mut self,
        _gpu: &dyn GpuBackend,
        _config: &ModelConfig,
    ) -> Result<()> {
        Ok(())
    }

    /// Decode K tokens through this layer using GEMM-batched projections.
    ///
    /// Used for speculative decode verification: processes multiple tokens
    /// per layer with GEMM for weight-heavy projections (amortizes bandwidth)
    /// and sequential ops for stateful/recurrent components.
    ///
    /// # Arguments
    /// * `hidden` - [K, hidden_size] BF16, read and written (K tokens contiguous)
    /// * `residual` - [K, hidden_size] BF16, scratch for residual stream
    /// * `num_tokens` - Number of tokens (K)
    /// * `state` - Per-layer state
    /// * `kv_cache` - Paged KV cache
    /// * `seq_len` - Starting sequence length (before these tokens)
    /// * `block_table` - Block table for KV cache
    /// * `ctx` - Shared context
    /// * `stream` - CUDA stream
    ///
    /// Default: falls back to sequential single-token decode calls.
    #[allow(clippy::too_many_arguments)]
    fn decode_batched(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache,
        seq_len: usize,
        block_table: &mut Vec<u32>,
        disk_block_ids: &mut Vec<u32>,
        disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        default_loops::decode_batched_default(
            self,
            hidden,
            residual,
            num_tokens,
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

    /// Decode `num_rows` rows that are NOT independent sequences: row `i`
    /// belongs to sequence `row_owner[i]`, and `seq_states` is indexed by
    /// sequence. This is the speculative-verify shape — K consecutive tokens
    /// of one sequence, or a ragged batch of them.
    ///
    /// The default forwards to `decode_multi_seq` with throwaway per-row
    /// states, which is exactly right for a layer that keeps no per-sequence
    /// state at the sublayer. A layer that DOES keep some (qwen4_exp's QSA
    /// indexer, whose `ingested` counter must advance once per row in order)
    /// must override this — handing it a fresh state per row silently gives
    /// the indexer an empty history.
    #[allow(clippy::too_many_arguments)]
    fn decode_multi_seq_rows<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_rows: usize,
        _seq_states: &'a mut [&'b mut (dyn LayerState + 'static)],
        _row_owner: &[usize],
        kv_cache: &mut PagedKvCache,
        seq_lens: &[usize],
        block_tables: &[Vec<u32>],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let mut owned: Vec<Box<dyn LayerState>> = (0..num_rows)
            .map(|_| self.alloc_state(ctx.gpu))
            .collect::<Result<_>>()?;
        let mut refs: Vec<&mut (dyn LayerState + 'static)> =
            owned.iter_mut().map(|s| s.as_mut()).collect();
        self.decode_multi_seq(
            hidden,
            residual,
            num_rows,
            num_rows,
            &mut refs,
            kv_cache,
            seq_lens,
            block_tables,
            ctx,
            stream,
        )
    }

    /// Write the KV rows of `rows` (metadata in `ctx`) and nothing else: no
    /// attention read, FFN or residual update. A one-layer drafter's KV row
    /// depends on its own input row only, which is what the qwen4_exp MTP
    /// absorb (`ATLAS_QWEN4EXP_MTP_ABSORB`) relies on. `Ok(false)` =
    /// unsupported.
    ///
    /// Ported from Enntity/atlas 166e2b1 / 030ec26 (AGPL-3.0-only).
    fn decode_rows_kv_only(
        &self,
        _rows: KvRows<'_>,
        _kv_cache: &mut PagedKvCache,
        _ctx: &ForwardContext,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Decode N sequences through this layer in a single batched call.
    ///
    /// Each sequence contributes 1 token. The weight matrices are loaded
    /// once and applied to all N sequences (amortizing memory bandwidth).
    ///
    /// # Arguments
    /// * `hidden` - [N, hidden_size] BF16, contiguous
    /// * `residual` - [N, hidden_size] BF16, contiguous
    /// * `num_seqs` - Number of sequences (N)
    /// * `active_seqs` - Rows `[0..active_seqs)` are live sequences; rows
    ///   `[active_seqs..num_seqs)` are CUDA-graph padding (zeroed hidden,
    ///   dummy states). Layers whose per-row work depends on per-sequence
    ///   state (e.g. the SSM HC path's PLE injection) must skip the padding
    ///   rows and must treat a padding-row invariant break as an error only
    ///   for `i < active_seqs`. Callers with no padding pass `num_seqs`.
    /// * `states` - N per-layer states (one per sequence)
    /// * `kv_cache` - Shared paged KV cache
    /// * `ctx` - Forward context (attn_metadata contains N-sequence metadata)
    /// * `stream` - CUDA stream
    ///
    /// Default: falls back to N sequential single-token decode calls.
    #[allow(clippy::too_many_arguments)]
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
        default_loops::decode_multi_seq_default(
            self,
            hidden,
            residual,
            num_seqs,
            active_seqs,
            states,
            kv_cache,
            seq_lens,
            block_tables,
            ctx,
            stream,
        )
    }

    /// Batched MTP verify: `n_seqs` sequences × `k` tokens through this layer
    /// in ONE weight sweep (rows seq-major, `r = i*k + j`, contiguous in
    /// `hidden`/`residual`). Projections/FFN batch across all `n_seqs*k` rows;
    /// the stateful recurrence (conv/GDN) runs per-sequence against
    /// `states[i]` with row-offset buffer bases — per-sequence math is
    /// byte-identical to the single-sequence `decode_batched` K-token body.
    ///
    /// Only SSM layers override (attention layers are handled by the caller
    /// via `decode_multi_seq`, which already takes per-row block tables and
    /// seq lens). Default: unsupported.
    ///
    /// `wy_tables`: this layer's slice of the model-staged WY pointer tables
    /// (layout above, `VERIFY_WY_LAYER_STRIDE_BYTES`; refreshed pre-graph
    /// every step) enabling the single-launch table-form WY batch. NULL →
    /// the layer keeps its per-sequence WY path.
    #[allow(clippy::too_many_arguments)]
    fn decode_verify_multi<'a, 'b: 'a>(
        &self,
        _hidden: DevicePtr,
        _residual: DevicePtr,
        _n_seqs: usize,
        _ks: &[usize],
        _states: &'a mut [&'b mut (dyn LayerState + 'static)],
        _kv_cache: &mut PagedKvCache,
        _wy_tables: DevicePtr,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        anyhow::bail!("decode_verify_multi: unsupported for this layer type")
    }

    /// Allocate per-sequence state for this layer.
    ///
    /// Called once when a new sequence is created. Returns:
    /// - `EmptyLayerState` for pure attention layers
    /// - `SsmLayerState` for SSM/recurrent layers
    fn alloc_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>>;

    /// The state of a graph-padding row of a batched step: its kernels may
    /// write it, nothing reads it back, and it is dropped without
    /// [`Self::free_state`]. Default: a fresh [`Self::alloc_state`], for
    /// layers whose states own no device memory.
    fn padding_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        self.alloc_state(gpu)
    }

    /// Release whatever `alloc_state` allocated for ONE finished sequence.
    ///
    /// Default no-op, because most layers keep no per-sequence device memory:
    /// attention lives in the paged KV cache and the SSM h/conv states are
    /// slots in a pool that `free_sequence` already releases.
    ///
    /// It exists for the states that DO own raw allocations, which had no way
    /// to give them back. `DevicePtr` is a bare handle with no `Drop`, and the
    /// backend only reclaims at process exit — its own log says so ("backend
    /// drop reclaimed N allocation(s) that no owner released"). So a state
    /// holding `gpu.alloc` memory leaked it for the process's life, once per
    /// sequence:
    ///
    ///   * `PleSeqState::conv` — (k-1)*dilation * hc*hidden * 4 = ~360 KB
    ///   * `QsaSeqState::{raw_keys, block_keys}` — [max_tokens, hd] +
    ///     [max_tokens/ratio, hd] BF16, ~2.5 MB, on each of the 12
    ///     full-attention layers
    ///
    /// ~25-30 MB per request on qwen4_exp, against the ~2 GB of slack left
    /// after a 117 GB resident load at util 0.90 — which is why the server was
    /// OOM-KILLED at request 80 of a 225-request run while surviving a
    /// 13-request smoke suite indefinitely.
    ///
    /// Symmetric with `alloc_state` on purpose, and mirrors the Proposer
    /// trait's existing `free_state`. Errors are reported by the caller rather
    /// than propagated: teardown must not be able to strand a sequence.
    fn free_state(&self, _gpu: &dyn GpuBackend, _state: &mut dyn LayerState) -> Result<()> {
        Ok(())
    }

    /// Collapse `num_rows` mHC highway rows at `streams` through this layer's
    /// attention-site pre-mixer into BF16 `[num_rows, hidden_size]` at `y_out`.
    /// Returns `Ok(true)` when this layer carries low-rank mHC weights and
    /// populated `y_out`, `Ok(false)` otherwise.
    #[allow(clippy::too_many_arguments)]
    fn hc_attn_pre_readout(
        &self,
        _gpu: &dyn GpuBackend,
        _streams: DevicePtr,
        _y_out: DevicePtr,
        _post_out: DevicePtr,
        _comb_out: DevicePtr,
        _scratch: DevicePtr,
        _num_rows: u32,
        _hidden_size: u32,
        _norm_eps: f32,
        _hc_rows: u32,
        _stream: u64,
    ) -> Result<bool> {
        Ok(false)
    }
}
