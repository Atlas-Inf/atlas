// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

//! Post-prefill snapshot + prefix-cache insert helper.
//!
//! The Marconi snapshot save (with reclaim retry on pool full) followed by a
//! prefix-cache insert that prefers the snapshot flavour when one was
//! successfully saved.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::PagedKvCache;

use super::super::types::TransformerModel;
use crate::layers::ops;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Save a Marconi SSM snapshot for the prefilled sequence (reclaiming
    /// from the prefix cache on pool exhaustion) and insert into the prefix
    /// cache. When the prompt has vision-pad tokens, the SSM snapshot is
    /// image-tainted and gets freed (radix block also skipped) so a different
    /// image's token stream can't collide with this entry on lookup.
    pub(super) fn prefill_save_snapshot_with_vision_gate(
        &self,
        tokens: &[u32],
        seq: &SequenceState,
        kv_cache: &mut PagedKvCache,
        bs: usize,
        stream: u64,
    ) {
        if self.ssm_snapshots.is_enabled() {
            let snap_result = match self.ssm_snapshots.save(
                seq.slot_idx,
                seq.session_hash,
                self.seq_ssm_h_is_f16(seq),
                self.seq_ssm_h_is_bf16(seq),
                &self.ssm_pool,
                self.gpu.as_ref(),
                stream,
            ) {
                Ok(Some(id)) => Some(id),
                Ok(None) => {
                    // Pool exhausted — evict LRU entries to reclaim a slot
                    if self.ssm_snapshots.reclaim_from_cache(
                        self.prefix_cache.as_ref(),
                        kv_cache,
                        self.ssm_tier_store.as_deref(),
                        self.gpu.as_ref(),
                    ) {
                        self.ssm_snapshots
                            .save(
                                seq.slot_idx,
                                seq.session_hash,
                                self.seq_ssm_h_is_f16(seq),
                                self.seq_ssm_h_is_bf16(seq),
                                &self.ssm_pool,
                                self.gpu.as_ref(),
                                stream,
                            )
                            .ok()
                            .flatten()
                    } else {
                        None
                    }
                }
                Err(_) => None,
            };
            if let Some(snap_id) = snap_result {
                // Order any later warm restore after this save's D2D (the
                // restore may run on a different stream under concurrency).
                if let Err(e) = self.record_snapshot_save_dispatch(stream) {
                    tracing::warn!("prefill snapshot save: record snapshot event: {e}");
                }
                if self.tokens_have_vision_pad(tokens) || self.hss_window_slid(seq) {
                    // Vision prefill: snapshot is image-tainted and the
                    // token stream collides across distinct images, so do
                    // not admit either the snapshot or the radix block.
                    // HSS-slid: `block_table` no longer parallels the token
                    // stream, so the blocks would be filed under chunks whose
                    // KV they don't hold (see `hss_window_slid`). The snapshot
                    // goes too — it is only reachable via the tree nodes we are
                    // declining to insert, so keeping it would leak a pool slot.
                    self.ssm_snapshots.free(snap_id);
                } else {
                    let (displaced, acquired) = self.prefix_cache.insert_with_snapshot(
                        tokens,
                        &seq.block_table,
                        &seq.disk_block_ids,
                        bs,
                        snap_id,
                        seq.session_hash,
                        seq.cached_prefix_tokens,
                        seq.adapter_id,
                    );
                    super::super::block_mgmt::cache_acquires_refs(seq, &acquired, kv_cache);
                    if let Some(old) = displaced {
                        self.ssm_snapshots.free(old);
                    }
                }
            } else if !self.tokens_have_vision_pad(tokens) && !self.hss_window_slid(seq) {
                let acquired = self.prefix_cache.insert(
                    tokens,
                    &seq.block_table,
                    &seq.disk_block_ids,
                    bs,
                    seq.cached_prefix_tokens,
                    seq.adapter_id,
                );
                super::super::block_mgmt::cache_acquires_refs(seq, &acquired, kv_cache);
            }
        } else if !self.tokens_have_vision_pad(tokens) && !self.hss_window_slid(seq) {
            let acquired = self.prefix_cache.insert(
                tokens,
                &seq.block_table,
                &seq.disk_block_ids,
                bs,
                seq.cached_prefix_tokens,
                seq.adapter_id,
            );
            super::super::block_mgmt::cache_acquires_refs(seq, &acquired, kv_cache);
        }
    }
}
