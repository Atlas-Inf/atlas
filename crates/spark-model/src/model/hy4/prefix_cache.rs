// SPDX-License-Identifier: AGPL-3.0-only

//! Chunk-aligned cross-request prefix caching for `Hy4Model`.
//!
//! Snapshots are saved and restored strictly at non-final prefill chunk
//! boundaries (`sub_end < tokens.len()`) so that:
//! 1. Cold and warm executions traverse the exact same chunk boundaries,
//!    preserving BF16 GEMM/attention accumulation order bit-for-bit.
//! 2. Circular SWA KV buffers (`576` slots) and DSA paged KV + `IndexPool` +
//!    rolling 4-slot `tail` + `scratch.indices` are restored at the exact
//!    `source.len` position where the snapshot was taken.
//! 3. Rank 0 and Rank 1 execute `PREFIX_SAVE` and `PREFIX_RESTORE` in lockstep
//!    over the TP=2 wire protocol so both ranks maintain identical LRU state.

use super::*;
use std::sync::atomic::Ordering;

pub(super) const PREFIX_SAVE: u32 = 10;
pub(super) const PREFIX_RESTORE: u32 = 11;
pub(super) const PREFIX_TAIL_GRANULE: usize = 64;
const MAX_PREFIX_SNAPSHOTS: usize = 4;

pub(super) struct PrefixSnapshot<'a> {
    pub(super) caches: Vec<AttentionCache<'a, 'a>>,
    pub(super) history: Vec<u32>,
}

self_cell::self_cell! {
    pub(super) struct PrefixCell {
        owner: super::RequestOwner,
        #[covariant]
        dependent: PrefixSnapshot,
    }
}

pub(super) fn enabled_from_env(v: Option<&str>) -> bool {
    matches!(v, Some("1") | Some("true"))
}

pub(super) fn disabled_from_env(v: Option<&str>) -> bool {
    matches!(v, Some("0") | Some("false"))
}

impl Hy4Model {
    pub(crate) fn enable_prefix_caching(&mut self) -> Result<()> {
        let r = self
            .cell
            .as_ref()
            .context("Hy4 model torn down")?
            .borrow_dependent();
        if !disabled_from_env(std::env::var("ATLAS_HY4_PREFIX_CACHE").ok().as_deref()) {
            r.prefix_caching.store(true, Ordering::Relaxed);
            tracing::info!("HY4 chunk-aligned prefix caching enabled");
        }
        Ok(())
    }

    pub(super) fn prefill_chunks_with_prefix(
        &self,
        tokens: &[u32],
        seq: &mut crate::traits::SequenceState,
        start: usize,
        end: usize,
        last: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        let s = self.borrow_owner();
        let r = self.borrow_dependent();
        let prefix_caching = r.prefix_caching.load(Ordering::Relaxed);
        let cap = r.prefill.capacity;
        let g = PREFIX_TAIL_GRANULE;
        let mut logits = DevicePtr::NULL;
        for chunk in tokens[start..end].chunks(cap) {
            let sub_start = seq.seq_len;
            let sub_end = sub_start + chunk.len();
            let sub_last = last && sub_end == end;
            let step = cap.min(end - start);
            if prefix_caching
                && sub_start == 0
                && (tokens.len() > step || tokens.len() > g)
                && let Some((idx, restored)) = r.match_prefix(tokens, step)
            {
                let stream = self.eager_stream(stream)?;
                self.send([
                    PREFIX_RESTORE,
                    u32::try_from(seq.slot_idx)?,
                    u32::try_from(restored)?,
                    u32::try_from(idx)?,
                ])?;
                r.restore_prefix(seq.slot_idx, restored, idx, stream)?;
            }
            if prefix_caching && !sub_last && r.restored_len(seq.slot_idx) >= sub_end {
                seq.tokens.extend_from_slice(chunk);
                seq.seq_len = sub_end;
                seq.cached_prefix_tokens = sub_end;
                continue;
            }
            if prefix_caching && sub_last && tokens.len() > cap {
                let tail_cut = ((end - 1) / g) * g;
                if tail_cut > sub_start {
                    let restored = r.restored_len(seq.slot_idx);
                    if restored >= tail_cut {
                        seq.tokens.extend_from_slice(&tokens[sub_start..tail_cut]);
                        seq.seq_len = tail_cut;
                        seq.cached_prefix_tokens = tail_cut;
                    } else {
                        if restored > sub_start {
                            seq.tokens.extend_from_slice(&tokens[sub_start..restored]);
                            seq.seq_len = restored;
                            seq.cached_prefix_tokens = restored;
                        }
                        let batch_start = seq.seq_len;
                        self.forward_rows(
                            &tokens[batch_start..tail_cut],
                            seq,
                            super::batch::BATCH,
                            stream,
                        )?;
                        let stream = self.eager_stream(stream)?;
                        self.send([
                            PREFIX_SAVE,
                            u32::try_from(seq.slot_idx)?,
                            u32::try_from(tail_cut)?,
                            0,
                        ])?;
                        r.save_prefix(s, seq.slot_idx, tail_cut, stream)?;
                    }
                    logits =
                        self.forward_rows(&tokens[tail_cut..end], seq, super::batch::LAST, stream)?;
                    continue;
                }
            }
            let mode = if sub_last {
                super::batch::LAST
            } else {
                super::batch::BATCH
            };
            logits = self.forward_rows(chunk, seq, mode, stream)?;
            if prefix_caching && !sub_last && sub_end + chunk.len() >= tokens.len() {
                let stream = self.eager_stream(stream)?;
                self.send([
                    PREFIX_SAVE,
                    u32::try_from(seq.slot_idx)?,
                    u32::try_from(sub_end)?,
                    0,
                ])?;
                r.save_prefix(s, seq.slot_idx, sub_end, stream)?;
            }
        }
        Ok(logits)
    }
}

impl Runtime<'_> {
    /// Finds the longest cached snapshot in `self.prefix_cache` whose length
    /// `s` is strictly `< tokens.len()`, matches `tokens[..s]` exactly, and
    /// lands either on a full `step` chunk boundary or on a `64`-token tail
    /// boundary inside the final `step` chunk of `tokens`.
    pub(super) fn match_prefix(&self, tokens: &[u32], step: usize) -> Option<(usize, usize)> {
        if step == 0 {
            return None;
        }
        let granule = step.min(PREFIX_TAIL_GRANULE);
        if tokens.len() <= step && tokens.len() <= PREFIX_TAIL_GRANULE {
            return None;
        }
        let min_len = if step < PREFIX_TAIL_GRANULE {
            step
        } else {
            PREFIX_TAIL_GRANULE
        };
        let last_chunk_start = ((tokens.len() - 1) / step) * step;
        let cache = self.prefix_cache.lock();
        cache
            .iter()
            .enumerate()
            .filter_map(|(idx, cell)| {
                let snap = cell.borrow_dependent();
                let s = snap.history.len();
                let aligned =
                    s.is_multiple_of(step) || (s >= last_chunk_start && s.is_multiple_of(granule));
                (s >= min_len && s < tokens.len() && aligned && tokens[..s] == snap.history[..])
                    .then_some((idx, s))
            })
            .max_by_key(|&(_, s)| s)
    }

    pub(super) fn restored_len(&self, slot: usize) -> usize {
        self.requests
            .lock()
            .get(&slot)
            .map_or(0, |c| c.borrow_dependent().history.len())
    }

    pub(super) fn save_prefix(
        &self,
        s: &Arc<Shared>,
        slot: usize,
        position: usize,
        stream: u64,
    ) -> Result<()> {
        let requests = self.requests.lock();
        let mut cache = self.prefix_cache.lock();
        let req = requests
            .get(&slot)
            .context("Hy4 prefix save slot missing")?
            .borrow_dependent();
        ensure!(
            !req.poisoned && position > 0 && req.history.len() == position,
            "Hy4 prefix save state mismatch"
        );
        if let Some(idx) = cache
            .iter()
            .position(|c| c.borrow_dependent().history == req.history)
        {
            let cell = cache.remove(idx);
            cache.push(cell);
            return Ok(());
        }
        if cache.len() >= MAX_PREFIX_SNAPSHOTS {
            let mut cell = cache.remove(0);
            cell.with_dependent_mut(|_, snap| -> Result<()> {
                for (dst, src) in snap.caches.iter_mut().zip(&req.layers) {
                    dst.copy_committed_state_from(&src.attn, stream)?;
                }
                snap.history.clone_from(&req.history);
                Ok(())
            })?;
            cache.push(cell);
            return Ok(());
        }
        let cell = PrefixCell::try_new(
            RequestOwner {
                shared: s.clone(),
                layers: self.layers.clone(),
            },
            |owner| {
                let mut caches = Vec::with_capacity(owner.layers.len());
                for (layer_cell, src) in owner.layers.iter().zip(&req.layers) {
                    let b = layer_cell.borrow_dependent();
                    let mut dst =
                        AttentionCache::new(&b.attn, owner.shared.max_seq, owner.shared.page_size)?;
                    dst.copy_committed_state_from(&src.attn, stream)?;
                    caches.push(dst);
                }
                Ok::<_, anyhow::Error>(PrefixSnapshot {
                    caches,
                    history: req.history.clone(),
                })
            },
        )?;
        cache.push(cell);
        Ok(())
    }

    pub(super) fn restore_prefix(
        &self,
        slot: usize,
        position: usize,
        idx: usize,
        stream: u64,
    ) -> Result<()> {
        let mut requests = self.requests.lock();
        let mut cache = self.prefix_cache.lock();
        ensure!(idx < cache.len(), "Hy4 prefix restore index out of bounds");
        let req_cell = requests
            .get_mut(&slot)
            .context("Hy4 prefix restore slot missing")?;
        req_cell.with_dependent_mut(|_, data| -> Result<()> {
            let snap = cache[idx].borrow_dependent();
            ensure!(
                !data.poisoned
                    && snap.history.len() == position
                    && data.history.len() < position
                    && snap.history.starts_with(&data.history),
                "Hy4 prefix restore state mismatch"
            );
            for (dst, src) in data.layers.iter_mut().zip(&snap.caches) {
                dst.attn.copy_committed_state_from(src, stream)?;
            }
            data.history.clone_from(&snap.history);
            Ok(())
        })?;
        let cell = cache.remove(idx);
        cache.push(cell);
        Ok(())
    }
}
