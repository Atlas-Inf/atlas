// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use spark_runtime::{kernel_args::KernelLaunch, weights::WeightDtype};

/// Reduced draft correction head (`ATLAS_HY4_DRAFT_VOCAB=K[:S]`): a
/// compacted copy of the `lm_head` rows the drafter may propose — token ids
/// `[0, K)` plus the special/atomic tail `[S, vocab)` (the HY4 checkpoint's
/// 832 added tokens start at 120000, the default `S`). The drafter argmaxes
/// the compacted distribution and remaps to global token ids, so a full
/// correction step streams `Kc/world × hidden` bytes instead of the full
/// 120,832-row shard. Drafting is a proposal-only path — the target verify
/// recomputes exact full-vocab logits — so compaction can only change the
/// acceptance rate, never correctness. Absent/0 disables (full head).
pub(super) struct DraftHead {
    pub weight: DevicePtr,
    pub rows: usize,
    pub start: usize,
    pub total: usize,
    pub remap: DevicePtr,
}

pub(super) struct VocabHead {
    pub weight: DevicePtr,
    pub rows: usize,
    pub start: usize,
    pub draft: Option<DraftHead>,
}

fn partition(vocab: usize, world: usize, rank: usize) -> Result<(usize, usize)> {
    ensure!(
        vocab > 0 && matches!(world, 1 | 2) && rank < world && vocab.is_multiple_of(world),
        "Hy4 vocabulary must divide TP ranks"
    );
    let rows = vocab / world;
    Ok((rank * rows, rows))
}

impl VocabHead {
    pub fn load(
        c: &ModelConfig,
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        memory: &mut Owned<'_>,
    ) -> Result<Self> {
        let (start, rows) = partition(c.vocab_size, c.tp_world_size, c.tp_rank)?;
        let src = store.get("lm_head.weight")?;
        ensure!(
            src.shape == [c.vocab_size, c.hidden_size]
                && matches!(src.dtype, WeightDtype::FP32 | WeightDtype::BF16),
            "Hy4 LM head requires unquantized BF16/FP32 checkpoint weight"
        );
        let elements = rows
            .checked_mul(c.hidden_size)
            .context("Hy4 head size overflow")?;
        ensure!(elements <= u32::MAX as usize, "Hy4 head shard too large");
        let weight = memory.alloc(elements * 2)?;
        let stream = gpu.default_stream();
        KernelLaunch::new(
            gpu,
            gpu.op_cache().kernel(gpu, "hy4_model", "hy4_head_bf16")?,
        )
        .grid([(elements as u32).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(
            src.ptr
                .offset(start * c.hidden_size * src.dtype.byte_size()),
        )
        .arg_ptr(weight)
        .arg_u32(elements as u32)
        .arg_u32(u32::from(src.dtype == WeightDtype::FP32))
        .launch(stream)?;
        gpu.synchronize(stream)?;
        let draft = Self::load_draft(c, src, gpu, memory)?;
        if store.get("model.embed_tokens.weight")?.ptr != src.ptr {
            store.reclaim(gpu, "lm_head.weight")?;
        }
        tracing::info!(
            "HY4 BF16 vocab head: rank={} start={start} rows={rows} bytes={}",
            c.tp_rank,
            elements * 2
        );
        Ok(Self {
            weight,
            rows,
            start,
            draft,
        })
    }

    /// Compacted draft head rows `[0, K) ∪ [S, vocab)`, padded to the TP
    /// world by repeating row 0 (a duplicate row only wastes a little
    /// compute; its remap target is a valid token either way). Each rank
    /// gathers its even share of the compact rows from the original
    /// checkpoint weight, so this must run before the source is reclaimed.
    fn load_draft(
        c: &ModelConfig,
        src: &spark_runtime::weights::WeightTensor,
        gpu: &dyn GpuBackend,
        memory: &mut Owned<'_>,
    ) -> Result<Option<DraftHead>> {
        let Some(spec) = std::env::var("ATLAS_HY4_DRAFT_VOCAB").ok() else {
            return Ok(None);
        };
        let (k, s) = match spec.split(':').collect::<Vec<_>>().as_slice() {
            [k] => (k.trim().parse::<usize>().ok(), Some(120000)),
            [k, s] => (k.trim().parse().ok(), s.trim().parse().ok()),
            _ => (None, None),
        };
        let (Some(k), Some(s)) = (k, s) else {
            anyhow::bail!("ATLAS_HY4_DRAFT_VOCAB must be K or K:S");
        };
        let vocab = c.vocab_size;
        ensure!(
            k > 0 && k <= s && s <= vocab && vocab - s + k > 0,
            "ATLAS_HY4_DRAFT_VOCAB out of range"
        );
        let world = c.tp_world_size;
        let index = draft_index(vocab, k, s, world)?;
        let total = index.len();
        let rows = total / world;
        let start = c.tp_rank * rows;
        let shard: Vec<u32> = index[start..start + rows].to_vec();
        let stream = gpu.default_stream();
        let ids = memory.alloc(total * 4)?;
        gpu.copy_h2d(
            &index
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>(),
            ids,
        )?;
        let shard_ids = memory.alloc(rows * 4)?;
        gpu.copy_h2d(
            &shard
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>(),
            shard_ids,
        )?;
        let weight = memory.alloc(rows * c.hidden_size * 2)?;
        KernelLaunch::new(
            gpu,
            gpu.op_cache()
                .kernel(gpu, "hy4_model", "hy4_model_head_gather")?,
        )
        .grid([(c.hidden_size as u32).div_ceil(256), rows as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(src.ptr)
        .arg_ptr(weight)
        .arg_ptr(shard_ids)
        .arg_u32(rows as u32)
        .arg_u32(c.hidden_size as u32)
        .arg_u32(u32::from(src.dtype == WeightDtype::FP32))
        .launch(stream)?;
        gpu.synchronize(stream)?;
        tracing::info!(
            "HY4 reduced draft head: K={k} S={s} compact={total} rows/rank={rows}              ({:.1}x smaller)",
            vocab as f64 / total as f64
        );
        Ok(Some(DraftHead {
            weight,
            rows,
            start,
            total,
            remap: ids,
        }))
    }

    pub fn gather(&self, s: &Shared, logits: DevicePtr, stream: u64) -> Result<()> {
        if s.config.tp_world_size == 2 {
            let comm = s
                .comm
                .as_deref()
                .context("Hy4 head gather requires communicator")?;
            crate::layers::glm_kv_shard::pair_exchange(
                comm,
                logits.offset(self.start * 4),
                logits.offset((self.rows - self.start) * 4),
                self.rows * 4,
                stream,
            )?;
        }
        Ok(())
    }
}

/// Compacted draft-vocabulary index: global token ids `[0, K) ∪ [S, vocab)`,
/// padded with id 0 to the TP world so every rank owns an equal share.
pub(super) fn draft_index(vocab: usize, k: usize, s: usize, world: usize) -> Result<Vec<u32>> {
    ensure!(
        k > 0 && k <= s && s <= vocab && world > 0,
        "draft vocabulary selection out of range"
    );
    let mut index: Vec<u32> = (0..k as u32).chain(s as u32..vocab as u32).collect();
    while !index.len().is_multiple_of(world) {
        index.push(0);
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn draft_index_covers_prefix_and_special_tail() {
        // HY4 geometry: 120,000 BPE ids + 832 added tokens.
        let index = draft_index(120832, 32768, 120000, 2).unwrap();
        assert_eq!(index.len() % 2, 0);
        assert_eq!(&index[..4], &[0, 1, 2, 3]);
        assert_eq!(index[32767], 32767);
        assert_eq!(index[32768], 120000);
        assert!(index.contains(&120831));
        assert!(!index[..32768].contains(&40000));
        // Padding (if any) repeats id 0, a valid token.
        let unpadded = 32768 + 832;
        for &pad in &index[unpadded.min(index.len())..] {
            assert_eq!(pad, 0);
        }
    }
    #[test]
    fn draft_index_rejects_inverted_or_empty_selection() {
        assert!(draft_index(120832, 0, 120000, 2).is_err());
        assert!(draft_index(120832, 120001, 120000, 2).is_err());
        assert!(draft_index(120832, 100, 99, 2).is_err());
        assert!(draft_index(120832, 100, 120833, 2).is_err());
    }
    #[test]
    fn vocab_partition_is_contiguous_and_complete() {
        assert_eq!(partition(120832, 2, 0).unwrap(), (0, 60416));
        assert_eq!(partition(120832, 2, 1).unwrap(), (60416, 60416));
        assert_eq!(partition(17, 1, 0).unwrap(), (0, 17));
    }
    #[test]
    fn invalid_vocab_topology_is_rejected() {
        for args in [(0, 1, 0), (17, 2, 0), (16, 0, 0), (16, 2, 2)] {
            assert!(partition(args.0, args.1, args.2).is_err());
        }
    }
}
