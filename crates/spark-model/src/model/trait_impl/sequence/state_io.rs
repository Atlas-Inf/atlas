// SPDX-License-Identifier: AGPL-3.0-only

//! Sequence save/restore state I/O for `TransformerModel` (split from sequence.rs for the 500-LoC cap).
use anyhow::Result;

use crate::layer::SsmLayerState;
use crate::model::types::TransformerModel;
use crate::traits::SequenceState;

impl TransformerModel {
    // TODO(glm-sparse-index swap): `--swap-space-gb` preemption saves and
    // restores only per-layer K/V (+ SSM, aux). A cache with a sparse semantic
    // index (GLM-5.x) also holds, per block, the pooled index keys + scales
    // (`sparse_index_pool_ptr` / `sparse_index_scale_pool_ptr`) and a raw
    // key/gate tail for the pool still being assembled — per block, or lent
    // from `tail_slots` (then the restored blocks must be re-lent via
    // `lend_tail_slots` and the tails copied by slot). None of that is in the
    // image, so a GLM sequence swapped back in decodes against the stale index
    // of whatever last used those physical blocks. Not a small fix (format +
    // tail-slot handling); until then do not combine --swap-space-gb with GLM
    // sparse-index models. (A bail here would requeue the victim every step.)
    pub(crate) fn save_sequence_state_dispatch(
        &self,
        seq: &SequenceState,
        writer: &mut dyn std::io::Write,
    ) -> Result<()> {
        let gpu = self.gpu.as_ref();
        let stream = gpu.default_stream();

        // The last verify's commit of the SSM state may still be running on the
        // secondary stream.
        self.sync_secondary_dispatch()?;

        // KV: every copy is enqueued before the one sync. A sync per copy
        // drains the stream twice per layer per block, thousands of times for
        // a long sequence.
        let mut kv_image = Vec::new();
        {
            let kv = self.kv_cache.lock();
            kv_image.resize(seq.block_table.len() * kv.block_image_bytes(), 0);
            let queued = kv.queue_blocks_to_host(&seq.block_table, &mut kv_image, gpu, stream);
            // Also after a failure: the copies already queued write into
            // `kv_image`.
            gpu.synchronize(stream)?;
            queued?;
        }
        writer.write_all(&kv_image)?;
        drop(kv_image);

        for state in &seq.layer_states {
            let Some(ssm) = state.as_any().downcast_ref::<SsmLayerState>() else {
                continue;
            };
            // Pool h STORAGE width: the swap record holds exactly what the
            // slot holds, and says in which dtype.
            let mut h_buf = vec![0u8; self.ssm_pool.h_stored_bytes];
            let mut c_buf = vec![0u8; self.ssm_pool.conv_bytes];
            gpu.copy_d2h(ssm.h_state, &mut h_buf)?;
            gpu.copy_d2h(ssm.conv_state, &mut c_buf)?;
            writer.write_all(&[u8::from(ssm.h_is_f16), u8::from(ssm.h_is_bf16)])?;
            writer.write_all(&h_buf)?;
            writer.write_all(&c_buf)?;
        }

        // What a prefix-cache snapshot carries besides KV and SSM: the n-gram
        // history (PLE), the sparse-attention index (QSA).
        let aux = self.collect_aux_states(seq, stream)?;
        gpu.synchronize(stream)?;
        writer.write_all(&(aux.len() as u32).to_le_bytes())?;
        for (layer, blob) in &aux {
            writer.write_all(&layer.to_le_bytes())?;
            writer.write_all(&(blob.len() as u64).to_le_bytes())?;
            writer.write_all(blob)?;
        }

        writer.flush()?;
        Ok(())
    }

    pub(crate) fn restore_sequence_state_dispatch(
        &self,
        seq: &mut SequenceState,
        num_blocks: usize,
        reader: &mut dyn std::io::Read,
    ) -> Result<()> {
        let gpu = self.gpu.as_ref();
        let stream = gpu.default_stream();

        let block_bytes = self.kv_cache.lock().block_image_bytes();
        let mut kv_image = vec![0u8; num_blocks * block_bytes];
        reader.read_exact(&mut kv_image)?;
        {
            let mut kv = self.kv_cache.lock();
            for _ in 0..num_blocks {
                // The table owns each block at once: freeing the sequence
                // after a failure returns them.
                seq.block_table.push(kv.alloc_block()?);
            }
            let queued = kv.queue_blocks_from_host(&seq.block_table, &kv_image, gpu, stream);
            gpu.synchronize(stream)?;
            queued?;
        }
        drop(kv_image);

        for state in &mut seq.layer_states {
            let Some(ssm) = state.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            let mut dtype = [0u8; 2];
            let mut h_buf = vec![0u8; self.ssm_pool.h_stored_bytes];
            let mut c_buf = vec![0u8; self.ssm_pool.conv_bytes];
            reader.read_exact(&mut dtype)?;
            reader.read_exact(&mut h_buf)?;
            reader.read_exact(&mut c_buf)?;
            gpu.copy_h2d(&h_buf, ssm.h_state)?;
            gpu.copy_h2d(&c_buf, ssm.conv_state)?;
            (ssm.h_is_f16, ssm.h_is_bf16) = (dtype[0] != 0, dtype[1] != 0);
        }

        let mut word = [0u8; 4];
        reader.read_exact(&mut word)?;
        let mut aux = Vec::new();
        for _ in 0..u32::from_le_bytes(word) {
            let mut len = [0u8; 8];
            reader.read_exact(&mut word)?;
            reader.read_exact(&mut len)?;
            let mut blob = vec![0u8; u64::from_le_bytes(len) as usize];
            reader.read_exact(&mut blob)?;
            aux.push((u32::from_le_bytes(word), blob));
        }
        self.apply_aux_states(seq, &aux, stream)?;
        gpu.synchronize(stream)
    }
}

#[cfg(test)]
#[path = "state_io_tests.rs"]
mod tests;
