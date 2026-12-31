// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use crate::traits::{Model, SequenceState};
use spark_runtime::kernel_args::KernelLaunch;

impl NemoChonkModel {
    fn unavailable<T>() -> Result<T> {
        bail!("NemoChonk native speculative/extended serving path is not implemented")
    }
}

impl Model for NemoChonkModel {
    fn teardown(&mut self) -> Result<()> {
        let mut guard = self.cell.lock();
        if let Some(cell) = guard.as_mut() {
            cell.with_dependent_mut(|owner, r| {
                let gpu = owner.gpu.as_ref();
                gpu.synchronize(gpu.default_stream())?;
                r.decode_graphs.destroy(gpu);
                for ptr in r.allocations.iter().rev() {
                    gpu.free(*ptr)?;
                }
                Ok::<(), anyhow::Error>(())
            })?;
        }
        guard.take();
        Ok(())
    }

    fn prefill(&self, tokens: &[u32], seq: &mut SequenceState, _stream: u64) -> Result<P> {
        self.prefill_chunk(tokens, seq, 0, tokens.len(), true, _stream)
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        start: usize,
        len: usize,
        last: bool,
        _stream: u64,
    ) -> Result<P> {
        let end = start.checked_add(len).context("NemoChonk chunk overflow")?;
        ensure!(
            len > 0 && end <= tokens.len() && seq.seq_len == start && last == (end == tokens.len()),
            "invalid or discontinuous NemoChonk prefill chunk"
        );
        let ptr = self.forward_chunk(&tokens[start..end], seq, last)?;
        seq.tokens.extend_from_slice(&tokens[start..end]);
        seq.seq_len = end;
        seq.prompt_len = tokens.len();
        Ok(ptr)
    }

    fn decode(&self, token: u32, seq: &mut SequenceState, _stream: u64) -> Result<P> {
        let ptr = self.forward_decode_single(token, seq)?;
        seq.tokens.push(token);
        seq.seq_len += 1;
        Ok(ptr)
    }

    fn decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        stream: u64,
    ) -> Result<P> {
        ensure!(
            !tokens.is_empty() && tokens.len() == seqs.len(),
            "invalid NemoChonk decode batch"
        );
        if tokens.len() == 1 {
            return self.decode(tokens[0], seqs[0], stream);
        }
        self.forward_decode_batch(tokens, seqs)
    }

    fn alloc_sequence(&self) -> Result<SequenceState> {
        self.with_runtime(|owner, r| {
            let mut slots = owner.slots.lock();
            let slot = slots
                .iter()
                .position(|used| !*used)
                .context("NemoChonk no free sequence slots")?;
            slots[slot] = true;
            drop(slots);
            let gpu = owner.gpu.as_ref();
            let stream = gpu.default_stream();
            gpu.memset_async(
                r.engine.recurrent.offset(slot * forward::REC),
                0,
                forward::REC,
                stream,
            )?;
            gpu.synchronize(stream)?;
            Ok(SequenceState::host_only(slot))
        })
    }

    fn free_sequence(&self, seq: &mut SequenceState) -> Result<()> {
        if seq.slot_idx == usize::MAX {
            return Ok(());
        }
        self.with_runtime(|owner, _| {
            let mut slots = owner.slots.lock();
            if seq.slot_idx < slots.len() {
                slots[seq.slot_idx] = false;
            }
            seq.slot_idx = usize::MAX;
            Ok(())
        })
    }

    fn compact_sequence(&self, seq: &mut SequenceState, new_slot: usize) -> Result<bool> {
        Ok(seq.slot_idx == new_slot)
    }
    fn detach_slot_for_reuse(&self, _seq: &mut SequenceState) {}
    fn cache_sequence(&self, _seq: &SequenceState) {}

    fn vocab_size(&self) -> usize {
        VOCAB as usize
    }
    fn bind_gpu_to_thread(&self) -> Result<()> {
        self.with_runtime(|owner, _| owner.gpu.bind_to_thread())
    }
    fn copy_logits_to_host(&self, ptr: P, dst: &mut [u8]) -> Result<()> {
        self.with_runtime(|owner, _| owner.gpu.copy_d2h(ptr, dst))
    }
    fn logits_ptr_is_fp32(&self, _ptr: P) -> bool {
        self.with_runtime(|_, r| Ok(!r.mx_lm_head)).unwrap_or(false)
    }
    fn decode_logits_fp32(&self) -> bool {
        self.with_runtime(|_, r| Ok(!r.mx_lm_head)).unwrap_or(false)
    }
    fn decode_logits_ptr(&self) -> P {
        self.logits_buffer_ptr()
    }
    fn logits_buffer_ptr(&self) -> P {
        self.with_runtime(|_, r| Ok(r.logits)).unwrap_or(P::NULL)
    }

    fn argmax_on_device(&self, ptr: P, stream: u64) -> Result<u32> {
        self.with_runtime(|owner, r| {
            let stream = if stream == 0 {
                owner.gpu.default_stream()
            } else {
                stream
            };
            KernelLaunch::new(owner.gpu.as_ref(), r.argmax_kernel)
                .grid([1, 1, 1])
                .block([1024, 1, 1])
                .arg_ptr(ptr)
                .arg_ptr(r.argmax_out)
                .arg_u32(VOCAB)
                .launch(stream)?;
            if stream != owner.gpu.default_stream() {
                owner.gpu.synchronize(stream)?;
            }
            let mut bytes = [0; 4];
            owner.gpu.copy_d2h(r.argmax_out, &mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        })
    }

    fn argmax_batch(&self, ptr: P, n: usize, stream: u64) -> Result<Vec<u32>> {
        let batched = self.with_runtime(|owner, r| {
            let stream = if stream == 0 {
                owner.gpu.default_stream()
            } else {
                stream
            };
            if r.mx_lm_head
                && n > 1
                && let Some(kernel) = r.argmax_batch_kernel
            {
                crate::layers::ops::argmax_bf16_batch(
                    owner.gpu.as_ref(),
                    kernel,
                    ptr,
                    r.argmax_out,
                    VOCAB,
                    n as u32,
                    VOCAB,
                    stream,
                )?;
                if stream != owner.gpu.default_stream() {
                    owner.gpu.synchronize(stream)?;
                }
                let mut bytes = vec![0; 4 * n];
                owner.gpu.copy_d2h(r.argmax_out, &mut bytes)?;
                return Ok(Some(
                    bytes
                        .chunks_exact(4)
                        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                        .collect(),
                ));
            }
            Ok(None)
        })?;
        if let Some(tokens) = batched {
            return Ok(tokens);
        }
        let elem = self
            .with_runtime(|_, r| Ok(r.logits_elem_bytes))
            .unwrap_or(4);
        (0..n)
            .map(|i| self.argmax_on_device(ptr.offset(i * VOCAB as usize * elem), stream))
            .collect()
    }

    fn hidden_after_norm(&self) -> P {
        self.with_runtime(|_, r| Ok(r.engine.slot(2)))
            .unwrap_or(P::NULL)
    }

    fn has_ssm_layers(&self) -> bool {
        true
    }
    fn is_mla(&self) -> bool {
        true
    }
    fn supports_chunked_mla(&self) -> bool {
        true
    }
    fn verify_context_limit(&self) -> Option<usize> {
        self.with_runtime(|owner, _| Ok(owner.max_seq)).ok()
    }

    fn num_free_blocks(&self) -> usize {
        self.with_runtime(|owner, _| {
            let free = owner.slots.lock().iter().filter(|used| !**used).count();
            Ok(free * owner.max_seq)
        })
        .unwrap_or(0)
    }
    fn num_total_blocks(&self) -> usize {
        self.with_runtime(|owner, _| Ok(owner.max_batch * owner.max_seq))
            .unwrap_or(0)
    }

    fn default_stream(&self) -> u64 {
        self.with_runtime(|owner, _| Ok(owner.gpu.default_stream()))
            .unwrap_or(0)
    }
    fn create_stream(&self) -> Result<u64> {
        Ok(self.default_stream())
    }
    fn create_event(&self) -> Result<u64> {
        self.with_runtime(|owner, _| owner.gpu.create_event())
    }
    fn record_event(&self, event: u64, stream: u64) -> Result<()> {
        self.with_runtime(|owner, _| owner.gpu.record_event(event, stream))
    }
    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
        self.with_runtime(|owner, _| owner.gpu.stream_wait_event(stream, event))
    }
    fn synchronize(&self, stream: u64) -> Result<()> {
        self.with_runtime(|owner, _| owner.gpu.synchronize(stream))
    }

    fn generate_speculative(
        &self,
        _t: &[u32],
        _p: &spark_runtime::sampler::SamplingParams,
        _n: usize,
    ) -> Result<crate::engine::GenerateResult> {
        Self::unavailable()
    }
    fn run_mtp_propose(
        &self,
        _t: u32,
        _p: usize,
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<Option<u32>> {
        Self::unavailable()
    }
    fn run_mtp_propose_multi(
        &self,
        _t: u32,
        _p: usize,
        _n: usize,
        _s: &mut SequenceState,
        _st: u64,
        _g: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        Self::unavailable()
    }
    fn trim_proposer_state(&self, _s: &mut SequenceState, _n: usize, _st: u64) -> Result<()> {
        Self::unavailable()
    }
    fn decode_verify(&self, _t: &[u32], _s: &mut SequenceState, _st: u64) -> Result<Vec<u32>> {
        Self::unavailable()
    }
    fn checkpoint_ssm_states(&self, _s: &mut SequenceState) -> Result<()> {
        Self::unavailable()
    }
    fn rollback_ssm_states(&self, _s: &mut SequenceState, _n: usize) -> Result<()> {
        Self::unavailable()
    }
    fn has_proposer(&self) -> bool {
        false
    }
    fn has_self_speculative(&self) -> bool {
        false
    }
    fn decode_draft(&self, _t: u32, _s: &mut SequenceState, _st: u64) -> Result<P> {
        Self::unavailable()
    }
    fn decode_verify_graphed(
        &self,
        _t: &[u32; 2],
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<[u32; 2]> {
        Self::unavailable()
    }
    fn decode_verify_graphed_k3(
        &self,
        _t: &[u32; 3],
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<[u32; 3]> {
        Self::unavailable()
    }
    fn decode_verify_graphed_k4(
        &self,
        _t: &[u32; 4],
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<[u32; 4]> {
        Self::unavailable()
    }
    fn save_hidden_for_mtp(&self, _t: usize, _st: u64) -> Result<()> {
        Self::unavailable()
    }
}
