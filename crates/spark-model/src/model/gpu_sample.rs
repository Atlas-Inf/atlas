// SPDX-License-Identifier: AGPL-3.0-only

//! Model-side state and dispatch for GPU batched BF16 sampling
//! (`kernels/gb10/common/sample_bf16.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use super::types::TransformerModel;
use crate::layers::ops::gpu_sample::{GpuSampleRow, SampleRowDesc, sample_bf16_batch};
use crate::layers::ops::grammar_bitmask_words;

/// Reusable device + host staging for `sample_bf16_batch`.
pub(super) struct GpuSampleState {
    pub(super) sample_kernel: KernelHandle,
    pub(super) head_unpack_kernel: KernelHandle,
    descs_dev: DevicePtr,
    descs_cap_bytes: usize,
    out_dev: DevicePtr,
    out_cap_bytes: usize,
    bitmasks_dev: DevicePtr,
    bitmasks_cap_bytes: usize,
    desc_scratch: Vec<SampleRowDesc>,
    desc_bytes: Vec<u8>,
    mask_bytes: Vec<u8>,
    out_bytes: Vec<u8>,
}

impl GpuSampleState {
    pub(super) fn resolve(gpu: &dyn GpuBackend) -> Self {
        let sample_kernel = gpu
            .kernel("sample_bf16", "sample_bf16_batch")
            .unwrap_or(KernelHandle(0));
        let head_unpack_kernel = gpu
            .kernel("sample_bf16", "head_shares_unpack_bf16")
            .unwrap_or(KernelHandle(0));
        Self {
            sample_kernel,
            head_unpack_kernel,
            descs_dev: DevicePtr::NULL,
            descs_cap_bytes: 0,
            out_dev: DevicePtr::NULL,
            out_cap_bytes: 0,
            bitmasks_dev: DevicePtr::NULL,
            bitmasks_cap_bytes: 0,
            desc_scratch: Vec::new(),
            desc_bytes: Vec::new(),
            mask_bytes: Vec::new(),
            out_bytes: Vec::new(),
        }
    }

    pub(super) fn free(&mut self, gpu: &dyn GpuBackend) {
        if !self.descs_dev.is_null() {
            let _ = gpu.free(self.descs_dev);
            self.descs_dev = DevicePtr::NULL;
            self.descs_cap_bytes = 0;
        }
        if !self.out_dev.is_null() {
            let _ = gpu.free(self.out_dev);
            self.out_dev = DevicePtr::NULL;
            self.out_cap_bytes = 0;
        }
        if !self.bitmasks_dev.is_null() {
            let _ = gpu.free(self.bitmasks_dev);
            self.bitmasks_dev = DevicePtr::NULL;
            self.bitmasks_cap_bytes = 0;
        }
    }

    fn ensure_buf(
        gpu: &dyn GpuBackend,
        ptr: &mut DevicePtr,
        cap: &mut usize,
        need: usize,
    ) -> Result<DevicePtr> {
        if *cap >= need && !ptr.is_null() {
            return Ok(*ptr);
        }
        let alloc_bytes = need.next_power_of_two().max(4096);
        let new_ptr = gpu.alloc(alloc_bytes)?;
        if !ptr.is_null() {
            let _ = gpu.free(*ptr);
        }
        *ptr = new_ptr;
        *cap = alloc_bytes;
        Ok(new_ptr)
    }
}

impl TransformerModel {
    /// Handle for `head_shares_unpack_bf16` (0 if absent on target PTX).
    pub(in crate::model) fn head_unpack_kernel(&self) -> KernelHandle {
        self.gpu_sample.lock().head_unpack_kernel
    }

    /// Whether on-GPU batched BF16 sampling is available for this model.
    pub(in crate::model) fn supports_gpu_sample_batch_impl(&self) -> bool {
        !self.use_fp32_logits
            && !self.glm_verify_logits_argmax_only()
            && self.gpu_sample.lock().sample_kernel.0 != 0
    }

    /// Sample `reqs.len()` rows directly from `self.buffers.logits()` on GPU in
    /// one kernel launch, returning the sampled token ID per request.
    pub(in crate::model) fn sample_logits_batch_impl(
        &self,
        reqs: &[GpuSampleRow<'_>],
    ) -> Result<Vec<u32>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.config.vocab_size;
        let row_bytes = vocab * 2;
        let words = grammar_bitmask_words(vocab as u32);
        let mask_row_bytes = words * 4;

        // Materialize any `HeadPick`-marked rows in one contiguous sweep first.
        let mut min_row = usize::MAX;
        let mut max_row = 0usize;
        for r in reqs {
            min_row = min_row.min(r.row_idx);
            max_row = max_row.max(r.row_idx);
        }
        let span_rows = max_row - min_row + 1;
        self.head_whole_for_read(
            self.buffers.logits().offset(min_row * row_bytes),
            span_rows * row_bytes,
        )?;

        let mut st_guard = self.gpu_sample.lock();
        let st = &mut *st_guard;
        let kernel = st.sample_kernel;
        ensure!(
            kernel.0 != 0,
            "sample_logits_batch called without sample_bf16_batch kernel"
        );
        let stream = self.gpu.default_stream();

        // Pack any present grammar bitmasks into one contiguous H2D upload.
        let n_masks = reqs.iter().filter(|r| r.bitmask.is_some()).count();
        let bitmasks_base = if n_masks > 0 {
            let need = n_masks * mask_row_bytes;
            let dev = GpuSampleState::ensure_buf(
                self.gpu.as_ref(),
                &mut st.bitmasks_dev,
                &mut st.bitmasks_cap_bytes,
                need,
            )?;
            st.mask_bytes.clear();
            st.mask_bytes.reserve(need);
            for r in reqs {
                if let Some(m) = r.bitmask {
                    ensure!(
                        m.len() >= words,
                        "gpu_sample: bitmask has {} words, expected {words}",
                        m.len()
                    );
                    for &w in &m[..words] {
                        st.mask_bytes.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            self.gpu.copy_h2d_async(&st.mask_bytes, dev, stream)?;
            dev
        } else {
            DevicePtr::NULL
        };

        // Build and upload `[reqs.len()] SampleRowDesc`.
        st.desc_scratch.clear();
        let mut mask_slot = 0usize;
        for r in reqs {
            let bm_ptr = if r.bitmask.is_some() {
                let p = bitmasks_base.offset(mask_slot * mask_row_bytes).0;
                mask_slot += 1;
                p
            } else {
                0
            };
            st.desc_scratch.push(SampleRowDesc::from_row(r, bm_ptr));
        }
        let desc_bytes_len = reqs.len() * std::mem::size_of::<SampleRowDesc>();
        let descs_dev = GpuSampleState::ensure_buf(
            self.gpu.as_ref(),
            &mut st.descs_dev,
            &mut st.descs_cap_bytes,
            desc_bytes_len,
        )?;
        let mut desc_bytes = std::mem::take(&mut st.desc_bytes);
        SampleRowDesc::encode_slice(&st.desc_scratch, &mut desc_bytes);
        self.gpu.copy_h2d_async(&desc_bytes, descs_dev, stream)?;
        st.desc_bytes = desc_bytes;

        let out_bytes_len = reqs.len() * 4;
        let out_dev = GpuSampleState::ensure_buf(
            self.gpu.as_ref(),
            &mut st.out_dev,
            &mut st.out_cap_bytes,
            out_bytes_len,
        )?;

        sample_bf16_batch(
            self.gpu.as_ref(),
            kernel,
            self.buffers.logits(),
            descs_dev,
            out_dev,
            reqs.len() as u32,
            vocab as u32,
            vocab as u32,
            stream,
        )?;

        st.out_bytes.resize(out_bytes_len, 0);
        self.gpu
            .copy_d2h_async(out_dev, &mut st.out_bytes, stream)?;
        self.gpu.synchronize(stream)?;

        Ok(st
            .out_bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

#[cfg(test)]
#[path = "gpu_sample_test_gpu.rs"]
mod test_gpu;
