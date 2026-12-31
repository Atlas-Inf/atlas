// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::KernelHandle;
use std::collections::HashSet;

pub(crate) struct Owner {
    pub(crate) gpu: Box<dyn GpuBackend>,
    pub(crate) config: ModelConfig,
    pub(crate) max_seq: usize,
    pub(crate) max_batch: usize,
    pub(crate) slots: parking_lot::Mutex<Vec<bool>>,
}

pub(crate) struct Runtime<'a> {
    pub(crate) engine: forward::Engine<'a>,
    pub(crate) decode_graphs: graph::DecodeGraphCache,
    pub(crate) allocations: Vec<P>,
    pub(crate) logits: P,
    pub(crate) batch_logits: P,
    pub(crate) argmax_out: P,
    pub(crate) argmax_kernel: KernelHandle,
    pub(crate) argmax_batch_kernel: Option<KernelHandle>,
    pub(crate) fast_nv4: bool,
    pub(crate) mx_lm_head: bool,
    pub(crate) logits_elem_bytes: usize,
    pub(crate) width: usize,
}

self_cell::self_cell! {
    pub(crate) struct ModelCell {
        owner: Owner,
        #[covariant]
        dependent: Runtime,
    }
}

impl Owner {
    fn checkpoint_dir(&self) -> Result<&Path> {
        self.config
            .checkpoint_dir
            .as_deref()
            .context("NemoChonk checkpoint_dir missing")
    }
}

impl<'a> Runtime<'a> {
    fn build(owner: &Owner) -> Result<Runtime<'_>> {
        let gpu = owner.gpu.as_ref();
        let fast_nv4 = gpu.ships_kernel("nano_w4", "nano_quant_nvfp4_lt")
            && gpu.ships_kernel("w4a16_gemv", "w4a16_gemv");
        let width = if owner.config.max_batch_tokens == 0 {
            4096
        } else {
            owner.config.max_batch_tokens.clamp(128, 8192)
        }
        .min(MAX_PROMPT_TILE);
        let blocks = plan(PATTERN)?;
        let schedule = Schedule {
            width,
            tiled: true,
            fp8: false,
            nv4: fast_nv4,
        };
        let root = owner.checkpoint_dir()?;
        tracing::info!(
            fast_nv4,
            width,
            max_batch = owner.max_batch,
            max_seq = owner.max_seq,
            "NemoChonk native weight load started"
        );
        let w = weights::Weights::load(gpu, root, &blocks, fast_nv4, false, false, &schedule)?;
        let draft = false;
        let engine = forward::Engine::new(
            gpu,
            w,
            blocks,
            root,
            owner.max_seq as u32,
            false,
            draft,
            [width, owner.max_batch],
        )?;
        let mx_lm_head = engine.w.mx.contains_key("output.weight");
        let logits_elem_bytes = if mx_lm_head { 2 } else { 4 };
        let logits = gpu.alloc(VOCAB as usize * logits_elem_bytes)?;
        let batch_logits = gpu.alloc(owner.max_batch * VOCAB as usize * logits_elem_bytes)?;
        let argmax_out = gpu.alloc((owner.max_batch + 1) * 4)?;
        let argmax_kernel = gpu.kernel(
            "argmax",
            if mx_lm_head {
                "argmax_bf16"
            } else {
                "argmax_fp32"
            },
        )?;
        let argmax_batch_kernel = if mx_lm_head {
            gpu.kernel("argmax", "argmax_bf16_batch").ok()
        } else {
            None
        };
        let decode_graphs = graph::DecodeGraphCache::new(fast_nv4, gpu.debug_sync_kernels());
        let mut seen = HashSet::new();
        let mut allocations = Vec::new();
        for ptr in engine
            .device_ptrs()
            .into_iter()
            .chain([logits, batch_logits, argmax_out])
        {
            if !ptr.is_null() && seen.insert(ptr) {
                allocations.push(ptr);
            }
        }
        tracing::info!(
            allocations = allocations.len(),
            fast_nv4,
            mx_lm_head,
            cuda_graph = decode_graphs.is_enabled(),
            "NemoChonk native weight load finished"
        );
        Ok(Runtime {
            engine,
            decode_graphs,
            allocations,
            logits,
            batch_logits,
            argmax_out,
            argmax_kernel,
            argmax_batch_kernel,
            fast_nv4,
            mx_lm_head,
            logits_elem_bytes,
            width,
        })
    }
}

impl NemoChonkModel {
    pub(crate) fn new(
        config: ModelConfig,
        gpu: Box<dyn GpuBackend>,
        max_seq: usize,
        max_batch: usize,
        _use_speculative: bool,
    ) -> Result<Self> {
        ensure!(
            config.model_type == "nemochonk_nano"
                && config.hidden_size == 3072
                && config.vocab_size == VOCAB as usize
                && config.num_hidden_layers == 40
                && max_seq > 1
                && max_batch > 0
                && max_batch <= 64
                && config.tp_world_size == 1
                && config.ep_world_size == 1
                && config.vision.is_none(),
            "unsupported NemoChonk serve topology"
        );
        ensure!(
            max_seq <= config.max_position_embeddings,
            "NemoChonk context exceeds checkpoint maximum"
        );
        let owner = Owner {
            gpu,
            config,
            max_seq,
            max_batch,
            slots: parking_lot::Mutex::new(vec![false; max_batch]),
        };
        let cell = ModelCell::try_new(owner, Runtime::build)?;
        Ok(Self {
            cell: parking_lot::Mutex::new(Some(cell)),
        })
    }

    pub(crate) fn with_runtime<R>(
        &self,
        f: impl FnOnce(&Owner, &mut Runtime<'_>) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.cell.lock();
        let cell = guard.as_mut().context("NemoChonk model torn down")?;
        cell.with_dependent_mut(f)
    }

    fn upload_tokens(gpu: &dyn GpuBackend, ids: &[u32], dst: P) -> Result<()> {
        let bytes: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        gpu.copy_h2d(&bytes, dst)
    }

    fn upload_positions(gpu: &dyn GpuBackend, pos: usize, rows: usize, dst: P) -> Result<()> {
        if rows > forward::MQA_WINDOW {
            let bytes: Vec<u8> = (pos..pos + rows)
                .step_by(forward::MQA_WINDOW)
                .flat_map(|p| (p as u32).to_le_bytes())
                .collect();
            gpu.copy_h2d(&bytes, dst)
        } else {
            gpu.copy_h2d(&(pos as u32).to_le_bytes(), dst)
        }
    }

    pub(crate) fn forward_chunk(
        &self,
        tokens: &[u32],
        seq: &mut crate::traits::SequenceState,
        emit_logits: bool,
    ) -> Result<P> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&x| x < VOCAB),
            "invalid NemoChonk token chunk"
        );
        let rows = tokens.len();
        let pos = seq.seq_len;
        let slot = seq.slot_idx;
        self.with_runtime(|owner, r| {
            ensure!(slot < owner.max_batch, "NemoChonk slot out of range");
            ensure!(
                pos.checked_add(rows).is_some_and(|n| n <= owner.max_seq),
                "NemoChonk context exhausted"
            );
            let gpu = owner.gpu.as_ref();
            let stream = gpu.default_stream();
            r.engine
                .active_slot
                .store(slot, std::sync::atomic::Ordering::Relaxed);
            let mut offset = 0usize;
            let mut last_step = 0usize;
            while offset < tokens.len() {
                let left = tokens.len() - offset;
                let step = batch::subtile_step(left, r.width);
                ensure!(
                    (1..=r.width).contains(&step),
                    "invalid NemoChonk token sub-chunk"
                );
                Self::upload_tokens(gpu, &tokens[offset..offset + step], r.engine.token())?;
                Self::upload_positions(gpu, pos + offset, step, r.engine.pos())?;
                r.engine.visible = (pos + offset + step) as u32;
                let indexed = pos + offset + step > 2048;
                let is_last = offset + step == tokens.len();
                r.engine.skip_last_ffn = !(emit_logits && is_last) && step > 64;
                r.engine.skip_e3_fuse = true;
                let result = r.engine.trunk(step as u32, indexed);
                r.engine.skip_last_ffn = false;
                r.engine.skip_e3_fuse = false;
                result?;
                offset += step;
                last_step = step;
            }
            if emit_logits {
                let hidden = r.engine.slot(2).offset((last_step - 1) * 6144);
                r.emit_logits(hidden, 1, r.logits)?;
                gpu.synchronize(stream)?;
                Ok(r.logits)
            } else {
                gpu.synchronize(stream)?;
                Ok(P::NULL)
            }
        })
    }
}
