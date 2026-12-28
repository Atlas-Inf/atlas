// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 4: forward through every transformer layer (decode-path on
//! single-token chunks, prefill-path otherwise) plus DFlash capture
//! and per-layer profiling/diagnostics.

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::super::types::TransformerModel;
use crate::layer::{AttnMetadataDev, ForwardContext};
use crate::traits::SequenceState;

mod profile_tail;

impl TransformerModel {
    pub(super) fn prefill_b_forward_layers(
        &self,
        seq: &mut SequenceState,
        tokens: &[u32],
        kv_cache: &mut PagedKvCache,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        proc_count: usize,
        effective_seq_len_start: usize,
        kv_write_start: usize,
        marconi_skip: bool,
        meta_base: DevicePtr,
        slot_offset: usize,
        pos_stream_bytes: usize,
        use_mrope: bool,
        needs_paged: bool,
        midcap: Option<&super::midchunk_capture::MidCapturePlan>,
        mut passengers: Option<(
            &mut crate::model::glm_fused_chunk::Passengers<'_, '_>,
            &crate::model::glm_fused_chunk::PassengerRun,
        )>,
        stream: u64,
        // The first layer to run: past 0 for a pass that paused
        // (`pass_slice`), whose earlier layers and capture ran already.
        first_layer: usize,
    ) -> Result<Option<super::pass_slice::Stopped>> {
        let h = self.config.hidden_size;
        // BF16 residual is the shipping config (2 bytes/element).
        let elem_bytes = 2usize;
        let hidden = self.buffers.hidden_states();
        let residual = self.buffers.residual();

        let (block_table_dev, seq_len_dev) = if needs_paged {
            let page_meta = seq.chunked_prefill_meta.as_ref().unwrap();
            (page_meta.block_table, page_meta.seq_len)
        } else {
            (DevicePtr::NULL, DevicePtr::NULL)
        };

        let (positions_h_dev, positions_w_dev) = if use_mrope {
            (
                meta_base.offset(pos_stream_bytes),
                meta_base.offset(pos_stream_bytes * 2),
            )
        } else {
            (meta_base, meta_base)
        };

        // Request-scoped LoRA routing (chunked prefill) — dedicated arena buffer
        // holding `proc_count` uniform slots (see prefill_a.rs). Covers both the
        // paged-prefill layer path and the warm-prefix `use_decode_path` fork
        // (proc_count==1): the single-seq decode apply reads slot[0], correct
        // for the uniform buffer. `DevicePtr(0)` (no pool) → installed-pair path.
        let seq_slot = self.upload_seq_slot_uniform(
            seq.adapter_slot,
            proc_count,
            self.buffers.lora_seq_slot(),
            stream,
        )?;
        // Riding verify owners: positions and slots cover every row.
        let (positions_dev, positions_h_dev, positions_w_dev, slot_dev) = match &passengers {
            Some((_, run)) => (
                run.positions[0],
                run.positions[1],
                run.positions[2],
                run.slots,
            ),
            None => (
                meta_base,
                positions_h_dev,
                positions_w_dev,
                meta_base.offset(slot_offset),
            ),
        };
        let attn_metadata = AttnMetadataDev {
            positions: positions_dev,
            positions_h: positions_h_dev,
            positions_w: positions_w_dev,
            slot: slot_dev,
            seq_len: seq_len_dev,
            block_table: block_table_dev,
            max_blocks_per_seq: seq.block_table.len() as u32,
            num_seqs: 1,
            seq_slot,
            moe_row_adapter: spark_runtime::gpu::DevicePtr::NULL,
        };

        // Consume the one-shot ATLAS_PROFILE_FIRST flag (additive).
        let profile_now = self.profile
            || self
                .profile_first_pending
                .swap(false, std::sync::atomic::Ordering::Relaxed);

        // Mid-chunk tail capture (opt-in): fresh per-pass SSM-layer ordinal
        // counter; each SSM layer's prefill increments it once, in model order,
        // to index the plan's per-layer snapshot destinations.
        let midcap_counter = std::sync::atomic::AtomicUsize::new(0);
        let midchunk_capture = midcap.map(|p| crate::layer::MidchunkCapture {
            cap_local: p.cap_local,
            h_dsts: &p.h_dsts,
            conv_dsts: &p.conv_dsts,
            h_bytes: p.h_bytes,
            conv_bytes: p.conv_bytes,
            ssm_layer_counter: &midcap_counter,
            cap_local_early: p.cap_local_early,
            h_dsts_early: &p.h_dsts_early,
            conv_dsts_early: &p.conv_dsts_early,
            extra: &p.extra,
        });

        // The chunk's ids were staged from `chunk_start` (host and device
        // alike); a pass that computes only the chunk's uncached tail (a
        // Marconi restore, the exact-hit last row) starts `skip` rows in.
        // Before this, such a pass hashed its PLE n-grams from the CHUNK's
        // first tokens.
        let skip = effective_seq_len_start
            .saturating_sub(chunk_start)
            .min(chunk_len);
        // ATLAS_QWEN4EXP_PREFILL_HOST_IDS (`embed_chunk::take_staged_ids`).
        let host_ids = super::embed_chunk::take_staged_ids()
            .map(|ids| ids.get(skip..).unwrap_or_default().to_vec())
            .filter(|ids| ids.len() >= proc_count);
        let ctx = ForwardContext {
            ssm_batch: None,
            buffers: &self.buffers,
            gpu: self.gpu.as_ref(),
            config: &self.config,
            dispatch: &self.dispatch,
            derived: &self.derived,
            levers: &self.levers,
            stats: &self.stats,
            attn_metadata: Some(attn_metadata),
            profile: profile_now,
            comm: self.comm_ref(),
            graph_capture: false,
            // Marconi warm hit: GDN layers replay from a restored SSM state
            // and must use the bit-faithful WY4 recurrence (see layer.rs).
            // ATLAS_QWEN4EXP_PREFILL_ROWINV keeps the chunked scan: a restore
            // sits on its 64-token grid, so the replay is the cold pass's.
            // R11 fix 6: under the prefill grid a warm replay pass IS a cold
            // pass (same start, same length), so the cold run's FLA kernel is
            // the bit-faithful one; forcing the exact-replay kernel there
            // (register-resident, or WY4 if that is off) made warm != cold.
            gdn_exact_replay: marconi_skip
                && !crate::layers::ops::qwen4exp_rowinv::on()
                && !self.grid_replay_is_cold(),
            // Hash-MoE: this chunk's token IDs (uploaded in prefill_b_embed_chunk
            // to the stable buffer, in chunk order matching the MoE loop).
            token_ids: Some(self.buffers.token_ids().offset(skip * 4)),
            host_token_ids: host_ids.as_deref(),
            // #30: request slot pairs (None unless routing to a non-active slot).
            routed_lora_layers: self.routed_slot_layers(seq.adapter_slot),
            midchunk_capture,
            moe_lora_route: self.moe_lora_route(seq.adapter_slot),
        };

        // When proc_count == 1 (warm prefix cache hit), use the decode layer path
        // instead of the prefill path. Decode uses GEMV kernels optimized for M=1
        // and the decode MoE path, which is ~7x faster per layer than the prefill
        // GEMM path for a single token (0.7ms/layer vs 5ms/layer).
        // ATLAS_QWEN4EXP_PREFILL_ROWINV: one row is a prefill pass like any other.
        let rowinv = crate::layers::ops::qwen4exp_rowinv::on();
        let use_decode_path = proc_count == 1 && effective_seq_len_start > 0 && !rowinv;
        let _rowinv = (!use_decode_path)
            .then(|| {
                crate::layers::ops::qwen4exp_rowinv::check_pass_start(effective_seq_len_start);
                crate::layers::ops::qwen4exp_rowinv::enter(
                    self.gpu.as_ref(),
                    self.buffers.sizes().hc_lowrank_scratch,
                    self.config.hc_mult * self.config.hidden_size,
                    self.config.hc_lowrank,
                    host_ids
                        .as_deref()
                        .is_some_and(|ids| !self.tokens_have_vision_pad(&ids[..proc_count])),
                )
            })
            .flatten();
        // Marconi warm hit: this pass replays SSM state over [snap_tok,
        // matched) — positions whose K/V already live in shared prefix-cache
        // blocks. Pass the per-chunk count of those replay tokens as the
        // layer write floor so attention layers do NOT rewrite them with
        // non-bit-exact recomputed values (drift would poison the shared
        // blocks and ratchet across turns). `seq.cached_prefix_tokens` is
        // the radix-tree match point; tokens at or past it are new and are
        // written normally.
        let layer_kv_write_start = super::pc_policy::replay_floor(
            marconi_skip,
            seq.cached_prefix_tokens,
            kv_write_start,
            effective_seq_len_start,
            proc_count,
        );
        let prefill_t0 = if profile_now {
            self.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut layer_times: Vec<u128> = Vec::new();
        // `ATLAS_GLM_PC_WRITE_FLOOR`: a recompute-all prefix hit keeps the
        // matched blocks too. The DFlash capture below takes the base value.
        let layer_write_floor = self.pc_write_floor(
            layer_kv_write_start,
            seq.cached_prefix_tokens,
            effective_seq_len_start,
            proc_count,
        );
        // HOST-TIME instrumentation (ATLAS_PREFILL_HOST_TIMING=1). Distinct
        // from `profile_now`: that path synchronizes per layer, which
        // serialises host and device and hides the host-side cost this is
        // meant to expose. Here NOTHING synchronizes — these are pure host
        // wall-clock spans, to be compared against the GPU-busy time an nsys
        // trace reports for the same request.
        let host_timing = std::env::var("ATLAS_PREFILL_HOST_TIMING").as_deref() == Ok("1");
        // Queue-pacing experiment (ATLAS_PREFILL_SYNC_EVERY=N, 0/absent = off).
        // Without it the CPU enqueues every layer's kernels back-to-back and
        // drains once; on WDDM the flood can cost more than periodically
        // keeping the submission queue shallow. `--profile` syncs every layer
        // and measured ~1.4s faster on the 50-token prefill — this knob lets
        // us recover that without the per-layer profiling overhead.
        let sync_every: usize = std::env::var("ATLAS_PREFILL_SYNC_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        // ATLAS_LAYER_H_PREFILL: per-layer hidden sums for the last row of the
        // chunk and over all rows, after each layer, eager path only.
        let probe_hp = std::env::var("ATLAS_LAYER_H_PREFILL").as_deref() == Ok("1");
        let t_loop = host_timing.then(std::time::Instant::now);
        let mut t_in_prefill = std::time::Duration::ZERO;
        let mut t_dflash = std::time::Duration::ZERO;
        // Sequence-parallel chunk: each rank runs the row-local work over half
        // the rows (`layers::glm_sp`); the last layer leaves this rank's rows
        // of the contracted `hidden`, gathered below.
        let sp_excluded =
            passengers.is_some() || use_decode_path || midcap.is_some_and(|p| !p.ckpt);
        // ATLAS_GLM_PREFILL_PIPE2: a plain cold pass as two pipelined halves.
        let plain = !sp_excluded
            && !marconi_skip
            && kv_write_start == 0
            && layer_write_floor == 0
            && !profile_now
            && !host_timing
            && sync_every == 0;
        // A pass may stop between layers on what both ranks know alike.
        let pausable = self.pass_slices()
            && passengers.is_none()
            && midcap.is_none()
            && proc_count >= super::pass_slice::MIN_ROWS;
        if first_layer == 0
            && let Some(rows) = self.glm_pipe2_rows(proc_count, plain, &ctx)
        {
            self.glm_prefill_pipe2(
                seq,
                kv_cache,
                rows,
                effective_seq_len_start,
                proc_count,
                &ctx,
                stream,
            )?;
            self.capture_native_mtp_prefill(
                seq,
                tokens,
                effective_seq_len_start,
                proc_count,
                hidden,
                stream,
            )?;
            self.try_mtp_prefill_capture(seq, effective_seq_len_start, proc_count, stream)?;
            return Ok(None);
        }
        let mut sp = self.glm_prefill_sp_rows(proc_count, sp_excluded, &ctx);
        let mut sp_scope = sp.map(crate::layers::glm_sp::enter);
        // qwen4_exp (`ATLAS_QWEN4EXP_PREFILL_SP`): the split starts at
        // `first_layer`, after PLE (`model::qwen4exp_prefill_sp`).
        let qsp = sp
            .is_none()
            .then(|| self.qwen4exp_prefill_sp_plan(proc_count, sp_excluded, &ctx))
            .flatten();
        // ATLAS_GLM_DET_TRACE: the embeddings, each layer's highway rows, the result.
        let det = crate::det_trace::on_stream(self.gpu.as_ref(), stream);
        det.tap("emb", hidden, (0, proc_count), h * 2);
        let hc_elem = crate::layers::ops::hc_elem_bytes(&self.config.model_type);
        let hc_row = self.config.hc_mult * h * hc_elem;
        let dump_hyper_rms = std::env::var("ATLAS_DUMP_HYPER_RMS").as_deref() == Ok("1");
        let pending_dflash_cap = hc_elem == 4
            && passengers.is_none()
            && !probe_hp
            && !dump_hyper_rms
            && self
                .gpu
                .ships_kernel("hc_post_stage_inject", "hc_contract_strided_pending");
        for (i, layer) in self.layers.iter().enumerate().skip(first_layer) {
            crate::det_trace::set_layer(i);
            if let Some(p) = qsp.filter(|p| p.active && i == p.first_layer) {
                self.qwen4exp_sp_compact(p.sp, stream)?;
                sp_scope = Some(crate::layers::glm_sp::enter(p.sp));
                sp = Some(p.sp);
            }
            let dflash_needs_no_defer = self.config.dflash_capture_layers.contains(&i)
                && (sp.is_some() || !pending_dflash_cap || self.qwen4_dflash_use_next_pre());
            // A slice's last layer also flushes the deferred mHC
            // post-inject into `hc_streams` before `pass_stash` reads it.
            let _no_defer = (qsp.is_some_and(|p| p.active && i + 1 == p.first_layer)
                || dflash_needs_no_defer
                || (pausable && i + 1 < self.layers.len() && super::pass_slice::will_stop_here()))
            .then(crate::layers::ops::qwen4exp_prefill_seam::NoDefer::new);
            let det_out = sp.map_or((0, proc_count), |sp| (sp.row0, sp.rows));
            let t_pf = host_timing.then(std::time::Instant::now);
            let lt0 = if profile_now {
                self.gpu.synchronize(stream)?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Some((p, run)) = passengers.as_mut() {
                anyhow::ensure!(!use_decode_path, "GLM fused chunk needs the prefill path");
                let mut owners = TransformerModel::glm_passenger_owners(p, run, i);
                layer
                    .prefill_with_glm_passengers(
                        hidden,
                        proc_count,
                        seq.layer_states[i].as_mut(),
                        effective_seq_len_start,
                        &mut owners,
                        kv_cache,
                        &ctx,
                        stream,
                    )
                    .map_err(|e| anyhow::anyhow!("Fused chunk layer {i} failed: {e}"))?;
            } else if use_decode_path {
                layer
                    .decode(
                        hidden,
                        residual,
                        seq.layer_states[i].as_mut(),
                        kv_cache,
                        effective_seq_len_start,
                        &mut seq.block_table,
                        &mut seq.disk_block_ids,
                        &mut seq.disk_last_offloaded_per_layer,
                        &ctx,
                        stream,
                    )
                    .map_err(|e| anyhow::anyhow!("Prefill-as-decode layer {i} failed: {e}"))?;
            } else {
                let _crop = crate::layers::qwen3_attention::last_layer_crop::enter(
                    (cfg!(atlas_hip) || self.config.model_type == "qwen4_exp")
                        && i + 1 == self.layers.len()
                        && proc_count > 1
                        && seq.collect_prompt_logprobs.is_none()
                        && !self.config.dflash_capture_layers.contains(&i)
                        && passengers.is_none()
                        && sp.is_none()
                        && !probe_hp
                        && !profile_now
                        && std::env::var_os("ATLAS_NEMO_DUMP").is_none()
                        && std::env::var_os("ATLAS_DUMP_HYPER_RMS").is_none()
                        && !crate::layers::qwen4exp_mtp::qwen4exp_mtp_prompt::enabled(),
                    is_last_chunk,
                );
                layer
                    .prefill(
                        hidden,
                        residual,
                        proc_count,
                        seq.layer_states[i].as_mut(),
                        kv_cache,
                        effective_seq_len_start,
                        &mut seq.block_table,
                        &mut seq.disk_block_ids,
                        &mut seq.disk_last_offloaded_per_layer,
                        layer_write_floor,
                        &ctx,
                        stream,
                    )
                    .map_err(|e| anyhow::anyhow!("Prefill chunk layer {i} failed: {e}"))?;
            }
            if let Some(t) = t_pf {
                t_in_prefill += t.elapsed();
            }
            // A MoE output seam left to the next layer (`layers::glm_sp_moe_seam`)
            // runs here when something reads this layer's highway first.
            if passengers.is_some()
                || i + 1 == self.layers.len()
                || self.config.dflash_capture_layers.contains(&i)
            {
                crate::layers::glm_sp_moe_seam::flush(&ctx, stream)?;
            }
            det.tap_floats("out", ctx.buffers.hc_streams(), det_out, hc_row, hc_elem);
            if let Some(p) = qsp.filter(|p| p.check) {
                let split = sp.is_some();
                self.qwen4exp_sp_check(p, effective_seq_len_start, Some(i), split, stream);
            }
            let t_df = host_timing.then(std::time::Instant::now);
            // DFlash chunked-prefill capture. `effective_seq_len_start` (==
            // proc_start) is the ABSOLUTE position of this chunk's first
            // computed token; `layer_kv_write_start` is a constant write
            // floor (0 on cold prefills) and would alias every chunk's
            // captures onto the same rows.
            let _gathered = self.glm_sp_capture_gather(sp, i, &ctx, stream)?;
            self.try_dflash_prefill_capture_layer(
                seq,
                i,
                effective_seq_len_start,
                proc_count,
                stream,
            )?;
            drop(_gathered);
            // Riding owners' rows land in their stable hidden-save slots, as
            // after an owner-batched verify.
            if let Some((p, run)) = passengers.as_ref()
                && let Some(regions) = run.save_slots.as_deref()
            {
                let n = p.seqs.len();
                let offs: Vec<usize> = (0..n).map(|o| proc_count + o * p.rows).collect();
                self.try_dflash_capture_batched_at(
                    i,
                    &vec![p.rows; n],
                    &offs,
                    Some(regions),
                    stream,
                )?;
            }
            if let Some(t) = t_df {
                t_dflash += t.elapsed();
            }
            if probe_hp {
                self.gpu.synchronize(stream).ok();
                let hs = self.config.hidden_size;
                let mut hb = vec![0u8; proc_count * hs * 2];
                if self.gpu.copy_d2h(hidden, &mut hb).is_ok() {
                    let mut all = 0f64;
                    let mut last = 0f64;
                    for (e, c) in hb.chunks_exact(2).enumerate() {
                        let v =
                            f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64;
                        if v.is_finite() {
                            all += v.abs();
                            if e / hs == proc_count - 1 {
                                last += v.abs();
                            }
                        }
                    }
                    tracing::warn!("ATLAS_LAYER_HP L{i} last_sabs={last:.6} all_sabs={all:.6}");
                }
            }
            if let Some(lt0) = lt0 {
                self.gpu.synchronize(stream)?;
                layer_times.push(lt0.elapsed().as_micros());
            }
            // Hyper-stream RMS trail (`ATLAS_DUMP_HYPER_RMS=1`): after each
            // layer, RMS over the FP32 mHC highway [proc_count, hc_mult, H]
            // — directly comparable to the reference golden's `layer_rms`
            // (bench/qwen4_exp/forward_ref.py) since both sides keep the
            // highway in f32. Localizes which layer the engine's logit
            // dilution (KL 0.3-1.6 nats/token vs reference) first appears
            // in. Debug-only: syncs + D2H per layer.
            if std::env::var("ATLAS_DUMP_HYPER_RMS").as_deref() == Ok("1")
                && self.config.hc_mult > 0
            {
                let n = proc_count * self.config.hc_mult * self.config.hidden_size;
                anyhow::ensure!(
                    n * 4 <= ctx.buffers.sizes().hc_streams,
                    "ATLAS_DUMP_HYPER_RMS reads an FP32 highway; this one is BF16"
                );
                let mut buf = vec![0u8; n * 4];
                self.gpu
                    .copy_d2h_on_stream(ctx.buffers.hc_streams(), &mut buf, stream)?;
                let vals: &[f32] =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const f32, n) };
                let ssq: f64 = vals.iter().map(|&v| (v as f64) * (v as f64)).sum();
                tracing::info!(
                    "HYPER_RMS layer {i} tokens {proc_count} rms {:.6}",
                    (ssq / n as f64).sqrt()
                );
            }
            if !profile_now && sync_every > 0 && (i + 1) % sync_every == 0 {
                self.gpu.synchronize(stream)?;
            }
            // MLA diagnostic: per-layer hidden norm for Mistral (once per model).
            // Per-model latch (see `ModelStats::dumped`) rather than a static: an
            // operator who sets the flag and then swaps models must still get the
            // dump, instead of it being swallowed by the previous model's shot.
            if profile_now
                && self.config.model_type == "mistral"
                && self.stats.dumped.keyed("mla_chunk_norms")
            {
                self.gpu.synchronize(stream)?;
                let last_offset = (proc_count - 1) * self.config.hidden_size * 4;
                let h_sz = self.config.hidden_size;
                let mut buf = vec![0u16; h_sz];
                // SAFETY: `buf` is `vec![0u16; h_sz]` on the line above, so it
                // owns exactly `h_sz * size_of::<u16>()` initialised bytes and
                // its length equals its capacity. `bytes` is the only live
                // reference to that allocation for its whole lifetime — last
                // used on the `copy_d2h` line below, and `buf` is not read again
                // until after that.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, h_sz * 2)
                };
                if self.gpu.copy_d2h(hidden.offset(last_offset), bytes).is_ok() {
                    let vals: Vec<f32> = buf
                        .iter()
                        .map(|&b| f32::from_bits((b as u32) << 16))
                        .collect();
                    let norm: f32 = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
                    tracing::info!(
                        "LAYER_NORM L{i}/{}: hidden_norm={norm:.4}",
                        self.layers.len()
                    );
                    if i == self.layers.len() - 1 {}
                }
            }
            // Diagnostic: dump hidden state norm after first 4 and last 4 layers
            if profile_now && (i < 4 || i >= self.layers.len() - 4) {
                self.gpu.synchronize(stream)?;
                let (_, norm) = self.readback_bf16(hidden, self.config.hidden_size.min(64))?;
                tracing::info!("L{i} hidden[0] norm={norm:.4}");
            }
            // Per-layer numerical-divergence dump (env-gated, zero overhead when
            // unset). `ATLAS_NEMO_DUMP=<dir>` writes the LAST token's full
            // post-layer residual-stream hidden vector for every layer as
            // headerless little-endian f32: `<dir>/atlas_L{i}.bin`. Overwrites
            // on every call so the final chunk's last token wins (methodology
            // §3 gotcha #5). Compared 1:1 against the HF CPU/GPU oracle.
            if is_last_chunk
                && let Ok(dir) = std::env::var("ATLAS_NEMO_DUMP")
                && !dir.is_empty()
            {
                self.gpu.synchronize(stream)?;
                let last_start = (proc_count - 1) * h;
                let (vals, _) = self.readback_bf16(hidden.offset(last_start * elem_bytes), h)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::create_dir_all(&dir).ok();
                let path = std::path::Path::new(&dir).join(format!("atlas_L{i}.bin"));
                std::fs::write(&path, &bytes).ok();
                if i == self.layers.len() - 1 {
                    tracing::info!(
                        "ATLAS_NEMO_DUMP: wrote {} per-layer hidden \
                         vectors ({h} f32 each) to {dir}",
                        self.layers.len()
                    );
                }
            }
            // Last-chunk diagnostic: log LAST token's hidden norm at every layer.
            if profile_now && is_last_chunk && proc_count > 1 && (chunk_start + chunk_len) > 16384 {
                self.gpu.synchronize(stream)?;
                let last_start = (proc_count - 1) * h;
                let (vals, norm) =
                    self.readback_bf16(hidden.offset(last_start * elem_bytes), h.min(16))?;
                let lt = self.config.layer_type(i);
                tracing::warn!(
                    "DIAG L{i} ({lt:?}) last_tok_norm={norm:.4} first2={:.4?}",
                    &vals[..2.min(vals.len())]
                );
            }
            // The slice's layers are spent: stop here, after this layer's
            // capture, with the rows a decode step may write put aside.
            if pausable && i + 1 < self.layers.len() && super::pass_slice::layer_done() {
                let rows = sp.map_or(proc_count, |sp| sp.rows);
                return Ok(Some(self.pass_stash(
                    i + 1,
                    rows,
                    hc_row,
                    chunk_len,
                    stream,
                )?));
            }
        }
        drop(sp_scope);
        if let Some(sp) = sp {
            sp.all_gather(hidden, self.config.hidden_size, &ctx, stream)?;
            // qwen4_exp: both ranks' highway row 0 as unsplit (the drafter
            // reads it).
            if qsp.is_some() {
                let streams = ctx.buffers.hc_streams();
                crate::layers::glm_sp_uneven::share_row0(sp, streams, hc_row, &ctx, stream)?;
            }
        }
        if let Some(p) = qsp.filter(|p| p.check) {
            self.qwen4exp_sp_check(p, effective_seq_len_start, None, false, stream);
        }
        crate::det_trace::set_layer(self.layers.len());
        det.tap("final", hidden, (0, proc_count), h * 2);
        // ATLAS_QWEN4EXP_MTP_PREFILL: the final highway rows this rank holds
        // (of a split chunk, rank 0's half at row 0), for the drafter.
        // Ported from Enntity/atlas e7d4e1a (AGPL-3.0-only).
        let held = sp.map_or(proc_count, |s| if s.row0 == 0 { s.rows } else { 0 });
        self.note_mtp_prompt_rows(seq, effective_seq_len_start, held, 0);
        self.capture_native_mtp_prefill(
            seq,
            tokens,
            effective_seq_len_start,
            proc_count,
            hidden,
            stream,
        )?;
        self.prefill_b_forward_layers_profile_tail(
            seq,
            effective_seq_len_start,
            proc_count,
            chunk_len,
            use_decode_path,
            t_loop,
            t_in_prefill,
            t_dflash,
            &layer_times,
            prefill_t0,
            stream,
        )?;
        Ok(None)
    }
}
