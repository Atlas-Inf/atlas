// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

/// Apply the pinned Ling body-diagonal MRoPE to one compact MLA token.
/// `positions`, `positions_h` and `positions_w` each point at one u32 metadata
/// word; the kernel reinterprets H/W as signed i32 to preserve centered
/// coordinates from the reference implementation.
fn rope_ling_mrope(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    k: DevicePtr,
    positions: DevicePtr,
    positions_h: DevicePtr,
    positions_w: DevicePtr,
    rows: u32,
    q_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    inv_freq: DevicePtr,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([q_heads + 1, rows, 1])
        .block([128, 1, 1])
        .arg_ptr(q)
        .arg_ptr(k)
        .arg_ptr(positions)
        .arg_ptr(positions_h)
        .arg_ptr(positions_w)
        .arg_u32(q_heads)
        .arg_u32(head_dim)
        .arg_u32(rotary_dim)
        .arg_ptr(inv_freq)
        .arg_u32(8)
        .arg_u32(12)
        .arg_u32(12)
        .launch(stream)
}

impl LingMlaWeights {
    /// Process a tile of causal queries from one sequence (a prompt tile) or
    /// one query per row (decode, batched decode, verify). Prefix hits
    /// precede the write floor and already occupy their cache slots.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows(
        &self,
        config: LingMlaConfig,
        kernels: LingMlaKernels,
        gpu: &dyn GpuBackend,
        kv_cache: &PagedKvCache,
        layer_idx: usize,
        metadata: AttnMetadataDev,
        input: DevicePtr,
        output: Option<DevicePtr>,
        scratch: LingMlaScratch,
        rows: u32,
        write_floor: u32,
        prompt_offset: Option<u32>,
        stream: u64,
    ) -> Result<()> {
        config.validate()?;
        ensure!(
            (metadata.num_seqs == 1 || metadata.num_seqs == rows)
                && (1..=MLA_PROMPT_TILE_ROWS as u32).contains(&rows)
                && (prompt_offset.is_some() || rows as usize <= MLA_TILE_ROWS)
                && write_floor <= rows,
            "Ling MLA expects one sequence and a valid causal tile"
        );
        ensure!(
            (output.is_none()
                || (!metadata.block_table.is_null()
                    && metadata.max_blocks_per_seq > 0
                    && (prompt_offset.is_some() || !metadata.seq_len.is_null())))
                && (write_floor == rows || !metadata.slot.is_null()),
            "Ling MLA requires live paged KV metadata from the first prompt token"
        );
        ensure!(
            kv_cache.dtype_for_layer(layer_idx) == KvCacheDtype::Bf16
                && kv_cache.config().dims_for_layer(layer_idx) == (1, LATENT_ROW)
                && kv_cache.k_pool_ptr(layer_idx) == kv_cache.v_pool_ptr(layer_idx),
            "Ling MLA needs a BF16 latent cache of one {LATENT_ROW}-wide row per token, got {:?}",
            kv_cache.config().dims_for_layer(layer_idx)
        );
        ensure!(
            !self.rope_inv_freq.is_null(),
            "Ling MLA RoPE frequency table is missing"
        );

        let heads = config.num_heads as u32;
        let nope = config.qk_nope_head_dim as u32;
        let rope = config.qk_rope_head_dim as u32;
        let qk = config.qk_head_dim() as u32;
        let vdim = config.v_head_dim as u32;
        let qdim = config.q_proj_rows() as u32;

        if output.is_some() {
            self.q_proj.forward_pieces(
                gpu,
                input,
                scratch.q_full,
                rows,
                scratch.projection_rows,
                scratch.projection,
                stream,
            )?;
        }
        self.kv_a_proj_with_mqa.forward_pieces(
            gpu,
            input,
            scratch.kv_a,
            rows,
            scratch.projection_rows,
            scratch.projection,
            stream,
        )?;
        let rank_bytes = config.kv_lora_rank * 2;
        let rope_bytes = config.qk_rope_head_dim * 2;
        let latent = if rows == 1 {
            scratch.kv_a
        } else {
            // kv_a interleaves the latent and RoPE channels in each row.
            gpu.copy_d2d_2d_async(
                scratch.kv_a,
                rank_bytes + rope_bytes,
                scratch.q_rope,
                rank_bytes,
                rank_bytes,
                rows as usize,
                stream,
            )?;
            scratch.q_rope
        };
        ops::rms_norm(
            gpu,
            kernels.rms_norm,
            latent,
            &self.kv_a_layernorm,
            scratch.kv_norm,
            rows,
            config.kv_lora_rank as u32,
            config.rms_eps,
            stream,
        )?;

        // Extract q RoPE channels, rotate q and the shared k RoPE row together,
        // then write q's rotated channels back into q_full.
        if output.is_some() {
            ops::mla_q_rope_extract_batched(
                gpu,
                kernels.q_rope_extract,
                scratch.q_full,
                scratch.q_rope,
                rows,
                heads,
                qk,
                nope,
                rope,
                qdim,
                stream,
            )?;
        }
        gpu.copy_d2d_2d_async(
            scratch.kv_a.offset(rank_bytes),
            rank_bytes + rope_bytes,
            scratch.k_rope,
            rope_bytes,
            rope_bytes,
            rows as usize,
            stream,
        )?;
        rope_ling_mrope(
            gpu,
            kernels.ling_mrope,
            scratch.q_rope,
            scratch.k_rope,
            metadata.positions,
            metadata.positions_h,
            metadata.positions_w,
            rows,
            if output.is_some() { heads } else { 0 },
            rope,
            rope,
            self.rope_inv_freq,
            stream,
        )?;
        if output.is_some() {
            ops::mla_q_rope_writeback_batched(
                gpu,
                kernels.q_rope_writeback,
                scratch.q_rope,
                scratch.q_full,
                rows,
                heads,
                qk,
                nope,
                rope,
                qdim,
                stream,
            )?;
        }

        let pool = kv_cache.k_pool_ptr(layer_idx);
        if write_floor < rows {
            let skip = write_floor as usize;
            KernelLaunch::new(gpu, kernels.cache_write)
                .grid([rows - write_floor, 1, 1])
                .block([128, 1, 1])
                .arg_ptr(scratch.kv_norm.offset(skip * rank_bytes))
                .arg_ptr(scratch.k_rope.offset(skip * rope_bytes))
                .arg_ptr(pool)
                .arg_ptr(metadata.slot.offset(skip * 8))
                .launch(stream)?;
        }
        let Some(output) = output else {
            return Ok(());
        };
        let scale = 1.0 / (qk as f32).sqrt();
        let block_size = kv_cache.block_size() as u32;
        if let Some(offset) = prompt_offset {
            self.prompt_attention(
                kernels,
                gpu,
                pool,
                metadata.block_table,
                block_size,
                scratch,
                rows,
                offset,
                scale,
                stream,
            )?;
        } else {
            self.absorbed_decode(
                kernels, gpu, pool, metadata, block_size, scratch, rows, scale, stream,
            )?;
        }
        self.g_proj.forward_pieces(
            gpu,
            input,
            scratch.gate,
            rows,
            scratch.projection_rows,
            scratch.projection,
            stream,
        )?;
        ops::sigmoid_gate_mul_head_broadcast(
            gpu,
            kernels.sigmoid_gate,
            scratch.attn_compact,
            scratch.gate,
            scratch.attn_gated,
            heads,
            vdim,
            rows,
            stream,
        )?;
        self.dense.forward_pieces(
            gpu,
            scratch.attn_gated,
            output,
            rows,
            scratch.projection_rows,
            scratch.projection,
            stream,
        )
    }

    /// One query per row against its own sequence: absorb the query into
    /// latent space, attend the latent cache, project the result to values.
    /// Every launch keeps a row's arithmetic independent of the others.
    #[allow(clippy::too_many_arguments)]
    fn absorbed_decode(
        &self,
        kernels: LingMlaKernels,
        gpu: &dyn GpuBackend,
        pool: DevicePtr,
        metadata: AttnMetadataDev,
        block_size: u32,
        scratch: LingMlaScratch,
        rows: u32,
        scale: f32,
        stream: u64,
    ) -> Result<()> {
        let l = scratch.latent;
        match &self.absorb_nvfp4 {
            Some((key, _)) => KernelLaunch::new(gpu, kernels.q_absorb_nvfp4)
                .grid([32 * 512 / 128, rows.div_ceil(8), 1])
                .block([128, 1, 1])
                .arg_ptr(scratch.q_full)
                .arg_ptr(key.weight)
                .arg_ptr(key.weight_scale)
                .arg_f32(key.weight_scale_2),
            None => KernelLaunch::new(gpu, kernels.q_absorb)
                .grid([32 * 512 / 64, rows.div_ceil(8), 1])
                .block([256, 1, 1])
                .arg_ptr(scratch.q_full)
                .arg_ptr(self.kb_t),
        }
        .arg_ptr(l.q_abs)
        .arg_u32(rows)
        .launch(stream)?;
        let stride = if metadata.num_seqs == 1 {
            0
        } else {
            metadata.max_blocks_per_seq
        };
        for first in (0..rows).step_by(DECODE_ROWS) {
            let n = (rows - first).min(DECODE_ROWS as u32);
            let at = first as usize;
            let seq_len = metadata.seq_len.offset(at * 4);
            KernelLaunch::new(gpu, kernels.decode)
                .grid([DECODE_SPLITS as u32, n, 1])
                .block([256, 1, 1])
                .shared_mem(DECODE_SMEM)
                .arg_ptr(l.q_abs.offset(at * 32 * LATENT_ROW * 2))
                .arg_ptr(pool)
                .arg_ptr(metadata.block_table.offset(at * stride as usize * 4))
                .arg_ptr(seq_len)
                .arg_u32(stride)
                .arg_u32(block_size)
                .arg_f32(scale)
                .arg_ptr(l.part_o)
                .arg_ptr(l.part_ml)
                .launch(stream)?;
            KernelLaunch::new(gpu, kernels.decode_merge)
                .grid([32, n, 1])
                .block([128, 1, 1])
                .arg_ptr(l.part_o)
                .arg_ptr(l.part_ml)
                .arg_ptr(seq_len)
                .arg_ptr(l.latent_out.offset(at * 32 * 512 * 2))
                .launch(stream)?;
        }
        let launch = |kernel| {
            KernelLaunch::new(gpu, kernel)
                .grid([32 * 128 / 16, rows.div_ceil(8), 1])
                .block([256, 1, 1])
                .arg_ptr(l.latent_out)
        };
        match &self.absorb_nvfp4 {
            Some((_, value)) => launch(kernels.v_up_nvfp4)
                .arg_ptr(value.weight)
                .arg_ptr(value.weight_scale)
                .arg_f32(value.weight_scale_2),
            None => launch(kernels.v_up).arg_ptr(self.kv_b_bf16),
        }
        .arg_ptr(scratch.attn_compact)
        .arg_u32(rows)
        .launch(stream)
    }

    /// A prompt tile at `offset` attends keys [0, offset + rows). Keys are
    /// rebuilt from the latent cache through kv_b_proj, PROMPT_KEY_TILE at a
    /// time; the last tile starts at or before the prompt tile and so holds
    /// every row's own key. Each earlier tile is entirely visible to every row.
    /// Writes the [rows][heads][128] output into `attn_compact`.
    #[allow(clippy::too_many_arguments)]
    fn prompt_attention(
        &self,
        kernels: LingMlaKernels,
        gpu: &dyn GpuBackend,
        pool: DevicePtr,
        block_table: DevicePtr,
        block_size: u32,
        scratch: LingMlaScratch,
        rows: u32,
        offset: u32,
        scale: f32,
        stream: u64,
    ) -> Result<()> {
        let l = scratch.latent;
        let total = offset as usize + rows as usize;
        let last = offset as usize / PROMPT_KEY_TILE * PROMPT_KEY_TILE;
        let tiles = last / PROMPT_KEY_TILE + 1;
        for tile in 0..tiles {
            let begin = tile * PROMPT_KEY_TILE;
            let end = if tile + 1 == tiles {
                total
            } else {
                begin + PROMPT_KEY_TILE
            };
            for first in (begin..end).step_by(PROJECTION_ROWS) {
                let n = (end - first).min(PROJECTION_ROWS) as u32;
                KernelLaunch::new(gpu, kernels.gather)
                    .grid([n, 1, 1])
                    .block([64, 1, 1])
                    .arg_ptr(pool)
                    .arg_ptr(block_table)
                    .arg_u32(block_size)
                    .arg_u32(first as u32)
                    .arg_ptr(l.gather_latent)
                    .arg_ptr(l.gather_rope)
                    .launch(stream)?;
                self.kv_b_proj.forward(
                    gpu,
                    l.gather_latent,
                    l.expand_kv_b,
                    n,
                    scratch.projection,
                    stream,
                )?;
                KernelLaunch::new(gpu, kernels.expand)
                    .grid([n, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(l.expand_kv_b)
                    .arg_ptr(l.gather_rope)
                    .arg_ptr(l.k_rows)
                    .arg_ptr(l.v_rows)
                    .arg_u32((first - begin) as u32)
                    .launch(stream)?;
            }
            let single = tiles == 1;
            let kernel = if single {
                kernels.prefill_attention
            } else {
                kernels.prefill_partial
            };
            let launch = KernelLaunch::new(gpu, kernel)
                .grid([32, rows.div_ceil(128), 1])
                .block([256, 1, 1])
                .arg_ptr(scratch.q_full)
                .arg_ptr(l.k_rows)
                .arg_ptr(l.v_rows);
            let launch = if single {
                launch.arg_ptr(scratch.attn_compact)
            } else {
                launch.arg_ptr(l.tile_o).arg_ptr(l.tile_ml)
            };
            launch
                .arg_u32(rows)
                .arg_u32((end - begin) as u32)
                .arg_u32(offset - begin as u32)
                .arg_f32(scale)
                .launch(stream)?;
            if single {
                return Ok(());
            }
            KernelLaunch::new(gpu, kernels.tile_merge)
                .grid([32, rows, 1])
                .block([64, 1, 1])
                .arg_ptr(l.tile_o)
                .arg_ptr(l.tile_ml)
                .arg_ptr(l.acc_o)
                .arg_ptr(l.acc_ml)
                .arg_ptr(scratch.attn_compact)
                .arg_u32(u32::from(tile == 0))
                .arg_u32(u32::from(tile + 1 == tiles))
                .launch(stream)?;
        }
        Ok(())
    }
}
