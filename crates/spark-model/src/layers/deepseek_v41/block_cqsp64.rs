// SPDX-License-Identifier: AGPL-3.0-only

//! Encoder-only (L0..L19) Token-Owner CQSP-64 attention sublayer.
//!
//! Eliminates `sc.normed`, `q_low`, `table`, and `o_low` AlltoAll collectives
//! on L0..L19, running 64-head HalfRegQ FlashAttention over 528B MXFP8 window
//! keys + 288B FP4 compressed keys strictly on each rank's owned `M/4` rows.

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::{Block, Candidates};
use super::cache_recipe::{WINDOW, visible_groups};
use super::cqsp64::{
    CQ_FP4_KV_BYTES, CQ_GROUP_HEADS, CQ_GROUPS, CQ_HEADS, CQ_PAIR_BYTES, CQ_WIN_BYTES,
    Cqsp64AttnArgs, Cqsp64Kernels,
};
use super::gemm::{GEMM_ROWS, Input};
use super::index::{self, INDEX_DIM, Queries};
use super::moe;
use super::ops::{self, HEAD_DIM, Turn};
use super::owned::{self, Owned};
use super::parts::PARTS;
use super::profile;
use super::state::SeqState;
use crate::layers::ops::{MxAct, mx_lt_inner_pad, mx_lt_scale_bytes};

const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

impl Block {
    /// Whether this encoder block can run Token-Owner CQSP-64 attention on `own`.
    pub(super) fn can_enc_cqsp64(&self, rows: usize, own: Option<Owned>) -> bool {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let (Some(o), Some(g)) = (own, self.gemm.as_ref()) else {
            return false;
        };
        if k.cqsp64.is_none()
            || (self.weights.indexer.is_some() && k.index.prefill.is_none())
            || !self.weights.attn.enc_cqsp64
            || self.shared.held.count != 1
            || self.candidates != Candidates::None
            || !(self.ratio == 0 || self.ratio == 2)
            || s.heads != CQ_HEADS
            || s.o_groups != CQ_GROUPS
            || s.rope != 64
            || o.each * self.shared.held.total != rows
            || o.count < GEMM_ROWS
            || rows > sc.rows
            || g.wq_b_whole.is_none()
            || !g.wo_a.iter().all(Option::is_some)
            || !g.wo_b.iter().all(Option::is_some)
        {
            return false;
        }
        let held_heads = self.shared.held.held_heads_range(s.heads, s.o_groups).len();
        let att_bytes = sc.rows * held_heads * HEAD_DIM * 2;
        let q_need = o.count * CQ_HEADS * HEAD_DIM * 2;
        let code_stride = o.count * CQ_GROUP_HEADS * HEAD_DIM;
        let sf_stride = mx_lt_scale_bytes(o.count, CQ_GROUP_HEADS * HEAD_DIM);
        q_need <= sc.q_bytes
            && align256(CQ_GROUPS * code_stride) + CQ_GROUPS * sf_stride <= att_bytes
            && rows * CQ_WIN_BYTES <= (WINDOW + sc.rows) * HEAD_DIM * 2
    }

    /// Full Token-Owner CQSP-64 attention sublayer for encoder layers L0..L19.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_enc_cqsp64(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        state: &mut SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Owned,
        skip_compress: bool,
        pre_quantized: bool,
        run_output_proj: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
        );
        let cq = k.cqsp64.context("cqsp64 kernels")?;
        let g = self.gemm.as_ref().context("cqsp64 gemm weights")?;
        let wq_b_whole = g.wq_b_whole.as_ref().context("cqsp64 wq_b_whole")?;
        let (at, kept) = (own.first, own.count);

        let began = profile::begin(gpu, stream)?;
        state.restore_window(gpu, k.cache.window_restore, stream)?;
        {
            let act = if pre_quantized {
                sc.gemm.act()
            } else {
                let x = Input::rows(sc.quantized.offset(at * s.hidden * 2), s.hidden);
                sc.gemm.quantize(gpu, x, kept, s.hidden, stream)?
            };
            g.wq_a
                .gemm(act, sc.q_low.offset(at * s.q_rank * 2), kept, stream)?;
            g.wkv
                .gemm(act, sc.key.offset(at * HEAD_DIM * 2), kept, stream)?;
        }
        self.at(position + rows - 1)?;
        let turn = Turn {
            positions: self.at(position + at)?,
            freqs: self.freqs,
            rope: s.rope,
        };
        ops::front_mx(
            gpu,
            k.cache.front,
            sc.q_low.offset(at * s.q_rank * 2),
            w.q_norm,
            sc.q_low_normed.offset(at * s.q_rank * 2),
            sc.key.offset(at * HEAD_DIM * 2),
            w.kv_norm,
            sc.q,
            turn,
            s.q_rank,
            kept,
            s.norm_eps,
            None,
            stream,
        )?;
        cq.pack_win_528(
            gpu,
            sc.q,
            sc.chunk_keys.offset(at * CQ_WIN_BYTES),
            kept,
            stream,
        )?;
        // Boundary-only SWA gather: each rank's CQSP-64 attention only reads
        // `[own.first - 127 .. own.first + own.count)` (its own rows plus left
        // neighbor's tail), and `commit_win_ring` only reads `[rows - 128 ..
        // rows)` (or `[cut - 128 .. rows)` when in-pass `tail_cut` capture is
        // active). Gathering only each rank's last `tail_gather` rows (67.6–84.5
        // KB/rank vs 5.76 MB/rank at 32K) cuts encoder SWA RoCE traffic by
        // 64-85x across all 20 encoder layers with 0-ULP parity.
        let held = self.shared.held;
        let inpass_cut = self.shared.handoff.lock().expect("handoff").inpass_cut;
        let cut_extra = inpass_cut
            .filter(|&c| c >= position + WINDOW && c < position + rows)
            .map_or(0, |c| (position + rows) - c);
        let tail_gather = WINDOW + cut_extra;
        let win_bytes = tail_gather * CQ_WIN_BYTES;
        if comm.is_some()
            && !held.is_whole()
            && held.count == 1
            && own.each >= tail_gather
            && held.total * win_bytes <= sc.q_bytes
        {
            gpu.copy_d2d_async(
                sc.chunk_keys
                    .offset((at + kept - tail_gather) * CQ_WIN_BYTES),
                sc.q.offset(held.first * win_bytes),
                win_bytes,
                stream,
            )?;
            super::parts::gather(
                gpu,
                comm,
                held,
                sc.q,
                sc.gather_recv,
                win_bytes,
                win_bytes,
                stream,
            )?;
            if held.first > 0 {
                gpu.copy_d2d_async(
                    sc.q.offset((held.first - 1) * win_bytes + cut_extra * CQ_WIN_BYTES),
                    sc.chunk_keys.offset((at - WINDOW) * CQ_WIN_BYTES),
                    WINDOW * CQ_WIN_BYTES,
                    stream,
                )?;
            }
            if held.first + 1 < held.total {
                gpu.copy_d2d_async(
                    sc.q.offset((held.total - 1) * win_bytes),
                    sc.chunk_keys.offset((rows - tail_gather) * CQ_WIN_BYTES),
                    win_bytes,
                    stream,
                )?;
            }
        } else {
            owned::gather_rows(
                gpu,
                comm,
                held,
                own,
                sc.chunk_keys,
                sc.gather_recv,
                CQ_WIN_BYTES,
                stream,
            )?;
        }
        state.kept = None;
        profile::end(gpu, stream, "query and window key", began)?;

        let began = profile::begin(gpu, stream)?;
        let (mut comp_fp4, mut table_mine) = (DevicePtr::NULL, DevicePtr::NULL);
        if self.ratio > 0 {
            if !skip_compress && self.weights.compressor.is_some() {
                self.compress_enc_cqsp64(gpu, cq, state, position, rows, comm, own, stream)?;
            }
            (comp_fp4, table_mine) =
                self.index_enc_cqsp64(gpu, cq, row, rows, state, position, own, stream)?;
        }
        profile::end(gpu, stream, "compress and choose", began)?;

        let began = profile::begin(gpu, stream)?;
        sc.gemm.project(
            gpu,
            Input::rows(sc.q_low_normed.offset(at * s.q_rank * 2), s.q_rank),
            wq_b_whole,
            sc.q,
            kept,
            stream,
        )?;
        let group_in = CQ_GROUP_HEADS * HEAD_DIM;
        let code_stride = kept * group_in;
        let sf_stride = mx_lt_scale_bytes(kept, group_in);
        let inner_pad = mx_lt_inner_pad(group_in);
        let codes = sc.attended;
        let sfs = sc.attended.offset(align256(CQ_GROUPS * code_stride));
        let args = Cqsp64AttnArgs {
            q_sp: sc.q,
            win_528: sc.chunk_keys,
            win_ring: state.window,
            sink: w.sink,
            freqs: self.freqs,
            codes_out: codes,
            code_stride,
            sfs_out: sfs,
            sf_stride,
            inner_pad,
            softmax_scale: (HEAD_DIM as f32).sqrt().recip(),
            m_sp: kept,
            chunk_pos: position,
            own_first: at,
            swa_floor: state.swa_floor,
            rope: s.rope,
        };
        if self.ratio == 0 {
            cq.attn_swa(gpu, &args, stream)?;
        } else {
            cq.attn_csa2(gpu, &args, comp_fp4, table_mine, self.ratio, stream)?;
        }
        cq.commit_win_ring(gpu, sc.chunk_keys, state.window, position, rows, stream)?;
        if let Some(cut) = inpass_cut.filter(|&c| c >= position + WINDOW && c <= position + rows)
            && let Some(tail_win) = sc.tail_window(self.index)
        {
            cq.commit_win_ring(
                gpu,
                sc.chunk_keys,
                tail_win,
                position,
                cut - position,
                stream,
            )?;
        }
        profile::end(gpu, stream, "sparse attention", began)?;
        if !run_output_proj {
            return Ok(());
        }

        let began = profile::begin(gpu, stream)?;
        static WO_A_CUBLAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_wo_a_cublas = *WO_A_CUBLAS
            .get_or_init(|| std::env::var("ATLAS_DSV41_WO_A_CUBLAS").as_deref() == Ok("1"));
        let act = if !force_wo_a_cublas
            && s.o_groups == CQ_GROUPS
            && s.o_rank > 0
            && s.o_rank.is_multiple_of(128)
            && group_in == 4096
            && kept >= 256
        {
            let (act_q, act_sf) = sc.gemm.act_ptrs();
            cq.wo_a_grouped(
                gpu,
                codes,
                sfs,
                w.wo_a.w.data,
                w.wo_a.w.scales,
                act_q,
                act_sf,
                0,
                kept,
                code_stride,
                sf_stride,
                s.o_rank,
                stream,
            )?;
            MxAct {
                q: act_q,
                sf: act_sf,
            }
        } else {
            for group in 0..CQ_GROUPS {
                let block = g.wo_a[group].as_ref().context("cqsp64 wo_a group")?;
                let act = MxAct {
                    q: codes.offset(group * code_stride),
                    sf: sfs.offset(group * sf_stride),
                };
                block.gemm(
                    act,
                    sc.o_low.offset(group * kept * s.o_rank * 2),
                    kept,
                    stream,
                )?;
            }
            let low_in = Input {
                x: sc.o_low,
                stride: s.o_rank,
                piece: s.o_rank,
                piece_stride: kept * s.o_rank,
            };
            sc.gemm
                .quantize(gpu, low_in, kept, CQ_GROUPS * s.o_rank, stream)?
        };
        let part_n = s.hidden / PARTS;
        for (part, block) in g.wo_b.iter().flatten().enumerate() {
            let out = sc.attn_out.offset((part * rows + at) * part_n * 2);
            block.gemm(act, out, kept, stream)?;
        }
        profile::end(gpu, stream, "output projections", began)
    }

    #[allow(clippy::too_many_arguments)]
    fn compress_enc_cqsp64(
        &self,
        gpu: &dyn GpuBackend,
        cq: Cqsp64Kernels,
        state: &mut SeqState,
        position: usize,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        own: Owned,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let cw = self
            .weights
            .compressor
            .as_ref()
            .context("cqsp64 compressor")?;
        let ikw = self.weights.indexer.as_ref().and_then(|i| i.key.as_ref());
        let local_ok = self.ratio == 2
            && position.is_multiple_of(2)
            && own.each.is_multiple_of(2)
            && rows.is_multiple_of(2)
            && ikw.is_some();
        if !local_ok {
            let (h, r) = (self.shared.held, sc.gather_recv);
            owned::gather_rows(gpu, comm, h, own, sc.normed, r, s.hidden * 2, stream)?;
            return self.compress(gpu, state, position, rows, stream);
        }
        let ikw = ikw.expect("checked");
        let (pairs_local, pairs_each, first_group, total_groups) =
            (own.count / 2, own.each / 2, position / 2, rows / 2);
        let held = state.compressed.as_mut().context("compressed keys")?;
        held.reserve(gpu, first_group + total_groups, stream)?;
        let normed_mine = sc.normed.offset(own.first * s.hidden * 2);
        self.project_f32(
            gpu,
            normed_mine,
            cw.wkv,
            sc.pool_kv,
            own.count,
            HEAD_DIM,
            s.hidden,
            stream,
        )?;
        let wgate = cw.wgate.context("ratio=2 wgate")?;
        self.project_f32(
            gpu,
            normed_mine,
            wgate,
            sc.pool_score,
            own.count,
            HEAD_DIM,
            s.hidden,
            stream,
        )?;
        super::side::compress_pool_groups(
            gpu,
            k.side.compress_pool,
            sc.pool_kv,
            sc.pool_score,
            sc.pooled,
            pairs_local,
            2,
            HEAD_DIM,
            stream,
        )?;
        let lat_pairs = sc.q;
        self.norm(
            gpu,
            sc.pooled,
            cw.norm,
            lat_pairs,
            pairs_local,
            HEAD_DIM,
            stream,
        )?;
        self.project_f32(
            gpu,
            lat_pairs,
            ikw.wk,
            sc.index_key_f32,
            pairs_local,
            INDEX_DIM,
            HEAD_DIM,
            stream,
        )?;
        moe::round_bf16(
            gpu,
            k.moe.round_bf16,
            sc.index_key_f32,
            sc.index_key,
            pairs_local * INDEX_DIM,
            stream,
        )?;
        let idx_pairs = sc.pooled;
        self.norm(
            gpu,
            sc.index_key,
            ikw.norm,
            idx_pairs,
            pairs_local,
            INDEX_DIM,
            stream,
        )?;
        let pair_own = Owned {
            first: own.first / 2,
            count: pairs_local,
            each: pairs_each,
        };
        cq.pack_comp_356(
            gpu,
            lat_pairs,
            idx_pairs,
            self.freqs,
            sc.attended.offset(pair_own.first * CQ_PAIR_BYTES),
            pairs_local,
            first_group + pair_own.first,
            2,
            s.rope,
            stream,
        )?;
        owned::gather_rows(
            gpu,
            comm,
            self.shared.held,
            pair_own,
            sc.attended,
            sc.gather_recv,
            CQ_PAIR_BYTES,
            stream,
        )?;
        cq.unpack_comp_356(
            gpu,
            sc.attended,
            held.keys_fp4.offset(first_group * CQ_FP4_KV_BYTES),
            held.index_keys_data
                .offset(first_group * super::ops::IK_DATA_BYTES),
            held.index_keys_scales
                .offset(first_group * super::ops::IK_SCALE_BYTES),
            total_groups,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn index_enc_cqsp64(
        &self,
        gpu: &dyn GpuBackend,
        _cq: Cqsp64Kernels,
        row: usize,
        rows: usize,
        state: &mut SeqState,
        position: usize,
        own: Owned,
        stream: u64,
    ) -> Result<(DevicePtr, DevicePtr)> {
        let (s, k) = (&self.shared.shape, &self.shared.kernels);
        let topk = s.index_topk;
        let mut handoff = self.shared.handoff.lock().expect("handoff");
        if handoff.rows.len() < row + rows {
            handoff.rows.resize_with(row + rows, Default::default);
        }
        let table = handoff
            .table(gpu, row + rows, topk, stream)?
            .offset(row * topk * 4);
        if let Some(held) = &state.compressed {
            for hrow in &mut handoff.rows[0..row + rows] {
                hrow.compressed = held.keys_fp4;
                hrow.index_keys_data = held.index_keys_data;
                hrow.index_keys_scales = held.index_keys_scales;
            }
        }
        let batch = &handoff.rows[row..row + rows];
        let (comp_fp4, index_keys_data, index_keys_scales) = (
            batch[rows - 1].compressed,
            batch[rows - 1].index_keys_data,
            batch[rows - 1].index_keys_scales,
        );
        ensure!(
            !comp_fp4.is_null(),
            "layer {}: missing FP4 compressed keys for CQSP-64",
            self.index
        );
        let table_mine = table.offset(own.first * topk * 4);
        let Some(w) = &self.weights.indexer else {
            return Ok((comp_fp4, table_mine));
        };
        ensure!(
            !index_keys_data.is_null() && !index_keys_scales.is_null(),
            "layer {}: no index keys for row {row}",
            self.index
        );
        let scored = (0..rows)
            .find(|&r| visible_groups(position + r, self.ratio) > topk)
            .unwrap_or(rows);
        if own.first < scored {
            let all = Queries {
                count: scored.min(own.first + own.count) - own.first,
                position: position + own.first,
                ratio: self.ratio,
                stride: 0,
            };
            let null = DevicePtr::NULL;
            index::choose_rows(
                gpu,
                k.index.choose,
                null,
                table_mine,
                topk,
                all,
                None,
                stream,
            )?;
        }
        let mine = own.first.max(scored)..(own.first + own.count).max(scored);
        if !mine.is_empty() {
            let ok = self.try_prefill_index(
                gpu,
                w,
                index_keys_data,
                index_keys_scales,
                table,
                0,
                position,
                mine.clone(),
                None,
                None,
                true,
                false,
                1,
                stream,
            )?;
            ensure!(
                ok,
                "layer {}: CQSP-64 expected fused prefill indexer",
                self.index
            );
        }
        Ok((comp_fp4, table_mine))
    }
}
