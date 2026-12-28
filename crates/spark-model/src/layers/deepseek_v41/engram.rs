// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1's Engram, in plain form: before two of the blocks, a token's
//! n-gram hash ids fetch rows of a table, a projection turns the rows into a
//! key per copy of the stream and one value, and the value is added into
//! each copy through a gate that compares the copy with its key (`Engram` in
//! DeepSeek's MIT-licensed reference `inference/engram.py` / `inference/model.py`).
//!
//! For small-batch decode (`1 <= tokens <= 64`), the lossless distributed
//! Engram gate path (`apply_distributed_decode_gate`) splits the `[5*H, 6144]`
//! projection across ranks (TP=3 and TP=4) and gathers only the `[V_local, 48B]`
//! partial inner products `(hh, kk, hk)` — inspired by distributed Engram
//! communication reductions explored across community GB10 engines (including
//! `knapcio/ds41-fast`).
//!
//! The table is 384 million rows of 256 FP8 values, 101 GB a layer. This
//! takes the rows a token reads, as the table stores them and wherever they
//! sit; `engram_table.rs` finds them on disk.
//!
//! The projection is in four parts by its output rows, like every wide one
//! (`parts.rs`), and it reads a token's rows in four parts too: a rank
//! fetches the table rows of a quarter of the hash columns, the ranks gather
//! the values, a rank projects a quarter of the output from all of them, and
//! the ranks gather that.

use std::ops::Range;

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::cache_recipe::bf16_to_f32;
use super::gemm::{GEMM_ROWS, GemmScratch, gemms, operand};
use super::l3::{self, GemvOutMode, L3_WIDE_L1_MAX_M, L3Kernels};
use super::owned::{self, Owned};
use super::parts::{self, Held, PARTS};
use super::shape::{BlockKernels, Shape};
use super::side;
use super::weights::{Parted, Slice, fp8, tensor};
use crate::layers::ops::MxW8a8;

/// Values in one table row.
pub const ENGRAM_DIM: usize = 256;
/// Values of a row under one scale.
pub const ENGRAM_SCALE_GROUP: usize = 32;
/// Tokens one lookup takes by default (2048 rows fits dedicated Engram scratch).
pub const ENGRAM_ROWS: usize = 2048;
/// Larger prefill lookup chunk when reusing dead attention scratch (`sc.q`/`sc.attended`).
pub const ENGRAM_PREFILL_ROWS: usize = 8192;

/// Optional external scratch buffers for [`Engram::apply_owned_with_event`].
#[derive(Clone, Copy)]
pub struct EngramBufs {
    pub values: DevicePtr,
    pub kv: DevicePtr,
    pub gather_recv: DevicePtr,
    pub act_q: DevicePtr,
    pub act_sf: DevicePtr,
}

/// An Engram layer's weights, apart from its table.
pub struct EngramWeights {
    /// `[(copies + 1) * hidden, columns * 256]` in four parts by rows: a key
    /// per copy, then the value. And the same as GEMM operands.
    pub wkv: Parted,
    pub wkv_l1: Parted,
    pub(super) gemm: [Option<MxW8a8>; PARTS],
    /// Full `[rows, k]` FP8 GEMM operand on 3-rank deployments so prefill can
    /// route 24× smaller raw-FP8 table slices to row owners instead of
    /// reduce-scattering 25600-wide BF16 outputs.
    pub(super) gemm_whole: Option<MxW8a8>,
    /// Rows of `wkv`, and its columns.
    pub rows: usize,
    pub(super) k: usize,
    /// `[copies, hidden]` FP32: `q_weight * k_weight`, which the reference
    /// only ever uses as that product.
    pub weight: DevicePtr,
    /// Rows a token reads: one per n-gram size and hash head.
    pub columns: usize,
    /// True when `wkv_l1[held.first]` stores 5 stacked slices of `d_range`
    /// (`[K0..K3, V]`) for the lossless Distributed Engram Gate (`5×` smaller
    /// collective on TP=4 and `10×` less wire traffic vs TP=3 AllReduce).
    pub dist_gate: bool,
}

impl EngramWeights {
    pub fn load(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        layer: usize,
        shape: &Shape,
        held: Held,
        stream: u64,
    ) -> Result<Self> {
        let prefix = format!("layers.{layer}.engram");
        let whole = fp8(store, gpu, &format!("{prefix}.wkv"))?;
        let (rows, k) = (whole.n, whole.k);
        let gate = shape.hc.copies * shape.hidden;
        ensure!(
            rows == gate + shape.hidden
                && rows.is_multiple_of(PARTS)
                && k.is_multiple_of(held.total * ENGRAM_DIM),
            "{prefix}.wkv [{rows}, {k}]"
        );
        let (mut wkv, mut wkv_l1, mut gemm): (Parted, Parted, _) =
            ([None; PARTS], [None; PARTS], [None; PARTS]);
        let mut gemm_whole = None;
        let can_dist_gate = held.count == 1
            && !held.is_whole()
            && l3::enabled()
            && shape.hc.copies == 4
            && shape.hidden.is_multiple_of(32)
            && (shape.hidden / 8) <= 640
            && (shape.hidden / 8).is_multiple_of(32)
            && k.is_multiple_of(64);
        let mut dist_gate = false;
        let build_dist_wkv_l1 = |lk: &L3Kernels, at: usize| -> Result<Slice> {
            let d_range = held.padded_row_range(shape.hidden, 16, at);
            let d_local = d_range.len();
            let rows_local = 5 * d_local;
            let tmp = Slice {
                data: gpu.alloc(rows_local * k)?,
                scales: gpu.alloc(rows_local * (k / 32))?,
            };
            for c in 0..5 {
                let src = whole.rows_from(c * shape.hidden + d_range.start);
                gpu.copy_d2d(src.data, tmp.data.offset(c * d_local * k), d_local * k)?;
                gpu.copy_d2d(
                    src.scales,
                    tmp.scales.offset(c * d_local * (k / 32)),
                    d_local * (k / 32),
                )?;
            }
            let tiled = l3::alloc_l1_fp8(gpu, lk, tmp, rows_local, k, stream)?;
            gpu.synchronize(stream)?;
            gpu.free(tmp.data)?;
            gpu.free(tmp.scales)?;
            Ok(tiled)
        };
        if held.is_three() {
            // 3-rank hybrid Engram:
            //   - decode (`tokens <= 64`): Distributed Engram Gate `wkv_l1`
            //     `[5 * d_local, 6144]` computes local `(hh, kk, hk)` + `V_local`
            //     and gathers only `3472 B/tok` (10× less wire traffic vs BF16 AR).
            //   - prefill (`tokens > 64`): Token-Owner `gemm_whole` `[25600, 6144]`
            //     routes raw FP8 table rows (`264 B/col`, 24× smaller than BF16
            //     `25600`-wide output) to row owners and eliminates BF16 RS.
            let k_local = held.part_even(k);
            let l3_k = if l3::enabled() && rows.is_multiple_of(8) && k_local.is_multiple_of(64) {
                Some(L3Kernels::load(gpu)?)
            } else {
                None
            };
            gpu.synchronize(stream)?;
            if gemms() {
                gemm_whole = Some(operand(gpu, whole.rows_from(0), rows, k, stream)?);
            }
            if can_dist_gate && let Some(lk) = &l3_k {
                let at = held.first;
                wkv_l1[at] = Some(build_dist_wkv_l1(lk, at)?);
                dist_gate = true;
            } else {
                let slice_kernel = gpu.kernel("dsv41_parts", "dsv41_slice_columns")?;
                for at in held.range() {
                    let col_range = held.even_range(k, at);
                    let slice = Slice {
                        data: gpu.alloc(rows * k_local)?,
                        scales: gpu.alloc(rows * k_local / 32)?,
                    };
                    parts::slice_columns(
                        gpu,
                        slice_kernel,
                        whole.w.data,
                        slice.data,
                        rows,
                        k,
                        col_range.start,
                        k_local,
                        stream,
                    )?;
                    parts::slice_columns(
                        gpu,
                        slice_kernel,
                        whole.w.scales,
                        slice.scales,
                        rows,
                        k / 32,
                        col_range.start / 32,
                        k_local / 32,
                        stream,
                    )?;
                    if let Some(lk) = &l3_k {
                        wkv_l1[at] = Some(l3::alloc_l1_fp8(gpu, lk, slice, rows, k_local, stream)?);
                    }
                    if wkv_l1[at].is_some() && gemm_whole.is_some() {
                        gpu.synchronize(stream)?;
                        gpu.free(slice.data)?;
                        gpu.free(slice.scales)?;
                    } else {
                        wkv[at] = Some(slice);
                    }
                }
            }
        } else {
            // 1/2/4-rank row-split for decode (`tokens <= 64`, Distributed Engram
            // Gate on TP=4 cuts the output gather 5×), plus Token-Owner `gemm_whole`
            // on TP=4 (`held.count == 1 && !held.is_whole()`) for prefill.
            let part_rows = rows / PARTS;
            let l3_k = if l3::enabled() && part_rows.is_multiple_of(8) && k.is_multiple_of(64) {
                Some(L3Kernels::load(gpu)?)
            } else {
                None
            };
            gpu.synchronize(stream)?;
            if gemms() && held.count == 1 && !held.is_whole() {
                gemm_whole = Some(operand(gpu, whole.rows_from(0), rows, k, stream)?);
            }
            for at in held.range() {
                let from = whole.rows_from(at * part_rows);
                let slice = Slice {
                    data: gpu.alloc(part_rows * k)?,
                    scales: gpu.alloc(part_rows * k / 32)?,
                };
                gpu.copy_d2d(from.data, slice.data, part_rows * k)?;
                gpu.copy_d2d(from.scales, slice.scales, part_rows * k / 32)?;
                wkv[at] = Some(slice);
                if let Some(lk) = &l3_k {
                    if can_dist_gate {
                        wkv_l1[at] = Some(build_dist_wkv_l1(lk, at)?);
                        dist_gate = true;
                    } else {
                        wkv_l1[at] = Some(l3::alloc_l1_fp8(gpu, lk, slice, part_rows, k, stream)?);
                    }
                }
                if gemms() {
                    gemm[at] = Some(operand(gpu, slice, part_rows, k, stream)?);
                }
            }
        }
        gpu.synchronize(stream)?;
        if gemm_whole.is_none() {
            store.reclaim(gpu, &format!("{prefix}.wkv.weight"))?;
        }
        gpu.free(whole.w.scales)?;
        let part = |name: &str| -> Result<Vec<f32>> {
            let name = format!("{prefix}.{name}");
            let p = tensor(store, &name, WeightDtype::BF16)?;
            ensure!(
                store.get(&name)?.num_elements() == gate,
                "{name}: not [copies, hidden]"
            );
            let mut bytes = vec![0u8; gate * 2];
            gpu.copy_d2h(p, &mut bytes)?;
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        };
        let product: Vec<u8> = part("q_weight")?
            .iter()
            .zip(part("k_weight")?)
            .flat_map(|(q, k)| (q * k).to_le_bytes())
            .collect();
        let weight = gpu.alloc(product.len())?;
        gpu.copy_h2d(&product, weight)?;
        Ok(Self {
            columns: k / ENGRAM_DIM,
            wkv,
            wkv_l1,
            gemm,
            gemm_whole,
            rows,
            k,
            weight,
            dist_gate,
        })
    }
}

/// Of the `columns` rows a token's lookup reads, those a rank holding `held`
/// reads: the rows its parts of the projection take.
pub fn held_columns(columns: usize, held: Held) -> Range<usize> {
    held.held_even_range(columns)
}

/// One Engram layer on up to [`ENGRAM_ROWS`] tokens at a time.
pub struct Engram {
    pub weights: EngramWeights,
    kernels: BlockKernels,
    shape: Shape,
    held: Held,
    /// `[PARTS, tokens, columns / PARTS * 256]` BF16: the rows as values, a
    /// part's tokens together.
    pub(super) values: DevicePtr,
    /// `[PARTS, tokens, (copies + 1) * hidden / PARTS]` BF16: the
    /// projection, the keys and then the value of a token, in parts.
    pub(super) kv: DevicePtr,
    /// Scratch for a gather that is not in place.
    gather_recv: DevicePtr,
    /// MXFP8 quantized `[16, w.k]` activations for L1 `wkv_l1` decode GEMV.
    act_q: DevicePtr,
    act_sf: DevicePtr,
}

impl Engram {
    pub fn alloc_bufs(
        gpu: &dyn GpuBackend,
        held: Held,
        weights: &EngramWeights,
    ) -> Result<EngramBufs> {
        const REC_BYTES: usize = ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP;
        let local_k = if held.is_three() {
            held.part_even(weights.k)
        } else {
            weights.k
        };
        let act_k = if weights.dist_gate || (held.is_three() && weights.gemm_whole.is_some()) {
            weights.k
        } else {
            local_k
        };
        let read = (ENGRAM_ROWS * local_k * 2).max(ENGRAM_ROWS * weights.columns * REC_BYTES);
        Ok(EngramBufs {
            values: gpu.alloc(read)?,
            kv: gpu.alloc(ENGRAM_ROWS * weights.rows * 2)?,
            gather_recv: gpu.alloc(read.max(ENGRAM_ROWS * weights.rows * 2))?,
            act_q: gpu.alloc(ENGRAM_ROWS * act_k)?,
            act_sf: gpu.alloc(ENGRAM_ROWS * (act_k / 32))?,
        })
    }

    pub fn new(
        gpu: &dyn GpuBackend,
        kernels: BlockKernels,
        shape: &Shape,
        held: Held,
        weights: EngramWeights,
    ) -> Result<Self> {
        let bufs = Self::alloc_bufs(gpu, held, &weights)?;
        Ok(Self::new_with_bufs(kernels, shape, held, weights, bufs))
    }

    pub fn new_with_bufs(
        kernels: BlockKernels,
        shape: &Shape,
        held: Held,
        weights: EngramWeights,
        bufs: EngramBufs,
    ) -> Self {
        Self {
            values: bufs.values,
            kv: bufs.kv,
            gather_recv: bufs.gather_recv,
            act_q: bufs.act_q,
            act_sf: bufs.act_sf,
            kernels,
            shape: *shape,
            held,
            weights,
        }
    }

    /// The parts of the projection this rank holds.
    pub fn held(&self) -> Held {
        self.held
    }

    /// The columns of a token's lookup this rank reads.
    pub fn columns(&self) -> Range<usize> {
        held_columns(self.weights.columns, self.held)
    }

    /// Columns of a lookup one part of the projection reads.
    pub fn per_part(&self) -> usize {
        self.held.part_even(self.weights.columns)
    }

    /// Add `tokens` Engram lookups into `streams` (`[tokens, copies, hidden]` BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        gpu: &dyn GpuBackend,
        scratch: &GemmScratch,
        rows: DevicePtr,
        scales: DevicePtr,
        row_slots: DevicePtr,
        scale_slots: DevicePtr,
        streams: DevicePtr,
        token_ids: Option<DevicePtr>,
        tokens: usize,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        self.apply_owned_with_event(
            gpu,
            scratch,
            rows,
            scales,
            row_slots,
            scale_slots,
            streams,
            token_ids,
            tokens,
            None,
            None,
            comm,
            None,
            stream,
        )
    }

    /// Like [`Self::apply`], recording `after_rows` once `engram_rows` reads slots.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_with_event(
        &self,
        gpu: &dyn GpuBackend,
        scratch: &GemmScratch,
        rows: DevicePtr,
        scales: DevicePtr,
        row_slots: DevicePtr,
        scale_slots: DevicePtr,
        streams: DevicePtr,
        token_ids: Option<DevicePtr>,
        tokens: usize,
        comm: Option<&dyn CommBackend>,
        after_rows: Option<u64>,
        stream: u64,
    ) -> Result<()> {
        self.apply_owned_with_event(
            gpu,
            scratch,
            rows,
            scales,
            row_slots,
            scale_slots,
            streams,
            token_ids,
            tokens,
            None,
            None,
            comm,
            after_rows,
            stream,
        )
    }

    /// Like [`Self::apply_with_event`], routing `kv` to row owners via `owned::to_owners`
    /// and optionally reusing external scratch buffers (`ext`) up to [`ENGRAM_PREFILL_ROWS`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_owned_with_event(
        &self,
        gpu: &dyn GpuBackend,
        scratch: &GemmScratch,
        rows: DevicePtr,
        scales: DevicePtr,
        row_slots: DevicePtr,
        scale_slots: DevicePtr,
        streams: DevicePtr,
        token_ids: Option<DevicePtr>,
        tokens: usize,
        owned: Option<Owned>,
        ext: Option<EngramBufs>,
        comm: Option<&dyn CommBackend>,
        after_rows: Option<u64>,
        stream: u64,
    ) -> Result<()> {
        let (k, w, s) = (&self.kernels, &self.weights, &self.shape);
        let cap = if ext.is_some() {
            ENGRAM_PREFILL_ROWS
        } else {
            ENGRAM_ROWS
        };
        ensure!(tokens <= cap, "Engram: {tokens} tokens at once");
        let b = ext.unwrap_or(EngramBufs {
            values: self.values,
            kv: self.kv,
            gather_recv: self.gather_recv,
            act_q: self.act_q,
            act_sf: self.act_sf,
        });
        let per = self.per_part();
        let (width, part_n) = (per * ENGRAM_DIM, w.rows / PARTS);
        let use_l1 = (1..=L3_WIDE_L1_MAX_M).contains(&tokens)
            && (!w.dist_gate || owned.is_none())
            && self.held.range().all(|p| w.wkv_l1[p].is_some());
        if use_l1 && w.dist_gate {
            // Lossless Distributed Engram Gate (TP=3 & TP=4 decode/verify,
            // `1 <= tokens <= 64`): gather raw 264B/col FP8 rows, project local
            // `[5 * d_local, 6144]` slices, reduce local `(hh, kk, hk)` partials
            // in FP32, gather only `[V_local, 48B]` (`5×` smaller than full `kv`,
            // `10×` less wire traffic vs TP=3 BF16 AllReduce), and gate in place.
            const REC_BYTES: usize = ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP;
            let part = self.held.first;
            let raw_bytes = tokens * per * REC_BYTES;
            side::engram_pack_fp8(
                gpu,
                k.side.engram_pack_fp8,
                rows,
                scales,
                row_slots,
                scale_slots,
                b.values.offset(part * raw_bytes),
                tokens * per,
                stream,
            )?;
            if let Some(ev) = after_rows {
                gpu.record_event(ev, stream)?;
            }
            parts::gather(
                gpu,
                comm,
                self.held,
                b.values,
                b.gather_recv,
                raw_bytes,
                raw_bytes,
                stream,
            )?;
            side::engram_unpack_fp8_strided(
                gpu,
                k.side.engram_unpack_fp8_strided,
                b.values,
                b.act_q,
                b.act_sf,
                tokens,
                tokens,
                0,
                self.held.total,
                per,
                stream,
            )?;
            let d_range = self.held.padded_row_range(s.hidden, 16, part);
            let d_local = d_range.len();
            let d_stride = self.held.padded_row_stride(s.hidden, 16);
            let w_l1 = w.wkv_l1[part].context("held dist-gate L1 Engram wkv")?;
            let kv_local = b.gather_recv;
            l3::fp8_gemv_mx(
                gpu,
                &k.l3,
                b.act_q,
                b.act_sf,
                w_l1,
                kv_local,
                tokens,
                5 * d_local,
                w.k,
                5 * d_local,
                GemvOutMode::Bf16RowMajor,
                stream,
            )?;
            let pack_rec = d_stride * 2 + 48;
            let slice_bytes = tokens * pack_rec;
            side::engram_partial_pack(
                gpu,
                k.side.engram_partial_pack,
                streams,
                kv_local,
                w.weight,
                b.kv.offset(part * slice_bytes),
                tokens,
                s.hidden,
                d_range.start,
                d_local,
                d_stride,
                stream,
            )?;
            parts::gather(
                gpu,
                comm,
                self.held,
                b.kv,
                b.gather_recv,
                slice_bytes,
                slice_bytes,
                stream,
            )?;
            return side::engram_gate_apply(
                gpu,
                k.side.engram_gate_apply,
                streams,
                b.kv,
                token_ids.unwrap_or(DevicePtr::NULL),
                s.image_token_id,
                tokens,
                s.hidden,
                d_stride,
                self.held.total,
                s.norm_eps,
                stream,
            );
        }
        let use_gemm = !use_l1
            && tokens >= GEMM_ROWS
            && if self.held.is_three() {
                w.gemm_whole.is_some()
            } else {
                self.held.range().all(|p| w.gemm[p].is_some())
            };
        if self.held.is_three() {
            let part = self.held.first;
            if use_gemm {
                const REC_BYTES: usize = ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP;
                let raw_bytes = tokens * per * REC_BYTES;
                side::engram_pack_fp8(
                    gpu,
                    k.side.engram_pack_fp8,
                    rows,
                    scales,
                    row_slots,
                    scale_slots,
                    b.values.offset(part * raw_bytes),
                    tokens * per,
                    stream,
                )?;
                if let Some(ev) = after_rows {
                    gpu.record_event(ev, stream)?;
                }
                let whole_op = w.gemm_whole.as_ref().context("whole GEMM Engram wkv")?;
                if let Some(oc) = owned.filter(|oc| {
                    tokens.is_multiple_of(self.held.total) && oc.each * self.held.total == tokens
                }) {
                    owned::to_owners(
                        gpu,
                        comm,
                        self.held,
                        oc,
                        b.values,
                        b.gather_recv,
                        tokens,
                        per * REC_BYTES,
                        stream,
                    )?;
                    side::engram_unpack_fp8_strided(
                        gpu,
                        k.side.engram_unpack_fp8_strided,
                        b.values,
                        b.act_q,
                        b.act_sf,
                        oc.count,
                        tokens,
                        oc.first,
                        self.held.total,
                        per,
                        stream,
                    )?;
                    let act = scratch.coded(gpu, b.act_q, b.act_sf, oc.count, w.k, stream)?;
                    whole_op.gemm(act, b.kv, oc.count, stream)?;
                    return side::engram_gate_slice(
                        gpu,
                        k.side.engram_gate,
                        streams,
                        b.kv,
                        w.weight,
                        token_ids.unwrap_or(DevicePtr::NULL),
                        s.image_token_id,
                        oc.count,
                        0,
                        0,
                        s.hidden,
                        s.hc.copies,
                        s.norm_eps,
                        stream,
                    );
                }
                parts::gather(
                    gpu,
                    comm,
                    self.held,
                    b.values,
                    b.gather_recv,
                    raw_bytes,
                    raw_bytes,
                    stream,
                )?;
                side::engram_unpack_fp8_strided(
                    gpu,
                    k.side.engram_unpack_fp8_strided,
                    b.values,
                    b.act_q,
                    b.act_sf,
                    tokens,
                    tokens,
                    0,
                    self.held.total,
                    per,
                    stream,
                )?;
                let act = scratch.coded(gpu, b.act_q, b.act_sf, tokens, w.k, stream)?;
                whole_op.gemm(act, b.kv, tokens, stream)?;
                let (gate_n, gate_off) = match owned {
                    Some(oc) => (oc.count, oc.first),
                    None => (tokens, 0),
                };
                return side::engram_gate_slice(
                    gpu,
                    k.side.engram_gate,
                    streams,
                    b.kv,
                    w.weight,
                    token_ids.unwrap_or(DevicePtr::NULL),
                    s.image_token_id,
                    gate_n,
                    0,
                    gate_off,
                    s.hidden,
                    s.hc.copies,
                    s.norm_eps,
                    stream,
                );
            }
            if use_l1 {
                side::engram_fetch_fp8(
                    gpu,
                    k.side.engram_fetch_fp8,
                    rows,
                    scales,
                    row_slots,
                    scale_slots,
                    b.act_q,
                    b.act_sf,
                    tokens * per,
                    stream,
                )?;
            } else {
                side::engram_rows(
                    gpu,
                    k.side.engram_rows,
                    rows,
                    scales,
                    row_slots,
                    scale_slots,
                    b.values,
                    tokens * per,
                    stream,
                )?;
            }
            if let Some(ev) = after_rows {
                gpu.record_event(ev, stream)?;
            }
            if use_l1 {
                let w_l1 = w.wkv_l1[part].context("held L1 Engram wkv")?;
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    b.act_q,
                    b.act_sf,
                    w_l1,
                    b.kv,
                    tokens,
                    w.rows,
                    width,
                    w.rows,
                    GemvOutMode::Bf16SublayerParts,
                    stream,
                )?;
            } else {
                let w_part = w.wkv[part].context("held Engram wkv")?;
                parts::project_rows(
                    gpu,
                    k.parts.fp8_q,
                    b.values,
                    w_part.data,
                    w_part.scales,
                    b.gather_recv,
                    2,
                    w.rows,
                    tokens,
                    w.rows,
                    width,
                    stream,
                )?;
                l3::rows_to_parts(gpu, &k.l3, b.gather_recv, b.kv, tokens, w.rows, stream)?;
            }
            let stripe_bytes = tokens * part_n * 2;
            let slice_bytes = stripe_bytes / self.held.total;
            let use_rs = owned.is_some_and(|oc| {
                tokens.is_multiple_of(self.held.total) && oc.each * self.held.total == tokens
            }) && comm.is_some_and(|c| c.supports_reduce_scatter_async(slice_bytes));
            if use_rs {
                let comm = comm.expect("comm");
                for stripe in 0..PARTS {
                    let y = b.kv.offset(stripe * stripe_bytes);
                    ensure!(
                        comm.reduce_scatter_async(y.0, slice_bytes as i64, slice_bytes, stream)?,
                        "deepseek_v41: 3-rank Engram reduce_scatter_async refused"
                    );
                }
            } else {
                parts::all_reduce_bf16(comm, self.held, b.kv, tokens * w.rows * 2, stream)?;
            }
            return if let Some(oc) = owned {
                side::engram_gate_slice(
                    gpu,
                    k.side.engram_gate,
                    streams,
                    b.kv,
                    w.weight,
                    token_ids.unwrap_or(DevicePtr::NULL),
                    s.image_token_id,
                    oc.count,
                    tokens,
                    oc.first,
                    s.hidden,
                    s.hc.copies,
                    s.norm_eps,
                    stream,
                )
            } else {
                side::engram_gate(
                    gpu,
                    k.side.engram_gate,
                    streams,
                    b.kv,
                    w.weight,
                    token_ids.unwrap_or(DevicePtr::NULL),
                    s.image_token_id,
                    tokens,
                    s.hidden,
                    s.hc.copies,
                    s.norm_eps,
                    stream,
                )
            };
        }
        if use_l1 || use_gemm {
            // Fast raw-FP8 path (decode, multi-seq, AND prefill): pack 264 B/col
            // (256 FP8 + 8 E8M0) directly, routing only owned rows on TP=4 prefill
            // when `gemm_whole` is present (1 collective vs 2, 4x fewer unpacks).
            const REC_BYTES: usize = ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP;
            let raw_bytes = tokens * per * REC_BYTES;
            for part in self.held.range() {
                let slots = (part - self.held.first) * tokens * per * 4;
                side::engram_pack_fp8(
                    gpu,
                    k.side.engram_pack_fp8,
                    rows,
                    scales,
                    row_slots.offset(slots),
                    scale_slots.offset(slots),
                    b.values.offset(part * raw_bytes),
                    tokens * per,
                    stream,
                )?;
            }
            if let Some(ev) = after_rows {
                gpu.record_event(ev, stream)?;
            }
            if use_gemm
                && self.held.count == 1
                && let Some(whole_op) = w.gemm_whole.as_ref()
                && let Some(oc) = owned.filter(|oc| {
                    tokens.is_multiple_of(self.held.total) && oc.each * self.held.total == tokens
                })
            {
                owned::to_owners(
                    gpu,
                    comm,
                    self.held,
                    oc,
                    b.values,
                    b.gather_recv,
                    tokens,
                    per * REC_BYTES,
                    stream,
                )?;
                side::engram_unpack_fp8_strided(
                    gpu,
                    k.side.engram_unpack_fp8_strided,
                    b.values,
                    b.act_q,
                    b.act_sf,
                    oc.count,
                    tokens,
                    oc.first,
                    self.held.total,
                    per,
                    stream,
                )?;
                let act = scratch.coded(gpu, b.act_q, b.act_sf, oc.count, w.k, stream)?;
                whole_op.gemm(act, b.kv, oc.count, stream)?;
                return side::engram_gate_slice(
                    gpu,
                    k.side.engram_gate,
                    streams,
                    b.kv,
                    w.weight,
                    token_ids.unwrap_or(DevicePtr::NULL),
                    s.image_token_id,
                    oc.count,
                    0,
                    0,
                    s.hidden,
                    s.hc.copies,
                    s.norm_eps,
                    stream,
                );
            }
            parts::gather(
                gpu,
                comm,
                self.held,
                b.values,
                b.gather_recv,
                raw_bytes,
                raw_bytes,
                stream,
            )?;
            side::engram_unpack_fp8(
                gpu,
                k.side.engram_unpack_fp8,
                b.values,
                b.act_q,
                b.act_sf,
                tokens,
                per,
                stream,
            )?;
        } else {
            // A part of every token's values: the table rows of a quarter of the
            // hash columns.
            for part in self.held.range() {
                let slots = (part - self.held.first) * tokens * per * 4;
                side::engram_rows(
                    gpu,
                    k.side.engram_rows,
                    rows,
                    scales,
                    row_slots.offset(slots),
                    scale_slots.offset(slots),
                    b.values.offset(part * tokens * width * 2),
                    tokens * per,
                    stream,
                )?;
            }
            if let Some(ev) = after_rows {
                gpu.record_event(ev, stream)?;
            }
            let values = tokens * width * 2;
            parts::gather(
                gpu,
                comm,
                self.held,
                b.values,
                b.gather_recv,
                values,
                values,
                stream,
            )?;
        }
        for part in self.held.range() {
            let out = b.kv.offset(part * tokens * part_n * 2);
            if use_l1 {
                let w_l1 = w.wkv_l1[part].context("held L1 Engram wkv")?;
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    b.act_q,
                    b.act_sf,
                    w_l1,
                    out,
                    tokens,
                    part_n,
                    w.k,
                    part_n,
                    GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            } else if use_gemm {
                let operand = w.gemm[part].as_ref().context("held GEMM Engram wkv")?;
                let act = scratch.coded(gpu, b.act_q, b.act_sf, tokens, w.k, stream)?;
                operand.gemm(act, out, tokens, stream)?;
            } else {
                parts::project_pieces(
                    gpu,
                    k.parts.fp8_pieces_q,
                    b.values,
                    w.wkv[part].context("a held part of the Engram projection")?,
                    out,
                    part_n,
                    tokens,
                    part_n,
                    w.k,
                    width,
                    tokens * width,
                    stream,
                )?;
            }
        }
        let projected = tokens * part_n * 2;
        if let Some(oc) = owned {
            owned::to_owners(
                gpu,
                comm,
                self.held,
                oc,
                b.kv,
                b.gather_recv,
                tokens,
                part_n * 2,
                stream,
            )?;
            side::engram_gate_slice(
                gpu,
                k.side.engram_gate,
                streams,
                b.kv,
                w.weight,
                token_ids.unwrap_or(DevicePtr::NULL),
                s.image_token_id,
                oc.count,
                tokens,
                oc.first,
                s.hidden,
                s.hc.copies,
                s.norm_eps,
                stream,
            )
        } else {
            parts::gather(
                gpu,
                comm,
                self.held,
                b.kv,
                b.gather_recv,
                projected,
                projected,
                stream,
            )?;
            side::engram_gate(
                gpu,
                k.side.engram_gate,
                streams,
                b.kv,
                w.weight,
                token_ids.unwrap_or(DevicePtr::NULL),
                s.image_token_id,
                tokens,
                s.hidden,
                s.hc.copies,
                s.norm_eps,
                stream,
            )
        }
    }
}

#[cfg(test)]
#[path = "engram_test_gpu.rs"]
mod test_gpu;
