// SPDX-License-Identifier: AGPL-3.0-only

//! Launchers for DeepSeek-V4.1 attention kernels (`dsv41_attn.cu`, `dsv41_cache.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::profile;
use crate::layers::ops::{MxAct, mx_lt_inner_pad};

/// Values in one key, and in one head's query.
pub const HEAD_DIM: usize = 512;
/// Packed NVFP4 compressed key row size (256B nibbles + 32B E4M3 scales per 16).
pub const FP4_KV_BYTES: usize = 288;
/// High bit on `split` telling the attention kernels that `keys_b` is BF16
/// (`[rows, 512]` BF16, used by draft stages) instead of 288B NVFP4 compressed keys.
pub const SPLIT_BF16_BIT: usize = 0x8000_0000;
/// Packed MXFP4 index-key SoA sizes (`[capacity, 64]` nibbles + `[capacity, 4]` UE8M0 scales).
pub const IK_DATA_BYTES: usize = 64;
pub const IK_SCALE_BYTES: usize = 4;
/// Max keys one query attends to: window plus selected compressed positions.
pub const MAX_KEYS: usize = 640;

const THREADS: u32 = 256;
/// `dsv41_sparse_attn` runs a head on one block this wide: a thread a key.
const ATTN_THREADS: u32 = 640;
/// The queries from which the tensor-core form runs a block a (query,
/// heads); fewer are spread over more blocks (`dsv41_attn_tc.cu`), with the
/// same bytes: the output over `FEW_ACROSS` blocks of `FEW_THREADS` threads
/// and `FEW_SHARED` bytes of shared memory each.
const SPREAD_BELOW: usize = 64;
const FEW_ACROSS: u32 = 16;
/// How many (query, 16 heads) of a few queries a block of the output takes
/// in turn, and how many queries a block of the schedule. A block a query
/// is more blocks than the GPU's 48 multiprocessors hold at once from two
/// queries on (one of the output's blocks each, for their shared memory),
/// and the kernels queued behind, which read their weights ahead while they
/// wait, then start only as these end; every query through one set of
/// blocks leaves most of the GPU idle at six. Measured on a verify step of
/// two rows and of six: a block a query 33.8 and 47.4 ms, one set of blocks
/// 31.6 and 50.2.
const FEW_IN_TURN: u32 = 3;
const SCHEDULED_IN_TURN: u32 = 2;
const FEW_THREADS: u32 = 128;
const FEW_SHARED: u32 = ((MAX_KEYS * HEAD_DIM / 16 + ATTN_GROUP * MAX_KEYS) * 2) as u32;
/// Heads a block of the shared form takes together, and the FP32 values it
/// keeps of a (query, head) between its launches (`dsv41_attn.cu`).
const ATTN_GROUP: usize = 16;
const ATTN_RECORD: usize = 656;

/// The kernels of the V4.1 attention cache.
#[derive(Clone, Copy)]
pub struct Kernels {
    pub front: KernelHandle,
    pub front_multi: KernelHandle,
    /// The attention with a block a head, and with the heads sharing the
    /// keys they read, in three launches.
    pub sparse_attn: KernelHandle,
    attn_logits: KernelHandle,
    attn_schedule: KernelHandle,
    attn_output: KernelHandle,
    /// The first of those on tensor cores (`dsv41_attn_tc.cu`).
    attn_logits_tc: KernelHandle,
    /// The third on tensor cores for a few queries, with the batch's bytes.
    attn_output_few: KernelHandle,
    /// A batch's logits, schedule and output in one launch.
    attn_batch: KernelHandle,
    /// Native 24-head single-KV-sweep batch attention for TP=3 Ranks 1 & 2.
    attn_batch_h24: KernelHandle,
    /// Multi-sequence ragged-row batched attention in one launch.
    pub attn_batch_multi: KernelHandle,
    pub attn_batch_multi_h24: KernelHandle,
    /// Single-pass Split-K Flash-Decoding (`1 <= queries <= 16`) + fused MXFP8 combine.
    pub attn_splitk: KernelHandle,
    pub attn_splitk_multi: KernelHandle,
    pub attn_splitk_combine: KernelHandle,
    /// Native 24-head single-KV-sweep Split-K Flash-Decoding for TP=3 Ranks 1 & 2.
    pub attn_splitk_h24: KernelHandle,
    pub attn_splitk_multi_h24: KernelHandle,
    pub attn_splitk_combine_h24: KernelHandle,
    pub rotate: KernelHandle,
    pub fp8_quant_dequant: KernelHandle,
    /// A batch's window out of the ring, and a verify's refused rows back.
    pub window_unroll: KernelHandle,
    pub window_unroll_dev: KernelHandle,
    pub window_unroll_multi: KernelHandle,
    pub window_unroll_tree: KernelHandle,
    pub window_commit_tree: KernelHandle,
    pub window_commit_tree_batch: KernelHandle,
    pub window_restore: KernelHandle,
    pub fp4_quant_dequant: KernelHandle,
    pub pack_kv_fp4: KernelHandle,
    pub pack_ik_mxfp4: KernelHandle,
}

impl Kernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            front: gpu.kernel("dsv41_front", "dsv41_attn_front")?,
            front_multi: gpu.kernel("dsv41_front", "dsv41_attn_front_multi")?,
            sparse_attn: gpu.kernel("dsv41_attn", "dsv41_sparse_attn")?,
            attn_logits: gpu.kernel("dsv41_attn", "dsv41_attn_logits")?,
            attn_schedule: gpu.kernel("dsv41_attn", "dsv41_attn_schedule")?,
            attn_output: gpu.kernel("dsv41_attn", "dsv41_attn_output")?,
            attn_logits_tc: gpu.kernel("dsv41_attn_tc", "dsv41_attn_logits_tc")?,
            attn_output_few: gpu.kernel("dsv41_attn_tc", "dsv41_attn_output_tc_few")?,
            attn_batch: gpu.kernel("dsv41_attn_tc", "dsv41_attn_batch_tc")?,
            attn_batch_h24: gpu.kernel("dsv41_attn_tc", "dsv41_attn_batch_tc_h24")?,
            attn_batch_multi: gpu.kernel("dsv41_attn_tc", "dsv41_attn_batch_multi_tc")?,
            attn_batch_multi_h24: gpu.kernel("dsv41_attn_tc", "dsv41_attn_batch_multi_tc_h24")?,
            attn_splitk: gpu.kernel("dsv41_attn_tc", "dsv41_attn_splitk_tc")?,
            attn_splitk_multi: gpu.kernel("dsv41_attn_tc", "dsv41_attn_splitk_multi_tc")?,
            attn_splitk_combine: gpu.kernel("dsv41_attn_tc", "dsv41_attn_splitk_combine")?,
            attn_splitk_h24: gpu.kernel("dsv41_attn_tc", "dsv41_attn_splitk_tc_h24")?,
            attn_splitk_multi_h24: gpu.kernel("dsv41_attn_tc", "dsv41_attn_splitk_multi_tc_h24")?,
            attn_splitk_combine_h24: gpu.kernel("dsv41_attn_tc", "dsv41_attn_splitk_combine_h24")?,
            rotate: gpu.kernel("dsv41_cache", "dsv41_rotate")?,
            fp8_quant_dequant: gpu.kernel("dsv41_cache", "dsv41_fp8_quant_dequant")?,
            window_unroll: gpu.kernel("dsv41_cache", "dsv41_window_unroll")?,
            window_unroll_dev: gpu.kernel("dsv41_cache", "dsv41_window_unroll_dev")?,
            window_unroll_multi: gpu.kernel("dsv41_cache", "dsv41_window_unroll_multi")?,
            window_unroll_tree: gpu.kernel("dsv41_cache", "dsv41_window_unroll_tree")?,
            window_commit_tree: gpu.kernel("dsv41_cache", "dsv41_window_commit_tree")?,
            window_commit_tree_batch: gpu
                .kernel("dsv41_cache", "dsv41_window_commit_tree_batch")?,
            window_restore: gpu.kernel("dsv41_cache", "dsv41_window_restore")?,
            fp4_quant_dequant: gpu.kernel("dsv41_cache", "dsv41_fp4_quant_dequant")?,
            pack_kv_fp4: gpu.kernel("dsv41_cache", "dsv41_pack_kv_fp4")?,
            pack_ik_mxfp4: gpu.kernel("dsv41_cache", "dsv41_pack_ik_mxfp4")?,
        })
    }
}

/// A turn of rotary pairs: `positions` (`[rows]` u32), `freqs` (`[rope / 2]`
/// FP32, radians per position), over the last `rope` values of a vector.
#[derive(Clone, Copy)]
pub struct Turn {
    pub positions: DevicePtr,
    pub freqs: DevicePtr,
    pub rope: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn front(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q_low: DevicePtr,
    q_weight: DevicePtr,
    q_normed: DevicePtr,
    key: DevicePtr,
    key_weight: DevicePtr,
    slot: DevicePtr,
    turn: Turn,
    q_rank: usize,
    rows: usize,
    eps: f32,
    stream: u64,
) -> Result<()> {
    front_mx(
        gpu, kernel, q_low, q_weight, q_normed, key, key_weight, slot, turn, q_rank, rows, eps,
        None, stream,
    )
}

/// [`front`] with optional fused MXFP8 E4M3+E8M0 output for `q_normed`.
#[allow(clippy::too_many_arguments)]
pub fn front_mx(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q_low: DevicePtr,
    q_weight: DevicePtr,
    q_normed: DevicePtr,
    key: DevicePtr,
    key_weight: DevicePtr,
    slot: DevicePtr,
    turn: Turn,
    q_rank: usize,
    rows: usize,
    eps: f32,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    stream: u64,
) -> Result<()> {
    front_mx_ring(
        gpu, kernel, q_low, q_weight, q_normed, key, key_weight, slot, turn, q_rank, rows, eps,
        mx_out, 0, stream,
    )
}

/// [`front_mx`] with optional ring addressing (`window_ring = 128` writes row `t`
/// directly to `slot[(position[t] % 128) * 512]` for graph capture).
#[allow(clippy::too_many_arguments)]
pub fn front_mx_ring(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q_low: DevicePtr,
    q_weight: DevicePtr,
    q_normed: DevicePtr,
    key: DevicePtr,
    key_weight: DevicePtr,
    slot: DevicePtr,
    turn: Turn,
    q_rank: usize,
    rows: usize,
    eps: f32,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    window_ring: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        q_rank.is_multiple_of(64) && q_rank <= 2048 && turn.rope <= HEAD_DIM,
        "dsv41_attn_front: q_rank {q_rank}, rope {}",
        turn.rope
    );
    let (q_codes, q_scales) = mx_out.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
    KernelLaunch::new(gpu, kernel)
        .grid([rows as u32, 1, 1])
        .block([1024, 1, 1])
        .arg_ptr(q_low)
        .arg_ptr(q_weight)
        .arg_ptr(q_normed)
        .arg_ptr(key)
        .arg_ptr(key_weight)
        .arg_ptr(slot)
        .arg_ptr(turn.positions)
        .arg_ptr(turn.freqs)
        .arg_u32(q_rank as u32)
        .arg_u32(turn.rope as u32)
        .arg_f32(eps)
        .arg_ptr(q_codes)
        .arg_ptr(q_scales)
        .arg_u32(window_ring as u32)
        .launch(stream)
}

/// Whether [`sparse_attn`] takes `queries` queries in one launch
/// (`dsv41_attn_batch_tc`), which is the launch that can leave its output
/// in codes ([`Coded`]).
pub fn in_one_launch(queries: usize, batch: bool) -> bool {
    batch && queries >= SPREAD_BELOW
}

/// Where a batch's attention leaves its output for the projection after
/// it, in place of BF16 values: by groups of `group_heads` heads, a
/// group's E4M3 codes (`[queries, group_heads * 512]`, a group
/// `code_stride` bytes after the last) and its scales tiled as the GEMM
/// reads them (a group `scale_stride` bytes after the last). The codes
/// `dsv41_mx_quant` makes of the values.
#[derive(Clone, Copy)]
pub struct Coded {
    pub codes: DevicePtr,
    pub code_stride: usize,
    pub scales: DevicePtr,
    pub scale_stride: usize,
    pub group_heads: usize,
}

impl Coded {
    /// Group `group`'s output as a GEMM operand.
    pub fn operand(&self, group: usize) -> MxAct {
        MxAct {
            q: self.codes.offset(group * self.code_stride),
            sf: self.scales.offset(group * self.scale_stride),
        }
    }
}

/// Attention of `queries` queries of `heads` heads (`q`, `[queries, heads,
/// 512]` BF16) over gathered keys, into `out` of the same shape, in the plain
/// form: a block a head. `idx` (`[queries, keys]` i32) holds row numbers, -1
/// for none: columns below `split` read `keys_a`, the rest `keys_b`. `sink`
/// is `[heads]` FP32.
///
/// A query's bytes depend only on its own q and on its index row, not on the
/// other queries of the launch.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_plain(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    keys_a: DevicePtr,
    keys_b: DevicePtr,
    idx: DevicePtr,
    sink: DevicePtr,
    out: DevicePtr,
    queries: usize,
    heads: usize,
    keys: usize,
    split: usize,
    stream: u64,
) -> Result<()> {
    ensure!(keys <= MAX_KEYS, "dsv41_sparse_attn: {keys} keys");
    KernelLaunch::new(gpu, kernel)
        .grid([queries as u32, heads as u32, 1])
        .block([ATTN_THREADS, 1, 1])
        .arg_ptr(q)
        .arg_ptr(keys_a)
        .arg_ptr(keys_b)
        .arg_ptr(idx)
        .arg_ptr(sink)
        .arg_ptr(out)
        .arg_u32(heads as u32)
        .arg_u32(keys as u32)
        .arg_u32(split as u32)
        .arg_f32((HEAD_DIM as f32).powf(-0.5))
        .launch(stream)
}

/// Bytes of the scratch [`sparse_attn`] keeps between its launches (covers both
/// legacy 3-launch records and Split-K decode partials for up to 16 queries × 8 splits).
pub fn attn_records(queries: usize, heads: usize) -> usize {
    let splitk_min = (queries.min(16) * heads.div_ceil(ATTN_GROUP).max(1) * 10)
        * ATTN_GROUP
        * (HEAD_DIM + 2)
        * 4;
    (queries * heads * ATTN_RECORD * 4).max(splitk_min)
}

/// [`sparse_attn_plain`] with the heads of a query sharing the keys they
/// read, in three launches: the same bytes, and at one token a fraction of
/// the time, for the plain form reads every key twice a head. `records` is
/// scratch of [`attn_records`] bytes, and `heads` a multiple of 16.
///
/// With `turn`, `q` is turned to each query's position before it scores
/// and the output turned back, as [`rotate`] would in place before and
/// after.
///
/// `batch` takes the first and third launches on tensor cores: the same
/// products with their FP32 sums in another order. A batch runs a block a
/// query, the three launches' work in one that never leaves the GPU's
/// cache; a few queries are spread over more blocks, with the batch's bytes
/// (`dsv41_attn_tc.cu`), so a query's do not depend on how many share its
/// launch. `records` is the few queries' and the row-at-a-time order's.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn(
    gpu: &dyn GpuBackend,
    kernels: &Kernels,
    q: DevicePtr,
    keys_a: DevicePtr,
    keys_b: DevicePtr,
    idx: DevicePtr,
    sink: DevicePtr,
    out: DevicePtr,
    records: DevicePtr,
    queries: usize,
    heads: usize,
    keys: usize,
    split: usize,
    turn: Option<Turn>,
    batch: bool,
    coded: Option<Coded>,
    stream: u64,
) -> Result<()> {
    sparse_attn_mx(
        gpu, kernels, q, keys_a, keys_b, idx, sink, out, None, records, queries, heads, keys,
        split, turn, batch, coded, stream,
    )
}

/// [`sparse_attn`] with optional fused MXFP8 `(out_q, out_sf)` on Split-K decode (`1..=16`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_mx(
    gpu: &dyn GpuBackend,
    kernels: &Kernels,
    q: DevicePtr,
    keys_a: DevicePtr,
    keys_b: DevicePtr,
    idx: DevicePtr,
    sink: DevicePtr,
    out: DevicePtr,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    records: DevicePtr,
    queries: usize,
    heads: usize,
    keys: usize,
    split: usize,
    turn: Option<Turn>,
    batch: bool,
    coded: Option<Coded>,
    stream: u64,
) -> Result<()> {
    sparse_attn_mx_tail(
        gpu, kernels, q, None, keys_a, keys_b, idx, sink, out, mx_out, records, queries, heads,
        keys, split, turn, batch, coded, stream,
    )
}

/// [`sparse_attn_mx`] with optional TP=3 QTAIL split buffer `(q_tail, q_local_heads)`
/// consumed zero-copy by our native 24-head `h24` Split-K kernel.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_mx_tail(
    gpu: &dyn GpuBackend,
    kernels: &Kernels,
    q: DevicePtr,
    q_tail: Option<(DevicePtr, usize)>,
    keys_a: DevicePtr,
    keys_b: DevicePtr,
    idx: DevicePtr,
    sink: DevicePtr,
    out: DevicePtr,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    records: DevicePtr,
    queries: usize,
    heads: usize,
    keys: usize,
    split: usize,
    turn: Option<Turn>,
    batch: bool,
    coded: Option<Coded>,
    stream: u64,
) -> Result<()> {
    ensure!(
        coded.is_none() || in_one_launch(queries, batch),
        "dsv41_attn: {queries} queries do not leave their output in codes"
    );
    let turn = turn.unwrap_or(Turn {
        positions: DevicePtr::NULL,
        freqs: DevicePtr::NULL,
        rope: 0,
    });
    ensure!(
        keys <= MAX_KEYS && heads > 0 && heads.is_multiple_of(8) && turn.rope.is_multiple_of(32),
        "dsv41_attn: {keys} keys, {heads} heads, rope {}",
        turn.rope
    );
    let groups = (queries * heads.div_ceil(ATTN_GROUP)) as u32;
    let block = [(ATTN_GROUP * ATTN_GROUP) as u32, 1, 1];
    let steps = keys.div_ceil(64) as u32;
    fn turned<'a>(launch: KernelLaunch<'a>, turn: &Turn) -> KernelLaunch<'a> {
        launch
            .arg_ptr(turn.positions)
            .arg_ptr(turn.freqs)
            .arg_u32(turn.rope as u32)
    }
    // Single-pass Split-K Flash-Decoding for decode/verify (`1 <= queries <= 16`).
    if batch && queries <= 16 && coded.is_none() {
        return quant::launch_attn_splitk(
            gpu, kernels, q, q_tail, keys_a, keys_b, idx, sink, out, mx_out, records, queries,
            heads, keys, split, groups, steps, &turn, stream,
        );
    }
    // A block a (query, heads) fills the GPU with a batch; a few queries
    // are spread over more blocks.
    let few = batch && queries < SPREAD_BELOW;
    if batch && !few {
        // A batch in one launch and one pass over its keys, with the three
        // launches' bytes (`dsv41_attn_batch_tc` or native 24-head `h24`).
        let began = profile::begin(gpu, stream)?;
        if heads == 24 && h24_enabled() {
            turned(
                KernelLaunch::new(gpu, kernels.attn_batch_h24)
                    .grid([queries as u32, 1, 1])
                    .block(block)
                    .arg_ptr(q)
                    .arg_ptr(keys_a)
                    .arg_ptr(keys_b)
                    .arg_ptr(idx)
                    .arg_ptr(sink)
                    .arg_ptr(out)
                    .arg_u32(keys as u32)
                    .arg_u32(split as u32)
                    .arg_f32((HEAD_DIM as f32).powf(-0.5)),
                &turn,
            )
            .arg_ptr(coded.map_or(DevicePtr::NULL, |c| c.codes))
            .arg_u64(coded.map_or(0, |c| c.code_stride) as u64)
            .arg_ptr(coded.map_or(DevicePtr::NULL, |c| c.scales))
            .arg_u64(coded.map_or(0, |c| c.scale_stride) as u64)
            .arg_u32(coded.map_or(1, |c| c.group_heads) as u32)
            .arg_u32(coded.map_or(0, |c| mx_lt_inner_pad(c.group_heads * HEAD_DIM)) as u32)
            .launch(stream)?;
        } else {
            turned(
                KernelLaunch::new(gpu, kernels.attn_batch)
                    .grid([groups, 1, 1])
                    .block(block)
                    .arg_ptr(q)
                    .arg_ptr(keys_a)
                    .arg_ptr(keys_b)
                    .arg_ptr(idx)
                    .arg_ptr(sink)
                    .arg_ptr(out)
                    .arg_u32(heads as u32)
                    .arg_u32(keys as u32)
                    .arg_u32(split as u32)
                    .arg_f32((HEAD_DIM as f32).powf(-0.5)),
                &turn,
            )
            .arg_ptr(coded.map_or(DevicePtr::NULL, |c| c.codes))
            .arg_u64(coded.map_or(0, |c| c.code_stride) as u64)
            .arg_ptr(coded.map_or(DevicePtr::NULL, |c| c.scales))
            .arg_u64(coded.map_or(0, |c| c.scale_stride) as u64)
            .arg_u32(coded.map_or(1, |c| c.group_heads) as u32)
            .arg_u32(coded.map_or(0, |c| mx_lt_inner_pad(c.group_heads * HEAD_DIM)) as u32)
            .launch(stream)?;
        }
        return profile::end(gpu, stream, "attention", began);
    }
    // What is left is a few queries on tensor cores, or the row-at-a-time
    // order.
    let (logits, across) = match few {
        true => (kernels.attn_logits_tc, steps.div_ceil(2)),
        false => (kernels.attn_logits, steps * (64 / ATTN_GROUP) as u32),
    };
    let output = match few {
        // A few queries a block, one after another: see the kernel.
        true => KernelLaunch::new(gpu, kernels.attn_output_few)
            .grid([FEW_ACROSS, groups.div_ceil(FEW_IN_TURN), 1])
            .block([FEW_THREADS, 1, 1])
            .shared_mem(FEW_SHARED),
        false => KernelLaunch::new(gpu, kernels.attn_output)
            .grid([(HEAD_DIM / ATTN_GROUP) as u32, groups, 1])
            .block(block),
    };
    let began = profile::begin(gpu, stream)?;
    turned(
        KernelLaunch::new(gpu, logits)
            .grid([across, groups, 1])
            .block(block)
            .arg_ptr(q)
            .arg_ptr(keys_a)
            .arg_ptr(keys_b)
            .arg_ptr(idx)
            .arg_ptr(records)
            .arg_u32(heads as u32)
            .arg_u32(keys as u32)
            .arg_u32(split as u32)
            .arg_f32((HEAD_DIM as f32).powf(-0.5)),
        &turn,
    )
    .launch(stream)?;
    profile::end(gpu, stream, "attention: logits", began)?;
    let began = profile::begin(gpu, stream)?;
    KernelLaunch::new(gpu, kernels.attn_schedule)
        .grid([
            (queries as u32).div_ceil(if few { SCHEDULED_IN_TURN } else { 1 }),
            heads as u32,
            1,
        ])
        .block([ATTN_THREADS, 1, 1])
        .arg_ptr(records)
        .arg_ptr(sink)
        .arg_u32(heads as u32)
        .arg_u32(keys as u32)
        .arg_u32(queries as u32)
        .launch(stream)?;
    profile::end(gpu, stream, "attention: schedule", began)?;
    let began = profile::begin(gpu, stream)?;
    let output = turned(
        output
            .arg_ptr(keys_a)
            .arg_ptr(keys_b)
            .arg_ptr(idx)
            .arg_ptr(records)
            .arg_ptr(out)
            .arg_u32(heads as u32)
            .arg_u32(keys as u32)
            .arg_u32(split as u32),
        &turn,
    );
    match few {
        true => output.arg_u32(groups),
        false => output,
    }
    .launch(stream)?;
    profile::end(gpu, stream, "attention: output", began)
}

/// Whether native 24-head single-KV-sweep attention (`h24`) is enabled on TP=3
/// Ranks 1 & 2 (default ON; set `ATLAS_DSV41_NO_H24=1` for A/B testing).
pub fn h24_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_H24").is_none())
}

#[path = "ops_quant.rs"]
mod quant;
pub use quant::{Fp4Scale, fp4_quant_dequant, fp8_quant_dequant, pack_ik_mxfp4, pack_kv_fp4, rotate};

#[cfg(test)]
#[path = "front_test_gpu.rs"]
mod front_test_gpu;
#[cfg(test)]
#[path = "proj_test_gpu.rs"]
mod proj_test_gpu;
#[cfg(test)]
#[path = "ops_test_gpu.rs"]
mod test_gpu;
