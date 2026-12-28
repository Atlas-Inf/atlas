// SPDX-License-Identifier: AGPL-3.0-only

//! One DeepSeek-V4.1 block's weights, as they sit on the GPU, and how they
//! are found in a checkpoint of the 1017 release's layout.
//!
//! FP8 projections keep their bytes; their 32 x 32 block scales are repeated
//! into the per-row layout the MXFP8 tiers read. Routed experts keep their
//! packed FP4 bytes and E8M0 scales. Nothing is requantized.
//!
//! The wide projections are held in four parts (`parts.rs`), and a rank
//! loads the parts it computes: a quarter of every routed expert on each of
//! four Sparks. The routed experts are most of the model, so the loader
//! leaves them on disk and the parts are read from there.

use std::ops::Range;

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::hc::HcSite;
use super::l3::L3Kernels;
use super::ops::HEAD_DIM;
use super::parts::{Held, PARTS, PartKernels};
use super::shape::Shape;
use super::weights_columns::{columns_ranges, fp8_columns_ranges, free_columns};
use super::weights_experts::{expert_slab, release_experts};
use super::weights_l1::BlockL1;
use crate::weight_map::{Mxfp8Weight, fp8_block_scales_to_rows};

/// An FP8 projection `[n, k]`.
#[derive(Clone, Copy)]
pub struct Fp8Proj {
    pub w: Mxfp8Weight,
    pub n: usize,
    pub k: usize,
}

/// One part of a projection: its values, and an E8M0 scale per row and 32
/// columns.
#[derive(Clone, Copy)]
pub struct Slice {
    pub data: DevicePtr,
    pub scales: DevicePtr,
}

impl Fp8Proj {
    /// The projection from row `first` on.
    pub fn rows_from(&self, first: usize) -> Slice {
        Slice {
            data: self.w.data.offset(first * self.k),
            scales: self.w.scales.offset(first * self.k / 32),
        }
    }
}

/// A projection in four parts, of which a rank holds some.
pub type Parted = [Option<Slice>; PARTS];

/// One part of every routed expert of a layer, in one allocation: expert
/// `e` at `base + e * stride`, as the part's rows of w1, of w3 and of w2,
/// each followed by its scales.
#[derive(Clone, Copy)]
pub struct ExpertSlab {
    pub base: DevicePtr,
    /// Bytes of one projection's part, and of its scales.
    pub(super) data: usize,
    pub(super) scales: usize,
    /// Whether data and scales are stored in SM121 L3 tiled (`16×64`) layout.
    pub l3: bool,
    /// Optional 1-bit lossless E8M0 scale code buffer across all `(expert, mat)`
    /// (`DevicePtr::NULL` when off); `code_mat_stride` bytes per matrix.
    pub scale_code: DevicePtr,
    /// Compact 32-byte raw exception tiles referenced by `scale_code` when
    /// `scales == 0` (`DevicePtr::NULL` when raw scales remain inside `base`).
    pub scale_exc: DevicePtr,
    pub code_mat_stride: usize,
}

impl ExpertSlab {
    /// Bytes from one expert to the next.
    pub fn stride(&self) -> usize {
        3 * (self.data + self.scales)
    }

    /// Bytes of one projection's part, and of the scales after it.
    pub fn layout(&self) -> (usize, usize) {
        (self.data, self.scales)
    }

    pub(super) fn slice(&self, expert: usize, projection: usize) -> Slice {
        let at = expert * self.stride() + projection * (self.data + self.scales);
        Slice {
            data: self.base.offset(at),
            scales: self.base.offset(at + self.data),
        }
    }

    /// `[inter / 4, hidden]` FP4: the part's rows of the gate projection.
    pub fn w1(&self, expert: usize) -> Slice {
        self.slice(expert, 0)
    }

    /// The part's rows of the up projection.
    pub fn w3(&self, expert: usize) -> Slice {
        self.slice(expert, 1)
    }

    /// `[hidden / 4, inter]` FP4: the part's rows of the down projection.
    pub fn w2(&self, expert: usize) -> Slice {
        self.slice(expert, 2)
    }
}

pub struct AttentionWeights {
    pub norm: DevicePtr,
    pub q_norm: DevicePtr,
    pub kv_norm: DevicePtr,
    pub wq_a: Fp8Proj,
    /// A part is a quarter of the heads' rows, and a rank has the rows of
    /// the parts it holds (`fp8_held`).
    pub wq_b: Fp8Proj,
    pub wkv: Fp8Proj,
    /// The same: a part is a quarter of the groups.
    pub wo_a: Fp8Proj,
    /// The same: a part is a quarter of its rows, which a batch's GEMMs read.
    /// With [`Self::wo_b_whole`] every part's rows are here.
    pub wo_b: Fp8Proj,
    /// wo_b is whole on a rank that holds a part: on the layers that share a
    /// prefill batch's rows out, where a rank projects the rows it keeps
    /// through every part (`Block::attend_keys`), 32 MB a layer more.
    pub wo_b_whole: bool,
    /// `wq_b` and `wo_a` are also whole on encoder layers L0..L19 so each rank
    /// runs Token-Owner CQSP-64 attention over all 64 heads on its owned rows.
    pub enc_cqsp64: bool,
    /// wo_b again for a few rows, by its columns: a part is every row's
    /// values of the low-rank output that part computes.
    pub wo_b_columns: Parted,
    /// `[heads]` FP32.
    pub sink: DevicePtr,
}

/// A source layer's compressor: a BF16 `[512, hidden]` key projection and
/// the norm of the key. Above ratio 1 a gate projection of the same shape
/// pools each group's tokens into one key.
pub struct CompressorWeights {
    pub ratio: usize,
    pub wkv: DevicePtr,
    pub wgate: Option<DevicePtr>,
    pub norm: DevicePtr,
}

/// An index source's indexer: the projection of its query heads and the
/// weight each head's score is given.
pub struct IndexerWeights {
    pub wq_b: Fp8Proj,
    /// `[index heads, hidden]` BF16.
    pub head_weights: DevicePtr,
    /// On a layer that also produces the index keys.
    pub key: Option<IndexKeyWeights>,
}

/// What turns a compressed key, before its rotation, into its index key:
/// a BF16 `[128, 512]` projection and the norm after it.
pub struct IndexKeyWeights {
    pub wk: DevicePtr,
    pub norm: DevicePtr,
}

pub struct MoeWeights {
    pub norm: DevicePtr,
    /// `[experts, hidden]` BF16.
    pub gate: DevicePtr,
    /// `[experts]` FP32.
    pub bias: DevicePtr,
    /// `[experts]` FP32 routing bias for image-span tokens (`noaux_tc_for_vl`).
    pub bias_vl: Option<DevicePtr>,
    /// Every routed expert, a part at a time.
    pub experts: [Option<ExpertSlab>; PARTS],
    /// The shared expert: w1/w3 are row-split, w2 is column-split to match
    /// each rank's local intermediate slice (eliminating the MoE inner gather).
    pub shared_w1: Fp8Proj,
    pub shared_w3: Fp8Proj,
    pub shared_w2: Parted,
}

pub struct BlockWeights {
    pub hc_attn: HcSite,
    pub hc_ffn: HcSite,
    pub attn: AttentionWeights,
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub moe: MoeWeights,
    /// SM121 L1-tiled FP8 decode weights (`None` when `ATLAS_DSV41_NO_L3=1`).
    pub l1: Option<BlockL1>,
}

pub(super) fn tensor(store: &WeightStore, name: &str, dtype: WeightDtype) -> Result<DevicePtr> {
    let t = store.get(name)?;
    ensure!(
        t.dtype == dtype,
        "{name}: {:?}, expected {dtype:?}",
        t.dtype
    );
    Ok(t.ptr)
}

pub(super) fn fp8(store: &WeightStore, gpu: &dyn GpuBackend, prefix: &str) -> Result<Fp8Proj> {
    let weight = store.get(&format!("{prefix}.weight"))?;
    let scale = store.get(&format!("{prefix}.scale"))?;
    ensure!(
        weight.dtype == WeightDtype::FP8E4M3
            && scale.dtype == WeightDtype::FP8E8M0
            && weight.shape.len() == 2,
        "{prefix}: {:?} {:?} with {:?} scales is not block-scaled FP8",
        weight.dtype,
        weight.shape,
        scale.dtype
    );
    let (n, k) = (weight.shape[0], weight.shape[1]);
    let mut grid = vec![0u8; scale.num_elements()];
    gpu.copy_d2h(scale.ptr, &mut grid)?;
    store.reclaim(gpu, &format!("{prefix}.scale"))?;
    let rows = fp8_block_scales_to_rows(&grid, n, k).with_context(|| prefix.to_string())?;
    let scales = gpu.alloc(rows.len())?;
    gpu.copy_h2d(&rows, scales)?;
    Ok(Fp8Proj {
        w: Mxfp8Weight {
            data: weight.ptr,
            scales,
            tiled: false,
        },
        n,
        k,
    })
}

/// Keep rows `range` of an already-loaded whole FP8 projection, freeing the
/// store's weight tensor and the whole expanded scales. The returned
/// [`Fp8Proj`] is still addressed in whole-matrix row coordinates (`rows_from`).
fn slice_fp8_held_rows(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    prefix: &str,
    whole: Fp8Proj,
    range: Range<usize>,
) -> Result<Fp8Proj> {
    if range.start == 0 && range.end == whole.n {
        return Ok(whole);
    }
    let (n, k) = (whole.n, whole.k);
    ensure!(
        range.end <= n && !range.is_empty(),
        "{prefix}: held rows {range:?} out of {n}"
    );
    let (first, rows) = (range.start, range.len());
    let keep = |from: DevicePtr, width: usize| -> Result<DevicePtr> {
        let (kept, before) = (gpu.alloc(rows * width)?, (first * width) as u64);
        gpu.copy_d2d(from.offset(first * width), kept, rows * width)?;
        ensure!(kept.0 >= before, "{prefix}: a part below its own start");
        Ok(DevicePtr(kept.0 - before))
    };
    let (data, scales) = (keep(whole.w.data, k)?, keep(whole.w.scales, k / 32)?);
    store.reclaim(gpu, &format!("{prefix}.weight"))?;
    gpu.free(whole.w.scales)?;
    Ok(Fp8Proj {
        w: Mxfp8Weight {
            data,
            scales,
            tiled: false,
        },
        n,
        k,
    })
}

/// [`fp8`] keeping only rows `range` (supporting uneven splits like `16/24/24`
/// attention heads on 3 ranks).
pub(super) fn fp8_held_range(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    prefix: &str,
    range: Range<usize>,
) -> Result<Fp8Proj> {
    let whole = fp8(store, gpu, prefix)?;
    slice_fp8_held_rows(store, gpu, prefix, whole, range)
}

/// [`fp8`] of a projection whose rows this rank computes an even `held` slice
/// of (`held.count / held.total`): keeps only the held rows and reclaims the
/// rest.
pub(super) fn fp8_held(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    prefix: &str,
    held: Held,
) -> Result<Fp8Proj> {
    let whole = fp8(store, gpu, prefix)?;
    if held.is_whole() {
        return Ok(whole);
    }
    ensure!(
        whole.n.is_multiple_of(held.total),
        "{prefix}: {} rows do not split in {} parts",
        whole.n,
        held.total
    );
    let range = held.held_even_range(whole.n);
    slice_fp8_held_rows(store, gpu, prefix, whole, range)
}

/// Part `part` of the rows of a whole FP8 projection: a quarter of its
/// output (`PARTS = 4`).
pub fn row_part(whole: &Fp8Proj, part: usize) -> Slice {
    whole.rows_from(part * whole.n / PARTS)
}

/// Part `part` of the rows of an evenly-split FP8 projection for `held.total`.
pub fn row_part_held(whole: &Fp8Proj, held: Held, part: usize) -> Slice {
    whole.rows_from(held.even_range(whole.n, part).start)
}

fn hc_site(store: &WeightStore, layer: &str, site: &str) -> Result<HcSite> {
    let part = |name: &str| {
        tensor(
            store,
            &format!("{layer}.hc_{site}_{name}"),
            WeightDtype::FP32,
        )
    };
    Ok(HcSite {
        fn_: part("fn")?,
        scale: part("scale")?,
        base: part("base")?,
    })
}

impl BlockWeights {
    /// Free the parts this made for itself: the routed experts and wo_b's
    /// columns. The rest belongs to the store it was loaded from.
    pub fn free_parts(&self, gpu: &dyn GpuBackend) -> Result<()> {
        free_columns(gpu, &self.attn.wo_b_columns)?;
        free_columns(gpu, &self.moe.shared_w2)?;
        for slab in self.moe.experts.iter().flatten() {
            gpu.free(slab.base)?;
            if !slab.scale_code.is_null() {
                gpu.free(slab.scale_code)?;
            }
            if !slab.scale_exc.is_null() {
                gpu.free(slab.scale_exc)?;
            }
        }
        if let Some(l1) = &self.l1 {
            l1.free(gpu)?;
        }
        Ok(())
    }

    /// Layer `index` from `store`. `compress_ratio` is the layer's ratio when
    /// it produces compressed keys itself, 0 otherwise; `index_source` says
    /// it runs an indexer. `held` are the parts this rank computes,
    /// `wo_b_whole` keeps every part of wo_b's rows
    /// ([`AttentionWeights::wo_b_whole`]), and `experts` says whether to load
    /// the routed experts at all (a test of the attention alone leaves them
    /// out).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        kernels: &PartKernels,
        shape: &Shape,
        index: usize,
        compress_ratio: usize,
        index_source: bool,
        held: Held,
        wo_b_whole: bool,
        experts: bool,
        stream: u64,
    ) -> Result<Self> {
        let layer = format!("layers.{index}");
        Self::load_named(
            store,
            gpu,
            kernels,
            shape,
            &layer,
            compress_ratio,
            index_source,
            held,
            wo_b_whole,
            experts,
            stream,
        )
    }

    /// [`Self::load`] of the block whose tensors are named `layer.*`: a
    /// decoder layer, or a draft stage (`mtp.N`), which is a block with
    /// fewer experts and no compressed keys.
    #[allow(clippy::too_many_arguments)]
    pub fn load_named(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        kernels: &PartKernels,
        shape: &Shape,
        layer: &str,
        compress_ratio: usize,
        index_source: bool,
        held: Held,
        wo_b_whole: bool,
        experts: bool,
        stream: u64,
    ) -> Result<Self> {
        let bf16 = |name: &str| tensor(store, &format!("{layer}.{name}"), WeightDtype::BF16);
        let enc_cqsp64 = wo_b_whole
            && !held.is_whole()
            && !super::cqsp64::disabled_by_env()
            && gpu.ships_kernel("dsv41_prefill_cqsp64", "dsv41_cqsp64_attn_csa2");
        let wo_b_prefix = format!("{layer}.attn.wo_b");
        let wo_b_src = fp8(store, gpu, &wo_b_prefix)?;
        let wo_b_columns = columns_ranges(
            gpu,
            kernels,
            &wo_b_src,
            held,
            |part| {
                let g = held.group_range(shape.o_groups, part);
                g.start * shape.o_rank..g.end * shape.o_rank
            },
            stream,
        )?;
        let wo_b = if wo_b_whole || held.is_whole() {
            wo_b_src
        } else if held.is_three() {
            // On 3-rank decoder/draft layers (`!wo_b_whole`), attention output
            // always runs through `wo_b_columns` + ReduceScatter/AllReduce, so
            // row-split `wo_b` is unused and reclaimed (~42 MiB/layer saved).
            store.reclaim(gpu, &format!("{wo_b_prefix}.weight"))?;
            gpu.free(wo_b_src.w.scales)?;
            Fp8Proj {
                w: Mxfp8Weight {
                    data: DevicePtr::NULL,
                    scales: DevicePtr::NULL,
                    tiled: false,
                },
                n: wo_b_src.n,
                k: wo_b_src.k,
            }
        } else {
            ensure!(
                wo_b_src.n.is_multiple_of(held.total),
                "{wo_b_prefix}: {} rows do not split in {} parts",
                wo_b_src.n,
                held.total
            );
            let range = held.held_even_range(wo_b_src.n);
            slice_fp8_held_rows(store, gpu, &wo_b_prefix, wo_b_src, range)?
        };
        let l3_kernels = L3Kernels::load(gpu)?;
        let qtail = super::l3::tp3_qtail_heads();
        let want_qtail = qtail > 0
            && super::l3::enabled()
            && super::ops::h24_enabled()
            && held.is_three()
            && held.count == 1
            && shape.heads == 64
            && shape.o_groups == 8
            && shape.q_rank.is_multiple_of(64);
        let (wq_b, qtail_l1) = if enc_cqsp64 {
            let whole = fp8(store, gpu, &format!("{layer}.attn.wq_b"))?;
            let qt = if want_qtail && held.first == 0 {
                let r1 = super::l3::alloc_l1_fp8(
                    gpu,
                    &l3_kernels,
                    whole.rows_from((40 - qtail) * HEAD_DIM),
                    qtail * HEAD_DIM,
                    shape.q_rank,
                    stream,
                )?;
                let r2 = super::l3::alloc_l1_fp8(
                    gpu,
                    &l3_kernels,
                    whole.rows_from((64 - qtail) * HEAD_DIM),
                    qtail * HEAD_DIM,
                    shape.q_rank,
                    stream,
                )?;
                Some([r1, r2])
            } else {
                None
            };
            (whole, qt)
        } else if want_qtail && held.first == 0 {
            let prefix = format!("{layer}.attn.wq_b");
            let whole = fp8(store, gpu, &prefix)?;
            let r1 = super::l3::alloc_l1_fp8(
                gpu,
                &l3_kernels,
                whole.rows_from((40 - qtail) * HEAD_DIM),
                qtail * HEAD_DIM,
                shape.q_rank,
                stream,
            )?;
            let r2 = super::l3::alloc_l1_fp8(
                gpu,
                &l3_kernels,
                whole.rows_from((64 - qtail) * HEAD_DIM),
                qtail * HEAD_DIM,
                shape.q_rank,
                stream,
            )?;
            gpu.synchronize(stream)?;
            let h = held.held_heads_range(shape.heads, shape.o_groups);
            let sliced = slice_fp8_held_rows(
                store,
                gpu,
                &prefix,
                whole,
                h.start * HEAD_DIM..h.end * HEAD_DIM,
            )?;
            (sliced, Some([r1, r2]))
        } else {
            let h = held.held_heads_range(shape.heads, shape.o_groups);
            (
                fp8_held_range(
                    store,
                    gpu,
                    &format!("{layer}.attn.wq_b"),
                    h.start * HEAD_DIM..h.end * HEAD_DIM,
                )?,
                None,
            )
        };
        let attn = AttentionWeights {
            norm: bf16("attn_norm.weight")?,
            q_norm: bf16("attn.q_norm.weight")?,
            kv_norm: bf16("attn.kv_norm.weight")?,
            wq_a: fp8(store, gpu, &format!("{layer}.attn.wq_a"))?,
            wq_b,
            wkv: fp8(store, gpu, &format!("{layer}.attn.wkv"))?,
            wo_a: match enc_cqsp64 {
                true => fp8(store, gpu, &format!("{layer}.attn.wo_a"))?,
                false => {
                    let g = held.held_group_range(shape.o_groups);
                    fp8_held_range(
                        store,
                        gpu,
                        &format!("{layer}.attn.wo_a"),
                        g.start * shape.o_rank..g.end * shape.o_rank,
                    )?
                }
            },
            wo_b_columns,
            wo_b,
            wo_b_whole: wo_b_whole || held.is_whole(),
            enc_cqsp64,
            sink: tensor(store, &format!("{layer}.attn.attn_sink"), WeightDtype::FP32)?,
        };
        let compressor = match compress_ratio {
            0 => None,
            ratio => Some(CompressorWeights {
                ratio,
                wkv: bf16("attn.compressor.wkv.weight")?,
                wgate: match ratio {
                    1 => None,
                    _ => Some(bf16("attn.compressor.wgate.weight")?),
                },
                norm: bf16("attn.compressor.norm.weight")?,
            }),
        };
        let indexer = match index_source {
            false => None,
            true => Some(IndexerWeights {
                wq_b: fp8(store, gpu, &format!("{layer}.attn.indexer.wq_b"))?,
                head_weights: bf16("attn.indexer.weights_proj.weight")?,
                key: match compress_ratio {
                    0 => None,
                    _ => Some(IndexKeyWeights {
                        wk: bf16("attn.indexer.wk.weight")?,
                        norm: bf16("attn.indexer.k_norm.weight")?,
                    }),
                },
            }),
        };
        let moe = MoeWeights {
            norm: bf16("ffn_norm.weight")?,
            gate: bf16("ffn.gate.weight")?,
            bias: tensor(store, &format!("{layer}.ffn.gate.bias"), WeightDtype::FP32)?,
            bias_vl: {
                let name = format!("{layer}.ffn.gate.bias_vl");
                if store.contains(&name) {
                    Some(tensor(store, &name, WeightDtype::FP32)?)
                } else {
                    None
                }
            },
            experts: {
                let mut slabs = [None; PARTS];
                for part in held.range().filter(|_| experts) {
                    slabs[part] = Some(expert_slab(
                        store,
                        gpu,
                        kernels,
                        &l3_kernels,
                        shape,
                        layer,
                        part,
                        held.total,
                        stream,
                    )?);
                }
                // The slabs hold this rank's part of every expert, and
                // nothing else reads them: a store that had them whole on
                // the device (a rank alone, or a draft stage's) lets them go.
                if experts {
                    release_experts(store, gpu, layer, shape.experts)?;
                }
                slabs
            },
            shared_w1: fp8_held(store, gpu, &format!("{layer}.ffn.shared_experts.w1"), held)?,
            shared_w3: fp8_held(store, gpu, &format!("{layer}.ffn.shared_experts.w3"), held)?,
            shared_w2: {
                let name = format!("{layer}.ffn.shared_experts.w2");
                let cols = fp8_columns_ranges(
                    store,
                    gpu,
                    kernels,
                    &name,
                    held,
                    |part| held.even_range(shape.inter, part),
                    stream,
                )?;
                store.reclaim(gpu, &format!("{name}.weight"))?;
                cols
            },
        };
        let l1 = BlockL1::build(
            gpu,
            &l3_kernels,
            shape,
            held,
            &attn,
            indexer.as_ref(),
            &moe,
            !layer.starts_with("mtp."),
            if want_qtail { qtail } else { 0 },
            qtail_l1,
            stream,
        )?;
        Ok(Self {
            hc_attn: hc_site(store, layer, "attn")?,
            hc_ffn: hc_site(store, layer, "ffn")?,
            attn,
            compressor,
            indexer,
            moe,
            l1,
        })
    }
}
