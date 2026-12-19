// SPDX-License-Identifier: AGPL-3.0-only

//! Shared by the V4.1 GPU tests: the backend on this build's kernel target,
//! host <-> device copies, and the reference recording.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::{Block, Candidates, Shared};
use super::cache_recipe::rope_freqs;
use super::hc::HcShape;
use super::shape::Shape;
use super::weights::BlockWeights;
use crate::weight_map::test_checkpoint::{read_checkpoint_tensor, read_safetensors_tensor};
use crate::weight_map::{Mxfp8Weight, fp8_block_scales_to_rows};

/// The 1017 release's block.
pub(crate) const SHAPE: Shape = Shape {
    hidden: 5120,
    heads: 64,
    q_rank: 1280,
    o_groups: 8,
    o_rank: 1024,
    rope: 64,
    inter: 2304,
    experts: 384,
    top_k: 6,
    route_scale: 1.5,
    swiglu_limit: 10.0,
    norm_eps: 1e-20,
    index_topk: 512,
    index_heads: 32,
    candidate_blocks: 2048,
    candidate_block_size: 8,
    image_token_id: 0,
    hc: HcShape {
        hidden: 5120,
        copies: 4,
        sinkhorn_iters: 20,
        norm_eps: 1e-20,
        hc_eps: 1e-6,
    },
};

/// What a layer of the 1017 release does for the layers after it (the
/// release's `config.json`).
pub(crate) struct Role {
    /// 0: the layer attends over its window only.
    pub(crate) ratio: usize,
    /// It compresses keys and makes index keys; otherwise it reads those of
    /// layer `keys_from`.
    pub(crate) key_source: bool,
    pub(crate) keys_from: usize,
    /// It runs an indexer; otherwise it reads the positions a layer below
    /// chose.
    pub(crate) index_source: bool,
    pub(crate) candidates: Candidates,
}

impl Role {
    /// The ratio `SeqState` and `BlockWeights` take: the layer's own, if it
    /// compresses keys itself.
    pub(crate) fn compresses(&self) -> usize {
        if self.key_source { self.ratio } else { 0 }
    }
}

pub(crate) fn role(layer: usize) -> Role {
    const KEY_SOURCES: [usize; 4] = [2, 8, 14, 20];
    const INDEX_SOURCES: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
    const CANDIDATE_SOURCE: usize = 20;
    let index_source = INDEX_SOURCES.contains(&layer);
    Role {
        ratio: match layer {
            0 | 1 => 0,
            2..=19 => 2,
            _ => 1,
        },
        key_source: KEY_SOURCES.contains(&layer),
        keys_from: KEY_SOURCES
            .iter()
            .copied()
            .rfind(|&s| s <= layer)
            .unwrap_or(0),
        index_source,
        candidates: match layer {
            CANDIDATE_SOURCE => Candidates::Source,
            _ if index_source && layer > CANDIDATE_SOURCE => Candidates::Reader,
            _ => Candidates::None,
        },
    }
}

/// Block `layer` of the release as its role has it, without or with its
/// routed experts, and the store its weights sit in.
pub(crate) fn block(
    gpu: &dyn GpuBackend,
    layer: usize,
    experts: bool,
    shared: Shared,
) -> Result<(Block, spark_runtime::weights::WeightStore)> {
    let role = role(layer);
    let store = layer_store(gpu, layer, experts)?;
    let ladder = match role.ratio {
        0 => rope_freqs(SHAPE.rope, 0, 10_000.0, 16.0, 32.0, 1.0),
        _ => compressed_ladder(),
    };
    let block = Block {
        index: layer,
        ratio: role.ratio,
        candidates: role.candidates,
        freqs: upload(gpu, &le_bytes(&ladder, f32::to_le_bytes))?,
        weights: BlockWeights::load(
            &store,
            gpu,
            &shared.kernels.parts,
            &SHAPE,
            layer,
            role.compresses(),
            role.index_source,
            shared.held,
            false,
            experts,
            gpu.default_stream(),
        )?,
        gemm: None,
        tensor_cores: false,
        shared,
        attn_l2pf: [(DevicePtr::NULL, 0); 4],
        ffn_l2pf: [(DevicePtr::NULL, 0); 4],
        next_l2pf: [(DevicePtr::NULL, 0); 4],
    };
    Ok((block, store))
}

/// Free every tensor of a test's store.
pub(crate) fn free_store(
    gpu: &dyn GpuBackend,
    store: &spark_runtime::weights::WeightStore,
) -> Result<()> {
    let names: Vec<String> = store.names().map(str::to_owned).collect();
    names.iter().try_for_each(|name| store.reclaim(gpu, name))
}

/// The compressed keys and index keys DeepSeek's key source left after the
/// whole prompt, `(keys, index keys)`: what a layer that makes its own is
/// compared with, and what a layer that reads them is handed.
pub(crate) fn source_keys(rec: &Recording, role: &Role) -> Result<(Vec<u8>, Vec<u8>)> {
    let from = format!("after_decode.L{}.", role.keys_from);
    Ok((
        rec.caches(&format!("{from}compress_kv_cache"))?.1,
        rec.caches(&format!("{from}indexer_k_cache"))?.1,
    ))
}

/// Decode a packed 288B NVFP4 compressed key row back to 512 BF16 bit patterns.
pub(crate) fn decode_kv_fp4_row(row: &[u8]) -> Vec<u16> {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut out = Vec::with_capacity(super::ops::HEAD_DIM);
    for blk in 0..32usize {
        let sc_b = row[256 + blk];
        let sign = ((sc_b >> 7) & 1) != 0;
        let exp = (sc_b >> 3) & 0xF;
        let mant = sc_b & 0x7;
        let mag = if exp == 0 {
            (mant as f32) * 2f32.powi(-9)
        } else {
            (1.0 + (mant as f32) / 8.0) * 2f32.powi(exp as i32 - 7)
        };
        let sc = if sign { -mag } else { mag };
        for i in 0..8usize {
            let byte = row[blk * 8 + i];
            for nib in [byte & 0xF, byte >> 4] {
                let v = LUT[(nib & 7) as usize];
                let f = if (nib & 8) != 0 { -v } else { v } * sc;
                out.push(atlas_core::numeric::f32_to_bf16(f));
            }
        }
    }
    out
}

/// Decode one SoA MXFP4 index-key row (`data [64]`, `scales [4]`) back to 128 BF16 bits.
pub(crate) fn decode_ik_mxfp4_row(data: &[u8], scales: &[u8]) -> Vec<u16> {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut out = Vec::with_capacity(super::index::INDEX_DIM);
    for blk in 0..4usize {
        let sc_b = scales[blk];
        let sc = if sc_b == 255 {
            0.0
        } else if sc_b == 0 {
            f32::from_bits(0x0040_0000)
        } else {
            f32::from_bits((sc_b as u32) << 23)
        };
        for i in 0..16usize {
            let byte = data[blk * 16 + i];
            for nib in [byte & 0xF, byte >> 4] {
                let v = LUT[(nib & 7) as usize];
                let f = if (nib & 8) != 0 { -v } else { v } * sc;
                out.push(atlas_core::numeric::f32_to_bf16(f));
            }
        }
    }
    out
}

/// Pack `[groups, 512]` BF16 bytes into a GPU `[groups, 288]` NVFP4 buffer.
pub(crate) fn upload_kv_fp4(
    gpu: &dyn GpuBackend,
    pack_kv: spark_runtime::gpu::KernelHandle,
    bf16_bytes: &[u8],
) -> Result<DevicePtr> {
    let groups = bf16_bytes.len() / (super::ops::HEAD_DIM * 2);
    let tmp = upload(gpu, bf16_bytes)?;
    let out = gpu.alloc(groups.max(1) * super::ops::FP4_KV_BYTES)?;
    let stream = gpu.default_stream();
    super::ops::pack_kv_fp4(gpu, pack_kv, tmp, out, groups, stream)?;
    gpu.synchronize(stream)?;
    gpu.free(tmp)?;
    Ok(out)
}

/// Pack `[groups, 128]` BF16 bytes into GPU SoA MXFP4 (`data [groups, 64]`, `scales [groups, 4]`).
pub(crate) fn upload_ik_mxfp4(
    gpu: &dyn GpuBackend,
    pack_ik: spark_runtime::gpu::KernelHandle,
    bf16_bytes: &[u8],
) -> Result<(DevicePtr, DevicePtr)> {
    let groups = bf16_bytes.len() / (super::index::INDEX_DIM * 2);
    let tmp = upload(gpu, bf16_bytes)?;
    let data = gpu.alloc(groups.max(1) * super::ops::IK_DATA_BYTES)?;
    let scales = gpu.alloc(groups.max(1) * super::ops::IK_SCALE_BYTES)?;
    let stream = gpu.default_stream();
    super::ops::pack_ik_mxfp4(gpu, pack_ik, tmp, data, scales, groups, stream)?;
    gpu.synchronize(stream)?;
    gpu.free(tmp)?;
    Ok((data, scales))
}

/// Row 0 of the block's handoff as DeepSeek's layers below left it: the key
/// source's keys, for a layer that reads them.
pub(crate) fn hand_keys(
    gpu: &dyn GpuBackend,
    block: &Block,
    role: &Role,
    keys: &[u8],
    index_keys: &[u8],
) -> Result<()> {
    let mut handoff = block.shared.handoff.lock().expect("handoff");
    handoff.rows.clear();
    handoff.rows.resize_with(1, Default::default);
    if !role.key_source {
        let k = &block.shared.kernels.cache;
        handoff.rows[0].compressed = upload_kv_fp4(gpu, k.pack_kv_fp4, keys)?;
        let (ik_d, ik_s) = upload_ik_mxfp4(gpu, k.pack_ik_mxfp4, index_keys)?;
        handoff.rows[0].index_keys_data = ik_d;
        handoff.rows[0].index_keys_scales = ik_s;
    }
    Ok(())
}

/// Before a token: the positions DeepSeek's index source chose for it, for
/// a layer that reads them, and every position a candidate (2,048 blocks of
/// 8 hold every position of the recorded prompt).
pub(crate) fn hand_choice(block: &Block, role: &Role, theirs: &[i32], visible: usize) {
    let mut handoff = block.shared.handoff.lock().expect("handoff");
    if !role.index_source {
        handoff.rows[0].chosen = theirs.to_vec();
    }
    if role.candidates == Candidates::Reader {
        handoff.rows[0].candidates = vec![true; visible];
    }
}

/// The compressed positions of a recorded attention index row: the columns
/// after the window's, -1 for none, the rest `offset` up.
pub(crate) fn chosen(row: &[u8], offset: i32) -> Vec<i32> {
    row[super::cache_recipe::WINDOW * 4..]
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .filter(|&i| i >= 0)
        .map(|i| i - offset)
        .collect()
}

/// The rotary ladder of a layer that reads compressed keys.
pub(crate) fn compressed_ladder() -> Vec<f32> {
    rope_freqs(SHAPE.rope, 65536, 160_000.0, 16.0, 32.0, 1.0)
}

pub(crate) fn backend() -> Result<&'static AtlasCudaBackend> {
    static GPU: std::sync::OnceLock<AtlasCudaBackend> = std::sync::OnceLock::new();
    if GPU.get().is_none() {
        let gpu =
            AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules()).context("CUDA backend")?;
        let _ = GPU.set(gpu);
    }
    let gpu = GPU.get().expect("set above");
    gpu.bind_to_thread()?;
    Ok(gpu)
}

pub(crate) fn upload(gpu: &dyn GpuBackend, bytes: &[u8]) -> Result<DevicePtr> {
    let p = gpu.alloc(bytes.len().max(1))?;
    gpu.copy_h2d(bytes, p)?;
    Ok(p)
}

pub(crate) fn bf16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub(crate) fn le_bytes<T: Copy, const N: usize>(
    values: &[T],
    le: impl Fn(T) -> [u8; N],
) -> Vec<u8> {
    values.iter().flat_map(|&v| le(v)).collect()
}

/// `values` BF16 values at `p`, once everything queued has run.
pub(crate) fn download(gpu: &dyn GpuBackend, p: DevicePtr, values: usize) -> Result<Vec<u16>> {
    gpu.synchronize(gpu.default_stream())?;
    let mut b = vec![0u8; values * 2];
    gpu.copy_d2h(p, &mut b)?;
    Ok(bf16s(&b))
}

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// BF16 values spread over many binades, as activations are.
pub(crate) fn activations(rng: &mut Rng, n: usize) -> Vec<u16> {
    (0..n)
        .map(|_| {
            let r = rng.next();
            let mantissa = (r & 0x7f) as u16;
            let exponent = 112 + ((r >> 8) % 20) as u16; // 2^-15 .. 2^4
            let sign = ((r >> 16) & 1) as u16;
            sign << 15 | exponent << 7 | mantissa
        })
        .collect()
}

/// The reference recording at `ATLAS_DSV41_REC`: three layers in one set of
/// files (`sparkseek/results/2026-11-15-reference-layers`), or the
/// full-depth one, which keeps a set of files per layer.
pub(crate) struct Recording {
    dir: PathBuf,
    pub(crate) prefill: usize,
    pub(crate) decode: usize,
}

impl Recording {
    pub(crate) fn open() -> Result<Self> {
        let dir: PathBuf = std::env::var("ATLAS_DSV41_REC")
            .context("ATLAS_DSV41_REC=<recording dir>")?
            .into();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
        let count =
            |key: &str| Ok::<_, anyhow::Error>(meta[key].as_u64().context("meta")? as usize);
        Ok(Self {
            prefill: count("prefill")?,
            decode: count("decode")?,
            dir,
        })
    }

    /// The file of part `part` (`prefill`, `decode`, `caches`) that holds
    /// layer `layer`'s tensors.
    fn file(&self, part: &str, layer: &str) -> String {
        let number = layer.trim_start_matches('L');
        match number.parse::<usize>() {
            Ok(n)
                if self
                    .dir
                    .join(format!("L{n:02}_{part}.safetensors"))
                    .exists() =>
            {
                format!("L{n:02}_{part}.safetensors")
            }
            _ => format!("A_{part}.safetensors"),
        }
    }

    /// `(shape, bytes)` of a tensor of run A's prefill, e.g. `L2.attn_in`.
    pub(crate) fn prefill(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let layer = name.split('.').next().unwrap_or_default();
        self.tensor(&self.file("prefill", layer), name)
    }

    /// `(shape, bytes)` of a tensor of the index replay of run A
    /// (`index_replay.py`): `prefill.q`, `decode.score`, ...
    pub(crate) fn index(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        self.tensor("A_index.safetensors", name)
    }

    /// The last recorded layer, and the prefill's stream as it is collapsed
    /// before the head (`[tokens, hidden]` BF16): after layer 39 at full
    /// depth, after layer 2 in the three-layer recording.
    pub(crate) fn final_collapse(&self) -> Result<(usize, Vec<u8>)> {
        let full = "final.safetensors";
        if self.dir.join(full).exists() {
            let (_, bytes) = self.tensor(full, "prefill.final.collapsed")?;
            return Ok((self.layers() - 1, bytes));
        }
        Ok((2, self.prefill("L2.op.hc.final.collapsed")?.1))
    }

    /// `first` and, at full depth, `deeper`: the layers a per-operation
    /// test runs.
    pub(crate) fn sample(&self, first: &[usize], deeper: &[usize]) -> Vec<usize> {
        let held = deeper.iter().filter(|&&layer| layer < self.layers());
        first.iter().chain(held).copied().collect()
    }

    /// How many layers are recorded: 3, or all of them at full depth.
    pub(crate) fn layers(&self) -> usize {
        let held = |n: &usize| {
            self.dir
                .join(format!("L{n:02}_prefill.safetensors"))
                .exists()
        };
        (0..).take_while(held).count().max(3)
    }

    /// `(shape, bytes)` of one of run A's caches, e.g.
    /// `after_prefill.L2.compress_kv_cache`.
    pub(crate) fn caches(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let layer = name.split('.').nth(1).unwrap_or_default();
        self.tensor(&self.file("caches", layer), name)
    }

    /// One of run A's decode steps: steps of one shape were saved stacked,
    /// others one by one.
    pub(crate) fn step(&self, name: &str, step: usize) -> Result<(Vec<usize>, Vec<u8>)> {
        let file = self.file("decode", name.split('.').next().unwrap_or_default());
        if let Ok((shape, bytes)) = self.tensor(&file, name) {
            let each = bytes.len() / self.decode;
            let bytes = bytes[step * each..(step + 1) * each].to_vec();
            return Ok((shape[1..].to_vec(), bytes));
        }
        self.tensor(&file, &format!("{name}.{step}"))
    }

    fn tensor(&self, file: &str, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let (_, shape, bytes) = read_safetensors_tensor(&self.dir.join(file), name)?;
        Ok((shape, bytes))
    }
}

/// Rows `picks` of a recorded `[.., rows, width]` tensor.
pub(crate) fn rows_of(all: &[u8], width: usize, picks: &[usize]) -> Vec<u8> {
    picks
        .iter()
        .flat_map(|&row| all[row * width * 2..(row + 1) * width * 2].iter().copied())
        .collect()
}

/// How close `got` is to the recorded `want`: the share of BF16 values equal,
/// and the relative L2 distance.
pub(crate) fn closeness(got: &[u16], want: &[u16]) -> (f64, f64) {
    let value = |bits: u16| f64::from(crate::layers::deepseek_v41::cache_recipe::bf16_to_f32(bits));
    let same = got.iter().zip(want).filter(|(a, b)| a == b).count();
    let (mut diff, mut norm) = (0.0, 0.0);
    for (&a, &b) in got.iter().zip(want) {
        diff += (value(a) - value(b)).powi(2);
        norm += value(b).powi(2);
    }
    (same as f64 / got.len() as f64, (diff / norm).sqrt())
}

/// Prefill rows spread over the prompt.
pub(crate) fn picks(rec: &Recording, count: usize) -> Vec<usize> {
    (0..count)
        .map(|i| i * (rec.prefill - 1) / (count - 1))
        .collect()
}

pub(crate) fn checkpoint() -> Result<String> {
    std::env::var("ATLAS_DSV41_CKPT").context("ATLAS_DSV41_CKPT=<checkpoint dir>")
}

/// An FP8 projection of the release, with its 32 x 32 block scales repeated
/// into the per-row layout the MXFP8 tiers read. `(weight, n, k)`.
pub(crate) fn load_fp8(gpu: &dyn GpuBackend, prefix: &str) -> Result<(Mxfp8Weight, usize, usize)> {
    let ckpt = checkpoint()?;
    let (dtype, shape, values) =
        read_checkpoint_tensor(Path::new(&ckpt), &format!("{prefix}.weight"))?;
    let (_, _, grid) = read_checkpoint_tensor(Path::new(&ckpt), &format!("{prefix}.scale"))?;
    anyhow::ensure!(dtype == "F8_E4M3", "{prefix}: {dtype}");
    let (n, k) = (shape[0], shape[1]);
    let w = Mxfp8Weight {
        data: upload(gpu, &values)?,
        scales: upload(gpu, &fp8_block_scales_to_rows(&grid, n, k)?)?,
        tiled: false,
    };
    Ok((w, n, k))
}

/// Every tensor of layer `layer` that sits in the layer's own shard of the
/// checkpoint, uploaded into a store; the routed experts, most of the
/// layer, only with `experts`. (An Engram layer's table and projection are
/// in another shard and are not loaded.)
pub(crate) fn layer_store(
    gpu: &dyn GpuBackend,
    layer: usize,
    experts: bool,
) -> Result<spark_runtime::weights::WeightStore> {
    use std::io::{Read, Seek, SeekFrom};

    use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

    let dir = checkpoint()?;
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(
        Path::new(&dir).join("model.safetensors.index.json"),
    )?)?;
    let prefix = format!("layers.{layer}.");
    let shard = index["weight_map"][format!("{prefix}attn_norm.weight")]
        .as_str()
        .context("layer not in the index")?;
    let mut f = std::fs::File::open(Path::new(&dir).join(shard))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header)?;
    let header: serde_json::Value = serde_json::from_slice(&header)?;
    let mut map = std::collections::HashMap::new();
    for (name, t) in header.as_object().context("header")? {
        if !name.starts_with(&prefix) || (!experts && name.contains(".ffn.experts.")) {
            continue;
        }
        let [lo, hi]: [u64; 2] = serde_json::from_value(t["data_offsets"].clone())?;
        f.seek(SeekFrom::Start(8 + len + lo))?;
        let mut data = vec![0u8; (hi - lo) as usize];
        f.read_exact(&mut data)?;
        map.insert(
            name.clone(),
            WeightTensor {
                ptr: upload(gpu, &data)?,
                shape: serde_json::from_value(t["shape"].clone())?,
                dtype: WeightDtype::from_safetensors_str(t["dtype"].as_str().unwrap_or(""))?,
            },
        );
    }
    Ok(WeightStore::from_map(map))
}
