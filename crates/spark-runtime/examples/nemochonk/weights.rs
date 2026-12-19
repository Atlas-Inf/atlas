// SPDX-License-Identifier: AGPL-3.0-only
//! Shape-checked consolidated checkpoint router. Coalesce 57,344 expert
//! fragments directly into final GPU storage. Never materialize BF16 experts.
use super::*;
mod quant;
use memmap2::MmapOptions;
use quant::{finalize_mx, pack_mx, quantize_mxfp8, quantize_nv4_mse};
use safetensors::{Dtype, SafeTensors};
use std::{collections::HashMap, fs::File, path::Path};
pub struct Weights {
    pub(self) ptrs: HashMap<String, P>,
    pub mx: HashMap<String, P>,
    pub dense: HashMap<String, P>,
    pub nv4: HashMap<String, P>,
    pub tiled: bool,
    pub fp8: HashMap<String, (P, P)>,
    pub(self) shapes: HashMap<String, (usize, usize)>,
}
struct Slot {
    base: P,
    addr: P,
    dtype: Dtype,
    dims: Vec<usize>,
}
struct Loader<'a> {
    gpu: &'a dyn GpuBackend,
    slots: HashMap<String, Slot>,
    weights: Weights,
}
impl Loader<'_> {
    fn add(&mut self, k: &str, d: Dtype, shape: &[usize]) -> Result<()> {
        let size = shape.iter().product::<usize>()
            * match d {
                Dtype::BF16 => 2,
                Dtype::F32 => 4,
                Dtype::U8 => 1,
                _ => bail!("dtype"),
            };
        let addr = self.gpu.alloc(size)?;
        ensure!(
            self.weights.ptrs.insert(k.into(), addr).is_none(),
            "duplicate {k}"
        );
        self.slots.insert(
            k.into(),
            Slot {
                base: addr,
                addr,
                dtype: d,
                dims: shape.into(),
            },
        );
        Ok(())
    }
    fn bf(&mut self, k: &str, shape: &[usize]) -> Result<()> {
        self.add(k, Dtype::BF16, shape)
    }
    fn linear(&mut self, base: &str, n: usize, k: usize, mx: bool) -> Result<()> {
        self.weights.shapes.insert(format!("{base}.weight"), (n, k));
        self.bf(&format!("{base}.weight"), &[n, k])?;
        if mx {
            self.add(&format!("{base}.qscale_weight"), Dtype::F32, &[n, k / 32])?;
        }
        Ok(())
    }
    fn block(&mut self, b: &Block, draft: bool) -> Result<()> {
        let a = if draft {
            "mtp_layers.0".to_string()
        } else {
            format!("layers.{}", b.idx)
        };
        let f = if draft {
            a.clone()
        } else {
            format!("layers.{}", b.ffn_key())
        };
        for (base, kind) in [(&a, "attention"), (&f, "ffn")] {
            if kind == "ffn" && b.ffn.is_none() {
                continue;
            }
            if !draft {
                for suffix in [
                    "reader.read_logit",
                    "writer.write_logit",
                    "writer.discount.retention_logit",
                ] {
                    self.bf(&format!("{base}.{kind}_connection.{suffix}"), &[3])?;
                }
            }
            self.bf(&format!("{base}.{kind}_norm.weight"), &[3072])?;
        }
        let att = format!("{a}.attention");
        if b.sparse {
            for (name, n, k) in [
                ("wq", 4096, 3072),
                ("wk", 256, 3072),
                ("wv", 256, 3072),
                ("wo", 3072, 4096),
                ("indexer.wq_b", 512, 3072),
            ] {
                self.linear(&format!("{att}.{name}"), n, k, true)?;
            }
            for (name, n) in [("q_input_norm", 3072), ("k_norm", 128)] {
                for s in ["weight", "bias"] {
                    self.bf(&format!("{att}.indexer.{name}.{s}"), &[n])?;
                }
            }
            self.linear(&format!("{att}.indexer.wk"), 128, 3072, false)?;
            self.linear(&format!("{att}.indexer.weights_proj"), 4, 3072, false)?;
        } else {
            for (name, n) in [("q", 3072), ("k", 9216), ("v", 4608)] {
                self.linear(&format!("{att}.w{name}"), n, 3072, false)?;
                self.bf(&format!("{att}.{name}_conv1d.weight"), &[n, 4])?;
            }
            for (name, n, k) in [
                ("wo_gate", 1536, 3072),
                ("wo", 3072, 1536),
                ("w_decay", 24, 3072),
                ("w_beta", 72, 3072),
            ] {
                self.linear(&format!("{att}.{name}"), n, k, false)?;
            }
            for name in ["A_log", "dt_bias"] {
                self.bf(&format!("{att}.decay.{name}"), &[24])?;
            }
            self.bf(&format!("{att}.o_norm.weight"), &[1536])?;
        }
        if b.ffn == Some(b'-') {
            self.linear(&format!("{f}.ffn.ffn.w1"), 12288, 3072, true)?;
            self.linear(&format!("{f}.ffn.ffn.w2"), 3072, 12288, true)?;
        } else if b.ffn == Some(b'E') {
            if !draft {
                self.bf(&format!("{f}.shortcut_moe_reader.read_logit"), &[3])?;
            }
            self.bf(&format!("{f}.shortcut_moe_pre_norm.weight"), &[3072])?;
            self.bf(&format!("{f}.routed_expert_norm.weight"), &[768])?;
            self.add(&format!("{f}.router_biases"), Dtype::F32, &[512])?;
            for (key, n, k) in [
                ("gate", 512, 3072),
                ("routed_expert_down_proj", 768, 3072),
                ("routed_expert_up_proj", 3072, 768),
                ("shared_experts.w1", 4096, 3072),
                ("shared_experts.w2", 3072, 4096),
            ] {
                self.linear(&format!("{f}.{key}"), n, k, key.starts_with("shared"))?;
            }
            for (proj, n, k) in [("w1", 4096, 768), ("w2", 768, 4096)] {
                for (suffix, stride) in [("weight", k / 2), ("weight_scale", k / 32)] {
                    let addr = self.gpu.alloc(512 * n * stride)?;
                    self.weights
                        .ptrs
                        .insert(format!("{f}.experts.{proj}.{suffix}"), addr);
                    for e in 0..512 {
                        self.slots.insert(
                            format!("{f}.experts.{e}.{proj}.{suffix}"),
                            Slot {
                                base: addr,
                                addr: addr.offset(e * n * stride),
                                dtype: Dtype::U8,
                                dims: vec![n, stride],
                            },
                        );
                    }
                }
            }
        }
        Ok(())
    }
    fn upload(&mut self, path: &Path) -> Result<()> {
        let f = File::open(path)?;
        // SAFETY: release shards are immutable throughout a run. Never map writable.
        let data = unsafe { MmapOptions::new().map(&f)? };
        let tensors = SafeTensors::deserialize(&data)?;
        let mut chunks = Vec::new();
        for name in tensors.names() {
            let key: &str = name;
            if let Some(slot) = self.slots.remove(key) {
                let v = tensors.tensor(key)?;
                ensure!(
                    v.dtype() == slot.dtype && v.shape() == slot.dims,
                    "unexpected {key}: {:?} {:?}",
                    v.dtype(),
                    v.shape()
                );
                if key.ends_with("qscale_weight") {
                    ensure!(
                        v.data().chunks_exact(4).all(|x| {
                            let f = f32::from_le_bytes(x.try_into().unwrap());
                            f.is_normal() && f > 0. && f.to_bits() & 0x7fffff == 0
                        }),
                        "invalid MX scale in {key}"
                    );
                }
                chunks.push((slot.base.0, slot.addr, v.data()));
            } else if key.starts_with("layers.") {
                bail!("unknown or duplicated trunk tensor {key}");
            }
        }
        #[cfg(target_os = "linux")]
        // SAFETY: advisory prefetch for sequential shard reads.
        unsafe {
            libc::madvise(data.as_ptr() as *mut _, data.len(), libc::MADV_WILLNEED);
        }
        chunks.sort_unstable_by_key(|x| (x.0, x.1.0));
        let mut stage = Vec::with_capacity(64 << 20);
        let mut i = 0;
        while i < chunks.len() {
            let alloc = chunks[i].0;
            let base = chunks[i].1;
            let mut dst_end = base.0 + chunks[i].2.len() as u64;
            let mut j = i + 1;
            while j < chunks.len()
                && chunks[j].0 == alloc
                && chunks[j].1.0 == dst_end
                && (dst_end - base.0) as usize + chunks[j].2.len() <= (64 << 20)
            {
                dst_end += chunks[j].2.len() as u64;
                j += 1;
            }
            if j == i + 1 {
                for (k, chunk) in chunks[i].2.chunks(16 << 20).enumerate() {
                    self.gpu.copy_h2d(chunk, base.offset(k * (16 << 20)))?;
                }
            } else {
                stage.clear();
                for c in &chunks[i..j] {
                    stage.extend_from_slice(c.2);
                }
                self.gpu.copy_h2d(&stage, base)?;
            }
            i = j;
        }
        drop(tensors);
        drop(data);
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: f is open. DONTNEED is advisory and changes no file bytes.
            unsafe {
                libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
        Ok(())
    }
}
const GDP_PROJ: [(&str, usize, usize); 5] = [
    ("wq", 3072, 3072),
    ("wk", 9216, 3072),
    ("wv", 4608, 3072),
    ("wo_gate", 1536, 3072),
    ("wo", 3072, 1536),
];
const ROUTED_PROJ: [(&str, usize, usize); 2] = [
    ("routed_expert_down_proj", 768, 3072),
    ("routed_expert_up_proj", 3072, 768),
];
impl Weights {
    pub fn at(&self, k: &str) -> P {
        self.ptrs[k]
    }
    pub fn load(
        gpu: &dyn GpuBackend,
        root: &Path,
        blocks: &[Block],
        fast: bool,
        turbo: bool,
        draft: bool,
        options: &Schedule,
    ) -> Result<Self> {
        let cfg: serde_json::Value =
            serde_json::from_reader(File::open(root.join("params.json"))?)?;
        ensure!(
            cfg["hybrid_layer_pattern"] == PATTERN
                && cfg["dim"] == 3072
                && cfg["vocab_size"] == VOCAB
                && cfg["gdp"]["num_householder"] == 3
                && cfg["moe"]["router_bias_space"] == "score"
                && cfg["converted"]["PackMxfp4RoutedExperts"] == true,
            "expected Nano MXFP4 Preview"
        );
        let mut l = Loader {
            gpu,
            slots: HashMap::new(),
            weights: Weights {
                ptrs: HashMap::new(),
                mx: HashMap::new(),
                dense: HashMap::new(),
                nv4: HashMap::new(),
                tiled: options.tiled || options.nv4,
                fp8: HashMap::new(),
                shapes: HashMap::new(),
            },
        };
        for name in ["tok_embeddings.weight", "output.weight"] {
            l.bf(name, &[VOCAB as usize, 3072])?;
        }
        l.bf("norm.weight", &[3072])?;
        l.bf("wide_residual_readout.read_logit", &[3])?;
        for b in blocks {
            l.block(b, false)?;
        }
        if draft {
            let b = Block {
                idx: 0,
                sparse: true,
                ffn: Some(b'E'),
            };
            l.block(&b, true)?;
            for name in ["mtp_norm", "mtp_norm_e", "mtp_norm_h"] {
                l.bf(&format!("{name}.weight"), &[3072])?;
            }
            l.linear("mtp_linear", 3072, 6144, true)?;
        }
        let scales: Vec<_> = l
            .slots
            .iter()
            .filter_map(|(key, slot)| {
                key.strip_suffix(".qscale_weight")
                    .map(|k| (k.to_string(), slot.dims.iter().product::<usize>()))
            })
            .collect();
        for i in 1..=4 {
            l.upload(&root.join(format!("consolidated-{i:05}-of-00004.safetensors")))?;
        }
        ensure!(
            l.slots.is_empty(),
            "missing {:?}",
            l.slots.keys().take(4).collect::<Vec<_>>()
        );
        let mut weights = l.weights;
        if options.nv4 {
            // Hybrid Spark mode: sensitive layers + MTP draft keep official MXFP8; 32 GDP layers use MSE-NVFP4.
            let nv4_shared = std::env::var("NANO_NV4_SHARED").as_deref() == Ok("1");
            let nv4_mtp = std::env::var("NANO_NV4_MTP").as_deref() == Ok("1");
            let mut mx_shapes = Vec::new();
            for (base, blocks_cnt) in scales {
                let key = format!("{base}.weight");
                let s = weights
                    .ptrs
                    .remove(&format!("{base}.qscale_weight"))
                    .unwrap();
                if (nv4_mtp && key.starts_with("mtp_"))
                    || (nv4_shared && key.contains(".shared_experts."))
                {
                    let (n, k) = weights.shapes[&key];
                    quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                } else {
                    let count = pack_mx(gpu, &mut weights, key.clone(), s, blocks_cnt)?;
                    mx_shapes.push((key, count));
                }
                gpu.free(s)?;
            }
            for b in blocks {
                if !b.sparse {
                    for (name, n, k) in GDP_PROJ {
                        let key = format!("layers.{}.attention.{name}.weight", b.idx);
                        quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                    }
                }
                if b.ffn == Some(b'E') {
                    let f = b.ffn_key();
                    for (name, n, k) in ROUTED_PROJ {
                        let key = format!("layers.{f}.{name}.weight");
                        quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                        mx_shapes.push((key, n * k));
                    }
                }
            }
            if draft {
                for (name, n, k) in ROUTED_PROJ {
                    let key = format!("mtp_layers.0.{name}.weight");
                    if nv4_mtp {
                        quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                    } else {
                        quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                        mx_shapes.push((key, n * k));
                    }
                }
            }
            finalize_mx(gpu, &mut weights, &mx_shapes, true, true, false)?;
            return Ok(weights);
        }
        let mut shapes = Vec::new();
        for (base, blocks_cnt) in scales {
            let key = format!("{base}.weight");
            let s = weights
                .ptrs
                .remove(&format!("{base}.qscale_weight"))
                .unwrap();
            if fast {
                let count = pack_mx(gpu, &mut weights, key.clone(), s, blocks_cnt)?;
                shapes.push((key, count));
            }
            gpu.free(s)?;
        }
        if turbo {
            for b in blocks.iter().filter(|b| !b.sparse) {
                for (name, n, k) in GDP_PROJ {
                    let key = format!("layers.{}.attention.{name}.weight", b.idx);
                    quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                    shapes.push((key, n * k));
                }
            }
        }
        finalize_mx(
            gpu,
            &mut weights,
            &shapes,
            options.fp8,
            options.tiled,
            options.width > 8,
        )?;
        Ok(weights)
    }
}
