// SPDX-License-Identifier: AGPL-3.0-only
//! Shape-checked consolidated checkpoint router. Coalesce 57,344 expert
//! fragments directly into final GPU storage. Never materialize BF16 experts.
use super::*;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use std::{collections::HashMap, fs::File, path::Path};
pub struct Weights {
    ptrs: HashMap<String, P>,
    pub mx: HashMap<String, P>,
    pub dense: HashMap<String, P>,
    pub nv4: HashMap<String, P>,
    pub tiled: bool,
    pub fp8: HashMap<String, (P, P)>,
    shapes: HashMap<String, (usize, usize)>,
}
struct Slot {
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
                chunks.push((v.data().as_ptr() as usize, slot.addr, v.data()));
            } else if key.starts_with("layers.") {
                bail!("unknown or duplicated trunk tensor {key}");
            }
        }
        chunks.sort_unstable_by_key(|x| x.0);
        for (_, ptr, bytes) in chunks {
            for (i, chunk) in bytes.chunks(16 << 20).enumerate() {
                self.gpu.copy_h2d(chunk, ptr.offset(i * (16 << 20)))?;
            }
        }
        // Release mapped pages before moving to the next shard.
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
                tiled: options.tiled && !options.nv4,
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
            l.block(
                &Block {
                    idx: 0,
                    sparse: true,
                    ffn: Some(b'E'),
                },
                true,
            )?;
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
            for (base, _) in scales {
                gpu.free(
                    weights
                        .ptrs
                        .remove(&format!("{base}.qscale_weight"))
                        .unwrap(),
                )?;
            }
            // Start with the consolidated BF16 data, without an intermediate W8 round.
            let mut dense = Vec::new();
            let mut experts = Vec::new();
            for (key, &(n, k)) in &weights.shapes {
                if n % 128 == 0 && n >= 256 && !key.ends_with(".gate.weight") {
                    dense.push((key.clone(), n, k));
                }
            }
            for (key, &p) in &weights.ptrs {
                if key.ends_with(".weight_scale")
                    && key.contains(".experts.")
                    && options.width > 8
                    && !key.starts_with("mtp_")
                {
                    experts.push((key.clone(), p));
                }
            }
            for (key, n, k) in dense {
                let old = weights.at(&key);
                let w = gpu.alloc(n * k / 2)?;
                let sf = gpu.alloc(n * k / 8)?;
                KernelLaunch::new(
                    gpu,
                    gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4_weight_rne")?,
                )
                .grid([n as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(old)
                .arg_ptr(w)
                .arg_ptr(sf)
                .arg_f32(1. / 256.)
                .arg_u32(n as u32)
                .arg_u32(k as u32)
                .launch(gpu.default_stream())?;
                // GEMV uses row-major scales. Dense GEMM shares the codes
                // and consumes a second, Lt-tiled plane.
                let inner = (k / 16) as u32;
                launch(
                    gpu,
                    "mxfp8_act_quant",
                    "mxfp8_lt_scale_tile",
                    [(n as u32 * inner).div_ceil(256), 1, 1],
                    256,
                    &[sf, sf.offset(n * k / 16)],
                    &[n as u32, inner, inner, inner],
                )?;
                gpu.synchronize(gpu.default_stream())?;
                weights.nv4.insert(key.clone(), sf);
                weights.ptrs.insert(key, w);
                gpu.free(old)?;
            }
            for (key, p) in experts {
                let count = 512 * 4096 * 768 / 32;
                let sf = gpu.alloc(count * 2)?;
                launch(
                    gpu,
                    "nano_w4",
                    "nano_expert_scales",
                    [(count / 256) as u32, 1, 1],
                    256,
                    &[p, sf],
                    &[count as u32],
                )?;
                weights.nv4.insert(key, sf);
            }
            gpu.synchronize(gpu.default_stream())?;
            return Ok(weights);
        }
        let mut shapes = Vec::new();
        for (base, blocks) in scales {
            let key = format!("{base}.weight");
            let scale = format!("{base}.qscale_weight");
            let s = weights.ptrs.remove(&scale).unwrap();
            if fast {
                let old = weights.at(&key);
                let w = gpu.alloc(blocks * 32)?;
                let e = gpu.alloc(blocks)?;
                launch(
                    gpu,
                    "nano",
                    "nano_pack",
                    [blocks.div_ceil(8) as u32, 1, 1],
                    256,
                    &[old, s, w, e],
                    &[(blocks * 32) as u32],
                )?;
                gpu.synchronize(gpu.default_stream())?;
                shapes.push((key.clone(), blocks * 32));
                weights.mx.insert(key.clone(), e);
                weights.ptrs.insert(key, w);
                gpu.free(old)?;
            }
            gpu.free(s)?;
        }
        // Separate opt-in: GDP has no supplied scales. Use the GLM W8A16 packer
        // only for large projections. Keep the decay, beta and routers in BF16.
        if turbo {
            for b in blocks.iter().filter(|b| !b.sparse) {
                for (name, n, k) in [
                    ("wq", 3072, 3072),
                    ("wk", 9216, 3072),
                    ("wv", 4608, 3072),
                    ("wo_gate", 1536, 3072),
                    ("wo", 3072, 1536),
                ] {
                    let key = format!("layers.{}.attention.{name}.weight", b.idx);
                    let old = weights.at(&key);
                    let blocks = n * k / 32;
                    let w = gpu.alloc(n * k)?;
                    let e = gpu.alloc(blocks)?;
                    KernelLaunch::new(gpu, gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?)
                        .grid([blocks.div_ceil(256) as u32, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(old)
                        .arg_ptr(w)
                        .arg_ptr(e)
                        .arg_u64(blocks as u64)
                        .launch(gpu.default_stream())?;
                    gpu.synchronize(gpu.default_stream())?;
                    weights.mx.insert(key.clone(), e);
                    shapes.push((key.clone(), n * k));
                    weights.ptrs.insert(key, w);
                    gpu.free(old)?;
                }
            }
        }
        for (key, count) in shapes {
            let (w, e) = (weights.at(&key), weights.mx[&key]);
            if options.fp8 {
                let (n, k) = weights.shapes[&key];
                let inner = k / 32;
                ensure!(n % 128 == 0 && k % 128 == 0, "unpadded MX shape");
                let sf = gpu.alloc(n * inner)?;
                launch(
                    gpu,
                    "mxfp8_act_quant",
                    "mxfp8_lt_scale_tile",
                    [(n * inner).div_ceil(256) as u32, 1, 1],
                    256,
                    &[e, sf],
                    &[n as u32, inner as u32, inner as u32, inner as u32],
                )?;
                weights.fp8.insert(key.clone(), (w, sf));
            } else if options.width > 8 {
                // Expand from the rounded MXFP8 values to ensure the prefill
                // and decode projections see exactly the same weights.
                let twin = gpu.alloc(2 * count)?;
                launch(
                    gpu,
                    "nano",
                    "nano_expand",
                    [count.div_ceil(256) as u32, 1, 1],
                    256,
                    &[w, e, twin],
                    &[count as u32],
                )?;
                weights.dense.insert(key.clone(), twin);
            }
            if options.tiled {
                let (n, k) = weights.shapes[&key];
                ensure!(n % 16 == 0 && k % 64 == 0, "unsupported MX tile");
                let (wt, et) = (gpu.alloc(count)?, gpu.alloc(count / 32)?);
                launch(
                    gpu,
                    "mxfp8_gemv",
                    "mxfp8_tile16",
                    [(count / 32).div_ceil(256) as u32, 1, 1],
                    256,
                    &[w, e, wt, et],
                    &[n as u32, k as u32],
                )?;
                gpu.synchronize(gpu.default_stream())?;
                weights.mx.insert(key.clone(), et);
                weights.ptrs.insert(key, wt);
                if !options.fp8 {
                    gpu.free(w)?;
                }
                gpu.free(e)?;
            }
        }
        gpu.synchronize(gpu.default_stream())?;
        Ok(weights)
    }
}
