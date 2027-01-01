// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Loader<'_> {
    pub(super) fn block(&mut self, b: &Block, draft: bool) -> Result<()> {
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

    pub(super) fn upload(&mut self, path: &Path) -> Result<()> {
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
