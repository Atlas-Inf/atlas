// SPDX-License-Identifier: AGPL-3.0-only
//! Native TP1 Atlas forward pass. Bounded prompt and decode workspace.
//! All offsets are device byte offsets. No host routing in captured graphs.
use super::*;
mod gdp;
mod head;
mod lowp;
mod mtp;
mod prompt;
mod sparse;
#[cfg(test)]
pub(crate) use prompt::tile;
pub(crate) use prompt::{MQA_WINDOW, layout};
#[cfg(test)]
pub(crate) use prompt::{group, grouped};
use weights::Weights;
pub const STATE: usize = 24 * 64 * 128 * 4;
pub const CONV: usize = 16896 * 3 * 2;
pub const REC: usize = (STATE + CONV) * 32;
const Q2: &str = "lm_head_q2_exact";
const SLOT: usize = 8 * 40960 * 2;
pub struct Engine<'a> {
    pub gpu: &'a dyn GpuBackend,
    pub w: Weights,
    pub blocks: Vec<Block>,
    pub base: P,
    offsets: [usize; 26],
    pub width: usize,
    pub capacity: usize,
    pub banks: usize,
    pub parallel: u32,
    pub count_routes: bool,
    pub visible: u32,
    pub pool: Option<pages::Pool>,
    pub kv: P,
    pub recurrent: P,
    pub saved: P,
    pub cap: u32,
    pub scores: P,
    pub codes: P,
    pub scales: P,
}
impl Engine<'_> {
    pub(super) fn wide(&self, m: u32) -> bool {
        m > 8 && (self.w.nv4.is_empty() || m > 32)
    }
    pub(super) fn tile(&self, left: usize) -> usize {
        if !self.w.nv4.is_empty() && self.width >= 32 && (32..128).contains(&left) {
            32
        } else {
            prompt::tile(left, self.width)
        }
    }
    pub fn slot(&self, i: usize) -> P {
        self.base.offset(self.offsets[i])
    }
    pub fn token(&self) -> P {
        self.slot(0)
    }
    pub fn pos(&self) -> P {
        self.slot(0).offset(MAX_PROMPT_TILE * 4)
    }
    pub fn new<'a>(
        gpu: &'a dyn GpuBackend,
        w: Weights,
        blocks: Vec<Block>,
        cap: u32,
        screen: bool,
        draft: bool,
        [width, capacity]: [usize; 2],
    ) -> Result<Engine<'a>> {
        let dynamic = std::env::var_os("NANO_KV_POOL").is_some();
        let banks = if dynamic {
            let n = std::env::var("NANO_SESSION_SLOTS")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(capacity);
            ensure!(
                (capacity..=32).contains(&n),
                "invalid resident session count"
            );
            n
        } else {
            capacity
        };
        let pool = if dynamic {
            ensure!(draft && !w.nv4.is_empty(), "dynamic KV requires Spark MTP");
            Some(pages::Pool::new(cap as usize, banks)?)
        } else {
            None
        };
        let cap = if dynamic {
            pages::rounded(cap as usize) as u32
        } else {
            cap
        };
        let kv = if let Some(p) = &pool {
            p.base
        } else {
            gpu.alloc(capacity * (8 + usize::from(draft)) * cap as usize * 640 * 2)?
        };
        let recurrent = gpu.alloc(banks * REC)?;
        let score_count = (width * cap as usize).min(32 << 20);
        let scores = gpu.alloc(score_count * 4)?;
        let (offsets, bytes) = prompt::layout(width, !w.nv4.is_empty());
        let base = gpu.alloc(bytes)?;
        let (codes, scales) = if screen {
            let codes = gpu.alloc(VOCAB as usize * 3072 / 4)?;
            let scales = gpu.alloc(VOCAB as usize * 3072 / 8)?;
            launch(
                gpu,
                Q2,
                "lm_head_q2_quantize",
                [VOCAB / 16, 96, 1],
                32,
                &[w.at("output.weight"), codes, scales],
                &[VOCAB, 3072],
            )?;
            (codes, scales)
        } else {
            (P::NULL, P::NULL)
        };
        Ok(Engine {
            gpu,
            w,
            blocks,
            cap,
            kv,
            recurrent,
            saved: if draft {
                gpu.alloc(banks * REC)?
            } else {
                P::NULL
            },
            scores,
            base,
            offsets,
            width,
            capacity,
            banks,
            parallel: 0,
            count_routes: draft && std::env::var("NANO_PROFILE_ROUTES").as_deref() == Ok("1"),
            visible: cap,
            pool,
            codes,
            scales,
        })
    }
    fn op(
        &self,
        name: &'static str,
        x: u32,
        y: u32,
        z: u32,
        n: u32,
        ptrs: &[P],
        args: &[u32],
    ) -> Result<()> {
        profile::mark(name)?;
        launch(self.gpu, "nano", name, [x, y, z], n, ptrs, args)
    }
    fn quantize_input(&self, x: P, m: u32, k: u32) -> Result<()> {
        launch(
            self.gpu,
            "mxfp8_act_quant",
            "mxfp8_quant_act_bf16",
            [(m * k).div_ceil(2048), 1, 1],
            256,
            &[x, self.slot(14), self.slot(15)],
            &[m, k, k, k / 32],
        )
    }
    fn mx_product(&self, (weight, scale): (P, P), y: P, shape: [u32; 3]) -> Result<()> {
        spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
            self.slot(14).0,
            self.slot(15).0,
            weight.0,
            scale.0,
            y.0,
            shape,
            self.gpu.default_stream(),
        )
    }
    fn proj(&self, key: &str, x: P, y: P, m: u32, n: u32, k: u32) -> Result<()> {
        if let Some(&scale) = self.w.nv4.get(key) {
            profile::mark("nvfp4_proj")?;
            return self.nv_projection([x, self.w.at(key), scale, y], [m, n, k]);
        }
        profile::mark(if self.w.mx.contains_key(key) {
            "mx_proj"
        } else {
            "bf16_proj"
        })?;
        let w = self.w.at(key);
        if m > 8 && !self.wide(m) {
            // The common BF16 kernel has eight accumulators per output.
            for i in (0..m as usize).step_by(8) {
                self.proj(
                    key,
                    x.offset(i * k as usize * 2),
                    y.offset(i * n as usize * 2),
                    (m - i as u32).min(8),
                    n,
                    k,
                )?;
            }
            return Ok(());
        }
        if m > 8 {
            if let Some(&(wt, sf)) = self.w.fp8.get(key) {
                self.quantize_input(x, m, k)?;
                return self.mx_product((wt, sf), y, [m, n, k]);
            }
            let w = self.w.dense.get(key).copied().unwrap_or(w);
            return spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                x.0,
                w.0,
                y.0,
                m,
                n,
                k,
                self.gpu.default_stream(),
            );
        }
        if let Some(&e) = self.w.mx.get(key) {
            launch(
                self.gpu,
                "mxfp8_gemv",
                if self.w.tiled {
                    "mxfp8_gemv_tc8_tiled"
                } else {
                    "mxfp8_gemv_tc8"
                },
                [n / 16, 1, 1],
                256,
                &[x, w, e, y],
                &[m, n, k, n],
            )
        } else if m == 1 {
            launch(
                self.gpu,
                "gemv",
                "dense_gemv_bf16",
                [n / 4, 1, 1],
                256,
                &[x, w, y],
                &[n, k],
            )
        } else {
            launch(
                self.gpu,
                "dense_gemv_bf16_batchm",
                "dense_gemv_bf16_batchm",
                [n / 4, 1, 1],
                256,
                &[x, w, y],
                &[m, n, k, n],
            )
        }
    }
    fn routed(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        profile::mark("router_proj")?;
        // The batched Inkling FP32 router failed on N1X at width eight.
        // The full-precision Atlas GEMV also keeps router ordering identical to decode.
        if self.wide(m) {
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                t(3).0,
                w("gate.weight").0,
                t(5).0,
                m,
                512,
                3072,
                self.gpu.default_stream(),
            )?;
        } else {
            for r in 0..m as usize {
                launch(
                    self.gpu,
                    "gemv",
                    "dense_gemv_bf16_fp32out",
                    [128, 1, 1],
                    256,
                    &[
                        t(3).offset(r * 6144),
                        w("gate.weight"),
                        t(5).offset(r * 2048),
                    ],
                    &[512, 3072],
                )?;
            }
        }
        self.op(
            "nano_route",
            m,
            1,
            1,
            512,
            &[t(5), w("router_biases"), t(6), t(7)],
            &[],
        )?;
        self.proj(
            &format!("{f}.routed_expert_down_proj.weight"),
            t(3),
            t(8),
            m,
            768,
            3072,
        )?;
        self.expert_pair(f, m)?;
        self.op(
            "nano_combine",
            m,
            1,
            1,
            256,
            &[t(10), t(7), w("routed_expert_norm.weight"), t(11)],
            &[],
        )?;
        self.proj(
            &format!("{f}.routed_expert_up_proj.weight"),
            t(11),
            t(18),
            m,
            3072,
            768,
        )
    }
    fn probe(&self, label: &str, buf: P, len: usize) -> Result<()> {
        if !self.gpu.debug_sync_kernels() {
            return Ok(());
        }
        let mut bytes = vec![0u8; len * 2];
        self.gpu.copy_d2h(buf, &mut bytes)?;
        let mut peak = 0f32;
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            let v = half::bf16::from_le_bytes(pair.try_into()?).to_f32();
            ensure!(v.is_finite(), "{label} nonfinite at {i} of {len}");
            peak = peak.max(v.abs());
        }
        eprintln!("probe {label} peak={peak}");
        Ok(())
    }
    pub fn trunk(&self, m: u32, indexed: bool) -> Result<()> {
        self.trunk_impl(m, indexed, None)
    }
    pub fn trunk_impl(
        &self,
        m: u32,
        indexed: bool,
        image: Option<(vision::Placement, usize)>,
    ) -> Result<()> {
        ensure!((1..=self.width as u32).contains(&m), "unsupported tile");
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(k);
        self.op(
            "nano_embed",
            m,
            1,
            1,
            256,
            &[w("tok_embeddings.weight"), self.token(), t(1)],
            &[],
        )?;
        if let Some((p, pos)) = image {
            p.insert(self.gpu, pos, m, t(1))?;
        }
        // On wide slabs defer each write until the next reader. Its
        // result and optional shortcut stay live in slots 4 and 18.
        let mut pending = None;
        let transition = |writer: Option<[P; 3]>, inputs: [P; 6]| {
            let [read, norm, out, r2, w2, o2] = inputs;
            if let Some([extra, wr, keep]) = writer {
                self.op(
                    "nano_transition",
                    m,
                    1,
                    1,
                    256,
                    &[t(1), t(4), extra, wr, keep, read, norm, out, r2, w2, o2],
                    &[],
                )
            } else {
                self.op(
                    "nano_read",
                    m,
                    1 + u32::from(!r2.is_null()),
                    1,
                    256,
                    &[t(1), read, norm, out, r2, w2, o2],
                    &[],
                )
            }
        };
        let (mut g, mut s) = (0, 0);
        let mut layer = 0;
        for b in &self.blocks {
            let a = format!("layers.{}", b.idx);
            let f = format!("layers.{}", b.ffn_key());
            let moe = b.ffn == Some(b'E');
            let read = |previous, base: &str, kind: &str, shortcut: bool| {
                let (r2, w2) = if shortcut {
                    (
                        w(&format!("{f}.shortcut_moe_reader.read_logit")),
                        w(&format!("{f}.shortcut_moe_pre_norm.weight")),
                    )
                } else {
                    (P::NULL, P::NULL)
                };
                transition(
                    previous,
                    [
                        w(&format!("{base}.{kind}_connection.reader.read_logit")),
                        w(&format!("{base}.{kind}_norm.weight")),
                        t(2),
                        r2,
                        w2,
                        t(3),
                    ],
                )
            };
            let write = |base: &str, kind: &str, extra: P| -> Result<Option<[P; 3]>> {
                let p = format!("{base}.{kind}_connection.writer");
                let wr = w(&format!("{p}.write_logit"));
                let keep = w(&format!("{p}.discount.retention_logit"));
                if self.wide(m) {
                    Ok(Some([extra, wr, keep]))
                } else {
                    self.op(
                        "nano_write",
                        12 * m,
                        1,
                        1,
                        256,
                        &[t(1), t(4), extra, wr, keep],
                        &[],
                    )?;
                    Ok(None)
                }
            };
            read(pending, &a, "attention", moe)?;
            let key = format!("{a}.attention");
            self.probe(&format!("{key}.input"), t(2), m as usize * 3072)?;
            if b.sparse {
                self.sparse(&key, m, s, indexed)?;
                s += 1;
            } else {
                self.gdp(&key, m, g)?;
                g += 1;
            }
            self.probe(&key, t(4), m as usize * 3072)?;
            pending = write(&a, "attention", P::NULL)?;
            if b.ffn.is_some() {
                read(pending, &f, "ffn", false)?;
                let (path, n) = if moe {
                    self.routed(&f, m)?;
                    // Optional diagnostic only. The Lt scratch is unused by
                    // the pair graph. Keep the IDs in original slot order.
                    if m == 2 && self.count_routes {
                        self.gpu.copy_d2d_async(
                            t(6),
                            t(16).offset(layer * 80),
                            80,
                            self.gpu.default_stream(),
                        )?;
                        layer += 1;
                    }
                    self.probe(&format!("{f}.routed"), t(18), m as usize * 3072)?;
                    ("shared_experts", 4096)
                } else {
                    ("ffn.ffn", 12288)
                };
                self.proj(&format!("{f}.{path}.w1.weight"), t(2), t(5), m, n, 3072)?;
                self.op("nano_relu", m * n / 256, 1, 1, 256, &[t(5)], &[])?;
                self.proj(&format!("{f}.{path}.w2.weight"), t(5), t(4), m, 3072, n)?;
                self.probe(&format!("{f}.ffn"), t(4), m as usize * 3072)?;
                pending = write(&f, "ffn", if moe { t(18) } else { P::NULL })?;
            }
        }
        transition(
            pending,
            [
                w("wide_residual_readout.read_logit"),
                w("norm.weight"),
                t(2),
                P::NULL,
                P::NULL,
                P::NULL,
            ],
        )
    }
}
