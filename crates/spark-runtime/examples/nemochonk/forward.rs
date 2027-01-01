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
const CERT: &str = "lm_head_cert_int8";
const CERT_Q4: &str = "lm_head_cert_q4";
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
    pub mtp_step: u32,
    pub accelerated: bool,
    pub count_routes: bool,
    pub visible: u32,
    pub pool: Option<pages::Pool>,
    pub kv: P,
    pub recurrent: P,
    pub saved: P,
    pub k_snap: P,
    pub hist_toks: P,
    pub hist_lens: P,
    pub cap: u32,
    pub fp8_kv: bool,
    pub scores: P,
    pub score_count: usize,
    pub blk_max: P,
    pub codes: P,
    pub scales: P,
    pub cert_q: P,
    pub cert_scale: P,
    pub cert_err: P,
    pub cert_q4: bool,
    pub cert_dp: bool,
    pub q2_greedy: bool,
    pub skip_last_ffn: bool,
    pub cert_i8_q: P,
    pub cert_i8_scale: P,
    pub cert_i8_err: P,
    pub nv_scratch: P,
    pub segs_dev: P,
    pub sample_params: P,
    pub seg_count: u32,
    pub seg_max_len: u32,
    pub seg_meta: Vec<[usize; 4]>,
    pub dflash2: Option<dflash2::DFlash2>,
    pub capture_taps: bool,
    pub capture_tap_off: u32,
    pub capture_tap_cnt: u32,
    pub capture_tap_spans: Vec<(u32, u32, u32)>,
    pub tree_mode: bool,
    pub tree_kv_off: u32,
    pub tree_meta: P,
    pub tree_kv: P,
    pub win_path: P,
    pub mtp_tree_buf: P,
    pub e3_taps: P,
    pub e3_fused: P,
    pub skip_e3_fuse: bool,
}
impl Engine<'_> {
    pub(super) fn wide(&self, m: u32) -> bool {
        self.parallel == 0 && m > 8 && (!self.accelerated || m > 64)
    }
    pub(super) fn tile(&self, left: usize) -> usize {
        if self.accelerated && self.width >= 64 && (65..128).contains(&left) {
            left
        } else if self.accelerated && self.width >= 32 && (32..=64).contains(&left) {
            32
        } else {
            prompt::tile(left, self.width)
        }
    }
    pub fn kv_row_bytes(&self) -> usize {
        if self.fp8_kv { 768 } else { 1280 }
    }
    pub fn kv_copy_bytes(&self, n: usize) -> usize {
        if self.fp8_kv {
            n.next_multiple_of(64) * 768
        } else {
            n * 1280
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
    pub fn mtp_hidden_src(&self) -> P {
        if !self.e3_fused.is_null() {
            self.e3_fused
        } else {
            self.slot(2)
        }
    }
    pub fn new<'a>(
        gpu: &'a dyn GpuBackend,
        mut w: Weights,
        blocks: Vec<Block>,
        model_dir: &Path,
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
                (capacity..=64).contains(&n),
                "invalid resident session count"
            );
            n
        } else {
            capacity
        };
        let fp8_kv = !w.nv4.is_empty() && std::env::var("NANO_FP8_KV").as_deref() != Ok("0");
        let kv_row = if fp8_kv { 768 } else { 1280 };
        let pool = if dynamic {
            ensure!(draft, "dynamic KV requires MTP");
            Some(pages::Pool::new(cap as usize, banks, kv_row)?)
        } else {
            None
        };
        let accelerated =
            !w.nv4.is_empty() || screen || draft || width > 8 || capacity > 1 || dynamic;
        if accelerated {
            w.transpose_w2_inplace(gpu, &blocks, draft)?;
            w.build_sparse_bf16_w2(gpu, &blocks)?;
        }
        // Use 0-ULP certified LM head in Spark mode too (unless NANO_CERT_HEAD=0).
        // Default greedy verification to block-64 affine Q4 (433 MiB, -1.36 ms/rd faster across
        // C1/C2/C4/C8) and also build a companion INT8 sidecar (805 MiB) for sampled verification
        // (0.0% overflow at T=1.0, min_p=0.005). Explicit NANO_CERT_Q4=0|1 always overrides.
        let cert_mode = screen
            && (w.nv4.is_empty() || std::env::var("NANO_CERT_HEAD").as_deref() != Ok("0"));
        let q2_greedy = screen
            && !w.nv4.is_empty()
            && std::env::var("NANO_Q2_GREEDY").as_deref() == Ok("1");
        let cert_q4 = cert_mode && std::env::var("NANO_CERT_Q4").as_deref() != Ok("0");
        let cert_dp = cert_q4 && std::env::var("NANO_CERT_DP").as_deref() == Ok("1");
        let cert_dual = cert_mode
            && cert_q4
            && std::env::var("NANO_CERT_DUAL").as_deref() != Ok("0");
        let cap = if dynamic {
            pages::rounded(cap as usize) as u32
        } else if fp8_kv {
            (cap as usize).next_multiple_of(64) as u32
        } else {
            cap
        };
        let kv = if let Some(p) = &pool {
            p.base
        } else {
            gpu.alloc(capacity * (8 + usize::from(draft)) * cap as usize * kv_row)?
        };
        let recurrent = gpu.alloc(banks * REC)?;
        let score_count = (width * cap as usize)
            .min(32 << 20)
            .max(capacity.clamp(4, 16) * 2 * cap as usize);
        let scores = gpu.alloc(score_count * 4)?;
        let blk_max = if fp8_kv {
            gpu.alloc(((score_count * 2).div_ceil(64) + 1024) * 2)?
        } else {
            P::NULL
        };
        let (offsets, bytes) = prompt::layout(width, !w.nv4.is_empty(), cert_mode);
        let base = gpu.alloc(bytes)?;
        let nv_scratch = if !w.nv4.is_empty() {
            gpu.alloc(48 << 20)?
        } else {
            P::NULL
        };
        let segs_dev = gpu.alloc(64 * 20)?;
        let sample_params = gpu.alloc(64 * 16)?;
        spark_runtime::cublaslt::prewarm(gpu.default_stream());
        if width > 8 {
            let ref_m = (width as u32).min(8192);
            let ref_m_mx = (width as u32).min(4096);
            let stream = gpu.default_stream();
            let mut mx_shapes = std::collections::BTreeSet::new();
            for key in w.fp8.keys() {
                if let Some(&(n, k)) = w.shapes.get(key) {
                    mx_shapes.insert((n as u32, k as u32));
                }
            }
            if !w.sparse_qkv_fused.is_empty() {
                mx_shapes.insert((4608, 3072));
            }
            if !w.router_mx.is_empty() {
                mx_shapes.insert((512, 3072));
            }
            for (n, k) in mx_shapes {
                let _ = spark_runtime::cublaslt::fp8_gemm_mx_pinned_prepare(n, k, ref_m_mx, stream);
            }
            let mut nv_shapes = std::collections::BTreeSet::new();
            for key in w.nv4.keys() {
                if let Some(&(n, k)) = w.shapes.get(key) {
                    nv_shapes.insert((n as u32, k as u32));
                }
            }
            if !w.gdp_qkv_fused.is_empty() {
                nv_shapes.insert((18560, 3072));
            }
            for (n, k) in nv_shapes {
                let rm = if n <= 4096 { ref_m_mx } else { ref_m };
                let _ = spark_runtime::cublaslt::nvfp4_gemm_pinned_prepare(n, k, rm, stream);
            }
            // Prewarm BF16 router_proj (f32out) and fused GDP w_bd shapes so the first cold 8K/32K
            // prompt never pays ~45 ms cuBLASLt heuristic/kchain_pin JIT on request 1.
            let x_tmp = base.offset(offsets[3]);
            let y_tmp = base.offset(offsets[19]);
            let w_tmp = base.offset(offsets[2]);
            let _ = spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                x_tmp.0, w_tmp.0, y_tmp.0, ref_m, 512, 3072, stream,
            );
            let _ = spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                x_tmp.0, w_tmp.0, y_tmp.0, ref_m, 96, 3072, stream,
            );
            let _ = gpu.synchronize(stream);
        }
        let [codes, scales, cert_q, cert_scale, cert_err, cert_i8_q, cert_i8_scale, cert_i8_err] =
            head::init_sidecars(
                gpu,
                w.at("output.weight"),
                screen,
                draft,
                cert_mode,
                cert_q4,
                cert_dp,
                cert_dual,
                q2_greedy,
            )?;
        let dflash2 = match std::env::var("NANO_DFLASH2") {
            Ok(dir) if !dir.trim().is_empty() => Some(dflash2::DFlash2::load(
                gpu,
                Path::new(dir.trim()),
                model_dir,
                w.at("output.weight"),
                banks,
            )?),
            _ => None,
        };
        let (tree_meta, tree_kv, win_path, mtp_tree_buf) = if draft || dflash2.is_some() {
            (
                gpu.alloc(2048)?,
                gpu.alloc(if fp8_kv { 9 * 64 * 768 } else { 9 * 16 * 640 * 2 })?,
                gpu.alloc(128)?,
                gpu.alloc(4096)?,
            )
        } else {
            (P::NULL, P::NULL, P::NULL, P::NULL)
        };
        let snap_slots = if capacity > 1 || dflash2.is_some() {
            32
        } else if draft {
            16
        } else {
            8
        };
        let k_snap = if draft {
            gpu.alloc(snap_slots * REC)?
        } else {
            P::NULL
        };
        let hist_toks = if draft {
            gpu.alloc(banks * 4096 * 4)?
        } else {
            P::NULL
        };
        let hist_lens = if draft {
            let p = gpu.alloc(banks * 4)?;
            gpu.memset_async(p, 0, banks * 4, gpu.default_stream())?;
            p
        } else {
            P::NULL
        };
        let (e3_taps, e3_fused) = if w.has("mtp_fc_3tap.weight") {
            let cap_rows = width.max(64);
            (gpu.alloc(cap_rows * 3 * 3072 * 2)?, gpu.alloc(cap_rows * 3072 * 2)?)
        } else {
            (P::NULL, P::NULL)
        };
        Ok(Engine {
            gpu,
            w,
            blocks,
            cap,
            fp8_kv,
            kv,
            recurrent,
            saved: if draft {
                gpu.alloc(banks * REC)?
            } else {
                P::NULL
            },
            k_snap,
            hist_toks,
            hist_lens,
            scores,
            score_count,
            blk_max,
            base,
            offsets,
            width,
            capacity,
            banks,
            parallel: 0,
            mtp_step: 1,
            accelerated,
            count_routes: draft && std::env::var("NANO_PROFILE_ROUTES").as_deref() == Ok("1"),
            visible: cap,
            pool,
            codes,
            scales,
            cert_q,
            cert_scale,
            cert_err,
            cert_q4,
            cert_dp,
            q2_greedy,
            skip_last_ffn: false,
            cert_i8_q,
            cert_i8_scale,
            cert_i8_err,
            nv_scratch,
            segs_dev,
            sample_params,
            seg_count: 0,
            seg_max_len: 0,
            seg_meta: Vec::new(),
            dflash2,
            capture_taps: false,
            capture_tap_off: 0,
            capture_tap_cnt: 0,
            capture_tap_spans: Vec::new(),
            tree_mode: false,
            tree_kv_off: 0,
            tree_meta,
            tree_kv,
            win_path,
            mtp_tree_buf,
            e3_taps,
            e3_fused,
            skip_e3_fuse: false,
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
    pub(super) fn moe_down_red_active(&self, f: &str, m: u32) -> bool {
        if !self.wide(m)
            || self.w.nv4.is_empty()
            || !self.w.w2_col
            || self.gpu.debug_sync_kernels()
            || std::env::var("NANO_MOE_DOWN_RED").as_deref() == Ok("0")
        {
            return false;
        }
        let exp_w4 = std::env::var("NANO_EXPERT_W4A4")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1);
        let exp_w4_min = std::env::var("NANO_EXPERT_W4A4_MIN_LAYER")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1024);
        let layer_idx = f
            .strip_prefix("layers.")
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0);
        let up_key = format!("{f}.routed_expert_up_proj.weight");
        exp_w4 == 1
            && layer_idx >= exp_w4_min
            && m >= w4_min_m
            && self.w.fp8.contains_key(&up_key)
    }

    fn routed(&self, f: &str, m: u32, out: P, o2_mx_prequant: bool) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        let rbuf = if self.wide(m) { t(19) } else { t(5) };
        let gate_key = format!("{f}.gate.weight");
        let use_mx_router = o2_mx_prequant
            && self.wide(m)
            && self.w.router_mx.contains_key(&gate_key)
            && std::env::var("NANO_MX_ROUTER").as_deref() != Ok("0");
        profile::mark("router_proj")?;
        let mut router_sk2 = false;
        if use_mx_router {
            let m_pad = m.next_multiple_of(128) as usize;
            self.mx_product_from(
                t(13),
                t(13).offset(m_pad * 3072),
                self.w.router_mx[&gate_key],
                rbuf,
                [m, 512, 3072],
            )?;
        } else if self.wide(m) {
            let m_pad = m.next_multiple_of(8);
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                t(3).0,
                w("gate.weight").0,
                rbuf.0,
                m_pad,
                512,
                3072,
                self.gpu.default_stream(),
            )?;
        } else if self.accelerated && (2..=8).contains(&m) {
            router_sk2 = true;
            self.op(
                "nano_router_tc8_sk2",
                32,
                2,
                1,
                256,
                &[t(3), w("gate.weight"), t(5)],
                &[m, 512, 3072],
            )?;
        } else if self.accelerated && m > 1 {
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let kname = if rows <= 8 {
                    "nano_router_tc8"
                } else if rows <= 16 {
                    "nano_router_tc16"
                } else {
                    "nano_router_tc32"
                };
                self.op(
                    kname,
                    32,
                    1,
                    1,
                    256,
                    &[
                        t(3).offset(base * 6144),
                        w("gate.weight"),
                        t(5).offset(base * 2048),
                    ],
                    &[rows, 512, 3072],
                )?;
            }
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
        if use_mx_router {
            self.op(
                "nano_route_bf16",
                m,
                1,
                1,
                512,
                &[rbuf, w("router_biases"), t(6), t(7)],
                &[],
            )?;
        } else if router_sk2 {
            self.op(
                "nano_route_sk2",
                m,
                1,
                1,
                512,
                &[rbuf, w("router_biases"), t(6), t(7)],
                &[m],
            )?;
        } else {
            self.op(
                "nano_route",
                m,
                1,
                1,
                512,
                &[rbuf, w("router_biases"), t(6), t(7)],
                &[],
            )?;
        }
        let down_key = format!("{f}.routed_expert_down_proj.weight");
        if o2_mx_prequant && let Some(&(dw, dsf)) = self.w.fp8.get(&down_key) {
            profile::mark("mx_proj")?;
            let m_pad = m.next_multiple_of(128) as usize;
            self.mx_product_from(
                t(13),
                t(13).offset(m_pad * 3072),
                (dw, dsf),
                t(8),
                [m, 768, 3072],
            )?;
        } else {
            self.proj(&down_key, t(3), t(8), m, 768, 3072)?;
        }
        self.expert_pair(f, m)?;
        let up_key = format!("{f}.routed_expert_up_proj.weight");
        if self.moe_down_red_active(f, m) {
            self.op(
                "nano_rmsnorm_mxfp8_bf16",
                m.next_multiple_of(128),
                1,
                1,
                96,
                &[
                    t(11),
                    w("routed_expert_norm.weight"),
                    t(14),
                    t(15),
                ],
                &[m],
            )?;
            profile::mark("mx_proj")?;
            return self.mx_product(self.w.fp8[&up_key], out, [m, 3072, 768]);
        }
        if self.wide(m)
            && self.w.fp8.contains_key(&up_key)
            && !self.gpu.debug_sync_kernels()
        {
            self.op(
                "nano_combine_mxfp8",
                m.next_multiple_of(128),
                1,
                1,
                96,
                &[
                    t(10),
                    t(7),
                    w("routed_expert_norm.weight"),
                    t(14),
                    t(15),
                ],
                &[m],
            )?;
            profile::mark("mx_proj")?;
            return self.mx_product(self.w.fp8[&up_key], out, [m, 3072, 768]);
        }
        self.op(
            "nano_combine",
            m,
            1,
            1,
            96,
            &[t(10), t(7), w("routed_expert_norm.weight"), t(11)],
            &[],
        )?;
        self.proj(&up_key, t(11), out, m, 3072, 768)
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
        self.trunk_impl(m, indexed, &[])
    }
    pub fn trunk_impl(
        &self,
        m: u32,
        indexed: bool,
        images: &[vision::Splice],
    ) -> Result<()> {
        ensure!((1..=self.width as u32).contains(&m), "unsupported tile");
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(k);
        let res_i8 = self.wide(m)
            && !self.w.nv4.is_empty()
            && images.is_empty()
            && m >= 1024
            && std::env::var("NANO_RES_I8").as_deref() != Ok("0");
        let res_s = t(1).offset((m as usize * 3 * 3072).next_multiple_of(256));
        if res_i8 {
            self.op(
                "nano_embed_i8",
                m,
                1,
                1,
                192,
                &[w("tok_embeddings.weight"), self.token(), t(1), res_s],
                &[],
            )?;
        } else {
            self.op(
                "nano_embed",
                m,
                1,
                1,
                256,
                &[w("tok_embeddings.weight"), self.token(), t(1)],
                &[],
            )?;
        }
        for s in images {
            s.insert(self.gpu, t(1))?;
        }
        // On wide slabs defer each write until the next reader. Its
        // result and optional shortcut stay live in slots 4 and 18.
        let mut pending = None;
        let m_pad = m.next_multiple_of(128);
        let transition_ext = |writer: Option<[P; 3]>, inputs: [P; 6], o2_mx: Option<(P, P)>| {
            let [read, norm, out, r2, w2, o2] = inputs;
            let (o2_q, o2_sf) = o2_mx.unwrap_or((P::NULL, P::NULL));
            let grid_m = if !o2_q.is_null() { m_pad } else { m };
            if let Some([extra, wr, keep]) = writer {
                if res_i8 {
                    self.op(
                        "nano_transition_i8",
                        grid_m,
                        1,
                        1,
                        192,
                        &[
                            t(1), res_s, t(4), extra, wr, keep, read, norm, out, r2, w2, o2, o2_q,
                            o2_sf,
                        ],
                        &[m],
                    )
                } else {
                    self.op(
                        "nano_transition",
                        m,
                        1,
                        1,
                        192,
                        &[t(1), t(4), extra, wr, keep, read, norm, out, r2, w2, o2],
                        &[],
                    )
                }
            } else if res_i8 {
                self.op(
                    "nano_read_i8",
                    m,
                    1 + u32::from(!r2.is_null()),
                    1,
                    192,
                    &[t(1), res_s, read, norm, out, r2, w2, o2],
                    &[],
                )
            } else {
                self.op(
                    "nano_read",
                    m,
                    1 + u32::from(!r2.is_null()),
                    1,
                    192,
                    &[t(1), read, norm, out, r2, w2, o2],
                    &[],
                )
            }
        };
        let transition = |writer: Option<[P; 3]>, inputs: [P; 6]| transition_ext(writer, inputs, None);
        let (mut g, mut s) = (0, 0);
        let mut layer = 0;
        for (bi, b) in self.blocks.iter().enumerate() {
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
                if self.wide(m) || self.accelerated {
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
            let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1024);
            let key = format!("{a}.attention");
            let wq_key = format!("{key}.wq.weight");
            let fuse_mode: u8 = std::env::var("NANO_FUSE_CONV_GDP")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(if self.w.nv4.is_empty() { 1 } else { 2 });
            let down_key = format!("{f}.routed_expert_down_proj.weight");
            let gate_key = format!("{f}.gate.weight");
            let prequant_o2 = res_i8
                && pending.is_some()
                && moe
                && self.fp8_kv
                && fuse_mode == 2
                && self.w.fp8.contains_key(&down_key)
                && !self.gpu.debug_sync_kernels();
            let drop_o2_bf16 = prequant_o2
                && self.w.router_mx.contains_key(&gate_key)
                && std::env::var("NANO_MX_ROUTER").as_deref() != Ok("0");
            let o2_bf16 = if drop_o2_bf16 { P::NULL } else { t(3) };
            let (o2_q, o2_sf) = if prequant_o2 {
                (t(13), t(13).offset(m_pad as usize * 3072))
            } else {
                (P::NULL, P::NULL)
            };
            let fuse_gdp_q = !b.sparse
                && pending.is_some()
                && !self.gpu.debug_sync_kernels()
                && self.wide(m)
                && self.w.w4a4_gdp
                && b.idx >= self.w.w4a4_gdp_min_layer
                && (self.w.w4a4_2term == 0 || (self.w.w4a4_2term == 3 && m >= w4_min_m))
                && self.w.nv4.contains_key(&wq_key)
                && !self.w.fp8.contains_key(&wq_key);
            let fuse_sparse_mx = b.sparse
                && pending.is_some()
                && res_i8
                && self.fp8_kv
                && !self.gpu.debug_sync_kernels()
                && self.w.sparse_qkv_fused.contains_key(&key);
            if fuse_gdp_q {
                let [extra, wr, keep] = pending.unwrap();
                let (r2, w2) = if moe {
                    (
                        w(&format!("{f}.shortcut_moe_reader.read_logit")),
                        w(&format!("{f}.shortcut_moe_pre_norm.weight")),
                    )
                } else {
                    (P::NULL, P::NULL)
                };
                let wbd_nv4_key = format!("{key}.w_bd_nv4.weight");
                let drop_gdp_t2 = fuse_mode == 2
                    && self.w.nv4.contains_key(&wbd_nv4_key)
                    && self.e3_taps.is_null();
                if res_i8 {
                    self.op(
                        if self.w.nv4_wht {
                            "nano_transition_nvfp4_i8_wht"
                        } else {
                            "nano_transition_nvfp4_i8"
                        },
                        m_pad,
                        1,
                        1,
                        192,
                        &[
                            t(1),
                            res_s,
                            t(4),
                            extra,
                            wr,
                            keep,
                            w(&format!("{a}.attention_connection.reader.read_logit")),
                            w(&format!("{a}.attention_norm.weight")),
                            if drop_gdp_t2 { P::NULL } else { t(2) },
                            t(14),
                            t(16),
                            r2,
                            w2,
                            o2_bf16,
                            o2_q,
                            o2_sf,
                        ],
                        &[m],
                    )?;
                } else {
                    self.op(
                        if self.w.nv4_wht {
                            "nano_transition_nvfp4_wht"
                        } else {
                            "nano_transition_nvfp4"
                        },
                        m_pad,
                        1,
                        1,
                        192,
                        &[
                            t(1),
                            t(4),
                            extra,
                            wr,
                            keep,
                            w(&format!("{a}.attention_connection.reader.read_logit")),
                            w(&format!("{a}.attention_norm.weight")),
                            if drop_gdp_t2 { P::NULL } else { t(2) },
                            t(14),
                            t(16),
                            r2,
                            w2,
                            t(3),
                        ],
                        &[m],
                    )?;
                }
            } else if fuse_sparse_mx {
                let [extra, wr, keep] = pending.unwrap();
                let (r2, w2) = if moe {
                    (
                        w(&format!("{f}.shortcut_moe_reader.read_logit")),
                        w(&format!("{f}.shortcut_moe_pre_norm.weight")),
                    )
                } else {
                    (P::NULL, P::NULL)
                };
                self.op(
                    "nano_transition_mxfp8_i8",
                    m_pad,
                    1,
                    1,
                    192,
                    &[
                        t(1),
                        res_s,
                        t(4),
                        extra,
                        wr,
                        keep,
                        w(&format!("{a}.attention_connection.reader.read_logit")),
                        w(&format!("{a}.attention_norm.weight")),
                        t(2),
                        t(14),
                        t(15),
                        r2,
                        w2,
                        o2_bf16,
                        o2_q,
                        o2_sf,
                    ],
                    &[m],
                )?;
            } else {
                let (r2, w2) = if moe {
                    (
                        w(&format!("{f}.shortcut_moe_reader.read_logit")),
                        w(&format!("{f}.shortcut_moe_pre_norm.weight")),
                    )
                } else {
                    (P::NULL, P::NULL)
                };
                transition_ext(
                    pending,
                    [
                        w(&format!("{a}.attention_connection.reader.read_logit")),
                        w(&format!("{a}.attention_norm.weight")),
                        t(2),
                        r2,
                        w2,
                        o2_bf16,
                    ],
                    prequant_o2.then_some((o2_q, o2_sf)),
                )?;
            }
            self.probe(&format!("{key}.input"), t(2), m as usize * 3072)?;
            if !self.e3_taps.is_null() && !self.skip_e3_fuse && (bi == 3 || bi == 21) {
                self.op(
                    "nano_e3_pack_tap",
                    m,
                    1,
                    1,
                    256,
                    &[t(2), self.e3_taps],
                    &[if bi == 3 { 0 } else { 1 }],
                )?;
            }
            if b.sparse {
                self.sparse_prequant(&key, m, s, indexed, fuse_sparse_mx)?;
                s += 1;
            } else {
                self.gdp_prequant(&key, m, g, fuse_gdp_q)?;
                g += 1;
            }
            self.probe(&key, t(4), m as usize * 3072)?;
            pending = write(&a, "attention", P::NULL)?;
            if self.skip_last_ffn && bi + 1 == self.blocks.len() && !self.capture_taps {
                return Ok(());
            }
            if b.ffn.is_some() {
                let (path, n) = if moe {
                    ("shared_experts", 4096)
                } else {
                    ("ffn.ffn", 12288)
                };
                let w1_key = format!("{f}.{path}.w1.weight");
                let w2_key = format!("{f}.{path}.w2.weight");
                let fuse_moe_sum = moe
                    && self.wide(m)
                    && !self.w.fp8.contains_key(&w2_key)
                    && self.w.nv4.contains_key(&w2_key)
                    && (self.w.w4a4_2term >= 1 || self.w.w4a4_ffn >= 2);
                let fuse_ffn_mx = pending.is_some()
                    && !self.gpu.debug_sync_kernels()
                    && self.wide(m)
                    && self.w.fp8.contains_key(&w1_key);
                let fuse_ffn_nv4 = !fuse_ffn_mx
                    && pending.is_some()
                    && !self.gpu.debug_sync_kernels()
                    && self.wide(m)
                    && self.w.nv4.contains_key(&w1_key)
                    && ((self.w.w4a4_2term == 3 && m >= w4_min_m)
                        || (self.w.w4a4_2term == 0 && self.w.w4a4_ffn >= 1));
                if fuse_ffn_mx {
                    let [extra, wr, keep] = pending.unwrap();
                    if res_i8 {
                        self.op(
                            "nano_transition_mxfp8_i8",
                            m_pad,
                            1,
                            1,
                            192,
                            &[
                                t(1),
                                res_s,
                                t(4),
                                extra,
                                wr,
                                keep,
                                w(&format!("{f}.ffn_connection.reader.read_logit")),
                                w(&format!("{f}.ffn_norm.weight")),
                                P::NULL,
                                t(14),
                                t(15),
                                P::NULL,
                                P::NULL,
                                t(3),
                                P::NULL,
                                P::NULL,
                            ],
                            &[m],
                        )?;
                    } else {
                        self.op(
                            "nano_transition_mxfp8",
                            m_pad,
                            1,
                            1,
                            192,
                            &[
                                t(1),
                                t(4),
                                extra,
                                wr,
                                keep,
                                w(&format!("{f}.ffn_connection.reader.read_logit")),
                                w(&format!("{f}.ffn_norm.weight")),
                                t(14),
                                t(15),
                                P::NULL,
                                P::NULL,
                                t(3),
                            ],
                            &[m],
                        )?;
                    }
                    profile::mark("mx_proj")?;
                    self.mx_product(self.w.fp8[&w1_key], t(5), [m, n, 3072])?;
                    if moe {
                        let r_dst = if fuse_moe_sum { t(4) } else { t(18) };
                        self.routed(&f, m, r_dst, prequant_o2)?;
                    }
                } else if fuse_ffn_nv4 {
                    let [extra, wr, keep] = pending.unwrap();
                    if res_i8 {
                        self.op(
                            if self.w.nv4_wht {
                                "nano_transition_nvfp4_i8_wht"
                            } else {
                                "nano_transition_nvfp4_i8"
                            },
                            m_pad,
                            1,
                            1,
                            192,
                            &[
                                t(1),
                                res_s,
                                t(4),
                                extra,
                                wr,
                                keep,
                                w(&format!("{f}.ffn_connection.reader.read_logit")),
                                w(&format!("{f}.ffn_norm.weight")),
                                P::NULL,
                                t(14),
                                t(16),
                                P::NULL,
                                P::NULL,
                                t(3),
                                P::NULL,
                                P::NULL,
                            ],
                            &[m],
                        )?;
                    } else {
                        self.op(
                            if self.w.nv4_wht {
                                "nano_transition_nvfp4_wht"
                            } else {
                                "nano_transition_nvfp4"
                            },
                            m_pad,
                            1,
                            1,
                            192,
                            &[
                                t(1),
                                t(4),
                                extra,
                                wr,
                                keep,
                                w(&format!("{f}.ffn_connection.reader.read_logit")),
                                w(&format!("{f}.ffn_norm.weight")),
                                P::NULL,
                                t(14),
                                t(16),
                                P::NULL,
                                P::NULL,
                                t(3),
                            ],
                            &[m],
                        )?;
                    }
                    profile::mark("nvfp4_proj")?;
                    let s2 = self.w.nv4_scale.get(&w1_key).copied().unwrap_or(1. / 256.);
                    self.nv_w4a4_gemm(
                        self.w.at(&w1_key),
                        self.w.nv4[&w1_key],
                        s2,
                        t(5),
                        [m, n, 3072],
                    )?;
                    if moe {
                        let r_dst = if fuse_moe_sum { t(4) } else { t(18) };
                        self.routed(&f, m, r_dst, prequant_o2)?;
                    }
                } else {
                    read(pending, &f, "ffn", false)?;
                    if moe {
                        let r_dst = if fuse_moe_sum { t(4) } else { t(18) };
                        self.routed(&f, m, r_dst, prequant_o2)?;
                        if m == 2 && self.count_routes {
                            self.gpu.copy_d2d_async(
                                t(6),
                                t(16).offset(layer * 80),
                                80,
                                self.gpu.default_stream(),
                            )?;
                            layer += 1;
                        }
                        self.probe(&format!("{f}.routed"), r_dst, m as usize * 3072)?;
                    }
                    self.proj(&w1_key, t(2), t(5), m, n, 3072)?;
                }
                if self.wide(m) && self.w.fp8.contains_key(&w2_key) {
                    profile::mark("mx_proj")?;
                    self.relu_quant_lt(t(5), m, n)?;
                    self.mx_product(self.w.fp8[&w2_key], t(4), [m, 3072, n])?;
                } else if self.wide(m)
                    && self.w.nv4.contains_key(&w2_key)
                    && (self.w.w4a4_2term >= 1 || self.w.w4a4_ffn >= 2)
                {
                    profile::mark("nvfp4_proj")?;
                    let s2 = self.w.nv4_scale.get(&w2_key).copied().unwrap_or(1. / 256.);
                    let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(1024);
                    let two_term = self.w.w4a4_2term == 1
                        || self.w.w4a4_2term == 2
                        || (self.w.w4a4_2term == 3 && m < w4_min_m);
                    self.nv_relu_w2(
                        [t(5), self.w.at(&w2_key), self.w.nv4[&w2_key], t(4)],
                        s2,
                        [m, 3072, n],
                        two_term,
                        if fuse_moe_sum { 1.0 } else { 0.0 },
                    )?;
                } else if self.wide(m) && self.w.nv4.contains_key(&w2_key) {
                    profile::mark("mx_proj")?;
                    self.relu_quant_lt(t(5), m, n)?;
                    let s2 = self.w.nv4_scale.get(&w2_key).copied().unwrap_or(1. / 256.);
                    let wt = self.nv_to_mxfp8(self.w.at(&w2_key), self.w.nv4[&w2_key], s2, 3072, n)?;
                    self.mx_product(wt, t(4), [m, 3072, n])?;
                } else {
                    self.op("nano_relu", m * n / 256, 1, 1, 256, &[t(5)], &[])?;
                    self.proj(&w2_key, t(5), t(4), m, 3072, n)?;
                }
                self.probe(&format!("{f}.ffn"), t(4), m as usize * 3072)?;
                pending = write(&f, "ffn", if moe && !fuse_moe_sum { t(18) } else { P::NULL })?;
            }
            if self.capture_taps
                && (self.capture_tap_cnt > 0 || !self.capture_tap_spans.is_empty())
                && let Some(df2) = &self.dflash2
                && let Some(tap_idx) = df2.tap_blocks.iter().position(|&id| id == bi)
            {
                if let Some([extra, wr, keep]) = pending.take() {
                    if res_i8 {
                        self.op(
                            "nano_write_i8",
                            m,
                            1,
                            1,
                            192,
                            &[t(1), res_s, t(4), extra, wr, keep],
                            &[],
                        )?;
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
                    }
                }
                let (read_logit, norm_w) = if matches!(df2.tap_mode, 3 | 5 | 6)
                    && bi + 1 < self.blocks.len()
                {
                    let na = format!("layers.{}", self.blocks[bi + 1].idx);
                    (
                        w(&format!("{na}.attention_connection.reader.read_logit")),
                        w(&format!("{na}.attention_norm.weight")),
                    )
                } else {
                    (w("wide_residual_readout.read_logit"), w("norm.weight"))
                };
                if !self.capture_tap_spans.is_empty() {
                    let tap_row_bytes = 5 * 3072 * 2;
                    for &(src_off, dst_off, cnt) in &self.capture_tap_spans {
                        if cnt == 0 {
                            continue;
                        }
                        let (res_src, off_arg) = if res_i8 {
                            self.op(
                                "nano_res_i8_to_bf16",
                                cnt,
                                1,
                                1,
                                192,
                                &[t(1), res_s, t(13)],
                                &[src_off],
                            )?;
                            (t(13), 0u32)
                        } else {
                            (t(1), src_off)
                        };
                        launch(
                            self.gpu,
                            "dflash2_nano",
                            "df2_tap_readout",
                            [cnt, 1, 1],
                            256,
                            &[
                                res_src,
                                read_logit,
                                norm_w,
                                df2.tap_buf.offset(dst_off as usize * tap_row_bytes),
                            ],
                            &[tap_idx as u32, df2.tap_mode, off_arg],
                        )?;
                    }
                } else {
                    let (res_src, off_arg) = if res_i8 {
                        self.op(
                            "nano_res_i8_to_bf16",
                            self.capture_tap_cnt,
                            1,
                            1,
                            192,
                            &[t(1), res_s, t(13)],
                            &[self.capture_tap_off],
                        )?;
                        (t(13), 0u32)
                    } else {
                        (t(1), self.capture_tap_off)
                    };
                    launch(
                        self.gpu,
                        "dflash2_nano",
                        "df2_tap_readout",
                        [self.capture_tap_cnt, 1, 1],
                        256,
                        &[res_src, read_logit, norm_w, df2.tap_buf],
                        &[tap_idx as u32, df2.tap_mode, off_arg],
                    )?;
                }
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
        )?;
        if !self.e3_taps.is_null() && !self.skip_e3_fuse {
            self.op("nano_e3_pack_tap", m, 1, 1, 256, &[t(2), self.e3_taps], &[2])?;
            self.proj("mtp_fc_3tap.weight", self.e3_taps, self.e3_fused, m, 3072, 9216)?;
            self.op(
                "nano_bf16_add_inplace",
                (m * 3072).div_ceil(256),
                1,
                1,
                256,
                &[self.e3_fused, t(2)],
                &[m * 3072],
            )?;
        }
        Ok(())
    }
}
