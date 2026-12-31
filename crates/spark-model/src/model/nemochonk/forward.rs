// SPDX-License-Identifier: AGPL-3.0-only
//! Native TP1 Atlas forward pass. Bounded prompt and decode workspace.
//! All offsets are device byte offsets. No host routing in captured graphs.
use super::*;
mod embed;
mod gdp;
mod gdp_conv;
mod head;
mod lowp_expert;
mod lowp_mx;
mod lowp_nvproj;
mod lowp_pack;
mod prompt;
mod prompt_expert;
mod prompt_qkv;
mod prompt_window;
mod routed;
mod sparse;
mod transition;
mod trunk;
pub(crate) use prompt::tile;
pub(crate) use prompt::{MQA_WINDOW, layout};
pub(crate) use prompt::{group, grouped};
use weights::Weights;
pub const STATE: usize = 24 * 64 * 128 * 4;
pub const CONV: usize = 16896 * 3 * 2;
pub const REC: usize = (STATE + CONV) * 32;
const Q2: &str = "lm_head_q2_exact";
const CERT: &str = "lm_head_cert_int8";
pub(super) const W_SCALE: f32 = 1. / 256.;
pub(super) const ACT_G0: f32 = 8.0;
pub(super) const ACT_G1: f32 = 32.0;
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
    pub active_slot: std::sync::atomic::AtomicUsize,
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
    pub(crate) fn device_ptrs(&self) -> Vec<P> {
        let mut out = vec![
            self.base,
            self.kv,
            self.recurrent,
            self.saved,
            self.k_snap,
            self.hist_toks,
            self.hist_lens,
            self.scores,
            self.blk_max,
            self.codes,
            self.scales,
            self.cert_q,
            self.cert_scale,
            self.cert_err,
            self.cert_i8_q,
            self.cert_i8_scale,
            self.cert_i8_err,
            self.nv_scratch,
            self.segs_dev,
            self.sample_params,
            self.tree_meta,
            self.tree_kv,
            self.win_path,
            self.mtp_tree_buf,
            self.e3_taps,
            self.e3_fused,
        ];
        if let Some(pool) = &self.pool {
            out.push(pool.base);
        }
        out.extend(self.w.device_ptrs());
        out
    }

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
    pub(crate) fn recurrent_base(&self) -> P {
        self.recurrent
            .offset(self.active_slot.load(std::sync::atomic::Ordering::Relaxed) * REC)
    }
    pub(crate) fn kv_base(&self) -> P {
        self.kv.offset(
            self.active_slot.load(std::sync::atomic::Ordering::Relaxed)
                * self.kv_stride()
                * self.kv_row_bytes(),
        )
    }
    pub(crate) fn kv_stride(&self) -> usize {
        (8 + usize::from(!self.saved.is_null())) * self.cap as usize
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
        let has_tc_kernels = gpu.ships_kernel("nano", "nano_moe_tc_w1_nt1");
        let accelerated = has_tc_kernels
            && (!w.nv4.is_empty() || screen || draft || width > 8 || capacity > 1 || dynamic);
        if accelerated {
            w.transpose_w2_inplace(gpu, &blocks, draft)?;
            w.build_sparse_bf16_w2(gpu, &blocks)?;
        }
        let has_df2_env = std::env::var("NANO_DFLASH2")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
        // Use 0-ULP certified LM head in Spark mode too (unless NANO_CERT_HEAD=0).
        // Default greedy verification to block-64 affine Q4 (433 MiB, -1.36 ms/rd faster across
        // C1/C2/C4/C8) and also build a companion INT8 sidecar (805 MiB) for sampled verification
        // (0.0% overflow at T=1.0, min_p=0.005). Explicit NANO_CERT_Q4=0|1 always overrides.
        let cert_mode =
            screen && (w.nv4.is_empty() || std::env::var("NANO_CERT_HEAD").as_deref() != Ok("0"));
        let q2_greedy =
            screen && !w.nv4.is_empty() && std::env::var("NANO_Q2_GREEDY").as_deref() != Ok("0");
        let cert_q4 = cert_mode && std::env::var("NANO_CERT_Q4").as_deref() != Ok("0");
        let cert_dual = cert_mode
            && cert_q4
            && std::env::var("NANO_CERT_DUAL").as_deref() != Ok("0")
            && (has_df2_env || capacity > 1);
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
            .max(capacity.max(4) * cap as usize);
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
        let [
            codes,
            scales,
            cert_q,
            cert_scale,
            cert_err,
            cert_i8_q,
            cert_i8_scale,
            cert_i8_err,
        ] = head::init_sidecars(
            gpu,
            w.at("output.weight"),
            screen,
            draft,
            cert_mode,
            cert_q4,
            cert_dual,
            q2_greedy,
        )?;
        let dflash2: Option<dflash2::DFlash2> = None;
        let _ = model_dir;
        let (tree_meta, tree_kv, win_path, mtp_tree_buf) = if draft || dflash2.is_some() {
            (
                gpu.alloc(2048)?,
                gpu.alloc(if fp8_kv {
                    9 * 64 * 768
                } else {
                    9 * 16 * 640 * 2
                })?,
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
            (
                gpu.alloc(cap_rows * 3 * 3072 * 2)?,
                gpu.alloc(cap_rows * 3072 * 2)?,
            )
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
            active_slot: std::sync::atomic::AtomicUsize::new(0),
            pool,
            codes,
            scales,
            cert_q,
            cert_scale,
            cert_err,
            cert_q4,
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
}
