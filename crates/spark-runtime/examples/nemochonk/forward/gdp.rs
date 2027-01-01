// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
impl Engine<'_> {
    pub(super) fn gdp_prequant(&self, a: &str, m: u32, idx: usize, prequant: bool) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{a}.{k}"));
        let state = self.recurrent.offset(idx * (STATE + CONV));
        let saved = if (m == 2 || self.parallel != 0 || self.seg_count > 0) && !self.saved.is_null()
        {
            self.saved.offset(idx * (STATE + CONV))
        } else {
            P::NULL
        };
        let mut hist = state.offset(STATE);
        let fuse_mode: u8 = std::env::var("NANO_FUSE_CONV_GDP")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(if self.w.nv4.is_empty() { 1 } else { 2 });
        let fused_conv_gdp = (self.seg_count > 0 || (self.wide(m) && self.accelerated))
            && fuse_mode > 0;
        let fused_qkv_ratios = if fused_conv_gdp
            && fuse_mode == 2
            && self.wide(m)
            && self.w.gdp_qkv_fused.contains_key(a)
        {
            Some(self.nv_gdp_qkv_fused(a, m, prequant)?)
        } else {
            None
        };
        let fused_gate = if fused_qkv_ratios.is_some() {
            true
        } else {
            self.qkv_prequant(a, m, [3072, 9216, 4608], prequant)?
        };
        if !fused_conv_gdp {
            if self.seg_count == 0 && self.wide(m) && self.accelerated {
                let q_out = t(13);
                let k_out = q_out.offset(m as usize * 3072 * 2);
                let v_out = k_out.offset(m as usize * 9216 * 2);
                self.op(
                    "nano_conv_qkv_vec",
                    (16896u32 / 8).div_ceil(256),
                    m.div_ceil(64),
                    1,
                    256,
                    &[
                        t(5),
                        t(6),
                        t(7),
                        w("q_conv1d.weight"),
                        w("k_conv1d.weight"),
                        w("v_conv1d.weight"),
                        hist,
                        q_out,
                        k_out,
                        v_out,
                    ],
                    &[m],
                )?;
                let mut h_dst = hist;
                for (n, i) in [(3072usize, 5), (9216, 6), (4608, 7)] {
                    self.gpu.copy_d2d_async(
                        t(i).offset((m as usize - 3) * n * 2),
                        h_dst,
                        n * 6,
                        self.gpu.default_stream(),
                    )?;
                    h_dst = h_dst.offset(n * 6);
                }
            } else if self.seg_count == 0 && !self.wide(m) {
                let saved_conv = if saved.is_null() {
                    P::NULL
                } else {
                    saved.offset(STATE)
                };
                if self.tree_mode {
                    self.op(
                        "nano_conv_tree_qkv",
                        66,
                        1,
                        1,
                        256,
                        &[
                            t(5),
                            t(6),
                            t(7),
                            w("q_conv1d.weight"),
                            w("k_conv1d.weight"),
                            w("v_conv1d.weight"),
                            hist,
                            saved_conv,
                            self.k_snap.offset(idx * (STATE + CONV) + STATE),
                            self.pos(),
                            self.tree_meta,
                        ],
                        &[],
                    )?;
                } else if self.parallel != 0 && self.mtp_step > 2 {
                    self.op(
                        "nano_conv_lanes_k_qkv",
                        66,
                        self.parallel,
                        1,
                        256,
                        &[
                            t(5),
                            t(6),
                            t(7),
                            w("q_conv1d.weight"),
                            w("k_conv1d.weight"),
                            w("v_conv1d.weight"),
                            hist,
                            saved_conv,
                            self.k_snap.offset(idx * (STATE + CONV) + STATE),
                            self.pos(),
                        ],
                        &[],
                    )?;
                } else if self.parallel != 0 {
                    self.op(
                        "nano_conv_lanes_qkv",
                        66,
                        self.parallel,
                        1,
                        256,
                        &[
                            t(5),
                            t(6),
                            t(7),
                            w("q_conv1d.weight"),
                            w("k_conv1d.weight"),
                            w("v_conv1d.weight"),
                            hist,
                            saved_conv,
                            self.pos(),
                        ],
                        &[],
                    )?;
                } else {
                    self.op(
                        "nano_conv_qkv",
                        66,
                        1,
                        1,
                        256,
                        &[
                            t(5),
                            t(6),
                            t(7),
                            w("q_conv1d.weight"),
                            w("k_conv1d.weight"),
                            w("v_conv1d.weight"),
                            hist,
                            saved_conv,
                        ],
                        &[m],
                    )?;
                }
            } else {
            for (c, n, i) in [("q", 3072, 5), ("k", 9216, 6), ("v", 4608, 7)] {
                if self.seg_count > 0 {
                    let tmp = t(13).offset(
                        match i {
                            5 => 0,
                            6 => 3072,
                            _ => 12288,
                        } * m as usize
                            * 2,
                    );
                    let hist_saved = if saved.is_null() {
                        P::NULL
                    } else {
                        saved.offset((hist.0 - state.0) as usize)
                    };
                    self.op(
                        "nano_conv_varlen",
                        n / 256,
                        self.seg_max_len.div_ceil(32),
                        self.seg_count,
                        256,
                        &[
                            t(i),
                            w(&format!("{c}_conv1d.weight")),
                            hist,
                            hist_saved,
                            tmp,
                            self.segs_dev,
                        ],
                        &[n],
                    )?;
                    self.op(
                        "nano_conv_hist_varlen",
                        n / 256,
                        self.seg_count,
                        1,
                        256,
                        &[t(i), hist, hist_saved, self.segs_dev],
                        &[n],
                    )?;
                } else if self.wide(m) {
                    let tmp = t(13).offset(
                        match i {
                            5 => 0,
                            6 => 3072,
                            _ => 12288,
                        } * m as usize
                            * 2,
                    );
                    self.op(
                        "nano_conv_rows",
                        n / 256,
                        m.div_ceil(32),
                        1,
                        256,
                        &[t(i), w(&format!("{c}_conv1d.weight")), hist, tmp],
                        &[n, m],
                    )?;
                    self.gpu.copy_d2d_async(
                        t(i).offset((m as usize - 3) * n as usize * 2),
                        hist,
                        n as usize * 6,
                        self.gpu.default_stream(),
                    )?;
                } else if self.tree_mode {
                    let off = (hist.0 - state.0) as usize;
                    self.op(
                        "nano_conv_tree",
                        n / 256,
                        1,
                        1,
                        256,
                        &[
                            t(i),
                            w(&format!("{c}_conv1d.weight")),
                            hist,
                            saved.offset(off),
                            self.k_snap.offset(idx * (STATE + CONV) + off),
                            self.pos(),
                            self.tree_meta,
                        ],
                        &[n],
                    )?;
                } else if self.parallel != 0 && self.mtp_step > 2 {
                    let off = (hist.0 - state.0) as usize;
                    self.op(
                        "nano_conv_lanes_k",
                        n / 256,
                        self.parallel,
                        1,
                        256,
                        &[
                            t(i),
                            w(&format!("{c}_conv1d.weight")),
                            hist,
                            saved.offset(off),
                            self.k_snap.offset(idx * (STATE + CONV) + off),
                            self.pos(),
                        ],
                        &[n],
                    )?;
                } else if self.parallel != 0 {
                    self.op(
                        "nano_conv_lanes",
                        n / 256,
                        self.parallel,
                        1,
                        256,
                        &[
                            t(i),
                            w(&format!("{c}_conv1d.weight")),
                            hist,
                            saved.offset((hist.0 - state.0) as usize),
                            self.pos(),
                        ],
                        &[n],
                    )?;
                } else {
                    self.op(
                        "nano_conv",
                        n / 256,
                        1,
                        1,
                        256,
                        &[
                            t(i),
                            w(&format!("{c}_conv1d.weight")),
                            hist,
                            if saved.is_null() {
                                saved
                            } else {
                                saved.offset((hist.0 - state.0) as usize)
                            },
                        ],
                        &[n, m],
                    )?;
                }
                hist = hist.offset(n as usize * 6);
            }
            }
        }
        let fused_bd = fused_conv_gdp
            && fuse_mode == 2
            && self.wide(m)
            && self.w.has(&format!("{a}.w_bd.weight"));
        if fused_qkv_ratios.is_some() {
            // w_beta, w_decay, wo_gate already computed inside t(5) [m, 18560]!
        } else if !self.wide(m) && self.accelerated {
            profile::mark("bf16_proj")?;
            KernelLaunch::new(self.gpu, self.gpu.kernel("nano", "nano_bf16_small_n_pair")?)
                .grid([72 + 24, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(t(2))
                .arg_u32(m)
                .arg_u32(3072)
                .arg_ptr(w("w_beta.weight"))
                .arg_ptr(t(8))
                .arg_u32(72)
                .arg_ptr(w("w_decay.weight"))
                .arg_ptr(t(9))
                .arg_u32(24)
                .launch(self.gpu.default_stream())?;
            if !fused_gate {
                self.proj(&format!("{a}.wo_gate.weight"), t(2), t(10), m, 1536, 3072)?;
            }
        } else if fused_bd {
            let wbd_nv4_key = format!("{a}.w_bd_nv4.weight");
            if prequant && self.w.nv4.contains_key(&wbd_nv4_key) {
                profile::mark("nvfp4_qkv")?;
                let s2 = self.w.nv4_scale.get(&wbd_nv4_key).copied().unwrap_or(1. / 256.);
                self.nv_w4a4_gemm(
                    w("w_bd_nv4.weight"),
                    self.w.nv4[&wbd_nv4_key],
                    s2,
                    t(8),
                    [m, 128, 3072],
                )?;
            } else {
                profile::mark("bf16_proj")?;
                let m_pad = m.next_multiple_of(8);
                spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                    t(2).0,
                    w("w_bd.weight").0,
                    t(8).0,
                    m_pad,
                    128,
                    3072,
                    self.gpu.default_stream(),
                )?;
            }
            if !fused_gate {
                self.proj(&format!("{a}.wo_gate.weight"), t(2), t(10), m, 1536, 3072)?;
            }
        } else {
            for (k, n, i) in [("w_beta", 72, 8), ("w_decay", 24, 9), ("wo_gate", 1536, 10)] {
                if i == 10 && fused_gate {
                    continue;
                }
                self.proj(&format!("{a}.{k}.weight"), t(2), t(i), m, n, 3072)?;
            }
        }
        if fused_conv_gdp {
            let batch = if self.seg_count > 0 {
                self.seg_count
            } else {
                1
            };
            let segs = if self.seg_count > 0 {
                self.segs_dev
            } else {
                P::NULL
            };
            if let Some(ratios) = fused_qkv_ratios {
                let kname = "nano_gdp_chunk_tc_dv32_w16_strided";
                profile::mark(kname)?;
                let y_fused = t(5);
                KernelLaunch::new(self.gpu, self.gpu.kernel("nano", kname)?)
                    .grid([2, 24, batch])
                    .block([512, 1, 1])
                    .shared_mem(78464u32)
                    .arg_ptr(y_fused)
                    .arg_ptr(y_fused.offset(3072 * 2))
                    .arg_ptr(y_fused.offset(12288 * 2))
                    .arg_ptr(w("q_conv1d.weight"))
                    .arg_ptr(w("k_conv1d.weight"))
                    .arg_ptr(w("v_conv1d.weight"))
                    .arg_ptr(y_fused.offset(18432 * 2))
                    .arg_ptr(P::NULL)
                    .arg_ptr(w("decay.A_log"))
                    .arg_ptr(w("decay.dt_bias"))
                    .arg_ptr(state)
                    .arg_ptr(saved)
                    .arg_ptr(t(11))
                    .arg_ptr(segs)
                    .arg_u32(m)
                    .arg_f32(ratios[0])
                    .arg_f32(ratios[1])
                    .arg_f32(ratios[3])
                    .launch(self.gpu.default_stream())?;
            } else {
                let (kname, gx, threads, smem) = if fuse_mode == 3 {
                    ("nano_gdp_chunk_tc_fast", 4, 256, 0u32)
                } else if fuse_mode == 2 {
                    ("nano_gdp_chunk_tc_dv32_w16", 2, 512, 78464u32)
                } else {
                    ("nano_gdp_chunk_tc_conv", 4, 256, 0u32)
                };
                profile::mark(kname)?;
                KernelLaunch::new(self.gpu, self.gpu.kernel("nano", kname)?)
                    .grid([gx, 24, batch])
                    .block([threads, 1, 1])
                    .shared_mem(smem)
                    .arg_ptr(t(5))
                    .arg_ptr(t(6))
                    .arg_ptr(t(7))
                    .arg_ptr(w("q_conv1d.weight"))
                    .arg_ptr(w("k_conv1d.weight"))
                    .arg_ptr(w("v_conv1d.weight"))
                    .arg_ptr(t(8))
                    .arg_ptr(if fused_bd { P::NULL } else { t(9) })
                    .arg_ptr(w("decay.A_log"))
                    .arg_ptr(w("decay.dt_bias"))
                    .arg_ptr(state)
                    .arg_ptr(saved)
                    .arg_ptr(t(11))
                    .arg_ptr(segs)
                    .arg_u32(m)
                    .launch(self.gpu.default_stream())?;
            }
        } else if self.seg_count > 0 || (self.wide(m) && self.accelerated) {
            let q = t(13);
            let k = q.offset(m as usize * 3072 * 2);
            let v = k.offset(m as usize * 9216 * 2);
            let batch = if self.seg_count > 0 {
                self.seg_count
            } else {
                1
            };
            let segs = if self.seg_count > 0 {
                self.segs_dev
            } else {
                P::NULL
            };
            self.op(
                "nano_gdp_chunk_tc",
                4,
                24,
                batch,
                256,
                &[
                    q,
                    k,
                    v,
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    saved,
                    t(11),
                    segs,
                ],
                &[m],
            )?;
        } else if self.wide(m) {
            let q = t(13);
            let k = q.offset(m as usize * 3072 * 2);
            let v = k.offset(m as usize * 9216 * 2);
            let data = t(7);
            self.op(
                "nano_factors",
                24,
                m,
                1,
                128,
                &[
                    q,
                    k,
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    data,
                    t(5),
                    t(6),
                ],
                &[],
            )?;
            self.op(
                "nano_recur",
                24,
                8,
                1,
                256,
                &[t(5), t(6), v, data, state, t(11)],
                &[m],
            )?;
        } else if self.tree_mode {
            self.op(
                "nano_gdp_tree",
                24,
                8,
                1,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                    self.k_snap.offset(idx * (STATE + CONV)),
                    self.pos(),
                    self.tree_meta,
                ],
                &[],
            )?;
        } else if self.parallel != 0 && self.mtp_step > 2 {
            self.op(
                "nano_gdp_lanes_k",
                24,
                8,
                self.parallel,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                    self.k_snap.offset(idx * (STATE + CONV)),
                    self.pos(),
                ],
                &[],
            )?;
        } else if self.parallel != 0 {
            self.op(
                "nano_gdp_lanes",
                24,
                8,
                self.parallel,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                    self.pos(),
                ],
                &[],
            )?;
        } else {
            self.op(
                "nano_gdp",
                24,
                8,
                1,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                ],
                &[m],
            )?;
        }
        let wo_key = format!("{a}.wo.weight");
        if fused_conv_gdp && fuse_mode == 2 {
            let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1024);
            let m_pad = m.next_multiple_of(128);
            let wo_mx = self.wide(m) && self.w.fp8.contains_key(&wo_key);
            let wo_nv4_1t = !wo_mx
                && self.wide(m)
                && self.w.nv4.contains_key(&wo_key)
                && self.w.w4a4_gdp
                && (self.w.w4a4_2term == 0 || (self.w.w4a4_2term == 3 && m >= w4_min_m));
            let launch_gate = |grid_x: u32, q_out: P, sf_out: P, q_mode: u32| -> Result<()> {
                if let Some(ratios) = fused_qkv_ratios {
                    profile::mark("nano_gate_bf16_quant")?;
                    KernelLaunch::new(
                        self.gpu,
                        self.gpu.kernel("nano", "nano_gate_bf16_quant_strided")?,
                    )
                    .grid([grid_x, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(t(11))
                    .arg_ptr(t(5).offset(16896 * 2))
                    .arg_ptr(w("o_norm.weight"))
                    .arg_ptr(q_out)
                    .arg_ptr(sf_out)
                    .arg_u32(q_mode)
                    .arg_u32(m)
                    .arg_u32(18560)
                    .arg_f32(ratios[2])
                    .launch(self.gpu.default_stream())
                } else {
                    self.op(
                        "nano_gate_bf16_quant",
                        grid_x,
                        1,
                        1,
                        256,
                        &[t(11), t(10), w("o_norm.weight"), q_out, sf_out],
                        &[q_mode, m],
                    )
                }
            };
            if wo_mx {
                launch_gate(3 * m_pad, t(14), t(15), 1)?;
                profile::mark("mx_proj")?;
                return self.mx_product(self.w.fp8[&wo_key], t(4), [m, 3072, 1536]);
            }
            if wo_nv4_1t {
                launch_gate(3 * m_pad, t(14), t(16), if self.w.nv4_wht { 3 } else { 2 })?;
                profile::mark("nvfp4_proj")?;
                let s2 = self.w.nv4_scale.get(&wo_key).copied().unwrap_or(1. / 256.);
                return self.nv_w4a4_gemm(
                    self.w.at(&wo_key),
                    self.w.nv4[&wo_key],
                    s2,
                    t(4),
                    [m, 3072, 1536],
                );
            }
            launch_gate(3 * m, t(12), P::NULL, 0)?;
            return self.proj(&wo_key, t(12), t(4), m, 3072, 1536);
        }
        self.op(
            "nano_gate",
            24 * m,
            1,
            1,
            64,
            &[t(11), t(10), w("o_norm.weight"), t(12)],
            &[],
        )?;
        self.proj(&wo_key, t(12), t(4), m, 3072, 1536)
    }
}
