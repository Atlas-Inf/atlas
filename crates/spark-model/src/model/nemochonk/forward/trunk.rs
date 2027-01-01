// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub fn trunk(&self, m: u32, indexed: bool) -> Result<()> {
        self.trunk_impl(m, indexed)
    }

    pub(super) fn trunk_impl(&self, m: u32, indexed: bool) -> Result<()> {
        ensure!((1..=self.width as u32).contains(&m), "unsupported tile");
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(k);
        let (res_i8, res_s) = self.embed_input(m)?;
        // On wide slabs defer each write until the next reader. Its
        // result and optional shortcut stay live in slots 4 and 18.
        let mut pending = None;
        let m_pad = m.next_multiple_of(128);
        let transition_ext = |writer, inputs, o2_mx| {
            self.transition_ext(m, m_pad, res_i8, res_s, writer, inputs, o2_mx)
        };
        let transition =
            |writer: Option<[P; 3]>, inputs: [P; 6]| transition_ext(writer, inputs, None);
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
                        "nano_transition_nvfp4_i8",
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
                        "nano_transition_nvfp4",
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
                            "nano_transition_nvfp4_i8",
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
                            "nano_transition_nvfp4",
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
                    let wt =
                        self.nv_to_mxfp8(self.w.at(&w2_key), self.w.nv4[&w2_key], s2, 3072, n)?;
                    self.mx_product(wt, t(4), [m, 3072, n])?;
                } else {
                    self.op("nano_relu", m * n / 256, 1, 1, 256, &[t(5)], &[])?;
                    self.proj(&w2_key, t(5), t(4), m, 3072, n)?;
                }
                pending = write(
                    &f,
                    "ffn",
                    if moe && !fuse_moe_sum { t(18) } else { P::NULL },
                )?;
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
        Ok(())
    }
}
