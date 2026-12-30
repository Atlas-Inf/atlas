// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn gdp_conv(
        &self,
        a: &str,
        m: u32,
        idx: usize,
        state: P,
        saved: P,
        mut hist: P,
    ) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{a}.{k}"));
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
        Ok(())
    }
}
