// SPDX-License-Identifier: AGPL-3.0-only
//! Vocabulary scoring. A verifier pair shares a weight read, including the Q2 scan.
//! Only selection is approximate in screened mode. Refine in FP32 to avoid BF16 ties.
use super::*;

fn init_cert_i8(gpu: &dyn GpuBackend, w: P) -> Result<[P; 3]> {
    let cq = gpu.alloc(VOCAB as usize * 3072)?;
    let cs = gpu.alloc(VOCAB as usize * 4)?;
    let ce = gpu.alloc(VOCAB as usize * 4)?;
    launch(
        gpu,
        CERT,
        "lm_head_cert_row_stats",
        [VOCAB, 1, 1],
        256,
        &[w, cs, ce],
        &[VOCAB, 3072],
    )?;
    launch(
        gpu,
        CERT,
        "lm_head_cert_pack",
        [VOCAB / 16, 96, 1],
        32,
        &[w, cs, cq],
        &[VOCAB, 3072],
    )?;
    Ok([cq, cs, ce])
}

pub(super) fn init_sidecars(
    gpu: &dyn GpuBackend,
    w: P,
    screen: bool,
    draft: bool,
    cert_mode: bool,
    cert_q4: bool,
    cert_dp: bool,
    cert_dual: bool,
    q2_greedy: bool,
) -> Result<[P; 8]> {
    if cert_mode {
        let (cq, cs, ce) = if cert_q4 && cert_dp {
            // Dual-plane 0-ULP certified AffQ4: q_hi (201 MiB) + q_lo (201 MiB) + err_q4 (4 MiB) + err_hi (4 MiB).
            let plane_bytes = VOCAB as usize * 3072 / 4;
            let err_bytes = VOCAB as usize * 8 * 2;
            let cq = gpu.alloc(plane_bytes * 2)?;
            let cs = gpu.alloc(VOCAB as usize * (3072 / 64) * 4)?;
            let ce = gpu.alloc(err_bytes * 2)?;
            launch(
                gpu,
                CERT_Q4,
                "lm_head_cert_q4_pack_dp_seg8",
                [VOCAB / 16, 1, 1],
                256,
                &[w, cq, cq.offset(plane_bytes), cs, ce, ce.offset(err_bytes)],
                &[VOCAB, 3072],
            )?;
            (cq, cs, ce)
        } else if cert_q4 {
            let cq = gpu.alloc(VOCAB as usize * 3072 / 2)?;
            let cs = gpu.alloc(VOCAB as usize * (3072 / 64) * 4)?;
            let ce = gpu.alloc(VOCAB as usize * 8 * 2)?;
            launch(
                gpu,
                CERT_Q4,
                "lm_head_cert_q4_pack_seg8",
                [VOCAB / 16, 1, 1],
                256,
                &[w, cq, cs, ce],
                &[VOCAB, 3072],
            )?;
            (cq, cs, ce)
        } else {
            let [cq, cs, ce] = init_cert_i8(gpu, w)?;
            (cq, cs, ce)
        };
        let [i8q, i8s, i8e] = if cert_q4 && cert_dual {
            init_cert_i8(gpu, w)?
        } else {
            [P::NULL; 3]
        };
        let (codes, scales) = if draft || q2_greedy {
            let c = gpu.alloc(VOCAB as usize * 3072 / 4)?;
            let s = gpu.alloc(VOCAB as usize * 3072 / 16)?;
            launch(
                gpu,
                Q2,
                "lm_head_q2_quantize",
                [VOCAB / 16, 48, 1],
                32,
                &[w, c, s],
                &[VOCAB, 3072],
            )?;
            (c, s)
        } else {
            (P::NULL, P::NULL)
        };
        Ok([codes, scales, cq, cs, ce, i8q, i8s, i8e])
    } else if screen {
        let codes = gpu.alloc(VOCAB as usize * 3072 / 4)?;
        let scales = gpu.alloc(VOCAB as usize * 3072 / 16)?;
        launch(
            gpu,
            Q2,
            "lm_head_q2_quantize",
            [VOCAB / 16, 48, 1],
            32,
            &[w, codes, scales],
            &[VOCAB, 3072],
        )?;
        Ok([
            codes,
            scales,
            P::NULL,
            P::NULL,
            P::NULL,
            P::NULL,
            P::NULL,
            P::NULL,
        ])
    } else {
        Ok([P::NULL; 8])
    }
}

impl Engine<'_> {
    pub fn head(&self, row: u32, screen: bool) -> Result<()> {
        self.score(row, 1, screen, VOCAB, false)
    }
    pub(crate) fn score_draft(&self, start: u32, rows: u32, scan: u32) -> Result<()> {
        let x = self.slot(2).offset(start as usize * 6144);
        let w = self.w.at("output.weight");
        let (out, refined, max, count, ids) = (
            self.slot(13),
            self.slot(17),
            self.slot(21),
            self.slot(22),
            self.slot(23),
        );
        ensure!(!self.codes.is_null(), "draft Q2 screening unavailable");
        let top64 = std::env::var("NANO_DRAFT_TOP64").as_deref() != Ok("0");
        self.run_q2_screen(x, w, out, refined, max, count, ids, rows, scan, top64)?;
        self.op(
            "nano_best_batch",
            rows,
            1,
            1,
            1024,
            &[out, refined, count, ids, self.token()],
            &[0],
        )
    }
    pub(crate) fn score_draft_topk(
        &self,
        start: u32,
        rows: u32,
        scan: u32,
        top_ids: P,
        top_probs: P,
    ) -> Result<()> {
        let x = self.slot(2).offset(start as usize * 6144);
        let w = self.w.at("output.weight");
        let (out, refined, max, count, ids) = (
            self.slot(13),
            self.slot(17),
            self.slot(21),
            self.slot(22),
            self.slot(23),
        );
        ensure!(!self.codes.is_null(), "draft Q2 screening unavailable");
        let top64 = std::env::var("NANO_DRAFT_TOP64").as_deref() != Ok("0");
        self.run_q2_screen(x, w, out, refined, max, count, ids, rows, scan, top64)?;
        self.op(
            "nano_best_draft_topk",
            rows,
            1,
            1,
            256,
            &[refined, count, ids, self.token(), top_ids, top_probs],
            &[],
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn run_q2_screen(
        &self,
        x: P,
        w: P,
        out: P,
        refined: P,
        max: P,
        count: P,
        ids: P,
        rows: u32,
        scan: u32,
        draft: bool,
    ) -> Result<()> {
        launch(
            self.gpu,
            Q2,
            "lm_head_q2_init",
            [1, 1, 1],
            64,
            &[max, count],
            &[rows],
        )?;
        for base in (0..rows).step_by(32) {
            let batch = (rows - base).min(32);
            let kname = if batch <= 8 {
                "lm_head_q2_screen_8"
            } else if batch <= 16 {
                "lm_head_q2_screen_16"
            } else {
                "lm_head_q2_screen"
            };
            launch(
                self.gpu,
                Q2,
                kname,
                [scan / 128, 1, 1],
                256,
                &[
                    x.offset(base as usize * 6144),
                    self.codes,
                    self.scales,
                    out.offset(base as usize * VOCAB as usize * 2),
                    max.offset(base as usize * 4),
                ],
                &[batch, scan, 3072, VOCAB],
            )?;
        }
        if draft {
            launch(
                self.gpu,
                Q2,
                "lm_head_q2_top64_draft",
                [16, rows, 1],
                256,
                &[out, count, ids],
                &[scan, VOCAB],
            )?;
            self.op(
                "nano_refine",
                16,
                rows,
                1,
                256,
                &[x, w, refined, count, ids],
                &[],
            )
        } else {
            launch(
                self.gpu,
                Q2,
                "lm_head_q2_filter",
                [scan / 2048, rows, 1],
                256,
                &[out, max, count, ids],
                &[scan, VOCAB],
            )?;
            if scan == VOCAB {
                launch(
                    self.gpu,
                    Q2,
                    "lm_head_q2_check_overflow",
                    [1, 1, 1],
                    64,
                    &[max, count],
                    &[rows],
                )?;
                for base in (0..rows).step_by(32) {
                    let batch = (rows - base).min(32);
                    let kname = if batch <= 8 {
                        "lm_head_cert_q4_overflow_8"
                    } else if batch <= 16 {
                        "lm_head_cert_q4_overflow_16"
                    } else {
                        "lm_head_cert_q4_overflow_32"
                    };
                    launch(
                        self.gpu,
                        CERT_Q4,
                        kname,
                        [VOCAB / 128, 1, 1],
                        256,
                        &[
                            x.offset(base as usize * 6144),
                            w,
                            out.offset(base as usize * VOCAB as usize * 4),
                            count.offset(base as usize * 8),
                        ],
                        &[batch, VOCAB, 3072],
                    )?;
                }
            }
            self.op(
                "nano_refine",
                64,
                rows,
                1,
                256,
                &[x, w, refined, count, ids],
                &[],
            )
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn run_cert_screen(
        &self,
        x: P,
        w: P,
        out: P,
        refined: P,
        meta: P,
        count: P,
        ids: P,
        rows: u32,
        sample_params: P,
    ) -> Result<()> {
        profile::mark("cert_screen")?;
        let x_norms = meta;
        let exact_top = meta.offset(2048);
        let row_best = meta.offset(2560);
        let use_i8 = !self.cert_q4 || (!sample_params.is_null() && !self.cert_i8_q.is_null());
        if !use_i8 && self.cert_dp && sample_params.is_null() && rows <= 32 {
            // 3-Tier Dual-Plane 0-ULP Certified AffQ4 (2-bit coarse + conditional 2-bit fine).
            const N_SHORT: u32 = 32768;
            let plane_bytes = VOCAB as usize * 3072 / 4;
            let err_bytes = VOCAB as usize * 8 * 2;
            let q_hi = self.cert_q;
            let q_lo = self.cert_q.offset(plane_bytes);
            let err_q4 = self.cert_err;
            let err_hi = self.cert_err.offset(err_bytes);
            launch(
                self.gpu,
                CERT_Q4,
                "lm_head_cert_q4_init_seg8",
                [rows, 1, 1],
                256,
                &[x, x_norms, row_best, count],
                &[3072],
            )?;
            let short_k = if rows <= 8 {
                "lm_head_cert_dp_short_8"
            } else if rows <= 16 {
                "lm_head_cert_dp_short_16"
            } else {
                "lm_head_cert_dp_short_32"
            };
            launch(
                self.gpu,
                CERT_Q4,
                short_k,
                [N_SHORT / 128, 1, 1],
                256,
                &[x, q_hi, q_lo, self.cert_scale, out, row_best],
                &[rows, N_SHORT, 3072],
            )?;
            launch(
                self.gpu,
                CERT,
                "lm_head_cert_exact_top",
                [rows, 1, 1],
                64,
                &[x, w, row_best, exact_top],
                &[3072],
            )?;
            launch(
                self.gpu,
                CERT_Q4,
                "lm_head_cert_q4_filter_seg8_batch",
                [N_SHORT / 2048, 1, 1],
                256,
                &[
                    out,
                    x_norms,
                    err_q4,
                    exact_top,
                    row_best,
                    sample_params,
                    count,
                    ids,
                ],
                &[rows, N_SHORT],
            )?;
            let tail_k = if rows <= 8 {
                "lm_head_cert_dp_tail_8"
            } else if rows <= 16 {
                "lm_head_cert_dp_tail_16"
            } else {
                "lm_head_cert_dp_tail_32"
            };
            launch(
                self.gpu,
                CERT_Q4,
                tail_k,
                [(VOCAB - N_SHORT) / 128, 1, 1],
                256,
                &[
                    x,
                    q_hi,
                    q_lo,
                    self.cert_scale,
                    x_norms,
                    err_q4,
                    err_hi,
                    exact_top,
                    count,
                    ids,
                ],
                &[rows, N_SHORT, VOCAB, 3072],
            )?;
        } else if !use_i8 {
            launch(
                self.gpu,
                CERT_Q4,
                "lm_head_cert_q4_init_seg8",
                [rows, 1, 1],
                256,
                &[x, x_norms, row_best, count],
                &[3072],
            )?;
            for base in (0..rows).step_by(32) {
                let batch = (rows - base).min(32);
                let kname = if batch <= 8 {
                    "lm_head_cert_q4_screen_8"
                } else if batch <= 16 {
                    "lm_head_cert_q4_screen_16"
                } else {
                    "lm_head_cert_q4_screen_32"
                };
                launch(
                    self.gpu,
                    CERT_Q4,
                    kname,
                    [VOCAB / 128, 1, 1],
                    256,
                    &[
                        x.offset(base as usize * 6144),
                        self.cert_q,
                        self.cert_scale,
                        out.offset(base as usize * VOCAB as usize * 4),
                        row_best.offset(base as usize * 8),
                    ],
                    &[batch, VOCAB, 3072],
                )?;
            }
            launch(
                self.gpu,
                CERT,
                "lm_head_cert_exact_top",
                [rows, 1, 1],
                64,
                &[x, w, row_best, exact_top],
                &[3072],
            )?;
            if rows <= 32 {
                launch(
                    self.gpu,
                    CERT_Q4,
                    "lm_head_cert_q4_filter_seg8_batch",
                    [VOCAB / 2048, 1, 1],
                    256,
                    &[
                        out,
                        x_norms,
                        self.cert_err,
                        exact_top,
                        row_best,
                        sample_params,
                        count,
                        ids,
                    ],
                    &[rows, VOCAB],
                )?;
            } else {
                launch(
                    self.gpu,
                    CERT_Q4,
                    "lm_head_cert_q4_filter_seg8",
                    [VOCAB / 2048, rows, 1],
                    256,
                    &[
                        out,
                        x_norms,
                        self.cert_err,
                        exact_top,
                        row_best,
                        sample_params,
                        count,
                        ids,
                    ],
                    &[VOCAB],
                )?;
            }
            if !self.cert_i8_q.is_null() && std::env::var("NANO_CERT_I8_TIER").as_deref() == Ok("1")
            {
                profile::mark("cert_i8_fallback")?;
                for base in (0..rows).step_by(32) {
                    let batch = (rows - base).min(32);
                    let kname = if batch <= 8 {
                        "lm_head_cert_q4_i8_fallback_8"
                    } else if batch <= 16 {
                        "lm_head_cert_q4_i8_fallback_16"
                    } else {
                        "lm_head_cert_q4_i8_fallback_32"
                    };
                    launch(
                        self.gpu,
                        CERT_Q4,
                        kname,
                        [VOCAB / 128, 1, 1],
                        256,
                        &[
                            x.offset(base as usize * 6144),
                            self.cert_i8_q,
                            self.cert_i8_scale,
                            out.offset(base as usize * VOCAB as usize * 4),
                            count.offset(base as usize * 8),
                        ],
                        &[batch, VOCAB, 3072],
                    )?;
                }
                launch(
                    self.gpu,
                    CERT_Q4,
                    "lm_head_cert_q4_i8_prep",
                    [1, 1, 1],
                    64,
                    &[count],
                    &[rows],
                )?;
                launch(
                    self.gpu,
                    CERT_Q4,
                    "lm_head_cert_q4_i8_refilter",
                    [VOCAB / 2048, rows, 1],
                    256,
                    &[
                        out,
                        x_norms,
                        self.cert_i8_err,
                        exact_top,
                        row_best,
                        sample_params,
                        count,
                        ids,
                    ],
                    &[VOCAB],
                )?;
            }
        } else {
            let (cq, cs, ce) = if !self.cert_q4 {
                (self.cert_q, self.cert_scale, self.cert_err)
            } else {
                (self.cert_i8_q, self.cert_i8_scale, self.cert_i8_err)
            };
            launch(
                self.gpu,
                CERT,
                "lm_head_cert_init",
                [rows, 1, 1],
                256,
                &[x, x_norms, row_best, count],
                &[3072],
            )?;
            for base in (0..rows).step_by(32) {
                let batch = (rows - base).min(32);
                let kname = if batch <= 8 {
                    "lm_head_cert_screen_8"
                } else if batch <= 16 {
                    "lm_head_cert_screen_16"
                } else {
                    "lm_head_cert_screen_32"
                };
                launch(
                    self.gpu,
                    CERT,
                    kname,
                    [VOCAB / 128, 1, 1],
                    256,
                    &[
                        x.offset(base as usize * 6144),
                        cq,
                        cs,
                        out.offset(base as usize * VOCAB as usize * 4),
                        row_best.offset(base as usize * 8),
                    ],
                    &[batch, VOCAB, 3072],
                )?;
            }
            launch(
                self.gpu,
                CERT,
                "lm_head_cert_exact_top",
                [rows, 1, 1],
                64,
                &[x, w, row_best, exact_top],
                &[3072],
            )?;
            launch(
                self.gpu,
                CERT_Q4,
                "lm_head_cert_q4_filter_stoch",
                [VOCAB / 2048, rows, 1],
                256,
                &[
                    out,
                    x_norms,
                    ce,
                    exact_top,
                    row_best,
                    sample_params,
                    count,
                    ids,
                ],
                &[VOCAB],
            )?;
        }
        profile::mark("cert_overflow")?;
        for base in (0..rows).step_by(32) {
            let batch = (rows - base).min(32);
            let kname = if batch <= 8 {
                "lm_head_cert_q4_overflow_8"
            } else if batch <= 16 {
                "lm_head_cert_q4_overflow_16"
            } else {
                "lm_head_cert_q4_overflow_32"
            };
            launch(
                self.gpu,
                CERT_Q4,
                kname,
                [VOCAB / 128, 1, 1],
                256,
                &[
                    x.offset(base as usize * 6144),
                    w,
                    out.offset(base as usize * VOCAB as usize * 4),
                    count.offset(base as usize * 8),
                ],
                &[batch, VOCAB, 3072],
            )?;
        }
        profile::mark("cert_refine")?;
        self.op(
            "nano_refine",
            64,
            rows,
            1,
            256,
            &[x, w, refined, count, ids],
            &[],
        )
    }
    pub(crate) fn score(
        &self,
        start: u32,
        rows: u32,
        screen: bool,
        scan: u32,
        reverse: bool,
    ) -> Result<()> {
        let x = self.slot(2).offset(start as usize * 6144);
        let w = self.w.at("output.weight");
        // Reuse the attention scratch once all trunk layers have finished.
        let (out, refined, max, count, ids) = (
            self.slot(13),
            self.slot(17),
            self.slot(21),
            self.slot(22),
            self.slot(23),
        );
        if screen && self.q2_greedy && !self.codes.is_null() {
            self.run_q2_screen(x, w, out, refined, max, count, ids, rows, scan, false)?;
        } else if screen && !self.cert_q.is_null() {
            self.run_cert_screen(x, w, out, refined, max, count, ids, rows, P::NULL)?;
        } else if screen {
            ensure!(!self.codes.is_null(), "screening disabled at load");
            self.run_q2_screen(x, w, out, refined, max, count, ids, rows, scan, false)?;
        } else if rows == 2 {
            self.op("nano_head_pair", VOCAB / 4, 1, 1, 256, &[x, w, out], &[])?;
        } else if rows > 2 {
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                x.0,
                w.0,
                out.0,
                rows,
                VOCAB,
                3072,
                self.gpu.default_stream(),
            )?;
        } else {
            launch(
                self.gpu,
                "gemv",
                "dense_gemv_bf16_fp32out",
                [VOCAB / 4, 1, 1],
                256,
                &[x, w, out],
                &[VOCAB, 3072],
            )?;
        }
        self.op(
            "nano_best_batch",
            rows,
            1,
            1,
            1024,
            &[
                out,
                if screen { refined } else { P::NULL },
                count,
                ids,
                self.token(),
            ],
            &[u32::from(reverse)],
        )
    }

    pub(crate) fn score_sample(&self, start: u32, rows: u32) -> Result<()> {
        let x = self.slot(2).offset(start as usize * 6144);
        let w = self.w.at("output.weight");
        let (out, refined, max, count, ids) = (
            self.slot(13),
            self.slot(17),
            self.slot(21),
            self.slot(22),
            self.slot(23),
        );
        if !self.cert_q.is_null() {
            self.run_cert_screen(
                x,
                w,
                out,
                refined,
                max,
                count,
                ids,
                rows,
                self.sample_params,
            )?;
            return launch(
                self.gpu,
                CERT_Q4,
                "lm_head_cert_q4_sample",
                [rows, 1, 1],
                512,
                &[out, refined, count, ids, self.sample_params, self.token()],
                &[VOCAB],
            );
        }
        if rows == 2 {
            self.op("nano_head_pair", VOCAB / 4, 1, 1, 256, &[x, w, out], &[])?;
        } else if rows > 2 {
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                x.0,
                w.0,
                out.0,
                rows,
                VOCAB,
                3072,
                self.gpu.default_stream(),
            )?;
        } else {
            launch(
                self.gpu,
                "gemv",
                "dense_gemv_bf16_fp32out",
                [VOCAB / 4, 1, 1],
                256,
                &[x, w, out],
                &[VOCAB, 3072],
            )?;
        }
        self.op(
            "nano_sample_batch",
            rows,
            1,
            1,
            512,
            &[out, self.sample_params, self.token()],
            &[],
        )
    }

    /// Exact lossless speculative rejection sampling for DFlash2 (K in 1..15, rows = K + 1).
    /// Writes [accepted, y0..yK] into token()[OUT_OFF..] and sets pos()[0] = -K for commit_snap.
    pub(crate) fn score_df2_spec_sample(&self, k: u32, spec_buf: P) -> Result<()> {
        let rows = k + 1;
        let x = self.slot(2);
        let w = self.w.at("output.weight");
        let (out, refined, max, count, ids) = (
            self.slot(13),
            self.slot(17),
            self.slot(21),
            self.slot(22),
            self.slot(23),
        );
        ensure!(
            !self.cert_q.is_null(),
            "score_df2_spec_sample requires certified LM head"
        );
        self.run_cert_screen(
            x,
            w,
            out,
            refined,
            max,
            count,
            ids,
            rows,
            self.sample_params,
        )?;
        launch(
            self.gpu,
            CERT_Q4,
            "lm_head_cert_q4_spec_sample",
            [1, 1, 1],
            512,
            &[
                out,
                refined,
                count,
                ids,
                spec_buf,
                self.sample_params,
                self.token(),
                self.pos(),
            ],
            &[k, VOCAB],
        )
    }

    /// Exact 0.000000-KL multi-branch lossless Tree-DFlash2 stochastic sampling.
    pub(crate) fn score_df2_tree_sample(
        &self,
        s: u32,
        tree_meta: P,
        spec_buf: P,
        win_path: P,
    ) -> Result<()> {
        let x = self.slot(2);
        let w = self.w.at("output.weight");
        let (out, refined, max, count, ids) = (
            self.slot(13),
            self.slot(17),
            self.slot(21),
            self.slot(22),
            self.slot(23),
        );
        ensure!(
            !self.cert_q.is_null(),
            "score_df2_tree_sample requires certified LM head"
        );
        self.run_cert_screen(
            x,
            w,
            out,
            refined,
            max,
            count,
            ids,
            s,
            self.sample_params,
        )?;
        launch(
            self.gpu,
            CERT_Q4,
            "lm_head_cert_q4_tree_sample",
            [1, 1, 1],
            512,
            &[
                out,
                refined,
                count,
                ids,
                tree_meta,
                spec_buf,
                self.sample_params,
                self.token(),
                win_path,
                self.pos(),
            ],
            &[s, VOCAB],
        )
    }
}
