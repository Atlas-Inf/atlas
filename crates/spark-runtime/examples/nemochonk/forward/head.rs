// SPDX-License-Identifier: AGPL-3.0-only
//! Vocabulary scoring. A verifier pair shares a weight read, including the Q2 scan.
//! Only selection is approximate in screened mode. Refine in FP32 to avoid BF16 ties.
use super::*;
impl Engine<'_> {
    pub fn head(&self, row: u32, screen: bool) -> Result<()> {
        self.score(row, 1, screen, VOCAB, false)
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
        if screen {
            ensure!(!self.codes.is_null(), "screening disabled at load");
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
                launch(
                    self.gpu,
                    Q2,
                    "lm_head_q2_screen",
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
            launch(
                self.gpu,
                Q2,
                "lm_head_q2_filter",
                [scan / 2048, rows, 1],
                256,
                &[out, max, count, ids],
                &[scan, VOCAB],
            )?;
            self.op(
                "nano_refine",
                512,
                rows,
                1,
                256,
                &[x, w, refined, count, ids],
                &[],
            )?;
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
        let out = self.slot(13);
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
}
