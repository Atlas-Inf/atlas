// SPDX-License-Identifier: AGPL-3.0-only
//! Vocabulary scoring. A verifier pair shares a weight read, including the Q2 scan.
//! Only selection is approximate in screened mode. Refine in FP32 to avoid BF16 ties.
use super::*;
impl Engine<'_> {
    pub fn head(&self, row: u32, screen: bool) -> Result<()> {
        self.score(row, 1, screen, VOCAB)
    }
    pub(crate) fn score(&self, start: u32, rows: u32, screen: bool, scan: u32) -> Result<()> {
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
            launch(
                self.gpu,
                Q2,
                "lm_head_q2_screen",
                [scan / 128, 1, 1],
                256,
                &[x, self.codes, self.scales, out, max],
                &[rows, scan, 3072, VOCAB],
            )?;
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
        for i in 0..rows as usize {
            // The next token is always at offset zero. In verify mode offset
            // four contains the first target choice for the acceptance test.
            self.op(
                "nano_best",
                1,
                1,
                1,
                1024,
                &[
                    out.offset(i * VOCAB as usize * 4),
                    if screen {
                        refined.offset(i * 8192)
                    } else {
                        P::NULL
                    },
                    count.offset(i * 8),
                    ids.offset(i * 8192),
                    self.token().offset(if self.parallel > 0 {
                        i * 4
                    } else {
                        (rows as usize - 1 - i) * 4
                    }),
                ],
                &[],
            )?;
        }
        Ok(())
    }
}
