// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

impl runtime::Runtime<'_> {
    pub(crate) fn emit_logits(&self, hidden: P, rows: u32, dst: P) -> Result<()> {
        ensure!(
            (1..=32).contains(&rows),
            "unsupported NemoChonk logits row count"
        );
        let gpu = self.engine.gpu;
        let stream = gpu.default_stream();
        if self.mx_lm_head {
            let weight = self.engine.w.at("output.weight");
            let scales = self.engine.w.mx["output.weight"];
            return self
                .engine
                .mx_small_proj([hidden, weight, scales, dst], [rows, VOCAB, 3072]);
        }
        let output = self.engine.w.at("output.weight");
        if rows == 1 {
            launch(
                gpu,
                "gemv",
                "dense_gemv_bf16_fp32out",
                [VOCAB / 4, 1, 1],
                256,
                &[hidden, output, dst],
                &[VOCAB, 3072],
            )
        } else {
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                hidden.0, output.0, dst.0, rows, VOCAB, 3072, stream,
            )
        }
    }
}
