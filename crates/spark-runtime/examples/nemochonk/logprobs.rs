// SPDX-License-Identifier: AGPL-3.0-only
//! Teacher forcing with the running trunk and the original full vocabulary.
//! Row t scores token t+1. The last row yields one greedy completion token.
use super::*;
use spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out as gemm;

impl Session<'_> {
    pub(super) fn echo(&mut self, r: Request) -> Result<serde_json::Value> {
        ensure!(
            !r.mtp
                && !r.cache
                && !r.stream
                && r.sample.is_none()
                && !r.screen
                && r.images.is_empty()
                && r.max_tokens == 1
                && !r.serial,
            "logprobs require an uncached full-head text prompt and one output token"
        );
        self.prefix.clear();
        let start = Instant::now();
        let g = self.engine.gpu;
        g.memset_async(self.engine.recurrent, 0, REC, g.default_stream())?;
        let mut pos = 0;
        let n = r.ids.len();
        let mut values = Vec::with_capacity(n);
        let mut top = Vec::with_capacity(n);
        let mut maxima = Vec::with_capacity(n);
        while pos < n {
            let m = self.engine.tile(n - pos);
            self.upload(&r.ids[pos..pos + m])?;
            self.engine.skip_e3_fuse = true;
            let step_res = self.step(pos, m as u32, None, false);
            self.engine.skip_e3_fuse = false;
            step_res?;
            let e = &self.engine;
            // Reuse the largest attention scratch slab once the trunk is done.
            // Bound the projection even when the prompt is a million tokens.
            let width = ((e.slot(14).0 - e.slot(13).0) as usize / (4 * VOCAB as usize)).min(512);
            ensure!(width > 0, "head workspace too small");
            let mut targets = r.ids[pos + 1..(pos + m + 1).min(n)].to_vec();
            if pos + m == n {
                targets.push(VOCAB);
            }
            g.copy_h2d(
                &targets
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
                e.slot(4),
            )?;
            for i in (0..m).step_by(width) {
                let count = (m - i).min(width) as u32;
                gemm(
                    e.slot(2).offset(i * 6144).0,
                    e.w.at("output.weight").0,
                    e.slot(13).0,
                    count,
                    VOCAB,
                    3072,
                    g.default_stream(),
                )?;
                launch(
                    g,
                    "nano",
                    "nano_logprobs",
                    [count, 1, 1],
                    256,
                    &[
                        e.slot(13),
                        e.slot(4).offset(i * 4),
                        e.slot(3).offset(i * 12),
                    ],
                    &[VOCAB],
                )?;
            }
            let mut output = vec![0u8; 12 * m];
            g.copy_d2h(e.slot(3), &mut output)?;
            for row in output.chunks_exact(12) {
                let read = |i: usize| f32::from_le_bytes(row[i..i + 4].try_into().unwrap());
                let (lp, id, best) = (read(0), read(4) as u32, read(8));
                ensure!(
                    lp.is_finite() && best.is_finite() && id < VOCAB,
                    "invalid head scores"
                );
                values.push(lp);
                top.push(id);
                maxima.push(best);
            }
            pos += m;
        }
        let elapsed = start.elapsed().as_secs_f64();
        Ok(
            json!({"ids":[top[n-1]],"logprobs":values,"top_ids":top,"top_logprobs":maxima,
                  "prompt":n,"cached":0,"elapsed_s":elapsed,"ttft_s":elapsed,"decode_tps":0.0}),
        )
    }
}

#[test]
#[ignore = "requires idle SM121"]
fn device_teacher_forcing() -> Result<()> {
    use super::tests::{floats, put};
    let g = backend()?;
    let stride = VOCAB as usize;
    // Full-width reference with ties, an outlying value, and a final generated row.
    let mut x: Vec<_> = (0..3 * stride)
        .map(|i| ((i * 37) % 97) as f32 / 13. - 38.)
        .collect();
    x[stride + 113] = 40.;
    x[stride + 7] = 40.;
    let target = [301u32, 113, VOCAB];
    let labels = put(
        &g,
        &target
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let data = floats(&g, &x)?;
    let out = g.alloc(36)?;
    launch(
        &g,
        "nano",
        "nano_logprobs",
        [3, 1, 1],
        256,
        &[data, labels, out],
        &[VOCAB],
    )?;
    let mut bytes = [0u8; 36];
    g.copy_d2h(out, &mut bytes)?;
    for (i, row) in x.chunks_exact(stride).enumerate() {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let id = row.iter().position(|v| *v == max).unwrap();
        let z = row
            .iter()
            .map(|v| f64::from(*v - max).exp())
            .sum::<f64>()
            .ln();
        let score = row.get(target[i] as usize).copied().unwrap_or(max);
        let read = |idx: usize| f32::from_le_bytes(bytes[idx..idx + 4].try_into().unwrap());
        ensure!(
            (read(i * 12) as f64 - (f64::from(score - max) - z)).abs() < 2e-5,
            "wrong logprob"
        );
        ensure!(
            read(i * 12 + 4) as usize == id && (read(i * 12 + 8) as f64 + z).abs() < 2e-5,
            "top1"
        );
    }
    Ok(())
}
