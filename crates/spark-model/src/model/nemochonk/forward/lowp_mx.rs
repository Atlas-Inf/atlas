// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn mx_sparse_w2(&self, [x, w, sc, y]: [P; 4], [m, n, k]: [u32; 3]) -> Result<()> {
        for base in (0..m as usize).step_by(16) {
            let rows = (m as usize - base).min(16) as u32;
            let kname = if rows == 1 {
                "nano_mxfp8_sparse_w2_m1"
            } else if rows <= 4 {
                "nano_mxfp8_sparse_w2_m4"
            } else if rows <= 8 {
                "nano_mxfp8_sparse_w2_m8"
            } else {
                "nano_mxfp8_sparse_w2_m16"
            };
            launch(
                self.gpu,
                "nano",
                kname,
                [n / 32, 1, 1],
                256,
                &[
                    x.offset(base * k as usize * 2),
                    w,
                    sc,
                    y.offset(base * n as usize * 2),
                ],
                &[rows, n, k],
            )?;
        }
        Ok(())
    }

    pub(super) fn bf16_sparse_w2(&self, [x, wc, y]: [P; 3], [m, n, k]: [u32; 3]) -> Result<()> {
        for base in (0..m as usize).step_by(16) {
            let rows = (m as usize - base).min(16) as u32;
            let kname = if rows == 1 {
                "nano_bf16_sparse_w2_m1"
            } else if rows <= 4 {
                "nano_bf16_sparse_w2_m4"
            } else if rows <= 8 {
                "nano_bf16_sparse_w2_m8"
            } else {
                "nano_bf16_sparse_w2_m16"
            };
            launch(
                self.gpu,
                "nano",
                kname,
                [n / 32, 1, 1],
                256,
                &[
                    x.offset(base * k as usize * 2),
                    wc,
                    y.offset(base * n as usize * 2),
                ],
                &[rows, n, k],
            )?;
        }
        Ok(())
    }

    pub(crate) fn mx_small_proj(&self, [x, w, e, y]: [P; 4], [m, n, k]: [u32; 3]) -> Result<()> {
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            let name = match (rows <= 8, rows <= 16, self.w.tiled) {
                (true, _, true) => "mxfp8_gemv_tc8_tiled",
                (true, _, false) => "mxfp8_gemv_tc8",
                (false, true, true) => "mxfp8_gemv_tc16_tiled",
                (false, true, false) => "mxfp8_gemv_tc16",
                (false, false, true) => "mxfp8_gemv_tc32_tiled",
                (false, false, false) => "mxfp8_gemv_tc32",
            };
            launch(
                self.gpu,
                "mxfp8_gemv",
                name,
                [n / 16, 1, 1],
                256,
                &[
                    x.offset(base * k as usize * 2),
                    w,
                    e,
                    y.offset(base * n as usize * 2),
                ],
                &[rows, n, k, n],
            )?;
        }
        Ok(())
    }

    pub(super) fn quantize_input(&self, x: P, m: u32, k: u32) -> Result<()> {
        launch(
            self.gpu,
            "mxfp8_act_quant",
            "mxfp8_quant_act_bf16",
            [(m * k).div_ceil(2048), 1, 1],
            256,
            &[x, self.slot(14), self.slot(15)],
            &[m, k, k, k / 32],
        )
    }

    pub(super) fn mx_product_from(
        &self,
        x_q: P,
        x_sf: P,
        (weight, scale): (P, P),
        y: P,
        [m, n, k]: [u32; 3],
    ) -> Result<()> {
        let stream = self.gpu.default_stream();
        let chunk = Self::mx_chunk_m();
        if chunk > 0 && m > chunk {
            let mut base = 0u32;
            while base < m {
                let rows = (m - base).min(chunk);
                spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
                    x_q.offset(base as usize * k as usize).0,
                    x_sf.offset(base as usize * (k as usize / 32)).0,
                    weight.0,
                    scale.0,
                    y.offset(base as usize * n as usize * 2).0,
                    [rows, n, k],
                    stream,
                )?;
                base += rows;
            }
            return Ok(());
        }
        spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
            x_q.0,
            x_sf.0,
            weight.0,
            scale.0,
            y.0,
            [m, n, k],
            stream,
        )
    }

    pub(super) fn mx_product(&self, (weight, scale): (P, P), y: P, shape: [u32; 3]) -> Result<()> {
        self.mx_product_from(self.slot(14), self.slot(15), (weight, scale), y, shape)
    }

    pub(super) fn proj(&self, key: &str, x: P, y: P, m: u32, n: u32, k: u32) -> Result<()> {
        if self.wide(m) {
            if let Some(&(wt, sf)) = self.w.fp8.get(key) {
                profile::mark("mx_proj")?;
                self.quantize_input(x, m, k)?;
                return self.mx_product((wt, sf), y, [m, n, k]);
            }
            if let Some(&scale) = self.w.nv4.get(key) {
                profile::mark("nvfp4_proj")?;
                let w4a4 = if key.contains(".attention.") {
                    self.gdp_w4a4(key)
                } else {
                    self.w.w4a4_ffn >= 1
                };
                return self.nv_projection(key, [x, self.w.at(key), scale, y], [m, n, k], w4a4);
            }
            profile::mark("bf16_proj")?;
            let w = self
                .w
                .dense
                .get(key)
                .copied()
                .unwrap_or_else(|| self.w.at(key));
            return spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                x.0,
                w.0,
                y.0,
                m,
                n,
                k,
                self.gpu.default_stream(),
            );
        }
        if self.w.nv4_tiled.contains_key(key) || self.w.nv4.contains_key(key) {
            profile::mark("nvfp4_proj")?;
            let scale = self.w.nv4.get(key).copied().unwrap_or(P::NULL);
            return self.nv_projection(key, [x, self.w.at(key), scale, y], [m, n, k], false);
        }
        profile::mark(
            if self.w.mx.contains_key(key) || self.w.mx_col.contains_key(key) {
                "mx_proj"
            } else {
                "bf16_proj"
            },
        )?;
        let w = self.w.at(key);
        if let Some(&sc) = self.w.mx_col.get(key) {
            self.mx_sparse_w2([x, w, sc, y], [m, n, k])
        } else if let Some(&e) = self.w.mx.get(key) {
            self.mx_small_proj([x, w, e, y], [m, n, k])
        } else if let Some(&wc) = self.w.bf16_col.get(key) {
            self.bf16_sparse_w2([x, wc, y], [m, n, k])
        } else if self.accelerated && n <= 128 && k.is_multiple_of(8) {
            launch(
                self.gpu,
                "nano",
                "nano_bf16_small_n",
                [n, 1, 1],
                256,
                &[x, w, y],
                &[m, n, k],
            )
        } else if m > 8 {
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let kname = if rows <= 8 {
                    "nano_bf16_tc8"
                } else if rows <= 16 {
                    "nano_bf16_tc16"
                } else {
                    "nano_bf16_tc32"
                };
                launch(
                    self.gpu,
                    "nano",
                    kname,
                    [n.div_ceil(16), 1, 1],
                    256,
                    &[
                        x.offset(base * k as usize * 2),
                        w,
                        y.offset(base * n as usize * 2),
                    ],
                    &[rows, n, k],
                )?;
            }
            Ok(())
        } else if m == 1 {
            launch(
                self.gpu,
                "gemv",
                "dense_gemv_bf16",
                [n / 4, 1, 1],
                256,
                &[x, w, y],
                &[n, k],
            )
        } else {
            launch(
                self.gpu,
                "dense_gemv_bf16_batchm",
                "dense_gemv_bf16_batchm",
                [n / 4, 1, 1],
                256,
                &[x, w, y],
                &[m, n, k, n],
            )
        }
    }
}
