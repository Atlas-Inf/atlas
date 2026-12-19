// SPDX-License-Identifier: AGPL-3.0-only
//! Hybrid NVFP4 decode + MXFP8 W8A8 / native SM121 W4A8 prefill.
//! Decode stays W4A16 (BF16 activations) up to 64 rows; prefill avoids 4-bit
//! activations completely by running MXFP8 W8A8 on dense projections and native
//! SM121 E4M3 x E2M1 (W4A8) on the checkpoint's unmodified MXFP4 routed experts.
use super::*;
const W_SCALE: f32 = 1. / 256.;

impl Engine<'_> {
    pub(super) fn nv_to_mxfp8(&self, w: P, sf: P, n: u32, k: u32) -> Result<(P, P)> {
        let q_out = self.nv_scratch;
        let sf_out = self.nv_scratch.offset(n as usize * k as usize);
        let blocks = n * (k / 32);
        KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", "nano_nvfp4_to_mxfp8")?)
            .grid([blocks.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(w)
            .arg_ptr(sf)
            .arg_ptr(q_out)
            .arg_ptr(sf_out)
            .arg_f32(W_SCALE)
            .arg_u32(n)
            .arg_u32(k)
            .launch(self.gpu.default_stream())?;
        Ok((q_out, sf_out))
    }

    pub(super) fn relu_quant_lt(&self, x: P, m: u32, k: u32) -> Result<()> {
        launch(
            self.gpu,
            "nano_w4",
            "nano_relu_mxfp8_quant_lt",
            [(m * (k / 8)).div_ceil(256), 1, 1],
            256,
            &[x, self.slot(14), self.slot(15)],
            &[m, k],
        )
    }

    pub(super) fn expert_w4a8(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        let tiles = prompt::max_tiles(m);
        profile::mark("expert_up")?;
        // Quantize routed down-proj output [m, 768] BF16 -> row-major MXFP8 in slot(13).
        let x_codes = t(13);
        let x_sf = x_codes.offset(m as usize * 768);
        launch(
            self.gpu,
            "nano_w4",
            "nano_mxfp8_quant_rowmajor",
            [(m * (768 / 8)).div_ceil(256), 1, 1],
            256,
            &[t(8), x_codes, x_sf],
            &[m, 768],
        )?;
        // w1: checkpoint MXFP4 x MXFP8 -> fused sq-ReLU -> contiguous sorted MXFP8 in slot(9).
        launch(
            self.gpu,
            "nano_w4",
            "nano_w4a8_tile",
            [4096 / 128, tiles, 1],
            256,
            &[
                x_codes,
                x_sf,
                w("experts.w1.weight"),
                w("experts.w1.weight_scale"),
                t(20),
                t(9),
            ],
            &[m, 4096, 768, 1],
        )?;
        profile::mark("expert_down")?;
        // w2: contiguous sorted MXFP8 in slot(9) x checkpoint MXFP4 -> scattered BF16 in slot(10).
        let mid_codes = t(9);
        let mid_sf = mid_codes.offset(m as usize * 10 * 4096);
        launch(
            self.gpu,
            "nano_w4",
            "nano_w4a8_down",
            [768 / 128, tiles, 1],
            128,
            &[
                mid_codes,
                mid_sf,
                w("experts.w2.weight"),
                w("experts.w2.weight_scale"),
                t(20),
                t(10),
            ],
            &[768, 4096],
        )
    }

    pub(super) fn nv_projection(
        &self,
        [x, w, scale, y]: [P; 4],
        [m, n, k]: [u32; 3],
    ) -> Result<()> {
        if self.wide(m) {
            self.quantize_input(x, m, k)?;
            let wt = self.nv_to_mxfp8(w, scale, n, k)?;
            return self.mx_product(wt, y, [m, n, k]);
        }
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            let kname = if rows <= 8 {
                "w4a16_gemv_tc8"
            } else if rows <= 16 {
                "w4a16_gemv_tc16"
            } else {
                "w4a16_gemv_tc32"
            };
            KernelLaunch::new(self.gpu, self.gpu.kernel("w4a16_gemv", kname)?)
                .grid([n / 16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x.offset(base * k as usize * 2))
                .arg_ptr(w)
                .arg_ptr(scale)
                .arg_f32(W_SCALE)
                .arg_ptr(y.offset(base * n as usize * 2))
                .arg_u32(rows)
                .arg_u32(n)
                .arg_u32(k)
                .launch(self.gpu.default_stream())?;
        }
        Ok(())
    }

    pub(super) fn nv_qkv(&self, keys: &[String; 3], m: u32, ns: [u32; 3]) -> Result<()> {
        profile::mark("nvfp4_qkv")?;
        if self.wide(m) {
            self.quantize_input(self.slot(2), m, 3072)?;
            for (j, key) in keys.iter().enumerate() {
                let wt = self.nv_to_mxfp8(self.w.at(key), self.w.nv4[key], ns[j], 3072)?;
                self.mx_product(wt, self.slot(5 + j), [m, ns[j], 3072])?;
            }
            if ns[0] == 3072 {
                let gate = keys[0].replace(".wq.weight", ".wo_gate.weight");
                let wt = self.nv_to_mxfp8(self.w.at(&gate), self.w.nv4[&gate], 1536, 3072)?;
                self.mx_product(wt, self.slot(10), [m, 1536, 3072])?;
            }
            return Ok(());
        }
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            let mut launch = KernelLaunch::new(
                self.gpu,
                self.gpu.kernel("w4a16_gemv", "w4a16_gemv_tc8_parts")?,
            )
            .grid([ns.iter().sum::<u32>() / 16, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(self.slot(2).offset(base * 3072 * 2))
            .arg_u32(rows)
            .arg_u32(3072);
            let mut offset = 0;
            for (j, key) in keys.iter().enumerate() {
                launch = launch
                    .arg_ptr(self.w.at(key))
                    .arg_ptr(self.w.nv4[key])
                    .arg_f32(W_SCALE)
                    .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                    .arg_u32(ns[j]);
                if j > 0 {
                    launch = launch.arg_u32(offset);
                }
                offset += ns[j] / 16;
            }
            launch.launch(self.gpu.default_stream())?;
        }
        Ok(())
    }

    pub(super) fn mx_small_proj(&self, [x, w, e, y]: [P; 4], [m, n, k]: [u32; 3]) -> Result<()> {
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

    pub(super) fn mx_product(&self, (weight, scale): (P, P), y: P, shape: [u32; 3]) -> Result<()> {
        spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
            self.slot(14).0,
            self.slot(15).0,
            weight.0,
            scale.0,
            y.0,
            shape,
            self.gpu.default_stream(),
        )
    }

    pub(super) fn proj(&self, key: &str, x: P, y: P, m: u32, n: u32, k: u32) -> Result<()> {
        if let Some(&scale) = self.w.nv4.get(key) {
            profile::mark("nvfp4_proj")?;
            return self.nv_projection([x, self.w.at(key), scale, y], [m, n, k]);
        }
        profile::mark(if self.w.mx.contains_key(key) {
            "mx_proj"
        } else {
            "bf16_proj"
        })?;
        let w = self.w.at(key);
        if self.wide(m) {
            if let Some(&(wt, sf)) = self.w.fp8.get(key) {
                self.quantize_input(x, m, k)?;
                return self.mx_product((wt, sf), y, [m, n, k]);
            }
            let w = self.w.dense.get(key).copied().unwrap_or(w);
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
        if let Some(&e) = self.w.mx.get(key) {
            self.mx_small_proj([x, w, e, y], [m, n, k])
        } else if m > 8 {
            launch(
                self.gpu,
                "nano",
                "nano_bf16_tc",
                [n.div_ceil(16), 1, 1],
                256,
                &[x, w, y],
                &[m, n, k],
            )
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
