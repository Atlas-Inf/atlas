// SPDX-License-Identifier: AGPL-3.0-only
//! Opt-in Nano NVFP4. Use the same scale convention for GLM tensor-core
//! GEMV, Qwen RNE weight conversion and the Inkling grouped matrix tile.
use super::*;
const W_SCALE: f32 = 1. / 256.;
impl Engine<'_> {
    pub(super) fn nv_quant(&self, x: P, m: u32, k: u32) -> Result<()> {
        self.pack4(
            x,
            self.slot(13),
            self.slot(13).offset(m as usize * k as usize / 2),
            m,
            k,
        )
    }
    fn pack4(&self, x: P, out: P, sc: P, m: u32, k: u32) -> Result<()> {
        let groups = m * k / 16;
        KernelLaunch::new(
            self.gpu,
            self.gpu.kernel("nano_w4", "moe_w4a4_quant_input")?,
        )
        .grid([groups.div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(out)
        .arg_ptr(sc)
        .arg_f32(8.)
        .arg_u32(groups)
        .launch(self.gpu.default_stream())?;
        if out.0 == self.slot(14).0 {
            let inner = k / 16;
            launch(
                self.gpu,
                "mxfp8_act_quant",
                "mxfp8_lt_scale_tile",
                [(m.next_multiple_of(128) * inner).div_ceil(256), 1, 1],
                256,
                &[sc, self.slot(16)],
                &[m, inner, inner, inner],
            )?;
        }
        Ok(())
    }
    pub(super) fn nv_tile(&self, [w, s, y]: [P; 3], [m, n, k]: [u32; 3], op: u32) -> Result<()> {
        if op == 0 {
            return spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
                [self.slot(14).0, self.slot(16).0],
                [w.0, s.offset(n as usize * k as usize / 16).0],
                y.0,
                [m, n, k],
                W_SCALE / 8.,
                self.gpu.default_stream(),
            );
        }
        let (x, xs, tiles) = {
            let size = m as usize * k as usize * if op == 1 { 1 } else { 10 };
            let base = self.slot(if op == 1 { 13 } else { 9 });
            (base, base.offset(size / 2), prompt::max_tiles(m))
        };
        launch(
            self.gpu,
            "nano_w4",
            "nano_w4_tile",
            [n / 128, tiles, 1],
            256,
            &[x, xs, w, s, self.slot(20), y],
            &[m, n, k, op],
        )
    }
    pub(super) fn nv_projection(
        &self,
        [x, w, scale, y]: [P; 4],
        [m, n, k]: [u32; 3],
    ) -> Result<()> {
        if self.wide(m) {
            self.pack4(x, self.slot(14), self.slot(15), m, k)?;
            return self.nv_tile([w, scale, y], [m, n, k], 0);
        }
        KernelLaunch::new(self.gpu, self.gpu.kernel("w4a16_gemv", "w4a16_gemv_tc8")?)
            .grid([n / 16, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(w)
            .arg_ptr(scale)
            .arg_f32(W_SCALE)
            .arg_ptr(y)
            .arg_u32(m)
            .arg_u32(n)
            .arg_u32(k)
            .launch(self.gpu.default_stream())
    }
    pub(super) fn nv_qkv(&self, keys: &[String; 3], m: u32, ns: [u32; 3]) -> Result<()> {
        profile::mark("nvfp4_qkv")?;
        if self.wide(m) {
            self.pack4(self.slot(2), self.slot(14), self.slot(15), m, 3072)?;
            for (j, key) in keys.iter().enumerate() {
                self.nv_tile(
                    [self.w.at(key), self.w.nv4[key], self.slot(j + 5)],
                    [m, ns[j], 3072],
                    0,
                )?;
            }
            if ns[0] == 3072 {
                let gate = keys[0].replace(".wq.weight", ".wo_gate.weight");
                self.nv_tile(
                    [self.w.at(&gate), self.w.nv4[&gate], self.slot(10)],
                    [m, 1536, 3072],
                    0,
                )?;
            }
            return Ok(());
        }
        let mut launch = KernelLaunch::new(
            self.gpu,
            self.gpu.kernel("w4a16_gemv", "w4a16_gemv_tc8_parts")?,
        )
        .grid([ns.iter().sum::<u32>() / 16, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(self.slot(2))
        .arg_u32(m)
        .arg_u32(3072);
        let mut offset = 0;
        for (j, key) in keys.iter().enumerate() {
            launch = launch
                .arg_ptr(self.w.at(key))
                .arg_ptr(self.w.nv4[key])
                .arg_f32(W_SCALE)
                .arg_ptr(self.slot(5 + j))
                .arg_u32(ns[j]);
            if j > 0 {
                launch = launch.arg_u32(offset);
            }
            offset += ns[j] / 16;
        }
        launch.launch(self.gpu.default_stream())
    }
}
