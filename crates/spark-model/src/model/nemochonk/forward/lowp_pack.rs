// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn nv_to_mxfp8(&self, w: P, sf: P, scale2: f32, n: u32, k: u32) -> Result<(P, P)> {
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
            .arg_f32(scale2)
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

    pub(super) fn nv_act_ptrs(&self, m: u32, k: u32) -> (P, P, P, P) {
        let x0 = self.slot(14);
        let x1 = x0.offset((m as usize * k as usize / 2).next_multiple_of(256));
        let sf0 = self.slot(16);
        let sf1 = sf0.offset((m as usize).next_multiple_of(128) * (k as usize / 16));
        (x0, sf0, x1, sf1)
    }

    pub(super) fn pack4_lt(&self, x: P, m: u32, k: u32, relu: bool) -> Result<()> {
        let groups = m.next_multiple_of(128) * (k / 16);
        let kname = if relu {
            "nano_relu_quant_nvfp4_lt"
        } else {
            "nano_quant_nvfp4_lt"
        };
        KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kname)?)
            .grid([groups.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(self.slot(14))
            .arg_ptr(self.slot(16))
            .arg_f32(ACT_G0)
            .arg_u32(m)
            .arg_u32(k)
            .launch(self.gpu.default_stream())
    }

    pub(super) fn pack4_2term(&self, x: P, m: u32, k: u32, relu: bool) -> Result<()> {
        let (x0, sf0, x1, sf1) = self.nv_act_ptrs(m, k);
        let groups = m.next_multiple_of(128) * (k / 16);
        let kname = if relu {
            "nano_relu_quant_nvfp4_2term"
        } else {
            "nano_quant_nvfp4_2term"
        };
        KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kname)?)
            .grid([groups.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(x0)
            .arg_ptr(sf0)
            .arg_ptr(x1)
            .arg_ptr(sf1)
            .arg_f32(ACT_G0)
            .arg_f32(ACT_G1)
            .arg_u32(m)
            .arg_u32(k)
            .launch(self.gpu.default_stream())
    }

    pub(super) fn nv4_chunk_m() -> u32 {
        static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CHUNK.get_or_init(|| {
            std::env::var("NANO_NV4_CHUNK_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| (v / 128) * 128)
                .unwrap_or(8192)
        })
    }

    pub(super) fn nv4_proj_chunk_m() -> u32 {
        static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CHUNK.get_or_init(|| {
            std::env::var("NANO_NV4_PROJ_CHUNK_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| (v / 128) * 128)
                .unwrap_or(4096)
        })
    }

    pub(super) fn mx_chunk_m() -> u32 {
        static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CHUNK.get_or_init(|| {
            std::env::var("NANO_MX_CHUNK_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| (v / 128) * 128)
                .unwrap_or(4096)
        })
    }

    pub(super) fn nv_w4a4_gemm(
        &self,
        w: P,
        sf: P,
        scale2: f32,
        y: P,
        [m, n, k]: [u32; 3],
    ) -> Result<()> {
        self.nv_w4a4_gemm_beta(w, sf, scale2, y, [m, n, k], 0.0)
    }

    pub(super) fn nv_w4a4_gemm_2term(
        &self,
        w: P,
        sf: P,
        scale2: f32,
        y: P,
        [m, n, k]: [u32; 3],
    ) -> Result<()> {
        let (x0, sf0, x1, sf1) = self.nv_act_ptrs(m, k);
        let w_sf = sf.offset(n as usize * k as usize / 16).0;
        let stream = self.gpu.default_stream();
        spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
            [x0.0, sf0.0],
            [w.0, w_sf],
            y.0,
            [m, n, k],
            scale2 / ACT_G0,
            0.0,
            stream,
        )?;
        spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
            [x1.0, sf1.0],
            [w.0, w_sf],
            y.0,
            [m, n, k],
            scale2 / ACT_G1,
            1.0,
            stream,
        )
    }

    pub(super) fn nv_w4a4_gemm_beta(
        &self,
        w: P,
        sf: P,
        scale2: f32,
        y: P,
        [m, n, k]: [u32; 3],
        beta: f32,
    ) -> Result<()> {
        let stream = self.gpu.default_stream();
        let w_sf = sf.offset(n as usize * k as usize / 16).0;
        let chunk = if n <= 4096 {
            Self::nv4_proj_chunk_m()
        } else {
            Self::nv4_chunk_m()
        };
        if chunk > 0 && m > chunk {
            let mut base = 0u32;
            while base < m {
                let rows = (m - base).min(chunk);
                spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                    [
                        self.slot(14).offset(base as usize * (k as usize / 2)).0,
                        self.slot(16).offset(base as usize * (k as usize / 16)).0,
                    ],
                    [w.0, w_sf],
                    y.offset(base as usize * n as usize * 2).0,
                    [rows, n, k],
                    scale2 / ACT_G0,
                    beta,
                    stream,
                )?;
                base += rows;
            }
            return Ok(());
        }
        spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
            [self.slot(14).0, self.slot(16).0],
            [w.0, w_sf],
            y.0,
            [m, n, k],
            scale2 / ACT_G0,
            beta,
            stream,
        )
    }

    pub(super) fn nv_relu_w2(
        &self,
        [x, w, sf, y]: [P; 4],
        scale2: f32,
        [m, n, k]: [u32; 3],
        two_term: bool,
        beta: f32,
    ) -> Result<()> {
        if two_term {
            self.pack4_2term(x, m, k, true)?;
            if beta == 0.0 {
                self.nv_w4a4_gemm_2term(w, sf, scale2, y, [m, n, k])
            } else {
                let (x0, sf0, x1, sf1) = self.nv_act_ptrs(m, k);
                let w_sf = sf.offset(n as usize * k as usize / 16).0;
                let stream = self.gpu.default_stream();
                spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                    [x0.0, sf0.0],
                    [w.0, w_sf],
                    y.0,
                    [m, n, k],
                    scale2 / ACT_G0,
                    beta,
                    stream,
                )?;
                spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                    [x1.0, sf1.0],
                    [w.0, w_sf],
                    y.0,
                    [m, n, k],
                    scale2 / ACT_G1,
                    1.0,
                    stream,
                )
            }
        } else {
            self.pack4_lt(x, m, k, true)?;
            if beta == 0.0 {
                self.nv_w4a4_gemm(w, sf, scale2, y, [m, n, k])
            } else {
                self.nv_w4a4_gemm_beta(w, sf, scale2, y, [m, n, k], beta)
            }
        }
    }
}
