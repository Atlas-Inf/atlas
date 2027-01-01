// SPDX-License-Identifier: AGPL-3.0-only
//! Hybrid NVFP4 decode + MXFP8 W8A8 / native SM121 W4A8 prefill.
//! Decode stays W4A16 (BF16 activations) up to 64 rows; prefill avoids 4-bit
//! activations completely by running MXFP8 W8A8 on dense projections and native
//! SM121 E4M3 x E2M1 (W4A8) on the checkpoint's unmodified MXFP4 routed experts.
use super::*;
const W_SCALE: f32 = 1. / 256.;
const ACT_G0: f32 = 8.0;
const ACT_G1: f32 = 32.0;

impl Engine<'_> {
    pub(super) fn nv_to_mxfp8(&self, w: P, sf: P, scale2: f32, n: u32, k: u32) -> Result<(P, P)> {
        let q_out = self.nv_scratch;
        let sf_out = self.nv_scratch.offset(n as usize * k as usize);
        let blocks = n * (k / 32);
        let kname = if self.w.nv4_wht {
            "nano_nvfp4_to_mxfp8_wht"
        } else {
            "nano_nvfp4_to_mxfp8"
        };
        KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kname)?)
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

    fn nv_act_ptrs(&self, m: u32, k: u32) -> (P, P, P, P) {
        let x0 = self.slot(14);
        let x1 = x0.offset((m as usize * k as usize / 2).next_multiple_of(256));
        let sf0 = self.slot(16);
        let sf1 = sf0.offset((m as usize).next_multiple_of(128) * (k as usize / 16));
        (x0, sf0, x1, sf1)
    }

    fn pack4_lt(&self, x: P, m: u32, k: u32, relu: bool) -> Result<()> {
        let groups = m.next_multiple_of(128) * (k / 16);
        let kname = match (relu, self.w.nv4_wht) {
            (true, true) => "nano_relu_quant_nvfp4_lt_wht",
            (true, false) => "nano_relu_quant_nvfp4_lt",
            (false, true) => "nano_quant_nvfp4_lt_wht",
            (false, false) => "nano_quant_nvfp4_lt",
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

    fn pack4_2term(&self, x: P, m: u32, k: u32, relu: bool) -> Result<()> {
        let (x0, sf0, x1, sf1) = self.nv_act_ptrs(m, k);
        let groups = m.next_multiple_of(128) * (k / 16);
        let kname = match (relu, self.w.nv4_wht) {
            (true, true) => "nano_relu_quant_nvfp4_2term_wht",
            (true, false) => "nano_relu_quant_nvfp4_2term",
            (false, true) => "nano_quant_nvfp4_2term_wht",
            (false, false) => "nano_quant_nvfp4_2term",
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

    fn nv4_chunk_m() -> u32 {
        static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CHUNK.get_or_init(|| {
            std::env::var("NANO_NV4_CHUNK_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| (v / 128) * 128)
                .unwrap_or(8192)
        })
    }

    fn nv4_proj_chunk_m() -> u32 {
        static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CHUNK.get_or_init(|| {
            std::env::var("NANO_NV4_PROJ_CHUNK_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| (v / 128) * 128)
                .unwrap_or(4096)
        })
    }

    fn mx_chunk_m() -> u32 {
        static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CHUNK.get_or_init(|| {
            std::env::var("NANO_MX_CHUNK_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| (v / 128) * 128)
                .unwrap_or(4096)
        })
    }

    pub(super) fn nv_w4a4_gemm(&self, w: P, sf: P, scale2: f32, y: P, [m, n, k]: [u32; 3]) -> Result<()> {
        self.nv_w4a4_gemm_beta(w, sf, scale2, y, [m, n, k], 0.0)
    }

    fn nv_w4a4_gemm_2term(&self, w: P, sf: P, scale2: f32, y: P, [m, n, k]: [u32; 3]) -> Result<()> {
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

    fn nv_w4a4_gemm_beta(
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

    pub(super) fn expert_w4a8(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        let tiles = prompt::max_tiles(m);
        let exp_w4 = std::env::var("NANO_EXPERT_W4A4")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1);
        let exp_w4_min = std::env::var("NANO_EXPERT_W4A4_MIN_LAYER")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1024);
        let layer_idx = f
            .strip_prefix("layers.")
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0);
        let use_w4_up = self.w.w2_col && exp_w4 == 1 && layer_idx >= exp_w4_min && m >= w4_min_m;
        if use_w4_up {
            profile::mark("expert_up")?;
            let x_codes = t(13);
            let x_sf = x_codes.offset(m as usize * (768 / 2));
            KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", "nano_quant_nvfp4_rowmajor")?)
                .grid([(m * (768 / 16)).div_ceil(256), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(t(8))
                .arg_ptr(x_codes)
                .arg_ptr(x_sf)
                .arg_f32(ACT_G0)
                .arg_u32(m)
                .arg_u32(768)
                .launch(self.gpu.default_stream())?;
            if self.moe_down_red_active(f, m)
                && std::env::var("NANO_MOE_FUSED").as_deref() == Ok("1")
            {
                let bm64 = std::env::var("NANO_MOE_FUSED_BM").as_deref() != Ok("32");
                let (kname, gx, smem) = match (bm64, self.w.w1_s_tiled) {
                    (true, true) => ("nano_w4a4_moe_fused_red_bm64_st", 2u32, 83968u32),
                    (true, false) => ("nano_w4a4_moe_fused_red_bm64", 2u32, 83968u32),
                    (false, true) => ("nano_w4a4_moe_fused_red_bm32_st", 4u32, 67584u32),
                    (false, false) => ("nano_w4a4_moe_fused_red_bm32", 4u32, 67584u32),
                };
                self.gpu.memset_async(t(11), 0, m as usize * 768 * 2, self.gpu.default_stream())?;
                return KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kname)?)
                    .grid([gx, tiles, 1])
                    .block([512, 1, 1])
                    .shared_mem(smem)
                    .arg_ptr(x_codes)
                    .arg_ptr(x_sf)
                    .arg_ptr(w("experts.w1.weight"))
                    .arg_ptr(w("experts.w1.weight_scale"))
                    .arg_ptr(w("experts.w2.weight"))
                    .arg_ptr(w("experts.w2.weight_scale"))
                    .arg_ptr(t(20))
                    .arg_ptr(t(7))
                    .arg_ptr(t(11))
                    .launch(self.gpu.default_stream());
            }
            if std::env::var("NANO_MOE_UP_BN256").as_deref() != Ok("0") {
                let kname = if self.w.w1_s_tiled {
                    "nano_w4a4_up_bm128_bn256_st"
                } else {
                    "nano_w4a4_up_bm128_bn256"
                };
                KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kname)?)
                    .grid([1, tiles, 1])
                    .block([512, 1, 1])
                    .shared_mem(92672)
                    .arg_ptr(x_codes)
                    .arg_ptr(x_sf)
                    .arg_ptr(w("experts.w1.weight"))
                    .arg_ptr(w("experts.w1.weight_scale"))
                    .arg_ptr(t(20))
                    .arg_ptr(t(9))
                    .arg_u32(m)
                    .arg_u32(4096)
                    .arg_u32(768)
                    .launch(self.gpu.default_stream())?;
            } else {
                let kname = if self.w.w1_s_tiled {
                    "nano_w4a4_up_ares16_st"
                } else {
                    "nano_w4a4_up_ares16"
                };
                launch(
                    self.gpu,
                    "nano_w4",
                    kname,
                    [(4096 / (16 * 128)) * 2, tiles, 1],
                    256,
                    &[
                        x_codes,
                        x_sf,
                        w("experts.w1.weight"),
                        w("experts.w1.weight_scale"),
                        t(20),
                        t(9),
                    ],
                    &[m, 4096, 768],
                )?;
            }
            profile::mark("expert_down")?;
            let mid_codes = t(9);
            let mid_sf = mid_codes.offset(m as usize * 10 * (4096 / 2));
            if self.moe_down_red_active(f, m) {
                self.gpu.memset_async(t(11), 0, m as usize * 768 * 2, self.gpu.default_stream())?;
                return KernelLaunch::new(
                    self.gpu,
                    self.gpu.kernel("nano_w4", "nano_w4a4_down_col_bn256_red")?,
                )
                .grid([768 / 256, tiles, 1])
                .block([512, 1, 1])
                .shared_mem(86016)
                .arg_ptr(mid_codes)
                .arg_ptr(mid_sf)
                .arg_ptr(w("experts.w2.weight"))
                .arg_ptr(w("experts.w2.weight_scale"))
                .arg_ptr(t(20))
                .arg_ptr(t(7))
                .arg_ptr(t(11))
                .arg_u32(768)
                .arg_u32(4096)
                .launch(self.gpu.default_stream());
            }
            if std::env::var("NANO_MOE_DOWN_BN256").as_deref() != Ok("0") {
                return KernelLaunch::new(
                    self.gpu,
                    self.gpu.kernel("nano_w4", "nano_w4a4_down_col_bn256")?,
                )
                .grid([768 / 256, tiles, 1])
                .block([512, 1, 1])
                .shared_mem(86016)
                .arg_ptr(mid_codes)
                .arg_ptr(mid_sf)
                .arg_ptr(w("experts.w2.weight"))
                .arg_ptr(w("experts.w2.weight_scale"))
                .arg_ptr(t(20))
                .arg_ptr(t(10))
                .arg_u32(768)
                .arg_u32(4096)
                .launch(self.gpu.default_stream());
            }
            return launch(
                self.gpu,
                "nano_w4",
                "nano_w4a4_down_col_bk128",
                [768 / 128, tiles, 1],
                256,
                &[
                    mid_codes,
                    mid_sf,
                    w("experts.w2.weight"),
                    w("experts.w2.weight_scale"),
                    t(20),
                    t(10),
                ],
                &[768, 4096],
            );
        }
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
        let w4_down = self.w.w2_col && (exp_w4 == 2 || exp_w4 == 1);
        let tile_op = (if w4_down { 3u32 } else { 1u32 }) + if self.w.w1_s_tiled { 4u32 } else { 0u32 };
        // w1: checkpoint MXFP4 x MXFP8 -> fused sq-ReLU -> contiguous sorted MXFP8 (op=1) or NVFP4 (op=3).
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
            &[m, 4096, 768, tile_op],
        )?;
        profile::mark("expert_down")?;
        if w4_down {
            let mid_codes = t(9);
            let mid_sf = mid_codes.offset(m as usize * 10 * (4096 / 2));
            return launch(
                self.gpu,
                "nano_w4",
                "nano_w4a4_down_col_bk128",
                [768 / 128, tiles, 1],
                256,
                &[
                    mid_codes,
                    mid_sf,
                    w("experts.w2.weight"),
                    w("experts.w2.weight_scale"),
                    t(20),
                    t(10),
                ],
                &[768, 4096],
            );
        }
        // w2: contiguous sorted MXFP8 in slot(9) x checkpoint MXFP4 -> scattered BF16 in slot(10).
        let mid_codes = t(9);
        let mid_sf = mid_codes.offset(m as usize * 10 * 4096);
        launch(
            self.gpu,
            "nano_w4",
            if self.w.w2_col {
                "nano_w4a8_down_col"
            } else {
                "nano_w4a8_down"
            },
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
        key: &str,
        [x, w, scale, y]: [P; 4],
        [m, n, k]: [u32; 3],
        w4a4: bool,
    ) -> Result<()> {
        let scale2 = self.w.nv4_scale.get(key).copied().unwrap_or(W_SCALE);
        if self.wide(m) {
            if self.w.w4a4_2term >= 1 {
                let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(1024);
                let use_1term = (self.w.w4a4_2term == 3 && m >= w4_min_m)
                    || ((self.w.w4a4_2term == 2 || self.w.w4a4_2term == 4)
                        && key.contains(".attention.")
                        && self.gdp_w4a4(key));
                if use_1term {
                    self.pack4_lt(x, m, k, false)?;
                    return self.nv_w4a4_gemm(w, scale, scale2, y, [m, n, k]);
                }
                self.pack4_2term(x, m, k, false)?;
                return self.nv_w4a4_gemm_2term(w, scale, scale2, y, [m, n, k]);
            }
            if w4a4 {
                self.pack4_lt(x, m, k, false)?;
                return self.nv_w4a4_gemm(w, scale, scale2, y, [m, n, k]);
            }
            self.quantize_input(x, m, k)?;
            let wt = self.nv_to_mxfp8(w, scale, scale2, n, k)?;
            return self.mx_product(wt, y, [m, n, k]);
        }
        let sparse_max_m: u32 = std::env::var("NANO_SPARSE_NV4_MAX_M")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1);
        if m <= sparse_max_m
            && let Some(&(wc, sc)) = self.w.nv4_col.get(key)
        {
            for base in (0..m as usize).step_by(16) {
                let rows = (m as usize - base).min(16) as u32;
                let kname = if rows == 1 {
                    "nano_nvfp4_sparse_w2_m1"
                } else if rows <= 4 {
                    "nano_nvfp4_sparse_w2_m4"
                } else if rows <= 8 {
                    "nano_nvfp4_sparse_w2_m8"
                } else {
                    "nano_nvfp4_sparse_w2_m16"
                };
                KernelLaunch::new(self.gpu, self.gpu.kernel("nano", kname)?)
                    .grid([n / 64, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x.offset(base * k as usize * 2))
                    .arg_ptr(wc)
                    .arg_ptr(sc)
                    .arg_f32(scale2)
                    .arg_ptr(y.offset(base * n as usize * 2))
                    .arg_u32(rows)
                    .arg_u32(n)
                    .arg_u32(k)
                    .launch(self.gpu.default_stream())?;
            }
            return Ok(());
        }
        let tiled = self.w.nv4_tiled.get(key).copied();
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            if let Some((wt, st)) = tiled {
                let (kname, block_x) = match (rows <= 8, rows <= 16, k, self.w.nv4_wht) {
                    (true, _, 1536, true) => ("nano_w4a16_gemv_tc8_tiled_w4_wht", 128u32),
                    (true, _, 768, true) => ("nano_w4a16_gemv_tc8_tiled_w6_wht", 192u32),
                    (true, _, _, true) => ("nano_w4a16_gemv_tc8_tiled_wht", 256u32),
                    (false, true, 1536, true) => ("nano_w4a16_gemv_tc16_tiled_w4_wht", 128u32),
                    (false, true, 768, true) => ("nano_w4a16_gemv_tc16_tiled_w6_wht", 192u32),
                    (false, true, _, true) => ("nano_w4a16_gemv_tc16_tiled_wht", 256u32),
                    (false, false, 1536, true) => ("nano_w4a16_gemv_tc32_tiled_w4_wht", 128u32),
                    (false, false, 768, true) => ("nano_w4a16_gemv_tc32_tiled_w6_wht", 192u32),
                    (false, false, _, true) => ("nano_w4a16_gemv_tc32_tiled_wht", 256u32),
                    (true, _, 1536, false) => ("nano_w4a16_gemv_tc8_tiled_w4", 128u32),
                    (true, _, 768, false) => ("nano_w4a16_gemv_tc8_tiled_w6", 192u32),
                    (true, _, _, false) => ("nano_w4a16_gemv_tc8_tiled", 256u32),
                    (false, true, 1536, false) => ("nano_w4a16_gemv_tc16_tiled_w4", 128u32),
                    (false, true, 768, false) => ("nano_w4a16_gemv_tc16_tiled_w6", 192u32),
                    (false, true, _, false) => ("nano_w4a16_gemv_tc16_tiled", 256u32),
                    (false, false, 1536, false) => ("nano_w4a16_gemv_tc32_tiled_w4", 128u32),
                    (false, false, 768, false) => ("nano_w4a16_gemv_tc32_tiled_w6", 192u32),
                    (false, false, _, false) => ("nano_w4a16_gemv_tc32_tiled", 256u32),
                };
                KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kname)?)
                    .grid([n / 16, 1, 1])
                    .block([block_x, 1, 1])
                    .arg_ptr(x.offset(base * k as usize * 2))
                    .arg_ptr(wt)
                    .arg_ptr(st)
                    .arg_f32(scale2)
                    .arg_ptr(y.offset(base * n as usize * 2))
                    .arg_u32(rows)
                    .arg_u32(n)
                    .arg_u32(k)
                    .launch(self.gpu.default_stream())?;
            } else {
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
                    .arg_f32(scale2)
                    .arg_ptr(y.offset(base * n as usize * 2))
                    .arg_u32(rows)
                    .arg_u32(n)
                    .arg_u32(k)
                    .launch(self.gpu.default_stream())?;
            }
        }
        Ok(())
    }

    fn gdp_w4a4(&self, key: &str) -> bool {
        if !self.w.w4a4_gdp {
            return false;
        }
        let layer = key
            .strip_prefix("layers.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0);
        layer >= self.w.w4a4_gdp_min_layer
    }

    pub(super) fn nv_gdp_qkv_fused(&self, a: &str, m: u32, prequant: bool) -> Result<[f32; 4]> {
        profile::mark("nvfp4_qkv")?;
        let &(w_all, sf_lt, s2_v, ratios) = &self.w.gdp_qkv_fused[a];
        let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1024);
        let use_1term = self.w.w4a4_2term == 0
            || (self.w.w4a4_2term == 3 && m >= w4_min_m)
            || ((self.w.w4a4_2term == 2 || self.w.w4a4_2term == 4)
                && self.gdp_w4a4(&format!("{a}.wq.weight")));
        let stream = self.gpu.default_stream();
        if use_1term {
            if !prequant {
                self.pack4_lt(self.slot(2), m, 3072, false)?;
            }
            let chunk = Self::nv4_chunk_m();
            if chunk > 0 && m > chunk {
                let mut base = 0u32;
                while base < m {
                    let rows = (m - base).min(chunk);
                    spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
                        [
                            self.slot(14).offset(base as usize * (3072 / 2)).0,
                            self.slot(16).offset(base as usize * (3072 / 16)).0,
                        ],
                        [w_all.0, sf_lt.0],
                        self.slot(5).offset(base as usize * 18560 * 2).0,
                        [rows, 18560, 3072],
                        s2_v / ACT_G0,
                        stream,
                    )?;
                    base += rows;
                }
            } else {
                spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
                    [self.slot(14).0, self.slot(16).0],
                    [w_all.0, sf_lt.0],
                    self.slot(5).0,
                    [m, 18560, 3072],
                    s2_v / ACT_G0,
                    stream,
                )?;
            }
        } else {
            self.pack4_2term(self.slot(2), m, 3072, false)?;
            let (x0, sf0, x1, sf1) = self.nv_act_ptrs(m, 3072);
            spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                [x0.0, sf0.0],
                [w_all.0, sf_lt.0],
                self.slot(5).0,
                [m, 18560, 3072],
                s2_v / ACT_G0,
                0.0,
                stream,
            )?;
            spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                [x1.0, sf1.0],
                [w_all.0, sf_lt.0],
                self.slot(5).0,
                [m, 18560, 3072],
                s2_v / ACT_G1,
                1.0,
                stream,
            )?;
        }
        Ok(ratios)
    }

    pub(super) fn nv_qkv(
        &self,
        keys: &[String; 3],
        m: u32,
        ns: [u32; 3],
        prequant: bool,
    ) -> Result<bool> {
        profile::mark("nvfp4_qkv")?;
        if self.wide(m) {
            if self.w.w4a4_2term >= 1 {
                let w4_min_m = std::env::var("NANO_W4A4_MIN_M")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(1024);
                let use_1term = (self.w.w4a4_2term == 3 && m >= w4_min_m)
                    || ((self.w.w4a4_2term == 2 || self.w.w4a4_2term == 4)
                        && self.gdp_w4a4(&keys[0]));
                if use_1term {
                    if !prequant {
                        self.pack4_lt(self.slot(2), m, 3072, false)?;
                    }
                } else {
                    self.pack4_2term(self.slot(2), m, 3072, false)?;
                }
                for (j, key) in keys.iter().enumerate() {
                    let s2 = self.w.nv4_scale.get(key).copied().unwrap_or(W_SCALE);
                    if use_1term {
                        self.nv_w4a4_gemm(
                            self.w.at(key),
                            self.w.nv4[key],
                            s2,
                            self.slot(5 + j),
                            [m, ns[j], 3072],
                        )?;
                    } else {
                        self.nv_w4a4_gemm_2term(
                            self.w.at(key),
                            self.w.nv4[key],
                            s2,
                            self.slot(5 + j),
                            [m, ns[j], 3072],
                        )?;
                    }
                }
                if ns[0] == 3072 {
                    let gate = keys[0].replace(".wq.weight", ".wo_gate.weight");
                    let s2 = self.w.nv4_scale.get(&gate).copied().unwrap_or(W_SCALE);
                    if use_1term {
                        self.nv_w4a4_gemm(
                            self.w.at(&gate),
                            self.w.nv4[&gate],
                            s2,
                            self.slot(10),
                            [m, 1536, 3072],
                        )?;
                    } else {
                        self.nv_w4a4_gemm_2term(
                            self.w.at(&gate),
                            self.w.nv4[&gate],
                            s2,
                            self.slot(10),
                            [m, 1536, 3072],
                        )?;
                    }
                    return Ok(true);
                }
                return Ok(false);
            }
            if self.gdp_w4a4(&keys[0]) {
                if !prequant {
                    self.pack4_lt(self.slot(2), m, 3072, false)?;
                }
                for (j, key) in keys.iter().enumerate() {
                    let s2 = self.w.nv4_scale.get(key).copied().unwrap_or(W_SCALE);
                    self.nv_w4a4_gemm(
                        self.w.at(key),
                        self.w.nv4[key],
                        s2,
                        self.slot(5 + j),
                        [m, ns[j], 3072],
                    )?;
                }
                if ns[0] == 3072 {
                    let gate = keys[0].replace(".wq.weight", ".wo_gate.weight");
                    let s2 = self.w.nv4_scale.get(&gate).copied().unwrap_or(W_SCALE);
                    self.nv_w4a4_gemm(
                        self.w.at(&gate),
                        self.w.nv4[&gate],
                        s2,
                        self.slot(10),
                        [m, 1536, 3072],
                    )?;
                    return Ok(true);
                }
                return Ok(false);
            }
            self.quantize_input(self.slot(2), m, 3072)?;
            for (j, key) in keys.iter().enumerate() {
                let s2 = self.w.nv4_scale.get(key).copied().unwrap_or(W_SCALE);
                let wt = self.nv_to_mxfp8(self.w.at(key), self.w.nv4[key], s2, ns[j], 3072)?;
                self.mx_product(wt, self.slot(5 + j), [m, ns[j], 3072])?;
            }
            if ns[0] == 3072 {
                let gate = keys[0].replace(".wq.weight", ".wo_gate.weight");
                let s2 = self.w.nv4_scale.get(&gate).copied().unwrap_or(W_SCALE);
                let wt = self.nv_to_mxfp8(self.w.at(&gate), self.w.nv4[&gate], s2, 1536, 3072)?;
                self.mx_product(wt, self.slot(10), [m, 1536, 3072])?;
                return Ok(true);
            }
            return Ok(false);
        }
        let gate_key = (ns[0] == 3072).then(|| keys[0].replace(".wq.weight", ".wo_gate.weight"));
        let fuse_gate = gate_key
            .as_ref()
            .is_some_and(|g| self.w.nv4_tiled.contains_key(g));
        let all_tiled = keys.iter().all(|k| self.w.nv4_tiled.contains_key(k));
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            if all_tiled && fuse_gate {
                let gk = gate_key.as_ref().unwrap();
                let kn = match (rows <= 8, rows <= 16, self.w.nv4_wht) {
                    (true, _, true) => "nano_w4a16_gemv_tc8_tiled_parts4_wht",
                    (false, true, true) => "nano_w4a16_gemv_tc16_tiled_parts4_wht",
                    (false, false, true) => "nano_w4a16_gemv_tc32_tiled_parts4_wht",
                    (true, _, false) => "nano_w4a16_gemv_tc8_tiled_parts4",
                    (false, true, false) => "nano_w4a16_gemv_tc16_tiled_parts4",
                    (false, false, false) => "nano_w4a16_gemv_tc32_tiled_parts4",
                };
                let mut l = KernelLaunch::new(self.gpu, self.gpu.kernel("nano_w4", kn)?)
                    .grid([(ns.iter().sum::<u32>() + 1536) / 16, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.slot(2).offset(base * 3072 * 2))
                    .arg_u32(rows)
                    .arg_u32(3072);
                let mut offset = 0u32;
                for (j, key) in keys.iter().enumerate() {
                    let s2 = self.w.nv4_scale.get(key).copied().unwrap_or(W_SCALE);
                    let (wp, sp) = self.w.nv4_tiled[key];
                    l = l
                        .arg_ptr(wp)
                        .arg_ptr(sp)
                        .arg_f32(s2)
                        .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                        .arg_u32(ns[j]);
                    if j > 0 {
                        l = l.arg_u32(offset);
                    }
                    offset += ns[j] / 16;
                }
                let gs2 = self.w.nv4_scale.get(gk).copied().unwrap_or(W_SCALE);
                let (gwp, gsp) = self.w.nv4_tiled[gk];
                l.arg_ptr(gwp)
                    .arg_ptr(gsp)
                    .arg_f32(gs2)
                    .arg_ptr(self.slot(10).offset(base * 1536 * 2))
                    .arg_u32(1536)
                    .arg_u32(offset)
                    .launch(self.gpu.default_stream())?;
                continue;
            }
            let (module, kname) = if all_tiled {
                let kn = match (rows <= 8, rows <= 16, self.w.nv4_wht) {
                    (true, _, true) => "nano_w4a16_gemv_tc8_tiled_parts_wht",
                    (false, true, true) => "nano_w4a16_gemv_tc16_tiled_parts_wht",
                    (false, false, true) => "nano_w4a16_gemv_tc32_tiled_parts_wht",
                    (true, _, false) => "nano_w4a16_gemv_tc8_tiled_parts",
                    (false, true, false) => "nano_w4a16_gemv_tc16_tiled_parts",
                    (false, false, false) => "nano_w4a16_gemv_tc32_tiled_parts",
                };
                ("nano_w4", kn)
            } else {
                ("w4a16_gemv", "w4a16_gemv_tc8_parts")
            };
            let mut launch = KernelLaunch::new(self.gpu, self.gpu.kernel(module, kname)?)
                .grid([ns.iter().sum::<u32>() / 16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(self.slot(2).offset(base * 3072 * 2))
                .arg_u32(rows)
                .arg_u32(3072);
            let mut offset = 0;
            for (j, key) in keys.iter().enumerate() {
                let s2 = self.w.nv4_scale.get(key).copied().unwrap_or(W_SCALE);
                let (wp, sp) = if all_tiled {
                    self.w.nv4_tiled[key]
                } else {
                    (self.w.at(key), self.w.nv4[key])
                };
                launch = launch
                    .arg_ptr(wp)
                    .arg_ptr(sp)
                    .arg_f32(s2)
                    .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                    .arg_u32(ns[j]);
                if j > 0 {
                    launch = launch.arg_u32(offset);
                }
                offset += ns[j] / 16;
            }
            launch.launch(self.gpu.default_stream())?;
        }
        Ok(all_tiled && fuse_gate)
    }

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
            x_q.0, x_sf.0, weight.0, scale.0, y.0, [m, n, k], stream,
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
            let w = self.w.dense.get(key).copied().unwrap_or_else(|| self.w.at(key));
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
        profile::mark(if self.w.mx.contains_key(key) || self.w.mx_col.contains_key(key) {
            "mx_proj"
        } else {
            "bf16_proj"
        })?;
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
