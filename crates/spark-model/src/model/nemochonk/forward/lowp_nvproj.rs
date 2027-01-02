// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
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
                let (kname, block_x) = if rows <= 8 && k == 1536 {
                    ("nano_w4a16_gemv_tc8_tiled_w4", 128u32)
                } else if rows <= 8 && k == 768 {
                    ("nano_w4a16_gemv_tc8_tiled_w6", 192u32)
                } else if rows <= 8 {
                    ("nano_w4a16_gemv_tc8_tiled", 256u32)
                } else if rows <= 16 && k == 1536 {
                    ("nano_w4a16_gemv_tc16_tiled_w4", 128u32)
                } else if rows <= 16 && k == 768 {
                    ("nano_w4a16_gemv_tc16_tiled_w6", 192u32)
                } else if rows <= 16 {
                    ("nano_w4a16_gemv_tc16_tiled", 256u32)
                } else if k == 1536 {
                    ("nano_w4a16_gemv_tc32_tiled_w4", 128u32)
                } else if k == 768 {
                    ("nano_w4a16_gemv_tc32_tiled_w6", 192u32)
                } else {
                    ("nano_w4a16_gemv_tc32_tiled", 256u32)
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

    pub(super) fn gdp_w4a4(&self, key: &str) -> bool {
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
                let kn = if rows <= 8 {
                    "nano_w4a16_gemv_tc8_tiled_parts4"
                } else if rows <= 16 {
                    "nano_w4a16_gemv_tc16_tiled_parts4"
                } else {
                    "nano_w4a16_gemv_tc32_tiled_parts4"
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
                let kn = if rows <= 8 {
                    "nano_w4a16_gemv_tc8_tiled_parts"
                } else if rows <= 16 {
                    "nano_w4a16_gemv_tc16_tiled_parts"
                } else {
                    "nano_w4a16_gemv_tc32_tiled_parts"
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
}
