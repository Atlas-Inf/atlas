// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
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
            KernelLaunch::new(
                self.gpu,
                self.gpu.kernel("nano_w4", "nano_quant_nvfp4_rowmajor")?,
            )
            .grid([(m * (768 / 16)).div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(t(8))
            .arg_ptr(x_codes)
            .arg_ptr(x_sf)
            .arg_f32(ACT_G0)
            .arg_u32(m)
            .arg_u32(768)
            .launch(self.gpu.default_stream())?;
            if std::env::var("NANO_MOE_UP_BN256").as_deref() != Ok("0") {
                KernelLaunch::new(
                    self.gpu,
                    self.gpu.kernel("nano_w4", "nano_w4a4_up_bm128_bn256")?,
                )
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
                launch(
                    self.gpu,
                    "nano_w4",
                    "nano_w4a4_up_ares16",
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
                self.gpu
                    .memset_async(t(11), 0, m as usize * 768 * 2, self.gpu.default_stream())?;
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
            &[m, 4096, 768, if w4_down { 3 } else { 1 }],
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
}
