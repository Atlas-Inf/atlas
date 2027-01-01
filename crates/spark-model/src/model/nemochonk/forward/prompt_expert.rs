// SPDX-License-Identifier: AGPL-3.0-only
use super::prompt::max_tiles;
use super::*;

impl Engine<'_> {
    pub(super) fn expert_pair(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        profile::mark("route_sort")?;
        if self.accelerated {
            let moe_tc_max_m: u32 = std::env::var("NANO_MOE_TC_MAX_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(256);
            if self.wide(m) && m > moe_tc_max_m {
                if !self.w.nv4.is_empty() {
                    group(self.gpu, t(6), t(20), m, 128)?;
                    return self.expert_w4a8(f, m);
                }
                group(self.gpu, t(6), t(20), m, 64)?;
                for (k, i, j, down) in [("w1", 8, 9, 0u32), ("w2", 9, 10, 1)] {
                    let weight = w(&format!("experts.{k}.weight"));
                    let scale = w(&format!("experts.{k}.weight_scale"));
                    profile::mark(if down == 0 {
                        "expert_up"
                    } else {
                        "expert_down"
                    })?;
                    if down == 1 && self.w.w2_col {
                        launch(
                            self.gpu,
                            "nano",
                            "nano_grouped_down_col",
                            [768 / 128, max_tiles(m), 1],
                            256,
                            &[t(i), weight, scale, t(20), t(j)],
                            &[],
                        )?;
                    } else {
                        grouped(self.gpu, [t(i), weight, scale, t(20), t(j)], m, down)?;
                    }
                }
                return Ok(());
            }
            for base in (0..m as usize).step_by(64) {
                let rows = (m as usize - base).min(64) as u32;
                let ids_p = t(6).offset(base * 10 * 4);
                let x_p = t(8).offset(base * 768 * 2);
                let out_p = t(10).offset(base * 10 * 768 * 2);
                self.op("nano_moe_plan", 1, 1, 1, 512, &[ids_p, t(20)], &[rows * 10])?;
                {
                    let weight = w("experts.w1.weight");
                    let scale = w("experts.w1.weight_scale");
                    let spectral_max_m: u32 = std::env::var("NANO_SPECTRAL_MAX_M")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(8);
                    if self.w.spectral_c > 0.0
                        && m <= spectral_max_m
                        && let Some(&(v_basis, p16)) = self.w.spectral_w1.get(f)
                    {
                        let spec_tok = t(20).offset(16384);
                        profile::mark("nano_spectral_proj_x")?;
                        KernelLaunch::new(
                            self.gpu,
                            self.gpu.kernel("nano", "nano_spectral_proj_x")?,
                        )
                        .grid([rows, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(x_p)
                        .arg_ptr(v_basis)
                        .arg_ptr(spec_tok)
                        .arg_f32(self.w.spectral_c)
                        .arg_f32(self.w.spectral_tau_z)
                        .launch(self.gpu.default_stream())?;
                        self.op(
                            "nano_moe_tc_w1_spectral_nt1",
                            192,
                            1,
                            1,
                            256,
                            &[x_p, weight, scale, p16, spec_tok, t(20), t(9)],
                            &[],
                        )?;
                    } else {
                        self.op(
                            "nano_moe_tc_w1_nt1",
                            192,
                            1,
                            1,
                            256,
                            &[x_p, weight, scale, t(20), t(9)],
                            &[],
                        )?;
                    }
                    if rows > 8 {
                        self.op(
                            "nano_moe_tc_heavy",
                            192,
                            1,
                            1,
                            256,
                            &[x_p, weight, scale, t(20), t(9)],
                            &[0],
                        )?;
                    }
                }
                {
                    let weight = w("experts.w2.weight");
                    let scale = w("experts.w2.weight_scale");
                    if self.w.w2_col {
                        if std::env::var("NANO_SPARSE_W2_V2").as_deref() != Ok("0") {
                            let use_v3 = rows > 2
                                && std::env::var("NANO_SPARSE_W2_V3").as_deref() != Ok("0");
                            self.op(
                                if use_v3 {
                                    "nano_moe_sparse_w2_v3"
                                } else {
                                    "nano_moe_sparse_w2_v2"
                                },
                                192,
                                1,
                                1,
                                256,
                                &[t(9), weight, scale, t(20), out_p],
                                &[],
                            )?;
                        } else {
                            self.op(
                                "nano_moe_sparse_w2_c1",
                                192,
                                1,
                                1,
                                256,
                                &[t(9), weight, scale, t(20), out_p],
                                &[],
                            )?;
                            if rows > 1 {
                                self.op(
                                    "nano_moe_sparse_w2_multi",
                                    192,
                                    1,
                                    1,
                                    256,
                                    &[t(9), weight, scale, t(20), out_p],
                                    &[],
                                )?;
                            }
                        }
                    } else {
                        self.op(
                            "nano_moe_tc_w2_nt1",
                            192,
                            1,
                            1,
                            256,
                            &[t(9), weight, scale, t(20), out_p],
                            &[],
                        )?;
                        if rows > 8 {
                            self.op(
                                "nano_moe_tc_heavy",
                                192,
                                1,
                                1,
                                256,
                                &[t(9), weight, scale, t(20), out_p],
                                &[1],
                            )?;
                        }
                    }
                }
            }
            return Ok(());
        }
        if m > 8 {
            group(self.gpu, t(6), t(20), m, 64)?;
        }
        for (k, n, i, j, down) in [("w1", 4096, 8, 9, 0), ("w2", 768, 9, 10, 1)] {
            let weight = w(&format!("experts.{k}.weight"));
            let scale = w(&format!("experts.{k}.weight_scale"));
            if m > 8 {
                profile::mark(if down == 0 {
                    "expert_up"
                } else {
                    "expert_down"
                })?;
                grouped(self.gpu, [t(i), weight, scale, t(20), t(j)], m, down)?;
            } else {
                self.op(
                    "nano_expert",
                    n / 8,
                    m * 10,
                    1,
                    256,
                    &[t(i), weight, scale, t(6), t(j)],
                    &[down],
                )?;
            }
        }
        Ok(())
    }
}
