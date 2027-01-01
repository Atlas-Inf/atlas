// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn moe_down_red_active(&self, f: &str, m: u32) -> bool {
        if !self.wide(m)
            || self.w.nv4.is_empty()
            || !self.w.w2_col
            || self.gpu.debug_sync_kernels()
            || std::env::var("NANO_MOE_DOWN_RED").as_deref() == Ok("0")
        {
            return false;
        }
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
        let up_key = format!("{f}.routed_expert_up_proj.weight");
        exp_w4 == 1 && layer_idx >= exp_w4_min && m >= w4_min_m && self.w.fp8.contains_key(&up_key)
    }

    pub(super) fn routed(&self, f: &str, m: u32, out: P, o2_mx_prequant: bool) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        let rbuf = if self.wide(m) { t(19) } else { t(5) };
        let gate_key = format!("{f}.gate.weight");
        let use_mx_router = o2_mx_prequant
            && self.wide(m)
            && self.w.router_mx.contains_key(&gate_key)
            && std::env::var("NANO_MX_ROUTER").as_deref() != Ok("0");
        profile::mark("router_proj")?;
        let mut router_sk2 = false;
        if use_mx_router {
            let m_pad = m.next_multiple_of(128) as usize;
            self.mx_product_from(
                t(13),
                t(13).offset(m_pad * 3072),
                self.w.router_mx[&gate_key],
                rbuf,
                [m, 512, 3072],
            )?;
        } else if self.wide(m) {
            let m_pad = m.next_multiple_of(8);
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                t(3).0,
                w("gate.weight").0,
                rbuf.0,
                m_pad,
                512,
                3072,
                self.gpu.default_stream(),
            )?;
        } else if self.accelerated && (2..=8).contains(&m) {
            router_sk2 = true;
            self.op(
                "nano_router_tc8_sk2",
                32,
                2,
                1,
                256,
                &[t(3), w("gate.weight"), t(5)],
                &[m, 512, 3072],
            )?;
        } else if self.accelerated && m > 1 {
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let kname = if rows <= 8 {
                    "nano_router_tc8"
                } else if rows <= 16 {
                    "nano_router_tc16"
                } else {
                    "nano_router_tc32"
                };
                self.op(
                    kname,
                    32,
                    1,
                    1,
                    256,
                    &[
                        t(3).offset(base * 6144),
                        w("gate.weight"),
                        t(5).offset(base * 2048),
                    ],
                    &[rows, 512, 3072],
                )?;
            }
        } else {
            for r in 0..m as usize {
                launch(
                    self.gpu,
                    "gemv",
                    "dense_gemv_bf16_fp32out",
                    [128, 1, 1],
                    256,
                    &[
                        t(3).offset(r * 6144),
                        w("gate.weight"),
                        t(5).offset(r * 2048),
                    ],
                    &[512, 3072],
                )?;
            }
        }
        if use_mx_router {
            self.op(
                "nano_route_bf16",
                m,
                1,
                1,
                512,
                &[rbuf, w("router_biases"), t(6), t(7)],
                &[],
            )?;
        } else if router_sk2 {
            self.op(
                "nano_route_sk2",
                m,
                1,
                1,
                512,
                &[rbuf, w("router_biases"), t(6), t(7)],
                &[m],
            )?;
        } else {
            self.op(
                "nano_route",
                m,
                1,
                1,
                512,
                &[rbuf, w("router_biases"), t(6), t(7)],
                &[],
            )?;
        }
        let down_key = format!("{f}.routed_expert_down_proj.weight");
        if o2_mx_prequant && let Some(&(dw, dsf)) = self.w.fp8.get(&down_key) {
            profile::mark("mx_proj")?;
            let m_pad = m.next_multiple_of(128) as usize;
            self.mx_product_from(
                t(13),
                t(13).offset(m_pad * 3072),
                (dw, dsf),
                t(8),
                [m, 768, 3072],
            )?;
        } else {
            self.proj(&down_key, t(3), t(8), m, 768, 3072)?;
        }
        self.expert_pair(f, m)?;
        let up_key = format!("{f}.routed_expert_up_proj.weight");
        if self.moe_down_red_active(f, m) {
            self.op(
                "nano_rmsnorm_mxfp8_bf16",
                m.next_multiple_of(128),
                1,
                1,
                96,
                &[t(11), w("routed_expert_norm.weight"), t(14), t(15)],
                &[m],
            )?;
            profile::mark("mx_proj")?;
            return self.mx_product(self.w.fp8[&up_key], out, [m, 3072, 768]);
        }
        if self.wide(m) && self.w.fp8.contains_key(&up_key) && !self.gpu.debug_sync_kernels() {
            self.op(
                "nano_combine_mxfp8",
                m.next_multiple_of(128),
                1,
                1,
                96,
                &[t(10), t(7), w("routed_expert_norm.weight"), t(14), t(15)],
                &[m],
            )?;
            profile::mark("mx_proj")?;
            return self.mx_product(self.w.fp8[&up_key], out, [m, 3072, 768]);
        }
        self.op(
            "nano_combine",
            m,
            1,
            1,
            96,
            &[t(10), t(7), w("routed_expert_norm.weight"), t(11)],
            &[],
        )?;
        self.proj(&up_key, t(11), out, m, 3072, 768)
    }
}
