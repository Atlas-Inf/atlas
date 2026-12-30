// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn qkv(&self, a: &str, m: u32, ns: [u32; 3]) -> Result<bool> {
        self.qkv_prequant(a, m, ns, false)
    }

    pub(super) fn qkv_prequant(
        &self,
        a: &str,
        m: u32,
        ns: [u32; 3],
        prequant: bool,
    ) -> Result<bool> {
        let keys = ["wq", "wk", "wv"].map(|k| format!("{a}.{k}.weight"));
        if self.wide(m) && self.w.fp8.contains_key(&keys[0]) {
            // One E4M3 conversion for all Q/K/V matrices. In GDP the gate
            // consumes the same input, before any other MX product.
            profile::mark("mx_qkv")?;
            self.quantize_input(self.slot(2), m, 3072)?;
            for (j, key) in keys.iter().enumerate() {
                self.mx_product(self.w.fp8[key], self.slot(5 + j), [m, ns[j], 3072])?;
            }
            if ns[0] == 3072 {
                self.mx_product(
                    self.w.fp8[&format!("{a}.wo_gate.weight")],
                    self.slot(10),
                    [m, 1536, 3072],
                )?;
                return Ok(true);
            }
            return Ok(false);
        }
        if self.w.nv4.contains_key(&keys[0]) || self.w.nv4_tiled.contains_key(&keys[0]) {
            return self.nv_qkv(&keys, m, ns, prequant);
        }
        if !self.wide(m) && self.w.tiled && self.w.mx.contains_key(&keys[0]) {
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let name = if rows <= 8 {
                    "mxfp8_gemv_tc8_multi_tiled"
                } else if rows <= 16 {
                    "mxfp8_gemv_tc16_multi_tiled"
                } else {
                    "mxfp8_gemv_tc32_multi_tiled"
                };
                let h = self.gpu.kernel("mxfp8_gemv", name)?;
                let mut l = KernelLaunch::new(self.gpu, h)
                    .grid([ns.iter().sum::<u32>() / 16, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.slot(2).offset(base * 3072 * 2));
                for (j, key) in keys.iter().enumerate() {
                    l = l
                        .arg_ptr(self.w.at(key))
                        .arg_ptr(self.w.mx[key])
                        .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                        .arg_u32(ns[j]);
                }
                l.arg_u32(rows)
                    .arg_u32(3072)
                    .arg_u32(0)
                    .arg_u32(0)
                    .launch(self.gpu.default_stream())?;
            }
            return Ok(false);
        }
        if !self.wide(m)
            && self.accelerated
            && m > 8
            && ns[0] == 3072
            && !self.w.mx.contains_key(&keys[0])
            && !self.w.nv4.contains_key(&keys[0])
        {
            profile::mark("bf16_proj")?;
            let gate = format!("{a}.wo_gate.weight");
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let kn = if rows <= 8 {
                    "nano_bf16_tc8_parts4"
                } else if rows <= 16 {
                    "nano_bf16_tc16_parts4"
                } else {
                    "nano_bf16_tc32_parts4"
                };
                let mut l = KernelLaunch::new(self.gpu, self.gpu.kernel("nano", kn)?)
                    .grid([(ns.iter().sum::<u32>() + 1536) / 16, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.slot(2).offset(base * 3072 * 2))
                    .arg_u32(rows)
                    .arg_u32(3072);
                let mut offset = 0u32;
                for (j, key) in keys.iter().enumerate() {
                    l = l
                        .arg_ptr(self.w.at(key))
                        .arg_ptr(self.slot(5 + j).offset(base * ns[j] as usize * 2))
                        .arg_u32(ns[j]);
                    if j > 0 {
                        l = l.arg_u32(offset);
                    }
                    offset += ns[j] / 16;
                }
                l.arg_ptr(self.w.at(&gate))
                    .arg_ptr(self.slot(10).offset(base * 1536 * 2))
                    .arg_u32(1536)
                    .arg_u32(offset)
                    .launch(self.gpu.default_stream())?;
            }
            return Ok(true);
        }
        for (j, key) in keys.iter().enumerate() {
            self.proj(key, self.slot(2), self.slot(5 + j), m, ns[j], 3072)?;
        }
        Ok(false)
    }
}
