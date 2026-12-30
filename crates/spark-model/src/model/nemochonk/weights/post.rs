// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Weights {
    pub fn transpose_w2_inplace(
        &mut self,
        gpu: &dyn GpuBackend,
        blocks: &[Block],
        draft: bool,
    ) -> Result<()> {
        if self.w2_col || std::env::var("NANO_SPARSE_W2").as_deref() == Ok("0") {
            return Ok(());
        }
        const BATCH_E: usize = 16;
        const W_E_BYTES: usize = 768 * 2048;
        const S_E_BYTES: usize = 768 * 128;
        let w_tmp = gpu.alloc(BATCH_E * W_E_BYTES)?;
        let s_tmp = gpu.alloc(BATCH_E * S_E_BYTES)?;
        let stream = gpu.default_stream();
        let mut prefixes: Vec<String> = blocks
            .iter()
            .filter(|b| b.ffn == Some(b'E'))
            .map(|b| format!("layers.{}", b.ffn_key()))
            .collect();
        if draft {
            prefixes.push("mtp_layers.0".to_string());
        }
        for f in &prefixes {
            let w_base = self.at(&format!("{f}.experts.w2.weight"));
            let s_base = self.at(&format!("{f}.experts.w2.weight_scale"));
            for chunk in (0..512).step_by(BATCH_E) {
                let w_off = w_base.offset(chunk * W_E_BYTES);
                let s_off = s_base.offset(chunk * S_E_BYTES);
                launch(
                    gpu,
                    "nano",
                    "nano_w2_transpose_w",
                    [64, 6, BATCH_E as u32],
                    256,
                    &[w_off, w_tmp],
                    &[],
                )?;
                gpu.copy_d2d_async(w_tmp, w_off, BATCH_E * W_E_BYTES, stream)?;
                launch(
                    gpu,
                    "nano",
                    "nano_w2_transpose_s",
                    [4, 12, BATCH_E as u32],
                    256,
                    &[s_off, s_tmp],
                    &[],
                )?;
                gpu.copy_d2d_async(s_tmp, s_off, BATCH_E * S_E_BYTES, stream)?;
            }
        }
        gpu.synchronize(stream)?;
        gpu.free(w_tmp)?;
        gpu.free(s_tmp)?;
        self.w2_col = true;
        Ok(())
    }

    pub fn build_sparse_bf16_w2(&mut self, gpu: &dyn GpuBackend, blocks: &[Block]) -> Result<()> {
        if std::env::var("NANO_SPARSE_FFN_W2").as_deref() != Ok("1") {
            return Ok(());
        }
        if gpu.free_memory()? < (6usize << 30) {
            return Ok(());
        }
        let mut built = false;
        for b in blocks {
            let (key, n, k) = match b.ffn {
                Some(b'E') => (
                    format!("layers.{}.shared_experts.w2.weight", b.ffn_key()),
                    3072usize,
                    4096usize,
                ),
                Some(b'-') => (
                    format!("layers.{}.ffn.ffn.w2.weight", b.ffn_key()),
                    3072usize,
                    12288usize,
                ),
                _ => continue,
            };
            if self.nv4.contains_key(&key)
                || self.mx.contains_key(&key)
                || self.mx_col.contains_key(&key)
                || self.bf16_col.contains_key(&key)
            {
                continue;
            }
            let src = self.at(&key);
            let dst = gpu.alloc(n * k * 2)?;
            launch(
                gpu,
                "nano",
                "nano_bf16_transpose_col",
                [(k / 32) as u32, (n / 32) as u32, 1],
                256,
                &[src, dst],
                &[n as u32, k as u32],
            )?;
            self.bf16_col.insert(key, dst);
            built = true;
        }
        if built {
            gpu.synchronize(gpu.default_stream())?;
        }
        Ok(())
    }
}
