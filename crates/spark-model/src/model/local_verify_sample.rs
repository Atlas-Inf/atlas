// SPDX-License-Identifier: AGPL-3.0-only
//! `ATLAS_VERIFY_CANDIDATES=1` (default off): sampled verify rows on a
//! single-GPU head picked from per-row candidates, as the GLM split head
//! does across ranks (`glm_verify_sample`), instead of copying every row
//! whole (~0.5 MB BF16 a row) and running the host pipeline over the full
//! vocabulary. One rank: `argmax_bf16_candidates` over the whole row gives
//! its best `CANDIDATES` logits in the sampler's order, the specials' logits
//! and the tail's mass; `merge_records` turns them into the present tokens
//! and the `Absent` summary; `split_verify_picks` samples exactly what the
//! whole row would, or fetches the rows whole when the candidates do not
//! decide it.
use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use std::sync::OnceLock;

use super::glm_verify_sample::{CANDIDATES, SPECIALS, SplitRow, merge_records};
use super::types::TransformerModel;

const REC_WORDS: usize = 8 + 2 * CANDIDATES;
/// Widest verify served (an MTP verify is `num_drafts + 1` rows).
const MAX_ROWS: usize = 16;
/// Vocabulary slices a row is cut into: one CTA each.
const SLICES: usize = 16;

struct Local {
    records: DevicePtr,
    /// Pinned host staging (0: none, pageable copy).
    pinned: usize,
    kernel: KernelHandle,
}

static LOCAL: OnceLock<Option<Local>> = OnceLock::new();

impl TransformerModel {
    fn local_candidates(&self) -> Option<&'static Local> {
        LOCAL
            .get_or_init(|| {
                if std::env::var("ATLAS_VERIFY_CANDIDATES").ok().as_deref() != Some("1")
                    || self.comm.is_some()
                {
                    return None;
                }
                let kernel = self
                    .gpu
                    .kernel("verify_candidates", "verify_candidates_sliced")
                    .unwrap_or(KernelHandle(0));
                if kernel.0 == 0 {
                    tracing::warn!("ATLAS_VERIFY_CANDIDATES=1 ignored: no verify_candidates module");
                    return None;
                }
                let bytes = SLICES * MAX_ROWS * REC_WORDS * 4;
                let records = self.gpu.alloc(bytes).ok()?;
                let pinned = match self.gpu.alloc_host_pinned(bytes) {
                    Ok(p) if !p.is_null() => p as usize,
                    _ => 0,
                };
                tracing::info!("ATLAS_VERIFY_CANDIDATES=1: sampled verify rows picked from top-{CANDIDATES} candidates");
                Some(Local { records, pinned, kernel })
            })
            .as_ref()
    }

    pub(crate) fn local_verify_candidates_on(&self) -> bool {
        self.local_candidates().is_some()
    }

    /// Verify rows `[0, rows)`'s candidates at `temperature`, with the
    /// logits of `specials` (at most [`SPECIALS`]).
    pub(crate) fn local_verify_candidates(
        &self,
        rows: usize,
        temperature: f32,
        specials: &[u32],
    ) -> Result<Vec<SplitRow>> {
        let l = self
            .local_candidates()
            .ok_or_else(|| anyhow::anyhow!("local verify candidates are off"))?;
        ensure!(
            (1..=MAX_ROWS).contains(&rows) && temperature > 0.0 && specials.len() <= SPECIALS,
            "local verify candidates: {rows} rows, temperature {temperature}, {} specials",
            specials.len()
        );
        let vocab = self.config.vocab_size;
        let mut s = [u32::MAX; SPECIALS];
        s[..specials.len()].copy_from_slice(specials);
        let stream = self.gpu.default_stream();
        let slice_len = vocab.div_ceil(SLICES);
        let slices = vocab.div_ceil(slice_len);
        KernelLaunch::new(self.gpu.as_ref(), l.kernel)
            .grid([rows as u32, slices as u32, 1])
            .block([1024, 1, 1])
            .arg_ptr(self.buffers.logits())
            .arg_ptr(l.records)
            .arg_u32(vocab as u32)
            .arg_u32(vocab as u32)
            .arg_u32(slice_len as u32)
            .arg_f32(1.0 / temperature)
            .arg_u32(s[0])
            .arg_u32(s[1])
            .arg_u32(s[2])
            .arg_u32(s[3])
            .launch(stream)?;
        let bytes = slices * rows * REC_WORDS * 4;
        let mut owned;
        let raw: &[u8] = if l.pinned != 0 {
            // SAFETY: `pinned` is a live pinned allocation of SLICES *
            // MAX_ROWS * REC_WORDS * 4 bytes; the scheduler thread is its
            // only user.
            let slice = unsafe { std::slice::from_raw_parts_mut(l.pinned as *mut u8, bytes) };
            self.gpu.copy_d2h_async(l.records, slice, stream)?;
            self.gpu.synchronize(stream)?;
            slice
        } else {
            self.gpu.synchronize(stream)?;
            owned = vec![0u8; bytes];
            self.gpu.copy_d2h(l.records, &mut owned)?;
            &owned
        };
        let words: Vec<u32> = raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let per_slice: Vec<&[u32]> = words.chunks_exact(rows * REC_WORDS).collect();
        merge_records(&per_slice, rows, temperature, specials)
    }

    /// Verify rows `[0, rows)` whole into `out` (`rows * vocab` BF16).
    pub(crate) fn local_verify_full_rows(&self, rows: usize, out: &mut [u8]) -> Result<()> {
        ensure!(
            out.len() == rows * self.config.vocab_size * 2,
            "local verify: {} bytes for {rows} full rows",
            out.len()
        );
        self.gpu.synchronize(self.gpu.default_stream())?;
        self.gpu.copy_d2h(self.buffers.logits(), out)
    }
}
