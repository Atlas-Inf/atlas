// SPDX-License-Identifier: AGPL-3.0-only

//! The decode LM head, batched — ONE source of truth for two call sites.
//!
//! `decode_a2.rs` (the pure-decode batch) and `decode_b2.rs`
//! (`mixed_final_norm_lm_head`, the prefill+decode co-dispatch head reached
//! from `decode_b.rs` via `mixed_forward_dispatch`) both finish a step with
//! RMS-norm then the vocab projection. They had drifted: `decode_a2` grew the
//! full ladder while `decode_b2` still looped `padded_n` times through
//! `ops::w4a16_gemv`, re-reading the whole vocab weight once per row —
//! ~N x 254 MB/step on live continuous-batching traffic.
//!
//! Credit for spotting the site: @rsafier in #332, which fixed it with a bare
//! default-OFF `batch16`. This lifts `decode_a2`'s ladder instead, so the two
//! heads cannot diverge NUMERICALLY at the same batch width — two
//! independently-maintained ladders would be a second source of truth for
//! which kernel a given `padded_n` lands on, and the first thing to go wrong
//! would be a silent accuracy difference between the pure-decode and
//! co-dispatch paths.
//!
//! HONESTY: this is a bandwidth-accounting argument, not a measurement. The
//! mixed path has never been A/B'd. Any throughput claim for it must be gated
//! spec-OFF or on reversed-order pairs (a single spec-ON pair drifts +/-2%).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use super::super::types::TransformerModel;
use crate::layers::ops;

/// Batched-GEMV decode lm_head: **ON by default**, disabled by
/// `ATLAS_NO_LM_HEAD_BATCH_GEMV=1`.
///
/// Strict `== "1"` on an `ATLAS_NO_*` name, not a presence check — presence
/// flags in this codebase are ENABLED by `=0`. Read once; this is a per-step
/// site.
pub(crate) fn lm_head_batch_gemv_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_LM_HEAD_BATCH_GEMV").as_deref() != Ok("1"))
}

/// Rows up to which Inkling 2's verify head runs in passes of the batch GEMV
/// tiers ([`TransformerModel::inkling_head_passes`]): eight sequences of a
/// whole DSpark block.
const INKLING_EXACT_HEAD_ROWS: usize = 64;

#[derive(Debug, Clone, Copy)]
enum LmHeadNvfp4Route {
    BatchGemv(KernelHandle),
    TransposedBf16,
    TransposedOther,
    PlainGemm,
}

fn select_lm_head_nvfp4_route(
    padded_n: usize,
    batch_gemv_enabled: bool,
    batch: KernelHandle,
    has_transposed_bf16: bool,
    has_transposed_other: bool,
) -> LmHeadNvfp4Route {
    if batch_gemv_enabled && batch.0 != 0 {
        return LmHeadNvfp4Route::BatchGemv(batch);
    }
    if padded_n >= 5 && has_transposed_bf16 {
        LmHeadNvfp4Route::TransposedBf16
    } else if padded_n >= 5 && has_transposed_other {
        LmHeadNvfp4Route::TransposedOther
    } else {
        LmHeadNvfp4Route::PlainGemm
    }
}

impl TransformerModel {
    /// Project `normed` [padded_n, H] into `logits` [padded_n, V].
    ///
    /// `v` is read from `self.config.vocab_size` rather than passed: it is the
    /// same number at both call sites and a parameter would be a second place
    /// for it to be wrong.
    pub(in crate::model) fn lm_head_project_batched(
        &self,
        normed: DevicePtr,
        padded_n: usize,
        h: usize,
        bf16: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let logits = self.lm_head_project_batched_raw(normed, padded_n, h, bf16, stream)?;
        // The single-row head and the verify head (`lm_head_batched`) cap
        // their logits; the batched decode rows must too, or a softcapped
        // model (Gemma, Inkling 2) samples its C>=2 rows from uncapped logits.
        if self.logit_softcap_kernel.0 != 0 {
            let cap = self.config.final_logit_softcapping;
            self.apply_logit_softcap(
                logits,
                (padded_n * self.config.vocab_size) as u32,
                cap,
                stream,
            )?;
        }
        Ok(logits)
    }

    fn lm_head_project_batched_raw(
        &self,
        normed: DevicePtr,
        padded_n: usize,
        h: usize,
        bf16: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let logits = self.buffers.logits();
        let v = self.config.vocab_size;
        // qwen3_5's batch lever (`exact_verify.rs`): each row the single-row
        // decode head's bytes (`dense_gemv_bf16` arithmetic, 8 rows a pass
        // over the head) instead of the `dense_gemm` tile GEMM below. Serves
        // the batched decode (`decode_a2`) and the mixed decode+prefill
        // forward's decode rows (`decode_b2`) alike.
        if self.levers.dense_batch_exact && self.plain_bf16_head() {
            use super::super::qwen4exp_lmhead_split::HeadArith;
            self.head_project(HeadArith::Gemv, normed, 0, v, padded_n, logits, v, stream)?;
            return Ok(logits);
        }
        if let Some(ref fp8) = self.lm_head_fp8 {
            // Bit-identical per row to `dense_gemv_fp8w`: batch2 for a pair,
            // else the row-invariant `fp8_gemv_m32` tiers (Enntity/atlas
            // 0d71e9941), else M<=8 passes of `dense_gemv_fp8w_batchm`, else
            // the per-row loop when no batched kernel resolved.
            if padded_n == 2 && self.dense_gemv_fp8w_batch2_kernel.0 != 0 {
                ops::dense_gemv_fp8w_batch2(
                    self.gpu.as_ref(),
                    self.dense_gemv_fp8w_batch2_kernel,
                    normed,
                    fp8,
                    logits,
                    v as u32,
                    h as u32,
                    stream,
                )?;
            } else if self.qwen4exp_wide_rows.try_fp8_m32(
                self.gpu.as_ref(),
                normed,
                fp8,
                logits,
                (padded_n as u32, v as u32, h as u32),
                stream,
            )? {
            } else if padded_n >= 2 && self.dense_gemv_fp8w_batchm_kernel.0 != 0 {
                for row in (0..padded_n).step_by(8) {
                    let rows = (padded_n - row).min(8);
                    ops::dense_gemv_fp8w_batchm(
                        self.gpu.as_ref(),
                        self.dense_gemv_fp8w_batchm_kernel,
                        normed.offset(row * h * bf16),
                        fp8,
                        logits.offset(row * v * bf16),
                        rows as u32,
                        v as u32,
                        h as u32,
                        v as u32,
                        stream,
                    )?;
                }
            } else {
                for i in 0..padded_n {
                    ops::dense_gemv_fp8w(
                        self.gpu.as_ref(),
                        self.dense_gemv_fp8w_kernel,
                        normed.offset(i * h * bf16),
                        fp8,
                        logits.offset(i * v * bf16),
                        v as u32,
                        h as u32,
                        stream,
                    )?;
                }
            }
        } else if self.lm_head_nvfp4.is_none()
            && self.qwen4exp_wide_rows.try_bf16_m32(
                self.gpu.as_ref(),
                normed,
                &self.lm_head_weight,
                logits,
                (padded_n as u32, v as u32, h as u32, v as u32),
                stream,
            )?
        {
        } else if let Some(ref nvfp4) = self.lm_head_nvfp4 {
            // The batch4/8/16 GEMV tiers are byte-identical to M independent
            // scalar GEMVs and therefore own every admitted decode width through
            // 16. Tensor-core/transposed GEMM changes the FP32 reduction order;
            // it is a capability fallback when an exact tier is unavailable or
            // explicitly disabled, not a lossless substitute.
            // Exact-M tier first (batch2..8/16/32 incl. the 5/6/7 tiers);
            // batch16 stays the capability fallback when no exact tier resolved.
            // The batch lever past 16 rows: 16-row passes of the batch16 tier,
            // each row the single-row head's bytes, not the transposed tile
            // GEMM below (another FP32 reduction order). Plain batched decode
            // of more than sixteen sequences diverged from serial decode here.
            if self.levers.dense_batch_exact
                && padded_n > 16
                && self.w4a16_gemv_batch16_kernel.0 != 0
            {
                for row in (0..padded_n).step_by(16) {
                    let rows = (padded_n - row).min(16);
                    ops::w4a16_gemv_batchm(
                        self.gpu.as_ref(),
                        self.w4a16_gemv_batch16_kernel,
                        normed.offset(row * h * bf16),
                        nvfp4,
                        logits.offset(row * v * bf16),
                        rows as u32,
                        v as u32,
                        h as u32,
                        stream,
                    )?;
                }
                return Ok(logits);
            }
            let narrow = self.w4a16_batchm.kernel(padded_n as u32);
            let batch_k = if narrow.0 != 0 {
                narrow
            } else if padded_n <= 16 {
                self.w4a16_gemv_batch16_kernel
            } else {
                KernelHandle(0)
            };
            let route = select_lm_head_nvfp4_route(
                padded_n,
                lm_head_batch_gemv_enabled(),
                batch_k,
                self.w4a16_gemm_t_bf16_kernel.0 != 0 && self.lm_head_nvfp4_t.is_some(),
                self.w4a16_gemm_t_kernel.0 != 0 && self.lm_head_nvfp4_t.is_some(),
            );
            match route {
                LmHeadNvfp4Route::BatchGemv(gemv_k) => ops::w4a16_gemv_batchm(
                    self.gpu.as_ref(),
                    gemv_k,
                    normed,
                    nvfp4,
                    logits,
                    padded_n as u32,
                    v as u32,
                    h as u32,
                    stream,
                )?,
                LmHeadNvfp4Route::TransposedBf16 => {
                    let (nvfp4_t, ldb) = self
                        .lm_head_nvfp4_t
                        .as_ref()
                        .expect("route requires transposed LM-head weights");
                    ops::w4a16_gemm_n128_m128_bf16_ldb(
                        self.gpu.as_ref(),
                        self.w4a16_gemm_t_bf16_kernel,
                        normed,
                        nvfp4_t,
                        logits,
                        padded_n as u32,
                        v as u32,
                        h as u32,
                        *ldb,
                        stream,
                    )?;
                }
                LmHeadNvfp4Route::TransposedOther => {
                    let (nvfp4_t, ldb) = self
                        .lm_head_nvfp4_t
                        .as_ref()
                        .expect("route requires transposed LM-head weights");
                    ops::w4a16_gemm_n128_ldb(
                        self.gpu.as_ref(),
                        self.w4a16_gemm_t_kernel,
                        normed,
                        nvfp4_t,
                        logits,
                        padded_n as u32,
                        v as u32,
                        h as u32,
                        *ldb,
                        stream,
                    )?;
                }
                LmHeadNvfp4Route::PlainGemm => ops::w4a16_gemm(
                    self.gpu.as_ref(),
                    self.w4a16_gemm_kernel,
                    normed,
                    nvfp4,
                    logits,
                    padded_n as u32,
                    v as u32,
                    h as u32,
                    stream,
                )?,
            }
        } else if self.batched_head_gemv(padded_n) {
            // One pass over the BF16 head for every row: on Inkling 2's
            // 201K x 2304 head `dense_gemm` took 11.4 ms at 2 rows (2026-11-21
            // nsys, GB10) for bytes a GEMV reads in ~3.6 ms.
            ops::dense_gemv_batchm(
                self.gpu.as_ref(),
                self.dense_gemv_batchm_kernel,
                normed,
                &self.lm_head_weight,
                logits,
                padded_n as u32,
                v as u32,
                h as u32,
                v as u32,
                stream,
            )?;
        } else {
            ops::dense_gemm(
                self.gpu.as_ref(),
                self.dense_gemm_kernel,
                normed,
                &self.lm_head_weight,
                logits,
                padded_n as u32,
                v as u32,
                h as u32,
                stream,
            )?;
        }
        Ok(logits)
    }

    /// Inkling 2's head over 9..=[`INKLING_EXACT_HEAD_ROWS`] verify rows, in
    /// passes of the batch GEMV tiers (8 rows a BF16 pass, 16 an NVFP4 one):
    /// each row the single-row decode head's bytes, where the tile GEMM it
    /// replaces sums in another order and could turn a tie the verify then
    /// accepts differently from serial decode. `false`: another model or row
    /// count, or no tier; nothing launched.
    pub(in crate::model) fn inkling_head_passes(
        &self,
        normed: DevicePtr,
        logits: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<bool> {
        if self.config.model_type != "inkling2_loop"
            || !(9..=INKLING_EXACT_HEAD_ROWS).contains(&rows)
            || self.lm_head_fp8.is_some()
        {
            return Ok(false);
        }
        let (h, v, bf16) = (self.config.hidden_size, self.config.vocab_size, 2usize);
        // one call when `ATLAS_SKINNY_MMA` takes them all (its rows do not
        // depend on the call's width): the head is read once
        let width = match self.lm_head_nvfp4 {
            Some(_)
                if crate::layers::inkling2::glue::skinny_takes(rows, self.config.hidden_size) =>
            {
                rows
            }
            Some(_) => 16,
            None => 8,
        };
        let kernel = match self.lm_head_nvfp4 {
            Some(_) => self.w4a16_gemv_batch16_kernel,
            None => self.dense_gemv_batchm_kernel,
        };
        if kernel.0 == 0 {
            return Ok(false);
        }
        for first in (0..rows).step_by(width) {
            let part = (rows - first).min(width) as u32;
            let (x, y) = (
                normed.offset(first * h * bf16),
                logits.offset(first * v * bf16),
            );
            match self.lm_head_nvfp4.as_ref() {
                Some(nvfp4) => ops::w4a16_gemv_batchm(
                    self.gpu.as_ref(),
                    kernel,
                    x,
                    nvfp4,
                    y,
                    part,
                    v as u32,
                    h as u32,
                    stream,
                )?,
                None => ops::dense_gemv_batchm(
                    self.gpu.as_ref(),
                    kernel,
                    x,
                    &self.lm_head_weight,
                    y,
                    part,
                    v as u32,
                    h as u32,
                    v as u32,
                    stream,
                )?,
            }
        }
        Ok(true)
    }

    /// Whether a batched BF16 head of `rows` rows runs the batch GEMV (one
    /// weight pass, at most 8 rows) instead of the scalar tile GEMM.
    pub(in crate::model) fn batched_head_gemv(&self, rows: usize) -> bool {
        matches!(
            self.config.model_type.as_str(),
            "inkling2_loop" | "bailing_moe_v3_vl" | "qwen4_exp"
        ) && self.dense_gemv_batchm_kernel.0 != 0
            && (1..=ops::DENSE_GEMV_BATCHM_MAX_M as usize).contains(&rows)
    }
}

#[cfg(test)]
mod tests {
    use super::{LmHeadNvfp4Route, select_lm_head_nvfp4_route};
    use spark_runtime::gpu::KernelHandle;

    #[test]
    fn exact_batch_gemv_tiers_win_over_transposed_fallbacks() {
        // The exact-M tier LOOKUP now lives in the caller
        // (`self.w4a16_batchm.kernel(padded_n)`), which resolves batch2..16 and
        // passes a single handle in; this function no longer takes one handle
        // per tier. What it still owns is the PRECEDENCE, which is the part
        // that matters numerically: a resolved batch-GEMV handle beats both
        // transposed fallbacks at every admitted decode width, because the
        // tiers are byte-identical to M independent scalar GEMVs while
        // transposed GEMM changes the FP32 reduction order.
        for padded_n in [2usize, 4, 8, 16] {
            let route = select_lm_head_nvfp4_route(padded_n, true, KernelHandle(41), true, true);
            assert!(
                matches!(route, LmHeadNvfp4Route::BatchGemv(KernelHandle(41))),
                "padded_n={padded_n}: a resolved tier handle must win over the \
                 transposed fallbacks"
            );
        }
    }

    #[test]
    fn disabled_or_missing_batch_gemv_uses_transposed_fallback() {
        let disabled = select_lm_head_nvfp4_route(8, false, KernelHandle(82), true, true);
        assert!(matches!(disabled, LmHeadNvfp4Route::TransposedBf16));

        let missing_handle = select_lm_head_nvfp4_route(8, true, KernelHandle(0), true, true);
        assert!(matches!(missing_handle, LmHeadNvfp4Route::TransposedBf16));
    }

    #[test]
    fn transposed_fallback_prefers_bf16_then_other_for_wide_batches() {
        let bf16 = select_lm_head_nvfp4_route(17, true, KernelHandle(0), true, true);
        assert!(matches!(bf16, LmHeadNvfp4Route::TransposedBf16));

        let other = select_lm_head_nvfp4_route(17, true, KernelHandle(0), false, true);
        assert!(matches!(other, LmHeadNvfp4Route::TransposedOther));
    }

    #[test]
    fn missing_transposed_fallback_uses_plain_gemm() {
        let route = select_lm_head_nvfp4_route(17, true, KernelHandle(0), false, false);
        assert!(matches!(route, LmHeadNvfp4Route::PlainGemm));
    }

    #[test]
    fn small_batch_without_exact_gemv_keeps_plain_gemm_fallback() {
        let route = select_lm_head_nvfp4_route(4, false, KernelHandle(0), true, true);
        assert!(matches!(route, LmHeadNvfp4Route::PlainGemm));
    }
}
