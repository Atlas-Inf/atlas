// SPDX-License-Identifier: AGPL-3.0-only

//! The multi-hyperconnection weights: two sites per layer plus the
//! model-level mixer.
//!
//! Shapes, from the checkpoint (`hc_count = 4`, `hidden = 2560`, so
//! `hc_hidden = 10240`; `hc_lowrank = 320`):
//!
//! ```text
//! {lp}.attn_hyper_connection.hc_norm.weight                [10240]
//! {lp}.attn_hyper_connection.input_mix_weight_down.weight  [320, 10240]
//! {lp}.attn_hyper_connection.input_mix_weight_up.weight    [10240, 320]
//! {lp}.attn_hyper_connection.block_inject_weight.weight    [4, 10240]
//! {lp}.mlp_hyper_connection.*                              …same four
//! model.language_model.hyper_connection_mixer.*            …first THREE only
//! ```
//!
//! The model-level mixer has **no `block_inject_weight`** — it is built
//! `use_combine=False` in the reference and only collapses. It is also the
//! model's FINAL NORMALIZATION, which is why this checkpoint ships no
//! `model.norm.weight`.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::WeightStore;

use crate::layers::qwen3_attention::{HcFp8Pair, HcHeadWeights, HcLowRank, HcSiteWeights};
use crate::weight_map::{dense, dense_keep_f32};

/// Flips every `input_mix_weight_up` from the checkpoint's `[hc*H, rank]` to
/// the `[rank, hc*H]` the collapse kernels read.
///
/// WHY, in one line: the decode collapse gives one output dim to one thread
/// and contracts over `rank` sequentially, so in the checkpoint layout
/// adjacent threads walk rows 640 B apart — the kernel measured a flat
/// ~173 us regardless of T, ~38 GB/s of the part's ~273, and 23% of all decode
/// GPU time. Transposed, adjacent threads read adjacent bf16 and the
/// accumulation order is untouched, so it is coalesced AND bitwise identical.
/// The long form is in `hyper_connection.cu` under "WHY `up_w` IS STORED
/// TRANSPOSED", including the two kernel-side fixes that each got only one of
/// those two properties.
///
/// IN PLACE, through one shared staging buffer, because a second resident copy
/// is 6.55 MB x 97 sites = 635 MB on a box that loads at 113 of 119.6 GB.
///
/// IDEMPOTENT by device address. `load_head` is called once and its
/// `HcHeadWeights` cloned onto all 48 layers today, but a second transpose of
/// the same tensor would silently produce garbage rather than fail, so the
/// invariant is enforced here rather than assumed of every caller.
pub(super) struct UpTranspose<'a> {
    gpu: &'a dyn GpuBackend,
    kernel: KernelHandle,
    staging: DevicePtr,
    /// Rows of the CHECKPOINT layout, `hc_mult * hidden`.
    rows: u32,
    /// Columns of the checkpoint layout, `rank`.
    cols: u32,
    seen: HashSet<u64>,
    /// Optional block-scaled FP8 quantizers (`ATLAS_QWEN4EXP_HC_FP8=1`).
    fp8_quant_down: KernelHandle,
    fp8_quant_up: KernelHandle,
    hidden: u32,
    fp8_cache: HashMap<u64, (DevicePtr, DevicePtr)>,
}

impl<'a> UpTranspose<'a> {
    pub(super) fn new(gpu: &'a dyn GpuBackend, config: &ModelConfig) -> Result<Self> {
        let hidden = config.hidden_size as u32;
        let rows = (config.hc_mult * config.hidden_size) as u32;
        let cols = config.hc_lowrank as u32;
        let staging = gpu
            .alloc(rows as usize * cols as usize * 2)
            .context("qwen4_exp mHC: up_w transpose staging buffer")?;
        let fp8_on = std::env::var("ATLAS_QWEN4EXP_HC_FP8").as_deref() == Ok("1");
        let (fp8_quant_down, fp8_quant_up) = if fp8_on && config.hc_mult == 4 {
            let kd =
                crate::layers::try_kernel(gpu, "qwen4exp_hc_fp8_mma", "hc_quant_down_blk32_fp8");
            let ku =
                crate::layers::try_kernel(gpu, "qwen4exp_hc_fp8_mma", "hc_quant_up_blk32x4_fp8");
            if kd.0 != 0 && ku.0 != 0 {
                tracing::info!(
                    "qwen4_exp mHC: ATLAS_QWEN4EXP_HC_FP8=1 active (block-32/128 E4M3 FP16-MMA down_w + up_w)"
                );
                (kd, ku)
            } else {
                tracing::warn!(
                    "qwen4_exp mHC: ATLAS_QWEN4EXP_HC_FP8=1 requested but block-FP8 quantizer kernels absent"
                );
                (KernelHandle(0), KernelHandle(0))
            }
        } else {
            (KernelHandle(0), KernelHandle(0))
        };
        Ok(Self {
            gpu,
            kernel: gpu.kernel("hyper_connection", "hc_transpose_bf16")?,
            staging,
            rows,
            cols,
            seen: HashSet::new(),
            fp8_quant_down,
            fp8_quant_up,
            hidden,
            fp8_cache: HashMap::new(),
        })
    }

    fn quantize_fp8_down(&mut self, src: DevicePtr) -> Result<(DevicePtr, DevicePtr)> {
        if let Some(&pair) = self.fp8_cache.get(&src.0) {
            return Ok(pair);
        }
        let n_rows = self.cols; // rank
        let n_cols = self.rows; // hc_mult * hidden
        let n_blks = n_cols / 32;
        let dst = self
            .gpu
            .alloc(n_rows as usize * n_cols as usize)
            .context("qwen4_exp mHC FP8 down weight alloc")?;
        let scale = self
            .gpu
            .alloc(n_rows as usize * n_blks as usize * 2)
            .context("qwen4_exp mHC FP8 down scale alloc")?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.fp8_quant_down)
            .grid([n_rows, n_blks, 1])
            .block([32, 1, 1])
            .arg_ptr(src)
            .arg_ptr(dst)
            .arg_ptr(scale)
            .arg_u32(n_rows)
            .arg_u32(n_cols)
            .launch(stream)?;
        self.gpu.synchronize(stream)?;
        self.fp8_cache.insert(src.0, (dst, scale));
        Ok((dst, scale))
    }

    fn quantize_fp8_up(&mut self, src: DevicePtr) -> Result<(DevicePtr, DevicePtr)> {
        if let Some(&pair) = self.fp8_cache.get(&src.0) {
            return Ok(pair);
        }
        let n_rows = self.cols; // rank
        let n_cols = self.rows; // 4 * hidden
        let h_blks = self.hidden / 32;
        let dst = self
            .gpu
            .alloc(n_rows as usize * n_cols as usize)
            .context("qwen4_exp mHC FP8 up weight alloc")?;
        let scale = self
            .gpu
            .alloc(h_blks as usize * n_rows as usize * 4)
            .context("qwen4_exp mHC FP8 up scale alloc")?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.fp8_quant_up)
            .grid([n_rows, h_blks, 1])
            .block([128, 1, 1])
            .arg_ptr(src)
            .arg_ptr(dst)
            .arg_ptr(scale)
            .arg_u32(n_rows)
            .arg_u32(self.hidden)
            .launch(stream)?;
        self.gpu.synchronize(stream)?;
        self.fp8_cache.insert(src.0, (dst, scale));
        Ok((dst, scale))
    }

    fn quantize_site_fp8(
        &mut self,
        down_w: DevicePtr,
        up_w: DevicePtr,
    ) -> Result<Option<HcFp8Pair>> {
        if self.fp8_quant_down.0 == 0
            || self.fp8_quant_up.0 == 0
            || !self.hidden.is_multiple_of(32)
            || !self.rows.is_multiple_of(32)
        {
            return Ok(None);
        }
        let (dw, ds) = self.quantize_fp8_down(down_w)?;
        let (uw, us) = self.quantize_fp8_up(up_w)?;
        Ok(Some(HcFp8Pair {
            down_w: dw,
            down_scale: ds,
            up_w: uw,
            up_scale: us,
        }))
    }

    /// Transpose `up_w` in place. Copy out to staging, transpose back over the
    /// original — the two layouts are the same byte count, so the weight keeps
    /// its address and nothing downstream has to be re-pointed.
    fn apply(&mut self, up_w: DevicePtr) -> Result<()> {
        if up_w.is_null() || !self.seen.insert(up_w.0) {
            return Ok(());
        }
        let bytes = self.rows as usize * self.cols as usize * 2;
        self.gpu.copy_d2d(up_w, self.staging, bytes)?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.kernel)
            .grid([self.cols.div_ceil(32), self.rows.div_ceil(32), 1])
            .block([32, 32, 1])
            .arg_ptr(self.staging)
            .arg_ptr(up_w)
            .arg_u32(self.rows)
            .arg_u32(self.cols)
            .launch(stream)?;
        // Synchronous: the staging buffer is reused by the next site, so the
        // transpose has to have read it before that site's copy overwrites it.
        self.gpu.synchronize(stream)
    }

    /// Release the staging buffer. Not a `Drop` impl: freeing a device
    /// allocation can fail, and a loader that silently leaked 6.55 MB per
    /// model reload would be invisible until the box OOMed.
    pub(super) fn finish(self) -> Result<()> {
        self.gpu.free(self.staging)
    }
}

/// One hyper-connection site. `with_inject` is false only for the
/// model-level mixer.
fn load_site(
    store: &WeightStore,
    prefix: &str,
    rank: usize,
    with_inject: bool,
    tr: &mut UpTranspose<'_>,
) -> Result<HcLowRank> {
    let g = |name: &str| -> Result<DevicePtr> {
        dense(store, &format!("{prefix}.{name}.weight"))
            .map(|d| d.weight)
            .with_context(|| format!("qwen4_exp mHC: {prefix}.{name}.weight"))
    };
    let up_w = g("input_mix_weight_up")?;
    tr.apply(up_w)
        .with_context(|| format!("qwen4_exp mHC: transposing {prefix}.input_mix_weight_up"))?;
    // `hc_norm` feeds kernels declared `const float*`: keep an F32 checkpoint
    // native (FP4-Local ships it F32) and widen a BF16 one (NVFP4) by zero
    // extension — exact in both directions.
    let norm_w = dense_keep_f32(store, &format!("{prefix}.hc_norm.weight"), tr.gpu)
        .map(|d| d.weight)
        .with_context(|| format!("qwen4_exp mHC: {prefix}.hc_norm.weight"))?;
    let down_w = g("input_mix_weight_down")?;
    let inject_w = if with_inject {
        g("block_inject_weight")?
    } else {
        DevicePtr::NULL
    };
    // ATLAS_QWEN4EXP_FP8_MHC: on strix-hip Qwen4-35B-A3B (hc_dim=8192,
    // rank=256), pack norm-folded Q8 (int8) tiled weights for `hc_q8_decode`
    // (half the bytes, 512 B coalesced loads, no `normed` staging pass).
    // Elsewhere keep the legacy per-row FP8 E4M3 quantizer.
    let (down_fp8_w, down_fp8_scale, up_fp8_w, up_fp8_scale) =
        if crate::layers::ops::fp8_mhc_enabled() {
            let stream = tr.gpu.default_stream();
            let n = tr.cols; // [rank, hc*H] rows
            let k = tr.rows; // hc_mult * hidden columns
            let k_q8_down = if cfg!(atlas_hip) && k == 8192 && n == 256 {
                crate::layers::try_shipped_kernel(tr.gpu, "hc_q8_decode", "hc_q8_pack_down")
            } else {
                KernelHandle(0)
            };
            let k_q8_up = if k_q8_down.0 != 0 {
                crate::layers::try_shipped_kernel(tr.gpu, "hc_q8_decode", "hc_q8_pack_up")
            } else {
                KernelHandle(0)
            };
            if k_q8_down.0 != 0 && k_q8_up.0 != 0 {
                static LOGGED_Q8: std::sync::Once = std::sync::Once::new();
                LOGGED_Q8.call_once(|| {
                    tracing::info!(
                        "ATLAS_QWEN4EXP_FP8_MHC=1: packed norm-folded INT8 Q8 mHC weights (hc_q8_decode)"
                    )
                });
                let m_rows: u32 = if with_inject { 260 } else { 256 };
                let m_pad: u32 = m_rows.div_ceil(16) * 16;
                let fn_q8 = tr.gpu.alloc(m_pad as usize * 8192)?;
                let fn_sc = tr.gpu.alloc(m_pad as usize * 128 * 2)?;
                KernelLaunch::new(tr.gpu, k_q8_down)
                    .grid([m_pad, 128, 1])
                    .block([64, 1, 1])
                    .arg_ptr(down_w)
                    .arg_ptr(inject_w)
                    .arg_ptr(norm_w)
                    .arg_ptr(fn_q8)
                    .arg_ptr(fn_sc)
                    .arg_u32(m_rows)
                    .launch(stream)?;
                let up_q8 = tr.gpu.alloc(8192 * 256)?;
                let up_sc = tr.gpu.alloc(8192 * 8 * 2)?;
                KernelLaunch::new(tr.gpu, k_q8_up)
                    .grid([8192, 8, 1])
                    .block([32, 1, 1])
                    .arg_ptr(up_w)
                    .arg_ptr(up_q8)
                    .arg_ptr(up_sc)
                    .launch(stream)?;
                tr.gpu.synchronize(stream)?;
                (fn_q8, fn_sc, up_q8, up_sc)
            } else {
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    tracing::info!(
                        "ATLAS_QWEN4EXP_FP8_MHC=1: quantized mHC down/up weights to per-row FP8 E4M3 for decode"
                    )
                });
                let kernel = tr
                    .gpu
                    .kernel("gemv_fp8w", "quantize_bf16_to_fp8")
                    .context("qwen4_exp mHC: quantize_bf16_to_fp8 kernel")?;
                let quantize = |src: DevicePtr| -> Result<(DevicePtr, DevicePtr)> {
                    let w8 = tr
                        .gpu
                        .alloc(n as usize * k as usize)
                        .context("qwen4_exp mHC: fp8 weight buffer")?;
                    let sc = tr
                        .gpu
                        .alloc(n as usize * 4)
                        .context("qwen4_exp mHC: fp8 row-scale buffer")?;
                    crate::layers::ops::quantize_bf16_to_fp8(
                        tr.gpu, kernel, src, w8, sc, n, k, stream,
                    )?;
                    Ok((w8, sc))
                };
                let (dw, ds) = quantize(down_w).with_context(|| {
                    format!("qwen4_exp mHC: quantizing {prefix}.input_mix_weight_down")
                })?;
                let (uw, us) = quantize(up_w).with_context(|| {
                    format!("qwen4_exp mHC: quantizing {prefix}.input_mix_weight_up")
                })?;
                tr.gpu.synchronize(stream)?;
                (dw, ds, uw, us)
            }
        } else {
            (
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
            )
        };
    let fp8 = tr.quantize_site_fp8(down_w, up_w)?;
    Ok(HcLowRank {
        norm_w,
        down_w,
        up_w,
        inject_w,
        down_fp8_w,
        down_fp8_scale,
        up_fp8_w,
        up_fp8_scale,
        rank,
        fp8,
    })
}

/// The Sinkhorn fields are NULL on this path: `lowrank.is_some()` is what
/// selects the kernel, and leaving these dangling would be a live footgun if
/// a future dispatch site forgot to branch.
fn site(lowrank: HcLowRank) -> HcSiteWeights {
    HcSiteWeights {
        hc_fn: DevicePtr::NULL,
        hc_fn_bf16: DevicePtr::NULL,
        hc_base: DevicePtr::NULL,
        hc_scale: DevicePtr::NULL,
        lowrank: Some(lowrank),
    }
}

/// Both per-layer sites for one decoder layer.
pub(super) fn load_layer_sites(
    store: &WeightStore,
    lp: &str,
    config: &ModelConfig,
    tr: &mut UpTranspose<'_>,
) -> Result<(HcSiteWeights, HcSiteWeights)> {
    let rank = config.hc_lowrank;
    let attn = load_site(
        store,
        &format!("{lp}.attn_hyper_connection"),
        rank,
        true,
        tr,
    )?;
    let ffn = load_site(store, &format!("{lp}.mlp_hyper_connection"), rank, true, tr)?;
    Ok((site(attn), site(ffn)))
}

/// The model-level mixer, replicated onto every layer but consumed only by
/// the last one.
pub(super) fn load_head(
    store: &WeightStore,
    config: &ModelConfig,
    tr: &mut UpTranspose<'_>,
) -> Result<HcHeadWeights> {
    let prefix = format!("{}.hyper_connection_mixer", super::embed_prefix(config));
    load_head_at(store, &prefix, config, tr)
}

/// The same mixer, read from an explicit prefix. The MTP block carries its own
/// (`mtp.hyper_connection_mixer`) which is structurally identical to the
/// model-level one — same three tensors, same `use_combine=false` collapse —
/// but sits outside `embed_prefix`, so it cannot go through [`load_head`].
pub(super) fn load_head_at(
    store: &WeightStore,
    prefix: &str,
    config: &ModelConfig,
    tr: &mut UpTranspose<'_>,
) -> Result<HcHeadWeights> {
    let lowrank = load_site(store, prefix, config.hc_lowrank, false, tr)?;
    Ok(HcHeadWeights {
        hc_fn: DevicePtr::NULL,
        hc_base: DevicePtr::NULL,
        hc_scale: DevicePtr::NULL,
        lowrank: Some(lowrank),
    })
}
