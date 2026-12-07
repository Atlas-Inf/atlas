// SPDX-License-Identifier: AGPL-3.0-only

//! Shared pieces of the FP4-Local MXFP8 layer builders (`gdn_mx8`,
//! `attn_mx8`): the checked weight/scale lookup and the one BF16 prefill
//! scratch every MXFP8 layer expands into.

use anyhow::{Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use crate::layers::ops::qwen4exp_w8a8::{self, MxPrefill};
use crate::layers::ops::{self, Mxfp8Proj, Mxfp8Scratch};
use crate::weight_map::{dense_auto, free_loader_source};

/// Inputs per E8M0 scale.
pub(super) const MX8_GROUP: usize = 32;

/// Opt-in load-time BF16 -> MXFP8 conversion (`ATLAS_QWEN4EXP_BF16_TO_MXFP8`):
/// `1` / `all` converts GDN, full-attention, and shared-expert BF16 weights to
/// MXFP8 at load (reclaiming the BF16 sources) so `Mx8Gdn` / `Mx8AttnRt` /
/// `Mxfp8SharedExpert` run SM120 MXFP8 W8A8 prefill and `mxfp8_gemv_tc` decode.
/// `gdn` converts GDN + shared expert only (leaving full-attention on its
/// default arm). Unset / `0` leaves BF16 checkpoints untouched (`strict` mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bf16ToMx8 {
    Off,
    GdnAndShared,
    All,
}

pub(super) fn bf16_to_mx8_mode() -> Bf16ToMx8 {
    static MODE: std::sync::OnceLock<Bf16ToMx8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("ATLAS_QWEN4EXP_BF16_TO_MXFP8").as_deref() {
            Ok("1") | Ok("all") | Ok("true") => Bf16ToMx8::All,
            Ok("gdn") => Bf16ToMx8::GdnAndShared,
            _ => Bf16ToMx8::Off,
        },
    )
}

pub(super) fn bf16_to_mx8_gdn() -> bool {
    bf16_to_mx8_mode() != Bf16ToMx8::Off
}

pub(super) fn bf16_to_mx8_attn() -> bool {
    bf16_to_mx8_mode() == Bf16ToMx8::All
}

/// True when `{name}.weight` is BF16 in the store and its input width is a
/// whole number of 32-element MXFP8 blocks.
pub(super) fn bf16_present(store: &WeightStore, name: &str) -> bool {
    store.get(&format!("{name}.weight")).is_ok_and(|t| {
        t.dtype == WeightDtype::BF16 && t.shape.len() == 2 && t.shape[1].is_multiple_of(MX8_GROUP)
    })
}

/// An MXFP8 weight/scale pair loaded either directly from the store (`owned =
/// false`) or quantized from BF16 into fresh allocations (`owned = true`, with
/// the BF16 store tensor already reclaimed).
pub(super) struct MxModule {
    pub ptrs: [DevicePtr; 2],
    pub owned: bool,
}

impl MxModule {
    /// Release the buffers when the caller has copied/sliced them elsewhere.
    pub fn release(self, store: &WeightStore, gpu: &dyn GpuBackend, name: &str) -> Result<()> {
        if self.owned {
            gpu.free(self.ptrs[0])?;
            gpu.free(self.ptrs[1])?;
        } else {
            store.reclaim(gpu, &format!("{name}.weight"))?;
            store.reclaim(gpu, &format!("{name}.weight_scale"))?;
        }
        Ok(())
    }
}

/// The weight and scale buffers of one MXFP8 module, shapes checked.
pub(super) fn module(
    store: &WeightStore,
    name: &str,
    rows: usize,
    k: usize,
) -> Result<[DevicePtr; 2]> {
    let w = store.get(&format!("{name}.weight"))?;
    let s = store.get(&format!("{name}.weight_scale"))?;
    ensure!(
        w.dtype == WeightDtype::FP8E4M3
            && w.shape == [rows, k]
            && s.dtype == WeightDtype::UInt8
            && s.shape == [rows, k / MX8_GROUP],
        "{name}: expected MXFP8 [{rows}, {k}] + [{rows}, {}], got {:?} {:?} + {:?} {:?}",
        k / MX8_GROUP,
        w.dtype,
        w.shape,
        s.dtype,
        s.shape
    );
    Ok([w.ptr, s.ptr])
}

/// Load a native MXFP8 module, or quantize a BF16 module into MXFP8 at load
/// time (reclaiming the BF16 source) when `allow_bf16` is true.
pub(super) fn module_or_quantize(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    name: &str,
    rows: usize,
    k: usize,
    allow_bf16: bool,
) -> Result<MxModule> {
    let w_name = format!("{name}.weight");
    let w = store.get(&w_name)?;
    if w.dtype == WeightDtype::FP8E4M3 && store.contains(&format!("{name}.weight_scale")) {
        return Ok(MxModule {
            ptrs: module(store, name, rows, k)?,
            owned: false,
        });
    }
    ensure!(
        allow_bf16
            && w.dtype == WeightDtype::BF16
            && w.shape == [rows, k]
            && k.is_multiple_of(MX8_GROUP),
        "{name}: expected MXFP8 or BF16 [{rows}, {k}], got {:?} {:?} (allow_bf16={allow_bf16})",
        w.dtype,
        w.shape
    );
    let src = dense_auto(store, &w_name, gpu)?;
    let data = gpu.alloc(rows * k)?;
    let scales = ops::undo_on_err(gpu.alloc(rows * (k / MX8_GROUP)), || gpu.free(data))?;
    let quant_k = gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?;
    let stream = gpu.default_stream();
    ops::undo_on_err(
        ops::mxfp8_quantize(gpu, quant_k, src.weight, data, scales, rows, k, stream)
            .and_then(|()| gpu.synchronize(stream)),
        || {
            let _ = gpu.free(data);
            gpu.free(scales)
        },
    )?;
    free_loader_source(store, gpu, &w_name, src)?;
    Ok(MxModule {
        ptrs: [data, scales],
        owned: true,
    })
}

/// The prefill scratch every MXFP8 layer shares, sized for the largest
/// projection either layer kind holds (GDN `[Q|K|V|Z]` and `out_proj`,
/// attention `q` (with its gate) and `o`) and allocated by the first layer
/// that asks. Prefill runs layers one after another on one stream, so one
/// buffer serves them all.
pub(super) fn scratch_for(
    shared: &mut Option<Mxfp8Scratch>,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Mxfp8Scratch> {
    if let Some(s) = *shared {
        return Ok(s);
    }
    let h = config.hidden_size;
    let value_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let q_dim = config.num_attention_heads * config.head_dim;
    let q_rows = if config.attn_gated { 2 * q_dim } else { q_dim };
    let elems = [
        config.ssm_qkvz_size() * h,
        h * value_dim,
        q_rows * h,
        h * q_dim,
    ];
    let bytes = elems.into_iter().max().unwrap_or(0) * 2;
    ensure!(bytes > 0, "MXFP8 scratch: the config has no projection");
    let s = Mxfp8Scratch {
        ptr: gpu.alloc(bytes)?,
        bytes,
    };
    tracing::info!(
        "FP4-Local MXFP8: one {:.1} MB BF16 prefill scratch shared by every MXFP8 layer",
        bytes as f64 / 1e6
    );
    *shared = Some(s);
    Ok(s)
}

/// Under `ATLAS_QWEN4EXP_PREFILL_W8A8=1` (and not
/// `ATLAS_QWEN4EXP_PREFILL_BF16_PROJ`), a layer's W8A8 prefill GEMMs over
/// `projs`, their row buckets tuned up to the largest prefill pass.
pub(super) fn w8a8_prefill<const N: usize>(
    gpu: &dyn GpuBackend,
    projs: [&Mxfp8Proj; N],
    config: &ModelConfig,
) -> Result<Option<MxPrefill<N>>> {
    if !qwen4exp_w8a8::enabled() {
        return Ok(None);
    }
    let built = MxPrefill::build(gpu, projs, config.max_batch_tokens, gpu.default_stream());
    built.map(Some).map_err(|e| {
        e.context("MXFP8 W8A8 prefill install (ATLAS_QWEN4EXP_PREFILL_W8A8=0 loads without it)")
    })
}

/// `ATLAS_QWEN4EXP_MXFP8_TILED=1`: keep a chunk-tiled copy of each MXFP8
/// projection for decode/verify (`mxfp8_gemv_tc{8,16,32}_tiled`, bit-identical
/// to row-major `mxfp8_gemv_tc`) while prefill W8A8 keeps reading row-major.
pub(crate) fn tiled_decode_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ops::mxfp8_decode_tc() && std::env::var("ATLAS_QWEN4EXP_MXFP8_TILED").as_deref() == Ok("1")
    })
}

/// Build a chunk-tiled decode copy of `proj` when `ATLAS_QWEN4EXP_MXFP8_TILED=1`
/// and the shape + `_tiled` kernels fit. Returns `Ok(None)` when disabled.
pub(crate) fn tiled_decode_copy(
    gpu: &dyn GpuBackend,
    proj: &Mxfp8Proj,
) -> Result<Option<Mxfp8Proj>> {
    if !tiled_decode_enabled() {
        return Ok(None);
    }
    let (n, k) = (proj.n as usize, proj.k as usize);
    if !n.is_multiple_of(16) || !k.is_multiple_of(64) {
        return Ok(None);
    }
    if crate::layers::try_kernel(gpu, "mxfp8_gemv", "mxfp8_gemv_tc8_tiled").0 == 0
        || crate::layers::try_kernel(gpu, "mxfp8_gemv", "mxfp8_tile16").0 == 0
    {
        return Ok(None);
    }
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "qwen4_exp MXFP8: ATLAS_QWEN4EXP_MXFP8_TILED=1 active (chunk-tiled decode twins)"
        );
    });
    let stream = gpu.default_stream();
    let mut copy = crate::weight_map::Mxfp8Weight::alloc(gpu, n, k)?;
    let built = (|| -> Result<()> {
        gpu.copy_d2d_async(proj.w.data, copy.data, n * k, stream)?;
        gpu.copy_d2d_async(proj.w.scales, copy.scales, n * k / ops::MXFP8_BLOCK, stream)?;
        gpu.synchronize(stream)?;
        ops::mxfp8_tile_in_place(gpu, &mut copy, n, k, stream)
    })();
    if let Err(e) = built {
        let _ = gpu.free(copy.data);
        let _ = gpu.free(copy.scales);
        return Err(e);
    }
    Ok(Some(Mxfp8Proj {
        w: copy,
        n: proj.n,
        k: proj.k,
    }))
}
