// SPDX-License-Identifier: AGPL-3.0-only

//! Fast GPU-planned, banded L2-resident prefill MoE (`dsv41_prefill_moe.cu`).
//!
//! Replaces CPU `Plan::new` / `Runs::new` (D2H/H2D sync) and the 504 MiB
//! `pair_out` intermediate buffer on L3-tiled routed experts with:
//!   1. 100% GPU multi-band expert plan (`hist` + `prefix` + `scatter`).
//!   2. 96x192x128 L3 `W1W3` + fused SwiGLU -> MXFP8 (`dsv41_mxg_w1w3_96x192`),
//!      plus evict-first `w1w3_ef` and pipelined scheduling inspired by GB10
//!      SM121 prefill MoE work in `knapcio/ds41-fast`, `christopherowen/spark-ds41f`,
//!      and `Bonelli Systems Pico`.
//!   3. 128x256x128 L2-banded `W2` (`dsv41_mxg_w2_banded`) over a 10.67 MiB
//!      persisting L2 FP32 accumulator band with slot-ticketed 0-ULP summing.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::l3;
use super::parts::{Held, PARTS};
use super::shape::Shape;
use super::weights::{ExpertSlab, Slice};

/// Tokens per W2 band (`PM_BAND_M` in `dsv41_prefill_moe.cu`).
/// `8320 = 65 * 128` covers BOTH `32768` (TP=4) and `32784` (TP=3) in 4 bands
/// (`4 * 8320 = 33280`) while fitting a full NT=5 stripe (`20.3 MiB`) in L2.
pub const PM_BAND_M: usize = 8_320;
/// Maximum supported bands (`PM_MAX_BANDS` in `dsv41_prefill_moe.cu`).
pub const PM_MAX_BANDS: usize = 4;
/// Maximum batch rows covered by `PM_MAX_BANDS`.
pub const PM_MAX_ROWS: usize = PM_BAND_M * PM_MAX_BANDS;
/// Maximum routed experts supported by shared histogram (`PM_MAX_EXPERTS`).
const PM_MAX_EXPERTS: usize = 384;
/// Words in `meta` (`PM_META_WORDS` in `dsv41_prefill_moe.cu`).
const PM_META_WORDS: usize = 48;
/// Dynamic shared memory for `dsv41_mxg_w1w3_96x192` and `dsv41_mxg_w2_banded`.
const W1_SHARED: u32 = 78_336;
const SHARED_W1W3_SHARED: u32 = 99_392;
const W2_SHARED_K576: u32 = 73_728;
const W2_SHARED_K768: u32 = 75_776;
/// Persistent CTA grid for `dsv41_mxg_w2_banded` (matches GB10 48 SMs).
const W2_GRID: u32 = 48;

const MODULE: &str = "dsv41_prefill_moe";

fn disabled_by_env() -> bool {
    std::env::var("ATLAS_DSV41_NO_PREFILL_MOE")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// GPU-side buffers and kernel handles for fast prefill MoE on L3 slabs.
pub struct PrefillMoe {
    hist: KernelHandle,
    prefix: KernelHandle,
    scatter: KernelHandle,
    w1w3: KernelHandle,
    w1w3_ef: KernelHandle,
    shared_w1w3_swiglu_mx: Option<KernelHandle>,
    w2_banded: KernelHandle,
    w2_shared_bf16: KernelHandle,
    w2_shared_bf16_pin: KernelHandle,
    w2_direct_nt1: KernelHandle,
    w2_direct_nt2: KernelHandle,
    w2_direct_nt5: KernelHandle,
    #[allow(dead_code)]
    w2_direct_nt5_noef: KernelHandle,
    w2_pin_nt1: KernelHandle,
    w2_pin_nt2: KernelHandle,
    repack3: KernelHandle,
    repack3_tail: KernelHandle,
    repack20: KernelHandle,
    scatter_sub256_ef: KernelHandle,
    scatter_band_ef: KernelHandle,
    counts: DevicePtr,
    cursors: DevicePtr,
    w1_work: DevicePtr,
    w2_tiles: DevicePtr,
    meta: DevicePtr,
    row_of: DevicePtr,
    slot_of: DevicePtr,
    sorted_weights: DevicePtr,
    out_fp32_band: DevicePtr,
    ticket_band: DevicePtr,
    experts: usize,
    #[allow(dead_code)]
    part_rows: usize,
    w2_tile_stride: usize,
    band_cap_rows: usize,
    max_rows: usize,
    w2_shared: u32,
}

impl PrefillMoe {
    /// Allocate fast prefill MoE state when the shape, L3 layout, and compiled
    /// kernels match; returns `Ok(None)` otherwise so callers fall back cleanly.
    pub fn try_alloc(
        gpu: &dyn GpuBackend,
        s: &Shape,
        max_rows: usize,
        held: Held,
    ) -> Result<Option<Self>> {
        let (part_rows, part_n) = (held.part_even(s.inter), s.hidden / PARTS);
        let (
            w2_banded_name,
            w2_shared_name,
            w2_shared_pin_name,
            w2_nt1_name,
            w2_nt2_name,
            w2_nt5_name,
            w2_nt5_noef_name,
            w2_pin_nt1_name,
            w2_pin_nt2_name,
            w2_shared,
        ) = match part_rows {
            576 => (
                "dsv41_mxg_w2_banded",
                "dsv41_w2_shared_bf16",
                "dsv41_w2_shared_bf16_pin",
                "dsv41_mxg_w2_direct_nt1",
                "dsv41_mxg_w2_direct_nt2",
                "dsv41_mxg_w2_direct_nt5",
                "dsv41_mxg_w2_direct_nt5_noef",
                "dsv41_mxg_w2_pin_nt1",
                "dsv41_mxg_w2_pin_nt2",
                W2_SHARED_K576,
            ),
            768 => (
                "dsv41_mxg_w2_banded_k768",
                "dsv41_w2_shared_bf16_k768",
                "dsv41_w2_shared_bf16_pin_k768",
                "dsv41_mxg_w2_direct_nt1_k768",
                "dsv41_mxg_w2_direct_nt2_k768",
                "dsv41_mxg_w2_direct_nt5_k768",
                "dsv41_mxg_w2_direct_nt5_k768_noef",
                "dsv41_mxg_w2_pin_nt1_k768",
                "dsv41_mxg_w2_pin_nt2_k768",
                W2_SHARED_K768,
            ),
            _ => return Ok(None),
        };
        if !l3::enabled()
            || disabled_by_env()
            || !s.hidden.is_multiple_of(256)
            || !part_n.is_multiple_of(256)
            || s.experts == 0
            || s.experts > PM_MAX_EXPERTS
            || !gpu.ships_kernel(MODULE, "dsv41_mxg_w1w3_96x192_ef")
            || !gpu.ships_kernel(MODULE, w2_banded_name)
            || !gpu.ships_kernel(MODULE, w2_shared_name)
            || !gpu.ships_kernel(MODULE, w2_shared_pin_name)
            || !gpu.ships_kernel(MODULE, w2_nt1_name)
            || !gpu.ships_kernel(MODULE, w2_nt2_name)
            || !gpu.ships_kernel(MODULE, w2_nt5_name)
            || !gpu.ships_kernel(MODULE, w2_nt5_noef_name)
            || !gpu.ships_kernel(MODULE, w2_pin_nt1_name)
            || !gpu.ships_kernel(MODULE, w2_pin_nt2_name)
            || !gpu.ships_kernel(MODULE, "dsv41_prefill_moe_scatter_band_ef")
        {
            return Ok(None);
        }
        let max_rows = max_rows.min(PM_MAX_ROWS);
        let pairs = max_rows * s.top_k;
        let w1_n_tiles = part_rows.div_ceil(192);
        let max_w1_work = (s.experts + pairs / 96 + 1) * w1_n_tiles;
        let band_cap_rows = max_rows.min(PM_BAND_M);
        let w2_tile_stride = s.experts + (band_cap_rows * s.top_k) / 128 + 2;

        let counts = gpu.alloc(PM_MAX_BANDS * s.experts * 4)?;
        let cursors = gpu.alloc(PM_MAX_BANDS * s.experts * 4)?;
        let w1_work = gpu.alloc(max_w1_work * 16)?;
        let w2_tiles = gpu.alloc(PM_MAX_BANDS * w2_tile_stride * 12)?;
        let meta = gpu.alloc(PM_META_WORDS * 4)?;
        let row_of = gpu.alloc(pairs * 4)?;
        let slot_of = gpu.alloc(pairs)?;
        let sorted_weights = gpu.alloc(pairs * 4)?;
        let need_fp32_band = std::env::var_os("ATLAS_DSV41_W2_FP32").is_some()
            || held.count > 1
            || s.hidden != 5120
            || part_n != 1280;
        let (out_fp32_band, ticket_band) = if need_fp32_band {
            (
                gpu.alloc(band_cap_rows * 256 * 4)?,
                gpu.alloc(band_cap_rows * 4)?,
            )
        } else {
            (DevicePtr::NULL, DevicePtr::NULL)
        };

        // `counts`, `out_fp32_band`, and `ticket_band` are self-resetting after every pass; zero once at init.
        let init_s = gpu.default_stream();
        gpu.memset_zero_async(counts, PM_MAX_BANDS * s.experts * 4, init_s)?;
        if need_fp32_band {
            gpu.memset_zero_async(out_fp32_band, band_cap_rows * 256 * 4, init_s)?;
            gpu.memset_zero_async(ticket_band, band_cap_rows * 4, init_s)?;
        }
        gpu.synchronize(init_s)?;

        Ok(Some(Self {
            hist: gpu.kernel(MODULE, "dsv41_prefill_moe_hist")?,
            prefix: gpu.kernel(MODULE, "dsv41_prefill_moe_prefix")?,
            scatter: gpu.kernel(MODULE, "dsv41_prefill_moe_scatter")?,
            w1w3: gpu.kernel(MODULE, "dsv41_mxg_w1w3_96x192")?,
            w1w3_ef: gpu.kernel(MODULE, "dsv41_mxg_w1w3_96x192_ef")?,
            shared_w1w3_swiglu_mx: gpu
                .ships_kernel(MODULE, "dsv41_mxg_shared_w1w3_swiglu_mx")
                .then(|| gpu.kernel(MODULE, "dsv41_mxg_shared_w1w3_swiglu_mx"))
                .transpose()?,
            w2_banded: gpu.kernel(MODULE, w2_banded_name)?,
            w2_shared_bf16: gpu.kernel(MODULE, w2_shared_name)?,
            w2_shared_bf16_pin: gpu.kernel(MODULE, w2_shared_pin_name)?,
            w2_direct_nt1: gpu.kernel(MODULE, w2_nt1_name)?,
            w2_direct_nt2: gpu.kernel(MODULE, w2_nt2_name)?,
            w2_direct_nt5: gpu.kernel(MODULE, w2_nt5_name)?,
            w2_direct_nt5_noef: gpu.kernel(MODULE, w2_nt5_noef_name)?,
            w2_pin_nt1: gpu.kernel(MODULE, w2_pin_nt1_name)?,
            w2_pin_nt2: gpu.kernel(MODULE, w2_pin_nt2_name)?,
            repack3: gpu.kernel(MODULE, "dsv41_prefill_moe_repack3")?,
            repack3_tail: gpu.kernel(MODULE, "dsv41_prefill_moe_repack3_tail")?,
            repack20: gpu.kernel(MODULE, "dsv41_prefill_moe_repack20")?,
            scatter_sub256_ef: gpu.kernel(MODULE, "dsv41_prefill_moe_scatter_sub256_ef")?,
            scatter_band_ef: gpu.kernel(MODULE, "dsv41_prefill_moe_scatter_band_ef")?,
            counts,
            cursors,
            w1_work,
            w2_tiles,
            meta,
            row_of,
            slot_of,
            sorted_weights,
            out_fp32_band,
            ticket_band,
            experts: s.experts,
            part_rows,
            w2_tile_stride,
            band_cap_rows,
            max_rows,
            w2_shared,
        }))
    }

    pub fn supports_rows(&self, rows: usize) -> bool {
        rows > 0 && rows <= self.max_rows
    }

    pub fn band_ptr(&self) -> DevicePtr {
        self.out_fp32_band
    }

    pub fn band_pin_bytes(&self, rows: usize) -> usize {
        rows.min(self.band_cap_rows) * 256 * 4
    }

    pub fn num_bands(rows: usize) -> usize {
        rows.div_ceil(PM_BAND_M).clamp(1, PM_MAX_BANDS)
    }

    /// Build the multi-band expert plan 100% on GPU (zero D2H/H2D sync).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        gpu: &dyn GpuBackend,
        chosen: DevicePtr,
        weights: DevicePtr,
        rows: usize,
        top_k: usize,
        experts: usize,
        part_rows: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            rows <= self.max_rows,
            "prefill_moe: rows {rows} > {}",
            self.max_rows
        );
        let num_bands = Self::num_bands(rows) as u32;
        let w1_n_tiles = div_ceil(part_rows as u32, 192);
        KernelLaunch::new(gpu, self.hist)
            .grid([96, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(chosen)
            .arg_ptr(self.counts)
            .arg_u32(rows as u32)
            .arg_u32(top_k as u32)
            .arg_u32(experts as u32)
            .arg_u32(num_bands)
            .launch(stream)?;
        KernelLaunch::new(gpu, self.prefix)
            .grid([1, 1, 1])
            .block([384, 1, 1])
            .arg_ptr(self.counts)
            .arg_ptr(self.cursors)
            .arg_ptr(self.w1_work)
            .arg_ptr(self.w2_tiles)
            .arg_ptr(self.meta)
            .arg_u32(experts as u32)
            .arg_u32(w1_n_tiles)
            .arg_u32(num_bands)
            .arg_u32(self.w2_tile_stride as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, self.scatter)
            .grid([96, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(chosen)
            .arg_ptr(weights)
            .arg_ptr(self.cursors)
            .arg_ptr(self.row_of)
            .arg_ptr(self.slot_of)
            .arg_ptr(self.sorted_weights)
            .arg_u32(rows as u32)
            .arg_u32(top_k as u32)
            .arg_u32(experts as u32)
            .arg_u32(num_bands)
            .launch(stream)
    }

    /// Launch 96x192x128 L3 `W1W3` + SwiGLU -> MXFP8 across all experts.
    #[allow(clippy::too_many_arguments)]
    pub fn w1w3(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        codes: DevicePtr,
        sf: DevicePtr,
        act_codes: DevicePtr,
        act_sf: DevicePtr,
        rows: usize,
        top_k: usize,
        experts: usize,
        part_rows: usize,
        hidden: usize,
        limit: f32,
        stream: u64,
    ) -> Result<()> {
        let (data, scales) = slab.layout();
        let w3_off = (data + scales) as u32;
        let w1_n_tiles = part_rows.div_ceil(192);
        let max_w1_work = ((experts + (rows * top_k) / 96 + 1) * w1_n_tiles) as u32;
        let w1_kern = if rows <= 4096 {
            self.w1w3_ef
        } else {
            self.w1w3
        };
        KernelLaunch::new(gpu, w1_kern)
            .grid([max_w1_work, 1, 1])
            .block([384, 1, 1])
            .shared_mem(W1_SHARED)
            .arg_ptr(codes)
            .arg_ptr(sf)
            .arg_ptr(self.row_of)
            .arg_ptr(self.sorted_weights)
            .arg_ptr(slab.base)
            .arg_ptr(self.w1_work)
            .arg_ptr(self.meta)
            .arg_ptr(act_codes)
            .arg_ptr(act_sf)
            .arg_u64(slab.stride() as u64)
            .arg_u32(0)
            .arg_u32(w3_off)
            .arg_u32(data as u32)
            .arg_u32(w3_off + data as u32)
            .arg_u32(part_rows as u32)
            .arg_u32(hidden as u32)
            .arg_f32(limit)
            .arg_ptr(slab.scale_code)
            .arg_ptr(slab.scale_exc)
            .arg_u32(slab.code_mat_stride as u32)
            .arg_u32(data as u32)
            .launch(stream)
    }

    /// Whether the fused 128x128x128 shared-expert W1+W3+SwiGLU -> MXFP8 kernel
    /// is available for `(part_rows, hidden)`.
    pub fn can_shared_w1w3(&self, part_rows: usize, hidden: usize) -> bool {
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disabled = *DISABLED
            .get_or_init(|| std::env::var("ATLAS_DSV41_NO_SHARED_W1W3").as_deref() == Ok("1"));
        !disabled
            && self.shared_w1w3_swiglu_mx.is_some()
            && part_rows > 0
            && part_rows.is_multiple_of(32)
            && hidden > 0
            && hidden.is_multiple_of(128)
    }

    /// Launch fused 128x128x128 shared-expert W1 + W3 + SwiGLU -> MXFP8 directly
    /// from row-major MXFP8 activations `(codes, sf)` and row-major FP8 weights
    /// `(w1, w3)` (eliminating `sc.gemm.coded`, `w1.gemm`, `w3.gemm`,
    /// `activate_codes`, and the `shared_gate_up` BF16 DRAM roundtrip).
    #[allow(clippy::too_many_arguments)]
    pub fn shared_w1w3_swiglu_mx(
        &self,
        gpu: &dyn GpuBackend,
        codes: DevicePtr,
        sf: DevicePtr,
        w1: Slice,
        w3: Slice,
        out_codes: DevicePtr,
        out_sf: DevicePtr,
        rows: usize,
        part_rows: usize,
        hidden: usize,
        limit: f32,
        stream: u64,
    ) -> Result<()> {
        let kern = self
            .shared_w1w3_swiglu_mx
            .expect("checked can_shared_w1w3 before launch");
        KernelLaunch::new(gpu, kern)
            .grid([
                div_ceil(part_rows as u32, 128),
                div_ceil(rows as u32, 128),
                1,
            ])
            .block([512, 1, 1])
            .shared_mem(SHARED_W1W3_SHARED)
            .arg_ptr(codes)
            .arg_ptr(sf)
            .arg_ptr(w1.data)
            .arg_ptr(w1.scales)
            .arg_ptr(w3.data)
            .arg_ptr(w3.scales)
            .arg_ptr(out_codes)
            .arg_ptr(out_sf)
            .arg_u32(rows as u32)
            .arg_u32(part_rows as u32)
            .arg_u32(hidden as u32)
            .arg_f32(limit)
            .launch(stream)
    }

    /// Reset `meta[8..32]` W2 work counters when iterating multiple held parts.
    pub fn reset_w2_counters(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        gpu.memset_zero_async(self.meta.offset(8 * 4), (PM_META_WORDS - 8) * 4, stream)
    }

    /// Launch banded L2-resident L3 `W2` for one output stripe (`stripe` in `0..PARTS`).
    #[allow(clippy::too_many_arguments)]
    pub fn w2_stripe(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        act_codes: DevicePtr,
        act_sf: DevicePtr,
        shared_out: DevicePtr,
        y_stripe: DevicePtr,
        rows: usize,
        top_k: usize,
        hidden: usize,
        stripe: usize,
        accumulate: bool,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            !self.out_fp32_band.is_null(),
            "prefill_moe: w2_stripe requires ATLAS_DSV41_W2_FP32=1 on direct-BF16 shapes"
        );
        let (data, scales) = slab.layout();
        let w2_off = (2 * (data + scales)) as u32;
        let part_n = hidden / PARTS;
        let nt_count = (part_n / 256) as u32;
        let col_base = (stripe * part_n) as u32;
        let num_bands = Self::num_bands(rows);
        for b in 0..num_bands {
            let tiles_b = self.w2_tiles.offset(b * self.w2_tile_stride * 12);
            let n_tiles_b = self.meta.offset((1 + b) * 4);
            let work_ctr = self.meta.offset((8 + stripe * PM_MAX_BANDS + b) * 4);
            KernelLaunch::new(gpu, self.w2_banded)
                .grid([W2_GRID, 1, 1])
                .block([512, 1, 1])
                .shared_mem(self.w2_shared)
                .arg_ptr(act_codes)
                .arg_ptr(act_sf)
                .arg_ptr(self.row_of)
                .arg_ptr(self.slot_of)
                .arg_ptr(slab.base)
                .arg_ptr(tiles_b)
                .arg_ptr(n_tiles_b)
                .arg_ptr(work_ctr)
                .arg_ptr(shared_out)
                .arg_ptr(self.out_fp32_band)
                .arg_ptr(self.ticket_band)
                .arg_ptr(y_stripe)
                .arg_u64(slab.stride() as u64)
                .arg_u32(w2_off)
                .arg_u32(w2_off + data as u32)
                .arg_u32(col_base)
                .arg_u32(nt_count)
                .arg_u32((b * PM_BAND_M) as u32)
                .arg_u32(part_n as u32)
                .arg_u32(hidden as u32)
                .arg_u32(top_k as u32)
                .arg_u32(u32::from(accumulate))
                .arg_ptr(slab.scale_code)
                .arg_ptr(slab.scale_exc)
                .arg_u32(slab.code_mat_stride as u32)
                .arg_u32(data as u32)
                .launch(stream)?;
        }
        Ok(())
    }

    /// Launch direct-into-`y_out` `shared_w2` + routed L3 `W2` (`B=2`, `NT=2`
    /// L2-optimal chunks) for `nt_count` 256-col tiles starting at `col_base`
    /// into `[rows, part_n]` BF16 at `y_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn w2_sub_stripe_fused(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        act_codes: DevicePtr,
        act_sf: DevicePtr,
        sh_act_codes: DevicePtr,
        sh_act_sf: DevicePtr,
        sh_w2: Slice,
        y_out: DevicePtr,
        rows: usize,
        top_k: usize,
        col_base: usize,
        nt_count: usize,
        part_n: usize,
        _ctr_slot: usize,
        stream: u64,
    ) -> Result<()> {
        let (data, scales) = slab.layout();
        let w2_off = (2 * (data + scales)) as u32;
        let num_bands = Self::num_bands(rows);
        for b in 0..num_bands {
            let tok_base = b * PM_BAND_M;
            let band_rows = (rows - tok_base).min(PM_BAND_M);
            let tiles_b = self.w2_tiles.offset(b * self.w2_tile_stride * 12);
            let n_tiles_b = self.meta.offset((1 + b) * 4);
            let sh_m_grid = div_ceil(band_rows as u32, 128);
            let grid_tiles = (self.experts + (band_rows * top_k) / 128 + 2)
                .min(self.w2_tile_stride) as u32;
            let mut nt_off = 0usize;
            // With `PM_BAND_M = 8320`, each band's full 5-tile stripe (`[8320, 1280]`
            // BF16 = 20.3 MiB) fits inside 24 MiB L2, enabling 1-pass `w2_direct_nt5`
            // (3x fewer `act_codes` reads and zero `scatter_band_ef`, -42 ms on 32K).
            let use_nt5 = band_rows <= PM_BAND_M && nt_count == 5;
            let use_nt5_noef = std::env::var("ATLAS_DSV41_W2_NT5_NOEF").as_deref() == Ok("1");
            while nt_off < nt_count {
                let chunk = if use_nt5 {
                    5
                } else {
                    (nt_count - nt_off).min(2)
                };
                let col_in_stripe = nt_off * 256;
                let col_global = col_base + col_in_stripe;
                KernelLaunch::new(gpu, self.w2_shared_bf16)
                    .grid([sh_m_grid, chunk as u32, 1])
                    .block([512, 1, 1])
                    .shared_mem(self.w2_shared)
                    .arg_ptr(sh_act_codes)
                    .arg_ptr(sh_act_sf)
                    .arg_ptr(sh_w2.data)
                    .arg_ptr(sh_w2.scales)
                    .arg_ptr(y_out)
                    .arg_u32(col_global as u32)
                    .arg_u32(col_in_stripe as u32)
                    .arg_u32(tok_base as u32)
                    .arg_u32(band_rows as u32)
                    .arg_u32(part_n as u32)
                    .launch(stream)?;
                let direct_kern = match chunk {
                    5 if use_nt5_noef => self.w2_direct_nt5_noef,
                    5 => self.w2_direct_nt5,
                    2 => self.w2_direct_nt2,
                    _ => self.w2_direct_nt1,
                };
                KernelLaunch::new(gpu, direct_kern)
                    .grid([grid_tiles, 1, 1])
                    .block([512, 1, 1])
                    .shared_mem(self.w2_shared)
                    .arg_ptr(act_codes)
                    .arg_ptr(act_sf)
                    .arg_ptr(self.row_of)
                    .arg_ptr(slab.base)
                    .arg_ptr(tiles_b)
                    .arg_ptr(n_tiles_b)
                    .arg_ptr(y_out)
                    .arg_u64(slab.stride() as u64)
                    .arg_u32(w2_off)
                    .arg_u32(w2_off + data as u32)
                    .arg_u32(col_global as u32)
                    .arg_u32(col_in_stripe as u32)
                    .arg_u32(part_n as u32)
                    .arg_ptr(slab.scale_code)
                    .arg_ptr(slab.scale_exc)
                    .arg_u32(slab.code_mat_stride as u32)
                    .arg_u32(data as u32)
                    .launch(stream)?;
                nt_off += chunk;
            }
        }
        Ok(())
    }

    /// Launch L2-pinned band-local `shared_w2` + routed L3 `W2` (`NT=2,2,1`,
    /// `W_EF=false`) into contiguous `[band_rows, 512]` BF16 at `y_pin` (`<= 16.1 MiB`),
    /// then stream each chunk to `[rows, part_n]` BF16 `y_out` with `L2::evict_first`.
    #[allow(clippy::too_many_arguments)]
    pub fn w2_sub_stripe_pinned(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        act_codes: DevicePtr,
        act_sf: DevicePtr,
        sh_act_codes: DevicePtr,
        sh_act_sf: DevicePtr,
        sh_w2: Slice,
        y_pin: DevicePtr,
        y_out: DevicePtr,
        rows: usize,
        top_k: usize,
        col_base: usize,
        nt_count: usize,
        part_n: usize,
        stream: u64,
    ) -> Result<()> {
        let (data, scales) = slab.layout();
        let w2_off = (2 * (data + scales)) as u32;
        let num_bands = Self::num_bands(rows);
        let dst_u4_cols = (part_n / 8) as u32;
        for b in 0..num_bands {
            let tok_base = b * PM_BAND_M;
            let band_rows = (rows - tok_base).min(PM_BAND_M);
            let tiles_b = self.w2_tiles.offset(b * self.w2_tile_stride * 12);
            let n_tiles_b = self.meta.offset((1 + b) * 4);
            let sh_m_grid = div_ceil(band_rows as u32, 128);
            let grid_tiles = (self.experts + (band_rows * top_k) / 128 + 2)
                .min(self.w2_tile_stride) as u32;
            let mut nt_off = 0usize;
            while nt_off < nt_count {
                let chunk = (nt_count - nt_off).min(2);
                let pin_n = chunk * 256;
                let col_in_stripe = nt_off * 256;
                let col_global = col_base + col_in_stripe;
                KernelLaunch::new(gpu, self.w2_shared_bf16_pin)
                    .grid([sh_m_grid, chunk as u32, 1])
                    .block([512, 1, 1])
                    .shared_mem(self.w2_shared)
                    .arg_ptr(sh_act_codes)
                    .arg_ptr(sh_act_sf)
                    .arg_ptr(sh_w2.data)
                    .arg_ptr(sh_w2.scales)
                    .arg_ptr(y_pin)
                    .arg_u32(col_global as u32)
                    .arg_u32(0u32)
                    .arg_u32(tok_base as u32)
                    .arg_u32(band_rows as u32)
                    .arg_u32(pin_n as u32)
                    .launch(stream)?;
                let pin_kern = if chunk == 2 {
                    self.w2_pin_nt2
                } else {
                    self.w2_pin_nt1
                };
                KernelLaunch::new(gpu, pin_kern)
                    .grid([grid_tiles, 1, 1])
                    .block([512, 1, 1])
                    .shared_mem(self.w2_shared)
                    .arg_ptr(act_codes)
                    .arg_ptr(act_sf)
                    .arg_ptr(self.row_of)
                    .arg_ptr(slab.base)
                    .arg_ptr(tiles_b)
                    .arg_ptr(n_tiles_b)
                    .arg_ptr(y_pin)
                    .arg_u64(slab.stride() as u64)
                    .arg_u32(w2_off)
                    .arg_u32(w2_off + data as u32)
                    .arg_u32(col_global as u32)
                    .arg_u32(0u32)
                    .arg_u32(pin_n as u32)
                    .arg_u32(tok_base as u32)
                    .arg_ptr(slab.scale_code)
                    .arg_ptr(slab.scale_exc)
                    .arg_u32(slab.code_mat_stride as u32)
                    .arg_u32(data as u32)
                    .launch(stream)?;
                let src_u4_cols = (pin_n / 8) as u32;
                let total_u4 = (band_rows as u32) * src_u4_cols;
                KernelLaunch::new(gpu, self.scatter_band_ef)
                    .grid([div_ceil(total_u4, 256), 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(y_pin)
                    .arg_ptr(y_out)
                    .arg_u32(band_rows as u32)
                    .arg_u32(src_u4_cols)
                    .arg_u32(dst_u4_cols)
                    .arg_u32((col_in_stripe / 8) as u32)
                    .arg_u32(tok_base as u32)
                    .launch(stream)?;
                nt_off += chunk;
            }
        }
        Ok(())
    }

    /// Sub-stripe `(col_base, nt_cnt, pn, off_bytes, slot)` descriptors for
    /// Stripe 0 (`[256, 512, 512]`, `tail == false`) or Stripe 3 (`[512, 512, 256]`).
    pub fn sub_stripe_specs(rows: usize, tail: bool) -> [(usize, usize, usize, usize, usize); 3] {
        if tail {
            [
                (3840, 2, 512, 0, 5),
                (4352, 2, 512, rows * 512 * 2, 6),
                (4864, 1, 256, rows * 1024 * 2, 7),
            ]
        } else {
            [
                (0, 1, 256, 0, 0),
                (256, 2, 512, rows * 256 * 2, 1),
                (768, 2, 512, rows * 768 * 2, 2),
            ]
        }
    }

    /// Repack owned rows of Stripe 0 (`[256, 512, 512]`, `tail == false`) or
    /// Stripe 3 (`[512, 512, 256]`, `tail == true`) from `shared_out` into
    /// contiguous `[own_count, 1280]` BF16 at `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn repack_stripe_owned(
        &self,
        gpu: &dyn GpuBackend,
        shared_out: DevicePtr,
        dst: DevicePtr,
        rows: usize,
        own_first: usize,
        own_count: usize,
        tail: bool,
        stream: u64,
    ) -> Result<()> {
        let (n0, n1, n2) = if tail {
            (512, 512, 256)
        } else {
            (256, 512, 512)
        };
        let s0 = shared_out.offset(own_first * n0 * 2);
        let s1 = shared_out.offset(rows * n0 * 2 + own_first * n1 * 2);
        let s2 = shared_out.offset(rows * (n0 + n1) * 2 + own_first * n2 * 2);
        let kern = if tail {
            self.repack3_tail
        } else {
            self.repack3
        };
        KernelLaunch::new(gpu, kern)
            .grid([own_count as u32, 1, 1])
            .block([160, 1, 1])
            .arg_ptr(s0)
            .arg_ptr(s1)
            .arg_ptr(s2)
            .arg_ptr(dst)
            .arg_u32(own_count as u32)
            .launch(stream)
    }

    /// Launch direct-into-contiguous `[rows, 256]` BF16 routed L3 `W2` (`B=1`, `NT=1`,
    /// `stride = 256`, 16.0 MiB L2 working set) after `shared_w2_256` initialized `y_256`.
    #[allow(clippy::too_many_arguments)]
    pub fn w2_sub256_direct(
        &self,
        gpu: &dyn GpuBackend,
        slab: &ExpertSlab,
        act_codes: DevicePtr,
        act_sf: DevicePtr,
        y_256: DevicePtr,
        rows: usize,
        top_k: usize,
        col_base: usize,
        stream: u64,
    ) -> Result<()> {
        let (data, scales) = slab.layout();
        let w2_off = (2 * (data + scales)) as u32;
        let num_bands = Self::num_bands(rows);
        for b in 0..num_bands {
            let tok_base = b * PM_BAND_M;
            let band_rows = (rows - tok_base).min(PM_BAND_M);
            let tiles_b = self.w2_tiles.offset(b * self.w2_tile_stride * 12);
            let n_tiles_b = self.meta.offset((1 + b) * 4);
            let grid_tiles = (self.experts + (band_rows * top_k) / 128 + 2)
                .min(self.w2_tile_stride) as u32;
            KernelLaunch::new(gpu, self.w2_direct_nt1)
                .grid([grid_tiles, 1, 1])
                .block([512, 1, 1])
                .shared_mem(self.w2_shared)
                .arg_ptr(act_codes)
                .arg_ptr(act_sf)
                .arg_ptr(self.row_of)
                .arg_ptr(slab.base)
                .arg_ptr(tiles_b)
                .arg_ptr(n_tiles_b)
                .arg_ptr(y_256)
                .arg_u64(slab.stride() as u64)
                .arg_u32(w2_off)
                .arg_u32(w2_off + data as u32)
                .arg_u32(col_base as u32)
                .arg_u32(0u32)
                .arg_u32(256u32)
                .arg_ptr(slab.scale_code)
                .arg_ptr(slab.scale_exc)
                .arg_u32(slab.code_mat_stride as u32)
                .arg_u32(data as u32)
                .launch(stream)?;
        }
        Ok(())
    }

    /// Scatter one contiguous `[rows, 256]` BF16 sub-stripe from L2-pinned
    /// `src256` into columns `[sub_j * 256 .. (sub_j + 1) * 256)` of `[rows, 1280]`
    /// BF16 `dst1280` using `L2::evict_first` stores so `dst1280` does not evict `src256`.
    pub fn scatter_sub256_ef(
        &self,
        gpu: &dyn GpuBackend,
        src256: DevicePtr,
        dst1280: DevicePtr,
        rows: usize,
        sub_j: usize,
        stream: u64,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let total_u4 = (rows * 32) as u32;
        KernelLaunch::new(gpu, self.scatter_sub256_ef)
            .grid([div_ceil(total_u4, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(src256)
            .arg_ptr(dst1280)
            .arg_u32(rows as u32)
            .arg_u32(sub_j as u32)
            .launch(stream)
    }

    /// Repack owned rows `[first_row .. first_row + count)` of ONE stripe from
    /// 5 contiguous `[rows, 256]` BF16 sub-stripes at `sub5` into `[rows, 1280]`
    /// BF16 at `dst_stripe` (reusing `dsv41_prefill_moe_repack20` with `grid.y = 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn repack_stripe5_owned(
        &self,
        gpu: &dyn GpuBackend,
        sub5: DevicePtr,
        dst_stripe: DevicePtr,
        rows: usize,
        first_row: usize,
        count: usize,
        stream: u64,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.repack20)
            .grid([count as u32, 1, 1])
            .block([160, 1, 1])
            .arg_ptr(sub5)
            .arg_ptr(dst_stripe)
            .arg_u32(rows as u32)
            .arg_u32(first_row as u32)
            .arg_u32(count as u32)
            .launch(stream)
    }
}
