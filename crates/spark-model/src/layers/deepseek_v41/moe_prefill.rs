// SPDX-License-Identifier: AGPL-3.0-only

//! Fast GPU-planned, banded L2-resident prefill MoE (`dsv41_prefill_moe.cu`).
//!
//! Replaces CPU `Plan::new` / `Runs::new` (D2H/H2D sync) and the 504 MiB
//! `pair_out` intermediate buffer on L3-tiled routed experts with:
//!   1. 100% GPU multi-band expert plan (`hist` + `prefix` + `scatter`).
//!   2. 96x192x128 L3 `W1W3` + fused SwiGLU -> MXFP8 (`dsv41_mxg_w1w3_96x192`).
//!   3. 128x256x128 L2-banded `W2` (`dsv41_mxg_w2_banded`) over a 10.67 MiB
//!      persisting L2 FP32 accumulator band with slot-ticketed 0-ULP summing.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::l3;
use super::parts::{Held, PARTS};
use super::shape::Shape;
use super::weights::{ExpertSlab, Slice};

/// Tokens per L2-resident FP32 band (`PM_BAND_M` in `dsv41_prefill_moe.cu`).
/// `10928 * 256 * 4 = 10.67 MiB` (fits inside GB10's 13 MiB L2 persist cap);
/// 3 exact bands cover `32784` tokens and `PM_MAX_BANDS = 4` covers `43712`.
pub const PM_BAND_M: usize = 10_928;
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
    w2_banded: KernelHandle,
    w2_fused: KernelHandle,
    repack3: KernelHandle,
    repack3_tail: KernelHandle,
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
        let (w2_banded_name, w2_fused_name, w2_shared) = match part_rows {
            576 => ("dsv41_mxg_w2_banded", "dsv41_mxg_w2_fused", W2_SHARED_K576),
            768 => (
                "dsv41_mxg_w2_banded_k768",
                "dsv41_mxg_w2_fused_k768",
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
            || !gpu.ships_kernel(MODULE, w2_banded_name)
            || !gpu.ships_kernel(MODULE, w2_fused_name)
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
        let out_fp32_band = gpu.alloc(band_cap_rows * 256 * 4)?;
        let ticket_band = gpu.alloc(band_cap_rows * 4)?;

        // `counts` and `ticket_band` are self-resetting after every pass; zero once at init.
        let init_s = gpu.default_stream();
        gpu.memset_zero_async(counts, PM_MAX_BANDS * s.experts * 4, init_s)?;
        gpu.memset_zero_async(ticket_band, band_cap_rows * 4, init_s)?;
        gpu.synchronize(init_s)?;

        Ok(Some(Self {
            hist: gpu.kernel(MODULE, "dsv41_prefill_moe_hist")?,
            prefix: gpu.kernel(MODULE, "dsv41_prefill_moe_prefix")?,
            scatter: gpu.kernel(MODULE, "dsv41_prefill_moe_scatter")?,
            w1w3: gpu.kernel(MODULE, "dsv41_mxg_w1w3_96x192")?,
            w2_banded: gpu.kernel(MODULE, w2_banded_name)?,
            w2_fused: gpu.kernel(MODULE, w2_fused_name)?,
            repack3: gpu.kernel(MODULE, "dsv41_prefill_moe_repack3")?,
            repack3_tail: gpu.kernel(MODULE, "dsv41_prefill_moe_repack3_tail")?,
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
        KernelLaunch::new(gpu, self.w1w3)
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

    /// Launch 2-band fused `shared_w2` + routed L3 `W2` for `nt_count` 256-col
    /// tiles starting at `col_base` into `[rows, part_n]` BF16 at `y_out`.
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
        ctr_slot: usize,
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
            let work_ctr = self.meta.offset((8 + ctr_slot * PM_MAX_BANDS + b) * 4);
            KernelLaunch::new(gpu, self.w2_fused)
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
                .arg_ptr(sh_act_codes)
                .arg_ptr(sh_act_sf)
                .arg_ptr(sh_w2.data)
                .arg_ptr(sh_w2.scales)
                .arg_ptr(self.out_fp32_band)
                .arg_ptr(self.ticket_band)
                .arg_ptr(y_out)
                .arg_u64(slab.stride() as u64)
                .arg_u32(w2_off)
                .arg_u32(w2_off + data as u32)
                .arg_u32(col_base as u32)
                .arg_u32(nt_count as u32)
                .arg_u32(tok_base as u32)
                .arg_u32(band_rows as u32)
                .arg_u32(part_n as u32)
                .arg_u32(top_k as u32)
                .arg_ptr(slab.scale_code)
                .arg_ptr(slab.scale_exc)
                .arg_u32(slab.code_mat_stride as u32)
                .arg_u32(data as u32)
                .launch(stream)?;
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
}
