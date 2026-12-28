// SPDX-License-Identifier: AGPL-3.0-only

//! Kernel handles and launch wrappers for Encoder-Only (L0..L19) Token-Owner
//! CQSP-64 attention, 528B MXFP8 window wire, and 356B local-pair compressed KV
//! (`dsv41_prefill_cqsp64.cu`).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::cache_recipe::WINDOW;

const MODULE: &str = "dsv41_prefill_cqsp64";
pub const CQ_HEADS: usize = 64;
pub const CQ_GROUPS: usize = 8;
pub const CQ_GROUP_HEADS: usize = 8;
pub const CQ_WIN_BYTES: usize = 528;
pub const CQ_FP4_KV_BYTES: usize = 288;
pub const CQ_PAIR_BYTES: usize = 356;
const CQ_SMEM_BYTES: u32 = 100_928;
const CQ_WOA_SMEM_BYTES: u32 = 50_688;
const CQ_WOA_128_SMEM_BYTES: u32 = 67_584;
const CQ_SWA_GRID: u32 = 48;

pub fn disabled_by_env() -> bool {
    std::env::var("ATLAS_DSV41_NO_CQSP64")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[derive(Clone, Copy)]
pub struct Cqsp64Kernels {
    pack_win_528: KernelHandle,
    commit_win_ring: KernelHandle,
    pack_comp_356: KernelHandle,
    unpack_comp_356: KernelHandle,
    pack_bf16_to_fp4: KernelHandle,
    attn_swa: KernelHandle,
    attn_csa2: KernelHandle,
    wo_a_grouped: KernelHandle,
    wo_a_grouped_128: Option<KernelHandle>,
}

impl Cqsp64Kernels {
    pub fn try_load(gpu: &dyn GpuBackend) -> Result<Option<Self>> {
        if disabled_by_env() || !gpu.ships_kernel(MODULE, "dsv41_cqsp64_attn_csa2") {
            return Ok(None);
        }
        Ok(Some(Self {
            pack_win_528: gpu.kernel(MODULE, "dsv41_cqsp64_pack_win_528")?,
            commit_win_ring: gpu.kernel(MODULE, "dsv41_cqsp64_commit_win_ring")?,
            pack_comp_356: gpu.kernel(MODULE, "dsv41_cqsp64_pack_comp_356")?,
            unpack_comp_356: gpu.kernel(MODULE, "dsv41_cqsp64_unpack_comp_356")?,
            pack_bf16_to_fp4: gpu.kernel(MODULE, "dsv41_cqsp64_pack_bf16_to_fp4")?,
            attn_swa: gpu.kernel(MODULE, "dsv41_cqsp64_attn_swa")?,
            attn_csa2: gpu.kernel(MODULE, "dsv41_cqsp64_attn_csa2")?,
            wo_a_grouped: gpu.kernel(MODULE, "dsv41_cqsp64_wo_a_grouped")?,
            wo_a_grouped_128: gpu
                .ships_kernel(MODULE, "dsv41_cqsp64_wo_a_grouped_128x128")
                .then(|| gpu.kernel(MODULE, "dsv41_cqsp64_wo_a_grouped_128x128"))
                .transpose()?,
        }))
    }

    pub fn pack_win_528(
        self,
        gpu: &dyn GpuBackend,
        key_bf16: DevicePtr,
        out_528: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.pack_win_528)
            .grid([div_ceil(rows as u32, 8), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(key_bf16)
            .arg_ptr(out_528)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    pub fn commit_win_ring(
        self,
        gpu: &dyn GpuBackend,
        win_528: DevicePtr,
        ring: DevicePtr,
        position: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let count = rows.min(WINDOW);
        if count == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.commit_win_ring)
            .grid([div_ceil(count as u32, 8), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(win_528)
            .arg_ptr(ring)
            .arg_u32(position as u32)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_comp_356(
        self,
        gpu: &dyn GpuBackend,
        lat_bf16: DevicePtr,
        idx_bf16: DevicePtr,
        freqs: DevicePtr,
        out_356: DevicePtr,
        pairs: usize,
        group_start: usize,
        ratio: usize,
        rope: usize,
        stream: u64,
    ) -> Result<()> {
        if pairs == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.pack_comp_356)
            .grid([div_ceil(pairs as u32, 8), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(lat_bf16)
            .arg_ptr(idx_bf16)
            .arg_ptr(freqs)
            .arg_ptr(out_356)
            .arg_u32(pairs as u32)
            .arg_u32(group_start as u32)
            .arg_u32(ratio as u32)
            .arg_u32(rope as u32)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unpack_comp_356(
        self,
        gpu: &dyn GpuBackend,
        in_356: DevicePtr,
        keys_fp4_out: DevicePtr,
        idx_data_out: DevicePtr,
        idx_scales_out: DevicePtr,
        pairs: usize,
        stream: u64,
    ) -> Result<()> {
        if pairs == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.unpack_comp_356)
            .grid([div_ceil(pairs as u32, 8), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(in_356)
            .arg_ptr(keys_fp4_out)
            .arg_ptr(idx_data_out)
            .arg_ptr(idx_scales_out)
            .arg_u32(pairs as u32)
            .launch(stream)
    }

    pub fn pack_bf16_to_fp4(
        self,
        gpu: &dyn GpuBackend,
        keys_bf16: DevicePtr,
        keys_fp4_out: DevicePtr,
        groups: usize,
        stream: u64,
    ) -> Result<()> {
        if groups == 0 {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.pack_bf16_to_fp4)
            .grid([div_ceil(groups as u32, 8), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(keys_bf16)
            .arg_ptr(keys_fp4_out)
            .arg_u32(groups as u32)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_swa(self, gpu: &dyn GpuBackend, a: &Cqsp64AttnArgs, stream: u64) -> Result<()> {
        KernelLaunch::new(gpu, self.attn_swa)
            .grid([CQ_SWA_GRID, 1, 1])
            .block([256, 1, 1])
            .shared_mem(CQ_SMEM_BYTES)
            .arg_ptr(a.q_sp)
            .arg_ptr(a.win_528)
            .arg_ptr(a.win_ring)
            .arg_ptr(a.sink)
            .arg_ptr(a.freqs)
            .arg_ptr(a.codes_out)
            .arg_u64(a.code_stride as u64)
            .arg_ptr(a.sfs_out)
            .arg_u64(a.sf_stride as u64)
            .arg_u32(a.inner_pad as u32)
            .arg_f32(a.softmax_scale)
            .arg_u32(a.m_sp as u32)
            .arg_u32(a.chunk_pos as u32)
            .arg_u32(a.own_first as u32)
            .arg_u32(a.swa_floor as u32)
            .arg_u32(a.rope as u32)
            .launch(stream)
    }

    pub fn attn_csa2(
        self,
        gpu: &dyn GpuBackend,
        a: &Cqsp64AttnArgs,
        comp_kv_fp4: DevicePtr,
        table_sp: DevicePtr,
        ratio: usize,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, self.attn_csa2)
            .grid([div_ceil(a.m_sp as u32, 4), 1, 1])
            .block([256, 1, 1])
            .shared_mem(CQ_SMEM_BYTES)
            .arg_ptr(a.q_sp)
            .arg_ptr(a.win_528)
            .arg_ptr(a.win_ring)
            .arg_ptr(comp_kv_fp4)
            .arg_ptr(table_sp)
            .arg_ptr(a.sink)
            .arg_ptr(a.freqs)
            .arg_ptr(a.codes_out)
            .arg_u64(a.code_stride as u64)
            .arg_ptr(a.sfs_out)
            .arg_u64(a.sf_stride as u64)
            .arg_u32(a.inner_pad as u32)
            .arg_f32(a.softmax_scale)
            .arg_u32(a.m_sp as u32)
            .arg_u32(a.chunk_pos as u32)
            .arg_u32(a.own_first as u32)
            .arg_u32(a.swa_floor as u32)
            .arg_u32(ratio as u32)
            .arg_u32(a.rope as u32)
            .launch(stream)
    }

    /// Grouped 8-group `wo_a` (`[q_rows, 4096] x [o_rank, 4096]^T -> [q_rows, 8 * o_rank]`
    /// MXFP8 + cuBLASLt-swizzled scales directly into `out_q`/`out_sf`).
    /// Uses the 512-thread 128x128x128 kernel for wide `o_rank` (e.g. 1024) and
    /// `q_rows >= 256`, and falls back to the 256-thread 64x128x128 kernel otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped(
        self,
        gpu: &dyn GpuBackend,
        a_codes_base: DevicePtr,
        a_sfs_base: DevicePtr,
        w_data_base: DevicePtr,
        w_sfs_base: DevicePtr,
        out_q: DevicePtr,
        out_sf: DevicePtr,
        q_local: usize,
        q_rows: usize,
        code_stride: usize,
        sf_stride: usize,
        o_rank: usize,
        stream: u64,
    ) -> Result<()> {
        self.wo_a_grouped_n(
            gpu,
            a_codes_base,
            a_sfs_base,
            w_data_base,
            w_sfs_base,
            out_q,
            out_sf,
            q_local,
            q_rows,
            code_stride,
            sf_stride,
            o_rank,
            CQ_GROUPS,
            stream,
        )
    }

    /// Like [`Self::wo_a_grouped`] for any number of contiguous `o_groups` (`2`, `3`, or `8`),
    /// writing `[q_rows, groups * o_rank]` MXFP8 + cuBLASLt-swizzled scales directly into
    /// `(out_q, out_sf)` with zero intermediate BF16 round-trip.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_n(
        self,
        gpu: &dyn GpuBackend,
        a_codes_base: DevicePtr,
        a_sfs_base: DevicePtr,
        w_data_base: DevicePtr,
        w_sfs_base: DevicePtr,
        out_q: DevicePtr,
        out_sf: DevicePtr,
        q_local: usize,
        q_rows: usize,
        code_stride: usize,
        sf_stride: usize,
        o_rank: usize,
        groups: usize,
        stream: u64,
    ) -> Result<()> {
        debug_assert!(o_rank > 0 && o_rank.is_multiple_of(128) && groups > 0);
        if let Some(k128) = self.wo_a_grouped_128
            && (o_rank >= 512 || q_rows >= 256)
        {
            return KernelLaunch::new(gpu, k128)
                .grid([
                    (o_rank / 128) as u32,
                    div_ceil(q_rows as u32, 128),
                    groups as u32,
                ])
                .block([512, 1, 1])
                .shared_mem(CQ_WOA_128_SMEM_BYTES)
                .arg_ptr(a_codes_base)
                .arg_ptr(a_sfs_base)
                .arg_ptr(w_data_base)
                .arg_ptr(w_sfs_base)
                .arg_ptr(out_q)
                .arg_ptr(out_sf)
                .arg_u32(q_local as u32)
                .arg_u32(q_rows as u32)
                .arg_u64(code_stride as u64)
                .arg_u64(sf_stride as u64)
                .arg_u32(o_rank as u32)
                .launch(stream);
        }
        KernelLaunch::new(gpu, self.wo_a_grouped)
            .grid([(o_rank / 128) as u32, div_ceil(q_rows as u32, 128) * 2, groups as u32])
            .block([256, 1, 1])
            .shared_mem(CQ_WOA_SMEM_BYTES)
            .arg_ptr(a_codes_base)
            .arg_ptr(a_sfs_base)
            .arg_ptr(w_data_base)
            .arg_ptr(w_sfs_base)
            .arg_ptr(out_q)
            .arg_ptr(out_sf)
            .arg_u32(q_local as u32)
            .arg_u32(q_rows as u32)
            .arg_u64(code_stride as u64)
            .arg_u64(sf_stride as u64)
            .arg_u32(o_rank as u32)
            .launch(stream)
    }
}

/// Shared launch arguments for `attn_swa` and `attn_csa2`.
pub struct Cqsp64AttnArgs {
    pub q_sp: DevicePtr,
    pub win_528: DevicePtr,
    pub win_ring: DevicePtr,
    pub sink: DevicePtr,
    pub freqs: DevicePtr,
    pub codes_out: DevicePtr,
    pub code_stride: usize,
    pub sfs_out: DevicePtr,
    pub sf_stride: usize,
    pub inner_pad: usize,
    pub softmax_scale: f32,
    pub m_sp: usize,
    pub chunk_pos: usize,
    pub own_first: usize,
    pub swa_floor: usize,
    pub rope: usize,
}
