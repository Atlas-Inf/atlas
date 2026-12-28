// SPDX-License-Identifier: AGPL-3.0-only

//! Fused chunked GDN prefill on BF16 tensor cores (`gdn_chunk_tc.cu`,
//! lever `ATLAS_GDN_CHUNK_TC=1`): one launch per GDN scan in place of the
//! FLA path's three, for the single-stream, uniform-batch and varlen scans.
//! The handle is looked up only with the lever set (and only the 27B dense
//! targets ship the module), so other boot audits are unchanged.

use spark_runtime::kernel_args::KernelLaunch;

use super::*;

/// Kernel module and entry points: the scan, the multi-stream conv1d a
/// score pass runs ahead of it, and the scan's checkpoint-capture twin.
const MODULE: &str = "gdn_chunk_tc";
const FUNC: &str = "gdn_chunk_tc_prefill";
const FUNC_CONV: &str = "gdn_chunk_tc_conv1d_varlen";
const FUNC_CAPN: &str = "gdn_chunk_tc_prefill_capn";
/// `gdn_chunk_tc::SMEM` in the kernel.
const SMEM: u32 = 99_328;
/// Value columns per CTA (`gdn_chunk_tc::DV`).
const DV: u32 = 64;

/// `[scan, conv1d, scan_capn]` when the lever is set and the target ships
/// them.
pub(super) fn load(gpu: &dyn GpuBackend) -> [KernelHandle; 3] {
    let on = std::env::var("ATLAS_GDN_CHUNK_TC").as_deref() == Ok("1");
    [FUNC, FUNC_CONV, FUNC_CAPN].map(|f| super::super::try_kernel_gated(on, gpu, MODULE, f))
}

/// One GDN scan's operands: the packed buffers, `batch` streams of
/// `seq_len` rows each (or `cu_seqlens` when varlen), and the state (a
/// contiguous base or a device table of per-stream bases).
pub(super) struct ChunkTcScan {
    pub h_state: DevicePtr,
    pub h_state_is_table: bool,
    pub batch: u32,
    pub seq_len: u32,
    pub cu_seqlens: Option<DevicePtr>,
    /// Device table of per-stream entry states read in place of `h_state`
    /// (`NULL`: start from `h_state`).
    pub h_init: DevicePtr,
}

impl Qwen3SsmLayer {
    /// Whether every GDN scan under `ctx` runs on the fused kernel: the lever
    /// and kernel are present, not an exact replay, 128-dim heads. The kernel
    /// L2-normalizes Q and K itself, so the separate pass is skipped exactly
    /// when this holds (`prefill_phase1_l2_batched`).
    pub(super) fn gdn_chunk_tc_serves(&self, ctx: &ForwardContext) -> bool {
        let c = ctx.config;
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        self.gdn_chunk_tc_k[0].0 != 0
            && !ctx.gdn_exact_replay
            && c.linear_key_head_dim == 128
            && c.linear_value_head_dim == 128
            && nk != 0
            && nv.is_multiple_of(nk)
    }

    /// Run `scan` on the fused kernel. `Ok(false)`: not eligible (lever off,
    /// kernel absent, exact replay, or not 128-dim heads); the caller keeps
    /// its own ladder.
    pub(super) fn try_gdn_chunk_tc(
        &self,
        gdn_bufs: &GdnPrefillBuffers,
        scan: ChunkTcScan,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        self.try_gdn_chunk_tc_caps(gdn_bufs, scan, &[], ctx, stream)
    }

    /// [`Self::try_gdn_chunk_tc`] that also stores each `(chunk, dst)` of
    /// `caps` -- chunk `chunk`'s FP32 entry state, laid out as the state --
    /// through the `_capn` twin (one stream, contiguous state, from
    /// [`Self::chunk_tc_caps`]). Empty `caps`: the plain kernel.
    pub(super) fn try_gdn_chunk_tc_caps(
        &self,
        gdn_bufs: &GdnPrefillBuffers,
        scan: ChunkTcScan,
        caps: &[(u32, DevicePtr)],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if !self.gdn_chunk_tc_serves(ctx) {
            return Ok(false);
        }
        let words = if caps.is_empty() {
            None
        } else {
            anyhow::ensure!(
                self.gdn_chunk_tc_k[2].0 != 0
                    && scan.batch == 1
                    && !scan.h_state_is_table
                    && scan.cu_seqlens.is_none(),
                "gdn_chunk_tc capture needs the _capn twin and one contiguous stream"
            );
            Some(
                crate::layers::qwen4exp_ckpt::capn_words(caps).ok_or_else(|| {
                    anyhow::anyhow!("gdn_chunk_tc capture: {} points", caps.len())
                })?,
            )
        };
        let kernel = self.gdn_chunk_tc_k[if words.is_some() { 2 } else { 0 }];
        let c = ctx.config;
        let (nk, kd) = (c.linear_num_key_heads, c.linear_key_head_dim);
        let (nv, vd) = (c.linear_num_value_heads, c.linear_value_head_dim);
        if ctx.stats.once("log:gdn_chunk_tc") {
            tracing::info!("GDN prefill: fused chunked tensor-core scan ACTIVE ({MODULE}::{FUNC})");
        }
        let key_dim = nk * kd;
        let conv_dim = (key_dim * 2 + nv * vd) as u32;
        let (bf16, fp32) = (2usize, 4usize);
        let launch = KernelLaunch::new(ctx.gpu, kernel)
            .grid([vd as u32 / DV, nv as u32, scan.batch])
            .block([256, 1, 1])
            .shared_mem(SMEM)
            .arg_ptr(scan.h_state)
            .arg_ptr(gdn_bufs.qkv)
            .arg_ptr(gdn_bufs.qkv.offset(key_dim * bf16))
            .arg_ptr(gdn_bufs.qkv.offset(key_dim * 2 * bf16))
            .arg_ptr(gdn_bufs.gate_beta)
            .arg_ptr(gdn_bufs.gate_beta.offset(nv * fp32))
            .arg_ptr(gdn_bufs.output)
            .arg_u32(scan.batch)
            .arg_u32(scan.seq_len)
            .arg_u32(nk as u32)
            .arg_u32(nv as u32)
            .arg_u32(conv_dim)
            .arg_u32(conv_dim)
            .arg_u32((nv * 2) as u32)
            .arg_u32(scan.h_state_is_table as u32)
            .arg_ptr(scan.cu_seqlens.unwrap_or(DevicePtr::NULL))
            .arg_u32(scan.cu_seqlens.is_some() as u32)
            .arg_ptr(scan.h_init);
        match words {
            Some(w) => {
                launch.arg_words(&w).launch(stream)?;
                crate::layers::qwen4exp_ckpt::h_captured();
            }
            None => launch.launch(stream)?,
        }
        Ok(true)
    }

    /// Single-stream `gdn_chunk_tc` entry for `trait_prefill_block.rs`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gdn_chunk_tc_single(
        &self,
        h_state: DevicePtr,
        qkv: DevicePtr,
        gate_beta: DevicePtr,
        output: DevicePtr,
        num_tokens: usize,
        midcap_idx: Option<usize>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let caps = self
            .chunk_tc_caps(ctx, midcap_idx, num_tokens)
            .ok_or_else(|| anyhow::anyhow!("gdn_chunk_tc: checkpoint not capturable"))?;
        let gdn_bufs = crate::layer::GdnPrefillBuffers {
            qkv,
            gate_beta,
            output,
            z: DevicePtr::NULL,
            z_stride: 0,
            total_len: num_tokens,
        };
        let scan = ChunkTcScan {
            h_state,
            h_state_is_table: false,
            batch: 1,
            seq_len: num_tokens as u32,
            cu_seqlens: None,
            h_init: DevicePtr::NULL,
        };
        self.try_gdn_chunk_tc_caps(&gdn_bufs, scan, &caps, ctx, stream)?;
        Ok(())
    }

    /// conv1d + SiLU for `batch` streams in one launch (score pass): stream b
    /// over rows `[cu[b], cu[b + 1])` of the projection rows from pass row
    /// `row0` into `gdn_bufs.qkv`, its window read from the conv state in the
    /// device table `inits` and written to the one in `states` (a branch reads
    /// its head's, no copy). `Ok(false)`: the kernel is not loaded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_conv1d_varlen(
        &self,
        [states, inits]: [DevicePtr; 2],
        row0: usize,
        gdn_bufs: &GdnPrefillBuffers,
        batch: u32,
        cu_seqlens: DevicePtr,
        max_len: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if self.gdn_chunk_tc_k[1].0 == 0 || !self.gdn_chunk_tc_serves(ctx) {
            return Ok(false);
        }
        let c = ctx.config;
        let conv_dim = c.linear_num_key_heads * c.linear_key_head_dim * 2
            + c.linear_num_value_heads * c.linear_value_head_dim;
        let qkvz = c.ssm_qkvz_size();
        KernelLaunch::new(ctx.gpu, self.gdn_chunk_tc_k[1])
            .grid([(conv_dim as u32).div_ceil(32), max_len.div_ceil(64), batch])
            .block([32, 8, 1])
            .arg_ptr(states)
            .arg_ptr(inits)
            .arg_ptr(ctx.buffers.ssm_deinterleaved().offset(row0 * qkvz * 2))
            .arg_ptr(self.ssm.conv1d.weight)
            .arg_ptr(DevicePtr::NULL) // no bias, as conv1d_update_prefill
            .arg_ptr(gdn_bufs.qkv)
            .arg_ptr(cu_seqlens)
            .arg_u32(conv_dim as u32)
            .arg_u32(c.linear_conv_kernel_dim as u32)
            .arg_u32(qkvz as u32)
            .arg_u32(conv_dim as u32)
            .arg_u32(batch)
            .launch(stream)?;
        Ok(true)
    }
}
