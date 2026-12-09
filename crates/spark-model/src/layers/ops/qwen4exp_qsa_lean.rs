// SPDX-License-Identifier: AGPL-3.0-only
// Ported from Enntity/atlas c3e64f7b8 (AGPL-3.0-only).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::qwen4exp_prefill::qsa_tc2r_requested;

fn flag(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// `ATLAS_QWEN4EXP_PREFILL_QSA_LEAN=1`.
pub fn qsa_lean_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("ATLAS_QWEN4EXP_PREFILL_QSA_LEAN"))
}

/// One slab of QSA selected-set attention: the arguments every arm takes.
pub struct QsaAttnSlab {
    pub q: DevicePtr,
    pub k_cache: DevicePtr,
    pub v_cache: DevicePtr,
    pub block_table: DevicePtr,
    pub lists: DevicePtr,
    pub attn_out: DevicePtr,
    pub rows: u32,
    pub first_pos: u32,
    pub topk: u32,
    pub ratio: u32,
    pub block_size: u32,
    pub nq: u32,
    pub nkv: u32,
    pub hd: u32,
    pub inv_sqrt_d: f32,
}

/// Wave 33: dense causal prefill via `qsa_prefill_attn_gqa8` (`lists = NULL`,
/// `block_table = NULL`) on `cfg!(atlas_hip)` for `hd = 256, GQA = 8` sequences
/// up to `2056 * 4 = 8224` tokens, replacing scalar `inferspark_prefill_64`.
#[allow(clippy::too_many_arguments)]
pub fn try_dense_prefill_attn_gqa8(
    gpu: &dyn GpuBackend,
    q: DevicePtr,
    k: DevicePtr,
    v: DevicePtr,
    out: DevicePtr,
    seq_len: u32,
    batch: u32,
    nq: u32,
    nkv: u32,
    hd: u32,
    inv_sqrt_d: f32,
    sliding_window: u32,
    stream: u64,
) -> Result<bool> {
    if !cfg!(atlas_hip)
        || batch != 1
        || sliding_window != 0
        || hd != 256
        || nkv == 0
        || nq != nkv * 8
        || seq_len == 0
        || seq_len.div_ceil(4) > 2056
        || std::env::var("ATLAS_QWEN4EXP_PREFILL_QSA_LEAN")
            .ok()
            .as_deref()
            == Some("0")
    {
        return Ok(false);
    }
    let kern = crate::layers::try_shipped_kernel(gpu, "qsa_attn_gqa8", "qsa_prefill_attn_gqa8");
    if kern.0 == 0 {
        return Ok(false);
    }
    KernelLaunch::new(gpu, kern)
        .grid([seq_len.div_ceil(4), nkv, 1])
        .block([256, 1, 1])
        .arg_ptr(q)
        .arg_ptr(k)
        .arg_ptr(v)
        .arg_ptr(out)
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(DevicePtr::NULL)
        .arg_u32(0)
        .arg_u32(0)
        .arg_u32(4)
        .arg_u32(0)
        .arg_u32(nq)
        .arg_u32(nkv)
        .arg_u32(hd)
        .arg_f32(inv_sqrt_d)
        .arg_u32(seq_len)
        .launch(stream)?;
    Ok(true)
}

/// Run the slab on a lean tensor-core arm when one is requested and serves
/// this geometry; `Ok(false)` leaves it to the caller's usual arms.
///
/// * One kv head (TP2: 24 q / 2 kv split by heads) under `_QSA_TC2R`:
///   `qsa_prefill_attn_tc2r` puts TWO ROWS in tc2's M tile, one per half.
/// * Two kv heads (TP1) under `_QSA_LEAN`, when tc2 is the arm in force:
///   `qsa_prefill_attn_tc2l`, tc2 with Q in registers and one K buffer.
///
/// Both compile from `qsa_attn_tc2.cu`, so every output byte equals tc2's
/// for the same heads (`scripts/dev/qwen4exp_qsa_tc2r_bench.cu`). Measured on
/// GB10 at 2048 rows / position 14000 / topk 512: 12 heads x 1 kv head, `_g`
/// 21.2 ms -> tc2r 5.85 ms (3.6x); 24 x 2, tc2 20.9 -> tc2l 12.0 ms (1.75x).
pub fn try_qsa_prefill_attn_lean(
    gpu: &dyn GpuBackend,
    s: &QsaAttnSlab,
    tc2_in_force: bool,
    stream: u64,
) -> Result<bool> {
    let shape_ok = s.hd == 256 && s.nkv != 0 && s.nq.is_multiple_of(s.nkv) && s.nq / s.nkv <= 16;
    // Transposed gqa=8 tensor-core kernel (`qsa_attn_gqa8`): flips gqa=8 into
    // N=8 for 100% m16n8k16 utilization, row-first `(rows, nkv)` grid for L2
    // residency and L1 sharing. Opt-in via `_QSA_LEAN` (same toggle as tc2l)
    // and only compiled on targets that ship `qsa_attn_gqa8` (e.g. qwen4-35b-a3b).
    let hip_gqa8_on = cfg!(atlas_hip)
        && std::env::var("ATLAS_QWEN4EXP_PREFILL_QSA_LEAN")
            .ok()
            .as_deref()
            != Some("0")
        && s.ratio == 4
        && s.topk <= 512
        && (s.first_pos + s.rows).div_ceil(4) <= 12288;
    if shape_ok
        && s.nq / s.nkv == 8
        && tc2_in_force
        && (qsa_lean_requested() || hip_gqa8_on)
        && s.rows != 0
    {
        let k = crate::layers::try_shipped_kernel(gpu, "qsa_attn_gqa8", "qsa_prefill_attn_gqa8");
        if k.0 != 0 {
            let (grid_x, block_x) = if cfg!(atlas_hip) {
                (s.rows.div_ceil(4), 256)
            } else {
                (s.rows, 64)
            };
            let mut l = KernelLaunch::new(gpu, k)
                .grid([grid_x, s.nkv, 1])
                .block([block_x, 1, 1])
                .arg_ptr(s.q)
                .arg_ptr(s.k_cache)
                .arg_ptr(s.v_cache)
                .arg_ptr(s.attn_out)
                .arg_ptr(s.block_table)
                .arg_ptr(s.lists)
                .arg_u32(s.first_pos)
                .arg_u32(s.topk)
                .arg_u32(s.ratio)
                .arg_u32(s.block_size)
                .arg_u32(s.nq)
                .arg_u32(s.nkv)
                .arg_u32(s.hd)
                .arg_f32(s.inv_sqrt_d);
            if cfg!(atlas_hip) {
                l = l.arg_u32(s.rows);
            }
            l.launch(stream)?;
            return Ok(true);
        }
    }
    let (module, entry, row_pairs) = if s.nkv == 1 && qsa_tc2r_requested() {
        ("qsa_attn_tc2r", "qsa_prefill_attn_tc2r", true)
    } else if s.nkv == 2 && tc2_in_force && qsa_lean_requested() {
        ("qsa_attn_tc2l", "qsa_prefill_attn_tc2l", false)
    } else {
        return Ok(false);
    };
    let k = crate::layers::try_kernel(gpu, module, entry);
    if !shape_ok || k.0 == 0 || s.rows == 0 {
        return Ok(false);
    }
    let ctas = if row_pairs {
        s.rows.div_ceil(2)
    } else {
        s.rows
    };
    let mut l = KernelLaunch::new(gpu, k)
        .grid([1, ctas, 1])
        .block([128, 1, 1])
        .arg_ptr(s.q)
        .arg_ptr(s.k_cache)
        .arg_ptr(s.v_cache)
        .arg_ptr(s.attn_out)
        .arg_ptr(s.block_table)
        .arg_ptr(s.lists)
        .arg_u32(s.first_pos)
        .arg_u32(s.topk)
        .arg_u32(s.ratio)
        .arg_u32(s.block_size)
        .arg_u32(s.nq)
        .arg_u32(s.nkv)
        .arg_u32(s.hd)
        .arg_f32(s.inv_sqrt_d);
    if row_pairs {
        l = l.arg_u32(s.rows);
    }
    l.launch(stream)?;
    Ok(true)
}
