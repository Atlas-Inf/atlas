// SPDX-License-Identifier: AGPL-3.0-only

//! Auto-extracted from `ops.rs` during refactor wave 4a.

#![allow(unused_imports)]

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use crate::layers::moe;
use crate::weight_map::{DenseWeight, Fp8DenseWeight, Fp8Weight, QuantizedWeight};

use super::*;

/// Fused SiLU activation: output = SiLU(gate) * up.
///
/// Kernel: `silu_mul_separate(gate, up, output, n)`
/// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
pub fn silu_mul(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    gate: DevicePtr,
    up: DevicePtr,
    output: DevicePtr,
    num_elements: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(gate)
        .arg_ptr(up)
        .arg_ptr(output)
        .arg_u32(num_elements)
        .launch(stream)
}

/// [`silu_mul`] through the GLM `moe_silu_mul_touch` twin: the same bytes,
/// and during its PDL wait it asks `touch` (`rows` rows of `row_bytes`, and
/// an f32 `[rows]` vector) into L2 for a launch that follows it.
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_touch(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    gate: DevicePtr,
    up: DevicePtr,
    output: DevicePtr,
    num_elements: u32,
    touch: (DevicePtr, DevicePtr, u32, u32),
    stream: u64,
) -> Result<()> {
    let (rows_ptr, vector, rows, row_bytes) = touch;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(gate)
        .arg_ptr(up)
        .arg_ptr(output)
        .arg_u32(num_elements)
        .arg_ptr(rows_ptr)
        .arg_ptr(vector)
        .arg_u32(rows)
        .arg_u32(row_bytes)
        .launch(stream)
}

/// SiLU·mul over a `[num_tokens, inter*2]` gate‖up layout — the first `inter`
/// columns of each row are the gate, the next `inter` the up.
///
/// Kernel: `fused_silu_mul` (`dense_gemm_bf16.cu`), module `gemm`.
pub fn fused_silu_mul(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    gate_up: DevicePtr,
    output: DevicePtr,
    num_tokens: u32,
    inter_size: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_tokens * inter_size / 2, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(gate_up)
        .arg_ptr(output)
        .arg_u32(num_tokens)
        .arg_u32(inter_size)
        .launch(stream)
}

/// Fused SiLU·mul + per-token-group(128) FP8-E4M3 quantization — replaces the
/// `silu_mul` → `per_token_group_quant_fp8` pair on the W8A8 prefill down-path
/// without materializing the BF16 intermediate. Bit-identical to the pair
/// (product rounds through BF16 before the group max; same reduction order,
/// scale floor, and SATFINITE encode).
///
/// `out_bf16` is nullable (`DevicePtr::NULL`): pass the post-SiLU BF16 buffer
/// only when a downstream consumer needs it (expert down_proj LoRA fold).
///
/// Kernel: `silu_mul_quant_fp8(gate, up, out_fp8, a_scale, out_bf16, M, K)`
/// Grid: (M, 1, 1)  Block: (128, 1, 1). Caller must ensure `k % 128 == 0`
/// and `k / 128 <= 16` (SILU_QUANT_MAX_GROUPS) — fall back to the unfused
/// pair otherwise.
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_quant_fp8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    gate: DevicePtr,
    up: DevicePtr,
    out_fp8: DevicePtr,
    a_scale: DevicePtr,
    out_bf16: DevicePtr,
    m: u32,
    k: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([m, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(gate)
        .arg_ptr(up)
        .arg_ptr(out_fp8)
        .arg_ptr(a_scale)
        .arg_ptr(out_bf16)
        .arg_u32(m)
        .arg_u32(k)
        .launch(stream)
}

/// Fused model-specific SiLU·mul + standard token-major NVFP4 quantization.
/// The product rounds through BF16, so output is numerically identical to the
/// separate `silu_mul` -> `quantize_bf16_to_nvfp4(scale2=1)` route.
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_quant_nvfp4(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    gate: DevicePtr,
    up: DevicePtr,
    packed_out: DevicePtr,
    scale_out: DevicePtr,
    out_bf16: DevicePtr,
    m: u32,
    k: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([m, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(gate)
        .arg_ptr(up)
        .arg_ptr(packed_out)
        .arg_ptr(scale_out)
        .arg_ptr(out_bf16)
        .arg_u32(m)
        .arg_u32(k)
        .launch(stream)
}

/// [`silu_mul_quant_nvfp4`] over `m` rows sorted by expert (`expert_offsets`,
/// `num_experts + 1` starts), each row under its expert's activation global
/// scale `a2_gscale[e]` (`silu_mul_quant_nvfp4_by_expert`).
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_quant_nvfp4_by_expert(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    [gate, up]: [DevicePtr; 2],
    [packed_out, scale_out, out_bf16]: [DevicePtr; 3],
    [m, k]: [u32; 2],
    [expert_offsets, a2_gscale]: [DevicePtr; 2],
    num_experts: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([m, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(gate)
        .arg_ptr(up)
        .arg_ptr(packed_out)
        .arg_ptr(scale_out)
        .arg_ptr(out_bf16)
        .arg_u32(m)
        .arg_u32(k)
        .arg_ptr(expert_offsets)
        .arg_ptr(a2_gscale)
        .arg_u32(num_experts)
        .launch(stream)
}

/// L2 normalization (in-place): `data[i] = data[i] / sqrt(sum(data^2) + eps)`.
///
/// Applied per head: data is [num_heads, head_dim], each head normalized independently.
/// Required for Gated Delta Net Q/K normalization (use_qk_l2norm_in_kernel=True).
///
/// Kernel: `l2_norm_bf16(data, head_dim, eps)`
/// Grid: (num_heads, 1, 1)  Block: (min(head_dim, 1024), 1, 1)
pub fn l2_norm(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    data: DevicePtr,
    num_heads: u32,
    head_dim: u32,
    eps: f32,
    num_tokens: u32,
    stride: u32,
    stream: u64,
) -> Result<()> {
    let (grid, block) = if cfg!(atlas_hip)
        && head_dim == 128
        && num_heads.is_multiple_of(8)
        && stride.is_multiple_of(4)
    {
        ([num_heads / 8, num_tokens, 1], [256, 1, 1])
    } else {
        ([num_heads, num_tokens, 1], [head_dim.min(1024), 1, 1])
    };
    KernelLaunch::new(gpu, kernel)
        .grid(grid)
        .block(block)
        .arg_ptr(data)
        .arg_u32(head_dim)
        .arg_f32(eps)
        .arg_u32(stride)
        .launch(stream)
}

/// Element-wise sigmoid gate: `output[i] = input[i] * sigmoid(gate[i])`.
///
/// Used for gated attention in Qwen3: attn_output = attn_output * sigmoid(q_gate).
///
/// Kernel: `sigmoid_gate_mul(input, gate, output, n)`
/// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
pub fn sigmoid_gate_mul(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input: DevicePtr,
    gate: DevicePtr,
    output: DevicePtr,
    num_elements: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(input)
        .arg_ptr(gate)
        .arg_ptr(output)
        .arg_u32(num_elements)
        .launch(stream)
}

/// Per-head sigmoid gate multiply with broadcast over head_dim.
///
/// Step 3.7 attention gate: `g_proj` produces one BF16 scalar per head.
/// This kernel applies `output[t,h,d] = input[t,h,d] * sigmoid(gate[t,h])`
/// where the sigmoid gate is broadcast across all `hd` dimensions of each head.
///
/// Kernel: `sigmoid_gate_mul_head_broadcast(input, gate, output, nq, hd, total)`
/// Grid: (ceil(total/256), 1, 1)  Block: (256, 1, 1)
pub fn sigmoid_gate_mul_head_broadcast(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input: DevicePtr,
    gate: DevicePtr,
    output: DevicePtr,
    nq: u32,
    hd: u32,
    num_tokens: u32,
    stream: u64,
) -> Result<()> {
    let total = num_tokens * nq * hd;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(total, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(input)
        .arg_ptr(gate)
        .arg_ptr(output)
        .arg_u32(nq)
        .arg_u32(hd)
        .arg_u32(total)
        .launch(stream)
}

/// Per-head softplus gate multiply with broadcast over `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn softplus_gate_mul_head_broadcast(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input: DevicePtr,
    gate: DevicePtr,
    output: DevicePtr,
    nq: u32,
    hd: u32,
    num_tokens: u32,
    stream: u64,
) -> Result<()> {
    let total = num_tokens * nq * hd;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(total, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(input)
        .arg_ptr(gate)
        .arg_ptr(output)
        .arg_u32(nq)
        .arg_u32(hd)
        .arg_u32(total)
        .launch(stream)
}

/// BF16 residual add: `residual[i] += src[i]` (in-place).
///
/// Kernel: `bf16_residual_add(residual, src, n)`
/// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
pub fn residual_add(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    residual: DevicePtr,
    src: DevicePtr,
    num_elements: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(residual)
        .arg_ptr(src)
        .arg_u32(num_elements)
        .launch(stream)
}

/// Add one normalized FC row to each sequence's anchor query row.
#[allow(clippy::too_many_arguments)]
pub fn dflash_batch_anchor_add(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    query_rows: DevicePtr,
    projected: DevicePtr,
    batch: u32,
    gamma: u32,
    hidden: u32,
    stream: u64,
) -> Result<()> {
    let total = batch
        .checked_mul(hidden)
        .ok_or_else(|| anyhow::anyhow!("DFlash batch anchor add size overflow"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(total, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(query_rows)
        .arg_ptr(projected)
        .arg_u32(batch)
        .arg_u32(gamma)
        .arg_u32(hidden)
        .launch(stream)
}

/// Add contiguous `[B,V]` Markov bias to one depth of `[B,gamma,V]`.
#[allow(clippy::too_many_arguments)]
pub fn dflash_batch_add_depth_bias(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    logits: DevicePtr,
    bias: DevicePtr,
    batch: u32,
    gamma: u32,
    vocab: u32,
    depth: u32,
    stream: u64,
) -> Result<()> {
    let total = batch
        .checked_mul(vocab)
        .ok_or_else(|| anyhow::anyhow!("DFlash batch bias size overflow"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(total, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(bias)
        .arg_u32(batch)
        .arg_u32(gamma)
        .arg_u32(vocab)
        .arg_u32(depth)
        .launch(stream)
}

/// Scatter contiguous sampled IDs into one depth of `[B,gamma]`.
pub fn dflash_batch_store_depth_tokens(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    tokens: DevicePtr,
    sampled: DevicePtr,
    batch: u32,
    gamma: u32,
    depth: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(batch, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(tokens)
        .arg_ptr(sampled)
        .arg_u32(batch)
        .arg_u32(gamma)
        .arg_u32(depth)
        .launch(stream)
}

/// BF16 scaled accumulate: `output[i] += scale * src[i]`.
///
/// Kernel: `bf16_scaled_add(output, src, scale, n)`
/// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
pub fn scaled_add(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    output: DevicePtr,
    src: DevicePtr,
    scale: f32,
    num_elements: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(output)
        .arg_ptr(src)
        .arg_f32(scale)
        .arg_u32(num_elements)
        .launch(stream)
}

/// Sigmoid-gated blend: output = output + sigmoid_gate * src.
///
/// Kernel: `bf16_sigmoid_blend(output, src, sigmoid_gate, n)`
/// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
pub fn sigmoid_blend(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    output: DevicePtr,
    src: DevicePtr,
    sigmoid_gate: f32,
    num_elements: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(output)
        .arg_ptr(src)
        .arg_f32(sigmoid_gate)
        .arg_u32(num_elements)
        .launch(stream)
}

/// In-place ReLU²: `x[i] = relu(x[i])^2`. Nemotron-H / Lightning MoE.
pub fn relu_squared_inplace(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    data: DevicePtr,
    num_elements: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_elements, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(data)
        .arg_u32(num_elements)
        .launch(stream)
}

// ── SSM Preprocessing ─────────────────────────────────────────────
