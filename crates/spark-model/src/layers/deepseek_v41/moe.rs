// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 MoE in its plain form (`dsv41_moe.cu`): the rounding points
//! of the reference, one launch per step. The tensor-core paths are held to
//! what this computes.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::weights::{ExpertSlab, Slice};

const THREADS: u32 = 256;
const SCORED_BY_A_BLOCK: u32 = 4;
const SCORED_ROWS: u32 = 3;
const MAX_K: usize = 5120;

#[derive(Clone, Copy)]
pub struct MoeKernels {
    /// The plain routing, one launch.
    pub route: KernelHandle,
    /// The same in two launches, a block per (expert, token).
    pub scores: KernelHandle,
    pub scores_tc: KernelHandle,
    pub scores_vec_bf16: KernelHandle,
    pub tile_bf16_8x64: KernelHandle,
    pub scores_tc_tiled: KernelHandle,
    pub pick: KernelHandle,
    pub soften_pick_warp: KernelHandle,
    /// A batch's scores from its logits.
    pub soften: KernelHandle,
    /// Every expert of a token in three launches (`dsv41_expert.cu`).
    pub expert_in: KernelHandle,
    pub expert_act: KernelHandle,
    pub expert_out: KernelHandle,
    pub expert_out_short: KernelHandle,
    /// The same for a batch of rows, grouped by expert (`moe_grouped.rs`).
    pub experts_plan: KernelHandle,
    pub experts_in: KernelHandle,
    pub experts_in_m8: KernelHandle,
    pub experts_act: KernelHandle,
    pub experts_act_codes: KernelHandle,
    pub experts_out: KernelHandle,
    pub experts_out_f32: KernelHandle,
    pub experts_out_f32_short: KernelHandle,
    pub experts_out_f32_short_m32: KernelHandle,
    /// The plain projection, one thread per row.
    pub fp4_gemv: KernelHandle,
    /// The same on tensor cores, for up to 8 rows (`dsv41_fp4_tc.cu`).
    pub fp4_gemv_tc: KernelHandle,
    /// `ATLAS_DSV41_PLAIN_FP4=1` (debug): project with the plain kernel.
    pub plain_fp4: bool,
    pub swiglu: KernelHandle,
    pub accumulate: KernelHandle,
    pub round_bf16: KernelHandle,
}

impl MoeKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let kernel = |name: &str| gpu.kernel("dsv41_moe", name);
        Ok(Self {
            route: kernel("dsv41_moe_route")?,
            scores: kernel("dsv41_moe_scores")?,
            scores_tc: kernel("dsv41_moe_scores_tc")?,
            scores_vec_bf16: kernel("dsv41_moe_scores_vec_bf16")?,
            tile_bf16_8x64: kernel("dsv41_tile_bf16_8x64")?,
            scores_tc_tiled: kernel("dsv41_moe_scores_tc_tiled")?,
            pick: kernel("dsv41_moe_pick")?,
            soften_pick_warp: kernel("dsv41_moe_soften_pick_warp")?,
            soften: kernel("dsv41_moe_soften")?,
            expert_in: gpu.kernel("dsv41_expert", "dsv41_expert_in")?,
            expert_act: gpu.kernel("dsv41_expert", "dsv41_expert_act")?,
            expert_out: gpu.kernel("dsv41_expert", "dsv41_expert_out")?,
            expert_out_short: gpu.kernel("dsv41_expert", "dsv41_expert_out_short")?,
            experts_plan: gpu.kernel("dsv41_expert", "dsv41_experts_plan")?,
            experts_in: gpu.kernel("dsv41_expert", "dsv41_experts_in")?,
            experts_in_m8: gpu.kernel("dsv41_expert", "dsv41_experts_in_m8")?,
            experts_act: gpu.kernel("dsv41_expert", "dsv41_experts_act")?,
            experts_act_codes: gpu.kernel("dsv41_expert", "dsv41_experts_act_codes")?,
            experts_out: gpu.kernel("dsv41_expert", "dsv41_experts_out")?,
            experts_out_f32: gpu.kernel("dsv41_expert", "dsv41_experts_out_f32")?,
            experts_out_f32_short: gpu.kernel("dsv41_expert", "dsv41_experts_out_f32_short")?,
            experts_out_f32_short_m32: gpu
                .kernel("dsv41_expert", "dsv41_experts_out_f32_short_m32")?,
            fp4_gemv: kernel("dsv41_fp4_gemv")?,
            fp4_gemv_tc: gpu.kernel("dsv41_tc", "dsv41_fp4_gemv_tc8")?,
            plain_fp4: std::env::var("ATLAS_DSV41_PLAIN_FP4").is_ok_and(|v| v == "1"),
            swiglu: kernel("dsv41_swiglu")?,
            accumulate: kernel("dsv41_accumulate")?,
            round_bf16: kernel("dsv41_round_bf16")?,
        })
    }
}

/// Route `tokens` rows of `x` (`[tokens, hidden]` BF16, not quantized):
/// `chosen` (`[tokens, top_k]` u32, in order of selection) and their
/// `weights` (`[tokens, top_k]` FP32). `gate` is `[experts, hidden]` BF16 and
/// `bias` `[experts]` FP32.
#[allow(clippy::too_many_arguments)]
pub fn route(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    gate: DevicePtr,
    bias: DevicePtr,
    chosen: DevicePtr,
    weights: DevicePtr,
    tokens: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    route_scale: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        hidden <= MAX_K && experts <= 512 && top_k <= 8,
        "dsv41_moe_route: hidden {hidden}, {experts} experts, top {top_k}"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([tokens as u32, 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(x)
        .arg_ptr(gate)
        .arg_ptr(bias)
        .arg_ptr(chosen)
        .arg_ptr(weights)
        .arg_u32(hidden as u32)
        .arg_u32(experts as u32)
        .arg_u32(top_k as u32)
        .arg_f32(route_scale)
        .launch(stream)
}

/// Router gate weight: row-major BF16 `[experts, hidden]` plus optional 8×64 L2 tile.
#[derive(Clone, Copy)]
pub struct GateWeight {
    pub row_major: DevicePtr,
    pub l2: Option<DevicePtr>,
}
impl From<DevicePtr> for GateWeight {
    fn from(row_major: DevicePtr) -> Self {
        Self {
            row_major,
            l2: None,
        }
    }
}

/// [`route`] as the block runs it (`by_expert` sorts chosen ascending; `batch` uses GEMM).
#[allow(clippy::too_many_arguments)]
pub fn route_fast(
    gpu: &dyn GpuBackend,
    kernels: &MoeKernels,
    x: DevicePtr,
    gate: impl Into<GateWeight>,
    bias: DevicePtr,
    bias_vl: DevicePtr,
    token_ids: DevicePtr,
    image_token_id: u32,
    scores: DevicePtr,
    chosen: DevicePtr,
    weights: DevicePtr,
    tokens: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    route_scale: f32,
    by_expert: bool,
    batch: bool,
    stream: u64,
) -> Result<()> {
    let gate = gate.into();
    ensure!(
        experts <= 512 && top_k <= 8,
        "dsv41_moe_pick: {experts} experts, top {top_k}"
    );
    match batch {
        // The logits as one GEMM, in FP32, then fused barrier-free warp soften+pick.
        true => {
            let (m, n, k) = (tokens as u32, experts as u32, hidden as u32);
            crate::layers::ops::bf16_gemm_f32out(x, gate.row_major.0, scores, m, n, k, stream)?;
            return KernelLaunch::new(gpu, kernels.soften_pick_warp)
                .grid([div_ceil(tokens as u32, 8), 1, 1])
                .block([THREADS, 1, 1])
                .arg_ptr(scores)
                .arg_ptr(bias)
                .arg_ptr(bias_vl)
                .arg_ptr(token_ids)
                .arg_u32(image_token_id)
                .arg_ptr(chosen)
                .arg_ptr(weights)
                .arg_u32(tokens as u32)
                .arg_u32(experts as u32)
                .arg_u32(top_k as u32)
                .arg_f32(route_scale)
                .arg_u32(u32::from(by_expert))
                .launch(stream);
        }
        false
            if (1..=64).contains(&tokens)
                && experts.is_multiple_of(8)
                && hidden.is_multiple_of(64)
                && (tokens <= 16 || gate.l2.is_some()) =>
        {
            let (kern, weight, blk, grid_y) = match gate.l2 {
                Some(l2) => (kernels.scores_tc_tiled, l2, 256u32, div_ceil(tokens as u32, 16)),
                None => (kernels.scores_tc, gate.row_major, THREADS, 1u32),
            };
            KernelLaunch::new(gpu, kern)
                .grid([(experts / 8) as u32, grid_y, 1])
                .block([blk, 1, 1])
                .arg_ptr(x)
                .arg_ptr(weight)
                .arg_ptr(scores)
                .arg_u32(hidden as u32)
                .arg_u32(experts as u32)
                .arg_u32(tokens as u32)
                .launch(stream)?
        }
        false => KernelLaunch::new(gpu, kernels.scores)
            .grid([
                div_ceil(experts as u32, SCORED_BY_A_BLOCK),
                div_ceil(tokens as u32, SCORED_ROWS),
                1,
            ])
            .block([THREADS, 1, 1])
            .arg_ptr(x)
            .arg_ptr(gate.row_major)
            .arg_ptr(scores)
            .arg_u32(hidden as u32)
            .arg_u32(experts as u32)
            .arg_u32(tokens as u32)
            .launch(stream)?,
    }
    KernelLaunch::new(gpu, kernels.pick)
        .grid([tokens as u32, 1, 1])
        .block([512, 1, 1])
        .arg_ptr(scores)
        .arg_ptr(bias)
        .arg_ptr(bias_vl)
        .arg_ptr(token_ids)
        .arg_u32(image_token_id)
        .arg_ptr(chosen)
        .arg_ptr(weights)
        .arg_u32(experts as u32)
        .arg_u32(top_k as u32)
        .arg_f32(route_scale)
        .arg_u32(u32::from(by_expert))
        .launch(stream)
}

/// One routed-expert projection of one vector: `out` (`[n]` BF16) = `w4`
/// (`[n, k]` FP4, two values a byte) times `x` (`[k]` BF16), under the E8M0
/// `scales` (`[n, k / 32]`).
#[allow(clippy::too_many_arguments)]
pub fn fp4_gemv(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w4: DevicePtr,
    scales: DevicePtr,
    out: DevicePtr,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    ensure!(k <= MAX_K && k.is_multiple_of(32), "dsv41_fp4_gemv: k {k}");
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(n as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(x)
        .arg_ptr(w4)
        .arg_ptr(scales)
        .arg_ptr(out)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(stream)
}

/// [`fp4_gemv`] on tensor cores: the same weights, unrounded, and the same
/// FP32 accumulation in another order.
#[allow(clippy::too_many_arguments)]
pub fn fp4_gemv_tc(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w4: DevicePtr,
    scales: DevicePtr,
    out: DevicePtr,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    ensure!(k.is_multiple_of(32), "dsv41_fp4_gemv_tc: k {k}");
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(n as u32, 16), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(w4)
        .arg_ptr(scales)
        .arg_ptr(out)
        .arg_u32(1)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .arg_u32(n as u32)
        .launch(stream)
}

/// One routed-expert projection, as the block runs it.
#[allow(clippy::too_many_arguments)]
pub fn fp4_project(
    gpu: &dyn GpuBackend,
    kernels: &MoeKernels,
    x: DevicePtr,
    w4: DevicePtr,
    scales: DevicePtr,
    out: DevicePtr,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    match kernels.plain_fp4 {
        true => fp4_gemv(gpu, kernels.fp4_gemv, x, w4, scales, out, n, k, stream),
        false => fp4_gemv_tc(gpu, kernels.fp4_gemv_tc, x, w4, scales, out, n, k, stream),
    }
}

fn elementwise(gpu: &dyn GpuBackend, kernel: KernelHandle, n: usize) -> KernelLaunch<'_> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(n as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
}

/// `h` = BF16(`weight` * silu(min(`gate`, `limit`)) * clamp(`up`, +-`limit`)).
#[allow(clippy::too_many_arguments)]
pub fn swiglu(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    gate: DevicePtr,
    up: DevicePtr,
    h: DevicePtr,
    n: usize,
    weight: f32,
    limit: f32,
    stream: u64,
) -> Result<()> {
    elementwise(gpu, kernel, n)
        .arg_ptr(gate)
        .arg_ptr(up)
        .arg_ptr(h)
        .arg_u32(n as u32)
        .arg_f32(weight)
        .arg_f32(limit)
        .launch(stream)
}

/// `acc` (`[n]` FP32) += `x` (`[n]` BF16).
pub fn accumulate(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    acc: DevicePtr,
    x: DevicePtr,
    n: usize,
    stream: u64,
) -> Result<()> {
    elementwise(gpu, kernel, n)
        .arg_ptr(acc)
        .arg_ptr(x)
        .arg_u32(n as u32)
        .launch(stream)
}

/// `out` (`[n]` BF16) = `acc` (`[n]` FP32), rounded.
pub fn round_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    acc: DevicePtr,
    out: DevicePtr,
    n: usize,
    stream: u64,
) -> Result<()> {
    elementwise(gpu, kernel, n)
        .arg_ptr(acc)
        .arg_ptr(out)
        .arg_u32(n as u32)
        .launch(stream)
}

/// One part of every expert a token runs: the layer's slab of routed
/// experts, and the part's rows of the shared expert's w1, w3 and w2.
#[derive(Clone, Copy)]
pub struct ExpertPart {
    pub slab: ExpertSlab,
    pub shared: [Slice; 3],
}

impl ExpertPart {
    fn layout<'a>(&self, launch: KernelLaunch<'a>) -> KernelLaunch<'a> {
        let (data, scales) = self.slab.layout();
        launch
            .arg_u64(self.slab.stride() as u64)
            .arg_u32(data as u32)
            .arg_u32(scales as u32)
    }
}

/// One part of the way into every expert of one token, in two launches
/// (`dsv41_expert.cu`): `inner` (`[top_k + 1, rows]` BF16) = the part's
/// `rows` of each chosen expert's hidden activation in FP8, in the order of
/// `chosen` (`[top_k]` u32, with `weights` `[top_k]` FP32, as [`route_fast`]
/// leaves them by expert), then of the shared expert's. `x` is the token's
/// input in FP8, and `gate_up` scratch of `[top_k + 1, 2, rows]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn experts_in(
    gpu: &dyn GpuBackend,
    kernels: &MoeKernels,
    part: &ExpertPart,
    x: DevicePtr,
    chosen: DevicePtr,
    weights: DevicePtr,
    gate_up: DevicePtr,
    inner: DevicePtr,
    top_k: usize,
    rows: usize,
    hidden: usize,
    limit: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        rows.is_multiple_of(32) && hidden.is_multiple_of(32) && hidden <= super::parts::STAGED_K,
        "dsv41_expert: {rows} rows of {hidden}"
    );
    let slots = top_k as u32 + 1;
    let [w1, w3, _] = part.shared;
    part.layout(
        KernelLaunch::new(gpu, kernels.expert_in)
            .grid([div_ceil(rows as u32, 16), 2 * slots, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(part.slab.base)
            .arg_ptr(chosen)
            .arg_ptr(w1.data)
            .arg_ptr(w1.scales)
            .arg_ptr(w3.data)
            .arg_ptr(w3.scales)
            .arg_ptr(gate_up)
            .arg_u32(top_k as u32)
            .arg_u32(rows as u32)
            .arg_u32(hidden as u32),
    )
    .launch(stream)?;
    elementwise(gpu, kernels.expert_act, slots as usize * rows)
        .arg_ptr(gate_up)
        .arg_ptr(weights)
        .arg_ptr(inner)
        .arg_u32(top_k as u32)
        .arg_u32(slots)
        .arg_u32(rows as u32)
        .arg_f32(limit)
        .launch(stream)
}

/// One part's column-split contribution out of every expert of one token:
/// `out` (`[top_k + 1, n]` FP32) = w2_col (`[n, rows]`) . local `inner`
/// (`[top_k + 1, rows]` BF16, contiguous). No inter-rank `inner` gather.
#[allow(clippy::too_many_arguments)]
pub fn experts_out(
    gpu: &dyn GpuBackend,
    kernels: &MoeKernels,
    part: &ExpertPart,
    chosen: DevicePtr,
    inner: DevicePtr,
    out: DevicePtr,
    top_k: usize,
    rows: usize,
    n: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        rows.is_multiple_of(64) && rows <= super::parts::STAGED_K,
        "dsv41_expert_out: {rows} hidden rows a part"
    );
    let w2 = part.shared[2];
    let (kernel, grid_x, block) = if rows <= 640 {
        (kernels.expert_out_short, div_ceil(n as u32, 32), 64)
    } else {
        (kernels.expert_out, div_ceil(n as u32, 16), 256)
    };
    part.layout(
        KernelLaunch::new(gpu, kernel)
            .grid([grid_x, top_k as u32 + 1, 1])
            .block([block, 1, 1])
            .arg_ptr(inner)
            .arg_ptr(part.slab.base)
            .arg_ptr(chosen)
            .arg_ptr(w2.data)
            .arg_ptr(w2.scales)
            .arg_ptr(out)
            .arg_u32(top_k as u32)
            .arg_u32(n as u32)
            .arg_u32(rows as u32),
    )
    .launch(stream)
}

#[cfg(test)]
#[path = "moe_test_gpu.rs"]
mod test_gpu;
