// SPDX-License-Identifier: AGPL-3.0-only

//! TC MoE v3 (`ATLAS_QWEN4EXP_MOE_TC=1`, the default TC kernels):
//! `kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4exp_moe_c8_tc3.cu`'s plan and
//! ONE persistent launch for gate/up + SiLU and down -- the TC v2 kernels'
//! bytes (`scripts/dev/qwen4exp_moe_c8_bench.sh tc-ident`), each expert's
//! weights read once, the next work item's weights in flight under the
//! current one's math. `ATLAS_QWEN4EXP_MOE_TC_V2=1` keeps v2 for A/B.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{
    QWEN4EXP_MOE_ROWS_MAX_SLOTS, QWEN4EXP_MOE_ROWS_SD_INTER, QWEN4EXP_MOE_UNITS_MAX_ROWS,
    Qwen4ExpMoeRows,
};
use crate::layers::try_kernel;
use crate::weight_map::QuantizedWeight;

const M: &str = "qwen4exp_moe_c8_tc3";
/// An expert table: packed, scale and scale2 pointers.
type Ptrs = (DevicePtr, DevicePtr, DevicePtr);
/// Persistent CTAs per SM (the kernel's `__launch_bounds__(256, 2)`).
const CTAS_PER_SM: u32 = 2;
/// Down outputs per units CTA (32 * OG in qwen4exp_moe_c8.cu).
const UNITS_DOWN_TILE: u32 = 64;

impl Qwen4ExpMoeRows {
    /// Shapes the target-compiled `qwen4_exp` MoE kernels (`C8_H`/`C8_I`,
    /// `QU_INTER`, `qwen4exp_moe_tcp`) are built for: `(2560, 640)` on
    /// `qwen3.8-flash-next`, plus `(2048, 512)` on `qwen4-35b-a3b`.
    /// (Enntity/atlas 0d71e9941.)
    pub fn shape_fits(h: u32, inter: u32) -> bool {
        matches!((h, inter), (2560, 640) | (2048, 512))
    }

    /// v3's (plan, fused) handles, grid width (2 CTAs a SM), and whether the
    /// target ships the 128-row no-shared plan (`qwen4_moe_tc3_plan128`).
    pub(super) fn tc3_kernels(
        gpu: &dyn GpuBackend,
        nc: bool,
    ) -> (KernelHandle, KernelHandle, u32, bool) {
        let fused = try_kernel(
            gpu,
            M,
            if nc {
                "qwen4exp_moe_c8_tc3_nc"
            } else {
                "qwen4exp_moe_c8_tc3"
            },
        );
        let ctas = gpu.sm_count().unwrap_or(48).max(1) * CTAS_PER_SM;
        let plan128 = if super::qwen4exp_w8a8::wide_fast() || cfg!(atlas_hip) {
            crate::layers::try_shipped_kernel(
                gpu,
                "qwen4_moe_tc3_plan128",
                "qwen4_moe_c8_tc3_plan128",
            )
        } else {
            KernelHandle(0)
        };
        if plan128.0 != 0 {
            (plan128, fused, ctas, true)
        } else {
            (
                try_kernel(gpu, M, "qwen4exp_moe_c8_tc3_plan"),
                fused,
                ctas,
                false,
            )
        }
    }

    /// The requested (tc, units) switches, both off with one warning when the
    /// model has more experts than every units plan takes (NEXP = 512 in the
    /// .cu files: a larger id traps) or the shape has no matching kernels:
    /// (2560, 640) fits tc and units; (2048, 512) fits only the v3 fused tc
    /// kernel (the v1/v2 and non-tc units paths have no 2048/512 entry).
    pub(super) fn units_fit(
        config: &atlas_core::config::ModelConfig,
        tc: bool,
        units: bool,
    ) -> (bool, bool) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        let shape = (config.hidden_size, config.moe_intermediate_size);
        let tc_fit = config.num_experts <= 512 && matches!(shape, (2560, 640) | (2048, 512));
        let units_fit = config.num_experts <= 512 && matches!(shape, (2560, 640) | (2048, 512));
        if (tc && !tc_fit) || (!tc && units && !units_fit) {
            WARNED.call_once(|| {
                tracing::warn!(
                    "qwen4_exp MoE units off: {} experts / h={} i={} unsupported",
                    config.num_experts,
                    config.hidden_size,
                    config.moe_intermediate_size
                )
            });
        }
        (tc && tc_fit, units && units_fit)
    }

    /// Target-local persistent FP8 TC v3 handle (`qwen4_moe_fp8_tc3[_nc]`).
    pub(super) fn tc3_fp8_kernel(gpu: &dyn GpuBackend, nc: bool) -> KernelHandle {
        crate::layers::try_shipped_kernel(
            gpu,
            "qwen4_moe_fp8_tc3",
            if nc {
                "qwen4_moe_fp8_tc3_nc"
            } else {
                "qwen4_moe_fp8_tc3"
            },
        )
    }

    /// Persistent FP8 TC v3: plans routed experts with `units_plan`
    /// (`has_shared = 0`) and runs `qwen4_moe_fp8_tc3[_nc]` over `[1..=128]` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn units_tc3_fp8(
        &self,
        gpu: &dyn GpuBackend,
        (input, expert_indices, ws, act): (DevicePtr, DevicePtr, DevicePtr, DevicePtr),
        (gate_ptrs, up_ptrs, down_ptrs): (
            (DevicePtr, DevicePtr),
            (DevicePtr, DevicePtr),
            (DevicePtr, DevicePtr),
        ),
        output: DevicePtr,
        (top_k, rows): (u32, u32),
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, self.units_plan)
            .grid([1, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(expert_indices)
            .arg_ptr(gate_ptrs.0)
            .arg_ptr(ws)
            .arg_u32(top_k)
            .arg_u32(rows)
            .arg_u32(0u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, self.units_fp8_fused)
            .grid([self.units_ctas, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(input)
            .arg_ptr(gate_ptrs.0)
            .arg_ptr(gate_ptrs.1)
            .arg_ptr(up_ptrs.0)
            .arg_ptr(up_ptrs.1)
            .arg_ptr(down_ptrs.0)
            .arg_ptr(down_ptrs.1)
            .arg_ptr(ws)
            .arg_ptr(act)
            .arg_ptr(output)
            .arg_u32(top_k)
            .arg_u32(rows)
            .launch(stream)
    }

    /// [`Self::units`] on v3: the plan into `ws`, then the fused launch
    /// (BF16 activations in `act`).
    pub(super) fn units_tc3(
        &self,
        gpu: &dyn GpuBackend,
        (input, expert_indices, ws, act): (DevicePtr, DevicePtr, DevicePtr, DevicePtr),
        (gate_ptrs, up_ptrs, down_ptrs): (Ptrs, Ptrs, Ptrs),
        (sh_gate, sh_up, sh_down): (&QuantizedWeight, &QuantizedWeight, &QuantizedWeight),
        (output, sh_down_out): (DevicePtr, DevicePtr),
        (top_k, rows): (u32, u32),
        stream: u64,
    ) -> Result<()> {
        // All-or-nothing shared weights: a partial set has nowhere to go.
        let n_shared = [sh_gate, sh_up, sh_down]
            .iter()
            .filter(|w| w.weight.0 != 0)
            .count();
        anyhow::ensure!(
            n_shared == 0 || n_shared == 3,
            "qwen4exp MoE TC v3: partial shared expert ({n_shared}/3 weights)"
        );
        let has_shared = (n_shared == 3) as u32;
        KernelLaunch::new(gpu, self.units_plan)
            .grid([1, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(expert_indices)
            .arg_ptr(gate_ptrs.0)
            .arg_ptr(ws)
            .arg_u32(top_k)
            .arg_u32(rows)
            .arg_u32(has_shared)
            .launch(stream)?;
        let mut l = KernelLaunch::new(gpu, self.units_fused)
            .grid([self.units_ctas, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(input);
        for t in [gate_ptrs, up_ptrs, down_ptrs] {
            l = l.arg_ptr(t.0).arg_ptr(t.1).arg_ptr(t.2);
        }
        for w in [sh_gate, sh_up, sh_down] {
            l = l
                .arg_ptr(w.weight)
                .arg_ptr(w.weight_scale)
                .arg_f32(w.weight_scale_2);
        }
        l.arg_ptr(ws)
            .arg_ptr(act)
            .arg_ptr(output)
            .arg_ptr(sh_down_out)
            .arg_u32(top_k)
            .arg_u32(rows)
            .launch(stream)
    }
    /// [`Self::gate_up`] + [`Self::silu_down`] for `rows` rows through the
    /// expert units of `qwen4exp_moe_c8.cu`: the plan into `ws`
    /// ([`QWEN4EXP_MOE_UNITS_WS_BYTES`](super::qwen4exp_moe_rows::QWEN4EXP_MOE_UNITS_WS_BYTES)), gate/up + SiLU into the (FP32; TC
    /// v3: BF16) activations `act` (`[rows * top_k + rows, inter]`), down into `output`
    /// (`[rows * top_k, h]`) and `sh_down_out` (`[rows, h]`) -- the bytes the
    /// rows pair writes there. The gate/up BF16 rows are not stored.
    #[allow(clippy::too_many_arguments)]
    pub fn units(
        &self,
        gpu: &dyn GpuBackend,
        input: DevicePtr,
        gate_ptrs: (DevicePtr, DevicePtr, DevicePtr),
        up_ptrs: (DevicePtr, DevicePtr, DevicePtr),
        down_ptrs: (DevicePtr, DevicePtr, DevicePtr),
        expert_indices: DevicePtr,
        (ws, act): (DevicePtr, DevicePtr),
        (sh_gate, sh_up, sh_down): (&QuantizedWeight, &QuantizedWeight, &QuantizedWeight),
        output: DevicePtr,
        sh_down_out: DevicePtr,
        (h, inter, top_k, rows): (u32, u32, u32, u32),
        stream: u64,
    ) -> Result<()> {
        let no_fused_shared = sh_gate.weight.0 == 0 && sh_up.weight.0 == 0 && sh_down.weight.0 == 0;
        let max_rows = if self.units_fused.0 != 0 && self.units_plan128 && no_fused_shared {
            128u32
        } else {
            QWEN4EXP_MOE_UNITS_MAX_ROWS as u32
        };
        ensure!(
            (1..=max_rows).contains(&rows)
                && rows * top_k <= QWEN4EXP_MOE_ROWS_MAX_SLOTS as u32
                && ((inter == QWEN4EXP_MOE_ROWS_SD_INTER && h == 2560)
                    || (self.units_fused.0 != 0 && inter == 512 && h == 2048))
                && output.0 != 0
                && sh_down_out.0 != 0,
            "qwen4exp MoE units: rows {rows}, top_k {top_k}, inter {inter}, h {h}"
        );
        if self.units_fused.0 != 0 {
            let (w, sh) = ((gate_ptrs, up_ptrs, down_ptrs), (sh_gate, sh_up, sh_down));
            let (ins, outs) = ((input, expert_indices, ws, act), (output, sh_down_out));
            return self.units_tc3(gpu, ins, w, sh, outs, (top_k, rows), stream);
        }
        KernelLaunch::new(gpu, self.units_plan)
            .grid([1, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(expert_indices)
            .arg_ptr(ws)
            .arg_u32(top_k)
            .arg_u32(rows)
            .launch(stream)?;
        // A grid row per possible unit: one per entry, one per 16 shared rows
        // (the plan's count; rows past it exit) -- or, for kernels that stride
        // the units, the cap.
        let units = (rows * top_k + div_ceil(rows, 16)).min(self.units_y_cap);
        KernelLaunch::new(gpu, self.units_gate_up)
            .grid([inter / 8, units, 1])
            .block([256, 1, 1])
            .arg_ptr(input)
            .arg_ptr(gate_ptrs.0)
            .arg_ptr(gate_ptrs.1)
            .arg_ptr(gate_ptrs.2)
            .arg_ptr(up_ptrs.0)
            .arg_ptr(up_ptrs.1)
            .arg_ptr(up_ptrs.2)
            .arg_ptr(sh_gate.weight)
            .arg_ptr(sh_gate.weight_scale)
            .arg_f32(sh_gate.weight_scale_2)
            .arg_ptr(sh_up.weight)
            .arg_ptr(sh_up.weight_scale)
            .arg_f32(sh_up.weight_scale_2)
            .arg_ptr(ws)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(act)
            .arg_u32(top_k)
            .arg_u32(rows)
            .launch(stream)?;
        KernelLaunch::new(gpu, self.units_down)
            .grid([h / UNITS_DOWN_TILE, units, 1])
            .block([256, 1, 1])
            .arg_ptr(act)
            .arg_ptr(down_ptrs.0)
            .arg_ptr(down_ptrs.1)
            .arg_ptr(down_ptrs.2)
            .arg_ptr(sh_down.weight)
            .arg_ptr(sh_down.weight_scale)
            .arg_f32(sh_down.weight_scale_2)
            .arg_ptr(ws)
            .arg_ptr(output)
            .arg_ptr(sh_down_out)
            .arg_u32(top_k)
            .arg_u32(rows)
            .launch(stream)
    }
}
