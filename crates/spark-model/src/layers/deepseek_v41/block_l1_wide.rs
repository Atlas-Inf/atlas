// SPDX-License-Identifier: AGPL-3.0-only

//! Wide SM121 L3 MoE dispatch (`17 <= rows <= 128`) on [`Block`].

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::l3::{self, L3_DECODE_MAX_M};
use super::parts::{self, PARTS};
use super::profile;

impl Block {
    /// Whether this block can run the 100% GPU-resident Wide SM121 L3 MoE path
    /// (`17 <= rows <= 128`, zero host sync, single `all_reduce_bf16`).
    pub(super) fn can_moe_l3_wide(&self, rows: usize) -> bool {
        let s = &self.shared.shape;
        let held = self.shared.held;
        super::l3_wide::wide_enabled()
            && !l3::exact_f32_reduce()
            && held.count == 1
            && (L3_DECODE_MAX_M + 1..=super::l3_wide::L3_WIDE_MAX_M).contains(&rows)
            && rows * s.top_k <= super::l3_wide::L3_WIDE_MAX_PAIRS
            && s.experts <= super::l3_wide::L3_WIDE_MAX_EXPERTS
            && self.weights.moe.experts[held.first].is_some_and(|slab| slab.l3)
            && self
                .gemm
                .as_ref()
                .is_some_and(|g| g.shared[held.first].is_some())
    }

    /// Run 100% GPU-resident Wide SM121 L3 MoE (`17 <= rows <= 128`): cuBLASLt
    /// shared expert + GPU CSR union + register-pipelined L3 routed experts +
    /// `pairs_sum_parts` + ONE `all_reduce_bf16`.
    pub(super) fn moe_l3_wide(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
        );
        let held = self.shared.held;
        let part = held.first;
        let part_rows = s.inter / PARTS;
        let slab = w.experts[part].context("held L3 expert slab")?;
        let [sw1, sw3, sw2] = self
            .gemm
            .as_ref()
            .and_then(|g| g.shared[part].as_ref())
            .context("held GEMM shared expert")?;
        let began = profile::begin(gpu, stream)?;
        // 1. Quantize normed activations once for L3 routed experts (`act_q/sf`).
        l3::act_quant_mx(
            gpu,
            &k.l3,
            sc.normed,
            sc.l3.act_q,
            sc.l3.act_sf,
            rows,
            s.hidden,
            stream,
        )?;
        // 2. Shared expert via cuBLASLt MXFP8 into `sc.shared_out [rows, hidden]`.
        let x_in = super::gemm::Input::rows(sc.quantized, s.hidden);
        let act_in = sc.gemm.quantize(gpu, x_in, rows, s.hidden, stream)?;
        let up = sc.shared_gate_up.offset(rows * part_rows * 2);
        sw1.gemm(act_in, sc.shared_gate_up, rows, stream)?;
        sw3.gemm(act_in, up, rows, stream)?;
        let gate_up = super::moe_grouped::GateUp {
            base: sc.shared_gate_up,
            up_offset: rows * part_rows,
            row_stride: part_rows,
        };
        let sh_codes = sc.inner_parts;
        let sh_scales = sh_codes.offset(rows * part_rows);
        super::moe_grouped::activate_codes(
            gpu,
            &k.moe,
            gate_up,
            DevicePtr::NULL,
            sh_codes,
            sh_scales,
            rows,
            part_rows,
            s.swiglu_limit,
            stream,
        )?;
        let sh_act = sc
            .gemm
            .coded(gpu, sh_codes, sh_scales, rows, part_rows, stream)?;
        sw2.gemm(sh_act, sc.shared_out, rows, stream)?;
        // 3. Routed experts (GPU CSR union + L3 up/SwiGLU + L3 down + pairs_sum_parts).
        super::l3_wide::moe_wide_mx(
            gpu,
            &k.l3,
            &sc.l3,
            &slab,
            sc.chosen,
            sc.weights,
            sc.shared_out,
            sc.moe_out,
            rows,
            s,
            stream,
        )?;
        profile::end(gpu, stream, "experts out", began)?;
        profile::stage(gpu, stream, "allreduce", || {
            parts::all_reduce_bf16(comm, held, sc.moe_out, rows * s.hidden * 2, stream)
        })
    }
}
