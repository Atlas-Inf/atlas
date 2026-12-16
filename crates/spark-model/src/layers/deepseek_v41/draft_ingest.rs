// SPDX-License-Identifier: AGPL-3.0-only

//! Window-key ingest for DeepSeek-V4.1's DSpark draft head.

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::GpuBackend;

use super::super::draft_ops;
use super::super::draft_seq::{DraftSeq, Plan, slot_runs};
use super::super::l3;
use super::super::ops;
use super::super::parts::{self, PARTS};
use super::super::weights::row_part;
use super::Draft;

impl Draft {
    /// Window keys, in every stage, for the positions of `plan` the stages
    /// have none for: the target layers' means through the projection in
    /// front, which the ranks compute a quarter each, and through each
    /// stage's key projection.
    pub(in super::super) fn ingest(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        seq: &DraftSeq,
        plan: &Plan,
        stream: u64,
    ) -> Result<()> {
        let (b, k) = (&self.buffers, &self.kernels);
        let rows = plan.ingest.len();
        if rows == 0 {
            return Ok(());
        }
        let (hidden, wide) = (self.shape.hidden, self.targets * self.shape.hidden);
        let quant = k.cache.fp8_quant_dequant;
        let part_n = hidden / PARTS;
        let use_l1 = (1..=l3::L3_DECODE_MAX_M).contains(&rows)
            && self.held.range().all(|p| self.main_proj_l1[p].is_some());
        if use_l1 {
            let mut done = 0;
            for (slot, count) in slot_runs(&plan.ingest) {
                l3::act_quant_mx(
                    gpu,
                    &k.l3,
                    seq.means.offset(slot * wide * 2),
                    b.means_q.offset(done * wide),
                    b.means_sf.offset(done * (wide / 32)),
                    count,
                    wide,
                    stream,
                )?;
                done += count;
            }
            for part in self.held.range() {
                let w_l1 = self.main_proj_l1[part].expect("held L1 main_proj");
                let out = b.projected.offset(part * rows * part_n * 2);
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    b.means_q,
                    b.means_sf,
                    w_l1,
                    out,
                    rows,
                    part_n,
                    wide,
                    part_n,
                    l3::GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            }
        } else {
            let mut done = 0;
            for (slot, count) in slot_runs(&plan.ingest) {
                let from = seq.means.offset(slot * wide * 2);
                let to = b.means.offset(done * wide * 2);
                ops::fp8_quant_dequant(gpu, quant, from, to, count * wide, stream)?;
                done += count;
            }
            for part in self.held.range() {
                let w = row_part(&self.main_proj, part);
                let out = b.projected.offset(part * rows * part_n * 2);
                parts::project_rows(
                    gpu,
                    k.parts.fp8,
                    b.means,
                    w.data,
                    w.scales,
                    out,
                    2,
                    part_n,
                    rows,
                    part_n,
                    wide,
                    stream,
                )?;
            }
        }
        let bytes = rows * part_n * 2;
        parts::gather(
            gpu,
            comm,
            self.held,
            b.projected,
            b.recv,
            bytes,
            bytes,
            stream,
        )?;
        draft_ops::rows_of_parts(gpu, &self.own, b.projected, b.main, rows, part_n, stream)?;
        self.norm(gpu, b.main, self.main_norm, b.main_normed, rows, stream)?;
        let use_keys_mx = (1..=l3::L3_DECODE_MAX_M).contains(&rows)
            && self.stages.iter().all(|st| st.l1_for(rows).is_some());
        if use_keys_mx {
            let sc = &self.stages[0].shared.scratch.l3;
            l3::act_quant_mx(
                gpu,
                &k.l3,
                b.main_normed,
                sc.act_q,
                sc.act_sf,
                rows,
                hidden,
                stream,
            )?;
        } else {
            ops::fp8_quant_dequant(
                gpu,
                quant,
                b.main_normed,
                b.main_normed,
                rows * hidden,
                stream,
            )?;
        }
        for (stage, window) in self.stages.iter().zip(&seq.windows) {
            stage.main_keys_mx(
                gpu,
                b.main_normed,
                rows,
                *window,
                plan.ingest.start,
                b.keys,
                b.keys_normed,
                use_keys_mx,
                stream,
            )?;
        }
        Ok(())
    }
}
