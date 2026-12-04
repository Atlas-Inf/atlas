// SPDX-License-Identifier: AGPL-3.0-only

use super::{ops::Op, *};

impl Dfly<'_> {
    pub(super) fn forward(
        &self,
        input: &Input,
        head: Head,
        lookup: &mut EmbeddingLookup<'_>,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<Vec<u32>> {
        let c = self.config;
        let s = &self.scratch;
        let o = &self.ops;
        let weight = head.weight;
        let embedding = head.embedding;
        let rows = input.count + 1;
        let heads = 32 / c.world;
        let timer = crate::layers::hy4::timing::Token::begin_batch(
            self.ops.gpu,
            stream,
            c.rank,
            input.caches[0].len,
            rows,
        );
        let trunk_span = crate::layers::hy4::timing::span("dfly_trunk", stream)?;
        let ids = input.query_ids(c);
        lookup(&ids, s.hidden, stream)?;
        o.norm(s.hidden, self.fusion.en, s.concat, [1, H, H, H], stream)?;
        o.norm(
            input.target_hidden,
            self.fusion.hn,
            s.concat.offset(H * 2),
            [1, H, H, H],
            stream,
        )?;
        o.linear(
            s.concat,
            self.fusion.projection,
            s.partial,
            [1, H, 2 * H],
            stream,
        )?;
        o.fuse(s.hidden, s.partial, self.fusion.gate, s.hidden, stream)?;
        for (i, b) in self.layers.iter().enumerate() {
            if i > 0 {
                o.element(Op::Add, s.hidden, s.residual, s.hidden, rows * H, stream)?;
            }
            o.gpu
                .copy_d2d_async(s.hidden, s.residual, rows * H * 2, stream)?;
            o.norm(s.hidden, b.input_norm, s.norm, [rows, H, H, H], stream)?;
            o.linear(s.norm, b.qa, s.qc, [rows, 1024, H], stream)?;
            o.norm(s.qc, b.qan, s.qc, [rows, 1024, 1024, 1024], stream)?;
            o.linear(s.qc, b.qb, s.q, [rows, heads * 256, 1024], stream)?;
            o.linear(s.norm, b.kva, s.kv, [rows, 576, H], stream)?;
            o.norm(s.kv, b.kvn, s.kv, [rows, 512, 576, 576], stream)?;
            o.heads(s.q, b.wk, s.absorbed, rows, [512, 192, 256, 576], stream)?;
            let cache = input.caches[i];
            o.attention(
                [
                    s.q,
                    s.kv,
                    s.absorbed,
                    cache.latent,
                    cache.indices,
                    b.sink,
                    s.latent,
                ],
                rows,
                cache.len,
                stream,
            )?;
            o.heads(s.latent, b.wv, s.values, rows, [256, 512, 512, 256], stream)?;
            o.linear(s.norm, b.gate, s.gates, [rows, heads * 256, H], stream)?;
            o.gate(s.values, s.gates, rows * heads * 256, stream)?;
            o.linear(s.values, b.out, s.partial, [rows, H, heads * 256], stream)?;
            o.reduce(s.partial, rows, comm, stream)?;
            o.norm(s.partial, b.attn_norm, s.partial, [rows, H, H, H], stream)?;
            o.element(Op::Add, s.partial, s.residual, s.hidden, rows * H, stream)?;
            o.gpu
                .copy_d2d_async(s.hidden, s.residual, rows * H * 2, stream)?;
            o.norm(s.hidden, b.post_norm, s.norm, [rows, H, H, H], stream)?;
            let size = 9216 / c.world;
            o.linear(s.norm, b.mg, s.mg, [rows, size, H], stream)?;
            o.linear(s.norm, b.mu, s.mu, [rows, size, H], stream)?;
            o.element(Op::Silu, s.mg, s.mu, s.ma, rows * size, stream)?;
            o.linear(s.ma, b.md, s.hidden, [rows, H, size], stream)?;
            o.reduce(s.hidden, rows, comm, stream)?;
        }
        o.element(Op::Add, s.hidden, s.residual, s.hidden, rows * H, stream)?;
        o.norm(
            s.hidden,
            self.final_norm,
            s.final_hidden,
            [rows, H, H, H],
            stream,
        )?;
        drop(trunk_span);
        let correction_span = crate::layers::hy4::timing::span("dfly_correction", stream)?;
        let b = &self.correction;
        if embedding.is_null() {
            let mut previous = input.bonus;
            let mut tokens = Vec::with_capacity(input.count);
            for step in 0..input.count {
                lookup(&[previous], s.embedding, stream)?;
                let hidden = s.final_hidden.offset((step + 1) * H * 2);
                o.norm(hidden, b.hn, s.concat, [1, H, H, H], stream)?;
                o.norm(
                    s.embedding,
                    b.en,
                    s.concat.offset(H * 2),
                    [1, H, H, H],
                    stream,
                )?;
                o.linear(s.concat, b.gate, s.cg, [1, H, 2 * H], stream)?;
                o.linear(s.concat, b.up, s.cu, [1, H, 2 * H], stream)?;
                o.element(Op::Silu, s.cg, s.cu, s.ca, H, stream)?;
                o.linear(s.ca, b.down, s.delta, [1, H, H], stream)?;
                o.element(Op::Add, hidden, s.delta, s.corrected, H, stream)?;
                {
                    let head_span = crate::layers::hy4::timing::span("dfly_head", stream)?;
                    o.head(
                        s.corrected,
                        weight,
                        s.logits,
                        s.id,
                        comm,
                        stream,
                        head.draft,
                    )?;
                    drop(head_span);
                }
                o.gpu.synchronize(stream)?;
                let mut bytes = [0u8; 4];
                o.gpu.copy_d2h(s.id, &mut bytes)?;
                previous = u32::from_le_bytes(bytes);
                tokens.push(previous);
            }
            drop(correction_span);
            timer.finish()?;
            return Ok(tokens);
        }
        let bonus = input.bonus.to_le_bytes();
        o.gpu.copy_h2d_async_retained(&bonus, s.id, stream)?;
        for step in 0..input.count {
            o.embed(embedding, s.id, s.embedding, 1, stream)?;
            let hidden = s.final_hidden.offset((step + 1) * H * 2);
            o.norm(hidden, b.hn, s.concat, [1, H, H, H], stream)?;
            o.norm(
                s.embedding,
                b.en,
                s.concat.offset(H * 2),
                [1, H, H, H],
                stream,
            )?;
            o.linear(s.concat, b.gate, s.cg, [1, H, 2 * H], stream)?;
            o.linear(s.concat, b.up, s.cu, [1, H, 2 * H], stream)?;
            o.element(Op::Silu, s.cg, s.cu, s.ca, H, stream)?;
            o.linear(s.ca, b.down, s.delta, [1, H, H], stream)?;
            o.element(Op::Add, hidden, s.delta, s.corrected, H, stream)?;
            {
                let head_span = crate::layers::hy4::timing::span("dfly_head", stream)?;
                o.head(
                    s.corrected,
                    weight,
                    s.logits,
                    s.id,
                    comm,
                    stream,
                    head.draft,
                )?;
                drop(head_span);
            }
            o.gpu
                .copy_d2d_async(s.id, s.ids.offset(step * 4), 4, stream)?;
        }
        o.gpu.synchronize(stream)?;
        let mut bytes = vec![0u8; input.count * 4];
        o.gpu.copy_d2h(s.ids, bytes.as_mut_slice())?;
        drop(correction_span);
        timer.finish()?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect())
    }
    /// Batched multi-lane draft: packs `inputs.len()` lanes of uniform
    /// `count` through one trunk pass (dense projections, norms, MoE and TP
    /// reduces amortize across all rows) and one correction loop (the head
    /// GEMV streams the vocab shard once per step for all lanes), splitting
    /// per lane only inside the attention cache reads/writes. Lane `l`
    /// occupies rows `[l * (count+1), (l+1) * (count+1))` — the same
    /// lane-major layout the single-lane path uses — so every rowwise op is
    /// bitwise the solo computation for that lane. Requires the shared
    /// embedding table (the null-embedding lookup path stays single-lane).
    pub(super) fn forward_multi(
        &self,
        inputs: &[Input],
        head: Head,
        lookup: &mut EmbeddingLookup<'_>,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<Vec<Vec<u32>>> {
        let c = self.config;
        let s = &self.scratch;
        let o = &self.ops;
        let lanes = inputs.len();
        ensure!(
            (2..=LANES).contains(&lanes)
                && !head.embedding.is_null()
                && inputs.iter().all(|i| i.count == inputs[0].count),
            "DFly multi-lane draft requires 2..=LANES lanes of uniform count"
        );
        for input in inputs {
            self.validate_draft(input, head.weight, comm)?;
        }
        let count = inputs[0].count;
        let per_lane = count + 1;
        let rows = lanes * per_lane;
        let heads = 32 / c.world;
        let timer = crate::layers::hy4::timing::Token::begin_batch(
            self.ops.gpu,
            stream,
            c.rank,
            inputs[0].caches[0].len,
            rows,
        );
        let trunk_span = crate::layers::hy4::timing::span("dfly_trunk", stream)?;
        let mut query = Vec::with_capacity(rows);
        for input in inputs {
            query.extend(input.query_ids(c));
        }
        lookup(&query, s.hidden, stream)?;
        // Fusion is anchor-row only, per lane.
        for (l, input) in inputs.iter().enumerate() {
            let row0 = l * per_lane;
            let cx = s.concat.offset(l * 2 * H * 2);
            o.norm(
                s.hidden.offset(row0 * H * 2),
                self.fusion.en,
                cx,
                [1, H, H, H],
                stream,
            )?;
            o.norm(
                input.target_hidden,
                self.fusion.hn,
                cx.offset(H * 2),
                [1, H, H, H],
                stream,
            )?;
            o.linear(
                cx,
                self.fusion.projection,
                s.partial.offset(l * H * 2),
                [1, H, 2 * H],
                stream,
            )?;
            o.fuse(
                s.hidden.offset(row0 * H * 2),
                s.partial.offset(l * H * 2),
                self.fusion.gate,
                s.hidden.offset(row0 * H * 2),
                stream,
            )?;
        }
        for (i, b) in self.layers.iter().enumerate() {
            if i > 0 {
                o.element(Op::Add, s.hidden, s.residual, s.hidden, rows * H, stream)?;
            }
            o.gpu
                .copy_d2d_async(s.hidden, s.residual, rows * H * 2, stream)?;
            o.norm(s.hidden, b.input_norm, s.norm, [rows, H, H, H], stream)?;
            o.linear(s.norm, b.qa, s.qc, [rows, 1024, H], stream)?;
            o.norm(s.qc, b.qan, s.qc, [rows, 1024, 1024, 1024], stream)?;
            o.linear(s.qc, b.qb, s.q, [rows, heads * 256, 1024], stream)?;
            o.linear(s.norm, b.kva, s.kv, [rows, 576, H], stream)?;
            o.norm(s.kv, b.kvn, s.kv, [rows, 512, 576, 576], stream)?;
            o.heads(s.q, b.wk, s.absorbed, rows, [512, 192, 256, 576], stream)?;
            for (l, input) in inputs.iter().enumerate() {
                let off = l * per_lane;
                let cache = input.caches[i];
                o.attention(
                    [
                        s.q.offset(off * heads * 256 * 2),
                        s.kv.offset(off * 576 * 2),
                        s.absorbed.offset(off * heads * 576 * 2),
                        cache.latent,
                        cache.indices,
                        b.sink,
                        s.latent.offset(off * heads * 512 * 2),
                    ],
                    per_lane,
                    cache.len,
                    stream,
                )?;
            }
            o.heads(s.latent, b.wv, s.values, rows, [256, 512, 512, 256], stream)?;
            o.linear(s.norm, b.gate, s.gates, [rows, heads * 256, H], stream)?;
            o.gate(s.values, s.gates, rows * heads * 256, stream)?;
            o.linear(s.values, b.out, s.partial, [rows, H, heads * 256], stream)?;
            o.reduce(s.partial, rows, comm, stream)?;
            o.norm(s.partial, b.attn_norm, s.partial, [rows, H, H, H], stream)?;
            o.element(Op::Add, s.partial, s.residual, s.hidden, rows * H, stream)?;
            o.gpu
                .copy_d2d_async(s.hidden, s.residual, rows * H * 2, stream)?;
            o.norm(s.hidden, b.post_norm, s.norm, [rows, H, H, H], stream)?;
            let size = 9216 / c.world;
            o.linear(s.norm, b.mg, s.mg, [rows, size, H], stream)?;
            o.linear(s.norm, b.mu, s.mu, [rows, size, H], stream)?;
            o.element(Op::Silu, s.mg, s.mu, s.ma, rows * size, stream)?;
            o.linear(s.ma, b.md, s.hidden, [rows, H, size], stream)?;
            o.reduce(s.hidden, rows, comm, stream)?;
        }
        o.element(Op::Add, s.hidden, s.residual, s.hidden, rows * H, stream)?;
        o.norm(
            s.hidden,
            self.final_norm,
            s.final_hidden,
            [rows, H, H, H],
            stream,
        )?;
        drop(trunk_span);
        let correction_span = crate::layers::hy4::timing::span("dfly_correction", stream)?;
        let b = &self.correction;
        // ids layout: step-major, `ids[step * lanes + lane]`. Step 0 holds
        // the per-lane bonus tokens; step j > 0 the head's output of step
        // j-1. Lane l's chain is ids[(j+1) * lanes + l] for j in 0..count.
        let bonuses: Vec<u8> = inputs
            .iter()
            .flat_map(|input| input.bonus.to_le_bytes())
            .collect();
        o.gpu.copy_h2d_async_retained(&bonuses, s.ids, stream)?;
        for step in 0..count {
            // Gather this step's hidden rows across lanes into contiguous
            // scratch: lane l sits at final_hidden row l * per_lane + step + 1.
            o.gpu.copy_d2d_2d_async(
                s.final_hidden.offset((step + 1) * H * 2),
                per_lane * H * 2,
                s.norm,
                H * 2,
                H * 2,
                lanes,
                stream,
            )?;
            o.embed(
                head.embedding,
                s.ids.offset(step * lanes * 4),
                s.embedding,
                lanes,
                stream,
            )?;
            o.norm(s.norm, b.hn, s.concat, [lanes, H, H, 2 * H], stream)?;
            o.norm(
                s.embedding,
                b.en,
                s.concat.offset(H * 2),
                [lanes, H, H, 2 * H],
                stream,
            )?;
            o.linear(s.concat, b.gate, s.cg, [lanes, H, 2 * H], stream)?;
            o.linear(s.concat, b.up, s.cu, [lanes, H, 2 * H], stream)?;
            o.element(Op::Silu, s.cg, s.cu, s.ca, lanes * H, stream)?;
            o.linear(s.ca, b.down, s.delta, [lanes, H, H], stream)?;
            o.element(Op::Add, s.norm, s.delta, s.corrected, lanes * H, stream)?;
            {
                let head_span = crate::layers::hy4::timing::span("dfly_head", stream)?;
                o.head_batch(
                    s.corrected,
                    head.weight,
                    s.logits,
                    s.ids.offset((step + 1) * lanes * 4),
                    lanes,
                    comm,
                    stream,
                    head.draft,
                )?;
                drop(head_span);
            }
        }
        o.gpu.synchronize(stream)?;
        let mut bytes = vec![0u8; (count + 1) * lanes * 4];
        o.gpu.copy_d2h(s.ids, bytes.as_mut_slice())?;
        let ids: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        drop(correction_span);
        timer.finish()?;
        Ok((0..lanes)
            .map(|l| (0..count).map(|j| ids[(j + 1) * lanes + l]).collect())
            .collect())
    }
}
