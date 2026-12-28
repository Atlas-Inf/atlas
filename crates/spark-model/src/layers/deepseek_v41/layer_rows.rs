// SPDX-License-Identifier: AGPL-3.0-only

//! Which rows of a pass a DeepSeek-V4.1 layer's rank runs: what the ranks
//! agree on at a chunk's first layer, how they share a large batch's rows
//! out between them, and how the rows come back together where the layers
//! turn to a prompt's last rows.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::super::owned::Owned;
use super::super::tail;
use super::Layer;
use crate::layer::ForwardContext;

/// The fewest rows of a batch the ranks share out ([`Owned`]): below it the
/// gathers that sharing adds cost more than the mixing it saves.
const OWNED_ROWS: usize = 1024;

/// Row alignment for large owned prefill chunks (`total * 8`: `32` for 4 ranks,
/// `24` for 3 ranks): ensures `own.each = rows / total` is divisible by 8 so
/// `codes_home`, `owned::to_owners`, and `reduce_scatter_async` all engage on
/// every bulk chunk.
fn owned_align(total: usize) -> usize {
    total * 8
}

/// Split `from..num_tokens` into chunks of at most `batch` rows. When
/// `align_total` is `Some(total)`, any chunk of at least [`OWNED_ROWS`] whose
/// row count is not a multiple of `owned_align(total)` is split into the
/// aligned bulk plus the trailing rows.
pub(super) fn prefill_chunks(
    from: usize,
    num_tokens: usize,
    batch: usize,
    align_total: Option<usize>,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut first = from;
    while first < num_tokens {
        let rows = (num_tokens - first).min(batch);
        if let Some(total) = align_total {
            let align = owned_align(total);
            if rows >= OWNED_ROWS && !rows.is_multiple_of(align) {
                let aligned = rows - (rows % align);
                out.push((first, aligned));
                first += aligned;
                continue;
            }
        }
        out.push((first, rows));
        first += rows;
    }
    out
}

impl Layer {
    /// Whether large prefill chunks in this pass will use [`Owned`] row sharing
    /// and should align down to `owned_align(total)`.
    pub(super) fn aligns_owned(&self, ctx: &ForwardContext) -> Option<usize> {
        self.owned(OWNED_ROWS, ctx)
            .map(|_| self.block.shared.held.total)
    }

    /// How the ranks share out a batch of `rows` rows of a pass, when they
    /// do: a batch large enough, of a pass that reads the last layer at its
    /// last row only, on ranks that hold a part each. Every rank answers the
    /// same.
    pub(super) fn owned(&self, rows: usize, ctx: &ForwardContext) -> Option<Owned> {
        let shared = &self.block.shared;
        let whole = shared.handoff.lock().expect("handoff").whole;
        let shared_out = rows >= OWNED_ROWS
            && !whole
            && self.block.gemm.is_some()
            && !shared.held.is_whole()
            && shared.scratch.rows.is_multiple_of(shared.held.total)
            && ctx.comm.is_some()
            && ctx.config.ep_world_size > 1
            && std::env::var_os("ATLAS_DSV41_NO_OWNED_ROWS").is_none();
        shared_out.then(|| Owned::of(rows, shared.held))
    }

    /// Before the first layer that runs a prompt's last rows alone
    /// (`tail.rs`): every rank gets the stream of the rows from `from` of a
    /// chunk of `tokens`, which the layers before it left with the rank that
    /// keeps each row. The layers from here on are few rows, and every rank
    /// mixes them all.
    pub(super) fn replicate(
        &self,
        hidden: DevicePtr,
        tokens: usize,
        from: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let shared = &self.block.shared;
        let Some(comm) = ctx.comm.filter(|_| ctx.config.ep_world_size > 1) else {
            return Ok(());
        };
        let (copies, batch) = (shared.shape.hc.copies, shared.scratch.rows);
        let row = self.row(hidden, ctx)?;
        // A row of the stream, and of the mix it is collapsed with next.
        let buffers = [
            (ctx.buffers.hc_streams(), copies * shared.shape.hidden * 2),
            (ctx.buffers.hc_post(), copies * 4),
        ];
        let align = self.aligns_owned(ctx);
        for (first, rows) in prefill_chunks(0, tokens, batch, align) {
            if self.owned(rows, ctx).is_none() {
                continue;
            }
            for part in 0..shared.held.total {
                let of = Owned::of_part_for(rows, part, shared.held.total);
                let (start, end) = ((first + of.start).max(from), first + of.end);
                if start >= end {
                    continue;
                }
                let root = part / shared.held.count;
                for (base, width) in buffers {
                    let (at, bytes) = (base.offset((row + start) * width), (end - start) * width);
                    if !comm.broadcast_async(at.0, bytes, root, stream)? {
                        ctx.gpu.synchronize(stream)?;
                        comm.broadcast(at.0, bytes, root)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// At a chunk's first layer: whether the pass reads every row of the
    /// last layer and how many tokens follow this chunk, which the rank that
    /// serves the request knows and the others are told, for the layers after
    /// this one to go by.
    pub(super) fn agree_on_rows(&self, ctx: &ForwardContext, stream: u64) -> Result<()> {
        let shared = &self.block.shared;
        let mut whole = tail::whole_here();
        let mut after = tail::after_here();
        let mut inpass_cut = tail::inpass_cut_here().unwrap_or(0);
        if let Some(comm) = ctx.comm.filter(|_| ctx.config.ep_world_size > 1) {
            if comm.command_words_max() >= 3 {
                let mut words = [u32::from(whole), after as u32, inpass_cut as u32];
                if comm.rank() == 0 {
                    comm.send_command_words(&words)?;
                } else {
                    comm.recv_command_words(&mut words)?;
                }
                whole = words[0] != 0;
                after = words[1] as usize;
                inpass_cut = words[2] as usize;
            } else {
                let word = shared.scratch.word;
                let mut bytes = [0u8; 16];
                bytes[0..4].copy_from_slice(&u32::from(whole).to_le_bytes());
                bytes[4..8].copy_from_slice(&(after as u32).to_le_bytes());
                bytes[8..12].copy_from_slice(&(inpass_cut as u32).to_le_bytes());
                ctx.gpu.synchronize(stream)?;
                ctx.gpu.copy_h2d(&bytes, word)?;
                comm.broadcast(word.0, bytes.len(), 0)?;
                ctx.gpu.copy_d2h(word, &mut bytes)?;
                whole = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) != 0;
                after = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
                inpass_cut =
                    u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            }
        }
        let mut handoff = shared.handoff.lock().expect("handoff");
        handoff.whole = whole;
        handoff.after = after;
        handoff.inpass_cut = (inpass_cut > 0).then_some(inpass_cut);
        Ok(())
    }
}
