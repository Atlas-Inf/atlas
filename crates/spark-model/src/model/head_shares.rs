// SPDX-License-Identifier: AGPL-3.0-only
//! The LM head with the vocabulary in one contiguous share a rank, for a
//! model whose ranks all run every layer (DeepSeek-V4.1: its ranks each hold
//! parts of every wide projection and end a token with the same hidden row):
//! the row of a decode step, and the rows of a verify.
//!
//! The BF16 head is `[vocab, hidden]`, 1.3 GB for DeepSeek-V4.1, and one row
//! through all of it is about as long as ten of the model's layers. Here a
//! rank projects its share of the vocabulary, through a pointer offset into
//! the resident head, and the ranks gather the shares into the logits rows.
//! Every rank then holds the whole rows, so sampling reads what it always
//! did.
//!
//! Exactness: `dense_gemv_bf16` computes output column `n` from weight row
//! `n` and the activation row alone (`qwen4exp_lmhead_split`, which is the
//! same idea over a pair), so a share is the bytes of its columns of the
//! full projection; and a verify's rows go through `dense_gemv_bf16_batchm`,
//! whose rows are that kernel's bytes, where its full head was a GEMM that
//! adds in another order.
use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::qwen4exp_lmhead_split::HeadArith;
use super::types::TransformerModel;

const BF16: usize = 2;

impl TransformerModel {
    /// Whether `HeadPick` can run for this model/topology (works with uneven
    /// 3-rank vocab splits as well as even 2/4-rank splits).
    fn head_pick_ready(&self) -> bool {
        self.config.model_type == "deepseek_v41"
            && self.config.ep_world_size >= 2
            && self.plain_bf16_head()
            && self.comm.is_some()
    }

    /// The vocabulary a rank projects, when the head goes in shares.
    /// `None`: the caller runs the full head. Every reason to decline is
    /// configuration the ranks share.
    fn head_share(&self) -> Option<usize> {
        let (world, vocab) = (self.config.ep_world_size, self.config.vocab_size);
        let comm = self.comm.as_ref()?;
        let share = if vocab.is_multiple_of(world.max(1)) {
            vocab / world.max(1)
        } else {
            (vocab / world.max(1)) & !63
        };
        let share_bytes = share * BF16;
        let transport_ok = if world == 2 {
            comm.supports_exchange_async(share_bytes)
        } else {
            comm.supports_gather_async(share_bytes)
        };
        let shares = self.config.model_type == "deepseek_v41"
            && world >= 2
            && share > 0
            && self.plain_bf16_head()
            && transport_ok;
        shares.then_some(share)
    }

    /// The head of the first `rows` rows of `normed` in shares, into the
    /// rows of `self.buffers.logits()`: a rank's share of every row in one
    /// pass over its share of the head, then a gather (or 2-rank RDMA pair
    /// exchange) a row. `Ok(false)`: the caller runs the full head, as every
    /// rank's does.
    pub(in crate::model) fn head_rows_in_shares(
        &self,
        normed: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<bool> {
        let (Some(share), Some(comm)) = (self.head_share(), self.comm.as_ref()) else {
            return Ok(false);
        };
        let (world, rank, vocab) = (
            self.config.ep_world_size,
            self.config.ep_rank,
            self.config.vocab_size,
        );
        let logits = self.buffers.logits();
        let bytes = share * BF16;
        let rank_bytes = rows * bytes;
        let half_cap = super::trait_impl::verify_e2::VERIFY_ROW_CAP / 2;
        let unpack_kernel = self.head_unpack_kernel();
        let can_batch_gather = rows >= 2
            && rows <= half_cap
            && unpack_kernel.0 != 0
            && self.buffers.sizes().logits
                >= super::trait_impl::verify_e2::VERIFY_ROW_CAP * vocab * BF16
            && if world == 2 {
                comm.supports_exchange_async(rank_bytes)
            } else {
                comm.supports_gather_async(rank_bytes)
            };

        if can_batch_gather {
            // Use the disjoint upper half of `self.buffers.logits()` as
            // rank-major staging `[world, rows, share]`, run ONE batched RDMA
            // gather/exchange across all `rows` instead of `rows` serial ones,
            // then unpack `[world, rows, share] -> [rows, vocab]` in one launch.
            let staging = logits.offset(half_cap * vocab * BF16);
            self.head_project(
                HeadArith::Gemv,
                normed,
                rank * share,
                share,
                rows,
                staging.offset(rank * rank_bytes),
                share,
                stream,
            )?;
            let ok = if world == 2 {
                let send = staging.offset(rank * rank_bytes);
                let recv = staging.offset((1 - rank) * rank_bytes);
                comm.exchange_async(send.0, recv.0, rank_bytes, false, stream)?
            } else {
                comm.gather_async(staging.0, rank_bytes as i64, rank_bytes, stream)?
            };
            if !ok {
                return Ok(false);
            }
            crate::layers::ops::head_shares_unpack_bf16(
                self.gpu.as_ref(),
                unpack_kernel,
                staging,
                logits,
                rows as u32,
                share as u32,
                vocab as u32,
                world as u32,
                stream,
            )?;
        } else {
            self.head_project(
                HeadArith::Gemv,
                normed,
                rank * share,
                share,
                rows,
                logits.offset(rank * share * BF16),
                vocab,
                stream,
            )?;
            for row in 0..rows {
                let row_ptr = logits.offset(row * vocab * BF16);
                let ok = if world == 2 {
                    let send = row_ptr.offset(rank * bytes);
                    let recv = row_ptr.offset((1 - rank) * bytes);
                    comm.exchange_async(send.0, recv.0, bytes, false, stream)?
                } else {
                    comm.gather_async(row_ptr.0, bytes as i64, bytes, stream)?
                };
                if !ok {
                    // The transport would not take it after all.
                    return Ok(false);
                }
            }
        }
        let covered = world * share;
        if covered < vocab {
            self.head_project(
                HeadArith::Gemv,
                normed,
                covered,
                vocab - covered,
                rows,
                logits.offset(covered * BF16),
                vocab,
                stream,
            )?;
        }
        Ok(true)
    }

    /// In place of the head of the first `rows` rows, the tokens of their
    /// largest logits (`head_pick`: `[rows]` u32 on the device), where the
    /// head goes in shares and the ranks pick. `None`, nothing launched.
    pub(in crate::model) fn head_picks_in_shares(
        &self,
        normed: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<Option<DevicePtr>> {
        if !self.head_pick_ready() {
            return Ok(None);
        }
        self.head_pick_rows(normed, rows, stream)
    }

    /// The head of one row in shares, into `self.buffers.logits()`, or the
    /// row marked with its pick. `Ok(false)`, nothing launched: the caller
    /// runs the full head.
    pub(in crate::model) fn head_in_shares(&self, normed: DevicePtr, stream: u64) -> Result<bool> {
        if self.head_pick_ready() && self.head_pick_rows(normed, 1, stream)?.is_some() {
            return Ok(true);
        }
        if self.head_share().is_none() {
            return Ok(false);
        }
        if !self.head_rows_in_shares(normed, 1, stream)? {
            // The transport would not take it after all: the row whole, here.
            self.lm_head(normed, stream)?;
        }
        Ok(true)
    }
}
