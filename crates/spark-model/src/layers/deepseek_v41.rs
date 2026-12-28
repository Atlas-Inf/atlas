// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1's attention cache: a 128-token window of keys on every
//! layer, plus compressed keys and index keys that a few source layers
//! produce and the layers after them read.

mod beside;
pub mod block;
mod block_attention;
mod block_compress;
mod block_cqsp64;
mod block_draft;
mod block_draft_batch;
mod block_index;
mod block_l1;
mod block_l1_wide;
mod block_moe;
mod block_moe_big;
mod block_multi_rows;
mod block_multi_seq;
mod block_out;
mod block_pipe;
mod block_site;
pub mod cache_recipe;
pub mod cqsp64;
pub mod draft;
pub mod draft_head;
pub mod draft_ops;
pub mod draft_ops_batch;
mod draft_propose;
pub mod draft_seq;
mod draft_tree_dsv41;
pub mod engram;
pub mod engram_table;
pub mod gemm;
pub mod hc;
pub mod head;
pub mod head_bound;
pub mod index;
pub mod index_prefill;
pub mod index_recipe;
mod l2pf;
pub mod l3;
pub mod l3_wide;
pub mod layer;
pub mod moe;
pub mod moe_gemm;
pub mod moe_grouped;
pub mod moe_prefill;
pub mod ops;
mod owned;
pub mod parts;
pub(crate) mod profile;
mod seen;
mod shape;
pub use shape::batch_rows;
pub mod side;
pub(crate) mod state;
pub mod tail;
pub mod weights;
mod weights_columns;
mod weights_experts;
mod weights_l1;

#[cfg(test)]
mod native_v41_test_gpu;
#[cfg(test)]
mod native_v41_vl_test_gpu;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tp3_parity_test_gpu;
