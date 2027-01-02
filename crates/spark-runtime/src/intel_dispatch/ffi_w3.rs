// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 3 C ABI declarations for `libatlas_intel.so`.

mod attn_dflash;
mod norm_gemm;

pub(crate) use attn_dflash::*;
pub(crate) use norm_gemm::*;
