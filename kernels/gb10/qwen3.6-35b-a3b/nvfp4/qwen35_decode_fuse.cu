// SPDX-License-Identifier: AGPL-3.0-only

//! The qwen3.6-27b fused GDN decode/verify/defer group for qwen3.6-35b-a3b:
//! same head dims (k_dim == v_dim == 128, d_conv == 4, SiLU gate) but
//! head_repeat == 2 (nv=32, nk=16) instead of 3, so the cluster dims differ.
#define Q35F_REPEAT 2
#include "../../qwen3.6-27b/nvfp4/qwen35_decode_fuse.cu"
