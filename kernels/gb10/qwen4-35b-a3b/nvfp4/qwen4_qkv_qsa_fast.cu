// SPDX-License-Identifier: AGPL-3.0-only
//
// Target-local Qwen4-35B-A3B QKV/QSA verify fast kernels for GB10:
//
// 1. `qkv_deinterleave_pack_rows`:
//    Replaces `deinterleave_qg` + `3 * n` serialized `cuMemcpyDtoDAsync` calls
//    in `multi_seq/qkv_mx8.rs` (`97 -> 1` launch per QSA layer at C8 = `970 -> 10`
//    launches/step; `25 -> 1` at C1 K=8). Pure vectorized `uint4` data movement,
//    bit-identical to the unfused path.
//
// 2. `qsa_stage_keys_rows`:
//    Replaces the `0..c.active` per-row `cublas_bf16_proj_dense(m=1, n=128, k=2048)`
//    loop in `multi_seq/qsa_rows.rs` + `qsa_staged.rs` (`32 -> 1` launch per QSA
//    layer at C8 = `320 -> 10` launches/step; `8 -> 1` at C1 K=8), reading
//    `key_proj_w` (`512 KB`) once per 8-row tile with fixed-order BF16 tensor-core
//    reduction (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`), strictly
//    row-invariant across `m = 1..64`.

#include <cuda_bf16.h>
#include <stdint.h>
#include "../../common/atlas_pdl.cuh"

// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
// Requires `head_dim`, `q_proj_dim`, `kv_dim`, `per_seq_elems` multiples of 8
// and disjoint `q_src`/`k_src`/`v_src` vs `qkv_dst`.
extern "C" __global__ void __launch_bounds__(256)
qkv_deinterleave_pack_rows(
    const __nv_bfloat16* __restrict__ q_src,
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ qkv_dst,
    const unsigned int nq,
    const unsigned int head_dim,
    const unsigned int q_proj_dim,
    const unsigned int kv_dim,
    const unsigned int per_seq_elems,
    const unsigned int gated
) {
    atlas_pdl_enter();
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;

    const uint4* q_in = reinterpret_cast<const uint4*>(q_src + (size_t)row * q_proj_dim);
    const uint4* k_in = reinterpret_cast<const uint4*>(k_src + (size_t)row * kv_dim);
    const uint4* v_in = reinterpret_cast<const uint4*>(v_src + (size_t)row * kv_dim);
    uint4* dst = reinterpret_cast<uint4*>(qkv_dst + (size_t)row * per_seq_elems);

    const unsigned int q_proj8 = q_proj_dim >> 3;
    const unsigned int kv8 = kv_dim >> 3;

    if (gated != 0u) {
        const unsigned int hd8 = head_dim >> 3;
        const unsigned int q_total8 = (nq * head_dim) >> 3;
        const unsigned int group8 = hd8 << 1;
        for (unsigned int i = tid; i < q_total8; i += 256u) {
            const unsigned int h = i / hd8;
            const unsigned int d8 = i - h * hd8;
            const unsigned int base = h * group8 + d8;
            dst[i] = q_in[base];
            dst[q_total8 + i] = q_in[base + hd8];
        }
    } else {
        for (unsigned int i = tid; i < q_proj8; i += 256u) {
            dst[i] = q_in[i];
        }
    }

    uint4* k_out = dst + q_proj8;
    uint4* v_out = k_out + kv8;
    for (unsigned int i = tid; i < kv8; i += 256u) {
        k_out[i] = k_in[i];
        v_out[i] = v_in[i];
    }
}

// Batched row-invariant strided BF16 key projection for QSA staged decode ingest.
// `out[row * out_stride + col] = sum_k normed[row, k] * key_w[col, k]`.
// Grid: (n / 16, ceil(m / 8), 1), Block: (256, 1, 1) (WK = 8 warps split-K).
// Requires `n % 16 == 0` and `k % 128 == 0` (`n = 128, k = 2048` on Qwen4).
extern "C" __global__ void __launch_bounds__(256)
qsa_stage_keys_rows(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ key_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int m,
    const unsigned int n,
    const unsigned int k,
    const unsigned int out_stride
) {
    atlas_pdl_enter();
    constexpr unsigned int WK = 8u;
    const unsigned int col0 = blockIdx.x * 16u;
    const unsigned int row0 = blockIdx.y * 8u;
    if (col0 >= n || row0 >= m) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wk = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int q = lane & 3u;

    const unsigned int k_per_warp = k / WK; // multiple of 16
    const unsigned int k_beg = wk * k_per_warp;
    const unsigned int k_end = k_beg + k_per_warp;

    const unsigned int r_tok = min(row0 + g, m - 1u);
    const unsigned short* wa0 = reinterpret_cast<const unsigned short*>(
        key_w + (size_t)(col0 + g) * k);
    const unsigned short* wa1 = reinterpret_cast<const unsigned short*>(
        key_w + (size_t)(col0 + g + 8u) * k);
    const unsigned short* wb = reinterpret_cast<const unsigned short*>(
        normed + (size_t)r_tok * k);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (unsigned int kk = k_beg; kk < k_end; kk += 16u) {
        const unsigned int c0 = kk + (q << 1);
        const unsigned int c1 = c0 + 8u;
        const unsigned int a0 = *reinterpret_cast<const unsigned int*>(wa0 + c0);
        const unsigned int a1 = *reinterpret_cast<const unsigned int*>(wa1 + c0);
        const unsigned int a2 = *reinterpret_cast<const unsigned int*>(wa0 + c1);
        const unsigned int a3 = *reinterpret_cast<const unsigned int*>(wa1 + c1);
        const unsigned int b0 = *reinterpret_cast<const unsigned int*>(wb + c0);
        const unsigned int b1 = *reinterpret_cast<const unsigned int*>(wb + c1);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }

    __shared__ float s_red[WK][16][8];
    s_red[wk][g][q << 1] = d0;
    s_red[wk][g][(q << 1) + 1u] = d1;
    s_red[wk][g + 8u][q << 1] = d2;
    s_red[wk][g + 8u][(q << 1) + 1u] = d3;
    __syncthreads();

    if (tid < 128u) {
        const unsigned int cn = tid >> 3;  // 0..15
        const unsigned int rm = tid & 7u;  // 0..7
        const unsigned int r = row0 + rm;
        if (r < m) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned int w = 0; w < WK; ++w) {
                sum += s_red[w][cn][rm];
            }
            out[(size_t)r * out_stride + (col0 + cn)] = __float2bfloat16_rn(sum);
        }
    }
}
