// SPDX-License-Identifier: AGPL-3.0-only
//
// QSA indexer scoring on gfx1151 BF16 WMMA — HIP twin of
// kernels/gb10/qwen3.8-flash-next/nvfp4/qsa_score_tc.cu.
//
// Computes:
//   score[r][b] = (sum_{h=0..3} max(dot(q[r][h], block_keys[b]), 0)) * rsqrt(hd)
// with b >= (first_pos + r + 1) / ratio masked to -1e30f.
//
// Grid:  (ceil(rows / 16), ceil(n_blocks_max / 32), 1)
// Block: (128, 1, 1) — 4 wave32s, 1 wave per indexer head.
// LDS:   ((4*16 + 32) * (hd + 8)) * 2 + 4 * 16 * 32 * 4 = 34.3 KB at hd=128.

#include <cuda_bf16.h>

typedef __bf16 qsc_v16bf __attribute__((ext_vector_type(16)));
typedef float  qsc_v8f   __attribute__((ext_vector_type(8)));

#define QSC_BM 16u
#define QSC_BN 32u
#define QSC_PAD 8u

extern "C" __global__ void __launch_bounds__(128)
qsa_score_rows_tc(
    const float* __restrict__ q,                  // [rows, n_heads, hd]
    const __nv_bfloat16* __restrict__ block_keys, // [n_blocks, hd]
    float* __restrict__ scores,                   // [rows, score_stride]
    const unsigned int first_pos,
    const unsigned int score_stride,
    const unsigned int ratio,
    const unsigned int n_heads,
    const unsigned int hd,
    const unsigned int rows,
    const unsigned int n_blocks_max
) {
    const unsigned int r0 = blockIdx.x * QSC_BM;
    const unsigned int b0 = blockIdx.y * QSC_BN;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int lane_lo = lane_id & 15u;
    const unsigned int lane_hi = lane_id >> 4;
    const unsigned int ldq = hd + QSC_PAD;

    extern __shared__ __nv_bfloat16 qsc_smem[];
    __nv_bfloat16* sQ = qsc_smem;                                      // [H][16][ldq]
    __nv_bfloat16* sK = sQ + (size_t)n_heads * QSC_BM * ldq;           // [32][ldq]
    float* sAcc = reinterpret_cast<float*>(sK + (size_t)QSC_BN * ldq); // [H][16][32]

    // Stage Q (FP32 -> BF16) and K (BF16) into LDS.
    const unsigned int q_elems = n_heads * QSC_BM * hd;
    for (unsigned int i = tid; i < q_elems; i += 128u) {
        const unsigned int h = i / (QSC_BM * hd);
        const unsigned int rest = i - h * QSC_BM * hd;
        const unsigned int rr = rest / hd;
        const unsigned int d = rest - rr * hd;
        const unsigned int r = r0 + rr;
        const float v = (r < rows) ? q[((size_t)r * n_heads + h) * hd + d] : 0.0f;
        sQ[((size_t)h * QSC_BM + rr) * ldq + d] = __float2bfloat16(v);
    }
    const unsigned int k_elems = QSC_BN * hd;
    for (unsigned int i = tid; i < k_elems; i += 128u) {
        const unsigned int bb = i / hd;
        const unsigned int d = i - bb * hd;
        const unsigned int b = b0 + bb;
        sK[(size_t)bb * ldq + d] =
            (b < n_blocks_max) ? block_keys[(size_t)b * hd + d] : __float2bfloat16(0.0f);
    }
    __syncthreads();

    // One wave per head: computes [16 x 32] via 2 N-tiles of 16x16x16 BF16 WMMA.
    if (warp_id < n_heads) {
        const __nv_bfloat16* sQh = sQ + (size_t)warp_id * QSC_BM * ldq;
        qsc_v8f acc0 = qsc_v8f{0,0,0,0,0,0,0,0};
        qsc_v8f acc1 = qsc_v8f{0,0,0,0,0,0,0,0};
        const unsigned int k_steps = hd >> 4;
        for (unsigned int ks = 0u; ks < k_steps; ++ks) {
            const unsigned int kb = ks * 16u;
            qsc_v16bf a, b_lo, b_hi;
            __builtin_memcpy(&a,    &sQh[(size_t)lane_lo * ldq + kb], 32);
            __builtin_memcpy(&b_lo, &sK[(size_t)lane_lo * ldq + kb], 32);
            __builtin_memcpy(&b_hi, &sK[(size_t)(16u + lane_lo) * ldq + kb], 32);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b_lo, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b_hi, acc1);
        }
        float* my_acc = sAcc + (size_t)warp_id * QSC_BM * QSC_BN;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned int row = (unsigned int)(2 * e) + lane_hi;
            my_acc[(size_t)row * QSC_BN + lane_lo]       = acc0[e];
            my_acc[(size_t)row * QSC_BN + 16u + lane_lo] = acc1[e];
        }
    }
    __syncthreads();

    // Reduce ReLU(dot) across heads in exact head order and mask causal future blocks.
    const float inv_sqrt_d = rsqrtf((float)hd);
    for (unsigned int i = tid; i < QSC_BM * QSC_BN; i += 128u) {
        const unsigned int rr = i >> 5;
        const unsigned int bb = i & 31u;
        const unsigned int r = r0 + rr;
        const unsigned int b = b0 + bb;
        if (r < rows && b < n_blocks_max) {
            const unsigned int complete = (first_pos + r + 1u) / ratio;
            float out = -1e30f;
            if (b < complete) {
                float sum = 0.0f;
                for (unsigned int h = 0u; h < n_heads; ++h) {
                    const float v = sAcc[((size_t)h * QSC_BM + rr) * QSC_BN + bb];
                    sum += (v > 0.0f) ? v : 0.0f;
                }
                out = sum * inv_sqrt_d;
            }
            scores[(size_t)r * score_stride + b] = out;
        }
    }
}
