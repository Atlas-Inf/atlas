// SPDX-License-Identifier: AGPL-3.0-only
//
// Fast long-context QSA prefill kernels for Qwen4-35B-A3B on GB10:
//
// 1. `qsa_score_rows_tc_fast`:
//    Bit-identical to `qsa_score_rows_tc` on every valid (r, b < complete)
//    entry, while eliminating the 128K/262K Q-reload and causal-waste cliff:
//    - Loads the [4, 16, hd] Q tile ONCE per 256 K-blocks (8x fewer Q reads
//      and 8x fewer CTAs than QSC_BN=32) using vectorized float4 loads.
//    - Streams K blocks with vectorized uint4 loads (8 BF16 elements/load).
//    - Early-exits completely when the CTA's K-block chunk is past the last
//      row's causal bound `max_complete = (first_pos + r_end) / ratio`.
//
// 2. `qsa_topk_rows_radix`:
//    Bit-identical to `qsa_topk_rows` (exact same 64-bit `(score desc, idx asc)`
//    rank key and exact sorted output order), replacing the O(N) 512-element
//    bitonic-sort loop (64 sorts / 3,520 barriers per row at 128K!) with a
//    2-pass 11-bit MSB histogram selection + 1 single 512-element bitonic sort
//    (falls back cleanly to bitonic if the threshold bucket holds > 512 ties).

#include <cuda_bf16.h>
#include <stdint.h>

#define QSF_BM 16u
#define QSF_BN 32u
#define QSF_B_ITERS 8u
#define QSF_B_CHUNK (QSF_BN * QSF_B_ITERS)  // 256 K-blocks per CTA
#define QSF_PAD 8u

// Grid: (ceil(rows / 16), ceil(n_blocks_max / 256), 1), Block: (128, 1, 1).
// Dynamic smem: (4 * 16 * (hd + 8) + 32 * (hd + 8)) * 2 + 4 * 16 * 32 * 4 bytes.
extern "C" __global__ void __launch_bounds__(128, 2)
qsa_score_rows_tc_fast(
    const float* __restrict__ q,                  // [rows, 4, hd] FP32
    const __nv_bfloat16* __restrict__ block_keys, // [n_blocks_max, hd] BF16
    float* __restrict__ scores,                   // [rows, score_stride] FP32
    const unsigned int first_pos,
    const unsigned int score_stride,
    const unsigned int ratio,
    const unsigned int n_heads,
    const unsigned int hd,
    const unsigned int rows,
    const unsigned int n_blocks_max
) {
    const unsigned int r0 = blockIdx.x * QSF_BM;
    const unsigned int b_chunk0 = blockIdx.y * QSF_B_CHUNK;
    if (r0 >= rows || b_chunk0 >= n_blocks_max) return;

    const unsigned int r_last = min(r0 + QSF_BM, rows) - 1u;
    const unsigned int max_complete = (first_pos + r_last + 1u) / ratio;
    // Causal skip: qsa_topk_rows never reads b >= complete.
    if (b_chunk0 >= max_complete) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int group_id = lane_id >> 2;
    const unsigned int tid_in_group = lane_id & 3u;
    const unsigned int ldq = hd + QSF_PAD;

    extern __shared__ __nv_bfloat16 qsf_smem[];
    __nv_bfloat16* sQ = qsf_smem;                             // [4][16][ldq]
    __nv_bfloat16* sK = sQ + (size_t)n_heads * QSF_BM * ldq;  // [32][ldq]
    float* sAcc = reinterpret_cast<float*>(sK + (size_t)QSF_BN * ldq); // [4][16][32]

    // Vectorized Q -> BF16 staging (loaded ONCE for up to 256 K-blocks).
    // hd is multiple of 16 (128 on Qwen4): 4 floats -> 2 BF16x2 words.
    const unsigned int hd4 = hd >> 2;
    const unsigned int total_q4 = n_heads * QSF_BM * hd4;
    for (unsigned int i = tid; i < total_q4; i += 128u) {
        const unsigned int d4 = i & (hd4 - 1u);
        const unsigned int row_h = i / hd4;
        const unsigned int rr = row_h & (QSF_BM - 1u);
        const unsigned int h = row_h >> 4;
        const unsigned int r = r0 + rr;
        uint2 packed = make_uint2(0u, 0u);
        if (r < rows) {
            const float4 f = *reinterpret_cast<const float4*>(
                q + ((size_t)r * n_heads + h) * hd + (d4 << 2));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
            packed.x = *reinterpret_cast<const unsigned int*>(&b0);
            packed.y = *reinterpret_cast<const unsigned int*>(&b1);
        }
        *reinterpret_cast<uint2*>(sQ + ((size_t)h * QSF_BM + rr) * ldq + (d4 << 2)) = packed;
    }

    const unsigned int hd8 = hd >> 3;
    const unsigned int total_k8 = QSF_BN * hd8;
    const unsigned int b_end = min(min(b_chunk0 + QSF_B_CHUNK, n_blocks_max), max_complete);
    const float inv = rsqrtf((float)hd);
    const unsigned short* sQh =
        reinterpret_cast<const unsigned short*>(sQ + (size_t)warp_id * QSF_BM * ldq);
    const unsigned short* sKu = reinterpret_cast<const unsigned short*>(sK);

    for (unsigned int b0 = b_chunk0; b0 < b_end; b0 += QSF_BN) {
        // Vectorized K tile staging: 8 BF16 elements (16 bytes) per load.
        for (unsigned int i = tid; i < total_k8; i += 128u) {
            const unsigned int d8 = i & (hd8 - 1u);
            const unsigned int bb = i / hd8;
            const unsigned int b = b0 + bb;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (b < b_end) {
                kv = *reinterpret_cast<const uint4*>(block_keys + (size_t)b * hd + (d8 << 3));
            }
            *reinterpret_cast<uint4*>(sK + (size_t)bb * ldq + (d8 << 3)) = kv;
        }
        __syncthreads();

        float acc[QSF_BN / 8u][4];
        #pragma unroll
        for (int nt = 0; nt < (int)(QSF_BN / 8u); ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        if (warp_id < n_heads) {
            const unsigned int ar0 = group_id;
            const unsigned int ar1 = group_id + 8u;
            for (unsigned int ks = 0; ks < hd / 16u; ++ks) {
                const unsigned int ac0 = ks * 16u + tid_in_group * 2u;
                const unsigned int ac1 = ac0 + 8u;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sQh[ar0 * ldq + ac0]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sQh[ar1 * ldq + ac0]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sQh[ar0 * ldq + ac1]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sQh[ar1 * ldq + ac1]);
                #pragma unroll
                for (int nt = 0; nt < (int)(QSF_BN / 8u); ++nt) {
                    const unsigned int n_col = nt * 8u + group_id;
                    const unsigned int b0k = *reinterpret_cast<const unsigned int*>(&sKu[n_col * ldq + ac0]);
                    const unsigned int b1k = *reinterpret_cast<const unsigned int*>(&sKu[n_col * ldq + ac1]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                        "{%10, %11, %12, %13};"
                        : "=f"(acc[nt][0]), "=f"(acc[nt][1]), "=f"(acc[nt][2]), "=f"(acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0k), "r"(b1k),
                          "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3])
                    );
                }
            }
            float* sA = sAcc + (size_t)warp_id * QSF_BM * QSF_BN;
            #pragma unroll
            for (int nt = 0; nt < (int)(QSF_BN / 8u); ++nt) {
                const unsigned int c0 = nt * 8u + tid_in_group * 2u;
                sA[(size_t)group_id * QSF_BN + c0]            = fmaxf(acc[nt][0], 0.0f);
                sA[(size_t)group_id * QSF_BN + c0 + 1u]       = fmaxf(acc[nt][1], 0.0f);
                sA[(size_t)(group_id + 8u) * QSF_BN + c0]     = fmaxf(acc[nt][2], 0.0f);
                sA[(size_t)(group_id + 8u) * QSF_BN + c0 + 1u] = fmaxf(acc[nt][3], 0.0f);
            }
        }
        __syncthreads();

        // Sum heads in exact 0..n_heads-1 order and write valid scores.
        for (unsigned int i = tid; i < QSF_BM * QSF_BN; i += 128u) {
            const unsigned int rr = i >> 5;
            const unsigned int bb = i & 31u;
            const unsigned int r = r0 + rr;
            const unsigned int b = b0 + bb;
            if (r >= rows || b >= b_end) continue;
            const unsigned int complete = (first_pos + r + 1u) / ratio;
            if (b >= complete) continue;
            float s = 0.0f;
            #pragma unroll
            for (unsigned int h = 0; h < 4u; ++h) {
                if (h < n_heads) s = __fadd_rn(s, sAcc[((size_t)h * QSF_BM + rr) * QSF_BN + bb]);
            }
            scores[(size_t)r * score_stride + b] = s * inv;
        }
        __syncthreads();
    }
}

// ── 2-pass 11-bit MSB histogram top-k (bit-identical to qsa_topk_rows) ────
#define QSR_K 512u
#define QSR_BINS 2048u

__device__ __forceinline__ unsigned int qsr_desc_u32(float s) {
    const unsigned int b = (s == 0.0f) ? 0u : __float_as_uint(s);
    const unsigned int mono = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ~mono;
}

__device__ __forceinline__ unsigned long long qsr_rank_key(float s, unsigned int idx) {
    return ((unsigned long long)qsr_desc_u32(s) << 32) | (unsigned long long)idx;
}

__device__ __forceinline__ void qsr_bitonic_sort_512(unsigned long long* arr, unsigned int t) {
    for (unsigned int k = 2u; k <= QSR_K; k <<= 1) {
        for (unsigned int j = k >> 1; j > 0u; j >>= 1) {
            const unsigned int ixj = t ^ j;
            if (ixj > t) {
                const bool up = ((t & k) == 0u);
                const unsigned long long a = arr[t];
                const unsigned long long b = arr[ixj];
                if ((a > b) == up) {
                    arr[t] = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Grid: (rows, 1, 1), Block: (512, 1, 1). topk <= 512.
extern "C" __global__ void __launch_bounds__(512, 2)
qsa_topk_rows_radix(
    const float* __restrict__ scores,   // [rows, score_stride]
    int* __restrict__ lists,            // [rows, topk]
    const unsigned int first_pos,
    const unsigned int score_stride,
    const unsigned int ratio,
    const unsigned int topk
) {
    __shared__ unsigned int hist[QSR_BINS];
    __shared__ unsigned long long pool[2u * QSR_K];
    __shared__ unsigned int warp_sums[16];
    __shared__ unsigned int s_tbin;
    __shared__ unsigned int s_tcount;
    __shared__ unsigned int s_n_strict;
    __shared__ unsigned int s_n_tie;

    const unsigned int r = blockIdx.x;
    const unsigned int t = threadIdx.x;
    const unsigned int complete = (first_pos + r + 1u) / ratio;
    const float* row = scores + (size_t)r * score_stride;

    // Small contexts (<= 2 chunks): single/double bitonic pass directly.
    if (complete <= 2u * QSR_K) {
        pool[t] = (t < complete) ? qsr_rank_key(row[t], t) : 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();
        qsr_bitonic_sort_512(pool, t);
        if (complete > QSR_K) {
            const unsigned int j = QSR_K + t;
            pool[QSR_K + t] = (j < complete) ? qsr_rank_key(row[j], j) : 0xFFFFFFFFFFFFFFFFull;
            __syncthreads();
            qsr_bitonic_sort_512(pool + QSR_K, t);
            const unsigned long long a = pool[t];
            const unsigned long long b = pool[2u * QSR_K - 1u - t];
            __syncthreads();
            pool[t] = (a < b) ? a : b;
            __syncthreads();
            for (unsigned int j2 = QSR_K >> 1; j2 > 0u; j2 >>= 1) {
                const unsigned int ixj = t ^ j2;
                if (ixj > t) {
                    const unsigned long long x = pool[t];
                    const unsigned long long y = pool[ixj];
                    if (x > y) { pool[t] = y; pool[ixj] = x; }
                }
                __syncthreads();
            }
        }
        if (t < topk) lists[(size_t)r * topk + t] = (int)(unsigned int)(pool[t] & 0xFFFFFFFFull);
        return;
    }

    // Pass 1: 11-bit MSB histogram of descending rank key (bin 0 = largest score).
    #pragma unroll
    for (unsigned int i = 0; i < QSR_BINS / 512u; ++i) hist[t + i * 512u] = 0u;
    __syncthreads();

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const unsigned int n4 = aligned4 ? (complete >> 2) : 0u;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (unsigned int q = t; q < n4; q += 512u) {
        const float4 f = row4[q];
        atomicAdd(&hist[qsr_desc_u32(f.x) >> 21], 1u);
        atomicAdd(&hist[qsr_desc_u32(f.y) >> 21], 1u);
        atomicAdd(&hist[qsr_desc_u32(f.z) >> 21], 1u);
        atomicAdd(&hist[qsr_desc_u32(f.w) >> 21], 1u);
    }
    for (unsigned int j = (n4 << 2) + t; j < complete; j += 512u) {
        atomicAdd(&hist[qsr_desc_u32(row[j]) >> 21], 1u);
    }
    __syncthreads();

    // Parallel exclusive prefix sum over 2048 bins (4 consecutive bins/thread).
    const unsigned int b0 = t << 2;
    const unsigned int c0 = hist[b0], c1 = hist[b0 + 1u], c2 = hist[b0 + 2u], c3 = hist[b0 + 3u];
    const unsigned int sum4 = c0 + c1 + c2 + c3;
    const unsigned int lane = t & 31u;
    const unsigned int warp = t >> 5;
    unsigned int wscan = sum4;
    #pragma unroll
    for (unsigned int off = 1u; off < 32u; off <<= 1) {
        const unsigned int up = __shfl_up_sync(0xffffffffu, wscan, off);
        if (lane >= off) wscan += up;
    }
    if (lane == 31u) warp_sums[warp] = wscan;
    __syncthreads();
    if (warp == 0u) {
        unsigned int ws = (lane < 16u) ? warp_sums[lane] : 0u;
        #pragma unroll
        for (unsigned int off = 1u; off < 16u; off <<= 1) {
            const unsigned int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 16u) warp_sums[lane] = ws;
    }
    __syncthreads();
    const unsigned int block_base = (warp > 0u ? warp_sums[warp - 1u] : 0u) + (wscan - sum4);

    if (t == 0u) { s_tbin = QSR_BINS; s_tcount = 0u; s_n_strict = 0u; s_n_tie = 0u; }
    __syncthreads();

    // Exactly one bin satisfies prefix < topk <= prefix + count.
    unsigned int p = block_base;
    if (p < topk && p + c0 >= topk) { s_tbin = b0; s_tcount = c0; }
    p += c0;
    if (p < topk && p + c1 >= topk) { s_tbin = b0 + 1u; s_tcount = c1; }
    p += c1;
    if (p < topk && p + c2 >= topk) { s_tbin = b0 + 2u; s_tcount = c2; }
    p += c2;
    if (p < topk && p + c3 >= topk) { s_tbin = b0 + 3u; s_tcount = c3; }
    __syncthreads();

    const unsigned int tbin = s_tbin;
    const unsigned int tcount = s_tcount;

    // Fallback to exact bitonic loop only if the threshold bin overflows 512 ties
    // (pathological constant/quantized scores; almost never hit on real logits).
    if (tbin >= QSR_BINS || tcount > QSR_K) {
        pool[t] = 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();
        for (unsigned int base = 0u; base < complete; base += QSR_K) {
            const unsigned int j = base + t;
            pool[QSR_K + t] = (j < complete) ? qsr_rank_key(row[j], j) : 0xFFFFFFFFFFFFFFFFull;
            __syncthreads();
            qsr_bitonic_sort_512(pool + QSR_K, t);
            const unsigned long long a = pool[t];
            const unsigned long long b = pool[2u * QSR_K - 1u - t];
            __syncthreads();
            pool[t] = (a < b) ? a : b;
            __syncthreads();
            for (unsigned int j2 = QSR_K >> 1; j2 > 0u; j2 >>= 1) {
                const unsigned int ixj = t ^ j2;
                if (ixj > t) {
                    const unsigned long long x = pool[t];
                    const unsigned long long y = pool[ixj];
                    if (x > y) { pool[t] = y; pool[ixj] = x; }
                }
                __syncthreads();
            }
        }
        if (t < topk) lists[(size_t)r * topk + t] = (int)(unsigned int)(pool[t] & 0xFFFFFFFFull);
        return;
    }

    // Pass 2: collect all elements with bin < tbin into pool[0..n_strict)
    // and bin == tbin into pool[512..512+n_tie).
    pool[t] = 0xFFFFFFFFFFFFFFFFull;
    pool[QSR_K + t] = 0xFFFFFFFFFFFFFFFFull;
    __syncthreads();

    auto collect = [&](float s, unsigned int idx) {
        const unsigned int d = qsr_desc_u32(s);
        const unsigned int bin = d >> 21;
        if (bin < tbin) {
            const unsigned int pos = atomicAdd(&s_n_strict, 1u);
            if (pos < QSR_K) pool[pos] = ((unsigned long long)d << 32) | (unsigned long long)idx;
        } else if (bin == tbin) {
            const unsigned int pos = atomicAdd(&s_n_tie, 1u);
            if (pos < QSR_K) pool[QSR_K + pos] = ((unsigned long long)d << 32) | (unsigned long long)idx;
        }
    };
    for (unsigned int q = t; q < n4; q += 512u) {
        const float4 f = row4[q];
        const unsigned int j0 = q << 2;
        collect(f.x, j0);
        collect(f.y, j0 + 1u);
        collect(f.z, j0 + 2u);
        collect(f.w, j0 + 3u);
    }
    for (unsigned int j = (n4 << 2) + t; j < complete; j += 512u) {
        collect(row[j], j);
    }
    __syncthreads();

    const unsigned int n_strict = s_n_strict;
    const unsigned int need_ties = (topk > n_strict) ? (topk - n_strict) : 0u;
    if (need_ties > 0u) {
        qsr_bitonic_sort_512(pool + QSR_K, t);
        if (t < need_ties) {
            pool[n_strict + t] = pool[QSR_K + t];
        }
        __syncthreads();
    }
    qsr_bitonic_sort_512(pool, t);
    if (t < topk) {
        lists[(size_t)r * topk + t] = (int)(unsigned int)(pool[t] & 0xFFFFFFFFull);
    }
}
