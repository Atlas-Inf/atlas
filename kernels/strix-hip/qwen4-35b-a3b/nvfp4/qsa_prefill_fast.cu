// SPDX-License-Identifier: AGPL-3.0-only
//
// Exact radix QSA top-k for Qwen4-35B-A3B on gfx1151. This is the
// `qsa_topk_rows_radix` half of the GB10 `qsa_prefill_fast.cu`; the BF16-Q
// tensor-core scorer is CUDA/PTX-only and deliberately not part of this HIP
// target. The selection kernel keeps the exact 64-bit `(score desc, idx asc)`
// rank key and sorted output order of `qsa_topk_rows`, replacing its O(N)
// sequence of 512-element bitonic sorts with a 2-pass 11-bit MSB histogram
// plus one 512-element bitonic sort (with the same exact bitonic fallback for
// pathological oversized threshold ties).

#include <cuda_bf16.h>
#include <stdint.h>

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
