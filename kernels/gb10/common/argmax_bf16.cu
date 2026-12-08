// SPDX-License-Identifier: AGPL-3.0-only

// Argmax over BF16 logits — single-block tree reduction.
//
// Finds the index of the maximum BF16 value in an array of `n` elements.
// Writes a single u32 token ID to `out`.
//
// Grid: (1, 1, 1)  Block: (1024, 1, 1)
// For vocab_size ≤ ~200K, a single block with 1024 threads is sufficient
// (each thread handles ceil(n/1024) elements).

#include <cuda_bf16.h>

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void argmax_hip_scan(
    const __nv_bfloat16* __restrict__ logits,
    unsigned int* __restrict__ out,
    unsigned int n
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;
    float local_max = -1e30f;
    unsigned int local_idx = 0u;

    if ((((unsigned long long)logits) & 15ull) == 0ull) {
        const unsigned int n8 = n & ~7u;
        const uint4* __restrict__ p4 = reinterpret_cast<const uint4*>(logits);
        for (unsigned int i = tid * 8u; i < n8; i += stride * 8u) {
            const uint4 v4 = p4[i >> 3];
            const unsigned int words[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (unsigned int w = 0u; w < 4u; ++w) {
                __nv_bfloat16 lo, hi;
                *(unsigned short*)&lo = (unsigned short)(words[w] & 0xFFFFu);
                *(unsigned short*)&hi = (unsigned short)(words[w] >> 16);
                const float v0 = __bfloat162float(lo);
                const float v1 = __bfloat162float(hi);
                if (v0 > local_max) { local_max = v0; local_idx = i + w * 2u; }
                if (v1 > local_max) { local_max = v1; local_idx = i + w * 2u + 1u; }
            }
        }
        for (unsigned int i = n8 + tid; i < n; i += stride) {
            const float v = __bfloat162float(logits[i]);
            if (v > local_max) { local_max = v; local_idx = i; }
        }
    } else {
        for (unsigned int i = tid; i < n; i += stride) {
            const float v = __bfloat162float(logits[i]);
            if (v > local_max) { local_max = v; local_idx = i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        const unsigned int oi = __shfl_xor_sync(0xFFFFFFFFu, local_idx, off);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov;
            local_idx = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ unsigned int s_idx[32];
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int nwarps = (stride + 31u) >> 5;
    if (lane == 0u) {
        s_val[warp] = local_max;
        s_idx[warp] = local_idx;
    }
    __syncthreads();

    if (warp == 0u) {
        float wv = (lane < nwarps) ? s_val[lane] : -1e30f;
        unsigned int wi = (lane < nwarps) ? s_idx[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const unsigned int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) out[0] = wi;
    }
}
#endif

extern "C" __global__ void argmax_bf16(
    const __nv_bfloat16* __restrict__ logits,
    unsigned int* __restrict__ out,
    unsigned int n
) {
#if defined(__HIP_PLATFORM_AMD__)
    argmax_hip_scan(logits, out, n);
    return;
#endif
    __shared__ float s_val[1024];
    __shared__ unsigned int s_idx[1024];

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;

    // Phase 1: each thread finds its local max
    float local_max = -1e30f;
    unsigned int local_idx = 0;

    for (unsigned int i = tid; i < n; i += stride) {
        float v = __bfloat162float(logits[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }

    s_val[tid] = local_max;
    s_idx[tid] = local_idx;
    __syncthreads();

    // Phase 2: tree reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            // Strictly-greater OR an equal value at a LOWER index. The
            // second clause is load-bearing: each lane's strided scan keeps
            // the first strict max WITHIN its own stride class, so a plain
            // `>` merge resolves equal maxima to the lowest LANE, not the
            // lowest INDEX. With the max at index 1029 (lane 5) and 2050
            // (lane 2) at stride 1024, `>` returns 2050 while the host
            // `argmax_first_wins_f32` returns 1029 — a serial-vs-verify
            // divergence on exact ties, and a contradiction of this file's
            // own "same index as n sequential calls" claim below.
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    // Phase 3: thread 0 writes result
    if (tid == 0) {
        out[0] = s_idx[0];
    }
}

// BATCHED argmax over BF16 logits — ONE BLOCK PER ROW.
//
// `argmax_batch` used to launch this kernel n times on the same stream, and the
// single-row kernel is a ONE-CTA reduction (grid [1,1,1]), so it uses 1 of 48 SMs
// and measured 100.6 us to reduce 248320 bf16 = 497 KB (~5 GB/s). At n=16 that is
// 16 serial launches = 1.6 ms per decode step.
//
// Each block here runs the IDENTICAL per-row body: a strided scan keeping the first
// strict max, then the same tree reduction. Ties resolve to the lowest INDEX (the
// merge takes an equal value from the higher lane when its index is lower), so the
// result is the same index as n sequential calls — byte-identical by construction.
// ★ That was NOT true before 2026-09-16: the merge was `>` only, which resolves ties
// to the lowest LANE and returns a HIGHER index when the lower index sits in a higher
// lane (max at 1029 [lane 5] and 2050 [lane 2], stride 1024 -> 2050 vs the host
// helper's 1029). The claim is now backed by the merge rather than assumed from it.
extern "C" __global__ void argmax_bf16_batch(
    const __nv_bfloat16* __restrict__ logits,
    unsigned int* __restrict__ out,
    unsigned int n,
    unsigned int row_stride
) {
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned int row = blockIdx.x;
    argmax_hip_scan(
        logits + (unsigned long long)row * (unsigned long long)row_stride,
        out + row,
        n
    );
    return;
#endif
    __shared__ float s_val[1024];
    __shared__ unsigned int s_idx[1024];

    const unsigned int row = blockIdx.x;
    const __nv_bfloat16* __restrict__ row_logits =
        logits + (unsigned long long)row * (unsigned long long)row_stride;

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;

    float local_max = -1e30f;
    unsigned int local_idx = 0;
    for (unsigned int i = tid; i < n; i += stride) {
        float v = __bfloat162float(row_logits[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }

    s_val[tid] = local_max;
    s_idx[tid] = local_idx;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            // Strictly-greater OR an equal value at a LOWER index. The
            // second clause is load-bearing: each lane's strided scan keeps
            // the first strict max WITHIN its own stride class, so a plain
            // `>` merge resolves equal maxima to the lowest LANE, not the
            // lowest INDEX. With the max at index 1029 (lane 5) and 2050
            // (lane 2) at stride 1024, `>` returns 2050 while the host
            // `argmax_first_wins_f32` returns 1029 — a serial-vs-verify
            // divergence on exact ties, and a contradiction of this file's
            // own "same index as n sequential calls" claim below.
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[row] = s_idx[0];
    }
}

// BATCHED argmax + top-1 LOG-PROBABILITY over BF16 logits — one block per row.
//
// Identical index semantics to `argmax_bf16_batch` (same strided first-strict-max
// scan, same lower-tid-preferring tree reduction), plus `out_logprob[row] =
// log softmax(logits)[argmax]` computed by ONLINE softmax in the SAME pass — no
// second read of the row, so the kernel costs what the plain batched argmax costs.
//
// Consumer: D-Cut adaptive verification-depth pruning (ATLAS_MTP_DCUT). The
// drafter's per-position top-1 log-probability is the confidence whose prefix
// SUM (= log of the prefix PRODUCT of survival probabilities) ranks candidate
// verify positions across the batch. A separate kernel (rather than an extra
// argument on `argmax_bf16_batch`) keeps every existing caller byte-identical
// and makes an unresolved handle a silent-0 the caller can gate on.
//
// log p_max = m - logsumexp = m - (m + log Σ exp(v_i - m)) = -log Σ exp(v_i - m).
extern "C" __global__ void argmax_bf16_batch_lp(
    const __nv_bfloat16* __restrict__ logits,
    unsigned int* __restrict__ out,
    float* __restrict__ out_logprob,
    unsigned int n,
    unsigned int row_stride
) {
    __shared__ float s_val[1024];
    __shared__ unsigned int s_idx[1024];
    __shared__ float s_sum[1024];

    const unsigned int row = blockIdx.x;
    const __nv_bfloat16* __restrict__ row_logits =
        logits + (unsigned long long)row * (unsigned long long)row_stride;

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;

    float local_max = -1e30f;
    unsigned int local_idx = 0;
    float local_sum = 0.0f;
    for (unsigned int i = tid; i < n; i += stride) {
        float v = __bfloat162float(row_logits[i]);
        if (v > local_max) {
            // Rescale the running sum to the new max, then add this element.
            local_sum = local_sum * __expf(local_max - v) + 1.0f;
            local_max = v;
            local_idx = i;
        } else {
            local_sum += __expf(v - local_max);
        }
    }

    s_val[tid] = local_max;
    s_idx[tid] = local_idx;
    s_sum[tid] = local_sum;
    __syncthreads();

    // Tree reduction over (max, argmax, sum) triples. Index/max half is the
    // byte-identical body of `argmax_bf16_batch`; the sum half is the standard
    // online-softmax merge. Threads that scanned nothing carry max=-1e30 and
    // sum=0, which merge as a no-op.
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float mine = s_val[tid];
            const float other = s_val[tid + s];
            if (other > mine) {
                s_sum[tid] = s_sum[tid] * __expf(mine - other) + s_sum[tid + s];
                s_val[tid] = other;
                s_idx[tid] = s_idx[tid + s];
            } else {
                s_sum[tid] = s_sum[tid] + s_sum[tid + s] * __expf(other - mine);
                // Equal maxima: the sum above is scale-invariant to which
                // side supplies the index, so the tie only needs the
                // lower-index rule — same reason as the two merges above.
                if (other == mine && s_idx[tid + s] < s_idx[tid]) {
                    s_idx[tid] = s_idx[tid + s];
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[row] = s_idx[0];
        const float total = s_sum[0];
        // total >= 1 for any non-empty row (the max element contributes 1).
        out_logprob[row] = (total > 0.0f) ? -__logf(total) : 0.0f;
    }
}

// Argmax over FP32 logits — used when LM head outputs FP32 for sampling quality.
extern "C" __global__ void argmax_fp32(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out,
    unsigned int n
) {
    __shared__ float s_val[1024];
    __shared__ unsigned int s_idx[1024];

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;

    float local_max = -1e30f;
    unsigned int local_idx = 0;
    for (unsigned int i = tid; i < n; i += stride) {
        float v = logits[i];
        if (v > local_max) { local_max = v; local_idx = i; }
    }
    s_val[tid] = local_max;
    s_idx[tid] = local_idx;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        // Same lower-index-on-ties rule as the BF16 merges above.
        if (tid < s &&
            (s_val[tid + s] > s_val[tid] ||
             (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid]))) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out[0] = s_idx[0];
}
// Sliced BF16 argmax (ATLAS_FAST_ARGMAX): 16 CTAs each reduce a contiguous
// vocabulary slice to one (max value, lowest index) partial, then
// `argmax_bf16_merge` reduces the 16 partials on a single warp. Two ~5 us
// launches replace the ~35 us single-CTA `argmax_bf16` — same strided
// first-strict-max scan per CTA, same lower-index tie-break at every merge
// level, so the result is the identical index `argmax_bf16` returns
// (bit-identical for every input). Graph-safe: fixed shapes, partials at a
// fixed caller-provided address.
//
// `partials`: u32[2 * 16] scratch — (f32 max bits, u32 index) a slice.
// Grid: (16, 1, 1)  Block: (1024, 1, 1)
extern "C" __global__ void argmax_bf16_sliced(
    const __nv_bfloat16* __restrict__ logits,
    unsigned int* __restrict__ partials,
    unsigned int n
) {
    __shared__ float s_val[1024];
    __shared__ unsigned int s_idx[1024];

    const unsigned int slice_len = (n + 15u) / 16u;
    const unsigned int start = blockIdx.x * slice_len;
    if (start >= n) {
        if (threadIdx.x == 0) {
            partials[2 * blockIdx.x] = 0xFF800000u;  // -inf bits
            partials[2 * blockIdx.x + 1] = 0u;
        }
        return;
    }
    const unsigned int slice_n = (n - start) < slice_len ? (n - start) : slice_len;
    const __nv_bfloat16* row = logits + start;

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;

    float local_max = -1e30f;
    unsigned int local_idx = 0;
    for (unsigned int i = tid; i < slice_n; i += stride) {
        float v = __bfloat162float(row[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }

    s_val[tid] = local_max;
    s_idx[tid] = local_idx;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            // Same lower-index-on-ties merge as argmax_bf16.
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        partials[2 * blockIdx.x] = __float_as_uint(s_val[0]);
        partials[2 * blockIdx.x + 1] = start + s_idx[0];
    }
}

// Merge the 16 (value, index) partials of `argmax_bf16_sliced` into one
// u32 argmax id — lowest index wins on ties, exactly as the single-CTA
// kernel's merge.
// Grid: (1, 1, 1)  Block: (32, 1, 1)
extern "C" __global__ void argmax_bf16_sliced_merge(
    const unsigned int* __restrict__ partials,
    unsigned int* __restrict__ out
) {
    const unsigned int lane = threadIdx.x;
    float v = -1e30f;
    unsigned int idx = 0xFFFFFFFFu;
    if (lane < 16u) {
        v = __uint_as_float(partials[2 * lane]);
        idx = partials[2 * lane + 1];
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFu, v, offset);
        const unsigned int oi = __shfl_down_sync(0xFFFFu, idx, offset);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        out[0] = idx;
    }
}
