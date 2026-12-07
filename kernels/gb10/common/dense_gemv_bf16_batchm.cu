// SPDX-License-Identifier: AGPL-3.0-only

// Atlas Dense BF16 batched GEMV (M rows) for SM121 (GB10).
//
// The M-row generalisation of dense_gemv_bf16_batch2: computes M output rows
// from ONE pass over the BF16 weight matrix, so weight bandwidth is paid once
// instead of M times. Bit-identical to running dense_gemv_bf16 M times — each
// row's accumulator follows the exact same K-iteration order and reduction
// tree; the extra rows only add independent accumulators over the same loop.
// (KERNEL.toml builds this dir with --fmad=false, which is what makes that
// identity hold rather than merely "close".)
//
//   C[t, n] = dot(A[t, :], B[n, :])   for t in [0, M)
//
//   A: [M, K] BF16 (activation rows, contiguous — this is exactly the layout
//      the multi-seq decode path already has: `normed.offset(i * h * bf16)`)
//   B: [N, K] BF16 (weights, row-major)
//   C: M rows at C + t * out_stride (BF16 elements)
//
// `out_stride` decouples the output row stride from N so callers can write
// straight into per-token strided layouts (e.g. the multi-seq qkv buffer,
// whose rows are `per_seq_qkv` apart, not `N` apart).
//
// WHY THIS EXISTS: at decode, Laguna's q/k/v/o and shared-expert projections
// are BF16 (the checkpoint ships them unquantized and they stay that way), and
// the BF16 path had no batched tier — only the quantized paths did
// (w4a16_gemv_batch2/3/4, w8a16_gemv_batch2/4). So every sequence in a decode
// batch re-read the whole weight matrix, making 54% of the decode step scale
// linearly with concurrency.
//
// A tile-based GEMM is the wrong tool here: at M<=4 an M64-tile GEMM is ~94%
// padding, and was measured 3.6x SLOWER than the batched GEMV on this exact
// workload (see the note in multi_seq/qkv.rs::wide_verify_gemm).
//
// Grid: (ceil(N / 4), 1, 1)   Block: (256, 1, 1)

#include <cuda_bf16.h>

#define BLOCK_SIZE 256
#define N_PER_BLOCK 4
#define WARP_SIZE 32
#define VEC_SIZE 8   // BF16 values per vectorized load (uint4 = 16 bytes)
#define MAX_M 8      // compile-time cap on batched rows; callers must pass M <= MAX_M

__device__ __forceinline__ void batchm_store(__nv_bfloat16* c, float v) { *c = __float2bfloat16(v); }
__device__ __forceinline__ void batchm_store(float* c, float v) { *c = v; }

#if defined(__HIP_PLATFORM_AMD__)
typedef unsigned int bf16bm_u4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 bf16bm_ld_nt(const uint4* p) {
    const bf16bm_u4 v = __builtin_nontemporal_load(reinterpret_cast<const bf16bm_u4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float bf16bm_dot8(float acc, uint4 a, uint4 b) {
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.w), "v"(b.w));
    return acc;
}
#endif

// The body of the entry below: OutT is the output element (BF16, or FP32
// unrounded, each row then dense_gemv_bf16_fp32out's: Inkling 2's router,
// inkling-2-mini/nvfp4/inkling2_router_gemv.cu).
template <typename OutT>
__device__ __forceinline__ void dense_gemv_bf16_batchm_body(
    const __nv_bfloat16* __restrict__ A,  // [M, K]
    const __nv_bfloat16* __restrict__ B,  // [N, K]
    OutT* __restrict__ C,                 // rows at C + t*out_stride
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride,               // BF16 elements between output rows
    unsigned int block                     // this block's index over N (blockIdx.x)
) {
    const unsigned int threads_per_out = BLOCK_SIZE / N_PER_BLOCK;  // 64
    const unsigned int local_out = threadIdx.x / threads_per_out;
    const unsigned int lane = threadIdx.x % threads_per_out;

    const unsigned int n = block * N_PER_BLOCK + local_out;
#if defined(__HIP_PLATFORM_AMD__)
    // The staged loop below has block-wide barriers, so out-of-range outputs
    // stay until it ends (they load nothing and store nothing).
    const bool live = n < N;
#else
    if (n >= N) return;
#endif

    const unsigned int m = (M > MAX_M) ? MAX_M : M;

    float acc[MAX_M];
    #pragma unroll
    for (int t = 0; t < MAX_M; t++) acc[t] = 0.0f;

    const unsigned int K_VEC = K / VEC_SIZE;
    const uint4* B_vec = (const uint4*)(B + (unsigned long long)n * K);

#if defined(__HIP_PLATFORM_AMD__)
    // v_dot2_f32_bf16 path: both operands are already packed bf16x2 in the
    // loaded words — no unpacking at all. Each fdot2 does the two products
    // and the accumulate in one instruction; at M>=4 the scalar unpack+FMA
    // chain was issue-bound, not bandwidth-bound. Products are bit-exact
    // bf16*bf16->f32 (identical to the float path's); only the intra-8
    // summation grouping differs (2-term dots vs serial adds).
    // Inline asm, NOT __builtin_amdgcn_fdot2: the builtin resolves its bf16x2
    // operands to llvm.amdgcn.fdot2(<2 x half>) — v_dot2_f32_F16 — silently
    // miscompiling bf16 pairs as fp16.
    // NOTE: an earlier variant software-pipelined the A-row loads into
    // a_cur/a_next[MAX_M] register arrays — the static MAX_M=8 arrays spilled
    // to local memory and REGRESSED qkvz 1.24ms -> 3.07ms. Do not prefetch
    // into per-row arrays here; the loads stay per-iteration.
    // A k-tile of every activation row is staged in LDS once per block and
    // read by all N_PER_BLOCK outputs. Read straight from global memory, the
    // M rows sit K * 2 bytes apart; when that is a multiple of 4 KiB (K = 4096,
    // 6144, 8192: Flash-Next's GDN out_proj) all M lines of an iteration land
    // in one cache set. Framework f147 (M = 8, N = 2560): K 6144 56 GB/s,
    // K 6400 169 GB/s; at K 6144, M 1 166 GB/s, M 8 56 GB/s. Each thread still
    // walks kv = lane, lane + 64, ... in the same accumulation order, so the
    // bytes are unchanged. f148, M 8, staged vs direct, byte-identical C:
    // N 16384 K 2560 0.524 -> 0.362 ms; N 2560 K 6144 0.565 -> 0.225 ms.
    // One row has nothing to alias, and the extra barriers cost it ~12%
    // (f148: K 6144, M 1, 0.183 -> 0.207 ms), so it keeps the direct loads.
    __shared__ uint4 s_a[MAX_M][BLOCK_SIZE / N_PER_BLOCK];
    const unsigned int steps = m > 1 ? (K_VEC + threads_per_out - 1) / threads_per_out : 0;
    if (m == 1 && live) {
        for (unsigned int kv = lane; kv < K_VEC; kv += threads_per_out) {
            acc[0] = bf16bm_dot8(acc[0], ((const uint4*)A)[kv], bf16bm_ld_nt(B_vec + kv));
        }
    }
    for (unsigned int s = 0; s < steps; s++) {
        const unsigned int kv0 = s * threads_per_out;
        for (unsigned int i = threadIdx.x; i < m * threads_per_out; i += BLOCK_SIZE) {
            const unsigned int t = i / threads_per_out, v = i % threads_per_out;
            if (kv0 + v < K_VEC) s_a[t][v] = ((const uint4*)(A + (unsigned long long)t * K))[kv0 + v];
        }
        __syncthreads();
        const unsigned int kv = kv0 + lane;
        if (live && kv < K_VEC) {
            const uint4 b_data = bf16bm_ld_nt(B_vec + kv);
            if (m == 2u) {
                acc[0] = bf16bm_dot8(acc[0], s_a[0][lane], b_data);
                acc[1] = bf16bm_dot8(acc[1], s_a[1][lane], b_data);
            } else if (m == 4u) {
                if constexpr (MAX_M >= 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; t++)
                        acc[t] = bf16bm_dot8(acc[t], s_a[t][lane], b_data);
                }
            } else if (m == 8u) {
                if constexpr (MAX_M >= 8) {
                    #pragma unroll
                    for (int t = 0; t < 8; t++)
                        acc[t] = bf16bm_dot8(acc[t], s_a[t][lane], b_data);
                }
            } else {
                #pragma unroll
                for (int t = 0; t < MAX_M; t++)
                    if ((unsigned int)t < m)
                        acc[t] = bf16bm_dot8(acc[t], s_a[t][lane], b_data);
            }
        }
        __syncthreads();
    }
    if (!live) return;
#else
    for (unsigned int kv = lane; kv < K_VEC; kv += threads_per_out) {
        // ONE weight load feeds every row — this is the whole point.
        uint4 b_data = B_vec[kv];
        const unsigned int b_raw[4] = {b_data.x, b_data.y, b_data.z, b_data.w};

        float bf[8];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            __nv_bfloat16 b_lo, b_hi;
            *(unsigned short*)&b_lo = (unsigned short)(b_raw[i] & 0xFFFF);
            *(unsigned short*)&b_hi = (unsigned short)(b_raw[i] >> 16);
            bf[2 * i] = __bfloat162float(b_lo);
            bf[2 * i + 1] = __bfloat162float(b_hi);
        }

        // compile-time bound: the rows' activation loads issue together instead
        // of one latency per row (each row's sum keeps its order)
        #pragma unroll
        for (unsigned int t = 0; t < MAX_M; t++) {
            if (t >= m) break;
            const uint4* At_vec = (const uint4*)(A + (unsigned long long)t * K);
            uint4 a_data = At_vec[kv];
            const unsigned int a_raw[4] = {a_data.x, a_data.y, a_data.z, a_data.w};
            float a = acc[t];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                __nv_bfloat16 a_lo, a_hi;
                *(unsigned short*)&a_lo = (unsigned short)(a_raw[i] & 0xFFFF);
                *(unsigned short*)&a_hi = (unsigned short)(a_raw[i] >> 16);
                // Same add order as dense_gemv_bf16: lo then hi, per vector slot.
                a += __bfloat162float(a_lo) * bf[2 * i];
                a += __bfloat162float(a_hi) * bf[2 * i + 1];
            }
            acc[t] = a;
        }
    }
#endif

    // Scalar tail for K not divisible by VEC_SIZE (never hits for model dims).
    {
        const unsigned int tail_start = K_VEC * VEC_SIZE;
        const __nv_bfloat16* B_row = B + (unsigned long long)n * K;
        for (unsigned int k = tail_start + lane; k < K; k += threads_per_out) {
            const float bfv = __bfloat162float(B_row[k]);
            for (unsigned int t = 0; t < m; t++) {
                acc[t] += __bfloat162float(A[(unsigned long long)t * K + k]) * bfv;
            }
        }
    }

    const unsigned int warp_lane = threadIdx.x % WARP_SIZE;

    for (unsigned int t = 0; t < m; t++) {
        float a = acc[t];
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
            // 64-bit mask: a file that #includes this one (inkling2_router_gemv.cu) is not
            // run through build.rs's warp-mask widening, and ROCm 10.1 asserts on 32 bits.
            a += __shfl_down_sync(0xFFFFFFFFULL, a, offset);
#else
            a += __shfl_down_sync(0xFFFFFFFF, a, offset);
#endif
        }
        acc[t] = a;
    }

    // 2 warps per output: cross-warp reduce via shared memory, per row.
    __shared__ float smem[MAX_M][N_PER_BLOCK * 2];

    if (warp_lane == 0) {
        const unsigned int smem_idx = local_out * 2 + (lane / WARP_SIZE);
        for (unsigned int t = 0; t < m; t++) smem[t][smem_idx] = acc[t];
    }
    __syncthreads();

    if (lane == 0) {
        for (unsigned int t = 0; t < m; t++) {
            const float r = smem[t][local_out * 2] + smem[t][local_out * 2 + 1];
            batchm_store(C + (unsigned long long)t * out_stride + n, r);
        }
    }
}

extern "C" __global__ void dense_gemv_bf16_batchm(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K, unsigned int out_stride
) {
    dense_gemv_bf16_batchm_body(A, B, C, M, N, K, out_stride, blockIdx.x);
}
