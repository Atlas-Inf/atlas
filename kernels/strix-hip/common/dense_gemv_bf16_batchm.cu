// SPDX-License-Identifier: AGPL-3.0-only

// Atlas Dense BF16 batched GEMV (M rows) for gfx1151 (Strix Halo).
//
// Computes M output rows from ONE pass over the BF16 weight matrix. On
// gfx1151 the serial dense_gemv_bf16 shadow assigns ONE WARP to each output,
// so this batched twin does the same: each row's accumulator follows the
// serial kernel's exact K-iteration order and reduction tree. The gb10
// batchm kernel cannot be shared here — its 64-thread output groups have a
// different partition and cross-warp reduction than the gfx1151 serial GEMV.
//
//   C[t, n] = dot(A[t, :], B[n, :])   for t in [0, M)
//
// Grid: (ceil(N / 4), 1, 1)   Block: (128, 1, 1) on HIP
// Four outputs are computed per block (the host launch contract), one warp
// per output. Weight bandwidth, not thread occupancy, is the bottleneck at
// the decode/verify widths this kernel serves.

#include <cuda_bf16.h>

#define BLOCK_SIZE 256
#define N_PER_BLOCK 4
#define WARP_SIZE 32
#define VEC_SIZE 8  // BF16 values per vectorized load (uint4 = 16 bytes)
#define MAX_M 8     // compile-time cap on batched rows; callers must pass M <= MAX_M

__device__ __forceinline__ void batchm_store(__nv_bfloat16* c, float v) { *c = __float2bfloat16(v); }
__device__ __forceinline__ void batchm_store(float* c, float v) { *c = v; }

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

// OutT is the output element (BF16, or FP32 unrounded). R is the exact row
// count: specializing it removes the dead accumulators and row-count branch
// from the inner loop while leaving each row's FP32 operation order unchanged.
template <int R, typename OutT>
__device__ __forceinline__ void dense_gemv_bf16_batchm_rows(
    const __nv_bfloat16* __restrict__ A,  // [R, K]
    const __nv_bfloat16* __restrict__ B,  // [N, K]
    OutT* __restrict__ C,                 // rows at C + t*out_stride
    unsigned int N,
    unsigned int K,
    unsigned int out_stride,               // BF16 elements between output rows
    unsigned int block                     // this block's index over N (blockIdx.x)
) {
    const unsigned int local_out = threadIdx.x / WARP_SIZE;
    const unsigned int lane = threadIdx.x % WARP_SIZE;
    // Defensive geometry guard: HIP launches use 128 threads (4 warps); older
    // 256-thread callers simply retire the upper half here.
    if (local_out >= N_PER_BLOCK) return;

    const unsigned int n = block * N_PER_BLOCK + local_out;
    if (n >= N) return;

    float acc[R];
    #pragma unroll
    for (int t = 0; t < R; t++) acc[t] = 0.0f;

    const unsigned int K_VEC = K / VEC_SIZE;
    const uint4* B_vec = (const uint4*)(B + (unsigned long long)n * K);
    const uint4* A_vec[R];
    #pragma unroll
    for (int t = 0; t < R; t++) {
        A_vec[t] = (const uint4*)(A + (unsigned long long)t * K);
    }

    unsigned int kv = lane;
    // Eight-way software pipeline. The loads are issued together to keep eight
    // weight lines in flight, but the accumulations remain in exactly the
    // serial kernel's ascending per-lane order before advancing by 256.
    for (; kv + 224u < K_VEC; kv += 256u) {
        const uint4 b0 = bf16bm_ld_nt(B_vec + kv);
        const uint4 b1 = bf16bm_ld_nt(B_vec + kv + 32u);
        const uint4 b2 = bf16bm_ld_nt(B_vec + kv + 64u);
        const uint4 b3 = bf16bm_ld_nt(B_vec + kv + 96u);
        const uint4 b4 = bf16bm_ld_nt(B_vec + kv + 128u);
        const uint4 b5 = bf16bm_ld_nt(B_vec + kv + 160u);
        const uint4 b6 = bf16bm_ld_nt(B_vec + kv + 192u);
        const uint4 b7 = bf16bm_ld_nt(B_vec + kv + 224u);
        #pragma unroll
        for (int t = 0; t < R; t++) {
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv], b0);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 32u], b1);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 64u], b2);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 96u], b3);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 128u], b4);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 160u], b5);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 192u], b6);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 224u], b7);
        }
    }
    for (; kv + 96u < K_VEC; kv += 128u) {
        const uint4 b0 = bf16bm_ld_nt(B_vec + kv);
        const uint4 b1 = bf16bm_ld_nt(B_vec + kv + 32u);
        const uint4 b2 = bf16bm_ld_nt(B_vec + kv + 64u);
        const uint4 b3 = bf16bm_ld_nt(B_vec + kv + 96u);
        #pragma unroll
        for (int t = 0; t < R; t++) {
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv], b0);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 32u], b1);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 64u], b2);
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv + 96u], b3);
        }
    }
    for (; kv < K_VEC; kv += WARP_SIZE) {
        const uint4 b_data = bf16bm_ld_nt(B_vec + kv);
        #pragma unroll
        for (int t = 0; t < R; t++) {
            acc[t] = bf16bm_dot8(acc[t], A_vec[t][kv], b_data);
        }
    }

    // Scalar tail for K not divisible by VEC_SIZE (never hits for model dims).
    {
        const unsigned int tail_start = K_VEC * VEC_SIZE;
        const __nv_bfloat16* B_row = B + (unsigned long long)n * K;
        for (unsigned int k = tail_start + lane; k < K; k += WARP_SIZE) {
            const float bfv = __bfloat162float(B_row[k]);
            #pragma unroll
            for (int t = 0; t < R; t++) {
                acc[t] += __bfloat162float(A[(unsigned long long)t * K + k]) * bfv;
            }
        }
    }

    // One warp per output, exactly dense_gemv_bf16's pure shuffle reduction.
    #pragma unroll
    for (int t = 0; t < R; t++) {
        float a = acc[t];
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFULL, a, offset);
        }
        acc[t] = a;
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < R; t++) {
            batchm_store(C + (unsigned long long)t * out_stride + n, acc[t]);
        }
    }
}

template <typename OutT>
__device__ __forceinline__ void dense_gemv_bf16_batchm_body(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride,
    unsigned int block
) {
    if (M == 0u) return;
    const unsigned int m = (M > MAX_M) ? MAX_M : M;
    switch (m) {
        case 1: dense_gemv_bf16_batchm_rows<1, OutT>(A, B, C, N, K, out_stride, block); break;
        case 2: dense_gemv_bf16_batchm_rows<2, OutT>(A, B, C, N, K, out_stride, block); break;
        case 3: dense_gemv_bf16_batchm_rows<3, OutT>(A, B, C, N, K, out_stride, block); break;
        case 4: dense_gemv_bf16_batchm_rows<4, OutT>(A, B, C, N, K, out_stride, block); break;
        case 5: dense_gemv_bf16_batchm_rows<5, OutT>(A, B, C, N, K, out_stride, block); break;
        case 6: dense_gemv_bf16_batchm_rows<6, OutT>(A, B, C, N, K, out_stride, block); break;
        case 7: dense_gemv_bf16_batchm_rows<7, OutT>(A, B, C, N, K, out_stride, block); break;
        default: dense_gemv_bf16_batchm_rows<8, OutT>(A, B, C, N, K, out_stride, block); break;
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) dense_gemv_bf16_batchm(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K, unsigned int out_stride
) {
    dense_gemv_bf16_batchm_body(A, B, C, M, N, K, out_stride, blockIdx.x);
}
