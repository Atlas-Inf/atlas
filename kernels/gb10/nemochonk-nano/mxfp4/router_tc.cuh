// SPDX-License-Identifier: AGPL-3.0-only
// Batched BF16 tensor-core GEMV for Nano routers (FP32 out) and small BF16
// projections (BF16 out), 1..64 rows. Reads weights once for all rows and runs
// the same K-chunks and warp reduction per row, so outputs are bit-identical
// across batch widths (row-invariant).
#pragma once

__device__ __forceinline__ void nano_bf16_tc_mma_chunk(
    float (&acc)[4], const uint4 (&w0)[4], const uint4 (&w1)[4], const uint4 (&xv)[4]
) {
    const unsigned int a0[16] = {
        w0[0].x, w0[0].y, w0[0].z, w0[0].w, w0[1].x, w0[1].y, w0[1].z, w0[1].w,
        w0[2].x, w0[2].y, w0[2].z, w0[2].w, w0[3].x, w0[3].y, w0[3].z, w0[3].w
    };
    const unsigned int a1[16] = {
        w1[0].x, w1[0].y, w1[0].z, w1[0].w, w1[1].x, w1[1].y, w1[1].z, w1[1].w,
        w1[2].x, w1[2].y, w1[2].z, w1[2].w, w1[3].x, w1[3].y, w1[3].z, w1[3].w
    };
    const unsigned int bw[16] = {
        xv[0].x, xv[0].y, xv[0].z, xv[0].w, xv[1].x, xv[1].y, xv[1].z, xv[1].w,
        xv[2].x, xv[2].y, xv[2].z, xv[2].w, xv[3].x, xv[3].y, xv[3].z, xv[3].w
    };
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0[2 * j]), "r"(a1[2 * j]), "r"(a0[2 * j + 1]), "r"(a1[2 * j + 1]),
              "r"(bw[2 * j]), "r"(bw[2 * j + 1]));
    }
}

template <int NT, bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_sweep(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    __shared__ float s_red[8][32][4];
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int r0 = blockIdx.x * 16u + g;
    const unsigned int r1 = r0 + 8u;
    const bool v0 = r0 < N, v1 = r1 < N;
    const B* w0p = W + (size_t)(v0 ? r0 : 0u) * K;
    const B* w1p = W + (size_t)(v1 ? r1 : 0u) * K;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    const unsigned int chunks = (K + 127u) / 128u;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (unsigned int ch = warp; ch < chunks; ch += 8u) {
        const unsigned int kb = ch * 128u + 32u * c;
        uint4 w0[4] = {zero, zero, zero, zero};
        uint4 w1[4] = {zero, zero, zero, zero};
        if (kb < K) {
            const bool full = kb + 16u < K;
            if (v0) {
                const uint4* p = reinterpret_cast<const uint4*>(w0p + kb);
                w0[0] = p[0]; w0[1] = p[1];
                if (full) { w0[2] = p[2]; w0[3] = p[3]; }
            }
            if (v1) {
                const uint4* p = reinterpret_cast<const uint4*>(w1p + kb);
                w1[0] = p[0]; w1[1] = p[1];
                if (full) { w1[2] = p[2]; w1[3] = p[3]; }
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const unsigned int row = 8u * t + g;
            uint4 xv[4] = {zero, zero, zero, zero};
            if (row < M && kb < K) {
                const uint4* p = reinterpret_cast<const uint4*>(A + (size_t)row * K + kb);
                xv[0] = p[0]; xv[1] = p[1];
                if (kb + 16u < K) { xv[2] = p[2]; xv[3] = p[3]; }
            }
            nano_bf16_tc_mma_chunk(acc[t], w0, w1, xv);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][lane][i] = acc[t][i];
        __syncthreads();
        if (warp == 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) v += s_red[w][lane][i];
                const unsigned int n = (i < 2) ? r0 : r1;
                const unsigned int m = 8u * t + 2u * c + (i & 1u);
                if (n < N && m < M) {
                    if constexpr (F32Out) C[(size_t)m * N + n] = v;
                    else C[(size_t)m * N + n] = __float2bfloat16(v);
                }
            }
        }
    }
}

template <bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_dispatch(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    // Process in passes of at most 32 rows (NT <= 4) to cap register pressure
    // while supporting up to arbitrary small-batch M (e.g. 64 rows at C=32 MTP).
    for (unsigned int base = 0u; base < M; base += 32u) {
        const unsigned int rem = min(M - base, 32u);
        const B* Ab = A + (size_t)base * K;
        OutT* Cb = C + (size_t)base * N;
        switch ((rem + 7u) >> 3) {
            case 1: nano_bf16_tc_sweep<1, F32Out>(Ab, W, Cb, rem, N, K); break;
            case 2: nano_bf16_tc_sweep<2, F32Out>(Ab, W, Cb, rem, N, K); break;
            case 3: nano_bf16_tc_sweep<3, F32Out>(Ab, W, Cb, rem, N, K); break;
            default: nano_bf16_tc_sweep<4, F32Out>(Ab, W, Cb, rem, N, K); break;
        }
        if (base + 32u < M) __syncthreads();
    }
}

// Grid: (ceil(N / 16), 1, 1), Block: (256, 1, 1). K % 16 == 0.
extern "C" __global__ void __launch_bounds__(256) nano_router_tc(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_bf16_tc_dispatch<true>(A, W, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256) nano_bf16_tc(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_bf16_tc_dispatch<false>(A, W, C, M, N, K);
}
