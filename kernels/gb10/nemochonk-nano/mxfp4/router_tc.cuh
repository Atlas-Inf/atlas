// SPDX-License-Identifier: AGPL-3.0-only
// Batched BF16 tensor-core GEMV for Nano routers (FP32 out) and BF16 projections
// (BF16 out), 1..64 rows. Uses 100% coalesced 32-lane uint4 weight loads staged
// into SMEM [16][264] (zero register spilling, 4+ CTAs/SM), reading weights once
// across all rows with identical K-chunks and warp reduction per row (row-invariant).
#pragma once

__device__ __forceinline__ void nano_bf16_tc_mma16(
    float (&acc)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NT, bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_sweep_cta(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K, unsigned int cta
) {
    constexpr unsigned int K_TILE = 128u;
    constexpr unsigned int S_STRIDE = 136u;
    constexpr unsigned int STAGES = 3u;
    __shared__ __align__(16) B s_w[STAGES][16][S_STRIDE]; // 13,056 B (4 blocks/SM)
    __shared__ float s_red[8][32][4];                      //  4,096 B

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int n_base = cta * 16u;
    const unsigned int r0 = n_base + g;
    const unsigned int r1 = r0 + 8u;

    const unsigned int lr = tid >> 4;
    const unsigned int gr = n_base + lr;
    const unsigned int c8 = (tid & 15u) * 8u;
    const unsigned int n_tiles = (K + K_TILE - 1u) >> 7;

    auto issue_tile = [&](unsigned int ti, unsigned int buf) {
        if (ti < n_tiles) {
            const unsigned int kl = ti * K_TILE + c8;
            const bool valid = (gr < N) && (kl < K);
            const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&s_w[buf][lr][c8]);
            const void* src = W + (size_t)(valid ? gr : 0u) * K + (valid ? kl : 0u);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(src), "r"(valid ? 16u : 0u));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    issue_tile(0u, 0u);
    issue_tile(1u, 1u);

    const unsigned int ks = warp * 16u;
    const unsigned int off = ks + 2u * c;

    for (unsigned int ti = 0u; ti < n_tiles; ++ti) {
        const unsigned int buf = ti % STAGES;
        issue_tile(ti + 2u, (ti + 2u) % STAGES);
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();

        const unsigned int k0 = ti * K_TILE;
        if (k0 + ks < K) {
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g][off]);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g + 8u][off]);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g][off + 8u]);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g + 8u][off + 8u]);
            const unsigned int ak = k0 + off;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const unsigned int row = 8u * t + g;
                unsigned int b0 = 0u, b1 = 0u;
                if (row < M && ak < K) {
                    const B* ap = A + (size_t)row * K + ak;
                    b0 = *reinterpret_cast<const unsigned int*>(ap);
                    b1 = *reinterpret_cast<const unsigned int*>(ap + 8u);
                }
                nano_bf16_tc_mma16(acc[t], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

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

template <int NT, bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_sweep(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_bf16_tc_sweep_cta<NT, F32Out>(A, W, C, M, N, K, blockIdx.x);
}

template <bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_dispatch(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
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
extern "C" __global__ void __launch_bounds__(256, 4) nano_router_tc(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_bf16_tc_dispatch<true>(A, W, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_tc(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_bf16_tc_dispatch<false>(A, W, C, M, N, K);
}

// Dedicated per-tier router BF16->FP32 TC kernels (zero NT=4 register spills).
extern "C" __global__ void __launch_bounds__(256, 4) nano_router_tc8(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_bf16_tc_sweep<1, true>(A, W, C, M, N, K);
}

// Split-K=2 router BF16->FP32 TC kernel: 64 CTAs on 48 SMs (2x occupancy vs 32 CTAs).
// Grid: (ceil(N / 16), 2, 1), Block: (256, 1, 1). Writes split 0 to C[0..M*N), split 1 to C[M*N..2*M*N).
extern "C" __global__ void __launch_bounds__(256, 4) nano_router_tc8_sk2(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    constexpr unsigned int K_TILE = 128u;
    constexpr unsigned int S_STRIDE = 136u;
    constexpr unsigned int STAGES = 3u;
    __shared__ __align__(16) B s_w[STAGES][16][S_STRIDE];
    __shared__ float s_red[8][32][4];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int n_base = blockIdx.x * 16u;
    const unsigned int r0 = n_base + g;
    const unsigned int r1 = r0 + 8u;

    const unsigned int lr = tid >> 4;
    const unsigned int gr = n_base + lr;
    const unsigned int c8 = (tid & 15u) * 8u;
    const unsigned int n_tiles = (K + K_TILE - 1u) >> 7;
    const unsigned int mid = n_tiles >> 1;
    const unsigned int split = blockIdx.y;
    const unsigned int t_begin = split ? mid : 0u;
    const unsigned int t_end = split ? n_tiles : mid;
    const unsigned int count = t_end - t_begin;

    auto issue_tile = [&](unsigned int local_ti, unsigned int buf) {
        if (local_ti < count) {
            const unsigned int ti = t_begin + local_ti;
            const unsigned int kl = ti * K_TILE + c8;
            const bool valid = (gr < N) && (kl < K);
            const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&s_w[buf][lr][c8]);
            const void* src = W + (size_t)(valid ? gr : 0u) * K + (valid ? kl : 0u);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(src), "r"(valid ? 16u : 0u));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue_tile(0u, 0u);
    issue_tile(1u, 1u);

    const unsigned int ks = warp * 16u;
    const unsigned int off = ks + 2u * c;

    for (unsigned int lti = 0u; lti < count; ++lti) {
        const unsigned int buf = lti % STAGES;
        issue_tile(lti + 2u, (lti + 2u) % STAGES);
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();

        const unsigned int k0 = (t_begin + lti) * K_TILE;
        if (k0 + ks < K) {
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g][off]);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g + 8u][off]);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g][off + 8u]);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&s_w[buf][g + 8u][off + 8u]);
            const unsigned int ak = k0 + off;
            unsigned int b0 = 0u, b1 = 0u;
            if (g < M && ak < K) {
                const B* ap = A + (size_t)g * K + ak;
                b0 = *reinterpret_cast<const unsigned int*>(ap);
                b1 = *reinterpret_cast<const unsigned int*>(ap + 8u);
            }
            nano_bf16_tc_mma16(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    #pragma unroll
    for (int i = 0; i < 4; ++i) s_red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp == 0u) {
        float* dst_c = C + (split ? (size_t)M * N : 0u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) v += s_red[w][lane][i];
            const unsigned int n = (i < 2) ? r0 : r1;
            const unsigned int m = 2u * c + (i & 1u);
            if (n < N && m < M) dst_c[(size_t)m * N + n] = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_router_tc16(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_bf16_tc_sweep<2, true>(A, W, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_router_tc32(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_bf16_tc_sweep<3, true>(A, W, C, M, N, K);
    else nano_bf16_tc_sweep<4, true>(A, W, C, M, N, K);
}

// 4-part fused Strict Native BF16 GDP QKV + wo_gate (eliminates 96 launches/step).
extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_tc8_parts4(
    const B* __restrict__ A, unsigned int M, unsigned int K,
    const B* __restrict__ W0, B* __restrict__ C0, unsigned int N0,
    const B* __restrict__ W1, B* __restrict__ C1, unsigned int N1, unsigned int start1,
    const B* __restrict__ W2, B* __restrict__ C2, unsigned int N2, unsigned int start2,
    const B* __restrict__ W3, B* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    const unsigned int b = blockIdx.x;
    if (b >= start3) nano_bf16_tc_sweep_cta<1, false>(A, W3, C3, M, N3, K, b - start3);
    else if (b >= start2) nano_bf16_tc_sweep_cta<1, false>(A, W2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_bf16_tc_sweep_cta<1, false>(A, W1, C1, M, N1, K, b - start1);
    else nano_bf16_tc_sweep_cta<1, false>(A, W0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_bf16_tc16_parts4(
    const B* __restrict__ A, unsigned int M, unsigned int K,
    const B* __restrict__ W0, B* __restrict__ C0, unsigned int N0,
    const B* __restrict__ W1, B* __restrict__ C1, unsigned int N1, unsigned int start1,
    const B* __restrict__ W2, B* __restrict__ C2, unsigned int N2, unsigned int start2,
    const B* __restrict__ W3, B* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    const unsigned int b = blockIdx.x;
    if (b >= start3) nano_bf16_tc_sweep_cta<2, false>(A, W3, C3, M, N3, K, b - start3);
    else if (b >= start2) nano_bf16_tc_sweep_cta<2, false>(A, W2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_bf16_tc_sweep_cta<2, false>(A, W1, C1, M, N1, K, b - start1);
    else nano_bf16_tc_sweep_cta<2, false>(A, W0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_bf16_tc32_parts4(
    const B* __restrict__ A, unsigned int M, unsigned int K,
    const B* __restrict__ W0, B* __restrict__ C0, unsigned int N0,
    const B* __restrict__ W1, B* __restrict__ C1, unsigned int N1, unsigned int start1,
    const B* __restrict__ W2, B* __restrict__ C2, unsigned int N2, unsigned int start2,
    const B* __restrict__ W3, B* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    const unsigned int b = blockIdx.x;
    if (M <= 24u) {
        if (b >= start3) nano_bf16_tc_sweep_cta<3, false>(A, W3, C3, M, N3, K, b - start3);
        else if (b >= start2) nano_bf16_tc_sweep_cta<3, false>(A, W2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_bf16_tc_sweep_cta<3, false>(A, W1, C1, M, N1, K, b - start1);
        else nano_bf16_tc_sweep_cta<3, false>(A, W0, C0, M, N0, K, b);
    } else {
        if (b >= start3) nano_bf16_tc_sweep_cta<4, false>(A, W3, C3, M, N3, K, b - start3);
        else if (b >= start2) nano_bf16_tc_sweep_cta<4, false>(A, W2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_bf16_tc_sweep_cta<4, false>(A, W1, C1, M, N1, K, b - start1);
        else nano_bf16_tc_sweep_cta<4, false>(A, W0, C0, M, N0, K, b);
    }
}

// High-CTA-occupancy small-N BF16 GEMV (1 CTA per output row, 256 threads splitting K).
// Eliminates the 1-5 CTA under-utilization of nano_bf16_tc8 on w_beta (72), w_decay (24),
// indexer.wk (128), and indexer.weights_proj (4). Grid: (N, 1, 1), Block: (256, 1, 1).
__device__ __forceinline__ void bf16_small_n_row(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_n
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)row_n * K);
    __shared__ float s_w[8];

    for (unsigned int base = 0u; base < M; base += 8u) {
        const unsigned int rc = min(8u, M - base);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (unsigned int i = tid; i < k8; i += 256u) {
            const uint4 w4 = __ldg(wv + i);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(wb[j]);
                wf[2 * j] = f.x;
                wf[2 * j + 1] = f.y;
            }
            #pragma unroll
            for (unsigned int r = 0u; r < 8u; ++r) {
                if (r < rc) {
                    const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(A + (size_t)(base + r) * K) + i);
                    const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&a4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 af = __bfloat1622float2(ab[j]);
                        acc[r] = fmaf(af.x, wf[2 * j], acc[r]);
                        acc[r] = fmaf(af.y, wf[2 * j + 1], acc[r]);
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned int r = 0u; r < 8u; ++r) {
            if (r < rc) {
                float v = acc[r];
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
                if (lane == 0u) s_w[warp] = v;
                __syncthreads();
                if (warp == 0u) {
                    float s = (lane < 8u) ? s_w[lane] : 0.f;
                    #pragma unroll
                    for (int d = 4; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
                    if (lane == 0u) C[(size_t)(base + r) * N + row_n] = __float2bfloat16(s);
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_small_n(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (blockIdx.x < N) bf16_small_n_row(A, W, C, M, N, K, blockIdx.x);
}

// Fused w_beta (72) + w_decay (24) = 96 CTAs (2 exact waves on 48 SMs).
// Grid: (N0 + N1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_small_n_pair(
    const B* __restrict__ A, unsigned int M, unsigned int K,
    const B* __restrict__ W0, B* __restrict__ C0, unsigned int N0,
    const B* __restrict__ W1, B* __restrict__ C1, unsigned int N1
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b < N0) bf16_small_n_row(A, W0, C0, M, N0, K, b);
    else if (b - N0 < N1) bf16_small_n_row(A, W1, C1, M, N1, K, b - N0);
}

// Dedicated per-tier BF16 tensor-core GEMV kernels to prevent NT=3/4 register
// pressure from forcing spills on NT=1/2 decode paths (Strict Native B=1..8).
extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_tc8(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_bf16_tc_sweep<1, false>(A, W, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_bf16_tc16(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_bf16_tc_sweep<2, false>(A, W, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_bf16_tc32(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_bf16_tc_sweep<3, false>(A, W, C, M, N, K);
    else nano_bf16_tc_sweep<4, false>(A, W, C, M, N, K);
}
