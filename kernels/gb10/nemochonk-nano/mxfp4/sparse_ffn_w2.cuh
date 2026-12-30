// SPDX-License-Identifier: AGPL-3.0-only
// Zero-VRAM ReLU^2 sparse FC2 for shared_experts.w2 [3072, 4096] and dense ffn.ffn.w2 [3072, 12288].
// Supports both MXFP8 col-major (Spark + MTP) and BF16 col-major (Strict Native).
// Skipping exact-zero BF16 activations is 100% lossless (0 * w == 0).
#pragma once

namespace nano_sparse_ffn_ns {

__device__ __forceinline__ unsigned char ld_cs_u8(const unsigned char* p) {
    unsigned int v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (unsigned char)v;
}

__device__ __forceinline__ unsigned short ld_cs_u16(const unsigned char* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

template <int R>
__device__ __forceinline__ void mxfp8_sparse_w2_body(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    B* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int n = blockIdx.x * 32u + lane;
    const unsigned int k_blocks = K >> 5;
    const unsigned char* wn = w_col + (size_t)n;
    const unsigned char* sn = s_col + (size_t)n;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    for (unsigned int kb = warp; kb < k_blocks; kb += 8u) {
        float xv[R];
        unsigned int any_nz = 0u;
        const unsigned int kl = (kb << 5) + lane;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if ((unsigned int)r < M) {
                const unsigned short bits = __ldg(
                    reinterpret_cast<const unsigned short*>(x + (size_t)r * K + kl));
                any_nz |= (bits & 0x7FFFu);
                xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
            } else {
                xv[r] = 0.f;
            }
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const unsigned char sc_b = ld_cs_u8(sn + (size_t)kb * N);
        const unsigned int k_base = kb << 5;
        unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
        mask &= mask - 1u;
        unsigned char w_cur = ld_cs_u8(wn + (size_t)(k_base + b) * N);
        if constexpr (R <= 4) {
            float blk[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) blk[r] = 0.f;
            while (mask) {
                const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
                mask &= mask - 1u;
                const unsigned char w_nxt = ld_cs_u8(wn + (size_t)(k_base + bn) * N);
                const float wf = ink_e4m3(w_cur);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    blk[r] = fmaf(xk, wf, blk[r]);
                }
                b = bn;
                w_cur = w_nxt;
            }
            {
                const float wf = ink_e4m3(w_cur);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    blk[r] = fmaf(xk, wf, blk[r]);
                }
            }
            const float sc = __uint_as_float((unsigned int)sc_b << 23);
            #pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(blk[r], sc, acc[r]);
        } else {
            const float sc = __uint_as_float((unsigned int)sc_b << 23);
            while (mask) {
                const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
                mask &= mask - 1u;
                const unsigned char w_nxt = ld_cs_u8(wn + (size_t)(k_base + bn) * N);
                const float wf = ink_e4m3(w_cur) * sc;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    acc[r] = fmaf(xk, wf, acc[r]);
                }
                b = bn;
                w_cur = w_nxt;
            }
            {
                const float wf = ink_e4m3(w_cur) * sc;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    acc[r] = fmaf(xk, wf, acc[r]);
                }
            }
        }
    }

    __shared__ float s_red[8][32];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if ((unsigned int)r < M) {
            if (r > 0) __syncthreads();
            s_red[warp][lane] = acc[r];
            __syncthreads();
            if (warp == 0u) {
                const float v = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
                              + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
                out[(size_t)r * N + n] = __float2bfloat16(v);
            }
        }
    }
}

template <int R>
__device__ __forceinline__ void bf16_sparse_w2_body(
    const B* __restrict__ x,
    const B* __restrict__ w_col,
    B* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int n = blockIdx.x * 32u + lane;
    const unsigned int k_blocks = K >> 5;
    const unsigned short* wn = reinterpret_cast<const unsigned short*>(w_col) + n;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    for (unsigned int kb = warp; kb < k_blocks; kb += 8u) {
        float xv[R];
        unsigned int any_nz = 0u;
        const unsigned int kl = (kb << 5) + lane;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if ((unsigned int)r < M) {
                const unsigned short bits = __ldg(
                    reinterpret_cast<const unsigned short*>(x + (size_t)r * K + kl));
                any_nz |= (bits & 0x7FFFu);
                xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
            } else {
                xv[r] = 0.f;
            }
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const unsigned int k_base = kb << 5;
        unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
        mask &= mask - 1u;
        unsigned short w_cur = ld_cs_u16(reinterpret_cast<const unsigned char*>(wn + (size_t)(k_base + b) * N));

        while (mask) {
            const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
            mask &= mask - 1u;
            const unsigned short w_nxt =
                ld_cs_u16(reinterpret_cast<const unsigned char*>(wn + (size_t)(k_base + bn) * N));
            const float wf = __bfloat162float(__ushort_as_bfloat16(w_cur));
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                acc[r] = fmaf(xk, wf, acc[r]);
            }
            b = bn;
            w_cur = w_nxt;
        }
        {
            const float wf = __bfloat162float(__ushort_as_bfloat16(w_cur));
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                acc[r] = fmaf(xk, wf, acc[r]);
            }
        }
    }

    __shared__ float s_red[8][32];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if ((unsigned int)r < M) {
            if (r > 0) __syncthreads();
            s_red[warp][lane] = acc[r];
            __syncthreads();
            if (warp == 0u) {
                const float v = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
                              + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
                out[(size_t)r * N + n] = __float2bfloat16(v);
            }
        }
    }
}

} // namespace nano_sparse_ffn_ns

// Coalesced tiled byte transpose [N, K] -> [K, N] (N % 32 == 0, K % 32 == 0).
// Grid: (K / 32, N / 32, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_u8_transpose_col(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int N,
    unsigned int K
) {
    const unsigned int k0 = blockIdx.x * 32u;
    const unsigned int n0 = blockIdx.y * 32u;
    const unsigned int tid = threadIdx.x;
    __shared__ __align__(4) unsigned char sm[32][36];

    const unsigned int r = tid >> 3, c4 = tid & 7u;
    *reinterpret_cast<unsigned int*>(&sm[r][c4 * 4u]) =
        *reinterpret_cast<const unsigned int*>(src + (size_t)(n0 + r) * K + k0 + c4 * 4u);
    __syncthreads();

    const unsigned int kk = tid >> 3, g4 = tid & 7u;
    const unsigned int word =
        (unsigned int)sm[g4 * 4u + 0u][kk]
        | ((unsigned int)sm[g4 * 4u + 1u][kk] << 8)
        | ((unsigned int)sm[g4 * 4u + 2u][kk] << 16)
        | ((unsigned int)sm[g4 * 4u + 3u][kk] << 24);
    *reinterpret_cast<unsigned int*>(dst + (size_t)(k0 + kk) * N + n0 + g4 * 4u) = word;
}

// Coalesced tiled BF16 transpose [N, K] -> [K, N] (N % 32 == 0, K % 32 == 0).
// Grid: (K / 32, N / 32, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_bf16_transpose_col(
    const B* __restrict__ src,
    B* __restrict__ dst,
    unsigned int N,
    unsigned int K
) {
    const unsigned int k0 = blockIdx.x * 32u;
    const unsigned int n0 = blockIdx.y * 32u;
    const unsigned int tid = threadIdx.x;
    __shared__ __align__(4) unsigned short sm[32][34];

    const unsigned short* s_u16 = reinterpret_cast<const unsigned short*>(src);
    unsigned short* d_u16 = reinterpret_cast<unsigned short*>(dst);

    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int r = idx >> 4, c2 = idx & 15u;
        *reinterpret_cast<unsigned int*>(&sm[r][c2 * 2u]) =
            *reinterpret_cast<const unsigned int*>(s_u16 + (size_t)(n0 + r) * K + k0 + c2 * 2u);
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int kk = idx >> 4, g2 = idx & 15u;
        const unsigned int word =
            (unsigned int)sm[g2 * 2u][kk] | ((unsigned int)sm[g2 * 2u + 1u][kk] << 16);
        *reinterpret_cast<unsigned int*>(d_u16 + (size_t)(k0 + kk) * N + n0 + g2 * 2u) = word;
    }
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_mxfp8_sparse_w2_m1(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<1>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_mxfp8_sparse_w2_m4(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<4>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_mxfp8_sparse_w2_m8(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<8>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 3) nano_mxfp8_sparse_w2_m16(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<16>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_bf16_sparse_w2_m1(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<1>(x, w_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_bf16_sparse_w2_m4(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<4>(x, w_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_sparse_w2_m8(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<8>(x, w_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 3) nano_bf16_sparse_w2_m16(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<16>(x, w_col, out, M, N, K);
}

// Coalesced NVFP4 nibble transpose [N, K/2] -> [K, N/2] (N % 128 == 0, K % 64 == 0).
// Grid: (K / 64, N / 128, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_nvfp4_transpose_col(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int N,
    unsigned int K
) {
    const unsigned int k0 = blockIdx.x * 64u;
    const unsigned int n0 = blockIdx.y * 128u;
    const unsigned int tid = threadIdx.x;
    const unsigned int kh = K >> 1;
    const unsigned int nh = N >> 1;
    __shared__ __align__(4) unsigned char sm[128][36];

    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int nr = idx >> 3;
        const unsigned int c4 = idx & 7u;
        *reinterpret_cast<unsigned int*>(&sm[nr][c4 * 4u]) =
            *reinterpret_cast<const unsigned int*>(
                src + (size_t)(n0 + nr) * kh + (k0 >> 1) + c4 * 4u);
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int kk = idx >> 4;
        const unsigned int g = idx & 15u;
        const unsigned int kbyte = kk >> 1;
        const unsigned int kshift = (kk & 1u) * 4u;
        unsigned int word = 0u;
        #pragma unroll
        for (unsigned int b = 0u; b < 4u; ++b) {
            const unsigned int lo = (sm[g * 8u + 2u * b][kbyte] >> kshift) & 0xFu;
            const unsigned int hi = (sm[g * 8u + 2u * b + 1u][kbyte] >> kshift) & 0xFu;
            word |= (lo | (hi << 4)) << (8u * b);
        }
        *reinterpret_cast<unsigned int*>(
            dst + (size_t)(k0 + kk) * nh + (n0 >> 1) + g * 4u) = word;
    }
}

namespace nano_sparse_ffn_ns {
__device__ __forceinline__ float2 e2m1x2_to_float2(unsigned char b) {
    unsigned int h2;
    unsigned int u = (unsigned int)b;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2) : "r"(u));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 e4m3x2_to_float2(unsigned short p) {
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// ReLU^2 sparse NVFP4 FC2 for shared_experts.w2 [3072, 4096] & dense ffn.ffn.w2 [3072, 12288].
// Grid: (N / 64, 1, 1) -> 48 CTAs = 100% SM saturation on GB10; 2 ch/lane = 32B/warp coalesced
// weights + 64B/warp coalesced 16-element E4M3 scales + 128B/warp coalesced BF16x2 stores.
template <int R>
__device__ __forceinline__ void nvfp4_sparse_w2_body(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    float scale2,
    B* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int n0 = blockIdx.x * 64u + 2u * lane;
    const unsigned int nh = N >> 1;
    const unsigned int k_groups32 = K >> 5;
    const unsigned char* wn = w_col + (size_t)(n0 >> 1);
    const unsigned char* sn = s_col + (size_t)n0;

    float acc0[R], acc1[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc0[r] = acc1[r] = 0.f;

    for (unsigned int kg = warp; kg < k_groups32; kg += 8u) {
        float xv[R];
        unsigned int any_nz = 0u;
        const unsigned int kl = (kg << 5) + lane;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if ((unsigned int)r < M) {
                const unsigned short bits = __ldg(
                    reinterpret_cast<const unsigned short*>(x + (size_t)r * K + kl));
                any_nz |= (bits & 0x7FFFu);
                xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
            } else {
                xv[r] = 0.f;
            }
        }
        const unsigned int mask32 = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask32) continue;

        const unsigned int k_base = kg << 5;
        const unsigned int m_lo = mask32 & 0xFFFFu;
        const unsigned int m_hi = mask32 >> 16;
        // Issue both half-block scale loads upfront when active so LPDDR5X latency overlaps.
        const unsigned short sc16_lo = m_lo ? ld_cs_u16(sn + (size_t)(kg << 1) * N) : 0u;
        const unsigned short sc16_hi = m_hi ? ld_cs_u16(sn + (size_t)((kg << 1) + 1u) * N) : 0u;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned int m16 = (half == 0) ? m_lo : m_hi;
            if (!m16) continue;
            const float2 sf = e4m3x2_to_float2((half == 0) ? sc16_lo : sc16_hi);
            const unsigned int h_off = (unsigned int)half * 16u;

            if constexpr (R <= 8) {
                float blk0[R], blk1[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) blk0[r] = blk1[r] = 0.f;
                auto accum_blk = [&](unsigned int b, unsigned char wb) {
                    const float2 wf = e2m1x2_to_float2(wb);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                        blk0[r] = fmaf(xk, wf.x, blk0[r]);
                        blk1[r] = fmaf(xk, wf.y, blk1[r]);
                    }
                };
                while (m16) {
                    const unsigned int nbits = (unsigned int)__popc(m16);
                    if (nbits >= 4u) {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b1 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b2 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b3 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        const unsigned char w1 = ld_cs_u8(wn + (size_t)(k_base + b1) * nh);
                        const unsigned char w2 = ld_cs_u8(wn + (size_t)(k_base + b2) * nh);
                        const unsigned char w3 = ld_cs_u8(wn + (size_t)(k_base + b3) * nh);
                        accum_blk(b0, w0); accum_blk(b1, w1); accum_blk(b2, w2); accum_blk(b3, w3);
                    } else if (nbits == 3u) {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b1 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b2 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 = 0u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        const unsigned char w1 = ld_cs_u8(wn + (size_t)(k_base + b1) * nh);
                        const unsigned char w2 = ld_cs_u8(wn + (size_t)(k_base + b2) * nh);
                        accum_blk(b0, w0); accum_blk(b1, w1); accum_blk(b2, w2);
                    } else if (nbits == 2u) {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b1 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 = 0u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        const unsigned char w1 = ld_cs_u8(wn + (size_t)(k_base + b1) * nh);
                        accum_blk(b0, w0); accum_blk(b1, w1);
                    } else {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 = 0u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        accum_blk(b0, w0);
                    }
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc0[r] = fmaf(blk0[r], sf.x, acc0[r]);
                    acc1[r] = fmaf(blk1[r], sf.y, acc1[r]);
                }
            } else {
                auto accum_dir = [&](unsigned int b, unsigned char wb) {
                    float2 wf = e2m1x2_to_float2(wb);
                    wf.x *= sf.x;
                    wf.y *= sf.y;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                        acc0[r] = fmaf(xk, wf.x, acc0[r]);
                        acc1[r] = fmaf(xk, wf.y, acc1[r]);
                    }
                };
                while (m16) {
                    const unsigned int nbits = (unsigned int)__popc(m16);
                    if (nbits >= 4u) {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b1 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b2 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b3 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        const unsigned char w1 = ld_cs_u8(wn + (size_t)(k_base + b1) * nh);
                        const unsigned char w2 = ld_cs_u8(wn + (size_t)(k_base + b2) * nh);
                        const unsigned char w3 = ld_cs_u8(wn + (size_t)(k_base + b3) * nh);
                        accum_dir(b0, w0); accum_dir(b1, w1); accum_dir(b2, w2); accum_dir(b3, w3);
                    } else if (nbits == 3u) {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b1 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b2 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 = 0u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        const unsigned char w1 = ld_cs_u8(wn + (size_t)(k_base + b1) * nh);
                        const unsigned char w2 = ld_cs_u8(wn + (size_t)(k_base + b2) * nh);
                        accum_dir(b0, w0); accum_dir(b1, w1); accum_dir(b2, w2);
                    } else if (nbits == 2u) {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 &= m16 - 1u;
                        const unsigned int b1 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 = 0u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        const unsigned char w1 = ld_cs_u8(wn + (size_t)(k_base + b1) * nh);
                        accum_dir(b0, w0); accum_dir(b1, w1);
                    } else {
                        const unsigned int b0 = h_off + ((unsigned int)__ffs((int)m16) - 1u); m16 = 0u;
                        const unsigned char w0 = ld_cs_u8(wn + (size_t)(k_base + b0) * nh);
                        accum_dir(b0, w0);
                    }
                }
            }
        }
    }

    __shared__ float s_red[8][32][2];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if ((unsigned int)r < M) {
            if (r > 0) __syncthreads();
            s_red[warp][lane][0] = acc0[r];
            s_red[warp][lane][1] = acc1[r];
            __syncthreads();
            if (warp == 0u) {
                const float v0 = (s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0]
                                + s_red[4][lane][0] + s_red[5][lane][0] + s_red[6][lane][0] + s_red[7][lane][0]) * scale2;
                const float v1 = (s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1]
                                + s_red[4][lane][1] + s_red[5][lane][1] + s_red[6][lane][1] + s_red[7][lane][1]) * scale2;
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r * N + n0) =
                    __floats2bfloat162_rn(v0, v1);
            }
        }
    }
}
} // namespace nano_sparse_ffn_ns

extern "C" __global__ void __launch_bounds__(256, 6) nano_nvfp4_sparse_w2_m1(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, float scale2, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::nvfp4_sparse_w2_body<1>(x, w_col, s_col, scale2, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_nvfp4_sparse_w2_m4(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, float scale2, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::nvfp4_sparse_w2_body<4>(x, w_col, s_col, scale2, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_nvfp4_sparse_w2_m8(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, float scale2, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::nvfp4_sparse_w2_body<8>(x, w_col, s_col, scale2, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_nvfp4_sparse_w2_m16(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, float scale2, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::nvfp4_sparse_w2_body<16>(x, w_col, s_col, scale2, out, M, N, K);
}
