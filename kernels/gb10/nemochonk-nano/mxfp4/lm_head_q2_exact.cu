// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Enntity/atlas a4409fd69, Qwen3.8-Flash-Next's Q2 LM head.
// Nano scores one 262144 x 3072 vocabulary. Affine codes per 32 features
// screen candidates on tensor cores. Only the retained candidates receive
// full scoring against the original weights, so selection is approximate.
// Strict mode bypasses this module and evaluates the whole vocabulary.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#ifndef ATLAS_Q2_HEAD_WIDTH
#define ATLAS_Q2_HEAD_WIDTH 3072
#endif

static constexpr unsigned Q2_CAND_STRIDE = 2048u;
static constexpr unsigned Q2_BUCKET0_CAP = 512u;
static constexpr unsigned Q2_BUCKET1_CAP = 1536u;
static constexpr float Q2_MARGIN_HI = 4.0f;
static constexpr float Q2_MARGIN_LO = 8.5f;
static constexpr unsigned Q2_OVERFLOW_SENTINEL = 0xFFFFFFFFu;

__device__ __forceinline__ int q2_float_to_ordered(float f) {
    int bits = __float_as_int(f);
    return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float q2_ordered_to_float(int u) {
    return __int_as_float((u >= 0) ? u : (u ^ 0x7FFFFFFF));
}

__device__ __forceinline__ unsigned q2_deq2(unsigned nib4, __half2 sc, __half2 mn) {
    // Zero-SMEM register LUT: upper FP16 bytes for {0.0, 1.0, 2.0, 3.0} are {0x00, 0x3C, 0x40, 0x42}.
    const unsigned lo = (0x42403C00u >> ((nib4 & 3u) << 3)) & 0xFFu;
    const unsigned hi = (0x42403C00u >> (((nib4 >> 2) & 3u) << 3)) & 0xFFu;
    const unsigned raw = (lo << 8) | (hi << 24);
    const __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&raw), sc, mn);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void q2_mma_f16(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Grid: (ceil(N / 16), K / 64, 1), Block: (32, 1, 1).
// Quantizes one 16-row x 64-col tile (G=64 -> halves scale DRAM/VRAM vs G=32!) into
// warp-coalesced m16n8k16 layout:
//   codes[(tile * G32 + 2*grp + h) * 32 + lane]  (32 lanes x 4 B = 128 B contiguous)
//   scales[(tile * G64 + grp) * 16 + row]        (16 rows x 4 B = 64 B contiguous)
extern "C" __global__ void lm_head_q2_quantize(
    const __nv_bfloat16* __restrict__ W,
    uint32_t* __restrict__ codes,
    __half2* __restrict__ scales,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned grp = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned G64 = K >> 6;
    const unsigned G32 = K >> 5;
    if (grp >= G64) return;

    __shared__ uint8_t s_c[2][16][32];
    const size_t sc_base = ((size_t)tile * G64 + grp) * 16u;

    for (unsigned r = 0u; r < 16u; ++r) {
        const unsigned n = tile * 16u + r;
        float v0 = 0.0f, v1 = 0.0f;
        if (n < N) {
            v0 = __bfloat162float(W[(size_t)n * K + grp * 64u + lane]);
            v1 = __bfloat162float(W[(size_t)n * K + grp * 64u + 32u + lane]);
        }
        float mn = fminf(v0, v1), mx = fmaxf(v0, v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float span = mx - mn;
        const float scale = (n < N) ? (span * (1.0f / 3.0f)) : 0.0f;
        const float mn_out = (n < N) ? mn : 0.0f;
        const float inv = (n < N && span > 1e-12f) ? (3.0f / span) : 0.0f;
        int c0 = __float2int_rn((v0 - mn) * inv);
        int c1 = __float2int_rn((v1 - mn) * inv);
        c0 = (n < N) ? (c0 < 0 ? 0 : (c0 > 3 ? 3 : c0)) : 0;
        c1 = (n < N) ? (c1 < 0 ? 0 : (c1 > 3 ? 3 : c1)) : 0;
        s_c[0][r][lane] = static_cast<uint8_t>(c0);
        s_c[1][r][lane] = static_cast<uint8_t>(c1);
        if (lane == 0u) {
            scales[sc_base + r] = __floats2half2_rn(scale, mn_out);
        }
    }
    __syncwarp();

    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned k0 = 2u * q;
    const unsigned k1 = 2u * q + 8u;
    const unsigned k2 = 16u + 2u * q;
    const unsigned k3 = 16u + 2u * q + 8u;

    #pragma unroll
    for (unsigned h = 0u; h < 2u; ++h) {
        uint32_t packed = 0u;
        packed |= static_cast<uint32_t>(s_c[h][g][k0]) << 0u;
        packed |= static_cast<uint32_t>(s_c[h][g][k0 + 1u]) << 2u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k0]) << 4u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k0 + 1u]) << 6u;
        packed |= static_cast<uint32_t>(s_c[h][g][k1]) << 8u;
        packed |= static_cast<uint32_t>(s_c[h][g][k1 + 1u]) << 10u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k1]) << 12u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k1 + 1u]) << 14u;
        packed |= static_cast<uint32_t>(s_c[h][g][k2]) << 16u;
        packed |= static_cast<uint32_t>(s_c[h][g][k2 + 1u]) << 18u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k2]) << 20u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k2 + 1u]) << 22u;
        packed |= static_cast<uint32_t>(s_c[h][g][k3]) << 24u;
        packed |= static_cast<uint32_t>(s_c[h][g][k3 + 1u]) << 26u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k3]) << 28u;
        packed |= static_cast<uint32_t>(s_c[h][g + 8u][k3 + 1u]) << 30u;
        codes[((size_t)tile * G32 + grp * 2u + h) * 32u + lane] = packed;
    }
}

// Grid: (1, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void lm_head_q2_init(
    int* __restrict__ row_max,
    unsigned* __restrict__ cand_count,
    const unsigned rows
) {
    const unsigned r = threadIdx.x;
    if (r < rows) {
        row_max[r] = q2_float_to_ordered(-1e30f);
        cand_count[2u * r] = 0u;
        cand_count[2u * r + 1u] = 0u;
    }
}

// FP16 tensor-core Q2 screening body for NT in {1, 2, 3, 4} (rows <= 8*NT).
// Grid: (ceil(NTILES / 8), 1, 1), Block: (256, 1, 1) -> 128 vocab rows / CTA.
template <unsigned NT>
__device__ __forceinline__ void lm_head_q2_screen_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;  // 512 + 8 padding -> zero SMEM bank conflicts
    __shared__ __align__(16) __half s_x[RCAP][XSTRIDE];
    __shared__ float s_bmax[RCAP][8];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G32 = K >> 5;
    const unsigned G64 = K >> 6;
    const unsigned n_steps = K >> 9;  // K / 512

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;  // 8 BF16s per uint4 x 64 = 512
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned g0 = step * 16u;
        const unsigned gs0 = step * 8u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 dst_h = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                __half2* hb = reinterpret_cast<__half2*>(&dst_h);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float2 f = __bfloat1622float2(xb[m]);
                    hb[m] = __floats2half2_rn(f.x, f.y);
                }
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = dst_h;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint32_t* c_ptr = codes + ((size_t)tile * G32 + g0) * 32u + lane;
            const __half2* s_ptr = scales + ((size_t)tile * G64 + gs0) * 16u;
            uint32_t w0 = __ldcs(c_ptr);
            uint32_t w1 = __ldcs(c_ptr + 32u);
            __half2 s0 = __ldcs(s_ptr + g);
            __half2 s1 = __ldcs(s_ptr + g + 8u);
            #pragma unroll
            for (unsigned lg64 = 0u; lg64 < 8u; ++lg64) {
                uint32_t w0n = 0u, w1n = 0u;
                __half2 s0n = s0, s1n = s1;
                if (lg64 + 1u < 8u) {
                    w0n = __ldcs(c_ptr + (size_t)(2u * (lg64 + 1u)) * 32u);
                    w1n = __ldcs(c_ptr + (size_t)(2u * (lg64 + 1u) + 1u) * 32u);
                    s0n = __ldcs(s_ptr + (size_t)(lg64 + 1u) * 16u + g);
                    s1n = __ldcs(s_ptr + (size_t)(lg64 + 1u) * 16u + g + 8u);
                }
                const __half2 sc0 = __low2half2(s0);
                const __half2 mn0 = __high2half2(s0);
                const __half2 sc1 = __low2half2(s1);
                const __half2 mn1 = __high2half2(s1);

                const uint32_t ws[2] = {w0, w1};
                #pragma unroll
                for (unsigned sub = 0u; sub < 2u; ++sub) {
                    const uint32_t w = ws[sub];
                    #pragma unroll
                    for (unsigned half_k = 0u; half_k < 2u; ++half_k) {
                        const unsigned wh = (half_k == 0u) ? w : (w >> 16u);
                        const unsigned a[4] = {
                            q2_deq2(wh & 0xFu, sc0, mn0),
                            q2_deq2((wh >> 4u) & 0xFu, sc1, mn1),
                            q2_deq2((wh >> 8u) & 0xFu, sc0, mn0),
                            q2_deq2((wh >> 12u) & 0xFu, sc1, mn1),
                        };
                        const unsigned ks = (lg64 * 2u + sub) * 32u + half_k * 16u;
                        #pragma unroll
                        for (unsigned nt = 0u; nt < NT; ++nt) {
                            const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                            const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                            q2_mma_f16(acc[nt], a, b0, b1);
                        }
                    }
                }
                w0 = w0n;
                w1 = w1n;
                s0 = s0n;
                s1 = s1n;
            }
        }
        __syncthreads();
    }

    const unsigned n0 = tile * 16u + g;
    const unsigned n1 = n0 + 8u;
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        float m0 = -1e30f, m1 = -1e30f;
        if (n0 < N) {
            if (r0 < rows) {
                out[(size_t)r0 * pitch + n0] = __float2bfloat16(acc[nt][0]);
                m0 = fmaxf(m0, acc[nt][0]);
            }
            if (r1 < rows) {
                out[(size_t)r1 * pitch + n0] = __float2bfloat16(acc[nt][1]);
                m1 = fmaxf(m1, acc[nt][1]);
            }
        }
        if (n1 < N) {
            if (r0 < rows) {
                out[(size_t)r0 * pitch + n1] = __float2bfloat16(acc[nt][2]);
                m0 = fmaxf(m0, acc[nt][2]);
            }
            if (r1 < rows) {
                out[(size_t)r1 * pitch + n1] = __float2bfloat16(acc[nt][3]);
                m1 = fmaxf(m1, acc[nt][3]);
            }
        }
        // Reduce across g = 0..7 (lane bits 2..4 -> XOR masks 4, 8, 16) keeping q fixed.
        #pragma unroll
        for (unsigned off = 4u; off <= 16u; off <<= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
        }
        if (g == 0u) {
            s_bmax[r0][warp] = m0;
            s_bmax[r1][warp] = m1;
        }
    }
    __syncthreads();
    if (tid < rows) {
        float bmax = -1e30f;
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) bmax = fmaxf(bmax, s_bmax[tid][w]);
        atomicMax(&row_max[tid], q2_float_to_ordered(bmax));
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_q2_screen_8(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch
) {
    lm_head_q2_screen_tc<1>(X, codes, scales, out, row_max, rows, N, K, pitch);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_screen_16(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch
) {
    lm_head_q2_screen_tc<2>(X, codes, scales, out, row_max, rows, N, K, pitch);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_screen(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ row_max,
    const unsigned rows,
    const unsigned N,
    const unsigned K,
    const unsigned pitch
) {
    if (rows <= 8u) {
        lm_head_q2_screen_tc<1>(X, codes, scales, out, row_max, rows, N, K, pitch);
    } else if (rows <= 16u) {
        lm_head_q2_screen_tc<2>(X, codes, scales, out, row_max, rows, N, K, pitch);
    } else if (rows <= 24u) {
        lm_head_q2_screen_tc<3>(X, codes, scales, out, row_max, rows, N, K, pitch);
    } else {
        lm_head_q2_screen_tc<4>(X, codes, scales, out, row_max, rows, N, K, pitch);
    }
}

// Grid: (ceil(N / 2048), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_q2_filter(
    const __nv_bfloat16* __restrict__ out,
    const int* __restrict__ row_max,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N,
    const unsigned pitch
) {
    const unsigned r = blockIdx.y;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    const float mx = q2_ordered_to_float(row_max[r]);
    const float t_hi = mx - Q2_MARGIN_HI;
    const float t_lo = mx - Q2_MARGIN_LO;
    const __nv_bfloat16* row_ptr = out + (size_t)r * pitch;

    auto check = [&](unsigned n, float v) {
        if (v >= t_hi) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < Q2_BUCKET0_CAP) cand_ids[(size_t)r * Q2_CAND_STRIDE + idx] = n;
        } else if (v >= t_lo) {
            const unsigned idx = atomicAdd(&cand_count[2u * r + 1u], 1u);
            if (idx < Q2_BUCKET1_CAP) {
                cand_ids[(size_t)r * Q2_CAND_STRIDE + Q2_BUCKET0_CAP + idx] = n;
            }
        }
    };

    if (base + 8u <= N && ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u)) {
        const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (unsigned i = 0u; i < 4u; ++i) {
            const float2 f = __bfloat1622float2(b[i]);
            check(base + 2u * i, f.x);
            check(base + 2u * i + 1u, f.y);
        }
    } else {
        for (unsigned i = 0u; base + i < N && i < 8u; ++i) {
            check(base + i, __bfloat162float(row_ptr[base + i]));
        }
    }
}

// Marks any Q2 row whose primary bucket overflowed (>512) or had non-finite max
// so lm_head_cert_q4_overflow_* falls back to exact full-vocab BF16 in-graph.
// Grid: (1, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void lm_head_q2_check_overflow(
    const int* __restrict__ row_max,
    unsigned* __restrict__ cand_count,
    const unsigned rows
) {
    const unsigned r = threadIdx.x;
    if (r < rows) {
        const float mx = q2_ordered_to_float(row_max[r]);
        const unsigned c0 = cand_count[2u * r];
        if (!isfinite(mx) || c0 == 0u || c0 > Q2_BUCKET0_CAP) {
            cand_count[2u * r] = Q2_CAND_STRIDE + 1u;
            cand_count[2u * r + 1u] = Q2_OVERFLOW_SENTINEL;
        }
    }
}

// Draft-only bounded top-64 candidate filter (32 primary + 32 secondary).
// Target verification is always exact; capping draft rescore to <=64 rows cuts
// BF16 output.weight refine traffic by up to 32x per draft step.
static constexpr unsigned Q2_DRAFT_B0_CAP = 32u;
static constexpr unsigned Q2_DRAFT_B1_CAP = 32u;
static constexpr float Q2_DRAFT_MARGIN_HI = 2.0f;
static constexpr float Q2_DRAFT_MARGIN_LO = 5.0f;

extern "C" __global__ void lm_head_q2_filter_draft(
    const __nv_bfloat16* __restrict__ out,
    const int* __restrict__ row_max,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N,
    const unsigned pitch
) {
    const unsigned r = blockIdx.y;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    const float mx = q2_ordered_to_float(row_max[r]);
    const float t_hi = mx - Q2_DRAFT_MARGIN_HI;
    const float t_lo = mx - Q2_DRAFT_MARGIN_LO;
    const __nv_bfloat16* row_ptr = out + (size_t)r * pitch;

    auto check = [&](unsigned n, float v) {
        if (v >= t_hi) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < Q2_DRAFT_B0_CAP) cand_ids[(size_t)r * Q2_CAND_STRIDE + idx] = n;
        } else if (v >= t_lo) {
            const unsigned idx = atomicAdd(&cand_count[2u * r + 1u], 1u);
            if (idx < Q2_DRAFT_B1_CAP) {
                cand_ids[(size_t)r * Q2_CAND_STRIDE + Q2_BUCKET0_CAP + idx] = n;
            }
        }
    };

    if (base + 8u <= N && ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u)) {
        const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (unsigned i = 0u; i < 4u; ++i) {
            const float2 f = __bfloat1622float2(b[i]);
            check(base + 2u * i, f.x);
            check(base + 2u * i + 1u, f.y);
        }
    } else {
        for (unsigned i = 0u; base + i < N && i < 8u; ++i) {
            check(base + i, __bfloat162float(row_ptr[base + i]));
        }
    }
}

// Draft-only O(1) exact top-64 selector: 16 CTAs with interleaved coalesced uint4 scan
// each extract their exact top-4 candidates (64 total), zero atomics, never drops argmax.
// Grid: (16, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_q2_top64_draft(
    const __nv_bfloat16* __restrict__ out,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N,
    const unsigned pitch
) {
    const unsigned r = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const __nv_bfloat16* row_ptr = out + (size_t)r * pitch;

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    unsigned ti[4] = {0u, 0u, 0u, 0u};

    auto push = [&](float v, unsigned idx) {
        if (v > tv[3]) {
            int p = 3;
            while (p > 0 && v > tv[p - 1]) {
                tv[p] = tv[p - 1];
                ti[p] = ti[p - 1];
                --p;
            }
            tv[p] = v;
            ti[p] = idx;
        }
    };

    const unsigned stride = gridDim.x * 2048u;
    for (unsigned base = blockIdx.x * 2048u + tid * 8u; base < N; base += stride) {
        if (base + 8u <= N) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + base);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) {
                const float2 f = __bfloat1622float2(b[i]);
                push(f.x, base + 2u * i);
                push(f.y, base + 2u * i + 1u);
            }
        } else {
            for (unsigned i = 0u; base + i < N && i < 8u; ++i) {
                push(__bfloat162float(row_ptr[base + i]), base + i);
            }
        }
    }

    __shared__ float s_val[8];
    __shared__ unsigned s_id[8];
    __shared__ unsigned s_tid[8];
    __shared__ unsigned s_win_tid;

    unsigned ptr = 0u;
    #pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
        float mv = (ptr < 4u) ? tv[ptr] : -1e30f;
        unsigned mi = (ptr < 4u) ? ti[ptr] : 0u;
        unsigned mt = tid;
        #pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, mi, off);
            const unsigned ot = __shfl_xor_sync(0xffffffffu, mt, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
                mt = ot;
            }
        }
        if (lane == 0u) {
            s_val[warp] = mv;
            s_id[warp] = mi;
            s_tid[warp] = mt;
        }
        __syncthreads();
        if (warp == 0u) {
            float bv = (lane < 8u) ? s_val[lane] : -1e30f;
            unsigned bi = (lane < 8u) ? s_id[lane] : 0u;
            unsigned bt = (lane < 8u) ? s_tid[lane] : 0u;
            #pragma unroll
            for (unsigned off = 4u; off > 0u; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const unsigned ot = __shfl_xor_sync(0xffffffffu, bt, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0u) {
                cand_ids[(size_t)r * Q2_CAND_STRIDE + blockIdx.x * 4u + k] = bi;
                s_win_tid = bt;
            }
        }
        __syncthreads();
        if (tid == s_win_tid) ++ptr;
    }

    if (blockIdx.x == 0u && tid == 0u) {
        cand_count[2u * r] = gridDim.x * 4u;
        cand_count[2u * r + 1u] = 0u;
    }
}

// Grid: (64, rows, 1), Block: (256, 1, 1).
// Exact FP32->BF16 dot product on every candidate column from unmodified BF16 W.
extern "C" __global__ void __launch_bounds__(256, 2) lm_head_q2_refine_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const unsigned* __restrict__ cand_count,
    const unsigned* __restrict__ cand_ids,
    __nv_bfloat16* __restrict__ out,
    const unsigned K,
    const unsigned pitch
) {
    const unsigned r = blockIdx.y;
    const unsigned c0 = min(cand_count[2u * r], Q2_BUCKET0_CAP);
    const unsigned c1 = min(cand_count[2u * r + 1u], Q2_BUCKET1_CAP);
    const unsigned tot = c0 + c1;
    if (tot == 0u) return;

    __shared__ __align__(16) __nv_bfloat16 s_x[ATLAS_Q2_HEAD_WIDTH];
    const unsigned tid = threadIdx.x;
    const unsigned k_u4 = K >> 3;
    for (unsigned idx = tid; idx < k_u4; idx += 256u) {
        *reinterpret_cast<uint4*>(&s_x[idx * 8u]) =
            *reinterpret_cast<const uint4*>(X + (size_t)r * K + idx * 8u);
    }
    __syncthreads();

    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned stride_warps = gridDim.x * 8u;

    for (unsigned idx = blockIdx.x * 8u + warp; idx < tot; idx += stride_warps) {
        const unsigned n = (idx < c0)
            ? cand_ids[(size_t)r * Q2_CAND_STRIDE + idx]
            : cand_ids[(size_t)r * Q2_CAND_STRIDE + Q2_BUCKET0_CAP + (idx - c0)];
        const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)n * K);
        const uint4* xrow = reinterpret_cast<const uint4*>(s_x);
        float sum = 0.0f;
        for (unsigned j = lane; j < k_u4; j += 32u) {
            const uint4 wv = __ldcs(&wrow[j]);
            const uint4 xv = xrow[j];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 wf = __bfloat1622float2(wb[m]);
                const float2 xf = __bfloat1622float2(xb[m]);
                sum = fmaf(wf.x, xf.x, sum);
                sum = fmaf(wf.y, xf.y, sum);
            }
        }
        #pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0u) {
            out[(size_t)r * pitch + n] = __float2bfloat16(sum);
        }
    }
}
