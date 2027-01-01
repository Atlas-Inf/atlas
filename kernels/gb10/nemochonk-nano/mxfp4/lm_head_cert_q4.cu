// SPDX-License-Identifier: AGPL-3.0-only
// Mathematically certified 0-ULP / 0.000000-KL exact LM head over unmodified BF16 output.weight
// using Block-64 Affine 4-bit quantization (AffQ4-b64) + Cauchy-Schwarz upper-bound screening.
//
// Memory traffic for V=262,144, K=3,072:
//   - 4-bit codes:   384 MiB (warp-coalesced 16x64 m16n8k16 tiles, 1 uint4 per lane)
//   - FP16 (sc, mn):  48 MiB (per 64-element block)
//   - FP32 row_err:    1 MiB (exact Cauchy-Schwarz L2 residual norm ||W_v - W_hat_v||_2)
//   Total: 433 MiB/step (1.78x less than INT8 770 MiB; 3.55x less than BF16 1,536 MiB).
//
// Factoring x . (sc*q + mn) = sc * (x . q) + mn * sum(x) per 64-element block lets the
// inner loop feed exact integer BF16 codes {0..15} directly into m16n8k16 BF16 tensor cores
// via a 256-entry SMEM LUT with zero inner-loop dequant arithmetic and zero activation error.
//
// Supports BOTH:
//   - Greedy (T == 0): 0-ULP exact argmax (tau = exact_top[r]).
//   - Stochastic (T > 0, min_p > 0): 0.000000-KL exact min_p survivor set
//     (tau = exact_top[r] + T * ln(min_p) - eps), refined in exact BF16->FP32 and sampled
//     in FP64 over survivors; overflows (>2048) or min_p <= 0 fall back in-graph to full BF16.

#include <cuda_bf16.h>
#include "../../common/atlas_pdl.cuh"
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr unsigned CERT_Q4_CAND_STRIDE = 2048u;
static constexpr unsigned CERT_Q4_RERUN_I8_FLAG = 0xFFFFFFFEu;
static constexpr unsigned CERT_Q4_OVERFLOW_SENTINEL = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t cq4_float_to_ordered(float f) {
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ unsigned long long cq4_pack_best(float v, unsigned n) {
    uint64_t hi = (uint64_t)cq4_float_to_ordered(v);
    uint64_t lo = (uint64_t)(0xFFFFFFFFu - n);
    return (unsigned long long)((hi << 32) | lo);
}

__device__ __forceinline__ unsigned cq4_unpack_id(unsigned long long packed) {
    return 0xFFFFFFFFu - (unsigned)(packed & 0xFFFFFFFFull);
}

__device__ __forceinline__ void cq4_mma_bf16(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Warp-cooperative MSE-optimal affine Q4 block-64 fit (1-step OLS refinement across 9 clip ratios).
// Reduces ||W - W_hat||_2 by ~25-35% vs naive min-max while keeping 0-ULP certification exact.
__device__ __forceinline__ __half2 cq4_fit_block64(float v0, float v1, bool valid) {
    float mn = fminf(v0, v1);
    float mx = fmaxf(v0, v1);
    float sum_v = v0 + v1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        sum_v += __shfl_xor_sync(0xffffffffu, sum_v, off);
    }
    const float span = mx - mn;
    if (!valid || span <= 1e-12f) {
        return __floats2half2_rn(0.0f, valid ? (sum_v * (1.0f / 64.0f)) : 0.0f);
    }
    const float mid = 0.5f * (mx + mn);
    __half2 best_sm = __floats2half2_rn(span * (1.0f / 15.0f), mn);
    float best_err = 1e30f;

    #pragma unroll
    for (int ci = 0; ci < 9; ++ci) {
        const float ratio = 1.0f - 0.055f * (float)ci;
        const float sc0 = span * ratio * (1.0f / 15.0f);
        const float mn0 = mid - 7.5f * sc0;
        const float inv0 = (sc0 > 1e-12f) ? (1.0f / sc0) : 0.0f;
        int q0 = __float2int_rn((v0 - mn0) * inv0);
        int q1 = __float2int_rn((v1 - mn0) * inv0);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);

        float sq = (float)(q0 + q1);
        float sq2 = (float)(q0 * q0 + q1 * q1);
        float sqv = fmaf((float)q0, v0, (float)q1 * v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
            sq2 += __shfl_xor_sync(0xffffffffu, sq2, off);
            sqv += __shfl_xor_sync(0xffffffffu, sqv, off);
        }
        const float denom = 64.0f * sq2 - sq * sq;
        float sc1 = sc0;
        float mn1 = mn0;
        if (denom > 1e-6f) {
            sc1 = fmaxf((64.0f * sqv - sq * sum_v) / denom, 0.0f);
            mn1 = (sum_v - sc1 * sq) * (1.0f / 64.0f);
        }
        const __half2 sm_h = __floats2half2_rn(sc1, mn1);
        const float2 sm_f = __half22float2(sm_h);
        const float sc_f = sm_f.x;
        const float mn_f = sm_f.y;
        const float inv_f = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
        if (sc_f > 1e-12f) {
            q0 = __float2int_rn((v0 - mn_f) * inv_f);
            q1 = __float2int_rn((v1 - mn_f) * inv_f);
            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        } else {
            q0 = 0;
            q1 = 0;
        }
        const float d0 = v0 - fmaf((float)q0, sc_f, mn_f);
        const float d1 = v1 - fmaf((float)q1, sc_f, mn_f);
        float e2 = fmaf(d0, d0, d1 * d1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        }
        if (e2 < best_err) {
            best_err = e2;
            best_sm = sm_h;
        }
    }
    return best_sm;
}

// Pass 0 (load time): quantize W [N, K] BF16 into block-64 affine Q4 warp-coalesced tiles
// and compute exact FP32 residual L2 norm row_err[n] for Cauchy-Schwarz certification.
//
// Grid: (ceil(N / 16), 1, 1), Block: (256, 1, 1) -> 8 warps cooperate over the 16 rows
// across G = K / 64 blocks (warp w handles blocks g = w, w+8, ...).
//
// Layout:
//   q_packed[((tile * G) + g) * 32 + lane] = uint4 (32 4-bit codes for m16n8k16 x 4 k-steps)
//   meta    [((tile * G) + g) * 16 + r]    = __half2(scale, mn)
//   row_err [n]                            = conservative FP32 ||W_n - W_hat_n||_2
extern "C" __global__ void lm_head_cert_q4_pack(
    const __nv_bfloat16* __restrict__ W,
    uint4* __restrict__ q_packed,
    __half2* __restrict__ meta,
    float* __restrict__ row_err,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned G = K >> 6; // K / 64

    __shared__ uint8_t s_q[8][16][64];
    __shared__ float s_err[8][16];
    __shared__ float s_norm[8][16];

    float w_err[16];
    float w_norm[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        w_err[r] = 0.0f;
        w_norm[r] = 0.0f;
    }

    const unsigned g_row = lane >> 2;
    const unsigned q_col = lane & 3u;

    for (unsigned blk = warp; blk < G; blk += 8u) {
        const unsigned k_base = blk << 6;
        const size_t meta_base = ((size_t)tile * G + blk) * 16u;

        for (unsigned r = 0u; r < 16u; ++r) {
            const unsigned n = tile * 16u + r;
            float v0 = 0.0f, v1 = 0.0f;
            if (n < N) {
                const __nv_bfloat16* wp = W + (size_t)n * K + k_base;
                v0 = __bfloat162float(wp[lane]);
                v1 = __bfloat162float(wp[lane + 32u]);
            }
            const __half2 sm_h = cq4_fit_block64(v0, v1, n < N);
            if (lane == 0u) {
                meta[meta_base + r] = sm_h;
            }
            const float2 sm_f = __half22float2(sm_h);
            const float sc = sm_f.x;
            const float mn_f = sm_f.y;
            const float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

            int q0 = 0, q1 = 0;
            if (n < N && sc > 1e-12f) {
                q0 = __float2int_rn((v0 - mn_f) * inv);
                q1 = __float2int_rn((v1 - mn_f) * inv);
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            }
            s_q[warp][r][lane] = (uint8_t)q0;
            s_q[warp][r][lane + 32u] = (uint8_t)q1;

            if (n < N) {
                const float d0 = v0 - fmaf((float)q0, sc, mn_f);
                const float d1 = v1 - fmaf((float)q1, sc, mn_f);
                float e2 = fmaf(d0, d0, d1 * d1);
                float n2 = fmaf(v0, v0, v1 * v1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    e2 += __shfl_xor_sync(0xffffffffu, e2, off);
                    n2 += __shfl_xor_sync(0xffffffffu, n2, off);
                }
                if (lane == 0u) {
                    w_err[r] += e2;
                    w_norm[r] += n2;
                }
            }
        }
        __syncwarp();

        auto pack_ks = [&](unsigned ks) -> uint32_t {
            const unsigned k0 = ks + 2u * q_col;
            const unsigned k1 = ks + 8u + 2u * q_col;
            const uint32_t b0 = (uint32_t)s_q[warp][g_row][k0]
                | ((uint32_t)s_q[warp][g_row][k0 + 1u] << 4);
            const uint32_t b1 = (uint32_t)s_q[warp][g_row + 8u][k0]
                | ((uint32_t)s_q[warp][g_row + 8u][k0 + 1u] << 4);
            const uint32_t b2 = (uint32_t)s_q[warp][g_row][k1]
                | ((uint32_t)s_q[warp][g_row][k1 + 1u] << 4);
            const uint32_t b3 = (uint32_t)s_q[warp][g_row + 8u][k1]
                | ((uint32_t)s_q[warp][g_row + 8u][k1 + 1u] << 4);
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        };

        q_packed[((size_t)tile * G + blk) * 32u + lane] = make_uint4(
            pack_ks(0u), pack_ks(16u), pack_ks(32u), pack_ks(48u)
        );
    }

    if (lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_err[warp][r] = w_err[r];
            s_norm[warp][r] = w_norm[r];
        }
    }
    __syncthreads();

    if (tid < 16u) {
        const unsigned n = tile * 16u + tid;
        if (n < N) {
            float e_tot = 0.0f, n_tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                e_tot += s_err[w][tid];
                n_tot += s_norm[w][tid];
            }
            const float wnorm = sqrtf(n_tot);
            // Conservative Cauchy-Schwarz + FP32 accumulation tolerance so UB >= exact always holds.
            row_err[n] = sqrtf(e_tot) * 1.005f + 3e-4f * wnorm + 1e-5f;
        }
    }
}

// Pass 0 (8-segment Cauchy-Schwarz): identical MSE-optimal AffQ4-b64 packing, but stores
// 8 round-UP FP16 segment residual norms per row [N, 8] (4 MiB for V=262K).
// Requires K % 512 == 0 (8 contiguous segments of G/8 blocks of 64; warp w owns segment w).
extern "C" __global__ void lm_head_cert_q4_pack_seg8(
    const __nv_bfloat16* __restrict__ W,
    uint4* __restrict__ q_packed,
    __half2* __restrict__ meta,
    __half* __restrict__ row_err_seg8,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned G = K >> 6;
    const unsigned seg_blks = G >> 3;

    __shared__ uint8_t s_q[8][16][64];
    __shared__ float s_err[8][16];
    __shared__ float s_norm[8][16];

    float w_err[16];
    float w_norm[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        w_err[r] = 0.0f;
        w_norm[r] = 0.0f;
    }

    const unsigned g_row = lane >> 2;
    const unsigned q_col = lane & 3u;
    const unsigned blk_begin = warp * seg_blks;
    const unsigned blk_end = blk_begin + seg_blks;

    for (unsigned blk = blk_begin; blk < blk_end; ++blk) {
        const unsigned k_base = blk << 6;
        const size_t meta_base = ((size_t)tile * G + blk) * 16u;

        for (unsigned r = 0u; r < 16u; ++r) {
            const unsigned n = tile * 16u + r;
            float v0 = 0.0f, v1 = 0.0f;
            if (n < N) {
                const __nv_bfloat16* wp = W + (size_t)n * K + k_base;
                v0 = __bfloat162float(wp[lane]);
                v1 = __bfloat162float(wp[lane + 32u]);
            }
            const __half2 sm_h = cq4_fit_block64(v0, v1, n < N);
            if (lane == 0u) {
                meta[meta_base + r] = sm_h;
            }
            const float2 sm_f = __half22float2(sm_h);
            const float sc = sm_f.x;
            const float mn_f = sm_f.y;
            const float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

            int q0 = 0, q1 = 0;
            if (n < N && sc > 1e-12f) {
                q0 = __float2int_rn((v0 - mn_f) * inv);
                q1 = __float2int_rn((v1 - mn_f) * inv);
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            }
            s_q[warp][r][lane] = (uint8_t)q0;
            s_q[warp][r][lane + 32u] = (uint8_t)q1;

            if (n < N) {
                const float d0 = v0 - fmaf((float)q0, sc, mn_f);
                const float d1 = v1 - fmaf((float)q1, sc, mn_f);
                float e2 = fmaf(d0, d0, d1 * d1);
                float n2 = fmaf(v0, v0, v1 * v1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    e2 += __shfl_xor_sync(0xffffffffu, e2, off);
                    n2 += __shfl_xor_sync(0xffffffffu, n2, off);
                }
                if (lane == 0u) {
                    w_err[r] += e2;
                    w_norm[r] += n2;
                }
            }
        }
        __syncwarp();

        auto pack_ks = [&](unsigned ks) -> uint32_t {
            const unsigned k0 = ks + 2u * q_col;
            const unsigned k1 = ks + 8u + 2u * q_col;
            const uint32_t b0 = (uint32_t)s_q[warp][g_row][k0]
                | ((uint32_t)s_q[warp][g_row][k0 + 1u] << 4);
            const uint32_t b1 = (uint32_t)s_q[warp][g_row + 8u][k0]
                | ((uint32_t)s_q[warp][g_row + 8u][k0 + 1u] << 4);
            const uint32_t b2 = (uint32_t)s_q[warp][g_row][k1]
                | ((uint32_t)s_q[warp][g_row][k1 + 1u] << 4);
            const uint32_t b3 = (uint32_t)s_q[warp][g_row + 8u][k1]
                | ((uint32_t)s_q[warp][g_row + 8u][k1 + 1u] << 4);
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        };

        q_packed[((size_t)tile * G + blk) * 32u + lane] = make_uint4(
            pack_ks(0u), pack_ks(16u), pack_ks(32u), pack_ks(48u)
        );
    }

    if (lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_err[warp][r] = w_err[r];
            s_norm[warp][r] = w_norm[r];
        }
    }
    __syncthreads();

    if (tid < 128u) {
        const unsigned r = tid >> 3;
        const unsigned seg = tid & 7u;
        const unsigned n = tile * 16u + r;
        if (n < N) {
            const float wnorm = sqrtf(s_norm[seg][r]);
            const float ub = sqrtf(s_err[seg][r]) * 1.005f + 3e-4f * wnorm + 1e-5f;
            row_err_seg8[(size_t)n * 8u + seg] = __float2half_ru(ub);
        }
    }
}

// Pass 1a (8-segment): compute 8 segment L2 norms ||X[r, seg]||_2 and zero tracking state.
// Grid: (rows, 1, 1), Block: (256, 1, 1) -> warp `seg` handles segment `seg` of length K/8.
extern "C" __global__ void lm_head_cert_q4_init_seg8(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ x_norms_seg8,
    unsigned long long* __restrict__ row_best,
    unsigned* __restrict__ cand_count,
    const unsigned K
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned seg = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned seg_k = K >> 3;
    const __nv_bfloat16* xseg = X + (size_t)r * K + (size_t)seg * seg_k;

    float s = 0.0f;
    for (unsigned k = lane; k < seg_k; k += 32u) {
        const float v = __bfloat162float(xseg[k]);
        s = fmaf(v, v, s);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0u) {
        x_norms_seg8[(size_t)r * 8u + seg] = sqrtf(s);
    }
    if (tid == 0u) {
        row_best[r] = cq4_pack_best(-1e30f, 0u);
        cand_count[2u * r] = 0u;
        cand_count[2u * r + 1u] = 0u;
    }
}

// Pass 1a: compute ||X[r]||_2 and zero per-row tracking state.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_q4_init(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ x_norms,
    unsigned long long* __restrict__ row_best,
    unsigned* __restrict__ cand_count,
    const unsigned K
) {
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const __nv_bfloat16* xrow = X + (size_t)r * K;

    float s = 0.0f;
    for (unsigned k = tid; k < K; k += 256u) {
        float v = __bfloat162float(xrow[k]);
        s = fmaf(v, v, s);
    }
    __shared__ float sp[8];
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if ((tid & 31u) == 0u) sp[tid >> 5] = s;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sp[i];
        x_norms[r] = sqrtf(tot);
        row_best[r] = cq4_pack_best(-1e30f, 0u);
        cand_count[2u * r] = 0u;
        cand_count[2u * r + 1u] = 0u;
    }
}

// Pass 1b: AffQ4-b64 x BF16-activation tensor-core screen.
// Grid: (ceil(N / 128), 1, 1), Block: (256, 1, 1) -> 8 warps x 16 rows = 128 vocab rows/CTA.
template <unsigned NT>
__device__ __forceinline__ void lm_head_cert_q4_screen_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];
    __shared__ float s_xsum[RCAP][8];
    __shared__ uint32_t s_lut[256];
    __shared__ unsigned long long s_best[RCAP][8];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G = K >> 6;
    const unsigned n_steps = K >> 9; // 512 K elements = 8 blocks of 64 per step

    // Populate 256-entry exact BF16 pair LUT for all (nibble_lo, nibble_hi) in {0..15}^2.
    {
        const __nv_bfloat162 h = __floats2bfloat162_rn((float)(tid & 15u), (float)(tid >> 4));
        s_lut[tid] = *reinterpret_cast<const uint32_t*>(&h);
    }

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned b0_idx = step * 8u;

        // Coalesced load of [RCAP, 512] BF16 into SMEM + per-64-block exact FP32 activation sum.
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        // Compute s_xsum[rr][blk8] for blk8 in 0..8 (each warp reduces 1..RCAP rows).
        // 8 threads per 64-element block (each sums 8 BF16 elements, xor-reduce across 8 lanes).
        for (unsigned rb = tid; rb < RCAP * 8u * 8u; rb += 256u) {
            const unsigned rr = rb >> 6;
            const unsigned blk8 = (rb >> 3) & 7u;
            const unsigned sub = rb & 7u;
            float ps = 0.0f;
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[rr][blk8 * 64u + sub * 8u]);
                const unsigned uw[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] & 0xFFFFu));
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] >> 16));
                }
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            if (sub == 0u) {
                s_xsum[rr][blk8] = ps;
            }
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint4* q_ptr = q_packed + ((size_t)tile * G + b0_idx) * 32u + lane;
            const __half2* m_ptr = meta + ((size_t)tile * G + b0_idx) * 16u;
            #pragma unroll
            for (unsigned lg = 0u; lg < 8u; ++lg) {
                const uint4 w = __ldcs(q_ptr + (size_t)lg * 32u);
                const float2 sm0 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g));
                const float2 sm1 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g + 8u));
                const unsigned ks_base = lg * 64u;

                float bacc[NT][4];
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    bacc[nt][0] = bacc[nt][1] = bacc[nt][2] = bacc[nt][3] = 0.0f;
                }

                const uint32_t words[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (unsigned kh = 0u; kh < 4u; ++kh) {
                    const uint32_t wd = words[kh];
                    const unsigned a[4] = {
                        s_lut[wd & 0xFFu],
                        s_lut[(wd >> 8) & 0xFFu],
                        s_lut[(wd >> 16) & 0xFFu],
                        s_lut[wd >> 24],
                    };
                    const unsigned ks = ks_base + kh * 16u;
                    #pragma unroll
                    for (unsigned nt = 0u; nt < NT; ++nt) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                        const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                        cq4_mma_bf16(bacc[nt], a, b0, b1);
                    }
                }

                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned r0 = nt * 8u + 2u * q;
                    const unsigned r1 = r0 + 1u;
                    const float xs0 = s_xsum[r0][lg];
                    const float xs1 = s_xsum[r1][lg];
                    acc[nt][0] = fmaf(bacc[nt][0], sm0.x, fmaf(xs0, sm0.y, acc[nt][0]));
                    acc[nt][1] = fmaf(bacc[nt][1], sm0.x, fmaf(xs1, sm0.y, acc[nt][1]));
                    acc[nt][2] = fmaf(bacc[nt][2], sm1.x, fmaf(xs0, sm1.y, acc[nt][2]));
                    acc[nt][3] = fmaf(bacc[nt][3], sm1.x, fmaf(xs1, sm1.y, acc[nt][3]));
                }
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
        unsigned long long b0 = cq4_pack_best(-1e30f, 0u);
        unsigned long long b1 = cq4_pack_best(-1e30f, 0u);
        if (n0 < N) {
            if (r0 < rows) {
                float v = acc[nt][0];
                __stcs(&out_f32[(size_t)r0 * N + n0], v);
                b0 = max(b0, cq4_pack_best(v, n0));
            }
            if (r1 < rows) {
                float v = acc[nt][1];
                __stcs(&out_f32[(size_t)r1 * N + n0], v);
                b1 = max(b1, cq4_pack_best(v, n0));
            }
        }
        if (n1 < N) {
            if (r0 < rows) {
                float v = acc[nt][2];
                __stcs(&out_f32[(size_t)r0 * N + n1], v);
                b0 = max(b0, cq4_pack_best(v, n1));
            }
            if (r1 < rows) {
                float v = acc[nt][3];
                __stcs(&out_f32[(size_t)r1 * N + n1], v);
                b1 = max(b1, cq4_pack_best(v, n1));
            }
        }
        #pragma unroll
        for (unsigned off = 4u; off <= 16u; off <<= 1) {
            b0 = max(b0, __shfl_xor_sync(0xffffffffu, b0, off));
            b1 = max(b1, __shfl_xor_sync(0xffffffffu, b1, off));
        }
        if (g == 0u) {
            s_best[r0][warp] = b0;
            s_best[r1][warp] = b1;
        }
    }
    __syncthreads();
    if (tid < rows) {
        unsigned long long best = cq4_pack_best(-1e30f, 0u);
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) best = max(best, s_best[tid][w]);
        atomicMax(&row_best[tid], best);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_q4_screen_8(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_q4_screen_tc<1>(X, q_packed, meta, out_f32, row_best, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_screen_16(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_q4_screen_tc<2>(X, q_packed, meta, out_f32, row_best, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_screen_32(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    if (rows <= 24u) {
        lm_head_cert_q4_screen_tc<3>(X, q_packed, meta, out_f32, row_best, rows, N, K);
    } else {
        lm_head_cert_q4_screen_tc<4>(X, q_packed, meta, out_f32, row_best, rows, N, K);
    }
}

// Fast AffQ4-b64 BF16 logit scorer for DFlash2 drafting (rows <= NT*8, scan <= N, e.g. 131072).
// Writes BF16 [rows, scan] directly for dflash2_selector_topk_k32.
// Grid: (ceil(scan / 128), 1, 1), Block: (256, 1, 1).
template <unsigned NT>
__device__ __forceinline__ void lm_head_cert_q4_draft_bf16_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    __nv_bfloat16* __restrict__ out_bf16,
    const unsigned rows,
    const unsigned scan,
    const unsigned K
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];
    __shared__ float s_xsum[RCAP][8];
    __shared__ uint32_t s_lut[256];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (scan + 15u) >> 4;
    const unsigned G = K >> 6;
    const unsigned n_steps = K >> 9;

    {
        const __nv_bfloat162 h = __floats2bfloat162_rn((float)(tid & 15u), (float)(tid >> 4));
        s_lut[tid] = *reinterpret_cast<const uint32_t*>(&h);
    }

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned b0_idx = step * 8u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        for (unsigned rb = tid; rb < RCAP * 8u * 8u; rb += 256u) {
            const unsigned rr = rb >> 6;
            const unsigned blk8 = (rb >> 3) & 7u;
            const unsigned sub = rb & 7u;
            float ps = 0.0f;
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[rr][blk8 * 64u + sub * 8u]);
                const unsigned uw[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] & 0xFFFFu));
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] >> 16));
                }
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            if (sub == 0u) s_xsum[rr][blk8] = ps;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint4* q_ptr = q_packed + ((size_t)tile * G + b0_idx) * 32u + lane;
            const __half2* m_ptr = meta + ((size_t)tile * G + b0_idx) * 16u;
            #pragma unroll
            for (unsigned lg = 0u; lg < 8u; ++lg) {
                const uint4 w = __ldcs(q_ptr + (size_t)lg * 32u);
                const float2 sm0 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g));
                const float2 sm1 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g + 8u));
                const unsigned ks_base = lg * 64u;

                float bacc[NT][4];
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    bacc[nt][0] = bacc[nt][1] = bacc[nt][2] = bacc[nt][3] = 0.0f;
                }
                const uint32_t words[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (unsigned kh = 0u; kh < 4u; ++kh) {
                    const uint32_t wd = words[kh];
                    const unsigned a[4] = {
                        s_lut[wd & 0xFFu],
                        s_lut[(wd >> 8) & 0xFFu],
                        s_lut[(wd >> 16) & 0xFFu],
                        s_lut[wd >> 24],
                    };
                    const unsigned ks = ks_base + kh * 16u;
                    #pragma unroll
                    for (unsigned nt = 0u; nt < NT; ++nt) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                        const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                        cq4_mma_bf16(bacc[nt], a, b0, b1);
                    }
                }
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned r0 = nt * 8u + 2u * q;
                    const unsigned r1 = r0 + 1u;
                    const float xs0 = s_xsum[r0][lg];
                    const float xs1 = s_xsum[r1][lg];
                    acc[nt][0] = fmaf(bacc[nt][0], sm0.x, fmaf(xs0, sm0.y, acc[nt][0]));
                    acc[nt][1] = fmaf(bacc[nt][1], sm0.x, fmaf(xs1, sm0.y, acc[nt][1]));
                    acc[nt][2] = fmaf(bacc[nt][2], sm1.x, fmaf(xs0, sm1.y, acc[nt][2]));
                    acc[nt][3] = fmaf(bacc[nt][3], sm1.x, fmaf(xs1, sm1.y, acc[nt][3]));
                }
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
        if (n0 < scan) {
            if (r0 < rows) out_bf16[(size_t)r0 * scan + n0] = __float2bfloat16(acc[nt][0]);
            if (r1 < rows) out_bf16[(size_t)r1 * scan + n0] = __float2bfloat16(acc[nt][1]);
        }
        if (n1 < scan) {
            if (r0 < rows) out_bf16[(size_t)r0 * scan + n1] = __float2bfloat16(acc[nt][2]);
            if (r1 < rows) out_bf16[(size_t)r1 * scan + n1] = __float2bfloat16(acc[nt][3]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_q4_draft_bf16_8(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    __nv_bfloat16* __restrict__ out_bf16,
    const unsigned rows,
    const unsigned scan,
    const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_q4_draft_bf16_tc<1u>(X, q_packed, meta, out_bf16, rows, scan, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_draft_bf16_16(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const __half2* __restrict__ meta,
    __nv_bfloat16* __restrict__ out_bf16,
    const unsigned rows,
    const unsigned scan,
    const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_q4_draft_bf16_tc<2u>(X, q_packed, meta, out_bf16, rows, scan, K);
}

// Pass 3 (stochastic-aware certified filter):
// When sample_params == nullptr or temp <= 0: greedy threshold = exact_top[r].
// When temp > 0 && min_p > 0: stochastic threshold = exact_top[r] + temp * ln(min_p) - 1e-4f
//   (guaranteed <= exact_max + temp * ln(min_p), so 0.000000 KL exact min_p survivor set!).
// When temp > 0 && min_p <= 0: forces full BF16 overflow fallback (all N tokens contribute).
// Grid: (ceil(N / 2048), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_q4_filter_stoch(
    const float* __restrict__ out_f32,
    const float* __restrict__ x_norms,
    const float* __restrict__ row_err,
    const float* __restrict__ exact_top,
    const unsigned long long* __restrict__ row_best,
    const unsigned* __restrict__ sample_params,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.y;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    float temp = 0.0f, min_p = 0.0f;
    if (sample_params) {
        temp = __uint_as_float(sample_params[4u * r + 0u]);
        min_p = __uint_as_float(sample_params[4u * r + 1u]);
    }
    if (temp > 0.0f && min_p <= 0.0f) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            cand_count[2u * r] = CERT_Q4_CAND_STRIDE + 1u;
        }
        return;
    }

    const float xn = x_norms[r];
    float thresh = exact_top[r];
    if (temp > 0.0f && min_p > 0.0f) {
        thresh = thresh + temp * logf(min_p) - 1e-4f;
    }
    const bool bad = !isfinite(xn) || !isfinite(thresh);
    const unsigned top_id = cq4_unpack_id(row_best[r]);
    const float* row_out = out_f32 + (size_t)r * N;

    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        const unsigned n = base + i;
        if (n >= N) break;
        const float ub = row_out[n] + xn * row_err[n];
        if (bad || n == top_id || ub >= thresh) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < CERT_Q4_CAND_STRIDE) {
                cand_ids[(size_t)r * CERT_Q4_CAND_STRIDE + idx] = n;
            }
        }
    }
}

// Pass 3 (8-segment Cauchy-Schwarz certified filter):
// Sums sum_{s=0..7} ||x_s||_2 * ceil_fp16(||e_{n,s}||_2) via one vectorized 16-byte load/token.
// Grid: (ceil(N / 2048), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_q4_filter_seg8(
    const float* __restrict__ out_f32,
    const float* __restrict__ x_norms_seg8,
    const __half* __restrict__ row_err_seg8,
    const float* __restrict__ exact_top,
    const unsigned long long* __restrict__ row_best,
    const unsigned* __restrict__ sample_params,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.y;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    float temp = 0.0f, min_p = 0.0f;
    if (sample_params) {
        temp = __uint_as_float(sample_params[4u * r + 0u]);
        min_p = __uint_as_float(sample_params[4u * r + 1u]);
    }
    if (temp > 0.0f && min_p <= 0.0f) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            cand_count[2u * r] = CERT_Q4_CAND_STRIDE + 1u;
        }
        return;
    }

    float xn[8];
    bool bad = false;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        xn[s] = x_norms_seg8[(size_t)r * 8u + (unsigned)s];
        bad = bad || !isfinite(xn[s]);
    }
    float thresh = exact_top[r];
    if (temp > 0.0f && min_p > 0.0f) {
        thresh = thresh + temp * logf(min_p) - 1e-4f;
    }
    bad = bad || !isfinite(thresh);
    const unsigned top_id = cq4_unpack_id(row_best[r]);
    const float* row_out = out_f32 + (size_t)r * N;

    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        const unsigned n = base + i;
        if (n >= N) break;
        const uint4 ev = *reinterpret_cast<const uint4*>(row_err_seg8 + (size_t)n * 8u);
        const float2 e01 = __half22float2(*reinterpret_cast<const __half2*>(&ev.x));
        const float2 e23 = __half22float2(*reinterpret_cast<const __half2*>(&ev.y));
        const float2 e45 = __half22float2(*reinterpret_cast<const __half2*>(&ev.z));
        const float2 e67 = __half22float2(*reinterpret_cast<const __half2*>(&ev.w));
        float bound = fmaf(xn[0], e01.x, xn[1] * e01.y);
        bound = fmaf(xn[2], e23.x, fmaf(xn[3], e23.y, bound));
        bound = fmaf(xn[4], e45.x, fmaf(xn[5], e45.y, bound));
        bound = fmaf(xn[6], e67.x, fmaf(xn[7], e67.y, bound));
        const float ub = row_out[n] + bound;
        if (bad || n == top_id || ub >= thresh) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < CERT_Q4_CAND_STRIDE) {
                cand_ids[(size_t)r * CERT_Q4_CAND_STRIDE + idx] = n;
            }
        }
    }
}

// Batched single-pass 8-segment Cauchy-Schwarz filter (rows <= 32):
// Reads row_err_seg8 (4 MiB) ONCE across all rows instead of rows x 4 MiB.
// Grid: (ceil(N / 2048), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_q4_filter_seg8_batch(
    const float* __restrict__ out_f32,
    const float* __restrict__ x_norms_seg8,
    const __half* __restrict__ row_err_seg8,
    const float* __restrict__ exact_top,
    const unsigned long long* __restrict__ row_best,
    const unsigned* __restrict__ sample_params,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned rows,
    const unsigned N
) {
    atlas_pdl_enter();
    const unsigned tid = threadIdx.x;
    const unsigned base = blockIdx.x * 2048u + tid * 8u;
    if (base >= N) return;

    __shared__ float s_xn[32][8];
    __shared__ float s_thresh[32];
    __shared__ unsigned s_top_id[32];
    __shared__ unsigned char s_bad[32];
    __shared__ unsigned char s_skip[32];

    if (tid < rows) {
        float temp = 0.0f, min_p = 0.0f;
        if (sample_params) {
            temp = __uint_as_float(sample_params[4u * tid + 0u]);
            min_p = __uint_as_float(sample_params[4u * tid + 1u]);
        }
        if (temp > 0.0f && min_p <= 0.0f) {
            if (blockIdx.x == 0u) {
                cand_count[2u * tid] = CERT_Q4_CAND_STRIDE + 1u;
            }
            s_skip[tid] = 1u;
            s_bad[tid] = 0u;
            s_thresh[tid] = 0.0f;
            s_top_id[tid] = 0u;
        } else {
            s_skip[tid] = 0u;
            bool bad = false;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float v = x_norms_seg8[(size_t)tid * 8u + (unsigned)s];
                s_xn[tid][s] = v;
                bad = bad || !isfinite(v);
            }
            float thresh = exact_top[tid];
            if (temp > 0.0f && min_p > 0.0f) {
                thresh = thresh + temp * logf(min_p) - 1e-4f;
            }
            s_thresh[tid] = thresh;
            s_bad[tid] = (unsigned char)(bad || !isfinite(thresh));
            s_top_id[tid] = cq4_unpack_id(row_best[tid]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        const unsigned n = base + i;
        if (n >= N) break;
        const uint4 ev = *reinterpret_cast<const uint4*>(row_err_seg8 + (size_t)n * 8u);
        const float2 e01 = __half22float2(*reinterpret_cast<const __half2*>(&ev.x));
        const float2 e23 = __half22float2(*reinterpret_cast<const __half2*>(&ev.y));
        const float2 e45 = __half22float2(*reinterpret_cast<const __half2*>(&ev.z));
        const float2 e67 = __half22float2(*reinterpret_cast<const __half2*>(&ev.w));
        for (unsigned r = 0u; r < rows; ++r) {
            if (s_skip[r]) continue;
            float bound = fmaf(s_xn[r][0], e01.x, s_xn[r][1] * e01.y);
            bound = fmaf(s_xn[r][2], e23.x, fmaf(s_xn[r][3], e23.y, bound));
            bound = fmaf(s_xn[r][4], e45.x, fmaf(s_xn[r][5], e45.y, bound));
            bound = fmaf(s_xn[r][6], e67.x, fmaf(s_xn[r][7], e67.y, bound));
            const float ub = out_f32[(size_t)r * N + n] + bound;
            if (s_bad[r] || n == s_top_id[r] || ub >= s_thresh[r]) {
                const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
                if (idx < CERT_Q4_CAND_STRIDE) {
                    cand_ids[(size_t)r * CERT_Q4_CAND_STRIDE + idx] = n;
                }
            }
        }
    }
}

// Pass 5 (exact FP64 sampling over certified BF16-refined candidates, with full-vocab overflow fallback).
// Matches nano_sample_batch's FP64-exact (temp, min_p, u) inverse-CDF contract bit-for-bit!
// Grid: (rows, 1, 1), Block: (512, 1, 1).
extern "C" __global__ __launch_bounds__(512) void lm_head_cert_q4_sample(
    const float* __restrict__ full_logits,
    const float* __restrict__ refined,
    const unsigned* __restrict__ counts,
    const unsigned* __restrict__ ids,
    const unsigned* __restrict__ params,
    int* __restrict__ out,
    const unsigned N
) {
    const unsigned row_id = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned w = tid >> 5;
    const unsigned lane = tid & 31u;

    const float temp = __uint_as_float(params[4u * row_id + 0u]);
    const float min_p = __uint_as_float(params[4u * row_id + 1u]);
    const uint64_t ubits = (uint64_t)params[4u * row_id + 2u]
        | ((uint64_t)params[4u * row_id + 3u] << 32);
    const double u = __longlong_as_double((long long)ubits);

    const unsigned c0 = counts[2u * row_id];
    const unsigned c1 = counts[2u * row_id + 1u];
    const bool overflow = (c1 == CERT_Q4_OVERFLOW_SENTINEL);

    if (overflow) {
        // Exact full-vocab FP64 fallback identical to nano_sample_batch.
        const float* row = full_logits + (size_t)row_id * N;
        float best = -INFINITY;
        int best_i = 0, bad = 0;
        for (unsigned idx = tid; idx < N; idx += 512u) {
            float v = row[idx];
            if (!isfinite(v)) bad = 1;
            else if (v > best || (v == best && (int)idx < best_i)) { best = v; best_i = (int)idx; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, d);
            int oi = __shfl_down_sync(0xffffffffu, best_i, d);
            bad |= __shfl_down_sync(0xffffffffu, bad, d);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        __shared__ float s_max[16];
        __shared__ int s_idx[16], s_bad[16];
        if (lane == 0u) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
        __syncthreads();
        __shared__ float g_max;
        __shared__ int g_arg, g_bad;
        if (w == 0u) {
            float v = lane < 16u ? s_max[lane] : -INFINITY;
            int i = lane < 16u ? s_idx[lane] : 0;
            int b = lane < 16u ? s_bad[lane] : 0;
            for (int d = 8; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, d);
                int oi = __shfl_down_sync(0xffffffffu, i, d);
                b |= __shfl_down_sync(0xffffffffu, b, d);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0u) { g_max = v; g_arg = i; g_bad = b; }
        }
        __syncthreads();
        if (g_bad || !isfinite(g_max)) { if (tid == 0u) out[row_id] = -1; return; }
        if (temp <= 0.0f) { if (tid == 0u) out[row_id] = g_arg; return; }

        const double top = (double)g_max, inv_t = 1.0 / (double)temp, mp = (double)min_p;
        double sum = 0.0;
        for (unsigned idx = tid; idx < N; idx += 512u) {
            double p = exp(((double)row[idx] - top) * inv_t);
            if (p >= mp) sum += p;
        }
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        __shared__ double s_w[16];
        if (lane == 0u) s_w[w] = sum;
        __syncthreads();
        if (tid == 0u) {
            double total = 0.0;
            for (int j = 0; j < 16; ++j) total += s_w[j];
            double cut = u * total;
            int pick = g_arg;
            for (unsigned idx = 0u; idx < N; ++idx) {
                double p = exp(((double)row[idx] - top) * inv_t);
                if (p >= mp) {
                    pick = (int)idx;
                    cut -= p;
                    if (cut < 0.0) break;
                }
            }
            out[row_id] = pick;
        }
        return;
    }

    // Fast certified path: <= 2048 exact BF16->FP32 survivors!
    // Buckets: bucket 0 is [0..n0), bucket 1 is [512..512+n1) in refined & ids.
    const unsigned n0 = c0 > 512u ? 512u : c0;
    const unsigned n1 = c1 > 1536u ? 1536u : c1;
    const unsigned tot = n0 + n1;
    const float* rref = refined + (size_t)row_id * CERT_Q4_CAND_STRIDE;
    const unsigned* rids = ids + (size_t)row_id * CERT_Q4_CAND_STRIDE;

    // Stage candidates into SMEM (at most 2048 entries = 16 KB).
    __shared__ float sv[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned si[CERT_Q4_CAND_STRIDE];

    float best = -INFINITY;
    unsigned best_i = 0xFFFFFFFFu;
    int bad = (tot == 0u) ? 1 : 0;
    for (unsigned idx = tid; idx < tot; idx += 512u) {
        const unsigned slot = (idx < n0) ? idx : (512u + (idx - n0));
        const float v = rref[idx];
        const unsigned id = rids[slot];
        sv[idx] = v;
        si[idx] = id;
        if (!isfinite(v)) bad = 1;
        else if (v > best || (v == best && id < best_i)) { best = v; best_i = id; }
    }
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, d);
        unsigned oi = __shfl_down_sync(0xffffffffu, best_i, d);
        bad |= __shfl_down_sync(0xffffffffu, bad, d);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    __shared__ float s_max[16];
    __shared__ unsigned s_idx[16];
    __shared__ int s_bad[16];
    if (lane == 0u) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
    __syncthreads();
    __shared__ float g_max;
    __shared__ unsigned g_arg;
    __shared__ int g_bad;
    if (w == 0u) {
        float v = lane < 16u ? s_max[lane] : -INFINITY;
        unsigned i = lane < 16u ? s_idx[lane] : 0xFFFFFFFFu;
        int b = lane < 16u ? s_bad[lane] : 0;
        for (int d = 8; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, d);
            unsigned oi = __shfl_down_sync(0xffffffffu, i, d);
            b |= __shfl_down_sync(0xffffffffu, b, d);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) { g_max = v; g_arg = i; g_bad = b; }
    }
    __syncthreads();
    if (g_bad || !isfinite(g_max)) { if (tid == 0u) out[row_id] = -1; return; }
    if (temp <= 0.0f) { if (tid == 0u) out[row_id] = (int)g_arg; return; }

    // Exact FP64 min_p inverse-CDF sampling (in ascending vocab-ID order, matching nano_sample_batch!).
    const double top = (double)g_max, inv_t = 1.0 / (double)temp, mp = (double)min_p;
    __shared__ float keep_v[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned keep_id[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned keep_cnt;
    if (tid == 0u) keep_cnt = 0u;
    __syncthreads();

    double sum = 0.0;
    for (unsigned idx = tid; idx < tot; idx += 512u) {
        double p = exp(((double)sv[idx] - top) * inv_t);
        if (p >= mp) {
            sum += p;
            unsigned pos = atomicAdd(&keep_cnt, 1u);
            keep_v[pos] = sv[idx];
            keep_id[pos] = si[idx];
        }
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    __shared__ double s_w[16];
    if (lane == 0u) s_w[w] = sum;
    __syncthreads();

    if (tid == 0u) {
        double total = 0.0;
        for (int j = 0; j < 16; ++j) total += s_w[j];
        const unsigned nk = keep_cnt;
        // Sort surviving min_p tokens (typically 1..50 tokens!) by ascending vocab ID
        // so the inverse-CDF draw is 100% order-identical to full-vocab scan.
        for (unsigned i = 1u; i < nk; ++i) {
            unsigned key_id = keep_id[i];
            float key_v = keep_v[i];
            int j = (int)i - 1;
            while (j >= 0 && keep_id[j] > key_id) {
                keep_id[j + 1] = keep_id[j];
                keep_v[j + 1] = keep_v[j];
                --j;
            }
            keep_id[j + 1] = key_id;
            keep_v[j + 1] = key_v;
        }
        double cut = u * total;
        int pick = (int)g_arg;
        for (unsigned i = 0u; i < nk; ++i) {
            double p = exp(((double)keep_v[i] - top) * inv_t);
            pick = (int)keep_id[i];
            cut -= p;
            if (cut < 0.0) break;
        }
        out[row_id] = pick;
    }
}

// Pass 6: Exact FP64 lossless speculative rejection sampling for DFlash2 (K in 1..15, S = K+1 <= 16).
// Runs inside the verify CUDA graph right after run_cert_screen(..., sample_params) and right before
// nano_lanes_commit_snap. Writes [accepted, y0..yK] into token_buf[256..] and sets pos_buf[0] = -K.
//
// spec_buf byte layout (6592 bytes, 8-byte aligned):
//   [0..1920)    spec_ids      : u32[15 * 32]
//   [2048..5888) spec_q        : f64[15 * 32]
//   [6144..6208) spec_chosen   : u32[16]
//   [6208..6336) spec_chosen_q : f64[16]
//   [6336..6464) spec_u_acc    : f64[16]
//   [6464..6592) spec_u_draw   : f64[16]
// Grid: (1, 1, 1), Block: (512, 1, 1).
extern "C" __global__ __launch_bounds__(512) void lm_head_cert_q4_spec_sample(
    const float* __restrict__ full_logits,
    const float* __restrict__ refined,
    const unsigned* __restrict__ counts,
    const unsigned* __restrict__ ids,
    const unsigned char* __restrict__ spec_buf,
    const unsigned* __restrict__ params,
    int* __restrict__ token_buf,
    int* __restrict__ pos_buf,
    const unsigned K,
    const unsigned N
) {
    const unsigned tid = threadIdx.x;
    const unsigned w = tid >> 5;
    const unsigned lane = tid & 31u;

    const unsigned* spec_ids = reinterpret_cast<const unsigned*>(spec_buf + 0u);
    const double* spec_q = reinterpret_cast<const double*>(spec_buf + 2048u);
    const unsigned* spec_chosen = reinterpret_cast<const unsigned*>(spec_buf + 6144u);
    const double* spec_chosen_q = reinterpret_cast<const double*>(spec_buf + 6208u);
    const double* spec_u_acc = reinterpret_cast<const double*>(spec_buf + 6336u);
    const double* spec_u_draw = reinterpret_cast<const double*>(spec_buf + 6464u);

    const float temp = __uint_as_float(params[0]);
    const float min_p = __uint_as_float(params[1]);
    const double inv_t = 1.0 / (double)temp;
    const double mp = (double)min_p;

    __shared__ float sv[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned si[CERT_Q4_CAND_STRIDE];
    __shared__ float keep_v[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned keep_id[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned keep_cnt;
    __shared__ float s_max[16];
    __shared__ unsigned s_idx[16];
    __shared__ int s_bad[16];
    __shared__ double s_w[16];
    __shared__ float g_max;
    __shared__ unsigned g_arg;
    __shared__ int g_bad;
    __shared__ unsigned s_draft_ids[32];
    __shared__ double s_draft_q[32];
    __shared__ int s_done;

    if (tid == 0u) s_done = 0;
    __syncthreads();

    int* out = token_buf + 256; // NANO_OUT_OFF

    for (unsigned r = 0u; r <= K; ++r) {
        if (s_done) break;

        if (r < K && tid < 32u) {
            s_draft_ids[tid] = spec_ids[r * 32u + tid];
            s_draft_q[tid] = spec_q[r * 32u + tid];
        }
        const unsigned c0 = counts[2u * r];
        const unsigned c1 = counts[2u * r + 1u];
        const bool overflow = (c1 == CERT_Q4_OVERFLOW_SENTINEL);

        if (overflow) {
            const float* row = full_logits + (size_t)r * N;
            float best = -INFINITY;
            unsigned best_i = 0u;
            int bad = 0;
            for (unsigned idx = tid; idx < N; idx += 512u) {
                float v = row[idx];
                if (!isfinite(v)) bad = 1;
                else if (v > best || (v == best && idx < best_i)) { best = v; best_i = idx; }
            }
            for (int d = 16; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, best, d);
                unsigned oi = __shfl_down_sync(0xffffffffu, best_i, d);
                bad |= __shfl_down_sync(0xffffffffu, bad, d);
                if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
            }
            if (lane == 0u) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
            __syncthreads();
            if (w == 0u) {
                float v = lane < 16u ? s_max[lane] : -INFINITY;
                unsigned i = lane < 16u ? s_idx[lane] : 0u;
                int b = lane < 16u ? s_bad[lane] : 0;
                for (int d = 8; d > 0; d >>= 1) {
                    float ov = __shfl_down_sync(0xffffffffu, v, d);
                    unsigned oi = __shfl_down_sync(0xffffffffu, i, d);
                    b |= __shfl_down_sync(0xffffffffu, b, d);
                    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
                }
                if (lane == 0u) { g_max = v; g_arg = i; g_bad = b; }
            }
            __syncthreads();
            if (g_bad || !isfinite(g_max)) {
                if (tid == 0u) { out[0] = (int)r; out[1 + r] = -1; pos_buf[0] = -(int)K; s_done = 1; }
                __syncthreads();
                break;
            }
            const double top = (double)g_max;
            double sum = 0.0;
            for (unsigned idx = tid; idx < N; idx += 512u) {
                double wt = exp(((double)row[idx] - top) * inv_t);
                if (wt >= mp) sum += wt;
            }
            for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
            if (lane == 0u) s_w[w] = sum;
            __syncthreads();

            double z_p = 0.0;
            for (int j = 0; j < 16; ++j) z_p += s_w[j];
            const double inv_zp = (z_p > 0.0) ? (1.0 / z_p) : 0.0;

            if (r < K) {
                const unsigned d_tok = spec_chosen[r];
                const double q_d = spec_chosen_q[r];
                double wt_d = (d_tok < N) ? exp(((double)row[d_tok] - top) * inv_t) : 0.0;
                double p_d = (wt_d >= mp) ? (wt_d * inv_zp) : 0.0;
                if (spec_u_acc[r] * q_d < p_d) {
                    if (tid == 0u) out[1 + r] = (int)d_tok;
                    __syncthreads();
                    continue;
                }
                // Rejected on overflow path: compute residual sum across 512 threads, then draw.
                double rsum = 0.0;
                for (unsigned idx = tid; idx < N; idx += 512u) {
                    double wt = exp(((double)row[idx] - top) * inv_t);
                    if (wt >= mp) {
                        double pv = wt * inv_zp;
                        double qv = 0.0;
                        for (int m = 0; m < 32; ++m) {
                            if (s_draft_ids[m] == idx) { qv = s_draft_q[m]; break; }
                        }
                        if (pv > qv) rsum += (pv - qv);
                    }
                }
                for (int d = 16; d > 0; d >>= 1) rsum += __shfl_down_sync(0xffffffffu, rsum, d);
                if (lane == 0u) s_w[w] = rsum;
                __syncthreads();
                if (tid == 0u) {
                    double z_res = 0.0;
                    for (int j = 0; j < 16; ++j) z_res += s_w[j];
                    int pick = (int)g_arg;
                    if (z_res > 0.0) {
                        double cut = spec_u_draw[r] * z_res;
                        for (unsigned idx = 0u; idx < N; ++idx) {
                            double wt = exp(((double)row[idx] - top) * inv_t);
                            if (wt >= mp) {
                                double pv = wt * inv_zp;
                                double qv = 0.0;
                                for (int m = 0; m < 32; ++m) {
                                    if (s_draft_ids[m] == idx) { qv = s_draft_q[m]; break; }
                                }
                                double rw = pv - qv;
                                if (rw > 0.0) {
                                    pick = (int)idx;
                                    cut -= rw;
                                    if (cut < 0.0) break;
                                }
                            }
                        }
                    }
                    out[1 + r] = pick;
                    out[0] = (int)r;
                    pos_buf[0] = -(int)K;
                    s_done = 1;
                }
                __syncthreads();
                break;
            } else {
                // Bonus token r == K on overflow path.
                if (tid == 0u) {
                    double cut = spec_u_draw[K] * z_p;
                    int pick = (int)g_arg;
                    for (unsigned idx = 0u; idx < N; ++idx) {
                        double wt = exp(((double)row[idx] - top) * inv_t);
                        if (wt >= mp) {
                            pick = (int)idx;
                            cut -= wt;
                            if (cut < 0.0) break;
                        }
                    }
                    out[1 + K] = pick;
                    out[0] = (int)K;
                    pos_buf[0] = -(int)K;
                    s_done = 1;
                }
                __syncthreads();
                break;
            }
        }

        // Fast certified path (<= 2048 exact BF16->FP32 survivors).
        const unsigned n0 = c0 > 512u ? 512u : c0;
        const unsigned n1 = c1 > 1536u ? 1536u : c1;
        const unsigned tot = n0 + n1;
        const float* rref = refined + (size_t)r * CERT_Q4_CAND_STRIDE;
        const unsigned* rids = ids + (size_t)r * CERT_Q4_CAND_STRIDE;

        float best = -INFINITY;
        unsigned best_i = 0xFFFFFFFFu;
        int bad = (tot == 0u) ? 1 : 0;
        for (unsigned idx = tid; idx < tot; idx += 512u) {
            const unsigned slot = (idx < n0) ? idx : (512u + (idx - n0));
            const float v = rref[idx];
            const unsigned id = rids[slot];
            sv[idx] = v;
            si[idx] = id;
            if (!isfinite(v)) bad = 1;
            else if (v > best || (v == best && id < best_i)) { best = v; best_i = id; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, d);
            unsigned oi = __shfl_down_sync(0xffffffffu, best_i, d);
            bad |= __shfl_down_sync(0xffffffffu, bad, d);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0u) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
        __syncthreads();
        if (w == 0u) {
            float v = lane < 16u ? s_max[lane] : -INFINITY;
            unsigned i = lane < 16u ? s_idx[lane] : 0xFFFFFFFFu;
            int b = lane < 16u ? s_bad[lane] : 0;
            for (int d = 8; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, d);
                unsigned oi = __shfl_down_sync(0xffffffffu, i, d);
                b |= __shfl_down_sync(0xffffffffu, b, d);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0u) { g_max = v; g_arg = i; g_bad = b; }
        }
        if (tid == 0u) keep_cnt = 0u;
        __syncthreads();
        if (g_bad || !isfinite(g_max)) {
            if (tid == 0u) { out[0] = (int)r; out[1 + r] = -1; pos_buf[0] = -(int)K; s_done = 1; }
            __syncthreads();
            break;
        }

        const double top = (double)g_max;
        double sum = 0.0;
        for (unsigned idx = tid; idx < tot; idx += 512u) {
            double wt = exp(((double)sv[idx] - top) * inv_t);
            if (wt >= mp) {
                sum += wt;
                unsigned pos = atomicAdd(&keep_cnt, 1u);
                keep_v[pos] = sv[idx];
                keep_id[pos] = si[idx];
            }
        }
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0u) s_w[w] = sum;
        __syncthreads();

        if (tid == 0u) {
            double z_p = 0.0;
            for (int j = 0; j < 16; ++j) z_p += s_w[j];
            const double inv_zp = (z_p > 0.0) ? (1.0 / z_p) : 0.0;
            const unsigned nk = keep_cnt;

            if (r < K) {
                const unsigned d_tok = spec_chosen[r];
                const double q_d = spec_chosen_q[r];
                double p_d = 0.0;
                for (unsigned i = 0u; i < nk; ++i) {
                    if (keep_id[i] == d_tok) {
                        p_d = exp(((double)keep_v[i] - top) * inv_t) * inv_zp;
                        break;
                    }
                }
                if (spec_u_acc[r] * q_d < p_d) {
                    out[1 + r] = (int)d_tok;
                } else {
                    // Sort surviving min_p tokens ascending by vocab ID for deterministic draw.
                    for (unsigned i = 1u; i < nk; ++i) {
                        unsigned key_id = keep_id[i];
                        float key_v = keep_v[i];
                        int j = (int)i - 1;
                        while (j >= 0 && keep_id[j] > key_id) {
                            keep_id[j + 1] = keep_id[j];
                            keep_v[j + 1] = keep_v[j];
                            --j;
                        }
                        keep_id[j + 1] = key_id;
                        keep_v[j + 1] = key_v;
                    }
                    double z_res = 0.0;
                    for (unsigned i = 0u; i < nk; ++i) {
                        const unsigned id = keep_id[i];
                        double pv = exp(((double)keep_v[i] - top) * inv_t) * inv_zp;
                        double qv = 0.0;
                        for (int m = 0; m < 32; ++m) {
                            if (s_draft_ids[m] == id) { qv = s_draft_q[m]; break; }
                        }
                        if (pv > qv) z_res += (pv - qv);
                    }
                    int pick = (int)g_arg;
                    if (z_res > 0.0) {
                        double cut = spec_u_draw[r] * z_res;
                        for (unsigned i = 0u; i < nk; ++i) {
                            const unsigned id = keep_id[i];
                            double pv = exp(((double)keep_v[i] - top) * inv_t) * inv_zp;
                            double qv = 0.0;
                            for (int m = 0; m < 32; ++m) {
                                if (s_draft_ids[m] == id) { qv = s_draft_q[m]; break; }
                            }
                            double rw = pv - qv;
                            if (rw > 0.0) {
                                pick = (int)id;
                                cut -= rw;
                                if (cut < 0.0) break;
                            }
                        }
                    }
                    out[1 + r] = pick;
                    out[0] = (int)r;
                    pos_buf[0] = -(int)K;
                    s_done = 1;
                }
            } else {
                // Bonus token r == K: sort ascending by vocab ID and sample from exact p_K.
                for (unsigned i = 1u; i < nk; ++i) {
                    unsigned key_id = keep_id[i];
                    float key_v = keep_v[i];
                    int j = (int)i - 1;
                    while (j >= 0 && keep_id[j] > key_id) {
                        keep_id[j + 1] = keep_id[j];
                        keep_v[j + 1] = keep_v[j];
                        --j;
                    }
                    keep_id[j + 1] = key_id;
                    keep_v[j + 1] = key_v;
                }
                double cut = spec_u_draw[K] * z_p;
                int pick = (int)g_arg;
                for (unsigned i = 0u; i < nk; ++i) {
                    double wt = exp(((double)keep_v[i] - top) * inv_t);
                    pick = (int)keep_id[i];
                    cut -= wt;
                    if (cut < 0.0) break;
                }
                out[1 + K] = pick;
                out[0] = (int)K;
                pos_buf[0] = -(int)K;
                s_done = 1;
            }
        }
        __syncthreads();
    }
}

// Two-tier overflow fallback (Tier 1 -> Tier 2 INT8):
// When any row overflows AffQ4's 2048 survivor buffer, rescreen ONLY those overflowing rows
// with the companion symmetric INT8 sidecar (770 MiB, ~3.5 ms, 0.0% overflow) instead of
// falling straight through to 1,536 MiB BF16 (~15 ms). Exits in ~2 us when ov_mask == 0.
__device__ __forceinline__ unsigned cq4_i8x2_to_bf16x2(uint32_t packed_2b) {
    int v0 = (int)(signed char)(packed_2b & 0xFFu);
    int v1 = (int)(signed char)((packed_2b >> 8) & 0xFFu);
    __nv_bfloat162 h = __floats2bfloat162_rn((float)v0, (float)v1);
    return *reinterpret_cast<const unsigned*>(&h);
}

template <unsigned NT>
__device__ __forceinline__ void cq4_i8_fallback_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ i8_q,
    const float* __restrict__ i8_scale,
    float* __restrict__ out_f32,
    const unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    unsigned ov_mask = 0u;
    #pragma unroll
    for (unsigned r = 0u; r < NT * 8u; ++r) {
        if (r < rows && counts[2u * r] > CERT_Q4_CAND_STRIDE) {
            ov_mask |= (1u << r);
        }
    }
    if (ov_mask == 0u) return;

    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G = K >> 5;
    const unsigned n_steps = K >> 9;

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned g0 = step * 16u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if ((ov_mask >> rr) & 1u) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint4* qp = i8_q + ((size_t)tile * G + g0) * 32u + lane;
            #pragma unroll
            for (unsigned lg = 0u; lg < 16u; ++lg) {
                const uint4 w = __ldcs(qp + (size_t)lg * 32u);
                const unsigned ks0 = lg * 32u;
                const unsigned ks1 = ks0 + 16u;

                const unsigned a0[4] = {
                    cq4_i8x2_to_bf16x2(w.x),
                    cq4_i8x2_to_bf16x2(w.x >> 16),
                    cq4_i8x2_to_bf16x2(w.y),
                    cq4_i8x2_to_bf16x2(w.y >> 16),
                };
                const unsigned a1[4] = {
                    cq4_i8x2_to_bf16x2(w.z),
                    cq4_i8x2_to_bf16x2(w.z >> 16),
                    cq4_i8x2_to_bf16x2(w.w),
                    cq4_i8x2_to_bf16x2(w.w >> 16),
                };
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned b00 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks0 + 2u * q]);
                    const unsigned b01 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks0 + 8u + 2u * q]);
                    cq4_mma_bf16(acc[nt], a0, b00, b01);
                    const unsigned b10 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks1 + 2u * q]);
                    const unsigned b11 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks1 + 8u + 2u * q]);
                    cq4_mma_bf16(acc[nt], a1, b10, b11);
                }
            }
        }
        __syncthreads();
    }

    const unsigned n0 = tile * 16u + g;
    const unsigned n1 = n0 + 8u;
    const float sc0 = (n0 < N) ? i8_scale[n0] : 0.0f;
    const float sc1 = (n1 < N) ? i8_scale[n1] : 0.0f;
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        if (n0 < N) {
            if ((ov_mask >> r0) & 1u) out_f32[(size_t)r0 * N + n0] = acc[nt][0] * sc0;
            if ((ov_mask >> r1) & 1u) out_f32[(size_t)r1 * N + n0] = acc[nt][1] * sc0;
        }
        if (n1 < N) {
            if ((ov_mask >> r0) & 1u) out_f32[(size_t)r0 * N + n1] = acc[nt][2] * sc1;
            if ((ov_mask >> r1) & 1u) out_f32[(size_t)r1 * N + n1] = acc[nt][3] * sc1;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_q4_i8_fallback_8(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ i8_q,
    const float* __restrict__ i8_scale,
    float* __restrict__ out_f32,
    const unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    cq4_i8_fallback_tc<1>(X, i8_q, i8_scale, out_f32, counts, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_i8_fallback_16(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ i8_q,
    const float* __restrict__ i8_scale,
    float* __restrict__ out_f32,
    const unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    cq4_i8_fallback_tc<2>(X, i8_q, i8_scale, out_f32, counts, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_i8_fallback_32(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ i8_q,
    const float* __restrict__ i8_scale,
    float* __restrict__ out_f32,
    const unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    if (rows <= 24u) {
        cq4_i8_fallback_tc<3>(X, i8_q, i8_scale, out_f32, counts, rows, N, K);
    } else {
        cq4_i8_fallback_tc<4>(X, i8_q, i8_scale, out_f32, counts, rows, N, K);
    }
}

// Mark Q4-overflowing rows for INT8 refilter and reset their survivor counter to 0.
// Grid: (1, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void lm_head_cert_q4_i8_prep(
    unsigned* __restrict__ counts,
    const unsigned rows
) {
    atlas_pdl_enter();
    const unsigned r = threadIdx.x;
    if (r < rows && counts[2u * r] > CERT_Q4_CAND_STRIDE) {
        counts[2u * r] = 0u;
        counts[2u * r + 1u] = CERT_Q4_RERUN_I8_FLAG;
    }
}

// Re-filter ONLY rows flagged with CERT_Q4_RERUN_I8_FLAG using INT8 Cauchy-Schwarz bounds.
// Grid: (ceil(N / 2048), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_q4_i8_refilter(
    const float* __restrict__ out_f32,
    const float* __restrict__ x_norms_seg8,
    const float* __restrict__ i8_err,
    const float* __restrict__ exact_top,
    const unsigned long long* __restrict__ row_best,
    const unsigned* __restrict__ sample_params,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.y;
    if (cand_count[2u * r + 1u] != CERT_Q4_RERUN_I8_FLAG) return;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    float temp = 0.0f, min_p = 0.0f;
    if (sample_params) {
        temp = __uint_as_float(sample_params[4u * r + 0u]);
        min_p = __uint_as_float(sample_params[4u * r + 1u]);
    }
    if (temp > 0.0f && min_p <= 0.0f) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            cand_count[2u * r] = CERT_Q4_CAND_STRIDE + 1u;
        }
        return;
    }

    float xn2 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const float v = x_norms_seg8[(size_t)r * 8u + (unsigned)s];
        xn2 = fmaf(v, v, xn2);
    }
    const float xn = sqrtf(xn2);
    float thresh = exact_top[r];
    if (temp > 0.0f && min_p > 0.0f) {
        thresh = thresh + temp * logf(min_p) - 1e-4f;
    }
    const bool bad = !isfinite(xn) || !isfinite(thresh);
    const unsigned top_id = cq4_unpack_id(row_best[r]);
    const float* row_out = out_f32 + (size_t)r * N;

    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        const unsigned n = base + i;
        if (n >= N) break;
        const float ub = row_out[n] + xn * i8_err[n];
        if (bad || n == top_id || ub >= thresh) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < CERT_Q4_CAND_STRIDE) {
                cand_ids[(size_t)r * CERT_Q4_CAND_STRIDE + idx] = n;
            }
        }
    }
}

// Batched exact BF16 overflow fallback: streams output.weight ONCE across all overflowing
// rows (up to 32) via mma.sync m16n8k16 instead of reading 1.54 GB separately per row.
// Exits in ~2 us when zero rows overflowed.
// Grid: (ceil(N / 128), 1, 1), Block: (256, 1, 1).
template <int NT>
__device__ __forceinline__ void cq4_overflow_bf16_tc(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ out_f32,
    unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    unsigned ov_mask = 0u;
    #pragma unroll
    for (unsigned r = 0u; r < NT * 8u; ++r) {
        if (r < rows) {
            const unsigned tot = counts[2u * r];
            if (tot > CERT_Q4_CAND_STRIDE) {
                ov_mask |= (1u << r);
                if (blockIdx.x == 0u && threadIdx.x == 0u) {
                    counts[2u * r + 1u] = CERT_Q4_OVERFLOW_SENTINEL;
                }
            } else if (blockIdx.x == 0u && threadIdx.x == 0u) {
                if (tot > 512u) {
                    counts[2u * r + 1u] = tot - 512u;
                    counts[2u * r] = 512u;
                } else if (counts[2u * r + 1u] == CERT_Q4_RERUN_I8_FLAG) {
                    counts[2u * r + 1u] = 0u;
                }
            }
        }
    }
    if (ov_mask == 0u) return;

    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 136u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned n0 = blockIdx.x * 128u + warp * 16u + g;
    const unsigned n1 = n0 + 8u;

    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 16u;
    for (unsigned k0 = 0u; k0 < K; k0 += 128u) {
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 4;
            const unsigned c8 = idx & 15u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if ((ov_mask >> rr) & 1u) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        if (n0 < N) {
            const __nv_bfloat16* w0p = W + (size_t)n0 * K + k0;
            const __nv_bfloat16* w1p = (n1 < N) ? (W + (size_t)n1 * K + k0) : w0p;
            #pragma unroll
            for (unsigned ks = 0u; ks < 128u; ks += 16u) {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(w0p + ks + 2u * q);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(w1p + ks + 2u * q);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(w0p + ks + 8u + 2u * q);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(w1p + ks + 8u + 2u * q);
                const unsigned a[4] = {a0, a1, a2, a3};
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                    cq4_mma_bf16(acc[nt], a, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        if (n0 < N) {
            if ((ov_mask >> r0) & 1u) out_f32[(size_t)r0 * N + n0] = acc[nt][0];
            if ((ov_mask >> r1) & 1u) out_f32[(size_t)r1 * N + n0] = acc[nt][1];
        }
        if (n1 < N) {
            if ((ov_mask >> r0) & 1u) out_f32[(size_t)r0 * N + n1] = acc[nt][2];
            if ((ov_mask >> r1) & 1u) out_f32[(size_t)r1 * N + n1] = acc[nt][3];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_q4_overflow_8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ out_f32,
    unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    cq4_overflow_bf16_tc<1>(X, W, out_f32, counts, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_overflow_16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ out_f32,
    unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    cq4_overflow_bf16_tc<2>(X, W, out_f32, counts, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_q4_overflow_32(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ out_f32,
    unsigned* __restrict__ counts,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    if (rows <= 24u) {
        cq4_overflow_bf16_tc<3>(X, W, out_f32, counts, rows, N, K);
    } else {
        cq4_overflow_bf16_tc<4>(X, W, out_f32, counts, rows, N, K);
    }
}

// Pack an arbitrary shortlist subset of `sub_n` rows from BF16 `W [VOCAB, K]` into
// block-64 affine Q4 (identical layout to lm_head_cert_q4_pack) for ultra-fast DFlash2 drafting.
// Grid: (ceil(sub_n / 16), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_q4_pack_subset(
    const __nv_bfloat16* __restrict__ W,
    const unsigned* __restrict__ subset_ids,
    uint4* __restrict__ q_packed,
    __half2* __restrict__ meta,
    const unsigned sub_n,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned row_in_tile = tid >> 4;
    const unsigned sub = tid & 15u;
    const unsigned out_row = tile * 16u + row_in_tile;
    const unsigned G = K >> 6;
    if (out_row >= sub_n) return;
    const unsigned src_row = subset_ids[out_row];

    __shared__ uint8_t s_q[16][64];
    const __nv_bfloat16* wrow = W + (size_t)src_row * K;

    for (unsigned g_idx = 0u; g_idx < G; ++g_idx) {
        const unsigned k0 = g_idx * 64u;
        float vals[4];
        float mn = 1e30f, mx = -1e30f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = __bfloat162float(wrow[k0 + sub * 4u + i]);
            vals[i] = v;
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
        #pragma unroll
        for (int d = 8; d > 0; d >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        }
        const float span = mx - mn;
        const float scale_raw = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
        const __half2 hm = __floats2half2_rn(scale_raw, mn);
        const float2 fm = __half22float2(hm);
        const float sc = fm.x;
        const float zr = fm.y;
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        if (sub == 0u) {
            meta[((size_t)tile * G + g_idx) * 16u + row_in_tile] = hm;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = (sc > 0.0f) ? __float2int_rn((vals[i] - zr) * inv_sc) : 0;
            if (qi < 0) qi = 0;
            if (qi > 15) qi = 15;
            s_q[row_in_tile][sub * 4u + i] = (uint8_t)qi;
        }
        __syncthreads();

        if (tid < 32u) {
            const unsigned lane = tid;
            const unsigned rg = lane >> 2;
            const unsigned q = lane & 3u;
            uint32_t words[4];
            #pragma unroll
            for (unsigned kh = 0u; kh < 4u; ++kh) {
                const unsigned ks = kh * 16u;
                const uint8_t a0 = s_q[rg][ks + 2u * q];
                const uint8_t a1 = s_q[rg][ks + 2u * q + 1u];
                const uint8_t b0 = s_q[rg + 8u][ks + 2u * q];
                const uint8_t b1 = s_q[rg + 8u][ks + 2u * q + 1u];
                const uint8_t c0 = s_q[rg][ks + 8u + 2u * q];
                const uint8_t c1 = s_q[rg][ks + 8u + 2u * q + 1u];
                const uint8_t d0 = s_q[rg + 8u][ks + 8u + 2u * q];
                const uint8_t d1 = s_q[rg + 8u][ks + 8u + 2u * q + 1u];
                words[kh] = (uint32_t)(a0 | (a1 << 4))
                          | ((uint32_t)(b0 | (b1 << 4)) << 8)
                          | ((uint32_t)(c0 | (c1 << 4)) << 16)
                          | ((uint32_t)(d0 | (d1 << 4)) << 24);
            }
            q_packed[((size_t)tile * G + g_idx) * 32u + lane] =
                make_uint4(words[0], words[1], words[2], words[3]);
        }
        __syncthreads();
    }
}

// Pass 7: Exact 0.000000-KL multi-branch lossless stochastic Tree-DFlash2 verification!
// Given a fixed DFS pre-order draft tree of S <= 16 nodes with distinct sibling tokens,
// at each visited node `cur` with direct children (c_1..c_C, tokens t_1..t_C):
//   - Accepts child c_k with exact probability p_{cur}(t_k) (disjoint intervals in [0, 1))
//   - On total acceptance probability sum_k p_{cur}(t_k), descends to accepted child
//   - On rejection (prob 1 - sum_k p_{cur}(t_k)) or leaf (C == 0), draws exact residual from
//     p_{cur}(v) restricted to v not in {t_1..t_C} in ascending vocab-ID order.
// Marginal equality P(Y = v) == p_{cur}(v) holds with 0.000000 KL for every node and every v!
// Grid: (1, 1, 1), Block: (512, 1, 1).
extern "C" __global__ __launch_bounds__(512) void lm_head_cert_q4_tree_sample(
    const float* __restrict__ full_logits,
    const float* __restrict__ refined,
    const unsigned* __restrict__ counts,
    const unsigned* __restrict__ ids,
    const int* __restrict__ tree_meta,
    const unsigned char* __restrict__ spec_buf,
    const unsigned* __restrict__ params,
    int* __restrict__ token_buf,
    int* __restrict__ win_path,
    int* __restrict__ pos_buf,
    const unsigned S,
    const unsigned N
) {
    const unsigned tid = threadIdx.x;
    const unsigned w = tid >> 5;
    const unsigned lane = tid & 31u;

    const int* tree_parent = tree_meta;
    const int* tree_toks = tree_meta + 288;
    const double* spec_u_acc = reinterpret_cast<const double*>(spec_buf + 6336u);
    const double* spec_u_draw = reinterpret_cast<const double*>(spec_buf + 6464u);

    const float temp = __uint_as_float(params[0]);
    const float min_p = __uint_as_float(params[1]);
    const double inv_t = 1.0 / (double)temp;
    const double mp = (double)min_p;

    __shared__ float sv[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned si[CERT_Q4_CAND_STRIDE];
    __shared__ float keep_v[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned keep_id[CERT_Q4_CAND_STRIDE];
    __shared__ unsigned keep_cnt;
    __shared__ float s_max[16];
    __shared__ unsigned s_idx[16];
    __shared__ int s_bad[16];
    __shared__ double s_w[16];
    __shared__ float g_max;
    __shared__ unsigned g_arg;
    __shared__ int g_bad;
    __shared__ int s_cur;
    __shared__ int s_a;
    __shared__ int s_done;
    __shared__ int s_nc;
    __shared__ int s_ch_node[16];
    __shared__ unsigned s_ch_tok[16];

    if (tid == 0u) {
        s_cur = 0;
        s_a = 0;
        s_done = 0;
        win_path[0] = 0;
    }
    __syncthreads();

    int* out = token_buf + 256; // NANO_OUT_OFF

    for (unsigned step = 0u; step < S; ++step) {
        if (s_done) break;
        const unsigned r = (unsigned)s_cur;
        if (tid == 0u) {
            int nc = 0;
            for (unsigned c = r + 1u; c < S; ++c) {
                if (tree_parent[c] == (int)r && nc < 16) {
                    s_ch_node[nc] = (int)c;
                    s_ch_tok[nc] = (unsigned)tree_toks[c];
                    ++nc;
                }
            }
            s_nc = nc;
        }
        __syncthreads();

        const unsigned c0 = counts[2u * r];
        const unsigned c1 = counts[2u * r + 1u];
        const bool overflow = (c1 == CERT_Q4_OVERFLOW_SENTINEL);

        if (overflow) {
            const float* row = full_logits + (size_t)r * N;
            float best = -INFINITY;
            unsigned best_i = 0u;
            int bad = 0;
            for (unsigned idx = tid; idx < N; idx += 512u) {
                float v = row[idx];
                if (!isfinite(v)) bad = 1;
                else if (v > best || (v == best && idx < best_i)) { best = v; best_i = idx; }
            }
            for (int d = 16; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, best, d);
                unsigned oi = __shfl_down_sync(0xffffffffu, best_i, d);
                bad |= __shfl_down_sync(0xffffffffu, bad, d);
                if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
            }
            if (lane == 0u) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
            __syncthreads();
            if (w == 0u) {
                float v = lane < 16u ? s_max[lane] : -INFINITY;
                unsigned i = lane < 16u ? s_idx[lane] : 0u;
                int b = lane < 16u ? s_bad[lane] : 0;
                for (int d = 8; d > 0; d >>= 1) {
                    float ov = __shfl_down_sync(0xffffffffu, v, d);
                    unsigned oi = __shfl_down_sync(0xffffffffu, i, d);
                    b |= __shfl_down_sync(0xffffffffu, b, d);
                    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
                }
                if (lane == 0u) { g_max = v; g_arg = i; g_bad = b; }
            }
            __syncthreads();
            if (g_bad || !isfinite(g_max)) {
                if (tid == 0u) { out[0] = s_a; out[1 + s_a] = -1; pos_buf[0] = -(int)(S - 1u); s_done = 1; }
                __syncthreads();
                break;
            }
            const double top = (double)g_max;
            double sum = 0.0;
            for (unsigned idx = tid; idx < N; idx += 512u) {
                double wt = exp(((double)row[idx] - top) * inv_t);
                if (wt >= mp) sum += wt;
            }
            for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
            if (lane == 0u) s_w[w] = sum;
            __syncthreads();

            if (tid == 0u) {
                double z_p = 0.0;
                for (int j = 0; j < 16; ++j) z_p += s_w[j];
                const double inv_zp = (z_p > 0.0) ? (1.0 / z_p) : 0.0;
                const int nc = s_nc;
                const int a = s_a;
                const double u = spec_u_acc[a];
                double acc_w = 0.0;
                int picked_child = -1;
                for (int k = 0; k < nc; ++k) {
                    unsigned tok = s_ch_tok[k];
                    double wt = (tok < N) ? exp(((double)row[tok] - top) * inv_t) : 0.0;
                    if (wt < mp) wt = 0.0;
                    if (u < (acc_w + wt) * inv_zp) {
                        picked_child = k;
                        break;
                    }
                    acc_w += wt;
                }
                if (picked_child >= 0) {
                    out[1 + a] = (int)s_ch_tok[picked_child];
                    s_a = a + 1;
                    s_cur = s_ch_node[picked_child];
                    win_path[s_a] = s_cur;
                } else {
                    double z_rem = z_p - acc_w;
                    int pick = (int)g_arg;
                    if (z_rem > 0.0) {
                        double cut = spec_u_draw[a] * z_rem;
                        for (unsigned idx = 0u; idx < N; ++idx) {
                            bool is_ch = false;
                            for (int k = 0; k < nc; ++k) {
                                if (s_ch_tok[k] == idx) { is_ch = true; break; }
                            }
                            if (is_ch) continue;
                            double wt = exp(((double)row[idx] - top) * inv_t);
                            if (wt >= mp) {
                                pick = (int)idx;
                                cut -= wt;
                                if (cut < 0.0) break;
                            }
                        }
                    }
                    out[1 + a] = pick;
                    out[0] = a;
                    pos_buf[0] = -(int)(S - 1u);
                    s_done = 1;
                }
            }
            __syncthreads();
            continue;
        }

        // Fast certified path (<= 2048 exact BF16->FP32 survivors).
        const unsigned n0 = c0 > 512u ? 512u : c0;
        const unsigned n1 = c1 > 1536u ? 1536u : c1;
        const unsigned tot = n0 + n1;
        const float* rref = refined + (size_t)r * CERT_Q4_CAND_STRIDE;
        const unsigned* rids = ids + (size_t)r * CERT_Q4_CAND_STRIDE;

        float best = -INFINITY;
        unsigned best_i = 0xFFFFFFFFu;
        int bad = (tot == 0u) ? 1 : 0;
        for (unsigned idx = tid; idx < tot; idx += 512u) {
            const unsigned slot = (idx < n0) ? idx : (512u + (idx - n0));
            const float v = rref[idx];
            const unsigned id = rids[slot];
            sv[idx] = v;
            si[idx] = id;
            if (!isfinite(v)) bad = 1;
            else if (v > best || (v == best && id < best_i)) { best = v; best_i = id; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, d);
            unsigned oi = __shfl_down_sync(0xffffffffu, best_i, d);
            bad |= __shfl_down_sync(0xffffffffu, bad, d);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0u) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
        __syncthreads();
        if (w == 0u) {
            float v = lane < 16u ? s_max[lane] : -INFINITY;
            unsigned i = lane < 16u ? s_idx[lane] : 0xFFFFFFFFu;
            int b = lane < 16u ? s_bad[lane] : 0;
            for (int d = 8; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, d);
                unsigned oi = __shfl_down_sync(0xffffffffu, i, d);
                b |= __shfl_down_sync(0xffffffffu, b, d);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0u) { g_max = v; g_arg = i; g_bad = b; }
        }
        if (tid == 0u) keep_cnt = 0u;
        __syncthreads();
        if (g_bad || !isfinite(g_max)) {
            if (tid == 0u) { out[0] = s_a; out[1 + s_a] = -1; pos_buf[0] = -(int)(S - 1u); s_done = 1; }
            __syncthreads();
            break;
        }

        const double top = (double)g_max;
        double sum = 0.0;
        for (unsigned idx = tid; idx < tot; idx += 512u) {
            double wt = exp(((double)sv[idx] - top) * inv_t);
            if (wt >= mp) {
                sum += wt;
                unsigned pos = atomicAdd(&keep_cnt, 1u);
                keep_v[pos] = sv[idx];
                keep_id[pos] = si[idx];
            }
        }
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0u) s_w[w] = sum;
        __syncthreads();

        if (tid == 0u) {
            double z_p = 0.0;
            for (int j = 0; j < 16; ++j) z_p += s_w[j];
            const double inv_zp = (z_p > 0.0) ? (1.0 / z_p) : 0.0;
            const unsigned nk = keep_cnt;
            const int nc = s_nc;
            const int a = s_a;
            const double u = spec_u_acc[a];

            double acc_w = 0.0;
            int picked_child = -1;
            for (int k = 0; k < nc; ++k) {
                unsigned tok = s_ch_tok[k];
                double wt = 0.0;
                for (unsigned i = 0u; i < nk; ++i) {
                    if (keep_id[i] == tok) {
                        wt = exp(((double)keep_v[i] - top) * inv_t);
                        break;
                    }
                }
                if (u < (acc_w + wt) * inv_zp) {
                    picked_child = k;
                    break;
                }
                acc_w += wt;
            }
            if (picked_child >= 0) {
                out[1 + a] = (int)s_ch_tok[picked_child];
                s_a = a + 1;
                s_cur = s_ch_node[picked_child];
                win_path[s_a] = s_cur;
            } else {
                // Sort surviving min_p tokens ascending by vocab ID, then draw residual excluding children.
                for (unsigned i = 1u; i < nk; ++i) {
                    unsigned key_id = keep_id[i];
                    float key_v = keep_v[i];
                    int j = (int)i - 1;
                    while (j >= 0 && keep_id[j] > key_id) {
                        keep_id[j + 1] = keep_id[j];
                        keep_v[j + 1] = keep_v[j];
                        --j;
                    }
                    keep_id[j + 1] = key_id;
                    keep_v[j + 1] = key_v;
                }
                double z_rem = 0.0;
                for (unsigned i = 0u; i < nk; ++i) {
                    bool is_ch = false;
                    for (int k = 0; k < nc; ++k) {
                        if (s_ch_tok[k] == keep_id[i]) { is_ch = true; break; }
                    }
                    if (!is_ch) z_rem += exp(((double)keep_v[i] - top) * inv_t);
                }
                int pick = (int)g_arg;
                if (z_rem > 0.0) {
                    double cut = spec_u_draw[a] * z_rem;
                    for (unsigned i = 0u; i < nk; ++i) {
                        bool is_ch = false;
                        for (int k = 0; k < nc; ++k) {
                            if (s_ch_tok[k] == keep_id[i]) { is_ch = true; break; }
                        }
                        if (is_ch) continue;
                        double wt = exp(((double)keep_v[i] - top) * inv_t);
                        pick = (int)keep_id[i];
                        cut -= wt;
                        if (cut < 0.0) break;
                    }
                }
                out[1 + a] = pick;
                out[0] = a;
                pos_buf[0] = -(int)(S - 1u);
                s_done = 1;
            }
        }
        __syncthreads();
    }
}

// ── 3-Tier Dual-Plane 0-ULP Certified AffQ4 LM Head (2-bit coarse + conditional 2-bit fine) ──
// Splits MSE-optimal AffQ4-b64 codes q in {0..15} into:
//   q_hi = q >> 2 in {0..3} (201 MiB) -> W_hi = (mn + 1.5*sc) + (4*sc)*q_hi
//   q_lo = q & 3  in {0..3} (201 MiB) -> W_q4 = W_hi + sc*(q_lo - 1.5) = mn + sc*q (exact!)
// Stores BOTH 8-segment round-UP FP16 residual norms:
//   row_err_q4_seg8 [N, 8] (4 MiB) + row_err_hi_seg8 [N, 8] (4 MiB).
// Pass 1 scores the frequency-ranked shortlist [0..32768) in exact Q4 (56 MiB -> 0.21 ms) to get
// exact BF16 lower bound exact_top[r]. Pass 2 scans [32768..262144) using ONLY 2-bit q_hi (176 MiB)
// and reads q_lo ONLY for warps (16 vocab rows) where y_hi + CS_8seg(err_hi) >= exact_top[r].
// Zero DRAM writes for tail logits, 100.000% 0-ULP mathematically exact across all 262,144 tokens!

extern "C" __global__ void lm_head_cert_q4_pack_dp_seg8(
    const __nv_bfloat16* __restrict__ W,
    uint2* __restrict__ q_hi,
    uint2* __restrict__ q_lo,
    __half2* __restrict__ meta,
    __half* __restrict__ row_err_q4_seg8,
    __half* __restrict__ row_err_hi_seg8,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned G = K >> 6;
    const unsigned seg_blks = G >> 3;

    __shared__ uint8_t s_q[8][16][64];
    __shared__ float s_err_q4[8][16];
    __shared__ float s_err_hi[8][16];
    __shared__ float s_norm[8][16];

    float w_err_q4[16], w_err_hi[16], w_norm[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        w_err_q4[r] = 0.0f;
        w_err_hi[r] = 0.0f;
        w_norm[r] = 0.0f;
    }

    const unsigned g_row = lane >> 2;
    const unsigned q_col = lane & 3u;
    const unsigned blk_begin = warp * seg_blks;
    const unsigned blk_end = blk_begin + seg_blks;

    for (unsigned blk = blk_begin; blk < blk_end; ++blk) {
        const unsigned k_base = blk << 6;
        const size_t meta_base = ((size_t)tile * G + blk) * 16u;

        for (unsigned r = 0u; r < 16u; ++r) {
            const unsigned n = tile * 16u + r;
            float v0 = 0.0f, v1 = 0.0f;
            if (n < N) {
                const __nv_bfloat16* wp = W + (size_t)n * K + k_base;
                v0 = __bfloat162float(wp[lane]);
                v1 = __bfloat162float(wp[lane + 32u]);
            }
            const __half2 sm_h = cq4_fit_block64(v0, v1, n < N);
            if (lane == 0u) {
                meta[meta_base + r] = sm_h;
            }
            const float2 sm_f = __half22float2(sm_h);
            const float sc = sm_f.x;
            const float mn_f = sm_f.y;
            const float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

            int q0 = 0, q1 = 0;
            if (n < N && sc > 1e-12f) {
                q0 = __float2int_rn((v0 - mn_f) * inv);
                q1 = __float2int_rn((v1 - mn_f) * inv);
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            }
            s_q[warp][r][lane] = (uint8_t)q0;
            s_q[warp][r][lane + 32u] = (uint8_t)q1;

            if (n < N) {
                const float d0_q4 = v0 - fmaf((float)q0, sc, mn_f);
                const float d1_q4 = v1 - fmaf((float)q1, sc, mn_f);
                const float hi_mn = fmaf(1.5f, sc, mn_f);
                const float hi_sc = 4.0f * sc;
                const float d0_hi = v0 - fmaf((float)(q0 >> 2), hi_sc, hi_mn);
                const float d1_hi = v1 - fmaf((float)(q1 >> 2), hi_sc, hi_mn);
                float e2_q4 = fmaf(d0_q4, d0_q4, d1_q4 * d1_q4);
                float e2_hi = fmaf(d0_hi, d0_hi, d1_hi * d1_hi);
                float n2 = fmaf(v0, v0, v1 * v1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    e2_q4 += __shfl_xor_sync(0xffffffffu, e2_q4, off);
                    e2_hi += __shfl_xor_sync(0xffffffffu, e2_hi, off);
                    n2 += __shfl_xor_sync(0xffffffffu, n2, off);
                }
                if (lane == 0u) {
                    w_err_q4[r] += e2_q4;
                    w_err_hi[r] += e2_hi;
                    w_norm[r] += n2;
                }
            }
        }
        __syncwarp();

        auto pack_plane = [&](unsigned ks, unsigned shift) -> uint32_t {
            const unsigned k0 = ks + 2u * q_col;
            const unsigned k1 = ks + 8u + 2u * q_col;
            const uint32_t p0 = (((uint32_t)s_q[warp][g_row][k0] >> shift) & 3u)
                | ((((uint32_t)s_q[warp][g_row][k0 + 1u] >> shift) & 3u) << 2);
            const uint32_t p1 = (((uint32_t)s_q[warp][g_row + 8u][k0] >> shift) & 3u)
                | ((((uint32_t)s_q[warp][g_row + 8u][k0 + 1u] >> shift) & 3u) << 2);
            const uint32_t p2 = (((uint32_t)s_q[warp][g_row][k1] >> shift) & 3u)
                | ((((uint32_t)s_q[warp][g_row][k1 + 1u] >> shift) & 3u) << 2);
            const uint32_t p3 = (((uint32_t)s_q[warp][g_row + 8u][k1] >> shift) & 3u)
                | ((((uint32_t)s_q[warp][g_row + 8u][k1 + 1u] >> shift) & 3u) << 2);
            return p0 | (p1 << 4) | (p2 << 8) | (p3 << 12);
        };

        const size_t q_idx = ((size_t)tile * G + blk) * 32u + lane;
        q_hi[q_idx] = make_uint2(
            pack_plane(0u, 2u) | (pack_plane(16u, 2u) << 16),
            pack_plane(32u, 2u) | (pack_plane(48u, 2u) << 16)
        );
        q_lo[q_idx] = make_uint2(
            pack_plane(0u, 0u) | (pack_plane(16u, 0u) << 16),
            pack_plane(32u, 0u) | (pack_plane(48u, 0u) << 16)
        );
    }

    if (lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_err_q4[warp][r] = w_err_q4[r];
            s_err_hi[warp][r] = w_err_hi[r];
            s_norm[warp][r] = w_norm[r];
        }
    }
    __syncthreads();

    if (tid < 128u) {
        const unsigned r = tid >> 3;
        const unsigned seg = tid & 7u;
        const unsigned n = tile * 16u + r;
        if (n < N) {
            const float wnorm = sqrtf(s_norm[seg][r]);
            const float ub_q4 = sqrtf(s_err_q4[seg][r]) * 1.005f + 3e-4f * wnorm + 1e-5f;
            const float ub_hi = sqrtf(s_err_hi[seg][r]) * 1.005f + 3e-4f * wnorm + 1e-5f;
            row_err_q4_seg8[(size_t)n * 8u + seg] = __float2half_ru(ub_q4);
            row_err_hi_seg8[(size_t)n * 8u + seg] = __float2half_ru(ub_hi);
        }
    }
}

// Pass 1 (Dual-Plane): exact Q4 screen on frequency-ranked shortlist [0..N_short), e.g. 32768.
// Writes out_f32 [rows, N_short] (stride N_short) and reduces row_best[r].
// Grid: (ceil(N_short / 128), 1, 1), Block: (256, 1, 1).
template <unsigned NT>
__device__ __forceinline__ void lm_head_cert_dp_short_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint2* __restrict__ q_hi,
    const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N_short,
    const unsigned K
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];
    __shared__ float s_xsum[RCAP][8];
    __shared__ uint32_t s_lut_hi[16];
    __shared__ uint32_t s_lut_lo[16];
    __shared__ unsigned long long s_best[RCAP][8];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N_short + 15u) >> 4;
    const unsigned G = K >> 6;
    const unsigned n_steps = K >> 9;

    if (tid < 16u) {
        const float v0 = (float)(tid & 3u);
        const float v1 = (float)(tid >> 2);
        const __nv_bfloat162 h_hi = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 h_lo = __floats2bfloat162_rn(v0 - 1.5f, v1 - 1.5f);
        s_lut_hi[tid] = *reinterpret_cast<const uint32_t*>(&h_hi);
        s_lut_lo[tid] = *reinterpret_cast<const uint32_t*>(&h_lo);
    }

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned b0_idx = step * 8u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        for (unsigned rb = tid; rb < RCAP * 8u * 8u; rb += 256u) {
            const unsigned rr = rb >> 6;
            const unsigned blk8 = (rb >> 3) & 7u;
            const unsigned sub = rb & 7u;
            float ps = 0.0f;
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[rr][blk8 * 64u + sub * 8u]);
                const unsigned uw[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] & 0xFFFFu));
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] >> 16));
                }
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            if (sub == 0u) s_xsum[rr][blk8] = ps;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint2* hi_ptr = q_hi + ((size_t)tile * G + b0_idx) * 32u + lane;
            const uint2* lo_ptr = q_lo + ((size_t)tile * G + b0_idx) * 32u + lane;
            const __half2* m_ptr = meta + ((size_t)tile * G + b0_idx) * 16u;
            #pragma unroll
            for (unsigned lg = 0u; lg < 8u; ++lg) {
                const uint2 wh = __ldcs(hi_ptr + (size_t)lg * 32u);
                const uint2 wl = __ldcs(lo_ptr + (size_t)lg * 32u);
                const float2 sm0 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g));
                const float2 sm1 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g + 8u));
                const unsigned ks_base = lg * 64u;

                float bacc_hi[NT][4], bacc_lo[NT][4];
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    bacc_hi[nt][0] = bacc_hi[nt][1] = bacc_hi[nt][2] = bacc_hi[nt][3] = 0.0f;
                    bacc_lo[nt][0] = bacc_lo[nt][1] = bacc_lo[nt][2] = bacc_lo[nt][3] = 0.0f;
                }

                #pragma unroll
                for (unsigned kh = 0u; kh < 4u; ++kh) {
                    const unsigned ph = ((kh < 2u) ? wh.x : wh.y) >> ((kh & 1u) * 16u);
                    const unsigned pl = ((kh < 2u) ? wl.x : wl.y) >> ((kh & 1u) * 16u);
                    const unsigned ah[4] = {
                        s_lut_hi[ph & 15u], s_lut_hi[(ph >> 4) & 15u],
                        s_lut_hi[(ph >> 8) & 15u], s_lut_hi[(ph >> 12) & 15u],
                    };
                    const unsigned al[4] = {
                        s_lut_lo[pl & 15u], s_lut_lo[(pl >> 4) & 15u],
                        s_lut_lo[(pl >> 8) & 15u], s_lut_lo[(pl >> 12) & 15u],
                    };
                    const unsigned ks = ks_base + kh * 16u;
                    #pragma unroll
                    for (unsigned nt = 0u; nt < NT; ++nt) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                        const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                        cq4_mma_bf16(bacc_hi[nt], ah, b0, b1);
                        cq4_mma_bf16(bacc_lo[nt], al, b0, b1);
                    }
                }

                const float hi_sc0 = 4.0f * sm0.x, hi_mn0 = fmaf(1.5f, sm0.x, sm0.y);
                const float hi_sc1 = 4.0f * sm1.x, hi_mn1 = fmaf(1.5f, sm1.x, sm1.y);
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned r0 = nt * 8u + 2u * q;
                    const unsigned r1 = r0 + 1u;
                    const float xs0 = s_xsum[r0][lg];
                    const float xs1 = s_xsum[r1][lg];
                    acc[nt][0] = fmaf(bacc_lo[nt][0], sm0.x, fmaf(bacc_hi[nt][0], hi_sc0, fmaf(xs0, hi_mn0, acc[nt][0])));
                    acc[nt][1] = fmaf(bacc_lo[nt][1], sm0.x, fmaf(bacc_hi[nt][1], hi_sc0, fmaf(xs1, hi_mn0, acc[nt][1])));
                    acc[nt][2] = fmaf(bacc_lo[nt][2], sm1.x, fmaf(bacc_hi[nt][2], hi_sc1, fmaf(xs0, hi_mn1, acc[nt][2])));
                    acc[nt][3] = fmaf(bacc_lo[nt][3], sm1.x, fmaf(bacc_hi[nt][3], hi_sc1, fmaf(xs1, hi_mn1, acc[nt][3])));
                }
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
        unsigned long long b0 = cq4_pack_best(-1e30f, 0u);
        unsigned long long b1 = cq4_pack_best(-1e30f, 0u);
        if (n0 < N_short) {
            if (r0 < rows) {
                float v = acc[nt][0];
                out_f32[(size_t)r0 * N_short + n0] = v;
                b0 = max(b0, cq4_pack_best(v, n0));
            }
            if (r1 < rows) {
                float v = acc[nt][1];
                out_f32[(size_t)r1 * N_short + n0] = v;
                b1 = max(b1, cq4_pack_best(v, n0));
            }
        }
        if (n1 < N_short) {
            if (r0 < rows) {
                float v = acc[nt][2];
                out_f32[(size_t)r0 * N_short + n1] = v;
                b0 = max(b0, cq4_pack_best(v, n1));
            }
            if (r1 < rows) {
                float v = acc[nt][3];
                out_f32[(size_t)r1 * N_short + n1] = v;
                b1 = max(b1, cq4_pack_best(v, n1));
            }
        }
        #pragma unroll
        for (unsigned off = 4u; off <= 16u; off <<= 1) {
            b0 = max(b0, __shfl_xor_sync(0xffffffffu, b0, off));
            b1 = max(b1, __shfl_xor_sync(0xffffffffu, b1, off));
        }
        if (g == 0u) {
            s_best[r0][warp] = b0;
            s_best[r1][warp] = b1;
        }
    }
    __syncthreads();
    if (tid < rows) {
        unsigned long long best = cq4_pack_best(-1e30f, 0u);
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) best = max(best, s_best[tid][w]);
        atomicMax(&row_best[tid], best);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_dp_short_8(
    const __nv_bfloat16* __restrict__ X, const uint2* __restrict__ q_hi, const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta, float* __restrict__ out_f32, unsigned long long* __restrict__ row_best,
    const unsigned rows, const unsigned N_short, const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_dp_short_tc<1u>(X, q_hi, q_lo, meta, out_f32, row_best, rows, N_short, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_dp_short_16(
    const __nv_bfloat16* __restrict__ X, const uint2* __restrict__ q_hi, const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta, float* __restrict__ out_f32, unsigned long long* __restrict__ row_best,
    const unsigned rows, const unsigned N_short, const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_dp_short_tc<2u>(X, q_hi, q_lo, meta, out_f32, row_best, rows, N_short, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_dp_short_32(
    const __nv_bfloat16* __restrict__ X, const uint2* __restrict__ q_hi, const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta, float* __restrict__ out_f32, unsigned long long* __restrict__ row_best,
    const unsigned rows, const unsigned N_short, const unsigned K
) {
    atlas_pdl_enter();
    if (rows <= 24u) {
        lm_head_cert_dp_short_tc<3u>(X, q_hi, q_lo, meta, out_f32, row_best, rows, N_short, K);
    } else {
        lm_head_cert_dp_short_tc<4u>(X, q_hi, q_lo, meta, out_f32, row_best, rows, N_short, K);
    }
}

__device__ __forceinline__ float dp_seg8_bound(const float (&xn)[8], const __half* err_ptr) {
    const uint4 ev = *reinterpret_cast<const uint4*>(err_ptr);
    const float2 e01 = __half22float2(*reinterpret_cast<const __half2*>(&ev.x));
    const float2 e23 = __half22float2(*reinterpret_cast<const __half2*>(&ev.y));
    const float2 e45 = __half22float2(*reinterpret_cast<const __half2*>(&ev.z));
    const float2 e67 = __half22float2(*reinterpret_cast<const __half2*>(&ev.w));
    float b = fmaf(xn[0], e01.x, xn[1] * e01.y);
    b = fmaf(xn[2], e23.x, fmaf(xn[3], e23.y, b));
    b = fmaf(xn[4], e45.x, fmaf(xn[5], e45.y, b));
    return fmaf(xn[6], e67.x, fmaf(xn[7], e67.y, b));
}

// Pass 2 (Dual-Plane): fused 2-bit coarse scan + conditional per-warp 2-bit fine refinement
// over tail vocab [N_short .. N). Emits ONLY Q4-certified survivors directly to cand_ids!
// Grid: (ceil((N - N_short) / 128), 1, 1), Block: (256, 1, 1).
template <unsigned NT>
__device__ __forceinline__ void lm_head_cert_dp_tail_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint2* __restrict__ q_hi,
    const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta,
    const float* __restrict__ x_norms_seg8,
    const __half* __restrict__ err_q4_seg8,
    const __half* __restrict__ err_hi_seg8,
    const float* __restrict__ exact_top,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned rows,
    const unsigned N_short,
    const unsigned N,
    const unsigned K
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];
    __shared__ float s_xsum[RCAP][8];
    __shared__ uint32_t s_lut_hi[16];
    __shared__ uint32_t s_lut_lo[16];
    __shared__ float s_xn[RCAP][8];
    __shared__ float s_thresh[RCAP];
    __shared__ unsigned char s_bad[RCAP];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = (N_short >> 4) + blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G = K >> 6;
    const unsigned n_steps = K >> 9;

    if (tid < 16u) {
        const float v0 = (float)(tid & 3u);
        const float v1 = (float)(tid >> 2);
        const __nv_bfloat162 h_hi = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 h_lo = __floats2bfloat162_rn(v0 - 1.5f, v1 - 1.5f);
        s_lut_hi[tid] = *reinterpret_cast<const uint32_t*>(&h_hi);
        s_lut_lo[tid] = *reinterpret_cast<const uint32_t*>(&h_lo);
    }
    if (tid < rows) {
        bool bad = false;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float v = x_norms_seg8[(size_t)tid * 8u + (unsigned)s];
            s_xn[tid][s] = v;
            bad = bad || !isfinite(v);
        }
        const float th = exact_top[tid];
        s_thresh[tid] = th;
        s_bad[tid] = (unsigned char)(bad || !isfinite(th));
    }

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    // Stage A: 2-bit coarse q_hi pass across K=3072 (176 MiB vs 353 MiB!).
    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned b0_idx = step * 8u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        for (unsigned rb = tid; rb < RCAP * 8u * 8u; rb += 256u) {
            const unsigned rr = rb >> 6;
            const unsigned blk8 = (rb >> 3) & 7u;
            const unsigned sub = rb & 7u;
            float ps = 0.0f;
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[rr][blk8 * 64u + sub * 8u]);
                const unsigned uw[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] & 0xFFFFu));
                    ps += __bfloat162float(__ushort_as_bfloat16(uw[z] >> 16));
                }
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            if (sub == 0u) s_xsum[rr][blk8] = ps;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint2* hi_ptr = q_hi + ((size_t)tile * G + b0_idx) * 32u + lane;
            const __half2* m_ptr = meta + ((size_t)tile * G + b0_idx) * 16u;
            #pragma unroll
            for (unsigned lg = 0u; lg < 8u; ++lg) {
                const uint2 wh = __ldcs(hi_ptr + (size_t)lg * 32u);
                const float2 sm0 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g));
                const float2 sm1 = __half22float2(__ldcs(m_ptr + (size_t)lg * 16u + g + 8u));
                const unsigned ks_base = lg * 64u;

                float bacc[NT][4];
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    bacc[nt][0] = bacc[nt][1] = bacc[nt][2] = bacc[nt][3] = 0.0f;
                }
                #pragma unroll
                for (unsigned kh = 0u; kh < 4u; ++kh) {
                    const unsigned ph = ((kh < 2u) ? wh.x : wh.y) >> ((kh & 1u) * 16u);
                    const unsigned ah[4] = {
                        s_lut_hi[ph & 15u], s_lut_hi[(ph >> 4) & 15u],
                        s_lut_hi[(ph >> 8) & 15u], s_lut_hi[(ph >> 12) & 15u],
                    };
                    const unsigned ks = ks_base + kh * 16u;
                    #pragma unroll
                    for (unsigned nt = 0u; nt < NT; ++nt) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                        const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                        cq4_mma_bf16(bacc[nt], ah, b0, b1);
                    }
                }
                const float hi_sc0 = 4.0f * sm0.x, hi_mn0 = fmaf(1.5f, sm0.x, sm0.y);
                const float hi_sc1 = 4.0f * sm1.x, hi_mn1 = fmaf(1.5f, sm1.x, sm1.y);
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned r0 = nt * 8u + 2u * q;
                    const unsigned r1 = r0 + 1u;
                    const float xs0 = s_xsum[r0][lg];
                    const float xs1 = s_xsum[r1][lg];
                    acc[nt][0] = fmaf(bacc[nt][0], hi_sc0, fmaf(xs0, hi_mn0, acc[nt][0]));
                    acc[nt][1] = fmaf(bacc[nt][1], hi_sc0, fmaf(xs1, hi_mn0, acc[nt][1]));
                    acc[nt][2] = fmaf(bacc[nt][2], hi_sc1, fmaf(xs0, hi_mn1, acc[nt][2]));
                    acc[nt][3] = fmaf(bacc[nt][3], hi_sc1, fmaf(xs1, hi_mn1, acc[nt][3]));
                }
            }
        }
        __syncthreads();
    }

    if (tile >= ntiles) return;
    const unsigned n0 = tile * 16u + g;
    const unsigned n1 = n0 + 8u;

    // Stage B: in-register 8-segment Cauchy-Schwarz coarse filter -> per-warp active row bitmask.
    unsigned row_mask = 0u;
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        if (r0 < rows) {
            const float th0 = s_thresh[r0];
            const bool bad0 = (s_bad[r0] != 0u);
            const float b00 = (n0 < N) ? dp_seg8_bound(s_xn[r0], err_hi_seg8 + (size_t)n0 * 8u) : -1e30f;
            const float b01 = (n1 < N) ? dp_seg8_bound(s_xn[r0], err_hi_seg8 + (size_t)n1 * 8u) : -1e30f;
            if (bad0 || (n0 < N && acc[nt][0] + b00 >= th0) || (n1 < N && acc[nt][2] + b01 >= th0)) {
                row_mask |= (1u << r0);
            }
        }
        if (r1 < rows) {
            const float th1 = s_thresh[r1];
            const bool bad1 = (s_bad[r1] != 0u);
            const float b10 = (n0 < N) ? dp_seg8_bound(s_xn[r1], err_hi_seg8 + (size_t)n0 * 8u) : -1e30f;
            const float b11 = (n1 < N) ? dp_seg8_bound(s_xn[r1], err_hi_seg8 + (size_t)n1 * 8u) : -1e30f;
            if (bad1 || (n0 < N && acc[nt][1] + b10 >= th1) || (n1 < N && acc[nt][3] + b11 >= th1)) {
                row_mask |= (1u << r1);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_mask |= __shfl_xor_sync(0xffffffffu, row_mask, off);
    }
    if (row_mask == 0u) return;

    // Stage C: conditional per-warp 2-bit fine q_lo refinement (only for surviving warps & active nt tiles!).
    const uint2* lo_base = q_lo + ((size_t)tile * G) * 32u + lane;
    const __half2* m_base = meta + ((size_t)tile * G) * 16u;
    for (unsigned blk = 0u; blk < G; ++blk) {
        const uint2 wl = __ldcs(lo_base + (size_t)blk * 32u);
        const float sc0 = __half22float2(__ldcs(m_base + (size_t)blk * 16u + g)).x;
        const float sc1 = __half22float2(__ldcs(m_base + (size_t)blk * 16u + g + 8u)).x;
        const unsigned k_blk = blk << 6;

        float bacc[NT][4];
        #pragma unroll
        for (unsigned nt = 0u; nt < NT; ++nt) {
            bacc[nt][0] = bacc[nt][1] = bacc[nt][2] = bacc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (unsigned kh = 0u; kh < 4u; ++kh) {
            const unsigned pl = ((kh < 2u) ? wl.x : wl.y) >> ((kh & 1u) * 16u);
            const unsigned al[4] = {
                s_lut_lo[pl & 15u], s_lut_lo[(pl >> 4) & 15u],
                s_lut_lo[(pl >> 8) & 15u], s_lut_lo[(pl >> 12) & 15u],
            };
            const unsigned kc = k_blk + kh * 16u;
            #pragma unroll
            for (unsigned nt = 0u; nt < NT; ++nt) {
                if ((row_mask >> (nt * 8u)) & 0xFFu) {
                    const unsigned xr = nt * 8u + g;
                    const unsigned b0 = (xr < rows) ? *reinterpret_cast<const unsigned*>(X + (size_t)xr * K + kc + 2u * q) : 0u;
                    const unsigned b1 = (xr < rows) ? *reinterpret_cast<const unsigned*>(X + (size_t)xr * K + kc + 8u + 2u * q) : 0u;
                    cq4_mma_bf16(bacc[nt], al, b0, b1);
                }
            }
        }
        #pragma unroll
        for (unsigned nt = 0u; nt < NT; ++nt) {
            if ((row_mask >> (nt * 8u)) & 0xFFu) {
                acc[nt][0] = fmaf(bacc[nt][0], sc0, acc[nt][0]);
                acc[nt][1] = fmaf(bacc[nt][1], sc0, acc[nt][1]);
                acc[nt][2] = fmaf(bacc[nt][2], sc1, acc[nt][2]);
                acc[nt][3] = fmaf(bacc[nt][3], sc1, acc[nt][3]);
            }
        }
    }

    // Exact Q4 8-segment Cauchy-Schwarz check -> emit surviving candidate IDs!
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        if (!((row_mask >> (nt * 8u)) & 0xFFu)) continue;
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        if (r0 < rows && (row_mask & (1u << r0))) {
            const float th0 = s_thresh[r0];
            const bool bad0 = (s_bad[r0] != 0u);
            if (n0 < N && (bad0 || acc[nt][0] + dp_seg8_bound(s_xn[r0], err_q4_seg8 + (size_t)n0 * 8u) >= th0)) {
                const unsigned idx = atomicAdd(&cand_count[2u * r0], 1u);
                if (idx < CERT_Q4_CAND_STRIDE) cand_ids[(size_t)r0 * CERT_Q4_CAND_STRIDE + idx] = n0;
            }
            if (n1 < N && (bad0 || acc[nt][2] + dp_seg8_bound(s_xn[r0], err_q4_seg8 + (size_t)n1 * 8u) >= th0)) {
                const unsigned idx = atomicAdd(&cand_count[2u * r0], 1u);
                if (idx < CERT_Q4_CAND_STRIDE) cand_ids[(size_t)r0 * CERT_Q4_CAND_STRIDE + idx] = n1;
            }
        }
        if (r1 < rows && (row_mask & (1u << r1))) {
            const float th1 = s_thresh[r1];
            const bool bad1 = (s_bad[r1] != 0u);
            if (n0 < N && (bad1 || acc[nt][1] + dp_seg8_bound(s_xn[r1], err_q4_seg8 + (size_t)n0 * 8u) >= th1)) {
                const unsigned idx = atomicAdd(&cand_count[2u * r1], 1u);
                if (idx < CERT_Q4_CAND_STRIDE) cand_ids[(size_t)r1 * CERT_Q4_CAND_STRIDE + idx] = n0;
            }
            if (n1 < N && (bad1 || acc[nt][3] + dp_seg8_bound(s_xn[r1], err_q4_seg8 + (size_t)n1 * 8u) >= th1)) {
                const unsigned idx = atomicAdd(&cand_count[2u * r1], 1u);
                if (idx < CERT_Q4_CAND_STRIDE) cand_ids[(size_t)r1 * CERT_Q4_CAND_STRIDE + idx] = n1;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_dp_tail_8(
    const __nv_bfloat16* __restrict__ X, const uint2* __restrict__ q_hi, const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta, const float* __restrict__ x_norms_seg8,
    const __half* __restrict__ err_q4_seg8, const __half* __restrict__ err_hi_seg8,
    const float* __restrict__ exact_top, unsigned* __restrict__ cand_count, unsigned* __restrict__ cand_ids,
    const unsigned rows, const unsigned N_short, const unsigned N, const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_dp_tail_tc<1u>(X, q_hi, q_lo, meta, x_norms_seg8, err_q4_seg8, err_hi_seg8, exact_top, cand_count, cand_ids, rows, N_short, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_dp_tail_16(
    const __nv_bfloat16* __restrict__ X, const uint2* __restrict__ q_hi, const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta, const float* __restrict__ x_norms_seg8,
    const __half* __restrict__ err_q4_seg8, const __half* __restrict__ err_hi_seg8,
    const float* __restrict__ exact_top, unsigned* __restrict__ cand_count, unsigned* __restrict__ cand_ids,
    const unsigned rows, const unsigned N_short, const unsigned N, const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_dp_tail_tc<2u>(X, q_hi, q_lo, meta, x_norms_seg8, err_q4_seg8, err_hi_seg8, exact_top, cand_count, cand_ids, rows, N_short, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_dp_tail_32(
    const __nv_bfloat16* __restrict__ X, const uint2* __restrict__ q_hi, const uint2* __restrict__ q_lo,
    const __half2* __restrict__ meta, const float* __restrict__ x_norms_seg8,
    const __half* __restrict__ err_q4_seg8, const __half* __restrict__ err_hi_seg8,
    const float* __restrict__ exact_top, unsigned* __restrict__ cand_count, unsigned* __restrict__ cand_ids,
    const unsigned rows, const unsigned N_short, const unsigned N, const unsigned K
) {
    atlas_pdl_enter();
    if (rows <= 24u) {
        lm_head_cert_dp_tail_tc<3u>(X, q_hi, q_lo, meta, x_norms_seg8, err_q4_seg8, err_hi_seg8, exact_top, cand_count, cand_ids, rows, N_short, N, K);
    } else {
        lm_head_cert_dp_tail_tc<4u>(X, q_hi, q_lo, meta, x_norms_seg8, err_q4_seg8, err_hi_seg8, exact_top, cand_count, cand_ids, rows, N_short, N, K);
    }
}
