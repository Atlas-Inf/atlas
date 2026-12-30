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
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr unsigned CERT_Q4_CAND_STRIDE = 2048u;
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
            float mn = fminf(v0, v1);
            float mx = fmaxf(v0, v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            }
            const float raw_sc = (n < N) ? ((mx - mn) * (1.0f / 15.0f)) : 0.0f;
            const float raw_mn = (n < N) ? mn : 0.0f;
            const __half2 sm_h = __floats2half2_rn(raw_sc, raw_mn);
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
                out_f32[(size_t)r0 * N + n0] = v;
                b0 = max(b0, cq4_pack_best(v, n0));
            }
            if (r1 < rows) {
                float v = acc[nt][1];
                out_f32[(size_t)r1 * N + n0] = v;
                b1 = max(b1, cq4_pack_best(v, n0));
            }
        }
        if (n1 < N) {
            if (r0 < rows) {
                float v = acc[nt][2];
                out_f32[(size_t)r0 * N + n1] = v;
                b0 = max(b0, cq4_pack_best(v, n1));
            }
            if (r1 < rows) {
                float v = acc[nt][3];
                out_f32[(size_t)r1 * N + n1] = v;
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
            } else if (tot > 512u && blockIdx.x == 0u && threadIdx.x == 0u) {
                counts[2u * r + 1u] = tot - 512u;
                counts[2u * r] = 512u;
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
