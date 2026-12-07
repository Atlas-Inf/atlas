// SPDX-License-Identifier: AGPL-3.0-only
//
// Block-scaled FP8 E4M3 mHC FP16 tensor-core decode/verify collapse for
// Qwen4-35B-A3B (`ATLAS_QWEN4EXP_HC_FP8=1`).
//
// Halves DRAM weight traffic across all 81 mHC sites (~684 MB -> ~360 MB/step)
// while keeping `inject_w` ([4, 4*H], 64 KB) exact BF16 and preserving full
// contract (b) row-invariance across T = 1..64:
//   * `down_fp8` [rank, 4*H] E4M3 + `down_s` [rank, 4*H/32] FP16 (boosted x16):
//     per-32-element block scaling (256x finer than per-row). Each lane widens
//     E4M3x2 -> F16x2 in 1 instruction (`cvt.rn.f16x2.e4m3x2`) + 1 `hmul2` and
//     feeds single-pass 11-bit-mantissa FP16 MMA (`m16n8k16.f32.f16.f16.f32`),
//     halving register pressure and MMA issue count vs BF16 hi+lo split.
//   * `up_fp8` [rank, 4*H] E4M3 + `up_s` [H/32, rank] FP32 (boosted x256):
//     per-(32-col x 4-stream = 128-elem) block scaling shared across the 4
//     streams of each CTA, folded once into staged `low` B-fragments so the
//     inner loop does ONLY 1-instruction `cvt.rn.f16x2.e4m3x2` + FP16 MMA.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "../../common/atlas_pdl.cuh"

#ifndef HCM_DN_WM
#define HCM_DN_WM 3u
#endif
#ifndef HCM_DN_WK
#define HCM_DN_WK 1u
#endif
#ifndef HCM_DN_CL
#define HCM_DN_CL 8u
#endif
#ifndef HCM_DN_U
#define HCM_DN_U 4u
#endif
#ifndef HCM_DN_DN
#define HCM_DN_DN 2u
#endif
#ifndef HCM_FN_DW
#define HCM_FN_DW 32u
#endif
#ifndef HCM_FN_WK
#define HCM_FN_WK 1u
#endif
#ifndef HCM_FN_U
#define HCM_FN_U 4u
#endif
#define HCM_MAX_T 32u
#define HCM_ROWS_WM 7u
#define HCM_ROWS_DN_T 96u
#define HCM_ROWS_FN_T 64u

#ifndef HCM_LDW_HINT
#define HCM_LDW_HINT ".L2::256B"
#endif

static constexpr float HCM8_DOWN_BOOST = 16.0f;
static constexpr float HCM8_DOWN_INV_BOOST = 1.0f / 16.0f;
static constexpr float HCM8_UP_BOOST = 256.0f;
static constexpr float HCM8_UP_INV_BOOST = 1.0f / 256.0f;

__device__ __forceinline__ float hcm8_silu(float v) { return v / (1.0f + __expf(-v)); }
__device__ __forceinline__ float hcm8_sigmoid(float v) { return 1.0f / (1.0f + __expf(-v)); }

__device__ __forceinline__ void hcm8_mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hcm8_mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hcm8_split_bf16(float x0, float x1, unsigned& hi, unsigned& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    const float2 hf = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi = *reinterpret_cast<const unsigned*>(&h);
    lo = *reinterpret_cast<const unsigned*>(&l);
}

__device__ __forceinline__ unsigned hcm8_pack_f16(float x0, float x1) {
    const float c0 = fminf(fmaxf(x0, -65504.0f), 65504.0f);
    const float c1 = fminf(fmaxf(x1, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(c0, c1);
    return *reinterpret_cast<const unsigned*>(&h);
}

// 1-instruction E4M3x2 -> F16x2.
__device__ __forceinline__ unsigned hcm8_widen2_f16(uint16_t two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
    return *reinterpret_cast<const unsigned*>(&h);
}

// 2-instruction E4M3x2 -> F16x2 scaled by block FP16 scale.
__device__ __forceinline__ unsigned hcm8_widen2_f16_scaled(uint16_t two, __half2 s2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&hr), s2);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ uint2 hcm8_ld_s4(const void* p) {
    uint2 w;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(w.x), "=r"(w.y) : "l"(p));
    return w;
}
__device__ __forceinline__ void hcm8_ld_u32(const void* p, unsigned& w) {
    asm("ld.global.nc.L1::no_allocate" HCM_LDW_HINT ".u32 %0, [%1];" : "=r"(w) : "l"(p));
}
__device__ __forceinline__ void hcm8_ld_v2(const void* p, unsigned (&w)[2]) {
    asm("ld.global.nc.L1::no_allocate" HCM_LDW_HINT ".v2.u32 {%0, %1}, [%2];"
        : "=r"(w[0]), "=r"(w[1]) : "l"(p));
}
__device__ __forceinline__ void hcm8_ld_v4(const void* p, unsigned (&w)[4]) {
    asm("ld.global.nc.L1::no_allocate" HCM_LDW_HINT ".v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
}

__device__ __forceinline__ float4 hcm8_ld4(const float* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float2 hcm8_ld2(const float* p) {
    float2 v;
    asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
}

// ── load-time block-32 BF16 -> E4M3 quantizer for down_w ──────────────────
// Grid: (rows, cols / 32, 1), Block: (32, 1, 1).
// Writes dst [rows, cols] E4M3 and blk_scale [rows, cols / 32] FP16 (boosted x16).
extern "C" __global__ void hc_quant_down_blk32_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint16_t* __restrict__ blk_scale,
    const unsigned rows,
    const unsigned cols
) {
    const unsigned r = blockIdx.x;
    const unsigned blk = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned n_blks = cols >> 5;
    if (r >= rows || blk >= n_blks) return;

    const size_t idx = (size_t)r * cols + (size_t)blk * 32u + lane;
    const float v = __bfloat162float(src[idx]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc_raw = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
    const __half sc_h = __float2half_rn(fminf(sc_raw * HCM8_DOWN_BOOST, 65504.0f));
    const float sc_eff = __half2float(sc_h) * HCM8_DOWN_INV_BOOST;
    const float inv = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    if (lane == 0u) {
        blk_scale[(size_t)r * n_blks + blk] = *reinterpret_cast<const uint16_t*>(&sc_h);
    }
    dst[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
}

// ── load-time block-(32x4) BF16 -> E4M3 quantizer for up_w ────────────────
// Grid: (rows, H / 32, 1), Block: (128, 1, 1).
// Writes dst [rows, 4*H] E4M3 and blk_scale [H / 32, rows] FP32 (boosted x256)
// so each CTA of `hc_mma_finish_fp8` loads contiguous float4 scales along rank.
extern "C" __global__ void hc_quant_up_blk32x4_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ blk_scale,
    const unsigned rows,
    const unsigned hidden_size
) {
    const unsigned r = blockIdx.x;
    const unsigned blk = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned n_blks = hidden_size >> 5;
    if (r >= rows || blk >= n_blks) return;

    const unsigned s = tid >> 5;
    const unsigned lane = tid & 31u;
    const size_t col = (size_t)s * hidden_size + (size_t)blk * 32u + lane;
    const size_t idx = (size_t)r * (4u * hidden_size) + col;
    const float v = __bfloat162float(src[idx]);

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float s_max[4];
    if (lane == 0u) s_max[s] = amax;
    __syncthreads();
    if (tid == 0u) {
        float m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        s_max[0] = m;
        blk_scale[(size_t)blk * rows + r] = (m > 0.0f) ? (m / 448.0f * HCM8_UP_BOOST) : 0.0f;
    }
    __syncthreads();
    const float m = s_max[0];
    const float inv = (m > 0.0f) ? (448.0f / m) : 0.0f;
    dst[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
}

// ── down + injection rows (block-32 FP8 FP16-MMA down_w, exact BF16 inject_w) ─
template <unsigned NT, unsigned WM = HCM_DN_WM, unsigned DN = HCM_DN_DN>
__device__ __forceinline__ void hcm8_down(
    const float* __restrict__ normed,
    const uint8_t* __restrict__ down_fp8,
    const uint16_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w,
    float* __restrict__ low_out,
    float* __restrict__ inj_out,
    const unsigned K, const unsigned hc, const unsigned rank,
    const unsigned T, float* s_red, float* s_wk
) {
    constexpr unsigned WK = HCM_DN_WK, CL = HCM_DN_CL, U = HCM_DN_U;
    constexpr unsigned E = WM * 16u * NT * 8u;
    static_assert(DN >= 1 && U % DN == 0, "normed ring must tile the weight ring");

    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    const unsigned crank = cluster.block_rank();
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned g = lane >> 2, q = lane & 3u;
    const unsigned wm = warp % WM, wk = warp / WM;
    const unsigned rows = rank + (inject_w != nullptr ? hc : 0u);
    const unsigned rcta = blockIdx.x * WM * 16u;
    const unsigned row0 = rcta + wm * 16u;
    const unsigned kw = K / (CL * WK);
    const unsigned kslice = (crank * WK + wk) * kw;
    const unsigned kbeg = kslice + 8u * q;
    const unsigned nc = kw / 32u;

    const float* nx[NT];
    #pragma unroll
    for (unsigned nt = 0; nt < NT; ++nt) nx[nt] = normed + (size_t)min(nt * 8u + g, T - 1u) * K + kbeg;

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    const bool is_fp8_tile = (row0 < rank);
    if (is_fp8_tile) {
        const unsigned n_blks = K >> 5;
        const unsigned blk0 = kslice >> 5;
        const uint8_t* wa = down_fp8 + (size_t)(row0 + g) * K + kbeg;
        const uint8_t* wb = down_fp8 + (size_t)(row0 + g + 8u) * K + kbeg;
        const uint16_t* sa = down_s + (size_t)(row0 + g) * n_blks + blk0;
        const uint16_t* sb = down_s + (size_t)(row0 + g + 8u) * n_blks + blk0;
        unsigned wr[U][2][2];
        uint2 sa4 = hcm8_ld_s4(sa);
        uint2 sb4 = hcm8_ld_s4(sb);
        uint2 sa4_next = sa4;
        uint2 sb4_next = sb4;
        float4 nr[DN][NT][2];
        #pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            hcm8_ld_v2(wa + (size_t)u * 32u, wr[u][0]);
            hcm8_ld_v2(wb + (size_t)u * 32u, wr[u][1]);
        }
        #pragma unroll
        for (unsigned d = 0; d < DN; ++d) {
            #pragma unroll
            for (unsigned nt = 0; nt < NT; ++nt) {
                nr[d][nt][0] = hcm8_ld4(nx[nt] + d * 32u);
                nr[d][nt][1] = hcm8_ld4(nx[nt] + d * 32u + 4u);
            }
        }
        auto pick_s = [](uint2 v, unsigned u) -> uint16_t {
            const unsigned word = (u < 2u) ? v.x : v.y;
            return static_cast<uint16_t>((u & 1u) ? (word >> 16) : (word & 0xFFFFu));
        };
        auto step = [&](const unsigned u, const unsigned c, const bool rw, const bool rn) {
            const unsigned w00 = wr[u][0][0], w01 = wr[u][0][1];
            const unsigned w10 = wr[u][1][0], w11 = wr[u][1][1];
            const uint16_t s0_raw = pick_s(sa4, u);
            const uint16_t s1_raw = pick_s(sb4, u);
            if (rw) {
                hcm8_ld_v2(wa + (size_t)(c + U) * 32u, wr[u][0]);
                hcm8_ld_v2(wb + (size_t)(c + U) * 32u, wr[u][1]);
                if (u == 0u) {
                    sa4_next = hcm8_ld_s4(sa + (c + U));
                    sb4_next = hcm8_ld_s4(sb + (c + U));
                }
            }
            const __half2 sa2 = __half2half2(*reinterpret_cast<const __half*>(&s0_raw));
            const __half2 sb2 = __half2half2(*reinterpret_cast<const __half*>(&s1_raw));
            const unsigned a0[4] = {
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w00 & 0xFFFFu), sa2),
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w10 & 0xFFFFu), sb2),
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w00 >> 16), sa2),
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w10 >> 16), sb2),
            };
            const unsigned a1[4] = {
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w01 & 0xFFFFu), sa2),
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w11 & 0xFFFFu), sb2),
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w01 >> 16), sa2),
                hcm8_widen2_f16_scaled(static_cast<uint16_t>(w11 >> 16), sb2),
            };
            #pragma unroll
            for (unsigned nt = 0; nt < NT; ++nt) {
                const float4 f0 = nr[u % DN][nt][0], f1 = nr[u % DN][nt][1];
                if (rn) {
                    nr[u % DN][nt][0] = hcm8_ld4(nx[nt] + (c + DN) * 32u);
                    nr[u % DN][nt][1] = hcm8_ld4(nx[nt] + (c + DN) * 32u + 4u);
                }
                const unsigned b00 = hcm8_pack_f16(f0.x, f0.y);
                const unsigned b01 = hcm8_pack_f16(f0.z, f0.w);
                hcm8_mma_f16(acc[nt], a0, b00, b01);
                const unsigned b10 = hcm8_pack_f16(f1.x, f1.y);
                const unsigned b11 = hcm8_pack_f16(f1.z, f1.w);
                hcm8_mma_f16(acc[nt], a1, b10, b11);
            }
        };
        unsigned c0 = 0;
        for (; c0 + U < nc; c0 += U) {
            #pragma unroll
            for (unsigned u = 0; u < U; ++u) step(u, c0 + u, true, true);
            sa4 = sa4_next;
            sb4 = sb4_next;
        }
        #pragma unroll
        for (unsigned u = 0; u < U; ++u) step(u, c0 + u, false, u + DN < U);
    } else if (inject_w != nullptr && row0 < rows) {
        float al[NT][4];
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) al[nt][c] = 0.0f;
        }
        auto irow = [&](unsigned r) -> const __nv_bfloat16* {
            return r < rows ? inject_w + (size_t)(r - rank) * K : inject_w;
        };
        const __nv_bfloat16* wa = irow(row0 + g) + kbeg;
        const __nv_bfloat16* wb = irow(row0 + g + 8u) + kbeg;
        unsigned wr[U][2][4];
        float4 nr[DN][NT][2];
        #pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            hcm8_ld_v4(wa + (size_t)u * 32u, wr[u][0]);
            hcm8_ld_v4(wb + (size_t)u * 32u, wr[u][1]);
        }
        #pragma unroll
        for (unsigned d = 0; d < DN; ++d) {
            #pragma unroll
            for (unsigned nt = 0; nt < NT; ++nt) {
                nr[d][nt][0] = hcm8_ld4(nx[nt] + d * 32u);
                nr[d][nt][1] = hcm8_ld4(nx[nt] + d * 32u + 4u);
            }
        }
        auto step = [&](const unsigned u, const unsigned c, const bool rw, const bool rn) {
            unsigned a0[4] = {wr[u][0][0], wr[u][1][0], wr[u][0][1], wr[u][1][1]};
            unsigned a1[4] = {wr[u][0][2], wr[u][1][2], wr[u][0][3], wr[u][1][3]};
            if (rw) {
                hcm8_ld_v4(wa + (size_t)(c + U) * 32u, wr[u][0]);
                hcm8_ld_v4(wb + (size_t)(c + U) * 32u, wr[u][1]);
            }
            #pragma unroll
            for (unsigned nt = 0; nt < NT; ++nt) {
                const float4 f0 = nr[u % DN][nt][0], f1 = nr[u % DN][nt][1];
                if (rn) {
                    nr[u % DN][nt][0] = hcm8_ld4(nx[nt] + (c + DN) * 32u);
                    nr[u % DN][nt][1] = hcm8_ld4(nx[nt] + (c + DN) * 32u + 4u);
                }
                unsigned h0, l0, h1, l1;
                hcm8_split_bf16(f0.x, f0.y, h0, l0);
                hcm8_split_bf16(f0.z, f0.w, h1, l1);
                hcm8_mma_bf16(acc[nt], a0, h0, h1);
                hcm8_mma_bf16(al[nt], a0, l0, l1);
                hcm8_split_bf16(f1.x, f1.y, h0, l0);
                hcm8_split_bf16(f1.z, f1.w, h1, l1);
                hcm8_mma_bf16(acc[nt], a1, h0, h1);
                hcm8_mma_bf16(al[nt], a1, l0, l1);
            }
        };
        unsigned c0 = 0;
        for (; c0 + U < nc; c0 += U) {
            #pragma unroll
            for (unsigned u = 0; u < U; ++u) step(u, c0 + u, true, true);
        }
        #pragma unroll
        for (unsigned u = 0; u < U; ++u) step(u, c0 + u, false, u + DN < U);
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) acc[nt][c] += al[nt][c];
        }
    }

    auto at = [&](unsigned nt, unsigned c) {
        return (wm * 16u + g + (c >> 1) * 8u) * (NT * 8u) + nt * 8u + 2u * q + (c & 1u);
    };
    if (WK > 1 && wk > 0) {
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) s_wk[(wk - 1u) * E + at(nt, c)] = acc[nt][c];
        }
    }
    if (WK > 1) __syncthreads();
    if (wk == 0) {
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                float x = acc[nt][c];
                for (unsigned k = 1; k < WK; ++k) x += s_wk[(k - 1u) * E + at(nt, c)];
                s_red[at(nt, c)] = x;
            }
        }
    }
    cluster.sync();
    const float inv_hc = 1.0f / (float)hc;
    const float inv_hc_down = inv_hc * HCM8_DOWN_INV_BOOST;
    for (unsigned e = crank * blockDim.x + threadIdx.x; e < E; e += CL * blockDim.x) {
        float x = cluster.map_shared_rank(s_red, 0)[e];
        #pragma unroll
        for (unsigned k = 1; k < CL; ++k) x += cluster.map_shared_rank(s_red, k)[e];
        const unsigned r = rcta + e / (NT * 8u), t = e % (NT * 8u);
        if (t < T && r < rows) {
            if (r < rank) low_out[(size_t)t * rank + r] = hcm8_silu(x * inv_hc_down);
            else inj_out[(size_t)t * hc + (r - rank)] = 2.0f * hcm8_sigmoid(x * inv_hc);
        }
    }
    cluster.sync();
}

extern "C" __global__ void __cluster_dims__(1, HCM_DN_CL, 1)
__launch_bounds__(32 * HCM_DN_WM * HCM_DN_WK) hc_mma_down_fp8(
    const float* __restrict__ normed,
    const uint8_t* __restrict__ down_fp8,
    const uint16_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w,
    float* __restrict__ low_out,
    float* __restrict__ inj_out,
    const unsigned hidden_size, const unsigned hc, const unsigned rank, const unsigned T
) {
    atlas_pdl_enter();
    __shared__ float s_red[HCM_DN_WM * 16u * HCM_MAX_T];
    __shared__ float s_wk[(HCM_DN_WK > 1 ? HCM_DN_WK - 1 : 1) * HCM_DN_WM * 16u * HCM_MAX_T];
    const unsigned K = hc * hidden_size;
#define HCM8_DOWN(NT_) hcm8_down<NT_>(normed, down_fp8, down_s, inject_w, low_out, inj_out, K, hc, rank, T, s_red, s_wk)
    switch ((T + 7u) / 8u) {
    case 1: HCM8_DOWN(1); break;
    case 2: HCM8_DOWN(2); break;
    case 3: HCM8_DOWN(3); break;
    default: HCM8_DOWN(4); break;
    }
#undef HCM8_DOWN
}

// ── up + gate + stream mean (block-32x4 FP8 up_w, 1-op widen + FP16 MMA) ──
template <unsigned NT, bool DIRECT = false>
__device__ __forceinline__ void hcm8_finish(
    const float* __restrict__ normed,
    const float* __restrict__ low,
    const uint8_t* __restrict__ up_fp8,
    const float* __restrict__ up_s,
    __nv_bfloat16* __restrict__ y_out,
    const unsigned H, const unsigned rank, const unsigned T, unsigned char* smem
) {
    constexpr unsigned DW = HCM_FN_DW, MT = DW / 16u, WK = HCM_FN_WK, U = HCM_FN_U;
    static_assert(MT == 2u, "hcm8_finish expects HCM_FN_DW == 32 (MT == 2, 4 E4M3 bytes = 1 u32)");
    constexpr unsigned TOK = NT * 8u;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned g = lane >> 2, q = lane & 3u;
    const unsigned s = warp & 3u, wk = warp >> 2;
    const unsigned hc_dim = 4u * H;
    const unsigned d0 = blockIdx.x * DW;
    const unsigned nks = rank / 16u / WK;
    const unsigned ks0 = wk * nks;
    const uint8_t* ub = up_fp8 + (size_t)(16u * ks0 + 4u * q) * hc_dim + s * H + d0 + 4u * g;
    const float* up_s_blk = up_s + (size_t)blockIdx.x * rank;

    unsigned ur[U][4];
    #pragma unroll
    for (unsigned u = 0; u < U; ++u) {
        #pragma unroll
        for (unsigned e = 0; e < 4; ++e) hcm8_ld_u32(ub + (size_t)(16u * u + e) * hc_dim, ur[u][e]);
    }

    uint2* s_b = reinterpret_cast<uint2*>(smem);
    auto frag = [&](unsigned ks, unsigned nt, unsigned l) {
        const unsigned t = min(nt * 8u + (l >> 2), T - 1u);
        const unsigned r_off = 16u * ks + 4u * (l & 3u);
        const float4 f = hcm8_ld4(low + (size_t)t * rank + r_off);
        const float4 sc = *reinterpret_cast<const float4*>(up_s_blk + r_off);
        uint2 b;
        b.x = hcm8_pack_f16(f.x * sc.x, f.y * sc.y);
        b.y = hcm8_pack_f16(f.z * sc.z, f.w * sc.w);
        return b;
    };
    if constexpr (!DIRECT) {
        const unsigned nb = (rank / 16u) * NT * 32u;
        for (unsigned i = threadIdx.x; i < nb; i += blockDim.x) {
            s_b[i] = frag((i >> 5) / NT, (i >> 5) % NT, i & 31u);
        }
        __syncthreads();
    }

    float acc[MT][NT][4];
    #pragma unroll
    for (unsigned j = 0; j < MT; ++j) {
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) acc[j][nt][c] = 0.0f;
        }
    }
    auto step = [&](const unsigned u, const unsigned k, const bool reload) {
        unsigned raw[4];
        #pragma unroll
        for (unsigned e = 0; e < 4; ++e) raw[e] = ur[u][e];
        if (reload) {
            #pragma unroll
            for (unsigned e = 0; e < 4; ++e) hcm8_ld_u32(ub + (size_t)(16u * (k + U) + e) * hc_dim, ur[u][e]);
        }
        unsigned w[4][MT];
        #pragma unroll
        for (unsigned e = 0; e < 4; ++e) {
            w[e][0] = hcm8_widen2_f16(static_cast<uint16_t>(raw[e] & 0xFFFFu));
            w[e][1] = hcm8_widen2_f16(static_cast<uint16_t>(raw[e] >> 16));
        }
        uint2 b[NT];
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt)
            b[nt] = DIRECT ? frag(ks0 + k, nt, lane) : s_b[((ks0 + k) * NT + nt) * 32u + lane];
        #pragma unroll
        for (unsigned j = 0; j < MT; ++j) {
            const unsigned a[4] = {__byte_perm(w[0][j], w[1][j], 0x5410), __byte_perm(w[0][j], w[1][j], 0x7632),
                                   __byte_perm(w[2][j], w[3][j], 0x5410), __byte_perm(w[2][j], w[3][j], 0x7632)};
            #pragma unroll
            for (unsigned nt = 0; nt < NT; ++nt) {
                hcm8_mma_f16(acc[j][nt], a, b[nt].x, b[nt].y);
            }
        }
    };
    unsigned k0 = 0;
    for (; k0 + U < nks; k0 += U) {
        #pragma unroll
        for (unsigned u = 0; u < U; ++u) step(u, k0 + u, true);
    }
    #pragma unroll
    for (unsigned u = 0; u < U; ++u) step(u, k0 + u, false);
    __syncthreads();

    float v[MT][NT][4];
    #pragma unroll
    for (unsigned j = 0; j < MT; ++j) {
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) v[j][nt][c] = acc[j][nt][c] * HCM8_UP_INV_BOOST;
        }
    }
    float* s_f = reinterpret_cast<float*>(smem);
    constexpr unsigned PW = MT * NT * 4u * 32u;
    if (WK > 1) {
        if (wk > 0) {
            #pragma unroll
            for (unsigned j = 0; j < MT; ++j) {
                #pragma unroll
                for (unsigned nt = 0; nt < NT; ++nt) {
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c)
                        s_f[((wk - 1u) * 4u + s) * PW + ((j * NT + nt) * 4u + c) * 32u + lane] = v[j][nt][c];
                }
            }
        }
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (unsigned j = 0; j < MT; ++j) {
                #pragma unroll
                for (unsigned nt = 0; nt < NT; ++nt) {
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) {
                        for (unsigned k = 1; k < WK; ++k)
                            v[j][nt][c] += s_f[((k - 1u) * 4u + s) * PW + ((j * NT + nt) * 4u + c) * 32u + lane];
                    }
                }
            }
        }
        __syncthreads();
    }
    float* s_p = s_f;
    if (wk == 0) {
        #pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (unsigned c = 0; c < 2; ++c) {
                const unsigned tok = nt * 8u + 2u * q + c;
                const float* nrow = normed + (size_t)min(tok, T - 1u) * hc_dim + s * H + d0 + 2u * MT * g;
                float n[2 * MT];
                #pragma unroll
                for (unsigned x = 0; x < 2 * MT; x += 2) {
                    const float2 f = hcm8_ld2(nrow + x);
                    n[x] = f.x; n[x + 1] = f.y;
                }
                float* dst = s_p + (s * TOK + tok) * DW + 2u * MT * g;
                #pragma unroll
                for (unsigned j = 0; j < MT; ++j) {
                    dst[2 * j] = hcm8_sigmoid(v[j][nt][c]) * n[2 * j];
                    dst[2 * j + 1] = hcm8_sigmoid(v[j][nt][2 + c]) * n[2 * j + 1];
                }
            }
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < TOK * DW / 2u; i += blockDim.x) {
        const unsigned tok = i / (DW / 2u), dl = 2u * (i % (DW / 2u));
        if (tok >= T) continue;
        float m[2];
        #pragma unroll
        for (unsigned e = 0; e < 2; ++e) {
            float mixed = 0.0f;
            mixed += s_p[(0u * TOK + tok) * DW + dl + e];
            mixed += s_p[(1u * TOK + tok) * DW + dl + e];
            mixed += s_p[(2u * TOK + tok) * DW + dl + e];
            mixed += s_p[(3u * TOK + tok) * DW + dl + e];
            m[e] = mixed * 0.25f;
        }
        *reinterpret_cast<__nv_bfloat162*>(y_out + (size_t)tok * H + d0 + dl) = __floats2bfloat162_rn(m[0], m[1]);
    }
}

extern "C" __global__ void __launch_bounds__(128 * HCM_FN_WK) hc_mma_finish_fp8(
    const float* __restrict__ normed,
    const float* __restrict__ low,
    const uint8_t* __restrict__ up_fp8,
    const float* __restrict__ up_s,
    __nv_bfloat16* __restrict__ y_out,
    const unsigned hidden_size, const unsigned rank, const unsigned T
) {
    atlas_pdl_enter();
    extern __shared__ __align__(16) unsigned char hcm8_smem[];
    switch ((T + 7u) / 8u) {
    case 1: hcm8_finish<1>(normed, low, up_fp8, up_s, y_out, hidden_size, rank, T, hcm8_smem); break;
    case 2: hcm8_finish<2>(normed, low, up_fp8, up_s, y_out, hidden_size, rank, T, hcm8_smem); break;
    case 3: hcm8_finish<3>(normed, low, up_fp8, up_s, y_out, hidden_size, rank, T, hcm8_smem); break;
    default: hcm8_finish<4>(normed, low, up_fp8, up_s, y_out, hidden_size, rank, T, hcm8_smem); break;
    }
}

// ── wide verify rows (33..=64/96 rows in ONE single FP8 pass) ─────────────
extern "C" __global__ void __cluster_dims__(1, HCM_DN_CL, 1)
__launch_bounds__(32 * HCM_ROWS_WM * HCM_DN_WK) hc_mma_down_fp8_rows(
    const float* __restrict__ normed,
    const uint8_t* __restrict__ down_fp8,
    const uint16_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w,
    float* __restrict__ low_out,
    float* __restrict__ inj_out,
    const unsigned hidden_size, const unsigned hc, const unsigned rank, const unsigned T
) {
    atlas_pdl_enter();
    __shared__ float s_red[HCM_ROWS_WM * 16u * HCM_ROWS_DN_T];
    __shared__ float s_wk[HCM_DN_WK > 1 ? (HCM_DN_WK - 1) * HCM_ROWS_WM * 16u * HCM_ROWS_DN_T : 1];
    const unsigned K = hc * hidden_size;
    const unsigned g0 = blockIdx.z * HCM_ROWS_DN_T;
    const unsigned Tg = min(HCM_ROWS_DN_T, T - g0);
    normed += (size_t)g0 * K;
    low_out += (size_t)g0 * rank;
    if (inj_out != nullptr) inj_out += (size_t)g0 * hc;
#define HCM8_DOWN_R(NT_, DN_) \
    hcm8_down<NT_, HCM_ROWS_WM, DN_>(normed, down_fp8, down_s, inject_w, low_out, inj_out, K, hc, rank, Tg, s_red, s_wk)
    switch ((Tg + 7u) / 8u) {
    case 1: HCM8_DOWN_R(1, 2); break;
    case 2: HCM8_DOWN_R(2, 2); break;
    case 3: HCM8_DOWN_R(3, 2); break;
    case 4: HCM8_DOWN_R(4, 2); break;
    case 5: HCM8_DOWN_R(5, 2); break;
    case 6: HCM8_DOWN_R(6, 2); break;
    case 7: HCM8_DOWN_R(7, 2); break;
    case 8: HCM8_DOWN_R(8, 2); break;
    case 9: HCM8_DOWN_R(9, 1); break;
    case 10: HCM8_DOWN_R(10, 1); break;
    case 11: HCM8_DOWN_R(11, 1); break;
    default: HCM8_DOWN_R(12, 1); break;
    }
#undef HCM8_DOWN_R
}

extern "C" __global__ void __launch_bounds__(128 * HCM_FN_WK) hc_mma_finish_fp8_rows(
    const float* __restrict__ normed,
    const float* __restrict__ low,
    const uint8_t* __restrict__ up_fp8,
    const float* __restrict__ up_s,
    __nv_bfloat16* __restrict__ y_out,
    const unsigned hidden_size, const unsigned rank, const unsigned T
) {
    atlas_pdl_enter();
    extern __shared__ __align__(16) unsigned char hcm8_smem[];
    const unsigned g0 = blockIdx.z * HCM_ROWS_FN_T;
    const unsigned Tg = min(HCM_ROWS_FN_T, T - g0);
    normed += (size_t)g0 * 4u * hidden_size;
    low += (size_t)g0 * rank;
    y_out += (size_t)g0 * hidden_size;
#define HCM8_FIN_R(NT_) hcm8_finish<NT_, true>(normed, low, up_fp8, up_s, y_out, hidden_size, rank, Tg, hcm8_smem)
    switch ((Tg + 7u) / 8u) {
    case 1: HCM8_FIN_R(1); break;
    case 2: HCM8_FIN_R(2); break;
    case 3: HCM8_FIN_R(3); break;
    case 4: HCM8_FIN_R(4); break;
    case 5: HCM8_FIN_R(5); break;
    case 6: HCM8_FIN_R(6); break;
    case 7: HCM8_FIN_R(7); break;
    default: HCM8_FIN_R(8); break;
    }
#undef HCM8_FIN_R
}
