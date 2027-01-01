// SPDX-License-Identifier: AGPL-3.0-only
// Persistent tensor-core grouped MXFP4 routed experts for Nano decode and
// multi-lane verification (M = 1..64 rows, slots = 10..640).
//
// Each active expert's hits (up to 32 per unit, sorted heaviest-first) share
// one weight read and one E2M1 -> BF16 dequantization, then multiply against
// ceil(cnt / 8) 8-row activation tiles via mma.sync m16n8k16. Every row runs
// the exact same K-chunks and warp reduction, so outputs are bit-identical
// across batch widths (row-invariant).
//
// Shapes:
//   w1 (down == 0): N = 4096, K = 768  (2 warp-groups x 4 warps = 32 ch/CTA, 3 chunks of 64/warp)
//   w2 (down == 1): N = 768,  K = 4096 (8 warps = 16 ch/CTA, 4 chunks of 128/warp)
#pragma once

namespace nano_moe_tc_ns {
constexpr unsigned NEXP = 512u;
constexpr unsigned MAX_UNIT_ROWS = 32u;
constexpr unsigned MAX_UNITS = 544u;    // 512 experts + splits of > 32 hits
constexpr unsigned UNIT_OFF = 9u;       // [0]=U, [1]=w1_nt1, [2]=w2_nt1, [3]=heavy_U, [4]=w1_hvy, [5]=w2_hvy, [6]=multi_U, [7]=sp_c1, [8]=sp_multi
constexpr unsigned ORDER_OFF = UNIT_OFF + 3u * MAX_UNITS; // 1641
constexpr unsigned MAX_SLOTS = 1024u;

__device__ __forceinline__ unsigned int ld_cs_u32(const unsigned char* p) {
    unsigned int v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned short ld_cs_u16(const unsigned char* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void e2m1x4_to_float4(unsigned short p, float& w0, float& w1, float& w2, float& w3) {
    unsigned int h0, h1;
    unsigned int u = (unsigned int)p;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; }"
        : "=r"(h0), "=r"(h1) : "r"(u));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
}

__device__ __forceinline__ uint2 ld_stream_u2(const unsigned char* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ __nv_bfloat162 e8m0_to_bf16x2(unsigned char e) {
    // IEEE BF16 exponent lives in bits 7..14 with bias 127; E8M0 value 2^(e-127)
    // is exact as (e << 7) for e in 1..254, and 0 for e == 0.
    unsigned int bits = ((unsigned int)e << 7) | ((unsigned int)e << 23);
    return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int f16x2_e2m1_to_bf16x2(unsigned int h) {
    // Exact bit-level FP16x2 -> BF16x2 conversion for all 16 E2M1 values
    // (0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6): FP16 exponent is 0 for +-0,
    // or 14..17 (0x3800..0x4400) for non-zero with at most 1 mantissa bit.
    const unsigned int nz = ((h & 0x7C007C00u) + 0x7C007C00u) & 0x80008000u;
    const unsigned int bias = (nz >> 1) - (nz >> 4); // 0x3800 if non-zero, 0 if zero
    return (h & 0x80008000u) | (((h & 0x7E007E00u) >> 3) + bias);
}

__device__ __forceinline__ void deq4_k16_reg(
    unsigned int (&a)[4][4], uint2 w0, uint2 w1, __nv_bfloat162 sc0, __nv_bfloat162 sc1
) {
    const unsigned int wb0[2] = {w0.x, w0.y};
    const unsigned int wb1[2] = {w1.x, w1.y};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned int word0 = wb0[j >> 1] >> ((j & 1) * 16);
        const unsigned int word1 = wb1[j >> 1] >> ((j & 1) * 16);
        unsigned int h0_lo, h0_hi, h1_lo, h1_hi;
        asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2; "
            "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; }"
            : "=r"(h0_lo), "=r"(h0_hi) : "r"(word0));
        asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2; "
            "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; }"
            : "=r"(h1_lo), "=r"(h1_hi) : "r"(word1));
        unsigned int u0 = f16x2_e2m1_to_bf16x2(h0_lo);
        unsigned int u1 = f16x2_e2m1_to_bf16x2(h1_lo);
        unsigned int u2 = f16x2_e2m1_to_bf16x2(h0_hi);
        unsigned int u3 = f16x2_e2m1_to_bf16x2(h1_hi);
        __nv_bfloat162 v;
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&u0), sc0);
        a[j][0] = *reinterpret_cast<const unsigned int*>(&v);
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&u1), sc1);
        a[j][1] = *reinterpret_cast<const unsigned int*>(&v);
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&u2), sc0);
        a[j][2] = *reinterpret_cast<const unsigned int*>(&v);
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&u3), sc1);
        a[j][3] = *reinterpret_cast<const unsigned int*>(&v);
    }
}

__device__ __forceinline__ void deq4_k16(
    unsigned int (&a)[4][4], uint2 w0, uint2 w1, __nv_bfloat162 sc0, __nv_bfloat162 sc1,
    const unsigned int* s_pair
) {
    const unsigned int wb0[2] = {w0.x, w0.y};
    const unsigned int wb1[2] = {w1.x, w1.y};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned int word0 = wb0[j >> 1] >> ((j & 1) * 16);
        const unsigned int word1 = wb1[j >> 1] >> ((j & 1) * 16);
        __nv_bfloat162 v;
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&s_pair[word0 & 0xFFu]), sc0);
        a[j][0] = *reinterpret_cast<unsigned int*>(&v);
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&s_pair[word1 & 0xFFu]), sc1);
        a[j][1] = *reinterpret_cast<unsigned int*>(&v);
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&s_pair[(word0 >> 8) & 0xFFu]), sc0);
        a[j][2] = *reinterpret_cast<unsigned int*>(&v);
        v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&s_pair[(word1 >> 8) & 0xFFu]), sc1);
        a[j][3] = *reinterpret_cast<unsigned int*>(&v);
    }
}

__device__ __forceinline__ void stage_e2m1_pair_lut(unsigned int* s_pair) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const unsigned int i = threadIdx.x;
    const __nv_bfloat162 v = __floats2bfloat162_rn(LUT[i & 0xFu], LUT[i >> 4]);
    s_pair[i] = *reinterpret_cast<const unsigned int*>(&v);
}

// w1 body (K = 768, N = 4096): 4 warp-groups x 2 warps = 64 output channels / tile,
// 128-bit uint4 weight loads (1 full MXFP4 block/lane), register-only cvt.e2m1x2 + post-32K FP32 E8M0 scale.
template <int NT, bool S_TILED = false>
__device__ __forceinline__ void w1_unit_body(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    B* __restrict__ out, const int* s_slots,
    float (*s_red)[2][32][4], unsigned int expert, unsigned int n_base, unsigned int cnt
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int wg = warp >> 1;   // 0..3 -> 64 output channels per tile
    const unsigned int lw = warp & 1u;   // 0..1 -> 2 warps/wg, 128 K each -> 256 K/step x 3 = 768
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int r0 = n_base + wg * 16u + g;
    const unsigned int r1 = r0 + 8u;
    const size_t erow0 = (size_t)expert * 4096u + r0;
    const size_t erow1 = (size_t)expert * 4096u + r1;
    const unsigned char* w0p = w + erow0 * 384u;
    const unsigned char* w1p = w + erow1 * 384u;
    const unsigned char* s0p = S_TILED
        ? (s + (size_t)expert * 98304u + (size_t)(r0 >> 7) * 3072u + (size_t)lw * 512u + (size_t)(r0 & 127u) * 4u + c)
        : (s + erow0 * 24u);
    const unsigned char* s1p = S_TILED
        ? (s + (size_t)expert * 98304u + (size_t)(r1 >> 7) * 3072u + (size_t)lw * 512u + (size_t)(r1 & 127u) * 4u + c)
        : (s + erow1 * 24u);

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    unsigned int kb = lw * 128u + c * 32u;
    uint4 cw0 = ink_ld_stream(w0p + (kb >> 1));
    uint4 cw1 = ink_ld_stream(w1p + (kb >> 1));
    unsigned char cs0 = S_TILED ? s0p[0] : s0p[kb >> 5];
    unsigned char cs1 = S_TILED ? s1p[0] : s1p[kb >> 5];

    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        uint4 nw0, nw1;
        unsigned char ns0 = 0, ns1 = 0;
        const unsigned int nkb = kb + 256u;
        if (step < 2) {
            nw0 = ink_ld_stream(w0p + (nkb >> 1));
            nw1 = ink_ld_stream(w1p + (nkb >> 1));
            ns0 = S_TILED ? s0p[(size_t)(step + 1) * 1024u] : s0p[nkb >> 5];
            ns1 = S_TILED ? s1p[(size_t)(step + 1) * 1024u] : s1p[nkb >> 5];
        }
        const __nv_bfloat162 sc0 = e8m0_to_bf16x2(cs0);
        const __nv_bfloat162 sc1 = e8m0_to_bf16x2(cs1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 hw0 = half == 0 ? make_uint2(cw0.x, cw0.y) : make_uint2(cw0.z, cw0.w);
            const uint2 hw1 = half == 0 ? make_uint2(cw1.x, cw1.y) : make_uint2(cw1.z, cw1.w);
            unsigned int a[4][4];
            deq4_k16_reg(a, hw0, hw1, sc0, sc1);
            const unsigned int hkb = kb + (unsigned int)half * 16u;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const unsigned int row = 8u * t + g;
                uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
                if (row < cnt) {
                    const int tok = s_slots[row] / 10;
                    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)tok * 768u + hkb);
                    x0 = xp[0]; x1 = xp[1];
                }
                const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_m16n8k16(acc[t], a[j], xw[2 * j], xw[2 * j + 1]);
            }
        }
        kb = nkb;
        cw0 = nw0; cw1 = nw1; cs0 = ns0; cs1 = ns1;
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_red[wg][lw][lane][i] = acc[t][i];
        __syncthreads();
        if (lw == 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = s_red[wg][0][lane][i] + s_red[wg][1][lane][i];
                const unsigned int n = (i < 2) ? r0 : r1;
                const unsigned int m = 8u * t + 2u * c + (i & 1u);
                if (m < cnt) {
                    const int slot_id = s_slots[m];
                    out[(size_t)slot_id * 4096u + n] = B(act(float(B(v))));
                }
            }
        }
    }
}

// w2 body (K = 4096, N = 768): 8 warps = 16 output channels / CTA.
// Walks 32 chunks of 128 K (4 chunks/warp, uint4 = 32 values = 1 MXFP4 block/lane).
template <int NT>
__device__ __forceinline__ void w2_unit_body(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    B* __restrict__ out, const int* s_slots,
    float (*s_red)[32][4], unsigned int expert, unsigned int n_base, unsigned int cnt
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int r0 = n_base + g;
    const unsigned int r1 = r0 + 8u;
    const size_t erow0 = (size_t)expert * 768u + r0;
    const size_t erow1 = (size_t)expert * 768u + r1;
    const unsigned char* w0p = w + erow0 * 2048u;
    const unsigned char* w1p = w + erow1 * 2048u;
    const unsigned char* s0p = s + erow0 * 128u;
    const unsigned char* s1p = s + erow1 * 128u;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    unsigned int kb = warp * 128u + c * 32u;
    uint4 cw0 = ink_ld_stream(w0p + (kb >> 1));
    uint4 cw1 = ink_ld_stream(w1p + (kb >> 1));
    unsigned char cs0 = s0p[kb >> 5];
    unsigned char cs1 = s1p[kb >> 5];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        uint4 nw0, nw1;
        unsigned char ns0 = 0, ns1 = 0;
        const unsigned int nkb = kb + 1024u;
        if (step < 3) {
            nw0 = ink_ld_stream(w0p + (nkb >> 1));
            nw1 = ink_ld_stream(w1p + (nkb >> 1));
            ns0 = s0p[nkb >> 5];
            ns1 = s1p[nkb >> 5];
        }
        const __nv_bfloat162 sc0 = e8m0_to_bf16x2(cs0);
        const __nv_bfloat162 sc1 = e8m0_to_bf16x2(cs1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 hw0 = half == 0 ? make_uint2(cw0.x, cw0.y) : make_uint2(cw0.z, cw0.w);
            const uint2 hw1 = half == 0 ? make_uint2(cw1.x, cw1.y) : make_uint2(cw1.z, cw1.w);
            unsigned int a[4][4];
            deq4_k16_reg(a, hw0, hw1, sc0, sc1);
            const unsigned int hkb = kb + (unsigned int)half * 16u;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const unsigned int row = 8u * t + g;
                uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
                if (row < cnt) {
                    const int slot_id = s_slots[row];
                    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)slot_id * 4096u + hkb);
                    x0 = xp[0]; x1 = xp[1];
                }
                const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_m16n8k16(acc[t], a[j], xw[2 * j], xw[2 * j + 1]);
            }
        }
        kb = nkb;
        cw0 = nw0; cw1 = nw1; cs0 = ns0; cs1 = ns1;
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
                for (int w_idx = 0; w_idx < 8; ++w_idx) v += s_red[w_idx][lane][i];
                const unsigned int n = (i < 2) ? r0 : r1;
                const unsigned int m = 8u * t + 2u * c + (i & 1u);
                if (m < cnt) {
                    const int slot_id = s_slots[m];
                    out[(size_t)slot_id * 768u + n] = B(v);
                }
            }
        }
    }
}
// Dedicated M <= 8 (NT = 1) persistent w1 kernel: 4 warp-groups x 2 warps = 64 ch/tile,
// 2 tiles/claim (128 ch/claim), 128-bit uint4 weight loads (1 full MXFP4 block/lane),
// register-only cvt.e2m1x2 + post-32K FP32 E8M0 scale, __launch_bounds__(256, 4).
template <bool S_TILED = false>
__device__ __forceinline__ void w1_nt1_tile(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    B* __restrict__ out, const int* s_slots,
    float (*s_red)[2][32][4], unsigned int expert, unsigned int n_base, unsigned int cnt
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int wg = warp >> 1;   // 0..3 -> 64 output channels per tile
    const unsigned int lw = warp & 1u;   // 0..1 -> 2 warps/wg, 128 K each -> 256 K/step x 3 = 768
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int r0 = n_base + wg * 16u + g;
    const unsigned int r1 = r0 + 8u;
    const size_t erow0 = (size_t)expert * 4096u + r0;
    const size_t erow1 = (size_t)expert * 4096u + r1;
    const unsigned char* w0p = w + erow0 * 384u;
    const unsigned char* w1p = w + erow1 * 384u;
    const unsigned char* s0p = S_TILED
        ? (s + (size_t)expert * 98304u + (size_t)(r0 >> 7) * 3072u + (size_t)lw * 512u + (size_t)(r0 & 127u) * 4u + c)
        : (s + erow0 * 24u);
    const unsigned char* s1p = S_TILED
        ? (s + (size_t)expert * 98304u + (size_t)(r1 >> 7) * 3072u + (size_t)lw * 512u + (size_t)(r1 & 127u) * 4u + c)
        : (s + erow1 * 24u);
    const B* xrow = (g < cnt) ? (x + (size_t)(s_slots[g] / 10) * 768u) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int kb = lw * 128u + c * 32u;
    uint4 cw0 = ink_ld_stream(w0p + (kb >> 1));
    uint4 cw1 = ink_ld_stream(w1p + (kb >> 1));
    unsigned char cs0 = S_TILED ? s0p[0] : s0p[kb >> 5];
    unsigned char cs1 = S_TILED ? s1p[0] : s1p[kb >> 5];

    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        uint4 nw0, nw1;
        unsigned char ns0 = 0, ns1 = 0;
        const unsigned int nkb = kb + 256u;
        if (step < 2) {
            nw0 = ink_ld_stream(w0p + (nkb >> 1));
            nw1 = ink_ld_stream(w1p + (nkb >> 1));
            ns0 = S_TILED ? s0p[(size_t)(step + 1) * 1024u] : s0p[nkb >> 5];
            ns1 = S_TILED ? s1p[(size_t)(step + 1) * 1024u] : s1p[nkb >> 5];
        }
        const __nv_bfloat162 sc0 = e8m0_to_bf16x2(cs0);
        const __nv_bfloat162 sc1 = e8m0_to_bf16x2(cs1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 hw0 = half == 0 ? make_uint2(cw0.x, cw0.y) : make_uint2(cw0.z, cw0.w);
            const uint2 hw1 = half == 0 ? make_uint2(cw1.x, cw1.y) : make_uint2(cw1.z, cw1.w);
            unsigned int a[4][4];
            deq4_k16_reg(a, hw0, hw1, sc0, sc1);
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
            if (xrow) {
                const uint4* xp = reinterpret_cast<const uint4*>(xrow + kb + (unsigned int)half * 16u);
                x0 = xp[0]; x1 = xp[1];
            }
            const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) mma_m16n8k16(acc, a[j], xw[2 * j], xw[2 * j + 1]);
        }
        kb = nkb;
        cw0 = nw0; cw1 = nw1; cs0 = ns0; cs1 = ns1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) s_red[wg][lw][lane][i] = acc[i];
    __syncthreads();
    if (lw == 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = s_red[wg][0][lane][i] + s_red[wg][1][lane][i];
            const unsigned int n = (i < 2) ? r0 : r1;
            const unsigned int m = 2u * c + (i & 1u);
            if (m < cnt) {
                const int slot_id = s_slots[m];
                out[(size_t)slot_id * 4096u + n] = B(act(float(B(v))));
            }
        }
    }
}
// Dedicated M <= 8 (NT = 1) w2 tile: 2 warp-groups x 4 warps = 32 output channels/tile.
// Each warp walks 8 chunks of 128 K (4 warps x 1024 K = 4096 K), halving reduction width.
__device__ __forceinline__ void w2_nt1_tile(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    B* __restrict__ out, const int* s_slots,
    float (*s_red)[4][32][4], unsigned int expert, unsigned int n_base, unsigned int cnt
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int wg = warp >> 2;   // 0..1 -> 32 output channels per tile
    const unsigned int lw = warp & 3u;   // 0..3 -> 4 warps/wg, 512 K/step x 8 = 4096
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int r0 = n_base + wg * 16u + g;
    const unsigned int r1 = r0 + 8u;
    const size_t erow0 = (size_t)expert * 768u + r0;
    const size_t erow1 = (size_t)expert * 768u + r1;
    const unsigned char* w0p = w + erow0 * 2048u;
    const unsigned char* w1p = w + erow1 * 2048u;
    const unsigned char* s0p = s + erow0 * 128u;
    const unsigned char* s1p = s + erow1 * 128u;
    const B* xrow = (g < cnt) ? (x + (size_t)s_slots[g] * 4096u) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int kb = lw * 128u + c * 32u;
    uint4 cw0 = ink_ld_stream(w0p + (kb >> 1));
    uint4 cw1 = ink_ld_stream(w1p + (kb >> 1));
    unsigned char cs0 = s0p[kb >> 5];
    unsigned char cs1 = s1p[kb >> 5];

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint4 nw0, nw1;
        unsigned char ns0 = 0, ns1 = 0;
        const unsigned int nkb = kb + 512u;
        if (step < 7) {
            nw0 = ink_ld_stream(w0p + (nkb >> 1));
            nw1 = ink_ld_stream(w1p + (nkb >> 1));
            ns0 = s0p[nkb >> 5];
            ns1 = s1p[nkb >> 5];
        }
        const __nv_bfloat162 sc0 = e8m0_to_bf16x2(cs0);
        const __nv_bfloat162 sc1 = e8m0_to_bf16x2(cs1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 hw0 = half == 0 ? make_uint2(cw0.x, cw0.y) : make_uint2(cw0.z, cw0.w);
            const uint2 hw1 = half == 0 ? make_uint2(cw1.x, cw1.y) : make_uint2(cw1.z, cw1.w);
            unsigned int a[4][4];
            deq4_k16_reg(a, hw0, hw1, sc0, sc1);
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
            if (xrow) {
                const uint4* xp = reinterpret_cast<const uint4*>(xrow + kb + (unsigned int)half * 16u);
                x0 = xp[0]; x1 = xp[1];
            }
            const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) mma_m16n8k16(acc, a[j], xw[2 * j], xw[2 * j + 1]);
        }
        kb = nkb;
        cw0 = nw0; cw1 = nw1; cs0 = ns0; cs1 = ns1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) s_red[wg][lw][lane][i] = acc[i];
    __syncthreads();
    if (lw == 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = s_red[wg][0][lane][i] + s_red[wg][1][lane][i]
                          + s_red[wg][2][lane][i] + s_red[wg][3][lane][i];
            const unsigned int n = (i < 2) ? r0 : r1;
            const unsigned int m = 2u * c + (i & 1u);
            if (m < cnt) {
                const int slot_id = s_slots[m];
                out[(size_t)slot_id * 768u + n] = B(v);
            }
        }
    }
}
} // namespace nano_moe_tc_ns

// Group up to 1024 routed expert slots (M <= 102) by expert ID, emitting units
// of up to 32 hits sorted heaviest-first so large experts run first with zero tail.
// Grid: (1, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void nano_moe_plan(const int* __restrict__ ids, int* __restrict__ meta, int slots) {
    atlas_pdl_enter();
    using namespace nano_moe_tc_ns;
    constexpr unsigned NB = MAX_UNIT_ROWS + 1u; // buckets 1..32
    __shared__ unsigned s_cnt[NEXP], s_off[NEXP], s_wsum[16], s_bucket[NB], s_base[NB];
    const unsigned t = threadIdx.x;
    s_cnt[t] = 0u;
    if (t < NB) s_bucket[t] = 0u;
    __syncthreads();

    // Count hits (supports slots up to 1024 with 512 threads).
    for (unsigned s = t; s < (unsigned)slots; s += 512u) {
        atomicAdd(&s_cnt[ids[s]], 1u);
    }
    __syncthreads();

    // Exclusive prefix sum over 512 experts.
    const unsigned lane = t & 31u, w = t >> 5;
    unsigned v = s_cnt[t], incl = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned n = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= (unsigned)off) incl += n;
    }
    if (lane == 31u) s_wsum[w] = incl;
    __syncthreads();
    unsigned base = 0u;
    for (unsigned i = 0u; i < w; ++i) base += s_wsum[i];
    const unsigned ex_off = base + incl - v;
    s_off[t] = ex_off;
    __syncthreads();

    // Scatter original slot indices into contiguous per-expert runs.
    // Reuse s_cnt[e] as a per-expert write cursor (reset to 0 first).
    s_cnt[t] = 0u;
    __syncthreads();
    for (unsigned s = t; s < (unsigned)slots; s += 512u) {
        const unsigned e = (unsigned)ids[s];
        const unsigned pos = atomicAdd(&s_cnt[e], 1u);
        meta[ORDER_OFF + s_off[e] + pos] = (int)s;
    }
    __syncthreads();

    // Count units per size bucket 1..32.
    const unsigned total = s_cnt[t];
    for (unsigned k = 0u; k < total; k += MAX_UNIT_ROWS) {
        const unsigned n = min(MAX_UNIT_ROWS, total - k);
        atomicAdd(&s_bucket[n], 1u);
    }
    __syncthreads();

    if (t == 0u) {
        unsigned b = 0u;
        for (unsigned n = MAX_UNIT_ROWS; n >= 1u; --n) {
            s_base[n] = b;
            b += s_bucket[n];
            s_bucket[n] = 0u;
        }
        meta[0] = (int)b;         // total active units U
        meta[1] = 0;              // atomic work counter for w1 (nt1)
        meta[2] = 0;              // atomic work counter for w2 (nt1)
        meta[3] = (int)s_base[8]; // count of heavy units (cnt > 8)
        meta[4] = 0;              // atomic work counter for heavy w1
        meta[5] = 0;              // atomic work counter for heavy w2
        meta[6] = (int)s_base[1]; // count of multi-row units (cnt >= 2)
        meta[7] = 0;              // atomic work counter for sparse w2 (cnt == 1)
        meta[8] = 0;              // atomic work counter for sparse w2 (cnt >= 2)
    }
    __syncthreads();

    for (unsigned k = 0u; k < total; k += MAX_UNIT_ROWS) {
        const unsigned n = min(MAX_UNIT_ROWS, total - k);
        const unsigned u = s_base[n] + atomicAdd(&s_bucket[n], 1u);
        int* dst = meta + UNIT_OFF + 3u * u;
        dst[0] = (int)t;
        dst[1] = (int)(ex_off + k);
        dst[2] = (int)n;
    }
}

// Persistent CTA tensor-core grouped MXFP4 expert GEMM.
// Grid: (PERSISTENT_CTAS, 1, 1) e.g. 192 CTAs; Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nano_moe_tc(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out, int down
) {
    using namespace nano_moe_tc_ns;
    __shared__ int s_slots[MAX_UNIT_ROWS];
    __shared__ int s_item;
    __shared__ union {
        float w1[4][2][32][4];
        float w2[8][32][4];
    } s_red;

    const unsigned int U = (unsigned int)meta[0];
    const unsigned int n_tiles = down ? 48u : 64u;
    const unsigned int total_items = U * n_tiles;
    int* claim_ptr = meta + (down ? 2 : 1);

    while (true) {
        if (threadIdx.x == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = item / n_tiles;
        const unsigned int ntile = item % n_tiles;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (threadIdx.x < cnt) s_slots[threadIdx.x] = meta[ORDER_OFF + off + threadIdx.x];
        __syncthreads();

        const unsigned int nt = (cnt + 7u) >> 3;
        if (down) {
            const unsigned int n_base = ntile * 16u;
            switch (nt) {
                case 1: w2_unit_body<1>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
                case 2: w2_unit_body<2>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
                case 3: w2_unit_body<3>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
                default: w2_unit_body<4>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
            }
        } else {
            const unsigned int n_base = ntile * 64u;
            switch (nt) {
                case 1: w1_unit_body<1>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt); break;
                case 2: w1_unit_body<2>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt); break;
                case 3: w1_unit_body<3>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt); break;
                default: w1_unit_body<4>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt); break;
            }
        }
        __syncthreads();
    }
}

// Heavy-only (cnt > 8) companion to nano_moe_tc_w1_nt1 / w2_nt1 for M = 9..64.
// For w1 (down==0), claims 128 channels (2 x 64-ch uint4 tiles) per atomic matching w1_nt1.
template <bool S_TILED>
__device__ __forceinline__ void nano_moe_tc_heavy_impl(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out, int down
) {
    using namespace nano_moe_tc_ns;
    const unsigned int heavy = (unsigned int)meta[3];
    if (heavy == 0u) return;

    __shared__ int s_slots[MAX_UNIT_ROWS];
    __shared__ int s_item;
    __shared__ union {
        float w1[4][2][32][4];
        float w2[8][32][4];
    } s_red;

    const unsigned int n_tiles = down ? 48u : 32u;
    const unsigned int total_items = heavy * n_tiles;
    int* claim_ptr = meta + (down ? 5 : 4);

    while (true) {
        if (threadIdx.x == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = item / n_tiles;
        const unsigned int ntile = item % n_tiles;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (threadIdx.x < cnt) s_slots[threadIdx.x] = meta[ORDER_OFF + off + threadIdx.x];
        __syncthreads();

        const unsigned int nt = (cnt + 7u) >> 3;
        if (down) {
            const unsigned int n_base = ntile * 16u;
            switch (nt) {
                case 2: w2_unit_body<2>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
                case 3: w2_unit_body<3>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
                default: w2_unit_body<4>(x, w, s, out, s_slots, s_red.w2, expert, n_base, cnt); break;
            }
        } else {
            const unsigned int n_base = ntile * 128u;
            switch (nt) {
                case 2:
                    w1_unit_body<2, S_TILED>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt);
                    __syncthreads();
                    w1_unit_body<2, S_TILED>(x, w, s, out, s_slots, s_red.w1, expert, n_base + 64u, cnt);
                    break;
                case 3:
                    w1_unit_body<3, S_TILED>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt);
                    __syncthreads();
                    w1_unit_body<3, S_TILED>(x, w, s, out, s_slots, s_red.w1, expert, n_base + 64u, cnt);
                    break;
                default:
                    w1_unit_body<4, S_TILED>(x, w, s, out, s_slots, s_red.w1, expert, n_base, cnt);
                    __syncthreads();
                    w1_unit_body<4, S_TILED>(x, w, s, out, s_slots, s_red.w1, expert, n_base + 64u, cnt);
                    break;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_moe_tc_heavy(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out, int down
) {
    atlas_pdl_enter();
    nano_moe_tc_heavy_impl<false>(x, w, s, meta, out, down);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_moe_tc_heavy_st(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out, int down
) {
    atlas_pdl_enter();
    nano_moe_tc_heavy_impl<true>(x, w, s, meta, out, down);
}

// Specialized NT=1 persistent w1 kernel for all units with cnt <= 8 (u in [heavy .. U)).
// Claims 128 channels (2 x 64-ch tiles) per atomic to cut barrier/atomic overhead 4x.
template <bool S_TILED>
__device__ __forceinline__ void nano_moe_tc_w1_nt1_impl(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out
) {
    using namespace nano_moe_tc_ns;
    const unsigned int U = (unsigned int)meta[0];
    const unsigned int heavy = (unsigned int)meta[3];
    if (heavy >= U) return;

    __shared__ int s_slots[8];
    __shared__ int s_item;
    __shared__ float s_red[4][2][32][4];

    constexpr unsigned int ITEMS_PER_EXPERT = 32u; // 4096 / 128
    const unsigned int total_items = (U - heavy) * ITEMS_PER_EXPERT;
    int* claim_ptr = meta + 1;

    while (true) {
        if (threadIdx.x == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = heavy + (item >> 5);
        const unsigned int chunk = item & 31u;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (threadIdx.x < cnt) s_slots[threadIdx.x] = meta[ORDER_OFF + off + threadIdx.x];
        __syncthreads();

        w1_nt1_tile<S_TILED>(x, w, s, out, s_slots, s_red, expert, chunk * 128u, cnt);
        __syncthreads();
        w1_nt1_tile<S_TILED>(x, w, s, out, s_slots, s_red, expert, chunk * 128u + 64u, cnt);
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_moe_tc_w1_nt1(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out
) {
    atlas_pdl_enter();
    nano_moe_tc_w1_nt1_impl<false>(x, w, s, meta, out);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_moe_tc_w1_nt1_st(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out
) {
    atlas_pdl_enter();
    nano_moe_tc_w1_nt1_impl<true>(x, w, s, meta, out);
}

// Specialized NT=1 persistent w2 kernel for all units with cnt <= 8 (u in [heavy .. U)).
extern "C" __global__ void __launch_bounds__(256, 4) nano_moe_tc_w2_nt1(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    int* __restrict__ meta, B* __restrict__ out
) {
    using namespace nano_moe_tc_ns;
    const unsigned int U = (unsigned int)meta[0];
    const unsigned int heavy = (unsigned int)meta[3];
    if (heavy >= U) return;

    __shared__ int s_slots[8];
    __shared__ int s_item;
    __shared__ float s_red[2][4][32][4];

    constexpr unsigned int ITEMS_PER_EXPERT = 12u; // 768 / 64
    const unsigned int total_items = (U - heavy) * ITEMS_PER_EXPERT;
    int* claim_ptr = meta + 2;

    while (true) {
        if (threadIdx.x == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = heavy + item / ITEMS_PER_EXPERT;
        const unsigned int chunk = item % ITEMS_PER_EXPERT;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (threadIdx.x < cnt) s_slots[threadIdx.x] = meta[ORDER_OFF + off + threadIdx.x];
        __syncthreads();

        w2_nt1_tile(x, w, s, out, s_slots, s_red, expert, chunk * 64u, cnt);
        __syncthreads();
        w2_nt1_tile(x, w, s, out, s_slots, s_red, expert, chunk * 64u + 32u, cnt);
        __syncthreads();
    }
}

// ── Zero-VRAM in-place w2 column-major transpose + ReLU^2 sparse FC2 decode ──
// Transposes routed experts.w2 [B, 768, 2048] (row-major [n, k/2]) -> [B, 4096, 384] ([k, n/2])
// so each active intermediate neuron k occupies 384 contiguous bytes (3 x 128B cache lines).
// Grid: (64, 6, B), Block: (256, 1, 1).
extern "C" __global__ void nano_w2_transpose_w(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst
) {
    const unsigned int e = blockIdx.z;
    const unsigned int k0 = blockIdx.x * 64u;
    const unsigned int n0 = blockIdx.y * 128u;
    const unsigned int tid = threadIdx.x;
    __shared__ __align__(4) unsigned char sm[128][36]; // 4-byte aligned, bank-conflict-free

    #pragma unroll
    for (unsigned int p = 0u; p < 4u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int nr = idx >> 3;
        const unsigned int c4 = idx & 7u;
        *reinterpret_cast<unsigned int*>(&sm[nr][c4 * 4u]) =
            *reinterpret_cast<const unsigned int*>(
                src + ((size_t)e * 768u + n0 + nr) * 2048u + (k0 >> 1) + c4 * 4u);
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
            dst + ((size_t)e * 4096u + k0 + kk) * 384u + (n0 >> 1) + g * 4u) = word;
    }
}

// Transposes routed experts.w2 scales [B, 768, 128] ([n, kb]) -> [B, 128, 768] ([kb, n]).
// Grid: (4, 12, B), Block: (256, 1, 1).
extern "C" __global__ void nano_w2_transpose_s(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst
) {
    const unsigned int e = blockIdx.z;
    const unsigned int kb0 = blockIdx.x * 32u;
    const unsigned int n0 = blockIdx.y * 64u;
    const unsigned int tid = threadIdx.x;
    __shared__ __align__(4) unsigned char sm[64][36];

    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int nr = idx >> 3;
        const unsigned int c4 = idx & 7u;
        *reinterpret_cast<unsigned int*>(&sm[nr][c4 * 4u]) =
            *reinterpret_cast<const unsigned int*>(
                src + ((size_t)e * 768u + n0 + nr) * 128u + kb0 + c4 * 4u);
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int kk = idx >> 4;
        const unsigned int g = idx & 15u;
        const unsigned int word =
            (unsigned int)sm[g * 4u + 0u][kk]
            | ((unsigned int)sm[g * 4u + 1u][kk] << 8)
            | ((unsigned int)sm[g * 4u + 2u][kk] << 16)
            | ((unsigned int)sm[g * 4u + 3u][kk] << 24);
        *reinterpret_cast<unsigned int*>(
            dst + ((size_t)e * 128u + kb0 + kk) * 768u + n0 + g * 4u) = word;
    }
}

// Tiles routed experts.w1 scales [B, 4096, 24] ([e, n, kb]) -> [B, 32, 6, 128, 4] ([e, nb, st, ni, k4])
// so each 128-ch decode claim lives in one L1-hot 3 KB block (32B coalesced/warp, 1 KB step stride)
// and every prefill CTA loads 512B/1024B contiguous 16B cp.async bursts (zero extra VRAM).
// Grid: (64, 1, B), Block: (256, 1, 1).
extern "C" __global__ void nano_w1_tile_s(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst
) {
    const unsigned int e = blockIdx.z;
    const unsigned int n0 = blockIdx.x * 64u;
    const unsigned int tid = threadIdx.x;
    for (unsigned int idx = tid; idx < 64u * 6u; idx += 256u) {
        const unsigned int nr = idx / 6u;
        const unsigned int st = idx % 6u;
        const unsigned int n = n0 + nr;
        const unsigned int nb = n >> 7;
        const unsigned int ni = n & 127u;
        const unsigned int word = *reinterpret_cast<const unsigned int*>(
            src + ((size_t)e * 4096u + n) * 24u + st * 4u);
        *reinterpret_cast<unsigned int*>(
            dst + (size_t)e * 98304u + (size_t)nb * 3072u + (size_t)st * 512u + (size_t)ni * 4u) = word;
    }
}

// Persistent 8-warp split-K ReLU^2 sparse FC2 for single-hit units (cnt == 1, u in [multi .. U)).
// 256 threads (8 warps splitting K = 4096 into 16 K-blocks/warp), each lane owns 8 contiguous
// output channels (uint32_t = exact 128B cache-line coalesced weights, uint2 = 256B coalesced scales,
// uint4 = 512B coalesced BF16 stores), 3 tiles/expert (3 x 256 = 768), 8 KB SMEM, 4 blocks/SM.
// Grid: (192, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) nano_moe_sparse_w2_c1(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    int* __restrict__ meta,
    B* __restrict__ out
) {
    using namespace nano_moe_tc_ns;
    const unsigned int U = (unsigned int)meta[0];
    const unsigned int multi = (unsigned int)meta[6];
    if (multi >= U) return;

    __shared__ int s_item;
    __shared__ float s_red[8][32][8];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    constexpr unsigned int NTILES = 3u; // 768 / 256 -> exact 128B cache line/warp!
    const unsigned int total_items = (U - multi) * NTILES;
    int* claim_ptr = meta + 7;

    while (true) {
        if (tid == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = multi + item / NTILES;
        const unsigned int ntile = item % NTILES;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int slot0 = (unsigned int)meta[ORDER_OFF + desc[1]];
        const unsigned short* x0_u16 = reinterpret_cast<const unsigned short*>(x + (size_t)slot0 * 4096u);

        const unsigned int n_base = ntile * 256u;
        const unsigned char* ew = w_col + (size_t)expert * (4096u * 384u) + (size_t)ntile * 128u + 4u * lane;
        const unsigned char* es = s_col + (size_t)expert * (128u * 768u) + n_base + 8u * lane;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (unsigned int kb = warp; kb < 128u; kb += 8u) {
            const unsigned int kl = (kb << 5) + lane;
            const unsigned short bits = __ldg(x0_u16 + kl);
            unsigned int mask = __ballot_sync(0xffffffffu, (bits & 0x7FFFu) != 0u);
            if (!mask) continue;

            const float xv_lane = __bfloat162float(__ushort_as_bfloat16(bits));
            const uint2 sc64 = ld_stream_u2(es + (size_t)kb * 768u);
            const unsigned int k_base = kb << 5;
            unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
            mask &= mask - 1u;
            unsigned int w_cur = ld_cs_u32(ew + (size_t)(k_base + b) * 384u);
            float blk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            while (mask) {
                const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
                mask &= mask - 1u;
                const unsigned int w_nxt = ld_cs_u32(ew + (size_t)(k_base + bn) * 384u);
                const float xk = __shfl_sync(0xffffffffu, xv_lane, (int)b);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                e2m1x4_to_float4((unsigned short)(w_cur & 0xFFFFu), w0, w1, w2, w3);
                e2m1x4_to_float4((unsigned short)(w_cur >> 16), w4, w5, w6, w7);
                blk[0] = fmaf(xk, w0, blk[0]); blk[1] = fmaf(xk, w1, blk[1]);
                blk[2] = fmaf(xk, w2, blk[2]); blk[3] = fmaf(xk, w3, blk[3]);
                blk[4] = fmaf(xk, w4, blk[4]); blk[5] = fmaf(xk, w5, blk[5]);
                blk[6] = fmaf(xk, w6, blk[6]); blk[7] = fmaf(xk, w7, blk[7]);
                b = bn;
                w_cur = w_nxt;
            }
            {
                const float xk = __shfl_sync(0xffffffffu, xv_lane, (int)b);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                e2m1x4_to_float4((unsigned short)(w_cur & 0xFFFFu), w0, w1, w2, w3);
                e2m1x4_to_float4((unsigned short)(w_cur >> 16), w4, w5, w6, w7);
                blk[0] = fmaf(xk, w0, blk[0]); blk[1] = fmaf(xk, w1, blk[1]);
                blk[2] = fmaf(xk, w2, blk[2]); blk[3] = fmaf(xk, w3, blk[3]);
                blk[4] = fmaf(xk, w4, blk[4]); blk[5] = fmaf(xk, w5, blk[5]);
                blk[6] = fmaf(xk, w6, blk[6]); blk[7] = fmaf(xk, w7, blk[7]);
            }
            acc[0] = fmaf(blk[0], __uint_as_float((sc64.x & 0xFFu) << 23), acc[0]);
            acc[1] = fmaf(blk[1], __uint_as_float(((sc64.x >> 8) & 0xFFu) << 23), acc[1]);
            acc[2] = fmaf(blk[2], __uint_as_float(((sc64.x >> 16) & 0xFFu) << 23), acc[2]);
            acc[3] = fmaf(blk[3], __uint_as_float((sc64.x >> 24) << 23), acc[3]);
            acc[4] = fmaf(blk[4], __uint_as_float((sc64.y & 0xFFu) << 23), acc[4]);
            acc[5] = fmaf(blk[5], __uint_as_float(((sc64.y >> 8) & 0xFFu) << 23), acc[5]);
            acc[6] = fmaf(blk[6], __uint_as_float(((sc64.y >> 16) & 0xFFu) << 23), acc[6]);
            acc[7] = fmaf(blk[7], __uint_as_float((sc64.y >> 24) << 23), acc[7]);
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) s_red[warp][lane][c] = acc[c];
        __syncthreads();
        if (warp == 0u) {
            float v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
            }
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
            *reinterpret_cast<uint4*>(out + (size_t)slot0 * 768u + n_base + 8u * lane) =
                make_uint4(*reinterpret_cast<const unsigned int*>(&p0),
                           *reinterpret_cast<const unsigned int*>(&p1),
                           *reinterpret_cast<const unsigned int*>(&p2),
                           *reinterpret_cast<const unsigned int*>(&p3));
        }
        __syncthreads();
    }
}

// Helper for multi-hit sparse w2: 128B full-cache-line uint32_t weight loads (8 ch/lane,
// NTILES=3), hoisted per-kb scale multiply (zero scale FMULs inside the active-k loop).
template <unsigned int RC>
__device__ __forceinline__ void sparse_w2_multi_chunk(
    const B* __restrict__ x,
    const unsigned char* ew,
    const unsigned char* es,
    const int* s_slots,
    unsigned int r_off,
    float (*s_red)[32][8],
    B* __restrict__ out,
    unsigned int n_base
) {
    using namespace nano_moe_tc_ns;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned short* xp[RC];
    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        xp[r] = reinterpret_cast<const unsigned short*>(x + (size_t)(unsigned int)s_slots[r_off + r] * 4096u);
    }
    float acc[RC][8];
    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;
    }

    for (unsigned int kb = warp; kb < 128u; kb += 8u) {
        const unsigned int kl = (kb << 5) + lane;
        float xv[RC];
        unsigned int any_nz = 0u;
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            const unsigned short bits = __ldg(xp[r] + kl);
            any_nz |= (bits & 0x7FFFu);
            xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const uint2 sc64 = ld_stream_u2(es + (size_t)kb * 768u);
        const unsigned int k_base = kb << 5;
        unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
        mask &= mask - 1u;
        unsigned int w_cur = ld_cs_u32(ew + (size_t)(k_base + b) * 384u);
        float blk[RC][8];
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) blk[r][c] = 0.f;
        }

        while (mask) {
            const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
            mask &= mask - 1u;
            const unsigned int w_nxt = ld_cs_u32(ew + (size_t)(k_base + bn) * 384u);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            e2m1x4_to_float4((unsigned short)(w_cur & 0xFFFFu), w0, w1, w2, w3);
            e2m1x4_to_float4((unsigned short)(w_cur >> 16), w4, w5, w6, w7);
            #pragma unroll
            for (unsigned int r = 0u; r < RC; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                blk[r][0] = fmaf(xk, w0, blk[r][0]); blk[r][1] = fmaf(xk, w1, blk[r][1]);
                blk[r][2] = fmaf(xk, w2, blk[r][2]); blk[r][3] = fmaf(xk, w3, blk[r][3]);
                blk[r][4] = fmaf(xk, w4, blk[r][4]); blk[r][5] = fmaf(xk, w5, blk[r][5]);
                blk[r][6] = fmaf(xk, w6, blk[r][6]); blk[r][7] = fmaf(xk, w7, blk[r][7]);
            }
            b = bn;
            w_cur = w_nxt;
        }
        {
            float w0, w1, w2, w3, w4, w5, w6, w7;
            e2m1x4_to_float4((unsigned short)(w_cur & 0xFFFFu), w0, w1, w2, w3);
            e2m1x4_to_float4((unsigned short)(w_cur >> 16), w4, w5, w6, w7);
            #pragma unroll
            for (unsigned int r = 0u; r < RC; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                blk[r][0] = fmaf(xk, w0, blk[r][0]); blk[r][1] = fmaf(xk, w1, blk[r][1]);
                blk[r][2] = fmaf(xk, w2, blk[r][2]); blk[r][3] = fmaf(xk, w3, blk[r][3]);
                blk[r][4] = fmaf(xk, w4, blk[r][4]); blk[r][5] = fmaf(xk, w5, blk[r][5]);
                blk[r][6] = fmaf(xk, w6, blk[r][6]); blk[r][7] = fmaf(xk, w7, blk[r][7]);
            }
        }
        const float sc[8] = {
            __uint_as_float((sc64.x & 0xFFu) << 23),
            __uint_as_float(((sc64.x >> 8) & 0xFFu) << 23),
            __uint_as_float(((sc64.x >> 16) & 0xFFu) << 23),
            __uint_as_float((sc64.x >> 24) << 23),
            __uint_as_float((sc64.y & 0xFFu) << 23),
            __uint_as_float(((sc64.y >> 8) & 0xFFu) << 23),
            __uint_as_float(((sc64.y >> 16) & 0xFFu) << 23),
            __uint_as_float((sc64.y >> 24) << 23),
        };
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(blk[r][c], sc[c], acc[r][c]);
        }
    }

    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        if (r > 0u) __syncthreads();
        #pragma unroll
        for (int c = 0; c < 8; ++c) s_red[warp][lane][c] = acc[r][c];
        __syncthreads();
        if (warp == 0u) {
            float v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
            }
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
            const unsigned int sl = (unsigned int)s_slots[r_off + r];
            *reinterpret_cast<uint4*>(out + (size_t)sl * 768u + n_base + 8u * lane) =
                make_uint4(*reinterpret_cast<const unsigned int*>(&p0),
                           *reinterpret_cast<const unsigned int*>(&p1),
                           *reinterpret_cast<const unsigned int*>(&p2),
                           *reinterpret_cast<const unsigned int*>(&p3));
        }
    }
    __syncthreads();
}

// Persistent 8-warp split-K ReLU^2 sparse FC2 for multi-hit units (cnt >= 2, u in [0 .. multi)).
// Uses exact 128B full-cache-line uint32_t weight loads (NTILES=3, 8 ch/lane).
// Units with cnt in 2..4 use specialized zero-overhead hoisted-scale paths; units with cnt >= 5
// process up to 8 rows in ONE pass over w_col (eliminating 2x DRAM weight re-reads at C4/C8!).
// Grid: (192, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_moe_sparse_w2_multi(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    int* __restrict__ meta,
    B* __restrict__ out
) {
    using namespace nano_moe_tc_ns;
    const unsigned int multi = (unsigned int)meta[6];
    if (multi == 0u) return;

    __shared__ int s_slots[MAX_UNIT_ROWS];
    __shared__ int s_item;
    __shared__ float s_red[8][32][8];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    constexpr unsigned int NTILES = 3u;
    const unsigned int total_items = multi * NTILES;
    int* claim_ptr = meta + 8;

    while (true) {
        if (tid == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = item / NTILES;
        const unsigned int ntile = item % NTILES;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (tid < cnt) s_slots[tid] = meta[ORDER_OFF + off + tid];
        __syncthreads();

        const unsigned int n_base = ntile * 256u;
        const unsigned char* ew = w_col + (size_t)expert * (4096u * 384u) + (size_t)ntile * 128u + 4u * lane;
        const unsigned char* es = s_col + (size_t)expert * (128u * 768u) + n_base + 8u * lane;

        if (cnt == 2u) {
            sparse_w2_multi_chunk<2u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 3u) {
            sparse_w2_multi_chunk<3u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 4u) {
            sparse_w2_multi_chunk<4u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else {
            for (unsigned int r_off = 0u; r_off < cnt; r_off += 8u) {
                const unsigned int rc = min(8u, cnt - r_off);
                if (rc == 2u) {
                    sparse_w2_multi_chunk<2u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 3u) {
                    sparse_w2_multi_chunk<3u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 4u) {
                    sparse_w2_multi_chunk<4u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                const unsigned short* xp[8];
                #pragma unroll
                for (unsigned int r = 0u; r < 8u; ++r) {
                    const unsigned int sl = (unsigned int)s_slots[r_off + (r < rc ? r : 0u)];
                    xp[r] = reinterpret_cast<const unsigned short*>(x + (size_t)sl * 4096u);
                }
                float acc[8][8];
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;

                for (unsigned int kb = warp; kb < 128u; kb += 8u) {
                    const unsigned int kl = (kb << 5) + lane;
                    float xv[8];
                    unsigned int any_nz = 0u;
                    #pragma unroll
                    for (unsigned int r = 0u; r < 8u; ++r) {
                        if (r < rc) {
                            const unsigned short bits = __ldg(xp[r] + kl);
                            any_nz |= (bits & 0x7FFFu);
                            xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
                        } else {
                            xv[r] = 0.f;
                        }
                    }
                    unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
                    if (!mask) continue;

                    const uint2 sc64 = ld_stream_u2(es + (size_t)kb * 768u);
                    const float sc0 = __uint_as_float((sc64.x & 0xFFu) << 23);
                    const float sc1 = __uint_as_float(((sc64.x >> 8) & 0xFFu) << 23);
                    const float sc2 = __uint_as_float(((sc64.x >> 16) & 0xFFu) << 23);
                    const float sc3 = __uint_as_float((sc64.x >> 24) << 23);
                    const float sc4 = __uint_as_float((sc64.y & 0xFFu) << 23);
                    const float sc5 = __uint_as_float(((sc64.y >> 8) & 0xFFu) << 23);
                    const float sc6 = __uint_as_float(((sc64.y >> 16) & 0xFFu) << 23);
                    const float sc7 = __uint_as_float((sc64.y >> 24) << 23);
                    const unsigned int k_base = kb << 5;
                    unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
                    mask &= mask - 1u;
                    unsigned int w_cur = ld_cs_u32(ew + (size_t)(k_base + b) * 384u);

                    while (mask) {
                        const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
                        mask &= mask - 1u;
                        const unsigned int w_nxt = ld_cs_u32(ew + (size_t)(k_base + bn) * 384u);
                        float w0, w1, w2, w3, w4, w5, w6, w7;
                        e2m1x4_to_float4((unsigned short)(w_cur & 0xFFFFu), w0, w1, w2, w3);
                        e2m1x4_to_float4((unsigned short)(w_cur >> 16), w4, w5, w6, w7);
                        w0 *= sc0; w1 *= sc1; w2 *= sc2; w3 *= sc3;
                        w4 *= sc4; w5 *= sc5; w6 *= sc6; w7 *= sc7;
                        #pragma unroll
                        for (unsigned int r = 0u; r < 8u; ++r) {
                            const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                            acc[r][0] = fmaf(xk, w0, acc[r][0]); acc[r][1] = fmaf(xk, w1, acc[r][1]);
                            acc[r][2] = fmaf(xk, w2, acc[r][2]); acc[r][3] = fmaf(xk, w3, acc[r][3]);
                            acc[r][4] = fmaf(xk, w4, acc[r][4]); acc[r][5] = fmaf(xk, w5, acc[r][5]);
                            acc[r][6] = fmaf(xk, w6, acc[r][6]); acc[r][7] = fmaf(xk, w7, acc[r][7]);
                        }
                        b = bn;
                        w_cur = w_nxt;
                    }
                    {
                        float w0, w1, w2, w3, w4, w5, w6, w7;
                        e2m1x4_to_float4((unsigned short)(w_cur & 0xFFFFu), w0, w1, w2, w3);
                        e2m1x4_to_float4((unsigned short)(w_cur >> 16), w4, w5, w6, w7);
                        w0 *= sc0; w1 *= sc1; w2 *= sc2; w3 *= sc3;
                        w4 *= sc4; w5 *= sc5; w6 *= sc6; w7 *= sc7;
                        #pragma unroll
                        for (unsigned int r = 0u; r < 8u; ++r) {
                            const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                            acc[r][0] = fmaf(xk, w0, acc[r][0]); acc[r][1] = fmaf(xk, w1, acc[r][1]);
                            acc[r][2] = fmaf(xk, w2, acc[r][2]); acc[r][3] = fmaf(xk, w3, acc[r][3]);
                            acc[r][4] = fmaf(xk, w4, acc[r][4]); acc[r][5] = fmaf(xk, w5, acc[r][5]);
                            acc[r][6] = fmaf(xk, w6, acc[r][6]); acc[r][7] = fmaf(xk, w7, acc[r][7]);
                        }
                    }
                }

                #pragma unroll
                for (unsigned int r = 0u; r < 8u; ++r) {
                    if (r < rc) {
                        if (r > 0u) __syncthreads();
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) s_red[warp][lane][c] = acc[r][c];
                        __syncthreads();
                        if (warp == 0u) {
                            float v[8];
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
                            }
                            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
                            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
                            const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
                            const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
                            const unsigned int sl = (unsigned int)s_slots[r_off + r];
                            *reinterpret_cast<uint4*>(out + (size_t)sl * 768u + n_base + 8u * lane) =
                                make_uint4(*reinterpret_cast<const unsigned int*>(&p0),
                                           *reinterpret_cast<const unsigned int*>(&p1),
                                           *reinterpret_cast<const unsigned int*>(&p2),
                                           *reinterpret_cast<const unsigned int*>(&p3));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ── Unified single-launch 4x-ILP 128B-cache-line ReLU^2 sparse FC2 (NTILES=3, D_TILE=256, 8 ch/lane) ──
// Used when rows > 2 (U >= 24 -> 72..360+ CTAs already saturate 48 SMs): exact 128B full-cache-line
// ld.global.cs.u32 loads (eliminates 64B half-line amplification on 384B rows), 2x fewer x loads,
// 2x fewer ballots/shuffles, 2x fewer reductions, and 4x-ILP load pipelining across active k.
namespace nano_moe_tc_ns {

template <unsigned int RC>
__device__ __forceinline__ void sparse_w2_v3_chunk(
    const B* __restrict__ x,
    const unsigned char* ew,
    const unsigned char* es,
    const int* s_slots,
    unsigned int r_off,
    float (*s_red)[32][8],
    B* __restrict__ out,
    unsigned int n_base
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned short* xp[RC];
    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        xp[r] = reinterpret_cast<const unsigned short*>(x + (size_t)(unsigned int)s_slots[r_off + r] * 4096u);
    }
    float acc[RC][8];
    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;
    }

    for (unsigned int kb = warp; kb < 128u; kb += 8u) {
        const unsigned int kl = (kb << 5) + lane;
        float xv[RC];
        unsigned int any_nz = 0u;
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            const unsigned short bits = __ldg(xp[r] + kl);
            any_nz |= (bits & 0x7FFFu);
            xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const uint2 sc64 = ld_stream_u2(es + (size_t)kb * 768u);
        const unsigned int k_base = kb << 5;
        float blk[RC][8];
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) blk[r][c] = 0.f;
        }

        auto accum1 = [&](unsigned int b, unsigned int wp) {
            float w0, w1, w2, w3, w4, w5, w6, w7;
            e2m1x4_to_float4((unsigned short)(wp & 0xFFFFu), w0, w1, w2, w3);
            e2m1x4_to_float4((unsigned short)(wp >> 16), w4, w5, w6, w7);
            #pragma unroll
            for (unsigned int r = 0u; r < RC; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                blk[r][0] = fmaf(xk, w0, blk[r][0]); blk[r][1] = fmaf(xk, w1, blk[r][1]);
                blk[r][2] = fmaf(xk, w2, blk[r][2]); blk[r][3] = fmaf(xk, w3, blk[r][3]);
                blk[r][4] = fmaf(xk, w4, blk[r][4]); blk[r][5] = fmaf(xk, w5, blk[r][5]);
                blk[r][6] = fmaf(xk, w6, blk[r][6]); blk[r][7] = fmaf(xk, w7, blk[r][7]);
            }
        };

        while (mask) {
            const unsigned int nbits = (unsigned int)__popc(mask);
            if (nbits >= 4u) {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b3 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                const unsigned int w1 = ld_cs_u32(ew + (size_t)(k_base + b1) * 384u);
                const unsigned int w2 = ld_cs_u32(ew + (size_t)(k_base + b2) * 384u);
                const unsigned int w3 = ld_cs_u32(ew + (size_t)(k_base + b3) * 384u);
                accum1(b0, w0);
                accum1(b1, w1);
                accum1(b2, w2);
                accum1(b3, w3);
            } else if (nbits == 3u) {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                const unsigned int w1 = ld_cs_u32(ew + (size_t)(k_base + b1) * 384u);
                const unsigned int w2 = ld_cs_u32(ew + (size_t)(k_base + b2) * 384u);
                accum1(b0, w0);
                accum1(b1, w1);
                accum1(b2, w2);
            } else if (nbits == 2u) {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                const unsigned int w1 = ld_cs_u32(ew + (size_t)(k_base + b1) * 384u);
                accum1(b0, w0);
                accum1(b1, w1);
            } else {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                accum1(b0, w0);
            }
        }
        const float sc[8] = {
            __uint_as_float((sc64.x & 0xFFu) << 23),
            __uint_as_float(((sc64.x >> 8) & 0xFFu) << 23),
            __uint_as_float(((sc64.x >> 16) & 0xFFu) << 23),
            __uint_as_float((sc64.x >> 24) << 23),
            __uint_as_float((sc64.y & 0xFFu) << 23),
            __uint_as_float(((sc64.y >> 8) & 0xFFu) << 23),
            __uint_as_float(((sc64.y >> 16) & 0xFFu) << 23),
            __uint_as_float((sc64.y >> 24) << 23),
        };
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(blk[r][c], sc[c], acc[r][c]);
        }
    }

    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        if (r > 0u) __syncthreads();
        #pragma unroll
        for (int c = 0; c < 8; ++c) s_red[warp][lane][c] = acc[r][c];
        __syncthreads();
        if (warp == 0u) {
            float v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
            }
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
            const unsigned int sl = (unsigned int)s_slots[r_off + r];
            *reinterpret_cast<uint4*>(out + (size_t)sl * 768u + n_base + 8u * lane) =
                make_uint4(*reinterpret_cast<const unsigned int*>(&p0),
                           *reinterpret_cast<const unsigned int*>(&p1),
                           *reinterpret_cast<const unsigned int*>(&p2),
                           *reinterpret_cast<const unsigned int*>(&p3));
        }
    }
    __syncthreads();
}

} // namespace nano_moe_tc_ns

extern "C" __global__ void __launch_bounds__(256, 2) nano_moe_sparse_w2_v3(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    int* __restrict__ meta,
    B* __restrict__ out
) {
    atlas_pdl_enter();
    using namespace nano_moe_tc_ns;
    const unsigned int U = (unsigned int)meta[0];
    if (U == 0u) return;

    __shared__ int s_slots[MAX_UNIT_ROWS];
    __shared__ int s_item;
    __shared__ float s_red[8][32][8]; // 8 KB (2 blocks/SM)

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    constexpr unsigned int NTILES = 3u; // 768 / 256 -> exact 128B cache line/warp!
    const unsigned int total_items = U * NTILES;
    int* claim_ptr = meta + 7;

    while (true) {
        if (tid == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = item / NTILES;
        const unsigned int ntile = item % NTILES;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (tid < cnt) s_slots[tid] = meta[ORDER_OFF + off + tid];
        __syncthreads();

        const unsigned int n_base = ntile * 256u;
        const unsigned char* ew = w_col + (size_t)expert * (4096u * 384u) + (size_t)ntile * 128u + 4u * lane;
        const unsigned char* es = s_col + (size_t)expert * (128u * 768u) + n_base + 8u * lane;

        if (cnt == 1u) {
            sparse_w2_v3_chunk<1u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 2u) {
            sparse_w2_v3_chunk<2u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 3u) {
            sparse_w2_v3_chunk<3u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 4u) {
            sparse_w2_v3_chunk<4u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else {
            for (unsigned int r_off = 0u; r_off < cnt; r_off += 8u) {
                const unsigned int rc = min(8u, cnt - r_off);
                if (rc == 1u) {
                    sparse_w2_v3_chunk<1u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 2u) {
                    sparse_w2_v3_chunk<2u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 3u) {
                    sparse_w2_v3_chunk<3u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 4u) {
                    sparse_w2_v3_chunk<4u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                const unsigned short* xp[8];
                #pragma unroll
                for (unsigned int r = 0u; r < 8u; ++r) {
                    const unsigned int sl = (unsigned int)s_slots[r_off + (r < rc ? r : 0u)];
                    xp[r] = reinterpret_cast<const unsigned short*>(x + (size_t)sl * 4096u);
                }
                float acc[8][8];
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;

                for (unsigned int kb = warp; kb < 128u; kb += 8u) {
                    const unsigned int kl = (kb << 5) + lane;
                    float xv[8];
                    unsigned int any_nz = 0u;
                    #pragma unroll
                    for (unsigned int r = 0u; r < 8u; ++r) {
                        if (r < rc) {
                            const unsigned short bits = __ldg(xp[r] + kl);
                            any_nz |= (bits & 0x7FFFu);
                            xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
                        } else {
                            xv[r] = 0.f;
                        }
                    }
                    unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
                    if (!mask) continue;

                    const uint2 sc64 = ld_stream_u2(es + (size_t)kb * 768u);
                    const float sc0 = __uint_as_float((sc64.x & 0xFFu) << 23);
                    const float sc1 = __uint_as_float(((sc64.x >> 8) & 0xFFu) << 23);
                    const float sc2 = __uint_as_float(((sc64.x >> 16) & 0xFFu) << 23);
                    const float sc3 = __uint_as_float((sc64.x >> 24) << 23);
                    const float sc4 = __uint_as_float((sc64.y & 0xFFu) << 23);
                    const float sc5 = __uint_as_float(((sc64.y >> 8) & 0xFFu) << 23);
                    const float sc6 = __uint_as_float(((sc64.y >> 16) & 0xFFu) << 23);
                    const float sc7 = __uint_as_float((sc64.y >> 24) << 23);
                    const unsigned int k_base = kb << 5;

                    auto accum8 = [&](unsigned int b, unsigned int wp) {
                        float w0, w1, w2, w3, w4, w5, w6, w7;
                        e2m1x4_to_float4((unsigned short)(wp & 0xFFFFu), w0, w1, w2, w3);
                        e2m1x4_to_float4((unsigned short)(wp >> 16), w4, w5, w6, w7);
                        w0 *= sc0; w1 *= sc1; w2 *= sc2; w3 *= sc3;
                        w4 *= sc4; w5 *= sc5; w6 *= sc6; w7 *= sc7;
                        #pragma unroll
                        for (unsigned int r = 0u; r < 8u; ++r) {
                            const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                            acc[r][0] = fmaf(xk, w0, acc[r][0]); acc[r][1] = fmaf(xk, w1, acc[r][1]);
                            acc[r][2] = fmaf(xk, w2, acc[r][2]); acc[r][3] = fmaf(xk, w3, acc[r][3]);
                            acc[r][4] = fmaf(xk, w4, acc[r][4]); acc[r][5] = fmaf(xk, w5, acc[r][5]);
                            acc[r][6] = fmaf(xk, w6, acc[r][6]); acc[r][7] = fmaf(xk, w7, acc[r][7]);
                        }
                    };

                    while (mask) {
                        const unsigned int nbits = (unsigned int)__popc(mask);
                        if (nbits >= 4u) {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b3 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                            const unsigned int w1 = ld_cs_u32(ew + (size_t)(k_base + b1) * 384u);
                            const unsigned int w2 = ld_cs_u32(ew + (size_t)(k_base + b2) * 384u);
                            const unsigned int w3 = ld_cs_u32(ew + (size_t)(k_base + b3) * 384u);
                            accum8(b0, w0);
                            accum8(b1, w1);
                            accum8(b2, w2);
                            accum8(b3, w3);
                        } else if (nbits == 3u) {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                            const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                            const unsigned int w1 = ld_cs_u32(ew + (size_t)(k_base + b1) * 384u);
                            const unsigned int w2 = ld_cs_u32(ew + (size_t)(k_base + b2) * 384u);
                            accum8(b0, w0);
                            accum8(b1, w1);
                            accum8(b2, w2);
                        } else if (nbits == 2u) {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                            const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                            const unsigned int w1 = ld_cs_u32(ew + (size_t)(k_base + b1) * 384u);
                            accum8(b0, w0);
                            accum8(b1, w1);
                        } else {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                            const unsigned int w0 = ld_cs_u32(ew + (size_t)(k_base + b0) * 384u);
                            accum8(b0, w0);
                        }
                    }
                }

                #pragma unroll
                for (unsigned int r = 0u; r < 8u; ++r) {
                    if (r < rc) {
                        if (r > 0u) __syncthreads();
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) s_red[warp][lane][c] = acc[r][c];
                        __syncthreads();
                        if (warp == 0u) {
                            float v[8];
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
                            }
                            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
                            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
                            const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
                            const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
                            const unsigned int sl = (unsigned int)s_slots[r_off + r];
                            *reinterpret_cast<uint4*>(out + (size_t)sl * 768u + n_base + 8u * lane) =
                                make_uint4(*reinterpret_cast<const unsigned int*>(&p0),
                                           *reinterpret_cast<const unsigned int*>(&p1),
                                           *reinterpret_cast<const unsigned int*>(&p2),
                                           *reinterpret_cast<const unsigned int*>(&p3));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ── Unified single-launch 4x-ILP ReLU^2 sparse FC2 (NTILES=6, D_TILE=128, 4 ch/lane) ──
// Eliminates the 2-launch c1+multi split (28 launches/step instead of 56), doubles CTA
// parallelism at M=1 (60 CTAs vs 30 CTAs on 48 SMs), halves register pressure & SMEM (4 KB),
// and issues up to 4 independent ld.global.cs.u16 loads concurrently per warp to hide GB10
// LPDDR5X latency. 100% lossless (bit-compatible FP32 accumulation), works in Spark & Strict.
namespace nano_moe_tc_ns {

template <unsigned int RC>
__device__ __forceinline__ void sparse_w2_v2_chunk(
    const B* __restrict__ x,
    const unsigned char* ew,
    const unsigned char* es,
    const int* s_slots,
    unsigned int r_off,
    float (*s_red)[32][4],
    B* __restrict__ out,
    unsigned int n_base
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned short* xp[RC];
    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        xp[r] = reinterpret_cast<const unsigned short*>(x + (size_t)(unsigned int)s_slots[r_off + r] * 4096u);
    }
    float acc[RC][4];
    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
    }

    for (unsigned int kb = warp; kb < 128u; kb += 8u) {
        const unsigned int kl = (kb << 5) + lane;
        float xv[RC];
        unsigned int any_nz = 0u;
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            const unsigned short bits = __ldg(xp[r] + kl);
            any_nz |= (bits & 0x7FFFu);
            xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const unsigned int sc32 = ld_cs_u32(es + (size_t)kb * 768u);
        const unsigned int k_base = kb << 5;
        float blk[RC][4];
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            blk[r][0] = blk[r][1] = blk[r][2] = blk[r][3] = 0.f;
        }

        auto accum1 = [&](unsigned int b, unsigned short wp) {
            float w0, w1, w2, w3;
            e2m1x4_to_float4(wp, w0, w1, w2, w3);
            #pragma unroll
            for (unsigned int r = 0u; r < RC; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                blk[r][0] = fmaf(xk, w0, blk[r][0]);
                blk[r][1] = fmaf(xk, w1, blk[r][1]);
                blk[r][2] = fmaf(xk, w2, blk[r][2]);
                blk[r][3] = fmaf(xk, w3, blk[r][3]);
            }
        };

        while (mask) {
            const unsigned int nbits = (unsigned int)__popc(mask);
            if (nbits >= 4u) {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b3 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                const unsigned short w1 = ld_cs_u16(ew + (size_t)(k_base + b1) * 384u);
                const unsigned short w2 = ld_cs_u16(ew + (size_t)(k_base + b2) * 384u);
                const unsigned short w3 = ld_cs_u16(ew + (size_t)(k_base + b3) * 384u);
                accum1(b0, w0);
                accum1(b1, w1);
                accum1(b2, w2);
                accum1(b3, w3);
            } else if (nbits == 3u) {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                const unsigned short w1 = ld_cs_u16(ew + (size_t)(k_base + b1) * 384u);
                const unsigned short w2 = ld_cs_u16(ew + (size_t)(k_base + b2) * 384u);
                accum1(b0, w0);
                accum1(b1, w1);
                accum1(b2, w2);
            } else if (nbits == 2u) {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                const unsigned short w1 = ld_cs_u16(ew + (size_t)(k_base + b1) * 384u);
                accum1(b0, w0);
                accum1(b1, w1);
            } else {
                const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                accum1(b0, w0);
            }
        }
        const float sc0 = __uint_as_float((sc32 & 0xFFu) << 23);
        const float sc1 = __uint_as_float(((sc32 >> 8) & 0xFFu) << 23);
        const float sc2 = __uint_as_float(((sc32 >> 16) & 0xFFu) << 23);
        const float sc3 = __uint_as_float((sc32 >> 24) << 23);
        #pragma unroll
        for (unsigned int r = 0u; r < RC; ++r) {
            acc[r][0] = fmaf(blk[r][0], sc0, acc[r][0]);
            acc[r][1] = fmaf(blk[r][1], sc1, acc[r][1]);
            acc[r][2] = fmaf(blk[r][2], sc2, acc[r][2]);
            acc[r][3] = fmaf(blk[r][3], sc3, acc[r][3]);
        }
    }

    #pragma unroll
    for (unsigned int r = 0u; r < RC; ++r) {
        if (r > 0u) __syncthreads();
        #pragma unroll
        for (int c = 0; c < 4; ++c) s_red[warp][lane][c] = acc[r][c];
        __syncthreads();
        if (warp == 0u) {
            float v[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
            }
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
            const unsigned int sl = (unsigned int)s_slots[r_off + r];
            *reinterpret_cast<uint2*>(out + (size_t)sl * 768u + n_base + 4u * lane) =
                make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                           *reinterpret_cast<const unsigned int*>(&p1));
        }
    }
    __syncthreads();
}

} // namespace nano_moe_tc_ns

// Unified persistent 8-warp split-K 4x-ILP ReLU^2 sparse FC2 over ALL units [0..U).
// Grid: (192, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) nano_moe_sparse_w2_v2(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    int* __restrict__ meta,
    B* __restrict__ out
) {
    atlas_pdl_enter();
    using namespace nano_moe_tc_ns;
    const unsigned int U = (unsigned int)meta[0];
    if (U == 0u) return;

    __shared__ int s_slots[MAX_UNIT_ROWS];
    __shared__ int s_item;
    __shared__ float s_red[8][32][4]; // 4 KB (half of v1!)

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    constexpr unsigned int NTILES = 6u; // 768 / 128 -> 4 ch/lane, 64B coalesced weights, 60 CTAs @ M=1!
    const unsigned int total_items = U * NTILES;
    int* claim_ptr = meta + 7;

    while (true) {
        if (tid == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = item / NTILES;
        const unsigned int ntile = item % NTILES;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (tid < cnt) s_slots[tid] = meta[ORDER_OFF + off + tid];
        __syncthreads();

        const unsigned int n_base = ntile * 128u;
        const unsigned char* ew = w_col + (size_t)expert * (4096u * 384u) + (size_t)ntile * 64u + 2u * lane;
        const unsigned char* es = s_col + (size_t)expert * (128u * 768u) + n_base + 4u * lane;

        if (cnt == 1u) {
            sparse_w2_v2_chunk<1u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 2u) {
            sparse_w2_v2_chunk<2u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 3u) {
            sparse_w2_v2_chunk<3u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else if (cnt == 4u) {
            sparse_w2_v2_chunk<4u>(x, ew, es, s_slots, 0u, s_red, out, n_base);
        } else {
            for (unsigned int r_off = 0u; r_off < cnt; r_off += 8u) {
                const unsigned int rc = min(8u, cnt - r_off);
                if (rc == 1u) {
                    sparse_w2_v2_chunk<1u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 2u) {
                    sparse_w2_v2_chunk<2u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 3u) {
                    sparse_w2_v2_chunk<3u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                if (rc == 4u) {
                    sparse_w2_v2_chunk<4u>(x, ew, es, s_slots, r_off, s_red, out, n_base);
                    continue;
                }
                const unsigned short* xp[8];
                #pragma unroll
                for (unsigned int r = 0u; r < 8u; ++r) {
                    const unsigned int sl = (unsigned int)s_slots[r_off + (r < rc ? r : 0u)];
                    xp[r] = reinterpret_cast<const unsigned short*>(x + (size_t)sl * 4096u);
                }
                float acc[8][4];
                #pragma unroll
                for (int r = 0; r < 8; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

                for (unsigned int kb = warp; kb < 128u; kb += 8u) {
                    const unsigned int kl = (kb << 5) + lane;
                    float xv[8];
                    unsigned int any_nz = 0u;
                    #pragma unroll
                    for (unsigned int r = 0u; r < 8u; ++r) {
                        if (r < rc) {
                            const unsigned short bits = __ldg(xp[r] + kl);
                            any_nz |= (bits & 0x7FFFu);
                            xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
                        } else {
                            xv[r] = 0.f;
                        }
                    }
                    unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
                    if (!mask) continue;

                    const unsigned int sc32 = ld_cs_u32(es + (size_t)kb * 768u);
                    const float sc0 = __uint_as_float((sc32 & 0xFFu) << 23);
                    const float sc1 = __uint_as_float(((sc32 >> 8) & 0xFFu) << 23);
                    const float sc2 = __uint_as_float(((sc32 >> 16) & 0xFFu) << 23);
                    const float sc3 = __uint_as_float((sc32 >> 24) << 23);
                    const unsigned int k_base = kb << 5;

                    auto accum8 = [&](unsigned int b, unsigned short wp) {
                        float w0, w1, w2, w3;
                        e2m1x4_to_float4(wp, w0, w1, w2, w3);
                        w0 *= sc0; w1 *= sc1; w2 *= sc2; w3 *= sc3;
                        #pragma unroll
                        for (unsigned int r = 0u; r < 8u; ++r) {
                            const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                            acc[r][0] = fmaf(xk, w0, acc[r][0]);
                            acc[r][1] = fmaf(xk, w1, acc[r][1]);
                            acc[r][2] = fmaf(xk, w2, acc[r][2]);
                            acc[r][3] = fmaf(xk, w3, acc[r][3]);
                        }
                    };

                    while (mask) {
                        const unsigned int nbits = (unsigned int)__popc(mask);
                        if (nbits >= 4u) {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b3 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                            const unsigned short w1 = ld_cs_u16(ew + (size_t)(k_base + b1) * 384u);
                            const unsigned short w2 = ld_cs_u16(ew + (size_t)(k_base + b2) * 384u);
                            const unsigned short w3 = ld_cs_u16(ew + (size_t)(k_base + b3) * 384u);
                            accum8(b0, w0);
                            accum8(b1, w1);
                            accum8(b2, w2);
                            accum8(b3, w3);
                        } else if (nbits == 3u) {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b2 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                            const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                            const unsigned short w1 = ld_cs_u16(ew + (size_t)(k_base + b1) * 384u);
                            const unsigned short w2 = ld_cs_u16(ew + (size_t)(k_base + b2) * 384u);
                            accum8(b0, w0);
                            accum8(b1, w1);
                            accum8(b2, w2);
                        } else if (nbits == 2u) {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask &= mask - 1u;
                            const unsigned int b1 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                            const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                            const unsigned short w1 = ld_cs_u16(ew + (size_t)(k_base + b1) * 384u);
                            accum8(b0, w0);
                            accum8(b1, w1);
                        } else {
                            const unsigned int b0 = (unsigned int)__ffs((int)mask) - 1u; mask = 0u;
                            const unsigned short w0 = ld_cs_u16(ew + (size_t)(k_base + b0) * 384u);
                            accum8(b0, w0);
                        }
                    }
                }

                #pragma unroll
                for (unsigned int r = 0u; r < 8u; ++r) {
                    if (r < rc) {
                        if (r > 0u) __syncthreads();
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) s_red[warp][lane][c] = acc[r][c];
                        __syncthreads();
                        if (warp == 0u) {
                            float v[4];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                v[c] = s_red[0][lane][c] + s_red[1][lane][c] + s_red[2][lane][c] + s_red[3][lane][c]
                                     + s_red[4][lane][c] + s_red[5][lane][c] + s_red[6][lane][c] + s_red[7][lane][c];
                            }
                            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
                            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
                            const unsigned int sl = (unsigned int)s_slots[r_off + r];
                            *reinterpret_cast<uint2*>(out + (size_t)sl * 768u + n_base + 4u * lane) =
                                make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                                           *reinterpret_cast<const unsigned int*>(&p1));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

