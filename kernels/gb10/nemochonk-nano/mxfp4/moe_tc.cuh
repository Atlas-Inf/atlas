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
constexpr unsigned UNIT_OFF = 4u;       // meta[0]=U, meta[1]=claim_w1, meta[2]=claim_w2, meta[3]=pad
constexpr unsigned ORDER_OFF = UNIT_OFF + 3u * MAX_UNITS; // 1636
constexpr unsigned MAX_SLOTS = 1024u;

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

// w1 body (K = 768, N = 4096): 2 warp-groups x 4 warps = 32 output channels / CTA.
// Each warp-group owns 16 channels and walks 12 chunks of 64 K (3 chunks/warp).
template <int NT>
__device__ __forceinline__ void w1_unit_body(
    const B* __restrict__ x, const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
    B* __restrict__ out, const int* s_slots, const unsigned int* s_pair,
    float (*s_red)[4][32][4], unsigned int expert, unsigned int n_base, unsigned int cnt
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int wg = warp >> 2;
    const unsigned int lw = warp & 3u;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int r0 = n_base + wg * 16u + g;
    const unsigned int r1 = r0 + 8u;
    const size_t erow0 = (size_t)expert * 4096u + r0;
    const size_t erow1 = (size_t)expert * 4096u + r1;
    const unsigned char* w0p = w + erow0 * 384u;
    const unsigned char* w1p = w + erow1 * 384u;
    const unsigned char* s0p = s + erow0 * 24u;
    const unsigned char* s1p = s + erow1 * 24u;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    // Prefetch first 64-K chunk (16 values = uint2 per lane).
    unsigned int kb = lw * 64u + c * 16u;
    uint2 cw0 = ld_stream_u2(w0p + (kb >> 1));
    uint2 cw1 = ld_stream_u2(w1p + (kb >> 1));
    unsigned char cs0 = s0p[kb >> 5];
    unsigned char cs1 = s1p[kb >> 5];

    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        uint2 nw0, nw1;
        unsigned char ns0 = 0, ns1 = 0;
        const unsigned int nkb = kb + 256u;
        if (step < 2) {
            nw0 = ld_stream_u2(w0p + (nkb >> 1));
            nw1 = ld_stream_u2(w1p + (nkb >> 1));
            ns0 = s0p[nkb >> 5];
            ns1 = s1p[nkb >> 5];
        }
        unsigned int a[4][4];
        deq4_k16(a, cw0, cw1, e8m0_to_bf16x2(cs0), e8m0_to_bf16x2(cs1), s_pair);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const unsigned int row = 8u * t + g;
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
            if (row < cnt) {
                const int tok = s_slots[row] / 10;
                const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)tok * 768u + kb);
                x0 = xp[0]; x1 = xp[1];
            }
            const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) mma_m16n8k16(acc[t], a[j], xw[2 * j], xw[2 * j + 1]);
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
                float v = s_red[wg][0][lane][i] + s_red[wg][1][lane][i]
                        + s_red[wg][2][lane][i] + s_red[wg][3][lane][i];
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
    B* __restrict__ out, const int* s_slots, const unsigned int* s_pair,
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
            deq4_k16(a, hw0, hw1, sc0, sc1, s_pair);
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
} // namespace nano_moe_tc_ns

// Group up to 1024 routed expert slots (M <= 102) by expert ID, emitting units
// of up to 32 hits sorted heaviest-first so large experts run first with zero tail.
// Grid: (1, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void nano_moe_plan(const int* __restrict__ ids, int* __restrict__ meta, int slots) {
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
        meta[0] = (int)b; // total active units U
        meta[1] = 0;      // atomic work counter for w1
        meta[2] = 0;      // atomic work counter for w2
        meta[3] = 0;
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
    __shared__ unsigned int s_pair[256];
    __shared__ int s_slots[MAX_UNIT_ROWS];
    __shared__ int s_item;
    __shared__ union {
        float w1[2][4][32][4];
        float w2[8][32][4];
    } s_red;

    stage_e2m1_pair_lut(s_pair);
    __syncthreads();

    const unsigned int U = (unsigned int)meta[0];
    const unsigned int n_tiles = down ? 48u : 128u;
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
                case 1: w2_unit_body<1>(x, w, s, out, s_slots, s_pair, s_red.w2, expert, n_base, cnt); break;
                case 2: w2_unit_body<2>(x, w, s, out, s_slots, s_pair, s_red.w2, expert, n_base, cnt); break;
                case 3: w2_unit_body<3>(x, w, s, out, s_slots, s_pair, s_red.w2, expert, n_base, cnt); break;
                default: w2_unit_body<4>(x, w, s, out, s_slots, s_pair, s_red.w2, expert, n_base, cnt); break;
            }
        } else {
            const unsigned int n_base = ntile * 32u;
            switch (nt) {
                case 1: w1_unit_body<1>(x, w, s, out, s_slots, s_pair, s_red.w1, expert, n_base, cnt); break;
                case 2: w1_unit_body<2>(x, w, s, out, s_slots, s_pair, s_red.w1, expert, n_base, cnt); break;
                case 3: w1_unit_body<3>(x, w, s, out, s_slots, s_pair, s_red.w1, expert, n_base, cnt); break;
                default: w1_unit_body<4>(x, w, s, out, s_slots, s_pair, s_red.w1, expert, n_base, cnt); break;
            }
        }
        __syncthreads();
    }
}
