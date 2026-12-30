// SPDX-License-Identifier: AGPL-3.0-only
// Fused chunked WY tensor-core GDP prefill for NemoChonk-Nano (3 Householder
// updates per token, KD=128, VD=64, H=24).
//
// Each chunk processes 16 tokens = 48 Householder substeps on BF16 tensor cores
// (mma.sync m16n8k16) with FP32 state S held in registers and FP32 intermediates
// split into BF16 hi + lo (~16 mantissa bits). Raw BF16 Q and K stay unrounded
// by folding inv_k and inv_q scalars into the small 48x48 / 16x48 / 48x32 tiles,
// matching nano_gdp to ~1e-4 while eliminating nano_factors + serial nano_recur.
//
// Static SMEM = 44.8 KB (<= 48 KB -> 2 CTAs/SM on SM121, 48 CTAs across 24 heads).
// Supports single-stream (segs == nullptr) and packed multi-request varlen prefill.
#pragma once
#include <stdint.h>

namespace nano_gdp_tc {
constexpr int KD = 128;
constexpr int VD = 64;
constexpr int DV = 16;          // 4 CTAs/head x 24 heads = 96 CTAs (2 CTAs/SM!)
constexpr int TK = 16;          // tokens per chunk
constexpr int CH = 48;          // 16 * 3 Householder substeps per chunk
constexpr int KP = 136;         // KD + 8 (conflict-free BF16 stride)
constexpr int VP16 = 24;        // DV + 8 (24 * 2 = 48 B, 16B aligned for cp.async!)
constexpr int CP = 52;          // 48 + 4 (52*4=208 B, 16B aligned for float2!)
constexpr int CP_BF = 56;       // 48 + 8 (16B aligned, conflict-free BF16)

constexpr int OFF_K = 0;                            // bf16 [48][136] = 13,056 B
constexpr int OFF_Q = OFF_K + CH * KP * 2;          // bf16 [16][136] =  4,352 B
constexpr int OFF_V = OFF_Q + TK * KP * 2;          // bf16 [48][24]  =  2,304 B
constexpr int OFF_SH = OFF_V + CH * VP16 * 2;       // bf16 [16][136] =  4,352 B (overlays R, Ud)
constexpr int OFF_SL = OFF_SH + DV * KP * 2;        // bf16 [16][136] =  4,352 B
constexpr int OFF_T = OFF_SL + DV * KP * 2;         // fp32 [48][52]  =  9,984 B (overlays Th)
constexpr int OFF_P = OFF_T + CH * CP * 4;          // bf16 [16][52]  =  1,664 B
constexpr int OFF_SC = OFF_P + TK * CP * 2;         // scalars: ~1,280 B
constexpr int SMEM_BYTES = OFF_SC + 1280;           // 41,344 B <= 49,152 B (2 blocks/SM, 0 spills!)
static_assert(SMEM_BYTES <= 49152, "fits 48 KB static SMEM for 2 blocks/SM");
static_assert(2 * DV * CP * 2 <= 2 * DV * KP * 2, "R + Ud fit inside Sh+Sl");

constexpr int BAR_G0 = 2;

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const B* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t pack2(B lo, B hi) {
    return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}
__device__ __forceinline__ void split_bf(float x, B& h, B& l) {
    h = __float2bfloat16_rn(x);
    l = __float2bfloat16_rn(x - __bfloat162float(h));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void lda(uint32_t (&a)[4], const B* A, int P, int m0, int k0, int grp, int q) {
    a[0] = ld32(A + (m0 + grp) * P + k0 + 2 * q);
    a[1] = ld32(A + (m0 + grp + 8) * P + k0 + 2 * q);
    a[2] = ld32(A + (m0 + grp) * P + k0 + 2 * q + 8);
    a[3] = ld32(A + (m0 + grp + 8) * P + k0 + 2 * q + 8);
}
__device__ __forceinline__ void ldb(uint32_t& b0, uint32_t& b1, const B* Bmat, int P, int n0, int k0, int grp, int q) {
    b0 = ld32(Bmat + (n0 + grp) * P + k0 + 2 * q);
    b1 = ld32(Bmat + (n0 + grp) * P + k0 + 2 * q + 8);
}
// Hardware ldmatrix variants for 16B-aligned strides (KP=136 -> 272 B).
__device__ __forceinline__ void lda_m(uint32_t (&a)[4], const B* A, int P, int m0, int k0, int lane) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(
        A + (m0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * P + k0 + 8 * (lane >> 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void ldb_m(uint32_t& b0, uint32_t& b1, const B* Bmat, int P, int n0, int k0, int lane) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(
        Bmat + (n0 + (lane & 7)) * P + k0 + 8 * ((lane >> 3) & 1));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}
// Transposed hardware ldmatrix.x4 for A = K^T[16 (k0..k0+15) x 16 (i0..i0+15)] from row-major K[CH][KP].
__device__ __forceinline__ void lda_mt(uint32_t (&a)[4], const B* A, int P, int i0, int k0, int lane) {
    const int tid8 = lane >> 3;
    const unsigned addr = (unsigned)__cvta_generic_to_shared(
        A + (i0 + (tid8 >> 1) * 8 + (lane & 7)) * P + k0 + (tid8 & 1) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ int erow(int e, int grp) { return grp + (e >> 1) * 8; }
__device__ __forceinline__ int ecol(int e, int q) { return 2 * q + (e & 1); }
__device__ __forceinline__ void bar_sync(int id, int n) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void mma_bf(float (&acc)[4], const float* T, int ra, int ka, int kb, int cb, int grp, int q) {
    uint32_t ah[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        const float2 x = *reinterpret_cast<const float2*>(
            T + (ra + grp + (f & 1) * 8) * CP + ka + 2 * q + (f >> 1) * 8);
        const __nv_bfloat162 p = __floats2bfloat162_rn(x.x, x.y);
        ah[f] = *reinterpret_cast<const uint32_t*>(&p);
    }
    uint32_t bh[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const int k = kb + 2 * q + f * 8;
        const __nv_bfloat162 p = __floats2bfloat162_rn(T[k * CP + cb + grp], T[(k + 1) * CP + cb + grp]);
        bh[f] = *reinterpret_cast<const uint32_t*>(&p);
    }
    mma(acc, ah, bh[0], bh[1]);
}

__device__ __forceinline__ float fast_sig(float x) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return r;
}

__device__ __forceinline__ float fast_silu(float x) {
    const float hx = 0.5f * x;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hx));
    return fmaf(hx, t, hx);
}

// Invert 48x48 unit lower-triangular (I + L) in place using G0 (warps 0..3, 128 threads).
// Parallelizes L20*B00 on warps 2..3 concurrently with X10 on warps 0..1 to cut Stage 3 MMA depth.
__device__ __forceinline__ void tri_inverse_48(float* T, int tid) {
    const int warp = tid >> 5, grp = (tid & 31) >> 2, q = tid & 3;
    float x[16];
    const int r = tid >> 4, j = tid & 15;
    if (tid < 48) {
        const float* Bblk = T + 16 * r * CP + 16 * r;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float s = 0.f;
            #pragma unroll
            for (int l = 0; l < i; ++l) s += Bblk[i * CP + l] * x[l];
            x[i] = (i == j) ? 1.f : (i > j ? -s : 0.f);
        }
    }
    bar_sync(BAR_G0, 128);
    if (tid < 48) {
        float* Bblk = T + 16 * r * CP + 16 * r;
        #pragma unroll
        for (int i = 0; i < 16; ++i) Bblk[i * CP + j] = x[i];
    }
    bar_sync(BAR_G0, 128);

    // Stage 2: w0..1 compute X10 = -B11 * (L10 * B00) IN PARALLEL with w2..3 computing M20_a = L20 * B00!
    if (warp < 2) {
        const int cb = 8 * warp;
        float acc[4] = {};
        mma_bf(acc, T, 16, 0, 0, cb, grp, q);
        bar_sync(3, 64);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(16 + erow(e, grp)) * CP + cb + ecol(e, q)] = acc[e];
        bar_sync(3, 64);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_bf(acc, T, 16, 16, 16, cb, grp, q);
        bar_sync(3, 64);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(16 + erow(e, grp)) * CP + cb + ecol(e, q)] = -acc[e];
    } else {
        const int cb = 8 * (warp - 2);
        float acc[4] = {};
        mma_bf(acc, T, 32, 0, 0, cb, grp, q);
        bar_sync(4, 64);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)] = acc[e];
    }
    bar_sync(BAR_G0, 128);

    // Stage 3: w0..1 finish M20 = M20_a + L21 * X10 (1 MMA!) while w2..3 compute M21 = L21 * B11 (1 MMA!).
    {
        const int cb = 8 * warp;
        float acc[4] = {};
        if (warp < 2) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)];
            mma_bf(acc, T, 32, 16, 16, cb, grp, q);
        } else {
            mma_bf(acc, T, 32, 16, 16, cb, grp, q);
        }
        bar_sync(BAR_G0, 128);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)] = acc[e];
        bar_sync(BAR_G0, 128);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_bf(acc, T, 32, 32, 32, cb, grp, q);
        bar_sync(BAR_G0, 128);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)] = -acc[e];
        bar_sync(BAR_G0, 128);
    }
}

// Fast 48x48 unit lower-triangular inversion:
//   - Stage 1 runs warp-locally on w0(B00), w1(B11), w2(B22) using __syncwarp() (1 bar_sync vs 7!)
//     while w3 stages L10, L20, L21 into Th in parallel with 32-bit BF16x2 stores (ZERO idx/48!).
//   - Stages 2 & 3 use hardware ldmatrix.x4/.x2 BF16 MMAs via Th & U_sm (ZERO mma_bf!).
__device__ __forceinline__ void tri_inverse_48_ldm(float* T, B* Th, B* U_sm, int tid) {
    const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
    if (warp < 3) {
        const int b16 = 16 * warp;
        // Stage 1a: both 8x8 diagonal blocks in 1 warp (lanes 0..7 = D0, lanes 8..15 = D1).
        float x[8];
        if (lane < 16) {
            const int sub = lane >> 3, j8 = lane & 7;
            const int base = b16 + 8 * sub;
            const float* Bblk = T + base * CP + base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s = 0.f;
                #pragma unroll
                for (int l = 0; l < i; ++l) s += Bblk[i * CP + l] * x[l];
                x[i] = (i == j8) ? 1.f : (i > j8 ? -s : 0.f);
            }
        }
        __syncwarp();
        if (lane < 16) {
            const int sub = lane >> 3, j8 = lane & 7;
            const int base = b16 + 8 * sub;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                T[(base + i) * CP + base + j8] = x[i];
                if (sub == 0) T[(b16 + i) * CP + b16 + 8 + j8] = 0.f;
            }
        }
        __syncwarp();
        // Stage 1b: warp-parallel 8x8 combine (2 rows/lane x 8 cols = all 64 entries of X10).
        const int r0 = (lane >> 3) * 2, c8 = lane & 7;
        float m0 = 0.f, m1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float d0v = T[(b16 + k) * CP + b16 + c8];
            m0 = fmaf(T[(b16 + 8 + r0) * CP + b16 + k], d0v, m0);
            m1 = fmaf(T[(b16 + 8 + r0 + 1) * CP + b16 + k], d0v, m1);
        }
        __syncwarp();
        T[(b16 + 8 + r0) * CP + b16 + c8] = m0;
        T[(b16 + 8 + r0 + 1) * CP + b16 + c8] = m1;
        __syncwarp();
        float x0 = 0.f, x1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mv = T[(b16 + 8 + k) * CP + b16 + c8];
            x0 = fmaf(T[(b16 + 8 + r0) * CP + b16 + 8 + k], mv, x0);
            x1 = fmaf(T[(b16 + 8 + r0 + 1) * CP + b16 + 8 + k], mv, x1);
        }
        __syncwarp();
        T[(b16 + 8 + r0) * CP + b16 + c8] = -x0;
        T[(b16 + 8 + r0 + 1) * CP + b16 + c8] = -x1;
        __syncwarp();

        // Stage BF16 operands directly with 32-bit BF16x2 stores (zero STS.U16 bank conflicts!).
        // All 3 warps (w0=B00, w1=B11, w2=B22) write directly to Th -> zero post-inverse copy pass!
        const int r = lane >> 1, c_base = (lane & 1) * 8;
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const float2 fv = *reinterpret_cast<const float2*>(T + (b16 + r) * CP + b16 + c_base + k);
            *reinterpret_cast<__nv_bfloat162*>(Th + (b16 + r) * CP_BF + b16 + c_base + k) =
                __floats2bfloat162_rn(fv.x, fv.y);
        }
        if (warp < 2) {
            // U_sm[b16 + col][row] = B_w[row][col] (transposed for ldb_m!)
            #pragma unroll
            for (int k = 0; k < 8; k += 2) {
                const float a0 = T[(b16 + c_base + k) * CP + b16 + r];
                const float a1 = T[(b16 + c_base + k + 1) * CP + b16 + r];
                *reinterpret_cast<__nv_bfloat162*>(U_sm + (b16 + r) * CP_BF + c_base + k) =
                    __floats2bfloat162_rn(a0, a1);
            }
        }
    } else {
        // Warp 3 stages L10, L20, L21 -> Th in parallel with Warps 0..2 Stage 1!
        const int r = lane >> 1, c_base = (lane & 1) * 8;
        constexpr int rb[3] = {16, 32, 32};
        constexpr int cb_off[3] = {0, 0, 16};
        #pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            const int rr = rb[blk] + r, cc = cb_off[blk] + c_base;
            #pragma unroll
            for (int k = 0; k < 8; k += 2) {
                const float2 fv = *reinterpret_cast<const float2*>(T + rr * CP + cc + k);
                *reinterpret_cast<__nv_bfloat162*>(Th + rr * CP_BF + cc + k) =
                    __floats2bfloat162_rn(fv.x, fv.y);
            }
        }
    }
    bar_sync(BAR_G0, 128);

    // Stage 2: w0..1 compute X10 = -B11 * (L10 * B00) directly into Th[16..31, 0..15]
    // in parallel with w2..3 computing M20_a = L20 * B00!
    if (warp < 2) {
        const int cb = 8 * warp;
        float acc[4] = {};
        uint32_t a[4], b0, b1;
        lda_m(a, Th, CP_BF, 16, 0, lane);
        ldb_m(b0, b1, U_sm, CP_BF, cb, 0, lane);
        mma(acc, a, b0, b1);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            U_sm[(cb + ecol(e, q)) * CP_BF + 16 + erow(e, grp)] = __float2bfloat16_rn(acc[e]);
        }
        bar_sync(3, 64);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        lda_m(a, Th, CP_BF, 16, 16, lane);
        ldb_m(b0, b1, U_sm, CP_BF, cb, 16, lane);
        mma(acc, a, b0, b1);
        *reinterpret_cast<__nv_bfloat162*>(Th + (16 + grp) * CP_BF + cb + 2 * q) =
            __floats2bfloat162_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__nv_bfloat162*>(Th + (16 + grp + 8) * CP_BF + cb + 2 * q) =
            __floats2bfloat162_rn(-acc[2], -acc[3]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            U_sm[(cb + ecol(e, q)) * CP_BF + 32 + erow(e, grp)] = __float2bfloat16_rn(-acc[e]);
        }
    } else {
        const int cb = 8 * (warp - 2);
        float acc[4] = {};
        uint32_t a[4], b0, b1;
        lda_m(a, Th, CP_BF, 32, 0, lane);
        ldb_m(b0, b1, U_sm, CP_BF, cb, 0, lane);
        mma(acc, a, b0, b1);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)] = acc[e];
        }
    }
    bar_sync(BAR_G0, 128);

    // Stage 3: w0..1 finish M20 = M20_a + L21 * X10 while w2..3 compute M21 = L21 * B11,
    // then -B22 * [M20 | M21] directly into Th[32..47, 0..31] (zero trailing bar_sync!).
    {
        const int cb = 8 * warp;
        float acc[4] = {};
        uint32_t a[4], b0, b1;
        lda_m(a, Th, CP_BF, 32, 16, lane);
        if (warp < 2) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)];
            ldb_m(b0, b1, U_sm, CP_BF, cb, 32, lane);
            mma(acc, a, b0, b1);
        } else {
            ldb_m(b0, b1, U_sm, CP_BF, cb, 0, lane);
            mma(acc, a, b0, b1);
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            U_sm[(cb + ecol(e, q)) * CP_BF + 16 + erow(e, grp)] = __float2bfloat16_rn(acc[e]);
        }
        bar_sync(BAR_G0, 128);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        lda_m(a, Th, CP_BF, 32, 32, lane);
        ldb_m(b0, b1, U_sm, CP_BF, cb, 16, lane);
        mma(acc, a, b0, b1);
        *reinterpret_cast<__nv_bfloat162*>(Th + (32 + grp) * CP_BF + cb + 2 * q) =
            __floats2bfloat162_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__nv_bfloat162*>(Th + (32 + grp + 8) * CP_BF + cb + 2 * q) =
            __floats2bfloat162_rn(-acc[2], -acc[3]);
    }
}

__device__ __forceinline__ void stage_state(const float (&S)[2][4], B* Sh, B* Sl, int warp, int grp, int q) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = 16 * warp + erow(e, grp);
            const int v = 8 * nt + ecol(e, q);
            B h, l;
            split_bf(S[nt][e], h, l);
            Sh[v * KP + k] = h;
            Sl[v * KP + k] = l;
        }
    }
}
} // namespace nano_gdp_tc

// Grid: (4, 24, batch), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_gdp_chunk_tc(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    float* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV) * KD;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    __shared__ __align__(16) char smem[SMEM_BYTES];
    B* Ks = reinterpret_cast<B*>(smem + OFF_K);
    B* Qs = reinterpret_cast<B*>(smem + OFF_Q);
    B* Vs = reinterpret_cast<B*>(smem + OFF_V);
    B* Sh = reinterpret_cast<B*>(smem + OFF_SH);
    B* Sl = reinterpret_cast<B*>(smem + OFF_SL);
    B* Rh = reinterpret_cast<B*>(smem + OFF_SH);                  // [16][52] = 1,664 B
    B* Udh = Rh + DV * CP;                                        // [16][52] = 1,664 B
    float* Tf = reinterpret_cast<float*>(smem + OFF_T);           // [48][52] = 9,984 B
    B* Th = reinterpret_cast<B*>(smem + OFF_T);                   // [48][52] = 4,992 B
    B* P_sm = reinterpret_cast<B*>(smem + OFF_P);                 // [16][52] = 1,664 B
    float* s_gc = reinterpret_cast<float*>(smem + OFF_SC);        // [48]
    float* s_egc = s_gc + CH;                                     // [48]
    float* s_dec = s_egc + CH;                                    // [48]
    float* s_bet = s_dec + CH;                                    // [48]
    float* s_invk = s_bet + CH;                                   // [48]
    float* s_gct = s_invk + CH;                                   // [16]
    float* s_egct = s_gct + TK;                                   // [16]
    float* s_logg = s_egct + TK;                                  // [16]
    float* s_invq = s_logg + TK;                                  // [16]

    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            S[nt][e] = Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))];
        }
    }
    stage_state(S, Sh, Sl, warp, grp, q);

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;

        // 1. Stage Ks[48][136], Qs[16][136], Vs[48][24] via cp.async 16B.
        #pragma unroll
        for (int idx = tid; idx < CH * 16; idx += 256) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Ks + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < nt_live;
            cp16(Qs + r * KP + c8, q_in + (size_t)((tok0 + cs + (valid ? r : 0)) * H + h) * KD + c8, valid);
        }
        if (tid < CH * 2) {
            const int i = tid >> 1, c8 = (tid & 1) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vs + i * VP16 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        if (tid < TK) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float dt = float(decay_in[(size_t)(tok0 + cs + tid) * H + h]) + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        }
        if (tid < CH) {
            float bv = 0.f;
            if (tid < ce) {
                const int t_idx = tok0 + cs + tid / 3;
                bv = sig(float(beta_in[(size_t)(t_idx * H + h) * 3 + (tid % 3)]));
            }
            s_bet[tid] = bv;
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();

        // Prefix sum log_g and compute invk[0..47] (threads 0..191) and invq[0..15] (threads 192..255) in parallel!
        if (tid == 0) {
            float acc = 0.f;
            #pragma unroll
            for (int t = 0; t < TK; ++t) {
                acc += s_logg[t];
                s_gct[t] = (t < nt_live) ? acc : 0.f;
                s_egct[t] = (t < nt_live) ? expf(acc) : 0.f;
            }
            const float gl = s_gct[nt_live - 1];
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const int t = i / 3;
                const float g = (i < ce) ? s_gct[t] : 0.f;
                s_gc[i] = g;
                s_egc[i] = (i < ce) ? s_egct[t] : 0.f;
                s_dec[i] = (i < ce) ? expf(gl - g) : 0.f;
            }
        }
        {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        // Phase 1 (all 8 warps in parallel):
        //   Warps 0,1,2: K*K^T -> L -> Tf
        //   Warp  3:     Q*K^T -> P_sm (no long-lived register array!)
        //   Warps 4,5,6: K*S   -> kS[2][4]
        //   Warp  7:     Q*S   -> o1[2][4]
        float kS[2][4] = {};
        float o1[2][4] = {};

        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1, l0, l1;
                    ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                    ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], qa, h0, h1);
                    mma(o1[nt], qa, l0, l1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else {
            const int r0 = 16 * (warp - 4);
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1, l0, l1;
                        ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                        ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                        mma(kS[nt], ka, h0, h1);
                        mma(kS[nt], ka, l0, l1);
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2: G0 inverts Tf -> Th = BF16((I+L)^-1 * diag(beta)); Warps 4..6 write Rh = BF16(R).
        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if (warp < 7) {
            const int r0 = 16 * (warp - 4);
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = nt * 8 + ecol(e, q);
                    Rh[c * CP + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        // Phase 3: uc = Th * Rh (48x16). Warps 0..5.
        float uc[4] = {};
        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda(th, Th, CP, 16 * mg, ks * 16, grp, q);
                    ldb(h0, h1, Rh, CP, 8 * nh, ks * 16, grp, q);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP + i] = __float2bfloat16_rn(uval);
                Udh[c * CP + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        // Phase 4: Warp 7 finishes O = o1 + P_sm * uc; All 8 warps update FP32 state S.
        if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda(ph, P_sm, CP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Rh, CP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = o1[nt][e];
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        const int k0 = 16 * warp + grp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kr = k0 + (f & 1) * 8;
                const int i = ks * 16 + 2 * q + (f >> 1) * 8;
                ka[f] = pack2(Ks[i * KP + kr], Ks[(i + 1) * KP + kr]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb(h0, h1, Udh, CP, nt * 8, ks * 16, grp, q);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            stage_state(S, Sh, Sl, warp, grp, q);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))] = S[nt][e];
        }
    }
}

// Fused depthwise 4-tap Conv1d + SiLU + chunked WY tensor-core GDP prefill (DV=16, 96 CTAs = 2 CTAs/SM!).
// Eliminates separate conv kernels and 35.4 GB DRAM round-trip. Keeps 3-tap conv histories in registers
// (SMEM = 41,344 B identical to unfused nano_gdp_chunk_tc -> preserves full 2 CTAs/SM occupancy!).
// Grid: (4, 24, batch), Block: (256, 1, 1). Bit-identical to conv + nano_gdp_chunk_tc.
extern "C" __global__ void __launch_bounds__(256, 2) nano_gdp_chunk_tc_conv(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ q_w,
    const B* __restrict__ k_w,
    const B* __restrict__ v_w,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    float* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    constexpr int STATE_BYTES = 24 * 64 * 128 * 4;

    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV) * KD;
    B* q_hist_g = reinterpret_cast<B*>(reinterpret_cast<unsigned char*>(state_ptr) + STATE_BYTES);
    B* k_hist_g = q_hist_g + 3 * 3072;
    B* v_hist_g = k_hist_g + 3 * 9216;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    __shared__ __align__(16) char smem[SMEM_BYTES];
    B* Ks = reinterpret_cast<B*>(smem + OFF_K);
    B* Qs = reinterpret_cast<B*>(smem + OFF_Q);
    B* Vs = reinterpret_cast<B*>(smem + OFF_V);
    B* Sh = reinterpret_cast<B*>(smem + OFF_SH);
    B* Sl = reinterpret_cast<B*>(smem + OFF_SL);
    B* Rh = reinterpret_cast<B*>(smem + OFF_SH);
    B* Udh = Rh + DV * CP;
    float* Tf = reinterpret_cast<float*>(smem + OFF_T);
    B* Th = reinterpret_cast<B*>(smem + OFF_T);
    B* P_sm = reinterpret_cast<B*>(smem + OFF_P);
    float* s_gc = reinterpret_cast<float*>(smem + OFF_SC);
    float* s_egc = s_gc + CH;
    float* s_dec = s_egc + CH;
    float* s_bet = s_dec + CH;
    float* s_invk = s_bet + CH;
    float* s_gct = s_invk + CH;
    float* s_egct = s_gct + TK;
    float* s_logg = s_egct + TK;
    float* s_invq = s_logg + TK;

    // Load 3-tap conv histories once into registers (560 / 256 <= 3 channels/thread, 0 SMEM!).
    B hu[3], hv[3], hz[3];
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            const int ch = h * 128 + ci;
            hu[sl] = q_hist_g[0 * 3072 + ch];
            hv[sl] = q_hist_g[1 * 3072 + ch];
            hz[sl] = q_hist_g[2 * 3072 + ch];
        } else if (ci < 512) {
            const int kc = ci - 128;
            const int ch = h * 384 + kc;
            hu[sl] = k_hist_g[0 * 9216 + ch];
            hv[sl] = k_hist_g[1 * 9216 + ch];
            hz[sl] = k_hist_g[2 * 9216 + ch];
        } else if (ci < 560) {
            const int vc = ci - 512;
            const int j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            hu[sl] = v_hist_g[0 * 4608 + ch];
            hv[sl] = v_hist_g[1 * 4608 + ch];
            hz[sl] = v_hist_g[2 * 4608 + ch];
        }
    }

    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            S[nt][e] = Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))];
        }
    }
    stage_state(S, Sh, Sl, warp, grp, q);

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;

        // 1. Stage raw Q/K/V via coalesced 16B cp.async bursts into Qs/Ks/Vs.
        #pragma unroll
        for (int idx = tid; idx < CH * 16; idx += 256) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Ks + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < nt_live;
            cp16(Qs + r * KP + c8, q_in + (size_t)((tok0 + cs + (valid ? r : 0)) * H + h) * KD + c8, valid);
        }
        if (tid < CH * 2) {
            const int i = tid >> 1, c8 = (tid & 1) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vs + i * VP16 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        if (tid < TK) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float dt = float(decay_in[(size_t)(tok0 + cs + tid) * H + h]) + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        }
        if (tid < CH) {
            float bv = 0.f;
            if (tid < ce) {
                const int t_idx = tok0 + cs + tid / 3;
                bv = sig(float(beta_in[(size_t)(t_idx * H + h) * 3 + (tid % 3)]));
            }
            s_bet[tid] = bv;
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();

        // In-place SMEM 4-tap Conv1d + SiLU using register histories (#pragma unroll 1 -> 2 CTAs/SM!).
        #pragma unroll
        for (int sl = 0; sl < 3; ++sl) {
            const int ci = tid + sl * 256;
            if (ci >= 560) break;
            B u = hu[sl], v = hv[sl], z = hz[sl];
            if (ci < 128) {
                const int d = ci, ch = h * 128 + d;
                const uint2 wv = *reinterpret_cast<const uint2*>(q_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const B a = Qs[r * KP + d];
                    const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
                    Qs[r * KP + d] = B(s * sig(s));
                    u = v; v = z; z = a;
                }
            } else if (ci < 512) {
                const int kc = ci - 128, j = kc >> 7, d = kc & 127, ch = h * 384 + kc;
                const uint2 wv = *reinterpret_cast<const uint2*>(k_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const B a = Ks[(3 * r + j) * KP + d];
                    const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
                    Ks[(3 * r + j) * KP + d] = B(s * sig(s));
                    u = v; v = z; z = a;
                }
            } else {
                const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
                const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
                const uint2 wv = *reinterpret_cast<const uint2*>(v_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const B a = Vs[(3 * r + j) * VP16 + dv];
                    const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
                    Vs[(3 * r + j) * VP16 + dv] = B(s * sig(s));
                    u = v; v = z; z = a;
                }
            }
            hu[sl] = u; hv[sl] = v; hz[sl] = z;
        }
        __syncthreads();

        // Prefix sum log_g and compute invk[0..47] (threads 0..191) and invq[0..15] (threads 192..255) in parallel!
        if (tid == 0) {
            float acc = 0.f;
            #pragma unroll
            for (int t = 0; t < TK; ++t) {
                acc += s_logg[t];
                s_gct[t] = (t < nt_live) ? acc : 0.f;
                s_egct[t] = (t < nt_live) ? expf(acc) : 0.f;
            }
            const float gl = s_gct[nt_live - 1];
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const int t = i / 3;
                const float g = (i < ce) ? s_gct[t] : 0.f;
                s_gc[i] = g;
                s_egc[i] = (i < ce) ? s_egct[t] : 0.f;
                s_dec[i] = (i < ce) ? expf(gl - g) : 0.f;
            }
        }
        {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        float kS[2][4] = {};
        float o1[2][4] = {};

        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1, l0, l1;
                    ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                    ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], qa, h0, h1);
                    mma(o1[nt], qa, l0, l1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else {
            const int r0 = 16 * (warp - 4);
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1, l0, l1;
                        ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                        ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                        mma(kS[nt], ka, h0, h1);
                        mma(kS[nt], ka, l0, l1);
                    }
                }
            }
        }
        __syncthreads();

        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if (warp < 7) {
            const int r0 = 16 * (warp - 4);
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = nt * 8 + ecol(e, q);
                    Rh[c * CP + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        float uc[4] = {};
        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda(th, Th, CP, 16 * mg, ks * 16, grp, q);
                    ldb(h0, h1, Rh, CP, 8 * nh, ks * 16, grp, q);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP + i] = __float2bfloat16_rn(uval);
                Udh[c * CP + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda(ph, P_sm, CP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Rh, CP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = o1[nt][e];
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        const int k0 = 16 * warp + grp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kr = k0 + (f & 1) * 8;
                const int i = ks * 16 + 2 * q + (f >> 1) * 8;
                ka[f] = pack2(Ks[i * KP + kr], Ks[(i + 1) * KP + kr]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb(h0, h1, Udh, CP, nt * 8, ks * 16, grp, q);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            stage_state(S, Sh, Sl, warp, grp, q);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))] = S[nt][e];
        }
    }

    // Commit final 3-tap conv histories back to global state (vb == 0 owns Q & K; each vb owns its V slice).
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            if (vb == 0) {
                const int ch = h * 128 + ci;
                q_hist_g[0 * 3072 + ch] = hu[sl];
                q_hist_g[1 * 3072 + ch] = hv[sl];
                q_hist_g[2 * 3072 + ch] = hz[sl];
            }
        } else if (ci < 512) {
            if (vb == 0) {
                const int kc = ci - 128;
                const int ch = h * 384 + kc;
                k_hist_g[0 * 9216 + ch] = hu[sl];
                k_hist_g[1 * 9216 + ch] = hv[sl];
                k_hist_g[2 * 9216 + ch] = hz[sl];
            }
        } else if (ci < 560) {
            const int vc = ci - 512;
            const int j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            v_hist_g[0 * 4608 + ch] = hu[sl];
            v_hist_g[1 * 4608 + ch] = hv[sl];
            v_hist_g[2 * 4608 + ch] = hz[sl];
        }
    }
}

// 16-warp (512-thread) DV=32 double-buffered cp.async fused Conv1d + SiLU + WY TC GDP (48 CTAs = 1 CTA/SM).
// Halves Q/K DRAM reads (56 GB -> 28 GB), eliminates the 35.4 GB conv round-trip, overlaps chunk n+1
// DRAM->SMEM cp.async (21.2 KB) across the entire compute of chunk n, keeps FP32 state S in registers,
// and stages single-BF16 Sh[32][136] so both V-halves run 100% in parallel with zero serialization.
// Grid: (2, 24, batch), Block: (512, 1, 1). Dynamic SMEM = 64,128 B (1 CTA/SM, zero occupancy loss).
template <bool PROF, int ISSUE_MODE = 0, bool STRIDED = false>
__device__ __forceinline__ void nano_gdp_dv32_w16_impl(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ q_w,
    const B* __restrict__ k_w,
    const B* __restrict__ v_w,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    B* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows,
    unsigned long long* __restrict__ prof_cyc,
    float q_scale = 1.f,
    float k_scale = 1.f,
    float bd_scale = 1.f
) {
    using namespace nano_gdp_tc;
    constexpr int STATE_BYTES = 24 * 64 * 128 * 4;
    constexpr int DV32 = 32;
    constexpr int VP32 = 40;
    constexpr size_t Q_ROW = STRIDED ? 18560u : 3072u;
    constexpr size_t K_ROW = STRIDED ? 18560u : 9216u;
    constexpr size_t V_ROW = STRIDED ? 18560u : 4608u;
    constexpr size_t BD_ROW = STRIDED ? 18560u : 128u;
    constexpr int O_K_REL = 0;
    constexpr int O_Q_REL = O_K_REL + CH * KP * 2;      // 13,056
    constexpr int O_V_REL = O_Q_REL + TK * KP * 2;      // 17,408
    constexpr int KQV_BYTES = O_V_REL + CH * VP32 * 2;  // 21,248 B per stage (16B aligned)
    constexpr int O_SH = 2 * KQV_BYTES;                 // 42,496 (Sh[32][136] = 8,704 B, overlays Rh + Udh)
    constexpr int O_T  = O_SH + DV32 * KP * 2;          // 51,200 (Tf[48][52] = 9,984 B)
    constexpr int O_P  = O_T  + CH * CP * 4;            // 61,184 (P_sm[16][56] = 1,792 B)
    constexpr int O_SC = O_P  + TK * CP_BF * 2;         // 62,976
    constexpr int O_VH = O_SC + 1536;                   // 64,512 (s_vhist[3][96] = 1,152 B + s_vw[96] = 768 B)
    constexpr int O_USM = O_VH + 1920;                  // 66,432 (U_sm[32][56] = 3,584 B)
    constexpr int O_TH = O_USM + DV32 * CP_BF * 2;      // 70,016 (Th[48][56] = 5,376 B)
    constexpr int O_QKH = O_TH + CH * CP_BF * 2;        // 75,392 (s_qkhist[3][256] BF16x2 = 3,072 B)
    constexpr int W16_SMEM = O_QKH + 3 * 256 * 4;       // 78,464 B (1 CTA/SM, 0 spills!)
    static_assert(W16_SMEM == 78464, "dv32_w16 dynamic SMEM must match launcher");
    static_assert(2 * DV32 * CP_BF * 2 <= DV32 * KP * 2, "Rh + Udh fit inside Sh[32][KP]");

    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
    const int half = warp >> 3; // 0 for warps 0..7 (V 0..15), 1 for warps 8..15 (V 16..31)
    const int lw = warp & 7;    // 0..7 within each 8-warp half

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV32) * KD;
    B* q_hist_g = reinterpret_cast<B*>(reinterpret_cast<unsigned char*>(state_ptr) + STATE_BYTES);
    B* k_hist_g = q_hist_g + 3 * 3072;
    B* v_hist_g = k_hist_g + 3 * 9216;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    extern __shared__ __align__(16) char smem[];
    B* Sh = reinterpret_cast<B*>(smem + O_SH);
    B* Rh = reinterpret_cast<B*>(smem + O_SH);
    B* Udh = Rh + DV32 * CP_BF;
    B* U_sm = reinterpret_cast<B*>(smem + O_USM);
    float* Tf = reinterpret_cast<float*>(smem + O_T);
    B* Th = reinterpret_cast<B*>(smem + O_TH);
    B* P_sm = reinterpret_cast<B*>(smem + O_P);
    float* s_gc = reinterpret_cast<float*>(smem + O_SC);
    float* s_egc = s_gc + CH;
    float* s_dec = s_egc + CH;
    float* s_bet = s_dec + CH;
    float* s_invk = s_bet + CH;
    float* s_gct = s_invk + CH;
    float* s_egct = s_gct + TK;
    float* s_logg = s_egct + TK;
    float* s_invq = s_logg + TK;
    float* s_invegc = s_invq + TK;
    float* s_vhist = reinterpret_cast<float*>(smem + O_VH);          // [3][96] = 1,152 B
    uint2* s_vw = reinterpret_cast<uint2*>(smem + O_VH + 1152);      // [96]    =   768 B
    uint32_t* s_qkhist = reinterpret_cast<uint32_t*>(smem + O_QKH);  // [3][256] BF16x2

    // All-16-warp async prefetch (ISSUE_MODE==0: after P2) or 6-warp w10..15 prefetch (ISSUE_MODE==1: inside P3).
    auto issue_kqv = [&](int cs_i, int st) __attribute__((always_inline)) {
        const int tid_i = (ISSUE_MODE == 1) ? (tid - 320) : tid;
        const int stride_i = (ISSUE_MODE == 1) ? 192 : 512;
        const int ntl = min(TK, len - cs_i);
        const int ce_i = 3 * ntl;
        char* stage_p = smem + st * KQV_BYTES;
        B* Kd = reinterpret_cast<B*>(stage_p + O_K_REL);
        B* Qd = reinterpret_cast<B*>(stage_p + O_Q_REL);
        B* Vd = reinterpret_cast<B*>(stage_p + O_V_REL);
        #pragma unroll
        for (int idx = tid_i; idx < CH * 16; idx += stride_i) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce_i;
            const int t_idx = valid ? (tok0 + cs_i + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Kd + i * KP + c8, k_in + (size_t)t_idx * K_ROW + (size_t)(h * 3 + j_idx) * KD + c8, valid);
        }
        if constexpr (ISSUE_MODE == 1) {
            #pragma unroll
            for (int idx = tid_i; idx < 256; idx += 192) {
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                const bool valid = r < ntl;
                cp16(Qd + r * KP + c8, q_in + (size_t)(tok0 + cs_i + (valid ? r : 0)) * Q_ROW + (size_t)h * KD + c8, valid);
            }
            {
                const int i = tid_i >> 2, c8 = (tid_i & 3) * 8;
                const bool valid = i < ce_i;
                const int t_idx = valid ? (tok0 + cs_i + i / 3) : tok0;
                const int j_idx = valid ? (i % 3) : 0;
                cp16(Vd + i * VP32 + c8, v_in + (size_t)t_idx * V_ROW + (size_t)(h * 3 + j_idx) * VD + vb * DV32 + c8, valid);
            }
        } else {
            if (tid < 256) {
                const int r = tid >> 4, c8 = (tid & 15) * 8;
                const bool valid = r < ntl;
                cp16(Qd + r * KP + c8, q_in + (size_t)(tok0 + cs_i + (valid ? r : 0)) * Q_ROW + (size_t)h * KD + c8, valid);
            } else if (tid < 256 + CH * 4) {
                const int u = tid - 256;
                const int i = u >> 2, c8 = (u & 3) * 8;
                const bool valid = i < ce_i;
                const int t_idx = valid ? (tok0 + cs_i + i / 3) : tok0;
                const int j_idx = valid ? (i % 3) : 0;
                cp16(Vd + i * VP32 + c8, v_in + (size_t)t_idx * V_ROW + (size_t)(h * 3 + j_idx) * VD + vb * DV32 + c8, valid);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Prologue: launch chunk 0 K/Q/V DRAM->SMEM cp.async BEFORE loading state + histories!
    if (ISSUE_MODE == 0 || ISSUE_MODE == 2 || warp >= 10) {
        issue_kqv(0, 0);
    }

    // Zero Th once so upper 3 off-diagonal 16x16 blocks remain 0 forever across all chunks!
    for (int idx = tid; idx < CH * CP_BF / 2; idx += 512) {
        reinterpret_cast<uint32_t*>(Th)[idx] = 0u;
    }

    // 2-channel BF16x2 weights (uint4 = 16B aligned) + SMEM Q/K history (frees 3 regs/thread!).
    const int pair = tid & 255;
    const int half_t = tid >> 8; // 0: r=0..7, 1: r=8..15
    const bool is_q = (pair < 64);
    const uint4 w2_pack = is_q
        ? *reinterpret_cast<const uint4*>(q_w + 4 * (h * 128 + pair * 2))
        : *reinterpret_cast<const uint4*>(k_w + 4 * (h * 384 + (pair - 64) * 2));
    if (half_t == 0) {
        if (is_q) {
            const int ch = h * 128 + pair * 2;
            s_qkhist[0 * 256 + pair] = *reinterpret_cast<const uint32_t*>(q_hist_g + 0 * 3072 + ch);
            s_qkhist[1 * 256 + pair] = *reinterpret_cast<const uint32_t*>(q_hist_g + 1 * 3072 + ch);
            s_qkhist[2 * 256 + pair] = *reinterpret_cast<const uint32_t*>(q_hist_g + 2 * 3072 + ch);
        } else {
            const int ch = h * 384 + (pair - 64) * 2;
            s_qkhist[0 * 256 + pair] = *reinterpret_cast<const uint32_t*>(k_hist_g + 0 * 9216 + ch);
            s_qkhist[1 * 256 + pair] = *reinterpret_cast<const uint32_t*>(k_hist_g + 1 * 9216 + ch);
            s_qkhist[2 * 256 + pair] = *reinterpret_cast<const uint32_t*>(k_hist_g + 2 * 9216 + ch);
        }
    }
    if (tid >= 384 && tid < 480) {
        const int vi = tid - 384;
        const int j = vi >> 5, dv = vi & 31;
        const int ch = (h * 3 + j) * 64 + vb * DV32 + dv;
        s_vhist[0 * 96 + vi] = float(v_hist_g[0 * 4608 + ch]);
        s_vhist[1 * 96 + vi] = float(v_hist_g[1 * 4608 + ch]);
        s_vhist[2 * 96 + vi] = float(v_hist_g[2 * 4608 + ch]);
        s_vw[vi] = *reinterpret_cast<const uint2*>(v_w + 4 * ch);
    }

    // Load FP32 state S[2][4] (half=0 owns V 0..15, half=1 owns V 16..31) and stage BF16 Sh[32][136].
    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = half * 16 + 8 * nt + ecol(e, q);
            const int k = 16 * lw + erow(e, grp);
            const float sv = Hstate[v * KD + k];
            S[nt][e] = sv;
            Sh[v * KP + k] = __float2bfloat16_rn(sv);
        }
    }

    unsigned long long pc[8] = {};
    const bool do_prof = PROF && (vb == 0) && (h == 0) && (b == 0) && (tid == 0);
    for (int cs = 0; cs < len; cs += TK) {
        unsigned long long t0 = 0, t1 = 0;
        if (do_prof) t0 = clock64();
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;
        const int st = (cs >> 4) & 1;
        char* cur_p = smem + st * KQV_BYTES;
        B* Ks = reinterpret_cast<B*>(cur_p + O_K_REL);
        B* Qs = reinterpret_cast<B*>(cur_p + O_Q_REL);
        B* Vs = reinterpret_cast<B*>(cur_p + O_V_REL);
        const bool has_next = (cs + TK < len);

        // 1. Load 64 scalar gates on w0..1 while w12..15 wait for the stage-st cp.async issued in prev P5.
        if (tid < 16) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float raw_d = decay_in
                    ? float(decay_in[(size_t)(tok0 + cs + tid) * H + h])
                    : (float(beta_in[(size_t)(tok0 + cs + tid) * BD_ROW + 72u + h]) * (STRIDED ? bd_scale : 1.f));
                const float dt = raw_d + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        } else if (tid < 64) {
            const int i = tid - 16;
            float bv = 0.f;
            if (i < ce) {
                const int t_idx = tok0 + cs + i / 3;
                const float raw_b = decay_in
                    ? float(beta_in[(size_t)(t_idx * H + h) * 3 + (i % 3)])
                    : (float(beta_in[(size_t)t_idx * BD_ROW + h * 3u + (i % 3)]) * (STRIDED ? bd_scale : 1.f));
                bv = fast_sig(raw_b);
            }
            s_bet[i] = bv;
        }
        if (ISSUE_MODE == 2) {
            asm volatile("barrier.cluster.arrive;\n barrier.cluster.wait;\n" ::: "memory");
        }
        if (ISSUE_MODE == 0 || ISSUE_MODE == 2 || warp >= 10) {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (do_prof) { t1 = clock64(); pc[0] += t1 - t0; t0 = t1; }

        // 2. Vectorized 2-channel BF16x2 FIR-split Q/K Conv1d + 1-MUFU tanh SiLU (all 16 warps busy,
        //    zero STS.U16 bank conflicts, zero PRMT, 2x fewer LDS/STS/F2FP/MUFU ops!).
        {
            const B* wba = reinterpret_cast<const B*>(&w2_pack.x);
            const B* wbb = reinterpret_cast<const B*>(&w2_pack.z);
            const float csc = STRIDED ? (is_q ? q_scale : k_scale) : 1.f;
            const float w0a = float(wba[0]) * csc, w1a = float(wba[1]) * csc, w2a = float(wba[2]) * csc, w3a = float(wba[3]) * csc;
            const float w0b = float(wbb[0]) * csc, w1b = float(wbb[1]) * csc, w2b = float(wbb[2]) * csc, w3b = float(wbb[3]) * csc;
            uint32_t* base32 = reinterpret_cast<uint32_t*>(
                is_q ? (Qs + pair * 2) : (Ks + (((pair - 64) >> 6)) * KP + (((pair - 64) & 63) * 2)));
            const int stride32 = is_q ? (KP / 2) : (3 * KP / 2);
            auto unpack2 = [](uint32_t u) __attribute__((always_inline)) -> float2 {
                return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            };
            auto pack_bf2 = [](float a, float b) __attribute__((always_inline)) -> uint32_t {
                const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
                return *reinterpret_cast<const uint32_t*>(&p);
            };
            if (nt_live == 16) {
                uint32_t hu_p, hv_p, hz_p;
                if (half_t == 0) {
                    hu_p = s_qkhist[0 * 256 + pair];
                    hv_p = s_qkhist[1 * 256 + pair];
                    hz_p = s_qkhist[2 * 256 + pair];
                } else {
                    hu_p = base32[5 * stride32];
                    hv_p = base32[6 * stride32];
                    hz_p = base32[7 * stride32];
                }
                __syncthreads();
                float2 u2 = unpack2(hu_p), v2 = unpack2(hv_p), z2 = unpack2(hz_p);
                const int r_off = half_t * 8;
                uint32_t raw_tail[3];
                #pragma unroll
                for (int r = 0; r < 8; r += 4) {
                    const uint32_t p0 = base32[(r_off + r + 0) * stride32];
                    const uint32_t p1 = base32[(r_off + r + 1) * stride32];
                    const uint32_t p2 = base32[(r_off + r + 2) * stride32];
                    const uint32_t p3 = base32[(r_off + r + 3) * stride32];
                    if (r == 4) { raw_tail[0] = p1; raw_tail[1] = p2; raw_tail[2] = p3; }
                    const float2 a0 = unpack2(p0), a1 = unpack2(p1), a2 = unpack2(p2), a3 = unpack2(p3);
                    const float s0x = fmaf(a0.x, w3a, fmaf(z2.x, w2a, fmaf(v2.x, w1a, u2.x * w0a)));
                    const float s0y = fmaf(a0.y, w3b, fmaf(z2.y, w2b, fmaf(v2.y, w1b, u2.y * w0b)));
                    const float s1x = fmaf(a1.x, w3a, fmaf(a0.x, w2a, fmaf(z2.x, w1a, v2.x * w0a)));
                    const float s1y = fmaf(a1.y, w3b, fmaf(a0.y, w2b, fmaf(z2.y, w1b, v2.y * w0b)));
                    const float s2x = fmaf(a2.x, w3a, fmaf(a1.x, w2a, fmaf(a0.x, w1a, z2.x * w0a)));
                    const float s2y = fmaf(a2.y, w3b, fmaf(a1.y, w2b, fmaf(a0.y, w1b, z2.y * w0b)));
                    const float s3x = fmaf(a3.x, w3a, fmaf(a2.x, w2a, fmaf(a1.x, w1a, a0.x * w0a)));
                    const float s3y = fmaf(a3.y, w3b, fmaf(a2.y, w2b, fmaf(a1.y, w1b, a0.y * w0b)));
                    base32[(r_off + r + 0) * stride32] = pack_bf2(fast_silu(s0x), fast_silu(s0y));
                    base32[(r_off + r + 1) * stride32] = pack_bf2(fast_silu(s1x), fast_silu(s1y));
                    base32[(r_off + r + 2) * stride32] = pack_bf2(fast_silu(s2x), fast_silu(s2y));
                    base32[(r_off + r + 3) * stride32] = pack_bf2(fast_silu(s3x), fast_silu(s3y));
                    u2 = a1; v2 = a2; z2 = a3;
                }
                if (half_t == 1) {
                    s_qkhist[0 * 256 + pair] = raw_tail[0];
                    s_qkhist[1 * 256 + pair] = raw_tail[1];
                    s_qkhist[2 * 256 + pair] = raw_tail[2];
                }
            } else if (half_t == 0) {
                uint32_t hu_p = s_qkhist[0 * 256 + pair];
                uint32_t hv_p = s_qkhist[1 * 256 + pair];
                uint32_t hz_p = s_qkhist[2 * 256 + pair];
                float2 u2 = unpack2(hu_p), v2 = unpack2(hv_p), z2 = unpack2(hz_p);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const uint32_t ap = base32[r * stride32];
                    const float2 a = unpack2(ap);
                    const float sx = fmaf(a.x, w3a, fmaf(z2.x, w2a, fmaf(v2.x, w1a, u2.x * w0a)));
                    const float sy = fmaf(a.y, w3b, fmaf(z2.y, w2b, fmaf(v2.y, w1b, u2.y * w0b)));
                    base32[r * stride32] = pack_bf2(fast_silu(sx), fast_silu(sy));
                    hu_p = hv_p; hv_p = hz_p; hz_p = ap;
                    u2 = v2; v2 = z2; z2 = a;
                }
                s_qkhist[0 * 256 + pair] = hu_p;
                s_qkhist[1 * 256 + pair] = hv_p;
                s_qkhist[2 * 256 + pair] = hz_p;
            }
        }
        __syncthreads();
        if (do_prof) { t1 = clock64(); pc[1] += t1 - t0; t0 = t1; }
        if ((ISSUE_MODE == 0 || ISSUE_MODE == 2) && has_next) {
            issue_kqv(cs + TK, st ^ 1);
        }

        // 3. Parallel warp-8 prefix scan + __expf alongside invk/invq (w0..7) AND optional w10..15 prefetch!
        if (warp == 8) {
            float lg = (lane < TK) ? s_logg[lane] : 0.f;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, lg, off);
                if (lane >= off && lane < TK) lg += up;
            }
            const float gl = __shfl_sync(0xffffffffu, lg, nt_live - 1);
            const bool safe_inv = (gl > -80.f);
            if (lane < TK) {
                const bool live = lane < nt_live;
                const float g = live ? lg : 0.f;
                const float eg = live ? __expf(g) : 0.f;
                const float ieg = (live && safe_inv) ? __expf(-g) : 0.f;
                const float dc = live ? __expf(gl - g) : 0.f;
                s_gct[lane] = g;
                s_egct[lane] = eg;
                const int b3 = 3 * lane;
                s_gc[b3] = g;       s_gc[b3 + 1] = g;       s_gc[b3 + 2] = g;
                s_egc[b3] = eg;     s_egc[b3 + 1] = eg;     s_egc[b3 + 2] = eg;
                s_invegc[b3] = ieg; s_invegc[b3 + 1] = ieg; s_invegc[b3 + 2] = ieg;
                s_dec[b3] = dc;     s_dec[b3 + 1] = dc;     s_dec[b3 + 2] = dc;
            }
        } else if (tid < 256) {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        } else if (ISSUE_MODE == 1 && warp >= 10 && has_next) {
            issue_kqv(cs + TK, st ^ 1);
        }
        __syncthreads();
        if (do_prof) { t1 = clock64(); pc[2] += t1 - t0; t0 = t1; }

        // 4. All-16-warps-busy balanced TC phase + V-conv (max 32 MMAs/warp, <= 16 acc regs -> STACK:0!):
        //    w0: K@K^T (r0=0, nt=0..1) + (r0=32, nt=4..5) [32 MMAs]
        //    w1: K@K^T (r0=16, nt=0..3) [32 MMAs]
        //    w2: K@K^T (r0=32, nt=0..3) [32 MMAs]
        //    w3/w15: Q@K^T (nt=0..2 / nt=3..5) [24 MMAs each]
        //    w4..6/w8..10: K@Sh [16 MMAs], w7/w11: Q@Sh [16 MMAs], w12..14: 4x-unrolled V-conv.
        float kS[2][4] = {};
        float o1[2][4] = {};
        auto store_kk = [&](int r0, int nt_base, int n_cnt, const float (&kk)[4][4]) __attribute__((always_inline)) {
            const bool fast_exp = (s_gct[nt_live - 1] > -80.f);
            if (fast_exp) {
                const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp] * s_egc[r0 + grp];
                const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8] * s_egc[r0 + grp + 8];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt >= n_cnt) break;
                    const int c0 = (nt_base + nt) * 8 + 2 * q;
                    const float ik0 = s_invk[c0] * s_invegc[c0];
                    const float ik1 = s_invk[c0 + 1] * s_invegc[c0 + 1];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = r0 + erow(e, grp);
                        const int col = c0 + (e & 1);
                        const float br = (e < 2) ? br0 : br1;
                        const float ik = (e & 1) ? ik1 : ik0;
                        Tf[i * CP + col] = (col < i && i < ce) ? (br * ik * kk[nt][e]) : 0.f;
                    }
                }
            } else {
                const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
                const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
                const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt >= n_cnt) break;
                    const int c0 = (nt_base + nt) * 8 + 2 * q;
                    const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                    const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = r0 + erow(e, grp);
                        const int col = c0 + (e & 1);
                        const float gr = (e < 2) ? gr0 : gr1;
                        const float br = (e < 2) ? br0 : br1;
                        const float gc = (e & 1) ? gc1 : gc0;
                        const float ik = (e & 1) ? ik1 : ik0;
                        const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                        Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                    }
                }
            }
        };

        if (warp == 0) {
            float kk[4][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ka[4];
                lda_m(ka, Ks, KP, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t b0, b1;
                    ldb_m(b0, b1, Ks, KP, nt * 8, ks * 16, lane);
                    mma(kk[nt], ka, b0, b1);
                }
            }
            store_kk(0, 0, 2, kk);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                kk[nt][0] = kk[nt][1] = kk[nt][2] = kk[nt][3] = 0.f;
            }
            if (32 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda_m(ka, Ks, KP, 32, ks * 16, lane);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t b0, b1;
                        ldb_m(b0, b1, Ks, KP, (4 + nt) * 8, ks * 16, lane);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            store_kk(32, 4, 2, kk);
        } else if (warp == 1 || warp == 2) {
            const int r0 = 16 * warp;
            float kk[4][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda_m(ka, Ks, KP, r0, ks * 16, lane);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0, b1;
                        ldb_m(b0, b1, Ks, KP, nt * 8, ks * 16, lane);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            store_kk(r0, 0, 4, kk);
        } else if (warp == 3 || warp == 15) {
            const int nt_base = (warp == 15) ? 3 : 0;
            float pk[3][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda_m(qa, Qs, KP, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    uint32_t b0, b1;
                    ldb_m(b0, b1, Ks, KP, (nt_base + nt) * 8, ks * 16, lane);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const bool fast_exp = (s_gct[nt_live - 1] > -80.f);
            if (fast_exp) {
                const float iq0 = s_invq[grp] * s_egct[grp];
                const float iq1 = s_invq[grp + 8] * s_egct[grp + 8];
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int c0 = (nt_base + nt) * 8 + 2 * q;
                    const float ik0 = s_invk[c0] * s_invegc[c0];
                    const float ik1 = s_invk[c0 + 1] * s_invegc[c0 + 1];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int row = erow(e, grp);
                        const int col = c0 + (e & 1);
                        const float iq = (e < 2) ? iq0 : iq1;
                        const float ik = (e & 1) ? ik1 : ik0;
                        const float pval = iq * ik * pk[nt][e];
                        P_sm[row * CP_BF + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                    }
                }
            } else {
                const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
                const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int c0 = (nt_base + nt) * 8 + 2 * q;
                    const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                    const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int row = erow(e, grp);
                        const int col = c0 + (e & 1);
                        const float gt = (e < 2) ? gt0 : gt1;
                        const float iq = (e < 2) ? iq0 : iq1;
                        const float gc = (e & 1) ? gc1 : gc0;
                        const float ik = (e & 1) ? ik1 : ik0;
                        const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                        P_sm[row * CP_BF + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                    }
                }
            }
        } else if (warp == 7 || warp == 11) {
            const int v_off = (warp == 11) ? 16 : 0;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda_m(qa, Qs, KP, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb_m(h0, h1, Sh, KP, v_off + nt * 8, ks * 16, lane);
                    mma(o1[nt], qa, h0, h1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else if ((warp >= 4 && warp < 7) || (warp >= 8 && warp < 11)) {
            const int vh = (warp >= 8) ? 1 : 0;
            const int r0 = 16 * (vh ? (warp - 8) : (warp - 4));
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda_m(ka, Ks, KP, r0, ks * 16, lane);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1;
                        ldb_m(h0, h1, Sh, KP, vh * 16 + nt * 8, ks * 16, lane);
                        mma(kS[nt], ka, h0, h1);
                    }
                }
            }
        } else if (warp >= 12 && warp < 15) {
            const int vi = tid - 384;
            const int j = vi >> 5, dv = vi & 31;
            const uint2 wv = s_vw[vi];
            const B* wb = reinterpret_cast<const B*>(&wv);
            const float w0_1 = float(wb[0]), w1_1 = float(wb[1]), w2_1 = float(wb[2]), w3_1 = float(wb[3]);
            B* vp = Vs + j * VP32 + dv;
            float u = s_vhist[0 * 96 + vi], v = s_vhist[1 * 96 + vi], z = s_vhist[2 * 96 + vi];
            if (nt_live == 16) {
                #pragma unroll
                for (int r = 0; r < 16; r += 4) {
                    const float a0 = float(vp[(3 * (r + 0)) * VP32]);
                    const float a1 = float(vp[(3 * (r + 1)) * VP32]);
                    const float a2 = float(vp[(3 * (r + 2)) * VP32]);
                    const float a3 = float(vp[(3 * (r + 3)) * VP32]);
                    const float s0 = fmaf(a0, w3_1, fmaf(z,  w2_1, fmaf(v,  w1_1, u  * w0_1)));
                    const float s1 = fmaf(a1, w3_1, fmaf(a0, w2_1, fmaf(z,  w1_1, v  * w0_1)));
                    const float s2 = fmaf(a2, w3_1, fmaf(a1, w2_1, fmaf(a0, w1_1, z  * w0_1)));
                    const float s3 = fmaf(a3, w3_1, fmaf(a2, w2_1, fmaf(a1, w1_1, a0 * w0_1)));
                    vp[(3 * (r + 0)) * VP32] = __float2bfloat16_rn(fast_silu(s0));
                    vp[(3 * (r + 1)) * VP32] = __float2bfloat16_rn(fast_silu(s1));
                    vp[(3 * (r + 2)) * VP32] = __float2bfloat16_rn(fast_silu(s2));
                    vp[(3 * (r + 3)) * VP32] = __float2bfloat16_rn(fast_silu(s3));
                    u = a1; v = a2; z = a3;
                }
            } else {
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(vp[(3 * r) * VP32]);
                    const float s = fmaf(a, w3_1, fmaf(z, w2_1, fmaf(v, w1_1, u * w0_1)));
                    vp[(3 * r) * VP32] = __float2bfloat16_rn(fast_silu(s));
                    u = v; v = z; z = a;
                }
            }
            s_vhist[0 * 96 + vi] = u; s_vhist[1 * 96 + vi] = v; s_vhist[2 * 96 + vi] = z;
        }
        __syncthreads();
        if (do_prof) { t1 = clock64(); pc[3] += t1 - t0; t0 = t1; }

        // 5. Fast ldmatrix tri_inverse_48_ldm (w0..3) writing T directly into Th (ZERO post-copy!),
        //    in parallel with Rh[0..31] * s_bet (w4..6, w8..10) AND next-chunk cp.async (w12..15)!
        if (warp < 4) {
            tri_inverse_48_ldm(Tf, Th, U_sm, tid);
        } else if ((warp >= 4 && warp < 7) || (warp >= 8 && warp < 11)) {
            const int vh = (warp >= 8) ? 1 : 0;
            const int r0 = 16 * (vh ? (warp - 8) : (warp - 4));
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            const float b0 = s_bet[r0 + grp];
            const float b1 = s_bet[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP32 + vh * 16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP32 + vh * 16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    (f0.x - sc0 * kS[nt][0]) * b0, (f0.y - sc0 * kS[nt][1]) * b0,
                    (f1.x - sc1 * kS[nt][2]) * b1, (f1.y - sc1 * kS[nt][3]) * b1
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = vh * 16 + nt * 8 + ecol(e, q);
                    Rh[c * CP_BF + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();
        if (do_prof) { t1 = clock64(); pc[4] += t1 - t0; t0 = t1; }

        // 6. Th @ Rh -> U_sm + Udh directly (disjoint from Rh -> eliminates mid-Phase-6 __syncthreads()!).
        if (warp < 12) {
            const int vh = (warp >= 6) ? 1 : 0;
            const int w6 = vh ? (warp - 6) : warp;
            const int mg = w6 % 3, nh = w6 / 3;
            const int r0 = 16 * mg;
            float uc[4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda_m(th, Th, CP_BF, r0, ks * 16, lane);
                    ldb_m(h0, h1, Rh, CP_BF, vh * 16 + 8 * nh, ks * 16, lane);
                    mma(uc, th, h0, h1);
                }
            }
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = vh * 16 + 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                U_sm[c * CP_BF + i] = __float2bfloat16_rn(uval);
                Udh[c * CP_BF + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();
        if (do_prof) { t1 = clock64(); pc[5] += t1 - t0; t0 = t1; }

        // 7. y_out (w7 + w11) AND S update (all 16 warps) with ldmatrix.x4/.x2/.trans!
        if (warp == 7 || warp == 11) {
            const int vh = (warp == 11) ? 1 : 0;
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda_m(ph, P_sm, CP_BF, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb_m(h0, h1, U_sm, CP_BF, vh * 16 + nt * 8, ks * 16, lane);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = vb * DV32 + vh * 16 + nt * 8 + 2 * q;
                if (grp < nt_live) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        y_out + ((size_t)(tok0 + cs + grp) * H + h) * VD + col0) =
                        __floats2bfloat162_rn(o1[nt][0], o1[nt][1]);
                }
                if (grp + 8 < nt_live) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        y_out + ((size_t)(tok0 + cs + grp + 8) * H + h) * VD + col0) =
                        __floats2bfloat162_rn(o1[nt][2], o1[nt][3]);
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            lda_mt(ka, Ks, KP, ks * 16, 16 * lw, lane);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb_m(h0, h1, Udh, CP_BF, half * 16 + nt * 8, ks * 16, lane);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int v = half * 16 + 8 * nt + ecol(e, q);
                    const int k = 16 * lw + erow(e, grp);
                    Sh[v * KP + k] = __float2bfloat16_rn(S[nt][e]);
                }
            }
        }
        if (do_prof) { t1 = clock64(); pc[6] += t1 - t0; }
    }
    if (do_prof && prof_cyc) {
        for (int i = 0; i < 7; ++i) prof_cyc[i] = pc[i];
    }

    // Store final FP32 state S[32][128] and 3-tap conv histories.
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = half * 16 + 8 * nt + ecol(e, q);
            const int k = 16 * lw + erow(e, grp);
            Hstate[v * KD + k] = S[nt][e];
        }
    }
    if (half_t == 0 && vb == 0) {
        if (is_q) {
            const int ch = h * 128 + pair * 2;
            *reinterpret_cast<uint32_t*>(q_hist_g + 0 * 3072 + ch) = s_qkhist[0 * 256 + pair];
            *reinterpret_cast<uint32_t*>(q_hist_g + 1 * 3072 + ch) = s_qkhist[1 * 256 + pair];
            *reinterpret_cast<uint32_t*>(q_hist_g + 2 * 3072 + ch) = s_qkhist[2 * 256 + pair];
        } else {
            const int ch = h * 384 + (pair - 64) * 2;
            *reinterpret_cast<uint32_t*>(k_hist_g + 0 * 9216 + ch) = s_qkhist[0 * 256 + pair];
            *reinterpret_cast<uint32_t*>(k_hist_g + 1 * 9216 + ch) = s_qkhist[1 * 256 + pair];
            *reinterpret_cast<uint32_t*>(k_hist_g + 2 * 9216 + ch) = s_qkhist[2 * 256 + pair];
        }
    }
    if (tid >= 384 && tid < 480) {
        const int vi = tid - 384;
        const int j = vi >> 5, dv = vi & 31;
        const int ch = (h * 3 + j) * 64 + vb * DV32 + dv;
        v_hist_g[0 * 4608 + ch] = __float2bfloat16_rn(s_vhist[0 * 96 + vi]);
        v_hist_g[1 * 4608 + ch] = __float2bfloat16_rn(s_vhist[1 * 96 + vi]);
        v_hist_g[2 * 4608 + ch] = __float2bfloat16_rn(s_vhist[2 * 96 + vi]);
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_gdp_chunk_tc_dv32_w16(
    const B* __restrict__ q_in, const B* __restrict__ k_in, const B* __restrict__ v_in,
    const B* __restrict__ q_w, const B* __restrict__ k_w, const B* __restrict__ v_w,
    const B* __restrict__ beta_in, const B* __restrict__ decay_in,
    const B* __restrict__ alog, const B* __restrict__ bias,
    float* __restrict__ state_base, float* __restrict__ saved_base,
    B* __restrict__ y_out, const int* __restrict__ segs, int rows
) {
    nano_gdp_dv32_w16_impl<false, 0, false>(
        q_in, k_in, v_in, q_w, k_w, v_w, beta_in, decay_in, alog, bias,
        state_base, saved_base, y_out, segs, rows, nullptr);
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_gdp_chunk_tc_dv32_w16_strided(
    const B* __restrict__ q_in, const B* __restrict__ k_in, const B* __restrict__ v_in,
    const B* __restrict__ q_w, const B* __restrict__ k_w, const B* __restrict__ v_w,
    const B* __restrict__ beta_in, const B* __restrict__ decay_in,
    const B* __restrict__ alog, const B* __restrict__ bias,
    float* __restrict__ state_base, float* __restrict__ saved_base,
    B* __restrict__ y_out, const int* __restrict__ segs, int rows,
    float q_scale, float k_scale, float bd_scale
) {
    nano_gdp_dv32_w16_impl<false, 0, true>(
        q_in, k_in, v_in, q_w, k_w, v_w, beta_in, decay_in, alog, bias,
        state_base, saved_base, y_out, segs, rows, nullptr, q_scale, k_scale, bd_scale);
}

// 2-CTA/SM (96 CTAs, DV=16, 256 threads) fast fused Conv1d + SiLU + single-BF16-Sh WY TC GDP.
// Combines 2-CTA/SM cp.async latency hiding (37 KB SMEM <= 48 KB) with 2x fewer K@S/Q@S MMAs
// (single Sh, FP32 state S in regs) and register-resident float conv histories + fast __expf SiLU.
// Grid: (4, 24, batch), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_gdp_chunk_tc_fast(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ q_w,
    const B* __restrict__ k_w,
    const B* __restrict__ v_w,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    float* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    constexpr int STATE_BYTES = 24 * 64 * 128 * 4;
    constexpr int F_SH = OFF_V + CH * VP16 * 2;
    constexpr int F_T  = F_SH + DV * KP * 2;    // single Sh [16][136] = 4,352 B (overlays Rh+Udh = 3,328 B)
    constexpr int F_P  = F_T  + CH * CP * 4;
    constexpr int F_SC = F_P  + TK * CP * 2;
    constexpr int F_SMEM = F_SC + 1280;         // 36,992 B -> easy 2 CTAs/SM!
    static_assert(F_SMEM <= 49152 && 2 * DV * CP * 2 <= DV * KP * 2, "fast dv16 fits SMEM");

    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV) * KD;
    B* q_hist_g = reinterpret_cast<B*>(reinterpret_cast<unsigned char*>(state_ptr) + STATE_BYTES);
    B* k_hist_g = q_hist_g + 3 * 3072;
    B* v_hist_g = k_hist_g + 3 * 9216;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    __shared__ __align__(16) char smem[F_SMEM];
    B* Ks = reinterpret_cast<B*>(smem + OFF_K);
    B* Qs = reinterpret_cast<B*>(smem + OFF_Q);
    B* Vs = reinterpret_cast<B*>(smem + OFF_V);
    B* Sh = reinterpret_cast<B*>(smem + F_SH);
    B* Rh = reinterpret_cast<B*>(smem + F_SH);
    B* Udh = Rh + DV * CP;
    float* Tf = reinterpret_cast<float*>(smem + F_T);
    B* Th = reinterpret_cast<B*>(smem + F_T);
    B* P_sm = reinterpret_cast<B*>(smem + F_P);
    float* s_gc = reinterpret_cast<float*>(smem + F_SC);
    float* s_egc = s_gc + CH;
    float* s_dec = s_egc + CH;
    float* s_bet = s_dec + CH;
    float* s_invk = s_bet + CH;
    float* s_gct = s_invk + CH;
    float* s_egct = s_gct + TK;
    float* s_logg = s_egct + TK;
    float* s_invq = s_logg + TK;

    float hu[3], hv[3], hz[3];
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            const int ch = h * 128 + ci;
            hu[sl] = float(q_hist_g[0 * 3072 + ch]);
            hv[sl] = float(q_hist_g[1 * 3072 + ch]);
            hz[sl] = float(q_hist_g[2 * 3072 + ch]);
        } else if (ci < 512) {
            const int ch = h * 384 + (ci - 128);
            hu[sl] = float(k_hist_g[0 * 9216 + ch]);
            hv[sl] = float(k_hist_g[1 * 9216 + ch]);
            hz[sl] = float(k_hist_g[2 * 9216 + ch]);
        } else if (ci < 560) {
            const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            hu[sl] = float(v_hist_g[0 * 4608 + ch]);
            hv[sl] = float(v_hist_g[1 * 4608 + ch]);
            hz[sl] = float(v_hist_g[2 * 4608 + ch]);
        }
    }

    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = 8 * nt + ecol(e, q), k = 16 * warp + erow(e, grp);
            const float sv = Hstate[v * KD + k];
            S[nt][e] = sv;
            Sh[v * KP + k] = __float2bfloat16_rn(sv);
        }
    }

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;

        #pragma unroll
        for (int idx = tid; idx < CH * 16; idx += 256) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Ks + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < nt_live;
            cp16(Qs + r * KP + c8, q_in + (size_t)((tok0 + cs + (valid ? r : 0)) * H + h) * KD + c8, valid);
        }
        if (tid < CH * 2) {
            const int i = tid >> 1, c8 = (tid & 1) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vs + i * VP16 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        if (tid < TK) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float dt = float(decay_in[(size_t)(tok0 + cs + tid) * H + h]) + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        }
        if (tid < CH) {
            float bv = 0.f;
            if (tid < ce) {
                const int t_idx = tok0 + cs + tid / 3;
                bv = __fdividef(1.f, 1.f + __expf(-float(beta_in[(size_t)(t_idx * H + h) * 3 + (tid % 3)])));
            }
            s_bet[tid] = bv;
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();

        #pragma unroll
        for (int sl = 0; sl < 3; ++sl) {
            const int ci = tid + sl * 256;
            if (ci >= 560) break;
            float u = hu[sl], v = hv[sl], z = hz[sl];
            if (ci < 128) {
                const int d = ci, ch = h * 128 + d;
                const uint2 wv = *reinterpret_cast<const uint2*>(q_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(Qs[r * KP + d]);
                    const float s = fmaf(a, w3, fmaf(z, w2, fmaf(v, w1, u * w0)));
                    Qs[r * KP + d] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                    u = v; v = z; z = a;
                }
            } else if (ci < 512) {
                const int kc = ci - 128, j = kc >> 7, d = kc & 127, ch = h * 384 + kc;
                const uint2 wv = *reinterpret_cast<const uint2*>(k_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(Ks[(3 * r + j) * KP + d]);
                    const float s = fmaf(a, w3, fmaf(z, w2, fmaf(v, w1, u * w0)));
                    Ks[(3 * r + j) * KP + d] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                    u = v; v = z; z = a;
                }
            } else {
                const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
                const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
                const uint2 wv = *reinterpret_cast<const uint2*>(v_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(Vs[(3 * r + j) * VP16 + dv]);
                    const float s = fmaf(a, w3, fmaf(z, w2, fmaf(v, w1, u * w0)));
                    Vs[(3 * r + j) * VP16 + dv] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                    u = v; v = z; z = a;
                }
            }
            hu[sl] = u; hv[sl] = v; hz[sl] = z;
        }
        __syncthreads();

        if (tid == 0) {
            float acc = 0.f;
            #pragma unroll
            for (int t = 0; t < TK; ++t) {
                acc += s_logg[t];
                s_gct[t] = (t < nt_live) ? acc : 0.f;
                s_egct[t] = (t < nt_live) ? expf(acc) : 0.f;
            }
            const float gl = s_gct[nt_live - 1];
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const int t = i / 3;
                const float g = (i < ce) ? s_gct[t] : 0.f;
                s_gc[i] = g;
                s_egc[i] = (i < ce) ? s_egct[t] : 0.f;
                s_dec[i] = (i < ce) ? expf(gl - g) : 0.f;
            }
        }
        {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        float kS[2][4] = {};
        float o1[2][4] = {};
        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], qa, h0, h1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else {
            const int r0 = 16 * (warp - 4);
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1;
                        ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                        mma(kS[nt], ka, h0, h1);
                    }
                }
            }
        }
        __syncthreads();

        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if (warp < 7) {
            const int r0 = 16 * (warp - 4);
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = nt * 8 + ecol(e, q);
                    Rh[c * CP + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        float uc[4] = {};
        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda(th, Th, CP, 16 * mg, ks * 16, grp, q);
                    ldb(h0, h1, Rh, CP, 8 * nh, ks * 16, grp, q);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP + i] = __float2bfloat16_rn(uval);
                Udh[c * CP + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda(ph, P_sm, CP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Rh, CP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = o1[nt][e];
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        const int k0 = 16 * warp + grp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kr = k0 + (f & 1) * 8;
                const int i = ks * 16 + 2 * q + (f >> 1) * 8;
                ka[f] = pack2(Ks[i * KP + kr], Ks[(i + 1) * KP + kr]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb(h0, h1, Udh, CP, nt * 8, ks * 16, grp, q);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int v = 8 * nt + ecol(e, q), k = 16 * warp + erow(e, grp);
                    Sh[v * KP + k] = __float2bfloat16_rn(S[nt][e]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))] = S[nt][e];
        }
    }
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            if (vb == 0) {
                const int ch = h * 128 + ci;
                q_hist_g[0 * 3072 + ch] = __float2bfloat16_rn(hu[sl]);
                q_hist_g[1 * 3072 + ch] = __float2bfloat16_rn(hv[sl]);
                q_hist_g[2 * 3072 + ch] = __float2bfloat16_rn(hz[sl]);
            }
        } else if (ci < 512) {
            if (vb == 0) {
                const int ch = h * 384 + (ci - 128);
                k_hist_g[0 * 9216 + ch] = __float2bfloat16_rn(hu[sl]);
                k_hist_g[1 * 9216 + ch] = __float2bfloat16_rn(hv[sl]);
                k_hist_g[2 * 9216 + ch] = __float2bfloat16_rn(hz[sl]);
            }
        } else if (ci < 560) {
            const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            v_hist_g[0 * 4608 + ch] = __float2bfloat16_rn(hu[sl]);
            v_hist_g[1 * 4608 + ch] = __float2bfloat16_rn(hv[sl]);
            v_hist_g[2 * 4608 + ch] = __float2bfloat16_rn(hz[sl]);
        }
    }
}
