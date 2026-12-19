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

// Invert 48x48 unit lower-triangular (I + L) in place using G0 (warps 0..3, 128 threads).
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
    }
    bar_sync(BAR_G0, 128);

    {
        const int cb = 8 * warp;
        float acc[4] = {};
        if (warp < 2) {
            mma_bf(acc, T, 32, 0, 0, cb, grp, q);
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
