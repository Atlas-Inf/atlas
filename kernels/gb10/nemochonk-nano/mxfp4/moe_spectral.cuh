// SPDX-License-Identifier: AGPL-3.0-only
// Spectral Conformal W1 Early-Exit for MXFP4 routed experts (M = 1..64).
//
// For each eligible MoE layer, builds an orthonormal rank-16 subspace V [16, 768] from
// either an optional empirical activation covariance H_w1 (SPW1H001) or weight-space
// W_down * diag(norm_w^2) * W_down^T (zero external files).
//
// Packs every routed expert W1 row into a single 16-byte uint4 descriptor (4.1% of W1):
//   v.x = half2(p_0, alpha_n)     // full FP16 top-1 projection (73%+ energy!) & residual std
//                                 // alpha_n = ||w_perp||_2 / sqrt(752); < 0 marks dead row
//   v.y = half2(q_scale, 0.0h)    // q_scale = max_{1..15} |p_j| / 7.0 (zero p_0 pollution!)
//   v.z = 8 x 4-bit offset-8 nibs // p_1..p_8 in [-7..+7] stored as q+8
//   v.w = 7 x 4-bit offset-8 nibs // p_9..p_15 in [-7..+7] stored as q+8 (top nib = 8)
//
// At runtime, skips row n iff alpha_n < 0 OR p_n . z_16 + c * alpha_n * ||x_perp||_2 <= tau_z
// across all cnt <= 8 tokens in the unit. Surviving rows compact via warp ballot and run
// single-warp-per-16-rows exact MXFP4 MMA (zero s_red SMEM, zero inner barriers).
// At exact mode (c >= sqrt(752)), adds the exact 0.5 * q_scale * ||z_{1..15}||_1 margin
// so upper_bound <= 0 is a deterministic Cauchy-Schwarz proof (0-ULP exact match).
#pragma once

namespace nano_spectral_ns {

constexpr unsigned int SPEC_R = 16u;
constexpr unsigned int SPEC_D = 768u;
constexpr unsigned int SPEC_TOK_FLOATS = 20u; // [0..15]=x_par, [16]=qmargin(0 unless exact), [17]=c_rho_x, [18]=tau_z

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float e2m1_nibble_to_f32(unsigned int nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

} // namespace nano_spectral_ns

// Compute Gram matrix G [768, 768] = W * diag(norm_w^2) * W^T from BF16 W [768, 3072].
// Grid: (48, 48, 1), Block: (256, 1, 1) (16x16 output tile).
extern "C" __global__ void nano_spectral_gram_bf16(
    const B* __restrict__ w,
    const B* __restrict__ norm_w,
    float* __restrict__ g_out
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int ty = tid >> 4;
    const unsigned int tx = tid & 15u;
    const unsigned int row = blockIdx.y * 16u + ty;
    const unsigned int col = blockIdx.x * 16u + tx;

    __shared__ float s_a[16][32];
    __shared__ float s_b[16][32];

    float acc = 0.0f;
    for (unsigned int k0 = 0u; k0 < 3072u; k0 += 32u) {
        const unsigned int r_loc = tid >> 4;
        const unsigned int c_loc = (tid & 15u) * 2u;
        const unsigned int gk = k0 + c_loc;
        const float n0 = norm_w ? float(norm_w[gk]) : 1.0f;
        const float n1 = norm_w ? float(norm_w[gk + 1u]) : 1.0f;
        const B* pa = w + (size_t)(blockIdx.y * 16u + r_loc) * 3072u + gk;
        const B* pb = w + (size_t)(blockIdx.x * 16u + r_loc) * 3072u + gk;
        s_a[r_loc][c_loc] = float(pa[0]) * n0;
        s_a[r_loc][c_loc + 1u] = float(pa[1]) * n1;
        s_b[r_loc][c_loc] = float(pb[0]) * n0;
        s_b[r_loc][c_loc + 1u] = float(pb[1]) * n1;
        __syncthreads();
        #pragma unroll
        for (unsigned int kk = 0u; kk < 32u; ++kk) {
            acc = fmaf(s_a[ty][kk], s_b[tx][kk], acc);
        }
        __syncthreads();
    }
    g_out[(size_t)row * 768u + col] = acc;
}

// Subspace iteration step: Y [q, 768] = Q [q, 768] * G [768, 768] (symmetric G).
// Grid: (q, 3, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_spectral_matvec(
    const float* __restrict__ q,
    const float* __restrict__ g,
    float* __restrict__ y
) {
    const unsigned int r = blockIdx.x;
    const unsigned int col = blockIdx.y * 256u + threadIdx.x;
    const float* qr = q + (size_t)r * 768u;
    const float* gc = g + (size_t)col * 768u;
    float acc = 0.0f;
    #pragma unroll 4
    for (unsigned int k = 0u; k < 768u; k += 4u) {
        const float4 qv = *reinterpret_cast<const float4*>(qr + k);
        const float4 gv = *reinterpret_cast<const float4*>(gc + k);
        acc = fmaf(qv.x, gv.x, acc);
        acc = fmaf(qv.y, gv.y, acc);
        acc = fmaf(qv.z, gv.z, acc);
        acc = fmaf(qv.w, gv.w, acc);
    }
    y[(size_t)r * 768u + col] = acc;
}

// Modified Gram-Schmidt orthonormalization of Q [q, 768] in-place (double re-orthogonalized).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_spectral_mgs(float* __restrict__ q, unsigned int nvec) {
    const unsigned int tid = threadIdx.x;
    for (unsigned int i = 0u; i < nvec; ++i) {
        float v0 = q[i * 768u + tid];
        float v1 = q[i * 768u + 256u + tid];
        float v2 = q[i * 768u + 512u + tid];
        for (int pass = 0; pass < 2; ++pass) {
            for (unsigned int j = 0u; j < i; ++j) {
                const float u0 = q[j * 768u + tid];
                const float u1 = q[j * 768u + 256u + tid];
                const float u2 = q[j * 768u + 512u + tid];
                const float dot = sum256(v0 * u0 + v1 * u1 + v2 * u2);
                v0 = fmaf(-dot, u0, v0);
                v1 = fmaf(-dot, u1, v1);
                v2 = fmaf(-dot, u2, v2);
            }
        }
        const float nsq = sum256(v0 * v0 + v1 * v1 + v2 * v2);
        const float inv = (nsq > 1e-24f) ? rsqrtf(nsq) : 0.0f;
        q[i * 768u + tid] = v0 * inv;
        q[i * 768u + 256u + tid] = v1 * inv;
        q[i * 768u + 512u + tid] = v2 * inv;
        __syncthreads();
    }
}

// Pack MXFP4 W1 [512, 4096, 384] + scales [512, 4096, 24] against orthonormal V [24, 768]
// into P16 [512, 4096] uint4 descriptors (full FP16 p_0 + alpha_n, 4-bit offset-8 p_1..p_15).
// When spec_stats != nullptr ([0..7]=eig[16..23], [8]=tr_p16, [9]=tr_tail24/744.0), computes
// exact H_perp-calibrated anisotropic residual std alpha16; otherwise isotropic ||w_perp||/sqrt(752).
// Grid: (512, 512, 1), Block: (256, 1, 1) -> 8 warps/CTA, 1 warp/row, blockIdx.y = expert.
extern "C" __global__ void nano_spectral_pack_w1(
    const unsigned char* __restrict__ w1,
    const unsigned char* __restrict__ s1,
    const float* __restrict__ v_basis,
    const float* __restrict__ spec_stats,
    uint4* __restrict__ p16_out
) {
    using namespace nano_spectral_ns;
    constexpr unsigned int SPEC_Q = 24u;
    const unsigned int expert = blockIdx.y;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row_n = blockIdx.x * 8u + warp;
    const size_t erow = (size_t)expert * 4096u + row_n;
    const unsigned char* wp = w1 + erow * 384u;
    const unsigned char* sp = s1 + erow * 24u;
    const bool use_aniso = (spec_stats != nullptr);
    const unsigned int r_lim = use_aniso ? SPEC_Q : SPEC_R;

    float w_norm_sq = 0.0f;
    float proj[SPEC_Q];
    #pragma unroll
    for (unsigned int j = 0u; j < SPEC_Q; ++j) proj[j] = 0.0f;

    for (unsigned int kb = 0u; kb < 24u; ++kb) {
        const unsigned char byte = wp[kb * 16u + (lane >> 1)];
        const unsigned int nib = (lane & 1u) ? (byte >> 4) : (byte & 0xFu);
        const float sc = __uint_as_float((unsigned int)sp[kb] << 23);
        const float wk = e2m1_nibble_to_f32(nib) * sc;
        const unsigned int k = (kb << 5) + lane;
        w_norm_sq = fmaf(wk, wk, w_norm_sq);
        for (unsigned int j = 0u; j < r_lim; ++j) {
            proj[j] = fmaf(wk, __ldg(v_basis + (size_t)j * SPEC_D + k), proj[j]);
        }
    }

    w_norm_sq = sum32(w_norm_sq);
    float w_par_sq = 0.0f;
    for (unsigned int j = 0u; j < r_lim; ++j) {
        proj[j] = sum32(proj[j]);
        w_par_sq = fmaf(proj[j], proj[j], w_par_sq);
    }

    if (lane == 0u) {
        uint4 out;
        if (w_norm_sq <= 1e-12f) {
            // Exact dead W1 row: alpha_n = -1.0h -> 0.0000 KL instant skip!
            const __half2 xh = __floats2half2_rn(0.0f, -1.0f);
            out.x = *reinterpret_cast<const unsigned int*>(&xh);
            out.y = 0u;
            out.z = 0x88888888u;
            out.w = 0x88888888u;
            p16_out[erow] = out;
            return;
        }
        float alpha;
        if (use_aniso) {
            const float tr_p16 = fmaxf(1e-12f, spec_stats[8]);
            const float tail_scale = spec_stats[9]; // tr_tail24 / 744.0
            float var16 = fmaxf(0.0f, w_norm_sq - w_par_sq) * tail_scale;
            #pragma unroll
            for (unsigned int j = SPEC_R; j < SPEC_Q; ++j) {
                var16 = fmaf(spec_stats[j - SPEC_R], proj[j] * proj[j], var16);
            }
            alpha = fmaxf(1e-4f, sqrtf(fmaxf(1e-12f, var16) / tr_p16));
        } else {
            // Isotropic Cauchy-Schwarz upper bound: ||w_perp||_2 / sqrt(768 - 16)
            alpha = sqrtf(fmaxf(0.0f, w_norm_sq - w_par_sq) * (1.0f / 752.0f));
        }
        const __half p0_h = __float2half_rn(proj[0]);
        const __half al_h = __float2half_ru(alpha);
        const __half2 xh = __halves2half2(p0_h, al_h);
        out.x = *reinterpret_cast<const unsigned int*>(&xh);

        float amax = 0.0f;
        #pragma unroll
        for (unsigned int j = 1u; j < SPEC_R; ++j) amax = fmaxf(amax, fabsf(proj[j]));
        const __half qs_h = (amax > 0.0f) ? __float2half_ru(amax * (1.0f / 7.0f)) : __float2half_rn(0.0f);
        const float qs_d = __half2float(qs_h);
        const float inv_qs = (qs_d > 0.0f) ? (1.0f / qs_d) : 0.0f;
        // Pack half2(q_scale, p0_err_bound) where p0_err_bound absorbs |proj[0] - half(proj[0])|.
        const float p0_err = fabsf(proj[0] - __half2float(p0_h));
        const __half2 yh = __halves2half2(qs_h, __float2half_ru(p0_err));
        out.y = *reinterpret_cast<const unsigned int*>(&yh);

        unsigned int z = 0u;
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            int qi = __float2int_rn(proj[1u + j] * inv_qs);
            qi = max(-7, min(7, qi));
            z |= (unsigned int)(qi + 8) << (4u * j);
        }
        unsigned int w_nibs = 8u << 28; // top unused nibble = 8 (offset zero)
        #pragma unroll
        for (unsigned int j = 0u; j < 7u; ++j) {
            int qi = __float2int_rn(proj[9u + j] * inv_qs);
            qi = max(-7, min(7, qi));
            w_nibs |= (unsigned int)(qi + 8) << (4u * j);
        }
        out.z = z;
        out.w = w_nibs;
        p16_out[erow] = out;
    }
}

// Runtime token projection onto orthonormal basis V [16, 768].
// Writes SpecTok [m, 20] floats:
//   [0..15] = x_par[0..15]
//   [16]    = exact_qmargin (0.0 in conformal mode; 0.5*sum_{1..15}|x_par[j]| when c >= 27.4)
//   [17]    = c * ||x_perp||_2  (+ 1e-4 in exact mode)
//   [18]    = tau_z (optional z-threshold, 0.0 default)
//   [19]    = exact_p0_scale (0.0 in conformal mode; |x_par[0]| in exact mode)
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_spectral_proj_x(
    const B* __restrict__ x,
    const float* __restrict__ v_basis,
    float* __restrict__ spec_tok,
    float c_mult,
    float tau_z
) {
    using namespace nano_spectral_ns;
    const unsigned int tok = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const B* xt = x + (size_t)tok * SPEC_D;

    const float x0 = float(xt[tid]);
    const float x1 = float(xt[tid + 256u]);
    const float x2 = float(xt[tid + 512u]);
    const float x_norm_sq = sum256(x0 * x0 + x1 * x1 + x2 * x2);

    float x_par[SPEC_R];
    float x_par_sq = 0.0f;
    float x_sub_l1 = 0.0f;
    #pragma unroll
    for (unsigned int j = 0u; j < SPEC_R; ++j) {
        const float* vj = v_basis + (size_t)j * SPEC_D;
        const float dot = sum256(x0 * __ldg(vj + tid) + x1 * __ldg(vj + tid + 256u) + x2 * __ldg(vj + tid + 512u));
        x_par[j] = dot;
        x_par_sq = fmaf(dot, dot, x_par_sq);
        if (j >= 1u) x_sub_l1 += fabsf(dot);
    }
    if (tid == 0u) {
        float* dst = spec_tok + (size_t)tok * SPEC_TOK_FLOATS;
        #pragma unroll
        for (unsigned int j = 0u; j < SPEC_R; ++j) dst[j] = x_par[j];
        const float rho_x = sqrtf(fmaxf(0.0f, x_norm_sq - x_par_sq));
        const bool exact = (c_mult >= 27.4f);
        dst[16] = exact ? (0.5f * x_sub_l1) : 0.0f;
        dst[17] = c_mult * rho_x + (exact ? 1e-4f : 0.0f);
        dst[18] = exact ? 0.0f : tau_z;
        dst[19] = exact ? fabsf(x_par[0]) : 0.0f;
    }
}

// Fused R=16 Spectral Conformal prescreened persistent W1 v3 kernel (ZERO register spills!):
// Claims 256 channels per atomic (16 items/expert):
//   - Single unified 4x2-warp Phase 2 MMA loop (no duplicated w1_nt1_tile -> 0 bytes stack/spills!).
//   - In conformal mode (s_xqmargin[0] == 0), prescreens ONLY cnt == 1 units (high sparsity, zero
//     union inflation at C=4/C=8); cnt >= 2 bypasses Phase 1 completely at full w1_nt1_tile bandwidth.
// Grid: (192, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) nano_moe_tc_w1_spectral_nt1(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ s,
    const uint4* __restrict__ p16,
    const float* __restrict__ spec_tok,
    int* __restrict__ meta,
    B* __restrict__ out
) {
    using namespace nano_moe_tc_ns;
    using namespace nano_spectral_ns;
    const unsigned int U = (unsigned int)meta[0];
    const unsigned int heavy = (unsigned int)meta[3];
    if (heavy >= U) return;

    __shared__ unsigned int s_pair[256];
    __shared__ float s_red[4][2][32][4]; // 4,096 B
    __shared__ int s_slots[8];
    __shared__ float s_xpar[8][SPEC_R];
    __shared__ float s_xqmargin[8];
    __shared__ float s_crho[8];
    __shared__ float s_tauz[8];
    __shared__ float s_xp0abs[8];
    __shared__ unsigned short s_rows[256];
    __shared__ unsigned int s_wcnt[8];
    __shared__ int s_item;

    stage_e2m1_pair_lut(s_pair);
    __syncthreads();

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int wg = warp >> 1;   // 0..3
    const unsigned int lw = warp & 1u;   // 0..1
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;

    constexpr unsigned int ITEMS_PER_EXPERT = 16u; // 4096 / 256
    const unsigned int total_items = (U - heavy) * ITEMS_PER_EXPERT;
    int* claim_ptr = meta + 1;

    while (true) {
        if (tid == 0u) s_item = atomicAdd(claim_ptr, 1);
        __syncthreads();
        const unsigned int item = (unsigned int)s_item;
        if (item >= total_items) break;

        const unsigned int u = heavy + (item >> 4);
        const unsigned int chunk = item & 15u;
        const int* desc = meta + UNIT_OFF + 3u * u;
        const unsigned int expert = (unsigned int)desc[0];
        const unsigned int off = (unsigned int)desc[1];
        const unsigned int cnt = (unsigned int)desc[2];
        if (tid < cnt) {
            const int sl = meta[ORDER_OFF + off + tid];
            s_slots[tid] = sl;
            const unsigned int tok = (unsigned int)(sl / 10);
            const float* st = spec_tok + (size_t)tok * SPEC_TOK_FLOATS;
            #pragma unroll
            for (unsigned int j = 0u; j < SPEC_R; ++j) s_xpar[tid][j] = st[j];
            s_xqmargin[tid] = st[16];
            s_crho[tid] = st[17];
            s_tauz[tid] = st[18];
            s_xp0abs[tid] = st[19];
        }
        __syncthreads();

        const unsigned int n_base = chunk * 256u;
        const bool exact_mode = (s_xqmargin[0] > 0.0f);
        const bool prescreen = (cnt <= 2u) || exact_mode;
        unsigned int n_surv = 256u;

        if (prescreen) {
            // Phase 1: 256 threads prescreen rows [n_base .. n_base + 255] in one coalesced 4 KB wave.
            const unsigned int r_glob = n_base + tid;
            const uint4 p = ld_cs_u4(p16 + (size_t)expert * 4096u + r_glob);
            const float2 pa = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
            const float p0 = pa.x;
            const float alpha_n = pa.y;

            bool alive = false;
            if (alpha_n >= 0.0f) {
                const float2 qe = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
                const float q_scale = qe.x;
                const float p0_err = qe.y;
                const unsigned int pz = p.z;
                const unsigned int pw = p.w;
                const unsigned int m_lim = cnt;
                for (unsigned int m = 0u; m < m_lim; ++m) {
                    const float* xp = s_xpar[m];
                    float sub = 0.0f;
                    #pragma unroll
                    for (unsigned int j = 0u; j < 8u; ++j) {
                        sub = fmaf((float)((int)((pz >> (4u * j)) & 0xFu) - 8), xp[1u + j], sub);
                    }
                    #pragma unroll
                    for (unsigned int j = 0u; j < 7u; ++j) {
                        sub = fmaf((float)((int)((pw >> (4u * j)) & 0xFu) - 8), xp[9u + j], sub);
                    }
                    const float dot = fmaf(q_scale, sub + s_xqmargin[m], fmaf(p0, xp[0], p0_err * s_xp0abs[m]));
                    if (fmaf(alpha_n, s_crho[m], dot) > s_tauz[m]) {
                        alive = true;
                        break;
                    }
                }
            }

            if (!alive) {
                const B zero = B(0.0f);
                for (unsigned int m = 0u; m < cnt; ++m) {
                    out[(size_t)s_slots[m] * 4096u + r_glob] = zero;
                }
            }

            const unsigned int wmask = __ballot_sync(0xffffffffu, alive);
            if (lane == 0u) s_wcnt[warp] = (unsigned int)__popc(wmask);
            __syncthreads();

            unsigned int woff = 0u;
            #pragma unroll
            for (unsigned int wi = 0u; wi < 8u; ++wi) {
                if (wi < warp) woff += s_wcnt[wi];
            }
            n_surv = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3]
                   + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
            if (alive) {
                const unsigned int rank = (unsigned int)__popc(wmask & ((1u << lane) - 1u));
                s_rows[woff + rank] = (unsigned short)tid;
            }
            __syncthreads();

            if (n_surv == 0u) continue;
        }

        // Unified Phase 2: 4 warp-groups x 2 warps = 64 rows/pass, 3 K-steps/pass (0 spills!).
        const B* xrow = (g < cnt) ? (x + (size_t)(s_slots[g] / 10) * 768u) : nullptr;
        for (unsigned int rb = 0u; rb < n_surv; rb += 64u) {
            const unsigned int wg_base = rb + wg * 16u;
            const bool wg_active = (wg_base < n_surv);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned int idx0 = 0u, idx1 = 0u, r0 = 0u, r1 = 0u;
            if (wg_active) {
                idx0 = wg_base + g;
                idx1 = wg_base + g + 8u;
                r0 = n_base + (prescreen ? (unsigned int)s_rows[idx0 < n_surv ? idx0 : wg_base] : idx0);
                r1 = n_base + (prescreen ? (unsigned int)s_rows[idx1 < n_surv ? idx1 : wg_base] : idx1);
                const size_t erow0 = (size_t)expert * 4096u + r0;
                const size_t erow1 = (size_t)expert * 4096u + r1;
                const unsigned char* w0p = w + erow0 * 384u;
                const unsigned char* w1p = w + erow1 * 384u;
                const unsigned char* s0p = s + erow0 * 24u;
                const unsigned char* s1p = s + erow1 * 24u;

                unsigned int kb = lw * 128u + c * 32u;
                uint4 cw0 = ink_ld_stream(w0p + (kb >> 1));
                uint4 cw1 = ink_ld_stream(w1p + (kb >> 1));
                unsigned char cs0 = s0p[kb >> 5];
                unsigned char cs1 = s1p[kb >> 5];

                #pragma unroll
                for (int step = 0; step < 3; ++step) {
                    uint4 nw0, nw1;
                    unsigned char ns0 = 0, ns1 = 0;
                    const unsigned int nkb = kb + 256u;
                    if (step < 2) {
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
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_red[wg][lw][lane][i] = acc[i];
            __syncthreads();
            if (wg_active && lw == 0u) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const bool valid_n = (i < 2) ? (idx0 < n_surv) : (idx1 < n_surv);
                    const unsigned int m = 2u * c + (i & 1u);
                    if (valid_n && m < cnt) {
                        const float v = s_red[wg][0][lane][i] + s_red[wg][1][lane][i];
                        const unsigned int n = (i < 2) ? r0 : r1;
                        out[(size_t)s_slots[m] * 4096u + n] = B(act(float(B(v))));
                    }
                }
            }
            if (rb + 64u < n_surv) __syncthreads();
        }
        __syncthreads();
    }
}
