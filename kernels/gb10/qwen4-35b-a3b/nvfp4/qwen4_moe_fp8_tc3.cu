// SPDX-License-Identifier: AGPL-3.0-only
// Ported from Enntity/atlas cdf3820e4 (AGPL-3.0-only).
//
// Persistent tensor-core MoE v3 for official block-128 FP8 routed experts on
// GB10 (`qwen4-35b-a3b`, H=2048, I=512, separate BF16/MXFP8 shared expert):
// mirrors `qwen4exp_moe_c8_tc3.cu` (same `qwen4_moe_c8_tc3_plan128` plan,
// 1..128 rows, one persistent launch fusing gate/up + SiLU and down with
// register double-buffered weight prefetch across work items), reading native
// `[N, K]` FP8 E4M3 weights and `[N/128, K/128]` FP32 block scales directly
// with zero weight requantization and zero activation quantization (exact
// BF16 activations on m16n8k16 BF16 tensor cores, FP32 block-128 scale fold).

#include "../../qwen3.8-flash-next/nvfp4/qwen4exp_moe_c8.cuh"
#include "../../qwen3.8-flash-next/nvfp4/qwen4exp_moe_tc.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

#define FP8_TC3_RMAX 64u
#define FP8_TC3_WS_DONE (C8_WS_ROWS + C8_SLOTS_MAX)
#define FP8_TC3_UMAX 529u
#define FP8_TC3_SB (C8_H / 512u)  // 4 super-blocks of 128 K-elements per K-quarter (H=2048)
#define FP8_TC3_G (C8_I / 8u)     // 64 G items per unit (I=512)
#define FP8_TC3_D (C8_H / 64u)    // 32 D items per unit (H=2048)
static_assert(C8_H == 4u * C8_I && (C8_I % 128u) == 0u, "C8_H = 4 * C8_I, block-128 aligned");

// Two FP8 E4M3 values (low byte first) -> packed BF16x2 (exact: every finite
// E4M3 value is representable in BF16 with zero rounding error).
__device__ __forceinline__ unsigned fp8_tc3_widen(unsigned short two) {
    const __half2_raw h =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    return tc_bf16x2(f.x, f.y);
}

// One warp's weights for one work item: FP8_TC3_SB (=4) block-128 super-blocks.
// Lane t in [0..3] holds 32 contiguous FP8 bytes per super-block as two
// coalesced 16-byte loads: [16*t .. 16*t+15] and [64 + 16*t .. 64 + 16*t+15].
// All 8 rows g in [0..7] of an n8 tile fall inside the same 128-row N-block,
// so each super-block has one uniform FP32 block scale stored per-warp in smem
// (keeps Tc3Fp8Frag double-buffered at 0 register spill under 2 CTAs/SM).
struct Tc3Fp8Frag {
    uint4 w0[FP8_TC3_SB];
    uint4 w1[FP8_TC3_SB];
};

struct Tc3Fp8Smem {
    unsigned unit[FP8_TC3_UMAX][3];
    unsigned rows[C8_SLOTS_MAX];
    float part[4][2][16][8];
    unsigned short gu[2][16][8];
    float sc[2][8][FP8_TC3_SB];
    unsigned item[2];
};

__device__ __forceinline__ void tc3_fp8_load(
    Tc3Fp8Frag& f, float* sm_sc, const unsigned char* b, const float* s, unsigned t, unsigned lane
) {
#pragma unroll
    for (unsigned sb = 0; sb < FP8_TC3_SB; sb++) {
        f.w0[sb] = __ldcs(reinterpret_cast<const uint4*>(b + 128u * sb + 16u * t));
        f.w1[sb] = __ldcs(reinterpret_cast<const uint4*>(b + 128u * sb + 64u + 16u * t));
    }
    if (lane < FP8_TC3_SB) {
        sm_sc[lane] = __ldg(s + lane);
    }
}

__device__ __forceinline__ void tc3_fp8_half_mma(
    float (&sb_acc)[4],
    uint4 w,
    const __nv_bfloat16* A0,
    const __nv_bfloat16* A1,
    bool r0,
    bool r1,
    unsigned kh
) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const uint4 a0_lo = r0 ? *reinterpret_cast<const uint4*>(A0 + kh) : z;
    const uint4 a1_lo = r1 ? *reinterpret_cast<const uint4*>(A1 + kh) : z;
    tc_mma(
        sb_acc,
        a0_lo.x,
        a1_lo.x,
        a0_lo.y,
        a1_lo.y,
        fp8_tc3_widen(static_cast<unsigned short>(w.x & 0xFFFFu)),
        fp8_tc3_widen(static_cast<unsigned short>(w.x >> 16))
    );
    tc_mma(
        sb_acc,
        a0_lo.z,
        a1_lo.z,
        a0_lo.w,
        a1_lo.w,
        fp8_tc3_widen(static_cast<unsigned short>(w.y & 0xFFFFu)),
        fp8_tc3_widen(static_cast<unsigned short>(w.y >> 16))
    );
    const uint4 a0_hi = r0 ? *reinterpret_cast<const uint4*>(A0 + kh + 8u) : z;
    const uint4 a1_hi = r1 ? *reinterpret_cast<const uint4*>(A1 + kh + 8u) : z;
    tc_mma(
        sb_acc,
        a0_hi.x,
        a1_hi.x,
        a0_hi.y,
        a1_hi.y,
        fp8_tc3_widen(static_cast<unsigned short>(w.z & 0xFFFFu)),
        fp8_tc3_widen(static_cast<unsigned short>(w.z >> 16))
    );
    tc_mma(
        sb_acc,
        a0_hi.z,
        a1_hi.z,
        a0_hi.w,
        a1_hi.w,
        fp8_tc3_widen(static_cast<unsigned short>(w.w & 0xFFFFu)),
        fp8_tc3_widen(static_cast<unsigned short>(w.w >> 16))
    );
}

__device__ __forceinline__ void tc3_fp8_chain(
    const Tc3Fp8Frag& f,
    const float* sm_sc,
    unsigned k0,
    unsigned t,
    const __nv_bfloat16* A0,
    const __nv_bfloat16* A1,
    bool r0,
    bool r1,
    float (&acc)[4]
) {
#pragma unroll
    for (unsigned sb = 0; sb < FP8_TC3_SB; sb++) {
        float sb_acc[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned k_sb = k0 + 128u * sb;
        tc3_fp8_half_mma(sb_acc, f.w0[sb], A0, A1, r0, r1, k_sb + 16u * t);
        tc3_fp8_half_mma(sb_acc, f.w1[sb], A0, A1, r0, r1, k_sb + 64u + 16u * t);
        const float sc = sm_sc[sb];
        acc[0] += sb_acc[0] * sc;
        acc[1] += sb_acc[1] * sc;
        acc[2] += sb_acc[2] * sc;
        acc[3] += sb_acc[3] * sc;
    }
}

struct Tc3Fp8Item {
    unsigned kind, u, x;  // 0 Z, 1 G, 2 D, 3 none
};

__device__ __forceinline__ Tc3Fp8Item tc3_fp8_item(unsigned i, unsigned L, unsigned R) {
    if (i < R) return {0u, L + i, 0u};
    i -= R;
    if (i < FP8_TC3_G * L) return {1u, i / FP8_TC3_G, i % FP8_TC3_G};
    i -= FP8_TC3_G * L;
    if (i < FP8_TC3_D * L) return {2u, i / FP8_TC3_D, i % FP8_TC3_D};
    return {3u, 0u, 0u};
}

#define FP8_TC3_ARGS                                                            \
    const __nv_bfloat16* __restrict__ A,                                        \
    const unsigned long long* __restrict__ gate_weight_ptrs,                    \
    const unsigned long long* __restrict__ gate_scale_ptrs,                     \
    const unsigned long long* __restrict__ up_weight_ptrs,                      \
    const unsigned long long* __restrict__ up_scale_ptrs,                       \
    const unsigned long long* __restrict__ down_weight_ptrs,                    \
    const unsigned long long* __restrict__ down_scale_ptrs,                     \
    unsigned int* __restrict__ ws,                                              \
    __nv_bfloat16* __restrict__ act,                                            \
    __nv_bfloat16* __restrict__ C,                                              \
    unsigned int top_k,                                                         \
    unsigned int rows

#define FP8_TC3_PASS                                                            \
    A, gate_weight_ptrs, gate_scale_ptrs, up_weight_ptrs, up_scale_ptrs,        \
    down_weight_ptrs, down_scale_ptrs, ws, act, C, top_k, rows

template <bool CLAMP>
__device__ __forceinline__ void tc3_fp8_body(FP8_TC3_ARGS) {
    if (blockDim.x != 256) __trap();
    __shared__ Tc3Fp8Smem sm;
    const unsigned slots = rows * top_k;
    const unsigned U = ws[0], L = ws[2], R = U - L;
    for (unsigned i = threadIdx.x; i < 3u * U; i += blockDim.x) {
        (&sm.unit[0][0])[i] = ws[C8_WS_UNITS + i];
    }
    for (unsigned i = threadIdx.x; i < slots; i += blockDim.x) {
        sm.rows[i] = ws[C8_WS_ROWS + i];
    }
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned proj = warp & 1u, kq = warp >> 1;
    unsigned* claim = ws + 1;
    unsigned* done = ws + FP8_TC3_WS_DONE;

    const auto slot = [&](unsigned u, unsigned i) {
        return sm.rows[sm.unit[u][1] + i];
    };

    const auto fetch = [&](const Tc3Fp8Item& it, Tc3Fp8Frag& f, unsigned buf) {
        if (it.kind == 1u) {
            const unsigned e = sm.unit[it.u][0];
            const unsigned n = 8u * it.x + g;
            const unsigned char* w = reinterpret_cast<const unsigned char*>(
                proj == 0u ? gate_weight_ptrs[e] : up_weight_ptrs[e]
            );
            const float* s = reinterpret_cast<const float*>(
                proj == 0u ? gate_scale_ptrs[e] : up_scale_ptrs[e]
            );
            tc3_fp8_load(
                f,
                sm.sc[buf][warp],
                w + (size_t)n * C8_H + (size_t)kq * (C8_H / 4u),
                s + (size_t)(n >> 7) * (C8_H / 128u) + (size_t)kq * FP8_TC3_SB,
                t,
                lane
            );
        } else if (it.kind == 2u) {
            const unsigned e = sm.unit[it.u][0];
            const unsigned n = 64u * it.x + 8u * warp + g;
            const unsigned char* w = reinterpret_cast<const unsigned char*>(down_weight_ptrs[e]);
            const float* s = reinterpret_cast<const float*>(down_scale_ptrs[e]);
            tc3_fp8_load(
                f,
                sm.sc[buf][warp],
                w + (size_t)n * C8_I,
                s + (size_t)(n >> 7) * (C8_I / 128u),
                t,
                lane
            );
        }
    };

    const auto run_z = [&](const Tc3Fp8Item& it) {
        const unsigned n = sm.unit[it.u][2];
        if (C) {
            for (unsigned i = threadIdx.x; i < n * (C8_H / 8u); i += blockDim.x) {
                *reinterpret_cast<uint4*>(
                    C + (size_t)slot(it.u, i / (C8_H / 8u)) * C8_H + 8u * (i % (C8_H / 8u))
                ) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const auto run_g = [&](const Tc3Fp8Item& it, const Tc3Fp8Frag& f, unsigned buf) {
        const unsigned n = sm.unit[it.u][2], n0 = 8u * it.x;
        for (unsigned m0 = 0; m0 < n; m0 += 16u) {
            const unsigned mt = min(16u, n - m0);
            const bool r0 = g < mt, r1 = g + 8u < mt;
            const unsigned q0 = slot(it.u, m0 + (r0 ? g : 0u));
            const unsigned q1 = slot(it.u, m0 + (r1 ? g + 8u : 0u));
            const __nv_bfloat16* A0 = A + (size_t)(q0 / top_k) * C8_H;
            const __nv_bfloat16* A1 = A + (size_t)(q1 / top_k) * C8_H;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            tc3_fp8_chain(f, sm.sc[buf][warp], kq * (C8_H / 4u), t, A0, A1, r0, r1, acc);
            sm.part[kq][proj][g][2u * t] = acc[0];
            sm.part[kq][proj][g][2u * t + 1u] = acc[1];
            sm.part[kq][proj][g + 8u][2u * t] = acc[2];
            sm.part[kq][proj][g + 8u][2u * t + 1u] = acc[3];
            __syncthreads();
            {
                const unsigned p = threadIdx.x >> 7;
                const unsigned m = (threadIdx.x >> 3) & 15u;
                const unsigned j = threadIdx.x & 7u;
                const float v =
                    ((sm.part[0][p][m][j] + sm.part[1][p][m][j]) + sm.part[2][p][m][j]) +
                    sm.part[3][p][m][j];
                sm.gu[p][m][j] = __bfloat16_as_ushort(__float2bfloat16(v));
            }
            __syncthreads();
            if (threadIdx.x < mt * 8u) {
                const unsigned m = threadIdx.x >> 3, j = threadIdx.x & 7u;
                const unsigned q = slot(it.u, m0 + m);
                act[(size_t)q * C8_I + n0 + j] =
                    __float2bfloat16(tc_silu_up<CLAMP>(sm.gu[0][m][j], sm.gu[1][m][j], true));
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(done + it.u, 1u);
    };

    const auto run_d = [&](const Tc3Fp8Item& it, const Tc3Fp8Frag& f, unsigned buf) {
        if (threadIdx.x == 0) {
            unsigned c;
            while (true) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(c)
                             : "l"(done + it.u)
                             : "memory");
                if (c >= FP8_TC3_G) break;
                __nanosleep(100);
            }
        }
        __syncthreads();
        const unsigned n = sm.unit[it.u][2];
        const unsigned col = 64u * it.x + 8u * warp + 2u * t;
        for (unsigned m0 = 0; m0 < n; m0 += 16u) {
            const unsigned mt = min(16u, n - m0);
            const bool r0 = g < mt, r1 = g + 8u < mt;
            const unsigned q0 = slot(it.u, m0 + (r0 ? g : 0u));
            const unsigned q1 = slot(it.u, m0 + (r1 ? g + 8u : 0u));
            const __nv_bfloat16* X0 = act + (size_t)q0 * C8_I;
            const __nv_bfloat16* X1 = act + (size_t)q1 * C8_I;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            tc3_fp8_chain(f, sm.sc[buf][warp], 0u, t, X0, X1, r0, r1, acc);
            if (r0) *reinterpret_cast<unsigned*>(C + (size_t)q0 * C8_H + col) = tc_bf16x2(acc[0], acc[1]);
            if (r1) *reinterpret_cast<unsigned*>(C + (size_t)q1 * C8_H + col) = tc_bf16x2(acc[2], acc[3]);
        }
    };

    const auto run = [&](const Tc3Fp8Item& it, const Tc3Fp8Frag& f, unsigned buf) {
        if (it.kind == 0u) run_z(it);
        else if (it.kind == 1u) run_g(it, f, buf);
        else run_d(it, f, buf);
    };

    const auto next = [&](unsigned b) {
        if (threadIdx.x == 0) sm.item[b] = atomicAdd(claim, 1u);
        __syncthreads();
        return tc3_fp8_item(sm.item[b], L, R);
    };

    Tc3Fp8Frag f0, f1;
    Tc3Fp8Item cur = next(0u);
    fetch(cur, f0, 0u);
    while (cur.kind != 3u) {
        Tc3Fp8Item nx = next(1u);
        fetch(nx, f1, 1u);
        run(cur, f0, 0u);
        __syncthreads();
        if (nx.kind == 3u) break;
        cur = next(0u);
        fetch(cur, f0, 0u);
        run(nx, f1, 1u);
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) qwen4_moe_fp8_tc3(FP8_TC3_ARGS) {
    tc3_fp8_body<true>(FP8_TC3_PASS);
}

extern "C" __global__ void __launch_bounds__(256, 2) qwen4_moe_fp8_tc3_nc(FP8_TC3_ARGS) {
    tc3_fp8_body<false>(FP8_TC3_PASS);
}
