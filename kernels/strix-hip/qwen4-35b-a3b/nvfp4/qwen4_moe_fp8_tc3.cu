// SPDX-License-Identifier: AGPL-3.0-only
//
// Native HIP/gfx1151 persistent FP8 block-128 MoE for Qwen4-35B-A3B
// (H=2048, I=512), driven by `qwen4_moe_c8_tc3_plan128` and launched over
// 1..128 rows. The numerics are the strix FP8 grouped-GEMM SSOT: every FP8
// E4M3 byte widens exactly to BF16 through E4M3_LUT, WMMA accumulates one
// contiguous 128-K block in FP32, and the FP32 block scale is folded only at
// that block boundary. Activations stay BF16; gate/up projections round to
// BF16 before SwiGLU exactly like the rest of the qwen4_exp MoE stack.
//
// Work decomposition: Z items zero remote rows, G items compute one 64-column
// gate+up tile of a unit, and D items compute one 64-column down tile after
// the unit's G items complete. A CTA has 8 wave32 warps. G uses warps 0..3
// for gate and 4..7 for up (one n16 WMMA subtile each); D splits the unit's
// row space across the two warp groups. K is double-buffered in 16-wide BF16
// tiles. The pipeline storage is reused for the BF16 gate/up epilogue, so one
// CTA stays below half of gfx1151's 64 KiB LDS budget.

#include <cuda_bf16.h>
#include <stdint.h>

typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

#define FP8_C8_H 2048u
#define FP8_C8_I 512u
#define FP8_C8_SLOTS_MAX 1024u
#define FP8_C8_ROWS_MAX 64u
#define FP8_C8_UNITS_MAX (FP8_C8_SLOTS_MAX + FP8_C8_ROWS_MAX)
#define FP8_C8_WS_UNITS 16u
#define FP8_C8_WS_ROWS (FP8_C8_WS_UNITS + 3u * FP8_C8_UNITS_MAX)
#define FP8_TC3_WS_DONE (FP8_C8_WS_ROWS + FP8_C8_SLOTS_MAX)
#define FP8_TC3_UMAX 529u
#define FP8_TC3_G 8u   // 512 / 64 gate+up items per unit
#define FP8_TC3_D 32u  // 2048 / 64 down items per unit
#define FP8_TC3_KSTEP 16u
#define FP8_TC3_NTILE 64u
#define FP8_TC3_UNIT_M 64u
#define FP8_TC3_A_STRIDE (FP8_TC3_KSTEP + 2u)
#define FP8_TC3_B_STRIDE (FP8_TC3_NTILE + 2u)
#define FP8_TC3_A_BYTES (2u * FP8_TC3_UNIT_M * FP8_TC3_A_STRIDE * 2u)
#define FP8_TC3_B_BYTES (2u * FP8_TC3_KSTEP * FP8_TC3_B_STRIDE * 2u)
#define FP8_TC3_BG_OFF FP8_TC3_A_BYTES
#define FP8_TC3_BU_OFF (FP8_TC3_BG_OFF + FP8_TC3_B_BYTES)
#define FP8_TC3_EPI_OFF 0u
#define FP8_TC3_SMEM_BYTES 16384u

static_assert(FP8_TC3_BU_OFF + FP8_TC3_B_BYTES <= FP8_TC3_SMEM_BYTES, "pipeline smem");
static_assert(2u * FP8_TC3_UNIT_M * FP8_TC3_NTILE * 2u <= FP8_TC3_SMEM_BYTES, "epilogue smem");

__device__ __constant__ float E4M3_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f,
    0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f,
    0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f,
    0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f,
    0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f,
    0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f,
    0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f,
    0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f,
    1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f,
    3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f,
    6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f,
    12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f,
    24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f,
    48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f,
    96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f,
    192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f,
    384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f,
    -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f,
    -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f,
    -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f,
    -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f,
    -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f,
    -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f,
    -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f,
    -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f,
    -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f,
    -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f,
    -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f,
    -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f,
    -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f,
    -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f,
    -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f,
    -384.0f, -416.0f, -448.0f, -0.0f,
};

__device__ __forceinline__ v8f fp8_zero8() {
    return v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

struct Fp8Tc3Item {
    unsigned kind, u, x;  // 0 Z, 1 G, 2 D, 3 none
};

__device__ __forceinline__ Fp8Tc3Item fp8_tc3_item(unsigned i, unsigned L, unsigned R) {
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
__device__ __forceinline__ void fp8_tc3_body(FP8_TC3_ARGS) {
    if (blockDim.x != 256 || rows == 0 || rows > 128u || rows * top_k > FP8_C8_SLOTS_MAX) {
        __builtin_trap();
    }

    __shared__ __align__(16) unsigned char smem_raw[FP8_TC3_SMEM_BYTES];
    __shared__ unsigned sm_unit[FP8_TC3_UMAX][3];
    __shared__ unsigned sm_rows[FP8_C8_SLOTS_MAX];
    __shared__ unsigned sm_item;

    using ABuf = __nv_bfloat16 (*)[FP8_TC3_UNIT_M][FP8_TC3_A_STRIDE];
    using BBuf = __nv_bfloat16 (*)[FP8_TC3_KSTEP][FP8_TC3_B_STRIDE];
    // A[buf][64][18], B[buf][16][66]. The gate/up epilogue reuses these bytes.
    ABuf smA = reinterpret_cast<ABuf>(smem_raw);
    BBuf smBG = reinterpret_cast<BBuf>(smem_raw + FP8_TC3_BG_OFF);
    BBuf smBU = reinterpret_cast<BBuf>(smem_raw + FP8_TC3_BU_OFF);
    __nv_bfloat16 (*epi_gate)[FP8_TC3_NTILE] =
        reinterpret_cast<__nv_bfloat16 (*)[FP8_TC3_NTILE]>(smem_raw + FP8_TC3_EPI_OFF);
    __nv_bfloat16 (*epi_up)[FP8_TC3_NTILE] =
        reinterpret_cast<__nv_bfloat16 (*)[FP8_TC3_NTILE]>(smem_raw + FP8_TC3_EPI_OFF + 8192u);

    const unsigned slots = rows * top_k;
    const unsigned U = ws[0], L = ws[2], R = U - L;
    for (unsigned i = threadIdx.x; i < 3u * U; i += blockDim.x) {
        (&sm_unit[0][0])[i] = ws[FP8_C8_WS_UNITS + i];
    }
    for (unsigned i = threadIdx.x; i < slots; i += blockDim.x) {
        sm_rows[i] = ws[FP8_C8_WS_ROWS + i];
    }
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    unsigned* claim = ws + 1;
    unsigned* done = ws + FP8_TC3_WS_DONE;
    __syncthreads();

    const auto slot = [&](unsigned u, unsigned i) {
        return sm_rows[sm_unit[u][1] + i];
    };

    const auto load_a = [&](unsigned buf, unsigned k0, bool down, unsigned u) {
        const unsigned n = sm_unit[u][2];
        for (unsigned idx = threadIdx.x; idx < FP8_TC3_UNIT_M * FP8_TC3_KSTEP; idx += blockDim.x) {
            const unsigned row = idx / FP8_TC3_KSTEP, kk = idx % FP8_TC3_KSTEP;
            __nv_bfloat16 v = __float2bfloat16(0.0f);
            if (row < n) {
                const unsigned q = slot(u, row);
                const __nv_bfloat16* src = down
                    ? act + (size_t)q * FP8_C8_I
                    : A + (size_t)(q / top_k) * FP8_C8_H;
                v = src[k0 + kk];
            }
            smA[buf][row][kk] = v;
        }
    };

    const auto load_b1 = [&](BBuf smB, unsigned buf, const unsigned char* w, unsigned n0, unsigned K, unsigned k0) {
        for (unsigned idx = threadIdx.x; idx < FP8_TC3_KSTEP * FP8_TC3_NTILE; idx += blockDim.x) {
            const unsigned kk = idx / FP8_TC3_NTILE, nn = idx % FP8_TC3_NTILE;
            const unsigned char b = w[(size_t)(n0 + nn) * K + k0 + kk];
            smB[buf][kk][nn] = __float2bfloat16(E4M3_LUT[b]);
        }
    };

    const auto run_z = [&](const Fp8Tc3Item& it) {
        const unsigned n = sm_unit[it.u][2];
        if (C) {
            for (unsigned i = threadIdx.x; i < n * (FP8_C8_H / 8u); i += blockDim.x) {
                *reinterpret_cast<uint4*>(
                    C + (size_t)slot(it.u, i / (FP8_C8_H / 8u)) * FP8_C8_H + 8u * (i % (FP8_C8_H / 8u))
                ) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const auto run_g = [&](const Fp8Tc3Item& it) {
        const unsigned e = sm_unit[it.u][0];
        const unsigned n = sm_unit[it.u][2];
        const unsigned n0 = 64u * it.x;
        const unsigned proj = warp >> 2;        // 0 gate, 1 up
        const unsigned nsub = warp & 3u;        // one n16 subtile of the n64 tile
        const unsigned char* wg = reinterpret_cast<const unsigned char*>(gate_weight_ptrs[e]);
        const unsigned char* wu = reinterpret_cast<const unsigned char*>(up_weight_ptrs[e]);
        const float* sg = reinterpret_cast<const float*>(gate_scale_ptrs[e]);
        const float* su = reinterpret_cast<const float*>(up_scale_ptrs[e]);
        BBuf smB = proj == 0u ? smBG : smBU;
        const float* scales = proj == 0u ? sg : su;
        constexpr unsigned KBLOCKS = FP8_C8_H / 128u;
        const unsigned nblock = n0 / 128u;
        const unsigned nsteps = FP8_C8_H / FP8_TC3_KSTEP;

        load_a(0u, 0u, false, it.u);
        load_b1(smBG, 0u, wg, n0, FP8_C8_H, 0u);
        load_b1(smBU, 0u, wu, n0, FP8_C8_H, 0u);
        __syncthreads();

        v8f inner[4], outer[4];
#pragma unroll
        for (unsigned m = 0; m < 4; m++) {
            inner[m] = fp8_zero8();
            outer[m] = fp8_zero8();
        }

        for (unsigned step = 0; step < nsteps; step++) {
            const unsigned cur = step & 1u;
            const unsigned k0 = step * FP8_TC3_KSTEP;
            if (step + 1u < nsteps) {
                const unsigned kn = k0 + FP8_TC3_KSTEP, nx = cur ^ 1u;
                load_a(nx, kn, false, it.u);
                load_b1(smBG, nx, wg, n0, FP8_C8_H, kn);
                load_b1(smBU, nx, wu, n0, FP8_C8_H, kn);
            }

            v16bf a;
#pragma unroll
            for (unsigned m = 0; m < 4; m++) {
                if (16u * m < n) {
#pragma unroll
                    for (unsigned i = 0; i < 16; i++) {
                        a[i] = (__bf16)(float)smA[cur][16u * m + (lane & 15u)][i];
                    }
                    v16bf b;
#pragma unroll
                    for (unsigned k = 0; k < 16; k++) {
                        b[k] = (__bf16)(float)smB[cur][k][16u * nsub + (lane & 15u)];
                    }
                    inner[m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, inner[m]);
                }
            }

            if ((step & 7u) == 7u) {
                const unsigned kblock = step >> 3;
                const float sc = scales[nblock * KBLOCKS + kblock];
#pragma unroll
                for (unsigned m = 0; m < 4; m++) {
                    outer[m] += inner[m] * sc;
                    inner[m] = fp8_zero8();
                }
            }
            if (step + 1u < nsteps) __syncthreads();
        }

        // Publish both projections as BF16 through the bytes the pipeline no
        // longer needs; qwen4_exp SwiGLU consumes BF16-rounded gate/up.
        __syncthreads();
        __nv_bfloat16 (*epi)[FP8_TC3_NTILE] = proj == 0u ? epi_gate : epi_up;
#pragma unroll
        for (unsigned m = 0; m < 4; m++) {
#pragma unroll
            for (unsigned eout = 0; eout < 8; eout++) {
                const unsigned row = 16u * m + 2u * eout + (lane >> 4);
                const unsigned col = 16u * nsub + (lane & 15u);
                epi[row][col] = __float2bfloat16(outer[m][eout]);
            }
        }
        __syncthreads();

        for (unsigned idx = threadIdx.x; idx < n * FP8_TC3_NTILE; idx += blockDim.x) {
            const unsigned row = idx / FP8_TC3_NTILE, col = idx % FP8_TC3_NTILE;
            float gf = (float)epi_gate[row][col];
            float uf = (float)epi_up[row][col];
            if (CLAMP) {
                gf = fminf(gf, 10.0f);
                uf = fminf(fmaxf(uf, -10.0f), 10.0f);
            }
            const float y = (gf / (1.0f + expf(-gf))) * uf;
            const unsigned q = slot(it.u, row);
            act[(size_t)q * FP8_C8_I + n0 + col] = __float2bfloat16(y);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(done + it.u, 1u);
    };

    const auto run_d = [&](const Fp8Tc3Item& it) {
        const unsigned e = sm_unit[it.u][0];
        const unsigned n = sm_unit[it.u][2];
        const unsigned n0 = 64u * it.x;
        if (threadIdx.x == 0) {
            while (atomicAdd(done + it.u, 0u) < FP8_TC3_G) {
            }
        }
        // Pair the producer's release fence: the activation bytes the counter
        // publishes must be visible to every warp before the down tile reads them.
        __threadfence();
        __syncthreads();

        const unsigned char* wd = reinterpret_cast<const unsigned char*>(down_weight_ptrs[e]);
        const float* sd = reinterpret_cast<const float*>(down_scale_ptrs[e]);
        constexpr unsigned KBLOCKS = FP8_C8_I / 128u;
        const unsigned nblock = n0 / 128u;
        const unsigned nsteps = FP8_C8_I / FP8_TC3_KSTEP;
        const unsigned nsub = warp & 3u;
        const unsigned mhalf = warp >> 2;  // rows [0,32) or [32,64)

        load_a(0u, 0u, true, it.u);
        load_b1(smBG, 0u, wd, n0, FP8_C8_I, 0u);
        __syncthreads();

        v8f inner[2], outer[2];
#pragma unroll
        for (unsigned m = 0; m < 2; m++) {
            inner[m] = fp8_zero8();
            outer[m] = fp8_zero8();
        }

        for (unsigned step = 0; step < nsteps; step++) {
            const unsigned cur = step & 1u;
            const unsigned k0 = step * FP8_TC3_KSTEP;
            if (step + 1u < nsteps) {
                const unsigned kn = k0 + FP8_TC3_KSTEP, nx = cur ^ 1u;
                load_a(nx, kn, true, it.u);
                load_b1(smBG, nx, wd, n0, FP8_C8_I, kn);
            }

#pragma unroll
            for (unsigned ms = 0; ms < 2; ms++) {
                const unsigned mslab = 2u * mhalf + ms;
                if (16u * mslab < n) {
                    v16bf a;
#pragma unroll
                    for (unsigned i = 0; i < 16; i++) {
                        a[i] = (__bf16)(float)smA[cur][16u * mslab + (lane & 15u)][i];
                    }
                    v16bf b;
#pragma unroll
                    for (unsigned k = 0; k < 16; k++) {
                        b[k] = (__bf16)(float)smBG[cur][k][16u * nsub + (lane & 15u)];
                    }
                    inner[ms] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, inner[ms]);
                }
            }

            if ((step & 7u) == 7u) {
                const unsigned kblock = step >> 3;
                const float sc = sd[nblock * KBLOCKS + kblock];
#pragma unroll
                for (unsigned m = 0; m < 2; m++) {
                    outer[m] += inner[m] * sc;
                    inner[m] = fp8_zero8();
                }
            }
            if (step + 1u < nsteps) __syncthreads();
        }

#pragma unroll
        for (unsigned ms = 0; ms < 2; ms++) {
            const unsigned mslab = 2u * mhalf + ms;
#pragma unroll
            for (unsigned eout = 0; eout < 8; eout++) {
                const unsigned row = 16u * mslab + 2u * eout + (lane >> 4);
                if (row < n) {
                    const unsigned col = 16u * nsub + (lane & 15u);
                    const unsigned q = slot(it.u, row);
                    C[(size_t)q * FP8_C8_H + n0 + col] = __float2bfloat16(outer[ms][eout]);
                }
            }
        }
    };

    while (true) {
        if (threadIdx.x == 0) sm_item = atomicAdd(claim, 1u);
        __syncthreads();
        const Fp8Tc3Item it = fp8_tc3_item(sm_item, L, R);
        __syncthreads();
        if (it.kind == 3u) break;
        if (it.kind == 0u) run_z(it);
        else if (it.kind == 1u) run_g(it);
        else run_d(it);
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) qwen4_moe_fp8_tc3(FP8_TC3_ARGS) {
    fp8_tc3_body<true>(FP8_TC3_PASS);
}

extern "C" __global__ void __launch_bounds__(256, 2) qwen4_moe_fp8_tc3_nc(FP8_TC3_ARGS) {
    fp8_tc3_body<false>(FP8_TC3_PASS);
}
