// SPDX-License-Identifier: AGPL-3.0-only
//
// Wide-batch FP8-weight GEMV for M = 33..=64 (`fp8_gemv_m64`, BN=16) and
// M = 65..=128 (`fp8_gemv_m128`, BN=8) on sm_121 (`--lm-head-dtype fp8`).
//
// Reads the 508 MB FP8 LM head ONCE for all 33..=128 rows instead of splitting
// across 2..4 `fp8_gemv_m32` launches. Using BN=8 (NF=1) for MF=8 keeps
// accumulators to 32 floats/thread (zero register spills vs reg=255 at BN=16)
// and halves shared memory for 2x CTA occupancy. Every output row is
// bit-identical to `fp8_gemv_m32` (same MMA K-order and warp reduction).
//
// A: [M, K] row-major BF16. W8: [N, K] row-major E4M3. K % 512 == 0.
// Grid: fp8_gemv_m64 -> (ceil(N/16)), fp8_gemv_m128 -> (ceil(N/8)). Block: 128.

#include "atlas_pdl_touch.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define F8W_STAGES 3
#define F8W_KK 8
#define F8W_KS (4 * 16 * F8W_KK)
#define F8W_PITCH (F8W_KS + 16)
#define F8W_TOUCH_CTAS 96u

__device__ __forceinline__ void f8w_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void f8w_cp16(void* dst, const void* src) {
    unsigned d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0],[%1],16;\n" : : "r"(d), "l"(src));
}

__device__ __forceinline__ uint32_t f8w_widen(uint16_t two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

template <int MF, int BN>
__device__ __forceinline__ void fp8_gemv_wide_impl(
    const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ W8,
    const float* __restrict__ row_scale, __nv_bfloat16* __restrict__ C, int M, int N, int K) {
    constexpr int NF = BN / 8;
    __shared__ __align__(16) uint8_t sW[F8W_STAGES][BN][F8W_PITCH];

    const unsigned t = threadIdx.x;
    const unsigned warp = t / 32, lane = t % 32;
    const unsigned gid = lane >> 2, tid = lane & 3u;
    const unsigned n0 = blockIdx.x * (unsigned)BN;
    const unsigned Mm1 = (unsigned)(M - 1), Nm1 = (unsigned)(N - 1);
    const unsigned stages = (unsigned)K / F8W_KS;

    auto load = [&](unsigned buf, unsigned st) {
        const size_t kb = (size_t)st * F8W_KS;
        constexpr unsigned CPR = F8W_KS / 16;
#pragma unroll
        for (unsigned c = t; c < (unsigned)BN * CPR; c += 128u) {
            const unsigned r = c / CPR, off = (c % CPR) << 4;
            f8w_cp16(&sW[buf][r][off], W8 + (size_t)min(n0 + r, Nm1) * K + kb + off);
        }
    };

    float acc[MF][NF][4];
#pragma unroll
    for (int mf = 0; mf < MF; mf++)
#pragma unroll
        for (int nf = 0; nf < NF; nf++)
            acc[mf][nf][0] = acc[mf][nf][1] = acc[mf][nf][2] = acc[mf][nf][3] = 0.0f;

#pragma unroll
    for (unsigned s = 0; s < F8W_STAGES - 1; s++) {
        if (s < stages) load(s, s);
        asm volatile("cp.async.commit_group;");
    }
    for (unsigned st = 0; st < stages; st++) {
        asm volatile("cp.async.wait_group %0;" : : "n"(F8W_STAGES - 2));
        __syncthreads();
        const unsigned buf = st % F8W_STAGES;
        for (int kk = 0; kk < F8W_KK; kk++) {
            const unsigned kl = (warp * F8W_KK + (unsigned)kk) * 16u;
            const unsigned kg = st * F8W_KS + kl;
            uint32_t b0_arr[NF], b1_arr[NF];
#pragma unroll
            for (int nf = 0; nf < NF; nf++) {
                const uint8_t* row = &sW[buf][nf * 8u + gid][0];
                b0_arr[nf] = f8w_widen(*reinterpret_cast<const uint16_t*>(row + kl + 2u * tid));
                b1_arr[nf] = f8w_widen(*reinterpret_cast<const uint16_t*>(row + kl + 8u + 2u * tid));
            }
#pragma unroll
            for (int mf = 0; mf < MF; mf++) {
                const unsigned r0 = min((unsigned)mf * 16u + gid, Mm1);
                const unsigned r1 = min((unsigned)mf * 16u + gid + 8u, Mm1);
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(A + (size_t)r0 * K + kg);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(A + (size_t)r1 * K + kg);
                const uint32_t a0 = __ldg(p0 + tid);
                const uint32_t a1 = __ldg(p1 + tid);
                const uint32_t a2 = __ldg(p0 + 4u + tid);
                const uint32_t a3 = __ldg(p1 + 4u + tid);
#pragma unroll
                for (int nf = 0; nf < NF; nf++) {
                    f8w_mma(acc[mf][nf], a0, a1, a2, a3, b0_arr[nf], b1_arr[nf]);
                }
            }
        }
        const unsigned nx = st + F8W_STAGES - 1;
        if (nx < stages) load(nx % F8W_STAGES, nx);
        asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    constexpr int PER_LANE = MF * NF * 4;
    static_assert(2 * PER_LANE * 32 * sizeof(float) <= sizeof(sW), "reduction scratch");
    float (*red)[PER_LANE][32] = reinterpret_cast<float (*)[PER_LANE][32]>(&sW[0][0][0]);
    auto put = [&](unsigned slot) {
#pragma unroll
        for (int mf = 0; mf < MF; mf++)
#pragma unroll
            for (int nf = 0; nf < NF; nf++)
#pragma unroll
                for (int j = 0; j < 4; j++) red[slot][(mf * NF + nf) * 4 + j][lane] = acc[mf][nf][j];
    };
    auto add = [&](unsigned slot) {
#pragma unroll
        for (int mf = 0; mf < MF; mf++)
#pragma unroll
            for (int nf = 0; nf < NF; nf++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[mf][nf][j] += red[slot][(mf * NF + nf) * 4 + j][lane];
    };
    if (warp >= 2) put(warp - 2);
    __syncthreads();
    if (warp < 2) add(warp);
    __syncthreads();
    if (warp == 1) put(0);
    __syncthreads();
    if (warp != 0) return;
    add(0);

#pragma unroll
    for (int mf = 0; mf < MF; mf++)
#pragma unroll
        for (int nf = 0; nf < NF; nf++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned m = (unsigned)mf * 16u + gid + ((j & 2) ? 8u : 0u);
                const unsigned n = n0 + (unsigned)nf * 8u + tid * 2u + (j & 1);
                if (m < (unsigned)M && n < (unsigned)N)
                    C[(size_t)m * N + n] = __float2bfloat16(acc[mf][nf][j] * __ldg(row_scale + n));
            }
}

extern "C" __global__ void __launch_bounds__(128) fp8_gemv_m64(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W8,
    const unsigned char* __restrict__ row_scale, __nv_bfloat16* __restrict__ C, int M, int N, int K) {
    atlas_pdl_enter_touch({W8, F8W_STAGES * F8W_KS, (unsigned long long)K}, {row_scale, 0u, 0ull},
                          min((unsigned)N, F8W_TOUCH_CTAS * 16u), blockIdx.x, F8W_TOUCH_CTAS);
    fp8_gemv_wide_impl<4, 16>(A, W8, reinterpret_cast<const float*>(row_scale), C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) fp8_gemv_m128(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W8,
    const unsigned char* __restrict__ row_scale, __nv_bfloat16* __restrict__ C, int M, int N, int K) {
    atlas_pdl_enter_touch({W8, F8W_STAGES * F8W_KS, (unsigned long long)K}, {row_scale, 0u, 0ull},
                          min((unsigned)N, F8W_TOUCH_CTAS * 8u), blockIdx.x, F8W_TOUCH_CTAS);
    fp8_gemv_wide_impl<8, 8>(A, W8, reinterpret_cast<const float*>(row_scale), C, M, N, K);
}
