// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Lane-exact AMD (wave32) stand-ins for the NVIDIA warp-level PTX that gb10
// kernels use directly: mma.sync.m16n8k16 (BF16 / FP16 in, FP32 accumulate),
// ldmatrix.m8n8.x4 (plain and .trans), cp.async (16 bytes, optional zero
// fill) and cvt.rn.f16x2.e2m1x2. Every register holds exactly what the PTX
// instruction would leave in it, so a kernel keeps its fragment bookkeeping
// and only swaps the instruction (behind __HIP_PLATFORM_AMD__).
//
// These are correctness ports, not tuned kernels: one m16n8k16 costs 32
// lane shuffles and 64 FMAs. A hot kernel should move to
// __builtin_amdgcn_wmma_f32_16x16x16_* once it is proven against them.
//
// Requirements, as for the PTX: all 32 lanes of the wave call together, and
// ldmatrix addresses are generic pointers into shared memory (not the 32-bit
// __cvta_generic_to_shared values the PTX takes).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace atlas_emu {

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

template <bool F16>
__device__ __forceinline__ float dot2(uint32_t a, uint32_t b) {
    if constexpr (F16) {
        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&a));
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&b));
        return fmaf(x.y, y.y, x.x * y.x);
    } else {
        return fmaf(bf16_hi(a), bf16_hi(b), bf16_lo(a) * bf16_lo(b));
    }
}

// d += A (16x16, row) * B (16x8, col) in the PTX fragment layout:
//   lane l, g = l / 4, t = l % 4
//   a0 = A[g][2t..2t+1]   a1 = A[g+8][2t..2t+1]   a2 = A[g][2t+8..]   a3 = A[g+8][2t+8..]
//   b0 = B[2t..2t+1][g]   b1 = B[2t+8..2t+9][g]
//   d0, d1 = D[g][2t], D[g][2t+1]   d2, d3 = D[g+8][2t], D[g+8][2t+1]
// Row g of A lives in lanes 4g..4g+3 and column n of B in lanes 4n..4n+3, so
// each output gathers both with four rounds of shuffles.
template <bool F16>
__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                             uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                             uint32_t b1) {
    const int lane = static_cast<int>(threadIdx.x & 31u), g = lane >> 2, t = lane & 3;
    const int n0 = 2 * t, n1 = n0 + 1;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = 4 * g + q, lb0 = 4 * n0 + q, lb1 = 4 * n1 + q;
        const uint32_t A0 = __shfl(a0, la, 32), A1 = __shfl(a1, la, 32);
        const uint32_t A2 = __shfl(a2, la, 32), A3 = __shfl(a3, la, 32);
        const uint32_t B00 = __shfl(b0, lb0, 32), B01 = __shfl(b1, lb0, 32);
        const uint32_t B10 = __shfl(b0, lb1, 32), B11 = __shfl(b1, lb1, 32);
        s0 += dot2<F16>(A0, B00) + dot2<F16>(A2, B01);
        s1 += dot2<F16>(A0, B10) + dot2<F16>(A2, B11);
        s2 += dot2<F16>(A1, B00) + dot2<F16>(A3, B01);
        s3 += dot2<F16>(A1, B10) + dot2<F16>(A3, B11);
    }
    d0 += s0;
    d1 += s1;
    d2 += s2;
    d3 += s3;
}

__device__ __forceinline__ const unsigned char* row_of(const void* p, int src_lane) {
    const unsigned long long v = reinterpret_cast<unsigned long long>(p);
    return reinterpret_cast<const unsigned char*>(__shfl(v, src_lane, 32));
}

// ldmatrix.sync.aligned.m8n8.x4.shared.b16: lanes 8m..8m+7 give the row
// addresses of matrix m; lane l receives matrix m's row l / 4, columns
// 2 (l % 4) and 2 (l % 4) + 1, in r[m].
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const unsigned char* row = row_of(p, 8 * m + (lane >> 2));
        r[m] = *reinterpret_cast<const uint32_t*>(row + 4 * (lane & 3));
    }
}

// .trans: lane l receives column l / 4 of matrix m at rows 2 (l % 4) (low
// half) and 2 (l % 4) + 1 (high half).
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const unsigned char* lo = row_of(p, 8 * m + 2 * (lane & 3));
        const unsigned char* hi = row_of(p, 8 * m + 2 * (lane & 3) + 1);
        const uint32_t l16 = *reinterpret_cast<const uint16_t*>(lo + 2 * (lane >> 2));
        const uint32_t h16 = *reinterpret_cast<const uint16_t*>(hi + 2 * (lane >> 2));
        r[m] = l16 | (h16 << 16);
    }
}

// cp.async 16 bytes, synchronous: the data is in place when this returns, so
// commit_group / wait_group have nothing to wait for. `valid == false` is the
// src-size 0 form: the destination is zero-filled and the source not read.
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid = true) {
    *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
}

// cvt.rn.f16x2.e2m1x2: the low nibble becomes the low FP16. A code's sign and
// 3 magnitude bits placed at FP16 bits 15 and 9..11 read as 2^(e-15) (1 + m/2)
// (or m 2^-15 when e = 0); times 2^14 that is E2M1's value exactly.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t byte) {
    const uint32_t hw = ((byte & 0x7u) << 9) | ((byte & 0x8u) << 12) | ((byte & 0x70u) << 21) |
                        ((byte & 0x80u) << 24);
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&hw), __float2half2_rn(16384.0f));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Standard E4M3 (1-4-3, bias 7, no infinities, S.1111.111 = NaN read as 0 as
// the gb10 kernels' scales never hold it). The AMD compat __nv_fp8_e4m3 ->
// float conversion is not this format (see inkling2_moe_decode.cu ink_e4m3).
__device__ __forceinline__ float e4m3_to_float(unsigned char b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 0x7u;
    float v;
    if (e == 0u) v = static_cast<float>(m) * 0.001953125f;
    else if (e == 15u && m == 7u) v = 0.0f;
    else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return s ? -v : v;
}

}  // namespace atlas_emu
