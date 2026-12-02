// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#if !defined(__HIP_PLATFORM_AMD__)
// Multiply 16 routed token rows by 32 output channels per block. The
// checkpoint stores each expert separately in [N,K/2] order. E2M1 times
// E4M3 is exactly representable in BF16. Apply the per-expert FP32 scale
// after accumulating the dot product, the convention used by Marlin.
static __device__ __forceinline__ unsigned ling_dequant_pair(unsigned char packed, float scale) {
    unsigned pair;
    asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(pair) : "r"(static_cast<unsigned>(packed)));
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&pair));
    const __nv_bfloat162 result = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    return *reinterpret_cast<const unsigned*>(&result);
}

extern "C" __global__ void ling_a16_grouped(
    const __nv_bfloat16* input, const unsigned long long* weights,
    const unsigned long long* scales, const float* globals,
    const int* sorted_tokens, const int* offsets, __nv_bfloat16* output,
    unsigned n, unsigned k) {
    const unsigned expert = blockIdx.z;
    const int begin = offsets[expert];
    const int end = offsets[expert + 1];
    if (begin + static_cast<int>(blockIdx.y * 16) >= end) return;
    const unsigned lane = threadIdx.x & 31;
    const unsigned group = lane / 4, thread = lane % 4;
    const unsigned column = blockIdx.x * 32 + (threadIdx.x / 32) * 8;
    const unsigned feature = column + group < n ? column + group : 0;
    const auto* wp = reinterpret_cast<const unsigned char*>(weights[expert]) + size_t(feature) * (k / 2);
    const auto* sp = reinterpret_cast<const __nv_fp8_e4m3*>(scales[expert]) + size_t(feature) * (k / 16);
    const float global = globals[expert];
    for (int first = begin + blockIdx.y * 16; first < end; first += gridDim.y * 16) {
        const int r0 = first + group, r1 = r0 + 8;
        const int i0 = r0 < end ? (sorted_tokens ? sorted_tokens[r0] : r0) : 0;
        const int i1 = r1 < end ? (sorted_tokens ? sorted_tokens[r1] : r1) : 0;
        const auto* a0 = reinterpret_cast<const unsigned*>(input + size_t(i0) * k);
        const auto* a1 = reinterpret_cast<const unsigned*>(input + size_t(i1) * k);
        float d0=0, d1=0, d2=0, d3=0;
        for (unsigned base = 0; base < k; base += 16) {
            const float scale = float(sp[base / 16]);
            const unsigned off = base / 2 + thread;
            const unsigned b0 = ling_dequant_pair(wp[off], scale);
            const unsigned b1 = ling_dequant_pair(wp[off+4], scale);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0[off]), "r"(a1[off]), "r"(a0[off+4]), "r"(a1[off+4]), "r"(b0), "r"(b1));
        }
        const unsigned j = column + thread * 2;
        if (r0 < end && j < n) {
            output[size_t(r0)*n+j] = __float2bfloat16(d0 * global);
            if (j+1 < n) output[size_t(r0)*n+j+1] = __float2bfloat16(d1 * global);
        }
        if (r1 < end && j < n) {
            output[size_t(r1)*n+j] = __float2bfloat16(d2 * global);
            if (j+1 < n) output[size_t(r1)*n+j+1] = __float2bfloat16(d3 * global);
        }
    }
}
#else  // __HIP_PLATFORM_AMD__

// strix-hip (gfx1151): the same entry, arguments and numerics on
// __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32, after the BF16-row grouped
// expert tile in kernels/strix-hip/inkling-2-mini/nvfp4/inkling2_moe_gemm.cu.
// Each expert's weights are BF16(E2M1 * E4M3 scale) per element (exact, as on
// gb10) and the expert's FP32 global multiplies the accumulated dot product.
// Tile: 64 rows x 128 outputs, 256 threads as 4 (M) x 2 (N) warps of 16 x 64,
// K step 32, loads synchronous. Grid (ceil(n / 128), chunks, experts): a
// block walks its expert's rows in tiles of 64 strided by gridDim.y, like the
// gb10 kernel's 16-row loop. Launch geometry: ling_moe_a16.rs (cfg!(atlas_hip)).
// WMMA fragments (validated in kernels/strix-hip, w4a16_wmma_ref.hip):
//   A: lane l -> a[i] = A_s[m + (l & 15)][i];  B (N x K rows): b[k] = B_s[n + (l & 15)][k];
//   C: lane l, element e -> C[m + 2e + (l >> 4)][n + (l & 15)].
typedef __bf16 ling_v16bf __attribute__((ext_vector_type(16)));
typedef float ling_v8f __attribute__((ext_vector_type(8)));
#define LING_TM 64
#define LING_TN 128
#define LING_TK 32
#define LING_PITCH (LING_TK + 8)

__device__ __forceinline__ ling_v16bf ling_ld16(const __nv_bfloat16* p) {
    union { uint4 u[2]; ling_v16bf v; } x;
    x.u[0] = ((const uint4*)p)[0];
    x.u[1] = ((const uint4*)p)[1];
    return x.v;
}

__device__ __forceinline__ float ling_e4m3(unsigned int b) {
    const unsigned int s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 0x7u;
    float v;
    if (e == 0u) v = (float)m * 0.001953125f;
    else if (e == 15u && m == 7u) v = 0.0f;
    else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return s ? -v : v;
}

__device__ __constant__ float LING_E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

extern "C" __global__ void __launch_bounds__(256) ling_a16_grouped(
    const __nv_bfloat16* input, const unsigned long long* weights,
    const unsigned long long* scales, const float* globals,
    const int* sorted_tokens, const int* offsets, __nv_bfloat16* output,
    unsigned n, unsigned k) {
    const unsigned expert = blockIdx.z;
    const int begin = offsets[expert];
    const int count = offsets[expert + 1] - begin;
    if (static_cast<int>(blockIdx.y) * LING_TM >= count) return;
    const auto* wc = reinterpret_cast<const unsigned char*>(weights[expert]);
    const auto* ws = reinterpret_cast<const unsigned char*>(scales[expert]);
    const float global = globals[expert];
    __shared__ __align__(16) __nv_bfloat16 As[LING_TM][LING_PITCH];
    __shared__ __align__(16) __nv_bfloat16 Bs[LING_TN][LING_PITCH];
    __shared__ float lut[16];
    __shared__ int src[LING_TM];
    const unsigned n0 = blockIdx.x * LING_TN;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (tid < 16) lut[tid] = LING_E2M1[tid];
    const int wm = static_cast<int>(warp % 4) * 16, wn = static_cast<int>(warp / 4) * 64;

    for (int m0 = blockIdx.y * LING_TM; m0 < count; m0 += gridDim.y * LING_TM) {
        __syncthreads();  // the previous tile's readers of src / As / Bs are done
        for (int r = tid; r < LING_TM; r += 256)
            src[r] = m0 + r < count ? (sorted_tokens ? sorted_tokens[begin + m0 + r] : begin + m0 + r) : -1;
        __syncthreads();
        ling_v8f acc[4];
#pragma unroll
        for (int j = 0; j < 4; j++) acc[j] = ling_v8f{0, 0, 0, 0, 0, 0, 0, 0};
        for (unsigned k0 = 0; k0 < k; k0 += LING_TK) {
            // activations: 64 rows x 32 BF16 = 256 chunks of 16 bytes, one a thread
            {
                const int r = tid / 4, col = (tid % 4) * 8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (src[r] >= 0) v = *(const uint4*)(input + (unsigned long long)src[r] * k + k0 + col);
                *(uint4*)&As[r][col] = v;
            }
            // weights: thread t dequantises output row t / 2, half t % 2 (16 values, one E4M3 scale)
            {
                const unsigned r = tid / 2, h = tid % 2, f = n0 + r;
                unsigned pk[8];
                if (f < n) {
                    const float s = ling_e4m3(ws[(unsigned long long)f * (k / 16) + k0 / 16 + h]);
                    const uint2 q = *(const uint2*)(wc + (unsigned long long)f * (k / 2) + k0 / 2 + h * 8);
                    const unsigned w[2] = {q.x, q.y};
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const unsigned byte = (w[i / 4] >> (8 * (i % 4))) & 0xFF;
                        pk[i] = (unsigned)__bfloat16_as_ushort(__float2bfloat16(lut[byte & 0xF] * s)) |
                                ((unsigned)__bfloat16_as_ushort(__float2bfloat16(lut[byte >> 4] * s)) << 16);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; i++) pk[i] = 0u;
                }
                uint4* dst = (uint4*)&Bs[r][h * 16];
                dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
            }
            __syncthreads();
            if (m0 + wm < count) {
#pragma unroll
                for (int kk = 0; kk < LING_TK; kk += 16) {
                    const ling_v16bf a = ling_ld16(&As[wm + (lane & 15)][kk]);
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, ling_ld16(&Bs[wn + j * 16 + (lane & 15)][kk]),
                                                                             acc[j]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned c = n0 + wn + j * 16 + (lane & 15);
            if (c >= n) continue;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const int r = m0 + wm + 2 * e + static_cast<int>(lane >> 4);
                if (r < count) output[(unsigned long long)(begin + r) * n + c] = __float2bfloat16(acc[j][e] * global);
            }
        }
    }
}
#endif  // __HIP_PLATFORM_AMD__
