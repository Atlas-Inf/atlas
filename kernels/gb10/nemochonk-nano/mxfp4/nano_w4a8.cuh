// SPDX-License-Identifier: AGPL-3.0-only
// SM121 native W4A8 (MXFP8 E4M3 activations x checkpoint MXFP4 E2M1 weights)
// routed expert prefill, plus MSE-optimal NVFP4 weight quantization and
// on-the-fly NVFP4 -> MXFP8 conversion for W8A8 prefill without W4A4 loss.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include "../../common/mxfp8_act_quant.cuh"

namespace nano_w4a8 {

__device__ __forceinline__ float e2m1_val(unsigned c) {
    static constexpr float T[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = T[c & 7u];
    return (c & 8u) ? -v : v;
}

__device__ __forceinline__ float sq_relu_bf16(float x) {
    const float b = __bfloat162float(__float2bfloat16_rn(x));
    const float t_in = fmaxf(b, 0.f) * (1.f / 16.f);
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(t_in));
    const float z = 16.f * th;
    return __bfloat162float(__float2bfloat16_rn(z * z));
}

__device__ __forceinline__ void cp16_cg(unsigned int to, const void* from, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(to), "l"(from), "r"(valid ? 16u : 0u));
}

__device__ __forceinline__ void cp16_ca(unsigned int to, const void* from, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(to), "l"(from), "r"(valid ? 16u : 0u));
}

__device__ __forceinline__ void cp8_ca(unsigned int to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(to), "l"(from));
}

__device__ __forceinline__ void cp8_pred(unsigned int to, const void* from, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(to), "l"(from), "r"(valid ? 8u : 0u));
}

__device__ __forceinline__ void cp4_ca(unsigned int to, const void* from, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(to), "l"(from), "r"(valid ? 4u : 0u));
}

__device__ __forceinline__ unsigned int unpack_e2m1x4(unsigned int p) {
    const unsigned int u = __byte_perm(p, 0u, 0x4140u);
    return ((u & 0x000F000Fu) << 2) | ((u & 0x00F000F0u) << 6);
}

__device__ __forceinline__ void ld_pairs(unsigned int (&a)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(at));
}

__device__ __forceinline__ void ld_weights_e2m1(unsigned int& b0, unsigned int& b1, unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n16.x2.shared.b8x16.b4x16_p64 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(at));
    b0 <<= 2;
    b1 <<= 2;
}

__device__ __forceinline__ void mma_w4a8(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1"
        ".f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void mma_w4a8_sel(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned short a_byte, unsigned int sfb, unsigned short b_byte
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1"
        ".f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},"
        "{%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(a_byte), "h"((unsigned short)0),
          "r"(sfb), "h"(b_byte), "h"((unsigned short)0));
}

} // namespace nano_w4a8

// Per-group MSE-optimal NVFP4 weight quantizer searching the exact E4M3 scale grid.
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_quant_nvfp4_mse(
    const __nv_bfloat16* __restrict__ input,
    unsigned char* __restrict__ packed_out,
    unsigned char* __restrict__ scale_out,
    float scale2,
    unsigned int N,
    unsigned int K
) {
    const unsigned row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* row_in = input + (size_t)row * K;
    unsigned char* row_packed = packed_out + (size_t)row * (K / 2);
    unsigned char* row_scale = scale_out + (size_t)row * (K / 16);
    const float inv_scale2 = scale2 > 0.f ? 1.f / scale2 : 0.f;
    for (unsigned g = threadIdx.x; g < K / 16; g += blockDim.x) {
        float vals[16], amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = __bfloat162float(row_in[g * 16 + j]);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        if (amax == 0.f) {
            row_scale[g] = 0;
            *reinterpret_cast<uint2*>(row_packed + g * 8) = make_uint2(0u, 0u);
            continue;
        }
        const float raw_scale = amax * inv_scale2 / 6.f;
        const __nv_fp8_e4m3 base_sc(raw_scale);
        const int base_b = (int)*reinterpret_cast<const unsigned char*>(&base_sc);
        int best_b = base_b;
        float best_err = 1e30f;
        #pragma unroll
        for (int d = 0; d <= 6; ++d) {
            const int cand = base_b - d;
            if (cand <= 0) break;
            const unsigned char cb = (unsigned char)cand;
            const float eff = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&cb)) * scale2;
            const float inv = 1.f / eff;
            float err = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                const unsigned char p = __nv_cvt_float2_to_fp4x2(
                    make_float2(vals[j] * inv, vals[j + 1] * inv), __NV_E2M1, cudaRoundNearest);
                const float e0 = vals[j] - nano_w4a8::e2m1_val(p & 0xFu) * eff;
                const float e1 = vals[j + 1] - nano_w4a8::e2m1_val(p >> 4) * eff;
                err += e0 * e0 + e1 * e1;
            }
            if (err < best_err) { best_err = err; best_b = cand; }
        }
        const unsigned char fb = (unsigned char)best_b;
        row_scale[g] = fb;
        const float eff = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&fb)) * scale2;
        const float inv = 1.f / eff;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            row_packed[g * 8 + j / 2] = __nv_cvt_float2_to_fp4x2(
                make_float2(vals[j] * inv, vals[j + 1] * inv), __NV_E2M1, cudaRoundNearest);
        }
    }
}

// Convert NVFP4 weight [N, K/2] + row-major E4M3 scales [N, K/16] (global scale2)
// into MXFP8 [N, K] E4M3 + cuBLASLt-tiled UE8M0 scales [N, K/32] in a single pass.
// One thread per 32-element block (2 NVFP4 groups). K % 128 == 0, N % 128 == 0.
// Grid: (ceil(N * (K/32) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nano_nvfp4_to_mxfp8(
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ sf,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_lt_out,
    float scale2,
    unsigned int N,
    unsigned int K
) {
    const unsigned int inner = K >> 5; // K / 32 (multiple of 4)
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)N * inner) return;
    const unsigned int row = (unsigned int)(idx / inner);
    const unsigned int blk = (unsigned int)(idx % inner);

    const uint4 packed = reinterpret_cast<const uint4*>(w)[idx];
    const unsigned short sc2 = reinterpret_cast<const unsigned short*>(sf)[idx];
    const unsigned char s0b = (unsigned char)(sc2 & 0xFFu);
    const unsigned char s1b = (unsigned char)(sc2 >> 8);
    const float eff0 = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&s0b)) * scale2;
    const float eff1 = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&s1b)) * scale2;

    const unsigned int words[4] = {packed.x, packed.y, packed.z, packed.w};
    float v[32];
    float amax = 0.f;
    #pragma unroll
    for (int w_i = 0; w_i < 4; ++w_i) {
        const float eff = (w_i < 2) ? eff0 : eff1;
        const unsigned int word = words[w_i];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned int byte = (word >> (8 * b)) & 0xFFu;
            const float a0 = nano_w4a8::e2m1_val(byte & 0xFu) * eff;
            const float a1 = nano_w4a8::e2m1_val(byte >> 4) * eff;
            v[w_i * 8 + 2 * b] = a0;
            v[w_i * 8 + 2 * b + 1] = a1;
            amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
        }
    }
    const int e = mx_e8m0_exponent(amax);
    const float inv = mx_inv_scale(e);
    unsigned int out_w[8] = {};
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        out_w[i >> 2] |= (unsigned int)mx_e4m3(v[i], inv) << (8 * (i & 3));
    }
    uint4* dst = reinterpret_cast<uint4*>(q_out + (size_t)idx * 32u);
    dst[0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    dst[1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    sf_lt_out[mx_sf_offset(row, blk, inner)] = (unsigned char)(e + 127);
}

// Quantize BF16 [M, K] -> row-major E4M3 [M, K] + row-major UE8M0 [M, K/32].
// Grid: (ceil(M * (K/8) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nano_mxfp8_quant_rowmajor(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ q,
    unsigned char* __restrict__ sf,
    unsigned int M,
    unsigned int K
) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int per_row = K >> 3;
    const unsigned long long total = (unsigned long long)M * per_row;
    const bool live = t < total;
    const unsigned int r = live ? (unsigned int)(t / per_row) : 0u;
    const unsigned int c8 = live ? (unsigned int)(t % per_row) : 0u;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (live) raw = *reinterpret_cast<const uint4*>(x + (size_t)r * K + (size_t)c8 * 8u);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
    }
    uint2 packed;
    const unsigned char s = mx_quant8_quad(v, packed);
    if (!live) return;
    *reinterpret_cast<uint2*>(q + (size_t)r * K + (size_t)c8 * 8u) = packed;
    if ((c8 & 3u) == 0u) {
        sf[(size_t)r * (K >> 5) + (c8 >> 2)] = s;
    }
}

// Fused squared-ReLU activation + MXFP8 cuBLASLt-tiled activation quantization.
// Replaces nano_relu + mxfp8_quant_act_bf16 for dense FFN w2 and shared_experts w2.
// Grid: (ceil(M * (K/8) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nano_relu_mxfp8_quant_lt(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ q,
    unsigned char* __restrict__ sf,
    unsigned int M,
    unsigned int K
) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int per_row = K >> 3;
    const unsigned int inner = K >> 5;
    const unsigned long long total = (unsigned long long)M * per_row;
    const bool live = t < total;
    const unsigned int r = live ? (unsigned int)(t / per_row) : 0u;
    const unsigned int c8 = live ? (unsigned int)(t % per_row) : 0u;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (live) raw = *reinterpret_cast<const uint4*>(x + (size_t)r * K + (size_t)c8 * 8u);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        const float z0 = 16.f * tanhf(fmaxf(f.x, 0.f) * (1.f / 16.f));
        const float z1 = 16.f * tanhf(fmaxf(f.y, 0.f) * (1.f / 16.f));
        v[2 * j] = __bfloat162float(__float2bfloat16_rn(z0 * z0));
        v[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(z1 * z1));
    }
    uint2 packed;
    const unsigned char s = mx_quant8_quad(v, packed);
    if (!live) return;
    *reinterpret_cast<uint2*>(q + (size_t)r * K + (size_t)c8 * 8u) = packed;
    if ((c8 & 3u) == 0u) {
        sf[mx_sf_offset(r, c8 >> 2, inner)] = s;
    }
}

// SM121 native W4A8 grouped MXFP4 routed expert GEMM (op = 1: w1 + sq-ReLU -> MXFP8
// into contiguous sorted rows; op = 2: w2 from contiguous sorted rows -> scattered BF16).
// 256 threads (2 blocks/SM = 16 warps/SM), 3-deep 16-byte cp.async.cg ring on swizzled
// SMEM (39,424 B <= 48 KB), 3-instruction prmt E2M1 unpack (zero bank conflicts),
// and 1 MXFP8 block/warp coalesced epilogue. Grid: (N / 128, max_tiles(m), 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a8_tile(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    unsigned char* __restrict__ out_buf,
    unsigned int m,
    unsigned int N,
    unsigned int K,
    unsigned int op
) {
    using namespace nano_w4a8;
    constexpr unsigned int STAGES = 3u;
    struct W4A8Smem {
        unsigned char a[STAGES][128][64];   // 24,576 B (overlays ep[128][128] in op==1)
        unsigned char w[STAGES][128][32];   // 12,288 B
        unsigned char as[2][128][4];        //  1,024 B
        unsigned char ws[2][128][4];        //  1,024 B
        int tok[128];                       //    512 B
    };
    static_assert(sizeof(W4A8Smem) == 39424u, "fits 48 KB static SMEM for 2 blocks/SM");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    __shared__ __align__(16) W4A8Smem sm;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u;
    const unsigned int wm = warp & 1u, wn = warp >> 1;
    const unsigned int base = blockIdx.x * 128u;
    const unsigned int steps = K >> 6;      // K / 64 (12 for w1, 64 for w2)
    const unsigned int ks = K >> 5;         // K / 32 (24 for w1, 128 for w2)
    const unsigned int kh = K >> 1;         // K / 2

    if (tid < 128u) {
        sm.tok[tid] = (tid < count) ? ((op == 1u) ? (order[tid] / 10) : (int)(start + tid)) : 0;
    }
    __syncthreads();

    const unsigned char* ew = w_codes + (size_t)expert * N * kh + (size_t)base * kh;
    const unsigned char* es = w_sf + (size_t)expert * N * ks + (size_t)base * ks;

    auto swz4 = [](unsigned int r, unsigned int j) -> unsigned int { return j ^ ((r >> 1) & 3u); };
    auto swz2 = [](unsigned int r, unsigned int j) -> unsigned int { return j ^ ((r >> 2) & 1u); };

    auto issue = [&](unsigned int s, unsigned int buf) {
        if (s < steps) {
            const unsigned int ka = s * 64u;
            const unsigned int kw = s * 32u;
            // 128 * 4 = 512 16-byte activation copies (2 per thread).
            #pragma unroll
            for (unsigned int i = tid; i < 512u; i += 256u) {
                const unsigned int r = i >> 2, j = i & 3u;
                const bool valid = r < count;
                const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&sm.a[buf][r][16u * swz4(r, j)]);
                cp16_cg(dst, x_codes + (size_t)(valid ? sm.tok[r] : 0) * K + ka + 16u * j, valid);
            }
            // 128 * 2 = 256 16-byte weight copies (1 per thread, streaming bypass L1!).
            {
                const unsigned int col = tid >> 1, j = tid & 1u;
                const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&sm.w[buf][col][16u * swz2(col, j)]);
                cp16_cg(dst, ew + (size_t)col * kh + kw + 16u * j, true);
            }
            // 4-byte scale copies every 2 stages (128 K elements) into ping-pong sb = (s/2) & 1.
            if ((s & 1u) == 0u) {
                const unsigned int sb = (s >> 1) & 1u;
                const unsigned int so = (s >> 1) * 4u;
                if (tid < 128u) {
                    const bool valid = tid < count;
                    const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&sm.as[sb][tid][0]);
                    cp4_ca(dst, x_sf + (size_t)(valid ? sm.tok[tid] : 0) * ks + so, valid);
                } else {
                    const unsigned int col = tid - 128u;
                    const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&sm.ws[sb][col][0]);
                    cp4_ca(dst, es + (size_t)col * ks + so, true);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[4][4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.f;
        }
    }

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);

    issue(0u, 0u);
    issue(1u, 1u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s % STAGES;
        issue(s + 2u, (s + 2u) % STAGES);
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();

        const unsigned int sb = (s >> 1) & 1u;
        #pragma unroll
        for (unsigned int kk = 0u; kk < 2u && sets > 0u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
            const unsigned int sk = 2u * (s & 1u) + kk;
            unsigned int b0[4], b1[4], sfb[4];
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                const unsigned int nc = wn * 32u + j * 8u + q;
                const unsigned char* wp = &sm.w[buf][nc][16u * swz2(nc, kk)];
                const unsigned int p0 = *reinterpret_cast<const unsigned short*>(wp + 2u * c);
                const unsigned int p1 = *reinterpret_cast<const unsigned short*>(wp + 8u + 2u * c);
                b0[j] = unpack_e2m1x4(p0);
                b1[j] = unpack_e2m1x4(p1);
                sfb[j] = (unsigned int)sm.ws[sb][nc][sk];
            }
            #pragma unroll
            for (unsigned int mt = 0u; mt < 4u; ++mt) {
                if (mt < sets) {
                    const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                    const unsigned int a_addr = (unsigned int)__cvta_generic_to_shared(
                        &sm.a[buf][rl][16u * swz4(rl, (lane >> 4) ? j1 : j0)]);
                    unsigned int a[4];
                    ld_pairs(a, a_addr);
                    const unsigned int sfa = (unsigned int)sm.as[sb][wm * 64u + mt * 16u + q + 8u * (c & 1u)][sk];
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j) {
                        mma_w4a8(acc[mt][j], a, b0[j], b1[j], sfa, sfb[j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    if (op == 1u) {
        __syncthreads();
        unsigned char* ep = &sm.a[0][0][0];
        unsigned char* out_sf = out_buf + (size_t)m * 10u * N;
        const unsigned int sf_stride = N >> 5;
        // Each warp (wm, wn) owns 64 rows x 32 contiguous cols = 1 exact MXFP8 block.
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                float v[8], amax = 0.f;
                if (lr < count) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v0 = sq_relu_bf16(acc[mt][j][2 * h]);
                        const float v1 = sq_relu_bf16(acc[mt][j][2 * h + 1]);
                        v[2 * j] = v0;
                        v[2 * j + 1] = v1;
                        amax = fmaxf(amax, fmaxf(v0, v1));
                    }
                }
                const int e = mx_quad_exponent(amax);
                const float inv = mx_inv_scale(e);
                if (lr < count) {
                    unsigned char* row_ep = ep + lr * 128u + wn * 32u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        row_ep[8 * j + 2 * c] = mx_e4m3(v[2 * j], inv);
                        row_ep[8 * j + 2 * c + 1] = mx_e4m3(v[2 * j + 1], inv);
                    }
                    if (c == 0u) {
                        out_sf[(size_t)(start + lr) * sf_stride + (base >> 5) + wn] =
                            (unsigned char)(e + 127);
                    }
                }
            }
        }
        __syncthreads();
        const unsigned int total_u4 = count * 8u;
        for (unsigned int idx = tid; idx < total_u4; idx += 256u) {
            const unsigned int lr = idx >> 3;
            const unsigned int c16 = (idx & 7u) * 16u;
            *reinterpret_cast<uint4*>(out_buf + (size_t)(start + lr) * N + base + c16) =
                *reinterpret_cast<const uint4*>(ep + lr * 128u + c16);
        }
        return;
    }

    if (sets == 0u) return;
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out_buf);
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const unsigned int r0 = wm * 64u + mt * 16u + q;
        const unsigned int r1 = r0 + 8u;
        const unsigned int out0 = (r0 < count) ? (unsigned int)order[r0] : 0u;
        const unsigned int out1 = (r1 < count) ? (unsigned int)order[r1] : 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int col = base + wn * 32u + j * 8u + 2u * c;
            if (r0 < count) {
                *reinterpret_cast<__nv_bfloat162*>(y + (size_t)out0 * N + col) =
                    __floats2bfloat162_rn(acc[mt][j][0], acc[mt][j][1]);
            }
            if (r1 < count) {
                *reinterpret_cast<__nv_bfloat162*>(y + (size_t)out1 * N + col) =
                    __floats2bfloat162_rn(acc[mt][j][2], acc[mt][j][3]);
            }
        }
    }
}

// Long-K (w2: K=4096, N=768) 4-step 64B-coalesced W4A8 down projection (84% GB10 DRAM roofline).
// Grid: (N / 128, max_tiles(m), 1), Block: (128, 1, 1), Static SMEM = 49,152 B (2 blocks/SM).
extern "C" __global__ void __launch_bounds__(128, 2) nano_w4a8_down(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    __nv_bfloat16* __restrict__ y,
    unsigned int N,
    unsigned int K
) {
    using namespace nano_w4a8;
    constexpr unsigned int STAGE = 4u, SUB = 2u, SCALES = 32u;
    constexpr unsigned int W_STEP = 128u * 32u, W_SET = STAGE * W_STEP;
    constexpr unsigned int A_STEP = 128u * 32u, A_SET = SUB * A_STEP;
    constexpr unsigned int A_AT = 2u * W_SET, TOTAL_SM = A_AT + 2u * A_SET;

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    __shared__ __align__(16) unsigned char sm[TOTAL_SM];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm);
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u, half = warp & 1u, group = warp >> 1;
    const unsigned int base = blockIdx.x * 128u;
    const unsigned int steps = K >> 5, stages = steps / STAGE, total = stages * (STAGE / SUB);
    const unsigned int blocks = (steps + SCALES - 1u) / SCALES;

    const unsigned char* ew = w_codes + (size_t)expert * N * (K >> 1) + (size_t)base * (K >> 1);
    const unsigned char* es = w_sf + (size_t)expert * N * steps + (size_t)base * steps;

    auto weights_in = [&](unsigned int st, unsigned int quarter) {
        const unsigned int to = sm_at + (st & 1u) * W_SET;
        #pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            const unsigned int piece = (quarter * 4u + j) * 128u + tid;
            const unsigned int row = piece >> 3, at = piece & 7u;
            cp8_ca(to + (at >> 1) * W_STEP + row * 32u + (at & 1u) * 16u,
                   ew + (size_t)row * (K >> 1) + (size_t)st * 64u + at * 8u);
        }
    };
    auto pairs_in = [&](unsigned int u) {
        const unsigned int to = sm_at + A_AT + (u & 1u) * A_SET;
        const unsigned int at = tid & 3u, k_off = u * 64u + at * 16u;
        #pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            const unsigned int pair = j * 32u + (tid >> 2);
            const bool valid = pair < count;
            cp16_ca(to + (at >> 1) * A_STEP + pair * 32u + (at & 1u) * 16u,
                    x_codes + (size_t)(start + (valid ? pair : 0u)) * K + k_off, valid);
        }
    };
    auto scales_in = [&](unsigned int sb) {
        const unsigned int to = sm_at + (sb & 1u) * W_SET;
        const unsigned int at = tid & 3u, step = sb * SCALES + at * 8u;
        if (step >= steps) return;
        #pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            const unsigned int row = j * 32u + (tid >> 2);
            cp8_ca(to + at * W_STEP + row * 32u + 8u, es + (size_t)row * steps + step);
        }
        #pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            const unsigned int pair = j * 32u + (tid >> 2);
            const bool valid = pair < count;
            cp8_pred(to + at * W_STEP + pair * 32u + 24u,
                     x_sf + (size_t)(start + (valid ? pair : 0u)) * steps + step, valid);
        }
    };

    const unsigned int here = (count > group * 64u) ? (count - group * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);
    const unsigned int a_from = sm_at + A_AT
        + (group * 64u + (lane & 7u) + 8u * ((lane >> 3) & 1u)) * 32u + 16u * (lane >> 4);
    const unsigned int w_from = sm_at + (half * 64u + (lane & 7u)) * 32u + 16u * ((lane >> 3) & 1u);
    const unsigned int ws_from = (half * 64u + g) * 32u + 8u;
    const unsigned int as_pair = group * 64u + g + 8u * (lane & 1u);

    float acc[4][8][4];
    #pragma unroll
    for (int p = 0; p < 4; ++p)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[p][c][0] = acc[p][c][1] = acc[p][c][2] = acc[p][c][3] = 0.f;

    weights_in(0u, 0u);
    weights_in(0u, 1u);
    pairs_in(0u);
    scales_in(0u);
    asm volatile("cp.async.commit_group;\n" ::);

    for (unsigned int u = 0u; u < total; ++u) {
        const unsigned int st = u >> 1, sub = u & 1u;
        if (st + 1u < stages) weights_in(st + 1u, sub);
        if (u + 1u < total) pairs_in(u + 1u);
        const unsigned int sb = (u * SUB) / SCALES;
        if ((u * SUB) % SCALES == 0u && sb + 1u < blocks) scales_in(sb + 1u);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();

        const unsigned int w_set = (st & 1u) * W_SET, a_set = (u & 1u) * A_SET, s_set = (sb & 1u) * W_SET;
        #pragma unroll
        for (unsigned int k2 = 0u; k2 < SUB && sets > 0u; ++k2) {
            const unsigned int k = sub * SUB + k2;
            const unsigned int in_block = (u * SUB + k2) & (SCALES - 1u);
            const unsigned int scale_off = s_set + (in_block >> 3) * W_STEP + (in_block & 4u);
            const unsigned short byte_sel = (unsigned short)(in_block & 3u);
            unsigned int b[8][2], sfb[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                ld_weights_e2m1(b[c][0], b[c][1], w_from + w_set + k * W_STEP + c * 8u * 32u);
                sfb[c] = *reinterpret_cast<const unsigned int*>(sm + scale_off + ws_from + c * 8u * 32u);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if ((unsigned int)p < sets) {
                    unsigned int a[4];
                    ld_pairs(a, a_from + a_set + k2 * A_STEP + p * 16u * 32u);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(
                        sm + scale_off + (as_pair + p * 16u) * 32u + 24u);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                        mma_w4a8_sel(acc[p][c], a, b[c][0], b[c][1], sfa, byte_sel, sfb[c], byte_sel);
                }
            }
        }
        __syncthreads();
    }

    if (sets == 0u) return;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const unsigned int r0 = group * 64u + p * 16u + g, r1 = r0 + 8u;
        const unsigned int out0 = (r0 < count) ? (unsigned int)order[r0] : 0u;
        const unsigned int out1 = (r1 < count) ? (unsigned int)order[r1] : 0u;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const unsigned int col = base + half * 64u + c * 8u + 2u * t;
            if (r0 < count)
                *reinterpret_cast<__nv_bfloat162*>(y + (size_t)out0 * N + col) =
                    __floats2bfloat162_rn(acc[p][c][0], acc[p][c][1]);
            if (r1 < count)
                *reinterpret_cast<__nv_bfloat162*>(y + (size_t)out1 * N + col) =
                    __floats2bfloat162_rn(acc[p][c][2], acc[p][c][3]);
        }
    }
}
