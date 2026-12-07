// SPDX-License-Identifier: AGPL-3.0-only

#include <cuda_bf16.h>

#define BLOCK_SIZE 256
#define N_PER_BLOCK 4
#define WARP_SIZE 32
#define FP8_BLOCK 128

__device__ __forceinline__ float atlas_e4m3_to_f32(unsigned char bits) {
    const unsigned int sign = bits >> 7;
    const unsigned int exponent = (bits >> 3) & 0x0fu;
    const unsigned int mantissa = bits & 0x07u;
    float value;
    if (exponent == 0u) {
        value = (float)mantissa * 0.001953125f;
    } else if (exponent == 15u && mantissa == 7u) {
        value = 0.0f;
    } else {
        value = __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20));
    }
    return sign ? -value : value;
}

#if defined(__HIP_PLATFORM_AMD__)
typedef unsigned int w8bm_u4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w8bm_ld_nt(const uint4* p) {
    const w8bm_u4 v = __builtin_nontemporal_load(reinterpret_cast<const w8bm_u4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w8bm_unpack4(
    unsigned int b0, unsigned int b1, const unsigned short* __restrict__ s_fp8_bf16,
    unsigned int (&w)[4]) {
    w[0] = (unsigned int)s_fp8_bf16[b0 & 0xFFu]         | ((unsigned int)s_fp8_bf16[(b0 >> 8) & 0xFFu] << 16);
    w[1] = (unsigned int)s_fp8_bf16[(b0 >> 16) & 0xFFu] | ((unsigned int)s_fp8_bf16[(b0 >> 24) & 0xFFu] << 16);
    w[2] = (unsigned int)s_fp8_bf16[b1 & 0xFFu]         | ((unsigned int)s_fp8_bf16[(b1 >> 8) & 0xFFu] << 16);
    w[3] = (unsigned int)s_fp8_bf16[(b1 >> 16) & 0xFFu] | ((unsigned int)s_fp8_bf16[(b1 >> 24) & 0xFFu] << 16);
}
__device__ __forceinline__ float w8bm_dot8_zero(
    unsigned int w0, unsigned int w1, unsigned int w2, unsigned int w3, uint4 a) {
    float acc = 0.0f;
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.x), "v"(w0));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.y), "v"(w1));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.z), "v"(w2));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a.w), "v"(w3));
    return acc;
}
#else
__device__ __forceinline__ float atlas_bf16_bits_to_f32(unsigned int bits) {
    return __uint_as_float(bits << 16);
}
#endif

template <int MAX_M, int VLANES = 1>
__device__ __forceinline__ void w8a16_gemv_batchm_impl(
    const __nv_bfloat16* __restrict__ A,
    const unsigned char* __restrict__ B,
    const float* __restrict__ block_scale,
    __nv_bfloat16* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int lanes_per_out = BLOCK_SIZE / (N_PER_BLOCK * VLANES);
    const unsigned int local_out = threadIdx.x / lanes_per_out;
    const unsigned int lane = threadIdx.x % lanes_per_out;
    const unsigned int n = blockIdx.x * (N_PER_BLOCK * VLANES) + local_out;
    const bool valid_n = n < N;
    const unsigned int k16_count = K / 16u;
    const unsigned int k16_stride = lanes_per_out * VLANES;
    const unsigned int k_blocks = (K + FP8_BLOCK - 1u) / FP8_BLOCK;
    const unsigned int n_block = n / FP8_BLOCK;
    const uint4* B_vec = reinterpret_cast<const uint4*>(B + (unsigned long long)n * K);

#if defined(__HIP_PLATFORM_AMD__)
    // Wave 25 (gfx1151): exact E4M3->BF16 LUT (0.5 KB) + compact 8 KB half-slab
    // s_a[MAX_M][64] + hoisted unpack + v_dot2_f32_bf16 + factored block scale +
    // nontemporal B loads + compile-time-unrolled constant-t rows.
    // Mutually bit-identical across w8a16_gemv (M=1), batch4, batch8, and vl2_n2.
    __shared__ unsigned short s_fp8_bf16[256];
    s_fp8_bf16[threadIdx.x] =
        __bfloat16_as_ushort(__float2bfloat16(atlas_e4m3_to_f32((unsigned char)threadIdx.x)));
    __syncthreads();

    float acc[MAX_M];
    #pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;
    float acc2[MAX_M];
    #pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc2[r] = 0.0f;

    if constexpr (MAX_M <= 8 && VLANES == 1) {
        __shared__ uint4 s_a[MAX_M][64];
        if (M == 1u) {
            if (valid_n) {
                const uint4* Ap = reinterpret_cast<const uint4*>(A);
                for (unsigned int k16 = lane; k16 < k16_count; k16 += 64u) {
                    const float sc = block_scale[n_block * k_blocks + (k16 * 16u) / FP8_BLOCK];
                    const uint4 bv = w8bm_ld_nt(B_vec + k16);
                    unsigned int w0[4], w1[4];
                    w8bm_unpack4(bv.x, bv.y, s_fp8_bf16, w0);
                    w8bm_unpack4(bv.z, bv.w, s_fp8_bf16, w1);
                    acc[0] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], Ap[k16 * 2u]), sc, acc[0]);
                    acc[0] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], Ap[k16 * 2u + 1u]), sc, acc[0]);
                }
            }
        } else {
            for (unsigned int k16_base = 0; k16_base < k16_count; k16_base += 64u) {
                const unsigned int k16 = k16_base + lane;
                const bool ok = valid_n && k16 < k16_count;
                const uint4 bv = ok ? w8bm_ld_nt(B_vec + k16) : make_uint4(0u, 0u, 0u, 0u);
                const float sc = ok ? block_scale[n_block * k_blocks + (k16 * 16u) / FP8_BLOCK] : 0.0f;
                for (unsigned int i = threadIdx.x; i < M * 64u; i += BLOCK_SIZE) {
                    const unsigned int r = i >> 6, l = i & 63u;
                    if (k16_base + l < k16_count) {
                        s_a[r][l] = reinterpret_cast<const uint4*>(
                            A + (unsigned long long)r * K)[(k16_base + l) * 2u];
                    }
                }
                __syncthreads();
                if (ok) {
                    unsigned int w0[4];
                    w8bm_unpack4(bv.x, bv.y, s_fp8_bf16, w0);
                    if (M == 2u) {
                        acc[0] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], s_a[0][lane]), sc, acc[0]);
                        acc[1] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], s_a[1][lane]), sc, acc[1]);
                    } else if (M == 4u) {
                        if constexpr (MAX_M >= 4) {
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                acc[r] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], s_a[r][lane]), sc, acc[r]);
                        }
                    } else if (M == 8u) {
                        if constexpr (MAX_M >= 8) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                acc[r] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], s_a[r][lane]), sc, acc[r]);
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < MAX_M; ++r)
                            if ((unsigned int)r < M)
                                acc[r] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], s_a[r][lane]), sc, acc[r]);
                    }
                }
                __syncthreads();
                for (unsigned int i = threadIdx.x; i < M * 64u; i += BLOCK_SIZE) {
                    const unsigned int r = i >> 6, l = i & 63u;
                    if (k16_base + l < k16_count) {
                        s_a[r][l] = reinterpret_cast<const uint4*>(
                            A + (unsigned long long)r * K)[(k16_base + l) * 2u + 1u];
                    }
                }
                __syncthreads();
                if (ok) {
                    unsigned int w1[4];
                    w8bm_unpack4(bv.z, bv.w, s_fp8_bf16, w1);
                    if (M == 2u) {
                        acc[0] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], s_a[0][lane]), sc, acc[0]);
                        acc[1] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], s_a[1][lane]), sc, acc[1]);
                    } else if (M == 4u) {
                        if constexpr (MAX_M >= 4) {
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                acc[r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], s_a[r][lane]), sc, acc[r]);
                        }
                    } else if (M == 8u) {
                        if constexpr (MAX_M >= 8) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                acc[r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], s_a[r][lane]), sc, acc[r]);
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < MAX_M; ++r)
                            if ((unsigned int)r < M)
                                acc[r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], s_a[r][lane]), sc, acc[r]);
                    }
                }
                __syncthreads();
            }
        }
    } else if constexpr (MAX_M <= 8 && VLANES == 2) {
        __shared__ uint4 s_a[MAX_M][64];
        const bool staged = M > 1u;
        for (unsigned int k16_base = 0; k16_base < k16_count; k16_base += 64u) {
            const unsigned int k16 = k16_base + lane;
            const unsigned int k2 = k16 + 32u;
            const bool ok1 = valid_n && k16 < k16_count;
            const bool ok2 = valid_n && k2 < k16_count;
            const uint4 bv1 = ok1 ? w8bm_ld_nt(B_vec + k16) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 bv2 = ok2 ? w8bm_ld_nt(B_vec + k2) : make_uint4(0u, 0u, 0u, 0u);
            const float sc1 = ok1 ? block_scale[n_block * k_blocks + (k16 * 16u) / FP8_BLOCK] : 0.0f;
            const float sc2 = ok2 ? block_scale[n_block * k_blocks + (k2 * 16u) / FP8_BLOCK] : 0.0f;
            if (staged) {
                for (unsigned int i = threadIdx.x; i < M * 64u; i += BLOCK_SIZE) {
                    const unsigned int r = i >> 6, l = i & 63u;
                    if (k16_base + l < k16_count) {
                        s_a[r][l] = reinterpret_cast<const uint4*>(
                            A + (unsigned long long)r * K)[(k16_base + l) * 2u];
                    }
                }
                __syncthreads();
            }
            if (ok1) {
                unsigned int w0[4];
                w8bm_unpack4(bv1.x, bv1.y, s_fp8_bf16, w0);
                #pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k16 * 2u];
                        acc[r] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], av), sc1, acc[r]);
                    }
                }
            }
            if (ok2) {
                unsigned int w0[4];
                w8bm_unpack4(bv2.x, bv2.y, s_fp8_bf16, w0);
                #pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane + 32u]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k2 * 2u];
                        acc2[r] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], av), sc2, acc2[r]);
                    }
                }
            }
            if (staged) {
                __syncthreads();
                for (unsigned int i = threadIdx.x; i < M * 64u; i += BLOCK_SIZE) {
                    const unsigned int r = i >> 6, l = i & 63u;
                    if (k16_base + l < k16_count) {
                        s_a[r][l] = reinterpret_cast<const uint4*>(
                            A + (unsigned long long)r * K)[(k16_base + l) * 2u + 1u];
                    }
                }
                __syncthreads();
            }
            if (ok1) {
                unsigned int w1[4];
                w8bm_unpack4(bv1.z, bv1.w, s_fp8_bf16, w1);
                #pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k16 * 2u + 1u];
                        acc[r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], av), sc1, acc[r]);
                    }
                }
            }
            if (ok2) {
                unsigned int w1[4];
                w8bm_unpack4(bv2.z, bv2.w, s_fp8_bf16, w1);
                #pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane + 32u]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k2 * 2u + 1u];
                        acc2[r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], av), sc2, acc2[r]);
                    }
                }
            }
            if (staged) __syncthreads();
        }
    } else if (valid_n) {
        for (unsigned int k16 = lane; k16 < k16_count; k16 += k16_stride) {
            const float sc = block_scale[n_block * k_blocks + (k16 * 16u) / FP8_BLOCK];
            const uint4 bv = w8bm_ld_nt(B_vec + k16);
            unsigned int w0[4], w1[4];
            w8bm_unpack4(bv.x, bv.y, s_fp8_bf16, w0);
            w8bm_unpack4(bv.z, bv.w, s_fp8_bf16, w1);
            #pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if ((unsigned int)r < M) {
                    const uint4* Ar = reinterpret_cast<const uint4*>(A + (unsigned long long)r * K);
                    acc[r] = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], Ar[k16 * 2u]), sc, acc[r]);
                    acc[r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], Ar[k16 * 2u + 1u]), sc, acc[r]);
                }
            }
        }
    }
#else
    __shared__ float e4m3_lut[256];
    e4m3_lut[threadIdx.x] = atlas_e4m3_to_f32((unsigned char)threadIdx.x);
    __syncthreads();

    float acc[MAX_M];
    #pragma unroll
    for (int row_index = 0; row_index < MAX_M; ++row_index)
        acc[row_index] = 0.0f;

    float acc2[MAX_M];
    #pragma unroll
    for (int row_index = 0; row_index < MAX_M; ++row_index)
        acc2[row_index] = 0.0f;

    if (valid_n) {
        for (unsigned int k16 = lane; k16 < k16_count; k16 += k16_stride) {
            const float scale = block_scale[n_block * k_blocks + (k16 * 16u) / FP8_BLOCK];
            const uint4 packed_weights = B_vec[k16];
            const unsigned int weight_words[4] = {
                packed_weights.x, packed_weights.y, packed_weights.z, packed_weights.w
            };
            float weights[16];
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                const unsigned int packed = weight_words[word];
                weights[word * 4] = e4m3_lut[packed & 0xffu] * scale;
                weights[word * 4 + 1] = e4m3_lut[(packed >> 8) & 0xffu] * scale;
                weights[word * 4 + 2] = e4m3_lut[(packed >> 16) & 0xffu] * scale;
                weights[word * 4 + 3] = e4m3_lut[packed >> 24] * scale;
            }
            #pragma unroll
            for (int row_index = 0; row_index < MAX_M; ++row_index) {
                if ((unsigned int)row_index >= M) continue;
                const __nv_bfloat16* row = A + (unsigned long long)row_index * K;
                const uint4 lo = reinterpret_cast<const uint4*>(row)[k16 * 2];
                const uint4 hi = reinterpret_cast<const uint4*>(row)[k16 * 2 + 1];
                const unsigned int aw[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    acc[row_index] +=
                        atlas_bf16_bits_to_f32(aw[pair] & 0xffffu) * weights[pair * 2]
                        + atlas_bf16_bits_to_f32(aw[pair] >> 16) * weights[pair * 2 + 1];
                }
            }
        }
    }
#endif

    if (VLANES == 2) {
        #pragma unroll
        for (int row_index = 0; row_index < MAX_M; ++row_index) {
            if ((unsigned int)row_index >= M) continue;
            float v0 = acc[row_index];
            float v1 = acc2[row_index];
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                v0 += __shfl_down_sync(0xffffffffu, v0, offset);
                v1 += __shfl_down_sync(0xffffffffu, v1, offset);
            }
            if (valid_n && lane == 0) {
                C[(unsigned long long)row_index * N + n] = __float2bfloat16(v0 + v1);
            }
        }
        return;
    }
    __shared__ float partial[MAX_M][N_PER_BLOCK * 2];
    const unsigned int warp_lane = lane % WARP_SIZE;
    const unsigned int warp_in_out = lane / WARP_SIZE;
    #pragma unroll
    for (int row_index = 0; row_index < MAX_M; ++row_index) {
        if ((unsigned int)row_index >= M) continue;
        float value = acc[row_index];
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, offset);
        if (warp_lane == 0)
            partial[row_index][local_out * 2 + warp_in_out] = value;
    }
    __syncthreads();

    if (valid_n && lane == 0) {
        #pragma unroll
        for (int row_index = 0; row_index < MAX_M; ++row_index) {
            if ((unsigned int)row_index < M)
                C[(unsigned long long)row_index * N + n] = __float2bfloat16(
                    partial[row_index][local_out * 2]
                    + partial[row_index][local_out * 2 + 1]);
        }
    }
}

extern "C" __global__ void w8a16_gemv_batch4(
    const __nv_bfloat16* A,
    const unsigned char* B,
    const float* block_scale,
    __nv_bfloat16* C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    w8a16_gemv_batchm_impl<4>(A, B, block_scale, C, M, N, K);
}

extern "C" __global__ void w8a16_gemv_batch8(
    const __nv_bfloat16* A,
    const unsigned char* B,
    const float* block_scale,
    __nv_bfloat16* C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    w8a16_gemv_batchm_impl<8>(A, B, block_scale, C, M, N, K);
}

extern "C" __global__ void w8a16_gemv_batch16(
    const __nv_bfloat16* A,
    const unsigned char* B,
    const float* block_scale,
    __nv_bfloat16* C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    w8a16_gemv_batchm_impl<16>(A, B, block_scale, C, M, N, K);
}

extern "C" __global__ void w8a16_gemv_batch8_dyn_vl2(
    const __nv_bfloat16* A,
    const unsigned char* B,
    const float* block_scale,
    __nv_bfloat16* C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    w8a16_gemv_batchm_impl<8, 2>(A, B, block_scale, C, M, N, K);
}

// N2 variant: 32 physical threads serve TWO outputs (n0, n1) across 2 virtual
// lanes (p and p+32); block covers 16 outputs, grid is ceil(N/16).
// Wave 25: compact 8 KB half-slab LDS s_a[8][64] + s_fp8_bf16[256] +
// v_dot2_f32_bf16 + factored block scale + nontemporal B loads (eliminates
// the 64-float weight register arrays; 1.70x vs orig batch8 on 503 MB qkvz,
// 1.51x on 252 MB out_proj; bit-identical to w8a16_gemv / batch4 / batch8).
extern "C" __global__ void __launch_bounds__(256) w8a16_gemv_batch8_dyn_vl2_n2(
    const __nv_bfloat16* A,
    const unsigned char* B,
    const float* block_scale,
    __nv_bfloat16* C,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int local_out = threadIdx.x / 32u;
    const unsigned int lane = threadIdx.x % 32u;
    const unsigned int n0 = blockIdx.x * 16u + local_out * 2u;
    const unsigned int n1 = n0 + 1u;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;
    const unsigned int k16_count = K / 16u;
    const unsigned int k_blocks = (K + FP8_BLOCK - 1u) / FP8_BLOCK;
    const unsigned int nb0 = n0 / FP8_BLOCK, nb1 = n1 / FP8_BLOCK;
    const uint4* B0_vec = reinterpret_cast<const uint4*>(B + (unsigned long long)n0 * K);
    const uint4* B1_vec = reinterpret_cast<const uint4*>(B + (unsigned long long)n1 * K);

    float acc[2][8] = {};
    float acc_b[2][8] = {};

#if defined(__HIP_PLATFORM_AMD__)
    __shared__ unsigned short s_fp8_bf16[256];
    s_fp8_bf16[threadIdx.x] =
        __bfloat16_as_ushort(__float2bfloat16(atlas_e4m3_to_f32((unsigned char)threadIdx.x)));
    __syncthreads();

    const bool staged = M > 1u;
    __shared__ uint4 s_a[8][64];

    for (unsigned int k16_base = 0; k16_base < k16_count; k16_base += 64u) {
        const unsigned int k16 = k16_base + lane;
        const unsigned int k2 = k16 + 32u;
        const bool k1v = k16 < k16_count;
        const bool k2v = k2 < k16_count;
        const float sc0  = (v0 && k1v) ? block_scale[nb0 * k_blocks + (k16 * 16u) / FP8_BLOCK] : 0.0f;
        const float sc1  = (v1 && k1v) ? block_scale[nb1 * k_blocks + (k16 * 16u) / FP8_BLOCK] : 0.0f;
        const float sc20 = (v0 && k2v) ? block_scale[nb0 * k_blocks + (k2 * 16u) / FP8_BLOCK] : 0.0f;
        const float sc21 = (v1 && k2v) ? block_scale[nb1 * k_blocks + (k2 * 16u) / FP8_BLOCK] : 0.0f;
        const uint4 p0 = (v0 && k1v) ? w8bm_ld_nt(B0_vec + k16) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p1 = (v1 && k1v) ? w8bm_ld_nt(B1_vec + k16) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q0 = (v0 && k2v) ? w8bm_ld_nt(B0_vec + k2) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q1 = (v1 && k2v) ? w8bm_ld_nt(B1_vec + k2) : make_uint4(0u, 0u, 0u, 0u);

        if (staged) {
            for (unsigned int i = threadIdx.x; i < M * 64u; i += BLOCK_SIZE) {
                const unsigned int r = i >> 6, l = i & 63u;
                if (k16_base + l < k16_count) {
                    s_a[r][l] = reinterpret_cast<const uint4*>(
                        A + (unsigned long long)r * K)[(k16_base + l) * 2u];
                }
            }
            __syncthreads();
        }
        if (k1v) {
            unsigned int w0[4], w1[4];
            w8bm_unpack4(p0.x, p0.y, s_fp8_bf16, w0);
            w8bm_unpack4(p1.x, p1.y, s_fp8_bf16, w1);
            if (M == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint4 av = s_a[r][lane];
                    acc[0][r]   = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], av), sc0, acc[0][r]);
                    acc_b[0][r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], av), sc1, acc_b[0][r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k16 * 2u];
                        acc[0][r]   = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], av), sc0, acc[0][r]);
                        acc_b[0][r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], av), sc1, acc_b[0][r]);
                    }
                }
            }
        }
        if (k2v) {
            unsigned int u0[4], u1[4];
            w8bm_unpack4(q0.x, q0.y, s_fp8_bf16, u0);
            w8bm_unpack4(q1.x, q1.y, s_fp8_bf16, u1);
            if (M == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint4 av = s_a[r][lane + 32u];
                    acc[1][r]   = fmaf(w8bm_dot8_zero(u0[0], u0[1], u0[2], u0[3], av), sc20, acc[1][r]);
                    acc_b[1][r] = fmaf(w8bm_dot8_zero(u1[0], u1[1], u1[2], u1[3], av), sc21, acc_b[1][r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane + 32u]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k2 * 2u];
                        acc[1][r]   = fmaf(w8bm_dot8_zero(u0[0], u0[1], u0[2], u0[3], av), sc20, acc[1][r]);
                        acc_b[1][r] = fmaf(w8bm_dot8_zero(u1[0], u1[1], u1[2], u1[3], av), sc21, acc_b[1][r]);
                    }
                }
            }
        }
        if (staged) {
            __syncthreads();
            for (unsigned int i = threadIdx.x; i < M * 64u; i += BLOCK_SIZE) {
                const unsigned int r = i >> 6, l = i & 63u;
                if (k16_base + l < k16_count) {
                    s_a[r][l] = reinterpret_cast<const uint4*>(
                        A + (unsigned long long)r * K)[(k16_base + l) * 2u + 1u];
                }
            }
            __syncthreads();
        }
        if (k1v) {
            unsigned int w0[4], w1[4];
            w8bm_unpack4(p0.z, p0.w, s_fp8_bf16, w0);
            w8bm_unpack4(p1.z, p1.w, s_fp8_bf16, w1);
            if (M == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint4 av = s_a[r][lane];
                    acc[0][r]   = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], av), sc0, acc[0][r]);
                    acc_b[0][r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], av), sc1, acc_b[0][r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k16 * 2u + 1u];
                        acc[0][r]   = fmaf(w8bm_dot8_zero(w0[0], w0[1], w0[2], w0[3], av), sc0, acc[0][r]);
                        acc_b[0][r] = fmaf(w8bm_dot8_zero(w1[0], w1[1], w1[2], w1[3], av), sc1, acc_b[0][r]);
                    }
                }
            }
        }
        if (k2v) {
            unsigned int u0[4], u1[4];
            w8bm_unpack4(q0.z, q0.w, s_fp8_bf16, u0);
            w8bm_unpack4(q1.z, q1.w, s_fp8_bf16, u1);
            if (M == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint4 av = s_a[r][lane + 32u];
                    acc[1][r]   = fmaf(w8bm_dot8_zero(u0[0], u0[1], u0[2], u0[3], av), sc20, acc[1][r]);
                    acc_b[1][r] = fmaf(w8bm_dot8_zero(u1[0], u1[1], u1[2], u1[3], av), sc21, acc_b[1][r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < M) {
                        const uint4 av = staged ? s_a[r][lane + 32u]
                            : reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k2 * 2u + 1u];
                        acc[1][r]   = fmaf(w8bm_dot8_zero(u0[0], u0[1], u0[2], u0[3], av), sc20, acc[1][r]);
                        acc_b[1][r] = fmaf(w8bm_dot8_zero(u1[0], u1[1], u1[2], u1[3], av), sc21, acc_b[1][r]);
                    }
                }
            }
        }
        if (staged) __syncthreads();
    }
#else
    __shared__ float e4m3_lut[256];
    e4m3_lut[threadIdx.x] = atlas_e4m3_to_f32((unsigned char)threadIdx.x);
    __syncthreads();
    for (unsigned int k16_base = 0; k16_base < k16_count; k16_base += 64u) {
        const unsigned int k16 = k16_base + lane;
        const unsigned int k2 = k16 + 32u;
        if (k16 < k16_count) {
            const float sc0 = v0 ? block_scale[nb0 * k_blocks + (k16 * 16u) / FP8_BLOCK] : 0.0f;
            const float sc1 = v1 ? block_scale[nb1 * k_blocks + (k16 * 16u) / FP8_BLOCK] : 0.0f;
            const uint4 p0 = v0 ? B0_vec[k16] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 p1 = v1 ? B1_vec[k16] : make_uint4(0u, 0u, 0u, 0u);
            const unsigned int pw0[4] = {p0.x, p0.y, p0.z, p0.w};
            const unsigned int pw1[4] = {p1.x, p1.y, p1.z, p1.w};
            float w0[16], w1[16];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0[j*4] = e4m3_lut[pw0[j] & 0xffu] * sc0; w0[j*4+1] = e4m3_lut[(pw0[j] >> 8) & 0xffu] * sc0;
                w0[j*4+2] = e4m3_lut[(pw0[j] >> 16) & 0xffu] * sc0; w0[j*4+3] = e4m3_lut[pw0[j] >> 24] * sc0;
                w1[j*4] = e4m3_lut[pw1[j] & 0xffu] * sc1; w1[j*4+1] = e4m3_lut[(pw1[j] >> 8) & 0xffu] * sc1;
                w1[j*4+2] = e4m3_lut[(pw1[j] >> 16) & 0xffu] * sc1; w1[j*4+3] = e4m3_lut[pw1[j] >> 24] * sc1;
            }
            for (int r = 0; r < 8; ++r) {
                if ((unsigned int)r >= M) continue;
                const uint4 lo = reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k16 * 2];
                const uint4 hi = reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k16 * 2 + 1];
                const unsigned int aw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                for (int pair = 0; pair < 8; ++pair) {
                    const float al = atlas_bf16_bits_to_f32(aw[pair] & 0xffffu);
                    const float ah = atlas_bf16_bits_to_f32(aw[pair] >> 16);
                    acc[0][r] += al * w0[pair * 2] + ah * w0[pair * 2 + 1];
                    acc_b[0][r] += al * w1[pair * 2] + ah * w1[pair * 2 + 1];
                }
            }
        }
        if (k2 < k16_count) {
            const float sc0 = v0 ? block_scale[nb0 * k_blocks + (k2 * 16u) / FP8_BLOCK] : 0.0f;
            const float sc1 = v1 ? block_scale[nb1 * k_blocks + (k2 * 16u) / FP8_BLOCK] : 0.0f;
            const uint4 q0 = v0 ? B0_vec[k2] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q1 = v1 ? B1_vec[k2] : make_uint4(0u, 0u, 0u, 0u);
            const unsigned int qw0[4] = {q0.x, q0.y, q0.z, q0.w};
            const unsigned int qw1[4] = {q1.x, q1.y, q1.z, q1.w};
            float u0[16], u1[16];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u0[j*4] = e4m3_lut[qw0[j] & 0xffu] * sc0; u0[j*4+1] = e4m3_lut[(qw0[j] >> 8) & 0xffu] * sc0;
                u0[j*4+2] = e4m3_lut[(qw0[j] >> 16) & 0xffu] * sc0; u0[j*4+3] = e4m3_lut[qw0[j] >> 24] * sc0;
                u1[j*4] = e4m3_lut[qw1[j] & 0xffu] * sc1; u1[j*4+1] = e4m3_lut[(qw1[j] >> 8) & 0xffu] * sc1;
                u1[j*4+2] = e4m3_lut[(qw1[j] >> 16) & 0xffu] * sc1; u1[j*4+3] = e4m3_lut[qw1[j] >> 24] * sc1;
            }
            for (int r = 0; r < 8; ++r) {
                if ((unsigned int)r >= M) continue;
                const uint4 lo = reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k2 * 2];
                const uint4 hi = reinterpret_cast<const uint4*>(A + (unsigned long long)r * K)[k2 * 2 + 1];
                const unsigned int aw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                for (int pair = 0; pair < 8; ++pair) {
                    const float al = atlas_bf16_bits_to_f32(aw[pair] & 0xffffu);
                    const float ah = atlas_bf16_bits_to_f32(aw[pair] >> 16);
                    acc[1][r] += al * u0[pair * 2] + ah * u0[pair * 2 + 1];
                    acc_b[1][r] += al * u1[pair * 2] + ah * u1[pair * 2 + 1];
                }
            }
        }
    }
#endif

    #pragma unroll
    for (int row = 0; row < 8; ++row) {
        if ((unsigned int)row >= M) continue;
        float x0 = acc[0][row], x1 = acc[1][row];
        float y0 = acc_b[0][row], y1 = acc_b[1][row];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x0 += __shfl_down_sync(0xffffffffu, x0, off);
            x1 += __shfl_down_sync(0xffffffffu, x1, off);
            y0 += __shfl_down_sync(0xffffffffu, y0, off);
            y1 += __shfl_down_sync(0xffffffffu, y1, off);
        }
        if (lane == 0) {
            if (v0) C[(unsigned long long)row * N + n0] = __float2bfloat16(x0 + x1);
            if (v1) C[(unsigned long long)row * N + n1] = __float2bfloat16(y0 + y1);
        }
    }
}
