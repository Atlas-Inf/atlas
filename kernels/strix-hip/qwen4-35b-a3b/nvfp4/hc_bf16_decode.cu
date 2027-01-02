// SPDX-License-Identifier: AGPL-3.0-only
//
// Streaming BF16 low-rank hyper-connection decode for gfx1151 (Qwen4-35B-A3B:
// H=2048, hc=4, hc_dim=8192, rank=256). Unlike hc_q8_decode this module reads
// the checkpoint-resident BF16 weights directly: no load-time repacking, no
// quantization, no norm folding, and no extra resident weight copy. It also
// skips hc_pre_stage_vec and the normed DRAM round trip; the existing scratch
// allocation is used only for the same compact pss/part layout as hc_q8_decode.
//
// Scratch layout (inside hc_lowrank_scratch):
//   pss:  [4 * 4 * 8] floats       =    512 B at offset 0
//   part: [4 * 4 * 8 * 272] floats = 139264 B at offset 512 B
//
// Row-invariance contract: for one token row, every reduction order below is
// fixed by the weight row / K chunk / rank chunk alone and does not depend on
// R. Rows are independent accumulators, so R=1 serial decode and R=4/8 verify
// produce bit-identical values for their common rows.

#include <cuda_bf16.h>
#include <stdint.h>

#define HCB_H 2048u
#define HCB_STREAMS 4u
#define HCB_WIDE 8192u
#define HCB_RANK 256u
#define HCB_MPAD_MAX 272u
#define HCB_R_STRIDE 8u
#define HCB_RANK_SPLIT 4u
#define HCB_RANK_CHUNK (HCB_RANK / HCB_RANK_SPLIT)

typedef unsigned int hcb_u2 __attribute__((ext_vector_type(2)));
typedef unsigned int hcb_u4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 hcb_ld_nt4(const void* p) {
#ifdef __HIP_PLATFORM_AMD__
    const hcb_u4 v = __builtin_nontemporal_load(reinterpret_cast<const hcb_u4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint2 hcb_ld_nt2(const void* p) {
#ifdef __HIP_PLATFORM_AMD__
    const hcb_u2 v = __builtin_nontemporal_load(reinterpret_cast<const hcb_u2*>(p));
    return make_uint2(v[0], v[1]);
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ float hcb_bf16_lo(unsigned int x) {
    return __uint_as_float(x << 16);
}

__device__ __forceinline__ float hcb_bf16_hi(unsigned int x) {
    return __uint_as_float(x & 0xffff0000u);
}

__device__ __forceinline__ float hcb_wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffull, v, off);
    }
    return v;
}

__device__ __forceinline__ float hcb_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hcb_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Grid: (ceil(M / 16), 16, 1), block (128, 1, 1). blockIdx.y = kc * 4 + stream;
// each of the four waves owns one weight row and covers the whole 512-element
// chunk. The four wave partial sums make the chunk sum-of-squares, while the
// shared tile lets every row wave read all 512 activations. A lane covers 16 contiguous
// weight elements, so each wave issues two fully coalesced 512 B BF16 loads.
template <int R_MAX>
__device__ __forceinline__ void hc_bf16_dots_body(
    const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ norm_w,
    const unsigned int M,
    const float* __restrict__ H,
    float* __restrict__ scratch,
    const int R
) {
    float* pss = scratch;
    float* part = scratch + 128;

    const unsigned int tile = blockIdx.x;
    const unsigned int s = blockIdx.y & 3u;
    const unsigned int kc = blockIdx.y >> 2;
    const unsigned int k0 = kc * 512u;
    const unsigned int t = threadIdx.x;
    const unsigned int w = t >> 5;
    const unsigned int lane = t & 31u;
    // One CTA covers sixteen weight rows. Each wave still walks contiguous
    // row-major BF16 memory, but carries four rows (w, w+4, w+8, w+12) so the
    // activation tile is staged once per sixteen rows rather than once per
    // four. The four rows' vector loads are issued before the H barrier.
    uint4 wa[4], wb[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const unsigned int m = tile * 16u + rr * 4u + w;
        const __nv_bfloat16* row_w = nullptr;
        if (m < HCB_RANK) {
            row_w = down_w + (size_t)m * HCB_WIDE;
        } else if (m < M && inject_w != nullptr) {
            row_w = inject_w + (size_t)(m - HCB_RANK) * HCB_WIDE;
        }
        wa[rr] = make_uint4(0u, 0u, 0u, 0u);
        wb[rr] = make_uint4(0u, 0u, 0u, 0u);
        if (row_w != nullptr) {
            wa[rr] = hcb_ld_nt4(row_w + s * HCB_H + k0 + lane * 16u);
            wb[rr] = hcb_ld_nt4(row_w + s * HCB_H + k0 + lane * 16u + 8u);
        }
    }

    __shared__ float hs[R_MAX][512];
    __shared__ float w_sq[4][R_MAX];

    for (int r = 0; r < R; ++r) {
        const float* hp = H + ((size_t)r * HCB_STREAMS + s) * HCB_H + k0 + t * 4u;
        const float* np = norm_w + s * HCB_H + k0 + t * 4u;
        const float4 hv = *reinterpret_cast<const float4*>(hp);
        const float4 nw = *reinterpret_cast<const float4*>(np);
        float4 scaled;
        scaled.x = hv.x * (1.0f + nw.x);
        scaled.y = hv.y * (1.0f + nw.y);
        scaled.z = hv.z * (1.0f + nw.z);
        scaled.w = hv.w * (1.0f + nw.w);
        *reinterpret_cast<float4*>(&hs[r][t * 4u]) = scaled;
        if (tile == 0u) {
            float sq = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            sq = hcb_wave_sum(sq);
            if (lane == 0u) w_sq[w][r] = sq;
        }
    }
    __syncthreads();

    if (tile == 0u && (int)t < R) {
        pss[(kc * HCB_STREAMS + s) * HCB_R_STRIDE + t] =
            (w_sq[0][t] + w_sq[1][t]) + (w_sq[2][t] + w_sq[3][t]);
    }

    // Token rows outer, weight rows inner: the lane's sixteen scaled FP32
    // activations are read from LDS once per token and reused for all four
    // weight rows this wave carries. Each weight row's element order and the
    // final xor reduction are fixed, so the result for a token row does not
    // depend on R.
    for (int r = 0; r < R; ++r) {
        float hv[16];
        {
            const float* hp = hs[r] + lane * 16u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) hv[j] = hp[j];
        }
        float accm[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const unsigned int words[8] = {
                wa[rr].x, wa[rr].y, wa[rr].z, wa[rr].w,
                wb[rr].x, wb[rr].y, wb[rr].z, wb[rr].w,
            };
            float a = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                a = fmaf(hcb_bf16_lo(words[j]), hv[j * 2], a);
                a = fmaf(hcb_bf16_hi(words[j]), hv[j * 2 + 1], a);
            }
            accm[rr] = a;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const unsigned int m = tile * 16u + (unsigned int)rr * 4u + w;
            const float v = hcb_wave_sum(accm[rr]);
            if (lane == 0u && m < M) {
                part[((size_t)(kc * HCB_STREAMS + s) * HCB_R_STRIDE + (size_t)r) * HCB_MPAD_MAX + m] = v;
            }
        }
    }
}

// Grid: (16, 1, 1), block (256, 1, 1). Each CTA owns 128 hidden outputs.
// Ranks are processed in groups of 16. For one group the whole block streams
// exactly 16 KiB of the checkpoint-transposed up matrix with uint4 nontemporal
// loads into shared memory; the first/second 128 threads then calculate row
// halves from that tile. This keeps every DRAM read coalesced and exactly once
// per launch while bounding the per-thread FP32 accumulators to 4 rows x 4
// streams even for R = 8.
template <int R_MAX>
__device__ __forceinline__ void hc_bf16_mix_body(
    const __nv_bfloat16* __restrict__ up_w,
    const float* __restrict__ norm_w,
    const float* __restrict__ scratch,
    const float* __restrict__ H,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out,
    const float eps,
    const int R
) {
    const float* pss = scratch;
    const float* part = scratch + 128;

    const unsigned int b = blockIdx.x;
    const unsigned int t = threadIdx.x;
    const unsigned int col = t & 127u;
    const unsigned int row_half = t >> 7;
    const unsigned int d0 = b * 128u;

    __shared__ float inv[R_MAX][HCB_STREAMS];
    __shared__ float ts[R_MAX][HCB_RANK];
    // 16 ranks x 4 streams x 128 columns x 2 bytes, unpacked as uint words.
    __shared__ unsigned int wraw[4096];

    if ((int)t < R * (int)HCB_STREAMS) {
        const int r = (int)(t / HCB_STREAMS);
        const int st = (int)(t % HCB_STREAMS);
        float a = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            a += pss[(kc * (int)HCB_STREAMS + st) * (int)HCB_R_STRIDE + r];
        }
        inv[r][st] = rsqrtf(a * (1.0f / (float)HCB_H) + eps);
    }
    __syncthreads();

    for (int r = 0; r < R; ++r) {
        float a = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float sum = 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                sum += part[((size_t)(kc * 4 + st) * HCB_R_STRIDE + (size_t)r) * HCB_MPAD_MAX + t];
            }
            a += inv[r][st] * sum;
        }
        ts[r][t] = hcb_silu(a * 0.25f);
    }

    if (b == 0u && inj_out != nullptr && (int)t < R * (int)HCB_STREAMS) {
        const int r = (int)(t / HCB_STREAMS);
        const int st = (int)(t % HCB_STREAMS);
        const unsigned int m_inj = HCB_RANK + (unsigned int)st;
        float a = 0.0f;
        #pragma unroll
        for (int s2i = 0; s2i < 4; ++s2i) {
            float sum = 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                sum += part[((size_t)(kc * 4 + s2i) * HCB_R_STRIDE + (size_t)r) * HCB_MPAD_MAX + m_inj];
            }
            a += inv[r][s2i] * sum;
        }
        inj_out[r * 4 + st] = 2.0f * hcb_sigmoid(a * 0.25f);
    }
    __syncthreads();

    // A thread covers one hidden column. For R = 8 the upper 128 threads take
    // rows 4..7; for smaller R they are idle in the arithmetic phase. The row
    // partition is a partition of independent accumulators only: the rank and
    // stream order seen by any one row never depends on R.
    float acc[4][HCB_STREAMS];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) acc[rr][st] = 0.0f;
    }
    const int r_base = (int)row_half * 4;
    const bool active = r_base < R;

    #pragma unroll 1
    for (unsigned int rg = 0; rg < HCB_RANK; rg += 16u) {
        // 1024 uint4 chunks = 16 ranks x 4 streams x 16 chunks. Lanes first
        // fill one contiguous 256-byte stream segment, then the next segment,
        // so all global transactions are wide and fully utilized.
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const unsigned int idx = t + (unsigned int)rep * 256u;
            const unsigned int rr = idx >> 6;
            const unsigned int rem = idx & 63u;
            const unsigned int st = rem >> 4;
            const unsigned int part16 = rem & 15u;
            const unsigned int elem = (rg + rr) * HCB_WIDE + st * HCB_H + d0 + part16 * 8u;
            const uint4 v = hcb_ld_nt4(up_w + elem);
            wraw[idx * 4u + 0u] = v.x;
            wraw[idx * 4u + 1u] = v.y;
            wraw[idx * 4u + 2u] = v.z;
            wraw[idx * 4u + 3u] = v.w;
        }
        __syncthreads();

        if (active) {
            #pragma unroll 4
            for (unsigned int rr = 0; rr < 16u; ++rr) {
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = r_base + ri;
                    if (r < R) {
                        const float tv = ts[r][rg + rr];
                        #pragma unroll
                        for (int st = 0; st < 4; ++st) {
                            const unsigned int wi = rr * 256u + (unsigned int)st * 64u + (col >> 1);
                            const unsigned int word = wraw[wi];
                            const float wv = (col & 1u) == 0u ? hcb_bf16_lo(word) : hcb_bf16_hi(word);
                            acc[ri][st] = fmaf(wv, tv, acc[ri][st]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        const unsigned int d = d0 + col;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r_base + ri;
            if (r < R) {
                float sum = 0.0f;
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const float hval = H[((size_t)r * HCB_STREAMS + (unsigned int)st) * HCB_H + d];
                    const float wn = 1.0f + norm_w[(unsigned int)st * HCB_H + d];
                    sum += hcb_sigmoid(acc[ri][st]) * hval * inv[r][st] * wn;
                }
                y_out[(size_t)r * HCB_H + d] = __float2bfloat16(sum * 0.25f);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) hc_bf16_dots_r4(
    const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ norm_w,
    unsigned int M,
    const float* __restrict__ H,
    float* __restrict__ scratch,
    int R
) {
    hc_bf16_dots_body<4>(down_w, inject_w, norm_w, M, H, scratch, R);
}

extern "C" __global__ void __launch_bounds__(128) hc_bf16_dots_r8(
    const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ norm_w,
    unsigned int M,
    const float* __restrict__ H,
    float* __restrict__ scratch,
    int R
) {
    hc_bf16_dots_body<8>(down_w, inject_w, norm_w, M, H, scratch, R);
}

extern "C" __global__ void __launch_bounds__(256) hc_bf16_mix_r4(
    const __nv_bfloat16* __restrict__ up_w,
    const float* __restrict__ norm_w,
    const float* __restrict__ scratch,
    const float* __restrict__ H,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out,
    float eps,
    int R
) {
    hc_bf16_mix_body<4>(up_w, norm_w, scratch, H, y_out, inj_out, eps, R);
}

extern "C" __global__ void __launch_bounds__(256) hc_bf16_mix_r8(
    const __nv_bfloat16* __restrict__ up_w,
    const float* __restrict__ norm_w,
    const float* __restrict__ scratch,
    const float* __restrict__ H,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out,
    float eps,
    int R
) {
    hc_bf16_mix_body<8>(up_w, norm_w, scratch, H, y_out, inj_out, eps, R);
}
