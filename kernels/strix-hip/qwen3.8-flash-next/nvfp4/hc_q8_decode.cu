// SPDX-License-Identifier: AGPL-3.0-only
//
// Streaming INT8 (Q8) VALU Hyper-Connections for gfx1151 (Qwen4-35B-A3B:
// H=2048, hc=4, hc_dim=8192, rank=256).
//
// Pre-folds `(1 + hc_norm_w)` into `down_w` + `inject_w` at load time and
// packs signed int8 weights in 512-byte coalesced wave32 tiles:
//   * `hc_q8_pack_down`: packs [M, 8192] (M=260 with inject, 256 for head)
//     in group-64 Q8 + FP16 scales -> 2.30 MB/site (half of BF16).
//   * `hc_q8_pack_up`:   packs transposed [256, 8192] -> [8192, 256] in
//     group-32 Q8 + FP16 scales -> 2.23 MB/site (half of BF16).
//   * `hc_q8_dots_r4` / `hc_q8_dots_r8`: 272 (or 256) CTAs x 4 waves, reads
//     FP32 `streams` directly (no `hc_pre_stage_vec`, no `normed` DRAM pass),
//     computes stream sum-of-squares `pss` + `down`/`inject` partials `part`.
//   * `hc_q8_mix_r4` / `hc_q8_mix_r8`: 128 CTAs x 8 waves, reduces `pss`/`part`,
//     computes `silu`/`inj_out`, projects `up_q8`, and writes `y_out` BF16.
//
// Scratch layout (inside existing `hc_lowrank_scratch`, only 140 KB total):
//   * `pss`:  [4 * 4 * 8] floats        =    512 B  (offset 0)
//   * `part`: [4 * 4 * 8 * 272] floats  = 139264 B  (offset 512 B)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define HCQ8_H        2048u
#define HCQ8_STREAMS  4u
#define HCQ8_WIDE     8192u
#define HCQ8_RANK     256u
#define HCQ8_MPAD_MAX 272u
#define HCQ8_R_STRIDE 8u

typedef unsigned int hcq8_u4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 hcq8_ld_nt(const uint4* p) {
#ifdef __HIP_PLATFORM_AMD__
    // HIP_vector_type is a struct, not a vector to the builtin; ext_vector_type
    // is the spelling the nontemporal load accepts on ROCm.
    const hcq8_u4 v = __builtin_nontemporal_load(reinterpret_cast<const hcq8_u4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}

__device__ __forceinline__ float hcq8_wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float hcq8_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hcq8_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hcq8_dot4_i8(uint32_t packed, const float* __restrict__ h) {
    const int b0 = (int)(signed char)(packed & 0xFFu);
    const int b1 = (int)(signed char)((packed >> 8) & 0xFFu);
    const int b2 = (int)(signed char)((packed >> 16) & 0xFFu);
    const int b3 = (int)(signed char)((packed >> 24) & 0xFFu);
    float a = (float)b0 * h[0];
    a = fmaf((float)b1, h[1], a);
    a = fmaf((float)b2, h[2], a);
    a = fmaf((float)b3, h[3], a);
    return a;
}

__device__ __forceinline__ float hcq8_dot16_u4(uint4 qv, const float* __restrict__ h) {
    return (hcq8_dot4_i8(qv.x, h + 0) + hcq8_dot4_i8(qv.y, h + 4)) +
           (hcq8_dot4_i8(qv.z, h + 8) + hcq8_dot4_i8(qv.w, h + 12));
}

// ── Load-time quantizer 1: fold (1 + norm_w) into [down_w; inject_w] -> Q8 group-64 ──
// Grid: (M_pad, 128, 1)  Block: (64, 1, 1)  — 1 CTA per (row m, 64-elem group g).
extern "C" __global__ void __launch_bounds__(64) hc_q8_pack_down(
    const __nv_bfloat16* __restrict__ down_w,   // [256, 8192]
    const __nv_bfloat16* __restrict__ inject_w, // [4, 8192] or NULL
    const float* __restrict__ norm_w,           // [8192]
    uint4* __restrict__ fn_q8_u4,               // [M_pad/16][256][32] uint4
    __half* __restrict__ fn_sc,                 // [M_pad][128] __half
    const unsigned int M
) {
    const unsigned int m = blockIdx.x;
    const unsigned int g = blockIdx.y; // 0..127 (group of 64)
    const unsigned int tid = threadIdx.x; // 0..63
    const unsigned int k = g * 64u + tid;

    float val = 0.0f;
    if (m < M) {
        __nv_bfloat16 raw;
        if (m < HCQ8_RANK) {
            raw = down_w[(size_t)m * HCQ8_WIDE + k];
        } else {
            raw = inject_w[(size_t)(m - HCQ8_RANK) * HCQ8_WIDE + k];
        }
        val = __bfloat162float(raw) * (1.0f + norm_w[k]);
    }

    __shared__ float s_max[2];
    __shared__ signed char s_q[64];
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if ((tid & 31u) == 0u) s_max[tid >> 5] = amax;
    __syncthreads();
    const float gmax = fmaxf(s_max[0], s_max[1]);
    const float sc_f = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    const __half sc_h = __float2half_rn(sc_f);
    const float sc_eff = __half2float(sc_h);
    const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    int qi = __float2int_rn(val * inv_sc);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    s_q[tid] = (signed char)qi;
    if (tid == 0u) fn_sc[(size_t)m * 128u + g] = sc_h;
    __syncthreads();

    // 4 sub-blocks of 16 bytes (j = g*4 + sub, sub in 0..3).
    if (tid < 4u) {
        const unsigned int j = g * 4u + tid;
        const unsigned int j_pair = j >> 1;
        const unsigned int half = j & 1u;
        const unsigned int tile = m >> 4;
        const unsigned int row = m & 15u;
        const unsigned int lane = (half << 4) | row;
        uint4 packed;
        __builtin_memcpy(&packed, &s_q[tid * 16u], 16);
        fn_q8_u4[((size_t)tile * 256u + j_pair) * 32u + lane] = packed;
    }
}

// ── Load-time quantizer 2: pack transposed up_w [256, 8192] -> Q8 group-32 ──
// Grid: (8192, 8, 1)  Block: (32, 1, 1)  — 1 wave per (output dim i, 32-elem rank group g).
extern "C" __global__ void __launch_bounds__(32) hc_q8_pack_up(
    const __nv_bfloat16* __restrict__ up_w, // [256, 8192] (transposed in-place by loader)
    uint4* __restrict__ up_q8_u4,           // [512][8][32] uint4
    __half* __restrict__ up_sc              // [8192][8] __half
) {
    const unsigned int i = blockIdx.x;  // 0..8191
    const unsigned int g = blockIdx.y;  // 0..7 (group of 32 along rank=256 == r_pair)
    const unsigned int lane = threadIdx.x; // 0..31
    const unsigned int r = g * 32u + lane;

    const float val = __bfloat162float(up_w[(size_t)r * HCQ8_WIDE + i]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc_f = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const __half sc_h = __float2half_rn(sc_f);
    const float sc_eff = __half2float(sc_h);
    const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    int qi = __float2int_rn(val * inv_sc);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;

    __shared__ signed char s_q[32];
    s_q[lane] = (signed char)qi;
    if (lane == 0u) up_sc[(size_t)i * 8u + g] = sc_h;
    __syncthreads();

    if (lane < 2u) {
        const unsigned int ut = i >> 4;
        const unsigned int row = i & 15u;
        const unsigned int out_lane = (lane << 4) | row;
        uint4 packed;
        __builtin_memcpy(&packed, &s_q[lane * 16u], 16);
        up_q8_u4[((size_t)ut * 8u + g) * 32u + out_lane] = packed;
    }
}

// ── Runtime Kernel 1: HcQ8DotsKernel (streams -> part & pss) ──
// Grid: (M_pad/16, 16, 1)  Block: (128, 1, 1)
template <int R_MAX>
__device__ __forceinline__ void hc_q8_dots_body(
    const uint4* __restrict__ fn_q8_u4,
    const __half* __restrict__ fn_sc,
    const unsigned int M,
    const float* __restrict__ H,
    float* __restrict__ scratch,
    const int R
) {
    float* pss  = scratch;
    float* part = scratch + 128; // offset 512 B (4*4*8 floats)

    const unsigned int tile = blockIdx.x;
    const unsigned int s    = blockIdx.y & 3u;
    const unsigned int kc   = blockIdx.y >> 2;
    const unsigned int t    = threadIdx.x;
    const unsigned int w    = t >> 5;
    const unsigned int lane = t & 31u;
    const unsigned int half = lane >> 4;
    const unsigned int row  = lane & 15u;
    const unsigned int m    = tile * 16u + row;
    const unsigned int k0   = kc * 512u;

    __shared__ union {
        float hs[R_MAX][512];
        float partial[4][16][R_MAX];
    } smem;
    __shared__ float w_sq[4][R_MAX];

    const unsigned int j_pair_base = s * 64u + kc * 16u + w * 4u;
    const uint4* qp = fn_q8_u4 + ((size_t)tile * 256u + j_pair_base) * 32u;
    const __half* sp = fn_sc + (size_t)m * 128u + (s * 32u + kc * 8u + w * 2u);
    const float s0 = __half2float(sp[0]);
    const float s1 = __half2float(sp[1]);

    // Issue coalesced 512-byte nontemporal loads upfront while H stages into LDS.
    constexpr bool kUpfront4 = (R_MAX <= 4);
    uint4 q0 = hcq8_ld_nt(qp + 0u * 32u + lane);
    uint4 q1 = hcq8_ld_nt(qp + 1u * 32u + lane);
    uint4 q2 = {}, q3 = {};
    if constexpr (kUpfront4) {
        q2 = hcq8_ld_nt(qp + 2u * 32u + lane);
        q3 = hcq8_ld_nt(qp + 3u * 32u + lane);
    }

    for (int r = 0; r < R; ++r) {
        const float4 fv = *reinterpret_cast<const float4*>(
            H + ((size_t)r * HCQ8_STREAMS + s) * HCQ8_H + k0 + t * 4u);
        *reinterpret_cast<float4*>(&smem.hs[r][t * 4u]) = fv;
        if (tile == 0u) {
            float sq = fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w;
            sq = hcq8_wave_sum(sq);
            if (lane == 0u) w_sq[w][r] = sq;
        }
    }
    __syncthreads();

    if (tile == 0u && (int)t < R) {
        pss[(kc * HCQ8_STREAMS + s) * HCQ8_R_STRIDE + t] =
            (w_sq[0][t] + w_sq[1][t]) + (w_sq[2][t] + w_sq[3][t]);
    }

    float acc[R_MAX];
    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

    auto accum_pair = [&](uint4 qa, uint4 qb, float sc, int pair_idx) {
        const int b0 = (int)(w * 128u + (pair_idx * 4u + half) * 16u);
        const int b1 = (int)(w * 128u + (pair_idx * 4u + 2u + half) * 16u);
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            const float sub = hcq8_dot16_u4(qa, smem.hs[r] + b0) +
                              hcq8_dot16_u4(qb, smem.hs[r] + b1);
            acc[r] = fmaf(sub, sc, acc[r]);
        }
    };

    if constexpr (kUpfront4) {
        accum_pair(q0, q1, s0, 0);
        accum_pair(q2, q3, s1, 1);
    } else {
        q2 = hcq8_ld_nt(qp + 2u * 32u + lane);
        q3 = hcq8_ld_nt(qp + 3u * 32u + lane);
        accum_pair(q0, q1, s0, 0);
        accum_pair(q2, q3, s1, 1);
    }

    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        if (r >= R) break;
        acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], 16);
    }
    __syncthreads();
    if (half == 0u) {
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            smem.partial[w][row][r] = acc[r];
        }
    }
    __syncthreads();
    if (w == 0u && half == 0u && m < M) {
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            const float v = (smem.partial[0][row][r] + smem.partial[1][row][r]) +
                            (smem.partial[2][row][r] + smem.partial[3][row][r]);
            part[((size_t)(kc * HCQ8_STREAMS + s) * HCQ8_R_STRIDE + (size_t)r) * HCQ8_MPAD_MAX + m] = v;
        }
    }
}

// ── Runtime Kernel 2: HcQ8MixKernel (up_q8 + silu + sigmoid + stream mean -> y_out, inj_out) ──
// Grid: (128, 1, 1)  Block: (256, 1, 1)
template <int R_MAX>
__device__ __forceinline__ void hc_q8_mix_body(
    const uint4* __restrict__ up_q8_u4,
    const __half* __restrict__ up_sc,
    const float* __restrict__ norm_w,
    const float* __restrict__ scratch,
    const float* __restrict__ H,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out,
    const float eps,
    const int R
) {
    const float* pss  = scratch;
    const float* part = scratch + 128;

    const unsigned int b    = blockIdx.x;
    const unsigned int t    = threadIdx.x;
    const unsigned int wave = t >> 5;
    const unsigned int lane = t & 31u;
    const unsigned int s    = wave & 3u;
    const unsigned int kh   = wave >> 2;
    const unsigned int half = lane >> 4;
    const unsigned int row  = lane & 15u;
    const unsigned int ut   = s * (HCQ8_H / 16u) + b;

    __shared__ float inv[R_MAX][HCQ8_STREAMS];
    __shared__ float ts[R_MAX][HCQ8_RANK];
    __shared__ float g_part[2][HCQ8_STREAMS][16][R_MAX];

    const uint4* qp = up_q8_u4 + ((size_t)ut * 8u + kh * 4u) * 32u;
    const uint4 q0 = hcq8_ld_nt(qp + 0u * 32u + lane);
    const uint4 q1 = hcq8_ld_nt(qp + 1u * 32u + lane);
    const uint4 q2 = hcq8_ld_nt(qp + 2u * 32u + lane);
    const uint4 q3 = hcq8_ld_nt(qp + 3u * 32u + lane);
    const __half* sp = up_sc + (size_t)(ut * 16u + row) * 8u + kh * 4u;
    const float s0 = __half2float(sp[0]);
    const float s1 = __half2float(sp[1]);
    const float s2 = __half2float(sp[2]);
    const float s3 = __half2float(sp[3]);

    if ((int)t < R * (int)HCQ8_STREAMS) {
        const int r  = (int)(t / HCQ8_STREAMS);
        const int st = (int)(t % HCQ8_STREAMS);
        float a = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) a += pss[(kc * (int)HCQ8_STREAMS + st) * (int)HCQ8_R_STRIDE + r];
        inv[r][st] = rsqrtf(a * (1.0f / (float)HCQ8_H) + eps);
    }
    __syncthreads();

    // Thread t owns rank coordinate t in [0, 256).
    for (int r = 0; r < R; ++r) {
        float a = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float sum = 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                sum += part[((size_t)(kc * 4 + st) * HCQ8_R_STRIDE + (size_t)r) * HCQ8_MPAD_MAX + t];
            }
            a += inv[r][st] * sum;
        }
        ts[r][t] = hcq8_silu(a * 0.25f);
    }
    if (b == 0u && inj_out != nullptr && (int)t < R * (int)HCQ8_STREAMS) {
        const int r  = (int)(t / HCQ8_STREAMS);
        const int st = (int)(t % HCQ8_STREAMS);
        const unsigned int m_inj = HCQ8_RANK + (unsigned int)st;
        float a = 0.0f;
        #pragma unroll
        for (int s2i = 0; s2i < 4; ++s2i) {
            float sum = 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                sum += part[((size_t)(kc * 4 + s2i) * HCQ8_R_STRIDE + (size_t)r) * HCQ8_MPAD_MAX + m_inj];
            }
            a += inv[r][s2i] * sum;
        }
        inj_out[r * 4 + st] = 2.0f * hcq8_sigmoid(a * 0.25f);
    }
    __syncthreads();

    float acc[R_MAX];
    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

    auto accum_up = [&](uint4 qv, float sc, int p) {
        const int base = (int)(kh * 128u + ((unsigned int)p * 2u + half) * 16u);
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            acc[r] = fmaf(hcq8_dot16_u4(qv, ts[r] + base), sc, acc[r]);
        }
    };
    accum_up(q0, s0, 0);
    accum_up(q1, s1, 1);
    accum_up(q2, s2, 2);
    accum_up(q3, s3, 3);

    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        if (r >= R) break;
        acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], 16);
        if (half == 0u) g_part[kh][s][row][r] = acc[r];
    }
    __syncthreads();

    if (wave == 0u && half == 0u) {
        const unsigned int d = b * 16u + row;
        const float w0 = 1.0f + norm_w[0u * HCQ8_H + d];
        const float w1 = 1.0f + norm_w[1u * HCQ8_H + d];
        const float w2 = 1.0f + norm_w[2u * HCQ8_H + d];
        const float w3 = 1.0f + norm_w[3u * HCQ8_H + d];
        const float wn[4] = {w0, w1, w2, w3};
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            float sum = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float g = g_part[0][st][row][r] + g_part[1][st][row][r];
                const float hval = H[((size_t)r * HCQ8_STREAMS + (unsigned int)st) * HCQ8_H + d];
                sum += hcq8_sigmoid(g) * hval * inv[r][st] * wn[st];
            }
            y_out[(size_t)r * HCQ8_H + d] = __float2bfloat16(sum * 0.25f);
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
template <int R_MAX>
__device__ __forceinline__ void hc_q8_dots_dp4a_body(
    const uint4* __restrict__ fn_q8_u4, const __half* __restrict__ fn_sc,
    unsigned int M, const float* __restrict__ H, float* __restrict__ scratch, int R
) {
    // Wave 23/28: hardware v_dot4 (`__builtin_amdgcn_sudot4`) for R=1..4 & R=5..8
    // (1.40x faster on cold 80-site weights, 2/4 KB vs 8/16 KB LDS -> higher occupancy).
    float* pss  = scratch;
    float* part = scratch + 128;
    const unsigned int tile = blockIdx.x, s = blockIdx.y & 3u, kc = blockIdx.y >> 2;
    const unsigned int t = threadIdx.x, w = t >> 5, lane = t & 31u, half = lane >> 4, row = lane & 15u;
    const unsigned int m = tile * 16u + row, k0 = kc * 512u;

    __shared__ union {
        struct {
            unsigned int hq[R_MAX][8][16];
            float hsc[R_MAX][8];
        } q;
        float partial[4][16][R_MAX];
    } smem;
    __shared__ float w_sq[4][R_MAX];

    const unsigned int j_pair_base = s * 64u + kc * 16u + w * 4u;
    const uint4* qp = fn_q8_u4 + ((size_t)tile * 256u + j_pair_base) * 32u;
    const __half* sp = fn_sc + (size_t)m * 128u + (s * 32u + kc * 8u + w * 2u);
    const float s0 = __half2float(sp[0]), s1 = __half2float(sp[1]);

    const uint4 q0 = hcq8_ld_nt(qp + 0u * 32u + lane);
    const uint4 q1 = hcq8_ld_nt(qp + 1u * 32u + lane);
    const uint4 q2 = hcq8_ld_nt(qp + 2u * 32u + lane);
    const uint4 q3 = hcq8_ld_nt(qp + 3u * 32u + lane);

    const unsigned int grp = t >> 4, gl = t & 15u;
    for (int r = 0; r < R; ++r) {
        const float4 fv = *reinterpret_cast<const float4*>(
            H + ((size_t)r * HCQ8_STREAMS + s) * HCQ8_H + k0 + t * 4u);
        if (tile == 0u) {
            float sq = fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w;
            sq = hcq8_wave_sum(sq);
            if (lane == 0u) w_sq[w][r] = sq;
        }
        float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (gl == 0u) smem.q.hsc[r][grp] = amax * (1.0f / 127.0f);
        auto q8 = [&](float x) -> unsigned char {
            int qi = __float2int_rn(x * inv);
            if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
            return (unsigned char)(signed char)qi;
        };
        smem.q.hq[r][grp][gl] = ((unsigned int)q8(fv.x))
                              | ((unsigned int)q8(fv.y) << 8)
                              | ((unsigned int)q8(fv.z) << 16)
                              | ((unsigned int)q8(fv.w) << 24);
    }
    __syncthreads();
    if (tile == 0u && (int)t < R) {
        pss[(kc * HCQ8_STREAMS + s) * HCQ8_R_STRIDE + t] =
            (w_sq[0][t] + w_sq[1][t]) + (w_sq[2][t] + w_sq[3][t]);
    }

    float acc[R_MAX];
    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;
    auto accum_pair = [&](uint4 qa, uint4 qb, float sc, int pair_idx) {
        const unsigned int g = w * 2u + (unsigned int)pair_idx;
        const unsigned int o0 = half * 4u, o1 = (2u + half) * 4u;
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            const unsigned int* hp = smem.q.hq[r][g];
            int id = 0;
            id = __builtin_amdgcn_sudot4(true, (int)qa.x, true, (int)hp[o0 + 0], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qa.y, true, (int)hp[o0 + 1], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qa.z, true, (int)hp[o0 + 2], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qa.w, true, (int)hp[o0 + 3], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qb.x, true, (int)hp[o1 + 0], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qb.y, true, (int)hp[o1 + 1], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qb.z, true, (int)hp[o1 + 2], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qb.w, true, (int)hp[o1 + 3], id, false);
            acc[r] = fmaf((float)id, sc * smem.q.hsc[r][g], acc[r]);
        }
    };
    accum_pair(q0, q1, s0, 0);
    accum_pair(q2, q3, s1, 1);

    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        if (r >= R) break;
        acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], 16);
    }
    __syncthreads();
    if (half == 0u) {
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) { if (r >= R) break; smem.partial[w][row][r] = acc[r]; }
    }
    __syncthreads();
    if (w == 0u && half == 0u && m < M) {
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            part[((size_t)(kc * HCQ8_STREAMS + s) * HCQ8_R_STRIDE + (size_t)r) * HCQ8_MPAD_MAX + m] =
                (smem.partial[0][row][r] + smem.partial[1][row][r]) +
                (smem.partial[2][row][r] + smem.partial[3][row][r]);
        }
    }
}

template <int R_MAX>
__device__ __forceinline__ void hc_q8_mix_dp4a_body(
    const uint4* __restrict__ up_q8_u4, const __half* __restrict__ up_sc,
    const float* __restrict__ norm_w, const float* __restrict__ scratch,
    const float* __restrict__ H, __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out, float eps, int R
) {
    const float* pss  = scratch;
    const float* part = scratch + 128;
    const unsigned int b = blockIdx.x, t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const unsigned int s = wave & 3u, kh = wave >> 2, half = lane >> 4, row = lane & 15u;
    const unsigned int ut = s * (HCQ8_H / 16u) + b;

    __shared__ float inv[R_MAX][HCQ8_STREAMS];
    __shared__ unsigned int tq[R_MAX][8][8];
    __shared__ float tsc[R_MAX][8];
    __shared__ float g_part[2][HCQ8_STREAMS][16][R_MAX];

    const uint4* qp = up_q8_u4 + ((size_t)ut * 8u + kh * 4u) * 32u;
    const uint4 q0 = hcq8_ld_nt(qp + 0u * 32u + lane);
    const uint4 q1 = hcq8_ld_nt(qp + 1u * 32u + lane);
    const uint4 q2 = hcq8_ld_nt(qp + 2u * 32u + lane);
    const uint4 q3 = hcq8_ld_nt(qp + 3u * 32u + lane);
    const __half* sp = up_sc + (size_t)(ut * 16u + row) * 8u + kh * 4u;
    const float s0 = __half2float(sp[0]), s1 = __half2float(sp[1]);
    const float s2 = __half2float(sp[2]), s3 = __half2float(sp[3]);

    if ((int)t < R * (int)HCQ8_STREAMS) {
        const int r = (int)(t / HCQ8_STREAMS), st = (int)(t % HCQ8_STREAMS);
        float a = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) a += pss[(kc * (int)HCQ8_STREAMS + st) * (int)HCQ8_R_STRIDE + r];
        inv[r][st] = rsqrtf(a * (1.0f / (float)HCQ8_H) + eps);
    }
    __syncthreads();

    for (int r = 0; r < R; ++r) {
        float a = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float sum = 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc)
                sum += part[((size_t)(kc * 4 + st) * HCQ8_R_STRIDE + (size_t)r) * HCQ8_MPAD_MAX + t];
            a += inv[r][st] * sum;
        }
        const float tv = hcq8_silu(a * 0.25f);
        float amax = fabsf(tv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) tsc[r][wave] = amax * (1.0f / 127.0f);
        int qi = __float2int_rn(tv * inv_s);
        if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
        const unsigned int b0 = (unsigned int)(unsigned char)(signed char)qi;
        const unsigned int b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
        const unsigned int p01 = b0 | (b1 << 8);
        const unsigned int p23 = __shfl_xor_sync(0xFFFFFFFFu, p01, 2);
        if ((lane & 3u) == 0u) tq[r][wave][lane >> 2] = p01 | (p23 << 16);
    }
    if (b == 0u && inj_out != nullptr && (int)t < R * (int)HCQ8_STREAMS) {
        const int r = (int)(t / HCQ8_STREAMS), st = (int)(t % HCQ8_STREAMS);
        const unsigned int m_inj = HCQ8_RANK + (unsigned int)st;
        float a = 0.0f;
        #pragma unroll
        for (int s2i = 0; s2i < 4; ++s2i) {
            float sum = 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc)
                sum += part[((size_t)(kc * 4 + s2i) * HCQ8_R_STRIDE + (size_t)r) * HCQ8_MPAD_MAX + m_inj];
            a += inv[r][s2i] * sum;
        }
        inj_out[r * 4 + st] = 2.0f * hcq8_sigmoid(a * 0.25f);
    }
    __syncthreads();

    float acc[R_MAX];
    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;
    auto accum_up = [&](uint4 qv, float sc, int p) {
        const unsigned int g = kh * 4u + (unsigned int)p;
        const unsigned int o = half * 4u;
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            const unsigned int* tp = tq[r][g] + o;
            int id = 0;
            id = __builtin_amdgcn_sudot4(true, (int)qv.x, true, (int)tp[0], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qv.y, true, (int)tp[1], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qv.z, true, (int)tp[2], id, false);
            id = __builtin_amdgcn_sudot4(true, (int)qv.w, true, (int)tp[3], id, false);
            acc[r] = fmaf((float)id, sc * tsc[r][g], acc[r]);
        }
    };
    accum_up(q0, s0, 0);
    accum_up(q1, s1, 1);
    accum_up(q2, s2, 2);
    accum_up(q3, s3, 3);

    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        if (r >= R) break;
        acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], 16);
        if (half == 0u) g_part[kh][s][row][r] = acc[r];
    }
    __syncthreads();

    if (wave == 0u && half == 0u) {
        const unsigned int d = b * 16u + row;
        const float wn[4] = {1.0f + norm_w[0u * HCQ8_H + d], 1.0f + norm_w[1u * HCQ8_H + d],
                             1.0f + norm_w[2u * HCQ8_H + d], 1.0f + norm_w[3u * HCQ8_H + d]};
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= R) break;
            float sum = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float g = g_part[0][st][row][r] + g_part[1][st][row][r];
                const float hval = H[((size_t)r * HCQ8_STREAMS + (unsigned int)st) * HCQ8_H + d];
                sum += hcq8_sigmoid(g) * hval * inv[r][st] * wn[st];
            }
            y_out[(size_t)r * HCQ8_H + d] = __float2bfloat16(sum * 0.25f);
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(128) hc_q8_dots_r4(
    const uint4* __restrict__ fn_q8_u4, const __half* __restrict__ fn_sc,
    unsigned int M, const float* __restrict__ H, float* __restrict__ scratch, int R
) {
#if defined(__HIP_PLATFORM_AMD__)
    hc_q8_dots_dp4a_body<4>(fn_q8_u4, fn_sc, M, H, scratch, R);
#else
    hc_q8_dots_body<4>(fn_q8_u4, fn_sc, M, H, scratch, R);
#endif
}

extern "C" __global__ void __launch_bounds__(128) hc_q8_dots_r8(
    const uint4* __restrict__ fn_q8_u4, const __half* __restrict__ fn_sc,
    unsigned int M, const float* __restrict__ H, float* __restrict__ scratch, int R
) {
#if defined(__HIP_PLATFORM_AMD__)
    hc_q8_dots_dp4a_body<8>(fn_q8_u4, fn_sc, M, H, scratch, R);
#else
    hc_q8_dots_body<8>(fn_q8_u4, fn_sc, M, H, scratch, R);
#endif
}

extern "C" __global__ void __launch_bounds__(256) hc_q8_mix_r4(
    const uint4* __restrict__ up_q8_u4, const __half* __restrict__ up_sc,
    const float* __restrict__ norm_w, const float* __restrict__ scratch,
    const float* __restrict__ H, __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out, float eps, int R
) {
#if defined(__HIP_PLATFORM_AMD__)
    hc_q8_mix_dp4a_body<4>(up_q8_u4, up_sc, norm_w, scratch, H, y_out, inj_out, eps, R);
#else
    hc_q8_mix_body<4>(up_q8_u4, up_sc, norm_w, scratch, H, y_out, inj_out, eps, R);
#endif
}

extern "C" __global__ void __launch_bounds__(256) hc_q8_mix_r8(
    const uint4* __restrict__ up_q8_u4, const __half* __restrict__ up_sc,
    const float* __restrict__ norm_w, const float* __restrict__ scratch,
    const float* __restrict__ H, __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ inj_out, float eps, int R
) {
#if defined(__HIP_PLATFORM_AMD__)
    hc_q8_mix_dp4a_body<8>(up_q8_u4, up_sc, norm_w, scratch, H, y_out, inj_out, eps, R);
#else
    hc_q8_mix_body<8>(up_q8_u4, up_sc, norm_w, scratch, H, y_out, inj_out, eps, R);
#endif
}
