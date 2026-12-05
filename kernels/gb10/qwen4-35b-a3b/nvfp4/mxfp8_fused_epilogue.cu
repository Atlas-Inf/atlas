// SPDX-License-Identifier: AGPL-3.0-only

// Fused MXFP8 activation-quantizing epilogues and vectorized sigmoid gate for
// Qwen4-35B-A3B prefill:
//   1. `gated_rms_norm_prefill_warp_sigmoid_mx`: GDN gated RMSNorm (head_dim=128)
//      directly into cuBLASLt MXFP8 E4M3 + tiled UE8M0 scales, eliminating the
//      intermediate [T, 4096] BF16 write/read and standalone `mxfp8_quant_act_bf16`.
//   2. `sigmoid_gate_mul_mx`: Attention output sigmoid gate directly into
//      cuBLASLt MXFP8 E4M3 + tiled UE8M0 scales (uint4 vectorized loads).
//   3. `sigmoid_gate_mul_vec8`: Vectorized 8-element BF16 sigmoid gate for strict
//      (BF16 o_proj) prefill.

#include <cuda_bf16.h>
#include "../../common/mxfp8_act_quant.cuh"

__device__ __forceinline__ float q4_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Grid: (ceil(heads * tokens / 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 heads/CTA).
// Requires head_dim == 128, (heads * 128) % 32 == 0, input_token_stride == heads * 128.
extern "C" __global__ void __launch_bounds__(256) gated_rms_norm_prefill_warp_sigmoid_mx(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    const unsigned int head_dim,
    const float eps,
    const unsigned int input_token_stride,
    const unsigned int gate_token_stride,
    const unsigned int heads,
    const unsigned int tokens,
    const unsigned int inner_pad
) {
    if (head_dim != 128u) return;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned long long item =
        (unsigned long long)blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    if (item >= (unsigned long long)heads * tokens) return;

    const unsigned int head = (unsigned int)(item % heads);
    const unsigned int token = (unsigned int)(item / heads);
    const unsigned int value_dim = heads * 128u;

    const __nv_bfloat16* x = input + (size_t)token * input_token_stride + (size_t)head * 128u;
    const __nv_bfloat16* g = gate + (size_t)token * gate_token_stride + (size_t)head * 128u;

    const uint2 xv = reinterpret_cast<const uint2*>(x)[lane];
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));

    const float sum_sq = q4_warp_reduce_sum(
        xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y);
    const float rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    const uint2 wv = reinterpret_cast<const uint2*>(weight)[lane];
    const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));

    const uint2 gv = reinterpret_cast<const uint2*>(g)[lane];
    const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
    const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));

    const float s0 = 1.0f / (1.0f + expf(-gf0.x));
    const float s1 = 1.0f / (1.0f + expf(-gf0.y));
    const float s2 = 1.0f / (1.0f + expf(-gf1.x));
    const float s3 = 1.0f / (1.0f + expf(-gf1.y));

    // Match the BF16 round-trip of `gated_rms_norm_prefill_warp_sigmoid` -> `mxfp8_quant_act_bf16`.
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(xf0.x * rms * wf0.x * s0, xf0.y * rms * wf0.y * s1);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(xf1.x * rms * wf1.x * s2, xf1.y * rms * wf1.y * s3);
    const float2 r01 = __bfloat1622float2(b01);
    const float2 r23 = __bfloat1622float2(b23);

    // 8 consecutive lanes x 4 values/lane = 32-value MXFP8 block.
    float amax = fmaxf(
        fmaxf(mx_abs_clamped(r01.x), mx_abs_clamped(r01.y)),
        fmaxf(mx_abs_clamped(r23.x), mx_abs_clamped(r23.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    const int e = mx_e8m0_exponent(amax);
    const float inv = mx_inv_scale(e);
    const unsigned int packed =
        (unsigned int)mx_e4m3(r01.x, inv) |
        ((unsigned int)mx_e4m3(r01.y, inv) << 8) |
        ((unsigned int)mx_e4m3(r23.x, inv) << 16) |
        ((unsigned int)mx_e4m3(r23.y, inv) << 24);

    reinterpret_cast<unsigned int*>(out_q + (size_t)token * value_dim + (size_t)head * 128u)[lane] = packed;
    if ((lane & 7u) == 0u) {
        const unsigned int blk = head * 4u + (lane >> 3u);
        out_sf[mx_sf_offset(token, blk, inner_pad)] = (unsigned char)(e + 127);
        if (blk + 1u == value_dim / 32u) {
            mx_sf_zero_pad(out_sf, token, blk + 1u, inner_pad);
        }
    }
}

// Grid: (ceil((M * dim / 8) / 256), 1, 1), Block: (256, 1, 1).
// Requires dim % 32 == 0, gate_stride % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_mul_mx(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    const unsigned int M,
    const unsigned int dim,
    const unsigned int gate_stride,
    const unsigned int inner_pad
) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int per_row = dim / 8u;
    const unsigned long long total = (unsigned long long)M * per_row;
    const bool live = t < total;
    const unsigned int r = live ? (unsigned int)(t / per_row) : 0u;
    const unsigned int c8 = live ? (unsigned int)(t % per_row) : 0u;

    uint4 xr = make_uint4(0u, 0u, 0u, 0u);
    uint4 gr = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
        xr = *reinterpret_cast<const uint4*>(input + (size_t)r * dim + (size_t)c8 * 8u);
        gr = *reinterpret_cast<const uint4*>(gate + (size_t)r * gate_stride + (size_t)c8 * 8u);
    }
    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xr);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gr);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xh[j]);
        const float2 gf = __bfloat1622float2(gh[j]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(
            xf.x / (1.0f + expf(-gf.x)),
            xf.y / (1.0f + expf(-gf.y)));
        const float2 rf = __bfloat1622float2(b);
        v[2 * j] = rf.x;
        v[2 * j + 1] = rf.y;
    }
    uint2 packed;
    const unsigned char s = mx_quant8_quad(v, packed);
    if (!live) return;
    *reinterpret_cast<uint2*>(out_q + (size_t)r * dim + (size_t)c8 * 8u) = packed;
    if ((c8 & 3u) == 0u) {
        const unsigned int blk = c8 >> 2;
        out_sf[mx_sf_offset(r, blk, inner_pad)] = s;
        if (blk + 1u == dim / 32u) {
            mx_sf_zero_pad(out_sf, r, blk + 1u, inner_pad);
        }
    }
}

// Grid: (ceil((M * dim / 8) / 256), 1, 1), Block: (256, 1, 1).
// Requires dim % 8 == 0, gate_stride % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_mul_vec8(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ output,
    const unsigned int M,
    const unsigned int dim,
    const unsigned int gate_stride
) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int per_row = dim / 8u;
    if (t >= (unsigned long long)M * per_row) return;
    const unsigned int r = (unsigned int)(t / per_row);
    const unsigned int c8 = (unsigned int)(t % per_row);

    const uint4 xr = *reinterpret_cast<const uint4*>(input + (size_t)r * dim + (size_t)c8 * 8u);
    const uint4 gr = *reinterpret_cast<const uint4*>(gate + (size_t)r * gate_stride + (size_t)c8 * 8u);
    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xr);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gr);
    uint4 out_r;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out_r);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xh[j]);
        const float2 gf = __bfloat1622float2(gh[j]);
        oh[j] = __floats2bfloat162_rn(
            xf.x / (1.0f + expf(-gf.x)),
            xf.y / (1.0f + expf(-gf.y)));
    }
    *reinterpret_cast<uint4*>(output + (size_t)r * dim + (size_t)c8 * 8u) = out_r;
}
