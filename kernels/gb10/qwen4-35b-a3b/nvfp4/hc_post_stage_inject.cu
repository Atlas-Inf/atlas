// SPDX-License-Identifier: AGPL-3.0-only

// Vectorized mHC prefill seam (`hc_post` + `hc_pre_stage_bf16` + fused `hc_inject`)
// for Qwen4-35B-A3B (`hc == 4`, `hidden_size == 2048`).
//
// WHY: In prefill, `hc_post_stage_bf16` writes the 4-stream FP32 highway and
// `normed`, then `hc_inject` launches a `[T, 8192] x [8192, 4]` BF16 GEMM that
// re-reads all of `normed` from DRAM just to produce 4 injection scalars per
// token (`68 ms` across 79 seams at 16K tokens).
//
// This kernel:
//   1. Runs 256 threads/CTA (`__launch_bounds__(256, 4)`) with `float4`
//      streaming (`ld.global.cs.v4.f32` / `st.global.cs.v4.f32`) highway
//      accesses so the 32 KB/token FP32 highway does not evict `normed` from
//      GB10's 24 MB L2 cache.
//   2. Computes `inj_out[t, 0..3] = 2 * sigmoid(dot(normed[t], inject_w) / 4)`
//      while the BF16-rounded `normed` values are still in registers (`inject_w`
//      is 64 KB, L1/L2 resident), eliminating the `hc_inject` GEMM launch.
//   3. Safely supports in-place `inj_in == inj_out` (each CTA loads row `t` of
//      `inj_in` into registers before the first barrier and writes row `t` of
//      `inj_out` after the final barrier).
//   4. `block_out == NULL` runs the stage and the injection alone, over a
//      highway already posted, with the same arithmetic. A row-invariant
//      prefill (`ATLAS_QWEN4EXP_PREFILL_ROWINV`) takes it at every site whose
//      post was not folded in, so a row's bytes do not depend on whether its
//      pass was wide enough for the fused seam.
//
// Grid: (T, 1, 1), Block: (256, 1, 1).

#include <cuda_bf16.h>

__device__ __forceinline__ float qhpi_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

extern "C" __global__ void __launch_bounds__(256, 4) hc_post_stage_inject_bf16(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] BF16, or NULL (no post)
    float* __restrict__ streams,                 // [T, 4, 2048] FP32 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out; unread without block_out)
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16
    __nv_bfloat16* __restrict__ normed_out,      // [T, 8192] BF16
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;

    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    constexpr unsigned int H = 2048u;
    constexpr unsigned int HC_DIM = 4u * H;

    const bool post = block_out != nullptr;
    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    float* x = streams + (size_t)t * HC_DIM;
    __nv_bfloat16* out = normed_out + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    // Load row t's previous-sublayer injection weights before anything writes inj_out.
    const float4 w4 = post ? *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    // 256 threads x 4 floats/iter x 2 iters = 2048 columns per stream.
    float4 v[2][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const unsigned int d4 = (tid + (unsigned int)k * 256u) * 4u;
        const uint2 xb_u2 =
            post ? *reinterpret_cast<const uint2*>(xb + d4) : make_uint2(0u, 0u);
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb_u2.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb_u2.y));

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float* sp = x + (size_t)s * H + d4;
            float4 sv;
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w)
                         : "l"(sp));
            if (post) {
                const float ws = wv[s];
                sv.x += xf0.x * ws;
                sv.y += xf0.y * ws;
                sv.z += xf1.x * ws;
                sv.w += xf1.y * ws;
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "l"(sp), "f"(sv.x), "f"(sv.y), "f"(sv.z), "f"(sv.w));
            }
            v[k][s] = sv;
            acc[s] += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        }
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const unsigned int d4 = (tid + (unsigned int)k * 256u) * 4u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned int i = (unsigned int)s * H + d4;
            const float rms = smem_rms[s];
            const float4 nw = *reinterpret_cast<const float4*>(hc_norm_w + i);
            const float4 sv = v[k][s];
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                sv.x * rms * (1.0f + nw.x), sv.y * rms * (1.0f + nw.y));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                sv.z * rms * (1.0f + nw.z), sv.w * rms * (1.0f + nw.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned int*>(&o0);
            packed.y = *reinterpret_cast<const unsigned int*>(&o1);
            *reinterpret_cast<uint2*>(out + i) = packed;

            // Dot exact BF16-rounded normed values against inject_w[0..3] in registers.
            const float2 n0 = __bfloat1622float2(o0);
            const float2 n1 = __bfloat1622float2(o1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 iw = *reinterpret_cast<const uint2*>(
                    inject_w + (size_t)j * HC_DIM + i);
                const float2 iw0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&iw.x));
                const float2 iw1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&iw.y));
                inj_acc[j] += n0.x * iw0.x + n0.y * iw0.y + n1.x * iw1.x + n1.y * iw1.y;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = inj_acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        }
        if (lane == 0u) smem_red[j][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_red[tid][w];
        inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
    }
}

// Contract the FP32 mHC highway with a still-pending deferred `hc_post` applied
// in registers: `out[t, d] = mean_s(streams[t, s, d] + post[t, s] * block_out[t, d])`.
// Eliminates `NoDefer` on DFlash capture layers so the deferred post still fuses
// into the next layer's mHC seam across all prompt rows.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hc_contract_strided_pending(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ out,
    const unsigned int hidden_size,
    const unsigned int hc_mult,
    const unsigned int out_stride
) {
    const unsigned int t = blockIdx.x;
    const float* row = streams + (size_t)t * hc_mult * hidden_size;
    const __nv_bfloat16* blk = block_out + (size_t)t * hidden_size;
    const float* p = post + (size_t)t * hc_mult;
    __nv_bfloat16* dst = out + (size_t)t * out_stride;
    const float inv_hc = 1.0f / (float)hc_mult;
    for (unsigned int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        const float b = __bfloat162float(blk[d]);
        float sum = 0.0f;
        const float* x = row + d;
        for (unsigned int i = 0; i < hc_mult; ++i) {
            sum += x[(size_t)i * hidden_size] + p[i] * b;
        }
        dst[d] = __float2bfloat16(sum * inv_hc);
    }
}
