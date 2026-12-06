// SPDX-License-Identifier: AGPL-3.0-only

// Fused `moe_q38_unpermute_local` + `moe_batched_blend` for prefill.
//
// Accumulates the local routed experts' weighted down outputs and adds
// `sigmoid(dot(normed[t], gate_weight)) * shared_out[t]` in one pass over
// `output`, eliminating the separate `moe_batched_blend` read-modify-write
// (~48 ms across 40 layers at 16K tokens on GB10).
//
// Numerics: routed sum is rounded to BF16 before adding the gated shared
// output, matching `moe_q38_unpermute_local` followed by `moe_batched_blend`.
//
// Grid: (num_tokens, 1, 1), Block: (hidden / 8, 1, 1); hidden % 8 == 0,
// hidden / 8 <= 1024 and multiple of 32.

#include <cuda_bf16.h>

extern "C" __global__ void moe_q38_unpermute_blend(
    const __nv_bfloat16* __restrict__ expert_output, // [rows, hidden]
    __nv_bfloat16* __restrict__ output,              // [tokens, hidden]
    const int* __restrict__ token_to_perm,           // [tokens, topk]
    const int* __restrict__ topk_ids,                // [tokens, topk]
    const float* __restrict__ topk_weights,          // [tokens, topk]
    const __nv_bfloat16* __restrict__ shared_out,    // [tokens, hidden]
    const __nv_bfloat16* __restrict__ normed,        // [tokens, hidden]
    const __nv_bfloat16* __restrict__ gate_weight,   // [hidden] or NULL
    const unsigned int hidden,
    const unsigned int num_tokens,
    const unsigned int topk,
    const unsigned int local_start,
    const unsigned int local_end
) {
    const unsigned int token = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int c = tid * 8u;
    if (token >= num_tokens || c >= hidden) return;

    __shared__ float s_dot_partial[32];
    __shared__ float s_scale;

    // Phase 1: shared expert sigmoid gate = sigmoid(dot(normed[token], gate_weight)).
    if (gate_weight != nullptr) {
        const uint4 nraw = *reinterpret_cast<const uint4*>(normed + (size_t)token * hidden + c);
        const uint4 graw = *reinterpret_cast<const uint4*>(gate_weight + c);
        const unsigned int nw[4] = {nraw.x, nraw.y, nraw.z, nraw.w};
        const unsigned int gw[4] = {graw.x, graw.y, graw.z, graw.w};
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[j]));
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
            dot += nf.x * gf.x + nf.y * gf.y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if ((tid & 31u) == 0u) s_dot_partial[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            const unsigned int nwarps = blockDim.x >> 5;
            for (unsigned int w = 0u; w < nwarps; ++w) tot += s_dot_partial[w];
            s_scale = 1.0f / (1.0f + expf(-tot));
        }
        __syncthreads();
    } else if (tid == 0u) {
        s_scale = 1.0f;
    }
    if (gate_weight == nullptr) __syncthreads();
    const float scale = s_scale;

    // Phase 2: weighted local routed-expert unpermute reduction.
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    for (unsigned int k = 0u; k < topk; ++k) {
        const unsigned int slot = token * topk + k;
        const int expert = topk_ids[slot];
        if (expert < (int)local_start || expert >= (int)local_end) continue;
        const int perm_row = token_to_perm[slot];
        const float w = topk_weights[slot];
        const uint4 raw = *reinterpret_cast<const uint4*>(
            expert_output + (size_t)perm_row * hidden + c);
        const unsigned int wd[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wd[j]));
            acc[2 * j]     += w * ef.x;
            acc[2 * j + 1] += w * ef.y;
        }
    }

    // Phase 3: blend gated shared expert output and store once.
    const uint4 sraw = *reinterpret_cast<const uint4*>(shared_out + (size_t)token * hidden + c);
    const unsigned int sw[4] = {sraw.x, sraw.y, sraw.z, sraw.w};
    uint4 o;
    unsigned int* ow = reinterpret_cast<unsigned int*>(&o);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float r0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
        const float r1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
        const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[j]));
        const __nv_bfloat162 out2 = __floats2bfloat162_rn(r0 + scale * sf.x, r1 + scale * sf.y);
        ow[j] = *reinterpret_cast<const unsigned int*>(&out2);
    }
    *reinterpret_cast<uint4*>(output + (size_t)token * hidden + c) = o;
}
