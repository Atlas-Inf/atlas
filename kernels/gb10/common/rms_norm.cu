// SPDX-License-Identifier: AGPL-3.0-only

// Atlas RMS Normalization kernel for SM121.
//
// Qwen3-Next uses offset-from-1 normalization:
//   RMSNorm(x) = x * (1 + weight) / sqrt(mean(x^2) + eps)
// where weight is initialized to 0 and stored as offset.
//
// The gated variant (gated_rms_norm) uses plain weight (not offset).
//
// Used before every MoE/attention layer in Qwen3.
// Input/output: BF16, computation in FP32.
// Vectorized: 2 BF16 elements per 32-bit load/store.

#include "atlas_pdl.cuh"
#include <cuda_bf16.h>

// Unpack a 32-bit word containing 2 packed BF16 values into 2 floats.
__device__ __forceinline__ void unpack_bf16x2(unsigned int packed, float& v0, float& v1) {
    v0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed & 0xFFFF)));
    v1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(packed >> 16)));
}

// Pack 2 floats into a 32-bit word of 2 BF16 values.
__device__ __forceinline__ unsigned int pack_bf16x2(float v0, float v1) {
    unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v0));
    unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(v1));
    return lo | (hi << 16);
}

// Warp-level reduction using shuffle
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// The block sum a launch of `vb` threads forms from its threads' partials
// (`partial(t)` = thread t's own sum), computed by a launch of blockDim.x
// threads: real warp w replays the virtual warps w, w + blockDim.x / 32, ...
// with the same shuffle trees, so the sum is that launch's bits. blockDim.x
// == vb is the plain kernel; a smaller block (a multiple of 32, vb % 32 == 0)
// runs more rows an SM. Ends with a barrier; every thread gets the sum.
template <typename Partial>
__device__ __forceinline__ float block_sum_as(unsigned int vb, Partial partial) {
    __shared__ float warp_sums[32];
    const unsigned int warp_id = threadIdx.x / 32, lane_id = threadIdx.x % 32, nvw = (vb + 31) / 32;
    for (unsigned int v = warp_id; v < nvw; v += blockDim.x / 32) {
        float sum = warp_reduce_sum(partial(v * 32 + lane_id));
        if (lane_id == 0) warp_sums[v] = sum;
    }
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < nvw) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();
    return warp_sums[0];
}

// Marker: rms_norm_residual and residual_add_rms_norm in this module reduce with block_sum_as, so a launch
// of any block size (a multiple of 32) gives the 1024-thread launch's bits. ops/norm.rs launches them
// smaller only when the loaded norm module has this (resolved at model load); a model's own rms_norm.cu
// without it keeps 1024.
extern "C" __global__ void rms_norm_rows_any_block() {}

// RMS Normalization: out = x * (1 + weight) / sqrt(mean(x^2) + eps)
//
// Qwen3-Next uses (1 + weight) scaling: weight is initialized to 0 and stored
// as offset from 1.  See Qwen3NextRMSNorm in modeling_qwen3_next.py.
//
// Grid: (num_tokens, 1, 1)
// Block: (min(hidden_size, 1024), 1, 1)
extern "C" __global__ void rms_norm(
    const __nv_bfloat16* __restrict__ input,   // [num_tokens, hidden_size]
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,         // [num_tokens, hidden_size]
    unsigned int hidden_size,
    float eps
) {
    atlas_pdl_enter();
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;

    // Step 1: Compute sum of squares — vectorized 2-wide BF16 loads
    float sum_sq = 0.0f;
    const unsigned int half_size = hidden_size / 2;
    const unsigned int* x32 = (const unsigned int*)x;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float v0, v1;
        unpack_bf16x2(x32[i], v0, v1);
        sum_sq += v0 * v0 + v1 * v1;
    }
    // Handle odd element if hidden_size is odd
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(x[hidden_size - 1]);
        sum_sq += val * val;
    }

    // Step 2: Block-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    // Step 3: Compute normalization factor
    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Step 4: Apply normalization and weight — vectorized 2-wide
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float xv0, xv1, wv0, wv1;
        unpack_bf16x2(x32[i], xv0, xv1);
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(x[hidden_size - 1]);
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
    }
}

// Grouped RMS norm: each contiguous `group_size` slice normalises over itself,
// then the whole row is scaled by the full-length offset weight.
//
// qwen4_exp's residual stream is `hc_count` streams of `hidden_size`
// concatenated, and its hyper-connections and PLE tower normalise each stream
// SEPARATELY -- a single reduction over the 10240-wide row is a different
// function, and one that still produces fluent output.
//
// Grid: (num_tokens, num_groups, 1)  Block: (min(group_size, 1024), 1, 1)
extern "C" __global__ void rms_norm_grouped(
    const __nv_bfloat16* __restrict__ input,   // [num_tokens, num_groups * group_size]
    const __nv_bfloat16* __restrict__ weight,  // [num_groups * group_size], offset from 1
    __nv_bfloat16* __restrict__ output,
    unsigned int group_size,
    unsigned int num_groups,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int group = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned long long base =
        (unsigned long long)token * num_groups * group_size + (unsigned long long)group * group_size;

    const __nv_bfloat16* x = input + base;
    const __nv_bfloat16* w = weight + (unsigned long long)group * group_size;
    __nv_bfloat16* out = output + base;

    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    unsigned int lane_id = tid & 31;
    unsigned int warp_id = tid >> 5;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)group_size + eps);
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        // Offset from 1, as in rms_norm above.
        float v = __bfloat162float(x[i]) * rms * (1.0f + __bfloat162float(w[i]));
        out[i] = __float2bfloat16(v);
    }
}


// RMS Norm with FP32 input: for final norm before LM head when residual stream is FP32.
// Same as rms_norm but reads float* instead of __nv_bfloat16*.
// Strided sibling of `rms_norm`: normalizes `gridDim.y` GROUPS of
// `gridDim.x` rows in ONE launch, where consecutive groups are `row_stride`
// ELEMENTS apart and rows inside a group are packed at `hidden_size`.
//
// Motivation: multi-seq decode normalizes q (24 head-rows) and k (4 head-rows)
// per sequence, but each sequence's rows live inside its own interleaved
// [Q|K|V|gate] block, so the packed kernel above had to be launched once per
// sequence — 516 launches/step across the 16 attention layers.
//
// Bit-identical to the packed kernel: same per-block math, same reduction, same
// ordering. Only the base address differs, and each block still owns exactly one
// row, so no cross-row interaction is introduced.
//
// Grid: (rows_per_group, num_groups, 1)   Block: (min(hidden_size, 1024), 1, 1)
extern "C" __global__ void rms_norm_strided(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,
    unsigned int hidden_size,
    float eps,
    unsigned int row_stride                     // elements between GROUPS
) {
    unsigned int tid = threadIdx.x;
    unsigned long long base =
        (unsigned long long)blockIdx.y * row_stride +
        (unsigned long long)blockIdx.x * hidden_size;

    const __nv_bfloat16* x = input + base;
    __nv_bfloat16* out = output + base;

    float sum_sq = 0.0f;
    const unsigned int half_size = hidden_size / 2;
    const unsigned int* x32 = (const unsigned int*)x;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float v0, v1;
        unpack_bf16x2(x32[i], v0, v1);
        sum_sq += v0 * v0 + v1 * v1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(x[hidden_size - 1]);
        sum_sq += val * val;
    }

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float xv0, xv1, wv0, wv1;
        unpack_bf16x2(x32[i], xv0, xv1);
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(x[hidden_size - 1]);
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
    }
}

// One FP32 row -> BF16, normalized with `weight`. The body of `rms_norm_f32`
// (one block per row), shared with `rms_norm_f32_grouped`.
__device__ __forceinline__ void rms_norm_f32_row(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    unsigned int hidden_size,
    float eps
) {
    unsigned int tid = threadIdx.x;

    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    const unsigned int half_size = hidden_size / 2;
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float xv0 = x[base], xv1 = x[base + 1];
        float wv0, wv1;
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = x[hidden_size - 1];
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
    }
}

extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ input,           // [num_tokens, hidden_size] FP32
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,         // [num_tokens, hidden_size] BF16
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    rms_norm_f32_row(input + token * hidden_size, weight, output + token * hidden_size,
                     hidden_size, eps);
}

// `rms_norm_f32` over `num_rows` rows whose weights cycle with period
// `weight_period`: row r uses `weight + (r % weight_period) * hidden_size`.
// The per-stream norms of an mHC highway ([rows, hc, hidden], one weight per
// stream) in one launch instead of one launch per (row, stream); each block
// is `rms_norm_f32`'s, so every row's bytes are too.
// Grid: (num_rows, 1, 1); block: (min(hidden_size, 1024), 1, 1).
extern "C" __global__ void rms_norm_f32_grouped(
    const float* __restrict__ input,           // [num_rows, hidden_size] FP32
    const __nv_bfloat16* __restrict__ weight,  // [weight_period, hidden_size]
    __nv_bfloat16* __restrict__ output,         // [num_rows, hidden_size] BF16
    unsigned int hidden_size,
    float eps,
    unsigned int weight_period
) {
    unsigned int row = blockIdx.x;
    rms_norm_f32_row(input + (size_t)row * hidden_size,
                     weight + (size_t)(row % weight_period) * hidden_size,
                     output + (size_t)row * hidden_size, hidden_size, eps);
}

// Fused RMS Norm + Residual Save: normed = (1+w) * norm(input), residual = input.
//
// Eliminates a separate D2D copy kernel launch by writing the raw input to
// the residual buffer in the same pass as the normalized output write.
// 96 kernel launches eliminated per decode step (2 per layer × 48 layers).
//
// Grid: (num_tokens, 1, 1)
// Block: (min(hidden_size, 1024), 1, 1), or 256 for many rows (hidden_size
// >= 1024, a multiple of 32): the same bits, see block_sum_as.
extern "C" __global__ void rms_norm_residual(
    const __nv_bfloat16* __restrict__ input,     // [num_tokens, hidden_size]
    const __nv_bfloat16* __restrict__ weight,    // [hidden_size]
    __nv_bfloat16* __restrict__ output,           // [num_tokens, hidden_size] (normed)
    __nv_bfloat16* __restrict__ residual,         // [num_tokens, hidden_size] (raw copy of input)
    unsigned int hidden_size,
    float eps
) {
    atlas_pdl_enter();
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    __nv_bfloat16* res = residual + token * hidden_size;

    // Steps 1-2: sum of squares (vectorized 2-wide BF16 loads), reduced as a
    // min(hidden_size, 1024)-thread launch does at any block size.
    const unsigned int half_size = hidden_size / 2;
    const unsigned int* x32 = (const unsigned int*)x;
    const unsigned int vb = hidden_size < 1024 ? hidden_size : 1024;
    const float total = block_sum_as(vb, [&](unsigned int t) {
        float sum_sq = 0.0f;
        for (unsigned int i = t; i < half_size; i += vb) {
            float v0, v1;
            unpack_bf16x2(x32[i], v0, v1);
            sum_sq += v0 * v0 + v1 * v1;
        }
        if ((hidden_size & 1) && t == 0) {
            float val = __bfloat162float(x[hidden_size - 1]);
            sum_sq += val * val;
        }
        return sum_sq;
    });

    // Step 3: Compute normalization factor
    float rms = rsqrtf(total / (float)hidden_size + eps);

    // Step 4: Apply normalization + weight, AND copy raw input to residual
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;
    unsigned int* res32 = (unsigned int*)res;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int x_packed = x32[i];
        float xv0, xv1, wv0, wv1;
        unpack_bf16x2(x_packed, xv0, xv1);
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
        res32[i] = x_packed;  // Raw copy to residual (zero extra compute)
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(x[hidden_size - 1]);
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
        res[hidden_size - 1] = x[hidden_size - 1];
    }
}

// HF-vanilla counterpart of rms_norm_residual: uses weight, not (1 + weight).
extern "C" __global__ void rms_norm_residual_vanilla(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    __nv_bfloat16* __restrict__ residual,
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const __nv_bfloat16* x = input + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    __nv_bfloat16* res = residual + token * hidden_size;
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float value = __bfloat162float(x[i]);
        sum_sq += value * value;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums_vanilla[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums_vanilla[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float value = lane_id < (blockDim.x + 31) / 32 ? warp_sums_vanilla[lane_id] : 0.0f;
        value = warp_reduce_sum(value);
        if (lane_id == 0) warp_sums_vanilla[0] = value;
    }
    __syncthreads();
    float rms = rsqrtf(warp_sums_vanilla[0] / (float)hidden_size + eps);
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float value = __bfloat162float(x[i]);
        out[i] = __float2bfloat16(value * rms * __bfloat162float(weight[i]));
        res[i] = x[i];
    }
}

// Fused Residual Add + RMS Norm + Residual Save.
//
// hidden[i] += src[i]; normed = rms_norm(hidden); residual = hidden.
// Eliminates 96 graph nodes per decode step (1 residual_add per sub-layer
// × 2 sub-layers × 48 layers). Also saves one redundant read of hidden
// (residual_add wrote it, rms_norm_residual re-reads it).
//
// Grid: (num_tokens, 1, 1)
// Block: (min(hidden_size, 1024), 1, 1), or 256 for many rows (hidden_size
// >= 1024, a multiple of 32): the same bits, see block_sum_as.
extern "C" __global__ void residual_add_rms_norm(
    __nv_bfloat16* __restrict__ hidden,      // [num_tokens, hidden_size] in/out (hidden += src)
    const __nv_bfloat16* __restrict__ src,    // [num_tokens, hidden_size] added to hidden
    const __nv_bfloat16* __restrict__ weight, // [hidden_size]
    __nv_bfloat16* __restrict__ output,       // [num_tokens, hidden_size] (normed)
    __nv_bfloat16* __restrict__ residual,     // [num_tokens, hidden_size] (raw copy of updated hidden)
    unsigned int hidden_size,
    float eps
) {
    atlas_pdl_enter();
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    __nv_bfloat16* h = hidden + token * hidden_size;
    const __nv_bfloat16* s = src + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    __nv_bfloat16* res = residual + token * hidden_size;

    // Pass 1: Add src to hidden, compute sum of squares — vectorized 2-wide;
    // reduced as a min(hidden_size, 1024)-thread launch does at any block size.
    const unsigned int half_size = hidden_size / 2;
    unsigned int* h32 = (unsigned int*)h;
    const unsigned int* s32 = (const unsigned int*)s;
    const unsigned int vb = hidden_size < 1024 ? hidden_size : 1024;
    const float total = block_sum_as(vb, [&](unsigned int t) {
        float sum_sq = 0.0f;
        for (unsigned int i = t; i < half_size; i += vb) {
            float hv0, hv1, sv0, sv1;
            unpack_bf16x2(h32[i], hv0, hv1);
            unpack_bf16x2(s32[i], sv0, sv1);
            float new0 = hv0 + sv0;
            float new1 = hv1 + sv1;
            h32[i] = pack_bf16x2(new0, new1);  // Write updated hidden
            sum_sq += new0 * new0 + new1 * new1;
        }
        if ((hidden_size & 1) && t == 0) {
            float hv = __bfloat162float(h[hidden_size - 1]);
            float sv = __bfloat162float(s[hidden_size - 1]);
            float nv = hv + sv;
            h[hidden_size - 1] = __float2bfloat16(nv);
            sum_sq += nv * nv;
        }
        return sum_sq;
    });

    float rms = rsqrtf(total / (float)hidden_size + eps);

    // Pass 2: Apply normalization + weight, AND copy updated hidden to residual
    // NOTE: Qwen3-Next uses (1 + weight) offset scaling.
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;
    unsigned int* res32 = (unsigned int*)res;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int h_packed = h32[i];
        float xv0, xv1, wv0, wv1;
        unpack_bf16x2(h_packed, xv0, xv1);
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
        res32[i] = h_packed;  // Copy to residual
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(h[hidden_size - 1]);
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
        res[hidden_size - 1] = h[hidden_size - 1];
    }
}

// HF-vanilla counterpart of residual_add_rms_norm.
extern "C" __global__ void residual_add_rms_norm_vanilla(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    __nv_bfloat16* __restrict__ residual,
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;
    __nv_bfloat16* h = hidden + token * hidden_size;
    const __nv_bfloat16* s = src + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    __nv_bfloat16* res = residual + token * hidden_size;
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float value = __bfloat162float(h[i]) + __bfloat162float(s[i]);
        h[i] = __float2bfloat16(value);
        sum_sq += value * value;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums_vanilla[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums_vanilla[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float value = lane_id < (blockDim.x + 31) / 32 ? warp_sums_vanilla[lane_id] : 0.0f;
        value = warp_reduce_sum(value);
        if (lane_id == 0) warp_sums_vanilla[0] = value;
    }
    __syncthreads();
    float rms = rsqrtf(warp_sums_vanilla[0] / (float)hidden_size + eps);
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float value = __bfloat162float(h[i]);
        out[i] = __float2bfloat16(value * rms * __bfloat162float(weight[i]));
        res[i] = h[i];
    }
}

// Dual-output variant of residual_add_rms_norm for the ATLAS_FP32_ROUTING path.
// Identical math to residual_add_rms_norm (bf16 hidden/residual stream UNCHANGED),
// but ALSO writes the normed output in FP32 (`output_f32`) for the MoE router GEMM,
// so the gate logits are computed from an unrounded normed value — removing the
// norm's bf16-store rounding from the routing-critical path on gfx1151. The bf16
// `output` (expert input) and bf16 `residual` are byte-identical to the bf16 kernel.
//
// Grid: (num_tokens, 1, 1)   Block: (min(hidden_size, 1024), 1, 1)
extern "C" __global__ void residual_add_rms_norm_gatef32(
    __nv_bfloat16* __restrict__ hidden,       // [num_tokens, hidden_size] in/out (hidden += src)
    const __nv_bfloat16* __restrict__ src,     // [num_tokens, hidden_size] added to hidden
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,        // [num_tokens, hidden_size] normed (BF16, experts)
    float* __restrict__ output_f32,            // [num_tokens, hidden_size] normed (FP32, gate)
    __nv_bfloat16* __restrict__ residual,      // [num_tokens, hidden_size] raw updated hidden (BF16)
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    __nv_bfloat16* h = hidden + token * hidden_size;
    const __nv_bfloat16* s = src + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    float* outf = output_f32 + token * hidden_size;
    __nv_bfloat16* res = residual + token * hidden_size;

    float sum_sq = 0.0f;
    const unsigned int half_size = hidden_size / 2;
    unsigned int* h32 = (unsigned int*)h;
    const unsigned int* s32 = (const unsigned int*)s;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float hv0, hv1, sv0, sv1;
        unpack_bf16x2(h32[i], hv0, hv1);
        unpack_bf16x2(s32[i], sv0, sv1);
        float new0 = hv0 + sv0;
        float new1 = hv1 + sv1;
        h32[i] = pack_bf16x2(new0, new1);
        sum_sq += new0 * new0 + new1 * new1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float hv = __bfloat162float(h[hidden_size - 1]);
        float sv = __bfloat162float(s[hidden_size - 1]);
        float nv = hv + sv;
        h[hidden_size - 1] = __float2bfloat16(nv);
        sum_sq += nv * nv;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;
    unsigned int* res32 = (unsigned int*)res;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int h_packed = h32[i];
        float xv0, xv1, wv0, wv1;
        unpack_bf16x2(h_packed, xv0, xv1);
        unpack_bf16x2(w32[i], wv0, wv1);
        float n0 = xv0 * rms * (1.0f + wv0);
        float n1 = xv1 * rms * (1.0f + wv1);
        out32[i] = pack_bf16x2(n0, n1);   // BF16 normed (experts)
        outf[i * 2]     = n0;             // FP32 normed (gate)
        outf[i * 2 + 1] = n1;
        res32[i] = h_packed;              // BF16 residual (unchanged)
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = __bfloat162float(h[hidden_size - 1]);
        float w = __bfloat162float(weight[hidden_size - 1]);
        float n = val * rms * (1.0f + w);
        out[hidden_size - 1] = __float2bfloat16(n);
        outf[hidden_size - 1] = n;
        res[hidden_size - 1] = h[hidden_size - 1];
    }
}

// FP32-residual variant of rms_norm_residual: eliminates BF16 truncation in the
// residual stream across 48 transformer layers.
//
// Input is FP32 (from embedding or previous FP32 residual add), residual is
// stored in FP32 (no truncation), output is BF16 (for downstream BF16 projections).
//
// Grid: (num_tokens, 1, 1)
// Block: (min(hidden_size, 1024), 1, 1)
extern "C" __global__ void rms_norm_residual_f32(
    const float* __restrict__ input,             // [num_tokens, hidden_size] FP32
    const __nv_bfloat16* __restrict__ weight,    // [hidden_size]
    __nv_bfloat16* __restrict__ output,           // [num_tokens, hidden_size] (normed, BF16)
    float* __restrict__ residual,                 // [num_tokens, hidden_size] (raw copy in FP32)
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const float* x = input + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    float* res = residual + token * hidden_size;

    // Pass 1: Compute sum of squares — direct FP32 reads (no unpack needed)
    float sum_sq = 0.0f;

    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }

    // Block-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    // Compute normalization factor
    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Pass 2: Apply normalization + weight → BF16 output, copy FP32 input → FP32 residual
    // NOTE: Qwen3-Next uses (1 + weight) offset scaling.
    const unsigned int half_size = hidden_size / 2;
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float xv0 = x[base];
        float xv1 = x[base + 1];
        float wv0, wv1;
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
        res[base]     = xv0;  // FP32 residual (no truncation)
        res[base + 1] = xv1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = x[hidden_size - 1];
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
        res[hidden_size - 1] = val;
    }
}

// FP32-residual variant of residual_add_rms_norm: accumulates residual in FP32
// to eliminate BF16 truncation error compounding across 48 layers.
//
// hidden (FP32) += src (BF16 layer output), then RMS norm → BF16 output,
// and FP32 hidden is copied to FP32 residual.
//
// Grid: (num_tokens, 1, 1)
// Block: (min(hidden_size, 1024), 1, 1)
extern "C" __global__ void residual_add_rms_norm_f32(
    float* __restrict__ hidden,              // [num_tokens, hidden_size] FP32 in/out (hidden += src)
    const __nv_bfloat16* __restrict__ src,   // [num_tokens, hidden_size] BF16 layer output added to hidden
    const __nv_bfloat16* __restrict__ weight, // [hidden_size]
    __nv_bfloat16* __restrict__ output,       // [num_tokens, hidden_size] (normed, BF16)
    float* __restrict__ residual,             // [num_tokens, hidden_size] (raw copy of updated hidden, FP32)
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    float* h = hidden + token * hidden_size;
    const __nv_bfloat16* s = src + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    float* res = residual + token * hidden_size;

    // Pass 1: Add BF16 src to FP32 hidden, compute sum of squares
    float sum_sq = 0.0f;
    const unsigned int half_size = hidden_size / 2;
    const unsigned int* s32 = (const unsigned int*)s;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float sv0, sv1;
        unpack_bf16x2(s32[i], sv0, sv1);
        float new0 = h[base]     + sv0;
        float new1 = h[base + 1] + sv1;
        h[base]     = new0;  // Write updated FP32 hidden
        h[base + 1] = new1;
        sum_sq += new0 * new0 + new1 * new1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float hv = h[hidden_size - 1];
        float sv = __bfloat162float(s[hidden_size - 1]);
        float nv = hv + sv;
        h[hidden_size - 1] = nv;
        sum_sq += nv * nv;
    }

    // Block-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Pass 2: Apply normalization + weight → BF16 output, copy FP32 hidden → FP32 residual
    // NOTE: Qwen3-Next uses (1 + weight) offset scaling.
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float xv0 = h[base];
        float xv1 = h[base + 1];
        float wv0, wv1;
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
        res[base]     = xv0;  // FP32 residual (no truncation)
        res[base + 1] = xv1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = h[hidden_size - 1];
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
        res[hidden_size - 1] = val;
    }
}

// ═══════════════════════════════════════════════════════════════════
// Gemma-4 absolute-formula variants of the FP32 residual kernels.
//
// Gemma-4's model-specific rms_norm kernel uses `out = x * rms * w`
// (matching HF `Gemma4RMSNorm`, no offset-from-1) instead of Qwen3-Next's
// `out = x * rms * (1 + w)`. The only difference from the existing `_f32`
// variants above is the final weighted scale — everything else (FP32
// residual accumulation, FP32 sum-of-squares, BF16 output write) is
// identical.
//
// Naming: *_f32_abs distinguishes them from the offset-formula *_f32
// variants; Rust-side dispatch picks the `_abs` variant iff
// `config.model_type == "gemma4"`.
// ═══════════════════════════════════════════════════════════════════

// Gemma-4 variant of rms_norm_residual_f32. Absolute formula (no 1+w).
extern "C" __global__ void rms_norm_residual_f32_abs(
    const float* __restrict__ input,             // [num_tokens, hidden_size] FP32
    const __nv_bfloat16* __restrict__ weight,    // [hidden_size]
    __nv_bfloat16* __restrict__ output,           // [num_tokens, hidden_size] (normed, BF16)
    float* __restrict__ residual,                 // [num_tokens, hidden_size] FP32
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const float* x = input + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    float* res = residual + token * hidden_size;

    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    const unsigned int half_size = hidden_size / 2;
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float xv0 = x[base];
        float xv1 = x[base + 1];
        float wv0, wv1;
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * wv0, xv1 * rms * wv1);  // ABSOLUTE
        res[base]     = xv0;
        res[base + 1] = xv1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = x[hidden_size - 1];
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * w);  // ABSOLUTE
        res[hidden_size - 1] = val;
    }
}

// Gemma-4 variant of residual_add_rms_norm_f32. Absolute formula (no 1+w).
extern "C" __global__ void residual_add_rms_norm_f32_abs(
    float* __restrict__ hidden,              // [num_tokens, hidden_size] FP32 in/out
    const __nv_bfloat16* __restrict__ src,   // [num_tokens, hidden_size] BF16 layer output
    const __nv_bfloat16* __restrict__ weight, // [hidden_size]
    __nv_bfloat16* __restrict__ output,       // [num_tokens, hidden_size] (normed, BF16)
    float* __restrict__ residual,             // [num_tokens, hidden_size] FP32
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    float* h = hidden + token * hidden_size;
    const __nv_bfloat16* s = src + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;
    float* res = residual + token * hidden_size;

    float sum_sq = 0.0f;
    const unsigned int half_size = hidden_size / 2;
    const unsigned int* s32 = (const unsigned int*)s;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float sv0, sv1;
        unpack_bf16x2(s32[i], sv0, sv1);
        float new0 = h[base]     + sv0;
        float new1 = h[base + 1] + sv1;
        h[base]     = new0;
        h[base + 1] = new1;
        sum_sq += new0 * new0 + new1 * new1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float hv = h[hidden_size - 1];
        float sv = __bfloat162float(s[hidden_size - 1]);
        float nv = hv + sv;
        h[hidden_size - 1] = nv;
        sum_sq += nv * nv;
    }

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float xv0 = h[base];
        float xv1 = h[base + 1];
        float wv0, wv1;
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * wv0, xv1 * rms * wv1);  // ABSOLUTE
        res[base]     = xv0;
        res[base + 1] = xv1;
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = h[hidden_size - 1];
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * w);  // ABSOLUTE
        res[hidden_size - 1] = val;
    }
}

// Gemma-4 variant of plain rms_norm but reading FP32 input.
// Used when `hidden` is FP32 (post-FP32-residual) and we need to compute
// a BF16-normed output without an accompanying residual write.
// Absolute formula.
extern "C" __global__ void rms_norm_f32_in_abs(
    const float* __restrict__ input,             // [num_tokens, hidden_size] FP32
    const __nv_bfloat16* __restrict__ weight,    // [hidden_size]
    __nv_bfloat16* __restrict__ output,           // [num_tokens, hidden_size] BF16
    unsigned int hidden_size,
    float eps
) {
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const float* x = input + token * hidden_size;
    __nv_bfloat16* out = output + token * hidden_size;

    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    const unsigned int half_size = hidden_size / 2;
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)out;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        unsigned int base = i * 2;
        float xv0 = x[base];
        float xv1 = x[base + 1];
        float wv0, wv1;
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * wv0, xv1 * rms * wv1);  // ABSOLUTE
    }
    if ((hidden_size & 1) && tid == 0) {
        float val = x[hidden_size - 1];
        float w = __bfloat162float(weight[hidden_size - 1]);
        out[hidden_size - 1] = __float2bfloat16(val * rms * w);
    }
}

// Simple FP32 residual accumulation: residual (FP32) += src (BF16).
//
// Used to add a BF16 layer output into the FP32 residual stream without
// truncation. Pairs with rms_norm_residual_f32 / residual_add_rms_norm_f32.
//
// Grid: (ceil(n / blockDim.x), 1, 1)
// Block: (256, 1, 1) or similar
extern "C" __global__ void f32_residual_add(
    float* __restrict__ residual,
    const __nv_bfloat16* __restrict__ src,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        residual[i] += __bfloat162float(src[i]);
    }
}

// Fused RMS Norm + Gated variant (for Mamba layers).
// out = rms_norm(x) * SiLU(gate)   where SiLU(x) = x * sigmoid(x)
//
// Optimized: register-cached x values (eliminates second read of input),
// 4-wide BF16 vectorized loads (64-bit), fused normalize+gate pass.
extern "C" __global__ void gated_rms_norm(
    const __nv_bfloat16* __restrict__ input,   // [num_tokens, hidden_size]
    const __nv_bfloat16* __restrict__ gate,    // [num_tokens, gate_stride] (gate_stride >= hidden_size)
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,         // [num_tokens, hidden_size]
    unsigned int hidden_size,
    float eps,
    unsigned int gate_stride,                   // elements between gate rows (may differ from hidden_size)
    unsigned int group_size                     // unused in Qwen3 (norm_before_gate=True), kept for API compat
) {
    (void)group_size;
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + token * hidden_size;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_stride;
    __nv_bfloat16* out = output + token * hidden_size;

    // 4-wide BF16 loads: process 4 elements per iteration via 64-bit reads.
    // Register cache: store x values to avoid re-reading in pass 2.
    // Max 16 elements per thread (supports hidden_size up to 16*1024 = 16K).
    const unsigned int quad_size = hidden_size / 4;
    const unsigned long long* x64 = (const unsigned long long*)x;

    float x_cache[16];
    float sum_sq = 0.0f;
    unsigned int n_cached = 0;

    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        unsigned long long v = x64[i];
        float f0, f1, f2, f3;
        unpack_bf16x2((unsigned int)v, f0, f1);
        unpack_bf16x2((unsigned int)(v >> 32), f2, f3);
        x_cache[n_cached]     = f0;
        x_cache[n_cached + 1] = f1;
        x_cache[n_cached + 2] = f2;
        x_cache[n_cached + 3] = f3;
        n_cached += 4;
        sum_sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    }

    // Block-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Pass 2: Apply normalization + gate using cached x values (no re-read of input).
    // 4-wide vectorized weight and gate loads, 4-wide output stores.
    const unsigned long long* g64 = (const unsigned long long*)g;
    const unsigned long long* w64 = (const unsigned long long*)weight;
    unsigned long long* out64 = (unsigned long long*)out;

    unsigned int ci = 0;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        float f0 = x_cache[ci];
        float f1 = x_cache[ci + 1];
        float f2 = x_cache[ci + 2];
        float f3 = x_cache[ci + 3];
        ci += 4;

        unsigned long long wv = w64[i];
        float w0, w1, w2, w3;
        unpack_bf16x2((unsigned int)wv, w0, w1);
        unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

        unsigned long long gv = g64[i];
        float g0, g1, g2, g3;
        unpack_bf16x2((unsigned int)gv, g0, g1);
        unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);

        float s0 = g0 / (1.0f + expf(-g0));  // SiLU
        float s1 = g1 / (1.0f + expf(-g1));  // SiLU
        float s2 = g2 / (1.0f + expf(-g2));  // SiLU
        float s3 = g3 / (1.0f + expf(-g3));  // SiLU

        unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
        unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
        out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    }
}

// Sigmoid-gated variant: out = rms_norm(x) * sigmoid(gate).
//
// Qwen3.5/3.6 gate with SiLU; qwen4_exp declares `output_gate_type =
// "sigmoid"` and gates with a plain sigmoid. That is a correctness switch, not
// a tuning knob -- the two differ most exactly where the gate is doing its job.
//
// Duplicated rather than templated or branched, deliberately. `gated_rms_norm`
// above must stay byte-reproducible: the fused GDN verify kernels
// (gdn_verify_fused_k2.cu) mirror its accumulation order instruction-for-
// instruction under `--fmad=false`, and a template or an extra parameter risks
// different codegen for the path that already ships. The only difference below
// is the four gate lines.
extern "C" __global__ void gated_rms_norm_sigmoid(
    const __nv_bfloat16* __restrict__ input,   // [num_tokens, hidden_size]
    const __nv_bfloat16* __restrict__ gate,    // [num_tokens, gate_stride] (gate_stride >= hidden_size)
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size]
    __nv_bfloat16* __restrict__ output,         // [num_tokens, hidden_size]
    unsigned int hidden_size,
    float eps,
    unsigned int gate_stride,                   // elements between gate rows (may differ from hidden_size)
    unsigned int group_size                     // unused in Qwen3 (norm_before_gate=True), kept for API compat
) {
    (void)group_size;
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + token * hidden_size;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_stride;
    __nv_bfloat16* out = output + token * hidden_size;

    // 4-wide BF16 loads: process 4 elements per iteration via 64-bit reads.
    // Register cache: store x values to avoid re-reading in pass 2.
    // Max 16 elements per thread (supports hidden_size up to 16*1024 = 16K).
    const unsigned int quad_size = hidden_size / 4;
    const unsigned long long* x64 = (const unsigned long long*)x;

    float x_cache[16];
    float sum_sq = 0.0f;
    unsigned int n_cached = 0;

    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        unsigned long long v = x64[i];
        float f0, f1, f2, f3;
        unpack_bf16x2((unsigned int)v, f0, f1);
        unpack_bf16x2((unsigned int)(v >> 32), f2, f3);
        x_cache[n_cached]     = f0;
        x_cache[n_cached + 1] = f1;
        x_cache[n_cached + 2] = f2;
        x_cache[n_cached + 3] = f3;
        n_cached += 4;
        sum_sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    }

    // Block-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Pass 2: Apply normalization + gate using cached x values (no re-read of input).
    // 4-wide vectorized weight and gate loads, 4-wide output stores.
    const unsigned long long* g64 = (const unsigned long long*)g;
    const unsigned long long* w64 = (const unsigned long long*)weight;
    unsigned long long* out64 = (unsigned long long*)out;

    unsigned int ci = 0;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        float f0 = x_cache[ci];
        float f1 = x_cache[ci + 1];
        float f2 = x_cache[ci + 2];
        float f3 = x_cache[ci + 3];
        ci += 4;

        unsigned long long wv = w64[i];
        float w0, w1, w2, w3;
        unpack_bf16x2((unsigned int)wv, w0, w1);
        unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

        unsigned long long gv = g64[i];
        float g0, g1, g2, g3;
        unpack_bf16x2((unsigned int)gv, g0, g1);
        unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);

        float s0 = 1.0f / (1.0f + expf(-g0));  // sigmoid
        float s1 = 1.0f / (1.0f + expf(-g1));  // sigmoid
        float s2 = 1.0f / (1.0f + expf(-g2));  // sigmoid
        float s3 = 1.0f / (1.0f + expf(-g3));  // sigmoid

        unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
        unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
        out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    }
}

// FP32-input variant: accepts GDN output in FP32 (no BF16 truncation in the
// recurrent path). Gate is still BF16 (from Z projection), weight is BF16,
// output is BF16 (feeds into the BF16 output projection).
extern "C" __global__ void gated_rms_norm_f32_input(
    const float* __restrict__ input,              // [num_tokens, hidden_size] FP32
    const __nv_bfloat16* __restrict__ gate,       // [num_tokens, gate_stride]
    const __nv_bfloat16* __restrict__ weight,     // [hidden_size]
    __nv_bfloat16* __restrict__ output,            // [num_tokens, hidden_size]
    unsigned int hidden_size,
    float eps,
    unsigned int gate_stride,
    unsigned int group_size
) {
    atlas_pdl_enter();
    (void)group_size;
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const float* x = input + token * hidden_size;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_stride;
    __nv_bfloat16* out = output + token * hidden_size;

    // Pass 1: compute sum of squares (FP32 input — no BF16 unpack needed)
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float f = x[i];
        sum_sq += f * f;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Pass 2: Apply normalization + gate (re-read FP32 from L1 cache)
    const unsigned long long* g64 = (const unsigned long long*)g;
    const unsigned long long* w64 = (const unsigned long long*)weight;
    unsigned long long* out64 = (unsigned long long*)out;

    const unsigned int quad_size = hidden_size / 4;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        unsigned int base = i * 4;
        float f0 = x[base];
        float f1 = x[base + 1];
        float f2 = x[base + 2];
        float f3 = x[base + 3];

        unsigned long long wv = w64[i];
        float w0, w1, w2, w3;
        unpack_bf16x2((unsigned int)wv, w0, w1);
        unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

        unsigned long long gv = g64[i];
        float g0, g1, g2, g3;
        unpack_bf16x2((unsigned int)gv, g0, g1);
        unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);

        float s0 = g0 / (1.0f + expf(-g0));
        float s1 = g1 / (1.0f + expf(-g1));
        float s2 = g2 / (1.0f + expf(-g2));
        float s3 = g3 / (1.0f + expf(-g3));

        unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
        unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
        out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    }
}

// Sigmoid-gated FP32-input variant. See gated_rms_norm_sigmoid above for why this is a
// copy rather than a template: `gated_rms_norm_f32_input` must stay byte-reproducible, and the
// only difference here is the four gate lines.
extern "C" __global__ void gated_rms_norm_f32_input_sigmoid(
    const float* __restrict__ input,              // [num_tokens, hidden_size] FP32
    const __nv_bfloat16* __restrict__ gate,       // [num_tokens, gate_stride]
    const __nv_bfloat16* __restrict__ weight,     // [hidden_size]
    __nv_bfloat16* __restrict__ output,            // [num_tokens, hidden_size]
    unsigned int hidden_size,
    float eps,
    unsigned int gate_stride,
    unsigned int group_size
) {
    atlas_pdl_enter();
    (void)group_size;
    unsigned int token = blockIdx.x;
    unsigned int tid = threadIdx.x;

    const float* x = input + token * hidden_size;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_stride;
    __nv_bfloat16* out = output + token * hidden_size;

    // Pass 1: compute sum of squares (FP32 input — no BF16 unpack needed)
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden_size; i += blockDim.x) {
        float f = x[i];
        sum_sq += f * f;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)hidden_size + eps);

    // Pass 2: Apply normalization + gate (re-read FP32 from L1 cache)
    const unsigned long long* g64 = (const unsigned long long*)g;
    const unsigned long long* w64 = (const unsigned long long*)weight;
    unsigned long long* out64 = (unsigned long long*)out;

    const unsigned int quad_size = hidden_size / 4;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        unsigned int base = i * 4;
        float f0 = x[base];
        float f1 = x[base + 1];
        float f2 = x[base + 2];
        float f3 = x[base + 3];

        unsigned long long wv = w64[i];
        float w0, w1, w2, w3;
        unpack_bf16x2((unsigned int)wv, w0, w1);
        unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

        unsigned long long gv = g64[i];
        float g0, g1, g2, g3;
        unpack_bf16x2((unsigned int)gv, g0, g1);
        unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);

        float s0 = 1.0f / (1.0f + expf(-g0));
        float s1 = 1.0f / (1.0f + expf(-g1));
        float s2 = 1.0f / (1.0f + expf(-g2));
        float s3 = 1.0f / (1.0f + expf(-g3));

        unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
        unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
        out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    }
}

// Batched Gated RMS Norm for prefill: processes all (head, token) pairs
// in a single kernel launch instead of N separate launches per actual token.
//
// Grid: (heads_per_token, num_actual_tokens, 1)
// Block: (min(head_dim, 1024), 1, 1)
extern "C" __global__ void gated_rms_norm_prefill(
    const __nv_bfloat16* __restrict__ input,   // GDN output base
    const __nv_bfloat16* __restrict__ gate,    // Z gate base
    const __nv_bfloat16* __restrict__ weight,  // [head_dim]
    __nv_bfloat16* __restrict__ output,         // normed output base
    unsigned int head_dim,
    float eps,
    unsigned int input_token_stride,            // BF16 elements between actual tokens in input/output
    unsigned int gate_token_stride              // BF16 elements between actual tokens in gate
) {
    unsigned int head = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + (unsigned long long)token * input_token_stride + head * head_dim;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_token_stride + head * head_dim;
    __nv_bfloat16* out = output + (unsigned long long)token * input_token_stride + head * head_dim;

    const unsigned int quad_size = head_dim / 4;
    const unsigned long long* x64 = (const unsigned long long*)x;

    float x_cache[16];
    float sum_sq = 0.0f;
    unsigned int n_cached = 0;

    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        unsigned long long v = x64[i];
        float f0, f1, f2, f3;
        unpack_bf16x2((unsigned int)v, f0, f1);
        unpack_bf16x2((unsigned int)(v >> 32), f2, f3);
        x_cache[n_cached]     = f0;
        x_cache[n_cached + 1] = f1;
        x_cache[n_cached + 2] = f2;
        x_cache[n_cached + 3] = f3;
        n_cached += 4;
        sum_sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    }

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)head_dim + eps);

    const unsigned long long* g64 = (const unsigned long long*)g;
    const unsigned long long* w64 = (const unsigned long long*)weight;
    unsigned long long* out64 = (unsigned long long*)out;

    unsigned int ci = 0;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        float f0 = x_cache[ci];
        float f1 = x_cache[ci + 1];
        float f2 = x_cache[ci + 2];
        float f3 = x_cache[ci + 3];
        ci += 4;

        unsigned long long wv = w64[i];
        float w0, w1, w2, w3;
        unpack_bf16x2((unsigned int)wv, w0, w1);
        unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

        unsigned long long gv = g64[i];
        float g0, g1, g2, g3;
        unpack_bf16x2((unsigned int)gv, g0, g1);
        unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);

        float s0 = g0 / (1.0f + expf(-g0));
        float s1 = g1 / (1.0f + expf(-g1));
        float s2 = g2 / (1.0f + expf(-g2));
        float s3 = g3 / (1.0f + expf(-g3));

        unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
        unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
        out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    }
}

// Sigmoid-gated prefill variant. See gated_rms_norm_sigmoid above for why this is a
// copy rather than a template: `gated_rms_norm_prefill` must stay byte-reproducible, and the
// only difference here is the four gate lines.
extern "C" __global__ void gated_rms_norm_prefill_sigmoid(
    const __nv_bfloat16* __restrict__ input,   // GDN output base
    const __nv_bfloat16* __restrict__ gate,    // Z gate base
    const __nv_bfloat16* __restrict__ weight,  // [head_dim]
    __nv_bfloat16* __restrict__ output,         // normed output base
    unsigned int head_dim,
    float eps,
    unsigned int input_token_stride,            // BF16 elements between actual tokens in input/output
    unsigned int gate_token_stride              // BF16 elements between actual tokens in gate
) {
    unsigned int head = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int tid = threadIdx.x;

    const __nv_bfloat16* x = input + (unsigned long long)token * input_token_stride + head * head_dim;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_token_stride + head * head_dim;
    __nv_bfloat16* out = output + (unsigned long long)token * input_token_stride + head * head_dim;

    const unsigned int quad_size = head_dim / 4;
    const unsigned long long* x64 = (const unsigned long long*)x;

    float x_cache[16];
    float sum_sq = 0.0f;
    unsigned int n_cached = 0;

    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        unsigned long long v = x64[i];
        float f0, f1, f2, f3;
        unpack_bf16x2((unsigned int)v, f0, f1);
        unpack_bf16x2((unsigned int)(v >> 32), f2, f3);
        x_cache[n_cached]     = f0;
        x_cache[n_cached + 1] = f1;
        x_cache[n_cached + 2] = f2;
        x_cache[n_cached + 3] = f3;
        n_cached += 4;
        sum_sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    }

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    float rms = rsqrtf(warp_sums[0] / (float)head_dim + eps);

    const unsigned long long* g64 = (const unsigned long long*)g;
    const unsigned long long* w64 = (const unsigned long long*)weight;
    unsigned long long* out64 = (unsigned long long*)out;

    unsigned int ci = 0;
    for (unsigned int i = tid; i < quad_size; i += blockDim.x) {
        float f0 = x_cache[ci];
        float f1 = x_cache[ci + 1];
        float f2 = x_cache[ci + 2];
        float f3 = x_cache[ci + 3];
        ci += 4;

        unsigned long long wv = w64[i];
        float w0, w1, w2, w3;
        unpack_bf16x2((unsigned int)wv, w0, w1);
        unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);

        unsigned long long gv = g64[i];
        float g0, g1, g2, g3;
        unpack_bf16x2((unsigned int)gv, g0, g1);
        unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);

        float s0 = 1.0f / (1.0f + expf(-g0));
        float s1 = 1.0f / (1.0f + expf(-g1));
        float s2 = 1.0f / (1.0f + expf(-g2));
        float s3 = 1.0f / (1.0f + expf(-g3));

        unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
        unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
        out64[i] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    }
}

// One warp a (head, token) twin of gated_rms_norm_prefill[_sigmoid], for
// head_dim % 4 == 0 and head_dim / 4 <= 32 (one 4-element quad a lane).
// The CTA-per-head kernels launch head_dim threads, of which only warp 0
// holds data when head_dim <= 128: its shuffle tree is the whole sum (the
// other warps and the second stage add exact zeros), so this warp's tree on
// the same quads gives the same sum, rms and output bits. 8 heads a CTA
// instead of one 128-thread CTA each: 32880 CTAs became 4110 at 685 tokens.
// Grid: (ceil(heads * tokens / 8), 1, 1)  Block: (256, 1, 1)
template <bool SIGMOID>
__device__ __forceinline__ void gated_rms_norm_prefill_warp_body(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    unsigned int head_dim,
    float eps,
    unsigned int input_token_stride,
    unsigned int gate_token_stride,
    unsigned int heads,
    unsigned int tokens
) {
    const unsigned int lane = threadIdx.x & 31;
    const unsigned long long item = (unsigned long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (item >= (unsigned long long)heads * tokens) return;
    const unsigned int head = (unsigned int)(item % heads), token = (unsigned int)(item / heads);

    const __nv_bfloat16* x = input + (unsigned long long)token * input_token_stride + head * head_dim;
    const __nv_bfloat16* g = gate + (unsigned long long)token * gate_token_stride + head * head_dim;
    __nv_bfloat16* out = output + (unsigned long long)token * input_token_stride + head * head_dim;
    const unsigned int quad_size = head_dim / 4;
    const bool mine = lane < quad_size;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float sum_sq = 0.0f;
    if (mine) {
        unsigned long long v = ((const unsigned long long*)x)[lane];
        unpack_bf16x2((unsigned int)v, f0, f1);
        unpack_bf16x2((unsigned int)(v >> 32), f2, f3);
        sum_sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float rms = rsqrtf(sum_sq / (float)head_dim + eps);
    if (!mine) return;

    unsigned long long wv = ((const unsigned long long*)weight)[lane];
    float w0, w1, w2, w3;
    unpack_bf16x2((unsigned int)wv, w0, w1);
    unpack_bf16x2((unsigned int)(wv >> 32), w2, w3);
    unsigned long long gv = ((const unsigned long long*)g)[lane];
    float g0, g1, g2, g3;
    unpack_bf16x2((unsigned int)gv, g0, g1);
    unpack_bf16x2((unsigned int)(gv >> 32), g2, g3);
    float s0, s1, s2, s3;
    if (SIGMOID) {
        s0 = 1.0f / (1.0f + expf(-g0));
        s1 = 1.0f / (1.0f + expf(-g1));
        s2 = 1.0f / (1.0f + expf(-g2));
        s3 = 1.0f / (1.0f + expf(-g3));
    } else {
        s0 = g0 / (1.0f + expf(-g0));
        s1 = g1 / (1.0f + expf(-g1));
        s2 = g2 / (1.0f + expf(-g2));
        s3 = g3 / (1.0f + expf(-g3));
    }
    unsigned int lo = pack_bf16x2(f0 * rms * w0 * s0, f1 * rms * w1 * s1);
    unsigned int hi = pack_bf16x2(f2 * rms * w2 * s2, f3 * rms * w3 * s3);
    ((unsigned long long*)out)[lane] = ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

extern "C" __global__ void __launch_bounds__(256) gated_rms_norm_prefill_warp(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ output,
    unsigned int head_dim, float eps, unsigned int input_token_stride,
    unsigned int gate_token_stride, unsigned int heads, unsigned int tokens) {
    gated_rms_norm_prefill_warp_body<false>(input, gate, weight, output, head_dim, eps,
        input_token_stride, gate_token_stride, heads, tokens);
}
extern "C" __global__ void __launch_bounds__(256) gated_rms_norm_prefill_warp_sigmoid(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ output,
    unsigned int head_dim, float eps, unsigned int input_token_stride,
    unsigned int gate_token_stride, unsigned int heads, unsigned int tokens) {
    gated_rms_norm_prefill_warp_body<true>(input, gate, weight, output, head_dim, eps,
        input_token_stride, gate_token_stride, heads, tokens);
}


// L2 Normalization (in-place): x[i] = x[i] / sqrt(sum(x^2) + eps)
//
// Used for Q/K normalization in Gated Delta Net (GDN) attention.
// The model was trained with use_qk_l2norm_in_kernel=True, meaning
// Q and K are L2-normalized per head before the delta rule update.
// Without this, the state matrix grows unboundedly → garbage output.
//
// Supports multi-token batching: Grid: (num_heads, num_tokens, 1)
// For single-token (decode): Grid: (num_heads, 1, 1), stride = num_heads * head_dim
// Block: (min(head_dim, 1024), 1, 1)
extern "C" __global__ void l2_norm_bf16(
    __nv_bfloat16* __restrict__ data,  // [num_tokens, stride] — modified in-place
    unsigned int head_dim,
    float eps,
    unsigned int stride               // elements between tokens (>= num_heads * head_dim)
) {
#if defined(__HIP_PLATFORM_AMD__)
    // Wave 26 (gfx1151): warp-per-head fast path for head_dim=128 (8 heads/CTA,
    // single uint2 register load, v_dot2_f32_bf16, pure __shfl_xor_sync, zero
    // LDS/barriers, 8x fewer CTAs, 2x fewer DRAM reads).
    if (head_dim == 128u && blockDim.x == 256u) {
        const unsigned int warp_id = threadIdx.x >> 5;
        const unsigned int lane_id = threadIdx.x & 31u;
        const unsigned int head = blockIdx.x * 8u + warp_id;
        const unsigned int token = blockIdx.y;
        uint2* x64 = reinterpret_cast<uint2*>(
            data + (unsigned long long)token * stride + (unsigned long long)head * 128u);
        const uint2 v = x64[lane_id];
        float sum_sq = 0.0f;
        asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(sum_sq) : "v"(v.x), "v"(v.x));
        asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(sum_sq) : "v"(v.y), "v"(v.y));
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_norm = rsqrtf(sum_sq + eps);
        float f0, f1, f2, f3;
        unpack_bf16x2(v.x, f0, f1);
        unpack_bf16x2(v.y, f2, f3);
        uint2 out;
        out.x = pack_bf16x2(f0 * inv_norm, f1 * inv_norm);
        out.y = pack_bf16x2(f2 * inv_norm, f3 * inv_norm);
        x64[lane_id] = out;
        return;
    }
#endif
    unsigned int head = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int tid = threadIdx.x;

    __nv_bfloat16* x = data + (unsigned long long)token * stride + head * head_dim;

    // Step 1: Compute sum of squares — vectorized 2-wide
    float sum_sq = 0.0f;
    const unsigned int half_size = head_dim / 2;
    const unsigned int* x32 = (const unsigned int*)x;

    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float v0, v1;
        unpack_bf16x2(x32[i], v0, v1);
        sum_sq += v0 * v0 + v1 * v1;
    }
    if ((head_dim & 1) && tid == 0) {
        float val = __bfloat162float(x[head_dim - 1]);
        sum_sq += val * val;
    }

    // Block-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[32];
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32;

    if (lane_id == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < (blockDim.x + 31) / 32) ? warp_sums[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) warp_sums[0] = val;
    }
    __syncthreads();

    // Step 2: Normalize in-place
    float inv_norm = rsqrtf(warp_sums[0] + eps);

    unsigned int* out32 = (unsigned int*)x;
    for (unsigned int i = tid; i < half_size; i += blockDim.x) {
        float v0, v1;
        unpack_bf16x2(x32[i], v0, v1);
        out32[i] = pack_bf16x2(v0 * inv_norm, v1 * inv_norm);
    }
    if ((head_dim & 1) && tid == 0) {
        float val = __bfloat162float(x[head_dim - 1]);
        x[head_dim - 1] = __float2bfloat16(val * inv_norm);
    }
}

// ── Offset-convention warp-per-row RMS norm ─────────────────────────────
//
// The warp-per-row structure from rms_norm_vanilla_warp_row (one warp owns
// one row: pure __shfl_xor_sync reduction, no shared memory, no barrier, 8
// rows per block), applied to the OFFSET-FROM-1 convention this module
// implements: out = x * rms * (1 + weight).
//
// Why: the block-per-row rms_norm above runs ~43x above its bandwidth floor
// when the row is head_dim (128-256) elements and the prefill call passes
// num_rows = num_heads * seq_len — at ISL 823 with 24 Q heads that is 19,752
// blocks of 128 threads, each taking a barrier to reduce a 512-byte row.
// Measured 52 ms/layer against a ~0.13 ms bandwidth floor (Q+K = 24 MB
// moved): launch/occupancy bound, not bandwidth bound. The Qwen3.8 dense
// port (model_type qwen3_5) hits exactly this shape on every attention
// layer's Q and K norms.
//
// Same formula as the block kernel in this file — FP32 accumulate, mean over
// hidden_size, rsqrtf(mean + eps), OFFSET `(1 + w)` scaling. The reduction
// ORDER differs from the block kernel (warp shuffle vs shared-memory tree),
// so results are equivalent but not bit-identical — same caveat as the
// vanilla warp_row variant.
#define RMSN_ROWS_PER_BLOCK 8

extern "C" __global__ void rms_norm_offset_warp_row(
    const __nv_bfloat16* __restrict__ input,   // [num_rows, hidden_size]
    const __nv_bfloat16* __restrict__ weight,  // [hidden_size] (offset from 1)
    __nv_bfloat16* __restrict__ output,        // [num_rows, hidden_size]
    unsigned int num_rows,
    unsigned int hidden_size,
    float eps
) {
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int row = blockIdx.x * RMSN_ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= num_rows) return;

    const size_t base = (size_t)row * hidden_size;
    const unsigned int half_size = hidden_size >> 1;
    const unsigned int* x32 = (const unsigned int*)(input + base);
    const unsigned int* w32 = (const unsigned int*)weight;
    unsigned int* out32 = (unsigned int*)(output + base);

    float sum_sq = 0.0f;
    for (unsigned int i = lane; i < half_size; i += 32) {
        float v0, v1;
        unpack_bf16x2(x32[i], v0, v1);
        sum_sq += v0 * v0 + v1 * v1;
    }
    if ((hidden_size & 1) && lane == 0) {
        float val = __bfloat162float(input[base + hidden_size - 1]);
        sum_sq += val * val;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    const float rms = rsqrtf(sum_sq / (float)hidden_size + eps);

    for (unsigned int i = lane; i < half_size; i += 32) {
        float xv0, xv1, wv0, wv1;
        unpack_bf16x2(x32[i], xv0, xv1);
        unpack_bf16x2(w32[i], wv0, wv1);
        out32[i] = pack_bf16x2(xv0 * rms * (1.0f + wv0), xv1 * rms * (1.0f + wv1));
    }
    if ((hidden_size & 1) && lane == 0) {
        float val = __bfloat162float(input[base + hidden_size - 1]);
        float w = __bfloat162float(weight[hidden_size - 1]);
        output[base + hidden_size - 1] = __float2bfloat16(val * rms * (1.0f + w));
    }
}
