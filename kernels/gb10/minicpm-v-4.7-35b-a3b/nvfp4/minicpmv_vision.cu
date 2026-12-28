// SPDX-License-Identifier: AGPL-3.0-only

// MiniCPM-V 4.7 vision tower: the ops its two 2x2 mergers need beyond the
// shared ViT kernels (`vision_encoder`). BF16 storage, f32 arithmetic.

#include <cuda_bf16.h>
#include <math.h>

__device__ __forceinline__ float load(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 store(float v) { return __float2bfloat16(v); }

// Exact GELU, in place: x * Phi(x). The output merger is `nn.GELU()`; the
// tower's own layers use the tanh form (`vision_gelu`).
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void minicpmv_gelu_erf(__nv_bfloat16* __restrict__ x, unsigned int n) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = load(x[i]);
    x[i] = store(0.5f * v * erfcf(v * -0.70710678118654752f));
}

// Self-attention inside each window of four adjacent rows: no mask, no
// rotary, scale D^-0.5. One thread per (row, head) of a window.
// Grid: (windows, 1, 1)  Block: (4 * H, 1, 1)
extern "C" __global__ void minicpmv_window_attention(
    const __nv_bfloat16* __restrict__ QKV,  // [4 * windows, 3*H*D]
    __nv_bfloat16* __restrict__ O,          // [4 * windows, H*D]
    unsigned int windows, unsigned int H, unsigned int D) {
    const unsigned int row = threadIdx.x / H, head = threadIdx.x % H;
    if (blockIdx.x >= windows || row >= 4) return;
    const unsigned int hidden = H * D, stride = 3 * hidden;
    const __nv_bfloat16* window = QKV + (size_t)blockIdx.x * 4 * stride + head * D;
    const __nv_bfloat16* q = window + row * stride;

    float score[4], top = -INFINITY;
    for (unsigned int j = 0; j < 4; ++j) {
        const __nv_bfloat16* k = window + j * stride + hidden;
        float s = 0.0f;
        for (unsigned int d = 0; d < D; ++d) s = fmaf(load(q[d]), load(k[d]), s);
        score[j] = s * rsqrtf((float)D);
        top = fmaxf(top, score[j]);
    }
    float sum = 0.0f;
    for (unsigned int j = 0; j < 4; ++j) {
        score[j] = expf(score[j] - top);
        sum += score[j];
    }
    const __nv_bfloat16* v = window + 2 * hidden;
    __nv_bfloat16* out = O + ((size_t)blockIdx.x * 4 + row) * hidden + head * D;
    for (unsigned int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (unsigned int j = 0; j < 4; ++j) acc = fmaf(score[j], load(v[j * stride + d]), acc);
        out[d] = store(acc / sum);
    }
}

// Mean of each window's four rows.
// Grid: (ceil(windows*D/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void minicpmv_window_mean(
    const __nv_bfloat16* __restrict__ src,  // [4 * windows, D]
    __nv_bfloat16* __restrict__ dst,        // [windows, D]
    unsigned int windows, unsigned int D) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= windows * D) return;
    const __nv_bfloat16* s = src + (size_t)(i / D) * 4 * D + i % D;
    dst[i] = store(0.25f * (load(s[0]) + load(s[D]) + load(s[2 * D]) + load(s[3 * D])));
}
