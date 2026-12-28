// SPDX-License-Identifier: AGPL-3.0-only

// Atlas Spark — Qwen3-VL Vision Encoder CUDA Kernels
//
// All ops use BF16 storage for weights; computations use f32 accumulators.
// Kernels run once per prefill (P ≤ 400 patches), so simplicity > performance.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#if defined(__HIP_PLATFORM_AMD__)
#include "atlas_ptx_emu.h"
#endif

// ── Helpers ──────────────────────────────────────────────────────────────────

__device__ inline float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
__device__ inline __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

// ── GEMM: C[M,N] = A[M,K] @ B[N,K]^T + bias[N]  (BF16 A, BF16 B, BF16 C) ──
// Grid: (ceil(N/32), ceil(M/32), 1)  Block: (32, 32, 1)
extern "C" __global__
void vision_gemm_bias(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const __nv_bfloat16* __restrict__ B,   // [N, K]  (transposed)
    const __nv_bfloat16* __restrict__ bias,// [N]
    __nv_bfloat16* __restrict__ C,         // [M, N]
    unsigned int M, unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.y * 32 + threadIdx.y;
    unsigned int col = blockIdx.x * 32 + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        acc += bf16_to_f32(A[row * K + k]) * bf16_to_f32(B[col * K + k]);
    }
    acc += bf16_to_f32(bias[col]);
    C[row * N + col] = f32_to_bf16(acc);
}

// ── GEMM: C[M,N] = A[M,K] @ B[K,N] + bias[N]  (B is NOT transposed) ──
// Grid: (ceil(N/32), ceil(M/32), 1)  Block: (32, 32, 1)
extern "C" __global__
void vision_gemm_bias_nn(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const __nv_bfloat16* __restrict__ B,   // [K, N]
    const __nv_bfloat16* __restrict__ bias,// [N]
    __nv_bfloat16* __restrict__ C,         // [M, N]
    unsigned int M, unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.y * 32 + threadIdx.y;
    unsigned int col = blockIdx.x * 32 + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        acc += bf16_to_f32(A[row * K + k]) * bf16_to_f32(B[k * N + col]);
    }
    acc += bf16_to_f32(bias[col]);
    C[row * N + col] = f32_to_bf16(acc);
}

// ── Row-broadcast bias add: C[m,n] += bias[n] (in-place) ──
// Used to fuse the bias for the tensor-core GEMM path (dense_gemm_bf16_pipelined,
// ~40× the naive vision_gemm_bias) which has no built-in bias epilogue. The ViT
// GEMMs (QKV/proj/fc1/fc2 × 27 blocks + merger + patch_embed) dominate image
// prefill (~5s/image on the scalar kernel); pipelined-GEMM + this add is the fix.
extern "C" __global__ void vision_add_bias(
    __nv_bfloat16* __restrict__ C,         // [M, N] in-place
    const __nv_bfloat16* __restrict__ bias,// [N]
    unsigned int M, unsigned int N
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)M * N) return;
    unsigned int col = (unsigned int)(idx % N);
    C[idx] = f32_to_bf16(bf16_to_f32(C[idx]) + bf16_to_f32(bias[col]));
}

// ── LayerNorm: x = (x - mean) / sqrt(var + eps) * w + b ──
// One block per row.  Block: (min(D, 1024), 1, 1)
extern "C" __global__
void vision_layer_norm(
    __nv_bfloat16* __restrict__ x,         // [N, D] in-place
    const __nv_bfloat16* __restrict__ w,   // [D]
    const __nv_bfloat16* __restrict__ b,   // [D]
    unsigned int N, unsigned int D,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= N) return;

    __nv_bfloat16* row_ptr = x + row * D;

    // Compute mean.
    float sum = 0.0f;
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += bf16_to_f32(row_ptr[i]);
    }
    // Warp reduce.
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float smem_sum[32];
    if (threadIdx.x % 32 == 0) smem_sum[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < (blockDim.x + 31) / 32) sum = smem_sum[threadIdx.x];
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float mean_val;
    if (threadIdx.x == 0) mean_val = sum / D;
    __syncthreads();

    // Compute variance.
    float var = 0.0f;
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = bf16_to_f32(row_ptr[i]) - mean_val;
        var += diff * diff;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        var += __shfl_down_sync(0xffffffff, var, offset);
    __shared__ float smem_var[32];
    if (threadIdx.x % 32 == 0) smem_var[threadIdx.x / 32] = var;
    __syncthreads();
    if (threadIdx.x < (blockDim.x + 31) / 32) var = smem_var[threadIdx.x];
    for (int offset = 16; offset > 0; offset >>= 1)
        var += __shfl_down_sync(0xffffffff, var, offset);
    __shared__ float inv_std;
    if (threadIdx.x == 0) inv_std = rsqrtf(var / D + eps);
    __syncthreads();

    // Normalize and scale.
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        float val = (bf16_to_f32(row_ptr[i]) - mean_val) * inv_std;
        val = val * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
        row_ptr[i] = f32_to_bf16(val);
    }
}

// ── LayerNorm src → dst (may alias), bit-identical to vision_layer_norm ──
// vision_layer_norm runs one 1024-thread CTA per row: three passes over global
// memory behind 1024-thread barriers, one CTA an SM. This replays that launch's
// 32 warps on 8 (real warp r takes the warps r, r+8, r+16, r+24): every thread
// sums the same elements in the same order and the same shuffle trees combine
// them, so the mean, the inverse deviation and every output are the original's
// bits. Valid for D >= 1024 with D % 32 == 0 (the original's 1024 threads, all
// 32 warps full); the caller keeps vision_layer_norm otherwise.
// Grid: (N, 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) vision_layer_norm_to(
    const __nv_bfloat16* src,            // [N, D]
    __nv_bfloat16* dst,                  // [N, D]; may be src
    const __nv_bfloat16* __restrict__ w, // [D]
    const __nv_bfloat16* __restrict__ b, // [D]
    unsigned int N, unsigned int D,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* s = src + (size_t)row * D;
    __nv_bfloat16* d = dst + (size_t)row * D;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float red[32];
    __shared__ float stat;

    // Mean: the original thread t = v*32 + lane sums s[t], s[t+1024], ...
    for (unsigned int v = warp; v < 32; v += 8) {
        float sum = 0.0f;
        for (unsigned int i = v * 32 + lane; i < D; i += 1024) {
            sum += bf16_to_f32(s[i]);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) red[v] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = red[lane];
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) stat = sum / D;
    }
    __syncthreads();
    const float mean_val = stat;
    __syncthreads();  // red and stat are reused below

    // Variance, the same way.
    for (unsigned int v = warp; v < 32; v += 8) {
        float var = 0.0f;
        for (unsigned int i = v * 32 + lane; i < D; i += 1024) {
            float diff = bf16_to_f32(s[i]) - mean_val;
            var += diff * diff;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            var += __shfl_down_sync(0xffffffff, var, offset);
        if (lane == 0) red[v] = var;
    }
    __syncthreads();
    if (warp == 0) {
        float var = red[lane];
        for (int offset = 16; offset > 0; offset >>= 1)
            var += __shfl_down_sync(0xffffffff, var, offset);
        if (lane == 0) stat = rsqrtf(var / D + eps);
    }
    __syncthreads();
    const float inv_std = stat;

    // Normalize and scale: each element is read before the same thread
    // writes it, so dst may alias src.
    for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
        float val = (bf16_to_f32(s[i]) - mean_val) * inv_std;
        val = val * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
        d[i] = f32_to_bf16(val);
    }
}

// ── Add residual in-place: dst[i] += src[i] ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_add_inplace(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

// ── Add positional embeddings: x[i*D .. (i+1)*D] += pos[i*D .. (i+1)*D] ──
// Identical to add_inplace but with a separate pos_embed source.
// Reuse vision_add_inplace for this.

// ── GELU activation (in-place): x[i] = x[i] * Φ(x[i]*√2) ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
#define SQRT2F 1.41421356237f
extern "C" __global__
void vision_gelu(
    __nv_bfloat16* __restrict__ x,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    // tanh-approximation GELU (matches PyTorch's "gelu_pytorch_tanh", which
    // the Qwen3-VL vision config declares via `hidden_act: "gelu_pytorch_tanh"`).
    // Exact GELU via erf differs by ~1e-4 per value; that error compounds
    // across all 27 ViT blocks and was the tail-end of what was keeping
    // specific image recognition from landing.
    //   GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    const float SQRT_2_OVER_PI = 0.7978845608028654f; // sqrt(2/π)
    const float COEFF = 0.044715f;
    float inner = SQRT_2_OVER_PI * (v + COEFF * v * v * v);
    x[i] = f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
}

// ── Scaled dot-product attention + 2D rotary pos emb on Q/K ──
// seq tokens, num_heads heads, head_dim D.
// QKV layout: [seq, 3*H*D] fused.
// rope_cos, rope_sin: [seq, D] precomputed BF16 tables. For each query
// and key token `t` at head dim `d`, the rotary transform is:
//   rotated[d]      = x[d]       * cos[t,d]       - x[d + D/2] * sin[t,d]       (for d < D/2)
//   rotated[d]      = x[d]       * cos[t,d]       + x[d - D/2] * sin[t,d]       (for d ≥ D/2)
// The rope buffers are prebuilt to already reflect the sign pattern of
// the HF `rotate_half` helper, so the kernel only needs to read the
// partner dim (d ± D/2) with the appropriate sign.
// Grid: (seq, num_heads, 1)  Block: (32, 1, 1)
extern "C" __global__
void vision_attention_rope(
    const __nv_bfloat16* __restrict__ QKV, // [seq, 3*H*D]
    __nv_bfloat16* __restrict__ O,          // [seq, H*D]
    const __nv_bfloat16* __restrict__ rope_cos, // [seq, D]
    const __nv_bfloat16* __restrict__ rope_sin, // [seq, D]
    unsigned int seq, unsigned int H, unsigned int D
) {
    unsigned int qi = blockIdx.x;  // query token index
    unsigned int h  = blockIdx.y;  // head index
    if (qi >= seq || h >= H) return;

    unsigned int stride_qkv = 3 * H * D;
    float scale = rsqrtf((float)D);
    unsigned int half_D = D / 2;

    // Pointers into QKV for this head.
    const __nv_bfloat16* Q_row = QKV + qi * stride_qkv + h * D;          // Q

    // Shared memory: first seq floats for scores, then 2*D floats for
    // this query's pre-rotated Q (cached across all seq kj iterations).
    extern __shared__ float smem[]; // [seq + 2*D]
    float* scores  = smem;
    float* q_rope  = smem + seq;              // [D]
    // (no separate q_rot buffer: we can recompute rotation from q_rope
    // on the fly for K below, but Q needs its own since it's fixed).

    // 1. Rotate Q once per query (all key iterations share it). Each
    //    thread handles a strided slice of D; use all 32 lanes.
    for (unsigned int d = threadIdx.x; d < D; d += blockDim.x) {
        float q_val   = bf16_to_f32(Q_row[d]);
        float q_part  = (d < half_D) ? bf16_to_f32(Q_row[d + half_D])
                                     : bf16_to_f32(Q_row[d - half_D]);
        float q_rot   = (d < half_D) ? -q_part : q_part;
        float q_cos_v = bf16_to_f32(rope_cos[qi * D + d]);
        float q_sin_v = bf16_to_f32(rope_sin[qi * D + d]);
        q_rope[d] = q_val * q_cos_v + q_rot * q_sin_v;
    }
    __syncthreads();

    // 2. Attention scores: rotate K on the fly, dot with cached Q.
    for (unsigned int kj = 0; kj < seq; ++kj) {
        const __nv_bfloat16* K_row = QKV + kj * stride_qkv + H * D + h * D;
        float dot = 0.0f;
        for (unsigned int d = threadIdx.x; d < D; d += blockDim.x) {
            float k_val   = bf16_to_f32(K_row[d]);
            float k_part  = (d < half_D) ? bf16_to_f32(K_row[d + half_D])
                                         : bf16_to_f32(K_row[d - half_D]);
            float k_rot   = (d < half_D) ? -k_part : k_part;
            float k_cos_v = bf16_to_f32(rope_cos[kj * D + d]);
            float k_sin_v = bf16_to_f32(rope_sin[kj * D + d]);
            float k_r     = k_val * k_cos_v + k_rot * k_sin_v;
            dot += q_rope[d] * k_r;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        if (threadIdx.x == 0) scores[kj] = dot * scale;
        __syncthreads();
    }

    // Softmax over scores.
    if (threadIdx.x == 0) {
        float max_s = -1e30f;
        for (unsigned int j = 0; j < seq; ++j) max_s = fmaxf(max_s, scores[j]);
        float sum_exp = 0.0f;
        for (unsigned int j = 0; j < seq; ++j) {
            scores[j] = expf(scores[j] - max_s);
            sum_exp += scores[j];
        }
        float inv_sum = 1.0f / sum_exp;
        for (unsigned int j = 0; j < seq; ++j) scores[j] *= inv_sum;
    }
    __syncthreads();

    // Weighted sum of values.
    for (unsigned int d = threadIdx.x; d < D; d += blockDim.x) {
        float out = 0.0f;
        for (unsigned int vj = 0; vj < seq; ++vj) {
            const __nv_bfloat16* V_row = QKV + vj * stride_qkv + 2 * H * D + h * D;
            out += scores[vj] * bf16_to_f32(V_row[d]);
        }
        O[qi * H * D + h * D + d] = f32_to_bf16(out);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GEMM-based ViT SDPA (fast replacement for vision_attention_rope).
// Pipeline per image: vit_rope_deinterleave → [per head: dense_gemm_bf16_f32out
// QKᵀ → vit_softmax_rows → dense_gemm_bf16_pipelined P·V → vit_scatter_head].
// Semantics IDENTICAL to vision_attention_rope: interleaved QKV strides,
// rotate-half 2D RoPE on Q,K only, scale=rsqrt(D), non-causal max-subtracted
// softmax. The two GEMMs run on BF16 tensor cores; rope/softmax/scatter are
// memory-bound element passes.
// ─────────────────────────────────────────────────────────────────────────────

// (A) Deinterleave QKV[seq,3*H*D] → head-contiguous rotated Qr,Kr [H,seq,D] and
//     TRANSPOSED Vt [H,D,seq]. V is pre-transposed so GEMM2 (which computes
//     A·Bᵀ) yields P·V. One thread per (token,head,d) element.
//     grid = ( ceil(seq*D/256), H, 1 ), block = (256,1,1)
extern "C" __global__
void vit_rope_deinterleave(
    const __nv_bfloat16* __restrict__ QKV,      // [seq, 3*H*D] interleaved
    __nv_bfloat16* __restrict__ Qr,             // [H, seq, D]
    __nv_bfloat16* __restrict__ Kr,             // [H, seq, D]
    __nv_bfloat16* __restrict__ Vt,             // [H, D, seq]  (transposed!)
    const __nv_bfloat16* __restrict__ rope_cos, // [seq, D]
    const __nv_bfloat16* __restrict__ rope_sin, // [seq, D]
    unsigned int seq, unsigned int H, unsigned int D)
{
    unsigned int h   = blockIdx.y;
    unsigned int lin = blockIdx.x * blockDim.x + threadIdx.x; // tok*D + d
    if (h >= H || lin >= seq * D) return;
    unsigned int tok = lin / D;
    unsigned int d   = lin % D;
    unsigned int half_D = D / 2;

    unsigned int stride_qkv = 3u * H * D;
    const __nv_bfloat16* Q_row = QKV + (size_t)tok * stride_qkv + 0u * H * D + h * D;
    const __nv_bfloat16* K_row = QKV + (size_t)tok * stride_qkv + 1u * H * D + h * D;
    const __nv_bfloat16* V_row = QKV + (size_t)tok * stride_qkv + 2u * H * D + h * D;

    float cos_v = bf16_to_f32(rope_cos[(size_t)tok * D + d]);
    float sin_v = bf16_to_f32(rope_sin[(size_t)tok * D + d]);

    // Q rotate-half (matches the legacy kernel's formula exactly)
    float qv    = bf16_to_f32(Q_row[d]);
    float qpart = (d < half_D) ? bf16_to_f32(Q_row[d + half_D])
                               : bf16_to_f32(Q_row[d - half_D]);
    float qrot  = (d < half_D) ? -qpart : qpart;
    float q_r   = qv * cos_v + qrot * sin_v;

    // K rotate-half
    float kv    = bf16_to_f32(K_row[d]);
    float kpart = (d < half_D) ? bf16_to_f32(K_row[d + half_D])
                               : bf16_to_f32(K_row[d - half_D]);
    float krot  = (d < half_D) ? -kpart : kpart;
    float k_r   = kv * cos_v + krot * sin_v;

    size_t hc = (size_t)h * seq * D + (size_t)tok * D + d;   // Qr/Kr [H,seq,D]
    Qr[hc] = f32_to_bf16(q_r);
    Kr[hc] = f32_to_bf16(k_r);
    // Vt [H,D,seq]: index h*D*seq + d*seq + tok  (d,tok swapped = transpose).
    // Null for vit_flash_attention_d72, which reads V from QKV: these strided
    // 2-byte stores were most of this kernel's time.
    if (Vt) Vt[(size_t)h * D * seq + (size_t)d * seq + (size_t)tok] = V_row[d];
}

// (B) Row softmax over raw scores S[seq,seq] (f32) → probs P[seq,seq] (bf16).
//     scale = rsqrtf(D) folded in here (GEMM1 produced raw Q·Kᵀ). Parallel
//     block-per-row, 3-pass (max / sumexp / normalize). Replaces the legacy
//     single-thread softmax.
//     grid = (seq,1,1), block = (256,1,1)
extern "C" __global__
void vit_softmax_rows(
    const float* __restrict__ S,        // [seq, seq] f32 raw scores
    __nv_bfloat16* __restrict__ P,      // [seq, seq] bf16 probs
    unsigned int seq, unsigned int D)
{
    unsigned int row = blockIdx.x;
    if (row >= seq) return;
    const float* srow = S + (size_t)row * seq;
    __nv_bfloat16* prow = P + (size_t)row * seq;
    float scale = rsqrtf((float)D);

    __shared__ float red[256 / 32];     // one slot per warp
    unsigned int tid  = threadIdx.x;
    unsigned int lane = tid & 31u, warp = tid >> 5;

    // pass 1: row max
    float m = -1e30f;
    for (unsigned int j = tid; j < seq; j += blockDim.x)
        m = fmaxf(m, srow[j] * scale);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mm = -1e30f;
        for (unsigned int w = 0; w < blockDim.x / 32; ++w) mm = fmaxf(mm, red[w]);
        red[0] = mm;
    }
    __syncthreads();
    float row_max = red[0];

    // pass 2: sum exp
    float s = 0.0f;
    for (unsigned int j = tid; j < seq; j += blockDim.x)
        s += expf(srow[j] * scale - row_max);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (unsigned int w = 0; w < blockDim.x / 32; ++w) ss += red[w];
        red[0] = (ss > 0.0f) ? (1.0f / ss) : 0.0f;
    }
    __syncthreads();
    float inv_sum = red[0];

    // pass 3: normalize + store bf16
    for (unsigned int j = tid; j < seq; j += blockDim.x)
        prow[j] = f32_to_bf16(expf(srow[j] * scale - row_max) * inv_sum);
}

// (C) Scatter contiguous Oh[seq,D] → interleaved O[seq, dst_stride] head slot.
//     grid = ( ceil(seq*D/256), 1, 1 ), block = (256,1,1)
extern "C" __global__
void vit_scatter_head(
    const __nv_bfloat16* __restrict__ Oh,  // [seq, D] contiguous
    __nv_bfloat16* __restrict__ O,          // [seq, dst_stride], head-slot base
    unsigned int seq, unsigned int D, unsigned int dst_stride)
{
    unsigned int lin = blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= seq * D) return;
    unsigned int tok = lin / D, d = lin % D;
    O[(size_t)tok * dst_stride + d] = Oh[(size_t)tok * D + d];
}

// ── Spatial merge: reshape [P, D] → [P/S², S²*D] in-place ──
// grid_h × grid_w = P patches; merge_size=2 → groups of 2×2.
// Output shape: [P/(merge_size²), merge_size²*D].
// Grid: (P/(merge_size²), 1, 1)  Block: (merge_size²*D but capped at 1024, 1, 1)
extern "C" __global__
void vision_spatial_merge(
    const __nv_bfloat16* __restrict__ src, // [P, D]
    __nv_bfloat16* __restrict__ dst,        // [P/m², m²*D]
    unsigned int grid_h, unsigned int grid_w,
    unsigned int D, unsigned int merge_size
) {
    unsigned int out_idx = blockIdx.x; // output token index
    unsigned int m  = merge_size;
    unsigned int m2 = m * m;
    unsigned int out_gh = grid_h / m;
    unsigned int out_gw = grid_w / m;
    if (out_idx >= out_gh * out_gw) return;

    unsigned int oh = out_idx / out_gw;
    unsigned int ow = out_idx % out_gw;

    // Gather m×m source patches and concatenate their D features.
    for (unsigned int pi = threadIdx.x; pi < m2 * D; pi += blockDim.x) {
        unsigned int p_local = pi / D;  // which patch in the m×m group
        unsigned int d       = pi % D;  // feature index
        unsigned int ph = oh * m + p_local / m;
        unsigned int pw = ow * m + p_local % m;
        unsigned int src_idx = (ph * grid_w + pw) * D + d;
        dst[out_idx * (m2 * D) + pi] = src[src_idx];
    }
}

// ── Copy f32 → bf16 (for uploading CPU-computed embeddings to GPU) ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

// ── Copy bf16 → bf16 (for pos_embed slice) ──
// Grid: (ceil(n/256), 1, 1)  Block: (256, 1, 1)
extern "C" __global__
void vision_bf16_copy(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// ─────────────────────────────────────────────────────────────────────────────
// (E) Fused tensor-core attention for one image (head_dim 72): replaces the
//     per-head GEMM1 → softmax → GEMM2 → scatter loop with one launch over all
//     heads. Reads the rotated Qr/Kr [H,seq,72] of vit_rope_deinterleave and V
//     straight from the interleaved QKV; writes O[seq,H*72] in its head slots.
//     Same semantics: non-causal, scale rsqrt(72), max-subtracted softmax, f32
//     accumulation; P is rounded to BF16 for P·V as in the GEMM path.
//     grid = ( ceil(seq/64), H, 1 ), block = (128,1,1); seq ≥ 1.
// ─────────────────────────────────────────────────────────────────────────────
#define VIT_FA_D 72
#define VIT_FA_DP 80                   // head dim padded to 5 k16 steps
#define VIT_FA_BM 64
#define VIT_FA_BN 64
#define VIT_FA_KSTRIDE (VIT_FA_DP + 8)
#define VIT_FA_VSTRIDE (VIT_FA_BN + 8)

#if defined(__HIP_PLATFORM_AMD__)
// gfx1151: the same tiles on WMMA 16x16x16 (dense_gemm_tc.cu documents the
// fragments). Both products are computed transposed, S^T = K Q^T and
// O^T = V^T P^T: a WMMA result fixes the column per lane, so each lane then
// owns one query, a row reduction stays inside a lane pair, and P^T is already
// the second operand once the pair exchanges its halves.
typedef __bf16 vit_v16bf __attribute__((ext_vector_type(16)));
typedef float vit_v8f __attribute__((ext_vector_type(8)));

extern "C" __global__ void __launch_bounds__(128) vit_flash_attention_d72(
    const __nv_bfloat16* __restrict__ Qr,   // [H, seq, 72] rotated
    const __nv_bfloat16* __restrict__ Kr,   // [H, seq, 72] rotated
    const __nv_bfloat16* __restrict__ QKV,  // [seq, 3*H*72] (V read from here)
    __nv_bfloat16* __restrict__ O,          // [seq, H*72]
    unsigned int seq, unsigned int H) {
    __shared__ __align__(16) __nv_bfloat16 s_k[VIT_FA_BN][VIT_FA_KSTRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_vt[VIT_FA_DP][VIT_FA_VSTRIDE];
    const unsigned int head = blockIdx.y;
    const unsigned int hidden = H * VIT_FA_D;
    const size_t qkv_stride = 3 * (size_t)hidden;
    const __nv_bfloat16* k_base = Kr + (size_t)head * seq * VIT_FA_D;
    const __nv_bfloat16* v_base = QKV + 2 * (size_t)hidden + head * VIT_FA_D;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned int slot = lane & 15, half = lane >> 4;
    const unsigned int query = blockIdx.x * VIT_FA_BM + warp * 16 + slot;

    // This lane's query, columns 72..79 zero.
    alignas(16) __nv_bfloat16 q_row[VIT_FA_DP] = {};
    if (query < seq) {
        const __nv_bfloat16* q = Qr + ((size_t)head * seq + query) * VIT_FA_D;
        #pragma unroll
        for (int d = 0; d < VIT_FA_D; d += 8)
            *(uint4*)&q_row[d] = *(const uint4*)(q + d);
    }
    vit_v16bf q[5];
    #pragma unroll
    for (int ks = 0; ks < 5; ++ks) memcpy(&q[ks], &q_row[ks * 16], 32);

    // The pads of both tiles stay zero for the whole kernel.
    for (unsigned int key = threadIdx.x; key < VIT_FA_BN; key += 128)
        *(uint4*)&s_k[key][VIT_FA_D] = make_uint4(0, 0, 0, 0);
    for (unsigned int c = threadIdx.x; c < (VIT_FA_DP - VIT_FA_D) * (VIT_FA_BN / 8); c += 128)
        *(uint4*)&s_vt[VIT_FA_D + c / (VIT_FA_BN / 8)][c % (VIT_FA_BN / 8) * 8] =
            make_uint4(0, 0, 0, 0);

    const float scale_log2 = rsqrtf((float)VIT_FA_D) * 1.4426950408889634f;
    float m = -INFINITY, l = 0.0f;
    vit_v8f o[5];
    #pragma unroll
    for (int dt = 0; dt < 5; ++dt) o[dt] = vit_v8f{0, 0, 0, 0, 0, 0, 0, 0};

    for (unsigned int kv0 = 0; kv0 < seq; kv0 += VIT_FA_BN) {
        __syncthreads();  // the previous tile is no longer being read
        for (unsigned int c = threadIdx.x; c < VIT_FA_BN * (VIT_FA_D / 8); c += 128) {
            unsigned int key = c / (VIT_FA_D / 8), d = (c % (VIT_FA_D / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kv0 + key < seq) {
                kv = *(const uint4*)(k_base + (size_t)(kv0 + key) * VIT_FA_D + d);
                vv = *(const uint4*)(v_base + (size_t)(kv0 + key) * qkv_stride + d);
            }
            *(uint4*)&s_k[key][d] = kv;
            const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) s_vt[d + e][key] = v8[e];
        }
        __syncthreads();

        // s[nt][e]: this query against key kv0 + 16*nt + 2*e + half.
        vit_v8f s[4];
        float top = m;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt] = vit_v8f{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
                vit_v16bf k;
                memcpy(&k, &s_k[nt * 16 + slot][ks * 16], 32);
                s[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k, q[ks], s[nt]);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                bool valid = kv0 + nt * 16 + 2 * e + half < seq;
                s[nt][e] = valid ? s[nt][e] * scale_log2 : -INFINITY;
                top = fmaxf(top, s[nt][e]);
            }
        }
        // Every tile holds a valid key for one of the pair, so this is finite.
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float alpha = exp2f(m - top);
        m = top;
        l *= alpha;
        #pragma unroll
        for (int dt = 0; dt < 5; ++dt) o[dt] *= alpha;

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            alignas(16) __nv_bfloat16 mine[8], other[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float p = exp2f(s[nt][e] - m);
                l += p;
                mine[e] = f32_to_bf16(p);
            }
            #pragma unroll
            for (int w = 0; w < 4; ++w)
                ((unsigned int*)other)[w] =
                    __shfl_xor_sync(0xffffffffu, ((const unsigned int*)mine)[w], 16);
            __nv_bfloat16 both[16];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                both[2 * e] = half ? other[e] : mine[e];
                both[2 * e + 1] = half ? mine[e] : other[e];
            }
            vit_v16bf p;
            memcpy(&p, both, 32);
            #pragma unroll
            for (int dt = 0; dt < 5; ++dt) {
                vit_v16bf v;
                memcpy(&v, &s_vt[dt * 16 + slot][nt * 16], 32);
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v, p, o[dt]);
            }
        }
    }

    l += __shfl_xor_sync(0xffffffffu, l, 16);
    if (query >= seq) return;
    const float inv = 1.0f / l;
    __nv_bfloat16* out = O + (size_t)query * hidden + head * VIT_FA_D;
    #pragma unroll
    for (int dt = 0; dt < 5; ++dt)
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int d = dt * 16 + 2 * e + half;
            if (d < VIT_FA_D) out[d] = f32_to_bf16(o[dt][e] * inv);
        }
}
#else
__device__ __forceinline__ void vit_mma_bf16(float c[4], const unsigned int a[4],
                                             unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int vit_pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&v);
}

extern "C" __global__ void __launch_bounds__(128) vit_flash_attention_d72(
    const __nv_bfloat16* __restrict__ Qr,   // [H, seq, 72] rotated
    const __nv_bfloat16* __restrict__ Kr,   // [H, seq, 72] rotated
    const __nv_bfloat16* __restrict__ QKV,  // [seq, 3*H*72] (V read from here)
    __nv_bfloat16* __restrict__ O,          // [seq, H*72]
    unsigned int seq, unsigned int H) {
    __shared__ __align__(16) __nv_bfloat16 s_k[VIT_FA_BN][VIT_FA_KSTRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_vt[VIT_FA_D][VIT_FA_VSTRIDE];
    const unsigned int head = blockIdx.y;
    const unsigned int hidden = H * VIT_FA_D;
    const size_t qkv_stride = 3 * (size_t)hidden;
    const __nv_bfloat16* q_base = Qr + (size_t)head * seq * VIT_FA_D;
    const __nv_bfloat16* k_base = Kr + (size_t)head * seq * VIT_FA_D;
    const __nv_bfloat16* v_base = QKV + 2 * (size_t)hidden + head * VIT_FA_D;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned int group = lane >> 2, quad = lane & 3;
    const unsigned int r0 = blockIdx.x * VIT_FA_BM + warp * 16 + group, r1 = r0 + 8;

    // Q A-fragments for the five k16 steps; columns 72..79 are zero.
    unsigned int qa[5][4];
    #pragma unroll
    for (int ks = 0; ks < 5; ++ks) {
        unsigned int c0 = ks * 16 + quad * 2, c1 = c0 + 8;
        bool v0 = c0 < VIT_FA_D, v1 = c1 < VIT_FA_D;
        qa[ks][0] = (r0 < seq && v0) ? *(const unsigned int*)(q_base + (size_t)r0 * VIT_FA_D + c0) : 0u;
        qa[ks][1] = (r1 < seq && v0) ? *(const unsigned int*)(q_base + (size_t)r1 * VIT_FA_D + c0) : 0u;
        qa[ks][2] = (r0 < seq && v1) ? *(const unsigned int*)(q_base + (size_t)r0 * VIT_FA_D + c1) : 0u;
        qa[ks][3] = (r1 < seq && v1) ? *(const unsigned int*)(q_base + (size_t)r1 * VIT_FA_D + c1) : 0u;
    }
    // The pad columns of s_k stay zero for the whole kernel.
    for (unsigned int key = threadIdx.x; key < VIT_FA_BN; key += 128)
        *(uint4*)&s_k[key][VIT_FA_D] = make_uint4(0, 0, 0, 0);

    const float scale_log2 = rsqrtf((float)VIT_FA_D) * 1.4426950408889634f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    float o[9][4];
    #pragma unroll
    for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

    for (unsigned int kv0 = 0; kv0 < seq; kv0 += VIT_FA_BN) {
        __syncthreads();  // the previous tile is no longer being read
        for (unsigned int c = threadIdx.x; c < VIT_FA_BN * (VIT_FA_D / 8); c += 128) {
            unsigned int key = c / (VIT_FA_D / 8), d = (c % (VIT_FA_D / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kv0 + key < seq) {
                kv = *(const uint4*)(k_base + (size_t)(kv0 + key) * VIT_FA_D + d);
                vv = *(const uint4*)(v_base + (size_t)(kv0 + key) * qkv_stride + d);
            }
            *(uint4*)&s_k[key][d] = kv;
            const __nv_bfloat16* v8 = reinterpret_cast<const __nv_bfloat16*>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) s_vt[d + e][key] = v8[e];
        }
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            const __nv_bfloat16* krow = s_k[nt * 8 + group];
            #pragma unroll
            for (int ks = 0; ks < 5; ++ks)
                vit_mma_bf16(s[nt], qa[ks], *(const unsigned int*)(krow + ks * 16 + quad * 2),
                             *(const unsigned int*)(krow + ks * 16 + 8 + quad * 2));
        }

        float t0 = m0, t1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            unsigned int key = kv0 + nt * 8 + quad * 2;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                bool valid = key + j < seq;
                s[nt][j] = valid ? s[nt][j] * scale_log2 : -INFINITY;
                s[nt][2 + j] = valid ? s[nt][2 + j] * scale_log2 : -INFINITY;
                t0 = fmaxf(t0, s[nt][j]);
                t1 = fmaxf(t1, s[nt][2 + j]);
            }
        }
        #pragma unroll
        for (int offset = 1; offset < 4; offset <<= 1) {
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, offset));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, offset));
        }
        // Every tile holds at least one valid key, so the new maxima are finite.
        float alpha0 = exp2f(m0 - t0), alpha1 = exp2f(m1 - t1);
        m0 = t0;
        m1 = t1;
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            o[dt][0] *= alpha0; o[dt][1] *= alpha0;
            o[dt][2] *= alpha1; o[dt][3] *= alpha1;
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - m0); s[nt][1] = exp2f(s[nt][1] - m0);
            s[nt][2] = exp2f(s[nt][2] - m1); s[nt][3] = exp2f(s[nt][3] - m1);
            l0 += s[nt][0] + s[nt][1];
            l1 += s[nt][2] + s[nt][3];
        }
        // Score tiles (2j, 2j+1) are exactly the A fragment of P's j-th k16 step.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int pa[4] = {
                vit_pack_bf16(s[2 * j][0], s[2 * j][1]),
                vit_pack_bf16(s[2 * j][2], s[2 * j][3]),
                vit_pack_bf16(s[2 * j + 1][0], s[2 * j + 1][1]),
                vit_pack_bf16(s[2 * j + 1][2], s[2 * j + 1][3]),
            };
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                const __nv_bfloat16* vrow = s_vt[dt * 8 + group];
                vit_mma_bf16(o[dt], pa, *(const unsigned int*)(vrow + j * 16 + quad * 2),
                             *(const unsigned int*)(vrow + j * 16 + 8 + quad * 2));
            }
        }
    }

    #pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, offset);
        l1 += __shfl_xor_sync(0xffffffffu, l1, offset);
    }
    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        unsigned int col = head * VIT_FA_D + dt * 8 + quad * 2;
        if (r0 < seq)
            *(__nv_bfloat162*)(O + (size_t)r0 * hidden + col) =
                __floats2bfloat162_rn(o[dt][0] * inv0, o[dt][1] * inv0);
        if (r1 < seq)
            *(__nv_bfloat162*)(O + (size_t)r1 * hidden + col) =
                __floats2bfloat162_rn(o[dt][2] * inv1, o[dt][3] * inv1);
    }
}
#endif  // __HIP_PLATFORM_AMD__
