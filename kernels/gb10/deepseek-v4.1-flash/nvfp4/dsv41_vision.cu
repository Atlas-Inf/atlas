// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1 Vision Tower kernels (`inference/vision.py` + `inference/model.py`):
//   - RMSNorm (eps = 1e-6, FP32 variance/scale, BF16 output)
//   - 2D axial half-rotate RoPE + QKV head split
//   - Bidirectional FlashAttention SDPA (D = 64, online FP32 softmax, zero O(N^2) HBM)
//   - SwiGLU MLP activation (chunk(2) gate/up, no clamp)
//   - 3x3 padded F.unfold aligner reshape ((c, dr, dc) order) + exact erf GELU
//   - Image span delimiter assembly ([image_start, (row + image_newline)*H, image_end])

#include <cuda_bf16.h>
#include <math.h>

#define DSV41_VIS_THREADS 256
#define DSV41_VIS_HEAD_DIM 64
#define DSV41_VIS_WARPS 8
#define DSV41_VIS_KV_TILE 64

// out[r, d] = BF16(x[r, d] * rsqrt(mean(x[r, :]^2) + eps) * w[d])
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(DSV41_VIS_THREADS) dsv41_vis_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    unsigned int rows,
    unsigned int dim,
    float eps) {
    const unsigned int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)r * dim;
    __nv_bfloat16* yr = out + (size_t)r * dim;

    float sum_sq = 0.0f;
    for (unsigned int d = tid; d < dim; d += DSV41_VIS_THREADS) {
        const float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    __shared__ float red[DSV41_VIS_THREADS];
    red[tid] = sum_sq;
    __syncthreads();
    for (unsigned int s = DSV41_VIS_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float rstd = rsqrtf(red[0] / (float)dim + eps);
    for (unsigned int d = tid; d < dim; d += DSV41_VIS_THREADS) {
        const float v = __bfloat162float(xr[d]) * rstd * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16(v);
    }
}

// c[r, col] += bias[col] in place.
// Grid: (ceil(rows * cols / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_add_bias(
    __nv_bfloat16* __restrict__ c,
    const __nv_bfloat16* __restrict__ bias,
    unsigned int rows,
    unsigned int cols) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    const unsigned int col = idx % cols;
    c[idx] = __float2bfloat16(__bfloat162float(c[idx]) + __bfloat162float(bias[col]));
}

// dst[i] += src[i] in place.
// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_add_inplace(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    unsigned int n) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

// Split qkv [seq, 3 * H * D] (where chunk(3) is [Q, K, V]) into [H, seq, D]
// Q, K with FP32 half-rotate 2D axial RoPE. V stays in qkv and is read directly
// by dsv41_vis_sdpa_flash. cos, sin: [seq, D / 2] FP32.
// Grid: (ceil(seq * (D / 2) / 256), H, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_rope_split_qkv(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    unsigned int seq,
    unsigned int heads,
    unsigned int head_dim) {
    const unsigned int half = head_dim / 2;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int h = blockIdx.y;
    if (idx >= seq * half || h >= heads) return;

    const unsigned int r = idx / half;
    const unsigned int i = idx % half;
    const unsigned int hidden = heads * head_dim;
    const float c = cos_buf[(size_t)r * half + i];
    const float s = sin_buf[(size_t)r * half + i];

    const __nv_bfloat16* row = qkv + (size_t)r * (3u * hidden);
    const size_t h_off = (size_t)h * head_dim;
    const size_t dst = ((size_t)h * seq + r) * head_dim;

    const float q1 = __bfloat162float(row[h_off + i]);
    const float q2 = __bfloat162float(row[h_off + i + half]);
    q_out[dst + i] = __float2bfloat16(q1 * c - q2 * s);
    q_out[dst + i + half] = __float2bfloat16(q2 * c + q1 * s);

    const float k1 = __bfloat162float(row[hidden + h_off + i]);
    const float k2 = __bfloat162float(row[hidden + h_off + i + half]);
    k_out[dst + i] = __float2bfloat16(k1 * c - k2 * s);
    k_out[dst + i + half] = __float2bfloat16(k2 * c + k1 * s);
}

// Bidirectional Tensor-Core FlashAttention-2 for head_dim = 64 (4 warps = 64 Q rows,
// 64 KV rows per tile, exact 4 x m16n8k16 BF16 MMA steps, zero O(N^2) HBM).
// Adapted from Atlas vit_flash_attention_d72 (AGPL-3.0-only).
// Q, K: [H, seq, 64] BF16, QKV: [seq, 3 * H * 64] BF16 (V at +2*hidden) -> O: [seq, H * 64] BF16.
// Grid: (ceil(seq / 64), H, 1), Block: (128, 1, 1)
#define DSV41_FA_BM 64
#define DSV41_FA_BN 64
#define DSV41_FA_KSTRIDE (DSV41_VIS_HEAD_DIM + 8)
#define DSV41_FA_VSTRIDE (DSV41_FA_BN + 8)

__device__ __forceinline__ void dsv41_vis_mma_bf16(
    float c[4], const unsigned int a[4], unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int dsv41_vis_pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&v);
}

extern "C" __global__ void __launch_bounds__(128) dsv41_vis_sdpa_flash(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ o,
    unsigned int seq,
    unsigned int heads) {
    __shared__ __align__(16) __nv_bfloat16 s_k[DSV41_FA_BN][DSV41_FA_KSTRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_vt[DSV41_VIS_HEAD_DIM][DSV41_FA_VSTRIDE];
    const unsigned int head = blockIdx.y;
    const unsigned int hidden = heads * DSV41_VIS_HEAD_DIM;
    const size_t qkv_stride = 3u * (size_t)hidden;
    const __nv_bfloat16* q_base = q + (size_t)head * seq * DSV41_VIS_HEAD_DIM;
    const __nv_bfloat16* k_base = k + (size_t)head * seq * DSV41_VIS_HEAD_DIM;
    const __nv_bfloat16* v_base = qkv + 2u * (size_t)hidden + (size_t)head * DSV41_VIS_HEAD_DIM;

    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int group = lane >> 2, quad = lane & 3u;
    const unsigned int r0 = blockIdx.x * DSV41_FA_BM + warp * 16u + group;
    const unsigned int r1 = r0 + 8u;

    // Q A-fragments for the 4 k16 steps (64 = 4 * 16, exact).
    unsigned int qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const unsigned int c0 = ks * 16u + quad * 2u, c1 = c0 + 8u;
        qa[ks][0] = (r0 < seq) ? *(const unsigned int*)(q_base + (size_t)r0 * DSV41_VIS_HEAD_DIM + c0) : 0u;
        qa[ks][1] = (r1 < seq) ? *(const unsigned int*)(q_base + (size_t)r1 * DSV41_VIS_HEAD_DIM + c0) : 0u;
        qa[ks][2] = (r0 < seq) ? *(const unsigned int*)(q_base + (size_t)r0 * DSV41_VIS_HEAD_DIM + c1) : 0u;
        qa[ks][3] = (r1 < seq) ? *(const unsigned int*)(q_base + (size_t)r1 * DSV41_VIS_HEAD_DIM + c1) : 0u;
    }

    const float scale_log2 = 0.125f * 1.4426950408889634f; // (1/sqrt(64)) * log2(e)
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    for (unsigned int kv0 = 0; kv0 < seq; kv0 += DSV41_FA_BN) {
        __syncthreads();
        // 64 keys * (64 / 8 = 8 uint4s) = 512 uint4s = 4 per thread.
        for (unsigned int c = threadIdx.x; c < DSV41_FA_BN * (DSV41_VIS_HEAD_DIM / 8u); c += 128u) {
            const unsigned int key = c >> 3, d = (c & 7u) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (kv0 + key < seq) {
                kv = *(const uint4*)(k_base + (size_t)(kv0 + key) * DSV41_VIS_HEAD_DIM + d);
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
            for (int ks = 0; ks < 4; ++ks) {
                dsv41_vis_mma_bf16(
                    s[nt], qa[ks],
                    *(const unsigned int*)(krow + ks * 16 + quad * 2),
                    *(const unsigned int*)(krow + ks * 16 + 8 + quad * 2));
            }
        }

        float t0 = m0, t1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const unsigned int key = kv0 + nt * 8u + quad * 2u;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const bool valid = key + j < seq;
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
        const float alpha0 = exp2f(m0 - t0), alpha1 = exp2f(m1 - t1);
        m0 = t0;
        m1 = t1;
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            acc[dt][0] *= alpha0; acc[dt][1] *= alpha0;
            acc[dt][2] *= alpha1; acc[dt][3] *= alpha1;
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - m0); s[nt][1] = exp2f(s[nt][1] - m0);
            s[nt][2] = exp2f(s[nt][2] - m1); s[nt][3] = exp2f(s[nt][3] - m1);
            l0 += s[nt][0] + s[nt][1];
            l1 += s[nt][2] + s[nt][3];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int pa[4] = {
                dsv41_vis_pack_bf16(s[2 * j][0], s[2 * j][1]),
                dsv41_vis_pack_bf16(s[2 * j][2], s[2 * j][3]),
                dsv41_vis_pack_bf16(s[2 * j + 1][0], s[2 * j + 1][1]),
                dsv41_vis_pack_bf16(s[2 * j + 1][2], s[2 * j + 1][3]),
            };
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const __nv_bfloat16* vrow = s_vt[dt * 8 + group];
                dsv41_vis_mma_bf16(
                    acc[dt], pa,
                    *(const unsigned int*)(vrow + j * 16 + quad * 2),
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
    for (int dt = 0; dt < 8; ++dt) {
        const unsigned int col = head * DSV41_VIS_HEAD_DIM + dt * 8u + quad * 2u;
        if (r0 < seq)
            *(__nv_bfloat162*)(o + (size_t)r0 * hidden + col) =
                __floats2bfloat162_rn(acc[dt][0] * inv0, acc[dt][1] * inv0);
        if (r1 < seq)
            *(__nv_bfloat162*)(o + (size_t)r1 * hidden + col) =
                __floats2bfloat162_rn(acc[dt][2] * inv1, acc[dt][3] * inv1);
    }
}

// gate_up [rows, 2 * inter] -> out [rows, inter]: BF16(silu(gate) * up)
// Grid: (ceil(rows * inter / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_swiglu(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    unsigned int rows,
    unsigned int inter) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * inter) return;
    const unsigned int r = idx / inter;
    const unsigned int c = idx % inter;
    const __nv_bfloat16* row = gate_up + (size_t)r * (2u * inter);
    const float g = __bfloat162float(row[c]);
    const float u = __bfloat162float(row[inter + c]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu * u);
}

// PyTorch Aligner F.pad + F.unfold(r, stride=r):
// vit_out [n_h * n_w, hidden] -> unfolded [n_llm_h * n_llm_w, hidden * r * r]
// with channel-major (c, dr, dc) inner order.
// Grid: (ceil(total / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_unfold_3x3(
    const __nv_bfloat16* __restrict__ vit_out,
    __nv_bfloat16* __restrict__ unfolded,
    unsigned int n_h,
    unsigned int n_w,
    unsigned int hidden,
    unsigned int r) {
    const unsigned int n_llm_h = (n_h + r - 1u) / r;
    const unsigned int n_llm_w = (n_w + r - 1u) / r;
    const unsigned int rr = r * r;
    const unsigned int col_dim = hidden * rr;
    const unsigned int total = n_llm_h * n_llm_w * col_dim;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const unsigned int tile = idx / col_dim;
    const unsigned int rem = idx % col_dim;
    const unsigned int th = tile / n_llm_w;
    const unsigned int tw = tile % n_llm_w;
    const unsigned int c = rem / rr;
    const unsigned int rc = rem % rr;
    const unsigned int dr = rc / r;
    const unsigned int dc = rc % r;

    const unsigned int ph = th * r + dr;
    const unsigned int pw = tw * r + dc;
    if (ph < n_h && pw < n_w) {
        unfolded[idx] = vit_out[((size_t)ph * n_w + pw) * hidden + c];
    } else {
        unfolded[idx] = __float2bfloat16(0.0f);
    }
}

// Exact erf GELU in place: 0.5 * x * (1 + erf(x / sqrt(2)))
// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_gelu(
    __nv_bfloat16* __restrict__ x,
    unsigned int n) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)));
}

// Assemble full image token span into dst [total_tokens, out_hidden]:
//   [image_start] + ([aligner row] + [image_newline]) * n_llm_h + [image_end]
// Grid: (ceil(out_hidden / 256), total_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ void dsv41_vis_assemble_span(
    const __nv_bfloat16* __restrict__ aligner_out,
    const __nv_bfloat16* __restrict__ img_start,
    const __nv_bfloat16* __restrict__ img_newline,
    const __nv_bfloat16* __restrict__ img_end,
    __nv_bfloat16* __restrict__ dst,
    unsigned int n_llm_h,
    unsigned int n_llm_w,
    unsigned int out_hidden) {
    const unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int row = blockIdx.y;
    const unsigned int total = n_llm_h * (n_llm_w + 1u) + 2u;
    if (d >= out_hidden || row >= total) return;

    __nv_bfloat16 val;
    if (row == 0u) {
        val = img_start[d];
    } else if (row == total - 1u) {
        val = img_end[d];
    } else {
        const unsigned int u = row - 1u;
        const unsigned int th = u / (n_llm_w + 1u);
        const unsigned int col = u % (n_llm_w + 1u);
        if (col == n_llm_w) {
            val = img_newline[d];
        } else {
            val = aligner_out[((size_t)th * n_llm_w + col) * out_hidden + d];
        }
    }
    dst[(size_t)row * out_hidden + d] = val;
}
