// SPDX-License-Identifier: AGPL-3.0-only
// Native CUDA kernels for DFlash2 5-layer block-diffusion drafting on NemoChonk Nano (GB10).
// Pairs with Atlas common kernels dflash2_conv.cu and dflash2_candidate_selector_k32.cu,
// and reuses Nano's tiled MSE-NVFP4 GEMV (nano_w4a16_gemv_tc16_tiled) and AffQ4 LM head.

#include <cuda_bf16.h>
#include "../../common/atlas_pdl.cuh"
#include <stdint.h>
#include <math.h>

using B = __nv_bfloat16;
static constexpr unsigned DF2_D = 3072u;
static constexpr unsigned DF2_HEAD_DIM = 128u;
static constexpr unsigned DF2_HQ = 24u;
static constexpr unsigned DF2_HKV = 8u;

__device__ __forceinline__ float df2_sig(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float df2_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float df2_sum256(float v) {
    __shared__ float sp[8];
    const unsigned tid = threadIdx.x;
    v = df2_sum32(v);
    __syncthreads();
    if ((tid & 31u) == 0u) sp[tid >> 5] = v;
    __syncthreads();
    return df2_sum32((tid & 31u) < 8u ? sp[tid & 31u] : 0.0f);
}

// Capture post-block wide-residual readout into tap_buf[(dst_row * 5 + tap_idx) * 3072].
// Reads source residual row (row_offset + blockIdx.x) so long prompt tiles capture trailing rows.
// mode == 0: unnormalized weighted sum sum_j sig(wide_residual_readout[j]) * res[j]
// mode == 1: weighted sum + RMSNorm(eps=1e-5) with norm_w (exact final readout)
// mode == 2: stream-0 raw residual res[0]
// mode == 3: unnormalized weighted sum using next block's reader_logit
// mode == 4: unweighted sum res[0] + res[1] + res[2]
// mode == 5: next block's reader_logit + RMSNorm(eps=1e-5) with next block's norm_w
// mode == 6: next block's reader_logit + unit RMSNorm(eps=1e-5) (no norm_w)
// mode == 7: wide_residual_readout + unit RMSNorm(eps=1e-5) (no norm_w)
// mode == 8: unweighted sum res[0]+res[1]+res[2] + unit RMSNorm(eps=1e-5) (no norm_w)
// Grid: (capture_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_tap_readout(
    const B* __restrict__ res,
    const B* __restrict__ read_logit,
    const B* __restrict__ norm_w,
    B* __restrict__ tap_buf,
    const unsigned tap_idx,
    const unsigned mode,
    const unsigned row_offset
) {
    atlas_pdl_enter();
    const unsigned dst_t = blockIdx.x;
    const unsigned t = row_offset + dst_t;
    const unsigned tid = threadIdx.x;
    float f0 = 1.0f, f1 = 0.0f, f2 = 0.0f;
    if (mode == 4u || mode == 8u) {
        f0 = 1.0f; f1 = 1.0f; f2 = 1.0f;
    } else if (mode != 2u) {
        f0 = float(B(df2_sig(float(read_logit[0]))));
        f1 = float(B(df2_sig(float(read_logit[1]))));
        f2 = float(B(df2_sig(float(read_logit[2]))));
    }
    const uint2* rv0 = reinterpret_cast<const uint2*>(res + (size_t)(3u * t + 0u) * DF2_D);
    const uint2* rv1 = reinterpret_cast<const uint2*>(res + (size_t)(3u * t + 1u) * DF2_D);
    const uint2* rv2 = reinterpret_cast<const uint2*>(res + (size_t)(3u * t + 2u) * DF2_D);
    float x[12];
    float ss = 0.0f;
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        const uint2 p0 = rv0[vi], p1 = rv1[vi], p2 = rv2[vi];
        const B* b0 = reinterpret_cast<const B*>(&p0);
        const B* b1 = reinterpret_cast<const B*>(&p1);
        const B* b2 = reinterpret_cast<const B*>(&p2);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = (mode == 2u)
                ? float(b0[k])
                : fmaf(f2, float(b2[k]), fmaf(f1, float(b1[k]), f0 * float(b0[k])));
            x[4 * z + k] = a;
            ss = fmaf(a, a, ss);
        }
    }
    const bool do_norm = (mode == 1u || mode == 5u || mode == 6u || mode == 7u || mode == 8u);
    const bool use_w = (mode == 1u || mode == 5u);
    const float inv = do_norm ? rsqrtf(df2_sum256(ss) / (float)DF2_D + 1e-5f) : 1.0f;
    const uint2* wv = (use_w && norm_w) ? reinterpret_cast<const uint2*>(norm_w) : nullptr;
    uint2* ov = reinterpret_cast<uint2*>(tap_buf + ((size_t)dst_t * 5u + tap_idx) * DF2_D);
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        uint2 oo;
        B* ob = reinterpret_cast<B*>(&oo);
        if (wv) {
            const uint2 ww = wv[vi];
            const B* wb = reinterpret_cast<const B*>(&ww);
            #pragma unroll
            for (int k = 0; k < 4; ++k) ob[k] = B(x[4 * z + k] * inv * float(wb[k]));
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) ob[k] = B(x[4 * z + k] * inv);
        }
        ov[vi] = oo;
    }
}

// RMSNorm over [rows, 3072] BF16 with eps=1e-6.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_rms_norm_3072(
    const B* __restrict__ x,
    const B* __restrict__ w,
    B* __restrict__ out
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const uint2* xv = reinterpret_cast<const uint2*>(x + (size_t)r * DF2_D);
    const uint2* wv = reinterpret_cast<const uint2*>(w);
    uint2* ov = reinterpret_cast<uint2*>(out + (size_t)r * DF2_D);

    float vals[12];
    float ss = 0.0f;
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        const uint2 p = xv[vi];
        const B* pb = reinterpret_cast<const B*>(&p);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = float(pb[k]);
            vals[4 * z + k] = v;
            ss = fmaf(v, v, ss);
        }
    }
    const float inv = rsqrtf(df2_sum256(ss) / (float)DF2_D + 1e-6f);
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        const uint2 ww = wv[vi];
        const B* wb = reinterpret_cast<const B*>(&ww);
        uint2 oo;
        B* ob = reinterpret_cast<B*>(&oo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) ob[k] = B(vals[4 * z + k] * inv * float(wb[k]));
        ov[vi] = oo;
    }
}

// Per-head RMSNorm over [rows * heads, 128] BF16 with eps=1e-6 (in-place safe).
// Grid: (rows * heads, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void df2_head_rms_norm_128(
    B* __restrict__ x,
    const B* __restrict__ w
) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x;
    B* xp = x + (size_t)row * DF2_HEAD_DIM;
    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = float(xp[i * 32u + lane]);
        v[i] = f;
        ss = fmaf(f, f, ss);
    }
    const float inv = rsqrtf(df2_sum32(ss) / (float)DF2_HEAD_DIM + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned d = i * 32u + lane;
        xp[d] = B(v[i] * inv * float(w[d]));
    }
}

// Build DFlash2 block input embeddings [block_size, 3072]:
// row 0 = tok_embeddings[anchor_tok_dev[0]], rows 1..block_size-1 = tok_embeddings[mask_id].
// Grid: (block_size, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_embed_block(
    const B* __restrict__ table,
    const int* __restrict__ anchor_dev,
    B* __restrict__ out,
    const unsigned mask_id
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned tok = (r == 0u) ? (unsigned)anchor_dev[0] : mask_id;
    const uint2* src = reinterpret_cast<const uint2*>(table + (size_t)tok * DF2_D);
    uint2* dst = reinterpret_cast<uint2*>(out + (size_t)r * DF2_D);
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        dst[vi] = src[vi];
    }
}

// NeoX half-split RoPE (theta=10000.0) in-place on [rows, heads, 128] at positions pos_base + r.
// Grid: (rows, heads, 1), Block: (64, 1, 1) -> each thread rotates pair (d, d+64).
extern "C" __global__ void df2_rope_inplace(
    B* __restrict__ x,
    const unsigned pos_base
) {
    const unsigned r = blockIdx.x;
    const unsigned h = blockIdx.y;
    const unsigned d = threadIdx.x; // 0..63
    const unsigned heads = gridDim.y;
    const float pos = (float)(pos_base + r);
    const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
    const float ang = pos * inv_freq;
    float s, c;
    __sincosf(ang, &s, &c);
    B* hp = x + ((size_t)r * heads + h) * DF2_HEAD_DIM;
    const float x0 = float(hp[d]);
    const float x1 = float(hp[d + 64u]);
    hp[d]       = B(fmaf(x0, c, -x1 * s));
    hp[d + 64u] = B(fmaf(x1, c,  x0 * s));
}

// Apply k_norm + optional NeoX RoPE to new context K [count, hkv, 128] and write K & V into
// circular KV cache [max_ctx, hkv, 128] at positions (pos_base + r) % max_ctx.
// Grid: (count, hkv, 1), Block: (64, 1, 1).
extern "C" __global__ void df2_cache_ctx_kv(
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ k_norm_w,
    B* __restrict__ k_cache,
    B* __restrict__ v_cache,
    const unsigned pos_base,
    const unsigned max_ctx,
    const unsigned apply_rope
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned h = blockIdx.y;
    const unsigned hkv = gridDim.y;
    const unsigned d = threadIdx.x; // 0..63
    const B* kp = k_in + ((size_t)r * hkv + h) * DF2_HEAD_DIM;
    const B* vp = v_in + ((size_t)r * hkv + h) * DF2_HEAD_DIM;

    float k0 = float(kp[d]);
    float k1 = float(kp[d + 64u]);
    float ss = fmaf(k0, k0, k1 * k1);
    // Reduce across 64 threads (2 warps)
    __shared__ float sp[2];
    ss = df2_sum32(ss);
    if ((d & 31u) == 0u) sp[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1]) / (float)DF2_HEAD_DIM + 1e-6f);
    k0 = float(B(k0 * inv * float(k_norm_w[d])));
    k1 = float(B(k1 * inv * float(k_norm_w[d + 64u])));

    if (apply_rope) {
        const float pos = (float)(pos_base + r);
        const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float nk0 = fmaf(k0, c, -k1 * s);
        const float nk1 = fmaf(k1, c,  k0 * s);
        k0 = nk0;
        k1 = nk1;
    }

    const unsigned slot = (pos_base + r) % max_ctx;
    B* kdst = k_cache + ((size_t)slot * hkv + h) * DF2_HEAD_DIM;
    B* vdst = v_cache + ((size_t)slot * hkv + h) * DF2_HEAD_DIM;
    kdst[d]       = B(k0);
    kdst[d + 64u] = B(k1);
    vdst[d]       = vp[d];
    vdst[d + 64u] = vp[d + 64u];
}

// Non-causal GQA attention for DFlash2 block:
// Q [block_size, 24, 128] attends to ctx [ctx_start..ctx_end) in circular [max_ctx, 8, 128]
// PLUS in-block noise K_noise, V_noise [block_size, 8, 128].
// Grid: (24, block_size, 1), Block: (128, 1, 1) -> 4 warps cooperate over KV tokens.
extern "C" __global__ void df2_block_attn(
    const B* __restrict__ q,
    const B* __restrict__ k_cache,
    const B* __restrict__ v_cache,
    const B* __restrict__ k_noise,
    const B* __restrict__ v_noise,
    B* __restrict__ out,
    const unsigned ctx_start,
    const unsigned ctx_end,
    const unsigned max_ctx,
    const unsigned block_size
) {
    const unsigned qh = blockIdx.x;
    const unsigned qr = blockIdx.y;
    const unsigned kvh = qh / 3u; // 24 Q heads / 8 KV heads = 3
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const B* qp = q + ((size_t)qr * DF2_HQ + qh) * DF2_HEAD_DIM;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = float(qp[i * 32u + lane]) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const unsigned ctx_len = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;
    const unsigned total_kv = ctx_len + block_size;

    for (unsigned j = warp; j < total_kv; j += 4u) {
        const B* kp;
        const B* vp;
        if (j < ctx_len) {
            const unsigned slot = (ctx_start + j) % max_ctx;
            kp = k_cache + ((size_t)slot * DF2_HKV + kvh) * DF2_HEAD_DIM;
            vp = v_cache + ((size_t)slot * DF2_HKV + kvh) * DF2_HEAD_DIM;
        } else {
            const unsigned nr = j - ctx_len;
            kp = k_noise + ((size_t)nr * DF2_HKV + kvh) * DF2_HEAD_DIM;
            vp = v_noise + ((size_t)nr * DF2_HKV + kvh) * DF2_HEAD_DIM;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(qv[i], float(kp[i * 32u + lane]), dot);
        }
        dot = df2_sum32(dot);

        const float nm = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float p = expf(dot - nm);
        l = l * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[i] = fmaf(o[i], alpha, p * float(vp[i * 32u + lane]));
        }
        m = nm;
    }

    // Merge 4 warps in SMEM.
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0u) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][i * 32u + lane] = o[i];
    __syncthreads();

    if (warp == 0u) {
        float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float gl = 0.0f;
        float w[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            w[s] = (sm_l[s] > 0.0f && isfinite(sm_m[s])) ? expf(sm_m[s] - gm) : 0.0f;
            gl += sm_l[s] * w[s];
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        B* op = out + ((size_t)qr * DF2_HQ + qh) * DF2_HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned d = i * 32u + lane;
            const float val = (sm_o[0][d] * w[0] + sm_o[1][d] * w[1]
                             + sm_o[2][d] * w[2] + sm_o[3][d] * w[3]) * inv_l;
            op[d] = B(val);
        }
    }
}

// SwiGLU activation: out[i] = silu(gate[i]) * up[i].
// Grid: (ceil(total / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_silu_mul(
    const B* __restrict__ gate,
    const B* __restrict__ up,
    B* __restrict__ out,
    const unsigned total
) {
    atlas_pdl_enter();
    const unsigned idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    const float g = float(gate[idx]);
    const float u = float(up[idx]);
    out[idx] = B((g * df2_sig(g)) * u);
}

// In-place BF16 residual add: x[i] = B(float(x[i]) + float(y[i])).
// Grid: (ceil(total / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_res_add(
    B* __restrict__ x,
    const B* __restrict__ y,
    const unsigned total
) {
    atlas_pdl_enter();
    const unsigned idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    x[idx] = B(float(x[idx]) + float(y[idx]));
}

// Remap top-K shortlist column indices in sel_lists (ids half) to full 262K vocab IDs.
// Grid: (ceil(g * topk / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_remap_sel_ids(
    unsigned* __restrict__ sel_lists,
    const unsigned* __restrict__ shortlist_map,
    const unsigned g,
    const unsigned topk,
    const unsigned sub_n
) {
    atlas_pdl_enter();
    const unsigned idx = blockIdx.x * 256u + threadIdx.x;
    const unsigned total = g * topk;
    if (idx >= total) return;
    unsigned* ids = sel_lists + total;
    const unsigned sid = ids[idx];
    if (sid < sub_n) {
        ids[idx] = shortlist_map[sid];
    }
}

// Fused per-head RMSNorm (eps=1e-6) + optional NeoX RoPE (theta=10000.0) over BOTH Q (24 heads)
// and K (8 heads), reading pos_base = ctx_args[1] from device memory for CUDA-graph capture.
// Grid: (block_size, 32, 1), Block: (64, 1, 1).
extern "C" __global__ void df2_head_norm_rope_dev(
    B* __restrict__ q_buf,
    B* __restrict__ k_noise,
    const B* __restrict__ q_norm_w,
    const B* __restrict__ k_norm_w,
    const unsigned* __restrict__ ctx_args,
    const unsigned apply_rope
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const bool is_q = blockIdx.y < DF2_HQ;
    const unsigned h = is_q ? blockIdx.y : (blockIdx.y - DF2_HQ);
    const unsigned d = threadIdx.x; // 0..63
    B* hp = is_q
        ? (q_buf + ((size_t)r * DF2_HQ + h) * DF2_HEAD_DIM)
        : (k_noise + ((size_t)r * DF2_HKV + h) * DF2_HEAD_DIM);
    const B* nw = is_q ? q_norm_w : k_norm_w;

    float x0 = float(hp[d]);
    float x1 = float(hp[d + 64u]);
    float ss = fmaf(x0, x0, x1 * x1);
    __shared__ float sp[2];
    ss = df2_sum32(ss);
    if ((d & 31u) == 0u) sp[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1]) / (float)DF2_HEAD_DIM + 1e-6f);
    x0 = float(B(x0 * inv * float(nw[d])));
    x1 = float(B(x1 * inv * float(nw[d + 64u])));

    if (apply_rope) {
        const float pos = (float)(ctx_args[1] + r);
        const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        hp[d]       = B(fmaf(x0, c, -x1 * s));
        hp[d + 64u] = B(fmaf(x1, c,  x0 * s));
    } else {
        hp[d]       = B(x0);
        hp[d + 64u] = B(x1);
    }
}

// Graph-capturable 12-warp SMEM-tiled Flash-GQA attention for DFlash2 block:
// 1 CTA owns 1 KV head (kvh = blockIdx.x) and 4 query rows (rg = blockIdx.y) across all 3 Q heads
// (12 warps = 3 Q-heads x 4 Q-rows), loading 12 KV tokens per tile into 6 KiB SMEM (12x fewer
// DRAM/L2 KV reads at 4K context!).
// Grid: (8, block_size / 4, 1), Block: (384, 1, 1).
extern "C" __global__ void df2_block_attn_dev(
    const B* __restrict__ q,
    const B* __restrict__ k_cache,
    const B* __restrict__ v_cache,
    const B* __restrict__ k_noise,
    const B* __restrict__ v_noise,
    B* __restrict__ out,
    const unsigned* __restrict__ ctx_args,
    const unsigned start_slot,
    const unsigned max_ctx,
    const unsigned block_size
) {
    atlas_pdl_enter();
    const unsigned kvh = blockIdx.x;
    const unsigned rg = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;   // 0..11
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned qh = kvh * 3u + (warp >> 2);
    const unsigned qr = rg * 4u + (warp & 3u);
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const unsigned ctx_start = ctx_args[start_slot];
    const unsigned ctx_end = ctx_args[1];
    const unsigned ctx_len = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;
    const unsigned total_kv = ctx_len + block_size;

    const uint2 q2 = reinterpret_cast<const uint2*>(q + ((size_t)qr * DF2_HQ + qh) * DF2_HEAD_DIM)[lane];
    const B* qb = reinterpret_cast<const B*>(&q2);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = float(qb[i]) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ uint2 sm_k[12][32];
    __shared__ uint2 sm_v[12][32];

    for (unsigned j0 = 0u; j0 < total_kv; j0 += 12u) {
        const unsigned j = j0 + warp;
        if (j < total_kv) {
            const B* kp;
            const B* vp;
            if (j < ctx_len) {
                const unsigned slot = (ctx_start + j) % max_ctx;
                kp = k_cache + ((size_t)slot * DF2_HKV + kvh) * DF2_HEAD_DIM;
                vp = v_cache + ((size_t)slot * DF2_HKV + kvh) * DF2_HEAD_DIM;
            } else {
                const unsigned nr = j - ctx_len;
                kp = k_noise + ((size_t)nr * DF2_HKV + kvh) * DF2_HEAD_DIM;
                vp = v_noise + ((size_t)nr * DF2_HKV + kvh) * DF2_HEAD_DIM;
            }
            sm_k[warp][lane] = reinterpret_cast<const uint2*>(kp)[lane];
            sm_v[warp][lane] = reinterpret_cast<const uint2*>(vp)[lane];
        }
        __syncthreads();

        const unsigned lim = min(12u, total_kv - j0);
        for (unsigned t = 0u; t < lim; ++t) {
            const uint2 k2 = sm_k[t][lane];
            const B* kb = reinterpret_cast<const B*>(&k2);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], float(kb[i]), dot);
            dot = df2_sum32(dot);

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = l * alpha + p;
            const uint2 v2 = sm_v[t][lane];
            const B* vb = reinterpret_cast<const B*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], alpha, p * float(vb[i]));
            m = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * inv_l, o[1] * inv_l);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * inv_l, o[3] * inv_l);
    reinterpret_cast<uint2*>(out + ((size_t)qr * DF2_HQ + qh) * DF2_HEAD_DIM)[lane] =
        make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                   *reinterpret_cast<const unsigned int*>(&p1));
}

// Gather winning tree-path tap rows [win_path[0..=a]] from tap_buf[0..16) into tap_buf[16..16+a+1).
// Grid: (16, 5, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_gather_taps(
    B* __restrict__ tap_buf,
    const int* __restrict__ win_path,
    const int* __restrict__ token_buf
) {
    atlas_pdl_enter();
    const int t = (int)blockIdx.x;
    const int tap = (int)blockIdx.y;
    const int a = token_buf[256]; // NANO_OUT_OFF
    if (t > a) return;
    const int src_r = win_path[t];
    const uint2* src = reinterpret_cast<const uint2*>(tap_buf + ((size_t)src_r * 5u + tap) * DF2_D);
    uint2* dst = reinterpret_cast<uint2*>(tap_buf + ((size_t)(16 + t) * 5u + tap) * DF2_D);
    const unsigned tid = threadIdx.x;
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        dst[vi] = src[vi];
    }
}

// Batched DFlash2 block embeddings for `n` lanes of `g_blk` tokens each:
// batch_args[5*b + 0..5] = [anchor_tok, ctx_len, ctx_start_swa, ctx_start_full, slot].
// Grid: (g_blk, n, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_embed_block_batch(
    const B* __restrict__ table,
    const unsigned* __restrict__ batch_args,
    B* __restrict__ out,
    const unsigned g_blk,
    const unsigned mask_id
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned b = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned tok = (r == 0u) ? batch_args[5u * b] : mask_id;
    const unsigned row = b * g_blk + r;
    const uint2* src = reinterpret_cast<const uint2*>(table + (size_t)tok * DF2_D);
    uint2* dst = reinterpret_cast<uint2*>(out + (size_t)row * DF2_D);
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        dst[vi] = src[vi];
    }
}

// Batched fused Q+K per-head RMSNorm + optional NeoX RoPE reading pos_base = batch_args[5*b + 1].
// Grid: (n * g_blk, 32, 1), Block: (64, 1, 1).
extern "C" __global__ void df2_head_norm_rope_batch(
    B* __restrict__ q_buf,
    B* __restrict__ k_noise,
    const B* __restrict__ q_norm_w,
    const B* __restrict__ k_norm_w,
    const unsigned* __restrict__ batch_args,
    const unsigned g_blk,
    const unsigned apply_rope
) {
    atlas_pdl_enter();
    const unsigned row = blockIdx.x;
    const unsigned b = row / g_blk;
    const unsigned r = row % g_blk;
    const bool is_q = blockIdx.y < DF2_HQ;
    const unsigned h = is_q ? blockIdx.y : (blockIdx.y - DF2_HQ);
    const unsigned d = threadIdx.x;
    B* hp = is_q
        ? (q_buf + ((size_t)row * DF2_HQ + h) * DF2_HEAD_DIM)
        : (k_noise + ((size_t)row * DF2_HKV + h) * DF2_HEAD_DIM);
    const B* nw = is_q ? q_norm_w : k_norm_w;

    float x0 = float(hp[d]);
    float x1 = float(hp[d + 64u]);
    float ss = fmaf(x0, x0, x1 * x1);
    __shared__ float sp[2];
    ss = df2_sum32(ss);
    if ((d & 31u) == 0u) sp[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1]) / (float)DF2_HEAD_DIM + 1e-6f);
    x0 = float(B(x0 * inv * float(nw[d])));
    x1 = float(B(x1 * inv * float(nw[d + 64u])));

    if (apply_rope) {
        const float pos = (float)(batch_args[5u * b + 1u] + r);
        const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        hp[d]       = B(fmaf(x0, c, -x1 * s));
        hp[d + 64u] = B(fmaf(x1, c,  x0 * s));
    } else {
        hp[d]       = B(x0);
        hp[d + 64u] = B(x1);
    }
}

// Batched 12-warp SMEM-tiled Flash-GQA attention for `n` lanes of `g_blk` tokens each
// (g_blk is 8 or 16, divisible by 4).
// Grid: (8, n * (g_blk / 4), 1), Block: (384, 1, 1).
extern "C" __global__ void df2_block_attn_batch(
    const B* __restrict__ q,
    const B* __restrict__ k_cache_base,
    const B* __restrict__ v_cache_base,
    const B* __restrict__ k_noise_base,
    const B* __restrict__ v_noise_base,
    B* __restrict__ out,
    const unsigned* __restrict__ batch_args,
    const unsigned start_slot,
    const unsigned layer_idx,
    const unsigned max_ctx,
    const unsigned g_blk
) {
    atlas_pdl_enter();
    const unsigned kvh = blockIdx.x;
    const unsigned rg_global = blockIdx.y;
    const unsigned g_groups = g_blk >> 2;
    const unsigned b = rg_global / g_groups;
    const unsigned rg = rg_global % g_groups;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;   // 0..11
    const unsigned lane = tid & 31u;  // 0..31
    const unsigned qh = kvh * 3u + (warp >> 2);
    const unsigned row = b * g_blk + rg * 4u + (warp & 3u);
    const float scale = 0.08838834764831845f;

    const unsigned ctx_end = batch_args[5u * b + 1u];
    const unsigned ctx_start = batch_args[5u * b + start_slot];
    const unsigned slot_id = batch_args[5u * b + 4u];
    const unsigned ctx_len = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;
    const unsigned total_kv = ctx_len + g_blk;

    const size_t kv_layer_elems = (size_t)max_ctx * DF2_HKV * DF2_HEAD_DIM;
    const B* k_cache = k_cache_base + (size_t)(slot_id * 5u + layer_idx) * kv_layer_elems;
    const B* v_cache = v_cache_base + (size_t)(slot_id * 5u + layer_idx) * kv_layer_elems;
    const B* k_noise = k_noise_base + (size_t)(b * g_blk) * DF2_HKV * DF2_HEAD_DIM;
    const B* v_noise = v_noise_base + (size_t)(b * g_blk) * DF2_HKV * DF2_HEAD_DIM;

    const uint2 q2 = reinterpret_cast<const uint2*>(q + ((size_t)row * DF2_HQ + qh) * DF2_HEAD_DIM)[lane];
    const B* qb = reinterpret_cast<const B*>(&q2);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = float(qb[i]) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ uint2 sm_k[12][32];
    __shared__ uint2 sm_v[12][32];

    for (unsigned j0 = 0u; j0 < total_kv; j0 += 12u) {
        const unsigned j = j0 + warp;
        if (j < total_kv) {
            const B* kp;
            const B* vp;
            if (j < ctx_len) {
                const unsigned cslot = (ctx_start + j) % max_ctx;
                kp = k_cache + ((size_t)cslot * DF2_HKV + kvh) * DF2_HEAD_DIM;
                vp = v_cache + ((size_t)cslot * DF2_HKV + kvh) * DF2_HEAD_DIM;
            } else {
                const unsigned nr = j - ctx_len;
                kp = k_noise + ((size_t)nr * DF2_HKV + kvh) * DF2_HEAD_DIM;
                vp = v_noise + ((size_t)nr * DF2_HKV + kvh) * DF2_HEAD_DIM;
            }
            sm_k[warp][lane] = reinterpret_cast<const uint2*>(kp)[lane];
            sm_v[warp][lane] = reinterpret_cast<const uint2*>(vp)[lane];
        }
        __syncthreads();

        const unsigned lim = min(12u, total_kv - j0);
        for (unsigned t = 0u; t < lim; ++t) {
            const uint2 k2 = sm_k[t][lane];
            const B* kb = reinterpret_cast<const B*>(&k2);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], float(kb[i]), dot);
            dot = df2_sum32(dot);

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = l * alpha + p;
            const uint2 v2 = sm_v[t][lane];
            const B* vb = reinterpret_cast<const B*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], alpha, p * float(vb[i]));
            m = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * inv_l, o[1] * inv_l);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * inv_l, o[3] * inv_l);
    reinterpret_cast<uint2*>(out + ((size_t)row * DF2_HQ + qh) * DF2_HEAD_DIM)[lane] =
        make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                   *reinterpret_cast<const unsigned int*>(&p1));
}

// Gather first `gh` rows per lane from [n * g_blk, 3072] and apply RMSNorm (eps=1e-6) into [n * gh, 3072].
// Grid: (n * gh, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_rms_norm_gather_batch(
    const B* __restrict__ x,
    const B* __restrict__ w,
    B* __restrict__ out,
    const unsigned g_blk,
    const unsigned gh
) {
    atlas_pdl_enter();
    const unsigned out_r = blockIdx.x;
    const unsigned b = out_r / gh;
    const unsigned r = out_r % gh;
    const unsigned src_r = b * g_blk + r;
    const unsigned tid = threadIdx.x;
    const uint2* xv = reinterpret_cast<const uint2*>(x + (size_t)src_r * DF2_D);
    const uint2* wv = reinterpret_cast<const uint2*>(w);
    uint2* ov = reinterpret_cast<uint2*>(out + (size_t)out_r * DF2_D);

    float vals[12];
    float ss = 0.0f;
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        const uint2 p = xv[vi];
        const B* pb = reinterpret_cast<const B*>(&p);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = float(pb[k]);
            vals[4 * z + k] = v;
            ss = fmaf(v, v, ss);
        }
    }
    const float inv = rsqrtf(df2_sum256(ss) / (float)DF2_D + 1e-6f);
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        const uint2 ww = wv[vi];
        const B* wb = reinterpret_cast<const B*>(&ww);
        uint2 oo;
        B* ob = reinterpret_cast<B*>(&oo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) ob[k] = B(vals[4 * z + k] * inv * float(wb[k]));
        ov[vi] = oo;
    }
}

// Scatter per-lane drafted tokens out_tokens[b*16 + 1..=k_draft] directly into
// target token buffer at ids[NANO_DRAFT_OFF + 8*b + 0..k_draft] (zero D2H sync).
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void df2_scatter_batch_drafts(
    const unsigned* __restrict__ out_tokens,
    int* __restrict__ target_token_buf,
    const unsigned n,
    const unsigned k_draft
) {
    atlas_pdl_enter();
    const unsigned b = threadIdx.x;
    if (b >= n) return;
    for (unsigned j = 0; j < k_draft; ++j) {
        target_token_buf[128u + 8u * b + j] = (int)out_tokens[b * 16u + 1u + j];
    }
}

// Compact scattered accepted tap rows from tap_buf[src_rows[r]] into tap_buf[dst_base + r].
// Grid: (total_rows, 5, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_compact_taps(
    B* __restrict__ tap_buf,
    const unsigned* __restrict__ src_rows,
    const unsigned dst_base
) {
    const unsigned r = blockIdx.x;
    const unsigned tap = blockIdx.y;
    const unsigned src_r = src_rows[r];
    const unsigned dst_r = dst_base + r;
    const uint2* src = reinterpret_cast<const uint2*>(tap_buf + ((size_t)src_r * 5u + tap) * DF2_D);
    uint2* dst = reinterpret_cast<uint2*>(tap_buf + ((size_t)dst_r * 5u + tap) * DF2_D);
    const unsigned tid = threadIdx.x;
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned vi = tid + 256u * z;
        dst[vi] = src[vi];
    }
}

// Batched context KV cache scatter: applies k_norm + optional NeoX RoPE to total_rows rows
// and writes each row `r` to lane = slot_pos_pairs[2*r], pos = slot_pos_pairs[2*r + 1].
// Grid: (total_rows, hkv, 1), Block: (64, 1, 1).
extern "C" __global__ void df2_cache_ctx_kv_batch(
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ k_norm_w,
    B* __restrict__ k_cache_base,
    B* __restrict__ v_cache_base,
    const unsigned* __restrict__ slot_pos_pairs,
    const unsigned layer_idx,
    const unsigned max_ctx,
    const unsigned apply_rope
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned h = blockIdx.y;
    const unsigned hkv = gridDim.y;
    const unsigned d = threadIdx.x;
    const unsigned lane = slot_pos_pairs[2u * r];
    const unsigned pos = slot_pos_pairs[2u * r + 1u];

    const B* kp = k_in + ((size_t)r * hkv + h) * DF2_HEAD_DIM;
    const B* vp = v_in + ((size_t)r * hkv + h) * DF2_HEAD_DIM;

    float k0 = float(kp[d]);
    float k1 = float(kp[d + 64u]);
    float ss = fmaf(k0, k0, k1 * k1);
    __shared__ float sp[2];
    ss = df2_sum32(ss);
    if ((d & 31u) == 0u) sp[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1]) / (float)DF2_HEAD_DIM + 1e-6f);
    k0 = float(B(k0 * inv * float(k_norm_w[d])));
    k1 = float(B(k1 * inv * float(k_norm_w[d + 64u])));

    if (apply_rope) {
        const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
        float s, c;
        __sincosf((float)pos * inv_freq, &s, &c);
        const float nk0 = fmaf(k0, c, -k1 * s);
        const float nk1 = fmaf(k1, c,  k0 * s);
        k0 = nk0;
        k1 = nk1;
    }

    const size_t kv_layer_elems = (size_t)max_ctx * hkv * DF2_HEAD_DIM;
    const unsigned cslot = pos % max_ctx;
    B* kdst = k_cache_base + (size_t)(lane * 5u + layer_idx) * kv_layer_elems
            + ((size_t)cslot * hkv + h) * DF2_HEAD_DIM;
    B* vdst = v_cache_base + (size_t)(lane * 5u + layer_idx) * kv_layer_elems
            + ((size_t)cslot * hkv + h) * DF2_HEAD_DIM;
    kdst[d]       = B(k0);
    kdst[d + 64u] = B(k1);
    vdst[d]       = vp[d];
    vdst[d + 64u] = vp[d + 64u];
}

// Configurable-head-count fused per-head RMSNorm + optional NeoX RoPE (single lane).
// Supports both 16Q/2KV (tlwu 560M) and arbitrary (hq, hkv).
// Grid: (block_size, hq + hkv, 1), Block: (64, 1, 1).
extern "C" __global__ void df2_head_norm_rope_dev_cfg(
    B* __restrict__ q_buf,
    B* __restrict__ k_noise,
    const B* __restrict__ q_norm_w,
    const B* __restrict__ k_norm_w,
    const unsigned* __restrict__ ctx_args,
    const unsigned hq,
    const unsigned hkv,
    const unsigned apply_rope
) {
    const unsigned r = blockIdx.x;
    const bool is_q = blockIdx.y < hq;
    const unsigned h = is_q ? blockIdx.y : (blockIdx.y - hq);
    const unsigned d = threadIdx.x;
    B* hp = is_q
        ? (q_buf + ((size_t)r * hq + h) * DF2_HEAD_DIM)
        : (k_noise + ((size_t)r * hkv + h) * DF2_HEAD_DIM);
    const B* nw = is_q ? q_norm_w : k_norm_w;

    float x0 = float(hp[d]);
    float x1 = float(hp[d + 64u]);
    float ss = fmaf(x0, x0, x1 * x1);
    __shared__ float sp[2];
    ss = df2_sum32(ss);
    if ((d & 31u) == 0u) sp[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1]) / (float)DF2_HEAD_DIM + 1e-6f);
    x0 = float(B(x0 * inv * float(nw[d])));
    x1 = float(B(x1 * inv * float(nw[d + 64u])));

    if (apply_rope) {
        const float pos = (float)(ctx_args[1] + r);
        const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        hp[d]       = B(fmaf(x0, c, -x1 * s));
        hp[d + 64u] = B(fmaf(x1, c,  x0 * s));
    } else {
        hp[d]       = B(x0);
        hp[d + 64u] = B(x1);
    }
}

// Configurable-head-count fused per-head RMSNorm + optional NeoX RoPE (batched lanes).
// Grid: (n * g_blk, hq + hkv, 1), Block: (64, 1, 1).
extern "C" __global__ void df2_head_norm_rope_batch_cfg(
    B* __restrict__ q_buf,
    B* __restrict__ k_noise,
    const B* __restrict__ q_norm_w,
    const B* __restrict__ k_norm_w,
    const unsigned* __restrict__ batch_args,
    const unsigned g_blk,
    const unsigned hq,
    const unsigned hkv,
    const unsigned apply_rope
) {
    const unsigned row = blockIdx.x;
    const unsigned b = row / g_blk;
    const unsigned r = row % g_blk;
    const bool is_q = blockIdx.y < hq;
    const unsigned h = is_q ? blockIdx.y : (blockIdx.y - hq);
    const unsigned d = threadIdx.x;
    B* hp = is_q
        ? (q_buf + ((size_t)row * hq + h) * DF2_HEAD_DIM)
        : (k_noise + ((size_t)row * hkv + h) * DF2_HEAD_DIM);
    const B* nw = is_q ? q_norm_w : k_norm_w;

    float x0 = float(hp[d]);
    float x1 = float(hp[d + 64u]);
    float ss = fmaf(x0, x0, x1 * x1);
    __shared__ float sp[2];
    ss = df2_sum32(ss);
    if ((d & 31u) == 0u) sp[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sp[0] + sp[1]) / (float)DF2_HEAD_DIM + 1e-6f);
    x0 = float(B(x0 * inv * float(nw[d])));
    x1 = float(B(x1 * inv * float(nw[d + 64u])));

    if (apply_rope) {
        const float pos = (float)(batch_args[5u * b + 1u] + r);
        const float inv_freq = powf(10000.0f, -((float)(2u * d) / (float)DF2_HEAD_DIM));
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        hp[d]       = B(fmaf(x0, c, -x1 * s));
        hp[d + 64u] = B(fmaf(x1, c,  x0 * s));
    } else {
        hp[d]       = B(x0);
        hp[d + 64u] = B(x1);
    }
}

// 8-warp SMEM-tiled Flash-GQA8 attention for 16Q / 2KV DFlash2 (tlwu 560M), supporting
// causal-within-block masking (zero wasted masked KV tokens!).
// 1 CTA owns 1 KV head (kvh = blockIdx.x) and 1 query row (qr = blockIdx.y) across all 8 Q heads.
// Grid: (hkv=2, block_size, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_block_attn_gqa8_dev(
    const B* __restrict__ q,
    const B* __restrict__ k_cache,
    const B* __restrict__ v_cache,
    const B* __restrict__ k_noise,
    const B* __restrict__ v_noise,
    B* __restrict__ out,
    const unsigned* __restrict__ ctx_args,
    const unsigned start_slot,
    const unsigned max_ctx,
    const unsigned block_size,
    const unsigned is_causal
) {
    const unsigned kvh = blockIdx.x;
    const unsigned hkv = gridDim.x;
    const unsigned hq = hkv * 8u;
    const unsigned qr = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;  // 0..7 -> the 8 Q heads for this KV head
    const unsigned lane = tid & 31u;
    const unsigned qh = kvh * 8u + warp;
    const float scale = 0.08838834764831845f;

    const unsigned ctx_start = ctx_args[start_slot];
    const unsigned ctx_end = ctx_args[1];
    const unsigned ctx_len = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;
    const unsigned noise_lim = is_causal ? (qr + 1u) : block_size;
    const unsigned total_kv = ctx_len + noise_lim;

    const uint2 q2 = reinterpret_cast<const uint2*>(q + ((size_t)qr * hq + qh) * DF2_HEAD_DIM)[lane];
    const B* qb = reinterpret_cast<const B*>(&q2);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = float(qb[i]) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    for (unsigned j0 = 0u; j0 < total_kv; j0 += 8u) {
        const unsigned j = j0 + warp;
        if (j < total_kv) {
            const B* kp;
            const B* vp;
            if (j < ctx_len) {
                const unsigned slot = (ctx_start + j) % max_ctx;
                kp = k_cache + ((size_t)slot * hkv + kvh) * DF2_HEAD_DIM;
                vp = v_cache + ((size_t)slot * hkv + kvh) * DF2_HEAD_DIM;
            } else {
                const unsigned nr = j - ctx_len;
                kp = k_noise + ((size_t)nr * hkv + kvh) * DF2_HEAD_DIM;
                vp = v_noise + ((size_t)nr * hkv + kvh) * DF2_HEAD_DIM;
            }
            sm_k[warp][lane] = reinterpret_cast<const uint2*>(kp)[lane];
            sm_v[warp][lane] = reinterpret_cast<const uint2*>(vp)[lane];
        }
        __syncthreads();

        const unsigned lim = min(8u, total_kv - j0);
        for (unsigned t = 0u; t < lim; ++t) {
            const uint2 k2 = sm_k[t][lane];
            const B* kb = reinterpret_cast<const B*>(&k2);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], float(kb[i]), dot);
            dot = df2_sum32(dot);

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = l * alpha + p;
            const uint2 v2 = sm_v[t][lane];
            const B* vb = reinterpret_cast<const B*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], alpha, p * float(vb[i]));
            m = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * inv_l, o[1] * inv_l);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * inv_l, o[3] * inv_l);
    reinterpret_cast<uint2*>(out + ((size_t)qr * hq + qh) * DF2_HEAD_DIM)[lane] =
        make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                   *reinterpret_cast<const unsigned int*>(&p1));
}

// Batched 8-warp SMEM-tiled Flash-GQA8 attention for `n` lanes of `g_blk` tokens (16Q / 2KV).
// Grid: (hkv=2, n * g_blk, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_block_attn_gqa8_batch(
    const B* __restrict__ q,
    const B* __restrict__ k_cache_base,
    const B* __restrict__ v_cache_base,
    const B* __restrict__ k_noise_base,
    const B* __restrict__ v_noise_base,
    B* __restrict__ out,
    const unsigned* __restrict__ batch_args,
    const unsigned start_slot,
    const unsigned layer_idx,
    const unsigned max_ctx,
    const unsigned g_blk,
    const unsigned is_causal
) {
    const unsigned kvh = blockIdx.x;
    const unsigned hkv = gridDim.x;
    const unsigned hq = hkv * 8u;
    const unsigned row = blockIdx.y;
    const unsigned b = row / g_blk;
    const unsigned qr = row % g_blk;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned qh = kvh * 8u + warp;
    const float scale = 0.08838834764831845f;

    const unsigned ctx_end = batch_args[5u * b + 1u];
    const unsigned ctx_start = batch_args[5u * b + start_slot];
    const unsigned slot_id = batch_args[5u * b + 4u];
    const unsigned ctx_len = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;
    const unsigned noise_lim = is_causal ? (qr + 1u) : g_blk;
    const unsigned total_kv = ctx_len + noise_lim;

    const size_t kv_layer_elems = (size_t)max_ctx * hkv * DF2_HEAD_DIM;
    const B* k_cache = k_cache_base + (size_t)(slot_id * 5u + layer_idx) * kv_layer_elems;
    const B* v_cache = v_cache_base + (size_t)(slot_id * 5u + layer_idx) * kv_layer_elems;
    const B* k_noise = k_noise_base + (size_t)(b * g_blk) * hkv * DF2_HEAD_DIM;
    const B* v_noise = v_noise_base + (size_t)(b * g_blk) * hkv * DF2_HEAD_DIM;

    const uint2 q2 = reinterpret_cast<const uint2*>(q + ((size_t)row * hq + qh) * DF2_HEAD_DIM)[lane];
    const B* qb = reinterpret_cast<const B*>(&q2);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = float(qb[i]) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    for (unsigned j0 = 0u; j0 < total_kv; j0 += 8u) {
        const unsigned j = j0 + warp;
        if (j < total_kv) {
            const B* kp;
            const B* vp;
            if (j < ctx_len) {
                const unsigned cslot = (ctx_start + j) % max_ctx;
                kp = k_cache + ((size_t)cslot * hkv + kvh) * DF2_HEAD_DIM;
                vp = v_cache + ((size_t)cslot * hkv + kvh) * DF2_HEAD_DIM;
            } else {
                const unsigned nr = j - ctx_len;
                kp = k_noise + ((size_t)nr * hkv + kvh) * DF2_HEAD_DIM;
                vp = v_noise + ((size_t)nr * hkv + kvh) * DF2_HEAD_DIM;
            }
            sm_k[warp][lane] = reinterpret_cast<const uint2*>(kp)[lane];
            sm_v[warp][lane] = reinterpret_cast<const uint2*>(vp)[lane];
        }
        __syncthreads();

        const unsigned lim = min(8u, total_kv - j0);
        for (unsigned t = 0u; t < lim; ++t) {
            const uint2 k2 = sm_k[t][lane];
            const B* kb = reinterpret_cast<const B*>(&k2);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], float(kb[i]), dot);
            dot = df2_sum32(dot);

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = l * alpha + p;
            const uint2 v2 = sm_v[t][lane];
            const B* vb = reinterpret_cast<const B*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], alpha, p * float(vb[i]));
            m = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * inv_l, o[1] * inv_l);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * inv_l, o[3] * inv_l);
    reinterpret_cast<uint2*>(out + ((size_t)row * hq + qh) * DF2_HEAD_DIM)[lane] =
        make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                   *reinterpret_cast<const unsigned int*>(&p1));
}

// Split-K Flash-GQA8 attention for 16Q / 2KV DFlash2 (tlwu 560M):
// Splits total_kv across gridDim.z (= 4) CTAs -> 2 * 8 * 4 = 64 CTAs on 48 SMs (eliminates
// the 16-CTA under-utilization that slowed 2K-context tlwu propose_ms from 1.2ms to 3.56ms).
// Grid: (hkv=2, g, splits=4), Block: (256, 1, 1).
extern "C" __global__ void df2_block_attn_gqa8_split_dev(
    const B* __restrict__ q,
    const B* __restrict__ k_cache,
    const B* __restrict__ v_cache,
    const B* __restrict__ k_noise,
    const B* __restrict__ v_noise,
    float* __restrict__ split_buf,
    const unsigned* __restrict__ ctx_args,
    const unsigned start_slot,
    const unsigned max_ctx,
    const unsigned block_size,
    const unsigned is_causal
) {
    const unsigned kvh = blockIdx.x;
    const unsigned hkv = gridDim.x;
    const unsigned hq = hkv * 8u;
    const unsigned qr = blockIdx.y;
    const unsigned sp = blockIdx.z;
    const unsigned n_splits = gridDim.z;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned qh = kvh * 8u + warp;
    const float scale = 0.08838834764831845f;

    const unsigned ctx_start = ctx_args[start_slot];
    const unsigned ctx_end = ctx_args[1];
    const unsigned ctx_len = (ctx_end > ctx_start) ? (ctx_end - ctx_start) : 0u;
    const unsigned noise_lim = is_causal ? (qr + 1u) : block_size;
    const unsigned total_kv = ctx_len + noise_lim;

    const unsigned chunk = (total_kv + n_splits - 1u) / n_splits;
    const unsigned j_begin = min(sp * chunk, total_kv);
    const unsigned j_end = min(j_begin + chunk, total_kv);

    float* dst = split_buf + ((size_t)(qr * hq + qh) * n_splits + sp) * 130u;
    if (j_begin >= j_end) {
        dst[lane * 4u + 0u] = 0.0f;
        dst[lane * 4u + 1u] = 0.0f;
        dst[lane * 4u + 2u] = 0.0f;
        dst[lane * 4u + 3u] = 0.0f;
        if (lane == 0u) {
            dst[128] = -INFINITY;
            dst[129] = 0.0f;
        }
        return;
    }

    const uint2 q2 = reinterpret_cast<const uint2*>(q + ((size_t)qr * hq + qh) * DF2_HEAD_DIM)[lane];
    const B* qb = reinterpret_cast<const B*>(&q2);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = float(qb[i]) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    for (unsigned j0 = j_begin; j0 < j_end; j0 += 8u) {
        const unsigned j = j0 + warp;
        if (j < j_end) {
            const B* kp;
            const B* vp;
            if (j < ctx_len) {
                const unsigned slot = (ctx_start + j) % max_ctx;
                kp = k_cache + ((size_t)slot * hkv + kvh) * DF2_HEAD_DIM;
                vp = v_cache + ((size_t)slot * hkv + kvh) * DF2_HEAD_DIM;
            } else {
                const unsigned nr = j - ctx_len;
                kp = k_noise + ((size_t)nr * hkv + kvh) * DF2_HEAD_DIM;
                vp = v_noise + ((size_t)nr * hkv + kvh) * DF2_HEAD_DIM;
            }
            sm_k[warp][lane] = reinterpret_cast<const uint2*>(kp)[lane];
            sm_v[warp][lane] = reinterpret_cast<const uint2*>(vp)[lane];
        }
        __syncthreads();

        const unsigned lim = min(8u, j_end - j0);
        for (unsigned t = 0u; t < lim; ++t) {
            const uint2 k2 = sm_k[t][lane];
            const B* kb = reinterpret_cast<const B*>(&k2);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], float(kb[i]), dot);
            dot = df2_sum32(dot);

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = l * alpha + p;
            const uint2 v2 = sm_v[t][lane];
            const B* vb = reinterpret_cast<const B*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], alpha, p * float(vb[i]));
            m = nm;
        }
        __syncthreads();
    }

    dst[lane * 4u + 0u] = o[0];
    dst[lane * 4u + 1u] = o[1];
    dst[lane * 4u + 2u] = o[2];
    dst[lane * 4u + 3u] = o[3];
    if (lane == 0u) {
        dst[128] = m;
        dst[129] = l;
    }
}

// Reduce split-K Flash-GQA8 partials into BF16 out [g, hq, 128].
// Grid: (hkv=2, g, 1), Block: (256, 1, 1).
extern "C" __global__ void df2_block_attn_gqa8_reduce_dev(
    const float* __restrict__ split_buf,
    B* __restrict__ out,
    const unsigned n_splits
) {
    const unsigned kvh = blockIdx.x;
    const unsigned hkv = gridDim.x;
    const unsigned hq = hkv * 8u;
    const unsigned qr = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned qh = kvh * 8u + warp;

    const float* base = split_buf + (size_t)(qr * hq + qh) * n_splits * 130u;
    float m_max = -INFINITY;
    for (unsigned sp = 0u; sp < n_splits; ++sp) {
        const float ms = base[sp * 130u + 128u];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned sp = 0u; sp < n_splits; ++sp) {
        const float* sb = base + sp * 130u;
        const float ls = sb[129u];
        if (ls > 0.0f) {
            const float w = __expf(sb[128u] - m_max);
            l_sum += ls * w;
            o[0] = fmaf(sb[lane * 4u + 0u], w, o[0]);
            o[1] = fmaf(sb[lane * 4u + 1u], w, o[1]);
            o[2] = fmaf(sb[lane * 4u + 2u], w, o[2]);
            o[3] = fmaf(sb[lane * 4u + 3u], w, o[3]);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * inv_l, o[1] * inv_l);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * inv_l, o[3] * inv_l);
    reinterpret_cast<uint2*>(out + ((size_t)qr * hq + qh) * DF2_HEAD_DIM)[lane] =
        make_uint2(*reinterpret_cast<const unsigned int*>(&p0),
                   *reinterpret_cast<const unsigned int*>(&p1));
}
