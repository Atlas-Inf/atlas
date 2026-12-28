// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash MoE, as the release's `inference/model.py` computes it
// (`Gate`, `Expert`, `MoE`):
//
//   scores  = sqrt(softplus(x . gate^T))                    FP32, x not quantized
//   chosen  = the top 6 of (scores + bias)
//   weights = scores[chosen] / (their sum + 1e-20) * route_scale
//   expert  = w2(fp8(BF16(weight * silu(min(g, 10)) * clamp(u, -10, 10))))
//             with g = BF16(w1(fp8(x))), u = BF16(w3(fp8(x)))
//   y       = BF16(sum over chosen experts in expert order + shared expert)
//
// Every projection sees an FP8 activation, and its output is rounded to BF16
// before anything reads it. These kernels are the plain statement of that:
// one thread per output row, sums in column order. They are the reference
// the faster tensor-core paths are held to.

#include <cuda_bf16.h>

#include "dsv41_common.cuh"

#define DSV41_MOE_THREADS 256
#define DSV41_MAX_EXPERTS 512
#define DSV41_MAX_TOPK 8
#define DSV41_MAX_K 5120

// E2M1 by nibble: sign, two exponent bits, one mantissa bit. The magnitudes
// are 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ float dsv41_fp4(unsigned int nibble) {
    const unsigned int exponent = (nibble >> 1) & 3u;
    const float mantissa = 0.5f * (float)(nibble & 1u);
    const float v = exponent == 0u ? mantissa : ldexpf(1.0f + mantissa, (int)exponent - 1);
    return (nibble & 8u) ? -v : v;
}

// Routing of one token per block.
// x [T, H] BF16, gate [E, H] BF16, bias [E] FP32 -> chosen [T, top_k] u32 in
// order of selection, weights [T, top_k] FP32.
extern "C" __global__ void __launch_bounds__(DSV41_MOE_THREADS) dsv41_moe_route(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const float* __restrict__ bias,
    unsigned int* __restrict__ chosen,
    float* __restrict__ weights,
    unsigned int H,
    unsigned int experts,
    unsigned int top_k,
    float route_scale) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float xs[DSV41_MAX_K];
    __shared__ float score[DSV41_MAX_EXPERTS];
    for (unsigned int d = tid; d < H; d += DSV41_MOE_THREADS) xs[d] = __bfloat162float(x[(size_t)t * H + d]);
    __syncthreads();
    for (unsigned int e = tid; e < experts; e += DSV41_MOE_THREADS) {
        const __nv_bfloat16* row = gate + (size_t)e * H;
        float logit = 0.0f;
        for (unsigned int d = 0; d < H; ++d) logit += xs[d] * __bfloat162float(row[d]);
        // softplus as PyTorch computes it: the identity above 20.
        score[e] = sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
    }
    __syncthreads();
    if (tid != 0) return;
    unsigned int pick[DSV41_MAX_TOPK];
    float sum = 0.0f;
    for (unsigned int k = 0; k < top_k; ++k) {
        unsigned int best = 0;
        float top = -INFINITY;
        for (unsigned int e = 0; e < experts; ++e) {
            bool taken = false;
            for (unsigned int j = 0; j < k; ++j) taken |= pick[j] == e;
            const float v = score[e] + bias[e];
            if (!taken && v > top) {
                top = v;
                best = e;
            }
        }
        pick[k] = best;
        sum += score[best];
    }
    for (unsigned int k = 0; k < top_k; ++k) {
        chosen[(size_t)t * top_k + k] = pick[k];
        weights[(size_t)t * top_k + k] = score[pick[k]] / (sum + 1e-20f) * route_scale;
    }
}

// Rows of a batch that a block of `dsv41_moe_scores` scores at once.
#define DSV41_SCORED_ROWS 3u

// Routing in two launches, for when one token must not take a millisecond:
// an expert's score is a block's work here, so a thread adds 20 products
// where `dsv41_moe_route`'s adds 5,120. The scores are the same FP32 sums in
// another order, which is `dsv41_dot_wide`'s: a thread adds every 256th
// product, and the threads' sums meet in a tree.
//
// score[t, e] = sqrt(softplus(x[t] . gate[e])). Grid (blocks, g): a block
// takes ceil(experts / blocks) experts, one after another, of the g-th
// three of the T tokens, the three at once: a thread reads a gate value
// once and adds its product with each token's, and the tokens' sums go
// through one tree side by side. Measured alone with the pick behind it,
// us for 1 / 3 / 6 tokens: a token at a time 27 / 37 / 44, three at once
// 26 / 31 / 35, and all of a batch's in one block 27 / 33 / 53, which the
// tokens' own values bound and not the gate's. Few enough blocks that the
// GPU holds them all at once let the kernels after this one start beside
// it, and the experts' read their weights ahead while it runs.
//
// The scores of R tokens, R known where it is compiled: `acc` and the
// tree's rows are then registers and straight code.
template <unsigned int R>
__device__ __forceinline__ void dsv41_moe_scores_of(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    float* __restrict__ score,
    float (*red)[DSV41_MOE_THREADS],
    unsigned int H,
    unsigned int experts,
    unsigned int first) {
    const unsigned int tid = threadIdx.x;
    const unsigned int each = (experts + gridDim.x - 1u) / gridDim.x;
    const __nv_bfloat16* mine = x + (size_t)first * H;
    for (unsigned int e = blockIdx.x * each; e < experts && e < (blockIdx.x + 1u) * each; ++e) {
        const __nv_bfloat16* row = gate + (size_t)e * H;
        float acc[R];
        #pragma unroll
        for (unsigned int r = 0; r < R; ++r) acc[r] = 0.0f;
        for (unsigned int d = tid; d < H; d += DSV41_MOE_THREADS) {
            const float w = __bfloat162float(row[d]);
            #pragma unroll
            for (unsigned int r = 0; r < R; ++r)
                acc[r] += __bfloat162float(mine[(size_t)r * H + d]) * w;
        }
        #pragma unroll
        for (unsigned int r = 0; r < R; ++r) red[r][tid] = acc[r];
        __syncthreads();
        for (unsigned int width = DSV41_MOE_THREADS / 2; width > 0; width >>= 1) {
            if (tid < width) {
                #pragma unroll
                for (unsigned int r = 0; r < R; ++r) red[r][tid] += red[r][tid + width];
            }
            __syncthreads();
        }
        // Thread 0 keeps the sums: the next expert's are written over them.
        float logit[R];
        #pragma unroll
        for (unsigned int r = 0; r < R; ++r) logit[r] = red[r][0];
        if (tid == 0) {
            #pragma unroll
            for (unsigned int r = 0; r < R; ++r)
                score[(size_t)(first + r) * experts + e] =
                    sqrtf(logit[r] > 20.0f ? logit[r] : log1pf(expf(logit[r])));
        }
    }
}

extern "C" __global__ void __launch_bounds__(DSV41_MOE_THREADS) dsv41_moe_scores(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ gate_bytes,
    float* __restrict__ score,
    unsigned int H,
    unsigned int experts,
    unsigned int T) {
    atlas_pdl_enter_touch({gate_bytes, 2u * H, 2ull * H}, {gate_bytes, 0u, 0ull}, experts,
                          blockIdx.y * gridDim.x + blockIdx.x, dsv41_touchers(gridDim.x));
    __shared__ float red[DSV41_SCORED_ROWS][DSV41_MOE_THREADS];
    const __nv_bfloat16* gate = (const __nv_bfloat16*)gate_bytes;
    const unsigned int first = blockIdx.y * DSV41_SCORED_ROWS;
    if (first >= T) return;
    switch (T - first < DSV41_SCORED_ROWS ? T - first : DSV41_SCORED_ROWS) {
        case 1: return dsv41_moe_scores_of<1>(x, gate, score, red, H, experts, first);
        case 2: return dsv41_moe_scores_of<2>(x, gate, score, red, H, experts, first);
        default: return dsv41_moe_scores_of<3>(x, gate, score, red, H, experts, first);
    }
}

static __device__ __forceinline__ uint4 dsv41_moe_ld_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 dsv41_moe_ld_v4_ca(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// High-occupancy vectorized row-major BF16 router gate (`1 <= T <= 6`, 1 expert/CTA,
// 128 threads -> 8 CTAs/SM on GB10, ~18 us cold DRAM vs ~22-24 us TC-tiled).
// Grid (experts, 1, 1), block 128. Requires H % 8 == 0, 1 <= T <= 6.
extern "C" __global__ void __launch_bounds__(128) dsv41_moe_scores_vec_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    float* __restrict__ score,
    unsigned int H,
    unsigned int experts,
    unsigned int T) {
    atlas_pdl_enter_serial();
    const unsigned int e = blockIdx.x;
    if (e >= experts) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int n4 = H >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(gate + (size_t)e * H);
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int i = tid; i < n4; i += 128u) {
        uint4 xv[6];
        #pragma unroll
        for (int t = 0; t < 6; ++t) {
            xv[t] = (t < (int)T)
                        ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * H) + i)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint4 wv = dsv41_moe_ld_v4_ca(w_row + i);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int t = 0; t < 6; ++t) {
            if (t < (int)T) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[t]);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 wf = __bfloat1622float2(wb[q]);
                    const float2 xf = __bfloat1622float2(xb[q]);
                    acc[t] += wf.x * xf.x + wf.y * xf.y;
                }
            }
        }
    }
    __shared__ float sm[6][4];
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        if (t < (int)T) {
            float v = acc[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0u) sm[t][warp] = v;
        }
    }
    __syncthreads();
    if (tid < T) {
        const float logit = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        score[(size_t)tid * experts + e] =
            sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
    }
}

// Tile row-major BF16 [N, K] into [N/8, K/64, 1024 B] (two 512 B warp-coalesced
// halves matching `dsv41_moe_scores_tc_tiled` lane layout: lane = 4*g + c).
// Grid: (N / 8, K / 64, 1), Block: 32.
extern "C" __global__ void dsv41_tile_bf16_8x64(
    const __nv_bfloat16* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int N,
    unsigned int K) {
    const unsigned int n8 = blockIdx.x, kp = blockIdx.y;
    const unsigned int n_kp = K >> 6;
    if (n8 >= (N >> 3) || kp >= n_kp) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const __nv_bfloat16* row = src + (size_t)((n8 << 3) + g) * K + (kp << 6) + (c << 3);
    const size_t tile = ((size_t)n8 * n_kp + kp) * 1024ull;
    *reinterpret_cast<uint4*>(dst + tile + lane * 16u) = *reinterpret_cast<const uint4*>(row);
    *reinterpret_cast<uint4*>(dst + tile + 512u + lane * 16u) =
        *reinterpret_cast<const uint4*>(row + 32u);
}

// Tensor-core single-read router gate scores for T <= 16 tokens:
// score[t, e] = sqrt(softplus(x[t] . gate[e])).
// Each CTA computes 8 experts (full N=8 width of m16n8k16, 48 CTAs across
// GB10's 48 SMs for 384 experts -> zero idle half-warp!).
// Grid (experts / 8, 1, 1), block 256. Requires experts % 8 == 0, H % 64 == 0, 1 <= T <= 16.
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_scores_tc(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ gate_bytes,
    float* __restrict__ score,
    unsigned int H,
    unsigned int experts,
    unsigned int T) {
    atlas_pdl_enter_serial();
    const __nv_bfloat16* gate = reinterpret_cast<const __nv_bfloat16*>(gate_bytes);
    const unsigned int e0 = blockIdx.x * 8u;
    if (e0 >= experts) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const __nv_bfloat16* w_row =
        (e0 + g < experts) ? gate + (size_t)(e0 + g) * H : nullptr;
    const __nv_bfloat16* x_lo = (g < T) ? x + (size_t)g * H : nullptr;
    const __nv_bfloat16* x_hi = (g + 8u < T) ? x + (size_t)(g + 8u) * H : nullptr;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned int step = 8u * 64u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int k0 = warp * 64u + c * 8u;
    if (k0 < H) {
        uint4 w0_0 = w_row ? dsv41_moe_ld_v4(w_row + k0) : zero;
        uint4 w1_0 = w_row ? dsv41_moe_ld_v4(w_row + k0 + 32u) : zero;
        uint4 w0_1 = (w_row && k0 + step < H) ? dsv41_moe_ld_v4(w_row + k0 + step) : zero;
        uint4 w1_1 = (w_row && k0 + step < H) ? dsv41_moe_ld_v4(w_row + k0 + step + 32u) : zero;
        for (unsigned int k = k0; k < H; k += step) {
            uint4 w0_2 =
                (w_row && k + 2u * step < H) ? dsv41_moe_ld_v4(w_row + k + 2u * step) : zero;
            uint4 w1_2 = (w_row && k + 2u * step < H)
                ? dsv41_moe_ld_v4(w_row + k + 2u * step + 32u)
                : zero;
            const uint4 a0_lo = x_lo ? __ldg((const uint4*)(x_lo + k)) : zero;
            const uint4 a1_lo = x_lo ? __ldg((const uint4*)(x_lo + k + 32u)) : zero;
            const uint4 a0_hi = x_hi ? __ldg((const uint4*)(x_hi + k)) : zero;
            const uint4 a1_hi = x_hi ? __ldg((const uint4*)(x_hi + k + 32u)) : zero;
            const unsigned int ww[8] = {w0_0.x, w0_0.y, w0_0.z, w0_0.w,
                                        w1_0.x, w1_0.y, w1_0.z, w1_0.w};
            const unsigned int xl[8] = {a0_lo.x, a0_lo.y, a0_lo.z, a0_lo.w,
                                        a1_lo.x, a1_lo.y, a1_lo.z, a1_lo.w};
            const unsigned int xh[8] = {a0_hi.x, a0_hi.y, a0_hi.z, a0_hi.w,
                                        a1_hi.x, a1_hi.y, a1_hi.z, a1_hi.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(xl[2 * j]), "r"(xh[2 * j]), "r"(xl[2 * j + 1]), "r"(xh[2 * j + 1]),
                      "r"(ww[2 * j]), "r"(ww[2 * j + 1]));
            }
            w0_0 = w0_1; w1_0 = w1_1;
            w0_1 = w0_2; w1_1 = w1_2;
        }
    }
    __shared__ float red[8][32][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) red[warp][lane][q] = acc[q];
    __syncthreads();
    if (warp != 0u) return;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned int t = (q < 2) ? g : (g + 8u);
        const unsigned int e_off = 2u * c + (unsigned int)(q & 1);
        if (t < T && e0 + e_off < experts) {
            float logit = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) logit += red[w][lane][q];
            score[(size_t)t * experts + e0 + e_off] =
                sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
        }
    }
}

// Coalesced 8x64-tiled tensor-core router gate (`~240 GB/s` on GB10 LPDDR5X):
// 8 warps stream contiguous K-slices with kU=2 double-buffered 16-byte loads.
// Grid (experts / 8, ceil(T / 16), 1), block 256. Requires experts % 8 == 0, H % 64 == 0, 1 <= T <= 64.
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_scores_tc_tiled(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ gate_l2,
    float* __restrict__ score,
    unsigned int H,
    unsigned int experts,
    unsigned int T) {
    atlas_pdl_enter_serial();
    const unsigned int n8 = blockIdx.x;
    const unsigned int t0 = blockIdx.y << 4;
    const unsigned int e0 = n8 << 3;
    if (e0 >= experts || t0 >= T) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned int n_kp = H >> 6;
    const unsigned int p0 = (n_kp * warp) >> 3;
    const unsigned int p1 = (n_kp * (warp + 1u)) >> 3;
    const unsigned char* w_base = gate_l2 + (size_t)n8 * n_kp * 1024ull + lane * 16u;
    const __nv_bfloat16* x_lo = (t0 + g < T) ? x + (size_t)(t0 + g) * H : nullptr;
    const __nv_bfloat16* x_hi = (t0 + g + 8u < T) ? x + (size_t)(t0 + g + 8u) * H : nullptr;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        uint4 wa0[2], wa1[2], wb0[2], wb1[2];
        auto load2 = [&](uint4 (&w0)[2], uint4 (&w1)[2], unsigned int p) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const unsigned int kp = p + (unsigned int)u;
                if (kp < p1) {
                    w0[u] = dsv41_moe_ld_v4_ca(w_base + (size_t)kp * 1024ull);
                    w1[u] = dsv41_moe_ld_v4_ca(w_base + (size_t)kp * 1024ull + 512u);
                }
            }
        };
        auto comp2 = [&](const uint4 (&w0)[2], const uint4 (&w1)[2], unsigned int p) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const unsigned int kp = p + (unsigned int)u;
                if (kp >= p1) break;
                const unsigned int k = (kp << 6) + (c << 3);
                const uint4 a0_lo = x_lo ? __ldg((const uint4*)(x_lo + k)) : zero;
                const uint4 a1_lo = x_lo ? __ldg((const uint4*)(x_lo + k + 32u)) : zero;
                const uint4 a0_hi = x_hi ? __ldg((const uint4*)(x_hi + k)) : zero;
                const uint4 a1_hi = x_hi ? __ldg((const uint4*)(x_hi + k + 32u)) : zero;
                const unsigned int ww[8] = {w0[u].x, w0[u].y, w0[u].z, w0[u].w,
                                            w1[u].x, w1[u].y, w1[u].z, w1[u].w};
                const unsigned int xl[8] = {a0_lo.x, a0_lo.y, a0_lo.z, a0_lo.w,
                                            a1_lo.x, a1_lo.y, a1_lo.z, a1_lo.w};
                const unsigned int xh[8] = {a0_hi.x, a0_hi.y, a0_hi.z, a0_hi.w,
                                            a1_hi.x, a1_hi.y, a1_hi.z, a1_hi.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(xl[2 * j]), "r"(xh[2 * j]), "r"(xl[2 * j + 1]), "r"(xh[2 * j + 1]),
                          "r"(ww[2 * j]), "r"(ww[2 * j + 1]));
                }
            }
        };
        load2(wa0, wa1, p0);
        for (unsigned int p = p0; p < p1; p += 4u) {
            if (p + 2u < p1) load2(wb0, wb1, p + 2u);
            comp2(wa0, wa1, p);
            if (p + 2u >= p1) break;
            if (p + 4u < p1) load2(wa0, wa1, p + 4u);
            comp2(wb0, wb1, p + 2u);
        }
    }
    __shared__ float red[8][32][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) red[warp][lane][q] = acc[q];
    __syncthreads();
    if (warp != 0u) return;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned int t = t0 + ((q < 2) ? g : (g + 8u));
        const unsigned int e_off = 2u * c + (unsigned int)(q & 1);
        if (t < T && e0 + e_off < experts) {
            const float s0 = (red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q]);
            const float s1 = (red[4][lane][q] + red[5][lane][q]) + (red[6][lane][q] + red[7][lane][q]);
            const float logit = s0 + s1;
            score[(size_t)t * experts + e0 + e_off] =
                sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
        }
    }
}

// score[i] = sqrt(softplus(score[i])), in place: a batch's scores from the
// logits a GEMM left (x . gate^T in FP32), as `dsv41_moe_scores` leaves them.
extern "C" __global__ void dsv41_moe_soften(float* __restrict__ score, unsigned int count) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float logit = score[i];
    score[i] = sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
}

static __device__ __forceinline__ unsigned long long dsv41_moe_pack_key(float v, unsigned int e) {
    if (!(v > -INFINITY)) return 0ull;
    unsigned int b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    const unsigned int uv = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return ((unsigned long long)uv << 16) | (unsigned long long)(0xFFFFu - e);
}

template <int C>
static __device__ __forceinline__ void dsv41_soften_pick_one(
    const float* __restrict__ row,
    const float* __restrict__ sb,
    unsigned int lane,
    unsigned int experts,
    unsigned int top_k,
    unsigned int& my_e,
    float& my_sc) {
    float sv[C];
    unsigned long long keys[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const unsigned int e = lane + ((unsigned int)c << 5);
        float sc = 0.0f;
        if (e < experts) {
            const float logit = __ldg(row + e);
            sc = sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
        }
        sv[c] = sc;
        keys[c] = (e < experts) ? dsv41_moe_pack_key(sc + sb[e], e) : 0ull;
    }
    my_e = DSV41_NO_TOKEN;
    my_sc = 0.0f;
    for (unsigned int k = 0u; k < top_k; ++k) {
        unsigned long long best = 0ull;
        #pragma unroll
        for (int c = 0; c < C; ++c) best = best > keys[c] ? best : keys[c];
        #pragma unroll
        for (unsigned int o = 16u; o > 0u; o >>= 1) {
            const unsigned long long ov = __shfl_xor_sync(0xffffffffu, best, o);
            best = best > ov ? best : ov;
        }
        const unsigned int bi =
            (best == 0ull) ? DSV41_NO_TOKEN : (0xFFFFu - (unsigned int)(best & 0xFFFFu));
        float bsc = 0.0f;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            if (keys[c] == best && best != 0ull) {
                bsc = sv[c];
                keys[c] = 0ull;
            }
        }
        if (bi < experts) bsc = __shfl_sync(0xffffffffu, bsc, bi & 31u);
        if (lane == k) {
            my_e = bi;
            my_sc = (bi < experts) ? bsc : 0.0f;
        }
    }
}

// Fused `soften` + top-k `pick` at 1 warp per token (8 tokens / 256-thread CTA):
// eliminates the full-scores DRAM round-trip of `dsv41_moe_soften` and replaces
// 16-warp/12-barrier `dsv41_moe_pick` with barrier-free warp shuffles.
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_soften_pick_warp(
    const float* __restrict__ raw_logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const unsigned int* __restrict__ token_ids,
    unsigned int image_token_id,
    unsigned int* __restrict__ chosen,
    float* __restrict__ weights,
    unsigned int tokens,
    unsigned int experts,
    unsigned int top_k,
    float route_scale,
    unsigned int by_expert) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    __shared__ float s_b_def[DSV41_MAX_EXPERTS];
    __shared__ float s_b_vl[DSV41_MAX_EXPERTS];
    __shared__ unsigned int w_pick[8][DSV41_MAX_TOPK];
    __shared__ float w_sc[8][DSV41_MAX_TOPK];
    const bool check_vl = (bias_vl != nullptr && token_ids != nullptr && image_token_id != 0u);
    for (unsigned int i = tid; i < experts; i += 256u) {
        s_b_def[i] = __ldg(bias + i);
        if (check_vl) s_b_vl[i] = __ldg(bias_vl + i);
    }
    __syncthreads();
    const unsigned int t = (blockIdx.x << 3) + warp;
    if (t >= tokens) return;
    const bool use_vl = check_vl && (__ldg(token_ids + t) == image_token_id);
    const float* sb = use_vl ? s_b_vl : s_b_def;
    const float* row = raw_logits + (size_t)t * experts;
    unsigned int my_e;
    float my_sc;
    if (experts <= 128u) {
        dsv41_soften_pick_one<4>(row, sb, lane, experts, top_k, my_e, my_sc);
    } else if (experts <= 384u) {
        dsv41_soften_pick_one<12>(row, sb, lane, experts, top_k, my_e, my_sc);
    } else {
        dsv41_soften_pick_one<16>(row, sb, lane, experts, top_k, my_e, my_sc);
    }
    if (lane < top_k) {
        w_pick[warp][lane] = my_e;
        w_sc[warp][lane] = my_sc;
    }
    __syncwarp();
    if (lane != 0u) return;
    float sum = 0.0f;
    for (unsigned int k = 0u; k < top_k; ++k) sum += w_sc[warp][k];
    if (by_expert) {
        for (unsigned int k = 1u; k < top_k; ++k) {
            const unsigned int ke = w_pick[warp][k];
            const float ks = w_sc[warp][k];
            unsigned int at = k;
            while (at > 0u && w_pick[warp][at - 1u] > ke) {
                w_pick[warp][at] = w_pick[warp][at - 1u];
                w_sc[warp][at] = w_sc[warp][at - 1u];
                --at;
            }
            w_pick[warp][at] = ke;
            w_sc[warp][at] = ks;
        }
    }
    const float denom = sum + 1e-20f;
    for (unsigned int k = 0u; k < top_k; ++k) {
        chosen[(size_t)t * top_k + k] = w_pick[warp][k];
        weights[(size_t)t * top_k + k] = w_sc[warp][k] / denom * route_scale;
    }
}

// The top_k of score + bias and their weights, as `dsv41_moe_route` picks
// them: best first, the lower expert first among equals. One block per
// token, one thread per expert: a thread counts the experts ahead of its own.
// With `by_expert` the chosen leave in ascending expert order, the order the
// reference adds their outputs in, each with its weight.
extern "C" __global__ void __launch_bounds__(DSV41_MAX_EXPERTS) dsv41_moe_pick(
    const float* __restrict__ score,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const unsigned int* __restrict__ token_ids,
    unsigned int image_token_id,
    unsigned int* __restrict__ chosen,
    float* __restrict__ weights,
    unsigned int experts,
    unsigned int top_k,
    float route_scale,
    unsigned int by_expert) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    __shared__ float warp_v[16];
    __shared__ unsigned int warp_i[16];
    __shared__ unsigned int pick[DSV41_MAX_TOPK];
    const float* s = score + (size_t)t * experts;
    const bool use_vl = (bias_vl != nullptr && token_ids != nullptr && image_token_id != 0u
                         && token_ids[t] == image_token_id);
    const float* b = use_vl ? bias_vl : bias;
    float mine = (tid < experts) ? (s[tid] + b[tid]) : -INFINITY;
    unsigned int my_id = (tid < experts) ? tid : DSV41_NO_TOKEN;

    // Fast O(top_k) warp-shuffled block-max selection (exact same tie-break:
    // larger score+bias wins, lower expert id wins ties).
    for (unsigned int k = 0; k < top_k; ++k) {
        float bv = mine;
        unsigned int bi = my_id;
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (dsv41_candidate_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            warp_v[warp] = bv;
            warp_i[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float gv = (lane < 16u) ? warp_v[lane] : -INFINITY;
            unsigned int gi = (lane < 16u) ? warp_i[lane] : DSV41_NO_TOKEN;
            #pragma unroll
            for (unsigned int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const unsigned int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (dsv41_candidate_before(ov, oi, gv, gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0u) pick[k] = gi;
        }
        __syncthreads();
        if (my_id == pick[k]) {
            mine = -INFINITY;
            my_id = DSV41_NO_TOKEN;
        }
    }
    if (tid != 0) return;
    float sum = 0.0f;
    for (unsigned int k = 0; k < top_k; ++k) sum += s[pick[k]];
    unsigned int order[DSV41_MAX_TOPK];
    for (unsigned int k = 0; k < top_k; ++k) {
        unsigned int at = k;
        for (; by_expert && at > 0 && order[at - 1] > pick[k]; --at) order[at] = order[at - 1];
        order[at] = pick[k];
    }
    for (unsigned int k = 0; k < top_k; ++k) {
        chosen[(size_t)t * top_k + k] = order[k];
        weights[(size_t)t * top_k + k] = s[order[k]] / (sum + 1e-20f) * route_scale;
    }
}

// out[row] = BF16(sum over blocks of 32 columns of (sum_k w4[row, k] * x[k]) * 2^scale),
// one vector x. w4 [n, k / 2] packs two E2M1 values a byte, low nibble first;
// scales [n, k / 32] are E8M0. One thread per row.
extern "C" __global__ void __launch_bounds__(DSV41_MOE_THREADS) dsv41_fp4_gemv(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w4,
    const unsigned char* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    unsigned int n,
    unsigned int k) {
    atlas_pdl_enter();
    __shared__ float xs[DSV41_MAX_K];
    for (unsigned int d = threadIdx.x; d < k; d += DSV41_MOE_THREADS) xs[d] = __bfloat162float(x[d]);
    __syncthreads();
    const unsigned int row = blockIdx.x * DSV41_MOE_THREADS + threadIdx.x;
    if (row >= n) return;
    const unsigned char* w = w4 + (size_t)row * (k / 2);
    const unsigned char* s = scales + (size_t)row * (k / 32);
    float acc = 0.0f;
    for (unsigned int block = 0; block < k / 32; ++block) {
        float part = 0.0f;
        for (unsigned int i = 0; i < 16; ++i) {
            const unsigned int byte = w[block * 16 + i];
            part += dsv41_fp4(byte & 15u) * xs[block * 32 + 2 * i];
            part += dsv41_fp4(byte >> 4) * xs[block * 32 + 2 * i + 1];
        }
        acc += part * __uint_as_float((unsigned int)s[block] << 23);
    }
    out[row] = __float2bfloat16(acc);
}

// h = BF16(weight * silu(min(gate, limit)) * clamp(up, -limit, limit)).
extern "C" __global__ void dsv41_swiglu(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ h,
    unsigned int n,
    float weight,
    float limit) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    h[i] = __float2bfloat16(
        dsv41_swiglu_one(__bfloat162float(gate[i]), __bfloat162float(up[i]), weight, limit));
}

// acc += x, FP32 += BF16; and the rounding back.
extern "C" __global__ void dsv41_accumulate(
    float* __restrict__ acc, const __nv_bfloat16* __restrict__ x, unsigned int n) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += __bfloat162float(x[i]);
}

extern "C" __global__ void dsv41_round_bf16(
    const float* __restrict__ acc, __nv_bfloat16* __restrict__ out, unsigned int n) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(acc[i]);
}
