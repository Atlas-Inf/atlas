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

// Tensor-core single-read router gate scores for T <= 16 tokens:
// score[t, e] = sqrt(softplus(x[t] . gate[e])).
// Each CTA computes 4 experts (96 CTAs -> 2 full waves across GB10's 48 SMs
// for 384 experts), reading `gate` ONCE across all T <= 16 tokens via 16-byte
// loads with 2-ahead prefetch and BF16 m16n8k16 MMA.
// Grid (experts / 4, 1, 1), block 256. Requires experts % 4 == 0, H % 64 == 0, 1 <= T <= 16.
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_scores_tc(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ gate_bytes,
    float* __restrict__ score,
    unsigned int H,
    unsigned int experts,
    unsigned int T) {
    atlas_pdl_enter();
    const __nv_bfloat16* gate = reinterpret_cast<const __nv_bfloat16*>(gate_bytes);
    const unsigned int e0 = blockIdx.x * 4u;
    if (e0 >= experts) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned int e_local = g & 3u;
    const __nv_bfloat16* w_row =
        (g < 4u && e0 + e_local < experts) ? gate + (size_t)(e0 + e_local) * H : nullptr;
    const __nv_bfloat16* x_lo = (g < T) ? x + (size_t)g * H : nullptr;
    const __nv_bfloat16* x_hi = (g + 8u < T) ? x + (size_t)(g + 8u) * H : nullptr;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned int step = 8u * 64u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int k0 = warp * 64u + c * 8u;
    if (k0 < H) {
        uint4 w0_0 = w_row ? __ldg((const uint4*)(w_row + k0)) : zero;
        uint4 w1_0 = w_row ? __ldg((const uint4*)(w_row + k0 + 32u)) : zero;
        uint4 w0_1 = (w_row && k0 + step < H) ? __ldg((const uint4*)(w_row + k0 + step)) : zero;
        uint4 w1_1 = (w_row && k0 + step < H) ? __ldg((const uint4*)(w_row + k0 + step + 32u)) : zero;
        for (unsigned int k = k0; k < H; k += step) {
            uint4 w0_2 =
                (w_row && k + 2u * step < H) ? __ldg((const uint4*)(w_row + k + 2u * step)) : zero;
            uint4 w1_2 = (w_row && k + 2u * step < H)
                ? __ldg((const uint4*)(w_row + k + 2u * step + 32u))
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
        if (t < T && e_off < 4u && e0 + e_off < experts) {
            float logit = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) logit += red[w][lane][q];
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
