// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash: the token with the largest logit, without the whole
// head. A greedy step asks nothing else of its logits, and the head is 331
// MB a rank that a step reads at the speed of memory.
//
// A rank holds a quarter of the vocabulary, its rows of the head in BF16
// and a copy of them in FP8 (the draft head's). A step reads the copy,
// which gives every token a coarse logit, and a bound on how far the head's
// own logit can lie from it (`head_bound.rs`: |exact - coarse| <= |x| *
// bound[v], before the head's value is rounded to BF16). Then:
//
//   dsv41_head_low    a rank's best lower bound of a row, coarse - |x| *
//                     bound, and |x|. The ranks gather these: some token's
//                     logit is at least the largest of them.
//   dsv41_head_keep   a rank's tokens whose upper bound, coarse + |x| *
//                     bound, reaches that, compared as BF16 rounds them:
//                     rounding keeps order, so a token left out is strictly
//                     below the row's largest logit after it too, and can
//                     neither be it nor tie with it.
//   dsv41_head_exact  the kept tokens' logits by `dense_gemv_bf16`'s own
//                     additions in its order, so their bytes are the
//                     head's, and a block's best of them.
//   dsv41_head_pick   the best of every rank's, which the ranks gathered:
//                     the largest value, and the lowest token among equals,
//                     as `argmax_bf16` over the whole row picks.
//
// The token with the largest logit is always kept (its upper bound is at
// least its logit, which is at least any lower bound), with every token
// that ties with it, so the pick is the whole head's argmax. Where the
// bound rules little out (a flat row), more of the head is read, up to all
// of it, a token at a time.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "dsv41_common.cuh"

#define DSV41_HEAD_THREADS 1024

// A block's sum, or its largest, of what its threads hold in `part`.
__device__ __forceinline__ void dsv41_head_reduce(float* part, bool largest) {
    for (unsigned int step = DSV41_HEAD_THREADS / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) {
            const float other = part[threadIdx.x + step];
            part[threadIdx.x] = largest ? fmaxf(part[threadIdx.x], other) : part[threadIdx.x] + other;
        }
        __syncthreads();
    }
}

// x [rows, K] BF16; coarse [rows, n] FP32, this rank's tokens of each row;
// bound [n]. low[2 * row] = the row's best lower bound here, low[2 * row +
// 1] = |x|; count[row] = 0, for `dsv41_head_keep`. Grid rows, block 1024.
extern "C" __global__ void __launch_bounds__(DSV41_HEAD_THREADS) dsv41_head_low(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ coarse,
    const float* __restrict__ bound,
    float* __restrict__ low,
    unsigned int* __restrict__ count,
    unsigned int n,
    unsigned int K) {
    atlas_pdl_enter();
    __shared__ float part[DSV41_HEAD_THREADS];
    const unsigned int t = threadIdx.x, row = blockIdx.x;
    const __nv_bfloat16* of_row = x + (size_t)row * K;
    float squares = 0.0f;
    for (unsigned int k = t; k < K; k += DSV41_HEAD_THREADS) {
        const float v = __bfloat162float(of_row[k]);
        squares += v * v;
    }
    part[t] = squares;
    __syncthreads();
    dsv41_head_reduce(part, false);
    const float norm = sqrtf(part[0]);
    __syncthreads();
    const float* c = coarse + (size_t)row * n;
    float best = -INFINITY;
    for (unsigned int v = t; v < n; v += DSV41_HEAD_THREADS) best = fmaxf(best, c[v] - norm * bound[v]);
    part[t] = best;
    __syncthreads();
    dsv41_head_reduce(part, true);
    if (t == 0) {
        low[2 * row] = part[0];
        low[2 * row + 1] = norm;
        count[row] = 0u;
    }
}

// The tokens of this rank a row cannot rule out, in list[row * n ..] in no
// order, count[row] of them. low [parts, low_rows, 2]: every rank's
// `dsv41_head_low` of the row. Grid rows, block 1024.
extern "C" __global__ void __launch_bounds__(DSV41_HEAD_THREADS) dsv41_head_keep(
    const float* __restrict__ coarse,
    const float* __restrict__ bound,
    const float* __restrict__ low,
    unsigned int* __restrict__ list,
    unsigned int* __restrict__ count,
    unsigned int n,
    unsigned int parts,
    unsigned int low_rows) {
    atlas_pdl_enter();
    const unsigned int row = blockIdx.x;
    float reached = -INFINITY;
    for (unsigned int p = 0; p < parts; ++p) reached = fmaxf(reached, low[((size_t)p * low_rows + row) * 2]);
    reached = dsv41_bf16(reached);
    const float norm = low[(size_t)row * 2 + 1];
    const float* c = coarse + (size_t)row * n;
    for (unsigned int v = threadIdx.x; v < n; v += DSV41_HEAD_THREADS) {
        if (dsv41_bf16(c[v] + norm * bound[v]) >= reached) list[(size_t)row * n + atomicAdd(count + row, 1u)] = v;
    }
}

#define DSV41_HEAD_PER 4u
#define DSV41_HEAD_LANES 64u

// The head's logits of a row's kept tokens, and block (b, row)'s best of
// them in found[(row * blocks + b) * 2 ..] as (value bits, token), token
// DSV41_NO_TOKEN where it had none. A block takes four tokens at a time,
// every `blocks * 4`th from its own, 64 threads a token: the lanes, the
// order of a lane's additions and the sums across lanes and warps are
// `dense_gemv_bf16`'s (common/dense_gemv_bf16.cu), which this file's flags
// compile as that one's do, so a value's bytes are the head's.
//
// x [rows, K] BF16, head [n, K] BF16 (this rank's rows; the first is token
// `first`), K a multiple of 8. Grid (blocks, rows), block 256.
extern "C" __global__ void __launch_bounds__(DSV41_HEAD_PER * DSV41_HEAD_LANES) dsv41_head_exact(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ head,
    const unsigned int* __restrict__ list,
    const unsigned int* __restrict__ count,
    unsigned int* __restrict__ found,
    unsigned int n,
    unsigned int K,
    unsigned int first) {
    atlas_pdl_enter();
    __shared__ float halves[DSV41_HEAD_PER * 2u];
    __shared__ float values[DSV41_HEAD_PER];
    __shared__ unsigned int tokens[DSV41_HEAD_PER];
    const unsigned int row = blockIdx.y;
    const unsigned int group = threadIdx.x / DSV41_HEAD_LANES, lane = threadIdx.x % DSV41_HEAD_LANES;
    const unsigned int have = count[row] < n ? count[row] : n;
    const uint4* a_vec = (const uint4*)(x + (size_t)row * K);
    float best = 0.0f;
    unsigned int best_token = DSV41_NO_TOKEN;
    for (unsigned int at = blockIdx.x * DSV41_HEAD_PER; at < have; at += gridDim.x * DSV41_HEAD_PER) {
        const bool mine = at + group < have;
        unsigned int v = 0u;
        if (mine) {
            v = list[(size_t)row * n + at + group];
            const uint4* b_vec = (const uint4*)(head + (size_t)v * K);
            float acc = 0.0f;
            for (unsigned int kv = lane; kv < K / 8u; kv += DSV41_HEAD_LANES) {
                const uint4 a_data = a_vec[kv];
                const uint4 b_data = b_vec[kv];
                const unsigned int a_raw[4] = {a_data.x, a_data.y, a_data.z, a_data.w};
                const unsigned int b_raw[4] = {b_data.x, b_data.y, b_data.z, b_data.w};
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    __nv_bfloat16 a_lo, a_hi, b_lo, b_hi;
                    *(unsigned short*)&a_lo = (unsigned short)(a_raw[i] & 0xFFFF);
                    *(unsigned short*)&a_hi = (unsigned short)(a_raw[i] >> 16);
                    *(unsigned short*)&b_lo = (unsigned short)(b_raw[i] & 0xFFFF);
                    *(unsigned short*)&b_hi = (unsigned short)(b_raw[i] >> 16);
                    acc += __bfloat162float(a_lo) * __bfloat162float(b_lo);
                    acc += __bfloat162float(a_hi) * __bfloat162float(b_hi);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
            if ((threadIdx.x & 31u) == 0u) halves[group * 2u + lane / 32u] = acc;
        }
        __syncthreads();
        if (mine && lane == 0u) {
            const float value = dsv41_bf16(halves[group * 2u] + halves[group * 2u + 1u]);
            // A logit that is not a number is never an argmax's pick.
            if (value == value && dsv41_candidate_before(value, first + v, best, best_token)) {
                best = value;
                best_token = first + v;
            }
        }
        __syncthreads();
    }
    if (lane == 0u) {
        values[group] = best;
        tokens[group] = best_token;
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    for (unsigned int g = 1u; g < DSV41_HEAD_PER; ++g) {
        if (dsv41_candidate_before(values[g], tokens[g], best, best_token)) {
            best = values[g];
            best_token = tokens[g];
        }
    }
    unsigned int* out = found + ((size_t)row * gridDim.x + blockIdx.x) * 2u;
    out[0] = __float_as_uint(best);
    out[1] = best_token;
}

// What a row of logits begins with when the row was not computed, only its
// largest picked: four BF16 values that are not numbers, in this order, then
// the step that picked and its token. No head writes this, so whoever reads
// the row can tell, and a head that runs later writes over it.
#define DSV41_HEAD_MARK 0x7fc1u

// out[row] = the token of the row's largest logit, from every rank's
// blocks' best (found [parts, found_rows, blocks, 2]); token 0 where no
// rank kept any, as an argmax over a row of no numbers picks. With `mark`
// (rows of `mark_stride` BF16 values, the logits the step did not compute),
// each row's mark, `step` and token too. Grid 1, a thread a row.
extern "C" __global__ void dsv41_head_pick(
    const unsigned int* __restrict__ found,
    unsigned int* __restrict__ out,
    unsigned short* __restrict__ mark,
    unsigned int rows,
    unsigned int blocks,
    unsigned int parts,
    unsigned int found_rows,
    unsigned int mark_stride,
    unsigned int step) {
    atlas_pdl_enter();
    const unsigned int row = threadIdx.x;
    if (row >= rows) return;
    float best = 0.0f;
    unsigned int best_token = DSV41_NO_TOKEN;
    for (unsigned int p = 0; p < parts; ++p) {
        const unsigned int* of_row = found + ((size_t)p * found_rows + row) * blocks * 2u;
        for (unsigned int b = 0; b < blocks; ++b) {
            const float value = __uint_as_float(of_row[2u * b]);
            if (dsv41_candidate_before(value, of_row[2u * b + 1u], best, best_token)) {
                best = value;
                best_token = of_row[2u * b + 1u];
            }
        }
    }
    const unsigned int token = best_token == DSV41_NO_TOKEN ? 0u : best_token;
    out[row] = token;
    if (!mark) return;
    unsigned short* m = mark + (size_t)row * mark_stride;
    for (unsigned int i = 0; i < 4u; ++i) m[i] = (unsigned short)(DSV41_HEAD_MARK + i);
    m[4] = (unsigned short)step;
    m[5] = (unsigned short)(step >> 16);
    m[6] = (unsigned short)token;
    m[7] = (unsigned short)(token >> 16);
}

// ---------------------------------------------------------------------------
// 100% Mathematically Lossless MXFP6 (E2M3) HeadPick + Shared DSpark Head:
//   - Weight table: 131 MB/rank (24% smaller than 173 MB FP8 L1), shared by
//     both HeadPick (0-ULP exact BF16 argmax via Cauchy-Schwarz) and DSpark.
//   - Double-MXFP8 residual activations (`x = x_hi + x_lo + dx`, |dx|/|x| ~
//     0.06%) packed into one m16n8k32 MMA tile (`e4m3 x e2m3`), achieving a
//     bound within 1.09x of BF16xFP8 at ~254 GB/s (~520 us) with fused `low`.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ int dsv41_fp6_f2ord(float f) {
    const int bits = __float_as_int(f);
    return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
}

static __device__ __forceinline__ float dsv41_fp6_ord2f(int u) {
    return __int_as_float((u >= 0) ? u : (u ^ 0x7FFFFFFF));
}

static __device__ __forceinline__ uint4 dsv41_fp6_ld_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ uint2 dsv41_fp6_ld_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ unsigned int dsv41_fp6_ld_u32(const void* p) {
    unsigned int v;
    asm volatile("ld.global.ca.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ void dsv41_mma_fp6_e2m3(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned short a_byte, unsigned int sfb, unsigned short b_byte) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3"
        ".f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},"
        "{%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(a_byte),
          "h"((unsigned short)0), "r"(sfb), "h"(b_byte), "h"((unsigned short)0));
}

// Nearest SM121 FP6 E2M3 6-bit code (bits [5:0]: bit5=sign, [4:3]=exp, [2:0]=mant).
static __device__ __forceinline__ unsigned int dsv41_e2m3_encode(float v) {
    const unsigned int sign = (v < 0.0f) ? 32u : 0u;
    const float a = fminf(fabsf(v), 7.5f);
    unsigned int mag;
    if (a < 1.9375f) {
        mag = (unsigned int)__float2int_rn(a * 8.0f);
    } else if (a < 3.875f) {
        mag = 8u + (unsigned int)__float2int_rn(a * 4.0f);
    } else {
        mag = 16u + (unsigned int)__float2int_rn(a * 2.0f);
        if (mag > 31u) mag = 31u;
    }
    return sign | mag;
}

static __device__ __forceinline__ float dsv41_e2m3_decode(unsigned int code) {
    const unsigned int mag = code & 31u;
    const unsigned int e = mag >> 3, m = mag & 7u;
    const float val = (e == 0u) ? ((float)m * 0.125f)
                                : ((float)(8u + m) * ldexpf(1.0f, (int)e - 4));
    return (code & 32u) ? -val : val;
}

static __device__ __forceinline__ unsigned char dsv41_e8m0_tight(float amax, float max_rep) {
    if (!(amax > 0.0f)) return 127u;
    const float ratio = fmaxf(amax, 1e-30f) / max_rep;
    const unsigned int bits = __float_as_uint(ratio);
    int e = (int)((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return (unsigned char)e;
}

// Load-time GPU quantize of BF16 W [N, K] into warp-coalesced MXFP6 E2M3 tiles
// (w_lo: 512 B/tile, w_hi: 256 B/tile, w_sf: 32 B/tile) and FP64 per-row sums
// `acc_stats[3*n + {0: rr, 1: ww, 2: qq}]` for exact Cauchy-Schwarz bounds.
// Grid: (N / 16, K / 64, 1), Block: (32, 1, 1).
extern "C" __global__ void dsv41_quantize_fp6_e2m3(
    const __nv_bfloat16* __restrict__ src,
    unsigned char* __restrict__ dst_lo,
    unsigned char* __restrict__ dst_hi,
    unsigned char* __restrict__ dst_sf,
    double* __restrict__ acc_stats,
    unsigned int N,
    unsigned int K) {
    const unsigned int n16 = blockIdx.x, kp = blockIdx.y;
    const unsigned int n_kp = K >> 6;
    if (n16 >= (N >> 4) || kp >= n_kp) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int row0 = (n16 << 4) + g;
    const unsigned int row1 = row0 + 8u;
    const unsigned int k0 = kp << 6;

    auto quant_row32 = [&](unsigned int row, unsigned int k_base, unsigned int& sf_out,
                           unsigned int& hi_out, double& rr_s, double& ww_s, double& qq_s) -> unsigned int {
        const __nv_bfloat16* rp = src + (size_t)row * K + k_base;
        float lo[4], hi[4];
        float amax = 0.0f;
        bool bad = false;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo[j] = __bfloat162float(rp[4u * t + j]);
            hi[j] = __bfloat162float(rp[16u + 4u * t + j]);
            if (!isfinite(lo[j]) || !isfinite(hi[j])) bad = true;
            amax = fmaxf(amax, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        bad = __shfl_xor_sync(0xffffffffu, (int)bad, 1) || bad;
        bad = __shfl_xor_sync(0xffffffffu, (int)bad, 2) || bad;
        const unsigned char sf_b = bad ? 127u : dsv41_e8m0_tight(amax, 7.5f);
        sf_out = (unsigned int)sf_b;
        const float scale = __uint_as_float((unsigned int)sf_b << 23);
        const float inv = (amax > 0.0f && !bad) ? (1.0f / scale) : 0.0f;
        unsigned int p_lo = 0u, p_hi = 0u;
        double rr = bad ? (double)INFINITY : 0.0, ww = 0.0, qq = 0.0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int c_lo = bad ? 0u : dsv41_e2m3_encode(lo[j] * inv);
            const unsigned int c_hi = bad ? 0u : dsv41_e2m3_encode(hi[j] * inv);
            p_lo |= ((c_lo & 0xFu) | ((c_hi & 0xFu) << 4)) << (8 * j);
            p_hi |= (((c_lo >> 4) & 3u) | (((c_hi >> 4) & 3u) << 2)) << (8 * j);
            if (!bad) {
                const double w0 = (double)lo[j], q0 = (double)dsv41_e2m3_decode(c_lo) * (double)scale;
                const double w1 = (double)hi[j], q1 = (double)dsv41_e2m3_decode(c_hi) * (double)scale;
                rr += (w0 - q0) * (w0 - q0) + (w1 - q1) * (w1 - q1);
                ww += w0 * w0 + w1 * w1;
                qq += q0 * q0 + q1 * q1;
            }
        }
        hi_out = p_hi;
        rr_s += rr; ww_s += ww; qq_s += qq;
        return p_lo;
    };

    unsigned int s0, s1, s2, s3;
    unsigned int h00, h10, h01, h11;
    double rr0 = 0.0, ww0 = 0.0, qq0 = 0.0;
    double rr1 = 0.0, ww1 = 0.0, qq1 = 0.0;
    uint4 out_lo;
    out_lo.x = quant_row32(row0, k0, s0, h00, rr0, ww0, qq0);
    out_lo.y = quant_row32(row1, k0, s1, h10, rr1, ww1, qq1);
    out_lo.z = quant_row32(row0, k0 + 32u, s2, h01, rr0, ww0, qq0);
    out_lo.w = quant_row32(row1, k0 + 32u, s3, h11, rr1, ww1, qq1);
    const size_t tile = (size_t)n16 * n_kp + kp;
    *reinterpret_cast<uint4*>(dst_lo + tile * 512ull + lane * 16u) = out_lo;
    uint2 out_hi;
    out_hi.x = h00 | (h10 << 4);
    out_hi.y = h01 | (h11 << 4);
    *reinterpret_cast<uint2*>(dst_hi + tile * 256ull + lane * 8u) = out_hi;
    if (t == 0u) {
        *reinterpret_cast<unsigned int*>(dst_sf + tile * 32ull + g * 4u) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (acc_stats != nullptr) {
        // Sum across the 4 lanes t=0..3 sharing each row, then 1 FP64 atomicAdd per row.
        rr0 += __shfl_xor_sync(0xffffffffu, rr0, 1); rr0 += __shfl_xor_sync(0xffffffffu, rr0, 2);
        ww0 += __shfl_xor_sync(0xffffffffu, ww0, 1); ww0 += __shfl_xor_sync(0xffffffffu, ww0, 2);
        qq0 += __shfl_xor_sync(0xffffffffu, qq0, 1); qq0 += __shfl_xor_sync(0xffffffffu, qq0, 2);
        rr1 += __shfl_xor_sync(0xffffffffu, rr1, 1); rr1 += __shfl_xor_sync(0xffffffffu, rr1, 2);
        ww1 += __shfl_xor_sync(0xffffffffu, ww1, 1); ww1 += __shfl_xor_sync(0xffffffffu, ww1, 2);
        qq1 += __shfl_xor_sync(0xffffffffu, qq1, 1); qq1 += __shfl_xor_sync(0xffffffffu, qq1, 2);
        if (t == 0u) {
            atomicAdd(acc_stats + (size_t)row0 * 3u + 0u, rr0);
            atomicAdd(acc_stats + (size_t)row0 * 3u + 1u, ww0);
            atomicAdd(acc_stats + (size_t)row0 * 3u + 2u, qq0);
            atomicAdd(acc_stats + (size_t)row1 * 3u + 0u, rr1);
            atomicAdd(acc_stats + (size_t)row1 * 3u + 1u, ww1);
            atomicAdd(acc_stats + (size_t)row1 * 3u + 2u, qq1);
        }
    }
}

// Finalize exact mathematically lossless per-row Cauchy-Schwarz bounds `[N, 2]` FP32
// from FP64 `(rr, ww, qq)`. Grid: (ceil(N / 256), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_fp6_finalize_bounds(
    const double* __restrict__ acc_stats,
    float2* __restrict__ bounds,
    unsigned int N,
    unsigned int K) {
    const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= N) return;
    const double rr = acc_stats[(size_t)v * 3u + 0u];
    const double ww = acc_stats[(size_t)v * 3u + 1u];
    const double qq = acc_stats[(size_t)v * 3u + 2u];
    if (!isfinite(rr) || !isfinite(ww) || !isfinite(qq)) {
        bounds[v] = make_float2(INFINITY, INFINITY);
        return;
    }
    const double half_unit = 1.0 / 16777216.0;
    const double widened = 1.0 + 1.0 / 1024.0;
    const double coarse_depth = 2.2 * 8.0 * ((double)K + 64.0);
    const double bw = sqrt(rr) + half_unit * (128.0 * sqrt(ww) + coarse_depth * sqrt(qq));
    const double bdx = sqrt(ww);
    const float bw_f = nextafterf((float)(bw * widened), INFINITY);
    const float bdx_f = nextafterf((float)(bdx * widened), INFINITY);
    bounds[v] = make_float2(bw_f, bdx_f);
}

// 2x residual MXFP8 activation quantizer (`x = x_hi + x_lo + dx`) for HeadPick.
// Stores rows in 8-row chunks (`chunk = r / 8`, `local = r % 8`):
//   act_q[(chunk * 16 + local) * K ..]      = x_hi
//   act_q[(chunk * 16 + 8 + local) * K ..]  = x_lo
// Computes exact widened FP64 norms `(norm_xq, norm_dx)` in `row_norms[r]`,
// and resets `low_ord[part * rows + r] = f2ord(-INFINITY)` and `count[i * count_stride + r] = 0`.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_head_act_2x_mx(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ act_q,
    unsigned char* __restrict__ act_sf,
    float2* __restrict__ row_norms,
    int* __restrict__ low_ord,
    unsigned int* __restrict__ count,
    unsigned int rows,
    unsigned int K,
    unsigned int part_first,
    unsigned int part_count,
    unsigned int count_stride) {
    atlas_pdl_enter();
    __shared__ double s_xq[8];
    __shared__ double s_dx[8];
    const unsigned int r = blockIdx.x, tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ch = r >> 3, loc = r & 7u;
    const unsigned int r_hi = ch * 16u + loc;
    const unsigned int r_lo = r_hi + 8u;
    const unsigned int n_blk = K >> 5;
    double xq2 = 0.0, dx2 = 0.0;
    for (unsigned int blk = warp; blk < n_blk; blk += 8u) {
        const float v = __bfloat162float(x[(size_t)r * K + blk * 32u + lane]);
        const bool bad = !isfinite(v);
        float amax = bad ? 0.0f : fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_hi = dsv41_e8m0_tight(amax, 448.0f);
        const float sc_hi = __uint_as_float((unsigned int)sf_hi << 23);
        const float inv_hi = (amax > 0.0f) ? (1.0f / sc_hi) : 0.0f;
        const unsigned char c_hi = bad ? 0u : (unsigned char)__nv_cvt_float_to_fp8(v * inv_hi, __NV_SATFINITE, __NV_E4M3);
        const float v_hi = __half2float(__half(__nv_cvt_fp8_to_halfraw(c_hi, __NV_E4M3))) * sc_hi;
        const float rem = bad ? 0.0f : (v - v_hi);
        float amax2 = fabsf(rem);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) amax2 = fmaxf(amax2, __shfl_xor_sync(0xffffffffu, amax2, o));
        const unsigned char sf_lo = dsv41_e8m0_tight(amax2, 448.0f);
        const float sc_lo = __uint_as_float((unsigned int)sf_lo << 23);
        const float inv_lo = (amax2 > 0.0f) ? (1.0f / sc_lo) : 0.0f;
        const unsigned char c_lo = bad ? 0u : (unsigned char)__nv_cvt_float_to_fp8(rem * inv_lo, __NV_SATFINITE, __NV_E4M3);
        const float v_lo = __half2float(__half(__nv_cvt_fp8_to_halfraw(c_lo, __NV_E4M3))) * sc_lo;

        act_q[(size_t)r_hi * K + blk * 32u + lane] = c_hi;
        act_q[(size_t)r_lo * K + blk * 32u + lane] = c_lo;
        if (lane == 0u) {
            act_sf[(size_t)r_hi * n_blk + blk] = sf_hi;
            act_sf[(size_t)r_lo * n_blk + blk] = sf_lo;
        }
        if (bad) {
            dx2 = (double)INFINITY;
        } else {
            const double xq = (double)v_hi + (double)v_lo;
            const double dx = (double)v - xq;
            xq2 += xq * xq;
            dx2 += dx * dx;
        }
    }
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) {
        xq2 += __shfl_xor_sync(0xffffffffu, xq2, o);
        dx2 += __shfl_xor_sync(0xffffffffu, dx2, o);
    }
    if (lane == 0u) { s_xq[warp] = xq2; s_dx[warp] = dx2; }
    __syncthreads();
    if (tid == 0u) {
        double txq = 0.0, tdx = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { txq += s_xq[w]; tdx += s_dx[w]; }
        const double widened = 1.0 + 1.0 / 1024.0;
        if (!isfinite(txq) || !isfinite(tdx)) {
            row_norms[r] = make_float2(INFINITY, INFINITY);
        } else {
            row_norms[r] = make_float2(
                nextafterf((float)(sqrt(txq) * widened), INFINITY),
                nextafterf((float)(sqrt(tdx) * widened), INFINITY));
        }
        const int neg_inf = dsv41_fp6_f2ord(-INFINITY);
        for (unsigned int i = 0u; i < part_count; ++i) {
            low_ord[(size_t)(part_first + i) * rows + r] = neg_inf;
            count[(size_t)i * count_stride + r] = 0u;
        }
    }
}

// Fast 1-chunk MXFP6 E2M3 HeadPick screen (`1 <= M <= 8`): computes `x_hi . W`
// AND `x_lo . W` simultaneously in ONE m16n8k32 MMA tile, writes `coarse[r, v]`,
// and fuses `head_low` reduction (`atomicMax` into `low_ord[r]`).
// Grid: (N / 16, 1, 1), Block: 128 (4 contiguous-K warps, 4 blocks/SM -> ~520 us).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_head_fp6_screen(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_lo,
    const unsigned char* __restrict__ w_hi,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    atlas_pdl_enter();
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const size_t tile_base = (size_t)n16 * n_kp;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    const unsigned int sf_r = g + 8u * (lane & 1u);
    const bool has_r = g < M;
    const bool has_sf = (g < M);
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        const size_t tn0 = tile_base + p0;
        uint4 wlo_c = dsv41_fp6_ld_v4(w_lo + tn0 * 512ull + lane * 16u);
        uint2 whi_c = dsv41_fp6_ld_v2(w_hi + tn0 * 256ull + lane * 8u);
        unsigned int sfb_c = dsv41_fp6_ld_u32(w_sf + tn0 * 32ull + g * 4u);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wlo_n;
            uint2 whi_n;
            unsigned int sfb_n = 0u;
            if (kp + 1u < p1) {
                const size_t tnn = tile_base + kp + 1u;
                wlo_n = dsv41_fp6_ld_v4(w_lo + tnn * 512ull + lane * 16u);
                whi_n = dsv41_fp6_ld_v2(w_hi + tnn * 256ull + lane * 8u);
                sfb_n = dsv41_fp6_ld_u32(w_sf + tnn * 32ull + g * 4u);
            }
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
            if (has_r) {
                const unsigned char* p_hi = act_q + (size_t)g * K + (kp << 6);
                const unsigned char* p_lo = act_q + (size_t)(g + 8u) * K + (kp << 6);
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 48u + 4u * t));
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 48u + 4u * t));
            }
            const unsigned int sfa = has_sf
                ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(act_sf + (size_t)sf_r * sb_k + 2u * kp))
                : 0u;
            dsv41_mma_fp6_e2m3(acc0, a0, (wlo_c.x & 0x0F0F0F0Fu) | ((whi_c.x & 0x03030303u) << 4),
                               ((wlo_c.x & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0x0C0C0C0Cu) << 2), sfa, 0, sfb_c, 0);
            dsv41_mma_fp6_e2m3(acc1, a0, (wlo_c.y & 0x0F0F0F0Fu) | (whi_c.x & 0x30303030u),
                               ((wlo_c.y & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0xC0C0C0C0u) >> 2), sfa, 0, sfb_c, 1);
            dsv41_mma_fp6_e2m3(acc0, a1, (wlo_c.z & 0x0F0F0F0Fu) | ((whi_c.y & 0x03030303u) << 4),
                               ((wlo_c.z & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0x0C0C0C0Cu) << 2), sfa, 1, sfb_c, 2);
            dsv41_mma_fp6_e2m3(acc1, a1, (wlo_c.w & 0x0F0F0F0Fu) | (whi_c.y & 0x30303030u),
                               ((wlo_c.w & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0xC0C0C0C0u) >> 2), sfa, 1, sfb_c, 3);
            wlo_c = wlo_n;
            whi_c = whi_n;
            sfb_c = sfb_n;
        }
    }
    __shared__ float sm[4][8][16];
    if (has_r) {
        sm[warp][g][2u * t] = acc0[0] + acc0[2];
        sm[warp][g][2u * t + 1u] = acc0[1] + acc0[3];
        sm[warp][g][8u + 2u * t] = acc1[0] + acc1[2];
        sm[warp][g][8u + 2u * t + 1u] = acc1[1] + acc1[3];
    }
    __syncthreads();
    // 16 lanes per row reduce across the 16 vocab columns of this tile -> 1 atomicMax/row/CTA!
    // Participate by full warps (2 rows per warp) so `__shfl_xor_sync` stays 100% converged on odd M.
    if (warp < ((M + 1u) >> 1)) {
        const unsigned int r = tid >> 4, c = tid & 15u;
        float lb = -INFINITY;
        if (r < M) {
            const unsigned int v = (n16 << 4) + c;
            const float cv = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
            coarse[(size_t)r * N + v] = cv;
            const float2 b = __ldg(bounds + v);
            const float2 rn = __ldg(row_norms + r);
            const float eb = rn.x * b.x + rn.y * b.y;
            lb = (isfinite(cv) && isfinite(eb)) ? (cv - eb) : -INFINITY;
        }
        #pragma unroll
        for (unsigned int o = 8u; o > 0u; o >>= 1) lb = fmaxf(lb, __shfl_xor_sync(0xffffffffu, lb, o));
        if (r < M && c == 0u && lb > -INFINITY) {
            const int ord = dsv41_fp6_f2ord(lb);
            if (ord > low_ord[r]) atomicMax(&low_ord[r], ord);
        }
    }
}

// Wide MXFP6 E2M3 HeadPick screen (`1 <= M <= MAX_CH * 8`, up to MAX_CH chunks of 8 rows
// in ONE weight pass: MAX_CH=4 for M<=32, MAX_CH=8 for M=33..64, cutting 131 MB LM-head
// reads in half at C=8!).
// Grid: (N / 16, 1, 1), Block: 128.
template <unsigned int MAX_CH>
static __device__ __forceinline__ void dsv41_head_fp6_screen_wide_impl(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_lo,
    const unsigned char* __restrict__ w_hi,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    atlas_pdl_enter();
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned int n_ch = (M + 7u) >> 3;
    const size_t tile_base = (size_t)n16 * n_kp;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    float acc0[MAX_CH][4], acc1[MAX_CH][4];
    #pragma unroll
    for (unsigned int ch = 0u; ch < MAX_CH; ++ch) {
        acc0[ch][0] = acc0[ch][1] = acc0[ch][2] = acc0[ch][3] = 0.0f;
        acc1[ch][0] = acc1[ch][1] = acc1[ch][2] = acc1[ch][3] = 0.0f;
    }
    if (p0 < p1) {
        const size_t tn0 = tile_base + p0;
        uint4 wlo_c = dsv41_fp6_ld_v4(w_lo + tn0 * 512ull + lane * 16u);
        uint2 whi_c = dsv41_fp6_ld_v2(w_hi + tn0 * 256ull + lane * 8u);
        unsigned int sfb_c = dsv41_fp6_ld_u32(w_sf + tn0 * 32ull + g * 4u);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wlo_n;
            uint2 whi_n;
            unsigned int sfb_n = 0u;
            if (kp + 1u < p1) {
                const size_t tnn = tile_base + kp + 1u;
                wlo_n = dsv41_fp6_ld_v4(w_lo + tnn * 512ull + lane * 16u);
                whi_n = dsv41_fp6_ld_v2(w_hi + tnn * 256ull + lane * 8u);
                sfb_n = dsv41_fp6_ld_u32(w_sf + tnn * 32ull + g * 4u);
            }
            const unsigned int b00 = (wlo_c.x & 0x0F0F0F0Fu) | ((whi_c.x & 0x03030303u) << 4);
            const unsigned int b01 = ((wlo_c.x & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0x0C0C0C0Cu) << 2);
            const unsigned int b10 = (wlo_c.y & 0x0F0F0F0Fu) | (whi_c.x & 0x30303030u);
            const unsigned int b11 = ((wlo_c.y & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0xC0C0C0C0u) >> 2);
            const unsigned int b20 = (wlo_c.z & 0x0F0F0F0Fu) | ((whi_c.y & 0x03030303u) << 4);
            const unsigned int b21 = ((wlo_c.z & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0x0C0C0C0Cu) << 2);
            const unsigned int b30 = (wlo_c.w & 0x0F0F0F0Fu) | (whi_c.y & 0x30303030u);
            const unsigned int b31 = ((wlo_c.w & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0xC0C0C0C0u) >> 2);
            #pragma unroll
            for (unsigned int ch = 0u; ch < MAX_CH; ++ch) {
                if (ch >= n_ch) break;
                const unsigned int r_base = ch * 8u;
                const bool has_r = (r_base + g) < M;
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                if (has_r) {
                    const unsigned char* p_hi = act_q + (size_t)(ch * 16u + g) * K + (kp << 6);
                    const unsigned char* p_lo = act_q + (size_t)(ch * 16u + 8u + g) * K + (kp << 6);
                    a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 4u * t));
                    a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 16u + 4u * t));
                    a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 32u + 4u * t));
                    a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 48u + 4u * t));
                    a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 4u * t));
                    a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 16u + 4u * t));
                    a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 32u + 4u * t));
                    a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 48u + 4u * t));
                }
                const unsigned int sf_r = ch * 16u + g + 8u * (lane & 1u);
                const unsigned int sfa = has_r
                    ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(act_sf + (size_t)sf_r * sb_k + 2u * kp))
                    : 0u;
                dsv41_mma_fp6_e2m3(acc0[ch], a0, b00, b01, sfa, 0, sfb_c, 0);
                dsv41_mma_fp6_e2m3(acc1[ch], a0, b10, b11, sfa, 0, sfb_c, 1);
                dsv41_mma_fp6_e2m3(acc0[ch], a1, b20, b21, sfa, 1, sfb_c, 2);
                dsv41_mma_fp6_e2m3(acc1[ch], a1, b30, b31, sfa, 1, sfb_c, 3);
            }
            wlo_c = wlo_n;
            whi_c = whi_n;
            sfb_c = sfb_n;
        }
    }
    __shared__ float sm[4][8][16];
    #pragma unroll
    for (unsigned int ch = 0u; ch < MAX_CH; ++ch) {
        if (ch >= n_ch) break;
        const unsigned int r_base = ch * 8u;
        const unsigned int sub = (M - r_base < 8u) ? (M - r_base) : 8u;
        if (g < sub) {
            sm[warp][g][2u * t] = acc0[ch][0] + acc0[ch][2];
            sm[warp][g][2u * t + 1u] = acc0[ch][1] + acc0[ch][3];
            sm[warp][g][8u + 2u * t] = acc1[ch][0] + acc1[ch][2];
            sm[warp][g][8u + 2u * t + 1u] = acc1[ch][1] + acc1[ch][3];
        }
        __syncthreads();
        if (warp < ((sub + 1u) >> 1)) {
            const unsigned int lr = tid >> 4, c = tid & 15u;
            const unsigned int r = r_base + lr;
            float lb = -INFINITY;
            if (lr < sub) {
                const unsigned int v = (n16 << 4) + c;
                const float cv = (sm[0][lr][c] + sm[1][lr][c]) + (sm[2][lr][c] + sm[3][lr][c]);
                coarse[(size_t)r * N + v] = cv;
                const float2 b = __ldg(bounds + v);
                const float2 rn = __ldg(row_norms + r);
                const float eb = rn.x * b.x + rn.y * b.y;
                lb = (isfinite(cv) && isfinite(eb)) ? (cv - eb) : -INFINITY;
            }
            #pragma unroll
            for (unsigned int o = 8u; o > 0u; o >>= 1) lb = fmaxf(lb, __shfl_xor_sync(0xffffffffu, lb, o));
            if (lr < sub && c == 0u && lb > -INFINITY) {
                const int ord = dsv41_fp6_f2ord(lb);
                if (ord > low_ord[r]) atomicMax(&low_ord[r], ord);
            }
        }
        if (ch + 1u < n_ch) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128) dsv41_head_fp6_screen_wide(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_lo,
    const unsigned char* __restrict__ w_hi,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    dsv41_head_fp6_screen_wide_impl<4u>(
        act_q, act_sf, w_lo, w_hi, w_sf, bounds, row_norms, coarse, low_ord, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128, 2) dsv41_head_fp6_screen_wide64(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_lo,
    const unsigned char* __restrict__ w_hi,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    dsv41_head_fp6_screen_wide_impl<8u>(
        act_q, act_sf, w_lo, w_hi, w_sf, bounds, row_norms, coarse, low_ord, M, N, K);
}

// 100% mathematically lossless keep filter for MXFP6 HeadPick.
// Grid: (rows, 1, 1), Block: 1024.
extern "C" __global__ void __launch_bounds__(DSV41_HEAD_THREADS) dsv41_head_fp6_keep(
    const float* __restrict__ coarse,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    const int* __restrict__ low_ord,
    unsigned int* __restrict__ list,
    unsigned int* __restrict__ count,
    unsigned int n,
    unsigned int parts,
    unsigned int low_rows) {
    atlas_pdl_enter();
    const unsigned int row = blockIdx.x;
    float reached = -INFINITY;
    for (unsigned int p = 0u; p < parts; ++p) {
        reached = fmaxf(reached, dsv41_fp6_ord2f(low_ord[(size_t)p * low_rows + row]));
    }
    reached = dsv41_bf16(reached);
    const float2 rn = row_norms[row];
    const float* c = coarse + (size_t)row * n;
    for (unsigned int v = threadIdx.x; v < n; v += DSV41_HEAD_THREADS) {
        const float2 b = bounds[v];
        const float cv = c[v];
        const float eb = rn.x * b.x + rn.y * b.y;
        const bool keep = !isfinite(cv) || !isfinite(eb) || dsv41_bf16(cv + eb) >= reached;
        if (keep) list[(size_t)row * n + atomicAdd(count + row, 1u)] = v;
    }
}

// Shared MXFP6 E2M3 GEMV (`1 <= M <= 16`, 0 stack frame, ~56 regs, 4 blocks/SM)
// for single-seq & C=2 DSpark draft LM head. Grid: (N / 16, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp6_gemv_mx(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_lo,
    const unsigned char* __restrict__ w_hi,
    const unsigned char* __restrict__ w_sf,
    float* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride) {
    atlas_pdl_enter();
    __shared__ float sm[4][16][16];
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const size_t tile_base = (size_t)n16 * n_kp;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    const bool hi_m = M > 8u;
    const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int kp = p0; kp < p1; ++kp) {
        const size_t tn = tile_base + kp;
        const uint4 wlo_c = dsv41_fp6_ld_v4(w_lo + tn * 512ull + lane * 16u);
        const uint2 whi_c = dsv41_fp6_ld_v2(w_hi + tn * 256ull + lane * 8u);
        const unsigned int sfb_c = dsv41_fp6_ld_u32(w_sf + tn * 32ull + g * 4u);
        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        if (g < M) {
            const unsigned char* p0_a = act_q + (size_t)g * K + (kp << 6);
            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 4u * t));
            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 16u + 4u * t));
            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 32u + 4u * t));
            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 48u + 4u * t));
        }
        if (hi_m && g + 8u < M) {
            const unsigned char* p1_a = act_q + (size_t)(g + 8u) * K + (kp << 6);
            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 4u * t));
            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 16u + 4u * t));
            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 32u + 4u * t));
            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 48u + 4u * t));
        }
        const unsigned int sfa = (sf_row < M)
            ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(
                  act_sf + (size_t)sf_row * sb_k + 2u * kp))
            : 0u;
        dsv41_mma_fp6_e2m3(acc0, a0, (wlo_c.x & 0x0F0F0F0Fu) | ((whi_c.x & 0x03030303u) << 4),
                           ((wlo_c.x & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0x0C0C0C0Cu) << 2), sfa, 0, sfb_c, 0);
        dsv41_mma_fp6_e2m3(acc1, a0, (wlo_c.y & 0x0F0F0F0Fu) | (whi_c.x & 0x30303030u),
                           ((wlo_c.y & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0xC0C0C0C0u) >> 2), sfa, 0, sfb_c, 1);
        dsv41_mma_fp6_e2m3(acc0, a1, (wlo_c.z & 0x0F0F0F0Fu) | ((whi_c.y & 0x03030303u) << 4),
                           ((wlo_c.z & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0x0C0C0C0Cu) << 2), sfa, 1, sfb_c, 2);
        dsv41_mma_fp6_e2m3(acc1, a1, (wlo_c.w & 0x0F0F0F0Fu) | (whi_c.y & 0x30303030u),
                           ((wlo_c.w & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0xC0C0C0C0u) >> 2), sfa, 1, sfb_c, 3);
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc0[0];          sm[warp][g][2u * t + 1u] = acc0[1];
        sm[warp][g][8u + 2u * t] = acc1[0];     sm[warp][g][9u + 2u * t] = acc1[1];
    }
    if (hi_m && g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc0[2];     sm[warp][g + 8u][2u * t + 1u] = acc0[3];
        sm[warp][g + 8u][8u + 2u * t] = acc1[2]; sm[warp][g + 8u][9u + 2u * t] = acc1[3];
    }
    __syncthreads();
    for (unsigned int idx = tid; idx < M * 16u; idx += 128u) {
        const unsigned int r = idx >> 4, c = idx & 15u;
        out[(size_t)r * out_stride + (n16 << 4) + c] =
            ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
    }
}

// Wide shared MXFP6 E2M3 GEMM (`17 <= M <= 80`, unrolled mt -> 0 stack frame)
// for batched C=4..C=16 DSpark draft LM head. Grid: (N / 16, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp6_gemm_mx_wide(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_lo,
    const unsigned char* __restrict__ w_hi,
    const unsigned char* __restrict__ w_sf,
    float* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride) {
    atlas_pdl_enter();
    __shared__ float sm[4][16][16];
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned int n_mt = (M + 15u) >> 4;
    const size_t tile_base = (size_t)n16 * n_kp;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    float acc0[5][4], acc1[5][4];
    #pragma unroll
    for (int mt = 0; mt < 5; ++mt) {
        acc0[mt][0] = acc0[mt][1] = acc0[mt][2] = acc0[mt][3] = 0.0f;
        acc1[mt][0] = acc1[mt][1] = acc1[mt][2] = acc1[mt][3] = 0.0f;
    }
    for (unsigned int kp = p0; kp < p1; ++kp) {
        const size_t tn = tile_base + kp;
        const uint4 wlo_c = dsv41_fp6_ld_v4(w_lo + tn * 512ull + lane * 16u);
        const uint2 whi_c = dsv41_fp6_ld_v2(w_hi + tn * 256ull + lane * 8u);
        const unsigned int sfb_c = dsv41_fp6_ld_u32(w_sf + tn * 32ull + g * 4u);
        const unsigned int b00 = (wlo_c.x & 0x0F0F0F0Fu) | ((whi_c.x & 0x03030303u) << 4);
        const unsigned int b01 = ((wlo_c.x & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0x0C0C0C0Cu) << 2);
        const unsigned int b10 = (wlo_c.y & 0x0F0F0F0Fu) | (whi_c.x & 0x30303030u);
        const unsigned int b11 = ((wlo_c.y & 0xF0F0F0F0u) >> 4) | ((whi_c.x & 0xC0C0C0C0u) >> 2);
        const unsigned int b20 = (wlo_c.z & 0x0F0F0F0Fu) | ((whi_c.y & 0x03030303u) << 4);
        const unsigned int b21 = ((wlo_c.z & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0x0C0C0C0Cu) << 2);
        const unsigned int b30 = (wlo_c.w & 0x0F0F0F0Fu) | (whi_c.y & 0x30303030u);
        const unsigned int b31 = ((wlo_c.w & 0xF0F0F0F0u) >> 4) | ((whi_c.y & 0xC0C0C0C0u) >> 2);
        #pragma unroll
        for (unsigned int mt = 0u; mt < 5u; ++mt) {
            if (mt >= n_mt) break;
            const unsigned int r0 = mt << 4;
            const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
            const bool hi_m = sub > 8u;
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
            if (g < sub) {
                const unsigned char* p0_a = act_q + (size_t)(r0 + g) * K + (kp << 6);
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 48u + 4u * t));
            }
            if (hi_m && g + 8u < sub) {
                const unsigned char* p1_a = act_q + (size_t)(r0 + g + 8u) * K + (kp << 6);
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 48u + 4u * t));
            }
            const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
            const unsigned int sfa = (sf_row < sub)
                ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(
                      act_sf + (size_t)(r0 + sf_row) * sb_k + 2u * kp))
                : 0u;
            dsv41_mma_fp6_e2m3(acc0[mt], a0, b00, b01, sfa, 0, sfb_c, 0);
            dsv41_mma_fp6_e2m3(acc1[mt], a0, b10, b11, sfa, 0, sfb_c, 1);
            dsv41_mma_fp6_e2m3(acc0[mt], a1, b20, b21, sfa, 1, sfb_c, 2);
            dsv41_mma_fp6_e2m3(acc1[mt], a1, b30, b31, sfa, 1, sfb_c, 3);
        }
    }
    #pragma unroll
    for (unsigned int mt = 0u; mt < 5u; ++mt) {
        if (mt >= n_mt) break;
        const unsigned int r0 = mt << 4;
        const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
        if (g < sub) {
            sm[warp][g][2u * t] = acc0[mt][0];          sm[warp][g][2u * t + 1u] = acc0[mt][1];
            sm[warp][g][8u + 2u * t] = acc1[mt][0];     sm[warp][g][9u + 2u * t] = acc1[mt][1];
        }
        if (g + 8u < sub) {
            sm[warp][g + 8u][2u * t] = acc0[mt][2];     sm[warp][g + 8u][2u * t + 1u] = acc0[mt][3];
            sm[warp][g + 8u][8u + 2u * t] = acc1[mt][2]; sm[warp][g + 8u][9u + 2u * t] = acc1[mt][3];
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < sub * 16u; idx += 128u) {
            const unsigned int r = idx >> 4, c = idx & 15u;
            out[(size_t)(r0 + r) * out_stride + (n16 << 4) + c] =
                ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
        }
        if (mt + 1u < n_mt) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 0-ULP Certified 4-bit (MXFP4 E2M1) LM Head Screening for HeadPick
// (two-stage / certified 4-bit LM head technique credited to knapcio/ds41-fast):
//   - Reuses the exact same 110 MB (TP=3) / 83 MB (TP=4) L3 MXFP4 head buffer
//     already built for DSpark (`-33%` DRAM traffic vs 166/124 MB MXFP6),
//     paired with exact widened FP64->FP32 Cauchy-Schwarz bounds `(bw, bdx)`
//     so every BF16 argmax pick is 100% 0-ULP identical to the full BF16 head.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void dsv41_mma_fp4_e2m1(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned short a_byte, unsigned int sfb, unsigned short b_byte) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1"
        ".f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},"
        "{%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(a_byte),
          "h"((unsigned short)0), "r"(sfb), "h"(b_byte), "h"((unsigned short)0));
}

static __device__ __forceinline__ unsigned int dsv41_e2m1_encode(float v) {
    const unsigned int sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    unsigned int mag;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f)  mag = 4u;
    else if (a < 3.5f)  mag = 5u;
    else if (a < 5.0f)  mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

static __device__ __forceinline__ float dsv41_e2m1_decode(unsigned int code) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float val = LUT[code & 7u];
    return (code & 8u) ? -val : val;
}

// Quantize BF16 [N, K] into L3 MXFP4 tiles (`dst_data`: 512 B/tile, `dst_sf`: 32 B/tile,
// matching `dsv41_fp4_gemv_mx` & `dsv41_head_fp4_screen*`) and accumulate FP64 per-row
// `(rr, ww, qq)` stats in `acc_stats` for `dsv41_fp6_finalize_bounds`.
// Grid: (N / 16, K / 64, 1), Block: (32, 1, 1).
extern "C" __global__ void dsv41_quantize_fp4_l3_bounds(
    const __nv_bfloat16* __restrict__ src,
    unsigned char* __restrict__ dst_data,
    unsigned char* __restrict__ dst_sf,
    double* __restrict__ acc_stats,
    unsigned int N,
    unsigned int K) {
    const unsigned int n16 = blockIdx.x, kp = blockIdx.y;
    const unsigned int n_kp = K >> 6;
    if (n16 >= (N >> 4) || kp >= n_kp) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int row0 = (n16 << 4) + g;
    const unsigned int row1 = row0 + 8u;
    const unsigned int k0 = kp << 6;

    auto quant_row32 = [&](unsigned int row, unsigned int k_base, unsigned int& sf_out,
                           double& rr_s, double& ww_s, double& qq_s) -> unsigned int {
        const __nv_bfloat16* rp = src + (size_t)row * K + k_base;
        float lo[4], hi[4];
        float amax = 0.0f;
        bool bad = false;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo[j] = __bfloat162float(rp[4u * t + j]);
            hi[j] = __bfloat162float(rp[16u + 4u * t + j]);
            if (!isfinite(lo[j]) || !isfinite(hi[j])) bad = true;
            amax = fmaxf(amax, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        bad = __shfl_xor_sync(0xffffffffu, (int)bad, 1) || bad;
        bad = __shfl_xor_sync(0xffffffffu, (int)bad, 2) || bad;
        const unsigned char sf_b = bad ? 127u : dsv41_e8m0_tight(amax, 6.0f);
        sf_out = (unsigned int)sf_b;
        const float scale = __uint_as_float((unsigned int)sf_b << 23);
        const float inv = (amax > 0.0f && !bad) ? (1.0f / scale) : 0.0f;
        unsigned int packed = 0u;
        double rr = bad ? (double)INFINITY : 0.0, ww = 0.0, qq = 0.0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int n_lo = bad ? 0u : dsv41_e2m1_encode(lo[j] * inv);
            const unsigned int n_hi = bad ? 0u : dsv41_e2m1_encode(hi[j] * inv);
            packed |= (n_lo | (n_hi << 4)) << (8 * j);
            if (!bad) {
                const double w0 = (double)lo[j], q0 = (double)dsv41_e2m1_decode(n_lo) * (double)scale;
                const double w1 = (double)hi[j], q1 = (double)dsv41_e2m1_decode(n_hi) * (double)scale;
                rr += (w0 - q0) * (w0 - q0) + (w1 - q1) * (w1 - q1);
                ww += w0 * w0 + w1 * w1;
                qq += q0 * q0 + q1 * q1;
            }
        }
        rr_s += rr; ww_s += ww; qq_s += qq;
        return packed;
    };

    unsigned int s0, s1, s2, s3;
    double rr0 = 0.0, ww0 = 0.0, qq0 = 0.0;
    double rr1 = 0.0, ww1 = 0.0, qq1 = 0.0;
    uint4 out;
    out.x = quant_row32(row0, k0, s0, rr0, ww0, qq0);
    out.y = quant_row32(row1, k0, s1, rr1, ww1, qq1);
    out.z = quant_row32(row0, k0 + 32u, s2, rr0, ww0, qq0);
    out.w = quant_row32(row1, k0 + 32u, s3, rr1, ww1, qq1);
    const size_t tile = (size_t)n16 * n_kp + kp;
    *reinterpret_cast<uint4*>(dst_data + tile * 512ull + lane * 16u) = out;
    if (t == 0u) {
        *reinterpret_cast<unsigned int*>(dst_sf + tile * 32ull + g * 4u) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (acc_stats != nullptr) {
        rr0 += __shfl_xor_sync(0xffffffffu, rr0, 1); rr0 += __shfl_xor_sync(0xffffffffu, rr0, 2);
        ww0 += __shfl_xor_sync(0xffffffffu, ww0, 1); ww0 += __shfl_xor_sync(0xffffffffu, ww0, 2);
        qq0 += __shfl_xor_sync(0xffffffffu, qq0, 1); qq0 += __shfl_xor_sync(0xffffffffu, qq0, 2);
        rr1 += __shfl_xor_sync(0xffffffffu, rr1, 1); rr1 += __shfl_xor_sync(0xffffffffu, rr1, 2);
        ww1 += __shfl_xor_sync(0xffffffffu, ww1, 1); ww1 += __shfl_xor_sync(0xffffffffu, ww1, 2);
        qq1 += __shfl_xor_sync(0xffffffffu, qq1, 1); qq1 += __shfl_xor_sync(0xffffffffu, qq1, 2);
        if (t == 0u) {
            atomicAdd(acc_stats + (size_t)row0 * 3u + 0u, rr0);
            atomicAdd(acc_stats + (size_t)row0 * 3u + 1u, ww0);
            atomicAdd(acc_stats + (size_t)row0 * 3u + 2u, qq0);
            atomicAdd(acc_stats + (size_t)row1 * 3u + 0u, rr1);
            atomicAdd(acc_stats + (size_t)row1 * 3u + 1u, ww1);
            atomicAdd(acc_stats + (size_t)row1 * 3u + 2u, qq1);
        }
    }
}

// Fast 1-chunk MXFP4 E2M1 HeadPick screen (`1 <= M <= 8`): reads 33% fewer bytes
// than FP6 (`110 MB` TP=3 / `83 MB` TP=4), computes `(x_hi + x_lo) . W_fp4`,
// writes `coarse[r, v]`, and fuses `low_ord` reduction.
// Grid: (N / 16, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_head_fp4_screen(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_data,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    atlas_pdl_enter();
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const size_t tile_base = (size_t)n16 * n_kp;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    const unsigned int sf_r = g + 8u * (lane & 1u);
    const bool has_r = g < M;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        const size_t tn0 = tile_base + p0;
        uint4 w_c = dsv41_fp6_ld_v4(w_data + tn0 * 512ull + lane * 16u);
        unsigned int sfb_c = dsv41_fp6_ld_u32(w_sf + tn0 * 32ull + g * 4u);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 w_n;
            unsigned int sfb_n = 0u;
            if (kp + 1u < p1) {
                const size_t tnn = tile_base + kp + 1u;
                w_n = dsv41_fp6_ld_v4(w_data + tnn * 512ull + lane * 16u);
                sfb_n = dsv41_fp6_ld_u32(w_sf + tnn * 32ull + g * 4u);
            }
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
            if (has_r) {
                const unsigned char* p_hi = act_q + (size_t)g * K + (kp << 6);
                const unsigned char* p_lo = act_q + (size_t)(g + 8u) * K + (kp << 6);
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 48u + 4u * t));
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 48u + 4u * t));
            }
            const unsigned int sfa = has_r
                ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(act_sf + (size_t)sf_r * sb_k + 2u * kp))
                : 0u;
            dsv41_mma_fp4_e2m1(acc0, a0, (w_c.x & 0x0F0F0F0Fu) << 2, (w_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, sfb_c, 0);
            dsv41_mma_fp4_e2m1(acc1, a0, (w_c.y & 0x0F0F0F0Fu) << 2, (w_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, sfb_c, 1);
            dsv41_mma_fp4_e2m1(acc0, a1, (w_c.z & 0x0F0F0F0Fu) << 2, (w_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, sfb_c, 2);
            dsv41_mma_fp4_e2m1(acc1, a1, (w_c.w & 0x0F0F0F0Fu) << 2, (w_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, sfb_c, 3);
            w_c = w_n;
            sfb_c = sfb_n;
        }
    }
    __shared__ float sm[4][8][16];
    if (has_r) {
        sm[warp][g][2u * t] = acc0[0] + acc0[2];
        sm[warp][g][2u * t + 1u] = acc0[1] + acc0[3];
        sm[warp][g][8u + 2u * t] = acc1[0] + acc1[2];
        sm[warp][g][8u + 2u * t + 1u] = acc1[1] + acc1[3];
    }
    __syncthreads();
    if (warp < ((M + 1u) >> 1)) {
        const unsigned int r = tid >> 4, c = tid & 15u;
        float lb = -INFINITY;
        if (r < M) {
            const unsigned int v = (n16 << 4) + c;
            const float cv = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
            coarse[(size_t)r * N + v] = cv;
            const float2 b = __ldg(bounds + v);
            const float2 rn = __ldg(row_norms + r);
            const float eb = rn.x * b.x + rn.y * b.y;
            lb = (isfinite(cv) && isfinite(eb)) ? (cv - eb) : -INFINITY;
        }
        #pragma unroll
        for (unsigned int o = 8u; o > 0u; o >>= 1) lb = fmaxf(lb, __shfl_xor_sync(0xffffffffu, lb, o));
        if (r < M && c == 0u && lb > -INFINITY) {
            const int ord = dsv41_fp6_f2ord(lb);
            if (ord > low_ord[r]) atomicMax(&low_ord[r], ord);
        }
    }
}

template <unsigned int MAX_CH>
static __device__ __forceinline__ void dsv41_head_fp4_screen_wide_impl(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_data,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    atlas_pdl_enter();
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned int n_ch = (M + 7u) >> 3;
    const size_t tile_base = (size_t)n16 * n_kp;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    float acc0[MAX_CH][4], acc1[MAX_CH][4];
    #pragma unroll
    for (unsigned int ch = 0u; ch < MAX_CH; ++ch) {
        acc0[ch][0] = acc0[ch][1] = acc0[ch][2] = acc0[ch][3] = 0.0f;
        acc1[ch][0] = acc1[ch][1] = acc1[ch][2] = acc1[ch][3] = 0.0f;
    }
    if (p0 < p1) {
        const size_t tn0 = tile_base + p0;
        uint4 w_c = dsv41_fp6_ld_v4(w_data + tn0 * 512ull + lane * 16u);
        unsigned int sfb_c = dsv41_fp6_ld_u32(w_sf + tn0 * 32ull + g * 4u);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 w_n;
            unsigned int sfb_n = 0u;
            if (kp + 1u < p1) {
                const size_t tnn = tile_base + kp + 1u;
                w_n = dsv41_fp6_ld_v4(w_data + tnn * 512ull + lane * 16u);
                sfb_n = dsv41_fp6_ld_u32(w_sf + tnn * 32ull + g * 4u);
            }
            const unsigned int b00 = (w_c.x & 0x0F0F0F0Fu) << 2, b01 = (w_c.x & 0xF0F0F0F0u) >> 2;
            const unsigned int b10 = (w_c.y & 0x0F0F0F0Fu) << 2, b11 = (w_c.y & 0xF0F0F0F0u) >> 2;
            const unsigned int b20 = (w_c.z & 0x0F0F0F0Fu) << 2, b21 = (w_c.z & 0xF0F0F0F0u) >> 2;
            const unsigned int b30 = (w_c.w & 0x0F0F0F0Fu) << 2, b31 = (w_c.w & 0xF0F0F0F0u) >> 2;
            #pragma unroll
            for (unsigned int ch = 0u; ch < MAX_CH; ++ch) {
                if (ch >= n_ch) break;
                const unsigned int r_base = ch * 8u;
                const bool has_r = (r_base + g) < M;
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                if (has_r) {
                    const unsigned char* p_hi = act_q + (size_t)(ch * 16u + g) * K + (kp << 6);
                    const unsigned char* p_lo = act_q + (size_t)(ch * 16u + 8u + g) * K + (kp << 6);
                    a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 4u * t));
                    a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 16u + 4u * t));
                    a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 32u + 4u * t));
                    a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_hi + 48u + 4u * t));
                    a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 4u * t));
                    a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 16u + 4u * t));
                    a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 32u + 4u * t));
                    a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_lo + 48u + 4u * t));
                }
                const unsigned int sf_r = ch * 16u + g + 8u * (lane & 1u);
                const unsigned int sfa = has_r
                    ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(act_sf + (size_t)sf_r * sb_k + 2u * kp))
                    : 0u;
                dsv41_mma_fp4_e2m1(acc0[ch], a0, b00, b01, sfa, 0, sfb_c, 0);
                dsv41_mma_fp4_e2m1(acc1[ch], a0, b10, b11, sfa, 0, sfb_c, 1);
                dsv41_mma_fp4_e2m1(acc0[ch], a1, b20, b21, sfa, 1, sfb_c, 2);
                dsv41_mma_fp4_e2m1(acc1[ch], a1, b30, b31, sfa, 1, sfb_c, 3);
            }
            w_c = w_n;
            sfb_c = sfb_n;
        }
    }
    __shared__ float sm[4][8][16];
    #pragma unroll
    for (unsigned int ch = 0u; ch < MAX_CH; ++ch) {
        if (ch >= n_ch) break;
        const unsigned int r_base = ch * 8u;
        const unsigned int sub = (M - r_base < 8u) ? (M - r_base) : 8u;
        if (g < sub) {
            sm[warp][g][2u * t] = acc0[ch][0] + acc0[ch][2];
            sm[warp][g][2u * t + 1u] = acc0[ch][1] + acc0[ch][3];
            sm[warp][g][8u + 2u * t] = acc1[ch][0] + acc1[ch][2];
            sm[warp][g][8u + 2u * t + 1u] = acc1[ch][1] + acc1[ch][3];
        }
        __syncthreads();
        if (warp < ((sub + 1u) >> 1)) {
            const unsigned int lr = tid >> 4, c = tid & 15u;
            const unsigned int r = r_base + lr;
            float lb = -INFINITY;
            if (lr < sub) {
                const unsigned int v = (n16 << 4) + c;
                const float cv = (sm[0][lr][c] + sm[1][lr][c]) + (sm[2][lr][c] + sm[3][lr][c]);
                coarse[(size_t)r * N + v] = cv;
                const float2 b = __ldg(bounds + v);
                const float2 rn = __ldg(row_norms + r);
                const float eb = rn.x * b.x + rn.y * b.y;
                lb = (isfinite(cv) && isfinite(eb)) ? (cv - eb) : -INFINITY;
            }
            #pragma unroll
            for (unsigned int o = 8u; o > 0u; o >>= 1) lb = fmaxf(lb, __shfl_xor_sync(0xffffffffu, lb, o));
            if (lr < sub && c == 0u && lb > -INFINITY) {
                const int ord = dsv41_fp6_f2ord(lb);
                if (ord > low_ord[r]) atomicMax(&low_ord[r], ord);
            }
        }
        if (ch + 1u < n_ch) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128) dsv41_head_fp4_screen_wide(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_data,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    dsv41_head_fp4_screen_wide_impl<4u>(
        act_q, act_sf, w_data, w_sf, bounds, row_norms, coarse, low_ord, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128, 2) dsv41_head_fp4_screen_wide64(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_data,
    const unsigned char* __restrict__ w_sf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ row_norms,
    float* __restrict__ coarse,
    int* __restrict__ low_ord,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
    dsv41_head_fp4_screen_wide_impl<8u>(
        act_q, act_sf, w_data, w_sf, bounds, row_norms, coarse, low_ord, M, N, K);
}
