// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash attention over gathered keys on tensor cores: the
// first and third launches of the shared form of `dsv41_attn.cu`, with
// `dsv41_attn_schedule` between them as there, for a few queries; and the
// three in one launch for a batch (`dsv41_attn_batch_tc`).
//
// The schedule is that file's: keys 64 at a time in the order of the index
// row, a running maximum that rescales what has been summed, weights rounded
// to BF16 where they multiply a key. What changes is the order of two FP32
// sums. A logit's 512 products are added by 32 MMA steps, not one after
// another; and the 64 keys of a step are added to an output value four MMA
// steps of 16 keys at a time, the sum so far rescaled between steps of 64
// as before. Every product is the same one: q, the keys and the weights are
// BF16. So a query's bytes differ from the row-at-a-time form's as the
// reference's own differ between batch shapes, and a prefill runs this
// where a decode step runs that.
//
// A batch's block is one query and 16 heads. A few queries leave most of
// the GPU idle that way, so theirs are spread:
// the logits over the blocks of a grid row, each taking every
// `gridDim.x`-th run of keys, and the output over sixteen blocks of 32
// values (`dsv41_attn_output_tc_few`). No sum is cut, so the bytes are the
// same: a decode step, a verify's rows and a prefill's batch are one
// arithmetic.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "../../common/mxfp8_act_quant.cuh"
#include "dsv41_common.cuh"

#define DSV41_DIM 512
#define DSV41_FP4_KV_BYTES 288u
#define DSV41_SPLIT_BF16_BIT 0x80000000u
#define DSV41_MAX_KEYS 640
#define DSV41_KEYS_PER_STEP 64
#define DSV41_MAX_STEPS (DSV41_MAX_KEYS / DSV41_KEYS_PER_STEP)
#define DSV41_GROUP 16
#define DSV41_RECORD_SHRINK DSV41_MAX_KEYS
#define DSV41_RECORD_DENOMINATOR (DSV41_MAX_KEYS + DSV41_MAX_STEPS)
#define DSV41_RECORD 656

static __device__ __forceinline__ unsigned int dsv41_tc_steps(unsigned int k) {
    return (k + DSV41_KEYS_PER_STEP - 1) / DSV41_KEYS_PER_STEP;
}

// Decode 8 consecutive values (`dim_base` multiple of 8) from a 288B NVFP4 key into 1 uint4 (8 BF16).
static __device__ __forceinline__ uint4 dsv41_fp4_load8(
    const unsigned char* key_fp4, unsigned int dim_base) {
    const unsigned int blk = dim_base >> 4;
    const unsigned char sc_b = __ldg(key_fp4 + 256u + blk);
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_b, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
    const unsigned int pk = __ldg(reinterpret_cast<const unsigned int*>(key_fp4 + (dim_base >> 1)));
    __nv_bfloat162 b2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = __hmul2(
            __nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
        const float2 v = __half22float2(h2);
        b2[i] = __floats2bfloat162_rn(v.x, v.y);
    }
    return *reinterpret_cast<const uint4*>(b2);
}

// Decode 16 consecutive values (`dim_base` multiple of 16) from a 288B NVFP4 key into 2 uint4s.
static __device__ __forceinline__ void dsv41_fp4_load16(
    const unsigned char* key_fp4, unsigned int dim_base, uint4& out0, uint4& out1) {
    const unsigned int blk = dim_base >> 4;
    const unsigned char sc_b = __ldg(key_fp4 + 256u + blk);
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_b, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(key_fp4 + (dim_base >> 1)));
    const unsigned int words[2] = {raw.x, raw.y};
    uint4 out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const unsigned int pk = words[w];
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __hmul2(
                __nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
            const float2 v = __half22float2(h2);
            b2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
        out[w] = *reinterpret_cast<const uint4*>(b2);
    }
    out0 = out[0];
    out1 = out[1];
}

static __device__ __forceinline__ uint4 dsv41_attn_ld_ca(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Load 16 BF16 key values at `at` (multiple of 16) from BF16 `keys_a` (`!is_b`),
// BF16 `keys_b` (`is_b && !b_is_fp4`, draft stages), or 288B NVFP4 `keys_b` (`is_b && b_is_fp4`).
static __device__ __forceinline__ void dsv41_tc_load16(
    const __nv_bfloat16* keys_a, const unsigned char* keys_b,
    int id, bool is_b, bool b_is_fp4, unsigned int at, uint4& w0, uint4& w1) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    if (id < 0) {
        w0 = zero;
        w1 = zero;
    } else if (!is_b) {
        const uint4* kp = (const uint4*)(keys_a + (size_t)id * DSV41_DIM + at);
        w0 = dsv41_attn_ld_ca(kp);
        w1 = dsv41_attn_ld_ca(kp + 1);
    } else if (!b_is_fp4) {
        const uint4* kp =
            (const uint4*)(reinterpret_cast<const __nv_bfloat16*>(keys_b) + (size_t)id * DSV41_DIM + at);
        w0 = dsv41_attn_ld_ca(kp);
        w1 = dsv41_attn_ld_ca(kp + 1);
    } else {
        dsv41_fp4_load16(keys_b + (size_t)id * DSV41_FP4_KV_BYTES, at, w0, w1);
    }
}

// Load 8 BF16 key values at `dim_off` (multiple of 8) from BF16 `keys_a` (`!is_b`),
// BF16 `keys_b` (`is_b && !b_is_fp4`), or 288B NVFP4 `keys_b` (`is_b && b_is_fp4`).
static __device__ __forceinline__ uint4 dsv41_tc_load8(
    const __nv_bfloat16* keys_a, const unsigned char* keys_b,
    int id, bool is_b, bool b_is_fp4, unsigned int dim_off) {
    if (id < 0) return make_uint4(0u, 0u, 0u, 0u);
    if (!is_b) return dsv41_attn_ld_ca(keys_a + (size_t)id * DSV41_DIM + dim_off);
    if (!b_is_fp4) {
        return dsv41_attn_ld_ca(
            reinterpret_cast<const __nv_bfloat16*>(keys_b) + (size_t)id * DSV41_DIM + dim_off);
    }
    return dsv41_fp4_load8(keys_b + (size_t)id * DSV41_FP4_KV_BYTES, dim_off);
}

// One m16n8k16 BF16 MMA step into `acc` (FP32).
static __device__ __forceinline__ void dsv41_tc_mma(
    float (&acc)[4], const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// records [m, h, DSV41_RECORD] FP32: a logit a key. With rope > 0, q is
// turned to positions [m] (u32) by freqs [rope / 2] first, as
// `dsv41_attn_logits` turns it. q [m, h, 512] BF16; h a multiple of 16.
//
// The block stages its 16 heads of q in shared memory, turned. A warp takes
// 16 keys at a time, a lane loading 16 consecutive values of two of them,
// and multiplies them with the heads eight at a time: keys by heads is the
// MMA's 16 by 8, and the 16 values go to the same k-slots of both operands
// (`dsv41_tc.cu`).
extern "C" __global__ void __launch_bounds__(256) dsv41_attn_logits_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ keys_a,
    const unsigned char* __restrict__ keys_b,
    const int* __restrict__ idx,
    float* __restrict__ records,
    unsigned int h,
    unsigned int k,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int groups = (h + DSV41_GROUP - 1u) / DSV41_GROUP;
    const unsigned int query = blockIdx.y / groups, first = (blockIdx.y % groups) * DSV41_GROUP;
    const unsigned int valid = min((unsigned int)DSV41_GROUP, h - first);
    const unsigned int t = threadIdx.x;
    __shared__ uint4 qs[DSV41_GROUP * DSV41_DIM / 8];

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned int valid_vecs = valid * (DSV41_DIM / 8u);
    const uint4* qv = (const uint4*)(q + ((size_t)query * h + first) * DSV41_DIM);
    for (unsigned int i = t; i < DSV41_GROUP * DSV41_DIM / 8; i += 256)
        qs[i] = i < valid_vecs ? qv[i] : zero;
    __syncthreads();
    // A thread per rotary pair of a head, as many of them as it takes.
    __nv_bfloat16* qb = (__nv_bfloat16*)qs;
    const unsigned int pairs = rope / 2, turned = DSV41_DIM - rope;
    for (unsigned int i = t; i < valid * pairs; i += 256) {
        __nv_bfloat16* pair = qb + (size_t)(i / pairs) * DSV41_DIM + turned + 2 * (i % pairs);
        float re, im;
        dsv41_rotate_pair(__bfloat162float(pair[0]), __bfloat162float(pair[1]),
                          (float)positions[query] * freqs[i % pairs], false, re, im);
        pair[0] = __float2bfloat16(re);
        pair[1] = __float2bfloat16(im);
    }
    __syncthreads();

    const unsigned int warp = t / 32, lane = t % 32;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const int* ids = idx + (size_t)query * k;
    const unsigned int key_groups = dsv41_tc_steps(k) * (DSV41_KEYS_PER_STEP / 16);
    float* record = records + ((size_t)query * h + first) * DSV41_RECORD;
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    for (unsigned int group = warp + 8u * blockIdx.x; group < key_groups; group += 8u * gridDim.x) {
        const unsigned int j[2] = {group * 16u + g, group * 16u + g + 8u};
        const int id[2] = {j[0] < k ? ids[j[0]] : -1, j[1] < k ? ids[j[1]] : -1};
        const bool is_b[2] = {j[0] >= real_split, j[1] >= real_split};
        // Two sets of eight heads.
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll 2
        for (unsigned int chunk = 0; chunk < DSV41_DIM / 64; ++chunk) {
            const unsigned int at = chunk * 64u + 16u * c;
            uint4 w[2][2];
            #pragma unroll
            for (int which = 0; which < 2; ++which) {
                dsv41_tc_load16(
                    keys_a, keys_b, id[which], is_b[which], b_is_fp4, at, w[which][0], w[which][1]);
            }
            const unsigned int w0[8] = {w[0][0].x, w[0][0].y, w[0][0].z, w[0][0].w,
                                        w[0][1].x, w[0][1].y, w[0][1].z, w[0][1].w};
            const unsigned int w1[8] = {w[1][0].x, w[1][0].y, w[1][0].z, w[1][0].w,
                                        w[1][1].x, w[1][1].y, w[1][1].z, w[1][1].w};
            #pragma unroll
            for (int set = 0; set < 2; ++set) {
                const uint4* col = qs + (size_t)(set * 8 + g) * (DSV41_DIM / 8) + at / 8;
                const uint4 lo = col[0], hi = col[1];
                const unsigned int xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const unsigned int a[4] = {w0[2 * step], w1[2 * step], w0[2 * step + 1],
                                               w1[2 * step + 1]};
                    dsv41_tc_mma(acc[set], a, xw[2 * step], xw[2 * step + 1]);
                }
            }
        }
        // The lane's sums: its two keys, by heads 2c and 2c + 1 of each set.
        #pragma unroll
        for (int set = 0; set < 2; ++set) {
            #pragma unroll
            for (int which = 0; which < 2; ++which) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const unsigned int head = set * 8 + 2u * c + p;
                    if (head < valid) {
                        record[(size_t)head * DSV41_RECORD + j[which]] =
                            id[which] >= 0 ? acc[set][which * 2 + p] * scale : -INFINITY;
                    }
                }
            }
        }
    }
}

// The output for a few queries, from the records the schedule left:
// out [m, h, 512] BF16, its last `rope` values turned back, as
// `dsv41_attn_output` leaves it. Heads by output values is the MMA's 16 by
// 8, and its 16 k-slots are 16 keys: a lane packs the weights of two heads
// for four keys and those four keys' values; the sums are rescaled before
// each step of 64 keys. A lane that fetches a key's values and a head's
// weights as it reaches them waits out one load behind another, forty times
// over. Here a (query, 16 heads) is sixteen
// blocks of 32 output values, and a block first stages what it will read:
// its 32 values of every key and its heads' weights as the BF16 the multiply
// takes, every load at once. Its four warps then take a tile of eight
// values each, with the same operands in the same k-slots, the same steps
// and the same rescaling between them.
//
// Grid (16, g), block 128, dynamic shared DSV41_FEW_SHARED bytes: a block
// takes every g-th of the `units` (query, 16 heads), one after another. The
// GPU holds one such block a multiprocessor, so a verify's queries as a
// grid of their own were not all on it at once, and what is queued behind
// this launch started only as it ended (`dsv41_attn_schedule`).
#define DSV41_FEW_VALUES 32
#define DSV41_FEW_THREADS 128
#define DSV41_FEW_SHARED \
    ((DSV41_MAX_KEYS * DSV41_FEW_VALUES + DSV41_GROUP * DSV41_MAX_KEYS) * 2)

extern "C" __global__ void __launch_bounds__(DSV41_FEW_THREADS) dsv41_attn_output_tc_few(
    const __nv_bfloat16* __restrict__ keys_a,
    const unsigned char* __restrict__ keys_b,
    const int* __restrict__ idx,
    const float* __restrict__ records,
    __nv_bfloat16* __restrict__ out,
    unsigned int h,
    unsigned int k,
    unsigned int split,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope,
    unsigned int units) {
    atlas_pdl_enter();
    extern __shared__ __align__(16) unsigned char dsv41_few_shared[];
    // [slots, 32] key values, then [16, slots] weights.
    unsigned short* skeys = (unsigned short*)dsv41_few_shared;
    unsigned short* sweights = skeys + DSV41_MAX_KEYS * DSV41_FEW_VALUES;
    const unsigned int groups = (h + DSV41_GROUP - 1u) / DSV41_GROUP;
    const unsigned int base = blockIdx.x * DSV41_FEW_VALUES;
    const unsigned int t = threadIdx.x;
    const unsigned int steps = dsv41_tc_steps(k), slots = steps * DSV41_KEYS_PER_STEP;
    for (unsigned int unit = blockIdx.y; unit < units; unit += gridDim.y) {
    const unsigned int query = unit / groups, first = (unit % groups) * DSV41_GROUP;
    const unsigned int valid = min((unsigned int)DSV41_GROUP, h - first);
    const int* ids = idx + (size_t)query * k;
    const float* heads = records + ((size_t)query * h + first) * DSV41_RECORD;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    // A thread a key: the block's 32 values of it.
    for (unsigned int j = t; j < slots; j += DSV41_FEW_THREADS) {
        const int id = j < k ? ids[j] : -1;
        uint4* to = (uint4*)(skeys + (size_t)j * DSV41_FEW_VALUES);
        if (id < 0) {
            #pragma unroll
            for (int i = 0; i < DSV41_FEW_VALUES / 8; ++i) to[i] = zero;
        } else if (j < real_split) {
            const uint4* from = (const uint4*)(keys_a + (size_t)id * DSV41_DIM + base);
            #pragma unroll
            for (int i = 0; i < DSV41_FEW_VALUES / 8; ++i) to[i] = from[i];
        } else if (!b_is_fp4) {
            const uint4* from =
                (const uint4*)(reinterpret_cast<const __nv_bfloat16*>(keys_b) + (size_t)id * DSV41_DIM + base);
            #pragma unroll
            for (int i = 0; i < DSV41_FEW_VALUES / 8; ++i) to[i] = from[i];
        } else {
            const unsigned char* kp = keys_b + (size_t)id * DSV41_FP4_KV_BYTES;
            dsv41_fp4_load16(kp, base, to[0], to[1]);
            dsv41_fp4_load16(kp, base + 16u, to[2], to[3]);
        }
    }
    // A thread a (head, key): the weight as the multiply reads it.
    for (unsigned int i = t; i < DSV41_GROUP * slots; i += DSV41_FEW_THREADS) {
        const unsigned int head = i / slots, j = i % slots;
        sweights[(size_t)head * DSV41_MAX_KEYS + j] = head < valid
            ? __bfloat16_as_ushort(__float2bfloat16(heads[(size_t)head * DSV41_RECORD + j]))
            : 0u;
    }
    __syncthreads();

    // A warp a tile of eight output values; a lane's two heads.
    const unsigned int warp = t / 32, lane = t % 32;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const float* record[2] = {heads + (size_t)g * DSV41_RECORD,
                              heads + (size_t)(g + 8u < valid ? g + 8u : g) * DSV41_RECORD};
    const unsigned short* weight[2] = {sweights + (size_t)g * DSV41_MAX_KEYS,
                                       sweights + (size_t)(g + 8u) * DSV41_MAX_KEYS};
    const unsigned int at = warp * 8u + g;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int chunk = 0; chunk < steps * (DSV41_KEYS_PER_STEP / 16); ++chunk) {
        if (chunk % (DSV41_KEYS_PER_STEP / 16) == 0) {
            const unsigned int step = chunk / (DSV41_KEYS_PER_STEP / 16);
            const float s0 = record[0][DSV41_RECORD_SHRINK + step];
            const float s1 = record[1][DSV41_RECORD_SHRINK + step];
            acc[0] *= s0;
            acc[1] *= s0;
            acc[2] *= s1;
            acc[3] *= s1;
        }
        // The lane's k-slots: keys 2c, 2c + 1, 2c + 8 and 2c + 9 of the 16.
        const unsigned int j0 = chunk * 16u + 2u * c;
        const unsigned int slot[4] = {j0, j0 + 1u, j0 + 8u, j0 + 9u};
        auto pair = [&](const unsigned short* of, unsigned int lo, unsigned int hi) {
            return (unsigned int)of[lo] | ((unsigned int)of[hi] << 16);
        };
        const unsigned int a[4] = {pair(weight[0], slot[0], slot[1]), pair(weight[1], slot[0], slot[1]),
                                   pair(weight[0], slot[2], slot[3]), pair(weight[1], slot[2], slot[3])};
        auto value = [&](unsigned int j) {
            return (unsigned int)skeys[(size_t)j * DSV41_FEW_VALUES + at];
        };
        const unsigned int b0 = value(slot[0]) | (value(slot[1]) << 16);
        const unsigned int b1 = value(slot[2]) | (value(slot[3]) << 16);
        dsv41_tc_mma(acc, a, b0, b1);
    }
    // The lane's sums: its two heads, by output values 2c and 2c + 1 of the
    // tile, which are a rotary pair where the output is turned.
    const unsigned int turned = DSV41_DIM - rope;
    const unsigned int d = base + warp * 8u + 2u * c;
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        if (g + 8u * which >= valid) continue;
        const float denominator = record[which][DSV41_RECORD_DENOMINATOR];
        __nv_bfloat16* o = out + ((size_t)query * h + first + g + 8u * which) * DSV41_DIM;
        float v0 = dsv41_bf16(acc[which * 2] / denominator);
        float v1 = dsv41_bf16(acc[which * 2 + 1] / denominator);
        if (d >= turned)
            dsv41_rotate_pair(v0, v1, (float)positions[query] * freqs[(d - turned) / 2], true, v0,
                              v1);
        o[d] = __float2bfloat16(v0);
        o[d + 1] = __float2bfloat16(v1);
    }
    // The next unit's keys and weights replace what the warps have read.
    __syncthreads();
    }
}

// Four 8-by-8 matrices of 16-bit values from shared memory as a tensor-core
// operand: lane `l` names row `l % 8` of matrix `l / 8`, 16 bytes, and gets
// of each matrix its row `l / 4`'s values `2 (l % 4)` and the one after
// (the first operand's rows), or turned, its rows `2 (l % 4)` and the one
// after at value `l / 4` (the second's columns).
static __device__ __forceinline__ void dsv41_attn_rows(unsigned int (&r)[4], const void* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned int)__cvta_generic_to_shared(row)));
}
static __device__ __forceinline__ void dsv41_attn_columns(unsigned int (&r)[4], const void* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned int)__cvta_generic_to_shared(row)));
}

// A batch's attention in one launch and one pass over a query's keys: the
// logits, the schedule and the output of `dsv41_attn_logits_tc`,
// `dsv41_attn_schedule` and `dsv41_attn_output_tc_few`, with their bytes.
//
// The schedule is a running one: a step of 64 keys needs the largest logit
// of the steps before it and nothing of the steps after. So a block takes a
// (query, 16 heads) a step at a time: the step's logits, its weights from
// them, and the step's keys into the output while they are still in the
// cache. As three launches a layer wrote a logit a (query, head, key) to
// memory, read and rewrote them for the weights and read them again for the
// output, 344 MB a rank at 8,192 rows each time, and read every key twice
// from memory: 12.3 ms of a layer's 75, and 9.9 so.
//
// Every sum is the one the three launches made, in their order: a logit's
// products by the same MMA steps (a warp takes eight heads of 16 keys where
// `dsv41_attn_logits_tc`'s took sixteen: a head's sums do not meet
// another's), a step's weights added in key order, the output's keys 16 at
// a time with the sum rescaled before each step.
//
// q [m, h, 512] BF16, sink [h] FP32, out [m, h, 512] BF16; h a multiple of
// 16. Grid (1, m * h / 16), block 256.
//
// What bounds it is the keys' bytes arriving, and after that the registers.
// The multiplies are free (every one made twice costs nothing) and so is
// the schedule; half the launch is the output's reads of the keys. A
// block's shared memory was 39 KB, two blocks a multiprocessor: the heads
// of q, a step's logits and weights, and 16 KB for a warp's 64 values of
// the 16 keys it is adding. Those 64 are staged a quarter at a time, in the
// memory the step's logits no longer need, which leaves 22.7 KB a block.
// That is room for four blocks, but four leave a thread 64 registers, and
// what does not fit is kept in memory and read back in the loops: three
// blocks, 85 registers, are quicker. 16 heads of 16,384 queries over 640
// keys take 17.1 ms with three blocks, 21.2 with four and 17.8 with two
// (which need no memory for registers at all), and a 32,000-token prefill
// 4.35 s where four took 4.50. (A step's 64 keys staged whole, one block a
// multiprocessor, took twice as long. A warp taking a key once for all
// sixteen heads in the logits, half their reads, was slower. Reading the
// four quarters' pieces ahead of the first changed nothing.)
extern "C" __global__ void __launch_bounds__(256, 3) dsv41_attn_batch_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ keys_a,
    const unsigned char* __restrict__ keys_b,
    const int* __restrict__ idx,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned int h,
    unsigned int k,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope,
    unsigned char* __restrict__ codes,
    unsigned long long code_stride,
    unsigned char* __restrict__ sfs,
    unsigned long long sf_stride,
    unsigned int group_heads,
    unsigned int inner_pad) {
    const unsigned int groups = (h + DSV41_GROUP - 1u) / DSV41_GROUP;
    const unsigned int query = blockIdx.x / groups, first = (blockIdx.x % groups) * DSV41_GROUP;
    const unsigned int valid = min((unsigned int)DSV41_GROUP, h - first);
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    const unsigned int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const unsigned int g = lane >> 2, c = lane & 3u;
    __shared__ uint4 qs[DSV41_GROUP * DSV41_DIM / 8];
    // A step's logits, then its weights as BF16.
    __shared__ __align__(16) float logit[DSV41_GROUP][DSV41_KEYS_PER_STEP];
    __shared__ __align__(16) unsigned short weight[DSV41_GROUP][DSV41_KEYS_PER_STEP];
    __shared__ float top[DSV41_GROUP];
    __shared__ float shrink[DSV41_GROUP];
    __shared__ float total[DSV41_GROUP];
    __shared__ int s_ids[DSV41_KEYS_PER_STEP];
    // A quarter of a warp's 64 values of 16 keys, reusing `logit` memory after softmax.
    unsigned short (*staged)[16][16] = (unsigned short (*)[16][16])logit;

    // The block's heads of q, turned to the query's position.
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned int valid_vecs = valid * (DSV41_DIM / 8u);
    const uint4* qv = (const uint4*)(q + ((size_t)query * h + first) * DSV41_DIM);
    for (unsigned int i = t; i < DSV41_GROUP * DSV41_DIM / 8; i += 256)
        qs[i] = i < valid_vecs ? qv[i] : zero;
    if (t < DSV41_GROUP) {
        top[t] = -INFINITY;
        total[t] = 0.0f;
    }
    __syncthreads();
    __nv_bfloat16* qb = (__nv_bfloat16*)qs;
    const unsigned int pairs = rope / 2, turned = DSV41_DIM - rope;
    for (unsigned int i = t; i < valid * pairs; i += 256) {
        __nv_bfloat16* pair = qb + (size_t)(i / pairs) * DSV41_DIM + turned + 2 * (i % pairs);
        float re, im;
        dsv41_rotate_pair(__bfloat162float(pair[0]), __bfloat162float(pair[1]),
                          (float)positions[query] * freqs[i % pairs], false, re, im);
        pair[0] = __float2bfloat16(re);
        pair[1] = __float2bfloat16(im);
    }
    __syncthreads();

    const int* ids = idx + (size_t)query * k;
    const unsigned int steps = dsv41_tc_steps(k);
    float acc[8][4];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile)
        acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0.0f;

    for (unsigned int step = 0; step < steps; ++step) {
        const unsigned int at_key = step * DSV41_KEYS_PER_STEP;
        if (t < DSV41_KEYS_PER_STEP) {
            s_ids[t] = (at_key + t < k) ? ids[at_key + t] : -1;
        }
        if (!__syncthreads_or(t < DSV41_KEYS_PER_STEP && s_ids[t] >= 0)) {
            continue;
        }
        // The step's logits: 1x key reads (each warp takes 8 unique keys x all 16 heads)
        // using M=16 heads (A) x N=8 keys (B), cutting global key loads in half vs warp-pairs.
        {
            const unsigned int j = warp * 8u + g;
            const int id = s_ids[j];
            const bool is_b = (at_key + j >= real_split);
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (__any_sync(0xffffffffu, id >= 0)) {
                uint4 w0, w1;
                dsv41_tc_load16(keys_a, keys_b, id, is_b, b_is_fp4, 16u * c, w0, w1);
                #pragma unroll 2
                for (unsigned int chunk = 0; chunk < DSV41_DIM / 64; ++chunk) {
                    uint4 wn0 = zero, wn1 = zero;
                    if (chunk + 1u < DSV41_DIM / 64 && id >= 0) {
                        dsv41_tc_load16(
                            keys_a, keys_b, id, is_b, b_is_fp4, (chunk + 1u) * 64u + 16u * c, wn0,
                            wn1);
                    }
                    const unsigned int at = chunk * 64u + 16u * c;
                    const unsigned int kw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const uint4* q0 = qs + (size_t)g * (DSV41_DIM / 8) + at / 8;
                    const uint4* q1 = qs + (size_t)(g + 8u) * (DSV41_DIM / 8) + at / 8;
                    const uint4 q0l = q0[0], q0h = q0[1], q1l = q1[0], q1h = q1[1];
                    const unsigned int qa0[8] = {q0l.x, q0l.y, q0l.z, q0l.w,
                                                 q0h.x, q0h.y, q0h.z, q0h.w};
                    const unsigned int qa1[8] = {q1l.x, q1l.y, q1l.z, q1l.w,
                                                 q1h.x, q1h.y, q1h.z, q1h.w};
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const unsigned int a[4] = {qa0[2 * s], qa1[2 * s], qa0[2 * s + 1],
                                                   qa1[2 * s + 1]};
                        dsv41_tc_mma(sum, a, kw[2 * s], kw[2 * s + 1]);
                    }
                    w0 = wn0;
                    w1 = wn1;
                }
            }
            const unsigned int k0 = warp * 8u + 2u * c, k1 = k0 + 1u;
            const bool v0 = s_ids[k0] >= 0, v1 = s_ids[k1] >= 0;
            logit[g][k0] = v0 ? sum[0] * scale : -INFINITY;
            logit[g][k1] = v1 ? sum[1] * scale : -INFINITY;
            logit[g + 8u][k0] = v0 ? sum[2] * scale : -INFINITY;
            logit[g + 8u][k1] = v1 ? sum[3] * scale : -INFINITY;
        }
        __syncthreads();
        // 256-thread warp-shuffle online softmax: 16 threads/head x 4 keys/thread (1 barrier).
        {
            const unsigned int head = t >> 4, lane16 = t & 15u;
            float lv[4];
            float mx = -INFINITY;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                lv[u] = logit[head][lane16 * 4u + u];
                mx = fmaxf(mx, lv[u]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float before = top[head];
            const float now = fmaxf(before, mx);
            const float sh = (before == -INFINITY || now == -INFINITY) ? 0.0f : expf(before - now);
            if (lane16 == 0u) {
                shrink[head] = sh;
                top[head] = now;
            }
            float sm = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float e = (lv[u] == -INFINITY) ? 0.0f : expf(lv[u] - now);
                weight[head][lane16 * 4u + u] = __bfloat16_as_ushort(__float2bfloat16(e));
                sm += e;
            }
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            sm += __shfl_xor_sync(0xffffffffu, sm, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            sm += __shfl_xor_sync(0xffffffffu, sm, 1);
            if (lane16 == 0u) total[head] = total[head] * sh + sm;
        }
        // The staged keys take the logits' memory from here.
        __syncthreads();
        // The step's keys into the output, 16 at a time.
        {
            const float s0 = shrink[g], s1 = shrink[g + 8u];
            #pragma unroll
            for (int tile = 0; tile < 8; ++tile) {
                acc[tile][0] *= s0;
                acc[tile][1] *= s0;
                acc[tile][2] *= s1;
                acc[tile][3] *= s1;
            }
            const unsigned int lg = lane >> 3, d8 = lane & 7u;
            const unsigned int q_of = d8 >> 1, part = (d8 & 1u) * 8u;
            for (unsigned int chunk = 0; chunk < DSV41_KEYS_PER_STEP / 16; ++chunk) {
                if (!__any_sync(0xffffffffu, s_ids[chunk * 16u + (lane & 15u)] >= 0)) continue;
                const unsigned int matrix = lane >> 3, line = lane & 7u;
                unsigned int a[4];
                dsv41_attn_rows(
                    a, &weight[(matrix & 1u) * 8u + line][chunk * 16u + (matrix >> 1) * 8u]);
                uint4 kv[4];
                #pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const unsigned int kj = chunk * 16u + (unsigned int)k4 * 4u + lg;
                    kv[k4] = dsv41_tc_load8(
                        keys_a, keys_b, s_ids[kj], at_key + kj >= real_split, b_is_fp4,
                        warp * 64u + d8 * 8u);
                }
                #pragma unroll
                for (unsigned int quarter = 0; quarter < 4u; ++quarter) {
                    if (q_of == quarter) {
                        #pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            *(uint4*)&staged[warp][(unsigned int)k4 * 4u + lg][part] = kv[k4];
                        }
                    }
                    __syncwarp();
                    unsigned int b[4];
                    dsv41_attn_columns(
                        b, &staged[warp][(matrix & 1u) * 8u + line][(matrix >> 1) * 8u]);
                    dsv41_tc_mma(acc[quarter * 2u], a, b[0], b[1]);
                    dsv41_tc_mma(acc[quarter * 2u + 1u], a, b[2], b[3]);
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
    // A head's denominator: its weights, and the sink's under the last
    // running maximum.
    if (t < valid) total[t] = total[t] + expf(sink[first + t] - top[t]);
    __syncthreads();
    // With `codes`, the output goes out as the projection after it reads
    // it: the E4M3 codes of the BF16 values below under one scale per 32,
    // by groups of `group_heads` heads, codes[group][query, group_heads *
    // 512] and the scales tiled (`dsv41_mx_quant` of out, a group at a
    // time). A head's 32 values are four tiles of the four lanes that share
    // its g.
    if (codes != nullptr) {
        #pragma unroll
        for (int which = 0; which < 2; ++which) {
            if ((unsigned int)which * 8u >= valid) continue;
            const unsigned int head = first + g + 8u * which;
            const unsigned int group = head / group_heads, in_group = head % group_heads;
            const float denominator = total[g + 8u * which];
            unsigned char* row =
                codes + group * code_stride + ((size_t)query * group_heads + in_group) * DSV41_DIM;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float x[8];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int tile = half * 4 + i;
                    const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
                    float v0 = dsv41_bf16(acc[tile][which * 2] / denominator);
                    float v1 = dsv41_bf16(acc[tile][which * 2 + 1] / denominator);
                    if (d >= turned)
                        dsv41_rotate_pair(v0, v1, (float)positions[query] * freqs[(d - turned) / 2],
                                          true, v0, v1);
                    x[2 * i] = __bfloat162float(__float2bfloat16(v0));
                    x[2 * i + 1] = __bfloat162float(__float2bfloat16(v1));
                    amax = fmaxf(amax, fmaxf(fabsf(x[2 * i]), fabsf(x[2 * i + 1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const float scale = dsv41_fp8_scale(amax);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned int d = (warp * 8u + half * 4 + i) * 8u + 2u * c;
                    unsigned int pair = 0u;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float scaled = fminf(fmaxf(x[2 * i + j] / scale, -448.0f), 448.0f);
                        pair |= (unsigned int)(unsigned char)__nv_cvt_float_to_fp8(
                                    dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3)
                                << (8 * j);
                    }
                    *(unsigned short*)(row + d) = (unsigned short)pair;
                }
                if (c == 0u) {
                    const unsigned int blocks = group_heads * (DSV41_DIM / 32u);
                    const unsigned int block = in_group * (DSV41_DIM / 32u) + warp * 2u + half;
                    unsigned char* sf = sfs + group * sf_stride;
                    sf[mx_sf_offset(query, block, inner_pad)] =
                        (unsigned char)(dsv41_exponent(scale) + 127);
                    if (block + 1u == blocks) mx_sf_zero_pad(sf, query, blocks, inner_pad);
                }
            }
        }
        return;
    }
    // The lane's sums: its two heads, by output values 2c and 2c + 1 of each
    // tile, which are a rotary pair where the output is turned.
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        if (g + 8u * which >= valid) continue;
        const float denominator = total[g + 8u * which];
        __nv_bfloat16* o = out + ((size_t)query * h + first + g + 8u * which) * DSV41_DIM;
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
            float v0 = dsv41_bf16(acc[tile][which * 2] / denominator);
            float v1 = dsv41_bf16(acc[tile][which * 2 + 1] / denominator);
            if (d >= turned)
                dsv41_rotate_pair(v0, v1, (float)positions[query] * freqs[(d - turned) / 2], true,
                                  v0, v1);
            o[d] = __float2bfloat16(v0);
            o[d + 1] = __float2bfloat16(v1);
        }
    }
}

// Multi-sequence ragged-row batched attention in ONE launch (`C = 2..=16`,
// `R <= 128`): exact same arithmetic as `dsv41_attn_batch_tc`, reading each
// query's `keys_a`, `keys_b`, `k`, and `position` from tiny per-query arrays
// (`multi_attn_meta`). Eliminates 48x serial attention launches/layer at C=16!
extern "C" __global__ void __launch_bounds__(256, 3) dsv41_attn_batch_multi_tc(
    const __nv_bfloat16* __restrict__ q,
    const unsigned long long* __restrict__ keys_a_ptrs,
    const unsigned long long* __restrict__ keys_b_ptrs,
    const int* __restrict__ idx,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned int h,
    const unsigned int* __restrict__ row_keys,
    unsigned int idx_stride,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int groups = (h + DSV41_GROUP - 1u) / DSV41_GROUP;
    const unsigned int query = blockIdx.y / groups, first = (blockIdx.y % groups) * DSV41_GROUP;
    const unsigned int valid = min((unsigned int)DSV41_GROUP, h - first);
    const unsigned int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const __nv_bfloat16* keys_a = reinterpret_cast<const __nv_bfloat16*>(keys_a_ptrs[query]);
    const unsigned char* keys_b = reinterpret_cast<const unsigned char*>(keys_b_ptrs[query]);
    const unsigned int k = row_keys[query];
    const unsigned int pos = (rope > 0u) ? positions[query] : 0u;
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    __shared__ uint4 qs[DSV41_GROUP * DSV41_DIM / 8];
    __shared__ __align__(16) float logit[DSV41_GROUP][DSV41_KEYS_PER_STEP];
    __shared__ __align__(16) unsigned short weight[DSV41_GROUP][DSV41_KEYS_PER_STEP];
    __shared__ float top[DSV41_GROUP];
    __shared__ float shrink[DSV41_GROUP];
    __shared__ float total[DSV41_GROUP];
    __shared__ int s_ids[DSV41_KEYS_PER_STEP];
    unsigned short (*staged)[16][16] = (unsigned short (*)[16][16])logit;

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned int valid_vecs = valid * (DSV41_DIM / 8u);
    const uint4* qv = (const uint4*)(q + ((size_t)query * h + first) * DSV41_DIM);
    for (unsigned int i = t; i < DSV41_GROUP * DSV41_DIM / 8; i += 256)
        qs[i] = i < valid_vecs ? qv[i] : zero;
    if (t < DSV41_GROUP) {
        top[t] = -INFINITY;
        total[t] = 0.0f;
    }
    __syncthreads();
    __nv_bfloat16* qb = (__nv_bfloat16*)qs;
    const unsigned int pairs = rope / 2, turned = DSV41_DIM - rope;
    for (unsigned int i = t; i < valid * pairs; i += 256) {
        __nv_bfloat16* pair = qb + (size_t)(i / pairs) * DSV41_DIM + turned + 2 * (i % pairs);
        float re, im;
        dsv41_rotate_pair(__bfloat162float(pair[0]), __bfloat162float(pair[1]),
                          (float)pos * freqs[i % pairs], false, re, im);
        pair[0] = __float2bfloat16(re);
        pair[1] = __float2bfloat16(im);
    }
    __syncthreads();

    const int* ids = idx + (size_t)query * idx_stride;
    const unsigned int steps = dsv41_tc_steps(k);
    float acc[8][4];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0.0f;

    for (unsigned int step = 0; step < steps; ++step) {
        const unsigned int at_key = step * DSV41_KEYS_PER_STEP;
        if (t < DSV41_KEYS_PER_STEP) {
            s_ids[t] = (at_key + t < k) ? ids[at_key + t] : -1;
        }
        if (!__syncthreads_or(t < DSV41_KEYS_PER_STEP && s_ids[t] >= 0)) {
            continue;
        }
        {
            const unsigned int j = warp * 8u + g;
            const int id = s_ids[j];
            const bool is_b = (at_key + j >= real_split);
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (__any_sync(0xffffffffu, id >= 0)) {
                uint4 w0, w1;
                dsv41_tc_load16(keys_a, keys_b, id, is_b, b_is_fp4, 16u * c, w0, w1);
                #pragma unroll 2
                for (unsigned int chunk = 0; chunk < DSV41_DIM / 64; ++chunk) {
                    uint4 wn0 = zero, wn1 = zero;
                    if (chunk + 1u < DSV41_DIM / 64 && id >= 0) {
                        dsv41_tc_load16(
                            keys_a, keys_b, id, is_b, b_is_fp4, (chunk + 1u) * 64u + 16u * c, wn0,
                            wn1);
                    }
                    const unsigned int at = chunk * 64u + 16u * c;
                    const unsigned int kw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const uint4* q0 = qs + (size_t)g * (DSV41_DIM / 8) + at / 8;
                    const uint4* q1 = qs + (size_t)(g + 8u) * (DSV41_DIM / 8) + at / 8;
                    const uint4 q0l = q0[0], q0h = q0[1], q1l = q1[0], q1h = q1[1];
                    const unsigned int qa0[8] = {q0l.x, q0l.y, q0l.z, q0l.w,
                                                 q0h.x, q0h.y, q0h.z, q0h.w};
                    const unsigned int qa1[8] = {q1l.x, q1l.y, q1l.z, q1l.w,
                                                 q1h.x, q1h.y, q1h.z, q1h.w};
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const unsigned int a[4] = {qa0[2 * s], qa1[2 * s], qa0[2 * s + 1],
                                                   qa1[2 * s + 1]};
                        dsv41_tc_mma(sum, a, kw[2 * s], kw[2 * s + 1]);
                    }
                    w0 = wn0;
                    w1 = wn1;
                }
            }
            const unsigned int k0 = warp * 8u + 2u * c, k1 = k0 + 1u;
            const bool v0 = s_ids[k0] >= 0, v1 = s_ids[k1] >= 0;
            logit[g][k0] = v0 ? sum[0] * scale : -INFINITY;
            logit[g][k1] = v1 ? sum[1] * scale : -INFINITY;
            logit[g + 8u][k0] = v0 ? sum[2] * scale : -INFINITY;
            logit[g + 8u][k1] = v1 ? sum[3] * scale : -INFINITY;
        }
        __syncthreads();
        {
            const unsigned int head = t >> 4, sub = t & 15u;
            const unsigned int k0 = sub << 2;
            const float4 lv = *reinterpret_cast<const float4*>(&logit[head][k0]);
            float mx = fmaxf(fmaxf(lv.x, lv.y), fmaxf(lv.z, lv.w));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float before = top[head];
            const float now = fmaxf(before, mx);
            const float sh = (before == -INFINITY || now == -INFINITY) ? 0.0f : expf(before - now);
            if (sub == 0u) {
                shrink[head] = sh;
                top[head] = now;
            }
            const float e0 = (lv.x == -INFINITY) ? 0.0f : expf(lv.x - now);
            const float e1 = (lv.y == -INFINITY) ? 0.0f : expf(lv.y - now);
            const float e2 = (lv.z == -INFINITY) ? 0.0f : expf(lv.z - now);
            const float e3 = (lv.w == -INFINITY) ? 0.0f : expf(lv.w - now);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(e0, e1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(e2, e3);
            uint2 w4;
            w4.x = *reinterpret_cast<const unsigned int*>(&b01);
            w4.y = *reinterpret_cast<const unsigned int*>(&b23);
            *reinterpret_cast<uint2*>(&weight[head][k0]) = w4;
            float sm = (e0 + e1) + (e2 + e3);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            sm += __shfl_xor_sync(0xffffffffu, sm, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            sm += __shfl_xor_sync(0xffffffffu, sm, 1);
            if (sub == 0u) total[head] = total[head] * sh + sm;
        }
        __syncthreads();
        {
            const float s0 = shrink[g], s1 = shrink[g + 8u];
            #pragma unroll
            for (int tile = 0; tile < 8; ++tile) {
                acc[tile][0] *= s0; acc[tile][1] *= s0;
                acc[tile][2] *= s1; acc[tile][3] *= s1;
            }
            const unsigned int lg = lane >> 3, d8 = lane & 7u;
            const unsigned int q_of = d8 >> 1, part = (d8 & 1u) * 8u;
            for (unsigned int chunk = 0; chunk < DSV41_KEYS_PER_STEP / 16; ++chunk) {
                if (!__any_sync(0xffffffffu, s_ids[chunk * 16u + (lane & 15u)] >= 0)) continue;
                const unsigned int matrix = lane >> 3, line = lane & 7u;
                unsigned int a[4];
                dsv41_attn_rows(
                    a, &weight[(matrix & 1u) * 8u + line][chunk * 16u + (matrix >> 1) * 8u]);
                uint4 kv[4];
                #pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const unsigned int kj = chunk * 16u + (unsigned int)k4 * 4u + lg;
                    kv[k4] = dsv41_tc_load8(
                        keys_a, keys_b, s_ids[kj], at_key + kj >= real_split, b_is_fp4,
                        warp * 64u + d8 * 8u);
                }
                #pragma unroll
                for (unsigned int quarter = 0; quarter < 4u; ++quarter) {
                    if (q_of == quarter) {
                        #pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            *(uint4*)&staged[warp][(unsigned int)k4 * 4u + lg][part] = kv[k4];
                        }
                    }
                    __syncwarp();
                    unsigned int b[4];
                    dsv41_attn_columns(
                        b, &staged[warp][(matrix & 1u) * 8u + line][(matrix >> 1) * 8u]);
                    dsv41_tc_mma(acc[quarter * 2u], a, b[0], b[1]);
                    dsv41_tc_mma(acc[quarter * 2u + 1u], a, b[2], b[3]);
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
    if (t < valid) total[t] = total[t] + expf(sink[first + t] - top[t]);
    __syncthreads();
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        if (g + 8u * which >= valid) continue;
        const float denominator = total[g + 8u * which];
        __nv_bfloat16* o = out + ((size_t)query * h + first + g + 8u * which) * DSV41_DIM;
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
            float v0 = dsv41_bf16(acc[tile][which * 2] / denominator);
            float v1 = dsv41_bf16(acc[tile][which * 2 + 1] / denominator);
            if (d >= turned)
                dsv41_rotate_pair(v0, v1, (float)pos * freqs[(d - turned) / 2], true, v0, v1);
            o[d] = __float2bfloat16(v0);
            o[d + 1] = __float2bfloat16(v1);
        }
    }
}

// ---------------------------------------------------------------------------
// Single-pass Split-K Flash-Decoding for decode/verify (`1 <= queries <= 16`):
// reads every 1 KB key ONCE (vs 2x in logits+schedule+output_few), early-skips
// empty 64-key steps, and fuses BF16 -> MXFP8 quantization directly for `wo_a`.
// ---------------------------------------------------------------------------
#define DSV41_SPLIT_REC (DSV41_GROUP * (DSV41_DIM + 2u))

// Core Split-K Flash-Decoding body shared by single-seq and multi-seq launchers.
static __device__ __forceinline__ void dsv41_attn_splitk_tc_core(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* keys_a,
    const unsigned char* keys_b,
    const int* ids,
    float* __restrict__ records,
    unsigned int h,
    unsigned int k,
    unsigned int split,
    float scale,
    unsigned int q_pos,
    const float* __restrict__ freqs,
    unsigned int rope) {
    const unsigned int groups = (h + DSV41_GROUP - 1u) / DSV41_GROUP;
    const unsigned int query = blockIdx.y / groups, first = (blockIdx.y % groups) * DSV41_GROUP;
    const unsigned int valid = min((unsigned int)DSV41_GROUP, h - first);
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    const unsigned int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const unsigned int g = lane >> 2, c = lane & 3u;
    __shared__ uint4 qs[DSV41_GROUP * DSV41_DIM / 8];
    __shared__ __align__(16) float logit[DSV41_GROUP][DSV41_KEYS_PER_STEP];
    __shared__ __align__(16) unsigned short weight[DSV41_GROUP][DSV41_KEYS_PER_STEP];
    __shared__ float top[DSV41_GROUP];
    __shared__ float shrink[DSV41_GROUP];
    __shared__ float total[DSV41_GROUP];
    __shared__ int s_ids[DSV41_KEYS_PER_STEP];
    unsigned short (*staged)[16][16] = (unsigned short (*)[16][16])logit;

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const unsigned int valid_vecs = valid * (DSV41_DIM / 8u);
    const uint4* qv = (const uint4*)(q + ((size_t)query * h + first) * DSV41_DIM);
    for (unsigned int i = t; i < DSV41_GROUP * DSV41_DIM / 8; i += 256)
        qs[i] = i < valid_vecs ? qv[i] : zero;
    if (t < DSV41_GROUP) {
        top[t] = -INFINITY;
        total[t] = 0.0f;
    }
    __syncthreads();
    __nv_bfloat16* qb = (__nv_bfloat16*)qs;
    const unsigned int pairs = rope / 2, turned = DSV41_DIM - rope;
    for (unsigned int i = t; i < valid * pairs; i += 256) {
        __nv_bfloat16* pair = qb + (size_t)(i / pairs) * DSV41_DIM + turned + 2 * (i % pairs);
        float re, im;
        dsv41_rotate_pair(__bfloat162float(pair[0]), __bfloat162float(pair[1]),
                          (float)q_pos * freqs[i % pairs], false, re, im);
        pair[0] = __float2bfloat16(re);
        pair[1] = __float2bfloat16(im);
    }
    __syncthreads();

    const unsigned int steps = dsv41_tc_steps(k);
    float acc[8][4];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile)
        acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0.0f;

    bool any_valid = false;
    for (unsigned int step = blockIdx.x; step < steps; step += gridDim.x) {
        const unsigned int at_key = step * DSV41_KEYS_PER_STEP;
        if (t < DSV41_KEYS_PER_STEP) {
            s_ids[t] = (at_key + t < k) ? ids[at_key + t] : -1;
        }
        if (!__syncthreads_or(t < DSV41_KEYS_PER_STEP && s_ids[t] >= 0)) {
            continue;
        }
        any_valid = true;
        {
            const unsigned int j = warp * 8u + g;
            const int id = s_ids[j];
            const bool is_b = (at_key + j >= real_split);
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (__any_sync(0xffffffffu, id >= 0)) {
                uint4 w0, w1;
                dsv41_tc_load16(keys_a, keys_b, id, is_b, b_is_fp4, 16u * c, w0, w1);
                #pragma unroll 2
                for (unsigned int chunk = 0; chunk < DSV41_DIM / 64; ++chunk) {
                    uint4 wn0 = zero, wn1 = zero;
                    if (chunk + 1u < DSV41_DIM / 64 && id >= 0) {
                        dsv41_tc_load16(
                            keys_a, keys_b, id, is_b, b_is_fp4, (chunk + 1u) * 64u + 16u * c, wn0,
                            wn1);
                    }
                    const unsigned int at = chunk * 64u + 16u * c;
                    const unsigned int kw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const uint4* q0 = qs + (size_t)g * (DSV41_DIM / 8) + at / 8;
                    const uint4* q1 = qs + (size_t)(g + 8u) * (DSV41_DIM / 8) + at / 8;
                    const uint4 q0l = q0[0], q0h = q0[1], q1l = q1[0], q1h = q1[1];
                    const unsigned int qa0[8] = {q0l.x, q0l.y, q0l.z, q0l.w,
                                                 q0h.x, q0h.y, q0h.z, q0h.w};
                    const unsigned int qa1[8] = {q1l.x, q1l.y, q1l.z, q1l.w,
                                                 q1h.x, q1h.y, q1h.z, q1h.w};
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const unsigned int a[4] = {qa0[2 * s], qa1[2 * s], qa0[2 * s + 1],
                                                   qa1[2 * s + 1]};
                        dsv41_tc_mma(sum, a, kw[2 * s], kw[2 * s + 1]);
                    }
                    w0 = wn0;
                    w1 = wn1;
                }
            }
            const unsigned int k0 = warp * 8u + 2u * c, k1 = k0 + 1u;
            const bool v0 = s_ids[k0] >= 0, v1 = s_ids[k1] >= 0;
            logit[g][k0] = v0 ? sum[0] * scale : -INFINITY;
            logit[g][k1] = v1 ? sum[1] * scale : -INFINITY;
            logit[g + 8u][k0] = v0 ? sum[2] * scale : -INFINITY;
            logit[g + 8u][k1] = v1 ? sum[3] * scale : -INFINITY;
        }
        __syncthreads();
        {
            const unsigned int head = t >> 4, sub = t & 15u;
            const unsigned int k0 = sub << 2;
            const float4 lv = *reinterpret_cast<const float4*>(&logit[head][k0]);
            float mx = fmaxf(fmaxf(lv.x, lv.y), fmaxf(lv.z, lv.w));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float before = top[head];
            const float now = fmaxf(before, mx);
            const float sh = (before == -INFINITY || now == -INFINITY) ? 0.0f : expf(before - now);
            if (sub == 0u) {
                shrink[head] = sh;
                top[head] = now;
            }
            const float e0 = (lv.x == -INFINITY) ? 0.0f : expf(lv.x - now);
            const float e1 = (lv.y == -INFINITY) ? 0.0f : expf(lv.y - now);
            const float e2 = (lv.z == -INFINITY) ? 0.0f : expf(lv.z - now);
            const float e3 = (lv.w == -INFINITY) ? 0.0f : expf(lv.w - now);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(e0, e1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(e2, e3);
            uint2 w4;
            w4.x = *reinterpret_cast<const unsigned int*>(&b01);
            w4.y = *reinterpret_cast<const unsigned int*>(&b23);
            *reinterpret_cast<uint2*>(&weight[head][k0]) = w4;
            float sm = (e0 + e1) + (e2 + e3);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            sm += __shfl_xor_sync(0xffffffffu, sm, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            sm += __shfl_xor_sync(0xffffffffu, sm, 1);
            if (sub == 0u) total[head] = total[head] * sh + sm;
        }
        __syncthreads();
        {
            const float s0 = shrink[g], s1 = shrink[g + 8u];
            #pragma unroll
            for (int tile = 0; tile < 8; ++tile) {
                acc[tile][0] *= s0; acc[tile][1] *= s0;
                acc[tile][2] *= s1; acc[tile][3] *= s1;
            }
            const unsigned int lg = lane >> 3, d8 = lane & 7u;
            const unsigned int q_of = d8 >> 1, part = (d8 & 1u) * 8u;
            for (unsigned int chunk = 0; chunk < DSV41_KEYS_PER_STEP / 16; ++chunk) {
                if (!__any_sync(0xffffffffu, s_ids[chunk * 16u + (lane & 15u)] >= 0)) continue;
                const unsigned int matrix = lane >> 3, line = lane & 7u;
                unsigned int a[4];
                dsv41_attn_rows(
                    a, &weight[(matrix & 1u) * 8u + line][chunk * 16u + (matrix >> 1) * 8u]);
                uint4 kv[4];
                #pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const unsigned int kj = chunk * 16u + (unsigned int)k4 * 4u + lg;
                    kv[k4] = dsv41_tc_load8(
                        keys_a, keys_b, s_ids[kj], at_key + kj >= real_split, b_is_fp4,
                        warp * 64u + d8 * 8u);
                }
                #pragma unroll
                for (unsigned int quarter = 0; quarter < 4u; ++quarter) {
                    if (q_of == quarter) {
                        #pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            *(uint4*)&staged[warp][(unsigned int)k4 * 4u + lg][part] = kv[k4];
                        }
                    }
                    __syncwarp();
                    unsigned int b[4];
                    dsv41_attn_columns(
                        b, &staged[warp][(matrix & 1u) * 8u + line][(matrix >> 1) * 8u]);
                    dsv41_tc_mma(acc[quarter * 2u], a, b[0], b[1]);
                    dsv41_tc_mma(acc[quarter * 2u + 1u], a, b[2], b[3]);
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }

    float* rec = records + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * DSV41_SPLIT_REC;
    if (t < DSV41_GROUP) {
        rec[t] = top[t];
        rec[DSV41_GROUP + t] = total[t];
    }
    if (!any_valid) return;
    float* rec_acc = rec + 2u * DSV41_GROUP;
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        const unsigned int hl = g + 8u * which;
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
            rec_acc[(size_t)hl * DSV41_DIM + d] = acc[tile][which * 2];
            rec_acc[(size_t)hl * DSV41_DIM + d + 1u] = acc[tile][which * 2 + 1];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) dsv41_attn_splitk_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ keys_a,
    const unsigned char* __restrict__ keys_b,
    const int* __restrict__ idx,
    float* __restrict__ records,
    unsigned int h,
    unsigned int k,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int query = blockIdx.y / ((h + DSV41_GROUP - 1u) / DSV41_GROUP);
    dsv41_attn_splitk_tc_core(
        q, keys_a, keys_b, idx + (size_t)query * k, records, h, k, split, scale,
        (rope > 0u) ? positions[query] : 0u, freqs, rope);
}

// Multi-sequence Split-K Flash-Decoding (for C=2/4 ragged verify: fills all 48 SMs
// with `splits * r_total` CTAs instead of `r_total` CTAs, and pairs with
// `dsv41_attn_splitk_combine` for fused MXFP8 quantization into `wo_a`).
extern "C" __global__ void __launch_bounds__(256, 3) dsv41_attn_splitk_multi_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* const* __restrict__ keys_a_ptrs,
    const unsigned char* const* __restrict__ keys_b_ptrs,
    const int* __restrict__ idx,
    float* __restrict__ records,
    unsigned int h,
    const unsigned int* __restrict__ row_keys,
    unsigned int idx_stride,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int query = blockIdx.y / ((h + DSV41_GROUP - 1u) / DSV41_GROUP);
    dsv41_attn_splitk_tc_core(
        q, keys_a_ptrs[query], keys_b_ptrs[query], idx + (size_t)query * idx_stride,
        records, h, row_keys[query], split, scale, (rope > 0u) ? positions[query] : 0u,
        freqs, rope);
}

// Merge `splits` Split-K partial records, apply sink + inverse RoPE, write BF16
// `out`, and optionally fuse MXFP8 quantization (`out_q`, `out_sf`) for `wo_a`.
// Grid: (16, groups, 1), Block: 256 (8 warps x 32 dims = 1 MXFP8 scale block/warp).
extern "C" __global__ void __launch_bounds__(256) dsv41_attn_splitk_combine(
    const float* __restrict__ records,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int h,
    unsigned int splits,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int groups = (h + DSV41_GROUP - 1u) / DSV41_GROUP;
    const unsigned int query = blockIdx.y / groups, first = (blockIdx.y % groups) * DSV41_GROUP;
    const unsigned int valid = min((unsigned int)DSV41_GROUP, h - first);
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int d = blockIdx.x * 32u + lane;
    const unsigned int turned = DSV41_DIM - rope;
    const bool do_rot = (rope > 0u && d >= turned);
    const float angle = do_rot ? (float)positions[query] * freqs[(d - turned) >> 1] : 0.0f;
    const float* base_rec = records + (size_t)blockIdx.y * splits * DSV41_SPLIT_REC;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned int hl = warp + 8u * half;
        if (hl >= valid) continue;
        const float sk = sink[first + hl];
        float m_max = sk;
        for (unsigned int s = 0u; s < splits; ++s) {
            const float ts = base_rec[(size_t)s * DSV41_SPLIT_REC + hl];
            if (ts > m_max) m_max = ts;
        }
        float denom = expf(sk - m_max);
        float acc_v = 0.0f;
        for (unsigned int s = 0u; s < splits; ++s) {
            const float* r = base_rec + (size_t)s * DSV41_SPLIT_REC;
            const float tot = r[DSV41_GROUP + hl];
            if (tot > 0.0f) {
                const float w = expf(r[hl] - m_max);
                denom += tot * w;
                acc_v += r[2u * DSV41_GROUP + (size_t)hl * DSV41_DIM + d] * w;
            }
        }
        float v = dsv41_bf16(acc_v / denom);
        if (do_rot) {
            const float peer = __shfl_xor_sync(0xffffffffu, v, 1);
            const float v0 = (lane & 1u) == 0u ? v : peer;
            const float v1 = (lane & 1u) == 0u ? peer : v;
            float re, im;
            dsv41_rotate_pair(v0, v1, angle, true, re, im);
            v = (lane & 1u) == 0u ? re : im;
        }
        const __nv_bfloat16 bf = __float2bfloat16(v);
        const size_t out_head = (size_t)query * h + first + hl;
        if (out_q) {
            const float qv = __bfloat162float(bf);
            float amax = fabsf(qv);
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
            const float inv_s = dsv41_fp8_inv_scale(sf_byte);
            out_q[out_head * DSV41_DIM + d] = (unsigned char)__nv_cvt_float_to_fp8(
                qv * inv_s, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0u) {
                out_sf[out_head * 16u + blockIdx.x] = sf_byte;
            }
        } else {
            out[out_head * DSV41_DIM + d] = bf;
        }
    }
}

// ---------------------------------------------------------------------------
// Native 24-head single-KV-sweep Tensor-Core Attention (`h24`) for TP=3
// Ranks 1 & 2 (which hold 24 heads = 3 groups of 8):
//   Eliminates the 2x KV DRAM reads & 2x FP4 KV dequants caused by
//   `ceil(24 / 16) = 2` CTAs per query in `h16` (16 + 8 real + 8 wasted),
//   halves Split-K combine CTAs with 100% warp utilization (8 warps x 3 = 24),
//   and natively supports optional TP=3 `QTAIL` split `q` + `q_tail` buffers
//   with zero scatter kernel. 100% bit-exact to `h16` MMA order.
// ---------------------------------------------------------------------------
#define DSV41_GROUP24 24u
#define DSV41_SPLIT_REC_H24 (DSV41_GROUP24 * (DSV41_DIM + 2u))

// Like `dsv41_tc_mma`, keeping only MMA rows 0..7 (`d0, d1`) to save 16 regs/thread
// for the 3rd group of 8 heads (heads 16..23) in `h24`.
static __device__ __forceinline__ void dsv41_tc_mma_top8(
    float& d0, float& d1, const unsigned int* a, unsigned int b0, unsigned int b1) {
    float z2 = 0.0f, z3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(z2), "+f"(z3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Load 24 heads of `q` (optionally split across `q` [0..q_local_heads] and
// `q_tail` [q_local_heads..24] for TP=3 QTAIL) into `qs[24 * 64]` and apply RoPE.
static __device__ __forceinline__ void dsv41_h24_load_and_rope_q(
    uint4* qs,
    float* top,
    float* total,
    const __nv_bfloat16* q,
    const __nv_bfloat16* q_tail,
    unsigned int q_local_heads,
    unsigned int query,
    unsigned int q_pos,
    const float* freqs,
    unsigned int rope,
    unsigned int t) {
    const unsigned int tail_h = DSV41_GROUP24 - q_local_heads;
    for (unsigned int i = t; i < DSV41_GROUP24 * (DSV41_DIM / 8u); i += 256u) {
        const unsigned int hd = i >> 6;
        const unsigned int v8 = i & 63u;
        if (q_tail != nullptr && hd >= q_local_heads) {
            const unsigned int th = hd - q_local_heads;
            qs[i] = reinterpret_cast<const uint4*>(
                q_tail + ((size_t)query * tail_h + th) * DSV41_DIM)[v8];
        } else {
            qs[i] = reinterpret_cast<const uint4*>(
                q + ((size_t)query * q_local_heads + hd) * DSV41_DIM)[v8];
        }
    }
    if (t < DSV41_GROUP24) {
        top[t] = -INFINITY;
        total[t] = 0.0f;
    }
    __syncthreads();
    __nv_bfloat16* qb = (__nv_bfloat16*)qs;
    const unsigned int pairs = rope / 2u, turned = DSV41_DIM - rope;
    for (unsigned int i = t; i < DSV41_GROUP24 * pairs; i += 256u) {
        __nv_bfloat16* pair = qb + (size_t)(i / pairs) * DSV41_DIM + turned + 2u * (i % pairs);
        float re, im;
        dsv41_rotate_pair(__bfloat162float(pair[0]), __bfloat162float(pair[1]),
                          (float)q_pos * freqs[i % pairs], false, re, im);
        pair[0] = __float2bfloat16(re);
        pair[1] = __float2bfloat16(im);
    }
    __syncthreads();
}

// One 64-key online-softmax FlashAttention step for 24 heads reading every key ONCE.
static __device__ __forceinline__ void dsv41_h24_step(
    const uint4* qs,
    const __nv_bfloat16* keys_a,
    const unsigned char* keys_b,
    const int* s_ids,
    unsigned int at_key,
    unsigned int real_split,
    bool b_is_fp4,
    float scale,
    float (&logit)[DSV41_GROUP24][DSV41_KEYS_PER_STEP],
    unsigned short (&weight)[DSV41_GROUP24][DSV41_KEYS_PER_STEP],
    float* top,
    float* shrink,
    float* total,
    float (&acc01)[8][4],
    float (&acc2)[8][2],
    unsigned int t,
    unsigned int warp,
    unsigned int lane,
    unsigned int g,
    unsigned int c) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    unsigned short (*staged)[16][16] = (unsigned short (*)[16][16])logit;
    // 1. Logits: each warp loads 8 unique keys ONCE and multiplies all 24 heads!
    {
        const unsigned int j = warp * 8u + g;
        const int id = s_ids[j];
        const bool is_b = (at_key + j >= real_split);
        float sum01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sum2_0 = 0.0f, sum2_1 = 0.0f;
        if (__any_sync(0xffffffffu, id >= 0)) {
            uint4 w0, w1;
            dsv41_tc_load16(keys_a, keys_b, id, is_b, b_is_fp4, 16u * c, w0, w1);
            #pragma unroll 2
            for (unsigned int chunk = 0u; chunk < DSV41_DIM / 64u; ++chunk) {
                uint4 wn0 = zero, wn1 = zero;
                if (chunk + 1u < DSV41_DIM / 64u && id >= 0) {
                    dsv41_tc_load16(
                        keys_a, keys_b, id, is_b, b_is_fp4, (chunk + 1u) * 64u + 16u * c, wn0, wn1);
                }
                const unsigned int at = chunk * 64u + 16u * c;
                const unsigned int kw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const uint4* q0 = qs + (size_t)g * (DSV41_DIM / 8u) + at / 8u;
                const uint4* q1 = qs + (size_t)(g + 8u) * (DSV41_DIM / 8u) + at / 8u;
                const uint4* q2 = qs + (size_t)(g + 16u) * (DSV41_DIM / 8u) + at / 8u;
                const uint4 q0l = q0[0], q0h = q0[1];
                const uint4 q1l = q1[0], q1h = q1[1];
                const uint4 q2l = q2[0], q2h = q2[1];
                const unsigned int qa0[8] = {q0l.x, q0l.y, q0l.z, q0l.w, q0h.x, q0h.y, q0h.z, q0h.w};
                const unsigned int qa1[8] = {q1l.x, q1l.y, q1l.z, q1l.w, q1h.x, q1h.y, q1h.z, q1h.w};
                const unsigned int qa2[8] = {q2l.x, q2l.y, q2l.z, q2l.w, q2h.x, q2h.y, q2h.z, q2h.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const unsigned int a01[4] = {qa0[2 * s], qa1[2 * s], qa0[2 * s + 1], qa1[2 * s + 1]};
                    dsv41_tc_mma(sum01, a01, kw[2 * s], kw[2 * s + 1]);
                    const unsigned int a2[4] = {qa2[2 * s], 0u, qa2[2 * s + 1], 0u};
                    dsv41_tc_mma_top8(sum2_0, sum2_1, a2, kw[2 * s], kw[2 * s + 1]);
                }
                w0 = wn0;
                w1 = wn1;
            }
        }
        const unsigned int k0 = warp * 8u + 2u * c, k1 = k0 + 1u;
        const bool v0 = s_ids[k0] >= 0, v1 = s_ids[k1] >= 0;
        logit[g][k0] = v0 ? sum01[0] * scale : -INFINITY;
        logit[g][k1] = v1 ? sum01[1] * scale : -INFINITY;
        logit[g + 8u][k0] = v0 ? sum01[2] * scale : -INFINITY;
        logit[g + 8u][k1] = v1 ? sum01[3] * scale : -INFINITY;
        logit[g + 16u][k0] = v0 ? sum2_0 * scale : -INFINITY;
        logit[g + 16u][k1] = v1 ? sum2_1 * scale : -INFINITY;
    }
    __syncthreads();
    // 2. Online softmax over all 24 heads: pass 0 = heads 0..15 (8 warps), pass 1 = heads 16..23 (4 warps).
    {
        auto softmax_head = [&](unsigned int head, unsigned int sub) {
            const unsigned int k0 = sub << 2;
            const float4 lv = *reinterpret_cast<const float4*>(&logit[head][k0]);
            float mx = fmaxf(fmaxf(lv.x, lv.y), fmaxf(lv.z, lv.w));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float before = top[head];
            const float now = fmaxf(before, mx);
            const float sh = (before == -INFINITY || now == -INFINITY) ? 0.0f : expf(before - now);
            if (sub == 0u) {
                shrink[head] = sh;
                top[head] = now;
            }
            const float e0 = (lv.x == -INFINITY) ? 0.0f : expf(lv.x - now);
            const float e1 = (lv.y == -INFINITY) ? 0.0f : expf(lv.y - now);
            const float e2 = (lv.z == -INFINITY) ? 0.0f : expf(lv.z - now);
            const float e3 = (lv.w == -INFINITY) ? 0.0f : expf(lv.w - now);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(e0, e1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(e2, e3);
            uint2 w4;
            w4.x = *reinterpret_cast<const unsigned int*>(&b01);
            w4.y = *reinterpret_cast<const unsigned int*>(&b23);
            *reinterpret_cast<uint2*>(&weight[head][k0]) = w4;
            float sm = (e0 + e1) + (e2 + e3);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            sm += __shfl_xor_sync(0xffffffffu, sm, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            sm += __shfl_xor_sync(0xffffffffu, sm, 1);
            if (sub == 0u) total[head] = total[head] * sh + sm;
        };
        softmax_head(t >> 4, t & 15u);
        if (t < 128u) {
            softmax_head(16u + (t >> 4), t & 15u);
        }
    }
    __syncthreads();
    // 3. Output (P @ V): each warp loads & stages its 64 dims of 16 keys ONCE for all 24 heads!
    {
        const float s0 = shrink[g], s1 = shrink[g + 8u], s2 = shrink[g + 16u];
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            acc01[tile][0] *= s0; acc01[tile][1] *= s0;
            acc01[tile][2] *= s1; acc01[tile][3] *= s1;
            acc2[tile][0] *= s2;  acc2[tile][1] *= s2;
        }
        const unsigned int lg = lane >> 3, d8 = lane & 7u;
        const unsigned int q_of = d8 >> 1, part = (d8 & 1u) * 8u;
        for (unsigned int chunk = 0u; chunk < DSV41_KEYS_PER_STEP / 16u; ++chunk) {
            if (!__any_sync(0xffffffffu, s_ids[chunk * 16u + (lane & 15u)] >= 0)) continue;
            const unsigned int matrix = lane >> 3, line = lane & 7u;
            unsigned int a01[4], a2[4];
            dsv41_attn_rows(
                a01, &weight[(matrix & 1u) * 8u + line][chunk * 16u + (matrix >> 1) * 8u]);
            dsv41_attn_rows(
                a2, &weight[16u + line][chunk * 16u + (matrix >> 1) * 8u]);
            uint4 kv[4];
            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                const unsigned int kj = chunk * 16u + (unsigned int)k4 * 4u + lg;
                kv[k4] = dsv41_tc_load8(
                    keys_a, keys_b, s_ids[kj], at_key + kj >= real_split, b_is_fp4,
                    warp * 64u + d8 * 8u);
            }
            #pragma unroll
            for (unsigned int quarter = 0u; quarter < 4u; ++quarter) {
                if (q_of == quarter) {
                    #pragma unroll
                    for (int k4 = 0; k4 < 4; ++k4) {
                        *(uint4*)&staged[warp][(unsigned int)k4 * 4u + lg][part] = kv[k4];
                    }
                }
                __syncwarp();
                unsigned int b[4];
                dsv41_attn_columns(
                    b, &staged[warp][(matrix & 1u) * 8u + line][(matrix >> 1) * 8u]);
                dsv41_tc_mma(acc01[quarter * 2u], a01, b[0], b[1]);
                dsv41_tc_mma(acc01[quarter * 2u + 1u], a01, b[2], b[3]);
                dsv41_tc_mma_top8(acc2[quarter * 2u][0], acc2[quarter * 2u][1], a2, b[0], b[1]);
                dsv41_tc_mma_top8(
                    acc2[quarter * 2u + 1u][0], acc2[quarter * 2u + 1u][1], a2, b[2], b[3]);
                __syncwarp();
            }
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void dsv41_attn_splitk_tc_h24_core(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_tail,
    unsigned int q_local_heads,
    const __nv_bfloat16* keys_a,
    const unsigned char* keys_b,
    const int* ids,
    float* __restrict__ records,
    unsigned int query,
    unsigned int k,
    unsigned int split,
    float scale,
    unsigned int q_pos,
    const float* __restrict__ freqs,
    unsigned int rope) {
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    const unsigned int t = threadIdx.x, warp = t / 32u, lane = t % 32u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    __shared__ uint4 qs[DSV41_GROUP24 * DSV41_DIM / 8u];
    __shared__ __align__(16) float logit[DSV41_GROUP24][DSV41_KEYS_PER_STEP];
    __shared__ __align__(16) unsigned short weight[DSV41_GROUP24][DSV41_KEYS_PER_STEP];
    __shared__ float top[DSV41_GROUP24];
    __shared__ float shrink[DSV41_GROUP24];
    __shared__ float total[DSV41_GROUP24];
    __shared__ int s_ids[DSV41_KEYS_PER_STEP];

    dsv41_h24_load_and_rope_q(
        qs, top, total, q, q_tail, q_local_heads, query, q_pos, freqs, rope, t);

    const unsigned int steps = dsv41_tc_steps(k);
    float acc01[8][4];
    float acc2[8][2];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        acc01[tile][0] = acc01[tile][1] = acc01[tile][2] = acc01[tile][3] = 0.0f;
        acc2[tile][0] = acc2[tile][1] = 0.0f;
    }

    bool any_valid = false;
    for (unsigned int step = blockIdx.x; step < steps; step += gridDim.x) {
        const unsigned int at_key = step * DSV41_KEYS_PER_STEP;
        if (t < DSV41_KEYS_PER_STEP) {
            s_ids[t] = (at_key + t < k) ? ids[at_key + t] : -1;
        }
        if (!__syncthreads_or(t < DSV41_KEYS_PER_STEP && s_ids[t] >= 0)) {
            continue;
        }
        any_valid = true;
        dsv41_h24_step(
            qs, keys_a, keys_b, s_ids, at_key, real_split, b_is_fp4, scale,
            logit, weight, top, shrink, total, acc01, acc2, t, warp, lane, g, c);
    }

    float* rec = records + ((size_t)query * gridDim.x + blockIdx.x) * DSV41_SPLIT_REC_H24;
    if (t < DSV41_GROUP24) {
        rec[t] = top[t];
        rec[DSV41_GROUP24 + t] = total[t];
    }
    if (!any_valid) return;
    float* rec_acc = rec + 2u * DSV41_GROUP24;
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
        rec_acc[(size_t)g * DSV41_DIM + d] = acc01[tile][0];
        rec_acc[(size_t)g * DSV41_DIM + d + 1u] = acc01[tile][1];
        rec_acc[(size_t)(g + 8u) * DSV41_DIM + d] = acc01[tile][2];
        rec_acc[(size_t)(g + 8u) * DSV41_DIM + d + 1u] = acc01[tile][3];
        rec_acc[(size_t)(g + 16u) * DSV41_DIM + d] = acc2[tile][0];
        rec_acc[(size_t)(g + 16u) * DSV41_DIM + d + 1u] = acc2[tile][1];
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attn_splitk_tc_h24(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_tail,
    unsigned int q_local_heads,
    const __nv_bfloat16* __restrict__ keys_a,
    const unsigned char* __restrict__ keys_b,
    const int* __restrict__ idx,
    float* __restrict__ records,
    unsigned int k,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int query = blockIdx.y;
    dsv41_attn_splitk_tc_h24_core(
        q, q_tail, q_local_heads, keys_a, keys_b, idx + (size_t)query * k, records, query, k, split,
        scale, (rope > 0u) ? positions[query] : 0u, freqs, rope);
}

extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attn_splitk_multi_tc_h24(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_tail,
    unsigned int q_local_heads,
    const __nv_bfloat16* const* __restrict__ keys_a_ptrs,
    const unsigned char* const* __restrict__ keys_b_ptrs,
    const int* __restrict__ idx,
    float* __restrict__ records,
    const unsigned int* __restrict__ row_keys,
    unsigned int idx_stride,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int query = blockIdx.y;
    dsv41_attn_splitk_tc_h24_core(
        q, q_tail, q_local_heads, keys_a_ptrs[query], keys_b_ptrs[query],
        idx + (size_t)query * idx_stride, records, query, row_keys[query], split, scale,
        (rope > 0u) ? positions[query] : 0u, freqs, rope);
}

// Grid: (16, queries, 1), Block: 256 (8 warps x 3 thirds = 24 heads at 100% warp utilization).
extern "C" __global__ void __launch_bounds__(256) dsv41_attn_splitk_combine_h24(
    const float* __restrict__ records,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int splits,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int query = blockIdx.y;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int d = blockIdx.x * 32u + lane;
    const unsigned int turned = DSV41_DIM - rope;
    const bool do_rot = (rope > 0u && d >= turned);
    const float angle = do_rot ? (float)positions[query] * freqs[(d - turned) >> 1] : 0.0f;
    const float* base_rec = records + (size_t)query * splits * DSV41_SPLIT_REC_H24;

    #pragma unroll
    for (int third = 0; third < 3; ++third) {
        const unsigned int hl = warp + 8u * (unsigned int)third;
        const float sk = sink[hl];
        float m_max = sk;
        for (unsigned int s = 0u; s < splits; ++s) {
            const float ts = base_rec[(size_t)s * DSV41_SPLIT_REC_H24 + hl];
            if (ts > m_max) m_max = ts;
        }
        float denom = expf(sk - m_max);
        float acc_v = 0.0f;
        for (unsigned int s = 0u; s < splits; ++s) {
            const float* r = base_rec + (size_t)s * DSV41_SPLIT_REC_H24;
            const float tot = r[DSV41_GROUP24 + hl];
            if (tot > 0.0f) {
                const float w = expf(r[hl] - m_max);
                denom += tot * w;
                acc_v += r[2u * DSV41_GROUP24 + (size_t)hl * DSV41_DIM + d] * w;
            }
        }
        float v = dsv41_bf16(acc_v / denom);
        if (do_rot) {
            const float peer = __shfl_xor_sync(0xffffffffu, v, 1);
            const float v0 = (lane & 1u) == 0u ? v : peer;
            const float v1 = (lane & 1u) == 0u ? peer : v;
            float re, im;
            dsv41_rotate_pair(v0, v1, angle, true, re, im);
            v = (lane & 1u) == 0u ? re : im;
        }
        const __nv_bfloat16 bf = __float2bfloat16(v);
        const size_t out_head = (size_t)query * DSV41_GROUP24 + hl;
        if (out_q) {
            const float qv = __bfloat162float(bf);
            float amax = fabsf(qv);
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
            const float inv_s = dsv41_fp8_inv_scale(sf_byte);
            out_q[out_head * DSV41_DIM + d] = (unsigned char)__nv_cvt_float_to_fp8(
                qv * inv_s, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0u) {
                out_sf[out_head * 16u + blockIdx.x] = sf_byte;
            }
        } else {
            out[out_head * DSV41_DIM + d] = bf;
        }
    }
}

// Single-pass 24-head batch attention for TP=3 prefill (L20..L39): 1 CTA/query
// cuts decoder-layer KV reads & FP4 unpacks in HALF on Ranks 1 & 2!
// Grid: (queries, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attn_batch_tc_h24(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ keys_a,
    const unsigned char* __restrict__ keys_b,
    const int* __restrict__ idx,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned int k,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope,
    unsigned char* __restrict__ codes,
    unsigned long long code_stride,
    unsigned char* __restrict__ sfs,
    unsigned long long sf_stride,
    unsigned int group_heads,
    unsigned int inner_pad) {
    const unsigned int query = blockIdx.x;
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    const unsigned int t = threadIdx.x, warp = t / 32u, lane = t % 32u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    __shared__ uint4 qs[DSV41_GROUP24 * DSV41_DIM / 8u];
    __shared__ __align__(16) float logit[DSV41_GROUP24][DSV41_KEYS_PER_STEP];
    __shared__ __align__(16) unsigned short weight[DSV41_GROUP24][DSV41_KEYS_PER_STEP];
    __shared__ float top[DSV41_GROUP24];
    __shared__ float shrink[DSV41_GROUP24];
    __shared__ float total[DSV41_GROUP24];
    __shared__ int s_ids[DSV41_KEYS_PER_STEP];

    const unsigned int q_pos = (rope > 0u) ? positions[query] : 0u;
    dsv41_h24_load_and_rope_q(
        qs, top, total, q, nullptr, DSV41_GROUP24, query, q_pos, freqs, rope, t);

    const int* ids = idx + (size_t)query * k;
    const unsigned int steps = dsv41_tc_steps(k);
    float acc01[8][4];
    float acc2[8][2];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        acc01[tile][0] = acc01[tile][1] = acc01[tile][2] = acc01[tile][3] = 0.0f;
        acc2[tile][0] = acc2[tile][1] = 0.0f;
    }

    for (unsigned int step = 0u; step < steps; ++step) {
        const unsigned int at_key = step * DSV41_KEYS_PER_STEP;
        if (t < DSV41_KEYS_PER_STEP) {
            s_ids[t] = (at_key + t < k) ? ids[at_key + t] : -1;
        }
        if (!__syncthreads_or(t < DSV41_KEYS_PER_STEP && s_ids[t] >= 0)) {
            continue;
        }
        dsv41_h24_step(
            qs, keys_a, keys_b, s_ids, at_key, real_split, b_is_fp4, scale,
            logit, weight, top, shrink, total, acc01, acc2, t, warp, lane, g, c);
    }

    if (t < DSV41_GROUP24) total[t] = total[t] + expf(sink[t] - top[t]);
    __syncthreads();
    const unsigned int turned = DSV41_DIM - rope;
    if (codes != nullptr) {
        #pragma unroll
        for (int which = 0; which < 3; ++which) {
            const unsigned int head = g + 8u * (unsigned int)which;
            const unsigned int group = head / group_heads, in_group = head % group_heads;
            const float denominator = total[head];
            unsigned char* row =
                codes + group * code_stride + ((size_t)query * group_heads + in_group) * DSV41_DIM;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float x[8];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int tile = half * 4 + i;
                    const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
                    const float r0 = (which < 2) ? acc01[tile][which * 2] : acc2[tile][0];
                    const float r1 = (which < 2) ? acc01[tile][which * 2 + 1] : acc2[tile][1];
                    float v0 = dsv41_bf16(r0 / denominator);
                    float v1 = dsv41_bf16(r1 / denominator);
                    if (d >= turned)
                        dsv41_rotate_pair(v0, v1, (float)q_pos * freqs[(d - turned) / 2u],
                                          true, v0, v1);
                    x[2 * i] = __bfloat162float(__float2bfloat16(v0));
                    x[2 * i + 1] = __bfloat162float(__float2bfloat16(v1));
                    amax = fmaxf(amax, fmaxf(fabsf(x[2 * i]), fabsf(x[2 * i + 1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const float sc_v = dsv41_fp8_scale(amax);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned int d = (warp * 8u + half * 4 + i) * 8u + 2u * c;
                    unsigned int pair = 0u;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float scaled = fminf(fmaxf(x[2 * i + j] / sc_v, -448.0f), 448.0f);
                        pair |= (unsigned int)(unsigned char)__nv_cvt_float_to_fp8(
                                    dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3)
                                << (8 * j);
                    }
                    *(unsigned short*)(row + d) = (unsigned short)pair;
                }
                if (c == 0u) {
                    const unsigned int blocks = group_heads * (DSV41_DIM / 32u);
                    const unsigned int block = in_group * (DSV41_DIM / 32u) + warp * 2u + half;
                    unsigned char* sf = sfs + group * sf_stride;
                    sf[mx_sf_offset(query, block, inner_pad)] =
                        (unsigned char)(dsv41_exponent(sc_v) + 127);
                    if (block + 1u == blocks) mx_sf_zero_pad(sf, query, blocks, inner_pad);
                }
            }
        }
        return;
    }
    #pragma unroll
    for (int which = 0; which < 3; ++which) {
        const unsigned int head = g + 8u * (unsigned int)which;
        const float denominator = total[head];
        __nv_bfloat16* o = out + ((size_t)query * DSV41_GROUP24 + head) * DSV41_DIM;
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
            const float r0 = (which < 2) ? acc01[tile][which * 2] : acc2[tile][0];
            const float r1 = (which < 2) ? acc01[tile][which * 2 + 1] : acc2[tile][1];
            float v0 = dsv41_bf16(r0 / denominator);
            float v1 = dsv41_bf16(r1 / denominator);
            if (d >= turned)
                dsv41_rotate_pair(v0, v1, (float)q_pos * freqs[(d - turned) / 2u], true, v0, v1);
            o[d] = __float2bfloat16(v0);
            o[d + 1] = __float2bfloat16(v1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attn_batch_multi_tc_h24(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_tail,
    unsigned int q_local_heads,
    const unsigned long long* __restrict__ keys_a_ptrs,
    const unsigned long long* __restrict__ keys_b_ptrs,
    const int* __restrict__ idx,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    const unsigned int* __restrict__ row_keys,
    unsigned int idx_stride,
    unsigned int split,
    float scale,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rope) {
    atlas_pdl_enter_serial();
    const unsigned int query = blockIdx.y;
    const __nv_bfloat16* keys_a = reinterpret_cast<const __nv_bfloat16*>(keys_a_ptrs[query]);
    const unsigned char* keys_b = reinterpret_cast<const unsigned char*>(keys_b_ptrs[query]);
    const unsigned int k = row_keys[query];
    const unsigned int q_pos = (rope > 0u) ? positions[query] : 0u;
    const bool b_is_fp4 = (split & DSV41_SPLIT_BF16_BIT) == 0u;
    const unsigned int real_split = split & 0x7FFFFFFFu;
    const unsigned int t = threadIdx.x, warp = t / 32u, lane = t % 32u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    __shared__ uint4 qs[DSV41_GROUP24 * DSV41_DIM / 8u];
    __shared__ __align__(16) float logit[DSV41_GROUP24][DSV41_KEYS_PER_STEP];
    __shared__ __align__(16) unsigned short weight[DSV41_GROUP24][DSV41_KEYS_PER_STEP];
    __shared__ float top[DSV41_GROUP24];
    __shared__ float shrink[DSV41_GROUP24];
    __shared__ float total[DSV41_GROUP24];
    __shared__ int s_ids[DSV41_KEYS_PER_STEP];

    dsv41_h24_load_and_rope_q(
        qs, top, total, q, q_tail, q_local_heads, query, q_pos, freqs, rope, t);

    const int* ids = idx + (size_t)query * idx_stride;
    const unsigned int steps = dsv41_tc_steps(k);
    float acc01[8][4];
    float acc2[8][2];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        acc01[tile][0] = acc01[tile][1] = acc01[tile][2] = acc01[tile][3] = 0.0f;
        acc2[tile][0] = acc2[tile][1] = 0.0f;
    }

    for (unsigned int step = 0u; step < steps; ++step) {
        const unsigned int at_key = step * DSV41_KEYS_PER_STEP;
        if (t < DSV41_KEYS_PER_STEP) {
            s_ids[t] = (at_key + t < k) ? ids[at_key + t] : -1;
        }
        if (!__syncthreads_or(t < DSV41_KEYS_PER_STEP && s_ids[t] >= 0)) {
            continue;
        }
        dsv41_h24_step(
            qs, keys_a, keys_b, s_ids, at_key, real_split, b_is_fp4, scale,
            logit, weight, top, shrink, total, acc01, acc2, t, warp, lane, g, c);
    }

    if (t < DSV41_GROUP24) total[t] = total[t] + expf(sink[t] - top[t]);
    __syncthreads();
    const unsigned int turned = DSV41_DIM - rope;
    #pragma unroll
    for (int which = 0; which < 3; ++which) {
        const unsigned int head = g + 8u * (unsigned int)which;
        const float denominator = total[head];
        __nv_bfloat16* o = out + ((size_t)query * DSV41_GROUP24 + head) * DSV41_DIM;
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            const unsigned int d = (warp * 8u + tile) * 8u + 2u * c;
            const float r0 = (which < 2) ? acc01[tile][which * 2] : acc2[tile][0];
            const float r1 = (which < 2) ? acc01[tile][which * 2 + 1] : acc2[tile][1];
            float v0 = dsv41_bf16(r0 / denominator);
            float v1 = dsv41_bf16(r1 / denominator);
            if (d >= turned)
                dsv41_rotate_pair(v0, v1, (float)q_pos * freqs[(d - turned) / 2u], true, v0, v1);
            o[d] = __float2bfloat16(v0);
            o[d + 1] = __float2bfloat16(v1);
        }
    }
}
