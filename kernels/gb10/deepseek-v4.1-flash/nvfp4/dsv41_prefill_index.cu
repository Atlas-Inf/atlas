// SPDX-License-Identifier: AGPL-3.0-only
//
// Fast Blackwell sm_121a native MXFP4 (m16n8k64) fused prefill indexer for
// DeepSeek-V4.1-Flash:
//   1. `dsv41_pack_index_keys_fp4`: packs [groups, 128] BF16 index keys into
//      16B-aligned SoA MXFP4 (`data [groups, 64]`, `scales [groups, 4]`) with
//      optional in-place BF16 QDQ writeback.
//   2. `dsv41_pack_index_q_fp4`: packs [rows, 32, 128] BF16 index queries into
//      `q_data [rows, 32*64]` + `q_scales [rows, 32*4]` (one CTA per query).
//   3. `dsv41_index_mxf4_prefill`: 426-TFLOPS native `kind::mxf4` m16n8k64 fused
//      scoring + in-SMEM Top-512 selection (`Q_BLK = 4`, 4 warps x 1 query/warp,
//      128T, 27,648 B SMEM -> 3 CTAs/SM, 0 spills, ZERO `scores_f32` DRAM!),
//      optional 8-key `block_max` emission for `Candidates::Source` (L20), and
//      fast `flags` block-skipping for `Candidates::Reader` (L24/L30/L36).
//   4. `dsv41_index_candidates_bmax`: selects the `keep` best blocks directly from
//      the compact `[rows, flag_cols]` u16 `block_max` table (< 1 ms).

#include <cuda_bf16.h>
#include <stdint.h>

#include "dsv41_common.cuh"

#define PI_HEADS 32u
#define PI_DIM 128u
#define PI_TOPK 512u
#define PI_Q_BLK 4u
#define PI_PER_Q_CND 256u
// Dynamic SMEM for Q_BLK=4, PER_Q_CND=256:
//   [0     ..  8192) : smK_val[2][64][4] uint4 (8,192 B)
//   [8192  ..  8704) : smK_sc[2][64]     u32   (  512 B)
//   [8704  .. 12800) : sm_top_k[4][512]  u16   (4,096 B)
//   [12800 .. 20992) : sm_top_i[4][512]  i32   (8,192 B)
//   [20992 .. 23040) : sm_cnd_k[4][256]  u16   (2,048 B)
//   [23040 .. 27136) : sm_cnd_i[4][256]  i32   (4,096 B)
// Total = 27,136 B (align 27,648 B -> 3 CTAs/SM on GB10 99 KiB SMEM!).
#define PI_SHARED_BYTES 27648u

static __device__ __forceinline__ float pi_bf16(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// Ordered 16-bit key matching `dsv41_score_key` in `dsv41_choose.cu` bit-for-bit.
static __device__ __forceinline__ unsigned short pi_score_key(float partial) {
    unsigned int u = __bfloat16_as_ushort(__float2bfloat16(partial));
    if (u == 0x8000u) u = 0u;
    return (unsigned short)((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u));
}

// Safe FP32 lower bound for a 16-bit ordered BF16 key (never prunes any score
// whose BF16 rounding is >= `sk`).
static __device__ __forceinline__ float pi_key_to_f32_floor(unsigned short sk) {
    if (sk == 0u) return -1e38f;
    const unsigned int u = (sk & 0x8000u) ? (sk & 0x7FFFu) : ((~sk) & 0xFFFFu);
    const float v = __bfloat162float(__ushort_as_bfloat16((unsigned short)u));
    return v - fabsf(v) * 0.01f - 1e-6f;
}

// Exact DeepSeek-V4.1 `Fp4Scale::PowerOfTwoPer32` UE8M0 scale byte matching
// `dsv41_pow2_ceil(fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f))` in `dsv41_cache.cu`.
static __device__ __forceinline__ unsigned char pi_ue8m0_from_amax(float amax) {
    const float q = fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
    const unsigned int bits = __float_as_uint(q);
    int exp = (int)((bits >> 23) & 0xffu);
    if ((bits & 0x7fffffu) != 0u && exp < 254) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return (unsigned char)exp;
}

static __device__ __forceinline__ float pi_ue8m0_to_float(unsigned char s) {
    return __uint_as_float((unsigned int)s << 23);
}

static __device__ __forceinline__ float pi_ue8m0_to_inv(unsigned char s) {
    const unsigned int inv_e = (s >= 254u) ? 1u : (254u - (unsigned int)s);
    return __uint_as_float(inv_e << 23);
}

// Exact round-to-nearest-even E2M1 nibble matching `dsv41_round_fp4` in `dsv41_common.cuh`.
static __device__ __forceinline__ unsigned char pi_encode_fp4_nibble(float x) {
    const unsigned char sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    unsigned char mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return (unsigned char)(sign | mag);
}

static __device__ __forceinline__ float pi_decode_fp4_nibble(unsigned char nib) {
    const float mag_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag_lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static __device__ __forceinline__ void pi_cp16(unsigned int smem_addr, const void* gptr) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                 :: "r"(smem_addr), "l"(gptr) : "memory");
}

static __device__ __forceinline__ void pi_cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

static __device__ __forceinline__ void pi_cp_wait0() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

static __device__ __forceinline__ void pi_mma_mxf4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((unsigned short)0), "h"((unsigned short)0),
          "r"(sfb), "h"((unsigned short)0), "h"((unsigned short)0));
}

// ---------------------------------------------------------------------------
// 1. Pack [groups, 128] BF16 -> SoA [groups, 64] data + [groups, 4] scales
//    Grid: (ceil(groups * 4 / 256), 1, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) dsv41_pack_index_keys_fp4(
    __nv_bfloat16* __restrict__ bf16_keys,
    unsigned char* __restrict__ data_out,
    unsigned char* __restrict__ scales_out,
    unsigned int groups,
    unsigned int write_qdq) {
    atlas_pdl_enter();
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total_blks = (size_t)groups * 4ull;
    if (tid >= total_blks) return;
    const size_t g = tid >> 2;
    const unsigned int blk = (unsigned int)(tid & 3u);
    __nv_bfloat16* p = bf16_keys + g * PI_DIM + blk * 32u;

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __bfloat162float(p[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const unsigned char sc_u8 = pi_ue8m0_from_amax(amax);
    const float inv_sc = pi_ue8m0_to_inv(sc_u8);
    unsigned char pk[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned char n0 = pi_encode_fp4_nibble(vals[2 * i] * inv_sc);
        const unsigned char n1 = pi_encode_fp4_nibble(vals[2 * i + 1] * inv_sc);
        pk[i] = (unsigned char)(n0 | (n1 << 4));
    }
    *reinterpret_cast<uint4*>(data_out + g * 64ull + blk * 16u) = *reinterpret_cast<const uint4*>(pk);
    scales_out[g * 4ull + blk] = sc_u8;

    if (write_qdq) {
        const float sc = pi_ue8m0_to_float(sc_u8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p[2 * i] = __float2bfloat16(pi_decode_fp4_nibble(pk[i] & 15u) * sc);
            p[2 * i + 1] = __float2bfloat16(pi_decode_fp4_nibble(pk[i] >> 4) * sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Pack [rows, 32, 128] BF16 queries -> [rows, 32*64] data + [rows, 32*4] scales
//    Grid: (rows, 1, 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) dsv41_pack_index_q_fp4(
    const __nv_bfloat16* __restrict__ q_bf16,
    unsigned char* __restrict__ q_data,
    unsigned char* __restrict__ q_scales,
    unsigned int rows) {
    atlas_pdl_enter();
    const unsigned int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int h = tid >> 2;
    const unsigned int blk = tid & 3u;
    const __nv_bfloat16* src = q_bf16 + ((size_t)r * PI_HEADS + h) * PI_DIM + blk * 32u;

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __bfloat162float(src[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const unsigned char sc_u8 = pi_ue8m0_from_amax(amax);
    const float inv_sc = pi_ue8m0_to_inv(sc_u8);
    unsigned char pk[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned char n0 = pi_encode_fp4_nibble(vals[2 * i] * inv_sc);
        const unsigned char n1 = pi_encode_fp4_nibble(vals[2 * i + 1] * inv_sc);
        pk[i] = (unsigned char)(n0 | (n1 << 4));
    }
    *reinterpret_cast<uint4*>(q_data + ((size_t)r * PI_HEADS + h) * 64ull + blk * 16u) =
        *reinterpret_cast<const uint4*>(pk);
    q_scales[((size_t)r * PI_HEADS + h) * 4ull + blk] = sc_u8;
}

// ---------------------------------------------------------------------------
// 3. Fused 426-TFLOPS MXFP4 Prefill Indexer + Exact In-SMEM Top-512 (Q_BLK=4)
// ---------------------------------------------------------------------------

struct PiQueryRegs {
    unsigned int a0_lo[4], a0_hi[4];
    unsigned int a1_lo[4], a1_hi[4];
    unsigned int sfa0_lo, sfa0_hi;
    unsigned int sfa1_lo, sfa1_hi;
    float w0_r0, w0_r1, w1_r0, w1_r1;
};

static __device__ __forceinline__ void pi_load_query(
    PiQueryRegs& qr,
    const unsigned char* __restrict__ q_data_r,
    const unsigned char* __restrict__ q_sf_r,
    const __nv_bfloat16* __restrict__ weights_r,
    float weight_scale,
    unsigned int g,
    unsigned int t) {
    const unsigned int* v32 = reinterpret_cast<const unsigned int*>(q_data_r);
    const unsigned int* s32 = reinterpret_cast<const unsigned int*>(q_sf_r);
    qr.a0_lo[0] = __ldg(v32 + (g + 0u) * 16u + 0u + t);
    qr.a0_lo[1] = __ldg(v32 + (g + 8u) * 16u + 0u + t);
    qr.a0_lo[2] = __ldg(v32 + (g + 0u) * 16u + 4u + t);
    qr.a0_lo[3] = __ldg(v32 + (g + 8u) * 16u + 4u + t);
    qr.a0_hi[0] = __ldg(v32 + (g + 0u) * 16u + 8u + t);
    qr.a0_hi[1] = __ldg(v32 + (g + 8u) * 16u + 8u + t);
    qr.a0_hi[2] = __ldg(v32 + (g + 0u) * 16u + 12u + t);
    qr.a0_hi[3] = __ldg(v32 + (g + 8u) * 16u + 12u + t);

    qr.a1_lo[0] = __ldg(v32 + (g + 16u) * 16u + 0u + t);
    qr.a1_lo[1] = __ldg(v32 + (g + 24u) * 16u + 0u + t);
    qr.a1_lo[2] = __ldg(v32 + (g + 16u) * 16u + 4u + t);
    qr.a1_lo[3] = __ldg(v32 + (g + 24u) * 16u + 4u + t);
    qr.a1_hi[0] = __ldg(v32 + (g + 16u) * 16u + 8u + t);
    qr.a1_hi[1] = __ldg(v32 + (g + 24u) * 16u + 8u + t);
    qr.a1_hi[2] = __ldg(v32 + (g + 16u) * 16u + 12u + t);
    qr.a1_hi[3] = __ldg(v32 + (g + 24u) * 16u + 12u + t);

    const unsigned int sf0 = __ldg(s32 + ((t & 1u) ? (g + 8u) : g));
    const unsigned int sf1 = __ldg(s32 + ((t & 1u) ? (g + 24u) : (g + 16u)));
    qr.sfa0_lo = sf0;
    qr.sfa0_hi = sf0 >> 16;
    qr.sfa1_lo = sf1;
    qr.sfa1_hi = sf1 >> 16;

    qr.w0_r0 = pi_bf16(__bfloat162float(__ldg(weights_r + g)) * weight_scale);
    qr.w0_r1 = pi_bf16(__bfloat162float(__ldg(weights_r + g + 8u)) * weight_scale);
    qr.w1_r0 = pi_bf16(__bfloat162float(__ldg(weights_r + g + 16u)) * weight_scale);
    qr.w1_r1 = pi_bf16(__bfloat162float(__ldg(weights_r + g + 24u)) * weight_scale);
}

static __device__ __forceinline__ float pi_reduce_scatter_4x4(
    float se0, float so0, float se1, float so1, unsigned int g) {
    const float s0_send = (g < 4u) ? se1 : se0;
    const float s1_send = (g < 4u) ? so1 : so0;
    const float s0_recv = __shfl_xor_sync(0xffffffffu, s0_send, 16);
    const float s1_recv = __shfl_xor_sync(0xffffffffu, s1_send, 16);
    const float a0 = ((g < 4u) ? se0 : se1) + s0_recv;
    const float a1 = ((g < 4u) ? so0 : so1) + s1_recv;

    const float b_send = ((g & 2u) == 0u) ? a1 : a0;
    const float b_recv = __shfl_xor_sync(0xffffffffu, b_send, 8);
    const float c = (((g & 2u) == 0u) ? a0 : a1) + b_recv;

    return c + __shfl_xor_sync(0xffffffffu, c, 4);
}

static __device__ __forceinline__ bool pi_better(
    unsigned short ka, int ia, unsigned short kb, int ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (ka > kb) || (ka == kb && ia < ib);
}

// 128-thread in-SMEM bitonic merge of C[0..255] into descending T[0..511].
static __device__ __forceinline__ void pi_bitonic_merge_top512_c256(
    unsigned short* sm_top_k, int* sm_top_i,
    unsigned short* sm_cnd_k, int* sm_cnd_i,
    unsigned int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 8; ++sk) {
        const unsigned int k = 1u << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const unsigned int j = 1u << sj;
            const unsigned int blk = tid >> sj;
            const unsigned int off = tid & (j - 1u);
            const unsigned int i = (blk << (sj + 1)) + off;
            const unsigned int ixj = i + j;
            const bool want_desc = ((i & k) == 0u);
            const unsigned short ka = sm_cnd_k[i], kb = sm_cnd_k[ixj];
            const int ia = sm_cnd_i[i], ib = sm_cnd_i[ixj];
            const bool a_gt_b = pi_better(ka, ia, kb, ib);
            if (want_desc ? (!a_gt_b) : a_gt_b) {
                sm_cnd_k[i] = kb; sm_cnd_k[ixj] = ka;
                sm_cnd_i[i] = ib; sm_cnd_i[ixj] = ia;
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (unsigned int ci = tid; ci < PI_PER_Q_CND; ci += 128u) {
        const unsigned int ti = 256u + ci;
        const unsigned int ri = 255u - ci;
        if (pi_better(sm_cnd_k[ri], sm_cnd_i[ri], sm_top_k[ti], sm_top_i[ti])) {
            sm_top_k[ti] = sm_cnd_k[ri];
            sm_top_i[ti] = sm_cnd_i[ri];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int sj = 8; sj >= 0; --sj) {
        const unsigned int j = 1u << sj;
        #pragma unroll
        for (unsigned int p = tid; p < 256u; p += 128u) {
            const unsigned int blk = p >> sj;
            const unsigned int off = p & (j - 1u);
            const unsigned int i = (blk << (sj + 1)) + off;
            const unsigned int ixj = i + j;
            const unsigned short ka = sm_top_k[i], kb = sm_top_k[ixj];
            const int ia = sm_top_i[i], ib = sm_top_i[ixj];
            if (!pi_better(ka, ia, kb, ib)) {
                sm_top_k[i] = kb; sm_top_k[ixj] = ka;
                sm_top_i[i] = ib; sm_top_i[ixj] = ia;
            }
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void pi_finalize_top512(
    int* sm_top_i, int* out_row, unsigned int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const unsigned int k = 1u << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const unsigned int j = 1u << sj;
            #pragma unroll
            for (unsigned int p = tid; p < 256u; p += 128u) {
                const unsigned int blk = p >> sj;
                const unsigned int off = p & (j - 1u);
                const unsigned int i = (blk << (sj + 1)) + off;
                const unsigned int ixj = i + j;
                const bool want_asc = ((i & k) == 0u);
                const int ia = sm_top_i[i], ib = sm_top_i[ixj];
                if (want_asc ? (ia > ib) : (ia < ib)) {
                    sm_top_i[i] = ib;
                    sm_top_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (unsigned int i = tid; i < PI_TOPK; i += 128u) {
        out_row[i] = sm_top_i[i];
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128, 3) void dsv41_index_mxf4_prefill(
    const unsigned char* __restrict__ q_data,
    const unsigned char* __restrict__ q_scales,
    const unsigned char* __restrict__ keys_data,
    const unsigned char* __restrict__ keys_scales,
    const __nv_bfloat16* __restrict__ weights,
    int* __restrict__ chosen_out,
    unsigned short* __restrict__ block_max_out, // nullable: [rows, flag_cols] u16 (8-key blocks)
    const unsigned char* __restrict__ flags_in, // nullable: [rows, flag_cols] u8 (8-key blocks)
    unsigned int flag_cols,
    float weight_scale,
    unsigned int position,
    unsigned int ratio,
    unsigned int rows) {
    atlas_pdl_enter();
    const unsigned int m0 = blockIdx.x * PI_Q_BLK;
    if (m0 >= rows) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;

    __shared__ unsigned int sm_cl[PI_Q_BLK];
    __shared__ unsigned int sm_nc[PI_Q_BLK];
    __shared__ unsigned int sm_flag_mask[PI_Q_BLK];
    if (tid < PI_Q_BLK) {
        const unsigned int gm = m0 + tid;
        sm_cl[tid] = (gm < rows) ? ((position + gm + 1u) / ratio) : 0u;
        sm_nc[tid] = 0u;
    }
    __syncthreads();

    const unsigned int max_cl = max(max(sm_cl[0], sm_cl[1]), max(sm_cl[2], sm_cl[3]));
    if (max_cl <= PI_TOPK) {
        #pragma unroll
        for (unsigned int q = 0u; q < PI_Q_BLK; ++q) {
            const unsigned int gm = m0 + q;
            if (gm < rows) {
                const unsigned int cl = sm_cl[q];
                int* out = chosen_out + (size_t)gm * PI_TOPK;
                for (unsigned int i = tid; i < PI_TOPK; i += 128u) {
                    out[i] = (i < cl) ? (int)i : -1;
                }
            }
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char sm_pi[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm_pi);
    uint4* smK_val = reinterpret_cast<uint4*>(sm_pi);
    unsigned int* smK_sc = reinterpret_cast<unsigned int*>(sm_pi + 8192u);
    unsigned short* sm_top_k = reinterpret_cast<unsigned short*>(sm_pi + 8704u);
    int* sm_top_i = reinterpret_cast<int*>(sm_pi + 12800u);
    unsigned short* sm_cnd_k = reinterpret_cast<unsigned short*>(sm_pi + 20992u);
    int* sm_cnd_i = reinterpret_cast<int*>(sm_pi + 23040u);

    for (unsigned int i = tid; i < PI_Q_BLK * PI_TOPK; i += 128u) {
        sm_top_k[i] = 0u;
        sm_top_i[i] = -1;
    }

    PiQueryRegs qr;
    const unsigned int gm_w = m0 + wid;
    const unsigned int my_cl = sm_cl[wid];
    const bool my_act = (gm_w < rows) && (my_cl > PI_TOPK);
    unsigned short my_tk = 0u;
    int my_ti = -1;
    unsigned int my_nc = 0u;
    float my_tv = -1e38f;
    if (my_act) {
        pi_load_query(
            qr,
            q_data + (size_t)gm_w * PI_HEADS * 64ull,
            q_scales + (size_t)gm_w * PI_HEADS * 4ull,
            weights + (size_t)gm_w * PI_HEADS,
            weight_scale,
            g,
            t);
    }
    __syncthreads();

    auto load_k64 = [&](unsigned int pg_i, unsigned int st) {
        const unsigned int k0 = pg_i << 6;
        const unsigned int sv_base = sm_at + st * 4096u;
        uint4* sv = smK_val + st * 256u;
        unsigned int* ss = smK_sc + st * 64u;
        #pragma unroll
        for (unsigned int u = tid; u < 256u; u += 128u) {
            const unsigned int kr = u >> 2;
            const unsigned int c4 = u & 3u;
            const unsigned int sw = c4 ^ ((kr >> 1) & 3u);
            const unsigned int kg = k0 + kr;
            if (kg < max_cl) {
                pi_cp16(sv_base + (kr * 4u + sw) * 16u,
                        keys_data + (size_t)kg * 64ull + c4 * 16u);
            } else {
                sv[kr * 4u + sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64u) {
            const unsigned int kg = k0 + tid;
            ss[tid] = (kg < max_cl)
                ? __ldg(reinterpret_cast<const unsigned int*>(keys_scales + (size_t)kg * 4ull))
                : 0u;
        }
        pi_cp_commit();
    };

    auto flush_q = [&](unsigned int q, unsigned int nc) {
        const unsigned int c_off = q * PI_PER_Q_CND;
        for (unsigned int i = nc + tid; i < PI_PER_Q_CND; i += 128u) {
            sm_cnd_k[c_off + i] = 0u;
            sm_cnd_i[c_off + i] = -1;
        }
        __syncthreads();
        const unsigned int q_off = q * PI_TOPK;
        pi_bitonic_merge_top512_c256(
            sm_top_k + q_off, sm_top_i + q_off, sm_cnd_k + c_off, sm_cnd_i + c_off, tid);
        if (tid == 0u) sm_nc[q] = 0u;
        __syncthreads();
    };

    const unsigned int total_pages = (max_cl + 63u) >> 6;
    const unsigned int lmask = (1u << lane) - 1u;
    const bool has_flags = (flags_in != nullptr);
    const bool emit_bmax = (block_max_out != nullptr);

    auto compute_page_flags = [&](unsigned int pg_i) -> unsigned int {
        if (!has_flags) return 0xFFu;
        if (tid < PI_Q_BLK) {
            const unsigned int gm = m0 + tid;
            unsigned int m = 0u;
            if (gm < rows && sm_cl[tid] > PI_TOPK) {
                const unsigned int b0 = pg_i << 3;
                const unsigned int nb = (sm_cl[tid] + 7u) >> 3;
                const unsigned char* fp = flags_in + (size_t)gm * flag_cols + b0;
                #pragma unroll
                for (unsigned int j = 0u; j < 8u; ++j) {
                    if (b0 + j < nb && __ldg(fp + j) != 0u) m |= (1u << j);
                }
            }
            sm_flag_mask[tid] = m;
        }
        __syncthreads();
        return sm_flag_mask[0] | sm_flag_mask[1] | sm_flag_mask[2] | sm_flag_mask[3];
    };

    unsigned int pg_cur = 0u;
    unsigned int cur_mask = 0xFFu;
    while (pg_cur < total_pages) {
        if (compute_page_flags(pg_cur) != 0u) break;
        ++pg_cur;
    }
    if (pg_cur < total_pages) {
        if (has_flags) cur_mask = sm_flag_mask[wid];
        load_k64(pg_cur, 0u);
        pi_cp_wait0();
        __syncthreads();
    }

    unsigned int cur_st = 0u;
    while (pg_cur < total_pages) {
        const unsigned int nxt_st = cur_st ^ 1u;
        unsigned int pg_nxt = pg_cur + 1u;
        unsigned int nxt_mask = 0xFFu;
        while (pg_nxt < total_pages) {
            if (compute_page_flags(pg_nxt) != 0u) break;
            ++pg_nxt;
        }
        const bool has_nxt = (pg_nxt < total_pages);
        if (has_nxt) {
            if (has_flags) nxt_mask = sm_flag_mask[wid];
            load_k64(pg_nxt, nxt_st);
        }

        const unsigned int base = pg_cur << 6;
        const uint4* sv = smK_val + cur_st * 256u;
        const unsigned int* ss = smK_sc + cur_st * 64u;

        if (my_act && base < my_cl && (!has_flags || cur_mask != 0u)) {
            #pragma unroll
            for (unsigned int ns = 0u; ns < 4u; ++ns) {
                const unsigned int col0 = ns * 16u;
                const unsigned int sub_mask = (cur_mask >> (ns * 2u)) & 3u;
                if (base + col0 >= my_cl || (has_flags && sub_mask == 0u)) continue;

                const unsigned int kr0 = col0 + g;
                const unsigned int kr1 = col0 + 8u + g;
                const unsigned int sw0 = (kr0 >> 1) & 3u;
                const unsigned int sw1 = (kr1 >> 1) & 3u;
                const unsigned int* r0 = reinterpret_cast<const unsigned int*>(sv + kr0 * 4u);
                const unsigned int* r1 = reinterpret_cast<const unsigned int*>(sv + kr1 * 4u);

                const unsigned int bl_lo0 = r0[(0u ^ sw0) * 4u + t];
                const unsigned int bl_lo1 = r0[(1u ^ sw0) * 4u + t];
                const unsigned int bl_hi0 = r0[(2u ^ sw0) * 4u + t];
                const unsigned int bl_hi1 = r0[(3u ^ sw0) * 4u + t];
                const unsigned int bh_lo0 = r1[(0u ^ sw1) * 4u + t];
                const unsigned int bh_lo1 = r1[(1u ^ sw1) * 4u + t];
                const unsigned int bh_hi0 = r1[(2u ^ sw1) * 4u + t];
                const unsigned int bh_hi1 = r1[(3u ^ sw1) * 4u + t];
                const unsigned int sfl = ss[kr0], sfh = ss[kr1];
                const unsigned int sfl_hi = sfl >> 16, sfh_hi = sfh >> 16;

                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
                float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

                pi_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bl_lo0, bl_lo1, qr.sfa0_lo, sfl);
                pi_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bl_lo0, bl_lo1, qr.sfa1_lo, sfl);
                pi_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bh_lo0, bh_lo1, qr.sfa0_lo, sfh);
                pi_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bh_lo0, bh_lo1, qr.sfa1_lo, sfh);

                pi_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bl_hi0, bl_hi1, qr.sfa0_hi, sfl_hi);
                pi_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bl_hi0, bl_hi1, qr.sfa1_hi, sfl_hi);
                pi_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bh_hi0, bh_hi1, qr.sfa0_hi, sfh_hi);
                pi_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bh_hi0, bh_hi1, qr.sfa1_hi, sfh_hi);

                const float se0 = fmaf(fmaxf(d0_0, 0.0f), qr.w0_r0, fmaxf(d2_0, 0.0f) * qr.w0_r1)
                                + fmaf(fmaxf(d0_1, 0.0f), qr.w1_r0, fmaxf(d2_1, 0.0f) * qr.w1_r1);
                const float so0 = fmaf(fmaxf(d1_0, 0.0f), qr.w0_r0, fmaxf(d3_0, 0.0f) * qr.w0_r1)
                                + fmaf(fmaxf(d1_1, 0.0f), qr.w1_r0, fmaxf(d3_1, 0.0f) * qr.w1_r1);
                const float se1 = fmaf(fmaxf(f0_0, 0.0f), qr.w0_r0, fmaxf(f2_0, 0.0f) * qr.w0_r1)
                                + fmaf(fmaxf(f0_1, 0.0f), qr.w1_r0, fmaxf(f2_1, 0.0f) * qr.w1_r1);
                const float so1 = fmaf(fmaxf(f1_0, 0.0f), qr.w0_r0, fmaxf(f3_0, 0.0f) * qr.w0_r1)
                                + fmaf(fmaxf(f1_1, 0.0f), qr.w1_r0, fmaxf(f3_1, 0.0f) * qr.w1_r1);

                const float sc_rs = pi_reduce_scatter_4x4(se0, so0, se1, so1, g);
                const bool is_even_g = ((g & 1u) == 0u);
                const unsigned int k_off = ((g & 4u) << 1) + t * 2u + ((g >> 1) & 1u);
                const unsigned int k_idx = base + col0 + k_off;
                const bool in_bounds = is_even_g && (k_idx < my_cl);

                if (emit_bmax) {
                    const unsigned short sk = in_bounds ? pi_score_key(sc_rs) : 0u;
                    unsigned int bm = (unsigned int)sk;
                    bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                    bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                    bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
                    const unsigned int b0 = (base + col0) >> 3;
                    const unsigned int nb = (my_cl + 7u) >> 3;
                    if (lane == 0u && b0 < nb) {
                        block_max_out[(size_t)gm_w * flag_cols + b0] = (unsigned short)bm;
                    } else if (lane == 16u && (b0 + 1u) < nb) {
                        block_max_out[(size_t)gm_w * flag_cols + b0 + 1u] = (unsigned short)bm;
                    }
                    if (__any_sync(0xffffffffu, in_bounds && (sk >= my_tk))) {
                        const bool pass = in_bounds && pi_better(sk, (int)k_idx, my_tk, my_ti);
                        const unsigned int mask = __ballot_sync(0xffffffffu, pass);
                        const unsigned int cnt_w = __popc(mask);
                        if (cnt_w > 0u) {
                            const unsigned int c_off = wid * PI_PER_Q_CND;
                            const unsigned int base_w = my_nc;
                            if (pass) {
                                const unsigned int pc = base_w + __popc(mask & lmask);
                                if (pc < PI_PER_Q_CND) {
                                    sm_cnd_k[c_off + pc] = sk;
                                    sm_cnd_i[c_off + pc] = (int)k_idx;
                                }
                            }
                            my_nc = base_w + cnt_w;
                        }
                    }
                } else {
                    const bool flag_ok = !has_flags || (((sub_mask >> (k_off >> 3)) & 1u) != 0u);
                    if (__any_sync(0xffffffffu, in_bounds && flag_ok && (sc_rs >= my_tv))) {
                        const unsigned short sk = in_bounds ? pi_score_key(sc_rs) : 0u;
                        const bool pass = in_bounds && flag_ok &&
                                          pi_better(sk, (int)k_idx, my_tk, my_ti);
                        const unsigned int mask = __ballot_sync(0xffffffffu, pass);
                        const unsigned int cnt_w = __popc(mask);
                        if (cnt_w > 0u) {
                            const unsigned int c_off = wid * PI_PER_Q_CND;
                            const unsigned int base_w = my_nc;
                            if (pass) {
                                const unsigned int pc = base_w + __popc(mask & lmask);
                                if (pc < PI_PER_Q_CND) {
                                    sm_cnd_k[c_off + pc] = sk;
                                    sm_cnd_i[c_off + pc] = (int)k_idx;
                                }
                            }
                            my_nc = base_w + cnt_w;
                        }
                    }
                }
            }
        }

        if (has_nxt) pi_cp_wait0();
        const bool want = my_act && (my_nc >= PI_PER_Q_CND - 64u);
        if (want && lane == 0u) sm_nc[wid] = my_nc;
        if (__syncthreads_or(want)) {
            #pragma unroll
            for (unsigned int q = 0u; q < PI_Q_BLK; ++q) {
                const unsigned int nc = sm_nc[q];
                if (nc > 0u) flush_q(q, nc);
            }
            if (want) {
                my_nc = 0u;
                my_tk = sm_top_k[wid * PI_TOPK + PI_TOPK - 1u];
                my_ti = sm_top_i[wid * PI_TOPK + PI_TOPK - 1u];
                my_tv = pi_key_to_f32_floor(my_tk);
            }
        }
        pg_cur = pg_nxt;
        cur_st = nxt_st;
        cur_mask = nxt_mask;
    }

    if (lane == 0u) sm_nc[wid] = my_act ? my_nc : 0u;
    __syncthreads();

    #pragma unroll
    for (unsigned int q = 0u; q < PI_Q_BLK; ++q) {
        const unsigned int gm = m0 + q;
        if (gm >= rows) continue;
        const unsigned int cl = sm_cl[q];
        int* out = chosen_out + (size_t)gm * PI_TOPK;
        if (cl <= PI_TOPK) {
            for (unsigned int i = tid; i < PI_TOPK; i += 128u) {
                out[i] = (i < cl) ? (int)i : -1;
            }
            __syncthreads();
            continue;
        }
        if (sm_nc[q] > 0u) flush_q(q, sm_nc[q]);
        pi_finalize_top512(sm_top_i + q * PI_TOPK, out, tid);
    }
}

// ---------------------------------------------------------------------------
// 4. Fast Candidate Block Selector from [rows, flag_cols] u16 block_max
//    Grid: (1, rows, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void pi_cut(
    const unsigned int* hist, unsigned int left, unsigned int* cut) {
    unsigned int bin = 255u;
    while (hist[bin] < left) {
        left -= hist[bin];
        --bin;
    }
    cut[0] = bin;
    cut[1] = left;
}

extern "C" __global__ void __launch_bounds__(256) dsv41_index_candidates_bmax(
    const unsigned short* __restrict__ block_max,
    unsigned char* __restrict__ flags,
    unsigned int bmax_cols,
    unsigned int flag_cols,
    unsigned int keep,
    unsigned int block,
    unsigned int position,
    unsigned int ratio) {
    atlas_pdl_enter();
    __shared__ unsigned int hist[256];
    __shared__ unsigned int cut[2];
    __shared__ unsigned int equal[256];
    const unsigned int tid = threadIdx.x, y = blockIdx.y;
    const unsigned int n = (position + y + 1u) / ratio;
    const unsigned int blocks = (n + block - 1u) / block;
    unsigned char* out = flags + (size_t)y * flag_cols;
    if (blocks <= keep) {
        for (unsigned int b = tid; b < blocks; b += 256u) out[b] = 1;
        return;
    }
    const unsigned short* bm = block_max + (size_t)y * bmax_cols;
    const unsigned int others = blocks - 1u;

    hist[tid] = 0u;
    __syncthreads();
    for (unsigned int b = tid; b < others; b += 256u) {
        atomicAdd(&hist[(unsigned int)bm[b] >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0u) pi_cut(hist, keep - 1u, cut);
    __syncthreads();
    const unsigned int high = cut[0];

    hist[tid] = 0u;
    __syncthreads();
    for (unsigned int b = tid; b < others; b += 256u) {
        const unsigned int key = (unsigned int)bm[b];
        if ((key >> 8) == high) atomicAdd(&hist[key & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        pi_cut(hist, cut[1], cut);
        cut[0] |= high << 8;
    }
    __syncthreads();

    const unsigned int at_cut = cut[0], need = cut[1];
    const unsigned int run = (others + 255u) / 256u;
    const unsigned int first = min(tid * run, others), end = min(first + run, others);
    unsigned int mine_equal = 0u;
    for (unsigned int b = first; b < end; ++b) mine_equal += ((unsigned int)bm[b] == at_cut);
    equal[tid] = mine_equal;
    __syncthreads();
    unsigned int before_equal = 0u;
    for (unsigned int t_i = 0u; t_i < tid; ++t_i) before_equal += equal[t_i];
    for (unsigned int b = first; b < end; ++b) {
        const unsigned int key = (unsigned int)bm[b];
        unsigned char kept = key > at_cut;
        if (key == at_cut) kept = before_equal++ < need;
        out[b] = kept;
    }
    if (tid == 0u) out[others] = 1;
}
