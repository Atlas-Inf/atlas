// SPDX-License-Identifier: AGPL-3.0-only
//
// Encoder-Only (L0..L19) Token-Owner CQSP-64 Prefill Attention + 528B MXFP8
// Sliding-Window Wire + Local-Pair 2:1 356B Compressed KV for Blackwell sm_121a.
//
// Kernels:
//   1. `dsv41_cqsp64_pack_win_528`: [rows, 512] BF16 -> [rows, 528] MXFP8.
//   2. `dsv41_cqsp64_commit_win_ring`: unpack last <=128 rows of [rows, 528] MXFP8
//      into [128, 512] BF16 sliding-window ring.
//   3. `dsv41_cqsp64_pack_comp_356`: apply tail-64 RoPE and pack [pairs, 512]
//      compressed latents + [pairs, 128] index keys into [pairs, 356] wire bytes
//      (288B FP4 E4M3-per-16 KV + 68B FP4 UE8M0-per-32 index key).
//   4. `dsv41_cqsp64_unpack_comp_356`: scatter [pairs, 356] wire bytes into
//      contiguous 288B FP4 KV, BF16 KV, and BF16 index keys.
//   5. `dsv41_cqsp64_pack_bf16_to_fp4`: convert [groups, 512] BF16 compressed
//      keys to [groups, 288] FP4 (used after prefix-cache restore).
//   6. `dsv41_cqsp64_attn_swa` / `dsv41_cqsp64_attn_csa2`: 64-head HalfRegQ
//      2-stage FlashAttention (100,928 B SMEM <= 101,376 B) over 528B MXFP8
//      window keys + 288B FP4 compressed keys, with fused Q forward RoPE,
//      O inverse RoPE, and direct Atlas `Coded` MXFP8 + cuBLASLt-tiled scale
//      emission for all 8 `wo_a` groups.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdint.h>

#include "../../common/mxfp8_act_quant.cuh"
#include "dsv41_common.cuh"

#define CQ_HEADS 64u
#define CQ_DIM 512u
#define CQ_WIN_BYTES 528u
#define CQ_FP4_KV_BYTES 288u
#define CQ_FP4_IK_BYTES 68u
#define CQ_PAIR_BYTES 356u
#define CQ_TOPK 512u
#define CQ_SMEM_BYTES 100928u

static __device__ __forceinline__ float cq_ue8m0_to_f32(unsigned char s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float((unsigned int)s << 23);
}

static __device__ __forceinline__ unsigned char cq_ue8m0_fp4(float amax) {
    const float q = fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
    const unsigned int bits = __float_as_uint(q);
    int exp = (int)((bits >> 23) & 0xffu);
    if ((bits & 0x7fffffu) != 0u && exp < 254) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return (unsigned char)exp;
}

static __device__ __forceinline__ float cq_ue8m0_inv(unsigned char s) {
    const unsigned int inv_e = (s >= 254u) ? 1u : (254u - (unsigned int)s);
    return __uint_as_float(inv_e << 23);
}

static __device__ __forceinline__ unsigned char cq_encode_fp4(float x) {
    const float s = fmaxf(-6.0f, fminf(6.0f, x));
    const unsigned char sign = (s < 0.0f) ? 8u : 0u;
    const float a = fabsf(s);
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

static __device__ __forceinline__ float2 cq_fp8x2_to_f2(unsigned short packed2) {
    unsigned int h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

static __device__ __forceinline__ void cq_cp16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void cq_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

static __device__ __forceinline__ void cq_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

static __device__ __forceinline__ void cq_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ void cq_ldm_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* p) {
    const unsigned int addr = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void cq_ldm_x4_t(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* p) {
    const unsigned int addr = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void cq_mma(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ float cq_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void cq_bar_hg(int hg) {
    if (hg == 0) asm volatile("barrier.cta.sync 1, 64;" ::: "memory");
    else if (hg == 1) asm volatile("barrier.cta.sync 2, 64;" ::: "memory");
    else if (hg == 2) asm volatile("barrier.cta.sync 3, 64;" ::: "memory");
    else asm volatile("barrier.cta.sync 4, 64;" ::: "memory");
}

static __device__ __forceinline__ void cq_rot_fast(
    float re, float im, float angle, bool inv, float& out_re, float& out_im) {
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    if (inv) sn = -sn;
    out_re = dsv41_bf16(re * cs - im * sn);
    out_im = dsv41_bf16(re * sn + im * cs);
}

static __device__ __forceinline__ unsigned int cq_pk_bf2(float a, float b) {
    const __nv_bfloat162 pk = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned int*>(&pk);
}

static __device__ __forceinline__ void cq_deq_fp4_smem(
    uint4* smKV, int row, int lane, uint2 raw, unsigned char sc_byte) {
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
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
    const int swz = row & 7;
    smKV[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
}

static __device__ __forceinline__ void cq_deq_mxfp8_smem(
    uint4* smKV, int row, int lane, uint4 q16, unsigned char sc_byte) {
    const float sc = cq_ue8m0_to_f32(sc_byte);
    const unsigned int words[4] = {q16.x, q16.y, q16.z, q16.w};
    uint4 out[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const unsigned int w = words[h * 2 + k];
            const float2 f0 = cq_fp8x2_to_f2((unsigned short)(w & 0xFFFFu));
            const float2 f1 = cq_fp8x2_to_f2((unsigned short)(w >> 16));
            b2[k * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
            b2[k * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        }
        out[h] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
}

// ---------------------------------------------------------------------------
// 1. Pack [rows, 512] BF16 window keys -> [rows, 528] MXFP8 (1 warp / row)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) dsv41_cqsp64_pack_win_528(
    const __nv_bfloat16* __restrict__ key_bf16,
    unsigned char* __restrict__ out_528,
    unsigned int rows) {
    atlas_pdl_enter();
    const unsigned int row = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned int lane = threadIdx.x & 31u;
    const uint4* src = reinterpret_cast<const uint4*>(key_bf16 + (size_t)row * CQ_DIM);
    const uint4 v0 = __ldg(src + lane * 2u + 0u);
    const uint4 v1 = __ldg(src + lane * 2u + 1u);
    const unsigned int w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float2 f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
    }
    // Two adjacent lanes = 32 values = 1 exact MXFP8 scale block.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const unsigned char sc_u8 = dsv41_fp8_scale_byte(amax);
    const float inv_sc = dsv41_fp8_inv_scale(sc_u8);
    unsigned short p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = dsv41_cvt_f32x2_e4m3x2(f[i].x * inv_sc, f[i].y * inv_sc);
    }
    unsigned char* dst = out_528 + (size_t)row * CQ_WIN_BYTES;
    reinterpret_cast<uint4*>(dst)[lane] = *reinterpret_cast<const uint4*>(p);
    if ((lane & 1u) == 0u) dst[512u + (lane >> 1)] = sc_u8;
}

// ---------------------------------------------------------------------------
// 2. Unpack last min(rows, 128) rows of [rows, 528] MXFP8 -> [128, 512] ring
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) dsv41_cqsp64_commit_win_ring(
    const unsigned char* __restrict__ win_528,
    __nv_bfloat16* __restrict__ ring,
    unsigned int position,
    unsigned int rows) {
    atlas_pdl_enter();
    const unsigned int count = rows < 128u ? rows : 128u;
    const unsigned int idx = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (idx >= count) return;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = (rows - count) + idx;
    const unsigned int slot = (position + row) & 127u;
    const unsigned char* src = win_528 + (size_t)row * CQ_WIN_BYTES;
    const uint4 q16 = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const float sc = cq_ue8m0_to_f32(__ldg(src + 512u + (lane >> 1)));
    const unsigned int words[4] = {q16.x, q16.y, q16.z, q16.w};
    uint4 out[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const unsigned int ww = words[h * 2 + k];
            const float2 f0 = cq_fp8x2_to_f2((unsigned short)(ww & 0xFFFFu));
            const float2 f1 = cq_fp8x2_to_f2((unsigned short)(ww >> 16));
            b2[k * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
            b2[k * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        }
        out[h] = *reinterpret_cast<const uint4*>(b2);
    }
    uint4* dst = reinterpret_cast<uint4*>(ring + (size_t)slot * CQ_DIM);
    dst[lane * 2u + 0u] = out[0];
    dst[lane * 2u + 1u] = out[1];
}

// ---------------------------------------------------------------------------
// 3. RoPE + Pack [pairs, 512] comp latents + [pairs, 128] index keys -> 356B
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) dsv41_cqsp64_pack_comp_356(
    const __nv_bfloat16* __restrict__ lat_bf16,
    const __nv_bfloat16* __restrict__ idx_bf16,
    const float* __restrict__ freqs,
    unsigned char* __restrict__ out_356,
    unsigned int pairs,
    unsigned int group_start,
    unsigned int ratio,
    unsigned int rope) {
    atlas_pdl_enter();
    const unsigned int p = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (p >= pairs) return;
    const unsigned int lane = threadIdx.x & 31u;
    const float rope_pos = (float)((group_start + p) * ratio);
    unsigned char* dst = out_356 + (size_t)p * CQ_PAIR_BYTES;

    // [0..288): 16 consecutive dims per lane = 1 exact FP4 E4M3-per-16 block.
    const uint4* lsrc = reinterpret_cast<const uint4*>(lat_bf16 + (size_t)p * CQ_DIM);
    const uint4 lv0 = __ldg(lsrc + lane * 2u + 0u);
    const uint4 lv1 = __ldg(lsrc + lane * 2u + 1u);
    const unsigned int lw[8] = {lv0.x, lv0.y, lv0.z, lv0.w, lv1.x, lv1.y, lv1.z, lv1.w};
    float vals[16];
    float amax = 0.0f;
    const unsigned int d0 = lane * 16u;
    const unsigned int lat_turn = CQ_DIM - rope;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lw[i]));
        const unsigned int d = d0 + (unsigned int)(i * 2);
        if (d >= lat_turn) {
            float re, im;
            dsv41_rotate_pair(fv.x, fv.y, rope_pos * __ldg(freqs + ((d - lat_turn) >> 1)), false, re, im);
            fv.x = re;
            fv.y = im;
        }
        vals[i * 2 + 0] = fv.x;
        vals[i * 2 + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    const float sc_f = dsv41_round_e4m3(fmaxf(amax, 6.0f * 0x1p-9f) / 6.0f);
    const unsigned char sc_u8 =
        (unsigned char)__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
    unsigned char pk8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned char n0 = cq_encode_fp4(vals[i * 2 + 0] / sc_f);
        const unsigned char n1 = cq_encode_fp4(vals[i * 2 + 1] / sc_f);
        pk8[i] = (unsigned char)(n0 | (n1 << 4));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[lane * 8u + i] = pk8[i];
    dst[256u + lane] = sc_u8;

    // [288..356): 4 dims per lane, 8 lanes = 32 dims = 1 exact UE8M0 FP4 block.
    if (idx_bf16 != nullptr) {
        const uint2* isrc = reinterpret_cast<const uint2*>(idx_bf16 + (size_t)p * 128u);
        const uint2 iv = __ldg(isrc + lane);
        float2 i0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iv.x));
        float2 i1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iv.y));
        const unsigned int id0 = lane * 4u;
        const unsigned int ik_turn = 128u - rope;
        if (id0 >= ik_turn) {
            float re, im;
            dsv41_rotate_pair(i0.x, i0.y, rope_pos * __ldg(freqs + ((id0 - ik_turn) >> 1)), false, re, im);
            i0.x = re; i0.y = im;
            dsv41_rotate_pair(i1.x, i1.y, rope_pos * __ldg(freqs + ((id0 + 2u - ik_turn) >> 1)), false, re, im);
            i1.x = re; i1.y = im;
        }
        float iam = fmaxf(fmaxf(fabsf(i0.x), fabsf(i0.y)), fmaxf(fabsf(i1.x), fabsf(i1.y)));
        iam = fmaxf(iam, __shfl_xor_sync(0xffffffffu, iam, 4));
        iam = fmaxf(iam, __shfl_xor_sync(0xffffffffu, iam, 2));
        iam = fmaxf(iam, __shfl_xor_sync(0xffffffffu, iam, 1));
        const unsigned char is_u8 = cq_ue8m0_fp4(iam);
        const float iinv = cq_ue8m0_inv(is_u8);
        unsigned char* ik_dst = dst + CQ_FP4_KV_BYTES;
        ik_dst[lane * 2u + 0u] = (unsigned char)(cq_encode_fp4(i0.x * iinv) | (cq_encode_fp4(i0.y * iinv) << 4));
        ik_dst[lane * 2u + 1u] = (unsigned char)(cq_encode_fp4(i1.x * iinv) | (cq_encode_fp4(i1.y * iinv) << 4));
        if ((lane & 7u) == 0u) ik_dst[64u + (lane >> 3)] = is_u8;
    }
}

// ---------------------------------------------------------------------------
// 4. Unpack [pairs, 356] -> keys_fp4 [288], idx_data [64], idx_scales [4]
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) dsv41_cqsp64_unpack_comp_356(
    const unsigned char* __restrict__ in_356,
    unsigned char* __restrict__ keys_fp4_out,
    unsigned char* __restrict__ idx_data_out,
    unsigned char* __restrict__ idx_scales_out,
    unsigned int pairs) {
    atlas_pdl_enter();
    const unsigned int p = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (p >= pairs) return;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned char* src = in_356 + (size_t)p * CQ_PAIR_BYTES;

    if (keys_fp4_out != nullptr) {
        unsigned char* fdst = keys_fp4_out + (size_t)p * CQ_FP4_KV_BYTES;
        #pragma unroll
        for (int i = 0; i < 8; ++i) fdst[lane * 8u + i] = __ldg(src + lane * 8u + i);
        fdst[256u + lane] = __ldg(src + 256u + lane);
    }
    if (idx_data_out != nullptr && idx_scales_out != nullptr) {
        const unsigned char* ik_src = src + CQ_FP4_KV_BYTES;
        unsigned char* idst = idx_data_out + (size_t)p * 64ull;
        idst[lane * 2u + 0u] = __ldg(ik_src + lane * 2u + 0u);
        idst[lane * 2u + 1u] = __ldg(ik_src + lane * 2u + 1u);
        if (lane < 4u) {
            idx_scales_out[(size_t)p * 4ull + lane] = __ldg(ik_src + 64u + lane);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Pack [groups, 512] BF16 compressed keys -> [groups, 288] FP4
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) dsv41_cqsp64_pack_bf16_to_fp4(
    const __nv_bfloat16* __restrict__ keys_bf16,
    unsigned char* __restrict__ keys_fp4_out,
    unsigned int groups) {
    atlas_pdl_enter();
    const unsigned int g = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (g >= groups) return;
    const unsigned int lane = threadIdx.x & 31u;
    const uint4* src = reinterpret_cast<const uint4*>(keys_bf16 + (size_t)g * CQ_DIM);
    const uint4 v0 = __ldg(src + lane * 2u + 0u);
    const uint4 v1 = __ldg(src + lane * 2u + 1u);
    const unsigned int w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        vals[i * 2 + 0] = fv.x;
        vals[i * 2 + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    const float sc_f = dsv41_round_e4m3(fmaxf(amax, 6.0f * 0x1p-9f) / 6.0f);
    const unsigned char sc_u8 =
        (unsigned char)__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
    unsigned char* dst = keys_fp4_out + (size_t)g * CQ_FP4_KV_BYTES;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[lane * 8u + i] =
            (unsigned char)(cq_encode_fp4(vals[i * 2 + 0] / sc_f) |
                            (cq_encode_fp4(vals[i * 2 + 1] / sc_f) << 4));
    }
    dst[256u + lane] = sc_u8;
}

// ---------------------------------------------------------------------------
// 6. HalfRegQ 2-Stage 64-Head Token-Owner FlashAttention (100,928 B SMEM)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void cq_deq_csa_row(
    uint4* dst_kv, int kr, int lane, uint2 raw, unsigned char sc, bool valid) {
    if (valid) {
        cq_deq_fp4_smem(dst_kv, kr, lane, raw, sc);
    } else {
        const int swz = kr & 7;
        dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
        dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <int Q_PER_CTA, bool HAS_CSA2>
static __device__ __forceinline__ void cq_attn_halfregq_impl(
    const __nv_bfloat16* __restrict__ q_sp,
    const unsigned char* __restrict__ win_528,
    const __nv_bfloat16* __restrict__ win_ring,
    const unsigned char* __restrict__ comp_kv_fp4,
    const int* __restrict__ table_sp,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs,
    unsigned char* __restrict__ codes_out,
    unsigned long long code_stride,
    unsigned char* __restrict__ sfs_out,
    unsigned long long sf_stride,
    unsigned int inner_pad,
    float softmax_scale,
    unsigned int m_sp,
    unsigned int chunk_pos,
    unsigned int own_first,
    unsigned int swa_floor,
    unsigned int ratio,
    unsigned int rope) {
    const int bid = (int)blockIdx.x;
    const int nblk = (int)gridDim.x;
    const int m0 = (Q_PER_CTA == 0)
        ? (int)(((long long)bid * (long long)m_sp) / nblk)
        : (bid * Q_PER_CTA);
    const int m_end = (Q_PER_CTA == 0)
        ? (int)(((long long)(bid + 1) * (long long)m_sp) / nblk)
        : min((int)m_sp, m0 + Q_PER_CTA);
    if (m0 >= m_end) return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hg = wid >> 1, sw = wid & 1, h_base = hg * 16;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    uint4* smKV0 = reinterpret_cast<uint4*>(dyn_smem);
    uint4* smKV1 = reinterpret_cast<uint4*>(dyn_smem + 32768);
    uint4* smQ_hi = reinterpret_cast<uint4*>(dyn_smem + 65536);
    float* smRed = reinterpret_cast<float*>(dyn_smem + 98304);
    unsigned int* smP2 = reinterpret_cast<unsigned int*>(dyn_smem + 98816);
    unsigned int* sm_wmask = reinterpret_cast<unsigned int*>(dyn_smem + 100864);

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;
    const float sink0 = __ldg(attn_sink + h_base + g) * kLog2E;
    const float sink1 = __ldg(attn_sink + h_base + g + 8) * kLog2E;

    #pragma unroll 1
    for (int m = m0; m < m_end; ++m) {
        if (m > m0) __syncthreads();

        const uint4* q_src =
            reinterpret_cast<const uint4*>(q_sp + (size_t)m * (CQ_HEADS * CQ_DIM));
        #pragma unroll
        for (int u = tid; u < 2048; u += 256) {
            const int r = u >> 5, c = u & 31, swz = r & 7;
            cq_cp16(&smKV0[r * 32 + (c ^ swz)], q_src + r * 64 + c);
            cq_cp16(&smQ_hi[r * 32 + (c ^ swz)], q_src + r * 64 + 32 + c);
        }
        cq_cp_commit();

        float row_m0 = sink0, row_m1 = sink1;
        float row_la0 = (sw == 0) ? 1.0f : 0.0f, row_lb0 = 0.0f;
        float row_la1 = (sw == 0) ? 1.0f : 0.0f, row_lb1 = 0.0f;

        const unsigned int pos = chunk_pos + own_first + (unsigned int)m;
        const unsigned int win_first = max(swa_floor, pos >= 128u ? (pos - 127u) : 0u);
        const int win_len = (pos >= win_first) ? (int)(pos - win_first + 1u) : 0;
        const int tk = (HAS_CSA2 && ratio > 0u && comp_kv_fp4 != nullptr && table_sp != nullptr)
            ? (int)min(CQ_TOPK, (pos + 1u) / ratio)
            : 0;
        const int* idx_row = (tk > 0) ? (table_sp + (size_t)m * CQ_TOPK) : nullptr;
        const int n_swa_tiles = (win_len + 31) >> 5;
        const int n_csa_tiles = (tk + 31) >> 5;
        const int n_tot_tiles = n_swa_tiles + n_csa_tiles;

        int lane_cidx = -1;
        if (HAS_CSA2 && tk > 0 && lane < 4) {
            const int ki = wid * 4 + lane;
            if (ki < tk) lane_cidx = __ldg(idx_row + ki);
        }

        cq_cp_wait0();
        __syncthreads();

        // Fused forward RoPE on Q_hi tail-64 (d=448..511 -> smQ_hi cols c=24..31).
        if (rope == 64u && freqs != nullptr) {
            const float fpos = (float)pos;
            #pragma unroll
            for (int u = tid; u < 512; u += 256) {
                const int r = u >> 3;
                const int ci = u & 7;
                const int c = 24 + ci;
                const int sidx = r * 32 + (c ^ (r & 7));
                uint4 qv = smQ_hi[sidx];
                unsigned int ws[4] = {qv.x, qv.y, qv.z, qv.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
                    float re, im;
                    cq_rot_fast(fv.x, fv.y, fpos * __ldg(freqs + ci * 4 + p), false, re, im);
                    ws[p] = cq_pk_bf2(re, im);
                }
                smQ_hi[sidx] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
            }
        }

        unsigned int q0[8], q1[8], q2[8], q3[8];
        {
            const int q_ld_row = h_base + (lane & 15), q_ld_swz = q_ld_row & 7, q_ld_c1 = (lane >> 4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int dc = k * 4 + sw * 2;
                cq_ldm_x4(q0[k], q1[k], q2[k], q3[k],
                          &smKV0[q_ld_row * 32 + ((dc + q_ld_c1) ^ q_ld_swz)]);
            }
        }
        __syncthreads();

        float o0[32], o1[32], o2[32], o3[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

        auto load_swa_to_buf = [&](uint4* dst_kv, int w0, int cnt) {
            const int base_kp = (int)win_first + w0 + wid * 4;
            const int base_bm = base_kp - (int)chunk_pos;
            if (wid * 4 + 3 < cnt && base_bm >= 0) {
                const unsigned char* kp0 = win_528 + (size_t)(base_bm + 0) * CQ_WIN_BYTES;
                const unsigned char* kp1 = win_528 + (size_t)(base_bm + 1) * CQ_WIN_BYTES;
                const unsigned char* kp2 = win_528 + (size_t)(base_bm + 2) * CQ_WIN_BYTES;
                const unsigned char* kp3 = win_528 + (size_t)(base_bm + 3) * CQ_WIN_BYTES;
                const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(kp0) + lane);
                const unsigned char s0 = __ldg(kp0 + 512 + (lane >> 1));
                const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(kp1) + lane);
                const unsigned char s1 = __ldg(kp1 + 512 + (lane >> 1));
                const uint4 b2 = __ldg(reinterpret_cast<const uint4*>(kp2) + lane);
                const unsigned char s2 = __ldg(kp2 + 512 + (lane >> 1));
                const uint4 b3 = __ldg(reinterpret_cast<const uint4*>(kp3) + lane);
                const unsigned char s3 = __ldg(kp3 + 512 + (lane >> 1));
                cq_deq_mxfp8_smem(dst_kv, wid * 4 + 0, lane, b0, s0);
                cq_deq_mxfp8_smem(dst_kv, wid * 4 + 1, lane, b1, s1);
                cq_deq_mxfp8_smem(dst_kv, wid * 4 + 2, lane, b2, s2);
                cq_deq_mxfp8_smem(dst_kv, wid * 4 + 3, lane, b3, s3);
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int kr = wid * 4 + r;
                    if (kr < cnt) {
                        const int bm = base_bm + r;
                        if (bm >= 0) {
                            const unsigned char* kp = win_528 + (size_t)bm * CQ_WIN_BYTES;
                            cq_deq_mxfp8_smem(
                                dst_kv, kr, lane,
                                __ldg(reinterpret_cast<const uint4*>(kp) + lane),
                                __ldg(kp + 512 + (lane >> 1)));
                        } else {
                            const unsigned int slot = (unsigned int)(base_kp + r) & 127u;
                            const uint4* kp4 =
                                reinterpret_cast<const uint4*>(win_ring + (size_t)slot * CQ_DIM);
                            const int swz = kr & 7;
                            dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = __ldg(kp4 + lane * 2 + 0);
                            dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = __ldg(kp4 + lane * 2 + 1);
                        }
                    } else {
                        const int swz = kr & 7;
                        dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                        dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        };

        uint2 raw0 = make_uint2(0u, 0u), raw1 = make_uint2(0u, 0u);
        uint2 raw2 = make_uint2(0u, 0u), raw3 = make_uint2(0u, 0u);
        unsigned char sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u;
        unsigned int wmask_cur = 0u;

        auto pf_csa_from_lane = [&](int next_t0_after) {
            unsigned int nm = 0u;
            const int r0 = __shfl_sync(0xffffffffu, lane_cidx, 0);
            const int r1 = __shfl_sync(0xffffffffu, lane_cidx, 1);
            const int r2 = __shfl_sync(0xffffffffu, lane_cidx, 2);
            const int r3 = __shfl_sync(0xffffffffu, lane_cidx, 3);
            if (r0 >= 0) {
                const unsigned char* p = comp_kv_fp4 + (size_t)r0 * CQ_FP4_KV_BYTES;
                raw0 = __ldg(reinterpret_cast<const uint2*>(p) + lane);
                sc0 = __ldg(p + 256 + lane);
                nm |= 1u;
            }
            if (r1 >= 0) {
                const unsigned char* p = comp_kv_fp4 + (size_t)r1 * CQ_FP4_KV_BYTES;
                raw1 = __ldg(reinterpret_cast<const uint2*>(p) + lane);
                sc1 = __ldg(p + 256 + lane);
                nm |= 2u;
            }
            if (r2 >= 0) {
                const unsigned char* p = comp_kv_fp4 + (size_t)r2 * CQ_FP4_KV_BYTES;
                raw2 = __ldg(reinterpret_cast<const uint2*>(p) + lane);
                sc2 = __ldg(p + 256 + lane);
                nm |= 4u;
            }
            if (r3 >= 0) {
                const unsigned char* p = comp_kv_fp4 + (size_t)r3 * CQ_FP4_KV_BYTES;
                raw3 = __ldg(reinterpret_cast<const uint2*>(p) + lane);
                sc3 = __ldg(p + 256 + lane);
                nm |= 8u;
            }
            wmask_cur = nm;
            lane_cidx = -1;
            if (next_t0_after < tk && lane < 4) {
                const int ki = next_t0_after + wid * 4 + lane;
                if (ki < tk) lane_cidx = __ldg(idx_row + ki);
            }
        };

        if (n_swa_tiles > 0) {
            load_swa_to_buf(smKV0, 0, min(32, win_len));
        } else if (HAS_CSA2 && n_csa_tiles > 0) {
            pf_csa_from_lane(32);
            if (lane == 0) sm_wmask[wid] = wmask_cur;
            cq_deq_csa_row(smKV0, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
            cq_deq_csa_row(smKV0, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
            cq_deq_csa_row(smKV0, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
            cq_deq_csa_row(smKV0, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
        }
        __syncthreads();

        #pragma unroll 1
        for (int ti = 0; ti < n_tot_tiles; ++ti) {
            const int cur_st = ti & 1;
            const int nxt_st = cur_st ^ 1;
            uint4* smKV_cur = cur_st ? smKV1 : smKV0;
            uint4* smKV_nxt = nxt_st ? smKV1 : smKV0;

            const bool is_swa = (ti < n_swa_tiles);
            const int tile_cnt = is_swa
                ? min(32, win_len - (ti << 5))
                : min(32, tk - ((ti - n_swa_tiles) << 5));
            const unsigned int* wm_cur = sm_wmask + cur_st * 8;
            const unsigned int m16 = is_swa ? 0xFFFFu : (
                (wm_cur[sw * 4 + 0] & 0xFu) | ((wm_cur[sw * 4 + 1] & 0xFu) << 4) |
                ((wm_cur[sw * 4 + 2] & 0xFu) << 8) | ((wm_cur[sw * 4 + 3] & 0xFu) << 12));

            const bool has_next = (ti + 1 < n_tot_tiles);
            const bool next_is_swa = (ti + 1 < n_swa_tiles);
            if (HAS_CSA2 && has_next && !next_is_swa) {
                const int next_csa_t0 = (ti + 1 - n_swa_tiles) << 5;
                pf_csa_from_lane(next_csa_t0 + 32);
                if (lane == 0) sm_wmask[nxt_st * 8 + wid] = wmask_cur;
            }

            float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
            float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
            float sc_0 = 0.0f, sc_1 = 0.0f, sc_2 = 0.0f, sc_3 = 0.0f;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            {
                const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
                const int k_ld_r1 = 16 + k_ld_r0;
                const int k_ld_swz0 = k_ld_r0 & 7;
                const int k_ld_c1 = (lane >> 3) & 1;
                const int q_ld_row = h_base + (lane & 15), q_ld_swz = q_ld_row & 7, q_ld_c1 = (lane >> 4);
                unsigned int b0, b1, b2, b3, b4, b5, b6, b7;
                cq_ldm_x4(b0, b1, b2, b3,
                          &smKV_cur[k_ld_r0 * 64 + ((sw * 2 + k_ld_c1) ^ k_ld_swz0)]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int dck = k * 4 + sw * 2;
                    cq_ldm_x4(b4, b5, b6, b7,
                              &smKV_cur[k_ld_r1 * 64 + ((dck + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma(sa0, sa1, sa2, sa3, q0[k], q1[k], q2[k], q3[k], b0, b1);
                    cq_mma(sb0, sb1, sb2, sb3, q0[k], q1[k], q2[k], q3[k], b2, b3);
                    cq_ldm_x4(b0, b1, b2, b3,
                              &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma(sc_0, sc_1, sc_2, sc_3, q0[k], q1[k], q2[k], q3[k], b4, b5);
                    cq_mma(sd0, sd1, sd2, sd3, q0[k], q1[k], q2[k], q3[k], b6, b7);
                }
                unsigned int a0, a1, a2, a3;
                cq_ldm_x4(a0, a1, a2, a3,
                          &smQ_hi[q_ld_row * 32 + ((sw * 2 + q_ld_c1) ^ q_ld_swz)]);
                #pragma unroll
                for (int k = 0; k < 7; ++k) {
                    const int dc_hi = k * 4 + sw * 2;
                    const int dck = 32 + dc_hi;
                    cq_ldm_x4(b4, b5, b6, b7,
                              &smKV_cur[k_ld_r1 * 64 + ((dck + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                    cq_mma(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
                    cq_ldm_x4(b0, b1, b2, b3,
                              &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma(sc_0, sc_1, sc_2, sc_3, a0, a1, a2, a3, b4, b5);
                    cq_mma(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b6, b7);
                    cq_ldm_x4(a0, a1, a2, a3,
                              &smQ_hi[q_ld_row * 32 + ((dc_hi + 4 + q_ld_c1) ^ q_ld_swz)]);
                }
                cq_ldm_x4(b4, b5, b6, b7,
                          &smKV_cur[k_ld_r1 * 64 + ((60 + sw * 2 + k_ld_c1) ^ k_ld_swz0)]);
                cq_mma(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                cq_mma(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
                cq_mma(sc_0, sc_1, sc_2, sc_3, a0, a1, a2, a3, b4, b5);
                cq_mma(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b6, b7);
            }

            float4* hg_ex = reinterpret_cast<float4*>(smKV_nxt) + hg * 512;
            float4* ex_my = hg_ex + sw * 64;
            float4* ex_peer = hg_ex + (1 - sw) * 64;
            if (sw == 0) {
                ex_my[lane] = make_float4(sc_0, sc_1, sc_2, sc_3);
                ex_my[32 + lane] = make_float4(sd0, sd1, sd2, sd3);
            } else {
                ex_my[lane] = make_float4(sa0, sa1, sa2, sa3);
                ex_my[32 + lane] = make_float4(sb0, sb1, sb2, sb3);
            }
            cq_bar_hg(hg);
            const float4 p0 = ex_peer[lane], p1 = ex_peer[32 + lane];
            if (sw == 0) {
                sa0 += p0.x; sa1 += p0.y; sa2 += p0.z; sa3 += p0.w;
                sb0 += p1.x; sb1 += p1.y; sb2 += p1.z; sb3 += p1.w;
            } else {
                sa0 = p0.x + sc_0; sa1 = p0.y + sc_1; sa2 = p0.z + sc_2; sa3 = p0.w + sc_3;
                sb0 = p1.x + sd0; sb1 = p1.y + sd1; sb2 = p1.z + sd2; sb3 = p1.w + sd3;
            }

            const int kc_a0 = sw * 16 + t * 2, kc_a1 = kc_a0 + 1;
            const int kc_b0 = sw * 16 + 8 + t * 2, kc_b1 = kc_b0 + 1;
            const bool va0 = (kc_a0 < tile_cnt) && (((m16 >> (t * 2 + 0)) & 1u) != 0u);
            const bool va1 = (kc_a1 < tile_cnt) && (((m16 >> (t * 2 + 1)) & 1u) != 0u);
            const bool vb0 = (kc_b0 < tile_cnt) && (((m16 >> (8 + t * 2 + 0)) & 1u) != 0u);
            const bool vb1 = (kc_b1 < tile_cnt) && (((m16 >> (8 + t * 2 + 1)) & 1u) != 0u);

            const float la00 = va0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
            const float la01 = va1 ? (sa1 * scale_log2e) : -CUDART_INF_F;
            const float la10 = va0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
            const float la11 = va1 ? (sa3 * scale_log2e) : -CUDART_INF_F;
            const float lb00 = vb0 ? (sb0 * scale_log2e) : -CUDART_INF_F;
            const float lb01 = vb1 ? (sb1 * scale_log2e) : -CUDART_INF_F;
            const float lb10 = vb0 ? (sb2 * scale_log2e) : -CUDART_INF_F;
            const float lb11 = vb1 ? (sb3 * scale_log2e) : -CUDART_INF_F;

            float m0_w = fmaxf(fmaxf(la00, la01), fmaxf(lb00, lb01));
            m0_w = fmaxf(m0_w, __shfl_xor_sync(0xffffffffu, m0_w, 1));
            m0_w = fmaxf(m0_w, __shfl_xor_sync(0xffffffffu, m0_w, 2));
            float m1_w = fmaxf(fmaxf(la10, la11), fmaxf(lb10, lb11));
            m1_w = fmaxf(m1_w, __shfl_xor_sync(0xffffffffu, m1_w, 1));
            m1_w = fmaxf(m1_w, __shfl_xor_sync(0xffffffffu, m1_w, 2));
            float* r0p = &smRed[(h_base + g) * 2];
            float* r1p = &smRed[(h_base + g + 8) * 2];
            if (t == 0) { r0p[sw] = m0_w; r1p[sw] = m1_w; }
            cq_bar_hg(hg);

            const float m_new0 = fmaxf(row_m0, fmaxf(r0p[0], r0p[1]));
            const float m_new1 = fmaxf(row_m1, fmaxf(r1p[0], r1p[1]));
            const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F)
                ? 0.0f : cq_exp2f(row_m0 - m_new0);
            const float al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F)
                ? 0.0f : cq_exp2f(row_m1 - m_new1);
            const bool rs0 = __any_sync(0xffffffffu, m_new0 != row_m0);
            const bool rs1 = __any_sync(0xffffffffu, m_new1 != row_m1);
            row_m0 = m_new0;
            row_m1 = m_new1;

            const float pa0f = va0 ? cq_exp2f(la00 - m_new0) : 0.0f;
            const float pa1f = va1 ? cq_exp2f(la01 - m_new0) : 0.0f;
            const float pa2f = va0 ? cq_exp2f(la10 - m_new1) : 0.0f;
            const float pa3f = va1 ? cq_exp2f(la11 - m_new1) : 0.0f;
            const float pb0f = vb0 ? cq_exp2f(lb00 - m_new0) : 0.0f;
            const float pb1f = vb1 ? cq_exp2f(lb01 - m_new0) : 0.0f;
            const float pb2f = vb0 ? cq_exp2f(lb10 - m_new1) : 0.0f;
            const float pb3f = vb1 ? cq_exp2f(lb11 - m_new1) : 0.0f;

            float lsa0 = pa0f + pa1f;
            lsa0 += __shfl_xor_sync(0xffffffffu, lsa0, 1);
            lsa0 += __shfl_xor_sync(0xffffffffu, lsa0, 2);
            float lsb0 = pb0f + pb1f;
            lsb0 += __shfl_xor_sync(0xffffffffu, lsb0, 1);
            lsb0 += __shfl_xor_sync(0xffffffffu, lsb0, 2);
            float lsa1 = pa2f + pa3f;
            lsa1 += __shfl_xor_sync(0xffffffffu, lsa1, 1);
            lsa1 += __shfl_xor_sync(0xffffffffu, lsa1, 2);
            float lsb1 = pb2f + pb3f;
            lsb1 += __shfl_xor_sync(0xffffffffu, lsb1, 1);
            lsb1 += __shfl_xor_sync(0xffffffffu, lsb1, 2);
            row_la0 = fmaf(row_la0, al0, lsa0);
            row_lb0 = fmaf(row_lb0, al0, lsb0);
            row_la1 = fmaf(row_la1, al1, lsa1);
            row_lb1 = fmaf(row_lb1, al1, lsb1);

            const unsigned int mp0 = cq_pk_bf2(pa0f, pa1f), mp1 = cq_pk_bf2(pa2f, pa3f);
            const unsigned int mp2 = cq_pk_bf2(pb0f, pb1f), mp3 = cq_pk_bf2(pb2f, pb3f);

            if (sw == 0) {
                smP2[(h_base + g) * 8 + 0 + t] = mp0;
                smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
                smP2[(h_base + g) * 8 + 4 + t] = mp2;
                smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
            }
            if (rs0) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) { o0[j] *= al0; o1[j] *= al0; }
            }
            if (rs1) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) { o2[j] *= al1; o3[j] *= al1; }
            }
            cq_bar_hg(hg);

            unsigned int pa0, pa1, pa2, pa3;
            if (sw == 0) {
                pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3;
            } else {
                cq_ldm_x4(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
                smP2[(h_base + g) * 8 + 0 + t] = mp0;
                smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
                smP2[(h_base + g) * 8 + 4 + t] = mp2;
                smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
            }

            {
                const int v_ld_row0 = (lane & 15), v_ld_swz = v_ld_row0 & 7, v_ld_c1 = (lane >> 4);
                const int d_warp_c = sw * 32;
                unsigned int bl0, bl1, br0, br1;
                cq_ldm_x4_t(bl0, bl1, br0, br1,
                            &smKV_cur[v_ld_row0 * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                #pragma unroll
                for (int j2 = 0; j2 < 15; ++j2) {
                    unsigned int nbl0, nbl1, nbr0, nbr1;
                    cq_ldm_x4_t(nbl0, nbl1, nbr0, nbr1,
                                &smKV_cur[v_ld_row0 * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                    cq_mma(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                    cq_mma(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                    if constexpr (HAS_CSA2) {
                        if (has_next && !next_is_swa) {
                            if (j2 == 3) cq_deq_csa_row(smKV_nxt, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
                            if (j2 == 11) cq_deq_csa_row(smKV_nxt, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
                        }
                    }
                    bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                }
                cq_mma(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
                cq_mma(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
            }
            cq_bar_hg(hg);

            if (sw == 1) {
                pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3;
            } else {
                cq_ldm_x4(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
            }

            {
                const int v_ld_row0 = (lane & 15), v_ld_swz = v_ld_row0 & 7, v_ld_c1 = (lane >> 4);
                const int d_warp_c = sw * 32;
                unsigned int bl0, bl1, br0, br1;
                cq_ldm_x4_t(bl0, bl1, br0, br1,
                            &smKV_cur[(16 + v_ld_row0) * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                #pragma unroll
                for (int j2 = 0; j2 < 15; ++j2) {
                    unsigned int nbl0, nbl1, nbr0, nbr1;
                    cq_ldm_x4_t(nbl0, nbl1, nbr0, nbr1,
                                &smKV_cur[(16 + v_ld_row0) * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                    cq_mma(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                    cq_mma(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                    if constexpr (HAS_CSA2) {
                        if (has_next && !next_is_swa) {
                            if (j2 == 3) cq_deq_csa_row(smKV_nxt, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
                            if (j2 == 11) cq_deq_csa_row(smKV_nxt, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
                        }
                    }
                    bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                }
                cq_mma(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
                cq_mma(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
            }

            if (has_next) {
                if (next_is_swa) {
                    const int nw0 = (ti + 1) << 5;
                    load_swa_to_buf(smKV_nxt, nw0, min(32, win_len - nw0));
                }
                __syncthreads();
            }
        }

        // Epilogue: normalize + inverse RoPE (d=448..511) + direct Atlas Coded MXFP8
        // emission for all 8 wo_a groups (2 exact groups per hg!).
        cq_bar_hg(hg);
        float* r0p = &smRed[(h_base + g) * 2];
        float* r1p = &smRed[(h_base + g + 8) * 2];
        if (t == 0) {
            r0p[sw] = row_la0 + row_lb0;
            r1p[sw] = row_la1 + row_lb1;
        }
        cq_bar_hg(hg);
        const float inv0 = 1.0f / fmaxf(r0p[0] + r0p[1], 1e-20f);
        const float inv1 = 1.0f / fmaxf(r1p[0] + r1p[1], 1e-20f);

        unsigned char* smOut_fp8 = reinterpret_cast<unsigned char*>((n_tot_tiles & 1) ? smKV1 : smKV0);
        const int d_warp_base = sw * 256;
        const unsigned int grp0 = (unsigned int)(hg * 2);
        const unsigned int grp1 = grp0 + 1u;
        unsigned char* sf_g0 = sfs_out + (size_t)grp0 * sf_stride;
        unsigned char* sf_g1 = sfs_out + (size_t)grp1 * sf_stride;
        const float fpos = (float)pos;

        #pragma unroll
        for (int bh = 0; bh < 8; ++bh) {
            float2 f0[4], f1[4];
            float amax0 = 0.0f, amax1 = 0.0f;
            const bool do_rope = (rope == 64u) && (freqs != nullptr) && (sw == 1) && (bh >= 6);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = bh * 4 + k;
                float x0 = dsv41_bf16(o0[j] * inv0), x1 = dsv41_bf16(o1[j] * inv0);
                float y0 = dsv41_bf16(o2[j] * inv1), y1 = dsv41_bf16(o3[j] * inv1);
                if (do_rope) {
                    const float angle = fpos * __ldg(freqs + (j - 24) * 4 + t);
                    cq_rot_fast(x0, x1, angle, true, x0, x1);
                    cq_rot_fast(y0, y1, angle, true, y0, y1);
                }
                f0[k] = make_float2(x0, x1);
                f1[k] = make_float2(y0, y1);
                amax0 = fmaxf(amax0, fmaxf(fabsf(x0), fabsf(x1)));
                amax1 = fmaxf(amax1, fmaxf(fabsf(y0), fabsf(y1)));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const unsigned char s0 = dsv41_fp8_scale_byte(amax0);
            const unsigned char s1 = dsv41_fp8_scale_byte(amax1);
            const float is0 = dsv41_fp8_inv_scale(s0);
            const float is1 = dsv41_fp8_inv_scale(s1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                *reinterpret_cast<unsigned short*>(smOut_fp8 + (h_base + g) * 512 + d_warp_base + c0) =
                    dsv41_cvt_f32x2_e4m3x2(f0[k].x * is0, f0[k].y * is0);
                *reinterpret_cast<unsigned short*>(smOut_fp8 + (h_base + g + 8) * 512 + d_warp_base + c0) =
                    dsv41_cvt_f32x2_e4m3x2(f1[k].x * is1, f1[k].y * is1);
            }
            if (t == 0) {
                const unsigned int blk = (unsigned int)(g * 16 + sw * 8 + bh);
                sf_g0[mx_sf_offset((unsigned int)m, blk, inner_pad)] = s0;
                sf_g1[mx_sf_offset((unsigned int)m, blk, inner_pad)] = s1;
                if (blk == 127u) {
                    mx_sf_zero_pad(sf_g0, (unsigned int)m, 128u, inner_pad);
                    mx_sf_zero_pad(sf_g1, (unsigned int)m, 128u, inner_pad);
                }
            }
        }
        cq_bar_hg(hg);
        const int hg_tid = sw * 32 + lane;
        const uint4* src0 = reinterpret_cast<const uint4*>(smOut_fp8 + h_base * 512);
        const uint4* src1 = reinterpret_cast<const uint4*>(smOut_fp8 + (h_base + 8) * 512);
        uint4* dst0 = reinterpret_cast<uint4*>(codes_out + (size_t)grp0 * code_stride + (size_t)m * 4096u);
        uint4* dst1 = reinterpret_cast<uint4*>(codes_out + (size_t)grp1 * code_stride + (size_t)m * 4096u);
        #pragma unroll
        for (int u = hg_tid; u < 256; u += 64) {
            cq_st_cs_u4(dst0 + u, src0[u]);
            cq_st_cs_u4(dst1 + u, src1[u]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void dsv41_cqsp64_attn_swa(
    const __nv_bfloat16* __restrict__ q_sp,
    const unsigned char* __restrict__ win_528,
    const __nv_bfloat16* __restrict__ win_ring,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs,
    unsigned char* __restrict__ codes_out,
    unsigned long long code_stride,
    unsigned char* __restrict__ sfs_out,
    unsigned long long sf_stride,
    unsigned int inner_pad,
    float softmax_scale,
    unsigned int m_sp,
    unsigned int chunk_pos,
    unsigned int own_first,
    unsigned int swa_floor,
    unsigned int rope) {
    atlas_pdl_enter();
    cq_attn_halfregq_impl<0, false>(
        q_sp, win_528, win_ring, nullptr, nullptr, attn_sink, freqs,
        codes_out, code_stride, sfs_out, sf_stride, inner_pad,
        softmax_scale, m_sp, chunk_pos, own_first, swa_floor, 0u, rope);
}

extern "C" __global__ __launch_bounds__(256, 1) void dsv41_cqsp64_attn_csa2(
    const __nv_bfloat16* __restrict__ q_sp,
    const unsigned char* __restrict__ win_528,
    const __nv_bfloat16* __restrict__ win_ring,
    const unsigned char* __restrict__ comp_kv_fp4,
    const int* __restrict__ table_sp,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs,
    unsigned char* __restrict__ codes_out,
    unsigned long long code_stride,
    unsigned char* __restrict__ sfs_out,
    unsigned long long sf_stride,
    unsigned int inner_pad,
    float softmax_scale,
    unsigned int m_sp,
    unsigned int chunk_pos,
    unsigned int own_first,
    unsigned int swa_floor,
    unsigned int ratio,
    unsigned int rope) {
    atlas_pdl_enter();
    cq_attn_halfregq_impl<4, true>(
        q_sp, win_528, win_ring, comp_kv_fp4, table_sp, attn_sink, freqs,
        codes_out, code_stride, sfs_out, sf_stride, inner_pad,
        softmax_scale, m_sp, chunk_pos, own_first, swa_floor, ratio, rope);
}

// ---------------------------------------------------------------------------
// 7. Grouped CQSP-64 `wo_a` (`8 x [q_rows, 4096] x [256, 4096]^T`) with fused
//    BF16-rounded MXFP8 + cuBLASLt-swizzled scale output for `wo_b_whole`.
//    Tile: M=64, N=128, K=128, 256 threads (2 M-warps x 4 N-warps), 50,688 B SMEM
//    (2 blocks/SM on GB10). `blockIdx.x = nt (0..1)` is inner so both N-tiles
//    share each 64x4096 A tile hot in L2.
// ---------------------------------------------------------------------------
#define CQ_WA_M 64u
#define CQ_WA_N 128u
#define CQ_WA_K 128u
#define CQ_WA_A_ST (CQ_WA_M * CQ_WA_K)
#define CQ_WA_B_ST (CQ_WA_N * CQ_WA_K)
#define CQ_WA_OFF_A 0u
#define CQ_WA_OFF_B (2u * CQ_WA_A_ST)
#define CQ_WA_OFF_SFA (CQ_WA_OFF_B + 2u * CQ_WA_B_ST)
#define CQ_WA_OFF_SFB (CQ_WA_OFF_SFA + 512u)

static __device__ __forceinline__ void cq_ldmatrix_x4(unsigned int (&r)[4], unsigned int addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ void cq_ldmatrix_x2(unsigned int (&r)[2], unsigned int addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

template <unsigned short AID, unsigned short BID>
static __device__ __forceinline__ void cq_mma_fp8(
    float (&d)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%13,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "n"(AID), "r"(sfb), "n"(BID));
}

extern "C" __global__ __launch_bounds__(256, 2) void dsv41_cqsp64_wo_a_grouped(
    const unsigned char* __restrict__ a_codes_base,
    const unsigned char* __restrict__ a_sfs_base,
    const unsigned char* __restrict__ w_data_base,
    const unsigned char* __restrict__ w_sfs_base,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int q_local,
    unsigned int q_rows,
    unsigned long long code_stride,
    unsigned long long sf_stride,
    unsigned int o_rank) {
    const unsigned int nt = blockIdx.x;   // 0..(o_rank/128 - 1), inner for L2 reuse of A
    const unsigned int m0 = blockIdx.y * CQ_WA_M;
    const unsigned int grp = blockIdx.z;  // 0..7
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp >> 2;
    const unsigned int nw = warp & 3u;
    const unsigned int wm = mw * 32u;
    const unsigned int wn = nw * 32u;
    const unsigned int out_width = gridDim.z * o_rank;
    const unsigned int sf_blks = out_width >> 5;
    const unsigned int n0 = grp * o_rank + nt * CQ_WA_N;
    if (m0 >= q_rows) {
        // Pure padding tile for cuBLASLt 128-row swizzled scale layout:
        // zero all 64 rows x 4 scale blocks owned by this (grp, nt) tile.
        const unsigned int blk_out = (n0 + wn) >> 5;
        if (t == 0u) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const unsigned int r_lo = wm + mi * 16u + g;
                const unsigned int r_hi = r_lo + 8u;
                out_sf[mx_sf_offset(m0 + r_lo, blk_out, sf_blks)] = 0u;
                out_sf[mx_sf_offset(m0 + r_hi, blk_out, sf_blks)] = 0u;
            }
        }
        return;
    }
    const unsigned int m_valid = min(CQ_WA_M, q_rows - m0);

    extern __shared__ __align__(16) unsigned char sm[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm);

    const unsigned char* a_grp =
        a_codes_base + (size_t)grp * code_stride + (size_t)(q_local + m0) * 4096ull;
    const unsigned char* sf_grp = a_sfs_base + (size_t)grp * sf_stride;
    const unsigned char* w_grp = w_data_base + (size_t)n0 * 4096ull;
    const unsigned char* ws_grp = w_sfs_base + (size_t)n0 * 128ull;

    if (m_valid < CQ_WA_M) {
        for (unsigned int u = tid + m_valid * 8u; u < CQ_WA_M * 8u; u += 256u) {
            const unsigned int mr = u >> 3, c = u & 7u, sw = c ^ (mr & 7u);
            reinterpret_cast<uint4*>(sm + CQ_WA_OFF_A)[mr * 8u + sw] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(sm + CQ_WA_OFF_A + CQ_WA_A_ST)[mr * 8u + sw] =
                make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue = [&](unsigned int st, unsigned int ks) {
        const unsigned int a_dst = sm_at + CQ_WA_OFF_A + st * CQ_WA_A_ST;
        const unsigned int b_dst = sm_at + CQ_WA_OFF_B + st * CQ_WA_B_ST;
        const unsigned int k_off = ks << 7;
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            const unsigned int u = it * 256u + tid;
            const unsigned int mr = u >> 3, c = u & 7u;
            if (mr < m_valid) {
                asm volatile(
                    "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                    :: "r"(a_dst + mr * 128u + ((c ^ (mr & 7u)) << 4)),
                       "l"(a_grp + (size_t)mr * 4096ull + k_off + (c << 4))
                    : "memory");
            }
        }
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            const unsigned int u = it * 256u + tid;
            const unsigned int nr = u >> 3, c = u & 7u;
            asm volatile(
                "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                :: "r"(b_dst + nr * 128u + ((c ^ (nr & 7u)) << 4)),
                   "l"(w_grp + (size_t)nr * 4096ull + k_off + (c << 4))
                : "memory");
        }
        cq_cp_commit();
        unsigned int* sfa_st = reinterpret_cast<unsigned int*>(sm + CQ_WA_OFF_SFA + st * 256u);
        unsigned int* sfb_st = reinterpret_cast<unsigned int*>(sm + CQ_WA_OFF_SFB + st * 512u);
        if (tid < CQ_WA_M) {
            if (tid < m_valid) {
                const unsigned int gm = q_local + m0 + tid;
                sfa_st[tid] = *reinterpret_cast<const unsigned int*>(
                    sf_grp + mx_sf_offset(gm, ks << 2, 128u));
            } else {
                sfa_st[tid] = 0x7F7F7F7Fu;
            }
        } else if (tid >= 128u) {
            const unsigned int nr = tid - 128u;
            sfb_st[nr] = *reinterpret_cast<const unsigned int*>(
                ws_grp + (size_t)nr * 128ull + (ks << 2));
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    issue(0u, 0u);
    cq_cp_wait0();
    __syncthreads();

    const unsigned int a_lr = lane & 15u, a_lc = lane >> 4;
    const unsigned int b_lr = lane & 7u, b_lc = (lane >> 3) & 1u;
    const unsigned int as_off = g + 8u * (t & 1u);
    unsigned int cur = 0u;

    #pragma unroll 1
    for (unsigned int ks = 0u; ks < 32u; ++ks) {
        const unsigned int nxt = cur ^ 1u;
        if (ks + 1u < 32u) issue(nxt, ks + 1u);

        const unsigned int a_st = sm_at + CQ_WA_OFF_A + cur * CQ_WA_A_ST;
        const unsigned int b_st = sm_at + CQ_WA_OFF_B + cur * CQ_WA_B_ST;
        const unsigned int* sfa_st =
            reinterpret_cast<const unsigned int*>(sm + CQ_WA_OFF_SFA + cur * 256u);
        const unsigned int* sfb_st =
            reinterpret_cast<const unsigned int*>(sm + CQ_WA_OFF_SFB + cur * 512u);

        const unsigned int sa0 = sfa_st[wm + 0u + as_off];
        const unsigned int sa1 = sfa_st[wm + 16u + as_off];
        const unsigned int sb0 = sfb_st[wn + 0u + g];
        const unsigned int sb1 = sfb_st[wn + 8u + g];
        const unsigned int sb2 = sfb_st[wn + 16u + g];
        const unsigned int sb3 = sfb_st[wn + 24u + g];

        #pragma unroll
        for (unsigned int k32 = 0u; k32 < 4u; ++k32) {
            unsigned int a0[4], a1[4];
            const unsigned int r0 = wm + 0u + a_lr;
            const unsigned int r1 = wm + 16u + a_lr;
            cq_ldmatrix_x4(a0, a_st + r0 * 128u + (((k32 * 2u + a_lc) ^ (r0 & 7u)) << 4));
            cq_ldmatrix_x4(a1, a_st + r1 * 128u + (((k32 * 2u + a_lc) ^ (r1 & 7u)) << 4));

            unsigned int b0[2], b1[2], b2[2], b3[2];
            const unsigned int c0 = wn + 0u + b_lr;
            const unsigned int c1 = wn + 8u + b_lr;
            const unsigned int c2 = wn + 16u + b_lr;
            const unsigned int c3 = wn + 24u + b_lr;
            cq_ldmatrix_x2(b0, b_st + c0 * 128u + (((k32 * 2u + b_lc) ^ (c0 & 7u)) << 4));
            cq_ldmatrix_x2(b1, b_st + c1 * 128u + (((k32 * 2u + b_lc) ^ (c1 & 7u)) << 4));
            cq_ldmatrix_x2(b2, b_st + c2 * 128u + (((k32 * 2u + b_lc) ^ (c2 & 7u)) << 4));
            cq_ldmatrix_x2(b3, b_st + c3 * 128u + (((k32 * 2u + b_lc) ^ (c3 & 7u)) << 4));

            if (k32 == 0u) {
                cq_mma_fp8<0, 0>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<0, 0>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<0, 0>(acc[0][1], a0, b1[0], b1[1], sa0, sb1);
                cq_mma_fp8<0, 0>(acc[1][1], a1, b1[0], b1[1], sa1, sb1);
                cq_mma_fp8<0, 0>(acc[0][2], a0, b2[0], b2[1], sa0, sb2);
                cq_mma_fp8<0, 0>(acc[1][2], a1, b2[0], b2[1], sa1, sb2);
                cq_mma_fp8<0, 0>(acc[0][3], a0, b3[0], b3[1], sa0, sb3);
                cq_mma_fp8<0, 0>(acc[1][3], a1, b3[0], b3[1], sa1, sb3);
            } else if (k32 == 1u) {
                cq_mma_fp8<1, 1>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<1, 1>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<1, 1>(acc[0][1], a0, b1[0], b1[1], sa0, sb1);
                cq_mma_fp8<1, 1>(acc[1][1], a1, b1[0], b1[1], sa1, sb1);
                cq_mma_fp8<1, 1>(acc[0][2], a0, b2[0], b2[1], sa0, sb2);
                cq_mma_fp8<1, 1>(acc[1][2], a1, b2[0], b2[1], sa1, sb2);
                cq_mma_fp8<1, 1>(acc[0][3], a0, b3[0], b3[1], sa0, sb3);
                cq_mma_fp8<1, 1>(acc[1][3], a1, b3[0], b3[1], sa1, sb3);
            } else if (k32 == 2u) {
                cq_mma_fp8<2, 2>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<2, 2>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<2, 2>(acc[0][1], a0, b1[0], b1[1], sa0, sb1);
                cq_mma_fp8<2, 2>(acc[1][1], a1, b1[0], b1[1], sa1, sb1);
                cq_mma_fp8<2, 2>(acc[0][2], a0, b2[0], b2[1], sa0, sb2);
                cq_mma_fp8<2, 2>(acc[1][2], a1, b2[0], b2[1], sa1, sb2);
                cq_mma_fp8<2, 2>(acc[0][3], a0, b3[0], b3[1], sa0, sb3);
                cq_mma_fp8<2, 2>(acc[1][3], a1, b3[0], b3[1], sa1, sb3);
            } else {
                cq_mma_fp8<3, 3>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<3, 3>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<3, 3>(acc[0][1], a0, b1[0], b1[1], sa0, sb1);
                cq_mma_fp8<3, 3>(acc[1][1], a1, b1[0], b1[1], sa1, sb1);
                cq_mma_fp8<3, 3>(acc[0][2], a0, b2[0], b2[1], sa0, sb2);
                cq_mma_fp8<3, 3>(acc[1][2], a1, b2[0], b2[1], sa1, sb2);
                cq_mma_fp8<3, 3>(acc[0][3], a0, b3[0], b3[1], sa0, sb3);
                cq_mma_fp8<3, 3>(acc[1][3], a1, b3[0], b3[1], sa1, sb3);
            }
        }

        cur = nxt;
        if (ks + 1u < 32u) {
            cq_cp_wait0();
            __syncthreads();
        }
    }
    __syncthreads();

    const unsigned int blk_out = (n0 + wn) >> 5;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const unsigned int r_lo = wm + mi * 16u + g;
        const unsigned int r_hi = r_lo + 8u;
        float vlo[8], vhi[8];
        float alo = 0.0f, ahi = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            vlo[2 * ni + 0] = __bfloat162float(__float2bfloat16(acc[mi][ni][0]));
            vlo[2 * ni + 1] = __bfloat162float(__float2bfloat16(acc[mi][ni][1]));
            vhi[2 * ni + 0] = __bfloat162float(__float2bfloat16(acc[mi][ni][2]));
            vhi[2 * ni + 1] = __bfloat162float(__float2bfloat16(acc[mi][ni][3]));
            alo = fmaxf(alo, fmaxf(fabsf(vlo[2 * ni]), fabsf(vlo[2 * ni + 1])));
            ahi = fmaxf(ahi, fmaxf(fabsf(vhi[2 * ni]), fabsf(vhi[2 * ni + 1])));
        }
        alo = fmaxf(alo, __shfl_xor_sync(0xffffffffu, alo, 1));
        alo = fmaxf(alo, __shfl_xor_sync(0xffffffffu, alo, 2));
        ahi = fmaxf(ahi, __shfl_xor_sync(0xffffffffu, ahi, 1));
        ahi = fmaxf(ahi, __shfl_xor_sync(0xffffffffu, ahi, 2));
        const int elo = mx_e8m0_exponent(alo);
        const int ehi = mx_e8m0_exponent(ahi);
        const unsigned char slo = (unsigned char)(elo + 127);
        const unsigned char shi = (unsigned char)(ehi + 127);
        const float ilo = mx_inv_scale(elo);
        const float ihi = mx_inv_scale(ehi);

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const unsigned int col = wn + ni * 8u + 2u * t;
            sm[r_lo * 128u + col + 0] =
                (unsigned char)__nv_cvt_float_to_fp8(vlo[2 * ni] * ilo, __NV_SATFINITE, __NV_E4M3);
            sm[r_lo * 128u + col + 1] = (unsigned char)__nv_cvt_float_to_fp8(
                vlo[2 * ni + 1] * ilo, __NV_SATFINITE, __NV_E4M3);
            sm[r_hi * 128u + col + 0] =
                (unsigned char)__nv_cvt_float_to_fp8(vhi[2 * ni] * ihi, __NV_SATFINITE, __NV_E4M3);
            sm[r_hi * 128u + col + 1] = (unsigned char)__nv_cvt_float_to_fp8(
                vhi[2 * ni + 1] * ihi, __NV_SATFINITE, __NV_E4M3);
        }
        if (t == 0u) {
            out_sf[mx_sf_offset(m0 + r_lo, blk_out, sf_blks)] = (r_lo < m_valid) ? slo : 0u;
            out_sf[mx_sf_offset(m0 + r_hi, blk_out, sf_blks)] = (r_hi < m_valid) ? shi : 0u;
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int it = 0u; it < 2u; ++it) {
        const unsigned int u = it * 256u + tid;
        const unsigned int mr = u >> 3, c16 = u & 7u;
        if (mr < m_valid) {
            const uint4 v = reinterpret_cast<const uint4*>(sm)[u];
            cq_st_cs_u4(
                reinterpret_cast<uint4*>(
                    out_q + (size_t)(m0 + mr) * (size_t)out_width + n0 + (c16 << 4)),
                v);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Wave 3: 128x128x128 Grouped CQSP-64 `wo_a` (`o_rank % 128 == 0`, e.g. 1024)
//    with fused BF16-rounded MXFP8 + cuBLASLt-swizzled scale emission for `wo_b`.
//    512 threads (4 M-warps x 4 N-warps), 67,584 B SMEM, 0 spills, ~121 regs.
//    Replaces 640 cuBLASLt `wo_a` calls + 5.4 GB `sc.o_low` quantize roundtrip
//    (`-95 ms` TP=3 / `-80 ms` TP=4 at 32K cold prefill).
//    Grid: (o_rank / 128, div_ceil(q_rows, 128), 8), Block: (512, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ __maxnreg__(128) void dsv41_cqsp64_wo_a_grouped_128x128(
    const unsigned char* __restrict__ a_codes_base,
    const unsigned char* __restrict__ a_sfs_base,
    const unsigned char* __restrict__ w_data_base,
    const unsigned char* __restrict__ w_sfs_base,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int q_local,
    unsigned int q_rows,
    unsigned long long code_stride,
    unsigned long long sf_stride,
    unsigned int o_rank) {
    const unsigned int nt = blockIdx.x;
    const unsigned int m0 = blockIdx.y * 128u;
    const unsigned int grp = blockIdx.z;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp >> 2;
    const unsigned int nw = warp & 3u;
    const unsigned int wm = mw * 32u;
    const unsigned int wn = nw * 32u;
    const unsigned int out_width = gridDim.z * o_rank;
    const unsigned int sf_blks = out_width >> 5;
    const unsigned int n0 = grp * o_rank + nt * 128u;
    if (m0 >= q_rows) return;
    const unsigned int m_valid = min(128u, q_rows - m0);

    extern __shared__ __align__(16) unsigned char sm[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm);
    constexpr unsigned int ST = 128u * 128u;          // 16,384 B
    constexpr unsigned int OFF_A = 0u;
    constexpr unsigned int OFF_B = 2u * ST;           // 32,768 B
    constexpr unsigned int OFF_SFA = 4u * ST;         // 65,536 B (2 * 512 B = 1,024 B)
    constexpr unsigned int OFF_SFB = OFF_SFA + 1024u; // 66,560 B (2 * 512 B = 1,024 B) -> 67,584 B

    const unsigned char* a_grp =
        a_codes_base + (size_t)grp * code_stride + (size_t)(q_local + m0) * 4096ull;
    const unsigned char* sf_grp = a_sfs_base + (size_t)grp * sf_stride;
    const unsigned char* w_grp = w_data_base + (size_t)n0 * 4096ull;
    const unsigned char* ws_grp = w_sfs_base + (size_t)n0 * 128ull;

    if (m_valid < 128u) {
        for (unsigned int u = tid + m_valid * 8u; u < 128u * 8u; u += 512u) {
            const unsigned int r = u >> 3, c = u & 7u, sw = c ^ (r & 7u);
            reinterpret_cast<uint4*>(sm + OFF_A)[r * 8u + sw] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(sm + OFF_A + ST)[r * 8u + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue = [&](unsigned int st, unsigned int ks) {
        const unsigned int k_off = ks << 7;
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            const unsigned int u = it * 512u + tid;
            const unsigned int r = u >> 3, c = u & 7u, sw = (c ^ (r & 7u)) << 4;
            if (r < m_valid) {
                asm volatile(
                    "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                    :: "r"(sm_at + OFF_A + st * ST + r * 128u + sw),
                       "l"(a_grp + (size_t)r * 4096ull + k_off + (c << 4))
                    : "memory");
            }
            asm volatile(
                "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                :: "r"(sm_at + OFF_B + st * ST + r * 128u + sw),
                   "l"(w_grp + (size_t)r * 4096ull + k_off + (c << 4))
                : "memory");
        }
        cq_cp_commit();
        unsigned int* sfa_s = reinterpret_cast<unsigned int*>(sm + OFF_SFA + st * 512u);
        unsigned int* sfb_s = reinterpret_cast<unsigned int*>(sm + OFF_SFB + st * 512u);
        if (tid < 128u) {
            sfa_s[tid] = (tid < m_valid)
                ? __ldg(reinterpret_cast<const unsigned int*>(
                      sf_grp + mx_sf_offset(q_local + m0 + tid, ks << 2, 128u)))
                : 0x7F7F7F7Fu;
        } else if (tid < 256u) {
            const unsigned int nr = tid - 128u;
            sfb_s[nr] = __ldg(reinterpret_cast<const unsigned int*>(
                ws_grp + (size_t)nr * 128ull + (ks << 2)));
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    issue(0u, 0u);
    cq_cp_wait0();
    __syncthreads();

    const unsigned int a_lr = lane & 15u, a_lc = lane >> 4;
    const unsigned int b_lr = (lane & 7u) + ((lane & 16u) ? 8u : 0u), b_lc = (lane >> 3) & 1u;
    const unsigned int as_off = g + 8u * (t & 1u);
    unsigned int cur = 0u;

    #pragma unroll 1
    for (unsigned int ks = 0u; ks < 32u; ++ks) {
        const unsigned int nxt = cur ^ 1u;
        if (ks + 1u < 32u) issue(nxt, ks + 1u);

        const unsigned int a_st = sm_at + OFF_A + cur * ST;
        const unsigned int b_st = sm_at + OFF_B + cur * ST;
        const unsigned int* sfa_s = reinterpret_cast<const unsigned int*>(sm + OFF_SFA + cur * 512u);
        const unsigned int* sfb_s = reinterpret_cast<const unsigned int*>(sm + OFF_SFB + cur * 512u);

        const unsigned int sa0 = sfa_s[wm + 0u + as_off];
        const unsigned int sa1 = sfa_s[wm + 16u + as_off];
        const unsigned int sb0 = sfb_s[wn + 0u + g];
        const unsigned int sb1 = sfb_s[wn + 8u + g];
        const unsigned int sb2 = sfb_s[wn + 16u + g];
        const unsigned int sb3 = sfb_s[wn + 24u + g];

        #pragma unroll
        for (unsigned int k32 = 0u; k32 < 4u; ++k32) {
            unsigned int a0[4], a1[4], b0[4], b1[4];
            const unsigned int r0 = wm + 0u + a_lr, r1 = wm + 16u + a_lr;
            cq_ldmatrix_x4(a0, a_st + r0 * 128u + (((k32 * 2u + a_lc) ^ (r0 & 7u)) << 4));
            cq_ldmatrix_x4(a1, a_st + r1 * 128u + (((k32 * 2u + a_lc) ^ (r1 & 7u)) << 4));
            const unsigned int br0 = wn + b_lr, br1 = wn + 16u + b_lr;
            cq_ldmatrix_x4(b0, b_st + br0 * 128u + (((k32 * 2u + b_lc) ^ (br0 & 7u)) << 4));
            cq_ldmatrix_x4(b1, b_st + br1 * 128u + (((k32 * 2u + b_lc) ^ (br1 & 7u)) << 4));

            if (k32 == 0u) {
                cq_mma_fp8<0, 0>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<0, 0>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<0, 0>(acc[0][1], a0, b0[2], b0[3], sa0, sb1);
                cq_mma_fp8<0, 0>(acc[1][1], a1, b0[2], b0[3], sa1, sb1);
                cq_mma_fp8<0, 0>(acc[0][2], a0, b1[0], b1[1], sa0, sb2);
                cq_mma_fp8<0, 0>(acc[1][2], a1, b1[0], b1[1], sa1, sb2);
                cq_mma_fp8<0, 0>(acc[0][3], a0, b1[2], b1[3], sa0, sb3);
                cq_mma_fp8<0, 0>(acc[1][3], a1, b1[2], b1[3], sa1, sb3);
            } else if (k32 == 1u) {
                cq_mma_fp8<1, 1>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<1, 1>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<1, 1>(acc[0][1], a0, b0[2], b0[3], sa0, sb1);
                cq_mma_fp8<1, 1>(acc[1][1], a1, b0[2], b0[3], sa1, sb1);
                cq_mma_fp8<1, 1>(acc[0][2], a0, b1[0], b1[1], sa0, sb2);
                cq_mma_fp8<1, 1>(acc[1][2], a1, b1[0], b1[1], sa1, sb2);
                cq_mma_fp8<1, 1>(acc[0][3], a0, b1[2], b1[3], sa0, sb3);
                cq_mma_fp8<1, 1>(acc[1][3], a1, b1[2], b1[3], sa1, sb3);
            } else if (k32 == 2u) {
                cq_mma_fp8<2, 2>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<2, 2>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<2, 2>(acc[0][1], a0, b0[2], b0[3], sa0, sb1);
                cq_mma_fp8<2, 2>(acc[1][1], a1, b0[2], b0[3], sa1, sb1);
                cq_mma_fp8<2, 2>(acc[0][2], a0, b1[0], b1[1], sa0, sb2);
                cq_mma_fp8<2, 2>(acc[1][2], a1, b1[0], b1[1], sa1, sb2);
                cq_mma_fp8<2, 2>(acc[0][3], a0, b1[2], b1[3], sa0, sb3);
                cq_mma_fp8<2, 2>(acc[1][3], a1, b1[2], b1[3], sa1, sb3);
            } else {
                cq_mma_fp8<3, 3>(acc[0][0], a0, b0[0], b0[1], sa0, sb0);
                cq_mma_fp8<3, 3>(acc[1][0], a1, b0[0], b0[1], sa1, sb0);
                cq_mma_fp8<3, 3>(acc[0][1], a0, b0[2], b0[3], sa0, sb1);
                cq_mma_fp8<3, 3>(acc[1][1], a1, b0[2], b0[3], sa1, sb1);
                cq_mma_fp8<3, 3>(acc[0][2], a0, b1[0], b1[1], sa0, sb2);
                cq_mma_fp8<3, 3>(acc[1][2], a1, b1[0], b1[1], sa1, sb2);
                cq_mma_fp8<3, 3>(acc[0][3], a0, b1[2], b1[3], sa0, sb3);
                cq_mma_fp8<3, 3>(acc[1][3], a1, b1[2], b1[3], sa1, sb3);
            }
        }

        cur = nxt;
        if (ks + 1u < 32u) {
            cq_cp_wait0();
            __syncthreads();
        }
    }
    __syncthreads();

    const unsigned int blk_out = (n0 + wn) >> 5;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const unsigned int r_lo = wm + mi * 16u + g;
        const unsigned int r_hi = r_lo + 8u;
        float vlo[8], vhi[8];
        float alo = 0.0f, ahi = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            vlo[2 * ni + 0] = __bfloat162float(__float2bfloat16(acc[mi][ni][0]));
            vlo[2 * ni + 1] = __bfloat162float(__float2bfloat16(acc[mi][ni][1]));
            vhi[2 * ni + 0] = __bfloat162float(__float2bfloat16(acc[mi][ni][2]));
            vhi[2 * ni + 1] = __bfloat162float(__float2bfloat16(acc[mi][ni][3]));
            alo = fmaxf(alo, fmaxf(fabsf(vlo[2 * ni]), fabsf(vlo[2 * ni + 1])));
            ahi = fmaxf(ahi, fmaxf(fabsf(vhi[2 * ni]), fabsf(vhi[2 * ni + 1])));
        }
        alo = fmaxf(alo, __shfl_xor_sync(0xffffffffu, alo, 1));
        alo = fmaxf(alo, __shfl_xor_sync(0xffffffffu, alo, 2));
        ahi = fmaxf(ahi, __shfl_xor_sync(0xffffffffu, ahi, 1));
        ahi = fmaxf(ahi, __shfl_xor_sync(0xffffffffu, ahi, 2));
        const int elo = mx_e8m0_exponent(alo);
        const int ehi = mx_e8m0_exponent(ahi);
        const unsigned char slo = (unsigned char)(elo + 127);
        const unsigned char shi = (unsigned char)(ehi + 127);
        const float ilo = mx_inv_scale(elo);
        const float ihi = mx_inv_scale(ehi);

        unsigned short* dlo = reinterpret_cast<unsigned short*>(sm + r_lo * 128u + wn);
        unsigned short* dhi = reinterpret_cast<unsigned short*>(sm + r_hi * 128u + wn);
        dlo[0u + t] = dsv41_cvt_f32x2_e4m3x2(vlo[0] * ilo, vlo[1] * ilo);
        dlo[4u + t] = dsv41_cvt_f32x2_e4m3x2(vlo[2] * ilo, vlo[3] * ilo);
        dlo[8u + t] = dsv41_cvt_f32x2_e4m3x2(vlo[4] * ilo, vlo[5] * ilo);
        dlo[12u + t] = dsv41_cvt_f32x2_e4m3x2(vlo[6] * ilo, vlo[7] * ilo);
        dhi[0u + t] = dsv41_cvt_f32x2_e4m3x2(vhi[0] * ihi, vhi[1] * ihi);
        dhi[4u + t] = dsv41_cvt_f32x2_e4m3x2(vhi[2] * ihi, vhi[3] * ihi);
        dhi[8u + t] = dsv41_cvt_f32x2_e4m3x2(vhi[4] * ihi, vhi[5] * ihi);
        dhi[12u + t] = dsv41_cvt_f32x2_e4m3x2(vhi[6] * ihi, vhi[7] * ihi);
        if (t == 0u) {
            out_sf[mx_sf_offset(m0 + r_lo, blk_out, sf_blks)] = (r_lo < m_valid) ? slo : 0u;
            out_sf[mx_sf_offset(m0 + r_hi, blk_out, sf_blks)] = (r_hi < m_valid) ? shi : 0u;
        }
    }
    __syncthreads();
    for (unsigned int u = tid; u < m_valid * 8u; u += 512u) {
        const unsigned int r = u >> 3, c = u & 7u;
        cq_st_cs_u4(
            reinterpret_cast<uint4*>(
                out_q + (size_t)(m0 + r) * (size_t)out_width + n0) + c,
            reinterpret_cast<const uint4*>(sm)[u]);
    }
}
