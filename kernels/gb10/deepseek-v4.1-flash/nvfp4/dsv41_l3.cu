// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash SM121 native block-scaled (`mxf8f6f4`) kernels with
// cache-line coalesced L1 (FP8: 8 rows x 64 K = 512 B) and L3 (FP4: 16 rows
// x 64 K = 512 B) weight tiling.
//
// Why L1 / L3 tiling matters on GB10 LPDDR5X:
//   Row-major FP4/FP8 GEMVs issue strided 32-byte or 64-byte reads across
//   8-16 disjoint rows, shattering DRAM row-buffer locality (~110 GB/s).
//   Packing each 8x64 (FP8) or 16x64 (FP4) tile contiguously into 512 bytes
//   lets every warp load a full tile in a single coalesced
//   `ld.global.nc.L1::no_allocate.v4.u32` (32 lanes x 16 B = 512 B = 4 full
//   128-byte cache lines), saturating LPDDR5X at ~225-230 GB/s (~97% peak).
//
//   For L3 (FP4), each packed byte stores low nibble = k_lo (k in 0..15) and
//   high nibble = k_hi (k in 16..31) for the lane's 4 k-slots, so runtime
//   unpacking into SM121 `mma.sync...mxf8f6f4...e4m3.e2m1` operands takes
//   exactly two 1-cycle bitwise ops:
//     b0 = (p & 0x0F0F0F0Fu) << 2;
//     b1 = (p & 0xF0F0F0F0u) >> 2;
//   with zero shared memory or ldmatrix staging for weights.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "dsv41_common.cuh"

// ---------------------------------------------------------------------------
// Low-level SM121 streaming loads & mxf8f6f4 MMA primitives
// ---------------------------------------------------------------------------

static __device__ __forceinline__ uint4 l3_ld_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ unsigned int l3_ld_u32(const void* p) {
    unsigned int v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ unsigned int l3_ld_u16(const void* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return (unsigned int)v;
}

static __device__ __forceinline__ void l3_mma_fp4(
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

static __device__ __forceinline__ void l3_mma_fp8(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned short a_byte, unsigned int sfb, unsigned short b_byte) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3"
        ".f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},"
        "{%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(a_byte),
          "h"((unsigned short)0), "r"(sfb), "h"(b_byte), "h"((unsigned short)0));
}

static __device__ __forceinline__ unsigned int l3_pack_fp4_row(
    const unsigned char* row_ptr, unsigned int k_base, unsigned int t) {
    // Low 4 nibbles: k_base + 4*t + 0..3 -> 2 bytes at (k_base + 4*t) / 2.
    // High 4 nibbles: k_base + 16 + 4*t + 0..3 -> 2 bytes at (k_base + 16 + 4*t) / 2.
    const unsigned int lo_off = (k_base >> 1) + 2u * t;
    const unsigned int hi_off = lo_off + 8u;
    const unsigned int lo0 = row_ptr[lo_off];
    const unsigned int lo1 = row_ptr[lo_off + 1u];
    const unsigned int hi0 = row_ptr[hi_off];
    const unsigned int hi1 = row_ptr[hi_off + 1u];
    const unsigned int b0 = (lo0 & 0xFu) | ((hi0 & 0xFu) << 4);
    const unsigned int b1 = ((lo0 >> 4) & 0xFu) | (hi0 & 0xF0u);
    const unsigned int b2 = (lo1 & 0xFu) | ((hi1 & 0xFu) << 4);
    const unsigned int b3 = ((lo1 >> 4) & 0xFu) | (hi1 & 0xF0u);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// ---------------------------------------------------------------------------
// 1. Load-time tiling kernels: L3 (FP4 16x64) and L1 (FP8 8x64)
// ---------------------------------------------------------------------------

// Tile row-major FP4 [N, K/2] + scales [N, K/32] into L3 [N/16, K/64, 512 B]
// + [N/16, K/64, 32 B]. N % 16 == 0, K % 64 == 0.
// Grid: (N / 16, K / 64), Block: 32 (one warp per tile).
extern "C" __global__ void dsv41_tile_fp4(
    const unsigned char* __restrict__ src_data,
    const unsigned char* __restrict__ src_scales,
    unsigned char* __restrict__ dst_data,
    unsigned char* __restrict__ dst_scales,
    unsigned int N,
    unsigned int K) {
    const unsigned int n16 = blockIdx.x;
    const unsigned int kp = blockIdx.y;
    const unsigned int n_kp = K >> 6;
    if (n16 >= (N >> 4) || kp >= n_kp) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int row0 = (n16 << 4) + g;
    const unsigned int row1 = row0 + 8u;
    const size_t row_bytes = K >> 1;
    const unsigned char* r0 = src_data + (size_t)row0 * row_bytes;
    const unsigned char* r1 = src_data + (size_t)row1 * row_bytes;
    const unsigned int k0 = kp << 6;
    uint4 out;
    out.x = l3_pack_fp4_row(r0, k0, t);
    out.y = l3_pack_fp4_row(r1, k0, t);
    out.z = l3_pack_fp4_row(r0, k0 + 32u, t);
    out.w = l3_pack_fp4_row(r1, k0 + 32u, t);
    const size_t tile = (size_t)n16 * n_kp + kp;
    *reinterpret_cast<uint4*>(dst_data + tile * 512ull + lane * 16u) = out;
    if (t == 0u) {
        const size_t sb = K >> 5;
        const unsigned int s0 = src_scales[(size_t)row0 * sb + 2u * kp];
        const unsigned int s1 = src_scales[(size_t)row1 * sb + 2u * kp];
        const unsigned int s2 = src_scales[(size_t)row0 * sb + 2u * kp + 1u];
        const unsigned int s3 = src_scales[(size_t)row1 * sb + 2u * kp + 1u];
        *reinterpret_cast<unsigned int*>(dst_scales + tile * 32ull + g * 4u) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Tile row-major FP8 [N, K] + scales [N, K/32] into L1 [N/8, K/64, 512 B]
// + [N/8, K/64, 16 B]. N % 8 == 0, K % 64 == 0.
// Grid: (N / 8, K / 64), Block: 32 (one warp per tile).
extern "C" __global__ void dsv41_tile_fp8(
    const unsigned char* __restrict__ src_data,
    const unsigned char* __restrict__ src_scales,
    unsigned char* __restrict__ dst_data,
    unsigned char* __restrict__ dst_scales,
    unsigned int N,
    unsigned int K) {
    const unsigned int n8 = blockIdx.x;
    const unsigned int kp = blockIdx.y;
    const unsigned int n_kp = K >> 6;
    if (n8 >= (N >> 3) || kp >= n_kp) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int row = (n8 << 3) + g;
    const unsigned char* rp = src_data + (size_t)row * K + (kp << 6);
    uint4 out;
    out.x = *reinterpret_cast<const unsigned int*>(rp + 4u * t);
    out.y = *reinterpret_cast<const unsigned int*>(rp + 16u + 4u * t);
    out.z = *reinterpret_cast<const unsigned int*>(rp + 32u + 4u * t);
    out.w = *reinterpret_cast<const unsigned int*>(rp + 48u + 4u * t);
    const size_t tile = (size_t)n8 * n_kp + kp;
    *reinterpret_cast<uint4*>(dst_data + tile * 512ull + lane * 16u) = out;
    if (t == 0u) {
        const size_t sb = K >> 5;
        const unsigned int s0 = src_scales[(size_t)row * sb + 2u * kp];
        const unsigned int s1 = src_scales[(size_t)row * sb + 2u * kp + 1u];
        *reinterpret_cast<unsigned short*>(dst_scales + tile * 16ull + g * 2u) =
            (unsigned short)(s0 | (s1 << 8));
    }
}

// ---------------------------------------------------------------------------
// 2. Fast activation quantization BF16 -> MXFP8 E4M3 + E8M0 (1..16 rows)
// ---------------------------------------------------------------------------

// Quantize x [M, K] BF16 -> codes [M, K] E4M3 + scales [M, K/32] E8M0 using
// DeepSeek-V4.1's exact rounding (dsv41_fp8_scale / dsv41_round_e4m3).
// One warp per 32 values; Grid (ceil((M * K/32) / 8), 1, 1), Block 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_act_quant_mx(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales,
    unsigned int M,
    unsigned int K) {
    atlas_pdl_enter();
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int total_blocks = M * (K >> 5);
    if (warp >= total_blocks) return;
    const float v = __bfloat162float(x[(size_t)warp * 32u + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = dsv41_fp8_scale(amax);
    const float scaled = fminf(fmaxf(v / scale, -448.0f), 448.0f);
    const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
        dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3);
    codes[(size_t)warp * 32u + lane] = code;
    if (lane == 0u) scales[warp] = (unsigned char)(dsv41_exponent(scale) + 127);
}

// Quantize gathered pieces [PARTS, M, piece] BF16 -> contiguous [M, K] MXFP8
// (K = PARTS * piece, piece % 32 == 0), e.g. Engram values into L1 wkv.
// Grid (ceil((M * K/32) / 8), 1, 1), Block 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_act_quant_pieces_mx(
    const __nv_bfloat16* __restrict__ x_parts,
    unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales,
    unsigned int M,
    unsigned int piece,
    unsigned int K) {
    atlas_pdl_enter();
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int sb_k = K >> 5;
    const unsigned int total_blocks = M * sb_k;
    if (warp >= total_blocks) return;
    const unsigned int r = warp / sb_k;
    const unsigned int blk = warp % sb_k;
    const unsigned int col = blk * 32u + lane;
    const unsigned int p = col / piece;
    const unsigned int pc = col % piece;
    const float v = __bfloat162float(x_parts[((size_t)p * M + r) * piece + pc]);
    float amax = fabsf(v);
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = dsv41_fp8_scale(amax);
    const float scaled = fminf(fmaxf(v / scale, -448.0f), 448.0f);
    const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
        dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3);
    codes[(size_t)warp * 32u + lane] = code;
    if (lane == 0u) scales[warp] = (unsigned char)(dsv41_exponent(scale) + 127);
}

// ---------------------------------------------------------------------------
// 3. SM121 L1 FP8 GEMV for 1 <= M <= 16 (single, two-proj, group-diag)
// ---------------------------------------------------------------------------

// Helper: load a0 (k0 = 64*kp + 0..31) and a1 (k1 = 64*kp + 32..63) + sfa
// (byte 0 = k0, byte 1 = k1) for rows 0..M-1 from contiguous E4M3 codes/sf.
static __device__ __forceinline__ void l3_load_act_64(
    const unsigned char* codes, const unsigned char* sf, unsigned int M, unsigned int K,
    unsigned int kp, unsigned int g, unsigned int t, unsigned int lane,
    unsigned int (&a0)[4], unsigned int (&a1)[4], unsigned int& sfa) {
    const unsigned int k_off = kp << 6;
    if (g < M) {
        const unsigned char* r0 = codes + (size_t)g * K + k_off;
        a0[0] = *reinterpret_cast<const unsigned int*>(r0 + 4u * t);
        a0[2] = *reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t);
        a1[0] = *reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t);
        a1[2] = *reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t);
    } else {
        a0[0] = 0u; a0[2] = 0u; a1[0] = 0u; a1[2] = 0u;
    }
    if (g + 8u < M) {
        const unsigned char* r1 = codes + (size_t)(g + 8u) * K + k_off;
        a0[1] = *reinterpret_cast<const unsigned int*>(r1 + 4u * t);
        a0[3] = *reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t);
        a1[1] = *reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t);
        a1[3] = *reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t);
    } else {
        a0[1] = 0u; a0[3] = 0u; a1[1] = 0u; a1[3] = 0u;
    }
    const unsigned int sf_row = g + 8u * (lane & 1u);
    if (sf_row < M) {
        sfa = (unsigned int)(*reinterpret_cast<const unsigned short*>(
            sf + (size_t)sf_row * (K >> 5) + 2u * kp));
    } else {
        sfa = 0u;
    }
}

// Core 8-warp K-split L1 FP8 GEMV for 1 N8-tile (8 output rows) and M <= 16.
// Writes reduced FP32 partials to sm[8][16][8] (reduced after __syncthreads).
static __device__ __forceinline__ void l1_gemv_n8_core(
    const unsigned char* act_q, const unsigned char* act_sf,
    const unsigned char* w_l1, const unsigned char* s_l1,
    unsigned int M, unsigned int K, unsigned int n8,
    float (&sm)[8][16][8]) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned char* w_base = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < n_kp) {
        // 2-step software pipeline across 8 K-warps (saturates GB10 DRAM on short & long K).
        uint4 w0 = l3_ld_v4(w_base + (size_t)warp * 512ull);
        unsigned int s0 = l3_ld_u16(s_base + (size_t)warp * 16ull);
        uint4 w1;
        unsigned int s1 = 0u;
        if (warp + 8u < n_kp) {
            w1 = l3_ld_v4(w_base + (size_t)(warp + 8u) * 512ull);
            s1 = l3_ld_u16(s_base + (size_t)(warp + 8u) * 16ull);
        }
        for (unsigned int kp = warp; kp < n_kp; kp += 8u) {
            uint4 w2;
            unsigned int s2 = 0u;
            if (kp + 16u < n_kp) {
                w2 = l3_ld_v4(w_base + (size_t)(kp + 16u) * 512ull);
                s2 = l3_ld_u16(s_base + (size_t)(kp + 16u) * 16ull);
            }
            unsigned int a0[4], a1[4], sfa;
            l3_load_act_64(act_q, act_sf, M, K, kp, g, t, lane, a0, a1, sfa);
            l3_mma_fp8(acc, a0, w0.x, w0.y, sfa, 0, s0, 0);
            l3_mma_fp8(acc, a1, w0.z, w0.w, sfa, 1, s0, 1);
            w0 = w1; s0 = s1;
            w1 = w2; s1 = s2;
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc[0];
        sm[warp][g][2u * t + 1u] = acc[1];
    }
    if (g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc[2];
        sm[warp][g + 8u][2u * t + 1u] = acc[3];
    }
    __syncthreads();
}

// L1 FP8 GEMV: out_mode:
//   0 -> BF16 row-major [M, out_stride]
//   1 -> FP32 row-major [M, out_stride]
//   2 -> BF16 SublayerParts [4, M, N/4] (for in-place all_reduce_bf16!)
// Grid: (N / 8, 1, 1), Block: 256 (8 warps). M in 1..16, N % 8 == 0, K % 64 == 0.
extern "C" __global__ void __launch_bounds__(256) dsv41_fp8_gemv_mx(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_l1,
    const unsigned char* __restrict__ s_l1,
    void* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride,
    unsigned int out_mode) {
    atlas_pdl_enter();
    __shared__ float sm[8][16][8];
    const unsigned int n8 = blockIdx.x;
    if (n8 >= (N >> 3)) return;
    l1_gemv_n8_core(act_q, act_sf, w_l1, s_l1, M, K, n8, sm);
    const unsigned int tid = threadIdx.x;
    const unsigned int total = M * 8u;
    if (tid < total) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c])) +
                          ((sm[4][r][c] + sm[5][r][c]) + (sm[6][r][c] + sm[7][r][c]));
        const unsigned int col = (n8 << 3) + c;
        if (out_mode == 0u) {
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)r * out_stride + col] =
                __float2bfloat16(sum);
        } else if (out_mode == 1u) {
            reinterpret_cast<float*>(out)[(size_t)r * out_stride + col] = sum;
        } else {
            const unsigned int part_n = N >> 2;
            const unsigned int p = col / part_n, pcol = col % part_n;
            reinterpret_cast<__nv_bfloat16*>(out)[((size_t)p * M + r) * part_n + pcol] =
                __float2bfloat16(sum);
        }
    }
}

// Fused two-projection L1 FP8 GEMV (e.g. wq_a + wkv).
// Grid: ((na + nb) / 8, 1, 1), Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256) dsv41_fp8_gemv_two_mx(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ wa_l1,
    const unsigned char* __restrict__ sa_l1,
    __nv_bfloat16* __restrict__ out_a,
    unsigned int na,
    const unsigned char* __restrict__ wb_l1,
    const unsigned char* __restrict__ sb_l1,
    __nv_bfloat16* __restrict__ out_b,
    unsigned int nb,
    unsigned int M,
    unsigned int K,
    unsigned int stride_a,
    unsigned int stride_b) {
    atlas_pdl_enter();
    __shared__ float sm[8][16][8];
    const unsigned int na8 = na >> 3;
    const bool is_b = blockIdx.x >= na8;
    const unsigned int n8 = is_b ? (blockIdx.x - na8) : blockIdx.x;
    if (is_b && n8 >= (nb >> 3)) return;
    l1_gemv_n8_core(
        act_q, act_sf,
        is_b ? wb_l1 : wa_l1,
        is_b ? sb_l1 : sa_l1,
        M, K, n8, sm);
    const unsigned int tid = threadIdx.x;
    if (tid < M * 8u) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c])) +
                          ((sm[4][r][c] + sm[5][r][c]) + (sm[6][r][c] + sm[7][r][c]));
        __nv_bfloat16* dst = is_b ? out_b : out_a;
        const unsigned int stride = is_b ? stride_b : stride_a;
        dst[(size_t)r * stride + (n8 << 3) + c] = __float2bfloat16(sum);
    }
}

// Block-diagonal L1 FP8 GEMV for wo_a (`groups` groups, each [n, k] FP8 on
// input [M, groups, k] BF16 -> quantized on-the-fly into act_q/act_sf first,
// or from pre-quantized act_q [M, groups * k], act_sf [M, groups * k / 32]).
// Writes BF16 [M, groups, n]. Grid: (n / 8, groups, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) dsv41_fp8_gemv_groups_mx(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_l1,
    const unsigned char* __restrict__ s_l1,
    __nv_bfloat16* __restrict__ out,
    unsigned int M,
    unsigned int groups,
    unsigned int n,
    unsigned int k) {
    atlas_pdl_enter();
    __shared__ float sm[4][16][8];
    const unsigned int n8 = blockIdx.x, grp = blockIdx.y;
    if (n8 >= (n >> 3) || grp >= groups) return;
    const unsigned int n_kp = k >> 6;
    const size_t w_grp = (size_t)grp * (n >> 3) * n_kp * 512ull;
    const size_t s_grp = (size_t)grp * (n >> 3) * n_kp * 16ull;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned char* w_base = w_l1 + w_grp + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l1 + s_grp + (size_t)n8 * n_kp * 16ull + g * 2u;
    const unsigned int full_k = groups * k;
    const unsigned int full_sb = full_k >> 5;
    const unsigned int grp_k = grp * k;
    const unsigned int grp_sb = grp_k >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < n_kp) {
        uint4 w0 = l3_ld_v4(w_base + (size_t)warp * 512ull);
        unsigned int s0 = l3_ld_u16(s_base + (size_t)warp * 16ull);
        uint4 w1;
        unsigned int s1 = 0u;
        if (warp + 4u < n_kp) {
            w1 = l3_ld_v4(w_base + (size_t)(warp + 4u) * 512ull);
            s1 = l3_ld_u16(s_base + (size_t)(warp + 4u) * 16ull);
        }
        for (unsigned int kp = warp; kp < n_kp; kp += 4u) {
            uint4 w2;
            unsigned int s2 = 0u;
            if (kp + 8u < n_kp) {
                w2 = l3_ld_v4(w_base + (size_t)(kp + 8u) * 512ull);
                s2 = l3_ld_u16(s_base + (size_t)(kp + 8u) * 16ull);
            }
            unsigned int a0[4], a1[4], sfa;
            const unsigned int k_off = grp_k + (kp << 6);
            if (g < M) {
                const unsigned char* r0 = act_q + (size_t)g * full_k + k_off;
                a0[0] = *reinterpret_cast<const unsigned int*>(r0 + 4u * t);
                a0[2] = *reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t);
                a1[0] = *reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t);
                a1[2] = *reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t);
            } else {
                a0[0] = 0u; a0[2] = 0u; a1[0] = 0u; a1[2] = 0u;
            }
            if (g + 8u < M) {
                const unsigned char* r1 = act_q + (size_t)(g + 8u) * full_k + k_off;
                a0[1] = *reinterpret_cast<const unsigned int*>(r1 + 4u * t);
                a0[3] = *reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t);
                a1[1] = *reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t);
                a1[3] = *reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t);
            } else {
                a0[1] = 0u; a0[3] = 0u; a1[1] = 0u; a1[3] = 0u;
            }
            const unsigned int sf_row = g + 8u * (lane & 1u);
            if (sf_row < M) {
                sfa = (unsigned int)(*reinterpret_cast<const unsigned short*>(
                    act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp));
            } else {
                sfa = 0u;
            }
            l3_mma_fp8(acc, a0, w0.x, w0.y, sfa, 0, s0, 0);
            l3_mma_fp8(acc, a1, w0.z, w0.w, sfa, 1, s0, 1);
            w0 = w1; s0 = s1;
            w1 = w2; s1 = s2;
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc[0];
        sm[warp][g][2u * t + 1u] = acc[1];
    }
    if (g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc[2];
        sm[warp][g + 8u][2u * t + 1u] = acc[3];
    }
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    if (tid < M * 8u) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
        out[((size_t)r * groups + grp) * n + (n8 << 3) + c] = __float2bfloat16(sum);
    }
}

// Fused block-diagonal L1 FP8 GEMV (`wo_a`) outputting MXFP8 codes+scales
// directly for `wo_b`, eliminating the BF16 `o_low` round-trip and separate
// `dsv41_act_quant_mx` launch (1 CTA = 32 output rows = 1 MXFP8 scale block).
// Grid: (n / 32, groups, 1), Block: 512 (16 warps = 4 N8 x 4 K-split).
extern "C" __global__ void __launch_bounds__(512) dsv41_fp8_gemv_groups_mx_q(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_l1,
    const unsigned char* __restrict__ s_l1,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int M,
    unsigned int groups,
    unsigned int n,
    unsigned int k) {
    atlas_pdl_enter();
    __shared__ float sm[4][16][32];
    const unsigned int blk32 = blockIdx.x, grp = blockIdx.y;
    if (blk32 >= (n >> 5) || grp >= groups) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp >> 2;  // 0..3: 4 N8 tiles = 32 rows
    const unsigned int kw = warp & 3u;  // 0..3: 4 K-split warps
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n8 = (blk32 << 2) + ng;
    const unsigned int n_kp = k >> 6;
    const size_t w_grp = (size_t)grp * (n >> 3) * n_kp * 512ull;
    const size_t s_grp = (size_t)grp * (n >> 3) * n_kp * 16ull;
    const unsigned char* w_base = w_l1 + w_grp + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l1 + s_grp + (size_t)n8 * n_kp * 16ull + g * 2u;
    const unsigned int full_k = groups * k;
    const unsigned int full_sb = full_k >> 5;
    const unsigned int grp_k = grp * k;
    const unsigned int grp_sb = grp_k >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (kw < n_kp) {
        uint4 w0 = l3_ld_v4(w_base + (size_t)kw * 512ull);
        unsigned int s0 = l3_ld_u16(s_base + (size_t)kw * 16ull);
        uint4 w1;
        unsigned int s1 = 0u;
        if (kw + 4u < n_kp) {
            w1 = l3_ld_v4(w_base + (size_t)(kw + 4u) * 512ull);
            s1 = l3_ld_u16(s_base + (size_t)(kw + 4u) * 16ull);
        }
        for (unsigned int kp = kw; kp < n_kp; kp += 4u) {
            uint4 w2;
            unsigned int s2 = 0u;
            if (kp + 8u < n_kp) {
                w2 = l3_ld_v4(w_base + (size_t)(kp + 8u) * 512ull);
                s2 = l3_ld_u16(s_base + (size_t)(kp + 8u) * 16ull);
            }
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u}, sfa = 0u;
            const unsigned int k_off = grp_k + (kp << 6);
            if (g < M) {
                const unsigned char* r0 = act_q + (size_t)g * full_k + k_off;
                a0[0] = *reinterpret_cast<const unsigned int*>(r0 + 4u * t);
                a0[2] = *reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t);
                a1[0] = *reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t);
                a1[2] = *reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t);
            }
            if (g + 8u < M) {
                const unsigned char* r1 = act_q + (size_t)(g + 8u) * full_k + k_off;
                a0[1] = *reinterpret_cast<const unsigned int*>(r1 + 4u * t);
                a0[3] = *reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t);
                a1[1] = *reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t);
                a1[3] = *reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t);
            }
            const unsigned int sf_row = g + 8u * (lane & 1u);
            if (sf_row < M) {
                sfa = (unsigned int)(*reinterpret_cast<const unsigned short*>(
                    act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp));
            }
            l3_mma_fp8(acc, a0, w0.x, w0.y, sfa, 0, s0, 0);
            l3_mma_fp8(acc, a1, w0.z, w0.w, sfa, 1, s0, 1);
            w0 = w1; s0 = s1;
            w1 = w2; s1 = s2;
        }
    }
    const unsigned int col0 = ng * 8u + 2u * t;
    if (g < M) {
        sm[kw][g][col0] = acc[0];
        sm[kw][g][col0 + 1u] = acc[1];
    }
    if (g + 8u < M) {
        sm[kw][g + 8u][col0] = acc[2];
        sm[kw][g + 8u][col0 + 1u] = acc[3];
    }
    __syncthreads();
    const unsigned int out_w = groups * n;
    const unsigned int out_sb = out_w >> 5;
    const unsigned int out_blk = grp * (n >> 5) + blk32;
    if (warp < M) {
        // Round to BF16 first (matching exact `wo_a` BF16 -> `act_quant_mx` path!).
        const float v = dsv41_bf16(
            ((sm[0][warp][lane] + sm[1][warp][lane]) + sm[2][warp][lane]) + sm[3][warp][lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = dsv41_fp8_scale(amax);
        const float scaled = fminf(fmaxf(v / scale, -448.0f), 448.0f);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3);
        out_q[(size_t)warp * out_w + out_blk * 32u + lane] = code;
        if (lane == 0u) out_sf[(size_t)warp * out_sb + out_blk] =
            (unsigned char)(dsv41_exponent(scale) + 127);
    }
}

// BF16-activation L1 FP8 GEMV outputting FP32 [M, out_stride] for exact
// `HeadPick`: streams L1-tiled FP8 weights at ~240 GB/s while multiplying
// against UNQUANTIZED BF16 `x` (preserving `row_bounds` mathematical guarantee).
// Grid: (N / 8, 1, 1), Block: 128 (4 warps). M in 1..16, N % 8 == 0, K % 64 == 0.
static __device__ __forceinline__ void l3_dequant_fp8x4_bf16(
    unsigned int w4, float scale, unsigned int& b0, unsigned int& b1) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w4 >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(__half2(h0));
    const float2 f1 = __half22float2(__half2(h1));
    b0 = dsv41_pack2(f0.x * scale, f0.y * scale);
    b1 = dsv41_pack2(f1.x * scale, f1.y * scale);
}

static __device__ __forceinline__ void l3_mma_bf16(
    float (&acc)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128) dsv41_fp8_gemv_bf16_l1(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w_l1,
    const unsigned char* __restrict__ s_l1,
    float* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride) {
    atlas_pdl_enter();
    __shared__ float sm[4][16][8];
    const unsigned int n8 = blockIdx.x;
    if (n8 >= (N >> 3)) return;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned char* w_base = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    const __nv_bfloat16* x_r0 = (g < M) ? x + (size_t)g * K : nullptr;
    const __nv_bfloat16* x_r1 = (g + 8u < M) ? x + (size_t)(g + 8u) * K : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < n_kp) {
        uint4 w0 = l3_ld_v4(w_base + (size_t)warp * 512ull);
        unsigned int s0 = l3_ld_u16(s_base + (size_t)warp * 16ull);
        uint4 w1;
        unsigned int s1 = 0u;
        if (warp + 4u < n_kp) {
            w1 = l3_ld_v4(w_base + (size_t)(warp + 4u) * 512ull);
            s1 = l3_ld_u16(s_base + (size_t)(warp + 4u) * 16ull);
        }
        for (unsigned int kp = warp; kp < n_kp; kp += 4u) {
            uint4 w2;
            unsigned int s2 = 0u;
            if (kp + 8u < n_kp) {
                w2 = l3_ld_v4(w_base + (size_t)(kp + 8u) * 512ull);
                s2 = l3_ld_u16(s_base + (size_t)(kp + 8u) * 16ull);
            }
            const float sf0 = __uint_as_float((s0 & 0xFFu) << 23);
            const float sf1 = __uint_as_float(((s0 >> 8) & 0xFFu) << 23);
            const unsigned int k0 = (kp << 6) + 4u * t;
            const unsigned int w_words[4] = {w0.x, w0.y, w0.z, w0.w};
            const float sfs[4] = {sf0, sf0, sf1, sf1};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned int off = k0 + (unsigned int)q * 16u;
                unsigned int a[4] = {0u, 0u, 0u, 0u};
                if (x_r0) {
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(x_r0 + off));
                    a[0] = v.x; a[2] = v.y;
                }
                if (x_r1) {
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(x_r1 + off));
                    a[1] = v.x; a[3] = v.y;
                }
                unsigned int b0, b1;
                l3_dequant_fp8x4_bf16(w_words[q], sfs[q], b0, b1);
                l3_mma_bf16(acc, a, b0, b1);
            }
            w0 = w1; s0 = s1;
            w1 = w2; s1 = s2;
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc[0];
        sm[warp][g][2u * t + 1u] = acc[1];
    }
    if (g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc[2];
        sm[warp][g + 8u][2u * t + 1u] = acc[3];
    }
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    if (tid < M * 8u) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
        out[(size_t)r * out_stride + (n8 << 3) + c] = sum;
    }
}

// ---------------------------------------------------------------------------
// 4. SM121 L3 MoE Decode/Verify (1 <= M <= 16): union + up_mx + down_mx
// ---------------------------------------------------------------------------

// Compact GPU-resident union of active routed experts for 1 <= M <= 16.
// Supports up to 512 experts and up to 128 unique active experts (16 * 8).
struct Dsv41MoeUnion {
    unsigned int num_active;
    unsigned int experts[128];       // sorted ascending expert IDs
    unsigned short tok_mask[128];    // bit r = 1 iff token r selected experts[u]
    unsigned char tok_cnt[128];      // popc(tok_mask[u]) in 1..16
    unsigned char tok_list[128][16]; // local_idx -> token r in 0..M-1
    unsigned char tok_slot[128][16]; // token r -> local_idx (or 0xFF if absent)
    float tok_w[128][16];            // local_idx -> routing weight
};

// Build Dsv41MoeUnion in a single block (1 block x 256 threads, ~1.5 us).
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_union(
    const unsigned int* __restrict__ chosen,
    const float* __restrict__ weights,
    Dsv41MoeUnion* __restrict__ u,
    unsigned int M,
    unsigned int top_k,
    unsigned int num_experts) {
    atlas_pdl_enter();
    __shared__ unsigned int bits[16]; // 512 bits
    __shared__ unsigned int cnt_sm;
    const unsigned int tid = threadIdx.x;
    if (tid < 16u) bits[tid] = 0u;
    if (tid == 0u) cnt_sm = 0u;
    __syncthreads();
    const unsigned int pairs = M * top_k;
    if (tid < pairs) {
        const unsigned int e = chosen[tid];
        if (e < num_experts) atomicOr(&bits[e >> 5], 1u << (e & 31u));
    }
    __syncthreads();
    // Thread 0 compacts ascending expert IDs (<= 16 words, <= 96 set bits).
    if (tid == 0u) {
        unsigned int n = 0u;
        const unsigned int words = (num_experts + 31u) >> 5;
        for (unsigned int w = 0u; w < words; ++w) {
            unsigned int m = bits[w];
            while (m) {
                const unsigned int b = (unsigned int)__ffs(m) - 1u;
                u->experts[n++] = (w << 5) + b;
                m &= m - 1u;
            }
        }
        u->num_active = n;
        cnt_sm = n;
    }
    __syncthreads();
    // One thread per active expert fills tok_mask / tok_list / tok_slot / tok_w.
    const unsigned int n_active = cnt_sm;
    if (tid < n_active) {
        const unsigned int e = u->experts[tid];
        unsigned int mask = 0u;
        unsigned int lc = 0u;
        #pragma unroll
        for (unsigned int r = 0u; r < 16u; ++r) u->tok_slot[tid][r] = 0xFFu;
        for (unsigned int r = 0u; r < M; ++r) {
            for (unsigned int s = 0u; s < top_k; ++s) {
                if (chosen[r * top_k + s] == e) {
                    mask |= (1u << r);
                    u->tok_list[tid][lc] = (unsigned char)r;
                    u->tok_slot[tid][r] = (unsigned char)lc;
                    u->tok_w[tid][lc] = weights[r * top_k + s];
                    ++lc;
                    break;
                }
            }
        }
        u->tok_mask[tid] = (unsigned short)mask;
        u->tok_cnt[tid] = (unsigned char)lc;
    }
}

// Fused routed (L3 FP4) + shared (L1 FP8) gate/up + SwiGLU + MXFP8 act_quant.
// Each CTA computes 32 consecutive intermediate rows (1 MXFP8 scale block!).
// Grid: (inter_part / 32, max_routed + 1, 1), Block: 256 (8 warps = 2 N16 x 4 K).
//   blockIdx.y < u->num_active: routed expert u = blockIdx.y
//   blockIdx.y == gridDim.y - 1: shared expert (all M tokens, weight = 1.0)
//   other blockIdx.y: early exit!
// Output:
//   routed u: inner_q[(u * 16 + lc) * inter_part + row], inner_sf[(u * 16 + lc) * (inter_part/32) + blk]
//   shared:   shared_q[r * inter_part + row], shared_sf[r * (inter_part/32) + blk]
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_up_mx(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeUnion* __restrict__ u,
    const unsigned char* __restrict__ sw1_l1,
    const unsigned char* __restrict__ ss1_l1,
    const unsigned char* __restrict__ sw3_l1,
    const unsigned char* __restrict__ ss3_l1,
    unsigned char* __restrict__ inner_q,
    unsigned char* __restrict__ inner_sf,
    unsigned char* __restrict__ shared_q,
    unsigned char* __restrict__ shared_sf,
    unsigned int M,
    unsigned int inter_part,
    unsigned int K,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    float limit) {
    atlas_pdl_enter();
    const bool is_shared = (blockIdx.y + 1u == gridDim.y);
    const unsigned int active_u = blockIdx.y;
    if (!is_shared && active_u >= u->num_active) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp >> 2;  // 0: rows 0..15, 1: rows 16..31
    const unsigned int kw = warp & 3u;  // 0..3: K-split
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int sb_k = K >> 5;

    // 4 K-warps x 16 tokens x 32 rows for gate, then up (16 KB shared mem).
    __shared__ float sm_g[4][16][32];
    __shared__ float sm_u[4][16][32];
    __shared__ unsigned char tok_idx[16];
    __shared__ float tok_wt[16];

    unsigned int cnt = M;
    if (is_shared) {
        if (tid < M) {
            tok_idx[tid] = (unsigned char)tid;
            tok_wt[tid] = 1.0f;
        }
    } else {
        cnt = u->tok_cnt[active_u];
        if (tid < cnt) {
            tok_idx[tid] = u->tok_list[active_u][tid];
            tok_wt[tid] = u->tok_w[active_u][tid];
        }
    }
    __syncthreads();

    float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const unsigned int r0_tok = (g < cnt) ? (unsigned int)tok_idx[g] : 0xFFu;
    const unsigned int r1_tok = (g + 8u < cnt) ? (unsigned int)tok_idx[g + 8u] : 0xFFu;
    const unsigned int sf_slot = g + 8u * (lane & 1u);
    const unsigned int sf_tok = (sf_slot < cnt) ? (unsigned int)tok_idx[sf_slot] : 0xFFu;

    if (!is_shared) {
        const unsigned int e = u->experts[active_u];
        const unsigned char* ep = slab + (size_t)e * slab_stride;
        const size_t n16 = (size_t)blockIdx.x * 2ull + ng;
        const size_t tile_off = n16 * n_kp;
        const unsigned char* w1_d = ep + tile_off * 512ull + lane * 16u;
        const unsigned char* w1_s = ep + slab_data + tile_off * 32ull + g * 4u;
        const unsigned char* w3_p = ep + (size_t)(slab_data + slab_scales);
        const unsigned char* w3_d = w3_p + tile_off * 512ull + lane * 16u;
        const unsigned char* w3_s = w3_p + slab_data + tile_off * 32ull + g * 4u;
        if (kw < n_kp) {
            uint4 w1_c = l3_ld_v4(w1_d + (size_t)kw * 512ull);
            unsigned int s1_c = l3_ld_u32(w1_s + (size_t)kw * 32ull);
            uint4 w3_c = l3_ld_v4(w3_d + (size_t)kw * 512ull);
            unsigned int s3_c = l3_ld_u32(w3_s + (size_t)kw * 32ull);
            for (unsigned int kp = kw; kp < n_kp; kp += 4u) {
                uint4 w1_n, w3_n;
                unsigned int s1_n = 0u, s3_n = 0u;
                if (kp + 4u < n_kp) {
                    w1_n = l3_ld_v4(w1_d + (size_t)(kp + 4u) * 512ull);
                    s1_n = l3_ld_u32(w1_s + (size_t)(kp + 4u) * 32ull);
                    w3_n = l3_ld_v4(w3_d + (size_t)(kp + 4u) * 512ull);
                    s3_n = l3_ld_u32(w3_s + (size_t)(kp + 4u) * 32ull);
                }
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (r0_tok != 0xFFu) {
                    const unsigned char* p0 = act_q + (size_t)r0_tok * K + k_off;
                    a0[0] = *reinterpret_cast<const unsigned int*>(p0 + 4u * t);
                    a0[2] = *reinterpret_cast<const unsigned int*>(p0 + 16u + 4u * t);
                    a1[0] = *reinterpret_cast<const unsigned int*>(p0 + 32u + 4u * t);
                    a1[2] = *reinterpret_cast<const unsigned int*>(p0 + 48u + 4u * t);
                }
                if (r1_tok != 0xFFu) {
                    const unsigned char* p1 = act_q + (size_t)r1_tok * K + k_off;
                    a0[1] = *reinterpret_cast<const unsigned int*>(p1 + 4u * t);
                    a0[3] = *reinterpret_cast<const unsigned int*>(p1 + 16u + 4u * t);
                    a1[1] = *reinterpret_cast<const unsigned int*>(p1 + 32u + 4u * t);
                    a1[3] = *reinterpret_cast<const unsigned int*>(p1 + 48u + 4u * t);
                }
                const unsigned int sfa = (sf_tok != 0xFFu)
                    ? (unsigned int)(*reinterpret_cast<const unsigned short*>(
                          act_sf + (size_t)sf_tok * sb_k + 2u * kp))
                    : 0u;
                l3_mma_fp4(acc_g0, a0, (w1_c.x & 0x0F0F0F0Fu) << 2, (w1_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 0);
                l3_mma_fp4(acc_g1, a0, (w1_c.y & 0x0F0F0F0Fu) << 2, (w1_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 1);
                l3_mma_fp4(acc_u0, a0, (w3_c.x & 0x0F0F0F0Fu) << 2, (w3_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 0);
                l3_mma_fp4(acc_u1, a0, (w3_c.y & 0x0F0F0F0Fu) << 2, (w3_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 1);
                l3_mma_fp4(acc_g0, a1, (w1_c.z & 0x0F0F0F0Fu) << 2, (w1_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 2);
                l3_mma_fp4(acc_g1, a1, (w1_c.w & 0x0F0F0F0Fu) << 2, (w1_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 3);
                l3_mma_fp4(acc_u0, a1, (w3_c.z & 0x0F0F0F0Fu) << 2, (w3_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 2);
                l3_mma_fp4(acc_u1, a1, (w3_c.w & 0x0F0F0F0Fu) << 2, (w3_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 3);
                w1_c = w1_n; s1_c = s1_n;
                w3_c = w3_n; s3_c = s3_n;
            }
        }
    } else {
        // Shared expert: L1 FP8 (2 N8-tiles per ng).
        const size_t n8_0 = (size_t)blockIdx.x * 4ull + ng * 2ull;
        const size_t n8_1 = n8_0 + 1ull;
        const unsigned char* w1_0 = sw1_l1 + n8_0 * n_kp * 512ull + lane * 16u;
        const unsigned char* s1_0 = ss1_l1 + n8_0 * n_kp * 16ull + g * 2u;
        const unsigned char* w1_1 = sw1_l1 + n8_1 * n_kp * 512ull + lane * 16u;
        const unsigned char* s1_1 = ss1_l1 + n8_1 * n_kp * 16ull + g * 2u;
        const unsigned char* w3_0 = sw3_l1 + n8_0 * n_kp * 512ull + lane * 16u;
        const unsigned char* s3_0 = ss3_l1 + n8_0 * n_kp * 16ull + g * 2u;
        const unsigned char* w3_1 = sw3_l1 + n8_1 * n_kp * 512ull + lane * 16u;
        const unsigned char* s3_1 = ss3_l1 + n8_1 * n_kp * 16ull + g * 2u;
        if (kw < n_kp) {
            uint4 wg0 = l3_ld_v4(w1_0 + (size_t)kw * 512ull);
            unsigned int sg0 = l3_ld_u16(s1_0 + (size_t)kw * 16ull);
            uint4 wg1 = l3_ld_v4(w1_1 + (size_t)kw * 512ull);
            unsigned int sg1 = l3_ld_u16(s1_1 + (size_t)kw * 16ull);
            uint4 wu0 = l3_ld_v4(w3_0 + (size_t)kw * 512ull);
            unsigned int su0 = l3_ld_u16(s3_0 + (size_t)kw * 16ull);
            uint4 wu1 = l3_ld_v4(w3_1 + (size_t)kw * 512ull);
            unsigned int su1 = l3_ld_u16(s3_1 + (size_t)kw * 16ull);
            for (unsigned int kp = kw; kp < n_kp; kp += 4u) {
                uint4 wg0_n, wg1_n, wu0_n, wu1_n;
                unsigned int sg0_n = 0u, sg1_n = 0u, su0_n = 0u, su1_n = 0u;
                if (kp + 4u < n_kp) {
                    wg0_n = l3_ld_v4(w1_0 + (size_t)(kp + 4u) * 512ull);
                    sg0_n = l3_ld_u16(s1_0 + (size_t)(kp + 4u) * 16ull);
                    wg1_n = l3_ld_v4(w1_1 + (size_t)(kp + 4u) * 512ull);
                    sg1_n = l3_ld_u16(s1_1 + (size_t)(kp + 4u) * 16ull);
                    wu0_n = l3_ld_v4(w3_0 + (size_t)(kp + 4u) * 512ull);
                    su0_n = l3_ld_u16(s3_0 + (size_t)(kp + 4u) * 16ull);
                    wu1_n = l3_ld_v4(w3_1 + (size_t)(kp + 4u) * 512ull);
                    su1_n = l3_ld_u16(s3_1 + (size_t)(kp + 4u) * 16ull);
                }
                unsigned int a0[4], a1[4], sfa;
                l3_load_act_64(act_q, act_sf, M, K, kp, g, t, lane, a0, a1, sfa);
                l3_mma_fp8(acc_g0, a0, wg0.x, wg0.y, sfa, 0, sg0, 0);
                l3_mma_fp8(acc_g0, a1, wg0.z, wg0.w, sfa, 1, sg0, 1);
                l3_mma_fp8(acc_g1, a0, wg1.x, wg1.y, sfa, 0, sg1, 0);
                l3_mma_fp8(acc_g1, a1, wg1.z, wg1.w, sfa, 1, sg1, 1);
                l3_mma_fp8(acc_u0, a0, wu0.x, wu0.y, sfa, 0, su0, 0);
                l3_mma_fp8(acc_u0, a1, wu0.z, wu0.w, sfa, 1, su0, 1);
                l3_mma_fp8(acc_u1, a0, wu1.x, wu1.y, sfa, 0, su1, 0);
                l3_mma_fp8(acc_u1, a1, wu1.z, wu1.w, sfa, 1, su1, 1);
                wg0 = wg0_n; sg0 = sg0_n; wg1 = wg1_n; sg1 = sg1_n;
                wu0 = wu0_n; su0 = su0_n; wu1 = wu1_n; su1 = su1_n;
            }
        }
    }

    // Scatter K-partials into shared memory [4][cnt][32].
    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1 = ng * 16u + 8u + 2u * t;
    if (g < cnt) {
        sm_g[kw][g][c0] = acc_g0[0];      sm_g[kw][g][c0 + 1u] = acc_g0[1];
        sm_g[kw][g][c1] = acc_g1[0];      sm_g[kw][g][c1 + 1u] = acc_g1[1];
        sm_u[kw][g][c0] = acc_u0[0];      sm_u[kw][g][c0 + 1u] = acc_u0[1];
        sm_u[kw][g][c1] = acc_u1[0];      sm_u[kw][g][c1 + 1u] = acc_u1[1];
    }
    if (g + 8u < cnt) {
        sm_g[kw][g + 8u][c0] = acc_g0[2]; sm_g[kw][g + 8u][c0 + 1u] = acc_g0[3];
        sm_g[kw][g + 8u][c1] = acc_g1[2]; sm_g[kw][g + 8u][c1 + 1u] = acc_g1[3];
        sm_u[kw][g + 8u][c0] = acc_u0[2]; sm_u[kw][g + 8u][c0 + 1u] = acc_u0[3];
        sm_u[kw][g + 8u][c1] = acc_u1[2]; sm_u[kw][g + 8u][c1 + 1u] = acc_u1[3];
    }
    __syncthreads();

    // Fused SwiGLU + clamp + weight + MXFP8 E4M3/E8M0 quantization:
    // 1 warp per local token (32 lanes = all 32 rows of this scale block!).
    const unsigned int sb_inter = inter_part >> 5;
    for (unsigned int r = warp; r < cnt; r += 8u) {
        const float gs = ((sm_g[0][r][lane] + sm_g[1][r][lane]) + sm_g[2][r][lane]) + sm_g[3][r][lane];
        const float us = ((sm_u[0][r][lane] + sm_u[1][r][lane]) + sm_u[2][r][lane]) + sm_u[3][r][lane];
        const float v = dsv41_swiglu_one(dsv41_bf16(gs), dsv41_bf16(us), tok_wt[r], limit);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = dsv41_fp8_scale(amax);
        const float scaled = fminf(fmaxf(v / scale, -448.0f), 448.0f);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3);
        const unsigned char sf_code = (unsigned char)(dsv41_exponent(scale) + 127);
        if (is_shared) {
            shared_q[(size_t)r * inter_part + blockIdx.x * 32u + lane] = code;
            if (lane == 0u) shared_sf[(size_t)r * sb_inter + blockIdx.x] = sf_code;
        } else {
            const size_t slot = (size_t)active_u * 16ull + r;
            inner_q[slot * inter_part + blockIdx.x * 32u + lane] = code;
            if (lane == 0u) inner_sf[slot * sb_inter + blockIdx.x] = sf_code;
        }
    }
}

// Fused routed (L3 FP4) + shared (L1 FP8) down-projection with exact ascending
// expert FP32 accumulation directly into BF16 SublayerParts ([4, M, N/4]) or
// FP32 ([M, N], when out_f32 != 0). Eliminates slot_out + slots_sum completely!
// Grid: (N / 32, 1, 1), Block: 192 (6 warps = 2 N16 x 3 K-split: exact 3x
// parallel unroll for DeepSeek-V4.1 inter_part=576 -> n_kp=9!).
extern "C" __global__ void __launch_bounds__(192) dsv41_moe_down_mx(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ shared_q,
    const unsigned char* __restrict__ shared_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeUnion* __restrict__ u,
    const unsigned char* __restrict__ sw2_l1,
    const unsigned char* __restrict__ ss2_l1,
    void* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    unsigned int out_f32) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp / 3u;  // 0: rows 0..15, 1: rows 16..31
    const unsigned int kw = warp % 3u;  // 0..2: 3-way K-split (divides n_kp=9 evenly!)
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = inter_part >> 6;
    const unsigned int sb_k = inter_part >> 5;
    const size_t n16 = (size_t)blockIdx.x * 2ull + ng;
    const size_t tile_off = n16 * n_kp;
    const size_t w2_off = 2ull * (slab_data + slab_scales);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 1. All active routed experts in ascending expert-ID order.
    // Software-pipelined across experts for inter_part=576 (n_kp=9) so expert
    // ai+1's weights are already in flight during expert ai's MMA!
    const unsigned int n_active = u->num_active;
    if (n_kp == 9u && n_active > 0u) {
        const unsigned int e0 = u->experts[0];
        const unsigned char* w2p0 = slab + (size_t)e0 * slab_stride + w2_off;
        const unsigned char* wd0 = w2p0 + tile_off * 512ull + lane * 16u;
        const unsigned char* ws0 = w2p0 + slab_data + tile_off * 32ull + g * 4u;
        uint4 w0 = l3_ld_v4(wd0 + (size_t)kw * 512ull);
        unsigned int sb0 = l3_ld_u32(ws0 + (size_t)kw * 32ull);
        uint4 w1 = l3_ld_v4(wd0 + (size_t)(kw + 3u) * 512ull);
        unsigned int sb1 = l3_ld_u32(ws0 + (size_t)(kw + 3u) * 32ull);
        uint4 w2 = l3_ld_v4(wd0 + (size_t)(kw + 6u) * 512ull);
        unsigned int sb2 = l3_ld_u32(ws0 + (size_t)(kw + 6u) * 32ull);
        for (unsigned int ai = 0u; ai < n_active; ++ai) {
            uint4 nw0, nw1, nw2;
            unsigned int nsb0 = 0u, nsb1 = 0u, nsb2 = 0u;
            if (ai + 1u < n_active) {
                const unsigned int en = u->experts[ai + 1u];
                const unsigned char* w2pn = slab + (size_t)en * slab_stride + w2_off;
                const unsigned char* wdn = w2pn + tile_off * 512ull + lane * 16u;
                const unsigned char* wsn = w2pn + slab_data + tile_off * 32ull + g * 4u;
                nw0 = l3_ld_v4(wdn + (size_t)kw * 512ull);
                nsb0 = l3_ld_u32(wsn + (size_t)kw * 32ull);
                nw1 = l3_ld_v4(wdn + (size_t)(kw + 3u) * 512ull);
                nsb1 = l3_ld_u32(wsn + (size_t)(kw + 3u) * 32ull);
                nw2 = l3_ld_v4(wdn + (size_t)(kw + 6u) * 512ull);
                nsb2 = l3_ld_u32(wsn + (size_t)(kw + 6u) * 32ull);
            }
            const unsigned char s0_loc = (g < M) ? u->tok_slot[ai][g] : 0xFFu;
            const unsigned char s1_loc = (g + 8u < M) ? u->tok_slot[ai][g + 8u] : 0xFFu;
            const unsigned int sf_r = g + 8u * (lane & 1u);
            const unsigned char sf_loc = (sf_r < M) ? u->tok_slot[ai][sf_r] : 0xFFu;
            const size_t base_slot = (size_t)ai * 16ull;
            const uint4 ws_arr[3] = {w0, w1, w2};
            const unsigned int sf_arr[3] = {sb0, sb1, sb2};
            #pragma unroll
            for (unsigned int it = 0u; it < 3u; ++it) {
                const unsigned int kp = kw + 3u * it;
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (s0_loc != 0xFFu) {
                    const unsigned char* p0 = inner_q + (base_slot + s0_loc) * inter_part + k_off;
                    a0[0] = *reinterpret_cast<const unsigned int*>(p0 + 4u * t);
                    a0[2] = *reinterpret_cast<const unsigned int*>(p0 + 16u + 4u * t);
                    a1[0] = *reinterpret_cast<const unsigned int*>(p0 + 32u + 4u * t);
                    a1[2] = *reinterpret_cast<const unsigned int*>(p0 + 48u + 4u * t);
                }
                if (s1_loc != 0xFFu) {
                    const unsigned char* p1 = inner_q + (base_slot + s1_loc) * inter_part + k_off;
                    a0[1] = *reinterpret_cast<const unsigned int*>(p1 + 4u * t);
                    a0[3] = *reinterpret_cast<const unsigned int*>(p1 + 16u + 4u * t);
                    a1[1] = *reinterpret_cast<const unsigned int*>(p1 + 32u + 4u * t);
                    a1[3] = *reinterpret_cast<const unsigned int*>(p1 + 48u + 4u * t);
                }
                const unsigned int sfa = (sf_loc != 0xFFu)
                    ? (unsigned int)(*reinterpret_cast<const unsigned short*>(
                          inner_sf + (base_slot + sf_loc) * sb_k + 2u * kp))
                    : 0u;
                const uint4 w = ws_arr[it];
                const unsigned int sfb = sf_arr[it];
                l3_mma_fp4(acc0, a0, (w.x & 0x0F0F0F0Fu) << 2, (w.x & 0xF0F0F0F0u) >> 2, sfa, 0, sfb, 0);
                l3_mma_fp4(acc1, a0, (w.y & 0x0F0F0F0Fu) << 2, (w.y & 0xF0F0F0F0u) >> 2, sfa, 0, sfb, 1);
                l3_mma_fp4(acc0, a1, (w.z & 0x0F0F0F0Fu) << 2, (w.z & 0xF0F0F0F0u) >> 2, sfa, 1, sfb, 2);
                l3_mma_fp4(acc1, a1, (w.w & 0x0F0F0F0Fu) << 2, (w.w & 0xF0F0F0F0u) >> 2, sfa, 1, sfb, 3);
            }
            w0 = nw0; sb0 = nsb0; w1 = nw1; sb1 = nsb1; w2 = nw2; sb2 = nsb2;
        }
    } else for (unsigned int ai = 0u; ai < n_active; ++ai) {
        const unsigned int e = u->experts[ai];
        const unsigned char s0_loc = (g < M) ? u->tok_slot[ai][g] : 0xFFu;
        const unsigned char s1_loc = (g + 8u < M) ? u->tok_slot[ai][g + 8u] : 0xFFu;
        const unsigned int sf_r = g + 8u * (lane & 1u);
        const unsigned char sf_loc = (sf_r < M) ? u->tok_slot[ai][sf_r] : 0xFFu;
        const unsigned char* w2p = slab + (size_t)e * slab_stride + w2_off;
        const unsigned char* wd = w2p + tile_off * 512ull + lane * 16u;
        const unsigned char* ws = w2p + slab_data + tile_off * 32ull + g * 4u;
        const size_t base_slot = (size_t)ai * 16ull;
        if (kw < n_kp) {
            uint4 w_c = l3_ld_v4(wd + (size_t)kw * 512ull);
            unsigned int s_c = l3_ld_u32(ws + (size_t)kw * 32ull);
            for (unsigned int kp = kw; kp < n_kp; kp += 3u) {
                uint4 w_n;
                unsigned int s_n = 0u;
                if (kp + 3u < n_kp) {
                    w_n = l3_ld_v4(wd + (size_t)(kp + 3u) * 512ull);
                    s_n = l3_ld_u32(ws + (size_t)(kp + 3u) * 32ull);
                }
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (s0_loc != 0xFFu) {
                    const unsigned char* p0 = inner_q + (base_slot + s0_loc) * inter_part + k_off;
                    a0[0] = *reinterpret_cast<const unsigned int*>(p0 + 4u * t);
                    a0[2] = *reinterpret_cast<const unsigned int*>(p0 + 16u + 4u * t);
                    a1[0] = *reinterpret_cast<const unsigned int*>(p0 + 32u + 4u * t);
                    a1[2] = *reinterpret_cast<const unsigned int*>(p0 + 48u + 4u * t);
                }
                if (s1_loc != 0xFFu) {
                    const unsigned char* p1 = inner_q + (base_slot + s1_loc) * inter_part + k_off;
                    a0[1] = *reinterpret_cast<const unsigned int*>(p1 + 4u * t);
                    a0[3] = *reinterpret_cast<const unsigned int*>(p1 + 16u + 4u * t);
                    a1[1] = *reinterpret_cast<const unsigned int*>(p1 + 32u + 4u * t);
                    a1[3] = *reinterpret_cast<const unsigned int*>(p1 + 48u + 4u * t);
                }
                const unsigned int sfa = (sf_loc != 0xFFu)
                    ? (unsigned int)(*reinterpret_cast<const unsigned short*>(
                          inner_sf + (base_slot + sf_loc) * sb_k + 2u * kp))
                    : 0u;
                l3_mma_fp4(acc0, a0, (w_c.x & 0x0F0F0F0Fu) << 2, (w_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s_c, 0);
                l3_mma_fp4(acc1, a0, (w_c.y & 0x0F0F0F0Fu) << 2, (w_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s_c, 1);
                l3_mma_fp4(acc0, a1, (w_c.z & 0x0F0F0F0Fu) << 2, (w_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s_c, 2);
                l3_mma_fp4(acc1, a1, (w_c.w & 0x0F0F0F0Fu) << 2, (w_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s_c, 3);
                w_c = w_n; s_c = s_n;
            }
        }
    }

    // 2. Shared expert w2 (L1 FP8: 2 N8-tiles per ng, software-pipelined).
    const size_t n8_0 = n16 * 2ull;
    const size_t n8_1 = n8_0 + 1ull;
    const unsigned char* sw0 = sw2_l1 + n8_0 * n_kp * 512ull + lane * 16u;
    const unsigned char* ss0 = ss2_l1 + n8_0 * n_kp * 16ull + g * 2u;
    const unsigned char* sw1 = sw2_l1 + n8_1 * n_kp * 512ull + lane * 16u;
    const unsigned char* ss1 = ss2_l1 + n8_1 * n_kp * 16ull + g * 2u;
    if (kw < n_kp) {
        uint4 w0 = l3_ld_v4(sw0 + (size_t)kw * 512ull);
        unsigned int s0 = l3_ld_u16(ss0 + (size_t)kw * 16ull);
        uint4 w1 = l3_ld_v4(sw1 + (size_t)kw * 512ull);
        unsigned int s1 = l3_ld_u16(ss1 + (size_t)kw * 16ull);
        for (unsigned int kp = kw; kp < n_kp; kp += 3u) {
            uint4 w0_n, w1_n;
            unsigned int s0_n = 0u, s1_n = 0u;
            if (kp + 3u < n_kp) {
                w0_n = l3_ld_v4(sw0 + (size_t)(kp + 3u) * 512ull);
                s0_n = l3_ld_u16(ss0 + (size_t)(kp + 3u) * 16ull);
                w1_n = l3_ld_v4(sw1 + (size_t)(kp + 3u) * 512ull);
                s1_n = l3_ld_u16(ss1 + (size_t)(kp + 3u) * 16ull);
            }
            unsigned int a0[4], a1[4], sfa;
            l3_load_act_64(shared_q, shared_sf, M, inter_part, kp, g, t, lane, a0, a1, sfa);
            l3_mma_fp8(acc0, a0, w0.x, w0.y, sfa, 0, s0, 0);
            l3_mma_fp8(acc0, a1, w0.z, w0.w, sfa, 1, s0, 1);
            l3_mma_fp8(acc1, a0, w1.x, w1.y, sfa, 0, s1, 0);
            l3_mma_fp8(acc1, a1, w1.z, w1.w, sfa, 1, s1, 1);
            w0 = w0_n; s0 = s0_n; w1 = w1_n; s1 = s1_n;
        }
    }

    // 3. Reduce 3 K-warps and write output.
    __shared__ float sm[3][16][32];
    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1 = ng * 16u + 8u + 2u * t;
    if (g < M) {
        sm[kw][g][c0] = acc0[0];      sm[kw][g][c0 + 1u] = acc0[1];
        sm[kw][g][c1] = acc1[0];      sm[kw][g][c1 + 1u] = acc1[1];
    }
    if (g + 8u < M) {
        sm[kw][g + 8u][c0] = acc0[2]; sm[kw][g + 8u][c0 + 1u] = acc0[3];
        sm[kw][g + 8u][c1] = acc1[2]; sm[kw][g + 8u][c1 + 1u] = acc1[3];
    }
    __syncthreads();

    const unsigned int part_n = N >> 2;
    const unsigned int col_base = blockIdx.x * 32u;
    for (unsigned int idx = tid; idx < M * 32u; idx += 192u) {
        const unsigned int r = idx >> 5, c = idx & 31u;
        const float sum = (sm[0][r][c] + sm[1][r][c]) + sm[2][r][c];
        const unsigned int col = col_base + c;
        if (out_f32) {
            reinterpret_cast<float*>(out)[(size_t)r * N + col] = sum;
        } else {
            const unsigned int p = col / part_n, pcol = col % part_n;
            reinterpret_cast<__nv_bfloat16*>(out)[((size_t)p * M + r) * part_n + pcol] =
                __float2bfloat16(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Prefill / Wide-Verify Grouped MoE reading L3 FP4 tiles at ~230 GB/s
// ---------------------------------------------------------------------------

struct MxgL3Tile {
    unsigned int expert;
    unsigned int first;
    unsigned int count;
};

static __device__ __forceinline__ void mxg_l3_cp16(unsigned int to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0],[%1],16;\n" : : "r"(to), "l"(from));
}
static __device__ __forceinline__ void mxg_l3_cp8(unsigned int to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0],[%1],8;\n" : : "r"(to), "l"(from));
}

static __device__ __forceinline__ void mxg_l3_ldmatrix_a(unsigned int (&a)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(at));
}

// 100% cp.async L3 prefill MoE GEMM (ZERO blocking LDGs in main loop +
// __launch_bounds__(128, 2) for 2 blocks/SM + hoisted E2M1 unpack):
// Shared memory: 36,352 B <= 36,864 B (2 blocks/SM!).
#define MXGL3_ROWS 128u
#define MXGL3_A_STEP (MXGL3_ROWS * 64u)                 // 8,192 B (128 pairs x 64 K)
#define MXGL3_W_STEP (8u * 512u)                        // 4,096 B (8 L3 tiles = 128 rows x 64 K)
#define MXGL3_W_STAGE (2u * MXGL3_W_STEP)               // 8,192 B (2 kp steps = 128 K)
#define MXGL3_SF_STAGE (MXGL3_ROWS * 8u)                // 1,024 B (128 pairs x 4 kp = 256 K)
#define MXGL3_WSF_STEP (8u * 32u)                       // 256 B (weight scales per kp)
#define MXGL3_WSF_STAGE (2u * MXGL3_WSF_STEP)           // 512 B (2 kp steps)
#define MXGL3_W_AT (2u * MXGL3_A_STEP)                  // 16,384 B
#define MXGL3_SF_AT (MXGL3_W_AT + 2u * MXGL3_W_STAGE)   // 32,768 B
#define MXGL3_WSF_AT (MXGL3_SF_AT + 2u * MXGL3_SF_STAGE) // 34,816 B
#define MXGL3_ROW_AT (MXGL3_WSF_AT + 2u * MXGL3_WSF_STAGE) // 35,840 B (total 36,352 B <= 36,864 B)

// 256-thread (8-warp = 4 groups x 2 halves) 100% cp.async L3 prefill MoE GEMM:
// 128 regs/thread, 0 spills, 2 blocks/SM (16 warps/SM), 36,352 B <= 36,864 B,
// XOR-swizzled bank-free A, hoisted a0[2][4]/a1[2][4], 4-kp async cp8 sfa +
// fast ushort __ldg fallback for K=576, coalesced uint4 epilogue, 256-thr SwiGLU.
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_mxg_l3(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ sfa,
    const int* __restrict__ a_rows,
    const unsigned char* __restrict__ slab,
    const MxgL3Tile* __restrict__ tiles,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    unsigned long long stride,
    unsigned int mat0,
    unsigned int mat1,
    unsigned int sc0,
    unsigned int sc1,
    unsigned int row_step,
    unsigned int half_row,
    unsigned int K,
    unsigned int out_stride,
    unsigned int run,
    unsigned long long run_stride,
    unsigned char* __restrict__ act_codes,
    unsigned char* __restrict__ act_sf,
    const float* __restrict__ act_weights,
    float act_limit,
    unsigned int act_rows) {
    extern __shared__ __align__(16) unsigned char sm[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm);
    const MxgL3Tile tile = tiles[blockIdx.y];
    const unsigned int i = threadIdx.x, warp = i >> 5, lane = i & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int half = warp & 1u, group = warp >> 1;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned char* expert = slab + (size_t)tile.expert * stride;
    const unsigned int block_row = blockIdx.x * row_step;

    unsigned int* pair_rows = reinterpret_cast<unsigned int*>(sm + MXGL3_ROW_AT);
    if (i < 128u) {
        if (i < tile.count) {
            const unsigned int pair = tile.first + i;
            pair_rows[i] = a_rows ? (unsigned int)a_rows[pair] : pair;
        } else {
            #pragma unroll
            for (unsigned int buf = 0u; buf < 2u; ++buf) {
                uint4* dst = reinterpret_cast<uint4*>(sm + buf * MXGL3_A_STEP + i * 64u);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
                dst[2] = make_uint4(0u, 0u, 0u, 0u);
                dst[3] = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<unsigned long long*>(
                    sm + MXGL3_SF_AT + buf * MXGL3_SF_STAGE + i * 8u) = 0ull;
            }
        }
    }
    __syncthreads();

    const unsigned int n16_0 = block_row >> 4;
    const unsigned int n16_1 = (block_row + half_row) >> 4;
    const unsigned char* w_m0 = expert + mat0 + (size_t)n16_0 * n_kp * 512ull;
    const unsigned char* w_m1 = expert + mat1 + (size_t)n16_1 * n_kp * 512ull;
    const unsigned char* s_m0 = expert + sc0 + (size_t)n16_0 * n_kp * 32ull;
    const unsigned char* s_m1 = expert + sc1 + (size_t)n16_1 * n_kp * 32ull;

    const unsigned int wt_id = i >> 5, w_ln = i & 31u;
    const unsigned char* w_src_base =
        ((wt_id >> 2) ? w_m1 : w_m0) + (size_t)(wt_id & 3u) * n_kp * 512ull + w_ln * 16u;
    const unsigned int w_sm_off = wt_id * 512u + w_ln * 16u;

    const unsigned int s_tid = i >> 1, s_h16 = i & 1u;
    const unsigned char* s_src_base =
        ((s_tid >> 2) ? s_m1 : s_m0) + (size_t)(s_tid & 3u) * n_kp * 32ull + s_h16 * 16u;
    const unsigned int s_sm_off = s_tid * 32u + s_h16 * 16u;

    const unsigned int ap0 = i >> 2, as0 = i & 3u;
    const unsigned int ap1 = (i + 256u) >> 2, as1 = (i + 256u) & 3u;
    const size_t arow0 = (ap0 < tile.count) ? (size_t)pair_rows[ap0] : 0ull;
    const size_t arow1 = (ap1 < tile.count) ? (size_t)pair_rows[ap1] : 0ull;
    const unsigned int asm0 = ap0 * 64u + ((as0 ^ (ap0 & 3u)) << 4);
    const unsigned int asm1 = ap1 * 64u + ((as1 ^ (ap1 & 3u)) << 4);
    const size_t sf_row = (i < tile.count) ? (size_t)pair_rows[i] : 0ull;

    auto load_w = [&](unsigned int kp) {
        if (kp >= n_kp) return;
        const unsigned int st = (kp >> 1) & 1u, sub = kp & 1u;
        mxg_l3_cp16(sm_at + MXGL3_W_AT + st * MXGL3_W_STAGE + sub * MXGL3_W_STEP + w_sm_off,
                    w_src_base + (size_t)kp * 512ull);
        if (i < 16u) {
            mxg_l3_cp16(
                sm_at + MXGL3_WSF_AT + st * MXGL3_WSF_STAGE + sub * MXGL3_WSF_STEP + s_sm_off,
                s_src_base + (size_t)kp * 32ull);
        }
    };

    auto load_a = [&](unsigned int kp) {
        if (kp >= n_kp) return;
        const unsigned int buf = kp & 1u, k_off = kp << 6;
        const unsigned int to_a = sm_at + buf * MXGL3_A_STEP;
        if (ap0 < tile.count) {
            const unsigned char* from = run
                ? codes + (size_t)(k_off / run) * run_stride + arow0 * run + (k_off % run)
                : codes + arow0 * K + k_off;
            mxg_l3_cp16(to_a + asm0, from + (as0 << 4));
        }
        if (ap1 < tile.count) {
            const unsigned char* from = run
                ? codes + (size_t)(k_off / run) * run_stride + arow1 * run + (k_off % run)
                : codes + arow1 * K + k_off;
            mxg_l3_cp16(to_a + asm1, from + (as1 << 4));
        }
        if ((kp & 3u) == 0u && i < tile.count) {
            const unsigned int sf_buf = (kp >> 2) & 1u;
            const unsigned int dst_off = MXGL3_SF_AT + sf_buf * MXGL3_SF_STAGE + i * 8u;
            const unsigned char* src = sfa + sf_row * sb_k + 2u * kp;
            if ((sb_k & 7u) == 0u && 2u * kp + 8u <= sb_k &&
                (((unsigned long long)src) & 7ull) == 0ull) {
                mxg_l3_cp8(sm_at + dst_off, src);
            } else {
                const unsigned int rem = (sb_k - 2u * kp < 8u ? sb_k - 2u * kp : 8u) >> 1;
                unsigned short* dst16 = reinterpret_cast<unsigned short*>(sm + dst_off);
                const unsigned short* src16 = reinterpret_cast<const unsigned short*>(src);
                for (unsigned int b = 0u; b < rem; ++b) dst16[b] = __ldg(src16 + b);
            }
        }
    };

    const unsigned int here = tile.count > group * 32u ? tile.count - group * 32u : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 2u);
    const unsigned int r_lane = (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int s0_col = (lane >> 4) ^ (r_lane & 3u);
    const unsigned int s1_col = ((lane >> 4) + 2u) ^ (r_lane & 3u);
    const unsigned int a0_off_0 = (group * 32u + r_lane) * 64u + (s0_col << 4);
    const unsigned int a1_off_0 = (group * 32u + r_lane) * 64u + (s1_col << 4);
    const unsigned int a0_off_1 = (group * 32u + 16u + r_lane) * 64u + (s0_col << 4);
    const unsigned int a1_off_1 = (group * 32u + 16u + r_lane) * 64u + (s1_col << 4);
    const unsigned int as_pair = group * 32u + g + 8u * (lane & 1u);

    float acc[2][8][4];
    #pragma unroll
    for (int p = 0; p < 2; ++p)
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc[p][c][0] = 0.0f; acc[p][c][1] = 0.0f;
            acc[p][c][2] = 0.0f; acc[p][c][3] = 0.0f;
        }

    load_w(0u);
    load_w(1u);
    load_a(0u);
    asm volatile("cp.async.commit_group;\n" ::);

    for (unsigned int kp = 0u; kp < n_kp; ++kp) {
        load_w(kp + 2u);
        load_a(kp + 1u);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();

        if (sets > 0u) {
            const unsigned int st = (kp >> 1) & 1u, sub = kp & 1u;
            const unsigned int sf_buf = (kp >> 2) & 1u, sf_sub = (kp & 3u) * 2u;
            const unsigned int a_st = sm_at + sub * MXGL3_A_STEP;
            const unsigned int sf_base = MXGL3_SF_AT + sf_buf * MXGL3_SF_STAGE + sf_sub;
            const unsigned char* w_sm =
                sm + MXGL3_W_AT + st * MXGL3_W_STAGE + sub * MXGL3_W_STEP + half * 2048u + lane * 16u;
            const unsigned char* s_sm =
                sm + MXGL3_WSF_AT + st * MXGL3_WSF_STAGE + sub * MXGL3_WSF_STEP + half * 128u + g * 4u;

            unsigned int a0[2][4], a1[2][4], sa[2];
            mxg_l3_ldmatrix_a(a0[0], a_st + a0_off_0);
            mxg_l3_ldmatrix_a(a1[0], a_st + a1_off_0);
            sa[0] = (unsigned int)(*reinterpret_cast<const unsigned short*>(sm + sf_base + as_pair * 8u));
            if (sets > 1u) {
                mxg_l3_ldmatrix_a(a0[1], a_st + a0_off_1);
                mxg_l3_ldmatrix_a(a1[1], a_st + a1_off_1);
                sa[1] = (unsigned int)(*reinterpret_cast<const unsigned short*>(
                    sm + sf_base + (as_pair + 16u) * 8u));
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 wc = *reinterpret_cast<const uint4*>(w_sm + (unsigned int)c * 512u);
                const unsigned int sfb = *reinterpret_cast<const unsigned int*>(s_sm + (unsigned int)c * 32u);
                const unsigned int b0_0 = (wc.x & 0x0F0F0F0Fu) << 2, b1_0 = (wc.x & 0xF0F0F0F0u) >> 2;
                const unsigned int b0_1 = (wc.y & 0x0F0F0F0Fu) << 2, b1_1 = (wc.y & 0xF0F0F0F0u) >> 2;
                const unsigned int b0_2 = (wc.z & 0x0F0F0F0Fu) << 2, b1_2 = (wc.z & 0xF0F0F0F0u) >> 2;
                const unsigned int b0_3 = (wc.w & 0x0F0F0F0Fu) << 2, b1_3 = (wc.w & 0xF0F0F0F0u) >> 2;
                l3_mma_fp4(acc[0][2 * c],     a0[0], b0_0, b1_0, sa[0], 0, sfb, 0);
                l3_mma_fp4(acc[0][2 * c + 1], a0[0], b0_1, b1_1, sa[0], 0, sfb, 1);
                l3_mma_fp4(acc[0][2 * c],     a1[0], b0_2, b1_2, sa[0], 1, sfb, 2);
                l3_mma_fp4(acc[0][2 * c + 1], a1[0], b0_3, b1_3, sa[0], 1, sfb, 3);
                if (sets > 1u) {
                    l3_mma_fp4(acc[1][2 * c],     a0[1], b0_0, b1_0, sa[1], 0, sfb, 0);
                    l3_mma_fp4(acc[1][2 * c + 1], a0[1], b0_1, b1_1, sa[1], 0, sfb, 1);
                    l3_mma_fp4(acc[1][2 * c],     a1[1], b0_2, b1_2, sa[1], 1, sfb, 2);
                    l3_mma_fp4(acc[1][2 * c + 1], a1[1], b0_3, b1_3, sa[1], 1, sfb, 3);
                }
            }
        }
        __syncthreads();
    }

    if (act_codes == nullptr) {
        if (out0 == out1 && half_row == 64u && (out_stride & 7u) == 0u && (block_row & 7u) == 0u) {
            asm volatile("cp.async.wait_all;\n" ::);
            __syncthreads();
            constexpr unsigned int SM_STRIDE = 136u;
            __nv_bfloat16* tile_sm = reinterpret_cast<__nv_bfloat16*>(sm);
            if (sets > 0u) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const unsigned int r0 = group * 32u + (unsigned int)p * 16u + g, r1 = r0 + 8u;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const unsigned int col = half * 64u + (unsigned int)c * 8u + 2u * t;
                        if (r0 < tile.count)
                            *reinterpret_cast<__nv_bfloat162*>(tile_sm + r0 * SM_STRIDE + col) =
                                __floats2bfloat162_rn(acc[p][c][0], acc[p][c][1]);
                        if (r1 < tile.count)
                            *reinterpret_cast<__nv_bfloat162*>(tile_sm + r1 * SM_STRIDE + col) =
                                __floats2bfloat162_rn(acc[p][c][2], acc[p][c][3]);
                    }
                }
            }
            __syncthreads();
            const unsigned int row_off = i >> 4, col8 = i & 15u;
            for (unsigned int r = row_off; r < tile.count; r += 16u) {
                *reinterpret_cast<uint4*>(
                    out0 + (size_t)(tile.first + r) * out_stride + block_row + col8 * 8u) =
                    *reinterpret_cast<const uint4*>(tile_sm + r * SM_STRIDE + col8 * 8u);
            }
            return;
        }
        if (sets == 0u) return;
        __nv_bfloat16* out = half ? out1 : out0;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const unsigned int r0 = group * 32u + (unsigned int)p * 16u + g, r1 = r0 + 8u;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const size_t col = block_row + half * half_row + (unsigned int)c * 8u + 2u * t;
                if (r0 < tile.count)
                    *reinterpret_cast<__nv_bfloat162*>(
                        out + (size_t)(tile.first + r0) * out_stride + col) =
                        __floats2bfloat162_rn(acc[p][c][0], acc[p][c][1]);
                if (r1 < tile.count)
                    *reinterpret_cast<__nv_bfloat162*>(
                        out + (size_t)(tile.first + r1) * out_stride + col) =
                        __floats2bfloat162_rn(acc[p][c][2], acc[p][c][3]);
            }
        }
        return;
    }

    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    __nv_bfloat16* met = reinterpret_cast<__nv_bfloat16*>(sm);
    if (sets > 0u) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const unsigned int r0 = group * 32u + (unsigned int)p * 16u + g, r1 = r0 + 8u;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const unsigned int col = (unsigned int)c * 8u + 2u * t;
                if (r0 < tile.count)
                    *reinterpret_cast<__nv_bfloat162*>(met + (half * MXGL3_ROWS + r0) * 64u + col) =
                        __floats2bfloat162_rn(acc[p][c][0], acc[p][c][1]);
                if (r1 < tile.count)
                    *reinterpret_cast<__nv_bfloat162*>(met + (half * MXGL3_ROWS + r1) * 64u + col) =
                        __floats2bfloat162_rn(acc[p][c][2], acc[p][c][3]);
            }
        }
    }
    __syncthreads();
    const unsigned int pair_i = i >> 1, block = i & 1u;
    if (pair_i < tile.count) {
        const size_t pair = tile.first + pair_i;
        const float weight = act_weights ? act_weights[pair] : 1.0f;
        const __nv_bfloat16* gate = met + pair_i * 64u + block * 32u;
        const __nv_bfloat16* up = gate + MXGL3_ROWS * 64u;
        float v[32], amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            v[j] = dsv41_swiglu_one(__bfloat162float(gate[j]), __bfloat162float(up[j]), weight,
                                    act_limit);
            amax = fmaxf(amax, fabsf(v[j]));
        }
        const float scale = dsv41_fp8_scale(amax);
        const size_t row = block_row + block * 32u;
        unsigned int cpack[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float scaled = fminf(fmaxf(v[j] / scale, -448.0f), 448.0f);
            const unsigned int code = (unsigned char)__nv_cvt_float_to_fp8(
                dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3);
            cpack[j >> 2] |= code << (8 * (j & 3));
        }
        uint4* dst4 = reinterpret_cast<uint4*>(act_codes + pair * act_rows + row);
        dst4[0] = make_uint4(cpack[0], cpack[1], cpack[2], cpack[3]);
        dst4[1] = make_uint4(cpack[4], cpack[5], cpack[6], cpack[7]);
        act_sf[pair * (act_rows >> 5) + (row >> 5)] =
            (unsigned char)(dsv41_exponent(scale) + 127);
    }
}

// Unpack TP-split wq_a+wkv gather buffer [4, M, qa_part + kv_part] BF16 into
// q_low [M, 4 * qa_part] and key [M, 4 * kv_part] using 16-byte uint4 copies.
// Grid: (ceil(M * 4 * (qa_part + kv_part) / 8 / 256), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_unpack_qk_parts(
    const __nv_bfloat16* __restrict__ qk_parts,
    __nv_bfloat16* __restrict__ q_low,
    __nv_bfloat16* __restrict__ key,
    unsigned int M,
    unsigned int qa_part,
    unsigned int kv_part) {
    atlas_pdl_enter();
    const unsigned int qa8 = qa_part >> 3;
    const unsigned int kv8 = kv_part >> 3;
    const unsigned int part8 = qa8 + kv8;
    const unsigned int total8 = 4u * M * part8;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total8) return;
    const unsigned int c8 = idx % part8;
    const unsigned int mr = idx / part8;
    const unsigned int r = mr % M;
    const unsigned int p = mr / M;
    const uint4 v = reinterpret_cast<const uint4*>(qk_parts)[idx];
    if (c8 < qa8) {
        reinterpret_cast<uint4*>(q_low)[((size_t)r * 4u + p) * qa8 + c8] = v;
    } else {
        reinterpret_cast<uint4*>(key)[((size_t)r * 4u + p) * kv8 + (c8 - qa8)] = v;
    }
}

// ---------------------------------------------------------------------------
// 6. MXFP4 L3 draft head quantization, L3 FP4 GEMV, and GPU draft confidence
// ---------------------------------------------------------------------------

// Encode a float already rounded to E2M1 {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}
// into its 4-bit E2M1 nibble.
static __device__ __forceinline__ unsigned int l3_e2m1_encode(float v) {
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

// Quantize BF16 [N, K] directly into L3 FP4 [N/16, K/64, 512 B] + scales
// [N/16, K/64, 32 B]. One warp per (n16, kp) tile.
// Grid: (N / 16, K / 64), Block: 32.
extern "C" __global__ void dsv41_quantize_fp4_l3(
    const __nv_bfloat16* __restrict__ src,
    unsigned char* __restrict__ dst_data,
    unsigned char* __restrict__ dst_scales,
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

    // Quantize one 32-value block of `row` at `k_base` across the 4 lanes `t=0..3`
    // sharing `g`, returning packed 4-byte word (lo=k_base+4t, hi=k_base+16+4t)
    // and its E8M0 scale byte.
    auto quant_row32 = [&](unsigned int row, unsigned int k_base, unsigned int& sf_out) -> unsigned int {
        const __nv_bfloat16* rp = src + (size_t)row * K + k_base;
        float lo[4], hi[4];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo[j] = __bfloat162float(rp[4u * t + j]);
            hi[j] = __bfloat162float(rp[16u + 4u * t + j]);
            amax = fmaxf(amax, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
        }
        // Reduce across the 4 lanes with same g (xor 1 and xor 2).
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float scale = dsv41_pow2_ceil(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
        sf_out = (unsigned int)(dsv41_exponent(scale) + 127);
        const float inv = 1.0f / scale;
        unsigned int packed = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int n_lo = l3_e2m1_encode(lo[j] * inv);
            const unsigned int n_hi = l3_e2m1_encode(hi[j] * inv);
            packed |= (n_lo | (n_hi << 4)) << (8 * j);
        }
        return packed;
    };

    unsigned int s0, s1, s2, s3;
    uint4 out;
    out.x = quant_row32(row0, k0, s0);
    out.y = quant_row32(row1, k0, s1);
    out.z = quant_row32(row0, k0 + 32u, s2);
    out.w = quant_row32(row1, k0 + 32u, s3);
    const size_t tile = (size_t)n16 * n_kp + kp;
    *reinterpret_cast<uint4*>(dst_data + tile * 512ull + lane * 16u) = out;
    if (t == 0u) {
        *reinterpret_cast<unsigned int*>(dst_scales + tile * 32ull + g * 4u) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// L3 FP4 GEMV for 1 <= M <= 16 outputting FP32 [M, out_stride] (e.g. DSpark MXFP4 head).
// Grid: (N / 16, 1, 1), Block: 128 (4 warps K-split). N % 16 == 0, K % 64 == 0.
extern "C" __global__ void __launch_bounds__(128) dsv41_fp4_gemv_mx(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_l3,
    const unsigned char* __restrict__ s_l3,
    float* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int out_stride) {
    atlas_pdl_enter();
    __shared__ float sm[4][16][16];
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned char* w_base = w_l3 + (size_t)n16 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l3 + (size_t)n16 * n_kp * 32ull + g * 4u;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < n_kp) {
        uint4 w_c = l3_ld_v4(w_base + (size_t)warp * 512ull);
        unsigned int s_c = l3_ld_u32(s_base + (size_t)warp * 32ull);
        for (unsigned int kp = warp; kp < n_kp; kp += 4u) {
            uint4 w_n;
            unsigned int s_n = 0u;
            if (kp + 4u < n_kp) {
                w_n = l3_ld_v4(w_base + (size_t)(kp + 4u) * 512ull);
                s_n = l3_ld_u32(s_base + (size_t)(kp + 4u) * 32ull);
            }
            unsigned int a0[4], a1[4], sfa;
            l3_load_act_64(act_q, act_sf, M, K, kp, g, t, lane, a0, a1, sfa);
            l3_mma_fp4(acc0, a0, (w_c.x & 0x0F0F0F0Fu) << 2, (w_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s_c, 0);
            l3_mma_fp4(acc1, a0, (w_c.y & 0x0F0F0F0Fu) << 2, (w_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s_c, 1);
            l3_mma_fp4(acc0, a1, (w_c.z & 0x0F0F0F0Fu) << 2, (w_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s_c, 2);
            l3_mma_fp4(acc1, a1, (w_c.w & 0x0F0F0F0Fu) << 2, (w_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s_c, 3);
            w_c = w_n;
            s_c = s_n;
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc0[0];      sm[warp][g][2u * t + 1u] = acc0[1];
        sm[warp][g][8u + 2u * t] = acc1[0]; sm[warp][g][9u + 2u * t] = acc1[1];
    }
    if (g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc0[2];      sm[warp][g + 8u][2u * t + 1u] = acc0[3];
        sm[warp][g + 8u][8u + 2u * t] = acc1[2]; sm[warp][g + 8u][9u + 2u * t] = acc1[3];
    }
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    for (unsigned int idx = tid; idx < M * 16u; idx += 128u) {
        const unsigned int r = idx >> 4, c = idx & 15u;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
        out[(size_t)r * out_stride + (n16 << 4) + c] = sum;
    }
}

// GPU DSpark confidence head: eliminates 51.2 KB D2H copy + host dot product.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_draft_confidence(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ conf_w,
    const unsigned int* __restrict__ drafts,
    float* __restrict__ out_conf,
    unsigned int first_token,
    unsigned int hidden,
    unsigned int rank,
    unsigned int vocab,
    const unsigned int* __restrict__ token_ptr) {
    atlas_pdl_enter();
    __shared__ float red[8];
    const unsigned int r = blockIdx.x, tid = threadIdx.x;
    const unsigned int first_tok = token_ptr ? *token_ptr : first_token;
    const unsigned int before = (r == 0u) ? first_tok : drafts[r - 1u];
    const __nv_bfloat16* xr = x + (size_t)r * hidden;
    float acc = 0.0f;
    for (unsigned int d = tid; d < hidden; d += 256u) {
        acc += __bfloat162float(xr[d]) * __bfloat162float(conf_w[d]);
    }
    if (before < vocab && tid < rank) {
        acc += __bfloat162float(embed[(size_t)before * rank + tid]) *
               __bfloat162float(conf_w[hidden + tid]);
    }
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((tid & 31u) == 0u) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum += red[w];
        out_conf[r] = (before < vocab) ? sum : -100.0f;
    }
}

// Batched DSpark confidence head (`Grid: (rows, B, 1)`, `Block: 256`).
extern "C" __global__ void __launch_bounds__(256) dsv41_draft_confidence_batch(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ conf_w,
    const unsigned int* __restrict__ drafts,
    float* __restrict__ out_conf,
    const unsigned int* __restrict__ tokens_ptr,
    unsigned int rows,
    unsigned int hidden,
    unsigned int rank,
    unsigned int vocab) {
    atlas_pdl_enter();
    __shared__ float red[8];
    const unsigned int r = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const unsigned int rg = b * rows + r;
    const unsigned int before = (r == 0u) ? tokens_ptr[b] : drafts[rg - 1u];
    const __nv_bfloat16* xr = x + (size_t)rg * hidden;
    float acc = 0.0f;
    for (unsigned int d = tid; d < hidden; d += 256u) {
        acc += __bfloat162float(xr[d]) * __bfloat162float(conf_w[d]);
    }
    if (before < vocab && tid < rank) {
        acc += __bfloat162float(embed[(size_t)before * rank + tid]) *
               __bfloat162float(conf_w[hidden + tid]);
    }
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((tid & 31u) == 0u) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum += red[w];
        out_conf[rg] = (before < vocab) ? sum : -100.0f;
    }
}

// ---------------------------------------------------------------------------
// 7. 100% GPU-Resident Wide L3 MoE (17 <= M <= 128, zero host sync / 1 AR)
// ---------------------------------------------------------------------------

// Compact GPU-resident CSR union for 17 <= M <= 128 (up to 512 experts, 1024 pairs).
// Fits cleanly inside the existing 16 KB `L3Scratch::moe_union` buffer (~9.3 KB).
struct Dsv41MoeWideUnion {
    unsigned int num_active;
    unsigned int total_pairs;
    unsigned short experts[512];   // sorted ascending active expert IDs
    unsigned short pair_off[513];  // CSR offsets per active expert
    unsigned char tok_list[1024];  // pair -> token row (0..M-1)
    float tok_w[1024];             // pair -> routing weight
    unsigned short pair_of[1024];  // (row * top_k + slot) -> pair
};

// Build Dsv41MoeWideUnion in 1 CTA x 256 threads (~3 us, ZERO host sync).
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_union_wide(
    const unsigned int* __restrict__ chosen,
    const float* __restrict__ weights,
    Dsv41MoeWideUnion* __restrict__ u,
    unsigned int M,
    unsigned int top_k,
    unsigned int num_experts) {
    atlas_pdl_enter();
    __shared__ unsigned int counts[512];
    __shared__ unsigned int cursor[512];
    const unsigned int tid = threadIdx.x;
    for (unsigned int e = tid; e < num_experts; e += 256u) {
        counts[e] = 0u;
    }
    __syncthreads();
    const unsigned int pairs = M * top_k;
    for (unsigned int idx = tid; idx < pairs; idx += 256u) {
        const unsigned int e = chosen[idx];
        if (e < num_experts) atomicAdd(&counts[e], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned int n = 0u;
        unsigned int acc = 0u;
        for (unsigned int e = 0u; e < num_experts; ++e) {
            const unsigned int c = counts[e];
            if (c > 0u) {
                u->experts[n] = (unsigned short)e;
                u->pair_off[n] = (unsigned short)acc;
                cursor[e] = acc;
                acc += c;
                ++n;
            }
        }
        u->pair_off[n] = (unsigned short)acc;
        u->num_active = n;
        u->total_pairs = acc;
    }
    __syncthreads();
    for (unsigned int idx = tid; idx < pairs; idx += 256u) {
        const unsigned int e = chosen[idx];
        if (e < num_experts) {
            const unsigned int p = atomicAdd(&cursor[e], 1u);
            u->tok_list[p] = (unsigned char)(idx / top_k);
            u->tok_w[p] = weights[idx];
            u->pair_of[idx] = (unsigned short)p;
        }
    }
}

// Routed-expert L3 FP4 gate/up + fused SwiGLU + MXFP8 quant for 17 <= M <= 128.
// Grid: (inter_part / 32, max_active, 1), Block: 256 (2 N16 x 4 K-split).
// Zero idle warps, zero weight smem staging, zero K-loop barriers!
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_up_mx_wide(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    unsigned char* __restrict__ inner_q,
    unsigned char* __restrict__ inner_sf,
    unsigned int inter_part,
    unsigned int K,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    float limit) {
    atlas_pdl_enter();
    const unsigned int active_u = blockIdx.y;
    if (active_u >= u->num_active) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp >> 2;  // 0: rows 0..15, 1: rows 16..31
    const unsigned int kw = warp & 3u;  // 0..3: K-split
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int sb_k = K >> 5;
    const unsigned int sb_inter = inter_part >> 5;

    const unsigned int e = (unsigned int)u->experts[active_u];
    const unsigned int p0 = (unsigned int)u->pair_off[active_u];
    const unsigned int cnt = (unsigned int)u->pair_off[active_u + 1u] - p0;

    const unsigned char* ep = slab + (size_t)e * slab_stride;
    const size_t n16 = (size_t)blockIdx.x * 2ull + ng;
    const size_t tile_off = n16 * n_kp;
    const unsigned char* w1_d = ep + tile_off * 512ull + lane * 16u;
    const unsigned char* w1_s = ep + slab_data + tile_off * 32ull + g * 4u;
    const unsigned char* w3_p = ep + (size_t)(slab_data + slab_scales);
    const unsigned char* w3_d = w3_p + tile_off * 512ull + lane * 16u;
    const unsigned char* w3_s = w3_p + slab_data + tile_off * 32ull + g * 4u;

    __shared__ float sm_g[4][16][32];
    __shared__ float sm_u[4][16][32];
    __shared__ unsigned char tok_idx[16];
    __shared__ float tok_wt[16];

    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1 = ng * 16u + 8u + 2u * t;

    for (unsigned int base = 0u; base < cnt; base += 16u) {
        const unsigned int sub = (cnt - base < 16u) ? (cnt - base) : 16u;
        if (tid < sub) {
            tok_idx[tid] = u->tok_list[p0 + base + tid];
            tok_wt[tid] = u->tok_w[p0 + base + tid];
        }
        __syncthreads();

        float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const unsigned int r0_tok = (g < sub) ? (unsigned int)tok_idx[g] : 0xFFu;
        const unsigned int r1_tok = (g + 8u < sub) ? (unsigned int)tok_idx[g + 8u] : 0xFFu;
        const unsigned int sf_slot = g + 8u * (lane & 1u);
        const unsigned int sf_tok = (sf_slot < sub) ? (unsigned int)tok_idx[sf_slot] : 0xFFu;

        if (kw < n_kp) {
            uint4 w1_c = l3_ld_v4(w1_d + (size_t)kw * 512ull);
            unsigned int s1_c = l3_ld_u32(w1_s + (size_t)kw * 32ull);
            uint4 w3_c = l3_ld_v4(w3_d + (size_t)kw * 512ull);
            unsigned int s3_c = l3_ld_u32(w3_s + (size_t)kw * 32ull);
            for (unsigned int kp = kw; kp < n_kp; kp += 4u) {
                uint4 w1_n, w3_n;
                unsigned int s1_n = 0u, s3_n = 0u;
                if (kp + 4u < n_kp) {
                    w1_n = l3_ld_v4(w1_d + (size_t)(kp + 4u) * 512ull);
                    s1_n = l3_ld_u32(w1_s + (size_t)(kp + 4u) * 32ull);
                    w3_n = l3_ld_v4(w3_d + (size_t)(kp + 4u) * 512ull);
                    s3_n = l3_ld_u32(w3_s + (size_t)(kp + 4u) * 32ull);
                }
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (r0_tok != 0xFFu) {
                    const unsigned char* p_a0 = act_q + (size_t)r0_tok * K + k_off;
                    a0[0] = *reinterpret_cast<const unsigned int*>(p_a0 + 4u * t);
                    a0[2] = *reinterpret_cast<const unsigned int*>(p_a0 + 16u + 4u * t);
                    a1[0] = *reinterpret_cast<const unsigned int*>(p_a0 + 32u + 4u * t);
                    a1[2] = *reinterpret_cast<const unsigned int*>(p_a0 + 48u + 4u * t);
                }
                if (r1_tok != 0xFFu) {
                    const unsigned char* p_a1 = act_q + (size_t)r1_tok * K + k_off;
                    a0[1] = *reinterpret_cast<const unsigned int*>(p_a1 + 4u * t);
                    a0[3] = *reinterpret_cast<const unsigned int*>(p_a1 + 16u + 4u * t);
                    a1[1] = *reinterpret_cast<const unsigned int*>(p_a1 + 32u + 4u * t);
                    a1[3] = *reinterpret_cast<const unsigned int*>(p_a1 + 48u + 4u * t);
                }
                const unsigned int sfa = (sf_tok != 0xFFu)
                    ? (unsigned int)(*reinterpret_cast<const unsigned short*>(
                          act_sf + (size_t)sf_tok * sb_k + 2u * kp))
                    : 0u;
                l3_mma_fp4(acc_g0, a0, (w1_c.x & 0x0F0F0F0Fu) << 2, (w1_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 0);
                l3_mma_fp4(acc_g1, a0, (w1_c.y & 0x0F0F0F0Fu) << 2, (w1_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 1);
                l3_mma_fp4(acc_u0, a0, (w3_c.x & 0x0F0F0F0Fu) << 2, (w3_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 0);
                l3_mma_fp4(acc_u1, a0, (w3_c.y & 0x0F0F0F0Fu) << 2, (w3_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 1);
                l3_mma_fp4(acc_g0, a1, (w1_c.z & 0x0F0F0F0Fu) << 2, (w1_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 2);
                l3_mma_fp4(acc_g1, a1, (w1_c.w & 0x0F0F0F0Fu) << 2, (w1_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 3);
                l3_mma_fp4(acc_u0, a1, (w3_c.z & 0x0F0F0F0Fu) << 2, (w3_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 2);
                l3_mma_fp4(acc_u1, a1, (w3_c.w & 0x0F0F0F0Fu) << 2, (w3_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 3);
                w1_c = w1_n; s1_c = s1_n;
                w3_c = w3_n; s3_c = s3_n;
            }
        }

        if (g < sub) {
            sm_g[kw][g][c0] = acc_g0[0];      sm_g[kw][g][c0 + 1u] = acc_g0[1];
            sm_g[kw][g][c1] = acc_g1[0];      sm_g[kw][g][c1 + 1u] = acc_g1[1];
            sm_u[kw][g][c0] = acc_u0[0];      sm_u[kw][g][c0 + 1u] = acc_u0[1];
            sm_u[kw][g][c1] = acc_u1[0];      sm_u[kw][g][c1 + 1u] = acc_u1[1];
        }
        if (g + 8u < sub) {
            sm_g[kw][g + 8u][c0] = acc_g0[2]; sm_g[kw][g + 8u][c0 + 1u] = acc_g0[3];
            sm_g[kw][g + 8u][c1] = acc_g1[2]; sm_g[kw][g + 8u][c1 + 1u] = acc_g1[3];
            sm_u[kw][g + 8u][c0] = acc_u0[2]; sm_u[kw][g + 8u][c0 + 1u] = acc_u0[3];
            sm_u[kw][g + 8u][c1] = acc_u1[2]; sm_u[kw][g + 8u][c1 + 1u] = acc_u1[3];
        }
        __syncthreads();

        for (unsigned int r = warp; r < sub; r += 8u) {
            const float gs = ((sm_g[0][r][lane] + sm_g[1][r][lane]) + sm_g[2][r][lane]) + sm_g[3][r][lane];
            const float us = ((sm_u[0][r][lane] + sm_u[1][r][lane]) + sm_u[2][r][lane]) + sm_u[3][r][lane];
            const float v = dsv41_swiglu_one(dsv41_bf16(gs), dsv41_bf16(us), tok_wt[r], limit);
            float amax = fabsf(v);
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float scale = dsv41_fp8_scale(amax);
            const float scaled = fminf(fmaxf(v / scale, -448.0f), 448.0f);
            const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
                dsv41_round_e4m3(scaled), __NV_SATFINITE, __NV_E4M3);
            const unsigned char sf_code = (unsigned char)(dsv41_exponent(scale) + 127);
            const size_t pair = (size_t)(p0 + base + r);
            inner_q[pair * inter_part + blockIdx.x * 32u + lane] = code;
            if (lane == 0u) inner_sf[pair * sb_inter + blockIdx.x] = sf_code;
        }
        if (base + 16u < cnt) __syncthreads();
    }
}

// Routed-expert L3 FP4 down projection for 17 <= M <= 128 into pair_out [pairs, N] BF16.
// Grid: (N / 32, max_active, 1), Block: 192 (2 N16 x 3 K-split).
// For inter_part = 576 (n_kp = 9), ALL of expert e's weights load ONCE into registers
// and stay register-resident across every 16-pair chunk!
extern "C" __global__ void __launch_bounds__(192) dsv41_moe_down_wide_mx(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    __nv_bfloat16* __restrict__ pair_out,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales) {
    atlas_pdl_enter();
    const unsigned int active_u = blockIdx.y;
    if (active_u >= u->num_active) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp / 3u;
    const unsigned int kw = warp % 3u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = inter_part >> 6;
    const unsigned int sb_k = inter_part >> 5;
    const size_t n16 = (size_t)blockIdx.x * 2ull + ng;
    const size_t tile_off = n16 * n_kp;
    const size_t w2_off = 2ull * (slab_data + slab_scales);

    const unsigned int e = (unsigned int)u->experts[active_u];
    const unsigned int p0 = (unsigned int)u->pair_off[active_u];
    const unsigned int cnt = (unsigned int)u->pair_off[active_u + 1u] - p0;

    const unsigned char* w2p = slab + (size_t)e * slab_stride + w2_off;
    const unsigned char* wd = w2p + tile_off * 512ull + lane * 16u;
    const unsigned char* ws = w2p + slab_data + tile_off * 32ull + g * 4u;

    __shared__ float sm[3][16][32];
    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1 = ng * 16u + 8u + 2u * t;
    const unsigned int col_base = blockIdx.x * 32u;

    if (n_kp == 9u) {
        const uint4 w0 = l3_ld_v4(wd + (size_t)kw * 512ull);
        const unsigned int sb0 = l3_ld_u32(ws + (size_t)kw * 32ull);
        const uint4 w1 = l3_ld_v4(wd + (size_t)(kw + 3u) * 512ull);
        const unsigned int sb1 = l3_ld_u32(ws + (size_t)(kw + 3u) * 32ull);
        const uint4 w2 = l3_ld_v4(wd + (size_t)(kw + 6u) * 512ull);
        const unsigned int sb2 = l3_ld_u32(ws + (size_t)(kw + 6u) * 32ull);
        const uint4 ws_arr[3] = {w0, w1, w2};
        const unsigned int sf_arr[3] = {sb0, sb1, sb2};
        for (unsigned int base = 0u; base < cnt; base += 16u) {
            const unsigned int sub = (cnt - base < 16u) ? (cnt - base) : 16u;
            const size_t pbase = (size_t)(p0 + base);
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (unsigned int it = 0u; it < 3u; ++it) {
                const unsigned int kp = kw + 3u * it;
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (g < sub) {
                    const unsigned char* pa0 = inner_q + (pbase + g) * inter_part + k_off;
                    a0[0] = *reinterpret_cast<const unsigned int*>(pa0 + 4u * t);
                    a0[2] = *reinterpret_cast<const unsigned int*>(pa0 + 16u + 4u * t);
                    a1[0] = *reinterpret_cast<const unsigned int*>(pa0 + 32u + 4u * t);
                    a1[2] = *reinterpret_cast<const unsigned int*>(pa0 + 48u + 4u * t);
                }
                if (g + 8u < sub) {
                    const unsigned char* pa1 = inner_q + (pbase + g + 8u) * inter_part + k_off;
                    a0[1] = *reinterpret_cast<const unsigned int*>(pa1 + 4u * t);
                    a0[3] = *reinterpret_cast<const unsigned int*>(pa1 + 16u + 4u * t);
                    a1[1] = *reinterpret_cast<const unsigned int*>(pa1 + 32u + 4u * t);
                    a1[3] = *reinterpret_cast<const unsigned int*>(pa1 + 48u + 4u * t);
                }
                const unsigned int sf_r = g + 8u * (lane & 1u);
                const unsigned int sfa = (sf_r < sub)
                    ? (unsigned int)(*reinterpret_cast<const unsigned short*>(
                          inner_sf + (pbase + sf_r) * sb_k + 2u * kp))
                    : 0u;
                const uint4 w = ws_arr[it];
                const unsigned int sfb = sf_arr[it];
                l3_mma_fp4(acc0, a0, (w.x & 0x0F0F0F0Fu) << 2, (w.x & 0xF0F0F0F0u) >> 2, sfa, 0, sfb, 0);
                l3_mma_fp4(acc1, a0, (w.y & 0x0F0F0F0Fu) << 2, (w.y & 0xF0F0F0F0u) >> 2, sfa, 0, sfb, 1);
                l3_mma_fp4(acc0, a1, (w.z & 0x0F0F0F0Fu) << 2, (w.z & 0xF0F0F0F0u) >> 2, sfa, 1, sfb, 2);
                l3_mma_fp4(acc1, a1, (w.w & 0x0F0F0F0Fu) << 2, (w.w & 0xF0F0F0F0u) >> 2, sfa, 1, sfb, 3);
            }
            if (g < sub) {
                sm[kw][g][c0] = acc0[0];      sm[kw][g][c0 + 1u] = acc0[1];
                sm[kw][g][c1] = acc1[0];      sm[kw][g][c1 + 1u] = acc1[1];
            }
            if (g + 8u < sub) {
                sm[kw][g + 8u][c0] = acc0[2]; sm[kw][g + 8u][c0 + 1u] = acc0[3];
                sm[kw][g + 8u][c1] = acc1[2]; sm[kw][g + 8u][c1 + 1u] = acc1[3];
            }
            __syncthreads();
            for (unsigned int idx = tid; idx < sub * 32u; idx += 192u) {
                const unsigned int r = idx >> 5, c = idx & 31u;
                const float sum = (sm[0][r][c] + sm[1][r][c]) + sm[2][r][c];
                pair_out[(pbase + r) * N + col_base + c] = __float2bfloat16(sum);
            }
            if (base + 16u < cnt) __syncthreads();
        }
        return;
    }

    for (unsigned int base = 0u; base < cnt; base += 16u) {
        const unsigned int sub = (cnt - base < 16u) ? (cnt - base) : 16u;
        const size_t pbase = (size_t)(p0 + base);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (kw < n_kp) {
            uint4 w_c = l3_ld_v4(wd + (size_t)kw * 512ull);
            unsigned int s_c = l3_ld_u32(ws + (size_t)kw * 32ull);
            for (unsigned int kp = kw; kp < n_kp; kp += 3u) {
                uint4 w_n;
                unsigned int s_n = 0u;
                if (kp + 3u < n_kp) {
                    w_n = l3_ld_v4(wd + (size_t)(kp + 3u) * 512ull);
                    s_n = l3_ld_u32(ws + (size_t)(kp + 3u) * 32ull);
                }
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (g < sub) {
                    const unsigned char* pa0 = inner_q + (pbase + g) * inter_part + k_off;
                    a0[0] = *reinterpret_cast<const unsigned int*>(pa0 + 4u * t);
                    a0[2] = *reinterpret_cast<const unsigned int*>(pa0 + 16u + 4u * t);
                    a1[0] = *reinterpret_cast<const unsigned int*>(pa0 + 32u + 4u * t);
                    a1[2] = *reinterpret_cast<const unsigned int*>(pa0 + 48u + 4u * t);
                }
                if (g + 8u < sub) {
                    const unsigned char* pa1 = inner_q + (pbase + g + 8u) * inter_part + k_off;
                    a0[1] = *reinterpret_cast<const unsigned int*>(pa1 + 4u * t);
                    a0[3] = *reinterpret_cast<const unsigned int*>(pa1 + 16u + 4u * t);
                    a1[1] = *reinterpret_cast<const unsigned int*>(pa1 + 32u + 4u * t);
                    a1[3] = *reinterpret_cast<const unsigned int*>(pa1 + 48u + 4u * t);
                }
                const unsigned int sf_r = g + 8u * (lane & 1u);
                const unsigned int sfa = (sf_r < sub)
                    ? (unsigned int)(*reinterpret_cast<const unsigned short*>(
                          inner_sf + (pbase + sf_r) * sb_k + 2u * kp))
                    : 0u;
                l3_mma_fp4(acc0, a0, (w_c.x & 0x0F0F0F0Fu) << 2, (w_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s_c, 0);
                l3_mma_fp4(acc1, a0, (w_c.y & 0x0F0F0F0Fu) << 2, (w_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s_c, 1);
                l3_mma_fp4(acc0, a1, (w_c.z & 0x0F0F0F0Fu) << 2, (w_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s_c, 2);
                l3_mma_fp4(acc1, a1, (w_c.w & 0x0F0F0F0Fu) << 2, (w_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s_c, 3);
                w_c = w_n; s_c = s_n;
            }
        }
        if (g < sub) {
            sm[kw][g][c0] = acc0[0];      sm[kw][g][c0 + 1u] = acc0[1];
            sm[kw][g][c1] = acc1[0];      sm[kw][g][c1 + 1u] = acc1[1];
        }
        if (g + 8u < sub) {
            sm[kw][g + 8u][c0] = acc0[2]; sm[kw][g + 8u][c0 + 1u] = acc0[3];
            sm[kw][g + 8u][c1] = acc1[2]; sm[kw][g + 8u][c1 + 1u] = acc1[3];
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < sub * 32u; idx += 192u) {
            const unsigned int r = idx >> 5, c = idx & 31u;
            const float sum = (sm[0][r][c] + sm[1][r][c]) + sm[2][r][c];
            pair_out[(pbase + r) * N + col_base + c] = __float2bfloat16(sum);
        }
        if (base + 16u < cnt) __syncthreads();
    }
}

// Sum pair_out [pairs, N] BF16 (via u->pair_of) + shared_out [M, N] BF16 directly
// into SublayerParts [4, M, N/4] BF16 in exact ascending-slot FP32 order.
// Grid: (ceil(M * (N / 8) / 256), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_pairs_sum_parts(
    const __nv_bfloat16* __restrict__ pair_out,
    const Dsv41MoeWideUnion* __restrict__ u,
    const __nv_bfloat16* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out_parts,
    unsigned int M,
    unsigned int top_k,
    unsigned int N) {
    atlas_pdl_enter();
    const unsigned int n8 = N >> 3;
    const unsigned int part_n8 = n8 >> 2;
    const size_t vec = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= (size_t)M * n8) return;
    const size_t row = vec / n8;
    const unsigned int d8 = (unsigned int)(vec % n8);
    float t[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint4* out8 = reinterpret_cast<const uint4*>(pair_out);
    for (unsigned int slot = 0u; slot < top_k; ++slot) {
        const size_t p = (size_t)u->pair_of[row * top_k + slot];
        const uint4 v = out8[p * n8 + d8];
        float a0, a1, a2, a3, a4, a5, a6, a7;
        dsv41_unpack2(v.x, a0, a1); dsv41_unpack2(v.y, a2, a3);
        dsv41_unpack2(v.z, a4, a5); dsv41_unpack2(v.w, a6, a7);
        t[0] += a0; t[1] += a1; t[2] += a2; t[3] += a3;
        t[4] += a4; t[5] += a5; t[6] += a6; t[7] += a7;
    }
    const uint4 sh = reinterpret_cast<const uint4*>(shared_out)[vec];
    float s0, s1, s2, s3, s4, s5, s6, s7;
    dsv41_unpack2(sh.x, s0, s1); dsv41_unpack2(sh.y, s2, s3);
    dsv41_unpack2(sh.z, s4, s5); dsv41_unpack2(sh.w, s6, s7);
    uint4 res;
    res.x = dsv41_pack2(t[0] + s0, t[1] + s1);
    res.y = dsv41_pack2(t[2] + s2, t[3] + s3);
    res.z = dsv41_pack2(t[4] + s4, t[5] + s5);
    res.w = dsv41_pack2(t[6] + s6, t[7] + s7);
    const unsigned int part = d8 / part_n8;
    const unsigned int pd8 = d8 % part_n8;
    reinterpret_cast<uint4*>(out_parts)[((size_t)part * M + row) * part_n8 + pd8] = res;
}
