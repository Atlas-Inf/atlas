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

static __device__ __forceinline__ uint4 l3_ld_v4_nc256(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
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

// L1-allocating + 256B L2-prefetching streaming loads for dense L1/L3 GEMVs
// (reaches 235-245 GB/s on GB10 LPDDR5X vs 225 GB/s with L1::no_allocate; MoE
// slabs keep L1::no_allocate where they already saturate at 248 GB/s).
static __device__ __forceinline__ uint4 l3_ld_v4_ca(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ unsigned int l3_ld_u32_ca(const void* p) {
    unsigned int v;
    asm volatile("ld.global.ca.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ unsigned int l3_ld_u16_ca(const void* p) {
    unsigned short v;
    asm volatile("ld.global.ca.L2::256B.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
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

static __device__ __forceinline__ unsigned int l3_sc_flags_off(unsigned int slab_data) {
    const unsigned int num_tiles = slab_data >> 9;
    return 16u + (((num_tiles * 4u) + 15u) & ~15u);
}

static __device__ __forceinline__ uint4 l3_sc_decode_u4(
    const unsigned char* c_mat,
    const unsigned char* scale_exc,
    unsigned int f_off,
    size_t tile_idx,
    unsigned int half16,
    const unsigned char* raw_fallback) {
    const unsigned int cw = l3_ld_u32(reinterpret_cast<const unsigned int*>(c_mat + 16u) + tile_idx);
    const unsigned int rw =
        (l3_ld_u32(reinterpret_cast<const unsigned int*>(c_mat + f_off) + (tile_idx >> 5)) >>
         (tile_idx & 31u)) &
        1u;
    if (rw) {
        const unsigned char* src =
            scale_exc ? (scale_exc + (size_t)cw * 32ull + (size_t)half16 * 16ull) : raw_fallback;
        return l3_ld_v4(src);
    }
    const unsigned int b = __ldg(reinterpret_cast<const unsigned int*>(c_mat));
    const unsigned int g0 = half16 << 2;
    return make_uint4(
        ((cw >> (g0 + 0u)) & 0x01010101u) + b,
        ((cw >> (g0 + 1u)) & 0x01010101u) + b,
        ((cw >> (g0 + 2u)) & 0x01010101u) + b,
        ((cw >> (g0 + 3u)) & 0x01010101u) + b);
}

static __device__ __forceinline__ unsigned int l3_sc_resolve_u32(
    const unsigned char* scale_exc,
    const unsigned char* ws_raw,
    unsigned int cw,
    unsigned int rw,
    unsigned int b,
    unsigned int g) {
    if (!rw) return ((cw >> g) & 0x01010101u) + b;
    return scale_exc ? l3_ld_u32(scale_exc + (size_t)cw * 32ull + g * 4u) : l3_ld_u32(ws_raw);
}

static __device__ __forceinline__ void l3_sc_load_down3(
    const unsigned char* scale_code, const unsigned char* scale_exc,
    unsigned int code_mat_stride, unsigned int slab_data, unsigned int e, size_t tile_off,
    unsigned int kw, unsigned int g, unsigned int lane,
    const unsigned char* ws_raw,
    unsigned int& sb0, unsigned int& sb1, unsigned int& sb2) {
    if (scale_code != nullptr) {
        const unsigned char* c2 = scale_code + (size_t)(e * 3u + 2u) * code_mat_stride;
        const unsigned int b2 = __ldg(reinterpret_cast<const unsigned int*>(c2));
        const unsigned int* codes = reinterpret_cast<const unsigned int*>(c2 + 16u);
        const unsigned int* flags =
            reinterpret_cast<const unsigned int*>(c2 + l3_sc_flags_off(slab_data));
        unsigned int my_cw = 0u, my_rw = 0u;
        if (lane < 3u) {
            const size_t t = tile_off + kw + 3u * lane;
            my_cw = l3_ld_u32(codes + t);
            my_rw = (l3_ld_u32(flags + (t >> 5)) >> (t & 31u)) & 1u;
        }
        const unsigned int cw0 = __shfl_sync(0xffffffffu, my_cw, 0);
        const unsigned int rw0 = __shfl_sync(0xffffffffu, my_rw, 0);
        const unsigned int cw1 = __shfl_sync(0xffffffffu, my_cw, 1);
        const unsigned int rw1 = __shfl_sync(0xffffffffu, my_rw, 1);
        const unsigned int cw2 = __shfl_sync(0xffffffffu, my_cw, 2);
        const unsigned int rw2 = __shfl_sync(0xffffffffu, my_rw, 2);
        sb0 = l3_sc_resolve_u32(scale_exc, ws_raw + (size_t)kw * 32ull, cw0, rw0, b2, g);
        sb1 = l3_sc_resolve_u32(scale_exc, ws_raw + (size_t)(kw + 3u) * 32ull, cw1, rw1, b2, g);
        sb2 = l3_sc_resolve_u32(scale_exc, ws_raw + (size_t)(kw + 6u) * 32ull, cw2, rw2, b2, g);
    } else {
        sb0 = l3_ld_u32(ws_raw + (size_t)kw * 32ull);
        sb1 = l3_ld_u32(ws_raw + (size_t)(kw + 3u) * 32ull);
        sb2 = l3_ld_u32(ws_raw + (size_t)(kw + 6u) * 32ull);
    }
}

// Like `l3_sc_load_down3` for 3 contiguous k-tiles `kp0, kp0+1, kp0+2` (works
// for both TP=4 `n_kp=9` KW=3 and TP=3 `n_kp=12` KW=4).
static __device__ __forceinline__ void l3_sc_load_down3_contig(
    const unsigned char* scale_code, const unsigned char* scale_exc,
    unsigned int code_mat_stride, unsigned int slab_data, unsigned int e, size_t tile_off,
    unsigned int kp0, unsigned int g, unsigned int lane,
    const unsigned char* ws_raw,
    unsigned int& sb0, unsigned int& sb1, unsigned int& sb2) {
    if (scale_code != nullptr) {
        const unsigned char* c2 = scale_code + (size_t)(e * 3u + 2u) * code_mat_stride;
        const unsigned int b2 = __ldg(reinterpret_cast<const unsigned int*>(c2));
        const unsigned int* codes = reinterpret_cast<const unsigned int*>(c2 + 16u);
        const unsigned int* flags =
            reinterpret_cast<const unsigned int*>(c2 + l3_sc_flags_off(slab_data));
        unsigned int my_cw = 0u, my_rw = 0u;
        if (lane < 3u) {
            const size_t t = tile_off + kp0 + lane;
            my_cw = l3_ld_u32_ca(codes + t);
            my_rw = (l3_ld_u32_ca(flags + (t >> 5)) >> (t & 31u)) & 1u;
        }
        const unsigned int cw0 = __shfl_sync(0xffffffffu, my_cw, 0);
        const unsigned int rw0 = __shfl_sync(0xffffffffu, my_rw, 0);
        const unsigned int cw1 = __shfl_sync(0xffffffffu, my_cw, 1);
        const unsigned int rw1 = __shfl_sync(0xffffffffu, my_rw, 1);
        const unsigned int cw2 = __shfl_sync(0xffffffffu, my_cw, 2);
        const unsigned int rw2 = __shfl_sync(0xffffffffu, my_rw, 2);
        sb0 = l3_sc_resolve_u32(scale_exc, ws_raw + (size_t)(kp0 + 0u) * 32ull, cw0, rw0, b2, g);
        sb1 = l3_sc_resolve_u32(scale_exc, ws_raw + (size_t)(kp0 + 1u) * 32ull, cw1, rw1, b2, g);
        sb2 = l3_sc_resolve_u32(scale_exc, ws_raw + (size_t)(kp0 + 2u) * 32ull, cw2, rw2, b2, g);
    } else {
        sb0 = l3_ld_u32_ca(ws_raw + (size_t)(kp0 + 0u) * 32ull);
        sb1 = l3_ld_u32_ca(ws_raw + (size_t)(kp0 + 1u) * 32ull);
        sb2 = l3_ld_u32_ca(ws_raw + (size_t)(kp0 + 2u) * 32ull);
    }
}

// Build 1-bit lossless E8M0 scale code + compact exception pool for ONE L3
// matrix from its temporary tiled scale buffer `src_scales` (`slab_scales` B).
// When a tile exceeds `{b, b+1}`, `flags[t] = 1`, `codes[t] = exc_slot`, and
// its 32 raw scale bytes are written to `exc_pool + exc_slot * 32`.
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_build_scale_code_compact(
    const unsigned char* __restrict__ src_scales,
    unsigned char* __restrict__ scale_code_mat,
    unsigned char* __restrict__ exc_pool,
    unsigned int* __restrict__ exc_counter,
    unsigned int slab_scales,
    unsigned int max_exc_tiles) {
    const unsigned int tid = threadIdx.x;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int best_b_sm;
    hist[tid] = 0u;
    __syncthreads();
    for (unsigned int i = tid; i < slab_scales; i += 256u) {
        atomicAdd(&hist[src_scales[i]], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned int best_b = 0u, best_cnt = 0u;
        for (unsigned int b = 0u; b < 255u; ++b) {
            const unsigned int c = hist[b] + hist[b + 1u];
            if (c > best_cnt) {
                best_cnt = c;
                best_b = b;
            }
        }
        best_b_sm = best_b;
        const unsigned int b4 = best_b | (best_b << 8) | (best_b << 16) | (best_b << 24);
        *reinterpret_cast<unsigned int*>(scale_code_mat) = b4;
    }
    __syncthreads();
    const unsigned int base_b = best_b_sm;
    const unsigned int num_tiles = slab_scales >> 5;
    const unsigned int flags_off = 16u + (((num_tiles * 4u) + 15u) & ~15u);
    const unsigned int n_flag_words = (num_tiles + 31u) >> 5;
    unsigned int* codes = reinterpret_cast<unsigned int*>(scale_code_mat + 16u);
    unsigned int* flags = reinterpret_cast<unsigned int*>(scale_code_mat + flags_off);
    for (unsigned int i = tid; i < n_flag_words; i += 256u) flags[i] = 0u;
    __syncthreads();

    for (unsigned int t = tid; t < num_tiles; t += 256u) {
        const unsigned char* ts = src_scales + (size_t)t * 32u;
        unsigned int cw = 0u;
        unsigned int is_raw = 0u;
        #pragma unroll
        for (unsigned int g = 0u; g < 8u; ++g) {
            const unsigned int word = *reinterpret_cast<const unsigned int*>(ts + g * 4u);
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                const unsigned int sb = (word >> (j * 8u)) & 0xFFu;
                const unsigned int diff = sb - base_b;
                if (diff > 1u) is_raw = 1u;
                cw |= (diff & 1u) << (j * 8u + g);
            }
        }
        if (is_raw) {
            const unsigned int slot = atomicAdd(exc_counter, 1u);
            codes[t] = slot;
            atomicOr(&flags[t >> 5], 1u << (t & 31u));
            if (slot < max_exc_tiles) {
                const uint4* s4 = reinterpret_cast<const uint4*>(ts);
                uint4* d4 = reinterpret_cast<uint4*>(exc_pool + (size_t)slot * 32ull);
                d4[0] = s4[0];
                d4[1] = s4[1];
            }
        } else {
            codes[t] = cw;
        }
    }
}

// Build 1-bit lossless E8M0 scale codes over `{b, b + 1}` for all routed
// experts' L3 matrices (`w1, w3, w2`) in one launch at load time.
// Grid: (num_experts * 3, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_build_scale_code(
    const unsigned char* __restrict__ slab,
    unsigned char* __restrict__ scale_code,
    unsigned int num_experts,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    unsigned int code_mat_stride) {
    const unsigned int idx = blockIdx.x;
    if (idx >= num_experts * 3u) return;
    const unsigned int expert = idx / 3u;
    const unsigned int mat = idx % 3u;
    const unsigned int tid = threadIdx.x;
    const unsigned char* src =
        slab + (size_t)expert * slab_stride + (size_t)mat * (slab_data + slab_scales) + slab_data;
    unsigned char* dst = scale_code + (size_t)idx * code_mat_stride;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int best_b_sm;
    hist[tid] = 0u;
    __syncthreads();
    for (unsigned int i = tid; i < slab_scales; i += 256u) {
        atomicAdd(&hist[src[i]], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned int best_b = 0u, best_cnt = 0u;
        for (unsigned int b = 0u; b < 255u; ++b) {
            const unsigned int c = hist[b] + hist[b + 1u];
            if (c > best_cnt) {
                best_cnt = c;
                best_b = b;
            }
        }
        best_b_sm = best_b;
        const unsigned int b4 = best_b | (best_b << 8) | (best_b << 16) | (best_b << 24);
        *reinterpret_cast<unsigned int*>(dst) = b4;
    }
    __syncthreads();
    const unsigned int base_b = best_b_sm;
    const unsigned int num_tiles = slab_scales >> 5;
    const unsigned int flags_off = l3_sc_flags_off(slab_data);
    const unsigned int n_flag_words = (num_tiles + 31u) >> 5;
    unsigned int* codes = reinterpret_cast<unsigned int*>(dst + 16u);
    unsigned int* flags = reinterpret_cast<unsigned int*>(dst + flags_off);
    for (unsigned int i = tid; i < n_flag_words; i += 256u) flags[i] = 0u;
    __syncthreads();

    for (unsigned int t = tid; t < num_tiles; t += 256u) {
        const unsigned char* ts = src + (size_t)t * 32u;
        unsigned int cw = 0u;
        unsigned int is_raw = 0u;
        #pragma unroll
        for (unsigned int g = 0u; g < 8u; ++g) {
            const unsigned int word = *reinterpret_cast<const unsigned int*>(ts + g * 4u);
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                const unsigned int sb = (word >> (j * 8u)) & 0xFFu;
                const unsigned int diff = sb - base_b;
                if (diff > 1u) is_raw = 1u;
                cw |= (diff & 1u) << (j * 8u + g);
            }
        }
        codes[t] = cw;
        if (is_raw) atomicOr(&flags[t >> 5], 1u << (t & 31u));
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
    atlas_pdl_enter_serial();
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int total_blocks = M * (K >> 5);
    if (warp >= total_blocks) return;
    const float v = __bfloat162float(x[(size_t)warp * 32u + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
    const float inv_s = dsv41_fp8_inv_scale(sf_byte);
    const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
        v * inv_s, __NV_SATFINITE, __NV_E4M3);
    codes[(size_t)warp * 32u + lane] = code;
    if (lane == 0u) scales[warp] = sf_byte;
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
    const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
    const float inv_s = dsv41_fp8_inv_scale(sf_byte);
    const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
        v * inv_s, __NV_SATFINITE, __NV_E4M3);
    codes[(size_t)warp * 32u + lane] = code;
    if (lane == 0u) scales[warp] = sf_byte;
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
        a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
        a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
        a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
        a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
    } else {
        a0[0] = 0u; a0[2] = 0u; a1[0] = 0u; a1[2] = 0u;
    }
    if (g + 8u < M) {
        const unsigned char* r1 = codes + (size_t)(g + 8u) * K + k_off;
        a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
        a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
        a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
        a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
    } else {
        a0[1] = 0u; a0[3] = 0u; a1[1] = 0u; a1[3] = 0u;
    }
    const unsigned int sf_row = g + 8u * (lane & 1u);
    if (sf_row < M) {
        sfa = (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
            sf + (size_t)sf_row * (K >> 5) + 2u * kp)));
    } else {
        sfa = 0u;
    }
}

// Core WK-warp contiguous-K (KU-batched double-buffered) L1 FP8 GEMV for 1 N8-tile
// (MT=1: 8 output rows/CTA) and M <= 16. Cuts register pressure in half vs MT=2
// while filling all 48 GB10 SMs at 232-243 GB/s cold DRAM with .ca.L2::256B loads.
template <int WK, int KU>
static __device__ __forceinline__ void l1_gemv_n8_core_ku(
    const unsigned char* act_q, const unsigned char* act_sf,
    const unsigned char* w_l1, const unsigned char* s_l1,
    unsigned int M, unsigned int K, unsigned int n8,
    float (&sm)[WK][16][8]) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int p0 = (n_kp * warp) / (unsigned int)WK;
    const unsigned int p1 = (n_kp * (warp + 1u)) / (unsigned int)WK;
    const unsigned char* wb = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    const bool hi_m = M > 8u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        uint4 ba[KU], bb[KU];
        unsigned int sa[KU], sb_r[KU];
        auto load_batch = [&](uint4 (&w)[KU], unsigned int (&s)[KU], unsigned int p) {
            #pragma unroll
            for (int u = 0; u < KU; ++u) {
                const unsigned int kp = p + (unsigned int)u;
                if (kp < p1) {
                    w[u] = l3_ld_v4_nc256(wb + (size_t)kp * 512ull);
                    s[u] = l3_ld_u16_ca(sb + (size_t)kp * 16ull);
                }
            }
        };
        auto comp_batch = [&](const uint4 (&w)[KU], const unsigned int (&s)[KU], unsigned int p) {
            #pragma unroll
            for (int u = 0; u < KU; ++u) {
                const unsigned int kp = p + (unsigned int)u;
                if (kp >= p1) break;
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                const unsigned int k_off = kp << 6;
                if (g < M) {
                    const unsigned char* r0 = act_q + (size_t)g * K + k_off;
                    a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
                    a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
                    a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
                    a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
                }
                if (hi_m && g + 8u < M) {
                    const unsigned char* r1 = act_q + (size_t)(g + 8u) * K + k_off;
                    a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
                    a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
                    a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
                    a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
                }
                const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
                const unsigned int sfa = (sf_row < M)
                    ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                          act_sf + (size_t)sf_row * (K >> 5) + 2u * kp)))
                    : 0u;
                l3_mma_fp8(acc, a0, w[u].x, w[u].y, sfa, 0, s[u], 0);
                l3_mma_fp8(acc, a1, w[u].z, w[u].w, sfa, 1, s[u], 1);
            }
        };
        load_batch(ba, sa, p0);
        for (unsigned int p = p0; p < p1; p += 2u * (unsigned int)KU) {
            if (p + (unsigned int)KU < p1) load_batch(bb, sb_r, p + (unsigned int)KU);
            comp_batch(ba, sa, p);
            if (p + (unsigned int)KU >= p1) break;
            if (p + 2u * (unsigned int)KU < p1)
                load_batch(ba, sa, p + 2u * (unsigned int)KU);
            comp_batch(bb, sb_r, p + (unsigned int)KU);
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc[0];
        sm[warp][g][2u * t + 1u] = acc[1];
    }
    if (hi_m && g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc[2];
        sm[warp][g + 8u][2u * t + 1u] = acc[3];
    }
    __syncthreads();
}

// L1 FP8 GEMV (MT=1: 8 output rows/CTA, 8 warps, contiguous KU=4, .ca.L2::256B):
// out_mode: 0 -> BF16 row-major, 1 -> FP32 row-major, 2 -> BF16 SublayerParts.
// Grid: (N / 8, 1, 1), Block: 256 (8 warps). M in 1..16, N % 8 == 0, K % 64 == 0.
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_fp8_gemv_mx(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[8][16][8];
    const unsigned int n8 = blockIdx.x;
    if (n8 >= (N >> 3)) return;
    l1_gemv_n8_core_ku<8, 1>(act_q, act_sf, w_l1, s_l1, M, K, n8, sm);
    const unsigned int tid = threadIdx.x;
    if (tid < M * 8u) {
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

// 4-warp contiguous-K (KU=1, .ca.L2::256B) L1 FP8 GEMV (MT=1: 8 output rows/CTA).
// Hits 249.2 GB/s cold DRAM on wo_b [5120, 2048] (40 regs, 0 spills, 4 blocks/SM).
// Grid: (N / 8, 1, 1), Block: 128 (4 warps).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_gemv_mx_w4(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[4][16][8];
    const unsigned int n8 = blockIdx.x;
    if (n8 >= (N >> 3)) return;
    l1_gemv_n8_core_ku<4, 1>(act_q, act_sf, w_l1, s_l1, M, K, n8, sm);
    const unsigned int tid = threadIdx.x;
    if (tid < M * 8u) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        const float sum = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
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

// Zero-smem full-K-per-warp L1 FP8 GEMV (`N32` = 4 distinct N8 tiles/CTA,
// 4 warps/CTA, `.ca.L2::256B`, pf0, 0 spills, 4 blocks/SM): matches `wo_a`'s
// 250 GB/s DRAM saturation on `wq_b [8192, 1280]` and `wo_b [5120, 2048]`
// with ZERO shared memory and ZERO `__syncthreads()`.
// Grid: (N / 32, 1, 1), Block: 128 (4 warps). M in 1..16, N % 32 == 0, K % 64 == 0.
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_gemv_mx_n32(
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
    atlas_pdl_enter_serial();
    const unsigned int n32 = blockIdx.x;
    if (n32 >= (N >> 5)) return;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n8 = (n32 << 2) + warp;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned char* wb = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    const bool hi_m = M > 8u;
    const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int kp = 0u; kp < n_kp; ++kp) {
        const uint4 w = l3_ld_v4_nc256(wb + (size_t)kp * 512ull);
        const unsigned int s = l3_ld_u16_ca(sb + (size_t)kp * 16ull);
        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        const unsigned int k_off = kp << 6;
        if (g < M) {
            const unsigned char* r0 = act_q + (size_t)g * K + k_off;
            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
        }
        if (hi_m && g + 8u < M) {
            const unsigned char* r1 = act_q + (size_t)(g + 8u) * K + k_off;
            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
        }
        const unsigned int sfa = (sf_row < M)
            ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(
                  act_sf + (size_t)sf_row * sb_k + 2u * kp))
            : 0u;
        l3_mma_fp8(acc, a0, w.x, w.y, sfa, 0, s, 0);
        l3_mma_fp8(acc, a1, w.z, w.w, sfa, 1, s, 1);
    }
    const unsigned int col = (n8 << 3) + 2u * t;
    if (out_mode == 0u) {
        if (g < M) {
            *reinterpret_cast<unsigned int*>(
                reinterpret_cast<__nv_bfloat16*>(out) + (size_t)g * out_stride + col) =
                dsv41_pack2(acc[0], acc[1]);
        }
        if (hi_m && g + 8u < M) {
            *reinterpret_cast<unsigned int*>(
                reinterpret_cast<__nv_bfloat16*>(out) + (size_t)(g + 8u) * out_stride + col) =
                dsv41_pack2(acc[2], acc[3]);
        }
    } else if (out_mode == 1u) {
        if (g < M) {
            float* dst = reinterpret_cast<float*>(out) + (size_t)g * out_stride + col;
            dst[0] = acc[0];
            dst[1] = acc[1];
        }
        if (hi_m && g + 8u < M) {
            float* dst = reinterpret_cast<float*>(out) + (size_t)(g + 8u) * out_stride + col;
            dst[0] = acc[2];
            dst[1] = acc[3];
        }
    } else {
        const unsigned int part_n = N >> 2;
        const unsigned int p = col / part_n, pcol = col % part_n;
        if (g < M) {
            *reinterpret_cast<unsigned int*>(
                reinterpret_cast<__nv_bfloat16*>(out) + ((size_t)p * M + g) * part_n + pcol) =
                dsv41_pack2(acc[0], acc[1]);
        }
        if (hi_m && g + 8u < M) {
            *reinterpret_cast<unsigned int*>(
                reinterpret_cast<__nv_bfloat16*>(out) +
                ((size_t)p * M + g + 8u) * part_n + pcol) =
                dsv41_pack2(acc[2], acc[3]);
        }
    }
}

// 4-warp MT=2 (16 output rows/CTA, pf0, .ca.L2::256B) L1 FP8 GEMV for short-K
// tall projections (`wq_b [8192, 1280]`: 243.0 GB/s cold DRAM, 40 regs, 0 spills).
// Grid: (N / 16, 1, 1), Block: 128 (4 warps).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_gemv_mx_w4_n16(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[4][16][16];
    const unsigned int n16 = blockIdx.x;
    if (n16 >= (N >> 4)) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned int p0 = (n_kp * warp) >> 2, p1 = (n_kp * (warp + 1u)) >> 2;
    const size_t n8_0 = (size_t)n16 * 2ull;
    const unsigned char* wb0 = w_l1 + n8_0 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb0 = s_l1 + n8_0 * n_kp * 16ull + g * 2u;
    const unsigned char* wb1 = wb0 + (size_t)n_kp * 512ull;
    const unsigned char* sb1 = sb0 + (size_t)n_kp * 16ull;
    const bool hi_m = M > 8u;
    const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int kp = p0; kp < p1; ++kp) {
        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        const unsigned int k_off = kp << 6;
        if (g < M) {
            const unsigned char* r0 = act_q + (size_t)g * K + k_off;
            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
        }
        if (hi_m && g + 8u < M) {
            const unsigned char* r1 = act_q + (size_t)(g + 8u) * K + k_off;
            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
        }
        const unsigned int sfa = (sf_row < M)
            ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(
                  act_sf + (size_t)sf_row * sb_k + 2u * kp))
            : 0u;
        const uint4 w0 = l3_ld_v4_nc256(wb0 + (size_t)kp * 512ull);
        const unsigned int s0 = l3_ld_u16_ca(sb0 + (size_t)kp * 16ull);
        const uint4 w1 = l3_ld_v4_nc256(wb1 + (size_t)kp * 512ull);
        const unsigned int s1 = l3_ld_u16_ca(sb1 + (size_t)kp * 16ull);
        l3_mma_fp8(acc0, a0, w0.x, w0.y, sfa, 0, s0, 0);
        l3_mma_fp8(acc0, a1, w0.z, w0.w, sfa, 1, s0, 1);
        l3_mma_fp8(acc1, a0, w1.x, w1.y, sfa, 0, s1, 0);
        l3_mma_fp8(acc1, a1, w1.z, w1.w, sfa, 1, s1, 1);
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc0[0];
        sm[warp][g][2u * t + 1u] = acc0[1];
        sm[warp][g][8u + 2u * t] = acc1[0];
        sm[warp][g][9u + 2u * t] = acc1[1];
    }
    if (hi_m && g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc0[2];
        sm[warp][g + 8u][2u * t + 1u] = acc0[3];
        sm[warp][g + 8u][8u + 2u * t] = acc1[2];
        sm[warp][g + 8u][9u + 2u * t] = acc1[3];
    }
    __syncthreads();
    for (unsigned int idx = tid; idx < M * 16u; idx += 128u) {
        const unsigned int r = idx >> 4, c = idx & 15u;
        const float sum = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
        const unsigned int col = (n16 << 4) + c;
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

// Fused two-projection L1 FP8 GEMV (MT=1: 8 output rows/CTA -> 56 CTAs on
// TP=4 wq_a+wkv, saturating all 48 GB10 SMs; 8 warps contiguous KU=1, .ca.L2::256B).
// Grid: (na / 8 + nb / 8, 1, 1), Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_fp8_gemv_two_mx(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[8][16][8];
    const unsigned int na8 = na >> 3;
    const bool is_b = blockIdx.x >= na8;
    const unsigned int n8 = is_b ? (blockIdx.x - na8) : blockIdx.x;
    const unsigned int n_this = is_b ? nb : na;
    if (n8 >= (n_this >> 3)) return;
    l1_gemv_n8_core_ku<8, 1>(
        act_q, act_sf, is_b ? wb_l1 : wa_l1, is_b ? sb_l1 : sa_l1, M, K, n8, sm);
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

// K-split=3 fused two-projection L1 FP8 GEMV (`wq_a+wkv` TP-split: 56 x 3 = 168 CTAs
// across 48 SMs, eliminating the 56-CTA 1.17-wave tail -> 14.1 us vs 18.3 us).
// Self-resetting `counters` (0 at start & end) makes it 100% CUDA-graph safe.
// Grid: (na / 8 + nb / 8, 3, 1), Block: 128 (4 warps).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_gemv_two_mx_ks3(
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
    float* __restrict__ partials,
    unsigned int* __restrict__ counters,
    unsigned int M,
    unsigned int K,
    unsigned int stride_a,
    unsigned int stride_b) {
    atlas_pdl_enter_serial();
    __shared__ float sm[4][16][8];
    __shared__ int is_last;
    const unsigned int na8 = na >> 3, blk = blockIdx.x, ks = blockIdx.y;
    const bool is_b = blk >= na8;
    const unsigned int n8 = is_b ? (blk - na8) : blk;
    const unsigned int n_this = is_b ? nb : na;
    if (n8 >= (n_this >> 3)) return;
    const unsigned int n_kp = K >> 6;
    const unsigned int k0 = (n_kp * ks) / 3u, k1 = (n_kp * (ks + 1u)) / 3u;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int p0 = k0 + ((k1 - k0) * warp) / 4u;
    const unsigned int p1 = k0 + ((k1 - k0) * (warp + 1u)) / 4u;
    const unsigned char* w_base = (is_b ? wb_l1 : wa_l1) + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = (is_b ? sb_l1 : sa_l1) + (size_t)n8 * n_kp * 16ull + g * 2u;
    const bool hi_m = M > 8u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int kp = p0; kp < p1; ++kp) {
        const uint4 w = l3_ld_v4_nc256(w_base + (size_t)kp * 512ull);
        const unsigned int s = l3_ld_u16_ca(s_base + (size_t)kp * 16ull);
        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        const unsigned int k_off = kp << 6;
        if (g < M) {
            const unsigned char* r0 = act_q + (size_t)g * K + k_off;
            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
        }
        if (hi_m && g + 8u < M) {
            const unsigned char* r1 = act_q + (size_t)(g + 8u) * K + k_off;
            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
        }
        const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
        const unsigned int sfa = (sf_row < M)
            ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                  act_sf + (size_t)sf_row * (K >> 5) + 2u * kp)))
            : 0u;
        l3_mma_fp8(acc, a0, w.x, w.y, sfa, 0, s, 0);
        l3_mma_fp8(acc, a1, w.z, w.w, sfa, 1, s, 1);
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc[0];
        sm[warp][g][2u * t + 1u] = acc[1];
    }
    if (hi_m && g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc[2];
        sm[warp][g + 8u][2u * t + 1u] = acc[3];
    }
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    float* p_blk = partials + (size_t)blk * 3u * 16u * 8u;
    if (tid < M * 8u) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        p_blk[(ks * 16u + r) * 8u + c] =
            (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned int old = atomicAdd(&counters[blk], 1u);
        is_last = (old == 2u);
        if (is_last) counters[blk] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    if (tid < M * 8u) {
        const unsigned int r = tid >> 3, c = tid & 7u;
        const float sum = (p_blk[(0u * 16u + r) * 8u + c] + p_blk[(1u * 16u + r) * 8u + c]) +
                          p_blk[(2u * 16u + r) * 8u + c];
        __nv_bfloat16* dst = is_b ? out_b : out_a;
        const unsigned int stride = is_b ? stride_b : stride_a;
        dst[(size_t)r * stride + (n8 << 3) + c] = __float2bfloat16(sum);
    }
}

// Block-diagonal L1 FP8 GEMV for wo_a (MT=2: 16 output rows/CTA -> 128 CTAs
// across 48 SMs, halving activation loads). Writes BF16 [M, groups, n].
// Grid: (ceil(n / 16), groups, 1), Block: 128.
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
    __shared__ float sm[4][16][16];
    const unsigned int n8_0 = blockIdx.x << 1, grp = blockIdx.y;
    if (n8_0 >= (n >> 3) || grp >= groups) return;
    const bool has_hi = (n8_0 + 1u) < (n >> 3);
    const unsigned int n_kp = k >> 6;
    const size_t w_grp = (size_t)grp * (n >> 3) * n_kp * 512ull;
    const size_t s_grp = (size_t)grp * (n >> 3) * n_kp * 16ull;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned char* wb0 = w_l1 + w_grp + (size_t)n8_0 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb0 = s_l1 + s_grp + (size_t)n8_0 * n_kp * 16ull + g * 2u;
    const unsigned char* wb1 = has_hi ? (wb0 + (size_t)n_kp * 512ull) : wb0;
    const unsigned char* sb1 = has_hi ? (sb0 + (size_t)n_kp * 16ull) : sb0;
    const unsigned int full_k = groups * k;
    const unsigned int full_sb = full_k >> 5;
    const unsigned int grp_k = grp * k;
    const unsigned int grp_sb = grp_k >> 5;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < n_kp) {
        uint4 w0a = l3_ld_v4(wb0 + (size_t)warp * 512ull);
        unsigned int s0a = l3_ld_u16(sb0 + (size_t)warp * 16ull);
        uint4 w0b = has_hi ? l3_ld_v4(wb1 + (size_t)warp * 512ull) : w0a;
        unsigned int s0b = has_hi ? l3_ld_u16(sb1 + (size_t)warp * 16ull) : s0a;
        uint4 w1a, w1b;
        unsigned int s1a = 0u, s1b = 0u;
        if (warp + 4u < n_kp) {
            w1a = l3_ld_v4(wb0 + (size_t)(warp + 4u) * 512ull);
            s1a = l3_ld_u16(sb0 + (size_t)(warp + 4u) * 16ull);
            if (has_hi) {
                w1b = l3_ld_v4(wb1 + (size_t)(warp + 4u) * 512ull);
                s1b = l3_ld_u16(sb1 + (size_t)(warp + 4u) * 16ull);
            }
        }
        for (unsigned int kp = warp; kp < n_kp; kp += 4u) {
            uint4 w2a, w2b;
            unsigned int s2a = 0u, s2b = 0u;
            if (kp + 8u < n_kp) {
                w2a = l3_ld_v4(wb0 + (size_t)(kp + 8u) * 512ull);
                s2a = l3_ld_u16(sb0 + (size_t)(kp + 8u) * 16ull);
                if (has_hi) {
                    w2b = l3_ld_v4(wb1 + (size_t)(kp + 8u) * 512ull);
                    s2b = l3_ld_u16(sb1 + (size_t)(kp + 8u) * 16ull);
                }
            }
            unsigned int a0[4], a1[4], sfa;
            const unsigned int k_off = grp_k + (kp << 6);
            if (g < M) {
                const unsigned char* r0 = act_q + (size_t)g * full_k + k_off;
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
            } else {
                a0[0] = 0u; a0[2] = 0u; a1[0] = 0u; a1[2] = 0u;
            }
            if (g + 8u < M) {
                const unsigned char* r1 = act_q + (size_t)(g + 8u) * full_k + k_off;
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
            } else {
                a0[1] = 0u; a0[3] = 0u; a1[1] = 0u; a1[3] = 0u;
            }
            const unsigned int sf_row = g + 8u * (lane & 1u);
            if (sf_row < M) {
                sfa = (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                    act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp)));
            } else {
                sfa = 0u;
            }
            l3_mma_fp8(acc0, a0, w0a.x, w0a.y, sfa, 0, s0a, 0);
            l3_mma_fp8(acc0, a1, w0a.z, w0a.w, sfa, 1, s0a, 1);
            if (has_hi) {
                l3_mma_fp8(acc1, a0, w0b.x, w0b.y, sfa, 0, s0b, 0);
                l3_mma_fp8(acc1, a1, w0b.z, w0b.w, sfa, 1, s0b, 1);
            }
            w0a = w1a; s0a = s1a; w0b = w1b; s0b = s1b;
            w1a = w2a; s1a = s2a; w1b = w2b; s1b = s2b;
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc0[0];
        sm[warp][g][2u * t + 1u] = acc0[1];
        sm[warp][g][8u + 2u * t] = acc1[0];
        sm[warp][g][8u + 2u * t + 1u] = acc1[1];
    }
    if (g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc0[2];
        sm[warp][g + 8u][2u * t + 1u] = acc0[3];
        sm[warp][g + 8u][8u + 2u * t] = acc1[2];
        sm[warp][g + 8u][8u + 2u * t + 1u] = acc1[3];
    }
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    const unsigned int cols_out = has_hi ? 16u : 8u;
    for (unsigned int idx = tid; idx < M * cols_out; idx += 128u) {
        const unsigned int r = idx / cols_out, c = idx % cols_out;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
        out[((size_t)r * groups + grp) * n + (n8_0 << 3) + c] = __float2bfloat16(sum);
    }
}

// Fused block-diagonal L1 FP8 GEMV (`wo_a`) outputting MXFP8 codes+scales
// directly for `wo_b` (16 warps = 4 N8 tiles x 4 in-CTA K-split in smem,
// `ld.global.nc.L1::no_allocate`, ZERO global partials/`__threadfence()`/`atomicAdd`).
// Grid: (n / 32, groups, 1), Block: 512 (16 warps).
extern "C" __global__ void __launch_bounds__(512, 1) dsv41_fp8_gemv_groups_mx_q(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[4][16][32];
    const unsigned int blk32 = blockIdx.x, grp = blockIdx.y;
    if (blk32 >= (n >> 5) || grp >= groups) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int wi_n = warp & 3u, wi_k = warp >> 2;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n8 = (blk32 << 2) + wi_n;
    const unsigned int n_kp = k >> 6;
    const unsigned int p0 = (n_kp * wi_k) >> 2;
    const unsigned int p1 = (n_kp * (wi_k + 1u)) >> 2;
    const size_t w_grp = (size_t)grp * (n >> 3) * n_kp * 512ull;
    const size_t s_grp = (size_t)grp * (n >> 3) * n_kp * 16ull;
    const unsigned char* w_base = w_l1 + w_grp + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l1 + s_grp + (size_t)n8 * n_kp * 16ull + g * 2u;
    const unsigned int full_k = groups * k;
    const unsigned int full_sb = full_k >> 5;
    const unsigned int grp_k = grp * k;
    const unsigned int grp_sb = grp_k >> 5;
    const bool hi_m = M > 8u;
    const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int kp = p0; kp < p1; ++kp) {
        const uint4 w = l3_ld_v4_nc256(w_base + (size_t)kp * 512ull);
        const unsigned int s = l3_ld_u16_ca(s_base + (size_t)kp * 16ull);
        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        const unsigned int k_off = grp_k + (kp << 6);
        if (g < M) {
            const unsigned char* r0 = act_q + (size_t)g * full_k + k_off;
            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
        }
        if (hi_m && g + 8u < M) {
            const unsigned char* r1 = act_q + (size_t)(g + 8u) * full_k + k_off;
            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
        }
        const unsigned int sfa = (sf_row < M)
            ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                  act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp)))
            : 0u;
        l3_mma_fp8(acc, a0, w.x, w.y, sfa, 0, s, 0);
        l3_mma_fp8(acc, a1, w.z, w.w, sfa, 1, s, 1);
    }
    const unsigned int col0 = wi_n * 8u + 2u * t;
    if (g < M) {
        sm[wi_k][g][col0] = acc[0];
        sm[wi_k][g][col0 + 1u] = acc[1];
    }
    if (hi_m && g + 8u < M) {
        sm[wi_k][g + 8u][col0] = acc[2];
        sm[wi_k][g + 8u][col0 + 1u] = acc[3];
    }
    __syncthreads();
    const unsigned int out_w = groups * n;
    const unsigned int out_sb = out_w >> 5;
    const unsigned int out_blk = grp * (n >> 5) + blk32;
    if (warp < M) {
        // Round to BF16 first (matching exact `wo_a` BF16 -> `act_quant_mx` path!).
        const float sum = (sm[0][warp][lane] + sm[1][warp][lane]) +
                          (sm[2][warp][lane] + sm[3][warp][lane]);
        const float v = dsv41_bf16(sum);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_byte);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            v * inv_s, __NV_SATFINITE, __NV_E4M3);
        out_q[(size_t)warp * out_w + out_blk * 32u + lane] = code;
        if (lane == 0u) out_sf[(size_t)warp * out_sb + out_blk] = sf_byte;
    }
}

// K-split=4 fused block-diagonal L1 FP8 GEMV (`wo_a` -> MXFP8: 32 x 2 x 4 = 256 CTAs
// across 48 SMs, eliminating the 64-CTA 1.33-wave tail -> 40.0 us vs 57.3 us, 0-diff).
// Self-resetting `counters` (0 at start & end) makes it 100% CUDA-graph safe.
// Grid: (n / 32, groups, 4), Block: 128 (4 warps = 4 N8 tiles).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp8_gemv_groups_mx_q_ks4(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_l1,
    const unsigned char* __restrict__ s_l1,
    float* __restrict__ partials,
    unsigned int* __restrict__ counters,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int M,
    unsigned int groups,
    unsigned int n,
    unsigned int k) {
    atlas_pdl_enter_serial();
    __shared__ float sm[16][32];
    __shared__ int is_last;
    const unsigned int blk32 = blockIdx.x, grp = blockIdx.y, ks = blockIdx.z;
    if (blk32 >= (n >> 5) || grp >= groups) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n8 = (blk32 << 2) + warp, n_kp = k >> 6;
    const unsigned int p0 = (n_kp * ks) >> 2;
    const unsigned int p1 = (n_kp * (ks + 1u)) >> 2;
    const size_t w_grp = (size_t)grp * (n >> 3) * n_kp * 512ull;
    const size_t s_grp = (size_t)grp * (n >> 3) * n_kp * 16ull;
    const unsigned char* wb = w_l1 + w_grp + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + s_grp + (size_t)n8 * n_kp * 16ull + g * 2u;
    const unsigned int full_k = groups * k, full_sb = full_k >> 5;
    const unsigned int grp_k = grp * k, grp_sb = grp_k >> 5;
    const bool hi_m = M > 8u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        uint4 wc = l3_ld_v4(wb + (size_t)p0 * 512ull);
        unsigned int sc = l3_ld_u16(sb + (size_t)p0 * 16ull);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wn;
            unsigned int sn = 0u;
            if (kp + 1u < p1) {
                wn = l3_ld_v4(wb + (size_t)(kp + 1u) * 512ull);
                sn = l3_ld_u16(sb + (size_t)(kp + 1u) * 16ull);
            }
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
            const unsigned int k_off = grp_k + (kp << 6);
            if (g < M) {
                const unsigned char* r0 = act_q + (size_t)g * full_k + k_off;
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(r0 + 48u + 4u * t));
            }
            if (hi_m && g + 8u < M) {
                const unsigned char* r1 = act_q + (size_t)(g + 8u) * full_k + k_off;
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(r1 + 48u + 4u * t));
            }
            const unsigned int sf_row = hi_m ? (g + 8u * (lane & 1u)) : g;
            const unsigned int sfa = (sf_row < M)
                ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                      act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp)))
                : 0u;
            l3_mma_fp8(acc, a0, wc.x, wc.y, sfa, 0, sc, 0);
            l3_mma_fp8(acc, a1, wc.z, wc.w, sfa, 1, sc, 1);
            wc = wn;
            sc = sn;
        }
    }
    const unsigned int col0 = warp * 8u + 2u * t;
    if (g < M) {
        sm[g][col0] = acc[0];
        sm[g][col0 + 1u] = acc[1];
    }
    if (hi_m && g + 8u < M) {
        sm[g + 8u][col0] = acc[2];
        sm[g + 8u][col0 + 1u] = acc[3];
    }
    __syncthreads();
    const unsigned int out_blk = grp * (n >> 5) + blk32;
    float* p_blk = partials + (size_t)out_blk * 4u * 16u * 32u;
    for (unsigned int r = warp; r < M; r += 4u) {
        p_blk[(ks * 16u + r) * 32u + lane] = sm[r][lane];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned int old = atomicAdd(&counters[out_blk], 1u);
        is_last = (old == 3u);
        if (is_last) counters[out_blk] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    const unsigned int out_w = groups * n, out_sb = out_w >> 5;
    for (unsigned int r = warp; r < M; r += 4u) {
        const float sum = (p_blk[(0u * 16u + r) * 32u + lane] +
                           p_blk[(1u * 16u + r) * 32u + lane]) +
                          (p_blk[(2u * 16u + r) * 32u + lane] +
                           p_blk[(3u * 16u + r) * 32u + lane]);
        const float v = dsv41_bf16(sum);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_byte);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            v * inv_s, __NV_SATFINITE, __NV_E4M3);
        out_q[(size_t)r * out_w + out_blk * 32u + lane] = code;
        if (lane == 0u) out_sf[(size_t)r * out_sb + out_blk] = sf_byte;
    }
}

// ---------------------------------------------------------------------------
// 3b. Wide SM121 L1 FP8 GEMM for 17 <= M <= 64 (single, two-proj, groups_q)
//     Reads each L1 FP8 weight tile ONCE across up to 4 M-tiles of 16 rows
//     (~240+ GB/s), eliminating padded 128x128 cuBLASLt calls on C=2/4/8!
// ---------------------------------------------------------------------------

// Core WK-warp contiguous-K L1 FP8 GEMM for 1 N8-tile (8 output rows) and M <= 64.
// Unrolled over `mt` so `acc[4][4]` stays 100% in registers (zero stack spills).
template <int WK>
static __device__ __forceinline__ void l1_gemm_n8_wide_core(
    const unsigned char* act_q, const unsigned char* act_sf,
    const unsigned char* w_l1, const unsigned char* s_l1,
    unsigned int M, unsigned int K, unsigned int n8,
    float (&acc)[4][4]) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int n_mt = (M + 15u) >> 4;
    const unsigned int p0 = (n_kp * warp) / (unsigned int)WK;
    const unsigned int p1 = (n_kp * (warp + 1u)) / (unsigned int)WK;
    const unsigned char* wb = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    if (p0 < p1) {
        uint4 wc = l3_ld_v4(wb + (size_t)p0 * 512ull);
        unsigned int sc = l3_ld_u16(sb + (size_t)p0 * 16ull);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wn;
            unsigned int sn = 0u;
            if (kp + 1u < p1) {
                wn = l3_ld_v4(wb + (size_t)(kp + 1u) * 512ull);
                sn = l3_ld_u16(sb + (size_t)(kp + 1u) * 16ull);
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if ((unsigned int)mt < n_mt) {
                    const unsigned int r0 = (unsigned int)mt << 4;
                    const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
                    unsigned int a0[4], a1[4], sfa;
                    l3_load_act_64(
                        act_q + (size_t)r0 * K,
                        act_sf + (size_t)r0 * (K >> 5),
                        sub, K, kp, g, t, lane, a0, a1, sfa);
                    l3_mma_fp8(acc[mt], a0, wc.x, wc.y, sfa, 0, sc, 0);
                    l3_mma_fp8(acc[mt], a1, wc.z, wc.w, sfa, 1, sc, 1);
                }
            }
            wc = wn; sc = sn;
        }
    }
}

// Zero-smem full-K-per-warp Wide L1 FP8 GEMM (`N32` = 4 N8 tiles/CTA, 4 warps,
// 1-deep software pipelined, streaming `l3_ld_v4_nc256`, `1 <= M <= 64`): brings
// `wq_b` & `wo_b` at C=4/C=8 from ~160 GB/s to ~270 GB/s with 4x fewer act loads.
// Intentionally omitted from `DSV41_PDL_KERNELS` so `wo_b` does not overlap
// `wo_a` and `hc_mix_fused` 3-way on 48 SMs during C=8 verify (-3.7 ms/step).
// Grid: (N / 32, 1, 1), Block: 128 (4 warps). N % 32 == 0, K % 64 == 0.
extern "C" __global__ void __launch_bounds__(128, 3) dsv41_fp8_gemm_mx_wide_n32(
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
    const unsigned int n32 = blockIdx.x;
    if (n32 >= (N >> 5) || M == 0u || M > 64u) return;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n8 = (n32 << 2) + warp;
    const unsigned int n_kp = K >> 6;
    const unsigned int n_mt = (M + 15u) >> 4;
    const unsigned char* wb = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    if (n_kp > 0u) {
        uint4 wc = l3_ld_v4_nc256(wb);
        unsigned int sc = l3_ld_u16_ca(sb);
        for (unsigned int kp = 0u; kp < n_kp; ++kp) {
            uint4 wn;
            unsigned int sn = 0u;
            if (kp + 1u < n_kp) {
                wn = l3_ld_v4_nc256(wb + (size_t)(kp + 1u) * 512ull);
                sn = l3_ld_u16_ca(sb + (size_t)(kp + 1u) * 16ull);
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if ((unsigned int)mt < n_mt) {
                    const unsigned int r0 = (unsigned int)mt << 4;
                    const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
                    unsigned int a0[4], a1[4], sfa;
                    l3_load_act_64(
                        act_q + (size_t)r0 * K,
                        act_sf + (size_t)r0 * (K >> 5),
                        sub, K, kp, g, t, lane, a0, a1, sfa);
                    l3_mma_fp8(acc[mt], a0, wc.x, wc.y, sfa, 0, sc, 0);
                    l3_mma_fp8(acc[mt], a1, wc.z, wc.w, sfa, 1, sc, 1);
                }
            }
            wc = wn;
            sc = sn;
        }
    }
    const unsigned int col = (n8 << 3) + 2u * t;
    const unsigned int part_n = N >> 2;
    const unsigned int p = col / part_n, pcol = col % part_n;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if ((unsigned int)mt < n_mt) {
            const unsigned int r0 = (unsigned int)mt << 4;
            const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
            if (out_mode == 0u) {
                if (g < sub) {
                    *reinterpret_cast<unsigned int*>(
                        reinterpret_cast<__nv_bfloat16*>(out) + (size_t)(r0 + g) * out_stride + col) =
                        dsv41_pack2(acc[mt][0], acc[mt][1]);
                }
                if (g + 8u < sub) {
                    *reinterpret_cast<unsigned int*>(
                        reinterpret_cast<__nv_bfloat16*>(out) + (size_t)(r0 + g + 8u) * out_stride + col) =
                        dsv41_pack2(acc[mt][2], acc[mt][3]);
                }
            } else if (out_mode == 1u) {
                if (g < sub) {
                    float* dst = reinterpret_cast<float*>(out) + (size_t)(r0 + g) * out_stride + col;
                    dst[0] = acc[mt][0];
                    dst[1] = acc[mt][1];
                }
                if (g + 8u < sub) {
                    float* dst = reinterpret_cast<float*>(out) + (size_t)(r0 + g + 8u) * out_stride + col;
                    dst[0] = acc[mt][2];
                    dst[1] = acc[mt][3];
                }
            } else {
                if (g < sub) {
                    *reinterpret_cast<unsigned int*>(
                        reinterpret_cast<__nv_bfloat16*>(out) + ((size_t)p * M + r0 + g) * part_n + pcol) =
                        dsv41_pack2(acc[mt][0], acc[mt][1]);
                }
                if (g + 8u < sub) {
                    *reinterpret_cast<unsigned int*>(
                        reinterpret_cast<__nv_bfloat16*>(out) + ((size_t)p * M + r0 + g + 8u) * part_n + pcol) =
                        dsv41_pack2(acc[mt][2], acc[mt][3]);
                }
            }
        }
    }
}

// Wide L1 FP8 GEMM (1 <= M <= 64, out_mode 0=BF16, 1=FP32, 2=SublayerParts).
// Grid: (N / 8, 1, 1), Block: 128 (4 warps).
extern "C" __global__ void __launch_bounds__(128) dsv41_fp8_gemm_mx_wide(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[4][16][8];
    const unsigned int n8 = blockIdx.x;
    if (n8 >= (N >> 3) || M == 0u || M > 64u) return;
    float acc[4][4];
    l1_gemm_n8_wide_core<4>(act_q, act_sf, w_l1, s_l1, M, K, n8, acc);
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_mt = (M + 15u) >> 4;
    const unsigned int part_n = N >> 2;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if ((unsigned int)mt < n_mt) {
            const unsigned int r0 = (unsigned int)mt << 4;
            const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
            if (g < sub) {
                sm[warp][g][2u * t] = acc[mt][0];
                sm[warp][g][2u * t + 1u] = acc[mt][1];
            }
            if (g + 8u < sub) {
                sm[warp][g + 8u][2u * t] = acc[mt][2];
                sm[warp][g + 8u][2u * t + 1u] = acc[mt][3];
            }
            __syncthreads();
            if (tid < sub * 8u) {
                const unsigned int r = tid >> 3, c = tid & 7u;
                const float sum = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
                const unsigned int row = r0 + r;
                const unsigned int col = (n8 << 3) + c;
                if (out_mode == 0u) {
                    reinterpret_cast<__nv_bfloat16*>(out)[(size_t)row * out_stride + col] =
                        __float2bfloat16(sum);
                } else if (out_mode == 1u) {
                    reinterpret_cast<float*>(out)[(size_t)row * out_stride + col] = sum;
                } else {
                    const unsigned int p = col / part_n, pcol = col % part_n;
                    reinterpret_cast<__nv_bfloat16*>(out)[((size_t)p * M + row) * part_n + pcol] =
                        __float2bfloat16(sum);
                }
            }
            if ((unsigned int)mt + 1u < n_mt) __syncthreads();
        }
    }
}

// Wide fused two-projection L1 FP8 GEMM (1 <= M <= 64, e.g. wq_a+wkv or shared w1+w3).
// 4 warps (higher SM occupancy, zero register-cap stalls) + .ca.L2::256B loads.
// Grid: (na / 8 + nb / 8, 1, 1), Block: 128 (4 warps).
extern "C" __global__ void __launch_bounds__(128) dsv41_fp8_gemm_two_mx_wide(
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
    __shared__ float sm[4][16][8];
    const unsigned int na8 = na >> 3;
    const bool is_b = blockIdx.x >= na8;
    const unsigned int n8 = is_b ? (blockIdx.x - na8) : blockIdx.x;
    const unsigned int n_this = is_b ? nb : na;
    if (n8 >= (n_this >> 3) || M == 0u || M > 64u) return;
    float acc[4][4];
    l1_gemm_n8_wide_core<4>(
        act_q, act_sf, is_b ? wb_l1 : wa_l1, is_b ? sb_l1 : sa_l1, M, K, n8, acc);
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_mt = (M + 15u) >> 4;
    __nv_bfloat16* dst = is_b ? out_b : out_a;
    const unsigned int stride = is_b ? stride_b : stride_a;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if ((unsigned int)mt < n_mt) {
            const unsigned int r0 = (unsigned int)mt << 4;
            const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
            if (g < sub) {
                sm[warp][g][2u * t] = acc[mt][0];
                sm[warp][g][2u * t + 1u] = acc[mt][1];
            }
            if (g + 8u < sub) {
                sm[warp][g + 8u][2u * t] = acc[mt][2];
                sm[warp][g + 8u][2u * t + 1u] = acc[mt][3];
            }
            __syncthreads();
            if (tid < sub * 8u) {
                const unsigned int r = tid >> 3, c = tid & 7u;
                const float sum = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
                dst[(size_t)(r0 + r) * stride + (n8 << 3) + c] = __float2bfloat16(sum);
            }
            if ((unsigned int)mt + 1u < n_mt) __syncthreads();
        }
    }
}

// Wide K-split=4 fused block-diagonal L1 FP8 GEMM (`wo_a`, 1 <= M <= 64 -> MXFP8).
// Launches 32 x 2 x 4 = 256 CTAs across 48 SMs (zero 64-CTA tail, 0 stack spills).
// Grid: (n / 32, groups, 4), Block: 128 (4 warps = 4 N8 tiles).
extern "C" __global__ void __launch_bounds__(128) dsv41_fp8_gemm_groups_mx_q_wide_ks4(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ w_l1,
    const unsigned char* __restrict__ s_l1,
    float* __restrict__ partials,
    unsigned int* __restrict__ counters,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_sf,
    unsigned int M,
    unsigned int groups,
    unsigned int n,
    unsigned int k) {
    atlas_pdl_enter_serial();
    __shared__ float sm[16][32];
    __shared__ int is_last;
    const unsigned int blk32 = blockIdx.x, grp = blockIdx.y, ks = blockIdx.z;
    if (blk32 >= (n >> 5) || grp >= groups || M == 0u || M > 64u) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n8 = (blk32 << 2) + warp, n_kp = k >> 6;
    const unsigned int p0 = (n_kp * ks) >> 2;
    const unsigned int p1 = (n_kp * (ks + 1u)) >> 2;
    const size_t w_grp = (size_t)grp * (n >> 3) * n_kp * 512ull;
    const size_t s_grp = (size_t)grp * (n >> 3) * n_kp * 16ull;
    const unsigned char* wb = w_l1 + w_grp + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + s_grp + (size_t)n8 * n_kp * 16ull + g * 2u;
    const unsigned int full_k = groups * k, full_sb = full_k >> 5;
    const unsigned int grp_k = grp * k, grp_sb = grp_k >> 5;
    const unsigned int n_mt = (M + 15u) >> 4;
    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    if (p0 < p1) {
        uint4 wc = l3_ld_v4(wb + (size_t)p0 * 512ull);
        unsigned int sc = l3_ld_u16(sb + (size_t)p0 * 16ull);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wn;
            unsigned int sn = 0u;
            if (kp + 1u < p1) {
                wn = l3_ld_v4(wb + (size_t)(kp + 1u) * 512ull);
                sn = l3_ld_u16(sb + (size_t)(kp + 1u) * 16ull);
            }
            const unsigned int k_off = grp_k + (kp << 6);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if ((unsigned int)mt < n_mt) {
                    const unsigned int r0_base = (unsigned int)mt << 4;
                    const unsigned int r0 = r0_base + g, r1 = r0 + 8u;
                    unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                    if (r0 < M) {
                        const unsigned char* p_r0 = act_q + (size_t)r0 * full_k + k_off;
                        a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 4u * t));
                        a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 16u + 4u * t));
                        a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 32u + 4u * t));
                        a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 48u + 4u * t));
                    }
                    if (r1 < M) {
                        const unsigned char* p_r1 = act_q + (size_t)r1 * full_k + k_off;
                        a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 4u * t));
                        a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 16u + 4u * t));
                        a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 32u + 4u * t));
                        a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 48u + 4u * t));
                    }
                    const unsigned int sf_row = r0_base + g + 8u * (lane & 1u);
                    const unsigned int sfa = (sf_row < M)
                        ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                              act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp)))
                        : 0u;
                    l3_mma_fp8(acc[mt], a0, wc.x, wc.y, sfa, 0, sc, 0);
                    l3_mma_fp8(acc[mt], a1, wc.z, wc.w, sfa, 1, sc, 1);
                }
            }
            wc = wn; sc = sn;
        }
    }
    const unsigned int col0 = warp * 8u + 2u * t;
    const unsigned int out_blk = grp * (n >> 5) + blk32;
    float* p_blk = partials + (size_t)out_blk * 4u * 64u * 32u;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if ((unsigned int)mt < n_mt) {
            const unsigned int r0 = (unsigned int)mt << 4;
            const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
            if (g < sub) {
                sm[g][col0] = acc[mt][0];
                sm[g][col0 + 1u] = acc[mt][1];
            }
            if (g + 8u < sub) {
                sm[g + 8u][col0] = acc[mt][2];
                sm[g + 8u][col0 + 1u] = acc[mt][3];
            }
            __syncthreads();
            for (unsigned int r = warp; r < sub; r += 4u)
                p_blk[(ks * 64u + r0 + r) * 32u + lane] = sm[r][lane];
            if ((unsigned int)mt + 1u < n_mt) __syncthreads();
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned int old = atomicAdd(&counters[out_blk], 1u);
        is_last = (old == 3u);
        if (is_last) counters[out_blk] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    const unsigned int out_w = groups * n, out_sb = out_w >> 5;
    for (unsigned int r = warp; r < M; r += 4u) {
        const float sum = (p_blk[(0u * 64u + r) * 32u + lane] +
                           p_blk[(1u * 64u + r) * 32u + lane]) +
                          (p_blk[(2u * 64u + r) * 32u + lane] +
                           p_blk[(3u * 64u + r) * 32u + lane]);
        const float v = dsv41_bf16(sum);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_byte);
        out_q[(size_t)r * out_w + out_blk * 32u + lane] =
            (unsigned char)__nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0u) out_sf[(size_t)r * out_sb + out_blk] = sf_byte;
    }
}

// Wide block-diagonal L1 FP8 GEMM (`wo_a`, 1 <= M <= 64) outputting MXFP8 codes+scales
// directly for `wo_b`, reading each group's L1 weights ONCE across all 4 M-tiles.
// Grid: (n / 32, groups, 1), Block: 256 (4 N8 x 2 K-split = 32 output rows).
extern "C" __global__ void __launch_bounds__(256) dsv41_fp8_gemm_groups_mx_q_wide(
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
    atlas_pdl_enter_serial();
    __shared__ float sm[2][16][32];
    const unsigned int blk32 = blockIdx.x, grp = blockIdx.y;
    if (blk32 >= (n >> 5) || grp >= groups || M == 0u || M > 64u) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp >> 1;
    const unsigned int kw = warp & 1u;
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
    const unsigned int p0 = (n_kp * kw) >> 1;
    const unsigned int p1 = (n_kp * (kw + 1u)) >> 1;
    const unsigned int n_mt = (M + 15u) >> 4;
    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    if (p0 < p1) {
        uint4 wc = l3_ld_v4_nc256(w_base + (size_t)p0 * 512ull);
        unsigned int sc = l3_ld_u16_ca(s_base + (size_t)p0 * 16ull);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wn;
            unsigned int sn = 0u;
            if (kp + 1u < p1) {
                wn = l3_ld_v4_nc256(w_base + (size_t)(kp + 1u) * 512ull);
                sn = l3_ld_u16_ca(s_base + (size_t)(kp + 1u) * 16ull);
            }
            const unsigned int k_off = grp_k + (kp << 6);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if ((unsigned int)mt < n_mt) {
                    const unsigned int r0_base = (unsigned int)mt << 4;
                    const unsigned int r0 = r0_base + g, r1 = r0 + 8u;
                    unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                    if (r0 < M) {
                        const unsigned char* p_r0 = act_q + (size_t)r0 * full_k + k_off;
                        a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 4u * t));
                        a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 16u + 4u * t));
                        a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 32u + 4u * t));
                        a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_r0 + 48u + 4u * t));
                    }
                    if (r1 < M) {
                        const unsigned char* p_r1 = act_q + (size_t)r1 * full_k + k_off;
                        a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 4u * t));
                        a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 16u + 4u * t));
                        a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 32u + 4u * t));
                        a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_r1 + 48u + 4u * t));
                    }
                    const unsigned int sf_row = r0_base + g + 8u * (lane & 1u);
                    const unsigned int sfa = (sf_row < M)
                        ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                              act_sf + (size_t)sf_row * full_sb + grp_sb + 2u * kp)))
                        : 0u;
                    l3_mma_fp8(acc[mt], a0, wc.x, wc.y, sfa, 0, sc, 0);
                    l3_mma_fp8(acc[mt], a1, wc.z, wc.w, sfa, 1, sc, 1);
                }
            }
            wc = wn; sc = sn;
        }
    }
    const unsigned int col0 = ng * 8u + 2u * t;
    const unsigned int out_w = groups * n;
    const unsigned int out_sb = out_w >> 5;
    const unsigned int out_blk = grp * (n >> 5) + blk32;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if ((unsigned int)mt < n_mt) {
            const unsigned int r0_base = (unsigned int)mt << 4;
            const unsigned int sub = (M - r0_base < 16u) ? (M - r0_base) : 16u;
            if (g < sub) {
                sm[kw][g][col0] = acc[mt][0];
                sm[kw][g][col0 + 1u] = acc[mt][1];
            }
            if (g + 8u < sub) {
                sm[kw][g + 8u][col0] = acc[mt][2];
                sm[kw][g + 8u][col0 + 1u] = acc[mt][3];
            }
            __syncthreads();
            for (unsigned int r = warp; r < sub; r += 8u) {
                const float v = dsv41_bf16(sm[0][r][lane] + sm[1][r][lane]);
                float amax = fabsf(v);
                #pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
                const float inv_s = dsv41_fp8_inv_scale(sf_byte);
                const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
                    v * inv_s, __NV_SATFINITE, __NV_E4M3);
                const unsigned int row = r0_base + r;
                out_q[(size_t)row * out_w + out_blk * 32u + lane] = code;
                if (lane == 0u) out_sf[(size_t)row * out_sb + out_blk] = sf_byte;
            }
            if ((unsigned int)mt + 1u < n_mt) __syncthreads();
        }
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
    __shared__ float sm[4][16][16];
    const unsigned int n16 = blockIdx.x;
    const unsigned int n8_0 = n16 << 1;
    if (n8_0 >= (N >> 3)) return;
    const bool has_hi = (n8_0 + 1u) < (N >> 3);
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned char* wb0 = w_l1 + (size_t)n8_0 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb0 = s_l1 + (size_t)n8_0 * n_kp * 16ull + g * 2u;
    const unsigned char* wb1 = has_hi ? (wb0 + (size_t)n_kp * 512ull) : wb0;
    const unsigned char* sb1 = has_hi ? (sb0 + (size_t)n_kp * 16ull) : sb0;
    const __nv_bfloat16* x_r0 = (g < M) ? x + (size_t)g * K : nullptr;
    const __nv_bfloat16* x_r1 = (g + 8u < M) ? x + (size_t)(g + 8u) * K : nullptr;
    const unsigned int p0 = (n_kp * warp) >> 2;
    const unsigned int p1 = (n_kp * (warp + 1u)) >> 2;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        uint4 w0a = l3_ld_v4_ca(wb0 + (size_t)p0 * 512ull);
        unsigned int s0a = l3_ld_u16_ca(sb0 + (size_t)p0 * 16ull);
        uint4 w0b = has_hi ? l3_ld_v4_ca(wb1 + (size_t)p0 * 512ull) : w0a;
        unsigned int s0b = has_hi ? l3_ld_u16_ca(sb1 + (size_t)p0 * 16ull) : s0a;
        uint4 w1a, w1b;
        unsigned int s1a = 0u, s1b = 0u;
        if (p0 + 1u < p1) {
            w1a = l3_ld_v4_ca(wb0 + (size_t)(p0 + 1u) * 512ull);
            s1a = l3_ld_u16_ca(sb0 + (size_t)(p0 + 1u) * 16ull);
            if (has_hi) {
                w1b = l3_ld_v4_ca(wb1 + (size_t)(p0 + 1u) * 512ull);
                s1b = l3_ld_u16_ca(sb1 + (size_t)(p0 + 1u) * 16ull);
            }
        }
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 w2a, w2b;
            unsigned int s2a = 0u, s2b = 0u;
            if (kp + 2u < p1) {
                w2a = l3_ld_v4_ca(wb0 + (size_t)(kp + 2u) * 512ull);
                s2a = l3_ld_u16_ca(sb0 + (size_t)(kp + 2u) * 16ull);
                if (has_hi) {
                    w2b = l3_ld_v4_ca(wb1 + (size_t)(kp + 2u) * 512ull);
                    s2b = l3_ld_u16_ca(sb1 + (size_t)(kp + 2u) * 16ull);
                }
            }
            const float sfa0 = __uint_as_float((s0a & 0xFFu) << 23);
            const float sfa1 = __uint_as_float(((s0a >> 8) & 0xFFu) << 23);
            const float sfb0 = __uint_as_float((s0b & 0xFFu) << 23);
            const float sfb1 = __uint_as_float(((s0b >> 8) & 0xFFu) << 23);
            const unsigned int k0 = (kp << 6) + 4u * t;
            const unsigned int wa[4] = {w0a.x, w0a.y, w0a.z, w0a.w};
            const unsigned int wb[4] = {w0b.x, w0b.y, w0b.z, w0b.w};
            const float sfsa[4] = {sfa0, sfa0, sfa1, sfa1};
            const float sfsb[4] = {sfb0, sfb0, sfb1, sfb1};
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
                l3_dequant_fp8x4_bf16(wa[q], sfsa[q], b0, b1);
                l3_mma_bf16(acc0, a, b0, b1);
                if (has_hi) {
                    l3_dequant_fp8x4_bf16(wb[q], sfsb[q], b0, b1);
                    l3_mma_bf16(acc1, a, b0, b1);
                }
            }
            w0a = w1a; s0a = s1a; w0b = w1b; s0b = s1b;
            w1a = w2a; s1a = s2a; w1b = w2b; s1b = s2b;
        }
    }
    if (g < M) {
        sm[warp][g][2u * t] = acc0[0];
        sm[warp][g][2u * t + 1u] = acc0[1];
        sm[warp][g][8u + 2u * t] = acc1[0];
        sm[warp][g][8u + 2u * t + 1u] = acc1[1];
    }
    if (g + 8u < M) {
        sm[warp][g + 8u][2u * t] = acc0[2];
        sm[warp][g + 8u][2u * t + 1u] = acc0[3];
        sm[warp][g + 8u][8u + 2u * t] = acc1[2];
        sm[warp][g + 8u][8u + 2u * t + 1u] = acc1[3];
    }
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    const unsigned int cols_out = has_hi ? 16u : 8u;
    for (unsigned int idx = tid; idx < M * cols_out; idx += 128u) {
        const unsigned int r = idx / cols_out, c = idx % cols_out;
        const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
        out[(size_t)r * out_stride + (n8_0 << 3) + c] = sum;
    }
}

// Single-pass multi-group `HeadPick` BF16-activation L1 FP8 GEMV for 17 <= M <= 64:
// streams the 170 MB L1 FP8 head ONCE for up to 64 rows (4x faster on C=8 verify!).
// Grid: (N / 8, 1, 1), Block: 128 (4 contiguous-K warps).
extern "C" __global__ void __launch_bounds__(128) dsv41_fp8_gemv_bf16_l1_wide(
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
    const unsigned int p0 = (n_kp * warp) >> 2;
    const unsigned int p1 = (n_kp * (warp + 1u)) >> 2;
    const unsigned char* wb = w_l1 + (size_t)n8 * n_kp * 512ull + lane * 16u;
    const unsigned char* sb = s_l1 + (size_t)n8 * n_kp * 16ull + g * 2u;
    const unsigned int groups = (M + 15u) >> 4;
    float acc[4][4];
    #pragma unroll
    for (int gr = 0; gr < 4; ++gr)
        acc[gr][0] = acc[gr][1] = acc[gr][2] = acc[gr][3] = 0.0f;
    if (p0 < p1) {
        uint4 w0 = l3_ld_v4(wb + (size_t)p0 * 512ull);
        unsigned int s0 = l3_ld_u16(sb + (size_t)p0 * 16ull);
        uint4 w1;
        unsigned int s1 = 0u;
        if (p0 + 1u < p1) {
            w1 = l3_ld_v4(wb + (size_t)(p0 + 1u) * 512ull);
            s1 = l3_ld_u16(sb + (size_t)(p0 + 1u) * 16ull);
        }
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 w2;
            unsigned int s2 = 0u;
            if (kp + 2u < p1) {
                w2 = l3_ld_v4(wb + (size_t)(kp + 2u) * 512ull);
                s2 = l3_ld_u16(sb + (size_t)(kp + 2u) * 16ull);
            }
            const float sf0 = __uint_as_float((s0 & 0xFFu) << 23);
            const float sf1 = __uint_as_float(((s0 >> 8) & 0xFFu) << 23);
            const unsigned int k0 = (kp << 6) + 4u * t;
            const unsigned int wa[4] = {w0.x, w0.y, w0.z, w0.w};
            const float sfs[4] = {sf0, sf0, sf1, sf1};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                unsigned int b0, b1;
                l3_dequant_fp8x4_bf16(wa[q], sfs[q], b0, b1);
                const unsigned int off = k0 + (unsigned int)q * 16u;
                for (unsigned int gr = 0u; gr < groups; ++gr) {
                    const unsigned int r0 = (gr << 4) + g;
                    const unsigned int r1 = r0 + 8u;
                    unsigned int a[4] = {0u, 0u, 0u, 0u};
                    if (r0 < M) {
                        const uint2 v = __ldg(reinterpret_cast<const uint2*>(x + (size_t)r0 * K + off));
                        a[0] = v.x; a[2] = v.y;
                    }
                    if (r1 < M) {
                        const uint2 v = __ldg(reinterpret_cast<const uint2*>(x + (size_t)r1 * K + off));
                        a[1] = v.x; a[3] = v.y;
                    }
                    l3_mma_bf16(acc[gr], a, b0, b1);
                }
            }
            w0 = w1; s0 = s1;
            w1 = w2; s1 = s2;
        }
    }
    const unsigned int tid = threadIdx.x;
    for (unsigned int gr = 0u; gr < groups; ++gr) {
        const unsigned int base_r = gr << 4;
        const unsigned int mgr = (M > base_r + 16u) ? 16u : (M - base_r);
        if (g < mgr) {
            sm[warp][g][2u * t] = acc[gr][0];
            sm[warp][g][2u * t + 1u] = acc[gr][1];
        }
        if (g + 8u < mgr) {
            sm[warp][g + 8u][2u * t] = acc[gr][2];
            sm[warp][g + 8u][2u * t + 1u] = acc[gr][3];
        }
        __syncthreads();
        if (tid < mgr * 8u) {
            const unsigned int r = tid >> 3, c = tid & 7u;
            const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
            out[(size_t)(base_r + r) * out_stride + (n8 << 3) + c] = sum;
        }
        __syncthreads();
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
    unsigned int num_experts,
    const unsigned long long* __restrict__ live_mask_ptr) {
    atlas_pdl_enter();
    const unsigned long long live_mask = (live_mask_ptr != nullptr) ? *live_mask_ptr : ~0ull;
    __shared__ unsigned int bits[16]; // 512 bits
    __shared__ unsigned int cnt_sm;
    const unsigned int tid = threadIdx.x;
    if (tid < 16u) bits[tid] = 0u;
    if (tid == 0u) cnt_sm = 0u;
    __syncthreads();
    const unsigned int pairs = M * top_k;
    if (tid < pairs) {
        const unsigned int r = tid / top_k;
        if (r >= 64u || (((live_mask >> r) & 1ull) != 0ull)) {
            const unsigned int e = chosen[tid];
            if (e < num_experts) atomicOr(&bits[e >> 5], 1u << (e & 31u));
        }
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
            if (r < 64u && (((live_mask >> r) & 1ull) == 0ull)) continue;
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

static __device__ __forceinline__ unsigned long long dsv41_pack_pick_key(float v, unsigned int e) {
    if (!(v > -INFINITY)) return 0ull;
    unsigned int b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    const unsigned int uv = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return ((unsigned long long)uv << 16) | (unsigned long long)(0xFFFFu - e);
}

template <int C>
static __device__ __forceinline__ void dsv41_pick_topk_warp(
    const float* __restrict__ score,
    const float* __restrict__ sb,
    unsigned int r,
    unsigned int M,
    unsigned int part_e,
    unsigned int lane,
    unsigned int experts,
    unsigned int top_k,
    unsigned int& my_e,
    float& my_sc) {
    float sv[C];
    unsigned long long keys[C];
    const float* s_row = score + (size_t)r * experts;
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const unsigned int e = lane + ((unsigned int)c << 5);
        float sc = 0.0f;
        if (e < experts) {
            if (part_e == 0u) {
                sc = __ldg(s_row + e);
            } else {
                unsigned int p = 0u, le = e;
                while (le >= part_e) {
                    le -= part_e;
                    ++p;
                }
                sc = __ldg(score + ((size_t)p * M + r) * part_e + le);
            }
        }
        sv[c] = sc;
        keys[c] = (e < experts) ? dsv41_pack_pick_key(sc + sb[e], e) : 0ull;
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
        if (bi < experts) {
            bsc = __shfl_sync(0xffffffffu, bsc, bi & 31u);
        }
        if (lane == k) {
            my_e = bi;
            my_sc = (bi < experts) ? bsc : 0.0f;
        }
    }
}

// Fused top-k pick + Dsv41MoeUnion build in a single 256-thread CTA (`1 <= M <= 16`,
// `experts <= 512`, `top_k <= 8`): lane-parallel score sum + direct expert bitmask
// cuts single-CTA latency from 7.6 us to 6.1 us (-0.06 ms/step).
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_pick_union(
    const float* __restrict__ score,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const unsigned int* __restrict__ token_ids,
    unsigned int image_token_id,
    Dsv41MoeUnion* __restrict__ u,
    unsigned int M,
    unsigned int experts,
    unsigned int top_k,
    float route_scale,
    unsigned int part_e,
    const unsigned long long* __restrict__ live_mask_ptr) {
    atlas_pdl_enter_serial();
    const unsigned long long live_mask = (live_mask_ptr != nullptr) ? *live_mask_ptr : ~0ull;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    __shared__ float s_b_def[512];
    __shared__ float s_b_vl[512];
    __shared__ unsigned short s_emask[512];
    __shared__ unsigned short s_chosen[16][8];
    __shared__ float s_weights[16][8];
    __shared__ unsigned int bits[16];
    __shared__ unsigned int s_exp[128];
    __shared__ unsigned int cnt_sm;

    const bool check_vl = (bias_vl != nullptr && token_ids != nullptr && image_token_id != 0u);
    if (tid < 16u) bits[tid] = 0u;
    if (tid == 0u) cnt_sm = 0u;
    for (unsigned int i = tid; i < experts; i += 256u) {
        s_b_def[i] = __ldg(bias + i);
        if (check_vl) s_b_vl[i] = __ldg(bias_vl + i);
        s_emask[i] = 0u;
    }
    __syncthreads();

    for (unsigned int r = warp; r < M; r += 8u) {
        if (r < 64u && (((live_mask >> r) & 1ull) == 0ull)) {
            if (lane < top_k) {
                s_chosen[r][lane] = (unsigned short)0xFFFFu;
                s_weights[r][lane] = 0.0f;
            }
            continue;
        }
        const bool use_vl = check_vl && (token_ids[r] == image_token_id);
        const float* sb = use_vl ? s_b_vl : s_b_def;
        unsigned int my_e;
        float my_sc;
        if (experts <= 128u) {
            dsv41_pick_topk_warp<4>(score, sb, r, M, part_e, lane, experts, top_k, my_e, my_sc);
        } else if (experts <= 384u) {
            dsv41_pick_topk_warp<12>(score, sb, r, M, part_e, lane, experts, top_k, my_e, my_sc);
        } else {
            dsv41_pick_topk_warp<16>(score, sb, r, M, part_e, lane, experts, top_k, my_e, my_sc);
        }
        // Lanes 0..top_k-1 hold the picked (my_e, my_sc) in parallel.
        float sum = (lane < top_k) ? my_sc : 0.0f;
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (lane < top_k) {
            const float inv = route_scale / (sum + 1e-20f);
            s_chosen[r][lane] = (my_e < experts) ? (unsigned short)my_e : (unsigned short)0xFFFFu;
            s_weights[r][lane] = (my_e < experts) ? (my_sc * inv) : 0.0f;
            if (my_e < experts) {
                atomicOr(&bits[my_e >> 5], 1u << (my_e & 31u));
                atomicOr(reinterpret_cast<unsigned int*>(&s_emask[my_e & ~1u]),
                         (1u << r) << ((my_e & 1u) * 16u));
            }
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const unsigned int words = (experts + 31u) >> 5;
        const unsigned int w_mask = (lane < words) ? bits[lane] : 0u;
        const unsigned int pc = __popc(w_mask);
        unsigned int off = pc;
        #pragma unroll
        for (unsigned int d = 1u; d < 16u; d <<= 1) {
            const unsigned int prev = __shfl_up_sync(0xffffffffu, off, d);
            if (lane >= d) off += prev;
        }
        const unsigned int base = off - pc;
        if (lane == 15u) {
            u->num_active = off;
            cnt_sm = off;
        }
        if (w_mask != 0u) {
            unsigned int m = w_mask;
            unsigned int pos = base;
            while (m) {
                const unsigned int b = (unsigned int)__ffs(m) - 1u;
                const unsigned int e = (lane << 5) + b;
                s_exp[pos] = e;
                u->experts[pos++] = e;
                m &= m - 1u;
            }
        }
    }
    __syncthreads();
    const unsigned int n_active = cnt_sm;
    if (tid < n_active) {
        const unsigned int e = s_exp[tid];
        const unsigned int mask = (unsigned int)s_emask[e];
        unsigned int lc = 0u;
        unsigned int slot_w[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        unsigned int rem = mask;
        while (rem) {
            const unsigned int r = (unsigned int)__ffs(rem) - 1u;
            rem &= rem - 1u;
            u->tok_list[tid][lc] = (unsigned char)r;
            const unsigned int shift = (r & 3u) << 3;
            slot_w[r >> 2] = (slot_w[r >> 2] & ~(0xFFu << shift)) | (lc << shift);
            float w = 0.0f;
            for (unsigned int s = 0u; s < top_k; ++s) {
                if ((unsigned int)s_chosen[r][s] == e) {
                    w = s_weights[r][s];
                    break;
                }
            }
            u->tok_w[tid][lc] = w;
            ++lc;
        }
        unsigned int* dst_slot = reinterpret_cast<unsigned int*>(u->tok_slot[tid]);
        dst_slot[0] = slot_w[0];
        dst_slot[1] = slot_w[1];
        dst_slot[2] = slot_w[2];
        dst_slot[3] = slot_w[3];
        u->tok_mask[tid] = (unsigned short)mask;
        u->tok_cnt[tid] = (unsigned char)lc;
    }
}

// Fused routed (L3 FP4) + shared (L1 FP8) gate/up + SwiGLU + MXFP8 act_quant.
// Each CTA computes 32 consecutive intermediate rows (1 MXFP8 scale block!).
// Grid: (inter_part / 32, max_routed + 1, 1), Block: 128 (4 contiguous-K warps,
// 4 blocks/SM, looping ng=0..1 so every warp streams 20 contiguous 512 B tiles).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_moe_up_mx(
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
    float limit,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    atlas_pdl_enter_serial();
    const bool shared_only = (slab == nullptr);
    const bool routed_only = (sw1_l1 == nullptr);
    const bool is_shared = shared_only || (!routed_only && blockIdx.y == 0u);
    const unsigned int active_u = routed_only ? blockIdx.y : (blockIdx.y - 1u);
    if (!is_shared && active_u >= u->num_active) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int kw = tid >> 5, lane = tid & 31u;  // 0..3: contiguous K-split
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int sb_k = K >> 5;
    const unsigned int p0 = (n_kp * kw) >> 2, p1 = (n_kp * (kw + 1u)) >> 2;
    const unsigned int n_steps = p1 - p0;

    __shared__ float sm_g[4][16][32];
    __shared__ float sm_u[4][16][32];
    __shared__ unsigned short tok_idx[16];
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

    const unsigned int r0_tok = (g < cnt) ? (unsigned int)tok_idx[g] : 0xFFu;
    const unsigned int r1_tok = (g + 8u < cnt) ? (unsigned int)tok_idx[g + 8u] : 0xFFu;
    const unsigned int sf_slot = g + 8u * (lane & 1u);
    const unsigned int sf_tok = (sf_slot < cnt) ? (unsigned int)tok_idx[sf_slot] : 0xFFu;

    if (!is_shared) {
        const unsigned int e = u->experts[active_u];
        const unsigned char* ep = slab + (size_t)e * slab_stride;
        const unsigned char* w3_p = ep + (size_t)(slab_data + slab_scales);
        const bool use_sc = (scale_code != nullptr);
        const unsigned char* c1 = use_sc ? (scale_code + (size_t)(e * 3u) * code_mat_stride) : nullptr;
        const unsigned char* c3 = use_sc ? (c1 + code_mat_stride) : nullptr;
        const unsigned int b1 = use_sc ? __ldg(reinterpret_cast<const unsigned int*>(c1)) : 0u;
        const unsigned int b3 = use_sc ? __ldg(reinterpret_cast<const unsigned int*>(c3)) : 0u;
        const unsigned int f_off = use_sc ? l3_sc_flags_off(slab_data) : 0u;
        const unsigned int* c1_c = use_sc ? reinterpret_cast<const unsigned int*>(c1 + 16u) : nullptr;
        const unsigned int* c1_f = use_sc ? reinterpret_cast<const unsigned int*>(c1 + f_off) : nullptr;
        const unsigned int* c3_c = use_sc ? reinterpret_cast<const unsigned int*>(c3 + 16u) : nullptr;
        const unsigned int* c3_f = use_sc ? reinterpret_cast<const unsigned int*>(c3 + f_off) : nullptr;

        for (unsigned int ng = 0u; ng < 2u; ++ng) {
            float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const size_t n16 = (size_t)blockIdx.x * 2ull + ng;
            const size_t tile_off = n16 * n_kp;
            const unsigned char* w1_d = ep + tile_off * 512ull + lane * 16u;
            const unsigned char* w1_s = ep + slab_data + tile_off * 32ull + g * 4u;
            const unsigned char* w3_d = w3_p + tile_off * 512ull + lane * 16u;
            const unsigned char* w3_s = w3_p + slab_data + tile_off * 32ull + g * 4u;
            if (p0 < p1) {
                if (use_sc) {
                    uint4 w1_c = l3_ld_v4_nc256(w1_d + (size_t)p0 * 512ull);
                    uint4 w3_c = l3_ld_v4_nc256(w3_d + (size_t)p0 * 512ull);
                    for (unsigned int s_base = 0u; s_base < n_steps; s_base += 32u) {
                        const unsigned int s_cnt =
                            (n_steps - s_base < 32u) ? (n_steps - s_base) : 32u;
                        unsigned int my_cw1 = 0u, my_rw1 = 0u, my_cw3 = 0u, my_rw3 = 0u;
                        if (lane < s_cnt) {
                            const size_t mt = tile_off + p0 + s_base + lane;
                            my_cw1 = l3_ld_u32_ca(c1_c + mt);
                            my_rw1 = (l3_ld_u32_ca(c1_f + (mt >> 5)) >> (mt & 31u)) & 1u;
                            my_cw3 = l3_ld_u32_ca(c3_c + mt);
                            my_rw3 = (l3_ld_u32_ca(c3_f + (mt >> 5)) >> (mt & 31u)) & 1u;
                        }
                        unsigned int s1_c = l3_sc_resolve_u32(
                            scale_exc, w1_s + (size_t)(p0 + s_base) * 32ull,
                            __shfl_sync(0xffffffffu, my_cw1, 0),
                            __shfl_sync(0xffffffffu, my_rw1, 0), b1, g);
                        unsigned int s3_c = l3_sc_resolve_u32(
                            scale_exc, w3_s + (size_t)(p0 + s_base) * 32ull,
                            __shfl_sync(0xffffffffu, my_cw3, 0),
                            __shfl_sync(0xffffffffu, my_rw3, 0), b3, g);
                        for (unsigned int s_off = 0u; s_off < s_cnt; ++s_off) {
                            const unsigned int kp = p0 + s_base + s_off;
                            uint4 w1_n, w3_n;
                            unsigned int s1_n = 0u, s3_n = 0u;
                            if (kp + 1u < p1) {
                                w1_n = l3_ld_v4_nc256(w1_d + (size_t)(kp + 1u) * 512ull);
                                w3_n = l3_ld_v4_nc256(w3_d + (size_t)(kp + 1u) * 512ull);
                            }
                            if (s_off + 1u < s_cnt) {
                                const unsigned int cw1_n = __shfl_sync(0xffffffffu, my_cw1, s_off + 1u);
                                const unsigned int rw1_n = __shfl_sync(0xffffffffu, my_rw1, s_off + 1u);
                                const unsigned int cw3_n = __shfl_sync(0xffffffffu, my_cw3, s_off + 1u);
                                const unsigned int rw3_n = __shfl_sync(0xffffffffu, my_rw3, s_off + 1u);
                                s1_n = l3_sc_resolve_u32(
                                    scale_exc, w1_s + (size_t)(kp + 1u) * 32ull, cw1_n, rw1_n, b1, g);
                                s3_n = l3_sc_resolve_u32(
                                    scale_exc, w3_s + (size_t)(kp + 1u) * 32ull, cw3_n, rw3_n, b3, g);
                            }
                            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                            const unsigned int k_off = kp << 6;
                            if (r0_tok != 0xFFu) {
                                const unsigned char* p0_a = act_q + (size_t)r0_tok * K + k_off;
                                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 4u * t));
                                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 16u + 4u * t));
                                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 32u + 4u * t));
                                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 48u + 4u * t));
                            }
                            if (r1_tok != 0xFFu) {
                                const unsigned char* p1_a = act_q + (size_t)r1_tok * K + k_off;
                                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 4u * t));
                                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 16u + 4u * t));
                                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 32u + 4u * t));
                                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 48u + 4u * t));
                            }
                            const unsigned int sfa = (sf_tok != 0xFFu)
                                ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                                      act_sf + (size_t)sf_tok * sb_k + 2u * kp)))
                                : 0u;
                            l3_mma_fp4(acc_g0, a0, (w1_c.x & 0x0F0F0F0Fu) << 2, (w1_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 0);
                            l3_mma_fp4(acc_g1, a0, (w1_c.y & 0x0F0F0F0Fu) << 2, (w1_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 1);
                            l3_mma_fp4(acc_u0, a0, (w3_c.x & 0x0F0F0F0Fu) << 2, (w3_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 0);
                            l3_mma_fp4(acc_u1, a0, (w3_c.y & 0x0F0F0F0Fu) << 2, (w3_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 1);
                            l3_mma_fp4(acc_g0, a1, (w1_c.z & 0x0F0F0F0Fu) << 2, (w1_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 2);
                            l3_mma_fp4(acc_g1, a1, (w1_c.w & 0x0F0F0F0Fu) << 2, (w1_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 3);
                            l3_mma_fp4(acc_u0, a1, (w3_c.z & 0x0F0F0F0Fu) << 2, (w3_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 2);
                            l3_mma_fp4(acc_u1, a1, (w3_c.w & 0x0F0F0F0Fu) << 2, (w3_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 3);
                            w1_c = w1_n;
                            w3_c = w3_n;
                            s1_c = s1_n;
                            s3_c = s3_n;
                        }
                    }
                } else {
                    uint4 w1_c = l3_ld_v4_nc256(w1_d + (size_t)p0 * 512ull);
                    unsigned int s1_c = l3_ld_u32_ca(w1_s + (size_t)p0 * 32ull);
                    uint4 w3_c = l3_ld_v4_nc256(w3_d + (size_t)p0 * 512ull);
                    unsigned int s3_c = l3_ld_u32_ca(w3_s + (size_t)p0 * 32ull);
                    for (unsigned int kp = p0; kp < p1; ++kp) {
                        uint4 w1_n, w3_n;
                        unsigned int s1_n = 0u, s3_n = 0u;
                        if (kp + 1u < p1) {
                            w1_n = l3_ld_v4_nc256(w1_d + (size_t)(kp + 1u) * 512ull);
                            s1_n = l3_ld_u32_ca(w1_s + (size_t)(kp + 1u) * 32ull);
                            w3_n = l3_ld_v4_nc256(w3_d + (size_t)(kp + 1u) * 512ull);
                            s3_n = l3_ld_u32_ca(w3_s + (size_t)(kp + 1u) * 32ull);
                        }
                        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                        const unsigned int k_off = kp << 6;
                        if (r0_tok != 0xFFu) {
                            const unsigned char* p0_a = act_q + (size_t)r0_tok * K + k_off;
                            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 4u * t));
                            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 16u + 4u * t));
                            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 32u + 4u * t));
                            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p0_a + 48u + 4u * t));
                        }
                        if (r1_tok != 0xFFu) {
                            const unsigned char* p1_a = act_q + (size_t)r1_tok * K + k_off;
                            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 4u * t));
                            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 16u + 4u * t));
                            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 32u + 4u * t));
                            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p1_a + 48u + 4u * t));
                        }
                        const unsigned int sfa = (sf_tok != 0xFFu)
                            ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                                  act_sf + (size_t)sf_tok * sb_k + 2u * kp)))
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
            }
            const unsigned int c0 = ng * 16u + 2u * t;
            const unsigned int c1_col = ng * 16u + 8u + 2u * t;
            if (g < cnt) {
                sm_g[kw][g][c0] = acc_g0[0];           sm_g[kw][g][c0 + 1u] = acc_g0[1];
                sm_g[kw][g][c1_col] = acc_g1[0];       sm_g[kw][g][c1_col + 1u] = acc_g1[1];
                sm_u[kw][g][c0] = acc_u0[0];           sm_u[kw][g][c0 + 1u] = acc_u0[1];
                sm_u[kw][g][c1_col] = acc_u1[0];       sm_u[kw][g][c1_col + 1u] = acc_u1[1];
            }
            if (g + 8u < cnt) {
                sm_g[kw][g + 8u][c0] = acc_g0[2];      sm_g[kw][g + 8u][c0 + 1u] = acc_g0[3];
                sm_g[kw][g + 8u][c1_col] = acc_g1[2];  sm_g[kw][g + 8u][c1_col + 1u] = acc_g1[3];
                sm_u[kw][g + 8u][c0] = acc_u0[2];      sm_u[kw][g + 8u][c0 + 1u] = acc_u0[3];
                sm_u[kw][g + 8u][c1_col] = acc_u1[2];  sm_u[kw][g + 8u][c1_col + 1u] = acc_u1[3];
            }
        }
    } else {
        for (unsigned int ng = 0u; ng < 2u; ++ng) {
            float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
            if (p0 < p1) {
                uint4 wg0 = l3_ld_v4(w1_0 + (size_t)p0 * 512ull);
                unsigned int sg0 = l3_ld_u16(s1_0 + (size_t)p0 * 16ull);
                uint4 wg1 = l3_ld_v4(w1_1 + (size_t)p0 * 512ull);
                unsigned int sg1 = l3_ld_u16(s1_1 + (size_t)p0 * 16ull);
                uint4 wu0 = l3_ld_v4(w3_0 + (size_t)p0 * 512ull);
                unsigned int su0 = l3_ld_u16(s3_0 + (size_t)p0 * 16ull);
                uint4 wu1 = l3_ld_v4(w3_1 + (size_t)p0 * 512ull);
                unsigned int su1 = l3_ld_u16(s3_1 + (size_t)p0 * 16ull);
                for (unsigned int kp = p0; kp < p1; ++kp) {
                    uint4 wg0_n, wg1_n, wu0_n, wu1_n;
                    unsigned int sg0_n = 0u, sg1_n = 0u, su0_n = 0u, su1_n = 0u;
                    if (kp + 1u < p1) {
                        wg0_n = l3_ld_v4(w1_0 + (size_t)(kp + 1u) * 512ull);
                        sg0_n = l3_ld_u16(s1_0 + (size_t)(kp + 1u) * 16ull);
                        wg1_n = l3_ld_v4(w1_1 + (size_t)(kp + 1u) * 512ull);
                        sg1_n = l3_ld_u16(s1_1 + (size_t)(kp + 1u) * 16ull);
                        wu0_n = l3_ld_v4(w3_0 + (size_t)(kp + 1u) * 512ull);
                        su0_n = l3_ld_u16(s3_0 + (size_t)(kp + 1u) * 16ull);
                        wu1_n = l3_ld_v4(w3_1 + (size_t)(kp + 1u) * 512ull);
                        su1_n = l3_ld_u16(s3_1 + (size_t)(kp + 1u) * 16ull);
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
            const unsigned int c0 = ng * 16u + 2u * t;
            const unsigned int c1_col = ng * 16u + 8u + 2u * t;
            if (g < cnt) {
                sm_g[kw][g][c0] = acc_g0[0];           sm_g[kw][g][c0 + 1u] = acc_g0[1];
                sm_g[kw][g][c1_col] = acc_g1[0];       sm_g[kw][g][c1_col + 1u] = acc_g1[1];
                sm_u[kw][g][c0] = acc_u0[0];           sm_u[kw][g][c0 + 1u] = acc_u0[1];
                sm_u[kw][g][c1_col] = acc_u1[0];       sm_u[kw][g][c1_col + 1u] = acc_u1[1];
            }
            if (g + 8u < cnt) {
                sm_g[kw][g + 8u][c0] = acc_g0[2];      sm_g[kw][g + 8u][c0 + 1u] = acc_g0[3];
                sm_g[kw][g + 8u][c1_col] = acc_g1[2];  sm_g[kw][g + 8u][c1_col + 1u] = acc_g1[3];
                sm_u[kw][g + 8u][c0] = acc_u0[2];      sm_u[kw][g + 8u][c0 + 1u] = acc_u0[3];
                sm_u[kw][g + 8u][c1_col] = acc_u1[2];  sm_u[kw][g + 8u][c1_col + 1u] = acc_u1[3];
            }
        }
    }
    __syncthreads();

    // Fused SwiGLU + clamp + weight + MXFP8 E4M3/E8M0 quantization:
    // 1 warp per local token (32 lanes = all 32 rows of this scale block!).
    const unsigned int sb_inter = inter_part >> 5;
    for (unsigned int r = kw; r < cnt; r += 4u) {
        const float gs = ((sm_g[0][r][lane] + sm_g[1][r][lane]) + sm_g[2][r][lane]) + sm_g[3][r][lane];
        const float us = ((sm_u[0][r][lane] + sm_u[1][r][lane]) + sm_u[2][r][lane]) + sm_u[3][r][lane];
        const float v = dsv41_swiglu_one(dsv41_bf16(gs), dsv41_bf16(us), tok_wt[r], limit);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_code = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_code);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            v * inv_s, __NV_SATFINITE, __NV_E4M3);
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

// K-split=3 shared expert w1/w3 + SwiGLU + MXFP8 quantization (`1 <= M <= 16`).
// Launches 18 * 3 = 54 CTAs across all 48 GB10 SMs (vs 18 CTAs in `moe_up_mx`),
// writing deterministic partial sums into `partials` (`18 * 3 * 2 * 16 * 32 * 4
// = 216 KiB`, fits inside 2 MiB `ks_partials`) with self-resetting `counters[0..18]`.
// Grid: (inter_part / 32, 3, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_moe_shared_up_ks3(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ sw1_l1,
    const unsigned char* __restrict__ ss1_l1,
    const unsigned char* __restrict__ sw3_l1,
    const unsigned char* __restrict__ ss3_l1,
    float* __restrict__ partials,
    unsigned int* __restrict__ counters,
    unsigned char* __restrict__ shared_q,
    unsigned char* __restrict__ shared_sf,
    unsigned int M,
    unsigned int inter_part,
    unsigned int K,
    float limit) {
    atlas_pdl_enter_serial();
    const unsigned int blk = blockIdx.x, ks = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int kw = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int k0 = (n_kp * ks) / 3u, k1 = (n_kp * (ks + 1u)) / 3u;
    const unsigned int p0 = k0 + ((k1 - k0) * kw) / 4u;
    const unsigned int p1 = k0 + ((k1 - k0) * (kw + 1u)) / 4u;

    __shared__ float sm_g[4][16][32];
    __shared__ float sm_u[4][16][32];
    __shared__ int is_last;

    for (unsigned int ng = 0u; ng < 2u; ++ng) {
        float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const size_t n8_0 = (size_t)blk * 4ull + ng * 2ull;
        const size_t n8_1 = n8_0 + 1ull;
        const unsigned char* w1_0 = sw1_l1 + n8_0 * n_kp * 512ull + lane * 16u;
        const unsigned char* s1_0 = ss1_l1 + n8_0 * n_kp * 16ull + g * 2u;
        const unsigned char* w1_1 = sw1_l1 + n8_1 * n_kp * 512ull + lane * 16u;
        const unsigned char* s1_1 = ss1_l1 + n8_1 * n_kp * 16ull + g * 2u;
        const unsigned char* w3_0 = sw3_l1 + n8_0 * n_kp * 512ull + lane * 16u;
        const unsigned char* s3_0 = ss3_l1 + n8_0 * n_kp * 16ull + g * 2u;
        const unsigned char* w3_1 = sw3_l1 + n8_1 * n_kp * 512ull + lane * 16u;
        const unsigned char* s3_1 = ss3_l1 + n8_1 * n_kp * 16ull + g * 2u;
        if (p0 < p1) {
            uint4 wg0 = l3_ld_v4(w1_0 + (size_t)p0 * 512ull);
            unsigned int sg0 = l3_ld_u16(s1_0 + (size_t)p0 * 16ull);
            uint4 wg1 = l3_ld_v4(w1_1 + (size_t)p0 * 512ull);
            unsigned int sg1 = l3_ld_u16(s1_1 + (size_t)p0 * 16ull);
            uint4 wu0 = l3_ld_v4(w3_0 + (size_t)p0 * 512ull);
            unsigned int su0 = l3_ld_u16(s3_0 + (size_t)p0 * 16ull);
            uint4 wu1 = l3_ld_v4(w3_1 + (size_t)p0 * 512ull);
            unsigned int su1 = l3_ld_u16(s3_1 + (size_t)p0 * 16ull);
            for (unsigned int kp = p0; kp < p1; ++kp) {
                uint4 wg0_n, wg1_n, wu0_n, wu1_n;
                unsigned int sg0_n = 0u, sg1_n = 0u, su0_n = 0u, su1_n = 0u;
                if (kp + 1u < p1) {
                    wg0_n = l3_ld_v4(w1_0 + (size_t)(kp + 1u) * 512ull);
                    sg0_n = l3_ld_u16(s1_0 + (size_t)(kp + 1u) * 16ull);
                    wg1_n = l3_ld_v4(w1_1 + (size_t)(kp + 1u) * 512ull);
                    sg1_n = l3_ld_u16(s1_1 + (size_t)(kp + 1u) * 16ull);
                    wu0_n = l3_ld_v4(w3_0 + (size_t)(kp + 1u) * 512ull);
                    su0_n = l3_ld_u16(s3_0 + (size_t)(kp + 1u) * 16ull);
                    wu1_n = l3_ld_v4(w3_1 + (size_t)(kp + 1u) * 512ull);
                    su1_n = l3_ld_u16(s3_1 + (size_t)(kp + 1u) * 16ull);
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
        const unsigned int c0 = ng * 16u + 2u * t;
        const unsigned int c1_col = ng * 16u + 8u + 2u * t;
        if (g < M) {
            sm_g[kw][g][c0] = acc_g0[0];           sm_g[kw][g][c0 + 1u] = acc_g0[1];
            sm_g[kw][g][c1_col] = acc_g1[0];       sm_g[kw][g][c1_col + 1u] = acc_g1[1];
            sm_u[kw][g][c0] = acc_u0[0];           sm_u[kw][g][c0 + 1u] = acc_u0[1];
            sm_u[kw][g][c1_col] = acc_u1[0];       sm_u[kw][g][c1_col + 1u] = acc_u1[1];
        }
        if (g + 8u < M) {
            sm_g[kw][g + 8u][c0] = acc_g0[2];      sm_g[kw][g + 8u][c0 + 1u] = acc_g0[3];
            sm_g[kw][g + 8u][c1_col] = acc_g1[2];  sm_g[kw][g + 8u][c1_col + 1u] = acc_g1[3];
            sm_u[kw][g + 8u][c0] = acc_u0[2];      sm_u[kw][g + 8u][c0 + 1u] = acc_u0[3];
            sm_u[kw][g + 8u][c1_col] = acc_u1[2];  sm_u[kw][g + 8u][c1_col + 1u] = acc_u1[3];
        }
    }
    __syncthreads();

    float* p_blk = partials + (size_t)blk * 3u * 2u * 16u * 32u;
    for (unsigned int r = kw; r < M; r += 4u) {
        const float gs =
            (sm_g[0][r][lane] + sm_g[1][r][lane]) + (sm_g[2][r][lane] + sm_g[3][r][lane]);
        const float us =
            (sm_u[0][r][lane] + sm_u[1][r][lane]) + (sm_u[2][r][lane] + sm_u[3][r][lane]);
        p_blk[(ks * 2u + 0u) * 512u + r * 32u + lane] = gs;
        p_blk[(ks * 2u + 1u) * 512u + r * 32u + lane] = us;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned int old = atomicAdd(&counters[blk], 1u);
        is_last = (old == 2u);
        if (is_last) counters[blk] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    const unsigned int sb_inter = inter_part >> 5;
    for (unsigned int r = kw; r < M; r += 4u) {
        const float gs = (p_blk[0u * 512u + r * 32u + lane] + p_blk[2u * 512u + r * 32u + lane]) +
                         p_blk[4u * 512u + r * 32u + lane];
        const float us = (p_blk[1u * 512u + r * 32u + lane] + p_blk[3u * 512u + r * 32u + lane]) +
                         p_blk[5u * 512u + r * 32u + lane];
        const float v = dsv41_swiglu_one(dsv41_bf16(gs), dsv41_bf16(us), 1.0f, limit);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_code = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_code);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            v * inv_s, __NV_SATFINITE, __NV_E4M3);
        shared_q[(size_t)r * inter_part + blk * 32u + lane] = code;
        if (lane == 0u) shared_sf[(size_t)r * sb_inter + blk] = sf_code;
    }
}

// Fused routed (L3 FP4) + shared (L1 FP8) down-projection with exact ascending
// expert FP32 accumulation directly into BF16 SublayerParts ([4, M, N/4]) or
// FP32 ([M, N], when out_f32 != 0). Eliminates slot_out + slots_sum completely!
// Grid: (N / 16, 1, 1) = 320 CTAs (smooth SM load balance across 48 SMs, 3 KB
// smem), Block: 96 (3 warps = 1 N16 x 3 K-split: exact 3x unroll for n_kp=9).
extern "C" __global__ void __launch_bounds__(96) dsv41_moe_down_mx(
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
    unsigned int out_f32,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x;
    const unsigned int kw = tid >> 5, lane = tid & 31u;  // 0..2: 3-way K-split
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = inter_part >> 6;
    const unsigned int sb_k = inter_part >> 5;
    const size_t n16 = (size_t)blockIdx.x;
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
        uint4 w1 = l3_ld_v4(wd0 + (size_t)(kw + 3u) * 512ull);
        uint4 w2 = l3_ld_v4(wd0 + (size_t)(kw + 6u) * 512ull);
        unsigned int sb0 = 0u, sb1 = 0u, sb2 = 0u;
        l3_sc_load_down3(
            scale_code, scale_exc, code_mat_stride, slab_data, e0, tile_off, kw, g, lane, ws0, sb0,
            sb1, sb2);
        for (unsigned int ai = 0u; ai < n_active; ++ai) {
            uint4 nw0, nw1, nw2;
            unsigned int nsb0 = 0u, nsb1 = 0u, nsb2 = 0u;
            if (ai + 1u < n_active) {
                const unsigned int en = u->experts[ai + 1u];
                const unsigned char* w2pn = slab + (size_t)en * slab_stride + w2_off;
                const unsigned char* wdn = w2pn + tile_off * 512ull + lane * 16u;
                const unsigned char* wsn = w2pn + slab_data + tile_off * 32ull + g * 4u;
                nw0 = l3_ld_v4(wdn + (size_t)kw * 512ull);
                nw1 = l3_ld_v4(wdn + (size_t)(kw + 3u) * 512ull);
                nw2 = l3_ld_v4(wdn + (size_t)(kw + 6u) * 512ull);
                l3_sc_load_down3(
                    scale_code, scale_exc, code_mat_stride, slab_data, en, tile_off, kw, g, lane,
                    wsn, nsb0, nsb1, nsb2);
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
        const unsigned char* c2 =
            scale_code ? (scale_code + (size_t)(e * 3u + 2u) * code_mat_stride) : nullptr;
        const unsigned int b2 = c2 ? __ldg(reinterpret_cast<const unsigned int*>(c2)) : 0u;
        const unsigned int f_off_d = c2 ? l3_sc_flags_off(slab_data) : 0u;
        auto load_s = [&](unsigned int k_idx) -> unsigned int {
            if (!c2) return l3_ld_u32(ws + (size_t)k_idx * 32ull);
            const size_t mt = tile_off + k_idx;
            const unsigned int cw = l3_ld_u32(reinterpret_cast<const unsigned int*>(c2 + 16u) + mt);
            const unsigned int rw =
                (l3_ld_u32(reinterpret_cast<const unsigned int*>(c2 + f_off_d) + (mt >> 5)) >>
                 (mt & 31u)) &
                1u;
            return l3_sc_resolve_u32(scale_exc, ws + (size_t)k_idx * 32ull, cw, rw, b2, g);
        };
        const size_t base_slot = (size_t)ai * 16ull;
        if (kw < n_kp) {
            uint4 w_c = l3_ld_v4(wd + (size_t)kw * 512ull);
            unsigned int s_c = load_s(kw);
            for (unsigned int kp = kw; kp < n_kp; kp += 3u) {
                uint4 w_n;
                unsigned int s_n = 0u;
                if (kp + 3u < n_kp) {
                    w_n = l3_ld_v4(wd + (size_t)(kp + 3u) * 512ull);
                    s_n = load_s(kp + 3u);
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
    __shared__ float sm[3][16][16];
    const unsigned int c0 = 2u * t;
    const unsigned int c1 = 8u + 2u * t;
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
    const unsigned int col_base = blockIdx.x * 16u;
    for (unsigned int idx = tid; idx < M * 16u; idx += 96u) {
        const unsigned int r = idx >> 4, c = idx & 15u;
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

// NK-warp (1 kp/warp: NK=9 for TP=4 inter_part=576, NK=12 for TP=3 inter_part=768)
// 2xN16 MoE down projection (32 output cols/CTA -> grid = N/32 = 160, halving
// activation/union loads, .ca.L2::256B + 1-deep prefetch, bit-exact deterministic).
template <unsigned int NK>
static __device__ __forceinline__ void dsv41_moe_down_w_impl(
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
    unsigned int out_f32,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    const bool do_pdl_overlap = (out_f32 & 2u) != 0u;
    const bool write_f32 = (out_f32 & 1u) != 0u;
    if (!do_pdl_overlap) {
        atlas_pdl_enter_serial();
    }
    constexpr unsigned int BLOCK_THREADS = NK * 32u;
    const unsigned int tid = threadIdx.x;
    const unsigned int kp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = inter_part >> 6;
    const unsigned int sb_k = inter_part >> 5;
    const size_t n16 = (size_t)blockIdx.x;
    const size_t t0 = n16 * n_kp + kp;
    const size_t w2_off = 2ull * (slab_data + slab_scales);
    const unsigned int f_off = l3_sc_flags_off(slab_data);
    const bool hi_m = M > 8u;
    const unsigned int n_active = u->num_active;
    const unsigned int k_off = kp << 6;
    const unsigned int c0 = 2u * t, c1 = 8u + 2u * t;

    __shared__ float sm[NK][16][16];
    __shared__ unsigned int s_exp[128];
    __shared__ unsigned char s_slot[128][16];
    if (tid < n_active) s_exp[tid] = u->experts[tid];
    for (unsigned int i = tid; i < n_active * 16u; i += BLOCK_THREADS)
        s_slot[i >> 4][i & 15u] = u->tok_slot[i >> 4][i & 15u];
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // When `skip_shared` (`do_pdl_overlap`): `shared_q`, `shared_sf`, and `u`
    // were finalized BEFORE `dsv41_moe_up_mx` started! Execute the entire shared
    // expert W2 GEMM directly into `acc0..acc1` BEFORE `griddepcontrol.wait` to
    // overlap directly with `moe_up_mx`'s tail wave across all 40 layers.
    if (do_pdl_overlap) {
        const size_t n8_0 = n16 * 2ull;
        const uint4 w0 = l3_ld_v4_ca(sw2_l1 + ((n8_0 + 0ull) * n_kp + kp) * 512ull + lane * 16u);
        const uint4 w1 = l3_ld_v4_ca(sw2_l1 + ((n8_0 + 1ull) * n_kp + kp) * 512ull + lane * 16u);
        const unsigned int s0 = l3_ld_u16_ca(ss2_l1 + ((n8_0 + 0ull) * n_kp + kp) * 16ull + g * 2u);
        const unsigned int s1 = l3_ld_u16_ca(ss2_l1 + ((n8_0 + 1ull) * n_kp + kp) * 16ull + g * 2u);
        unsigned int a0[4], a1[4], sfa;
        l3_load_act_64(shared_q, shared_sf, M, inter_part, kp, g, t, lane, a0, a1, sfa);
        l3_mma_fp8(acc0, a0, w0.x, w0.y, sfa, 0, s0, 0);
        l3_mma_fp8(acc0, a1, w0.z, w0.w, sfa, 1, s0, 1);
        l3_mma_fp8(acc1, a0, w1.x, w1.y, sfa, 0, s1, 0);
        l3_mma_fp8(acc1, a1, w1.z, w1.w, sfa, 1, s1, 1);
        // Now wait for `dsv41_moe_up_mx` to finish writing `inner_q`/`inner_sf`.
        atlas_pdl_enter_serial();
    }

    if (n_active > 0u) {
        if (scale_code != nullptr) {
            for (unsigned int base_ai = 0u; base_ai < n_active; base_ai += 32u) {
                const unsigned int chunk =
                    (n_active - base_ai < 32u) ? (n_active - base_ai) : 32u;
                unsigned int my_b2 = 0u, my_cw0 = 0u, my_rw0 = 0u;
                if (lane < chunk) {
                    const unsigned int e = s_exp[base_ai + lane];
                    const unsigned char* c2 =
                        scale_code + (size_t)(e * 3u + 2u) * code_mat_stride;
                    my_b2 = __ldg(reinterpret_cast<const unsigned int*>(c2));
                    my_cw0 = l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c2 + 16u) + t0);
                    my_rw0 = (l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c2 + f_off) +
                                           (t0 >> 5)) >>
                              (t0 & 31u)) &
                             1u;
                }
                auto ld1 = [&](unsigned int idx) -> uint4 {
                    const unsigned char* w2p =
                        slab + (size_t)s_exp[base_ai + idx] * slab_stride + w2_off;
                    return l3_ld_v4_nc256(w2p + t0 * 512ull + lane * 16u);
                };
                auto sc_for = [&](unsigned int idx) -> unsigned int {
                    const unsigned int b2 = __shfl_sync(0xffffffffu, my_b2, idx);
                    const unsigned int cw0 = __shfl_sync(0xffffffffu, my_cw0, idx);
                    const unsigned int rw0 = __shfl_sync(0xffffffffu, my_rw0, idx);
                    if (!rw0) return ((cw0 >> g) & 0x01010101u) + b2;
                    if (scale_exc) return l3_ld_u32_ca(scale_exc + (size_t)cw0 * 32ull + g * 4u);
                    const unsigned char* w2s =
                        slab + (size_t)s_exp[base_ai + idx] * slab_stride + w2_off + slab_data;
                    return l3_ld_u32_ca(w2s + t0 * 32ull + g * 4u);
                };
                uint4 w0c = ld1(0u);
                unsigned int sc0 = sc_for(0u);
                for (unsigned int j = 0u; j < chunk; ++j) {
                    uint4 w0n;
                    unsigned int sn0 = 0u;
                    if (j + 1u < chunk) {
                        w0n = ld1(j + 1u);
                        sn0 = sc_for(j + 1u);
                    }
                    const unsigned int ai = base_ai + j;
                    const unsigned char s0_loc = (g < M) ? s_slot[ai][g] : 0xFFu;
                    const unsigned char s1_loc =
                        (hi_m && g + 8u < M) ? s_slot[ai][g + 8u] : 0xFFu;
                    const unsigned int sf_r = hi_m ? (g + 8u * (lane & 1u)) : g;
                    const unsigned char sf_loc = (sf_r < M) ? s_slot[ai][sf_r] : 0xFFu;
                    const size_t base_slot = (size_t)ai * 16ull;
                    unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                    if (s0_loc != 0xFFu) {
                        const unsigned char* p0 =
                            inner_q + (base_slot + s0_loc) * inter_part + k_off;
                        a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 4u * t));
                        a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 16u + 4u * t));
                        a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 32u + 4u * t));
                        a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 48u + 4u * t));
                    }
                    if (s1_loc != 0xFFu) {
                        const unsigned char* p1 =
                            inner_q + (base_slot + s1_loc) * inter_part + k_off;
                        a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 4u * t));
                        a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 16u + 4u * t));
                        a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 32u + 4u * t));
                        a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 48u + 4u * t));
                    }
                    const unsigned int sfa = (sf_loc != 0xFFu)
                        ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                              inner_sf + (base_slot + sf_loc) * sb_k + 2u * kp)))
                        : 0u;
                    l3_mma_fp4(acc0, a0, (w0c.x & 0x0F0F0F0Fu) << 2, (w0c.x & 0xF0F0F0F0u) >> 2, sfa, 0, sc0, 0);
                    l3_mma_fp4(acc1, a0, (w0c.y & 0x0F0F0F0Fu) << 2, (w0c.y & 0xF0F0F0F0u) >> 2, sfa, 0, sc0, 1);
                    l3_mma_fp4(acc0, a1, (w0c.z & 0x0F0F0F0Fu) << 2, (w0c.z & 0xF0F0F0F0u) >> 2, sfa, 1, sc0, 2);
                    l3_mma_fp4(acc1, a1, (w0c.w & 0x0F0F0F0Fu) << 2, (w0c.w & 0xF0F0F0F0u) >> 2, sfa, 1, sc0, 3);
                    w0c = w0n;
                    sc0 = sn0;
                }
            }
        } else {
            auto ld1 = [&](unsigned int ai, uint4& w0, unsigned int& s0) {
                const unsigned char* w2p = slab + (size_t)s_exp[ai] * slab_stride + w2_off;
                w0 = l3_ld_v4_nc256(w2p + t0 * 512ull + lane * 16u);
                s0 = l3_ld_u32_ca(w2p + slab_data + t0 * 32ull + g * 4u);
            };
            uint4 w0c;
            unsigned int sc0;
            ld1(0u, w0c, sc0);
            for (unsigned int ai = 0u; ai < n_active; ++ai) {
                uint4 w0n;
                unsigned int sn0 = 0u;
                if (ai + 1u < n_active) ld1(ai + 1u, w0n, sn0);
                const unsigned char s0_loc = (g < M) ? s_slot[ai][g] : 0xFFu;
                const unsigned char s1_loc =
                    (hi_m && g + 8u < M) ? s_slot[ai][g + 8u] : 0xFFu;
                const unsigned int sf_r = hi_m ? (g + 8u * (lane & 1u)) : g;
                const unsigned char sf_loc = (sf_r < M) ? s_slot[ai][sf_r] : 0xFFu;
                const size_t base_slot = (size_t)ai * 16ull;
                unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                if (s0_loc != 0xFFu) {
                    const unsigned char* p0 = inner_q + (base_slot + s0_loc) * inter_part + k_off;
                    a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 4u * t));
                    a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 16u + 4u * t));
                    a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 32u + 4u * t));
                    a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p0 + 48u + 4u * t));
                }
                if (s1_loc != 0xFFu) {
                    const unsigned char* p1 = inner_q + (base_slot + s1_loc) * inter_part + k_off;
                    a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 4u * t));
                    a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 16u + 4u * t));
                    a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 32u + 4u * t));
                    a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p1 + 48u + 4u * t));
                }
                const unsigned int sfa = (sf_loc != 0xFFu)
                    ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                          inner_sf + (base_slot + sf_loc) * sb_k + 2u * kp)))
                    : 0u;
                l3_mma_fp4(acc0, a0, (w0c.x & 0x0F0F0F0Fu) << 2, (w0c.x & 0xF0F0F0F0u) >> 2, sfa, 0, sc0, 0);
                l3_mma_fp4(acc1, a0, (w0c.y & 0x0F0F0F0Fu) << 2, (w0c.y & 0xF0F0F0F0u) >> 2, sfa, 0, sc0, 1);
                l3_mma_fp4(acc0, a1, (w0c.z & 0x0F0F0F0Fu) << 2, (w0c.z & 0xF0F0F0F0u) >> 2, sfa, 1, sc0, 2);
                l3_mma_fp4(acc1, a1, (w0c.w & 0x0F0F0F0Fu) << 2, (w0c.w & 0xF0F0F0F0u) >> 2, sfa, 1, sc0, 3);
                w0c = w0n; sc0 = sn0;
            }
        }
    }

    if (!do_pdl_overlap) {
        const size_t n8_0 = n16 * 2ull;
        const uint4 w0 = l3_ld_v4_ca(sw2_l1 + ((n8_0 + 0ull) * n_kp + kp) * 512ull + lane * 16u);
        const uint4 w1 = l3_ld_v4_ca(sw2_l1 + ((n8_0 + 1ull) * n_kp + kp) * 512ull + lane * 16u);
        const unsigned int s0 = l3_ld_u16_ca(ss2_l1 + ((n8_0 + 0ull) * n_kp + kp) * 16ull + g * 2u);
        const unsigned int s1 = l3_ld_u16_ca(ss2_l1 + ((n8_0 + 1ull) * n_kp + kp) * 16ull + g * 2u);
        unsigned int a0[4], a1[4], sfa;
        l3_load_act_64(shared_q, shared_sf, M, inter_part, kp, g, t, lane, a0, a1, sfa);
        l3_mma_fp8(acc0, a0, w0.x, w0.y, sfa, 0, s0, 0);
        l3_mma_fp8(acc0, a1, w0.z, w0.w, sfa, 1, s0, 1);
        l3_mma_fp8(acc1, a0, w1.x, w1.y, sfa, 0, s1, 0);
        l3_mma_fp8(acc1, a1, w1.z, w1.w, sfa, 1, s1, 1);
    }
    if (g < M) {
        sm[kp][g][c0] = acc0[0];      sm[kp][g][c0 + 1u] = acc0[1];
        sm[kp][g][c1] = acc1[0];      sm[kp][g][c1 + 1u] = acc1[1];
    }
    if (hi_m && g + 8u < M) {
        sm[kp][g + 8u][c0] = acc0[2]; sm[kp][g + 8u][c0 + 1u] = acc0[3];
        sm[kp][g + 8u][c1] = acc1[2]; sm[kp][g + 8u][c1 + 1u] = acc1[3];
    }
    __syncthreads();

    const unsigned int part_n = N >> 2;
    const unsigned int col_base = (unsigned int)(n16 << 4);
    for (unsigned int idx = tid; idx < M * 16u; idx += BLOCK_THREADS) {
        const unsigned int r = idx >> 4, c = idx & 15u;
        float sum;
        if constexpr (NK == 9u) {
            sum = ((sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c])) +
                  (((sm[4][r][c] + sm[5][r][c]) + (sm[6][r][c] + sm[7][r][c])) + sm[8][r][c]);
        } else {
            const float s0 = ((sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]));
            const float s1 = ((sm[4][r][c] + sm[5][r][c]) + (sm[6][r][c] + sm[7][r][c]));
            const float s2 = ((sm[8][r][c] + sm[9][r][c]) + (sm[10][r][c] + sm[11][r][c]));
            sum = (s0 + s1) + s2;
        }
        const unsigned int col = col_base + c;
        if (write_f32) {
            reinterpret_cast<float*>(out)[(size_t)r * N + col] = sum;
        } else {
            const unsigned int p = col / part_n, pcol = col % part_n;
            reinterpret_cast<__nv_bfloat16*>(out)[((size_t)p * M + r) * part_n + pcol] =
                __float2bfloat16(sum);
        }
    }
}

extern "C" __global__ void __launch_bounds__(288, 3) dsv41_moe_down_w9_mx(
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
    unsigned int out_f32,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    dsv41_moe_down_w_impl<9u>(
        inner_q, inner_sf, shared_q, shared_sf, slab, u, sw2_l1, ss2_l1, out, M, N, inter_part,
        slab_stride, slab_data, slab_scales, out_f32, scale_code, code_mat_stride, scale_exc);
}

extern "C" __global__ void __launch_bounds__(384, 3) dsv41_moe_down_w12_mx(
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
    unsigned int out_f32,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    dsv41_moe_down_w_impl<12u>(
        inner_q, inner_sf, shared_q, shared_sf, slab, u, sw2_l1, ss2_l1, out, M, N, inter_part,
        slab_stride, slab_data, slab_scales, out_f32, scale_code, code_mat_stride, scale_exc);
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
template <bool ACC_F32>
static __device__ __forceinline__ void dsv41_mxg_l3_body(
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
    unsigned int act_rows,
    const int* __restrict__ out_rows,
    float* __restrict__ acc_f32,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int sc_mat0,
    unsigned int sc_mat1,
    unsigned int sc_tile_base,
    unsigned int slab_data) {
    extern __shared__ __align__(16) unsigned char sm[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm);
    // In ACC_F32 mode, swap blockIdx.x (tiles) and blockIdx.y (col blocks) so
    // ALL 384 experts finish one 128-col slice (12-16 MB < 24 MB L2) together!
    const MxgL3Tile tile = tiles[ACC_F32 ? blockIdx.x : blockIdx.y];
    const unsigned int i = threadIdx.x, warp = i >> 5, lane = i & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int half = warp & 1u, group = warp >> 1;
    const unsigned int n_kp = K >> 6, sb_k = K >> 5;
    const unsigned char* expert = slab + (size_t)tile.expert * stride;
    const unsigned int block_row = (ACC_F32 ? blockIdx.y : blockIdx.x) * row_step;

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
    const unsigned int sc_f_off = scale_code ? l3_sc_flags_off(slab_data) : 0u;
    const unsigned char* sc_c_mat = scale_code
        ? (scale_code +
           (size_t)(tile.expert * 3u + ((s_tid >> 2) ? sc_mat1 : sc_mat0)) * code_mat_stride)
        : nullptr;
    const size_t sc_tile_row =
        (size_t)sc_tile_base + (size_t)(((s_tid >> 2) ? n16_1 : n16_0) + (s_tid & 3u)) * n_kp;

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
            const unsigned int sm_dst =
                MXGL3_WSF_AT + st * MXGL3_WSF_STAGE + sub * MXGL3_WSF_STEP + s_sm_off;
            if (sc_c_mat != nullptr) {
                *reinterpret_cast<uint4*>(sm + sm_dst) = l3_sc_decode_u4(
                    sc_c_mat, scale_exc, sc_f_off, sc_tile_row + kp, s_h16,
                    s_src_base + (size_t)kp * 32ull);
            } else {
                mxg_l3_cp16(sm_at + sm_dst, s_src_base + (size_t)kp * 32ull);
            }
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
            if (ACC_F32) {
                for (unsigned int r = row_off; r < tile.count; r += 16u) {
                    const size_t dst_row = (size_t)out_rows[tile.first + r];
                    const uint4 v =
                        *reinterpret_cast<const uint4*>(tile_sm + r * SM_STRIDE + col8 * 8u);
                    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                    const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                    const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                    float* dst = acc_f32 + dst_row * out_stride + block_row + col8 * 8u;
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 0), "f"(p0.x));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 1), "f"(p0.y));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 2), "f"(p1.x));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 3), "f"(p1.y));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 4), "f"(p2.x));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 5), "f"(p2.y));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 6), "f"(p3.x));
                    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 7), "f"(p3.y));
                }
            } else {
                for (unsigned int r = row_off; r < tile.count; r += 16u) {
                    *reinterpret_cast<uint4*>(
                        out0 + (size_t)(tile.first + r) * out_stride + block_row + col8 * 8u) =
                        *reinterpret_cast<const uint4*>(tile_sm + r * SM_STRIDE + col8 * 8u);
                }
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
    unsigned int act_rows,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int sc_mat0,
    unsigned int sc_mat1,
    unsigned int sc_tile_base,
    unsigned int slab_data) {
    dsv41_mxg_l3_body<false>(
        codes, sfa, a_rows, slab, tiles, out0, out1, stride, mat0, mat1, sc0, sc1, row_step,
        half_row, K, out_stride, run, run_stride, act_codes, act_sf, act_weights, act_limit,
        act_rows, nullptr, nullptr, scale_code, scale_exc, code_mat_stride, sc_mat0, sc_mat1,
        sc_tile_base, slab_data);
}

// Unpack TP-split wq_a+wkv gather buffer [parts, M, qa_part + kv_part] BF16 into
// q_low [M, q_rank] and key [M, kv_dim] using 16-byte uint4 copies (bounds-checked
// for TP=3 padded last rank: 432/432/416 -> 1280 and 176/176/160 -> 512).
// Grid: (ceil(parts * M * (qa_part + kv_part) / 8 / 256), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_unpack_qk_parts(
    const __nv_bfloat16* __restrict__ qk_parts,
    __nv_bfloat16* __restrict__ q_low,
    __nv_bfloat16* __restrict__ key,
    unsigned int M,
    unsigned int qa_part,
    unsigned int kv_part,
    unsigned int parts,
    unsigned int q_rank,
    unsigned int kv_dim) {
    atlas_pdl_enter_serial();
    const unsigned int qa8 = qa_part >> 3;
    const unsigned int kv8 = kv_part >> 3;
    const unsigned int part8 = qa8 + kv8;
    const unsigned int total8 = parts * M * part8;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total8) return;
    const unsigned int c8 = idx % part8;
    const unsigned int mr = idx / part8;
    const unsigned int r = mr % M;
    const unsigned int p = mr / M;
    const uint4 v = reinterpret_cast<const uint4*>(qk_parts)[idx];
    if (c8 < qa8) {
        const unsigned int q_tot8 = q_rank >> 3;
        const unsigned int dst_c8 = p * qa8 + c8;
        if (dst_c8 < q_tot8) {
            reinterpret_cast<uint4*>(q_low)[(size_t)r * q_tot8 + dst_c8] = v;
        }
    } else {
        const unsigned int kv_tot8 = kv_dim >> 3;
        const unsigned int dst_c8 = p * kv8 + (c8 - qa8);
        if (dst_c8 < kv_tot8) {
            reinterpret_cast<uint4*>(key)[(size_t)r * kv_tot8 + dst_c8] = v;
        }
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
// Grid: (N / 16, 1, 1), Block: 128 (4 warps contiguous-K, kU=4 double-buffered -> ~255 GB/s).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_fp4_gemv_mx(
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
    const unsigned int p0 = (n_kp * warp) >> 2;
    const unsigned int p1 = (n_kp * (warp + 1u)) >> 2;
    const unsigned char* w_base = w_l3 + (size_t)n16 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l3 + (size_t)n16 * n_kp * 32ull + g * 4u;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        uint4 wc = l3_ld_v4_ca(w_base + (size_t)p0 * 512ull);
        unsigned int sc = l3_ld_u32_ca(s_base + (size_t)p0 * 32ull);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 wn;
            unsigned int sn = 0u;
            if (kp + 1u < p1) {
                wn = l3_ld_v4_ca(w_base + (size_t)(kp + 1u) * 512ull);
                sn = l3_ld_u32_ca(s_base + (size_t)(kp + 1u) * 32ull);
            }
            unsigned int a0[4], a1[4], sfa;
            l3_load_act_64(act_q, act_sf, M, K, kp, g, t, lane, a0, a1, sfa);
            l3_mma_fp4(acc0, a0, (wc.x & 0x0F0F0F0Fu) << 2, (wc.x & 0xF0F0F0F0u) >> 2, sfa, 0, sc, 0);
            l3_mma_fp4(acc1, a0, (wc.y & 0x0F0F0F0Fu) << 2, (wc.y & 0xF0F0F0F0u) >> 2, sfa, 0, sc, 1);
            l3_mma_fp4(acc0, a1, (wc.z & 0x0F0F0F0Fu) << 2, (wc.z & 0xF0F0F0F0u) >> 2, sfa, 1, sc, 2);
            l3_mma_fp4(acc1, a1, (wc.w & 0x0F0F0F0Fu) << 2, (wc.w & 0xF0F0F0F0u) >> 2, sfa, 1, sc, 3);
            wc = wn;
            sc = sn;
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

// Wide L3 FP4 GEMM for 1 <= M <= 80 outputting FP32 [M, out_stride]: reads the
// 84 MB MXFP4 head ONCE across up to 5 row-tiles of 16 rows (B = 4..16 batched
// DSpark propose) while reusing the same 4 KB shared reduction tile.
// Grid: (N / 16, 1, 1), Block: 128 (4 warps K-split). N % 16 == 0, K % 64 == 0.
extern "C" __global__ void __launch_bounds__(128) dsv41_fp4_gemm_mx_wide(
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
    if (n16 >= (N >> 4) || M == 0u || M > 80u) return;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int n_mt = (M + 15u) >> 4;
    const unsigned int p0 = (n_kp * warp) >> 2;
    const unsigned int p1 = (n_kp * (warp + 1u)) >> 2;
    const unsigned char* w_base = w_l3 + (size_t)n16 * n_kp * 512ull + lane * 16u;
    const unsigned char* s_base = s_l3 + (size_t)n16 * n_kp * 32ull + g * 4u;
    float acc0[5][4];
    float acc1[5][4];
    #pragma unroll
    for (int mt = 0; mt < 5; ++mt) {
        acc0[mt][0] = acc0[mt][1] = acc0[mt][2] = acc0[mt][3] = 0.0f;
        acc1[mt][0] = acc1[mt][1] = acc1[mt][2] = acc1[mt][3] = 0.0f;
    }
    if (p0 < p1) {
        uint4 w_c = l3_ld_v4_ca(w_base + (size_t)p0 * 512ull);
        unsigned int s_c = l3_ld_u32_ca(s_base + (size_t)p0 * 32ull);
        for (unsigned int kp = p0; kp < p1; ++kp) {
            uint4 w_n;
            unsigned int s_n = 0u;
            if (kp + 1u < p1) {
                w_n = l3_ld_v4_ca(w_base + (size_t)(kp + 1u) * 512ull);
                s_n = l3_ld_u32_ca(s_base + (size_t)(kp + 1u) * 32ull);
            }
            const unsigned int w0l = (w_c.x & 0x0F0F0F0Fu) << 2, w0h = (w_c.x & 0xF0F0F0F0u) >> 2;
            const unsigned int w1l = (w_c.y & 0x0F0F0F0Fu) << 2, w1h = (w_c.y & 0xF0F0F0F0u) >> 2;
            const unsigned int w2l = (w_c.z & 0x0F0F0F0Fu) << 2, w2h = (w_c.z & 0xF0F0F0F0u) >> 2;
            const unsigned int w3l = (w_c.w & 0x0F0F0F0Fu) << 2, w3h = (w_c.w & 0xF0F0F0F0u) >> 2;
            #pragma unroll
            for (unsigned int mt = 0u; mt < 5u; ++mt) {
                if (mt >= n_mt) break;
                const unsigned int r0 = mt << 4;
                const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
                unsigned int a0[4], a1[4], sfa;
                l3_load_act_64(
                    act_q + (size_t)r0 * K,
                    act_sf + (size_t)r0 * (K >> 5),
                    sub, K, kp, g, t, lane, a0, a1, sfa);
                l3_mma_fp4(acc0[mt], a0, w0l, w0h, sfa, 0, s_c, 0);
                l3_mma_fp4(acc1[mt], a0, w1l, w1h, sfa, 0, s_c, 1);
                l3_mma_fp4(acc0[mt], a1, w2l, w2h, sfa, 1, s_c, 2);
                l3_mma_fp4(acc1[mt], a1, w3l, w3h, sfa, 1, s_c, 3);
            }
            w_c = w_n;
            s_c = s_n;
        }
    }
    const unsigned int tid = threadIdx.x;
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
            sm[warp][g + 8u][2u * t] = acc0[mt][2];      sm[warp][g + 8u][2u * t + 1u] = acc0[mt][3];
            sm[warp][g + 8u][8u + 2u * t] = acc1[mt][2]; sm[warp][g + 8u][9u + 2u * t] = acc1[mt][3];
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < sub * 16u; idx += 128u) {
            const unsigned int r = idx >> 4, c = idx & 15u;
            const float sum = ((sm[0][r][c] + sm[1][r][c]) + sm[2][r][c]) + sm[3][r][c];
            out[(size_t)(r0 + r) * out_stride + (n16 << 4) + c] = sum;
        }
        if (mt + 1u < n_mt) __syncthreads();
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
    const unsigned int* __restrict__ token_ptr,
    const float* __restrict__ margins,
    float margin_gain) {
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
        if (before < vocab) {
            if (margins != nullptr && margin_gain > 0.0f) {
                float feat = fminf(fmaxf(sum, -40.0f), 40.0f);
                const float m = margins[r];
                if (m == m && m > 0.0f) {
                    feat = fminf(fmaxf(feat + margin_gain * log1pf(fminf(m, 64.0f)), -40.0f), 40.0f);
                }
                out_conf[r] = feat;
            } else {
                out_conf[r] = sum;
            }
        } else {
            out_conf[r] = -100.0f;
        }
    }
}

// Batched DSpark confidence head (`Grid: (rows, B, 1)`, `Block: 256`), optionally
// fusing top-2 logit margin (`feat = clamp(raw, -40, 40) + margin_gain * ln(1 + margin)`).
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
    unsigned int vocab,
    const float* __restrict__ margins,
    float margin_gain) {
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
        if (before < vocab) {
            if (margins != nullptr && margin_gain > 0.0f) {
                float feat = fminf(fmaxf(sum, -40.0f), 40.0f);
                const float m = margins[rg];
                if (m == m && m > 0.0f) {
                    feat = fminf(fmaxf(feat + margin_gain * log1pf(fminf(m, 64.0f)), -40.0f), 40.0f);
                }
                out_conf[rg] = feat;
            } else {
                out_conf[rg] = sum;
            }
        } else {
            out_conf[rg] = -100.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. 100% GPU-Resident Wide L3 MoE (17 <= M <= 128, zero host sync / 1 AR)
// ---------------------------------------------------------------------------

// Compact GPU-resident CSR union for 17 <= M <= 640 (up to 512 experts, 4096 pairs).
// Fits cleanly inside the 40 KB `L3Scratch::moe_union` buffer (~36.1 KB).
struct Dsv41MoeWideUnion {
    unsigned int num_active;
    unsigned int total_pairs;
    unsigned short experts[512];   // sorted ascending active expert IDs
    unsigned short pair_off[513];  // CSR offsets per active expert
    unsigned short tok_list[4096]; // pair -> token row (0..M-1)
    float tok_w[4096];             // pair -> routing weight
    unsigned short pair_of[4096];  // (row * top_k + slot) -> pair
    unsigned char mt_mask[512];    // 4-bit M-tile occupancy mask per active expert (M <= 64)
};

// Fused top-k pick + Dsv41MoeWideUnion build in 1 CTA (`1 <= M <= 64`,
// `experts <= 512`, `top_k <= 8`) supporting TP-gathered `[PARTS, M, part_e]`
// scores (`part_e > 0`) so `SPLIT_ROUTE` overlaps router gather + pick + union
// on `sc.beside` behind `shared_up + shared_w2` on `stream` (-1.5..-2.0 ms/step
// on C=4/C=8).
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_pick_union_wide(
    const float* __restrict__ score,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const unsigned int* __restrict__ token_ids,
    unsigned int image_token_id,
    Dsv41MoeWideUnion* __restrict__ u,
    unsigned short* __restrict__ row_pair,
    unsigned int M,
    unsigned int experts,
    unsigned int top_k,
    float route_scale,
    unsigned int part_e,
    const unsigned long long* __restrict__ live_mask_ptr) {
    atlas_pdl_enter_serial();
    const unsigned long long live_mask = (live_mask_ptr != nullptr) ? *live_mask_ptr : ~0ull;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    __shared__ float s_b_def[512];
    __shared__ float s_b_vl[512];
    __shared__ unsigned int counts[512];
    __shared__ unsigned int cursor[512];
    __shared__ unsigned short s_chosen[64][8];
    __shared__ float s_weights[64][8];

    const bool check_vl = (bias_vl != nullptr && token_ids != nullptr && image_token_id != 0u);
    for (unsigned int i = tid; i < experts; i += 256u) {
        s_b_def[i] = __ldg(bias + i);
        if (check_vl) s_b_vl[i] = __ldg(bias_vl + i);
        counts[i] = 0u;
    }
    __syncthreads();

    for (unsigned int r = warp; r < M; r += 8u) {
        if (r < 64u && (((live_mask >> r) & 1ull) == 0ull)) {
            if (lane < top_k) {
                s_chosen[r][lane] = (unsigned short)0xFFFFu;
                s_weights[r][lane] = 0.0f;
            }
            continue;
        }
        const bool use_vl = check_vl && (token_ids[r] == image_token_id);
        const float* sb = use_vl ? s_b_vl : s_b_def;
        unsigned int my_e;
        float my_sc;
        if (experts <= 128u) {
            dsv41_pick_topk_warp<4>(score, sb, r, M, part_e, lane, experts, top_k, my_e, my_sc);
        } else if (experts <= 384u) {
            dsv41_pick_topk_warp<12>(score, sb, r, M, part_e, lane, experts, top_k, my_e, my_sc);
        } else {
            dsv41_pick_topk_warp<16>(score, sb, r, M, part_e, lane, experts, top_k, my_e, my_sc);
        }
        float sum = (lane < top_k) ? my_sc : 0.0f;
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (lane < top_k) {
            const float inv = route_scale / (sum + 1e-20f);
            s_chosen[r][lane] = (my_e < experts) ? (unsigned short)my_e : (unsigned short)0xFFFFu;
            s_weights[r][lane] = (my_e < experts) ? (my_sc * inv) : 0.0f;
        }
        __syncwarp();
        if (lane == 0u) {
            // Sort row `r`'s picks in ascending expert order so downstream
            // `pairs_sum_parts` sums experts in deterministic ascending order.
            for (unsigned int k = 1u; k < top_k; ++k) {
                const unsigned short ke = s_chosen[r][k];
                const float kw = s_weights[r][k];
                unsigned int at = k;
                while (at > 0u && s_chosen[r][at - 1u] > ke) {
                    s_chosen[r][at] = s_chosen[r][at - 1u];
                    s_weights[r][at] = s_weights[r][at - 1u];
                    --at;
                }
                s_chosen[r][at] = ke;
                s_weights[r][at] = kw;
            }
            for (unsigned int k = 0u; k < top_k; ++k) {
                const unsigned int e = (unsigned int)s_chosen[r][k];
                if (e < experts) atomicAdd(&counts[e], 1u);
            }
        }
    }
    __syncthreads();
    // Parallel 16-warp-group prefix scan over `counts[0..511]` (replaces
    // 384-iteration serial thread-0 loop; bit-exact ascending expert order).
    __shared__ unsigned int s_act_tot[16];
    __shared__ unsigned int s_cnt_tot[16];
    __shared__ unsigned int s_act_base[16];
    __shared__ unsigned int s_cnt_base[16];
    unsigned int c_reg[2], act_off[2], cnt_off[2];
    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int grp = warp + p * 8u;
        const unsigned int e = (grp << 5) + lane;
        const unsigned int c = (e < experts) ? counts[e] : 0u;
        unsigned int a = (c > 0u) ? 1u : 0u;
        unsigned int s = c;
        #pragma unroll
        for (unsigned int d = 1u; d < 32u; d <<= 1) {
            const unsigned int pa = __shfl_up_sync(0xffffffffu, a, d);
            const unsigned int ps = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) {
                a += pa;
                s += ps;
            }
        }
        c_reg[p] = c;
        act_off[p] = a - ((c > 0u) ? 1u : 0u);
        cnt_off[p] = s - c;
        if (lane == 31u) {
            s_act_tot[grp] = a;
            s_cnt_tot[grp] = s;
        }
    }
    __syncthreads();
    if (warp == 0u) {
        unsigned int a = (lane < 16u) ? s_act_tot[lane] : 0u;
        unsigned int s = (lane < 16u) ? s_cnt_tot[lane] : 0u;
        const unsigned int a0 = a, s0 = s;
        #pragma unroll
        for (unsigned int d = 1u; d < 16u; d <<= 1) {
            const unsigned int pa = __shfl_up_sync(0xffffffffu, a, d);
            const unsigned int ps = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) {
                a += pa;
                s += ps;
            }
        }
        if (lane < 16u) {
            s_act_base[lane] = a - a0;
            s_cnt_base[lane] = s - s0;
        }
        if (lane == 15u) {
            u->pair_off[a] = (unsigned short)s;
            u->num_active = a;
            u->total_pairs = s;
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int c = c_reg[p];
        if (c > 0u) {
            const unsigned int grp = warp + p * 8u;
            const unsigned int e = (grp << 5) + lane;
            const unsigned int pos = s_act_base[grp] + act_off[p];
            const unsigned int off = s_cnt_base[grp] + cnt_off[p];
            u->experts[pos] = (unsigned short)e;
            u->pair_off[pos] = (unsigned short)off;
            cursor[e] = off;
        }
    }
    __syncthreads();
    const unsigned int pairs = M * top_k;
    for (unsigned int idx = tid; idx < pairs; idx += 256u) {
        const unsigned int r = idx / top_k;
        const unsigned int k = idx - r * top_k;
        const unsigned int e = (unsigned int)s_chosen[r][k];
        if (e < experts) {
            const unsigned int p = atomicAdd(&cursor[e], 1u);
            u->tok_list[p] = (unsigned short)r;
            u->tok_w[p] = s_weights[r][k];
            u->pair_of[idx] = (unsigned short)p;
        } else {
            u->pair_of[idx] = (unsigned short)0xFFFFu;
        }
    }
    if (row_pair != nullptr) {
        __syncthreads();
        const unsigned int n_active = u->num_active;
        uint4* rp4 = reinterpret_cast<uint4*>(row_pair);
        const unsigned int total8 = n_active * 8u;
        const uint4 empty = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (unsigned int idx = tid; idx < total8; idx += 256u) {
            rp4[idx] = empty;
        }
        __syncthreads();
        for (unsigned int ai = tid; ai < n_active; ai += 256u) {
            const unsigned int p0 = (unsigned int)u->pair_off[ai];
            const unsigned int p1 = (unsigned int)u->pair_off[ai + 1u];
            unsigned int mask = 0u;
            unsigned short* dst = row_pair + (size_t)ai * 64u;
            for (unsigned int p = p0; p < p1; ++p) {
                const unsigned int r = (unsigned int)u->tok_list[p];
                if (r < 64u) {
                    dst[r] = (unsigned short)p;
                    mask |= (1u << (r >> 4));
                }
            }
            u->mt_mask[ai] = (unsigned char)mask;
        }
    }
}

// Build Dsv41MoeWideUnion (+ optional `[512][64]` `row_pair` lookup for M <= 64) in 1 CTA.
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_union_wide(
    const unsigned int* __restrict__ chosen,
    const float* __restrict__ weights,
    Dsv41MoeWideUnion* __restrict__ u,
    unsigned short* __restrict__ row_pair,
    unsigned int M,
    unsigned int top_k,
    unsigned int num_experts,
    const unsigned long long* __restrict__ live_mask_ptr) {
    atlas_pdl_enter();
    const unsigned long long live_mask = (live_mask_ptr != nullptr) ? *live_mask_ptr : ~0ull;
    __shared__ unsigned int counts[512];
    __shared__ unsigned int cursor[512];
    const unsigned int tid = threadIdx.x;
    for (unsigned int e = tid; e < num_experts; e += 256u) {
        counts[e] = 0u;
    }
    __syncthreads();
    const unsigned int pairs = M * top_k;
    for (unsigned int idx = tid; idx < pairs; idx += 256u) {
        const unsigned int r = idx / top_k;
        if (r < 64u && (((live_mask >> r) & 1ull) == 0ull)) continue;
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
        const unsigned int r = idx / top_k;
        if (r < 64u && (((live_mask >> r) & 1ull) == 0ull)) {
            u->pair_of[idx] = (unsigned short)0xFFFFu;
            continue;
        }
        const unsigned int e = chosen[idx];
        if (e < num_experts) {
            const unsigned int p = atomicAdd(&cursor[e], 1u);
            u->tok_list[p] = (unsigned short)r;
            u->tok_w[p] = weights[idx];
            u->pair_of[idx] = (unsigned short)p;
        } else {
            u->pair_of[idx] = (unsigned short)0xFFFFu;
        }
    }
    if (row_pair != nullptr && M <= 64u) {
        __syncthreads();
        const unsigned int n_active = u->num_active;
        uint4* rp4 = reinterpret_cast<uint4*>(row_pair);
        const unsigned int total8 = n_active * 8u;
        const uint4 empty = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (unsigned int idx = tid; idx < total8; idx += 256u) {
            rp4[idx] = empty;
        }
        __syncthreads();
        for (unsigned int ai = tid; ai < n_active; ai += 256u) {
            const unsigned int p0 = (unsigned int)u->pair_off[ai];
            const unsigned int p1 = (unsigned int)u->pair_off[ai + 1u];
            unsigned int mask = 0u;
            unsigned short* dst = row_pair + (size_t)ai * 64u;
            for (unsigned int p = p0; p < p1; ++p) {
                const unsigned int r = (unsigned int)u->tok_list[p];
                if (r < 64u) {
                    dst[r] = (unsigned short)p;
                    mask |= (1u << (r >> 4));
                }
            }
            u->mt_mask[ai] = (unsigned char)mask;
        }
    }
}

// Shared-expert L1 FP8 gate/up + fused SwiGLU + MXFP8 quant for 17 <= M <= 64.
// Grid: (inter_part / 32, ceil(M / 16), 1), Block: 256 (2 N16 x 4 K-split).
// Splitting 16-row M-tiles across grid.y fills all 48 GB10 SMs (48-96 CTAs vs 24)
// while shrinking register accumulators 4x (16 vs 64 floats) and reusing L2-hot sw1/sw3.
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_shared_up_mx_wide(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ sw1_l1,
    const unsigned char* __restrict__ ss1_l1,
    const unsigned char* __restrict__ sw3_l1,
    const unsigned char* __restrict__ ss3_l1,
    unsigned char* __restrict__ shared_q,
    unsigned char* __restrict__ shared_sf,
    unsigned int M,
    unsigned int inter_part,
    unsigned int K,
    float limit) {
    atlas_pdl_enter();
    const unsigned int r0 = blockIdx.y << 4;
    if (r0 >= M) return;
    const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp >> 2;
    const unsigned int kw = warp & 3u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = K >> 6;
    const unsigned int sb_k = K >> 5;
    const unsigned int sb_inter = inter_part >> 5;
    const unsigned int p_lo = (n_kp * kw) >> 2;
    const unsigned int p_hi = (n_kp * (kw + 1u)) >> 2;

    __shared__ float sm_g[4][16][32];
    __shared__ float sm_u[4][16][32];

    float acc_g[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_u[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const unsigned char* aq_tile = act_q + (size_t)r0 * K;
    const unsigned char* asf_tile = act_sf + (size_t)r0 * sb_k;
    if (p_lo < p_hi) {
        const size_t n8_0 = (size_t)blockIdx.x * 4ull + (size_t)ng * 2ull;
        const size_t n8_1 = n8_0 + 1ull;
        const unsigned char* w1b0 = sw1_l1 + n8_0 * n_kp * 512ull + lane * 16u;
        const unsigned char* s1b0 = ss1_l1 + n8_0 * n_kp * 16ull + g * 2u;
        const unsigned char* w3b0 = sw3_l1 + n8_0 * n_kp * 512ull + lane * 16u;
        const unsigned char* s3b0 = ss3_l1 + n8_0 * n_kp * 16ull + g * 2u;
        const unsigned char* w1b1 = sw1_l1 + n8_1 * n_kp * 512ull + lane * 16u;
        const unsigned char* s1b1 = ss1_l1 + n8_1 * n_kp * 16ull + g * 2u;
        const unsigned char* w3b1 = sw3_l1 + n8_1 * n_kp * 512ull + lane * 16u;
        const unsigned char* s3b1 = ss3_l1 + n8_1 * n_kp * 16ull + g * 2u;
        for (unsigned int kp = p_lo; kp < p_hi; ++kp) {
            unsigned int a0[4], a1[4], sfa;
            l3_load_act_64(aq_tile, asf_tile, sub, K, kp, g, t, lane, a0, a1, sfa);
            const size_t doff = (size_t)kp * 512ull;
            const size_t soff = (size_t)kp * 16ull;
            const uint4 wg0 = l3_ld_v4(w1b0 + doff);
            const unsigned int sg0 = l3_ld_u16(s1b0 + soff);
            const uint4 wu0 = l3_ld_v4(w3b0 + doff);
            const unsigned int su0 = l3_ld_u16(s3b0 + soff);
            l3_mma_fp8(acc_g[0], a0, wg0.x, wg0.y, sfa, 0, sg0, 0);
            l3_mma_fp8(acc_g[0], a1, wg0.z, wg0.w, sfa, 1, sg0, 1);
            l3_mma_fp8(acc_u[0], a0, wu0.x, wu0.y, sfa, 0, su0, 0);
            l3_mma_fp8(acc_u[0], a1, wu0.z, wu0.w, sfa, 1, su0, 1);
            const uint4 wg1 = l3_ld_v4(w1b1 + doff);
            const unsigned int sg1 = l3_ld_u16(s1b1 + soff);
            const uint4 wu1 = l3_ld_v4(w3b1 + doff);
            const unsigned int su1 = l3_ld_u16(s3b1 + soff);
            l3_mma_fp8(acc_g[1], a0, wg1.x, wg1.y, sfa, 0, sg1, 0);
            l3_mma_fp8(acc_g[1], a1, wg1.z, wg1.w, sfa, 1, sg1, 1);
            l3_mma_fp8(acc_u[1], a0, wu1.x, wu1.y, sfa, 0, su1, 0);
            l3_mma_fp8(acc_u[1], a1, wu1.z, wu1.w, sfa, 1, su1, 1);
        }
    }
    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1 = ng * 16u + 8u + 2u * t;
    if (g < sub) {
        sm_g[kw][g][c0] = acc_g[0][0];      sm_g[kw][g][c0 + 1u] = acc_g[0][1];
        sm_g[kw][g][c1] = acc_g[1][0];      sm_g[kw][g][c1 + 1u] = acc_g[1][1];
        sm_u[kw][g][c0] = acc_u[0][0];      sm_u[kw][g][c0 + 1u] = acc_u[0][1];
        sm_u[kw][g][c1] = acc_u[1][0];      sm_u[kw][g][c1 + 1u] = acc_u[1][1];
    }
    if (g + 8u < sub) {
        sm_g[kw][g + 8u][c0] = acc_g[0][2]; sm_g[kw][g + 8u][c0 + 1u] = acc_g[0][3];
        sm_g[kw][g + 8u][c1] = acc_g[1][2]; sm_g[kw][g + 8u][c1 + 1u] = acc_g[1][3];
        sm_u[kw][g + 8u][c0] = acc_u[0][2]; sm_u[kw][g + 8u][c0 + 1u] = acc_u[0][3];
        sm_u[kw][g + 8u][c1] = acc_u[1][2]; sm_u[kw][g + 8u][c1 + 1u] = acc_u[1][3];
    }
    __syncthreads();
    for (unsigned int r = warp; r < sub; r += 8u) {
        const float gs = ((sm_g[0][r][lane] + sm_g[1][r][lane]) + sm_g[2][r][lane]) + sm_g[3][r][lane];
        const float us = ((sm_u[0][r][lane] + sm_u[1][r][lane]) + sm_u[2][r][lane]) + sm_u[3][r][lane];
        const float v = dsv41_swiglu_one(dsv41_bf16(gs), dsv41_bf16(us), 1.0f, limit);
        float amax = fabsf(v);
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned char sf_code = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_code);
        const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
            v * inv_s, __NV_SATFINITE, __NV_E4M3);
        const size_t row = (size_t)(r0 + r);
        shared_q[row * inter_part + blockIdx.x * 32u + lane] = code;
        if (lane == 0u) shared_sf[row * sb_inter + blockIdx.x] = sf_code;
    }
}

// Pure routed-expert L3 FP4 gate/up + fused SwiGLU + MXFP8 quant for 17 <= M <= 128.
// Split from `dsv41_moe_shared_up_mx_wide` with consolidated pointers (0 bytes
// spills, ~239 GB/s useful weight BW on GB10 TP=3 & TP=4).
// Grid: (inter_part / 32, max_active, 1), Block: 256 (2 N16 x 4 K-split).
extern "C" __global__ void __launch_bounds__(256) dsv41_moe_up_mx_wide(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    const unsigned char* __restrict__ /*sw1_l1*/,
    const unsigned char* __restrict__ /*ss1_l1*/,
    const unsigned char* __restrict__ /*sw3_l1*/,
    const unsigned char* __restrict__ /*ss3_l1*/,
    unsigned char* __restrict__ inner_q,
    unsigned char* __restrict__ inner_sf,
    unsigned char* __restrict__ /*shared_q*/,
    unsigned char* __restrict__ /*shared_sf*/,
    unsigned int /*M*/,
    unsigned int inter_part,
    unsigned int K,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    float limit,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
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
    const unsigned int p_lo = (n_kp * kw) >> 2;
    const unsigned int p_hi = (n_kp * (kw + 1u)) >> 2;

    __shared__ float sm_g[4][16][32];
    __shared__ float sm_u[4][16][32];
    __shared__ unsigned short tok_idx[32];
    __shared__ float tok_wt[32];

    const unsigned int e = (unsigned int)u->experts[active_u];
    const unsigned int p0 = (unsigned int)u->pair_off[active_u];
    const unsigned int cnt = (unsigned int)u->pair_off[active_u + 1u] - p0;

    const size_t n16 = (size_t)blockIdx.x * 2ull + ng;
    const size_t tile_off = n16 * n_kp;
    const size_t w3_delta = (size_t)(slab_data + slab_scales);
    const unsigned char* ep = slab + (size_t)e * slab_stride;
    const unsigned char* w1_d = ep + tile_off * 512ull + lane * 16u;
    const unsigned char* w1_s = ep + slab_data + tile_off * 32ull + g * 4u;

    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1_col = ng * 16u + 8u + 2u * t;

    // Fast 2-tile (32 tokens/sweep) path when a hot expert gets >16 tokens at C=8/C=16,
    // cutting W1 & W3 DRAM reads in HALF for hot experts with zero overhead when cnt <= 16.
    if (cnt > 16u) {
        for (unsigned int base = 0u; base < cnt; base += 32u) {
            const unsigned int sub = (cnt - base < 32u) ? (cnt - base) : 32u;
            const unsigned int n_mt = (sub + 15u) >> 4;
            if (tid < sub) {
                tok_idx[tid] = u->tok_list[p0 + base + tid];
                tok_wt[tid] = u->tok_w[p0 + base + tid];
            }
            __syncthreads();

            float acc_g0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc_g1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc_u0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc_u1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

            unsigned int r0_tok[2], r1_tok[2], sf_tok[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const unsigned int mb = (unsigned int)mt << 4;
                r0_tok[mt] = (mb + g < sub) ? (unsigned int)tok_idx[mb + g] : 0xFFFFu;
                r1_tok[mt] = (mb + g + 8u < sub) ? (unsigned int)tok_idx[mb + g + 8u] : 0xFFFFu;
                const unsigned int sf_slot = mb + g + 8u * (lane & 1u);
                sf_tok[mt] = (sf_slot < sub) ? (unsigned int)tok_idx[sf_slot] : 0xFFFFu;
            }

            auto mma_dual = [&](unsigned int kp, uint4 w1_c, uint4 w3_c, unsigned int s1_c, unsigned int s3_c) {
                const unsigned int k_off = kp << 6;
                const unsigned int w1_x0 = (w1_c.x & 0x0F0F0F0Fu) << 2, w1_x1 = (w1_c.x & 0xF0F0F0F0u) >> 2;
                const unsigned int w1_y0 = (w1_c.y & 0x0F0F0F0Fu) << 2, w1_y1 = (w1_c.y & 0xF0F0F0F0u) >> 2;
                const unsigned int w1_z0 = (w1_c.z & 0x0F0F0F0Fu) << 2, w1_z1 = (w1_c.z & 0xF0F0F0F0u) >> 2;
                const unsigned int w1_w0 = (w1_c.w & 0x0F0F0F0Fu) << 2, w1_w1 = (w1_c.w & 0xF0F0F0F0u) >> 2;
                const unsigned int w3_x0 = (w3_c.x & 0x0F0F0F0Fu) << 2, w3_x1 = (w3_c.x & 0xF0F0F0F0u) >> 2;
                const unsigned int w3_y0 = (w3_c.y & 0x0F0F0F0Fu) << 2, w3_y1 = (w3_c.y & 0xF0F0F0F0u) >> 2;
                const unsigned int w3_z0 = (w3_c.z & 0x0F0F0F0Fu) << 2, w3_z1 = (w3_c.z & 0xF0F0F0F0u) >> 2;
                const unsigned int w3_w0 = (w3_c.w & 0x0F0F0F0Fu) << 2, w3_w1 = (w3_c.w & 0xF0F0F0F0u) >> 2;
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if ((unsigned int)mt >= n_mt) break;
                    unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                    if (r0_tok[mt] != 0xFFFFu) {
                        const unsigned char* p_a0 = act_q + (size_t)r0_tok[mt] * K + k_off;
                        a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 4u * t));
                        a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 16u + 4u * t));
                        a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 32u + 4u * t));
                        a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 48u + 4u * t));
                    }
                    if (r1_tok[mt] != 0xFFFFu) {
                        const unsigned char* p_a1 = act_q + (size_t)r1_tok[mt] * K + k_off;
                        a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 4u * t));
                        a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 16u + 4u * t));
                        a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 32u + 4u * t));
                        a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 48u + 4u * t));
                    }
                    const unsigned int sfa = (sf_tok[mt] != 0xFFFFu)
                        ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                              act_sf + (size_t)sf_tok[mt] * sb_k + 2u * kp)))
                        : 0u;
                    l3_mma_fp4(acc_g0[mt], a0, w1_x0, w1_x1, sfa, 0, s1_c, 0);
                    l3_mma_fp4(acc_g1[mt], a0, w1_y0, w1_y1, sfa, 0, s1_c, 1);
                    l3_mma_fp4(acc_u0[mt], a0, w3_x0, w3_x1, sfa, 0, s3_c, 0);
                    l3_mma_fp4(acc_u1[mt], a0, w3_y0, w3_y1, sfa, 0, s3_c, 1);
                    l3_mma_fp4(acc_g0[mt], a1, w1_z0, w1_z1, sfa, 1, s1_c, 2);
                    l3_mma_fp4(acc_g1[mt], a1, w1_w0, w1_w1, sfa, 1, s1_c, 3);
                    l3_mma_fp4(acc_u0[mt], a1, w3_z0, w3_z1, sfa, 1, s3_c, 2);
                    l3_mma_fp4(acc_u1[mt], a1, w3_w0, w3_w1, sfa, 1, s3_c, 3);
                }
            };

            const unsigned int n_steps = p_hi - p_lo;
            if (p_lo < p_hi) {
                if (scale_code != nullptr) {
                    const unsigned char* c1 = scale_code + (size_t)(e * 3u) * code_mat_stride;
                    const unsigned int b1 = __ldg(reinterpret_cast<const unsigned int*>(c1));
                    const unsigned int b3 = __ldg(reinterpret_cast<const unsigned int*>(c1 + code_mat_stride));
                    const unsigned int f_off = l3_sc_flags_off(slab_data);
                    uint4 w1_c = l3_ld_v4_nc256(w1_d + (size_t)p_lo * 512ull);
                    uint4 w3_c = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)p_lo * 512ull);
                    for (unsigned int s_base = 0u; s_base < n_steps; s_base += 32u) {
                        const unsigned int s_cnt =
                            (n_steps - s_base < 32u) ? (n_steps - s_base) : 32u;
                        unsigned int my_cw1 = 0u, my_cw3 = 0u, my_rw = 0u;
                        if (lane < s_cnt) {
                            const size_t mt_idx = tile_off + p_lo + s_base + lane;
                            my_cw1 = l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + 16u) + mt_idx);
                            my_cw3 = l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + code_mat_stride + 16u) + mt_idx);
                            const unsigned int r1 = (l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + f_off) + (mt_idx >> 5)) >> (mt_idx & 31u)) & 1u;
                            const unsigned int r3 = (l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + code_mat_stride + f_off) + (mt_idx >> 5)) >> (mt_idx & 31u)) & 1u;
                            my_rw = r1 | (r3 << 1);
                        }
                        const unsigned int rw0 = __shfl_sync(0xffffffffu, my_rw, 0);
                        unsigned int s1_c = l3_sc_resolve_u32(
                            scale_exc, w1_s + (size_t)(p_lo + s_base) * 32ull,
                            __shfl_sync(0xffffffffu, my_cw1, 0), rw0 & 1u, b1, g);
                        unsigned int s3_c = l3_sc_resolve_u32(
                            scale_exc, w1_s + w3_delta + (size_t)(p_lo + s_base) * 32ull,
                            __shfl_sync(0xffffffffu, my_cw3, 0), rw0 >> 1, b3, g);
                        for (unsigned int s_off = 0u; s_off < s_cnt; ++s_off) {
                            const unsigned int kp = p_lo + s_base + s_off;
                            uint4 w1_n, w3_n;
                            unsigned int s1_n = 0u, s3_n = 0u;
                            if (kp + 1u < p_hi) {
                                w1_n = l3_ld_v4_nc256(w1_d + (size_t)(kp + 1u) * 512ull);
                                w3_n = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)(kp + 1u) * 512ull);
                            }
                            if (s_off + 1u < s_cnt) {
                                const unsigned int cw1_n = __shfl_sync(0xffffffffu, my_cw1, s_off + 1u);
                                const unsigned int cw3_n = __shfl_sync(0xffffffffu, my_cw3, s_off + 1u);
                                const unsigned int rw_n = __shfl_sync(0xffffffffu, my_rw, s_off + 1u);
                                s1_n = l3_sc_resolve_u32(
                                    scale_exc, w1_s + (size_t)(kp + 1u) * 32ull, cw1_n, rw_n & 1u, b1, g);
                                s3_n = l3_sc_resolve_u32(
                                    scale_exc, w1_s + w3_delta + (size_t)(kp + 1u) * 32ull, cw3_n, rw_n >> 1, b3, g);
                            }
                            mma_dual(kp, w1_c, w3_c, s1_c, s3_c);
                            w1_c = w1_n; w3_c = w3_n; s1_c = s1_n; s3_c = s3_n;
                        }
                    }
                } else {
                    uint4 w1_c = l3_ld_v4_nc256(w1_d + (size_t)p_lo * 512ull);
                    unsigned int s1_c = l3_ld_u32_ca(w1_s + (size_t)p_lo * 32ull);
                    uint4 w3_c = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)p_lo * 512ull);
                    unsigned int s3_c = l3_ld_u32_ca(w1_s + w3_delta + (size_t)p_lo * 32ull);
                    for (unsigned int kp = p_lo; kp < p_hi; ++kp) {
                        uint4 w1_n, w3_n;
                        unsigned int s1_n = 0u, s3_n = 0u;
                        if (kp + 1u < p_hi) {
                            w1_n = l3_ld_v4_nc256(w1_d + (size_t)(kp + 1u) * 512ull);
                            s1_n = l3_ld_u32_ca(w1_s + (size_t)(kp + 1u) * 32ull);
                            w3_n = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)(kp + 1u) * 512ull);
                            s3_n = l3_ld_u32_ca(w1_s + w3_delta + (size_t)(kp + 1u) * 32ull);
                        }
                        mma_dual(kp, w1_c, w3_c, s1_c, s3_c);
                        w1_c = w1_n; s1_c = s1_n; w3_c = w3_n; s3_c = s3_n;
                    }
                }
            }

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if ((unsigned int)mt >= n_mt) break;
                const unsigned int mb = (unsigned int)mt << 4;
                const unsigned int sub_mt = (sub - mb < 16u) ? (sub - mb) : 16u;
                if (g < sub_mt) {
                    sm_g[kw][g][c0] = acc_g0[mt][0];      sm_g[kw][g][c0 + 1u] = acc_g0[mt][1];
                    sm_g[kw][g][c1_col] = acc_g1[mt][0];  sm_g[kw][g][c1_col + 1u] = acc_g1[mt][1];
                    sm_u[kw][g][c0] = acc_u0[mt][0];      sm_u[kw][g][c0 + 1u] = acc_u0[mt][1];
                    sm_u[kw][g][c1_col] = acc_u1[mt][0];  sm_u[kw][g][c1_col + 1u] = acc_u1[mt][1];
                }
                if (g + 8u < sub_mt) {
                    sm_g[kw][g + 8u][c0] = acc_g0[mt][2]; sm_g[kw][g + 8u][c0 + 1u] = acc_g0[mt][3];
                    sm_g[kw][g + 8u][c1_col] = acc_g1[mt][2]; sm_g[kw][g + 8u][c1_col + 1u] = acc_g1[mt][3];
                    sm_u[kw][g + 8u][c0] = acc_u0[mt][2]; sm_u[kw][g + 8u][c0 + 1u] = acc_u0[mt][3];
                    sm_u[kw][g + 8u][c1_col] = acc_u1[mt][2]; sm_u[kw][g + 8u][c1_col + 1u] = acc_u1[mt][3];
                }
                __syncthreads();
                for (unsigned int r = warp; r < sub_mt; r += 8u) {
                    const float gs = ((sm_g[0][r][lane] + sm_g[1][r][lane]) + sm_g[2][r][lane]) + sm_g[3][r][lane];
                    const float us = ((sm_u[0][r][lane] + sm_u[1][r][lane]) + sm_u[2][r][lane]) + sm_u[3][r][lane];
                    const float v = dsv41_swiglu_one(dsv41_bf16(gs), dsv41_bf16(us), tok_wt[mb + r], limit);
                    float amax = fabsf(v);
                    #pragma unroll
                    for (unsigned int o = 16; o > 0; o >>= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const unsigned char sf_code = dsv41_fp8_scale_byte(amax);
                    const float inv_s = dsv41_fp8_inv_scale(sf_code);
                    const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
                        v * inv_s, __NV_SATFINITE, __NV_E4M3);
                    const size_t pair = (size_t)(p0 + base + mb + r);
                    inner_q[pair * inter_part + blockIdx.x * 32u + lane] = code;
                    if (lane == 0u) inner_sf[pair * sb_inter + blockIdx.x] = sf_code;
                }
                if ((unsigned int)mt + 1u < n_mt || base + 32u < cnt) __syncthreads();
            }
        }
        return;
    }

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

        const unsigned int r0_tok = (g < sub) ? (unsigned int)tok_idx[g] : 0xFFFFu;
        const unsigned int r1_tok = (g + 8u < sub) ? (unsigned int)tok_idx[g + 8u] : 0xFFFFu;
        const unsigned int sf_slot = g + 8u * (lane & 1u);
        const unsigned int sf_tok = (sf_slot < sub) ? (unsigned int)tok_idx[sf_slot] : 0xFFFFu;

        const unsigned int n_steps = p_hi - p_lo;
        if (p_lo < p_hi) {
            if (scale_code != nullptr) {
                const unsigned char* c1 = scale_code + (size_t)(e * 3u) * code_mat_stride;
                const unsigned int b1 = __ldg(reinterpret_cast<const unsigned int*>(c1));
                const unsigned int b3 = __ldg(reinterpret_cast<const unsigned int*>(c1 + code_mat_stride));
                const unsigned int f_off = l3_sc_flags_off(slab_data);
                uint4 w1_c = l3_ld_v4_nc256(w1_d + (size_t)p_lo * 512ull);
                uint4 w3_c = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)p_lo * 512ull);
                for (unsigned int s_base = 0u; s_base < n_steps; s_base += 32u) {
                    const unsigned int s_cnt =
                        (n_steps - s_base < 32u) ? (n_steps - s_base) : 32u;
                    unsigned int my_cw1 = 0u, my_cw3 = 0u, my_rw = 0u;
                    if (lane < s_cnt) {
                        const size_t mt = tile_off + p_lo + s_base + lane;
                        my_cw1 = l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + 16u) + mt);
                        my_cw3 = l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + code_mat_stride + 16u) + mt);
                        const unsigned int r1 = (l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + f_off) + (mt >> 5)) >> (mt & 31u)) & 1u;
                        const unsigned int r3 = (l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c1 + code_mat_stride + f_off) + (mt >> 5)) >> (mt & 31u)) & 1u;
                        my_rw = r1 | (r3 << 1);
                    }
                    const unsigned int rw0 = __shfl_sync(0xffffffffu, my_rw, 0);
                    unsigned int s1_c = l3_sc_resolve_u32(
                        scale_exc, w1_s + (size_t)(p_lo + s_base) * 32ull,
                        __shfl_sync(0xffffffffu, my_cw1, 0), rw0 & 1u, b1, g);
                    unsigned int s3_c = l3_sc_resolve_u32(
                        scale_exc, w1_s + w3_delta + (size_t)(p_lo + s_base) * 32ull,
                        __shfl_sync(0xffffffffu, my_cw3, 0), rw0 >> 1, b3, g);
                    for (unsigned int s_off = 0u; s_off < s_cnt; ++s_off) {
                        const unsigned int kp = p_lo + s_base + s_off;
                        uint4 w1_n, w3_n;
                        unsigned int s1_n = 0u, s3_n = 0u;
                        if (kp + 1u < p_hi) {
                            w1_n = l3_ld_v4_nc256(w1_d + (size_t)(kp + 1u) * 512ull);
                            w3_n = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)(kp + 1u) * 512ull);
                        }
                        if (s_off + 1u < s_cnt) {
                            const unsigned int cw1_n = __shfl_sync(0xffffffffu, my_cw1, s_off + 1u);
                            const unsigned int cw3_n = __shfl_sync(0xffffffffu, my_cw3, s_off + 1u);
                            const unsigned int rw_n = __shfl_sync(0xffffffffu, my_rw, s_off + 1u);
                            s1_n = l3_sc_resolve_u32(
                                scale_exc, w1_s + (size_t)(kp + 1u) * 32ull, cw1_n, rw_n & 1u, b1, g);
                            s3_n = l3_sc_resolve_u32(
                                scale_exc, w1_s + w3_delta + (size_t)(kp + 1u) * 32ull, cw3_n, rw_n >> 1, b3, g);
                        }
                        unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                        const unsigned int k_off = kp << 6;
                        if (r0_tok != 0xFFFFu) {
                            const unsigned char* p_a0 = act_q + (size_t)r0_tok * K + k_off;
                            a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 4u * t));
                            a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 16u + 4u * t));
                            a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 32u + 4u * t));
                            a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 48u + 4u * t));
                        }
                        if (r1_tok != 0xFFFFu) {
                            const unsigned char* p_a1 = act_q + (size_t)r1_tok * K + k_off;
                            a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 4u * t));
                            a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 16u + 4u * t));
                            a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 32u + 4u * t));
                            a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 48u + 4u * t));
                        }
                        const unsigned int sfa = (sf_tok != 0xFFFFu)
                            ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                                  act_sf + (size_t)sf_tok * sb_k + 2u * kp)))
                            : 0u;
                        l3_mma_fp4(acc_g0, a0, (w1_c.x & 0x0F0F0F0Fu) << 2, (w1_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 0);
                        l3_mma_fp4(acc_g1, a0, (w1_c.y & 0x0F0F0F0Fu) << 2, (w1_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s1_c, 1);
                        l3_mma_fp4(acc_u0, a0, (w3_c.x & 0x0F0F0F0Fu) << 2, (w3_c.x & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 0);
                        l3_mma_fp4(acc_u1, a0, (w3_c.y & 0x0F0F0F0Fu) << 2, (w3_c.y & 0xF0F0F0F0u) >> 2, sfa, 0, s3_c, 1);
                        l3_mma_fp4(acc_g0, a1, (w1_c.z & 0x0F0F0F0Fu) << 2, (w1_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 2);
                        l3_mma_fp4(acc_g1, a1, (w1_c.w & 0x0F0F0F0Fu) << 2, (w1_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s1_c, 3);
                        l3_mma_fp4(acc_u0, a1, (w3_c.z & 0x0F0F0F0Fu) << 2, (w3_c.z & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 2);
                        l3_mma_fp4(acc_u1, a1, (w3_c.w & 0x0F0F0F0Fu) << 2, (w3_c.w & 0xF0F0F0F0u) >> 2, sfa, 1, s3_c, 3);
                        w1_c = w1_n;
                        w3_c = w3_n;
                        s1_c = s1_n;
                        s3_c = s3_n;
                    }
                }
            } else {
                uint4 w1_c = l3_ld_v4_nc256(w1_d + (size_t)p_lo * 512ull);
                unsigned int s1_c = l3_ld_u32_ca(w1_s + (size_t)p_lo * 32ull);
                uint4 w3_c = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)p_lo * 512ull);
                unsigned int s3_c = l3_ld_u32_ca(w1_s + w3_delta + (size_t)p_lo * 32ull);
                for (unsigned int kp = p_lo; kp < p_hi; ++kp) {
                    uint4 w1_n, w3_n;
                    unsigned int s1_n = 0u, s3_n = 0u;
                    if (kp + 1u < p_hi) {
                        w1_n = l3_ld_v4_nc256(w1_d + (size_t)(kp + 1u) * 512ull);
                        s1_n = l3_ld_u32_ca(w1_s + (size_t)(kp + 1u) * 32ull);
                        w3_n = l3_ld_v4_nc256(w1_d + w3_delta + (size_t)(kp + 1u) * 512ull);
                        s3_n = l3_ld_u32_ca(w1_s + w3_delta + (size_t)(kp + 1u) * 32ull);
                    }
                    unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
                    const unsigned int k_off = kp << 6;
                    if (r0_tok != 0xFFFFu) {
                        const unsigned char* p_a0 = act_q + (size_t)r0_tok * K + k_off;
                        a0[0] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 4u * t));
                        a0[2] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 16u + 4u * t));
                        a1[0] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 32u + 4u * t));
                        a1[2] = __ldg(reinterpret_cast<const unsigned int*>(p_a0 + 48u + 4u * t));
                    }
                    if (r1_tok != 0xFFFFu) {
                        const unsigned char* p_a1 = act_q + (size_t)r1_tok * K + k_off;
                        a0[1] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 4u * t));
                        a0[3] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 16u + 4u * t));
                        a1[1] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 32u + 4u * t));
                        a1[3] = __ldg(reinterpret_cast<const unsigned int*>(p_a1 + 48u + 4u * t));
                    }
                    const unsigned int sfa = (sf_tok != 0xFFFFu)
                        ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                              act_sf + (size_t)sf_tok * sb_k + 2u * kp)))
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
        }

        if (g < sub) {
            sm_g[kw][g][c0] = acc_g0[0];      sm_g[kw][g][c0 + 1u] = acc_g0[1];
            sm_g[kw][g][c1_col] = acc_g1[0];  sm_g[kw][g][c1_col + 1u] = acc_g1[1];
            sm_u[kw][g][c0] = acc_u0[0];      sm_u[kw][g][c0 + 1u] = acc_u0[1];
            sm_u[kw][g][c1_col] = acc_u1[0];  sm_u[kw][g][c1_col + 1u] = acc_u1[1];
        }
        if (g + 8u < sub) {
            sm_g[kw][g + 8u][c0] = acc_g0[2]; sm_g[kw][g + 8u][c0 + 1u] = acc_g0[3];
            sm_g[kw][g + 8u][c1_col] = acc_g1[2]; sm_g[kw][g + 8u][c1_col + 1u] = acc_g1[3];
            sm_u[kw][g + 8u][c0] = acc_u0[2]; sm_u[kw][g + 8u][c0 + 1u] = acc_u0[3];
            sm_u[kw][g + 8u][c1_col] = acc_u1[2]; sm_u[kw][g + 8u][c1_col + 1u] = acc_u1[3];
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
            const unsigned char sf_code = dsv41_fp8_scale_byte(amax);
            const float inv_s = dsv41_fp8_inv_scale(sf_code);
            const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
                v * inv_s, __NV_SATFINITE, __NV_E4M3);
            const size_t pair = (size_t)(p0 + base + r);
            inner_q[pair * inter_part + blockIdx.x * 32u + lane] = code;
            if (lane == 0u) inner_sf[pair * sb_inter + blockIdx.x] = sf_code;
        }
        if (base + 16u < cnt) __syncthreads();
    }
}

// Expert-major Wide L3 FP4 down projection (`17 <= M <= 128`) into `pair_out`:
// streams every expert's W2 contiguously across all 160 N-tiles with `L2::256B`
// prefetch (`271.5 GB/s` = 99% of GB10 LPDDR5X peak on BOTH TP=4 KW=3 and TP=3 KW=4!).
template <unsigned int KW>
static __device__ __forceinline__ void dsv41_moe_down_wide_em_impl(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    __nv_bfloat16* __restrict__ pair_out,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    atlas_pdl_enter();
    const unsigned int active_u = blockIdx.y;
    if (active_u >= u->num_active) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int ng = warp / KW;
    const unsigned int kw = warp % KW;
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

    __shared__ float sm[KW][16][32];
    const unsigned int c0 = ng * 16u + 2u * t;
    const unsigned int c1 = ng * 16u + 8u + 2u * t;
    const unsigned int col_base = blockIdx.x * 32u;

    const unsigned int kp0 = kw * 3u;
    const uint4 w0 = l3_ld_v4_nc256(wd + (size_t)(kp0 + 0u) * 512ull);
    const uint4 w1 = l3_ld_v4_nc256(wd + (size_t)(kp0 + 1u) * 512ull);
    const uint4 w2 = l3_ld_v4_nc256(wd + (size_t)(kp0 + 2u) * 512ull);
    unsigned int sb0 = 0u, sb1 = 0u, sb2 = 0u;
    l3_sc_load_down3_contig(
        scale_code, scale_exc, code_mat_stride, slab_data, e, tile_off, kp0, g, lane, ws, sb0, sb1,
        sb2);
    const uint4 ws_arr[3] = {w0, w1, w2};
    const unsigned int sf_arr[3] = {sb0, sb1, sb2};
    for (unsigned int base = 0u; base < cnt; base += 16u) {
        const unsigned int sub = (cnt - base < 16u) ? (cnt - base) : 16u;
        const size_t pbase = (size_t)(p0 + base);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int it = 0u; it < 3u; ++it) {
            const unsigned int kp = kp0 + it;
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
            const unsigned int k_off = kp << 6;
            if (g < sub) {
                const unsigned char* pa0 = inner_q + (pbase + g) * inter_part + k_off;
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 48u + 4u * t));
            }
            if (g + 8u < sub) {
                const unsigned char* pa1 = inner_q + (pbase + g + 8u) * inter_part + k_off;
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 48u + 4u * t));
            }
            const unsigned int sf_r = g + 8u * (lane & 1u);
            const unsigned int sfa = (sf_r < sub)
                ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                      inner_sf + (pbase + sf_r) * sb_k + 2u * kp)))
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
        for (unsigned int idx = tid; idx < sub * 32u; idx += KW * 64u) {
            const unsigned int r = idx >> 5, c = idx & 31u;
            float sum;
            if constexpr (KW == 4u) {
                sum = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
            } else {
                sum = (sm[0][r][c] + sm[1][r][c]) + sm[2][r][c];
            }
            pair_out[(pbase + r) * N + col_base + c] = __float2bfloat16(sum);
        }
        if (base + 16u < cnt) __syncthreads();
    }
}

// TP=3 (`inter_part == 768`, `n_kp == 12`) expert-major Wide L3 FP4 down (`256T`, 0 spills).
extern "C" __global__ void __launch_bounds__(256, 3) dsv41_moe_down_wide_k12_mx(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    __nv_bfloat16* __restrict__ pair_out,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    dsv41_moe_down_wide_em_impl<4u>(
        inner_q, inner_sf, slab, u, pair_out, N, inter_part, slab_stride, slab_data, slab_scales,
        scale_code, code_mat_stride, scale_exc);
}

// Routed-expert L3 FP4 down projection for 17 <= M <= 128 into pair_out [pairs, N] BF16.
// Grid: (N / 32, max_active, 1), Block: 192 (2 N16 x 3 K-split).
// For inter_part = 576 (n_kp = 9), uses `dsv41_moe_down_wide_em_impl<3u>` (~271 GB/s).
extern "C" __global__ void __launch_bounds__(192, 4) dsv41_moe_down_wide_mx(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    __nv_bfloat16* __restrict__ pair_out,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    if ((inter_part >> 6) == 9u) {
        dsv41_moe_down_wide_em_impl<3u>(
            inner_q, inner_sf, slab, u, pair_out, N, inter_part, slab_stride, slab_data,
            slab_scales, scale_code, code_mat_stride, scale_exc);
        return;
    }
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

    const unsigned char* c2_fb =
        scale_code ? (scale_code + (size_t)(e * 3u + 2u) * code_mat_stride) : nullptr;
    const unsigned int b2_fb = c2_fb ? __ldg(reinterpret_cast<const unsigned int*>(c2_fb)) : 0u;
    const unsigned int f_off_fb = c2_fb ? l3_sc_flags_off(slab_data) : 0u;
    auto load_s_fb = [&](unsigned int k_idx) -> unsigned int {
        if (!c2_fb) return l3_ld_u32(ws + (size_t)k_idx * 32ull);
        const size_t mt = tile_off + k_idx;
        const unsigned int cw = l3_ld_u32(reinterpret_cast<const unsigned int*>(c2_fb + 16u) + mt);
        const unsigned int rw =
            (l3_ld_u32(reinterpret_cast<const unsigned int*>(c2_fb + f_off_fb) + (mt >> 5)) >>
             (mt & 31u)) &
            1u;
        return l3_sc_resolve_u32(scale_exc, ws + (size_t)k_idx * 32ull, cw, rw, b2_fb, g);
    };

    for (unsigned int base = 0u; base < cnt; base += 16u) {
        const unsigned int sub = (cnt - base < 16u) ? (cnt - base) : 16u;
        const size_t pbase = (size_t)(p0 + base);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (kw < n_kp) {
            uint4 w_c = l3_ld_v4(wd + (size_t)kw * 512ull);
            unsigned int s_c = load_s_fb(kw);
            for (unsigned int kp = kw; kp < n_kp; kp += 3u) {
                uint4 w_n;
                unsigned int s_n = 0u;
                if (kp + 3u < n_kp) {
                    w_n = l3_ld_v4(wd + (size_t)(kp + 3u) * 512ull);
                    s_n = load_s_fb(kp + 3u);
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

// Fused routed (L3 FP4) + shared (L1 FP8) Wide MoE down projection for 17 <= M <= 64,
// NK=9 (TP=4 inter_part=576) or NK=12 (TP=3 inter_part=768): 320 software-pipelined CTAs,
// ZERO `wide_pair_out` (-240 MB/step DRAM), ZERO `pairs_sum_parts`, ZERO separate
// shared_w2! Accumulates directly into BF16 SublayerParts [4, M, N/4] in exact
// ascending-expert FP32 order (~240 GB/s).
template <unsigned int NK>
static __device__ __forceinline__ void dsv41_moe_down_w_wide_impl(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ shared_q,
    const unsigned char* __restrict__ shared_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    const unsigned short* __restrict__ row_pair,
    const unsigned char* __restrict__ sw2_l1,
    const unsigned char* __restrict__ ss2_l1,
    __nv_bfloat16* __restrict__ out_parts,
    unsigned int M,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    constexpr unsigned int BLOCK_THREADS = NK * 32u;
    const unsigned int tid = threadIdx.x;
    const unsigned int kp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int n_kp = inter_part >> 6;
    const unsigned int sb_k = inter_part >> 5;
    const size_t n16 = (size_t)blockIdx.x;
    const size_t t0 = n16 * n_kp + kp;
    const size_t w2_off = 2ull * (slab_data + slab_scales);
    const unsigned int f_off = l3_sc_flags_off(slab_data);
    const unsigned int n_mt = (M + 15u) >> 4;
    const unsigned int k_off = kp << 6;

    __shared__ float sm[NK][16][16];
    __shared__ unsigned short s_exp[512];
    __shared__ unsigned char s_mask[512];

    float acc0[4][4];
    float acc1[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc0[mt][0] = acc0[mt][1] = acc0[mt][2] = acc0[mt][3] = 0.0f;
        acc1[mt][0] = acc1[mt][1] = acc1[mt][2] = acc1[mt][3] = 0.0f;
    }

    // PDL tail-overlap: `moe_shared_up_mx_wide` finalized `shared_q`/`shared_sf`
    // BEFORE `moe_up_mx_wide` launched. Run shared-expert W2 into `acc0`/`acc1`
    // BEFORE `atlas_pdl_enter_serial()` so it overlaps directly with
    // `moe_up_mx_wide`'s tail wave across all 40 layers (0 extra regs/launches).
    if (sw2_l1 != nullptr) {
        const size_t n8_0 = n16 * 2ull;
        const uint4 w0 = l3_ld_v4_ca(sw2_l1 + ((n8_0 + 0ull) * n_kp + kp) * 512ull + lane * 16u);
        const uint4 w1 = l3_ld_v4_ca(sw2_l1 + ((n8_0 + 1ull) * n_kp + kp) * 512ull + lane * 16u);
        const unsigned int s0 = l3_ld_u16_ca(ss2_l1 + ((n8_0 + 0ull) * n_kp + kp) * 16ull + g * 2u);
        const unsigned int s1 = l3_ld_u16_ca(ss2_l1 + ((n8_0 + 1ull) * n_kp + kp) * 16ull + g * 2u);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if ((unsigned int)mt >= n_mt) break;
            const unsigned int r0 = (unsigned int)mt << 4;
            const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
            unsigned int a0[4], a1[4], sfa;
            l3_load_act_64(
                shared_q + (size_t)r0 * inter_part,
                shared_sf + (size_t)r0 * sb_k,
                sub, inter_part, kp, g, t, lane, a0, a1, sfa);
            l3_mma_fp8(acc0[mt], a0, w0.x, w0.y, sfa, 0, s0, 0);
            l3_mma_fp8(acc0[mt], a1, w0.z, w0.w, sfa, 1, s0, 1);
            l3_mma_fp8(acc1[mt], a0, w1.x, w1.y, sfa, 0, s1, 0);
            l3_mma_fp8(acc1[mt], a1, w1.z, w1.w, sfa, 1, s1, 1);
        }
    }

    // Now wait for `dsv41_moe_up_mx_wide` to finish writing `inner_q`/`inner_sf`.
    atlas_pdl_enter_serial();
    const unsigned int n_active = u->num_active;
    for (unsigned int i = tid; i < n_active; i += BLOCK_THREADS) {
        s_exp[i] = u->experts[i];
        s_mask[i] = u->mt_mask[i];
    }
    __syncthreads();

    auto mma_expert = [&](unsigned int ai, uint4 wc, unsigned int sc) {
        const unsigned int mask = (unsigned int)s_mask[ai];
        const unsigned int w0l = (wc.x & 0x0F0F0F0Fu) << 2, w0h = (wc.x & 0xF0F0F0F0u) >> 2;
        const unsigned int w1l = (wc.y & 0x0F0F0F0Fu) << 2, w1h = (wc.y & 0xF0F0F0F0u) >> 2;
        const unsigned int w2l = (wc.z & 0x0F0F0F0Fu) << 2, w2h = (wc.z & 0xF0F0F0F0u) >> 2;
        const unsigned int w3l = (wc.w & 0x0F0F0F0Fu) << 2, w3h = (wc.w & 0xF0F0F0F0u) >> 2;
        const unsigned short* rp = row_pair + (size_t)ai * 64u;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if ((mask & (1u << mt)) == 0u) continue;
            const unsigned int r0 = (unsigned int)mt << 4;
            const unsigned int p0_id = (r0 + g < M) ? (unsigned int)__ldg(rp + r0 + g) : 0xFFFFu;
            const unsigned int p1_id = (r0 + g + 8u < M) ? (unsigned int)__ldg(rp + r0 + g + 8u) : 0xFFFFu;
            const unsigned int sf_r = r0 + g + 8u * (lane & 1u);
            const unsigned int sf_id = (sf_r < M) ? (unsigned int)__ldg(rp + sf_r) : 0xFFFFu;
            unsigned int a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
            if (p0_id != 0xFFFFu) {
                const unsigned char* pa0 = inner_q + (size_t)p0_id * inter_part + k_off;
                a0[0] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 4u * t));
                a0[2] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 16u + 4u * t));
                a1[0] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 32u + 4u * t));
                a1[2] = __ldg(reinterpret_cast<const unsigned int*>(pa0 + 48u + 4u * t));
            }
            if (p1_id != 0xFFFFu) {
                const unsigned char* pa1 = inner_q + (size_t)p1_id * inter_part + k_off;
                a0[1] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 4u * t));
                a0[3] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 16u + 4u * t));
                a1[1] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 32u + 4u * t));
                a1[3] = __ldg(reinterpret_cast<const unsigned int*>(pa1 + 48u + 4u * t));
            }
            const unsigned int sfa = (sf_id != 0xFFFFu)
                ? (unsigned int)(__ldg(reinterpret_cast<const unsigned short*>(
                      inner_sf + (size_t)sf_id * sb_k + 2u * kp)))
                : 0u;
            l3_mma_fp4(acc0[mt], a0, w0l, w0h, sfa, 0, sc, 0);
            l3_mma_fp4(acc1[mt], a0, w1l, w1h, sfa, 0, sc, 1);
            l3_mma_fp4(acc0[mt], a1, w2l, w2h, sfa, 1, sc, 2);
            l3_mma_fp4(acc1[mt], a1, w3l, w3h, sfa, 1, sc, 3);
        }
    };

    if (n_active > 0u) {
        if (scale_code != nullptr) {
            for (unsigned int base_ai = 0u; base_ai < n_active; base_ai += 32u) {
                const unsigned int chunk =
                    (n_active - base_ai < 32u) ? (n_active - base_ai) : 32u;
                unsigned int my_b2 = 0u, my_cw0 = 0u, my_rw0 = 0u;
                if (lane < chunk) {
                    const unsigned int e = (unsigned int)s_exp[base_ai + lane];
                    const unsigned char* c2 =
                        scale_code + (size_t)(e * 3u + 2u) * code_mat_stride;
                    my_b2 = __ldg(reinterpret_cast<const unsigned int*>(c2));
                    my_cw0 = l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c2 + 16u) + t0);
                    my_rw0 = (l3_ld_u32_ca(reinterpret_cast<const unsigned int*>(c2 + f_off) +
                                           (t0 >> 5)) >>
                              (t0 & 31u)) &
                             1u;
                }
                auto ld1 = [&](unsigned int idx) -> uint4 {
                    const unsigned char* w2p =
                        slab + (size_t)s_exp[base_ai + idx] * slab_stride + w2_off;
                    return l3_ld_v4_nc256(w2p + t0 * 512ull + lane * 16u);
                };
                auto sc_for = [&](unsigned int idx) -> unsigned int {
                    const unsigned int b2 = __shfl_sync(0xffffffffu, my_b2, idx);
                    const unsigned int cw0 = __shfl_sync(0xffffffffu, my_cw0, idx);
                    const unsigned int rw0 = __shfl_sync(0xffffffffu, my_rw0, idx);
                    if (!rw0) return ((cw0 >> g) & 0x01010101u) + b2;
                    if (scale_exc) return l3_ld_u32_ca(scale_exc + (size_t)cw0 * 32ull + g * 4u);
                    const unsigned char* w2s =
                        slab + (size_t)s_exp[base_ai + idx] * slab_stride + w2_off + slab_data;
                    return l3_ld_u32_ca(w2s + t0 * 32ull + g * 4u);
                };
                uint4 wc = ld1(0u);
                unsigned int sc = sc_for(0u);
                for (unsigned int j = 0u; j < chunk; ++j) {
                    uint4 wn;
                    unsigned int sn = 0u;
                    if (j + 1u < chunk) {
                        wn = ld1(j + 1u);
                        sn = sc_for(j + 1u);
                    }
                    const unsigned int ai = base_ai + j;
                    mma_expert(ai, wc, sc);
                    wc = wn;
                    sc = sn;
                }
            }
        } else {
            auto ld1s = [&](unsigned int ai, uint4& w, unsigned int& s) {
                const unsigned char* w2p = slab + (size_t)s_exp[ai] * slab_stride + w2_off;
                w = l3_ld_v4_nc256(w2p + t0 * 512ull + lane * 16u);
                s = l3_ld_u32_ca(w2p + slab_data + t0 * 32ull + g * 4u);
            };
            uint4 wc;
            unsigned int sc;
            ld1s(0u, wc, sc);
            for (unsigned int ai = 0u; ai < n_active; ++ai) {
                uint4 wn;
                unsigned int sn = 0u;
                if (ai + 1u < n_active) ld1s(ai + 1u, wn, sn);
                mma_expert(ai, wc, sc);
                wc = wn;
                sc = sn;
            }
        }
    }

    const unsigned int c0 = 2u * t;
    const unsigned int c1 = 8u + 2u * t;
    const unsigned int part_n = N >> 2;
    const unsigned int col_base = (unsigned int)(n16 << 4);
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if ((unsigned int)mt >= n_mt) break;
        const unsigned int r0 = (unsigned int)mt << 4;
        const unsigned int sub = (M - r0 < 16u) ? (M - r0) : 16u;
        if (g < sub) {
            sm[kp][g][c0] = acc0[mt][0];      sm[kp][g][c0 + 1u] = acc0[mt][1];
            sm[kp][g][c1] = acc1[mt][0];      sm[kp][g][c1 + 1u] = acc1[mt][1];
        }
        if (g + 8u < sub) {
            sm[kp][g + 8u][c0] = acc0[mt][2]; sm[kp][g + 8u][c0 + 1u] = acc0[mt][3];
            sm[kp][g + 8u][c1] = acc1[mt][2]; sm[kp][g + 8u][c1 + 1u] = acc1[mt][3];
        }
        __syncthreads();
        if (tid < sub * 16u) {
            const unsigned int r = tid >> 4, c = tid & 15u;
            float sum;
            if constexpr (NK == 9u) {
                sum = (((sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c])) +
                       ((sm[4][r][c] + sm[5][r][c]) + (sm[6][r][c] + sm[7][r][c]))) +
                      sm[8][r][c];
            } else {
                const float s0 = (sm[0][r][c] + sm[1][r][c]) + (sm[2][r][c] + sm[3][r][c]);
                const float s1 = (sm[4][r][c] + sm[5][r][c]) + (sm[6][r][c] + sm[7][r][c]);
                const float s2 = (sm[8][r][c] + sm[9][r][c]) + (sm[10][r][c] + sm[11][r][c]);
                sum = (s0 + s1) + s2;
            }
            const unsigned int col = col_base + c;
            const unsigned int p = col / part_n, pcol = col % part_n;
            out_parts[((size_t)p * M + (r0 + r)) * part_n + pcol] = __float2bfloat16(sum);
        }
        if ((unsigned int)mt + 1u < n_mt) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(288, 2) dsv41_moe_down_w9_wide_mx(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ shared_q,
    const unsigned char* __restrict__ shared_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    const unsigned short* __restrict__ row_pair,
    const unsigned char* __restrict__ sw2_l1,
    const unsigned char* __restrict__ ss2_l1,
    __nv_bfloat16* __restrict__ out_parts,
    unsigned int M,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    dsv41_moe_down_w_wide_impl<9u>(
        inner_q, inner_sf, shared_q, shared_sf, slab, u, row_pair, sw2_l1, ss2_l1, out_parts, M, N,
        inter_part, slab_stride, slab_data, slab_scales, scale_code, code_mat_stride, scale_exc);
}

extern "C" __global__ void __launch_bounds__(384, 2) dsv41_moe_down_w12_wide_mx(
    const unsigned char* __restrict__ inner_q,
    const unsigned char* __restrict__ inner_sf,
    const unsigned char* __restrict__ shared_q,
    const unsigned char* __restrict__ shared_sf,
    const unsigned char* __restrict__ slab,
    const Dsv41MoeWideUnion* __restrict__ u,
    const unsigned short* __restrict__ row_pair,
    const unsigned char* __restrict__ sw2_l1,
    const unsigned char* __restrict__ ss2_l1,
    __nv_bfloat16* __restrict__ out_parts,
    unsigned int M,
    unsigned int N,
    unsigned int inter_part,
    unsigned long long slab_stride,
    unsigned int slab_data,
    unsigned int slab_scales,
    const unsigned char* __restrict__ scale_code,
    unsigned int code_mat_stride,
    const unsigned char* __restrict__ scale_exc) {
    dsv41_moe_down_w_wide_impl<12u>(
        inner_q, inner_sf, shared_q, shared_sf, slab, u, row_pair, sw2_l1, ss2_l1, out_parts, M, N,
        inter_part, slab_stride, slab_data, slab_scales, scale_code, code_mat_stride, scale_exc);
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
        const unsigned short raw_p = u->pair_of[row * top_k + slot];
        if (raw_p == 0xFFFFu) continue;
        const size_t p = (size_t)raw_p;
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

// Pack row-major [M, N] BF16 into SublayerParts [4, M, N/4] BF16 (N % 32 == 0).
// Grid: (ceil(M * (N / 8) / 256), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_rows_to_parts(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ out_parts,
    unsigned int M,
    unsigned int N) {
    atlas_pdl_enter();
    const unsigned int n8 = N >> 3;
    const unsigned int part_n8 = n8 >> 2;
    const size_t vec = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= (size_t)M * n8) return;
    const size_t row = vec / n8;
    const unsigned int d8 = (unsigned int)(vec % n8);
    const unsigned int part = d8 / part_n8;
    const unsigned int pd8 = d8 % part_n8;
    reinterpret_cast<uint4*>(out_parts)[((size_t)part * M + row) * part_n8 + pd8] =
        reinterpret_cast<const uint4*>(src)[vec];
}

// ---------------------------------------------------------------------------
// 6. Paced Side-Stream L2 Weight Prefetch (`cp.async.bulk.prefetch.L2.global`)
// ---------------------------------------------------------------------------
// Runs on the side stream (`sc.beside`) during RDMA collectives and sparse
// attention when DRAM is idle: 1 warp issues 8 KiB L2 prefetches paced via
// `%globaltimer` so prefetched weights stay hot in GB10's 24 MiB L2 cache.
// Writes ZERO memory; does not alter any numerical output.
// Grid: (1, 1, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) dsv41_l2pf(
    const unsigned char* __restrict__ p0,
    unsigned int n0,
    const unsigned char* __restrict__ p1,
    unsigned int n1,
    const unsigned char* __restrict__ p2,
    unsigned int n2,
    const unsigned char* __restrict__ p3,
    unsigned int n3,
    unsigned int budget_chunks,
    unsigned int ns_chunk,
    const unsigned long long* __restrict__ arrived_ptr,
    const unsigned long long* __restrict__ finished_ptr,
    unsigned int check_finished) {
    const unsigned int lane = threadIdx.x;
    const unsigned char* ptrs[4] = {p0, p1, p2, p3};
    const unsigned int lens[4] = {n0 & ~15u, n1 & ~15u, n2 & ~15u, n3 & ~15u};
    unsigned int ends[4];
    unsigned int total = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (ptrs[i] != nullptr && lens[i] >= 16u) {
            total += (lens[i] + 8191u) >> 13;
        }
        ends[i] = total;
    }
    const unsigned int last = total < budget_chunks ? total : budget_chunks;
    if (last == 0u || ns_chunk == 0u) return;
    unsigned long long a0 = 0ull;
    unsigned long long t0 = 0ull;
    if (lane == 0u) {
        if (arrived_ptr != nullptr) {
            a0 = *reinterpret_cast<const volatile unsigned long long*>(arrived_ptr);
        }
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    }
    t0 = __shfl_sync(0xffffffffu, t0, 0);
    unsigned int done = 0u;
    while (done < last) {
        int quit = 0;
        unsigned long long now = 0ull;
        if (lane == 0u) {
            if (arrived_ptr != nullptr) {
                const unsigned long long a =
                    *reinterpret_cast<const volatile unsigned long long*>(arrived_ptr);
                if (a != a0) {
                    quit = 1;
                } else if (check_finished != 0u && finished_ptr != nullptr) {
                    const unsigned long long fin =
                        *reinterpret_cast<const volatile unsigned long long*>(finished_ptr);
                    if (a > fin) quit = 1;
                }
            }
            if (!quit) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        }
        if (__shfl_sync(0xffffffffu, quit, 0)) break;
        now = __shfl_sync(0xffffffffu, now, 0);
        const unsigned long long by_now = (now - t0) / (unsigned long long)ns_chunk + 1ull;
        const unsigned int cap = (done + 32u) < last ? (done + 32u) : last;
        const unsigned int due = by_now < (unsigned long long)cap ? (unsigned int)by_now : cap;
        const unsigned int c = done + lane;
        if (c < due) {
            int i = 0;
            while (i < 3 && c >= ends[i]) ++i;
            const unsigned int prev = i > 0 ? ends[i - 1] : 0u;
            const unsigned int off = (c - prev) << 13;
            const unsigned int left = lens[i] - off;
            const unsigned int bytes = left < 8192u ? left : 8192u;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                         :: "l"(ptrs[i] + off), "r"(bytes) : "memory");
        }
        if (due > done) done = due;
        else __nanosleep(64);
    }
}
