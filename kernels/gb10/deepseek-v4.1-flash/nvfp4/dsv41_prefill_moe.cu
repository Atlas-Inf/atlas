// SPDX-License-Identifier: AGPL-3.0-only
//
// Fast prefill MoE kernels for DeepSeek-V4.1-Flash on GB10 (sm_121a):
//   1. 100% GPU expert plan (multi-band histogram, prefix scan, tile emit, scatter)
//      eliminating CPU Plan::new / Runs::new + D2H/H2D sync on L3 slabs.
//   2. 96x192x128 L3 W1W3 + fused SwiGLU -> MXFP8 (384T, 1-barrier async pipeline,
//      direct grid with early exit, coalesced SMEM-staged uint4 evict-first stores).
//   3. 128x256x128 Banded L2-resident L3 W2 (512T, 0 spills, ld.global evict-first
//      streaming for A/W2 + L2-persisting 10.67 MiB FP32 accumulator band,
//      slot-ticketed 0-ULP accumulation + shared_out add + discard.global.L2).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

static __device__ __forceinline__ unsigned int pm_pack2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned int*>(&v);
}

static __device__ __forceinline__ void pm_unpack2(unsigned int w, float& a, float& b) {
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&w);
    float2 f = __bfloat1622float2(v);
    a = f.x;
    b = f.y;
}

static __device__ __forceinline__ float pm_bf16(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// Exact DeepSeek-V4.1 SwiGLU (`dsv41_common.cuh::dsv41_swiglu_one`):
// weight * silu(min(gate, limit)) * clamp(up, -limit, limit), rounded to BF16.
static __device__ __forceinline__ float pm_swiglu_one(
    float gate, float up, float weight, float limit) {
    const float g = fminf(gate, limit);
    const float u = fminf(fmaxf(up, -limit), limit);
    const float silu = g * (1.0f / (1.0f + expf(-g)));
    return pm_bf16(weight * (silu * u));
}

static __device__ __forceinline__ unsigned char pm_fp8_scale_byte(float amax) {
    const unsigned int bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    return (unsigned char)(((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u));
}

static __device__ __forceinline__ float pm_fp8_inv_scale(unsigned char sf) {
    const int exp = (int)sf - 127;
    return __uint_as_float((unsigned int)(127 - exp) << 23);
}

static __device__ __forceinline__ unsigned short pm_cvt_f32x2_e4m3x2(float a, float b) {
    unsigned short out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

static __device__ __forceinline__ uint64_t pm_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ uint64_t pm_evict_last() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

// Note: sm_121a ptxas misallocates odd UR descriptors on `cp.async...L2::cache_hint`.
// Plain `cp.async` (without `L2::cache_hint`) is always safe; for L2-streaming reads
// we use `ld.global.L2::cache_hint.v4.u32`, which always uses even UR pairs.
static __device__ __forceinline__ void pm_cp16(unsigned int smem_addr, const void* gptr) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                 :: "r"(smem_addr), "l"(gptr) : "memory");
}

static __device__ __forceinline__ void pm_cp16_ef(
    unsigned int smem_addr, const void* gptr, uint64_t ef) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gptr), "l"(ef) : "memory");
}

static __device__ __forceinline__ void pm_red_bf16x2(void* gptr, unsigned int val) {
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;"
                 :: "l"(gptr), "r"(val) : "memory");
}

static __device__ __forceinline__ void pm_cp4(unsigned int smem_addr, const void* gptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr), "l"(gptr) : "memory");
}

static __device__ __forceinline__ void pm_cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

static __device__ __forceinline__ void pm_cp_wait0() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

static __device__ __forceinline__ uint4 pm_ld_ef_u4(const void* ptr, uint64_t ef) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(ef));
    return v;
}

struct PmScParams {
    const unsigned char* scale_code;
    const unsigned char* scale_exc;
    unsigned int code_mat_stride;
    unsigned int f_off;
};

static __device__ __forceinline__ unsigned int pm_sc_flags_off(unsigned int slab_data) {
    const unsigned int num_tiles = slab_data >> 9;
    return 16u + (((num_tiles * 4u) + 15u) & ~15u);
}

static __device__ __forceinline__ uint4 pm_sc_decode_u4(
    const unsigned char* c_mat,
    const unsigned char* scale_exc,
    unsigned int f_off,
    size_t tile_idx,
    unsigned int half16,
    const unsigned char* raw_fallback,
    uint64_t ef) {
    const unsigned int cw = __ldg(reinterpret_cast<const unsigned int*>(c_mat + 16u) + tile_idx);
    const unsigned int rw =
        (__ldg(reinterpret_cast<const unsigned int*>(c_mat + f_off) + (tile_idx >> 5)) >>
         (tile_idx & 31u)) &
        1u;
    if (rw) {
        const unsigned char* src =
            scale_exc ? (scale_exc + (size_t)cw * 32ull + (size_t)half16 * 16ull) : raw_fallback;
        return pm_ld_ef_u4(src, ef);
    }
    const unsigned int b = __ldg(reinterpret_cast<const unsigned int*>(c_mat));
    const unsigned int g0 = half16 << 2;
    return make_uint4(
        ((cw >> (g0 + 0u)) & 0x01010101u) + b,
        ((cw >> (g0 + 1u)) & 0x01010101u) + b,
        ((cw >> (g0 + 2u)) & 0x01010101u) + b,
        ((cw >> (g0 + 3u)) & 0x01010101u) + b);
}

static __device__ __forceinline__ void pm_ldmatrix_x4(unsigned int (&r)[4], unsigned int saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr));
}

template <unsigned short AID, unsigned short BID>
static __device__ __forceinline__ void pm_mma_fp4_c(
    float (&d)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
        ".f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sa), "n"(AID), "n"((unsigned short)0),
          "r"(sb), "n"(BID), "n"((unsigned short)0));
}

static __device__ __forceinline__ void pm_st_u4_pol(uint4* p, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

static __device__ __forceinline__ void pm_st_u2_pol(uint2* p, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

static __device__ __forceinline__ void pm_st_u8_pol(unsigned char* p, unsigned char v, uint64_t pol) {
    unsigned int w = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(p), "r"(w), "l"(pol) : "memory");
}

static __device__ __forceinline__ float4 pm_ld_f4_cg_pol(const float4* p, uint64_t pol) {
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ void pm_st_f4_cg_pol(float4* p, float4 v, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}

static __device__ __forceinline__ unsigned int pm_ld_acquire_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void pm_st_release_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void pm_fence_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

static __device__ __forceinline__ void pm_discard_l2_128b(void* p) {
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}

template <unsigned short V> struct PmTag { static constexpr unsigned short value = V; };

// ---------------------------------------------------------------------------
// 1. 100% GPU Expert Plan (Multi-Band Histogram + Prefix + Tile Emit + Scatter)
// ---------------------------------------------------------------------------
// Band size PM_BAND_M = 10928 tokens -> 10928 * 256 * 4 B = 10.67 MiB FP32 band
// (3 exact bands cover 32784 tokens; up to PM_MAX_BANDS = 6 covers 65568 tokens).

struct PmTile {
    unsigned int expert;
    unsigned int first;
    unsigned int count;
};

struct PmW1Work {
    unsigned int expert;
    unsigned int first;
    unsigned int count;
    unsigned int n_tile;
};

// Band size PM_BAND_M = 8320 tokens (= 128 * 65, divisible by 32, 64, 128):
//   - Four bands cover BOTH 32,768 (TP=4) and 32,784 (TP=3) (`4 * 8320 = 33280`).
//   - Keeps full NT=5 stripe output (`8320 * 1280 * 2 B = 20.3 MiB`) inside 24 MiB
//     L2 so `w2_direct_nt5` executes each stripe in 1 pass instead of 3 (3x fewer
//     `act_codes` reads and zero `scatter_band_ef` DRAM round-trip, -42 ms on 32K).
#define PM_MAX_EXPERTS 384u
#define PM_BAND_M 8320u
#define PM_MAX_BANDS 4u
// meta[48] layout:
//   [0]      = total W1W3 work items
//   [1..4]   = W2 tile counts for bands 0..3
//   [7]      = total pairs
//   [8..39]  = 32 zero-initialized W2 work counters (up to 8 stripe slots x 4 bands)
#define PM_META_WORDS 48u

static __device__ __forceinline__ unsigned int pm_warp_scan(unsigned int x) {
    const unsigned int lane = threadIdx.x & 31u;
    #pragma unroll
    for (unsigned int d = 1u; d < 32u; d <<= 1) {
        const unsigned int p = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += p;
    }
    return x;
}

static __device__ __forceinline__ unsigned int pm_block_prefix_384(
    unsigned int val, unsigned int* warp_sums, unsigned int& total_out) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int inc = pm_warp_scan(val);
    if (lane == 31u) warp_sums[warp] = inc;
    __syncthreads();
    if (warp == 0u) {
        const unsigned int s = pm_warp_scan(lane < 12u ? warp_sums[lane] : 0u);
        if (lane < 12u) warp_sums[lane] = s;
    }
    __syncthreads();
    total_out = warp_sums[11];
    return inc - val + (warp ? warp_sums[warp - 1u] : 0u);
}

// Pass 1: per-CTA shared histogram split by band (tok / PM_BAND_M).
// Grid: (96, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) dsv41_prefill_moe_hist(
    const unsigned int* __restrict__ chosen,
    unsigned int* __restrict__ counts,
    unsigned int rows,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_bands) {
    __shared__ unsigned int sh_cnt[PM_MAX_BANDS][PM_MAX_EXPERTS];
    const unsigned int tid = threadIdx.x;
    const unsigned int total_bins = num_bands * num_experts;
    for (unsigned int i = tid; i < total_bins; i += blockDim.x) {
        sh_cnt[i / num_experts][i % num_experts] = 0u;
    }
    __syncthreads();
    const unsigned int pairs = rows * top_k;
    const unsigned int band_pairs = PM_BAND_M * top_k;
    const unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int p = blockIdx.x * blockDim.x + tid; p < pairs; p += stride) {
        const unsigned int e = chosen[p];
        unsigned int b = 0u;
        while (b + 1u < num_bands && p >= (b + 1u) * band_pairs) ++b;
        atomicAdd(&sh_cnt[b][e], 1u);
    }
    __syncthreads();
    for (unsigned int i = tid; i < total_bins; i += blockDim.x) {
        const unsigned int b = i / num_experts;
        const unsigned int e = i - b * num_experts;
        const unsigned int c = sh_cnt[b][e];
        if (c) atomicAdd(counts + b * num_experts + e, c);
    }
}

// Pass 2: single 384-thread CTA exclusive scan -> cursors, W1W3 N-major work items,
// per-band W2 tile tables (`w2_tiles + b * w2_tile_stride`), and resets `counts` + `meta[8..31]`.
// Grid: (1, 1, 1), Block: (384, 1, 1).
extern "C" __global__ void __launch_bounds__(384) dsv41_prefill_moe_prefix(
    unsigned int* __restrict__ counts,
    unsigned int* __restrict__ cursors,
    PmW1Work* __restrict__ w1_work,
    PmTile* __restrict__ w2_tiles,
    unsigned int* __restrict__ meta,
    unsigned int num_experts,
    unsigned int w1_n_tiles,
    unsigned int num_bands,
    unsigned int w2_tile_stride) {
    __shared__ unsigned int wsums[12];
    const unsigned int e = threadIdx.x;
    unsigned int c[PM_MAX_BANDS];
    unsigned int ct = 0u;
    #pragma unroll
    for (unsigned int b = 0u; b < PM_MAX_BANDS; ++b) {
        unsigned int v = (e < num_experts && b < num_bands) ? counts[b * num_experts + e] : 0u;
        c[b] = v;
        ct += v;
        if (e < num_experts && b < num_bands) counts[b * num_experts + e] = 0u;
    }

    unsigned int total_pairs = 0u;
    const unsigned int start = pm_block_prefix_384(ct, wsums, total_pairs);
    unsigned int pref = start;
    #pragma unroll
    for (unsigned int b = 0u; b < PM_MAX_BANDS; ++b) {
        if (e < num_experts && b < num_bands) cursors[b * num_experts + e] = pref;
        pref += c[b];
    }

    // W1W3 work items: M_TILE=96 across full [start .. start+ct), expert-local N-major.
    const unsigned int w1_m_tiles = (ct + 95u) / 96u;
    const unsigned int my_w1_items = w1_m_tiles * w1_n_tiles;
    unsigned int total_w1 = 0u;
    const unsigned int w1_off = pm_block_prefix_384(my_w1_items, wsums, total_w1);
    if (e < num_experts && ct > 0u) {
        unsigned int out_i = w1_off;
        for (unsigned int nt = 0u; nt < w1_n_tiles; ++nt) {
            for (unsigned int m = 0u; m < ct; m += 96u) {
                const unsigned int rem = ct - m;
                w1_work[out_i++] = {e, start + m, rem < 96u ? rem : 96u, nt};
            }
        }
    }

    // Per-band W2 tiles: M_TILE=128 across each band's contiguous slice in [start .. start+ct).
    unsigned int b_start = start;
    for (unsigned int b = 0u; b < num_bands; ++b) {
        const unsigned int cb = c[b];
        const unsigned int bt = (cb + 127u) >> 7;
        unsigned int total_b = 0u;
        const unsigned int b_off = pm_block_prefix_384(bt, wsums, total_b);
        if (e < num_experts && cb > 0u) {
            PmTile* dst = w2_tiles + (size_t)b * w2_tile_stride;
            unsigned int out_i = b_off;
            for (unsigned int m = 0u; m < cb; m += 128u) {
                const unsigned int rem = cb - m;
                dst[out_i++] = {e, b_start + m, rem < 128u ? rem : 128u};
            }
        }
        if (e == 0u) meta[1u + b] = total_b;
        b_start += cb;
    }

    if (e == 0u) {
        meta[0] = total_w1;
        for (unsigned int b = num_bands; b < PM_MAX_BANDS; ++b) meta[1u + b] = 0u;
        meta[7] = total_pairs;
        for (unsigned int i = 8u; i < PM_META_WORDS; ++i) meta[i] = 0u;
    }
}

// Pass 3: scatter (row, slot, routing weight) into expert-ordered [Band 0 | Band 1 | ...] buffers.
// Grid: (96, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) dsv41_prefill_moe_scatter(
    const unsigned int* __restrict__ chosen,
    const float* __restrict__ weights,
    unsigned int* __restrict__ cursors,
    int* __restrict__ row_of,
    unsigned char* __restrict__ slot_of,
    float* __restrict__ sorted_weights,
    unsigned int rows,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_bands) {
    const unsigned int pairs = rows * top_k;
    const unsigned int band_pairs = PM_BAND_M * top_k;
    const unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += stride) {
        const unsigned int e = chosen[p];
        unsigned int b = 0u;
        while (b + 1u < num_bands && p >= (b + 1u) * band_pairs) ++b;
        const unsigned int pos = atomicAdd(cursors + b * num_experts + e, 1u);
        const unsigned int row = p / top_k;
        const unsigned int slot = p - row * top_k;
        row_of[pos] = (int)row;
        slot_of[pos] = (unsigned char)slot;
        sorted_weights[pos] = weights[p];
    }
}

// ---------------------------------------------------------------------------
// 2. Wave 2: 96x192x128 L3 Prefill W1W3 + Coalesced SwiGLU -> MXFP8
// ---------------------------------------------------------------------------
// 384 threads (12 warps = 2 M-warps x 6 N-warps), __maxnreg__(168).
// Direct grid <<<max_w1_work, 384, 78336>>> (early exit on wid >= meta[0], zero D2H sync!).
// 1-barrier async double-buffered K-loop, sequential uint2 weight loads, SMEM-staged
// coalesced uint4 evict-first epilogue.

#define W1_M_TILE 96u
#define W1_N_TILE 192u
#define W1_K_STEP 128u
#define W1_A_STAGE (W1_M_TILE * W1_K_STEP)          // 12,288 B
#define W1_B_STAGE (12u * 1024u)                    // 12,288 B
#define W1_SFA_STAGE (W1_M_TILE * 4u)               //    384 B
#define W1_SFB_STAGE (12u * 64u)                    //    768 B
#define W1_OFF_A 0u
#define W1_OFF_W1 (W1_OFF_A + 2u * W1_A_STAGE)      // 24,576 B
#define W1_OFF_W3 (W1_OFF_W1 + 2u * W1_B_STAGE)     // 49,152 B
#define W1_OFF_SFA (W1_OFF_W3 + 2u * W1_B_STAGE)    // 73,728 B
#define W1_OFF_SF1 (W1_OFF_SFA + 2u * W1_SFA_STAGE) // 74,496 B
#define W1_OFF_SF3 (W1_OFF_SF1 + 2u * W1_SFB_STAGE) // 76,032 B
#define W1_OFF_ROW (W1_OFF_SF3 + 2u * W1_SFB_STAGE) // 77,568 B
#define W1_OFF_WT (W1_OFF_ROW + W1_M_TILE * 4u)     // 77,952 B
// Total = 78,336 B. Epilogue reuses [0 .. 18,432) as sm_out[96][192] E4M3.

static __device__ __forceinline__ uint2 pm_ld_smem_u2(unsigned int saddr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(saddr));
    return v;
}

static __device__ __forceinline__ uint4 pm_ld_smem_u4(unsigned int saddr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(saddr));
    return v;
}

static __device__ __forceinline__ unsigned int pm_ld_smem_u32(unsigned int saddr) {
    unsigned int v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(saddr));
    return v;
}

template <unsigned short K32_LO, unsigned short K32_HI>
static __device__ __forceinline__ void w1w3_compute_kp(
    float (&acc1)[3][4][4], float (&acc3)[3][4][4],
    unsigned int a_st, unsigned int w1_st, unsigned int w3_st,
    unsigned int sf1_sm, unsigned int sf3_sm,
    unsigned int sa0, unsigned int sa1, unsigned int sa2,
    unsigned int wm, unsigned int lane, unsigned int g) {
    constexpr unsigned int KP_SUB = K32_LO >> 1;
    const unsigned int a_lane_r = lane & 15u, a_lane_c = lane >> 4;
    const unsigned int sf_off = (KP_SUB * 8u + g) * 4u;
    const unsigned int r0 = wm + 0u + a_lane_r;
    const unsigned int r1 = wm + 16u + a_lane_r;
    const unsigned int r2 = wm + 32u + a_lane_r;
    const unsigned int w_off = KP_SUB * 512u + lane * 16u;

    auto do_half = [&](auto k32_tag, unsigned int wi_bytes) {
        constexpr unsigned short K32 = decltype(k32_tag)::value;
        constexpr unsigned short B0 = (K32 & 1) ? 2 : 0;
        constexpr unsigned short B1 = (K32 & 1) ? 3 : 1;
        const unsigned int off0 = w_off + wi_bytes;
        const unsigned int sb1_0 = pm_ld_smem_u32(sf1_sm + sf_off);
        const unsigned int sb3_0 = pm_ld_smem_u32(sf3_sm + sf_off);
        const unsigned int sb1_1 = pm_ld_smem_u32(sf1_sm + 64u + sf_off);
        const unsigned int sb3_1 = pm_ld_smem_u32(sf3_sm + 64u + sf_off);
        const uint2 w1a = pm_ld_smem_u2(w1_st + off0);
        const uint2 w3a = pm_ld_smem_u2(w3_st + off0);
        const uint2 w1b = pm_ld_smem_u2(w1_st + 1024u + off0);
        const uint2 w3b = pm_ld_smem_u2(w3_st + 1024u + off0);

        auto do_m = [&](int mi, unsigned int rr, unsigned int sa) {
            unsigned int a[4];
            pm_ldmatrix_x4(a, a_st + rr * 128u + (((K32 * 2u + a_lane_c) ^ (rr & 7u)) << 4));
            pm_mma_fp4_c<K32, B0>(
                acc1[mi][0], a, (w1a.x & 0x0F0F0F0Fu) << 2, (w1a.x & 0xF0F0F0F0u) >> 2, sa, sb1_0);
            pm_mma_fp4_c<K32, B1>(
                acc1[mi][1], a, (w1a.y & 0x0F0F0F0Fu) << 2, (w1a.y & 0xF0F0F0F0u) >> 2, sa, sb1_0);
            pm_mma_fp4_c<K32, B0>(
                acc3[mi][0], a, (w3a.x & 0x0F0F0F0Fu) << 2, (w3a.x & 0xF0F0F0F0u) >> 2, sa, sb3_0);
            pm_mma_fp4_c<K32, B1>(
                acc3[mi][1], a, (w3a.y & 0x0F0F0F0Fu) << 2, (w3a.y & 0xF0F0F0F0u) >> 2, sa, sb3_0);
            pm_mma_fp4_c<K32, B0>(
                acc1[mi][2], a, (w1b.x & 0x0F0F0F0Fu) << 2, (w1b.x & 0xF0F0F0F0u) >> 2, sa, sb1_1);
            pm_mma_fp4_c<K32, B1>(
                acc1[mi][3], a, (w1b.y & 0x0F0F0F0Fu) << 2, (w1b.y & 0xF0F0F0F0u) >> 2, sa, sb1_1);
            pm_mma_fp4_c<K32, B0>(
                acc3[mi][2], a, (w3b.x & 0x0F0F0F0Fu) << 2, (w3b.x & 0xF0F0F0F0u) >> 2, sa, sb3_1);
            pm_mma_fp4_c<K32, B1>(
                acc3[mi][3], a, (w3b.y & 0x0F0F0F0Fu) << 2, (w3b.y & 0xF0F0F0F0u) >> 2, sa, sb3_1);
        };
        do_m(0, r0, sa0);
        do_m(1, r1, sa1);
        do_m(2, r2, sa2);
    };
    do_half(PmTag<K32_LO>{}, 0u);
    do_half(PmTag<K32_HI>{}, 8u);
}

template <bool W_EF>
static __device__ __forceinline__ void dsv41_mxg_w1w3_96x192_impl(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ sfa,
    const int* __restrict__ row_of,
    const float* __restrict__ sorted_weights,
    const unsigned char* __restrict__ slab,
    const PmW1Work* __restrict__ work_items,
    const unsigned int* __restrict__ meta,
    unsigned char* __restrict__ act_codes,
    unsigned char* __restrict__ act_sf,
    unsigned long long slab_stride,
    unsigned int w1_data_off,
    unsigned int w3_data_off,
    unsigned int w1_sf_off,
    unsigned int w3_sf_off,
    unsigned int part_rows,
    unsigned int K,
    float act_limit,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    const unsigned int wid = blockIdx.x;
    if (wid >= meta[0]) return;

    const PmW1Work wk = work_items[wid];
    const unsigned int nt = wk.n_tile;
    const unsigned int count = wk.count;
    const unsigned int col_base = nt * W1_N_TILE;
    const unsigned int n16_base = col_base >> 4;
    const unsigned int n16_valid =
        (col_base < part_rows) ? min(12u, (part_rows - col_base) >> 4) : 0u;

    extern __shared__ __align__(16) unsigned char sm_w1[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm_w1);
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp / 6u;
    const unsigned int nw = warp % 6u;
    const unsigned int wm = mw * 48u;
    const unsigned int n_kp = K >> 6;
    const unsigned int sb_k = K >> 5;
    const unsigned int n_steps = K >> 7;

    unsigned int* sm_row = reinterpret_cast<unsigned int*>(sm_w1 + W1_OFF_ROW);
    float* sm_wt = reinterpret_cast<float*>(sm_w1 + W1_OFF_WT);
    __shared__ PmScParams sm_sc;
    __shared__ unsigned int sm_sc_meta[4]; // [expert, n16_base, n_kp, n16_valid]
    __shared__ unsigned int sm_sc_b[2];    // [base_w1, base_w3]
    __shared__ unsigned int sm_cf[2][96];  // 2-stage async prefetch of compact cw/fw
    __shared__ const unsigned char* sm_expert;
    const unsigned int sm_cf_at = (unsigned int)__cvta_generic_to_shared(&sm_cf[0][0]);

    if (tid == 0u) {
        sm_sc = {scale_code, scale_exc, code_mat_stride, pm_sc_flags_off(slab_data)};
        sm_sc_meta[0] = wk.expert;
        sm_sc_meta[1] = n16_base;
        sm_sc_meta[2] = n_kp;
        sm_sc_meta[3] = n16_valid;
        sm_expert = slab + (size_t)wk.expert * slab_stride;
        if (scale_code != nullptr) {
            const unsigned char* c0 =
                scale_code + (size_t)(wk.expert * 3u + 0u) * code_mat_stride;
            const unsigned char* c1 =
                scale_code + (size_t)(wk.expert * 3u + 1u) * code_mat_stride;
            sm_sc_b[0] = __ldg(reinterpret_cast<const unsigned int*>(c0));
            sm_sc_b[1] = __ldg(reinterpret_cast<const unsigned int*>(c1));
        }
    }
    if (tid < W1_M_TILE) {
        if (tid < count) {
            const unsigned int p = wk.first + tid;
            sm_row[tid] = (unsigned int)row_of[p];
            sm_wt[tid] = sorted_weights ? sorted_weights[p] : 1.0f;
        } else {
            sm_row[tid] = 0u;
            sm_wt[tid] = 0.0f;
            uint4* z0 = reinterpret_cast<uint4*>(sm_w1 + W1_OFF_A + tid * 128u);
            uint4* z1 = reinterpret_cast<uint4*>(sm_w1 + W1_OFF_A + W1_A_STAGE + tid * 128u);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                z0[u] = make_uint4(0u, 0u, 0u, 0u);
                z1[u] = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<unsigned int*>(sm_w1 + W1_OFF_SFA + tid * 4u) = 0x7F7F7F7Fu;
            *reinterpret_cast<unsigned int*>(sm_w1 + W1_OFF_SFA + W1_SFA_STAGE + tid * 4u) = 0x7F7F7F7Fu;
        }
    }
    __syncthreads();

    // Recompute GMEM pointers from SMEM inside issue_aw to keep persistent
    // register pressure well below the 168-reg ceiling (-54 ms TP=3, -46 ms TP=4).
    auto issue_cf = [&](unsigned int cf_st, unsigned int ks_step) {
        if (tid < 96u || tid >= 192u) return;
        const unsigned char* sc = sm_sc.scale_code;
        if (sc == nullptr) return;
        const unsigned int is3 = (tid >= 144u) ? 1u : 0u;
        const unsigned int u = is3 ? (tid - 144u) : (tid - 96u);
        const unsigned int ln = u >> 2, v = u & 3u;
        if (ln >= sm_sc_meta[3]) return;
        const unsigned char* cmat =
            sc + (size_t)(sm_sc_meta[0] * 3u + is3) * sm_sc.code_mat_stride;
        const size_t tidx =
            (size_t)(sm_sc_meta[1] + ln) * sm_sc_meta[2] + (v >> 1) + (ks_step << 1);
        const unsigned char* gptr = ((v & 1u) == 0u)
            ? (cmat + 16u + tidx * 4ull)
            : (cmat + sm_sc.f_off + (tidx >> 5) * 4ull);
        pm_cp4(sm_cf_at + (cf_st * 96u + (tid - 96u)) * 4u, gptr);
    };

    auto apply_cf_to_sf = [&](unsigned int sf_st, unsigned int cf_st, unsigned int ks_step) {
        if (tid < 96u || tid >= 192u) return;
        const unsigned char* sc = sm_sc.scale_code;
        if (sc == nullptr) return;
        const unsigned int is3 = (tid >= 144u) ? 1u : 0u;
        const unsigned int u = is3 ? (tid - 144u) : (tid - 96u);
        const unsigned int ln = u >> 2, v = u & 3u;
        const bool ok = (ln < sm_sc_meta[3]);
        const unsigned int my_word = ok ? sm_cf[cf_st][tid - 96u] : 0u;
        const unsigned int peer_word = __shfl_xor_sync(0xffffffffu, my_word, 1);
        if (!ok) return;
        const unsigned int half16 = v & 1u;
        const unsigned int cw = half16 ? peer_word : my_word;
        const unsigned int fw = half16 ? my_word : peer_word;
        const size_t tidx =
            (size_t)(sm_sc_meta[1] + ln) * sm_sc_meta[2] + (v >> 1) + (ks_step << 1);
        const unsigned int sc_sm = (is3 ? W1_OFF_SF3 : W1_OFF_SF1) + (u << 4);
        if ((fw >> (tidx & 31u)) & 1u) {
            const unsigned char* exc = sm_sc.scale_exc;
            const unsigned char* src = exc
                ? (exc + (size_t)cw * 32ull + (size_t)half16 * 16ull)
                : (sm_expert + (is3 ? w3_sf_off : w1_sf_off)
                   + (size_t)(sm_sc_meta[1] + ln) * sm_sc_meta[2] * 32ull
                   + (v << 4) + (size_t)(ks_step << 1) * 32ull);
            pm_cp16(sm_at + sc_sm + sf_st * W1_SFB_STAGE, src);
        } else {
            const unsigned int b = sm_sc_b[is3];
            const unsigned int g0 = half16 << 2;
            *reinterpret_cast<uint4*>(sm_w1 + sc_sm + sf_st * W1_SFB_STAGE) = make_uint4(
                ((cw >> (g0 + 0u)) & 0x01010101u) + b,
                ((cw >> (g0 + 1u)) & 0x01010101u) + b,
                ((cw >> (g0 + 2u)) & 0x01010101u) + b,
                ((cw >> (g0 + 3u)) & 0x01010101u) + b);
        }
    };

    const uint64_t ef = pm_evict_first();
    auto issue_aw = [&](unsigned int st, unsigned int ks) {
        const unsigned int a_dst = sm_at + W1_OFF_A + st * W1_A_STAGE;
        const unsigned int k_off = ks << 7;
        const unsigned int a_mr0 = tid >> 3, a_c = tid & 7u, a_mr1 = a_mr0 + 48u;
        if (a_mr0 < count) {
            pm_cp16(
                a_dst + a_mr0 * 128u + ((a_c ^ (a_mr0 & 7u)) << 4),
                codes + (size_t)sm_row[a_mr0] * K + k_off + (a_c << 4));
        }
        if (a_mr1 < count) {
            pm_cp16(
                a_dst + a_mr1 * 128u + ((a_c ^ (a_mr1 & 7u)) << 4),
                codes + (size_t)sm_row[a_mr1] * K + k_off + (a_c << 4));
        }
        const unsigned int b_ln0 = tid >> 6, b_off = tid & 63u, b_ln1 = b_ln0 + 6u;
        const size_t ln_st = (size_t)sm_sc_meta[2] * 512ull;
        const size_t wk_off = (size_t)(ks << 1) * 512ull + (b_off << 4);
        const unsigned char* ex = sm_expert;
        const unsigned int w1_dst = sm_at + W1_OFF_W1 + st * W1_B_STAGE;
        const unsigned int w3_dst = sm_at + W1_OFF_W3 + st * W1_B_STAGE;
        if (b_ln0 < sm_sc_meta[3]) {
            const size_t row_off = (size_t)(sm_sc_meta[1] + b_ln0) * ln_st + wk_off;
            if constexpr (W_EF) {
                pm_cp16_ef(w1_dst + b_ln0 * 1024u + (b_off << 4), ex + w1_data_off + row_off, ef);
                pm_cp16_ef(w3_dst + b_ln0 * 1024u + (b_off << 4), ex + w3_data_off + row_off, ef);
            } else {
                pm_cp16(w1_dst + b_ln0 * 1024u + (b_off << 4), ex + w1_data_off + row_off);
                pm_cp16(w3_dst + b_ln0 * 1024u + (b_off << 4), ex + w3_data_off + row_off);
            }
        }
        if (b_ln1 < sm_sc_meta[3]) {
            const size_t row_off = (size_t)(sm_sc_meta[1] + b_ln1) * ln_st + wk_off;
            if constexpr (W_EF) {
                pm_cp16_ef(w1_dst + b_ln1 * 1024u + (b_off << 4), ex + w1_data_off + row_off, ef);
                pm_cp16_ef(w3_dst + b_ln1 * 1024u + (b_off << 4), ex + w3_data_off + row_off, ef);
            } else {
                pm_cp16(w1_dst + b_ln1 * 1024u + (b_off << 4), ex + w1_data_off + row_off);
                pm_cp16(w3_dst + b_ln1 * 1024u + (b_off << 4), ex + w3_data_off + row_off);
            }
        }
        if (tid < count) {
            pm_cp4(
                sm_at + W1_OFF_SFA + tid * 4u + st * W1_SFA_STAGE,
                sfa + (size_t)sm_row[tid] * sb_k + (ks << 2));
        } else if (tid >= 96u && tid < 192u && sm_sc.scale_code == nullptr) {
            const unsigned int is3 = (tid >= 144u) ? 1u : 0u;
            const unsigned int u = is3 ? (tid - 144u) : (tid - 96u);
            const unsigned int ln = u >> 2, v = u & 3u;
            if (ln < sm_sc_meta[3]) {
                const unsigned char* src = ex + (is3 ? w3_sf_off : w1_sf_off)
                    + (size_t)(sm_sc_meta[1] + ln) * sm_sc_meta[2] * 32ull
                    + (v << 4) + (size_t)(ks << 1) * 32ull;
                const unsigned int sc_sm = (is3 ? W1_OFF_SF3 : W1_OFF_SF1) + (u << 4);
                if constexpr (W_EF) {
                    pm_cp16_ef(sm_at + sc_sm + st * W1_SFB_STAGE, src, ef);
                } else {
                    pm_cp16(sm_at + sc_sm + st * W1_SFB_STAGE, src);
                }
            }
        }
    };

    float acc1[3][4][4];
    float acc3[3][4][4];
    #pragma unroll
    for (int mi = 0; mi < 3; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc1[mi][ni][q] = 0.0f;
                acc3[mi][ni][q] = 0.0f;
            }

    const unsigned int m_here = (count > wm) ? (count - wm) : 0u;
    const unsigned int m_sub_act = min(3u, (m_here + 15u) >> 4);
    const bool warp_active = (m_sub_act > 0u) && ((nw * 2u) < n16_valid);

    issue_aw(0u, 0u);
    issue_cf(0u, 0u);
    if (1u < n_steps) issue_cf(1u, 1u);
    pm_cp_commit();
    pm_cp_wait0();
    if (sm_sc.scale_code != nullptr) {
        apply_cf_to_sf(0u, 0u, 0u);
        pm_cp_commit();
        pm_cp_wait0();
    }
    __syncthreads();
    unsigned int cur = 0u;
    #pragma unroll 1
    for (unsigned int ks = 0u; ks < n_steps; ++ks) {
        const unsigned int nxt = cur ^ 1u;
        if (ks + 1u < n_steps) {
            issue_aw(nxt, ks + 1u);
            apply_cf_to_sf(nxt, nxt, ks + 1u);
            if (ks + 2u < n_steps) issue_cf(cur, ks + 2u);
            pm_cp_commit();
        }
        if (warp_active) {
            const unsigned int a_st = sm_at + W1_OFF_A + cur * W1_A_STAGE;
            const unsigned int w1_st = sm_at + W1_OFF_W1 + cur * W1_B_STAGE + nw * 2048u;
            const unsigned int w3_st = sm_at + W1_OFF_W3 + cur * W1_B_STAGE + nw * 2048u;
            const unsigned int sfa_sm = sm_at + W1_OFF_SFA + cur * W1_SFA_STAGE;
            const unsigned int sf1_sm = sm_at + W1_OFF_SF1 + cur * W1_SFB_STAGE + nw * 128u;
            const unsigned int sf3_sm = sm_at + W1_OFF_SF3 + cur * W1_SFB_STAGE + nw * 128u;
            const unsigned int as_off = g + 8u * (t & 1u);
            const unsigned int sa0 = pm_ld_smem_u32(sfa_sm + (wm + 0u + as_off) * 4u);
            const unsigned int sa1 = pm_ld_smem_u32(sfa_sm + (wm + 16u + as_off) * 4u);
            const unsigned int sa2 = pm_ld_smem_u32(sfa_sm + (wm + 32u + as_off) * 4u);
            w1w3_compute_kp<0, 1>(acc1, acc3, a_st, w1_st, w3_st, sf1_sm, sf3_sm,
                                  sa0, sa1, sa2, wm, lane, g);
            w1w3_compute_kp<2, 3>(acc1, acc3, a_st, w1_st, w3_st, sf1_sm, sf3_sm,
                                  sa0, sa1, sa2, wm, lane, g);
        }
        cur = nxt;
        if (ks + 1u < n_steps) {
            pm_cp_wait0();
            __syncthreads();
        }
    }
    __syncthreads();
    if (warp_active) {
        const unsigned int out_blk = (col_base + nw * 32u) >> 5;
        const unsigned int act_sb = part_rows >> 5;
        auto stage_row = [&](unsigned int r_loc, int mi, int half) {
            const bool valid = (r_loc < count);
            const float wt = valid ? sm_wt[r_loc] : 0.0f;
            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float g0 = acc1[mi][ni][half * 2 + 0], g1 = acc1[mi][ni][half * 2 + 1];
                const float u0 = acc3[mi][ni][half * 2 + 0], u1 = acc3[mi][ni][half * 2 + 1];
                v[2 * ni] = pm_swiglu_one(pm_bf16(g0), pm_bf16(u0), wt, act_limit);
                v[2 * ni + 1] = pm_swiglu_one(pm_bf16(g1), pm_bf16(u1), wt, act_limit);
                amax = fmaxf(amax, fmaxf(fabsf(v[2 * ni]), fabsf(v[2 * ni + 1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (!valid) return;
            const unsigned char sf_byte = pm_fp8_scale_byte(amax);
            const float inv_s = pm_fp8_inv_scale(sf_byte);
            unsigned short* dst =
                reinterpret_cast<unsigned short*>(sm_w1 + r_loc * W1_N_TILE + nw * 32u);
            dst[0u + t] = pm_cvt_f32x2_e4m3x2(v[0] * inv_s, v[1] * inv_s);
            dst[4u + t] = pm_cvt_f32x2_e4m3x2(v[2] * inv_s, v[3] * inv_s);
            dst[8u + t] = pm_cvt_f32x2_e4m3x2(v[4] * inv_s, v[5] * inv_s);
            dst[12u + t] = pm_cvt_f32x2_e4m3x2(v[6] * inv_s, v[7] * inv_s);
            if (t == 0u) {
                pm_st_u8_pol(act_sf + ((size_t)wk.first + r_loc) * act_sb + out_blk, sf_byte, ef);
            }
        };
        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) if ((unsigned int)mi < m_sub_act) {
            const unsigned int r0 = wm + (unsigned int)mi * 16u + g;
            stage_row(r0, mi, 0);
            stage_row(r0 + 8u, mi, 1);
        }
    }
    __syncthreads();
    const unsigned int tot_u4 = count * n16_valid;
    for (unsigned int u = tid; u < tot_u4; u += 384u) {
        const unsigned int mr = u / n16_valid;
        const unsigned int c16 = u - mr * n16_valid;
        reinterpret_cast<uint4*>(
            act_codes + ((size_t)wk.first + mr) * part_rows + col_base)[c16] =
            reinterpret_cast<const uint4*>(sm_w1 + mr * W1_N_TILE)[c16];
    }
}

extern "C" __global__ __maxnreg__(168) void dsv41_mxg_w1w3_96x192(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ sfa,
    const int* __restrict__ row_of,
    const float* __restrict__ sorted_weights,
    const unsigned char* __restrict__ slab,
    const PmW1Work* __restrict__ work_items,
    const unsigned int* __restrict__ meta,
    unsigned char* __restrict__ act_codes,
    unsigned char* __restrict__ act_sf,
    unsigned long long slab_stride,
    unsigned int w1_data_off,
    unsigned int w3_data_off,
    unsigned int w1_sf_off,
    unsigned int w3_sf_off,
    unsigned int part_rows,
    unsigned int K,
    float act_limit,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w1w3_96x192_impl<false>(
        codes, sfa, row_of, sorted_weights, slab, work_items, meta,
        act_codes, act_sf, slab_stride, w1_data_off, w3_data_off,
        w1_sf_off, w3_sf_off, part_rows, K, act_limit,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

// Weight-evict-first variant for `rows <= 4096` (e.g. C=8 `prefill_multi`
// M=1192): each expert has ~1 tile so W1/W3 is never reused, while evicting W
// keeps `codes` (6 MiB, reused 6x) 100% L2-resident (-61 ms TP=4, -75 ms TP=3).
extern "C" __global__ __maxnreg__(168) void dsv41_mxg_w1w3_96x192_ef(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ sfa,
    const int* __restrict__ row_of,
    const float* __restrict__ sorted_weights,
    const unsigned char* __restrict__ slab,
    const PmW1Work* __restrict__ work_items,
    const unsigned int* __restrict__ meta,
    unsigned char* __restrict__ act_codes,
    unsigned char* __restrict__ act_sf,
    unsigned long long slab_stride,
    unsigned int w1_data_off,
    unsigned int w3_data_off,
    unsigned int w1_sf_off,
    unsigned int w3_sf_off,
    unsigned int part_rows,
    unsigned int K,
    float act_limit,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w1w3_96x192_impl<true>(
        codes, sfa, row_of, sorted_weights, slab, work_items, meta,
        act_codes, act_sf, slab_stride, w1_data_off, w3_data_off,
        w1_sf_off, w3_sf_off, part_rows, K, act_limit,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

// ---------------------------------------------------------------------------
// 3. Wave 1: Banded L2-Resident 128x256x128 L3 W2 (Zero `pair_out`, 0-ULP!)
// ---------------------------------------------------------------------------
// 512 threads (16 warps = 2 M-warps x 8 N-warps), __maxnreg__(128) -> 1 CTA/SM,
// 0 bytes stack frame, 0 spills! Streaming L2::evict_first loads for A and W2
// preserve the 10.67 MiB persisting L2 accumulator band; unrolled 5-step K-loop;
// slot-ticketed 0-ULP FP32 accumulation + shared_out add + discard.global.L2.
// Dynamic SMEM: 73,728 B (<= 99 KiB). Grid: (48, 1, 1), Block: (512, 1, 1).

#define W2_M_TILE 128u
#define W2_N_TILE 256u
#define W2_A_STAGE (W2_M_TILE * 128u)                 // 16,384 B
#define W2_B_STAGE (16u * 1024u)                      // 16,384 B
#define W2_OFF_A 0u
#define W2_OFF_B (W2_OFF_A + 2u * W2_A_STAGE)         // 32,768 B
#define W2_OFF_SFA (W2_OFF_B + 2u * W2_B_STAGE)       // 65,536 B
// Per-K layout (`W2_K = 576` -> 73,728 B; `W2_K = 768` -> 75,776 B, <= 99 KiB).

static __device__ __forceinline__ unsigned int w2_out_vec(unsigned int row, unsigned int vec) {
    return vec ^ ((row & 3u) << 1);
}

template <unsigned short K32_LO, unsigned short K32_HI, unsigned int N_KP>
static __device__ __forceinline__ void w2_compute_kp(
    float (&acc)[4][4][4], unsigned int a_st, unsigned int b_st,
    const unsigned int* sm_sfb, unsigned int sa0, unsigned int sa1,
    unsigned int sa2, unsigned int sa3, unsigned int wm, unsigned int nw,
    unsigned int ks, unsigned int lane, unsigned int g) {
    constexpr unsigned int KP_SUB = K32_LO >> 1;
    const unsigned int a_lane_r = lane & 15u, a_lane_c = lane >> 4;
    const unsigned int kp = ks * 2u + KP_SUB;
    const uint4 wc0 = pm_ld_smem_u4(b_st + KP_SUB * 512u + lane * 16u);
    const uint4 wc1 = pm_ld_smem_u4(b_st + 1024u + KP_SUB * 512u + lane * 16u);
    const unsigned int sb0 = sm_sfb[((nw * 2u) * N_KP + kp) * 8u + g];
    const unsigned int sb1 = sm_sfb[((nw * 2u + 1u) * N_KP + kp) * 8u + g];

    const unsigned int r0 = wm + 0u + a_lane_r;
    const unsigned int r1 = wm + 16u + a_lane_r;
    const unsigned int r2 = wm + 32u + a_lane_r;
    const unsigned int r3 = wm + 48u + a_lane_r;

    {
        unsigned int a0[4], a1[4], a2[4], a3[4];
        pm_ldmatrix_x4(a0, a_st + r0 * 128u + (((K32_LO * 2u + a_lane_c) ^ (r0 & 7u)) << 4));
        pm_ldmatrix_x4(a1, a_st + r1 * 128u + (((K32_LO * 2u + a_lane_c) ^ (r1 & 7u)) << 4));
        pm_ldmatrix_x4(a2, a_st + r2 * 128u + (((K32_LO * 2u + a_lane_c) ^ (r2 & 7u)) << 4));
        pm_ldmatrix_x4(a3, a_st + r3 * 128u + (((K32_LO * 2u + a_lane_c) ^ (r3 & 7u)) << 4));
        auto step_col = [&](int ni, unsigned int w, unsigned int sb, auto bid) {
            constexpr unsigned short BID = decltype(bid)::value;
            const unsigned int blo = (w & 0x0F0F0F0Fu) << 2;
            const unsigned int bhi = (w & 0xF0F0F0F0u) >> 2;
            pm_mma_fp4_c<K32_LO, BID>(acc[0][ni], a0, blo, bhi, sa0, sb);
            pm_mma_fp4_c<K32_LO, BID>(acc[1][ni], a1, blo, bhi, sa1, sb);
            pm_mma_fp4_c<K32_LO, BID>(acc[2][ni], a2, blo, bhi, sa2, sb);
            pm_mma_fp4_c<K32_LO, BID>(acc[3][ni], a3, blo, bhi, sa3, sb);
        };
        step_col(0, wc0.x, sb0, PmTag<0>{});
        step_col(1, wc0.y, sb0, PmTag<1>{});
        step_col(2, wc1.x, sb1, PmTag<0>{});
        step_col(3, wc1.y, sb1, PmTag<1>{});
    }
    {
        unsigned int a0[4], a1[4], a2[4], a3[4];
        pm_ldmatrix_x4(a0, a_st + r0 * 128u + (((K32_HI * 2u + a_lane_c) ^ (r0 & 7u)) << 4));
        pm_ldmatrix_x4(a1, a_st + r1 * 128u + (((K32_HI * 2u + a_lane_c) ^ (r1 & 7u)) << 4));
        pm_ldmatrix_x4(a2, a_st + r2 * 128u + (((K32_HI * 2u + a_lane_c) ^ (r2 & 7u)) << 4));
        pm_ldmatrix_x4(a3, a_st + r3 * 128u + (((K32_HI * 2u + a_lane_c) ^ (r3 & 7u)) << 4));
        auto step_col = [&](int ni, unsigned int w, unsigned int sb, auto bid) {
            constexpr unsigned short BID = decltype(bid)::value;
            const unsigned int blo = (w & 0x0F0F0F0Fu) << 2;
            const unsigned int bhi = (w & 0xF0F0F0F0u) >> 2;
            pm_mma_fp4_c<K32_HI, BID>(acc[0][ni], a0, blo, bhi, sa0, sb);
            pm_mma_fp4_c<K32_HI, BID>(acc[1][ni], a1, blo, bhi, sa1, sb);
            pm_mma_fp4_c<K32_HI, BID>(acc[2][ni], a2, blo, bhi, sa2, sb);
            pm_mma_fp4_c<K32_HI, BID>(acc[3][ni], a3, blo, bhi, sa3, sb);
        };
        step_col(0, wc0.z, sb0, PmTag<2>{});
        step_col(1, wc0.w, sb0, PmTag<3>{});
        step_col(2, wc1.z, sb1, PmTag<2>{});
        step_col(3, wc1.w, sb1, PmTag<3>{});
    }
}

template <unsigned int W2_K>
static __device__ __forceinline__ void dsv41_mxg_w2_banded_impl(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slot_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    unsigned int* __restrict__ work_ctr,
    const __nv_bfloat16* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    unsigned int* __restrict__ ticket_band,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int nt_count,
    unsigned int tok_base,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int accumulate,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    constexpr unsigned int K_BLKS = W2_K / 32u;
    constexpr unsigned int N_KP = W2_K / 64u;
    constexpr unsigned int K_STEPS = (W2_K + 127u) / 128u;
    constexpr bool HAS_HALF = (W2_K & 127u) != 0u;
    constexpr unsigned int SFB_VECS = 32u * N_KP;
    constexpr unsigned int OFF_SFB = W2_OFF_SFA + K_STEPS * W2_M_TILE * 4u;
    constexpr unsigned int OFF_TOK = OFF_SFB + 16u * N_KP * 32u;
    constexpr unsigned int OFF_SLT = OFF_TOK + W2_M_TILE * 4u;

    extern __shared__ __align__(16) unsigned char sm_w2[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm_w2);
    __shared__ unsigned int sm_tile_id;
    __shared__ PmScParams sm_sc;

    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        sm_sc = {scale_code, scale_exc, code_mat_stride, pm_sc_flags_off(slab_data)};
    }
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp >> 3;
    const unsigned int nw = warp & 7u;
    const unsigned int wm = mw * 64u;
    const unsigned int wn = nw * 32u;

    const unsigned int n_tiles = *d_num_tiles;
    const unsigned int total_work = nt_count * n_tiles;
    if (total_work == 0u) return;

    const uint64_t ef = pm_evict_first();
    const uint64_t el = pm_evict_last();

    unsigned int* sm_sfa = reinterpret_cast<unsigned int*>(sm_w2 + W2_OFF_SFA);
    unsigned int* sm_sfb = reinterpret_cast<unsigned int*>(sm_w2 + OFF_SFB);
    unsigned int* sm_tok = reinterpret_cast<unsigned int*>(sm_w2 + OFF_TOK);
    unsigned char* sm_slt = sm_w2 + OFF_SLT;
    float* sm_out = reinterpret_cast<float*>(sm_w2);

    while (true) {
        if (tid == 0u) sm_tile_id = atomicAdd(work_ctr, 1u);
        __syncthreads();
        const unsigned int tile_id = sm_tile_id;
        if (tile_id >= total_work) break;

        const unsigned int nt_loc = tile_id / n_tiles;
        const unsigned int wt = tile_id - nt_loc * n_tiles;
        const PmTile tile = tiles[wt];
        const unsigned int m_valid = tile.count;
        const unsigned int col_in_stripe = nt_loc * W2_N_TILE;
        const unsigned int col_global = col_base + col_in_stripe;
        const unsigned int n16_base = col_global >> 4;

        const unsigned char* act_base = act_codes + (size_t)tile.first * W2_K;
        const unsigned char* expert = slab + (size_t)tile.expert * slab_stride;
        const unsigned char* w2_base =
            expert + w2_data_off + (size_t)n16_base * N_KP * 512ull;
        const unsigned char* s2_base =
            expert + w2_sf_off + (size_t)n16_base * N_KP * 32ull;

        const unsigned int r_end = min(W2_M_TILE, (m_valid + 15u) & ~15u);
        for (unsigned int u = tid + m_valid * 8u; u < r_end * 8u; u += 512u) {
            const unsigned int mr = u >> 3, c16 = u & 7u, sw = c16 ^ (mr & 7u);
            reinterpret_cast<uint4*>(sm_w2 + W2_OFF_A)[mr * 8u + sw] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(sm_w2 + W2_OFF_A + W2_A_STAGE)[mr * 8u + sw] =
                make_uint4(0u, 0u, 0u, 0u);
        }

        const unsigned int a_mr0 = tid >> 3, a_c = tid & 7u, a_mr1 = a_mr0 + 64u;
        const unsigned int b_ln0 = tid >> 6, b_off = tid & 63u, b_ln1 = b_ln0 + 8u;
        const unsigned int a_mr_h = tid >> 2, a_c_h = tid & 3u;
        const unsigned int b_ln_h = tid >> 5, b_off_h = tid & 31u;
        uint4 nr0 = make_uint4(0u, 0u, 0u, 0u), nr1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nb0 = make_uint4(0u, 0u, 0u, 0u), nb1 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_full = [&](unsigned int ks) {
            const unsigned int k_off = ks << 7;
            if (a_mr0 < m_valid) {
                nr0 = pm_ld_ef_u4(act_base + (size_t)a_mr0 * W2_K + k_off + (a_c << 4), ef);
            }
            if (a_mr1 < m_valid) {
                nr1 = pm_ld_ef_u4(act_base + (size_t)a_mr1 * W2_K + k_off + (a_c << 4), ef);
            }
            const size_t w_k_off = (size_t)(ks << 1) * 512ull;
            nb0 = pm_ld_ef_u4(w2_base + (size_t)b_ln0 * N_KP * 512ull + w_k_off + (b_off << 4), ef);
            nb1 = pm_ld_ef_u4(w2_base + (size_t)b_ln1 * N_KP * 512ull + w_k_off + (b_off << 4), ef);
        };

        auto commit_full = [&](unsigned int st) {
            if (a_mr0 < m_valid) {
                *reinterpret_cast<uint4*>(
                    sm_w2 + W2_OFF_A + st * W2_A_STAGE + a_mr0 * 128u + ((a_c ^ (a_mr0 & 7u)) << 4)) = nr0;
            }
            if (a_mr1 < m_valid) {
                *reinterpret_cast<uint4*>(
                    sm_w2 + W2_OFF_A + st * W2_A_STAGE + a_mr1 * 128u + ((a_c ^ (a_mr1 & 7u)) << 4)) = nr1;
            }
            *reinterpret_cast<uint4*>(
                sm_w2 + W2_OFF_B + st * W2_B_STAGE + b_ln0 * 1024u + (b_off << 4)) = nb0;
            *reinterpret_cast<uint4*>(
                sm_w2 + W2_OFF_B + st * W2_B_STAGE + b_ln1 * 1024u + (b_off << 4)) = nb1;
        };

        auto prefetch_half = [&]() {
            if (a_mr_h < m_valid) {
                nr0 = pm_ld_ef_u4(act_base + (size_t)a_mr_h * W2_K + 512u + (a_c_h << 4), ef);
            }
            nb0 = pm_ld_ef_u4(w2_base + (size_t)b_ln_h * N_KP * 512ull + 8ull * 512ull + (b_off_h << 4), ef);
        };

        auto commit_half = [&](unsigned int st) {
            if (a_mr_h < m_valid) {
                *reinterpret_cast<uint4*>(
                    sm_w2 + W2_OFF_A + st * W2_A_STAGE + a_mr_h * 128u + ((a_c_h ^ (a_mr_h & 7u)) << 4)) = nr0;
            }
            *reinterpret_cast<uint4*>(
                sm_w2 + W2_OFF_B + st * W2_B_STAGE + b_ln_h * 1024u + (b_off_h << 4)) = nb0;
        };

        prefetch_full(0u);
        if (tid < SFB_VECS) {
            const unsigned char* raw_p = s2_base + (tid << 4);
            const unsigned char* sc = sm_sc.scale_code;
            *reinterpret_cast<uint4*>(sm_w2 + OFF_SFB + (tid << 4)) = sc
                ? pm_sc_decode_u4(
                      sc + (size_t)(tile.expert * 3u + 2u) * sm_sc.code_mat_stride,
                      sm_sc.scale_exc, sm_sc.f_off,
                      (size_t)n16_base * N_KP + (tid >> 1), tid & 1u, raw_p, ef)
                : pm_ld_ef_u4(raw_p, ef);
        }
        if (tid < m_valid) {
            sm_tok[tid] = (unsigned int)__ldg(row_of + tile.first + tid) - tok_base;
            sm_slt[tid] = __ldg(slot_of + tile.first + tid);
        }
        if (tid >= 384u) {
            const unsigned int r = tid - 384u;
            if (r < m_valid) {
                const unsigned char* p0 = act_sf + (size_t)(tile.first + r) * K_BLKS;
                #pragma unroll
                for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
                    const unsigned char* p = p0 + ks * 4u;
                    const unsigned int lo16 =
                        (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p));
                    const unsigned int hi16 = (!HAS_HALF || ks + 1u < K_STEPS)
                        ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p + 2u))
                        : 0x7F7Fu;
                    sm_sfa[ks * W2_M_TILE + r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (unsigned int ks = 0u; ks < K_STEPS; ++ks) sm_sfa[ks * W2_M_TILE + r] = 0x7F7F7F7Fu;
            }
        }

        float acc[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        const bool warp_active = (m_valid > wm);
        auto run_step = [&](unsigned int st, unsigned int ks, bool is_full) {
            if (!warp_active) return;
            const unsigned int a_st = sm_at + W2_OFF_A + st * W2_A_STAGE;
            const unsigned int b_st = sm_at + W2_OFF_B + st * W2_B_STAGE + nw * 2048u;
            const unsigned int as_off = g + 8u * (t & 1u);
            const unsigned int sa0 = sm_sfa[ks * W2_M_TILE + wm + 0u + as_off];
            const unsigned int sa1 = sm_sfa[ks * W2_M_TILE + wm + 16u + as_off];
            const unsigned int sa2 = sm_sfa[ks * W2_M_TILE + wm + 32u + as_off];
            const unsigned int sa3 = sm_sfa[ks * W2_M_TILE + wm + 48u + as_off];
            w2_compute_kp<0, 1, N_KP>(acc, a_st, b_st, sm_sfb, sa0, sa1, sa2, sa3, wm, nw, ks, lane, g);
            if (is_full) {
                w2_compute_kp<2, 3, N_KP>(acc, a_st, b_st, sm_sfb, sa0, sa1, sa2, sa3, wm, nw, ks, lane, g);
            }
        };

        commit_full(0u);
        __syncthreads();
        #pragma unroll 1
        for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
            const unsigned int st = ks & 1u;
            const unsigned int nxt = st ^ 1u;
            const bool has_next = (ks + 1u < K_STEPS);
            const bool next_is_half = HAS_HALF && (ks + 2u == K_STEPS);
            if (has_next) {
                if (next_is_half) prefetch_half();
                else prefetch_full(ks + 1u);
            }
            run_step(st, ks, !(HAS_HALF && ks + 1u == K_STEPS));
            if (has_next) {
                if (next_is_half) commit_half(nxt);
                else commit_full(nxt);
            }
            __syncthreads();
        }

        const unsigned int tk_base = nt_loc * top_k;
        const bool is_last_nt = (nt_loc + 1u == nt_count);
        const unsigned int last_slot = top_k - 1u;

        for (unsigned int c_idx = 0u; c_idx < 2u; ++c_idx) {
            const unsigned int r_base = c_idx * 64u;
            const unsigned int chunk_valid =
                (m_valid > r_base) ? min(64u, m_valid - r_base) : 0u;
            if (chunk_valid == 0u) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const unsigned int lr0 = (unsigned int)mi * 16u + g;
                    const unsigned int lr1 = lr0 + 8u;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const unsigned int lc = wn + (unsigned int)ni * 8u + 2u * t;
                        const unsigned int c4 = lc >> 2, sub = lc & 3u;
                        if (lr0 < chunk_valid) {
                            *reinterpret_cast<float2*>(
                                &sm_out[lr0 * W2_N_TILE + w2_out_vec(lr0, c4) * 4u + sub]) =
                                make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                        }
                        if (lr1 < chunk_valid) {
                            *reinterpret_cast<float2*>(
                                &sm_out[lr1 * W2_N_TILE + w2_out_vec(lr1, c4) * 4u + sub]) =
                                make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                        }
                    }
                }
            }
            __syncthreads();

            unsigned int rem_mask = 0u;
            #pragma unroll
            for (unsigned int rs = 0u; rs < 4u; ++rs) {
                if (warp + rs * 16u < chunk_valid) rem_mask |= (1u << rs);
            }
            unsigned int my_tok = 0u, my_slt = 0u;
            unsigned int* my_tptr = nullptr;
            if (lane < 4u && ((rem_mask >> lane) & 1u)) {
                const unsigned int lr = warp + lane * 16u;
                my_tok = sm_tok[r_base + lr];
                my_slt = (unsigned int)sm_slt[r_base + lr];
                my_tptr = ticket_band + my_tok;
            }

            int empty_sweeps = 0;
            while (rem_mask != 0u) {
                bool ready = false;
                if (lane < 4u && ((rem_mask >> lane) & 1u)) {
                    const unsigned int expected = tk_base + my_slt;
                    ready = (expected == 0u) ? true : (pm_ld_acquire_u32(my_tptr) == expected);
                }
                const unsigned int ready_mask = __ballot_sync(0xffffffffu, ready) & 0xFu;
                if (ready_mask == 0u) {
                    ++empty_sweeps;
                    if (empty_sweeps > 8) __nanosleep(64u);
                    else if (empty_sweeps > 2) __nanosleep(32u);
                    continue;
                }
                empty_sweeps = 0;
                rem_mask &= ~ready_mask;
                unsigned int rel_mask = 0u;
                #pragma unroll
                for (unsigned int rs = 0u; rs < 4u; ++rs) {
                    if ((ready_mask & (1u << rs)) == 0u) continue;
                    const unsigned int lr = warp + rs * 16u;
                    const unsigned int tok_l = sm_tok[r_base + lr];
                    const unsigned int slt = (unsigned int)sm_slt[r_base + lr];
                    float4* acc_f4 = reinterpret_cast<float4*>(
                        out_fp32_band + (size_t)tok_l * W2_N_TILE);
                    const float4* sm_f4 =
                        reinterpret_cast<const float4*>(sm_out + lr * W2_N_TILE);
                    float4 a0, a1;
                    if (slt > 0u) {
                        const uint64_t rpol = (slt == last_slot && is_last_nt) ? ef : el;
                        a0 = pm_ld_f4_cg_pol(acc_f4 + lane, rpol);
                        a1 = pm_ld_f4_cg_pol(acc_f4 + lane + 32u, rpol);
                    }
                    const float4 v0 = sm_f4[w2_out_vec(lr, lane)];
                    const float4 v1 = sm_f4[w2_out_vec(lr, lane + 32u)];
                    if (slt == 0u) {
                        a0 = v0;
                        a1 = v1;
                    } else {
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    }
                    if (slt < last_slot) {
                        rel_mask |= (1u << rs);
                        pm_st_f4_cg_pol(acc_f4 + lane, a0, el);
                        pm_st_f4_cg_pol(acc_f4 + lane + 32u, a1, el);
                    } else {
                        const size_t tok_g = (size_t)tok_base + tok_l;
                        if (shared_out != nullptr) {
                            const uint2* sh4 = reinterpret_cast<const uint2*>(
                                shared_out + tok_g * hidden + col_global);
                            const uint2 sh0 = __ldg(sh4 + lane);
                            const uint2 sh1 = __ldg(sh4 + lane + 32u);
                            float s0, s1, s2, s3, s4, s5, s6, s7;
                            pm_unpack2(sh0.x, s0, s1);
                            pm_unpack2(sh0.y, s2, s3);
                            pm_unpack2(sh1.x, s4, s5);
                            pm_unpack2(sh1.y, s6, s7);
                            a0.x += s0; a0.y += s1; a0.z += s2; a0.w += s3;
                            a1.x += s4; a1.y += s5; a1.z += s6; a1.w += s7;
                        }
                        uint2* dst4 = reinterpret_cast<uint2*>(
                            y_out + tok_g * part_n + col_in_stripe);
                        if (accumulate) {
                            const uint2 pr0 = dst4[lane];
                            const uint2 pr1 = dst4[lane + 32u];
                            float p0, p1, p2, p3, p4, p5, p6, p7;
                            pm_unpack2(pr0.x, p0, p1);
                            pm_unpack2(pr0.y, p2, p3);
                            pm_unpack2(pr1.x, p4, p5);
                            pm_unpack2(pr1.y, p6, p7);
                            a0.x += p0; a0.y += p1; a0.z += p2; a0.w += p3;
                            a1.x += p4; a1.y += p5; a1.z += p6; a1.w += p7;
                        }
                        uint2 r0 = make_uint2(pm_pack2(a0.x, a0.y), pm_pack2(a0.z, a0.w));
                        uint2 r1 = make_uint2(pm_pack2(a1.x, a1.y), pm_pack2(a1.z, a1.w));
                        pm_st_u2_pol(dst4 + lane, r0, ef);
                        pm_st_u2_pol(dst4 + lane + 32u, r1, ef);

                        if (is_last_nt) {
                            __syncwarp();
                            if (lane < 8u) {
                                pm_discard_l2_128b(
                                    reinterpret_cast<unsigned char*>(acc_f4) + lane * 128u);
                            }
                            if (lane == 0u) ticket_band[tok_l] = 0u;
                        } else {
                            rel_mask |= (1u << rs);
                        }
                    }
                }
                if (rel_mask != 0u) {
                    pm_fence_gpu();
                    __syncwarp();
                    if (lane < 4u && ((rel_mask >> lane) & 1u)) {
                        pm_st_release_u32(my_tptr, tk_base + my_slt + 1u);
                    }
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_banded(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slot_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    unsigned int* __restrict__ work_ctr,
    const __nv_bfloat16* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    unsigned int* __restrict__ ticket_band,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int nt_count,
    unsigned int tok_base,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int accumulate,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_banded_impl<576u>(
        act_codes, act_sf, row_of, slot_of, slab, tiles, d_num_tiles, work_ctr, shared_out,
        out_fp32_band, ticket_band, y_out, slab_stride, w2_data_off, w2_sf_off, col_base,
        nt_count, tok_base, part_n, hidden, top_k, accumulate, scale_code, scale_exc,
        code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_banded_k768(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slot_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    unsigned int* __restrict__ work_ctr,
    const __nv_bfloat16* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    unsigned int* __restrict__ ticket_band,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int nt_count,
    unsigned int tok_base,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int accumulate,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_banded_impl<768u>(
        act_codes, act_sf, row_of, slot_of, slab, tiles, d_num_tiles, work_ctr, shared_out,
        out_fp32_band, ticket_band, y_out, slab_stride, w2_data_off, w2_sf_off, col_base,
        nt_count, tok_base, part_n, hidden, top_k, accumulate, scale_code, scale_exc,
        code_mat_stride, slab_data);
}

// ---------------------------------------------------------------------------
// 4. Wave 11: Direct-into-y_stripe Shared + Routed L3 W2 (B=2, NT=2, L2-optimal)
// ---------------------------------------------------------------------------
// Eliminates `sc.shared_out`, `out_fp32_band`, `ticket_band`, `memset`, and
// finalize DRAM round-trips completely:
//   (a) `dsv41_w2_shared_bf16` writes `shared_w2` (128x256 FP8xFP8) directly
//       into `y_out[tok_base..+band_rows, col_in_stripe..+nt*256]` in BF16
//       with `L2::evict_last`, initializing and warming the 16.1 MiB L2 tile.
//   (b) `dsv41_mxg_w2_direct_nt{1,2}` runs direct grid `(n_tiles_b, 1, 1)`
//       over routed MXFP4 W2 with `cp.async.cg.L2::cache_hint(evict_first)`
//       on weights and coalesced SMEM-staged `red.add.noftz.bf16x2(evict_last)`
//       directly onto L2-hot `y_out`.

static __device__ __forceinline__ void pm_mma_fp8_c(
    float (&d)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sa), "n"((unsigned short)0), "n"((unsigned short)0),
          "r"(sb), "n"((unsigned short)0), "n"((unsigned short)0));
}

template <unsigned int W2_K, bool BAND_LOCAL = false>
static __device__ __forceinline__ void dsv41_w2_shared_bf16_impl(
    const unsigned char* __restrict__ sh_act_codes,
    const unsigned char* __restrict__ sh_act_sf,
    const unsigned char* __restrict__ sh_w2_data,
    const unsigned char* __restrict__ sh_w2_sf,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int tok_base,
    unsigned int band_rows,
    unsigned int part_n) {
    constexpr unsigned int K_BLKS = W2_K / 32u;
    constexpr unsigned int N_KP = W2_K / 64u;
    constexpr unsigned int K_STEPS = (W2_K + 127u) / 128u;
    constexpr bool HAS_HALF = (W2_K & 127u) != 0u;
    constexpr unsigned int OFF_SFB = W2_OFF_SFA + K_STEPS * W2_M_TILE * 4u;

    const unsigned int row0 = blockIdx.x * W2_M_TILE;
    if (row0 >= band_rows) return;
    const unsigned int nt_loc = blockIdx.y;
    const unsigned int col_global = col_base + nt_loc * W2_N_TILE;
    const unsigned int m_valid = min(W2_M_TILE, band_rows - row0);

    extern __shared__ __align__(16) unsigned char sm_w2f[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm_w2f);
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp >> 3;
    const unsigned int nw = warp & 7u;
    const unsigned int wm = mw * 64u;
    const unsigned int wn = nw * 32u;

    const uint64_t ef = pm_evict_first();
    const uint64_t el = pm_evict_last();

    unsigned int* sm_sfa = reinterpret_cast<unsigned int*>(sm_w2f + W2_OFF_SFA);
    unsigned int* sm_sfb = reinterpret_cast<unsigned int*>(sm_w2f + OFF_SFB);

    const unsigned int sh_a_stage = W2_M_TILE * 64u;
    const unsigned int sh_b_off = 2u * sh_a_stage;
    const unsigned int sh_b_stage = W2_N_TILE * 64u;

    const unsigned int r_end = min(W2_M_TILE, (m_valid + 15u) & ~15u);
    for (unsigned int u = tid + m_valid * 4u; u < r_end * 4u; u += 512u) {
        const unsigned int mr = u >> 2, c16 = u & 3u, sw = c16 ^ (mr & 3u);
        reinterpret_cast<uint4*>(sm_w2f)[mr * 4u + sw] = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(sm_w2f + sh_a_stage)[mr * 4u + sw] = make_uint4(0u, 0u, 0u, 0u);
    }

    auto issue_sh = [&](unsigned int st, unsigned int ks64) {
        const unsigned int dstA = sm_at + st * sh_a_stage;
        const unsigned int dstB = sm_at + sh_b_off + st * sh_b_stage;
        const unsigned int mr = tid >> 2, c16 = tid & 3u;
        if (mr < m_valid) {
            pm_cp16(
                dstA + mr * 64u + ((c16 ^ (mr & 3u)) << 4),
                sh_act_codes + (size_t)(tok_base + row0 + mr) * W2_K + ks64 * 64u + (c16 << 4));
        }
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            const unsigned int u = it * 512u + tid;
            const unsigned int ln = u >> 2, bc = u & 3u;
            pm_cp16(
                dstB + ln * 64u + ((bc ^ (ln & 3u)) << 4),
                sh_w2_data + (size_t)(col_global + ln) * W2_K + ks64 * 64u + (bc << 4));
        }
        pm_cp_commit();
    };

    issue_sh(0u, 0u);
    if (tid < 8u) {
        const unsigned char* p0 = sh_w2_sf + (size_t)(col_global + tid * 32u) * K_BLKS;
        #pragma unroll
        for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
            const unsigned char* p = p0 + ks * 4u;
            const unsigned int lo16 =
                (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p));
            const unsigned int hi16 = (!HAS_HALF || ks + 1u < K_STEPS)
                ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p + 2u))
                : 0x7F7Fu;
            sm_sfb[ks * 8u + tid] = lo16 | (hi16 << 16);
        }
    } else if (tid >= 256u && tid < 384u) {
        const unsigned int r = tid - 256u;
        if (r < m_valid) {
            const unsigned char* p0 = sh_act_sf + (size_t)(tok_base + row0 + r) * K_BLKS;
            #pragma unroll
            for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
                const unsigned char* p = p0 + ks * 4u;
                const unsigned int lo16 =
                    (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p));
                const unsigned int hi16 = (!HAS_HALF || ks + 1u < K_STEPS)
                    ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p + 2u))
                    : 0x7F7Fu;
                sm_sfa[ks * W2_M_TILE + r] = lo16 | (hi16 << 16);
            }
        } else {
            #pragma unroll
            for (unsigned int ks = 0u; ks < K_STEPS; ++ks) sm_sfa[ks * W2_M_TILE + r] = 0x7F7F7F7Fu;
        }
    }

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    const bool warp_active = (m_valid > wm);
    const unsigned int a_lr = lane & 15u, a_lc = lane >> 4;
    const unsigned int b_lr = (lane & 7u) + ((lane & 16u) ? 8u : 0u);
    const unsigned int b_lc = (lane >> 3) & 1u;

    pm_cp_wait0();
    __syncthreads();
    unsigned int cur = 0u;
    #pragma unroll 1
    for (unsigned int ks64 = 0u; ks64 < N_KP; ++ks64) {
        const unsigned int nxt = cur ^ 1u;
        if (ks64 + 1u < N_KP) issue_sh(nxt, ks64 + 1u);
        if (warp_active) {
            const unsigned int a_st = sm_at + cur * sh_a_stage;
            const unsigned int b_st = sm_at + sh_b_off + cur * sh_b_stage;
            const unsigned int ks128 = ks64 >> 1;
            const unsigned int half_sh = (ks64 & 1u) * 16u;
            const unsigned int sfb_pk = sm_sfb[ks128 * 8u + nw];
            const unsigned int as_off = g + 8u * (t & 1u);
            #pragma unroll
            for (unsigned int kb = 0u; kb < 2u; ++kb) {
                const unsigned int sh_b = half_sh + kb * 8u;
                const unsigned int sb = (sfb_pk >> sh_b) & 0xFFu;
                unsigned int b0[4], b1[4];
                const unsigned int br0 = wn + b_lr, br1 = wn + 16u + b_lr;
                const unsigned int bc = kb * 2u + b_lc;
                pm_ldmatrix_x4(b0, b_st + br0 * 64u + ((bc ^ (br0 & 3u)) << 4));
                pm_ldmatrix_x4(b1, b_st + br1 * 64u + ((bc ^ (br1 & 3u)) << 4));
                #pragma unroll
                for (unsigned int mi = 0u; mi < 4u; ++mi) {
                    const unsigned int ar = wm + mi * 16u + a_lr, ac = kb * 2u + a_lc;
                    unsigned int a[4];
                    pm_ldmatrix_x4(a, a_st + ar * 64u + ((ac ^ (ar & 3u)) << 4));
                    const unsigned int sa =
                        (sm_sfa[ks128 * W2_M_TILE + wm + mi * 16u + as_off] >> sh_b) & 0xFFu;
                    pm_mma_fp8_c(acc[mi][0], a, b0[0], b0[1], sa, sb);
                    pm_mma_fp8_c(acc[mi][1], a, b0[2], b0[3], sa, sb);
                    pm_mma_fp8_c(acc[mi][2], a, b1[0], b1[1], sa, sb);
                    pm_mma_fp8_c(acc[mi][3], a, b1[2], b1[3], sa, sb);
                }
            }
        }
        if (ks64 + 1u < N_KP) {
            pm_cp_wait0();
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    const unsigned int col_out = col_in_stripe + nt_loc * W2_N_TILE;
    unsigned int* sm_bf16x2 = reinterpret_cast<unsigned int*>(sm_w2f);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const unsigned int r_lo = wm + (unsigned int)mi * 16u + g;
        const unsigned int r_hi = r_lo + 8u;
        const unsigned int m_lo = (r_lo & 7u) << 2;
        const unsigned int m_hi = (r_hi & 7u) << 2;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const unsigned int c2 = (wn >> 1) + (unsigned int)ni * 4u + t;
            if (r_lo < m_valid) {
                sm_bf16x2[r_lo * 128u + (c2 ^ m_lo)] = pm_pack2(acc[mi][ni][0], acc[mi][ni][1]);
            }
            if (r_hi < m_valid) {
                sm_bf16x2[r_hi * 128u + (c2 ^ m_hi)] = pm_pack2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
    __syncthreads();
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(sm_bf16x2);
    for (unsigned int lr = warp; lr < m_valid; lr += 16u) {
        const unsigned int tok = BAND_LOCAL ? (row0 + lr) : (tok_base + row0 + lr);
        const uint4 v = sm_u4[lr * 32u + (lane ^ (lr & 7u))];
        uint4* dst_u4 = reinterpret_cast<uint4*>(y_out + (size_t)tok * part_n + col_out);
        pm_st_u4_pol(dst_u4 + lane, v, el);
    }
}

extern "C" __global__ __maxnreg__(128) void dsv41_w2_shared_bf16(
    const unsigned char* __restrict__ sh_act_codes,
    const unsigned char* __restrict__ sh_act_sf,
    const unsigned char* __restrict__ sh_w2_data,
    const unsigned char* __restrict__ sh_w2_sf,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int tok_base,
    unsigned int band_rows,
    unsigned int part_n) {
    dsv41_w2_shared_bf16_impl<576u, false>(
        sh_act_codes, sh_act_sf, sh_w2_data, sh_w2_sf, y_out,
        col_base, col_in_stripe, tok_base, band_rows, part_n);
}

extern "C" __global__ __maxnreg__(128) void dsv41_w2_shared_bf16_k768(
    const unsigned char* __restrict__ sh_act_codes,
    const unsigned char* __restrict__ sh_act_sf,
    const unsigned char* __restrict__ sh_w2_data,
    const unsigned char* __restrict__ sh_w2_sf,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int tok_base,
    unsigned int band_rows,
    unsigned int part_n) {
    dsv41_w2_shared_bf16_impl<768u, false>(
        sh_act_codes, sh_act_sf, sh_w2_data, sh_w2_sf, y_out,
        col_base, col_in_stripe, tok_base, band_rows, part_n);
}

extern "C" __global__ __maxnreg__(128) void dsv41_w2_shared_bf16_pin(
    const unsigned char* __restrict__ sh_act_codes,
    const unsigned char* __restrict__ sh_act_sf,
    const unsigned char* __restrict__ sh_w2_data,
    const unsigned char* __restrict__ sh_w2_sf,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int tok_base,
    unsigned int band_rows,
    unsigned int part_n) {
    dsv41_w2_shared_bf16_impl<576u, true>(
        sh_act_codes, sh_act_sf, sh_w2_data, sh_w2_sf, y_out,
        col_base, col_in_stripe, tok_base, band_rows, part_n);
}

extern "C" __global__ __maxnreg__(128) void dsv41_w2_shared_bf16_pin_k768(
    const unsigned char* __restrict__ sh_act_codes,
    const unsigned char* __restrict__ sh_act_sf,
    const unsigned char* __restrict__ sh_w2_data,
    const unsigned char* __restrict__ sh_w2_sf,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int tok_base,
    unsigned int band_rows,
    unsigned int part_n) {
    dsv41_w2_shared_bf16_impl<768u, true>(
        sh_act_codes, sh_act_sf, sh_w2_data, sh_w2_sf, y_out,
        col_base, col_in_stripe, tok_base, band_rows, part_n);
}

template <unsigned int W2_K, unsigned int NT_PER_CTA, bool W_EF = true>
static __device__ __forceinline__ void dsv41_mxg_w2_direct_impl(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data,
    unsigned int tok_base = 0u) {
    if (blockIdx.x >= *d_num_tiles) return;

    constexpr unsigned int K_BLKS = W2_K / 32u;
    constexpr unsigned int N_KP = W2_K / 64u;
    constexpr unsigned int K_STEPS = (W2_K + 127u) / 128u;
    constexpr bool HAS_HALF = (W2_K & 127u) != 0u;
    constexpr unsigned int OFF_SFB = W2_OFF_SFA + K_STEPS * W2_M_TILE * 4u;
    constexpr unsigned int OFF_TOK = OFF_SFB + 16u * N_KP * 32u;

    extern __shared__ __align__(16) unsigned char sm_w2[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm_w2);
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp >> 2;
    const unsigned int nw = warp & 3u;
    const unsigned int wm = mw * 32u;
    const unsigned int wn = nw * 64u;
    const unsigned int a_lr = lane & 15u;
    const unsigned int a_lc = lane >> 4;
    const unsigned int as_off = g + 8u * (t & 1u);

    const uint64_t ef = pm_evict_first();

    unsigned int* sm_sfa = reinterpret_cast<unsigned int*>(sm_w2 + W2_OFF_SFA);
    unsigned int* sm_sfb = reinterpret_cast<unsigned int*>(sm_w2 + OFF_SFB);
    unsigned int* sm_tok = reinterpret_cast<unsigned int*>(sm_w2 + OFF_TOK);
    unsigned int* sm_bf16x2 = reinterpret_cast<unsigned int*>(sm_w2);

    const PmTile tile = tiles[blockIdx.x];
    const unsigned int m_valid = tile.count;
    const unsigned char* act_base = act_codes + (size_t)tile.first * W2_K;
    const unsigned char* expert = slab + (size_t)tile.expert * slab_stride;
    const unsigned char* c2 =
        scale_code ? (scale_code + (size_t)(tile.expert * 3u + 2u) * code_mat_stride) : nullptr;
    const unsigned int b2 = c2 ? __ldg(reinterpret_cast<const unsigned int*>(c2)) : 0u;
    const unsigned int f_off = c2 ? pm_sc_flags_off(slab_data) : 0u;

    if (tid < m_valid) {
        sm_tok[tid] = (unsigned int)__ldg(row_of + tile.first + tid) - tok_base;
    }
    if (tid >= 384u) {
        const unsigned int r = tid - 384u;
        if (r < m_valid) {
            const unsigned char* p0 = act_sf + (size_t)(tile.first + r) * K_BLKS;
            #pragma unroll
            for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
                const unsigned char* p = p0 + ks * 4u;
                const unsigned int lo16 =
                    (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p));
                const unsigned int hi16 = (!HAS_HALF || ks + 1u < K_STEPS)
                    ? (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(p + 2u))
                    : 0x7F7Fu;
                sm_sfa[ks * W2_M_TILE + r] = lo16 | (hi16 << 16);
            }
        } else {
            #pragma unroll
            for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
                sm_sfa[ks * W2_M_TILE + r] = 0x7F7F7F7Fu;
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (unsigned int ns = 0u; ns < NT_PER_CTA; ++ns) {
        const unsigned int n16_0 = (col_base + ns * W2_N_TILE) >> 4;
        for (unsigned int u = tid; u < 16u * N_KP * 8u; u += 512u) {
            const unsigned int tn = u / (N_KP * 8u);
            const unsigned int rem = u - tn * (N_KP * 8u);
            const unsigned int kp = rem >> 3;
            const unsigned int gg = rem & 7u;
            const size_t mt = (size_t)(n16_0 + tn) * N_KP + kp;
            unsigned int sv;
            if (!c2) {
                sv = __ldg(reinterpret_cast<const unsigned int*>(
                    expert + w2_sf_off + mt * 32ull + gg * 4u));
            } else {
                const unsigned int cw =
                    __ldg(reinterpret_cast<const unsigned int*>(c2 + 16u) + mt);
                const unsigned int rw =
                    (__ldg(reinterpret_cast<const unsigned int*>(c2 + f_off) + (mt >> 5)) >>
                     (mt & 31u)) &
                    1u;
                sv = rw
                    ? (scale_exc
                           ? __ldg(reinterpret_cast<const unsigned int*>(
                                 scale_exc + (size_t)cw * 32ull + gg * 4u))
                           : __ldg(reinterpret_cast<const unsigned int*>(
                                 expert + w2_sf_off + mt * 32ull + gg * 4u)))
                    : (((cw >> gg) & 0x01010101u) + b2);
            }
            sm_sfb[u] = sv;
        }
        __syncthreads();

        float acc[2][8][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        auto issue = [&](unsigned int st, unsigned int ks) {
            const unsigned int a_dst = sm_at + W2_OFF_A + st * W2_A_STAGE;
            const unsigned int b_dst = sm_at + W2_OFF_B + st * W2_B_STAGE;
            const unsigned int k0 = ks * 128u;
            const unsigned int k_rem = min(128u, W2_K - k0);
            #pragma unroll
            for (unsigned int it = 0u; it < 2u; ++it) {
                const unsigned int u = it * 512u + tid;
                const unsigned int mr = u >> 3;
                const unsigned int c = u & 7u;
                const unsigned int sw_off = mr * 128u + ((c ^ (mr & 7u)) << 4);
                if (mr < m_valid && (c << 4) < k_rem) {
                    const unsigned char* gsrc = act_base + (size_t)mr * W2_K + k0 + (c << 4);
                    if constexpr (NT_PER_CTA == 1u) {
                        pm_cp16_ef(a_dst + sw_off, gsrc, ef);
                    } else {
                        pm_cp16(a_dst + sw_off, gsrc);
                    }
                } else {
                    *reinterpret_cast<uint4*>(sm_w2 + W2_OFF_A + st * W2_A_STAGE + sw_off) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const unsigned int n_bkp = (k_rem >= 128u) ? 2u : 1u;
            for (unsigned int it = 0u; it < n_bkp; ++it) {
                const unsigned int nt_i = tid >> 5;
                const unsigned int ln = tid & 31u;
                const size_t mt = (size_t)(n16_0 + nt_i) * N_KP + (ks * 2u + it);
                const unsigned char* bsrc = expert + w2_data_off + mt * 512ull + ln * 16u;
                if constexpr (W_EF) {
                    pm_cp16_ef(b_dst + it * 8192u + nt_i * 512u + ln * 16u, bsrc, ef);
                } else {
                    pm_cp16(b_dst + it * 8192u + nt_i * 512u + ln * 16u, bsrc);
                }
            }
            pm_cp_commit();
        };

        issue(0u, 0u);
        pm_cp_wait0();
        __syncthreads();
        unsigned int cur = 0u;
        #pragma unroll 1
        for (unsigned int ks = 0u; ks < K_STEPS; ++ks) {
            const unsigned int nxt = cur ^ 1u;
            if (ks + 1u < K_STEPS) issue(nxt, ks + 1u);
            const unsigned int a_st = sm_at + W2_OFF_A + cur * W2_A_STAGE;
            const unsigned char* b_st = sm_w2 + W2_OFF_B + cur * W2_B_STAGE;
            const unsigned int sa0 = sm_sfa[ks * W2_M_TILE + wm + as_off];
            const unsigned int sa1 = sm_sfa[ks * W2_M_TILE + wm + 16u + as_off];
            const unsigned int n_bkp = (min(128u, W2_K - ks * 128u) >= 128u) ? 2u : 1u;
            #pragma unroll
            for (unsigned int bk = 0u; bk < 2u; ++bk) {
                if (bk >= n_bkp) break;
                const unsigned int kp = ks * 2u + bk;
                unsigned int a0[4], a1[4], a2[4], a3[4];
                const unsigned int r0 = wm + a_lr, r1 = wm + 16u + a_lr;
                pm_ldmatrix_x4(a0, a_st + r0 * 128u + (((bk * 4u + 0u + a_lc) ^ (r0 & 7u)) << 4));
                pm_ldmatrix_x4(a1, a_st + r1 * 128u + (((bk * 4u + 0u + a_lc) ^ (r1 & 7u)) << 4));
                pm_ldmatrix_x4(a2, a_st + r0 * 128u + (((bk * 4u + 2u + a_lc) ^ (r0 & 7u)) << 4));
                pm_ldmatrix_x4(a3, a_st + r1 * 128u + (((bk * 4u + 2u + a_lc) ^ (r1 & 7u)) << 4));
                #pragma unroll
                for (unsigned int bi = 0u; bi < 4u; ++bi) {
                    const unsigned int nt_i = nw * 4u + bi;
                    const uint4 wv = *reinterpret_cast<const uint4*>(
                        b_st + bk * 8192u + nt_i * 512u + lane * 16u);
                    const unsigned int sb = sm_sfb[(nt_i * N_KP + kp) * 8u + g];
                    const unsigned int w0l = (wv.x & 0x0F0F0F0Fu) << 2;
                    const unsigned int w0h = (wv.x & 0xF0F0F0F0u) >> 2;
                    const unsigned int w1l = (wv.y & 0x0F0F0F0Fu) << 2;
                    const unsigned int w1h = (wv.y & 0xF0F0F0F0u) >> 2;
                    const unsigned int w2l = (wv.z & 0x0F0F0F0Fu) << 2;
                    const unsigned int w2h = (wv.z & 0xF0F0F0F0u) >> 2;
                    const unsigned int w3l = (wv.w & 0x0F0F0F0Fu) << 2;
                    const unsigned int w3h = (wv.w & 0xF0F0F0F0u) >> 2;
                    if (bk == 0u) {
                        pm_mma_fp4_c<0, 0>(acc[0][bi * 2 + 0], a0, w0l, w0h, sa0, sb);
                        pm_mma_fp4_c<0, 0>(acc[1][bi * 2 + 0], a1, w0l, w0h, sa1, sb);
                        pm_mma_fp4_c<0, 1>(acc[0][bi * 2 + 1], a0, w1l, w1h, sa0, sb);
                        pm_mma_fp4_c<0, 1>(acc[1][bi * 2 + 1], a1, w1l, w1h, sa1, sb);
                        pm_mma_fp4_c<1, 2>(acc[0][bi * 2 + 0], a2, w2l, w2h, sa0, sb);
                        pm_mma_fp4_c<1, 2>(acc[1][bi * 2 + 0], a3, w2l, w2h, sa1, sb);
                        pm_mma_fp4_c<1, 3>(acc[0][bi * 2 + 1], a2, w3l, w3h, sa0, sb);
                        pm_mma_fp4_c<1, 3>(acc[1][bi * 2 + 1], a3, w3l, w3h, sa1, sb);
                    } else {
                        pm_mma_fp4_c<2, 0>(acc[0][bi * 2 + 0], a0, w0l, w0h, sa0, sb);
                        pm_mma_fp4_c<2, 0>(acc[1][bi * 2 + 0], a1, w0l, w0h, sa1, sb);
                        pm_mma_fp4_c<2, 1>(acc[0][bi * 2 + 1], a0, w1l, w1h, sa0, sb);
                        pm_mma_fp4_c<2, 1>(acc[1][bi * 2 + 1], a1, w1l, w1h, sa1, sb);
                        pm_mma_fp4_c<3, 2>(acc[0][bi * 2 + 0], a2, w2l, w2h, sa0, sb);
                        pm_mma_fp4_c<3, 2>(acc[1][bi * 2 + 0], a3, w2l, w2h, sa1, sb);
                        pm_mma_fp4_c<3, 3>(acc[0][bi * 2 + 1], a2, w3l, w3h, sa0, sb);
                        pm_mma_fp4_c<3, 3>(acc[1][bi * 2 + 1], a3, w3l, w3h, sa1, sb);
                    }
                }
            }
            cur = nxt;
            if (ks + 1u < K_STEPS) {
                pm_cp_wait0();
                __syncthreads();
            }
        }
        __syncthreads();

        const unsigned int col_out = col_in_stripe + ns * W2_N_TILE;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const unsigned int r_lo = wm + (unsigned int)mi * 16u + g;
            const unsigned int r_hi = r_lo + 8u;
            const unsigned int m_lo = (r_lo & 7u) << 2;
            const unsigned int m_hi = (r_hi & 7u) << 2;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const unsigned int c2 = (wn >> 1) + (unsigned int)ni * 4u + t;
                if (r_lo < m_valid) {
                    sm_bf16x2[r_lo * 128u + (c2 ^ m_lo)] =
                        pm_pack2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (r_hi < m_valid) {
                    sm_bf16x2[r_hi * 128u + (c2 ^ m_hi)] =
                        pm_pack2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
        for (unsigned int lr = warp; lr < m_valid; lr += 16u) {
            const unsigned int tok = sm_tok[lr];
            const unsigned int m_sw = (lr & 7u) << 2;
            const unsigned int* src = sm_bf16x2 + lr * 128u;
            unsigned int* dst = reinterpret_cast<unsigned int*>(
                y_out + (size_t)tok * part_n + col_out);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned int c2i = (unsigned int)k * 32u + lane;
                pm_red_bf16x2(dst + c2i, src[c2i ^ m_sw]);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt1(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<576u, 1u>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt2(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<576u, 2u>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt1_k768(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<768u, 1u>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt2_k768(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<768u, 2u>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt5(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<576u, 5u>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt5_k768(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<768u, 5u, true>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

// Non-evict-first NT=5 variants for single-band 32K prefill: all 4 consecutive
// 128-row tiles of an expert run concurrently and share W2 weights in L2
// (-73 ms TP=4, -108 ms TP=3 vs 16K NT=2).
extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt5_noef(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<576u, 5u, false>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_direct_nt5_k768_noef(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<768u, 5u, false>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data);
}

// Repack owned rows of Stripe 0's three RS sub-stripes ([256], [512], [512] BF16)
// into contiguous `[own_count, 1280]` BF16 at `dst`. Grid: (own_count, 1, 1), Block: (160, 1, 1).
extern "C" __global__ void __launch_bounds__(160) dsv41_prefill_moe_repack3(
    const uint4* __restrict__ s0,
    const uint4* __restrict__ s1,
    const uint4* __restrict__ s2,
    uint4* __restrict__ dst,
    unsigned int own_count) {
    const unsigned int r = blockIdx.x;
    const unsigned int c = threadIdx.x; // 0..159 (160 x 8 BF16 = 1280 BF16)
    if (r >= own_count) return;
    uint4 v;
    if (c < 32u) {
        v = s0[(size_t)r * 32u + c];
    } else if (c < 96u) {
        v = s1[(size_t)r * 64u + (c - 32u)];
    } else {
        v = s2[(size_t)r * 64u + (c - 96u)];
    }
    dst[(size_t)r * 160u + c] = v;
}

// Repack owned rows of Stripe 3's three RS sub-stripes ([512], [512], [256] BF16)
// into contiguous `[own_count, 1280]` BF16 at `dst`. Grid: (own_count, 1, 1), Block: (160, 1, 1).
extern "C" __global__ void __launch_bounds__(160) dsv41_prefill_moe_repack3_tail(
    const uint4* __restrict__ s0,
    const uint4* __restrict__ s1,
    const uint4* __restrict__ s2,
    uint4* __restrict__ dst,
    unsigned int own_count) {
    const unsigned int r = blockIdx.x;
    const unsigned int c = threadIdx.x; // 0..159 (160 x 8 BF16 = 1280 BF16)
    if (r >= own_count) return;
    uint4 v;
    if (c < 64u) {
        v = s0[(size_t)r * 64u + c];
    } else if (c < 128u) {
        v = s1[(size_t)r * 64u + (c - 64u)];
    } else {
        v = s2[(size_t)r * 32u + (c - 128u)];
    }
    dst[(size_t)r * 160u + c] = v;
}

// Repack [first_row .. first_row + count) from 20 contiguous [rows, 256] BF16
// sub-stripes in `sub20` into 4 contiguous [rows, 1280] stripes in `moe_out`.
// Grid: (count, 4, 1), Block: (160, 1, 1) (5 warp-uniform 256-col reads/writes).
extern "C" __global__ void __launch_bounds__(160) dsv41_prefill_moe_repack20(
    const uint4* __restrict__ sub20,
    uint4* __restrict__ moe_out,
    unsigned int rows,
    unsigned int first_row,
    unsigned int count) {
    const unsigned int r = blockIdx.x;
    const unsigned int stripe = blockIdx.y;
    const unsigned int c = threadIdx.x; // 0..159 (5 warps x 32 uint4 = 1280 BF16)
    if (r >= count) return;
    const unsigned int j = c >> 5;   // 0..4 (sub-stripe within stripe)
    const unsigned int cj = c & 31u; // 0..31 (uint4 within 256-col sub-stripe)
    const unsigned int tok = first_row + r;
    const size_t sub_idx = (size_t)(stripe * 5u + j);
    const uint4 v = sub20[(sub_idx * rows + tok) * 32ull + cj];
    moe_out[((size_t)stripe * rows + tok) * 160ull + c] = v;
}

// Scatter one contiguous [band_rows, src_u4_cols * 8] BF16 band slice from
// L2-pinned `y_pin` into rows `[tok_base .. tok_base + band_rows)`, columns
// `[dst_u4_col_off .. dst_u4_col_off + src_u4_cols)` of `[rows, dst_u4_cols * 8]`
// BF16 `y_stripe` using streaming `L2::evict_first` stores.
extern "C" __global__ void __launch_bounds__(256) dsv41_prefill_moe_scatter_band_ef(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    unsigned int band_rows,
    unsigned int src_u4_cols,
    unsigned int dst_u4_cols,
    unsigned int dst_u4_col_off,
    unsigned int tok_base) {
    const unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    const unsigned int total = band_rows * src_u4_cols;
    if (idx >= total) return;
    const unsigned int r = idx / src_u4_cols;
    const unsigned int c = idx - r * src_u4_cols;
    const uint64_t ef = pm_evict_first();
    const uint4 v = src[idx];
    pm_st_u4_pol(&dst[(size_t)(tok_base + r) * dst_u4_cols + dst_u4_col_off + c], v, ef);
}

// Band-local L2-pinned direct W2 kernels (`W_EF = false` so W2 weights share the
// remaining normal L2 pool across M-tiles while `y_pin` stays L2-persisting).
extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_pin_nt1(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    unsigned int tok_base,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<576u, 1u, false>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data, tok_base);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_pin_nt2(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    unsigned int tok_base,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<576u, 2u, false>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data, tok_base);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_pin_nt1_k768(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    unsigned int tok_base,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<768u, 1u, false>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data, tok_base);
}

extern "C" __global__ __maxnreg__(128) void dsv41_mxg_w2_pin_nt2_k768(
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_sf,
    const int* __restrict__ row_of,
    const unsigned char* __restrict__ slab,
    const PmTile* __restrict__ tiles,
    const unsigned int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_out,
    unsigned long long slab_stride,
    unsigned int w2_data_off,
    unsigned int w2_sf_off,
    unsigned int col_base,
    unsigned int col_in_stripe,
    unsigned int part_n,
    unsigned int tok_base,
    const unsigned char* __restrict__ scale_code,
    const unsigned char* __restrict__ scale_exc,
    unsigned int code_mat_stride,
    unsigned int slab_data) {
    dsv41_mxg_w2_direct_impl<768u, 2u, false>(
        act_codes, act_sf, row_of, slab, tiles, d_num_tiles, y_out,
        slab_stride, w2_data_off, w2_sf_off, col_base, col_in_stripe, part_n,
        scale_code, scale_exc, code_mat_stride, slab_data, tok_base);
}

// Scatter one contiguous [rows, 256] BF16 sub-stripe from L2-pinned `src256`
// into columns [j*256 .. (j+1)*256) of [rows, 1280] BF16 `dst1280` using
// streaming L2::evict_first stores so `dst1280` never evicts `src256` from L2.
// Grid: (div_ceil(rows * 32, 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) dsv41_prefill_moe_scatter_sub256_ef(
    const uint4* __restrict__ src256,
    uint4* __restrict__ dst1280,
    unsigned int rows,
    unsigned int j) {
    const unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    const unsigned int total = rows * 32u;
    if (idx >= total) return;
    const unsigned int r = idx >> 5;
    const unsigned int c = idx & 31u;
    const uint64_t ef = pm_evict_first();
    const uint4 v = src256[idx];
    pm_st_u4_pol(&dst1280[(size_t)r * 160u + (size_t)j * 32u + c], v, ef);
}

// ---------------------------------------------------------------------------
// 6. Wave 3: Fused Shared-Expert W1 + W3 + SwiGLU -> MXFP8 (128x128x128, 512T)
// ---------------------------------------------------------------------------
// Replaces `sc.gemm.coded + w1.gemm + w3.gemm + activate_codes` with a single
// 2-stage async MXFP8 tensor-core kernel (`99,392 B` SMEM <= `101,376 B`),
// reading activations once and eliminating `14.4 GB` of `shared_gate_up` DRAM
// traffic (`-42 ms` TP=3 / `-37 ms` TP=4 at 32K cold prefill).
// Exploits the 32x32 block-scale structure of `shared_w1`/`shared_w3` (`wn` is
// a multiple of 32, so each N-warp shares one scale word per 128-col K-step).
// Grid: (div_ceil(part_rows, 128), div_ceil(rows, 128), 1), Block: (512, 1, 1).
extern "C" __global__ __maxnreg__(128) void dsv41_mxg_shared_w1w3_swiglu_mx(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ sfa,
    const unsigned char* __restrict__ w1_data,
    const unsigned char* __restrict__ w1_sf,
    const unsigned char* __restrict__ w3_data,
    const unsigned char* __restrict__ w3_sf,
    unsigned char* __restrict__ out_codes,
    unsigned char* __restrict__ out_sf,
    unsigned int rows,
    unsigned int part_rows,
    unsigned int K,
    float act_limit) {
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int m0 = blockIdx.y * 128u;
    if (m0 >= rows || n0 >= part_rows) return;
    const unsigned int m_valid = min(128u, rows - m0);
    const unsigned int n_valid = min(128u, part_rows - n0);

    extern __shared__ __align__(16) unsigned char sm[];
    const unsigned int sm_at = (unsigned int)__cvta_generic_to_shared(sm);
    constexpr unsigned int ST = 128u * 128u;          // 16,384 B
    constexpr unsigned int OFF_A = 0u;
    constexpr unsigned int OFF_W1 = 2u * ST;          // 32,768 B
    constexpr unsigned int OFF_W3 = 4u * ST;          // 65,536 B
    constexpr unsigned int OFF_SFA = 6u * ST;         // 98,304 B (2 * 512 B = 1,024 B)
    constexpr unsigned int OFF_SF1 = OFF_SFA + 1024u; // 99,328 B (2 * 16 B = 32 B)
    constexpr unsigned int OFF_SF3 = OFF_SF1 + 32u;   // 99,360 B (2 * 16 B = 32 B) -> 99,392 B

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int mw = warp >> 2;
    const unsigned int nw = warp & 3u;
    const unsigned int wm = mw * 32u;
    const unsigned int wn = nw * 32u;
    const unsigned int n_steps = K >> 7;
    const unsigned int sb_k = K >> 5;
    const unsigned int act_sb = part_rows >> 5;

    if (m_valid < 128u) {
        for (unsigned int u = tid + m_valid * 8u; u < 128u * 8u; u += 512u) {
            const unsigned int mr = u >> 3, c = u & 7u, sw = c ^ (mr & 7u);
            reinterpret_cast<uint4*>(sm + OFF_A)[mr * 8u + sw] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(sm + OFF_A + ST)[mr * 8u + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue = [&](unsigned int st, unsigned int ks) {
        const unsigned int k_off = ks << 7;
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            const unsigned int u = it * 512u + tid;
            const unsigned int r = u >> 3, c = u & 7u, sw = (c ^ (r & 7u)) << 4;
            if (r < m_valid) {
                pm_cp16(
                    sm_at + OFF_A + st * ST + r * 128u + sw,
                    codes + (size_t)(m0 + r) * K + k_off + (c << 4));
            }
            if (r < n_valid) {
                pm_cp16(
                    sm_at + OFF_W1 + st * ST + r * 128u + sw,
                    w1_data + (size_t)(n0 + r) * K + k_off + (c << 4));
                pm_cp16(
                    sm_at + OFF_W3 + st * ST + r * 128u + sw,
                    w3_data + (size_t)(n0 + r) * K + k_off + (c << 4));
            }
        }
        pm_cp_commit();
        unsigned int* sfa_s = reinterpret_cast<unsigned int*>(sm + OFF_SFA + st * 512u);
        unsigned int* sf1_s = reinterpret_cast<unsigned int*>(sm + OFF_SF1 + st * 16u);
        unsigned int* sf3_s = reinterpret_cast<unsigned int*>(sm + OFF_SF3 + st * 16u);
        if (tid < 128u) {
            sfa_s[tid] = (tid < m_valid)
                ? __ldg(reinterpret_cast<const unsigned int*>(
                      sfa + (size_t)(m0 + tid) * sb_k + (ks << 2)))
                : 0x7F7F7F7Fu;
        } else if (tid < 132u) {
            const unsigned int nb = tid - 128u;
            sf1_s[nb] = (nb * 32u < n_valid)
                ? __ldg(reinterpret_cast<const unsigned int*>(
                      w1_sf + (size_t)(n0 + nb * 32u) * sb_k + (ks << 2)))
                : 0x7F7F7F7Fu;
        } else if (tid < 136u) {
            const unsigned int nb = tid - 132u;
            sf3_s[nb] = (nb * 32u < n_valid)
                ? __ldg(reinterpret_cast<const unsigned int*>(
                      w3_sf + (size_t)(n0 + nb * 32u) * sb_k + (ks << 2)))
                : 0x7F7F7F7Fu;
        }
    };

    float acc1[2][4][4], acc3[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc1[mi][ni][q] = 0.0f;
                acc3[mi][ni][q] = 0.0f;
            }

    issue(0u, 0u);
    pm_cp_wait0();
    __syncthreads();
    const unsigned int a_lr = lane & 15u, a_lc = lane >> 4;
    const unsigned int b_lr = (lane & 7u) + ((lane & 16u) ? 8u : 0u), b_lc = (lane >> 3) & 1u;
    const unsigned int as_off = g + 8u * (t & 1u);
    unsigned int cur = 0u;

    #pragma unroll 1
    for (unsigned int ks = 0u; ks < n_steps; ++ks) {
        const unsigned int nxt = cur ^ 1u;
        if (ks + 1u < n_steps) issue(nxt, ks + 1u);
        const unsigned int a_st = sm_at + OFF_A + cur * ST;
        const unsigned int w1_st = sm_at + OFF_W1 + cur * ST;
        const unsigned int w3_st = sm_at + OFF_W3 + cur * ST;
        const unsigned int* sfa_s = reinterpret_cast<const unsigned int*>(sm + OFF_SFA + cur * 512u);
        const unsigned int sa0_pk = sfa_s[wm + 0u + as_off];
        const unsigned int sa1_pk = sfa_s[wm + 16u + as_off];
        const unsigned int sb1_pk = reinterpret_cast<const unsigned int*>(sm + OFF_SF1 + cur * 16u)[nw];
        const unsigned int sb3_pk = reinterpret_cast<const unsigned int*>(sm + OFF_SF3 + cur * 16u)[nw];
        #pragma unroll
        for (unsigned int k32 = 0u; k32 < 4u; ++k32) {
            const unsigned int sh = k32 * 8u;
            const unsigned int sa0 = (sa0_pk >> sh) & 0xFFu;
            const unsigned int sa1 = (sa1_pk >> sh) & 0xFFu;
            const unsigned int sb1 = (sb1_pk >> sh) & 0xFFu;
            const unsigned int sb3 = (sb3_pk >> sh) & 0xFFu;
            unsigned int a0[4], a1[4], b0[4], b1[4];
            const unsigned int r0 = wm + 0u + a_lr, r1 = wm + 16u + a_lr;
            pm_ldmatrix_x4(a0, a_st + r0 * 128u + (((k32 * 2u + a_lc) ^ (r0 & 7u)) << 4));
            pm_ldmatrix_x4(a1, a_st + r1 * 128u + (((k32 * 2u + a_lc) ^ (r1 & 7u)) << 4));
            const unsigned int br0 = wn + b_lr, br1 = wn + 16u + b_lr;
            pm_ldmatrix_x4(b0, w1_st + br0 * 128u + (((k32 * 2u + b_lc) ^ (br0 & 7u)) << 4));
            pm_ldmatrix_x4(b1, w1_st + br1 * 128u + (((k32 * 2u + b_lc) ^ (br1 & 7u)) << 4));
            pm_mma_fp8_c(acc1[0][0], a0, b0[0], b0[1], sa0, sb1);
            pm_mma_fp8_c(acc1[1][0], a1, b0[0], b0[1], sa1, sb1);
            pm_mma_fp8_c(acc1[0][1], a0, b0[2], b0[3], sa0, sb1);
            pm_mma_fp8_c(acc1[1][1], a1, b0[2], b0[3], sa1, sb1);
            pm_mma_fp8_c(acc1[0][2], a0, b1[0], b1[1], sa0, sb1);
            pm_mma_fp8_c(acc1[1][2], a1, b1[0], b1[1], sa1, sb1);
            pm_mma_fp8_c(acc1[0][3], a0, b1[2], b1[3], sa0, sb1);
            pm_mma_fp8_c(acc1[1][3], a1, b1[2], b1[3], sa1, sb1);

            pm_ldmatrix_x4(b0, w3_st + br0 * 128u + (((k32 * 2u + b_lc) ^ (br0 & 7u)) << 4));
            pm_ldmatrix_x4(b1, w3_st + br1 * 128u + (((k32 * 2u + b_lc) ^ (br1 & 7u)) << 4));
            pm_mma_fp8_c(acc3[0][0], a0, b0[0], b0[1], sa0, sb3);
            pm_mma_fp8_c(acc3[1][0], a1, b0[0], b0[1], sa1, sb3);
            pm_mma_fp8_c(acc3[0][1], a0, b0[2], b0[3], sa0, sb3);
            pm_mma_fp8_c(acc3[1][1], a1, b0[2], b0[3], sa1, sb3);
            pm_mma_fp8_c(acc3[0][2], a0, b1[0], b1[1], sa0, sb3);
            pm_mma_fp8_c(acc3[1][2], a1, b1[0], b1[1], sa1, sb3);
            pm_mma_fp8_c(acc3[0][3], a0, b1[2], b1[3], sa0, sb3);
            pm_mma_fp8_c(acc3[1][3], a1, b1[2], b1[3], sa1, sb3);
        }
        cur = nxt;
        if (ks + 1u < n_steps) {
            pm_cp_wait0();
            __syncthreads();
        }
    }
    __syncthreads();
    const uint64_t ef = pm_evict_first();
    if (wn < n_valid) {
        const unsigned int out_blk = (n0 + wn) >> 5;
        auto stage_row = [&](unsigned int r_loc, int mi, int half) {
            const bool valid = (r_loc < m_valid);
            float v[8], amax = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                v[2 * ni] = pm_swiglu_one(
                    pm_bf16(acc1[mi][ni][half * 2 + 0]),
                    pm_bf16(acc3[mi][ni][half * 2 + 0]), 1.0f, act_limit);
                v[2 * ni + 1] = pm_swiglu_one(
                    pm_bf16(acc1[mi][ni][half * 2 + 1]),
                    pm_bf16(acc3[mi][ni][half * 2 + 1]), 1.0f, act_limit);
                amax = fmaxf(amax, fmaxf(fabsf(v[2 * ni]), fabsf(v[2 * ni + 1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (!valid) return;
            const unsigned char sf_byte = pm_fp8_scale_byte(amax);
            const float inv_s = pm_fp8_inv_scale(sf_byte);
            unsigned short* dst = reinterpret_cast<unsigned short*>(sm + r_loc * 128u + wn);
            dst[0u + t] = pm_cvt_f32x2_e4m3x2(v[0] * inv_s, v[1] * inv_s);
            dst[4u + t] = pm_cvt_f32x2_e4m3x2(v[2] * inv_s, v[3] * inv_s);
            dst[8u + t] = pm_cvt_f32x2_e4m3x2(v[4] * inv_s, v[5] * inv_s);
            dst[12u + t] = pm_cvt_f32x2_e4m3x2(v[6] * inv_s, v[7] * inv_s);
            if (t == 0u) {
                pm_st_u8_pol(out_sf + (size_t)(m0 + r_loc) * act_sb + out_blk, sf_byte, ef);
            }
        };
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const unsigned int r0 = wm + (unsigned int)mi * 16u + g;
            stage_row(r0, mi, 0);
            stage_row(r0 + 8u, mi, 1);
        }
    }
    __syncthreads();
    const unsigned int n16_valid = n_valid >> 4;
    const unsigned int tot_u4 = m_valid * n16_valid;
    for (unsigned int u = tid; u < tot_u4; u += 512u) {
        const unsigned int r = u / n16_valid;
        const unsigned int c = u - r * n16_valid;
        pm_st_u4_pol(
            reinterpret_cast<uint4*>(out_codes + (size_t)(m0 + r) * part_rows + n0) + c,
            reinterpret_cast<const uint4*>(sm + r * 128u)[c], ef);
    }
}
