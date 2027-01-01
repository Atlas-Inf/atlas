// SPDX-License-Identifier: AGPL-3.0-only
// 64-token SOA FP8 E4M3 KV + Indexer K cache and tensor-core sparse attention/indexer.
//
// Super-block layout (64 tokens = 49,152 B = 64 * 768 B; 16,384 tokens = 12 MiB = 6 * 2 MiB VMM):
//   [0      .. 16384): K_fp8 [64][256]  (E4M3)
//   [16384  .. 32768): V_fp8 [64][256]  (E4M3)
//   [32768  .. 40960): IK_fp8[64][128]  (E4M3, 8 KiB contiguous per 64 keys!)
//   [40960  .. 41216): K_sc  [64]       (FP32 amax/448)
//   [41216  .. 41472): V_sc  [64]       (FP32 amax/448)
//   [41472  .. 41728): IK_sc [64]       (FP32 amax/448)
//
// Eliminates on-the-fly key quantization in nano_index_tile64_fp8, halves K/V/IK memory
// footprint and bandwidth, aligns IK reads to 8 KiB contiguous bursts, and pairs with
// BF16 scores + per-64-key block_max pruning in nano_window_select_bf16.
#pragma once

namespace nano_fp8_kv {
constexpr size_t ROW_BYTES = 768u;
constexpr size_t BLK_BYTES = 64u * ROW_BYTES; // 49,152 B
constexpr size_t OFF_K     = 0u;
constexpr size_t OFF_V     = 16384u;
constexpr size_t OFF_IK    = 32768u;
constexpr size_t OFF_K_SC  = 40960u;
constexpr size_t OFF_V_SC  = 41216u;
constexpr size_t OFF_IK_SC = 41472u;

__device__ __forceinline__ size_t bank_off(const int* p, int r) {
    if (p[0] >= 0) return 0u;
    if (p[0] == -100) return (size_t)p[2 + 2 * r] * (size_t)p[1] * ROW_BYTES;
    return (size_t)p[2 + 4 * (r / (-p[0]))] * (size_t)p[1] * ROW_BYTES;
}

__device__ __forceinline__ float max32(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, i));
    return x;
}

__device__ __forceinline__ float max256(float v) {
    __shared__ float p[8];
    const int i = threadIdx.x;
    v = max32(v);
    __syncthreads();
    if (!(i & 31)) p[i >> 5] = v;
    __syncthreads();
    return max32((i & 31) < 8 ? p[i & 31] : 0.f);
}

__device__ __forceinline__ unsigned short bf16_rank_u16(unsigned short b) {
    if (b == 0x8000u) b = 0u; // normalize -0.0 == +0.0
    return (b & 0x8000u) ? (unsigned short)(~b) : (unsigned short)(b | 0x8000u);
}

// Convert FP32 indexer score -> monotonic 1-byte E4M3 (scaled x0.25 -> [-1792, +1792]) rank in [0x01..0xFE].
__device__ __forceinline__ unsigned char score_f32_to_rank_u8(float v) {
    const unsigned char b =
        (unsigned char)__nv_cvt_float_to_fp8(v * 0.25f, __NV_SATFINITE, __NV_E4M3);
    if ((b & 0x7Fu) == 0u) return 0x80u;
    return (b & 0x80u) ? (unsigned char)(~b) : (unsigned char)(b | 0x80u);
}

__device__ __forceinline__ float e4m3_to_f32(unsigned char b) {
    return (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
}

__device__ __forceinline__ unsigned int e4m3x2_to_bf16x2(unsigned char a, unsigned char b) {
    const unsigned short p = (unsigned short)a | ((unsigned short)b << 8);
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned int*>(&bf);
}

__device__ __forceinline__ void store_fp8_row(
    const B* k_row, const B* v_row, const B* ik_row,
    unsigned char* sb, int off
) {
    const int i = threadIdx.x;
    // K [256]
    {
        const float fk = float(k_row[i]);
        const float amax = max256(fabsf(fk));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        sb[OFF_K + (size_t)off * 256u + i] =
            (unsigned char)__nv_cvt_float_to_fp8(fk * inv, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) reinterpret_cast<float*>(sb + OFF_K_SC)[off] = sc;
    }
    // V [256]
    {
        const float fv = float(v_row[i]);
        const float amax = max256(fabsf(fv));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        sb[OFF_V + (size_t)off * 256u + i] =
            (unsigned char)__nv_cvt_float_to_fp8(fv * inv, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) reinterpret_cast<float*>(sb + OFF_V_SC)[off] = sc;
    }
    // IK [128]
    {
        const float fik = (i < 128) ? float(ik_row[i]) : 0.f;
        const float amax = max256(fabsf(fik));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        if (i < 128) {
            sb[OFF_IK + (size_t)off * 128u + i] =
                (unsigned char)__nv_cvt_float_to_fp8(fik * inv, __NV_SATFINITE, __NV_E4M3);
        }
        if (i == 0) reinterpret_cast<float*>(sb + OFF_IK_SC)[off] = sc;
    }
}
} // namespace nano_fp8_kv

// Quantize and write K, V, IK into 64-token SOA FP8 super-block.
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_cache_fp8(
    const B* __restrict__ k, const B* __restrict__ v, const B* __restrict__ ik,
    unsigned char* __restrict__ cache, const int* __restrict__ pos
) {
    atlas_pdl_enter();
    using namespace nano_fp8_kv;
    const int r = blockIdx.x;
    const int tp = nano_pos(pos, r);
    unsigned char* sb = cache + bank_off(pos, r) + (size_t)(tp >> 6) * BLK_BYTES;
    store_fp8_row(k + (size_t)r * 256u, v + (size_t)r * 256u, ik + (size_t)r * 128u, sb, tp & 63);
}

// Strided variant for fused [m, 4608] Sparse QKV layout (q=0..4095, k=4096..4351, v=4352..4607).
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_cache_fp8_strided(
    const B* __restrict__ qkv, const B* __restrict__ ik,
    unsigned char* __restrict__ cache, const int* __restrict__ pos
) {
    using namespace nano_fp8_kv;
    const int r = blockIdx.x;
    const int tp = nano_pos(pos, r);
    unsigned char* sb = cache + bank_off(pos, r) + (size_t)(tp >> 6) * BLK_BYTES;
    const B* row = qkv + (size_t)r * 4608u;
    store_fp8_row(row + 4096u, row + 4352u, ik + (size_t)r * 128u, sb, tp & 63);
}

// Quantize and write S <= 16 tree rows into per-layer scratch super-block at row_off + r.
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_cache_tree_fp8(
    const B* __restrict__ k, const B* __restrict__ v, const B* __restrict__ ik,
    unsigned char* __restrict__ tree_sb, int row_off
) {
    atlas_pdl_enter();
    using namespace nano_fp8_kv;
    const int r = blockIdx.x;
    store_fp8_row(k + (size_t)r * 256u, v + (size_t)r * 256u, ik + (size_t)r * 128u, tree_sb, row_off + r);
}

// Commit (a + 1) winning tree KV rows from FP8 scratch super-blocks into main FP8 KV bank.
// Grid: (8, 16, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_tree_commit_kv_fp8(
    unsigned char* __restrict__ kv, const unsigned char* __restrict__ tree_kv,
    const int* __restrict__ p, const int* __restrict__ win_path,
    const int* __restrict__ ids, int kv_stride
) {
    using namespace nano_fp8_kv;
    const int layer = blockIdx.x;
    const int t = blockIdx.y;
    const int a = ids[NANO_OUT_OFF];
    if (t > a) return;
    const int slot = p[2], bank_stride = p[1], base_pos = p[3];
    const int src_r = win_path[t];
    const int dst_pos = base_pos + t;
    const unsigned char* src_sb = tree_kv + (size_t)layer * BLK_BYTES;
    unsigned char* dst_sb = kv
        + ((size_t)slot * bank_stride + (size_t)layer * kv_stride) * ROW_BYTES
        + (size_t)(dst_pos >> 6) * BLK_BYTES;
    const int dst_o = dst_pos & 63;
    const int i = threadIdx.x;
    dst_sb[OFF_K + (size_t)dst_o * 256u + i] = src_sb[OFF_K + (size_t)src_r * 256u + i];
    dst_sb[OFF_V + (size_t)dst_o * 256u + i] = src_sb[OFF_V + (size_t)src_r * 256u + i];
    if (i < 128) dst_sb[OFF_IK + (size_t)dst_o * 128u + i] = src_sb[OFF_IK + (size_t)src_r * 128u + i];
    if (i == 0) {
        reinterpret_cast<float*>(dst_sb + OFF_K_SC)[dst_o] =
            reinterpret_cast<const float*>(src_sb + OFF_K_SC)[src_r];
        reinterpret_cast<float*>(dst_sb + OFF_V_SC)[dst_o] =
            reinterpret_cast<const float*>(src_sb + OFF_V_SC)[src_r];
        reinterpret_cast<float*>(dst_sb + OFF_IK_SC)[dst_o] =
            reinterpret_cast<const float*>(src_sb + OFF_IK_SC)[src_r];
    }
}

// Pre-quantize indexer queries Q[m, 4, 128] BF16 -> Q_fp8[m, 4, 128] E4M3 + Q_gsc[m, 4] (q_sc * g)
// ONCE per layer (~0.15 ms) so the K-looping indexer never re-reads or re-quantizes Q from DRAM.
// Grid: (m, 1, 1), Block: (128, 1, 1) (1 warp per head h=0..3).
extern "C" __global__ void nano_quant_idx_q_fp8(
    const B* __restrict__ q,
    const B* __restrict__ g,
    unsigned char* __restrict__ q_fp8,
    float* __restrict__ q_gsc
) {
    using namespace nano_fp8_kv;
    const int t = blockIdx.x;
    const int h = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint2 raw = *reinterpret_cast<const uint2*>(q + ((size_t)t * 4u + h) * 128u + lane * 4u);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(hb[0]);
    const float2 f1 = __bfloat1622float2(hb[1]);
    const float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float amax = max32(local_max);
    const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
    const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
    unsigned short p0, p1;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(f0.y * inv), "f"(f0.x * inv));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(f1.y * inv), "f"(f1.x * inv));
    *reinterpret_cast<unsigned int*>(q_fp8 + ((size_t)t * 4u + h) * 128u + lane * 4u) =
        (unsigned int)p0 | ((unsigned int)p1 << 16);
    if (lane == 0) {
        q_gsc[(size_t)t * 4u + h] = sc * float(g[(size_t)t * 4u + h]);
    }
}

// K-looping SM121 FP8 sparse indexer writing 1-byte monotonic E4M3 rank scores (scores_u8)
// + per-64-key blk_max_u8. Double-buffered cp.async on IK_fp8[2][64][128] + XOR-swizzled 128B rows
// overlap 100% of next super-block DRAM reads with FP8 MMA + epilogue with 0 SMEM bank conflicts.
// Grid: (ceil(ceil(end/64)/16), ceil(rows/64), 1), Block: (256, 1, 1). Dynamic SMEM = 55,296 B.
extern "C" __global__ void __launch_bounds__(256, 1) nano_index_kloop_u8_fp8_kv(
    const unsigned char* __restrict__ q_fp8,
    const float* __restrict__ q_gsc,
    const unsigned char* __restrict__ cache,
    unsigned char* __restrict__ scores_u8,
    unsigned char* __restrict__ blk_max_u8,
    const int* __restrict__ pos,
    int cap,
    int start,
    int rows
) {
    using namespace nano_fp8_kv;
    constexpr int K_PER_CTA = 16;
    const int row0 = blockIdx.y * 64;
    if (row0 >= rows) return;
    const int p0 = pos[0];
    const int max_vis = p0 + start + min(row0 + 63, rows - 1) + 1;
    const int blk_start = blockIdx.x * K_PER_CTA;
    if (max_vis <= 2048 || blk_start * 64 >= max_vis) return;
    const int max_blk = (max_vis + 63) >> 6;
    const int blk_end = min(blk_start + K_PER_CTA, max_blk);
    const int nblks = (cap + 63) >> 6;

    struct IdxU8Smem {
        unsigned char q[4][64][128];   // 32,768 B (XOR-swizzled 128B rows, 0 bank conflicts)
        unsigned char k[2][64][128];   // 16,384 B (2-stage cp.async XOR-swizzled IK_fp8)
        unsigned char out[64][64];     //  4,096 B (separate from k so cp.async overlaps epilogue!)
        float qgsc[64][4];             //  1,024 B
        float ks[2][64];               //    512 B (2-stage cp.async IK_sc)
        unsigned int rmax[64][2];      //    512 B
    };
    static_assert(sizeof(IdxU8Smem) == 55296u, "IdxU8Smem must match dynamic shared_mem(55296)");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    IdxU8Smem& sm = *reinterpret_cast<IdxU8Smem*>(smem_raw);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int wq = warp >> 1, wk = warp & 1;

    auto issue_k = [&](int blk, int st) __attribute__((always_inline)) {
        const unsigned char* sb = cache + (size_t)blk * BLK_BYTES;
        const unsigned char* ik_src = sb + OFF_IK;
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int kr = idx >> 3, c16_i = idx & 7;
            const int swz = (c16_i ^ (kr & 7)) << 4;
            const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&sm.k[st][kr][swz]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(dst), "l"(ik_src + (size_t)kr * 128u + (size_t)c16_i * 16u));
        }
        if (tid < 16) {
            const unsigned int dst = (unsigned int)__cvta_generic_to_shared(&sm.ks[st][tid * 4]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                         :: "r"(dst), "l"(sb + OFF_IK_SC + (size_t)tid * 16u));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Overlap first K block load with Q load!
    issue_k(blk_start, 0);

    #pragma unroll
    for (int idx = tid; idx < 4 * 64 * 8; idx += 256) {
        const int h = idx >> 9;
        const int lr = (idx >> 3) & 63;
        const int c16_i = idx & 7;
        const int swz = (c16_i ^ (lr & 7)) << 4;
        const int gi = start + min(row0 + lr, rows - 1);
        *reinterpret_cast<uint4*>(&sm.q[h][lr][swz]) =
            *reinterpret_cast<const uint4*>(q_fp8 + ((size_t)gi * 4u + h) * 128u + (size_t)c16_i * 16u);
    }
    {
        const int lr = tid >> 2, h = tid & 3;
        const int gi = start + min(row0 + lr, rows - 1);
        sm.qgsc[lr][h] = q_gsc[(size_t)gi * 4u + h];
    }

    const int q_lrow = wq * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_c16_b = (lane >> 4);
    const int k_lrow = wk * 32 + (lane & 7);
    const int k_c16_b = ((lane >> 3) & 1);
    const int lr0 = wq * 16 + r;
    const int lr1 = lr0 + 8;
    const int vis0 = p0 + start + row0 + lr0 + 1;
    const int vis1 = p0 + start + row0 + lr1 + 1;

    #pragma unroll 1
    for (int col_blk = blk_start; col_blk < blk_end; ++col_blk) {
        const int st = (col_blk - blk_start) & 1;
        const bool has_next = (col_blk + 1 < blk_end);
        if (has_next) {
            issue_k(col_blk + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        const int col0 = col_blk * 64;
        float totals[4][4] = {};
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot[4][4] = {};
            #pragma unroll
            for (int k2 = 0; k2 < 8; k2 += 2) {
                const int qc16 = (k2 + q_c16_b) ^ (q_lrow & 7);
                unsigned a0, a1, a2, a3;
                const unsigned qa = (unsigned)__cvta_generic_to_shared(&sm.q[h][q_lrow][qc16 << 4]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                const int kc16 = (k2 + k_c16_b) ^ (k_lrow & 7);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned b0, b1;
                    const unsigned kb = (unsigned)__cvta_generic_to_shared(&sm.k[st][k_lrow + j * 8][kc16 << 4]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(kb));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(dot[j][0]), "+f"(dot[j][1]), "+f"(dot[j][2]), "+f"(dot[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            const float qg0 = sm.qgsc[lr0][h], qg1 = sm.qgsc[lr1][h];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kc = wk * 32 + j * 8 + c * 2;
                const float ks0 = sm.ks[st][kc], ks1 = sm.ks[st][kc + 1];
                totals[j][0] += fmaxf(dot[j][0], 0.f) * (qg0 * ks0);
                totals[j][1] += fmaxf(dot[j][1], 0.f) * (qg0 * ks1);
                totals[j][2] += fmaxf(dot[j][2], 0.f) * (qg1 * ks0);
                totals[j][3] += fmaxf(dot[j][3], 0.f) * (qg1 * ks1);
            }
        }

        unsigned int rm0 = 0u, rm1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lc = wk * 32 + j * 8 + c * 2;
            const int col_a = col0 + lc, col_b = col_a + 1;
            const unsigned char r0 = score_f32_to_rank_u8(totals[j][0]);
            const unsigned char r1 = score_f32_to_rank_u8(totals[j][1]);
            const unsigned char r2 = score_f32_to_rank_u8(totals[j][2]);
            const unsigned char r3 = score_f32_to_rank_u8(totals[j][3]);
            sm.out[lr0][lc]     = r0;
            sm.out[lr0][lc + 1] = r1;
            sm.out[lr1][lc]     = r2;
            sm.out[lr1][lc + 1] = r3;
            if (col_a < vis0) rm0 = max(rm0, (unsigned int)r0);
            if (col_b < vis0) rm0 = max(rm0, (unsigned int)r1);
            if (col_a < vis1) rm1 = max(rm1, (unsigned int)r2);
            if (col_b < vis1) rm1 = max(rm1, (unsigned int)r3);
        }
        rm0 = max(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = max(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = max(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = max(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (c == 0) {
            sm.rmax[lr0][wk] = rm0;
            sm.rmax[lr1][wk] = rm1;
        }
        __syncthreads();

        if (tid < 64) {
            const int gi = row0 + tid;
            const int vis = p0 + start + gi + 1;
            if (gi < rows && vis > 2048 && col0 < vis) {
                blk_max_u8[(size_t)gi * nblks + col_blk] =
                    (unsigned char)max(sm.rmax[tid][0], sm.rmax[tid][1]);
            }
        }
        {
            const int lr = tid >> 2, c16 = (tid & 3) * 16;
            const int gi = row0 + lr;
            if (gi < rows) {
                const int vis = p0 + start + gi + 1;
                if (vis > 2048) {
                    const int col = col0 + c16;
                    if (col + 16 <= vis) {
                        *reinterpret_cast<uint4*>(scores_u8 + (size_t)gi * cap + col) =
                            *reinterpret_cast<const uint4*>(&sm.out[lr][c16]);
                    } else {
                        for (int d = 0; d < 16 && col + d < vis; ++d) {
                            scores_u8[(size_t)gi * cap + col + d] = sm.out[lr][c16 + d];
                        }
                    }
                }
            }
        }
    }
}

// High-bandwidth 1-byte exact top-2048 selector:
//   - 8 warp-private 256-bin histograms with 32-bit zero/run collapse + 128-bit uint4 loads
//   - SINGLE order-preserving sorted gather directly into s_sel[g_rank + min(e_rank, need0)]
//     (zero atomics in pass 2, ZERO 66-barrier bitonic sort, coalesced uint4 output writes!)
// Grid: (rows, 1, 1), Block: (256, 1, 1). Static SMEM = 18,560 B (4 blocks/SM).
extern "C" __global__ void __launch_bounds__(256, 4) nano_window_select_u8(
    const unsigned char* __restrict__ scores_all,
    const unsigned char* __restrict__ blk_max_all,
    int* __restrict__ ids,
    const int* __restrict__ pos,
    int cap,
    int start
) {
    using namespace nano_fp8_kv;
    const int row = blockIdx.x;
    const int t = row + start;
    const int n = pos[0] + t + 1;
    if (n <= 2048) return;

    const int nblks = (cap + 63) >> 6;
    const int live_blks = (n + 63) >> 6;
    const unsigned char* scores = scores_all + (size_t)row * cap;
    const unsigned char* bmax = blk_max_all + (size_t)row * nblks;
    int* sel = ids + (size_t)t * 2048;

    __shared__ unsigned int w_hist[8][256];      // 8,192 B (private per warp!)
    __shared__ unsigned int s_hist[256];         // 1,024 B
    __shared__ __align__(16) int s_sel[2048];    // 8,192 B
    __shared__ int s_live[256];                  // 1,024 B (compacted live super-blocks)
    __shared__ unsigned int s_wsum[2][8];        //    64 B (double-buffered warp totals)
    __shared__ unsigned int s_wcnt[8];           //    32 B
    __shared__ int s_b0, s_need0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    #pragma unroll
    for (int w = 0; w < 8; ++w) w_hist[w][tid] = 0u;
    __syncthreads();

    // Pass 1: 16 scores per uint4 into warp-private 256-bin histograms with 4-byte fast paths.
    unsigned int zeros = 0u;
    auto tally_word = [&](unsigned int word) __attribute__((always_inline)) {
        if (word == 0x80808080u) {
            zeros += 4u;
            return;
        }
        const unsigned int b0 = word & 0xFFu;
        const unsigned int b1 = (word >> 8) & 0xFFu;
        const unsigned int b2 = (word >> 16) & 0xFFu;
        const unsigned int b3 = word >> 24;
        if (b0 == b1 && b2 == b3 && b0 == b2) {
            atomicAdd(&w_hist[warp][b0], 4u);
            return;
        }
        if (b0 == 0x80u) zeros++; else atomicAdd(&w_hist[warp][b0], 1u);
        if (b1 == 0x80u) zeros++; else atomicAdd(&w_hist[warp][b1], 1u);
        if (b2 == 0x80u) zeros++; else atomicAdd(&w_hist[warp][b2], 1u);
        if (b3 == 0x80u) zeros++; else atomicAdd(&w_hist[warp][b3], 1u);
    };
    const int n16 = n >> 4;
    const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(scores);
    for (int i16 = tid; i16 < n16; i16 += 256) {
        const uint4 v = s16[i16];
        tally_word(v.x);
        tally_word(v.y);
        tally_word(v.z);
        tally_word(v.w);
    }
    const int tail0 = n16 << 4;
    if (tail0 + tid < n) {
        const unsigned int b = (unsigned int)scores[tail0 + tid];
        if (b == 0x80u) zeros++; else atomicAdd(&w_hist[warp][b], 1u);
    }
    if (zeros) atomicAdd(&w_hist[warp][0x80u], zeros);
    __syncthreads();

    // Reduce 8 warp histograms -> s_hist[0..255].
    {
        unsigned int tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += w_hist[w][tid];
        s_hist[tid] = tot;
    }
    __syncthreads();

    // Warp 0 finds exact cutoff bin s_b0 and tie quota s_need0 in 15 cycles.
    if (tid < 32) {
        int chunk_sum = 0;
        const int hi = 255 - tid * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) chunk_sum += (int)s_hist[hi - i];
        int excl = chunk_sum;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, excl, d);
            if (tid >= d) excl += v;
        }
        const int before = excl - chunk_sum;
        if (before < 2048 && excl >= 2048) {
            int rem = 2048 - before;
            for (int i = 0; i < 8; ++i) {
                const int bin = hi - i;
                const int c = (int)s_hist[bin];
                if (c >= rem) {
                    s_b0 = bin;
                    s_need0 = rem;
                    break;
                }
                rem -= c;
            }
        }
    }
    __syncthreads();

    const unsigned char b0 = (unsigned char)s_b0;
    const int need0 = s_need0;

    // Pass 2: Single ascending order-preserving gather (16 live super-blocks = 1024 keys per barrier).
    // Every kept key lands directly at its exact sorted rank `g_rank + min(e_rank, need0)` — ZERO bitonic sort!
    int tot_gt = 0, tot_eq = 0;
    int phase = 0;
    for (int sb_chunk = 0; sb_chunk < live_blks && (tot_gt + min(tot_eq, need0)) < 2048; sb_chunk += 256) {
        const int sb = sb_chunk + tid;
        const bool need_eq = (tot_eq < need0);
        const bool keep = (sb < live_blks) && (need_eq ? (bmax[sb] >= b0) : (bmax[sb] > b0));
        const unsigned int km = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) s_wcnt[warp] = (unsigned int)__popc(km);
        __syncthreads();
        int w_off = 0, nlive = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = (int)s_wcnt[w];
            if (w < warp) w_off += c;
            nlive += c;
        }
        if (keep) {
            s_live[w_off + __popc(km & ((1u << lane) - 1u))] = sb;
        }
        __syncthreads();

        for (int bi = 0; bi < nlive && (tot_gt + min(tot_eq, need0)) < 2048; bi += 16) {
            const int b_local = tid >> 4;
            const int k4 = (tid & 15) * 4;
            unsigned int gt_m = 0u, eq_m = 0u;
            int base_idx = 0;
            if (bi + b_local < nlive) {
                const int blk = s_live[bi + b_local];
                base_idx = blk * 64 + k4;
                if (base_idx + 4 <= n) {
                    const unsigned int word = *reinterpret_cast<const unsigned int*>(scores + base_idx);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned char v = (unsigned char)((word >> (j * 8)) & 0xFFu);
                        if (v > b0) gt_m |= (1u << j);
                        else if (v == b0) eq_m |= (1u << j);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (base_idx + j < n) {
                            const unsigned char v = scores[base_idx + j];
                            if (v > b0) gt_m |= (1u << j);
                            else if (v == b0) eq_m |= (1u << j);
                        }
                    }
                }
            }
            const unsigned int my_gt = (unsigned int)__popc(gt_m);
            const unsigned int my_eq = (unsigned int)__popc(eq_m);
            const unsigned int my_pack = (my_gt << 16) | my_eq;
            unsigned int pack = my_pack;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const unsigned int up = __shfl_up_sync(0xffffffffu, pack, d);
                if (lane >= d) pack += up;
            }
            if (lane == 31) s_wsum[phase][warp] = pack;
            __syncthreads();
            unsigned int w_pre = 0u, w_tot = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const unsigned int v = s_wsum[phase][w];
                if (w < warp) w_pre += v;
                w_tot += v;
            }
            const unsigned int excl_pack = w_pre + (pack - my_pack);
            int g_rank = tot_gt + (int)(excl_pack >> 16);
            int e_rank = tot_eq + (int)(excl_pack & 0xFFFFu);
            if (gt_m | eq_m) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((gt_m >> j) & 1u) {
                        s_sel[g_rank + min(e_rank, need0)] = base_idx + j;
                        g_rank++;
                    } else if ((eq_m >> j) & 1u) {
                        if (e_rank < need0) {
                            s_sel[g_rank + e_rank] = base_idx + j;
                        }
                        e_rank++;
                    }
                }
            }
            tot_gt += (int)(w_tot >> 16);
            tot_eq += (int)(w_tot & 0xFFFFu);
            phase ^= 1;
        }
        if (sb_chunk + 256 < live_blks) __syncthreads();
    }
    __syncthreads();

    // Coalesced 128-bit uint4 output writes (2048 ints = 512 uint4s = 2 uint4s/thread).
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int u4 = tid + rep * 256;
        *reinterpret_cast<uint4*>(sel + u4 * 4) = *reinterpret_cast<const uint4*>(s_sel + u4 * 4);
    }
}

// K-looping SM121 FP8 sparse indexer: keeps ALL 4 heads of 64 pre-quantized queries resident in SMEM
// across K_PER_CTA=16 consecutive 64-key super-blocks (1,024 keys/CTA), eliminating 4,096x Q DRAM
// re-reads and 4,096x Q re-quantizations + zero inter-head barriers + coalesced 128B uint4 writes!
// Grid: (ceil(ceil(end/64)/16), ceil(rows/64), 1), Block: (256, 1, 1). Static SMEM = 47,872 B <= 48 KB.
extern "C" __global__ void __launch_bounds__(256, 1) nano_index_kloop_fp8_kv(
    const unsigned char* __restrict__ q_fp8,
    const float* __restrict__ q_gsc,
    const unsigned char* __restrict__ cache,
    unsigned short* __restrict__ scores_bf16,
    unsigned short* __restrict__ blk_max_bf16,
    const int* __restrict__ pos,
    int cap,
    int start,
    int rows
) {
    using namespace nano_fp8_kv;
    constexpr int K_PER_CTA = 16;
    const int row0 = blockIdx.y * 64;
    if (row0 >= rows) return;
    const int p0 = pos[0];
    const int max_vis = p0 + start + min(row0 + 63, rows - 1) + 1;
    const int blk_start = blockIdx.x * K_PER_CTA;
    if (max_vis <= 2048 || blk_start * 64 >= max_vis) return;
    const int max_blk = (max_vis + 63) >> 6;
    const int blk_end = min(blk_start + K_PER_CTA, max_blk);
    const int nblks = (cap + 63) >> 6;

    __shared__ __align__(16) unsigned char s_q[4][64][144]; // 36,864 B (all 4 heads resident!)
    __shared__ __align__(16) union {
        unsigned char k[64][144];                           //  9,216 B
        unsigned short out[64][64];                         //  8,192 B (reused for uint4 store)
    } sm_k;
    __shared__ float s_ks[64];                              //    256 B
    __shared__ float s_qgsc[64][4];                         //  1,024 B
    __shared__ float s_rmax[64][2];                         //    512 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int wq = warp >> 1, wk = warp & 1;

    // Load ALL 4 heads of 64 pre-quantized queries ONCE per CTA (8 uint4 loads/thread).
    #pragma unroll
    for (int idx = tid; idx < 4 * 64 * 8; idx += 256) {
        const int h = idx >> 9;
        const int lr = (idx >> 3) & 63;
        const int c16 = (idx & 7) * 16;
        const int gi = start + min(row0 + lr, rows - 1);
        *reinterpret_cast<uint4*>(&s_q[h][lr][c16]) =
            *reinterpret_cast<const uint4*>(q_fp8 + ((size_t)gi * 4u + h) * 128u + c16);
    }
    {
        const int lr = tid >> 2, h = tid & 3;
        const int gi = start + min(row0 + lr, rows - 1);
        s_qgsc[lr][h] = q_gsc[(size_t)gi * 4u + h];
    }
    __syncthreads();

    const int q_lrow = wq * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol = 16 * (lane >> 4);
    const int k_lrow = wk * 32 + (lane & 7);
    const int k_lcol = 16 * ((lane >> 3) & 1);
    const int lr0 = wq * 16 + r;
    const int lr1 = lr0 + 8;
    const int vis0 = p0 + start + row0 + lr0 + 1;
    const int vis1 = p0 + start + row0 + lr1 + 1;

    #pragma unroll 1
    for (int col_blk = blk_start; col_blk < blk_end; ++col_blk) {
        const int col0 = col_blk * 64;
        // Coalesced 8 KiB burst load of IK_fp8[64][128] + 256 B IK_sc[64].
        const unsigned char* sb = cache + (size_t)col_blk * BLK_BYTES;
        const unsigned char* ik_src = sb + OFF_IK;
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int kr = idx >> 3, c16 = (idx & 7) * 16;
            *reinterpret_cast<uint4*>(&sm_k.k[kr][c16]) =
                *reinterpret_cast<const uint4*>(ik_src + (size_t)kr * 128u + c16);
        }
        if (tid < 64) {
            s_ks[tid] = reinterpret_cast<const float*>(sb + OFF_IK_SC)[tid];
        }
        __syncthreads();

        float totals[4][4] = {};
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot[4][4] = {};
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                unsigned a0, a1, a2, a3;
                const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[h][q_lrow][k + q_lcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned b0, b1;
                    const unsigned kb = (unsigned)__cvta_generic_to_shared(&sm_k.k[k_lrow + j * 8][k + k_lcol]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(kb));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(dot[j][0]), "+f"(dot[j][1]), "+f"(dot[j][2]), "+f"(dot[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            // Exact identity since q_sc >= 0 and k_sc >= 0: max(dot * q_sc * k_sc, 0) * g == max(dot, 0) * (q_sc * g) * k_sc.
            const float qg0 = s_qgsc[lr0][h], qg1 = s_qgsc[lr1][h];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kc = wk * 32 + j * 8 + c * 2;
                const float ks0 = s_ks[kc], ks1 = s_ks[kc + 1];
                totals[j][0] += fmaxf(dot[j][0], 0.f) * (qg0 * ks0);
                totals[j][1] += fmaxf(dot[j][1], 0.f) * (qg0 * ks1);
                totals[j][2] += fmaxf(dot[j][2], 0.f) * (qg1 * ks0);
                totals[j][3] += fmaxf(dot[j][3], 0.f) * (qg1 * ks1);
            }
        }
        __syncthreads();

        // Stage BF16 scores into sm_k.out[64][64] + exact per-64-key blk_max.
        float rm0 = -INFINITY, rm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lc = wk * 32 + j * 8 + c * 2;
            const int col_a = col0 + lc, col_b = col_a + 1;
            const B b0 = __float2bfloat16_rn(totals[j][0]);
            const B b1 = __float2bfloat16_rn(totals[j][1]);
            const B b2 = __float2bfloat16_rn(totals[j][2]);
            const B b3 = __float2bfloat16_rn(totals[j][3]);
            sm_k.out[lr0][lc]     = __bfloat16_as_ushort(b0);
            sm_k.out[lr0][lc + 1] = __bfloat16_as_ushort(b1);
            sm_k.out[lr1][lc]     = __bfloat16_as_ushort(b2);
            sm_k.out[lr1][lc + 1] = __bfloat16_as_ushort(b3);
            if (col_a < vis0) rm0 = fmaxf(rm0, float(b0));
            if (col_b < vis0) rm0 = fmaxf(rm0, float(b1));
            if (col_a < vis1) rm1 = fmaxf(rm1, float(b2));
            if (col_b < vis1) rm1 = fmaxf(rm1, float(b3));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (c == 0) {
            s_rmax[lr0][wk] = rm0;
            s_rmax[lr1][wk] = rm1;
        }
        __syncthreads();

        if (tid < 64) {
            const int gi = row0 + tid;
            const int vis = p0 + start + gi + 1;
            if (gi < rows && vis > 2048 && col0 < vis) {
                const B bm = __float2bfloat16_rn(fmaxf(s_rmax[tid][0], s_rmax[tid][1]));
                blk_max_bf16[(size_t)gi * nblks + col_blk] = __bfloat16_as_ushort(bm);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int lr = idx >> 3, c8 = (idx & 7) * 8;
            const int gi = row0 + lr;
            if (gi >= rows) continue;
            const int vis = p0 + start + gi + 1;
            if (vis <= 2048) continue;
            const int col = col0 + c8;
            if (col + 8 <= vis) {
                *reinterpret_cast<uint4*>(scores_bf16 + (size_t)gi * cap + col) =
                    *reinterpret_cast<const uint4*>(&sm_k.out[lr][c8]);
            } else {
                for (int d = 0; d < 8 && col + d < vis; ++d) {
                    scores_bf16[(size_t)gi * cap + col + d] = sm_k.out[lr][c8 + d];
                }
            }
        }
        if (col_blk + 1 < blk_end) __syncthreads();
    }
}

// Direct pre-quantized SOA FP8 128x64 SM121 tensor-core sparse indexer.
// 2x query reuse of 8 KiB IK_fp8 super-blocks (BM=128 x BN=64 -> 2x less IK DRAM!) +
// SMEM-staged 128-byte coalesced uint4 writes to scores_bf16 + exact per-64-key blk_max_bf16.
// Grid: (ceil(end/64), ceil(rows/128), 1), Block: (256, 1, 1). Static SMEM = 29,440 B (3 blocks/SM).
extern "C" __global__ void __launch_bounds__(256, 2) nano_index_tile128_fp8_kv(
    const B* __restrict__ q,
    const B* __restrict__ g,
    const unsigned char* __restrict__ cache,
    unsigned short* __restrict__ scores_bf16,
    unsigned short* __restrict__ blk_max_bf16,
    const int* __restrict__ pos,
    int cap,
    int start,
    int rows
) {
    using namespace nano_fp8_kv;
    const int col_blk = blockIdx.x;
    const int col0 = col_blk * 64;
    const int row0 = blockIdx.y * 128;
    if (row0 >= rows) return;
    const int p0 = pos[0];
    const int max_vis = p0 + start + min(row0 + 127, rows - 1) + 1;
    if (max_vis <= 2048 || col0 >= max_vis) return;
    const int nblks = (cap + 63) >> 6;

    __shared__ __align__(16) unsigned char s_k[64][144]; //  9,216 B
    __shared__ __align__(16) union {
        unsigned char q[128][144];                       // 18,432 B
        unsigned short out[128][64];                     // 16,384 B (reused for coalesced uint4 store!)
    } sm_q;
    __shared__ float s_ks[64];                           //    256 B
    __shared__ float s_qs[128];                          //    512 B
    __shared__ float s_rmax[128][2];                     //  1,024 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int wq = warp >> 1, wk = warp & 1;

    // Coalesced 8 KiB burst load of pre-quantized IK_fp8[64][128] + 256 B IK_sc[64].
    const unsigned char* sb = cache + (size_t)col_blk * BLK_BYTES;
    const unsigned char* ik_src = sb + OFF_IK;
    #pragma unroll
    for (int idx = tid; idx < 64 * 8; idx += 256) {
        const int kr = idx >> 3, c16 = (idx & 7) * 16;
        *reinterpret_cast<uint4*>(&s_k[kr][c16]) =
            *reinterpret_cast<const uint4*>(ik_src + (size_t)kr * 128u + c16);
    }
    if (tid < 64) {
        s_ks[tid] = reinterpret_cast<const float*>(sb + OFF_IK_SC)[tid];
    }

    const int qr_id = tid >> 1, q2 = tid & 1; // 2 threads per Q row (64 BF16 elems/thread)
    const int q_gi = start + min(row0 + qr_id, rows - 1);
    const int q_lrow0 = wq * 32 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol = 16 * (lane >> 4);
    const int k_lrow = wk * 32 + (lane & 7);
    const int k_lcol = 16 * ((lane >> 3) & 1);

    float totals[2][4][4] = {};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        // Quantize 128 queries of head h into sm_q.q (2 threads/row, 64 elems/thread).
        {
            const B* src_row = q + ((size_t)q_gi * 4 + h) * 128 + q2 * 64;
            float vals[64];
            float amax = 0.f;
            const uint4* vp = reinterpret_cast<const uint4*>(src_row);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint4 raw = vp[u];
                const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float2 f = __bfloat1622float2(hb[m]);
                    vals[u * 8 + 2 * m] = f.x;
                    vals[u * 8 + 2 * m + 1] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
            const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
            if (q2 == 0) s_qs[qr_id] = sc;
            uint4* dp = reinterpret_cast<uint4*>(&sm_q.q[qr_id][q2 * 64]);
            #pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                unsigned int w[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int base = g4 * 16 + i * 4;
                    unsigned short p0_e, p1_e;
                    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                                 : "=h"(p0_e) : "f"(vals[base + 1] * inv), "f"(vals[base + 0] * inv));
                    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                                 : "=h"(p1_e) : "f"(vals[base + 3] * inv), "f"(vals[base + 2] * inv));
                    w[i] = (unsigned int)p0_e | ((unsigned int)p1_e << 16);
                }
                dp[g4] = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
        __syncthreads();

        float dot[2][4][4] = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 32) {
            unsigned a00, a01, a02, a03, a10, a11, a12, a13;
            const unsigned qa0 = (unsigned)__cvta_generic_to_shared(&sm_q.q[q_lrow0][k + q_lcol]);
            const unsigned qa1 = (unsigned)__cvta_generic_to_shared(&sm_q.q[q_lrow0 + 16][k + q_lcol]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(qa0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(qa1));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned b0, b1;
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[k_lrow + j * 8][k + k_lcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0][j][0]), "+f"(dot[0][j][1]), "+f"(dot[0][j][2]), "+f"(dot[0][j][3])
                    : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[1][j][0]), "+f"(dot[1][j][1]), "+f"(dot[1][j][2]), "+f"(dot[1][j][3])
                    : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int lr0 = wq * 32 + ms * 16 + r;
            const int lr1 = lr0 + 8;
            const float qs0 = s_qs[lr0], qs1 = s_qs[lr1];
            const int gi0 = start + min(row0 + lr0, rows - 1);
            const int gi1 = start + min(row0 + lr1, rows - 1);
            const float g0 = float(g[gi0 * 4 + h]), g1 = float(g[gi1 * 4 + h]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kc = wk * 32 + j * 8 + c * 2;
                const float ks0 = s_ks[kc], ks1 = s_ks[kc + 1];
                totals[ms][j][0] += fmaxf(dot[ms][j][0] * (qs0 * ks0), 0.f) * g0;
                totals[ms][j][1] += fmaxf(dot[ms][j][1] * (qs0 * ks1), 0.f) * g0;
                totals[ms][j][2] += fmaxf(dot[ms][j][2] * (qs1 * ks0), 0.f) * g1;
                totals[ms][j][3] += fmaxf(dot[ms][j][3] * (qs1 * ks1), 0.f) * g1;
            }
        }
        __syncthreads();
    }

    // Stage BF16 scores into sm_q.out[128][64] and compute exact per-64-key blk_max_bf16.
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int lr0 = wq * 32 + ms * 16 + r;
        const int lr1 = lr0 + 8;
        const int vis0 = p0 + start + row0 + lr0 + 1;
        const int vis1 = p0 + start + row0 + lr1 + 1;
        float rm0 = -INFINITY, rm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lc = wk * 32 + j * 8 + c * 2;
            const int col_a = col0 + lc;
            const int col_b = col_a + 1;
            const B b0 = __float2bfloat16_rn(totals[ms][j][0]);
            const B b1 = __float2bfloat16_rn(totals[ms][j][1]);
            const B b2 = __float2bfloat16_rn(totals[ms][j][2]);
            const B b3 = __float2bfloat16_rn(totals[ms][j][3]);
            sm_q.out[lr0][lc]     = __bfloat16_as_ushort(b0);
            sm_q.out[lr0][lc + 1] = __bfloat16_as_ushort(b1);
            sm_q.out[lr1][lc]     = __bfloat16_as_ushort(b2);
            sm_q.out[lr1][lc + 1] = __bfloat16_as_ushort(b3);
            if (col_a < vis0) rm0 = fmaxf(rm0, float(b0));
            if (col_b < vis0) rm0 = fmaxf(rm0, float(b1));
            if (col_a < vis1) rm1 = fmaxf(rm1, float(b2));
            if (col_b < vis1) rm1 = fmaxf(rm1, float(b3));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (c == 0) {
            s_rmax[lr0][wk] = rm0;
            s_rmax[lr1][wk] = rm1;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int gi = row0 + tid;
        const int vis = p0 + start + gi + 1;
        if (gi < rows && vis > 2048 && col0 < vis) {
            const B bm = __float2bfloat16_rn(fmaxf(s_rmax[tid][0], s_rmax[tid][1]));
            blk_max_bf16[(size_t)gi * nblks + col_blk] = __bfloat16_as_ushort(bm);
        }
    }

    // Coalesced 128-byte uint4 burst stores of sm_q.out[128][64] -> scores_bf16!
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int lr = idx >> 3, c8 = (idx & 7) * 8;
        const int gi = row0 + lr;
        if (gi >= rows) continue;
        const int vis = p0 + start + gi + 1;
        if (vis <= 2048) continue;
        const int col = col0 + c8;
        if (col + 8 <= vis) {
            *reinterpret_cast<uint4*>(scores_bf16 + (size_t)gi * cap + col) =
                *reinterpret_cast<const uint4*>(&sm_q.out[lr][c8]);
        } else {
            for (int d = 0; d < 8 && col + d < vis; ++d) {
                scores_bf16[(size_t)gi * cap + col + d] = sm_q.out[lr][c8 + d];
            }
        }
    }
}

// Exact top-2048 selector over BF16 scores using blk_max top-36-block seed pruning:
//   Phase 0 (when live_blks > 48): read ONLY blk_max (8 KB @ 262K!), find top 36 full
//     blocks (2,304 real scores = 4.6 KB), compute their exact 2048-th bin tau_bin, and
//     prune ALL blocks with blk_max_bin < tau_bin (~94-98% of DRAM skipped with ZERO approx!).
//   Phase 1: exact 12-bit MSD histogram over ONLY surviving blocks (or full uint4 scan if flat).
//   Phase 2: block_max pruned gather + exact tie handling (zero slow fallback).
// Grid: (rows, 1, 1), Block: (1024, 1, 1).
extern "C" __global__ void nano_window_select_bf16(
    const unsigned short* __restrict__ scores_all,
    const unsigned short* __restrict__ blk_max_all,
    int* __restrict__ ids,
    const int* __restrict__ pos,
    int cap,
    int start
) {
    using namespace nano_fp8_kv;
    const int row = blockIdx.x;
    const int t = row + start;
    const int n = pos[0] + t + 1;
    if (n <= 2048) return;

    const int nblks = (cap + 63) >> 6;
    const int live_blks = (n + 63) >> 6;
    const unsigned short* scores = scores_all + (size_t)row * cap;
    const unsigned short* bmax = blk_max_all + (size_t)row * nblks;
    int* sel = ids + (size_t)t * 2048;

    __shared__ union {
        unsigned int hist[4096];
        struct {
            unsigned short k[2048];
            int b[2048];
        } tie;
    } sm;
    __shared__ int s_sel[2048];
    __shared__ int s_seed_blks[36];
    __shared__ unsigned int s_lsd[16];
    __shared__ unsigned int s_wcnt[32];
    __shared__ int s_b0, s_need0, s_hist_b0, s_out, s_tie, s_k0, s_need_k0, s_eq_taken;
    __shared__ int s_seed_bin, s_seed_cnt, s_tau_bin, s_surv_cnt;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    auto find_kth_bin = [&](int target_k, int& out_bin, int& out_need, int& out_hist) {
        if (tid < 32) {
            int chunk_sum = 0;
            const int hi = 4095 - tid * 128;
            #pragma unroll 4
            for (int i = 0; i < 128; ++i) chunk_sum += (int)sm.hist[hi - i];
            int excl = chunk_sum;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, excl, d);
                if (tid >= d) excl += v;
            }
            const int before = excl - chunk_sum;
            if (before < target_k && excl >= target_k) {
                int rem = target_k - before;
                for (int i = 0; i < 128; ++i) {
                    const int bin = hi - i;
                    const int c = (int)sm.hist[bin];
                    if (c >= rem) {
                        out_bin = bin;
                        out_need = rem;
                        out_hist = c;
                        break;
                    }
                    rem -= c;
                }
            }
        }
    };

    bool used_pruned = false;
    if (live_blks > 48) {
        // Phase 0A: histogram blk_max over full blocks [0 .. live_blks - 2] (live_blks - 1 >= 48).
        const int full_blks = live_blks - 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sm.hist[tid + i * 1024] = 0u;
        if (tid == 0) { s_seed_cnt = 0; s_surv_cnt = 0; }
        __syncthreads();
        for (int blk = tid; blk < full_blks; blk += 1024) {
            atomicAdd(&sm.hist[bf16_rank_u16(bmax[blk]) >> 4], 1u);
        }
        __syncthreads();
        find_kth_bin(36, s_seed_bin, s_need0, s_hist_b0);
        __syncthreads();
        const unsigned int seed_bin = (unsigned int)s_seed_bin;

        // Collect 36 distinct full blocks with bmax_bin >= seed_bin (36 * 64 = 2,304 real elements!).
        for (int blk = tid; blk < full_blks; blk += 1024) {
            if ((unsigned int)(bf16_rank_u16(bmax[blk]) >> 4) > seed_bin) {
                const int p = atomicAdd(&s_seed_cnt, 1);
                if (p < 36) s_seed_blks[p] = blk;
            }
        }
        __syncthreads();
        if (s_seed_cnt < 36) {
            for (int blk = tid; blk < full_blks; blk += 1024) {
                if ((unsigned int)(bf16_rank_u16(bmax[blk]) >> 4) == seed_bin) {
                    const int p = atomicAdd(&s_seed_cnt, 1);
                    if (p < 36) s_seed_blks[p] = blk;
                }
            }
            __syncthreads();
        }

        // Phase 0B: histogram ONLY those 2,304 seed elements (4.6 KB!) to find exact lower bound tau_bin.
        #pragma unroll
        for (int i = 0; i < 4; ++i) sm.hist[tid + i * 1024] = 0u;
        __syncthreads();
        for (int idx = tid; idx < 36 * 64; idx += 1024) {
            const int sb = s_seed_blks[idx >> 6];
            const unsigned int bin = (unsigned int)(bf16_rank_u16(scores[(size_t)sb * 64u + (idx & 63)]) >> 4);
            atomicAdd(&sm.hist[bin], 1u);
        }
        __syncthreads();
        find_kth_bin(2048, s_tau_bin, s_need0, s_hist_b0);
        __syncthreads();
        const unsigned int tau_bin = (unsigned int)s_tau_bin;

        // Phase 0C: collect all blocks in [0 .. live_blks - 1] with bmax_bin >= tau_bin into s_sel (temp).
        for (int blk = tid; blk < live_blks; blk += 1024) {
            if ((unsigned int)(bf16_rank_u16(bmax[blk]) >> 4) >= tau_bin) {
                const int p = atomicAdd(&s_surv_cnt, 1);
                if (p < 2048) s_sel[p] = blk;
            }
        }
        __syncthreads();
        const int n_surv = s_surv_cnt;

        if (n_surv <= 1536 && n_surv * 2 <= live_blks) {
            // Exact pruned Pass 1: ONLY scan the n_surv surviving blocks (typically 2-6% of DRAM!).
            used_pruned = true;
            #pragma unroll
            for (int i = 0; i < 4; ++i) sm.hist[tid + i * 1024] = 0u;
            __syncthreads();
            unsigned int zeros = 0u;
            for (int si = warp; si < n_surv; si += 32) {
                const int sb = s_sel[si];
                const int idx0 = sb * 64 + lane * 2;
                if (idx0 + 1 < n) {
                    const unsigned int pair = *reinterpret_cast<const unsigned int*>(scores + idx0);
                    const unsigned int bin0 = (unsigned int)(bf16_rank_u16((unsigned short)(pair & 0xFFFFu)) >> 4);
                    const unsigned int bin1 = (unsigned int)(bf16_rank_u16((unsigned short)(pair >> 16)) >> 4);
                    if (bin0 >= tau_bin) {
                        if (bin0 == 0x800u) zeros++; else atomicAdd(&sm.hist[bin0], 1u);
                    }
                    if (bin1 >= tau_bin) {
                        if (bin1 == 0x800u) zeros++; else atomicAdd(&sm.hist[bin1], 1u);
                    }
                } else if (idx0 < n) {
                    const unsigned int bin0 = (unsigned int)(bf16_rank_u16(scores[idx0]) >> 4);
                    if (bin0 >= tau_bin) {
                        if (bin0 == 0x800u) zeros++; else atomicAdd(&sm.hist[bin0], 1u);
                    }
                }
            }
            if (zeros) atomicAdd(&sm.hist[0x800u], zeros);
            __syncthreads();
        }
    }

    if (!used_pruned) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sm.hist[tid + i * 1024] = 0u;
        __syncthreads();
        unsigned int zeros = 0u;
        auto hist_u16 = [&](unsigned short raw_b) {
            const unsigned int bin = (unsigned int)(bf16_rank_u16(raw_b) >> 4);
            if (bin == 0x800u) zeros++;
            else atomicAdd(&sm.hist[bin], 1u);
        };
        if (((unsigned long long)scores & 15ull) == 0ull) {
            const int n8 = n >> 3;
            const uint4* __restrict__ s8 = reinterpret_cast<const uint4*>(scores);
            for (int i8 = tid; i8 < n8; i8 += 1024) {
                const uint4 v = s8[i8];
                hist_u16((unsigned short)(v.x & 0xFFFFu));
                hist_u16((unsigned short)(v.x >> 16));
                hist_u16((unsigned short)(v.y & 0xFFFFu));
                hist_u16((unsigned short)(v.y >> 16));
                hist_u16((unsigned short)(v.z & 0xFFFFu));
                hist_u16((unsigned short)(v.z >> 16));
                hist_u16((unsigned short)(v.w & 0xFFFFu));
                hist_u16((unsigned short)(v.w >> 16));
            }
            const int tail0 = n8 << 3;
            if (tail0 + tid < n) hist_u16(scores[tail0 + tid]);
        } else {
            for (int i = tid; i < n; i += 1024) hist_u16(scores[i]);
        }
        if (zeros) atomicAdd(&sm.hist[0x800u], zeros);
        __syncthreads();
    }

    find_kth_bin(2048, s_b0, s_need0, s_hist_b0);
    if (tid == 0) { s_out = 0; s_tie = 0; }
    __syncthreads();

    const unsigned int b0 = (unsigned int)s_b0;
    const int need0 = s_need0;

    if (s_hist_b0 <= 2048) {
        // Fast path: block_max pruned warp-coalesced gather (skips ~85-90% of DRAM!).
        for (int base_blk = warp * 32; base_blk < live_blks; base_blk += 1024) {
            const int blk = base_blk + lane;
            const bool alive = (blk < live_blks) && ((unsigned int)(bf16_rank_u16(bmax[blk]) >> 4) >= b0);
            unsigned int mask = __ballot_sync(0xffffffffu, alive);
            while (mask) {
                const int bit = __ffs((int)mask) - 1;
                mask &= mask - 1u;
                const int sb = base_blk + bit;
                const int idx0 = sb * 64 + lane * 2;
                if (idx0 + 1 < n) {
                    const unsigned int pair = *reinterpret_cast<const unsigned int*>(scores + idx0);
                    const unsigned short k0 = bf16_rank_u16((unsigned short)(pair & 0xFFFFu));
                    const unsigned short k1 = bf16_rank_u16((unsigned short)(pair >> 16));
                    const unsigned int bin0 = k0 >> 4, bin1 = k1 >> 4;
                    if (bin0 > b0) s_sel[atomicAdd(&s_out, 1)] = idx0;
                    else if (bin0 == b0) {
                        const int sl = atomicAdd(&s_tie, 1);
                        sm.tie.k[sl] = k0; sm.tie.b[sl] = idx0;
                    }
                    if (bin1 > b0) s_sel[atomicAdd(&s_out, 1)] = idx0 + 1;
                    else if (bin1 == b0) {
                        const int sl = atomicAdd(&s_tie, 1);
                        sm.tie.k[sl] = k1; sm.tie.b[sl] = idx0 + 1;
                    }
                } else if (idx0 < n) {
                    const unsigned short k0 = bf16_rank_u16(scores[idx0]);
                    const unsigned int bin0 = k0 >> 4;
                    if (bin0 > b0) s_sel[atomicAdd(&s_out, 1)] = idx0;
                    else if (bin0 == b0) {
                        const int sl = atomicAdd(&s_tie, 1);
                        sm.tie.k[sl] = k0; sm.tie.b[sl] = idx0;
                    }
                }
            }
        }
        __syncthreads();

        const int ntie = s_tie;
        if (tid >= ntie) { sm.tie.k[tid] = 0u; sm.tie.b[tid] = 0x7fffffff; }
        if (tid + 1024 >= ntie) { sm.tie.k[tid + 1024] = 0u; sm.tie.b[tid + 1024] = 0x7fffffff; }

        for (int size = 2; size <= 2048; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                __syncthreads();
                const int p = 2 * tid - (tid & (stride - 1));
                const int q = p ^ stride;
                const bool asc = ((p & size) == 0);
                const unsigned short kp = sm.tie.k[p], kq = sm.tie.k[q];
                const int bp = sm.tie.b[p], bq = sm.tie.b[q];
                const bool p_after_q = (kp != kq) ? (kp < kq) : (bp > bq);
                if (asc ? p_after_q : !p_after_q) {
                    sm.tie.k[p] = kq; sm.tie.b[p] = bq;
                    sm.tie.k[q] = kp; sm.tie.b[q] = bp;
                }
            }
        }
        __syncthreads();
        const int base_out = s_out;
        if (tid < need0) s_sel[base_out + tid] = sm.tie.b[tid];
        if (tid + 1024 < need0) s_sel[base_out + tid + 1024] = sm.tie.b[tid + 1024];
    } else {
        // Giant tie bucket (>2048 elements in 12-bit bin b0): exact 4-bit LSD refinement.
        if (tid < 16) s_lsd[tid] = 0u;
        __syncthreads();
        for (int base_blk = warp * 32; base_blk < live_blks; base_blk += 1024) {
            const int blk = base_blk + lane;
            const bool alive = (blk < live_blks) && ((unsigned int)(bf16_rank_u16(bmax[blk]) >> 4) >= b0);
            unsigned int mask = __ballot_sync(0xffffffffu, alive);
            while (mask) {
                const int bit = __ffs((int)mask) - 1;
                mask &= mask - 1u;
                const int sb = base_blk + bit;
                const int idx0 = sb * 64 + lane * 2;
                for (int d = 0; d < 2; ++d) {
                    const int idx = idx0 + d;
                    if (idx < n) {
                        const unsigned short kk = bf16_rank_u16(scores[idx]);
                        if ((unsigned int)(kk >> 4) == b0) atomicAdd(&s_lsd[kk & 15u], 1u);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = need0;
            for (int d = 15; d >= 0; --d) {
                const int c = (int)s_lsd[d];
                if (c >= rem) {
                    s_k0 = (int)((b0 << 4) | (unsigned int)d);
                    s_need_k0 = rem;
                    break;
                }
                rem -= c;
            }
            s_eq_taken = 0;
        }
        __syncthreads();
        const unsigned short k0 = (unsigned short)s_k0;
        const int need_k0 = s_need_k0;

        // First collect all strictly greater keys (key > k0).
        for (int base_blk = warp * 32; base_blk < live_blks; base_blk += 1024) {
            const int blk = base_blk + lane;
            const bool alive = (blk < live_blks) && (bf16_rank_u16(bmax[blk]) > k0);
            unsigned int mask = __ballot_sync(0xffffffffu, alive);
            while (mask) {
                const int bit = __ffs((int)mask) - 1;
                mask &= mask - 1u;
                const int sb = base_blk + bit;
                const int idx0 = sb * 64 + lane * 2;
                for (int d = 0; d < 2; ++d) {
                    const int idx = idx0 + d;
                    if (idx < n && bf16_rank_u16(scores[idx]) > k0) {
                        s_sel[atomicAdd(&s_out, 1)] = idx;
                    }
                }
            }
        }
        __syncthreads();

        // Collect the smallest `need_k0` ascending indices with key == k0, stopping as soon as full.
        for (int chunk0 = 0; chunk0 < n && s_eq_taken < need_k0; chunk0 += 1024) {
            const int idx = chunk0 + tid;
            const bool eq = (idx < n) && (bf16_rank_u16(scores[idx]) == k0);
            const unsigned int wm = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) s_wcnt[warp] = (unsigned int)__popc(wm);
            __syncthreads();
            int w_off = 0;
            for (int w = 0; w < warp; ++w) w_off += (int)s_wcnt[w];
            const int my_rank = s_eq_taken + w_off + __popc(wm & ((1u << lane) - 1u));
            if (eq && my_rank < need_k0) {
                s_sel[s_out + my_rank] = idx;
            }
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 32; ++w) tot += (int)s_wcnt[w];
                s_eq_taken += tot;
            }
            __syncthreads();
        }
    }

    // Sort all 2048 selected indices ascending.
    for (int size = 2; size <= 2048; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int p = 2 * tid - (tid & (stride - 1));
            const int q = p ^ stride;
            const bool asc = ((p & size) == 0);
            const int vp = s_sel[p], vq = s_sel[q];
            if (asc ? (vp > vq) : (vp < vq)) {
                s_sel[p] = vq;
                s_sel[q] = vp;
            }
        }
    }
    __syncthreads();
    sel[tid] = s_sel[tid];
    sel[tid + 1024] = s_sel[tid + 1024];
}

// High-throughput BN=64 pipelined FP8-QK + FP8-PV online MQA for prefill:
//   - 64 keys/chunk (32 chunks vs 64): zero Q@K^T split-K, 3.3x fewer barriers (3 vs 10 per 64 keys)
//   - Native FP8 mma.sync.m16n8k32.e4m3.e4m3 for BOTH Q@K^T AND P@V (2x MMA throughput, 0 cvt.f16!)
//   - 4x4 warp-shuffle LDS.U32 + PRMT byte transpose of s_v (4x fewer SMEM loads, 0 bank conflicts)
//   - L2-pinning cache policy: ld.global.cs on streaming q & ids, st.global.cs on out/q_out,
//     cp.async.cg on K & V so 805 MB of streaming q/ids/out never evict the 17 MB K+V working set!
//   - Optional fused bit-exact cuBLASLt MXFP8 epilogue (OUT_MXFP8=true) eliminating t(17) round-trip.
//   - 43,904 B static SMEM <= 48 KB (2 CTAs/SM = 512 threads/SM, 0 spills)
template <bool OUT_MXFP8, bool Q_STRIDED = false>
__device__ __forceinline__ void nano_online_mqa_fp8_impl(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    B* __restrict__ out,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int m_rows
) {
    using namespace nano_fp8_kv;
    const int t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 3, g = lane >> 2;
    if constexpr (OUT_MXFP8) {
        if (t >= m_rows) {
            if (tid < 128) sf_out[mx_sf_offset((unsigned int)t, (unsigned int)tid, 128u)] = 0u;
            return;
        }
    }
    const int visible = nano_pos(pos, t) + 1;
    cache += bank_off(pos, t);

    __shared__ __align__(16) unsigned char s_k[64][256];      // 16,384 B (XOR swizzled)
    __shared__ __align__(16) unsigned char s_v[64][256];      // 16,384 B (XOR swizzled)
    __shared__ __align__(16) unsigned char s_q[16][256];      //  4,096 B (XOR swizzled)
    __shared__ float s_scores[16][64];                        //  4,096 B
    __shared__ __align__(16) unsigned char s_probs[16][64];   //  1,024 B (FP8 E4M3 probs!)
    __shared__ int s_tok[2][64];                              //    512 B
    __shared__ float s_k_sc[2][64];                           //    512 B
    __shared__ float s_v_sc[2][64];                           //    512 B
    __shared__ float s_q_sc[16];                              //     64 B
    __shared__ float max0[16], den[16], old_s[16], next_s[16];//    256 B

    if (tid < 16) { max0[tid] = -INFINITY; den[tid] = 0.f; }

    // Quantize Q[16][256] once per query block into XOR-swizzled s_q[16][256] (streaming ld.cs).
    {
        const int h = tid >> 4, q16 = tid & 15;
        const size_t q_row_off = Q_STRIDED ? ((size_t)t * 4608u + (size_t)h * 256u) : ((size_t)(t * 16 + h) * 256u);
        const uint4* qp = reinterpret_cast<const uint4*>(q + q_row_off + q16 * 16);
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 raw = ld_cs_u4(&qp[u]);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(hb[m]);
                vals[u * 8 + 2 * m] = f.x;
                vals[u * 8 + 2 * m + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        if (q16 == 0) s_q_sc[h] = sc;
        unsigned int w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned short p0_e, p1_e;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p0_e) : "f"(vals[4 * i + 1] * inv), "f"(vals[4 * i + 0] * inv));
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p1_e) : "f"(vals[4 * i + 3] * inv), "f"(vals[4 * i + 2] * inv));
            w[i] = (unsigned int)p0_e | ((unsigned int)p1_e << 16);
        }
        *reinterpret_cast<uint4*>(&s_q[h][(q16 ^ (h & 7)) << 4]) = make_uint4(w[0], w[1], w[2], w[3]);
    }

    auto cp16_cg = [](void* dst, const void* src) __attribute__((always_inline)) {
        const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    };
    auto ld_cs_i32 = [](const int* p) __attribute__((always_inline)) -> int {
        int v;
        asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
    };
    auto load_tok = [&](int slot, int ch, int count) __attribute__((always_inline)) {
        if (tid < 64) {
            const int j = 64 * ch + min(tid, count - 1);
            const int tok = (visible > 2048) ? ld_cs_i32(ids + (size_t)t * 2048u + j) : j;
            s_tok[slot][tid] = tok;
            const unsigned char* sb = cache + (size_t)(tok >> 6) * BLK_BYTES;
            const int o = tok & 63;
            s_k_sc[slot][tid] = reinterpret_cast<const float*>(sb + OFF_K_SC)[o];
            s_v_sc[slot][tid] = reinterpret_cast<const float*>(sb + OFF_V_SC)[o];
        }
    };
    auto stage_k = [&](int slot) __attribute__((always_inline)) {
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            const int r = idx >> 4, c16 = idx & 15;
            const int tok = s_tok[slot][r];
            const unsigned char* src = cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_K + (size_t)(tok & 63) * 256u + (c16 << 4);
            cp16_cg(&s_k[r][(c16 ^ (r & 7)) << 4], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_v = [&](int slot) __attribute__((always_inline)) {
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            const int r = idx >> 4, c16 = idx & 15;
            const int tok = s_tok[slot][r];
            const unsigned char* src = cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_V + (size_t)(tok & 63) * 256u + (c16 << 4);
            cp16_cg(&s_v[r][(c16 ^ (r & 7)) << 4], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float result[4][4] = {};
    const int end = min(visible, 2048);
    const int nchunks = (end + 63) >> 6;
    if (nchunks <= 0) return;

    const int q_lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_c16_b = (lane >> 4);
    const int k_lrow = warp * 8 + (lane & 7);
    const int k_c16_b = ((lane >> 3) & 1);
    const int g4 = g & 3, g_hi = g & 4;
    const unsigned int prmt_sel = (unsigned int)g4 | ((unsigned int)(g4 + 4) << 4);
    const int lane_sh0 = (g_hi + 0) * 4 + c;
    const int lane_sh1 = (g_hi + 1) * 4 + c;
    const int lane_sh2 = (g_hi + 2) * 4 + c;
    const int lane_sh3 = (g_hi + 3) * 4 + c;

    load_tok(0, 0, min(end, 64));
    __syncthreads();
    stage_k(0);

    #pragma unroll 1
    for (int ch = 0; ch < nchunks; ++ch) {
        const int slot = ch & 1;
        const int c_live = min(end - 64 * ch, 64);

        // Wait for K[ch]; start V[ch] + next chunk's token/scale metadata concurrently with Q@K^T!
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_v(slot);
        if (ch + 1 < nchunks) {
            load_tok(slot ^ 1, ch + 1, min(end - 64 * (ch + 1), 64));
        }

        // 1. Q[16, 256] @ K[64, 256]^T across all 8 warps (8 keys/warp, full K=256, ZERO split-K!).
        {
            float dot[4] = {};
            #pragma unroll
            for (int k2 = 0; k2 < 16; k2 += 2) {
                unsigned a0, a1, a2, a3, b0, b1;
                const int qc16 = (k2 + q_c16_b) ^ (q_lrow & 7);
                const int kc16 = (k2 + k_c16_b) ^ (k_lrow & 7);
                const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][qc16 << 4]);
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[k_lrow][kc16 << 4]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int col0 = warp * 8 + 2 * c;
            const int col1 = col0 + 1;
            const float ks0 = s_k_sc[slot][col0], ks1 = s_k_sc[slot][col1];
            const float qs0 = 0.0625f * s_q_sc[g], qs1 = 0.0625f * s_q_sc[g + 8];
            s_scores[g][col0]     = (col0 < c_live) ? (dot[0] * (qs0 * ks0)) : -INFINITY;
            s_scores[g][col1]     = (col1 < c_live) ? (dot[1] * (qs0 * ks1)) : -INFINITY;
            s_scores[g + 8][col0] = (col0 < c_live) ? (dot[2] * (qs1 * ks0)) : -INFINITY;
            s_scores[g + 8][col1] = (col1 < c_live) ? (dot[3] * (qs1 * ks1)) : -INFINITY;
        }
        __syncthreads();

        // s_k is now dead & s_tok[slot^1] is ready: prefetch K[ch+1] behind Softmax + P@V!
        if (ch + 1 < nchunks) {
            stage_k(slot ^ 1);
        }

        // 2. Online softmax over 64 keys (2 keys/lane) -> per-head FP8 E4M3 s_probs[16][64].
        const float vs0 = s_v_sc[slot][lane], vs1 = s_v_sc[slot][lane + 32];
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp + hi * 8;
            const float s0 = s_scores[h][lane];
            const float s1 = s_scores[h][lane + 32];
            const float mx = max32(fmaxf(s0, s1));
            const float e0 = __expf(s0 - mx);
            const float e1 = __expf(s1 - mx);
            const float sum = sum32(e0 + e1);
            const float pv0 = e0 * vs0;
            const float pv1 = e1 * vs1;
            const float pmax = max32(fmaxf(pv0, pv1));
            const float inv_p = (pmax > 0.f) ? (448.f / pmax) : 0.f;
            unsigned short q2;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(q2) : "f"(pv1 * inv_p), "f"(pv0 * inv_p));
            s_probs[h][lane] = (unsigned char)(q2 & 0xFFu);
            s_probs[h][lane + 32] = (unsigned char)(q2 >> 8);
            if (lane == 0) {
                const float m_prev = max0[h];
                const float m_new = fmaxf(mx, m_prev);
                const float a = isfinite(m_prev) ? __expf(m_prev - m_new) : 0.f;
                const float b = __expf(mx - m_new);
                old_s[h] = a;
                next_s[h] = b * (pmax * (1.f / 448.f));
                den[h] = a * den[h] + b * sum;
                max0[h] = m_new;
            }
        }

        // Wait for V[ch] while K[ch+1] stays in flight during P@V!
        if (ch + 1 < nchunks) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        // 3. P[16, 64] @ V[64, 256] via NATIVE FP8 m16n8k32 + 4x4 warp-shuffle LDS.U32 transpose!
        float pv[4][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 32) {
            unsigned a0, a1, a2, a3;
            const unsigned pa = (unsigned)__cvta_generic_to_shared(&s_probs[q_lrow][k0 + (q_c16_b << 4)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
            const int r_lo = k0 + 4 * c + g4;
            const int r_hi = r_lo + 16;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col_base = warp * 32 + j * 8 + g_hi;
                const int c16 = col_base >> 4, c_in = col_base & 15;
                const unsigned int wl = *reinterpret_cast<const unsigned int*>(
                    &s_v[r_lo][((c16 ^ (r_lo & 7)) << 4) | c_in]);
                const unsigned int wh = *reinterpret_cast<const unsigned int*>(
                    &s_v[r_hi][((c16 ^ (r_hi & 7)) << 4) | c_in]);
                const unsigned int l0 = __shfl_sync(0xffffffffu, wl, lane_sh0);
                const unsigned int l1 = __shfl_sync(0xffffffffu, wl, lane_sh1);
                const unsigned int l2 = __shfl_sync(0xffffffffu, wl, lane_sh2);
                const unsigned int l3 = __shfl_sync(0xffffffffu, wl, lane_sh3);
                const unsigned int h0 = __shfl_sync(0xffffffffu, wh, lane_sh0);
                const unsigned int h1 = __shfl_sync(0xffffffffu, wh, lane_sh1);
                const unsigned int h2 = __shfl_sync(0xffffffffu, wh, lane_sh2);
                const unsigned int h3 = __shfl_sync(0xffffffffu, wh, lane_sh3);
                const unsigned int b0 = __byte_perm(
                    __byte_perm(l0, l1, prmt_sel), __byte_perm(l2, l3, prmt_sel), 0x5410u);
                const unsigned int b1 = __byte_perm(
                    __byte_perm(h0, h1, prmt_sel), __byte_perm(h2, h3, prmt_sel), 0x5410u);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(pv[j][0]), "+f"(pv[j][1]), "+f"(pv[j][2]), "+f"(pv[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int h = g + 8 * (z >> 1);
                result[j][z] = old_s[h] * result[j][z] + next_s[h] * pv[j][z];
            }
        }
    }

    if constexpr (OUT_MXFP8) {
        __syncthreads();
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = g + hi * 8;
            const float d_h = den[h];
            float v[8], amax = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = float(B(result[j][hi * 2 + 0] / d_h));
                const float v1 = float(B(result[j][hi * 2 + 1] / d_h));
                v[j * 2 + 0] = v0;
                v[j * 2 + 1] = v1;
                amax = fmaxf(amax, fmaxf(mx_abs_clamped(v0), mx_abs_clamped(v1)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const int e = mx_e8m0_exponent(amax);
            const float inv_s = mx_inv_scale(e);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = warp * 32 + j * 8 + 2 * c;
                s_k[h][col + 0] = mx_e4m3(v[j * 2 + 0], inv_s);
                s_k[h][col + 1] = mx_e4m3(v[j * 2 + 1], inv_s);
            }
            if (c == 0) {
                sf_out[mx_sf_offset((unsigned int)t, (unsigned int)(h * 8 + warp), 128u)] =
                    (unsigned char)(e + 127);
            }
        }
        __syncthreads();
        const uint4 qv = *reinterpret_cast<const uint4*>(&s_k[tid >> 4][(tid & 15) * 16]);
        st_cs_u4(reinterpret_cast<uint4*>(q_out + (size_t)t * 4096u + (size_t)tid * 16u), qv);
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int h = g + 8 * (z >> 1);
                out[(size_t)(t * 16 + h) * 256u + warp * 32 + j * 8 + 2 * c + (z & 1)] =
                    B(result[j][z] / den[h]);
            }
        }
    }
}

// Grid: (1, m, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa_fp8(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    B* __restrict__ out
) {
    nano_online_mqa_fp8_impl<false>(q, cache, ids, pos, out, nullptr, nullptr, 0);
}

// Grid: (1, ceil_128(m), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa_fp8_mxfp8(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int m
) {
    nano_online_mqa_fp8_impl<true, false>(q, cache, ids, pos, nullptr, q_out, sf_out, m);
}

// Grid: (1, ceil_128(m), 1), Block: (256, 1, 1). Reads Q from fused [m, 4608] Sparse QKV!
extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa_fp8_mxfp8_strided(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int m
) {
    nano_online_mqa_fp8_impl<true, true>(q, cache, ids, pos, nullptr, q_out, sf_out, m);
}

// 4-Query Exact Union-Q FP8 online MQA for prefill (100% exact per-query top-2048 mask!):
// Merges 4 adjacent queries' sorted top-2048 lists on-the-fly in SMEM (~75-85% key overlap),
// cutting K/V L2/DRAM traffic ~2.8x AND unpacking s_v ONCE across all 4 queries (4x less s_v work!).
// Requires contiguous single-bank pos[0] >= 0 (both single-stream prefill & per-segment launch).
// Grid: (1, ceil(m / 4), 1) [or ceil_128(m) / 4 when OUT_MXFP8], Block: (256, 1, 1).
// Static SMEM = 44,224 B <= 48 KB (2 blocks/SM).
template <bool OUT_MXFP8, bool STRIDED_Q>
__device__ __forceinline__ void nano_online_mqa_fp8_q4_impl(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    B* __restrict__ out,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int m
) {
    using namespace nano_fp8_kv;
    const int t0 = blockIdx.y * 4;
    const int tid = threadIdx.x;
    if (t0 >= m) {
        if constexpr (OUT_MXFP8) {
            if (tid < 128) {
                #pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    sf_out[mx_sf_offset((unsigned int)(t0 + qi), (unsigned int)tid, 128u)] = 0u;
                }
            }
        }
        return;
    }
    const int nq = min(4, m - t0);
    const int p0 = pos[0];
    const int warp = tid >> 5, lane = tid & 31, c = lane & 3, g = lane >> 2;
    const int wg = warp >> 2, kw = warp & 3;

    __shared__ __align__(16) unsigned char s_q[4][16][272]; // 17,408 B
    __shared__ __align__(16) unsigned char s_k[32][272];    //  8,704 B
    __shared__ __align__(16) unsigned char s_v[32][272];    //  8,704 B
    __shared__ __align__(16) __half s_probs[4][16][32];     //  4,096 B
    __shared__ float s_scores[16][32];                      //  2,048 B
    __shared__ int s_idbuf[4][64];                          //  1,024 B
    __shared__ int s_tok[2][32];                            //    256 B
    __shared__ unsigned char s_msk[2][32];                  //     64 B
    __shared__ float s_k_sc[2][32];                         //    256 B
    __shared__ float s_v_sc[2][32];                         //    256 B
    __shared__ float s_q_sc[4][16];                         //    256 B
    __shared__ float max0[4][16];                           //    256 B
    __shared__ float den[4][16];                            //    256 B
    __shared__ float old_s[4][16];                          //    256 B
    __shared__ int s_ptr[4], s_len[4], s_loaded[4], s_sp[4], s_cnt[2];

    if (tid < 64) {
        const int qi = tid >> 4, hi = tid & 15;
        max0[qi][hi] = -INFINITY;
        den[qi][hi] = 0.f;
        old_s[qi][hi] = 1.f;
    }
    if (tid < 4) {
        if (tid < nq) {
            const int vis = p0 + t0 + tid + 1;
            s_sp[tid] = (vis > 2048) ? 1 : 0;
            s_len[tid] = min(vis, 2048);
        } else {
            s_sp[tid] = 0;
            s_len[tid] = 0;
        }
        s_ptr[tid] = 0;
        s_loaded[tid] = 0;
    }

    // Quantize Q[nq][16][256] once per CTA (16 threads per head, 16 elements per thread).
    {
        const int h = tid >> 4, q16 = tid & 15;
        const size_t q_stride = STRIDED_Q ? 4608u : 4096u;
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (qi >= nq) break;
            const uint4* qp = reinterpret_cast<const uint4*>(
                q + (size_t)(t0 + qi) * q_stride + (size_t)h * 256u + q16 * 16);
            float vals[16];
            float amax = 0.f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 raw = qp[u];
                const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f = __bfloat1622float2(hb[k]);
                    vals[u * 8 + 2 * k] = f.x;
                    vals[u * 8 + 2 * k + 1] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
            const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
            if (q16 == 0) s_q_sc[qi][h] = sc;
            unsigned int w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned short p0_e, p1_e;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                             : "=h"(p0_e) : "f"(vals[4 * i + 1] * inv), "f"(vals[4 * i + 0] * inv));
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                             : "=h"(p1_e) : "f"(vals[4 * i + 3] * inv), "f"(vals[4 * i + 2] * inv));
                w[i] = (unsigned int)p0_e | ((unsigned int)p1_e << 16);
            }
            *reinterpret_cast<uint4*>(&s_q[qi][h][q16 * 16]) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
    __syncthreads();

    auto cp16_ca = [](void* dst, const void* src) {
        const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    };
    auto stage_k = [&](int slot_id) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r = idx >> 4, c16 = (idx & 15) * 16;
            const int tok = s_tok[slot_id][r];
            const unsigned char* src = cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_K + (size_t)(tok & 63) * 256u + c16;
            cp16_ca(&s_k[r][c16], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_v = [&](int slot_id) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r = idx >> 4, c16 = (idx & 15) * 16;
            const int tok = s_tok[slot_id][r];
            const unsigned char* src = cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_V + (size_t)(tok & 63) * 256u + c16;
            cp16_ca(&s_v[r][c16], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto merge_next = [&](int slot_id) {
        // Warps 0..3 refill any sparse query ring buffer with <32 buffered keys (coalesced 128B load).
        if (warp < 4 && s_sp[warp] && (s_loaded[warp] - s_ptr[warp]) < 32 && s_loaded[warp] < 2048) {
            const int base = s_loaded[warp];
            s_idbuf[warp][(base + lane) & 63] = ids[(size_t)(t0 + warp) * 2048u + base + lane];
            if (lane == 0) s_loaded[warp] = base + 32;
        }
        __syncthreads();
        if (tid == 0) {
            int p_0 = s_ptr[0], p_1 = s_ptr[1], p_2 = s_ptr[2], p_3 = s_ptr[3];
            const int l_0 = s_len[0], l_1 = s_len[1], l_2 = s_len[2], l_3 = s_len[3];
            const int sp_0 = s_sp[0], sp_1 = s_sp[1], sp_2 = s_sp[2], sp_3 = s_sp[3];
            auto get_k = [&](int qi, int p, int l, int sp) -> int {
                if (p >= l) return 0x7fffffff;
                return sp ? s_idbuf[qi][p & 63] : p;
            };
            int k0 = get_k(0, p_0, l_0, sp_0);
            int k1 = get_k(1, p_1, l_1, sp_1);
            int k2 = get_k(2, p_2, l_2, sp_2);
            int k3 = get_k(3, p_3, l_3, sp_3);
            int cnt = 0;
            for (; cnt < 32; ++cnt) {
                const int mn = min(min(k0, k1), min(k2, k3));
                if (mn == 0x7fffffff) break;
                unsigned char msk = 0u;
                if (k0 == mn) { msk |= 1u; ++p_0; k0 = get_k(0, p_0, l_0, sp_0); }
                if (k1 == mn) { msk |= 2u; ++p_1; k1 = get_k(1, p_1, l_1, sp_1); }
                if (k2 == mn) { msk |= 4u; ++p_2; k2 = get_k(2, p_2, l_2, sp_2); }
                if (k3 == mn) { msk |= 8u; ++p_3; k3 = get_k(3, p_3, l_3, sp_3); }
                s_tok[slot_id][cnt] = mn;
                s_msk[slot_id][cnt] = msk;
            }
            if (cnt > 0) {
                const int pad = s_tok[slot_id][0];
                for (int j = cnt; j < 32; ++j) {
                    s_tok[slot_id][j] = pad;
                    s_msk[slot_id][j] = 0u;
                }
            }
            s_ptr[0] = p_0; s_ptr[1] = p_1; s_ptr[2] = p_2; s_ptr[3] = p_3;
            s_cnt[slot_id] = cnt;
        }
        __syncthreads();
        if (tid < 32 && s_cnt[slot_id] > 0) {
            const int tok = s_tok[slot_id][tid];
            const unsigned char* sb = cache + (size_t)(tok >> 6) * BLK_BYTES;
            const int o = tok & 63;
            s_k_sc[slot_id][tid] = reinterpret_cast<const float*>(sb + OFF_K_SC)[o];
            s_v_sc[slot_id][tid] = reinterpret_cast<const float*>(sb + OFF_V_SC)[o];
        }
        __syncthreads();
    };

    float result[4][4][4] = {};
    const int q_lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol_fp8 = 16 * (lane >> 4);
    const int q_lcol_bf16 = 8 * (lane >> 4);
    const int k_lrow = kw * 8 + (lane & 7);
    const int k_lcol_fp8 = 16 * ((lane >> 3) & 1);

    int cur = 0;
    merge_next(0);
    if (s_cnt[0] <= 0) return;
    stage_k(0);

    #pragma unroll 1
    while (s_cnt[cur] > 0) {
        // Wait for s_k of `cur`; immediately start cp.async for s_v of `cur`!
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_v(cur);

        const float vs_cur = s_v_sc[cur][lane] * 448.f;
        // Compute Q[qi] @ K^T + online softmax for all nq queries while s_v streams in!
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (qi >= nq) break;
            float dot[4] = {};
            const int k_start = wg * 128;
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                unsigned a0, a1, a2, a3, b0, b1;
                const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[qi][q_lrow][k_start + k + q_lcol_fp8]);
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[k_lrow][k_start + k + k_lcol_fp8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            if (wg == 0) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) s_scores[g + 8 * (z >> 1)][kw * 8 + 2 * c + (z & 1)] = dot[z];
            }
            __syncthreads();
            if (wg == 1) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int col = kw * 8 + 2 * c + (z & 1);
                    const int h = g + 8 * (z >> 1);
                    const bool valid = ((s_msk[cur][col] >> qi) & 1u) != 0u;
                    const float tot = s_scores[h][col] + dot[z];
                    s_scores[h][col] = valid ? (tot * (0.0625f * s_q_sc[qi][h] * s_k_sc[cur][col])) : -INFINITY;
                }
            }
            __syncthreads();

            // Online softmax over 32 union keys; fold b * 448 * v_sc into FP16 s_probs[qi]!
            #pragma unroll
            for (int h = warp; h < 16; h += 8) {
                const float s = s_scores[h][lane];
                const float mx = max32(s);
                if (!isfinite(mx)) {
                    s_probs[qi][h][lane] = __float2half_rn(0.f);
                    if (lane == 0) old_s[qi][h] = 1.f;
                } else {
                    const float e = __expf(s - mx);
                    const float sum = sum32(e);
                    const float m_prev = max0[qi][h];
                    const float m_new = fmaxf(mx, m_prev);
                    const float a = isfinite(m_prev) ? __expf(m_prev - m_new) : 0.f;
                    const float b = __expf(mx - m_new);
                    s_probs[qi][h][lane] = __float2half_rn(e * (b * vs_cur));
                    if (lane == 0) {
                        old_s[qi][h] = a;
                        den[qi][h] = a * den[qi][h] + b * sum;
                        max0[qi][h] = m_new;
                    }
                }
            }
            __syncthreads();
        }

        // Wait for s_v of `cur`; s_k is now dead, so merge next batch & prefetch next s_k while running P @ V!
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        const int nxt = cur ^ 1;
        merge_next(nxt);
        if (s_cnt[nxt] > 0) stage_k(nxt);

        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (qi >= nq) break;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int h = g + 8 * (z >> 1);
                    result[qi][j][z] *= old_s[qi][h];
                }
            }
        }

        // Unpack s_v ONCE per k-half and apply to all nq queries via FP16 tensor cores!
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned int v_lo[4], v_hi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = warp * 32 + j * 8 + g;
                const unsigned short p_lo =
                    (unsigned short)s_v[k + 2 * c][col]
                    | ((unsigned short)s_v[k + 2 * c + 1][col] << 8);
                const unsigned short p_hi =
                    (unsigned short)s_v[k + 8 + 2 * c][col]
                    | ((unsigned short)s_v[k + 9 + 2 * c][col] << 8);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v_lo[j]) : "h"(p_lo));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v_hi[j]) : "h"(p_hi));
            }
            #pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                if (qi >= nq) break;
                unsigned a0, a1, a2, a3;
                const unsigned pa = (unsigned)__cvta_generic_to_shared(&s_probs[qi][q_lrow][k + q_lcol_bf16]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(result[qi][j][0]), "+f"(result[qi][j][1]),
                          "+f"(result[qi][j][2]), "+f"(result[qi][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(v_lo[j]), "r"(v_hi[j]));
                }
            }
        }
        __syncthreads();
        cur = nxt;
    }

    if constexpr (OUT_MXFP8) {
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (qi < nq) {
                __syncthreads();
                #pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int h = g + hi * 8;
                    const float inv_d = 1.f / (448.f * den[qi][h]);
                    float v[8], amax = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v0 = float(B(result[qi][j][hi * 2 + 0] * inv_d));
                        const float v1 = float(B(result[qi][j][hi * 2 + 1] * inv_d));
                        v[j * 2 + 0] = v0;
                        v[j * 2 + 1] = v1;
                        amax = fmaxf(amax, fmaxf(mx_abs_clamped(v0), mx_abs_clamped(v1)));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const int e = mx_e8m0_exponent(amax);
                    const float inv_s = mx_inv_scale(e);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = warp * 32 + j * 8 + 2 * c;
                        s_k[h][col + 0] = mx_e4m3(v[j * 2 + 0], inv_s);
                        s_k[h][col + 1] = mx_e4m3(v[j * 2 + 1], inv_s);
                    }
                    if (c == 0) {
                        sf_out[mx_sf_offset((unsigned int)(t0 + qi), (unsigned int)(h * 8 + warp), 128u)] =
                            (unsigned char)(e + 127);
                    }
                }
                __syncthreads();
                const uint4 qv = *reinterpret_cast<const uint4*>(&s_k[tid >> 4][(tid & 15) * 16]);
                st_cs_u4(reinterpret_cast<uint4*>(q_out + (size_t)(t0 + qi) * 4096u + (size_t)tid * 16u), qv);
            } else if (tid < 128) {
                sf_out[mx_sf_offset((unsigned int)(t0 + qi), (unsigned int)tid, 128u)] = 0u;
            }
        }
    } else {
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (qi >= nq) break;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int h = g + 8 * (z >> 1);
                    out[(size_t)((t0 + qi) * 16 + h) * 256u + warp * 32 + j * 8 + 2 * c + (z & 1)] =
                        B(result[qi][j][z] / (448.f * den[qi][h]));
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa_fp8_q4(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    B* __restrict__ out,
    int m
) {
    nano_online_mqa_fp8_q4_impl<false, false>(q, cache, ids, pos, out, nullptr, nullptr, m);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa_fp8_q4_mxfp8(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int m
) {
    nano_online_mqa_fp8_q4_impl<true, false>(q, cache, ids, pos, nullptr, q_out, sf_out, m);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa_fp8_q4_mxfp8_strided(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int m
) {
    nano_online_mqa_fp8_q4_impl<true, true>(q, cache, ids, pos, nullptr, q_out, sf_out, m);
}

// Grouped-slot decode/verify FP8 indexer scorer: reads contiguous 8 KiB IK_fp8 super-blocks
// ONCE per lane/group across up to 8 rows (up to 8x less DRAM + 2x FP8 + contiguous!).
// Grid: (256, num_groups, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_scores_fp8_grouped(
    const B* __restrict__ q,
    const B* __restrict__ g,
    const unsigned char* __restrict__ cache,
    float* __restrict__ scores,
    const int* __restrict__ pos,
    int cap,
    int step,
    int total_rows
) {
    atlas_pdl_enter();
    using namespace nano_fp8_kv;
    const int l = blockIdx.y;
    const int r0 = l * step;
    const int r_cnt = min(step, total_rows - r0);
    if (r_cnt <= 0) return;
    const int n_max = nano_pos(pos, r0 + r_cnt - 1) + 1;
    if (n_max <= 2048) return;
    const unsigned char* bank = cache + bank_off(pos, r0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nblks = (n_max + 63) >> 6;

    // Stage all `r_cnt <= 16` rows' queries [16][4][128] BF16 + gates [16][4].
    __shared__ __align__(16) B s_q[16][4][128];
    __shared__ float s_g[16][4];
    __shared__ float s_lut[256];
    s_lut[tid] = e4m3_to_f32((unsigned char)tid);
    const int n_rows = min(r_cnt, 16);
    for (int idx = tid; idx < n_rows * 512; idx += 256) {
        const int sr = idx >> 9, h = (idx >> 7) & 3, d = idx & 127;
        s_q[sr][h][d] = q[((size_t)(r0 + sr) * 4u + h) * 128u + d];
    }
    if (tid < n_rows * 4) {
        s_g[tid >> 2][tid & 3] = float(g[(size_t)(r0 + (tid >> 2)) * 4u + (tid & 3)]);
    }
    __syncthreads();

    for (int blk = blockIdx.x; blk < nblks; blk += gridDim.x) {
        const unsigned char* sb = bank + (size_t)blk * BLK_BYTES;
        const unsigned char* ik_b = sb + OFF_IK;
        const float* ik_sc = reinterpret_cast<const float*>(sb + OFF_IK_SC);
        // 8 warps walk the 64 tokens in this super-block (8 tokens/warp).
        for (int o = warp; o < 64; o += 8) {
            const int j = blk * 64 + o;
            if (j >= n_max) break;
            const float ks = ik_sc[o];
            const unsigned int raw4 = *reinterpret_cast<const unsigned int*>(ik_b + (size_t)o * 128u + lane * 4);
            float key[4];
            key[0] = s_lut[raw4 & 0xFFu] * ks;
            key[1] = s_lut[(raw4 >> 8) & 0xFFu] * ks;
            key[2] = s_lut[(raw4 >> 16) & 0xFFu] * ks;
            key[3] = s_lut[raw4 >> 24] * ks;

            #pragma unroll 1
            for (int sr = 0; sr < n_rows; ++sr) {
                const int n_r = nano_pos(pos, r0 + sr) + 1;
                if (n_r <= 2048 || j >= n_r) continue;
                float total = 0.f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[sr][h][lane * 4]);
                    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    const float2 q0 = __bfloat1622float2(qb[0]);
                    const float2 q1 = __bfloat1622float2(qb[1]);
                    const float s = q0.x * key[0] + q0.y * key[1] + q1.x * key[2] + q1.y * key[3];
                    total += fmaxf(sum32(s), 0.f) * s_g[sr][h];
                }
                if (lane == 0) scores[(size_t)(r0 + sr) * cap + j] = total;
            }
        }
    }
}

// Decode FP8 MQA (reads half-bandwidth K_fp8 + V_fp8 with exact scales).
// Grid: (16, 16, m), Block: (256, 1, 1). Compatible with nano_merge.
extern "C" __global__ void nano_mqa_fp8_kv(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    float* __restrict__ p
) {
    using namespace nano_fp8_kv;
    const int r = blockIdx.z, h = blockIdx.y, part = blockIdx.x;
    const int visible = nano_pos(pos, r) + 1;
    cache += bank_off(pos, r);
    const int count = min(min(visible, 2048) - 128 * part, 128);
    if (count <= 0) return;
    const int i = threadIdx.x, lane = i & 31;

    __shared__ float s_scores[128];
    __shared__ int s_tok[128];
    __shared__ float s_lut[256];
    s_lut[i] = e4m3_to_f32((unsigned char)i);
    if (i < count) {
        const int a = 128 * part + i;
        s_tok[i] = (visible > 2048) ? ids[(size_t)r * 2048u + a] : a;
    }
    __syncthreads();

    float query[8];
    const uint4 qv = *reinterpret_cast<const uint4*>(q + (size_t)(r * 16 + h) * 256u + lane * 8);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
        const float2 qf = __bfloat1622float2(qb[z]);
        query[2 * z] = qf.x;
        query[2 * z + 1] = qf.y;
    }

    for (int j = i >> 5; j < count; j += 8) {
        const int tok = s_tok[j];
        const unsigned char* sb = cache + (size_t)(tok >> 6) * BLK_BYTES;
        const int o = tok & 63;
        const float ks = reinterpret_cast<const float*>(sb + OFF_K_SC)[o];
        const uint2 kv = *reinterpret_cast<const uint2*>(sb + OFF_K + (size_t)o * 256u + lane * 8);
        const unsigned int w0 = kv.x, w1 = kv.y;
        float dot = query[0] * s_lut[w0 & 0xFFu] + query[1] * s_lut[(w0 >> 8) & 0xFFu]
                  + query[2] * s_lut[(w0 >> 16) & 0xFFu] + query[3] * s_lut[w0 >> 24]
                  + query[4] * s_lut[w1 & 0xFFu] + query[5] * s_lut[(w1 >> 8) & 0xFFu]
                  + query[6] * s_lut[(w1 >> 16) & 0xFFu] + query[7] * s_lut[w1 >> 24];
        dot = sum32(dot) * (ks * 0.0625f);
        if (lane == 0) s_scores[j] = dot;
    }
    __syncthreads();

    float m = -INFINITY;
    for (int j = lane; j < count; j += 32) m = fmaxf(m, s_scores[j]);
    for (int z = 16; z; z >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, z));
    __syncthreads();
    const float val = (i < count) ? expf(s_scores[i] - m) : 0.f;
    if (i < count) {
        const int tok = s_tok[i];
        const float vs = reinterpret_cast<const float*>(cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_V_SC)[tok & 63];
        s_scores[i] = val * vs;
    }
    const float den = sum256(val);
    float v = 0.f;
    for (int j = 0; j < count; ++j) {
        const int tok = s_tok[j];
        const unsigned char vb = cache[(size_t)(tok >> 6) * BLK_BYTES + OFF_V + (size_t)(tok & 63) * 256u + i];
        v = fmaf(s_scores[j], s_lut[vb], v);
    }
    p += ((size_t)(r * 16 + h) * 16u + part) * 258u;
    p[i] = v;
    if (i == 0) { p[256] = m; p[257] = den; }
}

// 16-head fused FP8/FP16 tensor-core decode MQA (16x less K/V reads than nano_mqa_fp8_kv!).
// 1 CTA per (part, row) loads K_fp8[<=128][256] & V_fp8[<=128][256] ONCE across all 16 heads,
// computes Q@K^T via FP8 m16n8k32 + online softmax + P@V via cvt.e4m3x2->f16x2 + FP16 m16n8k16,
// and writes the exact same split-K partials expected by nano_merge.
// Grid: (16, m, 1), Block: (256, 1, 1). Static SMEM = 35,712 B <= 48 KB (2 blocks/SM).
extern "C" __global__ void __launch_bounds__(256, 2) nano_mqa_fp8_kv_tc(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    float* __restrict__ p
) {
    atlas_pdl_enter();
    using namespace nano_fp8_kv;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const int visible = nano_pos(pos, r) + 1;
    cache += bank_off(pos, r);
    const int end = min(visible, 2048);
    const int count = min(end - 128 * part, 128);
    if (count <= 0) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 3, g = lane >> 2;
    const int wg = warp >> 2, kw = warp & 3;

    __shared__ __align__(16) unsigned char s_k[2][32][272]; // 17,408 B
    __shared__ __align__(16) unsigned char s_v[32][272];    //  8,704 B
    __shared__ __align__(16) unsigned char s_q[16][272];    //  4,352 B
    __shared__ float s_scores[16][32];                      //  2,048 B
    __shared__ __align__(16) __half s_probs[16][32];        //  1,024 B
    __shared__ int s_tok[128];                              //    512 B
    __shared__ float s_k_sc[128];                           //    512 B
    __shared__ float s_v_sc[128];                           //    512 B
    __shared__ float s_q_sc[16];                            //     64 B
    __shared__ float max0[16], den[16], old_s[16], next_s[16]; // 256 B

    if (tid < 16) { max0[tid] = -INFINITY; den[tid] = 0.f; }
    if (tid < 128) {
        const int a = 128 * part + min(tid, count - 1);
        const int tok = (visible > 2048) ? ids[(size_t)r * 2048u + a] : a;
        s_tok[tid] = tok;
        const unsigned char* sb = cache + (size_t)(tok >> 6) * BLK_BYTES;
        const int o = tok & 63;
        s_k_sc[tid] = reinterpret_cast<const float*>(sb + OFF_K_SC)[o];
        s_v_sc[tid] = reinterpret_cast<const float*>(sb + OFF_V_SC)[o];
    }

    // Quantize Q[r][0..15][0..255] -> FP8 once per CTA (16 threads/head).
    {
        const int h = tid >> 4, q16 = tid & 15;
        const uint4* qp = reinterpret_cast<const uint4*>(q + (size_t)(r * 16 + h) * 256u + q16 * 16);
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 raw = qp[u];
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(hb[m]);
                vals[u * 8 + 2 * m] = f.x;
                vals[u * 8 + 2 * m + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        if (q16 == 0) s_q_sc[h] = sc;
        unsigned int w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned short p0_e, p1_e;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p0_e) : "f"(vals[4 * i + 1] * inv), "f"(vals[4 * i + 0] * inv));
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p1_e) : "f"(vals[4 * i + 3] * inv), "f"(vals[4 * i + 2] * inv));
            w[i] = (unsigned int)p0_e | ((unsigned int)p1_e << 16);
        }
        *reinterpret_cast<uint4*>(&s_q[h][q16 * 16]) = make_uint4(w[0], w[1], w[2], w[3]);
    }
    __syncthreads();

    auto cp16_ca = [](void* dst, const void* src) {
        const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    };
    auto stage_k = [&](int buf, int base_k) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int rr = idx >> 4, c16 = (idx & 15) * 16;
            const int tok = s_tok[base_k + rr];
            const unsigned char* src = cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_K + (size_t)(tok & 63) * 256u + c16;
            cp16_ca(&s_k[buf][rr][c16], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_v = [&](int base_k) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int rr = idx >> 4, c16 = (idx & 15) * 16;
            const int tok = s_tok[base_k + rr];
            const unsigned char* src = cache + (size_t)(tok >> 6) * BLK_BYTES + OFF_V + (size_t)(tok & 63) * 256u + c16;
            cp16_ca(&s_v[rr][c16], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float result[4][4] = {};
    const int nchunks = (count + 31) >> 5;
    const int q_lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol_fp8 = 16 * (lane >> 4);
    const int q_lcol_f16 = 8 * (lane >> 4);
    const int k_lrow = kw * 8 + (lane & 7);
    const int k_lcol_fp8 = 16 * ((lane >> 3) & 1);

    stage_k(0, 0);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int buf = ch & 1;
        const int base_k = ch * 32;
        const int c_live = min(count - base_k, 32);

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_v(base_k);
        if (ch + 1 < nchunks) stage_k(buf ^ 1, base_k + 32);

        // Q[16, 256] @ K[32, 256]^T via FP8 tensor cores (overlaps V + next K!).
        {
            float dot[4] = {};
            const int k_start = wg * 128;
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                unsigned a0, a1, a2, a3, b0, b1;
                const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][k_start + k + q_lcol_fp8]);
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[buf][k_lrow][k_start + k + k_lcol_fp8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            if (wg == 0) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) s_scores[g + 8 * (z >> 1)][kw * 8 + 2 * c + (z & 1)] = dot[z];
            }
            __syncthreads();
            if (wg == 1) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int col = kw * 8 + 2 * c + (z & 1);
                    const int h = g + 8 * (z >> 1);
                    const float tot = s_scores[h][col] + dot[z];
                    s_scores[h][col] = (col < c_live) ? (tot * (0.0625f * s_q_sc[h] * s_k_sc[base_k + col])) : -INFINITY;
                }
            }
        }
        __syncthreads();

        const float vs = s_v_sc[base_k + lane] * 448.f;
        #pragma unroll
        for (int h = warp; h < 16; h += 8) {
            const float s = s_scores[h][lane];
            const float mx = max32(s);
            const float e = __expf(s - mx);
            s_probs[h][lane] = __float2half_rn(e * vs);
            const float sum = sum32(e);
            if (lane == 0) {
                const float m_prev = max0[h];
                const float m_new = fmaxf(mx, m_prev);
                const float a = isfinite(m_prev) ? __expf(m_prev - m_new) : 0.f;
                const float b = __expf(mx - m_new);
                old_s[h] = a;
                next_s[h] = b * (1.f / 448.f);
                den[h] = a * den[h] + b * sum;
                max0[h] = m_new;
            }
        }

        if (ch + 1 < nchunks) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        float pv[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned a0, a1, a2, a3;
            const unsigned pa = (unsigned)__cvta_generic_to_shared(&s_probs[q_lrow][k + q_lcol_f16]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = warp * 32 + j * 8 + g;
                const unsigned short p_lo =
                    (unsigned short)s_v[k + 2 * c][col]
                    | ((unsigned short)s_v[k + 2 * c + 1][col] << 8);
                const unsigned short p_hi =
                    (unsigned short)s_v[k + 8 + 2 * c][col]
                    | ((unsigned short)s_v[k + 9 + 2 * c][col] << 8);
                unsigned int lo, hi;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(p_lo));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(p_hi));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(pv[j][0]), "+f"(pv[j][1]), "+f"(pv[j][2]), "+f"(pv[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(lo), "r"(hi));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int h = g + 8 * (z >> 1);
                result[j][z] = old_s[h] * result[j][z] + next_s[h] * pv[j][z];
            }
        }
    }

    // Write unnormalized partial outputs + (max0, den) in exact nano_merge layout.
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int h = g + 8 * (z >> 1);
            const int col = warp * 32 + j * 8 + 2 * c + (z & 1);
            p[((size_t)(r * 16 + h) * 16u + part) * 258u + col] = result[j][z];
        }
    }
    if (warp == 0 && lane < 16) {
        float* ph = p + ((size_t)(r * 16 + lane) * 16u + part) * 258u;
        ph[256] = max0[lane];
        ph[257] = den[lane];
    }
}

// Tree-DFlash2 / Tree-MTP FP8 indexer scorer (prefix in main FP8 KV + ancestors in tree_sb).
// Grid: (256, m, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_scores_tree_fp8_kv(
    const B* __restrict__ q,
    const B* __restrict__ g,
    const unsigned char* __restrict__ cache,
    const unsigned char* __restrict__ tree_sb,
    float* __restrict__ scores,
    const int* __restrict__ pos,
    const int* __restrict__ tree_meta,
    int cap
) {
    using namespace nano_fp8_kv;
    const int r = blockIdx.y;
    const int base_pos = pos[3];
    const int d = tree_meta[16 + r];
    const int n = base_pos + d + 1;
    if (n <= 2048) return;
    cache += bank_off(pos, 0);
    const int* anc = tree_meta + 32 + r * 16;
    const int tid = threadIdx.x, lane = tid & 31;

    __shared__ float s_lut[256];
    s_lut[tid] = e4m3_to_f32((unsigned char)tid);
    __syncthreads();

    for (int j = blockIdx.x * 8 + (tid >> 5); j < n; j += gridDim.x * 8) {
        const unsigned char* sb = (j < base_pos) ? (cache + (size_t)(j >> 6) * BLK_BYTES) : tree_sb;
        const int o = (j < base_pos) ? (j & 63) : anc[j - base_pos];
        const float ks = reinterpret_cast<const float*>(sb + OFF_IK_SC)[o];
        const unsigned int raw4 = *reinterpret_cast<const unsigned int*>(sb + OFF_IK + (size_t)o * 128u + lane * 4);
        float key[4];
        key[0] = s_lut[raw4 & 0xFFu] * ks;
        key[1] = s_lut[(raw4 >> 8) & 0xFFu] * ks;
        key[2] = s_lut[(raw4 >> 16) & 0xFFu] * ks;
        key[3] = s_lut[raw4 >> 24] * ks;
        float total = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint2 qv = *reinterpret_cast<const uint2*>(q + ((size_t)r * 4u + h) * 128u + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const float2 q0 = __bfloat1622float2(qb[0]);
            const float2 q1 = __bfloat1622float2(qb[1]);
            const float s = q0.x * key[0] + q0.y * key[1] + q1.x * key[2] + q1.y * key[3];
            total += fmaxf(sum32(s), 0.f) * float(g[4 * r + h]);
        }
        if (lane == 0) scores[(size_t)r * cap + j] = total;
    }
}

// Tree-DFlash2 / Tree-MTP FP8 MQA.
// Grid: (16, 16, m), Block: (256, 1, 1). Compatible with nano_merge_tree.
extern "C" __global__ void nano_mqa_tree_fp8_kv(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const unsigned char* __restrict__ tree_sb,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    const int* __restrict__ tree_meta,
    float* __restrict__ p
) {
    using namespace nano_fp8_kv;
    const int r = blockIdx.z, h = blockIdx.y, part = blockIdx.x;
    const int base_pos = pos[3];
    const int d = tree_meta[16 + r];
    const int visible = base_pos + d + 1;
    cache += bank_off(pos, 0);
    const int count = min(min(visible, 2048) - 128 * part, 128);
    if (count <= 0) return;
    const int* anc = tree_meta + 32 + r * 16;
    const int i = threadIdx.x, lane = i & 31;

    __shared__ float s_scores[128];
    __shared__ int tok_idx[128]; // >= 0: main cache idx; < 0: -(tree_row + 1)
    __shared__ float s_lut[256];
    s_lut[i] = e4m3_to_f32((unsigned char)i);
    if (i < count) {
        const int a = 128 * part + i;
        const int idx = (visible > 2048) ? ids[(size_t)r * 2048u + a] : a;
        tok_idx[i] = (idx < base_pos) ? idx : -(anc[idx - base_pos] + 1);
    }
    __syncthreads();

    float query[8];
    const uint4 qv = *reinterpret_cast<const uint4*>(q + (size_t)(r * 16 + h) * 256u + lane * 8);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
        const float2 qf = __bfloat1622float2(qb[z]);
        query[2 * z] = qf.x;
        query[2 * z + 1] = qf.y;
    }

    for (int j = i >> 5; j < count; j += 8) {
        const int ti = tok_idx[j];
        const unsigned char* sb = (ti >= 0) ? (cache + (size_t)(ti >> 6) * BLK_BYTES) : tree_sb;
        const int o = (ti >= 0) ? (ti & 63) : (-ti - 1);
        const float ks = reinterpret_cast<const float*>(sb + OFF_K_SC)[o];
        const uint2 kv = *reinterpret_cast<const uint2*>(sb + OFF_K + (size_t)o * 256u + lane * 8);
        const unsigned int w0 = kv.x, w1 = kv.y;
        float dot = query[0] * s_lut[w0 & 0xFFu] + query[1] * s_lut[(w0 >> 8) & 0xFFu]
                  + query[2] * s_lut[(w0 >> 16) & 0xFFu] + query[3] * s_lut[w0 >> 24]
                  + query[4] * s_lut[w1 & 0xFFu] + query[5] * s_lut[(w1 >> 8) & 0xFFu]
                  + query[6] * s_lut[(w1 >> 16) & 0xFFu] + query[7] * s_lut[w1 >> 24];
        dot = sum32(dot) * (ks * 0.0625f);
        if (lane == 0) s_scores[j] = dot;
    }
    __syncthreads();

    float m = -INFINITY;
    for (int j = lane; j < count; j += 32) m = fmaxf(m, s_scores[j]);
    for (int z = 16; z; z >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, z));
    __syncthreads();
    const float val = (i < count) ? expf(s_scores[i] - m) : 0.f;
    if (i < count) {
        const int ti = tok_idx[i];
        const unsigned char* sb = (ti >= 0) ? (cache + (size_t)(ti >> 6) * BLK_BYTES) : tree_sb;
        const int o = (ti >= 0) ? (ti & 63) : (-ti - 1);
        const float vs = reinterpret_cast<const float*>(sb + OFF_V_SC)[o];
        s_scores[i] = val * vs;
    }
    const float den = sum256(val);
    float v = 0.f;
    for (int j = 0; j < count; ++j) {
        const int ti = tok_idx[j];
        const unsigned char* sb = (ti >= 0) ? (cache + (size_t)(ti >> 6) * BLK_BYTES) : tree_sb;
        const int o = (ti >= 0) ? (ti & 63) : (-ti - 1);
        const unsigned char vb = sb[OFF_V + (size_t)o * 256u + i];
        v = fmaf(s_scores[j], s_lut[vb], v);
    }
    p += ((size_t)(r * 16 + h) * 16u + part) * 258u;
    p[i] = v;
    if (i == 0) { p[256] = m; p[257] = den; }
}

// Grouped FP8 tree indexer scorer: reads prefix IK_fp8 super-blocks ONCE across all m <= 16
// tree nodes (up to 16x less DRAM than nano_scores_tree_fp8_kv!) and scores tree_sb ancestors.
// Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_scores_tree_fp8_grouped(
    const B* __restrict__ q,
    const B* __restrict__ g,
    const unsigned char* __restrict__ cache,
    const unsigned char* __restrict__ tree_sb,
    float* __restrict__ scores,
    const int* __restrict__ pos,
    const int* __restrict__ tree_meta,
    int cap,
    int m
) {
    atlas_pdl_enter();
    using namespace nano_fp8_kv;
    const int base_pos = pos[3];
    const int n_rows = min(m, 16);
    if (n_rows <= 0) return;
    int max_n = 0;
    for (int r = 0; r < n_rows; ++r) {
        const int nr = base_pos + tree_meta[16 + r] + 1;
        if (nr > max_n) max_n = nr;
    }
    if (max_n <= 2048) return;
    const unsigned char* bank = cache + bank_off(pos, 0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ __align__(16) B s_q[16][4][128];
    __shared__ float s_g[16][4];
    __shared__ float s_lut[256];
    __shared__ int s_d[16];
    s_lut[tid] = e4m3_to_f32((unsigned char)tid);
    for (int idx = tid; idx < n_rows * 512; idx += 256) {
        const int sr = idx >> 9, h = (idx >> 7) & 3, d = idx & 127;
        s_q[sr][h][d] = q[((size_t)sr * 4u + h) * 128u + d];
    }
    if (tid < n_rows * 4) {
        s_g[tid >> 2][tid & 3] = float(g[(size_t)(tid >> 2) * 4u + (tid & 3)]);
    }
    if (tid < n_rows) {
        s_d[tid] = tree_meta[16 + tid];
    }
    __syncthreads();

    // 1. Score all shared prefix super-blocks [0 .. base_pos) ONCE across all n_rows!
    const int nblks = (base_pos + 63) >> 6;
    for (int blk = blockIdx.x; blk < nblks; blk += gridDim.x) {
        const unsigned char* sb = bank + (size_t)blk * BLK_BYTES;
        const unsigned char* ik_b = sb + OFF_IK;
        const float* ik_sc = reinterpret_cast<const float*>(sb + OFF_IK_SC);
        for (int o = warp; o < 64; o += 8) {
            const int j = blk * 64 + o;
            if (j >= base_pos) break;
            const float ks = ik_sc[o];
            const unsigned int raw4 = *reinterpret_cast<const unsigned int*>(ik_b + (size_t)o * 128u + lane * 4);
            float key[4];
            key[0] = s_lut[raw4 & 0xFFu] * ks;
            key[1] = s_lut[(raw4 >> 8) & 0xFFu] * ks;
            key[2] = s_lut[(raw4 >> 16) & 0xFFu] * ks;
            key[3] = s_lut[raw4 >> 24] * ks;
            #pragma unroll 1
            for (int sr = 0; sr < n_rows; ++sr) {
                if (base_pos + s_d[sr] + 1 <= 2048) continue;
                float total = 0.f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[sr][h][lane * 4]);
                    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    const float2 q0 = __bfloat1622float2(qb[0]);
                    const float2 q1 = __bfloat1622float2(qb[1]);
                    const float s = q0.x * key[0] + q0.y * key[1] + q1.x * key[2] + q1.y * key[3];
                    total += fmaxf(sum32(s), 0.f) * s_g[sr][h];
                }
                if (lane == 0) scores[(size_t)sr * cap + j] = total;
            }
        }
    }

    // 2. Score the tiny <= 16 tree ancestor tokens in blockIdx.x == 0.
    if (blockIdx.x == 0) {
        const float* tk_sc = reinterpret_cast<const float*>(tree_sb + OFF_IK_SC);
        const unsigned char* tk_b = tree_sb + OFF_IK;
        for (int sr = warp; sr < n_rows; sr += 8) {
            const int d = s_d[sr];
            if (base_pos + d + 1 <= 2048) continue;
            const int* anc = tree_meta + 32 + sr * 16;
            for (int dd = 0; dd <= d; ++dd) {
                const int o = anc[dd];
                const float ks = tk_sc[o];
                const unsigned int raw4 = *reinterpret_cast<const unsigned int*>(tk_b + (size_t)o * 128u + lane * 4);
                float key[4];
                key[0] = s_lut[raw4 & 0xFFu] * ks;
                key[1] = s_lut[(raw4 >> 8) & 0xFFu] * ks;
                key[2] = s_lut[(raw4 >> 16) & 0xFFu] * ks;
                key[3] = s_lut[raw4 >> 24] * ks;
                float total = 0.f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[sr][h][lane * 4]);
                    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    const float2 q0 = __bfloat1622float2(qb[0]);
                    const float2 q1 = __bfloat1622float2(qb[1]);
                    const float s = q0.x * key[0] + q0.y * key[1] + q1.x * key[2] + q1.y * key[3];
                    total += fmaxf(sum32(s), 0.f) * s_g[sr][h];
                }
                if (lane == 0) scores[(size_t)sr * cap + base_pos + dd] = total;
            }
        }
    }
}

// 16-head fused FP8/FP16 tensor-core Tree-DFlash2 / Tree-MTP decode MQA (16x less K/V reads!).
// Grid: (16, m, 1), Block: (256, 1, 1). Compatible with nano_merge_tree.
extern "C" __global__ void __launch_bounds__(256, 2) nano_mqa_tree_fp8_tc(
    const B* __restrict__ q,
    const unsigned char* __restrict__ cache,
    const unsigned char* __restrict__ tree_sb,
    const int* __restrict__ ids,
    const int* __restrict__ pos,
    const int* __restrict__ tree_meta,
    float* __restrict__ p
) {
    atlas_pdl_enter();
    using namespace nano_fp8_kv;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const int base_pos = pos[3];
    const int d = tree_meta[16 + r];
    const int visible = base_pos + d + 1;
    cache += bank_off(pos, 0);
    const int end = min(visible, 2048);
    const int count = min(end - 128 * part, 128);
    if (count <= 0) return;
    const int* anc = tree_meta + 32 + r * 16;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 3, g = lane >> 2;
    const int wg = warp >> 2, kw = warp & 3;

    __shared__ __align__(16) unsigned char s_k[2][32][272]; // 17,408 B
    __shared__ __align__(16) unsigned char s_v[32][272];    //  8,704 B
    __shared__ __align__(16) unsigned char s_q[16][272];    //  4,352 B
    __shared__ float s_scores[16][32];                      //  2,048 B
    __shared__ __align__(16) __half s_probs[16][32];        //  1,024 B
    __shared__ int s_tok[128];                              // >= 0: main cache; < 0: -(tree_row + 1)
    __shared__ float s_k_sc[128];                           //    512 B
    __shared__ float s_v_sc[128];                           //    512 B
    __shared__ float s_q_sc[16];                            //     64 B
    __shared__ float max0[16], den[16], old_s[16], next_s[16]; // 256 B

    if (tid < 16) { max0[tid] = -INFINITY; den[tid] = 0.f; }
    if (tid < 128) {
        const int a = 128 * part + min(tid, count - 1);
        const int idx = (visible > 2048) ? ids[(size_t)r * 2048u + a] : a;
        const int ti = (idx < base_pos) ? idx : -(anc[idx - base_pos] + 1);
        s_tok[tid] = ti;
        const unsigned char* sb = (ti >= 0) ? (cache + (size_t)(ti >> 6) * BLK_BYTES) : tree_sb;
        const int o = (ti >= 0) ? (ti & 63) : (-ti - 1);
        s_k_sc[tid] = reinterpret_cast<const float*>(sb + OFF_K_SC)[o];
        s_v_sc[tid] = reinterpret_cast<const float*>(sb + OFF_V_SC)[o];
    }

    {
        const int h = tid >> 4, q16 = tid & 15;
        const uint4* qp = reinterpret_cast<const uint4*>(q + (size_t)(r * 16 + h) * 256u + q16 * 16);
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 raw = qp[u];
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(hb[m]);
                vals[u * 8 + 2 * m] = f.x;
                vals[u * 8 + 2 * m + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        if (q16 == 0) s_q_sc[h] = sc;
        unsigned int w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned short p0_e, p1_e;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p0_e) : "f"(vals[4 * i + 1] * inv), "f"(vals[4 * i + 0] * inv));
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p1_e) : "f"(vals[4 * i + 3] * inv), "f"(vals[4 * i + 2] * inv));
            w[i] = (unsigned int)p0_e | ((unsigned int)p1_e << 16);
        }
        *reinterpret_cast<uint4*>(&s_q[h][q16 * 16]) = make_uint4(w[0], w[1], w[2], w[3]);
    }
    __syncthreads();

    auto cp16_ca = [](void* dst, const void* src) {
        const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    };
    auto stage_k = [&](int buf, int base_k) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int rr = idx >> 4, c16 = (idx & 15) * 16;
            const int ti = s_tok[base_k + rr];
            const unsigned char* sb = (ti >= 0) ? (cache + (size_t)(ti >> 6) * BLK_BYTES) : tree_sb;
            const int o = (ti >= 0) ? (ti & 63) : (-ti - 1);
            cp16_ca(&s_k[buf][rr][c16], sb + OFF_K + (size_t)o * 256u + c16);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_v = [&](int base_k) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int rr = idx >> 4, c16 = (idx & 15) * 16;
            const int ti = s_tok[base_k + rr];
            const unsigned char* sb = (ti >= 0) ? (cache + (size_t)(ti >> 6) * BLK_BYTES) : tree_sb;
            const int o = (ti >= 0) ? (ti & 63) : (-ti - 1);
            cp16_ca(&s_v[rr][c16], sb + OFF_V + (size_t)o * 256u + c16);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float result[4][4] = {};
    const int nchunks = (count + 31) >> 5;
    const int q_lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol_fp8 = 16 * (lane >> 4);
    const int q_lcol_f16 = 8 * (lane >> 4);
    const int k_lrow = kw * 8 + (lane & 7);
    const int k_lcol_fp8 = 16 * ((lane >> 3) & 1);

    stage_k(0, 0);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int buf = ch & 1;
        const int base_k = ch * 32;
        const int c_live = min(count - base_k, 32);

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_v(base_k);
        if (ch + 1 < nchunks) stage_k(buf ^ 1, base_k + 32);

        {
            float dot[4] = {};
            const int k_start = wg * 128;
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                unsigned a0, a1, a2, a3, b0, b1;
                const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][k_start + k + q_lcol_fp8]);
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[buf][k_lrow][k_start + k + k_lcol_fp8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            if (wg == 0) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) s_scores[g + 8 * (z >> 1)][kw * 8 + 2 * c + (z & 1)] = dot[z];
            }
            __syncthreads();
            if (wg == 1) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int col = kw * 8 + 2 * c + (z & 1);
                    const int h = g + 8 * (z >> 1);
                    const float tot = s_scores[h][col] + dot[z];
                    s_scores[h][col] = (col < c_live) ? (tot * (0.0625f * s_q_sc[h] * s_k_sc[base_k + col])) : -INFINITY;
                }
            }
        }
        __syncthreads();

        const float vs = s_v_sc[base_k + lane] * 448.f;
        #pragma unroll
        for (int h = warp; h < 16; h += 8) {
            const float s = s_scores[h][lane];
            const float mx = max32(s);
            const float e = __expf(s - mx);
            s_probs[h][lane] = __float2half_rn(e * vs);
            const float sum = sum32(e);
            if (lane == 0) {
                const float m_prev = max0[h];
                const float m_new = fmaxf(mx, m_prev);
                const float a = isfinite(m_prev) ? __expf(m_prev - m_new) : 0.f;
                const float b = __expf(mx - m_new);
                old_s[h] = a;
                next_s[h] = b * (1.f / 448.f);
                den[h] = a * den[h] + b * sum;
                max0[h] = m_new;
            }
        }

        if (ch + 1 < nchunks) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        float pv[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned a0, a1, a2, a3;
            const unsigned pa = (unsigned)__cvta_generic_to_shared(&s_probs[q_lrow][k + q_lcol_f16]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = warp * 32 + j * 8 + g;
                const unsigned short p_lo =
                    (unsigned short)s_v[k + 2 * c][col]
                    | ((unsigned short)s_v[k + 2 * c + 1][col] << 8);
                const unsigned short p_hi =
                    (unsigned short)s_v[k + 8 + 2 * c][col]
                    | ((unsigned short)s_v[k + 9 + 2 * c][col] << 8);
                unsigned int lo, hi;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(p_lo));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(p_hi));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(pv[j][0]), "+f"(pv[j][1]), "+f"(pv[j][2]), "+f"(pv[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(lo), "r"(hi));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int h = g + 8 * (z >> 1);
                result[j][z] = old_s[h] * result[j][z] + next_s[h] * pv[j][z];
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int h = g + 8 * (z >> 1);
            const int col = warp * 32 + j * 8 + 2 * c + (z & 1);
            p[((size_t)(r * 16 + h) * 16u + part) * 258u + col] = result[j][z];
        }
    }
    if (warp == 0 && lane < 16) {
        float* ph = p + ((size_t)(r * 16 + lane) * 16u + part) * 258u;
        ph[256] = max0[lane];
        ph[257] = den[lane];
    }
}
