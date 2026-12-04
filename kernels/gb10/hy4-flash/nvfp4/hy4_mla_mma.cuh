// SPDX-License-Identifier: AGPL-3.0-only
// Tensor-core hy4_mla_batch_partial: one CTA per (row, 128-key partition,
// 16-head tile). The scalar kernel re-reads every 576-dim KV row per local
// head; here the CTA gathers K into shared once per 16-head tile (two
// 64-key chunks to fit the ~99KB opt-in smem cap on sm_120) and runs both
// attention GEMMs on tensor cores for the tile's heads.
//
//   scores  = (K[128 x 576] @ Q[576 x heads]) * 1/16      bf16 -> fp32
//   partial = softmax(scores) @ K[128 x 512]              bf16 -> fp32
//
// Softmax is online across the two K chunks: a running max/denominator
// per head, and the GEMM2 accumulators rescale by exp(old-max - new-max)
// between chunks — same math as the scalar impl's single-pass softmax.
//
// Gate: ATLAS_HY4_MLA_MMA=1, heads <= 32 in 16-head tiles.

#include <cuda_bf16.h>

#define MLM_KEYS 128
#define MLM_KCH 64
#define MLM_DIMS 512
#define MLM_SCORE_DIMS 576
#define MLM_KP 584
#define MLM_HEADS 16
#define MLM_PP 72

// Dynamic shared carve: srows | sMaxD | sS | sPt | sQ | sK
//   sMaxD per head: [0]=running max, [1]=running denom, [2]=rescale
#define MLM_OFF_ROWS 0
#define MLM_OFF_MAXD (MLM_OFF_ROWS + MLM_KEYS * 4)
#define MLM_OFF_S (MLM_OFF_MAXD + MLM_HEADS * 3 * 4)
#define MLM_OFF_PT (MLM_OFF_S + MLM_KCH * MLM_HEADS * 4)
#define MLM_OFF_Q (MLM_OFF_PT + MLM_HEADS * MLM_PP * 2)
#define MLM_OFF_K (MLM_OFF_Q + MLM_HEADS * MLM_KP * 2)
#define MLM_SMEM_BYTES (MLM_OFF_K + MLM_KCH * MLM_KP * 2)

__device__ __forceinline__ void mlm_cp16(void* dst, const void* src, bool pred) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(src), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void mlm_commit() {
    asm volatile("cp.async.commit_group;\n");
}
__device__ __forceinline__ void mlm_wait0() {
    asm volatile("cp.async.wait_group 0;\n");
}

// bf16 m16n8k16
__device__ __forceinline__ void mlm_mma(float& c0, float& c1, float& c2, float& c3,
                                        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mlm_ldx4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                         const void* addr) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void mlm_ldx2(unsigned& r0, unsigned& r1, const void* addr) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void mlm_ldx2t(unsigned& r0, unsigned& r1, const void* addr) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

extern "C" __global__ void hy4_mla_batch_partial_mma(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ cache,
    const unsigned* __restrict__ table,
    const int* __restrict__ indices,
    float* __restrict__ partials,
    unsigned position,
    unsigned page_size,
    unsigned columns,
    unsigned window,
    unsigned count,
    unsigned splits,
    unsigned heads,
    unsigned index_stride) {
    extern __shared__ unsigned char smem[];
    int* srows = (int*)(smem + MLM_OFF_ROWS);
    float* sMaxD = (float*)(smem + MLM_OFF_MAXD);
    float* sS = (float*)(smem + MLM_OFF_S);                  // [key][head]
    __nv_bfloat16* sPt = (__nv_bfloat16*)(smem + MLM_OFF_PT); // [head][key]
    __nv_bfloat16* sQ = (__nv_bfloat16*)(smem + MLM_OFF_Q);   // [head][576]
    __nv_bfloat16* sK = (__nv_bfloat16*)(smem + MLM_OFF_K);   // [64][576]

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;
    const unsigned row = blockIdx.y;
    const unsigned part = blockIdx.x;
    const unsigned h0 = blockIdx.z * MLM_HEADS;
    const unsigned hn = min(MLM_HEADS, heads > h0 ? heads - h0 : 0);
    if (hn == 0) return;
    const unsigned first = part * MLM_KEYS;
    const unsigned gid = lane >> 2;
    const unsigned t4 = lane & 3;

    // ---- resolve logical->physical rows for this partition ----
    // Mirrors hy4_mla_partial_impl: valid = logical>=0 && <=position && >=begin
    unsigned pos = position + row;
    unsigned row_count = window
        ? min(pos + 1, window)
        : min(pos / 4, index_stride / 4 - 1) * 4 + pos % 4 + 1;
    if (first >= row_count) {
        float* out = partials + (((size_t)row * heads + h0) * splits + part) * 514;
        for (unsigned h = 0; h < hn; ++h) {
            for (unsigned d = tid; d < MLM_DIMS; d += blockDim.x) {
                out[h * splits * 514 + d] = 0.f;
            }
        }
        if (tid < hn) {
            out[tid * splits * 514 + 512] = -INFINITY;
            out[tid * splits * 514 + 513] = 0.f;
        }
        return;
    }
    unsigned begin = window && pos + 1 > window ? pos + 1 - window : 0;
    for (unsigned i = tid; i < MLM_KEYS; i += blockDim.x) {
        unsigned at = first + i;
        int phys = -1;
        if (at < row_count) {
            int logical = indices ? indices[row * index_stride + at]
                                  : (int)(begin + at);
            if (logical >= 0 && (unsigned)logical <= pos &&
                (unsigned)logical >= begin) {
                unsigned page = (unsigned)logical / page_size;
                unsigned pcol = window ? page % columns : page;
                phys = (int)(table[pcol] * page_size +
                             (unsigned)logical % page_size);
            }
        }
        srows[i] = phys;
    }
    __syncthreads();

    // ---- gather Q once (16 heads x 576 dims) ----
    const __nv_bfloat16* qbase = q + ((size_t)row * heads + h0) * 576;
    for (unsigned i = tid; i < MLM_HEADS * (MLM_SCORE_DIMS / 8);
         i += blockDim.x) {
        unsigned h = i / (MLM_SCORE_DIMS / 8);
        unsigned seg = i % (MLM_SCORE_DIMS / 8);
        mlm_cp16(sQ + h * MLM_KP + seg * 8, qbase + h * 576 + seg * 8,
                 h < hn);
    }
    mlm_commit();
    mlm_wait0();
    __syncthreads();

    // GEMM2 accumulators live across both chunks: warp w owns dims
    // n0 = w*64 .. +64 (8 n-tiles of 8), m = all 16 heads.
    float acc[8][4];
    memset(acc, 0, sizeof(acc));

    const unsigned mt = warp & 3;   // GEMM1: 4 key m-tiles of 16
    const unsigned ht = warp >> 2;  // GEMM1: 2 head n-tiles of 8
    const unsigned n0 = warp * 64;  // GEMM2 dim base
    const unsigned ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const unsigned ac4 = (lane >> 4) * 8;
    const unsigned br = lane & 7;
    const unsigned bc2 = ((lane >> 3) & 1) * 8;

    for (unsigned chunk = 0; chunk < 2; ++chunk) {
        if (chunk == 1 && first + MLM_KCH >= row_count) break;
        // ---- gather this chunk's 64 keys x 576 dims ----
        for (unsigned i = tid; i < MLM_KCH * (MLM_SCORE_DIMS / 8);
             i += blockDim.x) {
            unsigned k = i / (MLM_SCORE_DIMS / 8);
            unsigned seg = i % (MLM_SCORE_DIMS / 8);
            int phys = srows[chunk * MLM_KCH + k];
            mlm_cp16(sK + k * MLM_KP + seg * 8,
                     phys >= 0 ? cache + (size_t)phys * 576 + seg * 8
                               : cache,
                     phys >= 0);
        }
        mlm_commit();
        mlm_wait0();
        __syncthreads();

        // ---- GEMM1 chunk: sS[key][head] = 1/16 * K.Q over 576 dims ----
        {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            for (unsigned ks = 0; ks < MLM_SCORE_DIMS; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                mlm_ldx4(a0, a1, a2, a3,
                         sK + (mt * 16 + ar) * MLM_KP + ks + ac4);
                mlm_ldx2(b0, b1,
                         sQ + (ht * 8 + br) * MLM_KP + ks + bc2);
                mlm_mma(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            unsigned key_base = chunk * MLM_KCH + mt * 16;
            unsigned head_base = ht * 8;
            int k0 = srows[key_base + gid], k1 = srows[key_base + gid + 8];
            float neg = -INFINITY;
            sS[(mt * 16 + gid) * MLM_HEADS + head_base + t4 * 2] =
                (k0 >= 0 && head_base + t4 * 2 < hn) ? c0 * 0.0625f : neg;
            sS[(mt * 16 + gid) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k0 >= 0 && head_base + t4 * 2 + 1 < hn) ? c1 * 0.0625f : neg;
            sS[(mt * 16 + gid + 8) * MLM_HEADS + head_base + t4 * 2] =
                (k1 >= 0 && head_base + t4 * 2 < hn) ? c2 * 0.0625f : neg;
            sS[(mt * 16 + gid + 8) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k1 >= 0 && head_base + t4 * 2 + 1 < hn) ? c3 * 0.0625f : neg;
        }
        __syncthreads();

        // ---- online softmax for this chunk; one half-warp per head ----
        {
            unsigned h = warp * 2 + (lane >> 4);
            unsigned kc = lane & 15;
            float sc[4];
            float mx = -INFINITY;
            bool hv = h < hn;
            for (unsigned j = 0; j < 4; ++j) {
                sc[j] = hv ? sS[(kc * 4 + j) * MLM_HEADS + h] : -INFINITY;
                mx = fmaxf(mx, sc[j]);
            }
            for (unsigned s = 1; s < 16; s <<= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
            float mold = hv ? sMaxD[h * 3] : -INFINITY;
            // merge: M_new = max(M_old, mx)
            if (chunk == 0) mold = -INFINITY;
            float mnew = fmaxf(mold, mx);
            float den = 0.f;
            for (unsigned j = 0; j < 4; ++j) {
                float e = sc[j] == -INFINITY ? 0.f : __expf(sc[j] - mnew);
                sc[j] = e;
                den += e;
            }
            for (unsigned s = 1; s < 16; s <<= 1)
                den += __shfl_xor_sync(0xffffffffu, den, s);
            float scale = mold == -INFINITY ? 0.f : __expf(mold - mnew);
            if (hv) {
                for (unsigned j = 0; j < 4; ++j)
                    sPt[h * MLM_PP + kc * 4 + j] = __float2bfloat16_rn(sc[j]);
                if (kc == 0) {
                    sMaxD[h * 3] = mnew;
                    sMaxD[h * 3 + 1] =
                        (chunk == 0 ? 0.f : sMaxD[h * 3 + 1] * scale) + den;
                    sMaxD[h * 3 + 2] = scale;
                }
            }
        }
        __syncthreads();

        // ---- GEMM2 chunk: acc += P[64] . K[512], rescale first ----
        {
            float s0 = sMaxD[gid * 3 + 2];
            float s1 = sMaxD[(gid + 8) * 3 + 2];
            for (unsigned nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= s0; acc[nt][1] *= s0;
                acc[nt][2] *= s1; acc[nt][3] *= s1;
            }
            for (unsigned ks = 0; ks < MLM_KCH; ks += 16) {
                unsigned a0, a1, a2, a3;
                mlm_ldx4(a0, a1, a2, a3,
                         sPt + ar * MLM_PP + ks + ac4);
                for (unsigned nt = 0; nt < 8; ++nt) {
                    unsigned b0, b1;
                    unsigned kr = ks + (lane & 15);
                    unsigned nc = n0 + nt * 8 + (lane >> 4) * 8;
                    mlm_ldx2t(b0, b1, sK + kr * MLM_KP + nc);
                    mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // ---- epilogue: write partials ----
    float* out = partials + (((size_t)row * heads + h0) * splits + part) * 514;
    for (unsigned nt = 0; nt < 8; ++nt) {
        unsigned ncol = n0 + nt * 8 + t4 * 2;
        unsigned m0 = gid, m1 = gid + 8;
        if (m0 < hn) {
            out[m0 * splits * 514 + ncol] = acc[nt][0];
            out[m0 * splits * 514 + ncol + 1] = acc[nt][1];
        }
        if (m1 < hn) {
            out[m1 * splits * 514 + ncol] = acc[nt][2];
            out[m1 * splits * 514 + ncol + 1] = acc[nt][3];
        }
    }
    if (tid < hn) {
        out[tid * splits * 514 + 512] = sMaxD[tid * 3];
        out[tid * splits * 514 + 513] = sMaxD[tid * 3 + 1];
    }
}

// Multi-query-row fused SWA MLA MMA (R=2 query rows per CTA, 32-key sK tile):
// Both sQ[2*16][584] (37,376 B) and sK[32][584] (37,376 B) reside in shared
// memory (total 82,304 B), using cp.async + ldmatrix for Q and K while
// cutting global K reads in half across adjacent query rows and fusing the
// sink + normalization epilogue directly into BF16 `out` (eliminating both the
// FP32 softmax_parts global traffic and the hy4_mla_batch_merge launch).
#define MLM_SWA_R2_KCH 32
#define MLM_SWA_R2_PP  40
#define MLM_SWA_R2_OFF_ROWS 0
#define MLM_SWA_R2_OFF_MAXD (MLM_SWA_R2_OFF_ROWS + 64 * 4)
#define MLM_SWA_R2_OFF_S    (MLM_SWA_R2_OFF_MAXD + 2 * MLM_HEADS * 3 * 4)
#define MLM_SWA_R2_OFF_PT   (MLM_SWA_R2_OFF_S + 2 * MLM_SWA_R2_KCH * MLM_HEADS * 4)
#define MLM_SWA_R2_OFF_Q    (MLM_SWA_R2_OFF_PT + 2 * MLM_HEADS * MLM_SWA_R2_PP * 2)
#define MLM_SWA_R2_OFF_K    (MLM_SWA_R2_OFF_Q + 2 * MLM_HEADS * MLM_KP * 2)
#define MLM_SWA_R2_SMEM_BYTES (MLM_SWA_R2_OFF_K + MLM_SWA_R2_KCH * MLM_KP * 2)

extern "C" __global__ void hy4_mla_swa_r2_smem_mma(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ cache,
    const unsigned* __restrict__ table,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned position,
    unsigned page_size,
    unsigned columns,
    unsigned window,
    unsigned rows,
    unsigned heads) {
    extern __shared__ unsigned char smem[];
    int* srows = (int*)(smem + MLM_SWA_R2_OFF_ROWS);
    float* sMaxD = (float*)(smem + MLM_SWA_R2_OFF_MAXD);
    float* sS = (float*)(smem + MLM_SWA_R2_OFF_S);
    __nv_bfloat16* sPt = (__nv_bfloat16*)(smem + MLM_SWA_R2_OFF_PT);
    __nv_bfloat16* sQ = (__nv_bfloat16*)(smem + MLM_SWA_R2_OFF_Q);
    __nv_bfloat16* sK = (__nv_bfloat16*)(smem + MLM_SWA_R2_OFF_K);

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;
    const unsigned row0 = blockIdx.y * 2;
    if (row0 >= rows) return;
    const unsigned r_valid = min(2u, rows - row0);
    const unsigned h0 = blockIdx.z * MLM_HEADS;
    const unsigned hn = min(MLM_HEADS, heads > h0 ? heads - h0 : 0);
    if (hn == 0) return;

    const unsigned gid = lane >> 2;
    const unsigned t4 = lane & 3;

    const unsigned pos0 = position + row0;
    const unsigned begin0 = (pos0 + 1 > window) ? (pos0 + 1 - window) : 0;
    const unsigned pos_last = position + row0 + r_valid - 1;
    const unsigned span_keys = pos_last - begin0 + 1;
    const unsigned num_chunks = (span_keys + MLM_SWA_R2_KCH - 1) / MLM_SWA_R2_KCH;

    for (unsigned i = tid; i < 2 * MLM_HEADS * (MLM_SCORE_DIMS / 8); i += blockDim.x) {
        unsigned rh = i / (MLM_SCORE_DIMS / 8);
        unsigned r = rh / MLM_HEADS;
        unsigned h = rh % MLM_HEADS;
        unsigned seg = i % (MLM_SCORE_DIMS / 8);
        bool valid = (r < r_valid) && (h < hn);
        const __nv_bfloat16* qsrc =
            q + (((size_t)(row0 + min(r, r_valid - 1)) * heads + h0 + h) * 576) + seg * 8;
        mlm_cp16(sQ + rh * MLM_KP + seg * 8, qsrc, valid);
    }
    if (tid < 2 * MLM_HEADS) {
        sMaxD[tid * 3] = -INFINITY;
        sMaxD[tid * 3 + 1] = 0.f;
        sMaxD[tid * 3 + 2] = 0.f;
    }
    mlm_commit();
    mlm_wait0();
    __syncthreads();

    float acc[2][8][4];
    memset(acc, 0, sizeof(acc));

    const unsigned mt = warp & 1;
    const unsigned ht = (warp >> 1) & 1;
    const unsigned rw = warp >> 2;
    const unsigned n0 = warp * 64;
    const unsigned ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const unsigned ac4 = (lane >> 4) * 8;
    const unsigned br = lane & 7;
    const unsigned bc2 = ((lane >> 3) & 1) * 8;

    for (unsigned chunk = 0; chunk < num_chunks; ++chunk) {
        const unsigned chunk_base = chunk * MLM_SWA_R2_KCH;
        if (tid < MLM_SWA_R2_KCH) {
            unsigned at = chunk_base + tid;
            int phys = -1;
            if (at < span_keys) {
                unsigned logical = begin0 + at;
                unsigned page = logical / page_size;
                unsigned pcol = page % columns;
                phys = (int)(table[pcol] * page_size + logical % page_size);
            }
            srows[tid] = phys;
        }
        __syncthreads();

        for (unsigned i = tid; i < MLM_SWA_R2_KCH * (MLM_SCORE_DIMS / 8); i += blockDim.x) {
            unsigned k = i / (MLM_SCORE_DIMS / 8);
            unsigned seg = i % (MLM_SCORE_DIMS / 8);
            int phys = srows[k];
            mlm_cp16(sK + k * MLM_KP + seg * 8,
                     phys >= 0 ? cache + (size_t)phys * 576 + seg * 8 : cache,
                     phys >= 0);
        }
        mlm_commit();
        mlm_wait0();
        __syncthreads();

        {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            const __nv_bfloat16* sQ_rw = sQ + (rw * MLM_HEADS + ht * 8 + br) * MLM_KP + bc2;
            for (unsigned ks = 0; ks < MLM_SCORE_DIMS; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                mlm_ldx4(a0, a1, a2, a3, sK + (mt * 16 + ar) * MLM_KP + ks + ac4);
                mlm_ldx2(b0, b1, sQ_rw + ks);
                mlm_mma(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            unsigned k_local0 = mt * 16 + gid;
            unsigned k_local1 = mt * 16 + gid + 8;
            unsigned logical0 = begin0 + chunk_base + k_local0;
            unsigned logical1 = begin0 + chunk_base + k_local1;
            unsigned pos_r = position + row0 + rw;
            unsigned begin_r = (pos_r + 1 > window) ? (pos_r + 1 - window) : 0;
            bool v0 = (rw < r_valid) && (srows[k_local0] >= 0) && (logical0 >= begin_r) && (logical0 <= pos_r);
            bool v1 = (rw < r_valid) && (srows[k_local1] >= 0) && (logical1 >= begin_r) && (logical1 <= pos_r);
            unsigned head_base = ht * 8;
            float neg = -INFINITY;
            float* sS_rw = sS + rw * (MLM_SWA_R2_KCH * MLM_HEADS);
            sS_rw[k_local0 * MLM_HEADS + head_base + t4 * 2] =
                (v0 && head_base + t4 * 2 < hn) ? c0 * 0.0625f : neg;
            sS_rw[k_local0 * MLM_HEADS + head_base + t4 * 2 + 1] =
                (v0 && head_base + t4 * 2 + 1 < hn) ? c1 * 0.0625f : neg;
            sS_rw[k_local1 * MLM_HEADS + head_base + t4 * 2] =
                (v1 && head_base + t4 * 2 < hn) ? c2 * 0.0625f : neg;
            sS_rw[k_local1 * MLM_HEADS + head_base + t4 * 2 + 1] =
                (v1 && head_base + t4 * 2 + 1 < hn) ? c3 * 0.0625f : neg;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            unsigned h = warp * 2 + (lane >> 4);
            unsigned kc = lane & 15;
            bool hv = (r < r_valid) && (h < hn);
            const float* sS_r = sS + r * (MLM_SWA_R2_KCH * MLM_HEADS);
            float sc0 = hv ? sS_r[(kc * 2) * MLM_HEADS + h] : -INFINITY;
            float sc1 = hv ? sS_r[(kc * 2 + 1) * MLM_HEADS + h] : -INFINITY;
            float mx = fmaxf(sc0, sc1);
            for (unsigned s = 1; s < 16; s <<= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
            float mold = (chunk == 0 || !hv) ? -INFINITY : sMaxD[(r * MLM_HEADS + h) * 3];
            float mnew = fmaxf(mold, mx);
            float e0 = (sc0 == -INFINITY || mnew == -INFINITY) ? 0.f : __expf(sc0 - mnew);
            float e1 = (sc1 == -INFINITY || mnew == -INFINITY) ? 0.f : __expf(sc1 - mnew);
            float den = e0 + e1;
            for (unsigned s = 1; s < 16; s <<= 1)
                den += __shfl_xor_sync(0xffffffffu, den, s);
            float scale = (mold == -INFINITY || mnew == -INFINITY) ? 0.f : __expf(mold - mnew);
            if (hv) {
                __nv_bfloat16* sPt_r = sPt + (r * MLM_HEADS + h) * MLM_SWA_R2_PP;
                sPt_r[kc * 2]     = __float2bfloat16_rn(e0);
                sPt_r[kc * 2 + 1] = __float2bfloat16_rn(e1);
                if (kc == 0) {
                    sMaxD[(r * MLM_HEADS + h) * 3] = mnew;
                    sMaxD[(r * MLM_HEADS + h) * 3 + 1] =
                        (chunk == 0 ? 0.f : sMaxD[(r * MLM_HEADS + h) * 3 + 1] * scale) + den;
                    sMaxD[(r * MLM_HEADS + h) * 3 + 2] = scale;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            float s0 = sMaxD[(r * MLM_HEADS + gid) * 3 + 2];
            float s1 = sMaxD[(r * MLM_HEADS + gid + 8) * 3 + 2];
            #pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                acc[r][nt][0] *= s0; acc[r][nt][1] *= s0;
                acc[r][nt][2] *= s1; acc[r][nt][3] *= s1;
            }
        }
        #pragma unroll
        for (unsigned ks = 0; ks < MLM_SWA_R2_KCH; ks += 16) {
            unsigned a0_0, a1_0, a2_0, a3_0;
            unsigned a0_1, a1_1, a2_1, a3_1;
            mlm_ldx4(a0_0, a1_0, a2_0, a3_0, sPt + ar * MLM_SWA_R2_PP + ks + ac4);
            mlm_ldx4(a0_1, a1_1, a2_1, a3_1, sPt + (MLM_HEADS + ar) * MLM_SWA_R2_PP + ks + ac4);
            #pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                unsigned b0, b1;
                unsigned kr = ks + (lane & 15);
                unsigned nc = n0 + nt * 8 + (lane >> 4) * 8;
                mlm_ldx2t(b0, b1, sK + kr * MLM_KP + nc);
                mlm_mma(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                        a0_0, a1_0, a2_0, a3_0, b0, b1);
                mlm_mma(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                        a0_1, a1_1, a2_1, a3_1, b0, b1);
            }
        }
        __syncthreads();
    }

    if (tid < 2 * MLM_HEADS) {
        unsigned r = tid / MLM_HEADS;
        unsigned h = tid % MLM_HEADS;
        if (r < r_valid && h < hn) {
            float m = sMaxD[tid * 3];
            float d = sMaxD[tid * 3 + 1];
            float sk = sink[h0 + h];
            float mx = fmaxf(m, sk);
            float scale = (m == -INFINITY) ? 0.f : __expf(m - mx);
            float denom = d * scale + __expf(sk - mx);
            sMaxD[tid * 3 + 2] = (denom > 0.f) ? (scale / denom) : 0.f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        if (r < r_valid) {
            __nv_bfloat16* row_out = out + (((size_t)(row0 + r) * heads + h0) * 512);
            float inv0 = sMaxD[(r * MLM_HEADS + gid) * 3 + 2];
            float inv1 = sMaxD[(r * MLM_HEADS + gid + 8) * 3 + 2];
            #pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                unsigned ncol = n0 + nt * 8 + t4 * 2;
                if (gid < hn) {
                    row_out[gid * 512 + ncol]     = __float2bfloat16_rn(acc[r][nt][0] * inv0);
                    row_out[gid * 512 + ncol + 1] = __float2bfloat16_rn(acc[r][nt][1] * inv0);
                }
                if (gid + 8 < hn) {
                    row_out[(gid + 8) * 512 + ncol]     = __float2bfloat16_rn(acc[r][nt][2] * inv1);
                    row_out[(gid + 8) * 512 + ncol + 1] = __float2bfloat16_rn(acc[r][nt][3] * inv1);
                }
            }
        }
    }
}

// Fused single-launch DSA MLA MMA for count <= 512 (splits <= 4):
// Loops over all (row_count + 63) / 64 chunks of 64 indexed keys in registers,
// fuses the attention sink + normalization epilogue, and writes BF16 `out`
// directly without writing/reading softmax_parts or launching hy4_mla_batch_merge.
#define MLM_DSA_FUSED_OFF_ROWS 0
#define MLM_DSA_FUSED_OFF_MAXD (MLM_DSA_FUSED_OFF_ROWS + 64 * 4)
#define MLM_DSA_FUSED_OFF_S    (MLM_DSA_FUSED_OFF_MAXD + MLM_HEADS * 3 * 4)
#define MLM_DSA_FUSED_OFF_PT   (MLM_DSA_FUSED_OFF_S + MLM_KCH * MLM_HEADS * 4)
#define MLM_DSA_FUSED_OFF_Q    (MLM_DSA_FUSED_OFF_PT + MLM_HEADS * MLM_PP * 2)
#define MLM_DSA_FUSED_OFF_K    (MLM_DSA_FUSED_OFF_Q + MLM_HEADS * MLM_KP * 2)
#define MLM_DSA_FUSED_SMEM_BYTES (MLM_DSA_FUSED_OFF_K + MLM_KCH * MLM_KP * 2)

extern "C" __global__ void hy4_mla_dsa_fused_mma(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ cache,
    const unsigned* __restrict__ table,
    const int* __restrict__ indices,
    const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ out,
    unsigned position,
    unsigned page_size,
    unsigned heads,
    unsigned index_stride) {
    extern __shared__ unsigned char smem[];
    int* srows = (int*)(smem + MLM_DSA_FUSED_OFF_ROWS);
    float* sMaxD = (float*)(smem + MLM_DSA_FUSED_OFF_MAXD);
    float* sS = (float*)(smem + MLM_DSA_FUSED_OFF_S);
    __nv_bfloat16* sPt = (__nv_bfloat16*)(smem + MLM_DSA_FUSED_OFF_PT);
    __nv_bfloat16* sQ = (__nv_bfloat16*)(smem + MLM_DSA_FUSED_OFF_Q);
    __nv_bfloat16* sK = (__nv_bfloat16*)(smem + MLM_DSA_FUSED_OFF_K);

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;
    const unsigned row = blockIdx.y;
    const unsigned h0 = blockIdx.z * MLM_HEADS;
    const unsigned hn = min(MLM_HEADS, heads > h0 ? heads - h0 : 0);
    if (hn == 0) return;

    const unsigned gid = lane >> 2;
    const unsigned t4 = lane & 3;
    const unsigned pos = position + row;
    const unsigned row_count = min(pos / 4, index_stride / 4 - 1) * 4 + pos % 4 + 1;
    const unsigned num_chunks = (row_count + MLM_KCH - 1) / MLM_KCH;
    const int* row_idx = indices + (size_t)row * index_stride;

    const __nv_bfloat16* qbase = q + ((size_t)row * heads + h0) * 576;
    for (unsigned i = tid; i < MLM_HEADS * (MLM_SCORE_DIMS / 8); i += blockDim.x) {
        unsigned h = i / (MLM_SCORE_DIMS / 8);
        unsigned seg = i % (MLM_SCORE_DIMS / 8);
        mlm_cp16(sQ + h * MLM_KP + seg * 8,
                 h < hn ? qbase + h * 576 + seg * 8 : qbase,
                 h < hn);
    }
    if (tid < MLM_HEADS) {
        sMaxD[tid * 3] = -INFINITY;
        sMaxD[tid * 3 + 1] = 0.f;
        sMaxD[tid * 3 + 2] = 0.f;
    }
    mlm_commit();
    mlm_wait0();
    __syncthreads();

    float acc[8][4];
    memset(acc, 0, sizeof(acc));

    const unsigned mt = warp & 3;
    const unsigned ht = warp >> 2;
    const unsigned n0 = warp * 64;
    const unsigned ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const unsigned ac4 = (lane >> 4) * 8;
    const unsigned br = lane & 7;
    const unsigned bc2 = ((lane >> 3) & 1) * 8;

    for (unsigned chunk = 0; chunk < num_chunks; ++chunk) {
        const unsigned chunk_base = chunk * MLM_KCH;
        if (tid < MLM_KCH) {
            unsigned at = chunk_base + tid;
            int logical = at < row_count ? row_idx[at] : -1;
            bool valid = logical >= 0 && (unsigned)logical <= pos;
            int phys = -1;
            if (valid) {
                unsigned page = (unsigned)logical / page_size;
                phys = (int)(table[page] * page_size + (unsigned)logical % page_size);
            }
            srows[tid] = phys;
        }
        __syncthreads();

        for (unsigned i = tid; i < MLM_KCH * (MLM_SCORE_DIMS / 8); i += blockDim.x) {
            unsigned k = i / (MLM_SCORE_DIMS / 8);
            unsigned seg = i % (MLM_SCORE_DIMS / 8);
            int phys = srows[k];
            mlm_cp16(sK + k * MLM_KP + seg * 8,
                     phys >= 0 ? cache + (size_t)phys * 576 + seg * 8 : cache,
                     phys >= 0);
        }
        mlm_commit();
        mlm_wait0();
        __syncthreads();

        {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            for (unsigned ks = 0; ks < MLM_SCORE_DIMS; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                mlm_ldx4(a0, a1, a2, a3, sK + (mt * 16 + ar) * MLM_KP + ks + ac4);
                mlm_ldx2(b0, b1, sQ + (ht * 8 + br) * MLM_KP + ks + bc2);
                mlm_mma(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            unsigned head_base = ht * 8;
            int k0 = srows[mt * 16 + gid], k1 = srows[mt * 16 + gid + 8];
            float neg = -INFINITY;
            sS[(mt * 16 + gid) * MLM_HEADS + head_base + t4 * 2] =
                (k0 >= 0 && head_base + t4 * 2 < hn) ? c0 * 0.0625f : neg;
            sS[(mt * 16 + gid) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k0 >= 0 && head_base + t4 * 2 + 1 < hn) ? c1 * 0.0625f : neg;
            sS[(mt * 16 + gid + 8) * MLM_HEADS + head_base + t4 * 2] =
                (k1 >= 0 && head_base + t4 * 2 < hn) ? c2 * 0.0625f : neg;
            sS[(mt * 16 + gid + 8) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k1 >= 0 && head_base + t4 * 2 + 1 < hn) ? c3 * 0.0625f : neg;
        }
        __syncthreads();

        {
            unsigned h = warp * 2 + (lane >> 4);
            unsigned kc = lane & 15;
            float sc[4];
            float mx = -INFINITY;
            bool hv = h < hn;
            for (unsigned j = 0; j < 4; ++j) {
                sc[j] = hv ? sS[(kc * 4 + j) * MLM_HEADS + h] : -INFINITY;
                mx = fmaxf(mx, sc[j]);
            }
            for (unsigned s = 1; s < 16; s <<= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
            float mold = (chunk == 0 || !hv) ? -INFINITY : sMaxD[h * 3];
            float mnew = fmaxf(mold, mx);
            float den = 0.f;
            for (unsigned j = 0; j < 4; ++j) {
                float e = (sc[j] == -INFINITY || mnew == -INFINITY) ? 0.f : __expf(sc[j] - mnew);
                sc[j] = e;
                den += e;
            }
            for (unsigned s = 1; s < 16; s <<= 1)
                den += __shfl_xor_sync(0xffffffffu, den, s);
            float scale = (mold == -INFINITY || mnew == -INFINITY) ? 0.f : __expf(mold - mnew);
            if (hv) {
                for (unsigned j = 0; j < 4; ++j)
                    sPt[h * MLM_PP + kc * 4 + j] = __float2bfloat16_rn(sc[j]);
                if (kc == 0) {
                    sMaxD[h * 3] = mnew;
                    sMaxD[h * 3 + 1] = (chunk == 0 ? 0.f : sMaxD[h * 3 + 1] * scale) + den;
                    sMaxD[h * 3 + 2] = scale;
                }
            }
        }
        __syncthreads();

        {
            float s0 = sMaxD[gid * 3 + 2];
            float s1 = sMaxD[(gid + 8) * 3 + 2];
            for (unsigned nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= s0; acc[nt][1] *= s0;
                acc[nt][2] *= s1; acc[nt][3] *= s1;
            }
            for (unsigned ks = 0; ks < MLM_KCH; ks += 16) {
                unsigned a0, a1, a2, a3;
                mlm_ldx4(a0, a1, a2, a3, sPt + ar * MLM_PP + ks + ac4);
                for (unsigned nt = 0; nt < 8; ++nt) {
                    unsigned b0, b1;
                    unsigned kr = ks + (lane & 15);
                    unsigned nc = n0 + nt * 8 + (lane >> 4) * 8;
                    mlm_ldx2t(b0, b1, sK + kr * MLM_KP + nc);
                    mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (tid < hn) {
        float m = sMaxD[tid * 3];
        float d = sMaxD[tid * 3 + 1];
        float sk = sink[h0 + tid];
        float mx = fmaxf(m, sk);
        float scale = (m == -INFINITY) ? 0.f : __expf(m - mx);
        float denom = d * scale + __expf(sk - mx);
        sMaxD[tid * 3 + 2] = (denom > 0.f) ? (scale / denom) : 0.f;
    }
    __syncthreads();

    __nv_bfloat16* row_out = out + ((size_t)row * heads + h0) * 512;
    float inv0 = sMaxD[gid * 3 + 2];
    float inv1 = sMaxD[(gid + 8) * 3 + 2];
    for (unsigned nt = 0; nt < 8; ++nt) {
        unsigned ncol = n0 + nt * 8 + t4 * 2;
        if (gid < hn) {
            row_out[gid * 512 + ncol]     = __float2bfloat16_rn(acc[nt][0] * inv0);
            row_out[gid * 512 + ncol + 1] = __float2bfloat16_rn(acc[nt][1] * inv0);
        }
        if (gid + 8 < hn) {
            row_out[(gid + 8) * 512 + ncol]     = __float2bfloat16_rn(acc[nt][2] * inv1);
            row_out[(gid + 8) * 512 + ncol + 1] = __float2bfloat16_rn(acc[nt][3] * inv1);
        }
    }
}
