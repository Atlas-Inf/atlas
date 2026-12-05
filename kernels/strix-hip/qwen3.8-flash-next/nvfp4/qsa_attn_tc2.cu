// SPDX-License-Identifier: AGPL-3.0-only
// QSA prefill attention on gfx1151 WMMA -- BOTH kv heads per CTA. HIP twin of
// kernels/gb10/qwen3.8-flash-next/nvfp4/qsa_attn_tc2.cu: same entry name, same
// arguments, same launch geometry (grid [1, rows], block 128), so the existing
// `qsa_prefill_attn_tc2` launcher and `ATLAS_QSA_ATTN_TC2` gate drive it as-is.
//
// The body is the strix-hip `inferspark_prefill_paged_64` WMMA kernel
// (common/prefill_paged_compute.cuh: wave32 16x16x16 bf16 WMMA for Q.K^T, the
// smem-staged per-row online softmax, FP16 P.V) with only the addressing changed:
//
//   * The M tile is HEADS of one row, not query rows. Rows 0..gqa-1 are kv head
//     0's q-heads and rows 16..16+gqa-1 kv head 1's -- the split the inherited
//     warp mapping already makes at 16 -- because every q-head of a row attends
//     the IDENTICAL selected set (see the gb10 file for why rows are not tiled).
//   * Each BC=16 key tile is GATHERED through the row's selection list: token t
//     of the selected set lives at qsa_key_off(t). The two kv heads differ only
//     by `kvh * head_dim` within each cached token, so the per-token offsets are
//     computed once per tile into shared and both heads' loads reuse them.
//   * K and V are staged per kv head ([2][BC][HDIM_PAD], one buffer, K then V as
//     in the base kernel); the QK warp for half h and the PV warps for half h read
//     buffer h.
//   * Q lives in REGISTERS, not shared: each warp holds the 8 fragments of its
//     16-step K-half (warp (h, khalf) -> kv head h, K-steps khalf*8..+8), loaded
//     once before the tile loop. The two khalf warps' partial S sums meet in
//     smem_S across a barrier (store, sync, add, sync) -- no atomics.
//   * No causal mask: every selected token is at or below the row's position by
//     construction. Only the tile tail (c >= tile_len) is masked.
//
// LDS: K/V 16.5 KB + S 2 KB + P 1.5 KB + misc 0.6 KB = ~21 KB (gfx1151 cap
// 64 KB -> 3 CTAs resident per CU; the BC=32 variant fit only 1).
//
// NOT BIT-IDENTICAL to `qsa_prefill_attn_g` (different summation tree, FP16 P):
// the same numerics class as gb10's tc2, whose gate is ppl + needles.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __bf16 qtc_v16bf __attribute__((ext_vector_type(16)));
typedef float  qtc_v8f   __attribute__((ext_vector_type(8)));

#define QTC_BR 32
#define QTC_BC 16
#define QTC_HDIM 256
#define QTC_HDIM_PAD (QTC_HDIM + 8)          // row stride 132 dwords: 16 B aligned rows, no conflicts
#define QTC_K16 16
#define QTC_QK_K_STEPS (QTC_HDIM / QTC_K16)   // 16
#define QTC_QK_N_TILES (QTC_BC / QTC_K16)     // 2
#define QTC_PV_K_STEPS (QTC_BC / QTC_K16)     // 2
#define QTC_PV_N_TILES ((QTC_HDIM / QTC_K16) / 2)  // 8 d-tiles per warp pair
#define QTC_CPR (QTC_HDIM / 8)               // 16-byte chunks per row (32)

__device__ __forceinline__ unsigned long long qsa_tc2_hip_key_off(
    unsigned int t, unsigned int topk_ratio, unsigned int ratio, bool ratio_p2,
    unsigned int ratio_sh, unsigned int ratio_mask, unsigned int complete,
    unsigned int block_size, bool bs_p2, unsigned int bs_sh, unsigned int bs_mask,
    const int* __restrict__ my_list, const int* __restrict__ block_table,
    unsigned long long page_stride, unsigned int row_elems)
{
    unsigned int tok;
    if (t < topk_ratio) {
        const unsigned int li = ratio_p2 ? (t >> ratio_sh) : (t / ratio);
        const unsigned int lo = ratio_p2 ? (t & ratio_mask) : (t % ratio);
        tok = (unsigned int)my_list[li] * ratio + lo;
    } else {
        tok = complete * ratio + (t - topk_ratio);
    }
    const unsigned int pg = bs_p2 ? (tok >> bs_sh) : (tok / block_size);
    const unsigned int inb = bs_p2 ? (tok & bs_mask) : (tok % block_size);
    return (unsigned long long)(unsigned int)block_table[pg] * page_stride
         + (unsigned long long)inb * row_elems;
}

extern "C" __global__ __launch_bounds__(128) void qsa_prefill_attn_tc2(
    const __nv_bfloat16* __restrict__ Q,          // [rows, nq, hd]
    const __nv_bfloat16* __restrict__ K,          // paged NHD
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,                // [rows, nq, hd]
    const int* __restrict__ block_table,
    const int* __restrict__ lists,                // [rows, topk]
    const unsigned int first_pos,
    const unsigned int topk,
    const unsigned int ratio,
    const unsigned int block_size,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const float inv_sqrt_d)
{
    const unsigned int r = blockIdx.y;
    const unsigned int gqa = num_q_heads / num_kv_heads;
    if (num_kv_heads != 2u || gqa > 16u || head_dim != QTC_HDIM) return;

    const unsigned int pos = first_pos + r;
    const unsigned int complete = (pos + 1) / ratio;
    const unsigned int tail = (pos + 1) - complete * ratio;
    const unsigned int seq_len = topk * ratio + tail;
    const int* my_list = lists + (size_t)r * topk;

    const unsigned int row_elems = num_kv_heads * head_dim;
    const unsigned long long page_stride = (unsigned long long)block_size * row_elems;
    const bool ratio_p2 = ratio != 0u && (ratio & (ratio - 1u)) == 0u;
    const bool bs_p2 = block_size != 0u && (block_size & (block_size - 1u)) == 0u;
    const unsigned int ratio_sh = ratio_p2 ? (unsigned int)(__ffs((int)ratio) - 1) : 0u;
    const unsigned int ratio_mask = ratio_p2 ? (ratio - 1u) : 0u;
    const unsigned int bs_sh = bs_p2 ? (unsigned int)(__ffs((int)block_size) - 1) : 0u;
    const unsigned int bs_mask = bs_p2 ? (block_size - 1u) : 0u;
    const unsigned int topk_ratio = topk * ratio;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid / 32;
    const unsigned int lane_id = tid % 32;
    const unsigned int lane_lo = lane_id & 15;
    const unsigned int lane_hi = lane_id >> 4;
    const unsigned int q_seq_stride = num_q_heads * head_dim;

    // [kv head][token][d]: single-buffered to keep total LDS ~23 KB (< 32 KB
    // -> 2-3 CTAs/CU on gfx1151); one WAR barrier after PV orders K overwrite.
    __shared__ __nv_bfloat16 smem_KV[2][QTC_BC][QTC_HDIM_PAD];
    __shared__ __nv_bfloat16 smem_P[QTC_BR][QTC_BC + 8];  // 16 B aligned rows for bf16 WMMA
    __shared__ float smem_S[2][QTC_BR][QTC_BC];           // [K-half]: partial sums meet in softmax
    __shared__ float smem_ml[QTC_BR][2];
    __shared__ float smem_resc[QTC_BR];
    __shared__ unsigned long long smem_off[2][QTC_BC];    // [tile buf] per-token offset, kv head 0

    const unsigned int pv_warp_m  = (warp_id & 1) * 16;
    const unsigned int pv_n_start = (warp_id >> 1) * QTC_PV_N_TILES;
    const unsigned int pv_kvh = warp_id & 1;

    qtc_v8f acc_o[QTC_PV_N_TILES];
    #pragma unroll
    for (int i = 0; i < QTC_PV_N_TILES; i++) acc_o[i] = qtc_v8f{0,0,0,0,0,0,0,0};

    if (tid < QTC_BR) { smem_ml[tid][0] = -1e30f; smem_ml[tid][1] = 0.0f; }

    // Q in registers: warp (qk_h, qk_khalf) owns kv head qk_h and K-steps
    // qk_khalf*8 .. +8 of the QK dot. M-tile row `lane_lo` of that half is
    // q-head lane_lo of kv head qk_h; heads at/above gqa load zeros (they
    // still take part in the WMMA and their S rows are masked at softmax).
    const unsigned int qk_h = warp_id >> 1;
    const unsigned int qk_khalf = warp_id & 1;
    qtc_v16bf q_frag[QTC_QK_K_STEPS / 2];
    #pragma unroll
    for (unsigned int f = 0; f < QTC_QK_K_STEPS / 2; f++) {
        if (lane_lo < gqa) {
            __builtin_memcpy(&q_frag[f],
                &Q[(size_t)r * q_seq_stride
                   + (size_t)(qk_h * gqa + lane_lo) * head_dim
                   + (qk_khalf * (QTC_QK_K_STEPS / 2) + f) * QTC_K16],
                32);
        } else {
            __builtin_memset(&q_frag[f], 0, 32);
        }
    }

    const unsigned int num_kv_blocks = (seq_len + QTC_BC - 1) / QTC_BC;

    // Per-token key offsets are pipelined one tile ahead: `smem_off[0]` (for
    // tile 0) is filled before the loop; inside each tile the threads idle
    // during softmax (tid in [QTC_BR, QTC_BR + QTC_BC)) fill the NEXT tile's
    // offsets, and the post-V-gather barrier publishes them before the next
    // K gather reads them — no dedicated offset barrier in the loop.
    if (tid < QTC_BC) {
        const unsigned int tile_len0 = min(QTC_BC, seq_len);
        smem_off[0][tid] = (tid < tile_len0)
            ? qsa_tc2_hip_key_off(tid, topk_ratio, ratio, ratio_p2, ratio_sh, ratio_mask,
                                  complete, block_size, bs_p2, bs_sh, bs_mask,
                                  my_list, block_table, page_stride, row_elems)
            : 0ull;
    }
    __syncthreads();   // publishes smem_off[0] (and smem_ml) before tile 0

    for (unsigned int kv_block = 0; kv_block < num_kv_blocks; kv_block++) {
        const unsigned int kv_start = kv_block * QTC_BC;
        const unsigned int tile_len = min(kv_start + QTC_BC, seq_len) - kv_start;
        const unsigned int buf = kv_block & 1u;
        const unsigned long long* tile_off = smem_off[buf];

        // K gather: [kvh][c][col], kv head h at +h*head_dim inside each token.
        for (unsigned int idx = tid; idx < 2u * QTC_BC * QTC_CPR; idx += 128) {
            const unsigned int h = idx / (QTC_BC * QTC_CPR);
            const unsigned int rem = idx % (QTC_BC * QTC_CPR);
            const unsigned int c = rem / QTC_CPR, col = (rem % QTC_CPR) * 8;
            *((uint4*)&smem_KV[h][c][col]) = (c < tile_len)
                ? *((const uint4*)&K[tile_off[c] + (unsigned long long)h * head_dim + col])
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // S = Q K^T: all 4 warps — warp (h, khalf) computes M rows
        // h*16..h*16+15 against the ONE 16-wide key tile of kv head h's K,
        // over its 8 K-step half. The two halves' partials land in disjoint
        // `smem_S` buffers and are summed by softmax — no mid-QK barrier.
        {
            const unsigned int qk_m = qk_h * 16;
            const unsigned int key_row = lane_lo;
            qtc_v8f acc_s = qtc_v8f{0,0,0,0,0,0,0,0};
            #pragma unroll
            for (unsigned int f = 0; f < QTC_QK_K_STEPS / 2; f++) {
                const unsigned int k_off = (qk_khalf * (QTC_QK_K_STEPS / 2) + f) * QTC_K16;
                // 16 contiguous BF16 = two aligned 16 B LDS reads, no casts.
                qtc_v16bf bb;
                __builtin_memcpy(&bb, &smem_KV[qk_h][key_row][k_off], 32);
                acc_s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[f], bb, acc_s);
            }
            #pragma unroll
            for (int e = 0; e < 8; e++)
                smem_S[qk_khalf][qk_m + 2 * e + lane_hi][lane_lo] = acc_s[e];
        }
        __syncthreads();

        // Per-row online softmax (one thread per M row), exactly the base
        // kernel's, except S is the sum of the two K-half buffers (the same
        // FP32 pair the old += accumulated — bit-identical). The scaled row
        // is parked back in `smem_S[0]` for the expf pass.
        if (tid < QTC_BR) {
            const unsigned int rr = tid;
            const bool row_valid = (rr & 15u) < gqa;
            float rmax = -1e30f;
            #pragma unroll
            for (unsigned int c = 0; c < QTC_BC; c++) {
                float s = (smem_S[0][rr][c] + smem_S[1][rr][c]) * inv_sqrt_d;
                if (c >= tile_len || !row_valid) s = -1e30f;
                smem_S[0][rr][c] = s;
                rmax = fmaxf(rmax, s);
            }
            const float m_old = smem_ml[rr][0];
            const float l_old = smem_ml[rr][1];
            const float m_new = fmaxf(m_old, rmax);
            const float resc = __expf(m_old - m_new);
            float sum = 0.0f;
            #pragma unroll
            for (unsigned int c = 0; c < QTC_BC; c++) {
                const float p = __expf(smem_S[0][rr][c] - m_new);
                smem_P[rr][c] = __float2bfloat16(p);
                sum += p;
            }
            smem_ml[rr][0] = m_new;
            smem_ml[rr][1] = l_old * resc + sum;
            smem_resc[rr] = resc;
        }
        // Threads idle during softmax precompute the next tile's key offsets.
        if (tid >= QTC_BR && tid < QTC_BR + QTC_BC && kv_block + 1 < num_kv_blocks) {
            const unsigned int t2 = tid - QTC_BR;
            const unsigned int next_start = kv_start + QTC_BC;
            const unsigned int next_len = min(next_start + QTC_BC, seq_len) - next_start;
            smem_off[1 - buf][t2] = (t2 < next_len)
                ? qsa_tc2_hip_key_off(next_start + t2, topk_ratio, ratio, ratio_p2, ratio_sh,
                                      ratio_mask, complete, block_size, bs_p2, bs_sh, bs_mask,
                                      my_list, block_table, page_stride, row_elems)
                : 0ull;
        }

        // V gather into the same tile's buffer (QK is done: the barrier above
        // covers WAR on this buffer, and publishes smem_off[1 - buf]).
        for (unsigned int idx = tid; idx < 2u * QTC_BC * QTC_CPR; idx += 128) {
            const unsigned int h = idx / (QTC_BC * QTC_CPR);
            const unsigned int rem = idx % (QTC_BC * QTC_CPR);
            const unsigned int c = rem / QTC_CPR, col = (rem % QTC_CPR) * 8;
            *((uint4*)&smem_KV[h][c][col]) = (c < tile_len)
                ? *((const uint4*)&V[tile_off[c] + (unsigned long long)h * head_dim + col])
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        {
            float resc_e[8];
            #pragma unroll
            for (int e = 0; e < 8; e++) resc_e[e] = smem_resc[pv_warp_m + 2 * e + lane_hi];
            #pragma unroll
            for (int nt = 0; nt < QTC_PV_N_TILES; nt++)
                #pragma unroll
                for (int e = 0; e < 8; e++) acc_o[nt][e] *= resc_e[e];
        }
        #pragma unroll
        for (unsigned int ks = 0; ks < QTC_PV_K_STEPS; ks++) {
            const unsigned int k_off = ks * QTC_K16;
            // BF16 P.V straight into the bf16 WMMA: 32 B memcpy for the P row
            // (contiguous), per-element bit loads for the V column — zero
            // bf16 -> float -> fp16 conversion anywhere.
            qtc_v16bf a;
            __builtin_memcpy(&a, &smem_P[pv_warp_m + lane_lo][k_off], 32);
            #pragma unroll
            for (int nt = 0; nt < QTC_PV_N_TILES; nt++) {
                const unsigned int d_col = (pv_n_start + nt) * 16 + lane_lo;
                qtc_v16bf bb;
                unsigned short bb_raw[16];
                #pragma unroll
                for (int k = 0; k < 16; k++)
                    bb_raw[k] = *(const unsigned short*)&smem_KV[pv_kvh][k_off + k][d_col];
                __builtin_memcpy(&bb, bb_raw, 32);
                acc_o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bb, acc_o[nt]);
            }
        }
        __syncthreads();   // WAR barrier before next tile's K gather overwrites smem_KV
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < QTC_PV_N_TILES; nt++) {
        const unsigned int col = (pv_n_start + nt) * 16 + lane_lo;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const unsigned int row = pv_warp_m + 2 * e + lane_hi;
            const unsigned int i = row & 15u, h = row >> 4;
            if (i < gqa) {
                const float l = smem_ml[row][1];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                O[(size_t)r * q_seq_stride + (size_t)(h * gqa + i) * head_dim + col] =
                    __float2bfloat16(acc_o[nt][e] * inv_l);
            }
        }
    }
}
