// SPDX-License-Identifier: AGPL-3.0-only
//
// Packed 4-query x 8-GQA-head (32 live rows) BF16 WMMA QSA prefill attention
// for gfx1151 (RDNA 3.5) — Qwen4-35B-A3B geometry (nq=16, nkv=2, gqa=8, hd=256,
// ratio=4, topk<=512).
//
// v2 optimizations:
//   * Double-buffered tile metadata (`smem_off/tok/mem[2]`): next tile's
//     addresses are decoded concurrently with online softmax.
//   * Transposed `v_lds[256][24]` (aliased with `k_lds` in a 12 KB union so
//     total LDS stays 30.3 KB < 32 KB -> 2 CTAs/CU): warps 1..7 gather &
//     transpose V concurrently with warp 0's softmax, and P.V reads 16
//     contiguous BF16s in one 32-byte vector load instead of 16 scalar u16s.
//   * Cuts barriers per 16-key tile from 5 -> 4 with zero idle-warp offset stalls.
//
// Grid:  (ceil(rows / 4), nkv, 1)
// Block: (256, 1, 1)

#include <cuda_bf16.h>

typedef __bf16 qg8_v16bf __attribute__((ext_vector_type(16)));
typedef float  qg8_v8f   __attribute__((ext_vector_type(8)));

#define QG8_QROWS 4u
#define QG8_GQA   8u
#define QG8_BR    32u
#define QG8_BC    16u
#define QG8_HDIM  256u
#define QG8_HDIM_PAD (QG8_HDIM + 8u)
#define QG8_V_STRIDE 24u                // 48 B = 16 B aligned for 32 B memcpy
#define QG8_CPR   (QG8_HDIM / 8u)       // 32 uint4 chunks per 256-bf16 row
#define QG8_MASK_WORDS_MAX 384u         // up to 12,288 blocks = 49,152 tokens
#define QG8_ULIST_CAP 2056u             // 4 * 512 + 4 tail blocks + pad

extern "C" __global__ void __launch_bounds__(256, 2) qsa_prefill_attn_gqa8(
    const __nv_bfloat16* __restrict__ Q,          // [rows, nq, 256]
    const __nv_bfloat16* __restrict__ K,          // paged NHD
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,                // [rows, nq, 256]
    const int* __restrict__ block_table,
    const int* __restrict__ lists,                // [rows, topk]
    const unsigned int first_pos,
    const unsigned int topk,
    const unsigned int ratio,
    const unsigned int block_size,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const float inv_sqrt_d,
    const unsigned int total_rows
) {
    if (head_dim != QG8_HDIM || ratio != 4u || num_kv_heads == 0u ||
        num_q_heads != num_kv_heads * QG8_GQA) {
        return;
    }

    const unsigned int q0  = blockIdx.x * QG8_QROWS;
    const unsigned int kvh = blockIdx.y;
    if (q0 >= total_rows) return;
    const unsigned int live_q = min(QG8_QROWS, total_rows - q0);

    const unsigned int tid = threadIdx.x;
    const unsigned int wave_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int lane_lo = lane_id & 15u;
    const unsigned int lane_hi = lane_id >> 4;

    const unsigned int max_pos = first_pos + q0 + live_q - 1u;
    const unsigned int n_blocks_tot = (max_pos + 4u) >> 2;
    const unsigned int n_words = (n_blocks_tot + 31u) >> 5;
    if (n_words > QG8_MASK_WORDS_MAX) return;

    // Total LDS: 12,288 + 8,224 + 8,192 + 1,536 + 768 = 31,008 B (< 32 KB -> 2 CTAs/CU).
    __shared__ union {
        __nv_bfloat16 k[QG8_BC][QG8_HDIM_PAD];            // 8,448 B
        __nv_bfloat16 v[QG8_HDIM][QG8_V_STRIDE];          // 12,288 B (transposed [d][c])
        unsigned int  mask[QG8_QROWS][QG8_MASK_WORDS_MAX];// 6,144 B
    } s_buf;
    __shared__ unsigned int u_list[QG8_ULIST_CAP];        // 8,224 B (blk | mem4<<24)
    __shared__ float smem_S[4][QG8_BR][QG8_BC];           // 8,192 B (4 K-quarters)
    __shared__ __nv_bfloat16 smem_P[QG8_BR][QG8_BC + 8];  // 1,536 B
    __shared__ float smem_ml[QG8_BR][2];
    __shared__ float smem_resc[QG8_BR];
    __shared__ unsigned long long smem_off[2][QG8_BC];
    __shared__ unsigned int smem_tok[2][QG8_BC];
    __shared__ unsigned int smem_mem[2][4];
    __shared__ unsigned int smem_wave[8];
    __shared__ unsigned int smem_nblk;

    // ── Step 1: Build compact 4-query union block list in LDS ──
    for (unsigned int i = tid; i < QG8_QROWS * n_words; i += 256u) {
        const unsigned int qr = i / n_words;
        const unsigned int w  = i - qr * n_words;
        s_buf.mask[qr][w] = 0u;
    }
    __syncthreads();

    const unsigned int total_list_entries = live_q * topk;
    for (unsigned int i = tid; i < total_list_entries; i += 256u) {
        const unsigned int qr = i / topk;
        const unsigned int li = i - qr * topk;
        const unsigned int blk = (unsigned int)lists[(size_t)(q0 + qr) * topk + li];
        if (blk < n_blocks_tot) {
            atomicOr(&s_buf.mask[qr][blk >> 5], 1u << (blk & 31u));
        }
    }
    if (tid < live_q) {
        const unsigned int pos_q = first_pos + q0 + tid;
        const unsigned int comp_q = (pos_q + 1u) >> 2;
        const unsigned int tail_q = (pos_q + 1u) & 3u;
        if (tail_q > 0u && comp_q < n_blocks_tot) {
            atomicOr(&s_buf.mask[tid][comp_q >> 5], 1u << (comp_q & 31u));
        }
    }
    __syncthreads();

    const unsigned int wpt = (n_words + 255u) >> 8;
    unsigned int lw[2] = {0u, 0u};
    unsigned int rw[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    unsigned int my_cnt = 0u;
    #pragma unroll
    for (unsigned int j = 0u; j < 2u; ++j) {
        const unsigned int w = tid * wpt + j;
        if (j < wpt && w < n_words) {
            const unsigned int m0 = s_buf.mask[0][w];
            const unsigned int m1 = s_buf.mask[1][w];
            const unsigned int m2 = s_buf.mask[2][w];
            const unsigned int m3 = s_buf.mask[3][w];
            rw[j][0] = m0; rw[j][1] = m1; rw[j][2] = m2; rw[j][3] = m3;
            const unsigned int u = m0 | m1 | m2 | m3;
            lw[j] = u;
            my_cnt += __popc(u);
        }
    }
    unsigned int scan = my_cnt;
    #pragma unroll
    for (unsigned int off = 1u; off < 32u; off <<= 1) {
        const unsigned int prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane_id >= off) scan += prev;
    }
    if (lane_id == 31u) smem_wave[wave_id] = scan;
    __syncthreads();
    unsigned int prefix = scan - my_cnt;
    unsigned int total_u = 0u;
    #pragma unroll
    for (unsigned int w = 0u; w < 8u; ++w) {
        if (w < wave_id) prefix += smem_wave[w];
        total_u += smem_wave[w];
    }
    if (tid == 0u) smem_nblk = min(total_u, QG8_ULIST_CAP);

    unsigned int out_idx = prefix;
    #pragma unroll
    for (unsigned int j = 0u; j < 2u; ++j) {
        const unsigned int w = tid * wpt + j;
        unsigned int bits = lw[j];
        while (bits != 0u) {
            const unsigned int bit = (unsigned int)__ffs((int)bits) - 1u;
            const unsigned int mem4 =
                ((rw[j][0] >> bit) & 1u) |
                (((rw[j][1] >> bit) & 1u) << 1) |
                (((rw[j][2] >> bit) & 1u) << 2) |
                (((rw[j][3] >> bit) & 1u) << 3);
            if (out_idx < QG8_ULIST_CAP) {
                u_list[out_idx] = (w * 32u + bit) | (mem4 << 24);
            }
            ++out_idx;
            bits &= bits - 1u;
        }
    }

    if (tid < QG8_BR) {
        smem_ml[tid][0] = -1e30f;
        smem_ml[tid][1] = 0.0f;
    }

    // ── Step 2: Preload Q fragments in registers across all 8 warps ──
    const unsigned int qk_rb = wave_id >> 2;
    const unsigned int qk_kq = wave_id & 3u;
    const unsigned int q_seq_stride = num_q_heads * QG8_HDIM;
    qg8_v16bf q_frag[4];
    {
        const unsigned int rr = qk_rb * 16u + lane_lo;
        const unsigned int qr = rr >> 3;
        const unsigned int qh_g = kvh * QG8_GQA + (rr & 7u);
        if (qr < live_q) {
            const __nv_bfloat16* q_row =
                Q + (size_t)(q0 + qr) * q_seq_stride + (size_t)qh_g * QG8_HDIM + qk_kq * 64u;
            #pragma unroll
            for (unsigned int f = 0u; f < 4u; ++f) {
                __builtin_memcpy(&q_frag[f], q_row + f * 16u, 32);
            }
        } else {
            #pragma unroll
            for (unsigned int f = 0u; f < 4u; ++f) {
                __builtin_memset(&q_frag[f], 0, 32);
            }
        }
    }

    const unsigned int pv_warp_m = qk_rb * 16u;
    const unsigned int pv_n_start = qk_kq * 4u;
    qg8_v8f acc_o[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc_o[nt] = qg8_v8f{0,0,0,0,0,0,0,0};

    __syncthreads(); // publishes u_list, smem_nblk, smem_ml

    const unsigned int n_union = smem_nblk;
    const unsigned int num_tiles = (n_union + 3u) >> 2;
    const unsigned int row_elems = num_kv_heads * QG8_HDIM;
    const unsigned long long page_stride = (unsigned long long)block_size * row_elems;
    const unsigned long long kvh_off = (unsigned long long)kvh * QG8_HDIM;
    const bool bs_p2 = block_size != 0u && (block_size & (block_size - 1u)) == 0u;
    const unsigned int bs_sh = bs_p2 ? (unsigned int)(__ffs((int)block_size) - 1) : 0u;
    const unsigned int bs_mask = bs_p2 ? (block_size - 1u) : 0u;

    auto decode_tile_meta = [&](unsigned int t_idx, unsigned int slot, unsigned int lane16) {
        const unsigned int b0 = t_idx * 4u;
        const unsigned int tile_blks = min(4u, n_union - b0);
        const unsigned int bi = lane16 >> 2;
        const unsigned int lo = lane16 & 3u;
        if (bi < tile_blks) {
            const unsigned int entry = u_list[b0 + bi];
            const unsigned int blk = entry & 0x00FFFFFFu;
            const unsigned int tok = (blk << 2) | lo;
            if (lo == 0u) smem_mem[slot][bi] = entry >> 24;
            smem_tok[slot][lane16] = tok;
            if (tok <= max_pos) {
                const unsigned int pg = bs_p2 ? (tok >> bs_sh) : (tok / block_size);
                const unsigned int inb = bs_p2 ? (tok & bs_mask) : (tok % block_size);
                smem_off[slot][lane16] =
                    (unsigned long long)(unsigned int)block_table[pg] * page_stride
                    + (unsigned long long)inb * row_elems + kvh_off;
            } else {
                smem_off[slot][lane16] = 0ull;
            }
        } else {
            if (lo == 0u) smem_mem[slot][bi] = 0u;
            smem_tok[slot][lane16] = max_pos + 1u;
            smem_off[slot][lane16] = 0ull;
        }
    };

    if (num_tiles > 0u && tid < QG8_BC) {
        decode_tile_meta(0u, 0u, tid);
    }
    __syncthreads();

    // ── Step 3: Pipelined union-tile WMMA loop (4 barriers/tile) ──
    for (unsigned int tile = 0u; tile < num_tiles; ++tile) {
        const unsigned int cur = tile & 1u;
        const unsigned int tile_blks = min(4u, n_union - tile * 4u);
        const unsigned int tile_len = tile_blks * 4u;

        // K gather: 16 rows x 32 uint4 chunks = 512 chunks -> 2 loads/thread.
        for (unsigned int idx = tid; idx < QG8_BC * QG8_CPR; idx += 256u) {
            const unsigned int c = idx / QG8_CPR;
            const unsigned int col = (idx - c * QG8_CPR) * 8u;
            const bool valid_k = (c < tile_len) && (smem_tok[cur][c] <= max_pos);
            *((uint4*)&s_buf.k[c][col]) = valid_k
                ? *((const uint4*)&K[smem_off[cur][c] + col])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Q.K^T across all 8 warps (2 row-blocks x 4 K-quarters).
        {
            const unsigned int qk_m = qk_rb * 16u;
            const unsigned int k_base = qk_kq * 64u;
            qg8_v8f acc_s = qg8_v8f{0,0,0,0,0,0,0,0};
            #pragma unroll
            for (unsigned int f = 0u; f < 4u; ++f) {
                qg8_v16bf bb;
                __builtin_memcpy(&bb, &s_buf.k[lane_lo][k_base + f * 16u], 32);
                acc_s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[f], bb, acc_s);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                smem_S[qk_kq][qk_m + 2 * e + lane_hi][lane_lo] = acc_s[e];
            }
        }
        __syncthreads();

        // Overlap: Warp 0 runs online softmax, threads 32..47 decode next-tile
        // metadata, and Warps 1..7 gather + transpose V into s_buf.v[d][c].
        if (tid < QG8_BR) {
            const unsigned int rr = tid;
            const unsigned int qr = rr >> 3;
            const bool q_valid = qr < live_q;
            const unsigned int pos_q = first_pos + q0 + qr;
            float rmax = -1e30f;
            float s_loc[QG8_BC];
            #pragma unroll
            for (unsigned int c = 0u; c < QG8_BC; ++c) {
                const bool k_ok = q_valid && (c < tile_len) &&
                                  (((smem_mem[cur][c >> 2] >> qr) & 1u) != 0u) &&
                                  (smem_tok[cur][c] <= pos_q);
                float s = -1e30f;
                if (k_ok) {
                    s = ((smem_S[0][rr][c] + smem_S[1][rr][c]) +
                         (smem_S[2][rr][c] + smem_S[3][rr][c])) * inv_sqrt_d;
                }
                s_loc[c] = s;
                rmax = fmaxf(rmax, s);
            }
            const float m_old = smem_ml[rr][0];
            const float l_old = smem_ml[rr][1];
            const float m_new = fmaxf(m_old, rmax);
            const float resc  = __expf(m_old - m_new);
            float sum = 0.0f;
            #pragma unroll
            for (unsigned int c = 0u; c < QG8_BC; ++c) {
                const float p = (s_loc[c] > -1e29f) ? __expf(s_loc[c] - m_new) : 0.0f;
                smem_P[rr][c] = __float2bfloat16(p);
                sum += p;
            }
            smem_ml[rr][0] = m_new;
            smem_ml[rr][1] = l_old * resc + sum;
            smem_resc[rr]  = resc;
        } else {
            if (tid < 48u && tile + 1u < num_tiles) {
                decode_tile_meta(tile + 1u, 1u - cur, tid - 32u);
            }
            // Token-fastest indexing (c = idx & 15) keeps 16 consecutive lanes
            // on 16 consecutive c columns -> bank-conflict-free transposed store.
            const unsigned int vid = tid - 32u;
            for (unsigned int idx = vid; idx < QG8_BC * QG8_CPR; idx += 224u) {
                const unsigned int c = idx & 15u;
                const unsigned int col = (idx >> 4) * 8u;
                const bool valid_v = (c < tile_len) && (smem_tok[cur][c] <= max_pos);
                const uint4 raw = valid_v
                    ? *((const uint4*)&V[smem_off[cur][c] + col])
                    : make_uint4(0u, 0u, 0u, 0u);
                __nv_bfloat16 vals[8];
                __builtin_memcpy(vals, &raw, 16);
                #pragma unroll
                for (unsigned int j = 0u; j < 8u; ++j) {
                    s_buf.v[col + j][c] = vals[j];
                }
            }
        }
        __syncthreads();

        // Rescale O + P.V across all 8 warps using contiguous 32-byte V loads.
        {
            float resc_e[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) resc_e[e] = smem_resc[pv_warp_m + 2 * e + lane_hi];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc_o[nt][e] *= resc_e[e];
            }
        }
        {
            qg8_v16bf a;
            __builtin_memcpy(&a, &smem_P[pv_warp_m + lane_lo][0], 32);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const unsigned int d_col = (pv_n_start + (unsigned int)nt) * 16u + lane_lo;
                qg8_v16bf bb;
                __builtin_memcpy(&bb, &s_buf.v[d_col][0], 32);
                acc_o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bb, acc_o[nt]);
            }
        }
        __syncthreads();
    }

    // ── Step 4: Write normalized outputs ──
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const unsigned int col = (pv_n_start + (unsigned int)nt) * 16u + lane_lo;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned int rr = pv_warp_m + 2 * e + lane_hi;
            const unsigned int qr = rr >> 3;
            if (qr < live_q) {
                const unsigned int qh_g = kvh * QG8_GQA + (rr & 7u);
                const float l = smem_ml[rr][1];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                O[(size_t)(q0 + qr) * q_seq_stride + (size_t)qh_g * QG8_HDIM + col] =
                    __float2bfloat16(acc_o[nt][e] * inv_l);
            }
        }
    }
}
