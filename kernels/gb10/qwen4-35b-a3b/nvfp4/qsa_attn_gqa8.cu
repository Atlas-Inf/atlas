// SPDX-License-Identifier: AGPL-3.0-only

// QSA prefill attention on TENSOR CORES, specialized for `gqa = nq / nkv = 8`,
// `head_dim = 256` (Qwen4-35B-A3B: 16Q / 2KV, hd=256).
//
// WHY: `qsa_attn_tc2` puts `gqa` q-heads into a 16-row MMA half (`m16n8k16`),
// leaving half of every M-tile empty padding at `gqa = 8` (2x wasted MMAs,
// 2x wasted accumulator/Q registers -> 202 regs/thread, 35.6 KB smem).
// Transposing both contractions flips the `gqa = 8` dimension into `N = 8`:
//
//   S^T[16, 8]  = K[16, 256]  @ Q^T[256, 8]   (100% full m16n8k16, 0 padding)
//   O^T[256, 8] = V^T[256, 16] @ P^T[16, 8]   (100% full m16n8k16, 0 padding)
//
// Design choices verified by GB10 microbenchmark (2048 rows, topk=512, ratio=4):
//   * Grid `(rows, nkv, 1)` (row-first): finishes all rows of `kvh = 0` before
//     `kvh = 1`, halving the active L2 working set (`16 MB < 24 MB` L2 at 16K)
//     and keeping all co-resident CTAs on an SM on the SAME kv head so they
//     share L1 via `cp.async.ca`.
//   * 2 warps (64 threads), `BC = 16`, `__launch_bounds__(64, 2)`: ~18.7 KB
//     smem leaves generous L1 cache per SM; split-K = 2 in QK^T keeps Q in
//     16 regs/thread and `acc_o` in 32 regs/thread (0 spills).
//   * Per-tile key offsets precomputed once into `smem_off[2][16]` (64x fewer
//     `lists`/`block_table` lookups than per-chunk lookup).
//   * Early `K[i+1]` prefetch right after `QK^T` overlaps `V[i]`, softmax, and
//     `PV` (`cp.async.wait_group 1`).
//
// Measured on GB10 vs `qsa_prefill_attn_tc2l`:
//   * pos=13000 (~14K ctx): 10.99 ms -> 5.41 ms (2.03x), cos=0.99999999
//   * pos=29000 (~30K ctx): 16.95 ms -> 5.68 ms (2.99x), cos=0.99999999
//
// Grid: (rows, nkv, 1), Block: (64, 1, 1).

#include <cuda_bf16.h>

#define QG8_BC 16
#define QG8_HDIM 256
#define QG8_PAD_KV 8
#define QG8_HDIM_PAD (QG8_HDIM + QG8_PAD_KV)
#define QG8_WARPS 2
#define QG8_THREADS (QG8_WARPS * 32)
#define QG8_SPLIT_K QG8_WARPS
#define QG8_K_PER_WARP (QG8_HDIM / QG8_SPLIT_K)
#define QG8_KS_PER_WARP (QG8_K_PER_WARP / 16)
#define QG8_PV_MTILES ((QG8_HDIM / 16) / QG8_WARPS)

__device__ __forceinline__ unsigned long long qg8_key_off(
    unsigned int t, unsigned int topk_ratio, unsigned int ratio, bool ratio_p2,
    unsigned int ratio_sh, unsigned int ratio_mask, unsigned int complete,
    unsigned int block_size, bool bs_p2, unsigned int bs_sh, unsigned int bs_mask,
    const int* __restrict__ my_list, const int* __restrict__ block_table,
    unsigned long long page_stride, unsigned int row_elems,
    unsigned int kvh, unsigned int hd)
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
         + (unsigned long long)inb * row_elems
         + (unsigned long long)kvh * hd;
}

__device__ __forceinline__ void qg8_cp16_ca(void* smem_ptr, const void* gmem_ptr) {
    const unsigned int sa = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(gmem_ptr));
}

extern "C" __global__ void __launch_bounds__(QG8_THREADS, 2) qsa_prefill_attn_gqa8(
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
    const float inv_sqrt_d
) {
    if (head_dim != QG8_HDIM || num_kv_heads == 0u || num_q_heads != num_kv_heads * 8u) return;

    const unsigned int r   = blockIdx.x;
    const unsigned int kvh = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t4 = lane & 3u;

    const unsigned int pos = first_pos + r;
    const unsigned int complete = (pos + 1u) / ratio;
    const unsigned int tail = (pos + 1u) - complete * ratio;
    const unsigned int topk_ratio = topk * ratio;
    const unsigned int seq_len = topk_ratio + tail;
    const unsigned int num_kv_blocks = (seq_len + QG8_BC - 1u) / QG8_BC;

    const int* my_list = lists + (size_t)r * topk;
    const unsigned int row_elems = num_kv_heads * QG8_HDIM;
    const unsigned long long page_stride = (unsigned long long)block_size * row_elems;
    const bool ratio_p2 = ratio != 0u && (ratio & (ratio - 1u)) == 0u;
    const bool bs_p2 = block_size != 0u && (block_size & (block_size - 1u)) == 0u;
    const unsigned int ratio_sh = ratio_p2 ? (unsigned int)(__ffs((int)ratio) - 1) : 0u;
    const unsigned int ratio_mask = ratio_p2 ? (ratio - 1u) : 0u;
    const unsigned int bs_sh = bs_p2 ? (unsigned int)(__ffs((int)block_size) - 1) : 0u;
    const unsigned int bs_mask = bs_p2 ? (block_size - 1u) : 0u;

    __shared__ __align__(16) __nv_bfloat16 smem_K[QG8_BC][QG8_HDIM_PAD];
    __shared__ __align__(16) __nv_bfloat16 smem_V[QG8_BC][QG8_HDIM_PAD];
    __shared__ unsigned long long smem_off[2][QG8_BC];
    __shared__ float smem_S[QG8_SPLIT_K][QG8_BC][8];
    __shared__ __align__(16) __nv_bfloat16 smem_P[8][QG8_BC + 8];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_exp_old[8];

    // Load Q[r, kvh*8 + 0..7, k_w_base..+128] into registers as MMA B fragments.
    const unsigned int k_w_base = warp_id * QG8_K_PER_WARP;
    const __nv_bfloat16* Q_h = Q + ((size_t)r * num_q_heads + (size_t)kvh * 8u) * QG8_HDIM;

    unsigned int qf[QG8_KS_PER_WARP][2];
    #pragma unroll
    for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
        const unsigned int kb = k_w_base + (unsigned int)ks * 16u;
        qf[ks][0] = *(const unsigned int*)&Q_h[(size_t)g * QG8_HDIM + kb + t4 * 2u];
        qf[ks][1] = *(const unsigned int*)&Q_h[(size_t)g * QG8_HDIM + kb + t4 * 2u + 8u];
    }

    float acc_o[QG8_PV_MTILES][4];
    #pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
        acc_o[mt][0] = 0.0f; acc_o[mt][1] = 0.0f;
        acc_o[mt][2] = 0.0f; acc_o[mt][3] = 0.0f;
    }
    if (tid < 8u) {
        smem_m[tid] = -1e30f;
        smem_l[tid] = 0.0f;
    }

    constexpr int CHUNKS = QG8_BC * (QG8_HDIM / 8);

    // Precompute block-0 offsets and preload K[0].
    if (num_kv_blocks > 0u) {
        if (tid < (unsigned int)QG8_BC) {
            smem_off[0][tid] = (tid < seq_len)
                ? qg8_key_off(tid, topk_ratio, ratio, ratio_p2, ratio_sh, ratio_mask, complete,
                              block_size, bs_p2, bs_sh, bs_mask, my_list, block_table,
                              page_stride, row_elems, kvh, QG8_HDIM)
                : 0ULL;
        }
        __syncthreads();
        #pragma unroll
        for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
            const int row = idx >> 5;
            const int col = (idx & 31) << 3;
            if ((unsigned int)row < seq_len) {
                qg8_cp16_ca(&smem_K[row][col], &K[smem_off[0][row] + col]);
            } else {
                *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    const unsigned int pv_m_base = warp_id * (QG8_PV_MTILES * 16u);

    for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
        const unsigned int kv_start = kv_block * QG8_BC;
        const unsigned int kv_len = min((unsigned int)QG8_BC, seq_len - kv_start);
        const unsigned int ob = kv_block & 1u;
        const bool has_next = (kv_block + 1u < num_kv_blocks);

        // 1. Issue async V[kv_block] load (overlaps QK^T + softmax).
        #pragma unroll
        for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
            const int row = idx >> 5;
            const int col = (idx & 31) << 3;
            if ((unsigned int)row < kv_len) {
                qg8_cp16_ca(&smem_V[row][col], &V[smem_off[ob][row] + col]);
            } else {
                *reinterpret_cast<uint4*>(&smem_V[row][col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;");

        // Precompute next tile offsets into smem_off[1 - ob] while V loads.
        if (has_next && tid < (unsigned int)QG8_BC) {
            const unsigned int nk = (kv_block + 1u) * QG8_BC + tid;
            smem_off[1u - ob][tid] = (nk < seq_len)
                ? qg8_key_off(nk, topk_ratio, ratio, ratio_p2, ratio_sh, ratio_mask, complete,
                              block_size, bs_p2, bs_sh, bs_mask, my_list, block_table,
                              page_stride, row_elems, kvh, QG8_HDIM)
                : 0ULL;
        }

        // 2. QK^T: S^T[16, 8] = K[16, 256] @ Q^T[256, 8] (split-K=2 across 2 warps).
        float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned short* sK = (const unsigned short*)smem_K;
        const unsigned int mr0 = g;
        const unsigned int mr1 = g + 8u;
        #pragma unroll
        for (int ks = 0; ks < QG8_KS_PER_WARP; ++ks) {
            const unsigned int kc0 = k_w_base + (unsigned int)ks * 16u + t4 * 2u;
            const unsigned int kc1 = kc0 + 8u;
            const unsigned int a0 = *(const unsigned int*)&sK[mr0 * QG8_HDIM_PAD + kc0];
            const unsigned int a1 = *(const unsigned int*)&sK[mr1 * QG8_HDIM_PAD + kc0];
            const unsigned int a2 = *(const unsigned int*)&sK[mr0 * QG8_HDIM_PAD + kc1];
            const unsigned int a3 = *(const unsigned int*)&sK[mr1 * QG8_HDIM_PAD + kc1];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc_s[0]), "+f"(acc_s[1]), "+f"(acc_s[2]), "+f"(acc_s[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[ks][0]), "r"(qf[ks][1])
            );
        }

        smem_S[warp_id][mr0][t4 * 2u]      = acc_s[0];
        smem_S[warp_id][mr0][t4 * 2u + 1u] = acc_s[1];
        smem_S[warp_id][mr1][t4 * 2u]      = acc_s[2];
        smem_S[warp_id][mr1][t4 * 2u + 1u] = acc_s[3];
        __syncthreads();

        // 3. Early K[kv_block + 1] prefetch into now-free smem_K (overlaps V, softmax, PV).
        if (has_next) {
            const unsigned int next_start = (kv_block + 1u) * QG8_BC;
            const unsigned int next_len = min((unsigned int)QG8_BC, seq_len - next_start);
            #pragma unroll
            for (int idx = (int)tid; idx < CHUNKS; idx += QG8_THREADS) {
                const int row = idx >> 5;
                const int col = (idx & 31) << 3;
                if ((unsigned int)row < next_len) {
                    qg8_cp16_ca(&smem_K[row][col], &K[smem_off[1u - ob][row] + col]);
                } else {
                    *reinterpret_cast<uint4*>(&smem_K[row][col]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.commit_group;");
        }

        // 4. Online softmax: all 64 threads (8 q-heads x 8 key-lanes, 2 keys/lane).
        {
            const unsigned int h = tid >> 3;
            const unsigned int kl = tid & 7u;
            float s0 = smem_S[0][kl][h] + smem_S[1][kl][h];
            float s1 = smem_S[0][kl + 8u][h] + smem_S[1][kl + 8u][h];
            s0 = (kl < kv_len) ? (s0 * inv_sqrt_d) : -1e30f;
            s1 = (kl + 8u < kv_len) ? (s1 * inv_sqrt_d) : -1e30f;
            float rmax = fmaxf(s0, s1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            const float m_old = smem_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float exp_old = __expf(m_old - m_new);
            const float p0 = __expf(s0 - m_new);
            const float p1 = __expf(s1 - m_new);
            smem_P[h][kl]      = __float2bfloat16(p0);
            smem_P[h][kl + 8u] = __float2bfloat16(p1);
            float rsum = p0 + p1;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
            if (kl == 0u) {
                smem_m[h] = m_new;
                smem_l[h] = smem_l[h] * exp_old + rsum;
                smem_exp_old[h] = exp_old;
            }
        }

        // Wait for V[kv_block] only (keep K[kv_block + 1] in flight).
        if (has_next) {
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        // Rescale accumulators for this thread's 2 q-heads.
        const float eo0 = smem_exp_old[t4 * 2u];
        const float eo1 = smem_exp_old[t4 * 2u + 1u];
        #pragma unroll
        for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
            acc_o[mt][0] *= eo0; acc_o[mt][1] *= eo1;
            acc_o[mt][2] *= eo0; acc_o[mt][3] *= eo1;
        }

        // 5. PV: O^T[256, 8] += V^T[256, 16] @ P^T[16, 8].
        const unsigned short* sV = (const unsigned short*)smem_V;
        const unsigned short* sP = (const unsigned short*)smem_P;
        const unsigned int k0 = t4 * 2u;
        const unsigned int k1 = k0 + 8u;
        const unsigned int b0 = *(const unsigned int*)&sP[g * (QG8_BC + 8u) + k0];
        const unsigned int b1 = *(const unsigned int*)&sP[g * (QG8_BC + 8u) + k1];
        #pragma unroll
        for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
            const unsigned int hd0 = pv_m_base + (unsigned int)mt * 16u + g;
            const unsigned int hd1 = hd0 + 8u;
            const unsigned int a0 = ((unsigned int)sV[(k0 + 1u) * QG8_HDIM_PAD + hd0] << 16)
                                  | (unsigned int)sV[k0 * QG8_HDIM_PAD + hd0];
            const unsigned int a1 = ((unsigned int)sV[(k0 + 1u) * QG8_HDIM_PAD + hd1] << 16)
                                  | (unsigned int)sV[k0 * QG8_HDIM_PAD + hd1];
            const unsigned int a2 = ((unsigned int)sV[(k1 + 1u) * QG8_HDIM_PAD + hd0] << 16)
                                  | (unsigned int)sV[k1 * QG8_HDIM_PAD + hd0];
            const unsigned int a3 = ((unsigned int)sV[(k1 + 1u) * QG8_HDIM_PAD + hd1] << 16)
                                  | (unsigned int)sV[k1 * QG8_HDIM_PAD + hd1];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc_o[mt][0]), "+f"(acc_o[mt][1]), "+f"(acc_o[mt][2]), "+f"(acc_o[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
    }

    // Final normalization and store O[r, kvh*8 + h, hd].
    const float il0 = (smem_l[t4 * 2u] > 0.0f) ? (1.0f / smem_l[t4 * 2u]) : 0.0f;
    const float il1 = (smem_l[t4 * 2u + 1u] > 0.0f) ? (1.0f / smem_l[t4 * 2u + 1u]) : 0.0f;
    __nv_bfloat16* O_h = O + ((size_t)r * num_q_heads + (size_t)kvh * 8u) * QG8_HDIM;
    #pragma unroll
    for (int mt = 0; mt < QG8_PV_MTILES; ++mt) {
        const unsigned int hd0 = pv_m_base + (unsigned int)mt * 16u + g;
        const unsigned int hd1 = hd0 + 8u;
        O_h[(size_t)(t4 * 2u)      * QG8_HDIM + hd0] = __float2bfloat16(acc_o[mt][0] * il0);
        O_h[(size_t)(t4 * 2u + 1u) * QG8_HDIM + hd0] = __float2bfloat16(acc_o[mt][1] * il1);
        O_h[(size_t)(t4 * 2u)      * QG8_HDIM + hd1] = __float2bfloat16(acc_o[mt][2] * il0);
        O_h[(size_t)(t4 * 2u + 1u) * QG8_HDIM + hd1] = __float2bfloat16(acc_o[mt][3] * il1);
    }
}
