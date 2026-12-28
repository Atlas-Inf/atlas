// SPDX-License-Identifier: AGPL-3.0-only

// GPU-side batched BF16 sampling and TP head-share unpack kernels.
//
// 1. `head_shares_unpack_bf16`:
//    Scatters rank-major gathered LM-head shards `[world, rows, share]` into
//    row-major `[rows, vocab]` in one vectorized launch so TP>=2 `head_rows_in_shares`
//    can run ONE batched RDMA gather across all rows instead of `rows` serial gathers.
//
// 2. `sample_bf16_batch`:
//    One CTA (1024 threads) per requested verify/decode row.
//    Fuses special-token bans (`ban_ids[4]`), optional XGrammar bitmask
//    (`bitmask != 0`), exact FP64 `top_n_sigma` (`mean - n*sigma`), `min_p`,
//    greedy (`inv_temp <= 0`), sorting-free single-pass Gumbel-Max
//    (`top_k == 0 && top_p >= 1.0`), exact shared-memory bitonic-sort nucleus
//    (`<= 1024` surviving candidates, ~99%+ of real LLM steps), and a 2-level
//    256-bin histogram + Gumbel-Max fallback for arbitrarily flat / huge-K rows.
//    Zero global-memory sorting, zero dynamic allocation, deterministic per-row seed.

#include <cuda_bf16.h>
#include <math.h>

struct SampleRowDesc {
    unsigned long long seed;     // offset 0
    unsigned long long bitmask;  // offset 8: device ptr to const int[ceil(vocab/32)], or 0
    unsigned int row_idx;        // offset 16: row index in logits buffer
    unsigned int top_k;          // offset 20: 0 = disabled
    float inv_temp;              // offset 24: <= 0.0f => greedy argmax
    float top_p;                 // offset 28: >= 1.0f => disabled
    float top_n_sigma;           // offset 32: <= 0.0f => disabled
    float min_p;                 // offset 36: <= 0.0f => disabled
    unsigned int ban_ids[4];     // offset 40: 0xFFFFFFFFu = unused
    unsigned int _pad[2];        // offset 56..64
};

// ── 1. TP head-share unpack: [world, rows, share] -> [rows, vocab] ──────────
// Grid: (ceil(share / 2048), rows, world)  Block: (256, 1, 1)
extern "C" __global__ void head_shares_unpack_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int rows,
    unsigned int share,
    unsigned int vocab,
    unsigned int world
) {
    const unsigned int r = blockIdx.y;
    const unsigned int rank = blockIdx.z;
    if (r >= rows || rank >= world) return;

    const unsigned int col_base = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (col_base >= share) return;

    const __nv_bfloat16* __restrict__ src_row =
        src + ((unsigned long long)rank * rows + r) * (unsigned long long)share;
    __nv_bfloat16* __restrict__ dst_row =
        dst + (unsigned long long)r * (unsigned long long)vocab
            + (unsigned long long)rank * (unsigned long long)share;

    if (col_base + 8u <= share
        && ((((unsigned long long)(src_row + col_base)) & 15ULL) == 0ULL)
        && ((((unsigned long long)(dst_row + col_base)) & 15ULL) == 0ULL)) {
        *reinterpret_cast<uint4*>(dst_row + col_base) =
            *reinterpret_cast<const uint4*>(src_row + col_base);
    } else {
        const unsigned int end = (col_base + 8u < share) ? (col_base + 8u) : share;
        for (unsigned int c = col_base; c < end; ++c) {
            dst_row[c] = src_row[c];
        }
    }
}

// ── 2. Helpers for `sample_bf16_batch` ──────────────────────────────────────

__device__ __forceinline__ float hash_u01(
    unsigned long long seed,
    unsigned long long idx
) {
    unsigned long long z = seed + idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // 23-bit mantissa + clamping guarantees strictly in [1e-7f, 1 - 1e-7f] in FP32
    // so -logf(-logf(u)) is strictly bounded in [-2.78f, +16.12f] with zero +inf.
    const float u = ((float)(z >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ double shfl_down_f64(double val, int delta) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_down_sync(0xFFFFFFFFu, lo, delta);
    hi = __shfl_down_sync(0xFFFFFFFFu, hi, delta);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ float mask_single(
    float v,
    unsigned int idx,
    const unsigned int ban_ids[4],
    const int* __restrict__ bitmask
) {
    if (!isfinite(v)) return -INFINITY;
    if (idx == ban_ids[0] || idx == ban_ids[1] || idx == ban_ids[2] || idx == ban_ids[3]) {
        return -INFINITY;
    }
    if (bitmask != nullptr) {
        const int word = bitmask[idx >> 5];
        if (((word >> (idx & 31u)) & 1) == 0) {
            return -INFINITY;
        }
    }
    return v;
}

__device__ __forceinline__ float mask_with_word(
    float v,
    unsigned int idx,
    const unsigned int ban_ids[4],
    int bm_word
) {
    if (!isfinite(v)) return -INFINITY;
    if (((bm_word >> (idx & 31u)) & 1) == 0) return -INFINITY;
    if (idx == ban_ids[0] || idx == ban_ids[1] || idx == ban_ids[2] || idx == ban_ids[3]) {
        return -INFINITY;
    }
    return v;
}

__device__ __forceinline__ void decode_bf16_pair(unsigned int word, float& v0, float& v1) {
    __nv_bfloat16 lo, hi;
    *(unsigned short*)&lo = (unsigned short)(word & 0xFFFFu);
    *(unsigned short*)&hi = (unsigned short)(word >> 16);
    v0 = __bfloat162float(lo);
    v1 = __bfloat162float(hi);
}

// Warp + block reduction for (max_val, lowest_idx).
__device__ __forceinline__ void block_reduce_max_idx(
    float& val,
    unsigned int& idx,
    float* s_val,
    unsigned int* s_idx
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
        const unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = val;
        s_idx[warp] = idx;
    }
    __syncthreads();
    if (warp == 0u) {
        val = s_val[lane];
        idx = s_idx[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
            const unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > val || (ov == val && oi < idx)) {
                val = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            s_val[0] = val;
            s_idx[0] = idx;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* s_buf) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0u) s_buf[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        val = s_buf[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0u) s_buf[0] = val;
    }
    __syncthreads();
    return s_buf[0];
}

__device__ __forceinline__ double block_reduce_sum_f64(double val, double* s_buf) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += shfl_down_f64(val, off);
    }
    if (lane == 0u) s_buf[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        val = s_buf[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += shfl_down_f64(val, off);
        }
        if (lane == 0u) s_buf[0] = val;
    }
    __syncthreads();
    return s_buf[0];
}

__device__ __forceinline__ unsigned int block_reduce_sum_u32(
    unsigned int val,
    unsigned int* s_buf
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0u) s_buf[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        val = s_buf[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0u) s_buf[0] = val;
    }
    __syncthreads();
    return s_buf[0];
}

// Iterate all `vocab` masked logits of a row with 128-bit coalesced loads when aligned.
template <typename Fn>
__device__ __forceinline__ void for_each_masked_logit(
    const __nv_bfloat16* __restrict__ row_logits,
    unsigned int vocab,
    const unsigned int ban_ids[4],
    const int* __restrict__ bitmask,
    Fn&& fn
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;
    if ((((unsigned long long)row_logits) & 15ULL) == 0ULL) {
        const unsigned int n8 = vocab & ~7u;
        const uint4* __restrict__ p4 = reinterpret_cast<const uint4*>(row_logits);
        for (unsigned int i = tid * 8u; i < n8; i += stride * 8u) {
            const int bm = (bitmask != nullptr) ? bitmask[i >> 5] : -1;
            if (bm == 0) continue;
            const uint4 v4 = p4[i >> 3];
            const unsigned int words[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (unsigned int w = 0u; w < 4u; ++w) {
                float a, b;
                decode_bf16_pair(words[w], a, b);
                const unsigned int i0 = i + w * 2u;
                const float m0 = mask_with_word(a, i0, ban_ids, bm);
                if (m0 > -INFINITY) fn(i0, m0);
                const float m1 = mask_with_word(b, i0 + 1u, ban_ids, bm);
                if (m1 > -INFINITY) fn(i0 + 1u, m1);
            }
        }
        for (unsigned int i = n8 + tid; i < vocab; i += stride) {
            const float m = mask_single(__bfloat162float(row_logits[i]), i, ban_ids, bitmask);
            if (m > -INFINITY) fn(i, m);
        }
    } else {
        for (unsigned int i = tid; i < vocab; i += stride) {
            const float m = mask_single(__bfloat162float(row_logits[i]), i, ban_ids, bitmask);
            if (m > -INFINITY) fn(i, m);
        }
    }
}

// Grid: (n_rows, 1, 1)  Block: (1024, 1, 1)
extern "C" __global__ void sample_bf16_batch(
    const __nv_bfloat16* __restrict__ logits,
    const SampleRowDesc* __restrict__ descs,
    unsigned int* __restrict__ out_tokens,
    unsigned int vocab,
    unsigned int row_stride
) {
    __shared__ float s_wval[32];
    __shared__ unsigned int s_widx[32];
    __shared__ double s_wsum[32];

    __shared__ float s_cand_val[1024];
    __shared__ unsigned int s_cand_idx[1024];
    __shared__ unsigned int s_bin_cnt[256];
    __shared__ float s_bin_mass[256];
    __shared__ unsigned int s_cand_count;
    __shared__ unsigned int s_cand_overflow;
    __shared__ float s_max;
    __shared__ float s_sigma_thresh;
    __shared__ float s_pivot_hi;
    __shared__ float s_pivot_lo;
    __shared__ float s_tau;
    __shared__ unsigned int s_bin_star;
    __shared__ unsigned int s_prefix_cnt;
    __shared__ float s_prefix_mass;
    __shared__ unsigned int s_cand_ok;

    const unsigned int out_row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const SampleRowDesc desc = descs[out_row];
    const __nv_bfloat16* __restrict__ row_logits =
        logits + (unsigned long long)desc.row_idx * (unsigned long long)row_stride;
    const int* __restrict__ bitmask = reinterpret_cast<const int*>(desc.bitmask);
    const unsigned int ban_ids[4] = {
        desc.ban_ids[0], desc.ban_ids[1], desc.ban_ids[2], desc.ban_ids[3]
    };
    const bool use_sigma = desc.top_n_sigma > 0.0f;

    // ── Pass 1: exact max/argmax + optional top_n_sigma moments ──
    // Accumulate each thread's ~126 elements in FP32 (full 24-bit precision for
    // 7-bit BF16 logits, avoiding GB10's 1/64-rate FP64 pipe), then widen to
    // FP64 for the cross-thread block reduction and variance computation.
    float local_max = -INFINITY;
    unsigned int local_idx = 0xFFFFFFFFu;
    unsigned int local_cnt = 0u;
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    for_each_masked_logit(row_logits, vocab, ban_ids, bitmask, [&](unsigned int i, float v) {
        if (v > local_max || (v == local_max && i < local_idx)) {
            local_max = v;
            local_idx = i;
        }
        if (use_sigma) {
            local_cnt += 1u;
            local_sum += v;
            local_sum_sq += v * v;
        }
    });

    block_reduce_max_idx(local_max, local_idx, s_wval, s_widx);
    const float row_max = s_wval[0];
    const unsigned int row_argmax = s_widx[0];

    if (row_argmax == 0xFFFFFFFFu) {
        if (tid == 0u) out_tokens[out_row] = 0u;
        return;
    }
    if (desc.inv_temp <= 0.0f) {
        if (tid == 0u) out_tokens[out_row] = row_argmax;
        return;
    }

    if (use_sigma) {
        const unsigned int total_cnt = block_reduce_sum_u32(local_cnt, s_widx);
        const double total_sum = block_reduce_sum_f64((double)local_sum, s_wsum);
        const double total_sq = block_reduce_sum_f64((double)local_sum_sq, s_wsum);
        if (tid == 0u) {
            float thresh_f = -INFINITY;
            if (total_cnt > 1u) {
                const double inv_n = 1.0 / (double)total_cnt;
                const double mean = total_sum * inv_n;
                const double var = total_sq * inv_n - mean * mean;
                if (var > 0.0) {
                    const double sigma = sqrt(var);
                    if (sigma > 0.0) {
                        const double thresh = mean - (double)desc.top_n_sigma * sigma;
                        thresh_f = (float)thresh;
                        if ((double)thresh_f < thresh) {
                            thresh_f = nextafterf(thresh_f, INFINITY);
                        }
                    }
                }
            }
            s_max = row_max;
            s_sigma_thresh = thresh_f;
        }
    } else if (tid == 0u) {
        s_max = row_max;
        s_sigma_thresh = -INFINITY;
    }
    __syncthreads();

    const float rmax = s_max;
    const float sigma_thresh = s_sigma_thresh;
    const float inv_t = desc.inv_temp;
    const float min_p = desc.min_p;

    // ── Arm A: sorting-free single-pass Gumbel-Max (top_k == 0 && top_p >= 1.0) ──
    // Since hash_u01 is in [1e-7, 1 - 1e-7], Gumbel noise lies strictly in
    // [-2.78, +16.12]. The max token (`scaled == 0`) always scores >= -2.78, so
    // any token with `scaled < -19.5` (max score < -3.38) can never win — skipping
    // its hash/log is bit-exact and avoids >99% of transcendental ops.
    if (desc.top_k == 0u && desc.top_p >= 1.0f) {
        float best_g = -INFINITY;
        unsigned int best_id = 0xFFFFFFFFu;
        for_each_masked_logit(row_logits, vocab, ban_ids, bitmask, [&](unsigned int i, float v) {
            if (v < sigma_thresh) return;
            const float scaled = (v - rmax) * inv_t;
            if (scaled < -19.5f) return;
            if (min_p > 0.0f && __expf(scaled) < min_p) return;
            const float u = hash_u01(desc.seed, (unsigned long long)i);
            const float g = scaled - __logf(-__logf(u));
            if (g > best_g || (g == best_g && i < best_id)) {
                best_g = g;
                best_id = i;
            }
        });
        block_reduce_max_idx(best_g, best_id, s_wval, s_widx);
        if (tid == 0u) {
            out_tokens[out_row] = (s_widx[0] == 0xFFFFFFFFu) ? row_argmax : s_widx[0];
        }
        return;
    }

    // ── Arm B: top_k > 0 and/or top_p < 1.0 ──
    // Pass 2 (contention-free): compute total_z + surviving count and collect
    // only high-weight candidates (`w >= cand_floor`) into shared memory.
    // Zero histogram atomics on the ~99% fast path!
    if (tid == 0u) {
        s_cand_count = 0u;
        s_cand_overflow = 0u;
    }
    __syncthreads();

    const float cand_floor = (min_p > 0.0f) ? min_p : 1e-5f;
    // Skip __expf for deep-tail noise (`delta > 20.0f` => w < 2e-9, negligible vs >= 1.0).
    float local_z = 0.0f;
    float local_cand_mass = 0.0f;
    unsigned int local_surv = 0u;

    for_each_masked_logit(row_logits, vocab, ban_ids, bitmask, [&](unsigned int i, float v) {
        if (v < sigma_thresh) return;
        const float delta = (rmax - v) * inv_t;
        if (delta > 20.0f) {
            if (min_p <= 0.0f) local_surv += 1u;
            return;
        }
        const float w = __expf(-delta);
        if (min_p > 0.0f && w < min_p) return;
        local_z += w;
        local_surv += 1u;
        if (w >= cand_floor) {
            local_cand_mass += w;
            const unsigned int pos = atomicAdd(&s_cand_count, 1u);
            if (pos < 1024u) {
                s_cand_val[pos] = v;
                s_cand_idx[pos] = i;
            } else {
                s_cand_overflow = 1u;
            }
        }
    });

    const float total_z = block_reduce_sum_f32(local_z, s_wval);
    const float cand_mass = block_reduce_sum_f32(local_cand_mass, s_wval);
    const unsigned int total_surv = block_reduce_sum_u32(local_surv, s_widx);

    if (tid == 0u) {
        const unsigned int m = s_cand_count;
        const bool k_ok = (desc.top_k == 0u) || (m >= desc.top_k) || (m == total_surv);
        const bool p_ok = (desc.top_p >= 1.0f) || (cand_mass >= desc.top_p * total_z);
        s_cand_ok = (s_cand_overflow == 0u && m > 0u && m <= 1024u && k_ok && p_ok) ? 1u : 0u;
    }
    __syncthreads();

    // ── Sub-case B1: exact shared-memory bitonic sort (<= 1024 candidates) ──
    if (s_cand_ok != 0u) {
        const unsigned int m = s_cand_count;
        unsigned int pow2 = 1u;
        while (pow2 < m) pow2 <<= 1;
        if (tid >= m && tid < pow2) {
            s_cand_val[tid] = -INFINITY;
            s_cand_idx[tid] = 0xFFFFFFFFu;
        }
        __syncthreads();

        for (unsigned int k = 2u; k <= pow2; k <<= 1) {
            for (unsigned int j = k >> 1; j > 0u; j >>= 1) {
                if (tid < pow2) {
                    const unsigned int ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool asc_dir = ((tid & k) == 0u);
                        const float va = s_cand_val[tid];
                        const unsigned int ia = s_cand_idx[tid];
                        const float vb = s_cand_val[ixj];
                        const unsigned int ib = s_cand_idx[ixj];
                        // Desired global order: value DESC, idx ASC.
                        const bool a_before_b = (va > vb) || (va == vb && ia < ib);
                        const bool swap = asc_dir ? (!a_before_b) : a_before_b;
                        if (swap) {
                            s_cand_val[tid] = vb;
                            s_cand_idx[tid] = ib;
                            s_cand_val[ixj] = va;
                            s_cand_idx[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0u) {
            unsigned int keep = m;
            if (desc.top_k > 0u && keep > desc.top_k) keep = desc.top_k;
            if (desc.top_p < 1.0f && keep > 0u) {
                float norm = total_z;
                if (desc.top_k > 0u || min_p > 0.0f) {
                    norm = 0.0f;
                    for (unsigned int i = 0u; i < keep; ++i) {
                        norm += __expf((s_cand_val[i] - rmax) * inv_t);
                    }
                }
                float cum = 0.0f;
                unsigned int cut = keep;
                for (unsigned int i = 0u; i < keep; ++i) {
                    cum += __expf((s_cand_val[i] - rmax) * inv_t) / norm;
                    if (cum >= desc.top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                keep = cut;
            }
            float final_z = 0.0f;
            for (unsigned int i = 0u; i < keep; ++i) {
                final_z += __expf((s_cand_val[i] - rmax) * inv_t);
            }
            const float thresh = hash_u01(desc.seed, 0xCAFEBABE12345678ULL) * final_z;
            float cum = 0.0f;
            unsigned int picked = (keep > 0u) ? s_cand_idx[keep - 1u] : row_argmax;
            for (unsigned int i = 0u; i < keep; ++i) {
                const float w = __expf((s_cand_val[i] - rmax) * inv_t);
                cum += w;
                if (w > 0.0f && cum >= thresh) {
                    picked = s_cand_idx[i];
                    break;
                }
            }
            out_tokens[out_row] = picked;
        }
        return;
    }

    // ── Sub-case B2: exact 2-level 256-bin histogram + Gumbel-Max fallback ──
    // Only reached on flat/high-entropy rows with >1024 active candidates.
    // Accumulate overflow bin 255 in registers to avoid bank contention.
    if (tid < 256u) {
        s_bin_cnt[tid] = 0u;
        s_bin_mass[tid] = 0.0f;
    }
    __syncthreads();

    unsigned int local_ovf_cnt = 0u;
    float local_ovf_mass = 0.0f;
    for_each_masked_logit(row_logits, vocab, ban_ids, bitmask, [&](unsigned int i, float v) {
        if (v < sigma_thresh) return;
        const float delta = (rmax - v) * inv_t;
        const float w = (delta > 20.0f) ? 0.0f : __expf(-delta);
        if (min_p > 0.0f && w < min_p) return;
        if (delta >= 16.0f) {
            local_ovf_cnt += 1u;
            local_ovf_mass += w;
        } else {
            const int bin = (delta <= 0.0f) ? 0 : (int)(delta * 16.0f);
            atomicAdd(&s_bin_cnt[bin], 1u);
            atomicAdd(&s_bin_mass[bin], w);
        }
    });
    const unsigned int ovf_cnt = block_reduce_sum_u32(local_ovf_cnt, s_widx);
    const float ovf_mass = block_reduce_sum_f32(local_ovf_mass, s_wval);
    if (tid == 0u) {
        s_bin_cnt[255] = ovf_cnt;
        s_bin_mass[255] = ovf_mass;
        unsigned int acc_cnt = 0u;
        float acc_mass = 0.0f;
        unsigned int b_star = 255u;
        const float mass_target = desc.top_p * total_z;
        for (unsigned int b = 0u; b < 256u; ++b) {
            const unsigned int next_cnt = acc_cnt + s_bin_cnt[b];
            const float next_mass = acc_mass + s_bin_mass[b];
            const bool hit_k = (desc.top_k > 0u && next_cnt >= desc.top_k);
            const bool hit_p = (desc.top_p < 1.0f && next_mass >= mass_target);
            if (hit_k || hit_p) {
                b_star = b;
                break;
            }
            acc_cnt = next_cnt;
            acc_mass = next_mass;
        }
        s_bin_star = b_star;
        s_prefix_cnt = acc_cnt;
        s_prefix_mass = acc_mass;
        const float step_v = 0.0625f / inv_t;
        s_pivot_hi = rmax - (float)b_star * step_v;
        s_pivot_lo = (b_star == 255u) ? (rmax - 32.0f / inv_t) : (rmax - (float)(b_star + 1u) * step_v);
    }
    __syncthreads();

    // Pass 3: fine 256-bin histogram inside bin `s_bin_star` (sub-ULP for BF16).
    if (tid < 256u) {
        s_bin_cnt[tid] = 0u;
        s_bin_mass[tid] = 0.0f;
    }
    __syncthreads();

    const float p_hi = s_pivot_hi;
    const float p_lo = s_pivot_lo;
    const float inv_span = (p_hi > p_lo) ? (256.0f / (p_hi - p_lo)) : 0.0f;
    const unsigned int b_star = s_bin_star;

    for_each_masked_logit(row_logits, vocab, ban_ids, bitmask, [&](unsigned int i, float v) {
        if (v < sigma_thresh) return;
        const float delta = (rmax - v) * inv_t;
        const float w = __expf(-delta);
        if (min_p > 0.0f && w < min_p) return;
        const unsigned int bin =
            (delta <= 0.0f) ? 0u : (delta >= 16.0f ? 255u : (unsigned int)(delta * 16.0f));
        if (bin != b_star) return;
        int fb = (inv_span > 0.0f) ? (int)((p_hi - v) * inv_span) : 0;
        if (fb < 0) fb = 0;
        if (fb > 255) fb = 255;
        atomicAdd(&s_bin_cnt[fb], 1u);
        atomicAdd(&s_bin_mass[fb], w);
    });
    __syncthreads();

    if (tid == 0u) {
        unsigned int acc_cnt = s_prefix_cnt;
        float acc_mass = s_prefix_mass;
        const float mass_target = desc.top_p * total_z;
        unsigned int fb_star = 255u;
        for (unsigned int fb = 0u; fb < 256u; ++fb) {
            acc_cnt += s_bin_cnt[fb];
            acc_mass += s_bin_mass[fb];
            const bool hit_k = (desc.top_k > 0u && acc_cnt >= desc.top_k);
            const bool hit_p = (desc.top_p < 1.0f && acc_mass >= mass_target);
            if (hit_k || hit_p) {
                fb_star = fb;
                break;
            }
        }
        const float fine_step = (p_hi - p_lo) * (1.0f / 256.0f);
        s_tau = (b_star == 255u && fb_star == 255u)
            ? -INFINITY
            : (p_hi - (float)(fb_star + 1u) * fine_step);
    }
    __syncthreads();

    // Pass 4: Gumbel-Max over surviving tokens with v >= tau.
    const float tau = s_tau;
    float best_g = -INFINITY;
    unsigned int best_id = 0xFFFFFFFFu;
    for_each_masked_logit(row_logits, vocab, ban_ids, bitmask, [&](unsigned int i, float v) {
        if (v < sigma_thresh || v < tau) return;
        const float scaled = (v - rmax) * inv_t;
        if (min_p > 0.0f && __expf(scaled) < min_p) return;
        const float u = hash_u01(desc.seed, (unsigned long long)i);
        const float g = scaled - __logf(-__logf(u));
        if (g > best_g || (g == best_g && i < best_id)) {
            best_g = g;
            best_id = i;
        }
    });
    block_reduce_max_idx(best_g, best_id, s_wval, s_widx);
    if (tid == 0u) {
        out_tokens[out_row] = (s_widx[0] == 0xFFFFFFFFu) ? row_argmax : s_widx[0];
    }
}
