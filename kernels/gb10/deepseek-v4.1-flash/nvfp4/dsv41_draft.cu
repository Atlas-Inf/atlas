// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash, the draft head's own steps (`DSparkBlock` and
// `forward_spec` in the release's `inference/model.py`). A draft is a guess
// that the model then verifies, so these follow the reference's arithmetic
// without holding to its last bit: a draft that differs is a draft that is
// refused, never a wrong token.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "dsv41_common.cuh"

// out[t, d] = BF16(mean over the hc copies of streams[t, j, d]): what the
// draft head reads of the main model at a layer, a row a token. streams [T,
// hc, H] BF16; out rows are `out_stride` values apart (a token's three layers
// lie side by side in one row of the head's input). One thread a value.
extern "C" __global__ void dsv41_stream_mean(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ out,
    unsigned int H,
    unsigned int hc,
    unsigned int out_stride,
    unsigned int tokens) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)tokens * H) return;
    const size_t t = i / H, d = i % H;
    float sum = 0.0f;
    for (unsigned int j = 0; j < hc; ++j)
        sum += __bfloat162float(streams[(t * hc + j) * H + d]);
    out[t * out_stride + d] = __float2bfloat16(sum / (float)hc);
}

// Graph-capturable ring form of `dsv41_stream_mean`: writes row `t` into slot
// `(pos_ptr[t] % ring_size)` at column offset `target_off` of `out`.
extern "C" __global__ void dsv41_stream_mean_ring(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ out,
    const unsigned int* __restrict__ pos_ptr,
    unsigned int H,
    unsigned int hc,
    unsigned int out_stride,
    unsigned int target_off,
    unsigned int ring_size,
    unsigned int tokens) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)tokens * H) return;
    const size_t t = i / H, d = i % H;
    const size_t slot = (size_t)(pos_ptr[t] % ring_size);
    float sum = 0.0f;
    for (unsigned int j = 0; j < hc; ++j)
        sum += __bfloat162float(streams[(t * hc + j) * H + d]);
    out[slot * out_stride + target_off + d] = __float2bfloat16(sum / (float)hc);
}

// A projection the ranks computed in parts, a row at a time: out[r, p *
// part_n + j] = parts[p, r, j]. parts [P, rows, part_n] BF16 as the ranks
// gather them, out [rows, P * part_n]. One thread a value.
extern "C" __global__ void dsv41_parts_rows(
    const __nv_bfloat16* __restrict__ parts,
    __nv_bfloat16* __restrict__ out,
    unsigned int rows,
    unsigned int part_n,
    unsigned int P) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)P * part_n;
    if (i >= rows * n) return;
    const size_t r = i / n, at = i % n, p = at / part_n, j = at % part_n;
    out[i] = parts[(p * rows + r) * part_n + j];
}

// Like `dsv41_parts_rows`, clipping each row to `out_n <= P * part_n` so
// 3-rank padded gathers (e.g. 1712 / 1712 / 1696 for H=5120) unpack cleanly.
extern "C" __global__ void dsv41_parts_rows_clip(
    const __nv_bfloat16* __restrict__ parts,
    __nv_bfloat16* __restrict__ out,
    unsigned int rows,
    unsigned int part_n,
    unsigned int P,
    unsigned int out_n) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * out_n) return;
    const size_t r = i / out_n, at = i % out_n;
    const size_t p = at / part_n, j = at % part_n;
    out[i] = parts[(p * rows + r) * part_n + j];
}

#define DSV41_MARKOV_THREADS 256
#define DSV41_MARKOV_WARPS (DSV41_MARKOV_THREADS / 32)

// The warp's best of the candidates its lanes hold, in every lane.
__device__ __forceinline__ void dsv41_markov_warp_best(float& value, unsigned int& token) {
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, o);
        const unsigned int other_token = __shfl_xor_sync(0xffffffffu, token, o);
        if (dsv41_candidate_before(other, other_token, value, token)) {
            value = other;
            token = other_token;
        }
    }
}

// The block's best of the candidates its warps hold, each the same in all
// of a warp's lanes: in every thread. `values` and `tokens` are shared, an
// entry a warp.
__device__ __forceinline__ void dsv41_markov_block_best(
    float& value, unsigned int& token, float* values, unsigned int* tokens) {
    const unsigned int lane = threadIdx.x & 31u;
    if (lane == 0) {
        values[threadIdx.x >> 5] = value;
        tokens[threadIdx.x >> 5] = token;
    }
    __syncthreads();
    value = lane < DSV41_MARKOV_WARPS ? values[lane] : 0.0f;
    token = lane < DSV41_MARKOV_WARPS ? tokens[lane] : DSV41_NO_TOKEN;
    dsv41_markov_warp_best(value, token);
}

// Eight BF16 values of a row, as a lane holds them.
__device__ __forceinline__ void dsv41_markov_eight(const __nv_bfloat16* at, float* v) {
    const uint4 w = *reinterpret_cast<const uint4*>(at);
    dsv41_unpack2(w.x, v[0], v[1]);
    dsv41_unpack2(w.y, v[2], v[3]);
    dsv41_unpack2(w.z, v[4], v[5]);
    dsv41_unpack2(w.w, v[6], v[7]);
}

// Populate the draft attention key index table `[rows, window + rows]` on GPU
// once per draft pass: window slots `seen_start..seen_start + seen_len` mod
// `window` (padded with -1 to `window`), then `0..rows` for the block's keys.
extern "C" __global__ void dsv41_draft_idx(
    int* __restrict__ idx,
    unsigned int rows,
    unsigned int seen_start,
    unsigned int seen_len,
    unsigned int window) {
    atlas_pdl_enter();
    const unsigned int width = window + rows;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const unsigned int col = i % width;
    if (col < window) {
        idx[i] = col < seen_len ? (int)((seen_start + col) % window) : -1;
    } else {
        idx[i] = (int)(col - window);
    }
}

// One row of a draft block through the Markov head, on a rank's share of the
// vocabulary (`DSparkBlock.forward_head`): a token's logit gains what the
// Markov head gives it after the token before, head[v] . embed[before], and
// the row's draft is the largest. The token before is the block's first
// token for the first row, and for the others the draft of the row before,
// which the ranks agree on from what each found in its share: `before`
// holds every rank's candidates of that row, `count` of them, as (value
// bits, token). A block leaves its own best of this row in mine[blockIdx.x]
// the same way, for the ranks to gather; and block 0 leaves the draft of the
// row before in `chosen`. With no `logits` the launch only does that: it
// closes the chain.
//
// logits [n] FP32, head [n, rank] BF16 (this rank's rows, the first of them
// token `first`), embed [vocab, rank] BF16; rank a multiple of 8, at most
// 256. Grid ceil(n / 256), block 256: a block takes 256 tokens, a warp 32 of
// them one after another, and a lane eight values of each one's row, so a
// warp reads a row in one load of whole cache lines and the row before's
// eight values stay in a lane's registers. (A thread a token read 32 rows a
// load, a value each: 97 us a round of the release's head against this
// form's time, with the head in the cache.)
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_round(
    const float* __restrict__ logits,
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ mine,
    unsigned int* __restrict__ chosen,
    unsigned int n,
    unsigned int rank,
    unsigned int first,
    unsigned int count,
    unsigned int token,
    unsigned int vocab,
    const unsigned int* __restrict__ token_ptr) {
    atlas_pdl_enter();
    __shared__ float was[DSV41_MARKOV_WARPS], values[DSV41_MARKOV_WARPS];
    __shared__ unsigned int was_tokens[DSV41_MARKOV_WARPS], tokens[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, lane = t & 31u;
    unsigned int last = token_ptr ? *token_ptr : token;
    if (before) {
        float best = 0.0f;
        unsigned int best_token = DSV41_NO_TOKEN;
        for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
            const float value = __uint_as_float(before[2 * i]);
            if (dsv41_candidate_before(value, before[2 * i + 1], best, best_token)) {
                best = value;
                best_token = before[2 * i + 1];
            }
        }
        dsv41_markov_warp_best(best, best_token);
        dsv41_markov_block_best(best, best_token, was, was_tokens);
        last = best_token;
    }
    if (chosen && blockIdx.x == 0 && t == 0) *chosen = last;
    if (!logits) return;
    // A row that found no token ends the chain for the host; the rows after
    // it still run, from any token.
    const bool live = 8u * lane < rank;
    float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (live) dsv41_markov_eight(embed + (size_t)(last < vocab ? last : 0u) * rank + 8u * lane, from);
    float value = 0.0f;
    unsigned int mine_token = DSV41_NO_TOKEN;
    const unsigned int base = blockIdx.x * DSV41_MARKOV_THREADS + (t & ~31u);
    for (unsigned int v = base; v < base + 32u && v < n; ++v) {
        float gain = 0.0f;
        if (live) {
            float to[8];
            dsv41_markov_eight(head + (size_t)v * rank + 8u * lane, to);
            #pragma unroll
            for (unsigned int k = 0; k < 8; ++k) gain += from[k] * to[k];
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) gain += __shfl_xor_sync(0xffffffffu, gain, o);
        const float now = logits[v] + gain;
        // A logit that is not a number is no candidate.
        if (now == now && dsv41_candidate_before(now, first + v, value, mine_token)) {
            value = now;
            mine_token = first + v;
        }
    }
    dsv41_markov_block_best(value, mine_token, values, tokens);
    if (t == 0) {
        mine[2 * blockIdx.x] = __float_as_uint(value);
        mine[2 * blockIdx.x + 1] = mine_token;
    }
}

// FP8 L2-resident Markov head round: `head_q` [n, rank] E4M3 + `head_sf`
// [n, rank / 32] E8M0 (8.5 MB per rank -> stays 100% L2-resident across all 5
// rounds instead of streaming 83 MB of BF16 from DRAM!).
// Each lane takes 8 consecutive columns (one 32-value scale block per 4 lanes).
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_round_fp8(
    const float* __restrict__ logits,
    const unsigned char* __restrict__ head_q,
    const unsigned char* __restrict__ head_sf,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ mine,
    unsigned int* __restrict__ chosen,
    unsigned int n,
    unsigned int rank,
    unsigned int first,
    unsigned int count,
    unsigned int token,
    unsigned int vocab,
    const unsigned int* __restrict__ token_ptr) {
    atlas_pdl_enter();
    __shared__ float was[DSV41_MARKOV_WARPS], values[DSV41_MARKOV_WARPS];
    __shared__ unsigned int was_tokens[DSV41_MARKOV_WARPS], tokens[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, lane = t & 31u;
    unsigned int last = token_ptr ? *token_ptr : token;
    if (before) {
        float best = 0.0f;
        unsigned int best_token = DSV41_NO_TOKEN;
        for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
            const float value = __uint_as_float(before[2 * i]);
            if (dsv41_candidate_before(value, before[2 * i + 1], best, best_token)) {
                best = value;
                best_token = before[2 * i + 1];
            }
        }
        dsv41_markov_warp_best(best, best_token);
        dsv41_markov_block_best(best, best_token, was, was_tokens);
        last = best_token;
    }
    if (chosen && blockIdx.x == 0 && t == 0) *chosen = last;
    if (!logits) return;
    const bool live = 8u * lane < rank;
    float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (live) dsv41_markov_eight(embed + (size_t)(last < vocab ? last : 0u) * rank + 8u * lane, from);
    float value = 0.0f;
    unsigned int mine_token = DSV41_NO_TOKEN;
    const unsigned int base = blockIdx.x * DSV41_MARKOV_THREADS + (t & ~31u);
    const unsigned int sb_r = rank >> 5;
    const unsigned int sf_col = lane >> 2;
    for (unsigned int v = base; v < base + 32u && v < n; ++v) {
        float gain = 0.0f;
        if (live) {
            const uint2 w = *reinterpret_cast<const uint2*>(head_q + (size_t)v * rank + 8u * lane);
            const float sf = __uint_as_float((unsigned int)head_sf[(size_t)v * sb_r + sf_col] << 23);
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x >> 16), __NV_E4M3);
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y & 0xFFFFu), __NV_E4M3);
            const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(__half2(h0));
            const float2 f1 = __half22float2(__half2(h1));
            const float2 f2 = __half22float2(__half2(h2));
            const float2 f3 = __half22float2(__half2(h3));
            gain = sf * (from[0] * f0.x + from[1] * f0.y + from[2] * f1.x + from[3] * f1.y +
                         from[4] * f2.x + from[5] * f2.y + from[6] * f3.x + from[7] * f3.y);
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) gain += __shfl_xor_sync(0xffffffffu, gain, o);
        const float now = logits[v] + gain;
        if (now == now && dsv41_candidate_before(now, first + v, value, mine_token)) {
            value = now;
            mine_token = first + v;
        }
    }
    dsv41_markov_block_best(value, mine_token, values, tokens);
    if (t == 0) {
        mine[2 * blockIdx.x] = __float_as_uint(value);
        mine[2 * blockIdx.x + 1] = mine_token;
    }
}

// Reduce `count` block winners of this rank to a single 8-byte (value, token)
// pair before RDMA `parts::gather` (shrinks gather payload 127x: 1016 B -> 8 B).
// Grid 1, Block 256.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_reduce(
    const unsigned int* __restrict__ candidates,
    unsigned int* __restrict__ winner,
    unsigned int count) {
    atlas_pdl_enter();
    __shared__ float values[DSV41_MARKOV_WARPS];
    __shared__ unsigned int tokens[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x;
    float best = 0.0f;
    unsigned int best_token = DSV41_NO_TOKEN;
    for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
        const float v = __uint_as_float(candidates[2u * i]);
        if (dsv41_candidate_before(v, candidates[2u * i + 1u], best, best_token)) {
            best = v;
            best_token = candidates[2u * i + 1u];
        }
    }
    dsv41_markov_warp_best(best, best_token);
    dsv41_markov_block_best(best, best_token, values, tokens);
    if (t == 0) {
        winner[0] = __float_as_uint(best);
        winner[1] = best_token;
    }
}

// Batched draft key index table `[B * rows, window + rows]`: for sequence `b`,
// columns `0..window` hold its window ring slots and columns `window..window+rows`
// point to `b * rows + (col - window)` inside `chunk_keys [B * rows, 512]`.
extern "C" __global__ void dsv41_draft_idx_batch(
    int* __restrict__ idx,
    const unsigned int* __restrict__ seen_starts,
    const unsigned int* __restrict__ seen_lens,
    unsigned int B,
    unsigned int rows,
    unsigned int window) {
    atlas_pdl_enter();
    const unsigned int width = window + rows;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * rows * width) return;
    const unsigned int row_g = i / width;
    const unsigned int col = i % width;
    const unsigned int b = row_g / rows;
    if (col < window) {
        idx[i] = col < seen_lens[b] ? (int)((seen_starts[b] + col) % window) : -1;
    } else {
        idx[i] = (int)(b * rows + (col - window));
    }
}

// Batched FP8 L2-resident Markov head round across `B` sequences (`blockIdx.y = b`).
// `logits`: `[B * rows, n]` FP32; `before` (if non-null): `[PARTS, B]` 8-byte winners;
// `mine`: `[B, gridDim.x]` 8-byte block winners; `chosen`: `[B * rows]` u32 drafts;
// `tokens_ptr`: `[B]` u32 anchor tokens (for row 0 when `before == nullptr`).
// Grid: (ceil(n / 256), B, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_round_fp8_batch(
    const float* __restrict__ logits,
    const unsigned char* __restrict__ head_q,
    const unsigned char* __restrict__ head_sf,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ mine,
    unsigned int* __restrict__ chosen,
    const unsigned int* __restrict__ tokens_ptr,
    unsigned int n,
    unsigned int rank,
    unsigned int first,
    unsigned int parts_count,
    unsigned int B,
    unsigned int rows,
    unsigned int row,
    unsigned int vocab) {
    atlas_pdl_enter();
    __shared__ float was[DSV41_MARKOV_WARPS], values[DSV41_MARKOV_WARPS];
    __shared__ unsigned int was_tokens[DSV41_MARKOV_WARPS], tokens[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, lane = t & 31u;
    const unsigned int b = blockIdx.y;
    unsigned int last = tokens_ptr ? tokens_ptr[b] : 0u;
    if (before) {
        float best = 0.0f;
        unsigned int best_token = DSV41_NO_TOKEN;
        for (unsigned int p = t; p < parts_count; p += DSV41_MARKOV_THREADS) {
            const unsigned int slot = p * B + b;
            const float v = __uint_as_float(before[2u * slot]);
            if (dsv41_candidate_before(v, before[2u * slot + 1u], best, best_token)) {
                best = v;
                best_token = before[2u * slot + 1u];
            }
        }
        dsv41_markov_warp_best(best, best_token);
        dsv41_markov_block_best(best, best_token, was, was_tokens);
        last = best_token;
    }
    if (chosen && blockIdx.x == 0u && t == 0u && row > 0u) {
        chosen[b * rows + (row - 1u)] = last;
    }
    const float* row_logits = logits + (size_t)(b * rows + row) * n;
    const bool live = 8u * lane < rank;
    float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (live) dsv41_markov_eight(embed + (size_t)(last < vocab ? last : 0u) * rank + 8u * lane, from);
    float value = 0.0f;
    unsigned int mine_token = DSV41_NO_TOKEN;
    const unsigned int base = blockIdx.x * DSV41_MARKOV_THREADS + (t & ~31u);
    const unsigned int sb_r = rank >> 5;
    const unsigned int sf_col = lane >> 2;
    for (unsigned int v = base; v < base + 32u && v < n; ++v) {
        float gain = 0.0f;
        if (live) {
            const uint2 w = *reinterpret_cast<const uint2*>(head_q + (size_t)v * rank + 8u * lane);
            const float sf = __uint_as_float((unsigned int)head_sf[(size_t)v * sb_r + sf_col] << 23);
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x >> 16), __NV_E4M3);
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y & 0xFFFFu), __NV_E4M3);
            const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(__half2(h0));
            const float2 f1 = __half22float2(__half2(h1));
            const float2 f2 = __half22float2(__half2(h2));
            const float2 f3 = __half22float2(__half2(h3));
            gain = sf * (from[0] * f0.x + from[1] * f0.y + from[2] * f1.x + from[3] * f1.y +
                         from[4] * f2.x + from[5] * f2.y + from[6] * f3.x + from[7] * f3.y);
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) gain += __shfl_xor_sync(0xffffffffu, gain, o);
        const float now = row_logits[v] + gain;
        if (now == now && dsv41_candidate_before(now, first + v, value, mine_token)) {
            value = now;
            mine_token = first + v;
        }
    }
    dsv41_markov_block_best(value, mine_token, values, tokens);
    if (t == 0u) {
        const size_t out_idx = (size_t)b * gridDim.x + blockIdx.x;
        mine[2u * out_idx] = __float_as_uint(value);
        mine[2u * out_idx + 1u] = mine_token;
    }
}

// Batched reduction of `count` block winners per sequence `b` to `[B]` 8-byte winners.
// Grid: (1, B, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_reduce_batch(
    const unsigned int* __restrict__ candidates,
    unsigned int* __restrict__ winner,
    unsigned int count) {
    atlas_pdl_enter();
    __shared__ float values[DSV41_MARKOV_WARPS];
    __shared__ unsigned int tokens[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x;
    const unsigned int b = blockIdx.y;
    const unsigned int* cand = candidates + (size_t)b * count * 2u;
    float best = 0.0f;
    unsigned int best_token = DSV41_NO_TOKEN;
    for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
        const float v = __uint_as_float(cand[2u * i]);
        if (dsv41_candidate_before(v, cand[2u * i + 1u], best, best_token)) {
            best = v;
            best_token = cand[2u * i + 1u];
        }
    }
    dsv41_markov_warp_best(best, best_token);
    dsv41_markov_block_best(best, best_token, values, tokens);
    if (t == 0u) {
        winner[2u * b] = __float_as_uint(best);
        winner[2u * b + 1u] = best_token;
    }
}

// Close the batched Markov chain: write final row's token `drafts[b * rows + rows - 1]`
// from gathered `[PARTS, B]` winners in `before`. Grid: (1, B, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_close_batch(
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ drafts,
    unsigned int parts_count,
    unsigned int B,
    unsigned int rows,
    unsigned int out_row) {
    atlas_pdl_enter();
    __shared__ float values[DSV41_MARKOV_WARPS];
    __shared__ unsigned int tokens[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x;
    const unsigned int b = blockIdx.y;
    float best = 0.0f;
    unsigned int best_token = DSV41_NO_TOKEN;
    for (unsigned int p = t; p < parts_count; p += DSV41_MARKOV_THREADS) {
        const unsigned int slot = p * B + b;
        const float v = __uint_as_float(before[2u * slot]);
        if (dsv41_candidate_before(v, before[2u * slot + 1u], best, best_token)) {
            best = v;
            best_token = before[2u * slot + 1u];
        }
    }
    dsv41_markov_warp_best(best, best_token);
    dsv41_markov_block_best(best, best_token, values, tokens);
    if (t == 0u) {
        drafts[b * rows + out_row] = best_token;
    }
}

// ---------------------------------------------------------------------------
// Exact full-vocab Top-2 Logit Margin Markov chain (16-byte winners:
// `[v1_bits, tok1, v2_bits, 0]`). Zero extra DRAM bandwidth or RDMA rounds;
// writes `margin = clamp(v1 - v2, 0, 64)` per draft row for margin-calibrated
// DSpark confidence (`raw_conf + 2.0 * ln(1 + margin)`).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dsv41_markov_merge_top2(
    float& v1, unsigned int& t1, float& v2,
    float ov1, unsigned int ot1, float ov2) {
    if (ot1 == DSV41_NO_TOKEN) return;
    if (t1 == DSV41_NO_TOKEN) {
        v1 = ov1;
        t1 = ot1;
        v2 = ov2;
        return;
    }
    if (ot1 == t1) {
        if (ov2 > v2) v2 = ov2;
        return;
    }
    if (dsv41_candidate_before(ov1, ot1, v1, t1)) {
        v2 = fmaxf(v1, ov2);
        v1 = ov1;
        t1 = ot1;
    } else if (ov1 > v2) {
        v2 = ov1;
    }
}

__device__ __forceinline__ void dsv41_markov_warp_top2(
    float& v1, unsigned int& t1, float& v2) {
    #pragma unroll
    for (unsigned int o = 16u; o > 0u; o >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const unsigned int ot1 = __shfl_xor_sync(0xffffffffu, t1, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, o);
        dsv41_markov_merge_top2(v1, t1, v2, ov1, ot1, ov2);
    }
}

__device__ __forceinline__ void dsv41_markov_block_top2(
    float& v1, unsigned int& t1, float& v2,
    float* sv1, unsigned int* st1, float* sv2) {
    const unsigned int lane = threadIdx.x & 31u;
    if (lane == 0u) {
        const unsigned int w = threadIdx.x >> 5;
        sv1[w] = v1;
        st1[w] = t1;
        sv2[w] = v2;
    }
    __syncthreads();
    v1 = lane < DSV41_MARKOV_WARPS ? sv1[lane] : -1e38f;
    t1 = lane < DSV41_MARKOV_WARPS ? st1[lane] : DSV41_NO_TOKEN;
    v2 = lane < DSV41_MARKOV_WARPS ? sv2[lane] : -1e38f;
    dsv41_markov_warp_top2(v1, t1, v2);
}

__device__ __forceinline__ float dsv41_margin_from_top2(
    float v1, unsigned int t1, float v2) {
    if (t1 == DSV41_NO_TOKEN || !(v1 == v1) || !(v2 == v2) || v2 <= -1e37f) {
        return 0.0f;
    }
    const float diff = v1 - v2;
    return fminf(fmaxf(diff, 0.0f), 64.0f);
}

__device__ __forceinline__ void dsv41_markov_merge_top2_tok(
    float& v1, unsigned int& t1, float& v2, unsigned int& t2,
    float ov1, unsigned int ot1, float ov2, unsigned int ot2) {
    if (ot1 != DSV41_NO_TOKEN) {
        if (t1 == DSV41_NO_TOKEN) {
            v1 = ov1;
            t1 = ot1;
        } else if (ot1 != t1) {
            if (dsv41_candidate_before(ov1, ot1, v1, t1)) {
                v2 = v1;
                t2 = t1;
                v1 = ov1;
                t1 = ot1;
            } else if (t2 == DSV41_NO_TOKEN || dsv41_candidate_before(ov1, ot1, v2, t2)) {
                v2 = ov1;
                t2 = ot1;
            }
        }
    }
    if (ot2 != DSV41_NO_TOKEN && ot2 != t1) {
        if (t1 == DSV41_NO_TOKEN) {
            v1 = ov2;
            t1 = ot2;
        } else if (dsv41_candidate_before(ov2, ot2, v1, t1)) {
            v2 = v1;
            t2 = t1;
            v1 = ov2;
            t1 = ot2;
        } else if (t2 == DSV41_NO_TOKEN || dsv41_candidate_before(ov2, ot2, v2, t2)) {
            v2 = ov2;
            t2 = ot2;
        }
    }
}

__device__ __forceinline__ void dsv41_markov_warp_top2_tok(
    float& v1, unsigned int& t1, float& v2, unsigned int& t2) {
    #pragma unroll
    for (unsigned int o = 16u; o > 0u; o >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const unsigned int ot1 = __shfl_xor_sync(0xffffffffu, t1, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, o);
        const unsigned int ot2 = __shfl_xor_sync(0xffffffffu, t2, o);
        dsv41_markov_merge_top2_tok(v1, t1, v2, t2, ov1, ot1, ov2, ot2);
    }
}

__device__ __forceinline__ void dsv41_markov_block_top2_tok(
    float& v1, unsigned int& t1, float& v2, unsigned int& t2,
    float* sv1, unsigned int* st1, float* sv2, unsigned int* st2) {
    const unsigned int lane = threadIdx.x & 31u;
    if (lane == 0u) {
        const unsigned int w = threadIdx.x >> 5;
        sv1[w] = v1;
        st1[w] = t1;
        sv2[w] = v2;
        st2[w] = t2;
    }
    __syncthreads();
    v1 = lane < DSV41_MARKOV_WARPS ? sv1[lane] : -1e38f;
    t1 = lane < DSV41_MARKOV_WARPS ? st1[lane] : DSV41_NO_TOKEN;
    v2 = lane < DSV41_MARKOV_WARPS ? sv2[lane] : -1e38f;
    t2 = lane < DSV41_MARKOV_WARPS ? st2[lane] : DSV41_NO_TOKEN;
    dsv41_markov_warp_top2_tok(v1, t1, v2, t2);
}

// Warp-parallel exact BF16 dot product: dot(s_x[0..hidden], bf16_head[local_v]) +
// dot(s_e[0..rank], markov_head[local_v]). `s_x` and `s_e` are preloaded in SMEM.
__device__ __forceinline__ float dsv41_exact_bf16_cand_score(
    const __nv_bfloat16* __restrict__ s_x,
    const __nv_bfloat16* __restrict__ s_e,
    const __nv_bfloat16* __restrict__ bf16_head,
    const __nv_bfloat16* __restrict__ markov_head,
    unsigned int local_v,
    unsigned int hidden,
    unsigned int rank,
    unsigned int lane) {
    const uint4* x4 = reinterpret_cast<const uint4*>(s_x);
    const uint4* w4 = reinterpret_cast<const uint4*>(bf16_head + (size_t)local_v * hidden);
    const unsigned int h8 = hidden >> 3;
    float sum = 0.0f;
    for (unsigned int d = lane; d < h8; d += 32u) {
        const uint4 xv = x4[d];
        const uint4 wv = __ldg(w4 + d);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        sum = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, sum));
        sum = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, sum));
        sum = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, sum));
        sum = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, sum));
    }
    const unsigned int r8 = rank >> 3;
    if (lane < r8 && markov_head != nullptr) {
        const uint4 ev = reinterpret_cast<const uint4*>(s_e)[lane];
        const uint4 mv = __ldg(
            reinterpret_cast<const uint4*>(markov_head + (size_t)local_v * rank) + lane);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mv.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mv.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mv.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mv.w));
        sum = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, sum));
        sum = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, sum));
        sum = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, sum));
        sum = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, sum));
    }
    #pragma unroll
    for (unsigned int o = 16u; o > 0u; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    return sum;
}

// Dual-Exact BF16 Top-K (K <= 16) rescore helper for 256-thread reduction CTA.
// Reads `candidates [count]` 16-byte `(v1, t1, v2, t2)` block records, selects
// the top `K` distinct valid local tokens, rescores them in exact BF16 against
// `bf16_head` + `markov_head`, and writes exact `(v1, t1, v2, t2)` to `winner`.
__device__ __forceinline__ void dsv41_markov_reduce_rescore_impl(
    const unsigned int* __restrict__ candidates,
    unsigned int* __restrict__ winner,
    unsigned int count,
    const __nv_bfloat16* __restrict__ normed_row,
    const __nv_bfloat16* __restrict__ bf16_head,
    const __nv_bfloat16* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    unsigned int last_tok,
    unsigned int first,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int rank,
    unsigned int vocab,
    unsigned int rescore_k) {
    __shared__ float sv1[DSV41_MARKOV_WARPS], sv2[DSV41_MARKOV_WARPS];
    __shared__ unsigned int st1[DSV41_MARKOV_WARPS], st2[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;

    if (bf16_head == nullptr || normed_row == nullptr || rescore_k == 0u || hidden > 5120u ||
        rank > 256u || count > 256u) {
        float bv1 = -1e38f, bv2 = -1e38f;
        unsigned int bt1 = DSV41_NO_TOKEN, bt2 = DSV41_NO_TOKEN;
        for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
            dsv41_markov_merge_top2_tok(
                bv1, bt1, bv2, bt2,
                __uint_as_float(candidates[4u * i + 0u]), candidates[4u * i + 1u],
                __uint_as_float(candidates[4u * i + 2u]), candidates[4u * i + 3u]);
        }
        dsv41_markov_warp_top2_tok(bv1, bt1, bv2, bt2);
        dsv41_markov_block_top2_tok(bv1, bt1, bv2, bt2, sv1, st1, sv2, st2);
        if (t == 0u) {
            winner[0] = __float_as_uint(bv1);
            winner[1] = bt1;
            winner[2] = __float_as_uint(bv2);
            winner[3] = bt2;
        }
        return;
    }

    // 1. Load up to 512 candidate slots `(v1, t1), (v2, t2)` into SMEM.
    __shared__ float c_val[512];
    __shared__ unsigned int c_tok[512];
    __shared__ unsigned int top_tok[16];
    __shared__ float exact_val[16];
    __shared__ alignas(16) __nv_bfloat16 s_x[5120];
    __shared__ alignas(16) __nv_bfloat16 s_e[256];
    const unsigned int n_cands = (count * 2u < 512u) ? (count * 2u) : 512u;
    for (unsigned int i = t; i < n_cands; i += DSV41_MARKOV_THREADS) {
        const unsigned int blk = i >> 1;
        const unsigned int half = i & 1u;
        const float v = __uint_as_float(candidates[4u * blk + 2u * half]);
        const unsigned int tok = candidates[4u * blk + 2u * half + 1u];
        const bool ok = (tok >= first && tok < first + part_n && v == v);
        c_val[i] = ok ? v : -1e38f;
        c_tok[i] = ok ? tok : DSV41_NO_TOKEN;
    }
    const unsigned int h8 = hidden >> 3;
    const uint4* src_x = reinterpret_cast<const uint4*>(normed_row);
    uint4* dst_x = reinterpret_cast<uint4*>(s_x);
    for (unsigned int d = t; d < h8; d += DSV41_MARKOV_THREADS) {
        dst_x[d] = __ldg(src_x + d);
    }
    const unsigned int safe_last = (last_tok < vocab) ? last_tok : 0u;
    const unsigned int r8 = rank >> 3;
    if (t < r8) {
        reinterpret_cast<uint4*>(s_e)[t] =
            __ldg(reinterpret_cast<const uint4*>(markov_embed + (size_t)safe_last * rank) + t);
    }
    __syncthreads();

    // 2. Select top `K <= 16` distinct valid tokens across all blocks.
    const unsigned int K = rescore_k < 16u ? rescore_k : 16u;
    for (unsigned int k = 0u; k < K; ++k) {
        float bv = -1e38f;
        unsigned int bt = DSV41_NO_TOKEN;
        for (unsigned int i = t; i < n_cands; i += DSV41_MARKOV_THREADS) {
            const unsigned int tok = c_tok[i];
            if (tok != DSV41_NO_TOKEN && dsv41_candidate_before(c_val[i], tok, bv, bt)) {
                bv = c_val[i];
                bt = tok;
            }
        }
        dsv41_markov_warp_best(bv, bt);
        if (lane == 0u) {
            sv1[warp] = bv;
            st1[warp] = bt;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = lane < DSV41_MARKOV_WARPS ? sv1[lane] : -1e38f;
            unsigned int wt = lane < DSV41_MARKOV_WARPS ? st1[lane] : DSV41_NO_TOKEN;
            dsv41_markov_warp_best(wv, wt);
            if (lane == 0u) top_tok[k] = wt;
        }
        __syncthreads();
        const unsigned int picked = top_tok[k];
        if (picked == DSV41_NO_TOKEN) {
            if (t == 0u) {
                for (unsigned int j = k + 1u; j < K; ++j) top_tok[j] = DSV41_NO_TOKEN;
            }
            __syncthreads();
            break;
        }
        for (unsigned int i = t; i < n_cands; i += DSV41_MARKOV_THREADS) {
            if (c_tok[i] == picked) {
                c_tok[i] = DSV41_NO_TOKEN;
                c_val[i] = -1e38f;
            }
        }
        __syncthreads();
    }

    // 3. 8 warps rescore all `K <= 16` candidates in exact BF16 (`<= 2` per warp).
    for (unsigned int k = warp; k < K; k += DSV41_MARKOV_WARPS) {
        const unsigned int tok = top_tok[k];
        if (tok != DSV41_NO_TOKEN) {
            const float ex = dsv41_exact_bf16_cand_score(
                s_x, s_e, bf16_head, markov_head, tok - first, hidden, rank, lane);
            if (lane == 0u) exact_val[k] = ex;
        } else if (lane == 0u) {
            exact_val[k] = -1e38f;
        }
    }
    __syncthreads();

    // 4. Emit exact BF16 top-1 and top-2.
    if (warp == 0u) {
        float bv1 = (lane < K && top_tok[lane] != DSV41_NO_TOKEN) ? exact_val[lane] : -1e38f;
        unsigned int bt1 = (lane < K) ? top_tok[lane] : DSV41_NO_TOKEN;
        float bv2 = -1e38f;
        unsigned int bt2 = DSV41_NO_TOKEN;
        dsv41_markov_warp_top2_tok(bv1, bt1, bv2, bt2);
        if (lane == 0u) {
            winner[0] = __float_as_uint(bv1);
            winner[1] = bt1;
            winner[2] = __float_as_uint(bv2);
            winner[3] = bt2;
        }
    }
}

// Single-seq FP8 L2-resident Markov round emitting 16-byte `(v1, t1, v2, t2)`
// block winners and writing the previous row's global `(chosen, margin)` from `before`.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_round_fp8_top2(
    const float* __restrict__ logits,
    const unsigned char* __restrict__ head_q,
    const unsigned char* __restrict__ head_sf,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ mine,
    unsigned int* __restrict__ chosen,
    float* __restrict__ margin_out,
    unsigned int n,
    unsigned int rank,
    unsigned int first,
    unsigned int count,
    unsigned int token,
    unsigned int vocab,
    const unsigned int* __restrict__ token_ptr) {
    atlas_pdl_enter();
    __shared__ float sv1[DSV41_MARKOV_WARPS], sv2[DSV41_MARKOV_WARPS];
    __shared__ unsigned int st1[DSV41_MARKOV_WARPS], st2[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, lane = t & 31u;
    unsigned int last = token_ptr ? *token_ptr : token;
    if (before) {
        float bv1 = -1e38f, bv2 = -1e38f;
        unsigned int bt1 = DSV41_NO_TOKEN;
        for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
            const float ov1 = __uint_as_float(before[4u * i + 0u]);
            const unsigned int ot1 = before[4u * i + 1u];
            const float ov2 = __uint_as_float(before[4u * i + 2u]);
            dsv41_markov_merge_top2(bv1, bt1, bv2, ov1, ot1, ov2);
        }
        dsv41_markov_warp_top2(bv1, bt1, bv2);
        dsv41_markov_block_top2(bv1, bt1, bv2, sv1, st1, sv2);
        last = bt1;
        if (blockIdx.x == 0u && t == 0u) {
            if (chosen) *chosen = last;
            if (margin_out) *margin_out = dsv41_margin_from_top2(bv1, bt1, bv2);
        }
    } else if (chosen && blockIdx.x == 0u && t == 0u) {
        *chosen = last;
    }
    if (!logits) return;
    const bool live = 8u * lane < rank;
    float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (live) dsv41_markov_eight(embed + (size_t)(last < vocab ? last : 0u) * rank + 8u * lane, from);
    float v1 = -1e38f, v2 = -1e38f;
    unsigned int t1 = DSV41_NO_TOKEN, t2 = DSV41_NO_TOKEN;
    const unsigned int base = blockIdx.x * DSV41_MARKOV_THREADS + (t & ~31u);
    const unsigned int sb_r = rank >> 5;
    const unsigned int sf_col = lane >> 2;
    for (unsigned int v = base; v < base + 32u && v < n; ++v) {
        float gain = 0.0f;
        if (live) {
            const uint2 w = *reinterpret_cast<const uint2*>(head_q + (size_t)v * rank + 8u * lane);
            const float sf = __uint_as_float((unsigned int)head_sf[(size_t)v * sb_r + sf_col] << 23);
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x >> 16), __NV_E4M3);
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y & 0xFFFFu), __NV_E4M3);
            const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(__half2(h0));
            const float2 f1 = __half22float2(__half2(h1));
            const float2 f2 = __half22float2(__half2(h2));
            const float2 f3 = __half22float2(__half2(h3));
            gain = sf * (from[0] * f0.x + from[1] * f0.y + from[2] * f1.x + from[3] * f1.y +
                         from[4] * f2.x + from[5] * f2.y + from[6] * f3.x + from[7] * f3.y);
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) gain += __shfl_xor_sync(0xffffffffu, gain, o);
        const float now = logits[v] + gain;
        if (now == now) {
            const unsigned int tok = first + v;
            if (dsv41_candidate_before(now, tok, v1, t1)) {
                v2 = v1;
                t2 = t1;
                v1 = now;
                t1 = tok;
            } else if (t2 == DSV41_NO_TOKEN || dsv41_candidate_before(now, tok, v2, t2)) {
                v2 = now;
                t2 = tok;
            }
        }
    }
    dsv41_markov_block_top2_tok(v1, t1, v2, t2, sv1, st1, sv2, st2);
    if (t == 0u) {
        mine[4u * blockIdx.x + 0u] = __float_as_uint(v1);
        mine[4u * blockIdx.x + 1u] = t1;
        mine[4u * blockIdx.x + 2u] = __float_as_uint(v2);
        mine[4u * blockIdx.x + 3u] = t2;
    }
}

// Single-seq reduction of `count` 16-byte top-2 block winners into 1 16-byte rank winner,
// with optional Dual-Exact BF16 Top-K (`rescore_k <= 16`) rescore against `bf16_head` + `markov_head`.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_reduce_top2(
    const unsigned int* __restrict__ candidates,
    unsigned int* __restrict__ winner,
    unsigned int count,
    const __nv_bfloat16* __restrict__ normed_row,
    const __nv_bfloat16* __restrict__ bf16_head,
    const __nv_bfloat16* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    const unsigned int* __restrict__ last_tok_ptr,
    unsigned int token,
    unsigned int first,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int rank,
    unsigned int vocab,
    unsigned int rescore_k) {
    atlas_pdl_enter();
    const unsigned int last_tok = last_tok_ptr ? *last_tok_ptr : token;
    dsv41_markov_reduce_rescore_impl(
        candidates, winner, count, normed_row, bf16_head, markov_head, markov_embed,
        last_tok, first, part_n, hidden, rank, vocab, rescore_k);
}

// Single-seq close from `count` 16-byte rank winners -> `*chosen` and `*margin_out`.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_close_top2(
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ chosen,
    float* __restrict__ margin_out,
    unsigned int count) {
    atlas_pdl_enter();
    __shared__ float sv1[DSV41_MARKOV_WARPS], sv2[DSV41_MARKOV_WARPS];
    __shared__ unsigned int st1[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x;
    float bv1 = -1e38f, bv2 = -1e38f;
    unsigned int bt1 = DSV41_NO_TOKEN;
    for (unsigned int i = t; i < count; i += DSV41_MARKOV_THREADS) {
        dsv41_markov_merge_top2(
            bv1, bt1, bv2,
            __uint_as_float(before[4u * i + 0u]),
            before[4u * i + 1u],
            __uint_as_float(before[4u * i + 2u]));
    }
    dsv41_markov_warp_top2(bv1, bt1, bv2);
    dsv41_markov_block_top2(bv1, bt1, bv2, sv1, st1, sv2);
    if (t == 0u) {
        if (chosen) *chosen = bt1;
        if (margin_out) *margin_out = dsv41_margin_from_top2(bv1, bt1, bv2);
    }
}

// 8x-fused Batched FP8 L2-resident Markov round: `grid = (ceil(n/256), ceil(B/8), 1)`.
// Reads and unpacks `markov_head_fp8` ONCE per vocab row across up to 8 sequences
// simultaneously (`8x` less bandwidth & `8x` fewer FP8 dequants at C=8!), emitting
// 16-byte `(v1, t1, v2, t2)` block winners and writing `chosen` + `margins` for `row - 1`.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_round_fp8_batch_top2(
    const float* __restrict__ logits,
    const unsigned char* __restrict__ head_q,
    const unsigned char* __restrict__ head_sf,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ mine,
    unsigned int* __restrict__ chosen,
    float* __restrict__ margins,
    const unsigned int* __restrict__ tokens_ptr,
    unsigned int n,
    unsigned int rank,
    unsigned int first,
    unsigned int parts_count,
    unsigned int B,
    unsigned int rows,
    unsigned int row,
    unsigned int vocab) {
    atlas_pdl_enter();
    __shared__ float sv1[DSV41_MARKOV_WARPS], sv2[DSV41_MARKOV_WARPS];
    __shared__ unsigned int st1[DSV41_MARKOV_WARPS], st2[DSV41_MARKOV_WARPS];
    __shared__ float s_from[8][256];
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const unsigned int b0 = blockIdx.y * 8u;
    if (b0 >= B) return;
    const unsigned int b_cnt = (B - b0 < 8u) ? (B - b0) : 8u;
    const bool live = 8u * lane < rank;

    // Resolve `last` for all `b_cnt <= 8` sequences in this tile & load their embeddings into SMEM.
    for (unsigned int bi = 0u; bi < b_cnt; ++bi) {
        const unsigned int b = b0 + bi;
        unsigned int last = tokens_ptr ? tokens_ptr[b] : 0u;
        if (before) {
            float bv1 = -1e38f, bv2 = -1e38f;
            unsigned int bt1 = DSV41_NO_TOKEN;
            for (unsigned int p = t; p < parts_count; p += DSV41_MARKOV_THREADS) {
                const unsigned int slot = p * B + b;
                dsv41_markov_merge_top2(
                    bv1, bt1, bv2,
                    __uint_as_float(before[4u * slot + 0u]),
                    before[4u * slot + 1u],
                    __uint_as_float(before[4u * slot + 2u]));
            }
            dsv41_markov_warp_top2(bv1, bt1, bv2);
            dsv41_markov_block_top2(bv1, bt1, bv2, sv1, st1, sv2);
            last = bt1;
            if (blockIdx.x == 0u && t == 0u && row > 0u) {
                const unsigned int prev_slot = b * rows + (row - 1u);
                if (chosen) chosen[prev_slot] = last;
                if (margins) margins[prev_slot] = dsv41_margin_from_top2(bv1, bt1, bv2);
            }
        }
        if (warp == 0u && live) {
            float tmp[8];
            dsv41_markov_eight(embed + (size_t)(last < vocab ? last : 0u) * rank + 8u * lane, tmp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_from[bi][8u * lane + (unsigned int)j] = tmp[j];
            }
        }
        if (before && bi + 1u < b_cnt) __syncthreads();
    }
    __syncthreads();

    float v1[8], v2[8];
    unsigned int t1[8], t2[8];
    #pragma unroll
    for (unsigned int bi = 0u; bi < 8u; ++bi) {
        v1[bi] = -1e38f;
        v2[bi] = -1e38f;
        t1[bi] = DSV41_NO_TOKEN;
        t2[bi] = DSV41_NO_TOKEN;
    }

    const unsigned int base = blockIdx.x * DSV41_MARKOV_THREADS + (t & ~31u);
    const unsigned int sb_r = rank >> 5;
    const unsigned int sf_col = lane >> 2;
    for (unsigned int v = base; v < base + 32u && v < n; ++v) {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
        if (live) {
            const uint2 w = *reinterpret_cast<const uint2*>(head_q + (size_t)v * rank + 8u * lane);
            const float sf = __uint_as_float((unsigned int)head_sf[(size_t)v * sb_r + sf_col] << 23);
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x >> 16), __NV_E4M3);
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y & 0xFFFFu), __NV_E4M3);
            const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(__half2(h0));
            const float2 f1 = __half22float2(__half2(h1));
            const float2 f2 = __half22float2(__half2(h2));
            const float2 f3 = __half22float2(__half2(h3));
            w0 = sf * f0.x; w1 = sf * f0.y; w2 = sf * f1.x; w3 = sf * f1.y;
            w4 = sf * f2.x; w5 = sf * f2.y; w6 = sf * f3.x; w7 = sf * f3.y;
        }
        const unsigned int tok = first + v;
        #pragma unroll
        for (unsigned int bi = 0u; bi < 8u; ++bi) {
            if (bi >= b_cnt) break;
            float gain = 0.0f;
            if (live) {
                const float* fr = &s_from[bi][8u * lane];
                gain = fmaf(fr[0], w0, fmaf(fr[1], w1, fmaf(fr[2], w2, fmaf(fr[3], w3,
                       fmaf(fr[4], w4, fmaf(fr[5], w5, fmaf(fr[6], w6, fr[7] * w7)))))));
            }
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) {
                gain += __shfl_xor_sync(0xffffffffu, gain, o);
            }
            const float now = logits[(size_t)((b0 + bi) * rows + row) * n + v] + gain;
            if (now == now) {
                if (dsv41_candidate_before(now, tok, v1[bi], t1[bi])) {
                    v2[bi] = v1[bi];
                    t2[bi] = t1[bi];
                    v1[bi] = now;
                    t1[bi] = tok;
                } else if (t2[bi] == DSV41_NO_TOKEN ||
                           dsv41_candidate_before(now, tok, v2[bi], t2[bi])) {
                    v2[bi] = now;
                    t2[bi] = tok;
                }
            }
        }
    }

    for (unsigned int bi = 0u; bi < b_cnt; ++bi) {
        float bv1 = v1[bi], bv2 = v2[bi];
        unsigned int bt1 = t1[bi], bt2 = t2[bi];
        dsv41_markov_block_top2_tok(bv1, bt1, bv2, bt2, sv1, st1, sv2, st2);
        if (t == 0u) {
            const size_t out_idx = (size_t)(b0 + bi) * gridDim.x + blockIdx.x;
            mine[4u * out_idx + 0u] = __float_as_uint(bv1);
            mine[4u * out_idx + 1u] = bt1;
            mine[4u * out_idx + 2u] = __float_as_uint(bv2);
            mine[4u * out_idx + 3u] = bt2;
        }
        if (bi + 1u < b_cnt) __syncthreads();
    }
}

// Batched reduction of `count` 16-byte top-2 block winners per sequence `b` -> `[B]` 16-byte winners,
// with optional Dual-Exact BF16 Top-K (`rescore_k <= 16`) rescore against `bf16_head` + `markov_head`.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_reduce_batch_top2(
    const unsigned int* __restrict__ candidates,
    unsigned int* __restrict__ winner,
    unsigned int count,
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ bf16_head,
    const __nv_bfloat16* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    const unsigned int* __restrict__ drafts,
    const unsigned int* __restrict__ tokens_ptr,
    unsigned int rows,
    unsigned int row,
    unsigned int first,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int rank,
    unsigned int vocab,
    unsigned int rescore_k) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.y;
    const unsigned int* cand = candidates + (size_t)b * count * 4u;
    const __nv_bfloat16* normed_row =
        normed ? (normed + (size_t)(b * rows + row) * hidden) : nullptr;
    unsigned int last_tok = 0u;
    if (row == 0u) {
        last_tok = tokens_ptr ? tokens_ptr[b] : 0u;
    } else if (drafts != nullptr) {
        last_tok = drafts[b * rows + (row - 1u)];
    }
    dsv41_markov_reduce_rescore_impl(
        cand, winner + 4u * b, count, normed_row, bf16_head, markov_head, markov_embed,
        last_tok, first, part_n, hidden, rank, vocab, rescore_k);
}

// Close the batched top-2 Markov chain: write `drafts[b * rows + out_row]` and `margins[b * rows + out_row]`.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_close_batch_top2(
    const unsigned int* __restrict__ before,
    unsigned int* __restrict__ drafts,
    float* __restrict__ margins,
    unsigned int parts_count,
    unsigned int B,
    unsigned int rows,
    unsigned int out_row) {
    atlas_pdl_enter();
    __shared__ float sv1[DSV41_MARKOV_WARPS], sv2[DSV41_MARKOV_WARPS];
    __shared__ unsigned int st1[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x;
    const unsigned int b = blockIdx.y;
    float bv1 = -1e38f, bv2 = -1e38f;
    unsigned int bt1 = DSV41_NO_TOKEN;
    for (unsigned int p = t; p < parts_count; p += DSV41_MARKOV_THREADS) {
        const unsigned int slot = p * B + b;
        dsv41_markov_merge_top2(
            bv1, bt1, bv2,
            __uint_as_float(before[4u * slot + 0u]),
            before[4u * slot + 1u],
            __uint_as_float(before[4u * slot + 2u]));
    }
    dsv41_markov_warp_top2(bv1, bt1, bv2);
    dsv41_markov_block_top2(bv1, bt1, bv2, sv1, st1, sv2);
    if (t == 0u) {
        const unsigned int dst = b * rows + out_row;
        drafts[dst] = bt1;
        if (margins) margins[dst] = dsv41_margin_from_top2(bv1, bt1, bv2);
    }
}

#define DSV41_MARKOV_LOCAL_K 32u

// Extract top-32 base-logit candidates `(val_bits, global_tok)` per row from
// this rank's shard `logits [total_rows, n]` (FP32) into `out_cands [total_rows, 32]`.
// Grid: (total_rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_markov_topk_local(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_cands,
    unsigned int n,
    unsigned int first,
    unsigned int total_rows) {
    atlas_pdl_enter();
    const unsigned int row = blockIdx.x;
    if (row >= total_rows) return;
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const float* rl = logits + (size_t)row * n;

    // Pass 1: per-thread top-4 in registers -> 1024 shared candidates/CTA.
    float bv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    unsigned int bt[4] = {DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN};
    for (unsigned int v = t; v < n; v += 256u) {
        const float x = rl[v];
        if (x == x && dsv41_candidate_before(x, first + v, bv[3], bt[3])) {
            unsigned int tok = first + v;
            if (dsv41_candidate_before(x, tok, bv[0], bt[0])) {
                bv[3] = bv[2]; bt[3] = bt[2];
                bv[2] = bv[1]; bt[2] = bt[1];
                bv[1] = bv[0]; bt[1] = bt[0];
                bv[0] = x;     bt[0] = tok;
            } else if (dsv41_candidate_before(x, tok, bv[1], bt[1])) {
                bv[3] = bv[2]; bt[3] = bt[2];
                bv[2] = bv[1]; bt[2] = bt[1];
                bv[1] = x;     bt[1] = tok;
            } else if (dsv41_candidate_before(x, tok, bv[2], bt[2])) {
                bv[3] = bv[2]; bt[3] = bt[2];
                bv[2] = x;     bt[2] = tok;
            } else {
                bv[3] = x;     bt[3] = tok;
            }
        }
    }
    __shared__ float sv[1024];
    __shared__ unsigned int st[1024];
    #pragma unroll
    for (unsigned int j = 0u; j < 4u; ++j) {
        sv[j * 256u + t] = bv[j];
        st[j * 256u + t] = bt[j];
    }
    __syncthreads();

    __shared__ float wv[8];
    __shared__ unsigned int wt[8];
    __shared__ unsigned int wi[8];
    unsigned int* dst = out_cands + (size_t)row * DSV41_MARKOV_LOCAL_K * 2u;
    for (unsigned int k = 0u; k < DSV41_MARKOV_LOCAL_K; ++k) {
        float best_v = -1e38f;
        unsigned int best_t = DSV41_NO_TOKEN;
        unsigned int best_i = 0u;
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            const unsigned int idx = j * 256u + t;
            const float v = sv[idx];
            const unsigned int tok = st[idx];
            if (tok != DSV41_NO_TOKEN && dsv41_candidate_before(v, tok, best_v, best_t)) {
                best_v = v;
                best_t = tok;
                best_i = idx;
            }
        }
        #pragma unroll
        for (unsigned int o = 16u; o > 0u; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const unsigned int ot = __shfl_xor_sync(0xffffffffu, best_t, o);
            const unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, best_v, best_t)) {
                best_v = ov; best_t = ot; best_i = oi;
            }
        }
        if (lane == 0u) { wv[warp] = best_v; wt[warp] = best_t; wi[warp] = best_i; }
        __syncthreads();
        if (warp == 0u) {
            float fv = lane < 8u ? wv[lane] : -1e38f;
            unsigned int ft = lane < 8u ? wt[lane] : DSV41_NO_TOKEN;
            unsigned int fi = lane < 8u ? wi[lane] : 0u;
            #pragma unroll
            for (unsigned int o = 4u; o > 0u; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, fv, o);
                const unsigned int ot = __shfl_xor_sync(0xffffffffu, ft, o);
                const unsigned int oi = __shfl_xor_sync(0xffffffffu, fi, o);
                if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, fv, ft)) {
                    fv = ov; ft = ot; fi = oi;
                }
            }
            if (lane == 0u) {
                dst[2u * k] = __float_as_uint(fv);
                dst[2u * k + 1u] = ft;
                if (ft != DSV41_NO_TOKEN) {
                    sv[fi] = -1e38f;
                    st[fi] = DSV41_NO_TOKEN;
                }
            }
        }
        __syncthreads();
    }
}

// Run the entire `rows`-step Markov chain locally inside 1 CTA per sequence
// from gathered `[PARTS, B * rows, 32]` base-logit candidates (128 global
// candidates/row), eliminating `rows - 1` serial RDMA gathers and full-vocab
// Markov head sweeps! Grid: (B, 1, 1), Block: 256 (8 warps = 16 cands/warp).
extern "C" __global__ void __launch_bounds__(256) dsv41_markov_chain_local(
    const unsigned int* __restrict__ cands,
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ tokens_ptr,
    unsigned int* __restrict__ drafts,
    unsigned int parts_count,
    unsigned int B,
    unsigned int rows,
    unsigned int rank,
    unsigned int vocab,
    unsigned int first_token) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= B) return;
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const bool live = 8u * lane < rank;
    const unsigned int total_rows = B * rows;
    const unsigned int total_cands = parts_count * DSV41_MARKOV_LOCAL_K;
    __shared__ float values[8];
    __shared__ unsigned int tokens[8];
    __shared__ unsigned int chosen_shared;

    unsigned int last = tokens_ptr ? tokens_ptr[b] : first_token;
    for (unsigned int row = 0u; row < rows; ++row) {
        float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (live && last < vocab) {
            dsv41_markov_eight(embed + (size_t)last * rank + 8u * lane, from);
        }
        float best_v = -1e38f;
        unsigned int best_t = DSV41_NO_TOKEN;
        const size_t row_g = (size_t)(b * rows + row);
        for (unsigned int c = warp; c < total_cands; c += 8u) {
            const unsigned int p = c / DSV41_MARKOV_LOCAL_K;
            const unsigned int s = c % DSV41_MARKOV_LOCAL_K;
            const size_t idx = ((size_t)p * total_rows + row_g) * DSV41_MARKOV_LOCAL_K + s;
            const float base_v = __uint_as_float(cands[2u * idx]);
            const unsigned int tok = cands[2u * idx + 1u];
            if (tok < vocab) {
                float gain = 0.0f;
                if (live) {
                    float hv[8];
                    dsv41_markov_eight(head + (size_t)tok * rank + 8u * lane, hv);
                    gain = (from[0] * hv[0] + from[1] * hv[1]) +
                           (from[2] * hv[2] + from[3] * hv[3]) +
                           (from[4] * hv[4] + from[5] * hv[5]) +
                           (from[6] * hv[6] + from[7] * hv[7]);
                }
                #pragma unroll
                for (unsigned int o = 16u; o > 0u; o >>= 1) {
                    gain += __shfl_xor_sync(0xffffffffu, gain, o);
                }
                const float now = base_v + gain;
                if (now == now && dsv41_candidate_before(now, tok, best_v, best_t)) {
                    best_v = now;
                    best_t = tok;
                }
            }
        }
        if (lane == 0u) {
            values[warp] = best_v;
            tokens[warp] = best_t;
        }
        __syncthreads();
        if (warp == 0u) {
            float fv = lane < 8u ? values[lane] : -1e38f;
            unsigned int ft = lane < 8u ? tokens[lane] : DSV41_NO_TOKEN;
            #pragma unroll
            for (unsigned int o = 4u; o > 0u; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, fv, o);
                const unsigned int ot = __shfl_xor_sync(0xffffffffu, ft, o);
                if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, fv, ft)) {
                    fv = ov; ft = ot;
                }
            }
            if (lane == 0u) {
                chosen_shared = ft;
                drafts[row_g] = ft;
            }
        }
        __syncthreads();
        last = chosen_shared;
    }
}

// ---------------------------------------------------------------------------
// Exact full-vocab Top-4 + Softmax Markov step for Dynamic Speculative Trees.
// Output record per (parent, block): 10 u32 words (40 bytes):
//   [0..7]: top-4 (float_bits, token_id) descending by dsv41_candidate_before
//   [8]:    max_logit (float_bits)
//   [9]:    sum_exp   (float_bits) = sum_v exp(logit[v] - max_logit)
// ---------------------------------------------------------------------------
#define DSV41_TREE_K 4u
#define DSV41_TREE_REC_U32 10u

static __device__ __forceinline__ void dsv41_tree_insert4(
    float (&tv)[DSV41_TREE_K], unsigned int (&tt)[DSV41_TREE_K], float v, unsigned int tok) {
    if (tok == DSV41_NO_TOKEN || !(v == v)) return;
    if (!dsv41_candidate_before(v, tok, tv[DSV41_TREE_K - 1u], tt[DSV41_TREE_K - 1u])) return;
    tv[DSV41_TREE_K - 1u] = v;
    tt[DSV41_TREE_K - 1u] = tok;
    #pragma unroll
    for (int i = DSV41_TREE_K - 1; i > 0; --i) {
        if (dsv41_candidate_before(tv[i], tt[i], tv[i - 1], tt[i - 1])) {
            const float sv = tv[i - 1]; tv[i - 1] = tv[i]; tv[i] = sv;
            const unsigned int st = tt[i - 1]; tt[i - 1] = tt[i]; tt[i] = st;
        }
    }
}

static __device__ __forceinline__ void dsv41_tree_merge_lse(
    float& ma, float& sa, float mb, float sb) {
    if (sb == 0.0f) return;
    if (sa == 0.0f) { ma = mb; sa = sb; return; }
    if (mb > ma) {
        sa = sa * __expf(ma - mb) + sb;
        ma = mb;
    } else {
        sa += sb * __expf(mb - ma);
    }
}

// Batched full-vocab FP8 Markov top-4 + logsumexp for `P` parents at draft `row`.
// `logits`: `[n]` FP32 for `row`; `parents`: `[P]` u32 parent token ids;
// `mine`: `[P, gridDim.x, 10]` u32 output records.
// Grid: (ceil(n / 256), P, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_tree_fp8(
    const float* __restrict__ logits,
    const unsigned char* __restrict__ head_q,
    const unsigned char* __restrict__ head_sf,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ parents,
    unsigned int* __restrict__ mine,
    unsigned int n,
    unsigned int rank,
    unsigned int first,
    unsigned int vocab) {
    atlas_pdl_enter();
    __shared__ float s_tv[DSV41_MARKOV_WARPS * DSV41_TREE_K];
    __shared__ unsigned int s_tt[DSV41_MARKOV_WARPS * DSV41_TREE_K];
    __shared__ float s_max[DSV41_MARKOV_WARPS];
    __shared__ float s_sum[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const unsigned int p = blockIdx.y;
    const unsigned int last = parents[p];
    const bool live = 8u * lane < rank;
    float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (live) dsv41_markov_eight(embed + (size_t)(last < vocab ? last : 0u) * rank + 8u * lane, from);

    float tv[DSV41_TREE_K] = {-1e38f, -1e38f, -1e38f, -1e38f};
    unsigned int tt[DSV41_TREE_K] = {
        DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN
    };
    float w_max = -1e38f, w_sum = 0.0f;

    const unsigned int base = blockIdx.x * DSV41_MARKOV_THREADS + (t & ~31u);
    const unsigned int sb_r = rank >> 5;
    const unsigned int sf_col = lane >> 2;
    for (unsigned int v = base; v < base + 32u && v < n; ++v) {
        float gain = 0.0f;
        if (live) {
            const uint2 w = *reinterpret_cast<const uint2*>(head_q + (size_t)v * rank + 8u * lane);
            const float sf = __uint_as_float((unsigned int)head_sf[(size_t)v * sb_r + sf_col] << 23);
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.x >> 16), __NV_E4M3);
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y & 0xFFFFu), __NV_E4M3);
            const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w.y >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(__half2(h0));
            const float2 f1 = __half22float2(__half2(h1));
            const float2 f2 = __half22float2(__half2(h2));
            const float2 f3 = __half22float2(__half2(h3));
            gain = sf * (from[0] * f0.x + from[1] * f0.y + from[2] * f1.x + from[3] * f1.y +
                         from[4] * f2.x + from[5] * f2.y + from[6] * f3.x + from[7] * f3.y);
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) gain += __shfl_xor_sync(0xffffffffu, gain, o);
        const float now = logits[v] + gain;
        if (lane == 0u && now == now) {
            dsv41_tree_insert4(tv, tt, now, first + v);
            dsv41_tree_merge_lse(w_max, w_sum, now, 1.0f);
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
            s_tv[warp * DSV41_TREE_K + k] = tv[k];
            s_tt[warp * DSV41_TREE_K + k] = tt[k];
        }
        s_max[warp] = w_max;
        s_sum[warp] = w_sum;
    }
    __syncthreads();
    if (warp == 0u) {
        // 32 lanes hold the 8 * 4 = 32 warp candidates; select block top-4.
        float cv = s_tv[lane];
        unsigned int ct = s_tt[lane];
        unsigned int* out = mine + ((size_t)p * gridDim.x + blockIdx.x) * DSV41_TREE_REC_U32;
        #pragma unroll
        for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
            float bv = cv;
            unsigned int bt = ct;
            unsigned int bi = lane;
            #pragma unroll
            for (unsigned int o = 16u; o > 0u; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const unsigned int ot = __shfl_xor_sync(0xffffffffu, bt, o);
                const unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, bv, bt)) {
                    bv = ov; bt = ot; bi = oi;
                }
            }
            if (lane == 0u) {
                out[2u * k] = __float_as_uint(bv);
                out[2u * k + 1u] = bt;
            }
            if (lane == bi) {
                cv = -1e38f;
                ct = DSV41_NO_TOKEN;
            }
        }
        if (lane == 0u) {
            float bm = -1e38f, bs = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < DSV41_MARKOV_WARPS; ++w) {
                dsv41_tree_merge_lse(bm, bs, s_max[w], s_sum[w]);
            }
            out[8] = __float_as_uint(bm);
            out[9] = __float_as_uint(bs);
        }
    }
}

// Reduce `count` block top-4 + logsumexp records per parent `p = blockIdx.y`
// into 1 rank-local 40-byte record in `winner[p * 10]`, with optional Dual-Exact
// BF16 Top-K (`rescore_k <= 16`) rescore of the top candidates + exact LSE update.
// Grid: (1, P, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(DSV41_MARKOV_THREADS) dsv41_markov_tree_reduce(
    const unsigned int* __restrict__ candidates,
    unsigned int* __restrict__ winner,
    unsigned int count,
    const __nv_bfloat16* __restrict__ normed_row,
    const __nv_bfloat16* __restrict__ bf16_head,
    const __nv_bfloat16* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    const unsigned int* __restrict__ parents,
    unsigned int first,
    unsigned int part_n,
    unsigned int hidden,
    unsigned int rank,
    unsigned int vocab,
    unsigned int rescore_k) {
    atlas_pdl_enter();
    __shared__ float s_tv[DSV41_MARKOV_WARPS * DSV41_TREE_K];
    __shared__ unsigned int s_tt[DSV41_MARKOV_WARPS * DSV41_TREE_K];
    __shared__ float s_max[DSV41_MARKOV_WARPS];
    __shared__ float s_sum[DSV41_MARKOV_WARPS];
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const unsigned int p = blockIdx.y;
    const unsigned int* cand = candidates + (size_t)p * count * DSV41_TREE_REC_U32;
    if (lane == 0u) {
        float tv[DSV41_TREE_K] = {-1e38f, -1e38f, -1e38f, -1e38f};
        unsigned int tt[DSV41_TREE_K] = {
            DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN
        };
        float wm = -1e38f, ws = 0.0f;
        for (unsigned int i = warp; i < count; i += DSV41_MARKOV_WARPS) {
            const unsigned int* r = cand + (size_t)i * DSV41_TREE_REC_U32;
            #pragma unroll
            for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
                dsv41_tree_insert4(tv, tt, __uint_as_float(r[2u * k]), r[2u * k + 1u]);
            }
            dsv41_tree_merge_lse(wm, ws, __uint_as_float(r[8]), __uint_as_float(r[9]));
        }
        #pragma unroll
        for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
            s_tv[warp * DSV41_TREE_K + k] = tv[k];
            s_tt[warp * DSV41_TREE_K + k] = tt[k];
        }
        s_max[warp] = wm;
        s_sum[warp] = ws;
    }
    __syncthreads();
    const bool do_rescore = bf16_head != nullptr && normed_row != nullptr && parents != nullptr &&
                            rescore_k > 0u && hidden <= 5120u && rank <= 256u;
    if (!do_rescore) {
        if (warp == 0u) {
            float cv = s_tv[lane];
            unsigned int ct = s_tt[lane];
            unsigned int* out = winner + (size_t)p * DSV41_TREE_REC_U32;
            #pragma unroll
            for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
                float bv = cv;
                unsigned int bt = ct;
                unsigned int bi = lane;
                #pragma unroll
                for (unsigned int o = 16u; o > 0u; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const unsigned int ot = __shfl_xor_sync(0xffffffffu, bt, o);
                    const unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, bv, bt)) {
                        bv = ov; bt = ot; bi = oi;
                    }
                }
                if (lane == 0u) {
                    out[2u * k] = __float_as_uint(bv);
                    out[2u * k + 1u] = bt;
                }
                if (lane == bi) {
                    cv = -1e38f;
                    ct = DSV41_NO_TOKEN;
                }
            }
            if (lane == 0u) {
                float bm = -1e38f, bs = 0.0f;
                #pragma unroll
                for (unsigned int w = 0u; w < DSV41_MARKOV_WARPS; ++w) {
                    dsv41_tree_merge_lse(bm, bs, s_max[w], s_sum[w]);
                }
                out[8] = __float_as_uint(bm);
                out[9] = __float_as_uint(bs);
            }
        }
        return;
    }

    __shared__ unsigned int top_tok[16];
    __shared__ float top_approx[16];
    __shared__ float top_exact[16];
    __shared__ float s_bm, s_bs;
    __shared__ alignas(16) __nv_bfloat16 s_x[5120];
    __shared__ alignas(16) __nv_bfloat16 s_e[256];
    const unsigned int K = rescore_k < 16u ? rescore_k : 16u;
    if (warp == 0u) {
        float cv = s_tv[lane];
        unsigned int ct = s_tt[lane];
        for (unsigned int k = 0u; k < K; ++k) {
            float bv = cv;
            unsigned int bt = ct;
            unsigned int bi = lane;
            #pragma unroll
            for (unsigned int o = 16u; o > 0u; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const unsigned int ot = __shfl_xor_sync(0xffffffffu, bt, o);
                const unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, bv, bt)) {
                    bv = ov; bt = ot; bi = oi;
                }
            }
            if (lane == 0u) {
                const bool ok = (bt >= first && bt < first + part_n && bv == bv);
                top_tok[k] = ok ? bt : DSV41_NO_TOKEN;
                top_approx[k] = ok ? bv : -1e38f;
            }
            if (lane == bi || ct == bt) {
                cv = -1e38f;
                ct = DSV41_NO_TOKEN;
            }
        }
        if (lane == 0u) {
            float bm = -1e38f, bs = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < DSV41_MARKOV_WARPS; ++w) {
                dsv41_tree_merge_lse(bm, bs, s_max[w], s_sum[w]);
            }
            s_bm = bm;
            s_bs = bs;
        }
    }
    const unsigned int h8 = hidden >> 3;
    const uint4* src_x = reinterpret_cast<const uint4*>(normed_row);
    uint4* dst_x = reinterpret_cast<uint4*>(s_x);
    for (unsigned int d = t; d < h8; d += DSV41_MARKOV_THREADS) {
        dst_x[d] = __ldg(src_x + d);
    }
    const unsigned int par = parents[p];
    const unsigned int safe_par = (par < vocab) ? par : 0u;
    const unsigned int r8 = rank >> 3;
    if (t < r8) {
        reinterpret_cast<uint4*>(s_e)[t] =
            __ldg(reinterpret_cast<const uint4*>(markov_embed + (size_t)safe_par * rank) + t);
    }
    __syncthreads();

    for (unsigned int k = warp; k < K; k += DSV41_MARKOV_WARPS) {
        const unsigned int tok = top_tok[k];
        if (tok != DSV41_NO_TOKEN) {
            const float ex = dsv41_exact_bf16_cand_score(
                s_x, s_e, bf16_head, markov_head, tok - first, hidden, rank, lane);
            if (lane == 0u) top_exact[k] = ex;
        } else if (lane == 0u) {
            top_exact[k] = -1e38f;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        float cv = (lane < K && top_tok[lane] != DSV41_NO_TOKEN) ? top_exact[lane] : -1e38f;
        unsigned int ct = (lane < K) ? top_tok[lane] : DSV41_NO_TOKEN;
        unsigned int* out = winner + (size_t)p * DSV41_TREE_REC_U32;
        #pragma unroll
        for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
            float bv = cv;
            unsigned int bt = ct;
            unsigned int bi = lane;
            #pragma unroll
            for (unsigned int o = 16u; o > 0u; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const unsigned int ot = __shfl_xor_sync(0xffffffffu, bt, o);
                const unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, bv, bt)) {
                    bv = ov; bt = ot; bi = oi;
                }
            }
            if (lane == 0u) {
                out[2u * k] = __float_as_uint(bv);
                out[2u * k + 1u] = bt;
            }
            if (lane == bi) {
                cv = -1e38f;
                ct = DSV41_NO_TOKEN;
            }
        }
        if (lane == 0u) {
            float bm = s_bm;
            float bs = s_bs;
            float new_bm = bm;
            for (unsigned int k = 0u; k < K; ++k) {
                if (top_tok[k] != DSV41_NO_TOKEN && top_exact[k] > new_bm) {
                    new_bm = top_exact[k];
                }
            }
            if (bm > -1e37f) {
                float scaled = bs * expf(bm - new_bm);
                for (unsigned int k = 0u; k < K; ++k) {
                    if (top_tok[k] != DSV41_NO_TOKEN) {
                        scaled += expf(top_exact[k] - new_bm) - expf(top_approx[k] - new_bm);
                    }
                }
                bs = fmaxf(scaled, 1e-12f);
                bm = new_bm;
            }
            out[8] = __float_as_uint(bm);
            out[9] = __float_as_uint(bs);
        }
    }
}

// 1-CTA GPU-resident single-sequence Speculative Tree + Linear Escape builder
// from ONE gathered `[parts_count, rows, 32]` base-logit candidate table.
// Eliminates `rows - 1` RDMA gathers and ALL intermediate GPU->CPU stream syncs
// inside `tree_head_graphs`.
// Output `tree_out` (`4 + 64 * 4` u32 words = 1040 B):
//   [0]: is_linear (1 if depth-0 top-1 >= escape_p0 -> linear chain in `drafts[0..rows]`)
//   [1]: node_count (1..=64)
//   [4 + i*4 + 0..3]: (token, parent_u32, depth, path_prob_f32_bits)
// Grid: (1, 1, 1), Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256) dsv41_markov_tree_local(
    const unsigned int* __restrict__ cands,
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ embed,
    const unsigned int* __restrict__ root_tok_ptr,
    unsigned int* __restrict__ drafts,
    unsigned int* __restrict__ tree_out,
    unsigned int parts_count,
    unsigned int rows,
    unsigned int rank,
    unsigned int vocab,
    float escape_p0) {
    atlas_pdl_enter();
    constexpr unsigned int MAX_NODES = 64u;
    constexpr unsigned int MAX_P = 4u;
    const unsigned int t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const bool live = 8u * lane < rank;
    const unsigned int total_cands = parts_count * DSV41_MARKOV_LOCAL_K;

    __shared__ unsigned int s_tok[MAX_NODES];
    __shared__ int s_par[MAX_NODES];
    __shared__ unsigned int s_dep[MAX_NODES];
    __shared__ float s_prob[MAX_NODES];
    __shared__ unsigned int s_frontier[MAX_P];
    __shared__ unsigned int s_frontier_cnt;
    __shared__ unsigned int s_node_cnt;
    __shared__ unsigned int s_linear_mode;
    __shared__ unsigned int s_last_tok;

    __shared__ float s_tv[DSV41_MARKOV_WARPS * DSV41_TREE_K];
    __shared__ unsigned int s_tt[DSV41_MARKOV_WARPS * DSV41_TREE_K];
    __shared__ float s_max[DSV41_MARKOV_WARPS];
    __shared__ float s_sum[DSV41_MARKOV_WARPS];
    __shared__ float s_wv[DSV41_MARKOV_WARPS];
    __shared__ unsigned int s_wt[DSV41_MARKOV_WARPS];
    __shared__ float s_nc_prob[MAX_P * DSV41_TREE_K];
    __shared__ unsigned int s_nc_idx[MAX_P * DSV41_TREE_K];
    __shared__ unsigned int s_nc_cnt;

    if (t == 0u) {
        const unsigned int root_tok = *root_tok_ptr;
        s_tok[0] = root_tok;
        s_par[0] = -1;
        s_dep[0] = 0u;
        s_prob[0] = 1.0f;
        s_frontier[0] = 0u;
        s_frontier_cnt = 1u;
        s_node_cnt = 1u;
        s_linear_mode = 0u;
        s_last_tok = root_tok;
        for (unsigned int r = 0u; r < rows; ++r) {
            drafts[r] = DSV41_NO_TOKEN;
        }
    }
    __syncthreads();

    for (unsigned int d = 0u; d < rows; ++d) {
        if (s_linear_mode != 0u) {
            const unsigned int last = s_last_tok;
            float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (live && last < vocab) {
                dsv41_markov_eight(embed + (size_t)last * rank + 8u * lane, from);
            }
            float best_v = -1e38f;
            unsigned int best_t = DSV41_NO_TOKEN;
            for (unsigned int c = warp; c < total_cands; c += 8u) {
                const unsigned int p = c / DSV41_MARKOV_LOCAL_K;
                const unsigned int s = c & (DSV41_MARKOV_LOCAL_K - 1u);
                const size_t idx = ((size_t)p * rows + d) * DSV41_MARKOV_LOCAL_K + s;
                const float base_v = __uint_as_float(cands[2u * idx]);
                const unsigned int tok = cands[2u * idx + 1u];
                if (tok < vocab) {
                    float gain = 0.0f;
                    if (live) {
                        float hv[8];
                        dsv41_markov_eight(head + (size_t)tok * rank + 8u * lane, hv);
                        gain = (from[0] * hv[0] + from[1] * hv[1]) +
                               (from[2] * hv[2] + from[3] * hv[3]) +
                               (from[4] * hv[4] + from[5] * hv[5]) +
                               (from[6] * hv[6] + from[7] * hv[7]);
                    }
                    #pragma unroll
                    for (unsigned int o = 16u; o > 0u; o >>= 1) {
                        gain += __shfl_xor_sync(0xffffffffu, gain, o);
                    }
                    const float now = base_v + gain;
                    if (now == now && dsv41_candidate_before(now, tok, best_v, best_t)) {
                        best_v = now;
                        best_t = tok;
                    }
                }
            }
            if (lane == 0u) {
                s_wv[warp] = best_v;
                s_wt[warp] = best_t;
            }
            __syncthreads();
            if (warp == 0u) {
                float fv = lane < 8u ? s_wv[lane] : -1e38f;
                unsigned int ft = lane < 8u ? s_wt[lane] : DSV41_NO_TOKEN;
                #pragma unroll
                for (unsigned int o = 4u; o > 0u; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, fv, o);
                    const unsigned int ot = __shfl_xor_sync(0xffffffffu, ft, o);
                    if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, fv, ft)) {
                        fv = ov;
                        ft = ot;
                    }
                }
                if (lane == 0u) {
                    drafts[d] = ft;
                    s_last_tok = ft;
                }
            }
            __syncthreads();
            continue;
        }

        const unsigned int p_cnt = s_frontier_cnt;
        if (p_cnt == 0u) break;
        if (t == 0u) s_nc_cnt = 0u;
        __syncthreads();

        for (unsigned int pi = 0u; pi < p_cnt; ++pi) {
            const unsigned int parent_idx = s_frontier[pi];
            const unsigned int parent_tok = s_tok[parent_idx];
            const float p_prob = s_prob[parent_idx];
            float from[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (live && parent_tok < vocab) {
                dsv41_markov_eight(embed + (size_t)parent_tok * rank + 8u * lane, from);
            }
            float tv[DSV41_TREE_K] = {-1e38f, -1e38f, -1e38f, -1e38f};
            unsigned int tt[DSV41_TREE_K] = {
                DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN, DSV41_NO_TOKEN
            };
            float w_max = -1e38f, w_sum = 0.0f;
            for (unsigned int c = warp; c < total_cands; c += 8u) {
                const unsigned int p = c / DSV41_MARKOV_LOCAL_K;
                const unsigned int s = c & (DSV41_MARKOV_LOCAL_K - 1u);
                const size_t idx = ((size_t)p * rows + d) * DSV41_MARKOV_LOCAL_K + s;
                const float base_v = __uint_as_float(cands[2u * idx]);
                const unsigned int tok = cands[2u * idx + 1u];
                if (tok < vocab) {
                    float gain = 0.0f;
                    if (live) {
                        float hv[8];
                        dsv41_markov_eight(head + (size_t)tok * rank + 8u * lane, hv);
                        gain = (from[0] * hv[0] + from[1] * hv[1]) +
                               (from[2] * hv[2] + from[3] * hv[3]) +
                               (from[4] * hv[4] + from[5] * hv[5]) +
                               (from[6] * hv[6] + from[7] * hv[7]);
                    }
                    #pragma unroll
                    for (unsigned int o = 16u; o > 0u; o >>= 1) {
                        gain += __shfl_xor_sync(0xffffffffu, gain, o);
                    }
                    const float now = base_v + gain;
                    if (lane == 0u && now == now) {
                        dsv41_tree_insert4(tv, tt, now, tok);
                        dsv41_tree_merge_lse(w_max, w_sum, now, 1.0f);
                    }
                }
            }
            if (lane == 0u) {
                #pragma unroll
                for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
                    s_tv[warp * DSV41_TREE_K + k] = tv[k];
                    s_tt[warp * DSV41_TREE_K + k] = tt[k];
                }
                s_max[warp] = w_max;
                s_sum[warp] = w_sum;
            }
            __syncthreads();
            if (warp == 0u) {
                float cv = s_tv[lane];
                unsigned int ct = s_tt[lane];
                float top_v[DSV41_TREE_K];
                unsigned int top_t[DSV41_TREE_K];
                #pragma unroll
                for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
                    float bv = cv;
                    unsigned int bt = ct;
                    unsigned int bi = lane;
                    #pragma unroll
                    for (unsigned int o = 16u; o > 0u; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const unsigned int ot = __shfl_xor_sync(0xffffffffu, bt, o);
                        const unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (ot != DSV41_NO_TOKEN && dsv41_candidate_before(ov, ot, bv, bt)) {
                            bv = ov; bt = ot; bi = oi;
                        }
                    }
                    top_v[k] = bv;
                    top_t[k] = bt;
                    if (lane == bi) {
                        cv = -1e38f;
                        ct = DSV41_NO_TOKEN;
                    }
                }
                if (lane == 0u) {
                    float bm = -1e38f, bs = 0.0f;
                    #pragma unroll
                    for (unsigned int w = 0u; w < DSV41_MARKOV_WARPS; ++w) {
                        dsv41_tree_merge_lse(bm, bs, s_max[w], s_sum[w]);
                    }
                    float step_p[DSV41_TREE_K] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float sum_p = 0.0f;
                    if (bs > 0.0f && isfinite(bs) && isfinite(bm)) {
                        #pragma unroll
                        for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
                            if (top_t[k] != DSV41_NO_TOKEN) {
                                float pk = __expf(top_v[k] - bm) / bs;
                                pk = fminf(fmaxf(pk, 0.0f), 1.0f);
                                step_p[k] = pk;
                                sum_p += pk;
                            }
                        }
                        if (sum_p > 1.0f) {
                            const float inv_sp = 1.0f / sum_p;
                            #pragma unroll
                            for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) step_p[k] *= inv_sp;
                        }
                    } else if (top_t[0] != DSV41_NO_TOKEN) {
                        step_p[0] = 1.0f;
                    }
                    if (d == 0u && pi == 0u && top_t[0] != DSV41_NO_TOKEN && step_p[0] >= escape_p0) {
                        drafts[0] = top_t[0];
                        s_last_tok = top_t[0];
                        s_linear_mode = 1u;
                    } else {
                        if (pi == 0u && top_t[0] != DSV41_NO_TOKEN) {
                            drafts[d] = top_t[0];
                        }
                        #pragma unroll
                        for (unsigned int k = 0u; k < DSV41_TREE_K; ++k) {
                            if (top_t[k] == DSV41_NO_TOKEN) break;
                            const float c_prob = p_prob * step_p[k];
                            if ((k == 0u || c_prob >= 0.03f) && s_node_cnt < MAX_NODES) {
                                const unsigned int c_idx = s_node_cnt++;
                                s_tok[c_idx] = top_t[k];
                                s_par[c_idx] = (int)parent_idx;
                                s_dep[c_idx] = d + 1u;
                                s_prob[c_idx] = c_prob;
                                if ((c_prob >= 0.04f || (pi == 0u && k == 0u && c_prob >= 0.025f))
                                    && s_nc_cnt < MAX_P * DSV41_TREE_K) {
                                    const unsigned int nci = s_nc_cnt++;
                                    s_nc_prob[nci] = c_prob;
                                    s_nc_idx[nci] = c_idx;
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_linear_mode != 0u) break;
        }
        if (s_linear_mode != 0u) continue;

        if (t == 0u) {
            const unsigned int nc = s_nc_cnt;
            for (unsigned int i = 1u; i < nc; ++i) {
                const float kp = s_nc_prob[i];
                const unsigned int ki = s_nc_idx[i];
                int j = (int)i - 1;
                while (j >= 0 && (s_nc_prob[j] < kp || (s_nc_prob[j] == kp && s_nc_idx[j] > ki))) {
                    s_nc_prob[j + 1] = s_nc_prob[j];
                    s_nc_idx[j + 1] = s_nc_idx[j];
                    --j;
                }
                s_nc_prob[j + 1] = kp;
                s_nc_idx[j + 1] = ki;
            }
            const float front0_prob = s_prob[s_frontier[0]];
            unsigned int expand = 1u;
            if (nc >= 2u && s_nc_prob[0] < 0.85f * front0_prob) {
                expand = MAX_P;
            } else if (nc >= 2u && s_nc_prob[1] >= 0.06f) {
                expand = 2u;
            }
            if (expand > nc) expand = nc;
            if (d >= 1u && (expand == 0u || s_nc_prob[0] < 0.05f)) {
                expand = 0u;
            }
            s_frontier_cnt = expand;
            for (unsigned int i = 0u; i < expand; ++i) {
                s_frontier[i] = s_nc_idx[i];
            }
        }
        __syncthreads();
    }

    if (t == 0u) {
        tree_out[0] = s_linear_mode;
        tree_out[1] = s_node_cnt;
        tree_out[2] = 0u;
        tree_out[3] = 0u;
    }
    if (t < s_node_cnt) {
        tree_out[4u + t * 4u + 0u] = s_tok[t];
        tree_out[4u + t * 4u + 1u] = (unsigned int)s_par[t];
        tree_out[4u + t * 4u + 2u] = s_dep[t];
        tree_out[4u + t * 4u + 3u] = __float_as_uint(s_prob[t]);
    }
}
