// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash Hyper-Connections: the residual stream is `hc` copies,
// BF16, and every sublayer sits between a collapse to one vector and an
// expansion back. The reference is `Block.hc_mixes / hc_pre / hc_post` in the
// release's `inference/model.py` and `hc_split_sinkhorn` in its `kernel.py`.
//
// V4.1 differs from DeepSeek-V4 in which coefficients a collapse uses: a
// sublayer is collapsed with the `pre` the sublayer BEFORE it computed
// (attention with the previous block's FFN site, the FFN with this block's
// attention site, the head with the last FFN site), and layer 0's attention
// with the one-hot (1, 0, 0, 0). So the mix, the collapse and the expansion
// are separate kernels here, and `pre` is handed from site to site.
//
// Layout. A thread owns one value index d of a token, in all its copies; a
// block is 256 consecutive d, so a token is H / 256 blocks and uses that many
// SMs. (One block a token keeps the 2 MB of mix weights on a single SM, which
// is what a token then waits for.) The mix is the one step that sums over
// the stream: a block leaves its share of every sum in `partials`, and one
// small block per token adds the shares in block order. Every sum has an
// order fixed by these two counts, so a token's bytes do not depend on the
// tokens beside it, on the rank, or on which kernel below computed them.
//
// `dsv41_hc_site_sums` + `dsv41_hc_site_finish` are a whole site in two
// launches, for the block that runs a token at a time: the sublayer before
// it into the stream, the mix, the collapse, the sublayer's norm and its FP8
// form. They call the lines of the plain kernels and leave their bytes.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "../../common/mxfp8_act_quant.cuh"
#include "dsv41_common.cuh"

#define DSV41_HC_THREADS 256
#define DSV41_HC_WARPS (DSV41_HC_THREADS / 32)
#define DSV41_HC_MAX 4
// The rows of the mix: pre, post and comb; and, last, the sum of squares.
#define DSV41_MIX_ROWS ((2 + DSV41_HC_MAX) * DSV41_HC_MAX)
#define DSV41_MIX_SUMS (DSV41_MIX_ROWS + 1)

__device__ __forceinline__ float dsv41_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// One value of a collapse: the copies `v` weighted by `pre`.
__device__ __forceinline__ float dsv41_hc_collapse_one(
    const float* pre, const float* v, unsigned int hc) {
    float acc = pre[0] * v[0];
    for (unsigned int j = 1; j < hc; ++j) acc += pre[j] * v[j];
    return acc;
}

// One value of copy `j` of an expansion: the sublayer's `x` by `post`, plus
// the copies `rv` of the stream through column j of `comb`.
__device__ __forceinline__ float dsv41_hc_expand_one(
    const float* comb, const float* rv, float post, float x, unsigned int j, unsigned int hc) {
    float mixed = comb[j] * rv[0];
    for (unsigned int i = 1; i < hc; ++i) mixed += comb[i * hc + j] * rv[i];
    return post * x + mixed;
}

// A block's share of a token's mix sums, into `partial` [DSV41_MIX_SUMS]:
// thread `tid` adds its value index `d` of every copy (`v`, in copy order)
// into the sum of squares and every row's dot product; the warps reduce by
// shuffles, and the warps' sums are added in warp order.
__device__ __forceinline__ void dsv41_hc_block_sums(
    const float* v, const float* hc_fn, float* partial, unsigned int d, unsigned int H,
    unsigned int hc) {
    __shared__ float part[DSV41_HC_WARPS][DSV41_MIX_SUMS];
    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int hc_dim = hc * H, mix_hc = (2 + hc) * hc;
    float acc[DSV41_MIX_SUMS];
    #pragma unroll
    for (unsigned int m = 0; m < DSV41_MIX_SUMS; ++m) acc[m] = 0.0f;
    if (d < H) {
        for (unsigned int j = 0; j < hc; ++j) {
            const unsigned int k = j * H + d;
            acc[DSV41_MIX_ROWS] += v[j] * v[j];
            #pragma unroll
            for (unsigned int m = 0; m < DSV41_MIX_ROWS; ++m)
                if (m < mix_hc) acc[m] += hc_fn[(size_t)m * hc_dim + k] * v[j];
        }
    }
    #pragma unroll
    for (unsigned int m = 0; m < DSV41_MIX_SUMS; ++m) {
        float sum = acc[m];
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) part[warp][m] = sum;
    }
    __syncthreads();
    if (tid < DSV41_MIX_SUMS) {
        float sum = 0.0f;
        for (unsigned int w = 0; w < DSV41_HC_WARPS; ++w) sum += part[w][tid];
        partial[tid] = sum;
    }
}

// One token's coefficients from its blocks' `partials` [blocks,
// DSV41_MIX_SUMS], on the lanes of one warp: the shares are added in block
// order; pre and post are a sigmoid each, comb a softmax by row and then the
// Sinkhorn rounds. `mix` and `comb` are shared scratch.
__device__ __forceinline__ void dsv41_hc_coefficients(
    const float* partials, unsigned int blocks, float* mix, volatile float* comb,
    unsigned int lane, unsigned int H, unsigned int hc, unsigned int sinkhorn_iters,
    float norm_eps, float hc_eps, const float* hc_scale, const float* hc_base, float* pre_out,
    float* post_out, float* comb_out) {
    if (lane < DSV41_MIX_SUMS) {
        float sum = 0.0f;
        unsigned int b = 0u;
        for (; b + 3u < blocks; b += 4u) {
            const float v0 = partials[(b + 0u) * DSV41_MIX_SUMS + lane];
            const float v1 = partials[(b + 1u) * DSV41_MIX_SUMS + lane];
            const float v2 = partials[(b + 2u) * DSV41_MIX_SUMS + lane];
            const float v3 = partials[(b + 3u) * DSV41_MIX_SUMS + lane];
            sum = (((sum + v0) + v1) + v2) + v3;
        }
        for (; b < blocks; ++b) sum += partials[b * DSV41_MIX_SUMS + lane];
        mix[lane] = sum;
    }
    __syncwarp();
    const float rsqrt = rsqrtf(mix[DSV41_MIX_ROWS] / (float)(hc * H) + norm_eps);
    if (lane < hc) {
        pre_out[lane] = dsv41_sigmoid(mix[lane] * rsqrt * hc_scale[0] + hc_base[lane]) + hc_eps;
        post_out[lane] =
            2.0f * dsv41_sigmoid(mix[lane + hc] * rsqrt * hc_scale[1] + hc_base[lane + hc]);
        // comb = softmax over this lane's row, plus eps.
        float row[DSV41_HC_MAX];
        float top = -INFINITY;
        for (unsigned int k = 0; k < hc; ++k) {
            const unsigned int i = lane * hc + k + hc * 2;
            row[k] = mix[i] * rsqrt * hc_scale[2] + hc_base[i];
            top = fmaxf(top, row[k]);
        }
        float sum = 0.0f;
        for (unsigned int k = 0; k < hc; ++k) {
            row[k] = expf(row[k] - top);
            sum += row[k];
        }
        for (unsigned int k = 0; k < hc; ++k) comb[lane * hc + k] = row[k] / sum + hc_eps;
    }
    __syncwarp();
    // Columns once, then `sinkhorn_iters - 1` rounds of rows and columns in
    // registers via warp shuffles (zero shared-memory traffic or __syncwarp
    // inside the Sinkhorn loop; bit-exact left-to-right FP32 order).
    if (hc == 4u) {
        const unsigned int mine_row = lane >> 2, mine_col = lane & 3u;
        const bool mine = lane < 16u;
        float val = mine ? comb[lane] : 0.0f;
        for (unsigned int round = 0; round < sinkhorn_iters; ++round) {
            if (round > 0) {
                const unsigned int rbase = mine ? (mine_row << 2) : 0u;
                const float r0 = __shfl_sync(0xffffffffu, val, rbase + 0u);
                const float r1 = __shfl_sync(0xffffffffu, val, rbase + 1u);
                const float r2 = __shfl_sync(0xffffffffu, val, rbase + 2u);
                const float r3 = __shfl_sync(0xffffffffu, val, rbase + 3u);
                if (mine) val /= ((((r0 + r1) + r2) + r3) + hc_eps);
            }
            const unsigned int cbase = mine ? mine_col : 0u;
            const float c0 = __shfl_sync(0xffffffffu, val, cbase + 0u);
            const float c1 = __shfl_sync(0xffffffffu, val, cbase + 4u);
            const float c2 = __shfl_sync(0xffffffffu, val, cbase + 8u);
            const float c3 = __shfl_sync(0xffffffffu, val, cbase + 12u);
            if (mine) val /= ((((c0 + c1) + c2) + c3) + hc_eps);
        }
        if (mine) comb_out[lane] = val;
        return;
    }
    const unsigned int mine_row = lane / hc, mine_col = lane % hc;
    const bool mine = lane < hc * hc;
    float val = mine ? comb[lane] : 0.0f;
    for (unsigned int round = 0; round < sinkhorn_iters; ++round) {
        if (round > 0) {
            float sum = 0.0f;
            for (unsigned int k = 0; k < hc; ++k) {
                const float v = __shfl_sync(0xffffffffu, val, mine ? mine_row * hc + k : 0u);
                if (mine) sum += v;
            }
            if (mine) val /= (sum + hc_eps);
        }
        float sum = 0.0f;
        for (unsigned int j = 0; j < hc; ++j) {
            const float v = __shfl_sync(0xffffffffu, val, mine ? j * hc + mine_col : 0u);
            if (mine) sum += v;
        }
        if (mine) val /= (sum + hc_eps);
    }
    if (mine) comb_out[lane] = val;
}

// The mix of streams [T, hc, H] BF16, first launch: every block's share of
// the sums, partials [T, H / 256, DSV41_MIX_SUMS] FP32. hc_fn is
// [(2 + hc) * hc, hc * H] FP32. Grid (H / 256, T), block 256.
extern "C" __global__ void __launch_bounds__(DSV41_HC_THREADS) dsv41_hc_mix_sums(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ hc_fn,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.y, d = blockIdx.x * DSV41_HC_THREADS + threadIdx.x;
    const __nv_bfloat16* x = streams + (size_t)t * hc * H;
    float v[DSV41_HC_MAX];
    for (unsigned int j = 0; j < hc; ++j) v[j] = d < H ? __bfloat162float(x[j * H + d]) : 0.0f;
    dsv41_hc_block_sums(
        v, hc_fn, partials + ((size_t)t * gridDim.x + blockIdx.x) * DSV41_MIX_SUMS, d, H, hc);
}

// The mix, second launch: pre [T, hc], post [T, hc] and comb [T, hc, hc]
// from the partials. hc_scale [3], hc_base [(2 + hc) * hc], FP32. Grid (T),
// block 32.
extern "C" __global__ void __launch_bounds__(32) dsv41_hc_mix_finish(
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    unsigned int H,
    unsigned int hc,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, blocks = H / DSV41_HC_THREADS;
    __shared__ float mix[DSV41_MIX_SUMS];
    __shared__ volatile float comb[DSV41_HC_MAX * DSV41_HC_MAX];
    dsv41_hc_coefficients(
        partials + (size_t)t * blocks * DSV41_MIX_SUMS, blocks, mix, comb, threadIdx.x, H, hc,
        sinkhorn_iters, norm_eps, hc_eps, hc_scale, hc_base, pre_out + (size_t)t * hc,
        post_out + (size_t)t * hc, comb_out + (size_t)t * hc * hc);
}

// y[t, d] = sum_j pre[t, j] * streams[t, j, d], rounded to BF16.
// Grid (ceil(H / 256), T), block 256.
extern "C" __global__ void __launch_bounds__(DSV41_HC_THREADS) dsv41_hc_collapse(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ pre,
    __nv_bfloat16* __restrict__ y,
    unsigned int H,
    unsigned int hc) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.y, d = blockIdx.x * DSV41_HC_THREADS + threadIdx.x;
    if (d >= H) return;
    const __nv_bfloat16* x = streams + (size_t)t * hc * H;
    float v[DSV41_HC_MAX];
    for (unsigned int j = 0; j < hc; ++j) v[j] = __bfloat162float(x[j * H + d]);
    y[(size_t)t * H + d] =
        __float2bfloat16(dsv41_hc_collapse_one(pre + (size_t)t * hc, v, hc));
}

// out[t, j, d] = post[t, j] * x[t, d] + sum_i comb[t, i, j] * residual[t, i, d],
// rounded to BF16. `out` may be `residual`. Grid (ceil(H / 256), T), block 256.
extern "C" __global__ void __launch_bounds__(DSV41_HC_THREADS) dsv41_hc_expand(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* out,
    unsigned int H,
    unsigned int hc) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.y, d = blockIdx.x * DSV41_HC_THREADS + threadIdx.x;
    if (d >= H) return;
    const __nv_bfloat16* res = residual + (size_t)t * hc * H;
    const float* p = post + (size_t)t * hc;
    const float* c = comb + (size_t)t * hc * hc;
    __nv_bfloat16* o = out + (size_t)t * hc * H;
    const float xd = __bfloat162float(x[(size_t)t * H + d]);
    float rv[DSV41_HC_MAX];
    for (unsigned int i = 0; i < hc; ++i) rv[i] = __bfloat162float(res[i * H + d]);
    for (unsigned int j = 0; j < hc; ++j)
        o[j * H + d] = __float2bfloat16(dsv41_hc_expand_one(c, rv, p[j], xd, j, hc));
}

// Value d of token t of a sublayer's output as the ranks gathered it: four
// parts, each a quarter of the H values of every token, with room for
// `part_rows` tokens.
__device__ __forceinline__ float dsv41_hc_gathered(
    const __nv_bfloat16* x, unsigned int t, unsigned int d, unsigned int H,
    unsigned int part_rows) {
    const unsigned int n = H / DSV41_PARTS;
    return __bfloat162float(x[((size_t)(d / n) * part_rows + t) * n + d % n]);
}

// The same expansion from the sublayer's output in its four parts
// (`dsv41_hc_gathered`), in place into the stream. Vectorized `uint4`
// (8 BF16/thread) when `H % 32 == 0` with grid (ceil(H / 2048), T), else
// scalar grid (ceil(H / 256), T), block 256.
extern "C" __global__ void __launch_bounds__(DSV41_HC_THREADS) dsv41_hc_expand_parts(
    const __nv_bfloat16* __restrict__ x_parts,
    __nv_bfloat16* streams,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    unsigned int H,
    unsigned int hc,
    unsigned int part_rows) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.y;
    if ((H & 31u) == 0u && hc <= DSV41_HC_MAX) {
        const unsigned int n8 = H >> 3;
        const unsigned int d8 = blockIdx.x * DSV41_HC_THREADS + threadIdx.x;
        if (d8 >= n8) return;
        const unsigned int part_n8 = n8 >> 2;
        const unsigned int p =
            (d8 >= 2u * part_n8) ? (d8 >= 3u * part_n8 ? 3u : 2u) : (d8 >= part_n8 ? 1u : 0u);
        const unsigned int pd8 = d8 - p * part_n8;
        const uint4 x8 = reinterpret_cast<const uint4*>(x_parts)[((size_t)p * part_rows + t) * part_n8 + pd8];
        uint4* st4 = reinterpret_cast<uint4*>(streams + (size_t)t * hc * H);
        float po[DSV41_HC_MAX];
        float co[DSV41_HC_MAX * DSV41_HC_MAX];
        #pragma unroll
        for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
            if (j < hc) {
                po[j] = post[(size_t)t * hc + j];
                #pragma unroll
                for (unsigned int ci = 0u; ci < DSV41_HC_MAX; ++ci) {
                    if (ci < hc) co[ci * DSV41_HC_MAX + j] = comb[((size_t)t * hc + ci) * hc + j];
                }
            }
        }
        uint4 sv[DSV41_HC_MAX];
        #pragma unroll
        for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
            if (j < hc) sv[j] = st4[(size_t)j * n8 + d8];
        }
        unsigned int out_st[DSV41_HC_MAX][4];
        const unsigned int x_arr[4] = {x8.x, x8.y, x8.z, x8.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float rv0[DSV41_HC_MAX], rv1[DSV41_HC_MAX];
            #pragma unroll
            for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                if (j < hc) {
                    const unsigned int raw =
                        (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                    dsv41_unpack2(raw, rv0[j], rv1[j]);
                }
            }
            float xd0, xd1;
            dsv41_unpack2(x_arr[q], xd0, xd1);
            #pragma unroll
            for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                if (j < hc) {
                    float m0 = co[j] * rv0[0], m1 = co[j] * rv1[0];
                    #pragma unroll
                    for (unsigned int ci = 1u; ci < DSV41_HC_MAX; ++ci) {
                        if (ci < hc) {
                            const float c_ij = co[ci * DSV41_HC_MAX + j];
                            m0 += c_ij * rv0[ci];
                            m1 += c_ij * rv1[ci];
                        }
                    }
                    out_st[j][q] = dsv41_pack2(po[j] * xd0 + m0, po[j] * xd1 + m1);
                }
            }
        }
        #pragma unroll
        for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
            if (j < hc) {
                st4[(size_t)j * n8 + d8] =
                    make_uint4(out_st[j][0], out_st[j][1], out_st[j][2], out_st[j][3]);
            }
        }
        return;
    }
    const unsigned int d = blockIdx.x * DSV41_HC_THREADS + threadIdx.x;
    if (d >= H) return;
    const float xd = dsv41_hc_gathered(x_parts, t, d, H, part_rows);
    streams += (size_t)t * hc * H;
    post += (size_t)t * hc;
    comb += (size_t)t * hc * hc;
    float rv[DSV41_HC_MAX];
    for (unsigned int i = 0; i < hc; ++i) rv[i] = __bfloat162float(streams[i * H + d]);
    for (unsigned int j = 0; j < hc; ++j)
        streams[j * H + d] = __float2bfloat16(dsv41_hc_expand_one(comb, rv, post[j], xd, j, hc));
}

// A site, first launch, a token a row of the grid. Thread d:
//
//   1. With `x_parts` (the parts of the sublayer before this site, as
//      `dsv41_hc_expand_parts` takes them), that sublayer's output into the
//      stream, under the `post` and `comb` the site before left.
//   2. Its share of this site's mix of the stream: `dsv41_hc_mix_sums`.
//   3. The stream collapsed with `pre_in`, the coefficients of the site
//      before: `dsv41_hc_collapse`, into `collapsed`.
//
// Grid (H / 256, T), block 256.
extern "C" __global__ void __launch_bounds__(DSV41_HC_THREADS) dsv41_hc_site_sums(
    const __nv_bfloat16* __restrict__ x_parts,
    __nv_bfloat16* streams,
    const unsigned char* __restrict__ hc_fn_bytes,
    const float* __restrict__ pre_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ collapsed,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc,
    unsigned int part_rows) {
    atlas_pdl_enter_touch({hc_fn_bytes, 4u * hc * H, 4ull * hc * H}, {hc_fn_bytes, 0u, 0ull},
                          (2u + hc) * hc, blockIdx.y * gridDim.x + blockIdx.x,
                          dsv41_touchers(gridDim.x));
    const float* hc_fn = (const float*)hc_fn_bytes;
    const unsigned int t = blockIdx.y, d = blockIdx.x * DSV41_HC_THREADS + threadIdx.x;
    streams += (size_t)t * hc * H;
    pre_in += (size_t)t * hc;
    post += (size_t)t * hc;
    comb += (size_t)t * hc * hc;
    collapsed += (size_t)t * H;
    partials += (size_t)t * gridDim.x * DSV41_MIX_SUMS;
    float v[DSV41_HC_MAX];
    if (d < H) {
        float rv[DSV41_HC_MAX];
        for (unsigned int j = 0; j < hc; ++j) rv[j] = __bfloat162float(streams[j * H + d]);
        if (x_parts) {
            const float xd = dsv41_hc_gathered(x_parts, t, d, H, part_rows);
            for (unsigned int j = 0; j < hc; ++j) {
                const __nv_bfloat16 out =
                    __float2bfloat16(dsv41_hc_expand_one(comb, rv, post[j], xd, j, hc));
                streams[j * H + d] = out;
                v[j] = __bfloat162float(out);
            }
        } else {
            for (unsigned int j = 0; j < hc; ++j) v[j] = rv[j];
        }
        collapsed[d] = __float2bfloat16(dsv41_hc_collapse_one(pre_in, v, hc));
    }
    dsv41_hc_block_sums(v, hc_fn, partials + (size_t)blockIdx.x * DSV41_MIX_SUMS, d, H, hc);
}

// Batched `dsv41_hc_site_sums`: processes up to 8 tokens per block so `hc_fn`
// (1.96 MB) is streamed from DRAM ONCE instead of T times (6x-8x less DRAM
// traffic at verify M=6 and multi-seq C=8; bit-exact FP32 reduction order).
// Grid (H / 256, ceil(T / 8)), block 256.
#define DSV41_HC_BATCH 8u
extern "C" __global__ void __launch_bounds__(DSV41_HC_THREADS) dsv41_hc_site_sums_batch(
    const __nv_bfloat16* __restrict__ x_parts,
    __nv_bfloat16* streams,
    const unsigned char* __restrict__ hc_fn_bytes,
    const float* __restrict__ pre_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ collapsed,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc,
    unsigned int part_rows,
    unsigned int T) {
    atlas_pdl_enter_touch({hc_fn_bytes, 4u * hc * H, 4ull * hc * H}, {hc_fn_bytes, 0u, 0ull},
                          (2u + hc) * hc, blockIdx.y * gridDim.x + blockIdx.x,
                          dsv41_touchers(gridDim.x));
    const float* hc_fn = (const float*)hc_fn_bytes;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int d = blockIdx.x * DSV41_HC_THREADS + tid;
    const unsigned int t0 = blockIdx.y * DSV41_HC_BATCH;
    const unsigned int cnt = t0 + DSV41_HC_BATCH <= T ? DSV41_HC_BATCH : (T > t0 ? T - t0 : 0u);
    if (cnt == 0u) return;

    float v[DSV41_HC_BATCH][DSV41_HC_MAX];
    float sq[DSV41_HC_BATCH];
    #pragma unroll
    for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) {
        sq[b] = 0.0f;
        #pragma unroll
        for (unsigned int j = 0; j < DSV41_HC_MAX; ++j) v[b][j] = 0.0f;
        if (b < cnt && d < H) {
            const unsigned int t = t0 + b;
            __nv_bfloat16* st = streams + (size_t)t * hc * H;
            const float* pr = pre_in + (size_t)t * hc;
            const float* po = post + (size_t)t * hc;
            const float* co = comb + (size_t)t * hc * hc;
            float rv[DSV41_HC_MAX];
            for (unsigned int j = 0; j < hc; ++j) rv[j] = __bfloat162float(st[j * H + d]);
            if (x_parts) {
                const float xd = dsv41_hc_gathered(x_parts, t, d, H, part_rows);
                for (unsigned int j = 0; j < hc; ++j) {
                    const __nv_bfloat16 out =
                        __float2bfloat16(dsv41_hc_expand_one(co, rv, po[j], xd, j, hc));
                    st[j * H + d] = out;
                    v[b][j] = __bfloat162float(out);
                }
            } else {
                for (unsigned int j = 0; j < hc; ++j) v[b][j] = rv[j];
            }
            collapsed[(size_t)t * H + d] = __float2bfloat16(dsv41_hc_collapse_one(pr, v[b], hc));
            for (unsigned int j = 0; j < hc; ++j) sq[b] += v[b][j] * v[b][j];
        }
    }

    __shared__ float red[DSV41_HC_WARPS][4][DSV41_HC_BATCH];
    // Reduce sum of squares first.
    #pragma unroll
    for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) {
        float s = sq[b];
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0u) red[warp][0][b] = s;
    }
    __syncthreads();
    if (tid < cnt) {
        float s = 0.0f;
        for (unsigned int w = 0; w < DSV41_HC_WARPS; ++w) s += red[w][0][tid];
        partials[((size_t)(t0 + tid) * gridDim.x + blockIdx.x) * DSV41_MIX_SUMS + DSV41_MIX_ROWS] =
            s;
    }
    __syncthreads();

    const unsigned int hc_dim = hc * H, mix_hc = (2u + hc) * hc;
    for (unsigned int m0 = 0; m0 < mix_hc; m0 += 4u) {
        float acc[4][DSV41_HC_BATCH];
        #pragma unroll
        for (unsigned int k = 0; k < 4u; ++k)
            #pragma unroll
            for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) acc[k][b] = 0.0f;
        if (d < H) {
            for (unsigned int j = 0; j < hc; ++j) {
                const unsigned int col = j * H + d;
                #pragma unroll
                for (unsigned int k = 0; k < 4u; ++k) {
                    if (m0 + k < mix_hc) {
                        float w;
                        asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];"
                                     : "=f"(w)
                                     : "l"(hc_fn + (size_t)(m0 + k) * hc_dim + col));
                        #pragma unroll
                        for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b)
                            if (b < cnt) acc[k][b] += w * v[b][j];
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned int k = 0; k < 4u; ++k) {
            #pragma unroll
            for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) {
                float s = acc[k][b];
                #pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0u) red[warp][k][b] = s;
            }
        }
        __syncthreads();
        if (tid < 4u * cnt) {
            const unsigned int k = tid / cnt, b = tid % cnt;
            if (m0 + k < mix_hc) {
                float s = 0.0f;
                for (unsigned int w = 0; w < DSV41_HC_WARPS; ++w) s += red[w][k][b];
                partials[((size_t)(t0 + b) * gridDim.x + blockIdx.x) * DSV41_MIX_SUMS + (m0 + k)] =
                    s;
            }
        }
        __syncthreads();
    }
}

// High-occupancy 1-warp-per-CTA HC site sums: 160 CTAs for H=5120 (3.3 CTAs/SM
// across all 48 SMs, ZERO __syncthreads(), 100% coalesced 128-byte loads of
// `hc_fn`, software-pipelined 4-row unroll). Produces the EXACT same 160 warp
// sums as 20x256-thread `dsv41_hc_site_sums`, which `dsv41_hc_site_finish`
// combines in identical 8-warp block order (100% bit-exact!).
// Grid (H / 32, ceil(T / 8)), Block 32.
extern "C" __global__ void __launch_bounds__(32) dsv41_hc_site_sums_warp(
    const __nv_bfloat16* __restrict__ x_parts,
    __nv_bfloat16* streams,
    const float* __restrict__ hc_fn,
    const float* __restrict__ pre_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ collapsed,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc,
    unsigned int part_rows,
    unsigned int T) {
    atlas_pdl_enter();
    const unsigned int lane = threadIdx.x;
    const unsigned int d = blockIdx.x * 32u + lane;
    const unsigned int t0 = blockIdx.y * DSV41_HC_BATCH;
    const unsigned int cnt = t0 + DSV41_HC_BATCH <= T ? DSV41_HC_BATCH : (T > t0 ? T - t0 : 0u);
    if (cnt == 0u) return;

    float v[DSV41_HC_BATCH][DSV41_HC_MAX];
    float sq[DSV41_HC_BATCH];
    #pragma unroll
    for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) {
        sq[b] = 0.0f;
        #pragma unroll
        for (unsigned int j = 0; j < DSV41_HC_MAX; ++j) v[b][j] = 0.0f;
        if (b < cnt && d < H) {
            const unsigned int t = t0 + b;
            __nv_bfloat16* st = streams + (size_t)t * hc * H;
            const float* pr = pre_in + (size_t)t * hc;
            const float* po = post + (size_t)t * hc;
            const float* co = comb + (size_t)t * hc * hc;
            float rv[DSV41_HC_MAX];
            for (unsigned int j = 0; j < hc; ++j) rv[j] = __bfloat162float(st[j * H + d]);
            if (x_parts) {
                const float xd = dsv41_hc_gathered(x_parts, t, d, H, part_rows);
                for (unsigned int j = 0; j < hc; ++j) {
                    const __nv_bfloat16 out =
                        __float2bfloat16(dsv41_hc_expand_one(co, rv, po[j], xd, j, hc));
                    st[j * H + d] = out;
                    v[b][j] = __bfloat162float(out);
                }
            } else {
                for (unsigned int j = 0; j < hc; ++j) v[b][j] = rv[j];
            }
            collapsed[(size_t)t * H + d] = __float2bfloat16(dsv41_hc_collapse_one(pr, v[b], hc));
            for (unsigned int j = 0; j < hc; ++j) sq[b] += v[b][j] * v[b][j];
        }
    }

    const unsigned int n_warps = gridDim.x;
    #pragma unroll
    for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) {
        if (b < cnt) {
            float s = sq[b];
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u)
                partials[((size_t)(t0 + b) * n_warps + blockIdx.x) * DSV41_MIX_SUMS + DSV41_MIX_ROWS] = s;
        }
    }

    const unsigned int hc_dim = hc * H, mix_hc = (2u + hc) * hc;
    for (unsigned int m0 = 0; m0 < mix_hc; m0 += 4u) {
        float acc[4][DSV41_HC_BATCH];
        #pragma unroll
        for (unsigned int k = 0; k < 4u; ++k)
            #pragma unroll
            for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) acc[k][b] = 0.0f;
        if (d < H) {
            for (unsigned int j = 0; j < hc; ++j) {
                const unsigned int col = j * H + d;
                float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (unsigned int k = 0; k < 4u; ++k) {
                    if (m0 + k < mix_hc) {
                        asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];"
                                     : "=f"(ws[k])
                                     : "l"(hc_fn + (size_t)(m0 + k) * hc_dim + col));
                    }
                }
                #pragma unroll
                for (unsigned int k = 0; k < 4u; ++k) {
                    #pragma unroll
                    for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b)
                        if (b < cnt) acc[k][b] += ws[k] * v[b][j];
                }
            }
        }
        #pragma unroll
        for (unsigned int k = 0; k < 4u; ++k) {
            if (m0 + k < mix_hc) {
                #pragma unroll
                for (unsigned int b = 0; b < DSV41_HC_BATCH; ++b) {
                    if (b < cnt) {
                        float s = acc[k][b];
                        #pragma unroll
                        for (unsigned int o = 16; o > 0; o >>= 1)
                            s += __shfl_xor_sync(0xffffffffu, s, o);
                        if (lane == 0u)
                            partials[((size_t)(t0 + b) * n_warps + blockIdx.x) * DSV41_MIX_SUMS + (m0 + k)] = s;
                    }
                }
            }
        }
    }
}

// Ultra-fast single-read HC site sums (`H % 64 == 0`, `hc == 4`):
// Grid (H / 64, 1, ceil(T / 8)) = 80 CTAs across GB10's 48 SMs, Block 256
// (8 warps = 3 hc_fn rows per warp). Each CTA reads `streams` + `x_parts`
// ONCE into 4 KB shared memory (zero redundant expand/reads!), then all 8
// warps stream `hc_fn` via 256-byte coalesced `float2` streaming loads with
// software pipelining across rows & copies.
extern "C" __global__ void __launch_bounds__(256) dsv41_hc_site_sums_v4(
    const __nv_bfloat16* __restrict__ x_parts,
    __nv_bfloat16* streams,
    const float* __restrict__ hc_fn,
    const float* __restrict__ pre_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ collapsed,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc,
    unsigned int part_rows,
    unsigned int T) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int col_base = blockIdx.x * 64u;
    const unsigned int t0 = blockIdx.z * DSV41_HC_BATCH;
    const unsigned int cnt = t0 + DSV41_HC_BATCH <= T ? DSV41_HC_BATCH : (T > t0 ? T - t0 : 0u);
    if (cnt == 0u) return;

    __shared__ __nv_bfloat16 sm_v[DSV41_HC_BATCH][DSV41_HC_MAX][64];
    __shared__ float sq_red[2][DSV41_HC_BATCH];
    if (tid < 64u) {
        const unsigned int d = col_base + tid;
        for (unsigned int b = 0; b < cnt; ++b) {
            const unsigned int t = t0 + b;
            __nv_bfloat16* st = streams + (size_t)t * hc * H;
            float v[DSV41_HC_MAX];
            if (x_parts) {
                const float* po = post + (size_t)t * hc;
                const float* co = comb + (size_t)t * hc * hc;
                float rv[DSV41_HC_MAX];
                #pragma unroll
                for (unsigned int j = 0; j < 4u; ++j) rv[j] = __bfloat162float(st[j * H + d]);
                const float xd = dsv41_hc_gathered(x_parts, t, d, H, part_rows);
                #pragma unroll
                for (unsigned int j = 0; j < 4u; ++j) {
                    const __nv_bfloat16 out =
                        __float2bfloat16(dsv41_hc_expand_one(co, rv, po[j], xd, j, hc));
                    st[j * H + d] = out;
                    sm_v[b][j][tid] = out;
                    v[j] = __bfloat162float(out);
                }
            } else {
                #pragma unroll
                for (unsigned int j = 0; j < 4u; ++j) {
                    const __nv_bfloat16 raw = st[j * H + d];
                    sm_v[b][j][tid] = raw;
                    v[j] = __bfloat162float(raw);
                }
            }
            const float* pr = pre_in + (size_t)t * hc;
            collapsed[(size_t)t * H + d] = __float2bfloat16(dsv41_hc_collapse_one(pr, v, hc));
            float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u) sq_red[warp][b] = s;
        }
    }
    __syncthreads();

    const unsigned int n_blocks = gridDim.x;
    if (tid < cnt) {
        partials[((size_t)(t0 + tid) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS +
                 DSV41_MIX_ROWS] = sq_red[0][tid] + sq_red[1][tid];
    }

    const unsigned int mix_hc = (2u + hc) * hc;
    const unsigned int hc_dim = hc * H;
    const unsigned int col_lane = col_base + lane * 2u;
    for (unsigned int m = warp; m < mix_hc; m += 8u) {
        const float* fn_row = hc_fn + (size_t)m * hc_dim + col_lane;
        float acc[DSV41_HC_BATCH];
        for (unsigned int b = 0; b < cnt; ++b) acc[b] = 0.0f;

        float2 w_cur;
        asm volatile("ld.global.nc.L1::no_allocate.v2.f32 {%0,%1}, [%2];"
                     : "=f"(w_cur.x), "=f"(w_cur.y)
                     : "l"(fn_row));
        #pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            float2 w_nxt;
            if (j + 1u < 4u) {
                asm volatile("ld.global.nc.L1::no_allocate.v2.f32 {%0,%1}, [%2];"
                             : "=f"(w_nxt.x), "=f"(w_nxt.y)
                             : "l"(fn_row + (size_t)(j + 1u) * H));
            }
            for (unsigned int b = 0; b < cnt; ++b) {
                const unsigned int raw =
                    *reinterpret_cast<const unsigned int*>(&sm_v[b][j][lane * 2u]);
                float v0, v1;
                dsv41_unpack2(raw, v0, v1);
                acc[b] += w_cur.x * v0 + w_cur.y * v1;
            }
            w_cur = w_nxt;
        }
        for (unsigned int b = 0; b < cnt; ++b) {
            float s = acc[b];
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u)
                partials[((size_t)(t0 + b) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = s;
        }
    }
}

#define DSV41_FINISH_THREADS 256

// A site, second launch, two blocks of 1,024 threads a token:
//
//   4. Block 0: `normed` = the RMS norm of `collapsed` under `norm_weight`
//      (`rms_norm_vanilla` on a block of 1,024), and `quantized` its FP8
//      form (`dsv41_fp8_quant_dequant`), plus optional fused MXFP8 E4M3+E8M0
//      (`act_q`, `act_sf`) to eliminate standalone `dsv41_act_quant_mx`.
//   5. Block 1, on one warp: the site's coefficients from the partials.
//      When `warp_partials != 0`, sums 8 warp partials per block in exact
//      `(b * 8 + w)` order (bit-exact to 20x256-thread `dsv41_hc_site_sums`).
//
// Grid (2, T).
extern "C" __global__ void __launch_bounds__(DSV41_FINISH_THREADS) dsv41_hc_site_finish(
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post,
    float* __restrict__ comb_out,
    const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* normed,
    __nv_bfloat16* __restrict__ quantized,
    unsigned int H,
    unsigned int hc,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    unsigned char* __restrict__ act_q,
    unsigned char* __restrict__ act_sf,
    unsigned int warp_partials) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int t = blockIdx.y, blocks = H / DSV41_HC_THREADS;
    __shared__ float mix[DSV41_MIX_SUMS];
    __shared__ volatile float comb[DSV41_HC_MAX * DSV41_HC_MAX];
    __shared__ float squares[DSV41_FINISH_THREADS / 32];
    if (blockIdx.x == 1) {
        if (warp == 0) {
            if (warp_partials == 2u) {
                const unsigned int n_blk = H / 64u;
                dsv41_hc_coefficients(
                    partials + (size_t)t * n_blk * DSV41_MIX_SUMS, n_blk, mix, comb, lane, H, hc,
                    sinkhorn_iters, norm_eps, hc_eps, hc_scale, hc_base, pre_out + (size_t)t * hc,
                    post + (size_t)t * hc, comb_out + (size_t)t * hc * hc);
            } else if (warp_partials == 1u) {
                const unsigned int n_warps = blocks * 8u;
                const float* p = partials + (size_t)t * n_warps * DSV41_MIX_SUMS;
                if (lane < DSV41_MIX_SUMS) {
                    float sum = 0.0f;
                    for (unsigned int b = 0; b < blocks; ++b) {
                        float blk = 0.0f;
                        #pragma unroll
                        for (unsigned int w = 0; w < 8u; ++w)
                            blk += p[(b * 8u + w) * DSV41_MIX_SUMS + lane];
                        sum += blk;
                    }
                    mix[lane] = sum;
                }
                __syncwarp();
                dsv41_hc_coefficients(
                    mix, 1u, mix, comb, lane, H, hc, sinkhorn_iters, norm_eps, hc_eps,
                    hc_scale, hc_base, pre_out + (size_t)t * hc, post + (size_t)t * hc,
                    comb_out + (size_t)t * hc * hc);
            } else {
                dsv41_hc_coefficients(
                    partials + (size_t)t * blocks * DSV41_MIX_SUMS, blocks, mix, comb, lane, H, hc,
                    sinkhorn_iters, norm_eps, hc_eps, hc_scale, hc_base, pre_out + (size_t)t * hc,
                    post + (size_t)t * hc, comb_out + (size_t)t * hc * hc);
            }
        }
        return;
    }
    collapsed += (size_t)t * H;
    normed += (size_t)t * H;
    quantized += (size_t)t * H;

    const unsigned int half = H / 2;
    const unsigned int* y32 = (const unsigned int*)collapsed;
    unsigned int y_reg[10];
    float sum_sq = 0.0f;
    unsigned int iter = 0;
    for (unsigned int i = tid; i < half; i += DSV41_FINISH_THREADS, ++iter) {
        const unsigned int w = y32[i];
        if (iter < 10u) y_reg[iter] = w;
        float v0, v1;
        dsv41_unpack2(w, v0, v1);
        sum_sq += v0 * v0 + v1 * v1;
    }
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    if (lane == 0) squares[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (DSV41_FINISH_THREADS / 32)) ? squares[lane] : 0.0f;
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
        if (lane == 0) squares[0] = total;
    }
    __syncthreads();
    const float rms = rsqrtf(squares[0] / (float)H + norm_eps);
    const unsigned int* w32 = (const unsigned int*)norm_weight;
    unsigned int* n32 = (unsigned int*)normed;
    unsigned int* q32 = (unsigned int*)quantized;
    unsigned short* aq16 = act_q ? reinterpret_cast<unsigned short*>(act_q + (size_t)t * H) : nullptr;
    unsigned char* asf = act_sf ? (act_sf + (size_t)t * (H >> 5)) : nullptr;
    iter = 0;
    for (unsigned int i = tid; i < half; i += DSV41_FINISH_THREADS, ++iter) {
        float xv0, xv1, wv0, wv1;
        dsv41_unpack2(iter < 10u ? y_reg[iter] : y32[i], xv0, xv1);
        dsv41_unpack2(w32[i], wv0, wv1);
        const unsigned int pair = dsv41_pack2(xv0 * rms * wv0, xv1 * rms * wv1);
        n32[i] = pair;
        float v0, v1;
        dsv41_unpack2(pair, v0, v1);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (unsigned int o = 8; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = dsv41_fp8_scale(amax);
        if (aq16) {
            const float s0 = fminf(fmaxf(v0 / scale, -448.0f), 448.0f);
            const float s1 = fminf(fmaxf(v1 / scale, -448.0f), 448.0f);
            const unsigned char c0 = (unsigned char)__nv_cvt_float_to_fp8(
                dsv41_round_e4m3(s0), __NV_SATFINITE, __NV_E4M3);
            const unsigned char c1 = (unsigned char)__nv_cvt_float_to_fp8(
                dsv41_round_e4m3(s1), __NV_SATFINITE, __NV_E4M3);
            aq16[i] = (unsigned short)c0 | ((unsigned short)c1 << 8);
            if ((lane & 15u) == 0u) asf[i >> 4] = (unsigned char)(dsv41_exponent(scale) + 127);
        } else {
            q32[i] = dsv41_pack2(dsv41_fp8_value(v0, scale), dsv41_fp8_value(v1, scale));
        }
    }
}

// A site of a batch, before a GEMM.
//
// The mix is 24 dot products over a token's 20,480 stream values against
// FP32 weights, and for a batch it is most of a site. A tensor core
// multiplies BF16, and an FP32 weight is exactly the sum of three BF16
// values (its eight leading bits, the next eight and the last), so the
// same products come out of a BF16 GEMM against the three: sums [T, 3 * R]
// FP32, R the mix's rows, a row's three shares R columns apart, which
// `dsv41_hc_mix_rows` adds. The GEMM reads the stream this launch leaves, a
// block of 1,024 threads a token:
//
//   with `x_parts` (the parts of the sublayer before this site, as
//   `dsv41_hc_expand_parts` reads them, under `post` and `comb`, that
//   site's), the stream expanded in place, in the pass that reads it: a
//   stream is 40 KB a token, and a launch of its own for the expansion read
//   and wrote every byte of it once more;
//   the stream collapsed with `pre_in`, the coefficients of the site before
//   (`dsv41_hc_collapse`), into `collapsed`; its RMS norm under
//   `norm_weight` and that in FP8, as `dsv41_hc_site_finish` leaves them;
//   and the stream's sum of squares, partials [T, DSV41_MIX_SUMS] at
//   DSV41_MIX_ROWS.
//
// The expansion, the collapse, the norm and the rounding are the
// row-at-a-time site's, value for value. The mix's sums have another order.
extern "C" __global__ void __launch_bounds__(640) dsv41_hc_site_rows(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ x_parts,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    unsigned int part_rows,
    const float* __restrict__ pre_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ quantized,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc,
    float norm_eps,
    unsigned char* __restrict__ gemm_q,
    unsigned char* __restrict__ gemm_sf,
    unsigned char* __restrict__ raw_sf,
    unsigned int inner_pad) {
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int t = blockIdx.x;
    __shared__ float squares[2][32];
    // 1-pass 640-thread fast path (blockDim.x == H / 8, hc == 4): zero loop,
    // shared pre/post/comb, hardware FP8 conversion, skips dead `collapsed` write
    // when `collapsed == nullptr`.
    if (hc == 4u && (H & 31u) == 0u && blockDim.x == (H >> 3)) {
        const unsigned int n8 = H >> 3, part_n8 = n8 >> 2;
        const unsigned int n_warps = blockDim.x >> 5;
        __shared__ float s_pr[4], s_po[4], s_co[16];
        if (tid < 4u) {
            s_pr[tid] = pre_in[(size_t)t * 4u + tid];
            s_po[tid] = x_parts ? post[(size_t)t * 4u + tid] : 0.0f;
        }
        if (tid < 16u) s_co[tid] = x_parts ? comb[(size_t)t * 16u + tid] : 0.0f;
        __syncthreads();
        uint4* st4 = reinterpret_cast<uint4*>(streams + (size_t)t * 4u * H);
        const uint4* xp4 = x_parts ? reinterpret_cast<const uint4*>(x_parts) : nullptr;
        uint4* c4 = collapsed ? reinterpret_cast<uint4*>(collapsed + (size_t)t * H) : nullptr;
        uint4 sv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = st4[(size_t)j * n8 + tid];
        uint4 x8 = make_uint4(0u, 0u, 0u, 0u);
        if (xp4) {
            const unsigned int p = (tid >= 2u * part_n8) ? (tid >= 3u * part_n8 ? 3u : 2u) : (tid >= part_n8 ? 1u : 0u);
            const unsigned int pi = tid - p * part_n8;
            x8 = xp4[((size_t)p * part_rows + t) * part_n8 + pi];
        }
        unsigned int out_cp[4], out_st[4][4];
        const unsigned int x_arr[4] = {x8.x, x8.y, x8.z, x8.w};
        float sum_sq = 0.0f, stream_sq = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v0[4], v1[4];
            if (xp4) {
                float rv0[4], rv1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned int raw = (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                    dsv41_unpack2(raw, rv0[j], rv1[j]);
                }
                float xd0, xd1;
                dsv41_unpack2(x_arr[q], xd0, xd1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float m0 = s_co[j] * rv0[0] + s_co[4 + j] * rv0[1] + s_co[8 + j] * rv0[2] + s_co[12 + j] * rv0[3];
                    float m1 = s_co[j] * rv1[0] + s_co[4 + j] * rv1[1] + s_co[8 + j] * rv1[2] + s_co[12 + j] * rv1[3];
                    const unsigned int pk = dsv41_pack2(s_po[j] * xd0 + m0, s_po[j] * xd1 + m1);
                    out_st[j][q] = pk;
                    dsv41_unpack2(pk, v0[j], v1[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned int raw = (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                    dsv41_unpack2(raw, v0[j], v1[j]);
                }
            }
            const float a0 = s_pr[0] * v0[0] + s_pr[1] * v0[1] + s_pr[2] * v0[2] + s_pr[3] * v0[3];
            const float a1 = s_pr[0] * v1[0] + s_pr[1] * v1[1] + s_pr[2] * v1[2] + s_pr[3] * v1[3];
            #pragma unroll
            for (int j = 0; j < 4; ++j) stream_sq += v0[j] * v0[j] + v1[j] * v1[j];
            const unsigned int cp = dsv41_pack2(a0, a1);
            out_cp[q] = cp;
            float cv0, cv1;
            dsv41_unpack2(cp, cv0, cv1);
            sum_sq += cv0 * cv0 + cv1 * cv1;
        }
        if (xp4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st4[(size_t)j * n8 + tid] = make_uint4(out_st[j][0], out_st[j][1], out_st[j][2], out_st[j][3]);
            }
        }
        const uint4 cp4 = make_uint4(out_cp[0], out_cp[1], out_cp[2], out_cp[3]);
        if (c4) c4[tid] = cp4;
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
            stream_sq += __shfl_xor_sync(0xffffffffu, stream_sq, o);
        }
        if (lane == 0u) {
            squares[0][warp] = sum_sq;
            squares[1][warp] = stream_sq;
        }
        __syncthreads();
        if (warp == 0u) {
            float total = (lane < n_warps) ? squares[0][lane] : 0.0f;
            float of_stream = (lane < n_warps) ? squares[1][lane] : 0.0f;
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, o);
                of_stream += __shfl_xor_sync(0xffffffffu, of_stream, o);
            }
            if (lane == 0u) {
                squares[0][0] = total;
                partials[(size_t)t * DSV41_MIX_SUMS + DSV41_MIX_ROWS] = of_stream;
            }
        }
        __syncthreads();
        const float rms = rsqrtf(squares[0][0] / (float)H + norm_eps);
        const uint4 ww = reinterpret_cast<const uint4*>(norm_weight)[tid];
        const unsigned int cp_arr[4] = {cp4.x, cp4.y, cp4.z, cp4.w};
        const unsigned int ww_arr[4] = {ww.x, ww.y, ww.z, ww.w};
        unsigned int np_arr[4];
        float nv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float xv0, xv1, wv0, wv1;
            dsv41_unpack2(cp_arr[q], xv0, xv1);
            dsv41_unpack2(ww_arr[q], wv0, wv1);
            const unsigned int pair = dsv41_pack2(xv0 * rms * wv0, xv1 * rms * wv1);
            np_arr[q] = pair;
            float n0, n1;
            dsv41_unpack2(pair, n0, n1);
            nv[2 * q] = n0;
            nv[2 * q + 1] = n1;
            amax = fmaxf(amax, fmaxf(fabsf(n0), fabsf(n1)));
        }
        if (normed) {
            reinterpret_cast<uint4*>(normed + (size_t)t * H)[tid] =
                make_uint4(np_arr[0], np_arr[1], np_arr[2], np_arr[3]);
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
        const float inv_s = dsv41_fp8_inv_scale(sf_byte);
        if (gemm_q) {
            const unsigned short p0 = dsv41_cvt_f32x2_e4m3x2(nv[0] * inv_s, nv[1] * inv_s);
            const unsigned short p1 = dsv41_cvt_f32x2_e4m3x2(nv[2] * inv_s, nv[3] * inv_s);
            const unsigned short p2 = dsv41_cvt_f32x2_e4m3x2(nv[4] * inv_s, nv[5] * inv_s);
            const unsigned short p3 = dsv41_cvt_f32x2_e4m3x2(nv[6] * inv_s, nv[7] * inv_s);
            reinterpret_cast<uint2*>(gemm_q + (size_t)t * H)[tid] = make_uint2(
                (unsigned int)p0 | ((unsigned int)p1 << 16),
                (unsigned int)p2 | ((unsigned int)p3 << 16));
            if ((tid & 3u) == 0u) {
                const unsigned int b = tid >> 2;
                if (gemm_sf) {
                    gemm_sf[mx_sf_offset(t, b, inner_pad)] = sf_byte;
                    if (b + 1u == (H >> 5)) mx_sf_zero_pad(gemm_sf, t, H >> 5, inner_pad);
                }
                if (raw_sf) raw_sf[(size_t)t * (H >> 5) + b] = sf_byte;
            }
        }
        if (quantized) {
            const float sc = __uint_as_float((unsigned int)sf_byte << 23);
            auto hw_fp8_bf16 = [&](float v) -> float {
                const __nv_fp8_storage_t c =
                    __nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
                const __half_raw hr = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
                return __half2float(__half(hr)) * sc;
            };
            reinterpret_cast<uint4*>(quantized + (size_t)t * H)[tid] = make_uint4(
                dsv41_pack2(hw_fp8_bf16(nv[0]), hw_fp8_bf16(nv[1])),
                dsv41_pack2(hw_fp8_bf16(nv[2]), hw_fp8_bf16(nv[3])),
                dsv41_pack2(hw_fp8_bf16(nv[4]), hw_fp8_bf16(nv[5])),
                dsv41_pack2(hw_fp8_bf16(nv[6]), hw_fp8_bf16(nv[7])));
        }
        return;
    }
    if ((H & 31u) == 0u && hc <= DSV41_HC_MAX) {
        const unsigned int n8 = H >> 3;
        const unsigned int part_n8 = n8 >> 2;
        uint4* st4 = reinterpret_cast<uint4*>(streams + (size_t)t * hc * H);
        const uint4* xp4 = x_parts ? reinterpret_cast<const uint4*>(x_parts) : nullptr;
        uint4* c4 = reinterpret_cast<uint4*>(collapsed + (size_t)t * H);
        float pr[DSV41_HC_MAX], po[DSV41_HC_MAX], co[DSV41_HC_MAX * DSV41_HC_MAX];
        #pragma unroll
        for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
            if (j < hc) {
                pr[j] = pre_in[(size_t)t * hc + j];
                if (xp4) {
                    po[j] = post[(size_t)t * hc + j];
                    #pragma unroll
                    for (unsigned int ci = 0u; ci < DSV41_HC_MAX; ++ci)
                        if (ci < hc) co[ci * DSV41_HC_MAX + j] = comb[((size_t)t * hc + ci) * hc + j];
                }
            }
        }
        uint4 cp_reg[3];
        float sum_sq = 0.0f, stream_sq = 0.0f;
        unsigned int iter = 0u;
        for (unsigned int i = tid; i < n8; i += DSV41_FINISH_THREADS, ++iter) {
            uint4 sv[DSV41_HC_MAX];
            #pragma unroll
            for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                if (j < hc) sv[j] = st4[(size_t)j * n8 + i];
            }
            uint4 x8 = make_uint4(0u, 0u, 0u, 0u);
            if (xp4) {
                const unsigned int p = (i >= 2u * part_n8) ? (i >= 3u * part_n8 ? 3u : 2u) : (i >= part_n8 ? 1u : 0u);
                const unsigned int pi = i - p * part_n8;
                x8 = xp4[((size_t)p * part_rows + t) * part_n8 + pi];
            }
            unsigned int out_cp[4];
            unsigned int out_st[DSV41_HC_MAX][4];
            const unsigned int x_arr[4] = {x8.x, x8.y, x8.z, x8.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float v0[DSV41_HC_MAX], v1[DSV41_HC_MAX];
                if (xp4) {
                    float rv0[DSV41_HC_MAX], rv1[DSV41_HC_MAX];
                    #pragma unroll
                    for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                        if (j < hc) {
                            const unsigned int raw =
                                (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                            dsv41_unpack2(raw, rv0[j], rv1[j]);
                        }
                    }
                    float xd0, xd1;
                    dsv41_unpack2(x_arr[q], xd0, xd1);
                    #pragma unroll
                    for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                        if (j < hc) {
                            float m0 = co[j] * rv0[0], m1 = co[j] * rv1[0];
                            #pragma unroll
                            for (unsigned int ci = 1u; ci < DSV41_HC_MAX; ++ci) {
                                if (ci < hc) {
                                    const float c_ij = co[ci * DSV41_HC_MAX + j];
                                    m0 += c_ij * rv0[ci];
                                    m1 += c_ij * rv1[ci];
                                }
                            }
                            const unsigned int pk = dsv41_pack2(po[j] * xd0 + m0, po[j] * xd1 + m1);
                            out_st[j][q] = pk;
                            dsv41_unpack2(pk, v0[j], v1[j]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                        if (j < hc) {
                            const unsigned int raw =
                                (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                            dsv41_unpack2(raw, v0[j], v1[j]);
                        }
                    }
                }
                float a0 = pr[0] * v0[0], a1 = pr[0] * v1[0];
                stream_sq += v0[0] * v0[0] + v1[0] * v1[0];
                #pragma unroll
                for (unsigned int j = 1u; j < DSV41_HC_MAX; ++j) {
                    if (j < hc) {
                        a0 += pr[j] * v0[j];
                        a1 += pr[j] * v1[j];
                        stream_sq += v0[j] * v0[j] + v1[j] * v1[j];
                    }
                }
                const unsigned int cp = dsv41_pack2(a0, a1);
                out_cp[q] = cp;
                float cv0, cv1;
                dsv41_unpack2(cp, cv0, cv1);
                sum_sq += cv0 * cv0 + cv1 * cv1;
            }
            if (xp4) {
                #pragma unroll
                for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                    if (j < hc) {
                        st4[(size_t)j * n8 + i] =
                            make_uint4(out_st[j][0], out_st[j][1], out_st[j][2], out_st[j][3]);
                    }
                }
            }
            const uint4 cp4 = make_uint4(out_cp[0], out_cp[1], out_cp[2], out_cp[3]);
            c4[i] = cp4;
            if (iter < 3u) cp_reg[iter] = cp4;
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
            stream_sq += __shfl_xor_sync(0xffffffffu, stream_sq, o);
        }
        if (lane == 0u) {
            squares[0][warp] = sum_sq;
            squares[1][warp] = stream_sq;
        }
        __syncthreads();
        if (warp == 0u) {
            float total = (lane < (DSV41_FINISH_THREADS / 32u)) ? squares[0][lane] : 0.0f;
            float of_stream = (lane < (DSV41_FINISH_THREADS / 32u)) ? squares[1][lane] : 0.0f;
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, o);
                of_stream += __shfl_xor_sync(0xffffffffu, of_stream, o);
            }
            if (lane == 0u) {
                squares[0][0] = total;
                partials[(size_t)t * DSV41_MIX_SUMS + DSV41_MIX_ROWS] = of_stream;
            }
        }
        __syncthreads();
        const float rms = rsqrtf(squares[0][0] / (float)H + norm_eps);
        const uint4* w4 = reinterpret_cast<const uint4*>(norm_weight);
        uint4* n4 = reinterpret_cast<uint4*>(normed + (size_t)t * H);
        uint4* q4 = reinterpret_cast<uint4*>(quantized + (size_t)t * H);
        iter = 0u;
        for (unsigned int i = tid; i < n8; i += DSV41_FINISH_THREADS, ++iter) {
            const uint4 cp = (iter < 3u) ? cp_reg[iter] : c4[i];
            const uint4 ww = w4[i];
            const unsigned int cp_arr[4] = {cp.x, cp.y, cp.z, cp.w};
            const unsigned int ww_arr[4] = {ww.x, ww.y, ww.z, ww.w};
            unsigned int np_arr[4];
            float nv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float xv0, xv1, wv0, wv1;
                dsv41_unpack2(cp_arr[q], xv0, xv1);
                dsv41_unpack2(ww_arr[q], wv0, wv1);
                const unsigned int pair = dsv41_pack2(xv0 * rms * wv0, xv1 * rms * wv1);
                np_arr[q] = pair;
                float n0, n1;
                dsv41_unpack2(pair, n0, n1);
                nv[2 * q] = n0;
                nv[2 * q + 1] = n1;
                amax = fmaxf(amax, fmaxf(fabsf(n0), fabsf(n1)));
            }
            n4[i] = make_uint4(np_arr[0], np_arr[1], np_arr[2], np_arr[3]);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float scale = dsv41_fp8_scale(amax);
            q4[i] = make_uint4(
                dsv41_pack2(dsv41_fp8_value(nv[0], scale), dsv41_fp8_value(nv[1], scale)),
                dsv41_pack2(dsv41_fp8_value(nv[2], scale), dsv41_fp8_value(nv[3], scale)),
                dsv41_pack2(dsv41_fp8_value(nv[4], scale), dsv41_fp8_value(nv[5], scale)),
                dsv41_pack2(dsv41_fp8_value(nv[6], scale), dsv41_fp8_value(nv[7], scale)));
        }
        return;
    }
    const unsigned int half = H / 2;
    unsigned int* s32 = (unsigned int*)(streams + (size_t)t * hc * H);
    post += (size_t)t * hc;
    comb += (size_t)t * hc * hc;
    const float* pre = pre_in + (size_t)t * hc;
    unsigned int* y32 = (unsigned int*)(collapsed + (size_t)t * H);
    // Of the collapsed vector, and of the stream; cache collapsed pairs in
    // registers (up to 10 iters -> H <= 5120 at 256 threads) to skip global readback.
    unsigned int y_reg[10];
    float sum_sq = 0.0f, stream_sq = 0.0f;
    unsigned int iter = 0;
    for (unsigned int i = tid; i < half; i += DSV41_FINISH_THREADS, ++iter) {
        float v0[DSV41_HC_MAX], v1[DSV41_HC_MAX];
        for (unsigned int j = 0; j < hc; ++j) dsv41_unpack2(s32[(size_t)j * half + i], v0[j], v1[j]);
        if (x_parts) {
            const float x0 = dsv41_hc_gathered(x_parts, t, 2u * i, H, part_rows);
            const float x1 = dsv41_hc_gathered(x_parts, t, 2u * i + 1u, H, part_rows);
            unsigned int pair[DSV41_HC_MAX];
            for (unsigned int j = 0; j < hc; ++j)
                pair[j] = dsv41_pack2(dsv41_hc_expand_one(comb, v0, post[j], x0, j, hc),
                                      dsv41_hc_expand_one(comb, v1, post[j], x1, j, hc));
            for (unsigned int j = 0; j < hc; ++j) {
                s32[(size_t)j * half + i] = pair[j];
                dsv41_unpack2(pair[j], v0[j], v1[j]);
            }
        }
        float a0 = 0.0f, a1 = 0.0f;
        for (unsigned int j = 0; j < hc; ++j) {
            a0 = j == 0 ? pre[0] * v0[0] : a0 + pre[j] * v0[j];
            a1 = j == 0 ? pre[0] * v1[0] : a1 + pre[j] * v1[j];
            stream_sq += v0[j] * v0[j] + v1[j] * v1[j];
        }
        const unsigned int pair = dsv41_pack2(a0, a1);
        y32[i] = pair;
        if (iter < 10u) y_reg[iter] = pair;
        float c0, c1;
        dsv41_unpack2(pair, c0, c1);
        sum_sq += c0 * c0 + c1 * c1;
    }
    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
        stream_sq += __shfl_xor_sync(0xffffffffu, stream_sq, o);
    }
    if (lane == 0) {
        squares[0][warp] = sum_sq;
        squares[1][warp] = stream_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (DSV41_FINISH_THREADS / 32)) ? squares[0][lane] : 0.0f;
        float of_stream = (lane < (DSV41_FINISH_THREADS / 32)) ? squares[1][lane] : 0.0f;
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, o);
            of_stream += __shfl_xor_sync(0xffffffffu, of_stream, o);
        }
        if (lane == 0) {
            squares[0][0] = total;
            partials[(size_t)t * DSV41_MIX_SUMS + DSV41_MIX_ROWS] = of_stream;
        }
    }
    __syncthreads();
    const float rms = rsqrtf(squares[0][0] / (float)H + norm_eps);
    const unsigned int* w32 = (const unsigned int*)norm_weight;
    unsigned int* n32 = (unsigned int*)(normed + (size_t)t * H);
    unsigned int* q32 = (unsigned int*)(quantized + (size_t)t * H);
    iter = 0;
    for (unsigned int i = tid; i < half; i += DSV41_FINISH_THREADS, ++iter) {
        float xv0, xv1, wv0, wv1;
        dsv41_unpack2(iter < 10u ? y_reg[iter] : y32[i], xv0, xv1);
        dsv41_unpack2(w32[i], wv0, wv1);
        const unsigned int pair = dsv41_pack2(xv0 * rms * wv0, xv1 * rms * wv1);
        n32[i] = pair;
        float v0, v1;
        dsv41_unpack2(pair, v0, v1);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (unsigned int o = 8; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = dsv41_fp8_scale(amax);
        q32[i] = dsv41_pack2(dsv41_fp8_value(v0, scale), dsv41_fp8_value(v1, scale));
    }
}

// `dsv41_hc_mix_finish` from one set of sums a token: partials [T,
// DSV41_MIX_SUMS], of which `dsv41_hc_site_rows` left the stream's sum of
// squares and this fills the mix's rows, the three shares of each added from
// the GEMM's sums [T, 3 * R]. Grid (T), block 32.
extern "C" __global__ void __launch_bounds__(32) dsv41_hc_mix_rows(
    const float* __restrict__ sums,
    float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    unsigned int H,
    unsigned int hc,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    const unsigned int t = blockIdx.x, rows = (2 + hc) * hc;
    __shared__ float mix[DSV41_MIX_SUMS];
    __shared__ volatile float comb[DSV41_HC_MAX * DSV41_HC_MAX];
    if (threadIdx.x < rows) {
        const float* mine = sums + (size_t)t * 3u * rows + threadIdx.x;
        partials[(size_t)t * DSV41_MIX_SUMS + threadIdx.x] =
            (mine[0] + mine[rows]) + mine[2u * rows];
    }
    __syncthreads();
    dsv41_hc_coefficients(
        partials + (size_t)t * DSV41_MIX_SUMS, 1, mix, comb, threadIdx.x, H, hc, sinkhorn_iters,
        norm_eps, hc_eps, hc_scale, hc_base, pre_out + (size_t)t * hc, post_out + (size_t)t * hc,
        comb_out + (size_t)t * hc * hc);
}

// Where a pass starts: every copy of each token's stream its embedding, and
// each token's coefficients the identity mix, which collapses to the first
// copy. tokens [rows, hidden] BF16, streams [rows, copies, hidden] BF16, pre
// [rows, copies] FP32. hidden % 8 == 0. One thread 8 values of a token.
extern "C" __global__ void dsv41_hc_start(
    const uint4* __restrict__ tokens,
    uint4* __restrict__ streams,
    float* __restrict__ pre,
    unsigned int rows,
    unsigned int hidden,
    unsigned int copies) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int per = hidden / 8u;
    if (i >= (size_t)rows * per) return;
    const size_t row = i / per, at = i % per;
    const uint4 v = tokens[i];
    for (unsigned int copy = 0; copy < copies; ++copy)
        streams[(row * copies + copy) * per + at] = v;
    if (at < copies) pre[row * copies + at] = at == 0 ? 1.0f : 0.0f;
}

// Fast critical-path HC site prep (ZERO `hc_fn` reads!): optional
// `expand_parts` + `collapse` + `rms_norm` + fused MXFP8 `(act_q, act_sf)` in
// ONE single vectorized `uint4` pass (640 threads = 20 warps for H=5120 -> 1
// pass of 8 BF16/thread, zero loop, zero fdiv/ldexpf/rintf/udiv). Pair with
// async `dsv41_hc_mix_fast` + `dsv41_hc_mix_finish_fast` overlapped with RDMA.
// Grid (T), Block (H/8 when H/8 <= 1024 and % 32 == 0, else 256).
// Requires `H % 32 == 0` and `hc <= 4`.
extern "C" __global__ void __launch_bounds__(640) dsv41_hc_prep_mx(
    const __nv_bfloat16* __restrict__ x_parts,
    __nv_bfloat16* streams,
    const float* __restrict__ pre_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ quantized,
    unsigned char* __restrict__ act_q,
    unsigned char* __restrict__ act_sf,
    unsigned int H,
    unsigned int hc,
    unsigned int part_rows,
    float norm_eps) {
    atlas_pdl_enter_serial();
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int t = blockIdx.x, n8 = H >> 3;
    const unsigned int part_n8 = n8 >> 2;
    __shared__ float squares[32];

    float pr[DSV41_HC_MAX];
    float po[DSV41_HC_MAX];
    float co[DSV41_HC_MAX * DSV41_HC_MAX];
    #pragma unroll
    for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
        pr[j] = (j < hc) ? pre_in[(size_t)t * hc + j] : 0.0f;
        po[j] = (x_parts && j < hc) ? post[(size_t)t * hc + j] : 0.0f;
        #pragma unroll
        for (unsigned int i = 0u; i < DSV41_HC_MAX; ++i) {
            co[j * DSV41_HC_MAX + i] =
                (x_parts && j < hc && i < hc) ? comb[(size_t)t * hc * hc + j * hc + i] : 0.0f;
        }
    }

    uint4* st4 = reinterpret_cast<uint4*>(streams + (size_t)t * hc * H);
    const uint4* xp4 = reinterpret_cast<const uint4*>(x_parts);
    uint4* c4 = collapsed ? reinterpret_cast<uint4*>(collapsed + (size_t)t * H) : nullptr;
    uint4 cp_reg[3];
    float sum_sq = 0.0f;
    unsigned int iter = 0u;
    for (unsigned int i = tid; i < n8; i += blockDim.x, ++iter) {
        uint4 sv[DSV41_HC_MAX];
        #pragma unroll
        for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
            if (j < hc) sv[j] = st4[(size_t)j * n8 + i];
        }
        uint4 x8 = make_uint4(0u, 0u, 0u, 0u);
        if (xp4) {
            const unsigned int p = i / part_n8;
            const unsigned int pi = i - p * part_n8;
            x8 = xp4[((size_t)p * part_rows + t) * part_n8 + pi];
        }
        unsigned int out_cp[4];
        unsigned int out_st[DSV41_HC_MAX][4];
        const unsigned int x_arr[4] = {x8.x, x8.y, x8.z, x8.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v0[DSV41_HC_MAX], v1[DSV41_HC_MAX];
            if (xp4) {
                float rv0[DSV41_HC_MAX], rv1[DSV41_HC_MAX];
                #pragma unroll
                for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                    if (j < hc) {
                        const unsigned int raw =
                            (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                        dsv41_unpack2(raw, rv0[j], rv1[j]);
                    }
                }
                float xd0, xd1;
                dsv41_unpack2(x_arr[q], xd0, xd1);
                #pragma unroll
                for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                    if (j < hc) {
                        float m0 = co[j] * rv0[0], m1 = co[j] * rv1[0];
                        #pragma unroll
                        for (unsigned int ci = 1u; ci < DSV41_HC_MAX; ++ci) {
                            if (ci < hc) {
                                const float c_ij = co[ci * DSV41_HC_MAX + j];
                                m0 += c_ij * rv0[ci];
                                m1 += c_ij * rv1[ci];
                            }
                        }
                        const unsigned int pk = dsv41_pack2(po[j] * xd0 + m0, po[j] * xd1 + m1);
                        out_st[j][q] = pk;
                        dsv41_unpack2(pk, v0[j], v1[j]);
                    }
                }
            } else {
                #pragma unroll
                for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                    if (j < hc) {
                        const unsigned int raw =
                            (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                        dsv41_unpack2(raw, v0[j], v1[j]);
                    }
                }
            }
            float a0 = pr[0] * v0[0], a1 = pr[0] * v1[0];
            #pragma unroll
            for (unsigned int j = 1u; j < DSV41_HC_MAX; ++j) {
                if (j < hc) {
                    a0 += pr[j] * v0[j];
                    a1 += pr[j] * v1[j];
                }
            }
            const unsigned int cp = dsv41_pack2(a0, a1);
            out_cp[q] = cp;
            float cv0, cv1;
            dsv41_unpack2(cp, cv0, cv1);
            sum_sq += cv0 * cv0 + cv1 * cv1;
        }
        if (xp4) {
            #pragma unroll
            for (unsigned int j = 0u; j < DSV41_HC_MAX; ++j) {
                if (j < hc) {
                    st4[(size_t)j * n8 + i] =
                        make_uint4(out_st[j][0], out_st[j][1], out_st[j][2], out_st[j][3]);
                }
            }
        }
        const uint4 cp4 = make_uint4(out_cp[0], out_cp[1], out_cp[2], out_cp[3]);
        if (c4) c4[i] = cp4;
        if (iter < 3u) cp_reg[iter] = cp4;
    }

    #pragma unroll
    for (unsigned int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    if (lane == 0u) squares[warp] = sum_sq;
    __syncthreads();
    const unsigned int n_warps = blockDim.x >> 5;
    if (warp == 0u) {
        float total = (lane < n_warps) ? squares[lane] : 0.0f;
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
        if (lane == 0u) squares[0] = total;
    }
    __syncthreads();

    const float rms = rsqrtf(squares[0] / (float)H + norm_eps);
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_weight);
    uint4* n4 = reinterpret_cast<uint4*>(normed + (size_t)t * H);
    uint4* q4 = quantized ? reinterpret_cast<uint4*>(quantized + (size_t)t * H) : nullptr;
    uint2* aq8 = act_q ? reinterpret_cast<uint2*>(act_q + (size_t)t * H) : nullptr;
    unsigned char* asf = act_sf ? (act_sf + (size_t)t * (H >> 5)) : nullptr;

    iter = 0u;
    for (unsigned int i = tid; i < n8; i += blockDim.x, ++iter) {
        const uint4 cp = (iter < 3u) ? cp_reg[iter] : c4[i];
        const uint4 ww = w4[i];
        const unsigned int cp_arr[4] = {cp.x, cp.y, cp.z, cp.w};
        const unsigned int ww_arr[4] = {ww.x, ww.y, ww.z, ww.w};
        unsigned int np_arr[4];
        float nv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float xv0, xv1, wv0, wv1;
            dsv41_unpack2(cp_arr[q], xv0, xv1);
            dsv41_unpack2(ww_arr[q], wv0, wv1);
            const unsigned int pair = dsv41_pack2(xv0 * rms * wv0, xv1 * rms * wv1);
            np_arr[q] = pair;
            float n0, n1;
            dsv41_unpack2(pair, n0, n1);
            nv[2 * q] = n0;
            nv[2 * q + 1] = n1;
            amax = fmaxf(amax, fmaxf(fabsf(n0), fabsf(n1)));
        }
        n4[i] = make_uint4(np_arr[0], np_arr[1], np_arr[2], np_arr[3]);
        // 4 consecutive threads = 32 consecutive elements = 1 MXFP8 scale block.
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (aq8) {
            const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
            const float inv_s = dsv41_fp8_inv_scale(sf_byte);
            const unsigned short b0 = dsv41_cvt_f32x2_e4m3x2(nv[0] * inv_s, nv[1] * inv_s);
            const unsigned short b1 = dsv41_cvt_f32x2_e4m3x2(nv[2] * inv_s, nv[3] * inv_s);
            const unsigned short b2 = dsv41_cvt_f32x2_e4m3x2(nv[4] * inv_s, nv[5] * inv_s);
            const unsigned short b3 = dsv41_cvt_f32x2_e4m3x2(nv[6] * inv_s, nv[7] * inv_s);
            aq8[i] = make_uint2(
                (unsigned int)b0 | ((unsigned int)b1 << 16),
                (unsigned int)b2 | ((unsigned int)b3 << 16));
            if ((lane & 3u) == 0u) asf[i >> 2] = sf_byte;
        } else if (q4) {
            const float scale = dsv41_fp8_scale(amax);
            q4[i] = make_uint4(
                dsv41_pack2(dsv41_fp8_value(nv[0], scale), dsv41_fp8_value(nv[1], scale)),
                dsv41_pack2(dsv41_fp8_value(nv[2], scale), dsv41_fp8_value(nv[3], scale)),
                dsv41_pack2(dsv41_fp8_value(nv[4], scale), dsv41_fp8_value(nv[5], scale)),
                dsv41_pack2(dsv41_fp8_value(nv[6], scale), dsv41_fp8_value(nv[7], scale)));
        }
    }
}

// Single-wave 240 GB/s HC mix projection (`H % 128 == 0`, `hc == 4`, `1 <= T <= 64`):
// Grid (H / 128, 1, 1) = 40 CTAs (1 wave on GB10's 48 SMs!), Block 256
// (8 warps = 3 hc_fn rows/warp). Streams `hc_fn` (1.96 MB) ONCE from DRAM for ALL T
// tokens instead of `ceil(T / 8)` times (5x less DRAM traffic at C=8!), using smem for
// `T <= 8` and L1/L2-hot `__ldg` reads across `b = 0..T` for `T > 8`.
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_hc_mix_fast(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ hc_fn,
    float* __restrict__ partials,
    unsigned int H,
    unsigned int hc,
    unsigned int T) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int col_base = blockIdx.x * 128u;
    const unsigned int n_blocks = gridDim.x;
    if (T == 0u) return;

    __shared__ __nv_bfloat16 sm_v[DSV41_HC_BATCH][DSV41_HC_MAX][128];
    __shared__ float sq_red[4][DSV41_HC_BATCH];
    const bool use_smem = (T <= DSV41_HC_BATCH);

    for (unsigned int t0 = 0u; t0 < T; t0 += DSV41_HC_BATCH) {
        const unsigned int cnt = (t0 + DSV41_HC_BATCH <= T) ? DSV41_HC_BATCH : (T - t0);
        if (tid < 128u) {
            const unsigned int d = col_base + tid;
            for (unsigned int b = 0u; b < cnt; ++b) {
                const __nv_bfloat16* st = streams + (size_t)(t0 + b) * hc * H;
                float s = 0.0f;
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    const __nv_bfloat16 raw = st[j * H + d];
                    if (use_smem) sm_v[b][j][tid] = raw;
                    const float fv = __bfloat162float(raw);
                    s += fv * fv;
                }
                #pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0u) sq_red[warp][b] = s;
            }
        }
        __syncthreads();
        if (tid < cnt) {
            partials[((size_t)(t0 + tid) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + DSV41_MIX_ROWS] =
                (sq_red[0][tid] + sq_red[1][tid]) + (sq_red[2][tid] + sq_red[3][tid]);
        }
        if (t0 + DSV41_HC_BATCH < T) __syncthreads();
    }

    const unsigned int mix_hc = (2u + hc) * hc;
    const unsigned int hc_dim = hc * H;
    const unsigned int col_lane = col_base + lane * 4u;
    if (warp < mix_hc) {
        auto load_m = [&](unsigned int m, float4 (&w)[4]) {
            const float* fn_row = hc_fn + (size_t)m * hc_dim + col_lane;
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(w[j].x), "=f"(w[j].y), "=f"(w[j].z), "=f"(w[j].w)
                             : "l"(fn_row + (size_t)j * H));
            }
        };
        float4 w_cur[4], w_nxt[4];
        load_m(warp, w_cur);
        for (unsigned int m = warp; m < mix_hc; m += 8u) {
            if (m + 8u < mix_hc) load_m(m + 8u, w_nxt);
            for (unsigned int b = 0u; b < T; ++b) {
                float sum_b = 0.0f;
                const __nv_bfloat16* st_b = streams + (size_t)b * hc_dim + col_lane;
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    const uint2 raw = use_smem
                        ? *reinterpret_cast<const uint2*>(&sm_v[b][j][lane * 4u])
                        : __ldg(reinterpret_cast<const uint2*>(st_b + (size_t)j * H));
                    float v0, v1, v2, v3;
                    dsv41_unpack2(raw.x, v0, v1);
                    dsv41_unpack2(raw.y, v2, v3);
                    sum_b += (w_cur[j].x * v0 + w_cur[j].y * v1) +
                             (w_cur[j].z * v2 + w_cur[j].w * v3);
                }
                #pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1)
                    sum_b += __shfl_xor_sync(0xffffffffu, sum_b, o);
                if (lane == 0u)
                    partials[((size_t)b * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = sum_b;
            }
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) w_cur[j] = w_nxt[j];
        }
    }
}

// Finish `dsv41_hc_mix_fast` (`n_blocks = H / 128`): 1 warp per token.
// Grid (T), Block 32.
extern "C" __global__ void __launch_bounds__(32) dsv41_hc_mix_finish_fast(
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    unsigned int H,
    unsigned int hc,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, n_blocks = H / 128u;
    __shared__ float mix[DSV41_MIX_SUMS];
    __shared__ volatile float comb[DSV41_HC_MAX * DSV41_HC_MAX];
    dsv41_hc_coefficients(
        partials + (size_t)t * n_blocks * DSV41_MIX_SUMS, n_blocks, mix, comb, threadIdx.x, H, hc,
        sinkhorn_iters, norm_eps, hc_eps, hc_scale, hc_base, pre_out + (size_t)t * hc,
        post_out + (size_t)t * hc, comb_out + (size_t)t * hc * hc);
}

// Single-kernel fused FP32 HC mix + Sinkhorn-20 finish for decode/verify
// (`1 <= T <= 64`, `H % 128 == 0`, `hc == 4`): `H / 128 = 40` CTAs fit in a
// single wave on 48 SMs (leaving 8 SMs free for concurrent RDMA + L2PF),
// caching up to 32 tokens in 32 KiB SMEM (1 pass of `hc_fn` for all C=1..C=8,
// 4-token unrolled dot products, zero global `streams` re-reads, zero PDL
// collision with `wo_b`/`moe_down`, 100% hidden inside RDMA AR).
// Grid (H / 128, 1, 1), Block 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_hc_mix_fused(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ hc_fn,
    float* __restrict__ partials,
    unsigned int* __restrict__ counter,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    unsigned int H,
    unsigned int hc,
    unsigned int T,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    atlas_pdl_enter();
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int col_base = blockIdx.x * 128u;
    const unsigned int n_blocks = gridDim.x;
    if (T == 0u || T > 64u) return;

    __shared__ __nv_bfloat16 sm_v[32][DSV41_HC_MAX][128];
    __shared__ float sm_mix[8][DSV41_MIX_SUMS];
    __shared__ volatile float sm_comb[8][DSV41_HC_MAX * DSV41_HC_MAX];
    __shared__ int is_last;

    const unsigned int mix_hc = (2u + hc) * hc;
    const unsigned int hc_dim = hc * H;
    const unsigned int col_lane = col_base + lane * 4u;

    for (unsigned int t0 = 0u; t0 < T; t0 += 32u) {
        const unsigned int cnt = (t0 + 32u <= T) ? 32u : (T - t0);
        // All 8 warps cooperatively stage `streams[t0..t0+cnt]` once into 32 KiB SMEM
        // via coalesced 256B/warp `uint2` loads and compute per-token sum-of-squares.
        for (unsigned int b = warp; b < cnt; b += 8u) {
            const __nv_bfloat16* st_b = streams + (size_t)(t0 + b) * hc_dim + col_lane;
            float s = 0.0f;
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                const uint2 raw = *reinterpret_cast<const uint2*>(st_b + (size_t)j * H);
                *reinterpret_cast<uint2*>(&sm_v[b][j][lane * 4u]) = raw;
                float v0, v1, v2, v3;
                dsv41_unpack2(raw.x, v0, v1);
                dsv41_unpack2(raw.y, v2, v3);
                s += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
            }
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u) {
                partials[((size_t)(t0 + b) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS +
                         DSV41_MIX_ROWS] = s;
            }
        }
        __syncthreads();

        if (warp < mix_hc) {
            auto load_m = [&](unsigned int m, float4 (&w)[4]) {
                const float* fn_row = hc_fn + (size_t)m * hc_dim + col_lane;
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(w[j].x), "=f"(w[j].y), "=f"(w[j].z), "=f"(w[j].w)
                                 : "l"(fn_row + (size_t)j * H));
                }
            };
            float4 w_cur[4], w_nxt[4];
            load_m(warp, w_cur);
            for (unsigned int m = warp; m < mix_hc; m += 8u) {
                if (m + 8u < mix_hc) load_m(m + 8u, w_nxt);
                unsigned int b = 0u;
                for (; b + 3u < cnt; b += 4u) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j) {
                        const uint2 r0 = *reinterpret_cast<const uint2*>(&sm_v[b + 0u][j][lane * 4u]);
                        const uint2 r1 = *reinterpret_cast<const uint2*>(&sm_v[b + 1u][j][lane * 4u]);
                        const uint2 r2 = *reinterpret_cast<const uint2*>(&sm_v[b + 2u][j][lane * 4u]);
                        const uint2 r3 = *reinterpret_cast<const uint2*>(&sm_v[b + 3u][j][lane * 4u]);
                        float a0, a1, a2, a3;
                        dsv41_unpack2(r0.x, a0, a1); dsv41_unpack2(r0.y, a2, a3);
                        s0 += (w_cur[j].x * a0 + w_cur[j].y * a1) + (w_cur[j].z * a2 + w_cur[j].w * a3);
                        dsv41_unpack2(r1.x, a0, a1); dsv41_unpack2(r1.y, a2, a3);
                        s1 += (w_cur[j].x * a0 + w_cur[j].y * a1) + (w_cur[j].z * a2 + w_cur[j].w * a3);
                        dsv41_unpack2(r2.x, a0, a1); dsv41_unpack2(r2.y, a2, a3);
                        s2 += (w_cur[j].x * a0 + w_cur[j].y * a1) + (w_cur[j].z * a2 + w_cur[j].w * a3);
                        dsv41_unpack2(r3.x, a0, a1); dsv41_unpack2(r3.y, a2, a3);
                        s3 += (w_cur[j].x * a0 + w_cur[j].y * a1) + (w_cur[j].z * a2 + w_cur[j].w * a3);
                    }
                    #pragma unroll
                    for (unsigned int o = 16; o > 0; o >>= 1) {
                        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
                        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
                    }
                    if (lane == 0u) {
                        partials[((size_t)(t0 + b + 0u) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = s0;
                        partials[((size_t)(t0 + b + 1u) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = s1;
                        partials[((size_t)(t0 + b + 2u) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = s2;
                        partials[((size_t)(t0 + b + 3u) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = s3;
                    }
                }
                for (; b < cnt; ++b) {
                    float sum_b = 0.0f;
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(&sm_v[b][j][lane * 4u]);
                        float v0, v1, v2, v3;
                        dsv41_unpack2(raw.x, v0, v1);
                        dsv41_unpack2(raw.y, v2, v3);
                        sum_b += (w_cur[j].x * v0 + w_cur[j].y * v1) +
                                 (w_cur[j].z * v2 + w_cur[j].w * v3);
                    }
                    #pragma unroll
                    for (unsigned int o = 16; o > 0; o >>= 1)
                        sum_b += __shfl_xor_sync(0xffffffffu, sum_b, o);
                    if (lane == 0u)
                        partials[((size_t)(t0 + b) * n_blocks + blockIdx.x) * DSV41_MIX_SUMS + m] = sum_b;
                }
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) w_cur[j] = w_nxt[j];
            }
        }
        if (t0 + 32u < T) __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned int old = atomicAdd(counter, 1u);
        is_last = (old == n_blocks - 1u);
        if (is_last) *counter = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    for (unsigned int t = warp; t < T; t += 8u) {
        dsv41_hc_coefficients(
            partials + (size_t)t * n_blocks * DSV41_MIX_SUMS, n_blocks, sm_mix[warp],
            sm_comb[warp], lane, H, hc, sinkhorn_iters, norm_eps, hc_eps, hc_scale, hc_base,
            pre_out + (size_t)t * hc, post_out + (size_t)t * hc,
            comb_out + (size_t)t * hc * hc);
    }
}

static __device__ __forceinline__ uint4 dsv41_hc_ld_u4_ef(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ void dsv41_hc_st_u4_ef(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

static __device__ __forceinline__ void dsv41_hc_cp_async16(void* smem_dst, const void* gmem_src) {
    const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(gmem_src)
                 : "memory");
}

static __device__ __forceinline__ void dsv41_hc_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* smem_ptr) {
    const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

static __device__ __forceinline__ void dsv41_hc_mma_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Single-pass super-fused prefill Hyper-Connections site (`hc == 4`, `H % 64 == 0`):
// Super-fused prefill Hyper-Connections site (`copies == 4`, `H % 64 == 0`):
// fuses optional `expand_parts` + `collapse` + tensor-core 3xBF16 `hc_fn` mix
// (ZERO second DRAM sweep of `streams`!) + Warp-16 Sinkhorn-20 + `RMSNorm` +
// coalesced `uint4` MXFP8 `(gemm_q, gemm_sf, raw_sf)` / optional `quantized`.
// Template `NT` (1 or 4): number of 16-row tiles per CTA super-tile that reuse
// each `36 KB` `smB_u4` `hc_fn_swz` block (`NT=4` cuts `hc_fn` traffic 4x on
// large encoder prefills while keeping <= 48 KB SMEM for 2 CTAs/SM).
template <unsigned int NT>
static __device__ __forceinline__ void dsv41_hc_site_rows_fused_impl(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ x_parts,
    const uint4* __restrict__ hc_fn_swz,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ pre_in,
    float* __restrict__ pre_out,
    float* __restrict__ post,
    float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* __restrict__ x_scratch,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ quantized,
    unsigned char* __restrict__ gemm_q,
    unsigned char* __restrict__ gemm_sf,
    unsigned char* __restrict__ raw_sf,
    unsigned int tokens,
    unsigned int H,
    unsigned int part_rows,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    unsigned int inner_pad,
    unsigned int use_scratch) {
    constexpr unsigned int M_TILE = 16u;
    constexpr unsigned int M_SUPER = M_TILE * NT;
    constexpr unsigned int K_STEP = 64u;
    const unsigned int tid = threadIdx.x;
    const unsigned int role = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int wn = role * 8u;
    const unsigned int row_u = tid >> 3;
    const unsigned int c8 = tid & 7u;
    const unsigned int row_swz_u = c8 ^ (row_u & 7u);

    const unsigned int a_row = lane & 15u, a_swz = a_row & 7u, a_c1 = lane >> 4;
    const unsigned int b_row = wn + (lane & 7u), b_swz = b_row & 7u, b_c3 = (lane >> 3) & 3u;

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_post[M_SUPER][4];
    __shared__ float sm_pre[M_SUPER][4];
    __shared__ float sm_rsqrt[M_SUPER];
    __shared__ float sm_x_rsqrt[M_SUPER];

    const unsigned int n_blks = H >> 6;
    const unsigned int k_blocks = H >> 5;
    const unsigned int part_n8 = H >> 5;
    const unsigned int total_super = (tokens + M_SUPER - 1u) / M_SUPER;
    const uint4* xp4 = x_parts ? reinterpret_cast<const uint4*>(x_parts) : nullptr;
    uint4* smB_flat = &smB_u4[0][0][0][0];
    __nv_bfloat16* x_tmp_ptr = use_scratch ? x_scratch : collapsed;

    for (unsigned int st = blockIdx.x; st < total_super; st += gridDim.x) {
        const unsigned int m_super = st * M_SUPER;
        for (unsigned int u = tid; u < M_SUPER * 4u; u += 128u) {
            const unsigned int r = u >> 2, c = u & 3u, gm = m_super + r;
            const bool valid = gm < tokens;
            sm_pre[r][c] = valid ? __ldg(pre_in + (size_t)gm * 4u + c) : 0.0f;
            if (xp4) {
                sm_post[r][c] = valid ? __ldg(post + (size_t)gm * 4u + c) : 0.0f;
            }
        }
        __syncthreads();

        float d0[NT], d1[NT], d2[NT], d3[NT];
        float dm0[NT], dm1[NT], dm2[NT], dm3[NT];
        float dl0[NT], dl1[NT], dl2[NT], dl3[NT];
        float sq_h4_acc[NT], sq_x_acc[NT];
        #pragma unroll
        for (unsigned int s = 0u; s < NT; ++s) {
            d0[s] = 0.0f; d1[s] = 0.0f; d2[s] = 0.0f; d3[s] = 0.0f;
            dm0[s] = 0.0f; dm1[s] = 0.0f; dm2[s] = 0.0f; dm3[s] = 0.0f;
            dl0[s] = 0.0f; dl1[s] = 0.0f; dl2[s] = 0.0f; dl3[s] = 0.0f;
            sq_h4_acc[s] = 0.0f;
            sq_x_acc[s] = 0.0f;
        }

        for (unsigned int d_blk = 0u; d_blk < n_blks; ++d_blk) {
            const uint4* w_blk = hc_fn_swz + (size_t)d_blk * 2304ull;
            #pragma unroll
            for (unsigned int u = 0u; u < 18u; ++u) {
                dsv41_hc_cp_async16(smB_flat + u * 128u + tid, w_blk + u * 128u + tid);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            const unsigned int col = (d_blk << 6) + (c8 << 3);
            #pragma unroll
            for (unsigned int s = 0u; s < NT; ++s) {
                const unsigned int r_loc = s * M_TILE + row_u;
                const unsigned int gm_u = m_super + r_loc;
                if (gm_u < tokens) {
                    const size_t h4_base_u = (size_t)gm_u * 4u * H;
                    const size_t x_tmp_base_u = use_scratch
                        ? (((size_t)blockIdx.x * M_SUPER + r_loc) * H)
                        : ((size_t)gm_u * H);
                    const float pm0 = sm_pre[r_loc][0], pm1 = sm_pre[r_loc][1];
                    const float pm2 = sm_pre[r_loc][2], pm3 = sm_pre[r_loc][3];
                    const uint4 v0 = dsv41_hc_ld_u4_ef(streams + h4_base_u + 0u * H + col);
                    const uint4 v1 = dsv41_hc_ld_u4_ef(streams + h4_base_u + 1u * H + col);
                    const uint4 v2 = dsv41_hc_ld_u4_ef(streams + h4_base_u + 2u * H + col);
                    const uint4 v3 = dsv41_hc_ld_u4_ef(streams + h4_base_u + 3u * H + col);
                    uint4 sv[4] = {v0, v1, v2, v3};
                    unsigned int out_cp[4];
                    if (xp4) {
                        const unsigned int i8 = (d_blk << 3) + c8;
                        const size_t x_idx = (part_rows == 0u)
                            ? ((size_t)gm_u * (H >> 3) + i8)
                            : (((size_t)(i8 / part_n8) * part_rows + gm_u) * part_n8 + (i8 % part_n8));
                        const uint4 x8 = dsv41_hc_ld_u4_ef(xp4 + x_idx);
                        const unsigned int x_arr[4] = {x8.x, x8.y, x8.z, x8.w};
                        const float* cb = comb + (size_t)gm_u * 16u;
                        const float c00 = __ldg(cb + 0u),  c01 = __ldg(cb + 1u),  c02 = __ldg(cb + 2u),  c03 = __ldg(cb + 3u);
                        const float c10 = __ldg(cb + 4u),  c11 = __ldg(cb + 5u),  c12 = __ldg(cb + 6u),  c13 = __ldg(cb + 7u);
                        const float c20 = __ldg(cb + 8u),  c21 = __ldg(cb + 9u),  c22 = __ldg(cb + 10u), c23 = __ldg(cb + 11u);
                        const float c30 = __ldg(cb + 12u), c31 = __ldg(cb + 13u), c32 = __ldg(cb + 14u), c33 = __ldg(cb + 15u);
                        const float po0 = sm_post[r_loc][0], po1 = sm_post[r_loc][1];
                        const float po2 = sm_post[r_loc][2], po3 = sm_post[r_loc][3];
                        unsigned int out_st[4][4];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float rv0[4], rv1[4], nv0[4], nv1[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const unsigned int raw =
                                    (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                                dsv41_unpack2(raw, rv0[j], rv1[j]);
                            }
                            float xd0, xd1;
                            dsv41_unpack2(x_arr[q], xd0, xd1);
                            const float m0_0 = c00 * rv0[0] + c10 * rv0[1] + c20 * rv0[2] + c30 * rv0[3];
                            const float m1_0 = c00 * rv1[0] + c10 * rv1[1] + c20 * rv1[2] + c30 * rv1[3];
                            const unsigned int pk0 = dsv41_pack2(po0 * xd0 + m0_0, po0 * xd1 + m1_0);
                            out_st[0][q] = pk0; dsv41_unpack2(pk0, nv0[0], nv1[0]);
                            const float m0_1 = c01 * rv0[0] + c11 * rv0[1] + c21 * rv0[2] + c31 * rv0[3];
                            const float m1_1 = c01 * rv1[0] + c11 * rv1[1] + c21 * rv1[2] + c31 * rv1[3];
                            const unsigned int pk1 = dsv41_pack2(po1 * xd0 + m0_1, po1 * xd1 + m1_1);
                            out_st[1][q] = pk1; dsv41_unpack2(pk1, nv0[1], nv1[1]);
                            const float m0_2 = c02 * rv0[0] + c12 * rv0[1] + c22 * rv0[2] + c32 * rv0[3];
                            const float m1_2 = c02 * rv1[0] + c12 * rv1[1] + c22 * rv1[2] + c32 * rv1[3];
                            const unsigned int pk2 = dsv41_pack2(po2 * xd0 + m0_2, po2 * xd1 + m1_2);
                            out_st[2][q] = pk2; dsv41_unpack2(pk2, nv0[2], nv1[2]);
                            const float m0_3 = c03 * rv0[0] + c13 * rv0[1] + c23 * rv0[2] + c33 * rv0[3];
                            const float m1_3 = c03 * rv1[0] + c13 * rv1[1] + c23 * rv1[2] + c33 * rv1[3];
                            const unsigned int pk3 = dsv41_pack2(po3 * xd0 + m0_3, po3 * xd1 + m1_3);
                            out_st[3][q] = pk3; dsv41_unpack2(pk3, nv0[3], nv1[3]);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                sq_h4_acc[s] += nv0[j] * nv0[j] + nv1[j] * nv1[j];
                            const unsigned int cp = dsv41_pack2(
                                pm0 * nv0[0] + pm1 * nv0[1] + pm2 * nv0[2] + pm3 * nv0[3],
                                pm0 * nv1[0] + pm1 * nv1[1] + pm2 * nv1[2] + pm3 * nv1[3]);
                            out_cp[q] = cp;
                            float cv0, cv1;
                            dsv41_unpack2(cp, cv0, cv1);
                            sq_x_acc[s] += cv0 * cv0 + cv1 * cv1;
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 st_v =
                                make_uint4(out_st[j][0], out_st[j][1], out_st[j][2], out_st[j][3]);
                            dsv41_hc_st_u4_ef(streams + h4_base_u + (size_t)j * H + col, st_v);
                            smA_u4[j][row_u][row_swz_u] = st_v;
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) smA_u4[j][row_u][row_swz_u] = sv[j];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float v0q[4], v1q[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const unsigned int raw =
                                    (q == 0) ? sv[j].x : (q == 1) ? sv[j].y : (q == 2) ? sv[j].z : sv[j].w;
                                dsv41_unpack2(raw, v0q[j], v1q[j]);
                                sq_h4_acc[s] += v0q[j] * v0q[j] + v1q[j] * v1q[j];
                            }
                            const unsigned int cp = dsv41_pack2(
                                pm0 * v0q[0] + pm1 * v0q[1] + pm2 * v0q[2] + pm3 * v0q[3],
                                pm0 * v1q[0] + pm1 * v1q[1] + pm2 * v1q[2] + pm3 * v1q[3]);
                            out_cp[q] = cp;
                            float cv0, cv1;
                            dsv41_unpack2(cp, cv0, cv1);
                            sq_x_acc[s] += cv0 * cv0 + cv1 * cv1;
                        }
                    }
                    const uint4 cp4 = make_uint4(out_cp[0], out_cp[1], out_cp[2], out_cp[3]);
                    *reinterpret_cast<uint4*>(x_tmp_ptr + x_tmp_base_u + col) = cp4;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        smA_u4[j][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (s == 0u) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                __syncthreads();

                if (role < 3u) {
                    float ld0 = d0[s], ld1 = d1[s], ld2 = d2[s], ld3 = d3[s];
                    float ldm0 = dm0[s], ldm1 = dm1[s], ldm2 = dm2[s], ldm3 = dm3[s];
                    float ldl0 = dl0[s], ldl1 = dl1[s], ldl2 = dl2[s], ldl3 = dl3[s];
                    #pragma unroll
                    for (unsigned int r = 0u; r < 4u; ++r) {
                        #pragma unroll
                        for (unsigned int ks2 = 0u; ks2 < 2u; ++ks2) {
                            const unsigned int c4 = ks2 * 4u;
                            unsigned int a0, a1, a2, a3, na0, na1, na2, na3, b0, b1, b2, b3;
                            dsv41_hc_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                            dsv41_hc_ldmatrix_x4(
                                na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2u + a_c1) ^ a_swz]);
                            dsv41_hc_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                            dsv41_hc_mma_bf16(ld0, ld1, ld2, ld3, a0, a1, a2, a3, b0, b1);
                            dsv41_hc_mma_bf16(ld0, ld1, ld2, ld3, na0, na1, na2, na3, b2, b3);
                            dsv41_hc_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                            dsv41_hc_mma_bf16(ldm0, ldm1, ldm2, ldm3, a0, a1, a2, a3, b0, b1);
                            dsv41_hc_mma_bf16(ldm0, ldm1, ldm2, ldm3, na0, na1, na2, na3, b2, b3);
                            dsv41_hc_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                            dsv41_hc_mma_bf16(ldl0, ldl1, ldl2, ldl3, a0, a1, a2, a3, b0, b1);
                            dsv41_hc_mma_bf16(ldl0, ldl1, ldl2, ldl3, na0, na1, na2, na3, b2, b3);
                        }
                    }
                    d0[s] = ld0; d1[s] = ld1; d2[s] = ld2; d3[s] = ld3;
                    dm0[s] = ldm0; dm1[s] = ldm1; dm2[s] = ldm2; dm3[s] = ldm3;
                    dl0[s] = ldl0; dl1[s] = ldl1; dl2[s] = ldl2; dl3[s] = ldl3;
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (unsigned int s = 0u; s < NT; ++s) {
            float sh = sq_h4_acc[s], sx = sq_x_acc[s];
            #pragma unroll
            for (unsigned int off = 4u; off > 0u; off >>= 1) {
                sh += __shfl_xor_sync(0xffffffffu, sh, off);
                sx += __shfl_xor_sync(0xffffffffu, sx, off);
            }
            if (c8 == 0u) {
                sm_rsqrt[s * M_TILE + row_u] = rsqrtf(sh / (float)(4u * H) + norm_eps);
                sm_x_rsqrt[s * M_TILE + row_u] = rsqrtf(sx / (float)H + norm_eps);
            }
        }
        __syncthreads();

        float* sm_mix = reinterpret_cast<float*>(&smB_u4[0][0][0][0]);
        if (role < 3u) {
            const unsigned int c0 = wn + t * 2u;
            #pragma unroll
            for (unsigned int s = 0u; s < NT; ++s) {
                const unsigned int r0 = s * M_TILE + g, r1 = r0 + 8u;
                const float rs0 = sm_rsqrt[r0], rs1 = sm_rsqrt[r1];
                sm_mix[r0 * 24u + c0] = ((d0[s] + dm0[s]) + dl0[s]) * rs0;
                sm_mix[r0 * 24u + c0 + 1u] = ((d1[s] + dm1[s]) + dl1[s]) * rs0;
                sm_mix[r1 * 24u + c0] = ((d2[s] + dm2[s]) + dl2[s]) * rs1;
                sm_mix[r1 * 24u + c0 + 1u] = ((d3[s] + dm3[s]) + dl3[s]) * rs1;
            }
        }
        __syncthreads();

        // Fused Warp-16 Sinkhorn-20 across all M_SUPER rows (8 half-warps x 2*NT passes).
        {
            const unsigned int hw_id = tid >> 4;
            const unsigned int sl = tid & 15u;
            const unsigned int base_lane = tid & 16u;
            const unsigned int hmask = base_lane ? 0xffff0000u : 0x0000ffffu;
            const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
            const unsigned int r = sl >> 2, c = sl & 3u, r_base = base_lane + (r << 2);
            #pragma unroll 1
            for (unsigned int p = 0u; p < 2u * NT; ++p) {
                const unsigned int rl = p * 8u + hw_id;
                const unsigned int gm = m_super + rl;
                if (gm < tokens) {
                    const float* mx = sm_mix + rl * 24u;
                    if (sl < 4u) {
                        pre_out[(size_t)gm * 4u + sl] =
                            dsv41_sigmoid(mx[sl] * sc0 + hc_base[sl]) + hc_eps;
                        post[(size_t)gm * 4u + sl] =
                            2.0f * dsv41_sigmoid(mx[4u + sl] * sc1 + hc_base[4u + sl]);
                    }
                    float v = mx[8u + sl] * sc2 + hc_base[8u + sl];
                    const float m0 = __shfl_sync(hmask, v, r_base + 0u);
                    const float m1 = __shfl_sync(hmask, v, r_base + 1u);
                    const float m2 = __shfl_sync(hmask, v, r_base + 2u);
                    const float m3 = __shfl_sync(hmask, v, r_base + 3u);
                    const float ev = expf(v - fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)));
                    const float e0 = __shfl_sync(hmask, ev, r_base + 0u);
                    const float e1 = __shfl_sync(hmask, ev, r_base + 1u);
                    const float e2 = __shfl_sync(hmask, ev, r_base + 2u);
                    const float e3 = __shfl_sync(hmask, ev, r_base + 3u);
                    v = ev / (((e0 + e1) + e2) + e3) + hc_eps;
                    for (unsigned int round = 0u; round < sinkhorn_iters; ++round) {
                        if (round > 0u) {
                            const float r0 = __shfl_sync(hmask, v, r_base + 0u);
                            const float r1 = __shfl_sync(hmask, v, r_base + 1u);
                            const float r2 = __shfl_sync(hmask, v, r_base + 2u);
                            const float r3 = __shfl_sync(hmask, v, r_base + 3u);
                            v /= ((((r0 + r1) + r2) + r3) + hc_eps);
                        }
                        const float c0 = __shfl_sync(hmask, v, base_lane + 0u + c);
                        const float c1 = __shfl_sync(hmask, v, base_lane + 4u + c);
                        const float c2 = __shfl_sync(hmask, v, base_lane + 8u + c);
                        const float c3 = __shfl_sync(hmask, v, base_lane + 12u + c);
                        v /= ((((c0 + c1) + c2) + c3) + hc_eps);
                    }
                    comb[(size_t)gm * 16u + sl] = v;
                }
            }
        }
        __syncthreads();

        // Pass 2: RMSNorm + coalesced MXFP8 quant / optional BF16 normed & quantized.
        unsigned char* sm_fp8 = reinterpret_cast<unsigned char*>(&smA_u4[0][0][0]);
        unsigned char* sm_sc = sm_fp8 + 1024u;
        const bool coal_raw_sf = (raw_sf != nullptr) && ((k_blocks & 15u) == 0u) && (k_blocks <= 448u);

        #pragma unroll 1
        for (unsigned int s = 0u; s < NT; ++s) {
            const unsigned int m_cta = m_super + s * M_TILE;
            const unsigned int r_loc = s * M_TILE + row_u;
            const unsigned int gm_u = m_cta + row_u;
            const size_t x_base_u = (size_t)gm_u * H;
            const size_t x_tmp_base_u = use_scratch
                ? (((size_t)blockIdx.x * M_SUPER + r_loc) * H)
                : x_base_u;
            const float inv_rms = sm_x_rsqrt[r_loc];

            for (unsigned int d_off = 0u; d_off < H; d_off += K_STEP) {
                const unsigned int col = d_off + (c8 << 3);
                float nv[8];
                unsigned int np_arr[4];
                float amax = 0.0f;
                if (gm_u < tokens) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x_tmp_ptr + x_tmp_base_u + col);
                    const uint4 ww = __ldg(reinterpret_cast<const uint4*>(norm_weight + col));
                    const unsigned int xa[4] = {xv.x, xv.y, xv.z, xv.w};
                    const unsigned int wa[4] = {ww.x, ww.y, ww.z, ww.w};
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float xv0, xv1, wv0, wv1;
                        dsv41_unpack2(xa[q], xv0, xv1);
                        dsv41_unpack2(wa[q], wv0, wv1);
                        const unsigned int pair = dsv41_pack2(xv0 * inv_rms * wv0, xv1 * inv_rms * wv1);
                        np_arr[q] = pair;
                        dsv41_unpack2(pair, nv[2 * q], nv[2 * q + 1]);
                        amax = fmaxf(amax, fmaxf(fabsf(nv[2 * q]), fabsf(nv[2 * q + 1])));
                    }
                    if (normed) {
                        dsv41_hc_st_u4_ef(
                            normed + x_base_u + col,
                            make_uint4(np_arr[0], np_arr[1], np_arr[2], np_arr[3]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (gm_u < tokens) {
                    const unsigned char sf_byte = dsv41_fp8_scale_byte(amax);
                    const float inv_s = dsv41_fp8_inv_scale(sf_byte);
                    if (gemm_q) {
                        const unsigned short p0 = dsv41_cvt_f32x2_e4m3x2(nv[0] * inv_s, nv[1] * inv_s);
                        const unsigned short p1 = dsv41_cvt_f32x2_e4m3x2(nv[2] * inv_s, nv[3] * inv_s);
                        const unsigned short p2 = dsv41_cvt_f32x2_e4m3x2(nv[4] * inv_s, nv[5] * inv_s);
                        const unsigned short p3 = dsv41_cvt_f32x2_e4m3x2(nv[6] * inv_s, nv[7] * inv_s);
                        *reinterpret_cast<uint2*>(sm_fp8 + row_u * 64u + (c8 << 3)) = make_uint2(
                            (unsigned int)p0 | ((unsigned int)p1 << 16),
                            (unsigned int)p2 | ((unsigned int)p3 << 16));
                        if ((c8 & 3u) == 0u) {
                            const unsigned int b = (d_off >> 5) + (c8 >> 2);
                            if (gemm_sf) {
                                gemm_sf[mx_sf_offset(gm_u, b, inner_pad)] = sf_byte;
                                if (b + 1u == k_blocks) mx_sf_zero_pad(gemm_sf, gm_u, k_blocks, inner_pad);
                            }
                            if (coal_raw_sf) {
                                sm_sc[row_u * k_blocks + b] = sf_byte;
                            } else if (raw_sf) {
                                raw_sf[(size_t)gm_u * k_blocks + b] = sf_byte;
                            }
                        }
                    }
                    if (quantized) {
                        const float sc = __uint_as_float((unsigned int)sf_byte << 23);
                        auto hw_fp8_bf16 = [&](float v) -> float {
                            const __nv_fp8_storage_t c =
                                __nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
                            const __half_raw hr = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
                            return __half2float(__half(hr)) * sc;
                        };
                        dsv41_hc_st_u4_ef(
                            quantized + x_base_u + col,
                            make_uint4(
                                dsv41_pack2(hw_fp8_bf16(nv[0]), hw_fp8_bf16(nv[1])),
                                dsv41_pack2(hw_fp8_bf16(nv[2]), hw_fp8_bf16(nv[3])),
                                dsv41_pack2(hw_fp8_bf16(nv[4]), hw_fp8_bf16(nv[5])),
                                dsv41_pack2(hw_fp8_bf16(nv[6]), hw_fp8_bf16(nv[7]))));
                    }
                }
                __syncwarp();
                if (gemm_q && (c8 & 1u) == 0u && gm_u < tokens) {
                    const unsigned int c16 = c8 >> 1;
                    const uint4 f4 = reinterpret_cast<const uint4*>(sm_fp8 + row_u * 64u)[c16];
                    dsv41_hc_st_u4_ef(reinterpret_cast<uint4*>(gemm_q + x_base_u + d_off) + c16, f4);
                }
                if (use_scratch && gm_u < tokens && c8 == 0u) {
                    void* xp = static_cast<void*>(x_tmp_ptr + x_tmp_base_u + d_off);
                    if ((reinterpret_cast<unsigned long long>(xp) & 127ull) == 0ull) {
                        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(xp) : "memory");
                    }
                }
                __syncwarp();
            }
            __syncthreads();
            if (coal_raw_sf) {
                const unsigned int sc_u4 = k_blocks >> 4;
                const uint4* sm_sc4 = reinterpret_cast<const uint4*>(sm_sc);
                for (unsigned int u = tid; u < M_TILE * sc_u4; u += 128u) {
                    const unsigned int r = u / sc_u4;
                    const unsigned int c16 = u - r * sc_u4;
                    const unsigned int gm = m_cta + r;
                    if (gm < tokens) {
                        dsv41_hc_st_u4_ef(
                            reinterpret_cast<uint4*>(raw_sf + (size_t)gm * k_blocks) + c16, sm_sc4[u]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) dsv41_hc_site_rows_fused(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ x_parts,
    const uint4* __restrict__ hc_fn_swz,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ pre_in,
    float* __restrict__ pre_out,
    float* __restrict__ post,
    float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* __restrict__ x_scratch,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ quantized,
    unsigned char* __restrict__ gemm_q,
    unsigned char* __restrict__ gemm_sf,
    unsigned char* __restrict__ raw_sf,
    unsigned int tokens,
    unsigned int H,
    unsigned int part_rows,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    unsigned int inner_pad,
    unsigned int use_scratch) {
    dsv41_hc_site_rows_fused_impl<1u>(
        streams, x_parts, hc_fn_swz, hc_scale, hc_base, pre_in, pre_out, post, comb, norm_weight,
        collapsed, x_scratch, normed, quantized, gemm_q, gemm_sf, raw_sf, tokens, H, part_rows,
        sinkhorn_iters, norm_eps, hc_eps, inner_pad, use_scratch);
}

extern "C" __global__ void __launch_bounds__(128, 2) dsv41_hc_site_rows_fused_nt2(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ x_parts,
    const uint4* __restrict__ hc_fn_swz,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ pre_in,
    float* __restrict__ pre_out,
    float* __restrict__ post,
    float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* __restrict__ x_scratch,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ quantized,
    unsigned char* __restrict__ gemm_q,
    unsigned char* __restrict__ gemm_sf,
    unsigned char* __restrict__ raw_sf,
    unsigned int tokens,
    unsigned int H,
    unsigned int part_rows,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    unsigned int inner_pad,
    unsigned int use_scratch) {
    dsv41_hc_site_rows_fused_impl<2u>(
        streams, x_parts, hc_fn_swz, hc_scale, hc_base, pre_in, pre_out, post, comb, norm_weight,
        collapsed, x_scratch, normed, quantized, gemm_q, gemm_sf, raw_sf, tokens, H, part_rows,
        sinkhorn_iters, norm_eps, hc_eps, inner_pad, use_scratch);
}

extern "C" __global__ void __launch_bounds__(128, 2) dsv41_hc_site_rows_fused_nt4(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ x_parts,
    const uint4* __restrict__ hc_fn_swz,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ pre_in,
    float* __restrict__ pre_out,
    float* __restrict__ post,
    float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ collapsed,
    __nv_bfloat16* __restrict__ x_scratch,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ quantized,
    unsigned char* __restrict__ gemm_q,
    unsigned char* __restrict__ gemm_sf,
    unsigned char* __restrict__ raw_sf,
    unsigned int tokens,
    unsigned int H,
    unsigned int part_rows,
    unsigned int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    unsigned int inner_pad,
    unsigned int use_scratch) {
    dsv41_hc_site_rows_fused_impl<4u>(
        streams, x_parts, hc_fn_swz, hc_scale, hc_base, pre_in, pre_out, post, comb, norm_weight,
        collapsed, x_scratch, normed, quantized, gemm_q, gemm_sf, raw_sf, tokens, H, part_rows,
        sinkhorn_iters, norm_eps, hc_eps, inner_pad, use_scratch);
}
