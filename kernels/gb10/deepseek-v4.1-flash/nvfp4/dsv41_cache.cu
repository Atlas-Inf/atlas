// SPDX-License-Identifier: AGPL-3.0-only
//
// What DeepSeek-V4.1-Flash writes into its attention caches: rotary
// positions on the last values of a vector, and the reference's FP8 and FP4
// quantize-then-dequantize, which leave BF16 values that are exactly what
// the quantized form would decode to. The host statement of each rule, which
// these kernels are tested against byte for byte, is
// `spark-model/src/layers/deepseek_v41/cache_recipe.rs`.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "dsv41_common.cuh"

// Rotate the last `rope` values of every vector to its row's position.
// x [rows, vectors, dim] BF16, positions [rows], freqs [rope / 2] radians per
// position. `inverse` turns the other way. One thread per value pair.
extern "C" __global__ void dsv41_rotate(
    __nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ freqs,
    unsigned int rows,
    unsigned int vectors,
    unsigned int dim,
    unsigned int rope,
    unsigned int inverse) {
    atlas_pdl_enter();
    const unsigned int pairs = rope / 2;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * vectors * pairs) return;
    const unsigned int pair = (unsigned int)(i % pairs);
    const size_t vector = i / pairs;
    const float angle = (float)positions[vector / vectors] * freqs[pair];
    __nv_bfloat16* p = x + vector * dim + (dim - rope) + 2 * pair;
    float re, im;
    dsv41_rotate_pair(__bfloat162float(p[0]), __bfloat162float(p[1]), angle, inverse != 0u, re, im);
    p[0] = __float2bfloat16(re);
    p[1] = __float2bfloat16(im);
}

// FP8 (E4M3) under one power-of-two scale per 32 values, written as BF16:
// `blocks` blocks of 32 from `src` into `dst`, which may be the same buffer.
// One thread per two values, which it reads and writes as a word: the 32 of
// a scale block are the pairs of 16 neighbouring lanes, which find the
// block's largest by shuffles (`dsv41_fp8_block`'s bytes). A thread a block
// took 32 loads and roundings in a row, 7 us of a launch three times a layer
// of a decode step. Block a multiple of 32 threads.
extern "C" __global__ void dsv41_fp8_quant_dequant(
    const __nv_bfloat16* src, __nv_bfloat16* dst, unsigned int blocks) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool mine = i < (size_t)blocks * 16;
    float v0 = 0.0f, v1 = 0.0f;
    if (mine) dsv41_unpack2(((const unsigned int*)src)[i], v0, v1);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (unsigned int o = 8; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (!mine) return;
    const float scale = dsv41_fp8_scale(amax);
    ((unsigned int*)dst)[i] = dsv41_pack2(dsv41_fp8_value(v0, scale), dsv41_fp8_value(v1, scale));
}

// FP4 (E2M1) written back as BF16, one thread per group. `e4m3_scale` = 0:
// groups of 32 under a power-of-two scale (index keys). 1: groups of 16 under
// an E4M3 scale (compressed keys).
extern "C" __global__ void dsv41_fp4_quant_dequant(
    __nv_bfloat16* __restrict__ x, unsigned int groups, unsigned int e4m3_scale) {
    atlas_pdl_enter();
    const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const int width = e4m3_scale ? 16 : 32;
    __nv_bfloat16* p = x + g * width;
    float amax = 0.0f;
    for (int i = 0; i < width; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(p[i])));
    const float scale = e4m3_scale
        ? dsv41_round_e4m3(fmaxf(amax, 6.0f * 0x1p-9f) / 6.0f)
        : dsv41_pow2_ceil(fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f));
    for (int i = 0; i < width; ++i) {
        const float scaled = fminf(fmaxf(__bfloat162float(p[i]) / scale, -6.0f), 6.0f);
        p[i] = __float2bfloat16(dsv41_round_fp4(scaled) * scale);
    }
}

static __device__ __forceinline__ unsigned char dsv41_cache_encode_fp4(float x) {
    const float s = fmaxf(-6.0f, fminf(6.0f, x));
    const unsigned char sign = (s < 0.0f) ? 8u : 0u;
    const float a = fabsf(s);
    unsigned char mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return (unsigned char)(sign | mag);
}

// Pack [groups, 512] BF16 compressed keys -> [groups, 288] NVFP4 (256B nibbles + 32B E4M3 scales).
// Matches `dsv41_fp4_quant_dequant(E4m3Per16)` and `dsv41_cqsp64_pack_bf16_to_fp4` bit for bit.
// Grid: (ceil(groups / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) dsv41_pack_kv_fp4(
    const __nv_bfloat16* __restrict__ keys_bf16,
    unsigned char* __restrict__ keys_fp4_out,
    unsigned int groups) {
    atlas_pdl_enter();
    const unsigned int g = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (g >= groups) return;
    const unsigned int lane = threadIdx.x & 31u;
    const uint4* src = reinterpret_cast<const uint4*>(keys_bf16 + (size_t)g * 512ull);
    const uint4 v0 = __ldg(src + lane * 2u + 0u);
    const uint4 v1 = __ldg(src + lane * 2u + 1u);
    const unsigned int w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        vals[i * 2 + 0] = fv.x;
        vals[i * 2 + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    const float sc_f = dsv41_round_e4m3(fmaxf(amax, 6.0f * 0x1p-9f) / 6.0f);
    const unsigned char sc_u8 =
        (unsigned char)__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
    unsigned char* dst = keys_fp4_out + (size_t)g * 288ull;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[lane * 8u + i] =
            (unsigned char)(dsv41_cache_encode_fp4(vals[i * 2 + 0] / sc_f) |
                            (dsv41_cache_encode_fp4(vals[i * 2 + 1] / sc_f) << 4));
    }
    dst[256u + lane] = sc_u8;
}

// Pack [groups, 128] BF16 index keys -> SoA MXFP4 (`data [groups, 64]`, `scales [groups, 4]`).
// Matches `dsv41_fp4_quant_dequant(PowerOfTwoPer32)` and `dsv41_pack_index_keys_fp4` bit for bit.
// Grid: (ceil(groups * 4 / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) dsv41_pack_ik_mxfp4(
    const __nv_bfloat16* __restrict__ bf16_keys,
    unsigned char* __restrict__ data_out,
    unsigned char* __restrict__ scales_out,
    unsigned int groups) {
    atlas_pdl_enter();
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total_blks = (size_t)groups * 4ull;
    if (tid >= total_blks) return;
    const size_t g = tid >> 2;
    const unsigned int blk = (unsigned int)(tid & 3u);
    const __nv_bfloat16* p = bf16_keys + g * 128ull + blk * 32u;
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __bfloat162float(p[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float q = fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
    const unsigned int bits = __float_as_uint(q);
    int exp = (int)((bits >> 23) & 0xffu);
    if ((bits & 0x7fffffu) != 0u && exp < 254) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    const unsigned char sc_u8 = (unsigned char)exp;
    const float inv_sc = __uint_as_float((sc_u8 >= 254u ? 1u : (254u - (unsigned int)sc_u8)) << 23);
    unsigned char pk[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned char n0 = dsv41_cache_encode_fp4(vals[2 * i] * inv_sc);
        const unsigned char n1 = dsv41_cache_encode_fp4(vals[2 * i + 1] * inv_sc);
        pk[i] = (unsigned char)(n0 | (n1 << 4));
    }
    *reinterpret_cast<uint4*>(data_out + g * 64ull + blk * 16u) = *reinterpret_cast<const uint4*>(pk);
    scales_out[g * 4ull + blk] = sc_u8;
}

// The window ring: [128, 512] BF16, slot p % 128 the key of position p. A
// key is 64 words of 16 bytes, and a thread moves one.
#define DSV41_RING 128u
#define DSV41_KEY_QUADS 64u

// The window of a batch of `rows` rows from `position`, in `run` [128 +
// rows, 512]: the ring unrolled into position order (entry e is position
// `position` - 128 + e), ahead of the batch's own keys, which the launch
// before this one wrote there. A row then reads its 128 by position, and no
// row's key displaces one an earlier row still reads. The batch's last 128
// keys go on into the ring, and with `keep` the keys its first `keep` rows
// displace into `kept` (a verify's rows may be taken back:
// `dsv41_window_restore`). One launch for what was five copies, which a
// stream runs one at a time with nothing beside them. Grid (128 * 64 / 256).
extern "C" __global__ void dsv41_window_unroll(
    uint4* __restrict__ ring,
    uint4* __restrict__ run,
    uint4* __restrict__ kept,
    unsigned int position,
    unsigned int rows,
    unsigned int keep) {
    atlas_pdl_enter_serial();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DSV41_RING * DSV41_KEY_QUADS) return;
    const unsigned int e = i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
    const unsigned int slot = (position + e) % DSV41_RING;
    const uint4 old = ring[slot * DSV41_KEY_QUADS + q];
    run[e * DSV41_KEY_QUADS + q] = old;
    if (e < keep) kept[e * DSV41_KEY_QUADS + q] = old;
    // The one of the batch's last 128 rows whose position has this slot.
    const unsigned int first = rows > DSV41_RING ? rows - DSV41_RING : 0u;
    const unsigned int row =
        first + (slot + DSV41_RING - (position + first) % DSV41_RING) % DSV41_RING;
    if (row < rows) ring[slot * DSV41_KEY_QUADS + q] = run[(DSV41_RING + row) * DSV41_KEY_QUADS + q];
}

// Graph-capturable form of `dsv41_window_unroll`: reads `position` from device memory.
extern "C" __global__ void dsv41_window_unroll_dev(
    uint4* __restrict__ ring,
    uint4* __restrict__ run,
    uint4* __restrict__ kept,
    const unsigned int* __restrict__ pos_ptr,
    unsigned int rows,
    unsigned int keep) {
    atlas_pdl_enter_serial();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DSV41_RING * DSV41_KEY_QUADS) return;
    const unsigned int position = *pos_ptr;
    const unsigned int e = i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
    const unsigned int slot = (position + e) % DSV41_RING;
    const uint4 old = ring[slot * DSV41_KEY_QUADS + q];
    run[e * DSV41_KEY_QUADS + q] = old;
    if (e < keep) kept[e * DSV41_KEY_QUADS + q] = old;
    const unsigned int first = rows > DSV41_RING ? rows - DSV41_RING : 0u;
    const unsigned int row =
        first + (slot + DSV41_RING - (position + first) % DSV41_RING) % DSV41_RING;
    if (row < rows) ring[slot * DSV41_KEY_QUADS + q] = run[(DSV41_RING + row) * DSV41_KEY_QUADS + q];
}

// Fused multi-sequence key copy + sliding-window unroll across `n` sequences
// in ONE launch (eliminates `2 * n` per-sequence copies & unrolls on C=2/4/8).
// Grid: (32, n, 1), Block: 256. Sequences with `k_rows <= 1` are skipped.
extern "C" __global__ void dsv41_window_unroll_multi(
    const unsigned long long* __restrict__ ring_ptrs,
    const unsigned long long* __restrict__ run_ptrs,
    const unsigned long long* __restrict__ kept_ptrs,
    const uint4* __restrict__ key_base,
    const unsigned int* __restrict__ row_offs,
    const unsigned int* __restrict__ positions,
    const unsigned int* __restrict__ k_rows_arr,
    const unsigned int* __restrict__ keep_arr) {
    atlas_pdl_enter_serial();
    const unsigned int s = blockIdx.y;
    const unsigned int rows = k_rows_arr[s];
    if (rows <= 1u) return;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DSV41_RING * DSV41_KEY_QUADS) return;
    const unsigned int e = i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
    uint4* ring = reinterpret_cast<uint4*>(ring_ptrs[s]);
    uint4* run = reinterpret_cast<uint4*>(run_ptrs[s]);
    uint4* kept = reinterpret_cast<uint4*>(kept_ptrs[s]);
    const uint4* key_src = key_base + (size_t)row_offs[s] * DSV41_KEY_QUADS;
    const unsigned int position = positions[s];
    const unsigned int keep = keep_arr[s];
    for (unsigned int r = e; r < rows; r += DSV41_RING) {
        run[(DSV41_RING + r) * DSV41_KEY_QUADS + q] = key_src[r * DSV41_KEY_QUADS + q];
    }
    const unsigned int slot = (position + e) % DSV41_RING;
    const uint4 old = ring[slot * DSV41_KEY_QUADS + q];
    run[e * DSV41_KEY_QUADS + q] = old;
    if (e < keep) kept[e * DSV41_KEY_QUADS + q] = old;
    const unsigned int first = rows > DSV41_RING ? rows - DSV41_RING : 0u;
    const unsigned int row =
        first + (slot + DSV41_RING - (position + first) % DSV41_RING) % DSV41_RING;
    if (row < rows) ring[slot * DSV41_KEY_QUADS + q] = key_src[row * DSV41_KEY_QUADS + q];
}

// The ring gets back the keys that rows `from`.. of a batch of `rows` from
// `position` displaced: a verify's refused rows (`kept` as
// `dsv41_window_unroll` left it). Grid (ceil((rows - from) * 64 / 256)).
extern "C" __global__ void dsv41_window_restore(
    const uint4* __restrict__ kept,
    uint4* __restrict__ ring,
    unsigned int position,
    unsigned int from,
    unsigned int rows) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (rows - from) * DSV41_KEY_QUADS) return;
    const unsigned int row = from + i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
    ring[((position + row) % DSV41_RING) * DSV41_KEY_QUADS + q] = kept[row * DSV41_KEY_QUADS + q];
}

// Tree-verify window unroll: copies `[position - 128 .. position)` from `ring`
// into `run[0..128]` WITHOUT mutating `ring`, and saves the tree's `rows` new
// keys (written by `dsv41_attn_front` at `run[128..128+rows]`) into `kept`.
// Reads `position = positions[0]` from device memory so it is CUDA-graphable.
// Grid (128 * 64 / 256), Block 256.
extern "C" __global__ void dsv41_window_unroll_tree(
    const uint4* __restrict__ ring,
    uint4* __restrict__ run,
    uint4* __restrict__ kept,
    const unsigned int* __restrict__ positions,
    unsigned int rows) {
    atlas_pdl_enter_serial();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DSV41_RING * DSV41_KEY_QUADS) return;
    const unsigned int position = positions[0];
    const unsigned int e = i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
    const unsigned int slot = (position + e) % DSV41_RING;
    run[e * DSV41_KEY_QUADS + q] = ring[slot * DSV41_KEY_QUADS + q];
    if (e < rows) {
        kept[e * DSV41_KEY_QUADS + q] = run[(DSV41_RING + e) * DSV41_KEY_QUADS + q];
    }
}

// Commit an accepted tree path `path_rows[0..path_len]` from `kept` into `ring`
// at positions `position + 0 .. position + path_len - 1`.
// Grid (ceil(path_len * 64 / 256)), Block 256.
extern "C" __global__ void dsv41_window_commit_tree(
    uint4* __restrict__ ring,
    const uint4* __restrict__ kept,
    const unsigned int* __restrict__ path_rows,
    unsigned int position,
    unsigned int path_len) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= path_len * DSV41_KEY_QUADS) return;
    const unsigned int d = i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
    const unsigned int row = path_rows[d];
    ring[((position + d) % DSV41_RING) * DSV41_KEY_QUADS + q] = kept[row * DSV41_KEY_QUADS + q];
}

// Batched tree window commit across all `n_layers` layers in one 40-CTA wave.
// `ptrs[l]` = ring[l], `ptrs[n_layers + l]` = kept[l]. Grid (n_layers), Block 256.
extern "C" __global__ void dsv41_window_commit_tree_batch(
    const unsigned long long* __restrict__ ptrs,
    const unsigned int* __restrict__ path_rows,
    unsigned int position,
    unsigned int path_len,
    unsigned int n_layers) {
    atlas_pdl_enter();
    const unsigned int l = blockIdx.x;
    if (l >= n_layers) return;
    uint4* __restrict__ ring = reinterpret_cast<uint4*>(ptrs[l]);
    const uint4* __restrict__ kept = reinterpret_cast<const uint4*>(ptrs[n_layers + l]);
    const unsigned int total = path_len * DSV41_KEY_QUADS;
    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) {
        const unsigned int d = i / DSV41_KEY_QUADS, q = i % DSV41_KEY_QUADS;
        const unsigned int row = path_rows[d];
        ring[((position + d) % DSV41_RING) * DSV41_KEY_QUADS + q] =
            kept[row * DSV41_KEY_QUADS + q];
    }
}
