// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash: the projections in four parts.
//
// Most of the wide projections are cut by output rows: a part computes a
// quarter of the output from the whole input, and the ranks gather the
// quarters. Two are cut by input columns: the Engram's, each part reading
// the table rows of a quarter of the hash columns, and for a few rows the
// attention's last (wo_b), each part reading the low-rank output it has just
// computed, so that nothing is gathered between the two output projections.
// A column part's sum is an FP32 partial, and the four are added in part
// order and rounded once:
//
//   out = BF16(((p0 + p1) + p2) + p3)
//
// One Spark computes all four; four Sparks compute one each and gather them.
// Either way the same kernels see the same operands and the sum has the same
// order, so the bytes are the same.

#include <cuda_bf16.h>

#include "dsv41_common.cuh"

// Value d of row `first` + r of out = BF16(sum over parts of parts[part, r,
// d]). Vectorized 4-wide (`float4` loads -> `uint2` BF16 store, bit-exact
// `(((p0 + p1) + p2) + p3)` sum order; requires `n % 16 == 0` & `stride % 4 == 0`).
extern "C" __global__ void dsv41_parts_round(
    const float* __restrict__ parts,
    __nv_bfloat16* __restrict__ out,
    unsigned int rows,
    unsigned int n,
    unsigned int stride,
    unsigned int first,
    unsigned int out_rows) {
    atlas_pdl_enter();
    const unsigned int n4 = n >> 2;
    const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= rows * n4) return;
    const unsigned int r = v / n4, d4 = v % n4, q4 = n4 / DSV41_PARTS;
    const size_t s4 = stride >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(parts);
    float4 acc = p4[v];
    #pragma unroll
    for (unsigned int part = 1; part < DSV41_PARTS; ++part) {
        const float4 x = p4[(size_t)part * s4 + v];
        acc.x += x.x;
        acc.y += x.y;
        acc.z += x.z;
        acc.w += x.w;
    }
    uint2 packed;
    packed.x = dsv41_pack2(acc.x, acc.y);
    packed.y = dsv41_pack2(acc.z, acc.w);
    reinterpret_cast<uint2*>(out)[((size_t)(d4 / q4) * out_rows + first + r) * q4 + d4 % q4] =
        packed;
}

// Same as `dsv41_parts_round`, summing `num_parts` FP32 partial arrays into
// the 4 sublayer output stripes `[4, out_rows, n / 4]` (used when `world_size
// != 4`, e.g. 3-rank exact FP32 reduction).
extern "C" __global__ void dsv41_parts_round_n(
    const float* __restrict__ parts,
    __nv_bfloat16* __restrict__ out,
    unsigned int rows,
    unsigned int n,
    unsigned int stride,
    unsigned int first,
    unsigned int out_rows,
    unsigned int num_parts) {
    atlas_pdl_enter();
    const unsigned int n4 = n >> 2;
    const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= rows * n4) return;
    const unsigned int r = v / n4, d4 = v % n4, q4 = n4 / DSV41_PARTS;
    const size_t s4 = stride >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(parts);
    float4 acc = p4[v];
    for (unsigned int part = 1u; part < num_parts; ++part) {
        const float4 x = p4[(size_t)part * s4 + v];
        acc.x += x.x;
        acc.y += x.y;
        acc.z += x.z;
        acc.w += x.w;
    }
    uint2 packed;
    packed.x = dsv41_pack2(acc.x, acc.y);
    packed.y = dsv41_pack2(acc.z, acc.w);
    reinterpret_cast<uint2*>(out)[((size_t)(d4 / q4) * out_rows + first + r) * q4 + d4 % q4] =
        packed;
}

// The MoE's output from its experts': y[row, d] = BF16(sum over slots of
// out[row, slot, d]), added in FP32 in slot order (the chosen experts in
// expert order, then the shared expert). out [rows, slots, n] BF16. With
// `shared` ([rows, shared_stride] BF16), the last slot is read from
// shared[row * shared_stride + shared_col + d]. With `accumulate`, adds onto y.
extern "C" __global__ void dsv41_slots_sum(
    const __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ y,
    unsigned int slots,
    unsigned int n,
    unsigned int rows,
    const __nv_bfloat16* __restrict__ shared,
    unsigned int shared_stride,
    unsigned int shared_col,
    unsigned int accumulate) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) return;
    const size_t row = i / n, d = i % n;
    const unsigned int own = shared ? slots - 1u : slots;
    float total = accumulate ? __bfloat162float(y[i]) : 0.0f;
    for (unsigned int slot = 0; slot < own; ++slot)
        total += __bfloat162float(out[(row * slots + slot) * n + d]);
    if (shared) total += __bfloat162float(shared[row * shared_stride + shared_col + d]);
    y[i] = __float2bfloat16(total);
}

// FP32 partial sum across slots for column-split w2 (4-wide vectorized float4):
// y[row, d] = sum_{slot=0..slots-1} out[(row * slots + slot) * n + d].
extern "C" __global__ void dsv41_slots_sum_f32(
    const float* __restrict__ out,
    float* __restrict__ y,
    unsigned int slots,
    unsigned int n,
    unsigned int rows) {
    atlas_pdl_enter();
    const unsigned int n4 = n >> 2;
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= (size_t)rows * n4) return;
    const size_t row = v / n4;
    const size_t d4 = v % n4;
    const float4* out4 = reinterpret_cast<const float4*>(out);
    float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned int slot = 0; slot < slots; ++slot) {
        const float4 x = out4[(row * slots + slot) * n4 + d4];
        total.x += x.x;
        total.y += x.y;
        total.z += x.z;
        total.w += x.w;
    }
    reinterpret_cast<float4*>(y)[v] = total;
}

// dst[row, 0..width) = src[row, first..first + width), bytes: one part's
// columns of a row-major weight or scale grid. Grid over rows * width.
extern "C" __global__ void dsv41_slice_columns(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int rows,
    unsigned int src_stride,
    unsigned int first,
    unsigned int width) {
    atlas_pdl_enter();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * width) return;
    const size_t row = i / width, col = i % width;
    dst[i] = src[row * src_stride + first + col];
}
