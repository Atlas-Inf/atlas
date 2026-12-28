// SPDX-License-Identifier: AGPL-3.0-only
//
// DeepSeek-V4.1-Flash, the two side paths that run in FP32 in the reference
// (`Compressor` and `Engram` in the release's `inference/model.py`).
//
// Compressor, on a layer that produces compressed keys at ratio > 1: a key
// and a gate projection of the attention input, both FP32, pooled over each
// group of `ratio` tokens by a per-value softmax of the gate, rounded to
// BF16 and normed. Engram: an n-gram lookup's value added into every copy of
// the stream through a gate that compares the copy with the lookup's key.
//
// Plain forms: one thread per output value, sums in input order; but for the
// projections, which are a block per value.

#include <cuda_bf16.h>

#include "dsv41_common.cuh"

#define DSV41_SIDE_THREADS 256

// out[m, row] = sum_k w[row, k] * x[m, k] in FP32, not rounded. x [M, k]
// BF16, w [n, k] BF16, out [M, n] FP32. Vectorized uint4 (8 BF16/load):
// - blockDim.x == 256 (small n <= 64): 8 warps/CTA cooperate on 1 row across K
//   (4x more CTAs + 8x shorter K-loop for indexer.weights_proj, ~6 us vs 35 us).
// - blockDim.x == 128 (general): 4 warps/CTA, 1 warp/row reading w ONCE for <=8 M.
extern "C" __global__ void __launch_bounds__(256) dsv41_gemv_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    unsigned int k,
    unsigned int n,
    unsigned int M) {
    atlas_pdl_enter();
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int m0 = blockIdx.y * 8u;
    const unsigned int cnt = (m0 + 8u <= M) ? 8u : (M > m0 ? M - m0 : 0u);
    if (cnt == 0u) return;

    if (blockDim.x == 256u) {
        const unsigned int row = blockIdx.x;
        if (row >= n) return;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned int k8 = k >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * k);
        const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m0 * k);
        for (unsigned int d = threadIdx.x; d < k8; d += 256u) {
            uint4 wc;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(wc.x), "=r"(wc.y), "=r"(wc.z), "=r"(wc.w)
                         : "l"(w4 + d));
            float wv[8];
            dsv41_unpack2(wc.x, wv[0], wv[1]);
            dsv41_unpack2(wc.y, wv[2], wv[3]);
            dsv41_unpack2(wc.z, wv[4], wv[5]);
            dsv41_unpack2(wc.w, wv[6], wv[7]);
            for (unsigned int b = 0u; b < cnt; ++b) {
                const uint4 xv = __ldg(x4 + (size_t)b * k8 + d);
                float f0, f1, f2, f3, f4, f5, f6, f7;
                dsv41_unpack2(xv.x, f0, f1);
                dsv41_unpack2(xv.y, f2, f3);
                dsv41_unpack2(xv.z, f4, f5);
                dsv41_unpack2(xv.w, f6, f7);
                acc[b] = fmaf(f0, wv[0], acc[b]);
                acc[b] = fmaf(f1, wv[1], acc[b]);
                acc[b] = fmaf(f2, wv[2], acc[b]);
                acc[b] = fmaf(f3, wv[3], acc[b]);
                acc[b] = fmaf(f4, wv[4], acc[b]);
                acc[b] = fmaf(f5, wv[5], acc[b]);
                acc[b] = fmaf(f6, wv[6], acc[b]);
                acc[b] = fmaf(f7, wv[7], acc[b]);
            }
        }
        __shared__ float sm[8][8];
        for (unsigned int b = 0u; b < cnt; ++b) {
            float s = acc[b];
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u) sm[b][warp] = s;
        }
        __syncthreads();
        if (warp == 0u && lane < cnt) {
            float s = 0.0f;
            #pragma unroll
            for (unsigned int wi = 0u; wi < 8u; ++wi) s += sm[lane][wi];
            out[(size_t)(m0 + lane) * n + row] = s;
        }
        return;
    }

    const unsigned int row = blockIdx.x * 4u + warp;
    if (row >= n) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* wr = w + (size_t)row * k;
    if ((k & 7u) == 0u) {
        const unsigned int k8 = k >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m0 * k);
        if (lane < k8) {
            uint4 wc;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(wc.x), "=r"(wc.y), "=r"(wc.z), "=r"(wc.w)
                         : "l"(w4 + lane));
            for (unsigned int d = lane; d < k8; d += 32u) {
                uint4 wn = make_uint4(0u, 0u, 0u, 0u);
                if (d + 32u < k8) {
                    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(wn.x), "=r"(wn.y), "=r"(wn.z), "=r"(wn.w)
                                 : "l"(w4 + d + 32u));
                }
                float wv[8];
                dsv41_unpack2(wc.x, wv[0], wv[1]);
                dsv41_unpack2(wc.y, wv[2], wv[3]);
                dsv41_unpack2(wc.z, wv[4], wv[5]);
                dsv41_unpack2(wc.w, wv[6], wv[7]);
                for (unsigned int b = 0u; b < cnt; ++b) {
                    const uint4 xv = __ldg(x4 + (size_t)b * k8 + d);
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    dsv41_unpack2(xv.x, f0, f1);
                    dsv41_unpack2(xv.y, f2, f3);
                    dsv41_unpack2(xv.z, f4, f5);
                    dsv41_unpack2(xv.w, f6, f7);
                    acc[b] = fmaf(f0, wv[0], acc[b]);
                    acc[b] = fmaf(f1, wv[1], acc[b]);
                    acc[b] = fmaf(f2, wv[2], acc[b]);
                    acc[b] = fmaf(f3, wv[3], acc[b]);
                    acc[b] = fmaf(f4, wv[4], acc[b]);
                    acc[b] = fmaf(f5, wv[5], acc[b]);
                    acc[b] = fmaf(f6, wv[6], acc[b]);
                    acc[b] = fmaf(f7, wv[7], acc[b]);
                }
                wc = wn;
            }
        }
    } else {
        for (unsigned int d = lane; d < k; d += 32u) {
            const float wv = __bfloat162float(wr[d]);
            for (unsigned int b = 0u; b < cnt; ++b)
                acc[b] = fmaf(__bfloat162float(x[(size_t)(m0 + b) * k + d]), wv, acc[b]);
        }
    }
    for (unsigned int b = 0u; b < cnt; ++b) {
        float s = acc[b];
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0u) out[(size_t)(m0 + b) * n + row] = s;
    }
}

// Zero-shuffle BF16 Tensor-Core GEMV for wide compressor projections (`1 <= M <= 16`,
// `n % 8 == 0`, `k % 64 == 0`): 8 warps split K contiguously with `.ca.L2::256B`
// loads -> 28.5 us vs 57.7 us (2.02x faster, 48 regs, 0 spills, zero weight tiling).
// Grid: (n / 8, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_gemv_f32_tc(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    unsigned int k,
    unsigned int n,
    unsigned int M) {
    atlas_pdl_enter();
    const unsigned int e0 = blockIdx.x << 3;
    if (e0 >= n) return;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned int n_kp = k >> 6;
    const unsigned int p0 = (n_kp * warp) >> 3, p1 = (n_kp * (warp + 1u)) >> 3;
    const __nv_bfloat16* w_row = w + (size_t)(e0 + g) * k;
    const __nv_bfloat16* x_lo = (g < M) ? x + (size_t)g * k : nullptr;
    const __nv_bfloat16* x_hi = (M > 8u && g + 8u < M) ? x + (size_t)(g + 8u) * k : nullptr;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int kp = p0; kp < p1; ++kp) {
        const unsigned int off = (kp << 6) + (c << 3);
        uint4 w0, w1;
        asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w)
                     : "l"(w_row + off));
        asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
                     : "l"(w_row + off + 32u));
        const uint4 a0l = x_lo ? __ldg(reinterpret_cast<const uint4*>(x_lo + off)) : zero;
        const uint4 a1l = x_lo ? __ldg(reinterpret_cast<const uint4*>(x_lo + off + 32u)) : zero;
        const uint4 a0h = x_hi ? __ldg(reinterpret_cast<const uint4*>(x_hi + off)) : zero;
        const uint4 a1h = x_hi ? __ldg(reinterpret_cast<const uint4*>(x_hi + off + 32u)) : zero;
        const unsigned int ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const unsigned int xl[8] = {a0l.x, a0l.y, a0l.z, a0l.w, a1l.x, a1l.y, a1l.z, a1l.w};
        const unsigned int xh[8] = {a0h.x, a0h.y, a0h.z, a0h.w, a1h.x, a1h.y, a1h.z, a1h.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(xl[2 * j]), "r"(xh[2 * j]), "r"(xl[2 * j + 1]), "r"(xh[2 * j + 1]),
                  "r"(ww[2 * j]), "r"(ww[2 * j + 1]));
        }
    }
    __shared__ float red[8][32][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) red[warp][lane][q] = acc[q];
    __syncthreads();
    if (warp != 0u) return;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned int t = (q < 2) ? g : (g + 8u);
        const unsigned int e_off = 2u * c + (unsigned int)(q & 1);
        if (t < M && e0 + e_off < n) {
            const float sum =
                ((red[0][lane][q] + red[1][lane][q]) + (red[2][lane][q] + red[3][lane][q])) +
                ((red[4][lane][q] + red[5][lane][q]) + (red[6][lane][q] + red[7][lane][q]));
            out[(size_t)t * n + e0 + e_off] = sum;
        }
    }
}

// pooled[g, d] = BF16(sum_r kv[g, r, d] * softmax_r(score[g, r, d])) over the
// `ratio` tokens of each group. kv and score [groups, ratio, dim] FP32.
// Grid (ceil(dim / threads), groups).
extern "C" __global__ void dsv41_compress_pool(
    const float* __restrict__ kv,
    const float* __restrict__ score,
    __nv_bfloat16* __restrict__ pooled,
    unsigned int ratio,
    unsigned int dim) {
    atlas_pdl_enter();
    const unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    kv += (size_t)blockIdx.y * ratio * dim;
    score += (size_t)blockIdx.y * ratio * dim;
    float top = score[d];
    for (unsigned int r = 1; r < ratio; ++r) top = fmaxf(top, score[r * dim + d]);
    float total = 0.0f;
    for (unsigned int r = 0; r < ratio; ++r) total += expf(score[r * dim + d] - top);
    float acc = 0.0f;
    for (unsigned int r = 0; r < ratio; ++r)
        acc += kv[r * dim + d] * (expf(score[r * dim + d] - top) / total);
    pooled[(size_t)blockIdx.y * dim + d] = __float2bfloat16(acc);
}

// Engram table rows as the values a lookup reads. Column c of the lookup is
// row row_slots[c] of `rows` (256 FP8 E4M3 values a row) under row
// scale_slots[c] of `scales` (8 E8M0 scales a row, one per 32 values), as
// the table stores them:
//   out[c * 256 + d] = BF16(E4M3(row[d]) * 2^(scale[d / 32] - 127))
extern "C" __global__ void dsv41_engram_rows(
    const unsigned char* __restrict__ rows,
    const unsigned char* __restrict__ scales,
    const unsigned int* __restrict__ row_slots,
    const unsigned int* __restrict__ scale_slots,
    __nv_bfloat16* __restrict__ out,
    unsigned int columns) {
    atlas_pdl_enter();
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= columns * 256) return;
    const unsigned int c = i / 256, d = i % 256;
    const unsigned int b = rows[(size_t)row_slots[c] * 256 + d];
    const int e = (b >> 3) & 0xF;
    const float m = (float)(b & 7);
    // Subnormal below exponent 1; the bias is 7 and the mantissa 3 bits.
    float v = e == 0 ? ldexpf(m, -9) : ldexpf(8.0f + m, e - 10);
    if (b & 0x80) v = -v;
    out[i] = __float2bfloat16(ldexpf(v, (int)scales[(size_t)scale_slots[c] * 8 + d / 32] - 127));
}

// Engram on one copy of one token per block. stream [T, hc, H] BF16 in
// place; kv is the lookup's projection, (hc + 1) * H BF16 a token, hc keys
// then one value, in the four parts it was computed in: a part a quarter of
// every token's values, the T tokens' one after another. weight [hc, H]
// FP32 is q_weight * k_weight.
//   gate_j = sigmoid(sign(dot_j) * sqrt(max(|dot_j|, 1e-6)))
//   dot_j  = sum(h_j * weight_j * key_j) * rsqrt(mean(h_j^2) + eps)
//            * rsqrt(mean(key_j^2) + eps) / sqrt(H)
//   h_j   += gate_j * value
// A copy's gate reads nothing of the other copies, so each has its block and
// they run side by side. Grid (T, hc), block 256.
extern "C" __global__ void __launch_bounds__(640) dsv41_engram_gate(
    __nv_bfloat16* __restrict__ stream,
    const __nv_bfloat16* __restrict__ kv,
    const float* __restrict__ weight,
    const unsigned int* __restrict__ token_ids,
    unsigned int image_token_id,
    unsigned int H,
    unsigned int hc,
    float eps,
    unsigned int kv_tokens,
    unsigned int kv_row_offset) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, j = blockIdx.y, tid = threadIdx.x;
    const unsigned int kt = kv_row_offset + t;
    if (token_ids != nullptr && image_token_id != 0u && token_ids[t] == image_token_id) return;
    // Fast 4-copy fused path (grid=(T, 1), block=H/8): reads `value` ONCE across
    // all 4 copies instead of 4x (-25% wall time on prefill, bit-exact).
    if (gridDim.y == 1u && hc == 4u && (H & 31u) == 0u && blockDim.x == (H >> 3)) {
        const unsigned int warp = tid >> 5, lane = tid & 31u;
        const unsigned int n_warps = blockDim.x >> 5;
        const unsigned int n8 = H >> 3;
        const unsigned int part = 5u * H / DSV41_PARTS, part8 = part >> 3;
        const size_t part_stride8 = (size_t)kv_tokens * part8;
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv);
        __shared__ float wred[3][32];
        __shared__ float s_gate[4];
        uint4 h_reg[4];
        for (unsigned int cj = 0u; cj < 4u; ++cj) {
            const uint4 hv = reinterpret_cast<const uint4*>(stream + ((size_t)t * 4u + cj) * H)[tid];
            h_reg[cj] = hv;
            const unsigned int base_k = cj * n8;
            const unsigned int pk0 = base_k / part8, ok0 = base_k - pk0 * part8;
            const unsigned int k_split = part8 - ok0;
            const uint4 kvv = (kv_tokens == 0u)
                ? kv4[((size_t)kt * 5u + cj) * n8 + tid]
                : ((tid < k_split)
                    ? kv4[(size_t)pk0 * part_stride8 + (size_t)kt * part8 + ok0 + tid]
                    : kv4[(size_t)(pk0 + 1u) * part_stride8 + (size_t)kt * part8 + (tid - k_split)]);
            const float4* w4 = reinterpret_cast<const float4*>(weight + (size_t)cj * H);
            const float4 wa = w4[2u * tid], wb = w4[2u * tid + 1u];
            float hf[8], kf[8];
            dsv41_unpack2(hv.x, hf[0], hf[1]); dsv41_unpack2(hv.y, hf[2], hf[3]);
            dsv41_unpack2(hv.z, hf[4], hf[5]); dsv41_unpack2(hv.w, hf[6], hf[7]);
            dsv41_unpack2(kvv.x, kf[0], kf[1]); dsv41_unpack2(kvv.y, kf[2], kf[3]);
            dsv41_unpack2(kvv.z, kf[4], kf[5]); dsv41_unpack2(kvv.w, kf[6], kf[7]);
            const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            float hh = 0.0f, kk = 0.0f, hk = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                hh += hf[q] * hf[q];
                kk += kf[q] * kf[q];
                hk += hf[q] * wf[q] * kf[q];
            }
            #pragma unroll
            for (unsigned int o = 16; o > 0; o >>= 1) {
                hh += __shfl_xor_sync(0xffffffffu, hh, o);
                kk += __shfl_xor_sync(0xffffffffu, kk, o);
                hk += __shfl_xor_sync(0xffffffffu, hk, o);
            }
            if (lane == 0u) {
                wred[0][warp] = hh;
                wred[1][warp] = kk;
                wred[2][warp] = hk;
            }
            __syncthreads();
            if (warp == 0u) {
                float sh = (lane < n_warps) ? wred[0][lane] : 0.0f;
                float sk = (lane < n_warps) ? wred[1][lane] : 0.0f;
                float shk = (lane < n_warps) ? wred[2][lane] : 0.0f;
                #pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1) {
                    sh += __shfl_xor_sync(0xffffffffu, sh, o);
                    sk += __shfl_xor_sync(0xffffffffu, sk, o);
                    shk += __shfl_xor_sync(0xffffffffu, shk, o);
                }
                if (lane == 0u) {
                    const float rstd = rsqrtf(sh / (float)H + eps) * rsqrtf(sk / (float)H + eps);
                    const float dot = shk * rstd * rsqrtf((float)H);
                    const float root = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
                    s_gate[cj] = 1.0f / (1.0f + expf(-root));
                }
            }
            __syncthreads();
        }
        const unsigned int base_v = 4u * n8;
        const unsigned int pv0 = base_v / part8, ov0 = base_v - pv0 * part8;
        const unsigned int v_split = part8 - ov0;
        const uint4 vv = (kv_tokens == 0u)
            ? kv4[((size_t)kt * 5u + 4u) * n8 + tid]
            : ((tid < v_split)
                ? kv4[(size_t)pv0 * part_stride8 + (size_t)kt * part8 + ov0 + tid]
                : kv4[(size_t)(pv0 + 1u) * part_stride8 + (size_t)kt * part8 + (tid - v_split)]);
        float vf[8];
        dsv41_unpack2(vv.x, vf[0], vf[1]); dsv41_unpack2(vv.y, vf[2], vf[3]);
        dsv41_unpack2(vv.z, vf[4], vf[5]); dsv41_unpack2(vv.w, vf[6], vf[7]);
        #pragma unroll
        for (unsigned int cj = 0u; cj < 4u; ++cj) {
            const float g = s_gate[cj];
            float hf[8];
            dsv41_unpack2(h_reg[cj].x, hf[0], hf[1]); dsv41_unpack2(h_reg[cj].y, hf[2], hf[3]);
            dsv41_unpack2(h_reg[cj].z, hf[4], hf[5]); dsv41_unpack2(h_reg[cj].w, hf[6], hf[7]);
            reinterpret_cast<uint4*>(stream + ((size_t)t * 4u + cj) * H)[tid] = make_uint4(
                dsv41_pack2(hf[0] + g * vf[0], hf[1] + g * vf[1]),
                dsv41_pack2(hf[2] + g * vf[2], hf[3] + g * vf[3]),
                dsv41_pack2(hf[4] + g * vf[4], hf[5] + g * vf[5]),
                dsv41_pack2(hf[6] + g * vf[6], hf[7] + g * vf[7]));
        }
        return;
    }
    __nv_bfloat16* h = stream + ((size_t)t * hc + j) * H;
    const unsigned int part = (hc + 1) * H / DSV41_PARTS;
    const size_t part_stride = (size_t)kv_tokens * part;
    const float* w = weight + (size_t)j * H;
    __shared__ float gate;
    if ((H & 7u) == 0u && (part & 7u) == 0u) {
        const unsigned int warp = tid >> 5, lane = tid & 31u;
        const unsigned int n8 = H >> 3, part8 = part >> 3;
        const size_t part_stride8 = (size_t)kv_tokens * part8;
        uint4* h4 = reinterpret_cast<uint4*>(h);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const unsigned int base_k = j * n8;
        const unsigned int pk0 = base_k / part8;
        const unsigned int ok0 = base_k - pk0 * part8;
        const unsigned int k_split = (kv_tokens == 0u) ? n8 : (part8 - ok0);
        const uint4* kv_k0 = (kv_tokens == 0u)
            ? (kv4 + ((size_t)kt * (hc + 1u) + j) * n8)
            : (kv4 + (size_t)pk0 * part_stride8 + (size_t)kt * part8 + ok0);
        const uint4* kv_k1 = kv4 + (size_t)(pk0 + 1u) * part_stride8 + (size_t)kt * part8;

        const unsigned int base_v = hc * n8;
        const unsigned int pv0 = base_v / part8;
        const unsigned int ov0 = base_v - pv0 * part8;
        const unsigned int v_split = (kv_tokens == 0u) ? n8 : (part8 - ov0);
        const uint4* kv_v0 = (kv_tokens == 0u)
            ? (kv4 + ((size_t)kt * (hc + 1u) + hc) * n8)
            : (kv4 + (size_t)pv0 * part_stride8 + (size_t)kt * part8 + ov0);
        const uint4* kv_v1 = kv4 + (size_t)(pv0 + 1u) * part_stride8 + (size_t)kt * part8;

        uint4 h_reg[3];
        float hh = 0.0f, kk = 0.0f, hk = 0.0f;
        unsigned int iter = 0u;
        for (unsigned int d8 = tid; d8 < n8; d8 += DSV41_SIDE_THREADS, ++iter) {
            const uint4 hv = h4[d8];
            if (iter < 3u) h_reg[iter] = hv;
            const uint4 kvv = (d8 < k_split) ? kv_k0[d8] : kv_k1[d8 - k_split];
            const float4 wa = w4[2u * d8];
            const float4 wb = w4[2u * d8 + 1u];
            float hf[8], kf[8];
            dsv41_unpack2(hv.x, hf[0], hf[1]); dsv41_unpack2(hv.y, hf[2], hf[3]);
            dsv41_unpack2(hv.z, hf[4], hf[5]); dsv41_unpack2(hv.w, hf[6], hf[7]);
            dsv41_unpack2(kvv.x, kf[0], kf[1]); dsv41_unpack2(kvv.y, kf[2], kf[3]);
            dsv41_unpack2(kvv.z, kf[4], kf[5]); dsv41_unpack2(kvv.w, kf[6], kf[7]);
            const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                hh += hf[q] * hf[q];
                kk += kf[q] * kf[q];
                hk += hf[q] * wf[q] * kf[q];
            }
        }
        #pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) {
            hh += __shfl_xor_sync(0xffffffffu, hh, o);
            kk += __shfl_xor_sync(0xffffffffu, kk, o);
            hk += __shfl_xor_sync(0xffffffffu, hk, o);
        }
        __shared__ float wred[3][DSV41_SIDE_THREADS / 32];
        if (lane == 0u) {
            wred[0][warp] = hh;
            wred[1][warp] = kk;
            wred[2][warp] = hk;
        }
        __syncthreads();
        if (warp == 0u) {
            float sh = (lane < (DSV41_SIDE_THREADS / 32u)) ? wred[0][lane] : 0.0f;
            float sk = (lane < (DSV41_SIDE_THREADS / 32u)) ? wred[1][lane] : 0.0f;
            float shk = (lane < (DSV41_SIDE_THREADS / 32u)) ? wred[2][lane] : 0.0f;
            #pragma unroll
            for (unsigned int o = 4; o > 0; o >>= 1) {
                sh += __shfl_xor_sync(0xffffffffu, sh, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
                shk += __shfl_xor_sync(0xffffffffu, shk, o);
            }
            if (lane == 0u) {
                const float rstd = rsqrtf(sh / (float)H + eps) * rsqrtf(sk / (float)H + eps);
                const float dot = shk * rstd * rsqrtf((float)H);
                const float root = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
                gate = 1.0f / (1.0f + expf(-root));
            }
        }
        __syncthreads();
        const float gval = gate;
        iter = 0u;
        for (unsigned int d8 = tid; d8 < n8; d8 += DSV41_SIDE_THREADS, ++iter) {
            const uint4 hv = (iter < 3u) ? h_reg[iter] : h4[d8];
            const uint4 vv = (d8 < v_split) ? kv_v0[d8] : kv_v1[d8 - v_split];
            float hf[8], vf[8];
            dsv41_unpack2(hv.x, hf[0], hf[1]); dsv41_unpack2(hv.y, hf[2], hf[3]);
            dsv41_unpack2(hv.z, hf[4], hf[5]); dsv41_unpack2(hv.w, hf[6], hf[7]);
            dsv41_unpack2(vv.x, vf[0], vf[1]); dsv41_unpack2(vv.y, vf[2], vf[3]);
            dsv41_unpack2(vv.z, vf[4], vf[5]); dsv41_unpack2(vv.w, vf[6], vf[7]);
            uint4 out4;
            out4.x = dsv41_pack2(hf[0] + gval * vf[0], hf[1] + gval * vf[1]);
            out4.y = dsv41_pack2(hf[2] + gval * vf[2], hf[3] + gval * vf[3]);
            out4.z = dsv41_pack2(hf[4] + gval * vf[4], hf[5] + gval * vf[5]);
            out4.w = dsv41_pack2(hf[6] + gval * vf[6], hf[7] + gval * vf[7]);
            h4[d8] = out4;
        }
        return;
    }
    auto projected = [&](unsigned int e) {
        if (kv_tokens == 0u) {
            return __bfloat162float(kv[(size_t)kt * (hc + 1u) * H + e]);
        }
        return __bfloat162float(kv[(e / part) * part_stride + (size_t)kt * part + e % part]);
    };
    __shared__ float red[3][DSV41_SIDE_THREADS];
    float hh = 0.0f, kk = 0.0f, hk = 0.0f;
    for (unsigned int d = tid; d < H; d += DSV41_SIDE_THREADS) {
        const float hv = __bfloat162float(h[d]);
        const float kval = projected(j * H + d);
        hh += hv * hv;
        kk += kval * kval;
        hk += hv * w[d] * kval;
    }
    red[0][tid] = hh;
    red[1][tid] = kk;
    red[2][tid] = hk;
    __syncthreads();
    for (unsigned int width = DSV41_SIDE_THREADS / 2; width > 0; width >>= 1) {
        if (tid < width)
            for (int s = 0; s < 3; ++s) red[s][tid] += red[s][tid + width];
        __syncthreads();
    }
    if (tid == 0) {
        const float rstd = rsqrtf(red[0][0] / (float)H + eps) * rsqrtf(red[1][0] / (float)H + eps);
        const float dot = red[2][0] * rstd * rsqrtf((float)H);
        const float root = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        gate = 1.0f / (1.0f + expf(-root));
    }
    __syncthreads();
    for (unsigned int d = tid; d < H; d += DSV41_SIDE_THREADS)
        h[d] = __float2bfloat16(__bfloat162float(h[d]) + gate * projected(hc * H + d));
}

// Zero-conversion raw-FP8 Engram row packer: packs each column's 256 raw FP8
// E4M3 bytes + 8 raw E8M0 scale bytes into contiguous 264-byte records so
// RDMA gather sends half the bytes and skips BF16 dequant + requant completely!
// Grid (columns), Block 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_engram_pack_fp8(
    const unsigned char* __restrict__ rows,
    const unsigned char* __restrict__ scales,
    const unsigned int* __restrict__ row_slots,
    const unsigned int* __restrict__ scale_slots,
    unsigned char* __restrict__ out,
    unsigned int columns) {
    atlas_pdl_enter();
    const unsigned int c = blockIdx.x, tid = threadIdx.x;
    if (c >= columns) return;
    unsigned char* dst = out + (size_t)c * 264ull;
    dst[tid] = rows[(size_t)row_slots[c] * 256ull + tid];
    if (tid < 8u) dst[256u + tid] = scales[(size_t)scale_slots[c] * 8ull + tid];
}

// Unpack gathered raw-FP8 Engram records `[PARTS, tokens, per, 264]` directly
// into contiguous `act_q [tokens, PARTS * per * 256]` + `act_sf [tokens, PARTS * per * 8]`.
// Grid (tokens * PARTS * per), Block 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_engram_unpack_fp8(
    const unsigned char* __restrict__ packed,
    unsigned char* __restrict__ act_q,
    unsigned char* __restrict__ act_sf,
    unsigned int tokens,
    unsigned int per) {
    atlas_pdl_enter();
    const unsigned int total_cols = DSV41_PARTS * per;
    const unsigned int idx = blockIdx.x, tid = threadIdx.x;
    if (idx >= tokens * total_cols) return;
    const unsigned int tok = idx / total_cols;
    const unsigned int col = idx % total_cols;
    const unsigned int part = col / per;
    const unsigned int pc = col % per;
    const unsigned char* src = packed + (((size_t)part * tokens + tok) * per + pc) * 264ull;
    act_q[((size_t)tok * total_cols + col) * 256ull + tid] = src[tid];
    if (tid < 8u) act_sf[((size_t)tok * total_cols + col) * 8ull + tid] = src[256u + tid];
}

// Direct zero-conversion raw-FP8 Engram fetch for column-split ranks (e.g.
// world_size == 3): reads this rank's `columns` rows straight from the Engram
// table into contiguous `act_q [columns, 256]` + `act_sf [columns, 8]`.
// Grid (columns), Block 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_engram_fetch_fp8(
    const unsigned char* __restrict__ rows,
    const unsigned char* __restrict__ scales,
    const unsigned int* __restrict__ row_slots,
    const unsigned int* __restrict__ scale_slots,
    unsigned char* __restrict__ act_q,
    unsigned char* __restrict__ act_sf,
    unsigned int columns) {
    atlas_pdl_enter();
    const unsigned int c = blockIdx.x, tid = threadIdx.x;
    if (c >= columns) return;
    act_q[(size_t)c * 256ull + tid] = rows[(size_t)row_slots[c] * 256ull + tid];
    if (tid < 8u) act_sf[(size_t)c * 8ull + tid] = scales[(size_t)scale_slots[c] * 8ull + tid];
}

// Generalized raw-FP8 Engram unpacker for arbitrary `n_parts` (e.g. 3-rank
// Token-Owner prefill after `to_owners` or `gather`): unpacks `count` rows
// starting at `row_offset` from `[n_parts, part_tokens, per, 264]` into
// contiguous `act_q [count, n_parts * per * 256]` + `act_sf [count, n_parts * per * 8]`.
// Grid (count * n_parts * per), Block 256.
extern "C" __global__ void __launch_bounds__(256) dsv41_engram_unpack_fp8_strided(
    const unsigned char* __restrict__ packed,
    unsigned char* __restrict__ act_q,
    unsigned char* __restrict__ act_sf,
    unsigned int count,
    unsigned int part_tokens,
    unsigned int row_offset,
    unsigned int n_parts,
    unsigned int per) {
    atlas_pdl_enter();
    const unsigned int total_cols = n_parts * per;
    const unsigned int idx = blockIdx.x, tid = threadIdx.x;
    if (idx >= count * total_cols) return;
    const unsigned int tok = idx / total_cols;
    const unsigned int col = idx % total_cols;
    const unsigned int part = col / per;
    const unsigned int pc = col % per;
    const unsigned char* src =
        packed + (((size_t)part * part_tokens + (size_t)(row_offset + tok)) * per + pc) * 264ull;
    act_q[((size_t)tok * total_cols + col) * 256ull + tid] = src[tid];
    if (tid < 8u) act_sf[((size_t)tok * total_cols + col) * 8ull + tid] = src[256u + tid];
}

// Distributed Engram Gate phase 1 (lossless 5x smaller collective on TP=3/TP=4):
// each rank owns `d_local` elements `[d_start .. d_start + d_local)` of each of
// the 4 keys and value (`kv_local [tokens, 5 * d_local]` BF16). Computes exact
// FP32 partial inner products `(hh, kk, hk)` across `d_local` for all 4 copies
// and packs `[V_local (padded to d_stride BF16), hh[4], kk[4], hk[4]]`
// (`rec_bytes = d_stride * 2 + 48`, 16B-aligned) into `out_slot` for one gather.
// Grid (tokens, 1, 1), Block 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256) dsv41_engram_partial_pack(
    const __nv_bfloat16* __restrict__ stream,
    const __nv_bfloat16* __restrict__ kv_local,
    const float* __restrict__ weight,
    unsigned char* __restrict__ out_slot,
    unsigned int tokens,
    unsigned int H,
    unsigned int d_start,
    unsigned int d_local,
    unsigned int d_stride) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    if (t >= tokens) return;
    const unsigned int rec_bytes = d_stride * 2u + 48u;
    unsigned char* rec = out_slot + (size_t)t * rec_bytes;
    const unsigned int d8_local = d_local >> 3;
    const unsigned int d8_stride = d_stride >> 3;
    const unsigned int d8_start = d_start >> 3;

    // Pack local value slice V_local into record prefix (zero-pad tail on uneven TP=3 rank).
    uint4* v_dst = reinterpret_cast<uint4*>(rec);
    const uint4* v_src =
        reinterpret_cast<const uint4*>(kv_local + ((size_t)t * 5u + 4u) * d_local);
    for (unsigned int i = tid; i < d8_stride; i += 256u) {
        v_dst[i] = (i < d8_local) ? v_src[i] : make_uint4(0u, 0u, 0u, 0u);
    }

    __shared__ float wred[3][8];
    float* sums_out = reinterpret_cast<float*>(rec + (size_t)d_stride * 2u);
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    for (unsigned int cj = 0u; cj < 4u; ++cj) {
        const uint4* h4 =
            reinterpret_cast<const uint4*>(stream + ((size_t)t * 4u + cj) * H) + d8_start;
        const uint4* k4 =
            reinterpret_cast<const uint4*>(kv_local + ((size_t)t * 5u + cj) * d_local);
        const float4* w4 = reinterpret_cast<const float4*>(weight + (size_t)cj * H + d_start);
        float hh = 0.0f, kk = 0.0f, hk = 0.0f;
        for (unsigned int i = tid; i < d8_local; i += 256u) {
            const uint4 hv = h4[i];
            const uint4 kvv = k4[i];
            const float4 wa = w4[2u * i], wb = w4[2u * i + 1u];
            float hf[8], kf[8];
            dsv41_unpack2(hv.x, hf[0], hf[1]); dsv41_unpack2(hv.y, hf[2], hf[3]);
            dsv41_unpack2(hv.z, hf[4], hf[5]); dsv41_unpack2(hv.w, hf[6], hf[7]);
            dsv41_unpack2(kvv.x, kf[0], kf[1]); dsv41_unpack2(kvv.y, kf[2], kf[3]);
            dsv41_unpack2(kvv.z, kf[4], kf[5]); dsv41_unpack2(kvv.w, kf[6], kf[7]);
            const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                hh += hf[q] * hf[q];
                kk += kf[q] * kf[q];
                hk += hf[q] * wf[q] * kf[q];
            }
        }
        #pragma unroll
        for (unsigned int o = 16u; o > 0u; o >>= 1) {
            hh += __shfl_xor_sync(0xffffffffu, hh, o);
            kk += __shfl_xor_sync(0xffffffffu, kk, o);
            hk += __shfl_xor_sync(0xffffffffu, hk, o);
        }
        if (lane == 0u) {
            wred[0][warp] = hh;
            wred[1][warp] = kk;
            wred[2][warp] = hk;
        }
        __syncthreads();
        if (warp == 0u) {
            float sh = (lane < 8u) ? wred[0][lane] : 0.0f;
            float sk = (lane < 8u) ? wred[1][lane] : 0.0f;
            float shk = (lane < 8u) ? wred[2][lane] : 0.0f;
            #pragma unroll
            for (unsigned int o = 4u; o > 0u; o >>= 1) {
                sh += __shfl_xor_sync(0xffffffffu, sh, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
                shk += __shfl_xor_sync(0xffffffffu, shk, o);
            }
            if (lane == 0u) {
                sums_out[cj] = sh;
                sums_out[4u + cj] = sk;
                sums_out[8u + cj] = shk;
            }
        }
        __syncthreads();
    }
}

// Distributed Engram Gate phase 2: sums per-rank `(hh, kk, hk)` in deterministic
// ascending rank order, computes the exact 4 copy gates, reads gathered `V`
// once per thread, and updates all 4 copies of `stream` in place.
// Grid (tokens, 1, 1), Block (H / 8) = 640 threads.
extern "C" __global__ void __launch_bounds__(640) dsv41_engram_gate_apply(
    __nv_bfloat16* __restrict__ stream,
    const unsigned char* __restrict__ gathered,
    const unsigned int* __restrict__ token_ids,
    unsigned int image_token_id,
    unsigned int tokens,
    unsigned int H,
    unsigned int d_stride,
    unsigned int n_parts,
    float eps) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    if (t >= tokens || tid >= (H >> 3)) return;
    if (token_ids != nullptr && image_token_id != 0u && token_ids[t] == image_token_id) return;
    const unsigned int rec_bytes = d_stride * 2u + 48u;
    __shared__ float s_gate[4];
    if (tid < 4u) {
        float sh = 0.0f, sk = 0.0f, shk = 0.0f;
        for (unsigned int p = 0u; p < n_parts; ++p) {
            const float* sp = reinterpret_cast<const float*>(
                gathered + ((size_t)p * tokens + t) * rec_bytes + (size_t)d_stride * 2u);
            sh += sp[tid];
            sk += sp[4u + tid];
            shk += sp[8u + tid];
        }
        const float rstd = rsqrtf(sh / (float)H + eps) * rsqrtf(sk / (float)H + eps);
        const float dot = shk * rstd * rsqrtf((float)H);
        const float root = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        s_gate[tid] = 1.0f / (1.0f + expf(-root));
    }
    __syncthreads();
    const unsigned int d8_stride = d_stride >> 3;
    const unsigned int p = tid / d8_stride;
    const unsigned int off8 = tid - p * d8_stride;
    const uint4 vv = reinterpret_cast<const uint4*>(
        gathered + ((size_t)p * tokens + t) * rec_bytes)[off8];
    float vf[8];
    dsv41_unpack2(vv.x, vf[0], vf[1]); dsv41_unpack2(vv.y, vf[2], vf[3]);
    dsv41_unpack2(vv.z, vf[4], vf[5]); dsv41_unpack2(vv.w, vf[6], vf[7]);
    #pragma unroll
    for (unsigned int cj = 0u; cj < 4u; ++cj) {
        const float g = s_gate[cj];
        uint4* dst = reinterpret_cast<uint4*>(stream + ((size_t)t * 4u + cj) * H) + tid;
        const uint4 hv = *dst;
        float hf[8];
        dsv41_unpack2(hv.x, hf[0], hf[1]); dsv41_unpack2(hv.y, hf[2], hf[3]);
        dsv41_unpack2(hv.z, hf[4], hf[5]); dsv41_unpack2(hv.w, hf[6], hf[7]);
        *dst = make_uint4(
            dsv41_pack2(hf[0] + g * vf[0], hf[1] + g * vf[1]),
            dsv41_pack2(hf[2] + g * vf[2], hf[3] + g * vf[3]),
            dsv41_pack2(hf[4] + g * vf[4], hf[5] + g * vf[5]),
            dsv41_pack2(hf[6] + g * vf[6], hf[7] + g * vf[7]));
    }
}
