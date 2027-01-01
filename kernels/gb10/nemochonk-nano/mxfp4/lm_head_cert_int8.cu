// SPDX-License-Identifier: AGPL-3.0-only
// Mathematically certified 0-ULP exact LM head over unmodified BF16 output.weight.
//
// Builds a per-row symmetric INT8 sidecar Q_v plus exact FP32 residual L2 norm
// r_v = ||W_v - Q_v * s_v||_2 at load time without modifying output.weight.
// Every INT8 value in [-127, 127] is exact in BF16, so BF16 MMA accumulates
// dot(x, Q_v) * s_v with zero activation quantization error. By Cauchy-Schwarz:
//   |x . W_v - approx_v| <= ||x||_2 * r_v (+ small FP32 rounding bound).
// Every vocab row whose certified upper bound reaches the exact FP32 score of
// the top-1 approx token is rescored in exact FP32 against unmodified BF16 W.
// If a pathological row overflows 2048 survivors, an in-graph fallback scans
// all N rows in exact BF16 -> FP32 so argmax is guaranteed 0-ULP bit-exact.

#include <cuda_bf16.h>
#include "../../common/atlas_pdl.cuh"
#include <stdint.h>

static constexpr unsigned CERT_CAND_STRIDE = 2048u;
static constexpr unsigned CERT_OVERFLOW_SENTINEL = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t cert_float_to_ordered(float f) {
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ unsigned long long cert_pack_best(float v, unsigned n) {
    uint64_t hi = (uint64_t)cert_float_to_ordered(v);
    uint64_t lo = (uint64_t)(0xFFFFFFFFu - n);
    return (unsigned long long)((hi << 32) | lo);
}

__device__ __forceinline__ unsigned cert_unpack_id(unsigned long long packed) {
    return 0xFFFFFFFFu - (unsigned)(packed & 0xFFFFFFFFull);
}

__device__ __forceinline__ unsigned cert_i8x2_to_bf16x2(uint32_t packed_2b) {
    int v0 = (int)(signed char)(packed_2b & 0xFFu);
    int v1 = (int)(signed char)((packed_2b >> 8) & 0xFFu);
    __nv_bfloat162 h = __floats2bfloat162_rn((float)v0, (float)v1);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void cert_mma_bf16(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Pass 0 (load time): per-row symmetric INT8 scale + exact residual L2 norm.
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_row_stats(
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ row_scale,
    float* __restrict__ row_err,
    const unsigned N,
    const unsigned K
) {
    const unsigned n = blockIdx.x;
    if (n >= N) return;
    const unsigned tid = threadIdx.x;
    const __nv_bfloat16* wrow = W + (size_t)n * K;

    float local_max = 0.0f;
    float local_norm2 = 0.0f;
    for (unsigned k = tid; k < K; k += 256u) {
        float v = __bfloat162float(wrow[k]);
        local_max = fmaxf(local_max, fabsf(v));
        local_norm2 = fmaf(v, v, local_norm2);
    }
    __shared__ float sm[8], sn[8];
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        local_norm2 += __shfl_xor_sync(0xffffffffu, local_norm2, off);
    }
    if ((tid & 31u) == 0u) {
        sm[tid >> 5] = local_max;
        sn[tid >> 5] = local_norm2;
    }
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? sm[tid] : 0.0f;
        float s = (tid < 8u) ? sn[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (tid == 0u) {
            sm[0] = m;
            sn[0] = sqrtf(s);
        }
    }
    __syncthreads();

    const float rmax = sm[0];
    const float wnorm = sn[0];
    const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;

    float err2 = 0.0f;
    if (sc > 0.0f) {
        for (unsigned k = tid; k < K; k += 256u) {
            float v = __bfloat162float(wrow[k]);
            int q = __float2int_rn(v / sc);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            float diff = v - (float)q * sc;
            err2 = fmaf(diff, diff, err2);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        err2 += __shfl_xor_sync(0xffffffffu, err2, off);
    }
    if ((tid & 31u) == 0u) sm[tid >> 5] = err2;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        row_scale[n] = sc;
        // Include conservative FP32 summation tolerance so bound is strictly valid.
        row_err[n] = sqrtf(tot) * 1.005f + 2e-4f * wnorm + 1e-6f;
    }
}

// Pass 0b (load time): pack INT8 codes into coalesced m16n8k16 16x32 warp tiles.
// Each lane stores 16 int8 values as one uint4:
//   .x = (g, k0..k0+1), (g+8, k0..k0+1)
//   .y = (g, k1..k1+1), (g+8, k1..k1+1)
//   .z = (g, k2..k2+1), (g+8, k2..k2+1)
//   .w = (g, k3..k3+1), (g+8, k3..k3+1)
// Grid: (ceil(N / 16), K / 32, 1), Block: (32, 1, 1).
extern "C" __global__ void lm_head_cert_pack(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ row_scale,
    uint4* __restrict__ q_packed,
    const unsigned N,
    const unsigned K
) {
    const unsigned tile = blockIdx.x;
    const unsigned grp = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned G = K >> 5;
    if (grp >= G) return;

    __shared__ uint8_t s_q[16][32];
    for (unsigned r = 0u; r < 16u; ++r) {
        const unsigned n = tile * 16u + r;
        int q = 0;
        if (n < N) {
            const float sc = row_scale[n];
            if (sc > 0.0f) {
                float v = __bfloat162float(W[(size_t)n * K + grp * 32u + lane]);
                q = __float2int_rn(v / sc);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
            }
        }
        s_q[r][lane] = (uint8_t)(signed char)q;
    }
    __syncwarp();

    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned k0 = 2u * q;
    const unsigned k1 = 2u * q + 8u;
    const unsigned k2 = 16u + 2u * q;
    const unsigned k3 = 16u + 2u * q + 8u;

    auto pack4 = [&](unsigned kk) -> uint32_t {
        return (uint32_t)s_q[g][kk]
            | ((uint32_t)s_q[g][kk + 1u] << 8)
            | ((uint32_t)s_q[g + 8u][kk] << 16)
            | ((uint32_t)s_q[g + 8u][kk + 1u] << 24);
    };

    q_packed[((size_t)tile * G + grp) * 32u + lane] = make_uint4(
        pack4(k0), pack4(k1), pack4(k2), pack4(k3)
    );
}

// Pass 1a: compute ||X[r]||_2 and zero per-row tracking state.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_init(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ x_norms,
    unsigned long long* __restrict__ row_best,
    unsigned* __restrict__ cand_count,
    const unsigned K
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const __nv_bfloat16* xrow = X + (size_t)r * K;

    float s = 0.0f;
    for (unsigned k = tid; k < K; k += 256u) {
        float v = __bfloat162float(xrow[k]);
        s = fmaf(v, v, s);
    }
    __shared__ float sp[8];
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if ((tid & 31u) == 0u) sp[tid >> 5] = s;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sp[i];
        x_norms[r] = sqrtf(tot);
        row_best[r] = cert_pack_best(-1e30f, 0u);
        cand_count[2u * r] = 0u;
        cand_count[2u * r + 1u] = 0u;
    }
}

// Pass 1b: exact INT8-sidecar x BF16-activation MMA screen.
// Grid: (ceil(N / 128), 1, 1), Block: (256, 1, 1) -> 8 warps x 16 rows = 128 vocab rows/CTA.
template <unsigned NT>
__device__ __forceinline__ void lm_head_cert_screen_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    constexpr unsigned RCAP = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __nv_bfloat16 s_x[RCAP][XSTRIDE];
    __shared__ unsigned long long s_best[RCAP][8];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = lane >> 2;
    const unsigned q = lane & 3u;
    const unsigned tile = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G = K >> 5;
    const unsigned n_steps = K >> 9;

    float acc[NT][4];
    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < n_steps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned g0 = step * 16u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6;
            const unsigned c8 = idx & 63u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                xv = *reinterpret_cast<const uint4*>(X + (size_t)rr * K + k0 + c8 * 8u);
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = xv;
        }
        __syncthreads();

        if (tile < ntiles) {
            const uint4* q_ptr = q_packed + ((size_t)tile * G + g0) * 32u + lane;
            #pragma unroll
            for (unsigned lg = 0u; lg < 16u; ++lg) {
                const uint4 w = __ldcs(q_ptr + (size_t)lg * 32u);
                const unsigned ks0 = lg * 32u;
                // Half 0 (k = 0..15)
                const unsigned a0[4] = {
                    cert_i8x2_to_bf16x2(w.x),
                    cert_i8x2_to_bf16x2(w.x >> 16),
                    cert_i8x2_to_bf16x2(w.y),
                    cert_i8x2_to_bf16x2(w.y >> 16),
                };
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks0 + 2u * q]);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks0 + 8u + 2u * q]);
                    cert_mma_bf16(acc[nt], a0, b0, b1);
                }
                // Half 1 (k = 16..31)
                const unsigned a1[4] = {
                    cert_i8x2_to_bf16x2(w.z),
                    cert_i8x2_to_bf16x2(w.z >> 16),
                    cert_i8x2_to_bf16x2(w.w),
                    cert_i8x2_to_bf16x2(w.w >> 16),
                };
                #pragma unroll
                for (unsigned nt = 0u; nt < NT; ++nt) {
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks0 + 16u + 2u * q]);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks0 + 24u + 2u * q]);
                    cert_mma_bf16(acc[nt], a1, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const unsigned n0 = tile * 16u + g;
    const unsigned n1 = n0 + 8u;
    const float sc0 = (n0 < N) ? row_scale[n0] : 0.0f;
    const float sc1 = (n1 < N) ? row_scale[n1] : 0.0f;

    #pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q;
        const unsigned r1 = r0 + 1u;
        unsigned long long b0 = cert_pack_best(-1e30f, 0u);
        unsigned long long b1 = cert_pack_best(-1e30f, 0u);
        if (n0 < N) {
            if (r0 < rows) {
                float v = acc[nt][0] * sc0;
                out_f32[(size_t)r0 * N + n0] = v;
                b0 = max(b0, cert_pack_best(v, n0));
            }
            if (r1 < rows) {
                float v = acc[nt][1] * sc0;
                out_f32[(size_t)r1 * N + n0] = v;
                b1 = max(b1, cert_pack_best(v, n0));
            }
        }
        if (n1 < N) {
            if (r0 < rows) {
                float v = acc[nt][2] * sc1;
                out_f32[(size_t)r0 * N + n1] = v;
                b0 = max(b0, cert_pack_best(v, n1));
            }
            if (r1 < rows) {
                float v = acc[nt][3] * sc1;
                out_f32[(size_t)r1 * N + n1] = v;
                b1 = max(b1, cert_pack_best(v, n1));
            }
        }
        #pragma unroll
        for (unsigned off = 4u; off <= 16u; off <<= 1) {
            b0 = max(b0, __shfl_xor_sync(0xffffffffu, b0, off));
            b1 = max(b1, __shfl_xor_sync(0xffffffffu, b1, off));
        }
        if (g == 0u) {
            s_best[r0][warp] = b0;
            s_best[r1][warp] = b1;
        }
    }
    __syncthreads();
    if (tid < rows) {
        unsigned long long best = cert_pack_best(-1e30f, 0u);
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) best = max(best, s_best[tid][w]);
        atomicMax(&row_best[tid], best);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_cert_screen_8(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_screen_tc<1>(X, q_packed, row_scale, out_f32, row_best, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_screen_16(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    lm_head_cert_screen_tc<2>(X, q_packed, row_scale, out_f32, row_best, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) lm_head_cert_screen_32(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ q_packed,
    const float* __restrict__ row_scale,
    float* __restrict__ out_f32,
    unsigned long long* __restrict__ row_best,
    const unsigned rows,
    const unsigned N,
    const unsigned K
) {
    atlas_pdl_enter();
    if (rows <= 24u) {
        lm_head_cert_screen_tc<3>(X, q_packed, row_scale, out_f32, row_best, rows, N, K);
    } else {
        lm_head_cert_screen_tc<4>(X, q_packed, row_scale, out_f32, row_best, rows, N, K);
    }
}

// Pass 2: compute exact FP32 score of the top-1 approx candidate for each row.
// Grid: (rows, 1, 1), Block: (64, 1, 1) — matches vocab_dot accumulation order.
extern "C" __global__ void lm_head_cert_exact_top(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const unsigned long long* __restrict__ row_best,
    float* __restrict__ exact_top,
    const unsigned K
) {
    atlas_pdl_enter();
    const unsigned r = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned token = cert_unpack_id(row_best[r]);
    const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)token * K);
    const uint4* xv = reinterpret_cast<const uint4*>(X + (size_t)r * K);
    float acc = 0.0f;
    for (unsigned k = lane; k < (K >> 3); k += 64u) {
        const uint4 wq = wv[k];
        const uint4 xq = xv[k];
        const unsigned bw[4] = {wq.x, wq.y, wq.z, wq.w};
        const unsigned bx[4] = {xq.x, xq.y, xq.z, xq.w};
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            acc += __bfloat162float(__ushort_as_bfloat16(bx[z] & 0xFFFFu))
                 * __bfloat162float(__ushort_as_bfloat16(bw[z] & 0xFFFFu));
            acc += __bfloat162float(__ushort_as_bfloat16(bx[z] >> 16))
                 * __bfloat162float(__ushort_as_bfloat16(bw[z] >> 16));
        }
    }
    __shared__ float sp[2];
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if ((lane & 31u) == 0u) sp[lane >> 5] = acc;
    __syncthreads();
    if (lane == 0u) exact_top[r] = sp[0] + sp[1];
}

// Pass 3: collect every vocab token whose certified Cauchy-Schwarz upper bound
// is >= exact_top[r]. Always includes the top-1 approx token itself.
// Grid: (ceil(N / 2048), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_filter(
    const float* __restrict__ out_f32,
    const float* __restrict__ x_norms,
    const float* __restrict__ row_err,
    const float* __restrict__ exact_top,
    const unsigned long long* __restrict__ row_best,
    unsigned* __restrict__ cand_count,
    unsigned* __restrict__ cand_ids,
    const unsigned N
) {
    const unsigned r = blockIdx.y;
    const unsigned base = blockIdx.x * 2048u + threadIdx.x * 8u;
    if (base >= N) return;

    const float xn = x_norms[r];
    const float thresh = exact_top[r];
    const bool bad = !isfinite(xn) || !isfinite(thresh);
    const unsigned top_id = cert_unpack_id(row_best[r]);
    const float* row_out = out_f32 + (size_t)r * N;

    #pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        const unsigned n = base + i;
        if (n >= N) break;
        const float ub = row_out[n] + xn * row_err[n];
        if (bad || n == top_id || ub >= thresh) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < CERT_CAND_STRIDE) {
                cand_ids[(size_t)r * CERT_CAND_STRIDE + idx] = n;
            }
        }
    }
}

// Pass 4 (bucket split + overflow safeguard):
// - If 512 < cand_count[2*r] <= 2048, split into (512, tot-512) for nano_refine/nano_best_batch.
// - If cand_count[2*r] > 2048 (pathological all-tie / NaN), compute exact BF16->FP32 logits
//   into out_f32 for row r and set cand_count[2*r+1] = CERT_OVERFLOW_SENTINEL.
// Grid: (256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void lm_head_cert_overflow_fallback(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ out_f32,
    unsigned* __restrict__ cand_count,
    const unsigned N,
    const unsigned K
) {
    const unsigned r = blockIdx.y;
    const unsigned tot = cand_count[2u * r];
    if (tot <= CERT_CAND_STRIDE) {
        if (tot > 512u && blockIdx.x == 0u && threadIdx.x == 0u) {
            cand_count[2u * r + 1u] = tot - 512u;
            cand_count[2u * r] = 512u;
        }
        return;
    }

    const unsigned lane = threadIdx.x & 63u;
    const unsigned group = threadIdx.x >> 6;
    const uint4* xv = reinterpret_cast<const uint4*>(X + (size_t)r * K);
    __shared__ float sp[8];

    for (unsigned n = 4u * blockIdx.x + group; n < N; n += 4u * gridDim.x) {
        const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)n * K);
        float acc = 0.0f;
        for (unsigned k = lane; k < (K >> 3); k += 64u) {
            const uint4 wq = wv[k];
            const uint4 xq = xv[k];
            const unsigned bw[4] = {wq.x, wq.y, wq.z, wq.w};
            const unsigned bx[4] = {xq.x, xq.y, xq.z, xq.w};
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                acc += __bfloat162float(__ushort_as_bfloat16(bx[z] & 0xFFFFu))
                     * __bfloat162float(__ushort_as_bfloat16(bw[z] & 0xFFFFu));
                acc += __bfloat162float(__ushort_as_bfloat16(bx[z] >> 16))
                     * __bfloat162float(__ushort_as_bfloat16(bw[z] >> 16));
            }
        }
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
        if ((lane & 31u) == 0u) sp[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (lane == 0u) {
            out_f32[(size_t)r * N + n] = sp[2u * group] + sp[2u * group + 1u];
            if (n == 0u) cand_count[2u * r + 1u] = CERT_OVERFLOW_SENTINEL;
        }
        __syncthreads();
    }
}
