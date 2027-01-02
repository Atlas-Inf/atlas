// SPDX-License-Identifier: AGPL-3.0-only
//
// Wave 3B Intel Arc Pro B70 (Xe2 / bmg) SYCL kernels:
//   - Roofline BF16 GEMV (SLM s_A + uint4 16B loads + SG16) & batch/f32out
//   - W4A16 GEMM (dequant + 174 TFLOP/s oneMKL XMX) & fused/batched W4A16 GEMV
//   - MoE full decode + prefill (blend, sort, unpermute, grouped W4A16 GEMM)
//   - GDN prefill recurrence
//   - Standard RoPE + Causal/Paged Prefill FlashAttention
//   - QSA top-k select, gather, rows, prefill & sparse decode attention

#include "intel_common.hpp"
#include <algorithm>
#include <vector>

// Reusable scratch buffer for W4A16 -> BF16 dequant + oneMKL XMX GEMM
static void *g_dequant_scratch = nullptr;
static size_t g_dequant_scratch_cap = 0;

static bf16_t *get_dequant_scratch(AtlasIntelCtx *c, size_t elems) {
    size_t bytes = elems * sizeof(bf16_t);
    if (bytes > g_dequant_scratch_cap) {
        if (g_dequant_scratch) sycl::free(g_dequant_scratch, c->q);
        size_t alloc_bytes = std::max(bytes, size_t(64ull * 1024 * 1024));
        g_dequant_scratch = sycl::malloc_device(alloc_bytes, c->q);
        g_dequant_scratch_cap = g_dequant_scratch ? alloc_bytes : 0;
    }
    return static_cast<bf16_t *>(g_dequant_scratch);
}

extern "C" int atlas_intel_dequant_nvfp4_to_bf16(
    void *raw, uint64_t packed_ptr, uint64_t scale_ptr, uint64_t out_ptr,
    float scale2, uint32_t N, uint32_t K);
extern "C" int atlas_intel_gemm_bf16(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr, int64_t M, int64_t N, int64_t K);
extern "C" int atlas_intel_w4a16_gemv(
    void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr, uint64_t c_ptr,
    uint32_t N, uint32_t K, float scale2);
extern "C" int atlas_intel_deinterleave_qkvz(
    void *raw, uint64_t in_ptr, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t num_groups, uint32_t head_k_dim,
    uint32_t vheads_per_group, uint32_t head_v_dim);
extern "C" int atlas_intel_deinterleave_qg(
    void *raw, uint64_t data_ptr, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim, uint32_t stride);

extern "C" {

// ── Roofline BF16 GEMV: C[m, N] = A[m, K] * B[N, K]^T ──
// 16 subgroups (256 threads) per WG, 16 output rows per WG (1 SG per row),
// A cached in SLM when K <= 8192, vectorized uint4 (8 BF16) reads from B.
static int launch_dense_gemv_bf16_impl(
    AtlasIntelCtx *c,
    const bf16_t *A, const bf16_t *B,
    bf16_t *C_bf16, float *C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t out_stride
) {
    if (M > 1 && C_bf16 != nullptr && C_f32 == nullptr) {
        // Use Xe2 XMX tensor cores via oneMKL column-major GEMM: C^T[N, M] = B^T[N, K] * A^T[K, M]
        oneapi::mkl::blas::column_major::gemm(
            c->q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            static_cast<int64_t>(N), static_cast<int64_t>(M), static_cast<int64_t>(K),
            bf16_t(1.0f), B, static_cast<int64_t>(K), A, static_cast<int64_t>(K),
            bf16_t(0.0f), C_bf16, static_cast<int64_t>(out_stride));
        return 0;
    }
    constexpr uint32_t ROWS_PER_WG = 16;
    constexpr uint32_t SG = 16;
    constexpr uint32_t WG = ROWS_PER_WG * SG; // 256
    uint32_t n_groups = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
    bool use_vec8 = ((K & 7u) == 0);
    bool use_slm = (K <= 8192 && M == 1);

    if (use_vec8 && use_slm) {
        c->q.submit([&](sycl::handler &h) {
            auto sA = sycl::local_accessor<float, 1>(K, h);
            h.parallel_for(sycl::nd_range<1>(n_groups * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t lid = it.get_local_id(0);
                    for (uint32_t k = lid; k < K; k += WG) sA[k] = bf16_to_f32(A[k]);
                    sycl::group_barrier(it.get_group());
                    auto sg = it.get_sub_group();
                    uint32_t sg_id = sg.get_group_linear_id();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t row = it.get_group(0) * ROWS_PER_WG + sg_id;
                    if (row >= N) return;
                    const sycl::uint4 *brow = reinterpret_cast<const sycl::uint4 *>(B + (size_t)row * K);
                    uint32_t k_vec = K >> 3;
                    float acc = 0.0f;
                    for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                        sycl::uint4 v = brow[kv];
                        uint32_t k0 = kv << 3;
                        const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&v);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc += sA[k0 + j] * bf16_to_f32(b8[j]);
                        }
                    }
                    float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) {
                        if (C_bf16) C_bf16[row] = f32_to_bf16(sum);
                        if (C_f32)  C_f32[row]  = sum;
                    }
                });
        });
    } else {
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<2>({M, n_groups * WG}, {1, WG}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t m = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t sg_id = sg.get_group_linear_id();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t row = it.get_group(1) * ROWS_PER_WG + sg_id;
                    if (row >= N) return;
                    const bf16_t *arow = A + (size_t)m * K;
                    const bf16_t *brow = B + (size_t)row * K;
                    float acc = 0.0f;
                    if (use_vec8) {
                        const sycl::uint4 *av = reinterpret_cast<const sycl::uint4 *>(arow);
                        const sycl::uint4 *bv = reinterpret_cast<const sycl::uint4 *>(brow);
                        uint32_t kv_n = K >> 3;
                        for (uint32_t kv = lane; kv < kv_n; kv += SG) {
                            sycl::uint4 va = av[kv], vb = bv[kv];
                            const bf16_t *a8 = reinterpret_cast<const bf16_t *>(&va);
                            const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&vb);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) acc += bf16_to_f32(a8[j]) * bf16_to_f32(b8[j]);
                        }
                    } else {
                        for (uint32_t k = lane; k < K; k += SG) acc += bf16_to_f32(arow[k]) * bf16_to_f32(brow[k]);
                    }
                    float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) {
                        if (C_bf16) C_bf16[(size_t)m * out_stride + row] = f32_to_bf16(sum);
                        if (C_f32)  C_f32[(size_t)m * out_stride + row]  = sum;
                    }
                });
        });
    }
    return 0;
}

int atlas_intel_dense_gemv_bf16(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr, uint32_t N, uint32_t K
) {
    try {
        return launch_dense_gemv_bf16_impl(
            static_cast<AtlasIntelCtx *>(raw),
            reinterpret_cast<const bf16_t *>(a_ptr),
            reinterpret_cast<const bf16_t *>(b_ptr),
            reinterpret_cast<bf16_t *>(c_ptr), nullptr, 1, N, K, N);
    } catch (...) { return -1; }
}

int atlas_intel_dense_gemv_bf16_fp32out(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr, uint32_t N, uint32_t K
) {
    try {
        return launch_dense_gemv_bf16_impl(
            static_cast<AtlasIntelCtx *>(raw),
            reinterpret_cast<const bf16_t *>(a_ptr),
            reinterpret_cast<const bf16_t *>(b_ptr),
            nullptr, reinterpret_cast<float *>(c_ptr), 1, N, K, N);
    } catch (...) { return -1; }
}

int atlas_intel_dense_gemv_bf16_batchm(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr,
    uint32_t M, uint32_t N, uint32_t K, uint32_t out_stride
) {
    try {
        return launch_dense_gemv_bf16_impl(
            static_cast<AtlasIntelCtx *>(raw),
            reinterpret_cast<const bf16_t *>(a_ptr),
            reinterpret_cast<const bf16_t *>(b_ptr),
            reinterpret_cast<bf16_t *>(c_ptr), nullptr, M, N, K, out_stride);
    } catch (...) { return -1; }
}

int atlas_intel_gemm_bf16_f32out(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr, int64_t M, int64_t N, int64_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *B = reinterpret_cast<const bf16_t *>(b_ptr);
        auto *C = reinterpret_cast<float *>(c_ptr);
        // Row-major C[M,N] = A[M,K] * B[N,K]^T -> col-major C^T[N,M] = B^T[N,K] * A^T[K,M]
        oneapi::mkl::blas::column_major::gemm(
            c->q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            N, M, K, 1.0f, B, K, A, K, 0.0f, C, N);
        return 0;
    } catch (...) { return -1; }
}

// ── W4A16 GEMM (Xe2 dequant -> 174 TFLOP/s oneMKL XMX) & fused/batched GEMV ──

int atlas_intel_w4a16_gemm(
    void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr, float scale2,
    uint64_t c_ptr, uint32_t M, uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        if (M == 1) {
            return atlas_intel_w4a16_gemv(raw, a_ptr, bp_ptr, bs_ptr, c_ptr, N, K, scale2);
        }
        if (M <= 16 && (K & 15u) == 0) {
            // Zero-sA L1-cached fused NVFP4 batched GEMV (55 us on 8x6144x2048, 1 barrier total!)
            auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
            auto *BP = reinterpret_cast<const uint8_t *>(bp_ptr);
            auto *BS = reinterpret_cast<const uint8_t *>(bs_ptr);
            auto *C = reinterpret_cast<bf16_t *>(c_ptr);
            constexpr uint32_t ROWS_PER_WG = 4;
            constexpr uint32_t SG = 16;
            constexpr uint32_t WG = ROWS_PER_WG * SG;
            uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
            uint32_t m_tiles = (M + 7u) >> 3;
            uint32_t k_packed = K >> 1;
            uint32_t k_groups = K >> 4;
            uint32_t k_bf4 = K >> 3;
            c->q.submit([&](sycl::handler &h) {
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
                auto s_lut = sycl::local_accessor<float, 1>(16, h);
                h.parallel_for(sycl::nd_range<2>({m_tiles, n_wgs * WG}, {1, WG}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t m0 = it.get_group(0) * 8u;
                        uint32_t mb = (M - m0 < 8u) ? (M - m0) : 8u;
                        uint32_t lid = it.get_local_id(1);
                        for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                        if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                        sycl::group_barrier(it.get_group());
                        auto sg = it.get_sub_group();
                        uint32_t row = it.get_group(1) * ROWS_PER_WG + sg.get_group_linear_id();
                        if (row >= N) return;
                        uint32_t lane = sg.get_local_linear_id();
                        const uint64_t *bpr = reinterpret_cast<const uint64_t *>(BP + (size_t)row * k_packed);
                        const uint8_t *bsr = BS + (size_t)row * k_groups;
                        const sycl::uint4 *A4 = reinterpret_cast<const sycl::uint4 *>(A + (size_t)m0 * K);
                        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                        for (uint32_t g = lane; g < k_groups; g += SG) {
                            uint64_t pk = bpr[g];
                            float sc = s_fp8[bsr[g]];
                            float w0=s_lut[pk&15]*sc, w1=s_lut[(pk>>4)&15]*sc, w2=s_lut[(pk>>8)&15]*sc, w3=s_lut[(pk>>12)&15]*sc;
                            float w4=s_lut[(pk>>16)&15]*sc, w5=s_lut[(pk>>20)&15]*sc, w6=s_lut[(pk>>24)&15]*sc, w7=s_lut[(pk>>28)&15]*sc;
                            float w8=s_lut[(pk>>32)&15]*sc, w9=s_lut[(pk>>36)&15]*sc, w10=s_lut[(pk>>40)&15]*sc, w11=s_lut[(pk>>44)&15]*sc;
                            float w12=s_lut[(pk>>48)&15]*sc, w13=s_lut[(pk>>52)&15]*sc, w14=s_lut[(pk>>56)&15]*sc, w15=s_lut[(pk>>60)&15]*sc;
                            uint32_t ak = g << 1;
                            #define DO_W4M(DST, MI) do { \
                                sycl::uint4 u0 = A4[(size_t)(MI)*k_bf4 + ak]; \
                                sycl::uint4 u1 = A4[(size_t)(MI)*k_bf4 + ak + 1]; \
                                const bf16_t *p0 = reinterpret_cast<const bf16_t *>(&u0); \
                                const bf16_t *p1 = reinterpret_cast<const bf16_t *>(&u1); \
                                (DST) += bf16_to_f32(p0[0])*w0+bf16_to_f32(p0[1])*w1+bf16_to_f32(p0[2])*w2+bf16_to_f32(p0[3])*w3 \
                                       + bf16_to_f32(p0[4])*w4+bf16_to_f32(p0[5])*w5+bf16_to_f32(p0[6])*w6+bf16_to_f32(p0[7])*w7 \
                                       + bf16_to_f32(p1[0])*w8+bf16_to_f32(p1[1])*w9+bf16_to_f32(p1[2])*w10+bf16_to_f32(p1[3])*w11 \
                                       + bf16_to_f32(p1[4])*w12+bf16_to_f32(p1[5])*w13+bf16_to_f32(p1[6])*w14+bf16_to_f32(p1[7])*w15; \
                            } while(0)
                            DO_W4M(a0, 0);
                            if (mb > 1) DO_W4M(a1, 1);
                            if (mb > 2) DO_W4M(a2, 2);
                            if (mb > 3) DO_W4M(a3, 3);
                            if (mb > 4) DO_W4M(a4, 4);
                            if (mb > 5) DO_W4M(a5, 5);
                            if (mb > 6) DO_W4M(a6, 6);
                            if (mb > 7) DO_W4M(a7, 7);
                            #undef DO_W4M
                        }
                        #define RED_W4(VAL, MI) do { float sm = sycl::reduce_over_group(sg, (VAL), sycl::plus<float>()); \
                            if (lane == 0) C[(size_t)(m0 + (MI)) * N + row] = f32_to_bf16(sm * scale2); } while(0)
                        RED_W4(a0, 0);
                        if (mb > 1) RED_W4(a1, 1);
                        if (mb > 2) RED_W4(a2, 2);
                        if (mb > 3) RED_W4(a3, 3);
                        if (mb > 4) RED_W4(a4, 4);
                        if (mb > 5) RED_W4(a5, 5);
                        if (mb > 6) RED_W4(a6, 6);
                        if (mb > 7) RED_W4(a7, 7);
                        #undef RED_W4
                    });
            });
            return 0;
        }
        bf16_t *b_bf16 = get_dequant_scratch(c, (size_t)N * K);
        if (!b_bf16) return -2;
        int rc = atlas_intel_dequant_nvfp4_to_bf16(
            raw, bp_ptr, bs_ptr, reinterpret_cast<uint64_t>(b_bf16), scale2, N, K);
        if (rc != 0) return rc;
        return atlas_intel_gemm_bf16(raw, a_ptr, reinterpret_cast<uint64_t>(b_bf16), c_ptr, M, N, K);
    } catch (...) { return -1; }
}

int atlas_intel_w4a16_gemv_batch(
    void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr, float scale2,
    uint64_t c_ptr, uint32_t M, uint32_t N, uint32_t K
) {
    return atlas_intel_w4a16_gemm(raw, a_ptr, bp_ptr, bs_ptr, scale2, c_ptr, M, N, K);
}

int atlas_intel_w4a16_gemv_dual(
    void *raw, uint64_t a_ptr,
    uint64_t bp1, uint64_t bs1, float s2_1, uint64_t c1,
    uint64_t bp2, uint64_t bs2, float s2_2, uint64_t c2,
    uint32_t M, uint32_t N, uint32_t K
) {
    int rc = atlas_intel_w4a16_gemm(raw, a_ptr, bp1, bs1, s2_1, c1, M, N, K);
    if (rc != 0) return rc;
    return atlas_intel_w4a16_gemm(raw, a_ptr, bp2, bs2, s2_2, c2, M, N, K);
}

int atlas_intel_w4a16_gemv_qkvz(
    void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr, float scale2,
    uint64_t c_ptr, uint32_t N, uint32_t K,
    uint32_t num_groups, uint32_t head_k_dim, uint32_t vheads_per_group, uint32_t head_v_dim
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        bf16_t *tmp = get_dequant_scratch(c, N);
        int rc = atlas_intel_w4a16_gemv(raw, a_ptr, bp_ptr, bs_ptr, reinterpret_cast<uint64_t>(tmp), N, K, scale2);
        if (rc != 0) return rc;
        return atlas_intel_deinterleave_qkvz(raw, reinterpret_cast<uint64_t>(tmp), c_ptr, 1, num_groups, head_k_dim, vheads_per_group, head_v_dim);
    } catch (...) { return -1; }
}

int atlas_intel_w4a16_gemv_qg(
    void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr, float scale2,
    uint64_t c_ptr, uint32_t M, uint32_t N, uint32_t K, uint32_t num_heads, uint32_t head_dim
) {
    int rc = atlas_intel_w4a16_gemm(raw, a_ptr, bp_ptr, bs_ptr, scale2, c_ptr, M, N, K);
    if (rc != 0) return rc;
    return atlas_intel_deinterleave_qg(raw, c_ptr, M, num_heads, head_dim, N);
}

// ── MoE Blend, Sort, Unpermute, Grouped W4A16 GEMM ──

int atlas_intel_moe_weighted_sum_blend(
    void *raw, uint64_t out_ptr, uint64_t exp_out_ptr, uint64_t exp_wts_ptr,
    uint64_t shared_out_ptr, uint64_t input_ptr, uint64_t gate_w_ptr,
    uint32_t hidden, uint32_t top_k, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *eout = reinterpret_cast<const bf16_t *>(exp_out_ptr);
        auto *ewts = reinterpret_cast<const float *>(exp_wts_ptr);
        auto *sout = reinterpret_cast<const bf16_t *>(shared_out_ptr);
        auto *inp = reinterpret_cast<const bf16_t *>(input_ptr);
        auto *gw = reinterpret_cast<const bf16_t *>(gate_w_ptr);
        constexpr uint32_t WG = 256;
        const uint32_t n_wgs = (hidden + WG - 1u) / WG; // 8 WGs for hidden=2048!
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            auto s_ew = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t g = it.get_group(0), lid = it.get_local_id(0);
                    if (lid < top_k && lid < 16u) s_ew[lid] = ewts[lid];
                    float dot = 0.0f;
                    if ((K & 7u) == 0) {
                        const uint32_t K8 = K >> 3;
                        const sycl::uint4 *in8 = reinterpret_cast<const sycl::uint4 *>(inp);
                        const sycl::uint4 *gw8 = reinterpret_cast<const sycl::uint4 *>(gw);
                        for (uint32_t kv = lid; kv < K8; kv += WG) {
                            sycl::uint4 av = in8[kv], bv = gw8[kv];
                            const bf16_t *a = reinterpret_cast<const bf16_t *>(&av);
                            const bf16_t *b = reinterpret_cast<const bf16_t *>(&bv);
                            dot += bf16_to_f32(a[0])*bf16_to_f32(b[0]) + bf16_to_f32(a[1])*bf16_to_f32(b[1])
                                 + bf16_to_f32(a[2])*bf16_to_f32(b[2]) + bf16_to_f32(a[3])*bf16_to_f32(b[3])
                                 + bf16_to_f32(a[4])*bf16_to_f32(b[4]) + bf16_to_f32(a[5])*bf16_to_f32(b[5])
                                 + bf16_to_f32(a[6])*bf16_to_f32(b[6]) + bf16_to_f32(a[7])*bf16_to_f32(b[7]);
                        }
                    } else {
                        for (uint32_t k = lid; k < K; k += WG) dot += bf16_to_f32(inp[k]) * bf16_to_f32(gw[k]);
                    }
                    float gsum = sg16_block_sum(it, dot, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float alpha = fast_sigmoid(gsum);
                    uint32_t j = g * WG + lid;
                    if (j < hidden) {
                        float acc = alpha * bf16_to_f32(sout[j]);
                        for (uint32_t e = 0; e < top_k; ++e) acc += s_ew[e] * bf16_to_f32(eout[(size_t)e * hidden + j]);
                        out[j] = f32_to_bf16(acc);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_moe_batched_blend(
    void *raw, uint64_t out_ptr, uint64_t shared_out_ptr, uint64_t normed_ptr, uint64_t gate_w_ptr,
    uint32_t hidden, uint32_t num_tokens
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *sout = reinterpret_cast<const bf16_t *>(shared_out_ptr);
        auto *normed = reinterpret_cast<const bf16_t *>(normed_ptr);
        auto *gw = reinterpret_cast<const bf16_t *>(gate_w_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(num_tokens * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t t = it.get_group(0), lid = it.get_local_id(0);
                    const bf16_t *nr = normed + (size_t)t * hidden;
                    float dot = 0.0f;
                    for (uint32_t k = lid; k < hidden; k += WG) dot += bf16_to_f32(nr[k]) * bf16_to_f32(gw[k]);
                    float alpha = fast_sigmoid(sg16_block_sum(it, dot, smem.get_multi_ptr<sycl::access::decorated::no>().get()));
                    bf16_t *orow = out + (size_t)t * hidden;
                    const bf16_t *srow = sout + (size_t)t * hidden;
                    for (uint32_t j = lid; j < hidden; j += WG) {
                        orow[j] = f32_to_bf16(bf16_to_f32(orow[j]) + alpha * bf16_to_f32(srow[j]));
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_moe_sort_by_expert(
    void *raw, uint64_t topk_ids_ptr, uint64_t sorted_tok_ptr, uint64_t sorted_exp_ptr,
    uint64_t exp_off_ptr, uint64_t tok_to_perm_ptr,
    uint32_t total_expanded, uint32_t num_experts, uint32_t topk
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *topk_ids = reinterpret_cast<const uint32_t *>(topk_ids_ptr);
        auto *sorted_tok = reinterpret_cast<int32_t *>(sorted_tok_ptr);
        auto *sorted_exp = reinterpret_cast<int32_t *>(sorted_exp_ptr);
        auto *exp_off = reinterpret_cast<int32_t *>(exp_off_ptr);
        auto *tok_to_perm = reinterpret_cast<int32_t *>(tok_to_perm_ptr);
        // Wave 7J: 1-WG parallel SLM histogram + prefix-sum + scatter (~80x faster than single_task).
        if (num_experts <= 512u) {
            constexpr uint32_t WG = 256;
            c->q.submit([&](sycl::handler &h) {
                auto s_cnt = sycl::local_accessor<int32_t, 1>(512, h);
                auto s_cur = sycl::local_accessor<int32_t, 1>(512, h);
                h.parallel_for(
                    sycl::nd_range<1>(WG, WG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t lid = it.get_local_id(0);
                        for (uint32_t e = lid; e < num_experts; e += WG) s_cnt[e] = 0;
                        sycl::group_barrier(it.get_group());
                        for (uint32_t i = lid; i < total_expanded; i += WG) {
                            uint32_t e = topk_ids[i];
                            if (e < num_experts) {
                                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                    sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space> ref(s_cnt[e]);
                                ref.fetch_add(1);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (lid == 0) {
                            int32_t acc = 0;
                            exp_off[0] = 0;
                            for (uint32_t e = 0; e < num_experts; ++e) {
                                s_cur[e] = acc;
                                acc += s_cnt[e];
                                exp_off[e + 1] = acc;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        for (uint32_t i = lid; i < total_expanded; i += WG) {
                            uint32_t e = topk_ids[i];
                            if (e < num_experts) {
                                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                    sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space> ref(s_cur[e]);
                                int32_t pos = ref.fetch_add(1);
                                sorted_tok[pos] = static_cast<int32_t>(i / topk);
                                sorted_exp[pos] = static_cast<int32_t>(e);
                                tok_to_perm[i] = pos;
                            }
                        }
                    });
            });
            return 0;
        }
        c->q.single_task([=]() {
            for (uint32_t e = 0; e <= num_experts; ++e) exp_off[e] = 0;
            for (uint32_t i = 0; i < total_expanded; ++i) {
                uint32_t e = topk_ids[i];
                if (e < num_experts) exp_off[e + 1] += 1;
            }
            for (uint32_t e = 0; e < num_experts; ++e) exp_off[e + 1] += exp_off[e];
            int32_t cur[512];
            for (uint32_t e = 0; e < num_experts; ++e) cur[e] = exp_off[e];
            for (uint32_t i = 0; i < total_expanded; ++i) {
                uint32_t e = topk_ids[i];
                if (e < num_experts) {
                    int32_t pos = cur[e]++;
                    sorted_tok[pos] = static_cast<int32_t>(i / topk);
                    sorted_exp[pos] = static_cast<int32_t>(e);
                    tok_to_perm[i] = pos;
                }
            }
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_moe_unpermute_reduce_indexed(
    void *raw, uint64_t exp_out_ptr, uint64_t out_ptr, uint64_t tok_to_perm_ptr,
    uint64_t topk_wts_ptr, uint32_t hidden, uint32_t num_tokens, uint32_t topk
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *eout = reinterpret_cast<const bf16_t *>(exp_out_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *t2p = reinterpret_cast<const int32_t *>(tok_to_perm_ptr);
        auto *wts = reinterpret_cast<const float *>(topk_wts_ptr);
        c->q.parallel_for(sycl::range<1>((size_t)num_tokens * hidden), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t t = static_cast<uint32_t>(lin / hidden);
            uint32_t d = static_cast<uint32_t>(lin % hidden);
            float acc = 0.0f;
            for (uint32_t k = 0; k < topk; ++k) {
                int32_t p = t2p[t * topk + k];
                acc += wts[t * topk + k] * bf16_to_f32(eout[(size_t)p * hidden + d]);
            }
            out[lin] = f32_to_bf16(acc);
        });
        return 0;
    } catch (...) { return -1; }
}

// Grouped W4A16 GEMM for prefill MoE: C[p, n] = A[src_row(p), :] * W[expert(p)][n, :]^T
// If sorted_tok_ptr != 0, input row is A[sorted_tok[p]], else A[p] (for down_proj after SiLU-mul).
int atlas_intel_moe_w4a16_grouped_gemm_ptrtable(
    void *raw, uint64_t a_ptr, uint64_t bp_ptrs_ptr, uint64_t bs_ptrs_ptr, uint64_t s2_vals_ptr,
    uint64_t c_ptr, uint64_t exp_off_ptr, uint64_t sorted_tok_ptr,
    uint32_t num_experts, uint32_t N, uint32_t K, uint32_t total_expanded
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *bp_ptrs = reinterpret_cast<const uint64_t *>(bp_ptrs_ptr);
        auto *bs_ptrs = reinterpret_cast<const uint64_t *>(bs_ptrs_ptr);
        auto *s2_vals = reinterpret_cast<const float *>(s2_vals_ptr);
        auto *C = reinterpret_cast<bf16_t *>(c_ptr);
        auto *exp_off = reinterpret_cast<const int32_t *>(exp_off_ptr);
        auto *sorted_tok = reinterpret_cast<const int32_t *>(sorted_tok_ptr);

        // Wave 7J-3: Zero-SLM-s_A, zero-spill T=4 half-group (w0..w7) NVFP4 grouped GEMM!
        // Only 4 token pointers + 4 accumulators + 8 live weights -> fits Xe2 GRF at full occupancy,
        // 1 barrier total (LUT init), 4x weight reuse, coalesced uint2 weight loads + uint4 A loads!
        constexpr uint32_t ROWS_PER_WG = 16;
        constexpr uint32_t SG = 16;
        constexpr uint32_t WG = ROWS_PER_WG * SG;
        uint32_t n_tiles = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
        (void)total_expanded;
        c->q.submit([&](sycl::handler &h) {
            auto s_lut = sycl::local_accessor<float, 1>(16, h);
            auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
            h.parallel_for(sycl::nd_range<2>({num_experts, n_tiles * WG}, {1, WG}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t lid = it.get_local_id(1);
                    if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                    if (lid < 256) s_fp8[lid] = e4m3_to_f32(static_cast<uint8_t>(lid));
                    sycl::group_barrier(it.get_group());
                    uint32_t e = it.get_group(0);
                    int32_t start = exp_off[e], end = exp_off[e + 1];
                    if (start >= end) return;
                    auto sg = it.get_sub_group();
                    uint32_t sg_id = sg.get_group_linear_id();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t row = it.get_group(1) * ROWS_PER_WG + sg_id;
                    if (row >= N) return;
                    const sycl::uint2 *bp_u2 = reinterpret_cast<const sycl::uint2 *>(
                        reinterpret_cast<const uint8_t *>(bp_ptrs[e]) + (size_t)row * (K / 2));
                    const uint8_t *bs = reinterpret_cast<const uint8_t *>(bs_ptrs[e]) + (size_t)row * (K / 16);
                    const float s2 = s2_vals[e];
                    const uint32_t ng = K / 16;

                    auto dot8 = [](const bf16_t *arow, uint32_t off,
                                   float w0, float w1, float w2, float w3,
                                   float w4, float w5, float w6, float w7) -> float {
                        sycl::uint4 v = *reinterpret_cast<const sycl::uint4 *>(arow + off);
                        const bf16_t *b = reinterpret_cast<const bf16_t *>(&v);
                        return w0 * bf16_to_f32(b[0]) + w1 * bf16_to_f32(b[1])
                             + w2 * bf16_to_f32(b[2]) + w3 * bf16_to_f32(b[3])
                             + w4 * bf16_to_f32(b[4]) + w5 * bf16_to_f32(b[5])
                             + w6 * bf16_to_f32(b[6]) + w7 * bf16_to_f32(b[7]);
                    };

                    int32_t p = start;
                    for (; p + 4 <= end; p += 4) {
                        const bf16_t *a0 = A + (size_t)(sorted_tok ? sorted_tok[p + 0] : (p + 0)) * K;
                        const bf16_t *a1 = A + (size_t)(sorted_tok ? sorted_tok[p + 1] : (p + 1)) * K;
                        const bf16_t *a2 = A + (size_t)(sorted_tok ? sorted_tok[p + 2] : (p + 2)) * K;
                        const bf16_t *a3 = A + (size_t)(sorted_tok ? sorted_tok[p + 3] : (p + 3)) * K;
                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                        for (uint32_t g = lane; g < ng; g += SG) {
                            float sc = s_fp8[bs[g]] * s2;
                            sycl::uint2 pk = bp_u2[g];
                            uint32_t x = pk.x();
                            float w0 = s_lut[x & 0xFu] * sc,         w1 = s_lut[(x >> 4) & 0xFu] * sc;
                            float w2 = s_lut[(x >> 8) & 0xFu] * sc,  w3 = s_lut[(x >> 12) & 0xFu] * sc;
                            float w4 = s_lut[(x >> 16) & 0xFu] * sc, w5 = s_lut[(x >> 20) & 0xFu] * sc;
                            float w6 = s_lut[(x >> 24) & 0xFu] * sc, w7 = s_lut[(x >> 28) & 0xFu] * sc;
                            uint32_t k0 = g * 16u;
                            c0 += dot8(a0, k0, w0,w1,w2,w3,w4,w5,w6,w7);
                            c1 += dot8(a1, k0, w0,w1,w2,w3,w4,w5,w6,w7);
                            c2 += dot8(a2, k0, w0,w1,w2,w3,w4,w5,w6,w7);
                            c3 += dot8(a3, k0, w0,w1,w2,w3,w4,w5,w6,w7);
                            uint32_t y = pk.y();
                            w0 = s_lut[y & 0xFu] * sc;         w1 = s_lut[(y >> 4) & 0xFu] * sc;
                            w2 = s_lut[(y >> 8) & 0xFu] * sc;  w3 = s_lut[(y >> 12) & 0xFu] * sc;
                            w4 = s_lut[(y >> 16) & 0xFu] * sc; w5 = s_lut[(y >> 20) & 0xFu] * sc;
                            w6 = s_lut[(y >> 24) & 0xFu] * sc; w7 = s_lut[(y >> 28) & 0xFu] * sc;
                            uint32_t k1 = k0 + 8u;
                            c0 += dot8(a0, k1, w0,w1,w2,w3,w4,w5,w6,w7);
                            c1 += dot8(a1, k1, w0,w1,w2,w3,w4,w5,w6,w7);
                            c2 += dot8(a2, k1, w0,w1,w2,w3,w4,w5,w6,w7);
                            c3 += dot8(a3, k1, w0,w1,w2,w3,w4,w5,w6,w7);
                        }
                        float r0 = sycl::reduce_over_group(sg, c0, sycl::plus<float>());
                        float r1 = sycl::reduce_over_group(sg, c1, sycl::plus<float>());
                        float r2 = sycl::reduce_over_group(sg, c2, sycl::plus<float>());
                        float r3 = sycl::reduce_over_group(sg, c3, sycl::plus<float>());
                        if (lane == 0) {
                            C[(size_t)(p + 0) * N + row] = f32_to_bf16(r0);
                            C[(size_t)(p + 1) * N + row] = f32_to_bf16(r1);
                            C[(size_t)(p + 2) * N + row] = f32_to_bf16(r2);
                            C[(size_t)(p + 3) * N + row] = f32_to_bf16(r3);
                        }
                    }
                    for (; p < end; ++p) {
                        const bf16_t *a0 = A + (size_t)(sorted_tok ? sorted_tok[p] : p) * K;
                        float c0 = 0.0f;
                        for (uint32_t g = lane; g < ng; g += SG) {
                            float sc = s_fp8[bs[g]] * s2;
                            sycl::uint2 pk = bp_u2[g];
                            uint32_t x = pk.x();
                            float w0 = s_lut[x & 0xFu] * sc,         w1 = s_lut[(x >> 4) & 0xFu] * sc;
                            float w2 = s_lut[(x >> 8) & 0xFu] * sc,  w3 = s_lut[(x >> 12) & 0xFu] * sc;
                            float w4 = s_lut[(x >> 16) & 0xFu] * sc, w5 = s_lut[(x >> 20) & 0xFu] * sc;
                            float w6 = s_lut[(x >> 24) & 0xFu] * sc, w7 = s_lut[(x >> 28) & 0xFu] * sc;
                            uint32_t k0 = g * 16u;
                            c0 += dot8(a0, k0, w0,w1,w2,w3,w4,w5,w6,w7);
                            uint32_t y = pk.y();
                            w0 = s_lut[y & 0xFu] * sc;         w1 = s_lut[(y >> 4) & 0xFu] * sc;
                            w2 = s_lut[(y >> 8) & 0xFu] * sc;  w3 = s_lut[(y >> 12) & 0xFu] * sc;
                            w4 = s_lut[(y >> 16) & 0xFu] * sc; w5 = s_lut[(y >> 20) & 0xFu] * sc;
                            w6 = s_lut[(y >> 24) & 0xFu] * sc; w7 = s_lut[(y >> 28) & 0xFu] * sc;
                            c0 += dot8(a0, k0 + 8u, w0,w1,w2,w3,w4,w5,w6,w7);
                        }
                        float r0 = sycl::reduce_over_group(sg, c0, sycl::plus<float>());
                        if (lane == 0) C[(size_t)p * N + row] = f32_to_bf16(r0);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// ── GDN Prefill Recurrence ──

int atlas_intel_gdn_prefill(
    void *raw, uint64_t h_ptr, uint64_t q_ptr, uint64_t k_ptr, uint64_t v_ptr,
    uint64_t gate_ptr, uint64_t beta_ptr, uint64_t out_ptr,
    uint32_t batch_size, uint32_t seq_len, uint32_t num_k_heads, uint32_t num_v_heads,
    uint32_t k_dim, uint32_t v_dim, uint32_t qk_stride, uint32_t v_stride, uint32_t gb_stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *h_state = reinterpret_cast<float *>(h_ptr);
        auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
        auto *K = reinterpret_cast<const bf16_t *>(k_ptr);
        auto *V = reinterpret_cast<const bf16_t *>(v_ptr);
        auto *G = reinterpret_cast<const float *>(gate_ptr);
        auto *B = reinterpret_cast<const float *>(beta_ptr);
        auto *O = reinterpret_cast<bf16_t *>(out_ptr);
        uint32_t v_per_k = num_v_heads / num_k_heads;
        // Wave 7J-3: High-occupancy TILE_V=16 (256 WGs = 8 WGs/Xe-core, 8 KB SLM, 1-SG WG=16)
        // + ZERO Loop-1 SLM writes (pred *= g after 128-sum) + double-buffered s_q/s_k (1 SG barrier/tok!).
        if (k_dim == 128u && (v_dim & 15u) == 0u) {
            constexpr uint32_t TILE_V = 16u;
            const uint32_t v_tiles = v_dim / TILE_V;
            const uint32_t total_wgs = batch_size * num_v_heads * v_tiles;
            const float inv_sqrt_k = 1.0f / std::sqrt(128.0f);
            c->q.submit([&](sycl::handler &h) {
                auto s_H = sycl::local_accessor<float, 1>(128 * TILE_V, h); // 8 KB SLM
                auto s_q = sycl::local_accessor<float, 1>(256, h); // double-buffered [2][128]
                auto s_k = sycl::local_accessor<float, 1>(256, h); // double-buffered [2][128]
                h.parallel_for(
                    sycl::nd_range<1>((size_t)total_wgs * TILE_V, TILE_V),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto sg = it.get_sub_group();
                        uint32_t blk = it.get_group(0);
                        uint32_t lane = sg.get_local_linear_id();
                        uint32_t vt = blk % v_tiles;
                        uint32_t rem = blk / v_tiles;
                        uint32_t vh = rem % num_v_heads;
                        uint32_t b = rem / num_v_heads;
                        uint32_t kh = vh / v_per_k;
                        uint32_t j = vt * TILE_V + lane;
                        float *h_head = h_state + ((size_t)b * num_v_heads + vh) * 128u * v_dim;

                        for (uint32_t i = 0; i < 128u; ++i) {
                            s_H[i * TILE_V + lane] = h_head[i * v_dim + j];
                        }
                        for (uint32_t t = 0; t < seq_len; ++t) {
                            uint32_t buf = (t & 1u) * 128u;
                            size_t qk_base = (size_t)t * qk_stride + kh * 128u;
                            sycl::uint4 qv = reinterpret_cast<const sycl::uint4 *>(Q + qk_base)[lane];
                            sycl::uint4 kv = reinterpret_cast<const sycl::uint4 *>(K + qk_base)[lane];
                            const bf16_t *qb = reinterpret_cast<const bf16_t *>(&qv);
                            const bf16_t *kb = reinterpret_cast<const bf16_t *>(&kv);
                            uint32_t d0 = buf + lane * 8u;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                s_q[d0 + u] = bf16_to_f32(qb[u]);
                                s_k[d0 + u] = bf16_to_f32(kb[u]);
                            }
                            sycl::group_barrier(sg);

                            float g = G[(size_t)t * gb_stride + vh];
                            float beta = B[(size_t)t * gb_stride + vh];
                            float pred = 0.0f;
                            #pragma unroll 8
                            for (uint32_t i = 0; i < 128u; ++i) {
                                pred += s_H[i * TILE_V + lane] * s_k[buf + i];
                            }
                            pred *= g;
                            float vj = bf16_to_f32(V[(size_t)t * v_stride + vh * v_dim + j]);
                            float delta = beta * (vj - pred);
                            float out_j = 0.0f;
                            #pragma unroll 8
                            for (uint32_t i = 0; i < 128u; ++i) {
                                float hij = s_H[i * TILE_V + lane] * g + s_k[buf + i] * delta;
                                s_H[i * TILE_V + lane] = hij;
                                out_j += hij * s_q[buf + i];
                            }
                            O[((size_t)b * seq_len + t) * num_v_heads * v_dim + vh * v_dim + j] =
                                f32_to_bf16(out_j * inv_sqrt_k);
                        }
                        for (uint32_t i = 0; i < 128u; ++i) {
                            h_head[i * v_dim + j] = s_H[i * TILE_V + lane];
                        }
                    });
            });
            return 0;
        }
        uint32_t wg = v_dim;
        c->q.submit([&](sycl::handler &h) {
            auto s_q = sycl::local_accessor<float, 1>(k_dim, h);
            auto s_k = sycl::local_accessor<float, 1>(k_dim, h);
            h.parallel_for(sycl::nd_range<1>((size_t)batch_size * num_v_heads * wg, wg),
                [=](sycl::nd_item<1> it) {
                    uint32_t blk = it.get_group(0), j = it.get_local_id(0);
                    uint32_t b = blk / num_v_heads, vh = blk % num_v_heads;
                    uint32_t kh = vh / v_per_k;
                    float *h_head = h_state + ((size_t)b * num_v_heads + vh) * k_dim * v_dim;
                    float h_col[128];
                    for (uint32_t i = 0; i < k_dim; ++i) h_col[i] = h_head[i * v_dim + j];
                    for (uint32_t t = 0; t < seq_len; ++t) {
                        if (j < k_dim) {
                            size_t qk_off = (size_t)t * qk_stride + kh * k_dim + j;
                            s_q[j] = bf16_to_f32(Q[qk_off]);
                            s_k[j] = bf16_to_f32(K[qk_off]);
                        }
                        sycl::group_barrier(it.get_group());
                        float g = G[(size_t)t * gb_stride + vh];
                        float beta = B[(size_t)t * gb_stride + vh];
                        float pred = 0.0f;
                        for (uint32_t i = 0; i < k_dim; ++i) {
                            h_col[i] *= g;
                            pred += h_col[i] * s_k[i];
                        }
                        float vj = bf16_to_f32(V[(size_t)t * v_stride + vh * v_dim + j]);
                        float delta = beta * (vj - pred);
                        float out_j = 0.0f;
                        for (uint32_t i = 0; i < k_dim; ++i) {
                            h_col[i] += s_k[i] * delta;
                            out_j += h_col[i] * s_q[i];
                        }
                        O[((size_t)b * seq_len + t) * num_v_heads * v_dim + vh * v_dim + j] = f32_to_bf16(out_j * sycl::rsqrt(static_cast<float>(k_dim)));
                        sycl::group_barrier(it.get_group());
                    }
                    for (uint32_t i = 0; i < k_dim; ++i) h_head[i * v_dim + j] = h_col[i];
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// ── Standard RoPE (Neox half-split) & Prefill Attention (Contiguous + Paged) ──

int atlas_intel_rope_forward(
    void *raw, uint64_t q_ptr, uint64_t k_ptr, uint64_t pos_ptr,
    uint32_t seq_len, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t rotary_dim, float theta
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<bf16_t *>(q_ptr);
        auto *K = reinterpret_cast<bf16_t *>(k_ptr);
        auto *pos = reinterpret_cast<const uint32_t *>(pos_ptr);
        uint32_t half = rotary_dim / 2;
        uint32_t total_heads = num_q_heads + num_kv_heads;
        c->q.parallel_for(sycl::range<1>((size_t)seq_len * total_heads * half), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t p = static_cast<uint32_t>(lin % half);
            size_t rem = lin / half;
            uint32_t h = static_cast<uint32_t>(rem % total_heads);
            uint32_t t = static_cast<uint32_t>(rem / total_heads);
            float freq = 1.0f / sycl::pow(theta, (2.0f * float(p)) / float(rotary_dim));
            float ang = float(pos[t]) * freq;
            float cv = sycl::cos(ang), sv = sycl::sin(ang);
            bf16_t *vec = (h < num_q_heads)
                ? (Q + ((size_t)t * num_q_heads + h) * head_dim)
                : (K + ((size_t)t * num_kv_heads + (h - num_q_heads)) * head_dim);
            float x0 = bf16_to_f32(vec[p]), x1 = bf16_to_f32(vec[p + half]);
            vec[p]        = f32_to_bf16(x0 * cv - x1 * sv);
            vec[p + half] = f32_to_bf16(x1 * cv + x0 * sv);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_inferspark_prefill(
    void *raw, uint64_t q_ptr, uint64_t k_ptr, uint64_t v_ptr, uint64_t o_ptr,
    uint32_t batch, uint32_t seq_len, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, float inv_sqrt_d, uint32_t causal, uint32_t sliding_window
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
        auto *K = reinterpret_cast<const bf16_t *>(k_ptr);
        auto *V = reinterpret_cast<const bf16_t *>(v_ptr);
        auto *O = reinterpret_cast<bf16_t *>(o_ptr);
        uint32_t gqa = num_q_heads / num_kv_heads;
        constexpr uint32_t SG = 16;
        uint32_t total_rows = batch * num_q_heads * seq_len;
        // Wave 7J: Zero-spill coalesced uint4 specialization for head_dim==256 (Qwen4) and head_dim==128.
        if (head_dim == 256u) {
            c->q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>((size_t)total_rows * SG, SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t row = it.get_group(0);
                        auto sg = it.get_sub_group();
                        uint32_t lane = sg.get_local_linear_id();
                        uint32_t q_pos = row % seq_len;
                        uint32_t tmp = row / seq_len;
                        uint32_t qh = tmp % num_q_heads;
                        uint32_t b = tmp / num_q_heads;
                        uint32_t kvh = qh / gqa;
                        const sycl::uint4 *q4 = reinterpret_cast<const sycl::uint4 *>(
                            Q + (((size_t)b * seq_len + q_pos) * num_q_heads + qh) * 256u);
                        sycl::uint4 qa = q4[lane * 2u], qb = q4[lane * 2u + 1u];
                        const bf16_t *qba = reinterpret_cast<const bf16_t *>(&qa);
                        const bf16_t *qbb = reinterpret_cast<const bf16_t *>(&qb);
                        float q0=bf16_to_f32(qba[0]), q1=bf16_to_f32(qba[1]), q2=bf16_to_f32(qba[2]), q3=bf16_to_f32(qba[3]);
                        float q4f=bf16_to_f32(qba[4]), q5=bf16_to_f32(qba[5]), q6=bf16_to_f32(qba[6]), q7=bf16_to_f32(qba[7]);
                        float q8=bf16_to_f32(qbb[0]), q9=bf16_to_f32(qbb[1]), q10=bf16_to_f32(qbb[2]), q11=bf16_to_f32(qbb[3]);
                        float q12=bf16_to_f32(qbb[4]), q13=bf16_to_f32(qbb[5]), q14=bf16_to_f32(qbb[6]), q15=bf16_to_f32(qbb[7]);
                        float o0=0,o1=0,o2=0,o3=0,o4=0,o5=0,o6=0,o7=0,o8=0,o9=0,o10=0,o11=0,o12=0,o13=0,o14=0,o15=0;
                        uint32_t k_end = causal ? (q_pos + 1u) : seq_len;
                        uint32_t k_start = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1u) : 0u;
                        float m_max = -1e30f, l_sum = 0.0f;
                        for (uint32_t kp = k_start; kp < k_end; ++kp) {
                            size_t kv_off = (((size_t)b * seq_len + kp) * num_kv_heads + kvh) * 256u;
                            const sycl::uint4 *k4 = reinterpret_cast<const sycl::uint4 *>(K + kv_off);
                            const sycl::uint4 *v4 = reinterpret_cast<const sycl::uint4 *>(V + kv_off);
                            sycl::uint4 ka = k4[lane * 2u], kb = k4[lane * 2u + 1u];
                            const bf16_t *kba = reinterpret_cast<const bf16_t *>(&ka);
                            const bf16_t *kbb = reinterpret_cast<const bf16_t *>(&kb);
                            float dot = q0*bf16_to_f32(kba[0]) + q1*bf16_to_f32(kba[1])
                                      + q2*bf16_to_f32(kba[2]) + q3*bf16_to_f32(kba[3])
                                      + q4f*bf16_to_f32(kba[4]) + q5*bf16_to_f32(kba[5])
                                      + q6*bf16_to_f32(kba[6]) + q7*bf16_to_f32(kba[7])
                                      + q8*bf16_to_f32(kbb[0]) + q9*bf16_to_f32(kbb[1])
                                      + q10*bf16_to_f32(kbb[2]) + q11*bf16_to_f32(kbb[3])
                                      + q12*bf16_to_f32(kbb[4]) + q13*bf16_to_f32(kbb[5])
                                      + q14*bf16_to_f32(kbb[6]) + q15*bf16_to_f32(kbb[7]);
                            float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * inv_sqrt_d;
                            float new_m = sycl::fmax(m_max, sc);
                            float eo = sycl::exp(m_max - new_m);
                            float ec = sycl::exp(sc - new_m);
                            l_sum = l_sum * eo + ec;
                            sycl::uint4 va = v4[lane * 2u], vb = v4[lane * 2u + 1u];
                            const bf16_t *vba = reinterpret_cast<const bf16_t *>(&va);
                            const bf16_t *vbb = reinterpret_cast<const bf16_t *>(&vb);
                            o0=o0*eo+ec*bf16_to_f32(vba[0]); o1=o1*eo+ec*bf16_to_f32(vba[1]);
                            o2=o2*eo+ec*bf16_to_f32(vba[2]); o3=o3*eo+ec*bf16_to_f32(vba[3]);
                            o4=o4*eo+ec*bf16_to_f32(vba[4]); o5=o5*eo+ec*bf16_to_f32(vba[5]);
                            o6=o6*eo+ec*bf16_to_f32(vba[6]); o7=o7*eo+ec*bf16_to_f32(vba[7]);
                            o8=o8*eo+ec*bf16_to_f32(vbb[0]); o9=o9*eo+ec*bf16_to_f32(vbb[1]);
                            o10=o10*eo+ec*bf16_to_f32(vbb[2]); o11=o11*eo+ec*bf16_to_f32(vbb[3]);
                            o12=o12*eo+ec*bf16_to_f32(vbb[4]); o13=o13*eo+ec*bf16_to_f32(vbb[5]);
                            o14=o14*eo+ec*bf16_to_f32(vbb[6]); o15=o15*eo+ec*bf16_to_f32(vbb[7]);
                            m_max = new_m;
                        }
                        bf16_t *ovec = O + (((size_t)b * seq_len + q_pos) * num_q_heads + qh) * 256u + lane * 16u;
                        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                        ovec[0]=f32_to_bf16(o0*inv_l); ovec[1]=f32_to_bf16(o1*inv_l);
                        ovec[2]=f32_to_bf16(o2*inv_l); ovec[3]=f32_to_bf16(o3*inv_l);
                        ovec[4]=f32_to_bf16(o4*inv_l); ovec[5]=f32_to_bf16(o5*inv_l);
                        ovec[6]=f32_to_bf16(o6*inv_l); ovec[7]=f32_to_bf16(o7*inv_l);
                        ovec[8]=f32_to_bf16(o8*inv_l); ovec[9]=f32_to_bf16(o9*inv_l);
                        ovec[10]=f32_to_bf16(o10*inv_l); ovec[11]=f32_to_bf16(o11*inv_l);
                        ovec[12]=f32_to_bf16(o12*inv_l); ovec[13]=f32_to_bf16(o13*inv_l);
                        ovec[14]=f32_to_bf16(o14*inv_l); ovec[15]=f32_to_bf16(o15*inv_l);
                    });
            });
            return 0;
        }
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>((size_t)total_rows * SG, SG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t row = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t q_pos = row % seq_len;
                    uint32_t tmp = row / seq_len;
                    uint32_t qh = tmp % num_q_heads;
                    uint32_t b = tmp / num_q_heads;
                    uint32_t kvh = qh / gqa;
                    const bf16_t *qvec = Q + (((size_t)b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                    float q_reg[16], o_reg[16];
                    uint32_t d_per_lane = head_dim / SG;
                    for (uint32_t i = 0; i < d_per_lane; ++i) {
                        q_reg[i] = bf16_to_f32(qvec[i * SG + lane]);
                        o_reg[i] = 0.0f;
                    }
                    uint32_t k_end = causal ? (q_pos + 1) : seq_len;
                    uint32_t k_start = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
                    float m_max = -1e30f, l_sum = 0.0f;
                    for (uint32_t kp = k_start; kp < k_end; ++kp) {
                        const bf16_t *kvec = K + (((size_t)b * seq_len + kp) * num_kv_heads + kvh) * head_dim;
                        const bf16_t *vvec = V + (((size_t)b * seq_len + kp) * num_kv_heads + kvh) * head_dim;
                        float dot = 0.0f;
                        for (uint32_t i = 0; i < d_per_lane; ++i) dot += q_reg[i] * bf16_to_f32(kvec[i * SG + lane]);
                        float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * inv_sqrt_d;
                        float new_m = sycl::fmax(m_max, sc);
                        float exp_old = sycl::exp(m_max - new_m);
                        float exp_cur = sycl::exp(sc - new_m);
                        l_sum = l_sum * exp_old + exp_cur;
                        for (uint32_t i = 0; i < d_per_lane; ++i) {
                            o_reg[i] = o_reg[i] * exp_old + exp_cur * bf16_to_f32(vvec[i * SG + lane]);
                        }
                        m_max = new_m;
                    }
                    bf16_t *ovec = O + (((size_t)b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (uint32_t i = 0; i < d_per_lane; ++i) ovec[i * SG + lane] = f32_to_bf16(o_reg[i] * inv_l);
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_inferspark_prefill_paged(
    void *raw, uint64_t q_ptr, uint64_t kc_ptr, uint64_t vc_ptr, uint64_t o_ptr, uint64_t bt_ptr,
    uint32_t q_len, uint32_t kv_len_in, uint32_t q_offset_in, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t block_size, uint32_t sliding_window, uint32_t causal, float inv_sqrt_d,
    uint64_t kv_len_ptr, uint64_t q_offset_ptr, uint64_t sinks_ptr
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
        auto *KC = reinterpret_cast<const bf16_t *>(kc_ptr);
        auto *VC = reinterpret_cast<const bf16_t *>(vc_ptr);
        auto *O = reinterpret_cast<bf16_t *>(o_ptr);
        auto *BT = reinterpret_cast<const int32_t *>(bt_ptr);
        auto *KVL_PTR = reinterpret_cast<const uint32_t *>(kv_len_ptr);
        auto *QOF_PTR = reinterpret_cast<const uint32_t *>(q_offset_ptr);
        auto *SINKS = reinterpret_cast<const bf16_t *>(sinks_ptr);
        uint32_t gqa = num_q_heads / num_kv_heads;
        constexpr uint32_t SG = 16;
        uint32_t total_rows = num_q_heads * q_len;
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>((size_t)total_rows * SG, SG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t row = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t qi = row % q_len;
                    uint32_t qh = row / q_len;
                    uint32_t kvh = qh / gqa;
                    uint32_t kv_len = KVL_PTR ? *KVL_PTR : kv_len_in;
                    uint32_t q_offset = QOF_PTR ? *QOF_PTR : q_offset_in;
                    uint32_t abs_q = q_offset + qi;
                    const bf16_t *qvec = Q + ((size_t)qi * num_q_heads + qh) * head_dim;
                    // Fast uint4 coalesced path for head_dim == 128 or 256 (8 or 16 contiguous BF16s per lane)
                    uint32_t chunks = head_dim >> 7; // 1 for h128, 2 for h256
                    float q_reg[16], o_reg[16];
                    const sycl::uint4 *qv4 = reinterpret_cast<const sycl::uint4 *>(qvec);
                    for (uint32_t ch = 0; ch < chunks; ++ch) {
                        sycl::uint4 qv = qv4[ch * SG + lane];
                        const bf16_t *qb = reinterpret_cast<const bf16_t *>(&qv);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            q_reg[ch * 8 + j] = bf16_to_f32(qb[j]);
                            o_reg[ch * 8 + j] = 0.0f;
                        }
                    }
                    uint32_t k_end = (causal && (abs_q + 1 < kv_len)) ? (abs_q + 1) : kv_len;
                    uint32_t k_start = (sliding_window > 0 && abs_q + 1 > sliding_window) ? (abs_q + 1 - sliding_window) : 0;
                    if (k_start > k_end) k_start = k_end;
                    float m_max = -1e30f, l_sum = 0.0f;
                    for (uint32_t kp = k_start; kp < k_end; ++kp) {
                        uint32_t blk = static_cast<uint32_t>(BT[kp / block_size]);
                        uint32_t off = kp % block_size;
                        size_t kv_off = (((size_t)blk * block_size + off) * num_kv_heads + kvh) * head_dim;
                        const sycl::uint4 *kv4 = reinterpret_cast<const sycl::uint4 *>(KC + kv_off);
                        const sycl::uint4 *vv4 = reinterpret_cast<const sycl::uint4 *>(VC + kv_off);
                        float dot = 0.0f;
                        for (uint32_t ch = 0; ch < chunks; ++ch) {
                            sycl::uint4 kv = kv4[ch * SG + lane];
                            const bf16_t *kb = reinterpret_cast<const bf16_t *>(&kv);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) dot += q_reg[ch * 8 + j] * bf16_to_f32(kb[j]);
                        }
                        float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * inv_sqrt_d;
                        float new_m = sycl::fmax(m_max, sc);
                        float exp_old = sycl::exp(m_max - new_m);
                        float exp_cur = sycl::exp(sc - new_m);
                        l_sum = l_sum * exp_old + exp_cur;
                        for (uint32_t ch = 0; ch < chunks; ++ch) {
                            sycl::uint4 vv = vv4[ch * SG + lane];
                            const bf16_t *vb = reinterpret_cast<const bf16_t *>(&vv);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                o_reg[ch * 8 + j] = o_reg[ch * 8 + j] * exp_old + exp_cur * bf16_to_f32(vb[j]);
                            }
                        }
                        m_max = new_m;
                    }
                    if (SINKS) {
                        float sv = bf16_to_f32(SINKS[qh]);
                        float new_m = sycl::fmax(m_max, sv);
                        float exp_old = sycl::exp(m_max - new_m);
                        l_sum = l_sum * exp_old + sycl::exp(sv - new_m);
                        for (uint32_t i = 0; i < chunks * 8; ++i) o_reg[i] *= exp_old;
                    }
                    sycl::uint4 *ov4 = reinterpret_cast<sycl::uint4 *>(O + ((size_t)qi * num_q_heads + qh) * head_dim);
                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (uint32_t ch = 0; ch < chunks; ++ch) {
                        bf16_t ob[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) ob[j] = f32_to_bf16(o_reg[ch * 8 + j] * inv_l);
                        ov4[ch * SG + lane] = *reinterpret_cast<const sycl::uint4 *>(ob);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// ── QSA Select / Gather / Rows / Prefill / Sparse Decode ──

static inline void qsa_topk_select_row(
    const float *scores, int32_t *sel, int32_t complete, int32_t block_topk,
    int32_t ratio, int32_t tail_start, int32_t visible
) {
    int32_t n_pick = (complete < block_topk) ? complete : block_topk;
    // Simple deterministic top-k block selection (ascending block index tie-break, emitted in ascending token order)
    int32_t picked[512];
    for (int32_t k = 0; k < n_pick; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (int32_t b = 0; b < complete; ++b) {
            bool used = false;
            for (int32_t j = 0; j < k; ++j) if (picked[j] == b) { used = true; break; }
            if (used) continue;
            float v = scores[b];
            if (v > best_v || (v == best_v && (best_i < 0 || b < best_i))) { best_v = v; best_i = b; }
        }
        picked[k] = best_i;
    }
    // Insertion sort picked blocks ascending
    for (int32_t i = 1; i < n_pick; ++i) {
        int32_t key = picked[i], j = i - 1;
        while (j >= 0 && picked[j] > key) { picked[j + 1] = picked[j]; --j; }
        picked[j + 1] = key;
    }
    int32_t out_idx = 0;
    for (int32_t i = 0; i < n_pick; ++i) {
        int32_t base = picked[i] * ratio;
        for (int32_t r = 0; r < ratio; ++r) sel[out_idx++] = base + r;
    }
    for (int32_t t = tail_start; t < visible; ++t) sel[out_idx++] = t;
}

int atlas_intel_qsa_select_topk_radix(
    void *raw, uint64_t scores_ptr, uint64_t sel_ptr,
    int32_t complete, int32_t block_topk, int32_t ratio, int32_t tail_start, int32_t visible
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *scores = reinterpret_cast<const float *>(scores_ptr);
        auto *sel = reinterpret_cast<int32_t *>(sel_ptr);
        c->q.single_task([=]() {
            qsa_topk_select_row(scores, sel, complete, block_topk, ratio, tail_start, visible);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_gather(
    void *raw, uint64_t kc_ptr, uint64_t vc_ptr, uint64_t bt_ptr, uint64_t sel_ptr,
    uint64_t ko_ptr, uint64_t vo_ptr, uint32_t n_sel, uint32_t block_size, uint32_t nkv, uint32_t hd
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *KC = reinterpret_cast<const bf16_t *>(kc_ptr);
        auto *VC = reinterpret_cast<const bf16_t *>(vc_ptr);
        auto *BT = reinterpret_cast<const int32_t *>(bt_ptr);
        auto *sel = reinterpret_cast<const int32_t *>(sel_ptr);
        auto *KO = reinterpret_cast<bf16_t *>(ko_ptr);
        auto *VO = reinterpret_cast<bf16_t *>(vo_ptr);
        uint32_t row_elems = nkv * hd;
        c->q.parallel_for(sycl::range<1>((size_t)n_sel * row_elems), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t i = static_cast<uint32_t>(lin / row_elems);
            uint32_t elem = static_cast<uint32_t>(lin % row_elems);
            int32_t tok = sel[i];
            uint32_t blk = static_cast<uint32_t>(BT[tok / (int32_t)block_size]);
            uint32_t off = static_cast<uint32_t>(tok % (int32_t)block_size);
            size_t src = ((size_t)blk * block_size + off) * row_elems + elem;
            KO[lin] = KC[src];
            VO[lin] = VC[src];
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_qprep_rows(
    void *raw, uint64_t qk_ptr, uint64_t qn_ptr, uint64_t qout_ptr,
    uint32_t rows, uint32_t first_pos, uint32_t qkw, uint32_t n_heads,
    uint32_t hd, uint32_t rot, float theta, float eps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *qk = reinterpret_cast<const bf16_t *>(qk_ptr);
        auto *qn = reinterpret_cast<const bf16_t *>(qn_ptr);
        auto *qo = reinterpret_cast<float *>(qout_ptr);
        uint32_t total = rows * n_heads;
        constexpr uint32_t WG = 128;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            auto sbuf = sycl::local_accessor<float, 1>(hd, h);
            h.parallel_for(sycl::nd_range<1>((size_t)total * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0), lid = it.get_local_id(0);
                    uint32_t r = blk / n_heads, hh = blk % n_heads;
                    const bf16_t *src = qk + (size_t)r * qkw + hh * hd;
                    float ss = 0.0f;
                    for (uint32_t d = lid; d < hd; d += WG) {
                        float v = bf16_to_f32(src[d]);
                        sbuf[d] = v;
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(hd) + eps);
                    for (uint32_t d = lid; d < hd; d += WG) sbuf[d] = sbuf[d] * inv * (1.0f + bf16_to_f32(qn[d]));
                    sycl::group_barrier(it.get_group());
                    float *dst = qo + ((size_t)r * n_heads + hh) * hd;
                    uint32_t half = rot / 2;
                    uint32_t pos = first_pos + r;
                    for (uint32_t p = lid; p < half; p += WG) {
                        float freq = 1.0f / sycl::pow(theta, (2.0f * float(p)) / float(rot));
                        float ang = float(pos) * freq;
                        float cv = sycl::cos(ang), sv = sycl::sin(ang);
                        float x0 = sbuf[p], x1 = sbuf[p + half];
                        dst[p]        = x0 * cv - x1 * sv;
                        dst[p + half] = x1 * cv + x0 * sv;
                    }
                    for (uint32_t d = rot + lid; d < hd; d += WG) dst[d] = sbuf[d];
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_score_rows(
    void *raw, uint64_t q_ptr, uint64_t bk_ptr, uint64_t scores_ptr,
    uint32_t rows, uint32_t first_pos, uint32_t score_stride, uint32_t ratio,
    uint32_t n_heads, uint32_t hd
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<const float *>(q_ptr);
        auto *BK = reinterpret_cast<const bf16_t *>(bk_ptr);
        auto *S = reinterpret_cast<float *>(scores_ptr);
        c->q.parallel_for(sycl::range<2>({rows, score_stride}), [=](sycl::id<2> idx) {
            uint32_t r = static_cast<uint32_t>(idx[0]), b = static_cast<uint32_t>(idx[1]);
            uint32_t pos = first_pos + r;
            uint32_t complete = pos / ratio;
            if (b >= complete) { S[(size_t)r * score_stride + b] = -1e30f; return; }
            const bf16_t *k = BK + (size_t)b * hd;
            float sum = 0.0f;
            for (uint32_t hh = 0; hh < n_heads; ++hh) {
                const float *q = Q + ((size_t)r * n_heads + hh) * hd;
                float dot = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) dot += q[d] * bf16_to_f32(k[d]);
                sum += (dot > 0.0f) ? dot : 0.0f;
            }
            S[(size_t)r * score_stride + b] = sum;
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_topk_rows(
    void *raw, uint64_t scores_ptr, uint64_t lists_ptr,
    uint32_t rows, uint32_t first_pos, uint32_t score_stride, uint32_t ratio, uint32_t topk
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *S = reinterpret_cast<const float *>(scores_ptr);
        auto *L = reinterpret_cast<int32_t *>(lists_ptr);
        c->q.parallel_for(sycl::range<1>(rows), [=](sycl::id<1> idx) {
            uint32_t r = static_cast<uint32_t>(idx[0]);
            int32_t complete = static_cast<int32_t>((first_pos + r) / ratio);
            const float *sr = S + (size_t)r * score_stride;
            int32_t *lr = L + (size_t)r * topk;
            int32_t n_pick = (complete < (int32_t)topk) ? complete : (int32_t)topk;
            for (int32_t k = 0; k < n_pick; ++k) {
                float best_v = -1e30f; int32_t best_i = -1;
                for (int32_t b = 0; b < complete; ++b) {
                    bool used = false;
                    for (int32_t j = 0; j < k; ++j) if (lr[j] == b) { used = true; break; }
                    if (used) continue;
                    float v = sr[b];
                    if (v > best_v || (v == best_v && (best_i < 0 || b < best_i))) { best_v = v; best_i = b; }
                }
                lr[k] = best_i;
            }
            for (uint32_t k = n_pick; k < topk; ++k) lr[k] = -1;
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_prefill_attn(
    void *raw, uint64_t q_ptr, uint64_t kc_ptr, uint64_t vc_ptr, uint64_t bt_ptr, uint64_t lists_ptr,
    uint64_t o_ptr, uint32_t rows, uint32_t first_pos, uint32_t topk, uint32_t ratio,
    uint32_t block_size, uint32_t nq, uint32_t nkv, uint32_t hd, float inv_sqrt_d
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
        auto *KC = reinterpret_cast<const bf16_t *>(kc_ptr);
        auto *VC = reinterpret_cast<const bf16_t *>(vc_ptr);
        auto *BT = reinterpret_cast<const int32_t *>(bt_ptr);
        auto *L = reinterpret_cast<const int32_t *>(lists_ptr);
        auto *O = reinterpret_cast<bf16_t *>(o_ptr);
        uint32_t gqa = nq / nkv;
        constexpr uint32_t SG = 16;
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>((size_t)rows * nq * SG, SG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t qh = blk % nq, r = blk / nq;
                    uint32_t kvh = qh / gqa;
                    uint32_t abs_pos = first_pos + r;
                    uint32_t tail_start = (abs_pos / ratio) * ratio;
                    const bf16_t *qvec = Q + ((size_t)r * nq + qh) * hd;
                    float q_reg[16], o_reg[16];
                    uint32_t dpl = hd / SG;
                    for (uint32_t i = 0; i < dpl; ++i) { q_reg[i] = bf16_to_f32(qvec[i * SG + lane]); o_reg[i] = 0.0f; }
                    float m_max = -1e30f, l_sum = 0.0f;
                    auto attend_tok = [&](uint32_t kp) {
                        uint32_t b = static_cast<uint32_t>(BT[kp / block_size]);
                        uint32_t off = kp % block_size;
                        size_t kv_off = (((size_t)b * block_size + off) * nkv + kvh) * hd;
                        float dot = 0.0f;
                        for (uint32_t i = 0; i < dpl; ++i) dot += q_reg[i] * bf16_to_f32(KC[kv_off + i * SG + lane]);
                        float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * inv_sqrt_d;
                        float nm = sycl::fmax(m_max, sc);
                        float eo = sycl::exp(m_max - nm), ec = sycl::exp(sc - nm);
                        l_sum = l_sum * eo + ec;
                        for (uint32_t i = 0; i < dpl; ++i) o_reg[i] = o_reg[i] * eo + ec * bf16_to_f32(VC[kv_off + i * SG + lane]);
                        m_max = nm;
                    };
                    const int32_t *lr = L + (size_t)r * topk;
                    for (uint32_t k = 0; k < topk; ++k) {
                        int32_t blk_id = lr[k];
                        if (blk_id < 0) break;
                        for (uint32_t t = 0; t < ratio; ++t) attend_tok(static_cast<uint32_t>(blk_id) * ratio + t);
                    }
                    for (uint32_t kp = tail_start; kp <= abs_pos; ++kp) attend_tok(kp);
                    bf16_t *ovec = O + ((size_t)r * nq + qh) * hd;
                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (uint32_t i = 0; i < dpl; ++i) ovec[i * SG + lane] = f32_to_bf16(o_reg[i] * inv_l);
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_select_topk_radix_rows(
    void *raw, uint64_t scores_ptr, uint64_t sel_ptr, uint32_t rows,
    uint32_t score_stride, uint32_t sel_stride, uint32_t first_pos, int32_t block_topk, int32_t ratio
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *S = reinterpret_cast<const float *>(scores_ptr);
        auto *sel = reinterpret_cast<int32_t *>(sel_ptr);
        c->q.parallel_for(sycl::range<1>(rows), [=](sycl::id<1> idx) {
            uint32_t r = static_cast<uint32_t>(idx[0]);
            int32_t pos = static_cast<int32_t>(first_pos + r);
            int32_t complete = pos / ratio;
            int32_t tail_start = complete * ratio;
            int32_t visible = pos + 1;
            qsa_topk_select_row(S + (size_t)r * score_stride, sel + (size_t)r * sel_stride,
                                complete, block_topk, ratio, tail_start, visible);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_qsa_sparse_decode_attn(
    void *raw, uint64_t q_ptr, uint64_t kc_ptr, uint64_t vc_ptr, uint64_t o_ptr,
    uint64_t bt_ptr, uint64_t sel_ptr, uint32_t rows, uint32_t sel_stride, uint32_t first_pos,
    int32_t ratio, int32_t block_topk, uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t block_size, float inv_sqrt_d, uint32_t q_stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
        auto *KC = reinterpret_cast<const bf16_t *>(kc_ptr);
        auto *VC = reinterpret_cast<const bf16_t *>(vc_ptr);
        auto *O = reinterpret_cast<bf16_t *>(o_ptr);
        auto *BT = reinterpret_cast<const int32_t *>(bt_ptr);
        auto *sel = reinterpret_cast<const int32_t *>(sel_ptr);
        uint32_t gqa = nq / nkv;
        constexpr uint32_t SG = 16;
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>((size_t)rows * nq * SG, SG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t qh = blk % nq, r = blk / nq;
                    uint32_t kvh = qh / gqa;
                    int32_t pos = static_cast<int32_t>(first_pos + r);
                    int32_t complete = pos / ratio;
                    int32_t n_pick = (complete < block_topk) ? complete : block_topk;
                    int32_t n_sel = n_pick * ratio + (pos + 1 - complete * ratio);
                    const bf16_t *qvec = Q + (size_t)r * q_stride + qh * hd;
                    float q_reg[16], o_reg[16];
                    uint32_t dpl = hd / SG;
                    for (uint32_t i = 0; i < dpl; ++i) { q_reg[i] = bf16_to_f32(qvec[i * SG + lane]); o_reg[i] = 0.0f; }
                    float m_max = -1e30f, l_sum = 0.0f;
                    const int32_t *sr = sel + (size_t)r * sel_stride;
                    for (int32_t s = 0; s < n_sel; ++s) {
                        uint32_t kp = static_cast<uint32_t>(sr[s]);
                        uint32_t b = static_cast<uint32_t>(BT[kp / block_size]);
                        uint32_t off = kp % block_size;
                        size_t kv_off = (((size_t)b * block_size + off) * nkv + kvh) * hd;
                        float dot = 0.0f;
                        for (uint32_t i = 0; i < dpl; ++i) dot += q_reg[i] * bf16_to_f32(KC[kv_off + i * SG + lane]);
                        float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * inv_sqrt_d;
                        float nm = sycl::fmax(m_max, sc);
                        float eo = sycl::exp(m_max - nm), ec = sycl::exp(sc - nm);
                        l_sum = l_sum * eo + ec;
                        for (uint32_t i = 0; i < dpl; ++i) o_reg[i] = o_reg[i] * eo + ec * bf16_to_f32(VC[kv_off + i * SG + lane]);
                        m_max = nm;
                    }
                    bf16_t *ovec = O + ((size_t)r * nq + qh) * hd;
                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (uint32_t i = 0; i < dpl; ++i) ovec[i * SG + lane] = f32_to_bf16(o_reg[i] * inv_l);
                });
        });
        return 0;
    } catch (...) { return -1; }
}

} // extern "C"
