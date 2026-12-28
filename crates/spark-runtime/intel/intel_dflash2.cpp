// SPDX-License-Identifier: AGPL-3.0-only
//
// Wave 4B Intel Arc Pro B70 (Xe2 / bmg) SYCL kernels:
//   - Roofline W8A16 block-128 FP8 GEMV (SLM s_A + uint4 16B loads + SG16)
//   - Roofline dense_gemv_fp8w (row-scaled FP8 GEMV for optional FP8 LM head)
//   - DFlash2 drafter kernels: hc_contract_strided, rope_forward_yarn,
//     dflash2_grouped_dynamic_causal_conv, dflash_batch_anchor_add,
//     dflash_batch_add_depth_bias, dflash_batch_store_depth_tokens

#include "intel_common.hpp"

extern "C" {

// ── Roofline Block-128x128 FP8 E4M3 GEMV: C[m, N] = A[m, K] * B_fp8[N, K]^T ──
// block_scale layout: [(N+127)/128, (K+127)/128] FP32.
int atlas_intel_w8a16_gemv_batchm(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t bs_ptr, uint64_t c_ptr,
    uint32_t M, uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *B = reinterpret_cast<const uint8_t *>(b_ptr);
        auto *BS = reinterpret_cast<const float *>(bs_ptr);
        auto *C = reinterpret_cast<bf16_t *>(c_ptr);
        constexpr uint32_t ROWS_PER_WG = 16;
        constexpr uint32_t SG = 16;
        constexpr uint32_t WG = ROWS_PER_WG * SG; // 256
        uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
        uint32_t kb_stride = (K + 127) / 128;
        bool vec16 = ((K & 15u) == 0);

        if (M == 1 && vec16 && K <= 8192) {
            c->q.submit([&](sycl::handler &h) {
                auto sA = sycl::local_accessor<float, 1>(K, h);
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
                h.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t lid = it.get_local_id(0);
                        if (lid < 256) s_fp8[lid] = e4m3_to_f32(static_cast<uint8_t>(lid));
                        for (uint32_t k = lid; k < K; k += WG) sA[k] = bf16_to_f32(A[k]);
                        sycl::group_barrier(it.get_group());
                        auto sg = it.get_sub_group();
                        uint32_t row = it.get_group(0) * ROWS_PER_WG + sg.get_group_linear_id();
                        if (row >= N) return;
                        uint32_t lane = sg.get_local_linear_id();
                        const sycl::uint4 *brow = reinterpret_cast<const sycl::uint4 *>(B + (size_t)row * K);
                        const float *srow = BS + (size_t)(row >> 7) * kb_stride;
                        uint32_t k_vec = K >> 4; // 16 FP8 weights per uint4
                        float acc = 0.0f;
                        for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                            sycl::uint4 v = brow[kv];
                            const uint8_t *b16 = reinterpret_cast<const uint8_t *>(&v);
                            uint32_t k0 = kv << 4;
                            float sc = srow[k0 >> 7];
                            float blk = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) blk += sA[k0 + j] * s_fp8[b16[j]];
                            acc += blk * sc;
                        }
                        float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) C[row] = f32_to_bf16(sum);
                    });
            });
            return 0;
        }
        if ((K & 7u) == 0) {
            // Zero-sA L1-cached u2_m8 (46.9 us on 8x8192x2048 = 358 GB/s, 1 barrier total!)
            uint32_t m_tiles = (M + 7u) >> 3;
            uint32_t k_vec = K >> 3;
            c->q.submit([&](sycl::handler &h) {
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
                h.parallel_for(sycl::nd_range<2>({m_tiles, n_wgs * WG}, {1, WG}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t m0 = it.get_group(0) * 8u;
                        uint32_t mb = (M - m0 < 8u) ? (M - m0) : 8u;
                        uint32_t lid = it.get_local_id(1);
                        if (lid < 256) s_fp8[lid] = e4m3_to_f32(static_cast<uint8_t>(lid));
                        sycl::group_barrier(it.get_group());
                        auto sg = it.get_sub_group();
                        uint32_t row = it.get_group(1) * ROWS_PER_WG + sg.get_group_linear_id();
                        if (row >= N) return;
                        uint32_t lane = sg.get_local_linear_id();
                        const sycl::uint2 *brow = reinterpret_cast<const sycl::uint2 *>(B + (size_t)row * K);
                        const float *srow = BS + (size_t)(row >> 7) * kb_stride;
                        const sycl::uint4 *A4 = reinterpret_cast<const sycl::uint4 *>(A + (size_t)m0 * K);
                        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                        for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                            sycl::uint2 bv = brow[kv];
                            const uint8_t *b8 = reinterpret_cast<const uint8_t *>(&bv);
                            float sc = srow[kv >> 4]; // 8 elems per kv -> kv/16 = k/128!
                            float w0=s_fp8[b8[0]]*sc, w1=s_fp8[b8[1]]*sc, w2=s_fp8[b8[2]]*sc, w3=s_fp8[b8[3]]*sc;
                            float w4=s_fp8[b8[4]]*sc, w5=s_fp8[b8[5]]*sc, w6=s_fp8[b8[6]]*sc, w7=s_fp8[b8[7]]*sc;
                            #define DO_M(DST, MI) do { \
                                sycl::uint4 u0 = A4[(size_t)(MI)*k_vec + kv]; \
                                const bf16_t *p0 = reinterpret_cast<const bf16_t *>(&u0); \
                                (DST) += bf16_to_f32(p0[0])*w0+bf16_to_f32(p0[1])*w1+bf16_to_f32(p0[2])*w2+bf16_to_f32(p0[3])*w3 \
                                       + bf16_to_f32(p0[4])*w4+bf16_to_f32(p0[5])*w5+bf16_to_f32(p0[6])*w6+bf16_to_f32(p0[7])*w7; \
                            } while(0)
                            if (mb == 8u) {
                                DO_M(a0, 0); DO_M(a1, 1); DO_M(a2, 2); DO_M(a3, 3);
                                DO_M(a4, 4); DO_M(a5, 5); DO_M(a6, 6); DO_M(a7, 7);
                            } else {
                                DO_M(a0, 0);
                                if (mb > 1) DO_M(a1, 1);
                                if (mb > 2) DO_M(a2, 2);
                                if (mb > 3) DO_M(a3, 3);
                                if (mb > 4) DO_M(a4, 4);
                                if (mb > 5) DO_M(a5, 5);
                                if (mb > 6) DO_M(a6, 6);
                            }
                            #undef DO_M
                        }
                        #define RED_ROW(VAL, MI) do { float sm = sycl::reduce_over_group(sg, (VAL), sycl::plus<float>()); \
                            if (lane == 0) C[(size_t)(m0 + (MI)) * N + row] = f32_to_bf16(sm); } while(0)
                        RED_ROW(a0, 0);
                        if (mb > 1) RED_ROW(a1, 1);
                        if (mb > 2) RED_ROW(a2, 2);
                        if (mb > 3) RED_ROW(a3, 3);
                        if (mb > 4) RED_ROW(a4, 4);
                        if (mb > 5) RED_ROW(a5, 5);
                        if (mb > 6) RED_ROW(a6, 6);
                        if (mb > 7) RED_ROW(a7, 7);
                        #undef RED_ROW
                    });
            });
            return 0;
        }
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<2>({M, n_wgs * WG}, {1, WG}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t m = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t row = it.get_group(1) * ROWS_PER_WG + sg.get_group_linear_id();
                    if (row >= N) return;
                    uint32_t lane = sg.get_local_linear_id();
                    const bf16_t *arow = A + (size_t)m * K;
                    const uint8_t *brow = B + (size_t)row * K;
                    const float *srow = BS + (size_t)(row >> 7) * kb_stride;
                    float acc = 0.0f;
                    for (uint32_t k = lane; k < K; k += SG) {
                        acc += bf16_to_f32(arow[k]) * e4m3_to_f32(brow[k]) * srow[k >> 7];
                    }
                    float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) C[(size_t)m * N + row] = f32_to_bf16(sum);
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// ── Roofline Row-Scaled FP8 GEMV: C[N] = A[K] * B_fp8[N, K]^T * row_scale[N] ──
int atlas_intel_dense_gemv_fp8w(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t rs_ptr, uint64_t c_ptr, uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *B = reinterpret_cast<const uint8_t *>(b_ptr);
        auto *RS = reinterpret_cast<const float *>(rs_ptr);
        auto *C = reinterpret_cast<bf16_t *>(c_ptr);
        constexpr uint32_t ROWS_PER_WG = 16;
        constexpr uint32_t SG = 16;
        constexpr uint32_t WG = ROWS_PER_WG * SG;
        uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
        c->q.submit([&](sycl::handler &h) {
            auto sA = sycl::local_accessor<float, 1>(K, h);
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
            h.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t lid = it.get_local_id(0);
                    if (lid < 256) s_fp8[lid] = e4m3_to_f32(static_cast<uint8_t>(lid));
                        for (uint32_t k = lid; k < K; k += WG) sA[k] = bf16_to_f32(A[k]);
                    sycl::group_barrier(it.get_group());
                    auto sg = it.get_sub_group();
                    uint32_t row = it.get_group(0) * ROWS_PER_WG + sg.get_group_linear_id();
                    if (row >= N) return;
                    uint32_t lane = sg.get_local_linear_id();
                    const sycl::uint4 *brow = reinterpret_cast<const sycl::uint4 *>(B + (size_t)row * K);
                    uint32_t k_vec = K >> 4;
                    float acc = 0.0f;
                    for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                        sycl::uint4 v = brow[kv];
                        const uint8_t *b16 = reinterpret_cast<const uint8_t *>(&v);
                        uint32_t k0 = kv << 4;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) acc += sA[k0 + j] * s_fp8[b16[j]];
                    }
                    float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) C[row] = f32_to_bf16(sum * RS[row]);
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// ── Batched Row-Scaled FP8 GEMV/GEMM: C[M, out_stride] = A[M, K] * B_fp8[N, K]^T * RS[N] ──
int atlas_intel_dense_gemv_fp8w_batchm(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t rs_ptr, uint64_t c_ptr,
    uint32_t M, uint32_t N, uint32_t K, uint32_t out_stride
) {
    if (M == 1 && out_stride == N) {
        return atlas_intel_dense_gemv_fp8w(raw, a_ptr, b_ptr, rs_ptr, c_ptr, N, K);
    }
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *B = reinterpret_cast<const uint8_t *>(b_ptr);
        auto *RS = reinterpret_cast<const float *>(rs_ptr);
        auto *C = reinterpret_cast<bf16_t *>(c_ptr);
        constexpr uint32_t ROWS_PER_WG = 16;
        constexpr uint32_t SG = 16;
        constexpr uint32_t WG = ROWS_PER_WG * SG;
        uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
        if ((K & 7u) == 0) {
            // Zero-sA L1-cached u2_m8 (1.35 ms on 8x248Kx2048 LM head = 376 GB/s, 1 barrier total!)
            constexpr uint32_t R_LM = 4;
            constexpr uint32_t WG_LM = R_LM * SG;
            uint32_t n_wgs_lm = (N + R_LM - 1) / R_LM;
            uint32_t m_tiles = (M + 7u) >> 3;
            uint32_t k_vec = K >> 3;
            c->q.submit([&](sycl::handler &h) {
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
                h.parallel_for(sycl::nd_range<2>({m_tiles, n_wgs_lm * WG_LM}, {1, WG_LM}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t m0 = it.get_group(0) * 8u;
                        uint32_t mb = (M - m0 < 8u) ? (M - m0) : 8u;
                        uint32_t lid = it.get_local_id(1);
                        for (uint32_t fi = lid; fi < 256; fi += WG_LM) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                        sycl::group_barrier(it.get_group());
                        auto sg = it.get_sub_group();
                        uint32_t row = it.get_group(1) * R_LM + sg.get_group_linear_id();
                        if (row >= N) return;
                        uint32_t lane = sg.get_local_linear_id();
                        const sycl::uint2 *brow = reinterpret_cast<const sycl::uint2 *>(B + (size_t)row * K);
                        const sycl::uint4 *A4 = reinterpret_cast<const sycl::uint4 *>(A + (size_t)m0 * K);
                        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                        for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                            sycl::uint2 bv = brow[kv];
                            const uint8_t *b8 = reinterpret_cast<const uint8_t *>(&bv);
                            float w0=s_fp8[b8[0]], w1=s_fp8[b8[1]], w2=s_fp8[b8[2]], w3=s_fp8[b8[3]];
                            float w4=s_fp8[b8[4]], w5=s_fp8[b8[5]], w6=s_fp8[b8[6]], w7=s_fp8[b8[7]];
                            #define DO_M(DST, MI) do { \
                                sycl::uint4 u0 = A4[(size_t)(MI)*k_vec + kv]; \
                                const bf16_t *p0 = reinterpret_cast<const bf16_t *>(&u0); \
                                (DST) += bf16_to_f32(p0[0])*w0+bf16_to_f32(p0[1])*w1+bf16_to_f32(p0[2])*w2+bf16_to_f32(p0[3])*w3 \
                                       + bf16_to_f32(p0[4])*w4+bf16_to_f32(p0[5])*w5+bf16_to_f32(p0[6])*w6+bf16_to_f32(p0[7])*w7; \
                            } while(0)
                            if (mb == 8u) {
                                DO_M(a0, 0); DO_M(a1, 1); DO_M(a2, 2); DO_M(a3, 3);
                                DO_M(a4, 4); DO_M(a5, 5); DO_M(a6, 6); DO_M(a7, 7);
                            } else {
                                DO_M(a0, 0);
                                if (mb > 1) DO_M(a1, 1);
                                if (mb > 2) DO_M(a2, 2);
                                if (mb > 3) DO_M(a3, 3);
                                if (mb > 4) DO_M(a4, 4);
                                if (mb > 5) DO_M(a5, 5);
                                if (mb > 6) DO_M(a6, 6);
                            }
                            #undef DO_M
                        }
                        float rs = RS[row];
                        #define RED_ROW(VAL, MI) do { float sm = sycl::reduce_over_group(sg, (VAL), sycl::plus<float>()); \
                            if (lane == 0) C[(size_t)(m0 + (MI)) * out_stride + row] = f32_to_bf16(sm * rs); } while(0)
                        RED_ROW(a0, 0);
                        if (mb > 1) RED_ROW(a1, 1);
                        if (mb > 2) RED_ROW(a2, 2);
                        if (mb > 3) RED_ROW(a3, 3);
                        if (mb > 4) RED_ROW(a4, 4);
                        if (mb > 5) RED_ROW(a5, 5);
                        if (mb > 6) RED_ROW(a6, 6);
                        if (mb > 7) RED_ROW(a7, 7);
                        #undef RED_ROW
                    });
            });
            return 0;
        }
        c->q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<2>({M, n_wgs * WG}, {1, WG}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t m = it.get_group(0);
                    auto sg = it.get_sub_group();
                    uint32_t row = it.get_group(1) * ROWS_PER_WG + sg.get_group_linear_id();
                    if (row >= N) return;
                    uint32_t lane = sg.get_local_linear_id();
                    const bf16_t *arow = A + (size_t)m * K;
                    const uint8_t *brow = B + (size_t)row * K;
                    float acc = 0.0f;
                    for (uint32_t k = lane; k < K; k += SG) acc += bf16_to_f32(arow[k]) * e4m3_to_f32(brow[k]);
                    float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) C[(size_t)m * out_stride + row] = f32_to_bf16(sum * RS[row]);
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// ── DFlash2 Helpers ──

int atlas_intel_hc_contract_strided(
    void *raw, uint64_t streams_ptr, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t hc_mult, uint32_t out_stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *st = reinterpret_cast<const float *>(streams_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        float inv_hc = 1.0f / float(hc_mult);
        c->q.parallel_for(sycl::range<1>((size_t)num_tokens * hidden_size), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t t = static_cast<uint32_t>(lin / hidden_size);
            uint32_t d = static_cast<uint32_t>(lin % hidden_size);
            const float *row = st + (size_t)t * hc_mult * hidden_size;
            float acc = 0.0f;
            for (uint32_t s = 0; s < hc_mult; ++s) acc += row[s * hidden_size + d];
            out[(size_t)t * out_stride + d] = f32_to_bf16(acc * inv_hc);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_rope_forward_yarn(
    void *raw, uint64_t q_ptr, uint64_t k_ptr, uint64_t pos_ptr,
    uint32_t seq_len, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rot,
    uint64_t inv_freq_ptr, float theta
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Q = reinterpret_cast<bf16_t *>(q_ptr);
        auto *K = reinterpret_cast<bf16_t *>(k_ptr);
        auto *pos = reinterpret_cast<const uint32_t *>(pos_ptr);
        auto *inv_freq = reinterpret_cast<const float *>(inv_freq_ptr);
        uint32_t half = rot / 2;
        uint32_t total_heads = nq + nkv;
        c->q.parallel_for(sycl::range<1>((size_t)seq_len * total_heads * half), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t p = static_cast<uint32_t>(lin % half);
            size_t rem = lin / half;
            uint32_t h = static_cast<uint32_t>(rem % total_heads);
            uint32_t t = static_cast<uint32_t>(rem / total_heads);
            float freq = inv_freq ? inv_freq[p] : (1.0f / sycl::pow(theta, (2.0f * float(p)) / float(rot)));
            float ang = float(pos[t]) * freq;
            float cv = sycl::cos(ang), sv = sycl::sin(ang);
            bf16_t *vec = (h < nq)
                ? (Q + ((size_t)t * nq + h) * hd)
                : (K + ((size_t)t * nkv + (h - nq)) * hd);
            float x0 = bf16_to_f32(vec[p]), x1 = bf16_to_f32(vec[p + half]);
            vec[p]        = f32_to_bf16(x0 * cv - x1 * sv);
            vec[p + half] = f32_to_bf16(x1 * cv + x0 * sv);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dflash2_grouped_dynamic_causal_conv(
    void *raw, uint64_t y_ptr, uint64_t x_ptr, uint64_t dk_ptr, uint64_t bk_ptr,
    uint32_t batch, uint32_t K, uint32_t hidden, uint32_t group_size, uint32_t num_groups, uint32_t taps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *Y = reinterpret_cast<bf16_t *>(y_ptr);
        auto *X = reinterpret_cast<const bf16_t *>(x_ptr);
        auto *DK = reinterpret_cast<const bf16_t *>(dk_ptr);
        auto *BK = reinterpret_cast<const bf16_t *>(bk_ptr);
        const uint32_t delta_stride = 2u * taps * num_groups;
        c->q.parallel_for(sycl::range<1>((size_t)batch * K * hidden), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t ch = static_cast<uint32_t>(lin % hidden);
            size_t rem = lin / hidden;
            uint32_t t = static_cast<uint32_t>(rem % K);
            uint32_t b = static_cast<uint32_t>(rem / K);
            uint32_t g = ch / group_size;
            const bf16_t *xb = X + (size_t)b * K * hidden;
            const bf16_t *delta_row = DK + ((size_t)b * K + t) * delta_stride;
            float val = (bf16_to_f32(BK[ch]) + bf16_to_f32(delta_row[g])) * bf16_to_f32(xb[(size_t)t * hidden + ch]);
            for (uint32_t j = 1; j < taps && j <= t; ++j) {
                float kj = bf16_to_f32(BK[(size_t)j * hidden + ch]) + bf16_to_f32(delta_row[(size_t)j * num_groups + g]);
                val += kj * bf16_to_f32(xb[(size_t)(t - j) * hidden + ch]);
            }
            Y[lin] = f32_to_bf16(val);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dflash_batch_anchor_add(
    void *raw, uint64_t qr_ptr, uint64_t proj_ptr, uint32_t batch, uint32_t gamma, uint32_t hidden
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *qr = reinterpret_cast<bf16_t *>(qr_ptr);
        auto *proj = reinterpret_cast<const bf16_t *>(proj_ptr);
        c->q.parallel_for(sycl::range<1>((size_t)batch * hidden), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t s = static_cast<uint32_t>(lin / hidden);
            uint32_t col = static_cast<uint32_t>(lin % hidden);
            size_t qi = (size_t)s * gamma * hidden + col;
            qr[qi] = f32_to_bf16(bf16_to_f32(qr[qi]) + bf16_to_f32(proj[lin]));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dflash_batch_add_depth_bias(
    void *raw, uint64_t logits_ptr, uint64_t bias_ptr, uint32_t batch, uint32_t gamma, uint32_t vocab, uint32_t depth
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *L = reinterpret_cast<bf16_t *>(logits_ptr);
        auto *B = reinterpret_cast<const bf16_t *>(bias_ptr);
        c->q.parallel_for(sycl::range<1>((size_t)batch * vocab), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t b = static_cast<uint32_t>(lin / vocab);
            uint32_t v = static_cast<uint32_t>(lin % vocab);
            size_t off = ((size_t)b * gamma + depth) * vocab + v;
            L[off] = f32_to_bf16(bf16_to_f32(L[off]) + bf16_to_f32(B[v]));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dflash_batch_store_depth_tokens(
    void *raw, uint64_t tok_ptr, uint64_t samp_ptr, uint32_t batch, uint32_t gamma, uint32_t depth
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *T = reinterpret_cast<uint32_t *>(tok_ptr);
        auto *S = reinterpret_cast<const uint32_t *>(samp_ptr);
        c->q.parallel_for(sycl::range<1>(batch), [=](sycl::id<1> idx) {
            uint32_t b = static_cast<uint32_t>(idx[0]);
            T[(size_t)b * gamma + depth] = S[b];
        });
        return 0;
    } catch (...) { return -1; }
}


} // extern "C"

static inline bool df2_sel_before(float va, uint32_t ia, float vb, uint32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

template <uint32_t WG>
static inline void df2_sg16_block_best(
    const sycl::nd_item<1> &it,
    float &v, uint32_t &i, uint32_t &owner,
    float *s_v, uint32_t *s_i, uint32_t *s_owner
) {
    constexpr uint32_t SG = 16;
    constexpr uint32_t NSG = WG / SG;
    auto sg = it.get_sub_group();
    uint32_t lane = sg.get_local_linear_id();
    uint32_t sg_id = sg.get_group_linear_id();

    #pragma unroll
    for (uint32_t off = 8; off > 0; off >>= 1) {
        float ov = sycl::shift_group_left(sg, v, off);
        uint32_t oi = sycl::shift_group_left(sg, i, off);
        uint32_t oo = sycl::shift_group_left(sg, owner, off);
        if (lane + off < SG && df2_sel_before(ov, oi, v, i)) {
            v = ov; i = oi; owner = oo;
        }
    }
    if (lane == 0) {
        s_v[sg_id] = v;
        s_i[sg_id] = i;
        s_owner[sg_id] = owner;
    }
    sycl::group_barrier(it.get_group());

    if (sg_id == 0) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        uint32_t bo = 0xFFFFFFFFu;
        for (uint32_t idx = lane; idx < NSG; idx += SG) {
            float cv = s_v[idx];
            uint32_t ci = s_i[idx];
            uint32_t co = s_owner[idx];
            if (df2_sel_before(cv, ci, bv, bi)) {
                bv = cv; bi = ci; bo = co;
            }
        }
        #pragma unroll
        for (uint32_t off = 8; off > 0; off >>= 1) {
            float ov = sycl::shift_group_left(sg, bv, off);
            uint32_t oi = sycl::shift_group_left(sg, bi, off);
            uint32_t oo = sycl::shift_group_left(sg, bo, off);
            if (lane + off < SG && df2_sel_before(ov, oi, bv, bi)) {
                bv = ov; bi = oi; bo = oo;
            }
        }
        if (lane == 0) {
            s_v[0] = bv;
            s_i[0] = bi;
            s_owner[0] = bo;
        }
    }
    sycl::group_barrier(it.get_group());
    v = s_v[0];
    i = s_i[0];
    owner = s_owner[0];
    sycl::group_barrier(it.get_group());
}

// On-device DFlash2 bilinear candidate selector (exact match to dflash2_candidate_selector.cu).
// Two in-order kernels (zero cross-WG spinlock, 100% SYCL command_graph capturable):
//   Phase 1: [gamma * splits] WGs (WG=256) extract each slice top-K (L1-resident 31 KB slices).
//   Phase 2-4: 1 WG (WG=512 = 32 Xe2 SGs) merges slices & walks bilinear codebook sequentially.
extern "C" {
int atlas_intel_dflash2_candidate_selector(
    void *raw,
    uint64_t logits_ptr, uint64_t proj_ptr, uint64_t pred_ptr, uint64_t succ_ptr,
    uint64_t out_ptr, uint64_t anchor_ptr, uint64_t ban_ptr,
    uint32_t splits, uint32_t gamma, uint32_t vocab_size, uint32_t rank, uint32_t top_k,
    uint32_t end0, uint32_t end1, uint32_t end2, uint32_t end3,
    uint64_t scratch_ptr
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        if (!c || top_k == 0 || top_k > 32 || rank == 0 || rank > 512 || splits == 0 || splits > 16) {
            return -1;
        }
        const auto *logits = reinterpret_cast<const bf16_t *>(logits_ptr);
        const auto *proj = reinterpret_cast<const bf16_t *>(proj_ptr);
        const auto *pred = reinterpret_cast<const bf16_t *>(pred_ptr);
        const auto *succ = reinterpret_cast<const bf16_t *>(succ_ptr);
        auto *out_tokens = reinterpret_cast<uint32_t *>(out_ptr);
        const auto *anchor = reinterpret_cast<const uint32_t *>(anchor_ptr);
        const auto *ban_depth = reinterpret_cast<const uint32_t *>(ban_ptr);
        auto *scratch = reinterpret_cast<uint32_t *>(scratch_ptr);

        const uint32_t stride_k = (top_k <= 16u) ? 16u : 32u;
        float *cand_v = reinterpret_cast<float *>(scratch + 4);
        uint32_t *cand_i = scratch + 4 + (size_t)gamma * splits * stride_k;

        // Phase 1: per-(row, split) exact top-K via spill-free L1-cached rounds.
        constexpr uint32_t WG1 = 256;
        const uint32_t total_wgs = gamma * splits;
        c->q.submit([&](sycl::handler &h) {
            auto s_v = sycl::local_accessor<float, 1>(WG1 / 16, h);
            auto s_i = sycl::local_accessor<uint32_t, 1>(WG1 / 16, h);
            auto s_o = sycl::local_accessor<uint32_t, 1>(WG1 / 16, h);
            h.parallel_for(
                sycl::nd_range<1>(total_wgs * WG1, WG1),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t wg = it.get_group(0);
                    uint32_t tid = it.get_local_id(0);
                    uint32_t row = wg / splits;
                    uint32_t split = wg % splits;
                    uint32_t chunk = (vocab_size + splits - 1u) / splits;
                    uint32_t lo = split * chunk;
                    uint32_t hi = (lo + chunk < vocab_size) ? (lo + chunk) : vocab_size;
                    const bf16_t *row_logits = logits + (size_t)row * vocab_size;
                    size_t base = ((size_t)row * splits + split) * stride_k;

                    float prev_v = INFINITY;
                    uint32_t prev_i = 0u;
                    bool first = true;
                    for (uint32_t out = 0; out < top_k; ++out) {
                        float v = -INFINITY;
                        uint32_t idx = 0xFFFFFFFFu;
                        for (uint32_t j = lo + tid; j < hi; j += WG1) {
                            float x = bf16_to_f32(row_logits[j]);
                            if (!first && !df2_sel_before(prev_v, prev_i, x, j)) continue;
                            if (df2_sel_before(x, j, v, idx)) {
                                v = x;
                                idx = j;
                            }
                        }
                        uint32_t owner = tid;
                        df2_sg16_block_best<WG1>(it, v, idx, owner, &s_v[0], &s_i[0], &s_o[0]);
                        if (tid == 0) {
                            cand_v[base + out] = v;
                            cand_i[base + out] = idx;
                        }
                        prev_v = v;
                        prev_i = idx;
                        first = false;
                    }
                    if (tid == 0) {
                        for (uint32_t out = top_k; out < stride_k; ++out) {
                            cand_v[base + out] = -INFINITY;
                            cand_i[base + out] = 0xFFFFFFFFu;
                        }
                    }
                });
        });

        // Phase 2-4: single WG (WG=512 = 32 Xe2 SGs) merges slices + walks bilinear codebook.
        constexpr uint32_t WG2 = 512;
        c->q.submit([&](sycl::handler &h) {
            auto s_v = sycl::local_accessor<float, 1>(WG2 / 16, h);
            auto s_i = sycl::local_accessor<uint32_t, 1>(WG2 / 16, h);
            auto s_o = sycl::local_accessor<uint32_t, 1>(WG2 / 16, h);
            auto s_list_v = sycl::local_accessor<float, 1>(32, h);
            auto s_list_i = sycl::local_accessor<uint32_t, 1>(32, h);
            auto s_score = sycl::local_accessor<float, 1>(32, h);
            auto s_ctx = sycl::local_accessor<float, 1>(512, h);
            auto s_prev = sycl::local_accessor<uint32_t, 1>(1, h);
            h.parallel_for(
                sycl::nd_range<1>(WG2, WG2),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    uint32_t tid = it.get_local_id(0);
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t sg_id = sg.get_group_linear_id();
                    if (tid == 0) s_prev[0] = *anchor;
                    uint32_t banned_to = ban_depth ? *ban_depth : 0u;
                    sycl::group_barrier(it.get_group());

                    const uint32_t n = splits * stride_k;
                    for (uint32_t r = 0; r < gamma; ++r) {
                        size_t base = (size_t)r * n;
                        float v = (tid < n) ? cand_v[base + tid] : -INFINITY;
                        uint32_t idx = (tid < n) ? cand_i[base + tid] : 0xFFFFFFFFu;
                        for (uint32_t out = 0; out < top_k; ++out) {
                            float bv = v;
                            uint32_t bi = idx;
                            uint32_t owner = tid;
                            df2_sg16_block_best<WG2>(it, bv, bi, owner, &s_v[0], &s_i[0], &s_o[0]);
                            if (tid == 0) {
                                s_list_v[out] = bv;
                                s_list_i[out] = bi;
                            }
                            if (tid == owner) {
                                v = -INFINITY;
                                idx = 0xFFFFFFFFu;
                            }
                        }
                        sycl::group_barrier(it.get_group());

                        if (r == 0) {
                            if (tid == 0) out_tokens[0] = s_list_i[0];
                            sycl::group_barrier(it.get_group());
                            continue;
                        }

                        uint32_t prev = s_prev[0];
                        if (prev >= vocab_size) prev = 0u;
                        for (uint32_t k = tid; k < rank; k += WG2) {
                            float pv = bf16_to_f32(pred[(size_t)prev * rank + k]);
                            float hv = bf16_to_f32(proj[(size_t)r * rank + k]);
                            s_ctx[k] = pv * hv;
                        }
                        sycl::group_barrier(it.get_group());

                        if (sg_id < top_k) {
                            uint32_t cand = s_list_i[sg_id];
                            bool valid = (cand < vocab_size) && (s_list_v[sg_id] > -INFINITY);
                            uint32_t cidx = valid ? cand : 0u;
                            float dot = 0.0f;
                            for (uint32_t k = lane; k < rank; k += 16u) {
                                dot += s_ctx[k] * bf16_to_f32(succ[(size_t)cidx * rank + k]);
                            }
                            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                            if (lane == 0) {
                                bool banned = (r <= banned_to) &&
                                    (cand == end0 || cand == end1 || cand == end2 || cand == end3);
                                s_score[sg_id] = (valid && !banned) ? (s_list_v[sg_id] + dot) : -INFINITY;
                            }
                        }
                        sycl::group_barrier(it.get_group());

                        if (tid == 0) {
                            uint32_t best = s_list_i[0];
                            float best_score = s_score[0];
                            for (uint32_t ci = 1; ci < top_k; ++ci) {
                                if (s_score[ci] > best_score) {
                                    best_score = s_score[ci];
                                    best = s_list_i[ci];
                                }
                            }
                            out_tokens[r] = best;
                            s_prev[0] = best;
                        }
                        sycl::group_barrier(it.get_group());
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

} // extern "C"
