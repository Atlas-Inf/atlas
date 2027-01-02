// SPDX-License-Identifier: AGPL-3.0-only
//
// Intel Xe2 (Arc Pro B70) SYCL kernels for Qwen4-35B-A3B MoE:
//   - moe_topk_softmax / moe_topk_softmax_rows (deterministic lowest-index tie-break, full softmax)
//   - moe_expert_gemv (SLM s_A + SLM s_lut + ulong2 16B coalesced NVFP4 weights, subgroup-16)
//   - moe_weighted_sum
//   - moe_q38_unpermute_blend

#include "intel_common.hpp"

extern "C" {

// Full-vocab softmax over all num_experts, then extract top_k with deterministic lowest-index tie-break.
int atlas_intel_moe_topk_softmax_rows(
    void *raw,
    uint64_t logits_ptr, uint64_t indices_ptr, uint64_t weights_ptr,
    uint32_t rows, uint32_t num_experts, uint32_t top_k, uint32_t normalize
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || rows == 0 || num_experts == 0) return 0;
    const auto *logits = reinterpret_cast<const bf16_t *>(logits_ptr);
    auto *indices = reinterpret_cast<uint32_t *>(indices_ptr);
    auto *weights = reinterpret_cast<float *>(weights_ptr);
    try {
        if (num_experts == 256 && top_k <= 16) {
            // Single-subgroup (16-lane) zero-barrier register-resident top-k softmax!
            constexpr uint32_t SG = 16;
            h->q.submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(rows * SG), sycl::range<1>(SG)),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto sg = it.get_sub_group();
                        const uint32_t row = it.get_group(0);
                        const uint32_t lane = sg.get_local_linear_id();
                        const bf16_t *lr = logits + (size_t)row * 256u;
                        float vals[16];
                        float gmax = -1e30f;
                        #pragma unroll
                        for (uint32_t i = 0; i < 16; ++i) {
                            float v = bf16_to_f32(lr[i * 16u + lane]);
                            vals[i] = v;
                            gmax = sycl::fmax(gmax, v);
                        }
                        gmax = sycl::reduce_over_group(sg, gmax, sycl::maximum<float>());
                        float lsum = 0.0f;
                        #pragma unroll
                        for (uint32_t i = 0; i < 16; ++i) lsum += sycl::exp(vals[i] - gmax);
                        float tot_exp = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
                        float inv_tot = (tot_exp > 0.0f) ? (1.0f / tot_exp) : 0.0f;

                        uint32_t out_idx[16];
                        float out_w[16];
                        float top_sum = 0.0f;
                        for (uint32_t t = 0; t < top_k; ++t) {
                            float lv = -1e30f;
                            uint32_t li = 0xFFFFFFFFu;
                            #pragma unroll
                            for (uint32_t i = 0; i < 16; ++i) {
                                uint32_t idx = i * 16u + lane;
                                float v = vals[i];
                                if (v > lv || (v == lv && idx < li)) { lv = v; li = idx; }
                            }
                            for (uint32_t off = 8; off > 0; off >>= 1) {
                                float ov = sycl::permute_group_by_xor(sg, lv, off);
                                uint32_t oi = sycl::permute_group_by_xor(sg, li, off);
                                if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
                            }
                            if ((li & 15u) == lane) vals[li >> 4] = -1e30f;
                            float p = sycl::exp(lv - gmax) * inv_tot;
                            if (lane == 0) {
                                out_idx[t] = li;
                                out_w[t] = p;
                                top_sum += p;
                            }
                        }
                        if (lane == 0) {
                            float inv_norm = (normalize && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
                            uint32_t *oi = indices + (size_t)row * top_k;
                            float *ow = weights + (size_t)row * top_k;
                            for (uint32_t t = 0; t < top_k; ++t) {
                                oi[t] = out_idx[t];
                                ow[t] = out_w[t] * inv_norm;
                            }
                        }
                    });
            });
            return 0;
        }
        constexpr uint32_t WG = 256;
        constexpr uint32_t MAX_E = 512;
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_vals(sycl::range<1>(MAX_E), cgh);
            sycl::local_accessor<float, 1> s_top_v(sycl::range<1>(32), cgh);
            sycl::local_accessor<uint32_t, 1> s_top_i(sycl::range<1>(32), cgh);
            sycl::local_accessor<float, 1> s_sg_v(sycl::range<1>(WG / 16), cgh);
            sycl::local_accessor<uint32_t, 1> s_sg_i(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(rows * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t row = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const uint32_t sg_id = sg.get_group_linear_id();
                    const uint32_t actual_n = (num_experts < MAX_E) ? num_experts : MAX_E;
                    const bf16_t *lr = logits + (size_t)row * num_experts;
                    for (uint32_t i = tid; i < actual_n; i += WG) s_vals[i] = bf16_to_f32(lr[i]);
                    for (uint32_t i = actual_n + tid; i < MAX_E; i += WG) s_vals[i] = -1e30f;
                    sycl::group_barrier(it.get_group());

                    for (uint32_t t = 0; t < top_k && t < actual_n; ++t) {
                        float lv = -1e30f;
                        uint32_t li = 0xFFFFFFFFu;
                        for (uint32_t i = tid; i < actual_n; i += WG) {
                            float v = s_vals[i];
                            if (v > lv || (v == lv && i < li)) { lv = v; li = i; }
                        }
                        for (uint32_t off = 8; off > 0; off >>= 1) {
                            float ov = sycl::permute_group_by_xor(sg, lv, off);
                            uint32_t oi = sycl::permute_group_by_xor(sg, li, off);
                            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
                        }
                        if (sg.leader()) { s_sg_v[sg_id] = lv; s_sg_i[sg_id] = li; }
                        sycl::group_barrier(it.get_group());
                        if (tid == 0) {
                            float bv = -1e30f;
                            uint32_t bi = 0xFFFFFFFFu;
                            for (uint32_t w = 0; w < WG / 16; ++w) {
                                float wv = s_sg_v[w];
                                uint32_t wi = s_sg_i[w];
                                if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
                            }
                            s_top_v[t] = bv;
                            s_top_i[t] = bi;
                            s_vals[bi] = -1e30f;
                        }
                        sycl::group_barrier(it.get_group());
                    }

                    const float gmax = s_top_v[0];
                    float lsum = 0.0f;
                    for (uint32_t i = tid; i < actual_n; i += WG) lsum += sycl::exp(s_vals[i] - gmax);
                    float sg_s = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
                    if (sg.leader()) s_sg_v[sg_id] = sg_s;
                    sycl::group_barrier(it.get_group());
                    if (tid == 0) {
                        float tot = 0.0f;
                        for (uint32_t w = 0; w < WG / 16; ++w) tot += s_sg_v[w];
                        for (uint32_t t = 0; t < top_k && t < actual_n; ++t) tot += sycl::exp(s_top_v[t] - gmax);
                        float top_sum = 0.0f;
                        float tmp[32];
                        for (uint32_t t = 0; t < top_k && t < actual_n; ++t) {
                            tmp[t] = sycl::exp(s_top_v[t] - gmax) / tot;
                            top_sum += tmp[t];
                        }
                        uint32_t *oi = indices + (size_t)row * top_k;
                        float *ow = weights + (size_t)row * top_k;
                        for (uint32_t t = 0; t < top_k && t < actual_n; ++t) {
                            oi[t] = s_top_i[t];
                            ow[t] = normalize ? (tmp[t] / top_sum) : tmp[t];
                        }
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// High-BW Xe2 Batched MoE Expert W4A16 GEMV (SLM s_A + SLM s_lut + ulong2 16B loads, SGS=16, R=2)
int atlas_intel_moe_expert_gemv(
    void *raw,
    uint64_t a_ptr, uint64_t packed_ptrs_ptr, uint64_t scale_ptrs_ptr,
    uint64_t scale2_vals_ptr, uint64_t c_ptr, uint64_t expert_indices_ptr,
    uint32_t tokens, uint32_t N, uint32_t K, uint32_t top_k, uint32_t input_stride
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || tokens == 0 || top_k == 0) return 0;
    const auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
    const auto *packed_ptrs = reinterpret_cast<const uint64_t *>(packed_ptrs_ptr);
    const auto *scale_ptrs = reinterpret_cast<const uint64_t *>(scale_ptrs_ptr);
    const auto *scale2_vals = reinterpret_cast<const float *>(scale2_vals_ptr);
    auto *C = reinterpret_cast<bf16_t *>(c_ptr);
    const auto *exp_idx = reinterpret_cast<const uint32_t *>(expert_indices_ptr);
    constexpr int SG = 16;
    constexpr int SGS = 16;
    constexpr int R = 2;
    constexpr int WG = SG * SGS;
    constexpr int ROWS_PER_WG = SGS * R;
    const uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const uint32_t k_packed = K >> 1;
    const uint32_t k_groups = K >> 4;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_A(sycl::range<1>(K), cgh);
            sycl::local_accessor<float, 1> s_lut(sycl::range<1>(16), cgh);
            sycl::local_accessor<float, 1> s_fp8(sycl::range<1>(256), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(
                    sycl::range<3>(tokens, top_k, n_wgs * WG),
                    sycl::range<3>(1, 1, WG)
                ),
                [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t tok = it.get_group(0);
                    const uint32_t slot = it.get_group(1);
                    const uint32_t lid = it.get_local_id(2);
                    const uint32_t sg_id = sg.get_group_linear_id();
                    const uint32_t lane = sg.get_local_linear_id();
                    const uint32_t base_row = it.get_group(2) * ROWS_PER_WG + sg_id * R;

                    const uint32_t eid = exp_idx[(size_t)tok * top_k + slot];
                    const uint8_t *Bp = reinterpret_cast<const uint8_t *>(packed_ptrs[eid]);
                    const uint8_t *Bs = reinterpret_cast<const uint8_t *>(scale_ptrs[eid]);
                    const float sc2 = scale2_vals[eid];
                    bf16_t *Co = C + ((size_t)tok * top_k + slot) * N;

                    if (Bp == nullptr) {
                        for (int r = 0; r < R; ++r) {
                            uint32_t row = base_row + r;
                            if (lane == 0 && row < N) Co[row] = f32_to_bf16(0.0f);
                        }
                        return;
                    }

                    const bf16_t *inp = (input_stride > 0)
                        ? (A + ((size_t)tok * top_k + slot) * input_stride)
                        : (A + (size_t)tok * K);

                    if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                    for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                    for (uint32_t k = lid; k < K; k += WG) s_A[k] = bf16_to_f32(inp[k]);
                    sycl::group_barrier(it.get_group());

                    float acc[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

                    for (uint32_t g = lane * 2; g < k_groups; g += SG * 2) {
                        uint32_t k0 = g * 16;
                        float a_lo[16], a_hi[16];
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            a_lo[j] = s_A[k0 + j];
                            a_hi[j] = s_A[k0 + 16 + j];
                        }
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            uint32_t row = base_row + r;
                            if (row >= N) continue;
                            const uint8_t *rp = Bp + (size_t)row * k_packed + (size_t)g * 8;
                            const uint8_t *rs = Bs + (size_t)row * k_groups + g;
                            sycl::ulong2 packed = *reinterpret_cast<const sycl::ulong2 *>(rp);
                            uint64_t p0 = packed.x();
                            uint64_t p1 = packed.y();
                            float sc0 = s_fp8[rs[0]];
                            float sc1 = s_fp8[rs[1]];
                            float d0 = 0.0f, d1 = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                uint32_t b0 = (p0 >> (b * 8)) & 0xFFu;
                                uint32_t b1 = (p1 >> (b * 8)) & 0xFFu;
                                d0 += s_lut[b0 & 0xFu] * a_lo[b * 2] + s_lut[(b0 >> 4) & 0xFu] * a_lo[b * 2 + 1];
                                d1 += s_lut[b1 & 0xFu] * a_hi[b * 2] + s_lut[(b1 >> 4) & 0xFu] * a_hi[b * 2 + 1];
                            }
                            acc[r] += d0 * sc0 + d1 * sc1;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        uint32_t row = base_row + r;
                        float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0 && row < N) Co[row] = f32_to_bf16(sum * sc2);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_moe_weighted_sum(
    void *raw,
    uint64_t out_ptr, uint64_t expert_out_ptr, uint64_t expert_weights_ptr,
    uint32_t hidden, uint32_t top_k
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || hidden == 0) return 0;
    auto *out = reinterpret_cast<bf16_t *>(out_ptr);
    const auto *eo = reinterpret_cast<const bf16_t *>(expert_out_ptr);
    const auto *ew = reinterpret_cast<const float *>(expert_weights_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (hidden + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t j = it.get_global_id(0);
                    if (j >= hidden) return;
                    float acc = 0.0f;
                    for (uint32_t e = 0; e < top_k; ++e) acc += ew[e] * bf16_to_f32(eo[(size_t)e * hidden + j]);
                    out[j] = f32_to_bf16(acc);
                });
        });
        return 0;
    } catch (...) { return -3; }
}


// Fused Routed + Shared NVFP4 Gate+Up GEMV (reads A into SLM once for BOTH gate & up!)
// Handles T=1 decode, batch2, batch3, and prefill (num_tokens >= 1).
// Uses ctx->moe_uniq_* pre-allocated in atlas_intel_init (zero lazy alloc mid-capture).
static inline bool ensure_moe_dedup(AtlasIntelCtx *c) {
    return c && c->moe_uniq_num && c->moe_uniq_eid && c->moe_uniq_cnt && c->moe_uniq_routes;
}

static void launch_moe_dedup(AtlasIntelCtx *c, const uint32_t *exp_idx, uint32_t num_tokens, uint32_t top_k) {
    uint32_t total_routes = num_tokens * top_k;
    uint32_t *u_num = c->moe_uniq_num;
    uint32_t *u_eid = c->moe_uniq_eid;
    uint32_t *u_cnt = c->moe_uniq_cnt;
    uint32_t *u_rts = c->moe_uniq_routes;
    c->q.submit([&](sycl::handler &h) {
        auto s_map = sycl::local_accessor<uint32_t, 1>(512, h);
        h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            uint32_t lid = it.get_local_id(0);
            for (uint32_t i = lid; i < 512; i += 16) s_map[i] = 0xFFFFFFFFu;
            sycl::group_barrier(it.get_group());
            if (lid == 0) {
                uint32_t U = 0;
                for (uint32_t r = 0; r < total_routes; ++r) {
                    uint32_t tok = r / top_k;
                    uint32_t slot = r % top_k;
                    uint32_t eid = exp_idx[r];
                    uint32_t u = (eid < 512u) ? s_map[eid] : 0xFFFFFFFFu;
                    if (u == 0xFFFFFFFFu) {
                        u = U++;
                        if (eid < 512u) s_map[eid] = u;
                        u_eid[u] = eid;
                        u_cnt[u] = 0;
                    }
                    uint32_t k = u_cnt[u]++;
                    if (k < 16u) u_rts[u * 16u + k] = (tok << 8) | slot;
                }
                *u_num = U;
            }
        });
    });
}

int atlas_intel_moe_expert_gate_up_shared(
    void *raw,
    uint64_t a_ptr,
    uint64_t g_pp_ptr, uint64_t g_sp_ptr, uint64_t g_s2_ptr, uint64_t g_out_ptr,
    uint64_t u_pp_ptr, uint64_t u_sp_ptr, uint64_t u_s2_ptr, uint64_t u_out_ptr,
    uint64_t exp_idx_ptr,
    uint64_t sh_gp_ptr, uint64_t sh_gs_ptr, float sh_gs2, uint64_t sh_gout_ptr,
    uint64_t sh_up_ptr, uint64_t sh_us_ptr, float sh_us2, uint64_t sh_uout_ptr,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_tokens
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *g_pp = reinterpret_cast<const uint64_t *>(g_pp_ptr);
        auto *g_sp = reinterpret_cast<const uint64_t *>(g_sp_ptr);
        auto *g_s2 = reinterpret_cast<const float *>(g_s2_ptr);
        auto *g_out = reinterpret_cast<bf16_t *>(g_out_ptr);
        auto *u_pp = reinterpret_cast<const uint64_t *>(u_pp_ptr);
        auto *u_sp = reinterpret_cast<const uint64_t *>(u_sp_ptr);
        auto *u_s2 = reinterpret_cast<const float *>(u_s2_ptr);
        auto *u_out = reinterpret_cast<bf16_t *>(u_out_ptr);
        auto *exp_idx = reinterpret_cast<const uint32_t *>(exp_idx_ptr);
        const bool has_shared = (sh_gp_ptr != 0 && sh_gout_ptr != 0);
        const uint32_t total_slots = top_k + (has_shared ? 1u : 0u);
        if (num_tokens > 1 && num_tokens <= 16 && top_k <= 16 && (K & 31u) == 0 && ensure_moe_dedup(c)) {
            // Unique-expert grouped L1-cached path: reads each active routed expert & shared expert ONCE across all tokens!
            launch_moe_dedup(c, exp_idx, num_tokens, top_k);
            uint32_t *u_num = c->moe_uniq_num;
            uint32_t *u_eid = c->moe_uniq_eid;
            uint32_t *u_cnt = c->moe_uniq_cnt;
            uint32_t *u_rts = c->moe_uniq_routes;
            const uint32_t max_groups = num_tokens * top_k + (has_shared ? 1u : 0u);
            constexpr uint32_t SG = 16;
            constexpr uint32_t SGS = 8;
            constexpr uint32_t WG = SG * SGS;
            uint32_t n_wgs = (N + SGS - 1) / SGS;
            uint32_t k_packed = K >> 1;
            uint32_t k_groups = K >> 4;
            uint32_t k_bf4 = K >> 3;
            c->q.submit([&](sycl::handler &h) {
                auto s_lut = sycl::local_accessor<float, 1>(16, h);
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
                h.parallel_for(
                    sycl::nd_range<2>({max_groups, n_wgs * WG}, {1, WG}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t grp = it.get_group(0);
                        bool is_shared = (has_shared && grp == 0);
                        uint32_t u = is_shared ? 0u : (has_shared ? (grp - 1u) : grp);
                        if (!is_shared && u >= *u_num) return;
                        uint32_t lid = it.get_local_id(1);
                        if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                        for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                        sycl::group_barrier(it.get_group());
                        auto sg = it.get_sub_group();
                        uint32_t row = it.get_group(1) * SGS + sg.get_group_linear_id();
                        if (row >= N) return;
                        uint32_t lane = sg.get_local_linear_id();

                        const uint8_t *gp, *gs, *up, *us;
                        float gs2, us2;
                        uint32_t cnt;
                        if (is_shared) {
                            gp = reinterpret_cast<const uint8_t *>(sh_gp_ptr);
                            gs = reinterpret_cast<const uint8_t *>(sh_gs_ptr);
                            gs2 = sh_gs2;
                            up = reinterpret_cast<const uint8_t *>(sh_up_ptr);
                            us = reinterpret_cast<const uint8_t *>(sh_us_ptr);
                            us2 = sh_us2;
                            cnt = num_tokens;
                        } else {
                            uint32_t eid = u_eid[u];
                            gp = reinterpret_cast<const uint8_t *>(g_pp[eid]);
                            gs = reinterpret_cast<const uint8_t *>(g_sp[eid]);
                            gs2 = g_s2[eid];
                            up = reinterpret_cast<const uint8_t *>(u_pp[eid]);
                            us = reinterpret_cast<const uint8_t *>(u_sp[eid]);
                            us2 = u_s2[eid];
                            cnt = u_cnt[u];
                        }
                        const uint8_t *gpr = gp + (size_t)row * k_packed;
                        const uint8_t *gsr = gs + (size_t)row * k_groups;
                        const uint8_t *upr = up + (size_t)row * k_packed;
                        const uint8_t *usr = us + (size_t)row * k_groups;
                        const sycl::uint4 *A4 = reinterpret_cast<const sycl::uint4 *>(A);

                        if (cnt == 1u && !is_shared) {
                            uint32_t r0 = u_rts[u * 16u];
                            uint32_t t0 = r0 >> 8, sl0 = r0 & 0xFFu;
                            float ag0 = 0.0f, au0 = 0.0f;
                            for (uint32_t g = lane * 2u; g < k_groups; g += SG * 2u) {
                                sycl::ulong2 pg = *reinterpret_cast<const sycl::ulong2 *>(gpr + (size_t)g * 8);
                                sycl::ulong2 pu = *reinterpret_cast<const sycl::ulong2 *>(upr + (size_t)g * 8);
                                float sg0 = s_fp8[gsr[g]], sg1 = s_fp8[gsr[g + 1]];
                                float su0 = s_fp8[usr[g]], su1 = s_fp8[usr[g + 1]];
                                uint64_t pg0 = pg.x(), pg1 = pg.y(), pu0 = pu.x(), pu1 = pu.y();
                                uint32_t ak = g << 1;
                                sycl::uint4 v0 = A4[(size_t)t0*k_bf4 + ak];
                                sycl::uint4 v1 = A4[(size_t)t0*k_bf4 + ak + 1];
                                sycl::uint4 v2 = A4[(size_t)t0*k_bf4 + ak + 2];
                                sycl::uint4 v3 = A4[(size_t)t0*k_bf4 + ak + 3];
                                const bf16_t *p0 = reinterpret_cast<const bf16_t *>(&v0);
                                const bf16_t *p1 = reinterpret_cast<const bf16_t *>(&v1);
                                const bf16_t *p2 = reinterpret_cast<const bf16_t *>(&v2);
                                const bf16_t *p3 = reinterpret_cast<const bf16_t *>(&v3);
                                float dg0=0,dg1=0,du0=0,du1=0;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    float a0=bf16_to_f32(p0[b*2]), a1=bf16_to_f32(p0[b*2+1]);
                                    float a2=bf16_to_f32(p2[b*2]), a3=bf16_to_f32(p2[b*2+1]);
                                    uint32_t bg0=(pg0>>(b*8))&0xFFu, bg1=(pg1>>(b*8))&0xFFu;
                                    uint32_t bu0=(pu0>>(b*8))&0xFFu, bu1=(pu1>>(b*8))&0xFFu;
                                    dg0 += s_lut[bg0&15]*a0 + s_lut[(bg0>>4)&15]*a1;
                                    dg1 += s_lut[bg1&15]*a2 + s_lut[(bg1>>4)&15]*a3;
                                    du0 += s_lut[bu0&15]*a0 + s_lut[(bu0>>4)&15]*a1;
                                    du1 += s_lut[bu1&15]*a2 + s_lut[(bu1>>4)&15]*a3;
                                }
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    float a0=bf16_to_f32(p1[b*2]), a1=bf16_to_f32(p1[b*2+1]);
                                    float a2=bf16_to_f32(p3[b*2]), a3=bf16_to_f32(p3[b*2+1]);
                                    uint32_t bg0=(pg0>>((b+4)*8))&0xFFu, bg1=(pg1>>((b+4)*8))&0xFFu;
                                    uint32_t bu0=(pu0>>((b+4)*8))&0xFFu, bu1=(pu1>>((b+4)*8))&0xFFu;
                                    dg0 += s_lut[bg0&15]*a0 + s_lut[(bg0>>4)&15]*a1;
                                    dg1 += s_lut[bg1&15]*a2 + s_lut[(bg1>>4)&15]*a3;
                                    du0 += s_lut[bu0&15]*a0 + s_lut[(bu0>>4)&15]*a1;
                                    du1 += s_lut[bu1&15]*a2 + s_lut[(bu1>>4)&15]*a3;
                                }
                                ag0 += dg0*sg0 + dg1*sg1;
                                au0 += du0*su0 + du1*su1;
                            }
                            float sg_v = sycl::reduce_over_group(sg, ag0, sycl::plus<float>());
                            float su_v = sycl::reduce_over_group(sg, au0, sycl::plus<float>());
                            if (lane == 0) {
                                g_out[((size_t)t0 * top_k + sl0) * N + row] = f32_to_bf16(sg_v * gs2);
                                u_out[((size_t)t0 * top_k + sl0) * N + row] = f32_to_bf16(su_v * us2);
                            }
                            return;
                        }
                        for (uint32_t c0 = 0; c0 < cnt; c0 += 4u) {
                            uint32_t cb = (cnt - c0 < 4u) ? (cnt - c0) : 4u;
                            uint32_t r0 = is_shared ? (c0 << 8) : u_rts[u * 16u + c0];
                            uint32_t r1 = (cb > 1) ? (is_shared ? ((c0 + 1u) << 8) : u_rts[u * 16u + c0 + 1u]) : r0;
                            uint32_t r2 = (cb > 2) ? (is_shared ? ((c0 + 2u) << 8) : u_rts[u * 16u + c0 + 2u]) : r0;
                            uint32_t r3 = (cb > 3) ? (is_shared ? ((c0 + 3u) << 8) : u_rts[u * 16u + c0 + 3u]) : r0;
                            uint32_t t0 = r0 >> 8, t1 = r1 >> 8, t2 = r2 >> 8, t3 = r3 >> 8;

                            float ag0=0,ag1=0,ag2=0,ag3=0, au0=0,au1=0,au2=0,au3=0;
                            for (uint32_t g = lane * 2u; g < k_groups; g += SG * 2u) {
                                sycl::ulong2 pg = *reinterpret_cast<const sycl::ulong2 *>(gpr + (size_t)g * 8);
                                sycl::ulong2 pu = *reinterpret_cast<const sycl::ulong2 *>(upr + (size_t)g * 8);
                                float sg0 = s_fp8[gsr[g]], sg1 = s_fp8[gsr[g + 1]];
                                float su0 = s_fp8[usr[g]], su1 = s_fp8[usr[g + 1]];
                                uint64_t pg0 = pg.x(), pg1 = pg.y(), pu0 = pu.x(), pu1 = pu.y();
                                uint32_t ak = g << 1; // 16 elems/g = 2 uint4s
                                #define DO_GU(AG, AU, TOK) do { \
                                    sycl::uint4 v0 = A4[(size_t)(TOK)*k_bf4 + ak]; \
                                    sycl::uint4 v1 = A4[(size_t)(TOK)*k_bf4 + ak + 1]; \
                                    sycl::uint4 v2 = A4[(size_t)(TOK)*k_bf4 + ak + 2]; \
                                    sycl::uint4 v3 = A4[(size_t)(TOK)*k_bf4 + ak + 3]; \
                                    const bf16_t *p0 = reinterpret_cast<const bf16_t *>(&v0); \
                                    const bf16_t *p1 = reinterpret_cast<const bf16_t *>(&v1); \
                                    const bf16_t *p2 = reinterpret_cast<const bf16_t *>(&v2); \
                                    const bf16_t *p3 = reinterpret_cast<const bf16_t *>(&v3); \
                                    float dg0=0,dg1=0,du0=0,du1=0; \
                                    for (int b = 0; b < 4; ++b) { \
                                        float a0=bf16_to_f32(p0[b*2]), a1=bf16_to_f32(p0[b*2+1]); \
                                        float a2=bf16_to_f32(p2[b*2]), a3=bf16_to_f32(p2[b*2+1]); \
                                        uint32_t bg0=(pg0>>(b*8))&0xFFu, bg1=(pg1>>(b*8))&0xFFu; \
                                        uint32_t bu0=(pu0>>(b*8))&0xFFu, bu1=(pu1>>(b*8))&0xFFu; \
                                        dg0 += s_lut[bg0&15]*a0 + s_lut[(bg0>>4)&15]*a1; \
                                        dg1 += s_lut[bg1&15]*a2 + s_lut[(bg1>>4)&15]*a3; \
                                        du0 += s_lut[bu0&15]*a0 + s_lut[(bu0>>4)&15]*a1; \
                                        du1 += s_lut[bu1&15]*a2 + s_lut[(bu1>>4)&15]*a3; \
                                    } \
                                    for (int b = 0; b < 4; ++b) { \
                                        float a0=bf16_to_f32(p1[b*2]), a1=bf16_to_f32(p1[b*2+1]); \
                                        float a2=bf16_to_f32(p3[b*2]), a3=bf16_to_f32(p3[b*2+1]); \
                                        uint32_t bg0=(pg0>>((b+4)*8))&0xFFu, bg1=(pg1>>((b+4)*8))&0xFFu; \
                                        uint32_t bu0=(pu0>>((b+4)*8))&0xFFu, bu1=(pu1>>((b+4)*8))&0xFFu; \
                                        dg0 += s_lut[bg0&15]*a0 + s_lut[(bg0>>4)&15]*a1; \
                                        dg1 += s_lut[bg1&15]*a2 + s_lut[(bg1>>4)&15]*a3; \
                                        du0 += s_lut[bu0&15]*a0 + s_lut[(bu0>>4)&15]*a1; \
                                        du1 += s_lut[bu1&15]*a2 + s_lut[(bu1>>4)&15]*a3; \
                                    } \
                                    (AG) += dg0*sg0 + dg1*sg1; \
                                    (AU) += du0*su0 + du1*su1; \
                                } while(0)
                                DO_GU(ag0, au0, t0);
                                if (cb > 1) DO_GU(ag1, au1, t1);
                                if (cb > 2) DO_GU(ag2, au2, t2);
                                if (cb > 3) DO_GU(ag3, au3, t3);
                                #undef DO_GU
                            }
                            #define WR_GU(AG, AU, RT) do { \
                                float sg_v = sycl::reduce_over_group(sg, (AG), sycl::plus<float>()); \
                                float su_v = sycl::reduce_over_group(sg, (AU), sycl::plus<float>()); \
                                if (lane == 0) { \
                                    uint32_t tk = (RT) >> 8, sl = (RT) & 0xFFu; \
                                    bf16_t *go = is_shared ? (reinterpret_cast<bf16_t *>(sh_gout_ptr) + (size_t)tk * N) : (g_out + ((size_t)tk * top_k + sl) * N); \
                                    bf16_t *uo = is_shared ? (reinterpret_cast<bf16_t *>(sh_uout_ptr) + (size_t)tk * N) : (u_out + ((size_t)tk * top_k + sl) * N); \
                                    go[row] = f32_to_bf16(sg_v * gs2); \
                                    uo[row] = f32_to_bf16(su_v * us2); \
                                } \
                            } while(0)
                            WR_GU(ag0, au0, r0);
                            if (cb > 1) WR_GU(ag1, au1, r1);
                            if (cb > 2) WR_GU(ag2, au2, r2);
                            if (cb > 3) WR_GU(ag3, au3, r3);
                            #undef WR_GU
                        }
                    });
            });
            return 0;
        }
        constexpr uint32_t SG = 16;
        constexpr uint32_t SGS = 8; // 128 threads per WG -> 64 WGs x 9 slots = 576 WGs across 32 Xe-cores!
        constexpr uint32_t WG = SG * SGS;
        uint32_t n_wgs = (N + SGS - 1) / SGS;
        uint32_t k_packed = K >> 1;
        uint32_t k_groups = K >> 4;
        c->q.submit([&](sycl::handler &h) {
            auto s_A = sycl::local_accessor<float, 1>(K, h);
            auto s_lut = sycl::local_accessor<float, 1>(16, h);
            auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
            h.parallel_for(
                sycl::nd_range<3>({num_tokens, total_slots, n_wgs * WG}, {1, 1, WG}),
                [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    uint32_t tok = it.get_group(0);
                    uint32_t slot = it.get_group(1);
                    uint32_t lid = it.get_local_id(2);
                    uint32_t row = it.get_group(2) * SGS + sg.get_group_linear_id();
                    uint32_t lane = sg.get_local_linear_id();
                    if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                    for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                    const bf16_t *arow = A + (size_t)tok * K;
                    for (uint32_t k = lid; k < K; k += WG) s_A[k] = bf16_to_f32(arow[k]);
                    sycl::group_barrier(it.get_group());
                    if (row >= N) return;

                    const uint8_t *gp, *gs, *up, *us;
                    float gs2, us2;
                    bf16_t *go, *uo;
                    if (slot < top_k) {
                        uint32_t eid = exp_idx[(size_t)tok * top_k + slot];
                        gp = reinterpret_cast<const uint8_t *>(g_pp[eid]);
                        gs = reinterpret_cast<const uint8_t *>(g_sp[eid]);
                        gs2 = g_s2[eid];
                        up = reinterpret_cast<const uint8_t *>(u_pp[eid]);
                        us = reinterpret_cast<const uint8_t *>(u_sp[eid]);
                        us2 = u_s2[eid];
                        go = g_out + ((size_t)tok * top_k + slot) * N;
                        uo = u_out + ((size_t)tok * top_k + slot) * N;
                    } else {
                        gp = reinterpret_cast<const uint8_t *>(sh_gp_ptr);
                        gs = reinterpret_cast<const uint8_t *>(sh_gs_ptr);
                        gs2 = sh_gs2;
                        up = reinterpret_cast<const uint8_t *>(sh_up_ptr);
                        us = reinterpret_cast<const uint8_t *>(sh_us_ptr);
                        us2 = sh_us2;
                        go = reinterpret_cast<bf16_t *>(sh_gout_ptr) + (size_t)tok * N;
                        uo = reinterpret_cast<bf16_t *>(sh_uout_ptr) + (size_t)tok * N;
                    }
                    if (!gp || !up) {
                        if (lane == 0) { go[row] = f32_to_bf16(0.0f); uo[row] = f32_to_bf16(0.0f); }
                        return;
                    }
                    const uint8_t *gpr = gp + (size_t)row * k_packed;
                    const uint8_t *gsr = gs + (size_t)row * k_groups;
                    const uint8_t *upr = up + (size_t)row * k_packed;
                    const uint8_t *usr = us + (size_t)row * k_groups;
                    float acc_g = 0.0f, acc_u = 0.0f;
                    for (uint32_t g = lane * 2; g < k_groups; g += SG * 2) {
                        uint32_t k0 = g * 16;
                        sycl::ulong2 pg = *reinterpret_cast<const sycl::ulong2 *>(gpr + (size_t)g * 8);
                        sycl::ulong2 pu = *reinterpret_cast<const sycl::ulong2 *>(upr + (size_t)g * 8);
                        float sg0 = s_fp8[gsr[g]], sg1 = s_fp8[gsr[g + 1]];
                        float su0 = s_fp8[usr[g]], su1 = s_fp8[usr[g + 1]];
                        uint64_t pg0 = pg.x(), pg1 = pg.y(), pu0 = pu.x(), pu1 = pu.y();
                        float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            float a0 = s_A[k0 + b * 2], a1 = s_A[k0 + b * 2 + 1];
                            float a2 = s_A[k0 + 16 + b * 2], a3 = s_A[k0 + 16 + b * 2 + 1];
                            uint32_t bg0 = (pg0 >> (b * 8)) & 0xFFu, bg1 = (pg1 >> (b * 8)) & 0xFFu;
                            uint32_t bu0 = (pu0 >> (b * 8)) & 0xFFu, bu1 = (pu1 >> (b * 8)) & 0xFFu;
                            dg0 += s_lut[bg0 & 0xFu] * a0 + s_lut[(bg0 >> 4) & 0xFu] * a1;
                            dg1 += s_lut[bg1 & 0xFu] * a2 + s_lut[(bg1 >> 4) & 0xFu] * a3;
                            du0 += s_lut[bu0 & 0xFu] * a0 + s_lut[(bu0 >> 4) & 0xFu] * a1;
                            du1 += s_lut[bu1 & 0xFu] * a2 + s_lut[(bu1 >> 4) & 0xFu] * a3;
                        }
                        acc_g += dg0 * sg0 + dg1 * sg1;
                        acc_u += du0 * su0 + du1 * su1;
                    }
                    float sum_g = sycl::reduce_over_group(sg, acc_g, sycl::plus<float>());
                    float sum_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());
                    if (lane == 0) {
                        go[row] = f32_to_bf16(sum_g * gs2);
                        uo[row] = f32_to_bf16(sum_u * us2);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// Fused SiLU(gate)*up + Down NVFP4 GEMV (routed + optional shared expert)
int atlas_intel_moe_expert_silu_down_shared(
    void *raw,
    uint64_t g_in_ptr, uint64_t u_in_ptr,
    uint64_t pp_ptr, uint64_t sp_ptr, uint64_t s2_ptr, uint64_t c_ptr, uint64_t exp_idx_ptr,
    uint64_t sh_gin_ptr, uint64_t sh_uin_ptr,
    uint64_t sh_dp_ptr, uint64_t sh_ds_ptr, float sh_ds2, uint64_t sh_dout_ptr,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_tokens
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *gin = reinterpret_cast<const bf16_t *>(g_in_ptr);
        auto *uin = reinterpret_cast<const bf16_t *>(u_in_ptr);
        auto *pp = reinterpret_cast<const uint64_t *>(pp_ptr);
        auto *sp = reinterpret_cast<const uint64_t *>(sp_ptr);
        auto *s2 = reinterpret_cast<const float *>(s2_ptr);
        auto *C = reinterpret_cast<bf16_t *>(c_ptr);
        auto *exp_idx = reinterpret_cast<const uint32_t *>(exp_idx_ptr);
        const bool has_shared = (sh_dp_ptr != 0 && sh_dout_ptr != 0);
        const uint32_t total_slots = top_k + (has_shared ? 1u : 0u);
        if (num_tokens > 1 && num_tokens <= 16 && top_k <= 16 && (K & 31u) == 0 && K <= 1024 && ensure_moe_dedup(c)) {
            // Reuses g_moe_dedup populated by gate_up_shared! R=2 (32 rows/WG), K_PAD=K+16 (zero SLM bank conflict!), cnt==1 fast path!
            uint32_t *u_num = c->moe_uniq_num;
            uint32_t *u_eid = c->moe_uniq_eid;
            uint32_t *u_cnt = c->moe_uniq_cnt;
            uint32_t *u_rts = c->moe_uniq_routes;
            const uint32_t max_groups = num_tokens * top_k + (has_shared ? 1u : 0u);
            constexpr uint32_t SG = 16;
            constexpr uint32_t SGS = 16;
            constexpr uint32_t R = 2; // 32 rows/WG -> 64 WGs/expert (same high-BW geometry as AR!)
            constexpr uint32_t WG = SG * SGS;
            constexpr uint32_t ROWS_PER_WG = SGS * R;
            uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
            uint32_t k_packed = K >> 1;
            uint32_t k_groups = K >> 4;
            uint32_t k_pad = K + 16u;
            c->q.submit([&](sycl::handler &h) {
                auto s_A = sycl::local_accessor<float, 1>(4 * k_pad, h);
                auto s_lut = sycl::local_accessor<float, 1>(16, h);
                auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
                h.parallel_for(
                    sycl::nd_range<2>({max_groups, n_wgs * WG}, {1, WG}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t grp = it.get_group(0);
                        bool is_shared = (has_shared && grp == 0);
                        uint32_t u = is_shared ? 0u : (has_shared ? (grp - 1u) : grp);
                        if (!is_shared && u >= *u_num) return;
                        uint32_t lid = it.get_local_id(1);
                        if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                        for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                        auto sg = it.get_sub_group();
                        uint32_t base_row = it.get_group(1) * ROWS_PER_WG + sg.get_group_linear_id() * R;
                        uint32_t lane = sg.get_local_linear_id();

                        const uint8_t *dp, *ds;
                        float ds2;
                        uint32_t cnt;
                        if (is_shared) {
                            dp = reinterpret_cast<const uint8_t *>(sh_dp_ptr);
                            ds = reinterpret_cast<const uint8_t *>(sh_ds_ptr);
                            ds2 = sh_ds2;
                            cnt = num_tokens;
                        } else {
                            uint32_t eid = u_eid[u];
                            dp = reinterpret_cast<const uint8_t *>(pp[eid]);
                            ds = reinterpret_cast<const uint8_t *>(sp[eid]);
                            ds2 = s2[eid];
                            cnt = u_cnt[u];
                        }

                        if (cnt == 1u && !is_shared) {
                            uint32_t rt = u_rts[u * 16u];
                            uint32_t tk = rt >> 8, sl = rt & 0xFFu;
                            const bf16_t *gr = gin + ((size_t)tk * top_k + sl) * K;
                            const bf16_t *ur = uin + ((size_t)tk * top_k + sl) * K;
                            for (uint32_t k = lid; k < K; k += WG) {
                                s_A[k] = fast_silu(bf16_to_f32(gr[k])) * bf16_to_f32(ur[k]);
                            }
                            sycl::group_barrier(it.get_group());
                            float acc0 = 0.0f, acc1 = 0.0f;
                            uint32_t r0 = base_row, r1 = base_row + 1u;
                            for (uint32_t g = lane * 2u; g < k_groups; g += SG * 2u) {
                                uint32_t k0 = g * 16u;
                                if (r0 < N) {
                                    sycl::ulong2 pk = *reinterpret_cast<const sycl::ulong2 *>(dp + (size_t)r0 * k_packed + (size_t)g * 8);
                                    float sc0 = s_fp8[ds[(size_t)r0 * k_groups + g]];
                                    float sc1 = s_fp8[ds[(size_t)r0 * k_groups + g + 1]];
                                    uint64_t p0 = pk.x(), p1 = pk.y();
                                    float d0 = 0.0f, d1 = 0.0f;
                                    #pragma unroll
                                    for (int b = 0; b < 8; ++b) {
                                        uint32_t b0 = (p0 >> (b * 8)) & 0xFFu, b1 = (p1 >> (b * 8)) & 0xFFu;
                                        d0 += s_lut[b0 & 15] * s_A[k0 + b * 2] + s_lut[(b0 >> 4) & 15] * s_A[k0 + b * 2 + 1];
                                        d1 += s_lut[b1 & 15] * s_A[k0 + 16 + b * 2] + s_lut[(b1 >> 4) & 15] * s_A[k0 + 16 + b * 2 + 1];
                                    }
                                    acc0 += d0 * sc0 + d1 * sc1;
                                }
                                if (r1 < N) {
                                    sycl::ulong2 pk = *reinterpret_cast<const sycl::ulong2 *>(dp + (size_t)r1 * k_packed + (size_t)g * 8);
                                    float sc0 = s_fp8[ds[(size_t)r1 * k_groups + g]];
                                    float sc1 = s_fp8[ds[(size_t)r1 * k_groups + g + 1]];
                                    uint64_t p0 = pk.x(), p1 = pk.y();
                                    float d0 = 0.0f, d1 = 0.0f;
                                    #pragma unroll
                                    for (int b = 0; b < 8; ++b) {
                                        uint32_t b0 = (p0 >> (b * 8)) & 0xFFu, b1 = (p1 >> (b * 8)) & 0xFFu;
                                        d0 += s_lut[b0 & 15] * s_A[k0 + b * 2] + s_lut[(b0 >> 4) & 15] * s_A[k0 + b * 2 + 1];
                                        d1 += s_lut[b1 & 15] * s_A[k0 + 16 + b * 2] + s_lut[(b1 >> 4) & 15] * s_A[k0 + 16 + b * 2 + 1];
                                    }
                                    acc1 += d0 * sc0 + d1 * sc1;
                                }
                            }
                            bf16_t *co = C + ((size_t)tk * top_k + sl) * N;
                            float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                            float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                            if (lane == 0) {
                                if (r0 < N) co[r0] = f32_to_bf16(s0 * ds2);
                                if (r1 < N) co[r1] = f32_to_bf16(s1 * ds2);
                            }
                            return;
                        }

                        for (uint32_t c0 = 0; c0 < cnt; c0 += 4u) {
                            uint32_t cb = (cnt - c0 < 4u) ? (cnt - c0) : 4u;
                            uint32_t rt0 = is_shared ? (c0 << 8) : u_rts[u * 16u + c0];
                            uint32_t rt1 = (cb > 1) ? (is_shared ? ((c0 + 1u) << 8) : u_rts[u * 16u + c0 + 1u]) : rt0;
                            uint32_t rt2 = (cb > 2) ? (is_shared ? ((c0 + 2u) << 8) : u_rts[u * 16u + c0 + 2u]) : rt0;
                            uint32_t rt3 = (cb > 3) ? (is_shared ? ((c0 + 3u) << 8) : u_rts[u * 16u + c0 + 3u]) : rt0;
                            uint32_t rts[4] = {rt0, rt1, rt2, rt3};
                            for (uint32_t ci = 0; ci < cb; ++ci) {
                                uint32_t tk = rts[ci] >> 8, sl = rts[ci] & 0xFFu;
                                const bf16_t *gr = is_shared ? (reinterpret_cast<const bf16_t *>(sh_gin_ptr) + (size_t)tk * K) : (gin + ((size_t)tk * top_k + sl) * K);
                                const bf16_t *ur = is_shared ? (reinterpret_cast<const bf16_t *>(sh_uin_ptr) + (size_t)tk * K) : (uin + ((size_t)tk * top_k + sl) * K);
                                for (uint32_t k = lid; k < K; k += WG) {
                                    s_A[ci * k_pad + k] = fast_silu(bf16_to_f32(gr[k])) * bf16_to_f32(ur[k]);
                                }
                            }
                            sycl::group_barrier(it.get_group());
                            #pragma unroll
                            for (uint32_t r = 0; r < R; ++r) {
                                uint32_t row = base_row + r;
                                if (row >= N) continue;
                                const uint8_t *dpr = dp + (size_t)row * k_packed;
                                const uint8_t *dsr = ds + (size_t)row * k_groups;
                                float a0=0,a1=0,a2=0,a3=0;
                                for (uint32_t g = lane * 2u; g < k_groups; g += SG * 2u) {
                                    sycl::ulong2 pk = *reinterpret_cast<const sycl::ulong2 *>(dpr + (size_t)g * 8);
                                    float sc0 = s_fp8[dsr[g]], sc1 = s_fp8[dsr[g + 1]];
                                    uint64_t p0 = pk.x(), p1 = pk.y();
                                    uint32_t k0 = g * 16u;
                                    #define DO_DN(ACC, CI) do { \
                                        uint32_t base = (CI) * k_pad + k0; \
                                        float d0=0, d1=0; \
                                        for (int b = 0; b < 8; ++b) { \
                                            uint32_t b0=(p0>>(b*8))&0xFFu, b1=(p1>>(b*8))&0xFFu; \
                                            d0 += s_lut[b0&15]*s_A[base+b*2] + s_lut[(b0>>4)&15]*s_A[base+b*2+1]; \
                                            d1 += s_lut[b1&15]*s_A[base+16+b*2] + s_lut[(b1>>4)&15]*s_A[base+16+b*2+1]; \
                                        } \
                                        (ACC) += d0*sc0 + d1*sc1; \
                                    } while(0)
                                    DO_DN(a0, 0);
                                    if (cb > 1) DO_DN(a1, 1);
                                    if (cb > 2) DO_DN(a2, 2);
                                    if (cb > 3) DO_DN(a3, 3);
                                    #undef DO_DN
                                }
                                #define WR_DN(ACC, RT) do { \
                                    float sm = sycl::reduce_over_group(sg, (ACC), sycl::plus<float>()); \
                                    if (lane == 0) { \
                                        uint32_t tk = (RT) >> 8, sl = (RT) & 0xFFu; \
                                        bf16_t *co = is_shared ? (reinterpret_cast<bf16_t *>(sh_dout_ptr) + (size_t)tk * N) : (C + ((size_t)tk * top_k + sl) * N); \
                                        co[row] = f32_to_bf16(sm * ds2); \
                                    } \
                                } while(0)
                                WR_DN(a0, rt0);
                                if (cb > 1) WR_DN(a1, rt1);
                                if (cb > 2) WR_DN(a2, rt2);
                                if (cb > 3) WR_DN(a3, rt3);
                                #undef WR_DN
                            }
                            sycl::group_barrier(it.get_group());
                        }
                    });
            });
            return 0;
        }
        constexpr uint32_t SG = 16;
        constexpr uint32_t SGS = 16;
        constexpr uint32_t R = 2; // 32 rows/WG -> high BW on N=2048, K=512
        constexpr uint32_t WG = SG * SGS;
        constexpr uint32_t ROWS_PER_WG = SGS * R;
        uint32_t n_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
        uint32_t k_packed = K >> 1;
        uint32_t k_groups = K >> 4;
        c->q.submit([&](sycl::handler &h) {
            auto s_A = sycl::local_accessor<float, 1>(K, h);
            auto s_lut = sycl::local_accessor<float, 1>(16, h);
            auto s_fp8 = sycl::local_accessor<float, 1>(256, h);
            h.parallel_for(
                sycl::nd_range<3>({num_tokens, total_slots, n_wgs * WG}, {1, 1, WG}),
                [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    uint32_t tok = it.get_group(0);
                    uint32_t slot = it.get_group(1);
                    uint32_t lid = it.get_local_id(2);
                    uint32_t base_row = it.get_group(2) * ROWS_PER_WG + sg.get_group_linear_id() * R;
                    uint32_t lane = sg.get_local_linear_id();
                    if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                    for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                    const bf16_t *gr = (slot < top_k)
                        ? (gin + ((size_t)tok * top_k + slot) * K)
                        : (reinterpret_cast<const bf16_t *>(sh_gin_ptr) + (size_t)tok * K);
                    const bf16_t *ur = (slot < top_k)
                        ? (uin + ((size_t)tok * top_k + slot) * K)
                        : (reinterpret_cast<const bf16_t *>(sh_uin_ptr) + (size_t)tok * K);
                    for (uint32_t k = lid; k < K; k += WG) {
                        s_A[k] = fast_silu(bf16_to_f32(gr[k])) * bf16_to_f32(ur[k]);
                    }
                    sycl::group_barrier(it.get_group());

                    const uint8_t *dp, *ds;
                    float ds2;
                    bf16_t *co;
                    if (slot < top_k) {
                        uint32_t eid = exp_idx[(size_t)tok * top_k + slot];
                        dp = reinterpret_cast<const uint8_t *>(pp[eid]);
                        ds = reinterpret_cast<const uint8_t *>(sp[eid]);
                        ds2 = s2[eid];
                        co = C + ((size_t)tok * top_k + slot) * N;
                    } else {
                        dp = reinterpret_cast<const uint8_t *>(sh_dp_ptr);
                        ds = reinterpret_cast<const uint8_t *>(sh_ds_ptr);
                        ds2 = sh_ds2;
                        co = reinterpret_cast<bf16_t *>(sh_dout_ptr) + (size_t)tok * N;
                    }
                    if (!dp) {
                        for (uint32_t r = 0; r < R; ++r)
                            if (lane == 0 && base_row + r < N) co[base_row + r] = f32_to_bf16(0.0f);
                        return;
                    }
                    float acc[R] = {0.0f, 0.0f};
                    for (uint32_t g = lane * 2; g < k_groups; g += SG * 2) {
                        uint32_t k0 = g * 16;
                        #pragma unroll
                        for (uint32_t r = 0; r < R; ++r) {
                            uint32_t row = base_row + r;
                            if (row >= N) continue;
                            sycl::ulong2 pk = *reinterpret_cast<const sycl::ulong2 *>(dp + (size_t)row * k_packed + (size_t)g * 8);
                            float sc0 = s_fp8[ds[(size_t)row * k_groups + g]];
                            float sc1 = s_fp8[ds[(size_t)row * k_groups + g + 1]];
                            uint64_t p0 = pk.x(), p1 = pk.y();
                            float d0 = 0.0f, d1 = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                uint32_t b0 = (p0 >> (b * 8)) & 0xFFu, b1 = (p1 >> (b * 8)) & 0xFFu;
                                d0 += s_lut[b0 & 0xFu] * s_A[k0 + b * 2] + s_lut[(b0 >> 4) & 0xFu] * s_A[k0 + b * 2 + 1];
                                d1 += s_lut[b1 & 0xFu] * s_A[k0 + 16 + b * 2] + s_lut[(b1 >> 4) & 0xFu] * s_A[k0 + 16 + b * 2 + 1];
                            }
                            acc[r] += d0 * sc0 + d1 * sc1;
                        }
                    }
                    #pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        uint32_t row = base_row + r;
                        float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0 && row < N) co[row] = f32_to_bf16(sum * ds2);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_moe_weighted_sum_blend_batched(
    void *raw, uint64_t out_ptr, uint64_t eout_ptr, uint64_t ewts_ptr,
    uint64_t sout_ptr, uint64_t inp_ptr, uint64_t gw_ptr,
    uint32_t hidden, uint32_t top_k, uint32_t K, uint32_t num_tokens
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *eout = reinterpret_cast<const bf16_t *>(eout_ptr);
        auto *ewts = reinterpret_cast<const float *>(ewts_ptr);
        auto *sout = reinterpret_cast<const bf16_t *>(sout_ptr);
        auto *inp = reinterpret_cast<const bf16_t *>(inp_ptr);
        auto *gw = reinterpret_cast<const bf16_t *>(gw_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>((size_t)num_tokens * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t t = it.get_group(0), lid = it.get_local_id(0);
                    const bf16_t *ir = inp + (size_t)t * K;
                    float dot = 0.0f;
                    for (uint32_t k = lid; k < K; k += WG) dot += bf16_to_f32(ir[k]) * bf16_to_f32(gw[k]);
                    float alpha = fast_sigmoid(sg16_block_sum(it, dot, smem.get_multi_ptr<sycl::access::decorated::no>().get()));
                    bf16_t *orow = out + (size_t)t * hidden;
                    const bf16_t *srow = sout + (size_t)t * hidden;
                    const float *wr = ewts + (size_t)t * top_k;
                    for (uint32_t j = lid; j < hidden; j += WG) {
                        float acc = alpha * bf16_to_f32(srow[j]);
                        for (uint32_t e = 0; e < top_k; ++e)
                            acc += wr[e] * bf16_to_f32(eout[((size_t)t * top_k + e) * hidden + j]);
                        orow[j] = f32_to_bf16(acc);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

} // extern "C"
