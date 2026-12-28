// SPDX-License-Identifier: AGPL-3.0-only
//
// Intel Xe2 (Arc Pro B70) SYCL ports of Qwen4-35B-A3B (qwen4_exp):
//   - PLE: ple_gate, ple_conv, ple_add_highway
//   - QSA: qsa_block_pool, qsa_qprep, qsa_score
//   - mHC: hc_expand, hc_pre, hc_head, hc_post, hc_pre_stage, hc_pre_down,
//          hc_pre_finish, hc_pre_finish_x4, hc_pre_stage_bf16, hc_silu_scale,
//          hc_pre_mix, hc_transpose_bf16
//
// Compiled AOT for bmg with `-ffp-contract=off` (matching gb10 `--fmad=false`
// and strix-hip `-ffp-contract=off` for exact FP32 parity against
// `atlas_core::qwen4exp_reference`).

#include "intel_common.hpp"
#include <algorithm>

static inline void qsa_rope_pair(
    const float *normed,
    uint32_t d,
    uint32_t rot,
    uint32_t pos,
    float theta,
    float &out_val
) {
    if (d < rot) {
        const uint32_t half = rot >> 1;
        const uint32_t j = (d < half) ? d : (d - half);
        const double inv_freq = std::exp(-2.0 * static_cast<double>(j) / static_cast<double>(rot) * std::log(static_cast<double>(theta)));
        const double angle = static_cast<double>(pos) * inv_freq;
        const double s = std::sin(angle);
        const double c = std::cos(angle);
        const float x1 = normed[j];
        const float x2 = normed[j + half];
        out_val = (d < half) ? (x1 * static_cast<float>(c) - x2 * static_cast<float>(s))
                             : (x2 * static_cast<float>(c) + x1 * static_cast<float>(s));
    } else {
        out_val = normed[d];
    }
}

extern "C" {

// ═════════════════════════════════════════════════════════════════════════════
// 1. PLE (Parameterized Lexical Embedding): ple_gate, ple_conv, ple_add_highway
// ═════════════════════════════════════════════════════════════════════════════

int atlas_intel_ple_gate(
    void *raw,
    uint64_t hidden_ptr, uint64_t key_ptr, uint64_t value_ptr,
    uint64_t norm_q_ptr, uint64_t norm_k_ptr, uint64_t norm_c_ptr,
    uint64_t gated_out_ptr, uint64_t gated_normed_ptr,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t hc, float eps
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *hidden = reinterpret_cast<const float *>(hidden_ptr);
    const auto *key = reinterpret_cast<const bf16_t *>(key_ptr);
    const auto *value = reinterpret_cast<const bf16_t *>(value_ptr);
    const auto *nq_w = reinterpret_cast<const float *>(norm_q_ptr);
    const auto *nk_w = reinterpret_cast<const float *>(norm_k_ptr);
    const auto *nc_w = reinterpret_cast<const float *>(norm_c_ptr);
    auto *g_out = reinterpret_cast<float *>(gated_out_ptr);
    auto *gn_out = reinterpret_cast<float *>(gated_normed_ptr);
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> smem_red(sycl::range<1>(WG / 16), cgh);
            sycl::local_accessor<float, 1> smem_gate(sycl::range<1>(16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t t = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const uint32_t H = hidden_size;
                    const uint32_t hc_dim = hc * H;
                    const float *q = hidden + (size_t)t * hc_dim;
                    const bf16_t *k = key + (size_t)t * hc_dim;
                    const bf16_t *v = value + (size_t)t * H;
                    float *go = g_out + (size_t)t * hc_dim;
                    float *gno = gn_out + (size_t)t * hc_dim;
                    float *red = smem_red.get_multi_ptr<sycl::access::decorated::no>().get();

                    for (uint32_t s = 0; s < hc; ++s) {
                        const float *qs = q + (size_t)s * H;
                        const bf16_t *ks = k + (size_t)s * H;
                        float sq = 0.0f, sk = 0.0f;
                        for (uint32_t d = tid; d < H; d += WG) {
                            float qv = qs[d];
                            float kv = bf16_to_f32(ks[d]);
                            sq += qv * qv;
                            sk += kv * kv;
                        }
                        float rq = sycl::rsqrt(sg16_block_sum(it, sq, red) / static_cast<float>(H) + eps);
                        float rk = sycl::rsqrt(sg16_block_sum(it, sk, red) / static_cast<float>(H) + eps);
                        float dot = 0.0f;
                        for (uint32_t d = tid; d < H; d += WG) {
                            const uint32_t i = s * H + d;
                            float qn = qs[d] * rq * (1.0f + nq_w[i]);
                            float kn = bf16_to_f32(ks[d]) * rk * (1.0f + nk_w[i]);
                            dot += qn * kn;
                        }
                        dot = sg16_block_sum(it, dot, red);
                        if (tid == 0) {
                            float gate = dot * sycl::rsqrt(static_cast<float>(H));
                            float mag = sycl::fabs(gate);
                            if (mag < 1e-6f) mag = 1e-6f;
                            float sgn = (gate > 0.0f) ? 1.0f : ((gate < 0.0f) ? -1.0f : 0.0f);
                            smem_gate[s] = fast_sigmoid(sgn * sycl::sqrt(mag));
                        }
                        sycl::group_barrier(it.get_group());
                    }

                    for (uint32_t i = tid; i < hc_dim; i += WG) {
                        go[i] = smem_gate[i / H] * bf16_to_f32(v[i % H]);
                    }
                    sycl::group_barrier(it.get_group());

                    for (uint32_t s = 0; s < hc; ++s) {
                        float acc = 0.0f;
                        for (uint32_t d = tid; d < H; d += WG) {
                            float xv = go[s * H + d];
                            acc += xv * xv;
                        }
                        float r = sycl::rsqrt(sg16_block_sum(it, acc, red) / static_cast<float>(H) + eps);
                        for (uint32_t d = tid; d < H; d += WG) {
                            const uint32_t i = s * H + d;
                            gno[i] = go[i] * r * (1.0f + nc_w[i]);
                        }
                        sycl::group_barrier(it.get_group());
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_ple_conv(
    void *raw,
    uint64_t x_ptr, uint64_t gated_ptr, uint64_t weight_ptr,
    uint64_t state_ptr, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t channels, uint32_t k_size, uint32_t dilation
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0 || channels == 0) return 0;
    const auto *x = reinterpret_cast<const float *>(x_ptr);
    const auto *gated = reinterpret_cast<const float *>(gated_ptr);
    const auto *weight = reinterpret_cast<const bf16_t *>(weight_ptr);
    auto *state = reinterpret_cast<float *>(state_ptr);
    auto *out = reinterpret_cast<float *>(out_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (channels + WG - 1) / WG;
    const uint32_t state_len = (k_size - 1) * dilation;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t c = it.get_global_id(0);
                    if (c >= channels) return;
                    if (k_size == 4u && dilation == 3u) {
                        const float w0 = bf16_to_f32(weight[(size_t)c * 4u + 0u]);
                        const float w1 = bf16_to_f32(weight[(size_t)c * 4u + 1u]);
                        const float w2 = bf16_to_f32(weight[(size_t)c * 4u + 2u]);
                        const float w3 = bf16_to_f32(weight[(size_t)c * 4u + 3u]);
                        float r0 = state[(size_t)0u * channels + c];
                        float r1 = state[(size_t)1u * channels + c];
                        float r2 = state[(size_t)2u * channels + c];
                        float r3 = state[(size_t)3u * channels + c];
                        float r4 = state[(size_t)4u * channels + c];
                        float r5 = state[(size_t)5u * channels + c];
                        float r6 = state[(size_t)6u * channels + c];
                        float r7 = state[(size_t)7u * channels + c];
                        float r8 = state[(size_t)8u * channels + c];
                        for (uint32_t t = 0; t < num_tokens; ++t) {
                            const size_t idx = (size_t)t * channels + c;
                            const float cur = x[idx];
                            float acc = 0.0f;
                            acc += r0 * w0;
                            acc += r3 * w1;
                            acc += r6 * w2;
                            acc += cur * w3;
                            out[idx] = gated[idx] + fast_silu(acc);
                            r0 = r1; r1 = r2; r2 = r3; r3 = r4;
                            r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
                        }
                        state[(size_t)0u * channels + c] = r0;
                        state[(size_t)1u * channels + c] = r1;
                        state[(size_t)2u * channels + c] = r2;
                        state[(size_t)3u * channels + c] = r3;
                        state[(size_t)4u * channels + c] = r4;
                        state[(size_t)5u * channels + c] = r5;
                        state[(size_t)6u * channels + c] = r6;
                        state[(size_t)7u * channels + c] = r7;
                        state[(size_t)8u * channels + c] = r8;
                        return;
                    }
                    for (uint32_t t = 0; t < num_tokens; ++t) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < k_size; ++j) {
                            const int back = static_cast<int>((k_size - 1 - j) * dilation);
                            const int src = static_cast<int>(t) - back;
                            float xv = 0.0f;
                            if (src >= 0) xv = x[(size_t)src * channels + c];
                            else {
                                const int si = static_cast<int>(state_len) + src;
                                if (si >= 0) xv = state[(size_t)si * channels + c];
                            }
                            acc += xv * bf16_to_f32(weight[(size_t)c * k_size + j]);
                        }
                        out[(size_t)t * channels + c] = gated[(size_t)t * channels + c] + fast_silu(acc);
                    }
                    float carry[16];
                    for (uint32_t i = 0; i < state_len; ++i) {
                        const int gi = static_cast<int>(num_tokens + i);
                        const int xi = gi - static_cast<int>(state_len);
                        carry[i] = (xi >= 0) ? x[(size_t)xi * channels + c] : state[(size_t)gi * channels + c];
                    }
                    for (uint32_t i = 0; i < state_len; ++i) state[(size_t)i * channels + c] = carry[i];
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_ple_add_highway(void *raw, uint64_t ple_out_ptr, uint64_t hidden_ptr, uint32_t n) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n == 0) return 0;
    const auto *p = reinterpret_cast<const float *>(ple_out_ptr);
    auto *hid = reinterpret_cast<float *>(hidden_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (n + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t i = it.get_global_id(0);
                    if (i < n) hid[i] += p[i];
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. QSA Indexer: qsa_block_pool, qsa_qprep, qsa_score
// ═════════════════════════════════════════════════════════════════════════════

int atlas_intel_qsa_block_pool(
    void *raw,
    uint64_t raw_keys_ptr, uint64_t k_norm_w_ptr, uint64_t block_keys_ptr,
    uint32_t first_block, uint32_t n_new, uint32_t ratio, uint32_t hd,
    uint32_t rot, float theta, float eps
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n_new == 0) return 0;
    const auto *rk = reinterpret_cast<const bf16_t *>(raw_keys_ptr);
    const auto *kw = reinterpret_cast<const bf16_t *>(k_norm_w_ptr);
    auto *bk = reinterpret_cast<bf16_t *>(block_keys_ptr);
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> stage(sycl::range<1>(hd), cgh);
            sycl::local_accessor<float, 1> red(sycl::range<1>(32), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_new * hd), sycl::range<1>(hd)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t b = first_block + it.get_group(0);
                    const uint32_t d = it.get_local_id(0);
                    float v = 0.0f;
                    for (uint32_t r = 0; r < ratio; ++r) {
                        v += bf16_to_f32(rk[(size_t)(b * ratio + r) * hd + d]);
                    }
                    v /= static_cast<float>(ratio);
                    float sq = sg16_block_sum(it, v * v, red.get_multi_ptr<sycl::access::decorated::no>().get());
                    float rms = sycl::rsqrt(sq / static_cast<float>(hd) + eps);
                    stage[d] = v * rms * (1.0f + bf16_to_f32(kw[d]));
                    sycl::group_barrier(it.get_group());
                    float rv = 0.0f;
                    qsa_rope_pair(stage.get_multi_ptr<sycl::access::decorated::no>().get(), d, rot, b * ratio, theta, rv);
                    bk[(size_t)b * hd + d] = f32_to_bf16(rv);
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_qsa_qprep(
    void *raw,
    uint64_t q_in_ptr, uint64_t q_norm_w_ptr, uint64_t q_out_ptr,
    uint32_t n_heads, uint32_t hd, uint32_t rot, uint32_t pos, float theta, float eps
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n_heads == 0) return 0;
    const auto *qi = reinterpret_cast<const bf16_t *>(q_in_ptr);
    const auto *qw = reinterpret_cast<const bf16_t *>(q_norm_w_ptr);
    auto *qo = reinterpret_cast<float *>(q_out_ptr);
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> stage(sycl::range<1>(hd), cgh);
            sycl::local_accessor<float, 1> red(sycl::range<1>(32), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_heads * hd), sycl::range<1>(hd)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t head = it.get_group(0);
                    const uint32_t d = it.get_local_id(0);
                    const float x = bf16_to_f32(qi[(size_t)head * hd + d]);
                    float sq = sg16_block_sum(it, x * x, red.get_multi_ptr<sycl::access::decorated::no>().get());
                    float rms = sycl::rsqrt(sq / static_cast<float>(hd) + eps);
                    stage[d] = x * rms * (1.0f + bf16_to_f32(qw[d]));
                    sycl::group_barrier(it.get_group());
                    float rv = 0.0f;
                    qsa_rope_pair(stage.get_multi_ptr<sycl::access::decorated::no>().get(), d, rot, pos, theta, rv);
                    qo[(size_t)head * hd + d] = rv;
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_qsa_score(
    void *raw,
    uint64_t q_ptr, uint64_t bk_ptr, uint64_t scores_ptr,
    uint32_t n_blocks, uint32_t n_heads, uint32_t hd
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n_blocks == 0) return 0;
    const auto *q = reinterpret_cast<const float *>(q_ptr);
    const auto *bk = reinterpret_cast<const bf16_t *>(bk_ptr);
    auto *scores = reinterpret_cast<float *>(scores_ptr);
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(32), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_blocks * hd), sycl::range<1>(hd)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t b = it.get_group(0);
                    const uint32_t d = it.get_local_id(0);
                    const float k = bf16_to_f32(bk[(size_t)b * hd + d]);
                    float acc = 0.0f;
                    for (uint32_t head = 0; head < n_heads; ++head) {
                        float dot = sg16_block_sum(it, q[(size_t)head * hd + d] * k,
                                                   red.get_multi_ptr<sycl::access::decorated::no>().get());
                        if (d == 0) acc += sycl::fmax(dot, 0.0f);
                    }
                    if (d == 0) scores[b] = acc * sycl::rsqrt(static_cast<float>(hd));
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// ═════════════════════════════════════════════════════════════════════════════
// 3. mHC (Low-Rank Hyper-Connection): expand, pre, head, post, split, prefill
// ═════════════════════════════════════════════════════════════════════════════

int atlas_intel_hc_expand(
    void *raw, uint64_t hidden_ptr, uint64_t streams_ptr,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t hc_mult
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *x = reinterpret_cast<const bf16_t *>(hidden_ptr);
    auto *s = reinterpret_cast<float *>(streams_ptr);
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t t = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const bf16_t *xt = x + (size_t)t * hidden_size;
                    float *st = s + (size_t)t * hc_mult * hidden_size;
                    for (uint32_t d = tid; d < hidden_size; d += WG) {
                        float v = bf16_to_f32(xt[d]);
                        for (uint32_t i = 0; i < hc_mult; ++i) st[i * hidden_size + d] = v;
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_hc_post(
    void *raw, uint64_t block_out_ptr, uint64_t res_ptr, uint64_t inj_ptr,
    uint64_t out_ptr, uint32_t num_tokens, uint32_t hidden_size, uint32_t hc_mult
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *x = reinterpret_cast<const bf16_t *>(block_out_ptr);
    const auto *res = reinterpret_cast<const float *>(res_ptr);
    const auto *inj = reinterpret_cast<const float *>(inj_ptr);
    auto *out = reinterpret_cast<float *>(out_ptr);
    constexpr uint32_t WG = 128;
    const uint32_t d_wgs = (hidden_size + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(num_tokens, d_wgs * WG), sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) {
                    const uint32_t t = it.get_group(0);
                    const uint32_t d = it.get_global_id(1);
                    if (d >= hidden_size) return;
                    const bf16_t *xt = x + (size_t)t * hidden_size;
                    const float *rt = res + (size_t)t * hc_mult * hidden_size;
                    const float *wt = inj + (size_t)t * hc_mult;
                    float *ot = out + (size_t)t * hc_mult * hidden_size;
                    float xd = bf16_to_f32(xt[d]);
                    for (uint32_t s = 0; s < hc_mult; ++s) {
                        ot[s * hidden_size + d] = rt[s * hidden_size + d] + xd * wt[s];
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Fused collapse for hc_pre (inject_w != 0) and hc_head (inject_w == 0)
int atlas_intel_hc_collapse(
    void *raw,
    uint64_t streams_ptr, uint64_t hc_norm_w_ptr,
    uint64_t down_w_ptr, uint64_t up_w_ptr, uint64_t inject_w_ptr,
    uint64_t y_out_ptr, uint64_t inj_out_ptr,
    uint32_t num_tokens, uint32_t H, uint32_t hc, uint32_t rank, float eps
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *streams = reinterpret_cast<const float *>(streams_ptr);
    const auto *hc_norm_w = reinterpret_cast<const float *>(hc_norm_w_ptr);
    const auto *down_w = reinterpret_cast<const bf16_t *>(down_w_ptr);
    const auto *up_w = reinterpret_cast<const bf16_t *>(up_w_ptr);
    const auto *inject_w = reinterpret_cast<const bf16_t *>(inject_w_ptr);
    auto *y_out = reinterpret_cast<bf16_t *>(y_out_ptr);
    auto *inj_out = reinterpret_cast<float *>(inj_out_ptr);
    constexpr uint32_t WG = 512; // 32 subgroup-16s per workgroup
    const uint32_t hc_dim = hc * H;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            // Fits comfortably in Xe2 128 KB SLM (4*2560*4 + 320*4 = 42.2 KB)
            sycl::local_accessor<float, 1> smem_normed(sycl::range<1>(hc_dim), cgh);
            sycl::local_accessor<float, 1> smem_low(sycl::range<1>(rank), cgh);
            sycl::local_accessor<float, 1> smem_rms(sycl::range<1>(16), cgh);
            sycl::local_accessor<float, 1> smem_red(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t t = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const uint32_t lane = sg.get_local_linear_id();
                    const uint32_t sg_id = sg.get_group_linear_id();
                    const uint32_t sg_cnt = sg.get_group_linear_range();
                    const float *x = streams + (size_t)t * hc_dim;
                    float *red = smem_red.get_multi_ptr<sycl::access::decorated::no>().get();

                    for (uint32_t s2 = 0; s2 < hc; ++s2) {
                        const float *xs = x + (size_t)s2 * H;
                        float acc = 0.0f;
                        for (uint32_t d = tid; d < H; d += WG) {
                            float v = xs[d];
                            acc += v * v;
                        }
                        float tot = sg16_block_sum(it, acc, red);
                        if (tid == 0) smem_rms[s2] = sycl::rsqrt(tot / static_cast<float>(H) + eps);
                        sycl::group_barrier(it.get_group());
                    }

                    for (uint32_t i = tid; i < hc_dim; i += WG) {
                        smem_normed[i] = x[i] * smem_rms[i / H] * (1.0f + hc_norm_w[i]);
                    }
                    sycl::group_barrier(it.get_group());

                    const float inv_hc = 1.0f / static_cast<float>(hc);
                    for (uint32_t r = sg_id; r < rank; r += sg_cnt) {
                        const bf16_t *row = down_w + (size_t)r * hc_dim;
                        float acc = 0.0f;
                        for (uint32_t i = lane; i < hc_dim; i += 16) {
                            acc += bf16_to_f32(row[i]) * smem_normed[i];
                        }
                        float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) smem_low[r] = fast_silu(tot * inv_hc);
                    }
                    sycl::group_barrier(it.get_group());

                    bf16_t *y = y_out + (size_t)t * H;
                    for (uint32_t d = tid; d < H; d += WG) {
                        float mixed = 0.0f;
                        for (uint32_t s2 = 0; s2 < hc; ++s2) {
                            const uint32_t i = s2 * H + d;
                            float acc = 0.0f;
                            for (uint32_t r = 0; r < rank; ++r) {
                                acc += bf16_to_f32(up_w[(size_t)r * hc_dim + i]) * smem_low[r];
                            }
                            mixed += fast_sigmoid(acc) * smem_normed[i];
                        }
                        y[d] = f32_to_bf16(mixed * inv_hc);
                    }

                    if (inject_w != nullptr) {
                        sycl::group_barrier(it.get_group());
                        for (uint32_t s2 = sg_id; s2 < hc; s2 += sg_cnt) {
                            const bf16_t *row = inject_w + (size_t)s2 * hc_dim;
                            float acc = 0.0f;
                            for (uint32_t i = lane; i < hc_dim; i += 16) {
                                acc += bf16_to_f32(row[i]) * smem_normed[i];
                            }
                            float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                            if (lane == 0) inj_out[(size_t)t * hc + s2] = 2.0f * fast_sigmoid(tot * inv_hc);
                        }
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Split stage 1 (FP32 normed_out) or prefill stage (BF16 normed_out)
// Wave 5A: 1 WG per (token, stream) with float4 vectorized loads -> 4x parallelism, 1 barrier!
int atlas_intel_hc_pre_stage(
    void *raw, uint64_t streams_ptr, uint64_t hc_norm_w_ptr, uint64_t normed_out_ptr,
    uint32_t num_tokens, uint32_t H, uint32_t hc, float eps, int bf16_out
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *streams = reinterpret_cast<const float *>(streams_ptr);
    const auto *hc_norm_w = reinterpret_cast<const float *>(hc_norm_w_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t hc_dim = hc * H;
    const bool vec4 = ((H & 3u) == 0);
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> smem_red(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * hc * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t grp = it.get_group(0);
                    const uint32_t t = grp / hc;
                    const uint32_t s2 = grp % hc;
                    const uint32_t tid = it.get_local_id(0);
                    const size_t base = (size_t)t * hc_dim + (size_t)s2 * H;
                    const float *xs = streams + base;
                    const float *ws = hc_norm_w + (size_t)s2 * H;
                    float *red = smem_red.get_multi_ptr<sycl::access::decorated::no>().get();
                    float acc = 0.0f;
                    if (vec4) {
                        const uint32_t H4 = H >> 2;
                        const sycl::float4 *x4 = reinterpret_cast<const sycl::float4 *>(xs);
                        for (uint32_t d = tid; d < H4; d += WG) {
                            sycl::float4 v = x4[d];
                            acc += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                        }
                    } else {
                        for (uint32_t d = tid; d < H; d += WG) acc += xs[d] * xs[d];
                    }
                    float tot = sg16_block_sum(it, acc, red);
                    float rms = sycl::rsqrt(tot / static_cast<float>(H) + eps);
                    if (bf16_out) {
                        auto *out = reinterpret_cast<bf16_t *>(normed_out_ptr) + base;
                        for (uint32_t d = tid; d < H; d += WG) {
                            out[d] = f32_to_bf16(xs[d] * rms * (1.0f + ws[d]));
                        }
                    } else if (vec4) {
                        const uint32_t H4 = H >> 2;
                        const sycl::float4 *x4 = reinterpret_cast<const sycl::float4 *>(xs);
                        const sycl::float4 *w4 = reinterpret_cast<const sycl::float4 *>(ws);
                        sycl::float4 *o4 = reinterpret_cast<sycl::float4 *>(
                            reinterpret_cast<float *>(normed_out_ptr) + base);
                        for (uint32_t d = tid; d < H4; d += WG) {
                            sycl::float4 xv = x4[d];
                            sycl::float4 wv = w4[d];
                            o4[d] = sycl::float4(
                                xv.x() * rms * (1.0f + wv.x()),
                                xv.y() * rms * (1.0f + wv.y()),
                                xv.z() * rms * (1.0f + wv.z()),
                                xv.w() * rms * (1.0f + wv.w()));
                        }
                    } else {
                        auto *out = reinterpret_cast<float *>(normed_out_ptr) + base;
                        for (uint32_t d = tid; d < H; d += WG) {
                            out[d] = xs[d] * rms * (1.0f + ws[d]);
                        }
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Split stage 2: low[t, r] = silu(dot(down_w[r], normed[t]) / hc) — 1 subgroup-16 per (t, r)!
int atlas_intel_hc_pre_down(
    void *raw, uint64_t normed_ptr, uint64_t down_w_ptr, uint64_t low_out_ptr,
    uint32_t H, uint32_t hc, uint32_t rank, uint32_t num_tokens
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *normed = reinterpret_cast<const float *>(normed_ptr);
    const auto *down_w = reinterpret_cast<const bf16_t *>(down_w_ptr);
    auto *low_out = reinterpret_cast<float *>(low_out_ptr);
    const uint32_t hc_dim = hc * H;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const bool vec8 = ((hc_dim & 7u) == 0);
    try {
        if (num_tokens == 1 && vec8 && hc_dim <= 16384) {
            // Zero-SLM high-occupancy T=1 decode: 64 WGs x 64 threads (4 rows/WG, 2 WGs/Xe-core, L1/L2 cached normed!)
            constexpr uint32_t SG = 16;
            constexpr uint32_t SGS = 4;
            constexpr uint32_t WG = SG * SGS; // 64 threads
            const uint32_t n_wgs = (rank + SGS - 1) / SGS;
            const uint32_t k_vec = hc_dim >> 3;
            h->q.submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto sg = it.get_sub_group();
                        const uint32_t r = it.get_group(0) * SGS + sg.get_group_linear_id();
                        if (r >= rank) return;
                        const uint32_t lane = sg.get_local_linear_id();
                        const sycl::uint4 *dw = reinterpret_cast<const sycl::uint4 *>(down_w + (size_t)r * hc_dim);
                        const sycl::float4 *nx4 = reinterpret_cast<const sycl::float4 *>(normed);
                        float acc = 0.0f;
                        #pragma unroll 4
                        for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                            sycl::uint4 v = dw[kv];
                            const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&v);
                            sycl::float4 x0 = nx4[kv * 2];
                            sycl::float4 x1 = nx4[kv * 2 + 1];
                            acc += bf16_to_f32(b8[0]) * x0.x() + bf16_to_f32(b8[1]) * x0.y()
                                 + bf16_to_f32(b8[2]) * x0.z() + bf16_to_f32(b8[3]) * x0.w()
                                 + bf16_to_f32(b8[4]) * x1.x() + bf16_to_f32(b8[5]) * x1.y()
                                 + bf16_to_f32(b8[6]) * x1.z() + bf16_to_f32(b8[7]) * x1.w();
                        }
                        float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) low_out[r] = fast_silu(tot * inv_hc);
                    });
            });
            return 0;
        }
        if (vec8) {
            // Zero-spill multi-token path: 1 WG-row per token, L2 caches the 4 MB down_w across all tokens!
            constexpr uint32_t SG = 16;
            constexpr uint32_t SGS = 4;
            constexpr uint32_t WG = SG * SGS;
            const uint32_t n_wgs = (rank + SGS - 1) / SGS;
            const uint32_t k_vec = hc_dim >> 3;
            h->q.submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<2>({num_tokens, n_wgs * WG}, {1, WG}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        const uint32_t t = it.get_group(0);
                        auto sg = it.get_sub_group();
                        const uint32_t r = it.get_group(1) * SGS + sg.get_group_linear_id();
                        if (r >= rank) return;
                        const uint32_t lane = sg.get_local_linear_id();
                        const sycl::uint4 *dw = reinterpret_cast<const sycl::uint4 *>(down_w + (size_t)r * hc_dim);
                        const sycl::float4 *nx4 = reinterpret_cast<const sycl::float4 *>(normed + (size_t)t * hc_dim);
                        float acc = 0.0f;
                        #pragma unroll 4
                        for (uint32_t kv = lane; kv < k_vec; kv += SG) {
                            sycl::uint4 v = dw[kv];
                            const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&v);
                            sycl::float4 x0 = nx4[kv * 2u];
                            sycl::float4 x1 = nx4[kv * 2u + 1u];
                            acc += bf16_to_f32(b8[0]) * x0.x() + bf16_to_f32(b8[1]) * x0.y()
                                 + bf16_to_f32(b8[2]) * x0.z() + bf16_to_f32(b8[3]) * x0.w()
                                 + bf16_to_f32(b8[4]) * x1.x() + bf16_to_f32(b8[5]) * x1.y()
                                 + bf16_to_f32(b8[6]) * x1.z() + bf16_to_f32(b8[7]) * x1.w();
                        }
                        float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) low_out[(size_t)t * rank + r] = fast_silu(tot * inv_hc);
                    });
            });
            return 0;
        }
        constexpr uint32_t SG = 16;
        constexpr uint32_t SGS = 16;
        constexpr uint32_t WG = SG * SGS;
        const uint32_t total_rows = num_tokens * rank;
        const uint32_t n_wgs = (total_rows + SGS - 1) / SGS;
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t row_id = it.get_group(0) * SGS + sg.get_group_linear_id();
                    if (row_id >= total_rows) return;
                    const uint32_t t = row_id / rank;
                    const uint32_t r = row_id % rank;
                    const uint32_t lane = sg.get_local_linear_id();
                    const float *nx = normed + (size_t)t * hc_dim;
                    const bf16_t *dw = down_w + (size_t)r * hc_dim;
                    float acc = 0.0f;
                    for (uint32_t i = lane; i < hc_dim; i += 16) acc += bf16_to_f32(dw[i]) * nx[i];
                    float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) low_out[(size_t)t * rank + r] = fast_silu(tot * inv_hc);
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Split stage 3: up + sigmoid + mean over streams (+ fused optional injection weights!)
// Wave 5A roofline T=1 decode: 64 WGs x 64 threads (4 subgroups = 4 streams, 32 cols/WG via uint32_t 64B coalesced loads)
// + 4 extra WGs in the SAME launch for inject_w -> eliminates 50x stall + eliminates 2nd kernel launch!
int atlas_intel_hc_pre_finish(
    void *raw,
    uint64_t normed_ptr, uint64_t low_ptr, uint64_t up_w_ptr, uint64_t inject_w_ptr,
    uint64_t y_out_ptr, uint64_t inj_out_ptr,
    uint32_t num_tokens, uint32_t H, uint32_t hc, uint32_t rank
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *normed = reinterpret_cast<const float *>(normed_ptr);
    const auto *low = reinterpret_cast<const float *>(low_ptr);
    const auto *up_w = reinterpret_cast<const bf16_t *>(up_w_ptr);
    const auto *inject_w = reinterpret_cast<const bf16_t *>(inject_w_ptr);
    auto *y_out = reinterpret_cast<bf16_t *>(y_out_ptr);
    auto *inj_out = reinterpret_cast<float *>(inj_out_ptr);
    const uint32_t hc_dim = hc * H;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    try {
        if (num_tokens == 1 && hc == 4 && (H & 63u) == 0 && rank <= 512) {
            // Wave 5B: 32 WGs x 64 threads (1 WG/Xe-core, 4 subgroups = 4 streams, 4 BF16/lane via uint2 = 128B burst/r!)
            // + 4 extra WGs for inject_w in the SAME launch!
            constexpr uint32_t WG = 64;
            const uint32_t d_wgs = H / 64u; // 32 WGs for H=2048 -> 1 WG/Xe-core!
            const uint32_t total_wgs = d_wgs + (inject_w ? 4u : 0u);
            const uint32_t hc_dim_u2 = hc_dim >> 2; // in uint2 (4 bf16) units
            const uint32_t hc_dim_vec8 = hc_dim >> 3;
            h->q.submit([&](sycl::handler &cgh) {
                sycl::local_accessor<float, 1> s_low(sycl::range<1>(rank), cgh);
                sycl::local_accessor<float, 1> s_mix(sycl::range<1>(4 * 64), cgh);
                sycl::local_accessor<float, 1> s_red(sycl::range<1>(4), cgh);
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(total_wgs * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        const uint32_t g = it.get_group(0);
                        const uint32_t lid = it.get_local_id(0);
                        auto sg = it.get_sub_group();
                        const uint32_t sg_id = sg.get_group_linear_id(); // 0..3
                        const uint32_t lane = sg.get_local_linear_id();  // 0..15

                        if (g >= d_wgs) {
                            const uint32_t s2 = g - d_wgs;
                            const sycl::uint4 *rw = reinterpret_cast<const sycl::uint4 *>(inject_w + (size_t)s2 * hc_dim);
                            const sycl::float4 *nx4 = reinterpret_cast<const sycl::float4 *>(normed);
                            float acc = 0.0f;
                            #pragma unroll 4
                            for (uint32_t kv = lid; kv < hc_dim_vec8; kv += WG) {
                                sycl::uint4 v = rw[kv];
                                const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&v);
                                sycl::float4 x0 = nx4[kv * 2];
                                sycl::float4 x1 = nx4[kv * 2 + 1];
                                acc += bf16_to_f32(b8[0]) * x0.x() + bf16_to_f32(b8[1]) * x0.y()
                                     + bf16_to_f32(b8[2]) * x0.z() + bf16_to_f32(b8[3]) * x0.w()
                                     + bf16_to_f32(b8[4]) * x1.x() + bf16_to_f32(b8[5]) * x1.y()
                                     + bf16_to_f32(b8[6]) * x1.z() + bf16_to_f32(b8[7]) * x1.w();
                            }
                            float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                            if (lane == 0) s_red[sg_id] = sg_sum;
                            sycl::group_barrier(it.get_group());
                            if (lid == 0) {
                                float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
                                inj_out[s2] = 2.0f * fast_sigmoid(tot * inv_hc);
                            }
                            return;
                        }

                        for (uint32_t r = lid; r < rank; r += WG) s_low[r] = low[r];
                        sycl::group_barrier(it.get_group());

                        const uint32_t d_base = g * 64u;
                        const uint32_t col_u2 = (sg_id * H + d_base) / 4u + lane;
                        const sycl::uint2 *up2 = reinterpret_cast<const sycl::uint2 *>(up_w) + col_u2;
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        #pragma unroll 8
                        for (uint32_t r = 0; r < rank; ++r) {
                            float lr = s_low[r];
                            sycl::uint2 pk = up2[(size_t)r * hc_dim_u2];
                            const bf16_t *b4 = reinterpret_cast<const bf16_t *>(&pk);
                            a0 += bf16_to_f32(b4[0]) * lr;
                            a1 += bf16_to_f32(b4[1]) * lr;
                            a2 += bf16_to_f32(b4[2]) * lr;
                            a3 += bf16_to_f32(b4[3]) * lr;
                        }
                        const uint32_t i0 = sg_id * H + d_base + lane * 4u;
                        sycl::float4 nxv = *reinterpret_cast<const sycl::float4 *>(normed + i0);
                        uint32_t mo = sg_id * 64u + lane * 4u;
                        s_mix[mo]      = fast_sigmoid(a0) * nxv.x();
                        s_mix[mo + 1u] = fast_sigmoid(a1) * nxv.y();
                        s_mix[mo + 2u] = fast_sigmoid(a2) * nxv.z();
                        s_mix[mo + 3u] = fast_sigmoid(a3) * nxv.w();
                        sycl::group_barrier(it.get_group());

                        // All 64 threads write 1 output col each!
                        float sum = s_mix[lid] + s_mix[64u + lid] + s_mix[128u + lid] + s_mix[192u + lid];
                        y_out[d_base + lid] = f32_to_bf16(sum * inv_hc);
                    });
            });
            return 0;
        }

        // Zero-spill L2-cached multi-token path (hc==4, H%64==0, rank<=512): exact same zero-spill loop as T=1!
        if (num_tokens > 1 && hc == 4 && (H & 63u) == 0 && rank <= 512) {
            constexpr uint32_t WG = 64;
            const uint32_t d_wgs = H / 64u;
            const uint32_t has_inj = (inject_w && inj_out) ? 1u : 0u;
            const uint32_t total_wgs = d_wgs + (has_inj ? 4u : 0u);
            const uint32_t hc_dim_u2 = hc_dim / 4u;
            const uint32_t hc_dim_vec8 = hc_dim / 8u;
            h->q.submit([&](sycl::handler &cgh) {
                sycl::local_accessor<float, 1> s_low(sycl::range<1>(rank), cgh);
                sycl::local_accessor<float, 1> s_mix(sycl::range<1>(4 * 64), cgh);
                sycl::local_accessor<float, 1> s_red(sycl::range<1>(4), cgh);
                cgh.parallel_for(
                    sycl::nd_range<2>({num_tokens, total_wgs * WG}, {1, WG}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        const uint32_t t = it.get_group(0);
                        const uint32_t g = it.get_group(1);
                        const uint32_t lid = it.get_local_id(1);
                        auto sg = it.get_sub_group();
                        const uint32_t sg_id = sg.get_group_linear_id();
                        const uint32_t lane = sg.get_local_linear_id();
                        const float *nx_t = normed + (size_t)t * hc_dim;

                        if (g >= d_wgs) {
                            const uint32_t s2i = g - d_wgs;
                            const sycl::uint4 *rw = reinterpret_cast<const sycl::uint4 *>(inject_w + (size_t)s2i * hc_dim);
                            const sycl::float4 *nx4 = reinterpret_cast<const sycl::float4 *>(nx_t);
                            float acc = 0.0f;
                            #pragma unroll 4
                            for (uint32_t kv = lid; kv < hc_dim_vec8; kv += WG) {
                                sycl::uint4 v = rw[kv];
                                const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&v);
                                sycl::float4 x0 = nx4[kv * 2u], x1 = nx4[kv * 2u + 1u];
                                acc += bf16_to_f32(b8[0])*x0.x() + bf16_to_f32(b8[1])*x0.y()
                                     + bf16_to_f32(b8[2])*x0.z() + bf16_to_f32(b8[3])*x0.w()
                                     + bf16_to_f32(b8[4])*x1.x() + bf16_to_f32(b8[5])*x1.y()
                                     + bf16_to_f32(b8[6])*x1.z() + bf16_to_f32(b8[7])*x1.w();
                            }
                            float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                            if (lane == 0) s_red[sg_id] = sg_sum;
                            sycl::group_barrier(it.get_group());
                            if (lid == 0) {
                                float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
                                inj_out[(size_t)t * 4u + s2i] = 2.0f * fast_sigmoid(tot * inv_hc);
                            }
                            return;
                        }

                        const float *low_t = low + (size_t)t * rank;
                        for (uint32_t r = lid; r < rank; r += WG) s_low[r] = low_t[r];
                        sycl::group_barrier(it.get_group());

                        const uint32_t d_base = g * 64u;
                        const uint32_t col_u2 = (sg_id * H + d_base) / 4u + lane;
                        const sycl::uint2 *up2 = reinterpret_cast<const sycl::uint2 *>(up_w) + col_u2;
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        #pragma unroll 8
                        for (uint32_t r = 0; r < rank; ++r) {
                            float lr = s_low[r];
                            sycl::uint2 pk = up2[(size_t)r * hc_dim_u2];
                            const bf16_t *b4 = reinterpret_cast<const bf16_t *>(&pk);
                            a0 += bf16_to_f32(b4[0]) * lr;
                            a1 += bf16_to_f32(b4[1]) * lr;
                            a2 += bf16_to_f32(b4[2]) * lr;
                            a3 += bf16_to_f32(b4[3]) * lr;
                        }
                        const uint32_t i0 = sg_id * H + d_base + lane * 4u;
                        sycl::float4 nxv = *reinterpret_cast<const sycl::float4 *>(nx_t + i0);
                        uint32_t mo = sg_id * 64u + lane * 4u;
                        s_mix[mo]      = fast_sigmoid(a0) * nxv.x();
                        s_mix[mo + 1u] = fast_sigmoid(a1) * nxv.y();
                        s_mix[mo + 2u] = fast_sigmoid(a2) * nxv.z();
                        s_mix[mo + 3u] = fast_sigmoid(a3) * nxv.w();
                        sycl::group_barrier(it.get_group());

                        float sum = s_mix[lid] + s_mix[64u + lid] + s_mix[128u + lid] + s_mix[192u + lid];
                        y_out[(size_t)t * H + d_base + lid] = f32_to_bf16(sum * inv_hc);
                    });
            });
            return 0;
        }

        // General fallback (num_tokens > 1 or non-standard geometry)
        constexpr uint32_t WG = 128;
        const uint32_t d_wgs = (H + WG - 1) / WG;
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_low(sycl::range<1>(rank), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(num_tokens, d_wgs * WG), sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t t = it.get_group(0);
                    const uint32_t lid = it.get_local_id(1);
                    const uint32_t d = it.get_group(1) * WG + lid;
                    const float *lt = low + (size_t)t * rank;
                    for (uint32_t r = lid; r < rank; r += WG) s_low[r] = lt[r];
                    sycl::group_barrier(it.get_group());
                    if (d < H) {
                        const float *nx = normed + (size_t)t * hc_dim;
                        float mixed = 0.0f;
                        for (uint32_t s2 = 0; s2 < hc; ++s2) {
                            const uint32_t i = s2 * H + d;
                            float acc = 0.0f;
                            for (uint32_t r = 0; r < rank; ++r) {
                                acc += bf16_to_f32(up_w[(size_t)r * hc_dim + i]) * s_low[r];
                            }
                            mixed += fast_sigmoid(acc) * nx[i];
                        }
                        y_out[(size_t)t * H + d] = f32_to_bf16(mixed * inv_hc);
                    }
                });
        });
        if (inject_w != nullptr) {
            constexpr uint32_t IWG = 16;
            h->q.submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(num_tokens, hc * IWG), sycl::range<2>(1, IWG)),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto sg = it.get_sub_group();
                        const uint32_t t = it.get_group(0);
                        const uint32_t s2 = it.get_group(1);
                        const uint32_t lane = sg.get_local_linear_id();
                        const float *nx = normed + (size_t)t * hc_dim;
                        const bf16_t *row = inject_w + (size_t)s2 * hc_dim;
                        float acc = 0.0f;
                        for (uint32_t i = lane; i < hc_dim; i += 16) acc += bf16_to_f32(row[i]) * nx[i];
                        float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) inj_out[(size_t)t * hc + s2] = 2.0f * fast_sigmoid(tot * inv_hc);
                    });
            });
        }
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_hc_silu_scale(void *raw, uint64_t data_ptr, uint32_t n, float scale) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n == 0) return 0;
    auto *d = reinterpret_cast<bf16_t *>(data_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (n + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t i = it.get_global_id(0);
                    if (i < n) d[i] = f32_to_bf16(fast_silu(bf16_to_f32(d[i]) * scale));
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_hc_pre_mix(
    void *raw,
    uint64_t normed_ptr, uint64_t up_pre_ptr, uint64_t inj_pre_ptr,
    uint64_t y_out_ptr, uint64_t inj_out_ptr,
    uint32_t num_tokens, uint32_t H, uint32_t hc, float inv_hc
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *normed = reinterpret_cast<const bf16_t *>(normed_ptr);
    const auto *up_pre = reinterpret_cast<const bf16_t *>(up_pre_ptr);
    const auto *inj_pre = reinterpret_cast<const bf16_t *>(inj_pre_ptr);
    auto *y_out = reinterpret_cast<bf16_t *>(y_out_ptr);
    auto *inj_out = reinterpret_cast<float *>(inj_out_ptr);
    const uint32_t hc_dim = hc * H;
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t t = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const bf16_t *nx = normed + (size_t)t * hc_dim;
                    const bf16_t *up = up_pre + (size_t)t * hc_dim;
                    bf16_t *yo = y_out + (size_t)t * H;
                    for (uint32_t d = tid; d < H; d += WG) {
                        float mixed = 0.0f;
                        for (uint32_t s = 0; s < hc; ++s) {
                            const uint32_t i = s * H + d;
                            mixed += fast_sigmoid(bf16_to_f32(up[i])) * bf16_to_f32(nx[i]);
                        }
                        yo[d] = f32_to_bf16(mixed * inv_hc);
                    }
                    if (inj_pre != nullptr && tid < hc) {
                        inj_out[(size_t)t * hc + tid] = 2.0f * fast_sigmoid(bf16_to_f32(inj_pre[(size_t)t * hc + tid]) * inv_hc);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_hc_transpose_bf16(void *raw, uint64_t src_ptr, uint64_t dst_ptr, uint32_t rows, uint32_t cols) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || rows == 0 || cols == 0) return 0;
    const auto *src = reinterpret_cast<const bf16_t *>(src_ptr);
    auto *dst = reinterpret_cast<bf16_t *>(dst_ptr);
    const uint32_t total = rows * cols;
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (total + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t idx = it.get_global_id(0);
                    if (idx >= total) return;
                    const uint32_t r = idx / cols;
                    const uint32_t c = idx % cols;
                    dst[(size_t)c * rows + r] = src[idx];
                });
        });
        return 0;
    } catch (...) { return -3; }
}

} // extern "C"
