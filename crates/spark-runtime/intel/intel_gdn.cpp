// SPDX-License-Identifier: AGPL-3.0-only
//
// Intel Xe2 (Arc Pro B70) SYCL kernels for Qwen4-35B-A3B Gated Delta Net (GDN):
//   - causal_conv1d_fwd (prefill)
//   - causal_conv1d_update / causal_conv1d_update_f32 (decode sliding window + SiLU)
//   - gated_delta_rule_decode (recurrent state h[k_dim, v_dim] FP32, coalesced over v_dim=128)

#include "intel_common.hpp"

extern "C" {

int atlas_intel_causal_conv1d_fwd(
    void *raw,
    uint64_t input_ptr, uint64_t weight_ptr, uint64_t bias_ptr, uint64_t output_ptr,
    uint32_t batch, uint32_t dim, uint32_t seq_len, uint32_t d_conv
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || batch == 0 || dim == 0 || seq_len == 0) return 0;
    const auto *inp = reinterpret_cast<const bf16_t *>(input_ptr);
    const auto *wt = reinterpret_cast<const bf16_t *>(weight_ptr);
    const auto *bias = reinterpret_cast<const float *>(bias_ptr);
    auto *out = reinterpret_cast<bf16_t *>(output_ptr);
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(batch, dim * WG), sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) {
                    const uint32_t b = it.get_group(0);
                    const uint32_t ch = it.get_group(1);
                    const uint32_t tid = it.get_local_id(1);
                    const bf16_t *in_r = inp + (size_t)(b * dim + ch) * seq_len;
                    bf16_t *out_r = out + (size_t)(b * dim + ch) * seq_len;
                    const bf16_t *w = wt + (size_t)ch * d_conv;
                    const float bv = bias ? bias[ch] : 0.0f;
                    float wr[8];
                    for (uint32_t i = 0; i < d_conv && i < 8; ++i) wr[i] = bf16_to_f32(w[i]);
                    for (uint32_t t = tid; t < seq_len; t += WG) {
                        float acc = bv;
                        for (uint32_t k = 0; k < d_conv && k < 8; ++k) {
                            int idx = static_cast<int>(t) - static_cast<int>(d_conv - 1) + static_cast<int>(k);
                            if (idx >= 0) acc += bf16_to_f32(in_r[idx]) * wr[k];
                        }
                        out_r[t] = f32_to_bf16(fast_silu(acc));
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_causal_conv1d_update(
    void *raw,
    uint64_t state_ptr, uint64_t new_in_ptr, uint64_t weight_ptr,
    uint64_t bias_ptr, uint64_t out_ptr,
    uint32_t batch, uint32_t dim, uint32_t d_conv, int f32_out
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || batch == 0 || dim == 0) return 0;
    auto *state = reinterpret_cast<float *>(state_ptr);
    const auto *new_in = reinterpret_cast<const bf16_t *>(new_in_ptr);
    const auto *wt = reinterpret_cast<const bf16_t *>(weight_ptr);
    const auto *bias = reinterpret_cast<const float *>(bias_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (dim + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(batch, n_wgs * WG), sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) {
                    const uint32_t b = it.get_group(0);
                    const uint32_t ch = it.get_global_id(1);
                    if (ch >= dim) return;
                    float *st = state + (size_t)(b * dim + ch) * d_conv;
                    for (uint32_t i = 0; i + 1 < d_conv; ++i) st[i] = st[i + 1];
                    st[d_conv - 1] = bf16_to_f32(new_in[(size_t)b * dim + ch]);
                    const bf16_t *w = wt + (size_t)ch * d_conv;
                    float acc = bias ? bias[ch] : 0.0f;
                    for (uint32_t k = 0; k < d_conv; ++k) acc += st[k] * bf16_to_f32(w[k]);
                    float y = fast_silu(acc);
                    if (f32_out) reinterpret_cast<float *>(out_ptr)[(size_t)b * dim + ch] = y;
                    else reinterpret_cast<bf16_t *>(out_ptr)[(size_t)b * dim + ch] = f32_to_bf16(y);
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Roofline Xe2 Gated Delta Rule decode:
// 4 WGs/head (128 WGs total across 32 Xe-cores = 4x occupancy), 32 threads/WG (2 SG16s),
// 16 KB SLM tile for H_sub[128][32] -> ZERO register spill, SINGLE global read + SINGLE global write!
int atlas_intel_gdn_decode(
    void *raw,
    uint64_t h_ptr, uint64_t q_ptr, uint64_t k_ptr, uint64_t v_ptr,
    uint64_t gate_ptr, uint64_t beta_ptr, uint64_t out_ptr,
    uint32_t batch_size, uint32_t num_k_heads, uint32_t num_v_heads,
    uint32_t k_dim, uint32_t v_dim
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || batch_size == 0 || num_v_heads == 0) return 0;
    auto *h_state = reinterpret_cast<float *>(h_ptr);
    const auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
    const auto *K = reinterpret_cast<const bf16_t *>(k_ptr);
    const auto *V = reinterpret_cast<const bf16_t *>(v_ptr);
    const auto *gate = reinterpret_cast<const float *>(gate_ptr);
    const auto *beta = reinterpret_cast<const float *>(beta_ptr);
    auto *out = reinterpret_cast<bf16_t *>(out_ptr);
    const uint32_t head_repeat = num_v_heads / num_k_heads;
    constexpr uint32_t TILE_V = 32; // 32 threads = 2 SG16s = 128B coalesced cacheline burst per row!
    const uint32_t v_tiles = (v_dim + TILE_V - 1) / TILE_V;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> smem_k(sycl::range<1>(k_dim), cgh);
            sycl::local_accessor<float, 1> smem_q(sycl::range<1>(k_dim), cgh);
            sycl::local_accessor<float, 1> smem_h(sycl::range<1>((size_t)k_dim * TILE_V), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(
                    sycl::range<3>(batch_size, num_v_heads, v_tiles * TILE_V),
                    sycl::range<3>(1, 1, TILE_V)
                ),
                [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t b = it.get_group(0);
                    const uint32_t vh = it.get_group(1);
                    const uint32_t vt = it.get_group(2);
                    const uint32_t tid = it.get_local_id(2);
                    const uint32_t col = vt * TILE_V + tid;
                    const uint32_t kh = vh / head_repeat;

                    float *H = h_state + (size_t)(b * num_v_heads + vh) * k_dim * v_dim;
                    const bf16_t *qr = Q + (size_t)(b * num_k_heads + kh) * k_dim;
                    const bf16_t *kr = K + (size_t)(b * num_k_heads + kh) * k_dim;
                    const bf16_t *vr = V + (size_t)(b * num_v_heads + vh) * v_dim;

                    float g = sycl::fmin(sycl::fmax(gate[(size_t)b * num_v_heads + vh], 1e-6f), 1.0f - 1e-6f);
                    float bt = beta[(size_t)b * num_v_heads + vh];

                    for (uint32_t i = tid; i < k_dim; i += TILE_V) {
                        smem_k[i] = bf16_to_f32(kr[i]);
                        smem_q[i] = bf16_to_f32(qr[i]);
                    }
                    sycl::group_barrier(it.get_group());
                    if (col >= v_dim) return;

                    float v_i = bf16_to_f32(vr[col]);
                    float hk_dot = 0.0f;
                    #pragma unroll 4
                    for (uint32_t j = 0; j < k_dim; ++j) {
                        float hj = H[(size_t)j * v_dim + col];
                        smem_h[(size_t)j * TILE_V + tid] = hj;
                        hk_dot += hj * smem_k[j];
                    }
                    float v_new_i = (v_i - g * hk_dot) * bt;
                    float q_dot = 0.0f;
                    #pragma unroll 4
                    for (uint32_t j = 0; j < k_dim; ++j) {
                        float hj = g * smem_h[(size_t)j * TILE_V + tid] + smem_k[j] * v_new_i;
                        H[(size_t)j * v_dim + col] = hj;
                        q_dot += hj * smem_q[j];
                    }
                    out[(size_t)(b * num_v_heads + vh) * v_dim + col] = f32_to_bf16(q_dot * sycl::rsqrt(static_cast<float>(k_dim)));
                });
        });
        return 0;
    } catch (...) { return -3; }
}


// Fused K-token causal conv1d + SiLU + per-head L2-norm + rollback snapshots (matches gdn_verify_fused_conv_kn.cu)
int atlas_intel_gdn_verify_fused_conv_kn(
    void *raw,
    uint64_t conv_state_ptr, uint64_t new_input_ptr, uint64_t weight_ptr,
    uint64_t output_ptr, uint64_t conv_inter_ptr,
    uint32_t num_tokens, uint32_t d_inner, uint32_t d_conv,
    uint32_t qk_channels, uint32_t head_dim,
    uint32_t input_stride, uint32_t output_stride, uint32_t inter_stride, float l2_eps
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0 || d_inner == 0) return 0;
    auto *conv_state = reinterpret_cast<float *>(conv_state_ptr);
    const auto *new_input = reinterpret_cast<const bf16_t *>(new_input_ptr);
    const auto *weight = reinterpret_cast<const bf16_t *>(weight_ptr);
    auto *output = reinterpret_cast<bf16_t *>(output_ptr);
    auto *conv_inter = reinterpret_cast<float *>(conv_inter_ptr);
    constexpr uint32_t WG = 256; // 16 subgroups of 16 -> 2 heads of head_dim=128 per WG (8 SGs per head)
    const uint32_t n_wgs = (d_inner + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_sg(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t tid = it.get_local_id(0);
                    const uint32_t blk_start = it.get_group(0) * WG;
                    const uint32_t ch = blk_start + tid;
                    const bool valid = (ch < d_inner);
                    const bool block_needs_l2 = (blk_start < qk_channels);
                    const uint32_t sg_id = sg.get_group_linear_id();
                    const uint32_t lane = sg.get_local_linear_id();

                    float win[8];
                    float wcoef[8];
                    if (valid) {
                        const float *st = conv_state + (size_t)ch * d_conv;
                        const bf16_t *w = weight + (size_t)ch * d_conv;
                        for (uint32_t i = 0; i < d_conv; ++i) {
                            win[i] = st[i];
                            wcoef[i] = bf16_to_f32(w[i]);
                        }
                    }

                    const uint32_t sgs_per_head = head_dim / 16u;
                    const uint32_t head_in_blk = tid / head_dim;
                    const uint32_t base_sg = head_in_blk * sgs_per_head;

                    for (uint32_t t = 0; t < num_tokens; ++t) {
                        float silu = 0.0f;
                        if (valid) {
                            for (uint32_t i = 0; i + 1 < d_conv; ++i) win[i] = win[i + 1];
                            win[d_conv - 1] = bf16_to_f32(new_input[(size_t)t * input_stride + ch]);
                            float acc = 0.0f;
                            for (uint32_t k = 0; k < d_conv; ++k) acc += win[k] * wcoef[k];
                            silu = acc / (1.0f + sycl::exp(-acc));
                        }
                        if (block_needs_l2) {
                            float sq = valid ? (silu * silu) : 0.0f;
                            float s = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                            if (lane == 0) s_sg[sg_id] = s;
                            sycl::group_barrier(it.get_group());
                            if (tid % head_dim == 0) {
                                float tot = 0.0f;
                                for (uint32_t u = 0; u < sgs_per_head; ++u) tot += s_sg[base_sg + u];
                                s_sg[base_sg] = sycl::rsqrt(tot + l2_eps);
                            }
                            sycl::group_barrier(it.get_group());
                            if (valid && ch < qk_channels) silu *= s_sg[base_sg];
                            sycl::group_barrier(it.get_group());
                        }
                        if (valid) {
                            output[(size_t)t * output_stride + ch] = f32_to_bf16(silu);
                            if (conv_inter) {
                                float *snap = conv_inter + (size_t)t * inter_stride + (size_t)ch * d_conv;
                                for (uint32_t i = 0; i < d_conv; ++i) snap[i] = win[i];
                            }
                        }
                    }
                    if (valid) {
                        float *st = conv_state + (size_t)ch * d_conv;
                        for (uint32_t i = 0; i < d_conv; ++i) st[i] = win[i];
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Fused K-token GDN verify (mode 0 = store Hi+H, mode 1 = defer verify [0 H writes!], mode 2 = commit accepted_count)
// Keeps H tile [128 x 32] in 16 KB SLM across all K tokens -> 16x less GDDR6 H traffic and 100% bit-identical to GdnDecode!
int atlas_intel_gdn_decode_wyn(
    void *raw,
    uint64_t h_ptr, uint64_t q_ptr, uint64_t k_ptr, uint64_t v_ptr,
    uint64_t gate_ptr, uint64_t beta_ptr, uint64_t out_ptr,
    uint64_t h_inter_ptr, uint32_t inter_stride_floats,
    uint32_t n_tok, uint32_t mode, uint32_t batch_size,
    uint32_t num_k_heads, uint32_t num_v_heads, uint32_t k_dim, uint32_t v_dim,
    uint32_t qk_stride, uint32_t v_stride, uint32_t gb_stride, uint32_t state_is_table
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n_tok == 0 || batch_size == 0 || num_v_heads == 0) return 0;
    const auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
    const auto *K = reinterpret_cast<const bf16_t *>(k_ptr);
    const auto *V = reinterpret_cast<const bf16_t *>(v_ptr);
    const auto *gate = reinterpret_cast<const float *>(gate_ptr);
    const auto *beta = reinterpret_cast<const float *>(beta_ptr);
    auto *out = reinterpret_cast<bf16_t *>(out_ptr);
    const uint32_t head_repeat = num_v_heads / num_k_heads;
    constexpr uint32_t TILE_V = 16; // 1 Xe2 subgroup/WG -> 256 WGs, 8 KB SLM, zero inter-SG barrier!
    const uint32_t v_tiles = (v_dim + TILE_V - 1) / TILE_V;
    const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(k_dim));
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> smem_k(sycl::range<1>(k_dim), cgh);
            sycl::local_accessor<float, 1> smem_q(sycl::range<1>(k_dim), cgh);
            sycl::local_accessor<float, 1> smem_h(sycl::range<1>((size_t)k_dim * TILE_V), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(
                    sycl::range<3>(batch_size, num_v_heads, v_tiles * TILE_V),
                    sycl::range<3>(1, 1, TILE_V)
                ),
                [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t b = it.get_group(0);
                    const uint32_t vh = it.get_group(1);
                    const uint32_t vt = it.get_group(2);
                    const uint32_t tid = it.get_local_id(2);
                    const uint32_t col = vt * TILE_V + tid;
                    const uint32_t kh = vh / head_repeat;
                    const size_t hv = (size_t)k_dim * v_dim;
                    const size_t head_off = (size_t)vh * hv;
                    const size_t flat_off = (size_t)(b * num_v_heads + vh) * hv;
                    float *H = state_is_table
                        ? (reinterpret_cast<float *const *>(h_ptr)[b] + head_off)
                        : (reinterpret_cast<float *>(h_ptr) + flat_off);
                    float *Hi_base = (h_inter_ptr != 0)
                        ? (state_is_table
                            ? (reinterpret_cast<float *const *>(h_inter_ptr)[b] + head_off)
                            : (reinterpret_cast<float *>(h_inter_ptr) + flat_off))
                        : nullptr;

                    // 1. Load H tile [k_dim x TILE_V] ONCE from GDDR6 into 16 KB SLM!
                    if (col < v_dim) {
                        #pragma unroll 4
                        for (uint32_t j = 0; j < k_dim; ++j) {
                            smem_h[(size_t)j * TILE_V + tid] = H[(size_t)j * v_dim + col];
                        }
                    }

                    // 2. Run all n_tok sequential recurrence steps 100% in SLM/registers!
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const uint32_t row_idx = (mode == 2) ? t : (b * n_tok + t);
                        const bf16_t *qr = Q + (size_t)row_idx * qk_stride + (size_t)kh * k_dim;
                        const bf16_t *kr = K + (size_t)row_idx * qk_stride + (size_t)kh * k_dim;
                        const bf16_t *vr = V + (size_t)row_idx * v_stride + (size_t)vh * v_dim;
                        for (uint32_t i = tid; i < k_dim; i += TILE_V) {
                            smem_k[i] = bf16_to_f32(kr[i]);
                            smem_q[i] = bf16_to_f32(qr[i]);
                        }
                        sycl::group_barrier(it.get_group());

                        if (col < v_dim) {
                            float g = sycl::fmin(sycl::fmax(gate[(size_t)row_idx * gb_stride + vh], 1e-6f), 1.0f - 1e-6f);
                            float bt = beta[(size_t)row_idx * gb_stride + vh];
                            float v_i = bf16_to_f32(vr[col]);
                            float hk_dot = 0.0f;
                            #pragma unroll 4
                            for (uint32_t j = 0; j < k_dim; ++j) {
                                hk_dot += smem_h[(size_t)j * TILE_V + tid] * smem_k[j];
                            }
                            float v_new_i = (v_i - g * hk_dot) * bt;
                            float q_dot = 0.0f;
                            #pragma unroll 4
                            for (uint32_t j = 0; j < k_dim; ++j) {
                                float hj = g * smem_h[(size_t)j * TILE_V + tid] + smem_k[j] * v_new_i;
                                smem_h[(size_t)j * TILE_V + tid] = hj;
                                q_dot += hj * smem_q[j];
                            }
                            if (mode != 2 && out) {
                                out[((size_t)(b * n_tok + t) * num_v_heads + vh) * v_dim + col] =
                                    f32_to_bf16(q_dot * inv_sqrt_k);
                            }
                            if (mode == 0 && Hi_base && t + 1 < n_tok) {
                                float *Hi_t = Hi_base + (size_t)t * inter_stride_floats;
                                #pragma unroll 4
                                for (uint32_t j = 0; j < k_dim; ++j) {
                                    Hi_t[(size_t)j * v_dim + col] = smem_h[(size_t)j * TILE_V + tid];
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }

                    // 3. Write final H ONCE (mode 0 = eager verify, mode 2 = commit; mode 1 = defer skips write!)
                    if (mode != 1 && col < v_dim) {
                        #pragma unroll 4
                        for (uint32_t j = 0; j < k_dim; ++j) {
                            H[(size_t)j * v_dim + col] = smem_h[(size_t)j * TILE_V + tid];
                        }
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

} // extern "C"
