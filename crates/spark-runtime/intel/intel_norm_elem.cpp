// SPDX-License-Identifier: AGPL-3.0-only
//
// Wave 3A Intel Arc Pro B70 (Xe2 / bmg) SYCL kernels:
//   - Norms: rms_norm_f32, rms_norm_grouped, rms_norm_residual, residual_add_rms_norm,
//            gated_rms_norm, gated_rms_norm_prefill, l2_norm_bf16, f32_residual_add,
//            rms_norm_vanilla
//   - Elementwise & metadata: bf16_residual_add, bf16_scaled_add, bf16_scale_inplace,
//            sigmoid_gate_mul, sigmoid_gate_mul_batched, moe_silu_mul,
//            fill_slots_from_block_table, batched_embed_fp8, embed_from_argmax
//   - SSM preprocess & Conv1D: deinterleave_qkvz, deinterleave_qg, deinterleave_qg_split,
//            deinterleave_qg_split_qnorm, compute_gdn_gates, dense_gemv_ba_gates,
//            dense_gemm_ba_gates_prefill, gdn_compute_gate, sigmoid_bf16_to_f32,
//            causal_conv1d_update_l2norm, causal_conv1d_update_prefill
//   - Quantize / Dequant: nvfp4_global_absmax, quantize_bf16_to_nvfp4,
//            dequant_nvfp4_to_bf16, f32_to_bf16_trunc, quantize_bf16_to_fp8

#include "intel_common.hpp"

extern "C" {

// ── Norms ──

int atlas_intel_rms_norm_f32(
    void *raw, uint64_t in_ptr, uint64_t w_ptr, uint64_t out_ptr,
    uint32_t rows, uint32_t hidden, float eps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const float *>(in_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(rows * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t r = it.get_group(0), lid = it.get_local_id(0);
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        float v = inp[(size_t)r * hidden + i];
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(hidden) + eps);
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        out[(size_t)r * hidden + i] = f32_to_bf16(inp[(size_t)r * hidden + i] * inv * (1.0f + bf16_to_f32(w[i])));
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_rms_norm_vanilla(
    void *raw, uint64_t in_ptr, uint64_t w_ptr, uint64_t out_ptr,
    uint32_t rows, uint32_t hidden, float eps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(rows * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t r = it.get_group(0), lid = it.get_local_id(0);
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        float v = bf16_to_f32(inp[(size_t)r * hidden + i]);
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(hidden) + eps);
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        out[(size_t)r * hidden + i] = f32_to_bf16(bf16_to_f32(inp[(size_t)r * hidden + i]) * inv * bf16_to_f32(w[i]));
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_rms_norm_grouped(
    void *raw, uint64_t in_ptr, uint64_t w_ptr, uint64_t out_ptr,
    uint32_t total_groups, uint32_t group_size, uint32_t num_groups, float eps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        constexpr uint32_t WG = 128;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(8, h);
            h.parallel_for(sycl::nd_range<1>(total_groups * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t g = it.get_group(0), lid = it.get_local_id(0);
                    const bf16_t *x = inp + (size_t)g * group_size;
                    bf16_t *y = out + (size_t)g * group_size;
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < group_size; i += WG) {
                        float v = bf16_to_f32(x[i]);
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(group_size) + eps);
                    for (uint32_t i = lid; i < group_size; i += WG) {
                        y[i] = f32_to_bf16(bf16_to_f32(x[i]) * inv * (1.0f + bf16_to_f32(w[i])));
                    }
                });
        });
        (void)num_groups;
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_rms_norm_residual(
    void *raw, uint64_t in_ptr, uint64_t w_ptr, uint64_t out_ptr, uint64_t res_ptr,
    uint32_t rows, uint32_t hidden, float eps, int vanilla
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *res = reinterpret_cast<bf16_t *>(res_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(rows * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t r = it.get_group(0), lid = it.get_local_id(0);
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        bf16_t hv = inp[(size_t)r * hidden + i];
                        if (res) res[(size_t)r * hidden + i] = hv;
                        float v = bf16_to_f32(hv);
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(hidden) + eps);
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        float wt = vanilla ? bf16_to_f32(w[i]) : (1.0f + bf16_to_f32(w[i]));
                        out[(size_t)r * hidden + i] = f32_to_bf16(bf16_to_f32(inp[(size_t)r * hidden + i]) * inv * wt);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_residual_add_rms_norm(
    void *raw, uint64_t hid_ptr, uint64_t src_ptr, uint64_t w_ptr,
    uint64_t out_ptr, uint64_t res_ptr, uint32_t rows, uint32_t hidden, float eps, int vanilla
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *hid = reinterpret_cast<bf16_t *>(hid_ptr);
        auto *src = reinterpret_cast<const bf16_t *>(src_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *res = reinterpret_cast<bf16_t *>(res_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(rows * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t r = it.get_group(0), lid = it.get_local_id(0);
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        size_t idx = (size_t)r * hidden + i;
                        float v = bf16_to_f32(hid[idx]) + bf16_to_f32(src[idx]);
                        bf16_t bv = f32_to_bf16(v);
                        hid[idx] = bv;
                        if (res) res[idx] = bv;
                        float vf = bf16_to_f32(bv);
                        ss += vf * vf;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(hidden) + eps);
                    for (uint32_t i = lid; i < hidden; i += WG) {
                        size_t idx = (size_t)r * hidden + i;
                        float wt = vanilla ? bf16_to_f32(w[i]) : (1.0f + bf16_to_f32(w[i]));
                        out[idx] = f32_to_bf16(bf16_to_f32(hid[idx]) * inv * wt);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

// Qwen3.5/Qwen4 GDN gated RMSNorm: vanilla weight (no +1 offset), SiLU(gate) or Sigmoid(gate)
int atlas_intel_gated_rms_norm(
    void *raw, uint64_t in_ptr, uint64_t gate_ptr, uint64_t w_ptr, uint64_t out_ptr,
    uint32_t rows, uint32_t hidden, float eps, uint32_t gate_stride, uint32_t group_size, int use_sigmoid
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *gate = reinterpret_cast<const bf16_t *>(gate_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        uint32_t gs = (group_size > 0) ? group_size : hidden;
        uint32_t n_groups = hidden / gs;
        uint32_t total_blocks = rows * n_groups;
        constexpr uint32_t WG = 128;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(8, h);
            h.parallel_for(sycl::nd_range<1>(total_blocks * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0), lid = it.get_local_id(0);
                    uint32_t r = blk / n_groups;
                    uint32_t g = blk % n_groups;
                    uint32_t off = g * gs;
                    const bf16_t *xr = inp + (size_t)r * hidden + off;
                    const bf16_t *gr = gate + (size_t)r * gate_stride + off;
                    bf16_t *yr = out + (size_t)r * hidden + off;
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < gs; i += WG) {
                        float v = bf16_to_f32(xr[i]);
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(gs) + eps);
                    for (uint32_t i = lid; i < gs; i += WG) {
                        float norm_v = bf16_to_f32(xr[i]) * inv * bf16_to_f32(w[i]);
                        float gv = bf16_to_f32(gr[i]);
                        float act = use_sigmoid ? fast_sigmoid(gv) : fast_silu(gv);
                        yr[i] = f32_to_bf16(norm_v * act);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_gated_rms_norm_prefill(
    void *raw, uint64_t in_ptr, uint64_t gate_ptr, uint64_t w_ptr, uint64_t out_ptr,
    uint32_t num_heads, uint32_t num_tokens, uint32_t head_dim, float eps,
    uint32_t in_tok_stride, uint32_t gate_tok_stride, int use_sigmoid
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *gate = reinterpret_cast<const bf16_t *>(gate_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        uint32_t total = num_heads * num_tokens;
        constexpr uint32_t WG = 128;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(8, h);
            h.parallel_for(sycl::nd_range<1>(total * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0), lid = it.get_local_id(0);
                    uint32_t t = blk / num_heads;
                    uint32_t hd = blk % num_heads;
                    const bf16_t *xr = inp + (size_t)t * in_tok_stride + hd * head_dim;
                    const bf16_t *gr = gate + (size_t)t * gate_tok_stride + hd * head_dim;
                    bf16_t *yr = out + (size_t)t * (num_heads * head_dim) + hd * head_dim;
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < head_dim; i += WG) {
                        float v = bf16_to_f32(xr[i]);
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot / float(head_dim) + eps);
                    for (uint32_t i = lid; i < head_dim; i += WG) {
                        float norm_v = bf16_to_f32(xr[i]) * inv * bf16_to_f32(w[i]);
                        float gv = bf16_to_f32(gr[i]);
                        float act = use_sigmoid ? fast_sigmoid(gv) : fast_silu(gv);
                        yr[i] = f32_to_bf16(norm_v * act);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_l2_norm_bf16(
    void *raw, uint64_t data_ptr, uint32_t num_heads, uint32_t num_tokens,
    uint32_t head_dim, float eps, uint32_t stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *data = reinterpret_cast<bf16_t *>(data_ptr);
        uint32_t total = num_heads * num_tokens;
        constexpr uint32_t WG = 128;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(8, h);
            h.parallel_for(sycl::nd_range<1>(total * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0), lid = it.get_local_id(0);
                    uint32_t t = blk / num_heads;
                    uint32_t hd = blk % num_heads;
                    bf16_t *row = data + (size_t)t * stride + hd * head_dim;
                    float ss = 0.0f;
                    for (uint32_t i = lid; i < head_dim; i += WG) {
                        float v = bf16_to_f32(row[i]);
                        ss += v * v;
                    }
                    float tot = sg16_block_sum(it, ss, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(tot + eps);
                    for (uint32_t i = lid; i < head_dim; i += WG) {
                        row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv);
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_f32_residual_add(void *raw, uint64_t res_ptr, uint64_t src_ptr, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *res = reinterpret_cast<float *>(res_ptr);
        auto *src = reinterpret_cast<const bf16_t *>(src_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            res[idx[0]] += bf16_to_f32(src[idx[0]]);
        });
        return 0;
    } catch (...) { return -1; }
}

// ── Elementwise & Metadata ──

int atlas_intel_bf16_scaled_add(void *raw, uint64_t out_ptr, uint64_t src_ptr, float scale, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        auto *src = reinterpret_cast<const bf16_t *>(src_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            size_t i = idx[0];
            out[i] = f32_to_bf16(bf16_to_f32(out[i]) + scale * bf16_to_f32(src[i]));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_bf16_scale_inplace(void *raw, uint64_t data_ptr, float scale, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *d = reinterpret_cast<bf16_t *>(data_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            d[idx[0]] = f32_to_bf16(bf16_to_f32(d[idx[0]]) * scale);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_sigmoid_gate_mul(
    void *raw, uint64_t in_ptr, uint64_t gate_ptr, uint64_t out_ptr, uint32_t n
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *gate = reinterpret_cast<const bf16_t *>(gate_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            size_t i = idx[0];
            out[i] = f32_to_bf16(bf16_to_f32(inp[i]) * fast_sigmoid(bf16_to_f32(gate[i])));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_sigmoid_gate_mul_batched(
    void *raw, uint64_t in_ptr, uint64_t gate_ptr, uint64_t out_ptr,
    uint32_t dim, uint32_t gate_stride, uint32_t total
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *gate = reinterpret_cast<const bf16_t *>(gate_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        c->q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            uint32_t i = static_cast<uint32_t>(idx[0]);
            uint32_t t = i / dim, col = i % dim;
            out[i] = f32_to_bf16(bf16_to_f32(inp[i]) * fast_sigmoid(bf16_to_f32(gate[(size_t)t * gate_stride + col])));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_moe_silu_mul(void *raw, uint64_t g_ptr, uint64_t u_ptr, uint64_t o_ptr, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *g = reinterpret_cast<const bf16_t *>(g_ptr);
        auto *u = reinterpret_cast<const bf16_t *>(u_ptr);
        auto *o = reinterpret_cast<bf16_t *>(o_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            size_t i = idx[0];
            o[i] = f32_to_bf16(fast_silu(bf16_to_f32(g[i])) * bf16_to_f32(u[i]));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_fill_slots_from_block_table(
    void *raw, uint64_t slots_ptr, uint64_t bt_ptr, uint32_t start_pos, uint32_t count, uint32_t block_size
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *slots = reinterpret_cast<int64_t *>(slots_ptr);
        auto *bt = reinterpret_cast<const uint32_t *>(bt_ptr);
        c->q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            uint32_t i = static_cast<uint32_t>(idx[0]);
            uint32_t pos = start_pos + i;
            uint32_t blk = bt[pos / block_size];
            slots[i] = static_cast<int64_t>(blk) * static_cast<int64_t>(block_size) + static_cast<int64_t>(pos % block_size);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_batched_embed_fp8(
    void *raw, uint64_t ids_ptr, uint64_t table_ptr, uint64_t row_scale_ptr, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t hidden_size
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *ids = reinterpret_cast<const uint32_t *>(ids_ptr);
        auto *table = reinterpret_cast<const uint8_t *>(table_ptr);
        auto *rscale = reinterpret_cast<const float *>(row_scale_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        c->q.parallel_for(sycl::range<1>((size_t)num_tokens * hidden_size), [=](sycl::id<1> idx) {
            size_t g = idx[0];
            uint32_t t = static_cast<uint32_t>(g / hidden_size);
            uint32_t d = static_cast<uint32_t>(g % hidden_size);
            uint32_t id = ids[t];
            out[g] = f32_to_bf16(e4m3_to_f32(table[(size_t)id * hidden_size + d]) * rscale[id]);
        });
        return 0;
    } catch (...) { return -1; }
}

// ── SSM Preprocess & Conv1D ──

int atlas_intel_deinterleave_qkvz(
    void *raw, uint64_t in_ptr, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t num_groups, uint32_t head_k_dim,
    uint32_t vheads_per_group, uint32_t head_v_dim
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        uint32_t v_g = vheads_per_group * head_v_dim;
        uint32_t group_dim = 2 * head_k_dim + 2 * v_g;
        uint32_t total_dim = num_groups * group_dim;
        uint32_t q_size = num_groups * head_k_dim;
        uint32_t k_size = q_size;
        uint32_t v_size = num_groups * v_g;
        c->q.parallel_for(sycl::range<1>((size_t)num_tokens * total_dim), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t t = static_cast<uint32_t>(lin / total_dim);
            uint32_t col = static_cast<uint32_t>(lin % total_dim);
            uint32_t g = col / group_dim;
            uint32_t off = col % group_dim;
            uint32_t dst_col;
            if (off < head_k_dim) {
                dst_col = g * head_k_dim + off;
            } else if (off < 2 * head_k_dim) {
                dst_col = q_size + g * head_k_dim + (off - head_k_dim);
            } else if (off < 2 * head_k_dim + v_g) {
                dst_col = q_size + k_size + g * v_g + (off - 2 * head_k_dim);
            } else {
                dst_col = q_size + k_size + v_size + g * v_g + (off - 2 * head_k_dim - v_g);
            }
            out[(size_t)t * total_dim + dst_col] = inp[(size_t)t * total_dim + col];
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_deinterleave_qg(
    void *raw, uint64_t data_ptr, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim, uint32_t stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *data = reinterpret_cast<bf16_t *>(data_ptr);
        uint32_t half = num_heads * head_dim;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<bf16_t, 1>(2 * half, h);
            constexpr uint32_t WG = 256;
            h.parallel_for(sycl::nd_range<1>(num_tokens * WG, WG),
                [=](sycl::nd_item<1> it) {
                    uint32_t t = it.get_group(0), lid = it.get_local_id(0);
                    bf16_t *row = data + (size_t)t * stride;
                    for (uint32_t i = lid; i < 2 * half; i += WG) smem[i] = row[i];
                    sycl::group_barrier(it.get_group());
                    for (uint32_t i = lid; i < half; i += WG) {
                        uint32_t hd = i / head_dim, d = i % head_dim;
                        row[i]        = smem[hd * 2 * head_dim + d];
                        row[half + i] = smem[hd * 2 * head_dim + head_dim + d];
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_deinterleave_qg_split(
    void *raw, uint64_t data_ptr, uint64_t q_out_ptr, uint64_t q_norm_w_ptr,
    uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim, uint32_t stride, float eps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *data = reinterpret_cast<bf16_t *>(data_ptr);
        auto *q_out = reinterpret_cast<bf16_t *>(q_out_ptr);
        auto *qw = reinterpret_cast<const bf16_t *>(q_norm_w_ptr);
        uint32_t half = num_heads * head_dim;
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem_g = sycl::local_accessor<bf16_t, 1>(half, h);
            auto smem_r = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(num_tokens * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t t = it.get_group(0), lid = it.get_local_id(0);
                    bf16_t *row = data + (size_t)t * stride;
                    bf16_t *qo = q_out + (size_t)t * half;
                    for (uint32_t i = lid; i < half; i += WG) {
                        uint32_t hd = i / head_dim, d = i % head_dim;
                        qo[i] = row[hd * 2 * head_dim + d];
                        smem_g[i] = row[hd * 2 * head_dim + head_dim + d];
                    }
                    sycl::group_barrier(it.get_group());
                    for (uint32_t i = lid; i < half; i += WG) {
                        row[half + i] = smem_g[i];
                    }
                    if (qw) {
                        for (uint32_t hd = 0; hd < num_heads; ++hd) {
                            float ss = 0.0f;
                            for (uint32_t d = lid; d < head_dim; d += WG) {
                                float v = bf16_to_f32(qo[hd * head_dim + d]);
                                ss += v * v;
                            }
                            float tot = sg16_block_sum(it, ss, smem_r.get_multi_ptr<sycl::access::decorated::no>().get());
                            float inv = sycl::rsqrt(tot / float(head_dim) + eps);
                            for (uint32_t d = lid; d < head_dim; d += WG) {
                                qo[hd * head_dim + d] = f32_to_bf16(
                                    bf16_to_f32(qo[hd * head_dim + d]) * inv * (1.0f + bf16_to_f32(qw[d])));
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_compute_gdn_gates(
    void *raw, uint64_t ba_ptr, uint64_t alog_ptr, uint64_t dt_ptr,
    uint64_t gate_out_ptr, uint64_t beta_out_ptr,
    uint32_t num_tokens, uint32_t num_v_heads, uint32_t num_groups,
    uint32_t vheads_per_group, uint32_t ba_stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *ba = reinterpret_cast<const bf16_t *>(ba_ptr);
        auto *alog = reinterpret_cast<const float *>(alog_ptr);
        auto *dt = reinterpret_cast<const float *>(dt_ptr);
        auto *go = reinterpret_cast<float *>(gate_out_ptr);
        auto *bo = reinterpret_cast<float *>(beta_out_ptr);
        (void)num_groups;
        c->q.parallel_for(sycl::range<1>((size_t)num_tokens * num_v_heads), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t t = static_cast<uint32_t>(lin / num_v_heads);
            uint32_t vh = static_cast<uint32_t>(lin % num_v_heads);
            uint32_t g = vh / vheads_per_group;
            uint32_t local_v = vh % vheads_per_group;
            uint32_t b_col = g * 2 * vheads_per_group + local_v;
            uint32_t a_col = b_col + vheads_per_group;
            float b_val = bf16_to_f32(ba[(size_t)t * ba_stride + b_col]);
            float a_val = bf16_to_f32(ba[(size_t)t * ba_stride + a_col]);
            float x = a_val + dt[vh];
            float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
            go[lin] = sycl::exp(-sycl::exp(alog[vh]) * sp);
            bo[lin] = fast_sigmoid(b_val);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dense_gemv_ba_gates(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t alog_ptr, uint64_t dt_ptr,
    uint64_t gate_out_ptr, uint64_t beta_out_ptr,
    uint32_t N, uint32_t K, uint32_t vheads_per_group
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *B = reinterpret_cast<const bf16_t *>(b_ptr);
        auto *alog = reinterpret_cast<const float *>(alog_ptr);
        auto *dt = reinterpret_cast<const float *>(dt_ptr);
        auto *go = reinterpret_cast<float *>(gate_out_ptr);
        auto *bo = reinterpret_cast<float *>(beta_out_ptr);
        uint32_t nv = N / 2;
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(N * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t row = it.get_group(0), lid = it.get_local_id(0);
                    float acc = 0.0f;
                    const bf16_t *brow = B + (size_t)row * K;
                    for (uint32_t k = lid; k < K; k += WG) acc += bf16_to_f32(A[k]) * bf16_to_f32(brow[k]);
                    float val = sg16_block_sum(it, acc, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    if (lid == 0) {
                        uint32_t g = row / (2 * vheads_per_group);
                        uint32_t rem = row % (2 * vheads_per_group);
                        if (rem < vheads_per_group) {
                            uint32_t vh = g * vheads_per_group + rem;
                            bo[vh] = fast_sigmoid(val);
                        } else {
                            uint32_t vh = g * vheads_per_group + (rem - vheads_per_group);
                            float x = val + dt[vh];
                            float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                            go[vh] = sycl::exp(-sycl::exp(alog[vh]) * sp);
                        }
                    }
                });
        });
        (void)nv;
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dense_gemm_ba_gates_prefill(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t alog_ptr, uint64_t dt_ptr,
    uint64_t gate_out_ptr, uint32_t M, uint32_t N, uint32_t K,
    uint32_t K_stride, uint32_t gate_stride, uint32_t nv, uint32_t vheads_per_group
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *B = reinterpret_cast<const bf16_t *>(b_ptr);
        auto *alog = reinterpret_cast<const float *>(alog_ptr);
        auto *dt = reinterpret_cast<const float *>(dt_ptr);
        auto *go = reinterpret_cast<float *>(gate_out_ptr);
        // gate_out layout: [M, gate_stride] with gate at [0..nv) and beta at [nv..2*nv)
        // Wave 7J-2: 1 WG per token m (WG=256 = 16 SGs), loads A[m, K] ONCE into SLM + uint4 B loads (~15x faster!).
        if ((K & 7u) == 0u && K <= 4096u) {
            constexpr uint32_t WG = 256;
            const uint32_t kv_lim = K >> 3;
            c->q.submit([&](sycl::handler &h) {
                auto s_A = sycl::local_accessor<float, 1>(K, h);
                h.parallel_for(sycl::nd_range<1>((size_t)M * WG, WG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        uint32_t m = it.get_group(0), lid = it.get_local_id(0);
                        auto sg = it.get_sub_group();
                        uint32_t sg_id = sg.get_group_linear_id();
                        uint32_t lane = sg.get_local_linear_id();
                        const sycl::uint4 *a4 = reinterpret_cast<const sycl::uint4 *>(A + (size_t)m * K_stride);
                        for (uint32_t kv = lid; kv < kv_lim; kv += WG) {
                            sycl::uint4 av = a4[kv];
                            const bf16_t *ab = reinterpret_cast<const bf16_t *>(&av);
                            uint32_t k0 = kv * 8u;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) s_A[k0 + u] = bf16_to_f32(ab[u]);
                        }
                        sycl::group_barrier(it.get_group());
                        for (uint32_t row = sg_id; row < N; row += 16u) {
                            const sycl::uint4 *b4 = reinterpret_cast<const sycl::uint4 *>(B + (size_t)row * K);
                            float acc = 0.0f;
                            for (uint32_t kv = lane; kv < kv_lim; kv += 16u) {
                                sycl::uint4 bv = b4[kv];
                                const bf16_t *bb = reinterpret_cast<const bf16_t *>(&bv);
                                uint32_t k0 = kv * 8u;
                                acc += s_A[k0+0]*bf16_to_f32(bb[0]) + s_A[k0+1]*bf16_to_f32(bb[1])
                                     + s_A[k0+2]*bf16_to_f32(bb[2]) + s_A[k0+3]*bf16_to_f32(bb[3])
                                     + s_A[k0+4]*bf16_to_f32(bb[4]) + s_A[k0+5]*bf16_to_f32(bb[5])
                                     + s_A[k0+6]*bf16_to_f32(bb[6]) + s_A[k0+7]*bf16_to_f32(bb[7]);
                            }
                            float val = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                            if (lane == 0) {
                                uint32_t g = row / (2 * vheads_per_group);
                                uint32_t rem = row % (2 * vheads_per_group);
                                if (rem < vheads_per_group) {
                                    uint32_t vh = g * vheads_per_group + rem;
                                    go[(size_t)m * gate_stride + nv + vh] = fast_sigmoid(val);
                                } else {
                                    uint32_t vh = g * vheads_per_group + (rem - vheads_per_group);
                                    float x = val + dt[vh];
                                    float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                                    go[(size_t)m * gate_stride + vh] = sycl::exp(-sycl::exp(alog[vh]) * sp);
                                }
                            }
                        }
                    });
            });
            return 0;
        }
        constexpr uint32_t WG = 128;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(8, h);
            h.parallel_for(sycl::nd_range<1>((size_t)M * N * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t blk = it.get_group(0), lid = it.get_local_id(0);
                    uint32_t m = blk / N, row = blk % N;
                    const bf16_t *arow = A + (size_t)m * K_stride;
                    const bf16_t *brow = B + (size_t)row * K;
                    float acc = 0.0f;
                    for (uint32_t k = lid; k < K; k += WG) acc += bf16_to_f32(arow[k]) * bf16_to_f32(brow[k]);
                    float val = sg16_block_sum(it, acc, smem.get_multi_ptr<sycl::access::decorated::no>().get());
                    if (lid == 0) {
                        uint32_t g = row / (2 * vheads_per_group);
                        uint32_t rem = row % (2 * vheads_per_group);
                        if (rem < vheads_per_group) {
                            uint32_t vh = g * vheads_per_group + rem;
                            go[(size_t)m * gate_stride + nv + vh] = fast_sigmoid(val);
                        } else {
                            uint32_t vh = g * vheads_per_group + (rem - vheads_per_group);
                            float x = val + dt[vh];
                            float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
                            go[(size_t)m * gate_stride + vh] = sycl::exp(-sycl::exp(alog[vh]) * sp);
                        }
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_gdn_compute_gate(
    void *raw, uint64_t a_ptr, uint64_t alog_ptr, uint64_t dt_ptr, uint64_t out_ptr, uint32_t n, uint32_t nv
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *a = reinterpret_cast<const bf16_t *>(a_ptr);
        auto *alog = reinterpret_cast<const float *>(alog_ptr);
        auto *dt = reinterpret_cast<const float *>(dt_ptr);
        auto *out = reinterpret_cast<float *>(out_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            uint32_t i = static_cast<uint32_t>(idx[0]);
            uint32_t vh = i % nv;
            float x = bf16_to_f32(a[i]) + dt[vh];
            float sp = (x > 20.0f) ? x : sycl::log(1.0f + sycl::exp(x));
            out[i] = sycl::exp(-sycl::exp(alog[vh]) * sp);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_sigmoid_bf16_to_f32(void *raw, uint64_t in_ptr, uint64_t out_ptr, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *out = reinterpret_cast<float *>(out_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            out[idx[0]] = fast_sigmoid(bf16_to_f32(inp[idx[0]]));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_causal_conv1d_update_l2norm(
    void *raw, uint64_t state_ptr, uint64_t in_ptr, uint64_t w_ptr, uint64_t b_ptr, uint64_t out_ptr,
    uint32_t batch, uint32_t dim, uint32_t d_conv, uint32_t qk_channels, uint32_t head_dim, float l2_eps
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *state = reinterpret_cast<float *>(state_ptr);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *bias = reinterpret_cast<const float *>(b_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        // Step 1: conv1d update + SiLU
        c->q.parallel_for(sycl::range<1>((size_t)batch * dim), [=](sycl::id<1> idx) {
            size_t g = idx[0];
            uint32_t b = static_cast<uint32_t>(g / dim), ch = static_cast<uint32_t>(g % dim);
            float *st = state + ((size_t)b * dim + ch) * d_conv;
            for (uint32_t i = 0; i + 1 < d_conv; ++i) st[i] = st[i + 1];
            st[d_conv - 1] = bf16_to_f32(inp[g]);
            float acc = bias ? bias[ch] : 0.0f;
            const bf16_t *wc = w + (size_t)ch * d_conv;
            for (uint32_t i = 0; i < d_conv; ++i) acc += st[i] * bf16_to_f32(wc[i]);
            out[g] = f32_to_bf16(fast_silu(acc));
        });
        // Step 2: L2-norm the first qk_channels in head_dim chunks (Q and K)
        uint32_t n_heads = qk_channels / head_dim;
        return atlas_intel_l2_norm_bf16(raw, out_ptr, n_heads, batch, head_dim, l2_eps, dim);
    } catch (...) { return -1; }
}

int atlas_intel_causal_conv1d_update_prefill(
    void *raw, uint64_t state_ptr, uint64_t in_ptr, uint64_t w_ptr, uint64_t b_ptr, uint64_t out_ptr,
    uint32_t dim, uint32_t d_conv, uint32_t seq_len, uint32_t in_stride, uint32_t out_stride
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *state = reinterpret_cast<float *>(state_ptr);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
        auto *bias = reinterpret_cast<const float *>(b_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        // Wave 7J-2: register-resident conv state for d_conv==4 (zero per-token GDDR6 state writes, ~20x faster!).
        if (d_conv == 4u) {
            c->q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> idx) {
                uint32_t ch = static_cast<uint32_t>(idx[0]);
                float *st = state + (size_t)ch * 4u;
                const bf16_t *wc = w + (size_t)ch * 4u;
                float bv = bias ? bias[ch] : 0.0f;
                float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]);
                float w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
                float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
                for (uint32_t t = 0; t < seq_len; ++t) {
                    s0 = s1; s1 = s2; s2 = s3;
                    s3 = bf16_to_f32(inp[(size_t)t * in_stride + ch]);
                    float acc = bv + s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
                    out[(size_t)t * out_stride + ch] = f32_to_bf16(fast_silu(acc));
                }
                st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
            });
            return 0;
        }
        c->q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> idx) {
            uint32_t ch = static_cast<uint32_t>(idx[0]);
            float *st = state + (size_t)ch * d_conv;
            const bf16_t *wc = w + (size_t)ch * d_conv;
            float bv = bias ? bias[ch] : 0.0f;
            float wloc[8];
            for (uint32_t i = 0; i < d_conv; ++i) wloc[i] = bf16_to_f32(wc[i]);
            for (uint32_t t = 0; t < seq_len; ++t) {
                for (uint32_t i = 0; i + 1 < d_conv; ++i) st[i] = st[i + 1];
                st[d_conv - 1] = bf16_to_f32(inp[(size_t)t * in_stride + ch]);
                float acc = bv;
                for (uint32_t i = 0; i < d_conv; ++i) acc += st[i] * wloc[i];
                out[(size_t)t * out_stride + ch] = f32_to_bf16(fast_silu(acc));
            }
        });
        return 0;
    } catch (...) { return -1; }
}

// ── Quantize / Dequant NVFP4 & FP8 ──

int atlas_intel_nvfp4_global_absmax(void *raw, uint64_t in_ptr, uint64_t out_ptr, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *out = reinterpret_cast<float *>(out_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto smem = sycl::local_accessor<float, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t lid = it.get_local_id(0);
                    float mx = 0.0f;
                    for (uint32_t i = lid; i < n; i += WG) mx = sycl::fmax(mx, sycl::fabs(bf16_to_f32(inp[i])));
                    auto sg = it.get_sub_group();
                    float sm = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                    if (sg.leader()) smem[sg.get_group_linear_id()] = sm;
                    sycl::group_barrier(it.get_group());
                    if (lid == 0) {
                        float tot = 0.0f;
                        for (uint32_t i = 0; i < 16; ++i) tot = sycl::fmax(tot, smem[i]);
                        *out = tot;
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_quantize_bf16_to_nvfp4(
    void *raw, uint64_t in_ptr, uint64_t packed_ptr, uint64_t scale_ptr,
    float scale2, uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *packed = reinterpret_cast<uint8_t *>(packed_ptr);
        auto *scales = reinterpret_cast<uint8_t *>(scale_ptr);
        uint32_t ng = K / 16;
        c->q.parallel_for(sycl::range<1>((size_t)N * ng), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t r = static_cast<uint32_t>(lin / ng);
            uint32_t g = static_cast<uint32_t>(lin % ng);
            const bf16_t *x = inp + (size_t)r * K + g * 16;
            float vals[16];
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) { vals[i] = bf16_to_f32(x[i]); amax = sycl::fmax(amax, sycl::fabs(vals[i])); }
            float s_f = (scale2 > 0.0f) ? (amax / (6.0f * scale2)) : 0.0f;
            uint8_t sb = f32_to_e4m3(s_f);
            scales[lin] = sb;
            float real_s = e4m3_to_f32(sb) * scale2;
            float inv_s = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;
            uint8_t *dst = packed + (size_t)r * (K / 2) + g * 8;
            for (int i = 0; i < 8; ++i) {
                uint8_t lo = f32_to_e2m1(vals[2 * i] * inv_s);
                uint8_t hi = f32_to_e2m1(vals[2 * i + 1] * inv_s);
                dst[i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_dequant_nvfp4_to_bf16(
    void *raw, uint64_t packed_ptr, uint64_t scale_ptr, uint64_t out_ptr,
    float scale2, uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *packed = reinterpret_cast<const uint8_t *>(packed_ptr);
        auto *scales = reinterpret_cast<const uint8_t *>(scale_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        uint32_t ng = K / 16;
        c->q.parallel_for(sycl::range<1>((size_t)N * ng), [=](sycl::id<1> idx) {
            size_t lin = idx[0];
            uint32_t r = static_cast<uint32_t>(lin / ng);
            uint32_t g = static_cast<uint32_t>(lin % ng);
            float sc = e4m3_to_f32(scales[lin]) * scale2;
            const uint8_t *src = packed + (size_t)r * (K / 2) + g * 8;
            bf16_t *dst = out + (size_t)r * K + g * 16;
            for (int i = 0; i < 8; ++i) {
                uint8_t b = src[i];
                dst[2 * i]     = f32_to_bf16(ATLAS_E2M1_LUT[b & 0xFu] * sc);
                dst[2 * i + 1] = f32_to_bf16(ATLAS_E2M1_LUT[(b >> 4) & 0xFu] * sc);
            }
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_f32_to_bf16_trunc(void *raw, uint64_t in_ptr, uint64_t out_ptr, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const float *>(in_ptr);
        auto *out = reinterpret_cast<bf16_t *>(out_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            out[idx[0]] = f32_to_bf16(inp[idx[0]]);
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_quantize_bf16_to_fp8(
    void *raw, uint64_t in_ptr, uint64_t out_ptr, float inv_scale, uint32_t n
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *inp = reinterpret_cast<const bf16_t *>(in_ptr);
        auto *out = reinterpret_cast<uint8_t *>(out_ptr);
        c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
            out[idx[0]] = f32_to_e4m3(bf16_to_f32(inp[idx[0]]) * inv_scale);
        });
        return 0;
    } catch (...) { return -1; }
}


int atlas_intel_quantize_bf16_to_fp8_blockscaled(
    void *raw, uint64_t src_ptr, uint64_t dst_ptr, uint64_t scale_ptr,
    uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        const auto *X = reinterpret_cast<const bf16_t *>(src_ptr);
        auto *X_fp8 = reinterpret_cast<uint8_t *>(dst_ptr);
        auto *scales = reinterpret_cast<float *>(scale_ptr);
        if (!c || N == 0 || K == 0) return 0;
        const uint32_t n_blocks = (N + 127u) / 128u;
        const uint32_t k_blocks = (K + 127u) / 128u;
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> smax(sycl::range<1>(WG / 16), h);
            sycl::local_accessor<float, 1> sscale(sycl::range<1>(1), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_blocks, k_blocks * WG), sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t nb = it.get_group(0), kb = it.get_group(1);
                    const uint32_t tid = it.get_local_id(1);
                    const uint32_t n0 = nb * 128u, k0 = kb * 128u;
                    const uint32_t n_len = sycl::min(128u, N - n0);
                    const uint32_t k_len = sycl::min(128u, K - k0);
                    const uint32_t count = n_len * k_len;
                    float my_max = 0.0f;
                    for (uint32_t i = tid; i < count; i += WG) {
                        uint32_t r = i / k_len, col = i - r * k_len;
                        my_max = sycl::fmax(my_max, sycl::fabs(bf16_to_f32(X[(size_t)(n0 + r) * K + (k0 + col)])));
                    }
                    float sg_max = sycl::reduce_over_group(sg, my_max, sycl::maximum<float>());
                    if (sg.leader()) smax[sg.get_group_linear_id()] = sg_max;
                    sycl::group_barrier(it.get_group());
                    if (tid == 0) {
                        float gmax = 0.0f;
                        for (uint32_t i = 0; i < WG / 16; ++i) gmax = sycl::fmax(gmax, smax[i]);
                        float sc = gmax / 448.0f;
                        if (sc < 1e-12f) sc = 1e-12f;
                        scales[(size_t)nb * k_blocks + kb] = sc;
                        sscale[0] = sc;
                    }
                    sycl::group_barrier(it.get_group());
                    const float inv_s = 1.0f / sscale[0];
                    for (uint32_t i = tid; i < count; i += WG) {
                        uint32_t r = i / k_len, col = i - r * k_len;
                        size_t off = (size_t)(n0 + r) * K + (k0 + col);
                        float v = sycl::clamp(bf16_to_f32(X[off]) * inv_s, -448.0f, 448.0f);
                        X_fp8[off] = f32_to_e4m3(v);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_quantize_bf16_to_fp8_rowwise(
    void *raw, uint64_t src_ptr, uint64_t dst_ptr, uint64_t scale_ptr,
    uint32_t N, uint32_t K
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        const auto *X = reinterpret_cast<const bf16_t *>(src_ptr);
        auto *X_fp8 = reinterpret_cast<uint8_t *>(dst_ptr);
        auto *scales = reinterpret_cast<float *>(scale_ptr);
        if (!c || N == 0 || K == 0) return 0;
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> smax(sycl::range<1>(WG / 16), h);
            sycl::local_accessor<float, 1> sscale(sycl::range<1>(1), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)N * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t row = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const bf16_t *xr = X + (size_t)row * K;
                    uint8_t *yr = X_fp8 + (size_t)row * K;
                    float my_max = 0.0f;
                    for (uint32_t k = tid; k < K; k += WG) {
                        my_max = sycl::fmax(my_max, sycl::fabs(bf16_to_f32(xr[k])));
                    }
                    float sg_max = sycl::reduce_over_group(sg, my_max, sycl::maximum<float>());
                    if (sg.leader()) smax[sg.get_group_linear_id()] = sg_max;
                    sycl::group_barrier(it.get_group());
                    if (tid == 0) {
                        float gmax = 0.0f;
                        for (uint32_t i = 0; i < WG / 16; ++i) gmax = sycl::fmax(gmax, smax[i]);
                        float sc = gmax / 448.0f;
                        if (sc < 1e-12f) sc = 1e-12f;
                        scales[row] = sc;
                        sscale[0] = sc;
                    }
                    sycl::group_barrier(it.get_group());
                    const float inv_s = 1.0f / sscale[0];
                    for (uint32_t k = tid; k < K; k += WG) {
                        float v = sycl::clamp(bf16_to_f32(xr[k]) * inv_s, -448.0f, 448.0f);
                        yr[k] = f32_to_e4m3(v);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_logit_softcap_bf16(
    void *raw, uint64_t logits_ptr, uint32_t N, float inv_cap, float cap
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        if (!c || N == 0) return 0;
        auto *logits = reinterpret_cast<bf16_t *>(logits_ptr);
        c->q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
            float x = bf16_to_f32(logits[idx[0]]);
            logits[idx[0]] = f32_to_bf16(cap * sycl::tanh(x * inv_cap));
        });
        return 0;
    } catch (...) { return -1; }
}

int atlas_intel_logit_softcap_fp32(
    void *raw, uint64_t logits_ptr, uint32_t N, float inv_cap, float cap
) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        if (!c || N == 0) return 0;
        auto *logits = reinterpret_cast<float *>(logits_ptr);
        c->q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
            float x = logits[idx[0]];
            logits[idx[0]] = cap * sycl::tanh(x * inv_cap);
        });
        return 0;
    } catch (...) { return -1; }
}

} // extern "C"
