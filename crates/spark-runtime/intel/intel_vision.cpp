// SPDX-License-Identifier: AGPL-3.0-only
//
// Intel Xe2 (Arc Pro B70) SYCL kernels for ViT towers with 72-wide heads,
// ported from kernels/gb10/qwen3.6-35b-a3b/nvfp4/vision_encoder.cu and
// kernels/gb10/minicpm-v-4.7-35b-a3b/nvfp4/minicpmv_vision.cu. The linears run
// on oneMKL (atlas_intel_gemm_bf16) followed by atlas_intel_vision_add_bias.

#include "intel_common.hpp"

namespace {

template <typename F>
int submit(void *raw, F &&f) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    try { f(h->q); return 0; } catch (...) { return -4; }
}

bf16_t *bf(uint64_t p) { return reinterpret_cast<bf16_t *>(p); }

} // namespace

extern "C" {

// C[m, n] += bias[n]
int atlas_intel_vision_add_bias(void *raw, uint64_t c_ptr, uint64_t bias_ptr, uint32_t M, uint32_t N) {
    if (M == 0 || N == 0) return 0;
    bf16_t *c = bf(c_ptr);
    const bf16_t *bias = bf(bias_ptr);
    return submit(raw, [&](sycl::queue &q) {
        q.parallel_for(sycl::range<2>(M, N), [=](sycl::id<2> i) {
            bf16_t &v = c[i[0] * N + i[1]];
            v = f32_to_bf16(bf16_to_f32(v) + bf16_to_f32(bias[i[1]]));
        });
    });
}

// x = gelu(x); `erf` picks the exact form over the tanh approximation.
int atlas_intel_vision_gelu(void *raw, uint64_t x_ptr, uint32_t n, uint32_t erf) {
    if (n == 0) return 0;
    bf16_t *x = bf(x_ptr);
    return submit(raw, [&](sycl::queue &q) {
        if (erf) {
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                const float v = bf16_to_f32(x[i]);
                x[i] = f32_to_bf16(0.5f * v * sycl::erfc(v * -0.70710678118654752f));
            });
        } else {
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                const float v = bf16_to_f32(x[i]);
                const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
                x[i] = f32_to_bf16(0.5f * v * (1.0f + sycl::tanh(inner)));
            });
        }
    });
}

// dst = (src - mean) / sqrt(var + eps) * w + b, per row; dst may be src.
int atlas_intel_vision_layer_norm(
    void *raw, uint64_t src_ptr, uint64_t dst_ptr, uint64_t w_ptr, uint64_t b_ptr,
    uint32_t N, uint32_t D, float eps
) {
    if (N == 0 || D == 0) return 0;
    constexpr uint32_t WG = 64;
    const bf16_t *src = bf(src_ptr), *w = bf(w_ptr), *b = bf(b_ptr);
    bf16_t *dst = bf(dst_ptr);
    return submit(raw, [&](sycl::queue &q) {
        q.parallel_for(
            sycl::nd_range<1>((size_t)N * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto group = it.get_group();
                const uint32_t lane = it.get_local_id(0);
                const bf16_t *s = src + it.get_group(0) * D;
                bf16_t *d = dst + it.get_group(0) * D;
                float sum = 0.0f;
                for (uint32_t i = lane; i < D; i += WG) sum += bf16_to_f32(s[i]);
                const float mean = sycl::reduce_over_group(group, sum, sycl::plus<float>()) / D;
                float var = 0.0f;
                for (uint32_t i = lane; i < D; i += WG) {
                    const float diff = bf16_to_f32(s[i]) - mean;
                    var += diff * diff;
                }
                var = sycl::reduce_over_group(group, var, sycl::plus<float>()) / D;
                const float inv_std = sycl::rsqrt(var + eps);
                for (uint32_t i = lane; i < D; i += WG) {
                    const float v = (bf16_to_f32(s[i]) - mean) * inv_std;
                    d[i] = f32_to_bf16(v * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
                }
            });
    });
}

// QKV[seq, 3*H*D] -> rotated Qr, Kr [H, seq, D]; and Vt [H, D, seq] unless null.
int atlas_intel_vit_rope_deinterleave(
    void *raw, uint64_t qkv_ptr, uint64_t q_ptr, uint64_t k_ptr, uint64_t vt_ptr,
    uint64_t cos_ptr, uint64_t sin_ptr, uint32_t seq, uint32_t H, uint32_t D
) {
    if (seq == 0) return 0;
    const bf16_t *qkv = bf(qkv_ptr), *cos = bf(cos_ptr), *sin = bf(sin_ptr);
    bf16_t *qr = bf(q_ptr), *kr = bf(k_ptr), *vt = bf(vt_ptr);
    return submit(raw, [&](sycl::queue &queue) {
        queue.parallel_for(sycl::range<3>(H, seq, D), [=](sycl::id<3> i) {
            const size_t h = i[0], tok = i[1], d = i[2], half = D / 2;
            const float c = bf16_to_f32(cos[tok * D + d]), s = bf16_to_f32(sin[tok * D + d]);
            auto rotate = [=](const bf16_t *row) {
                const float part = d < half ? -bf16_to_f32(row[d + half]) : bf16_to_f32(row[d - half]);
                return f32_to_bf16(bf16_to_f32(row[d]) * c + part * s);
            };
            const bf16_t *row = qkv + tok * 3 * H * D + h * D;
            const size_t out = (h * seq + tok) * D + d;
            qr[out] = rotate(row);
            kr[out] = rotate(row + H * D);
            if (vt) vt[(h * D + d) * seq + tok] = row[2 * H * D + d];
        });
    });
}

// Bidirectional attention with 72-wide heads: Qr, Kr [H, seq, 72], V read from
// QKV [seq, 3*H*72], O [seq, H*72]. One sub-group per (head, query), its lanes
// over the head dimension. P is rounded to BF16 for P*V, as on the other targets.
int atlas_intel_vit_attention_d72(
    void *raw, uint64_t q_ptr, uint64_t k_ptr, uint64_t qkv_ptr, uint64_t o_ptr,
    uint32_t seq, uint32_t H
) {
    if (seq == 0) return 0;
    constexpr uint32_t D = 72, SG = 16, STEPS = (D + SG - 1) / SG;
    const bf16_t *qr = bf(q_ptr), *kr = bf(k_ptr), *qkv = bf(qkv_ptr);
    bf16_t *o = bf(o_ptr);
    return submit(raw, [&](sycl::queue &queue) {
        queue.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> score(sycl::range<1>(seq), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>({H, (size_t)seq * SG}, {1, SG}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const auto sg = it.get_sub_group();
                    const size_t head = it.get_group(0), query = it.get_group(1);
                    const uint32_t lane = sg.get_local_linear_id();
                    const size_t stride = 3 * (size_t)H * D;
                    const bf16_t *q_row = qr + (head * seq + query) * D;
                    const bf16_t *k_base = kr + head * seq * D;
                    const bf16_t *v_base = qkv + 2 * (size_t)H * D + head * D;
                    const float scale = sycl::rsqrt((float)D);

                    float q[STEPS], out[STEPS];
                    for (uint32_t s = 0; s < STEPS; ++s) {
                        const uint32_t d = s * SG + lane;
                        q[s] = d < D ? bf16_to_f32(q_row[d]) : 0.0f;
                        out[s] = 0.0f;
                    }
                    float top = -INFINITY;
                    for (uint32_t j = 0; j < seq; ++j) {
                        const bf16_t *k = k_base + (size_t)j * D;
                        float dot = 0.0f;
                        for (uint32_t s = 0; s < STEPS; ++s) {
                            const uint32_t d = s * SG + lane;
                            if (d < D) dot += q[s] * bf16_to_f32(k[d]);
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                        if (lane == 0) score[j] = dot;
                        top = sycl::fmax(top, dot);
                    }
                    sycl::group_barrier(it.get_group());
                    float total = 0.0f;
                    for (uint32_t j = 0; j < seq; ++j) {
                        const bf16_t *v = v_base + (size_t)j * stride;
                        const float p = sycl::exp(score[j] - top);
                        const float rounded = bf16_to_f32(f32_to_bf16(p));
                        total += p;
                        for (uint32_t s = 0; s < STEPS; ++s) {
                            const uint32_t d = s * SG + lane;
                            if (d < D) out[s] += rounded * bf16_to_f32(v[d]);
                        }
                    }
                    bf16_t *dst = o + (query * H + head) * D;
                    for (uint32_t s = 0; s < STEPS; ++s) {
                        const uint32_t d = s * SG + lane;
                        if (d < D) dst[d] = f32_to_bf16(out[s] / total);
                    }
                });
        });
    });
}

// [grid_h * grid_w, D] -> [grid_h/m * grid_w/m, m*m*D]
int atlas_intel_vision_spatial_merge(
    void *raw, uint64_t src_ptr, uint64_t dst_ptr,
    uint32_t grid_h, uint32_t grid_w, uint32_t D, uint32_t m
) {
    if (m == 0) return -1;
    const size_t gw = grid_w / m, rows = (grid_h / m) * gw;
    if (rows == 0) return 0;
    const bf16_t *src = bf(src_ptr);
    bf16_t *dst = bf(dst_ptr);
    return submit(raw, [&](sycl::queue &q) {
        q.parallel_for(sycl::range<3>(rows, m * m, D), [=](sycl::id<3> i) {
            const size_t r = i[0] / gw * m + i[1] / m, c = i[0] % gw * m + i[1] % m;
            dst[(i[0] * m * m + i[1]) * D + i[2]] = src[(r * grid_w + c) * D + i[2]];
        });
    });
}

// Self-attention inside each window of four adjacent rows of QKV[4*windows, 3*H*D].
int atlas_intel_minicpmv_window_attention(
    void *raw, uint64_t qkv_ptr, uint64_t o_ptr, uint32_t windows, uint32_t H, uint32_t D
) {
    if (windows == 0) return 0;
    const bf16_t *qkv = bf(qkv_ptr);
    bf16_t *o = bf(o_ptr);
    return submit(raw, [&](sycl::queue &queue) {
        queue.parallel_for(sycl::range<3>(windows, 4, H), [=](sycl::id<3> i) {
            const size_t hidden = (size_t)H * D, stride = 3 * hidden;
            const bf16_t *window = qkv + i[0] * 4 * stride + i[2] * D;
            const bf16_t *q = window + i[1] * stride;
            float score[4], top = -INFINITY, total = 0.0f;
            const float scale = sycl::rsqrt((float)D);
            for (uint32_t j = 0; j < 4; ++j) {
                const bf16_t *k = window + j * stride + hidden;
                float s = 0.0f;
                for (uint32_t d = 0; d < D; ++d) s += bf16_to_f32(q[d]) * bf16_to_f32(k[d]);
                score[j] = s * scale;
                top = sycl::fmax(top, score[j]);
            }
            for (float &s : score) { s = sycl::exp(s - top); total += s; }
            bf16_t *dst = o + (i[0] * 4 + i[1]) * hidden + i[2] * D;
            for (uint32_t d = 0; d < D; ++d) {
                float v = 0.0f;
                for (uint32_t j = 0; j < 4; ++j)
                    v += score[j] * bf16_to_f32(window[j * stride + 2 * hidden + d]);
                dst[d] = f32_to_bf16(v / total);
            }
        });
    });
}

// The mean of each window's four rows.
int atlas_intel_minicpmv_window_mean(
    void *raw, uint64_t src_ptr, uint64_t dst_ptr, uint32_t windows, uint32_t D
) {
    if (windows == 0) return 0;
    const bf16_t *src = bf(src_ptr);
    bf16_t *dst = bf(dst_ptr);
    return submit(raw, [&](sycl::queue &q) {
        q.parallel_for(sycl::range<2>(windows, D), [=](sycl::id<2> i) {
            const bf16_t *s = src + i[0] * 4 * D + i[1];
            dst[i[0] * D + i[1]] = f32_to_bf16(
                0.25f * (bf16_to_f32(s[0]) + bf16_to_f32(s[D]) + bf16_to_f32(s[2 * D]) + bf16_to_f32(s[3 * D])));
        });
    });
}

} // extern "C"
