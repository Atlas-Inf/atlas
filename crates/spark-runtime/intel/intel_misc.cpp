// SPDX-License-Identifier: AGPL-3.0-only
//
// Intel Xe2 (Arc Pro B70) SYCL kernels for Qwen4-35B-A3B Wave 2 core ops:
//   - argmax_bf16, argmax_bf16_batch (lowest-index tie-break, bit-exact with CPU)
//   - bf16_add_inplace, bf16_residual_add, f32_residual_add
//   - embed_from_argmax, batched_embed, batched_embed_fp8_const
//   - rope_forward_mrope_interleaved
//   - reshape_and_cache_flash, paged_decode_attn (NHD layout, subgroup-16)

#include "intel_common.hpp"

static inline float fp8_e4m3_decode_fast(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    float v;
    if (e == 0u) v = static_cast<float>(m) * 0.001953125f;
    else if (e == 15u && m == 7u) v = 0.0f;
    else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        v = sycl::bit_cast<float>(bits);
    }
    return s ? -v : v;
}

extern "C" {

// Lowest-index tie-breaking BF16 argmax (bit-exact with Atlas host argmax_first_wins_f32)
int atlas_intel_argmax_bf16_batch(
    void *raw, uint64_t logits_ptr, uint64_t out_ptr,
    uint32_t rows, uint32_t n, uint32_t row_stride
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || rows == 0 || n == 0) return 0;
    const auto *logits = reinterpret_cast<const bf16_t *>(logits_ptr);
    auto *out = reinterpret_cast<uint32_t *>(out_ptr);
    constexpr uint32_t WG = 512; // 32 subgroup-16s
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_val(sycl::range<1>(WG / 16), cgh);
            sycl::local_accessor<uint32_t, 1> s_idx(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(rows * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t r = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const bf16_t *row = logits + (size_t)r * row_stride;

                    float best_v = -1e30f;
                    uint32_t best_i = 0xFFFFFFFFu;
                    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
                    const uint32_t n8 = aligned16 ? (n >> 3) : 0u;
                    const sycl::uint4 *row8 = reinterpret_cast<const sycl::uint4 *>(row);
                    for (uint32_t kv = tid; kv < n8; kv += WG) {
                        sycl::uint4 pk = row8[kv];
                        const bf16_t *b8 = reinterpret_cast<const bf16_t *>(&pk);
                        const uint32_t base = kv << 3;
                        #pragma unroll
                        for (uint32_t j = 0; j < 8u; ++j) {
                            float v = bf16_to_f32(b8[j]);
                            uint32_t idx = base + j;
                            if (v > best_v || (v == best_v && idx < best_i)) {
                                best_v = v;
                                best_i = idx;
                            }
                        }
                    }
                    for (uint32_t i = (n8 << 3) + tid; i < n; i += WG) {
                        float v = bf16_to_f32(row[i]);
                        if (v > best_v || (v == best_v && i < best_i)) {
                            best_v = v;
                            best_i = i;
                        }
                    }
                    // Subgroup-16 butterfly reduction with lowest-index tie-break
                    for (uint32_t off = 8; off > 0; off >>= 1) {
                        float ov = sycl::permute_group_by_xor(sg, best_v, off);
                        uint32_t oi = sycl::permute_group_by_xor(sg, best_i, off);
                        if (ov > best_v || (ov == best_v && oi < best_i)) {
                            best_v = ov;
                            best_i = oi;
                        }
                    }
                    if (sg.leader()) {
                        s_val[sg.get_group_linear_id()] = best_v;
                        s_idx[sg.get_group_linear_id()] = best_i;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid == 0) {
                        float fv = -1e30f;
                        uint32_t fi = 0xFFFFFFFFu;
                        for (uint32_t w = 0; w < WG / 16; ++w) {
                            float wv = s_val[w];
                            uint32_t wi = s_idx[w];
                            if (wv > fv || (wv == fv && wi < fi)) {
                                fv = wv;
                                fi = wi;
                            }
                        }
                        out[r] = fi;
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_bf16_add_inplace(void *raw, uint64_t dst_ptr, uint64_t src_ptr, uint32_t n) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || n == 0) return 0;
    auto *dst = reinterpret_cast<bf16_t *>(dst_ptr);
    const auto *src = reinterpret_cast<const bf16_t *>(src_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_wgs = (n + WG - 1) / WG;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t i = it.get_global_id(0);
                    if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_batched_embed(
    void *raw, uint64_t ids_ptr, uint64_t table_ptr, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t hidden_size
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *ids = reinterpret_cast<const uint32_t *>(ids_ptr);
    const auto *tbl = reinterpret_cast<const bf16_t *>(table_ptr);
    auto *out = reinterpret_cast<bf16_t *>(out_ptr);
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t t = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const uint32_t id = ids[t];
                    const bf16_t *src = tbl + (size_t)id * hidden_size;
                    bf16_t *dst = out + (size_t)t * hidden_size;
                    for (uint32_t i = tid; i < hidden_size; i += WG) dst[i] = src[i];
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_batched_embed_fp8_const(
    void *raw, uint64_t ids_ptr, uint64_t table_ptr, float scale, uint64_t out_ptr,
    uint32_t num_tokens, uint32_t hidden_size
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *ids = reinterpret_cast<const uint32_t *>(ids_ptr);
    const auto *tbl = reinterpret_cast<const uint8_t *>(table_ptr);
    auto *out = reinterpret_cast<bf16_t *>(out_ptr);
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t t = it.get_group(0);
                    const uint32_t tid = it.get_local_id(0);
                    const uint32_t row = ids[t];
                    const uint8_t *src = tbl + (size_t)row * hidden_size;
                    bf16_t *dst = out + (size_t)t * hidden_size;
                    for (uint32_t i = tid; i < hidden_size; i += WG) {
                        dst[i] = f32_to_bf16(fp8_e4m3_decode_fast(src[i]) * scale);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_rope_mrope_interleaved(
    void *raw,
    uint64_t q_ptr, uint64_t k_ptr,
    uint64_t pos_t_ptr, uint64_t pos_h_ptr, uint64_t pos_w_ptr,
    uint32_t batch, uint32_t seq_len, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t rotary_dim, float theta
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || batch == 0 || seq_len == 0) return 0;
    auto *Q = reinterpret_cast<bf16_t *>(q_ptr);
    auto *K = reinterpret_cast<bf16_t *>(k_ptr);
    const auto *pt = reinterpret_cast<const uint32_t *>(pos_t_ptr);
    const auto *ph = reinterpret_cast<const uint32_t *>(pos_h_ptr);
    const auto *pw = reinterpret_cast<const uint32_t *>(pos_w_ptr);
    const uint32_t half_rot = rotary_dim >> 1;
    const uint32_t total_heads = num_q_heads + num_kv_heads;
    const uint32_t total_toks = batch * seq_len;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(total_toks, total_heads * half_rot),
                    sycl::range<2>(1, half_rot)
                ),
                [=](sycl::nd_item<2> it) {
                    const uint32_t tok = it.get_group(0);
                    const uint32_t head_idx = it.get_group(1);
                    const uint32_t pair_idx = it.get_local_id(1);
                    const uint32_t sec = pair_idx % 3u;
                    const uint32_t abs_pos = (sec == 0u) ? pt[tok] : ((sec == 1u) ? ph[tok] : pw[tok]);
                    const double exp_d = static_cast<double>(2u * pair_idx) / static_cast<double>(rotary_dim);
                    const float freq = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), exp_d));
                    const float angle = static_cast<float>(abs_pos) * freq;
                    const float c = sycl::cos(angle);
                    const float s = sycl::sin(angle);
                    const bool is_q = head_idx < num_q_heads;
                    bf16_t *ptr = is_q
                        ? (Q + (size_t)tok * num_q_heads * head_dim + (size_t)head_idx * head_dim)
                        : (K + (size_t)tok * num_kv_heads * head_dim + (size_t)(head_idx - num_q_heads) * head_dim);
                    const float x0 = bf16_to_f32(ptr[pair_idx]);
                    const float x1 = bf16_to_f32(ptr[pair_idx + half_rot]);
                    ptr[pair_idx] = f32_to_bf16(x0 * c - x1 * s);
                    ptr[pair_idx + half_rot] = f32_to_bf16(x1 * c + x0 * s);
                });
        });
        return 0;
    } catch (...) { return -3; }
}

int atlas_intel_reshape_and_cache_flash(
    void *raw,
    uint64_t key_ptr, uint64_t val_ptr,
    uint64_t k_cache_ptr, uint64_t v_cache_ptr,
    uint64_t slot_map_ptr,
    uint32_t num_tokens, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t block_size, uint32_t key_stride, uint32_t val_stride
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_tokens == 0) return 0;
    const auto *key = reinterpret_cast<const bf16_t *>(key_ptr);
    const auto *val = reinterpret_cast<const bf16_t *>(val_ptr);
    auto *kc = reinterpret_cast<bf16_t *>(k_cache_ptr);
    auto *vc = reinterpret_cast<bf16_t *>(v_cache_ptr);
    const auto *slots = reinterpret_cast<const int64_t *>(slot_map_ptr);
    constexpr uint32_t WG = 256;
    const uint32_t n_elems = num_kv_heads * head_dim;
    const size_t cache_stride = (size_t)block_size * n_elems;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_tokens * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const uint32_t t = it.get_group(0);
                    const int64_t slot = slots[t];
                    if (slot < 0) return;
                    const uint32_t b_idx = static_cast<uint32_t>(slot / block_size);
                    const uint32_t b_off = static_cast<uint32_t>(slot % block_size);
                    const bf16_t *ks = key + (size_t)t * key_stride;
                    const bf16_t *vs = val + (size_t)t * val_stride;
                    bf16_t *kd = kc + (size_t)b_idx * cache_stride + (size_t)b_off * n_elems;
                    bf16_t *vd = vc + (size_t)b_idx * cache_stride + (size_t)b_off * n_elems;
                    for (uint32_t i = it.get_local_id(0); i < n_elems; i += WG) {
                        kd[i] = ks[i];
                        vd[i] = vs[i];
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Subgroup-16 online-softmax Paged Decode Attention (NHD BF16 cache, GQA, sliding window)
int atlas_intel_paged_decode_attn(
    void *raw,
    uint64_t q_ptr, uint64_t kc_ptr, uint64_t vc_ptr, uint64_t o_ptr,
    uint64_t bt_ptr, uint64_t lens_ptr,
    uint32_t num_seqs, uint32_t max_blocks_per_seq,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t block_size, float inv_sqrt_d, uint32_t q_stride, uint32_t sliding_window
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || num_seqs == 0) return 0;
    const auto *Q = reinterpret_cast<const bf16_t *>(q_ptr);
    const auto *Kc = reinterpret_cast<const bf16_t *>(kc_ptr);
    const auto *Vc = reinterpret_cast<const bf16_t *>(vc_ptr);
    auto *O = reinterpret_cast<bf16_t *>(o_ptr);
    const auto *bt = reinterpret_cast<const int32_t *>(bt_ptr);
    const auto *lens = reinterpret_cast<const int32_t *>(lens_ptr);
    constexpr uint32_t WG = 256; // 16 subgroup-16s split KV positions!
    const uint32_t gqa = num_q_heads / num_kv_heads;
    const size_t row_stride_kv = (size_t)num_kv_heads * head_dim;
    const size_t page_stride_kv = (size_t)block_size * row_stride_kv;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_q(sycl::range<1>(head_dim), cgh);
            sycl::local_accessor<float, 1> s_o(sycl::range<1>((WG / 16) * head_dim), cgh);
            sycl::local_accessor<float, 1> s_m(sycl::range<1>(WG / 16), cgh);
            sycl::local_accessor<float, 1> s_l(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(num_seqs, num_q_heads * WG), sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const uint32_t seq = it.get_group(0);
                    const uint32_t qh = it.get_group(1);
                    const uint32_t tid = it.get_local_id(1);
                    const uint32_t sg_id = sg.get_group_linear_id();
                    const uint32_t lane = sg.get_local_linear_id();
                    const uint32_t num_sgs = WG / 16;

                    const uint32_t seq_len = static_cast<uint32_t>(lens[seq]);
                    if (seq_len == 0) return;
                    const uint32_t win_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
                    const uint32_t kvh = qh / gqa;
                    const int32_t *my_bt = bt + (size_t)seq * max_blocks_per_seq;
                    const bf16_t *qr = Q + (size_t)seq * q_stride + (size_t)qh * head_dim;
                    for (uint32_t d = tid; d < head_dim; d += WG) s_q[d] = bf16_to_f32(qr[d]);
                    sycl::group_barrier(it.get_group());

                    const uint32_t attended = seq_len - win_start;
                    const uint32_t chunk = (attended + num_sgs - 1) / num_sgs;
                    const uint32_t start = win_start + sg_id * chunk;
                    const uint32_t end = sycl::min(start + chunk, seq_len);

                    float m = -1e30f;
                    float l = 0.0f;
                    float o_acc[16]; // up to head_dim=256 (256 / 16 lanes = 16 elems/lane)
                    const uint32_t d_per_lane = head_dim / 16;
                    for (uint32_t i = 0; i < d_per_lane; ++i) o_acc[i] = 0.0f;

                    for (uint32_t pos = start; pos < end; ++pos) {
                        const uint32_t pb = static_cast<uint32_t>(my_bt[pos / block_size]);
                        const uint32_t bo = pos % block_size;
                        const size_t off = (size_t)pb * page_stride_kv + (size_t)bo * row_stride_kv + (size_t)kvh * head_dim;
                        const bf16_t *kr = Kc + off;
                        const bf16_t *vr = Vc + off;
                        float dot = 0.0f;
                        for (uint32_t i = 0; i < d_per_lane; ++i) {
                            const uint32_t d = lane + i * 16;
                            dot += s_q[d] * bf16_to_f32(kr[d]);
                        }
                        float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * inv_sqrt_d;
                        float m_new = sycl::fmax(m, score);
                        float exp_old = sycl::exp(m - m_new);
                        float p = sycl::exp(score - m_new);
                        l = l * exp_old + p;
                        for (uint32_t i = 0; i < d_per_lane; ++i) {
                            const uint32_t d = lane + i * 16;
                            o_acc[i] = o_acc[i] * exp_old + p * bf16_to_f32(vr[d]);
                        }
                        m = m_new;
                    }
                    if (lane == 0) { s_m[sg_id] = m; s_l[sg_id] = l; }
                    for (uint32_t i = 0; i < d_per_lane; ++i) {
                        s_o[(size_t)sg_id * head_dim + lane + i * 16] = o_acc[i];
                    }
                    sycl::group_barrier(it.get_group());

                    // Merge across all 16 subgroups cleanly in FP32
                    bf16_t *out_r = O + (size_t)seq * num_q_heads * head_dim + (size_t)qh * head_dim;
                    for (uint32_t d = tid; d < head_dim; d += WG) {
                        float mg = -1e30f;
                        for (uint32_t w = 0; w < num_sgs; ++w) mg = sycl::fmax(mg, s_m[w]);
                        float lg = 0.0f, og = 0.0f;
                        for (uint32_t w = 0; w < num_sgs; ++w) {
                            if (s_l[w] > 0.0f) {
                                float alpha = sycl::exp(s_m[w] - mg);
                                lg += s_l[w] * alpha;
                                og += s_o[(size_t)w * head_dim + d] * alpha;
                            }
                        }
                        out_r[d] = f32_to_bf16((lg > 0.0f) ? (og / lg) : 0.0f);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}


int atlas_intel_argmax_fp32(void *raw, uint64_t logits_ptr, uint64_t out_ptr, uint32_t n) {
    try {
        auto *c = static_cast<AtlasIntelCtx *>(raw);
        auto *L = reinterpret_cast<const float *>(logits_ptr);
        auto *O = reinterpret_cast<uint32_t *>(out_ptr);
        constexpr uint32_t WG = 256;
        c->q.submit([&](sycl::handler &h) {
            auto sv = sycl::local_accessor<float, 1>(16, h);
            auto si = sycl::local_accessor<uint32_t, 1>(16, h);
            h.parallel_for(sycl::nd_range<1>(WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t lid = it.get_local_id(0);
                    float bv = -1e38f;
                    uint32_t bi = n;
                    for (uint32_t i = lid; i < n; i += WG) {
                        float v = L[i];
                        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
                    }
                    auto sg = it.get_sub_group();
                    float sg_max = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                    uint32_t cand = (bv == sg_max) ? bi : n;
                    uint32_t sg_idx = sycl::reduce_over_group(sg, cand, sycl::minimum<uint32_t>());
                    if (sg.leader()) { sv[sg.get_group_linear_id()] = sg_max; si[sg.get_group_linear_id()] = sg_idx; }
                    sycl::group_barrier(it.get_group());
                    if (lid == 0) {
                        float fv = -1e38f; uint32_t fi = n;
                        for (uint32_t w = 0; w < 16; ++w) {
                            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) { fv = sv[w]; fi = si[w]; }
                        }
                        *O = (fi < n) ? fi : 0;
                    }
                });
        });
        return 0;
    } catch (...) { return -1; }
}

} // extern "C"

extern "C" int atlas_intel_transpose_u8(
    void* ctx_ptr, const void* src_p, void* dst_p,
    uint32_t rows, uint32_t cols) {
  auto* ctx = static_cast<AtlasIntelCtx*>(ctx_ptr);
  const auto* src = static_cast<const uint8_t*>(src_p);
  auto* dst = static_cast<uint8_t*>(dst_p);
  if (rows == 0 || cols == 0) return 0;
  uint32_t gx = (cols + 31u) / 32u;
  uint32_t gy = (rows + 31u) / 32u;
  ctx->q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> tile(sycl::range<1>(32 * 33), h);
    h.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(gy * 8u, gx * 32u), sycl::range<2>(8u, 32u)),
        [=](sycl::nd_item<2> it) {
          uint32_t by = it.get_group(0), bx = it.get_group(1);
          uint32_t ly = it.get_local_id(0), lx = it.get_local_id(1);
          uint32_t x = bx * 32u + lx;
          uint32_t y0 = by * 32u + ly;
          for (uint32_t j = 0; j < 32u; j += 8u) {
            uint32_t y = y0 + j;
            if (y < rows && x < cols) {
              tile[(ly + j) * 33u + lx] = src[(size_t)y * cols + x];
            }
          }
          sycl::group_barrier(it.get_group());
          uint32_t tx = by * 32u + lx;
          uint32_t ty0 = bx * 32u + ly;
          for (uint32_t j = 0; j < 32u; j += 8u) {
            uint32_t ty = ty0 + j;
            if (ty < cols && tx < rows) {
              dst[(size_t)ty * rows + tx] = tile[lx * 33u + (ly + j)];
            }
          }
        });
  });
  return 0;
}

extern "C" int atlas_intel_moe_transpose_u8_batched(
    void* ctx_ptr, const void* src_ptrs_p, const void* dst_ptrs_p,
    uint32_t rows, uint32_t cols, uint32_t num_experts) {
  auto* ctx = static_cast<AtlasIntelCtx*>(ctx_ptr);
  const auto* src_ptrs = static_cast<const uint64_t*>(src_ptrs_p);
  const auto* dst_ptrs = static_cast<const uint64_t*>(dst_ptrs_p);
  if (rows == 0 || cols == 0 || num_experts == 0) return 0;
  uint32_t gx = (cols + 31u) / 32u;
  uint32_t gy = (rows + 31u) / 32u;
  ctx->q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> tile(sycl::range<1>(32 * 33), h);
    h.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(num_experts, gy * 8u, gx * 32u), sycl::range<3>(1u, 8u, 32u)),
        [=](sycl::nd_item<3> it) {
          uint32_t e = it.get_group(0), by = it.get_group(1), bx = it.get_group(2);
          uint32_t ly = it.get_local_id(1), lx = it.get_local_id(2);
          const auto* src = reinterpret_cast<const uint8_t*>(src_ptrs[e]);
          auto* dst = reinterpret_cast<uint8_t*>(dst_ptrs[e]);
          uint32_t x = bx * 32u + lx;
          uint32_t y0 = by * 32u + ly;
          for (uint32_t j = 0; j < 32u; j += 8u) {
            uint32_t y = y0 + j;
            if (y < rows && x < cols) {
              tile[(ly + j) * 33u + lx] = src[(size_t)y * cols + x];
            }
          }
          sycl::group_barrier(it.get_group());
          uint32_t tx = by * 32u + lx;
          uint32_t ty0 = bx * 32u + ly;
          for (uint32_t j = 0; j < 32u; j += 8u) {
            uint32_t ty = ty0 + j;
            if (ty < cols && tx < rows) {
              dst[(size_t)ty * rows + tx] = tile[lx * 33u + (ly + j)];
            }
          }
        });
  });
  return 0;
}
