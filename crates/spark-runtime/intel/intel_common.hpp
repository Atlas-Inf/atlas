// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <oneapi/mkl.hpp>
#include <cstdint>
#include <cmath>
#include <cstring>

using bf16_t = sycl::ext::oneapi::bfloat16;

struct AtlasIntelCtx {
    sycl::device dev;
    sycl::context ctx;
    sycl::queue q;
    uint64_t total_mem;
    uint32_t max_compute_units;
    std::string name;
    // Wave 7I: native SYCL command_graph recording state.
    void *active_graph = nullptr;
    bool capturing = false;
    // Pre-allocated 18 KB MoE unique-expert dedup scratch (zero lazy alloc mid-capture).
    uint32_t *moe_uniq_num = nullptr;
    uint32_t *moe_uniq_eid = nullptr;
    uint32_t *moe_uniq_cnt = nullptr;
    uint32_t *moe_uniq_routes = nullptr;
};

static inline float bf16_to_f32(bf16_t v) { return static_cast<float>(v); }
static inline bf16_t f32_to_bf16(float v) { return bf16_t(v); }

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}
static inline float fast_silu(float x) {
    return x / (1.0f + sycl::exp(-x));
}

// IEEE FP32 block-wide reduction over subgroup-16 Xe2 workgroups (up to 1024 threads = 64 SGs).
template <int MAX_SGS = 64>
static inline float sg16_block_sum(
    const sycl::nd_item<1> &it,
    float val,
    float *smem_red
) {
    auto sg = it.get_sub_group();
    float s = sycl::reduce_over_group(sg, val, sycl::plus<float>());
    uint32_t sg_id = sg.get_group_linear_id();
    uint32_t sg_cnt = sg.get_group_linear_range();
    if (sg.leader()) smem_red[sg_id] = s;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
    for (uint32_t i = 0; i < sg_cnt; ++i) tot += smem_red[i];
    sycl::group_barrier(it.get_group());
    return tot;
}

static inline float e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp  = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0 && mant == 0) return sign ? -0.0f : 0.0f;
    if (exp == 15 && mant == 7) return 0.0f;
    float val = (exp == 0)
        ? sycl::ldexp(static_cast<float>(mant), -9)
        : sycl::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -val : val;
}

static constexpr float ATLAS_E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline uint8_t f32_to_e4m3(float v) {
    if (sycl::isnan(v)) return 0x7Fu;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float av = sycl::fabs(v);
    if (av >= 448.0f) return sign | 0x7Eu;
    if (av == 0.0f) return sign;
    int exp = 0;
    float m = sycl::frexp(av, &exp); // av = m * 2^exp, m in [0.5, 1)
    int e_unbiased = exp - 1;
    if (e_unbiased < -6) {
        int q = static_cast<int>(sycl::rint(av * 512.0f));
        if (q <= 0) return sign;
        if (q >= 8) return sign | 0x08u;
        return sign | static_cast<uint8_t>(q);
    }
    int e_biased = e_unbiased + 7;
    float scaled = (m * 2.0f - 1.0f) * 8.0f;
    int mant = static_cast<int>(sycl::rint(scaled));
    if (mant >= 8) { mant = 0; e_biased += 1; }
    if (e_biased >= 15 && mant >= 7) return sign | 0x7Eu;
    if (e_biased > 15) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((e_biased << 3) | (mant & 7));
}

static inline uint8_t f32_to_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float av = sycl::fabs(v);
    uint8_t code = 0u;
    if      (av < 0.25f) code = 0u;
    else if (av < 0.75f) code = 1u;
    else if (av < 1.25f) code = 2u;
    else if (av < 1.75f) code = 3u;
    else if (av < 2.50f) code = 4u;
    else if (av < 3.50f) code = 5u;
    else if (av < 5.00f) code = 6u;
    else                 code = 7u;
    return sign | code;
}
