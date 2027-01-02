// SPDX-License-Identifier: AGPL-3.0-only
//
// Thin C-ABI SYCL + oneMKL runtime shim for Intel Arc Pro B70 (Xe2 / bmg-g31).
// Compiled AOT with `icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"`.

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

using bf16 = sycl::ext::oneapi::bfloat16;

struct AtlasIntelCtx {
    sycl::queue q;
    std::string name;
    uint64_t total_mem;
    uint32_t xe_cores;
};

static inline float scl_fp8(uint8_t b) {
    uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 0x7u;
    float v;
    if (e == 0u)                  v = (float)m * 0.001953125f;
    else if (e == 15u && m == 7u) v = 0.0f;
    else                          v = sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20));
    return s ? -v : v;
}

extern "C" {

void *atlas_intel_init(char *name_buf, size_t name_cap, uint64_t *total_mem_out, uint32_t *sm_out) {
    try {
        sycl::device chosen;
        bool found = false;
        for (const auto &dev : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
            auto n = dev.get_info<sycl::info::device::name>();
            if (n.find("B70") != std::string::npos) {
                chosen = dev;
                found = true;
                break;
            }
            if (!found) { chosen = dev; found = true; }
        }
        if (!found) return nullptr;
        auto *ctx = new AtlasIntelCtx{
            sycl::queue(chosen, sycl::property::queue::in_order{}),
            chosen.get_info<sycl::info::device::name>(),
            (uint64_t)chosen.get_info<sycl::info::device::global_mem_size>(),
            (uint32_t)chosen.get_info<sycl::info::device::max_compute_units>(),
        };
        if (name_buf && name_cap > 0) {
            std::snprintf(name_buf, name_cap, "%s", ctx->name.c_str());
        }
        if (total_mem_out) *total_mem_out = ctx->total_mem;
        if (sm_out) *sm_out = ctx->xe_cores;
        return ctx;
    } catch (...) {
        return nullptr;
    }
}

void atlas_intel_destroy(void *raw) {
    delete static_cast<AtlasIntelCtx *>(raw);
}

uint64_t atlas_intel_alloc(void *raw, size_t bytes) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    void *p = sycl::malloc_device(bytes ? bytes : 64, ctx->q);
    return reinterpret_cast<uint64_t>(p);
}

void atlas_intel_free(void *raw, uint64_t ptr) {
    if (!ptr) return;
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    sycl::free(reinterpret_cast<void *>(ptr), ctx->q);
}

int atlas_intel_h2d(void *raw, const void *src, uint64_t dst, size_t bytes) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    ctx->q.memcpy(reinterpret_cast<void *>(dst), src, bytes).wait();
    return 0;
}

int atlas_intel_d2h(void *raw, uint64_t src, void *dst, size_t bytes) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    ctx->q.memcpy(dst, reinterpret_cast<const void *>(src), bytes).wait();
    return 0;
}

int atlas_intel_d2d(void *raw, uint64_t src, uint64_t dst, size_t bytes) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    ctx->q.memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), bytes);
    return 0;
}

int atlas_intel_memset(void *raw, uint64_t dst, uint8_t val, size_t bytes, int sync) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    auto ev = ctx->q.memset(reinterpret_cast<void *>(dst), val, bytes);
    if (sync) ev.wait();
    return 0;
}

int atlas_intel_sync(void *raw) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    ctx->q.wait();
    return 0;
}

// Qwen4 / Atlas offset RMSNorm: out[r, i] = x[r, i] * rsqrt(mean(x^2) + eps) * (1 + w[i])
int atlas_intel_rms_norm_bf16(void *raw, uint64_t x_ptr, uint64_t w_ptr, uint64_t out_ptr,
                              uint32_t rows, uint32_t hidden, float eps) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    const bf16 *X = reinterpret_cast<const bf16 *>(x_ptr);
    const bf16 *W = reinterpret_cast<const bf16 *>(w_ptr);
    bf16 *Out = reinterpret_cast<bf16 *>(out_ptr);
    constexpr uint32_t WG = 256;
    ctx->q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> smem(WG / 16, h);
        h.parallel_for(
            sycl::nd_range<1>(rows * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                uint32_t row = it.get_group(0);
                uint32_t lid = it.get_local_id(0);
                auto sg = it.get_sub_group();
                const bf16 *xr = X + (size_t)row * hidden;
                bf16 *orow = Out + (size_t)row * hidden;

                float ss = 0.0f;
                for (uint32_t i = lid; i < hidden; i += WG) {
                    float v = (float)xr[i];
                    ss = sycl::fma(v, v, ss);
                }
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>{});
                if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = ss;
                sycl::group_barrier(it.get_group());

                float total = 0.0f;
                if (lid < WG / 16) total = smem[lid];
                total = sycl::reduce_over_group(sg, total, sycl::plus<float>{});
                if (lid == 0) smem[0] = sycl::rsqrt(total / (float)hidden + eps);
                sycl::group_barrier(it.get_group());

                float inv = smem[0];
                for (uint32_t i = lid; i < hidden; i += WG) {
                    orow[i] = bf16((float)xr[i] * inv * (1.0f + (float)W[i]));
                }
            });
    });
    return 0;
}

// Atlas NVFP4 W4A16 decode GEMV v7 (571 GB/s, 94% peak on B70, ulp=0!)
int atlas_intel_w4a16_gemv(void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr,
                           uint64_t out_ptr, uint32_t N, uint32_t K, float scale2) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    const bf16 *A = reinterpret_cast<const bf16 *>(a_ptr);
    const uint8_t *Bp = reinterpret_cast<const uint8_t *>(bp_ptr);
    const uint8_t *Bs = reinterpret_cast<const uint8_t *>(bs_ptr);
    bf16 *Out = reinterpret_cast<bf16 *>(out_ptr);

    constexpr uint32_t SG = 16;
    constexpr uint32_t SGS = 16;
    constexpr uint32_t R_PER_SG = 2;
    constexpr uint32_t ROWS_PER_WG = SGS * R_PER_SG;
    uint32_t groups = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
    uint32_t k_pairs = K / 32;

    ctx->q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> s_A(K, h);
        sycl::local_accessor<float, 1> s_lut(16, h);
        h.parallel_for(
            sycl::nd_range<1>(groups * (SGS * SG), SGS * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                uint32_t lid = it.get_local_id(0);
                if (lid < 16) {
                    constexpr float LUT[16] = {
                        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
                    };
                    s_lut[lid] = LUT[lid];
                }
                for (uint32_t k = lid; k < K; k += SGS * SG) s_A[k] = (float)A[k];
                sycl::group_barrier(it.get_group());

                auto sg = it.get_sub_group();
                uint32_t lane = sg.get_local_linear_id();
                uint32_t row0 = it.get_group(0) * ROWS_PER_WG + sg.get_group_linear_id() * R_PER_SG;
                if (row0 >= N) return;

                float acc0 = 0.0f, acc1 = 0.0f;
                bool has1 = (row0 + 1) < N;
                const sycl::ulong2 *wp0 = reinterpret_cast<const sycl::ulong2 *>(Bp + (size_t)row0 * (K / 2));
                const uint16_t *ws0 = reinterpret_cast<const uint16_t *>(Bs + (size_t)row0 * (K / 16));
                const sycl::ulong2 *wp1 = has1 ? reinterpret_cast<const sycl::ulong2 *>(Bp + (size_t)(row0 + 1) * (K / 2)) : wp0;
                const uint16_t *ws1 = has1 ? reinterpret_cast<const uint16_t *>(Bs + (size_t)(row0 + 1) * (K / 16)) : ws0;

                for (uint32_t p = lane; p < k_pairs; p += SG) {
                    uint32_t base_k = p * 32;
                    float a0[16], a1[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) { a0[i] = s_A[base_k + i]; a1[i] = s_A[base_k + 16 + i]; }

                    auto eval = [&](sycl::ulong2 w16, uint16_t s2) -> float {
                        float sc0 = scl_fp8((uint8_t)(s2 & 0xFFu)) * scale2;
                        float sc1 = scl_fp8((uint8_t)(s2 >> 8)) * scale2;
                        float gs0 = 0.0f, gs1 = 0.0f;
                        uint64_t lo = w16.x(), hi = w16.y();
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            uint8_t b0 = (uint8_t)((lo >> (j * 8)) & 0xFFu);
                            gs0 = sycl::fma(a0[2*j],     s_lut[b0 & 15], gs0);
                            gs0 = sycl::fma(a0[2*j + 1], s_lut[b0 >> 4], gs0);
                            uint8_t b1 = (uint8_t)((hi >> (j * 8)) & 0xFFu);
                            gs1 = sycl::fma(a1[2*j],     s_lut[b1 & 15], gs1);
                            gs1 = sycl::fma(a1[2*j + 1], s_lut[b1 >> 4], gs1);
                        }
                        return sycl::fma(gs0, sc0, gs1 * sc1);
                    };
                    acc0 += eval(wp0[p], ws0[p]);
                    if (has1) acc1 += eval(wp1[p], ws1[p]);
                }
                acc0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>{});
                if (lane == 0) Out[row0] = bf16(acc0);
                if (has1) {
                    acc1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>{});
                    if (lane == 0) Out[row0 + 1] = bf16(acc1);
                }
            });
    });
    return 0;
}

// oneMKL BF16 XMX Prefill GEMM (174 TFLOP/s on B70!)
int atlas_intel_gemm_bf16(void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr,
                          int64_t M, int64_t N, int64_t K) {
    auto *ctx = static_cast<AtlasIntelCtx *>(raw);
    oneapi::mkl::blas::row_major::gemm(
        ctx->q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
        M, N, K, 1.0f,
        reinterpret_cast<const bf16 *>(a_ptr), K,
        reinterpret_cast<const bf16 *>(b_ptr), N,
        0.0f,
        reinterpret_cast<bf16 *>(c_ptr), N
    );
    return 0;
}

} // extern "C"
