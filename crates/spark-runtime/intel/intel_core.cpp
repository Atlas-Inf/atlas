// SPDX-License-Identifier: AGPL-3.0-only
#include "intel_common.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <sycl/ext/oneapi/experimental/graph.hpp>

namespace sycl_graph = sycl::ext::oneapi::experimental;
using IntelModGraph = sycl_graph::command_graph<sycl_graph::graph_state::modifiable>;
using IntelExecGraph = sycl_graph::command_graph<sycl_graph::graph_state::executable>;

static bool intel_graphs_disabled() {
    static const bool disabled = []() {
        const char *ng = std::getenv("ATLAS_INTEL_NO_GRAPH");
        if (ng && std::strcmp(ng, "1") == 0) return true;
        const char *pr = std::getenv("ATLAS_INTEL_PROFILE");
        if (pr && std::strcmp(pr, "1") == 0) return true;
        return false;
    }();
    return disabled;
}

extern "C" {

void *atlas_intel_init(char *name_buf, size_t name_cap, uint64_t *total_mem_out, uint32_t *sm_out) {
    try {
        // ATLAS_INTEL_DEVICE=cpu: the OpenCL CPU device, to run kernel tests
        // without the GPU (needs a library built with INTEL_LIB_DEVICE=cpu).
        const char *want = std::getenv("ATLAS_INTEL_DEVICE");
        const bool cpu = want && std::strcmp(want, "cpu") == 0;
        std::vector<sycl::device> gpus = sycl::device::get_devices(
            cpu ? sycl::info::device_type::cpu : sycl::info::device_type::gpu);
        if (gpus.empty()) return nullptr;
        // Prefer discrete Intel Arc Pro B70 over Lunar Lake iGPU.
        sycl::device chosen = gpus[0];
        for (const auto &d : gpus) {
            std::string n = d.get_info<sycl::info::device::name>();
            if (n.find("B70") != std::string::npos || n.find("Battlemage") != std::string::npos) {
                chosen = d;
                break;
            }
        }
        sycl::context ctx(chosen);
        sycl::queue q(ctx, chosen, sycl::property::queue::in_order{});
        auto *h = new AtlasIntelCtx{
            chosen, ctx, q,
            chosen.get_info<sycl::info::device::global_mem_size>(),
            chosen.get_info<sycl::info::device::max_compute_units>(),
            chosen.get_info<sycl::info::device::name>(),
            nullptr, false,
            sycl::malloc_device<uint32_t>(1, q),
            sycl::malloc_device<uint32_t>(256, q),
            sycl::malloc_device<uint32_t>(256, q),
            sycl::malloc_device<uint32_t>(256 * 16, q)
        };
        if (name_buf && name_cap > 0) {
            std::snprintf(name_buf, name_cap, "%s", h->name.c_str());
        }
        if (total_mem_out) *total_mem_out = h->total_mem;
        if (sm_out) *sm_out = h->max_compute_units;
        return h;
    } catch (...) {
        return nullptr;
    }
}

void atlas_intel_destroy(void *raw) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return;
    if (h->capturing && h->active_graph) {
        auto *g = static_cast<IntelModGraph *>(h->active_graph);
        try { g->end_recording(h->q); } catch (...) {}
        delete g;
        h->active_graph = nullptr;
        h->capturing = false;
    }
    try { h->q.wait(); } catch (...) {}
    try {
        if (h->moe_uniq_num) sycl::free(h->moe_uniq_num, h->q);
        if (h->moe_uniq_eid) sycl::free(h->moe_uniq_eid, h->q);
        if (h->moe_uniq_cnt) sycl::free(h->moe_uniq_cnt, h->q);
        if (h->moe_uniq_routes) sycl::free(h->moe_uniq_routes, h->q);
    } catch (...) {}
    delete h;
}

uint64_t atlas_intel_alloc(void *raw, size_t bytes) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || bytes == 0) return 0;
    try {
        void *p = sycl::malloc_device(bytes, h->dev, h->ctx);
        return reinterpret_cast<uint64_t>(p);
    } catch (...) { return 0; }
}

void atlas_intel_free(void *raw, uint64_t ptr) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || ptr == 0) return;
    try { sycl::free(reinterpret_cast<void *>(ptr), h->ctx); } catch (...) {}
}

int atlas_intel_h2d(void *raw, const void *src, uint64_t dst, size_t bytes) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (bytes == 0) return 0;
    if (h->capturing) return -900;
    try { h->q.memcpy(reinterpret_cast<void *>(dst), src, bytes).wait(); return 0; }
    catch (...) { return -2; }
}

int atlas_intel_d2h(void *raw, uint64_t src, void *dst, size_t bytes) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (bytes == 0) return 0;
    if (h->capturing) return -900;
    try { h->q.memcpy(dst, reinterpret_cast<const void *>(src), bytes).wait(); return 0; }
    catch (...) { return -2; }
}

int atlas_intel_d2d(void *raw, uint64_t src, uint64_t dst, size_t bytes) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (bytes == 0) return 0;
    try { h->q.memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), bytes); return 0; }
    catch (...) { return -2; }
}

int atlas_intel_memset(void *raw, uint64_t dst, uint8_t val, size_t bytes, int sync) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (bytes == 0) return 0;
    if (sync && h->capturing) return -900;
    try {
        auto ev = h->q.memset(reinterpret_cast<void *>(dst), static_cast<int>(val), bytes);
        if (sync) ev.wait();
        return 0;
    } catch (...) { return -2; }
}

int atlas_intel_sync(void *raw) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (h->capturing) return -900;
    try { h->q.wait_and_throw(); return 0; }
    catch (...) { return -2; }
}

// ── Wave 7I: Native SYCL command_graph capture & replay ──
int atlas_intel_graph_begin_capture(void *raw) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (intel_graphs_disabled()) return 0;
    if (h->capturing) return -2;
    try {
        auto *g = new IntelModGraph(h->ctx, h->dev);
        g->begin_recording(h->q);
        h->active_graph = g;
        h->capturing = true;
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[INTEL_GRAPH] begin_capture exception: %s\n", e.what());
        return -3;
    } catch (...) {
        return -3;
    }
}

int atlas_intel_graph_end_capture(void *raw, uint64_t *out_exec) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || !out_exec) return -1;
    *out_exec = 0;
    if (!h->capturing || !h->active_graph) return 0;
    auto *g = static_cast<IntelModGraph *>(h->active_graph);
    h->active_graph = nullptr;
    h->capturing = false;
    try {
        g->end_recording(h->q);
        if (g->get_nodes().empty()) {
            delete g;
            *out_exec = 0;
            return 0;
        }
        auto *eg = new IntelExecGraph(g->finalize());
        delete g;
        *out_exec = reinterpret_cast<uint64_t>(eg);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[INTEL_GRAPH] end_capture exception: %s\n", e.what());
        delete g;
        *out_exec = 0;
        return -3;
    } catch (...) {
        delete g;
        *out_exec = 0;
        return -3;
    }
}

void atlas_intel_graph_abort_capture(void *raw) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h || !h->capturing || !h->active_graph) return;
    auto *g = static_cast<IntelModGraph *>(h->active_graph);
    h->active_graph = nullptr;
    h->capturing = false;
    try { g->end_recording(h->q); } catch (...) {}
    delete g;
}

int atlas_intel_graph_launch(void *raw, uint64_t exec_graph) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    if (exec_graph == 0) return 0;
    try {
        auto *eg = reinterpret_cast<IntelExecGraph *>(exec_graph);
        h->q.ext_oneapi_graph(*eg);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[INTEL_GRAPH] launch exception: %s\n", e.what());
        return -4;
    } catch (...) {
        return -4;
    }
}

void atlas_intel_graph_destroy(uint64_t exec_graph) {
    if (exec_graph == 0) return;
    try {
        delete reinterpret_cast<IntelExecGraph *>(exec_graph);
    } catch (...) {}
}

// BF16 RMSNorm (offset 1+w): out[r, d] = x[r, d] / sqrt(mean(x^2)+eps) * (1 + w[d])
int atlas_intel_rms_norm_bf16(
    void *raw, uint64_t x_ptr, uint64_t w_ptr, uint64_t out_ptr,
    uint32_t rows, uint32_t hidden, float eps
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    const auto *x = reinterpret_cast<const bf16_t *>(x_ptr);
    const auto *w = reinterpret_cast<const bf16_t *>(w_ptr);
    auto *out = reinterpret_cast<bf16_t *>(out_ptr);
    constexpr uint32_t WG = 256;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(WG / 16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(rows * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    uint32_t row = it.get_group(0);
                    uint32_t tid = it.get_local_id(0);
                    const bf16_t *xr = x + (size_t)row * hidden;
                    bf16_t *yr = out + (size_t)row * hidden;
                    float acc = 0.0f;
                    for (uint32_t d = tid; d < hidden; d += WG) {
                        float v = bf16_to_f32(xr[d]);
                        acc += v * v;
                    }
                    float sum = sg16_block_sum(it, acc, red.get_multi_ptr<sycl::access::decorated::no>().get());
                    float inv = sycl::rsqrt(sum / static_cast<float>(hidden) + eps);
                    for (uint32_t d = tid; d < hidden; d += WG) {
                        yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv * (1.0f + bf16_to_f32(w[d])));
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// Authentic NVFP4 W4A16 decode GEMV (v7: SLM s_A + SLM s_lut + ulong2 + SGS=16, R=2 -> 590 GB/s, 97% peak!)
int atlas_intel_w4a16_gemv(
    void *raw, uint64_t a_ptr, uint64_t bp_ptr, uint64_t bs_ptr,
    uint64_t c_ptr, uint32_t N, uint32_t K, float scale2
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    const auto *A = reinterpret_cast<const bf16_t *>(a_ptr);
    const auto *Bp = reinterpret_cast<const uint8_t *>(bp_ptr);
    const auto *Bs = reinterpret_cast<const uint8_t *>(bs_ptr);
    auto *C = reinterpret_cast<bf16_t *>(c_ptr);
    constexpr int SG = 16;
    constexpr int SGS = 16;
    constexpr int R = 2;
    constexpr int WG = SG * SGS;
    constexpr int ROWS_PER_WG = SGS * R;
    const uint32_t num_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const uint32_t k_packed = K >> 1;
    const uint32_t k_groups = K >> 4;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<bf16_t, 1> s_A(sycl::range<1>(K), cgh);
            sycl::local_accessor<float, 1> s_lut(sycl::range<1>(16), cgh);
            sycl::local_accessor<float, 1> s_fp8(sycl::range<1>(256), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    uint32_t lid = it.get_local_id(0);
                    uint32_t sg_id = sg.get_group_linear_id();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t base_row = it.get_group(0) * ROWS_PER_WG + sg_id * R;
                    if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                    for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                    for (uint32_t k = lid; k < K; k += WG) s_A[k] = A[k];
                    sycl::group_barrier(it.get_group());

                    float acc[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

                    // Each lane handles 32 weights (2 groups of 16 = 16 bytes = ulong2) per iteration
                    for (uint32_t g = lane * 2; g < k_groups; g += SG * 2) {
                        uint32_t k0 = g * 16;
                        float a_lo[16], a_hi[16];
                        const bf16_t *sA_raw = s_A.get_multi_ptr<sycl::access::decorated::no>().get();
                        const sycl::uint4 *sA_vec = reinterpret_cast<const sycl::uint4 *>(sA_raw + k0);
                        #pragma unroll
                        for (int qv = 0; qv < 4; ++qv) {
                            sycl::uint4 packed_a = sA_vec[qv];
                            const bf16_t *pa = reinterpret_cast<const bf16_t *>(&packed_a);
                            float *dst = (qv < 2) ? (a_lo + qv * 8) : (a_hi + (qv - 2) * 8);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) dst[j] = bf16_to_f32(pa[j]);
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
                                uint32_t byte0 = (p0 >> (b * 8)) & 0xFFu;
                                uint32_t byte1 = (p1 >> (b * 8)) & 0xFFu;
                                d0 += s_lut[byte0 & 0xFu] * a_lo[b * 2]
                                    + s_lut[(byte0 >> 4) & 0xFu] * a_lo[b * 2 + 1];
                                d1 += s_lut[byte1 & 0xFu] * a_hi[b * 2]
                                    + s_lut[(byte1 >> 4) & 0xFu] * a_hi[b * 2 + 1];
                            }
                            acc[r] += d0 * sc0 + d1 * sc1;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        uint32_t row = base_row + r;
                        float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0 && row < N) C[row] = f32_to_bf16(sum * scale2);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// W4A16 decode GEMV whose activation is silu(gate) * up, fused inline.
// Same NVFP4 layout and reduction shape as atlas_intel_w4a16_gemv above.
int atlas_intel_w4a16_gemv_silu_input(
    void *raw, uint64_t gate_ptr, uint64_t up_ptr, uint64_t bp_ptr, uint64_t bs_ptr,
    float scale2, uint64_t c_ptr, uint32_t N, uint32_t K
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    const auto *gate = reinterpret_cast<const bf16_t *>(gate_ptr);
    const auto *up = reinterpret_cast<const bf16_t *>(up_ptr);
    const auto *Bp = reinterpret_cast<const uint8_t *>(bp_ptr);
    const auto *Bs = reinterpret_cast<const uint8_t *>(bs_ptr);
    auto *C = reinterpret_cast<bf16_t *>(c_ptr);
    constexpr int SG = 16;
    constexpr int SGS = 16;
    constexpr int R = 2;
    constexpr int WG = SG * SGS;
    constexpr int ROWS_PER_WG = SGS * R;
    const uint32_t num_wgs = (N + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const uint32_t k_packed = K >> 1;
    const uint32_t k_groups = K >> 4;
    try {
        h->q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> s_A(sycl::range<1>(K), cgh);
            sycl::local_accessor<float, 1> s_lut(sycl::range<1>(16), cgh);
            sycl::local_accessor<float, 1> s_fp8(sycl::range<1>(256), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_wgs * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    uint32_t lid = it.get_local_id(0);
                    uint32_t sg_id = sg.get_group_linear_id();
                    uint32_t lane = sg.get_local_linear_id();
                    uint32_t base_row = it.get_group(0) * ROWS_PER_WG + sg_id * R;
                    if (lid < 16) s_lut[lid] = ATLAS_E2M1_LUT[lid];
                    for (uint32_t fi = lid; fi < 256; fi += WG) s_fp8[fi] = e4m3_to_f32(static_cast<uint8_t>(fi));
                    for (uint32_t k = lid; k < K; k += WG) {
                        float g = bf16_to_f32(gate[k]);
                        s_A[k] = fast_silu(g) * bf16_to_f32(up[k]);
                    }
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
                                uint32_t byte0 = (p0 >> (b * 8)) & 0xFFu;
                                uint32_t byte1 = (p1 >> (b * 8)) & 0xFFu;
                                d0 += s_lut[byte0 & 0xFu] * a_lo[b * 2]
                                    + s_lut[(byte0 >> 4) & 0xFu] * a_lo[b * 2 + 1];
                                d1 += s_lut[byte1 & 0xFu] * a_hi[b * 2]
                                    + s_lut[(byte1 >> 4) & 0xFu] * a_hi[b * 2 + 1];
                            }
                            acc[r] += d0 * sc0 + d1 * sc1;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        uint32_t row = base_row + r;
                        float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0 && row < N) C[row] = f32_to_bf16(sum * scale2);
                    }
                });
        });
        return 0;
    } catch (...) { return -3; }
}

// oneMKL BF16 XMX GEMM: C[M, N] = A[M, K] * B[N, K]^T (row-major)
int atlas_intel_gemm_bf16(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr,
    int64_t M, int64_t N, int64_t K
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    try {
        using namespace oneapi::mkl::blas;
        // Row-major C[M,N] = A[M,K] * B[N,K]^T  <==>  Col-major C^T[N,M] = B[K,N]^T * A^T[K,M]
        column_major::gemm(
            h->q,
            oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans,
            N, M, K,
            1.0f,
            reinterpret_cast<const bf16_t *>(b_ptr), K,
            reinterpret_cast<const bf16_t *>(a_ptr), K,
            0.0f,
            reinterpret_cast<bf16_t *>(c_ptr), N
        );
        return 0;
    } catch (...) { return -4; }
}

// oneMKL BF16 XMX GEMM (non-transposed weight): C[M, N] = A[M, K] * B[K, N] (row-major)
int atlas_intel_gemm_bf16_n(
    void *raw, uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr,
    int64_t M, int64_t N, int64_t K
) {
    auto *h = reinterpret_cast<AtlasIntelCtx *>(raw);
    if (!h) return -1;
    try {
        using namespace oneapi::mkl::blas;
        // Row-major C[M,N] = A[M,K] * B[K,N]  <==>  Col-major C^T[N,M] = B^T[N,K] * A^T[K,M]
        column_major::gemm(
            h->q,
            oneapi::mkl::transpose::nontrans,
            oneapi::mkl::transpose::nontrans,
            N, M, K,
            1.0f,
            reinterpret_cast<const bf16_t *>(b_ptr), N,
            reinterpret_cast<const bf16_t *>(a_ptr), K,
            0.0f,
            reinterpret_cast<bf16_t *>(c_ptr), N
        );
        return 0;
    } catch (...) { return -4; }
}

} // extern "C"

static AtlasIntelCtx *g_atlas_intel_default_ctx = nullptr;

extern "C" {
void atlas_intel_register_default_ctx(void *raw) {
    g_atlas_intel_default_ctx = static_cast<AtlasIntelCtx *>(raw);
}

void *atlas_intel_malloc_host(size_t bytes) {
    try {
        AtlasIntelCtx *c = g_atlas_intel_default_ctx;
        if (!c) return nullptr;
        return sycl::aligned_alloc_host(4096, bytes, c->q);
    } catch (...) {
        return nullptr;
    }
}

void atlas_intel_free_host(void *ptr) {
    try {
        AtlasIntelCtx *c = g_atlas_intel_default_ctx;
        if (c && ptr) sycl::free(ptr, c->q);
    } catch (...) {}
}
}
