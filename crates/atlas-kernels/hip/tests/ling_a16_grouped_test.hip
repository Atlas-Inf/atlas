// SPDX-License-Identifier: AGPL-3.0-only
// strix-hip ling_a16_grouped (WMMA) against a CPU reference with the gb10 kernel's numerics:
// out[r, j] = BF16(global_e * sum_k BF16(in[src(r), k]) * BF16(e2m1(w_e[j, k]) * e4m3(s_e[j, k / 16]))),
// rows r of expert e = offsets[e] .. offsets[e + 1], src through a permutation.
//   hipcc --offload-arch=gfx1151 -O2 -I crates/atlas-kernels/hip/compat -include hip/hip_runtime.h \
//         -include crates/atlas-kernels/hip/compat/cuda_bf16.h crates/atlas-kernels/hip/tests/ling_a16_grouped_test.hip
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../../../../kernels/gb10/ling-3.2-air/nvfp4/ling_a16_grouped.cu"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %s @%d\n", hipGetErrorString(e_), __LINE__); exit(2); } } while (0)

static float bf(float x) { uint32_t w; std::memcpy(&w, &x, 4); w = (w + 0x7fff + ((w >> 16) & 1)) & 0xffff0000u; float y; std::memcpy(&y, &w, 4); return y; }
static uint16_t bfbits(float x) { float y = bf(x); uint32_t w; std::memcpy(&w, &y, 4); return uint16_t(w >> 16); }
static float e2m1(int c) { static const float m[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return (c & 8 ? -1.f : 1.f) * m[c & 7]; }
static float e4m3(int b) { int s = b >> 7, e = (b >> 3) & 15, m = b & 7; float v = e == 0 ? std::ldexp(m / 8.f, -6) : (e == 15 && m == 7) ? 0.f : std::ldexp(1 + m / 8.f, e - 7); return s ? -v : v; }

int run(unsigned n, unsigned k, int experts, int tokens, unsigned seed) {
    srand(seed);
    std::vector<int> counts(experts);
    int total = 0;
    for (int e = 0; e < experts; e++) { counts[e] = (e % 7 == 3) ? 0 : rand() % 150; total += counts[e]; }
    std::vector<int> offsets(experts + 1, 0);
    for (int e = 0; e < experts; e++) offsets[e + 1] = offsets[e] + counts[e];
    std::vector<int> perm(total);
    for (int i = 0; i < total; i++) perm[i] = rand() % tokens;
    std::vector<uint16_t> in(size_t(tokens) * k);
    std::vector<float> inf(in.size());
    for (size_t i = 0; i < in.size(); i++) { float x = (rand() % 2001 - 1000) / 700.f; in[i] = bfbits(x); inf[i] = bf(x); }
    std::vector<std::vector<unsigned char>> w(experts), s(experts);
    std::vector<float> g(experts);
    std::vector<unsigned long long> wp(experts), sp(experts);
    for (int e = 0; e < experts; e++) {
        w[e].resize(size_t(n) * k / 2); s[e].resize(size_t(n) * k / 16);
        for (auto& b : w[e]) b = rand() & 0xff;
        for (auto& b : s[e]) b = (rand() % 6 + 4) << 3 | (rand() & 7);  // positive normals, 2^-3 .. 2^2
        g[e] = 0.01f + (rand() % 100) / 1000.f;
        void *dw, *ds;
        CK(hipMalloc(&dw, w[e].size())); CK(hipMalloc(&ds, s[e].size()));
        CK(hipMemcpy(dw, w[e].data(), w[e].size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(ds, s[e].data(), s[e].size(), hipMemcpyHostToDevice));
        wp[e] = (unsigned long long)dw; sp[e] = (unsigned long long)ds;
    }
    void *d_in, *d_wp, *d_sp, *d_g, *d_perm, *d_off, *d_out;
    CK(hipMalloc(&d_in, in.size() * 2)); CK(hipMalloc(&d_wp, experts * 8)); CK(hipMalloc(&d_sp, experts * 8));
    CK(hipMalloc(&d_g, experts * 4)); CK(hipMalloc(&d_perm, total * 4 + 4)); CK(hipMalloc(&d_off, (experts + 1) * 4));
    CK(hipMalloc(&d_out, size_t(total) * n * 2 + 2));
    CK(hipMemcpy(d_in, in.data(), in.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_wp, wp.data(), experts * 8, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_sp, sp.data(), experts * 8, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_g, g.data(), experts * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_perm, perm.data(), total * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_off, offsets.data(), (experts + 1) * 4, hipMemcpyHostToDevice));
    CK(hipMemset(d_out, 0xff, size_t(total) * n * 2));
    for (unsigned chunks : {1u, 3u}) {
        hipLaunchKernelGGL(ling_a16_grouped, dim3((n + 127) / 128, chunks, experts), dim3(256), 0, 0,
                           (const __nv_bfloat16*)d_in, (const unsigned long long*)d_wp, (const unsigned long long*)d_sp,
                           (const float*)d_g, (const int*)d_perm, (const int*)d_off, (__nv_bfloat16*)d_out, n, k);
        CK(hipDeviceSynchronize());
        std::vector<uint16_t> out(size_t(total) * n);
        CK(hipMemcpy(out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost));
        double worst = 0; long bad = 0;
        for (int e = 0; e < experts; e++)
            for (int r = offsets[e]; r < offsets[e + 1]; r++)
                for (unsigned j = 0; j < n; j++) {
                    double acc = 0;
                    for (unsigned kk = 0; kk < k; kk++) {
                        const int code = (w[e][size_t(j) * (k / 2) + kk / 2] >> (4 * (kk & 1))) & 15;
                        acc += double(inf[size_t(perm[r]) * k + kk]) * bf(e2m1(code) * e4m3(s[e][size_t(j) * (k / 16) + kk / 16]));
                    }
                    const double ref = bf(float(acc * g[e]));
                    uint32_t wv = uint32_t(out[size_t(r) * n + j]) << 16; float got; std::memcpy(&got, &wv, 4);
                    const double rel = std::fabs(got - ref) / (std::fabs(ref) + 1e-2);
                    worst = std::max(worst, rel);
                    if (rel > 0.02) bad++;
                }
        printf("a16 n=%u k=%u experts=%d rows=%d chunks=%u: worst rel %.3g, %ld outputs off by >2%% %s\n", n, k, experts,
               total, chunks, worst, bad, bad ? "FAIL" : "ok");
        if (bad) return 1;
    }
    return 0;
}

int main() {
    int f = run(768, 2560, 12, 300, 1) + run(2560, 768, 9, 200, 2) + run(200, 64, 5, 50, 3);
    printf(f ? "LING-A16 FAIL\n" : "LING-A16 OK\n");
    return f;
}
