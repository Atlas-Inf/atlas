// SPDX-License-Identifier: AGPL-3.0-only
// strix-hip ling_mla_prefill_rows128{,_part} (WMMA) against a CPU causal attention reference:
// out[r, h, :] = softmax_j(q[r, h] . k_h[j] * inv_sqrt_d, j <= q_offset + r) . v_h[j], where
// k_h[j] = [K[j, h * 128 .. +128] | K[j, 4096 .. 4160]] and v_h[j] = V[j, h * 128 .. +128].
//   hipcc --offload-arch=gfx1151 -O2 -I crates/atlas-kernels/hip/compat -include hip/hip_runtime.h \
//         crates/atlas-kernels/hip/tests/ling_mla_prefill_test.hip
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../../../../kernels/gb10/ling-3.2-air/nvfp4/ling_mla_prefill.cu"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %s @%d\n", hipGetErrorString(e_), __LINE__); exit(2); } } while (0)

static float bf(float x) { uint32_t w; std::memcpy(&w, &x, 4); w = (w + 0x7fff + ((w >> 16) & 1)) & 0xffff0000u; float y; std::memcpy(&y, &w, 4); return y; }
static uint16_t bfbits(float x) { float y = bf(x); uint32_t w; std::memcpy(&w, &y, 4); return uint16_t(w >> 16); }
static float bf2f(uint16_t v) { uint32_t w = uint32_t(v) << 16; float f; std::memcpy(&f, &w, 4); return f; }

int run(unsigned q_len, unsigned q_offset, unsigned seed) {
    const unsigned H = 32, QK = 192, VD = 128, ROW = 32 * 128 + 64, kv_len = q_offset + q_len;
    srand(seed);
    auto rnd = [] { return (rand() % 2001 - 1000) / 1000.f; };
    std::vector<uint16_t> q(size_t(q_len) * H * QK), k(size_t(kv_len) * ROW), v(size_t(kv_len) * ROW);
    for (auto& x : q) x = bfbits(rnd());
    for (auto& x : k) x = bfbits(rnd());
    for (auto& x : v) x = bfbits(rnd());
    const float scale = 1.0f / std::sqrt(192.0f) * 3.0f;  // sharper than 1/sqrt(d) so the softmax is not flat
    void *dq, *dk, *dv, *dob, *dof, *dml;
    CK(hipMalloc(&dq, q.size() * 2)); CK(hipMalloc(&dk, k.size() * 2)); CK(hipMalloc(&dv, v.size() * 2));
    CK(hipMalloc(&dob, size_t(q_len) * H * VD * 2)); CK(hipMalloc(&dof, size_t(q_len) * H * VD * 4));
    CK(hipMalloc(&dml, size_t(q_len) * H * 8));
    CK(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));
    const dim3 grid(32, (q_len + 127) / 128);
    hipLaunchKernelGGL(ling_mla_prefill_rows128, grid, dim3(256), 0, 0, (const __nv_bfloat16*)dq, (const __nv_bfloat16*)dk,
                       (const __nv_bfloat16*)dv, (__nv_bfloat16*)dob, q_len, kv_len, q_offset, scale);
    hipLaunchKernelGGL(ling_mla_prefill_rows128_part, grid, dim3(256), 0, 0, (const __nv_bfloat16*)dq,
                       (const __nv_bfloat16*)dk, (const __nv_bfloat16*)dv, (float*)dof, (float*)dml, q_len, kv_len,
                       q_offset, scale);
    CK(hipDeviceSynchronize());
    std::vector<uint16_t> ob(size_t(q_len) * H * VD);
    std::vector<float> of(ob.size()), ml(size_t(q_len) * H * 2);
    CK(hipMemcpy(ob.data(), dob, ob.size() * 2, hipMemcpyDeviceToHost));
    CK(hipMemcpy(of.data(), dof, of.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ml.data(), dml, ml.size() * 4, hipMemcpyDeviceToHost));
    double worst_b = 0, worst_f = 0, worst_m = 0;
    std::vector<double> sc(kv_len);
    for (unsigned r = 0; r < q_len; r += (q_len > 300 ? 7 : 1))
        for (unsigned h = 0; h < H; h += 5) {
            const unsigned last = q_offset + r;
            double m = -1e300;
            for (unsigned j = 0; j <= last; j++) {
                double d = 0;
                for (unsigned c = 0; c < QK; c++) {
                    const float kk = bf2f(k[size_t(j) * ROW + (c < 128 ? h * 128 + c : 4096 + c - 128)]);
                    d += double(bf2f(q[(size_t(r) * H + h) * QK + c])) * kk;
                }
                sc[j] = d * scale;
                m = std::max(m, sc[j]);
            }
            double l = 0;
            for (unsigned j = 0; j <= last; j++) { sc[j] = std::exp(sc[j] - m); l += sc[j]; }
            for (unsigned c = 0; c < VD; c++) {
                double o = 0;
                for (unsigned j = 0; j <= last; j++) o += sc[j] * bf2f(v[size_t(j) * ROW + h * 128 + c]);
                o /= l;
                const size_t at = (size_t(r) * H + h) * VD + c;
                worst_b = std::max(worst_b, std::fabs(bf2f(ob[at]) - o));
                worst_f = std::max(worst_f, std::fabs(of[at] - o));
            }
            // the _part row state: m (max scaled score) and l (sum of exp(s - m)) over every key it saw
            worst_m = std::max(worst_m, std::fabs(ml[(size_t(r) * H + h) * 2] - m));
        }
    const bool ok = worst_b < 2e-2 && worst_f < 5e-3 && worst_m < 1e-3;
    printf("mla prefill q_len=%u q_offset=%u: max |err| bf16 %.2e fp32 %.2e, row max %.2e %s\n", q_len, q_offset, worst_b,
           worst_f, worst_m, ok ? "ok" : "FAIL");
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dob)); CK(hipFree(dof)); CK(hipFree(dml));
    return ok ? 0 : 1;
}

int main() {
    int f = run(200, 0, 1) + run(77, 300, 2) + run(640, 33, 3);
    printf(f ? "LING-MLA-PREFILL FAIL\n" : "LING-MLA-PREFILL OK\n");
    return f;
}
