// SPDX-License-Identifier: AGPL-3.0-only
// Checks crates/atlas-kernels/hip/compat/atlas_ptx_emu.h against plain
// references on the GPU: mma_m16n8k16 (BF16 and FP16) fed by ldmatrix_x4 /
// ldmatrix_x4_trans out of shared memory in the PTX fragment layout, the
// E2M1 and E4M3 decodes. Exit 0 and "PTX-EMU OK" when everything matches.
//   hipcc --offload-arch=gfx1151 -O2 -I crates/atlas-kernels/hip/compat \
//         crates/atlas-kernels/hip/tests/ptx_emu_test.hip -o /tmp/ptx_emu_test && /tmp/ptx_emu_test
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "atlas_ptx_emu.h"

// A [16][16] row-major and B stored as [8][16] (n-major, i.e. B^T row-major,
// the "col" operand), both 16-bit, in shared memory. One wave computes
// D[16][8] = A B through ldmatrix + mma and writes it in the C fragment layout.
// With TRANS the B tile is stored k-major ([16][8]) and fetched with .trans,
// as the kernels do for V.
template <bool F16, bool TRANS>
__global__ void mma_kernel(const uint16_t* a, const uint16_t* b, float* d) {
    __shared__ __align__(16) uint16_t sa[16][16];
    __shared__ __align__(16) uint16_t sb[16][16];  // [n][k] or [k][n] (8 wide used + pad)
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) sa[i / 16][i % 16] = a[i];
    for (int i = lane; i < 128; i += 32) {
        if (TRANS) sb[i / 8][i % 8] = b[i];   // b is [k=16][n=8]
        else sb[i / 16][i % 16] = b[i];       // b is [n=8][k=16]
    }
    __syncthreads();
    // A fragments: x4 matrices = rows 0-7/k 0-7, rows 8-15/k 0-7, rows 0-7/k 8-15, rows 8-15/k 8-15
    uint32_t af[4];
    {
        const int m = lane / 8, r = lane % 8;
        atlas_emu::ldmatrix_x4(af, &sa[(m & 1) * 8 + r][(m >> 1) * 8]);
    }
    uint32_t bf[4];
    if (!TRANS) {
        // x4 over B^T [n][k]: matrices n 0-7 x k 0-7, k 8-15 (b0, b1), then the same again (unused)
        const int m = lane / 8, r = lane % 8;
        atlas_emu::ldmatrix_x4(bf, &sb[r][(m & 1) * 8]);
    } else {
        // .trans over [k][n]: matrices k 0-7, k 8-15 (b0, b1), repeated
        const int m = lane / 8, r = lane % 8;
        atlas_emu::ldmatrix_x4_trans(bf, &sb[(m & 1) * 8 + r][0]);
    }
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    atlas_emu::mma_m16n8k16<F16>(c0, c1, c2, c3, af[0], af[1], af[2], af[3], bf[0], bf[1]);
    const int g = lane / 4, t = lane % 4;
    d[g * 8 + 2 * t] = c0;
    d[g * 8 + 2 * t + 1] = c1;
    d[(g + 8) * 8 + 2 * t] = c2;
    d[(g + 8) * 8 + 2 * t + 1] = c3;
}

__global__ void decode_kernel(float* e2m1, float* e4m3) {
    const int i = threadIdx.x;  // 256 threads
    if (i < 256) {
        const uint32_t h = atlas_emu::e2m1x2_to_f16x2(static_cast<uint32_t>(i));
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h));
        e2m1[2 * i] = v.x;
        e2m1[2 * i + 1] = v.y;
        e4m3[i] = atlas_emu::e4m3_to_float(static_cast<unsigned char>(i));
    }
}

static float bf16_to_f(uint16_t v) { uint32_t w = uint32_t(v) << 16; float f; std::memcpy(&f, &w, 4); return f; }
static uint16_t f_to_bf16(float f) { uint32_t w; std::memcpy(&w, &f, 4); return uint16_t((w + 0x7fff + ((w >> 16) & 1)) >> 16); }
static float h_to_f(uint16_t v) { return __half2float(*reinterpret_cast<__half*>(&v)); }
static uint16_t f_to_h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

static float e2m1_ref(int code) {
    static const float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (code & 8 ? -1.f : 1.f) * mag[code & 7];
}
static float e4m3_ref(int b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 0) v = std::ldexp(m / 8.f, -6);
    else if (e == 15 && m == 7) v = 0.f;  // NaN, read as 0 by the kernels
    else v = std::ldexp(1.f + m / 8.f, e - 7);
    return s ? -v : v;
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %s @%d\n", hipGetErrorString(e_), __LINE__); exit(2); } } while (0)

template <bool F16, bool TRANS>
static int run_mma(unsigned seed) {
    srand(seed);
    std::vector<uint16_t> a(256), b(128);
    std::vector<float> af(256), bf(128);  // reference values after 16-bit rounding
    for (int i = 0; i < 256; i++) {
        float x = (rand() % 2001 - 1000) / 250.f;
        a[i] = F16 ? f_to_h(x) : f_to_bf16(x);
        af[i] = F16 ? h_to_f(a[i]) : bf16_to_f(a[i]);
    }
    for (int i = 0; i < 128; i++) {
        float x = (rand() % 2001 - 1000) / 250.f;
        b[i] = F16 ? f_to_h(x) : f_to_bf16(x);
        bf[i] = F16 ? h_to_f(b[i]) : bf16_to_f(b[i]);
    }
    uint16_t *da, *db; float* dd;
    CK(hipMalloc(&da, 512)); CK(hipMalloc(&db, 256)); CK(hipMalloc(&dd, 128 * 4));
    CK(hipMemcpy(da, a.data(), 512, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, b.data(), 256, hipMemcpyHostToDevice));
    hipLaunchKernelGGL((mma_kernel<F16, TRANS>), dim3(1), dim3(32), 0, 0, da, db, dd);
    CK(hipDeviceSynchronize());
    std::vector<float> d(128);
    CK(hipMemcpy(d.data(), dd, 512, hipMemcpyDeviceToHost));
    double worst = 0;
    for (int r = 0; r < 16; r++)
        for (int n = 0; n < 8; n++) {
            double ref = 0;
            for (int k = 0; k < 16; k++) ref += double(af[r * 16 + k]) * (TRANS ? bf[k * 8 + n] : bf[n * 16 + k]);
            worst = std::max(worst, std::fabs(ref - d[r * 8 + n]) / (1.0 + std::fabs(ref)));
        }
    CK(hipFree(da)); CK(hipFree(db)); CK(hipFree(dd));
    const bool ok = worst < 1e-5;
    printf("mma %s %s seed %u: worst rel err %.3g %s\n", F16 ? "f16 " : "bf16", TRANS ? "ldmatrix.trans" : "ldmatrix     ",
           seed, worst, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    int fails = 0;
    for (unsigned s = 1; s <= 3; s++) {
        fails += run_mma<false, false>(s);
        fails += run_mma<true, false>(s);
        fails += run_mma<false, true>(s);
        fails += run_mma<true, true>(s);
    }
    float *de2, *de4;
    CK(hipMalloc(&de2, 512 * 4)); CK(hipMalloc(&de4, 256 * 4));
    hipLaunchKernelGGL(decode_kernel, dim3(1), dim3(256), 0, 0, de2, de4);
    CK(hipDeviceSynchronize());
    std::vector<float> e2(512), e4(256);
    CK(hipMemcpy(e2.data(), de2, 2048, hipMemcpyDeviceToHost));
    CK(hipMemcpy(e4.data(), de4, 1024, hipMemcpyDeviceToHost));
    int bad2 = 0, bad4 = 0;
    for (int i = 0; i < 256; i++) {
        if (e2[2 * i] != e2m1_ref(i & 15) || e2[2 * i + 1] != e2m1_ref(i >> 4)) bad2++;
        if (e4[i] != e4m3_ref(i)) bad4++;
    }
    printf("e2m1x2 decode: %d/256 bytes wrong %s\n", bad2, bad2 ? "FAIL" : "ok");
    printf("e4m3 decode:   %d/256 codes wrong %s\n", bad4, bad4 ? "FAIL" : "ok");
    fails += (bad2 != 0) + (bad4 != 0);
    printf(fails ? "PTX-EMU FAIL (%d)\n" : "PTX-EMU OK\n", fails);
    return fails ? 1 : 0;
}
