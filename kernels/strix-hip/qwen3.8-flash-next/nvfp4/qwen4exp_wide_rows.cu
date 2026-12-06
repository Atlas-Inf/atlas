// SPDX-License-Identifier: AGPL-3.0-only
//
// strix-hip (gfx1151) port of gb10/qwen3.8-flash-next/nvfp4/qwen4exp_wide_rows.cu:
// Exact GEMVs over 9..32 rows in ONE weight pass (`qwen4exp_bf16_rows16/32`
// and `qwen4exp_qg_rows16/32`), bit-identical to single-row decode.

#include <cuda_bf16.h>

#define QW_TPO 64
#define QW_WARP 32

__device__ __constant__ float QW_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float qw_dec_e4m3(unsigned char b) {
    unsigned int sign = (b >> 7) & 1u;
    unsigned int exp  = (b >> 3) & 0xFu;
    unsigned int man  = b & 0x7u;
    float val;
    if (exp == 0u) {
        val = ldexpf((float)man, -9);
    } else if (exp == 15u && man == 7u) {
        val = 0.0f;
    } else {
        val = ldexpf((float)(8u + man), (int)exp - 10);
    }
    return sign ? -val : val;
}

struct QwArgs {
    const __nv_bfloat16* A;
    const unsigned char* B;
    const unsigned char* S;
    float s2;
    __nv_bfloat16* C;
    unsigned M, N, K, out_stride, heads, head_dim;
};

struct QwBf16 {
    typedef uint4 Raw;
    static __device__ __forceinline__ Raw load(const QwArgs& p, unsigned n, unsigned kv) {
        return ((const uint4*)(p.B + (unsigned long long)n * p.K * 2))[kv];
    }
    static __device__ __forceinline__ void decode(const QwArgs&, const Raw& r, const float*,
                                                  float w[8]) {
        const unsigned br[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w[2 * i] = __uint_as_float(br[i] << 16);
            w[2 * i + 1] = __uint_as_float(br[i] & 0xFFFF0000u);
        }
    }
    static __device__ __forceinline__ unsigned out_col(const QwArgs&, unsigned n) { return n; }
};

struct QwQg {
    struct Raw { unsigned packed; unsigned char scale; };
    static __device__ __forceinline__ Raw load(const QwArgs& p, unsigned n, unsigned kv) {
        Raw r;
        r.packed = *(const unsigned*)(p.B + (unsigned long long)n * (p.K / 2) + kv * 4);
        r.scale = p.S[(unsigned long long)n * (p.K / 16) + kv * 8 / 16];
        return r;
    }
    static __device__ __forceinline__ void decode(const QwArgs& p, const Raw& r, const float* lut,
                                                  float w[8]) {
        const float scale = qw_dec_e4m3(r.scale) * p.s2;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const unsigned byte_val = (r.packed >> (b * 8)) & 0xFFu;
            w[2 * b] = lut[byte_val & 0xFu] * scale;
            w[2 * b + 1] = lut[byte_val >> 4] * scale;
        }
    }
    static __device__ __forceinline__ unsigned out_col(const QwArgs& p, unsigned n) {
        const unsigned group = 2 * p.head_dim, h = n / group, idx = n % group;
        return idx < p.head_dim ? h * p.head_dim + idx
                                : p.heads * p.head_dim + h * p.head_dim + (idx - p.head_dim);
    }
};

template <int MAX_M, int NPB, typename W>
__device__ __forceinline__ void qw_rows_impl(const QwArgs p) {
    constexpr unsigned NT = NPB * QW_TPO;
    const unsigned local_out = threadIdx.x / QW_TPO;
    const unsigned lane = threadIdx.x % QW_TPO;
    const unsigned n = blockIdx.x * NPB + local_out;
    const bool live = n < p.N;
    const unsigned M = p.M < MAX_M ? p.M : MAX_M;
    const unsigned K_VEC = p.K / 8;
    const unsigned steps = (K_VEC + QW_TPO - 1) / QW_TPO;

    __shared__ __align__(16) uint4 s_a[MAX_M][QW_TPO];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = QW_E2M1_LUT[threadIdx.x];

    auto stage = [&](unsigned step) {
        for (unsigned i = threadIdx.x; i < M * QW_TPO; i += NT) {
            const unsigned t = i / QW_TPO, v = i % QW_TPO, kv = step * QW_TPO + v;
            if (kv < K_VEC)
                s_a[t][v] = ((const uint4*)(p.A + (unsigned long long)t * p.K))[kv];
        }
    };

    float acc[MAX_M];
#pragma unroll
    for (int t = 0; t < MAX_M; t++) acc[t] = 0.0f;

    typename W::Raw next{};
    if (live && lane < K_VEC) next = W::load(p, n, lane);
    stage(0);
    for (unsigned s = 0; s < steps; s++) {
        const typename W::Raw cur = next;
        const unsigned kv = s * QW_TPO + lane;
        if (live && kv + QW_TPO < K_VEC) next = W::load(p, n, kv + QW_TPO);
        __syncthreads();
        if (live && kv < K_VEC) {
            float w[8];
            W::decode(p, cur, s_lut, w);
#pragma unroll
            for (int t = 0; t < MAX_M; t++) {
                if ((unsigned)t >= M) break;
                const uint4 a = s_a[t][lane];
                const unsigned ar[4] = {a.x, a.y, a.z, a.w};
                float x = acc[t];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    x += __uint_as_float(ar[i] << 16) * w[2 * i];
                    x += __uint_as_float(ar[i] & 0xFFFF0000u) * w[2 * i + 1];
                }
                acc[t] = x;
            }
        }
        __syncthreads();
        if (s + 1 < steps) stage(s + 1);
    }

#pragma unroll
    for (int t = 0; t < MAX_M; t++) {
        float a = acc[t];
#pragma unroll
        for (int off = QW_WARP / 2; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFF, a, off);
        acc[t] = a;
    }
    static_assert(sizeof(float) * MAX_M * NPB * 2 <= sizeof(s_a), "reduction fits s_a");
    float* red = (float*)s_a;
    if (threadIdx.x % QW_WARP == 0) {
#pragma unroll
        for (int t = 0; t < MAX_M; t++)
            if ((unsigned)t < M) red[(t * NPB + local_out) * 2 + lane / QW_WARP] = acc[t];
    }
    __syncthreads();
    if (live && lane < M) {
        const float r = red[(lane * NPB + local_out) * 2] + red[(lane * NPB + local_out) * 2 + 1];
        p.C[(unsigned long long)lane * p.out_stride + W::out_col(p, n)] = __float2bfloat16(r);
    }
}

template <int MAX_M, int NPB, int OPT, int RP, typename W>
__device__ __forceinline__ void qw_rows_pair_impl(const QwArgs p) {
    static_assert(NPB % OPT == 0 && MAX_M % RP == 0, "tile shape");
    constexpr unsigned NT = NPB / OPT * QW_TPO;
    constexpr unsigned PER = (RP * QW_TPO + NT - 1) / NT;
    constexpr int PASSES = MAX_M / RP;
    const unsigned lane = threadIdx.x % QW_TPO;
    const unsigned local0 = threadIdx.x / QW_TPO * OPT;
    const unsigned n0 = blockIdx.x * NPB + local0;
    const unsigned M = p.M < MAX_M ? p.M : MAX_M;
    const unsigned K_VEC = p.K / 8;
    const unsigned steps = (K_VEC + QW_TPO - 1) / QW_TPO;
    const unsigned passes = (M + RP - 1) / RP;

    __shared__ __align__(16) uint4 s_a[RP * QW_TPO];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = QW_E2M1_LUT[threadIdx.x];
    __syncthreads();

    uint4 pre[PER];
    auto fetch = [&](unsigned u) {
        const unsigned s = u / passes, r0 = u % passes * RP;
#pragma unroll
        for (unsigned j = 0; j < PER; j++) {
            const unsigned i = threadIdx.x + j * NT, t = i / QW_TPO, kv = s * QW_TPO + i % QW_TPO;
            pre[j] = make_uint4(0, 0, 0, 0);
            if (i < RP * QW_TPO && r0 + t < M && kv < K_VEC)
                pre[j] = ((const uint4*)(p.A + (unsigned long long)(r0 + t) * p.K))[kv];
        }
    };

    float acc[OPT][MAX_M];
#pragma unroll
    for (int o = 0; o < OPT; o++)
#pragma unroll
        for (int t = 0; t < MAX_M; t++) acc[o][t] = 0.0f;

    typename W::Raw next[OPT];
#pragma unroll
    for (int o = 0; o < OPT; o++) {
        next[o] = typename W::Raw{};
        if (n0 + o < p.N && lane < K_VEC) next[o] = W::load(p, n0 + o, lane);
    }
    fetch(0);
    unsigned u = 0;
    for (unsigned s = 0; s < steps; s++) {
        const unsigned kv = s * QW_TPO + lane;
        float w[OPT][8];
#pragma unroll
        for (int o = 0; o < OPT; o++) {
            W::decode(p, next[o], s_lut, w[o]);
            if (n0 + o < p.N && kv + QW_TPO < K_VEC) next[o] = W::load(p, n0 + o, kv + QW_TPO);
        }
#pragma unroll
        for (int pass = 0; pass < PASSES; pass++) {
            if ((unsigned)pass >= passes) break;
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < PER; j++)
                if (threadIdx.x + j * NT < RP * QW_TPO) s_a[threadIdx.x + j * NT] = pre[j];
            __syncthreads();
            if (++u < steps * passes) fetch(u);
            if (kv < K_VEC) {
#pragma unroll
                for (int r = 0; r < RP; r++) {
                    const int t = pass * RP + r;
                    if ((unsigned)t >= M) break;
                    const uint4 x = s_a[r * QW_TPO + lane];
                    const unsigned ar[4] = {x.x, x.y, x.z, x.w};
                    float a[8];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        a[2 * k] = __uint_as_float(ar[k] << 16);
                        a[2 * k + 1] = __uint_as_float(ar[k] & 0xFFFF0000u);
                    }
#pragma unroll
                    for (int o = 0; o < OPT; o++) {
                        float y = acc[o][t];
#pragma unroll
                        for (int i = 0; i < 8; i++) y += a[i] * w[o][i];
                        acc[o][t] = y;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int o = 0; o < OPT; o++)
#pragma unroll
        for (int t = 0; t < MAX_M; t++) {
            float a = acc[o][t];
#pragma unroll
            for (int off = QW_WARP / 2; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFF, a, off);
            acc[o][t] = a;
        }
    static_assert(sizeof(float) * MAX_M * NPB * 2 <= sizeof(s_a), "reduction fits s_a");
    float* red = (float*)s_a;
    __syncthreads();
    if (threadIdx.x % QW_WARP == 0) {
#pragma unroll
        for (int o = 0; o < OPT; o++)
#pragma unroll
            for (int t = 0; t < MAX_M; t++)
                if ((unsigned)t < M) red[(t * NPB + local0 + o) * 2 + lane / QW_WARP] = acc[o][t];
    }
    __syncthreads();
    if (lane < M) {
#pragma unroll
        for (int o = 0; o < OPT; o++) {
            if (n0 + o >= p.N) break;
            const unsigned at = (lane * NPB + local0 + o) * 2;
            p.C[(unsigned long long)lane * p.out_stride + W::out_col(p, n0 + o)] =
                __float2bfloat16(red[at] + red[at + 1]);
        }
    }
}

#define QW_BF16_PARAMS                                                                 \
    const __nv_bfloat16 *__restrict__ A, const __nv_bfloat16 *__restrict__ B,          \
        __nv_bfloat16 *__restrict__ C, unsigned M, unsigned N, unsigned K, unsigned out_stride
#define QW_BF16_ARGS QwArgs{A, (const unsigned char*)B, nullptr, 0.0f, C, M, N, K, out_stride, 0, 0}
#define QW_QG_PARAMS                                                                   \
    const __nv_bfloat16 *__restrict__ A, const unsigned char *__restrict__ B_packed,   \
        const unsigned char *__restrict__ B_scale, const float scale2,                 \
        __nv_bfloat16 *__restrict__ C, unsigned M, unsigned N, unsigned K,             \
        unsigned out_stride, unsigned num_heads, unsigned head_dim
#define QW_QG_ARGS QwArgs{A, B_packed, B_scale, scale2, C, M, N, K, out_stride, num_heads, head_dim}

extern "C" __global__ void __launch_bounds__(4 * QW_TPO, 1) qwen4exp_bf16_rows16(QW_BF16_PARAMS) {
    qw_rows_impl<16, 4, QwBf16>(QW_BF16_ARGS);
}
extern "C" __global__ void __launch_bounds__(8 * QW_TPO, 1) qwen4exp_bf16_rows32(QW_BF16_PARAMS) {
    qw_rows_pair_impl<32, 16, 2, 16, QwBf16>(QW_BF16_ARGS);
}
extern "C" __global__ void __launch_bounds__(4 * QW_TPO, 1) qwen4exp_qg_rows16(QW_QG_PARAMS) {
    qw_rows_impl<16, 4, QwQg>(QW_QG_ARGS);
}
extern "C" __global__ void __launch_bounds__(4 * QW_TPO, 2) qwen4exp_qg_rows32(QW_QG_PARAMS) {
    qw_rows_pair_impl<32, 8, 2, 16, QwQg>(QW_QG_ARGS);
}
