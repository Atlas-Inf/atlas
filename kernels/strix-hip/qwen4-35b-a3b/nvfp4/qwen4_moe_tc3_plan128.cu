// SPDX-License-Identifier: AGPL-3.0-only
//
// HIP/gfx1151 Qwen4-35B-A3B 128-row TC3 MoE plan
// (`qwen4_moe_c8_tc3_plan128`). This is the pure integer work-unit planner of
// `kernels/gb10/qwen4-35b-a3b/nvfp4/qwen4_moe_tc3_plan128.cu`, self-contained
// so the strix target-local overlay does not depend on NVIDIA-only headers.
// With no fused shared expert (`has_shared == 0`) it plans 1..128 rows (up to
// 1024 routed slots at top_k=8) into one persistent FP8 MoE launch.

#define FP8_C8_SLOTS_MAX 1024u
#define FP8_C8_ROWS_MAX 64u
#define FP8_C8_UNITS_MAX (FP8_C8_SLOTS_MAX + FP8_C8_ROWS_MAX)
#define FP8_C8_WS_UNITS 16u
#define FP8_C8_WS_ROWS (FP8_C8_WS_UNITS + 3u * FP8_C8_UNITS_MAX)
#define FP8_C8_SHARED 0xFFFFFFFFu

#define TC3_RMAX 64u
#define TC3_WS_DONE (FP8_C8_WS_ROWS + FP8_C8_SLOTS_MAX)
#define TC3_UMAX 529u

extern "C" __global__ void __launch_bounds__(1024) qwen4_moe_c8_tc3_plan128(
    const unsigned int* __restrict__ expert_indices,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    unsigned int* __restrict__ ws,
    unsigned int top_k,
    unsigned int rows,
    unsigned int has_shared
) {
    constexpr unsigned NEXP = 512, NB = TC3_RMAX + 2;
    __shared__ unsigned s_cnt[NEXP], s_off[NEXP], s_bucket[NB], s_base[NB], s_wsum[16];
    const unsigned slots = rows * top_k;
    const unsigned max_rows = has_shared ? TC3_RMAX : 128u;
    if (rows == 0 || slots > FP8_C8_SLOTS_MAX || rows > max_rows || blockDim.x != 1024) __builtin_trap();
    for (unsigned i = threadIdx.x; i < NEXP; i += blockDim.x) s_cnt[i] = 0;
    if (threadIdx.x < NB) s_bucket[threadIdx.x] = 0;
    __syncthreads();
    unsigned e = 0, at = 0;
    if (threadIdx.x < slots) {
        e = expert_indices[threadIdx.x];
        if (e >= NEXP) __builtin_trap();
        at = atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();
    const unsigned lane = threadIdx.x & 31u, w = threadIdx.x >> 5;
    unsigned v = 0, incl = 0;
    if (threadIdx.x < NEXP) {
        v = s_cnt[threadIdx.x];
        incl = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned n = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= (unsigned)o) incl += n;
        }
        if (lane == 31) s_wsum[w] = incl;
    }
    __syncthreads();
    if (threadIdx.x < NEXP) {
        unsigned base = 0;
        for (unsigned i = 0; i < w; i++) base += s_wsum[i];
        s_off[threadIdx.x] = base + incl - v;
    }
    __syncthreads();
    if (threadIdx.x < slots) ws[FP8_C8_WS_ROWS + s_off[e] + at] = threadIdx.x;
    const bool is_e = threadIdx.x < NEXP, is_sh = has_shared && threadIdx.x == NEXP;
    const unsigned total = is_e ? s_cnt[threadIdx.x] : 0u;
    const bool remote = is_e && total && gate_packed_ptrs[threadIdx.x] == 0;
    const auto bucket = [&](unsigned n) { return remote ? TC3_RMAX + 1 : n; };
    if (is_e)
        for (unsigned k = 0; k < total; k += TC3_RMAX)
            atomicAdd(&s_bucket[bucket(min(TC3_RMAX, total - k))], 1u);
    if (is_sh) atomicAdd(&s_bucket[rows], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned b = 0;
        for (unsigned n = TC3_RMAX; n >= 1; n--) {
            s_base[n] = b;
            b += s_bucket[n];
            s_bucket[n] = 0;
        }
        ws[2] = b;
        s_base[TC3_RMAX + 1] = b;
        b += s_bucket[TC3_RMAX + 1];
        s_bucket[TC3_RMAX + 1] = 0;
        ws[0] = b;
        ws[1] = 0;
    }
    __syncthreads();
    if (is_e)
        for (unsigned k = 0; k < total; k += TC3_RMAX) {
            const unsigned n = min(TC3_RMAX, total - k), bk = bucket(n);
            unsigned* u = ws + FP8_C8_WS_UNITS + 3 * (s_base[bk] + atomicAdd(&s_bucket[bk], 1u));
            u[0] = threadIdx.x;
            u[1] = s_off[threadIdx.x] + k;
            u[2] = n;
        }
    if (is_sh) {
        unsigned* u = ws + FP8_C8_WS_UNITS + 3 * (s_base[rows] + atomicAdd(&s_bucket[rows], 1u));
        u[0] = FP8_C8_SHARED;
        u[1] = 0;
        u[2] = rows;
    }
    for (unsigned i = threadIdx.x; i < TC3_UMAX; i += blockDim.x) ws[TC3_WS_DONE + i] = 0;
}
