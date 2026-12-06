// SPDX-License-Identifier: AGPL-3.0-only
//
// strix-hip (gfx1151) register-resident GDN prefill kernels:
//   1. `gated_delta_rule_prefill_regresident` — HIP twin of gb10's warm-replay
//      register-resident kernel (1 warp/v-col, k_dim=128).
//   2. `gated_delta_rule_prefill_regfused` — single-launch fused prefill kernel
//      (L2 norm + register-resident GDN recurrence + gated RMSNorm epilogue).
//      Keeps the 128x128 FP32 state H[vh, k, v] entirely in VGPRs across the
//      whole chunk (s[2][8] float4s = 64 floats/lane across 8 wave32s/head),
//      pipelines BF16 Q/K/V/Z loads 3 four-token windows ahead through LDS,
//      and eliminates all intermediate w/u/h/o DRAM round-trips of the 5-kernel
//      l2_norm + FLA + gated_rms_norm chain.

#include <cuda_bf16.h>

#ifndef GDN_RR_WARPS_PER_BLOCK
#define GDN_RR_WARPS_PER_BLOCK 4
#endif

__device__ __forceinline__ float4 gdn_bf16x4_to_f4(const __nv_bfloat16* p) {
    const ushort4 raw = *reinterpret_cast<const ushort4*>(p);
    float4 out;
    out.x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.x));
    out.y = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.y));
    out.z = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.z));
    out.w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.w));
    return out;
}

__device__ __forceinline__ void gdn_f4_to_bf16x4(__nv_bfloat16* p, float4 v) {
    ushort4 raw;
    __nv_bfloat16 b0 = __float2bfloat16(v.x);
    __nv_bfloat16 b1 = __float2bfloat16(v.y);
    __nv_bfloat16 b2 = __float2bfloat16(v.z);
    __nv_bfloat16 b3 = __float2bfloat16(v.w);
    raw.x = *reinterpret_cast<unsigned short*>(&b0);
    raw.y = *reinterpret_cast<unsigned short*>(&b1);
    raw.z = *reinterpret_cast<unsigned short*>(&b2);
    raw.w = *reinterpret_cast<unsigned short*>(&b3);
    *reinterpret_cast<ushort4*>(p) = raw;
}

// Entry 1: Drop-in HIP twin of gb10's warm-replay register-resident kernel.
// Grid:  (num_v_heads, batch, v_dim / GDN_RR_WARPS_PER_BLOCK)
// Block: (32 * GDN_RR_WARPS_PER_BLOCK, 1, 1)
extern "C" __global__ void __launch_bounds__(32 * GDN_RR_WARPS_PER_BLOCK, 4)
gated_delta_rule_prefill_regresident(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int k_dim,
    unsigned int v_dim,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride
) {
    const unsigned int vh = blockIdx.x;
    const unsigned int b  = blockIdx.y;
    if (vh >= num_v_heads || b >= batch_size) return;

    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane    = threadIdx.x & 31;
    const unsigned int col     = blockIdx.z * GDN_RR_WARPS_PER_BLOCK + warp_id;
    if (col >= v_dim) return;

    const unsigned int head_repeat = num_v_heads / num_k_heads;
    const unsigned int kh = vh / head_repeat;
    const unsigned int r0 = lane, r1 = lane + 32, r2 = lane + 64, r3 = lane + 96;

    float* H = h_state + ((unsigned long long)(b * num_v_heads + vh) * k_dim * v_dim);
    float s0 = H[r0 * v_dim + col];
    float s1 = H[r1 * v_dim + col];
    float s2 = H[r2 * v_dim + col];
    float s3 = H[r3 * v_dim + col];
    const float inv_sqrt_d = rsqrtf((float)k_dim);

    for (unsigned int t = 0; t < seq_len; t++) {
        const __nv_bfloat16* k_t = key   + (unsigned long long)t * qk_stride + kh * k_dim;
        const __nv_bfloat16* q_t = query + (unsigned long long)t * qk_stride + kh * k_dim;

        float k0 = (float)k_t[r0], k1 = (float)k_t[r1], k2 = (float)k_t[r2], k3 = (float)k_t[r3];
        float q0 = (float)q_t[r0], q1 = (float)q_t[r1], q2 = (float)q_t[r2], q3 = (float)q_t[r3];

        float g_raw = gate[(unsigned long long)t * gb_stride + vh];
        const float g  = fminf(fmaxf(g_raw, 1e-6f), 1.0f - 1e-6f);
        const float bt = beta[(unsigned long long)t * gb_stride + vh];
        float v_col = (float)value[(unsigned long long)t * v_stride + vh * v_dim + col];

        float kv = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) kv += __shfl_xor_sync(0xFFFFFFFFu, kv, off);

        float v_new = (v_col - g * kv) * bt;
        s0 = g * s0 + k0 * v_new;
        s1 = g * s1 + k1 * v_new;
        s2 = g * s2 + k2 * v_new;
        s3 = g * s3 + k3 * v_new;

        float q_dot = s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) q_dot += __shfl_xor_sync(0xFFFFFFFFu, q_dot, off);

        if (lane == 0) {
            output[((unsigned long long)(b * seq_len + t) * num_v_heads + vh) * v_dim + col] =
                __float2bfloat16(q_dot * inv_sqrt_d);
        }
    }

    H[r0 * v_dim + col] = s0;
    H[r1 * v_dim + col] = s1;
    H[r2 * v_dim + col] = s2;
    H[r3 * v_dim + col] = s3;
}

// Entry 2: Fused L2-norm + register-resident GDN prefill + gated RMSNorm.
// Grid:  (num_v_heads, 1, 1)
// Block: (256, 1, 1) — 8 wave32s per value head, k_dim == v_dim == 128.
// LDS:   ~22.7 KB (< 32 KB -> 2 CTAs/CU on gfx1151).
extern "C" __global__ void __launch_bounds__(256)
gated_delta_rule_prefill_regfused(
    float* __restrict__ h_state,              // [nv, 128, 128] FP32 (H[vh, k, v])
    const __nv_bfloat16* __restrict__ conv_out,// [T, conv_dim] BF16: Q | K | V
    const __nv_bfloat16* __restrict__ z_in,   // [T, z_stride] BF16: Z
    const float* __restrict__ gates,          // [T, gb_stride] FP32: g[nv] | beta[nv]
    const __nv_bfloat16* __restrict__ norm_w, // [128] BF16
    __nv_bfloat16* __restrict__ out_buf,      // [T, nv*128] BF16
    unsigned int seq_len,
    unsigned int nk,
    unsigned int nv,
    unsigned int conv_dim,
    unsigned int z_stride,
    unsigned int gb_stride,
    float l2_eps,
    float norm_eps,
    unsigned int sigmoid_gate
) {
    constexpr int kD = 128;
    constexpr int kW = 4;
    constexpr int kAhead = 3;
    constexpr int kRows = 2;       // v-columns per lane
    constexpr int kVec = 8;        // 32 k-rows / 4 floats per float4
    constexpr int kLanesPerRow = 4;

    const unsigned int vh = blockIdx.x;
    if (vh >= nv || seq_len == 0u) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int wave = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int segment = lane & 3u;
    const unsigned int row_group = lane >> 2;
    const unsigned int kh = vh / (nv / nk);
    const unsigned int last = seq_len - 1u;
    const int n_windows = (int)((seq_len + kW - 1u) / kW);

    __shared__ float4 s_qk[2][2][kW][kD / 4];
    __shared__ float4 s_v[2][kW][kD / 4];
    __shared__ float4 s_z[3][kW][kD / 4];
    __shared__ float  s_o[2][kW][kD];
    __shared__ float  s_misc[2][kW][5]; // [inv_k, q_scale, kq, decay, beta]

    // Load H[vh, k, v] into registers: lane holds 2 v-cols x 32 k-rows.
    float* H = h_state + (size_t)vh * kD * kD;
    float4 s[kRows][kVec];
    const unsigned int vc0 = wave * 16u + row_group;
    const unsigned int vc1 = vc0 + 8u;
    const unsigned int k_seg_base = segment * 32u;
    #pragma unroll
    for (int i = 0; i < kVec; ++i) {
        const unsigned int k0 = k_seg_base + (unsigned int)i * 4u;
        s[0][i] = make_float4(H[(k0 + 0u) * kD + vc0], H[(k0 + 1u) * kD + vc0],
                              H[(k0 + 2u) * kD + vc0], H[(k0 + 3u) * kD + vc0]);
        s[1][i] = make_float4(H[(k0 + 0u) * kD + vc1], H[(k0 + 1u) * kD + vc1],
                              H[(k0 + 2u) * kD + vc1], H[(k0 + 3u) * kD + vc1]);
    }

    // Preload norm weight for this lane's 4 output elements [lane*4 .. lane*4+3].
    const float4 nw = gdn_bf16x4_to_f4(norm_w + lane * 4u);

    const bool qk_wave = (wave < 4u);
    const unsigned int lt = wave & 3u;
    const unsigned int qk_slot = ((lane & 7u) << 2) | (lane >> 3);

    const __nv_bfloat16* src0 =
        conv_out + (qk_wave ? (size_t)kh * kD : (size_t)(2u * nk + vh) * kD) + lane * 4u;
    const __nv_bfloat16* src1 =
        qk_wave ? (conv_out + (size_t)(nk + kh) * kD + lane * 4u)
                : (z_in + (size_t)vh * kD + lane * 4u);
    const size_t stride1 = qk_wave ? (size_t)conv_dim : (size_t)z_stride;
    const float* gate_src = gates + vh + ((lane & 1u) ? nv : 0u);

    struct Window {
        ushort4 raw0;
        ushort4 raw1;
        float gate;
    };
    Window r0, r1, r2;

    auto load_window = [&](int w, Window& r) {
        const unsigned int t_u = min((unsigned int)(w * kW) + lt, last);
        const size_t t = (size_t)t_u;
        r.raw0 = *reinterpret_cast<const ushort4*>(src0 + t * (size_t)conv_dim);
        r.raw1 = *reinterpret_cast<const ushort4*>(src1 + t * stride1);
        r.gate = gate_src[t * (size_t)gb_stride];
    };

    auto unpack_u4 = [](ushort4 raw) -> float4 {
        float4 out;
        out.x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.x));
        out.y = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.y));
        out.z = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.z));
        out.w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.w));
        return out;
    };

    auto commit_window = [&](const Window& r, int lds, int zslot) {
        const float4 x0 = unpack_u4(r.raw0);
        const float4 x1 = unpack_u4(r.raw1);
        if (qk_wave) {
            s_qk[lds][0][lt][qk_slot] = x0;
            s_qk[lds][1][lt][qk_slot] = x1;
            float qs = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w;
            float ks = x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
            float kq = x1.x * x0.x + x1.y * x0.y + x1.z * x0.z + x1.w * x0.w;
            #pragma unroll
            for (unsigned int off = 16u; off > 0u; off >>= 1) {
                qs += __shfl_xor_sync(0xFFFFFFFFu, qs, off);
                ks += __shfl_xor_sync(0xFFFFFFFFu, ks, off);
                kq += __shfl_xor_sync(0xFFFFFFFFu, kq, off);
            }
            if (lane == 0u) {
                s_misc[lds][lt][0] = rsqrtf(ks + l2_eps);
                s_misc[lds][lt][1] = rsqrtf(qs + l2_eps) * 0.08838834764831845f;
                s_misc[lds][lt][2] = kq;
            }
        } else {
            s_v[lds][lt][lane] = x0;
            s_z[zslot][lt][lane] = x1;
            if (lane == 0u) {
                s_misc[lds][lt][3] = fminf(fmaxf(r.gate, 1e-6f), 1.0f - 1e-6f);
            } else if (lane == 1u) {
                s_misc[lds][lt][4] = r.gate;
            }
        }
    };

    auto lds_barrier = [] {
        #ifdef __HIP_PLATFORM_AMD__
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
        #else
        __syncthreads();
        #endif
    };

    auto run_epilogue = [&](int w, int lds, int zslot) {
        const unsigned int t = (unsigned int)(w * kW) + lt;
        if (t >= seq_len) return;
        const float* o_row = s_o[lds][lt] + lane * 4u;
        const float4 ov = make_float4(o_row[0], o_row[1], o_row[2], o_row[3]);
        const float4 zv = s_z[zslot][lt][lane];
        float sum_sq = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
        #pragma unroll
        for (unsigned int off = 16u; off > 0u; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
        }
        const float rms = rsqrtf(sum_sq * (1.0f / (float)kD) + norm_eps);
        float4 g;
        if (sigmoid_gate) {
            g.x = 1.0f / (1.0f + __expf(-zv.x));
            g.y = 1.0f / (1.0f + __expf(-zv.y));
            g.z = 1.0f / (1.0f + __expf(-zv.z));
            g.w = 1.0f / (1.0f + __expf(-zv.w));
        } else {
            g.x = zv.x / (1.0f + __expf(-zv.x));
            g.y = zv.y / (1.0f + __expf(-zv.y));
            g.z = zv.z / (1.0f + __expf(-zv.z));
            g.w = zv.w / (1.0f + __expf(-zv.w));
        }
        const float4 res = make_float4(
            ov.x * rms * nw.x * g.x,
            ov.y * rms * nw.y * g.y,
            ov.z * rms * nw.z * g.z,
            ov.w * rms * nw.w * g.w
        );
        gdn_f4_to_bf16x4(out_buf + ((size_t)t * nv + vh) * kD + lane * 4u, res);
    };

    load_window(0, r0);
    if (1 < n_windows) load_window(1, r1);
    if (2 < n_windows) load_window(2, r2);
    commit_window(r0, 0, 0);
    lds_barrier();

    for (int w = 0; w < n_windows; ++w) {
        const int lds = w & 1;
        const int zslot = w % 3;
        const int phase = w % 3;
        Window& cur = (phase == 0) ? r0 : ((phase == 1) ? r1 : r2);
        const Window& next = (phase == 0) ? r1 : ((phase == 1) ? r2 : r0);

        if (w + kAhead < n_windows) {
            load_window(w + kAhead, cur);
        }

        const int t_end = min(kW, (int)seq_len - w * kW);
        for (int tl = 0; tl < t_end; ++tl) {
            const float4* q4 = s_qk[lds][0][tl];
            const float4* k4 = s_qk[lds][1][tl];
            float decay = s_misc[lds][tl][3];
            #ifdef __HIP_PLATFORM_AMD__
            decay = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(
                        __builtin_bit_cast(int, decay)));
            #endif
            float u0 = 0.0f, u1 = 0.0f;
            float p0 = 0.0f, p1 = 0.0f;
            float4 kc[kVec];

            #pragma unroll
            for (int i = 0; i < kVec; ++i) {
                const float4 qv = q4[i * kLanesPerRow + segment];
                kc[i] = k4[i * kLanesPerRow + segment];
                s[0][i].x *= decay; s[0][i].y *= decay; s[0][i].z *= decay; s[0][i].w *= decay;
                s[1][i].x *= decay; s[1][i].y *= decay; s[1][i].z *= decay; s[1][i].w *= decay;
                u0 = fmaf(s[0][i].x, kc[i].x, u0); p0 = fmaf(s[0][i].x, qv.x, p0);
                u0 = fmaf(s[0][i].y, kc[i].y, u0); p0 = fmaf(s[0][i].y, qv.y, p0);
                u0 = fmaf(s[0][i].z, kc[i].z, u0); p0 = fmaf(s[0][i].z, qv.z, p0);
                u0 = fmaf(s[0][i].w, kc[i].w, u0); p0 = fmaf(s[0][i].w, qv.w, p0);
                u1 = fmaf(s[1][i].x, kc[i].x, u1); p1 = fmaf(s[1][i].x, qv.x, p1);
                u1 = fmaf(s[1][i].y, kc[i].y, u1); p1 = fmaf(s[1][i].y, qv.y, p1);
                u1 = fmaf(s[1][i].z, kc[i].z, u1); p1 = fmaf(s[1][i].z, qv.z, p1);
                u1 = fmaf(s[1][i].w, kc[i].w, u1); p1 = fmaf(s[1][i].w, qv.w, p1);
            }

            // 4-lane reduction across segment (row_group stays invariant).
            u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
            u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2);
            p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
            p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
            u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 1);
            u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, 2);
            p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
            p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 2);

            const float inv_k   = s_misc[lds][tl][0];
            const float q_scale = s_misc[lds][tl][1];
            const float kq      = s_misc[lds][tl][2];
            const float beta    = s_misc[lds][tl][4];
            const float* v_row  = reinterpret_cast<const float*>(s_v[lds][tl]);

            const float upd0 = fmaf(-u0, inv_k, v_row[vc0]) * beta * inv_k;
            const float upd1 = fmaf(-u1, inv_k, v_row[vc1]) * beta * inv_k;
            s_o[lds][tl][vc0] = fmaf(kq, upd0, p0) * q_scale;
            s_o[lds][tl][vc1] = fmaf(kq, upd1, p1) * q_scale;

            #pragma unroll
            for (int i = 0; i < kVec; ++i) {
                s[0][i].x = fmaf(upd0, kc[i].x, s[0][i].x);
                s[0][i].y = fmaf(upd0, kc[i].y, s[0][i].y);
                s[0][i].z = fmaf(upd0, kc[i].z, s[0][i].z);
                s[0][i].w = fmaf(upd0, kc[i].w, s[0][i].w);
                s[1][i].x = fmaf(upd1, kc[i].x, s[1][i].x);
                s[1][i].y = fmaf(upd1, kc[i].y, s[1][i].y);
                s[1][i].z = fmaf(upd1, kc[i].z, s[1][i].z);
                s[1][i].w = fmaf(upd1, kc[i].w, s[1][i].w);
            }
        }

        if (w + 1 < n_windows) {
            commit_window(next, 1 - lds, (w + 1) % 3);
        }
        lds_barrier();

        // Waves 0..3 write window w's normalized output while window w+1 runs on 1 - lds.
        if (qk_wave) {
            run_epilogue(w, lds, zslot);
        }
    }

    // Store final H[vh, k, v] back to global once.
    #pragma unroll
    for (int i = 0; i < kVec; ++i) {
        const unsigned int k0 = k_seg_base + (unsigned int)i * 4u;
        H[(k0 + 0u) * kD + vc0] = s[0][i].x; H[(k0 + 1u) * kD + vc0] = s[0][i].y;
        H[(k0 + 2u) * kD + vc0] = s[0][i].z; H[(k0 + 3u) * kD + vc0] = s[0][i].w;
        H[(k0 + 0u) * kD + vc1] = s[1][i].x; H[(k0 + 1u) * kD + vc1] = s[1][i].y;
        H[(k0 + 2u) * kD + vc1] = s[1][i].z; H[(k0 + 3u) * kD + vc1] = s[1][i].w;
    }
}
