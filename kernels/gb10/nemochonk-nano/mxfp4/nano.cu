// SPDX-License-Identifier: AGPL-3.0-only
// TP1, row-major. One stream owns the persistent state for a conversation.
// See Mistral's Mistral5-NemoChonk-Preview wide_residual, gdp and moe.
#include <cuda_bf16.h>
#include "../../common/atlas_pdl.cuh"
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include "../../common/mxfp8_act_quant.cuh"
#include "../../qwen3.8-flash-next/nvfp4/qsa_radix.cuh"
#include "../../inkling-2-mini/nvfp4/inkling2_moe_decode.cu"
using B = __nv_bfloat16;
constexpr int D=3072, H=24;
#include "lanes.cuh"
__device__ float sig(float x) { return 1.f/(1.f+expf(-x)); }
__device__ float act(float x) { x=16.f*tanhf(fmaxf(x,0.f)/16.f); return x*x; }
__device__ float sum32(float x) {
    #pragma unroll
    for(int i=16;i;i>>=1) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
// Block size 256, all lanes participate. Safe for consecutive reductions.
__device__ float sum256(float v) {
    __shared__ float p[8];
    int i=threadIdx.x;
    v=sum32(v);
    __syncthreads();
    if(!(i&31)) p[i>>5]=v;
    __syncthreads();
    return sum32((i&31)<8 ? p[i&31] : 0.f);
}
// Fused dual 256-thread reduction in 2 barriers instead of 4 (bit-identical to 2x sum256).
__device__ float2 sum256_pair(float v0, float v1) {
    __shared__ float p0[8], p1[8];
    int i = threadIdx.x;
    v0 = sum32(v0);
    v1 = sum32(v1);
    __syncthreads();
    if (!(i & 31)) { p0[i >> 5] = v0; p1[i >> 5] = v1; }
    __syncthreads();
    return make_float2(
        sum32((i & 31) < 8 ? p0[i & 31] : 0.f),
        sum32((i & 31) < 8 ? p1[i & 31] : 0.f));
}
// Block size 96 (3 warps). Deterministic warp-sum across all threads.
__device__ __forceinline__ float sum96(float v) {
    __shared__ float p[3];
    const int i = threadIdx.x;
    v = sum32(v);
    __syncthreads();
    if (!(i & 31)) p[i >> 5] = v;
    __syncthreads();
    return (p[0] + p[1]) + p[2];
}
// Block size 192 (6 warps). Deterministic warp-sum across all threads (no extra shuffle).
__device__ __forceinline__ float sum192(float v) {
    __shared__ float p[6];
    const int i = threadIdx.x;
    v = sum32(v);
    __syncthreads();
    if (!(i & 31)) p[i >> 5] = v;
    __syncthreads();
    return (p[0] + p[1]) + (p[2] + p[3]) + (p[4] + p[5]);
}
__device__ __forceinline__ float2 sum192_pair(float v0, float v1) {
    __shared__ float p0[6], p1[6];
    const int i = threadIdx.x;
    v0 = sum32(v0);
    v1 = sum32(v1);
    __syncthreads();
    if (!(i & 31)) { p0[i >> 5] = v0; p1[i >> 5] = v1; }
    __syncthreads();
    return make_float2(
        (p0[0] + p0[1]) + (p0[2] + p0[3]) + (p0[4] + p0[5]),
        (p1[0] + p1[1]) + (p1[2] + p1[3]) + (p1[4] + p1[5]));
}
__device__ __forceinline__ float ld_cs_f32(const float* p) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_f32(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
}
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u2(uint2* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y));
}
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ unsigned int ld_cs_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v));
}
__device__ __forceinline__ unsigned short ld_cs_u16(const unsigned short* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u16(unsigned short* p, unsigned short v) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(p), "h"(v));
}
__device__ __forceinline__ uint2 pack_i8_blk32(const float v[8], unsigned int lane, __half* sc_out) {
    float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) amax = fmaxf(amax, fabsf(v[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __half hsc = __float2half_rn(amax * (1.f / 127.f));
    if ((lane & 3u) == 0u) *sc_out = hsc;
    const float dec = __half2float(hsc);
    const float inv = (dec > 0.f) ? (1.f / dec) : 0.f;
    unsigned int lo = 0u, hi = 0u;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
        lo |= ((unsigned int)(unsigned char)(signed char)q0) << (8 * k);
        hi |= ((unsigned int)(unsigned char)(signed char)q1) << (8 * k);
    }
    return make_uint2(lo, hi);
}
__device__ __forceinline__ void unpack_i8_blk32(uint2 q, float sc, float out[8]) {
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        out[k]     = (float)(signed char)((q.x >> (8 * k)) & 0xFFu) * sc;
        out[k + 4] = (float)(signed char)((q.y >> (8 * k)) & 0xFFu) * sc;
    }
}
extern "C" __global__ void nano_embed(const B *table,const int *ids,B *res) {
    atlas_pdl_enter();
    int t=blockIdx.x;
    for(int i=threadIdx.x;i<D;i+=256) {
        B x=table[(size_t)ids[t]*D+i];
        for(int s=0;s<3;s++) res[(t*3+s)*D+i]=x;
    }
}
extern "C" __global__ void nano_embed_i8(
    const B *table, const int *ids, unsigned char *res_q, __half *res_s
) {
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const uint4 *tv = reinterpret_cast<const uint4*>(table + (size_t)ids[t] * D);
    uint2 *q0 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 0u) * D);
    uint2 *q1 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 1u) * D);
    uint2 *q2 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 2u) * D);
    __half *s0 = res_s + (size_t)(3u * t + 0u) * 96u;
    __half *s1 = res_s + (size_t)(3u * t + 1u) * 96u;
    __half *s2 = res_s + (size_t)(3u * t + 2u) * 96u;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 raw = tv[vi];
        const B *xb = reinterpret_cast<const B*>(&raw);
        float fv[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) fv[k] = float(xb[k]);
        __half dummy;
        const uint2 p = pack_i8_blk32(fv, lane, &dummy);
        st_cs_u2(&q0[vi], p); st_cs_u2(&q1[vi], p); st_cs_u2(&q2[vi], p);
        if ((lane & 3u) == 0u) {
            const unsigned int g = vi >> 2;
            s0[g] = dummy; s1[g] = dummy; s2[g] = dummy;
        }
    }
}
extern "C" __global__ void nano_read_i8(
    const unsigned char *res_q, const __half *res_s,
    const B *read, const B *w, B *out,
    const B *r2, const B *w2, B *o2
) {
    const unsigned int t = blockIdx.x;
    if (blockIdx.y) { read = r2; w = w2; out = o2; }
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    float f[3], x[16], s = 0.f;
    for (int j = 0; j < 3; j++) f[j] = float(B(sig(float(read[j]))));
    const uint2 *q0 = reinterpret_cast<const uint2*>(res_q + (size_t)(3u * t + 0u) * D);
    const uint2 *q1 = reinterpret_cast<const uint2*>(res_q + (size_t)(3u * t + 1u) * D);
    const uint2 *q2 = reinterpret_cast<const uint2*>(res_q + (size_t)(3u * t + 2u) * D);
    const __half *s0 = res_s + (size_t)(3u * t + 0u) * 96u;
    const __half *s1 = res_s + (size_t)(3u * t + 1u) * 96u;
    const __half *s2 = res_s + (size_t)(3u * t + 2u) * 96u;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const unsigned int g = vi >> 2;
        float r0[8], r1[8], r2v[8];
        unpack_i8_blk32(ld_cs_u2(&q0[vi]), __half2float(s0[g]), r0);
        unpack_i8_blk32(ld_cs_u2(&q1[vi]), __half2float(s1[g]), r1);
        unpack_i8_blk32(ld_cs_u2(&q2[vi]), __half2float(s2[g]), r2v);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float a = fmaf(f[2], r2v[k], fmaf(f[1], r1[k], f[0] * r0[k]));
            x[8 * z + k] = a;
            s = fmaf(a, a, s);
        }
    }
    const float inv = rsqrtf(sum192(s) / D + 1.e-5f);
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    uint4 *ov = reinterpret_cast<uint4*>(out + (size_t)t * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi];
        uint4 oo;
        const B *wb = reinterpret_cast<const B*>(&ww);
        B *ob = reinterpret_cast<B*>(&oo);
        #pragma unroll
        for (int k = 0; k < 8; k++) ob[k] = B(x[8 * z + k] * inv * float(wb[k]));
        ov[vi] = oo;
    }
}
extern "C" __global__ void nano_write_i8(
    unsigned char *res_q, __half *res_s,
    const B *a, const B *b, const B *write, const B *retain
) {
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    float wr[3], keep[3];
    for (int j = 0; j < 3; j++) {
        wr[j] = 2.f * sig(float(write[j]));
        keep[j] = 1.f - .1f * sig(-float(retain[j]));
    }
    const uint4 *av = reinterpret_cast<const uint4*>(a + (size_t)t * D);
    const uint4 *bv = b ? reinterpret_cast<const uint4*>(b + (size_t)t * D) : nullptr;
    uint2 *q0 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 0u) * D);
    uint2 *q1 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 1u) * D);
    uint2 *q2 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 2u) * D);
    __half *s0 = res_s + (size_t)(3u * t + 0u) * 96u;
    __half *s1 = res_s + (size_t)(3u * t + 1u) * 96u;
    __half *s2 = res_s + (size_t)(3u * t + 2u) * 96u;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const unsigned int g = vi >> 2;
        const uint4 va = ld_cs_u4(&av[vi]);
        const uint4 vb = bv ? ld_cs_u4(&bv[vi]) : make_uint4(0u, 0u, 0u, 0u);
        const B *ab = reinterpret_cast<const B*>(&va);
        const B *bb = reinterpret_cast<const B*>(&vb);
        float r0[8], r1[8], r2v[8];
        unpack_i8_blk32(ld_cs_u2(&q0[vi]), __half2float(s0[g]), r0);
        unpack_i8_blk32(ld_cs_u2(&q1[vi]), __half2float(s1[g]), r1);
        unpack_i8_blk32(ld_cs_u2(&q2[vi]), __half2float(s2[g]), r2v);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float v = float(ab[k]) + (bv ? float(bb[k]) : 0.f);
            r0[k] = fmaf(wr[0], v, keep[0] * r0[k]);
            r1[k] = fmaf(wr[1], v, keep[1] * r1[k]);
            r2v[k] = fmaf(wr[2], v, keep[2] * r2v[k]);
        }
        st_cs_u2(&q0[vi], pack_i8_blk32(r0, lane, &s0[g]));
        st_cs_u2(&q1[vi], pack_i8_blk32(r1, lane, &s1[g]));
        st_cs_u2(&q2[vi], pack_i8_blk32(r2v, lane, &s2[g]));
    }
}
extern "C" __global__ void nano_res_i8_to_bf16(
    const unsigned char *res_q, const __half *res_s, B *dst, unsigned int src_off
) {
    const unsigned int t = blockIdx.x, st_t = src_off + t;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (unsigned int s = 0u; s < 3u; s++) {
        const uint2 *qv = reinterpret_cast<const uint2*>(res_q + (size_t)(3u * st_t + s) * D);
        const __half *sv = res_s + (size_t)(3u * st_t + s) * 96u;
        uint4 *ov = reinterpret_cast<uint4*>(dst + (size_t)(3u * t + s) * D);
        #pragma unroll
        for (int z = 0; z < 2; z++) {
            const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
            float fv[8];
            unpack_i8_blk32(ld_cs_u2(&qv[vi]), __half2float(sv[vi >> 2]), fv);
            uint4 oo;
            B *ob = reinterpret_cast<B*>(&oo);
            #pragma unroll
            for (int k = 0; k < 8; k++) ob[k] = B(fv[k]);
            ov[vi] = oo;
        }
    }
}
// Fused stream combination + RMS. Optional second reader sees pre-mixer residuals.
// Block: (192, 1, 1) -> 6 warps x 2 uint4 (128-bit) = 3072 BF16s, 100% contiguous 512B warp bursts.
extern "C" __global__ void nano_read(const B *res,const B *read,const B *w,B *out,
                                    const B *r2,const B *w2,B *o2) {
    atlas_pdl_enter();
    const int t = blockIdx.x;
    if (blockIdx.y) { read = r2; w = w2; out = o2; }
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    float f[3], x[16], s = 0.f;
    for (int j = 0; j < 3; j++) f[j] = float(B(sig(float(read[j]))));
    const uint4 *rv0 = reinterpret_cast<const uint4*>(res + (size_t)(3u * t + 0u) * D);
    const uint4 *rv1 = reinterpret_cast<const uint4*>(res + (size_t)(3u * t + 1u) * D);
    const uint4 *rv2 = reinterpret_cast<const uint4*>(res + (size_t)(3u * t + 2u) * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 p0 = rv0[vi], p1 = rv1[vi], p2 = rv2[vi];
        const B *pb0 = reinterpret_cast<const B*>(&p0);
        const B *pb1 = reinterpret_cast<const B*>(&p1);
        const B *pb2 = reinterpret_cast<const B*>(&p2);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float a = fmaf(f[2], float(pb2[k]), fmaf(f[1], float(pb1[k]), f[0] * float(pb0[k])));
            x[8 * z + k] = a;
            s = fmaf(a, a, s);
        }
    }
    const float inv = rsqrtf(sum192(s) / D + 1.e-5f);
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    uint4 *ov = reinterpret_cast<uint4*>(out + (size_t)t * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi];
        uint4 oo;
        const B *wb = reinterpret_cast<const B*>(&ww);
        B *ob = reinterpret_cast<B*>(&oo);
        #pragma unroll
        for (int k = 0; k < 8; k++) ob[k] = B(x[8 * z + k] * inv * float(wb[k]));
        ov[vi] = oo;
    }
}
// Finish the previous sublayer and feed the next one from registers.
// Round the residual once before both consumers, exactly as write + read.
// Block: (192, 1, 1) -> 6 warps x 2 uint4 (128-bit) burst loads/stores = 3072 BF16s.
extern "C" __global__ void nano_transition(B *res,const B *a,const B *b,
    const B *write,const B *retain,const B *read,const B *w,B *out,
    const B *r2,const B *w2,B *o2) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    float wr[3], keep[3], f[3], h[3], x[16], y[16], s = 0.f, d = 0.f;
    for (int j = 0; j < 3; j++) {
        wr[j] = 2.f * sig(float(write[j]));
        keep[j] = 1.f - .1f * sig(-float(retain[j]));
        f[j] = float(B(sig(float(read[j]))));
        h[j] = r2 ? float(B(sig(float(r2[j])))) : 0.f;
    }
    const uint4 *av = reinterpret_cast<const uint4*>(a + (size_t)t * D);
    const uint4 *bv = b ? reinterpret_cast<const uint4*>(b + (size_t)t * D) : nullptr;
    uint4 *rv0 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 0u) * D);
    uint4 *rv1 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 1u) * D);
    uint4 *rv2 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 2u) * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 va = av[vi];
        const uint4 vb = bv ? bv[vi] : make_uint4(0u, 0u, 0u, 0u);
        uint4 p0 = rv0[vi], p1 = rv1[vi], p2 = rv2[vi];
        const B *ab = reinterpret_cast<const B*>(&va);
        const B *bb = reinterpret_cast<const B*>(&vb);
        B *pb0 = reinterpret_cast<B*>(&p0);
        B *pb1 = reinterpret_cast<B*>(&p1);
        B *pb2 = reinterpret_cast<B*>(&p2);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float v = float(ab[k]) + (bv ? float(bb[k]) : 0.f);
            const B v0 = B(fmaf(wr[0], v, keep[0] * float(pb0[k])));
            const B v1 = B(fmaf(wr[1], v, keep[1] * float(pb1[k])));
            const B v2 = B(fmaf(wr[2], v, keep[2] * float(pb2[k])));
            pb0[k] = v0; pb1[k] = v1; pb2[k] = v2;
            const float l = fmaf(f[2], float(v2), fmaf(f[1], float(v1), f[0] * float(v0)));
            const float m = fmaf(h[2], float(v2), fmaf(h[1], float(v1), h[0] * float(v0)));
            x[8 * z + k] = l; s = fmaf(l, l, s);
            y[8 * z + k] = m; d = fmaf(m, m, d);
        }
        rv0[vi] = p0; rv1[vi] = p1; rv2[vi] = p2;
    }
    float inv, inv2 = 0.f;
    if (r2) {
        const float2 sd = sum192_pair(s, d);
        inv = rsqrtf(sd.x / D + 1.e-5f);
        inv2 = rsqrtf(sd.y / D + 1.e-5f);
    } else {
        inv = rsqrtf(sum192(s) / D + 1.e-5f);
    }
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    const uint4 *w2v = r2 ? reinterpret_cast<const uint4*>(w2) : nullptr;
    uint4 *ov = reinterpret_cast<uint4*>(out + (size_t)t * D);
    uint4 *o2v = r2 ? reinterpret_cast<uint4*>(o2 + (size_t)t * D) : nullptr;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi];
        uint4 oo;
        const B *wb = reinterpret_cast<const B*>(&ww);
        B *ob = reinterpret_cast<B*>(&oo);
        #pragma unroll
        for (int k = 0; k < 8; k++) ob[k] = B(x[8 * z + k] * inv * float(wb[k]));
        ov[vi] = oo;
        if (r2) {
            const uint4 ww2 = w2v[vi];
            uint4 oo2;
            const B *wb2 = reinterpret_cast<const B*>(&ww2);
            B *ob2 = reinterpret_cast<B*>(&oo2);
            #pragma unroll
            for (int k = 0; k < 8; k++) ob2[k] = B(y[8 * z + k] * inv2 * float(wb2[k]));
            o2v[vi] = oo2;
        }
    }
}
// Fused wide-residual transition + bit-exact cuBLASLt MXFP8 activation quantization.
// Block: (192, 1, 1), Grid: (ceil_128(m), 1, 1). 128-bit uint4 residual loads/stores,
// 64-bit uint2 q_out stores, and 32-bit packed sf_out stores.
extern "C" __global__ void nano_transition_mxfp8(
    B *res, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    unsigned char *q_out, unsigned char *sf_out,
    const B *r2, const B *w2, B *o2,
    int m
) {
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    if (t >= (unsigned int)m) {
        if ((lane & 15u) == 0u) {
            #pragma unroll
            for (int z = 0; z < 2; z++) {
                const unsigned int g = (warp * 64u + (unsigned int)z * 32u + lane) >> 2;
                *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, g, 96u)]) = 0u;
            }
        }
        return;
    }
    float wr[3], keep[3], f[3], h[3], x[16], y[16], s = 0.f, d = 0.f;
    for (int j = 0; j < 3; j++) {
        wr[j] = 2.f * sig(float(write[j]));
        keep[j] = 1.f - .1f * sig(-float(retain[j]));
        f[j] = float(B(sig(float(read[j]))));
        h[j] = r2 ? float(B(sig(float(r2[j])))) : 0.f;
    }
    const uint4 *av = reinterpret_cast<const uint4*>(a + (size_t)t * D);
    const uint4 *bv = b ? reinterpret_cast<const uint4*>(b + (size_t)t * D) : nullptr;
    uint4 *rv0 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 0u) * D);
    uint4 *rv1 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 1u) * D);
    uint4 *rv2 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 2u) * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 va = av[vi];
        const uint4 vb = bv ? bv[vi] : make_uint4(0u, 0u, 0u, 0u);
        uint4 p0 = rv0[vi], p1 = rv1[vi], p2 = rv2[vi];
        const B *ab = reinterpret_cast<const B*>(&va);
        const B *bb = reinterpret_cast<const B*>(&vb);
        B *pb0 = reinterpret_cast<B*>(&p0);
        B *pb1 = reinterpret_cast<B*>(&p1);
        B *pb2 = reinterpret_cast<B*>(&p2);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float v = float(ab[k]) + (bv ? float(bb[k]) : 0.f);
            const B v0 = B(fmaf(wr[0], v, keep[0] * float(pb0[k])));
            const B v1 = B(fmaf(wr[1], v, keep[1] * float(pb1[k])));
            const B v2 = B(fmaf(wr[2], v, keep[2] * float(pb2[k])));
            pb0[k] = v0; pb1[k] = v1; pb2[k] = v2;
            const float l = fmaf(f[2], float(v2), fmaf(f[1], float(v1), f[0] * float(v0)));
            const float m = fmaf(h[2], float(v2), fmaf(h[1], float(v1), h[0] * float(v0)));
            x[8 * z + k] = l; s = fmaf(l, l, s);
            y[8 * z + k] = m; d = fmaf(m, m, d);
        }
        rv0[vi] = p0; rv1[vi] = p1; rv2[vi] = p2;
    }
    float inv, inv2 = 0.f;
    if (r2) {
        const float2 sd = sum192_pair(s, d);
        inv = rsqrtf(sd.x / D + 1.e-5f);
        inv2 = rsqrtf(sd.y / D + 1.e-5f);
    } else {
        inv = rsqrtf(sum192(s) / D + 1.e-5f);
    }
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    const uint4 *w2v = r2 ? reinterpret_cast<const uint4*>(w2) : nullptr;
    uint2 *qv = reinterpret_cast<uint2*>(q_out + (size_t)t * D);
    uint4 *o2v = r2 ? reinterpret_cast<uint4*>(o2 + (size_t)t * D) : nullptr;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi];
        const B *wb = reinterpret_cast<const B*>(&ww);
        float fv[8];
        float amax = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float val = float(B(x[8 * z + k] * inv * float(wb[k])));
            fv[k] = val;
            amax = fmaxf(amax, mx_abs_clamped(val));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const int e = mx_e8m0_exponent(amax);
        const float inv_s = mx_inv_scale(e);
        const unsigned int p_lo =
            (unsigned int)mx_e4m3(fv[0], inv_s)
            | ((unsigned int)mx_e4m3(fv[1], inv_s) << 8)
            | ((unsigned int)mx_e4m3(fv[2], inv_s) << 16)
            | ((unsigned int)mx_e4m3(fv[3], inv_s) << 24);
        const unsigned int p_hi =
            (unsigned int)mx_e4m3(fv[4], inv_s)
            | ((unsigned int)mx_e4m3(fv[5], inv_s) << 8)
            | ((unsigned int)mx_e4m3(fv[6], inv_s) << 16)
            | ((unsigned int)mx_e4m3(fv[7], inv_s) << 24);
        qv[vi] = make_uint2(p_lo, p_hi);
        const unsigned int sb = (unsigned int)(e + 127);
        const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb, 4);
        const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb, 8);
        const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb, 12);
        if ((lane & 15u) == 0u) {
            const unsigned int pack4 = sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
            *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, vi >> 2, 96u)]) = pack4;
        }
        if (r2) {
            const uint4 ww2 = w2v[vi];
            uint4 oo2;
            const B *wb2 = reinterpret_cast<const B*>(&ww2);
            B *ob2 = reinterpret_cast<B*>(&oo2);
            #pragma unroll
            for (int k = 0; k < 8; k++) ob2[k] = B(y[8 * z + k] * inv2 * float(wb2[k]));
            o2v[vi] = oo2;
        }
    }
}
// Fused wide-residual transition + bit-exact cuBLASLt 1-term NVFP4 quantization (for GDP & FFN).
// Block: (192, 1, 1), Grid: (ceil_128(m), 1, 1). 128-bit uint4 burst residual loads/stores,
// 1-shuffle 16-elem NVFP4 quantization, 32-bit coalesced q4 stores, and 32-bit packed sf4 stores.
__device__ __forceinline__ void nano_wht16_pair_f32(float (&fv)[8], unsigned int lane) {
    // 8-pt FWHT locally (* 0.25f at stage 1), then stage 4 across (lane, lane ^ 1).
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = fv[i], b = fv[i + 1];
        fv[i] = (a + b) * 0.25f;
        fv[i + 1] = (a - b) * 0.25f;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = fv[i], b0 = fv[i + 2];
        const float a1 = fv[i + 1], b1 = fv[i + 3];
        fv[i] = a0 + b0; fv[i + 2] = a0 - b0;
        fv[i + 1] = a1 + b1; fv[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = fv[i], b = fv[i + 4];
        fv[i] = a + b;
        fv[i + 4] = a - b;
    }
    const bool hi = (lane & 1u) != 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float other = __shfl_xor_sync(0xffffffffu, fv[i], 1);
        fv[i] = hi ? (other - fv[i]) : (fv[i] + other);
    }
}

template <bool WHT>
__device__ __forceinline__ void nano_transition_nvfp4_body(
    B *res, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q4_out, unsigned char *sf4_out,
    const B *r2, const B *w2, B *o2,
    int m
) {
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    if (t >= (unsigned int)m) {
        if ((lane & 7u) == 0u) {
            #pragma unroll
            for (int z = 0; z < 2; z++) {
                const unsigned int g = (warp * 64u + (unsigned int)z * 32u + lane) >> 1;
                *reinterpret_cast<unsigned int*>(&sf4_out[mx_sf_offset(t, g, 192u)]) = 0u;
            }
        }
        return;
    }
    float wr[3], keep[3], f[3], h[3], x[16], y[16], s = 0.f, d = 0.f;
    for (int j = 0; j < 3; j++) {
        wr[j] = 2.f * sig(float(write[j]));
        keep[j] = 1.f - .1f * sig(-float(retain[j]));
        f[j] = float(B(sig(float(read[j]))));
        h[j] = r2 ? float(B(sig(float(r2[j])))) : 0.f;
    }
    const uint4 *av = reinterpret_cast<const uint4*>(a + (size_t)t * D);
    const uint4 *bv = b ? reinterpret_cast<const uint4*>(b + (size_t)t * D) : nullptr;
    uint4 *rv0 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 0u) * D);
    uint4 *rv1 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 1u) * D);
    uint4 *rv2 = reinterpret_cast<uint4*>(res + (size_t)(3u * t + 2u) * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 va = av[vi];
        const uint4 vb = bv ? bv[vi] : make_uint4(0u, 0u, 0u, 0u);
        uint4 p0 = rv0[vi], p1 = rv1[vi], p2 = rv2[vi];
        const B *ab = reinterpret_cast<const B*>(&va);
        const B *bb = reinterpret_cast<const B*>(&vb);
        B *pb0 = reinterpret_cast<B*>(&p0);
        B *pb1 = reinterpret_cast<B*>(&p1);
        B *pb2 = reinterpret_cast<B*>(&p2);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float v = float(ab[k]) + (bv ? float(bb[k]) : 0.f);
            const B v0 = B(fmaf(wr[0], v, keep[0] * float(pb0[k])));
            const B v1 = B(fmaf(wr[1], v, keep[1] * float(pb1[k])));
            const B v2 = B(fmaf(wr[2], v, keep[2] * float(pb2[k])));
            pb0[k] = v0; pb1[k] = v1; pb2[k] = v2;
            const float l = fmaf(f[2], float(v2), fmaf(f[1], float(v1), f[0] * float(v0)));
            const float m = fmaf(h[2], float(v2), fmaf(h[1], float(v1), h[0] * float(v0)));
            x[8 * z + k] = l; s = fmaf(l, l, s);
            y[8 * z + k] = m; d = fmaf(m, m, d);
        }
        rv0[vi] = p0; rv1[vi] = p1; rv2[vi] = p2;
    }
    float inv, inv2 = 0.f;
    if (r2) {
        const float2 sd = sum192_pair(s, d);
        inv = rsqrtf(sd.x / D + 1.e-5f);
        inv2 = rsqrtf(sd.y / D + 1.e-5f);
    } else {
        inv = rsqrtf(sum192(s) / D + 1.e-5f);
    }
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    const uint4 *w2v = r2 ? reinterpret_cast<const uint4*>(w2) : nullptr;
    uint4 *ov = out ? reinterpret_cast<uint4*>(out + (size_t)t * D) : nullptr;
    unsigned int *q4v = reinterpret_cast<unsigned int*>(q4_out + (size_t)t * (D / 2u));
    uint4 *o2v = r2 ? reinterpret_cast<uint4*>(o2 + (size_t)t * D) : nullptr;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi];
        uint4 oo;
        const B *wb = reinterpret_cast<const B*>(&ww);
        B *ob = reinterpret_cast<B*>(&oo);
        float fv[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const B bv_o = B(x[8 * z + k] * inv * float(wb[k]));
            ob[k] = bv_o;
            fv[k] = float(bv_o);
        }
        if (ov) ov[vi] = oo;
        if constexpr (WHT) {
            nano_wht16_pair_f32(fv, lane);
        }
        float amax = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) amax = fmaxf(amax, fabsf(fv[k]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        unsigned int packed4 = 0u;
        unsigned int sb0 = 0u;
        if (amax > 0.f) {
            const float raw0 = fminf(amax * (8.0f / 6.0f), 448.0f);
            const unsigned char sb_b = (unsigned char)__nv_cvt_float_to_fp8(raw0, __NV_SATFINITE, __NV_E4M3);
            sb0 = (unsigned int)sb_b;
            const float dec0 = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb_b));
            if (sb_b != 0u) {
                const float inv0 = 8.0f / dec0;
                const unsigned int p0 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                    make_float2(fv[0] * inv0, fv[1] * inv0), __NV_E2M1, cudaRoundNearest);
                const unsigned int p1 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                    make_float2(fv[2] * inv0, fv[3] * inv0), __NV_E2M1, cudaRoundNearest);
                const unsigned int p2 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                    make_float2(fv[4] * inv0, fv[5] * inv0), __NV_E2M1, cudaRoundNearest);
                const unsigned int p3 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                    make_float2(fv[6] * inv0, fv[7] * inv0), __NV_E2M1, cudaRoundNearest);
                packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            }
        }
        q4v[vi] = packed4;
        const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb0, 2);
        const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb0, 4);
        const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb0, 6);
        if ((lane & 7u) == 0u) {
            const unsigned int pack4 = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
            *reinterpret_cast<unsigned int*>(&sf4_out[mx_sf_offset(t, vi >> 1, 192u)]) = pack4;
        }
        if (r2) {
            const uint4 ww2 = w2v[vi];
            uint4 oo2;
            const B *wb2 = reinterpret_cast<const B*>(&ww2);
            B *ob2 = reinterpret_cast<B*>(&oo2);
            #pragma unroll
            for (int k = 0; k < 8; k++) ob2[k] = B(y[8 * z + k] * inv2 * float(wb2[k]));
            o2v[vi] = oo2;
        }
    }
}
extern "C" __global__ void nano_transition_nvfp4(
    B *res, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q4_out, unsigned char *sf4_out,
    const B *r2, const B *w2, B *o2,
    int m
) {
    nano_transition_nvfp4_body<false>(res, a, b, write, retain, read, w, out, q4_out, sf4_out, r2, w2, o2, m);
}
extern "C" __global__ void nano_transition_nvfp4_wht(
    B *res, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q4_out, unsigned char *sf4_out,
    const B *r2, const B *w2, B *o2,
    int m
) {
    nano_transition_nvfp4_body<true>(res, a, b, write, retain, read, w, out, q4_out, sf4_out, r2, w2, o2, m);
}
template <int MODE, bool WHT = false>
__device__ __forceinline__ void nano_transition_i8_body(
    unsigned char *res_q, __half *res_s,
    const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q_out, unsigned char *sf_out,
    const B *r2, const B *w2, B *o2,
    unsigned char *o2_q, unsigned char *o2_sf,
    int m
) {
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    if (t >= (unsigned int)m) {
        if constexpr (MODE == 1) {
            if ((lane & 15u) == 0u) {
                #pragma unroll
                for (int z = 0; z < 2; z++) {
                    const unsigned int g = (warp * 64u + (unsigned int)z * 32u + lane) >> 2;
                    *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, g, 96u)]) = 0u;
                }
            }
        } else if constexpr (MODE == 2) {
            if ((lane & 7u) == 0u) {
                #pragma unroll
                for (int z = 0; z < 2; z++) {
                    const unsigned int g = (warp * 64u + (unsigned int)z * 32u + lane) >> 1;
                    *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, g, 192u)]) = 0u;
                }
            }
        }
        if (o2_sf && (lane & 15u) == 0u) {
            #pragma unroll
            for (int z = 0; z < 2; z++) {
                const unsigned int g = (warp * 64u + (unsigned int)z * 32u + lane) >> 2;
                *reinterpret_cast<unsigned int*>(&o2_sf[mx_sf_offset(t, g, 96u)]) = 0u;
            }
        }
        return;
    }
    float wr[3], keep[3], f[3], h[3], x[16], y[16], s = 0.f, d = 0.f;
    for (int j = 0; j < 3; j++) {
        wr[j] = 2.f * sig(float(write[j]));
        keep[j] = 1.f - .1f * sig(-float(retain[j]));
        f[j] = float(B(sig(float(read[j]))));
        h[j] = r2 ? float(B(sig(float(r2[j])))) : 0.f;
    }
    const uint4 *av = reinterpret_cast<const uint4*>(a + (size_t)t * D);
    const uint4 *bv = b ? reinterpret_cast<const uint4*>(b + (size_t)t * D) : nullptr;
    uint2 *q0 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 0u) * D);
    uint2 *q1 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 1u) * D);
    uint2 *q2 = reinterpret_cast<uint2*>(res_q + (size_t)(3u * t + 2u) * D);
    __half *s0 = res_s + (size_t)(3u * t + 0u) * 96u;
    __half *s1 = res_s + (size_t)(3u * t + 1u) * 96u;
    __half *s2 = res_s + (size_t)(3u * t + 2u) * 96u;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const unsigned int g = vi >> 2;
        const uint4 va = ld_cs_u4(&av[vi]);
        const uint4 vb = bv ? ld_cs_u4(&bv[vi]) : make_uint4(0u, 0u, 0u, 0u);
        const B *ab = reinterpret_cast<const B*>(&va);
        const B *bb = reinterpret_cast<const B*>(&vb);
        float r0[8], r1[8], r2v[8];
        unpack_i8_blk32(ld_cs_u2(&q0[vi]), __half2float(s0[g]), r0);
        unpack_i8_blk32(ld_cs_u2(&q1[vi]), __half2float(s1[g]), r1);
        unpack_i8_blk32(ld_cs_u2(&q2[vi]), __half2float(s2[g]), r2v);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float v = float(ab[k]) + (bv ? float(bb[k]) : 0.f);
            const float v0 = fmaf(wr[0], v, keep[0] * r0[k]);
            const float v1 = fmaf(wr[1], v, keep[1] * r1[k]);
            const float v2 = fmaf(wr[2], v, keep[2] * r2v[k]);
            r0[k] = v0; r1[k] = v1; r2v[k] = v2;
            const float l = fmaf(f[2], v2, fmaf(f[1], v1, f[0] * v0));
            const float mv = fmaf(h[2], v2, fmaf(h[1], v1, h[0] * v0));
            x[8 * z + k] = l; s = fmaf(l, l, s);
            y[8 * z + k] = mv; d = fmaf(mv, mv, d);
        }
        st_cs_u2(&q0[vi], pack_i8_blk32(r0, lane, &s0[g]));
        st_cs_u2(&q1[vi], pack_i8_blk32(r1, lane, &s1[g]));
        st_cs_u2(&q2[vi], pack_i8_blk32(r2v, lane, &s2[g]));
    }
    float inv, inv2 = 0.f;
    if (r2) {
        const float2 sd = sum192_pair(s, d);
        inv = rsqrtf(sd.x / D + 1.e-5f);
        inv2 = rsqrtf(sd.y / D + 1.e-5f);
    } else {
        inv = rsqrtf(sum192(s) / D + 1.e-5f);
    }
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    const uint4 *w2v = r2 ? reinterpret_cast<const uint4*>(w2) : nullptr;
    uint4 *o2v = (r2 && o2) ? reinterpret_cast<uint4*>(o2 + (size_t)t * D) : nullptr;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi];
        const B *wb = reinterpret_cast<const B*>(&ww);
        if constexpr (MODE == 0) {
            uint4 oo;
            B *ob = reinterpret_cast<B*>(&oo);
            #pragma unroll
            for (int k = 0; k < 8; k++) ob[k] = B(x[8 * z + k] * inv * float(wb[k]));
            st_cs_u4(reinterpret_cast<uint4*>(out + (size_t)t * D) + vi, oo);
        } else if constexpr (MODE == 1) {
            uint4 oo;
            B *ob = reinterpret_cast<B*>(&oo);
            float fv[8], amax = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const B bv_o = B(x[8 * z + k] * inv * float(wb[k]));
                ob[k] = bv_o;
                const float val = float(bv_o);
                fv[k] = val;
                amax = fmaxf(amax, mx_abs_clamped(val));
            }
            if (out) st_cs_u4(reinterpret_cast<uint4*>(out + (size_t)t * D) + vi, oo);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const int e = mx_e8m0_exponent(amax);
            const float inv_s = mx_inv_scale(e);
            const unsigned int p_lo =
                (unsigned int)mx_e4m3(fv[0], inv_s)
                | ((unsigned int)mx_e4m3(fv[1], inv_s) << 8)
                | ((unsigned int)mx_e4m3(fv[2], inv_s) << 16)
                | ((unsigned int)mx_e4m3(fv[3], inv_s) << 24);
            const unsigned int p_hi =
                (unsigned int)mx_e4m3(fv[4], inv_s)
                | ((unsigned int)mx_e4m3(fv[5], inv_s) << 8)
                | ((unsigned int)mx_e4m3(fv[6], inv_s) << 16)
                | ((unsigned int)mx_e4m3(fv[7], inv_s) << 24);
            st_cs_u2(reinterpret_cast<uint2*>(q_out + (size_t)t * D) + vi, make_uint2(p_lo, p_hi));
            const unsigned int sb = (unsigned int)(e + 127);
            const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb, 4);
            const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb, 8);
            const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb, 12);
            if ((lane & 15u) == 0u) {
                const unsigned int pack4 = sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, vi >> 2, 96u)]) = pack4;
            }
        } else {
            uint4 oo;
            B *ob = reinterpret_cast<B*>(&oo);
            float fv[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const B bv_o = B(x[8 * z + k] * inv * float(wb[k]));
                ob[k] = bv_o;
                fv[k] = float(bv_o);
            }
            if (out) st_cs_u4(reinterpret_cast<uint4*>(out + (size_t)t * D) + vi, oo);
            if constexpr (WHT) {
                nano_wht16_pair_f32(fv, lane);
            }
            float amax = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) amax = fmaxf(amax, fabsf(fv[k]));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            unsigned int packed4 = 0u, sb0 = 0u;
            if (amax > 0.f) {
                const float raw0 = fminf(amax * (8.0f / 6.0f), 448.0f);
                const unsigned char sb_b = (unsigned char)__nv_cvt_float_to_fp8(raw0, __NV_SATFINITE, __NV_E4M3);
                sb0 = (unsigned int)sb_b;
                const float dec0 = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb_b));
                if (sb_b != 0u) {
                    const float inv0 = 8.0f / dec0;
                    const unsigned int p0 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(fv[0] * inv0, fv[1] * inv0), __NV_E2M1, cudaRoundNearest);
                    const unsigned int p1 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(fv[2] * inv0, fv[3] * inv0), __NV_E2M1, cudaRoundNearest);
                    const unsigned int p2 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(fv[4] * inv0, fv[5] * inv0), __NV_E2M1, cudaRoundNearest);
                    const unsigned int p3 = (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(fv[6] * inv0, fv[7] * inv0), __NV_E2M1, cudaRoundNearest);
                    packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                }
            }
            st_cs_u32(reinterpret_cast<unsigned int*>(q_out + (size_t)t * (D / 2u)) + vi, packed4);
            const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb0, 2);
            const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb0, 4);
            const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb0, 6);
            if ((lane & 7u) == 0u) {
                const unsigned int pack4 = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, vi >> 1, 192u)]) = pack4;
            }
        }
        if (r2) {
            const uint4 ww2 = w2v[vi];
            uint4 oo2;
            const B *wb2 = reinterpret_cast<const B*>(&ww2);
            B *ob2 = reinterpret_cast<B*>(&oo2);
            float f2[8], amax2 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const B bv2 = B(y[8 * z + k] * inv2 * float(wb2[k]));
                ob2[k] = bv2;
                if (o2_q) {
                    const float v2 = float(bv2);
                    f2[k] = v2;
                    amax2 = fmaxf(amax2, mx_abs_clamped(v2));
                }
            }
            if (o2v) st_cs_u4(&o2v[vi], oo2);
            if (o2_q) {
                amax2 = fmaxf(amax2, __shfl_xor_sync(0xffffffffu, amax2, 1));
                amax2 = fmaxf(amax2, __shfl_xor_sync(0xffffffffu, amax2, 2));
                const int e2 = mx_e8m0_exponent(amax2);
                const float inv_s2 = mx_inv_scale(e2);
                const unsigned int p_lo =
                    (unsigned int)mx_e4m3(f2[0], inv_s2)
                    | ((unsigned int)mx_e4m3(f2[1], inv_s2) << 8)
                    | ((unsigned int)mx_e4m3(f2[2], inv_s2) << 16)
                    | ((unsigned int)mx_e4m3(f2[3], inv_s2) << 24);
                const unsigned int p_hi =
                    (unsigned int)mx_e4m3(f2[4], inv_s2)
                    | ((unsigned int)mx_e4m3(f2[5], inv_s2) << 8)
                    | ((unsigned int)mx_e4m3(f2[6], inv_s2) << 16)
                    | ((unsigned int)mx_e4m3(f2[7], inv_s2) << 24);
                st_cs_u2(reinterpret_cast<uint2*>(o2_q + (size_t)t * D) + vi, make_uint2(p_lo, p_hi));
                const unsigned int sb = (unsigned int)(e2 + 127);
                const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb, 4);
                const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb, 8);
                const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb, 12);
                if ((lane & 15u) == 0u) {
                    const unsigned int pack4 = sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                    *reinterpret_cast<unsigned int*>(&o2_sf[mx_sf_offset(t, vi >> 2, 96u)]) = pack4;
                }
            }
        }
    }
}
extern "C" __global__ void nano_transition_i8(
    unsigned char *res_q, __half *res_s, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w, B *out,
    const B *r2, const B *w2, B *o2, unsigned char *o2_q, unsigned char *o2_sf, int m
) {
    nano_transition_i8_body<0>(res_q, res_s, a, b, write, retain, read, w, out, nullptr, nullptr, r2, w2, o2, o2_q, o2_sf, m);
}
extern "C" __global__ void nano_transition_mxfp8_i8(
    unsigned char *res_q, __half *res_s, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q_out, unsigned char *sf_out,
    const B *r2, const B *w2, B *o2, unsigned char *o2_q, unsigned char *o2_sf, int m
) {
    nano_transition_i8_body<1>(res_q, res_s, a, b, write, retain, read, w, out, q_out, sf_out, r2, w2, o2, o2_q, o2_sf, m);
}
extern "C" __global__ void nano_transition_nvfp4_i8(
    unsigned char *res_q, __half *res_s, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q4_out, unsigned char *sf4_out,
    const B *r2, const B *w2, B *o2, unsigned char *o2_q, unsigned char *o2_sf, int m
) {
    nano_transition_i8_body<2, false>(res_q, res_s, a, b, write, retain, read, w, out, q4_out, sf4_out, r2, w2, o2, o2_q, o2_sf, m);
}
extern "C" __global__ void nano_transition_nvfp4_i8_wht(
    unsigned char *res_q, __half *res_s, const B *a, const B *b,
    const B *write, const B *retain, const B *read, const B *w,
    B *out, unsigned char *q4_out, unsigned char *sf4_out,
    const B *r2, const B *w2, B *o2, unsigned char *o2_q, unsigned char *o2_sf, int m
) {
    nano_transition_i8_body<2, true>(res_q, res_s, a, b, write, retain, read, w, out, q4_out, sf4_out, r2, w2, o2, o2_q, o2_sf, m);
}
extern "C" __global__ void nano_write(B *res,const B *a,const B *b,const B *write,const B *retain) {
    atlas_pdl_enter();
    int i=blockIdx.x*256+threadIdx.x, j=(i/D*3)*D+i%D;
    float v=float(a[i])+(b?float(b[i]):0.f);
    #pragma unroll
    for(int s=0;s<3;s++){
        float old=float(res[j+s*D]);
        res[j+s*D]=B(fmaf(2.f*sig(float(write[s])),v,(1.f-.1f*sig(-float(retain[s])))*old));
    }
}
extern "C" __global__ void nano_relu(B *x) {
    atlas_pdl_enter();
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=B(act(float(x[i])));
}
// Channel-major 4-tap filter. Keep only three unactivated samples per channel.
__device__ __forceinline__ void conv_step(B *x,const B *w,B *hist,B *saved,int dim,int rows) {
    int i=blockIdx.x*256+threadIdx.x;
    B u=hist[i],v=hist[i+dim],z=hist[i+dim*2];
    for(int t=0;t<rows;t++){
        B a=x[t*dim+i];
        float s=float(u)*float(w[4*i])+float(v)*float(w[4*i+1])
               +float(z)*float(w[4*i+2])+float(a)*float(w[4*i+3]);
        x[t*dim+i]=B(s*sig(s)); u=v; v=z; z=a;
        if(saved && !t){saved[i]=u;saved[i+dim]=v;saved[i+dim*2]=z;}
    }
    hist[i]=u; hist[i+dim]=v; hist[i+dim*2]=z;
}
extern "C" __global__ void nano_conv(B *x,const B *w,B *hist,B *saved,int dim,int rows) {
    conv_step(x,w,hist,saved,dim,rows);
}
extern "C" __global__ void nano_conv_lanes(B *x,const B *w,B *hist,B *saved,const int *p,int dim) {
    int step=-p[0], l=blockIdx.y, slot=p[2+l*4], parity=p[5+l*4];
    size_t shift=size_t(slot)*(NANO_REC/2);
    B *src=(parity?saved:hist)+shift;
    B *alt=(parity?hist:saved)+shift;
    if(step==1) {
        conv_step(x+l*dim,w,src,nullptr,dim,1);
        return;
    }
    int i=blockIdx.x*256+threadIdx.x;
    B u=src[i],v=src[i+dim],z=src[i+dim*2];
    B *xl=x+l*2*dim;
    // Row 0 -> write rollback-safe state back to src; Row 1 -> write accepted state to alt.
    B a0=xl[i];
    float s0=float(u)*float(w[4*i])+float(v)*float(w[4*i+1])
            +float(z)*float(w[4*i+2])+float(a0)*float(w[4*i+3]);
    xl[i]=B(s0*sig(s0));
    u=v; v=z; z=a0;
    src[i]=u; src[i+dim]=v; src[i+dim*2]=z;
    B a1=xl[dim+i];
    float s1=float(u)*float(w[4*i])+float(v)*float(w[4*i+1])
            +float(z)*float(w[4*i+2])+float(a1)*float(w[4*i+3]);
    xl[dim+i]=B(s1*sig(s1));
    alt[i]=v; alt[i+dim]=z; alt[i+dim*2]=a1;
}
// Multi-depth MTP (step = K+1 in 3..=8): row 0 writes in-place to src (zero-copy a=0),
// row 1 writes to alt (zero-copy a=1 via parity flip), rows >= 2 write to k_snap[l*step + row].
extern "C" __global__ void nano_conv_lanes_k(
    B *x, const B *w, B *hist, B *saved, B *k_snap, const int *p, int dim
) {
    int step=-p[0], l=blockIdx.y, slot=p[2+l*4], parity=p[5+l*4];
    size_t shift=size_t(slot)*(NANO_REC/2);
    B *src=(parity?saved:hist)+shift;
    B *alt=(parity?hist:saved)+shift;
    int i=blockIdx.x*256+threadIdx.x;
    B u=src[i], v=src[i+dim], z=src[i+dim*2];
    B *xl=x+l*step*dim;
    for(int row=0;row<step;row++) {
        B a=xl[row*dim+i];
        float s=float(u)*float(w[4*i])+float(v)*float(w[4*i+1])
               +float(z)*float(w[4*i+2])+float(a)*float(w[4*i+3]);
        xl[row*dim+i]=B(s*sig(s));
        u=v; v=z; z=a;
        B *dst=(row==0)?src:((row==1)?alt:(k_snap+size_t(l*step+row)*(NANO_REC/2)));
        dst[i]=u; dst[i+dim]=v; dst[i+dim*2]=z;
    }
}
// Tree-DFlash2 depthwise 4-tap conv over S <= 16 DFS pre-order tree nodes.
// Keeps all 16 raw input values in registers; writes row 0 state to src and row r>=1 to k_snap[r].
extern "C" __global__ void nano_conv_tree(
    B *x, const B *w, B *hist, B *saved, B *k_snap, const int *p, const int *tree_meta, int dim
) {
    int step = -p[0], slot = p[2], parity = p[5];
    size_t shift = size_t(slot) * (NANO_REC / 2);
    B *src = (parity ? saved : hist) + shift;
    int i = blockIdx.x * 256 + threadIdx.x;
    B h0 = src[i], h1 = src[i + dim], h2 = src[i + dim * 2];
    const int *tree_parent = tree_meta;
    B raw[16];
    for (int row = 0; row < step; ++row) {
        B a = x[row * dim + i];
        raw[row] = a;
        int p1 = tree_parent[row];
        int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
        int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
        B u, v, z;
        if (p1 < 0) {
            u = h0; v = h1; z = h2;
        } else if (p2 < 0) {
            u = h1; v = h2; z = raw[p1];
        } else if (p3 < 0) {
            u = h2; v = raw[p2]; z = raw[p1];
        } else {
            u = raw[p3]; v = raw[p2]; z = raw[p1];
        }
        float s = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
                + float(z) * float(w[4 * i + 2]) + float(a) * float(w[4 * i + 3]);
        x[row * dim + i] = B(s * sig(s));
        B *dst = (row == 0) ? src : (k_snap + size_t(row) * (NANO_REC / 2));
        dst[i] = v; dst[i + dim] = z; dst[i + dim * 2] = a;
    }
}
// Fused Q+K+V decode/verify 4-tap causal conv (66 CTAs = 12 Q + 36 K + 18 V, eliminates 64 launches/step).
__device__ __forceinline__ void conv_select_qkv(
    B *xq, B *xk, B *xv, const B *wq, const B *wk, const B *wv,
    B *&x, const B *&w, int &dim, int &i, size_t &h_off
) {
    int bx = blockIdx.x;
    if (bx < 12) {
        x = xq; w = wq; dim = 3072; i = bx * 256 + threadIdx.x; h_off = 0u;
    } else if (bx < 48) {
        x = xk; w = wk; dim = 9216; i = (bx - 12) * 256 + threadIdx.x; h_off = 3072u * 3u;
    } else {
        x = xv; w = wv; dim = 4608; i = (bx - 48) * 256 + threadIdx.x; h_off = 12288u * 3u;
    }
}
extern "C" __global__ void nano_conv_qkv(
    B *xq, B *xk, B *xv, const B *wq, const B *wk, const B *wv,
    B *hist, B *saved, int rows
) {
    atlas_pdl_enter();
    B *x; const B *w; int dim, i; size_t h_off;
    conv_select_qkv(xq, xk, xv, wq, wk, wv, x, w, dim, i, h_off);
    hist += h_off;
    if (saved) saved += h_off;
    B u = hist[i], v = hist[i + dim], z = hist[i + dim * 2];
    for (int t = 0; t < rows; ++t) {
        B a = x[t * dim + i];
        float s = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
                + float(z) * float(w[4 * i + 2]) + float(a) * float(w[4 * i + 3]);
        x[t * dim + i] = B(s * sig(s));
        u = v; v = z; z = a;
        if (saved && !t) { saved[i] = u; saved[i + dim] = v; saved[i + dim * 2] = z; }
    }
    hist[i] = u; hist[i + dim] = v; hist[i + dim * 2] = z;
}
extern "C" __global__ void nano_conv_lanes_qkv(
    B *xq, B *xk, B *xv, const B *wq, const B *wk, const B *wv,
    B *hist, B *saved, const int *p
) {
    atlas_pdl_enter();
    B *x; const B *w; int dim, i; size_t h_off;
    conv_select_qkv(xq, xk, xv, wq, wk, wv, x, w, dim, i, h_off);
    int step = -p[0], l = blockIdx.y, slot = p[2 + l * 4], parity = p[5 + l * 4];
    size_t shift = size_t(slot) * (NANO_REC / 2) + h_off;
    B *src = (parity ? saved : hist) + shift;
    B *alt = (parity ? hist : saved) + shift;
    if (step == 1) {
        B u = src[i], v = src[i + dim], z = src[i + dim * 2];
        B a = x[l * dim + i];
        float s = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
                + float(z) * float(w[4 * i + 2]) + float(a) * float(w[4 * i + 3]);
        x[l * dim + i] = B(s * sig(s));
        src[i] = v; src[i + dim] = z; src[i + dim * 2] = a;
        return;
    }
    B u = src[i], v = src[i + dim], z = src[i + dim * 2];
    B *xl = x + l * 2 * dim;
    B a0 = xl[i];
    float s0 = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
             + float(z) * float(w[4 * i + 2]) + float(a0) * float(w[4 * i + 3]);
    xl[i] = B(s0 * sig(s0));
    u = v; v = z; z = a0;
    src[i] = u; src[i + dim] = v; src[i + dim * 2] = z;
    B a1 = xl[dim + i];
    float s1 = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
             + float(z) * float(w[4 * i + 2]) + float(a1) * float(w[4 * i + 3]);
    xl[dim + i] = B(s1 * sig(s1));
    alt[i] = v; alt[i + dim] = z; alt[i + dim * 2] = a1;
}
extern "C" __global__ void nano_conv_lanes_k_qkv(
    B *xq, B *xk, B *xv, const B *wq, const B *wk, const B *wv,
    B *hist, B *saved, B *k_snap, const int *p
) {
    atlas_pdl_enter();
    B *x; const B *w; int dim, i; size_t h_off;
    conv_select_qkv(xq, xk, xv, wq, wk, wv, x, w, dim, i, h_off);
    int step = -p[0], l = blockIdx.y, slot = p[2 + l * 4], parity = p[5 + l * 4];
    size_t shift = size_t(slot) * (NANO_REC / 2) + h_off;
    B *src = (parity ? saved : hist) + shift;
    B *alt = (parity ? hist : saved) + shift;
    B u = src[i], v = src[i + dim], z = src[i + dim * 2];
    B *xl = x + l * step * dim;
    for (int row = 0; row < step; ++row) {
        B a = xl[row * dim + i];
        float s = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
                + float(z) * float(w[4 * i + 2]) + float(a) * float(w[4 * i + 3]);
        xl[row * dim + i] = B(s * sig(s));
        u = v; v = z; z = a;
        B *dst = (row == 0) ? src : ((row == 1) ? alt : (k_snap + size_t(l * step + row) * (NANO_REC / 2) + h_off));
        dst[i] = u; dst[i + dim] = v; dst[i + dim * 2] = z;
    }
}
extern "C" __global__ void nano_conv_tree_qkv(
    B *xq, B *xk, B *xv, const B *wq, const B *wk, const B *wv,
    B *hist, B *saved, B *k_snap, const int *p, const int *tree_meta
) {
    atlas_pdl_enter();
    B *x; const B *w; int dim, i; size_t h_off;
    conv_select_qkv(xq, xk, xv, wq, wk, wv, x, w, dim, i, h_off);
    int step = -p[0], slot = p[2], parity = p[5];
    size_t shift = size_t(slot) * (NANO_REC / 2) + h_off;
    B *src = (parity ? saved : hist) + shift;
    B h0 = src[i], h1 = src[i + dim], h2 = src[i + dim * 2];
    const int *tree_parent = tree_meta;
    B raw[16];
    for (int row = 0; row < step; ++row) {
        B a = x[row * dim + i];
        raw[row] = a;
        int p1 = tree_parent[row];
        int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
        int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
        B u, v, z;
        if (p1 < 0) {
            u = h0; v = h1; z = h2;
        } else if (p2 < 0) {
            u = h1; v = h2; z = raw[p1];
        } else if (p3 < 0) {
            u = h2; v = raw[p2]; z = raw[p1];
        } else {
            u = raw[p3]; v = raw[p2]; z = raw[p1];
        }
        float s = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
                + float(z) * float(w[4 * i + 2]) + float(a) * float(w[4 * i + 3]);
        x[row * dim + i] = B(s * sig(s));
        B *dst = (row == 0) ? src : (k_snap + size_t(row) * (NANO_REC / 2) + h_off);
        dst[i] = v; dst[i + dim] = z; dst[i + dim * 2] = a;
    }
}
// SparkLing-style register-resident state. One warp owns a [128] column,
// one state read/write for all three updates and the whole prompt tile.
__device__ __forceinline__ void gdp_step(const B *q,const B *k,const B *v,const B *beta,
    const B *decay,const B *alog,const B *bias,float *state,float *y,float *saved,int rows) {
    int h=blockIdx.x, lane=threadIdx.x%32, c=blockIdx.y*8+threadIdx.x/32;
    float a[4]; state+=(h*64+c)*128+lane;
    for(int i=0;i<4;i++) a[i]=state[32*i];
    for(int t=0;t<rows;t++){
        int head=t*H+h;
        float dt=float(decay[head])+float(bias[h]);
        float g=expf(-expf(float(alog[h]))*(fmaxf(dt,0.f)+log1pf(expf(-fabsf(dt)))));
        for(int i=0;i<4;i++) a[i]*=g;
        #pragma unroll
        for(int j=0;j<3;j++) {
            int r=head*3+j;
            float key[4],n=0,dot=0;
            for(int i=0;i<4;i++) {
                key[i]=float(k[r*128+32*i+lane]); n+=key[i]*key[i]; dot+=a[i]*key[i];
            }
            float inv=rsqrtf(sum32(n)+1.e-6f);
            float d=(float(v[r*64+c])-sum32(dot)*inv)*sig(float(beta[r]))*inv;
            for(int i=0;i<4;i++) a[i]=fmaf(d,key[i],a[i]);
        }
        if(saved && !t) {
            float *dst=saved+(h*64+c)*128+lane;
            for(int i=0;i<4;i++) dst[32*i]=a[i];
        }
        float dot=0,n=0;
        for(int i=0;i<4;i++) {
            float x=float(q[head*128+32*i+lane]); dot+=a[i]*x; n+=x*x;
        }
        float z=sum32(dot)*rsqrtf((sum32(n)+1.e-6f)*128.f);
        if(!lane) y[head*64+c]=z;
    }
    for(int i=0;i<4;i++) state[32*i]=a[i];
}
extern "C" __global__ void nano_gdp(const B *q,const B *k,const B *v,const B *beta,
    const B *decay,const B *alog,const B *bias,float *state,float *y,float *saved,int rows) {
    atlas_pdl_enter();
    gdp_step(q,k,v,beta,decay,alog,bias,state,y,saved,rows);
}
extern "C" __global__ void nano_gdp_lanes(const B *q,const B *k,const B *v,const B *beta,
    const B *decay,const B *alog,const B *bias,float *state,float *y,float *saved,const int *p) {
    atlas_pdl_enter();
    int step=-p[0], l=blockIdx.z, slot=p[2+l*4], parity=p[5+l*4];
    int t=l*step;
    size_t shift=size_t(slot)*(NANO_REC/4);
    float *src=(parity?saved:state)+shift;
    float *alt=(parity?state:saved)+shift;
    if(step==1) {
        gdp_step(q+t*3072,k+t*9216,v+t*4608,beta+t*72,decay+t*24,alog,bias,
            src,y+t*1536,nullptr,1);
        return;
    }
    int h=blockIdx.x, lane=threadIdx.x%32, c=blockIdx.y*8+threadIdx.x/32;
    size_t col=size_t(h*64+c)*128+lane;
    float a[4];
    for(int i=0;i<4;i++) a[i]=ld_cs_f32(src+col+32*i);
    q+=t*3072; k+=t*9216; v+=t*4608; beta+=t*72; decay+=t*24; y+=t*1536;
    __shared__ float s_g[2];
    if (threadIdx.x < 2) {
        int head = int(threadIdx.x) * H + h;
        float dt = float(decay[head]) + float(bias[h]);
        s_g[threadIdx.x] = expf(-expf(float(alog[h])) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
    }
    __syncthreads();
    for(int row=0;row<2;row++){
        int head=row*H+h;
        float g=s_g[row];
        for(int i=0;i<4;i++) a[i]*=g;
        #pragma unroll
        for(int j=0;j<3;j++) {
            int r=head*3+j;
            float key[4],n=0,dot=0;
            for(int i=0;i<4;i++) {
                key[i]=float(k[r*128+32*i+lane]); n+=key[i]*key[i]; dot+=a[i]*key[i];
            }
            float inv=rsqrtf(sum32(n)+1.e-6f);
            float d=(float(v[r*64+c])-sum32(dot)*inv)*sig(float(beta[r]))*inv;
            for(int i=0;i<4;i++) a[i]=fmaf(d,key[i],a[i]);
        }
        float *dst=(row==0?src:alt)+col;
        for(int i=0;i<4;i++) st_cs_f32(dst + 32*i, a[i]);
        float dot=0,n=0;
        for(int i=0;i<4;i++) {
            float x=float(q[head*128+32*i+lane]); dot+=a[i]*x; n+=x*x;
        }
        float z=sum32(dot)*rsqrtf((sum32(n)+1.e-6f)*128.f);
        if(!lane) y[head*64+c]=z;
    }
}
// Multi-depth MTP (step = K+1 in 3..=8): row 0 writes in-place to src (zero-copy a=0),
// row 1 writes to alt (zero-copy a=1 via parity flip), rows >= 2 write to k_snap[l*step + row].
extern "C" __global__ void nano_gdp_lanes_k(
    const B *q, const B *k, const B *v, const B *beta, const B *decay,
    const B *alog, const B *bias, float *state, float *y,
    float *saved, float *k_snap, const int *p
) {
    atlas_pdl_enter();
    int step=-p[0], l=blockIdx.z, slot=p[2+l*4], parity=p[5+l*4];
    int t=l*step;
    size_t shift=size_t(slot)*(NANO_REC/4);
    float *src=(parity?saved:state)+shift;
    float *alt=(parity?state:saved)+shift;
    int h=blockIdx.x, lane=threadIdx.x%32, c=blockIdx.y*8+threadIdx.x/32;
    size_t col=size_t(h*64+c)*128+lane;
    float a[4];
    for(int i=0;i<4;i++) a[i]=ld_cs_f32(src+col+32*i);
    q+=t*3072; k+=t*9216; v+=t*4608; beta+=t*72; decay+=t*24; y+=t*1536;
    __shared__ float s_g[16];
    if (threadIdx.x < (unsigned int)step) {
        int head = int(threadIdx.x) * H + h;
        float dt = float(decay[head]) + float(bias[h]);
        s_g[threadIdx.x] = expf(-expf(float(alog[h])) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
    }
    __syncthreads();
    for(int row=0;row<step;row++) {
        int head=row*H+h;
        float g=s_g[row];
        for(int i=0;i<4;i++) a[i]*=g;
        #pragma unroll
        for(int j=0;j<3;j++) {
            int r=head*3+j;
            float key[4],n=0,dot=0;
            for(int i=0;i<4;i++) {
                key[i]=float(k[r*128+32*i+lane]); n+=key[i]*key[i]; dot+=a[i]*key[i];
            }
            float inv=rsqrtf(sum32(n)+1.e-6f);
            float d=(float(v[r*64+c])-sum32(dot)*inv)*sig(float(beta[r]))*inv;
            for(int i=0;i<4;i++) a[i]=fmaf(d,key[i],a[i]);
        }
        float *dst=((row==0)?src:((row==1)?alt:(k_snap+size_t(l*step+row)*(NANO_REC/4))))+col;
        for(int i=0;i<4;i++) st_cs_f32(dst + 32*i, a[i]);
        float dot=0,n=0;
        for(int i=0;i<4;i++) {
            float x=float(q[head*128+32*i+lane]); dot+=a[i]*x; n+=x*x;
        }
        float z=sum32(dot)*rsqrtf((sum32(n)+1.e-6f)*128.f);
        if(!lane) y[head*64+c]=z;
    }
}
// Tree-DFlash2 3-Householder GDP recurrence over S <= 16 DFS pre-order tree nodes.
// Keeps a[0..3] register-resident on DFS edges (parent[row] == row - 1) and reloads from
// src / k_snap[parent] only on branch backtracks.
extern "C" __global__ void nano_gdp_tree(
    const B *q, const B *k, const B *v, const B *beta, const B *decay,
    const B *alog, const B *bias, float *state, float *y,
    float *saved, float *k_snap, const int *p, const int *tree_meta
) {
    atlas_pdl_enter();
    int step = -p[0], slot = p[2], parity = p[5];
    size_t shift = size_t(slot) * (NANO_REC / 4);
    float *src = (parity ? saved : state) + shift;
    int h = blockIdx.x, lane = threadIdx.x % 32, c = blockIdx.y * 8 + threadIdx.x / 32;
    size_t col = size_t(h * 64 + c) * 128 + lane;
    const int *tree_parent = tree_meta;
    float a[4];
    for (int i = 0; i < 4; ++i) a[i] = src[col + 32 * i];
    for (int row = 0; row < step; ++row) {
        int par = tree_parent[row];
        if (row > 0 && par != row - 1) {
            const float *psrc = ((par == 0) ? src : (k_snap + size_t(par) * (NANO_REC / 4))) + col;
            for (int i = 0; i < 4; ++i) a[i] = psrc[32 * i];
        }
        int head = row * H + h;
        float dt = float(decay[head]) + float(bias[h]);
        float g = expf(-expf(float(alog[h])) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
        for (int i = 0; i < 4; ++i) a[i] *= g;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int r = head * 3 + j;
            float key[4], n = 0, dot = 0;
            for (int i = 0; i < 4; ++i) {
                key[i] = float(k[r * 128 + 32 * i + lane]); n += key[i] * key[i]; dot += a[i] * key[i];
            }
            float inv = rsqrtf(sum32(n) + 1.e-6f);
            float d = (float(v[r * 64 + c]) - sum32(dot) * inv) * sig(float(beta[r])) * inv;
            for (int i = 0; i < 4; ++i) a[i] = fmaf(d, key[i], a[i]);
        }
        float *dst = ((row == 0) ? src : (k_snap + size_t(row) * (NANO_REC / 4))) + col;
        if (row == 0) {
            for (int i = 0; i < 4; ++i) dst[32 * i] = a[i];
        } else {
            for (int i = 0; i < 4; ++i) st_cs_f32(dst + 32 * i, a[i]);
        }
        float dot = 0, n = 0;
        for (int i = 0; i < 4; ++i) {
            float x = float(q[head * 128 + 32 * i + lane]); dot += a[i] * x; n += x * x;
        }
        float z = sum32(dot) * rsqrtf((sum32(n) + 1.e-6f) * 128.f);
        if (!lane) y[head * 64 + c] = z;
    }
}
extern "C" __global__ void nano_gate(const float *y,const B *gate,const B *norm,B *out) {
    atlas_pdl_enter();
    int i=blockIdx.x*64+threadIdx.x;
    float g=float(gate[i]), z=float(B(y[i]))*g*sig(g);
    __shared__ float p[2];
    float n=sum32(z*z);
    if(!(threadIdx.x%32)) p[threadIdx.x/32]=n;
    __syncthreads();
    out[i]=B(z*rsqrtf((p[0]+p[1])/64.f+1.e-5f)*float(norm[i%1536]));
}
// Zero-SMEM, zero-barrier warp-per-head BF16 GDP gate + optional fused cuBLASLt MXFP8/NVFP4 quantize!
// Grid: (3 * ceil_128(m), 1, 1) when q_mode > 0 else (3 * m, 1, 1); Block: (256, 1, 1).
// q_mode: 0 = BF16 out, 1 = MXFP8 (q_out [m,1536], sf_out [m,48] Lt), 2 = 1-term NVFP4 (q_out [m,768], sf_out [m,96] Lt).
template <bool STRIDED>
__device__ __forceinline__ void nano_gate_bf16_quant_impl(
    const B* __restrict__ y,
    const B* __restrict__ gate,
    const B* __restrict__ norm,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int q_mode,
    int m,
    unsigned int gate_stride,
    float gate_scale
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int head_g = blockIdx.x * 8u + warp;
    const unsigned int t = head_g / 24u;
    const unsigned int h = head_g % 24u;
    if (t >= (unsigned int)m) {
        if (q_mode == 1) {
            if ((lane & 15u) == 0u) sf_out[mx_sf_offset(t, h * 2u + (lane >> 4), 48u)] = 0u;
        } else if (q_mode >= 2) {
            if ((lane & 7u) == 0u) sf_out[mx_sf_offset(t, h * 4u + (lane >> 3), 96u)] = 0u;
        }
        return;
    }
    const unsigned int c = h * 64u + lane * 2u;
    const size_t idx = (size_t)t * 1536u + c;
    const size_t g_idx = STRIDED ? ((size_t)t * gate_stride + c) : idx;

    const unsigned int y2_u = ld_cs_u32(reinterpret_cast<const unsigned int*>(y + idx));
    const unsigned int g2_u = ld_cs_u32(reinterpret_cast<const unsigned int*>(gate + g_idx));
    const __nv_bfloat162 y2 = *reinterpret_cast<const __nv_bfloat162*>(&y2_u);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&g2_u);
    const __nv_bfloat162 n2 = *reinterpret_cast<const __nv_bfloat162*>(norm + c);
    const float2 yf = __bfloat1622float2(y2);
    float2 gf = __bfloat1622float2(g2);
    if constexpr (STRIDED) {
        gf.x *= gate_scale;
        gf.y *= gate_scale;
    }
    const float2 nf = __bfloat1622float2(n2);
    const float z0 = yf.x * gf.x * sig(gf.x);
    const float z1 = yf.y * gf.y * sig(gf.y);
    const float nsq = sum32(z0 * z0 + z1 * z1);
    const float inv = rsqrtf(nsq * (1.f / 64.f) + 1.e-5f);
    const B b0 = B(z0 * inv * nf.x);
    const B b1 = B(z1 * inv * nf.y);
    const float v0 = float(b0);
    const float v1 = float(b1);

    if (q_mode == 0) {
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<B*>(q_out) + idx) =
            __halves2bfloat162(b0, b1);
    } else if (q_mode == 1) {
        float amax = fmaxf(mx_abs_clamped(v0), mx_abs_clamped(v1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        const int e = mx_e8m0_exponent(amax);
        const float inv_s = mx_inv_scale(e);
        const unsigned int p2 =
            (unsigned int)mx_e4m3(v0, inv_s) | ((unsigned int)mx_e4m3(v1, inv_s) << 8);
        const unsigned int p2_other = __shfl_xor_sync(0xffffffffu, p2, 1);
        if ((lane & 1u) == 0u) {
            st_cs_u32(reinterpret_cast<unsigned int*>(q_out + idx), p2 | (p2_other << 16));
        }
        if ((lane & 15u) == 0u) {
            sf_out[mx_sf_offset(t, h * 2u + (lane >> 4), 48u)] = (unsigned char)(e + 127);
        }
    } else {
        float qv0 = v0, qv1 = v1;
        if (q_mode == 3) {
            float a = (qv0 + qv1) * 0.25f;
            float b = (qv0 - qv1) * 0.25f;
            float oa = __shfl_xor_sync(0xffffffffu, a, 1);
            float ob = __shfl_xor_sync(0xffffffffu, b, 1);
            const bool h1 = (lane & 1u) != 0u;
            a = h1 ? (oa - a) : (a + oa);
            b = h1 ? (ob - b) : (b + ob);
            oa = __shfl_xor_sync(0xffffffffu, a, 2);
            ob = __shfl_xor_sync(0xffffffffu, b, 2);
            const bool h2 = (lane & 2u) != 0u;
            a = h2 ? (oa - a) : (a + oa);
            b = h2 ? (ob - b) : (b + ob);
            oa = __shfl_xor_sync(0xffffffffu, a, 4);
            ob = __shfl_xor_sync(0xffffffffu, b, 4);
            const bool h4 = (lane & 4u) != 0u;
            qv0 = h4 ? (oa - a) : (a + oa);
            qv1 = h4 ? (ob - b) : (b + ob);
        }
        float amax = fmaxf(fabsf(qv0), fabsf(qv1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        unsigned char p2 = 0u;
        unsigned char sb = 0u;
        if (amax > 0.f) {
            const float raw = fminf(amax * (8.0f / 6.0f), 448.0f);
            sb = (unsigned char)__nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
            const float dec = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb));
            if (sb != 0u) {
                const float inv0 = 8.0f / dec;
                p2 = __nv_cvt_float2_to_fp4x2(
                    make_float2(qv0 * inv0, qv1 * inv0), __NV_E2M1, cudaRoundNearest);
            }
        }
        q_out[(size_t)t * 768u + (c >> 1)] = p2;
        if ((lane & 7u) == 0u) {
            sf_out[mx_sf_offset(t, h * 4u + (lane >> 3), 96u)] = sb;
        }
    }
}
extern "C" __global__ void nano_gate_bf16_quant(
    const B* __restrict__ y,
    const B* __restrict__ gate,
    const B* __restrict__ norm,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int q_mode,
    int m
) {
    nano_gate_bf16_quant_impl<false>(y, gate, norm, q_out, sf_out, q_mode, m, 1536u, 1.f);
}
extern "C" __global__ void nano_gate_bf16_quant_strided(
    const B* __restrict__ y,
    const B* __restrict__ gate,
    const B* __restrict__ norm,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ sf_out,
    int q_mode,
    int m,
    unsigned int gate_stride,
    float gate_scale
) {
    nano_gate_bf16_quant_impl<true>(y, gate, norm, q_out, sf_out, q_mode, m, gate_stride, gate_scale);
}
// Bias changes the selection, never the mixture. Sort descending with stable id ties.
extern "C" __global__ void nano_route(const float *logits,const float *bias,int *ids,float *mix) {
    atlas_pdl_enter();
    // Each warp elects a local winner. Only the winning warp needs to
    // remove a candidate. Ordered float keys preserve all score bits.
    __shared__ float p[512];
    __shared__ unsigned best[16], chosen[10];
    unsigned i=threadIdx.x,t=blockIdx.x,lane=i%32,warp=i/32;
    p[i]=sig(logits[t*512+i]);
    float value=p[i]+bias[i];
    unsigned bits=__float_as_uint(value==0.f?0.f:value);
    unsigned key=(bits>>31)?~bits:bits^0x80000000u;
    #pragma unroll
    for(int j=0;j<10;j++){
        unsigned local=__reduce_max_sync(0xffffffff,key);
        unsigned winner=__ffs(__ballot_sync(0xffffffff,local==key))-1;
        if(!lane) best[warp]=local;
        __syncthreads();
        unsigned v=lane<16?best[lane]:0;
        unsigned top=__reduce_max_sync(0xffffffff,v);
        unsigned w=__ffs(__ballot_sync(0xffffffff,v==top))-1;
        __syncthreads();
        if(w==warp && lane==winner){ chosen[j]=i; key=0; }
    }
    __syncthreads();
    if(i<10) {
        float total=0; for(int j=0;j<10;j++) total+=p[chosen[j]];
        ids[t*10+i]=chosen[i]; mix[t*10+i]=3.16f*p[chosen[i]]/total;
    }
}
extern "C" __global__ void nano_route_bf16(const B *logits,const float *bias,int *ids,float *mix) {
    __shared__ float p[512];
    __shared__ unsigned best[16], chosen[10];
    unsigned i=threadIdx.x,t=blockIdx.x,lane=i%32,warp=i/32;
    p[i]=sig(float(logits[(size_t)t*512u+i]));
    float value=p[i]+bias[i];
    unsigned bits=__float_as_uint(value==0.f?0.f:value);
    unsigned key=(bits>>31)?~bits:bits^0x80000000u;
    #pragma unroll
    for(int j=0;j<10;j++){
        unsigned local=__reduce_max_sync(0xffffffff,key);
        unsigned winner=__ffs(__ballot_sync(0xffffffff,local==key))-1;
        if(!lane) best[warp]=local;
        __syncthreads();
        unsigned v=lane<16?best[lane]:0;
        unsigned top=__reduce_max_sync(0xffffffff,v);
        unsigned w=__ffs(__ballot_sync(0xffffffff,v==top))-1;
        __syncthreads();
        if(w==warp && lane==winner){ chosen[j]=i; key=0; }
    }
    __syncthreads();
    if(i<10) {
        float total=0; for(int j=0;j<10;j++) total+=p[chosen[j]];
        ids[(size_t)t*10u+i]=chosen[i]; mix[(size_t)t*10u+i]=3.16f*p[chosen[i]]/total;
    }
}
// Split-K=2 companion router selection: sums the two partial router buffers [0..m) and [m..2m).
extern "C" __global__ void nano_route_sk2(
    const float *logits, const float *bias, int *ids, float *mix, unsigned int m
) {
    atlas_pdl_enter();
    __shared__ float p[512];
    __shared__ unsigned best[16], chosen[10];
    unsigned i = threadIdx.x, t = blockIdx.x, lane = i % 32, warp = i / 32;
    p[i] = sig(logits[t * 512 + i] + logits[(m + t) * 512 + i]);
    float value = p[i] + bias[i];
    unsigned bits = __float_as_uint(value == 0.f ? 0.f : value);
    unsigned key = (bits >> 31) ? ~bits : bits ^ 0x80000000u;
    #pragma unroll
    for (int j = 0; j < 10; j++) {
        unsigned local = __reduce_max_sync(0xffffffff, key);
        unsigned winner = __ffs(__ballot_sync(0xffffffff, local == key)) - 1;
        if (!lane) best[warp] = local;
        __syncthreads();
        unsigned v = lane < 16 ? best[lane] : 0;
        unsigned top = __reduce_max_sync(0xffffffff, v);
        unsigned w = __ffs(__ballot_sync(0xffffffff, v == top)) - 1;
        __syncthreads();
        if (w == warp && lane == winner) { chosen[j] = i; key = 0; }
    }
    __syncthreads();
    if (i < 10) {
        float total = 0;
        for (int j = 0; j < 10; j++) total += p[chosen[j]];
        ids[t * 10 + i] = chosen[i];
        mix[t * 10 + i] = 3.16f * p[chosen[i]] / total;
    }
}
// Direct U8 E2M1 + E8M0. One lane loads a full 32-value MX block.
// Inkling's vector decode avoids expanding any expert matrix in HBM.
extern "C" __global__ void nano_expert(const B *x,const unsigned char *w,const unsigned char *s,
                                     const int *ids,B *out,int down) {
    int n=down?768:4096, k=down?4096:768;
    int r=blockIdx.x*8+threadIdx.x/32, slot=blockIdx.y;
    int row=ids[slot]*n+r;
    x+=(down?slot:slot/10)*k;
    float v=0;
    for(int b=threadIdx.x%32;b<k/32;b+=32) {
        size_t offset=(size_t)row*(k/32)+b;
        uint4 packed=ink_ld_stream(w+16*offset);
        const uint4 *a=reinterpret_cast<const uint4*>(x+b*32);
        float lo=ink_fp4x8(packed.x,a[0])+ink_fp4x8(packed.y,a[1]);
        float hi=ink_fp4x8(packed.z,a[2])+ink_fp4x8(packed.w,a[3]);
        v+=(lo+hi)*__uint_as_float(unsigned(s[offset])<<23);
    }
    v=sum32(v);
    if(!(threadIdx.x%32)) out[slot*n+r]=down?B(v):B(act(float(B(v))));
}
// Vectorized 96-thread (3 warps x uint4 = 768 BF16s) expert combine + RMSNorm.
extern "C" __global__ void nano_combine(const B *values,const float *mix,const B *norm,B *out) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    __shared__ float s_mix[10];
    if (tid < 10u) s_mix[tid] = mix[10u * t + tid];
    __syncthreads();
    float a[8] = {};
    const uint4 *vbase = reinterpret_cast<const uint4*>(values + (size_t)(10u * t) * 768u) + tid;
    #pragma unroll
    for (int s = 0; s < 10; s++) {
        const float w = s_mix[s];
        const uint4 raw = vbase[(size_t)s * 96u];
        const B *vb = reinterpret_cast<const B*>(&raw);
        #pragma unroll
        for (int k = 0; k < 8; k++) a[k] = fmaf(w, float(vb[k]), a[k]);
    }
    float n = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        a[k] = float(B(a[k]));
        n = fmaf(a[k], a[k], n);
    }
    const float inv = rsqrtf(sum96(n) / 768.f + 1.e-5f);
    const uint4 nw = reinterpret_cast<const uint4*>(norm)[tid];
    const B *nb = reinterpret_cast<const B*>(&nw);
    uint4 oo;
    B *ob = reinterpret_cast<B*>(&oo);
    #pragma unroll
    for (int k = 0; k < 8; k++) ob[k] = B(a[k] * inv * float(nb[k]));
    reinterpret_cast<uint4*>(out + (size_t)t * 768u)[tid] = oo;
}
// Fused expert combine + RMSNorm + bit-exact cuBLASLt MXFP8 quantization (eliminates t(11) round-trip!).
// Grid: (ceil_128(m), 1, 1), Block: (96, 1, 1).
extern "C" __global__ void nano_combine_mxfp8(
    const B *values, const float *mix, const B *norm,
    unsigned char *q_out, unsigned char *sf_out, int m
) {
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    if (t >= (unsigned int)m) {
        if ((lane & 15u) == 0u) {
            *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, tid >> 2, 24u)]) = 0u;
        }
        return;
    }
    __shared__ float s_mix[10];
    if (tid < 10u) s_mix[tid] = mix[10u * t + tid];
    __syncthreads();
    float a[8] = {};
    const uint4 *vbase = reinterpret_cast<const uint4*>(values + (size_t)(10u * t) * 768u) + tid;
    #pragma unroll
    for (int s = 0; s < 10; s++) {
        const float w = s_mix[s];
        const uint4 raw = vbase[(size_t)s * 96u];
        const B *vb = reinterpret_cast<const B*>(&raw);
        #pragma unroll
        for (int k = 0; k < 8; k++) a[k] = fmaf(w, float(vb[k]), a[k]);
    }
    float n = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        a[k] = float(B(a[k]));
        n = fmaf(a[k], a[k], n);
    }
    const float inv = rsqrtf(sum96(n) / 768.f + 1.e-5f);
    const uint4 nw = reinterpret_cast<const uint4*>(norm)[tid];
    const B *nb = reinterpret_cast<const B*>(&nw);
    float fv[8];
    float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const float val = float(B(a[k] * inv * float(nb[k])));
        fv[k] = val;
        amax = fmaxf(amax, mx_abs_clamped(val));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int e = mx_e8m0_exponent(amax);
    const float inv_s = mx_inv_scale(e);
    const unsigned int p_lo =
        (unsigned int)mx_e4m3(fv[0], inv_s)
        | ((unsigned int)mx_e4m3(fv[1], inv_s) << 8)
        | ((unsigned int)mx_e4m3(fv[2], inv_s) << 16)
        | ((unsigned int)mx_e4m3(fv[3], inv_s) << 24);
    const unsigned int p_hi =
        (unsigned int)mx_e4m3(fv[4], inv_s)
        | ((unsigned int)mx_e4m3(fv[5], inv_s) << 8)
        | ((unsigned int)mx_e4m3(fv[6], inv_s) << 16)
        | ((unsigned int)mx_e4m3(fv[7], inv_s) << 24);
    reinterpret_cast<uint2*>(q_out + (size_t)t * 768u)[tid] = make_uint2(p_lo, p_hi);
    const unsigned int sb = (unsigned int)(e + 127);
    const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb, 4);
    const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb, 8);
    const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb, 12);
    if ((lane & 15u) == 0u) {
        const unsigned int pack4 = sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
        *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, tid >> 2, 24u)]) = pack4;
    }
}
// RMSNorm + bit-exact cuBLASLt MXFP8 quantization of pre-combined [m, 768] BF16 (from down_col_bn256_red).
// Grid: (ceil_128(m), 1, 1), Block: (96, 1, 1).
extern "C" __global__ void nano_rmsnorm_mxfp8_bf16(
    const B *x_in, const B *norm, unsigned char *q_out, unsigned char *sf_out, int m
) {
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    if (t >= (unsigned int)m) {
        if ((lane & 15u) == 0u) {
            *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, tid >> 2, 24u)]) = 0u;
        }
        return;
    }
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(x_in + (size_t)t * 768u) + tid);
    const B *xb = reinterpret_cast<const B*>(&raw);
    float a[8];
    float n = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        a[k] = float(xb[k]);
        n = fmaf(a[k], a[k], n);
    }
    const float inv = rsqrtf(sum96(n) / 768.f + 1.e-5f);
    const uint4 nw = reinterpret_cast<const uint4*>(norm)[tid];
    const B *nb = reinterpret_cast<const B*>(&nw);
    float fv[8], amax = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const float val = float(B(a[k] * inv * float(nb[k])));
        fv[k] = val;
        amax = fmaxf(amax, mx_abs_clamped(val));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int e = mx_e8m0_exponent(amax);
    const float inv_s = mx_inv_scale(e);
    const unsigned int p_lo =
        (unsigned int)mx_e4m3(fv[0], inv_s)
        | ((unsigned int)mx_e4m3(fv[1], inv_s) << 8)
        | ((unsigned int)mx_e4m3(fv[2], inv_s) << 16)
        | ((unsigned int)mx_e4m3(fv[3], inv_s) << 24);
    const unsigned int p_hi =
        (unsigned int)mx_e4m3(fv[4], inv_s)
        | ((unsigned int)mx_e4m3(fv[5], inv_s) << 8)
        | ((unsigned int)mx_e4m3(fv[6], inv_s) << 16)
        | ((unsigned int)mx_e4m3(fv[7], inv_s) << 24);
    reinterpret_cast<uint2*>(q_out + (size_t)t * 768u)[tid] = make_uint2(p_lo, p_hi);
    const unsigned int sb = (unsigned int)(e + 127);
    const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb, 4);
    const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb, 8);
    const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb, 12);
    if ((lane & 15u) == 0u) {
        const unsigned int pack4 = sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
        *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, tid >> 2, 24u)]) = pack4;
    }
}
// Learned LayerNorm for the DSA indexer. In-place supported.
// Single-pass register-cached path for dim==128 (k_norm) and dim==3072 (q_input_norm).
extern "C" __global__ void nano_ln(const B *x,const B *w,const B *b,B *out,int dim) {
    atlas_pdl_enter();
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    if (dim == 128) {
        const float v0 = (tid < 128u) ? float(x[(size_t)t * 128u + tid]) : 0.f;
        const float mean = sum256(v0) * (1.f / 128.f);
        const float d = (tid < 128u) ? (v0 - mean) : 0.f;
        const float inv = rsqrtf(sum256(d * d) * (1.f / 128.f) + 1.e-6f);
        if (tid < 128u) out[(size_t)t * 128u + tid] = B(d * inv * float(w[tid]) + float(b[tid]));
        return;
    }
    if (dim == 3072) {
        float xv[12], s = 0.f;
        #pragma unroll
        for (int z = 0; z < 12; z++) {
            const float a = float(x[(size_t)t * 3072u + z * 256u + tid]);
            xv[z] = a; s += a;
        }
        const float mean = sum256(s) * (1.f / 3072.f);
        float v = 0.f;
        #pragma unroll
        for (int z = 0; z < 12; z++) { const float d = xv[z] - mean; xv[z] = d; v = fmaf(d, d, v); }
        const float inv = rsqrtf(sum256(v) * (1.f / 3072.f) + 1.e-6f);
        #pragma unroll
        for (int z = 0; z < 12; z++) {
            const unsigned int i = z * 256u + tid;
            out[(size_t)t * 3072u + i] = B(xv[z] * inv * float(w[i]) + float(b[i]));
        }
        return;
    }
    float s=0, v=0;
    for(int i=tid;i<dim;i+=256) s+=float(x[(size_t)t*dim+i]);
    float mean=sum256(s)/dim;
    for(int i=tid;i<dim;i+=256) {float a=float(x[(size_t)t*dim+i])-mean;v+=a*a;}
    float inv=rsqrtf(sum256(v)/dim+1.e-6f);
    for(int i=tid;i<dim;i+=256)
        out[(size_t)t*dim+i]=B((float(x[(size_t)t*dim+i])-mean)*inv*float(w[i])+float(b[i]));
}
// Fused 1-pass dim=3072 LayerNorm + bit-exact cuBLASLt MXFP8 quantization (Block: 192, Grid: ceil_128(m)).
extern "C" __global__ void nano_ln_mxfp8(
    const B *x, const B *w, const B *b,
    unsigned char *q_out, unsigned char *sf_out, int m
) {
    const unsigned int t = blockIdx.x, tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    if (t >= (unsigned int)m) {
        if ((lane & 15u) == 0u) {
            #pragma unroll
            for (int z = 0; z < 2; z++) {
                const unsigned int g = (warp * 64u + (unsigned int)z * 32u + lane) >> 2;
                *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, g, 96u)]) = 0u;
            }
        }
        return;
    }
    const uint4 *xv = reinterpret_cast<const uint4*>(x + (size_t)t * D);
    float fv[16], s = 0.f;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 raw = ld_cs_u4(&xv[vi]);
        const B *xb = reinterpret_cast<const B*>(&raw);
        #pragma unroll
        for (int k = 0; k < 8; k++) { const float a = float(xb[k]); fv[8 * z + k] = a; s += a; }
    }
    const float mean = sum192(s) * (1.f / D);
    float v = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; k++) { const float d = fv[k] - mean; fv[k] = d; v = fmaf(d, d, v); }
    const float inv = rsqrtf(sum192(v) * (1.f / D) + 1.e-6f);
    const uint4 *wv = reinterpret_cast<const uint4*>(w);
    const uint4 *bv = reinterpret_cast<const uint4*>(b);
    uint2 *qv = reinterpret_cast<uint2*>(q_out + (size_t)t * D);
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const unsigned int vi = warp * 64u + (unsigned int)z * 32u + lane;
        const uint4 ww = wv[vi], bb = bv[vi];
        const B *wb = reinterpret_cast<const B*>(&ww);
        const B *bbp = reinterpret_cast<const B*>(&bb);
        float ov[8], amax = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float val = float(B(fv[8 * z + k] * inv * float(wb[k]) + float(bbp[k])));
            ov[k] = val;
            amax = fmaxf(amax, mx_abs_clamped(val));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const int e = mx_e8m0_exponent(amax);
        const float inv_s = mx_inv_scale(e);
        const unsigned int p_lo =
            (unsigned int)mx_e4m3(ov[0], inv_s)
            | ((unsigned int)mx_e4m3(ov[1], inv_s) << 8)
            | ((unsigned int)mx_e4m3(ov[2], inv_s) << 16)
            | ((unsigned int)mx_e4m3(ov[3], inv_s) << 24);
        const unsigned int p_hi =
            (unsigned int)mx_e4m3(ov[4], inv_s)
            | ((unsigned int)mx_e4m3(ov[5], inv_s) << 8)
            | ((unsigned int)mx_e4m3(ov[6], inv_s) << 16)
            | ((unsigned int)mx_e4m3(ov[7], inv_s) << 24);
        st_cs_u2(&qv[vi], make_uint2(p_lo, p_hi));
        const unsigned int sb = (unsigned int)(e + 127);
        const unsigned int sb1 = __shfl_xor_sync(0xffffffffu, sb, 4);
        const unsigned int sb2 = __shfl_xor_sync(0xffffffffu, sb, 8);
        const unsigned int sb3 = __shfl_xor_sync(0xffffffffu, sb, 12);
        if ((lane & 15u) == 0u) {
            const unsigned int pack4 = sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
            *reinterpret_cast<unsigned int*>(&sf_out[mx_sf_offset(t, vi >> 2, 96u)]) = pack4;
        }
    }
}
extern "C" __global__ void nano_cache(const B *k,const B *v,const B *ik,B *cache,const int *pos) {
    int r=blockIdx.x,i=threadIdx.x;
    B *row=cache+nano_bank(pos,r)+nano_pos(pos,r)*640;
    row[i]=k[r*256+i]; row[256+i]=v[r*256+i];
    if(i<128) row[512+i]=ik[r*128+i];
}
// A warp per cached token. Skip scoring entirely in the all-visible regime.
extern "C" __global__ void nano_scores(const B *q,const B *g,const B *cache,float *scores,
                                      const int *pos,int cap) {
    int r=blockIdx.y,n=nano_pos(pos,r)+1;
    cache+=nano_bank(pos,r);
    if(n<=2048) return;
    int lane=threadIdx.x%32;
    for(int j=blockIdx.x*8+threadIdx.x/32;j<n;j+=gridDim.x*8) {
        float total=0, key[4];
        for(int z=0;z<4;z++) key[z]=float(cache[j*640+512+lane+32*z]);
        #pragma unroll
        for(int h=0;h<4;h++){
            float s=0;
            for(int z=0;z<4;z++){
                int i=lane+32*z;
                s+=float(q[(4*r+h)*128+i])*key[z];
            }
            total+=fmaxf(sum32(s),0.f)*float(g[4*r+h]);
        }
        if(lane==0) scores[(size_t)r*cap+j]=total;
    }
}
extern "C" __global__ void nano_select(const float *scores,int *ids,const int *pos,int cap) {
    atlas_pdl_enter();
    int t=blockIdx.x,n=nano_pos(pos,t)+1;
    if(n>2048) qsa_radix_select(scores+(size_t)t*cap,ids+(size_t)t*2048,n,2048,1,n,n);
}
// One CTA per 128-token partition, head and row. Store stable softmax partials.
extern "C" __global__ void nano_mqa(const B *q,const B *cache,const int *ids,const int *pos,float *p) {
    int r=blockIdx.z,h=blockIdx.y,part=blockIdx.x,visible=nano_pos(pos,r)+1;
    cache+=nano_bank(pos,r);
    int count=min(min(visible,2048)-128*part,128);
    if(count<=0) return;
    int i=threadIdx.x, lane=i%32;
    __shared__ float scores[128];
    __shared__ int offsets[128];
    if(i<count) {
        int a=128*part+i;
        offsets[i]=(visible>2048?ids[r*2048+a]:a)*640;
    }
    __syncthreads();
    float query[8];
    for(int z=0;z<8;z++) query[z]=float(q[(r*16+h)*256+lane+32*z]);
    for(int j=i/32;j<count;j+=8) {
        float dot=0;
        for(int z=0;z<8;z++) dot+=float(cache[offsets[j]+lane+32*z])*query[z];
        dot=sum32(dot);
        if(lane==0) scores[j]=dot*.0625f;
    }
    __syncthreads();
    float m=-INFINITY;
    for(int j=lane;j<count;j+=32) m=fmaxf(m,scores[j]);
    for(int z=16;z;z>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,z));
    __syncthreads();
    float val=i<count?expf(scores[i]-m):0.f;
    if(i<count) scores[i]=val;
    float den=sum256(val),v=0;
    for(int j=0;j<count;j++) v=fmaf(scores[j],float(cache[offsets[j]+256+i]),v);
    p+=((r*16+h)*16+part)*258;
    p[i]=v;
    if(!i){p[256]=m;p[257]=den;}
}
extern "C" __global__ void nano_merge(const float *p,const int *pos,B *out) {
    atlas_pdl_enter();
    int b=blockIdx.x,n=(min(nano_pos(pos,b/16)+1,2048)+127)/128;
    p+=b*16*258;
    float m=-INFINITY,v=0,d=0;
    for(int j=0;j<n;j++) m=fmaxf(m,p[j*258+256]);
    for(int j=0;j<n;j++) {
        float w=expf(p[j*258+256]-m);
        v+=w*p[j*258+threadIdx.x];d+=w*p[j*258+257];
    }
    out[b*256+threadIdx.x]=B(v/d);
}
// Tree-DFlash2 sparse attention helpers: stage S <= 16 tree KV rows into L2-hot scratch tree_kv
// [16, 640] BF16 without touching main KV cache, attend over prefix [0..base_pos-1] + tree ancestors.
extern "C" __global__ void nano_cache_tree(const B *k, const B *v, const B *ik, B *tree_kv) {
    int r = blockIdx.x, i = threadIdx.x;
    B *row = tree_kv + r * 640;
    row[i] = k[r * 256 + i];
    row[256 + i] = v[r * 256 + i];
    if (i < 128) row[512 + i] = ik[r * 128 + i];
}
extern "C" __global__ void nano_scores_tree(
    const B *q, const B *g, const B *cache, const B *tree_kv, float *scores,
    const int *pos, const int *tree_meta, int cap
) {
    int r = blockIdx.y;
    int base_pos = pos[3];
    int d = tree_meta[16 + r];
    int n = base_pos + d + 1;
    cache += nano_bank(pos, 0);
    if (n <= 2048) return;
    const int *anc = tree_meta + 32 + r * 16;
    int lane = threadIdx.x % 32;
    for (int j = blockIdx.x * 8 + threadIdx.x / 32; j < n; j += gridDim.x * 8) {
        const B *krow = (j < base_pos) ? (cache + (size_t)j * 640) : (tree_kv + (size_t)anc[j - base_pos] * 640);
        float total = 0, key[4];
        for (int z = 0; z < 4; ++z) key[z] = float(krow[512 + lane + 32 * z]);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float s = 0;
            for (int z = 0; z < 4; ++z) {
                int i = lane + 32 * z;
                s += float(q[(4 * r + h) * 128 + i]) * key[z];
            }
            total += fmaxf(sum32(s), 0.f) * float(g[4 * r + h]);
        }
        if (lane == 0) scores[(size_t)r * cap + j] = total;
    }
}
extern "C" __global__ void nano_select_tree(
    const float *scores, int *ids, const int *pos, const int *tree_meta, int cap
) {
    atlas_pdl_enter();
    int t = blockIdx.x;
    int n = pos[3] + tree_meta[16 + t] + 1;
    if (n > 2048) qsa_radix_select(scores + (size_t)t * cap, ids + (size_t)t * 2048, n, 2048, 1, n, n);
}
extern "C" __global__ void nano_mqa_tree(
    const B *q, const B *cache, const B *tree_kv, const int *ids, const int *pos,
    const int *tree_meta, float *p
) {
    int r = blockIdx.z, h = blockIdx.y, part = blockIdx.x;
    int base_pos = pos[3];
    int d = tree_meta[16 + r];
    int visible = base_pos + d + 1;
    cache += nano_bank(pos, 0);
    int count = min(min(visible, 2048) - 128 * part, 128);
    if (count <= 0) return;
    const int *anc = tree_meta + 32 + r * 16;
    int i = threadIdx.x, lane = i % 32;
    __shared__ float scores[128];
    __shared__ int tok_idx[128]; // >= 0: main cache idx; < 0: -(tree_row + 1)
    if (i < count) {
        int a = 128 * part + i;
        int idx = (visible > 2048) ? ids[r * 2048 + a] : a;
        tok_idx[i] = (idx < base_pos) ? idx : -(anc[idx - base_pos] + 1);
    }
    __syncthreads();
    float query[8];
    for (int z = 0; z < 8; ++z) query[z] = float(q[(r * 16 + h) * 256 + lane + 32 * z]);
    for (int j = i / 32; j < count; j += 8) {
        int ti = tok_idx[j];
        const B *krow = (ti >= 0) ? (cache + (size_t)ti * 640) : (tree_kv + (size_t)(-ti - 1) * 640);
        float dot = 0;
        for (int z = 0; z < 8; ++z) dot += float(krow[lane + 32 * z]) * query[z];
        dot = sum32(dot);
        if (lane == 0) scores[j] = dot * .0625f;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = lane; j < count; j += 32) m = fmaxf(m, scores[j]);
    for (int z = 16; z; z >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, z));
    __syncthreads();
    float val = i < count ? expf(scores[i] - m) : 0.f;
    if (i < count) scores[i] = val;
    float den = sum256(val), v = 0;
    for (int j = 0; j < count; ++j) {
        int ti = tok_idx[j];
        const B *vrow = (ti >= 0) ? (cache + (size_t)ti * 640) : (tree_kv + (size_t)(-ti - 1) * 640);
        v = fmaf(scores[j], float(vrow[256 + i]), v);
    }
    p += ((r * 16 + h) * 16 + part) * 258;
    p[i] = v;
    if (!i) { p[256] = m; p[257] = den; }
}
extern "C" __global__ void nano_merge_tree(
    const float *p, const int *pos, const int *tree_meta, B *out
) {
    atlas_pdl_enter();
    int b = blockIdx.x, r = b / 16;
    int visible = pos[3] + tree_meta[16 + r] + 1;
    int n = (min(visible, 2048) + 127) / 128;
    p += b * 16 * 258;
    float m = -INFINITY, v = 0, d = 0;
    for (int j = 0; j < n; ++j) m = fmaxf(m, p[j * 258 + 256]);
    for (int j = 0; j < n; ++j) {
        float w = expf(p[j * 258 + 256] - m);
        v += w * p[j * 258 + threadIdx.x]; d += w * p[j * 258 + 257];
    }
    out[b * 256 + threadIdx.x] = B(v / d);
}
// Preserve fp32 for the full vocabulary. Screened mode reads only refined ids.
extern "C" __global__ void nano_best(const float *logits,const float *screen,
    const unsigned *counts,const unsigned *candidates,int *token) {
    __shared__ float best[32]; __shared__ int ids[32];
    int t=threadIdx.x,id=0;
    float v=-INFINITY;
    int a=screen?min(512u,counts[0]):0, n=screen?a+min(1536u,counts[1]):262144;
    for(int i=t;i<n;i+=1024){
        int j=screen?candidates[i<a?i:512+i-a]:i;
        float z=screen?screen[i]:logits[j];
        if(z>v||(z==v&&j<id)){id=j;v=z;}
    }
    for(int pass=0;pass<2;pass++) {
        for(int k=16;k;k>>=1){
            float z=__shfl_xor_sync(0xffffffff,v,k);
            int j=__shfl_xor_sync(0xffffffff,id,k);
            if(z>v||(z==v&&j<id)){id=j;v=z;}
        }
        if(!pass) {
            if(t%32==0){best[t/32]=v; ids[t/32]=id;}
            __syncthreads();
            if(t>=32) return;
            v=best[t];id=ids[t];
        }
    }
    if(!t) *token=isfinite(v)?id:-1;
}
// Batched argmax across `gridDim.x` rows in a single launch.
// When `reverse` is nonzero, row i writes to token[gridDim.x - 1 - i] (verify_pair).
extern "C" __global__ void nano_best_batch(const float *logits,const float *screen,
    const unsigned *counts,const unsigned *candidates,int *token,int reverse) {
    atlas_pdl_enter();
    __shared__ float best[32]; __shared__ int ids[32];
    int row=blockIdx.x, t=threadIdx.x, id=0;
    float v=-INFINITY;
    const float *row_logits=logits+(size_t)row*262144;
    const float *row_screen=screen?screen+(size_t)row*2048:nullptr;
    const unsigned *row_cnt=counts+(size_t)row*2;
    const unsigned *row_cand=candidates+(size_t)row*2048;
    const bool use_scr=row_screen!=nullptr && row_cnt[1]!=0xFFFFFFFFu;
    int a=use_scr?min(512u,row_cnt[0]):0, n=use_scr?a+min(1536u,row_cnt[1]):262144;
    for(int i=t;i<n;i+=1024){
        int j=use_scr?row_cand[i<a?i:512+i-a]:i;
        float z=use_scr?row_screen[i]:row_logits[j];
        if(z>v||(z==v&&j<id)){id=j;v=z;}
    }
    for(int pass=0;pass<2;pass++) {
        for(int k=16;k;k>>=1){
            float z=__shfl_xor_sync(0xffffffff,v,k);
            int j=__shfl_xor_sync(0xffffffff,id,k);
            if(z>v||(z==v&&j<id)){id=j;v=z;}
        }
        if(!pass) {
            if(t%32==0){best[t/32]=v; ids[t/32]=id;}
            __syncthreads();
            if(t>=32) return;
            v=best[t];id=ids[t];
        }
    }
    if(!t) token[reverse?(gridDim.x-1-row):row]=isfinite(v)?id:-1;
}
// Fast 64-thread argmax over <=64 draft-refined candidates (32 primary + 32 secondary).
extern "C" __global__ void nano_best_draft(const float *screen,
    const unsigned *counts,const unsigned *candidates,int *token) {
    __shared__ float best[2]; __shared__ int ids[2];
    int row=blockIdx.x, t=threadIdx.x, id=0;
    float v=-INFINITY;
    const float *row_screen=screen+(size_t)row*2048;
    const unsigned *row_cnt=counts+(size_t)row*2;
    const unsigned *row_cand=candidates+(size_t)row*2048;
    int a=min(32u,row_cnt[0]), n=a+min(32u,row_cnt[1]);
    if(t<n) {
        id=row_cand[t<a?t:512+t-a];
        v=row_screen[t];
    }
    for(int k=16;k;k>>=1){
        float z=__shfl_xor_sync(0xffffffff,v,k);
        int j=__shfl_xor_sync(0xffffffff,id,k);
        if(z>v||(z==v&&j<id)){id=j;v=z;}
    }
    if((t&31)==0){best[t>>5]=v; ids[t>>5]=id;}
    __syncthreads();
    if(t==0){
        if(best[1]>best[0]||(best[1]==best[0]&&ids[1]<ids[0])){best[0]=best[1]; ids[0]=ids[1];}
        token[row]=isfinite(best[0])?ids[0]:-1;
    }
}
// Extract top-4 distinct (token_id, softmax_prob) pairs from exact draft-refined FP32 scores.
// Also writes rank-0 token into token[row] identically to nano_best_batch.
// Grid: (rows, 1, 1), Block: (256, 1, 1). Handles both top-64 and general <=2048 refined lists.
extern "C" __global__ void nano_best_draft_topk(
    const float *screen, const unsigned *counts, const unsigned *candidates,
    int *token, int *top_ids, float *top_probs
) {
    __shared__ float s_val[8];
    __shared__ int s_id[8];
    __shared__ float s_gmax;
    __shared__ float s_inv_sum;
    __shared__ int s_picked_id[4];
    __shared__ float s_picked_v[4];

    int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float *row_screen = screen + (size_t)row * 2048;
    const unsigned *row_cnt = counts + (size_t)row * 2;
    const unsigned *row_cand = candidates + (size_t)row * 2048;
    int a = (row_cnt[1] == 0xFFFFFFFFu) ? 0 : (int)min(512u, row_cnt[0]);
    int b = (row_cnt[1] == 0xFFFFFFFFu) ? 0 : (int)min(1536u, row_cnt[1]);
    int n = a + b;

    // Pass 1: maximum finite refined logit.
    float lmax = -INFINITY;
    for (int i = tid; i < n; i += 256) {
        float z = row_screen[i];
        if (isfinite(z) && z > lmax) lmax = z;
    }
    for (int k = 16; k > 0; k >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, k));
    if (lane == 0) s_val[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_val[lane] : -INFINITY;
        for (int k = 4; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
        if (lane == 0) s_gmax = m;
    }
    __syncthreads();
    float gmax = s_gmax;

    // Pass 2: sum of exp(z - gmax) across all refined candidates.
    float lsum = 0.0f;
    if (isfinite(gmax)) {
        for (int i = tid; i < n; i += 256) {
            float z = row_screen[i];
            if (isfinite(z)) lsum += expf(z - gmax);
        }
    }
    lsum = sum256(lsum);
    if (tid == 0) s_inv_sum = (lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
    __syncthreads();

    // Pass 3: extract top-4 distinct candidates.
    for (int r = 0; r < 4; ++r) {
        float bv = -INFINITY;
        int bi = 0;
        for (int i = tid; i < n; i += 256) {
            int id = (int)row_cand[i < a ? i : (512 + i - a)];
            bool dup = false;
            for (int p = 0; p < r; ++p) {
                if (id == s_picked_id[p]) dup = true;
            }
            if (dup) continue;
            float z = row_screen[i];
            if (isfinite(z) && (z > bv || (z == bv && id < bi))) {
                bv = z;
                bi = id;
            }
        }
        for (int k = 16; k > 0; k >>= 1) {
            float oz = __shfl_xor_sync(0xffffffffu, bv, k);
            int oi = __shfl_xor_sync(0xffffffffu, bi, k);
            if (oz > bv || (oz == bv && oi < bi)) { bv = oz; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_id[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float mv = lane < 8 ? s_val[lane] : -INFINITY;
            int mi = lane < 8 ? s_id[lane] : 0;
            for (int k = 4; k > 0; k >>= 1) {
                float oz = __shfl_xor_sync(0xffffffffu, mv, k);
                int oi = __shfl_xor_sync(0xffffffffu, mi, k);
                if (oz > mv || (oz == mv && oi < mi)) { mv = oz; mi = oi; }
            }
            if (lane == 0) {
                s_picked_id[r] = isfinite(mv) ? mi : -1;
                s_picked_v[r] = mv;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float inv_sum = s_inv_sum;
        for (int r = 0; r < 4; ++r) {
            int pid = s_picked_id[r];
            float pv = s_picked_v[r];
            int safe_id = (pid >= 0 && pid < 262144) ? pid : 0;
            float prob = (pid >= 0 && isfinite(pv) && isfinite(gmax)) ? (expf(pv - gmax) * inv_sum) : 0.0f;
            top_ids[row * 4 + r] = safe_id;
            top_probs[row * 4 + r] = prob;
        }
        token[row] = (s_picked_id[0] >= 0) ? s_picked_id[0] : -1;
    }
}
// Apply checkpoint E8M0 weight scales on upload for the W8A16 fast path.
extern "C" __global__ void nano_pack(const B *x,const float *s,unsigned char *w,unsigned char *e,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    float scale=s[i/32];
    if(!(i%32)) e[i/32]=__float_as_uint(scale)>>23;
    w[i]=__nv_cvt_float_to_fp8(float(x[i])/scale,__NV_SATFINITE,__NV_E4M3);
}
// MTP uses one ordinary residual stream. Prefix priming projects only K, V
// and the indexer key, never the experts or the vocabulary head.
extern "C" __global__ void nano_mtp_concat(const B *table,const int *ids,const B *hidden,
                                           const B *ew,const B *hw,B *out) {
    int r=blockIdx.x,h=blockIdx.y;
    const B *x=h?hidden+r*D:table+(size_t)ids[r]*D;
    float n=0;
    for(int i=threadIdx.x;i<D;i+=256) n+=float(x[i])*float(x[i]);
    float inv=rsqrtf(sum256(n)/D+1.e-5f);
    for(int i=threadIdx.x;i<D;i+=256) out[(r*2+h)*D+i]=B(float(x[i])*inv*float((h?hw:ew)[i]));
}
extern "C" __global__ void nano_mtp_norm(const B *x,const B *a,const B *b,const B *w,B *out,B *res) {
    int t=blockIdx.x; float n=0,values[12];
    for(int j=0;j<12;j++) {
        int i=t*D+threadIdx.x+j*256;
        float v=float(x[i]);
        if(a) v=float(B(v+float(B(float(a[i])+(b?float(b[i]):0.f)))));
        if(res) res[i]=B(v);
        values[j]=v; n+=v*v;
    }
    float inv=rsqrtf(sum256(n)/D+1.e-5f);
    for(int j=0;j<12;j++){
        int i=threadIdx.x+j*256;
        out[t*D+i]=B(values[j]*inv*float(w[i]));
    }
}
// 3-Tap EAGLE-3 unit-weight RMSNorm (eps=1e-5) into taps[(t * 3 + tap_slot) * 3072].
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_e3_pack_tap(const B *src, B *taps, unsigned int tap_slot) {
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const uint2 *sv = reinterpret_cast<const uint2*>(src + (size_t)t * D);
    float vals[12];
    float ss = 0.f;
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned int vi = tid + 256u * z;
        const uint2 p = sv[vi];
        const B *pb = reinterpret_cast<const B*>(&p);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = float(pb[k]);
            vals[4 * z + k] = v;
            ss = fmaf(v, v, ss);
        }
    }
    const float inv = rsqrtf(sum256(ss) / (float)D + 1.e-5f);
    uint2 *dv = reinterpret_cast<uint2*>(taps + ((size_t)t * 3u + tap_slot) * D);
    #pragma unroll
    for (int z = 0; z < 3; ++z) {
        const unsigned int vi = tid + 256u * z;
        uint2 oo;
        B *ob = reinterpret_cast<B*>(&oo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) ob[k] = B(vals[4 * z + k] * inv);
        dv[vi] = oo;
    }
}
// Vectorized in-place BF16 residual add: dst[i] = B(float(dst[i]) + float(src[i])).
extern "C" __global__ void nano_bf16_add_inplace(B *dst, const B *src, unsigned int n) {
    const unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = B(float(dst[i]) + float(src[i]));
}

// Match dense_gemv_bf16_fp32out's accumulation order, including the two
// warps per output. Reuse every weight load across the verifier pair.
// The screened variant gathers a bounded list and writes compact FP32 logits.
template<int M, bool Screen, unsigned B0 = 512u, unsigned B1 = 1536u>
__device__ __forceinline__ void vocab_dot(const B *x,const B *w,float *out,
                                          const unsigned *counts,const unsigned *ids) {
    int lane=threadIdx.x%64, group=threadIdx.x/64;
    int row=blockIdx.y;
    __shared__ float scratch[M][8];
    if constexpr(!Screen) {
        int i=4*blockIdx.x+group, token=i;
        float acc[M]={};
        const uint4 *wv=(const uint4*)(w+(size_t)token*D);
        for(int k=lane;k<D/8;k+=64) {
            const uint4 value=wv[k];
            const unsigned b[4]={value.x,value.y,value.z,value.w};
            #pragma unroll
            for(int t=0;t<M;t++){
                const uint4 v=((const uint4*)(x+t*D))[k];
                const unsigned a[4]={v.x,v.y,v.z,v.w};
                #pragma unroll
                for(int z=0;z<4;z++){
                    acc[t]+=float(__ushort_as_bfloat16(a[z]&65535))*float(__ushort_as_bfloat16(b[z]&65535));
                    acc[t]+=float(__ushort_as_bfloat16(a[z]>>16))*float(__ushort_as_bfloat16(b[z]>>16));
                }
            }
        }
        #pragma unroll
        for(int t=0;t<M;t++) {
            for(int d=16;d;d>>=1) acc[t]+=__shfl_down_sync(0xffffffff,acc[t],d);
            if(!(lane%32)) scratch[t][threadIdx.x/32]=acc[t];
        }
        __syncthreads();
        if(!lane) {
            for(int t=0;t<M;t++) out[t*262144+i]=scratch[t][2*group]+scratch[t][2*group+1];
        }
        return;
    }
    if (counts[2*row+1] == 0xFFFFFFFFu) return;
    const unsigned a_cnt = min(counts[2*row], B0);
    const unsigned b_cnt = min(counts[2*row+1], B1);
    const unsigned tot = a_cnt + b_cnt;
    if (4u * blockIdx.x >= tot) return;
    x += row * D;
    out += row * 2048;
    const unsigned stride_i = 4u * gridDim.x;
    for (unsigned i_base = 4u * blockIdx.x; i_base < tot; i_base += stride_i) {
        const unsigned i = i_base + (unsigned)group;
        const bool valid = i < tot;
        const unsigned token = valid ? ids[row * 2048 + (i < a_cnt ? i : 512u + i - a_cnt)] : 0u;
        float acc = 0.f;
        if (valid) {
            const uint4 *wv = (const uint4*)(w + (size_t)token * D);
            for (int k = lane; k < D / 8; k += 64) {
                const uint4 value = wv[k];
                const unsigned b[4] = {value.x, value.y, value.z, value.w};
                const uint4 v = ((const uint4*)x)[k];
                const unsigned a[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int z = 0; z < 4; z++) {
                    acc += float(__ushort_as_bfloat16(a[z] & 65535)) * float(__ushort_as_bfloat16(b[z] & 65535));
                    acc += float(__ushort_as_bfloat16(a[z] >> 16)) * float(__ushort_as_bfloat16(b[z] >> 16));
                }
            }
        }
        for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
        if (!(lane % 32)) scratch[0][threadIdx.x / 32] = acc;
        __syncthreads();
        if (!lane && valid) out[i] = scratch[0][2 * group] + scratch[0][2 * group + 1];
        if (i_base + stride_i < tot) __syncthreads();
    }
}
extern "C" __global__ void nano_head_pair(const B *x,const B *w,float *out) {
    vocab_dot<2,false>(x,w,out,nullptr,nullptr);
}
extern "C" __global__ void nano_refine(const B *x,const B *w,float *out,
                                      const unsigned *counts,const unsigned *ids) {
    atlas_pdl_enter();
    vocab_dot<1,true,512u,1536u>(x,w,out,counts,ids);
}
extern "C" __global__ void nano_refine_draft(const B *x,const B *w,float *out,
                                            const unsigned *counts,const unsigned *ids) {
    vocab_dot<1,true,32u,32u>(x,w,out,counts,ids);
}
// Full-vocab per-row GPU sampler (temp > 0 with min_p, or exact greedy argmax when temp == 0).
// params[row*4 + 0..3] = {temp, min_p, u_lo_bits, u_hi_bits} (u in [0,1) as IEEE f64).
// 512 threads (16 warps x 16384 tokens/warp = 262144).
extern "C" __global__ __launch_bounds__(512) void nano_sample_batch(
    const float *__restrict__ logits,
    const unsigned *__restrict__ params,
    int *__restrict__ out
) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, row_id = blockIdx.x;
    const float *row = logits + (size_t)row_id * 262144u;
    float best = -INFINITY;
    int best_i = 0, bad = 0;
    const int base = w * 16384 + lane;
    for (int k = 0; k < 512; ++k) {
        int idx = base + k * 32;
        float v = row[idx];
        if (!isfinite(v)) bad = 1;
        else if (v > best || (v == best && idx < best_i)) { best = v; best_i = idx; }
    }
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best, d);
        int oi = __shfl_down_sync(0xffffffff, best_i, d);
        bad |= __shfl_down_sync(0xffffffff, bad, d);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    __shared__ float s_max[16];
    __shared__ int s_idx[16], s_bad[16];
    if (lane == 0) { s_max[w] = best; s_idx[w] = best_i; s_bad[w] = bad; }
    __syncthreads();
    __shared__ float g_max;
    __shared__ int g_arg, g_bad;
    if (w == 0) {
        float v = lane < 16 ? s_max[lane] : -INFINITY;
        int i = lane < 16 ? s_idx[lane] : 0;
        int b = lane < 16 ? s_bad[lane] : 0;
        for (int d = 8; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, d);
            int oi = __shfl_down_sync(0xffffffff, i, d);
            b |= __shfl_down_sync(0xffffffff, b, d);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) { g_max = v; g_arg = i; g_bad = b | (!isfinite(v)); }
    }
    __syncthreads();
    if (g_bad) { if (tid == 0) out[row_id] = 262144; return; }
    const unsigned *p = params + row_id * 4;
    float temp = __uint_as_float(p[0]);
    if (temp <= 0.0f) { if (tid == 0) out[row_id] = g_arg; return; }
    double inv_t = 1.0 / (double)temp;
    double min_p = (double)__uint_as_float(p[1]);
    unsigned long long ubits = ((unsigned long long)p[3] << 32) | (unsigned long long)p[2];
    double u = __longlong_as_double((long long)ubits);
    double top = (double)g_max, ws = 0.0;
    for (int k = 0; k < 512; ++k) {
        double pr = exp(((double)row[base + k * 32] - top) * inv_t);
        if (pr >= min_p) ws += pr;
    }
    for (int d = 16; d > 0; d >>= 1) ws += __shfl_down_sync(0xffffffff, ws, d);
    __shared__ double s_wsum[16];
    if (lane == 0) s_wsum[w] = ws;
    __syncthreads();
    __shared__ int g_win_w;
    __shared__ double g_rem;
    if (tid == 0) {
        double total = 0.0;
        for (int i = 0; i < 16; ++i) total += s_wsum[i];
        double cut = u * total, acc = 0.0, rem = 0.0, last_acc = 0.0;
        int win = -1, last_w = 0;
        for (int i = 0; i < 16; ++i) {
            if (s_wsum[i] > 0.0) {
                last_w = i; last_acc = acc;
                if (win < 0 && cut < acc + s_wsum[i]) { win = i; rem = cut - acc; }
            }
            acc += s_wsum[i];
        }
        if (win < 0) { win = last_w; rem = cut - last_acc; }
        g_win_w = win; g_rem = rem;
    }
    __syncthreads();
    if (w != g_win_w) return;
    double rem = g_rem;
    int last_tok = g_arg;
    for (int k = 0; k < 512; ++k) {
        int idx = w * 16384 + k * 32 + lane;
        double pr = exp(((double)row[idx] - top) * inv_t);
        if (pr < min_p) pr = 0.0;
        double c = pr;
        for (int d = 1; d < 32; d <<= 1) {
            double up = __shfl_up_sync(0xffffffff, c, d);
            if (lane >= d) c += up;
        }
        double chunk_tot = __shfl_sync(0xffffffff, c, 31);
        unsigned nz = __ballot_sync(0xffffffff, pr > 0.0);
        if (nz) last_tok = w * 16384 + k * 32 + (31 - __clz(nz));
        unsigned hit = __ballot_sync(0xffffffff, pr > 0.0 && c > rem);
        if (hit) { if (lane == 0) out[row_id] = w * 16384 + k * 32 + (__ffs(hit) - 1); return; }
        rem -= chunk_tot;
    }
    if (lane == 0) out[row_id] = last_tok;
}

#include "prompt.cuh"
#include "prompt_mqa.cuh"
#include "recurrent.cuh"
#include "small.cuh"
// A verifier pair often routes a token to experts already used by the
// other row. Load each common expert once and retain both dot products.
extern "C" __global__ void nano_expert_pair(const B *x,const unsigned char *w,const unsigned char *s,
                                          const int *ids,B *out,int down) {
    int slot=blockIdx.y,expert=ids[slot],other=-1;
    #pragma unroll
    for(int j=0;j<10;j++) {
        int z=slot<10?10+j:j;
        if(ids[z]==expert) other=z;
    }
    if(slot>=10 && other>=0) return;
    int n=down?768:4096,k=down?4096:768,r=blockIdx.x*8+threadIdx.x/32;
    int row=expert*n+r;
    const B *x0=x+(down?slot:slot/10)*k;
    const B *x1=x+(down?max(other,0):1)*k;
    float v=0,u=0;
    for(int b=threadIdx.x%32;b<k/32;b+=32){
        size_t offset=size_t(row)*(k/32)+b;
        uint4 packed=ink_ld_stream(w+16*offset);
        float f=__uint_as_float(unsigned(s[offset])<<23);
        const uint4 *a=(const uint4*)(x0+b*32);
        float lo=ink_fp4x8(packed.x,a[0])+ink_fp4x8(packed.y,a[1]);
        float hi=ink_fp4x8(packed.z,a[2])+ink_fp4x8(packed.w,a[3]);
        v+=(lo+hi)*f;
        if(other>=0) {
            const uint4 *p=(const uint4*)(x1+b*32);
            float l=ink_fp4x8(packed.x,p[0])+ink_fp4x8(packed.y,p[1]);
            float h=ink_fp4x8(packed.z,p[2])+ink_fp4x8(packed.w,p[3]);
            u+=(l+h)*f;
        }
    }
    v=sum32(v);
    if(other>=0) u=sum32(u);
    if(!(threadIdx.x%32)){
        out[slot*n+r]=down?B(v):B(act(float(B(v))));
        if(other>=0) out[other*n+r]=down?B(u):B(act(float(B(u))));
    }
}
#include "logprobs.cuh"
#include "router_tc.cuh"
#include "moe_tc.cuh"
#include "moe_spectral.cuh"
#include "sparse_ffn_w2.cuh"
#include "gdp_chunk_tc.cuh"
#include "fp8_kv.cuh"
