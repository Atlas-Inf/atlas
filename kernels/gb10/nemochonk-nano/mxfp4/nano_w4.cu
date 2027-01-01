// SPDX-License-Identifier: AGPL-3.0-only
// Reuse Qwen's actual input quantizer and the Qwen/Inkling SM121
// block-scaled FP4 cp.async tile. Nano has one squared activation, no GLU.
#include "../../qwen3.8-flash-next/nvfp4/moe_prefill_w4a4.cu"
#include "../../common/atlas_pdl.cuh"
#include <cuda_fp8.h>
#include "nano_w4a8.cuh"
using NVB=__nv_bfloat16;
extern "C" __global__ void nano_expert_scales(const unsigned char* s,unsigned short* out,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    // Preserve the packed MXFP4 codes. Repeat the common 32-element
    // exponent on two 16-element NVFP4 groups with an outer scale 2^-8.
    float scale=__uint_as_float(unsigned(s[i])<<23)*256.f;
    unsigned e=__nv_cvt_float_to_fp8(scale,__NV_SATFINITE,__NV_E4M3);
    out[i]=e*257;
}
// op = 0 dense, 1 routed up with squared activation, 2 routed down.
// All output rows follow original token-slot order. See ink_moe_lowp.
extern "C" __global__ void __launch_bounds__(256,2) nano_w4_tile(
    const unsigned char* x,const unsigned char* xs,const unsigned char* w,const unsigned char* ws,
    const int *meta,NVB *y,unsigned m,unsigned n,unsigned k,unsigned op) {
    __shared__ __align__(16) W4Smem sm;
    unsigned tile=blockIdx.y,start=tile*128,count,expert=0;
    const int *order=nullptr;
    if(op){
        if(tile>=unsigned(meta[512])) return;
        const int *desc=meta+516+tile*3;
        expert=desc[0];start=desc[1];count=desc[2];
        order=meta+516+3*gridDim.y+start;
    } else {
        count=min(m-start,128u);
    }
    if(threadIdx.x<128){
        int j=threadIdx.x;
        sm.tok[j]=j<count?(op?order[j]/(op==1?10:1):int(start)+j):0;
    }
    __syncthreads();
    unsigned base=blockIdx.x*128;
    w+=size_t(expert)*n*(k/2);
    ws+=size_t(expert)*n*(k/16);
    float acc[16][4];
    w4_tile<false>(sm,acc,x,xs,k,count,w,ws,base,w,ws,base+64);
    unsigned warp=threadIdx.x/32,lane=threadIdx.x%32,q=lane/4,c=lane%4;
    if(op==1) {
        // Qwen moe_w4a4_gate_up_silu epilogue adapted to the two
        // independent 64-channel bands of Nano's ungated squared ReLU.
        // Keep the same BF16 rounding as the unfused activation.
        auto *packed=reinterpret_cast<unsigned char*>(y);
        auto *scale=packed+size_t(m)*10*(n/2);
        #pragma unroll 1
        for(int band=0;band<2;band++){
            const unsigned grp=base/16+4*band+warp/2;
            #pragma unroll
            for(int mt=0;mt<4;mt++){
                #pragma unroll
                for(int h=0;h<2;h++){
                    float v[4],amax=0;
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        float b=float(NVB(acc[4*mt+2*band+j/2][h*2+j%2]*(1.f/2048.f)));
                        float z=16.f*tanhf(fmaxf(b,0.f)/16.f);
                        v[j]=float(NVB(z*z));
                        amax=fmaxf(amax,v[j]);
                    }
                    amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,1));
                    amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,2));
                    Nvfp4qGrid grid;
                    unsigned sf=nvfp4q_block_scale(amax,8.f,&grid);
                    unsigned mine=nvfp4q_pack2(v[0],v[1],grid)|(nvfp4q_pack2(v[2],v[3],grid)<<16);
                    unsigned pair=mine|(__shfl_xor_sync(0xffffffff,mine,1)<<8);
                    unsigned other=__shfl_xor_sync(0xffffffff,pair,2);
                    unsigned lr=(warp&1)*64+mt*16+q+8*h;
                    if(!c && lr<count){
                        unsigned row=order[lr];
                        *(uint2*)(packed+row*(n/2)+grp*8)=make_uint2((pair&65535)|(other<<16),
                            (pair>>16)|(other&0xffff0000u));
                        scale[row*(n/16)+grp]=sf;
                    }
                }
            }
        }
        return;
    }
    #pragma unroll
    for(int h=0;h<2;h++){
        #pragma unroll
        for(int mt=0;mt<4;mt++) {
            unsigned lr=(warp&1)*64+mt*16+q+8*h;
            if(lr>=count) continue;
            unsigned row=op?order[lr]:start+lr;
            #pragma unroll
            for(int j=0;j<4;j++) {
                unsigned col=base+w4_nt(warp/2,j)*8+2*c;
                const float* a=acc[4*mt+j]+2*h;
                *reinterpret_cast<__nv_bfloat162*>(y+row*n+col)=
                    __floats2bfloat162_rn(a[0]*(1.f/2048.f),a[1]*(1.f/2048.f));
            }
        }
    }
}

namespace nano_w4a4_exp {

// Convert two checkpoint UE8M0 scales (each covering 32 K) to four E4M3 scales
// scaled by 256 (each covering 16 K, bit-identical to nano_expert_scales), zero VRAM.
__device__ __forceinline__ unsigned int ue8m0_to_e4m3_x256_byte(unsigned int s) {
    const unsigned int sub = (s >= 110u) ? (1u << (s - 110u)) : 0u;
    const unsigned int norm = (s >= 113u) ? ((s - 112u) << 3) : sub;
    return (s > 127u) ? 0x7Eu : norm;
}
__device__ __forceinline__ unsigned int ue8m0x2_to_e4m3x4_x256(unsigned int s0, unsigned int s1) {
    const unsigned int e0 = ue8m0_to_e4m3_x256_byte(s0);
    const unsigned int e1 = ue8m0_to_e4m3_x256_byte(s1);
    return (e0 * 257u) | ((e1 * 257u) << 16);
}

} // namespace nano_w4a4_exp

// Native SM121 365-TFLOPs W4A4 routed expert w1 + fused sq-ReLU -> contiguous sorted NVFP4.
// Reads checkpoint MXFP4 w1 [512, 4096, 384] and unmodified UE8M0 scales [512, 4096, 24]
// (converting UE8M0 -> E4M3 x 256 on-the-fly in registers, zero SMEM bank conflicts, zero extra VRAM)
// with st.global.cs streaming writes on sorted output so w1 and x_codes stay hot in L2.
// Grid: (N / 128, max_tiles(m), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a4_up(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    unsigned char* __restrict__ out_buf,
    unsigned int m,
    unsigned int N,
    unsigned int K
) {
    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    __shared__ __align__(16) W4Smem sm;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    if (tid < W4_BM) {
        sm.tok[tid] = (tid < count) ? (order[tid] / 10) : 0;
    }
    __syncthreads();

    const unsigned int base = blockIdx.x * 128u;
    const unsigned int kh = K >> 1, ks_a = K >> 4, ks_b = K >> 5;
    const unsigned char* ew = w_codes + (size_t)expert * N * kh + (size_t)base * kh;
    const unsigned char* es = w_sf + (size_t)expert * N * ks_b + (size_t)base * ks_b;

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const unsigned int steps = K / W4_BK;
    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);
    auto issue = [&](unsigned int s, unsigned int buf) {
        if (s < steps) {
            const unsigned int kb = s * W4_ROW;
            #pragma unroll
            for (unsigned int i = tid; i < W4_BM * W4_CHUNKS; i += 256u) {
                const unsigned int r = i / W4_CHUNKS, j = i % W4_CHUNKS;
                const bool valid = r < count;
                const unsigned char* src = x_codes + (size_t)(valid ? sm.tok[r] : 0) * kh + kb + 16u * j;
                w4_cp16(&sm.a[buf][r][16u * w4_swz(r, j)], src, valid);
            }
            #pragma unroll
            for (unsigned int i = tid; i < 128u * W4_CHUNKS; i += 256u) {
                const unsigned int col = i / W4_CHUNKS, j = i % W4_CHUNKS;
                w4_cp16(&sm.b[buf][col][16u * w4_swz(col, j)], ew + (size_t)col * kh + kb + 16u * j, true);
            }
            if (tid < W4_BM) {
                const bool valid = tid < count;
                w4_cps<W4_SROW>(&sm.as[buf][tid][0], x_sf + (size_t)(valid ? sm.tok[tid] : 0) * ks_a + s * W4_SROW, valid);
            } else {
                const unsigned int col = tid - W4_BM;
                w4_cps<W4_SROW / 2>(&sm.bs[buf][col][0], es + (size_t)col * ks_b + s * (W4_SROW / 2), true);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    issue(0u, 0u);
    for (unsigned int s = 0u; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
        #pragma unroll
        for (unsigned int kk = 0; kk < W4_BK / 64 && sets > 0u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
            const unsigned int sk_a = 4u * kk, sk_b = 2u * kk;
            unsigned int b[4][2], sfb[4];
            #pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const unsigned int mp = lane >> 3, nl = w4_nt(wn, 2u * h + (mp >> 1)) * 8u + (lane & 7u);
                w4_ldsm_x4(&sm.b[buf][nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)],
                           b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
            }
            #pragma unroll
            for (unsigned int j = 0; j < 4u; ++j) {
                const unsigned int nc = w4_nt(wn, j) * 8u + q;
                sfb[j] = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(sm.bs[buf][nc][sk_b], sm.bs[buf][nc][sk_b + 1u]);
            }
            #pragma unroll
            for (unsigned int mt = 0; mt < 4u; ++mt) {
                if (mt < sets) {
                    const unsigned int ra = wm * 64u + mt * 16u + q;
                    const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                    unsigned int a0, a1, a2, a3;
                    w4_ldsm_x4(&sm.a[buf][rl][16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra + 8u * (c & 1u)][sk_a]);
                    #pragma unroll
                    for (unsigned int j = 0; j < 4u; ++j) {
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Epilogue: fused fast tanh.approx sq-ReLU -> SMEM staged coalesced streaming NVFP4 [m*10, N/2] + [m*10, N/16].
    unsigned char* ep_p = &sm.a[0][0][0];   // 128 rows x 64 B = 8,192 B
    unsigned char* ep_s = &sm.as[0][0][0];  // 128 rows x  8 B = 1,024 B
    #pragma unroll
    for (int band = 0; band < 2; ++band) {
        const unsigned int grp_l = 4u * band + wn;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if ((unsigned int)mt < sets) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v[4], amax = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sq = nano_w4a8::sq_relu_bf16(
                            acc[4 * mt + 2 * band + (j >> 1)][h * 2 + (j & 1)] * (1.f / 2048.f));
                        v[j] = sq;
                        amax = fmaxf(amax, sq);
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const float raw = fminf(amax * (8.0f / 6.0f), 448.0f);
                    const unsigned char sb = (unsigned char)__nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
                    const float dec = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb));
                    float rcp_dec;
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp_dec) : "f"(dec));
                    const float inv = (sb == 0u) ? 0.0f : (8.0f * rcp_dec);
                    const unsigned int p0 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(v[0] * inv, v[1] * inv), __NV_E2M1, cudaRoundNearest);
                    const unsigned int p1 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(v[2] * inv, v[3] * inv), __NV_E2M1, cudaRoundNearest);
                    const unsigned int mine = p0 | (p1 << 16);
                    const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                    const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                    const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                    if (c == 0u && lr < count) {
                        *reinterpret_cast<uint2*>(ep_p + lr * 64u + grp_l * 8u) = make_uint2(
                            (pair & 0xFFFFu) | (other << 16),
                            (pair >> 16) | (other & 0xFFFF0000u));
                        ep_s[lr * 8u + grp_l] = sb;
                    }
                }
            }
        }
    }
    __syncthreads();
    unsigned char* packed = out_buf;
    unsigned char* scale = packed + (size_t)m * 10u * (N >> 1);
    const unsigned int total_u4 = count * 4u;
    for (unsigned int idx = tid; idx < total_u4; idx += 256u) {
        const unsigned int lr = idx >> 2;
        const unsigned int c16 = (idx & 3u) * 16u;
        const uint4 v = *reinterpret_cast<const uint4*>(ep_p + lr * 64u + c16);
        void* dst = packed + (size_t)(start + lr) * (N >> 1) + (base >> 1) + c16;
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
    if (tid < count) {
        const uint2 sv = *reinterpret_cast<const uint2*>(ep_s + tid * 8u);
        void* dst = scale + (size_t)(start + tid) * (N >> 4) + (base >> 4);
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                     :: "l"(dst), "r"(sv.x), "r"(sv.y));
    }
}

template <unsigned int NP, bool S_TILED = false>
__device__ __forceinline__ void nano_w4a4_up_ares_impl(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    unsigned char* __restrict__ out_buf,
    unsigned int m,
    unsigned int N,
    unsigned int K
) {
    struct UpAResSmem {
        unsigned char a[64][384];      // 24,576 B (6 stages x 64B, XOR swizzled per 64B chunk)
        unsigned char as[64][48];      //  3,072 B (6 stages x 8B)
        unsigned char b[2][128][64];   // 16,384 B (ping-pong BK=128 weights; b[1] overlays epilogue)
        unsigned char bs[2][128][4];   //  1,024 B (ping-pong BK/32=4 UE8M0 scales)
        int tok[64];                   //    256 B
    };
    static_assert(sizeof(UpAResSmem) == 45312u, "fits 48 KB static SMEM for 2 CTAs/SM");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start0 = (unsigned int)desc[1];
    const unsigned int count0 = (unsigned int)desc[2];
    const unsigned int m_half = blockIdx.x & 1u;
    const unsigned int row_off = m_half * 64u;
    if (row_off >= count0) return;
    const unsigned int count = min(64u, count0 - row_off);
    const unsigned int start = start0 + row_off;
    const int* order = meta + 516 + 3 * gridDim.y + start;

    __shared__ __align__(16) UpAResSmem sm;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    if (tid < 64u) {
        sm.tok[tid] = (tid < count) ? (order[tid] / 10) : 0;
    }
    __syncthreads();

    const unsigned int n_grp = blockIdx.x >> 1;
    const unsigned int n_base0 = n_grp * (NP * 128u);
    const unsigned int kh = 384u, ks_a = 48u, ks_b = 24u;
    const unsigned char* ew_exp = w_codes + (size_t)expert * N * kh;
    const unsigned char* es_exp = w_sf + (size_t)expert * N * ks_b;

    auto issue_b = [&](unsigned int base, unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned char* ew = ew_exp + (size_t)base * kh + s * 64u;
        #pragma unroll
        for (unsigned int i = tid; i < 128u * 4u; i += 256u) {
            const unsigned int col = i >> 2, j = i & 3u;
            w4_cp16(&sm.b[buf][col][16u * w4_swz(col, j)], ew + (size_t)col * kh + 16u * j, true);
        }
        if constexpr (S_TILED) {
            if (tid < 32u) {
                const unsigned char* es = es_exp + (size_t)(base >> 7) * 3072u + (size_t)s * 512u;
                w4_cp16(&sm.bs[buf][tid * 4u][0], es + tid * 16u, true);
            }
        } else {
            const unsigned char* es = es_exp + (size_t)base * ks_b + s * 4u;
            if (tid < 128u) {
                w4_cps<4>(&sm.bs[buf][tid][0], es + (size_t)tid * ks_b, true);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    // Load ALL K=768 activations ONCE (64 * 24 = 1536 16B chunks = 6/thread) + first B stage in parallel!
    #pragma unroll
    for (unsigned int i = tid; i < 64u * 24u; i += 256u) {
        const unsigned int r = i / 24u, c24 = i % 24u;
        const unsigned int st = c24 >> 2, j = c24 & 3u;
        const bool valid = r < count;
        const unsigned char* src = x_codes + (size_t)(valid ? sm.tok[r] : 0) * kh + (c24 << 4);
        w4_cp16(&sm.a[r][st * 64u + 16u * w4_swz(r, j)], src, valid);
    }
    #pragma unroll
    for (unsigned int i = tid; i < 64u * 6u; i += 256u) {
        const unsigned int r = i / 6u, st = i % 6u;
        const bool valid = r < count;
        w4_cps<8>(&sm.as[r][st * 8u], x_sf + (size_t)(valid ? sm.tok[r] : 0) * ks_a + st * 8u, valid);
    }
    asm volatile("cp.async.commit_group;");
    issue_b(n_base0, 0u, 0u);

    const unsigned int here = (count > wm * 32u) ? (count - wm * 32u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 2u);
    unsigned char* packed = out_buf;
    unsigned char* scale = packed + (size_t)m * 10u * (N >> 1);

    #pragma unroll 1
    for (unsigned int np = 0u; np < NP; ++np) {
        const unsigned int base = n_base0 + np * 128u;
        if (base >= N) break;
        float acc[8][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

        #pragma unroll
        for (unsigned int s = 0u; s < 6u; ++s) {
            const unsigned int buf = s & 1u;
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (s + 1u < 6u) {
                issue_b(base, s + 1u, buf ^ 1u);
            } else if (np + 1u < NP && base + 128u < N) {
                issue_b(base + 128u, 0u, 0u);
            }
            const unsigned int a_off = s * 64u;
            const unsigned int as_off = s * 8u;
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u && sets > 0u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
                const unsigned int sk_a = as_off + 4u * kk, sk_b = 2u * kk;
                unsigned int b[4][2], sfb[4];
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int mp = lane >> 3, nl = w4_nt(wn, 2u * h + (mp >> 1)) * 8u + (lane & 7u);
                    w4_ldsm_x4(&sm.b[buf][nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)],
                               b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
                }
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    const unsigned int nc = w4_nt(wn, j) * 8u + q;
                    sfb[j] = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(sm.bs[buf][nc][sk_b], sm.bs[buf][nc][sk_b + 1u]);
                }
                #pragma unroll
                for (unsigned int mt = 0u; mt < 2u; ++mt) {
                    if (mt < sets) {
                        const unsigned int ra = wm * 32u + mt * 16u + q;
                        const unsigned int rl = wm * 32u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                        unsigned int a0, a1, a2, a3;
                        w4_ldsm_x4(&sm.a[rl][a_off + 16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                        const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.as[ra + 8u * (c & 1u)][sk_a]);
                        #pragma unroll
                        for (unsigned int j = 0u; j < 4u; ++j) {
                            w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        unsigned char* ep_p = &sm.b[1][0][0];
        unsigned char* ep_s = ep_p + 64u * 64u;
        #pragma unroll
        for (int band = 0; band < 2; ++band) {
            const unsigned int grp_l = 4u * band + wn;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if ((unsigned int)mt < sets) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float v[4], amax = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sq = nano_w4a8::sq_relu_bf16(
                                acc[4 * mt + 2 * band + (j >> 1)][h * 2 + (j & 1)] * (1.f / 2048.f));
                            v[j] = sq;
                            amax = fmaxf(amax, sq);
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        const float raw = fminf(amax * (8.0f / 6.0f), 448.0f);
                        const unsigned char sb = (unsigned char)__nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
                        const float dec = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb));
                        float rcp_dec;
                        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp_dec) : "f"(dec));
                        const float inv = (sb == 0u) ? 0.0f : (8.0f * rcp_dec);
                        const unsigned int p0 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                            make_float2(v[0] * inv, v[1] * inv), __NV_E2M1, cudaRoundNearest);
                        const unsigned int p1 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                            make_float2(v[2] * inv, v[3] * inv), __NV_E2M1, cudaRoundNearest);
                        const unsigned int mine = p0 | (p1 << 16);
                        const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                        const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                        const unsigned int lr = wm * 32u + mt * 16u + q + 8u * h;
                        if (c == 0u && lr < count) {
                            *reinterpret_cast<uint2*>(ep_p + lr * 64u + grp_l * 8u) = make_uint2(
                                (pair & 0xFFFFu) | (other << 16),
                                (pair >> 16) | (other & 0xFFFF0000u));
                            ep_s[lr * 8u + grp_l] = sb;
                        }
                    }
                }
            }
        }
        __syncthreads();
        const unsigned int total_u4 = count * 4u;
        for (unsigned int idx = tid; idx < total_u4; idx += 256u) {
            const unsigned int lr = idx >> 2;
            const unsigned int c16 = (idx & 3u) * 16u;
            const uint4 v = *reinterpret_cast<const uint4*>(ep_p + lr * 64u + c16);
            void* dst = packed + (size_t)(start + lr) * (N >> 1) + (base >> 1) + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
        if (tid < count) {
            const uint2 sv = *reinterpret_cast<const uint2*>(ep_s + tid * 8u);
            void* dst = scale + (size_t)(start + tid) * (N >> 4) + (base >> 4);
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                         :: "l"(dst), "r"(sv.x), "r"(sv.y));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a4_up_ares16(
    const unsigned char* __restrict__ x_codes, const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes, const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta, unsigned char* __restrict__ out_buf,
    unsigned int m, unsigned int N, unsigned int K
) {
    nano_w4a4_up_ares_impl<16u, false>(x_codes, x_sf, w_codes, w_sf, meta, out_buf, m, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a4_up_ares16_st(
    const unsigned char* __restrict__ x_codes, const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes, const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta, unsigned char* __restrict__ out_buf,
    unsigned int m, unsigned int N, unsigned int K
) {
    nano_w4a4_up_ares_impl<16u, true>(x_codes, x_sf, w_codes, w_sf, meta, out_buf, m, N, K);
}

// Native SM121 365-TFLOPs W4A4 routed expert down projection reading in-place transposed
// w2_col [512, K, N/2] and unmodified s2_col [512, K/32, N] (UE8M0 -> E4M3 x 256 in regs).
// 4-warp (128t, 3 CTAs/SM, 2x A register reuse), 2-stage w_mat (cuts barriers 3->2 per K=64),
// and st.global.cs epilogue so w2 stays hot in L2 across expert M-tiles.
// Grid: (N / 128, max_tiles(m), 1), Block: (128, 1, 1). Static SMEM = 27,648 B (3 blocks/SM).
extern "C" __global__ void __launch_bounds__(128, 3) nano_w4a4_down_col(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    const int* __restrict__ meta,
    __nv_bfloat16* __restrict__ y,
    unsigned int N,
    unsigned int K
) {
    using namespace nano_w4a8;
    struct DownColW4Smem {
        unsigned char a[2][128][32];     // 8,192 B (ping-pong K=64 NVFP4 activations)
        unsigned char w[2][64][64];      // 8,192 B (ping-pong K=64 x 128 N col-major weights)
        unsigned char w_mat[2][128][32]; // 8,192 B (double-buffered transposed 128 N x 64 K)
        unsigned char as[2][128][8];     // 2,048 B (2 iterations = 128 K activation E4M3 scales)
        unsigned char ws[2][4][128];     // 1,024 B (2 iterations = 128 K weight UE8M0 scales)
    };
    static_assert(sizeof(DownColW4Smem) == 27648u, "fits 3 CTAs/SM");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    __shared__ __align__(16) DownColW4Smem sm;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u, half = warp & 1u, group = warp >> 1;
    const unsigned int base = blockIdx.x * 128u;
    const unsigned int pairs = K >> 6; // K / 64 = 64 iterations
    const unsigned int nh = N >> 1;
    const unsigned int kh = K >> 1;
    const unsigned int ks_a = K >> 4;
    const unsigned int ks_b = K >> 5;

    const unsigned char* ew = w_col + (size_t)expert * K * nh + (base >> 1);
    const unsigned char* es = s_col + (size_t)expert * ks_b * N + base;

    auto issue = [&](unsigned int u) {
        const unsigned int buf = u & 1u;
        const unsigned int k0 = u << 6;
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int idx = p * 128u + tid;
            const unsigned int kk = idx >> 2, c16 = idx & 3u;
            const unsigned int swz = (c16 ^ ((kk >> 2) & 3u)) * 16u;
            cp16_cg((unsigned int)__cvta_generic_to_shared(&sm.w[buf][kk][swz]),
                    ew + (size_t)(k0 + kk) * nh + c16 * 16u, true);
        }
        const unsigned int ac = tid & 1u, r0 = tid >> 1, r1 = r0 + 64u;
        const bool v0 = r0 < count, v1 = r1 < count;
        const unsigned int sw0 = (ac ^ ((r0 >> 2) & 1u)) * 16u;
        const unsigned int sw1 = (ac ^ ((r1 >> 2) & 1u)) * 16u;
        cp16_ca((unsigned int)__cvta_generic_to_shared(&sm.a[buf][r0][sw0]),
                x_codes + (size_t)(start + (v0 ? r0 : 0u)) * kh + (k0 >> 1) + ac * 16u, v0);
        cp16_ca((unsigned int)__cvta_generic_to_shared(&sm.a[buf][r1][sw1]),
                x_codes + (size_t)(start + (v1 ? r1 : 0u)) * kh + (k0 >> 1) + ac * 16u, v1);
        if ((u & 1u) == 0u) {
            const unsigned int sb = (u >> 1) & 1u;
            const unsigned int as_off = u * 4u;
            cp8_pred((unsigned int)__cvta_generic_to_shared(&sm.as[sb][tid][0]),
                     x_sf + (size_t)(start + (tid < count ? tid : 0u)) * ks_a + as_off, tid < count);
            if (tid < 32u) {
                const unsigned int k4 = tid >> 3, n16 = tid & 7u;
                const unsigned int s_row = (u << 1) + k4;
                cp16_ca((unsigned int)__cvta_generic_to_shared(&sm.ws[sb][k4][n16 * 16u]),
                        es + (size_t)s_row * N + n16 * 16u, s_row < ks_b);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const unsigned int here = (count > group * 64u) ? (count - group * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);
    const unsigned int n_blk = tid >> 3, k_blk = tid & 7u;
    const unsigned int n0 = n_blk * 8u, kk_base = k_blk * 8u;
    const unsigned int c16_dst = k_blk >> 2;

    float acc[4][8][4];
    #pragma unroll
    for (int p = 0; p < 4; ++p)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[p][c][0] = acc[p][c][1] = acc[p][c][2] = acc[p][c][3] = 0.f;

    issue(0u);
    for (unsigned int u = 0u; u < pairs; ++u) {
        const unsigned int buf = u & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (u + 1u < pairs) issue(u + 1u);

        // 128-thread SWAR + __byte_perm (PRMT) nibble transpose: 7.5x fewer ALU ops than scalar nibble loop!
        {
            const unsigned int col_swz0 = (((n_blk >> 2) ^ ((kk_base >> 2) & 3u)) << 4) | ((n_blk & 3u) << 2);
            const unsigned int col_swz1 = (((n_blk >> 2) ^ (((kk_base + 4u) >> 2) & 3u)) << 4) | ((n_blk & 3u) << 2);
            const unsigned int in_chunk = (k_blk & 3u) * 4u;
            const unsigned int r0 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 0u][col_swz0]);
            const unsigned int r1 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 1u][col_swz0]);
            const unsigned int r2 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 2u][col_swz0]);
            const unsigned int r3 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 3u][col_swz0]);
            const unsigned int r4 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 4u][col_swz1]);
            const unsigned int r5 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 5u][col_swz1]);
            const unsigned int r6 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 6u][col_swz1]);
            const unsigned int r7 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 7u][col_swz1]);

            const unsigned int lo01 = (r0 & 0x0F0F0F0Fu) | ((r1 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi01 = ((r0 >> 4) & 0x0F0F0F0Fu) | (r1 & 0xF0F0F0F0u);
            const unsigned int lo23 = (r2 & 0x0F0F0F0Fu) | ((r3 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi23 = ((r2 >> 4) & 0x0F0F0F0Fu) | (r3 & 0xF0F0F0F0u);
            const unsigned int lo45 = (r4 & 0x0F0F0F0Fu) | ((r5 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi45 = ((r4 >> 4) & 0x0F0F0F0Fu) | (r5 & 0xF0F0F0F0u);
            const unsigned int lo67 = (r6 & 0x0F0F0F0Fu) | ((r7 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi67 = ((r6 >> 4) & 0x0F0F0F0Fu) | (r7 & 0xF0F0F0F0u);

            const unsigned int e01a = __byte_perm(lo01, lo23, 0x5140u);
            const unsigned int e01b = __byte_perm(lo45, lo67, 0x5140u);
            const unsigned int e23a = __byte_perm(lo01, lo23, 0x7362u);
            const unsigned int e23b = __byte_perm(lo45, lo67, 0x7362u);
            const unsigned int o01a = __byte_perm(hi01, hi23, 0x5140u);
            const unsigned int o01b = __byte_perm(hi45, hi67, 0x5140u);
            const unsigned int o23a = __byte_perm(hi01, hi23, 0x7362u);
            const unsigned int o23b = __byte_perm(hi45, hi67, 0x7362u);

            const unsigned int dc0 = ((c16_dst ^ ((n0 >> 2) & 1u)) << 4) | in_chunk;
            const unsigned int dc4 = ((c16_dst ^ (((n0 + 4u) >> 2) & 1u)) << 4) | in_chunk;
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 0u][dc0]) = __byte_perm(e01a, e01b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 1u][dc0]) = __byte_perm(o01a, o01b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 2u][dc0]) = __byte_perm(e01a, e01b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 3u][dc0]) = __byte_perm(o01a, o01b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 4u][dc4]) = __byte_perm(e23a, e23b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 5u][dc4]) = __byte_perm(o23a, o23b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 6u][dc4]) = __byte_perm(e23a, e23b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 7u][dc4]) = __byte_perm(o23a, o23b, 0x7632u);
        }
        __syncthreads();

        if (sets > 0u) {
            const unsigned int sb = (u >> 1) & 1u;
            const unsigned int u_half = u & 1u;
            unsigned int b[8][2], sfb[8];
            #pragma unroll
            for (unsigned int h = 0u; h < 4u; ++h) {
                const unsigned int mp = lane >> 3;
                const unsigned int nl = half * 64u + (2u * h + (mp >> 1)) * 8u + (lane & 7u);
                const unsigned int j = mp & 1u;
                w4_ldsm_x4(&sm.w_mat[buf][nl][16u * (j ^ ((nl >> 2) & 1u))],
                           b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
            }
            #pragma unroll
            for (unsigned int c = 0u; c < 8u; ++c) {
                const unsigned int nc = half * 64u + c * 8u + g;
                sfb[c] = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(
                    sm.ws[sb][2u * u_half][nc], sm.ws[sb][2u * u_half + 1u][nc]);
            }
            #pragma unroll
            for (unsigned int p = 0u; p < 4u; ++p) {
                if (p < sets) {
                    const unsigned int rl = group * 64u + p * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                    const unsigned int j = lane >> 4;
                    unsigned int a0, a1, a2, a3;
                    w4_ldsm_x4(&sm.a[buf][rl][16u * (j ^ ((rl >> 2) & 1u))], a0, a1, a2, a3);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(
                        &sm.as[sb][group * 64u + p * 16u + g + 8u * (t & 1u)][4u * u_half]);
                    #pragma unroll
                    for (unsigned int c = 0u; c < 8u; ++c) {
                        w4_mma(acc[p][c], a0, a1, a2, a3, b[c][0], b[c][1], sfa, sfb[c]);
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    // Coalesced SMEM-staged 256B streaming epilogue (64 rows x 128 BF16 = 16 KB overlays sm.a + sm.w).
    // Replaces 16-byte scattered partial-sector writes with 100%-coalesced full 256B row bursts!
    __nv_bfloat16* ep_y = reinterpret_cast<__nv_bfloat16*>(&sm.a[0][0][0]);
    #pragma unroll
    for (unsigned int hm = 0u; hm < 2u; ++hm) {
        const unsigned int row_base = hm * 64u;
        if (row_base >= count) break;
        const unsigned int cnt_h = min(64u, count - row_base);
        if (group == hm) {
            #pragma unroll
            for (unsigned int p = 0u; p < 4u; ++p) {
                const unsigned int lr0 = p * 16u + g, lr1 = lr0 + 8u;
                #pragma unroll
                for (unsigned int c = 0u; c < 8u; ++c) {
                    const unsigned int col = half * 64u + c * 8u + 2u * t;
                    if (lr0 < cnt_h)
                        *reinterpret_cast<__nv_bfloat162*>(ep_y + lr0 * 128u + col) =
                            __floats2bfloat162_rn(acc[p][c][0] * (1.f / 2048.f), acc[p][c][1] * (1.f / 2048.f));
                    if (lr1 < cnt_h)
                        *reinterpret_cast<__nv_bfloat162*>(ep_y + lr1 * 128u + col) =
                            __floats2bfloat162_rn(acc[p][c][2] * (1.f / 2048.f), acc[p][c][3] * (1.f / 2048.f));
                }
            }
        }
        __syncthreads();
        const unsigned int total_u4 = cnt_h * 16u;
        for (unsigned int idx = tid; idx < total_u4; idx += 128u) {
            const unsigned int lr = idx >> 4;
            const unsigned int c8 = (idx & 15u) * 8u;
            const unsigned int out_row = (unsigned int)order[row_base + lr];
            const uint4 v = *reinterpret_cast<const uint4*>(ep_y + lr * 128u + c8);
            void* dst = y + (size_t)out_row * N + base + c8;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
        if (hm == 0u && count > 64u) __syncthreads();
    }
}

// 8-warp (256t, 2 CTAs/SM = 16 warps/SM) BK=128 W4A4 routed expert down projection:
//   - Doubles K per step (64 -> 32 steps): halves barrier count (128 -> 64) & doubles MMA/barrier!
//   - 256 threads execute SWAR+PRMT nibble transpose in parallel (2x faster transpose!).
//   - Single-buffered w_mat[128][64] (8 KB) -> total SMEM 44,032 B <= 48 KB (2 CTAs/SM, STACK:0!).
// Grid: (N / 128, max_tiles(m), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a4_down_col_bk128(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    const int* __restrict__ meta,
    __nv_bfloat16* __restrict__ y,
    unsigned int N,
    unsigned int K
) {
    using namespace nano_w4a8;
    struct DownColBK128Smem {
        unsigned char a[2][128][64];     // 16,384 B (ping-pong K=128 NVFP4 activations)
        unsigned char w[2][128][64];     // 16,384 B (ping-pong K=128 x 128 N col-major weights)
        unsigned char w_mat[128][64];    //  8,192 B (single-buffered transposed 128 N x 128 K)
        unsigned char as[2][128][8];     //  2,048 B (ping-pong K=128 activation E4M3 scales)
        unsigned char ws[2][4][128];     //  1,024 B (ping-pong K=128 weight UE8M0 scales)
    };
    static_assert(sizeof(DownColBK128Smem) == 44032u, "fits 48 KB static SMEM for 2 CTAs/SM");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    __shared__ __align__(16) DownColBK128Smem sm;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int base = blockIdx.x * 128u;
    const unsigned int steps = K >> 7; // K / 128 = 32 iterations
    const unsigned int nh = N >> 1;
    const unsigned int kh = K >> 1;
    const unsigned int ks_a = K >> 4;
    const unsigned int ks_b = K >> 5;

    const unsigned char* ew = w_col + (size_t)expert * K * nh + (base >> 1);
    const unsigned char* es = s_col + (size_t)expert * ks_b * N + base;

    auto issue = [&](unsigned int u) __attribute__((always_inline)) {
        const unsigned int buf = u & 1u;
        const unsigned int k0 = u << 7;
        #pragma unroll
        for (unsigned int i = tid; i < 128u * 4u; i += 256u) {
            const unsigned int kk = i >> 2, c16 = i & 3u;
            const unsigned int swz = (c16 ^ ((kk >> 2) & 3u)) * 16u;
            cp16_cg((unsigned int)__cvta_generic_to_shared(&sm.w[buf][kk][swz]),
                    ew + (size_t)(k0 + kk) * nh + c16 * 16u, true);
        }
        #pragma unroll
        for (unsigned int i = tid; i < 128u * 4u; i += 256u) {
            const unsigned int r = i >> 2, j = i & 3u;
            const bool valid = r < count;
            cp16_ca((unsigned int)__cvta_generic_to_shared(&sm.a[buf][r][16u * w4_swz(r, j)]),
                    x_codes + (size_t)(start + (valid ? r : 0u)) * kh + (k0 >> 1) + j * 16u, valid);
        }
        if (tid < 128u) {
            const bool valid = tid < count;
            cp8_pred((unsigned int)__cvta_generic_to_shared(&sm.as[buf][tid][0]),
                     x_sf + (size_t)(start + (valid ? tid : 0u)) * ks_a + u * 8u, valid);
        } else if (tid < 160u) {
            const unsigned int sidx = tid - 128u;
            const unsigned int k4 = sidx >> 3, n16 = sidx & 7u;
            const unsigned int s_row = (u << 2) + k4;
            cp16_ca((unsigned int)__cvta_generic_to_shared(&sm.ws[buf][k4][n16 * 16u]),
                    es + (size_t)s_row * N + n16 * 16u, s_row < ks_b);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);
    const unsigned int n_blk = tid >> 4, k_blk = tid & 15u; // 16 N-blocks x 16 K-blocks (8x8 nibbles each)
    const unsigned int n0 = n_blk * 8u, kk_base = k_blk * 8u;
    const unsigned int c16_dst = k_blk >> 2;
    const unsigned int in_chunk = (k_blk & 3u) * 4u;
    const unsigned int col_swz0 = (((n_blk >> 2) ^ ((kk_base >> 2) & 3u)) << 4) | ((n_blk & 3u) << 2);
    const unsigned int col_swz1 = (((n_blk >> 2) ^ (((kk_base + 4u) >> 2) & 3u)) << 4) | ((n_blk & 3u) << 2);
    const unsigned int dc0 = (w4_swz(n0 + 0u, c16_dst) << 4) | in_chunk;
    const unsigned int dc2 = (w4_swz(n0 + 2u, c16_dst) << 4) | in_chunk;
    const unsigned int dc4 = (w4_swz(n0 + 4u, c16_dst) << 4) | in_chunk;
    const unsigned int dc6 = (w4_swz(n0 + 6u, c16_dst) << 4) | in_chunk;

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

    issue(0u);
    for (unsigned int u = 0u; u < steps; ++u) {
        const unsigned int buf = u & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (u + 1u < steps) issue(u + 1u);

        // 256-thread SWAR + PRMT transpose of 128 K x 128 N -> w_mat[128][64] (w4_swz layout!).
        {
            const unsigned int r0 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 0u][col_swz0]);
            const unsigned int r1 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 1u][col_swz0]);
            const unsigned int r2 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 2u][col_swz0]);
            const unsigned int r3 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 3u][col_swz0]);
            const unsigned int r4 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 4u][col_swz1]);
            const unsigned int r5 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 5u][col_swz1]);
            const unsigned int r6 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 6u][col_swz1]);
            const unsigned int r7 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 7u][col_swz1]);

            const unsigned int lo01 = (r0 & 0x0F0F0F0Fu) | ((r1 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi01 = ((r0 >> 4) & 0x0F0F0F0Fu) | (r1 & 0xF0F0F0F0u);
            const unsigned int lo23 = (r2 & 0x0F0F0F0Fu) | ((r3 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi23 = ((r2 >> 4) & 0x0F0F0F0Fu) | (r3 & 0xF0F0F0F0u);
            const unsigned int lo45 = (r4 & 0x0F0F0F0Fu) | ((r5 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi45 = ((r4 >> 4) & 0x0F0F0F0Fu) | (r5 & 0xF0F0F0F0u);
            const unsigned int lo67 = (r6 & 0x0F0F0F0Fu) | ((r7 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi67 = ((r6 >> 4) & 0x0F0F0F0Fu) | (r7 & 0xF0F0F0F0u);

            const unsigned int e01a = __byte_perm(lo01, lo23, 0x5140u);
            const unsigned int e01b = __byte_perm(lo45, lo67, 0x5140u);
            const unsigned int e23a = __byte_perm(lo01, lo23, 0x7362u);
            const unsigned int e23b = __byte_perm(lo45, lo67, 0x7362u);
            const unsigned int o01a = __byte_perm(hi01, hi23, 0x5140u);
            const unsigned int o01b = __byte_perm(hi45, hi67, 0x5140u);
            const unsigned int o23a = __byte_perm(hi01, hi23, 0x7362u);
            const unsigned int o23b = __byte_perm(hi45, hi67, 0x7362u);

            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 0u][dc0]) = __byte_perm(e01a, e01b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 1u][dc0]) = __byte_perm(o01a, o01b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 2u][dc2]) = __byte_perm(e01a, e01b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 3u][dc2]) = __byte_perm(o01a, o01b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 4u][dc4]) = __byte_perm(e23a, e23b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 5u][dc4]) = __byte_perm(o23a, o23b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 6u][dc6]) = __byte_perm(e23a, e23b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[n0 + 7u][dc6]) = __byte_perm(o23a, o23b, 0x7632u);
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 2u && sets > 0u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
            const unsigned int sk_a = 4u * kk, sk_b = 2u * kk;
            unsigned int b[4][2], sfb[4];
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int mp = lane >> 3;
                const unsigned int nl = wn * 32u + (2u * h + (mp >> 1)) * 8u + (lane & 7u);
                w4_ldsm_x4(&sm.w_mat[nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)],
                           b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
            }
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                const unsigned int nc = wn * 32u + j * 8u + g;
                sfb[j] = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(sm.ws[buf][sk_b][nc], sm.ws[buf][sk_b + 1u][nc]);
            }
            #pragma unroll
            for (unsigned int mt = 0u; mt < 4u; ++mt) {
                if (mt < sets) {
                    const unsigned int ra = wm * 64u + mt * 16u + g;
                    const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                    unsigned int a0, a1, a2, a3;
                    w4_ldsm_x4(&sm.a[buf][rl][16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra + 8u * (t & 1u)][sk_a]);
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j) {
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    // Full 128-row x 128-col BF16 epilogue staged ONCE in sm.a (32,768 B, zero split-half!) -> 256B st.global.cs!
    __nv_bfloat16* ep_y = reinterpret_cast<__nv_bfloat16*>(&sm.a[0][0][0]);
    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        const unsigned int lr0 = wm * 64u + mt * 16u + g, lr1 = lr0 + 8u;
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            const unsigned int col = wn * 32u + j * 8u + 2u * t;
            if (lr0 < count)
                *reinterpret_cast<__nv_bfloat162*>(ep_y + lr0 * 128u + col) =
                    __floats2bfloat162_rn(acc[mt * 4u + j][0] * (1.f / 2048.f), acc[mt * 4u + j][1] * (1.f / 2048.f));
            if (lr1 < count)
                *reinterpret_cast<__nv_bfloat162*>(ep_y + lr1 * 128u + col) =
                    __floats2bfloat162_rn(acc[mt * 4u + j][2] * (1.f / 2048.f), acc[mt * 4u + j][3] * (1.f / 2048.f));
        }
    }
    __syncthreads();
    const unsigned int total_u4 = count * 16u;
    for (unsigned int idx = tid; idx < total_u4; idx += 256u) {
        const unsigned int lr = idx >> 4;
        const unsigned int c8 = (idx & 15u) * 8u;
        const unsigned int out_row = (unsigned int)order[lr];
        const uint4 v = *reinterpret_cast<const uint4*>(ep_y + lr * 128u + c8);
        void* dst = y + (size_t)out_row * N + base + c8;
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

// 16-warp (512t, 1 CTA/SM, 92,672 B dynamic SMEM <= 99 KB SM121) BM=128, BN=256, BK=128, A-resident
// W4A4 routed expert up projection:
//   - Loads ENTIRE K=768 x 128-row activations ONCE for ALL 4,096 N-columns (NP=16, grid.x=1)!
//   - 2x higher B-weight arithmetic intensity than up_ares16 (4 mt tiles per warp vs 2)!
//   - Epilogue overlaps np+1's s=0 B load into sm.b[0] while staging 128x128B ep_p in sm.b[1].
// Grid: (N / 4096, max_tiles(m), 1) = (1, tiles, 1), Block: (512, 1, 1), Dynamic SMEM: 92,672 B.
template <bool S_TILED = false>
__device__ __forceinline__ void nano_w4a4_up_bm128_bn256_impl(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    unsigned char* __restrict__ out_buf,
    unsigned int m,
    unsigned int N,
    unsigned int K
) {
    struct UpBM128BN256Smem {
        unsigned char a[128][384];      // 49,152 B (6 stages x 64B, XOR swizzled per 64B chunk)
        unsigned char as[128][48];      //  6,144 B (6 stages x 8B)
        unsigned char b[2][256][64];    // 32,768 B (ping-pong BN=256 x BK=128; b[1] overlays ep_p[128][128])
        unsigned char bs[2][256][4];    //  2,048 B (ping-pong BN=256 x 4 UE8M0 scales)
        unsigned char ep_s[128][16];    //  2,048 B (128 rows x 16 FP8 scales)
        int tok[128];                   //    512 B
    };
    static_assert(sizeof(UpBM128BN256Smem) == 92672u, "fits 99 KB SM121 dynamic SMEM");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<UpBM128BN256Smem*>(dyn_smem);
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u;
    const unsigned int wm = warp & 1u, wn = warp >> 1;
    const unsigned int wn_hi = wn >> 2, wn_lo = wn & 3u;
    if (tid < 128u) {
        sm.tok[tid] = (tid < count) ? (order[tid] / 10) : 0;
    }
    __syncthreads();

    const unsigned int NP = 16u;
    const unsigned int n_base0 = blockIdx.x * (NP * 256u);
    const unsigned int kh = 384u, ks_a = 48u, ks_b = 24u;
    const unsigned char* ew_exp = w_codes + (size_t)expert * N * kh;
    const unsigned char* es_exp = w_sf + (size_t)expert * N * ks_b;

    auto issue_b = [&](unsigned int base, unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned char* ew = ew_exp + (size_t)base * kh + s * 64u;
        #pragma unroll
        for (unsigned int i = tid; i < 256u * 4u; i += 512u) {
            const unsigned int col = i >> 2, j = i & 3u;
            w4_cp16(&sm.b[buf][col][16u * w4_swz(col, j)], ew + (size_t)col * kh + 16u * j, true);
        }
        if constexpr (S_TILED) {
            if (tid < 64u) {
                const unsigned int half = tid >> 5;
                const unsigned int ln = tid & 31u;
                const unsigned char* es = es_exp + (size_t)((base >> 7) + half) * 3072u + (size_t)s * 512u;
                w4_cp16(&sm.bs[buf][tid * 4u][0], es + ln * 16u, true);
            }
        } else {
            const unsigned char* es = es_exp + (size_t)base * ks_b + s * 4u;
            if (tid < 256u) {
                w4_cps<4>(&sm.bs[buf][tid][0], es + (size_t)tid * ks_b, true);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    // Load ENTIRE K=768 activations ONCE across all 512 threads + first B stage in parallel!
    #pragma unroll
    for (unsigned int i = tid; i < 128u * 24u; i += 512u) {
        const unsigned int r = i / 24u, c24 = i % 24u;
        const unsigned int st = c24 >> 2, j = c24 & 3u;
        const bool valid = r < count;
        const unsigned char* src = x_codes + (size_t)(valid ? sm.tok[r] : 0) * kh + (c24 << 4);
        w4_cp16(&sm.a[r][st * 64u + 16u * w4_swz(r, j)], src, valid);
    }
    #pragma unroll
    for (unsigned int i = tid; i < 128u * 6u; i += 512u) {
        const unsigned int r = i / 6u, st = i % 6u;
        const bool valid = r < count;
        w4_cps<8>(&sm.as[r][st * 8u], x_sf + (size_t)(valid ? sm.tok[r] : 0) * ks_a + st * 8u, valid);
    }
    asm volatile("cp.async.commit_group;");
    issue_b(n_base0, 0u, 0u);

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);
    unsigned char* packed = out_buf;
    unsigned char* scale = packed + (size_t)m * 10u * (N >> 1);

    #pragma unroll 1
    for (unsigned int np = 0u; np < NP; ++np) {
        const unsigned int base = n_base0 + np * 256u;
        if (base >= N) break;
        float acc[16][4];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

        #pragma unroll
        for (unsigned int s = 0u; s < 6u; ++s) {
            const unsigned int buf = s & 1u;
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (s + 1u < 6u) {
                issue_b(base, s + 1u, buf ^ 1u);
            } else if (np + 1u < NP && base + 256u < N) {
                issue_b(base + 256u, 0u, 0u);
            }
            const unsigned int a_off = s * 64u;
            const unsigned int as_off = s * 8u;
            #pragma unroll
            for (unsigned int kk = 0u; kk < 2u && sets > 0u; ++kk) {
                const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
                const unsigned int sk_a = as_off + 4u * kk, sk_b = 2u * kk;
                unsigned int b[4][2], sfb[4];
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    const unsigned int mp = lane >> 3;
                    const unsigned int nl = (wn_hi * 16u + w4_nt(wn_lo, 2u * h + (mp >> 1))) * 8u + (lane & 7u);
                    w4_ldsm_x4(&sm.b[buf][nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)],
                               b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
                }
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    const unsigned int nc = (wn_hi * 16u + w4_nt(wn_lo, j)) * 8u + q;
                    sfb[j] = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(sm.bs[buf][nc][sk_b], sm.bs[buf][nc][sk_b + 1u]);
                }
                #pragma unroll
                for (unsigned int mt = 0u; mt < 4u; ++mt) {
                    if (mt < sets) {
                        const unsigned int ra = wm * 64u + mt * 16u + q;
                        const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                        unsigned int a0, a1, a2, a3;
                        w4_ldsm_x4(&sm.a[rl][a_off + 16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                        const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.as[ra + 8u * (c & 1u)][sk_a]);
                        #pragma unroll
                        for (unsigned int j = 0u; j < 4u; ++j) {
                            w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        unsigned char* ep_p = &sm.b[1][0][0]; // 128 rows x 128 B = 16,384 B (disjoint from b[0] prefetch!)
        #pragma unroll
        for (int band = 0; band < 2; ++band) {
            const unsigned int grp_l = wn_hi * 8u + 4u * band + wn_lo;
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if ((unsigned int)mt < sets) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float v[4], amax = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sq = nano_w4a8::sq_relu_bf16(
                                acc[4 * mt + 2 * band + (j >> 1)][h * 2 + (j & 1)] * (1.f / 2048.f));
                            v[j] = sq;
                            amax = fmaxf(amax, sq);
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        const float raw = fminf(amax * (8.0f / 6.0f), 448.0f);
                        const unsigned char sb = (unsigned char)__nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
                        const float dec = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb));
                        float rcp_dec;
                        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp_dec) : "f"(dec));
                        const float inv = (sb == 0u) ? 0.0f : (8.0f * rcp_dec);
                        const unsigned int p0 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                            make_float2(v[0] * inv, v[1] * inv), __NV_E2M1, cudaRoundNearest);
                        const unsigned int p1 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                            make_float2(v[2] * inv, v[3] * inv), __NV_E2M1, cudaRoundNearest);
                        const unsigned int mine = p0 | (p1 << 16);
                        const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                        const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                        const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                        if (c == 0u && lr < count) {
                            *reinterpret_cast<uint2*>(ep_p + lr * 128u + grp_l * 8u) = make_uint2(
                                (pair & 0xFFFFu) | (other << 16),
                                (pair >> 16) | (other & 0xFFFF0000u));
                            sm.ep_s[lr][grp_l] = sb;
                        }
                    }
                }
            }
        }
        __syncthreads();
        const unsigned int total_u4 = count * 8u;
        for (unsigned int idx = tid; idx < total_u4; idx += 512u) {
            const unsigned int lr = idx >> 3;
            const unsigned int c16 = (idx & 7u) * 16u;
            const uint4 v = *reinterpret_cast<const uint4*>(ep_p + lr * 128u + c16);
            void* dst = packed + (size_t)(start + lr) * (N >> 1) + (base >> 1) + c16;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
        if (tid < count) {
            const uint4 sv = *reinterpret_cast<const uint4*>(&sm.ep_s[tid][0]);
            void* dst = scale + (size_t)(start + tid) * (N >> 4) + (base >> 4);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w));
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_up_bm128_bn256(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    unsigned char* __restrict__ out_buf,
    unsigned int m,
    unsigned int N,
    unsigned int K
) {
    nano_w4a4_up_bm128_bn256_impl<false>(x_codes, x_sf, w_codes, w_sf, meta, out_buf, m, N, K);
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_up_bm128_bn256_st(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_codes,
    const unsigned char* __restrict__ w_sf,
    const int* __restrict__ meta,
    unsigned char* __restrict__ out_buf,
    unsigned int m,
    unsigned int N,
    unsigned int K
) {
    nano_w4a4_up_bm128_bn256_impl<true>(x_codes, x_sf, w_codes, w_sf, meta, out_buf, m, N, K);
}

// 16-warp (512t, 1 CTA/SM, 86,016 B dynamic SMEM <= 99 KB SM121) BM=128, BN=256, BK=128
// W4A4 routed expert down projection:
//   - Doubles BN (128 -> 256): halves grid.x (6 -> 3), cutting mid_codes DRAM reads 2x!
//   - Double-buffered w_mat[2][256][64] + 512-thread parallel SWAR+PRMT nibble transpose.
//   - RED=false: full 128x256 BF16 epilogue staged once in sm.w+sm.w_mat -> 512B st.global.cs into t(10).
//   - RED=true: multiplies by router_mix[order[lr]] and issues coalesced 128B red.global.add.noftz.bf16x2
//     directly into zeroed [m, 768] BF16 accumulator, eliminating 18.1 GB t(10) scatter writes + 10x combine reads!
// Grid: (N / 256, max_tiles(m), 1) = (3, tiles, 1), Block: (512, 1, 1), Dynamic SMEM: 86,016 B.
template <bool RED>
__device__ __forceinline__ void nano_w4a4_down_col_bn256_impl(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    const int* __restrict__ meta,
    const float* __restrict__ router_mix,
    __nv_bfloat16* __restrict__ y,
    unsigned int N,
    unsigned int K
) {
    using namespace nano_w4a8;
    struct DownColBN256Smem {
        unsigned char a[2][128][64];     // 16,384 B (ping-pong K=128 NVFP4 activations)
        unsigned char w[2][128][128];    // 32,768 B (ping-pong K=128 x 256 N col-major weights)
        unsigned char w_mat[2][256][64]; // 32,768 B (ping-pong transposed 256 N x 128 K)
        unsigned char as[2][128][8];     //  2,048 B (ping-pong K=128 activation E4M3 scales)
        unsigned char ws[2][4][256];     //  2,048 B (ping-pong K=128 weight UE8M0 scales)
    };
    static_assert(sizeof(DownColBN256Smem) == 86016u, "fits 99 KB SM121 dynamic SMEM");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start = (unsigned int)desc[1];
    const unsigned int count = (unsigned int)desc[2];
    const int* order = meta + 516 + 3 * gridDim.y + start;

    extern __shared__ __align__(16) unsigned char down_bn256_smem[];
    auto& sm = *reinterpret_cast<DownColBN256Smem*>(down_bn256_smem);
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int base = blockIdx.x * 256u;
    const unsigned int steps = K >> 7; // K / 128 = 32 iterations
    const unsigned int nh = N >> 1;
    const unsigned int kh = K >> 1;
    const unsigned int ks_a = K >> 4;
    const unsigned int ks_b = K >> 5;

    const unsigned char* ew = w_col + (size_t)expert * K * nh + (base >> 1);
    const unsigned char* es = s_col + (size_t)expert * ks_b * N + base;

    auto issue = [&](unsigned int u) __attribute__((always_inline)) {
        const unsigned int buf = u & 1u;
        const unsigned int k0 = u << 7;
        #pragma unroll
        for (unsigned int i = tid; i < 128u * 8u; i += 512u) {
            const unsigned int kk = i >> 3, c16 = i & 7u;
            const unsigned int swz = (c16 ^ ((kk >> 2) & 7u)) * 16u;
            cp16_cg((unsigned int)__cvta_generic_to_shared(&sm.w[buf][kk][swz]),
                    ew + (size_t)(k0 + kk) * nh + c16 * 16u, true);
        }
        {
            const unsigned int r = tid >> 2, j = tid & 3u;
            const bool valid = r < count;
            cp16_cg((unsigned int)__cvta_generic_to_shared(&sm.a[buf][r][16u * w4_swz(r, j)]),
                    x_codes + (size_t)(start + (valid ? r : 0u)) * kh + (k0 >> 1) + j * 16u, valid);
        }
        if (tid < 128u) {
            const bool valid = tid < count;
            cp8_pred((unsigned int)__cvta_generic_to_shared(&sm.as[buf][tid][0]),
                     x_sf + (size_t)(start + (valid ? tid : 0u)) * ks_a + u * 8u, valid);
        } else if (tid < 192u) {
            const unsigned int sidx = tid - 128u;
            const unsigned int k4 = sidx >> 4, n16 = sidx & 15u;
            const unsigned int s_row = (u << 2) + k4;
            cp16_ca((unsigned int)__cvta_generic_to_shared(&sm.ws[buf][k4][n16 * 16u]),
                    es + (size_t)s_row * N + n16 * 16u, s_row < ks_b);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const unsigned int here = (count > wm * 64u) ? (count - wm * 64u) : 0u;
    const unsigned int sets = min((here + 15u) >> 4, 4u);
    const unsigned int n_blk = tid >> 4, k_blk = tid & 15u; // 32 N-blocks x 16 K-blocks (8x8 nibbles each)
    const unsigned int n0 = n_blk * 8u, kk_base = k_blk * 8u;
    const unsigned int c16_dst = k_blk >> 2;
    const unsigned int in_chunk = (k_blk & 3u) * 4u;
    const unsigned int col_swz0 = (((n_blk >> 2) ^ ((kk_base >> 2) & 7u)) << 4) | ((n_blk & 3u) << 2);
    const unsigned int col_swz1 = (((n_blk >> 2) ^ (((kk_base + 4u) >> 2) & 7u)) << 4) | ((n_blk & 3u) << 2);
    const unsigned int dc0 = (w4_swz(n0 + 0u, c16_dst) << 4) | in_chunk;
    const unsigned int dc2 = (w4_swz(n0 + 2u, c16_dst) << 4) | in_chunk;
    const unsigned int dc4 = (w4_swz(n0 + 4u, c16_dst) << 4) | in_chunk;
    const unsigned int dc6 = (w4_swz(n0 + 6u, c16_dst) << 4) | in_chunk;

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

    issue(0u);
    for (unsigned int u = 0u; u < steps; ++u) {
        const unsigned int buf = u & 1u;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (u + 1u < steps) issue(u + 1u);

        {
            const unsigned int r0 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 0u][col_swz0]);
            const unsigned int r1 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 1u][col_swz0]);
            const unsigned int r2 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 2u][col_swz0]);
            const unsigned int r3 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 3u][col_swz0]);
            const unsigned int r4 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 4u][col_swz1]);
            const unsigned int r5 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 5u][col_swz1]);
            const unsigned int r6 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 6u][col_swz1]);
            const unsigned int r7 = *reinterpret_cast<const unsigned int*>(&sm.w[buf][kk_base + 7u][col_swz1]);

            const unsigned int lo01 = (r0 & 0x0F0F0F0Fu) | ((r1 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi01 = ((r0 >> 4) & 0x0F0F0F0Fu) | (r1 & 0xF0F0F0F0u);
            const unsigned int lo23 = (r2 & 0x0F0F0F0Fu) | ((r3 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi23 = ((r2 >> 4) & 0x0F0F0F0Fu) | (r3 & 0xF0F0F0F0u);
            const unsigned int lo45 = (r4 & 0x0F0F0F0Fu) | ((r5 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi45 = ((r4 >> 4) & 0x0F0F0F0Fu) | (r5 & 0xF0F0F0F0u);
            const unsigned int lo67 = (r6 & 0x0F0F0F0Fu) | ((r7 & 0x0F0F0F0Fu) << 4);
            const unsigned int hi67 = ((r6 >> 4) & 0x0F0F0F0Fu) | (r7 & 0xF0F0F0F0u);

            const unsigned int e01a = __byte_perm(lo01, lo23, 0x5140u);
            const unsigned int e01b = __byte_perm(lo45, lo67, 0x5140u);
            const unsigned int e23a = __byte_perm(lo01, lo23, 0x7362u);
            const unsigned int e23b = __byte_perm(lo45, lo67, 0x7362u);
            const unsigned int o01a = __byte_perm(hi01, hi23, 0x5140u);
            const unsigned int o01b = __byte_perm(hi45, hi67, 0x5140u);
            const unsigned int o23a = __byte_perm(hi01, hi23, 0x7362u);
            const unsigned int o23b = __byte_perm(hi45, hi67, 0x7362u);

            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 0u][dc0]) = __byte_perm(e01a, e01b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 1u][dc0]) = __byte_perm(o01a, o01b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 2u][dc2]) = __byte_perm(e01a, e01b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 3u][dc2]) = __byte_perm(o01a, o01b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 4u][dc4]) = __byte_perm(e23a, e23b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 5u][dc4]) = __byte_perm(o23a, o23b, 0x5410u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 6u][dc6]) = __byte_perm(e23a, e23b, 0x7632u);
            *reinterpret_cast<unsigned int*>(&sm.w_mat[buf][n0 + 7u][dc6]) = __byte_perm(o23a, o23b, 0x7632u);
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 2u && sets > 0u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
            const unsigned int sk_a = 4u * kk, sk_b = 2u * kk;
            unsigned int b[4][2], sfb[4];
            #pragma unroll
            for (unsigned int h = 0u; h < 2u; ++h) {
                const unsigned int mp = lane >> 3;
                const unsigned int nl = wn * 32u + (2u * h + (mp >> 1)) * 8u + (lane & 7u);
                w4_ldsm_x4(&sm.w_mat[buf][nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)],
                           b[2u * h][0], b[2u * h][1], b[2u * h + 1u][0], b[2u * h + 1u][1]);
            }
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                const unsigned int nc = wn * 32u + j * 8u + g;
                sfb[j] = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(sm.ws[buf][sk_b][nc], sm.ws[buf][sk_b + 1u][nc]);
            }
            #pragma unroll
            for (unsigned int mt = 0u; mt < 4u; ++mt) {
                if (mt < sets) {
                    const unsigned int ra = wm * 64u + mt * 16u + g;
                    const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                    unsigned int a0, a1, a2, a3;
                    w4_ldsm_x4(&sm.a[buf][rl][16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.as[buf][ra + 8u * (t & 1u)][sk_a]);
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j) {
                        w4_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    // Stage router_mix & token IDs in dead sm.as when RED=true.
    float* s_rw = reinterpret_cast<float*>(&sm.as[0][0][0]);
    unsigned int* s_rtok = reinterpret_cast<unsigned int*>(&sm.as[1][0][0]);
    if constexpr (RED) {
        if (tid < count) {
            const unsigned int slot = (unsigned int)order[tid];
            s_rtok[tid] = slot / 10u;
            s_rw[tid] = router_mix[slot] * (1.f / 2048.f);
        }
        __syncthreads();
    }

    // Full 128-row x 256-col BF16 epilogue staged ONCE in sm.w + sm.w_mat (65,536 B).
    __nv_bfloat16* ep_y = reinterpret_cast<__nv_bfloat16*>(&sm.w[0][0][0]);
    #pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
        const unsigned int lr0 = wm * 64u + mt * 16u + g, lr1 = lr0 + 8u;
        const float sc0 = RED ? ((lr0 < count) ? s_rw[lr0] : 0.f) : (1.f / 2048.f);
        const float sc1 = RED ? ((lr1 < count) ? s_rw[lr1] : 0.f) : (1.f / 2048.f);
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            const unsigned int col = wn * 32u + j * 8u + 2u * t;
            if (lr0 < count)
                *reinterpret_cast<__nv_bfloat162*>(ep_y + lr0 * 256u + col) =
                    __floats2bfloat162_rn(acc[mt * 4u + j][0] * sc0, acc[mt * 4u + j][1] * sc0);
            if (lr1 < count)
                *reinterpret_cast<__nv_bfloat162*>(ep_y + lr1 * 256u + col) =
                    __floats2bfloat162_rn(acc[mt * 4u + j][2] * sc1, acc[mt * 4u + j][3] * sc1);
        }
    }
    __syncthreads();
    if constexpr (RED) {
        const unsigned int total_u4 = count * 32u;
        for (unsigned int idx = tid; idx < total_u4; idx += 512u) {
            const unsigned int lr = idx >> 5;
            const unsigned int c8 = (idx & 31u) * 8u;
            const unsigned int tok = s_rtok[lr];
            const uint4 v = *reinterpret_cast<const uint4*>(ep_y + lr * 256u + c8);
            void* dst = y + (size_t)tok * N + base + c8;
            asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    } else {
        const unsigned int total_u4 = count * 32u;
        for (unsigned int idx = tid; idx < total_u4; idx += 512u) {
            const unsigned int lr = idx >> 5;
            const unsigned int c8 = (idx & 31u) * 8u;
            const unsigned int out_row = (unsigned int)order[lr];
            const uint4 v = *reinterpret_cast<const uint4*>(ep_y + lr * 256u + c8);
            void* dst = y + (size_t)out_row * N + base + c8;
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_down_col_bn256(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    const int* __restrict__ meta,
    __nv_bfloat16* __restrict__ y,
    unsigned int N,
    unsigned int K
) {
    nano_w4a4_down_col_bn256_impl<false>(x_codes, x_sf, w_col, s_col, meta, nullptr, y, N, K);
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_down_col_bn256_red(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    const int* __restrict__ meta,
    const float* __restrict__ router_mix,
    __nv_bfloat16* __restrict__ y_acc,
    unsigned int N,
    unsigned int K
) {
    nano_w4a4_down_col_bn256_impl<true>(x_codes, x_sf, w_col, s_col, meta, router_mix, y_acc, N, K);
}

// ── Fused In-SMEM W4A4 MoE Prefill (W1 -> ReLU^2 -> NVFP4 -> W2 -> router_mix BF16 red.add) ──
// Eliminates ALL 42-84 GB of intermediate mid_codes + mid_sf DRAM round-trip traffic on 32K prefill!
// Keeps input x_codes[BM][384] resident in SMEM once, streams 32 chunks of 128 intermediate channels
// directly through SMEM mid_q[BM][64] + mid_s[BM][8] into W2 (3 sub-tiles x 256 N = 768 out cols)
// with zero-bubble cp.async overlap between W1 and W2 stages!
// Grid: (128 / BM, max_tiles(m), 1), Block: (512, 1, 1).
// Dynamic SMEM: BM=32 -> 67,584 B; BM=64 -> 83,968 B (both <= 99 KB SM121 limit).
template <unsigned int BM, bool S_TILED>
__device__ __forceinline__ void nano_w4a4_moe_fused_red_impl(
    const unsigned char* __restrict__ x_codes,
    const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w1_codes,
    const unsigned char* __restrict__ w1_sf,
    const unsigned char* __restrict__ w2_col,
    const unsigned char* __restrict__ s2_col,
    const int* __restrict__ meta,
    const float* __restrict__ router_mix,
    __nv_bfloat16* __restrict__ y_acc
) {
    using namespace nano_w4a8;
    constexpr unsigned int WM_CNT = BM / 16u;       // 2 (BM=32) or 4 (BM=64)
    constexpr unsigned int WN_CNT = 16u / WM_CNT;   // 8 (BM=32) or 4 (BM=64)
    constexpr unsigned int NT1 = 16u / WN_CNT;      // 2 (BM=32) or 4 (BM=64) N-tiles of 8 for W1
    constexpr unsigned int NT2_SUB = 32u / WN_CNT;  // 4 (BM=32) or 8 (BM=64) N-tiles of 8 per 256-col W2 sub-tile

    struct FusedMoeSmem {
        unsigned char a_in[BM][384];         // K=768 NVFP4 input activations (6 stages x 64B, XOR swizzled)
        unsigned char as_in[BM][48];         // K=768 E4M3 scales (6 stages x 8B)
        unsigned char mid_q[BM][64];         // K_mid=128 NVFP4 intermediate (XOR swizzled for w4_ldsm_x4)
        unsigned char mid_s[BM][8];          // K_mid=128 E4M3 scales
        unsigned char w2_raw0[128][128];     // 16,384 B (W2 buf 0; contiguous with u_raw for 32 KB ep_y)
        union {
            unsigned char w2_raw1[128][128]; // 16,384 B (W2 buf 1)
            unsigned char w1_b[2][128][64];  // 16,384 B (ping-pong W1 BN=128 x BK=128)
        } u_raw;
        unsigned char w2_mat[256][64];       // 16,384 B (transposed 256 N x 128 K W2)
        unsigned char w2_s0[4][256];         //  1,024 B (W2 scales buf 0)
        union {
            unsigned char w2_s1[4][256];     //  1,024 B (W2 scales buf 1)
            unsigned char w1_bs[2][128][4];  //  1,024 B (ping-pong W1 UE8M0 scales)
        } u_s;
        unsigned int tok[BM];
        float rw[BM];
    };
    static_assert(sizeof(FusedMoeSmem) == (BM == 32u ? 67584u : 83968u), "FusedMoeSmem size check");

    const unsigned int tile = blockIdx.y;
    if (tile >= (unsigned int)meta[512]) return;
    const int* desc = meta + 516 + tile * 3;
    const unsigned int expert = (unsigned int)desc[0];
    const unsigned int start0 = (unsigned int)desc[1];
    const unsigned int count0 = (unsigned int)desc[2];
    const unsigned int row_off = blockIdx.x * BM;
    if (row_off >= count0) return;
    const unsigned int count = min(BM, count0 - row_off);
    const unsigned int start = start0 + row_off;
    const int* order = meta + 516 + 3 * gridDim.y + start;

    extern __shared__ __align__(16) unsigned char fused_moe_smem[];
    auto& sm = *reinterpret_cast<FusedMoeSmem*>(fused_moe_smem);
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u;
    const unsigned int wm = warp % WM_CNT;
    const unsigned int wn = warp / WM_CNT;
    const bool active_m = (wm * 16u < count);

    if (tid < BM) {
        if (tid < count) {
            const unsigned int slot = (unsigned int)order[tid];
            sm.tok[tid] = slot / 10u;
            sm.rw[tid] = router_mix[slot] * (1.f / 2048.f);
        } else {
            sm.tok[tid] = 0u;
            sm.rw[tid] = 0.f;
        }
    }
    __syncthreads();

    const unsigned char* ew1_exp = w1_codes + (size_t)expert * (4096u * 384u);
    const unsigned char* es1_exp = w1_sf + (size_t)expert * (4096u * 24u);
    const unsigned char* ew2_exp = w2_col + (size_t)expert * (4096u * 384u);
    const unsigned char* es2_exp = s2_col + (size_t)expert * (128u * 768u);

    auto issue_w1 = [&](unsigned int ch, unsigned int s, unsigned int buf) __attribute__((always_inline)) {
        const unsigned int base = ch * 128u;
        const unsigned char* ew = ew1_exp + (size_t)base * 384u + s * 64u;
        const unsigned int col = tid >> 2, j = tid & 3u;
        w4_cp16(&sm.u_raw.w1_b[buf][col][16u * w4_swz(col, j)], ew + (size_t)col * 384u + 16u * j, true);
        if constexpr (S_TILED) {
            if (tid < 32u) {
                const unsigned char* es = es1_exp + (size_t)(base >> 7) * 3072u + (size_t)s * 512u;
                w4_cp16(&sm.u_s.w1_bs[buf][tid * 4u][0], es + tid * 16u, true);
            }
        } else {
            if (tid < 128u) {
                const unsigned char* es = es1_exp + (size_t)base * 24u + s * 4u;
                w4_cps<4>(&sm.u_s.w1_bs[buf][tid][0], es + (size_t)tid * 24u, true);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    auto issue_w2 = [&](unsigned int ch, unsigned int nb) __attribute__((always_inline)) {
        const unsigned int k0 = ch * 128u;
        const unsigned int n_base = nb * 256u;
        const unsigned int buf = nb & 1u;
        const unsigned char* ew = ew2_exp + (size_t)k0 * 384u + (n_base >> 1);
        const unsigned char* es = es2_exp + (size_t)(ch * 4u) * 768u + n_base;
        unsigned char (*dst_w)[128] = (buf == 0u) ? sm.w2_raw0 : sm.u_raw.w2_raw1;
        unsigned char (*dst_s)[256] = (buf == 0u) ? sm.w2_s0 : sm.u_s.w2_s1;
        #pragma unroll
        for (unsigned int i = tid; i < 128u * 8u; i += 512u) {
            const unsigned int kk = i >> 3, c16 = i & 7u;
            const unsigned int swz = (c16 ^ ((kk >> 2) & 7u)) * 16u;
            cp16_cg((unsigned int)__cvta_generic_to_shared(&dst_w[kk][swz]),
                    ew + (size_t)kk * 384u + c16 * 16u, true);
        }
        if (tid < 64u) {
            const unsigned int k4 = tid >> 4, n16 = tid & 15u;
            cp16_ca((unsigned int)__cvta_generic_to_shared(&dst_s[k4][n16 * 16u]),
                    es + (size_t)k4 * 768u + n16 * 16u, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    // Load ENTIRE K=768 input activations ONCE for all 32 intermediate chunks + prefetch chunk 0 W1 stage 0!
    #pragma unroll
    for (unsigned int i = tid; i < BM * 24u; i += 512u) {
        const unsigned int r = i / 24u, c24 = i % 24u;
        const unsigned int st = c24 >> 2, j = c24 & 3u;
        const bool valid = r < count;
        const unsigned char* src = x_codes + (size_t)(valid ? sm.tok[r] : 0u) * 384u + (c24 << 4);
        w4_cp16(&sm.a_in[r][st * 64u + 16u * w4_swz(r, j)], src, valid);
    }
    #pragma unroll
    for (unsigned int i = tid; i < BM * 6u; i += 512u) {
        const unsigned int r = i / 6u, st = i % 6u;
        const bool valid = r < count;
        w4_cps<8>(&sm.as_in[r][st * 8u], x_sf + (size_t)(valid ? sm.tok[r] : 0u) * 48u + st * 8u, valid);
    }
    asm volatile("cp.async.commit_group;");
    issue_w1(0u, 0u, 0u);

    // Precompute W2 SWAR + PRMT nibble transpose indices (identical to nano_w4a4_down_col_bn256_impl).
    const unsigned int n_blk = tid >> 4, k_blk = tid & 15u;
    const unsigned int n0 = n_blk * 8u, kk_base = k_blk * 8u;
    const unsigned int c16_dst = k_blk >> 2;
    const unsigned int in_chunk = (k_blk & 3u) * 4u;
    const unsigned int col_swz0 = (((n_blk >> 2) ^ ((kk_base >> 2) & 7u)) << 4) | ((n_blk & 3u) << 2);
    const unsigned int col_swz1 = (((n_blk >> 2) ^ (((kk_base + 4u) >> 2) & 7u)) << 4) | ((n_blk & 3u) << 2);
    const unsigned int dc0 = (w4_swz(n0 + 0u, c16_dst) << 4) | in_chunk;
    const unsigned int dc2 = (w4_swz(n0 + 2u, c16_dst) << 4) | in_chunk;
    const unsigned int dc4 = (w4_swz(n0 + 4u, c16_dst) << 4) | in_chunk;
    const unsigned int dc6 = (w4_swz(n0 + 6u, c16_dst) << 4) | in_chunk;

    const unsigned int ra = wm * 16u + q;
    const unsigned int rl = wm * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);

    float acc_down[3u * NT2_SUB][4];
    #pragma unroll
    for (unsigned int i = 0u; i < 3u * NT2_SUB; ++i)
        acc_down[i][0] = acc_down[i][1] = acc_down[i][2] = acc_down[i][3] = 0.f;

    #pragma unroll 1
    for (unsigned int ch = 0u; ch < 32u; ++ch) {
        // ── Phase 1: W1 [BM, 768] x [128, 768]^T -> acc_w1 ──
        float acc_w1[NT1][4];
        #pragma unroll
        for (unsigned int j = 0u; j < NT1; ++j)
            acc_w1[j][0] = acc_w1[j][1] = acc_w1[j][2] = acc_w1[j][3] = 0.f;

        #pragma unroll
        for (unsigned int s = 0u; s < 6u; ++s) {
            const unsigned int buf = s & 1u;
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (s + 1u < 6u) {
                issue_w1(ch, s + 1u, buf ^ 1u);
            } else {
                issue_w2(ch, 0u);
            }
            if (active_m) {
                const unsigned int a_off = s * 64u;
                const unsigned int as_off = s * 8u;
                #pragma unroll
                for (unsigned int kk = 0u; kk < 2u; ++kk) {
                    const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
                    const unsigned int sk_a = as_off + 4u * kk, sk_b = 2u * kk;
                    unsigned int a0, a1, a2, a3;
                    w4_ldsm_x4(&sm.a_in[rl][a_off + 16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.as_in[ra + 8u * (c & 1u)][sk_a]);
                    #pragma unroll
                    for (unsigned int h = 0u; h < NT1 / 2u; ++h) {
                        const unsigned int mp = lane >> 3;
                        const unsigned int nl = wn * (NT1 * 8u) + (2u * h + (mp >> 1)) * 8u + (lane & 7u);
                        unsigned int b00, b01, b10, b11;
                        w4_ldsm_x4(&sm.u_raw.w1_b[buf][nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)], b00, b01, b10, b11);
                        const unsigned int nc0 = wn * (NT1 * 8u) + (2u * h) * 8u + q;
                        const unsigned int nc1 = nc0 + 8u;
                        const unsigned int sfb0 = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(
                            sm.u_s.w1_bs[buf][nc0][sk_b], sm.u_s.w1_bs[buf][nc0][sk_b + 1u]);
                        const unsigned int sfb1 = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(
                            sm.u_s.w1_bs[buf][nc1][sk_b], sm.u_s.w1_bs[buf][nc1][sk_b + 1u]);
                        w4_mma(acc_w1[2u * h],      a0, a1, a2, a3, b00, b01, sfa, sfb0);
                        w4_mma(acc_w1[2u * h + 1u], a0, a1, a2, a3, b10, b11, sfa, sfb1);
                    }
                }
            }
        }

        // ── Fused ReLU^2 -> NVFP4 quantization directly into XOR-swizzled sm.mid_q[BM][64] & sm.mid_s[BM][8] ──
        if (active_m) {
            #pragma unroll
            for (unsigned int g_idx = 0u; g_idx < NT1 / 2u; ++g_idx) {
                const unsigned int grp_l = wn * (NT1 / 2u) + g_idx;
                #pragma unroll
                for (unsigned int h = 0u; h < 2u; ++h) {
                    float v[4], amax = 0.0f;
                    #pragma unroll
                    for (unsigned int j = 0u; j < 4u; ++j) {
                        const float sq = nano_w4a8::sq_relu_bf16(
                            acc_w1[2u * g_idx + (j >> 1)][h * 2u + (j & 1u)] * (1.f / 2048.f));
                        v[j] = sq;
                        amax = fmaxf(amax, sq);
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const float raw = fminf(amax * (8.0f / 6.0f), 448.0f);
                    const unsigned char sb = (unsigned char)__nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
                    const float dec = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sb));
                    float rcp_dec;
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp_dec) : "f"(dec));
                    const float inv = (sb == 0u) ? 0.0f : (8.0f * rcp_dec);
                    const unsigned int p0 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(v[0] * inv, v[1] * inv), __NV_E2M1, cudaRoundNearest);
                    const unsigned int p1 = (sb == 0u) ? 0u : (unsigned int)__nv_cvt_float2_to_fp4x2(
                        make_float2(v[2] * inv, v[3] * inv), __NV_E2M1, cudaRoundNearest);
                    const unsigned int mine = p0 | (p1 << 16);
                    const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                    const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                    const unsigned int lr = wm * 16u + q + 8u * h;
                    if (c == 0u) {
                        const unsigned int dst_off = 16u * w4_swz(lr, grp_l >> 1) + 8u * (grp_l & 1u);
                        if (lr < count) {
                            *reinterpret_cast<uint2*>(&sm.mid_q[lr][dst_off]) = make_uint2(
                                (pair & 0xFFFFu) | (other << 16),
                                (pair >> 16) | (other & 0xFFFF0000u));
                            sm.mid_s[lr][grp_l] = sb;
                        } else {
                            *reinterpret_cast<uint2*>(&sm.mid_q[lr][dst_off]) = make_uint2(0u, 0u);
                            sm.mid_s[lr][grp_l] = 0u;
                        }
                    }
                }
            }
        }

        // ── Phase 2: W2 [BM, 128] x [768, 128]^T in 3 sub-tiles of BN=256 ──
        #pragma unroll
        for (unsigned int nb = 0u; nb < 3u; ++nb) {
            const unsigned int buf = nb & 1u;
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (nb + 1u < 3u) {
                issue_w2(ch, nb + 1u);
            } else if (ch + 1u < 32u) {
                issue_w1(ch + 1u, 0u, 0u);
            }
            const unsigned char (*src_w)[128] = (buf == 0u) ? sm.w2_raw0 : sm.u_raw.w2_raw1;
            const unsigned char (*src_s)[256] = (buf == 0u) ? sm.w2_s0 : sm.u_s.w2_s1;
            {
                const unsigned int r0 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 0u][col_swz0]);
                const unsigned int r1 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 1u][col_swz0]);
                const unsigned int r2 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 2u][col_swz0]);
                const unsigned int r3 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 3u][col_swz0]);
                const unsigned int r4 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 4u][col_swz1]);
                const unsigned int r5 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 5u][col_swz1]);
                const unsigned int r6 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 6u][col_swz1]);
                const unsigned int r7 = *reinterpret_cast<const unsigned int*>(&src_w[kk_base + 7u][col_swz1]);

                const unsigned int lo01 = (r0 & 0x0F0F0F0Fu) | ((r1 & 0x0F0F0F0Fu) << 4);
                const unsigned int hi01 = ((r0 >> 4) & 0x0F0F0F0Fu) | (r1 & 0xF0F0F0F0u);
                const unsigned int lo23 = (r2 & 0x0F0F0F0Fu) | ((r3 & 0x0F0F0F0Fu) << 4);
                const unsigned int hi23 = ((r2 >> 4) & 0x0F0F0F0Fu) | (r3 & 0xF0F0F0F0u);
                const unsigned int lo45 = (r4 & 0x0F0F0F0Fu) | ((r5 & 0x0F0F0F0Fu) << 4);
                const unsigned int hi45 = ((r4 >> 4) & 0x0F0F0F0Fu) | (r5 & 0xF0F0F0F0u);
                const unsigned int lo67 = (r6 & 0x0F0F0F0Fu) | ((r7 & 0x0F0F0F0Fu) << 4);
                const unsigned int hi67 = ((r6 >> 4) & 0x0F0F0F0Fu) | (r7 & 0xF0F0F0F0u);

                const unsigned int e01a = __byte_perm(lo01, lo23, 0x5140u);
                const unsigned int e01b = __byte_perm(lo45, lo67, 0x5140u);
                const unsigned int e23a = __byte_perm(lo01, lo23, 0x7362u);
                const unsigned int e23b = __byte_perm(lo45, lo67, 0x7362u);
                const unsigned int o01a = __byte_perm(hi01, hi23, 0x5140u);
                const unsigned int o01b = __byte_perm(hi45, hi67, 0x5140u);
                const unsigned int o23a = __byte_perm(hi01, hi23, 0x7362u);
                const unsigned int o23b = __byte_perm(hi45, hi67, 0x7362u);

                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 0u][dc0]) = __byte_perm(e01a, e01b, 0x5410u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 1u][dc0]) = __byte_perm(o01a, o01b, 0x5410u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 2u][dc2]) = __byte_perm(e01a, e01b, 0x7632u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 3u][dc2]) = __byte_perm(o01a, o01b, 0x7632u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 4u][dc4]) = __byte_perm(e23a, e23b, 0x5410u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 5u][dc4]) = __byte_perm(o23a, o23b, 0x5410u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 6u][dc6]) = __byte_perm(e23a, e23b, 0x7632u);
                *reinterpret_cast<unsigned int*>(&sm.w2_mat[n0 + 7u][dc6]) = __byte_perm(o23a, o23b, 0x7632u);
            }
            __syncthreads();

            if (active_m) {
                #pragma unroll
                for (unsigned int kk = 0u; kk < 2u; ++kk) {
                    const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
                    const unsigned int sk_a = 4u * kk, sk_b = 2u * kk;
                    unsigned int a0, a1, a2, a3;
                    w4_ldsm_x4(&sm.mid_q[rl][16u * w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                    const unsigned int sfa = *reinterpret_cast<const unsigned int*>(&sm.mid_s[ra + 8u * (c & 1u)][sk_a]);
                    #pragma unroll
                    for (unsigned int h = 0u; h < NT2_SUB / 2u; ++h) {
                        const unsigned int mp = lane >> 3;
                        const unsigned int nl = wn * (NT2_SUB * 8u) + (2u * h + (mp >> 1)) * 8u + (lane & 7u);
                        unsigned int b00, b01, b10, b11;
                        w4_ldsm_x4(&sm.w2_mat[nl][16u * w4_swz(nl, (mp & 1u) ? j1 : j0)], b00, b01, b10, b11);
                        const unsigned int nc0 = wn * (NT2_SUB * 8u) + (2u * h) * 8u + q;
                        const unsigned int nc1 = nc0 + 8u;
                        const unsigned int sfb0 = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(
                            src_s[sk_b][nc0], src_s[sk_b + 1u][nc0]);
                        const unsigned int sfb1 = nano_w4a4_exp::ue8m0x2_to_e4m3x4_x256(
                            src_s[sk_b][nc1], src_s[sk_b + 1u][nc1]);
                        w4_mma(acc_down[nb * NT2_SUB + 2u * h],      a0, a1, a2, a3, b00, b01, sfa, sfb0);
                        w4_mma(acc_down[nb * NT2_SUB + 2u * h + 1u], a0, a1, a2, a3, b10, b11, sfa, sfb1);
                    }
                }
            }
        }
    }
    __syncthreads();

    // ── Epilogue: stage 256 cols at a time in 32 KB (w2_raw0 + u_raw) -> coalesced 16B BF16 red.add ──
    __nv_bfloat16* ep_y = reinterpret_cast<__nv_bfloat16*>(&sm.w2_raw0[0][0]);
    const unsigned int lr0 = wm * 16u + q, lr1 = lr0 + 8u;
    const float sc0 = (lr0 < count) ? sm.rw[lr0] : 0.f;
    const float sc1 = (lr1 < count) ? sm.rw[lr1] : 0.f;
    #pragma unroll
    for (unsigned int nb = 0u; nb < 3u; ++nb) {
        if (active_m) {
            #pragma unroll
            for (unsigned int j = 0u; j < NT2_SUB; ++j) {
                const unsigned int col = wn * (NT2_SUB * 8u) + j * 8u + 2u * c;
                if (lr0 < count)
                    *reinterpret_cast<__nv_bfloat162*>(ep_y + lr0 * 256u + col) =
                        __floats2bfloat162_rn(acc_down[nb * NT2_SUB + j][0] * sc0,
                                              acc_down[nb * NT2_SUB + j][1] * sc0);
                if (lr1 < count)
                    *reinterpret_cast<__nv_bfloat162*>(ep_y + lr1 * 256u + col) =
                        __floats2bfloat162_rn(acc_down[nb * NT2_SUB + j][2] * sc1,
                                              acc_down[nb * NT2_SUB + j][3] * sc1);
            }
        }
        __syncthreads();
        const unsigned int total_u4 = count * 32u;
        for (unsigned int idx = tid; idx < total_u4; idx += 512u) {
            const unsigned int lr = idx >> 5;
            const unsigned int c8 = (idx & 31u) * 8u;
            const unsigned int tok = sm.tok[lr];
            const uint4 v = *reinterpret_cast<const uint4*>(ep_y + lr * 256u + c8);
            void* dst = y_acc + (size_t)tok * 768u + nb * 256u + c8;
            asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }
        if (nb < 2u) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_moe_fused_red_bm32(
    const unsigned char* __restrict__ x_codes, const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w1_codes, const unsigned char* __restrict__ w1_sf,
    const unsigned char* __restrict__ w2_col, const unsigned char* __restrict__ s2_col,
    const int* __restrict__ meta, const float* __restrict__ router_mix, __nv_bfloat16* __restrict__ y_acc
) {
    nano_w4a4_moe_fused_red_impl<32u, false>(x_codes, x_sf, w1_codes, w1_sf, w2_col, s2_col, meta, router_mix, y_acc);
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_moe_fused_red_bm32_st(
    const unsigned char* __restrict__ x_codes, const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w1_codes, const unsigned char* __restrict__ w1_sf,
    const unsigned char* __restrict__ w2_col, const unsigned char* __restrict__ s2_col,
    const int* __restrict__ meta, const float* __restrict__ router_mix, __nv_bfloat16* __restrict__ y_acc
) {
    nano_w4a4_moe_fused_red_impl<32u, true>(x_codes, x_sf, w1_codes, w1_sf, w2_col, s2_col, meta, router_mix, y_acc);
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_moe_fused_red_bm64(
    const unsigned char* __restrict__ x_codes, const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w1_codes, const unsigned char* __restrict__ w1_sf,
    const unsigned char* __restrict__ w2_col, const unsigned char* __restrict__ s2_col,
    const int* __restrict__ meta, const float* __restrict__ router_mix, __nv_bfloat16* __restrict__ y_acc
) {
    nano_w4a4_moe_fused_red_impl<64u, false>(x_codes, x_sf, w1_codes, w1_sf, w2_col, s2_col, meta, router_mix, y_acc);
}

extern "C" __global__ void __launch_bounds__(512, 1) nano_w4a4_moe_fused_red_bm64_st(
    const unsigned char* __restrict__ x_codes, const unsigned char* __restrict__ x_sf,
    const unsigned char* __restrict__ w1_codes, const unsigned char* __restrict__ w1_sf,
    const unsigned char* __restrict__ w2_col, const unsigned char* __restrict__ s2_col,
    const int* __restrict__ meta, const float* __restrict__ router_mix, __nv_bfloat16* __restrict__ y_acc
) {
    nano_w4a4_moe_fused_red_impl<64u, true>(x_codes, x_sf, w1_codes, w1_sf, w2_col, s2_col, meta, router_mix, y_acc);
}

// ── Chunk-tiled streaming W4A16 NVFP4 decode GEMV (100% coalesced 512B + 128B bursts) ──
// Eliminates 4x scale cache-line sector amplification in untiled w4a16_gemv_tc8.
// Layout for N % 16 == 0, K % 128 == 0, chunks = K / 128:
//   Wt[(tile * chunks + ch) * 64 + 0..31]  = uint4 of row r0 (32 E2M1 nibbles)
//   Wt[(tile * chunks + ch) * 64 + 32..63] = uint4 of row r1 (32 E2M1 nibbles)
//   St[(tile * chunks + ch) * 32 + 0..31]  = u32 { s0_lo | (s0_hi << 8) | (s1_lo << 16) | (s1_hi << 24) }
extern "C" __global__ void nano_w4a16_tile16(
    const unsigned char* __restrict__ W,
    const unsigned char* __restrict__ S,
    uint4* __restrict__ Wt,
    unsigned int* __restrict__ St,
    unsigned int N,
    unsigned int K
) {
    const unsigned int chunks = K >> 7;
    const unsigned long long total = (unsigned long long)(N >> 4) * chunks * 32u;
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const unsigned int lane = (unsigned int)(i & 31u);
    const unsigned long long tc = i >> 5;
    const unsigned int ch = (unsigned int)(tc % chunks);
    const unsigned long long tile = tc / chunks;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned long long r0 = tile * 16u + g, r1 = r0 + 8u;
    const unsigned int kb = ch * 128u + 32u * c;
    const unsigned long long kh = K >> 1, ks = K >> 4;
    Wt[tc * 64u + lane] = *reinterpret_cast<const uint4*>(W + r0 * kh + (kb >> 1));
    Wt[tc * 64u + 32u + lane] = *reinterpret_cast<const uint4*>(W + r1 * kh + (kb >> 1));
    const unsigned char* sp0 = S + r0 * ks + (kb >> 4);
    const unsigned char* sp1 = S + r1 * ks + (kb >> 4);
    St[tc * 32u + lane] = (unsigned int)sp0[0]
        | ((unsigned int)sp0[1] << 8)
        | ((unsigned int)sp1[0] << 16)
        | ((unsigned int)sp1[1] << 24);
}

namespace nano_w4t {
struct Chunk {
    uint4 w0, w1;
    unsigned int sc;
};

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned int ld_cs_u32(const void* p) {
    unsigned int v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void e2m1x4_to_f16x2x2(
    unsigned int u16, unsigned int& h0, unsigned int& h1
) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; }"
        : "=r"(h0), "=r"(h1) : "r"(u16));
}
__device__ __forceinline__ unsigned int bf16x2_to_f16x2(unsigned int bf) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned int*>(&h);
}
__device__ __forceinline__ unsigned int bf16x2_to_f16x2_wht_s1(unsigned int bf) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf));
    const __half2 h = __floats2half2_rn((f.x + f.y) * 0.25f, (f.x - f.y) * 0.25f);
    return *reinterpret_cast<const unsigned int*>(&h);
}
__device__ __forceinline__ void wht16_f16x2_s234(unsigned int (&x)[8]) {
    __half2* h = reinterpret_cast<__half2*>(x);
    // Stage 2 (stride 2)
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const __half2 a = h[i], b = h[i + 1];
        h[i] = __hadd2(a, b);
        h[i + 1] = __hsub2(a, b);
    }
    // Stage 3 (stride 4)
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const __half2 a0 = h[i], b0 = h[i + 2];
        const __half2 a1 = h[i + 1], b1 = h[i + 3];
        h[i] = __hadd2(a0, b0); h[i + 2] = __hsub2(a0, b0);
        h[i + 1] = __hadd2(a1, b1); h[i + 3] = __hsub2(a1, b1);
    }
    // Stage 4 (stride 8)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 a = h[i], b = h[i + 4];
        h[i] = __hadd2(a, b);
        h[i + 4] = __hsub2(a, b);
    }
}
__device__ __forceinline__ void load_chunk(
    Chunk& dst, const uint4* w_tile, const unsigned int* s_tile, unsigned int ch, unsigned int lane
) {
    dst.w0 = ld_cs_u4(w_tile + (size_t)ch * 64u + lane);
    dst.w1 = ld_cs_u4(w_tile + (size_t)ch * 64u + 32u + lane);
    dst.sc = ld_cs_u32(s_tile + (size_t)ch * 32u + lane);
}
template <int NT, bool WHT = false>
__device__ __forceinline__ void mma_chunk_nt(
    float (&acc)[NT][4], const Chunk& cur, const NVB* __restrict__ A,
    unsigned int kb, unsigned int g, unsigned int M, unsigned int K
) {
    const unsigned int wb0[4] = {cur.w0.x, cur.w0.y, cur.w0.z, cur.w0.w};
    const unsigned int wb1[4] = {cur.w1.x, cur.w1.y, cur.w1.z, cur.w1.w};
    unsigned int hs0_u, hs1_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs0_u) : "h"((unsigned short)(cur.sc & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hs1_u) : "h"((unsigned short)(cur.sc >> 16)));
    const __half2 hs0 = *reinterpret_cast<const __half2*>(&hs0_u);
    const __half2 hs1 = *reinterpret_cast<const __half2*>(&hs1_u);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const __half2 sc0 = (half == 0) ? __low2half2(hs0) : __high2half2(hs0);
        const __half2 sc1 = (half == 0) ? __low2half2(hs1) : __high2half2(hs1);
        // Load all 16 BF16 activation elements for this half in 2 coalesced uint4 loads/row.
        unsigned int xf[NT][8];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const unsigned int row = 8u * t + g;
            if (row < M) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (size_t)row * K + kb + (unsigned int)half * 16u);
                const uint4 v0 = ap[0], v1 = ap[1];
                if constexpr (WHT) {
                    xf[t][0] = bf16x2_to_f16x2_wht_s1(v0.x);
                    xf[t][1] = bf16x2_to_f16x2_wht_s1(v0.y);
                    xf[t][2] = bf16x2_to_f16x2_wht_s1(v0.z);
                    xf[t][3] = bf16x2_to_f16x2_wht_s1(v0.w);
                    xf[t][4] = bf16x2_to_f16x2_wht_s1(v1.x);
                    xf[t][5] = bf16x2_to_f16x2_wht_s1(v1.y);
                    xf[t][6] = bf16x2_to_f16x2_wht_s1(v1.z);
                    xf[t][7] = bf16x2_to_f16x2_wht_s1(v1.w);
                    wht16_f16x2_s234(xf[t]);
                } else {
                    xf[t][0] = bf16x2_to_f16x2(v0.x);
                    xf[t][1] = bf16x2_to_f16x2(v0.y);
                    xf[t][2] = bf16x2_to_f16x2(v0.z);
                    xf[t][3] = bf16x2_to_f16x2(v0.w);
                    xf[t][4] = bf16x2_to_f16x2(v1.x);
                    xf[t][5] = bf16x2_to_f16x2(v1.y);
                    xf[t][6] = bf16x2_to_f16x2(v1.z);
                    xf[t][7] = bf16x2_to_f16x2(v1.w);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) xf[t][q] = 0u;
            }
        }
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int j = half * 4 + jj;
            const unsigned int wd0 = wb0[j >> 1] >> ((j & 1) * 16);
            const unsigned int wd1 = wb1[j >> 1] >> ((j & 1) * 16);
            unsigned int h0_lo, h0_hi, h1_lo, h1_hi;
            e2m1x4_to_f16x2x2(wd0, h0_lo, h0_hi);
            e2m1x4_to_f16x2x2(wd1, h1_lo, h1_hi);
            const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0_lo), sc0);
            const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1_lo), sc1);
            const __half2 v2 = __hmul2(*reinterpret_cast<const __half2*>(&h0_hi), sc0);
            const __half2 v3 = __hmul2(*reinterpret_cast<const __half2*>(&h1_hi), sc1);
            const unsigned int a[4] = {
                *reinterpret_cast<const unsigned int*>(&v0),
                *reinterpret_cast<const unsigned int*>(&v1),
                *reinterpret_cast<const unsigned int*>(&v2),
                *reinterpret_cast<const unsigned int*>(&v3),
            };
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                      "r"(xf[t][2 * jj]), "r"(xf[t][2 * jj + 1]));
            }
        }
    }
}

template <int NT, int NW = 8, bool WHT = false>
__device__ __forceinline__ void sweep(
    const NVB* __restrict__ A, const uint4* w_tile, const unsigned int* s_tile,
    float (*s_red)[32][4], NVB* __restrict__ C,
    float scale2, unsigned int r0, unsigned int r1, unsigned int M, unsigned int N, unsigned int K
) {
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned int chunks = K >> 7;
    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    Chunk cur, nxt;
    unsigned int ch = warp;
    if (ch < chunks) load_chunk(cur, w_tile, s_tile, ch, lane);
    for (; ch < chunks; ch += (unsigned int)NW) {
        const unsigned int next = ch + (unsigned int)NW;
        if (next < chunks) load_chunk(nxt, w_tile, s_tile, next, lane);
        const unsigned int kb = ch * 128u + 32u * c;
        mma_chunk_nt<NT, WHT>(acc, cur, A, kb, g, M, K);
        cur = nxt;
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][lane][i] = acc[t][i];
        __syncthreads();
        if (warp == 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = 0.f;
                #pragma unroll
                for (int w = 0; w < NW; ++w) v += s_red[w][lane][i];
                const unsigned int n = (i < 2) ? r0 : r1;
                const unsigned int m = 8u * t + 2u * c + (i & 1u);
                if (n < N && m < M) C[(size_t)m * N + n] = __float2bfloat16(v * scale2);
            }
        }
    }
}

template <int NT, int NW = 8, bool WHT = false>
__device__ __forceinline__ void impl_tcn(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K, unsigned int cta
) {
    __shared__ float s_red[NW][32][4];

    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int r0 = cta * 16u + g, r1 = r0 + 8u;
    const unsigned int chunks = K >> 7;
    const uint4* w_tile = Wt + (size_t)cta * chunks * 64u;
    const unsigned int* s_tile = St + (size_t)cta * chunks * 32u;
    sweep<NT, NW, WHT>(A, w_tile, s_tile, s_red, C, scale2, r0, r1, M, N, K);
}
} // namespace nano_w4t

extern "C" __global__ void __launch_bounds__(256, 4) nano_w4a16_gemv_tc8_tiled(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<1, 8>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

// Zero-idle-warp 4-warp variant for K=1536 (12 chunks = 3 exact chunks/warp, 2x CTA occupancy).
extern "C" __global__ void __launch_bounds__(128, 8) nano_w4a16_gemv_tc8_tiled_w4(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<1, 4>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

// Zero-idle-warp 6-warp variant for K=768 (6 chunks = 1 exact chunk/warp, 0% idle warps).
extern "C" __global__ void __launch_bounds__(192, 5) nano_w4a16_gemv_tc8_tiled_w6(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<1, 6>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc16_tiled(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<2>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

// Zero-idle-warp 4-warp tc16 variant for K=1536 (12 chunks = 3 exact chunks/warp, 2x CTA occupancy).
extern "C" __global__ void __launch_bounds__(128, 4) nano_w4a16_gemv_tc16_tiled_w4(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<2, 4>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

// Zero-idle-warp 6-warp tc16 variant for K=768 (6 chunks = 1 exact chunk/warp, 0% idle warps).
extern "C" __global__ void __launch_bounds__(192, 3) nano_w4a16_gemv_tc16_tiled_w6(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<2, 6>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc32_tiled(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_w4t::impl_tcn<3>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
    else nano_w4t::impl_tcn<4>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128, 2) nano_w4a16_gemv_tc32_tiled_w4(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_w4t::impl_tcn<3, 4>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
    else nano_w4t::impl_tcn<4, 4>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(192, 2) nano_w4a16_gemv_tc32_tiled_w6(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_w4t::impl_tcn<3, 6>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
    else nano_w4t::impl_tcn<4, 6>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_w4a16_gemv_tc8_tiled_parts(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start2) nano_w4t::impl_tcn<1>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<1>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<1>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc16_tiled_parts(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start2) nano_w4t::impl_tcn<2>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<2>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<2>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc32_tiled_parts(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (M <= 24u) {
        if (b >= start2) nano_w4t::impl_tcn<3>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<3>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<3>(A, P0, S0, s0, C0, M, N0, K, b);
    } else {
        if (b >= start2) nano_w4t::impl_tcn<4>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<4>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<4>(A, P0, S0, s0, C0, M, N0, K, b);
    }
}

// 4-part fused GDP QKV + wo_gate tiled W4A16 decode (eliminates 32 launches/step, 24 exact waves on 48 SMs).
extern "C" __global__ void __launch_bounds__(256, 4) nano_w4a16_gemv_tc8_tiled_parts4(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2,
    const uint4* __restrict__ P3, const unsigned int* __restrict__ S3, float s3, NVB* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start3) nano_w4t::impl_tcn<1>(A, P3, S3, s3, C3, M, N3, K, b - start3);
    else if (b >= start2) nano_w4t::impl_tcn<1>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<1>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<1>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc16_tiled_parts4(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2,
    const uint4* __restrict__ P3, const unsigned int* __restrict__ S3, float s3, NVB* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start3) nano_w4t::impl_tcn<2>(A, P3, S3, s3, C3, M, N3, K, b - start3);
    else if (b >= start2) nano_w4t::impl_tcn<2>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<2>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<2>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc32_tiled_parts4(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2,
    const uint4* __restrict__ P3, const unsigned int* __restrict__ S3, float s3, NVB* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (M <= 24u) {
        if (b >= start3) nano_w4t::impl_tcn<3>(A, P3, S3, s3, C3, M, N3, K, b - start3);
        else if (b >= start2) nano_w4t::impl_tcn<3>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<3>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<3>(A, P0, S0, s0, C0, M, N0, K, b);
    } else {
        if (b >= start3) nano_w4t::impl_tcn<4>(A, P3, S3, s3, C3, M, N3, K, b - start3);
        else if (b >= start2) nano_w4t::impl_tcn<4>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<4>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<4>(A, P0, S0, s0, C0, M, N0, K, b);
    }
}

// Block-16 WHT16-NVFP4 tiled W4A16 decode GEMVs (in-register 16-pt FWHT on activations).
extern "C" __global__ void __launch_bounds__(256, 4) nano_w4a16_gemv_tc8_tiled_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<1, 8, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128, 8) nano_w4a16_gemv_tc8_tiled_w4_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<1, 4, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(192, 5) nano_w4a16_gemv_tc8_tiled_w6_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<1, 6, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc16_tiled_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<2, 8, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128, 4) nano_w4a16_gemv_tc16_tiled_w4_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<2, 4, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(192, 3) nano_w4a16_gemv_tc16_tiled_w6_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    nano_w4t::impl_tcn<2, 6, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc32_tiled_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_w4t::impl_tcn<3, 8, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
    else nano_w4t::impl_tcn<4, 8, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128, 2) nano_w4a16_gemv_tc32_tiled_w4_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_w4t::impl_tcn<3, 4, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
    else nano_w4t::impl_tcn<4, 4, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(192, 2) nano_w4a16_gemv_tc32_tiled_w6_wht(
    const NVB* __restrict__ A, const uint4* __restrict__ Wt, const unsigned int* __restrict__ St,
    float scale2, NVB* __restrict__ C, unsigned int M, unsigned int N, unsigned int K
) {
    atlas_pdl_enter();
    if (M <= 24u) nano_w4t::impl_tcn<3, 6, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
    else nano_w4t::impl_tcn<4, 6, true>(A, Wt, St, scale2, C, M, N, K, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_w4a16_gemv_tc8_tiled_parts_wht(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start2) nano_w4t::impl_tcn<1, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<1, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<1, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc16_tiled_parts_wht(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start2) nano_w4t::impl_tcn<2, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<2, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<2, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc32_tiled_parts_wht(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (M <= 24u) {
        if (b >= start2) nano_w4t::impl_tcn<3, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<3, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<3, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
    } else {
        if (b >= start2) nano_w4t::impl_tcn<4, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<4, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<4, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_w4a16_gemv_tc8_tiled_parts4_wht(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2,
    const uint4* __restrict__ P3, const unsigned int* __restrict__ S3, float s3, NVB* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start3) nano_w4t::impl_tcn<1, 8, true>(A, P3, S3, s3, C3, M, N3, K, b - start3);
    else if (b >= start2) nano_w4t::impl_tcn<1, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<1, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<1, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc16_tiled_parts4_wht(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2,
    const uint4* __restrict__ P3, const unsigned int* __restrict__ S3, float s3, NVB* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (b >= start3) nano_w4t::impl_tcn<2, 8, true>(A, P3, S3, s3, C3, M, N3, K, b - start3);
    else if (b >= start2) nano_w4t::impl_tcn<2, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
    else if (b >= start1) nano_w4t::impl_tcn<2, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
    else nano_w4t::impl_tcn<2, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
}

extern "C" __global__ void __launch_bounds__(256, 2) nano_w4a16_gemv_tc32_tiled_parts4_wht(
    const NVB* __restrict__ A, unsigned int M, unsigned int K,
    const uint4* __restrict__ P0, const unsigned int* __restrict__ S0, float s0, NVB* __restrict__ C0, unsigned int N0,
    const uint4* __restrict__ P1, const unsigned int* __restrict__ S1, float s1, NVB* __restrict__ C1, unsigned int N1, unsigned int start1,
    const uint4* __restrict__ P2, const unsigned int* __restrict__ S2, float s2, NVB* __restrict__ C2, unsigned int N2, unsigned int start2,
    const uint4* __restrict__ P3, const unsigned int* __restrict__ S3, float s3, NVB* __restrict__ C3, unsigned int N3, unsigned int start3
) {
    atlas_pdl_enter();
    const unsigned int b = blockIdx.x;
    if (M <= 24u) {
        if (b >= start3) nano_w4t::impl_tcn<3, 8, true>(A, P3, S3, s3, C3, M, N3, K, b - start3);
        else if (b >= start2) nano_w4t::impl_tcn<3, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<3, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<3, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
    } else {
        if (b >= start3) nano_w4t::impl_tcn<4, 8, true>(A, P3, S3, s3, C3, M, N3, K, b - start3);
        else if (b >= start2) nano_w4t::impl_tcn<4, 8, true>(A, P2, S2, s2, C2, M, N2, K, b - start2);
        else if (b >= start1) nano_w4t::impl_tcn<4, 8, true>(A, P1, S1, s1, C1, M, N1, K, b - start1);
        else nano_w4t::impl_tcn<4, 8, true>(A, P0, S0, s0, C0, M, N0, K, b);
    }
}
