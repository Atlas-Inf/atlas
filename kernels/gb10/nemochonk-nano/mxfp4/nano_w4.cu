// SPDX-License-Identifier: AGPL-3.0-only
// Reuse Qwen's actual input quantizer and the Qwen/Inkling SM121
// block-scaled FP4 cp.async tile. Nano has one squared activation, no GLU.
#include "../../qwen3.8-flash-next/nvfp4/moe_prefill_w4a4.cu"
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
