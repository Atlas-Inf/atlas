// SPDX-License-Identifier: AGPL-3.0-only
// Unlike single-token decode, a prompt has all convolution inputs up front.
// Read the prior three raw values, write into a separate activation buffer,
// then commit the final history with an ordered device copy.
#pragma once
extern "C" __global__ void nano_conv_rows(const B *__restrict__ x,const B *__restrict__ w,const B *__restrict__ hist,B *__restrict__ y,int dim,int rows){
    const int i=blockIdx.x*256+threadIdx.x;
    const int r0=blockIdx.y*32;
    if(r0>=rows) return;
    const int r1=min(r0+32,rows);
    const float w0=float(w[4*i]),w1=float(w[4*i+1]),w2=float(w[4*i+2]),w3=float(w[4*i+3]);
    B u=r0>=3?x[(size_t)(r0-3)*dim+i]:hist[r0*dim+i];
    B v=r0>=2?x[(size_t)(r0-2)*dim+i]:hist[(r0+1)*dim+i];
    B z=r0>=1?x[(size_t)(r0-1)*dim+i]:hist[(r0+2)*dim+i];
    for(int r=r0;r<r1;++r){
        const B a=x[(size_t)r*dim+i];
        const float s=float(u)*w0+float(v)*w1+float(z)*w2+float(a)*w3;
        y[(size_t)r*dim+i]=B(s*sig(s));
        u=v; v=z; z=a;
    }
}
// Vectorized 128-bit uint4 (8 BF16 channels/thread) fused Q+K+V 4-tap conv1d + SiLU + history commit.
// Single launch per layer (16,896 channels = 2,112 x 8-channel groups -> 9 blocks x ceil(rows/64)).
// Grid: (16896/(256*8), ceil(rows/64), 1), Block: (256, 1, 1). Bit-identical to 3x nano_conv_rows + copy!
extern "C" __global__ void nano_conv_qkv_vec(
    const B* __restrict__ q_in, const B* __restrict__ k_in, const B* __restrict__ v_in,
    const B* __restrict__ q_w, const B* __restrict__ k_w, const B* __restrict__ v_w,
    B* __restrict__ hist_base,
    B* __restrict__ q_out, B* __restrict__ k_out, B* __restrict__ v_out,
    int rows
) {
    const int g8 = blockIdx.x * 256 + threadIdx.x;
    const int ch0 = g8 * 8;
    if (ch0 >= 16896) return;
    const int r0 = blockIdx.y * 64;
    if (r0 >= rows) return;
    const int r1 = min(r0 + 64, rows);

    const B *x, *w;
    B *y, *hist;
    int dim, c0;
    if (ch0 < 3072) {
        x = q_in; w = q_w; y = q_out; hist = hist_base; dim = 3072; c0 = ch0;
    } else if (ch0 < 12288) {
        x = k_in; w = k_w; y = k_out; hist = hist_base + 3 * 3072; dim = 9216; c0 = ch0 - 3072;
    } else {
        x = v_in; w = v_w; y = v_out; hist = hist_base + 3 * 12288; dim = 4608; c0 = ch0 - 12288;
    }

    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint2 wv = *reinterpret_cast<const uint2*>(w + 4 * (c0 + j));
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 a0 = __bfloat1622float2(hb[0]);
        const float2 a1 = __bfloat1622float2(hb[1]);
        w0[j] = a0.x; w1[j] = a0.y; w2[j] = a1.x; w3[j] = a1.y;
    }

    auto load8 = [&](const B* ptr) -> uint4 {
        return *reinterpret_cast<const uint4*>(ptr);
    };
    uint4 u4 = (r0 >= 3) ? load8(x + (size_t)(r0 - 3) * dim + c0) : load8(hist + (size_t)r0 * dim + c0);
    uint4 v4 = (r0 >= 2) ? load8(x + (size_t)(r0 - 2) * dim + c0) : load8(hist + (size_t)(r0 + 1) * dim + c0);
    uint4 z4 = (r0 >= 1) ? load8(x + (size_t)(r0 - 1) * dim + c0) : load8(hist + (size_t)(r0 + 2) * dim + c0);

    for (int r = r0; r < r1; ++r) {
        const uint4 a4 = load8(x + (size_t)r * dim + c0);
        const B* ub = reinterpret_cast<const B*>(&u4);
        const B* vb = reinterpret_cast<const B*>(&v4);
        const B* zb = reinterpret_cast<const B*>(&z4);
        const B* ab = reinterpret_cast<const B*>(&a4);
        uint4 o4;
        B* ob = reinterpret_cast<B*>(&o4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float s = float(ub[j]) * w0[j] + float(vb[j]) * w1[j]
                          + float(zb[j]) * w2[j] + float(ab[j]) * w3[j];
            ob[j] = B(s * sig(s));
        }
        *reinterpret_cast<uint4*>(y + (size_t)r * dim + c0) = o4;
        u4 = v4; v4 = z4; z4 = a4;
    }
}
// Packed multi-request 4-tap conv1d (32-row register-tiled). Grid: (dim/256, ceil(max_len/32), batch), Block: 256.
// segs[4*b + {0,1,2,3}] = {slot, tok0, len, parity}.
extern "C" __global__ void nano_conv_varlen(
    const B *__restrict__ x, const B *__restrict__ w,
    const B *__restrict__ hist_base, const B *__restrict__ saved_base,
    B *__restrict__ y, const int *__restrict__ segs, int dim
) {
    const int b = blockIdx.z;
    const int slot = segs[4 * b], tok0 = segs[4 * b + 1], len = segs[4 * b + 2], parity = segs[4 * b + 3];
    const int r0 = blockIdx.y * 32;
    if (r0 >= len) return;
    const int r1 = min(r0 + 32, len);
    const int i = blockIdx.x * 256 + threadIdx.x;
    const B *hist = (parity ? saved_base : hist_base) + (size_t)slot * (NANO_REC / 2);
    const B *xs = x + (size_t)tok0 * dim;
    const float w0 = float(w[4 * i]), w1 = float(w[4 * i + 1]), w2 = float(w[4 * i + 2]), w3 = float(w[4 * i + 3]);
    B u = r0 >= 3 ? xs[(size_t)(r0 - 3) * dim + i] : hist[r0 * dim + i];
    B v = r0 >= 2 ? xs[(size_t)(r0 - 2) * dim + i] : hist[(r0 + 1) * dim + i];
    B z = r0 >= 1 ? xs[(size_t)(r0 - 1) * dim + i] : hist[(r0 + 2) * dim + i];
    for (int r = r0; r < r1; ++r) {
        const B a = xs[(size_t)r * dim + i];
        const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
        y[(size_t)(tok0 + r) * dim + i] = B(s * sig(s));
        u = v; v = z; z = a;
    }
}
// Race-free conv1d history commit for packed multi-request batches (handles len >= 1).
// Grid: (dim/256, batch, 1), Block: 256.
extern "C" __global__ void nano_conv_hist_varlen(
    const B *__restrict__ x, B *__restrict__ hist_base, B *__restrict__ saved_base,
    const int *__restrict__ segs, int dim
) {
    const int b = blockIdx.y;
    const int slot = segs[4 * b], tok0 = segs[4 * b + 1], len = segs[4 * b + 2], parity = segs[4 * b + 3];
    if (len <= 0) return;
    const int i = blockIdx.x * 256 + threadIdx.x;
    B *hist = (parity ? saved_base : hist_base) + (size_t)slot * (NANO_REC / 2);
    const B old0 = hist[i], old1 = hist[i + dim], old2 = hist[i + 2 * dim];
    auto tap = [&](int k) -> B {
        const int idx = len - 3 + k;
        if (idx >= 0) return x[(size_t)(tok0 + idx) * dim + i];
        return idx == -3 ? old0 : (idx == -2 ? old1 : old2);
    };
    const B n0 = tap(0), n1 = tap(1), n2 = tap(2);
    hist[i] = n0;
    hist[i + dim] = n1;
    hist[i + 2 * dim] = n2;
}
// Compute each K/Q norm, beta and decay once per head rather than
// repeating the reductions and exponentials across 64 state columns.
extern "C" __global__ void nano_factors(const B *q,const B *k,const B *beta,const B *decay,
    const B *alog,const B *bias,float *data,B *qp,B *kp){
    int h=blockIdx.x,head=blockIdx.y*24+h,lane=threadIdx.x%32,j=threadIdx.x/32;
    const B *src=j<3?k+(3*head+j)*128:q+head*128;
    B *dst=j<3?kp+(3*head+j)*128:qp+head*128;
    uint2 vec;
    float n=0;
    for(int i=0;i<4;i++){
        B x=src[32*i+lane];
        reinterpret_cast<B*>(&vec)[i]=x;
        float a=float(x); n+=a*a;
    }
    reinterpret_cast<uint2*>(dst)[lane]=vec;
    n=sum32(n);
    if(lane) return;
    if(j<3) {
        data[head*8+2*j]=rsqrtf(n+1.e-6f);
        data[head*8+2*j+1]=sig(float(beta[3*head+j]));
    } else {
        float dt=float(decay[head])+float(bias[h]);
        data[head*8+6]=expf(-expf(float(alog[h]))*(fmaxf(dt,0.f)+log1pf(expf(-fabsf(dt)))));
        data[head*8+7]=rsqrtf((n+1.e-6f)*128.f);
    }
}
// One uint2 per lane in the original reduction order. The factor pass
// packs four strided BF16 values together while they are in registers.
__device__ __forceinline__ float nano_project(const float *a,const B *p,float *key) {
    uint2 raw=*reinterpret_cast<const uint2*>(p);
    float dot=0;
    #pragma unroll
    for(int i=0;i<4;i++) {
        key[i]=float(reinterpret_cast<const B*>(&raw)[i]);
        dot+=a[i]*key[i];
    }
    return sum32(dot);
}
// Each warp owns one output column over the whole slab. Preserve FP32 update
// order and the original XOR reduction tree, including at slab boundaries.
extern "C" __global__ void nano_recur(const B *__restrict__ q,const B *__restrict__ k,
    const B *__restrict__ v,const float *__restrict__ data,float *state,float *y,int rows){
    int h=blockIdx.x,lane=threadIdx.x%32,c=blockIdx.y*8+threadIdx.x/32;
    float a[4]; state+=(h*64+c)*128+lane;
    for(int i=0;i<4;i++) a[i]=state[32*i];
    #pragma unroll 1
    for(int t=0;t<rows;t++) {
        int head=t*24+h;
        float4 p=*(const float4*)(data+head*8);
        float4 z=*(const float4*)(data+head*8+4);
        const float params[8]={p.x,p.y,p.z,p.w,z.x,z.y,z.z,z.w};
        for(int i=0;i<4;i++) a[i]*=params[6];
        float key[4];
        #pragma unroll
        for(int j=0;j<3;j++){
            int r=head*3+j;
            float dot=nano_project(a,k+r*128+4*lane,key);
            float inv=params[2*j];
            float d=(float(v[r*64+c])-dot*inv)*params[2*j+1]*inv;
            for(int i=0;i<4;i++) a[i]=fmaf(d,key[i],a[i]);
        }
        float value=nano_project(a,q+head*128+4*lane,key)*params[7];
        if(!lane) y[head*64+c]=value;
    }
    for(int i=0;i<4;i++) state[32*i]=a[i];
}
// Prepare both verifier inputs on the GPU. The host validates the raw
// proposal before accepting output, even if the screen returned an error.
extern "C" __global__ void nano_pair_input(unsigned *ids,unsigned *cmd) {
    if(!threadIdx.x){
        unsigned d=ids[0];
        ids[0]=cmd[2]; ids[1]=d<262144?d:0; ids[2]=d;
        cmd[0]=cmd[1];
    }
}
