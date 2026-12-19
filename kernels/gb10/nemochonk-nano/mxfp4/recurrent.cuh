// SPDX-License-Identifier: AGPL-3.0-only
// Unlike single-token decode, a prompt has all convolution inputs up front.
// Read the prior three raw values, write into a separate activation buffer,
// then commit the final history with an ordered device copy.
#pragma once
extern "C" __global__ void nano_conv_rows(const B *x,const B *w,const B *hist,B *y,int dim){
    int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    B a=x[r*dim+i];
    B u=r>=3?x[(r-3)*dim+i]:hist[r*dim+i];
    B v=r>=2?x[(r-2)*dim+i]:hist[(r+1)*dim+i];
    B z=r>=1?x[(r-1)*dim+i]:hist[(r+2)*dim+i];
    float s=float(u)*float(w[4*i])+float(v)*float(w[4*i+1])
           +float(z)*float(w[4*i+2])+float(a)*float(w[4*i+3]);
    y[r*dim+i]=B(s*sig(s));
}
// Packed multi-request 4-tap conv1d. Grid: (dim/256, max_len, batch), Block: 256.
// segs[4*b + {0,1,2,3}] = {slot, tok0, len, parity}.
extern "C" __global__ void nano_conv_varlen(
    const B *__restrict__ x, const B *__restrict__ w,
    const B *__restrict__ hist_base, const B *__restrict__ saved_base,
    B *__restrict__ y, const int *__restrict__ segs, int dim
) {
    const int b = blockIdx.z;
    const int slot = segs[4 * b], tok0 = segs[4 * b + 1], len = segs[4 * b + 2], parity = segs[4 * b + 3];
    const int r = blockIdx.y;
    if (r >= len) return;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const B *hist = (parity ? saved_base : hist_base) + (size_t)slot * (NANO_REC / 2);
    const B *xs = x + (size_t)tok0 * dim;
    const B a = xs[(size_t)r * dim + i];
    const B u = r >= 3 ? xs[(size_t)(r - 3) * dim + i] : hist[r * dim + i];
    const B v = r >= 2 ? xs[(size_t)(r - 2) * dim + i] : hist[(r + 1) * dim + i];
    const B z = r >= 1 ? xs[(size_t)(r - 1) * dim + i] : hist[(r + 2) * dim + i];
    const float s = float(u) * float(w[4 * i]) + float(v) * float(w[4 * i + 1])
                  + float(z) * float(w[4 * i + 2]) + float(a) * float(w[4 * i + 3]);
    y[(size_t)(tok0 + r) * dim + i] = B(s * sig(s));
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
