// SPDX-License-Identifier: AGPL-3.0-only
// Exact MXFP4 dot products for short prompts and multi-request verification.
// Link the selected slots by expert, then assign one work item per four
// hits. Each output retains its own input, accumulator and original rank.
#pragma once
extern "C" __global__ void nano_short_plan(const int *ids, int *plan, int slots) {
    __shared__ int last[512],prev[320],count;
    int t=threadIdx.x;
    last[t]=-1;
    if(!t) count=0;
    __syncthreads();
    if(t<slots) prev[t]=atomicExch(&last[ids[t]],t);
    __syncthreads();
    for(int s=last[t];s>=0;) {
        int item=atomicAdd(&count,1);
        int *job=plan+1+5*item;
        job[0]=t;
        #pragma unroll
        for(int i=1;i<=4;i++){
            job[i]=s;
            if(s>=0) s=prev[s];
        }
    }
    __syncthreads();
    if(!t) plan[0]=count;
}

extern "C" __global__ void nano_short_expert(const B *x,const unsigned char *w,const unsigned char *s,
                                            const int *plan,B *out,int down) {
    int job=blockIdx.y;
    if(job>=plan[0]) return;
    const int *item=plan+1+5*job;
    int n=down?768:4096,k=down?4096:768,r=blockIdx.x*8+threadIdx.x/32;
    int row=item[0]*n+r,slot[4];
    float v[4]={};
    #pragma unroll
    for(int i=0;i<4;i++) slot[i]=item[1+i];
    for(int b=threadIdx.x%32;b<k/32;b+=32) {
        size_t offset=size_t(row)*(k/32)+b;
        uint4 p=ink_ld_stream(w+16*offset);
        float f=__uint_as_float(unsigned(s[offset])<<23);
        #pragma unroll
        for(int i=0;i<4;i++) {
            if(slot[i]<0) break;
            const uint4 *a=(const uint4*)(x+(down?slot[i]:slot[i]/10)*k+b*32);
            float lo=ink_fp4x8(p.x,a[0])+ink_fp4x8(p.y,a[1]);
            float hi=ink_fp4x8(p.z,a[2])+ink_fp4x8(p.w,a[3]);
            v[i]+=(lo+hi)*f;
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        if(slot[i]<0) break;
        float a=sum32(v[i]);
        if(!(threadIdx.x%32)) out[slot[i]*n+r]=down?B(a):B(act(float(B(a))));
    }
}
