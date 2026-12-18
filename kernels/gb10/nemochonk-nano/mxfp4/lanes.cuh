// SPDX-License-Identifier: AGPL-3.0-only
// Negative first word selects a group of independent requests. The
// rows of each request remain contiguous. Compacting live rows changes
// their rank only, never the backing KV or recurrent state slot.
// [ -rows_per_request, KV stride (tokens), (slot,position,token)* ]
#pragma once
__device__ __forceinline__ int nano_pos(const int *p,int r) {
    if(p[0]>=0) return p[0]+r;
    int step=-p[0];
    return p[3+3*(r/step)]+r%step;
}
__device__ __forceinline__ size_t nano_bank(const int *p,int r) {
    if(p[0]>=0) return 0;
    return size_t(p[2+3*(r/(-p[0]))])*p[1]*640;
}
// State is laid out exactly as in forward.rs. One complete 32-layer
// register/conv image per lane, independent of live batch width.
constexpr int NANO_REC=32*(24*64*128*4+16896*3*2);
extern "C" __global__ void nano_lanes_input(B *x,const B *prev,int *ids,const int *p) {
    int l=blockIdx.x,slot=p[2+3*l],t=threadIdx.x;
    if(!t) ids[l]=p[4+3*l];
    for(int j=t;j<D;j+=256) x[l*D+j]=prev[slot*D+j];
}
extern "C" __global__ void nano_lanes_pair(int *ids,int *p,int lanes) {
    int l=threadIdx.x;
    int token=l<lanes?ids[l]:0;
    __syncwarp();
    if(!l) p[0]=-2;
    if(l<lanes){
        ++p[3+3*l];
        ids[2*l]=p[4+3*l];
        ids[2*l+1]=unsigned(token)<262144u?token:0;
        ids[8+l]=token;
    }
}
// One warp reads all target and draft choices before repacking the
// draft IDs. Publish triples independently of the prime scratch.
extern "C" __global__ void nano_lanes_pick(int *ids,int *p,int lanes) {
    int l=threadIdx.x;
    int a=0,b=0,d=0;
    if(l<lanes){ a=ids[2*l]; b=ids[2*l+1]; d=ids[8+l]; }
    __syncwarp();
    if(!l) p[0]=-1;
    if(l<lanes) {
        ids[l]=unsigned(d)<262144u?d:0;
        ids[16+3*l]=a;
        ids[17+3*l]=b;
        ids[18+3*l]=d;
    }
}
extern "C" __global__ void nano_lanes_hidden(const B *x,B *prev,B *prime,const int *ids,const int *p) {
    int l=blockIdx.x,slot=p[2+3*l],t=threadIdx.x;
    int take=(ids[16+3*l]==ids[18+3*l]);
    for(int j=t;j<D;j+=256){
        prev[slot*D+j]=x[(2*l+take)*D+j];
        prime[l*D+j]=x[2*l*D+j];
    }
}
