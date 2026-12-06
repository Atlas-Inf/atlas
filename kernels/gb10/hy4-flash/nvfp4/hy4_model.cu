// SPDX-License-Identifier: AGPL-3.0-only

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "hy4_gemv.cuh"

extern "C" __global__ void hy4_head_bf16(const void* input,__nv_bfloat16* output,
    unsigned count,unsigned f32) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) output[i]=f32?__float2bfloat16_rn(((const float*)input)[i]):
        ((const __nv_bfloat16*)input)[i];
}

extern "C" __global__ void hy4_model_embed(
    const __nv_bfloat16* table,__nv_bfloat16* out,unsigned token,unsigned h) {
    unsigned d=blockIdx.x*blockDim.x+threadIdx.x;
    if(d<4*h)out[d]=table[(size_t)token*h+d%h];
}
extern "C" __global__ void hy4_model_batch_embed(
    const __nv_bfloat16* table,const unsigned* tokens,__nv_bfloat16* out,unsigned h) {
    unsigned d=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y;
    if(d<4*h)out[(size_t)row*4*h+d]=table[(size_t)tokens[row]*h+d%h];
}
/* Gather `rows` rows of the (possibly FP32) vocab head into a compact BF16
   matrix: row `r` of the output is source row `rows_index[r]`, converted
   when the source is FP32. Used to build the reduced draft head. */
extern "C" __global__ void hy4_model_head_gather(
    const void* src,__nv_bfloat16* out,const unsigned* rows_index,
    unsigned rows,unsigned h,unsigned weight_f32) {
    unsigned row=blockIdx.y;
    if(row>=rows)return;
    unsigned d=blockIdx.x*blockDim.x+threadIdx.x;
    if(d>=h)return;
    size_t at=(size_t)rows_index[row]*h+d;
    float v=weight_f32?((const float*)src)[at]:(float)((const __nv_bfloat16*)src)[at];
    out[(size_t)row*h+d]=__float2bfloat16_rn(v);
}
/* Argmax over a compacted vocabulary, emitting the GLOBAL token id through
   the remap table: remap[argmax(logits)]. Same tie-break as
   hy4_model_argmax (lowest index wins). */
extern "C" __global__ void hy4_model_argmax_remap(
    const float* logits,const unsigned* remap,unsigned* out,unsigned vocab) {
    __shared__ float values[256];
    __shared__ unsigned indices[256];
    unsigned lane=threadIdx.x,best=0;float value=logits[0];
    for(unsigned i=lane;i<vocab;i+=blockDim.x)if(logits[i]>value) {value=logits[i];best=i;}
    values[lane]=value;indices[lane]=best;__syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(lane<stride) {
            float other=values[lane+stride];unsigned index=indices[lane+stride];
            if(other>values[lane] || (other==values[lane] && index<indices[lane])) {
                values[lane]=other;indices[lane]=index;
            }
        }
        __syncthreads();
    }
    if(!lane)*out=remap[indices[0]];
}
extern "C" __global__ void hy4_model_norm(
    const __nv_bfloat16* x,const __nv_bfloat16* weight,__nv_bfloat16* out,unsigned h,float eps) {
    x+=(size_t)blockIdx.x*h;out+=(size_t)blockIdx.x*h;
    __shared__ float values[256];float ss=0.f;
    for(unsigned d=threadIdx.x;d<h;d+=blockDim.x) {float v=(float)x[d];ss+=v*v;}
    values[threadIdx.x]=ss;__syncthreads();
    for(int n=128;n;n>>=1) {
        if(threadIdx.x<n)values[threadIdx.x]+=values[threadIdx.x+n];__syncthreads();
    }
    float inv=rsqrtf(values[0]/h+eps);
    for(unsigned d=threadIdx.x;d<h;d+=blockDim.x)
        out[d]=__float2bfloat16_rn((float)x[d]*inv*(float)weight[d]);
}
extern "C" __global__ void hy4_model_head(
    const __nv_bfloat16* x,const void* weight,float* logits,unsigned vocab,unsigned h,unsigned weight_f32) {
    unsigned n=blockIdx.x*8+threadIdx.x/32;if(n>=vocab)return;
    float sum=hy4_dense_dot(x,weight,n,h,weight_f32);
    if(threadIdx.x%32==0)logits[n]=sum;
}
/* Batched vocab head for multi-lane drafting: one pass over the weight
   rows serves every lane. Each warp owns one vocab row n, reads its weight
   row once, and accumulates the dot against every lane's input row (input
   rows are tiny and L2-resident). The per-element accumulation order for
   each lane matches hy4_model_head exactly. Output is transposed
   [n * lanes + lane] so each rank's shard of all lanes stays contiguous
   for one exchange. Requires h % 256 == 0 and lanes <= 4. */
extern "C" __global__ void hy4_model_head_batch(
    const __nv_bfloat16* x,const __nv_bfloat16* weight,float* logits,
    unsigned vocab,unsigned h,unsigned lanes) {
    unsigned n=blockIdx.x*8+threadIdx.x/32;
    if(n>=vocab)return;
    unsigned lane=threadIdx.x%32;
    float acc[4]={0.f,0.f,0.f,0.f};
    for(unsigned col=lane*8;col<h;col+=256) {
        uint4 wv=*(const uint4*)(weight+(size_t)n*h+col);
        const unsigned wr[4]={wv.x,wv.y,wv.z,wv.w};
        float w[8];
        #pragma unroll
        for(unsigned j=0;j<4;j++) {
            float2 b=__bfloat1622float2(*((const __nv_bfloat162*)&wr[j]));
            w[2*j]=b.x;w[2*j+1]=b.y;
        }
        for(unsigned c=0;c<lanes;c++) {
            uint4 xv=*(const uint4*)(x+(size_t)c*h+col);
            const unsigned xr[4]={xv.x,xv.y,xv.z,xv.w};
            #pragma unroll
            for(unsigned j=0;j<4;j++) {
                float2 a=__bfloat1622float2(*((const __nv_bfloat162*)&xr[j]));
                acc[c]+=a.x*w[2*j];acc[c]+=a.y*w[2*j+1];
            }
        }
    }
    for(unsigned c=0;c<lanes;c++) {
        float s=hy4_warp_sum(acc[c]);
        if(lane==0)logits[(size_t)n*lanes+c]=s;
    }
}
/* Per-lane argmax over transposed logits [vocab][lanes] written by
   hy4_model_head_batch: block x indexes the lane, the walk strides lanes.
   When remap is non-null the winner is mapped back to its global token id.
   Same lowest-index tie-break as hy4_model_argmax. */
extern "C" __global__ void hy4_model_argmax_batch_t(
    const float* logits,const unsigned* remap,unsigned* out,
    unsigned vocab,unsigned lanes) {
    unsigned owner=blockIdx.x;
    if(owner>=lanes)return;
    __shared__ float values[256];
    __shared__ unsigned indices[256];
    unsigned lane=threadIdx.x,best=0;float value=logits[owner];
    for(unsigned v=lane;v<vocab;v+=blockDim.x) {
        float x=logits[(size_t)v*lanes+owner];
        if(x>value) {value=x;best=v;}
    }
    values[lane]=value;indices[lane]=best;__syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(lane<stride) {
            float other=values[lane+stride];unsigned index=indices[lane+stride];
            if(other>values[lane] || (other==values[lane] && index<indices[lane])) {
                values[lane]=other;indices[lane]=index;
            }
        }
        __syncthreads();
    }
    if(!lane)out[owner]=remap?remap[indices[0]]:indices[0];
}
extern "C" __global__ void hy4_model_argmax(const float* logits,unsigned* out,unsigned vocab) {
    __shared__ float values[256];
    __shared__ unsigned indices[256];
    unsigned lane=threadIdx.x,best=0;float value=logits[0];
    for(unsigned i=lane;i<vocab;i+=blockDim.x)if(logits[i]>value) {value=logits[i];best=i;}
    values[lane]=value;indices[lane]=best;__syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(lane<stride) {
            float other=values[lane+stride];unsigned index=indices[lane+stride];
            if(other>values[lane] || (other==values[lane] && index<indices[lane])) {
                values[lane]=other;indices[lane]=index;
            }
        }
        __syncthreads();
    }
    if(!lane)*out=indices[0];
}
extern "C" __global__ void hy4_model_argmax_batch(
    const float* logits,unsigned* out,unsigned vocab,unsigned rows) {
    unsigned row=blockIdx.x;
    if(row>=rows)return;
    const float* x=logits+(size_t)row*vocab;
    __shared__ float values[256];
    __shared__ unsigned indices[256];
    unsigned lane=threadIdx.x,best=0;float value=x[0];
    for(unsigned i=lane;i<vocab;i+=blockDim.x)if(x[i]>value) {value=x[i];best=i;}
    values[lane]=value;indices[lane]=best;__syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(lane<stride) {
            float other=values[lane+stride];unsigned index=indices[lane+stride];
            if(other>values[lane] || (other==values[lane] && index<indices[lane])) {
                values[lane]=other;indices[lane]=index;
            }
        }
        __syncthreads();
    }
    if(!lane)out[row]=indices[0];
}
