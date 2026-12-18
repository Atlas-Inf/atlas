// SPDX-License-Identifier: AGPL-3.0-only
// Tensor-core sparse MQA and indexer. The existing exact radix selector
// determines the 2048 visible positions independently for each causal row.
#pragma once
__device__ __forceinline__ unsigned pair_b(const B* b) {
    return *reinterpret_cast<const unsigned*>(b);
}
// Each warp reuses 16 cache keys for 16 queries times four routing heads.
// Rows are local to a score window; the final partial window is masked.
extern "C" __global__ void nano_index_tile(const B *q,const B *g,const B *cache,float *scores,
                                          const int *pos,int cap,int start,int rows){
    const int lane=threadIdx.x%32,c=lane%4,r=lane/4;
    int col=(blockIdx.x*4+threadIdx.x/32)*16;
    int row=blockIdx.y*16;
    int end=pos[0]+start+rows;
    if(end<=2048 || col>=end || row>=rows) return;
    float totals[2][4]={};
    #pragma unroll
    for(int h=0;h<4;h++){
        float dot[2][4]={};
        int i0=start+min(row+r,rows-1), i1=start+min(row+8+r,rows-1);
        #pragma unroll
        for(int k=0;k<128;k+=16){
            int offset=k+2*c;
            const B *a=q+(i0*4+h)*128+offset;
            const B *b=q+(i1*4+h)*128+offset;
            #pragma unroll
            for(int j=0;j<2;j++){
                int key=min(col+j*8+r,end-1);
                const B *v=cache+key*640+512+offset;
                nano_mma(dot[j],pair_b(a),pair_b(b),pair_b(a+8),pair_b(b+8),pair_b(v),pair_b(v+8));
            }
        }
        for(int j=0;j<2;j++) for(int z=0;z<4;z++)
            totals[j][z]+=fmaxf(dot[j][z],0.f)*float(g[(z<2?i0:i1)*4+h]);
    }
    for(int j=0;j<2;j++) for(int z=0;z<4;z++){
        int i=row+r+8*(z/2),k=col+j*8+c*2+(z%2);
        int visible=pos[0]+start+i+1;
        if(i<rows && visible>2048 && k<visible) scores[i*cap+k]=totals[j][z];
    }
}
extern "C" __global__ void nano_window_select(const float *scores,int *ids,const int *pos,int cap,int start){
    int i=blockIdx.x,t=i+start,n=pos[0]+t+1;
    if(n>2048) qsa_radix_select(scores+i*cap,ids+t*2048,n,2048,1,n,n);
}
// Each partition shares its K and V loads across all 16 heads. Keep a
// stable FP32 partition sum and maximum. Only the PV tensor-core inputs
// round to BF16. Compatible with the decode merge kernel.
// Flash accumulates all partitions in registers. A running maximum
// rescales each numerator and denominator before advancing to the next
// partition. One CTA owns a whole query and writes BF16 just once.
template<bool Online> __device__ __forceinline__ void nano_attention(const B *q,const B *cache,const int *ids,
                                           const int *pos,float *partial,B *out){
    const int t=blockIdx.y,visible=pos[0]+t+1;

    int tid=threadIdx.x,warp=tid/32,lane=tid%32,c=lane%4,g=lane/4;
    __shared__ int off[128];
    __shared__ float scores[16][128];
    __shared__ __align__(16) B probabilities[16][128];
    __shared__ __align__(16) B value[64][264];
    __shared__ float max0[16],den[16],old[16],next[16];
    if(Online && tid<16){ max0[tid]=-INFINITY; den[tid]=0; }
    float result[4][4]={};
    int end=min(visible,2048);
    int first=Online ? 0 : blockIdx.x;
    if(!Online) end=min(end,(first+1)*128);
    #pragma unroll 1
    for(int part=first;part*128<end;part++){
        int count=min(visible-part*128,128);
        if(Online) __syncthreads();
        if(tid<128) {
            int j=128*part+min(tid,count-1);
            off[tid]=(visible>2048?ids[t*2048+j]:j)*640;
        }
        __syncthreads();
        float dot[2][4]={};
        #pragma unroll 4
        for(int k=0;k<256;k+=16){
            int o=k+2*c;
            const B *a=q+(16*t+g)*256+o;
            for(int j=0;j<2;j++){
                const B *b=cache+off[warp*16+j*8+g]+o;
                nano_mma(dot[j],pair_b(a),pair_b(a+2048),pair_b(a+8),pair_b(a+2056),pair_b(b),pair_b(b+8));
            }
        }
        for(int j=0;j<2;j++) for(int z=0;z<4;z++){
            int idx=warp*16+8*j+c*2+z%2;
            scores[g+8*(z/2)][idx]=idx<count?dot[j][z]*.0625f:-INFINITY;
        }
        __syncthreads();
        for(int h=warp;h<16;h+=8){
            float mx=-INFINITY,s=0;
            for(int j=lane;j<128;j+=32) mx=fmaxf(mx,scores[h][j]);
            for(int d=16;d;d>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
            for(int j=lane;j<128;j+=32){
                float e=expf(scores[h][j]-mx);
                probabilities[h][j]=B(e);
                s+=e;
            }
            s=sum32(s);
            if(!lane && !Online){
                float *p=partial+((t*16+h)*16+part)*258;
                p[256]=mx; p[257]=s;
            } else if(lane==0){
                float m=fmaxf(mx,max0[h]);
                float a=expf(max0[h]-m), b=expf(mx-m);
                old[h]=a; next[h]=b;
                den[h]=a*den[h]+b*s;
                max0[h]=m;
            }
        }
        float pv[4][4]={};
        for(int base=0;base<128;base+=64){
            __syncthreads();
            for(int j=warp;j<64;j+=8){
                *(uint4*)&value[j][lane*8]=*(const uint4*)(cache+off[base+j]+256+lane*8);
            }
            __syncthreads();
            #pragma unroll
            for(int k=0;k<64;k+=16){
                const B *a=&probabilities[g][base+k+2*c];
                for(int j=0;j<4;j++){
                    unsigned lo,hi;
                    unsigned addr=__cvta_generic_to_shared(&value[k+lane%16][warp*32+8*j]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                            : "=r"(lo),"=r"(hi):"r"(addr));
                    nano_mma(pv[j],pair_b(a),pair_b(a+1024),pair_b(a+8),pair_b(a+1032),lo,hi);
                }
            }
        }
        for(int j=0;j<4;j++) for(int z=0;z<4;z++){
            int h=g+8*(z/2);
            if(Online) result[j][z]=old[h]*result[j][z]+next[h]*pv[j][z];
            else partial[((t*16+h)*16+part)*258+warp*32+j*8+2*c+z%2]=pv[j][z];
        }
    }
    if(Online){
        for(int j=0;j<4;j++) for(int z=0;z<4;z++){
            int h=g+8*(z/2);
            out[(t*16+h)*256+warp*32+j*8+2*c+z%2]=B(result[j][z]/den[h]);
        }
    }
}
extern "C" __global__ void nano_prompt_mqa(const B *q,const B *cache,const int *ids,
                                           const int *pos,float *out){
    nano_attention<false>(q,cache,ids,pos,out,nullptr);
}
extern "C" __global__ void nano_online_mqa(const B *q,const B *cache,const int *ids,
                                           const int *pos,B *out){
    nano_attention<true>(q,cache,ids,pos,nullptr,out);
}
