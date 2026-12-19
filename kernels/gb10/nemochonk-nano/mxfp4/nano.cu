// SPDX-License-Identifier: AGPL-3.0-only
// TP1, row-major. One stream owns the persistent state for a conversation.
// See Mistral's Mistral5-NemoChonk-Preview wide_residual, gdp and moe.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
extern "C" __global__ void nano_embed(const B *table,const int *ids,B *res) {
    int t=blockIdx.x;
    for(int i=threadIdx.x;i<D;i+=256) {
        B x=table[(size_t)ids[t]*D+i];
        for(int s=0;s<3;s++) res[(t*3+s)*D+i]=x;
    }
}
// Fused stream combination + RMS. Optional second reader sees pre-mixer residuals.
extern "C" __global__ void nano_read(const B *res,const B *read,const B *w,B *out,
                                    const B *r2,const B *w2,B *o2) {
    int t=blockIdx.x;
    if(blockIdx.y) { read=r2; w=w2; out=o2; }
    float f[3],x[12],s=0;
    for(int j=0;j<3;j++) f[j]=float(B(sig(float(read[j]))));
    #pragma unroll
    for(int z=0;z<12;z++) {
        int i=threadIdx.x+256*z;
        float a=0;
        for(int j=0;j<3;j++) a=fmaf(f[j],float(res[(3*t+j)*D+i]),a);
        x[z]=a; s+=a*a;
    }
    float inv=rsqrtf(sum256(s)/D+1.e-5f);
    for(int z=0;z<12;z++){
        int i=threadIdx.x+256*z;
        out[t*D+i]=B(x[z]*inv*float(w[i]));
    }
}
// Finish the previous sublayer and feed the next one from registers.
// Round the residual once before both consumers, exactly as write + read.
extern "C" __global__ void nano_transition(B *res,const B *a,const B *b,
    const B *write,const B *retain,const B *read,const B *w,B *out,
    const B *r2,const B *w2,B *o2) {
    int t=blockIdx.x;
    float wr[3],keep[3],f[3],h[3],x[12],y[12],s=0,d=0;
    for(int j=0;j<3;j++) {
        wr[j]=2.f*sig(float(write[j]));
        keep[j]=1.f-.1f*sig(-float(retain[j]));
        f[j]=float(B(sig(float(read[j]))));
        h[j]=r2?float(B(sig(float(r2[j])))):0;
    }
    #pragma unroll
    for(int z=0;z<12;z++) {
        int i=threadIdx.x+256*z;
        float v=float(a[t*D+i])+(b?float(b[t*D+i]):0.f);
        float l=0,m=0;
        #pragma unroll
        for(int j=0;j<3;j++) {
            B *p=res+(3*t+j)*D+i;
            B value=B(fmaf(wr[j],v,keep[j]*float(*p)));
            *p=value;
            l=fmaf(f[j],float(value),l);
            m=fmaf(h[j],float(value),m);
        }
        x[z]=l; s+=l*l; y[z]=m; d+=m*m;
    }
    float inv=rsqrtf(sum256(s)/D+1.e-5f);
    float inv2=r2?rsqrtf(sum256(d)/D+1.e-5f):0.f;
    for(int z=0;z<12;z++){
        int i=threadIdx.x+256*z;
        out[t*D+i]=B(x[z]*inv*float(w[i]));
        if(r2) o2[t*D+i]=B(y[z]*inv2*float(w2[i]));
    }
}
extern "C" __global__ void nano_write(B *res,const B *a,const B *b,const B *write,const B *retain) {
    int i=blockIdx.x*256+threadIdx.x, j=(i/D*3)*D+i%D;
    float v=float(a[i])+(b?float(b[i]):0.f);
    #pragma unroll
    for(int s=0;s<3;s++){
        float old=float(res[j+s*D]);
        res[j+s*D]=B(fmaf(2.f*sig(float(write[s])),v,(1.f-.1f*sig(-float(retain[s])))*old));
    }
}
extern "C" __global__ void nano_relu(B *x) {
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
    gdp_step(q,k,v,beta,decay,alog,bias,state,y,saved,rows);
}
extern "C" __global__ void nano_gdp_lanes(const B *q,const B *k,const B *v,const B *beta,
    const B *decay,const B *alog,const B *bias,float *state,float *y,float *saved,const int *p) {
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
    for(int i=0;i<4;i++) a[i]=src[col+32*i];
    q+=t*3072; k+=t*9216; v+=t*4608; beta+=t*72; decay+=t*24; y+=t*1536;
    for(int row=0;row<2;row++){
        int head=row*H+h;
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
        float *dst=(row==0?src:alt)+col;
        for(int i=0;i<4;i++) dst[32*i]=a[i];
        float dot=0,n=0;
        for(int i=0;i<4;i++) {
            float x=float(q[head*128+32*i+lane]); dot+=a[i]*x; n+=x*x;
        }
        float z=sum32(dot)*rsqrtf((sum32(n)+1.e-6f)*128.f);
        if(!lane) y[head*64+c]=z;
    }
}
extern "C" __global__ void nano_gate(const float *y,const B *gate,const B *norm,B *out) {
    int i=blockIdx.x*64+threadIdx.x;
    float g=float(gate[i]), z=float(B(y[i]))*g*sig(g);
    __shared__ float p[2];
    float n=sum32(z*z);
    if(!(threadIdx.x%32)) p[threadIdx.x/32]=n;
    __syncthreads();
    out[i]=B(z*rsqrtf((p[0]+p[1])/64.f+1.e-5f)*float(norm[i%1536]));
}
// Bias changes the selection, never the mixture. Sort descending with stable id ties.
extern "C" __global__ void nano_route(const float *logits,const float *bias,int *ids,float *mix) {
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
extern "C" __global__ void nano_combine(const B *values,const float *mix,const B *norm,B *out) {
    int t=blockIdx.x;
    float a[3]={},n=0;
    for(int j=0;j<3;j++) {
        int i=threadIdx.x+256*j;
        for(int s=10*t;s<10*t+10;s++) a[j]+=mix[s]*float(values[s*768+i]);
        a[j]=float(B(a[j])); n+=a[j]*a[j];
    }
    float inv=rsqrtf(sum256(n)/768.f+1.e-5f);
    for(int j=0;j<3;j++) {
        int i=threadIdx.x+256*j;
        out[t*768+i]=B(a[j]*inv*float(norm[i]));
    }
}
// Learned LayerNorm for the DSA indexer. In-place supported.
extern "C" __global__ void nano_ln(const B *x,const B *w,const B *b,B *out,int dim) {
    int t=blockIdx.x;
    float s=0, v=0;
    for(int i=threadIdx.x;i<dim;i+=256) s+=float(x[t*dim+i]);
    float mean=sum256(s)/dim;
    for(int i=threadIdx.x;i<dim;i+=256) {float a=float(x[t*dim+i])-mean;v+=a*a;}
    float inv=rsqrtf(sum256(v)/dim+1.e-6f);
    for(int i=threadIdx.x;i<dim;i+=256)
        out[t*dim+i]=B((float(x[t*dim+i])-mean)*inv*float(w[i])+float(b[i]));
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
    __shared__ float best[32]; __shared__ int ids[32];
    int row=blockIdx.x, t=threadIdx.x, id=0;
    float v=-INFINITY;
    const float *row_logits=logits+(size_t)row*262144;
    const float *row_screen=screen?screen+(size_t)row*2048:nullptr;
    const unsigned *row_cnt=counts+(size_t)row*2;
    const unsigned *row_cand=candidates+(size_t)row*2048;
    int a=row_screen?min(512u,row_cnt[0]):0, n=row_screen?a+min(1536u,row_cnt[1]):262144;
    for(int i=t;i<n;i+=1024){
        int j=row_screen?row_cand[i<a?i:512+i-a]:i;
        float z=row_screen?row_screen[i]:row_logits[j];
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

// Match dense_gemv_bf16_fp32out's accumulation order, including the two
// warps per output. Reuse every weight load across the verifier pair.
// The screened variant gathers a bounded list and writes compact FP32 logits.
template<int M, bool Screen>
__device__ __forceinline__ void vocab_dot(const B *x,const B *w,float *out,
                                          const unsigned *counts,const unsigned *ids) {
    int lane=threadIdx.x%64, group=threadIdx.x/64;
    int row=blockIdx.y, i=4*blockIdx.x+group, token=i;
    bool valid=true;
    int stride=262144;
    if constexpr(Screen) {
        unsigned a=min(counts[2*row],512u), b=min(counts[2*row+1],1536u);
        valid=i<a+b;
        token=valid?ids[row*2048+(i<a?i:512+i-a)]:0;
        stride=2048;
        x+=row*D;
        out+=row*stride;
    }
    float acc[M]={};
    if(valid) {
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
    }
    __shared__ float scratch[M][8];
    #pragma unroll
    for(int t=0;t<M;t++) {
        for(int d=16;d;d>>=1) acc[t]+=__shfl_down_sync(0xffffffff,acc[t],d);
        if(!(lane%32)) scratch[t][threadIdx.x/32]=acc[t];
    }
    __syncthreads();
    if(!lane && valid) {
        for(int t=0;t<M;t++) out[t*stride+i]=scratch[t][2*group]+scratch[t][2*group+1];
    }
}
extern "C" __global__ void nano_head_pair(const B *x,const B *w,float *out) {
    vocab_dot<2,false>(x,w,out,nullptr,nullptr);
}
extern "C" __global__ void nano_refine(const B *x,const B *w,float *out,
                                      const unsigned *counts,const unsigned *ids) {
    vocab_dot<1,true>(x,w,out,counts,ids);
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
#include "gdp_chunk_tc.cuh"
