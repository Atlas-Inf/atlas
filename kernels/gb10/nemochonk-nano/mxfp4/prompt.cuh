// SPDX-License-Identifier: AGPL-3.0-only
// Large prompt path. All activation and weight indices are row-major unless
// otherwise noted. Scales are checkpoint E8M0, one byte per 32 MX elements.
#pragma once
extern "C" __global__ void nano_expand(const unsigned char *w,const unsigned char *sc,B *out,int size){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<size) out[i]=B(ink_e4m3(w[i])*__uint_as_float(unsigned(sc[i/32])<<23));
}
// GPU-only counting sort. Layout: 512 cursors, tile count, 3 padding ints,
// row descriptors [max_tiles,3], original token-slot indices [M*10].
extern "C" __global__ void nano_count(const int *ids,int *meta,int slots) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<slots) atomicAdd(meta+ids[i],1);
}
extern "C" __global__ void nano_scan(int *meta,int width) {
    __shared__ int2 scan[512];
    int e=threadIdx.x,n=meta[e];
    int2 v=make_int2(n,(n+width-1)/width);
    scan[e]=v;
    for(int d=1;d<512;d*=2) {
        __syncthreads();
        int2 a=e>=d?scan[e-d]:make_int2(0,0);
        __syncthreads();
        v.x+=a.x; v.y+=a.y;
        scan[e]=v;
    }
    if(e==511) meta[512]=v.y;
    meta[e]=v.x-n;
    int base=v.y-(n+width-1)/width;
    for(int j=0;j<n;j+=width) {
        int *desc=meta+516+3*(base+j/width);
        desc[0]=e; desc[1]=v.x-n+j; desc[2]=min(n-j,width);
    }
}
extern "C" __global__ void nano_scatter(const int *ids,int *meta,int slots,int tiles){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<slots) meta[516+3*tiles+atomicAdd(meta+ids[i],1)]=i;
}
__device__ __forceinline__ void nano_mma(float *v,unsigned a0,unsigned a1,unsigned a2,unsigned a3,
                                         unsigned b0,unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
// Eight packed nibbles -> four BF16 pairs. No materialized expert matrices.
__device__ __forceinline__ uint4 mx8(unsigned data,unsigned s){
    unsigned h[4];
    asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3},%4; "
        "cvt.rn.f16x2.e2m1x2 %0,b0; cvt.rn.f16x2.e2m1x2 %1,b1; "
        "cvt.rn.f16x2.e2m1x2 %2,b2; cvt.rn.f16x2.e2m1x2 %3,b3; }"
        : "=r"(h[0]),"=r"(h[1]),"=r"(h[2]),"=r"(h[3]): "r"(data));
    unsigned u[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        float2 a=__half22float2(*reinterpret_cast<const __half2*>(&h[j]));
        float scale=__uint_as_float(s<<23);
        auto z=__floats2bfloat162_rn(a.x*scale,a.y*scale);
        u[j]=*reinterpret_cast<unsigned*>(&z);
    }
    return make_uint4(u[0],u[1],u[2],u[3]);
}
// Each warp performs [16 output channels,64 routes]. Both operands use
// the same K permutation, letting a lane load 8 values with one transaction.
template<int N,int K,bool Down,bool STiled=false>
__device__ __forceinline__ void grouped_mx(const B *x,const unsigned char *w,const unsigned char *sc,
                                          const int *meta,B *out) {
    int tile=blockIdx.y;
    if(tile>=meta[512]) return;
    const int *desc=meta+516+tile*3;
    int count=desc[2],expert=desc[0];
    const int *permutation=meta+516+gridDim.y*3+desc[1];
    int g=(threadIdx.x/4)%8,c=threadIdx.x%4;
    int n=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*16;
    int row=expert*N+n+g;
    // A CTA shares each 64x32 activation tile across eight output warps.
    __shared__ uint4 activation[256];
    const int slot=permutation[min(int(threadIdx.x)/4,count-1)]/(Down?1:10);
    float acc[8][4]={};
    #pragma unroll 1
    for(int i=0;i<K;i+=32){
        uint4 data=*(const uint4*)(x+slot*K+i+8*c);
        __syncthreads();
        activation[threadIdx.x]=data;
        __syncthreads();
        uint4 a[2];
        #pragma unroll
        for(int h=0;h<2;h++){
            int r=row+h*8;
            unsigned raw=*(const unsigned*)(w+size_t(r)*(K/2)+i/2+4*c);
            unsigned rn = (unsigned)(n + g + h * 8);
            unsigned kb = (unsigned)(i >> 5);
            unsigned s_val = STiled
                ? sc[(size_t)expert * 98304u + (size_t)(rn >> 7) * 3072u
                     + (size_t)(kb >> 2) * 512u + (size_t)(rn & 127u) * 4u + (kb & 3u)]
                : sc[r*(K/32)+i/32];
            a[h]=mx8(raw,s_val);
        }
        #pragma unroll
        for(int j=0;j<8;j++){
            uint4 v=activation[32*j+4*g+c];
            nano_mma(acc[j],a[0].x,a[1].x,a[0].y,a[1].y,v.x,v.y);
            nano_mma(acc[j],a[0].z,a[1].z,a[0].w,a[1].w,v.z,v.w);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++) {
        #pragma unroll
        for(int z=0;z<2;z++){
            int col=j*8+c*2+z;
            if(col<count) {
                B *y=out+permutation[col]*N+n+g;
                for(int h=0;h<2;h++){
                    B val=B(acc[j][h*2+z]);
                    y[h*8]=Down?val:B(act(float(val)));
                }
            }
        }
    }
}
extern "C" __global__ void nano_grouped(const B *x,const unsigned char *w,const unsigned char *sc,
                                        const int *meta,B *out,int down){
    if(down) grouped_mx<768,4096,true>(x,w,sc,meta,out);
    else grouped_mx<4096,768,false>(x,w,sc,meta,out);
}
extern "C" __global__ void nano_grouped_up_st(const B *x,const unsigned char *w,const unsigned char *sc,
                                              const int *meta,B *out){
    grouped_mx<4096,768,false,true>(x,w,sc,meta,out);
}
// Strict Native prefill w2 reading in-place column-major w2_col [512, 4096, 384] and s2_col [512, 128, 768].
// Bit-identical arithmetic to grouped_mx<768, 4096, true>. Grid: (6, max_tiles(m), 1), Block: (256, 1, 1).
extern "C" __global__ void nano_grouped_down_col(
    const B *x, const unsigned char *w_col, const unsigned char *s_col,
    const int *meta, B *out
) {
    constexpr int N = 768, K = 4096;
    const int tile = blockIdx.y;
    if (tile >= meta[512]) return;
    const int *desc = meta + 516 + tile * 3;
    const int count = desc[2], expert = desc[0];
    const int *permutation = meta + 516 + gridDim.y * 3 + desc[1];
    const int tid = threadIdx.x, warp = tid >> 5, g = (tid / 4) % 8, c = tid % 4;
    const int base = blockIdx.x * 128;
    const int n = base + warp * 16;

    __shared__ uint4 activation[256];
    __shared__ __align__(8) unsigned char s_w[32][72];
    __shared__ unsigned char s_sc[128];

    const int slot = permutation[min(tid / 4, count - 1)];
    const unsigned char *ew = w_col + (size_t)expert * (K * (N / 2)) + (base >> 1);
    const unsigned char *es = s_col + (size_t)expert * ((K / 32) * N) + base;
    float acc[8][4] = {};

    #pragma unroll 1
    for (int i = 0; i < K; i += 32) {
        const uint4 data = *(const uint4*)(x + (size_t)slot * K + i + 8 * c);
        const int kk = tid >> 3, c8 = tid & 7;
        const uint2 wv = *reinterpret_cast<const uint2*>(ew + (size_t)(i + kk) * (N / 2) + c8 * 8);
        __syncthreads();
        activation[tid] = data;
        *reinterpret_cast<uint2*>(&s_w[kk][c8 * 8]) = wv;
        if (tid < 128) s_sc[tid] = es[(size_t)(i >> 5) * N + tid];
        __syncthreads();
        uint4 a[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int ln = warp * 16 + g + h * 8;
            const int p = ln >> 1, sh = (ln & 1) * 4;
            unsigned raw = 0u;
            #pragma unroll
            for (int k8 = 0; k8 < 8; k8++) {
                raw |= (((unsigned)s_w[8 * c + k8][p] >> sh) & 0xFu) << (4 * k8);
            }
            a[h] = mx8(raw, s_sc[ln]);
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint4 v = activation[32 * j + 4 * g + c];
            nano_mma(acc[j], a[0].x, a[1].x, a[0].y, a[1].y, v.x, v.y);
            nano_mma(acc[j], a[0].z, a[1].z, a[0].w, a[1].w, v.z, v.w);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int z = 0; z < 2; z++) {
            const int col = j * 8 + c * 2 + z;
            if (col < count) {
                B *y = out + (size_t)permutation[col] * N + n + g;
                y[0] = B(acc[j][z]);
                y[8] = B(acc[j][2 + z]);
            }
        }
    }
}
