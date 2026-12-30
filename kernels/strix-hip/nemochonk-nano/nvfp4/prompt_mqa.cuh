// SPDX-License-Identifier: AGPL-3.0-only
// Tensor-core sparse MQA and indexer. The existing exact radix selector
// determines the 2048 visible positions independently for each causal row.
#pragma once
__device__ __forceinline__ unsigned pair_b(const B* b) {
    return *reinterpret_cast<const unsigned*>(b);
}

// ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16, lane-exact on wave32:
// lanes 0..7 address matrix 0 rows and lanes 8..15 matrix 1 rows; lane l
// receives column l/4 at rows 2*(l%4) (low half) and 2*(l%4)+1 (high half).
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& lo, uint32_t& hi, const void* p) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const unsigned char* lo0 = atlas_emu::row_of(p, 2 * (lane & 3));
    const unsigned char* hi0 = atlas_emu::row_of(p, 2 * (lane & 3) + 1);
    const unsigned char* lo1 = atlas_emu::row_of(p, 8 + 2 * (lane & 3));
    const unsigned char* hi1 = atlas_emu::row_of(p, 8 + 2 * (lane & 3) + 1);
    const int byte_off = 2 * (lane >> 2);
    const uint32_t a0 = *reinterpret_cast<const uint16_t*>(lo0 + byte_off);
    const uint32_t b0 = *reinterpret_cast<const uint16_t*>(hi0 + byte_off);
    const uint32_t a1 = *reinterpret_cast<const uint16_t*>(lo1 + byte_off);
    const uint32_t b1 = *reinterpret_cast<const uint16_t*>(hi1 + byte_off);
    lo = a0 | (b0 << 16);
    hi = a1 | (b1 << 16);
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
// Exact 2-pass coalesced top-2048 selector (bit-identical to qsa_radix_select).
// Pass 1 builds a 12-bit MSD histogram (4096 bins) with coalesced reads; Pass 2 collects
// strictly-greater indices plus the boundary bucket in SMEM, resolves ties via SMEM bitonic
// sort, and emits ascending sorted indices. Falls back to qsa_radix_select if boundary > 2048.
static __device__ __forceinline__ void nano_fast_topk2048(
    const float* __restrict__ scores, int* __restrict__ sel, int n
) {
    __shared__ union {
        unsigned int hist[4096];
        struct {
            unsigned int k[2048];
            int b[2048];
        } tie;
    } sm;
    __shared__ int s_sel[2048];
    __shared__ int s_b0, s_need0, s_hist_b0, s_out, s_tie;

    const int tid = threadIdx.x; // blockDim.x == 1024
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm.hist[tid + i * 1024] = 0u;
    __syncthreads();

    // Pass 1: 12-bit MSD histogram with 128-bit coalesced loads (when 16B-aligned) and
    // warp-aggregated __match_any_sync + register zero-bin accumulation (100% bit-exact).
    const int lane = tid & 31;
    unsigned int zeros = 0u;
    auto hist_val = [&](float fv) {
        const unsigned int bin = qsa_rank_key_u32(fv) >> 20;
        const unsigned long long active = 0xffffffffULL;
        const unsigned int same = (unsigned int)__match_any_sync(active, bin);
        if (lane == (__ffs(same) - 1)) {
            if (bin == 0x800u) zeros += (unsigned int)__popc(same);
            else atomicAdd(&sm.hist[bin], (unsigned int)__popc(same));
        }
    };
    if (((unsigned long long)scores & 15ull) == 0ull) {
        const int n4 = n >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(scores);
        for (int i4 = tid; i4 < n4; i4 += 1024) {
            const float4 v = s4[i4];
            hist_val(v.x); hist_val(v.y); hist_val(v.z); hist_val(v.w);
        }
        const int tail0 = n4 << 2;
        if (tail0 + tid < n) hist_val(scores[tail0 + tid]);
    } else {
        for (int i = tid; i < n; i += 1024) hist_val(scores[i]);
    }
    if (zeros) atomicAdd(&sm.hist[0x800u], zeros);
    __syncthreads();

    if (tid < 32) {
        int chunk_sum = 0;
        const int hi = 4095 - tid * 128;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) chunk_sum += (int)sm.hist[hi - i];
        int excl = chunk_sum;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, excl, d);
            if (tid >= d) excl += v;
        }
        const int before = excl - chunk_sum;
        if (before < 2048 && excl >= 2048) {
            int rem = 2048 - before;
            for (int i = 0; i < 128; ++i) {
                const int bin = hi - i;
                const int c = (int)sm.hist[bin];
                if (c >= rem) {
                    s_b0 = bin;
                    s_need0 = rem;
                    s_hist_b0 = c;
                    break;
                }
                rem -= c;
            }
        }
    }
    if (tid == 0) { s_out = 0; s_tie = 0; }
    __syncthreads();

    if (s_hist_b0 > 2048) {
        qsa_radix_select(scores, sel, n, 2048, 1, n, n);
        return;
    }

    const unsigned int b0 = (unsigned int)s_b0;
    const int need0 = s_need0;

    // Pass 2: single coalesced gather of strictly-greater + boundary bucket into SMEM.
    auto gather_val = [&](int idx, float fv) {
        const unsigned int k = qsa_rank_key_u32(fv);
        const unsigned int bin = k >> 20;
        if (bin > b0) {
            s_sel[atomicAdd(&s_out, 1)] = idx;
        } else if (bin == b0) {
            const int slot = atomicAdd(&s_tie, 1);
            sm.tie.k[slot] = k;
            sm.tie.b[slot] = idx;
        }
    };
    if (((unsigned long long)scores & 15ull) == 0ull) {
        const int n4 = n >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(scores);
        for (int i4 = tid; i4 < n4; i4 += 1024) {
            const float4 v = s4[i4];
            const int base = i4 << 2;
            gather_val(base, v.x);
            gather_val(base + 1, v.y);
            gather_val(base + 2, v.z);
            gather_val(base + 3, v.w);
        }
        const int tail0 = n4 << 2;
        if (tail0 + tid < n) gather_val(tail0 + tid, scores[tail0 + tid]);
    } else {
        for (int i = tid; i < n; i += 1024) gather_val(i, scores[i]);
    }
    __syncthreads();

    // Pad unused boundary slots with sentinel (k=0, b=INT_MAX) and bitonic-sort (k DESC, b ASC).
    const int ntie = s_tie;
    if (tid >= ntie) { sm.tie.k[tid] = 0u; sm.tie.b[tid] = 0x7fffffff; }
    if (tid + 1024 >= ntie) { sm.tie.k[tid + 1024] = 0u; sm.tie.b[tid + 1024] = 0x7fffffff; }

    for (int size = 2; size <= 2048; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int p = 2 * tid - (tid & (stride - 1));
            const int q = p ^ stride;
            const bool asc = ((p & size) == 0);
            const unsigned int kp = sm.tie.k[p], kq = sm.tie.k[q];
            const int bp = sm.tie.b[p], bq = sm.tie.b[q];
            const bool p_after_q = (kp != kq) ? (kp < kq) : (bp > bq);
            const bool swap = asc ? p_after_q : !p_after_q;
            if (swap) {
                sm.tie.k[p] = kq; sm.tie.b[p] = bq;
                sm.tie.k[q] = kp; sm.tie.b[q] = bp;
            }
        }
    }
    __syncthreads();

    const int base_out = s_out;
    if (tid < need0) s_sel[base_out + tid] = sm.tie.b[tid];
    if (tid + 1024 < need0) s_sel[base_out + tid + 1024] = sm.tie.b[tid + 1024];

    // Sort all 2048 selected indices ascending (bit-identical to qsa_radix_select).
    for (int size = 2; size <= 2048; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int p = 2 * tid - (tid & (stride - 1));
            const int q = p ^ stride;
            const bool asc = ((p & size) == 0);
            const int vp = s_sel[p], vq = s_sel[q];
            if (asc ? (vp > vq) : (vp < vq)) {
                s_sel[p] = vq;
                s_sel[q] = vp;
            }
        }
    }
    __syncthreads();
    sel[tid] = s_sel[tid];
    sel[tid + 1024] = s_sel[tid + 1024];
}

extern "C" __global__ void nano_window_select(const float *scores,int *ids,const int *pos,int cap,int start){
    int i=blockIdx.x,t=i+start,n=pos[0]+t+1;
    if(n>2048) nano_fast_topk2048(scores+(size_t)i*cap,ids+(size_t)t*2048,n);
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
                    ldmatrix_x2_trans(lo,hi,&value[k+lane%16][warp*32+8*j]);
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
// Portable online MQA entry: the generic tensor-core attention path above,
// with no cp.async or SM121-only tiling.
extern "C" __global__ void nano_online_mqa(
    const B *q, const B *cache, const int *ids, const int *pos, B *out
) {
    nano_attention<true>(q, cache, ids, pos, nullptr, out);
}
