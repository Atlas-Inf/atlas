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
        const unsigned int active = __activemask();
        const unsigned int same = __match_any_sync(active, bin);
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
// 64x64 SMEM-staged sparse indexer (16x less cache bandwidth + causal upper-triangle skip).
// Grid: (ceil(end/64), ceil(rows/64), 1), Block: (256, 1, 1). Static SMEM = 34,816 B (2 blocks/SM).
extern "C" __global__ void __launch_bounds__(256, 2) nano_index_tile64(
    const B *__restrict__ q, const B *__restrict__ g, const B *__restrict__ cache,
    float *__restrict__ scores, const int *__restrict__ pos, int cap, int start, int rows
) {
    const int col0 = blockIdx.x * 64, row0 = blockIdx.y * 64;
    if (row0 >= rows) return;
    const int p0 = pos[0];
    const int max_vis = p0 + start + min(row0 + 63, rows - 1) + 1;
    if (max_vis <= 2048 || col0 >= max_vis) return;
    const int end = p0 + start + rows;

    __shared__ __align__(16) B s_k[64][136]; // 17,408 B
    __shared__ __align__(16) B s_q[64][136]; // 17,408 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int wq = warp >> 1, wk = warp & 1;

    // Stage 64 keys ONCE across all 4 heads and all 64 queries.
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int kr = idx >> 4, c8 = (idx & 15) * 8;
        const int key = min(col0 + kr, end - 1);
        *reinterpret_cast<uint4*>(&s_k[kr][c8]) =
            *reinterpret_cast<const uint4*>(cache + (size_t)key * 640 + 512 + c8);
    }

    const int q_lrow = wq * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol = 8 * (lane >> 4);
    const int k_lrow = wk * 32 + (lane & 7);
    const int k_lcol = 8 * ((lane >> 3) & 1);
    const int gi0 = start + min(row0 + wq * 16 + r, rows - 1);
    const int gi1 = start + min(row0 + wq * 16 + 8 + r, rows - 1);

    float totals[4][4] = {};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            const int qr = idx >> 4, c8 = (idx & 15) * 8;
            const int gi = start + min(row0 + qr, rows - 1);
            *reinterpret_cast<uint4*>(&s_q[qr][c8]) =
                *reinterpret_cast<const uint4*>(q + ((size_t)gi * 4 + h) * 128 + c8);
        }
        __syncthreads();
        float dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            unsigned a0, a1, a2, a3;
            const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][k + q_lcol]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned b0, b1;
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[k_lrow + j * 8][k + k_lcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                nano_mma(dot[j], a0, a1, a2, a3, b0, b1);
            }
        }
        const float g0 = float(g[gi0 * 4 + h]), g1 = float(g[gi1 * 4 + h]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            totals[j][0] += fmaxf(dot[j][0], 0.f) * g0;
            totals[j][1] += fmaxf(dot[j][1], 0.f) * g0;
            totals[j][2] += fmaxf(dot[j][2], 0.f) * g1;
            totals[j][3] += fmaxf(dot[j][3], 0.f) * g1;
        }
        if (h < 3) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int i = row0 + wq * 16 + r + 8 * (z >> 1);
            const int col = col0 + wk * 32 + j * 8 + c * 2 + (z & 1);
            const int visible = p0 + start + i + 1;
            if (i < rows && visible > 2048 && col < visible) {
                scores[(size_t)i * cap + col] = totals[j][z];
            }
        }
    }
}

// SM121 FP8 E4M3 64x64 SMEM-staged sparse indexer (2x tensor core throughput, 4 blocks/SM).
// Reads pure BF16 KV cache (no KV format change), quantizes 64 keys once per tile with exact
// per-row amax/448 scales into SMEM, runs mma.sync.m16n8k32.e4m3.e4m3 (4 K-steps per head).
// Matches checkpoint params.json `"fp8_indexer": true`. Grid: (ceil(end/64), ceil(rows/64), 1).
extern "C" __global__ void __launch_bounds__(256, 4) nano_index_tile64_fp8(
    const B *__restrict__ q, const B *__restrict__ g, const B *__restrict__ cache,
    float *__restrict__ scores, const int *__restrict__ pos, int cap, int start, int rows
) {
    const int col0 = blockIdx.x * 64, row0 = blockIdx.y * 64;
    if (row0 >= rows) return;
    const int p0 = pos[0];
    const int max_vis = p0 + start + min(row0 + 63, rows - 1) + 1;
    if (max_vis <= 2048 || col0 >= max_vis) return;
    const int end = p0 + start + rows;

    __shared__ __align__(16) unsigned char s_k[64][144]; // 9,216 B (128 + 16 pad)
    __shared__ __align__(16) unsigned char s_q[64][144]; // 9,216 B
    __shared__ float s_ks[64];                           //   256 B
    __shared__ float s_qs[64];                           //   256 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int wq = warp >> 1, wk = warp & 1;

    // 4 threads per row (64 rows x 4 = 256 threads), 32 elements per thread.
    const int qr_id = tid >> 2, q4 = tid & 3;
    auto quant_row_to_smem = [&](const B* src_row, unsigned char (*dst)[144], float* sc_out) {
        float vals[32];
        float amax = 0.f;
        const uint4* vp = reinterpret_cast<const uint4*>(src_row + q4 * 32);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 raw = vp[u];
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(hb[m]);
                vals[u * 8 + 2 * m] = f.x;
                vals[u * 8 + 2 * m + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float sc = (amax > 0.f) ? (amax * (1.f / 448.f)) : 0.f;
        const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
        if (q4 == 0) sc_out[qr_id] = sc;
        unsigned int w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned short p0_e, p1_e;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p0_e) : "f"(vals[4 * i + 1] * inv), "f"(vals[4 * i + 0] * inv));
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                         : "=h"(p1_e) : "f"(vals[4 * i + 3] * inv), "f"(vals[4 * i + 2] * inv));
            w[i] = (unsigned int)p0_e | ((unsigned int)p1_e << 16);
        }
        uint4* dp = reinterpret_cast<uint4*>(&dst[qr_id][q4 * 32]);
        dp[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dp[1] = make_uint4(w[4], w[5], w[6], w[7]);
    };

    // Quantize 64 keys ONCE across all 4 heads and all 64 queries.
    const int k_key = min(col0 + qr_id, end - 1);
    quant_row_to_smem(cache + (size_t)k_key * 640 + 512, s_k, s_ks);

    const int q_lrow = wq * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol = 16 * (lane >> 4);
    const int k_lrow = wk * 32 + (lane & 7);
    const int k_lcol = 16 * ((lane >> 3) & 1);
    const int gi0 = start + min(row0 + wq * 16 + r, rows - 1);
    const int gi1 = start + min(row0 + wq * 16 + 8 + r, rows - 1);
    const int q_gi = start + min(row0 + qr_id, rows - 1);

    float totals[4][4] = {};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        quant_row_to_smem(q + ((size_t)q_gi * 4 + h) * 128, s_q, s_qs);
        __syncthreads();
        float dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 32) {
            unsigned a0, a1, a2, a3;
            const unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][k + q_lcol]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned b0, b1;
                const unsigned kb = (unsigned)__cvta_generic_to_shared(&s_k[k_lrow + j * 8][k + k_lcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[j][0]), "+f"(dot[j][1]), "+f"(dot[j][2]), "+f"(dot[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const float qs0 = s_qs[wq * 16 + r], qs1 = s_qs[wq * 16 + 8 + r];
        const float g0 = float(g[gi0 * 4 + h]), g1 = float(g[gi1 * 4 + h]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kc = wk * 32 + j * 8 + c * 2;
            const float ks0 = s_ks[kc], ks1 = s_ks[kc + 1];
            totals[j][0] += fmaxf(dot[j][0] * (qs0 * ks0), 0.f) * g0;
            totals[j][1] += fmaxf(dot[j][1] * (qs0 * ks1), 0.f) * g0;
            totals[j][2] += fmaxf(dot[j][2] * (qs1 * ks0), 0.f) * g1;
            totals[j][3] += fmaxf(dot[j][3] * (qs1 * ks1), 0.f) * g1;
        }
        if (h < 3) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int i = row0 + wq * 16 + r + 8 * (z >> 1);
            const int col = col0 + wk * 32 + j * 8 + c * 2 + (z & 1);
            const int visible = p0 + start + i + 1;
            if (i < rows && visible > 2048 && col < visible) {
                scores[(size_t)i * cap + col] = totals[j][z];
            }
        }
    }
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
// Pipelined SMEM-Q + double-buffered cp.async online MQA (64-key partitions).
// Loads Q (8 KB) once per query instead of 16x; overlaps K and V global loads
// with ldmatrix BF16 tensor-core MMAs. Static SMEM = 48,896 B (<= 48 KB).
extern "C" __global__ void __launch_bounds__(256, 2) nano_online_mqa(
    const B *__restrict__ q, const B *__restrict__ cache, const int *__restrict__ ids,
    const int *__restrict__ pos, B *__restrict__ out
){
    const int t = blockIdx.y;
    const int visible = nano_pos(pos, t) + 1;
    cache += nano_bank(pos, t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 3, g = lane >> 2;
    const int wg = warp >> 2, kw = warp & 3;

    __shared__ __align__(16) B s_kv[2][32][264];    // 33,792 B
    __shared__ __align__(16) B s_q[16][264];        //  8,448 B
    __shared__ float s_scores[16][64];              //  4,096 B
    __shared__ __align__(16) B s_probs[16][64];     //  2,048 B
    __shared__ int s_off[64];                       //    256 B
    __shared__ float max0[16], den[16], old_s[16], next_s[16]; // 256 B

    if (tid < 16) { max0[tid] = -INFINITY; den[tid] = 0.f; }
    // Load Q[16][256] once per query block (2 uint4 loads per thread).
    #pragma unroll
    for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int h = idx >> 5, c8 = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&s_q[h][c8]) =
            *reinterpret_cast<const uint4*>(q + (size_t)(t * 16 + h) * 256 + c8);
    }

    auto cp16_kv = [](void* dst, const void* src) {
        const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    };
    auto stage_kv = [&](int buf, int base_k, int kv_off) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int r = idx >> 5, c8 = (idx & 31) * 8;
            cp16_kv(&s_kv[buf][r][c8], cache + s_off[base_k + r] + kv_off + c8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto load_off = [&](int part, int count) {
        if (tid < 64) {
            const int j = 64 * part + min(tid, count - 1);
            s_off[tid] = (visible > 2048 ? ids[(size_t)t * 2048 + j] : j) * 640;
        }
    };

    float result[4][4] = {};
    const int end = min(visible, 2048);
    const int nparts = (end + 63) >> 6;
    if (nparts <= 0) return;

    load_off(0, min(end, 64));
    __syncthreads();
    stage_kv(0, 0, 0); // Prefetch K[0..31] of part 0.

    const int q_lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int q_lcol = 8 * (lane >> 4);
    const int k_lrow = kw * 8 + (lane & 7);
    const int k_lcol = 8 * ((lane >> 3) & 1);

    #pragma unroll 1
    for (int part = 0; part < nparts; ++part) {
        const int count = min(end - 64 * part, 64);

        // Wait for K[0..31] in buf 0; prefetch K[32..63] into buf 1.
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_kv(1, 32, 0);

        // Q @ K[0..31]^T (wg 0: k=0..127, wg 1: k=128..255; kw 0..3: 8 keys each).
        {
            float dot[4] = {};
            const int k_start = wg * 128;
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][k_start + k + q_lcol]);
                unsigned kb = (unsigned)__cvta_generic_to_shared(&s_kv[0][k_lrow][k_start + k + k_lcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                nano_mma(dot, a0, a1, a2, a3, b0, b1);
            }
            if (wg == 0) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    s_scores[g + 8 * (z >> 1)][kw * 8 + 2 * c + (z & 1)] = dot[z];
                }
            }
            __syncthreads();
            if (wg == 1) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int col = kw * 8 + 2 * c + (z & 1);
                    const int h = g + 8 * (z >> 1);
                    const float tot = s_scores[h][col] + dot[z];
                    s_scores[h][col] = (col < count) ? (tot * 0.0625f) : -INFINITY;
                }
            }
        }

        // Wait for K[32..63] in buf 1; prefetch V[0..31] into buf 0.
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_kv(0, 0, 256);

        // Q @ K[32..63]^T.
        {
            float dot[4] = {};
            const int k_start = wg * 128;
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                unsigned qa = (unsigned)__cvta_generic_to_shared(&s_q[q_lrow][k_start + k + q_lcol]);
                unsigned kb = (unsigned)__cvta_generic_to_shared(&s_kv[1][k_lrow][k_start + k + k_lcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(kb));
                nano_mma(dot, a0, a1, a2, a3, b0, b1);
            }
            if (wg == 0) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    s_scores[g + 8 * (z >> 1)][32 + kw * 8 + 2 * c + (z & 1)] = dot[z];
                }
            }
            __syncthreads();
            if (wg == 1) {
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int col = 32 + kw * 8 + 2 * c + (z & 1);
                    const int h = g + 8 * (z >> 1);
                    const float tot = s_scores[h][col] + dot[z];
                    s_scores[h][col] = (col < count) ? (tot * 0.0625f) : -INFINITY;
                }
            }
        }
        __syncthreads();

        // Online softmax over 64 keys (2 heads per warp, 2 keys per lane).
        #pragma unroll
        for (int h = warp; h < 16; h += 8) {
            const float s0 = s_scores[h][lane];
            const float s1 = s_scores[h][lane + 32];
            float mx = fmaxf(s0, s1);
            #pragma unroll
            for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
            const float e0 = expf(s0 - mx);
            const float e1 = expf(s1 - mx);
            s_probs[h][lane] = B(e0);
            s_probs[h][lane + 32] = B(e1);
            const float sum = sum32(e0 + e1);
            if (lane == 0) {
                const float m = fmaxf(mx, max0[h]);
                const float a = expf(max0[h] - m), b = expf(mx - m);
                old_s[h] = a;
                next_s[h] = b;
                den[h] = a * den[h] + b * sum;
                max0[h] = m;
            }
        }

        // Wait for V[0..31] in buf 0; prefetch V[32..63] into buf 1.
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        stage_kv(1, 32, 256);

        float pv[4][4] = {};
        // P[0..31] @ V[0..31].
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned a0, a1, a2, a3;
            unsigned pa = (unsigned)__cvta_generic_to_shared(&s_probs[q_lrow][k + q_lcol]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned lo, hi;
                unsigned va = (unsigned)__cvta_generic_to_shared(&s_kv[0][k + (lane & 15)][warp * 32 + 8 * j]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(lo), "=r"(hi) : "r"(va));
                nano_mma(pv[j], a0, a1, a2, a3, lo, hi);
            }
        }

        // Wait for V[32..63] in buf 1; if next part exists, load its offsets & prefetch K[0..31] into buf 0!
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (part + 1 < nparts) {
            load_off(part + 1, min(end - 64 * (part + 1), 64));
            __syncthreads();
            stage_kv(0, 0, 0);
        }

        // P[32..63] @ V[32..63].
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned a0, a1, a2, a3;
            unsigned pa = (unsigned)__cvta_generic_to_shared(&s_probs[q_lrow][32 + k + q_lcol]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned lo, hi;
                unsigned va = (unsigned)__cvta_generic_to_shared(&s_kv[1][k + (lane & 15)][warp * 32 + 8 * j]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(lo), "=r"(hi) : "r"(va));
                nano_mma(pv[j], a0, a1, a2, a3, lo, hi);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int h = g + 8 * (z >> 1);
                result[j][z] = old_s[h] * result[j][z] + next_s[h] * pv[j][z];
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int h = g + 8 * (z >> 1);
            out[(size_t)(t * 16 + h) * 256 + warp * 32 + j * 8 + 2 * c + (z & 1)] =
                B(result[j][z] / den[h]);
        }
    }
}
