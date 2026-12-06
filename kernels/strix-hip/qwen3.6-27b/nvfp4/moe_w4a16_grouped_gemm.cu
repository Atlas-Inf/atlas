// SPDX-License-Identifier: AGPL-3.0-only

// Atlas Grouped W4A16 GEMM for MoE — 35B/27B model shadow. HIP/gfx1151 (AMD WMMA) port.
//
// Ported from the NVIDIA/SCALE mma.sync version. Transforms (same as w4a16_gemm.cu port):
//   * mma.sync.m16n8k16.bf16  → __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 (n8→n16).
//       N_TILE=64 → 4 WMMA n-sub-tiles; N_TILE=128 → 8 WMMA n-sub-tiles.
//   * FP8 m16n8k32 paths → decode E4M3→BF16 in registers + 2 (K32) or 4 (K64) WMMA K=16.
//   * cp.async → synchronous 16-byte uint4 smem copy; commit/wait dropped.
//   * Scale decode uses standard E4M3 (scl_fp8), matching the quantizer and the
//     validated reference — NOT SCALE's non-standard __nv_fp8_e4m3 cast.
//
// WMMA fragment layout (validated bit-exact in w4a16_wmma_ref.hip):
//   A load (M×K row-major smem): lane l → a[i] = smem_A[m_row + (l&15)][i], i=0..15
//   B load (N×K row-major smem): lane l → b[k] = smem_B[n_base + (l&15)][k], k=0..15
//   Store: lane l, acc elem e(0..7) → C[row + 2*e + (l>>4)][col + (l&15)]
//   M-tile row owned at store element e by this lane = warp_m_offset + 2*e + (l>>4).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float  v8f   __attribute__((ext_vector_type(8)));

// Standard E4M3 (1-4-3, bias 7) decode via bit-math — matches the quantizer.
__device__ __forceinline__ float scl_fp8(unsigned char b) {
    unsigned int s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 0x7u; float v;
    if (e == 0u)               v = (float)m * 0.001953125f;
    else if (e == 15u && m == 7u) v = 0.0f;
    else                       v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return s ? -v : v;
}
__device__ __forceinline__ float atlas_e4m3_to_f32(unsigned char b) { return scl_fp8(b); }

#define M_TILE 64
#define N_TILE_SM 64
#define N_TILE_LG 128
#define K_STEP 16
#define K_STEP_T 32
#define PAD 2
#define PAD_T 8
#define BP_PAD 16
#define GROUP_SIZE 16
#define K_STEP_T64 64
#define PAD_T64 8

__device__ __constant__ float E2M1_LUT_MOE[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Synchronous 16-byte smem copy (cp.async replacement). Zero-fills when !pred.
__device__ __forceinline__ void sync_copy_16(void* dst_smem, const void* src_gmem, bool pred) {
    if (pred) *(uint4*)dst_smem = *(const uint4*)src_gmem;
    else      *(uint4*)dst_smem = uint4{0, 0, 0, 0};
}

// ═══════════════════════════════════════════════════════════════════
// N_TILE=64 pointer-table variant — BF16 WMMA, 4 n-sub-tiles. (decode path)
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void moe_w4a16_grouped_gemm_ptrtable(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ B_packed_ptrs,
    const unsigned long long* __restrict__ B_scale_ptrs,
    const float* __restrict__ scale2_vals,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    unsigned int num_experts,
    unsigned int N,
    unsigned int K
) {
    const unsigned int expert_id = blockIdx.z;
    if (expert_id >= num_experts) return;

    const int m_start = expert_offsets[expert_id];
    const int m_end = expert_offsets[expert_id + 1];
    const int M_expert = m_end - m_start;
    if (M_expert <= 0) return;

    const int cta_m_local = blockIdx.y * M_TILE;
    if (cta_m_local >= M_expert) return;

    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int cta_n = blockIdx.x * N_TILE_SM;

    const unsigned char* B_expert = (const unsigned char*)B_packed_ptrs[expert_id];
    const unsigned char* S_expert = (const unsigned char*)B_scale_ptrs[expert_id];
    const float scale2 = scale2_vals[expert_id];
    if (B_expert == 0) return;

    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;
    // Idle-warp skip: dead-work removal for warps whose 16-row M slab lies
    // entirely beyond M_expert (their results were discarded by the epilogue
    // bounds check anyway). Measured outcome (2026-09-20 winbox, N=20 prefill):
    // grouped_gate_up phase total fell only 1383->1320 ms over 48 layers (-4.6%)
    // and gpu_exec stayed ~77 ms of a ~2.8 s submit-bound prefill — the phase is
    // launch/submit-serialization-bound, not MMA-bound. Kept as verified
    // bit-identical dead-work removal; see docs/porting/QWEN38_FLASHNEXT_STRIX_WINDOWS.md.
    // Loads/dequant/__syncthreads stay unconditional; only MMA is gated.
    const bool warp_active = (int)(cta_m_local + warp_m_offset) < M_expert;

    __shared__ __nv_bfloat16 smem_A[M_TILE][K_STEP + PAD];
    __shared__ __nv_bfloat16 smem_B[K_STEP][N_TILE_SM + PAD];

    v8f acc[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const unsigned int M_eff = (unsigned int)M_expert;
    const unsigned int half_K = K / 2;
    const unsigned int num_groups = K / GROUP_SIZE;

    for (unsigned int k_base = 0; k_base < K; k_base += K_STEP) {
        {
            const unsigned int ept = (M_TILE * K_STEP) / 128;
            #pragma unroll
            for (unsigned int i = 0; i < ept; i++) {
                unsigned int idx = threadIdx.x * ept + i;
                unsigned int row = idx / K_STEP;
                unsigned int col = idx % K_STEP;
                unsigned int gc = k_base + col;
                bool valid = (cta_m_local + row) < M_eff && gc < K;
                if (valid) {
                    unsigned int a_row = sorted_token_ids
                        ? (unsigned int)sorted_token_ids[cta_m + row]
                        : (cta_m + row);
                    smem_A[row][col] = A[a_row * K + gc];
                } else {
                    smem_A[row][col] = __float2bfloat16(0.0f);
                }
            }
        }
        {
            const unsigned int ept = (K_STEP * N_TILE_SM) / 128;
            unsigned int scale_group = k_base / GROUP_SIZE;
            #pragma unroll
            for (unsigned int i = 0; i < ept; i++) {
                unsigned int idx = threadIdx.x * ept + i;
                unsigned int k = idx / N_TILE_SM;
                unsigned int n = idx % N_TILE_SM;
                unsigned int gk = k_base + k;
                unsigned int gn = cta_n + n;
                if (gk < K && gn < N) {
                    unsigned int k_pair = gk / 2;
                    unsigned char packed_byte = B_expert[(unsigned long long)gn * half_K + k_pair];
                    unsigned int nibble = (gk & 1) ? (packed_byte >> 4) : (packed_byte & 0xF);
                    unsigned char sb = S_expert[(unsigned long long)gn * num_groups + scale_group];
                    smem_B[k][n] = __float2bfloat16(E2M1_LUT_MOE[nibble] * scl_fp8(sb) * scale2);
                } else {
                    smem_B[k][n] = __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            v16bf a;
            #pragma unroll
            for (int i = 0; i < 16; i++) a[i] = (__bf16)(float)smem_A[warp_m_offset + (lane_id & 15)][i];
            #pragma unroll
            for (int nb = 0; nb < 4; nb++) {
                v16bf b;
                #pragma unroll
                for (int k = 0; k < 16; k++) b[k] = (__bf16)(float)smem_B[k][nb * 16 + (lane_id & 15)];
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[nb]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nb = 0; nb < 4; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned int row_local = warp_m_offset + 2 * e + (lane_id >> 4);
            unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(row_local + cta_m_local) < M_expert && c < N)
                C[(cta_m + row_local) * N + c] = __float2bfloat16(acc[nb][e]);
        }
}

// ═══════════════════════════════════════════════════════════════════
// N_TILE=128, K_STEP=32: NVFP4 B dequant→BF16, BF16 A, 2×WMMA K=16, 8 n-sub-tiles.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void moe_w4a16_grouped_gemm_ptrtable_t(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ B_packed_ptrs,
    const unsigned long long* __restrict__ B_scale_ptrs,
    const float* __restrict__ scale2_vals,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    unsigned int num_experts,
    unsigned int N,
    unsigned int K
) {
    const unsigned int expert_id = blockIdx.z;
    if (expert_id >= num_experts) return;
    const int m_start = expert_offsets[expert_id];
    const int m_end = expert_offsets[expert_id + 1];
    const int M_expert = m_end - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * M_TILE;
    if (cta_m_local >= M_expert) return;

    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int cta_n = blockIdx.x * N_TILE_LG;
    const unsigned char* B_expert = (const unsigned char*)B_packed_ptrs[expert_id];
    const unsigned char* S_expert = (const unsigned char*)B_scale_ptrs[expert_id];
    const float scale2 = scale2_vals[expert_id];
    if (B_expert == 0) return;

    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;
    // Idle-warp skip: dead-work removal for warps whose 16-row M slab lies
    // entirely beyond M_expert (their results were discarded by the epilogue
    // bounds check anyway). Measured outcome (2026-09-20 winbox, N=20 prefill):
    // grouped_gate_up phase total fell only 1383->1320 ms over 48 layers (-4.6%)
    // and gpu_exec stayed ~77 ms of a ~2.8 s submit-bound prefill — the phase is
    // launch/submit-serialization-bound, not MMA-bound. Kept as verified
    // bit-identical dead-work removal; see docs/porting/QWEN38_FLASHNEXT_STRIX_WINDOWS.md.
    // Loads/dequant/__syncthreads stay unconditional; only MMA is gated.
    const bool warp_active = (int)(cta_m_local + warp_m_offset) < M_expert;

    __shared__ __nv_bfloat16 smem_A[2][M_TILE][K_STEP_T + PAD_T];
    __shared__ unsigned char smem_Bp[2][K_STEP_T / 2][N_TILE_LG + BP_PAD];
    __shared__ unsigned char smem_Bs[2][K_STEP_T / GROUP_SIZE][N_TILE_LG + BP_PAD];
    __shared__ __nv_bfloat16 smem_B_bf16[N_TILE_LG][K_STEP_T];
    __shared__ float smem_LUT[16];
    __shared__ int smem_tok[M_TILE];

    if (threadIdx.x < 16) smem_LUT[threadIdx.x] = E2M1_LUT_MOE[threadIdx.x];
    if (threadIdx.x < M_TILE) {
        int local_row = threadIdx.x;
        if (sorted_token_ids && (cta_m_local + local_row) < (unsigned int)M_expert)
            smem_tok[local_row] = sorted_token_ids[cta_m + local_row];
        else
            smem_tok[local_row] = (int)(cta_m + local_row);
    }
    __syncthreads();

    v8f acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const unsigned int M_eff = (unsigned int)M_expert;

    #define MOE_ISSUE_LOADS(buf, kb) do { \
        { \
            unsigned int a_row_base = threadIdx.x >> 2; \
            unsigned int a_col = (threadIdx.x & 3) << 3; \
            unsigned int gc = (kb) + a_col; \
            _Pragma("unroll") \
            for (int rnd = 0; rnd < 2; rnd++) { \
                unsigned int row = rnd * 32 + a_row_base; \
                bool valid = (cta_m_local + row) < M_eff && (gc + 7 < K); \
                unsigned int a_row = (unsigned int)smem_tok[row]; \
                sync_copy_16(&smem_A[(buf)][row][a_col], \
                    &A[(unsigned long long)a_row * K + gc], valid); \
            } \
        } \
        { \
            unsigned int kp = threadIdx.x >> 3; \
            unsigned int ns = (threadIdx.x & 7) << 4; \
            unsigned int gke = (kb) + (kp << 1); \
            unsigned int gns = cta_n + ns; \
            sync_copy_16(&smem_Bp[(buf)][kp][ns], \
                &B_expert[(unsigned long long)(gke >> 1) * N + gns], \
                (gke + 1 <= K) && (gns + 15 < N)); \
            if (kp < K_STEP_T / GROUP_SIZE) { \
                unsigned int sg = (kb) / GROUP_SIZE + kp; \
                sync_copy_16(&smem_Bs[(buf)][kp][ns], \
                    &S_expert[(unsigned long long)sg * N + gns], \
                    (gns + 15 < N)); \
            } \
        } \
    } while(0)

    #define MOE_DEQUANT(buf) do { \
        unsigned int my_n = threadIdx.x; \
        float sv0 = scl_fp8(smem_Bs[(buf)][0][my_n]) * scale2; \
        float sv1 = scl_fp8(smem_Bs[(buf)][1][my_n]) * scale2; \
        _Pragma("unroll") \
        for (int kp = 0; kp < 8; kp++) { \
            unsigned char packed = smem_Bp[(buf)][kp][my_n]; \
            smem_B_bf16[my_n][kp * 2]     = __float2bfloat16(smem_LUT[packed & 0xF] * sv0); \
            smem_B_bf16[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT[packed >> 4] * sv0); \
        } \
        _Pragma("unroll") \
        for (int kp = 8; kp < 16; kp++) { \
            unsigned char packed = smem_Bp[(buf)][kp][my_n]; \
            smem_B_bf16[my_n][kp * 2]     = __float2bfloat16(smem_LUT[packed & 0xF] * sv1); \
            smem_B_bf16[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT[packed >> 4] * sv1); \
        } \
    } while(0)

    #define MOE_COMPUTE_MMA(a_buf) do { \
        _Pragma("unroll") \
        for (int h = 0; h < 2; h++) { \
            v16bf a; \
            _Pragma("unroll") \
            for (int i = 0; i < 16; i++) \
                a[i] = (__bf16)(float)smem_A[(a_buf)][warp_m_offset + (lane_id & 15)][h * 16 + i]; \
            _Pragma("unroll") \
            for (int nb = 0; nb < 8; nb++) { \
                unsigned int nc = nb * 16 + (lane_id & 15); \
                v16bf b; \
                _Pragma("unroll") \
                for (int k = 0; k < 16; k++) b[k] = (__bf16)(float)smem_B_bf16[nc][h * 16 + k]; \
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[nb]); \
            } \
        } \
    } while(0)

    MOE_ISSUE_LOADS(0, 0);
    __syncthreads();
    MOE_DEQUANT(0);
    __syncthreads();

    int cur = 0;
    for (unsigned int k_base = K_STEP_T; k_base < K; k_base += K_STEP_T) {
        int nxt = 1 - cur;
        MOE_ISSUE_LOADS(nxt, k_base);
        if (warp_active) MOE_COMPUTE_MMA(cur);
        __syncthreads();
        MOE_DEQUANT(nxt);
        __syncthreads();
        cur = nxt;
    }
    if (warp_active) MOE_COMPUTE_MMA(cur);

    #undef MOE_ISSUE_LOADS
    #undef MOE_DEQUANT
    #undef MOE_COMPUTE_MMA

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned int row_local = warp_m_offset + 2 * e + (lane_id >> 4);
            unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(row_local + cta_m_local) < M_expert && c < N)
                C[(cta_m + row_local) * N + c] = __float2bfloat16(acc[nb][e]);
        }
}

// ═══════════════════════════════════════════════════════════════════
// K64 variant: N=128, K_STEP=64, NVFP4→BF16, 4×WMMA K=16, 8 n-sub-tiles.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void moe_w4a16_grouped_gemm_ptrtable_t_k64(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ B_packed_ptrs,
    const unsigned long long* __restrict__ B_scale_ptrs,
    const float* __restrict__ scale2_vals,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    unsigned int num_experts,
    unsigned int N,
    unsigned int K
) {
    const unsigned int expert_id = blockIdx.z;
    if (expert_id >= num_experts) return;
    const int m_start = expert_offsets[expert_id];
    const int m_end = expert_offsets[expert_id + 1];
    const int M_expert = m_end - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * M_TILE;
    if (cta_m_local >= M_expert) return;

    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int cta_n = blockIdx.x * N_TILE_LG;
    const unsigned char* B_expert = (const unsigned char*)B_packed_ptrs[expert_id];
    const unsigned char* S_expert = (const unsigned char*)B_scale_ptrs[expert_id];
    const float scale2 = scale2_vals[expert_id];
    if (B_expert == 0) return;

    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;
    // Idle-warp skip: dead-work removal for warps whose 16-row M slab lies
    // entirely beyond M_expert (their results were discarded by the epilogue
    // bounds check anyway). Measured outcome (2026-09-20 winbox, N=20 prefill):
    // grouped_gate_up phase total fell only 1383->1320 ms over 48 layers (-4.6%)
    // and gpu_exec stayed ~77 ms of a ~2.8 s submit-bound prefill — the phase is
    // launch/submit-serialization-bound, not MMA-bound. Kept as verified
    // bit-identical dead-work removal; see docs/porting/QWEN38_FLASHNEXT_STRIX_WINDOWS.md.
    // Loads/dequant/__syncthreads stay unconditional; only MMA is gated.
    const bool warp_active = (int)(cta_m_local + warp_m_offset) < M_expert;

    __shared__ __nv_bfloat16 smem_A_k64[2][M_TILE][K_STEP_T64 + PAD_T64];
    __shared__ unsigned char smem_Bp_k64[2][K_STEP_T64 / 2][N_TILE_LG + BP_PAD];
    __shared__ unsigned char smem_Bs_k64[2][K_STEP_T64 / GROUP_SIZE][N_TILE_LG + BP_PAD];
    __shared__ __nv_bfloat16 smem_B_bf16_k64[N_TILE_LG][K_STEP_T64];
    __shared__ float smem_LUT_k64[16];
    __shared__ int smem_tok_k64[M_TILE];

    if (threadIdx.x < 16) smem_LUT_k64[threadIdx.x] = E2M1_LUT_MOE[threadIdx.x];
    if (threadIdx.x < M_TILE) {
        int local_row = threadIdx.x;
        if (sorted_token_ids && (cta_m_local + local_row) < (unsigned int)M_expert)
            smem_tok_k64[local_row] = sorted_token_ids[cta_m + local_row];
        else
            smem_tok_k64[local_row] = (int)(cta_m + local_row);
    }
    __syncthreads();

    v8f acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const unsigned int M_eff = (unsigned int)M_expert;

    #define K64_ISSUE_LOADS(buf, kb) do { \
        { \
            unsigned int a_row_base = threadIdx.x >> 3; \
            unsigned int a_col = (threadIdx.x & 7) << 3; \
            unsigned int gc = (kb) + a_col; \
            _Pragma("unroll") \
            for (int rnd = 0; rnd < 4; rnd++) { \
                unsigned int row = rnd * 16 + a_row_base; \
                bool valid = (cta_m_local + row) < M_eff && (gc + 7 < K); \
                unsigned int a_row = (unsigned int)smem_tok_k64[row]; \
                sync_copy_16(&smem_A_k64[(buf)][row][a_col], \
                    &A[(unsigned long long)a_row * K + gc], valid); \
            } \
        } \
        { \
            unsigned int kp = threadIdx.x >> 3; \
            unsigned int ns = (threadIdx.x & 7) << 4; \
            unsigned int gns = cta_n + ns; \
            _Pragma("unroll") \
            for (int rnd = 0; rnd < 2; rnd++) { \
                unsigned int kp_cur = rnd * 16 + kp; \
                unsigned int gke = (kb) + (kp_cur << 1); \
                sync_copy_16(&smem_Bp_k64[(buf)][kp_cur][ns], \
                    &B_expert[(unsigned long long)(gke >> 1) * N + gns], \
                    (gke + 1 < K) && (gns + 15 < N)); \
                if (kp_cur < K_STEP_T64 / GROUP_SIZE) { \
                    unsigned int sg = (kb) / GROUP_SIZE + kp_cur; \
                    sync_copy_16(&smem_Bs_k64[(buf)][kp_cur][ns], \
                        &S_expert[(unsigned long long)sg * N + gns], \
                        (gns + 15 < N)); \
                } \
            } \
        } \
    } while(0)

    #define K64_DEQUANT(buf) do { \
        unsigned int my_n = threadIdx.x; \
        float sv0 = scl_fp8(smem_Bs_k64[(buf)][0][my_n]) * scale2; \
        float sv1 = scl_fp8(smem_Bs_k64[(buf)][1][my_n]) * scale2; \
        float sv2 = scl_fp8(smem_Bs_k64[(buf)][2][my_n]) * scale2; \
        float sv3 = scl_fp8(smem_Bs_k64[(buf)][3][my_n]) * scale2; \
        _Pragma("unroll") \
        for (int kp = 0; kp < 8; kp++) { \
            unsigned char packed = smem_Bp_k64[(buf)][kp][my_n]; \
            smem_B_bf16_k64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_k64[packed & 0xF] * sv0); \
            smem_B_bf16_k64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_k64[packed >> 4] * sv0); \
        } \
        _Pragma("unroll") \
        for (int kp = 8; kp < 16; kp++) { \
            unsigned char packed = smem_Bp_k64[(buf)][kp][my_n]; \
            smem_B_bf16_k64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_k64[packed & 0xF] * sv1); \
            smem_B_bf16_k64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_k64[packed >> 4] * sv1); \
        } \
        _Pragma("unroll") \
        for (int kp = 16; kp < 24; kp++) { \
            unsigned char packed = smem_Bp_k64[(buf)][kp][my_n]; \
            smem_B_bf16_k64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_k64[packed & 0xF] * sv2); \
            smem_B_bf16_k64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_k64[packed >> 4] * sv2); \
        } \
        _Pragma("unroll") \
        for (int kp = 24; kp < 32; kp++) { \
            unsigned char packed = smem_Bp_k64[(buf)][kp][my_n]; \
            smem_B_bf16_k64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_k64[packed & 0xF] * sv3); \
            smem_B_bf16_k64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_k64[packed >> 4] * sv3); \
        } \
    } while(0)

    #define K64_COMPUTE_MMA(a_buf) do { \
        _Pragma("unroll") \
        for (int h = 0; h < 4; h++) { \
            v16bf a; \
            _Pragma("unroll") \
            for (int i = 0; i < 16; i++) \
                a[i] = (__bf16)(float)smem_A_k64[(a_buf)][warp_m_offset + (lane_id & 15)][h * 16 + i]; \
            _Pragma("unroll") \
            for (int nb = 0; nb < 8; nb++) { \
                unsigned int nc = nb * 16 + (lane_id & 15); \
                v16bf b; \
                _Pragma("unroll") \
                for (int k = 0; k < 16; k++) b[k] = (__bf16)(float)smem_B_bf16_k64[nc][h * 16 + k]; \
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[nb]); \
            } \
        } \
    } while(0)

    K64_ISSUE_LOADS(0, 0);
    __syncthreads();
    K64_DEQUANT(0);
    __syncthreads();

    int cur = 0;
    for (unsigned int k_base = K_STEP_T64; k_base < K; k_base += K_STEP_T64) {
        int nxt = 1 - cur;
        K64_ISSUE_LOADS(nxt, k_base);
        if (warp_active) K64_COMPUTE_MMA(cur);
        __syncthreads();
        K64_DEQUANT(nxt);
        __syncthreads();
        cur = nxt;
    }
    if (warp_active) K64_COMPUTE_MMA(cur);

    #undef K64_ISSUE_LOADS
    #undef K64_DEQUANT
    #undef K64_COMPUTE_MMA

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned int row_local = warp_m_offset + 2 * e + (lane_id >> 4);
            unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(row_local + cta_m_local) < M_expert && c < N)
                C[(cta_m + row_local) * N + c] = __float2bfloat16(acc[nb][e]);
        }
}

// ═══════════════════════════════════════════════════════════════════
// K64 fused gate+up MoE GEMM. N=128, K=64. Dual output (C_gate/C_up).
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void moe_w4a16_fused_gate_up_t_k64(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals,
    __nv_bfloat16* __restrict__ C_gate,
    __nv_bfloat16* __restrict__ C_up,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    unsigned int num_experts,
    unsigned int N,
    unsigned int K
) {
    const unsigned int expert_id = blockIdx.z;
    if (expert_id >= num_experts) return;
    const int m_start = expert_offsets[expert_id];
    const int m_end = expert_offsets[expert_id + 1];
    const int M_expert = m_end - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * M_TILE;
    if (cta_m_local >= M_expert) return;

    const unsigned int global_n = blockIdx.x * N_TILE_LG;
    const bool is_up = (global_n >= N);
    const unsigned int cta_n = is_up ? (global_n - N) : global_n;

    const unsigned char* B_expert;
    const unsigned char* S_expert;
    float scale2;
    __nv_bfloat16* C;
    if (is_up) {
        B_expert = (const unsigned char*)up_packed_ptrs[expert_id];
        S_expert = (const unsigned char*)up_scale_ptrs[expert_id];
        scale2 = up_scale2_vals[expert_id];
        C = C_up;
    } else {
        B_expert = (const unsigned char*)gate_packed_ptrs[expert_id];
        S_expert = (const unsigned char*)gate_scale_ptrs[expert_id];
        scale2 = gate_scale2_vals[expert_id];
        C = C_gate;
    }
    if (B_expert == 0) return;

    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;
    // Idle-warp skip: dead-work removal for warps whose 16-row M slab lies
    // entirely beyond M_expert (their results were discarded by the epilogue
    // bounds check anyway). Measured outcome (2026-09-20 winbox, N=20 prefill):
    // grouped_gate_up phase total fell only 1383->1320 ms over 48 layers (-4.6%)
    // and gpu_exec stayed ~77 ms of a ~2.8 s submit-bound prefill — the phase is
    // launch/submit-serialization-bound, not MMA-bound. Kept as verified
    // bit-identical dead-work removal; see docs/porting/QWEN38_FLASHNEXT_STRIX_WINDOWS.md.
    // Loads/dequant/__syncthreads stay unconditional; only MMA is gated.
    const bool warp_active = (int)(cta_m_local + warp_m_offset) < M_expert;

    __shared__ __nv_bfloat16 smem_A_fgu64[2][M_TILE][K_STEP_T64 + PAD_T64];
    __shared__ unsigned char smem_Bp_fgu64[2][K_STEP_T64 / 2][N_TILE_LG + BP_PAD];
    __shared__ unsigned char smem_Bs_fgu64[2][K_STEP_T64 / GROUP_SIZE][N_TILE_LG + BP_PAD];
    __shared__ __nv_bfloat16 smem_B_bf16_fgu64[N_TILE_LG][K_STEP_T64];
    __shared__ float smem_LUT_fgu64[16];
    __shared__ int smem_tok_fgu64[M_TILE];

    if (threadIdx.x < 16) smem_LUT_fgu64[threadIdx.x] = E2M1_LUT_MOE[threadIdx.x];
    if (threadIdx.x < M_TILE) {
        int local_row = threadIdx.x;
        if (sorted_token_ids && (cta_m_local + local_row) < (unsigned int)M_expert)
            smem_tok_fgu64[local_row] = sorted_token_ids[cta_m + local_row];
        else
            smem_tok_fgu64[local_row] = (int)(cta_m + local_row);
    }
    __syncthreads();

    v8f acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const unsigned int M_eff = (unsigned int)M_expert;

    #define FGU64_ISSUE_LOADS(buf, kb) do { \
        { \
            unsigned int a_row_base = threadIdx.x >> 3; \
            unsigned int a_col = (threadIdx.x & 7) << 3; \
            unsigned int gc = (kb) + a_col; \
            _Pragma("unroll") \
            for (int rnd = 0; rnd < 4; rnd++) { \
                unsigned int row = rnd * 16 + a_row_base; \
                bool valid = (cta_m_local + row) < M_eff && (gc + 7 < K); \
                unsigned int a_row = (unsigned int)smem_tok_fgu64[row]; \
                sync_copy_16(&smem_A_fgu64[(buf)][row][a_col], \
                    &A[(unsigned long long)a_row * K + gc], valid); \
            } \
        } \
        { \
            unsigned int kp = threadIdx.x >> 3; \
            unsigned int ns = (threadIdx.x & 7) << 4; \
            unsigned int gns = cta_n + ns; \
            _Pragma("unroll") \
            for (int rnd = 0; rnd < 2; rnd++) { \
                unsigned int kp_cur = rnd * 16 + kp; \
                unsigned int gke = (kb) + (kp_cur << 1); \
                sync_copy_16(&smem_Bp_fgu64[(buf)][kp_cur][ns], \
                    &B_expert[(unsigned long long)(gke >> 1) * N + gns], \
                    (gke + 1 < K) && (gns + 15 < N)); \
                if (kp_cur < K_STEP_T64 / GROUP_SIZE) { \
                    unsigned int sg = (kb) / GROUP_SIZE + kp_cur; \
                    sync_copy_16(&smem_Bs_fgu64[(buf)][kp_cur][ns], \
                        &S_expert[(unsigned long long)sg * N + gns], \
                        (gns + 15 < N)); \
                } \
            } \
        } \
    } while(0)

    #define FGU64_DEQUANT(buf) do { \
        unsigned int my_n = threadIdx.x; \
        float sv0 = scl_fp8(smem_Bs_fgu64[(buf)][0][my_n]) * scale2; \
        float sv1 = scl_fp8(smem_Bs_fgu64[(buf)][1][my_n]) * scale2; \
        float sv2 = scl_fp8(smem_Bs_fgu64[(buf)][2][my_n]) * scale2; \
        float sv3 = scl_fp8(smem_Bs_fgu64[(buf)][3][my_n]) * scale2; \
        _Pragma("unroll") \
        for (int kp = 0; kp < 8; kp++) { \
            unsigned char packed = smem_Bp_fgu64[(buf)][kp][my_n]; \
            smem_B_bf16_fgu64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_fgu64[packed & 0xF] * sv0); \
            smem_B_bf16_fgu64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_fgu64[packed >> 4] * sv0); \
        } \
        _Pragma("unroll") \
        for (int kp = 8; kp < 16; kp++) { \
            unsigned char packed = smem_Bp_fgu64[(buf)][kp][my_n]; \
            smem_B_bf16_fgu64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_fgu64[packed & 0xF] * sv1); \
            smem_B_bf16_fgu64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_fgu64[packed >> 4] * sv1); \
        } \
        _Pragma("unroll") \
        for (int kp = 16; kp < 24; kp++) { \
            unsigned char packed = smem_Bp_fgu64[(buf)][kp][my_n]; \
            smem_B_bf16_fgu64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_fgu64[packed & 0xF] * sv2); \
            smem_B_bf16_fgu64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_fgu64[packed >> 4] * sv2); \
        } \
        _Pragma("unroll") \
        for (int kp = 24; kp < 32; kp++) { \
            unsigned char packed = smem_Bp_fgu64[(buf)][kp][my_n]; \
            smem_B_bf16_fgu64[my_n][kp * 2]     = __float2bfloat16(smem_LUT_fgu64[packed & 0xF] * sv3); \
            smem_B_bf16_fgu64[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT_fgu64[packed >> 4] * sv3); \
        } \
    } while(0)

    #define FGU64_COMPUTE_MMA(a_buf) do { \
        _Pragma("unroll") \
        for (int h = 0; h < 4; h++) { \
            v16bf a; \
            _Pragma("unroll") \
            for (int i = 0; i < 16; i++) \
                a[i] = (__bf16)(float)smem_A_fgu64[(a_buf)][warp_m_offset + (lane_id & 15)][h * 16 + i]; \
            _Pragma("unroll") \
            for (int nb = 0; nb < 8; nb++) { \
                unsigned int nc = nb * 16 + (lane_id & 15); \
                v16bf b; \
                _Pragma("unroll") \
                for (int k = 0; k < 16; k++) b[k] = (__bf16)(float)smem_B_bf16_fgu64[nc][h * 16 + k]; \
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[nb]); \
            } \
        } \
    } while(0)

    FGU64_ISSUE_LOADS(0, 0);
    __syncthreads();
    FGU64_DEQUANT(0);
    __syncthreads();

    int cur = 0;
    for (unsigned int k_base = K_STEP_T64; k_base < K; k_base += K_STEP_T64) {
        int nxt = 1 - cur;
        FGU64_ISSUE_LOADS(nxt, k_base);
        if (warp_active) FGU64_COMPUTE_MMA(cur);
        __syncthreads();
        FGU64_DEQUANT(nxt);
        __syncthreads();
        cur = nxt;
    }
    if (warp_active) FGU64_COMPUTE_MMA(cur);

    #undef FGU64_ISSUE_LOADS
    #undef FGU64_DEQUANT
    #undef FGU64_COMPUTE_MMA

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned int row_local = warp_m_offset + 2 * e + (lane_id >> 4);
            unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(row_local + cta_m_local) < M_expert && c < N)
                C[(cta_m + row_local) * N + c] = __float2bfloat16(acc[nb][e]);
        }
}

// ═══════════════════════════════════════════════════════════════════
// Fused gate+up MoE GEMM. N=128, K=32. Dual output (C_gate/C_up).
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void moe_w4a16_fused_gate_up_t(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals,
    __nv_bfloat16* __restrict__ C_gate,
    __nv_bfloat16* __restrict__ C_up,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    unsigned int num_experts,
    unsigned int N,
    unsigned int K
) {
    const unsigned int expert_id = blockIdx.z;
    if (expert_id >= num_experts) return;
    const int m_start = expert_offsets[expert_id];
    const int m_end = expert_offsets[expert_id + 1];
    const int M_expert = m_end - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * M_TILE;
    if (cta_m_local >= M_expert) return;

    const unsigned int global_n = blockIdx.x * N_TILE_LG;
    const bool is_up = (global_n >= N);
    const unsigned int cta_n = is_up ? (global_n - N) : global_n;

    const unsigned char* B_expert;
    const unsigned char* S_expert;
    float scale2;
    __nv_bfloat16* C;
    if (is_up) {
        B_expert = (const unsigned char*)up_packed_ptrs[expert_id];
        S_expert = (const unsigned char*)up_scale_ptrs[expert_id];
        scale2 = up_scale2_vals[expert_id];
        C = C_up;
    } else {
        B_expert = (const unsigned char*)gate_packed_ptrs[expert_id];
        S_expert = (const unsigned char*)gate_scale_ptrs[expert_id];
        scale2 = gate_scale2_vals[expert_id];
        C = C_gate;
    }
    if (B_expert == 0) return;

    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;
    // Idle-warp skip: dead-work removal for warps whose 16-row M slab lies
    // entirely beyond M_expert (their results were discarded by the epilogue
    // bounds check anyway). Measured outcome (2026-09-20 winbox, N=20 prefill):
    // grouped_gate_up phase total fell only 1383->1320 ms over 48 layers (-4.6%)
    // and gpu_exec stayed ~77 ms of a ~2.8 s submit-bound prefill — the phase is
    // launch/submit-serialization-bound, not MMA-bound. Kept as verified
    // bit-identical dead-work removal; see docs/porting/QWEN38_FLASHNEXT_STRIX_WINDOWS.md.
    // Loads/dequant/__syncthreads stay unconditional; only MMA is gated.
    const bool warp_active = (int)(cta_m_local + warp_m_offset) < M_expert;

    __shared__ __nv_bfloat16 smem_A[2][M_TILE][K_STEP_T + PAD_T];
    __shared__ unsigned char smem_Bp[2][K_STEP_T / 2][N_TILE_LG + BP_PAD];
    __shared__ unsigned char smem_Bs[2][K_STEP_T / GROUP_SIZE][N_TILE_LG + BP_PAD];
    __shared__ __nv_bfloat16 smem_B_bf16[N_TILE_LG][K_STEP_T];
    __shared__ float smem_LUT[16];
    __shared__ int smem_tok[M_TILE];

    if (threadIdx.x < 16) smem_LUT[threadIdx.x] = E2M1_LUT_MOE[threadIdx.x];
    if (threadIdx.x < M_TILE) {
        int local_row = threadIdx.x;
        if (sorted_token_ids && (cta_m_local + local_row) < (unsigned int)M_expert)
            smem_tok[local_row] = sorted_token_ids[cta_m + local_row];
        else
            smem_tok[local_row] = (int)(cta_m + local_row);
    }
    __syncthreads();

    v8f acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const unsigned int M_eff = (unsigned int)M_expert;

    #define FGU_ISSUE_LOADS(buf, kb) do { \
        { \
            unsigned int a_row_base = threadIdx.x >> 2; \
            unsigned int a_col = (threadIdx.x & 3) << 3; \
            unsigned int gc = (kb) + a_col; \
            _Pragma("unroll") \
            for (int rnd = 0; rnd < 2; rnd++) { \
                unsigned int row = rnd * 32 + a_row_base; \
                bool valid = (cta_m_local + row) < M_eff && (gc + 7 < K); \
                unsigned int a_row = (unsigned int)smem_tok[row]; \
                sync_copy_16(&smem_A[(buf)][row][a_col], \
                    &A[(unsigned long long)a_row * K + gc], valid); \
            } \
        } \
        { \
            unsigned int kp = threadIdx.x >> 3; \
            unsigned int ns = (threadIdx.x & 7) << 4; \
            unsigned int gke = (kb) + (kp << 1); \
            unsigned int gns = cta_n + ns; \
            sync_copy_16(&smem_Bp[(buf)][kp][ns], \
                &B_expert[(unsigned long long)(gke >> 1) * N + gns], \
                (gke + 1 <= K) && (gns + 15 < N)); \
            if (kp < K_STEP_T / GROUP_SIZE) { \
                unsigned int sg = (kb) / GROUP_SIZE + kp; \
                sync_copy_16(&smem_Bs[(buf)][kp][ns], \
                    &S_expert[(unsigned long long)sg * N + gns], \
                    (gns + 15 < N)); \
            } \
        } \
    } while(0)

    #define FGU_DEQUANT(buf) do { \
        unsigned int my_n = threadIdx.x; \
        float sv0 = scl_fp8(smem_Bs[(buf)][0][my_n]) * scale2; \
        float sv1 = scl_fp8(smem_Bs[(buf)][1][my_n]) * scale2; \
        _Pragma("unroll") \
        for (int kp = 0; kp < 8; kp++) { \
            unsigned char packed = smem_Bp[(buf)][kp][my_n]; \
            smem_B_bf16[my_n][kp * 2]     = __float2bfloat16(smem_LUT[packed & 0xF] * sv0); \
            smem_B_bf16[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT[packed >> 4] * sv0); \
        } \
        _Pragma("unroll") \
        for (int kp = 8; kp < 16; kp++) { \
            unsigned char packed = smem_Bp[(buf)][kp][my_n]; \
            smem_B_bf16[my_n][kp * 2]     = __float2bfloat16(smem_LUT[packed & 0xF] * sv1); \
            smem_B_bf16[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT[packed >> 4] * sv1); \
        } \
    } while(0)

    #define FGU_COMPUTE_MMA(a_buf) do { \
        _Pragma("unroll") \
        for (int h = 0; h < 2; h++) { \
            v16bf a; \
            _Pragma("unroll") \
            for (int i = 0; i < 16; i++) \
                a[i] = (__bf16)(float)smem_A[(a_buf)][warp_m_offset + (lane_id & 15)][h * 16 + i]; \
            _Pragma("unroll") \
            for (int nb = 0; nb < 8; nb++) { \
                unsigned int nc = nb * 16 + (lane_id & 15); \
                v16bf b; \
                _Pragma("unroll") \
                for (int k = 0; k < 16; k++) b[k] = (__bf16)(float)smem_B_bf16[nc][h * 16 + k]; \
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[nb]); \
            } \
        } \
    } while(0)

    FGU_ISSUE_LOADS(0, 0);
    __syncthreads();
    FGU_DEQUANT(0);
    __syncthreads();

    int cur = 0;
    for (unsigned int k_base = K_STEP_T; k_base < K; k_base += K_STEP_T) {
        int nxt = 1 - cur;
        FGU_ISSUE_LOADS(nxt, k_base);
        if (warp_active) FGU_COMPUTE_MMA(cur);
        __syncthreads();
        FGU_DEQUANT(nxt);
        __syncthreads();
        cur = nxt;
    }
    if (warp_active) FGU_COMPUTE_MMA(cur);

    #undef FGU_ISSUE_LOADS
    #undef FGU_DEQUANT
    #undef FGU_COMPUTE_MMA

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned int row_local = warp_m_offset + 2 * e + (lane_id >> 4);
            unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(row_local + cta_m_local) < M_expert && c < N)
                C[(cta_m + row_local) * N + c] = __float2bfloat16(acc[nb][e]);
        }
}

// ═══════════════════════════════════════════════════════════════════
// FP8-input MoE GEMM: A [M, K] FP8 × B_expert NVFP4 → C [M, N] BF16.
// N=128, K=32. A decoded E4M3→BF16, B dequant NVFP4→BF16, 2×WMMA K=16.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void moe_fp8_grouped_gemm_ptrtable_t(
    const unsigned char* __restrict__ A_fp8,  // [total_tokens, K] FP8 E4M3
    const unsigned long long* __restrict__ B_packed_ptrs,
    const unsigned long long* __restrict__ B_scale_ptrs,
    const float* __restrict__ scale2_vals,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    unsigned int num_experts,
    unsigned int N,
    unsigned int K
) {
    const unsigned int expert_id = blockIdx.z;
    if (expert_id >= num_experts) return;
    const int m_start = expert_offsets[expert_id];
    const int m_end = expert_offsets[expert_id + 1];
    const int M_expert = m_end - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * M_TILE;
    if (cta_m_local >= M_expert) return;

    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int cta_n = blockIdx.x * N_TILE_LG;
    const unsigned char* B_exp = (const unsigned char*)B_packed_ptrs[expert_id];
    const unsigned char* S_exp = (const unsigned char*)B_scale_ptrs[expert_id];
    const float scale2 = scale2_vals[expert_id];
    if (B_exp == 0) return;

    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;
    // Idle-warp skip: dead-work removal for warps whose 16-row M slab lies
    // entirely beyond M_expert (their results were discarded by the epilogue
    // bounds check anyway). Measured outcome (2026-09-20 winbox, N=20 prefill):
    // grouped_gate_up phase total fell only 1383->1320 ms over 48 layers (-4.6%)
    // and gpu_exec stayed ~77 ms of a ~2.8 s submit-bound prefill — the phase is
    // launch/submit-serialization-bound, not MMA-bound. Kept as verified
    // bit-identical dead-work removal; see docs/porting/QWEN38_FLASHNEXT_STRIX_WINDOWS.md.
    // Loads/dequant/__syncthreads stay unconditional; only MMA is gated.
    const bool warp_active = (int)(cta_m_local + warp_m_offset) < M_expert;

    __shared__ unsigned char smem_Af2[2][M_TILE][K_STEP_T];
    __shared__ unsigned char smem_Bp2[2][K_STEP_T / 2][N_TILE_LG + BP_PAD];
    __shared__ unsigned char smem_Bs2[2][K_STEP_T / GROUP_SIZE][N_TILE_LG + BP_PAD];
    __shared__ __nv_bfloat16 smem_B2_bf16[N_TILE_LG][K_STEP_T];
    __shared__ float smem_LUT2[16];
    __shared__ int smem_tok2[M_TILE];

    if (threadIdx.x < 16) smem_LUT2[threadIdx.x] = E2M1_LUT_MOE[threadIdx.x];
    if (threadIdx.x < M_TILE) {
        int local_row = threadIdx.x;
        if (sorted_token_ids && (cta_m_local + local_row) < (unsigned int)M_expert)
            smem_tok2[local_row] = sorted_token_ids[cta_m + local_row];
        else
            smem_tok2[local_row] = (int)(cta_m + local_row);
    }
    __syncthreads();

    v8f acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    const unsigned int M_eff = (unsigned int)M_expert;

    #define MOE_FF_LOADS(buf, kb) do { \
        { \
            unsigned int a_row_base = threadIdx.x >> 1; \
            unsigned int a_col = (threadIdx.x & 1) << 4; \
            unsigned int gc = (kb) + a_col; \
            unsigned int row = a_row_base; \
            bool valid = (cta_m_local + row) < M_eff && (gc + 15 < K); \
            unsigned int a_row = (unsigned int)smem_tok2[row]; \
            sync_copy_16(&smem_Af2[(buf)][row][a_col], \
                &A_fp8[(unsigned long long)a_row * K + gc], valid); \
        } \
        { \
            unsigned int kp = threadIdx.x >> 3; \
            unsigned int ns = (threadIdx.x & 7) << 4; \
            unsigned int gke = (kb) + (kp << 1); \
            unsigned int gns = cta_n + ns; \
            sync_copy_16(&smem_Bp2[(buf)][kp][ns], \
                &B_exp[(unsigned long long)(gke >> 1) * N + gns], \
                (gke + 1 <= K) && (gns + 15 < N)); \
            if (kp < K_STEP_T / GROUP_SIZE) { \
                unsigned int sg = (kb) / GROUP_SIZE + kp; \
                sync_copy_16(&smem_Bs2[(buf)][kp][ns], \
                    &S_exp[(unsigned long long)sg * N + gns], \
                    (gns + 15 < N)); \
            } \
        } \
    } while(0)

    #define MOE_FF_DEQUANT(buf) do { \
        unsigned int my_n = threadIdx.x; \
        float sv0 = scl_fp8(smem_Bs2[(buf)][0][my_n]) * scale2; \
        float sv1 = scl_fp8(smem_Bs2[(buf)][1][my_n]) * scale2; \
        _Pragma("unroll") \
        for (int kp = 0; kp < 8; kp++) { \
            unsigned char packed = smem_Bp2[(buf)][kp][my_n]; \
            smem_B2_bf16[my_n][kp * 2]     = __float2bfloat16(smem_LUT2[packed & 0xF] * sv0); \
            smem_B2_bf16[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT2[packed >> 4] * sv0); \
        } \
        _Pragma("unroll") \
        for (int kp = 8; kp < 16; kp++) { \
            unsigned char packed = smem_Bp2[(buf)][kp][my_n]; \
            smem_B2_bf16[my_n][kp * 2]     = __float2bfloat16(smem_LUT2[packed & 0xF] * sv1); \
            smem_B2_bf16[my_n][kp * 2 + 1] = __float2bfloat16(smem_LUT2[packed >> 4] * sv1); \
        } \
    } while(0)

    // A is FP8 row-major [M_TILE][K_STEP_T]: decode E4M3→BF16 per lane.
    #define MOE_FF_COMPUTE(a_buf) do { \
        _Pragma("unroll") \
        for (int h = 0; h < 2; h++) { \
            v16bf a; \
            _Pragma("unroll") \
            for (int i = 0; i < 16; i++) \
                a[i] = (__bf16)(float)atlas_e4m3_to_f32(smem_Af2[(a_buf)][warp_m_offset + (lane_id & 15)][h * 16 + i]); \
            _Pragma("unroll") \
            for (int nb = 0; nb < 8; nb++) { \
                unsigned int nc = nb * 16 + (lane_id & 15); \
                v16bf b; \
                _Pragma("unroll") \
                for (int k = 0; k < 16; k++) b[k] = (__bf16)(float)smem_B2_bf16[nc][h * 16 + k]; \
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[nb]); \
            } \
        } \
    } while(0)

    MOE_FF_LOADS(0, 0);
    __syncthreads();
    MOE_FF_DEQUANT(0);
    __syncthreads();

    int cur = 0;
    for (unsigned int k_base = K_STEP_T; k_base < K; k_base += K_STEP_T) {
        int nxt = 1 - cur;
        MOE_FF_LOADS(nxt, k_base);
        if (warp_active) MOE_FF_COMPUTE(cur);
        __syncthreads();
        MOE_FF_DEQUANT(nxt);
        __syncthreads();
        cur = nxt;
    }
    if (warp_active) MOE_FF_COMPUTE(cur);

    #undef MOE_FF_LOADS
    #undef MOE_FF_DEQUANT
    #undef MOE_FF_COMPUTE

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            unsigned int row_local = warp_m_offset + 2 * e + (lane_id >> 4);
            unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(row_local + cta_m_local) < M_expert && c < N)
                C[(cta_m + row_local) * N + c] = __float2bfloat16(acc[nb][e]);
        }
}

// ═══════════════════════════════════════════════════════════════════
// moe_w4a16_fused_gate_up_t_f16a / moe_w4a16_grouped_gemm_ptrtable_t_f16a —
// F16-operand drop-in twins of the routed-expert prefill kernels (gfx1151).
// Same signatures, grid, token gather and per-expert pointer tables. Two
// changes vs the BF16 kernels (688 instructions per 32-K step, 16 WMMA):
//   1. the exact F16 dequant described above w4a16_gemm_t_m128_f16a;
//   2. the w4a16_gemm_t_m128 pipeline the BF16 MoE kernels never received:
//      register prefetch, dequant from registers into a double-buffered LDS
//      tile, one barrier per K-step, 32-byte fragment loads (the BF16 kernels
//      build WMMA operands one element at a time through a bf16->f32->bf16
//      round trip and dequant through an LDS lookup table).
// Hot loop: 293 instructions per 32-K step. Per-expert scale2 in the epilogue.
// ═══════════════════════════════════════════════════════════════════
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v2h  __attribute__((ext_vector_type(2)));

#define F16_M_TILE 64
#define F16_N_TILE 128
#define F16_K_STEP 32
#define F16_PAD_T 8
#define F16_GROUP 16

// Four E2M1 codes (one per byte, low nibble) -> four f16 HIGH bytes. The low byte
// of f16(v) is 0x00 for every E2M1 value: 0.5=0x3800 1=0x3C00 1.5=0x3E00 2=0x4000
// 3=0x4200 4=0x4400 6=0x4600. One v_perm over an 8-entry table plus the sign bit.
__device__ __forceinline__ unsigned int e2m1x4_f16hi(unsigned int codes) {
    const unsigned int mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, codes & 0x07070707u);
    return mag | ((codes & 0x08080808u) << 4);
}

// Two E4M3 scale bytes (b0 in bits 7:0, b1 in bits 15:8) -> packed f16 pair. The
// E4M3 bits shifted into the f16 field (exp aligned to bit 10, mantissa to bit 7)
// read as an f16 equal to |e4m3| * 2^-8, subnormals included, so * 256 is exact.
__device__ __forceinline__ v2h e4m3x2_f16(unsigned int b01) {
    const unsigned int w = (b01 & 0xFFu) | ((b01 & 0xFF00u) << 8);     // [b0,0,b1,0]
    const unsigned int bits = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
    v2h h;
    __builtin_memcpy(&h, &bits, 4);
    return h * (v2h){(_Float16)256.0f, (_Float16)256.0f};
}


// 8 bf16 (one uint4) -> 8 f16 (one uint4). bf16 has 7 mantissa bits and f16 10,
// so every in-range value converts EXACTLY and round-toward-zero equals RNE;
// |x| > 65504 saturates to +/-65504 (rtz) instead of becoming inf, and values
// below f16's subnormal range flush toward zero. Two values per v_cvt_pk_rtz.
__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
    unsigned int o[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xFFFF0000u);
        const auto h = __builtin_amdgcn_cvt_pkrtz(lo, hi);
        __builtin_memcpy(&o[i], &h, 4);
    }
    return uint4{o[0], o[1], o[2], o[3]};
}

#define MOEF_M_TILE 64
#define MOEF_N_TILE 128
// K_STEP 64: each warp holds one 16-row accumulator set, so a 32-wide K step issued
// only 16 WMMA between its two barriers (the dense m128 kernel issues 32). At 64 the
// barrier and staging cost per WMMA halves; LDS is ~28 KB, still 4 CTAs per WGP. Each
// output still accumulates its 16-wide K blocks in the same order: bit-identical.
// Warps whose 16 rows all lie past M_expert skip their (never-stored) WMMA too.
// strix in-process bench at Flash-Next routing (512 experts, s79): 1.09-1.17x at
// ~40 and ~160 rows/expert, 100% bit-equal.
#define MOEF_K_STEP 64
#define MOEF_GROUP 16
#define MOEF_B_ROW 72
#define MOEF_B_OFF(n) ((n) * MOEF_B_ROW + ((n) >> 4) * 8)

// Shared body. `B_expert`/`S_expert`/`scale2`/`C` are resolved by the caller.
template <bool A_BF16>
__device__ __forceinline__ void moef_body(
    const unsigned short* __restrict__ A, const unsigned char* __restrict__ B_expert,
    const unsigned char* __restrict__ S_expert, float scale2, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ sorted_token_ids, int m_start, int M_expert, int cta_m_local,
    unsigned int cta_n, unsigned int N, unsigned int K)
{
    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;

    __shared__ __align__(16) _Float16 smem_A[1][MOEF_M_TILE][MOEF_K_STEP + 8];
    __shared__ __align__(16) _Float16 smem_B[1][MOEF_B_OFF(MOEF_N_TILE)];
    __shared__ int smem_tok[MOEF_M_TILE];

    if (threadIdx.x < MOEF_M_TILE) {
        const int r = threadIdx.x;
        smem_tok[r] = (sorted_token_ids && (cta_m_local + r) < M_expert)
            ? sorted_token_ids[cta_m + r] : (int)(cta_m + r);
    }
    __syncthreads();

    v8f acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const bool warp_live = (cta_m_local + (int)warp_m_offset) < M_expert;

    // K_STEP 64: A is 64 rows x 64 cols f16 = 4 uint4 per thread (rows r, r+16, r+32, r+48);
    // B is 32 k-pairs x 128 n = two uint4 per thread (k-pairs kp and kp + 16).
    const unsigned int a_row_base = threadIdx.x >> 3;
    const unsigned int a_col = (threadIdx.x & 7) << 3;
    const unsigned int b_kp = threadIdx.x >> 3;
    const unsigned int b_ns = (threadIdx.x & 7) << 4;
    unsigned int a_row[4]; bool a_ok[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) {
        a_row[q] = (unsigned int)smem_tok[16 * q + a_row_base];
        a_ok[q] = (cta_m_local + 16 * q + (int)a_row_base) < M_expert;
    }

    #define MOEF_LOAD(kb, ra, rb, rs) do { \
        const unsigned int gc = (kb) + a_col; \
        _Pragma("unroll") \
        for (int q = 0; q < 4; q++) \
            (ra)[q] = (a_ok[q] && gc + 7 < K) ? *(const uint4*)&A[(unsigned long long)a_row[q] * K + gc] : uint4{0, 0, 0, 0}; \
        const unsigned int gns = cta_n + b_ns; \
        _Pragma("unroll") \
        for (int hh2 = 0; hh2 < 2; hh2++) { \
            const unsigned int kp = b_kp + 16u * hh2; \
            const unsigned int gke = (kb) + (kp << 1); \
            (rb)[hh2] = ((gke + 1 <= K) && (gns + 15 < N)) \
                ? *(const uint4*)&B_expert[(unsigned long long)(gke >> 1) * N + gns] : uint4{0, 0, 0, 0}; \
            const unsigned int sg = (kb) / MOEF_GROUP + (kp >> 3); \
            (rs)[hh2] = (gns + 15 < N && gke < K) ? *(const uint4*)&S_expert[(unsigned long long)sg * N + gns] : uint4{0, 0, 0, 0}; \
        } \
    } while (0)

    #define MOEF_STORE(buf, ra, rb, rs) do { \
        _Pragma("unroll") \
        for (int q = 0; q < 4; q++) \
            *(uint4*)&smem_A[(buf)][16 * q + a_row_base][a_col] = A_BF16 ? bf16x8_to_f16x8((ra)[q]) : (ra)[q]; \
        _Pragma("unroll") \
        for (int hh2 = 0; hh2 < 2; hh2++) { \
        const unsigned int kp = b_kp + 16u * hh2; \
        const unsigned int* pw = (const unsigned int*)&(rb)[hh2]; \
        const unsigned int* ps = (const unsigned int*)&(rs)[hh2]; \
        _Pragma("unroll") \
        for (int d = 0; d < 4; d++) { \
            const unsigned int hl = e2m1x4_f16hi(pw[d] & 0x0F0F0F0Fu); \
            const unsigned int hh = e2m1x4_f16hi((pw[d] >> 4) & 0x0F0F0F0Fu); \
            const v2h s01 = e4m3x2_f16(ps[d] & 0xFFFFu); \
            const v2h s23 = e4m3x2_f16(ps[d] >> 16); \
            _Pragma("unroll") \
            for (int j = 0; j < 4; j++) { \
                const unsigned int sel = 0x0Cu | ((unsigned)j << 8) | (0x0Cu << 16) | ((4u + j) << 24); \
                const unsigned int wb = __builtin_amdgcn_perm(hh, hl, sel); \
                v2h w; __builtin_memcpy(&w, &wb, 4); \
                const _Float16 s = (j == 0) ? s01.x : (j == 1) ? s01.y : (j == 2) ? s23.x : s23.y; \
                w = w * (v2h){s, s}; \
                *(v2h*)&smem_B[(buf)][MOEF_B_OFF(b_ns + d * 4 + j) + kp * 2] = w; \
            } \
        } \
        } \
    } while (0)

    #define MOEF_COMPUTE(buf) if (warp_live) do { \
        const unsigned int m_row = warp_m_offset + (lane_id & 15); \
        _Pragma("unroll") \
        for (int h = 0; h < 4; h++) { \
            v16h a; __builtin_memcpy(&a, &smem_A[(buf)][m_row][h * 16], 32); \
            _Pragma("unroll") \
            for (int nb = 0; nb < 8; nb++) { \
                v16h b; __builtin_memcpy(&b, &smem_B[(buf)][MOEF_B_OFF(nb * 16 + (lane_id & 15)) + h * 16], 32); \
                acc[nb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[nb]); \
            } \
        } \
    } while (0)

    uint4 ra[4], rb[2], rs[2];
    MOEF_LOAD(0, ra, rb, rs);
    MOEF_STORE(0, ra, rb, rs);
    __syncthreads();
    // One LDS buffer (31 -> ~15.6 KB per CTA, so twice the CTAs fit per WGP; the
    // double-buffered kernel was LDS-occupancy-bound). The register prefetch still
    // overlaps the next tile's global loads with this tile's WMMA; the price is a
    // second barrier per K-step. Same operands in the same order: bit-identical.
    for (unsigned int kb = MOEF_K_STEP; kb < K; kb += MOEF_K_STEP) {
        MOEF_LOAD(kb, ra, rb, rs);
        MOEF_COMPUTE(0);
        __syncthreads();
        MOEF_STORE(0, ra, rb, rs);
        __syncthreads();
    }
    MOEF_COMPUTE(0);
    #undef MOEF_LOAD
    #undef MOEF_STORE
    #undef MOEF_COMPUTE

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const unsigned int rl = warp_m_offset + 2 * e + (lane_id >> 4);
            const unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(rl + cta_m_local) < M_expert && c < N)
                C[(unsigned long long)(cta_m + rl) * N + c] = __float2bfloat16(acc[nb][e] * scale2);
        }
}

// Drop-in twins of the production MoE kernels: SAME signatures (bf16 A).
extern "C" __global__ __launch_bounds__(128)
void moe_w4a16_fused_gate_up_t_f16a(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals,
    __nv_bfloat16* __restrict__ C_gate, __nv_bfloat16* __restrict__ C_up,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    unsigned int num_experts, unsigned int N, unsigned int K)
{
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M_expert = expert_offsets[e + 1] - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * MOEF_M_TILE;
    if (cta_m_local >= M_expert) return;
    const unsigned int gn = blockIdx.x * MOEF_N_TILE;
    const bool up = gn >= N;
    const unsigned char* B = (const unsigned char*)(up ? up_packed_ptrs[e] : gate_packed_ptrs[e]);
    if (B == 0) return;
    moef_body<true>((const unsigned short*)A, B, (const unsigned char*)(up ? up_scale_ptrs[e] : gate_scale_ptrs[e]),
              up ? up_scale2_vals[e] : gate_scale2_vals[e], up ? C_up : C_gate,
              sorted_token_ids, m_start, M_expert, cta_m_local, up ? gn - N : gn, N, K);
}

extern "C" __global__ __launch_bounds__(128)
void moe_w4a16_grouped_gemm_ptrtable_t_f16a(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    unsigned int num_experts, unsigned int N, unsigned int K)
{
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M_expert = expert_offsets[e + 1] - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * MOEF_M_TILE;
    if (cta_m_local >= M_expert) return;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (B == 0) return;
    moef_body<true>((const unsigned short*)A, B, (const unsigned char*)scale_ptrs[e], scale2_vals[e], C,
              sorted_token_ids, m_start, M_expert, cta_m_local, blockIdx.x * MOEF_N_TILE, N, K);
}

#define MOEFS_N_TILE 64
#define MOEFS_B_OFF(n) ((n) * MOEF_B_ROW + ((n) >> 4) * 8)

// Shared body of `moe_w4a16_fused_gate_up_silu_t_f16a`: BOTH projections in one
// pass (gate in `smem_Bg`, up in `smem_Bu`), then `silu(g) * u` fused in the
// epilogue written to `C_gate` — the buffer `down` reads next, so the separate
// `moe_silu_mul` launch disappears. N_TILE 64 keeps the same 64-VGPR
// accumulator budget as `moef_body` (2 x v8f[4]); LDS is one A slab + two B
// slabs (~27.9 KB), same footprint class as `moef_body`.
__device__ __forceinline__ void moefs_body(
    const unsigned short* __restrict__ A, const unsigned char* __restrict__ B_gate,
    const unsigned char* __restrict__ S_gate, float gate_scale2,
    const unsigned char* __restrict__ B_up, const unsigned char* __restrict__ S_up,
    float up_scale2, __nv_bfloat16* __restrict__ C_gate,
    const int* __restrict__ sorted_token_ids, int m_start, int M_expert, int cta_m_local,
    unsigned int cta_n, unsigned int N, unsigned int K)
{
    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int lane_id = threadIdx.x % 32;
    const unsigned int warp_m_offset = warp_id * 16;

    __shared__ __align__(16) _Float16 smem_A[1][MOEF_M_TILE][MOEF_K_STEP + 8];
    __shared__ __align__(16) _Float16 smem_Bg[1][MOEFS_B_OFF(MOEFS_N_TILE)];
    __shared__ __align__(16) _Float16 smem_Bu[1][MOEFS_B_OFF(MOEFS_N_TILE)];
    __shared__ int smem_tok[MOEF_M_TILE];

    if (threadIdx.x < MOEF_M_TILE) {
        const int r = threadIdx.x;
        smem_tok[r] = (sorted_token_ids && (cta_m_local + r) < M_expert)
            ? sorted_token_ids[cta_m + r] : (int)(cta_m + r);
    }
    __syncthreads();

    v8f acc_g[4], acc_u[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        acc_g[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const bool warp_live = (cta_m_local + (int)warp_m_offset) < M_expert;

    // N_TILE 64 / K_STEP 64: A is 64 rows x 64 cols f16 = 4 uint4 per thread;
    // B is 32 k-pairs x 64 n = ONE uint4 per thread (and one for its scales),
    // per projection: 128 threads = 32 kp x 4 x 16 n exactly.
    const unsigned int a_row_base = threadIdx.x >> 3;
    const unsigned int a_col = (threadIdx.x & 7) << 3;
    const unsigned int b_kp = threadIdx.x >> 2;
    const unsigned int b_ns = (threadIdx.x & 3) << 4;
    unsigned int a_row[4]; bool a_ok[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) {
        a_row[q] = (unsigned int)smem_tok[16 * q + a_row_base];
        a_ok[q] = (cta_m_local + 16 * q + (int)a_row_base) < M_expert;
    }

    #define MOEFS_LOAD(kb, ra, rbg, rsg, rbu, rsu) do { \
        const unsigned int gc = (kb) + a_col; \
        _Pragma("unroll") \
        for (int q = 0; q < 4; q++) \
            (ra)[q] = (a_ok[q] && gc + 7 < K) ? *(const uint4*)&A[(unsigned long long)a_row[q] * K + gc] : uint4{0, 0, 0, 0}; \
        const unsigned int gns = cta_n + b_ns; \
        const unsigned int gke = (kb) + (b_kp << 1); \
        const unsigned int sg = (kb) / MOEF_GROUP + (b_kp >> 3); \
        (rbg) = ((gke + 1 <= K) && (gns + 15 < N)) \
            ? *(const uint4*)&B_gate[(unsigned long long)(gke >> 1) * N + gns] : uint4{0, 0, 0, 0}; \
        (rsg) = (gns + 15 < N && gke < K) ? *(const uint4*)&S_gate[(unsigned long long)sg * N + gns] : uint4{0, 0, 0, 0}; \
        (rbu) = ((gke + 1 <= K) && (gns + 15 < N)) \
            ? *(const uint4*)&B_up[(unsigned long long)(gke >> 1) * N + gns] : uint4{0, 0, 0, 0}; \
        (rsu) = (gns + 15 < N && gke < K) ? *(const uint4*)&S_up[(unsigned long long)sg * N + gns] : uint4{0, 0, 0, 0}; \
    } while (0)

    #define MOEFS_DEQ(rb, rs, buf) do { \
        const unsigned int* pw = (const unsigned int*)&(rb); \
        const unsigned int* ps = (const unsigned int*)&(rs); \
        _Pragma("unroll") \
        for (int d = 0; d < 4; d++) { \
            const unsigned int hl = e2m1x4_f16hi(pw[d] & 0x0F0F0F0Fu); \
            const unsigned int hh = e2m1x4_f16hi((pw[d] >> 4) & 0x0F0F0F0Fu); \
            const v2h s01 = e4m3x2_f16(ps[d] & 0xFFFFu); \
            const v2h s23 = e4m3x2_f16(ps[d] >> 16); \
            _Pragma("unroll") \
            for (int j = 0; j < 4; j++) { \
                const unsigned int sel = 0x0Cu | ((unsigned)j << 8) | (0x0Cu << 16) | ((4u + j) << 24); \
                const unsigned int wb = __builtin_amdgcn_perm(hh, hl, sel); \
                v2h w; __builtin_memcpy(&w, &wb, 4); \
                const _Float16 s = (j == 0) ? s01.x : (j == 1) ? s01.y : (j == 2) ? s23.x : s23.y; \
                w = w * (v2h){s, s}; \
                *(v2h*)&(buf)[MOEFS_B_OFF(b_ns + d * 4 + j) + b_kp * 2] = w; \
            } \
        } \
    } while (0)

    #define MOEFS_STORE(ra, rbg, rsg, rbu, rsu) do { \
        _Pragma("unroll") \
        for (int q = 0; q < 4; q++) \
            *(uint4*)&smem_A[0][16 * q + a_row_base][a_col] = bf16x8_to_f16x8((ra)[q]); \
        MOEFS_DEQ((rbg), (rsg), smem_Bg[0]); \
        MOEFS_DEQ((rbu), (rsu), smem_Bu[0]); \
    } while (0)

    #define MOEFS_COMPUTE() if (warp_live) do { \
        const unsigned int m_row = warp_m_offset + (lane_id & 15); \
        _Pragma("unroll") \
        for (int h = 0; h < 4; h++) { \
            v16h a; __builtin_memcpy(&a, &smem_A[0][m_row][h * 16], 32); \
            _Pragma("unroll") \
            for (int nb = 0; nb < 4; nb++) { \
                v16h bg, bu; \
                __builtin_memcpy(&bg, &smem_Bg[0][MOEFS_B_OFF(nb * 16 + (lane_id & 15)) + h * 16], 32); \
                __builtin_memcpy(&bu, &smem_Bu[0][MOEFS_B_OFF(nb * 16 + (lane_id & 15)) + h * 16], 32); \
                acc_g[nb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bg, acc_g[nb]); \
                acc_u[nb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bu, acc_u[nb]); \
            } \
        } \
    } while (0)

    uint4 ra[4], rbg, rsg, rbu, rsu;
    MOEFS_LOAD(0, ra, rbg, rsg, rbu, rsu);
    MOEFS_STORE(ra, rbg, rsg, rbu, rsu);
    __syncthreads();
    for (unsigned int kb = MOEF_K_STEP; kb < K; kb += MOEF_K_STEP) {
        MOEFS_LOAD(kb, ra, rbg, rsg, rbu, rsu);
        MOEFS_COMPUTE();
        __syncthreads();
        MOEFS_STORE(ra, rbg, rsg, rbu, rsu);
        __syncthreads();
    }
    MOEFS_COMPUTE();
    #undef MOEFS_LOAD
    #undef MOEFS_DEQ
    #undef MOEFS_STORE
    #undef MOEFS_COMPUTE

    #pragma unroll
    for (int nb = 0; nb < 4; nb++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const unsigned int rl = warp_m_offset + 2 * e + (lane_id >> 4);
            const unsigned int c = cta_n + nb * 16 + (lane_id & 15);
            if ((int)(rl + cta_m_local) < M_expert && c < N) {
                // BF16-round BOTH operands first: bit-identical to the
                // separate gate_up write + `moe_silu_mul` read-back.
                const float g = __bfloat162float(__float2bfloat16(acc_g[nb][e] * gate_scale2));
                const float u = __bfloat162float(__float2bfloat16(acc_u[nb][e] * up_scale2));
                C_gate[(unsigned long long)(cta_m + rl) * N + c] =
                    __float2bfloat16((g / (1.0f + __expf(-g))) * u);
            }
        }
}

// Fused gate+up+SiLU twin of `moe_w4a16_fused_gate_up_t_f16a` (SAME signature;
// `C_up` is unused — `silu(gate) * up` lands in `C_gate`, which the following
// `down` reads directly). N_TILE 64: grid.x covers `ceil(N/64)` columns.
extern "C" __global__ __launch_bounds__(128)
void moe_w4a16_fused_gate_up_silu_t_f16a(
    const __nv_bfloat16* __restrict__ A,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals,
    __nv_bfloat16* __restrict__ C_gate, __nv_bfloat16* __restrict__ C_up,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    unsigned int num_experts, unsigned int N, unsigned int K)
{
    (void)C_up;
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M_expert = expert_offsets[e + 1] - m_start;
    if (M_expert <= 0) return;
    const int cta_m_local = blockIdx.y * MOEF_M_TILE;
    if (cta_m_local >= M_expert) return;
    const unsigned char* bg = (const unsigned char*)gate_packed_ptrs[e];
    const unsigned char* bu = (const unsigned char*)up_packed_ptrs[e];
    if (bg == 0 || bu == 0) return;
    moefs_body((const unsigned short*)A, bg, (const unsigned char*)gate_scale_ptrs[e],
               gate_scale2_vals[e], bu, (const unsigned char*)up_scale_ptrs[e],
               up_scale2_vals[e], C_gate, sorted_token_ids, m_start, M_expert,
               cta_m_local, blockIdx.x * MOEFS_N_TILE, N, K);
}

// ── Wave 15: Bit-exact compact GPU worklist + Vec-LDS 4x M-tile reuse (gfx1151) ──
// Eliminates all 40 per-chunk host `exact_tiles` syncs and ~75% dead CTAs,
// stages raw packed FP4 in transposed LDS (`ds_read_b64`, 0 bank conflicts)
// and reuses each warp's dequanted v16h weight fragment across all 4 M-tiles.

__device__ __forceinline__ v16h moef_deq16_u2(uint2 raw8, _Float16 sc) {
    v16h out;
    const v2h sc2 = {sc, sc};
    const unsigned int words[2] = {raw8.x, raw8.y};
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const unsigned int hl = e2m1x4_f16hi(words[w] & 0x0F0F0F0Fu);
        const unsigned int hh = e2m1x4_f16hi((words[w] >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int sel = 0x0Cu | ((unsigned)j << 8) | (0x0Cu << 16) | ((4u + j) << 24);
            const unsigned int wb = __builtin_amdgcn_perm(hh, hl, sel);
            v2h p; __builtin_memcpy(&p, &wb, 4);
            p = p * sc2;
            out[w * 8 + j * 2 + 0] = p.x;
            out[w * 8 + j * 2 + 1] = p.y;
        }
    }
    return out;
}

__device__ __forceinline__ void moef_transpose4x4_u8(
    unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3,
    unsigned int& c0, unsigned int& c1, unsigned int& c2, unsigned int& c3)
{
    const unsigned int t0 = __builtin_amdgcn_perm(r1, r0, 0x05010400u);
    const unsigned int t1 = __builtin_amdgcn_perm(r1, r0, 0x07030602u);
    const unsigned int t2 = __builtin_amdgcn_perm(r3, r2, 0x05010400u);
    const unsigned int t3 = __builtin_amdgcn_perm(r3, r2, 0x07030602u);
    c0 = __builtin_amdgcn_perm(t2, t0, 0x05040100u);
    c1 = __builtin_amdgcn_perm(t2, t0, 0x07060302u);
    c2 = __builtin_amdgcn_perm(t3, t1, 0x05040100u);
    c3 = __builtin_amdgcn_perm(t3, t1, 0x07060302u);
}

// 1-block GPU worklist builder: wl_out[i] = expert | (m_tile << 16), wl_count[0] = total.
// Grid: (1, 1, 1), Block: (256, 1, 1). Supports up to 1024 experts cleanly.
extern "C" __global__ __launch_bounds__(256)
void moe_build_m64_worklist(
    const int* __restrict__ expert_offsets,
    unsigned int* __restrict__ wl_out,
    unsigned int* __restrict__ wl_count,
    unsigned int num_experts)
{
    __shared__ unsigned int s_cnt[1024];
    const unsigned int tid = threadIdx.x;
    for (unsigned int e = tid; e < num_experts; e += 256u) {
        const int rows = expert_offsets[e + 1u] - expert_offsets[e];
        s_cnt[e] = (rows > 0) ? (unsigned int)((rows + 63) / 64) : 0u;
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned int acc = 0u;
        for (unsigned int e = 0u; e < num_experts; ++e) {
            const unsigned int c = s_cnt[e];
            s_cnt[e] = acc;
            acc += c;
        }
        wl_count[0] = acc;
    }
    __syncthreads();
    for (unsigned int e = tid; e < num_experts; e += 256u) {
        const int rows = expert_offsets[e + 1u] - expert_offsets[e];
        if (rows <= 0) continue;
        const unsigned int nt = (unsigned int)((rows + 63) / 64);
        const unsigned int base = s_cnt[e];
        for (unsigned int t = 0u; t < nt; ++t) {
            wl_out[base + t] = e | (t << 16);
        }
    }
}

// Fused gate+up+SiLU (N_TILE=128, 256t, 20.4 KB LDS, 4x M-tile reuse, compact worklist).
// Grid: (ceil(N/128), max_wl, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void moe_w4a16_fused_gate_up_silu_t_f16a_wl(
    const __nv_bfloat16* __restrict__ A_bf,
    const unsigned long long* __restrict__ gp,
    const unsigned long long* __restrict__ gs,
    const float* __restrict__ gs2_arr,
    const unsigned long long* __restrict__ up,
    const unsigned long long* __restrict__ us,
    const float* __restrict__ us2_arr,
    __nv_bfloat16* __restrict__ C_gate,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const unsigned int* __restrict__ wl,
    const unsigned int* __restrict__ wl_count,
    unsigned int N, unsigned int K)
{
    const unsigned int item = blockIdx.y;
    if (item >= wl_count[0]) return;
    const unsigned int packed = wl[item];
    const unsigned int e = packed & 0xFFFFu;
    const int cta_m_local = (int)(packed >> 16) * 64;
    const int m_start = expert_offsets[e], M_expert = expert_offsets[e + 1u] - m_start;
    const unsigned char* Bg = (const unsigned char*)gp[e];
    const unsigned char* Bu = (const unsigned char*)up[e];
    if (!Bg || !Bu) return;
    const unsigned char* Sg = (const unsigned char*)gs[e];
    const unsigned char* Su = (const unsigned char*)us[e];
    const float gs2 = gs2_arr[e], us2 = us2_arr[e];
    const unsigned short* A = (const unsigned short*)A_bf;
    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int cta_n = blockIdx.x * 128u;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int sub = lane_id & 15u;
    const unsigned int half = lane_id >> 4;
    const unsigned int lcol = warp_id * 16u + sub;
    const unsigned int ncol = cta_n + lcol;

    __shared__ __align__(16) _Float16 smem_A[64][72];
    __shared__ __align__(16) unsigned int sBg[128][10];
    __shared__ __align__(16) unsigned int sBu[128][10];
    __shared__ __align__(16) unsigned char sSg[4][128];
    __shared__ __align__(16) unsigned char sSu[4][128];
    __shared__ int smem_tok[64];

    if (tid < 64u) {
        smem_tok[tid] = (sorted_token_ids && (cta_m_local + (int)tid) < M_expert)
            ? sorted_token_ids[cta_m + tid] : (int)(cta_m + tid);
    }
    __syncthreads();

    const int n_mtiles = min(4, (M_expert - cta_m_local + 15) / 16);
    v8f acc_g[4], acc_u[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc_g[m] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[m] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const unsigned int a_r0 = tid >> 3, a_c = (tid & 7u) << 3;
    const unsigned int a_row0 = (unsigned int)smem_tok[a_r0];
    const unsigned int a_row1 = (unsigned int)smem_tok[a_r0 + 32u];
    const bool a_ok0 = (cta_m_local + (int)a_r0) < M_expert;
    const bool a_ok1 = (cta_m_local + (int)a_r0 + 32) < M_expert;

    const unsigned int b_kp4 = tid >> 5;
    const unsigned int b_n4 = (tid & 31u) << 2;
    const bool load_sc = (tid < 32u);
    const unsigned int sc_g = tid >> 3, sc_ns = (tid & 7u) << 4;

    uint4 ra0, ra1, rsg = uint4{0, 0, 0, 0}, rsu = uint4{0, 0, 0, 0};
    unsigned int rg[4], ru[4];
    auto load_k = [&](unsigned int kb) {
        const unsigned int gc = kb + a_c;
        ra0 = (a_ok0 && gc + 7u < K) ? *(const uint4*)&A[(size_t)a_row0 * K + gc] : uint4{0, 0, 0, 0};
        ra1 = (a_ok1 && gc + 7u < K) ? *(const uint4*)&A[(size_t)a_row1 * K + gc] : uint4{0, 0, 0, 0};
        const unsigned int gn = cta_n + b_n4;
        const unsigned int kp0 = (kb >> 1) + b_kp4 * 4u;
        const bool ok_n = (gn + 3u < N);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool ok = ok_n && ((kp0 + r) * 2u + 1u <= K);
            rg[r] = ok ? *(const unsigned int*)&Bg[(size_t)(kp0 + r) * N + gn] : 0u;
            ru[r] = ok ? *(const unsigned int*)&Bu[(size_t)(kp0 + r) * N + gn] : 0u;
        }
        if (load_sc) {
            const unsigned int sg = (kb >> 4) + sc_g, sns = cta_n + sc_ns;
            rsg = (sns + 15u < N && (sg << 4) < K) ? *(const uint4*)&Sg[(size_t)sg * N + sns] : uint4{0, 0, 0, 0};
            rsu = (sns + 15u < N && (sg << 4) < K) ? *(const uint4*)&Su[(size_t)sg * N + sns] : uint4{0, 0, 0, 0};
        }
    };
    auto store_k = [&]() {
        *(uint4*)&smem_A[a_r0][a_c]       = bf16x8_to_f16x8(ra0);
        *(uint4*)&smem_A[a_r0 + 32u][a_c] = bf16x8_to_f16x8(ra1);
        unsigned int cg0, cg1, cg2, cg3, cu0, cu1, cu2, cu3;
        moef_transpose4x4_u8(rg[0], rg[1], rg[2], rg[3], cg0, cg1, cg2, cg3);
        moef_transpose4x4_u8(ru[0], ru[1], ru[2], ru[3], cu0, cu1, cu2, cu3);
        sBg[b_n4 + 0][b_kp4] = cg0; sBg[b_n4 + 1][b_kp4] = cg1;
        sBg[b_n4 + 2][b_kp4] = cg2; sBg[b_n4 + 3][b_kp4] = cg3;
        sBu[b_n4 + 0][b_kp4] = cu0; sBu[b_n4 + 1][b_kp4] = cu1;
        sBu[b_n4 + 2][b_kp4] = cu2; sBu[b_n4 + 3][b_kp4] = cu3;
        if (load_sc) {
            *(uint4*)&sSg[sc_g][sc_ns] = rsg;
            *(uint4*)&sSu[sc_g][sc_ns] = rsu;
        }
    };
    auto compute = [&]() {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const v16h bg = moef_deq16_u2(
                *reinterpret_cast<const uint2*>(&sBg[lcol][h * 2]),
                e4m3x2_f16((unsigned int)sSg[h][lcol]).x);
            const v16h bu = moef_deq16_u2(
                *reinterpret_cast<const uint2*>(&sBu[lcol][h * 2]),
                e4m3x2_f16((unsigned int)sSu[h][lcol]).x);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < n_mtiles) {
                    v16h a;
                    __builtin_memcpy(&a, &smem_A[m * 16u + sub][h * 16], 32);
                    acc_g[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bg, acc_g[m]);
                    acc_u[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bu, acc_u[m]);
                }
            }
        }
    };

    load_k(0u);
    store_k();
    __syncthreads();
    for (unsigned int kb = 64u; kb < K; kb += 64u) {
        load_k(kb);
        compute();
        __syncthreads();
        store_k();
        __syncthreads();
    }
    compute();

    if (ncol < N) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= n_mtiles) break;
            #pragma unroll
            for (int ei = 0; ei < 8; ++ei) {
                const unsigned int rl = (unsigned int)m * 16u + 2u * ei + half;
                if ((int)(rl + cta_m_local) < M_expert) {
                    const float g = __bfloat162float(__float2bfloat16(acc_g[m][ei] * gs2));
                    const float u = __bfloat162float(__float2bfloat16(acc_u[m][ei] * us2));
                    C_gate[(size_t)(cta_m + rl) * N + ncol] =
                        __float2bfloat16((g / (1.0f + __expf(-g))) * u);
                }
            }
        }
    }
}

// Grouped down GEMM (N_TILE=256, 256t, double-buffered 1 barrier/step, 4x M-tile reuse, compact worklist).
// Grid: (ceil(N/256), max_wl, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void moe_w4a16_grouped_gemm_ptrtable_t_f16a_wl(
    const __nv_bfloat16* __restrict__ A_bf,
    const unsigned long long* __restrict__ dp,
    const unsigned long long* __restrict__ ds,
    const float* __restrict__ ds2_arr,
    __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ wl,
    const unsigned int* __restrict__ wl_count,
    unsigned int N, unsigned int K)
{
    const unsigned int item = blockIdx.y;
    if (item >= wl_count[0]) return;
    const unsigned int packed = wl[item];
    const unsigned int e = packed & 0xFFFFu;
    const int cta_m_local = (int)(packed >> 16) * 64;
    const int m_start = expert_offsets[e], M_expert = expert_offsets[e + 1u] - m_start;
    const unsigned char* B = (const unsigned char*)dp[e];
    if (!B) return;
    const unsigned char* S = (const unsigned char*)ds[e];
    const float ds2 = ds2_arr[e];
    const unsigned short* A = (const unsigned short*)A_bf;
    const unsigned int cta_m = m_start + cta_m_local;
    const unsigned int cta_n = blockIdx.x * 256u;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int sub = lane_id & 15u;
    const unsigned int half = lane_id >> 4;
    const unsigned int lcol0 = warp_id * 32u + sub, lcol1 = lcol0 + 16u;
    const unsigned int ncol0 = cta_n + lcol0, ncol1 = cta_n + lcol1;

    __shared__ __align__(16) _Float16 smem_A[2][64][72];
    __shared__ __align__(16) unsigned int sB[2][256][10];
    __shared__ __align__(16) unsigned char sS[2][4][256];

    const int n_mtiles = min(4, (M_expert - cta_m_local + 15) / 16);
    v8f acc0[4], acc1[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc0[m] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
        acc1[m] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const unsigned int a_r0 = tid >> 3, a_c = (tid & 7u) << 3;
    const bool a_ok0 = (cta_m_local + (int)a_r0) < M_expert;
    const bool a_ok1 = (cta_m_local + (int)a_r0 + 32) < M_expert;
    const unsigned int b_kp4 = tid >> 5, b_n4 = (tid & 31u) << 2;
    const bool load_sc = (tid < 64u);
    const unsigned int sc_g = tid >> 4, sc_ns = (tid & 15u) << 4;

    uint4 ra0, ra1, rs = uint4{0, 0, 0, 0};
    unsigned int rb0[4], rb1[4];
    auto load_k = [&](unsigned int kb) {
        const unsigned int gc = kb + a_c;
        ra0 = (a_ok0 && gc + 7u < K) ? *(const uint4*)&A[(size_t)(cta_m + a_r0) * K + gc] : uint4{0, 0, 0, 0};
        ra1 = (a_ok1 && gc + 7u < K) ? *(const uint4*)&A[(size_t)(cta_m + a_r0 + 32u) * K + gc] : uint4{0, 0, 0, 0};
        const unsigned int gn0 = cta_n + b_n4, gn1 = gn0 + 128u;
        const unsigned int kp0 = (kb >> 1) + b_kp4 * 4u;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool okk = ((kp0 + r) * 2u + 1u <= K);
            rb0[r] = (okk && gn0 + 3u < N) ? *(const unsigned int*)&B[(size_t)(kp0 + r) * N + gn0] : 0u;
            rb1[r] = (okk && gn1 + 3u < N) ? *(const unsigned int*)&B[(size_t)(kp0 + r) * N + gn1] : 0u;
        }
        if (load_sc) {
            const unsigned int sg = (kb >> 4) + sc_g, sns = cta_n + sc_ns;
            rs = (sns + 15u < N && (sg << 4) < K) ? *(const uint4*)&S[(size_t)sg * N + sns] : uint4{0, 0, 0, 0};
        }
    };
    auto store_k = [&](unsigned int buf) {
        *(uint4*)&smem_A[buf][a_r0][a_c]       = bf16x8_to_f16x8(ra0);
        *(uint4*)&smem_A[buf][a_r0 + 32u][a_c] = bf16x8_to_f16x8(ra1);
        unsigned int c0, c1, c2, c3;
        moef_transpose4x4_u8(rb0[0], rb0[1], rb0[2], rb0[3], c0, c1, c2, c3);
        sB[buf][b_n4 + 0][b_kp4] = c0; sB[buf][b_n4 + 1][b_kp4] = c1;
        sB[buf][b_n4 + 2][b_kp4] = c2; sB[buf][b_n4 + 3][b_kp4] = c3;
        moef_transpose4x4_u8(rb1[0], rb1[1], rb1[2], rb1[3], c0, c1, c2, c3);
        sB[buf][b_n4 + 128][b_kp4] = c0; sB[buf][b_n4 + 129][b_kp4] = c1;
        sB[buf][b_n4 + 130][b_kp4] = c2; sB[buf][b_n4 + 131][b_kp4] = c3;
        if (load_sc) *(uint4*)&sS[buf][sc_g][sc_ns] = rs;
    };
    auto compute = [&](unsigned int buf) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const v16h b0 = moef_deq16_u2(
                *reinterpret_cast<const uint2*>(&sB[buf][lcol0][h * 2]),
                e4m3x2_f16((unsigned int)sS[buf][h][lcol0]).x);
            const v16h b1 = moef_deq16_u2(
                *reinterpret_cast<const uint2*>(&sB[buf][lcol1][h * 2]),
                e4m3x2_f16((unsigned int)sS[buf][h][lcol1]).x);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < n_mtiles) {
                    v16h a;
                    __builtin_memcpy(&a, &smem_A[buf][m * 16u + sub][h * 16], 32);
                    acc0[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc0[m]);
                    acc1[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc1[m]);
                }
            }
        }
    };

    load_k(0u);
    store_k(0u);
    __syncthreads();
    unsigned int buf = 0u;
    for (unsigned int kb = 64u; kb < K; kb += 64u) {
        load_k(kb);
        compute(buf);
        buf ^= 1u;
        store_k(buf);
        __syncthreads();
    }
    compute(buf);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= n_mtiles) break;
        #pragma unroll
        for (int ei = 0; ei < 8; ++ei) {
            const unsigned int rl = (unsigned int)m * 16u + 2u * ei + half;
            if ((int)(rl + cta_m_local) < M_expert) {
                if (ncol0 < N) C[(size_t)(cta_m + rl) * N + ncol0] = __float2bfloat16(acc0[m][ei] * ds2);
                if (ncol1 < N) C[(size_t)(cta_m + rl) * N + ncol1] = __float2bfloat16(acc1[m][ei] * ds2);
            }
        }
    }
}
