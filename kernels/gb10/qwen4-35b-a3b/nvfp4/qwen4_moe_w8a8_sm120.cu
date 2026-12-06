// SPDX-License-Identifier: AGPL-3.0-only
// Ported from Enntity/atlas cdf3820e4 (AGPL-3.0-only).
//
// Target-local SM120/SM121 native FP8 W8A8 grouped GEMM for official
// block-128 FP8 MoE prefill (`qwen4-35b-a3b`).
//
// Same worklist contract as `moe_w8a8_grouped_gemm_pm4` (M_TILE=128,
// N_TILE=64, 1D compacted worklist built by `moe_build_tile_worklist`),
// but runs hardware `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
// directly on FP8 operands in shared memory (zero BF16 dequant, K_STEP=64,
// 2x tensor-core throughput, bank-conflict-free 80-byte smem stride,
// exact block-128 FP32 scale fold).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define SM120_M_TILE 128u
#define SM120_N_TILE 64u
#define SM120_K_STEP 64u
#define SM120_STRIDE 80u  // 64 + 16 pad: 16B aligned + zero smem bank conflicts
#define SM120_THREADS 256u
#define SM120_NT_PER_WARP 8u  // 64 / 8
#define SM120_FP8_BLOCK 128u

__device__ __forceinline__ void sm120_cp_async_cg_16_pred(
    void* dst_smem, const void* src_gmem, bool pred
) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_bytes = pred ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(src_gmem), "r"(src_bytes)
    );
}

__device__ __forceinline__ void sm120_mma_e4m3(
    float (&acc)[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

extern "C" __global__ void __launch_bounds__(SM120_THREADS, 2) qwen4_moe_w8a8_grouped_sm120(
    const unsigned char* __restrict__ A_fp8,                // [total_tokens, K] FP8 E4M3
    const float* __restrict__ a_scale,                      // [total_tokens, K/128] FP32
    const unsigned long long* __restrict__ B_weight_ptrs,   // [num_experts] -> [N, K] FP8
    const unsigned long long* __restrict__ B_scale_ptrs,    // [num_experts] -> [N/128, K/128] FP32
    __nv_bfloat16* __restrict__ C,                          // [total_expanded, N] BF16
    const int* __restrict__ expert_offsets,                 // [num_experts + 1]
    const int* __restrict__ sorted_token_ids,               // [total_expanded] or NULL
    unsigned int num_experts,
    unsigned int N,
    unsigned int K,
    const unsigned int* __restrict__ worklist,              // [*total_tiles * 2]
    const int* __restrict__ total_tiles                     // [1]
) {
    __shared__ __align__(16) unsigned char smem_A[2][SM120_M_TILE][SM120_STRIDE];
    __shared__ __align__(16) unsigned char smem_B[2][SM120_N_TILE][SM120_STRIDE];

    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    const unsigned int warp_m_offset = warp_id * 16u;
    const unsigned int group_id = lane_id >> 2;
    const unsigned int tid = lane_id & 3u;

    const int total = *total_tiles;
    const unsigned int k_blocks = (K + SM120_FP8_BLOCK - 1u) / SM120_FP8_BLOCK;
    const unsigned int n_steps = (K + SM120_K_STEP - 1u) / SM120_K_STEP;

    for (int wid = static_cast<int>(blockIdx.x); wid < total; wid += static_cast<int>(gridDim.x)) {
        __syncthreads();

        const unsigned int expert_id = worklist[wid * 2 + 0];
        const unsigned int packed = worklist[wid * 2 + 1];
        const unsigned int mt = packed >> 6;
        const unsigned int nt = packed & 0x3Fu;

        const int m_start = expert_offsets[expert_id];
        const int M_expert = expert_offsets[expert_id + 1] - m_start;
        if (M_expert <= 0) continue;

        const unsigned char* B_exp = reinterpret_cast<const unsigned char*>(B_weight_ptrs[expert_id]);
        const float* S_exp = reinterpret_cast<const float*>(B_scale_ptrs[expert_id]);
        if (B_exp == nullptr) continue;

        const unsigned int cta_m_local = mt * SM120_M_TILE;
        const unsigned int cta_n = nt * SM120_N_TILE;
        const unsigned int n_block = cta_n / SM120_FP8_BLOCK;

        float inner_acc[SM120_NT_PER_WARP][4];
        float outer_acc[SM120_NT_PER_WARP][4];
#pragma unroll
        for (unsigned int i = 0; i < SM120_NT_PER_WARP; i++) {
            inner_acc[i][0] = 0.0f; inner_acc[i][1] = 0.0f;
            inner_acc[i][2] = 0.0f; inner_acc[i][3] = 0.0f;
            outer_acc[i][0] = 0.0f; outer_acc[i][1] = 0.0f;
            outer_acc[i][2] = 0.0f; outer_acc[i][3] = 0.0f;
        }

        const unsigned int r0 = cta_m_local + warp_m_offset + group_id;
        const unsigned int r1 = r0 + 8u;
        const int t0 = (r0 < static_cast<unsigned int>(M_expert))
            ? (sorted_token_ids ? sorted_token_ids[m_start + static_cast<int>(r0)] : m_start + static_cast<int>(r0))
            : -1;
        const int t1 = (r1 < static_cast<unsigned int>(M_expert))
            ? (sorted_token_ids ? sorted_token_ids[m_start + static_cast<int>(r1)] : m_start + static_cast<int>(r1))
            : -1;

        auto prefetch = [&](unsigned int step, unsigned int stage) {
            const unsigned int k_base = step * SM120_K_STEP;
            // A: 128 rows x 64 B = 512 chunks of 16 B (2 per thread)
#pragma unroll
            for (unsigned int iter = 0; iter < 2u; iter++) {
                const unsigned int c = threadIdx.x + iter * SM120_THREADS;
                const unsigned int row = c >> 2;
                const unsigned int kcol = (c & 3u) << 4;
                const unsigned int m_global = cta_m_local + row;
                const unsigned int gk = k_base + kcol;
                const bool valid = (m_global < static_cast<unsigned int>(M_expert)) && (gk + 16u <= K);
                const unsigned char* src = A_fp8;
                if (valid) {
                    const int sidx = m_start + static_cast<int>(m_global);
                    const int tok = sorted_token_ids ? sorted_token_ids[sidx] : sidx;
                    src = A_fp8 + static_cast<size_t>(tok) * K + gk;
                }
                sm120_cp_async_cg_16_pred(&smem_A[stage][row][kcol], src, valid);
            }
            // B: 64 rows x 64 B = 256 chunks of 16 B (1 per thread)
            {
                const unsigned int nrow = threadIdx.x >> 2;
                const unsigned int kcol = (threadIdx.x & 3u) << 4;
                const unsigned int gn = cta_n + nrow;
                const unsigned int gk = k_base + kcol;
                const bool valid = (gn < N) && (gk + 16u <= K);
                const unsigned char* src = valid ? (B_exp + static_cast<size_t>(gn) * K + gk) : B_exp;
                sm120_cp_async_cg_16_pred(&smem_B[stage][nrow][kcol], src, valid);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0u) {
            prefetch(0u, 0u);
        }

        const unsigned int fr0 = warp_m_offset + group_id;
        const unsigned int fr1 = fr0 + 8u;

        for (unsigned int step = 0u; step < n_steps; step++) {
            const unsigned int cur = step & 1u;
            if (step + 1u < n_steps) {
                prefetch(step + 1u, cur ^ 1u);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

#pragma unroll
            for (unsigned int sub = 0u; sub < 2u; sub++) {
                const unsigned int k_off = sub * 32u;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr0][k_off + 4u * tid]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr1][k_off + 4u * tid]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr0][k_off + 16u + 4u * tid]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr1][k_off + 16u + 4u * tid]);
#pragma unroll
                for (unsigned int n_tile = 0u; n_tile < SM120_NT_PER_WARP; n_tile++) {
                    const unsigned int nc = n_tile * 8u + group_id;
                    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_B[cur][nc][k_off + 4u * tid]);
                    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_B[cur][nc][k_off + 16u + 4u * tid]);
                    sm120_mma_e4m3(inner_acc[n_tile], a0, a1, a2, a3, b0, b1);
                }
            }

            if (step + 1u < n_steps) {
                __syncthreads();
            }

            // Fold exact block-128 FP32 scales every 2 steps (2 * 64 = 128).
            if ((step & 1u) == 1u || step + 1u == n_steps) {
                const unsigned int k_block = (step * SM120_K_STEP) / SM120_FP8_BLOCK;
                const float bs = S_exp[n_block * k_blocks + k_block];
                const float as0 = (t0 >= 0) ? a_scale[static_cast<size_t>(t0) * k_blocks + k_block] : 0.0f;
                const float as1 = (t1 >= 0) ? a_scale[static_cast<size_t>(t1) * k_blocks + k_block] : 0.0f;
                const float s0 = as0 * bs;
                const float s1 = as1 * bs;
#pragma unroll
                for (unsigned int i = 0u; i < SM120_NT_PER_WARP; i++) {
                    outer_acc[i][0] += inner_acc[i][0] * s0;
                    outer_acc[i][1] += inner_acc[i][1] * s0;
                    outer_acc[i][2] += inner_acc[i][2] * s1;
                    outer_acc[i][3] += inner_acc[i][3] * s1;
                    inner_acc[i][0] = 0.0f; inner_acc[i][1] = 0.0f;
                    inner_acc[i][2] = 0.0f; inner_acc[i][3] = 0.0f;
                }
            }
        }

#pragma unroll
        for (unsigned int n_tile = 0u; n_tile < SM120_NT_PER_WARP; n_tile++) {
            const unsigned int col0 = cta_n + n_tile * 8u + tid * 2u;
            const unsigned int col1 = col0 + 1u;
            if (r0 < static_cast<unsigned int>(M_expert)) {
                const size_t out_row = static_cast<size_t>(m_start + static_cast<int>(r0));
                if (col0 < N) C[out_row * N + col0] = __float2bfloat16(outer_acc[n_tile][0]);
                if (col1 < N) C[out_row * N + col1] = __float2bfloat16(outer_acc[n_tile][1]);
            }
            if (r1 < static_cast<unsigned int>(M_expert)) {
                const size_t out_row = static_cast<size_t>(m_start + static_cast<int>(r1));
                if (col0 < N) C[out_row * N + col0] = __float2bfloat16(outer_acc[n_tile][2]);
                if (col1 < N) C[out_row * N + col1] = __float2bfloat16(outer_acc[n_tile][3]);
            }
        }
    }
}
