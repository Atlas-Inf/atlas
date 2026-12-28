// SPDX-License-Identifier: AGPL-3.0-only

// Target-local Qwen4-35B-A3B overlay of `qwen4exp_decode_fuse.cu`: inherits
// every single-sequence and 8-row kernel verbatim and adds 48-sequence wide
// decode (`qwen4exp_gdn_decode_fused_rows48`) and deferred verify
// (`qwen4exp_gdn_verify_defer_rows48`) entry points so C=48 runs in 1 launch
// per GDN layer (32.0 exact SM waves on 48 SMs, 0 tail waves) instead of 6.

#include "../../qwen3.8-flash-next/nvfp4/qwen4exp_decode_fuse.cu"

#define QDF_ROWS_WIDE 48

struct QdfRowStates48 {
    float* h[QDF_ROWS_WIDE];
    float* conv[QDF_ROWS_WIDE];
};

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_decode_fused_rows48(
    const __grid_constant__ QdfRowStates48 states,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in,
    const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    const unsigned int r = blockIdx.y;
    const unsigned long long conv_dim = (2ull * num_k_heads + num_v_heads) * QDF_D;
    const __nv_bfloat16* qkv = qkvz + (unsigned long long)r * qkvz_stride;
    float* g = gates + 2ull * r * num_v_heads;
    qdf_gdn_block<false>(states.h[r], states.conv[r], qkv, conv_w, ba_in + (unsigned long long)r * ba_k,
                  ba_w, a_log, dt_bias, g, g + num_v_heads, qkv + conv_dim, norm_w,
                  out + (unsigned long long)r * num_v_heads * QDF_D, num_k_heads, num_v_heads,
                  ba_k, head_dim, l2_eps, eps);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_decode_fused_rows48_bf16(
    const __grid_constant__ QdfRowStates48 states,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in,
    const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    const unsigned int r = blockIdx.y;
    const unsigned long long conv_dim = (2ull * num_k_heads + num_v_heads) * QDF_D;
    const __nv_bfloat16* qkv = qkvz + (unsigned long long)r * qkvz_stride;
    float* g = gates + 2ull * r * num_v_heads;
    qdf_gdn_block<true>(states.h[r], states.conv[r], qkv, conv_w, ba_in + (unsigned long long)r * ba_k,
                  ba_w, a_log, dt_bias, g, g + num_v_heads, qkv + conv_dim, norm_w,
                  out + (unsigned long long)r * num_v_heads * QDF_D, num_k_heads, num_v_heads,
                  ba_k, head_dim, l2_eps, eps);
}

struct QdfDeferRows48 {
    QdfDeferSeq seq[QDF_ROWS_WIDE];
};

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_verify_defer_rows48(
    const __grid_constant__ QdfDeferRows48 rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    namespace cg = cooperative_groups;
    const QdfDeferSeq& sq = rows.seq[blockIdx.y];
    const unsigned int vh = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int kh = vh / (num_v_heads / num_k_heads);
    const unsigned int key_dim = num_k_heads * QDF_D;
    const unsigned long long conv_dim = 2ull * key_dim + num_v_heads * QDF_D;
    const unsigned long long head = (unsigned long long)vh * QDF_D * QDF_D;
    const bool lead = cg::this_cluster().block_rank() == 0;

    float H_reg[QDF_D];
    #pragma unroll
    for (int j = 0; j < QDF_D; j++) {
        H_reg[j] = sq.h[head + j * QDF_D + tid];
    }
    const unsigned int cq = kh * QDF_D + tid;
    const unsigned int ck = key_dim + kh * QDF_D + tid;
    const unsigned int cv = 2u * key_dim + vh * QDF_D + tid;
    float wq[QDF_DCONV], wk[QDF_DCONV], wv[QDF_DCONV];
    qdf_load_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
    qdf_load_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
    qdf_load_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);

    __shared__ float smem_k[QDF_D];
    __shared__ float smem_q[QDF_D];
    const unsigned int n_prev = sq.fuse_n ? *sq.fuse_n : 0u;
    if (n_prev > QDF_VERIFY_KMAX) __trap();
    if (n_prev) {
        for (unsigned int t = 0; t < n_prev; t++) {
            const __nv_bfloat16* sqkv = sq.stage_qkv + (unsigned long long)t * conv_dim;
            const float* sg = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
            const float v_i = qdf_conv_step(wq, wk, wv, sqkv, cq, ck, cv, conv_w, smem_q, smem_k, l2_eps);
            __syncthreads();
            (void)qdf_recur(H_reg, smem_k, smem_q, sg[vh], sg[num_v_heads + vh], v_i, head_dim);
            __syncthreads();
        }
        cg::this_cluster().sync();
        if (lead) {
            qdf_store_window(sq.conv + (unsigned long long)cq * QDF_DCONV, wq);
            qdf_store_window(sq.conv + (unsigned long long)ck * QDF_DCONV, wk);
        }
        qdf_store_window(sq.conv + (unsigned long long)cv * QDF_DCONV, wv);
        #pragma unroll
        for (int j = 0; j < QDF_D; j++) {
            sq.h[head + j * QDF_D + tid] = H_reg[j];
        }
    }
    for (unsigned int t = 0; t < sq.k; t++) {
        const unsigned long long row = sq.row0 + t;
        const __nv_bfloat16* qkv = qkvz + row * qkvz_stride;
        const float* g = gates + row * 2u * num_v_heads;
        __nv_bfloat16* st = sq.stage_qkv + (unsigned long long)t * conv_dim;
        if (lead) {
            st[cq] = qkv[cq];
            st[ck] = qkv[ck];
        }
        st[cv] = qkv[cv];
        if (tid == 0) {
            float* gb = sq.stage_gb + (unsigned long long)t * 2u * num_v_heads;
            gb[vh] = g[vh];
            gb[num_v_heads + vh] = g[num_v_heads + vh];
        }
        const float v_i = qdf_conv_step(wq, wk, wv, qkv, cq, ck, cv, conv_w, smem_q, smem_k, l2_eps);
        __syncthreads();
        const float x = qdf_recur(H_reg, smem_k, smem_q, g[vh], g[num_v_heads + vh], v_i, head_dim);
        qdf_gated_norm(x, qkv + conv_dim + vh * QDF_D, norm_w,
                       out + row * num_v_heads * QDF_D + vh * QDF_D, head_dim, eps);
    }
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_verify_defer_rows48_bf16(
    const __grid_constant__ QdfDeferRows48 rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    qdf_defer_seq_body<true>(rows.seq[blockIdx.y], qkvz, conv_w, gates, norm_w, out,
                             num_k_heads, num_v_heads, head_dim, qkvz_stride, l2_eps, eps);
}
