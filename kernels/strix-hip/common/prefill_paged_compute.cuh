// SPDX-License-Identifier: AGPL-3.0-only

// Per-Q-head paged Flash Attention compute — AMD HIP/WMMA port (gfx1151, RDNA3.5).
//
// Ported from the NVIDIA SM121 mma.sync.m16n8k16 implementation. Transforms:
//   1. mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//        -> __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32  (wave32, n16 tiles)
//   2. cp.async.cg.shared.global / commit_group / wait_group
//        -> synchronous 16-byte smem copies (correctness-first, no pipelining).
//        The BF16 LOAD_KV_TILE macros in the including .cu use synchronous uint4
//        copies; FP8/NVFP4 macros already do manual load+dequant. All commit/wait
//        group PTX is removed here and a __syncthreads() brackets each tile load.
//   3. __shfl_xor_sync register softmax (which assumed the NVIDIA m16n8k16 lane
//        map) -> shared-memory-staged online softmax. After QK^T WMMA the scores
//        land as S[2*e+(lane>>4)][lane&15]; we stage them to smem_S with that
//        VALIDATED C-fragment mapping (see w4a16_wmma_ref.hip line 45), run a
//        plain per-row online softmax (one thread per query row) in smem, write P,
//        and feed P back into the PV WMMA. This decouples the softmax math from
//        the fragment layout — the exact approach proven in inferspark_prefill_wmma.cu.
//
// STATUS: BC=32 validated on Linux and Windows gfx1151 against an FP32 CPU
// reference for both base and `_64` production dispatches (cosine 0.999999).
//
// Covers (via the including .cu wrapper macros): inferspark_prefill_paged,
// _paged_batched, _paged_fp8, _paged_fp8_batched, _paged_nvfp4, _paged_nvfp4_batched.
//
// Fragment layout (gfx1151 wave32, VALIDATED idiom):
//   typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
//   typedef float  v8f   __attribute__((ext_vector_type(8)));
//   v8f d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v16bf a, v16bf b, v8f c);
//   A (MxK row-major): lane l -> a[i] = A[mrow + (l&15)][i]
//   B (KxN):           lane l -> b[k] = B[k][ncol + (l&15)]
//   C/D out:           lane l, elem e(0..7) -> row=2*e+(l>>4), col=l&15
//
// Expects the including file to define:
//   LOAD_KV_TILE(cache, block_table, smem, kv_start, kv_len, kv_head, tid, stride)
//   KERNEL_NAME, K_CACHE_TYPE, V_CACHE_TYPE, KERNEL_EXTRA_PARAMS, KERNEL_PREAMBLE
// Optional (Inkling 2, as kernels/gb10/common/prefill_paged_compute.cuh): INKLING2_PREFILL_BIAS
// adds rel_bias[row][head][query - key] (params rel_bias, rel_extent) to the 32-row body's
// scores; INKLING2_PREFILL_BIAS_INLINE computes that bias in place from ink_rel [rows, heads, 16]
// and ink_rel_proj_t [rel_extent, 16] F32; INKLING2_ROW_SINKS reads its sinks per query row.
//   (optionally PREFILL_BATCHED)

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ATLAS_STRIX_ATTN_BF16_REGKV (set only by the BF16 paged entry, strix-hip/common/
// inferspark_prefill_paged.cu): the _64 kernel moves its K/V tiles through registers
// (V's global load in flight during Q.K^T + softmax, the next K's during P.V) and
// stores V to LDS as f16 once, instead of converting bf16 -> f32 -> f16 per element
// inside every P.V fragment (256 u16 loads + ~540 VALU per tile per wave before).
// Same values, same order: output is bit-identical. strix s117/s118 (27B geometry,
// 2048-row chunk, interleaved x3): kv 2k -20%, 8k -12..-28%, 20k -8..-15%.
// The register loader is BF16-only, so FP8/NVFP4/batched entries never set it.
#if defined(ATLAS_STRIX_ATTN_BF16_REGKV) && !defined(PREFILL_BATCHED)
#define ATLAS_ATTN_KV_PREFETCH
#ifndef ATLAS_DISABLE_FP16_PV
#define ATLAS_ATTN_V_F16
#endif
#endif

// Async global→shared 16-byte copy helpers. AMD/gfx1151 has no cp.async
// (hipcc rejects the PTX "l" constraint), so these degrade to synchronous
// uint4 copies; commit/wait become no-ops. The NVIDIA/SCALE copy of this
// header defines the same names as real cp.async. Per-tree behavior comes
// purely from which header is included — no #if at the call sites.
__device__ __forceinline__ void atlas_cp16(void* smem_dst, const void* gmem_src) {
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
}
__device__ __forceinline__ void atlas_cp16_pred(void* smem_dst, const void* gmem_src, bool pred) {
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else      *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0,0,0,0);
}
__device__ __forceinline__ void atlas_cp_commit() {}
__device__ __forceinline__ void atlas_cp_wait()   {}

typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef __fp16 v16h  __attribute__((ext_vector_type(16)));
typedef float  v8f   __attribute__((ext_vector_type(8)));
#if defined(__SCALE__)
typedef short atlas_v16i16 __attribute__((ext_vector_type(16)));
typedef _Float16 atlas_v16f16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ v8f atlas_wmma_bf16_w32(v16bf a, v16bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        __builtin_bit_cast(atlas_v16i16, a), __builtin_bit_cast(atlas_v16i16, b), c);
}
__device__ __forceinline__ v8f atlas_wmma_f16_w32(v16h a, v16h b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        __builtin_bit_cast(atlas_v16f16, a), __builtin_bit_cast(atlas_v16f16, b), c);
}
#else
#define atlas_wmma_bf16_w32(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((a), (b), (c))
#define atlas_wmma_f16_w32(a, b, c)  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))
#endif

// Softmax exponential. Forward-port of NVIDIA PR #90 (Phase 2b precision
// fix, 2026-05-24): the prior degree-3 Taylor polynomial advertised
// "max err ~1e-4" but numerical verification showed **max relative error
// ~0.5%** near tf~1.0, compounding to ~5% cosine drift vs the PyTorch
// reference softmax over long attention rows (full-attention layers only;
// GDN linear-attention layers don't use softmax). Default path is now the
// hardware exp (matches the reference); the FA4-style polynomial is opt-in
// via ATLAS_FAST_SOFTMAX_EXP. (HIP/gfx1151: __expf is the transcendental
// SFU exp, the same accuracy class as the NVIDIA SFU __expf this replaces.)
__device__ __forceinline__ float sw_exp(float x) {
#ifdef ATLAS_FAST_SOFTMAX_EXP
    // FA4-style: degree-3 polynomial for 2^tf, max err ~0.5% at tf~1.
    float t = x * 1.4426950408889634f; // x * log2(e)
    float ti = floorf(t);
    float tf = t - ti;
    float p = 1.0f + tf * (0.6931471805599453f +
              tf * (0.2402265069591007f +
              tf * 0.05550410866482158f));
    return ldexpf(p, (int)ti);
#else
    // SSOT for prefill-attention softmax exp. Matches PyTorch reference.
    return __expf(x);
#endif
}

#define BR 32
// BC=32 matches the native-HIP contiguous attention kernel's validated WMMA
// tile geometry. The prior unvalidated BC=16 occupancy variant wrote only query
// row 0 and zeroed every later row in paged prefill.
#define BC 32
#ifndef HDIM
#define HDIM 256
#endif
// occ2: PAD_KV 8→2 → HDIM_PAD 258, row stride 129 dwords (129%32=1) → fragment rows
// hit distinct LDS banks (bank-conflict 24%→6.6%), and trims LDS. Bit-faithful (stride only).
#define PAD_KV 2
#define HDIM_PAD (HDIM + PAD_KV)
#define PAD_P 8

// WMMA tiling (16x16x16).
#define K16 16
#define WMMA_K_STEPS (HDIM / K16)      // contraction steps for QK^T (head_dim)
#define QK_N_TILES   (BC / K16)        // key columns split into 16-wide N-tiles (2)
#define PV_K_STEPS   (BC / K16)        // PV contraction over key dimension (2)
#define PV_N_TILES   ((HDIM / K16) / 2) // d-cols per warp half (8 at HDIM=256)
#define TILE_CHUNKS (BR * (HDIM / 8))
// NOTE: KV tiles hold BC rows (not BR). The shared LOAD_KV_TILE macro (gb10 .cu)
// bounds its loop by BC*(HDIM/8) — at BC<BR (strix occ2) that avoids the OOB write
// past smem_K[BC-1]; on gb10 BC=BR so it equals TILE_CHUNKS (no-op).

// ==========================================================================
// BR=32 variant: 4 warps (128 threads, wave32).
// ==========================================================================
extern "C" __global__ void KERNEL_NAME(
    const __nv_bfloat16* __restrict__ Q,
    K_CACHE_TYPE K_cache,
    V_CACHE_TYPE V_cache,
    __nv_bfloat16* __restrict__ O,
#ifdef PREFILL_BATCHED
    const int* const* __restrict__ block_table_ptrs,
    const unsigned int batch_size,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ kv_lens,
#ifdef PREFILL_STATE_END
    // Prefix-bidirectional score streams (Atlas `/v1/score`, "prefix_bidir"; gb10 port, #331):
    // `state_end[b]` >= 0 is stream b's state-block end in KV slot space; a query at slot
    // p < state_end reads keys k < state_end, any other query reads every key k < kv_len.
    // -1 (or a NULL array) keeps the stream causal, byte-identical to the build without it.
    const int* __restrict__ state_end,
#endif
#ifdef PREFILL_BATCHED_INDIRECT_ARGS
    const unsigned int* __restrict__ batch_indirect_args,
#endif
#else
    const int* __restrict__ block_table,
#endif
    const unsigned int q_len,
    unsigned int kv_len,
    unsigned int q_offset,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int cache_block_size,
    const unsigned int sliding_window,
    const unsigned int causal_mask_enabled
    KERNEL_EXTRA_PARAMS
) {
    const unsigned int q_head = blockIdx.x;
    const unsigned int q_block = blockIdx.y;
#ifdef PREFILL_BATCHED
    const unsigned int b = blockIdx.z;
    if (b >= batch_size) return;
    const int* const __restrict__ block_table = block_table_ptrs[b];
    // Per-stream geometry (mirrors gb10). VARLEN reads it from the staged
    // arrays; UNIFORM keeps the legacy scalars so that path stays identical.
    unsigned int q_base_b = 0;
    unsigned int q_len_eff = q_len;
    if (cu_seqlens != nullptr) {
        q_base_b = (unsigned int)cu_seqlens[b];
        q_len_eff = (unsigned int)(cu_seqlens[b + 1] - cu_seqlens[b]);
    } else {
        q_base_b = b * q_len;
    }
    if (kv_lens != nullptr) {
        kv_len = (unsigned int)kv_lens[b];
        if (cu_seqlens != nullptr && kv_len >= q_len_eff) {
            q_offset = kv_len - q_len_eff;
        }
    }
#ifdef PREFILL_BATCHED_INDIRECT_ARGS
    kv_len = batch_indirect_args[b * 3];
    q_offset = batch_indirect_args[b * 3 + 1];
#endif
#else
    const unsigned int q_len_eff = q_len;
#endif
#if defined(PREFILL_BATCHED) && defined(PREFILL_STATE_END)
    const int s_end = (state_end != nullptr) ? state_end[b] : -1;
#else
    const int s_end = -1;
#endif
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid / 32;
    const unsigned int lane_id = tid % 32;
    const unsigned int lane_lo = lane_id & 15;
    const unsigned int lane_hi = lane_id >> 4;

    if (q_head >= num_q_heads) return;
    const unsigned int q_start = q_block * BR;
    if (q_start >= q_len_eff) return;
    const unsigned int q_tile_end = min(q_start + BR, q_len_eff);
    const unsigned int q_tile_len = q_tile_end - q_start;
    const unsigned int q_seq_stride = num_q_heads * head_dim;
    const unsigned int kv_head = q_head / (num_q_heads / num_kv_heads);
#ifdef PREFILL_BATCHED
    const unsigned long long q_batch_off = (unsigned long long)q_base_b * q_seq_stride;
#endif

    __shared__ __nv_bfloat16 smem_Q[BR][HDIM_PAD];
    // occ2 K/V buffer-share: ONE [BC][HDIM_PAD] buffer holds K (for QK^T), then is
    // reloaded with V (for P×V) after QK has consumed K. Eliminates smem_V → −8.25 KB
    // LDS, the change that drops us under 32 KB → 2 workgroups/CU. WAR hazard on the
    // reuse is covered by the post-QK __syncthreads() (barrier B2).
    __shared__ __nv_bfloat16 smem_K[BC][HDIM_PAD];
    // PR #90 Phase 2c: P stored as FP16 (10-bit mantissa) vs BF16 (7-bit) →
    // 8× finer softmax-probability precision in the P×V WMMA, the largest
    // remaining attention-output drift source vs the FP32 PyTorch reference.
    // V (in the shared smem_K buffer) stays BF16 (the LOAD_KV_TILE macros write
    // BF16); V is converted to FP16 per-MMA. Bisect: ATLAS_DISABLE_FP16_PV reverts to
    // the pre-#90 BF16 P×V (smem_P=BF16, __float2bfloat16 store, bf16 WMMA).
#ifdef ATLAS_DISABLE_FP16_PV
    __shared__ __nv_bfloat16 smem_P[BR][BC];
#else
    __shared__ __half smem_P[BR][BC];
#endif
    __shared__ float smem_S[BR][BC];
    __shared__ float smem_ml[BR][2];
    __shared__ float smem_resc[BR];

    KERNEL_PREAMBLE

    // q_rope_pos: absolute RoPE position of the query block (indirect/
    // DFlash declares it in KERNEL_PREAMBLE from a device u32; all other
    // variants get q_offset). Retained in the arg triple for layout parity —
    // the masks below deliberately use q_offset (KV SLOT space), because
    // DFlash compacts the ctx window so slot != absolute position.
#ifdef PREFILL_BATCHED_INDIRECT_ARGS
    unsigned int q_rope_pos = batch_indirect_args[b * 3 + 2];
#elif !defined(Q_ROPE_POS_OVERRIDE)
    unsigned int q_rope_pos = q_offset;
#endif
    (void)q_rope_pos;

    // PV warp role mapping (4 warps): (warp_id&1) selects query M-tile;
    // (warp_id>>1) selects d N-tile half (cols 0-127 vs 128-255 at HDIM=256).
    const unsigned int pv_warp_m  = (warp_id & 1) * 16;
    const unsigned int pv_n_start = (warp_id >> 1) * PV_N_TILES;

    v8f acc_o[PV_N_TILES];
    #pragma unroll
    for (int i = 0; i < PV_N_TILES; i++) acc_o[i] = v8f{0,0,0,0,0,0,0,0};

    unsigned int num_kv_blocks = (kv_len + BC - 1) / BC;
    if (s_end < 0) {
        unsigned int mx = (q_offset + q_tile_end - 1) / BC;
        num_kv_blocks = min(num_kv_blocks, mx + 1);
    } else if (q_offset + q_tile_end <= (unsigned int)s_end) {
        // Every row of this tile is a state row: keys past the state are masked.
        num_kv_blocks = min(num_kv_blocks, ((unsigned int)s_end + BC - 1) / BC);
    }
    // Sliding-window lower bound (gb10 port): every KV block strictly below
    // the first in-window key is fully masked — start there instead of
    // scoring and discarding. The mask coordinate is the KV SLOT space
    // (q_offset), NOT q_rope_pos: DFlash compacts its ctx window so slot i
    // may hold an absolute position far greater than i — comparing slot
    // indices against the absolute RoPE position masks everything. Never
    // skip past the end: the epilogue must still write O (all-masked rows
    // store zeros).
    unsigned int kv_block_lo = 0;
    if (causal_mask_enabled && sliding_window > 0) {
        unsigned int q_abs_lo = q_offset + q_start;
        if (q_abs_lo + 1 > sliding_window) {
            kv_block_lo = (q_abs_lo + 1 - sliding_window) / BC;
        }
    }
    if (kv_block_lo >= num_kv_blocks && num_kv_blocks > 0) {
        kv_block_lo = num_kv_blocks - 1;
    }

    for (unsigned int r = tid; r < BR; r += blockDim.x) {
        smem_ml[r][0] = -1e30f;
        smem_ml[r][1] = 0.0f;
    }
#ifdef INKLING2_PREFILL_BIAS_INLINE
    // Inkling 2 (AMD): this row thread's relative-bias coefficients rel[row][q_head][0..16).
    float ink_relv[16];
    if (tid < BR) {
        const unsigned int rr = min(q_start + tid, q_len_eff - 1);
        const __nv_bfloat16* rp = ink_rel + ((unsigned long long)rr * num_q_heads + q_head) * 16;
        #pragma unroll
        for (int j = 0; j < 16; j++) ink_relv[j] = __bfloat162float(rp[j]);
    }
#endif

    // ---- Q tile load (synchronous, BF16 contiguous) ----
    {
        const unsigned int cpr = HDIM / 8;
        for (unsigned int idx = tid; idx < TILE_CHUNKS; idx += blockDim.x) {
            unsigned int row = idx / cpr, col = (idx % cpr) * 8;
            if (q_start + row < q_len_eff) {
#ifdef PREFILL_BATCHED
                const void* gm = (const void*)&Q[q_batch_off + (q_start+row)*q_seq_stride + q_head*head_dim + col];
#else
                const void* gm = (const void*)&Q[(q_start+row)*q_seq_stride + q_head*head_dim + col];
#endif
                *((uint4*)&smem_Q[row][col]) = *((const uint4*)gm);
            } else {
                *((uint4*)&smem_Q[row][col]) = make_uint4(0,0,0,0);
            }
        }
    }
    __syncthreads();

    for (unsigned int kv_block = kv_block_lo; kv_block < num_kv_blocks; kv_block++) {
        unsigned int kv_start = kv_block * BC;
        unsigned int kv_end = min(kv_start + BC, kv_len);
        unsigned int kv_tile_len = kv_end - kv_start;

        // ---- K tile load only (V reloaded into smem_K after QK, buffer-share) ----
        LOAD_KV_TILE(K_cache, block_table, smem_K, kv_start, kv_len, kv_head, tid, blockDim.x);
        __syncthreads();

        // ---- QK^T: S = Q @ K^T (warps 0-1, each owns 16 query rows) ----
        if (warp_id < 2) {
            const unsigned int qk_m = warp_id * 16;

            v8f acc_s[QK_N_TILES];
            #pragma unroll
            for (int n = 0; n < QK_N_TILES; n++) acc_s[n] = v8f{0,0,0,0,0,0,0,0};

            #pragma unroll
            for (unsigned int ks = 0; ks < WMMA_K_STEPS; ks++) {
                unsigned int k_off = ks * K16;
                v16bf a;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    a[i] = (__bf16)(float)smem_Q[qk_m + lane_lo][k_off + i];

                #pragma unroll
                for (int nt = 0; nt < QK_N_TILES; nt++) {
                    unsigned int key_row = nt * 16 + lane_lo;
                    v16bf bb;
                    #pragma unroll
                    for (int k = 0; k < 16; k++)
                        bb[k] = (__bf16)(float)smem_K[key_row][k_off + k];
                    acc_s[nt] = atlas_wmma_bf16_w32(a, bb, acc_s[nt]);
                }
            }

            // Stage scores to smem_S via validated C-frag mapping.
            #pragma unroll
            for (int nt = 0; nt < QK_N_TILES; nt++) {
                unsigned int col = nt * 16 + lane_lo;
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    unsigned int row = qk_m + 2 * e + lane_hi;
                    smem_S[row][col] = acc_s[nt][e];
                }
            }
        }
        __syncthreads();

        // ---- Online softmax in smem — one thread per query row ----
        if (tid < BR) {
            unsigned int r = tid;
            // Query position in KV SLOT space (kpos = slot index). The ctx
            // window is dense-compacted (slot != absolute position after a
            // slide), so the causal/SWA mask must use q_offset, not the
            // absolute RoPE position q_rope_pos.
            unsigned int qr = q_offset + q_start + r;
            bool row_valid = (r < q_tile_len);

            float rmax = -1e30f;
            #pragma unroll
            for (unsigned int c = 0; c < BC; c++) {
                float s = smem_S[r][c] * inv_sqrt_d;
                unsigned int kpos = kv_start + c;
                bool masked = (c >= kv_tile_len) || !row_valid;
#ifdef INKLING2_PREFILL_BIAS
                // Inkling 2 (kernels/gb10/inkling-2-mini): additive relative bias
                // rel_bias[row][q_head][dist] for 0 <= dist = query - key < rel_extent,
                // after the scale as on gb10 (masked keys are overwritten below).
                if (row_valid && qr >= kpos && qr - kpos < rel_extent)
                    s += __bfloat162float(rel_bias[((unsigned long long)(q_start + r) * num_q_heads + q_head) * rel_extent + (qr - kpos)]);
#endif
#ifdef INKLING2_PREFILL_BIAS_INLINE
                // the same bias computed here: BF16(sum_j rel[j] * rel_proj[j][dist]), fp32 in j order
                if (row_valid && qr >= kpos && qr - kpos < rel_extent) {
                    const float* pt = ink_rel_proj_t + (unsigned long long)(qr - kpos) * 16;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; j++) acc += ink_relv[j] * pt[j];
                    s += __bfloat162float(__float2bfloat16(acc));
                }
#endif
                if (s_end >= 0) {
                    // Prefix-bidirectional: state rows see the state, question rows see all.
                    const unsigned int lim = (qr < (unsigned int)s_end) ? (unsigned int)s_end : kv_len;
                    if (kpos >= lim) masked = true;
                } else if (causal_mask_enabled && kpos > qr) masked = true;
                if (sliding_window > 0 && kpos <= qr &&
                    (qr - kpos) >= sliding_window) masked = true;
                if (masked) s = -1e30f;
                smem_S[r][c] = s;
                rmax = fmaxf(rmax, s);
            }

            float m_old = smem_ml[r][0];
            float l_old = smem_ml[r][1];
            float m_new = fmaxf(m_old, rmax);
            float resc = sw_exp(m_old - m_new);

            float sum = 0.0f;
            #pragma unroll
            for (unsigned int c = 0; c < BC; c++) {
                float p = sw_exp(smem_S[r][c] - m_new);
#ifdef ATLAS_DISABLE_FP16_PV
                smem_P[r][c] = __float2bfloat16(p);
#else
                smem_P[r][c] = __float2half(p);
#endif
                sum += p;
            }

            smem_ml[r][0] = m_new;
            smem_ml[r][1] = l_old * resc + sum;
            smem_resc[r] = resc;
        }

        // ---- V reload into smem_K (buffer-share): K was fully consumed by QK^T;
        //      the post-QK barrier above guarantees those reads finished before this
        //      write. Overlaps with the softmax above (disjoint smem). ----
        LOAD_KV_TILE(V_cache, block_table, smem_K, kv_start, kv_len, kv_head, tid, blockDim.x);
        __syncthreads();

        // ---- Rescale acc_o by per-row exp(m_old - m_new) ----
        {
            float resc_e[8];
            #pragma unroll
            for (int e = 0; e < 8; e++)
                resc_e[e] = smem_resc[pv_warp_m + 2 * e + lane_hi];
            #pragma unroll
            for (int nt = 0; nt < PV_N_TILES; nt++)
                #pragma unroll
                for (int e = 0; e < 8; e++)
                    acc_o[nt][e] *= resc_e[e];
        }

        // ---- PV: O += P @ V (all 4 warps) ----
        // PR #90 Phase 2c: FP16 P×V WMMA (vs prior BF16) — 8× finer P
        // precision, same 16x16x16 wave32 tile/throughput. P is already FP16
        // in smem_P; V is converted BF16→FP16 in registers per-MMA. Q×K above
        // stays BF16 (Q/K come from the BF16 cache — no precision to recover).
        // Bisect: ATLAS_DISABLE_FP16_PV restores the pre-#90 BF16 P×V WMMA.
        {
            #pragma unroll
            for (unsigned int ks = 0; ks < PV_K_STEPS; ks++) {
                unsigned int k_off = ks * K16;
#ifdef ATLAS_DISABLE_FP16_PV
                v16bf a;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    a[i] = (__bf16)(float)smem_P[pv_warp_m + lane_lo][k_off + i];

                #pragma unroll
                for (int nt = 0; nt < PV_N_TILES; nt++) {
                    unsigned int d_col = (pv_n_start + nt) * 16 + lane_lo;
                    v16bf bb;
                    #pragma unroll
                    for (int k = 0; k < 16; k++)
                        bb[k] = (__bf16)smem_K[k_off + k][d_col]; // buffer-share: smem_K holds V here
                    acc_o[nt] = atlas_wmma_bf16_w32(a, bb, acc_o[nt]);
                }
#else
                v16h a;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    a[i] = (__fp16)__half2float(smem_P[pv_warp_m + lane_lo][k_off + i]);

                #pragma unroll
                for (int nt = 0; nt < PV_N_TILES; nt++) {
                    unsigned int d_col = (pv_n_start + nt) * 16 + lane_lo;
                    v16h bb;
                    #pragma unroll
                    for (int k = 0; k < 16; k++)
                        bb[k] = (__fp16)(float)smem_K[k_off + k][d_col]; // buffer-share: smem_K holds V here
                    acc_o[nt] = atlas_wmma_f16_w32(a, bb, acc_o[nt]);
                }
#endif
            }
        }
        __syncthreads();
    }

#ifdef ATLAS_ATTN_SINKS
    // Attention sinks (gb10 port): the sink logit joins the softmax
    // denominator and O is rescaled by exp(m - mn). All softmax state lives
    // in smem_ml on this port, so one thread per query row applies the sink
    // merge; every warp then rescales its acc_o rows via smem_resc using the
    // same C-fragment map the PV loop uses (row = pv_warp_m + 2*e + lane_hi).
    if (sinks != nullptr) {
        if (tid < BR) {
#ifdef INKLING2_ROW_SINKS
            // Inkling 2: one sink logit per (query row, head), sinks [q_len, num_q_heads]
            float sg = __bfloat162float(sinks[(unsigned long long)min(q_start + tid, q_len_eff - 1) * num_q_heads + q_head]);
#else
            float sg = __bfloat162float(sinks[q_head]);
#endif
            float m = smem_ml[tid][0], l = smem_ml[tid][1];
            float mn = fmaxf(m, sg);
            float eo = sw_exp(m - mn);
            smem_ml[tid][1] = l * eo + sw_exp(sg - mn);
            smem_resc[tid] = eo;
        }
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < PV_N_TILES; nt++)
            #pragma unroll
            for (int e = 0; e < 8; e++)
                acc_o[nt][e] *= smem_resc[pv_warp_m + 2 * e + lane_hi];
    }
#endif

    // ---- Final normalization and store ----
    {
#ifdef PREFILL_BATCHED
        __nv_bfloat16* ob = O + q_batch_off + q_head * head_dim;
#else
        __nv_bfloat16* ob = O + q_head * head_dim;
#endif
        #pragma unroll
        for (int nt = 0; nt < PV_N_TILES; nt++) {
            unsigned int col = (pv_n_start + nt) * 16 + lane_lo;
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                unsigned int row = pv_warp_m + 2 * e + lane_hi;
                unsigned int gr = q_start + row;
                if (gr < q_len_eff && row < q_tile_len && col < head_dim) {
                    float l = smem_ml[row][1];
                    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    ob[gr * q_seq_stride + col] = __float2bfloat16(acc_o[nt][e] * inv_l);
                }
            }
        }
    }
}

// ==========================================================================
// BR=64 entry (KERNEL_NAME##_64): 64 query rows per CTA on all 8 warps.
// Warps 0..3 compute Q.K^T for rows 0..63 (16 each), one thread per row runs the
// smem online softmax, and the 8 warps split P.V as 4 row groups x 2 head_dim
// halves. LDS is 62.6 KB at HDIM=256 (Q 33 KB, the shared K/V buffer 16.5 KB,
// S 8 KB, P 4 KB), inside gfx1151's 64 KB cap because K and V share one buffer.
//
// This used to be clamped to BR64=32 with 4 of the 256 launched threads working.
// Each row's arithmetic is unchanged: the same BC=32 key tiles in the same order,
// the same 16-row WMMA blocks, and the same per-row softmax. Only the rows per K/V
// tile load double. So the output is bit-identical, and the explicit masked p = 0
// below covers the one tile shape BR=64 adds. strix kernel bench at 27B geometry
// (24 q / 4 kv heads, hd 256, 2048-row chunk, s72): kv_len 2k 1.35x, 8k 1.61x,
// 16k 1.59-1.68x, 100.0000% bit-equal.
//
// The host grids must use BR=64 on atlas_hip (prefill_attn_main_b.rs: the
// paged / fp8 / nvfp4 _64 launchers). The batched _64 launchers
// (prefill_attn_batched.rs) always used 64, and on the clamped kernel they left
// query rows 32..63 of every 64-row band unwritten. The SCALE `strix` tree keeps
// its own header and its BR64 32. NVIDIA keeps BR64=64 verbatim.
#define BR64 64
#define TILE_CHUNKS_Q64 (BR64 * (HDIM / 8))

#define _PAGED_CONCAT(a, b) a##b
#define PAGED_CONCAT(a, b) _PAGED_CONCAT(a, b)

#ifdef ATLAS_ATTN_KV_PREFETCH
// BF16 paged KV tile <-> registers, 256 threads, TILE_CHUNKS/256 uint4 each (same chunk map as LOAD_KV_TILE).
#define KV_PF_N (TILE_CHUNKS / 256)
#define KV_PF_LOAD(cache, regs, kv_s) do { \
    const unsigned int _cpr = HDIM / 8; \
    const unsigned long long _ps = (unsigned long long)cache_block_size * num_kv_heads * head_dim; \
    const unsigned long long _rs = (unsigned long long)num_kv_heads * head_dim; \
    _Pragma("unroll") for (unsigned int _u = 0; _u < KV_PF_N; _u++) { \
        unsigned int _i = tid + _u * 256, _row = _i / _cpr, _col = (_i % _cpr) * 8, _pos = (kv_s) + _row; \
        if (_pos < kv_len) { \
            unsigned int _pb = (unsigned int)block_table[_pos / cache_block_size]; \
            regs[_u] = *(const uint4*)((cache) + _pb * _ps + (_pos % cache_block_size) * _rs + kv_head * head_dim + _col); \
        } else regs[_u] = make_uint4(0, 0, 0, 0); \
    } } while (0)
#define KV_PF_STORE(smem, regs) do { \
    const unsigned int _cpr = HDIM / 8; \
    _Pragma("unroll") for (unsigned int _u = 0; _u < KV_PF_N; _u++) { \
        unsigned int _i = tid + _u * 256; *((uint4*)&(smem)[_i / _cpr][(_i % _cpr) * 8]) = regs[_u]; \
    } } while (0)
#endif

#ifdef ATLAS_ATTN_V_F16
// Same value as the PV loop's (__fp16)(float)bf16, computed once per element at store.
__device__ __forceinline__ unsigned int atlas_bf2_to_h2(unsigned int w) {
    __fp16 lo = (__fp16)__uint_as_float(w << 16), hi = (__fp16)__uint_as_float(w & 0xFFFF0000u);
    return (unsigned int)__builtin_bit_cast(unsigned short, lo) | ((unsigned int)__builtin_bit_cast(unsigned short, hi) << 16);
}
#define KV_PF_STORE_VH(smem, regs) do { \
    const unsigned int _cpr = HDIM / 8; \
    _Pragma("unroll") for (unsigned int _u = 0; _u < KV_PF_N; _u++) { \
        unsigned int _i = tid + _u * 256; uint4 _r = regs[_u]; \
        _r.x = atlas_bf2_to_h2(_r.x); _r.y = atlas_bf2_to_h2(_r.y); _r.z = atlas_bf2_to_h2(_r.z); _r.w = atlas_bf2_to_h2(_r.w); \
        *((uint4*)&(smem)[_i / _cpr][(_i % _cpr) * 8]) = _r; \
    } } while (0)
#endif


extern "C" __global__ void PAGED_CONCAT(KERNEL_NAME, _64)(
    const __nv_bfloat16* __restrict__ Q,
    K_CACHE_TYPE K_cache,
    V_CACHE_TYPE V_cache,
    __nv_bfloat16* __restrict__ O,
#ifdef PREFILL_BATCHED
    const int* const* __restrict__ block_table_ptrs,
    const unsigned int batch_size,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ kv_lens,
#ifdef PREFILL_STATE_END
    // Prefix-bidirectional score streams (Atlas `/v1/score`, "prefix_bidir"; gb10 port, #331):
    // `state_end[b]` >= 0 is stream b's state-block end in KV slot space; a query at slot
    // p < state_end reads keys k < state_end, any other query reads every key k < kv_len.
    // -1 (or a NULL array) keeps the stream causal, byte-identical to the build without it.
    const int* __restrict__ state_end,
#endif
#ifdef PREFILL_BATCHED_INDIRECT_ARGS
    const unsigned int* __restrict__ batch_indirect_args,
#endif
#else
    const int* __restrict__ block_table,
#endif
    const unsigned int q_len,
    unsigned int kv_len,
    unsigned int q_offset,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int head_dim,
    const unsigned int cache_block_size,
    const unsigned int sliding_window,
    const unsigned int causal_mask_enabled
    KERNEL_EXTRA_PARAMS
) {
    const unsigned int q_head = blockIdx.x;
    const unsigned int q_block = blockIdx.y;
#ifdef PREFILL_BATCHED
    const unsigned int b = blockIdx.z;
    if (b >= batch_size) return;
    const int* const __restrict__ block_table = block_table_ptrs[b];
    unsigned int q_base_b = 0;
    unsigned int q_len_eff = q_len;
    if (cu_seqlens != nullptr) {
        q_base_b = (unsigned int)cu_seqlens[b];
        q_len_eff = (unsigned int)(cu_seqlens[b + 1] - cu_seqlens[b]);
    } else {
        q_base_b = b * q_len;
    }
    if (kv_lens != nullptr) {
        kv_len = (unsigned int)kv_lens[b];
        if (cu_seqlens != nullptr && kv_len >= q_len_eff) {
            q_offset = kv_len - q_len_eff;
        }
    }
#ifdef PREFILL_BATCHED_INDIRECT_ARGS
    kv_len = batch_indirect_args[b * 3];
    q_offset = batch_indirect_args[b * 3 + 1];
#endif
#else
    const unsigned int q_len_eff = q_len;
#endif
#if defined(PREFILL_BATCHED) && defined(PREFILL_STATE_END)
    const int s_end = (state_end != nullptr) ? state_end[b] : -1;
#else
    const int s_end = -1;
#endif
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid / 32;
    const unsigned int lane_id = tid % 32;
    const unsigned int lane_lo = lane_id & 15;
    const unsigned int lane_hi = lane_id >> 4;


    if (q_head >= num_q_heads) return;
    const unsigned int q_start = q_block * BR64;
    if (q_start >= q_len_eff) return;
    const unsigned int q_tile_end = min(q_start + BR64, q_len_eff);
    const unsigned int q_tile_len = q_tile_end - q_start;
    const unsigned int q_seq_stride = num_q_heads * head_dim;
    const unsigned int kv_head = q_head / (num_q_heads / num_kv_heads);
#ifdef PREFILL_BATCHED
    const unsigned long long q_batch_off = (unsigned long long)q_base_b * q_seq_stride;
#endif

    __shared__ __nv_bfloat16 smem_Q[BR64][HDIM_PAD];
    // occ2 K/V buffer-share (see BR=32 path): one [BC][HDIM_PAD] buffer, K then V.
    __shared__ __nv_bfloat16 smem_K[BC][HDIM_PAD];
    // PR #90 Phase 2c: smem_P64 FP16 — same rationale as the BR=32 path.
#ifdef ATLAS_DISABLE_FP16_PV
    __shared__ __nv_bfloat16 smem_P[BR64][BC];
#else
    __shared__ __half smem_P[BR64][BC];
#endif
    __shared__ float smem_S[BR64][BC];
    __shared__ float smem_ml[BR64][2];
    __shared__ float smem_resc[BR64];
    __shared__ float smem_mnew[BR64];

    KERNEL_PREAMBLE

    // q_rope_pos — see the BR=32 kernel for the contract (arg-layout parity;
    // the mask uses q_offset slot space).
#ifdef PREFILL_BATCHED_INDIRECT_ARGS
    unsigned int q_rope_pos = batch_indirect_args[b * 3 + 2];
#elif !defined(Q_ROPE_POS_OVERRIDE)
    unsigned int q_rope_pos = q_offset;
#endif
    (void)q_rope_pos;

    const unsigned int pv_warp_m  = (warp_id & 3) * 16;
    const unsigned int pv_n_start = (warp_id >> 2) * PV_N_TILES;

    v8f acc_o[PV_N_TILES];
    #pragma unroll
    for (int i = 0; i < PV_N_TILES; i++) acc_o[i] = v8f{0,0,0,0,0,0,0,0};

    unsigned int num_kv_blocks = (kv_len + BC - 1) / BC;
    if (s_end < 0) {
        unsigned int mx = (q_offset + q_tile_end - 1) / BC;
        num_kv_blocks = min(num_kv_blocks, mx + 1);
    } else if (q_offset + q_tile_end <= (unsigned int)s_end) {
        // Every row of this tile is a state row: keys past the state are masked.
        num_kv_blocks = min(num_kv_blocks, ((unsigned int)s_end + BC - 1) / BC);
    }
    unsigned int kv_block_lo = 0;
    if (causal_mask_enabled && sliding_window > 0) {
        unsigned int q_abs_lo = q_offset + q_start;
        if (q_abs_lo + 1 > sliding_window) {
            kv_block_lo = (q_abs_lo + 1 - sliding_window) / BC;
        }
    }
    if (kv_block_lo >= num_kv_blocks && num_kv_blocks > 0) {
        kv_block_lo = num_kv_blocks - 1;
    }

    for (unsigned int r = tid; r < BR64; r += 256) {
        smem_ml[r][0] = -1e30f;
        smem_ml[r][1] = 0.0f;
    }

    {
        const unsigned int cpr = HDIM / 8;
        for (unsigned int idx = tid; idx < TILE_CHUNKS_Q64; idx += 256) {
            unsigned int row = idx / cpr, col = (idx % cpr) * 8;
            if (q_start + row < q_len_eff) {
#ifdef PREFILL_BATCHED
                const void* gm = (const void*)&Q[q_batch_off + (q_start+row)*q_seq_stride + q_head*head_dim + col];
#else
                const void* gm = (const void*)&Q[(q_start+row)*q_seq_stride + q_head*head_dim + col];
#endif
                *((uint4*)&smem_Q[row][col]) = *((const uint4*)gm);
            } else {
                *((uint4*)&smem_Q[row][col]) = make_uint4(0,0,0,0);
            }
        }
    }
    __syncthreads();

#ifdef ATLAS_ATTN_KV_PREFETCH
    uint4 pfk[KV_PF_N], pfv[KV_PF_N];
    if (kv_block_lo < num_kv_blocks) KV_PF_LOAD(K_cache, pfk, kv_block_lo * BC);
#endif
    for (unsigned int kv_block = kv_block_lo; kv_block < num_kv_blocks; kv_block++) {
        unsigned int kv_start = kv_block * BC;
        unsigned int kv_end = min(kv_start + BC, kv_len);
        unsigned int kv_tile_len = kv_end - kv_start;

        // K tile load only (V reloaded into smem_K after QK, buffer-share).
#ifdef ATLAS_ATTN_KV_PREFETCH
        KV_PF_STORE(smem_K, pfk);
        KV_PF_LOAD(V_cache, pfv, kv_start);   // V in flight during Q.K^T + softmax
#else
        LOAD_KV_TILE(K_cache, block_table, smem_K, kv_start, kv_len, kv_head, tid, 256);
#endif
        __syncthreads();

        if (warp_id < 4) {
            const unsigned int qk_m = warp_id * 16;
            v8f acc_s[QK_N_TILES];
            #pragma unroll
            for (int n = 0; n < QK_N_TILES; n++) acc_s[n] = v8f{0,0,0,0,0,0,0,0};

            #pragma unroll
            for (unsigned int ks = 0; ks < WMMA_K_STEPS; ks++) {
                unsigned int k_off = ks * K16;
                v16bf a;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    a[i] = (__bf16)(float)smem_Q[qk_m + lane_lo][k_off + i];
                #pragma unroll
                for (int nt = 0; nt < QK_N_TILES; nt++) {
                    unsigned int key_row = nt * 16 + lane_lo;
                    v16bf bb;
                    #pragma unroll
                    for (int k = 0; k < 16; k++)
                        bb[k] = (__bf16)(float)smem_K[key_row][k_off + k];
                    acc_s[nt] = atlas_wmma_bf16_w32(a, bb, acc_s[nt]);
                }
            }

            #pragma unroll
            for (int nt = 0; nt < QK_N_TILES; nt++) {
                unsigned int col = nt * 16 + lane_lo;
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    unsigned int row = qk_m + 2 * e + lane_hi;
                    smem_S[row][col] = acc_s[nt][e];
                }
            }
        }
        __syncthreads();

        // Online softmax, parallel and bit-identical: 4 threads per row (64 rows x 4 = 256)
        // do the mask, the row max (order-independent) and p = sw_exp(s - m_new) for 8
        // columns each, the same expressions as before. One thread per row then sums p in
        // the original c = 0..BC-1 order and updates m / l. strix kernel bench at 27B
        // geometry (s86): 1.05-1.12x at kv 8k-16k, 100% bit-equal.
        {
            const unsigned int r = tid >> 2, q4 = tid & 3u;
            // Slot-space mask coordinate -- see the BR=32 kernel above.
            const unsigned int qr = q_offset + q_start + r;
            const bool row_valid = (r < q_tile_len);
            float rmax = -1e30f;
            #pragma unroll
            for (unsigned int j = 0; j < BC / 4; j++) {
                const unsigned int c = q4 * (BC / 4) + j;
                float s = smem_S[r][c] * inv_sqrt_d;
                const unsigned int kpos = kv_start + c;
                bool masked = (c >= kv_tile_len) || !row_valid;
                if (s_end >= 0) {
                    // Prefix-bidirectional: state rows see the state, question rows see all.
                    const unsigned int lim = (qr < (unsigned int)s_end) ? (unsigned int)s_end : kv_len;
                    if (kpos >= lim) masked = true;
                } else if (causal_mask_enabled && kpos > qr) masked = true;
                if (sliding_window > 0 && kpos <= qr &&
                    (qr - kpos) >= sliding_window) masked = true;
                if (masked) s = -1e30f;
                smem_S[r][c] = s;
                rmax = fmaxf(rmax, s);
            }
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            const float m_new = fmaxf(smem_ml[r][0], rmax);
            #pragma unroll
            for (unsigned int j = 0; j < BC / 4; j++) {
                const unsigned int c = q4 * (BC / 4) + j;
                // Masked scores contribute exactly 0. Wherever a row has seen a
                // valid key this equals sw_exp(-1e30 - m_new) (0 in FP32), so the
                // output is unchanged; it only matters for a tile that is ENTIRELY
                // masked for a row before its first valid key (m_new == -1e30 would
                // give p = 1). At BR=32 that tile cannot exist; at BR=64 a later
                // row's sliding window can start past the CTA's first tile.
                const float s_c = smem_S[r][c];
                const float p = (s_c <= -1e30f) ? 0.0f : sw_exp(s_c - m_new);
#ifdef ATLAS_DISABLE_FP16_PV
                smem_P[r][c] = __float2bfloat16(p);
#else
                smem_P[r][c] = __float2half(p);
#endif
                smem_S[r][c] = p;
            }
            if (q4 == 0) smem_mnew[r] = m_new;
        }
        __syncthreads();
        if (tid < BR64) {
            const unsigned int r = tid;
            const float m_old = smem_ml[r][0];
            const float l_old = smem_ml[r][1];
            const float m_new = smem_mnew[r];
            const float resc = sw_exp(m_old - m_new);
            float sum = 0.0f;
            #pragma unroll
            for (unsigned int c = 0; c < BC; c++) sum += smem_S[r][c];
            smem_ml[r][0] = m_new;
            smem_ml[r][1] = l_old * resc + sum;
            smem_resc[r] = resc;
        }

        // V reload into smem_K (buffer-share; K consumed by QK, barrier above covers WAR).
#ifdef ATLAS_ATTN_KV_PREFETCH
#ifdef ATLAS_ATTN_V_F16
        KV_PF_STORE_VH(smem_K, pfv);   // V as f16 bits, converted once here instead of per fragment
#else
        KV_PF_STORE(smem_K, pfv);
#endif
        if (kv_block + 1 < num_kv_blocks) KV_PF_LOAD(K_cache, pfk, kv_start + BC);  // next K during P.V
#else
        LOAD_KV_TILE(V_cache, block_table, smem_K, kv_start, kv_len, kv_head, tid, 256);
#endif
        __syncthreads();

        {
            float resc_e[8];
            #pragma unroll
            for (int e = 0; e < 8; e++)
                resc_e[e] = smem_resc[pv_warp_m + 2 * e + lane_hi];
            #pragma unroll
            for (int nt = 0; nt < PV_N_TILES; nt++)
                #pragma unroll
                for (int e = 0; e < 8; e++)
                    acc_o[nt][e] *= resc_e[e];
        }

        // PR #90 Phase 2c: FP16 P×V WMMA — see BR=32 path for rationale.
        {
            #pragma unroll
            for (unsigned int ks = 0; ks < PV_K_STEPS; ks++) {
                unsigned int k_off = ks * K16;
#ifdef ATLAS_DISABLE_FP16_PV
                v16bf a;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    a[i] = (__bf16)(float)smem_P[pv_warp_m + lane_lo][k_off + i];
                #pragma unroll
                for (int nt = 0; nt < PV_N_TILES; nt++) {
                    unsigned int d_col = (pv_n_start + nt) * 16 + lane_lo;
                    v16bf bb;
                    #pragma unroll
                    for (int k = 0; k < 16; k++)
                        bb[k] = (__bf16)smem_K[k_off + k][d_col]; // buffer-share: smem_K holds V here
                    acc_o[nt] = atlas_wmma_bf16_w32(a, bb, acc_o[nt]);
                }
#else
                v16h a;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    a[i] = (__fp16)__half2float(smem_P[pv_warp_m + lane_lo][k_off + i]);
                #pragma unroll
                for (int nt = 0; nt < PV_N_TILES; nt++) {
                    unsigned int d_col = (pv_n_start + nt) * 16 + lane_lo;
                    v16h bb;
                    #pragma unroll
                    for (int k = 0; k < 16; k++)
#ifdef ATLAS_ATTN_V_F16
                        bb[k] = reinterpret_cast<const __fp16(*)[HDIM_PAD]>(smem_K)[k_off + k][d_col];
#else
                        bb[k] = (__fp16)(float)smem_K[k_off + k][d_col]; // buffer-share: smem_K holds V here
#endif
                    acc_o[nt] = atlas_wmma_f16_w32(a, bb, acc_o[nt]);
                }
#endif
            }
        }
        __syncthreads();
    }

#ifdef ATLAS_ATTN_SINKS
    // Attention sinks — same smem-staged merge as the BR=32 kernel.
    if (sinks != nullptr) {
        if (tid < BR64) {
            float sg = __bfloat162float(sinks[q_head]);
            float m = smem_ml[tid][0], l = smem_ml[tid][1];
            float mn = fmaxf(m, sg);
            float eo = sw_exp(m - mn);
            smem_ml[tid][1] = l * eo + sw_exp(sg - mn);
            smem_resc[tid] = eo;
        }
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < PV_N_TILES; nt++)
            #pragma unroll
            for (int e = 0; e < 8; e++)
                acc_o[nt][e] *= smem_resc[pv_warp_m + 2 * e + lane_hi];
    }
#endif

    {
#ifdef PREFILL_BATCHED
        __nv_bfloat16* ob = O + q_batch_off + q_head * head_dim;
#else
        __nv_bfloat16* ob = O + q_head * head_dim;
#endif
        #pragma unroll
        for (int nt = 0; nt < PV_N_TILES; nt++) {
            unsigned int col = (pv_n_start + nt) * 16 + lane_lo;
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                unsigned int row = pv_warp_m + 2 * e + lane_hi;
                unsigned int gr = q_start + row;
                if (gr < q_len_eff && row < q_tile_len && col < head_dim) {
                    float l = smem_ml[row][1];
                    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    ob[gr * q_seq_stride + col] = __float2bfloat16(acc_o[nt][e] * inv_l);
                }
            }
        }
    }
}
