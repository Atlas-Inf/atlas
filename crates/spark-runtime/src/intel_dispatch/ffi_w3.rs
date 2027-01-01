// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 3 C ABI declarations for `libatlas_intel.so` (norms, elementwise,
//! SSM preprocess, quantize/dequant, roofline BF16 GEMV, W4A16 GEMM, GDN prefill,
//! RoPE, prefill FlashAttention, and complete QSA).

use std::ffi::c_void;

unsafe extern "C" {
    // ── Norms & Elementwise ──
    pub(crate) fn atlas_intel_rms_norm_f32(
        ctx: *mut c_void, inp: u64, w: u64, out: u64, rows: u32, hidden: u32, eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_rms_norm_vanilla(
        ctx: *mut c_void, inp: u64, w: u64, out: u64, rows: u32, hidden: u32, eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_rms_norm_grouped(
        ctx: *mut c_void, inp: u64, w: u64, out: u64,
        total_groups: u32, group_size: u32, num_groups: u32, eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_rms_norm_residual(
        ctx: *mut c_void, inp: u64, w: u64, out: u64, res: u64,
        rows: u32, hidden: u32, eps: f32, vanilla: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_residual_add_rms_norm(
        ctx: *mut c_void, hid: u64, src: u64, w: u64, out: u64, res: u64,
        rows: u32, hidden: u32, eps: f32, vanilla: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_gated_rms_norm(
        ctx: *mut c_void, inp: u64, gate: u64, w: u64, out: u64,
        rows: u32, hidden: u32, eps: f32, gate_stride: u32, group_size: u32, use_sigmoid: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_gated_rms_norm_prefill(
        ctx: *mut c_void, inp: u64, gate: u64, w: u64, out: u64,
        num_heads: u32, num_tokens: u32, head_dim: u32, eps: f32,
        in_tok_stride: u32, gate_tok_stride: u32, use_sigmoid: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_l2_norm_bf16(
        ctx: *mut c_void, data: u64, num_heads: u32, num_tokens: u32,
        head_dim: u32, eps: f32, stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_f32_residual_add(
        ctx: *mut c_void, res: u64, src: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_bf16_scaled_add(
        ctx: *mut c_void, out: u64, src: u64, scale: f32, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_bf16_scale_inplace(
        ctx: *mut c_void, data: u64, scale: f32, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_sigmoid_gate_mul(
        ctx: *mut c_void, inp: u64, gate: u64, out: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_sigmoid_gate_mul_batched(
        ctx: *mut c_void, inp: u64, gate: u64, out: u64, dim: u32, gate_stride: u32, total: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_silu_mul(
        ctx: *mut c_void, g: u64, u: u64, o: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_logit_softcap_bf16(
        ctx: *mut c_void, logits: u64, n: u32, inv_cap: f32, cap: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_logit_softcap_fp32(
        ctx: *mut c_void, logits: u64, n: u32, inv_cap: f32, cap: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_fill_slots_from_block_table(
        ctx: *mut c_void, slots: u64, bt: u64, start_pos: u32, count: u32, block_size: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_batched_embed_fp8(
        ctx: *mut c_void, ids: u64, table: u64, rscale: u64, out: u64,
        num_tokens: u32, hidden_size: u32,
    ) -> i32;

    // ── SSM Preprocess & Conv1D ──
    pub(crate) fn atlas_intel_deinterleave_qkvz(
        ctx: *mut c_void, inp: u64, out: u64, num_tokens: u32, num_groups: u32,
        head_k_dim: u32, vheads_per_group: u32, head_v_dim: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_deinterleave_qg(
        ctx: *mut c_void, data: u64, num_tokens: u32, num_heads: u32, head_dim: u32, stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_deinterleave_qg_split(
        ctx: *mut c_void, data: u64, q_out: u64, q_norm_w: u64,
        num_tokens: u32, num_heads: u32, head_dim: u32, stride: u32, eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_compute_gdn_gates(
        ctx: *mut c_void, ba: u64, alog: u64, dt: u64, go: u64, bo: u64,
        num_tokens: u32, num_v_heads: u32, num_groups: u32, vheads_per_group: u32, ba_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dense_gemv_ba_gates(
        ctx: *mut c_void, a: u64, b: u64, alog: u64, dt: u64, go: u64, bo: u64,
        n: u32, k: u32, vheads_per_group: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dense_gemm_ba_gates_prefill(
        ctx: *mut c_void, a: u64, b: u64, alog: u64, dt: u64, go: u64,
        m: u32, n: u32, k: u32, k_stride: u32, gate_stride: u32, nv: u32, vheads_per_group: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_gdn_compute_gate(
        ctx: *mut c_void, a: u64, alog: u64, dt: u64, out: u64, n: u32, nv: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_sigmoid_bf16_to_f32(
        ctx: *mut c_void, inp: u64, out: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_causal_conv1d_update_l2norm(
        ctx: *mut c_void, state: u64, inp: u64, w: u64, b: u64, out: u64,
        batch: u32, dim: u32, d_conv: u32, qk_channels: u32, head_dim: u32, l2_eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_causal_conv1d_update_prefill(
        ctx: *mut c_void, state: u64, inp: u64, w: u64, b: u64, out: u64,
        dim: u32, d_conv: u32, seq_len: u32, in_stride: u32, out_stride: u32,
    ) -> i32;

    // ── Quantize / Dequant ──
    pub(crate) fn atlas_intel_nvfp4_global_absmax(
        ctx: *mut c_void, inp: u64, out: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_quantize_bf16_to_nvfp4(
        ctx: *mut c_void, inp: u64, packed: u64, scale: u64, scale2: f32, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dequant_nvfp4_to_bf16(
        ctx: *mut c_void, packed: u64, scale: u64, out: u64, scale2: f32, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_f32_to_bf16_trunc(
        ctx: *mut c_void, inp: u64, out: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_quantize_bf16_to_fp8(
        ctx: *mut c_void, inp: u64, out: u64, inv_scale: f32, n: u32,
    ) -> i32;

    // ── Roofline BF16 GEMV / W4A16 GEMM / MoE / GDN Prefill / RoPE / FlashAttn / QSA ──
    pub(crate) fn atlas_intel_dense_gemv_bf16(
        ctx: *mut c_void, a: u64, b: u64, c: u64, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dense_gemv_bf16_fp32out(
        ctx: *mut c_void, a: u64, b: u64, c: u64, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dense_gemv_bf16_batchm(
        ctx: *mut c_void, a: u64, b: u64, c: u64, m: u32, n: u32, k: u32, out_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_gemm_bf16_f32out(
        ctx: *mut c_void, a: u64, b: u64, c: u64, m: i64, n: i64, k: i64,
    ) -> i32;
    pub(crate) fn atlas_intel_w4a16_gemm(
        ctx: *mut c_void, a: u64, bp: u64, bs: u64, s2: f32, c: u64, m: u32, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_w4a16_gemv_silu_input(
        ctx: *mut c_void, gate: u64, up: u64, bp: u64, bs: u64, scale2: f32, c: u64,
        n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_w4a16_gemv_dual(
        ctx: *mut c_void, a: u64, bp1: u64, bs1: u64, s2_1: f32, c1: u64,
        bp2: u64, bs2: u64, s2_2: f32, c2: u64, m: u32, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_w4a16_gemv_qkvz(
        ctx: *mut c_void, a: u64, bp: u64, bs: u64, s2: f32, c: u64, n: u32, k: u32,
        ng: u32, hkd: u32, vpg: u32, hvd: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_w4a16_gemv_qg(
        ctx: *mut c_void, a: u64, bp: u64, bs: u64, s2: f32, c: u64,
        m: u32, n: u32, k: u32, nh: u32, hd: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_weighted_sum_blend(
        ctx: *mut c_void, out: u64, eout: u64, ewts: u64, sout: u64, inp: u64, gw: u64,
        hidden: u32, top_k: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_batched_blend(
        ctx: *mut c_void, out: u64, sout: u64, normed: u64, gw: u64, hidden: u32, num_tokens: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_sort_by_expert(
        ctx: *mut c_void, topk_ids: u64, sorted_tok: u64, sorted_exp: u64,
        exp_off: u64, tok_to_perm: u64, total_expanded: u32, num_experts: u32, topk: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_unpermute_reduce_indexed(
        ctx: *mut c_void, eout: u64, out: u64, t2p: u64, wts: u64,
        hidden: u32, num_tokens: u32, topk: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_w4a16_grouped_gemm_ptrtable(
        ctx: *mut c_void, a: u64, bp: u64, bs: u64, s2: u64, c: u64,
        exp_off: u64, sorted_tok: u64, num_experts: u32, n: u32, k: u32, total_expanded: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_gdn_prefill(
        ctx: *mut c_void, h: u64, q: u64, k: u64, v: u64, g: u64, b: u64, o: u64,
        bs: u32, seq_len: u32, nkh: u32, nvh: u32, kd: u32, vd: u32,
        qk_stride: u32, v_stride: u32, gb_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_rope_forward(
        ctx: *mut c_void, q: u64, k: u64, pos: u64, seq_len: u32,
        nq: u32, nkv: u32, hd: u32, rot: u32, theta: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_inferspark_prefill(
        ctx: *mut c_void, q: u64, k: u64, v: u64, o: u64, batch: u32, seq_len: u32,
        nq: u32, nkv: u32, hd: u32, inv_sqrt_d: f32, causal: u32, sliding_window: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_inferspark_prefill_paged(
        ctx: *mut c_void, q: u64, kc: u64, vc: u64, o: u64, bt: u64,
        q_len: u32, kv_len: u32, q_offset: u32, nq: u32, nkv: u32,
        hd: u32, block_size: u32, sliding_window: u32, causal: u32, inv_sqrt_d: f32,
        kv_len_ptr: u64, q_offset_ptr: u64, sinks_ptr: u64,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_select_topk_radix(
        ctx: *mut c_void, scores: u64, sel: u64,
        complete: i32, block_topk: i32, ratio: i32, tail_start: i32, visible: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_gather(
        ctx: *mut c_void, kc: u64, vc: u64, bt: u64, sel: u64, ko: u64, vo: u64,
        n_sel: u32, block_size: u32, nkv: u32, hd: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_qprep_rows(
        ctx: *mut c_void, qk: u64, qn: u64, qo: u64, rows: u32, first_pos: u32,
        qkw: u32, n_heads: u32, hd: u32, rot: u32, theta: f32, eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_score_rows(
        ctx: *mut c_void, q: u64, bk: u64, s: u64, rows: u32, first_pos: u32,
        score_stride: u32, ratio: u32, n_heads: u32, hd: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_topk_rows(
        ctx: *mut c_void, s: u64, l: u64, rows: u32, first_pos: u32,
        score_stride: u32, ratio: u32, topk: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_prefill_attn(
        ctx: *mut c_void, q: u64, kc: u64, vc: u64, bt: u64, l: u64, o: u64,
        rows: u32, first_pos: u32, topk: u32, ratio: u32, block_size: u32,
        nq: u32, nkv: u32, hd: u32, inv_sqrt_d: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_select_topk_radix_rows(
        ctx: *mut c_void, s: u64, sel: u64, rows: u32, score_stride: u32, sel_stride: u32,
        first_pos: u32, block_topk: i32, ratio: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_sparse_decode_attn(
        ctx: *mut c_void, q: u64, kc: u64, vc: u64, o: u64, bt: u64, sel: u64,
        rows: u32, sel_stride: u32, first_pos: u32, ratio: i32, block_topk: i32,
        nq: u32, nkv: u32, hd: u32, block_size: u32, inv_sqrt_d: f32, q_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_argmax_fp32(
        ctx: *mut c_void, logits: u64, out: u64, n: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_expert_gate_up_shared(
        ctx: *mut c_void, a: u64,
        g_pp: u64, g_sp: u64, g_s2: u64, g_out: u64,
        u_pp: u64, u_sp: u64, u_s2: u64, u_out: u64,
        exp_idx: u64,
        sh_gp: u64, sh_gs: u64, sh_gs2: f32, sh_gout: u64,
        sh_up: u64, sh_us: u64, sh_us2: f32, sh_uout: u64,
        n: u32, k: u32, top_k: u32, num_tokens: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_expert_silu_down_shared(
        ctx: *mut c_void, g_in: u64, u_in: u64,
        pp: u64, sp: u64, s2: u64, c: u64, exp_idx: u64,
        sh_gin: u64, sh_uin: u64, sh_dp: u64, sh_ds: u64, sh_ds2: f32, sh_dout: u64,
        n: u32, k: u32, top_k: u32, num_tokens: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_weighted_sum_blend_batched(
        ctx: *mut c_void, out: u64, eout: u64, ewts: u64, sout: u64, inp: u64, gw: u64,
        hidden: u32, top_k: u32, k: u32, num_tokens: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_w8a16_gemv_batchm(
        ctx: *mut c_void, a: u64, b: u64, bs: u64, c: u64, m: u32, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dense_gemv_fp8w(
        ctx: *mut c_void, a: u64, b: u64, rs: u64, c: u64, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dense_gemv_fp8w_batchm(
        ctx: *mut c_void, a: u64, b: u64, rs: u64, c: u64, m: u32, n: u32, k: u32, out_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_gdn_verify_fused_conv_kn(
        ctx: *mut c_void, cs: u64, inp: u64, w: u64, out: u64, inter: u64,
        nt: u32, di: u32, dc: u32, qkc: u32, hd: u32, istr: u32, ostr: u32, inter_str: u32, eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_gdn_decode_wyn(
        ctx: *mut c_void, h: u64, q: u64, k: u64, v: u64, g: u64, bt: u64, out: u64,
        h_inter: u64, inter_str: u32, n_tok: u32, mode: u32, bs: u32,
        nkh: u32, nvh: u32, kd: u32, vd: u32, qks: u32, vs: u32, gbs: u32, is_tbl: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_contract_strided(
        ctx: *mut c_void, streams: u64, out: u64, nt: u32, hidden: u32, hc: u32, stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_rope_forward_yarn(
        ctx: *mut c_void, q: u64, k: u64, pos: u64, seq_len: u32,
        nq: u32, nkv: u32, hd: u32, rot: u32, inv_freq: u64, theta: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_dflash2_grouped_dynamic_causal_conv(
        ctx: *mut c_void, y: u64, x: u64, dk: u64, bk: u64,
        batch: u32, k: u32, hidden: u32, gs: u32, ng: u32, taps: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dflash_batch_anchor_add(
        ctx: *mut c_void, qr: u64, proj: u64, batch: u32, gamma: u32, hidden: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dflash_batch_add_depth_bias(
        ctx: *mut c_void, logits: u64, bias: u64, batch: u32, gamma: u32, vocab: u32, depth: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dflash_batch_store_depth_tokens(
        ctx: *mut c_void, tokens: u64, sampled: u64, batch: u32, gamma: u32, depth: u32,
    ) -> i32;
    pub fn atlas_intel_transpose_u8(
        ctx: *mut c_void, src: u64, dst: u64, rows: u32, cols: u32,
    ) -> i32;
    pub fn atlas_intel_moe_transpose_u8_batched(
        ctx: *mut c_void, src_ptrs: u64, dst_ptrs: u64,
        rows: u32, cols: u32, num_experts: u32,
    ) -> i32;
    pub fn atlas_intel_quantize_bf16_to_fp8_blockscaled(
        ctx: *mut c_void, src: u64, dst: u64, scales: u64, n: u32, k: u32,
    ) -> i32;
    pub fn atlas_intel_quantize_bf16_to_fp8_rowwise(
        ctx: *mut c_void, src: u64, dst: u64, scales: u64, n: u32, k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_dflash2_candidate_selector(
        ctx: *mut c_void,
        logits: u64, proj: u64, pred: u64, succ: u64,
        out_tokens: u64, anchor: u64, ban_depth: u64,
        splits: u32, gamma: u32, vocab_size: u32, rank: u32, top_k: u32,
        end0: u32, end1: u32, end2: u32, end3: u32, scratch: u64,
    ) -> i32;
}
