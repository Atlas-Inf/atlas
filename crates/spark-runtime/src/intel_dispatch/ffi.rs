// SPDX-License-Identifier: AGPL-3.0-only

//! Raw C ABI declarations for AOT-compiled Intel Arc Pro B70 (`bmg`) SYCL
//! kernels in `libatlas_intel.so`.

use std::ffi::c_void;

unsafe extern "C" {
    // ── Core / Wave 1 ──
    pub(crate) fn atlas_intel_rms_norm_bf16(
        ctx: *mut c_void,
        x: u64,
        w: u64,
        out: u64,
        rows: u32,
        hidden: u32,
        eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_w4a16_gemv(
        ctx: *mut c_void,
        a: u64,
        bp: u64,
        bs: u64,
        c: u64,
        n: u32,
        k: u32,
        scale2: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_gemm_bf16(
        ctx: *mut c_void,
        a: u64,
        b: u64,
        c: u64,
        m: i64,
        n: i64,
        k: i64,
    ) -> i32;
    pub(crate) fn atlas_intel_gemm_bf16_n(
        ctx: *mut c_void,
        a: u64,
        b: u64,
        c: u64,
        m: i64,
        n: i64,
        k: i64,
    ) -> i32;
    pub(crate) fn atlas_intel_ple_gate(
        ctx: *mut c_void,
        hidden: u64,
        key: u64,
        value: u64,
        nq: u64,
        nk: u64,
        nc: u64,
        g_out: u64,
        gn_out: u64,
        num_tokens: u32,
        hidden_size: u32,
        hc: u32,
        eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_ple_conv(
        ctx: *mut c_void,
        x: u64,
        gated: u64,
        weight: u64,
        state: u64,
        out: u64,
        num_tokens: u32,
        channels: u32,
        k_size: u32,
        dilation: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_ple_add_highway(
        ctx: *mut c_void,
        ple_out: u64,
        highway: u64,
        total: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_block_pool(
        ctx: *mut c_void,
        raw_k: u64,
        k_ln: u64,
        k_pool: u64,
        first_block: u32,
        num_blocks: u32,
        stride: u32,
        head_dim: u32,
        compress: u32,
        eps: f32,
        theta: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_qprep(
        ctx: *mut c_void,
        raw_q: u64,
        q_ln: u64,
        q_post: u64,
        n_heads: u32,
        stride: u32,
        head_dim: u32,
        pos: u32,
        eps: f32,
        theta: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_qsa_score(
        ctx: *mut c_void,
        q_post: u64,
        k_pool: u64,
        scores: u64,
        num_blocks: u32,
        n_heads: u32,
        head_dim: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_expand(
        ctx: *mut c_void,
        inp: u64,
        out: u64,
        num_tokens: u32,
        hidden: u32,
        hc: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_collapse(
        ctx: *mut c_void,
        x: u64,
        norm_w: u64,
        w_down: u64,
        w_up: u64,
        w_inj: u64,
        y_out: u64,
        inj_out: u64,
        num_tokens: u32,
        hidden: u32,
        hc: u32,
        lowrank: u32,
        eps: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_post(
        ctx: *mut c_void,
        x: u64,
        block_out: u64,
        inj_w: u64,
        out: u64,
        num_tokens: u32,
        hidden: u32,
        hc: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_pre_stage(
        ctx: *mut c_void,
        x: u64,
        norm_w: u64,
        x_norm: u64,
        num_tokens: u32,
        hidden: u32,
        hc: u32,
        eps: f32,
        bf16_out: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_pre_down(
        ctx: *mut c_void,
        x_norm: u64,
        w_down: u64,
        h_buf: u64,
        num_tokens: u32,
        hc_dim: u32,
        lowrank: u32,
        f32_input: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_pre_finish(
        ctx: *mut c_void,
        x: u64,
        h_buf: u64,
        w_up: u64,
        w_inj: u64,
        y_out: u64,
        inj_out: u64,
        num_tokens: u32,
        hidden: u32,
        hc: u32,
        lowrank: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_silu_scale(ctx: *mut c_void, buf: u64, n: u32, scale: f32) -> i32;
    pub(crate) fn atlas_intel_hc_pre_mix(
        ctx: *mut c_void,
        x: u64,
        up_out: u64,
        inj_proj: u64,
        y_out: u64,
        inj_out: u64,
        num_tokens: u32,
        hidden: u32,
        hc: u32,
        inv_hc: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_hc_transpose_bf16(
        ctx: *mut c_void,
        src: u64,
        dst: u64,
        rows: u32,
        cols: u32,
    ) -> i32;

    // ── Wave 2: GDN, MoE, Attention, Misc ──
    pub(crate) fn atlas_intel_causal_conv1d_fwd(
        ctx: *mut c_void,
        input: u64,
        weight: u64,
        bias: u64,
        output: u64,
        batch: u32,
        dim: u32,
        seq_len: u32,
        d_conv: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_causal_conv1d_update(
        ctx: *mut c_void,
        state: u64,
        new_in: u64,
        weight: u64,
        bias: u64,
        out: u64,
        batch: u32,
        dim: u32,
        d_conv: u32,
        f32_out: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_gdn_decode(
        ctx: *mut c_void,
        h: u64,
        q: u64,
        k: u64,
        v: u64,
        gate: u64,
        beta: u64,
        out: u64,
        batch_size: u32,
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_topk_softmax_rows(
        ctx: *mut c_void,
        logits: u64,
        indices: u64,
        weights: u64,
        rows: u32,
        num_experts: u32,
        top_k: u32,
        normalize: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_expert_gemv(
        ctx: *mut c_void,
        a: u64,
        packed_ptrs: u64,
        scale_ptrs: u64,
        scale2_vals: u64,
        c: u64,
        expert_indices: u64,
        tokens: u32,
        n: u32,
        k: u32,
        top_k: u32,
        input_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_moe_weighted_sum(
        ctx: *mut c_void,
        out: u64,
        expert_out: u64,
        expert_weights: u64,
        hidden: u32,
        top_k: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_argmax_bf16_batch(
        ctx: *mut c_void,
        logits: u64,
        out: u64,
        rows: u32,
        n: u32,
        row_stride: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_bf16_add_inplace(ctx: *mut c_void, dst: u64, src: u64, n: u32)
    -> i32;
    pub(crate) fn atlas_intel_batched_embed(
        ctx: *mut c_void,
        ids: u64,
        table: u64,
        out: u64,
        num_tokens: u32,
        hidden_size: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_batched_embed_fp8_const(
        ctx: *mut c_void,
        ids: u64,
        table: u64,
        scale: f32,
        out: u64,
        num_tokens: u32,
        hidden_size: u32,
    ) -> i32;
    pub(crate) fn atlas_intel_rope_mrope_interleaved(
        ctx: *mut c_void,
        q: u64,
        k: u64,
        pos_t: u64,
        pos_h: u64,
        pos_w: u64,
        batch: u32,
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        theta: f32,
    ) -> i32;
    pub(crate) fn atlas_intel_reshape_and_cache_flash(
        ctx: *mut c_void,
        key: u64,
        val: u64,
        k_cache: u64,
        v_cache: u64,
        slot_map: u64,
        num_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        key_stride: u32,
        val_stride: u32,
    ) -> i32;
    // ── Wave 7I: Native SYCL command_graph capture & replay ──
    pub(crate) fn atlas_intel_graph_begin_capture(ctx: *mut c_void) -> i32;
    pub(crate) fn atlas_intel_graph_end_capture(ctx: *mut c_void, out_exec: *mut u64) -> i32;
    pub(crate) fn atlas_intel_graph_abort_capture(ctx: *mut c_void);
    pub(crate) fn atlas_intel_graph_launch(ctx: *mut c_void, exec_graph: u64) -> i32;
    pub(crate) fn atlas_intel_graph_destroy(exec_graph: u64);

    pub(crate) fn atlas_intel_paged_decode_attn(
        ctx: *mut c_void,
        q: u64,
        kc: u64,
        vc: u64,
        o: u64,
        bt: u64,
        lens: u64,
        num_seqs: u32,
        max_blocks_per_seq: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        inv_sqrt_d: f32,
        q_stride: u32,
        sliding_window: u32,
    ) -> i32;
}
