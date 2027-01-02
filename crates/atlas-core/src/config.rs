// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::Result;
use serde::Deserialize;

/// Deserialize a u32 that may be JSON null (treat null as 0).
fn nullable_u32<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u32, D::Error> {
    Option::<u32>::deserialize(d).map(|v| v.unwrap_or(0))
}

/// Deserialize a usize that may be JSON null (treat null as 0).
fn nullable_usize<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<usize, D::Error> {
    Option::<usize>::deserialize(d).map(|v| v.unwrap_or(0))
}

/// Layer type in a hybrid transformer model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    FullAttention,
    SlidingAttention,
    LinearAttention,
    /// Standalone MoE FFN layer (Nemotron-H: no mixer, just expert routing + FFN).
    Moe,
}

/// Model configuration parsed from HuggingFace config.json.
///
/// Single source of truth for model dimensions. All kernel launch
/// parameters and buffer sizes derive from this struct.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    // ── Core dimensions ──
    pub hidden_size: usize,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    #[serde(default)]
    pub vocab_size: usize,

    /// HY4-specific topology parsed only for hy_v4_flash checkpoints.
    #[serde(default)]
    pub hy4: Option<Hy4Config>,

    // ── Full attention ──
    #[serde(default)]
    pub num_attention_heads: usize,
    /// Per-layer Q-head counts for heterogeneous attention models. Empty means
    /// every layer uses `num_attention_heads`.
    #[serde(default)]
    pub num_attention_heads_per_layer: Vec<usize>,
    /// GQA: number of K/V heads (≤ `num_attention_heads`). MQA when 1.
    #[serde(default)]
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
    /// Fraction of `head_dim` that gets RoPE-rotated. 1.0 = full RoPE,
    /// 0.5 = half-rotated (Phi-style). Default 1.0.
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,

    // ── Linear attention (SSM / GDN) ──
    // "linear" = the recurrent state-space / gated-delta-net pathway used
    // by hybrid models (Qwen3.5/3.6, Nemotron-Nano, MiniMax). Per-token
    // updates run in O(1) state instead of O(seq) attention.
    #[serde(default)]
    pub linear_num_key_heads: usize,
    #[serde(default)]
    pub linear_key_head_dim: usize,
    #[serde(default)]
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub linear_value_head_dim: usize,
    /// 1D causal-conv kernel size on the SSM input (typically 3 or 4).
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    /// Bounded KDA decay-gate lower bound. `0.0` selects the regular GDN
    /// `-exp(A) * softplus(.)` gate; GLM-5.3 sets `-5.0` and uses
    /// `lower_bound * sigmoid(exp(A) * (. + dt_bias))` per key channel.
    #[serde(default)]
    pub kda_gate_lower_bound: f32,

    // ── MoE ──
    #[serde(default)]
    pub num_experts: usize,
    /// LongCat-Flash zero-computation "identity" experts: the router scores
    /// `num_experts + zero_expert_num` logits, and a token routed to an
    /// expert id `>= num_experts` receives the INPUT itself scaled by the
    /// routing weight instead of an expert FFN. 0 = no zero-experts.
    #[serde(default)]
    pub zero_expert_num: usize,
    /// Top-K experts activated per token (the "A" in 35B-A3B = 3B
    /// active params).
    #[serde(default = "default_one")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    /// Renormalize routing probabilities so the K active experts sum
    /// to 1 after top-K selection. Qwen3.5+ sets true; older Qwen2 MoE
    /// variants set false.
    #[serde(default)]
    pub norm_topk_prob: bool,
    /// MoE block stride: layer `i` uses MoE iff `i % decoder_sparse_step
    /// == 0`. 1 = every layer is MoE. Mistral / DeepSeek-style stagger
    /// uses 2.
    #[serde(default = "default_one")]
    pub decoder_sparse_step: usize,

    // ── Hybrid layer layout ──
    /// Per-layer kind (FullAttention | LinearAttention | …) parsed from
    /// HF config. When empty, falls back to `full_attention_interval`.
    #[serde(default)]
    pub layer_types: Vec<LayerType>,
    /// Stride for full-attention layers in hybrid models when
    /// `layer_types` is empty: every Nth layer is FullAttention, the
    /// rest LinearAttention. 1 = every layer is full attention.
    #[serde(default = "default_one")]
    pub full_attention_interval: usize,
    /// Gemma-4 hybrid-attention sliding window size (0 = full attention).
    /// Sliding layers only attend to the last `sliding_window` KV positions;
    /// full layers (every 6th in Gemma-4) ignore this (effectively 0).
    /// Parsed from HF config.json `sliding_window` field. Uses `nullable_u32`
    /// because Nemotron-H (and some other models) set it to `null` in JSON.
    #[serde(default, deserialize_with = "nullable_u32")]
    pub sliding_window: u32,
    /// Layers that use `sliding_window`, for parsers that label every layer
    /// `FullAttention` because the forward paths only batch that type
    /// (Ricursive). Empty everywhere else.
    #[serde(skip)]
    pub sliding_attention_layers: Vec<usize>,

    // ── Position embeddings ──
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,

    // ── Normalization ──
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,

    // ── Tokenizer ──
    /// BOS token ID (null → 0 for models without explicit BOS).
    #[serde(default, deserialize_with = "nullable_u32")]
    pub bos_token_id: u32,
    #[serde(default, deserialize_with = "nullable_u32")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// CLI override (`--lm-head-dtype`) for LM-head quantization, set at serve time
    /// (not from config.json). `Some(true)` = force BF16 lm_head; `Some(false)` = force
    /// the model's quantized lm_head; `None` = use the model-config-driven default.
    /// Consumed by `skip_lm_head_quantization()`. Replaces the ATLAS_LMHEAD_BF16 env var.
    #[serde(default)]
    pub lm_head_bf16_override: Option<bool>,
    /// The widest token count any single forward can present — the same `m`
    /// `BufferArena` sizes every scratch region by. Set at serve time (not
    /// from config.json), 0 when unset.
    ///
    /// Exists because one arena was NOT sized by it: qwen4_exp's PLE scratch
    /// used a standalone 2048 constant, and refuses a wider chunk rather than
    /// overrunning. Prefill chunks are capped, but a fused mixed step sums a
    /// padded decode batch with a prefill slice and is bounded only by
    /// `max_batch_tokens`, so anything past 2048 died in prefill and the API
    /// returned a 500 — 51 of 334 samples on a BFCL draw.
    ///
    /// `skip`, not `default`: a serve-time value has no business being
    /// supplied — or clobbered — by a checkpoint's config.json. 0 means "no
    /// serve set this", which every consumer must treat as unknown rather
    /// than as a real bound.
    #[serde(skip)]
    pub max_batch_tokens: usize,
    /// Served context length, prompt + generation; the serve layer sets it
    /// from `--max-seq-len`. Like `max_batch_tokens`, this is a serve-time
    /// value: `skip`, and 0 means "no serve set this".
    #[serde(skip)]
    pub max_seq_len: usize,
    /// Checkpoint directory for model implementations that stream their own
    /// consolidated safetensors shards instead of using WeightStore.
    #[serde(skip)]
    pub checkpoint_dir: Option<std::path::PathBuf>,
    /// When `skip_lm_head_quantization()` == false, quantize the LM head to FP8
    /// (E4M3, per-row scales, decoded via `w8a16_gemv`) instead of NVFP4.
    /// Set by `--lm-head-dtype fp8`. Additive: leaves the NVFP4/BF16 paths
    /// byte-identical when false.
    #[serde(default)]
    pub lm_head_fp8: bool,
    /// Keep the full-attention Q/K/V/O projections at checkpoint BF16 instead
    /// of runtime-quantizing them to NVFP4 at load (`--attn-proj-dtype bf16`).
    /// Serve-time like `lm_head_bf16_override`: `skip`, false when unset. The
    /// BF16 Q/K/V sources are resident anyway (`AttentionWeights.{q,k,v}_proj`
    /// feed the dense fallbacks), so this costs only O's BF16 copy. Quality
    /// lever for checkpoints that ship attention in BF16 (qwen4_exp): 4-bit
    /// q/k perturbations reroute attention on long prompts.
    #[serde(skip)]
    pub attn_proj_bf16: bool,

    // ── Model type ──
    #[serde(default)]
    pub model_type: String,

    // ── MTP ──
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,

    // ── DSpark ──
    /// Number of query positions generated by one semi-autoregressive draft pass.
    /// Zero means the checkpoint does not declare checkpoint-native DSpark.
    #[serde(default)]
    pub dspark_block_size: usize,
    /// Token used to initialize the non-anchor positions in a DSpark block.
    #[serde(default)]
    pub dspark_noise_token_id: u32,
    /// Target layers whose hidden states are concatenated for the DSpark input.
    #[serde(default)]
    pub dspark_target_layer_ids: Vec<usize>,
    /// Width of the low-rank Markov token transition head.
    #[serde(default)]
    pub dspark_markov_rank: usize,

    // ── Nemotron-H / Mamba-2 ──
    #[serde(default)]
    pub hybrid_override_pattern: String,
    #[serde(default)]
    pub mamba_num_heads: usize,
    #[serde(default)]
    pub mamba_head_dim: usize,
    #[serde(default)]
    pub ssm_state_size: usize,
    #[serde(default)]
    pub n_groups: usize,
    #[serde(default)]
    pub expand: usize,
    /// Nemotron-H uses `n_routed_experts` (mapped to `num_experts` in parse_config).
    #[serde(default)]
    pub n_routed_experts: usize,
    /// Nemotron-H uses `norm_eps` (mapped to `rms_norm_eps` in parse_config).
    #[serde(default)]
    pub norm_eps: f64,
    /// Nemotron-H conv kernel size (mapped to `linear_conv_kernel_dim` in parse_config).
    #[serde(default)]
    pub conv_kernel: usize,
    /// Nemotron-H shared expert intermediate (mapped to shared_expert_intermediate_size).
    #[serde(default)]
    pub moe_shared_expert_intermediate_size: usize,
    /// Nemotron-H routed scaling factor for expert outputs.
    #[serde(default = "default_one_f64")]
    pub routed_scaling_factor: f64,
    /// Decoder-layer indices that use a dense MLP instead of routed experts.
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    /// LatentMoE: latent projection dimension for routed experts (Super 120B).
    /// When present, routed experts operate in latent space `[moe_latent_size]`
    /// instead of full `[hidden_size]`. Absent/null for Nano 30B and Lightning 30B.
    #[serde(default, deserialize_with = "nullable_usize")]
    pub moe_latent_size: usize,
    /// Per-layer MoE intermediate sizes (Nemotron-H Puzzle heterogeneous channel
    /// pruning). Length == `num_hidden_layers`; 0 for non-MoE layers. Empty =
    /// fall back to scalar `moe_intermediate_size` for every MoE layer.
    #[serde(default, skip_deserializing, skip_serializing)]
    pub moe_intermediate_sizes: Vec<usize>,
    /// Per-layer top-K expert counts (Puzzle). Same layout as
    /// `moe_intermediate_sizes`. Empty = use scalar `num_experts_per_tok`.
    #[serde(default, skip_deserializing, skip_serializing)]
    pub num_experts_per_toks: Vec<usize>,

    // ── MLA (Multi-head Latent Attention) — Mistral Small 4 / DeepSeek-V2+ ──
    /// KV latent dimension for compressed cache. 0 = standard attention (no MLA).
    #[serde(default)]
    pub kv_lora_rank: usize,
    /// Per-layer KV cache dimensions (num_kv_heads, head_dim). Populated by
    /// loaders for heterogeneous-attention models (e.g. Gemma-4 with sliding
    /// and full attention having different head counts and dims). Empty for
    /// homogeneous models.
    #[serde(default, skip_deserializing, skip_serializing)]
    pub kv_layer_dims: Vec<(usize, usize)>,
    /// Query latent dimension for low-rank Q projection. 0 = standard Q.
    #[serde(default)]
    pub q_lora_rank: usize,
    /// Non-rotary portion of Q/K per head (NoPE component).
    #[serde(default)]
    pub qk_nope_head_dim: usize,
    /// Rotary portion of Q/K per head (RoPE component).
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    /// Value dimension per head (may differ from head_dim in MLA).
    #[serde(default)]
    pub v_head_dim: usize,

    // ── N-gram embeddings — LongCat-Flash-Lite / Qwen3.8-Flash-Next ──
    // (arxiv 2601.21204: capacity via hashed n-gram lookup tables instead of
    // more experts.) `emb_split_num * (emb_neighbor_num - 1)` embedding
    // tables, each ~`ngram_vocab_size_ratio * vocab_size` rows at
    // `hidden_size / num_tables` dims; ids are a polynomial rolling hash of
    // the current + previous n-1 TOKEN IDS (never hidden states), each
    // looked-up vector is projected to hidden and ADDED to the base token
    // embedding, and the sum is scaled by 1/(1 + num_tables). Reference:
    // bench/ngram_ref/{modeling_longcat_ngram.py, ngram_parity.py}.
    /// N-gram table size multiplier: each table has ~ratio*vocab_size rows
    /// (LongCat-Lite: 78 → ~10.2M rows/table). 0 = no n-gram embeddings.
    #[serde(default)]
    pub ngram_vocab_size_ratio: usize,
    /// Largest n-gram size N (LongCat-Lite: 4 → bigram/trigram/4-gram).
    #[serde(default)]
    pub emb_neighbor_num: usize,
    /// Independent hash splits K per n-gram size (LongCat-Lite: 4).
    #[serde(default)]
    pub emb_split_num: usize,

    // ── DeepSeek-V4 low-rank / grouped output projection + mHC ──
    /// Output projection latent dimension for low-rank O projection.
    /// DeepSeek-V4 uses `o_lora_rank` to compress the output projection.
    /// 0 = standard O (no low-rank compression).
    #[serde(default)]
    pub o_lora_rank: usize,
    /// Number of block-diagonal groups for the grouped O projection (wo_a).
    /// DeepSeek-V4-Flash splits the n_heads*head_dim attention output into
    /// `o_groups` independent groups, each projected to `o_lora_rank` before the
    /// follow-up wo_b mixes the `o_groups*o_lora_rank` vector back to hidden_size.
    /// 0 = ungrouped (dense O).
    #[serde(default)]
    pub o_groups: usize,
    /// YaRN attention-temperature `mscale` (`rope_scaling.mscale`). HF default
    /// is 1.0 when absent. DeepSeek folds `_mscale` into the rope cos/sin.
    #[serde(default)]
    pub yarn_mscale: f32,
    /// YaRN attention-temperature `mscale_all_dim` (`rope_scaling.mscale_all_dim`).
    /// HF default is 0.0 when absent. Used in the `_mscale` ratio that scales
    /// the rope cos/sin (and, when non-zero, the softmax scale).
    #[serde(default)]
    pub yarn_mscale_all_dim: f32,
    /// Number of hyper-connection residual streams per block (`hc_mult`).
    /// 0 = disabled (every model except DeepSeek-V4). DeepSeek-V4 uses 4.
    #[serde(default)]
    pub hc_mult: usize,
    /// Number of Sinkhorn normalization iterations for the HC mixing matrix
    /// (`hc_sinkhorn_iters`). DeepSeek-V4 default is 20.
    #[serde(default)]
    pub hc_sinkhorn_iters: usize,
    /// Numerical-stability epsilon for HC sigmoid/softmax/Sinkhorn (`hc_eps`).
    /// DeepSeek-V4 default is 1e-6.
    #[serde(default)]
    pub hc_eps: f32,
    /// Rank of the hyper-connection input mixer (`hc_lowrank`).
    ///
    /// Qwen4-Exp mixes the `hc_mult` residual streams through a LOW-RANK
    /// pair — `input_mix_weight_down [r, hc_mult*hidden]` then
    /// `input_mix_weight_up [hc_mult*hidden, r]` — where DeepSeek-V4 uses a
    /// Sinkhorn-normalized square matrix. The two share `hc_mult` and the
    /// stream-major layout but NOT the mixing math, so a non-zero value here
    /// selects the low-rank variant. 0 = DeepSeek-V4's Sinkhorn form.
    #[serde(default)]
    pub hc_lowrank: usize,
    /// Per-layer compression ratios for hybrid attention (CSA/HCA).
    /// 0 = full attention, >0 = compressed attention with that ratio.
    /// Length equals num_hidden_layers. Empty = all layers full attention.
    #[serde(default)]
    pub compress_ratios: Vec<usize>,
    /// Number of semantic-indexer heads used by sparse-attention layers.
    #[serde(default)]
    pub index_n_heads: usize,
    /// Per-head dimension of the semantic indexer.
    #[serde(default)]
    pub index_head_dim: usize,
    /// Maximum compressed-history rows selected per query by the semantic indexer.
    #[serde(default)]
    pub index_topk: usize,
    /// Number of adjacent raw tokens represented by one GLM-5 indexer pool.
    /// Zero means the architecture does not use k-pool compression.
    #[serde(default)]
    pub index_kpool: usize,
    /// Whether GLM-5 appends the visible, incomplete k-pool tail to the
    /// expanded top-k token indices.
    #[serde(default)]
    pub index_kpool_always_select_tail: bool,
    /// Indexer compression ratio, recorded WITHOUT populating
    /// `compress_ratios`.
    ///
    /// Qwen3.8-Flash-Next's QSA indexer is inert below its budget — selection
    /// is `topk(min(budget/ratio, complete_blocks))`, so at
    /// `seq_len <= index_topk` every block is chosen and dense attention is
    /// exact. Keeping `compress_ratios` empty stops DeepSeek-V4's compressor
    /// being dispatched in its place; keeping the ratio here lets a loader
    /// refuse above the budget instead of silently attending densely.
    /// 0 = no indexer.
    #[serde(default)]
    pub index_compress_ratio: usize,
    /// Number of hash-based attention layers (DeepSeek-V4 HCA). 0 = none.
    #[serde(default)]
    pub num_hash_layers: usize,

    // ── DeepSeek-V4.1 shared sparse attention + Engram ──
    /// Layers that compress their own KV (and own the index keys); every later
    /// compressing layer reads the most recent source's cache. Empty = each
    /// compressing layer owns its KV, as in DeepSeek-V4.
    #[serde(default)]
    pub kv_source_layer_ids: Vec<usize>,
    /// Layers that run the indexer; every later compressing layer reuses the
    /// most recent source's top-k selection.
    #[serde(default)]
    pub index_source_layer_ids: Vec<usize>,
    /// Index source whose scores pick candidate blocks that every later index
    /// source must select from (the first level of a two-level top-k).
    #[serde(default)]
    pub candidate_source_layer_id: Option<usize>,
    /// Blocks kept by the candidate pre-filter.
    #[serde(default)]
    pub candidate_topk_blocks: usize,
    /// Compressed positions per candidate block.
    #[serde(default)]
    pub candidate_block_size: usize,
    /// Decoder layers that add an Engram n-gram lookup into the residual
    /// stream (see `config/engram_dsv41.rs`). Empty = no Engram.
    #[serde(default)]
    pub engram_layer_ids: Vec<usize>,
    /// DeepSeek-V4.1: the compressed id of every token id, which the Engram
    /// tables are hashed over. It is derived from the tokenizer, so the
    /// server sets it before the model is built.
    #[serde(skip)]
    pub engram_token_map: Option<std::sync::Arc<Vec<u32>>>,
    /// The compressed id of the Engram pad token, beside `engram_token_map`.
    #[serde(skip)]
    pub engram_pad_id: u32,
    /// DeepSeek-V4.1: the rotary base of a layer that attends over its
    /// window only (HF `rope_theta`). `rope_theta` holds the compressing
    /// layers' base, HF `compress_rope_theta`.
    #[serde(default)]
    pub window_rope_theta: f64,
    /// Rows of each Engram layer's table, as published.
    #[serde(default)]
    pub engram_num_embeddings: Vec<u64>,
    #[serde(default)]
    pub engram_max_ngram_size: usize,
    /// Base the per-head prime search of the Engram tables starts above.
    #[serde(default)]
    pub engram_vocab_size: u64,
    #[serde(default)]
    pub engram_n_heads: usize,
    #[serde(default)]
    pub engram_head_dim: usize,
    /// Raw token whose compressed id fills n-gram slots with no history.
    #[serde(default)]
    pub engram_pad_token_id: u32,
    /// Size of the normalized token vocab the Engram hashes over.
    #[serde(default)]
    pub engram_compressed_vocab_size: u64,
    /// Routed experts in each DSpark draft stage (0 = same as the target).
    #[serde(default)]
    pub dspark_n_routed_experts: usize,
    /// Experts each draft token activates (0 = same as the target).
    #[serde(default)]
    pub dspark_num_experts_per_tok: usize,

    // ── YaRN RoPE scaling (Mistral Small 4) ──
    /// YaRN scaling factor (`yarn.factor`). 0.0 = YaRN disabled, use plain RoPE.
    #[serde(default)]
    pub yarn_factor: f32,
    /// YaRN low-rotation cutoff (`yarn.alpha` in Mistral params,
    /// `beta_slow` in HF transformers terminology).
    #[serde(default)]
    pub yarn_beta_slow: f32,
    /// YaRN high-rotation cutoff (`yarn.beta` in Mistral params,
    /// `beta_fast` in HF transformers terminology).
    #[serde(default)]
    pub yarn_beta_fast: f32,
    /// YaRN original context length used for the correction range
    /// (`yarn.original_max_position_embeddings`).
    #[serde(default)]
    pub yarn_original_max_position_embeddings: usize,
    /// Multiplier applied to both YaRN cosine and sine values. 1.0 means no
    /// attention-temperature scaling.
    #[serde(default = "default_one_f32")]
    pub yarn_attention_factor: f32,
    /// llama_4_scaling Q temperature beta (`llama_4_scaling.beta`).
    /// Q is multiplied by `1 + beta * log(1 + floor(pos / original_max_pos))`
    /// after RoPE. 0.0 = disabled. Mistral Small 4 uses 0.1.
    #[serde(default)]
    pub llama_4_scaling_beta: f32,
    /// llama_4_scaling original context length for the Q temperature scale.
    #[serde(default)]
    pub llama_4_scaling_original_max_position_embeddings: usize,

    // ── Vision (Qwen3-VL only) ──
    /// Vision encoder configuration parsed from `vision_config` in config.json.
    /// None for text-only models.
    #[serde(skip)]
    pub vision: Option<VisionConfig>,

    /// Advertised quantization format + algorithm + per-module ignore list.
    /// Populated from `config.json::quantization_config` or a sibling
    /// `hf_quant_config.json` at `parse_config` time. `None` for
    /// un-quantized BF16/FP16 checkpoints. Consumed by the `QuantFormat`
    /// dispatcher (`crates/spark-model/src/quant_format/`) to pick the
    /// correct on-disk loader without guessing from tensor names.
    #[serde(skip)]
    pub quantization_config: Option<QuantizationConfig>,

    /// Inkling 2 loop/attention numbers with no shared field (`inkling2_loop`
    /// only). `num_hidden_layers` counts unrolled visits; this holds the
    /// physical layout behind them.
    #[serde(skip)]
    pub inkling2: Option<Inkling2Config>,

    // ── Architecture flags (set by parse_config, not from JSON) ──
    /// Whether Q projection includes an output gate (Q+Gate interleaved, 2x q_dim).
    /// False for Qwen3-VL, Nemotron-H, Mistral (ungated Q).
    #[serde(skip)]
    pub attn_gated: bool,
    /// The GDN gated-norm's gate activation is SIGMOID rather than SiLU.
    ///
    /// The reference constructs its `RMSNormGated` with
    /// `activation = output_gate_type or hidden_act`, so on a checkpoint
    /// with `output_gate_type: "sigmoid"` (Qwen3.8-Flash-Next) BOTH the
    /// attention output gate and the GDN norm gate are sigmoid. Every other
    /// Qwen-family GDN model gates with SiLU. Found by the qwen4_exp phase-E
    /// bisect: recurrence proven correct, norm stage off at cos 0.81, and
    /// sigmoid closed it to 0.0.
    #[serde(default)]
    pub gdn_norm_sigmoid: bool,
    /// Whether config.json wraps the LLM config in a nested field (e.g., `text_config`).
    /// Determines weight prefix auto-detection behavior.
    #[serde(skip)]
    pub nested_config: bool,
    /// MRoPE (multi-modal rotary position embedding) section sizes in
    /// `[T, H, W]` order. `[0, 0, 0]` = scalar RoPE (default for Qwen3.5
    /// and earlier). Qwen3.6 uses `[11, 11, 10]`. Summed × 2 == rotary_dim.
    #[serde(skip)]
    pub mrope_section: [usize; 3],
    /// MRoPE channel layout: `true` = round-robin `[T H W T H W …]` (Qwen3.6),
    /// `false` = contiguous `[T…T | H…H | W…W]` (Qwen3-VL non-interleaved).
    /// Ignored when `mrope_section == [0, 0, 0]`.
    #[serde(skip)]
    pub mrope_interleaved: bool,

    // ── Weight key prefix (set by parser for conditional generation models) ──
    #[serde(skip)]
    pub weight_prefix: String,

    /// `--profile`: skip CUDA graphs, sync and time each layer.
    ///
    /// Carried here rather than through `ATLAS_PROFILE`, which `serve.rs` used
    /// to `set_var` at runtime under a `// SAFETY: called before any threads
    /// are spawned` comment that was **already false** — the tokio pool, the
    /// startup blocking thread, the signal listener, the TUI thread and the
    /// OOM watchdog all exist by then, and a concurrent `getenv` during
    /// `setenv` is UB. A field on the config the model already receives has
    /// none of that hazard.
    #[serde(skip)]
    pub profile: bool,

    // ── Expert Parallelism (set at runtime, not from config.json) ──
    #[serde(skip)]
    pub ep_rank: usize,
    #[serde(skip)]
    pub ep_world_size: usize,
    /// Expert TP (`ATLAS_GLM_EXPERT_TP=1`): every EP rank holds all routed
    /// experts, sliced like Megatron TP (gate/up rows and down columns
    /// `[r*I/ep, (r+1)*I/ep)`), so every rank reads the same bytes per step
    /// and the existing all-reduce sums the partial outputs.
    #[serde(skip)]
    pub expert_tp: bool,
    /// The mHC highway is stored BF16, not FP32 (GLM-5 under
    /// `ATLAS_GLM_HC_BF16=1`): the launcher copies the model's own answer
    /// (`spark_model::layers::ops::hc_bf16_for`) here so the buffer arena,
    /// which cannot see that policy, sizes `hc_streams` for the elements the
    /// kernels read. Left false, the arena keeps the FP32 size (never too
    /// small); the model build refuses an arena smaller than its highway.
    #[serde(skip)]
    pub hc_highway_bf16: bool,

    // ── Tensor Parallelism (set at runtime, not from config.json) ──
    /// TP rank within the TP sub-communicator. 0 if `tp_world_size==1`.
    #[serde(skip)]
    pub tp_rank: usize,
    /// Number of TP ranks. 1 = no TP. Composes with EP statically:
    /// attention/MLP weights are TP-sharded; MoE expert weights are EP-sharded.
    #[serde(skip)]
    pub tp_world_size: usize,

    // ── FP8 KV cache calibration (set at runtime from CLI) ──
    /// Number of warmup tokens for online FP8 KV scale calibration.
    /// 0 = disabled (use static scales from checkpoint or uncalibrated 1.0).
    #[serde(skip)]
    pub fp8_kv_calibration_tokens: usize,
    /// Headroom multiplier on the first-observe absmax when freezing the online
    /// FP8 KV scale (`--fp8-kv-headroom`, default 2.0). The first observe sees
    /// only the first prefill chunk, so the frozen scale covers headroom× its
    /// observed max — later tokens that grow don't clip, at <1 bit of precision.
    #[serde(skip)]
    pub fp8_kv_headroom: f32,

    // ── Gemma-4 specific ──
    /// Final logit softcapping: logits = cap * tanh(logits / cap).
    /// 0.0 = disabled (default for all models except Gemma-4 which uses 30.0).
    #[serde(skip)]
    pub final_logit_softcapping: f32,
    /// Multiplier applied to logits before the final softcap. Muse Glimmer
    /// uses this to keep the pre-softcap logits in a useful range.
    #[serde(default = "default_one_f32")]
    pub output_multiplier: f32,
    /// Whether the final norm weight is HF-vanilla (`x * w`) instead of the
    /// offset-from-1 convention (`x * (1 + w)`). Per-layer norms may use the
    /// other convention; this flag is only for the final norm.
    #[serde(skip)]
    pub final_norm_vanilla: bool,
    /// Q scaling applied after weightless Q/K RMSNorm (Muse Glimmer).
    #[serde(default = "default_one_f32")]
    pub qk_scale_factor: f32,
    /// Epsilon for post-attention/post-FFN norms when different from
    /// `rms_norm_eps`. Zero means use `rms_norm_eps`.
    #[serde(skip)]
    pub post_norm_eps: f64,
    /// Embedding scale factor: embeddings *= scale after lookup.
    /// 0.0 = disabled (default). Gemma models use sqrt(hidden_size).
    #[serde(skip)]
    pub embed_scale: f32,

    // ── MiniMax M2 specific ──
    /// MoE routing activation. "" = default softmax. "sigmoid" = DeepSeek-V3
    /// / MiniMax-M2 style: raw gate logits pass through sigmoid to produce
    /// per-expert scores in (0,1), independent (not normalized across
    /// experts). Top-k selection may use a bias term (see `moe_routing_bias`).
    #[serde(default)]
    pub scoring_func: String,
    /// If true, a per-expert `e_score_correction_bias` tensor is added to
    /// routing scores *for top-k selection only* (not dispatch weighting).
    /// This is the DeepSeek-V3 loss-free balancing trick. The bias tensor
    /// itself lives in the checkpoint (typically one `[num_experts]` vector
    /// per MoE layer).
    #[serde(default)]
    pub use_routing_bias: bool,
    /// The MoE router's logits stay FP32 into top-k (`moe_router_dtype:
    /// "float32"`, GLM-5): BF16 operands, FP32 accumulation and an unrounded
    /// FP32 logit, as the reference's `GateLinear(out_dtype=float32)`.
    /// False: the router stores BF16 logits.
    #[serde(default)]
    pub router_logits_f32: bool,
    /// QK normalization granularity. "" = none (Qwen3-Next default).
    /// "per_layer" = each attention layer has its own learned q_layernorm /
    /// k_layernorm weight of shape `[head_dim]`, applied after Q/K projection
    /// and before RoPE (MiniMax M2).
    #[serde(default)]
    pub qk_norm_type: String,
    /// Number of sequential MTP draft modules. 0 = no MTP. 1 = existing
    /// Atlas MTP path (Qwen3.5). 3 = MiniMax M2 (each module is a single
    /// transformer layer that predicts one future token).
    #[serde(default)]
    pub num_mtp_modules: usize,
    /// Transformer layers per MTP module. 1 for MiniMax M2 (3 modules × 1
    /// layer = 3 future-token predictors).
    #[serde(default)]
    pub mtp_transformer_layers: usize,
    /// Explicit rotary dimension from config (bypasses partial_rotary_factor
    /// computation). MiniMax M2 ships `rotary_dim: 64` while head_dim=128,
    /// so the rotary factor is 0.5 — we honor the explicit int value when
    /// present for byte-exact rope dim.
    #[serde(default)]
    pub rotary_dim: usize,

    /// Target-model layer indices to capture intermediate hidden states from
    /// for DFlash speculative decoding. Sourced from the drafter's
    /// `dflash_config.target_layer_ids` (e.g., `[1, 10, 19, 28, 37]` for
    /// Qwen3.6-35B-A3B-DFlash). Empty when DFlash is disabled — its presence
    /// gates `TransformerModel::dflash_hidden_save` allocation and the
    /// per-layer capture hooks. Order matters: shallow-to-deep concatenation
    /// is what the drafter's `fc` projection expects.
    #[serde(default)]
    pub dflash_capture_layers: Vec<usize>,

    /// Prompt positions a bidirectional DFlash drafter's context window keeps
    /// (the served window, capped at `max_seq_len`); `None` when DFlash is
    /// off or its window is not that (a causal head). Every rank sets it from
    /// the same arguments, so it can gate decisions both ranks must agree on
    /// (sequence-parallel prefill keeps the window on rank 0).
    #[serde(default)]
    pub dflash_ctx_window: Option<usize>,

    /// LoRA adapter rank ceiling (`--max-lora-rank`). `0` = LoRA disabled.
    /// Set programmatically before model build (never parsed from the HF
    /// `config.json`); the only consumer is `BufferSizes`, which sizes the
    /// adapter delta scratch from it. `adapter_*` naming avoids the MLA
    /// `*lora_rank` collision (`config.rs:182-207`).
    #[serde(default)]
    pub adapter_max_rank: usize,

    // The LongCat trio (`ngram_vocab_size_ratio` / `emb_neighbor_num` /
    // `emb_split_num`) is declared above, in the n-gram embeddings section.
    // It travels together: all three present enables the path, all three
    // absent disables it, and any partial subset is a malformed checkpoint
    // that `validate_ngram_trio` refuses rather than half-configuring.

    // ── N-gram hashed embeddings, `qwen4_exp` flavour ──
    // A DIFFERENT mechanism from the LongCat trio above, not a re-spelling of
    // it (see `config/ngram_qwen4exp.rs`). `ple_layer_ids` is the gate: empty
    // means the checkpoint declares no PLE / n-gram path, which is every other
    // family. Ids here are ONE-INDEXED decoder layers, as HF writes them --
    // `[2]` is decoder layer 1, and the published Qwen3.8-Flash-Next-FP8
    // checkpoint stores that tower under `layers.1.ple.*`.
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// Width of the concatenated n-gram embedding a PLE layer injects.
    #[serde(default)]
    pub ple_embed_dim: usize,
    /// Largest n-gram size N; shifts of `0..N` tokens feed the XOR mix.
    #[serde(default)]
    pub ngram_size: usize,
    /// Hash heads K per n-gram size, giving `K * (N-1)` heads in total.
    #[serde(default)]
    pub heads_per_ngram: usize,
    /// Each head's table holds the next consecutive PRIME above this base.
    ///
    /// The `qwen4_exp` form of the size LongCat expresses as a ratio: LongCat
    /// says "ratio x vocab_size rows per table", Qwen says "20,000,000 rows
    /// per head" outright. MUTUALLY EXCLUSIVE with `ngram_vocab_size_ratio` —
    /// whichever the checkpoint declares wins. The authoritative per-head
    /// sizes and offsets also ship as I64 tensors (`ngram_heads_vocab_sizes`
    /// / `ngram_heads_offsets`); `ngram_qwen4exp.rs` DERIVES them from this
    /// base and asserts equality with the shipped buffers, so a checkpoint
    /// that disagrees with its own config fails loudly instead of hashing
    /// every token to an unrelated row. 0 = not a base-form checkpoint.
    #[serde(default)]
    pub ngram_vocab_size_base: u64,
    /// The concatenated table is padded up to a multiple of this so the
    /// checkpoint's `split_ngram_parts` shards divide it evenly.
    #[serde(default)]
    pub make_ngram_vocab_size_divisible_by: u64,
    /// Number of tensors the concatenated table is sharded across on disk.
    /// Storage layout only -- it does not enter the id arithmetic.
    #[serde(default)]
    pub split_ngram_parts: usize,
    /// Number of hyper-connection residual streams (`hc_count`). The block
    /// input is `hc_count * hidden_size` wide -- the published checkpoint's
    /// hyper-connection tensors are all 10240 = 4 x 2560.
    ///
    /// DISTINCT from `hc_mult`, which is DeepSeek-V4's Sinkhorn-normalised mHC.
    /// Same idea, different formulation: this one is a low-rank sigmoid gate.
    /// Sharing the field would silently route one model's weights through the
    /// other's mixing.
    #[serde(default)]
    pub hc_count: usize,

    // ── qwen4_exp sparse-attention indexer ──
    // Distinct from the DeepSeek-V4 `index_*` fields above for the same reason
    // hc_count is distinct from hc_mult: related concept, unestablished mapping.
    /// Indexer query heads (`indexer_n_heads`).
    #[serde(default)]
    pub indexer_n_heads: usize,
    /// Indexer key/value heads (`indexer_kv_heads`).
    #[serde(default)]
    pub indexer_kv_heads: usize,
    /// Per-head indexer dimension (`indexer_head_dim`).
    #[serde(default)]
    pub indexer_head_dim: usize,
    /// Maximum history positions the indexer keeps per query (`indexer_budget`).
    #[serde(default)]
    pub indexer_budget: usize,
    /// History compression stride for the indexer (`indexer_compress_ratio`).
    #[serde(default)]
    pub indexer_compress_ratio: usize,
    /// PLE causal-conv kernel width (`ple_conv_kernel_size`).
    #[serde(default)]
    pub ple_conv_kernel_size: usize,
    /// Activation on the gated-delta-net output gate: `"silu"` or `"sigmoid"`.
    ///
    /// Empty means the family default. Atlas's existing GDN hardcodes SiLU,
    /// which is right for Qwen3.5/3.6; `qwen4_exp` declares **sigmoid**, and
    /// the two differ most exactly where the gate is doing its job. HF refuses
    /// anything but these two, so a value outside them is a malformed config
    /// rather than a knob.
    #[serde(default)]
    pub output_gate_type: String,
    /// Seed for the SplitMix64 multiplier draw.
    ///
    /// Defaulted rather than zero-defaulted, and this is load-bearing: the
    /// published Qwen3.8-Flash-Next-FP8 `config.json` OMITS `seed`, so a
    /// zero default would silently draw the wrong multipliers and hash every
    /// token to an unrelated row. 1234 is HF's documented default.
    #[serde(default = "default_ngram_seed", rename = "seed")]
    pub ngram_seed: u64,
}

/// HF `Qwen4ExpTextConfig.seed` default. See [`ModelConfig::ngram_seed`].
fn default_ngram_seed() -> u64 {
    1234
}

/// Advertised weight-quantization layout, as declared in the HF
/// `config.json`'s `quantization_config` block (or a sibling
/// `hf_quant_config.json`). This is the authoritative signal for
/// format dispatch — the `QuantFormat` trait prefers this over
/// tensor-name sniffing, matching the dispatch model used by vLLM /
/// TensorRT-LLM / SGLang.
///
/// `quant_method` is the serialization scheme:
///   * `"compressed-tensors"` — Neural Magic / llm-compressor. Uses
///     `weight_packed` + `weight_global_scale` + `input_global_scale`.
///     Commonly paired with `format = "nvfp4-pack-quantized"` or
///     `"float-quantized"`.
///   * `"modelopt"` — NVIDIA TensorRT ModelOpt. Uses `weight` (as the
///     packed FP4 payload when `quant_algo == "NVFP4"`) + `weight_scale`
///     + `weight_scale_2` + `input_scale`.
///   * `"fp8"` — native FP8 block-scaled (e.g. `Qwen/Qwen3.5-35B-A3B-FP8`)
///     with `weight_scale_inv` sibling tensors.
///
/// `ignore_modules` holds the already-expanded list of module-path
/// patterns that should be loaded as dense BF16 rather than quantized.
/// Patterns use HF glob semantics (`*` matches any non-`.` sub-path).
#[derive(Debug, Clone)]
pub struct QuantizationConfig {
    /// Raw `quant_method` string from the config. Stable values:
    /// `"compressed-tensors"`, `"modelopt"`, `"fp8"`.
    pub quant_method: String,
    /// ModelOpt-specific algorithm label: `"NVFP4"`, `"FP8"`, …
    /// Empty string for schemes that don't declare one (e.g. plain FP8).
    pub quant_algo: String,
    /// Optional `format` string (compressed-tensors uses this for
    /// `"nvfp4-pack-quantized"` and friends).
    pub format: String,
    /// Module-path globs that should stay BF16 (the "ignore list" in
    /// ModelOpt terminology; `targets`/`exclude_modules` in compressed-
    /// tensors). Example entries: `"lm_head"`,
    /// `"model.layers.*.self_attn*"`.
    pub ignore_modules: Vec<String>,
    /// Block-quantization tile, e.g. `[128, 128]`. Empty for schemes that
    /// scale per tensor or per row. When present, a quantized `[rows, cols]`
    /// weight carries a `[ceil(rows/b0), ceil(cols/b1)]` scale sibling.
    pub weight_block_size: Vec<usize>,
    /// NVFP4 scaling group along the input dimension (ModelOpt `group_size`,
    /// typically 16). `0` when the scheme does not group.
    pub group_size: usize,
    /// Per-module scheme map from a ModelOpt `MIXED_PRECISION` dump's
    /// `quantized_layers` object — e.g.
    /// `"model.language_model.layers.3.mlp.experts": {"quant_algo":"NVFP4","group_size":16}`.
    /// Empty for uniform checkpoints (RadixArk's `quant_algo: "NVFP4"` has no
    /// map). This is what distinguishes the nvidia Flash-Next pack: 48 routed-
    /// expert layers at NVFP4, one FP8 PLE table, one FP8_PB_WO MTP block.
    pub quantized_layers: std::collections::BTreeMap<String, QuantLayerSpec>,
    /// EXL3-only fields, populated when `quant_method == "exl3"` (see
    /// `parsers/exl3.rs`). `None` for every other scheme; `Some(Err(msg))`
    /// when an exl3 block is missing/mistyping a required field — the error
    /// surfaces at the first consumer (`QuantizationConfig::exl3_config`),
    /// because this parser has no error channel of its own.
    pub exl3: Option<Result<Exl3QuantConfig, String>>,
}

/// One `quantized_layers` entry: the algorithm applied to that module path
/// (`"NVFP4"`, `"MXFP8"`, `"W4A16_NVFP4"`, `"FP8_PB_WO"`, …) plus its scaling
/// group when given.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantLayerSpec {
    pub quant_algo: String,
    pub group_size: usize,
    /// How the block scales are STORED, when not plainly: `"csf"` means each
    /// `weight_scale` ships as a compressed `nvfp4_csf_fixed` +
    /// `nvfp4_csf_exceptions` pair (nvidia Qwen FP4-Local's routed experts);
    /// `"csf_32x2_v1"` as five `csf32_{bases,codes,page_bases,offsets,
    /// exceptions}` components (nvidia GLM-5.3-Flash-FP4-Local's). The
    /// safetensors loaders decode both at upload regardless of this field
    /// (`spark_runtime::weights::nvfp4_csf`, `nvfp4_csf32`); it is read to
    /// REPORT the format. `None` for plain row scales.
    pub weight_scale_encoding: Option<String>,
    /// Per-module block-quant tile, e.g. `[1, 32]` (MXFP8's 1×32 group,
    /// spelled as a tile) or `[128, 128]` (FP8_PB_WO). Empty when absent.
    pub weight_block_size: Vec<usize>,
}

/// Whether a ModelOpt `quant_algo` label means NVFP4-packed weights.
///
/// NVIDIA's packs use both `"NVFP4"` (Qwen3.8-27B, Flash-Next) and the
/// per-layer `"W4A16_NVFP4"` label (Qwen3.6-35B-A3B, Nemotron-3.5-Lightning —
/// same scheme: BF16 activations over NVFP4 weights, which is exactly Atlas's
/// W4A16 NVFP4 path). Case-insensitive; `"NVFP4"` itself or any
/// `"*_NVFP4"` suffix qualifies. FP8 labels (`"FP8"`, `"FP8_PB_WO"`,
/// `"FP8_BLOCK_SCALES"`) do NOT — FP8 payloads are a different dtype.
pub fn is_nvfp4_quant_algo(algo: &str) -> bool {
    let a = algo.trim();
    a.eq_ignore_ascii_case("NVFP4") || a.to_ascii_uppercase().ends_with("_NVFP4")
}

pub(crate) fn default_one() -> usize {
    1
}
pub(crate) fn default_one_f64() -> f64 {
    1.0
}
pub(crate) fn default_one_f32() -> f32 {
    1.0
}
pub(crate) fn default_rope_theta() -> f64 {
    10000.0
}
pub(crate) fn default_rms_eps() -> f64 {
    1e-6
}
pub(crate) fn default_partial_rotary() -> f64 {
    1.0
}
pub(crate) fn default_conv_kernel() -> usize {
    4
}

mod dispatch;
mod dispatch_nemotron;
mod engram_dsv41;
mod factory;
mod gguf;
mod methods;
mod ngram;
mod ngram_qwen4exp;
mod parsers;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_glm5_next;
mod vision;

pub use dispatch::parse_config;
pub use engram_dsv41::DeepseekV41Engram;
pub use gguf::{GgufConfigInputs, GgufMeta, config_from_gguf};
pub use ngram::{NgramDims, ngram_ids, shift_right_ignore_eos, shift_right_ignore_eos_fill};
pub use ngram_qwen4exp::Qwen4ExpNgram;
pub use parsers::{
    Exl3QuantConfig, Inkling2Config, PEFT_SUPPORTED_TARGET_MODULES, PeftAdapterConfig,
    RICURSIVE_FFN_CLAMP, parse_mistral_params, parse_peft_adapter_config,
    parse_quantization_config,
};
pub use parsers::{INKLING2_IMAGE_TOKEN, INKLING2_IMAGE_TOKEN_ID, MINICPMV_MAX_SLICE_NUMS};
pub(crate) use parsers::{
    apply_minicpmv, parse_bailing_moe_v3_vl, parse_deepseek_v4, parse_deepseek_v41,
    parse_gemma4_params, parse_glm5_next, parse_glm5_vision_config, parse_inkling2_loop,
    parse_laguna, parse_longcat_ngram, parse_minimax_m2, parse_muse_glimmer, parse_qwen4_exp,
    parse_ricursive, parse_step3p7, parse_vision_config,
};
pub use vision::{
    MiniCpmVisionConfig, OmniVisionConfig, PixelBounds, VisionConfig, VisionTokenBudgets,
};

pub(crate) fn finalize_config(config: &mut ModelConfig, raw: &serde_json::Value) -> Result<()> {
    if config.quantization_config.is_none() {
        config.quantization_config = parse_quantization_config(raw);
    }
    validate_config(config)
}

/// Post-parse validation for ModelConfig.
/// Checks layer_types length matches num_hidden_layers and SSM field consistency.
pub(crate) fn validate_config(config: &ModelConfig) -> Result<()> {
    if !config.layer_types.is_empty() && config.layer_types.len() != config.num_hidden_layers {
        anyhow::bail!(
            "layer_types length ({}) doesn't match num_hidden_layers ({}) in config.json",
            config.layer_types.len(),
            config.num_hidden_layers,
        );
    }

    if !config.num_attention_heads_per_layer.is_empty()
        && config.num_attention_heads_per_layer.len() != config.num_hidden_layers
    {
        anyhow::bail!(
            "num_attention_heads_per_layer length ({}) doesn't match num_hidden_layers ({}) in config.json",
            config.num_attention_heads_per_layer.len(),
            config.num_hidden_layers,
        );
    }

    let has_ssm =
        config.layer_types.contains(&LayerType::LinearAttention) || config.linear_num_key_heads > 0;
    if has_ssm && config.linear_num_key_heads == 0 && config.mamba_num_heads == 0 {
        anyhow::bail!(
            "SSM model detected but linear_num_key_heads is 0 in config.json. \
             This field is required for SSM/GDN layer initialization."
        );
    }

    if config.mamba_num_heads > 0 {
        if config.mamba_head_dim == 0 {
            anyhow::bail!("mamba_head_dim must be greater than zero");
        }
        if config.ssm_state_size == 0 {
            anyhow::bail!("ssm_state_size must be greater than zero");
        }
        if config.n_groups == 0 {
            anyhow::bail!("n_groups must be greater than zero");
        }
        if !config.mamba2_d_inner().is_multiple_of(config.n_groups) {
            anyhow::bail!("mamba_num_heads * mamba_head_dim must be divisible by n_groups");
        }
    }

    Ok(())
}

mod hy4;
pub use hy4::{Hy4Attention, Hy4Config, Hy4Mlp, Hy4Rope, Hy4Ropes};
