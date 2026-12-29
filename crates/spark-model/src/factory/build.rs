// SPDX-License-Identifier: AGPL-3.0-only

//! `build_model` — entry point that wires up the configured loader,
//! buffers, KV cache, and (optional) DFlash drafter into a `TransformerModel`.

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
use spark_runtime::prefix_cache::PrefixCache;
use spark_runtime::weights::WeightStore;

use super::dspark_admission;
use super::loader_for_config;
use super::m2_setup::maybe_run_minimax_m2_moe_transpose;
use super::{DflashBuildArgs, LoraBuildArgs, admit_lightning_dspark_product_build};
use crate::layers::MtpQuantization;
use crate::layers::dflash_head::{
    DsparkStartupExecution, FirstAppend, LightningDsparkRuntimeToggles,
};
use crate::model::TransformerModel;
use crate::traits::Model;
use crate::weight_loader::load_dflash_weights;

mod dflash_reserve;
mod glm;
mod kv_budget;
mod kv_carveout;
mod kv_nvme;
mod kv_summary;
mod kv_window;

pub(crate) use kv_nvme::usable_disk_dir;

pub fn build_model(
    mut config: ModelConfig,
    // BY VALUE. Every reader below still takes `&WeightStore` — the change is
    // only in who OWNS it. The store is the one structure that knows every
    // weight pointer, and it used to be a local in `startup()` that was dropped
    // once the layers had copied pointers out of it: the memory stayed live
    // with nothing able to free it. The model owns it now, so `teardown` can.
    store: WeightStore,
    gpu: Box<dyn GpuBackend>,
    max_batch_tokens: usize,
    kv_block_size: usize,
    max_seq_len: usize,
    max_batch_size: usize,
    mtp_quant: MtpQuantization,
    use_speculative: bool,
    prefix_cache: Box<dyn PrefixCache>,
    mtp_vocab_size: u32,
    comm: Option<std::sync::Arc<dyn spark_comm::CommBackend>>,
    self_speculative: bool,
    num_drafts: usize,
    kv_dtype: KvCacheDtype,
    inference_reserve: usize,
    gpu_memory_utilization: f64,
    ssm_cache_slots: usize,
    layer_dtypes: Vec<KvCacheDtype>,
    ssm_checkpoint_interval: usize,
    // Phase 6.1.f: per-sequence HBM cache cap. `Some(N)` enables
    // `--high-speed-swap` HBM-shrink behavior. `None` preserves the
    // pre-Phase-6 unbounded behavior.
    hss_cache_blocks_per_seq: Option<u32>,
    // DFlash speculative-decoding pairing. `None` = no DFlash; existing
    // MTP / no-spec paths unchanged.
    dflash_args: Option<DflashBuildArgs<'_>>,
    // Startup-static LoRA adapter (`--lora-adapter`). `None` = base-only.
    lora_args: Option<LoraBuildArgs<'_>>,
    // NLLB / M2M-100 translation language pair (tokenizer-resolved
    // `(src_lang_id, tgt_lang_id)`), resolved server-side. `None` for all other
    // model types.
    nllb_lang: Option<(u32, u32)>,
    // NLLB / M2M-100 PEFT LoRA adapter directory (`--lora-adapter` for an
    // encoder-decoder checkpoint). `None` = base model.
    nllb_lora_dir: Option<std::path::PathBuf>,
) -> Result<Box<dyn Model>> {
    if config.model_type == "hy_v4_flash" {
        anyhow::ensure!(
            dflash_args.is_none()
                && lora_args.is_none()
                && config.vision.is_none()
                && config.lm_head_bf16_override.is_none()
                && !config.lm_head_fp8
                && kv_dtype == KvCacheDtype::Bf16
                && layer_dtypes.iter().all(|d| *d == KvCacheDtype::Bf16),
            "Hy4 requires eager text-only, BF16 latent cache and FP32-accumulating LM head; vision/LoRA/mixed cache dtypes/head overrides unsupported"
        );
        let mut model = crate::model::hy4::Hy4Model::new(
            config,
            store,
            gpu,
            comm,
            max_seq_len,
            kv_block_size,
            max_batch_size,
        )?;
        if use_speculative {
            model.enable_dfly()?;
        }
        if prefix_cache.is_active() {
            model.enable_prefix_caching()?;
        }
        return Ok(Box::new(model));
    }
    crate::weight_loader::qwen4_exp::mode::validate(
        &config,
        use_speculative,
        self_speculative || dflash_args.is_some(),
    )?;
    super::glm_sparse_decode::initialize(
        gpu.as_ref(),
        super::glm_sparse_decode::BuildPolicy {
            config: &config,
            self_speculative,
            context: super::glm_sparse_decode::repair_context(max_seq_len),
            block_size: kv_block_size,
            kv_dtype,
            layer_dtypes: &layer_dtypes,
            dflash: dflash_args.is_some() && lora_args.is_none(),
        },
    )?;
    // Validate and load Atlas's sparse CUDA modules before the KV free-memory
    // snapshot so code residency is included in the model's memory budget.
    crate::layers::ops::initialize_glm_sparse_native(
        &config,
        max_batch_tokens,
        max_seq_len,
        kv_block_size,
        max_batch_size,
        kv_dtype,
        &layer_dtypes,
    )?;
    crate::layers::ops::preload_glm_sparse_native(gpu.as_ref(), config.num_attention_heads)?;
    crate::layers::ops::initialize_glm_sparse_prefill_pipe(gpu.as_ref(), &config)?;
    crate::layers::ops::initialize_glm_kv_canonical(gpu.as_ref(), &config, kv_dtype)?;
    crate::layers::ops::initialize_glm_mla_fuse(gpu.as_ref(), &config)?;
    // NLLB / M2M-100 is an encoder-decoder model that cannot be represented by
    // the decoder-only TransformerModel stack. Serve it with the dedicated
    // `NllbGpuModel`, which reads its weights from the standard `store` — this
    // returns BEFORE `loader_for_config`, so the decoder-only weight loader
    // (and its fail-fast) never runs on this path.
    #[cfg(feature = "cuda")]
    if matches!(config.model_type.as_str(), "m2m_100" | "nllb") {
        let (src, tgt) = nllb_lang.ok_or_else(|| {
            anyhow::anyhow!(
                "NLLB serving requires --src-lang and --tgt-lang (translation language pair)"
            )
        })?;
        let lang = crate::model::nllb::NllbLang {
            src_lang_id: src,
            tgt_lang_id: tgt,
            decoder_start_id: config.eos_token_id,
            eos_id: config.eos_token_id,
            pad_id: 1,
        };
        let model = crate::model::nllb::NllbGpuModel::new(
            &config,
            &store,
            gpu,
            lang,
            max_seq_len,
            max_batch_size,
            nllb_lora_dir.as_deref(),
        )?;
        return Ok(Box::new(model));
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (nllb_lang, nllb_lora_dir);

    // Strict product toggle parsing runs only when the drafter declares the
    // exact Lightning architecture; generic DFlash never sees product-only
    // errors and later takes the lenient one-shot startup parse.
    let lightning_dspark_policy = match dflash_args.as_ref() {
        Some(args) if dspark_admission::declares_exact_lightning(args) => {
            admit_lightning_dspark_product_build(
                args,
                &config,
                num_drafts,
                kv_block_size,
                kv_dtype,
                LightningDsparkRuntimeToggles::from_env()?,
            )?
        }
        _ => None,
    };
    let lightning_dspark_admitted = lightning_dspark_policy.is_some();

    // ── Step 1: Select weight loader (only model-specific dispatch) ──
    let loader = loader_for_config(&config)?;

    // An EXL3 checkpoint must never reach the variant-based loaders below
    // (`detect_nvfp4_variant` / `WeightFormat::detect` would guess BF16).
    // `ensure_not_exl3` accepts qwen4_exp and refuses the other model types;
    // the materialization below is what makes an accepted EXL3 checkpoint
    // readable by them.
    crate::quant_format::ensure_not_exl3(&config, "build_model")?;

    // EXL3: dense linears become BF16 `.weight` tensors here. Routed and
    // shared experts stay packed Exl3Weight (no NVFP4 requant).
    let mut store = store;
    if config
        .quantization_config
        .as_ref()
        .is_some_and(|qc| qc.is_exl3())
    {
        crate::weight_map::exl3::exl3_materialize_dense(&mut store, gpu.as_ref())?;
        config.attn_proj_bf16 = true;
    }
    // FP4-Local: CSF expert scales and MXFP8 / vision-NVFP4 projections become
    // the plain NVFP4 / BF16 layout the loaders below read. No-op otherwise.
    crate::weight_map::modelopt_local::materialize(&mut store, &config, gpu.as_ref())?;

    // ── LoRA adapter load (pre-arena, pre-KV-sizing) ──
    // MUST run before `BufferArena::new` and the `gpu.free_memory()`
    // snapshot below: the pool allocation then lands in `used_so_far`, so
    // the KV-cache budget shrinks automatically (positional budgeting —
    // no arithmetic edit needed). Do NOT move this later. Setting
    // `config.adapter_max_rank` here also lets `BufferSizes` size the
    // lora_xa/lora_delta/lora_hact scratch.
    let lora_weights: Option<crate::lora::LoraWeights> = if let Some(ref la) = lora_args {
        config.adapter_max_rank = la.max_lora_rank;
        loader.load_lora_adapters(
            &la.adapters,
            &config,
            gpu.as_ref(),
            la.max_loras,
            la.max_lora_rank,
        )?
    } else {
        None
    };

    // Pre-construction: when DFlash is active, populate the target's
    // capture-layer indices from the drafter's `dflash_config.target_layer_ids`
    // so `TransformerModel::new` allocates the 5×hidden_size capture buffer.
    //
    // The drafter's `target_layer_ids` are used DIRECTLY as Atlas capture
    // indices. An earlier implementation subtracted 1 from each id on HF
    // `output_hidden_states` reasoning; measurement on the z-lab drafters
    // shows that adjustment feeds the drafter hidden states one layer early
    // on every capture layer and costs ~1 full accepted row per step (27B
    // dense MinHeap: mean accept 6.61 direct vs 5.56 shifted; the 2026-07-19
    // 35B accept hunt found the same).
    if let Some(ref args) = dflash_args
        && let Some(ref sub) = args.drafter_config.dflash_config
    {
        config.dflash_capture_layers = sub.target_layer_ids.clone();
        // Inkling 2 drafter taps name visit INPUTS (tap t = what enters visit
        // t; t = visit count = the final-norm output), for the bundled DSpark
        // and for DFlash2 drafters alike. Atlas captures after a layer, so tap
        // t is visit t - 1's output; the drafter applies the final norm to the
        // last tap itself (`dflash_head/inkling.rs`, `dflash_head/inkling_taps.rs`).
        let inkling_dflash2 =
            config.model_type == "inkling2_loop" && args.drafter_config.is_dflash2();
        if args.drafter_config.is_inkling2_dspark() || inkling_dflash2 {
            anyhow::ensure!(
                config.model_type == "inkling2_loop"
                    && sub
                        .target_layer_ids
                        .iter()
                        .all(|&t| (1..=config.num_hidden_layers).contains(&t))
                    && (!inkling_dflash2
                        || sub.target_layer_ids.last() == Some(&config.num_hidden_layers)),
                "Inkling 2 drafter taps {:?} need an Inkling 2 target of {} visits{}",
                sub.target_layer_ids,
                config.num_hidden_layers,
                if inkling_dflash2 {
                    ", the last the final-norm output"
                } else {
                    ""
                }
            );
            config.dflash_capture_layers = sub.target_layer_ids.iter().map(|&t| t - 1).collect();
        }
        // `--draft-model-alt`: one capture covers both drafters' layers.
        if let Some(alt) = args
            .alt
            .as_ref()
            .and_then(|(_, c)| c.dflash_config.as_ref())
        {
            config.dflash_capture_layers = crate::layers::dflash_head::dual::union_layers(
                &sub.target_layer_ids,
                &alt.target_layer_ids,
            );
        }
        // The window a bidirectional head keeps (`ctx_window_len`): the served
        // one (Lightning admission's, else the caller's) capped at max_seq_len.
        let served = lightning_dspark_policy
            .as_ref()
            .map(|policy| policy.profile().attention.swa_window)
            .or(args.window_size);
        config.dflash_ctx_window = (!args.drafter_config.query_causal())
            .then(|| served.unwrap_or(max_seq_len).min(max_seq_len));
        tracing::info!(
            "DFlash: target layer capture indices = {:?} (drafter target_layer_ids, used directly)",
            config.dflash_capture_layers,
        );
    }

    // ── Step 2: Load weights (model-agnostic from here) ──
    let attn_layer_dtypes: Vec<KvCacheDtype> = if layer_dtypes.is_empty() {
        vec![kv_dtype; config.num_attention_layers()]
    } else {
        layer_dtypes.clone()
    };

    // Populate per-layer KV dims for heterogeneous-attention models (Gemma-4).
    // Homogeneous models return an empty Vec which the KV cache treats as
    // "use global num_kv_heads/head_dim for all layers" (backward compatible).
    config.kv_layer_dims = loader.kv_layer_dims(&config);

    let shared_cache_reserve = crate::layers::moe::validate_shared_fp8_cache_factory_reserve(
        &config,
        gpu.as_ref(),
        max_batch_tokens,
        max_seq_len,
        kv_block_size,
        max_batch_size,
        inference_reserve,
        true,
    )?;
    // Attribute the memory the BUILD spends, not just the shards.
    //
    // Weight upload reports itself per shard, and the buffer arena reports its
    // own total, but everything between — per-layer construction, runtime
    // requantization, derived weights — was invisible. On qwen4_exp that gap
    // is ~8.5 GB: shards end at 85.2 GB and the KV budget sees 94.7 GB
    // pre-KV, of which the arena (872 MB) and the GDN prefill scratch (88 MB)
    // explain under a gigabyte. Without these three lines the only way to
    // find the rest is to guess.
    let free_before_layers = gpu.free_memory().unwrap_or(0);
    let mut layers = loader.load_layers(&store, &config, gpu.as_ref(), &attn_layer_dtypes)?;
    loader.attach_layer_buffers(
        &mut layers,
        &config,
        gpu.as_ref(),
        max_batch_tokens,
        max_batch_size,
    )?;
    let free_after_layers = gpu.free_memory().unwrap_or(0);
    tracing::info!(
        "Layer construction: {:.2} GB consumed ({:.2} GB free -> {:.2} GB free) \
         across {} layers, {:.1} MB/layer average",
        (free_before_layers.saturating_sub(free_after_layers)) as f64 / 1e9,
        free_before_layers as f64 / 1e9,
        free_after_layers as f64 / 1e9,
        config.num_hidden_layers,
        (free_before_layers.saturating_sub(free_after_layers)) as f64
            / 1e6
            / config.num_hidden_layers.max(1) as f64,
    );
    let embed = loader.load_embedding(&store, &config, gpu.as_ref())?;
    // n-gram fused embedding (LongCat family; None everywhere else). Built
    // before `config` is moved into the model. Staged for `max_batch_tokens`
    // because that is exactly the widest embed the arena can be handed.
    let ngram_embed =
        loader.load_ngram_embedding(&store, &config, gpu.as_ref(), max_batch_tokens)?;
    let final_norm = loader.load_final_norm(&store, &config, gpu.as_ref())?;
    let lm_head = loader.load_lm_head(&store, &config, gpu.as_ref())?;
    let mtp_weights = loader.load_mtp_weights_multi(&store, &config, gpu.as_ref())?;

    // GLM's appended predictor is a native full-rank module, not the generic
    // MTP weight bundle.  Validate the rank-symmetric capability before any
    // rank-0-only body construction, then load its body only on rank 0.
    // `native_glm_mtp` remains true on worker ranks so SsmPools and the model
    // scheduler reserve the same hidden/rollback capacity on every rank.
    // `use_speculative` also covers DFlash at the server boundary.  Native
    // GLM MTP is a separate lane: never load its rank-0 body for a DFlash
    // request (where the appended tensors may intentionally be absent), nor
    // for self/n-gram speculation that uses a different proposer contract.
    let native_glm_requested =
        glm::native_mtp_requested(use_speculative, dflash_args.is_some(), self_speculative);
    let native_glm_mtp =
        glm::native_mtp_capability(&config, &store, native_glm_requested, mtp_vocab_size)?;
    if crate::weight_loader::glm5_mode::strict_native_mtp() {
        anyhow::ensure!(
            native_glm_mtp
                && matches!(
                    crate::weight_loader::glm5_mode::selected()?,
                    Some(crate::weight_loader::glm5_mode::ServingMode::Strict)
                )
                && (1..=4).contains(&max_batch_size)
                && max_seq_len <= config.max_position_embeddings,
            "strict native MTP requires GLM TP2/TP4 native MTP, C1..C4 and the checkpoint context limit"
        );
    }
    if native_glm_mtp {
        glm::ensure_native_mtp_target_prerequisites(&config)?;
    }
    let glm5_mtp_module = if native_glm_mtp && config.tp_rank == 0 && config.ep_rank == 0 {
        crate::weight_loader::glm5::load_glm5_mtp_module(&store, &config, gpu.as_ref())?
            .ok_or_else(|| {
                anyhow::anyhow!("GLM-5 native MTP was advertised but no module was loaded")
            })
            .map(Some)?
    } else {
        None
    };

    // DeepSeek-V4 ships an architecturally distinct MTP module (MLA + mHC), not
    // the Qwen-shaped `MtpWeights`. Load it via the V4-specific path and keep it
    // — the `DeepseekV4MtpHead` proposer is built from it after the model is
    // constructed (it needs the resolved draft NVFP4 LM head + the model's
    // owned GPU backend) and installed via `set_dflash_proposer`. Only built
    // when `--speculative` is set; otherwise the module is loaded for
    // verification then dropped.
    // Only rank 0 runs the MTP draft (no-EP, all experts local). Skip loading it
    // on the worker ranks — they never call propose(), so it would be dead weight.
    let mut ling_mtp = if config.model_type == "bailing_moe_v3_vl"
        && use_speculative
        && !self_speculative
        && dflash_args.is_none()
    {
        anyhow::ensure!(
            (1..=3).contains(&num_drafts),
            "Ling native MTP verifies 1..=3 drafts per step, got {num_drafts}"
        );
        Some(crate::layers::ling_mtp::LingMtp::load(
            &store,
            &config,
            gpu.as_ref(),
            embed,
            lm_head,
            max_seq_len,
            max_batch_size,
        )?)
    } else {
        None
    };
    let v4_mtp_module =
        if config.model_type == "deepseek_v4" && use_speculative && config.ep_rank == 0 {
            match crate::weight_loader::deepseek_v4::load_v4_mtp_module(
                &store,
                &config,
                gpu.as_ref(),
                &attn_layer_dtypes,
            ) {
                Ok(Some(m)) => {
                    tracing::info!(
                        "DeepSeek-V4 MTP draft module loaded OK (num_mtp_modules={})",
                        config.num_mtp_modules
                    );
                    Some(m)
                }
                Ok(None) => {
                    tracing::info!("DeepSeek-V4: no MTP module in checkpoint (MTP off)");
                    None
                }
                Err(e) => {
                    tracing::error!("DeepSeek-V4 MTP module load FAILED: {e:#}");
                    None
                }
            }
        } else {
            None
        };

    // DeepSeek-V4.1's draft head (`ATLAS_DSV41_DRAFT`) is sliced as the
    // model is, a part on every rank.
    let dsv41_drafts =
        config.model_type == "deepseek_v41" && crate::layers::deepseek_v41::draft_seq::requested();
    glm::ensure_expert_tp_drafter(
        &config,
        use_speculative,
        dflash_args.is_none(),
        native_glm_mtp || dsv41_drafts,
    )?;
    // Qwen3.8-Flash-Next ships an MTP block that is architecturally a full
    // layer (gated attention + QSA indexer + mHC + 512-expert MoE), not the
    // Qwen-shaped `MtpWeights`, so it loads through its own path exactly like
    // DeepSeek-V4's. Rank 0 only: no other rank ever drafts.
    let q4e_mtp_module =
        if config.model_type == "qwen4_exp" && use_speculative && config.ep_rank == 0 {
            match crate::weight_loader::qwen4_exp::load_qwen4exp_mtp_module(
                &store,
                &config,
                gpu.as_ref(),
                &attn_layer_dtypes,
            ) {
                Ok(m) => m,
                Err(e) => {
                    if crate::weight_loader::qwen4_exp::mode::selected()?.is_some() {
                        return Err(e.context("Qwen serving mode requires a working MTP module"));
                    }
                    tracing::error!("qwen4_exp MTP module load FAILED: {e:#}");
                    None
                }
            }
        } else {
            None
        };
    let q4e_mtp_loaded = q4e_mtp_module.is_some();
    anyhow::ensure!(
        crate::weight_loader::qwen4_exp::mode::selected()?.is_none()
            || config.ep_rank != 0
            || q4e_mtp_loaded,
        "Qwen serving mode requires checkpoint MTP weights on rank 0"
    );
    let q4e_mtp_embed = embed;
    let q4e_mtp_lm_head = lm_head;

    // Capability warning: user asked for `--speculative` but the model has no
    // MTP head bundled, so speculative decoding will silently no-op. Surface
    // this loudly so the user knows the flag was inert. Rank 0 only: the
    // other ranks never draft and load no rank-0-only module.
    if use_speculative
        && config.ep_rank == 0
        && dflash_args.is_none()
        && mtp_weights.is_empty()
        && ling_mtp.is_none()
        && v4_mtp_module.is_none()
        && !q4e_mtp_loaded
        && !native_glm_mtp
    {
        tracing::warn!(
            "`--speculative` was requested but no MTP weights were loaded for this \
             model — speculative decoding will be disabled. Either drop `--speculative` \
             or use a checkpoint that ships an MTP head (e.g. `mtp.safetensors`)."
        );
    }
    let mut vision_encoder = loader.load_vision_encoder(&store, &config, gpu.as_ref())?;

    // If the checkpoint's `quantization_config.ignore_modules` lists MTP
    // (e.g. Sehyo/Qwen3.5-35B-A3B-NVFP4 ignores `mtp.*`), the MTP weights
    // were stored as BF16 on disk and runtime-quantizing them to NVFP4
    // can hurt draft acceptance (vllm PR #38832). `mtp_quant` only leaves
    // its Bf16 default when the user explicitly passed a different
    // `--mtp-quantization`, so an explicit request is honored — warned,
    // not silently vetoed. `ATLAS_MTP_RESPECT_QUANT_EXCLUDE=1` restores
    // the protective Bf16 override for checkpoints where acceptance is
    // known to collapse.
    let effective_mtp_quant = if !mtp_weights.is_empty() {
        let quant_fmt = crate::quant_format::detect_quant_format(&config, &store);
        if quant_fmt.is_ignored("mtp.fc.weight")
            || quant_fmt.is_ignored("mtp.layers.0.self_attn.q_proj.weight")
        {
            if mtp_quant != MtpQuantization::Bf16
                && matches!(
                    std::env::var("ATLAS_MTP_RESPECT_QUANT_EXCLUDE")
                        .ok()
                        .as_deref(),
                    Some("1")
                )
            {
                tracing::info!(
                    "MTP head listed in checkpoint ignore_modules — overriding \
                     --mtp-quantization {:?} → Bf16 to preserve precision",
                    mtp_quant,
                );
                MtpQuantization::Bf16
            } else {
                if mtp_quant != MtpQuantization::Bf16 {
                    tracing::warn!(
                        "MTP head is in the checkpoint's ignore_modules (BF16 on disk); \
                         honoring explicit --mtp-quantization {:?} — runtime-quantized \
                         drafts may reduce acceptance (vllm #38832). Set \
                         ATLAS_MTP_RESPECT_QUANT_EXCLUDE=1 to force Bf16.",
                        mtp_quant,
                    );
                }
                mtp_quant
            }
        } else {
            mtp_quant
        }
    } else {
        mtp_quant
    };

    // ── Step 3: LM-head quantization (NVFP4 / FP8 / BF16-skip) + the
    // draft-only NVFP4 head for MTP — extracted to lm_head_setup.rs
    // (file-size cap; pure code move).
    let ling_draft_fp4 =
        ling_mtp.is_some() && std::env::var("ATLAS_LING_MTP_QUANT_HEAD").as_deref() == Ok("1");
    let (lm_head_nvfp4, lm_head_fp8, mtp_lm_head_nvfp4) = super::lm_head_setup::setup_lm_heads(
        &store,
        &lm_head,
        &config,
        gpu.as_ref(),
        use_speculative,
        !mtp_weights.is_empty() || ling_draft_fp4,
    )?;
    if ling_draft_fp4 && let Some(head) = &mut ling_mtp {
        head.set_draft_head(
            mtp_lm_head_nvfp4
                .or(lm_head_nvfp4)
                .context("missing Ling draft-only NVFP4 vocabulary head")?,
            gpu.as_ref(),
        )?;
    }

    // Reserve native MTP weights/workspace before measuring free memory. Its
    // private KV is allocated later from the joint target/native pool budget.
    let glm5_mtp_head = if let Some(module) = glm5_mtp_module {
        Some(crate::layers::glm5_mtp::Glm5MtpHead::new(
            module,
            embed,
            lm_head,
            &config,
            gpu.as_ref(),
            mtp_vocab_size,
            max_seq_len,
            max_batch_size,
        )?)
    } else {
        None
    };

    // Capture the shared embed + resolved draft NVFP4 head for the DeepSeek-V4
    // MTP proposer BEFORE `embed` / `lm_head_nvfp4` / `mtp_lm_head_nvfp4` are
    // moved into `TransformerModel::new`. All are `Copy` (DenseWeight /
    // QuantizedWeight). The draft head resolves to the separate draft-only
    // NVFP4 head (main head kept BF16) or the main NVFP4 head. `None` ⇒ no
    // NVFP4 head available ⇒ the V4 proposer can't draft and is skipped.
    let v4_mtp_embed = embed;
    // DeepSeek-V4-Flash keeps the LM head in BF16; the proposer drafts with the
    // same BF16 head via dense_gemv (drafts are re-verified by the target, so the
    // draft head only affects acceptance). DenseWeight is Copy.
    let v4_mtp_lm_head = lm_head;
    // DeepSeek-V4.1's draft head: every rank holds its part, the first
    // proposes and the others serve it. Built here, while the store is at
    // hand, and installed once the model exists.
    let dsv41_draft = if dsv41_drafts {
        Some(crate::layers::deepseek_v41::draft::Draft::load(
            &store,
            &config,
            gpu.as_ref(),
            embed.weight,
            lm_head.weight,
        )?)
    } else {
        None
    };
    // The pick of a step's largest logit (unless `ATLAS_DSV41_HEAD_PICK=0`)
    // reads an FP8 copy of this rank's quarter of the head (reused from the
    // draft head when served, or quantized once at load for plain decode).
    let dsv41_head_pick = if config.model_type == "deepseek_v41"
        && crate::model::head_pick_allowed()
        && config.vocab_size.is_multiple_of(16)
        && config
            .hidden_size
            .is_multiple_of(crate::layers::deepseek_v41::parts::PARTS * 32)
    {
        use crate::layers::deepseek_v41::{head::HeadPick, parts::Held};
        let (vocab, hidden) = (config.vocab_size, config.hidden_size);
        let held = Held::of_rank(config.ep_rank, config.ep_world_size.max(1))?;
        let v_range = held.held_vocab_range(vocab);
        let (first_tok, rows_h) = (v_range.start, v_range.len());
        let n = rows_h / held.count;
        if rows_h.is_multiple_of(held.count) && n.is_multiple_of(16) {
            let copy = match &dsv41_draft {
                Some(draft) => draft.head_copy().1,
                None => {
                    let bf16_head = lm_head.weight.offset(first_tok * hidden * 2);
                    let stream = gpu.default_stream();
                    let quantize = gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?;
                    let fp8 = crate::weight_map::Mxfp8Weight::alloc(gpu.as_ref(), rows_h, hidden)?;
                    crate::layers::ops::mxfp8_quantize(
                        gpu.as_ref(),
                        quantize,
                        bf16_head,
                        fp8.data,
                        fp8.scales,
                        rows_h,
                        hidden,
                        stream,
                    )?;
                    gpu.synchronize(stream)?;
                    fp8
                }
            };
            let rows = lm_head.weight.offset(first_tok * hidden * 2);
            let shared_fp6 = dsv41_draft.as_ref().and_then(|d| d.head_fp6());
            let shared_fp4 = dsv41_draft.as_ref().and_then(|d| d.head_fp4_cert());
            Some(HeadPick::load_with_cert_at(
                gpu.as_ref(),
                rows,
                copy,
                held,
                n,
                first_tok,
                hidden,
                shared_fp6,
                shared_fp4,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    // ── Step 3b: Post-load MoE prefill transpose (MiniMax EP=2 TTFT fix) ──
    //
    // MiniMax M2.7-NVFP4 EP=2 has ~46 GB free at layer-0 load time but
    // ~65 GB free here (the BF16 lm_head just freed ~22 GB during NVFP4
    // quantization). The transpose costs ~59 GB — fits in the post-load
    // window but not the pre-load one. Other loaders (qwen35, qwen3,
    // gemma4) still call `transpose_for_prefill` inline during layer
    // construction; this default-no-op hook doesn't perturb them.
    maybe_run_minimax_m2_moe_transpose(&config, gpu.as_ref(), &store, &mut layers)?;
    glm::init_weight_caches(
        &config,
        &store,
        gpu.as_ref(),
        &mut layers,
        shared_cache_reserve,
        max_batch_tokens,
        max_seq_len,
        kv_block_size,
        max_batch_size,
        inference_reserve,
    )?;
    // ── Step 4: Create buffer arena ──
    let mut buffers = BufferArena::new(
        &config,
        max_batch_tokens,
        max_seq_len,
        kv_block_size,
        max_batch_size,
        gpu.as_ref(),
    )?;
    // The arena sized the mHC highway from `config.hc_highway_bf16`; the
    // kernels read it in the format `hc_elem_bytes` names. A highway smaller
    // than they read would be written past its end.
    let highway = max_batch_tokens
        * config.hc_mult.max(config.hc_count)
        * config.hidden_size
        * crate::layers::ops::hc_elem_bytes(&config.model_type);
    anyhow::ensure!(
        highway == 0 || buffers.sizes().hc_streams >= highway,
        "buffer arena holds a {}-byte mHC highway, the model reads {highway} \
         (ModelConfig::hc_highway_bf16 does not match ATLAS_GLM_HC_BF16)",
        buffers.sizes().hc_streams
    );
    // ATLAS_GLM_PREFILL_PIPE2: the second half-chunk's arena, sized with
    // the model's before the KV pool.
    let glm_latent_tokens = (kv_dtype == spark_runtime::kv_cache::KvCacheDtype::Fp8G128
        && config.model_type == "glm5_next")
        .then(|| {
            crate::layers::ops::GLM_LATENT_BF16_VIEW_TOKENS.min(max_seq_len.next_multiple_of(16))
        });
    let pipe_arena = crate::model::glm_prefill_pipe::arena(
        &config,
        max_batch_tokens,
        max_seq_len,
        kv_block_size,
        max_batch_size,
        glm_latent_tokens,
        gpu.as_ref(),
    )?;
    glm::init_arena_consumers(
        &config,
        &store,
        gpu.as_ref(),
        &mut layers,
        &mut buffers,
        kv_dtype,
        max_seq_len,
        max_batch_tokens,
        lm_head.weight,
        lm_head_fp8.is_none() && lm_head_nvfp4.is_none(),
    )?;

    // The GLM budget tower borrows its scratch from the arena's lendable
    // span between passes; an arena too small to lend it (a short prefill
    // chunk) gives it an allocation of its own, before the KV pool is sized.
    if let Some(ve) = vision_encoder.as_mut()
        && ve.lent_scratch_bytes() > 0
    {
        let need = ve.lent_scratch_bytes();
        if need <= buffers.lendable_bytes() {
            ve.attach_lent_scratch(buffers.lend_base(), true)?;
            tracing::info!(
                "GLM vision scratch: {:.2} GiB lent by the arena's {:.2} GiB per-pass span",
                need as f64 / (1u64 << 30) as f64,
                buffers.lendable_bytes() as f64 / (1u64 << 30) as f64,
            );
        } else {
            ve.attach_lent_scratch(gpu.alloc(need)?, false)?;
            tracing::info!(
                "GLM vision scratch: {:.2} GiB of its own (the arena lends {:.2} GiB)",
                need as f64 / (1u64 << 30) as f64,
                buffers.lendable_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
    }

    // ── Step 5: Size KV cache from actual free memory ──
    // MLA absorbed: cache compressed latent [kv_lora + rope] instead of expanded [nkv * hd]
    // This gives 12.8x smaller KV cache AND better precision (no expand→cache→read roundtrip)
    let glm_cache_shape = glm::cache_shape(&config, kv_dtype, &layer_dtypes)?;
    let (kv_num_heads, kv_head_dim) = if let Some(shape) = glm_cache_shape {
        (shape.num_kv_heads(), shape.head_dim())
    } else if config.kv_lora_rank > 0 {
        let mla_cache_dim = config.kv_lora_rank + config.qk_rope_head_dim;
        tracing::info!(
            "MLA absorbed KV cache: 1 head × {} dims ({}+{}) per token (vs {} heads × {})",
            mla_cache_dim,
            config.kv_lora_rank,
            config.qk_rope_head_dim,
            config.num_key_value_heads,
            config.head_dim,
        );
        (1, mla_cache_dim)
    } else {
        (config.num_key_value_heads, config.head_dim)
    };
    let kv_config = KvCacheConfig {
        block_size: kv_block_size,
        num_kv_heads: kv_num_heads,
        head_dim: kv_head_dim,
        num_layers: config.num_attention_layers(),
        dtype: kv_dtype,
        layer_dtypes: layer_dtypes.clone(),
        layer_dims: config.kv_layer_dims.clone(),
        cache_blocks_per_seq: hss_cache_blocks_per_seq,
    };
    // Ling's MLA layers write one latent row per token and read it as both
    // key and value (`layers::ling_mla`).
    let ling_latent = config.model_type == "bailing_moe_v3_vl";
    let (sparse_index, tail_slots, glm_cache_plan) = glm::cache_plan(
        &config,
        &kv_config,
        glm_cache_shape,
        // Slotted index tails need every resume to be lag-bounded. A prefix
        // match covers whole cached blocks, which hold only finalized pools
        // (`model::prefix_share`), provided SSM restores are block-aligned too.
        use_speculative
            && (!prefix_cache.is_active() || crate::model::mtp_carry::marconi_prefill_only())
            && hss_cache_blocks_per_seq.is_none(),
        max_batch_tokens,
        kv_block_size,
        max_batch_size,
    )?;
    let glm_cache_plan = glm::shard_plan(
        glm_cache_plan,
        &config,
        &kv_config,
        comm.as_deref(),
        max_seq_len,
        max_batch_tokens,
    )?;

    if hss_cache_blocks_per_seq.is_some() {
        kv_summary::log_hss_kv_summary(&kv_config);
    }
    // ── KV budget: what is left of total × gpu_memory_utilization ──
    // (contract, own-footprint measures and headroom floor: `kv_budget`).
    //
    // User-facing contract (matches vLLM / sparkrun convention):
    //   total_memory × gpu_memory_utilization = hard ceiling on everything
    //   this process consumes (weights + buffers + KV cache + reserves).
    //
    // KV cache gets whatever remains inside that ceiling after deducting
    // prior allocations (model weights, buffer arena, CUDA context/driver)
    // and the inference reserve (SSM state pools, CUDA headroom).  A safety
    // clamp ensures we never exceed what the device can physically provide
    // right now (handles external memory pressure on shared-memory /
    // unified-memory systems like GB10).
    // Prime one DFlash ctx accumulator NOW — before the residual KV-pool
    // sizing below consumes every remaining byte of the device map. The acc
    // is ~`ctx_window` rows of target hiddens (600+ MB at ctx_window≥12K);
    // allocating it lazily at request time lands AFTER the KV pool claim
    // and hits the fragmentation wall with GBs nominally free. One buffer
    // covers the first request; a warm turn's acc returns through carry
    // adoption, and any further demand falls to the lazy path. Failure only
    // forfeits the optimization — the request-time path still allocates.
    // AMD APUs only (atlas_scale), like both balloons below: on GB10 the
    // lazy path never hit that wall, and every byte held here comes out of
    // the KV pool (27B DFlash2 at util 0.80: 43.9k -> 9.9k KV tokens).
    if cfg!(atlas_scale)
        && let Some(ref args) = dflash_args
        && let Some(ref sub) = args.drafter_config.dflash_config
    {
        let ctx_capacity = crate::layers::dflash_head::layer_attention::ctx_capacity(
            args.window_size,
            &args.drafter_config,
            max_seq_len,
        )?;
        if ctx_capacity > 0 && !sub.target_layer_ids.is_empty() {
            let acc_bytes = ctx_capacity
                .saturating_mul(sub.target_layer_ids.len())
                .saturating_mul(config.hidden_size)
                .saturating_mul(2);
            match gpu.alloc(acc_bytes) {
                Ok(ptr) => {
                    crate::layers::dflash_head::CTX_ACC_POOL.lock().push(ptr);
                    tracing::info!(
                        "DFlash ctx acc pool: primed {acc_bytes} B before KV residual sizing"
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        "DFlash ctx acc pool prime: alloc of {acc_bytes} B failed ({e}); \
                         request-time path will allocate on demand"
                    );
                }
            }
        }
    }

    // SSM state/snapshot pools MUST be allocated before the
    // `gpu.free_memory()` snapshot below: whatever is live at that point
    // lands in `used_so_far` and shrinks the KV budget automatically
    // (positional budgeting — the LoRA adapter load above documents the
    // same rule). These pools used to be built inside
    // `TransformerModel::new`, after KV sizing, so at long --max-seq-len
    // they overflowed the physical remainder and boot died in cuMemAlloc
    // (Atlas-Inf/atlas#61).
    let draft_lm_head_nvfp4 = mtp_lm_head_nvfp4.or(lm_head_nvfp4);
    let ssm_pools = crate::model::ssm_pools::SsmPools::new_with_native(
        &config,
        max_batch_size,
        self_speculative,
        use_speculative,
        native_glm_mtp,
        mtp_weights.is_empty(),
        draft_lm_head_nvfp4.is_some(),
        num_drafts,
        ssm_cache_slots,
        gpu.as_ref(),
    )?;
    // ATLAS_DFLASH_WARM_CTX=restore: the drafter window store, reserved here
    // so the KV budget below sees it as used (nothing otherwise).
    let dflash_warm_store = crate::layers::dflash_head::WarmCtxStore::for_build(
        gpu.as_ref(),
        config.dflash_capture_layers.len(),
        config.hidden_size,
        config.dflash_ctx_window,
        comm.as_deref().is_none_or(|c| c.rank() == 0),
    )?;

    // Materialize the inference reserve as a "balloon" allocation held across
    // KV residual sizing, then freed right after the KV pool claims its
    // blocks. The reserve is already deducted from the KV budget below, so
    // holding it costs nothing — but WITHOUT holding it, the bytes are just
    // "not claimed by KV": the mid-size allocs that follow (drafter KV,
    // NVFP4 quantize staging, CUDA graph capture) land in whatever the
    // earlier allocs left behind, and on a unified-memory APU that tail
    // fragments enough that a ~45MB staging alloc fails with GBs nominally
    // free. Holding the reserve contiguously guarantees the post-KV allocs
    // get a clean region. If the balloon itself can't allocate we fall back
    // to the previous behavior — nothing breaks, the late allocs just take
    // their chances as before.
    // The drafter's own post-KV allocs are held by the second balloon below.
    // Not on Windows: there a freed multi-GB block does not become
    // allocatable again, so after the balloon is released the KV pool claim
    // still failed (Flash-Next MTP on winbox: a 102 MB layer pool refused
    // with 16 GB reported free, even after the retry below freed the balloon).
    // Windows keeps the virtual-reserve subtraction it booted with before.
    // Nor on GB10 (no atlas_scale): that fragmentation wall is an AMD APU
    // failure, and GB10 keeps the virtual reserve it has always booted with.
    let balloon_bytes = if cfg!(windows) || !cfg!(atlas_scale) {
        0
    } else {
        inference_reserve
    };
    let balloon = if balloon_bytes > 0 {
        match gpu.alloc(balloon_bytes) {
            Ok(ptr) => Some(ptr),
            Err(e) => {
                tracing::warn!(
                    "startup reserve balloon: alloc of {balloon_bytes} B failed ({e}); \
                     post-KV allocations will contend with the fragmented tail"
                );
                None
            }
        }
    } else {
        None
    };
    // The freed reserve region is consumed by mid-size allocs (MTP head,
    // GDN buffers) and ends up shredded — the drafter's NVFP4 staging
    // (44+ MB contiguous per GEMM) still dies. A second balloon stays held
    // through model construction and is freed only just before the drafter
    // build below, so those allocs get a region no earlier alloc was
    // allowed to fragment.
    // AMD APUs only: held here, the balloon lands in `used_so_far` and costs
    // the KV pool 1.5 GiB. GB10 builds the drafter from post-KV headroom, as
    // it did before the balloon existed.
    let drafter_balloon = if cfg!(atlas_scale) && dflash_args.is_some() {
        match gpu.alloc(3 << 29) {
            Ok(ptr) => Some(ptr),
            Err(e) => {
                tracing::warn!(
                    "drafter balloon: 1.5 GiB alloc failed ({e}); drafter build \
                     allocations will contend with the tail"
                );
                None
            }
        }
    } else {
        None
    };
    // When the balloons are held their bytes are already inside
    // `used_so_far`/`actual_free` — subtracting `inference_reserve` again
    // would double-count. If the reserve balloon failed to allocate, keep
    // the old virtual-reserve subtraction (conservative).
    let reserve_net = if balloon.is_some() {
        0
    } else {
        inference_reserve
    };

    // The DFlash drafter head is built BEFORE the KV budget below: its paged KV
    // pools, batch scratch, NVFP4 twins and (DSpine) serial tables then land in
    // the measured footprint instead of past it. Installed after the model.
    let mut dflash_head: Option<crate::layers::BlockDiffusionDraftHead> = None;
    let mut dflash_weights_missing = false;
    if let Some(ptr) = drafter_balloon
        && let Err(e) = gpu.free(ptr)
    {
        tracing::warn!("drafter balloon free failed: {e}");
    }
    if let Some(args) = dflash_args.as_ref().filter(|a| !a.drafter_store.is_empty()) {
        let target_embed_for_dflash = embed.weight;
        let target_lm_head_for_dflash = lm_head.weight;
        let target_lm_head_nvfp4_for_dflash = lm_head_nvfp4;
        let target_hidden_for_dflash = config.hidden_size;
        let target_vocab_for_dflash = config.vocab_size;
        let weights = load_dflash_weights(
            args.drafter_store,
            &args.drafter_config,
            gpu.as_ref(),
            1, // tp_size for the drafter side: replicated, so always 1
        )?;
        match weights {
            Some(mut weights) => {
                if let Some(ink) = weights.inkling.as_mut() {
                    ink.attach_target(&store, config.rms_norm_eps as f32)?;
                } else if config.model_type == "inkling2_loop" && args.drafter_config.is_dflash2() {
                    weights.inkling_tap_norm = Some((
                        store.get("model.llm.norm.weight")?.ptr,
                        config.rms_norm_eps as f32,
                    ));
                }
                if lightning_dspark_admitted {
                    anyhow::ensure!(
                        weights.markov_w1.is_some() && weights.markov_w2.is_some(),
                        "Lightning DSpark required Markov weights disappeared after load"
                    );
                    anyhow::ensure!(
                        weights
                            .layers
                            .iter()
                            .all(|layer| layer.attention_sink_bias.is_some()),
                        "Lightning DSpark required attention sink weights disappeared after load"
                    );
                }
                // Lightning admission owns the served SWA window. Generic
                // DFlash keeps the caller's existing override/default path.
                let served_window_size = lightning_dspark_policy
                    .as_ref()
                    .map(|policy| policy.profile().attention.swa_window)
                    .or(args.window_size);
                // Startup-static execution is frozen at head construction:
                // the admitted Lightning product derives it from the
                // validated policy toggles; generic DFlash keeps legacy
                // lenient environment semantics, still parsed exactly once.
                let mut startup = match lightning_dspark_policy.as_ref() {
                    Some(policy) => {
                        DsparkStartupExecution::from_lightning(policy.runtime_toggles())
                    }
                    None => DsparkStartupExecution::from_env_lenient(),
                };
                // Strict for every head: an unknown value fails the build.
                startup.diagnostics.first_append = FirstAppend::for_head()?;
                startup.diagnostics.warm_ctx = crate::layers::dflash_head::WarmCtx::for_head()?;
                let union = config.dflash_capture_layers.clone();
                let dual = args.alt.is_some();
                anyhow::ensure!(
                    !dual || !lightning_dspark_admitted,
                    "--draft-model-alt does not pair with the Lightning DSpark product"
                );
                let build_head =
                    |mut weights: crate::weight_loader::DflashWeights,
                     store: &WeightStore,
                     startup: DsparkStartupExecution|
                     -> Result<crate::layers::BlockDiffusionDraftHead> {
                        // Two drafters: each reads its own layers out of the union
                        // capture, and runs at its own block size (capped by γ).
                        let gamma = if dual {
                            crate::layers::dflash_head::dual::widen_to_union(
                                &mut weights,
                                &union,
                                target_hidden_for_dflash,
                                store,
                                gpu.as_ref(),
                            )?;
                            Some(args.gamma.map_or(weights.config.block_size(), |g| {
                                g.min(weights.config.block_size())
                            }))
                        } else {
                            args.gamma
                        };
                        crate::layers::BlockDiffusionDraftHead::from_weights(
                            weights,
                            target_embed_for_dflash,
                            target_lm_head_for_dflash,
                            target_lm_head_nvfp4_for_dflash,
                            target_hidden_for_dflash,
                            target_vocab_for_dflash,
                            gamma,
                            served_window_size,
                            gpu.as_ref(),
                            max_seq_len,
                            max_batch_size,
                            &config.model_type,
                            startup,
                        )
                    };
                let alt_head = match args.alt.as_ref() {
                    Some((store, alt_config)) => {
                        let alt_weights = load_dflash_weights(store, alt_config, gpu.as_ref(), 1)?
                            .context("--draft-model-alt has no DFlash weights (fc.weight)")?;
                        let mut alt_startup = DsparkStartupExecution::from_env_lenient();
                        alt_startup.diagnostics.first_append = FirstAppend::for_head()?;
                        alt_startup.diagnostics.warm_ctx =
                            crate::layers::dflash_head::WarmCtx::for_head()?;
                        Some(build_head(alt_weights, store, alt_startup)?)
                    }
                    None => None,
                };
                let mut head = build_head(weights, args.drafter_store, startup)?;
                if let Some(alt) = alt_head {
                    head.set_alt(alt)?;
                }
                dflash_head = Some(head);
            }
            None => dflash_weights_missing = true,
        }
    }

    // All checkpoint shards (layers, vision, drafter) are loaded by here.
    // Release OneCopy client connections and trim glibc load-time arenas before
    // sampling `free_memory()` so unified-memory KV sizing sees reclaimed RAM
    // rather than transient 8-thread `read_ahead` heap and TCP socket buffers.
    #[cfg(unix)]
    spark_runtime::fast_weights::one_copy::hang_up();
    trim_host_heap();

    let total_mem = gpu.total_memory()?;
    let actual_free = gpu.free_memory()?;
    let gib = kv_budget::gib;
    // Issue #71: lazy FP8→BF16 dequant copies allocate after this sizing;
    // see `ops::lazy_bf16_reserve` for what counts and what logs.
    let derived_reserve = crate::layers::ops::lazy_bf16_reserve(&store);
    // NVMe spill tiers (default off → 0): their staging, the index of a full
    // disk budget and the SSM tier's arena are all committed after this point.
    let v_aliases_k = glm_cache_plan.is_some() || ling_latent;
    let nvme_geometry = PagedKvCache::nvme_geometry_for(
        &kv_config,
        v_aliases_k,
        sparse_index,
        glm_cache_plan.and_then(|p| p.shard()).map(|s| s.world),
    );
    // Inkling 2's sliding-window layers keep only their window (`kv_window`).
    let mut window_plan = kv_window::plan(
        &config,
        &kv_config,
        kv_window::Exclusions {
            high_speed_swap: hss_cache_blocks_per_seq.is_some(),
            disk_tier: kv_nvme::config_from_env()?.is_some(),
            multi_rank: comm.as_deref().is_some_and(|c| c.world_size() > 1),
            glm_plan: glm_cache_plan.is_some() || sparse_index.is_some(),
        },
        max_batch_size,
        max_batch_tokens,
    );
    // ATLAS_QWEN4EXP_SNAPSHOT_SLOTS / _AUX_MB: the snapshots' host aux
    // (`ssm_snapshot_budget`), 0 by default.
    let snapshot_aux = crate::model::ssm_snapshot_budget::install_for_world(
        &ssm_pools.snapshots,
        layers.iter().map(|l| l.aux_bytes_per_token()).sum(),
        config.ep_world_size,
    );
    // The drafter's per-sequence context accumulators, taken at request time.
    let dflash_post_kv = dflash_args.as_ref().map_or(0, |_| {
        dflash_reserve::bytes(
            config.dflash_capture_layers.len(),
            config.hidden_size,
            max_seq_len,
            max_batch_size,
        )
    });
    if dflash_post_kv > 0 {
        tracing::info!(
            "DFlash context accumulators reserved from the KV \
             budget: {:.2} GB for {max_batch_size} sequences",
            dflash_post_kv as f64 / 1e9
        );
    }
    // The NVFP4 LM head's transposed twin, built in `TransformerModel::new`.
    let lm_twin = crate::model::impl_a1::lm_head_twin_bytes(
        lm_head_nvfp4.is_some(),
        config.vocab_size,
        config.hidden_size,
    );
    // Fixed per-sequence device state allocated up front per slot outside the
    // paged KV pool (DeepSeek-V4.1: SWA/kept windows, compressor carry, draft ring).
    let sequence_state = layers
        .iter()
        .map(|l| l.aux_bytes_per_sequence())
        .sum::<usize>()
        * max_batch_size;
    if sequence_state > 0 {
        tracing::info!(
            "Sequence state reserved from the KV budget: {:.2} GB for \
             {max_batch_size} sequences",
            sequence_state as f64 / 1e9
        );
    }
    let reserve_net = reserve_net
        + snapshot_aux
        + sequence_state
        + dflash_post_kv
        + lm_twin
        + kv_nvme::host_reserve_bytes(nvme_geometry, ssm_pools.tier_lazy_host_bytes());
    let budget = kv_budget::measure(
        gpu.as_ref(),
        total_mem,
        actual_free,
        gpu_memory_utilization,
        reserve_net + derived_reserve,
        hss_cache_blocks_per_seq.is_none(),
    );
    let (used_so_far, total_budget, kv_budget) = (budget.own, budget.total_budget, budget.bytes);
    // Per-sequence state that grows with a sequence's tokens outside the pool
    // (the QSA indexer carry): charged per pool token, so the pool and the
    // state riding with its tokens fit the budget together.
    let aux_bytes_per_token: usize = layers.iter().map(|l| l.aux_bytes_per_token()).sum();
    // Phase 6.1.f: when HBM-shrink is active, size the production cache to
    // `max_batch_size × cache_blocks_per_seq` rather than the unbounded
    // budget-driven sum. This is the *whole point* of the HBM-shrink
    // feature — the production cache becomes write staging only; older
    // blocks live on disk under the orchestrator's control.
    let (native_block_bytes, native_fixed_bytes) = glm5_mtp_head
        .as_ref()
        .map(|head| head.private_kv_budget(kv_block_size))
        .transpose()?
        .unwrap_or((0, 0));
    let joint_glm_plan = glm_cache_plan
        .map(|plan| plan.with_auxiliary_pool(native_block_bytes, native_fixed_bytes))
        .transpose()?;
    anyhow::ensure!(
        glm5_mtp_head.is_none() || joint_glm_plan.is_some(),
        "native MTP requires the GLM joint KV planner"
    );
    let mut num_kv_blocks = match hss_cache_blocks_per_seq {
        Some(cap) => {
            // Phase 6.3 (original): pool = max_batch × cap + 1 dummy + 1 spare per seq.
            // Issue #31 (2026-05-08): the cap×bs sizing assumed prefill would
            // fit in cap blocks AND the slide-during-prefill path would handle
            // any overflow. Live-tested: slides during prefill produce silently
            // wrong attention output (the orchestrator-fed disk-read path is
            // wired up for DECODE attention only — Phase 6.2.a — not for
            // prefill — Phase 6.2.b deferred). The companion change in
            // `block_mgmt::ensure_blocks_through_prefill` removes the broken
            // slide; this change resizes the pool so prefill can grow up to
            // `max_seq_len` blocks without hitting "no free blocks". HBM-shrink
            // remains in effect post-prefill: the FIRST decode step finds
            // bt_len > cap and slides down via the orchestrator-aware path
            // (which IS correct).
            //
            // Sizing rationale:
            //   * Per-seq blocks: `max(cap + 1, ceil(max_seq_len / block_size))`
            //     so prefill of any prompt up to max_seq_len fits in HBM.
            //   * +1 dummy slot for OOB-safe paged-kernel reads.
            //
            // For multi-seq HSS where the user wanted strict HBM-shrink, this
            // increases pool size by `(max_seq_len_blocks - cap) × max_batch`
            // bytes per block. The existing post-load OOM check (line 304+)
            // catches infeasible configs at startup with a clear message.
            let max_seq_blocks = max_seq_len.div_ceil(kv_block_size);
            let per_seq = (cap as usize + 1).max(max_seq_blocks);
            let n = max_batch_size * per_seq + 1;
            tracing::info!(
                "--high-speed-swap: HBM cache sized to {n} blocks ({} batch × max(cap={cap}+1, max_seq_len_blocks={max_seq_blocks}) + 1 dummy); \
                 prefill grows monotonically, decode shrinks to cap × bs and streams older blocks from disk via the orchestrator",
                max_batch_size
            );
            n
        }
        None => {
            if kv_budget == 0 {
                let lazy_bf16_term = if derived_reserve > 0 {
                    format!(
                        " + {:.1} GB lazy BF16 reserve (ATLAS_CUBLAS_GEMM / \
                         ATLAS_CUTLASS_GEMM / ATLAS_FP8_ROWWISE — unset the \
                         flag to release it)",
                        gib(derived_reserve),
                    )
                } else {
                    String::new()
                };
                anyhow::bail!(
                    "No memory left for KV cache: total GPU = {:.1} GB, \
                     --gpu-memory-utilization {:.0}% → budget {:.1} GB, \
                     but {:.1} GB already consumed + {:.1} GB inference reserve (net of balloon)\
                     {lazy_bf16_term} = {:.1} GB committed.  {}",
                    total_mem as f64 / (1024.0 * 1024.0 * 1024.0),
                    gpu_memory_utilization * 100.0,
                    total_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    used_so_far as f64 / (1024.0 * 1024.0 * 1024.0),
                    reserve_net as f64 / (1024.0 * 1024.0 * 1024.0),
                    (used_so_far + reserve_net + derived_reserve) as f64
                        / (1024.0 * 1024.0 * 1024.0),
                    budget.no_room_advice(actual_free),
                );
            }
            let n = match (joint_glm_plan, &mut window_plan) {
                (Some(plan), _) => plan.num_blocks_for_budget(kv_budget),
                (None, Some(window)) => {
                    kv_window::primary_blocks(window, &kv_config, kv_budget, aux_bytes_per_token)?
                }
                (None, None) => kv_budget::blocks_with_aux(
                    &kv_config,
                    kv_budget,
                    aux_bytes_per_token,
                    v_aliases_k,
                )?,
            };
            let max_kv_tokens = n * kv_block_size;
            let lazy_bf16_term = if derived_reserve > 0 {
                format!(" + {:.1} GB lazy BF16", gib(derived_reserve))
            } else {
                String::new()
            };
            let aux_term = if aux_bytes_per_token > 0 {
                format!(
                    " (incl. {:.1} GB for {aux_bytes_per_token} B/token of per-sequence \
                     indexer state)",
                    gib(max_kv_tokens * aux_bytes_per_token),
                )
            } else {
                String::new()
            };
            tracing::info!(
                "KV cache: {:.1} GB total × {:.0}% util = {:.1} GB budget; \
                 {:.1} GB pre-KV + {:.1} GB reserve{lazy_bf16_term} → {:.1} GB for KV{aux_term} \
                 → {} blocks × {} tok/block = {} max KV tokens",
                total_mem as f64 / (1024.0 * 1024.0 * 1024.0),
                gpu_memory_utilization * 100.0,
                total_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                used_so_far as f64 / (1024.0 * 1024.0 * 1024.0),
                reserve_net as f64 / (1024.0 * 1024.0 * 1024.0),
                kv_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                n,
                kv_block_size,
                max_kv_tokens,
            );
            n
        }
    };
    // The carveout adds blocks beyond the budget (not to a fixed HSS window).
    // Under a latent shard it holds this rank's half-size latent pools.
    let kv_shape = kv_carveout::KvShape {
        config: &kv_config,
        v_aliases_k,
        index: sparse_index,
        tail_slots,
        latent_shard: glm_cache_plan.and_then(|p| p.shard()),
        // Native proposer bytes per logical block; always remain in system
        // memory (Enntity/atlas 4d75b9ec).
        auxiliary_block_bytes: native_block_bytes,
    }
    .with_per_token_aux(aux_bytes_per_token)?;
    // The carveout planner lays out full-length pools for every layer.
    let (blocks, kv_placement) = if hss_cache_blocks_per_seq.is_none() && window_plan.is_none() {
        kv_carveout::extend(gpu.as_ref(), kv_shape, num_kv_blocks)
    } else {
        (num_kv_blocks, Default::default())
    };
    num_kv_blocks = glm::agree_kv_blocks(
        comm.as_deref(),
        gpu.as_ref(),
        blocks,
        glm_cache_plan,
        kv_nvme::rank_word(nvme_geometry, ssm_pools.tier_home),
    )?;
    if let Some(head) = &glm5_mtp_head {
        head.allocate_private_kv(num_kv_blocks, gpu.as_ref())?;
    }
    let _max_kv_tokens = num_kv_blocks * kv_block_size;
    // Phase 6.1.f / 6.2.c — when --high-speed-swap is on with HBM-shrink, the
    // production KV cache only has to fit the per-seq HBM window, not the full
    // sequence (older blocks live on disk). Compare against `cache_blocks_per_seq`
    // in that mode; the legacy "blocks per max_seq_len" check is invalid for
    // HBM-shrunk pools by design.
    let blocks_per_seq = match hss_cache_blocks_per_seq {
        Some(cap) => cap as usize,
        None => max_seq_len.div_ceil(kv_block_size),
    };
    let max_concurrent = num_kv_blocks / blocks_per_seq.max(1);
    if max_concurrent < max_batch_size {
        // Suggest a max_seq_len that lets the requested batch size fit.
        let suggested_max_seq_len = (num_kv_blocks / max_batch_size.max(1)) * kv_block_size;
        // The check is WORST-CASE: it assumes every concurrent sequence reaches
        // --max-seq-len. With paged KV (blocks allocated on demand) that almost
        // never holds for real agent traffic (mixed/shorter sequences), so a high
        // --max-seq-len (e.g. 64K for long agent contexts) needlessly caps
        // --max-batch-size. Overcommit (DEFAULT ON since wave 10: config of
        // record for the native bs=32 rung) downgrades the hard error to a
        // warning: the scheduler admits up to max_batch_size and the pool fills on
        // demand (a genuinely over-long burst gets back-pressured by the block
        // allocator, not a boot-time refusal). Kill switch: ATLAS_KV_OVERCOMMIT=0
        // (or =false) restores the boot-time hard refusal. Value is parsed, not
        // presence-checked.
        let overcommit = !matches!(
            std::env::var("ATLAS_KV_OVERCOMMIT").as_deref(),
            Ok("0") | Ok("false")
        );
        if overcommit {
            tracing::warn!(
                "KV OVERCOMMIT: pool fits {} seq(s) at full --max-seq-len={} but \
                 --max-batch-size={} requested ({} block(s)/seq, {} block(s) total). \
                 Paged KV allocates on demand; long-context bursts are back-pressured \
                 at the block allocator, not refused at boot.",
                max_concurrent,
                max_seq_len,
                max_batch_size,
                blocks_per_seq,
                num_kv_blocks,
            );
        } else {
            anyhow::bail!(
                "KV cache can hold at most {} concurrent sequence(s) at --max-seq-len={}, \
                 but --max-batch-size={} was requested. \
                 KV pool has {} block(s) of {} tokens each; each sequence needs {} block(s). \
                 Try --max-seq-len {} (keeps max_batch_size={}), reduce --max-batch-size, \
                 or unset ATLAS_KV_OVERCOMMIT=0 to allow on-demand paged allocation (default).",
                max_concurrent,
                max_seq_len,
                max_batch_size,
                num_kv_blocks,
                kv_block_size,
                blocks_per_seq,
                suggested_max_seq_len.max(kv_block_size),
                max_batch_size,
            );
        }
    }
    // The balloon raises peak allocation during this claim by the reserve
    // (4.1 GB on Flash-Next). Where the driver won't hand out memory it
    // reports as free (Windows gfx1151: a 102 MB KV pool alloc failed with
    // 12 GB "free"), release the balloon and retry: the pre-balloon behavior.
    let mut balloon = balloon;
    let new_kv_cache = |config, placement| match &window_plan {
        Some(window) => {
            PagedKvCache::new_windowed(config, num_kv_blocks, window.clone(), gpu.as_ref())
        }
        None => glm::new_kv_cache(
            config,
            num_kv_blocks,
            gpu.as_ref(),
            glm_cache_plan,
            v_aliases_k,
            placement,
        ),
    };
    let mut kv_cache = match new_kv_cache(kv_config.clone(), kv_placement.clone()) {
        Ok(kv) => kv,
        Err(e) if balloon.is_some() => {
            tracing::warn!(
                "KV pool alloc failed with the reserve balloon held ({e}); \
                 releasing the balloon and retrying"
            );
            if let Some(ptr) = balloon.take() {
                gpu.free(ptr)?;
            }
            new_kv_cache(kv_config, kv_placement)?
        }
        Err(e) => return Err(e),
    };

    if let Some(index) = sparse_index {
        kv_cache.attach_sparse_index_with_tail_slots(index, tail_slots, gpu.as_ref())?;
    }
    kv_nvme::attach(
        &mut kv_cache,
        prefix_cache.as_ref(),
        gpu.as_ref(),
        comm.as_deref().map_or(0, |c| c.rank()),
        ssm_pools.tier_home,
    )?;

    // Release the reserve balloon: everything after this point (Marconi
    // snapshot pool, SSM decode states, drafter KV, NVFP4 staging) allocates
    // into the contiguous region it held instead of the fragmented tail.
    if let Some(ptr) = balloon
        && let Err(e) = gpu.free(ptr)
    {
        tracing::warn!("startup reserve balloon free failed: {e}");
    }

    // ── Step 6: Assemble model ──
    // Capture pointers for any post-construction sharing (DFlash drafter
    // shares embed_tokens + lm_head with the target). DenseWeight is Copy
    // so this clones the device pointer cheaply.
    // NVFP4 lm_head (Copy) shared with the DFlash drafter so its final logits
    // GEMM uses w4a16 instead of a BF16 dense_gemm on NVFP4-packed bytes.

    // The BF16 lm_head is only ever a fallback: every logits producer prefers
    // the NVFP4 head when it exists (impl_a3::lm_head, the lm_head_batched
    // arm, the decode_b2 prefill-logits arm, and the DFlash drafter whose
    // lm_head_shared is guarded by lm_head_nvfp4.is_none()). On NVFP4-head
    // targets the BF16 copy (~vocab x hidden x 2 B) is provably dead weight —
    // free it and NULL the stored pointer so no later fallback can
    // dereference freed memory. Only when the NVFP4 head does not live in
    // that buffer (pre-packed checkpoints) and it is not the tied embedding.
    //
    // Not when an MTP drafter captured the BF16 head above: `q4e_mtp_lm_head`
    // and `v4_mtp_lm_head` are copies of this pointer, taken before this point,
    // and the drafters project with it. Freeing it made Qwen3.8-Flash-Next's
    // first propose read freed memory under `--lm-head-dtype nvfp4` (#264:
    // illegal address in run_mtp_propose_multi; the fp8 and bf16 heads never
    // reach this free, and NUM_DRAFTS=0 never reads the head).
    let drafter_holds_bf16_head =
        q4e_mtp_loaded || v4_mtp_module.is_some() || glm5_mtp_head.is_some() || ling_mtp.is_some();
    let lm_head = if !drafter_holds_bf16_head
        && super::lm_head_setup::bf16_lm_head_is_dead(
            lm_head.weight,
            lm_head_nvfp4.as_ref(),
            embed.weight,
        ) {
        if let Err(e) = gpu.free(lm_head.weight) {
            tracing::warn!("lm_head BF16 intermediate free failed: {e}");
        }
        // The buffer is the store's `lm_head.weight` tensor: without this the
        // store frees it again at teardown (`cuMemFree lm_head.weight status 1`
        // on every Ripple-65B shutdown).
        store.mark_freed_elsewhere(&[lm_head.weight])?;
        crate::weight_map::DenseWeight {
            weight: spark_runtime::gpu::DevicePtr::NULL,
        }
    } else {
        lm_head
    };

    let mut model = TransformerModel::new(
        config,
        embed,
        final_norm,
        lm_head,
        lm_head_nvfp4,
        lm_head_fp8,
        mtp_lm_head_nvfp4,
        layers,
        buffers,
        kv_cache,
        mtp_weights,
        gpu,
        max_seq_len,
        max_batch_size,
        effective_mtp_quant,
        use_speculative,
        prefix_cache,
        mtp_vocab_size,
        comm,
        self_speculative,
        vision_encoder,
        ssm_cache_slots,
        ssm_checkpoint_interval,
        ssm_pools,
    )?;
    model.set_dflash_warm_store(dflash_warm_store);
    if let Some(arena) = pipe_arena {
        model.set_prefill_pipe(arena)?;
    }

    if let Some(head) = ling_mtp {
        model.set_dflash_proposer(std::sync::Arc::new(head));
        tracing::info!("Ling native MTP enabled (one checkpoint MLA + MoE predictor)");
    }
    if let Some(head) = glm5_mtp_head {
        model.set_dflash_proposer(std::sync::Arc::new(head));
        tracing::info!("GLM-5 native MTP speculative decoding: ENABLED (single full-rank module)");
    }

    // ── Step 6b: DeepSeek-V4 MTP proposer (optional, post-construction) ──
    //
    // Built here (not inside `new()`, which only knows the Qwen-shaped
    // `MtpWeights`) because it needs the model's owned GPU backend, the
    // resolved draft NVFP4 head, and the shared embedding. Installed via the
    // existing proposer setter. DFlash (below) is CLI-exclusive with
    // `--speculative`, so the two never both install.
    if let Some(v4_module) = v4_mtp_module {
        match crate::layers::DeepseekV4MtpHead::new(
            v4_module,
            v4_mtp_embed,
            v4_mtp_lm_head,
            model.config_ref(),
            model.gpu_backend(),
            mtp_vocab_size,
            max_seq_len,
        ) {
            Ok(head) => {
                model.set_dflash_proposer(std::sync::Arc::new(head));
                tracing::info!("DeepSeek-V4 MTP speculative decoding: ENABLED (single-module)");
            }
            Err(e) => tracing::warn!(
                "Failed to build DeepSeek-V4 MTP proposer: {e:#}. Speculative decoding disabled."
            ),
        }
    }

    if let Some(draft) = dsv41_draft {
        let draft = std::sync::Arc::new(draft);
        match model.config_ref().ep_rank {
            0 => model.set_dflash_proposer(draft),
            _ => model.set_draft_assist(draft),
        }
        tracing::info!("DeepSeek-V4.1 draft head: ENABLED, a part on every rank");
    }
    if let Some(pick) = dsv41_head_pick {
        model.set_head_pick(pick);
        tracing::info!("DeepSeek-V4.1 head: a greedy step picks its largest logit");
    }

    // ── Step 6c: Qwen3.8-Flash-Next MTP proposer (optional) ──
    //
    // Same shape as 6b: the module holds a reused trunk layer, and the
    // proposer supplies the MTP-specific ends (the per-stream combiner in
    // front, the head mixer behind).
    //
    // ATLAS_QWEN4EXP_MTP_DRAFT_TP: on the TP2 pair the worker builds the same
    // draft head and projects half of each batched propose's
    // (`layers::qwen4exp_mtp::draft_tp`); it proposes nothing.
    let (q4e_draft_tp, rank) = {
        let c = model.config_ref();
        let pair = c.tp_world_size == 2 && c.ep_world_size == 2;
        let on = c.model_type == "qwen4_exp" && use_speculative && pair;
        (
            on && crate::layers::qwen4exp_mtp::draft_tp::requested()?,
            c.ep_rank,
        )
    };
    if q4e_draft_tp && rank != 0 {
        let (vocab, hidden) = {
            let c = model.config_ref();
            (c.vocab_size, c.hidden_size)
        };
        let assist = crate::layers::qwen4exp_mtp::draft_tp::Qwen4ExpDraftAssist::new(
            &q4e_mtp_lm_head,
            vocab,
            hidden,
            mtp_vocab_size,
            model.gpu_backend(),
        )?;
        model.set_draft_assist(std::sync::Arc::new(assist));
        tracing::info!("qwen4_exp MTP draft head installed on rank {rank} to serve draft TP");
    }
    if let Some(q4e_module) = q4e_mtp_module {
        // Ported from Enntity/atlas 23350fb (AGPL-3.0-only).
        crate::layers::qwen4exp_mtp::qwen4exp_mtp_prompt::check_exclusive()?;
        match crate::layers::Qwen4ExpMtpHead::new(
            q4e_module,
            q4e_mtp_embed,
            q4e_mtp_lm_head,
            model.gpu_backend(),
            mtp_vocab_size,
            max_seq_len,
        ) {
            Ok(mut head) => {
                if q4e_draft_tp {
                    head.enable_draft_tp(model.gpu_backend())?;
                }
                model.set_dflash_proposer(std::sync::Arc::new(head));
                tracing::info!(
                    "qwen4_exp MTP speculative decoding: ENABLED (single module, \
                     reused full-attention body)"
                );
            }
            Err(e) => {
                if crate::weight_loader::qwen4_exp::mode::selected()?.is_some() {
                    return Err(e.context("Qwen serving mode requires a working MTP proposer"));
                }
                tracing::warn!(
                    "Failed to build qwen4_exp MTP proposer: {e:#}. Speculative decoding disabled."
                );
            }
        }
    }

    // ── Step 7: DFlash drafter (optional, post-construction) ──
    //
    // Loaded last because it depends on the target's `embed_tokens` and
    // `lm_head` pointers (the drafter checkpoint omits these — they're
    // shared at runtime, mirroring vLLM PR #40898's `skip_substrs` flow).
    // ── Step 8: LoRA adapter install (optional, post-construction) ──
    // The pool/tables were loaded up top (pre-KV-sizing); this walk copies
    // the per-layer pairs into the layer structs. M0: layers only STORE the
    // adapter — base output is unchanged until the M1 compute insertions.
    // MUST run before any Lightning product setter below: the setter's
    // structural gate rejects LoRA-backed targets, so installing adapters
    // first makes that precondition observable instead of bypassable.
    model.set_lora_weights(lora_weights)?;

    // A worker rank carries the drafter config only; the head proposes.
    if let Some(mut head) = dflash_head {
        if let Some(twin) = model.lm_head_nvfp4_t_ref() {
            head.set_lm_head_nvfp4_t(twin, model.gpu_backend());
        }
        // ATLAS_GLM_DRAFT_TP: on the TP2 pair or the TP4 chain every
        // rank holds the drafter and computes its share of a propose;
        // a worker's copy serves its share and proposes nothing.
        let (rank, ranks, split_ranks) = {
            let c = model.config_ref();
            (c.ep_rank, c.ep_world_size, crate::layers::moe::glm_tp_ep(c))
        };
        let split = crate::layers::dflash_head::rank_split::requested()?
            .filter(|_| split_ranks && !lightning_dspark_admitted);
        if let Some(parts) = split {
            let batch = crate::layers::dflash_head::rank_split::batch_requested()?;
            let ctx = crate::layers::dflash_head::rank_split::ctx_requested()?;
            let topk = crate::layers::dflash_head::rank_split::topk_requested()?;
            head.enable_rank_split(parts, batch, ctx, topk, ranks, model.gpu_backend())?;
        }
        if rank != 0 {
            anyhow::ensure!(
                split.is_some(),
                "rank {rank} loaded a drafter it cannot use: ATLAS_GLM_DRAFT_TP \
                 needs the generic DFlash drafter on the TP2 pair or the TP4 chain"
            );
            model.set_draft_assist(std::sync::Arc::new(head));
            tracing::info!("DFlash drafter installed on rank {rank} to serve split proposes");
        } else {
            match lightning_dspark_policy {
                Some(policy) => {
                    model.set_lightning_dspark_proposer(std::sync::Arc::new(head), policy)?
                }
                None => model.set_dflash_proposer(std::sync::Arc::new(head)),
            }
            tracing::info!(
                "{} drafter installed as the active proposer",
                if lightning_dspark_admitted {
                    "Lightning DSpark"
                } else {
                    "DFlash"
                }
            );
        }
    } else if dflash_weights_missing {
        if lightning_dspark_admitted {
            anyhow::bail!(
                "Lightning DSpark admission passed but required drafter weights were not loaded"
            );
        }
        tracing::warn!("Generic DFlash drafter store had no fc.weight — proposer not installed");
    }

    if let Some(ngram) = ngram_embed {
        model.set_ngram_embedding(ngram);
    }
    // Every layer has taken the pointers it needs; hand the ledger to the model
    // so `teardown` can free the weights. Dropping it here — which is what used
    // to happen — orphaned the memory: live, referenced by the layers, with
    // nothing owning the ability to release it.
    model.adopt_weight_store(store);
    Ok(Box::new(model))
}

/// Return load-time glibc heap arenas to the OS before unified-memory KV sizing
/// queries `MemAvailable`. No-op off Linux glibc.
fn trim_host_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        malloc_trim(0);
    }
}
