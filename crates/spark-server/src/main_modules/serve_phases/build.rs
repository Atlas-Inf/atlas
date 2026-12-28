// SPDX-License-Identifier: AGPL-3.0-only

//! Model factory call, prefix-cache + high-speed-swap setup, and the
//! rank > 0 EP worker entry point.

use anyhow::{Context, Result};

use atlas_core::config::ModelConfig;

use crate::cli;

pub(crate) fn checked_dflash_num_drafts(gamma: usize) -> Result<usize> {
    let num_drafts = gamma
        .checked_sub(1)
        .ok_or_else(|| anyhow::anyhow!("DFlash/DSpark gamma must be at least 2, found {gamma}"))?;
    anyhow::ensure!(
        num_drafts > 0,
        "DFlash/DSpark gamma must be at least 2, found {gamma}"
    );
    Ok(num_drafts)
}

/// Whether the self-speculative lane runs, or an error when it was asked for
/// on a model that cannot support it.
///
/// Self-speculation drafts by running the ATTENTION layers only and then
/// rewinds `seq_len` / `tokens`, on the premise that nothing else moved. That
/// premise fails for a model with per-sequence aux state on the attention
/// side (QSA indexer cursors, PLE n-gram history — `Model::requires_aux_state`):
/// the draft pass advances it, nothing rewinds it, and the verify that follows
/// fails its position check — on the first speculative step of every request.
/// The operator asked for the flag, so refuse loudly instead of serving a lane
/// that errors, or silently turning it off.
pub(crate) fn self_spec_supported(
    requested: bool,
    model_has_it: bool,
    requires_aux_state: bool,
) -> Result<bool> {
    anyhow::ensure!(
        !(requested && model_has_it && requires_aux_state),
        "--self-speculative is not supported on this model: its draft pass advances per-sequence \
         aux state (QSA indexer / PLE history) that the self-speculative rollback does not rewind. \
         Use --speculative (MTP) instead."
    );
    Ok(requested && model_has_it)
}

/// Floor SSM snapshot slots so a full-context prefill does not drop Marconi
/// checkpoints (`SSM snapshot pool exhausted`). `--ssm-cache-slots 0` still
/// disables the pool. Every rank must resolve the same count
/// (`topology::rank_settings`).
///
/// A checkpoint fires only at a prefill CHUNK end whose block index is a
/// multiple of the interval (`prefill_b_save_checkpoint`: the interval
/// filters chunk boundaries, it does not create them), so consecutive
/// checkpoints are at least `max(interval * block_size, chunk)` tokens apart.
/// Sizing by the interval alone over-provisioned by chunk / interval: at
/// --max-seq-len 262144 with 16K chunks, 72 slots where 24 cover a prompt,
/// 2.8 GB of GPU memory per rank on Qwen3.8-Flash-Next TP2 that the KV pool
/// could not use. Smaller chunks (mixed steps) can checkpoint more densely;
/// a full pool then reclaims the LRU cached snapshot or skips that one
/// checkpoint, which costs recompute on a partial prefix hit, nothing more.
pub(super) fn resolve_ssm_cache_slots_for(args: &cli::ServeArgs, aux_only: bool) -> usize {
    // ATLAS_QWEN4EXP_SNAPSHOT_SLOTS: exactly that many (`ssm_snapshot_budget`).
    if let Some(n) = spark_model::model::ssm_snapshot_budget::snapshot_slots_requested() {
        return n;
    }
    let requested = args.ssm_cache_slots;
    if requested == 0 || args.ssm_checkpoint_interval == 0 || args.block_size == 0 {
        return requested;
    }
    // The SSM prefill chunk (`preflight`): --max-prefill-tokens, 8192 unset.
    let chunk = match args.max_prefill_tokens {
        0 => 8192,
        n => n,
    }
    .min(args.max_seq_len.max(1));
    let tok_per = (args.ssm_checkpoint_interval * args.block_size).max(chunk);
    let needed = args
        .max_seq_len
        .div_ceil(tok_per)
        .saturating_add(8)
        .min(512);
    // Aux-only Marconi pools (`num_ssm_layers == 0`, e.g. DeepSeek-V4.1) hold
    // 0 B of GPU SSM state per slot and cap host aux via `ssm_snapshot_budget`;
    // 256 slots avoid cross-session eviction churn under multi-turn traffic.
    let aux_floor = if aux_only { 256 } else { 0 };
    requested.max(needed).max(aux_floor)
}

pub(crate) fn build_prefix_cache(
    args: &cli::ServeArgs,
    config: &ModelConfig,
) -> Box<dyn spark_runtime::prefix_cache::PrefixCache> {
    if args.enable_prefix_caching
        && !config.kv_only_prefix_cache_is_safe()
        && !config.aux_prefix_state()
    {
        tracing::warn!(
            "Prefix caching: DISABLED for {} because the cache does not yet preserve its \
             per-sequence state (compressed DeepSeek V4's pool/ring) required for exact reuse",
            config.model_type
        );
        return Box::new(spark_runtime::prefix_cache::NoPrefixCaching);
    }
    if args.enable_prefix_caching {
        if args.high_speed_swap {
            tracing::info!(
                "Prefix caching: ENABLED (radix tree, with --high-speed-swap disk-side refcounts)"
            );
        } else {
            tracing::info!("Prefix caching: ENABLED (radix tree)");
        }
        Box::new(spark_runtime::radix_tree::RadixTree::new())
    } else {
        tracing::info!("Prefix caching: disabled");
        Box::new(spark_runtime::prefix_cache::NoPrefixCaching)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_model(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    store: spark_runtime::weights::WeightStore,
    gpu: Box<dyn spark_runtime::gpu::GpuBackend>,
    max_batch_tokens: usize,
    kv_dtype: spark_runtime::kv_cache::KvCacheDtype,
    inference_reserve: usize,
    layer_dtypes: Vec<spark_runtime::kv_cache::KvCacheDtype>,
    hss_cache_blocks_per_seq: Option<u32>,
    prefix_cache: Box<dyn spark_runtime::prefix_cache::PrefixCache>,
    comm: Option<std::sync::Arc<dyn spark_comm::CommBackend>>,
    dflash_args: Option<spark_model::factory::DflashBuildArgs<'_>>,
    lora_args: Option<spark_model::factory::LoraBuildArgs<'_>>,
    nllb_lang: Option<(u32, u32)>,
    nllb_lora_dir: Option<std::path::PathBuf>,
) -> Result<Box<dyn spark_model::traits::Model>> {
    let mtp_quant: spark_model::layers::MtpQuantization = args
        .mtp_quantization
        .parse()
        .context("Invalid --mtp-quantization value")?;
    let aux_only = config.aux_prefix_state() && config.num_ssm_layers() == 0;
    let ssm_cache_slots = resolve_ssm_cache_slots_for(args, aux_only);
    let env_slots = spark_model::model::ssm_snapshot_budget::snapshot_slots_requested();
    if ssm_cache_slots > args.ssm_cache_slots && env_slots.is_none() {
        tracing::warn!(
            "raising --ssm-cache-slots {} → {ssm_cache_slots} so Marconi \
             snapshots cover --max-seq-len={} ({} tok/snapshot). \
             Pass a larger --ssm-cache-slots to override the cap (512).",
            args.ssm_cache_slots,
            args.max_seq_len,
            args.ssm_checkpoint_interval * args.block_size,
        );
    }
    spark_model::factory::build_model(
        config.clone(),
        store,
        gpu,
        max_batch_tokens,
        args.block_size,
        args.max_seq_len,
        args.max_batch_size,
        mtp_quant,
        args.speculative || args.dflash,
        prefix_cache,
        args.mtp_vocab,
        comm,
        args.self_speculative || args.ngram_speculative,
        if args.dflash {
            checked_dflash_num_drafts(args.resolved_dflash_gamma())?
        } else {
            args.resolved_num_drafts()
        },
        kv_dtype,
        inference_reserve,
        args.gpu_memory_utilization,
        ssm_cache_slots,
        layer_dtypes,
        args.ssm_checkpoint_interval,
        hss_cache_blocks_per_seq,
        dflash_args,
        lora_args,
        nllb_lang,
        nllb_lora_dir,
    )
    .context("Failed to build model")
}

pub(crate) fn build_high_speed_swap_config(
    args: &cli::ServeArgs,
) -> Result<Option<spark_storage::HighSpeedSwapConfig>> {
    if !args.high_speed_swap {
        return Ok(None);
    }
    let dir = args
        .high_speed_swap_dir
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from("/var/tmp/atlas-hsw"));
    let bytes_gb = args.high_speed_swap_gb.unwrap_or(64);
    let resident_blocks = args.high_speed_swap_resident_blocks.unwrap_or(8192);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        anyhow::bail!(
            "--high-speed-swap: failed to create dir {}: {e}",
            dir.display()
        );
    }
    let cfg = spark_storage::HighSpeedSwapConfig {
        dir,
        bytes: bytes_gb * (1 << 30),
        resident_blocks,
        rank: args.high_speed_swap_rank,
        qd: args.high_speed_swap_qd,
        graph: args.high_speed_swap_graph.unwrap_or(true),
        projection_seed: 0xCAFE_F00D,
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

pub(crate) fn validate_head_high_speed_swap(
    args: &cli::ServeArgs,
    early_high_speed_swap_cfg: &Option<spark_storage::HighSpeedSwapConfig>,
    swap_space_gb: usize,
) -> Result<Option<spark_storage::HighSpeedSwapConfig>> {
    let Some(cfg) = early_high_speed_swap_cfg.as_ref() else {
        return Ok(None);
    };
    if swap_space_gb > 0
        && cfg.dir.canonicalize().ok().as_deref()
            == std::path::Path::new("/tmp/atlas-swap")
                .canonicalize()
                .ok()
                .as_deref()
    {
        let _ = args;
        anyhow::bail!(
            "--high-speed-swap-dir must not be /tmp/atlas-swap (already used \
             by --swap-space-gb sequence-level fallback)"
        );
    }
    tracing::info!(
        "--high-speed-swap enabled: dir={}, budget={} GiB, scratch={} blocks, \
         rank={}, qd={}, graph={}",
        cfg.dir.display(),
        cfg.bytes / (1 << 30),
        cfg.resident_blocks,
        cfg.rank,
        cfg.qd,
        cfg.graph,
    );
    Ok(Some(cfg.clone()))
}

pub(crate) fn maybe_run_ep_worker(
    args: &cli::ServeArgs,
    model: &mut Option<Box<dyn spark_model::traits::Model>>,
    early_high_speed_swap_cfg: &Option<spark_storage::HighSpeedSwapConfig>,
) -> Result<bool> {
    if args.rank == 0 {
        return Ok(false);
    }
    let rank = args.rank;
    let model_owned = model.take().expect("EP worker requires owned model");
    let model_has_proposer = model_owned.has_proposer();
    if !args.speculative && !args.self_speculative && !args.ngram_speculative && model_has_proposer
    {
        let override_set = matches!(
            std::env::var("ATLAS_ALLOW_SPEC_MISMATCH").as_deref(),
            Ok("1") | Ok("true")
        );
        if !override_set {
            anyhow::bail!(
                "EP worker (rank {rank}) started WITHOUT any --speculative flag, \
                 but this checkpoint has MTP weights and the head will likely use them. \
                 Mirror the head's --speculative / --mtp-quantization / --num-drafts \
                 flags here, or set ATLAS_ALLOW_SPEC_MISMATCH=1 if the head is also \
                 non-speculative."
            );
        }
        tracing::warn!(
            "EP worker (rank {rank}) running WITHOUT speculative flags but \
             ATLAS_ALLOW_SPEC_MISMATCH=1 — head must NOT issue MTP commands."
        );
    } else if !model_has_proposer
        && !args.speculative
        && !args.self_speculative
        && !args.ngram_speculative
    {
        tracing::info!(
            "EP worker (rank {rank}): checkpoint has no MTP weights; \
             spec-mismatch guard auto-skipped (head can't use MTP either)."
        );
    }
    let worker_hss_cfg = early_high_speed_swap_cfg.clone();
    // Copy primitives out of `args` so the worker thread (which is
    // `'static`) doesn't capture the function-scoped `&ServeArgs` ref.
    let max_batch_size = args.max_batch_size;
    let handle = std::thread::spawn(move || {
        model_owned
            .bind_gpu_to_thread()
            .expect("Failed to bind GPU to EP worker thread");
        if let Some(cfg) = worker_hss_cfg {
            match model_owned.high_speed_swap_dims() {
                Some(dims) => {
                    if let Err(e) = spark_storage::install_local(rank as u64, cfg, dims) {
                        tracing::error!(
                            "EP worker (rank {rank}): --high-speed-swap install failed: {e:#}"
                        );
                    } else {
                        tracing::info!(
                            "EP worker (rank {rank}): --high-speed-swap orchestrator installed"
                        );
                    }
                }
                None => {
                    tracing::warn!(
                        "EP worker (rank {rank}): --high-speed-swap requested but model \
                         does not expose high_speed_swap_dims; skipping install"
                    );
                }
            }
        }
        // Slots vec sized to match the head's scheduler `max_batch_size`.
        // Pre-allocate every slot. The head only emits `0xFFFFFFF1`
        // (free+realloc) on lifecycle events — sequence finish/error —
        // not on first use, so a fresh `prefill_a_step` for slot N
        // arrives as `0xFFFFFFF0` with no prior alloc broadcast. Under v1
        // (max_batch_size=1) this is just slot 0, matching the legacy
        // behavior. Under v2 (max_batch_size>1) every slot must be
        // populated up front for the same reason.
        //
        // Both ranks' SSM pools start with the same free-list ordering
        // (see ssm_pool.rs: `(0..max_slots).rev().collect()` + `pop()`),
        // so pre-allocating in `0..max_batch_size` order on the worker
        // means `slots[i].slot_idx == i` — matching the slot ids the
        // head's `alloc_sequence` returns for its Nth claim.
        let mut slots: Vec<Option<spark_model::traits::SequenceState>> =
            (0..max_batch_size).map(|_| None).collect();
        for slot in slots.iter_mut() {
            *slot = Some(
                model_owned
                    .alloc_sequence()
                    .expect("Failed to allocate EP worker sequence"),
            );
        }
        tracing::info!(
            "EP worker ready (rank {rank}, {} slots), waiting for commands",
            slots.len()
        );
        loop {
            match model_owned.ep_worker_step(&mut slots) {
                Ok(true) => {}
                Ok(false) => {
                    crate::ep_peer_lifeline::expect_peer_exit();
                    break;
                }
                // Every rank raised this at the same point of the same
                // request (`spark_model::request_local`): the communicator is
                // in step, and the head fails the request and resets this
                // slot (0xFFFFFFF1). One bad prompt must not end the pair.
                Err(e) if spark_model::request_local::is_request_local(&e) => {
                    tracing::warn!("EP worker: request failed on every rank: {e:#}");
                }
                Err(e) => {
                    // An EP worker error may follow a failed collective.  A
                    // local break leaves the rank alive and lets the head
                    // issue another collective against a dead peer, which
                    // turns a reportable failure into an indefinite hang.
                    // Use the existing fail-fast propagation path so every
                    // rank/process exits together after communicator state is
                    // uncertain.
                    tracing::error!("EP worker fatal error: {e:#}; terminating rank");
                    crate::ep_peer_lifeline::terminate();
                }
            }
        }
        for slot in slots.iter_mut() {
            if let Some(seq) = slot.as_mut() {
                let _ = model_owned.free_sequence(seq);
            }
        }
        tracing::info!("EP worker stopped (rank {rank})");
    });
    handle.join().expect("EP worker thread panicked");
    Ok(true)
}

#[cfg(test)]
mod prefix_cache_tests {
    use atlas_core::config::ModelConfig;
    use clap::Parser;

    use super::build_prefix_cache;
    use crate::cli::ServeArgs;

    fn enabled_args() -> ServeArgs {
        ServeArgs::parse_from(["spark", "--enable-prefix-caching"])
    }

    #[test]
    fn safe_model_keeps_requested_prefix_cache() {
        let cache = build_prefix_cache(&enabled_args(), &ModelConfig::qwen3_next_80b_nvfp4());
        assert!(cache.is_active());
    }

    #[test]
    fn compressed_deepseek_v4_disables_incomplete_prefix_cache() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "deepseek_v4".to_string();
        config.compress_ratios = vec![0, 4, 128];

        let cache = build_prefix_cache(&enabled_args(), &config);
        assert!(!cache.is_active());
    }
}

#[cfg(test)]
mod self_spec_tests {
    use super::self_spec_supported;

    #[test]
    fn the_lane_runs_only_when_asked_for_and_available() {
        assert!(!self_spec_supported(false, false, false).unwrap());
        assert!(!self_spec_supported(false, true, false).unwrap());
        assert!(!self_spec_supported(true, false, false).unwrap());
        assert!(self_spec_supported(true, true, false).unwrap());
    }

    #[test]
    fn aux_state_models_refuse_the_flag_and_nothing_else() {
        let err = self_spec_supported(true, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--self-speculative is not supported"), "{err}");
        assert!(err.contains("--speculative (MTP)"), "{err}");
        // Not requested, or not built with it: aux state is irrelevant.
        assert!(!self_spec_supported(false, true, true).unwrap());
        assert!(!self_spec_supported(true, false, true).unwrap());
        assert!(!self_spec_supported(false, false, true).unwrap());
    }
}

#[cfg(test)]
mod ssm_slot_floor_tests {
    use clap::Parser;

    use super::resolve_ssm_cache_slots_for;
    use crate::cli::ServeArgs;

    fn slots(extra: &[&str]) -> usize {
        let mut argv = vec!["spark"];
        argv.extend_from_slice(extra);
        resolve_ssm_cache_slots_for(&ServeArgs::parse_from(argv), false)
    }

    #[test]
    fn the_floor_follows_the_checkpoint_spacing_not_the_interval() {
        // 16K chunks over a 256K context: 16 chunk-end checkpoints + 8.
        let long = ["--max-seq-len", "262144", "--max-prefill-tokens", "16384"];
        assert_eq!(slots(&long), 24);
        // Default 8K chunks: 32 + 8.
        assert_eq!(slots(&["--max-seq-len", "262144"]), 40);
        // A chunk below the interval leaves the interval as the spacing.
        assert_eq!(
            slots(&["--max-seq-len", "262144", "--max-prefill-tokens", "2048"]),
            64 + 8
        );
        // Short contexts keep the configured 16.
        assert_eq!(slots(&["--max-seq-len", "32768"]), 16);
        // An explicit larger request and 0 (off) are honoured.
        assert_eq!(
            slots(&["--max-seq-len", "262144", "--ssm-cache-slots", "100"]),
            100
        );
        assert_eq!(
            slots(&["--max-seq-len", "262144", "--ssm-cache-slots", "0"]),
            0
        );
        let dsv = ServeArgs::parse_from(["spark", "--max-seq-len", "1048576"]);
        assert_eq!(super::resolve_ssm_cache_slots_for(&dsv, true), 256);
    }
}

#[cfg(test)]
mod dspark_tests {
    use super::checked_dflash_num_drafts;

    #[test]
    fn checked_gamma_derives_k_without_clamping() {
        assert_eq!(checked_dflash_num_drafts(4).unwrap(), 3);
        assert!(checked_dflash_num_drafts(0).is_err());
        assert!(checked_dflash_num_drafts(1).is_err());
    }
}
