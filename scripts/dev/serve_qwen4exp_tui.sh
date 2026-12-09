#!/usr/bin/env bash
# Serve Qwen3.8-Flash-Next (qwen4_exp architecture), not Qwen4-35B-A3B.
# The two share the qwen4_exp model code, but this script serves the ~180B
# Flash-Next checkpoint with --kernel-target qwen3.8-flash-next. For
# Qwen4-35B-A3B run `spark serve RadixArk/Qwen4-35B-A3B-NVFP4` (README,
# "Qwen4-35B-A3B"): the engine applies that model's recipe itself.
#
# This serves: mHC highway on all 48 layers, PLE at model layer 1, QSA decode
# and prefill selection, vision, CUDA graphs, prefix caching, C>1.
#
# PLE SCRATCH IS SIZED FROM THE SERVE CONFIG, NOT AN ENV VAR. The engine
# derives its floor from the per-step token budget (--max-prefill-tokens,
# capped at --max-seq-len; floor 2048), so a
# 2191-token prompt no longer fails layer 1 by default. ATLAS_PLE_MAX_TOKENS
# is now only an override to trade PLE headroom for KV memory; setting it
# below the derived floor logs a warning and risks refused prefills. This
# script still sets it explicitly (9500 above 8192) as a harmless override.
#
# PRIMARY CHECKPOINT is the Inferact NVFP4 release. Against RadixArk's it has
# the same architecture and the same per-expert ModelOpt NVFP4 layout, but
# keeps the PLE n-gram tables in BF16 rather than FP8 — simpler to load (no
# dequant) and more accurate (on LongCat, BF16 n-gram rows measured 0.0050
# error against the reference vs FP8's 0.0247). It costs 170 GB on disk
# against 126 GB, but its RESIDENT footprint is smaller (74.9 vs 78.2 GB)
# because its MTP experts are quantized.
#
#   ./scripts/dev/serve_qwen4exp_tui.sh                       # Flash-Next (Inferact), port 8889
#   QWEN4EXP_PATH=/path/to/radixark-flash-next ./scripts/dev/serve_qwen4exp_tui.sh
#
# ONE Atlas instance at a time: --gpu-memory-utilization RESERVES its whole
# fraction up front, so a second server fails its OOM pre-flight.
set -euo pipefail
cd "$(dirname "$0")/../.."

SNAP="${QWEN4EXP_PATH:-/tank/hf/hub/models--Inferact--Qwen3.8-Flash-Next-NVFP4/snapshots/129972269565f7f4f664fdf8dd42268d3bbda9fd}"
if [[ ! -f "$SNAP/config.json" ]]; then
  echo "Qwen3.8-Flash-Next checkpoint not found at: $SNAP" >&2
  echo "Override with QWEN4EXP_PATH=/path/to/snapshot" >&2
  exit 1
fi

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/home/ms/nccl/build/lib"
# INFO so the namespace audit, the placeholder-norm warning and the alloc
# ledger are all visible — the whole point of a load-only run.
export RUST_LOG="${RUST_LOG:-info}"
# PLE scratch is sized from this, not from max_position_embeddings.
MAX_SEQ_LEN="${MAX_SEQ_LEN:-8192}"
if (( MAX_SEQ_LEN > 8192 )); then
  export ATLAS_PLE_MAX_TOKENS="${ATLAS_PLE_MAX_TOKENS:-9500}"
  echo "  chunked prefill possible (max-seq-len $MAX_SEQ_LEN) -> ATLAS_PLE_MAX_TOKENS=$ATLAS_PLE_MAX_TOKENS"
else
  export ATLAS_PLE_MAX_TOKENS="${ATLAS_PLE_MAX_TOKENS:-$MAX_SEQ_LEN}"
fi

# KV is BF16 without a flag: the qwen3.8-flash-next MODEL.toml sets
# `default_kv_dtype = "bf16"`, which the engine applies when
# --kv-cache-dtype is not passed (serve_phases/kv_cache.rs), matching the
# vendored recipe (`tests/fixtures/recipes/qwen3.8-flash-next/
# qwen3.8-flash-next-nvfp4.yaml`). Do not pass `--kv-cache-dtype fp8`: this
# checkpoint ships NO k_scale/v_scale, so the scales default to 1.0 and clip
# into E4M3's [-448, 448], which costs coherence at long context.
echo "Qwen3.8-Flash-Next (qwen4_exp; not Qwen4-35B-A3B)  ->  port ${PORT:-8889}"
echo "  mHC highway + PLE n-gram LIVE (NFS shard prefetch on: /tank is NFS-mounted)"
echo "  checkpoint: $SNAP"
exec target/release/spark serve \
  --model-from-path "$SNAP" \
  --model-name "${MODEL_NAME:-qwen4exp}" \
  --kernel-target qwen3.8-flash-next \
  --bind "${BIND:-127.0.0.1}" \
  --port "${PORT:-8889}" \
  --max-seq-len "$MAX_SEQ_LEN" \
  --max-num-seqs "${MAX_NUM_SEQS:-4}" \
  --max-batch-size "${MAX_BATCH_SIZE:-4}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.80}" \
  --fast-load-prefetch-shards \
  --enable-prefix-caching \
  --default-chat-template-kwargs "${REASONING_KWARGS:-{\"reasoning_effort\":\"low\"}}" \
  "$@"
