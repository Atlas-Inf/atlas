#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# MiniCPM-V-4.7-35B-A3B on Intel Arc Pro B70 (32 GB, Xe2 / bmg-g31).
#
#   scripts/serve-minicpmv-intel-b70.sh [ar|dspark] [extra spark serve args...]
#
# MODEL_DIR (24 GB) comes from the BF16 release, on the CPU:
#   scripts/quantize_moe_experts_nvfp4.py <openbmb/MiniCPM-V-4.7-35B-A3B dir> ~/models/minicpm-v-nvfp4
# DRAFT_DIR is openbmb/MiniCPM-V-4.7-35B-A3B-DSpark as published.
set -euo pipefail

MODE="${1:-ar}"
if [[ $# -gt 0 ]]; then shift; fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPARK_BIN="${SPARK_BIN:-$ROOT_DIR/target/release/spark}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/minicpm-v-nvfp4}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/models/minicpm-v-dspark}"

# One untransposed copy of the experts: the prefill copies would not fit 32 GB.
export ATLAS_MOE_TRANSPOSE=0
export ATLAS_SKIP_MOE_TRANSPOSE=1
export ATLAS_HOLO_FAST_MOE_LAYERS=none
export ATLAS_SSM_DECODE_RING=0
export ATLAS_DISABLE_METRICS=1
export ATLAS_QWEN4EXP_FP8_GDN="${ATLAS_QWEN4EXP_FP8_GDN:-1}"

ARGS=(
    serve "$MODEL_DIR"
    --bind "${HOST:-127.0.0.1}"
    --port "${PORT:-8895}"
    --max-seq-len "${MAX_SEQ:-32768}"
    --max-batch-size "${MAX_BATCH:-8}"
    --max-prefill-tokens "${PREFILL_CHUNK:-2048}"
    --gpu-memory-utilization "${GPU_UTIL:-0.96}"
    --oom-guard-mb 512
    --kv-cache-dtype "${KV_DTYPE:-bf16}"
    --lm-head-dtype "${LM_HEAD_DTYPE:-fp8}"
    --enable-prefix-caching
    --ssm-cache-slots "${SSM_CACHE_SLOTS:-8}"
)
case "$MODE" in
    ar) ;;
    dspark) ARGS+=(--dflash --draft-model "$DRAFT_DIR") ;;
    *) echo "Unknown mode: $MODE (expected: ar | dspark)" >&2; exit 2 ;;
esac
exec "$SPARK_BIN" "${ARGS[@]}" "$@"
