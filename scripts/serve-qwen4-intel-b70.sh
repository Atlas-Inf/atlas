#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Clean launcher for Qwen4-35B-A3B on Intel Arc Pro B70 (32 GB GDDR6, Xe2 / bmg-g31).
# Requires no LD_LIBRARY_PATH or setvars.sh (RPATH is embedded in target/release/spark).
# Usage:
#   scripts/serve-qwen4-intel-b70.sh [ar-bf16|ar-fp8|dflash2] [extra spark serve args...]
set -euo pipefail

MODE="${1:-dflash2}"
if [[ $# -gt 0 ]]; then shift; fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPARK_BIN="${SPARK_BIN:-$ROOT_DIR/target/release/spark}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/qwen4-nvfp4}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/models/qwen4-dflash2}"
PORT="${PORT:-8895}"
HOST="${HOST:-127.0.0.1}"
MAX_SEQ="${MAX_SEQ:-8192}"
MAX_BATCH="${MAX_BATCH:-1}"
PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
GPU_UTIL="${GPU_UTIL:-0.96}"

# Ensure B70 discrete GPU stays awake (prevents Linux xe rpm_resume hang).
B70_CTRL="/sys/bus/pci/devices/0000:05:00.0/power/control"
if [[ -f "$B70_CTRL" && "$(cat "$B70_CTRL")" != "on" ]]; then
    echo "WARN: B70 power/control is $(cat "$B70_CTRL") (expected on)" >&2
fi

export ATLAS_MOE_TRANSPOSE=0
export ATLAS_SSM_DECODE_RING=0
export ATLAS_QWEN4EXP_DECODE_GRAPH=1
export ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE=1
export ATLAS_DISABLE_METRICS=1

COMMON_ARGS=(
    serve "$MODEL_DIR"
    --bind "$HOST"
    --port "$PORT"
    --max-seq-len "$MAX_SEQ"
    --max-batch-size "$MAX_BATCH"
    --max-prefill-tokens "$PREFILL_CHUNK"
    --gpu-memory-utilization "$GPU_UTIL"
    --kv-cache-dtype bf16
    --attn-proj-dtype bf16
    --ssm-cache-slots 0
)

case "$MODE" in
    ar-bf16)
        exec "$SPARK_BIN" "${COMMON_ARGS[@]}" "$@"
        ;;
    ar-fp8)
        export ATLAS_QWEN4EXP_FP8_GDN=1
        export ATLAS_QWEN4EXP_FP8_QSA=0
        exec "$SPARK_BIN" "${COMMON_ARGS[@]}" --lm-head-dtype fp8 "$@"
        ;;
    dflash2)
        export ATLAS_QWEN4EXP_FP8_GDN=1
        export ATLAS_QWEN4EXP_FP8_QSA=0
        exec "$SPARK_BIN" "${COMMON_ARGS[@]}" --lm-head-dtype fp8 --dflash --draft-model "$DRAFT_DIR" "$@"
        ;;
    *)
        echo "Unknown mode: $MODE (expected: ar-bf16 | ar-fp8 | dflash2)" >&2
        exit 2
        ;;
esac
