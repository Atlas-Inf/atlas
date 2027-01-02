#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Muse Glimmer 1.5 30B NVFP4 on Intel Arc Pro B70 (32 GB GDDR6, Xe2 / bmg).
#
#   scripts/serve-muse-glimmer-intel-b70.sh [extra spark serve args...]
#
# The launcher is strict by construction: it never passes
# --dangerously-allow-unresolved-kernel-lookups. Run the same serve command
# with --check-kernels separately for the exit-coded audit sweep.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPARK_BIN="${SPARK_BIN:-$ROOT_DIR/target/release/spark}"
MODEL_DIR="${MODEL_DIR:-/home/devcloud/models/meta-models-Muse-Glimmer-1.5-30B-NVFP4}"
PORT="${PORT:-8895}"
HOST="${HOST:-127.0.0.1}"

# Keep the discrete GPU awake; the xe runtime-resume path can otherwise hang
# the first SYCL submission on this host.
B70_CTRL="/sys/bus/pci/devices/0000:05:00.0/power/control"
if [[ -f "$B70_CTRL" && "$(cat "$B70_CTRL")" != "on" ]]; then
    echo "WARN: B70 power/control is $(cat "$B70_CTRL") (expected on)" >&2
fi

export ATLAS_DISABLE_METRICS=1

exec "$SPARK_BIN" serve "$MODEL_DIR" \
    --model-name meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
    --bind "$HOST" \
    --port "$PORT" \
    --max-seq-len "${MAX_SEQ:-32768}" \
    --max-batch-size "${MAX_BATCH:-8}" \
    --max-prefill-tokens "${PREFILL_CHUNK:-2048}" \
    --gpu-memory-utilization "${GPU_UTIL:-0.95}" \
    --oom-guard-mb 512 \
    --kv-cache-dtype "${KV_DTYPE:-bf16}" \
    --attn-proj-dtype "${ATTN_DTYPE:-nvfp4}" \
    --enable-prefix-caching \
    --lm-head-dtype nvfp4 \
    --ssm-cache-slots 0 \
    "$@"
