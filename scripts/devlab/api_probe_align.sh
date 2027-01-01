#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix check (temporary, not for merge): repeats of the same prompt at 16 consecutive lengths, prefix cache on.
# args: MODEL UTIL
set -uo pipefail
m=$1; U=http://127.0.0.1:18081; export MAX_SEQ_LEN=12288 ATLAS_KV_EXTERNAL_RESERVE_GB=0 MAX_PREFILL_TOKENS=4096
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
python3 -c "import huggingface_hub" 2>/dev/null || python3 -m pip install --user -q --break-system-packages huggingface_hub
python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" "$m" || exit 1
GPU_UTIL=$2 MAX_BATCH=4 ATLAS_BIN="$PWD/target/release/spark" PORT=18081 HOST=127.0.0.1 ./serve-amd.sh "$m" --enable-prefix-caching true > "$OUT/serve.log" 2>&1 & P=$!
for _ in $(seq 300); do curl -sf -m 5 $U/v1/models >/dev/null && break; kill -0 $P 2>/dev/null || { tail -5 "$OUT/serve.log"; echo "SERVER DIED" | tee -a "$RES"; exit 1; }; sleep 2; done
echo "## $(git rev-parse --short=9 HEAD) $m" | tee -a "$RES"
timeout 900 python3 -u scripts/devlab/aligncmp.py $U 2>&1 | tee -a "$RES"
echo "server errors: $(grep -cE ' ERROR |panicked' "$OUT/serve.log")" | tee -a "$RES"
kill -INT $P; wait $P
