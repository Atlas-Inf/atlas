#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix check (temporary, not for merge): replies under a KV pool too small for all of them, against solo runs.
# args: MODEL START_UTIL...
set -uo pipefail
m=$1; shift; U=http://127.0.0.1:18081; export MAX_SEQ_LEN=12288 ATLAS_KV_EXTERNAL_RESERVE_GB=0
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
python3 -c "import huggingface_hub" 2>/dev/null || python3 -m pip install --user -q --break-system-packages huggingface_hub
python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" "$m" || exit 1
down() { kill -INT $P 2>/dev/null; for _ in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null
  for _ in $(seq 60); do [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -gt 40000 ] && break; sleep 2; done; }
up() { GPU_UTIL=$2 MAX_BATCH=4 ATLAS_BIN="$PWD/target/release/spark" PORT=18081 HOST=127.0.0.1 ./serve-amd.sh "$m" ${3:-} ${4:-} > "$1" 2>&1 & P=$!
  for _ in $(seq 300); do curl -sf -m 5 $U/v1/models >/dev/null && return 0; kill -0 $P 2>/dev/null || { grep -E "No memory left|rror" "$1" | tail -2 | cut -c1-300; return 1; }; sleep 2; done; return 1; }
T="README.md AGENTS.md crates/spark-server/src/scheduler/lifecycle.rs crates/spark-model/src/det_trace.rs crates/spark-model/src/layers/ops/qwen4exp_rowinv.rs crates/spark-model/src/layers/moe/forward_prefill_w4a4.rs"
for c in 4096 512 cache; do
  A="--enable-prefix-caching false"; export MAX_PREFILL_TOKENS=$c; [ $c = cache ] && { MAX_PREFILL_TOKENS=4096; A="--enable-prefix-caching true"; }
  up "$OUT/serve-$c.log" $1 $A || exit 1
  echo "## $c" | tee -a "$RES"
  timeout 300 python3 -u scripts/devlab/warmkl.py $U "$OUT/kl-$c.json" 2>&1 | cut -c1-240 | tee -a "$RES"
  timeout 300 python3 scripts/devlab/split_kl.py dump $U "$OUT/text-$c.json" $T | tee -a "$RES"; down
done
for c in 512 cache; do echo "real text, whole vs $c: $(python3 scripts/devlab/split_kl.py compare "$OUT/text-4096.json" "$OUT/text-$c.json")"; done | tee -a "$RES"
