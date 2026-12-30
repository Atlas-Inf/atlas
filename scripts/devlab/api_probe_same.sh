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
up() { GPU_UTIL=$2 MAX_BATCH=4 ATLAS_KV_ADMIT_WATERMARK=0 ATLAS_BIN="$PWD/target/release/spark" PORT=18081 HOST=127.0.0.1 ./serve-amd.sh "$m" ${3:-} ${4:-} > "$1" 2>&1 & P=$!
  for _ in $(seq 300); do curl -sf -m 5 $U/v1/models >/dev/null && return 0; kill -0 $P 2>/dev/null || { grep -E "No memory left|rror" "$1" | tail -2 | cut -c1-300; return 1; }; sleep 2; done; return 1; }
run() { # label probe [serve args]: find a pool of 900..2200 blocks, then compare
  local lo=0 hi=1 u=$START l=$1 p=$2; shift 2
  for try in 1 2 3 4 5 6 7 8; do
    L="$OUT/serve-$l-$u.log"; B=0
    up "$L" $u "$@" && B=$(grep -oE "KV cache: [0-9]+ blocks" "$L" | grep -oE "[0-9]+" | head -1); B=${B:-0}
    echo "$l util $u blocks $B" | tee -a "$RES"
    if [ "$B" -ge 900 ] && [ "$B" -lt 2200 ]; then
      START=$u; timeout 420 python3 -u scripts/devlab/$p 3 $B 700 $U 3 2>&1 | cut -c1-420 | tee -a "$RES"
      sed 's/\x1b\[[0-9;]*m//g' "$L" | grep -E "preempting|Swap-|reempt-|refused by" | cut -c1-200 | tail -9 | tee -a "$RES"; down; return
    fi
    down; if [ "$B" -lt 900 ]; then lo=$u; else hi=$u; fi
    u=$(python3 -c "lo,hi,u=$lo,$hi,$u
print(round((lo+hi)/2,5) if lo>0 and hi<1 else round(u+0.012 if $B<900 else u-0.012,5))")
  done; }
START=$1; WANT=${2:-base}
# 1. The 10,266-token prompts of run 52817436884 in a pool with room for everything: no pause, so only batching differs.
L="$OUT/serve-roomy.log"
up "$L" $(python3 -c "print(round($START+0.06,5))") && { grep -oE "KV cache: [0-9]+ blocks" "$L" | head -1 | tee -a "$RES"
  timeout 420 python3 -u scripts/devlab/api_probe_same.py 3 1950 700 $U 3 2>&1 | cut -c1-900 | tee -a "$RES"
  echo "pauses: $(grep -cE "preempting|refused by" "$L")" | tee -a "$RES"; }; down
# 2. The swap check on the plain-text prompt.
[ "$WANT" = swap ] && run swap-text api_probe_text.py
exit 0
