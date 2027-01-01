#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix check: serve openbmb/MiniCPM-V-4.7-35B-A3B-FP8 with ./serve-amd.sh and no overrides, then run
# minicpmv47_probe.py against it.
#
#   scripts/devlab/minicpmv47_check.sh
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
log "ref $(git rev-parse --short=9 HEAD) host $(hostname)"
hf_get openbmb/MiniCPM-V-4.7-35B-A3B-FP8 "" > /dev/null || { log "DOWNLOAD FAILED: $(tail -2 "$OUT/download.log")"; exit 1; }
./serve-amd.sh openbmb/MiniCPM-V-4.7-35B-A3B-FP8 > "$OUT/serve.log" 2>&1 &
SPID=$!
ENGINE_ALIVE() { kill -0 "$SPID" 2>/dev/null; }
rc=1
if wait_ready 8081 180; then
  log "serving as $MID"
  python3 "$HERE/minicpmv47_probe.py" 8081 2>&1 | tee -a "$RES"; rc=${PIPESTATUS[0]}
else
  log "SERVE FAILED"; tail -15 "$OUT/serve.log" | cut -c1-300 | tee -a "$RES"
fi
kill -INT "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
exit "$rc"
