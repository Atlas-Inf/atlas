#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix: serve Ling-3.2-air (strix-hip target, NVFP4A16 checkpoint, text only) with this ref's build and
# check it: ling_check.py (coherence, determinism, batching, long-context recall), then decode_h2h.py and
# prefill_h2h.py for speed.
#
#   scripts/devlab/ling_check.sh [util=0.85] [seq=32768] [batch=4] [legs=check,speed,prof]
#                                [env=ATLAS_X=1,ATLAS_Y=2]   (exported for the server)
#
# The bench job builds every strix-hip target first; this script serves the binary it left in target/release.
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
UTIL=0.85; SEQ=32768; BATCH=4; LEGS=check,speed
SENV=()
for a in "$@"; do case $a in util=*) UTIL=${a#util=} ;; seq=*) SEQ=${a#seq=} ;; batch=*) BATCH=${a#batch=} ;; legs=*) LEGS=${a#legs=} ;;
  env=*) IFS=, read -r -a SENV <<< "${a#env=}" ;; esac; done
for kv in "${SENV[@]}"; do [[ "$kv" =~ ^ATLAS_[A-Z0-9_]+=[A-Za-z0-9_.:-]*$ ]] || { echo "bad env entry: $kv"; exit 1; }; done
PORT=18093
log "ref $(git rev-parse --short=9 HEAD) host $(hostname) util=$UTIL seq=$SEQ batch=$BATCH legs=$LEGS env=${SENV[*]:-none}"
free -g | head -2 | tee -a "$RES"
for d in /sys/class/drm/card*/device; do [ -r "$d/mem_info_vram_total" ] && echo "$d vram=$(( $(cat $d/mem_info_vram_total) / 1073741824 )) GiB gtt=$(( $(cat $d/mem_info_gtt_total) / 1073741824 )) GiB" | tee -a "$RES"; done

MD=$(hf_get primitive-ai/Ling-3.2-air-NVFP4A16 "") || { log "checkpoint download failed: $(tail -3 "$OUT/download.log")"; exit 1; }
log "checkpoint primitive-ai/Ling-3.2-air-NVFP4A16@$(basename "$MD") $(du -sh -L "$MD" | cut -f1)"

SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release (run with job=bench)"; exit 1; }
log "binary $(sha256sum target/release/spark | cut -c1-12)"
# legs=prof: run the server under rocprofv3 kernel tracing, send one ~4K-token prefill and one 256-token decode,
# then print each phase's top kernels by total GPU time (ling_prof.py).
PROF=()
if [[ ",$LEGS," == *,prof,* ]]; then
  if command -v rocprofv3 >/dev/null || [ -x /opt/rocm/bin/rocprofv3 ]; then
    PROF=("$(command -v rocprofv3 || echo /opt/rocm/bin/rocprofv3)" --kernel-trace --output-format csv -d "$OUT/prof" -o ling --)
  else
    log "no rocprofv3 on this runner; prof leg skipped"
  fi
fi
env RUST_LOG=${RUST_LOG:-info} ATLAS_KV_EXTERNAL_RESERVE_GB=0 ATLAS_OOM_WATCHDOG_MB=400 "${SENV[@]}" \
  LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "${PROF[@]}" target/release/spark serve "$MD" --model-name ling-3.2-air --bind 127.0.0.1 --port $PORT --no-tui \
  --max-seq-len "$SEQ" --max-batch-size "$BATCH" --max-num-seqs "$BATCH" --kv-cache-dtype bf16 \
  --gpu-memory-utilization "$UTIL" --max-prefill-tokens 4096 > "$OUT/serve.log" 2>&1 &
SPID=$!
ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
ENGINE_DOWN() { kill -INT $SPID 2>/dev/null; for _ in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 2; done; kill -9 $SPID 2>/dev/null; true; }
trap ENGINE_DOWN EXIT
if ! wait_ready $PORT 720; then
  log "SERVE FAILED"
  grep -aiE "error|panic|fail|unsupported|not found|missing" "$OUT/serve.log" | tail -15 | cut -c1-300 | tee -a "$RES"
  tail -20 "$OUT/serve.log" | cut -c1-300 >> "$RES"
  exit 1
fi
t_ready=$(grep -m1 -aoE "load(ed)? .{0,60}in [0-9.]+ ?s" "$OUT/serve.log" | head -1)
log "serving (model id $MID) ${t_ready}"
grep -aiE "vision tower skipped|warn" "$OUT/serve.log" | head -5 | cut -c1-200 | tee -a "$RES"
rc=0
if [[ ",$LEGS," == *,check,* ]]; then
  python3 "$HERE/ling_check.py" $PORT 2>&1 | tee -a "$RES"; rc=${PIPESTATUS[0]}
fi
if [[ ",$LEGS," == *,speed,* ]]; then
  python3 "$HERE/decode_h2h.py" $PORT atlas-ling 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
  python3 "$HERE/prefill_h2h.py" $PORT atlas-ling 2>&1 | tail -3 | tee -a "$RES"
fi
if [ ${#PROF[@]} -gt 0 ]; then
  python3 "$HERE/ling_prof.py" send $PORT "$OUT/prof-marks.json" 2>&1 | tee -a "$RES"
  ENGINE_DOWN; trap - EXIT; sleep 5
  python3 "$HERE/ling_prof.py" report "$OUT/prof" "$OUT/prof-marks.json" 2>&1 | tee -a "$RES"
fi
grep -aiE "panic|illegal|fault|nan" "$OUT/serve.log" | head -5 | cut -c1-200 | sed 's/^/serve.log: /' | tee -a "$RES"
log "DONE rc=$rc"
exit $rc
