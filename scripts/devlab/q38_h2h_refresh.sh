#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix bench: current-main Qwen3.8-27B H2H refresh (Atlas MTP + DFlash2, or llama.cpp v1.1.0 plain + --spec-type draft-mtp)
# Runs both gufo_bench.py (depth 0/8192/16384 + C1/C4/C8 steady decode, matching 44070594760/41492832777)
# and q38_speed.py (AMD's cold 2K/8K/16K prefill + C1 prose/code decode table).
#
#   scripts/devlab/q38_h2h_refresh.sh atlas
#   scripts/devlab/q38_h2h_refresh.sh llamacpp
set -uo pipefail
MODE=${1:?atlas|llamacpp}
SESSIONS=${SESSIONS:-8}; CONTEXT=${CONTEXT:-32768}; DEPTHS=${DEPTHS:-0,8192,16384}; PORT=18086
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"
model_spec 27b || exit 1; pyhf
log "mode=$MODE ref=$(git rev-parse --short=9 HEAD) host=$(hostname)"

run_arm() { # arm-name cs run_q38(0|1) [wait_tries]
  local arm=$1 cs=$2 rq=$3 tries=${4:-360} t0=$(date +%s)
  if ! wait_ready $PORT "$tries"; then
    log "$arm SERVE FAILED:"
    ENGINE_DOWN "$OUT/serve-$arm.log"
    grep -aiE "error|fail|memory|alloc|invalid|unknown|unsupported" "$OUT/serve-$arm.log" | tail -8 | tee -a "$RES"
    return 1
  fi
  log "$arm ready in $(( $(date +%s) - t0 ))s (model id $MID)"
  if [ "$rq" = 1 ]; then
    python3 "$HERE/q38_speed.py" $PORT "$arm" "$MID" 2>&1 | tee -a "$RES"
  fi
  if [ -n "$cs" ]; then
    python3 "$HERE/gufo_bench.py" $PORT "$arm" "$OUT/$arm.json" --depths "$DEPTHS" --cs "$cs" --kinds mixed 2>&1 \
      | grep -aE "^\s+\[" | tee -a "$RES"
  fi
  ENGINE_DOWN "$OUT/serve-$arm.log"
}

case $MODE in
atlas)
  [ -x target/release/spark ] || { log "no target/release/spark (run with job=bench)"; exit 1; }
  NV=$(hf_get "$NVFP4_REPO" "") || { log "NVFP4 DOWNLOAD FAILED"; exit 1; }
  log "atlas $(git rev-parse --short=9 HEAD), $NVFP4_REPO ($(du -shL "$NV" | cut -f1))"
  AENV=(GPU_UTIL=${GPU_UTIL:-0.82} MAX_SEQ_LEN="$CONTEXT" ATLAS_KV_EXTERNAL_RESERVE_GB=0)

  atlas_up $PORT "$NV" "${AENV[@]}" MAX_BATCH=1
  run_arm atlas_b1_mtp "1" 1 360

  atlas_up $PORT "$NV" "${AENV[@]}" MAX_BATCH=8
  run_arm atlas_b8_mtp "1,4,8" 0 360

  DRAFT_MODEL=$(hf_get "incoai/Qwen3.8-27B-DFlash2" "") || { log "DFlash2 DOWNLOAD FAILED"; DRAFT_MODEL=""; }
  if [ -n "$DRAFT_MODEL" ]; then
    export DRAFT_MODEL
    atlas_up $PORT "$NV" GPU_UTIL=0.80 MAX_SEQ_LEN="$CONTEXT" ATLAS_KV_EXTERNAL_RESERVE_GB=0 DFLASH=1 MAX_BATCH=1
    run_arm atlas_b1_dflash2 "1" 1 360
  fi ;;

llamacpp)
  llama_build || exit 1
  MTP_ARGS=(--spec-type draft-mtp --spec-draft-n-max 3)
  if "$LB/llama-server" --help 2>&1 | grep -q -- '--spec-type'; then
    log "llama-server supports --spec-type"
    HAS_MTP=1
  else
    log "llama-server has NO --spec-type flag"
    HAS_MTP=0
  fi

  # 1) NVIDIA NVFP4 (matched weights vs Atlas)
  if llama_convert_nvfp4 "$NVFP4_REPO"; then
    llama_up $PORT 1 "$CONTEXT" "$NVFP4_GGUF"
    run_arm llamacpp_nvfp4_b1 "" 1 360
    if [ "$HAS_MTP" = 1 ]; then
      llama_up $PORT 1 "$CONTEXT" "$NVFP4_GGUF" "${MTP_ARGS[@]}"
      run_arm llamacpp_nvfp4_b1_mtp "" 1 360 || true
    fi
    llama_up $PORT "$SESSIONS" "$CONTEXT" "$NVFP4_GGUF"
    run_arm llamacpp_nvfp4_h2h "1,4,8" 0 360
    if [ "$HAS_MTP" = 1 ]; then
      llama_up $PORT "$SESSIONS" "$CONTEXT" "$NVFP4_GGUF" "${MTP_ARGS[@]}"
      run_arm llamacpp_nvfp4_h2h_mtp "1,4,8" 0 360 || true
    fi
  fi

  # 2) Unsloth Q4_K_M (matches AMD's Windows table) and UD-Q4_K_XL (matches 41492832777)
  for pair in "q4km:*Q4_K_M*.gguf" "q4kxl:Qwen3.8-27B-UD-Q4_K_XL.gguf"; do
    tag=${pair%%:*}; pat=${pair#*:}
    QD=$(hf_get "$Q4_REPO" "$pat" "") || { log "$tag download failed, skipping"; continue; }
    QF=$(first_gguf "$QD" "$pat")
    [ -n "$QF" ] && [ -f "$QF" ] || { log "$tag not found in $Q4_REPO, skipping"; continue; }
    log "27b $tag: $(basename "$QF") ($(du -shL "$QF" | cut -f1))"
    llama_up $PORT 1 "$CONTEXT" "$QF"
    run_arm "llamacpp_${tag}_b1" "" 1 360
    if [ "$HAS_MTP" = 1 ]; then
      llama_up $PORT 1 "$CONTEXT" "$QF" "${MTP_ARGS[@]}"
      run_arm "llamacpp_${tag}_b1_mtp" "" 1 360 || true
    fi
    llama_up $PORT "$SESSIONS" "$CONTEXT" "$QF"
    run_arm "llamacpp_${tag}_h2h" "1,4,8" 0 360
    if [ "$HAS_MTP" = 1 ]; then
      llama_up $PORT "$SESSIONS" "$CONTEXT" "$QF" "${MTP_ARGS[@]}"
      run_arm "llamacpp_${tag}_h2h_mtp" "1,4,8" 0 360 || true
    fi
  done ;;
*) log "unknown mode $MODE"; exit 1 ;;
esac
log "DONE mode=$MODE"
