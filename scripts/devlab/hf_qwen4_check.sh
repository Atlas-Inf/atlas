#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix: Qwen/Qwen4-35B-A3B-FP8 through HF transformers main + hub kernels on gfx1151.
#   scripts/devlab/hf_qwen4_check.sh <stage> [<stage> ...]     stages: smoke perf nokern
# Output: $DEVLAB_OUT/RESULTS.txt
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd)/hf_qwen4
HFC=${HF_HOME:-$HOME/.cache/huggingface}
log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$RES"; }
MODEL=${QWEN4_MODEL:-Qwen/Qwen4-35B-A3B-FP8}
REV=${QWEN4_REV:-4d35041f}
TF_SHA=${TF_SHA:-08641c5b43aff7e606734299c606e3a62171bc5f}
KERNELS_VER=${KERNELS_VER:-0.19.1}

# $HOME is a ~32 GB tmpfs: the private caches (60 GB model, 12 GB torch) must live under HF_HOME scratch.
export HF_HUB_CACHE=$HFC/qwen4-private/hub HF_XET_CACHE=$HFC/qwen4-private/xet HF_XET_LOG_DIR=$OUT/xet-logs
export DEVLAB_OUT="$OUT" TRITON_CACHE_DIR=$HFC/qwen4-private/triton KERNELS_CACHE=$HFC/qwen4-private/kernels
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE" "$HF_XET_LOG_DIR" "$TRITON_CACHE_DIR" "$KERNELS_CACHE"
{ echo "--- env"; df -h "$HFC" "$HOME" 2>/dev/null; free -g | head -2; echo "HF_ENDPOINT=${HF_ENDPOINT:-unset} HF_HOME=${HF_HOME:-unset}"; } | tee -a "$RES"

V=$HFC/qwen4-private/venv
if ! "$V/bin/python" -c "import torch, transformers, kernels" 2>/dev/null; then
  log "creating venv $V"
  python3 -m venv "$V"
  "$V/bin/pip" install -q --upgrade pip >>"$OUT/pip.log" 2>&1
  "$V/bin/pip" install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/rocm7.2 >>"$OUT/pip.log" 2>&1
  "$V/bin/pip" install -q "kernels==$KERNELS_VER" einops accelerate hf_xet \
    "transformers @ git+https://github.com/huggingface/transformers.git@$TF_SHA" >>"$OUT/pip.log" 2>&1
  tail -3 "$OUT/pip.log"
fi
PY=$V/bin/python
"$PY" -c "import tiktoken" 2>/dev/null || "$V/bin/pip" install -q tiktoken >>"$OUT/pip.log" 2>&1
log "$($PY -c 'import torch,transformers,kernels,triton;print("torch",torch.__version__,"hip",torch.version.hip,"arch",torch.cuda.get_device_properties(0).gcnArchName,"transformers",transformers.__version__,"kernels",kernels.__version__,"triton",triton.__version__)' 2>&1 | tail -1)"
$PY -m pip freeze 2>/dev/null | grep -i -E "^(torch|triton|kernels|transformers|accelerate|huggingface|hf.xet|safetensors|flash)" | tee -a "$RES"

log "download $MODEL@$REV"
t0=$(date +%s)
SNAP=""
for i in 1 2 3; do
  SNAP=$("$PY" -c 'import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2]))' "$MODEL" "$REV" 2>>"$OUT/download.log" | tail -1) && [ -d "$SNAP" ] && break
  echo "download try $i failed" >>"$OUT/download.log"; SNAP=""; sleep 30
done
[ -n "$SNAP" ] || { log "DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "download ${SNAP##*/} in $(( $(date +%s) - t0 ))s, $(du -shL "$SNAP/" 2>/dev/null | cut -f1)"

KEEP='^(#|\[|load|kern|quant|peak|PERF|TOP|CALLS|ERR|Traceback|SMOKE|.*Error)'
for stage in "$@"; do
  log "== stage $stage"
  case "$stage" in
    smoke)  QWEN4_TAG=smoke "$PY" -u "$HERE/check.py" "$SNAP" smoke 1 2>&1 | tee "$OUT/$stage.log" | grep -a -E "$KEEP" | tee -a "$RES" ;;
    perf)   QWEN4_TAG=perf "$PY" -u "$HERE/check.py" "$SNAP" perf 1 2>&1 | tee "$OUT/$stage.log" | grep -a -E "$KEEP" | tee -a "$RES" ;;
    fixed)  QWEN4_TAG=fixed QWEN4_FIXED_CFG=4,2 "$PY" -u "$HERE/check.py" "$SNAP" perf 1 2>&1 | tee "$OUT/$stage.log" | grep -a -E "$KEEP" | tee -a "$RES" ;;
    fixedblt) QWEN4_TAG=fixedblt QWEN4_FIXED_CFG=4,2 QWEN4_BLAS=cublaslt "$PY" -u "$HERE/check.py" "$SNAP" perf 1 2>&1 | tee "$OUT/$stage.log" | grep -a -E "$KEEP" | tee -a "$RES" ;;
    nokern) QWEN4_TAG=nokern USE_HUB_KERNELS=NO "$PY" -u "$HERE/check.py" "$SNAP" smoke 0 2>&1 | tee "$OUT/$stage.log" | grep -a -E "$KEEP" | tee -a "$RES" ;;
    *) log "unknown stage $stage" ;;
  esac
done
log "HF-QWEN4-CHECK-DONE"
