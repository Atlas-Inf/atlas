#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Same-box AA-AgentPerf-Local (168 multi-turn agentic turns, e1258d8a) Head-to-Head
# on AMD Strix Halo (gfx1151): Atlas main (DFlash2 + MTP) vs llama.cpp master (UD-Q4_K_XL).
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
if [ -n "${HF_HOME:-}" ] && ! ( mkdir -p "$HF_HOME/hub" 2>/dev/null && [ -w "$HF_HOME/hub" ] ); then
  for cand in "${RUNNER_TEMP:-/tmp}/hf-cache" "$PWD/.hf-cache"; do
    if mkdir -p "$cand/hub" 2>/dev/null && [ -w "$cand/hub" ]; then export HF_HOME="$cand"; break; fi
  done
fi
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
PORT=18096
AA_REF=e1258d8a266d482d94fa58cba4c5df0135d1ffd3
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname) aa_ref=${AA_REF:0:9} HF_HOME=${HF_HOME:-unset}"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release"; exit 1; }
log "atlas binary $(sha256sum target/release/spark | cut -c1-16)"

# Install aa-agentperf-local pinned to e1258d8a
AA_DIR="${RUNNER_TEMP:-/tmp}/aa-agentperf-local"
rm -rf "$AA_DIR"
git clone -q https://github.com/ArtificialAnalysis/aa-agentperf-local.git "$AA_DIR" || { log "aa clone failed"; exit 1; }
( cd "$AA_DIR" && git checkout -q "$AA_REF" ) || { log "aa checkout failed"; exit 1; }
AA_VENV="${RUNNER_TEMP:-/tmp}/aa-venv"
if command -v uv >/dev/null 2>&1; then
  log "aa-agentperf-local: using uv"
  run_aa() { # label model
    local label=$1 model=$2
    local odir="$OUT/aa-$label"
    mkdir -p "$odir"
    t_aa=$(date +%s)
    ( cd "$AA_DIR" && uv run agentperf-local run --base-url "http://127.0.0.1:$PORT/v1" --model "$model" --output-dir "$odir" --no-progress ) \
      > "$OUT/aa-$label.stdout" 2>&1
    rc=$?
    log "aa [$label] rc=$rc wall=$(( $(date +%s) - t_aa ))s"
    dump_aa_summary "$label" "$odir" "$OUT/aa-$label.stdout"
  }
else
  log "aa-agentperf-local: creating python venv"
  python3 -m venv "$AA_VENV" && "$AA_VENV/bin/pip" install -q --upgrade pip && "$AA_VENV/bin/pip" install -q "$AA_DIR" || { log "aa pip install failed"; exit 1; }
  run_aa() { # label model
    local label=$1 model=$2
    local odir="$OUT/aa-$label"
    mkdir -p "$odir"
    t_aa=$(date +%s)
    "$AA_VENV/bin/agentperf-local" run --base-url "http://127.0.0.1:$PORT/v1" --model "$model" --output-dir "$odir" --no-progress \
      > "$OUT/aa-$label.stdout" 2>&1
    rc=$?
    log "aa [$label] rc=$rc wall=$(( $(date +%s) - t_aa ))s"
    dump_aa_summary "$label" "$odir" "$OUT/aa-$label.stdout"
  }
fi

dump_aa_summary() { # label odir stdout
  python3 - "$1" "$2" "$3" <<'PY' | tee -a "$RES"
import glob, json, os, sys
label, odir, out_log = sys.argv[1:4]
sums = sorted(glob.glob(os.path.join(odir, "**", "summary.json"), recursive=True))
if not sums:
    print(f"  [{label}] NO summary.json found! stdout tail:", flush=True)
    for l in open(out_log, errors="replace").read().splitlines()[-20:]:
        print(f"    {l}", flush=True)
    sys.exit(0)
d = json.load(open(sums[-1]))
print(f"  [{label}] summary ({sums[-1]}): {json.dumps(d, sort_keys=True)}", flush=True)
PY
}

# 1. Atlas weights + DFlash2 + MTP arms (exact main f643c29f3)
t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED"; exit 1; }
DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED"; exit 1; }
log "Atlas weights ready in $(( $(date +%s) - t0 ))s"

for arm in atlas-q8mhc-mtp atlas-speed-mtp; do
  EXTRA=()
  case "$arm" in
    atlas-q8mhc-mtp) EXTRA=(ATLAS_QWEN4EXP_FP8_MHC=1 ATLAS_QWEN4EXP_BATCH_FAST=1 ATLAS_MTP_SPEC_THINK=1 ATLAS_MTP_GATE_FORCE=1 ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4=1) ;;
    atlas-speed-mtp) EXTRA=(ATLAS_QWEN4EXP_FP8_MHC=1 ATLAS_QWEN4EXP_BATCH_FAST=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1 ATLAS_MTP_SPEC_THINK=1 ATLAS_MTP_GATE_FORCE=1 ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4=1) ;;
  esac
  logfile="$OUT/serve-$arm.log"
  log "=== starting $arm ==="
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b MAX_BATCH=4 MAX_SEQ_LEN=131072 GPU_UTIL=0.75 \
      ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=64 SSM_CKPT_INTERVAL=64 \
      ATLAS_MAX_BODY_BYTES=268435456 "${EXTRA[@]}" \
      ./serve-amd.sh "$CK" --reference-mode --enable-prefix-caching=true \
      --request-timeout=3600 --content-loop-watchdog=false --stream-loop-guards=false ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; sleep 4
  }
  if wait_ready $PORT 360; then
    log "$arm READY (model=$MID)"
    run_aa "$arm" "$MID"
    grep -a "mtp_accept_debug: Done:" "$logfile" | tail -8 | cut -c1-190 | sed "s/^/  [$arm-acc] /" | tee -a "$RES" || true
  else
    log "$arm SERVE FAILED"
    tail -30 "$logfile" | tee -a "$RES"
  fi
  ENGINE_DOWN
done

# 2. llama.cpp master (ROCm HIP gfx1151, unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL, same box, 131K ctx!)
log "=== building llama.cpp master (GGML_HIP=ON gfx1151) ==="
LLAMA_REF=master llama_build || { log "llama_build failed"; exit 1; }
GGDIR=$(hf_get unsloth/Qwen4-35B-A3B-GGUF "UD-Q4_K_XL/*") || { log "GGUF DOWNLOAD FAILED"; exit 1; }
GGUF="$GGDIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
logfile="$OUT/serve-llamacpp.log"
log "=== starting llamacpp (UD-Q4_K_XL, -ngl 999 -fa on --jinja -ot per_layer_token_embd=CPU -np 1 -c 131072) ==="
"$LB/llama-server" -m "$GGUF" -ngl 999 -fa on --jinja -ot per_layer_token_embd=CPU \
  -np 1 -c 131072 --host 127.0.0.1 --port $PORT > "$logfile" 2>&1 &
LPID=$!
ENGINE_ALIVE() { kill -0 $LPID 2>/dev/null; }
ENGINE_DOWN() {
  kill -INT $LPID 2>/dev/null || true
  for _ in $(seq 1 30); do kill -0 $LPID 2>/dev/null || break; sleep 2; done
  kill -9 $LPID 2>/dev/null || true; wait $LPID 2>/dev/null || true; sleep 4
}
if wait_ready $PORT 360; then
  log "llamacpp READY (model=$MID)"
  run_aa llamacpp "$MID"
else
  log "llamacpp SERVE FAILED"
  tail -30 "$logfile" | tee -a "$RES"
fi
ENGINE_DOWN
log "AAPERF H2H DONE"
