#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix Halo (gfx1151) verification + speed + KL + golden BFCL ST-995
# gate for nvidia/Qwen4-35B-A3B-NVFP4 (+ RadixArk/Qwen4-35B-A3B-Dflash2)
# served directly through ./serve-amd.sh (strict kernel audit, no escape hatch).
#
#   scripts/devlab/qwen4_35b_a3b_gate.sh [mode=verify|speed|bfcl] [arm=ootb-mtp|ootb-dflash2]
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
if [ -n "${HF_HOME:-}" ] && ! ( mkdir -p "$HF_HOME/hub" 2>/dev/null && [ -w "$HF_HOME/hub" ] ); then
  for cand in "${RUNNER_TEMP:-/tmp}/hf-cache" "$PWD/.hf-cache"; do
    if mkdir -p "$cand/hub" 2>/dev/null && [ -w "$cand/hub" ]; then
      export HF_HOME="$cand"; break
    fi
  done
fi
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
MODE=verify; ARM=ootb-dflash2
for a in "$@"; do
  case "$a" in
    mode=*) MODE=${a#mode=} ;;
    arm=*)  ARM=${a#arm=} ;;
  esac
done
PORT=18096
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname) mode=$MODE arm=$ARM HF_HOME=${HF_HOME:-unset}"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release"; exit 1; }
log "binary $(sha256sum target/release/spark | cut -c1-16)"

t0=$(date +%s)
CK=$(hf_get nvidia/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "NVFP4 ready in $(( $(date +%s) - t0 ))s at $CK"
DF=""
if [ "$MODE" = verify ] || [ "$MODE" = speed ]; then
  t1=$(date +%s)
  DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
  log "DFlash2 ready in $(( $(date +%s) - t1 ))s at $DF"
fi

start_ootb() { # label env...
  local label=$1; shift
  local logfile="$OUT/serve-$label.log"
  log "=== starting OOTB arm: $label env=[$*] ==="
  t_boot=$(date +%s)
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 ${@+"$@"} \
      ./serve-amd.sh "$CK" --request-timeout 0 ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true
    sleep 4; true
  }
  if ! wait_ready $PORT 900; then
    log "$label SERVE FAILED after $(( $(date +%s) - t_boot ))s"
    grep -aiE "error|panic|fail|unresolved|missing|refus" "$logfile" | tail -25 | cut -c1-300 | tee -a "$RES"
    ENGINE_DOWN
    return 1
  fi
  log "$label READY in $(( $(date +%s) - t_boot ))s (model=$MID)"
  grep -iE "Selected kernel target|DFlash γ=|DFlash window=|DFlash twins:|LM head|FP8_GDN|DECODE_FUSE|SSM snapshot pool|PAGE-LOCKED|unresolved" "$logfile" \
    | grep -vE "PLACEHOLDER|Vision encoder|raising --ssm|rope_scaling|vocab-split|teardown swept" \
    | head -16 | cut -c1-220 | sed "s/^/  [$label] /" | tee -a "$RES" || true
  return 0
}

sanity_and_think() { # label
  python3 - "$PORT" "$1" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
port, label = sys.argv[1:3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
def post(body):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)
# Math + tool call
r1 = post({"model": MODEL, "temperature": 0, "max_tokens": 256,
           "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}]})
print(f"  [{label}] think-on: content={r1['choices'][0]['message'].get('content')!r:.60} tps={r1['usage'].get('response_token/s', 0):.1f}", flush=True)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
rt = post({"model": MODEL, "temperature": 0, "max_tokens": 128, "reasoning_effort": "off",
           "chat_template_kwargs": {"enable_thinking": False}, "tools": tools,
           "messages": [{"role": "user", "content": "Check the weather in Tokyo."}]})
tcalls = rt["choices"][0]["message"].get("tool_calls") or []
print(f"  [{label}] tool-call: ok={any((c.get('function') or {}).get('name')=='get_weather' for c in tcalls)}", flush=True)
# 512-tok thinking-on panel
for tag, prompt in [
    ("think-on-512", "Solve step by step: find all integers n such that n^2 + 3n + 2 is divisible by n + 4, then verify your answer in Python."),
    ("think-math", "Prove that there are infinitely many primes congruent to 3 mod 4, then check the first 10 such primes."),
    ("think-code", "Design and implement a thread-safe bounded ring buffer in Rust with push, pop, and unit tests."),
]:
    t0 = time.time()
    r = post({"model": MODEL, "temperature": 0, "max_tokens": 512,
              "messages": [{"role": "user", "content": f"({label}-{tag}) {prompt}"}]})
    u = r.get("usage", {})
    acc = (u.get("completion_tokens_details") or {}).get("accepted_prediction_tokens", 0)
    print(f"  [{label}] {tag}: {u.get('completion_tokens',0)} tok  {u.get('response_token/s',0):.1f} tok/s (wall={time.time()-t0:.2f}s acc={acc})", flush=True)
PY
}

needle_21k() { # label
  python3 - "$PORT" "$1" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
port, label = sys.argv[1:3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
para = (
    "Harbor records from the northern district note routine lighthouse inspections, "
    "lamp wick replacements, oil deliveries by supply schooner, barometer logs, "
    "and masonry repairs along the seawall during each seasonal survey. "
)
blocks = [f"[Entry {i:04d}] {para}" for i in range(420)]
needles = [(105, "ALPHA-7392-KESTREL"), (230, "BETA-4815-LANTERN"), (360, "GAMMA-9061-COMPASS")]
for idx, code in needles:
    blocks[idx] += f" IMPORTANT ARCHIVE CODE: {code}. "
prompt = ("Read the archive below and return ONLY the three IMPORTANT ARCHIVE CODE strings "
          "(ALPHA, BETA, GAMMA) separated by commas.\n\n" + "\n".join(blocks))
t0 = time.time()
req = urllib.request.Request(URL, json.dumps({
    "model": MODEL, "temperature": 0, "max_tokens": 128,
    "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False},
    "messages": [{"role": "user", "content": prompt}],
}).encode(), {"Content-Type": "application/json"})
res = json.load(urllib.request.urlopen(req, timeout=600))
txt = (res["choices"][0]["message"].get("content") or "").strip()
u = res.get("usage", {})
hits = sum(code in txt for _, code in needles)
print(f"  [{label}] needle-21k: {hits}/3 hits  prompt_tokens={u.get('prompt_tokens')} ttft={u.get('time_to_first_token_ms',0):.0f}ms wall={time.time()-t0:.2f}s", flush=True)
PY
}

audit_tail() { # label logfile
  local label=$1 logfile=$2
  local ssm_warn pl_warn err_cnt
  ssm_warn=$(grep -c "SSM snapshot pool exhausted" "$logfile" 2>/dev/null || true)
  pl_warn=$(grep -c "PAGE-LOCKED" "$logfile" 2>/dev/null || true)
  err_cnt=$(grep -c " ERROR " "$logfile" 2>/dev/null || true)
  log "  [$label-health] errors=$err_cnt page_locked=$pl_warn ssm_exhausted=$ssm_warn"
}

arm() { # label env... : one server start, decode speeds only
  local l=$1; shift
  if start_ootb "$l" "$@"; then
    python3 "$HERE/decode_h2h.py" $PORT "$l" 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
    ENGINE_DOWN
  fi
}
OLD="ATLAS_QWEN4EXP_FP8_GDN=1 ATLAS_QWEN4EXP_FP8_MHC=1 ATLAS_FP32_GATE=0 ATLAS_QWEN4EXP_ROUTER_NVFP4=1 ATLAS_QWEN4EXP_MTP_BF16_ATTN=0 ATLAS_QWEN4EXP_MTP_BF16_ROUTER=0 ATTN_PROJ_DTYPE=nvfp4"
if [ "$MODE" = rows ]; then
  arm now; arm dflash2 DFLASH=1; arm old $OLD; arm speed1 SPEED=1
  log "DONE mode=$MODE"; exit 0
fi
if [ "$MODE" = levers1 ]; then
  arm now; arm gdn ATLAS_QWEN4EXP_FP8_GDN=1; arm mhc ATLAS_QWEN4EXP_FP8_MHC=1; arm old $OLD; arm now2
  log "DONE mode=$MODE"; exit 0
fi
if [ "$MODE" = levers2 ]; then
  arm now; arm router ATLAS_FP32_GATE=0 ATLAS_QWEN4EXP_ROUTER_NVFP4=1; arm attn ATTN_PROJ_DTYPE=nvfp4
  arm mtp ATLAS_QWEN4EXP_MTP_BF16_ATTN=0 ATLAS_QWEN4EXP_MTP_BF16_ROUTER=0; arm speed1 SPEED=1
  log "DONE mode=$MODE"; exit 0
fi

if [ "$MODE" = verify ] || [ "$MODE" = speed ]; then
  # 1. Strict-audit OOTB MTP (LM_HEAD=bf16, VL2=0, PLE_CACHE_GB=1, SSM_CKPT_INTERVAL=2048)
  if start_ootb ootb-mtp; then
    sanity_and_think ootb-mtp
    python3 "$HERE/decode_h2h.py" $PORT ootb-mtp 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
    python3 "$HERE/prefill_h2h.py" $PORT ootb-mtp 2>&1 | tail -4 | tee -a "$RES"
    audit_tail ootb-mtp "$OUT/serve-ootb-mtp.log"
    ENGINE_DOWN
  fi

  # 2. Strict-audit OOTB DFlash2 (DFLASH=1, BATCH_DEPTH=1:7,2:0, PLE_CACHE_GB=1, LM_HEAD=bf16, VL2=0)
  if start_ootb ootb-dflash2 DFLASH=1; then
    sanity_and_think ootb-dflash2
    python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
    python3 "$HERE/prefill_h2h.py" $PORT ootb-dflash2 2>&1 | tail -4 | tee -a "$RES"
    needle_21k ootb-dflash2
    audit_tail ootb-dflash2 "$OUT/serve-ootb-dflash2.log"
    ENGINE_DOWN
  fi

  if [ "$MODE" = verify ]; then
    # 3. Same-runner 1-var A/B: PLE_CACHE_GB=4 vs 1 on prefill + decode
    if start_ootb ootb-dflash2-ple4 DFLASH=1 ATLAS_PLE_CACHE_GB=4; then
      python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2-ple4 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
      python3 "$HERE/prefill_h2h.py" $PORT ootb-dflash2-ple4 2>&1 | tail -4 | tee -a "$RES"
      audit_tail ootb-dflash2-ple4 "$OUT/serve-ootb-dflash2-ple4.log"
      ENGINE_DOWN
    fi

    # 4. Same-runner 1-var A/B: ATLAS_DFLASH_BATCH_DEPTH=1:7,2:3,4:0 vs 1:7,2:0 on C2/C4
    if start_ootb ootb-dflash2-bd23 DFLASH=1 ATLAS_DFLASH_BATCH_DEPTH=1:7,2:3,4:0; then
      python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2-bd23 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
      audit_tail ootb-dflash2-bd23 "$OUT/serve-ootb-dflash2-bd23.log"
      ENGINE_DOWN
    fi
  fi
  log "DONE mode=$MODE"
  exit 0
fi

if [ "$MODE" = bfcl ]; then
  ARM_ENV=()
  case "$ARM" in
    ootb-mtp)     ARM_ENV=() ;;
    ootb-dflash2) ARM_ENV=(DFLASH=1) ;;
    *) log "unknown arm: $ARM"; exit 1 ;;
  esac
  start_ootb "bfcl-$ARM" ${ARM_ENV[@]+"${ARM_ENV[@]}"} || exit 1
  trap ENGINE_DOWN EXIT
  t_bfcl=$(date +%s)
  LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib" target/release/spark benchmark run bfcl-subset \
    --url "http://127.0.0.1:$PORT" --model "$MID" --yes --format json --quiet --no-fail-on-verdict \
    > "$OUT/bfcl-$ARM.json" 2> "$OUT/bfcl-$ARM.stderr" || log "bfcl rc!=0"
  log "bfcl-subset finished in $(( $(date +%s) - t_bfcl ))s"
  python3 - "$OUT/bfcl-$ARM.json" "$ARM" <<'PY' 2>&1 | tee -a "$RES"
import json, sys
d = json.load(open(sys.argv[1])); f = d["frame"]; arm = sys.argv[2]
print(f"BFCL [{arm}] run_id={d.get('run_id')} summary={[(s['label'], s['value']) for s in f.get('summary', [])]}", flush=True)
PY
  python3 - "$OUT/bfcl-$ARM.json" > "$OUT/rescore.sh" <<'PY2'
import json, re, sys
r = (json.load(open(sys.argv[1]))["frame"].get("verdict") or {}).get("reason", "")
m = re.search(r"rescored: (\S+/python) (\S+/score\.py) --dataset (\S+) --responses (\S+) failed", r)
if m:
    py, sc, ds, rs = m.groups()
    print(f'"{py}" -m pip install -q soundfile && "{py}" "{sc}" --dataset "{ds}" --responses "{rs}"')
PY2
  if [ -s "$OUT/rescore.sh" ]; then
    bash "$OUT/rescore.sh" > "$OUT/rescore.out" 2>&1
    tail -5 "$OUT/rescore.out" | cut -c1-600 | tee -a "$RES"
  fi
  audit_tail "bfcl-$ARM" "$OUT/serve-bfcl-$ARM.log"
  log "DONE mode=bfcl arm=$ARM"
  exit 0
fi

log "unknown mode: $MODE"; exit 1
