#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix Halo smoke + benchmark for RadixArk/Qwen4-35B-A3B-NVFP4 (+ DFlash2).
#
#   scripts/devlab/qwen4_35b_a3b_smoke.sh [arms...]
#   default arms: base mtp1 dflash2 dflash2-fp4
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(base mtp1 dflash2 dflash2-fp4)
PORT=18088
log "ref $(git rev-parse --short=9 HEAD) arms=${ARMS[*]} host=$(hostname) HF_HOME=${HF_HOME:-unset}"
df -h "$HOME" "$HFC" "${RUNNER_TEMP:-/tmp}" 2>/dev/null | tee -a "$RES" || true

# Fetch NVFP4 target (43.7 GB) and DFlash2 drafter (754 MB) into HF cache.
t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "NVFP4 ready in $(( $(date +%s) - t0 ))s at $CK"
t_warm=$(date +%s)
cat "$CK"/model-0000[1-5]-of-00011.safetensors > /dev/null 2>&1 || true
log "PLE shards pre-warmed into page cache in $(( $(date +%s) - t_warm ))s"
DF=""
for a in "${ARMS[@]}"; do
  case "$a" in
    dflash2*)
      t1=$(date +%s)
      DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; DF=""; }
      [ -n "$DF" ] && log "DFlash2 ready in $(( $(date +%s) - t1 ))s at $DF"
      break ;;
  esac
done

start_arm() { # label extra_env...
  local label=$1; shift
  local logfile="$OUT/serve-$label.log"
  log "=== starting arm: $label ==="
  t_boot=$(date +%s)
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b GPU_UTIL=0.70 MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      LM_HEAD=bf16 ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 SSM_CKPT_INTERVAL=512 "$@" \
      ./serve-amd.sh "$CK" --request-timeout 0 ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true
    sleep 5; true
  }
  if ! wait_ready $PORT 900; then
    log "$label SERVE FAILED after $(( $(date +%s) - t_boot ))s"
    grep -aiE "error|panic|fail|unresolved|missing|refus" "$logfile" | tail -25 | cut -c1-300 | tee -a "$RES"
    tail -30 "$logfile" | cut -c1-300 | tee -a "$RES"
    ENGINE_DOWN
    return 1
  fi
  log "$label READY in $(( $(date +%s) - t_boot ))s (model=$MID)"
  grep -iE "Resolved kernel target|Loaded tokenizer|DFlash|PLE|KV cache|audit" "$logfile" | head -12 | cut -c1-220 | sed "s/^/  [$label] /" | tee -a "$RES"
  return 0
}

sanity_and_greedy() { # label greedy_out_file [ref_greedy_file]
  python3 - "$PORT" "$1" "$2" "${3:-}" <<'PY' | tee -a "$RES"
import json, sys, urllib.error, urllib.request
port, label, out_path, ref_path = sys.argv[1:5]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
def post(tag, body):
    try:
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode(errors="replace")[:200]
        print(f"  [{label}] {tag}: HTTP {e.code} {err_body}", flush=True)
        return None
    except Exception as e:
        print(f"  [{label}] {tag}: ERROR {e}", flush=True)
        return None

# 1. Thinking ON (default effort 'high')
r1 = post("think-on", {"model": MODEL, "temperature": 0, "max_tokens": 256,
           "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}]})
if r1:
    m1 = r1["choices"][0]["message"]
    print(f"  [{label}] think-on: content={m1.get('content')!r:.120} reasoning_len={len(m1.get('reasoning_content') or '')} usage={r1.get('usage')}", flush=True)

# 1b. Longer thinking-on coding/math prompt (measures DFlash2 acceptance length in <think> + answer)
r1b = post("think-on-512", {"model": MODEL, "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "user", "content": "Solve step by step: find all integers n such that n^2 + 3n + 2 is divisible by n + 4, then verify your answer in Python."}]})
if r1b:
    m1b = r1b["choices"][0]["message"]
    print(f"  [{label}] think-on-512: content_len={len(m1b.get('content') or '')} reasoning_len={len(m1b.get('reasoning_content') or '')} usage={r1b.get('usage')}", flush=True)

# 2. Thinking OFF via reasoning_effort='none' (tests effort_uses_off translation)
r2 = post("think-off", {"model": MODEL, "temperature": 0, "max_tokens": 64, "reasoning_effort": "none",
           "chat_template_kwargs": {"enable_thinking": False},
           "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]})
if r2:
    m2 = r2["choices"][0]["message"]
    print(f"  [{label}] think-off: content={m2.get('content')!r:.120} usage={r2.get('usage')}", flush=True)

# 3. Tool call check
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r3 = post("tool-call", {"model": MODEL, "temperature": 0, "max_tokens": 128, "reasoning_effort": "off",
           "chat_template_kwargs": {"enable_thinking": False}, "tools": tools,
           "messages": [{"role": "user", "content": "Check the weather in Tokyo."}]})
if r3:
    m3 = r3["choices"][0]["message"]
    print(f"  [{label}] tool-call: tool_calls={m3.get('tool_calls')!r:.180} content={m3.get('content')!r:.80}", flush=True)

# 4. 4 greedy replies (thinking off) for cross-arm exactness check
prompts = [
    "Explain why the sky is blue in two sentences.",
    "Write a Python function that reverses a singly linked list.",
    "List 5 prime numbers greater than 100 as a JSON array.",
    "Summarize the difference between TCP and UDP in three bullet points.",
]
replies = []
for idx, p in enumerate(prompts):
    rr = post(f"greedy-{idx}", {"model": MODEL, "temperature": 0, "max_tokens": 128, "reasoning_effort": "off",
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": p}]})
    replies.append((rr["choices"][0]["message"].get("content") or "") if rr else "__ERROR__")
open(out_path, "w").write(json.dumps(replies, indent=2))
if ref_path:
    ref = json.load(open(ref_path))
    same = sum(a == b for a, b in zip(replies, ref))
    print(f"  [{label}] greedy match vs base: {same}/{len(ref)}", flush=True)
PY
}

for arm in "${ARMS[@]}"; do
  case "$arm" in
    base)
      if start_arm base NUM_DRAFTS=0 DFLASH=0; then
        sanity_and_greedy base "$OUT/greedy-base.json"
        python3 "$HERE/decode_h2h.py" $PORT base 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        python3 "$HERE/prefill_h2h.py" $PORT base 2>&1 | tail -4 | tee -a "$RES"
        grep -iE "kernel_gate|unresolved|forward_rows_t|BlockDiffusionDraftHead|DFlash NVFP4|small-M GEMM|LM head kept|MoE transpose:" "$OUT/serve-base.log" | cut -c1-220 | sed "s/^/  [base-audit] /" | tee -a "$RES" || true
        ENGINE_DOWN
      fi ;;
    mtp1)
      if start_arm mtp1 NUM_DRAFTS=1 DFLASH=0; then
        sanity_and_greedy mtp1 "$OUT/greedy-mtp1.json" "$OUT/greedy-base.json"
        python3 "$HERE/decode_h2h.py" $PORT mtp1 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        grep "mtp_accept_debug: Done:" "$OUT/serve-mtp1.log" | tail -8 | cut -c1-220 | sed "s/^/  [mtp1] /" | tee -a "$RES" || true
        ENGINE_DOWN
      fi ;;
    dflash2)
      [ -z "$DF" ] && { log "skipping dflash2 (download failed)"; continue; }
      if start_arm dflash2 DFLASH=1 DRAFT_MODEL="$DF" DFLASH_GAMMA=8 ATLAS_DFLASH_SPEC_THINK=1; then
        sanity_and_greedy dflash2 "$OUT/greedy-dflash2.json" "$OUT/greedy-base.json"
        python3 "$HERE/decode_h2h.py" $PORT dflash2 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        grep -iE "kernel_gate|unresolved|forward_rows_t|BlockDiffusionDraftHead|DFlash NVFP4|small-M GEMM|LM head kept|MoE transpose:" "$OUT/serve-dflash2.log" | cut -c1-220 | sed "s/^/  [dflash2-audit] /" | tee -a "$RES" || true
        grep "mtp_accept_debug: Done:" "$OUT/serve-dflash2.log" | tail -16 | cut -c1-220 | sed "s/^/  [dflash2] /" | tee -a "$RES" || true
        ENGINE_DOWN
      fi ;;
    dflash2-fp4)
      [ -z "$DF" ] && { log "skipping dflash2-fp4 (download failed)"; continue; }
      if start_arm dflash2-fp4 LM_HEAD=nvfp4 DFLASH=1 DRAFT_MODEL="$DF" DFLASH_GAMMA=8 ATLAS_DFLASH_SPEC_THINK=1; then
        sanity_and_greedy dflash2-fp4 "$OUT/greedy-dflash2-fp4.json" "$OUT/greedy-base.json"
        python3 "$HERE/decode_h2h.py" $PORT dflash2-fp4 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        grep -iE "kernel_gate|unresolved|forward_rows_t|BlockDiffusionDraftHead|DFlash NVFP4|small-M GEMM|LM head|MoE transpose:" "$OUT/serve-dflash2-fp4.log" | cut -c1-220 | sed "s/^/  [dflash2-fp4-audit] /" | tee -a "$RES" || true
        grep "mtp_accept_debug: Done:" "$OUT/serve-dflash2-fp4.log" | tail -16 | cut -c1-220 | sed "s/^/  [dflash2-fp4] /" | tee -a "$RES" || true
        ENGINE_DOWN
      fi ;;
    *) log "unknown arm: $arm" ;;
  esac
done
log "DONE"
