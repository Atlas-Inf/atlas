#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix Halo smoke + controlled A/B + stage profile + 16K needle gate
# for RadixArk/Qwen4-35B-A3B-NVFP4 (+ RadixArk/Qwen4-35B-A3B-Dflash2).
#
#   scripts/devlab/qwen4_35b_a3b_smoke.sh [arms...]
#   default arms: ootb-mtp ootb-dflash2 ootb-dflash2-vl2off ootb-dflash2-bf16head prof-k8 ootb-dflash2-ctrl2
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
# Some ephemeral runners mount /mnt/scratch/cache/hf read-only to the runner user;
# fall back to a writable cache under $RUNNER_TEMP (or /mnt/scratch) when needed.
if [ -n "${HF_HOME:-}" ] && ! ( mkdir -p "$HF_HOME/hub" 2>/dev/null && [ -w "$HF_HOME/hub" ] ); then
  for cand in "${RUNNER_TEMP:-/tmp}/hf-cache" "$PWD/.hf-cache"; do
    if mkdir -p "$cand/hub" 2>/dev/null && [ -w "$cand/hub" ]; then
      export HF_HOME="$cand"; break
    fi
  done
fi
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
ARMS=("$@")
[ ${#ARMS[@]} -eq 0 ] && ARMS=(ootb-mtp ootb-dflash2 ootb-dflash2-vl2off ootb-dflash2-bf16head prof-k8 ootb-dflash2-ctrl2)
PORT=18088
log "ref $(git rev-parse --short=9 HEAD) arms=${ARMS[*]} host=$(hostname) HF_HOME=${HF_HOME:-unset}"
df -h "$HOME" "$HFC" "${RUNNER_TEMP:-/tmp}" 2>/dev/null | tee -a "$RES" || true

# Fetch NVFP4 target (46.9 GB) and DFlash2 drafter (790 MB) into HF cache.
t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "NVFP4 ready in $(( $(date +%s) - t0 ))s at $CK"
DF=""
for a in "${ARMS[@]}"; do
  case "$a" in
    dflash2*|ootb-dflash2*|prof-k8)
      t1=$(date +%s)
      DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; DF=""; }
      [ -n "$DF" ] && log "DFlash2 ready in $(( $(date +%s) - t1 ))s at $DF"
      break ;;
  esac
done

start_ootb_arm() { # label env... (tests out-of-the-box serve-amd.sh + MODEL.toml defaults)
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
  grep -iE "Resolved kernel target|Selected kernel target|DFlash γ=|DFlash window=|DFlash speculative|DFlash twins:|PLE at MODEL|KV cache:|LM head|FP8_GDN|DECODE_FUSE|qwen4exp_decode_fuse|PAGE-LOCKED|WARN" "$logfile" \
    | grep -vE "PLACEHOLDER|Vision encoder|raising --ssm|SSM snapshot pool|rope_scaling|vocab-split|teardown swept" \
    | head -24 | cut -c1-240 | sed "s/^/  [$label] /" | tee -a "$RES" || true
  return 0
}

start_arm() { # label env... [-- extra_cli...]
  local label=$1; shift
  local env_args=() cli_args=() seen_sep=0
  for arg in "$@"; do
    if [ "$seen_sep" = 0 ] && [ "$arg" = "--" ]; then
      seen_sep=1; continue
    fi
    if [ "$seen_sep" = 0 ]; then env_args+=("$arg"); else cli_args+=("$arg"); fi
  done
  local logfile="$OUT/serve-$label.log"
  log "=== starting arm: $label env=[${env_args[*]}] cli=[${cli_args[*]}] ==="
  t_boot=$(date +%s)
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b GPU_UTIL=0.70 MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      LM_HEAD=bf16 ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 SSM_CKPT_INTERVAL=512 ${env_args[@]+"${env_args[@]}"} \
      ./serve-amd.sh "$CK" --request-timeout 0 ${cli_args[@]+"${cli_args[@]}"} ) > "$logfile" 2>&1 &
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
  grep -iE "Resolved kernel target|Selected kernel target|Loaded tokenizer|DFlash|PLE at MODEL|KV cache:|LM head|MoE transpose:|FP8_GDN|piecewise|unresolved|PAGE-LOCKED|WARN" "$logfile" \
    | grep -vE "PLACEHOLDER|Vision encoder|raising --ssm|SSM snapshot pool|rope_scaling|vocab-split|teardown swept" \
    | head -22 | cut -c1-240 | sed "s/^/  [$label] /" | tee -a "$RES" || true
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

# 1b. Longer thinking-on coding/math prompt (measures DFlash2 AL inside <think>)
r1b = post("think-on-512", {"model": MODEL, "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "user", "content": "Solve step by step: find all integers n such that n^2 + 3n + 2 is divisible by n + 4, then verify your answer in Python."}]})
if r1b:
    m1b = r1b["choices"][0]["message"]
    print(f"  [{label}] think-on-512: content_len={len(m1b.get('content') or '')} reasoning_len={len(m1b.get('reasoning_content') or '')} usage={r1b.get('usage')}", flush=True)

# 2. Thinking OFF via reasoning_effort='none'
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
    print(f"  [{label}] greedy match vs base-ctrl: {same}/{len(ref)}", flush=True)
PY
}

think_on_panel() { # label
  python3 - "$PORT" "$1" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
port, label = sys.argv[1:3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
panel = [
    ("think-math", "Prove that there are infinitely many primes congruent to 3 mod 4, then check the first 10 such primes."),
    ("think-code", "Design and implement a thread-safe bounded ring buffer in Rust with push, pop, and unit tests."),
    ("think-prose", "Compare the engineering trade-offs of suspension bridges versus cable-stayed bridges across span length, wind stability, and maintenance."),
]
for tag, prompt in panel:
    body = {"model": MODEL, "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "user", "content": f"({label}-{tag}) {prompt}"}]}
    t0 = time.time()
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.load(r)
    wall = time.time() - t0
    u = res.get("usage", {})
    ct = u.get("completion_tokens", 0)
    acc = (u.get("completion_tokens_details") or {}).get("accepted_prediction_tokens", 0)
    tps = u.get("response_token/s", ct / max(wall, 1e-6))
    ttft = u.get("time_to_first_token_ms", 0.0)
    print(f"  [{label}] {tag}: {ct} tok  {tps:.1f} tok/s (wall={wall:.2f}s ttft={ttft:.0f}ms acc={acc})", flush=True)
PY
}

needle_16k() { # label
  python3 - "$PORT" "$1" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
port, label = sys.argv[1:3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
# ~16K tokens of deterministic filler with 3 needles at ~25%, ~55%, ~85%.
para = (
    "Harbor records from the northern district note routine lighthouse inspections, "
    "lamp wick replacements, oil deliveries by supply schooner, barometer logs, "
    "and masonry repairs along the seawall during each seasonal survey. "
)
blocks = [f"[Entry {i:04d}] {para}" for i in range(420)]
needles = [
    (105, "ALPHA-7392-KESTREL"),
    (230, "BETA-4815-LANTERN"),
    (360, "GAMMA-9061-COMPASS"),
]
for idx, code in needles:
    blocks[idx] += f" IMPORTANT ARCHIVE CODE: {code}. "
doc = "\n".join(blocks)
prompt = (
    f"Read the archive below and return ONLY the three IMPORTANT ARCHIVE CODE strings "
    f"(ALPHA, BETA, GAMMA) separated by commas.\n\n{doc}"
)
body = {
    "model": MODEL, "temperature": 0, "max_tokens": 128,
    "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False},
    "messages": [{"role": "user", "content": prompt}],
}
t0 = time.time()
req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=600) as r:
    res = json.load(r)
wall = time.time() - t0
txt = (res["choices"][0]["message"].get("content") or "").strip()
u = res.get("usage", {})
hits = sum(code in txt for _, code in needles)
print(
    f"  [{label}] needle-16k: {hits}/3 hits  prompt_tokens={u.get('prompt_tokens')} "
    f"ttft={u.get('time_to_first_token_ms', 0):.0f}ms wall={wall:.2f}s reply={txt!r:.160}",
    flush=True,
)
PY
}

log_arm_tail() { # label logfile
  local label=$1 logfile=$2
  grep -iE "forward_rows_t|DFlash NVFP4|DFlash twins|LM head|MoE transpose|piecewise|PAGE-LOCKED|unresolved|decode graph|captured" "$logfile" \
    | head -16 | cut -c1-220 | sed "s/^/  [$label-audit] /" | tee -a "$RES" || true
  grep "mtp_accept_debug: Done:" "$logfile" | tail -16 | cut -c1-240 | sed "s/^/  [$label-done] /" | tee -a "$RES" || true
}

TUNED_ENV=(
  ATLAS_QWEN4EXP_FP8_GDN=1
  ATLAS_QWEN4EXP_HC_FAST=1
  ATLAS_PLE_FAULT_POOL=1
  ATLAS_PLE_CACHE_GB=4
)
GRAPH_ENV=(
  ATLAS_QWEN4EXP_DECODE_GRAPH=1
  ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE=1
)

for arm in "${ARMS[@]}"; do
  case "$arm" in
    ootb-mtp)
      if start_ootb_arm ootb-mtp; then
        sanity_and_greedy ootb-mtp "$OUT/greedy-ootb-mtp.json"
        python3 "$HERE/decode_h2h.py" $PORT ootb-mtp 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail ootb-mtp "$OUT/serve-ootb-mtp.log"
        ENGINE_DOWN
      fi ;;
    ootb-dflash2)
      [ -z "$DF" ] && { log "skipping ootb-dflash2 (download failed)"; continue; }
      if start_ootb_arm ootb-dflash2 DFLASH=1; then
        sanity_and_greedy ootb-dflash2 "$OUT/greedy-ootb-dflash2.json" "$OUT/greedy-ootb-mtp.json"
        think_on_panel ootb-dflash2
        python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        needle_16k ootb-dflash2
        log_arm_tail ootb-dflash2 "$OUT/serve-ootb-dflash2.log"
        ENGINE_DOWN
      fi ;;
    ootb-dflash2-vl2off)
      [ -z "$DF" ] && { log "skipping ootb-dflash2-vl2off (download failed)"; continue; }
      if start_ootb_arm ootb-dflash2-vl2off DFLASH=1 ATLAS_GEMV_VL2=0; then
        think_on_panel ootb-dflash2-vl2off
        python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2-vl2off 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail ootb-dflash2-vl2off "$OUT/serve-ootb-dflash2-vl2off.log"
        ENGINE_DOWN
      fi ;;
    ootb-dflash2-bf16head)
      [ -z "$DF" ] && { log "skipping ootb-dflash2-bf16head (download failed)"; continue; }
      if start_ootb_arm ootb-dflash2-bf16head DFLASH=1 LM_HEAD=bf16; then
        think_on_panel ootb-dflash2-bf16head
        python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2-bf16head 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail ootb-dflash2-bf16head "$OUT/serve-ootb-dflash2-bf16head.log"
        ENGINE_DOWN
      fi ;;
    ootb-dflash2-ctrl2)
      [ -z "$DF" ] && { log "skipping ootb-dflash2-ctrl2 (download failed)"; continue; }
      if start_ootb_arm ootb-dflash2-ctrl2 DFLASH=1; then
        think_on_panel ootb-dflash2-ctrl2
        python3 "$HERE/decode_h2h.py" $PORT ootb-dflash2-ctrl2 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail ootb-dflash2-ctrl2 "$OUT/serve-ootb-dflash2-ctrl2.log"
        ENGINE_DOWN
      fi ;;
    base-ctrl)
      if start_arm base-ctrl NUM_DRAFTS=0 DFLASH=0 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_HC_FAST=0 ATLAS_QWEN4EXP_DECODE_GRAPH=0; then
        sanity_and_greedy base-ctrl "$OUT/greedy-base-ctrl.json"
        python3 "$HERE/decode_h2h.py" $PORT base-ctrl 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        python3 "$HERE/prefill_h2h.py" $PORT base-ctrl 2>&1 | tail -4 | tee -a "$RES"
        log_arm_tail base-ctrl "$OUT/serve-base-ctrl.log"
        ENGINE_DOWN
      fi ;;
    base-tuned)
      if start_arm base-tuned NUM_DRAFTS=0 DFLASH=0 "${TUNED_ENV[@]}" "${GRAPH_ENV[@]}"; then
        sanity_and_greedy base-tuned "$OUT/greedy-base-tuned.json"
        python3 "$HERE/decode_h2h.py" $PORT base-tuned 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail base-tuned "$OUT/serve-base-tuned.log"
        ENGINE_DOWN
      fi ;;
    mtp1-tuned)
      if start_arm mtp1-tuned NUM_DRAFTS=1 DFLASH=0 "${TUNED_ENV[@]}" "${GRAPH_ENV[@]}"; then
        sanity_and_greedy mtp1-tuned "$OUT/greedy-mtp1-tuned.json" "$OUT/greedy-base-tuned.json"
        python3 "$HERE/decode_h2h.py" $PORT mtp1-tuned 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail mtp1-tuned "$OUT/serve-mtp1-tuned.log"
        ENGINE_DOWN
      fi ;;
    mtp3-tuned)
      if start_arm mtp3-tuned NUM_DRAFTS=3 DFLASH=0 ATLAS_QWEN4EXP_MTP_DEPTH=3 "${TUNED_ENV[@]}" "${GRAPH_ENV[@]}"; then
        sanity_and_greedy mtp3-tuned "$OUT/greedy-mtp3-tuned.json" "$OUT/greedy-base-tuned.json"
        python3 "$HERE/decode_h2h.py" $PORT mtp3-tuned 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail mtp3-tuned "$OUT/serve-mtp3-tuned.log"
        ENGINE_DOWN
      fi ;;
    dflash2-nograph)
      [ -z "$DF" ] && { log "skipping dflash2-nograph (download failed)"; continue; }
      if start_arm dflash2-nograph DFLASH=1 DRAFT_MODEL="$DF" DFLASH_GAMMA=8 \
           ATLAS_DFLASH_SPEC_THINK=1 ATLAS_DFLASH_NVFP4_HEAD=1 \
           ATLAS_DFLASH_CTX_ASYNC_POS=1 ATLAS_DFLASH_ASYNC_UPLOADS=1 \
           "${TUNED_ENV[@]}" ATLAS_QWEN4EXP_DECODE_GRAPH=0 -- --dflash-window-size 2048; then
        sanity_and_greedy dflash2-nograph "$OUT/greedy-dflash2-nograph.json" "$OUT/greedy-base-tuned.json"
        think_on_panel dflash2-nograph
        python3 "$HERE/decode_h2h.py" $PORT dflash2-nograph 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail dflash2-nograph "$OUT/serve-dflash2-nograph.log"
        ENGINE_DOWN
      fi ;;
    dflash2-tuned)
      [ -z "$DF" ] && { log "skipping dflash2-tuned (download failed)"; continue; }
      if start_arm dflash2-tuned DFLASH=1 DRAFT_MODEL="$DF" DFLASH_GAMMA=8 \
           ATLAS_DFLASH_SPEC_THINK=1 ATLAS_DFLASH_NVFP4_HEAD=1 \
           ATLAS_DFLASH_CTX_ASYNC_POS=1 ATLAS_DFLASH_ASYNC_UPLOADS=1 \
           "${TUNED_ENV[@]}" "${GRAPH_ENV[@]}" -- --dflash-window-size 2048; then
        sanity_and_greedy dflash2-tuned "$OUT/greedy-dflash2-tuned.json" "$OUT/greedy-base-tuned.json"
        think_on_panel dflash2-tuned
        python3 "$HERE/decode_h2h.py" $PORT dflash2-tuned 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        needle_16k dflash2-tuned
        log_arm_tail dflash2-tuned "$OUT/serve-dflash2-tuned.log"
        ENGINE_DOWN
      fi ;;
    dflash2-fp4-tuned)
      [ -z "$DF" ] && { log "skipping dflash2-fp4-tuned (download failed)"; continue; }
      if start_arm dflash2-fp4-tuned LM_HEAD=nvfp4 DFLASH=1 DRAFT_MODEL="$DF" DFLASH_GAMMA=8 \
           ATLAS_DFLASH_SPEC_THINK=1 \
           ATLAS_DFLASH_CTX_ASYNC_POS=1 ATLAS_DFLASH_ASYNC_UPLOADS=1 \
           "${TUNED_ENV[@]}" "${GRAPH_ENV[@]}" -- --dflash-window-size 2048; then
        sanity_and_greedy dflash2-fp4-tuned "$OUT/greedy-dflash2-fp4-tuned.json" "$OUT/greedy-base-tuned.json"
        think_on_panel dflash2-fp4-tuned
        python3 "$HERE/decode_h2h.py" $PORT dflash2-fp4-tuned 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
        log_arm_tail dflash2-fp4-tuned "$OUT/serve-dflash2-fp4-tuned.log"
        ENGINE_DOWN
      fi ;;
    prof-k8)
      [ -z "$DF" ] && { log "skipping prof-k8 (download failed)"; continue; }
      if start_ootb_arm prof-k8 DFLASH=1 ATLAS_QWEN4EXP_DECODE_GRAPH=0 ATLAS_QWEN4EXP_VERIFY_PROF=1; then
        python3 - "$PORT" <<'PY' | tee -a "$RES"
import json, sys, urllib.request
port = sys.argv[1]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
for tag, body in [
    ("prof-think", {"model": MODEL, "temperature": 0, "max_tokens": 96,
                    "messages": [{"role": "user", "content": "Compute 37 * 43 step by step."}]}),
    ("prof-prose", {"model": MODEL, "temperature": 0, "max_tokens": 96, "reasoning_effort": "off",
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": "Explain how tidal power turbines work."}]}),
]:
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    print(f"  [prof-k8] {tag}: usage={r.get('usage')}", flush=True)
PY
        python3 - "$OUT/serve-prof-k8.log" <<'PY' | tee -a "$RES"
import re, statistics, sys
stages = {}
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"hc-verify K=(\d+) \[([^\]]+)\]: (\d+)us", line)
    if m:
        stages.setdefault((int(m.group(1)), m.group(2)), []).append(int(m.group(3)))
for (k, st), vals in sorted(stages.items()):
    print(f"  [prof-k8] K={k} stage={st:22s} n={len(vals):3d} med={statistics.median(vals):7.1f}us mean={statistics.mean(vals):7.1f}us sum30L={statistics.median(vals)*30/1000:.2f}ms", flush=True)
PY
        ENGINE_DOWN
      fi ;;
    *) log "unknown arm: $arm" ;;
  esac
done
log "DONE"
