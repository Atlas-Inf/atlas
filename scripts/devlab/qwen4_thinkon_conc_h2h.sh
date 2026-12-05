#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Same-box Thinking-On Concurrency (C1/C2/C4/C8) Head-to-Head on AMD Strix Halo:
# Atlas main (DFlash2 gamma=8, active at C1..C8) vs llama.cpp master (UD-Q4_K_XL).
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
if [ -n "${HF_HOME:-}" ] && ! ( mkdir -p "$HF_HOME/hub" 2>/dev/null && [ -w "$HF_HOME/hub" ] ); then
  for cand in "${RUNNER_TEMP:-/tmp}/hf-cache" "$PWD/.hf-cache"; do
    if mkdir -p "$cand/hub" 2>/dev/null && [ -w "$cand/hub" ]; then export HF_HOME="$cand"; break; fi
  done
fi
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
PORT=18096
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname) HF_HOME=${HF_HOME:-unset}"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release"; exit 1; }
log "atlas binary $(sha256sum target/release/spark | cut -c1-16)"

run_thinkon_conc() { # label
  python3 - "$PORT" "$1" <<'PY' | tee -a "$RES"
import json, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT, label = sys.argv[1], sys.argv[2]
BASE = f"http://127.0.0.1:{PORT}"
MODEL = json.loads(urllib.request.urlopen(f"{BASE}/v1/models", timeout=30).read())["data"][0]["id"]

PROMPTS = [
    "Prove that there are infinitely many primes congruent to 3 mod 4, then check the first five examples carefully.",
    "Solve the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} + n with a_0 = 1, a_1 = 4. Derive the closed form and verify n=0..4.",
    "Design a lock-free ring buffer in C++20 for a single producer and single consumer. Explain memory orderings and write the code.",
    "A fair 6-sided die is rolled until two consecutive 6s appear. Compute the exact expected number of rolls using states.",
    "Find all integer solutions to x^2 - 2 y^2 = 1 with 1 <= x <= 100 and explain the Pell recurrence.",
    "Explain why B-trees outperform red-black trees on SSDs, derive cache-line miss counts, and sketch a node split in Rust.",
    "Evaluate the integral of x^2 * e^(-x) from 0 to infinity step by step and check using the Gamma function.",
    "You have 12 coins, one counterfeit (heavier or lighter), and a balance scale. Give a complete 3-weighing decision tree.",
]

def post(prompt, max_tokens=512, stream=False):
    body = {
        "model": MODEL, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    if not stream:
        with urllib.request.urlopen(req, timeout=360) as r:
            return time.time() - t0, json.load(r)
    ttft = None; ct = 0
    with urllib.request.urlopen(req, timeout=360) as r:
        for raw in r:
            l = raw.decode(errors="replace").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            o = json.loads(l[5:])
            if ttft is None and o.get("choices"):
                d = o["choices"][0].get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    ttft = time.time() - t0
            if o.get("usage"): ct = o["usage"].get("completion_tokens", ct)
    return time.time() - t0, ttft, ct

# Warmup
post("(warm) What is 19 * 23? Show one step.", max_tokens=16)

# Thinking-on C1, C2, C4, C8 (2 reps each, unique tag per request to prevent prefix cache reuse!)
tag = 0
for c in (1, 2, 4, 8):
    reps = []
    tot_list = []
    for rep in range(2):
        qs = []
        for i in range(c):
            tag += 1
            qs.append(f"[req-{tag}] {PROMPTS[i % len(PROMPTS)]}")
        t0 = time.time()
        with ThreadPoolExecutor(c) as ex:
            out = list(ex.map(lambda q: post(q, max_tokens=512), qs))
        wall = time.time() - t0
        toks = sum(d["usage"]["completion_tokens"] for _, d in out)
        # Verify thinking actually engaged (check reasoning_content or <think>)
        think_hits = sum(1 for _, d in out if (d["choices"][0]["message"].get("reasoning_content") or "<think>" in (d["choices"][0]["message"].get("content") or "")))
        reps.append(toks / wall)
        tot_list.append((toks, round(wall, 2), think_hits))
    med = statistics.median(reps)
    print(f"  [{label}] THINK-ON C{c} aggregate: {med:.1f} tok/s  reps={[round(x,1) for x in reps]}  details={tot_list}", flush=True)
PY
}

# 1. Atlas DFlash2 arms (exact merged main f643c29f3)
t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED"; exit 1; }
DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED"; exit 1; }
log "Atlas weights ready in $(( $(date +%s) - t0 ))s"

for arm in atlas-dflash2-bf16-cap8 atlas-dflash2-fast-cap8 atlas-dflash2-deep-cap8; do
  EXTRA=()
  case "$arm" in
    atlas-dflash2-bf16-cap8) EXTRA=(DFLASH=1 ATLAS_MTP_MAX_SEQS=8 ATLAS_DFLASH_BATCH_DEPTH=1:7,2:7,4:5,8:3) ;;
    atlas-dflash2-fast-cap8) EXTRA=(DFLASH=1 ATLAS_MTP_MAX_SEQS=8 ATLAS_DFLASH_BATCH_DEPTH=1:7,2:7,4:5,8:3 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1) ;;
    atlas-dflash2-deep-cap8) EXTRA=(DFLASH=1 ATLAS_MTP_MAX_SEQS=8 ATLAS_DFLASH_BATCH_DEPTH=1:7,2:7,4:7,8:4) ;;
  esac
  logfile="$OUT/serve-$arm.log"
  log "=== starting $arm env=[${EXTRA[*]}] ==="
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 "${EXTRA[@]}" \
      ./serve-amd.sh "$CK" --request-timeout 0 ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; sleep 4
  }
  if wait_ready $PORT 360; then
    log "$arm READY (model=$MID)"
    run_thinkon_conc "$arm"
    grep -a "mtp_accept_debug: Done:" "$logfile" | tail -16 | cut -c1-190 | sed "s/^/  [$arm-acc] /" | tee -a "$RES" || true
  else
    log "$arm SERVE FAILED"
    tail -20 "$logfile" | tee -a "$RES"
  fi
  ENGINE_DOWN
done

# 2. llama.cpp master (ROCm HIP gfx1151, UD-Q4_K_XL, same box, same thinking-on prompts!)
log "=== building llama.cpp master (GGML_HIP=ON gfx1151) ==="
LLAMA_REF=master llama_build || { log "llama_build failed"; exit 1; }
GGDIR=$(hf_get unsloth/Qwen4-35B-A3B-GGUF "UD-Q4_K_XL/*") || { log "GGUF DOWNLOAD FAILED"; exit 1; }
GGUF="$GGDIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
logfile="$OUT/serve-llamacpp.log"
log "=== starting llamacpp (UD-Q4_K_XL, -ngl 999 -fa on --jinja -ot per_layer_token_embd=CPU -np 8 -c 262144) ==="
"$LB/llama-server" -m "$GGUF" -ngl 999 -fa on --jinja -ot per_layer_token_embd=CPU \
  -np 8 -c 262144 --host 127.0.0.1 --port $PORT > "$logfile" 2>&1 &
LPID=$!
ENGINE_ALIVE() { kill -0 $LPID 2>/dev/null; }
ENGINE_DOWN() {
  kill -INT $LPID 2>/dev/null || true
  for _ in $(seq 1 30); do kill -0 $LPID 2>/dev/null || break; sleep 2; done
  kill -9 $LPID 2>/dev/null || true; wait $LPID 2>/dev/null || true; sleep 4
}
if wait_ready $PORT 360; then
  log "llamacpp READY (model=$MID)"
  run_thinkon_conc llamacpp
else
  log "llamacpp SERVE FAILED"
  tail -30 "$logfile" | tee -a "$RES"
fi
ENGINE_DOWN
log "THINKON CONC H2H DONE"
