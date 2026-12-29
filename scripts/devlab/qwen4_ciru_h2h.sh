#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# True same-box DevLab Strix Halo (gfx1151, 128 GB) head-to-head on unmodified main:
#   1. Ciru MASTERCLASS v6.1 via Lemonade Server v2026.52.0 (dflash, mtp, ar)
#   2. Atlas main OOTB SPEED=1 (dflash2 baseline)
#   3. Atlas main + Tier-0 already-in-tree levers (GPU_UTIL=0.92, ATLAS_PLE_RESIDENT=1,
#      ATLAS_QWEN4EXP_FP8_QSA=1, LM_HEAD=nvfp4, MAX_PREFILL_TOKENS=8192,
#      ATLAS_MTP_GATE_FORCE=1, ATLAS_DFLASH_COPY_DRAFTS=1, ATLAS_DFLASH_BATCH_DEPTH)
#      for AR, 1207 MTP-3 K=4, and DFlash2
#   4. Short rocprofv3 kernel-trace stats on Atlas Tier-0 AR & DFlash2 (post-H2H)
set -uo pipefail

OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
WORK="${RUNNER_TEMP:-/tmp}/ciru-h2h"; mkdir -p "$WORK"

if [ -n "${HF_HOME:-}" ] && ! ( mkdir -p "$HF_HOME/hub" 2>/dev/null && [ -w "$HF_HOME/hub" ] ); then
  for cand in "${RUNNER_TEMP:-/tmp}/hf-cache" "$PWD/.hf-cache"; do
    if mkdir -p "$cand/hub" 2>/dev/null && [ -w "$cand/hub" ]; then
      export HF_HOME="$cand"; break
    fi
  done
fi
export HF_HUB_CACHE="$HF_HOME/hub"

HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
JSON_OUT="$OUT/h2h_results.json"

log "ref $(git rev-parse --short=9 HEAD) parent=$(git rev-parse --short=9 HEAD~1) host=$(hostname) kernel=$(uname -r) HF_HOME=${HF_HOME:-unset}"
df -h "$HF_HOME" "$WORK" "$OUT" 2>/dev/null | sed 's/^/  [df] /' | tee -a "$RES"
free -h | head -2 | sed 's/^/  [mem] /' | tee -a "$RES"

SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release"; exit 1; }
log "atlas binary $(sha256sum target/release/spark | cut -c1-16)"

# ── Unified Engine-Agnostic H2H Suite ────────────────────────────────────────
run_h2h_suite() { # port label model_id_override(optional) engine_kind(atlas|lemonade|loom)
  local port=$1 label=$2 mid_override=${3:-} kind=${4:-atlas}
  python3 - "$port" "$label" "$mid_override" "$kind" "$JSON_OUT" <<'PY' | tee -a "$RES"
import json, os, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port, label, mid_override, kind, json_out = sys.argv[1:6]
BASE = f"http://127.0.0.1:{port}"
URL = f"{BASE}/v1/chat/completions"

if mid_override:
    MODEL = mid_override
else:
    mdata = json.loads(urllib.request.urlopen(f"{BASE}/v1/models", timeout=30).read())
    MODEL = mdata["data"][0]["id"]

def post(body, stream=False):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    if not stream:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        return time.time() - t0, d
    ptok = None; ctok = None; ttft = None; first_tok = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            l = raw.decode(errors="replace").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]":
                continue
            o = json.loads(l[5:])
            choices = o.get("choices") or []
            if choices and first_tok is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    first_tok = time.time() - t0
            if ttft is None:
                ttft = time.time() - t0
            u = o.get("usage") or {}
            if u.get("prompt_tokens"): ptok = u["prompt_tokens"]
            if u.get("completion_tokens"): ctok = u["completion_tokens"]
    return time.time() - t0, {"ptok": ptok, "ctok": ctok, "ttft": first_tok or ttft}

seq = [0]
def fresh(s):
    seq[0] += 1
    return f"(req {label}-{seq[0]}) {s}"

def think_off_fields():
    if kind == "atlas":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}

rec = {"label": label, "kind": kind, "model": MODEL, "metrics": {}}

# 0. Sanity: 17 * 23 (thinking-on + thinking-off)
try:
    w_s, d_s = post({"model": MODEL, "temperature": 0, "max_tokens": 256,
                     "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}]})
    msg = d_s["choices"][0]["message"]
    cont = (msg.get("content") or "").replace("\n", " ")[:60]
    rc_len = len(msg.get("reasoning_content") or "")
    print(f"  [{label}] sanity-math: ok={'391' in (msg.get('content') or '')} content={cont!r} rc_len={rc_len}", flush=True)
    rec["metrics"]["sanity_math_ok"] = ("391" in (msg.get("content") or ""))
except Exception as e:
    print(f"  [{label}] sanity-math: ERR {e}", flush=True)

try:
    w_o, d_o = post({"model": MODEL, "temperature": 0, "max_tokens": 32, **think_off_fields(),
                     "messages": [{"role": "user", "content": "What is 17 * 23? Number only."}]})
    msg_o = d_o["choices"][0]["message"]
    rc_o = len(msg_o.get("reasoning_content") or "")
    print(f"  [{label}] sanity-think-off: content={(msg_o.get('content') or '').strip()!r:.40} rc_len={rc_o}", flush=True)
    rec["metrics"]["think_off_rc_len"] = rc_o
except Exception as e:
    print(f"  [{label}] sanity-think-off: ERR {e}", flush=True)

# 1. Thinking-on 512-tok reasoning prompt
think_prompt = "Solve step by step: find all integers n such that n^2 + 3n + 2 is divisible by n + 4, then verify your answer in Python."
t_reps = []
for _ in range(2):
    w, d = post({"model": MODEL, "temperature": 0, "max_tokens": 512,
                 "messages": [{"role": "user", "content": fresh(think_prompt)}]})
    ct = d["usage"]["completion_tokens"]
    t_reps.append(ct / max(1e-6, w))
rec["metrics"]["think_on_512"] = round(statistics.median(t_reps), 2)
print(f"  [{label}] think-on-512: {statistics.median(t_reps):.1f} tok/s  reps={[round(x,1) for x in t_reps]}", flush=True)

# 2. Thinking-off short-prompt TTFT + C1 prose/code/json (512 tok x 3 reps)
def ask_off(content, n):
    w, d = post({"model": MODEL, "temperature": 0, "max_tokens": n, **think_off_fields(),
                 "messages": [{"role": "user", "content": content}]})
    return w, d["usage"]["completion_tokens"]

ttft = statistics.median(ask_off(fresh("Say yes."), 1)[0] for _ in range(3))
rec["metrics"]["short_ttft_ms"] = round(ttft * 1000, 1)
print(f"  [{label}] short-prompt ttft {ttft * 1000:.0f} ms", flush=True)

P = {
    "prose": "Write a calm, detailed essay about how lighthouses were staffed and maintained in the 1800s. Plain paragraphs only.",
    "code": "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using unittest. Code only.",
    "json": "Return a JSON array of 12 fictional library books. Each object has title, author, year, isbn, genres (array) and a one-sentence summary. JSON only.",
}
for k, p in P.items():
    v = []
    for _ in range(3):
        w, n = ask_off(fresh(p), 512)
        v.append((n - 1) / max(1e-6, w - ttft))
    rec["metrics"][f"c1_{k}"] = round(statistics.median(v), 2)
    print(f"  [{label}] C1 decode {k}: {statistics.median(v):.1f} tok/s  reps={[round(x,1) for x in v]}", flush=True)

# 2b. Ciru-style 5 short workloads (256 tok, streamed post-first TG, thinking off)
CIRU_P = {
    "ciru_code": "Write a complete, clean Python implementation of Dijkstra's shortest path algorithm using heapq, including type hints and a small runnable example.",
    "ciru_math": "Derive the closed-form ridge regression estimator from the penalized least squares objective, show the matrix calculus steps, and explain why the inverse always exists for lambda > 0.",
    "ciru_json": "Return a valid JSON specification for a 4-node distributed inference cluster with node IDs, GPUs, interconnect links, memory pools, and health checks. JSON only.",
    "ciru_prose": "Write a concise technical essay explaining how Walsh-Hadamard transforms reduce activation outliers in post-training quantization of transformer linear layers.",
    "ciru_refactor": "Refactor this Python rate limiter into a thread-safe TokenBucketLimiter class with burst capacity, refill_rate, acquire(tokens, timeout), and clean docstrings:\n```python\nimport time\nclass Limiter:\n    def __init__(self, rate): self.rate=rate; self.t=time.time(); self.tok=rate\n    def allow(self):\n        now=time.time(); self.tok=min(self.rate, self.tok+(now-self.t)*self.rate); self.t=now\n        if self.tok>=1: self.tok-=1; return True\n        return False\n```",
}
tot_gen_s = 0.0; tot_tok = 0
for k, p in CIRU_P.items():
    w, info = post({"model": MODEL, "temperature": 0, "max_tokens": 256, "stream": True,
                    "stream_options": {"include_usage": True}, **think_off_fields(),
                    "messages": [{"role": "user", "content": fresh(p)}]}, stream=True)
    ct = info["ctok"] or 256
    t_first = info["ttft"] or ttft
    gen_s = max(1e-6, w - t_first)
    tg = max(1, ct - 1) / gen_s
    tot_gen_s += gen_s; tot_tok += max(1, ct - 1)
    rec["metrics"][k] = round(tg, 2)
    print(f"  [{label}] {k} (256t): {tg:.1f} tok/s (ttft={t_first*1000:.0f}ms, ct={ct})", flush=True)
pooled_5 = tot_tok / max(1e-6, tot_gen_s)
rec["metrics"]["ciru_5prompt_pooled"] = round(pooled_5, 2)
print(f"  [{label}] ciru-5prompt pooled TG: {pooled_5:.1f} tok/s ({tot_tok} tok / {tot_gen_s:.2f}s)", flush=True)

# 3. Concurrency scaling C1, C2, C4, C8 (384 tok x 2 reps)
for c in (1, 2, 4, 8):
    v = []
    for _ in range(2):
        prompts = [fresh(list(P.values())[i % 3]) for i in range(c)]
        t0 = time.time()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda q: ask_off(q, 384), prompts))
        v.append(sum(n for _, n in res) / (time.time() - t0))
    rec["metrics"][f"c{c}_agg"] = round(statistics.median(v), 2)
    print(f"  [{label}] C{c} aggregate {statistics.median(v):.1f} tok/s  reps={[round(x,1) for x in v]}", flush=True)

# 4. Cold uncached prefill ladder (2K, 8K, 16K, 32K, unique GPL-3 text per rep)
W = open("/usr/share/common-licenses/GPL-3").read().split()
def gpl_text(ntok, seed):
    n = int(ntok * 0.75); s = (seed * 104729) % len(W); out = []
    while len(out) < n:
        out += W[s:s + n - len(out)]; s = 0
    return f"[{label}-{seed}] " + " ".join(out)

for ntok, reps in ((2048, 3), (8192, 3), (16384, 2), (32768, 2)):
    v = []
    for r in range(reps):
        w, info = post({"model": MODEL, "temperature": 0, "max_tokens": 1,
                        "stream": True, "stream_options": {"include_usage": True},
                        **think_off_fields(),
                        "messages": [{"role": "user", "content": gpl_text(ntok, 1000 * ntok + r) + "\n\nReply with one word."}]},
                       stream=True)
        v.append((w, info["ptok"] or ntok))
    med = statistics.median(x[0] for x in v)
    p = v[0][1]
    rec["metrics"][f"prefill_{ntok}"] = round(p / med, 1)
    print(f"  [{label}] prefill {p} tok: median {med:.2f} s -> {p / med:.0f} tok/s  all={[round(x[0], 2) for x in v]}", flush=True)

existing = []
if os.path.exists(json_out):
    try: existing = json.load(open(json_out))
    except Exception: existing = []
existing.append(rec)
json.dump(existing, open(json_out, "w"), indent=2)
PY
}

summarize_atlas_log() { # label logfile
  python3 - "$1" "$2" <<'PY' | tee -a "$RES"
import re, statistics, sys
label, path = sys.argv[1:3]
txt = re.sub(r'\x1b\[[0-9;]*m', '', open(path, errors="replace").read())
done = [l for l in txt.splitlines() if "Done:" in l and "tok_step=" in l]
ple_us = [int(m) for m in re.findall(r'PLE gather:.*resolve (\d+)us', txt)]
ple_miss = [int(m) for m in re.findall(r'PLE gather: \d+ ids, \d+ hits / (\d+) misses', txt)]
if done:
    tsteps = [float(m.group(1)) for l in done for m in [re.search(r'tok_step=([0-9.]+)', l)] if m and "256 tokens" in l or "512 tokens" in l]
    sers = [float(m.group(1)) for l in done for m in [re.search(r'serial=([0-9.]+)', l)] if m and ("256 tokens" in l or "512 tokens" in l)]
    if tsteps:
        print(f"  [{label}] accept (256/512t, n={len(tsteps)}): med tok_step={statistics.median(tsteps):.2f} max={max(tsteps):.2f} med_serial={statistics.median(sers):.2f}", flush=True)
if ple_us:
    print(f"  [{label}] PLE gathers={len(ple_us)} misses={sum(ple_miss)} med={statistics.median(ple_us)}us max={max(ple_us)}us", flush=True)
else:
    res = [l for l in txt.splitlines() if "PLE resident" in l or "PLE:" in l]
    print(f"  [{label}] PLE gathers=0 (resident) {(res[0][-110:] if res else '')}", flush=True)
PY
}

# ── PHASE 1: Ciru MASTERCLASS v6.1 via Lemonade Server v2026.52.0 ────────────
log "=== Pre-fetching ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS into HF cache ==="
t_ciru=$(date +%s)
CIRU_SNAP=$(hf_get ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS "") || { log "CIRU DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "Ciru MASTERCLASS ready in $(( $(date +%s) - t_ciru ))s at $CIRU_SNAP"

LEM_VER="2026.52.0"
LEM_DIR="$WORK/lemonade"
LEM_CACHE="$WORK/lemonade-cache"
LEM_PORT=18101
mkdir -p "$LEM_DIR" "$LEM_CACHE"
cat > "$LEM_CACHE/config.json" <<'JSON'
{
  "disable_model_filtering": true,
  "auto_check_model_updates": false
}
JSON

log "=== Installing Lemonade Server embeddable v${LEM_VER} ==="
curl -sSL "https://github.com/lemonade-sdk/lemonade/releases/download/v${LEM_VER}/lemonade-embeddable-${LEM_VER}-ubuntu-x64.tar.gz" \
  -o "$WORK/lemonade.tar.gz" && tar -xzf "$WORK/lemonade.tar.gz" -C "$LEM_DIR"
LEMOND_BIN=$(find "$LEM_DIR" -maxdepth 3 -type f -name "lemond" | head -1)
LEM_CLI=$(find "$LEM_DIR" -maxdepth 3 -type f -name "lemonade" | head -1)

if [ -x "${LEMOND_BIN:-}" ] && [ -x "${LEM_CLI:-}" ]; then
  export LEMONADE_HOST=127.0.0.1
  export LEMONADE_PORT=$LEM_PORT
  export LEMONADE_CACHE_DIR="$LEM_CACHE"
  "$LEMOND_BIN" "$LEM_CACHE" --host 127.0.0.1 --port "$LEM_PORT" --no-broadcast --log-file "$OUT/lemond.log" \
    > "$OUT/lemond-stdout.log" 2>&1 &
  LEMOND_PID=$!
  lem_ready=0
  for _ in $(seq 1 60); do
    kill -0 $LEMOND_PID 2>/dev/null || break
    if curl -sf "http://127.0.0.1:$LEM_PORT/api/v1/health" >/dev/null 2>&1 || \
       curl -sf "http://127.0.0.1:$LEM_PORT/v1/models" >/dev/null 2>&1; then
      lem_ready=1; break
    fi
    sleep 1
  done
  log "lemond ready=$lem_ready (pid=$LEMOND_PID)"
  if [ "$lem_ready" = 1 ]; then
    if "$LEM_CLI" pull user.Ciru-MASTERCLASS --checkpoint main ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS --recipe loom > "$OUT/lemonade-pull.log" 2>&1; then
      log "lemonade pull OK; loading user.Ciru-MASTERCLASS (vision-dflash-1m-c8)"
      t_load=$(date +%s)
      if "$LEM_CLI" load user.Ciru-MASTERCLASS > "$OUT/lemonade-load-dflash.log" 2>&1; then
        log "lemonade-ciru-dflash READY in $(( $(date +%s) - t_load ))s"
        run_h2h_suite $LEM_PORT lemonade-ciru-dflash "user.Ciru-MASTERCLASS" lemonade
        "$LEM_CLI" unload user.Ciru-MASTERCLASS >/dev/null 2>&1 || true
        sleep 3
      else
        log "lemonade load FAILED: $(tail -10 "$OUT/lemonade-load-dflash.log")"
      fi
    else
      log "lemonade pull FAILED: $(tail -10 "$OUT/lemonade-pull.log")"
    fi
  fi
  kill -INT $LEMOND_PID 2>/dev/null || true
  for _ in $(seq 1 15); do kill -0 $LEMOND_PID 2>/dev/null || break; sleep 1; done
  kill -9 $LEMOND_PID 2>/dev/null || true; wait $LEMOND_PID 2>/dev/null || true
  sleep 2
fi

LOOM_BIN=$(find "$LEM_CACHE" -type f -name "loom-serve" 2>/dev/null | head -1)
log "loom-serve binary: ${LOOM_BIN:-missing}"

run_direct_loom_preset() { # label preset port
  local label=$1 preset=$2 port=$3
  if [ -f "$JSON_OUT" ] && grep -q "\"label\": \"$label\"" "$JSON_OUT"; then return 0; fi
  [ -x "${LOOM_BIN:-}" ] || { log "skip $label (no loom-serve)"; return 1; }
  local logfile="$OUT/serve-$label.log"
  log "=== starting loom-serve $label (preset=$preset port=$port) ==="
  t_boot=$(date +%s)
  "$LOOM_BIN" --model="$CIRU_SNAP/model.json" --preset="$preset" \
    '--device=amdgpu://?completion_spin_ns=4294967295' \
    --pool_backing=elastic --memory_bytes=110000000000 \
    --listen="127.0.0.1:$port" --heartbeat_ms=1000 > "$logfile" 2>&1 &
  LPID=$!
  ENGINE_ALIVE() { kill -0 $LPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $LPID 2>/dev/null || true
    for _ in $(seq 1 40); do kill -0 $LPID 2>/dev/null || break; sleep 1; done
    kill -9 $LPID 2>/dev/null || true; wait $LPID 2>/dev/null || true
    sleep 3; true
  }
  if ! wait_ready $port 600; then
    log "$label SERVE FAILED after $(( $(date +%s) - t_boot ))s"
    tail -20 "$logfile" | tee -a "$RES"; ENGINE_DOWN; return 1
  fi
  log "$label READY in $(( $(date +%s) - t_boot ))s (model=$MID)"
  run_h2h_suite $port "$label" "" loom
  ENGINE_DOWN
}

run_direct_loom_preset lemonade-ciru-dflash vision-dflash-1m-c8 18111
run_direct_loom_preset lemonade-ciru-mtp    vision-mtp-1m-c8    18112
run_direct_loom_preset lemonade-ciru-ar     vision-ar           18113

# ── PHASE 2: Same-Box Atlas main (OOTB SPEED=1 + Tier-0 Tuned Levers) ────────
t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED"; exit 1; }
DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED"; exit 1; }
log "Atlas weights ready in $(( $(date +%s) - t0 ))s"

CK1207="$WORK/Qwen4-35B-A3B-mtp1207"
python3 - "$CK" "$CK1207" <<'PYMTP' | tee -a "$RES"
import hashlib, json, os, struct, sys, urllib.request
base_dir, out_dir = sys.argv[1:3]
os.makedirs(out_dir, exist_ok=True)
rev = "e45bb9529f2e"
def get_bytes(url, r0=None, r1=None):
    hdrs = {"User-Agent": "atlas-devlab"}
    if r0 is not None: hdrs["Range"] = f"bytes={r0}-{r1}"
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()
q_idx = json.loads(get_bytes(f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{rev}/model.safetensors.index.json"))["weight_map"]
q_mtp = {k: v for k, v in q_idx.items() if "mtp" in k.lower()}
meta, order, shard_hdrs = {}, [], {}
off = 0
for sh in sorted(set(q_mtp.values())):
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{rev}/{sh}"
    n = struct.unpack("<Q", get_bytes(url, 0, 7))[0]
    hdr = json.loads(get_bytes(url, 8, 8 + n - 1))
    shard_hdrs[sh] = (url, 8 + n, hdr)
for k in sorted(q_mtp):
    sh = q_mtp[k]
    url, base_off, hdr = shard_hdrs[sh]
    a, b = hdr[k]["data_offsets"]; sz = b - a
    meta[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + sz]}
    order.append((k, url, base_off + a, base_off + b - 1, sz))
    off += sz
hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
out_sf = os.path.join(out_dir, "mtp_1207.safetensors")
h_check = None
with open(out_sf, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for k, url, r0, r1, sz in order:
        rem, pos = sz, r0
        h = hashlib.sha256() if k == "mtp.fc_hidden.weight" else None
        while rem > 0:
            chunk = min(rem, 32 * 1024 * 1024)
            data = get_bytes(url, pos, pos + chunk - 1)
            assert len(data) == chunk
            f.write(data)
            if h: h.update(data)
            pos += chunk; rem -= chunk
        if h: h_check = h.hexdigest()[:12]
for entry in os.listdir(base_dir):
    if entry == "model.safetensors.index.json": continue
    dst = os.path.join(out_dir, entry)
    if not os.path.lexists(dst): os.symlink(os.path.join(base_dir, entry), dst)
b_idx = json.load(open(os.path.join(base_dir, "model.safetensors.index.json")))
for k in q_mtp: b_idx["weight_map"][k] = "mtp_1207.safetensors"
json.dump(b_idx, open(os.path.join(out_dir, "model.safetensors.index.json"), "w"), indent=2)
print(f"mtp_1207 ready: {len(q_mtp)} tensors, {off/1e6:.1f} MB, fc_hidden sha256={h_check}", flush=True)
PYMTP

start_atlas_arm() { # label port model_path env... -- extra_spark_args...
  local label=$1 port=$2 mpath=$3; shift 3
  local env_vars=() spark_args=() in_args=0
  for a in "$@"; do
    if [ "$a" = "--" ]; then in_args=1; continue; fi
    if [ "$in_args" = 0 ]; then env_vars+=("$a"); else spark_args+=("$a"); fi
  done
  local logfile="$OUT/serve-$label.log"
  log "=== starting $label (port=$port) ==="
  t_boot=$(date +%s)
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$port HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 SPEED=1 \
      ${env_vars[@]+"${env_vars[@]}"} \
      ./serve-amd.sh "$mpath" --request-timeout 0 ${spark_args[@]+"${spark_args[@]}"} ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true
    sleep 3; true
  }
  if ! wait_ready $port 600; then
    log "$label SERVE FAILED after $(( $(date +%s) - t_boot ))s"
    tail -25 "$logfile" | tee -a "$RES"
    ENGINE_DOWN
    return 1
  fi
  log "$label READY in $(( $(date +%s) - t_boot ))s (model=$MID)"
  sed 's/\x1b\[[0-9;]*m//g' "$logfile" \
    | grep -iE "Selected kernel target|DFlash γ=|LM head|FP8_QSA|NVFP4_GDN|DECODE_FUSE|PLE resident|PLE at MODEL|KV cache:|copy_drafts" \
    | grep -vE "PLACEHOLDER|Vision encoder|raising --ssm" \
    | head -12 | cut -c1-200 | sed "s/^/  [$label] /" | tee -a "$RES" || true
  return 0
}

# 2a. Baseline main SPEED=1 DFlash2 (exact OOTB baseline on same box)
if start_atlas_arm atlas-main-dflash2 18121 "$CK" DFLASH=1 DRAFT_MODEL="$DF" ATLAS_MTP_ACCEPT_DEBUG=1; then
  run_h2h_suite 18121 atlas-main-dflash2 "" atlas
  summarize_atlas_log atlas-main-dflash2 "$OUT/serve-atlas-main-dflash2.log"
  ENGINE_DOWN
fi

# Tier-0 already-in-tree levers (zero engine code changes, pure main binary):
T0_ENV=(
  GPU_UTIL=0.92
  ATLAS_PLE_RESIDENT=1
  ATLAS_QWEN4EXP_FP8_QSA=1
  LM_HEAD=nvfp4
  MAX_PREFILL_TOKENS=8192
)

# 2b. Atlas main + Tier-0 Plain AR (isolates residual kernel-only base decode + prefill gap)
if start_atlas_arm atlas-t0-ar 18122 "$CK" "${T0_ENV[@]}" NUM_DRAFTS=0; then
  run_h2h_suite 18122 atlas-t0-ar "" atlas
  summarize_atlas_log atlas-t0-ar "$OUT/serve-atlas-t0-ar.log"
  ENGINE_DOWN
fi

# 2c. Atlas main + Tier-0 1207 MTP-3 K=4
if start_atlas_arm atlas-t0-1207-k4 18123 "$CK1207" "${T0_ENV[@]}" \
    ATLAS_QWEN4EXP_MTP_DEPTH=3 NUM_DRAFTS=3 ATLAS_MTP_GATE_FORCE=1 ATLAS_MTP_ACCEPT_DEBUG=1 \
    -- --mtp-vocab 100000; then
  run_h2h_suite 18123 atlas-t0-1207-k4 "" atlas
  summarize_atlas_log atlas-t0-1207-k4 "$OUT/serve-atlas-t0-1207-k4.log"
  ENGINE_DOWN
fi

# 2d. Atlas main + Tier-0 DFlash2
if start_atlas_arm atlas-t0-dflash2 18124 "$CK" "${T0_ENV[@]}" \
    DFLASH=1 DRAFT_MODEL="$DF" \
    ATLAS_MTP_GATE_FORCE=1 \
    ATLAS_DFLASH_COPY_DRAFTS=1 \
    ATLAS_DFLASH_SPEC_THINK=1 \
    ATLAS_DFLASH_BATCH_DEPTH=1:7,2:3,4:2,8:0 \
    ATLAS_MTP_ACCEPT_DEBUG=1; then
  run_h2h_suite 18124 atlas-t0-dflash2 "" atlas
  summarize_atlas_log atlas-t0-dflash2 "$OUT/serve-atlas-t0-dflash2.log"
  ENGINE_DOWN
fi

# ── PHASE 3: Quick post-H2H kernel profile (rocprofv3 if present) ────────────
ROCPROF=$(command -v rocprofv3 || ls /opt/rocm/bin/rocprofv3 2>/dev/null || true)
if [ -n "${ROCPROF:-}" ]; then
  log "=== Post-H2H rocprofv3 kernel breakdown (atlas-t0-dflash2: 1 cold 8K prefill + 1 code 256t decode) ==="
  PROF_DIR="$WORK/rocprof"
  mkdir -p "$PROF_DIR"
  ( exec env RUST_LOG=warn ATLAS_BIN="$PWD/target/release/spark" PORT=18130 HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 SPEED=1 "${T0_ENV[@]}" \
      DFLASH=1 DRAFT_MODEL="$DF" ATLAS_MTP_GATE_FORCE=1 ATLAS_DFLASH_COPY_DRAFTS=1 ATLAS_DFLASH_SPEC_THINK=1 \
      "$ROCPROF" --kernel-trace --stats --output-directory "$PROF_DIR" --output-file t0_df2 -- \
      ./serve-amd.sh "$CK" --request-timeout 0 ) > "$OUT/serve-prof.log" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  if wait_ready 18130 600; then
    python3 - 18130 <<'PYPROF' | tee -a "$RES"
import json, time, urllib.request
URL = "http://127.0.0.1:18130/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen("http://127.0.0.1:18130/v1/models", timeout=30).read())["data"][0]["id"]
def post(b):
    req = urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return time.time() - t0, d
# Warmup + 1 code decode + 1 cold 8K prefill
post({"model": MODEL, "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": "Say hi."}]})
w1, d1 = post({"model": MODEL, "temperature": 0, "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": "Write a complete Python implementation of Dijkstra's shortest path algorithm using heapq with type hints."}]})
print(f"  [prof-df2] code 256t: {d1['usage']['completion_tokens']/w1:.1f} tok/s ({w1:.2f}s)", flush=True)
W = open("/usr/share/common-licenses/GPL-3").read().split()
txt = " ".join((W * 3)[:6144])
w2, d2 = post({"model": MODEL, "temperature": 0, "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": "[prof] " + txt + "\n\nReply with one word."}]})
print(f"  [prof-df2] prefill {d2['usage']['prompt_tokens']}t: {d2['usage']['prompt_tokens']/w2:.0f} tok/s ({w2:.2f}s)", flush=True)
PYPROF
  fi
  kill -INT $SPID 2>/dev/null || true
  for _ in $(seq 1 40); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true
  cp "$PROF_DIR"/*stats*.csv "$OUT/" 2>/dev/null || true
  for csv in "$OUT"/*stats*.csv; do
    [ -f "$csv" ] || continue
    log "=== TOP 35 KERNELS ($csv) ==="
    head -n 36 "$csv" | tee -a "$RES"
  done
else
  log "rocprofv3 not found on runner — skipping post-H2H kernel stats"
fi

# ── Final Side-by-Side Comparison Table ──────────────────────────────────────
python3 - "$JSON_OUT" <<'PY' | tee -a "$RES"
import json, sys
rows = json.load(open(sys.argv[1]))
cols = [
    ("think_on_512", "Think512"),
    ("c1_prose", "C1 Prose"),
    ("c1_code", "C1 Code"),
    ("c1_json", "C1 JSON"),
    ("ciru_5prompt_pooled", "Ciru5Pool"),
    ("c1_agg", "C1 Agg"),
    ("c2_agg", "C2 Agg"),
    ("c4_agg", "C4 Agg"),
    ("c8_agg", "C8 Agg"),
    ("prefill_2048", "PF 2K"),
    ("prefill_8192", "PF 8K"),
    ("prefill_16384", "PF 16K"),
    ("prefill_32768", "PF 32K"),
]
print("\n=== FRESH SAME-BOX H2H SUMMARY (tok/s) ===", flush=True)
hdr = f"{'Arm':<24} " + " ".join(f"{name:>9}" for _, name in cols)
print(hdr); print("-" * len(hdr))
for r in rows:
    m = r["metrics"]
    vals = " ".join(f"{m.get(k, '-'):>9}" for k, _ in cols)
    print(f"{r['label']:<24} {vals}")
PY

log "SAME-BOX MAIN H2H DONE"
