#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Same-box DevLab Strix Halo (gfx1151) head-to-head:
#   Atlas (main, MTP K=2 & DFlash2 γ=8, RadixArk NVFP4)
#   vs.
#   llama.cpp (master, ROCm HIP gfx1151, unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL)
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
PORT=18096
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname) HF_HOME=${HF_HOME:-unset}"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build"; exit 1; }
log "atlas binary $(sha256sum target/release/spark | cut -c1-16)"

run_h2h_suite() { # label
  python3 - "$PORT" "$1" <<'PY' | tee -a "$RES"
import json, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port, label = sys.argv[1:3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]

def post(body, stream=False):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    if not stream:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        return time.time() - t0, d
    ptok = None; ttft = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            l = raw.decode(errors="replace").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]":
                continue
            if ttft is None:
                ttft = time.time() - t0
            o = json.loads(l[5:])
            ptok = (o.get("usage") or {}).get("prompt_tokens") or ptok
    return time.time() - t0, ptok

seq = [0]
def fresh(s):
    seq[0] += 1
    return f"(req {seq[0]}) {s}"

# 1. Thinking-on 512-tok reasoning prompt (default thinking ON)
think_prompt = "Solve step by step: find all integers n such that n^2 + 3n + 2 is divisible by n + 4, then verify your answer in Python."
t_reps = []
for _ in range(2):
    w, d = post({"model": MODEL, "temperature": 0, "max_tokens": 512,
                 "messages": [{"role": "user", "content": fresh(think_prompt)}]})
    ct = d["usage"]["completion_tokens"]
    t_reps.append(ct / max(1e-6, w))
print(f"  [{label}] think-on-512: {statistics.median(t_reps):.1f} tok/s  reps={[round(x,1) for x in t_reps]}", flush=True)

# 2. Thinking-off short-prompt TTFT + C1 prose/code/json + C1/C2/C4/C8 aggregate
def ask_off(content, n):
    w, d = post({"model": MODEL, "temperature": 0, "max_tokens": n,
                 "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "user", "content": content}]})
    return w, d["usage"]["completion_tokens"]

ttft = statistics.median(ask_off(fresh("Say yes."), 1)[0] for _ in range(3))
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
    print(f"  [{label}] C1 decode {k}: {statistics.median(v):.1f} tok/s  reps={[round(x,1) for x in v]}", flush=True)

for c in (1, 2, 4, 8):
    v = []
    for _ in range(2):
        prompts = [fresh(list(P.values())[i % 3]) for i in range(c)]
        t0 = time.time()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda q: ask_off(q, 384), prompts))
        v.append(sum(n for _, n in res) / (time.time() - t0))
    print(f"  [{label}] C{c} aggregate {statistics.median(v):.1f} tok/s  reps={[round(x,1) for x in v]}", flush=True)

# 3. Cold prefill (7.4K & 29.4K tokens, unique GPL-3 text per rep)
W = open("/usr/share/common-licenses/GPL-3").read().split()
def gpl_text(ntok, seed):
    n = int(ntok * 0.75); s = (seed * 104729) % len(W); out = []
    while len(out) < n:
        out += W[s:s + n - len(out)]; s = 0
    return f"[{label}-{seed}] " + " ".join(out)

for ntok, reps in ((2048, 3), (8192, 3), (16384, 2), (32768, 2)):
    v = []
    for r in range(reps):
        w, ptok = post({"model": MODEL, "temperature": 0, "max_tokens": 1,
                        "stream": True, "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": gpl_text(ntok, 1000 * ntok + r) + "\n\nReply with one word."}]},
                       stream=True)
        v.append((w, ptok or ntok))
    med = statistics.median(x[0] for x in v)
    p = v[0][1]
    print(f"  [{label}] prefill {p} tok: median {med:.2f} s -> {p / med:.0f} tok/s  all={[round(x[0], 2) for x in v]}", flush=True)
PY
}

# ── 1. Atlas MTP + Atlas DFlash2 (exact main defaults, strict audit) ──
t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED"; exit 1; }
DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED"; exit 1; }
log "Atlas weights ready in $(( $(date +%s) - t0 ))s"


CK1207="$OUT/Qwen4-35B-A3B-mtp1207"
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
meta, order = {}, []
off = 0
shard_hdrs = {}
for sh in sorted(set(q_mtp.values())):
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{rev}/{sh}"
    n = struct.unpack("<Q", get_bytes(url, 0, 7))[0]
    hdr = json.loads(get_bytes(url, 8, 8 + n - 1))
    shard_hdrs[sh] = (url, 8 + n, hdr)
for k in sorted(q_mtp):
    sh = q_mtp[k]
    url, base_off, hdr = shard_hdrs[sh]
    info = hdr[k]
    a, b = info["data_offsets"]
    sz = b - a
    meta[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, off + sz]}
    order.append((k, url, base_off + a, base_off + b - 1, sz))
    off += sz
hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
pad = (8 - (len(hdr_bytes) % 8)) % 8
hdr_bytes += b" " * pad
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
            assert len(data) == chunk, f"short read {k}: {len(data)} != {chunk}"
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

for arm in atlas-ootb-1207-k4 atlas-speed-1207-k4 atlas-speed-1207-k3; do
  EXTRA=(); EXTRA_ARGS=()
  case "$arm" in
    atlas-ootb-1207-k4)
      EXTRA=(ATLAS_QWEN4EXP_FP8_MHC=1 ATLAS_QWEN4EXP_BATCH_FAST=1 ATLAS_MTP_SPEC_THINK=1 ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4=1 ATLAS_QWEN4EXP_MTP_DEPTH=3 NUM_DRAFTS=3 ATLAS_MTP_ACCEPT_DEBUG=1)
      EXTRA_ARGS=(--mtp-vocab 100000) ;;
    atlas-speed-1207-k4)
      EXTRA=(ATLAS_QWEN4EXP_FP8_MHC=1 ATLAS_QWEN4EXP_BATCH_FAST=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1 ATLAS_MTP_SPEC_THINK=1 ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4=1 ATLAS_QWEN4EXP_MTP_DEPTH=3 NUM_DRAFTS=3 ATLAS_MTP_ACCEPT_DEBUG=1)
      EXTRA_ARGS=(--mtp-vocab 100000) ;;
    atlas-speed-1207-k3)
      EXTRA=(ATLAS_QWEN4EXP_FP8_MHC=1 ATLAS_QWEN4EXP_BATCH_FAST=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1 ATLAS_MTP_SPEC_THINK=1 ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4=1 ATLAS_QWEN4EXP_MTP_DEPTH=2 NUM_DRAFTS=2 ATLAS_MTP_ACCEPT_DEBUG=1)
      EXTRA_ARGS=(--mtp-vocab 100000) ;;
  esac
  logfile="$OUT/serve-$arm.log"
  log "=== starting $arm ==="
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1       MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960       ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 ${EXTRA[@]+"${EXTRA[@]}"}       ./serve-amd.sh "$CK1207" --request-timeout 0 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; sleep 4
  }
  if wait_ready $PORT 360; then
    log "$arm READY (model=$MID)"
    run_h2h_suite "$arm"
    grep "mtp_accept_debug: Done:" "$logfile" | head -12 | sed "s/^/  [$arm-acc] /" | tee -a "$RES" || true
  else
    log "$arm SERVE FAILED"
    tail -20 "$logfile" | tee -a "$RES"
  fi
  ENGINE_DOWN
done

# ── 2. llama.cpp master (ROCm HIP gfx1151, unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL) ──
log "=== building llama.cpp master (GGML_HIP=ON gfx1151) ==="
LLAMA_REF=master llama_build || { log "llama_build failed"; exit 1; }
t1=$(date +%s)
GGDIR=$(hf_get unsloth/Qwen4-35B-A3B-GGUF "UD-Q4_K_XL/*") || { log "GGUF DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
GGUF="$GGDIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
log "GGUF ready in $(( $(date +%s) - t1 ))s: $(ls -lh "$GGDIR/UD-Q4_K_XL/" | tr '\n' ' ')"
"$LB/llama-server" --help 2>&1 | grep -iE "spec|mtp|draft|ple" | head -12 | sed 's/^/  [llama-help] /' | tee -a "$RES" || true

# Stock Unsloth recipe: -ngl 999 -fa on --jinja -ot per_layer_token_embd=CPU, 8 parallel slots x 32K ctx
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
  run_h2h_suite llamacpp
else
  log "llamacpp SERVE FAILED"
  tail -30 "$logfile" | tee -a "$RES"
fi
ENGINE_DOWN

log "H2H DONE"
