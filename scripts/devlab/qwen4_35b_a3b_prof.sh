#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Stage-profiling baseline for Qwen4-35B-A3B on AMD Strix Halo (gfx1151):
#   1. Prefill 2048-tok chunk breakdown (ATLAS_QWEN4EXP_PREFILL_PROF=1 + ATLAS_PREFILL_HOST_TIMING=1 + ATLAS_QWEN4EXP_ATTN_PROF=1)
#   2. Multi-seq C4 & C8 decode breakdown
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
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname)"
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || exit 1

logfile="$OUT/serve-prof.log"
( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
    MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
    ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 \
    ATLAS_QWEN4EXP_PREFILL_PROF=1 ATLAS_PREFILL_HOST_TIMING=1 ATLAS_QWEN4EXP_ATTN_PROF=1 \
    ATLAS_QWEN4EXP_DECODE_GRAPH=0 \
    ./serve-amd.sh "$CK" --request-timeout 0 ) > "$logfile" 2>&1 &
SPID=$!
ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
ENGINE_DOWN() { kill -INT $SPID 2>/dev/null || true; sleep 5; kill -9 $SPID 2>/dev/null || true; }
trap ENGINE_DOWN EXIT
wait_ready $PORT 360 || { tail -30 "$logfile" | tee -a "$RES"; exit 1; }
log "READY — running 1x 7.4K prefill + 1x C4 + 1x C8 for stage profiling"

python3 - "$PORT" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
port = sys.argv[1]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]
def post(b):
    req = urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return time.time() - t0, d
W = open("/usr/share/common-licenses/GPL-3").read().split()
txt = " ".join((W * 3)[:6144]) + "\n\nReply with one word."
w, d = post({"model": MODEL, "temperature": 0, "max_tokens": 1,
             "chat_template_kwargs": {"enable_thinking": False},
             "messages": [{"role": "user", "content": txt}]})
pt = d["usage"]["prompt_tokens"]
print(f"PREFILL_PROF: prompt_tokens={pt} wall={w:.2f}s rate={pt/w:.0f} tok/s", flush=True)
for c in (4, 8):
    t0 = time.time()
    with ThreadPoolExecutor(c) as ex:
        res = list(ex.map(lambda i: post({"model": MODEL, "temperature": 0, "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": f"(prof-c{c}-{i}) Write a short poem about mountains."}]}), range(c)))
    toks = sum(d["usage"]["completion_tokens"] for _, d in res)
    print(f"CONC_PROF C{c}: toks={toks} wall={time.time()-t0:.2f}s agg={toks/(time.time()-t0):.1f} tok/s", flush=True)
PY

sleep 2
python3 - "$logfile" <<'PY' | tee -a "$RES"
import collections, re, statistics, sys
ansi = re.compile(r"\x1b\[[0-9;]*m")
lines = [ansi.sub("", l) for l in open(sys.argv[1], errors="replace")]
print("\n=== PREFILL HOST TIMING LINES ===")
for l in lines:
    if "PREFILL HOST TIMING" in l or "prefill arm:" in l or "GDN prefill:" in l or "QSA prefill" in l or "MoE" in l and "prefill" in l:
        print(" ", l[:220])
by_stage = collections.defaultdict(list)
for l in lines:
    m = re.search(r"hc-prefill L\d+ T=(\d+) \[([^\]]+)\]: (\d+)us", l)
    if m and int(m.group(1)) >= 2000:
        by_stage[m.group(2)].append(int(m.group(3)))
print("\n=== hc-prefill T>=2000 stage medians (30 GDN layers) ===")
tot = 0.0
for k, vs in sorted(by_stage.items(), key=lambda kv: -statistics.median(kv[1])):
    med = statistics.median(vs)
    s30 = med * 30 / 1000.0
    tot += s30
    print(f"  {k:32s}: n={len(vs):3d}  med={med:8.1f} us  x30L={s30:6.1f} ms")
print(f"  TOTAL 30 GDN layers sum = {tot:.1f} ms")
attn_stage = collections.defaultdict(list)
for l in lines:
    m = re.search(r"(?:qsa-prefill|attn-prefill|hc-attn-prefill|attn_prof).*?\[([^\]]+)\].*?(\d+)us", l)
    if m:
        attn_stage[m.group(1)].append(int(m.group(2)))
if attn_stage:
    print("\n=== attn prefill stages ===")
    for k, vs in sorted(attn_stage.items()):
        print(f"  {k:32s}: n={len(vs):3d} med={statistics.median(vs):8.1f} us")
PY
log "PROF DONE"
