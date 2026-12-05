#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Wave benchmark + stage profile + NLL sanity for Qwen4-35B-A3B on DevLab Strix Halo.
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
log "binary $(sha256sum target/release/spark | cut -c1-16)"

CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || exit 1
DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || exit 1
log "weights ready"

start_arm() { # label env...
  local label=$1; shift
  local logfile="$OUT/serve-$label.log"
  log "=== starting $label env=[$*] ==="
  ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
      MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
      ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 ${@+"$@"} \
      ./serve-amd.sh "$CK" --request-timeout 0 ) > "$logfile" 2>&1 &
  SPID=$!
  ENGINE_ALIVE() { kill -0 $SPID 2>/dev/null; }
  ENGINE_DOWN() {
    kill -INT $SPID 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
    kill -9 $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; sleep 4
  }
  if ! wait_ready $PORT 360; then
    log "$label SERVE FAILED"
    grep -aiE "error|panic|fail|unresolved" "$logfile" | tail -25 | cut -c1-260 | tee -a "$RES"
    ENGINE_DOWN; return 1
  fi
  log "$label READY (model=$MID)"
  grep -iE "LM head|PREFILL_HC|unresolved|PAGE-LOCKED" "$logfile" | head -8 | cut -c1-200 | sed "s/^/  [$label] /" | tee -a "$RES" || true
  return 0
}

probe_arm() { # label do_prefill do_needle
  python3 - "$PORT" "$1" "$2" "$3" <<'PY' | tee -a "$RES"
import json, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port, label, do_prefill, do_needle = sys.argv[1:5]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
C_URL = f"http://127.0.0.1:{port}/v1/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]

def post(url, body, stream=False):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    if not stream:
        with urllib.request.urlopen(req, timeout=240) as r:
            return time.time() - t0, json.load(r)
    ptok = None
    with urllib.request.urlopen(req, timeout=240) as r:
        for raw in r:
            l = raw.decode(errors="replace").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            o = json.loads(l[5:])
            ptok = (o.get("usage") or {}).get("prompt_tokens") or ptok
    return time.time() - t0, ptok

# Prompt NLL sanity (2 fixed passages)
nlls = []
for ptxt in [
    "In computer architecture, unified memory allows both the central processing unit and the graphics processor to share a single physical address space.",
    "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or merged[-1][1] < start:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged\n",
]:
    _, d = post(C_URL, {"model": MODEL, "prompt": ptxt, "max_tokens": 0, "echo": True, "logprobs": 1, "temperature": 0})
    lps = [x for x in (d["choices"][0].get("logprobs") or {}).get("token_logprobs", []) if x is not None]
    nlls.append(-sum(lps)/len(lps) if lps else 0.0)
print(f"  [{label}] prompt_NLL prose={nlls[0]:.5f} code={nlls[1]:.5f}", flush=True)

seq = [0]
def fresh(s): seq[0] += 1; return f"(req {seq[0]}) {s}"

# think-on-512
w, d = post(URL, {"model": MODEL, "temperature": 0, "max_tokens": 512,
                  "messages": [{"role": "user", "content": fresh("Solve step by step: find all integers n such that n^2 + 3n + 2 is divisible by n + 4, then verify your answer in Python.")}]})
ct = d["usage"]["completion_tokens"]
print(f"  [{label}] think-on-512: {ct / max(1e-6, w):.1f} tok/s (tok={ct} wall={w:.2f}s)", flush=True)

def ask_off(content, n):
    w, d = post(URL, {"model": MODEL, "temperature": 0, "max_tokens": n,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "messages": [{"role": "user", "content": content}]})
    return w, d["usage"]["completion_tokens"]

ttft = statistics.median(ask_off(fresh("Say yes."), 1)[0] for _ in range(3))
print(f"  [{label}] short-prompt ttft {ttft*1000:.0f} ms", flush=True)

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

if do_prefill == "1":
    W = open("/usr/share/common-licenses/GPL-3").read().split()
    def gpl_text(ntok, seed):
        n = int(ntok * 0.75); s = (seed * 104729) % len(W); out = []
        while len(out) < n: out += W[s:s + n - len(out)]; s = 0
        return f"[{label}-{seed}] " + " ".join(out)
    for ntok, reps in ((8192, 3), (32768, 2)):
        v = []
        for r in range(reps):
            w, ptok = post(URL, {"model": MODEL, "temperature": 0, "max_tokens": 1,
                                 "stream": True, "stream_options": {"include_usage": True},
                                 "chat_template_kwargs": {"enable_thinking": False},
                                 "messages": [{"role": "user", "content": gpl_text(ntok, 1000*ntok + r) + "\n\nReply with one word."}]}, stream=True)
            v.append((w, ptok or ntok))
        med = statistics.median(x[0] for x in v); p = v[0][1]
        print(f"  [{label}] prefill {p} tok: median {med:.2f} s -> {p/med:.0f} tok/s  all={[round(x[0],2) for x in v]}", flush=True)

if do_needle == "1":
    para = "Harbor records from the northern district note routine lighthouse inspections, lamp wick replacements, oil deliveries by supply schooner, barometer logs, and masonry repairs along the seawall during each seasonal survey. "
    blocks = [f"[Entry {i:04d}] {para}" for i in range(420)]
    needles = [(105, "ALPHA-7392-KESTREL"), (230, "BETA-4815-LANTERN"), (360, "GAMMA-9061-COMPASS")]
    for idx, code in needles: blocks[idx] += f" IMPORTANT ARCHIVE CODE: {code}. "
    prompt = "Read the archive below and return ONLY the three IMPORTANT ARCHIVE CODE strings (ALPHA, BETA, GAMMA) separated by commas.\n\n" + "\n".join(blocks)
    w, d = post(URL, {"model": MODEL, "temperature": 0, "max_tokens": 128,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "messages": [{"role": "user", "content": prompt}]})
    txt = (d["choices"][0]["message"].get("content") or "").strip()
    hits = sum(code in txt for _, code in needles)
    print(f"  [{label}] needle-21k: {hits}/3 hits  prompt_tokens={d['usage'].get('prompt_tokens')} wall={w:.2f}s", flush=True)
PY
}

# 1. Wave 8b MTP + FP8 head + FP8 QSA + MIN_TOKENS=32 (clean C1/C2/C4/C8 + 7.4K/29.4K prefill!)
if start_arm wave8b-fp8-mt32 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_HIP_MOE_GROUPED_MIN_TOKENS=32 ATLAS_QWEN4EXP_PREFILL_HC=1; then
  probe_arm wave8b-fp8-mt32 1 0
  ENGINE_DOWN
fi

# 2. Wave 8b MTP + NVFP4 GDN + FP8 QSA + FP8 head + MIN_TOKENS=32 (full C1/C2/C4/C8 + prefill + 21K needle!)
if start_arm wave8b-nvfp4-gdn LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_HIP_MOE_GROUPED_MIN_TOKENS=32 ATLAS_QWEN4EXP_PREFILL_HC=1; then
  probe_arm wave8b-nvfp4-gdn 1 1
  ENGINE_DOWN
fi

# 3. Wave 8b MTP + NVFP4 GDN + FP8 QSA + FP8 head + HC_DECODE_MAX_T=4 (tests hipBLASLt/WMMA mHC at T=8 C8!)
if start_arm wave8b-nvfp4-gdn-hc4 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_HIP_MOE_GROUPED_MIN_TOKENS=32 ATLAS_HC_DECODE_MAX_T=4 ATLAS_QWEN4EXP_PREFILL_HC=1; then
  probe_arm wave8b-nvfp4-gdn-hc4 0 0
  ENGINE_DOWN
fi

# 4. Wave 8b DFlash2 + NVFP4 GDN + FP8 QSA + FP8 head + MIN_TOKENS=32 + 21K needle
if start_arm wave8b-dflash2-nvfp4 DFLASH=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_HIP_MOE_GROUPED_MIN_TOKENS=32 ATLAS_QWEN4EXP_PREFILL_HC=1; then
  probe_arm wave8b-dflash2-nvfp4 0 1
  ENGINE_DOWN
fi

# 5. Stage profile of diverse C4 & C8 with NVFP4 GDN + HC_DECODE_MAX_T=4 (to verify exact ms per stage!)
if start_arm wave8b-prof LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_HIP_MOE_GROUPED_MIN_TOKENS=32 ATLAS_HC_DECODE_MAX_T=4 ATLAS_QWEN4EXP_PREFILL_HC=1 \
     ATLAS_QWEN4EXP_BATCH_PROF=1 ATLAS_QWEN4EXP_DECODE_GRAPH=0; then
  python3 - "$PORT" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=30).read())["data"][0]["id"]
def post(b):
    t0 = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    return time.time() - t0, d
W = open("/usr/share/common-licenses/GPL-3").read().split()
txt = " ".join((W * 3)[:6144]) + "\n\nReply with one word."
w, d = post({"model": MODEL, "temperature": 0, "max_tokens": 1,
             "chat_template_kwargs": {"enable_thinking": False},
             "messages": [{"role": "user", "content": txt}]})
pt = d["usage"]["prompt_tokens"]
print(f"WAVE6_PREFILL_PROF: pt={pt} wall={w:.2f}s rate={pt/w:.0f} tok/s", flush=True)
P = [
    "Write a calm, detailed essay about how lighthouses were staffed and maintained in the 1800s. Plain paragraphs only.",
    "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using unittest. Code only.",
    "Return a JSON array of 12 fictional library books. Each object has title, author, year, isbn, genres (array) and a one-sentence summary. JSON only.",
]
for c in (4, 8):
    t0 = time.time()
    with ThreadPoolExecutor(c) as ex:
        res = list(ex.map(lambda i: post({"model": MODEL, "temperature": 0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": f"(w6-c{c}-{i}) {P[i % 3]}"}]}), range(c)))
    toks = sum(d["usage"]["completion_tokens"] for _, d in res)
    print(f"WAVE6_CONC_PROF C{c}: toks={toks} wall={time.time()-t0:.2f}s agg={toks/(time.time()-t0):.1f} tok/s", flush=True)
PY
  ENGINE_DOWN
  python3 - "$OUT/serve-wave8b-prof.log" <<'PY' | tee -a "$RES"
import collections, datetime, re, statistics, sys
ansi = re.compile(r"\x1b\[[0-9;]*m")
lines = [ansi.sub("", l) for l in open(sys.argv[1], errors="replace")]
def dump_map(title, pat, mult, label_mult):
    by_s = collections.defaultdict(list)
    for l in lines:
        m = re.search(pat, l)
        if m: by_s[m.group(1)].append(int(m.group(2)))
    if not by_s: return
    print(f"\n=== {title} ===")
    tot = 0.0
    for k, vs in sorted(by_s.items(), key=lambda kv: -statistics.median(kv[1])):
        med = statistics.median(vs); s = med * mult / 1000.0; tot += s
        print(f"  {k:28s}: n={len(vs):3d} med={med:8.1f} us  {label_mult}={s:6.2f} ms")
    print(f"  TOTAL ({label_mult}) = {tot:.2f} ms")
dump_map("WAVE 6 hc-prefill T>=2000 (30 GDN layers)", r"hc-prefill L\d+ T=20\d\d \[([^\]]+)\]: (\d+)us", 30, "x30L")
dump_map("WAVE 6 MoE prefill sub-stages (40 layers)", r"MoE prefill \[([^\]]+)\] N=20\d\d: (\d+)µs", 40, "x40L")
dump_map("WAVE 6 gdn-fla T>=2000 sub-stages (30 GDN layers)", r"gdn-fla T=20\d\d \[([^\]]+)\]: (\d+)us", 30, "x30L")
dump_map("WAVE 6 hc-batch n=4 diverse (30 GDN layers)", r"hc-batch n=4 \[([^\]]+)\]: (\d+)us", 30, "x30L")
dump_map("WAVE 6 hc-batch n=8 diverse (30 GDN layers)", r"hc-batch n=8 \[([^\]]+)\]: (\d+)us", 30, "x30L")
ts_re = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z.*hc-prefill L(\d+) T=(\d+) \[([^\]]+)\]: (\d+)us")
events = [(datetime.datetime.fromisoformat(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5)))
          for l in lines for m in [ts_re.search(l)] if m and int(m.group(3)) >= 2000]
qsa_gaps = []
for i in range(len(events)-1):
    t1, l1, T1, s1, us1 = events[i]
    if s1 == "hc_post_ffn":
        for j in range(i+1, min(i+5, len(events))):
            t2, l2, T2, s2, us2 = events[j]
            if l2 == l1 + 1 and s2 == "hc_pre_attn" and T1 == T2:
                dt = (t2 - t1).total_seconds() * 1000.0 - us2 / 1000.0
                if dt > 5.0: qsa_gaps.append(dt)
                break
if qsa_gaps:
    print(f"\nQSA full layer wall times (n={len(qsa_gaps)}): med={statistics.median(qsa_gaps):.2f} ms vals={[round(x,1) for x in qsa_gaps[:14]]}")
PY
fi

log "WAVE6 BENCH DONE"
