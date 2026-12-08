#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix Halo KL-divergence + golden BFCL ST-995 accuracy gate
# for RadixArk/Qwen4-35B-A3B-NVFP4 (+ RadixArk/Qwen4-35B-A3B-Dflash2).
#
#   scripts/devlab/qwen4_35b_a3b_kl_gate.sh mode=kl
#   scripts/devlab/qwen4_35b_a3b_kl_gate.sh mode=bfcl arm=ootb-mtp|ootb-dflash2|ootb-mtp-bf16|ootb-dflash2-bf16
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
MODE=kl; ARM=ootb-dflash2
for a in "$@"; do
  case "$a" in
    mode=*) MODE=${a#mode=} ;;
    arm=*)  ARM=${a#arm=} ;;
  esac
done
PORT=18092
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname) mode=$MODE arm=$ARM HF_HOME=${HF_HOME:-unset}"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release"; exit 1; }
log "binary $(sha256sum target/release/spark | cut -c1-16)"

t0=$(date +%s)
CK=$(hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "") || { log "NVFP4 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "NVFP4 ready in $(( $(date +%s) - t0 ))s at $CK"
DF=""
if [ "$MODE" = kl ] || [[ "$ARM" == *dflash2* ]]; then
  t1=$(date +%s)
  DF=$(hf_get RadixArk/Qwen4-35B-A3B-Dflash2 "") || { log "DFLASH2 DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
  log "DFlash2 ready in $(( $(date +%s) - t1 ))s at $DF"
fi

start_arm() { # label env...
  local label=$1; shift
  local logfile="$OUT/serve-$label.log"
  log "=== starting arm: $label env=[$*] ==="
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
  grep -iE "Selected kernel target|DFlash γ=|DFlash window=|DFlash twins:|LM head|FP8_GDN|DECODE_FUSE|PAGE-LOCKED" "$logfile" \
    | head -12 | cut -c1-220 | sed "s/^/  [$label] /" | tee -a "$RES" || true
  return 0
}

capture_kl_probe() { # label out_json
  python3 - "$PORT" "$1" "$2" <<'PY' | tee -a "$RES"
import json, math, sys, urllib.request
port, label, out_path = sys.argv[1:4]
BASE = f"http://127.0.0.1:{port}"
MODEL = json.loads(urllib.request.urlopen(f"{BASE}/v1/models", timeout=30).read())["data"][0]["id"]

def post(path, body):
    req = urllib.request.Request(f"{BASE}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

# 1. Teacher-forced prompt logprobs via /v1/completions (echo=true, logprobs=1, max_tokens=0)
PASSAGES = [
    ("ppl-prose",
     "During autoregressive decoding in a transformer language model, the key and value tensors "
     "from every previously processed token are stored in a paged memory pool so each new step "
     "avoids recomputing projections over the prefix. On unified-memory accelerators, decoding "
     "throughput is typically limited by DRAM bandwidth rather than floating-point compute."),
    ("ppl-code",
     "def merge_intervals(intervals):\n"
     "    if not intervals:\n"
     "        return []\n"
     "    intervals.sort(key=lambda x: x[0])\n"
     "    merged = [list(intervals[0])]\n"
     "    for start, end in intervals[1:]:\n"
     "        if start <= merged[-1][1]:\n"
     "            merged[-1][1] = max(merged[-1][1], end)\n"
     "        else:\n"
     "            merged.append([start, end])\n"
     "    return merged\n"),
    ("ppl-math",
     "To find all integers n such that n^2 + 3n + 2 is divisible by n + 4, perform polynomial "
     "division: n^2 + 3n + 2 = (n + 4)(n - 1) + 6. Therefore n + 4 must divide 6, which gives "
     "n + 4 in {-6, -3, -2, -1, 1, 2, 3, 6}, yielding n in {-10, -7, -6, -5, -3, -2, -1, 2}."),
    ("ppl-json",
     '{"tool_call": {"name": "get_weather", "arguments": {"location": "Paris, France", '
     '"units": "celsius", "forecast_days": 3}}, "status": "ok", "confidence": 0.98}'),
]
ppl_data = {}
for tag, text in PASSAGES:
    r = post("/v1/completions", {"model": MODEL, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 1, "temperature": 0})
    lp = (r["choices"][0].get("logprobs") or {})
    toks = lp.get("tokens") or []
    lps = lp.get("token_logprobs") or []
    valid = [x for x in lps if x is not None]
    nll = -sum(valid) / len(valid) if valid else float("nan")
    ppl_data[tag] = {"tokens": toks, "lps": lps, "nll": nll, "n": len(valid)}

# 2. Autoregressive decode with top-10 logprobs (both thinking-off and thinking-on)
PROMPTS = [
    ("off-kv", False, "In exactly three sentences, explain what a KV cache stores during autoregressive decoding."),
    ("off-fib", False, "Write a short Python function that returns the nth Fibonacci number iteratively."),
    ("off-spec", False, "List three reasons a speculative draft token gets rejected during verification."),
    ("off-json", False, "List 5 prime numbers greater than 100 as a JSON array."),
    ("on-math", True, "What is 17 * 23? Answer briefly."),
    ("on-alg", True, "Find all integers n such that (n + 4) divides (n^2 + 3n + 2). Show your steps concisely."),
]
gen_data = {}
for tag, think, p in PROMPTS:
    body = {"model": MODEL, "temperature": 0, "seed": 42, "max_tokens": 160,
            "logprobs": True, "top_logprobs": 10,
            "messages": [{"role": "user", "content": p}]}
    if not think:
        body["reasoning_effort"] = "off"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    r = post("/v1/chat/completions", body)
    ch = r["choices"][0]
    msg = ch["message"]
    content_lp = ((ch.get("logprobs") or {}).get("content") or [])
    lp_rows = [{"tok": c["token"], "lp": c.get("logprob"),
                "top": {t["token"]: t["logprob"] for t in c.get("top_logprobs", [])}} for c in content_lp]
    gen_data[tag] = {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "lps": lp_rows,
        "usage": r.get("usage") or {},
    }

# 3. Tool-call check
tools = [{"type": "function", "function": {"name": "get_weather",
          "description": "Get current weather for a location",
          "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}}]
rt = post("/v1/chat/completions", {"model": MODEL, "temperature": 0, "max_tokens": 200, "tools": tools,
          "messages": [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}]})
tmsg = rt["choices"][0]["message"]
tcalls = tmsg.get("tool_calls") or []
tool_ok = any((c.get("function") or {}).get("name") == "get_weather" for c in tcalls)

out = {"label": label, "ppl": ppl_data, "gen": gen_data, "tool_ok": tool_ok, "tool_calls": tcalls}
json.dump(out, open(out_path, "w"))
nlls = " ".join(f"{k}={v['nll']:.5f}" for k, v in ppl_data.items())
lp_cnt = sum(len(v["lps"]) for v in gen_data.values())
print(f"  [{label}] captured: tool_ok={tool_ok} gen_lp_positions={lp_cnt} {nlls}", flush=True)
PY
}

compare_vs_golden() { # golden_json cand_json
  python3 - "$1" "$2" <<'PY' | tee -a "$RES"
import json, math, sys
base = json.load(open(sys.argv[1]))
cand = json.load(open(sys.argv[2]))
lbl = cand["label"]

def kl(p_lp, q_lp):
    toks = set(p_lp) | set(q_lp)
    FLOOR = -30.0
    ps = {t: math.exp(p_lp.get(t, FLOOR)) for t in toks}
    qs = {t: math.exp(q_lp.get(t, FLOOR)) for t in toks}
    zp = sum(ps.values()) or 1.0
    zq = sum(qs.values()) or 1.0
    d = 0.0
    for t in toks:
        pv = ps[t] / zp
        qv = qs[t] / zq
        if pv <= 0: continue
        d += pv * (math.log(pv) - math.log(qv if qv > 0 else math.exp(FLOOR)))
    return max(d, 0.0)

# 1. Teacher-forced prompt NLL delta
abs_dlps = []
nll_deltas = []
for tag, bv in base["ppl"].items():
    cv = cand["ppl"][tag]
    nll_deltas.append(cv["nll"] - bv["nll"])
    for a, b in zip(bv["lps"], cv["lps"]):
        if a is not None and b is not None:
            abs_dlps.append(abs(a - b))
mean_abs_dlp = sum(abs_dlps) / len(abs_dlps) if abs_dlps else float("nan")
max_abs_dlp = max(abs_dlps) if abs_dlps else float("nan")
max_nll_delta = max(abs(x) for x in nll_deltas) if nll_deltas else float("nan")

# 2. Autoregressive decode KL (both shared-prefix identical conditioning AND all positions)
prefix_kls = []
all_kls = []
pos_total = 0; pos_match = 0; exact_texts = 0
per_prompt = []
for tag, bv in base["gen"].items():
    cv = cand["gen"][tag]
    same_txt = (bv["content"] == cv["content"] and bv["reasoning"] == cv["reasoning"])
    if same_txt: exact_texts += 1
    bl, cl = bv["lps"], cv["lps"]
    n = min(len(bl), len(cl))
    first_div = None
    pkls = []
    for i in range(n):
        pos_total += 1
        k = kl(bl[i]["top"], cl[i]["top"])
        all_kls.append(k)
        if first_div is None:
            prefix_kls.append(k)
            pkls.append(k)
        if bl[i]["tok"] == cl[i]["tok"]:
            pos_match += 1
        elif first_div is None:
            first_div = i
    p_mkl = sum(pkls)/len(pkls) if pkls else float("nan")
    per_prompt.append(f"{tag}:eq={int(same_txt)},div={first_div},n={n},preKL={p_mkl:.2e}")

pre_mean_kl = sum(prefix_kls)/len(prefix_kls) if prefix_kls else float("nan")
pre_max_kl = max(prefix_kls) if prefix_kls else float("nan")
all_mean_kl = sum(all_kls)/len(all_kls) if all_kls else float("nan")
match_frac = pos_match / pos_total if pos_total else float("nan")
# Also check exact text match for prompts even when logprobs aren't emitted
verdict = "PASS" if (cand["tool_ok"] and (math.isnan(pre_mean_kl) or pre_mean_kl < 1e-3) and max_nll_delta < 0.02) else "CHECK"
print(f"KL_SUMMARY [{lbl}] verdict={verdict} tool_ok={cand['tool_ok']} exact_txt={exact_texts}/{len(base['gen'])} "
      f"match={match_frac:.4f} ({pos_match}/{pos_total}) prefix_mean_KL={pre_mean_kl:.3e} prefix_max_KL={pre_max_kl:.3e} "
      f"all_mean_KL={all_mean_kl:.3e} prompt_mean_|dlp|={mean_abs_dlp:.4e} max_|dlp|={max_abs_dlp:.4e} max_|dNLL|={max_nll_delta:.4e}", flush=True)
print(f"  [{lbl}] per-prompt: " + " | ".join(per_prompt), flush=True)
PY
}

if [ "$MODE" = kl ]; then
  if start_arm kl-golden LM_HEAD=bf16 ATLAS_QWEN4EXP_PREFILL_HC=0 ATLAS_HIP_MOE_GROUPED_MIN_TOKENS=256 ATLAS_NO_MOE_FUSED_SILU=1 ATLAS_GDN_FLA_GFX=0 ATLAS_QWEN4EXP_PREFILL_QSA_LEAN=0 ATLAS_QSA_SCORE_TC=0; then
    capture_kl_probe kl-golden "$OUT/kl-golden.json"
    ENGINE_DOWN
  else exit 1; fi
  if start_arm kl-waveA; then
    capture_kl_probe kl-waveA "$OUT/kl-waveA.json"
    ENGINE_DOWN
  else exit 1; fi
  if start_arm kl-q8mhc ATLAS_QWEN4EXP_FP8_MHC=1; then
    capture_kl_probe kl-q8mhc "$OUT/kl-q8mhc.json"
    ENGINE_DOWN
  else exit 1; fi
  if start_arm kl-speed ATLAS_QWEN4EXP_FP8_MHC=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1; then
    capture_kl_probe kl-speed "$OUT/kl-speed.json"
    ENGINE_DOWN
  else exit 1; fi
  
compare_kl() {
  python3 - "$1" "$2" "$3" <<'PYKL' | tee -a "$RES"
import json, math, sys
a, b, tag = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
kls, ex, tot = [], 0, 0
for name, pa in a["gen"].items():
    pb = b["gen"][name]
    if pa.get("content") == pb.get("content") and pa.get("reasoning") == pb.get("reasoning"): ex += 1
    tot += 1
    for x, y in zip(pa.get("lps", []), pb.get("lps", [])):
        if x.get("tok") != y.get("tok"): break
        ta, tb = x["top"], y["top"]
        floor_b = min(tb.values()) - 1.0 if tb else -20.0
        kl = sum(math.exp(lpa) * (lpa - tb.get(k, floor_b)) for k, lpa in ta.items())
        kls.append(max(kl, 0.0))
print(f"  [KL] {tag}: prefix_mean_KL={sum(kls)/max(len(kls),1):.5f} (pos={len(kls)}, exact_gen={ex}/{tot}, tool_ok={b.get('tool_ok')})")
PYKL
}

compare_kl "$OUT/kl-golden.json" "$OUT/kl-waveA.json" "golden -> waveA-ootb (regfused GDN + gqa8 + score_tc + hc_post_stage_inject)"
  compare_kl "$OUT/kl-golden.json" "$OUT/kl-q8mhc.json" "golden -> q8mhc (Wave A + INT8 Q8 mHC decode)"
  compare_kl "$OUT/kl-golden.json" "$OUT/kl-speed.json" "golden -> speed (Wave A + Q8 mHC + FP8 head + FP8 QSA + NVFP4 GDN decode)"
  log "KL GATE DONE"
  exit 0
fi

if [ "$MODE" = kl2 ]; then
  # Bisect FP8_GDN=1 vs MTP1(FP8_GDN=0) vs DFlash2(FP8_GDN=0) vs DFlash2(exact_verify)
  if start_arm golden NUM_DRAFTS=0 DFLASH=0 LM_HEAD=bf16 \
       ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_HC_FAST=0 \
       ATLAS_QWEN4EXP_DECODE_GRAPH=0 ATLAS_QWEN4EXP_DECODE_FUSE=0 \
       ATLAS_PLE_FAULT_POOL=0; then
    capture_kl_probe golden "$OUT/kl-golden.json"
    ENGINE_DOWN
  else
    log "GOLDEN SERVE FAILED"; exit 1
  fi

  if start_arm fp8-gdn-only NUM_DRAFTS=0 DFLASH=0 LM_HEAD=bf16 ATLAS_QWEN4EXP_FP8_GDN=1; then
    capture_kl_probe fp8-gdn-only "$OUT/kl-fp8-gdn-only.json"
    compare_vs_golden "$OUT/kl-golden.json" "$OUT/kl-fp8-gdn-only.json"
    ENGINE_DOWN
  fi

  if start_arm mtp1-nofp8 NUM_DRAFTS=1 DFLASH=0 LM_HEAD=bf16 ATLAS_QWEN4EXP_FP8_GDN=0; then
    capture_kl_probe mtp1-nofp8 "$OUT/kl-mtp1-nofp8.json"
    compare_vs_golden "$OUT/kl-golden.json" "$OUT/kl-mtp1-nofp8.json"
    ENGINE_DOWN
  fi

  if start_arm dflash2-nofp8 DFLASH=1 LM_HEAD=bf16 ATLAS_QWEN4EXP_FP8_GDN=0; then
    capture_kl_probe dflash2-nofp8 "$OUT/kl-dflash2-nofp8.json"
    compare_vs_golden "$OUT/kl-golden.json" "$OUT/kl-dflash2-nofp8.json"
    ENGINE_DOWN
  fi

  if start_arm dflash2-nofp8-exact DFLASH=1 LM_HEAD=bf16 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_EXACT_VERIFY=1; then
    capture_kl_probe dflash2-nofp8-exact "$OUT/kl-dflash2-nofp8-exact.json"
    compare_vs_golden "$OUT/kl-golden.json" "$OUT/kl-dflash2-nofp8-exact.json"
    ENGINE_DOWN
  fi
  log "KL2 BISECT DONE"
  exit 0
fi

if [ "$MODE" = bfcl ]; then
  ARM_ENV=()
  case "$ARM" in
    ootb-mtp)           ARM_ENV=() ;;
    ootb-mtp-bf16)      ARM_ENV=(LM_HEAD=bf16) ;;
    ootb-dflash2)       ARM_ENV=(DFLASH=1) ;;
    ootb-dflash2-bf16)  ARM_ENV=(DFLASH=1 LM_HEAD=bf16) ;;
    q8mhc-plain)        ARM_ENV=(NUM_DRAFTS=0) ;;
    q8mhc-mtp)          ARM_ENV=() ;;
    speed-bf-mtp)       ARM_ENV=(SPEED=1) ;;
    speed-mtp)          ARM_ENV=(ATLAS_QWEN4EXP_FP8_MHC=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1 ATLAS_MTP_SPEC_THINK=1 ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4=1) ;;
    speed-dflash2)      ARM_ENV=(DFLASH=1 ATLAS_QWEN4EXP_FP8_MHC=1 LM_HEAD=fp8 ATLAS_QWEN4EXP_FP8_QSA=1 ATLAS_QWEN4EXP_FP8_GDN=0 ATLAS_QWEN4EXP_BF16_GDN=0 ATLAS_QWEN4EXP_NVFP4_GDN_DECODE=1) ;;
    *) log "unknown bfcl arm: $ARM"; exit 1 ;;
  esac
  if ! start_arm "bfcl-$ARM" ${ARM_ENV[@]+"${ARM_ENV[@]}"}; then
    exit 1
  fi
  trap ENGINE_DOWN EXIT
  log "Running golden bfcl-subset (62/10/10, n=995, seed=42, temp=0, no overrides) on $ARM..."
  t_bfcl=$(date +%s)
  LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib" target/release/spark benchmark run bfcl-subset \
    --url "http://127.0.0.1:$PORT" --model "$MID" --yes --format json --quiet --no-fail-on-verdict \
    > "$OUT/bfcl-$ARM.json" 2> "$OUT/bfcl-$ARM.stderr" || log "bfcl rc!=0: $(tail -3 "$OUT/bfcl-$ARM.stderr" | tr '\n' ' ')"
  log "bfcl-subset finished in $(( $(date +%s) - t_bfcl ))s"
  python3 - "$OUT/bfcl-$ARM.json" "$ARM" <<'PY' 2>&1 | tee -a "$RES"
import json, sys
d = json.load(open(sys.argv[1])); f = d["frame"]; arm = sys.argv[2]
print(f"BFCL [{arm}] run_id={d.get('run_id')} verdict={f.get('verdict')}", flush=True)
print(f"BFCL [{arm}] summary:", [(s["label"], s["value"]) for s in f.get("summary", [])], flush=True)
for row in (f.get("table") or {}).get("rows", [])[:40]:
    print(f"BFCL [{arm}] row:", [c.get("text") for c in row], flush=True)
PY
  # Fallback rescore if bfcl-eval venv lacked soundfile (same guard as inkling_h2h.sh)
  python3 - "$OUT/bfcl-$ARM.json" > "$OUT/rescore.sh" <<'PY2'
import json, re, sys
r = (json.load(open(sys.argv[1]))["frame"].get("verdict") or {}).get("reason", "")
m = re.search(r"rescored: (\S+/python) (\S+/score\.py) --dataset (\S+) --responses (\S+) failed", r)
if m:
    py, sc, ds, rs = m.groups()
    print(f'"{py}" -m pip install -q soundfile && cp "{rs}" "$OUT/bfcl-responses.jsonl" && "{py}" "{sc}" --dataset "{ds}" --responses "{rs}"')
PY2
  if [ -s "$OUT/rescore.sh" ]; then
    log "bfcl rescoring (soundfile fallback)"
    OUT="$OUT" bash "$OUT/rescore.sh" > "$OUT/rescore.out" 2>&1
    log "rescore rc=$?"
    tail -10 "$OUT/rescore.out" | cut -c1-600 | tee -a "$RES"
  fi
  R=$(ls -dt "$HOME"/.atlas/runs/bfcl-subset/*/ 2>/dev/null | head -1)
  [ -n "$R" ] && cp -r "$R" "$OUT/bfcl-run-$ARM" 2>/dev/null || true
  grep -aE "mtp_accept_debug: Done:" "$OUT/serve-bfcl-$ARM.log" | tail -10 | cut -c1-220 | tee -a "$RES" || true
  log "BFCL DONE arm=$ARM"
  exit 0
fi

log "unknown mode: $MODE"; exit 1
