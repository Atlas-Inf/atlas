#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix: one speculation arm of Qwen3.8-27B (nvidia NVFP4) through serve-amd.sh at this ref, 64K context,
# thinking off (the Windows serve-amd.ps1 default), then
#   greedy  8 fixed prompts at temp 0, texts kept (greedy.json) so arms can be compared character by character
#   bfcl    bfcl-subset (golden n=995 draw, temp 0); run JSON + responses.jsonl kept for a per-sample diff
#   speed   decode_h2h.py + prefill_h2h.py
#
#   scripts/devlab/q38_spec_ab.sh arm=plain|mtp|mtp-exact|mtp-nocache|dflash2 [ctx=65536] [legs=greedy,bfcl,speed]
#
# Arms (everything else identical):
#   plain        NUM_DRAFTS=0, no speculation
#   mtp          serve-amd.sh default: --speculative --num-drafts 3 (what AMD's Windows run used)
#   mtp-exact    mtp + --exact-verify + ATLAS_EXACT_VERIFY=1 (verify rows take serial decode's arithmetic)
#   mtp-nocache  mtp without prefix caching and with SSM snapshot slots 0
#   dflash2      DFLASH=1 (incoai/Qwen3.8-27B-DFlash2)
#   win-plain / win-mtp / win-mtp-exact   the Windows first_run.ps1 recipe (FP8 GDN, BF16 head, mtp-vocab 100000,
#                tool grammar off, 64 SSM slots) without MTP / with MTP / with MTP + exact verify
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
ARM=mtp; CTX=65536; LEGS=greedy,bfcl,speed; EXTRA=()
# env=K=V,K=V: extra serve env for a lever screen (e.g. env=DFLASH_GAMMA=4,ATLAS_DFLASH_COPY_DRAFTS=1).
for a in "$@"; do case $a in arm=*) ARM=${a#arm=} ;; ctx=*) CTX=${a#ctx=} ;; legs=*) LEGS=${a#legs=} ;;
  env=*) IFS=',' read -ra EXTRA <<< "${a#env=}" ;; esac; done
PORT=18094; M=nvidia/Qwen3.8-27B-NVFP4
log "ref $(git rev-parse --short=9 HEAD) host $(hostname) arm=$ARM ctx=$CTX legs=$LEGS env=${EXTRA[*]:-}"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release (run with job=bench)"; exit 1; }
log "binary $(sha256sum target/release/spark | cut -c1-12)"
MD=$(hf_get $M "") || { log "checkpoint download failed: $(tail -3 "$OUT/download.log")"; exit 1; }
log "checkpoint $M@$(basename "$MD")"

ENV=(MAX_SEQ_LEN="$CTX" "${EXTRA[@]}"); XA=(--enable-prefix-caching)
case $ARM in
  plain) ENV+=(NUM_DRAFTS=0) ;;
  mtp) ;;
  mtp-exact) ENV+=(ATLAS_EXACT_VERIFY=1); XA+=(--exact-verify) ;;
  mtp-nocache) ENV+=(SSM_SLOTS=0); XA=() ;;
  dflash2) DD=$(hf_get incoai/Qwen3.8-27B-DFlash2 "") || { log "drafter download failed"; exit 1; }; ENV+=(DFLASH=1 DRAFT_MODEL="$DD") ;;
  win-*) ;;
  *) log "unknown arm $ARM"; exit 1 ;;
esac
case $ARM in
  win-*)
    # scripts/strix-windows/first_run.ps1's serve, verbatim (the fp8d recipe AMD's Windows run used) except context and
    # util: FP8 GDN weights + decode, BF16 lm_head, MTP vocab 100000, tool grammar off, 64 SSM slots.
    WENV=(ATLAS_W4A16_DP4A=1 ATLAS_W4A16_VARIANT=v1 ATLAS_FORCE_GLOBAL_GDN=1 ATLAS_GDN_FP8_WEIGHTS=1 ATLAS_GDN_FP8_DECODE=1
          ATLAS_SSM_TAIL_PROTECT=1 ATLAS_SSM_TAIL_LEASE_TTL=128 ATLAS_SSM_TAIL_MIDCHUNK=0 ATLAS_MTP_GATE_REPROBE=64
          ATLAS_MTP_ACCEPT_DEBUG=1 ATLAS_KV_EXTERNAL_RESERVE_GB=0 "${EXTRA[@]}")
    WSPEC=(--speculative --num-drafts 3 --mtp-quantization bf16 --mtp-vocab 100000)
    case $ARM in win-plain) WSPEC=() ;; win-mtp) ;; win-mtp-exact) WENV+=(ATLAS_EXACT_VERIFY=1); WSPEC+=(--exact-verify) ;;
      *) log "unknown arm $ARM"; exit 1 ;; esac
    ( exec env RUST_LOG=info "${WENV[@]}" LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib" target/release/spark serve "$MD" --no-fast-load \
        --model-name m --host 127.0.0.1 --port $PORT --max-seq-len "$CTX" --max-prefill-tokens 2048 \
        --gpu-memory-utilization 0.88 --kv-cache-dtype bf16 --lm-head-dtype bf16 --max-batch-size 1 --vision-max-pixels 262144 \
        "${WSPEC[@]}" --disable-tool-grammar true --ssm-cache-slots 64 --ssm-checkpoint-interval 16 --request-timeout 0 \
        --disable-thinking --no-tui ) > "$OUT/serve.log" 2>&1 & ;;
  *)
    ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 MODEL_NAME=m "${ENV[@]}" \
        ./serve-amd.sh "$MD" --disable-thinking --request-timeout 0 "${XA[@]}" ) > "$OUT/serve.log" 2>&1 & ;;
esac
APID=$!
ENGINE_ALIVE() { kill -0 "$APID" 2>/dev/null; }
ENGINE_DOWN() { kill -INT "$APID" 2>/dev/null; for _ in $(seq 1 90); do kill -0 "$APID" 2>/dev/null || break; sleep 2; done; kill -9 "$APID" 2>/dev/null; true; }
trap ENGINE_DOWN EXIT
if ! wait_ready $PORT 720; then
  log "SERVE FAILED"; grep -aiE "error|panic|fail|unsupported|not found|missing" "$OUT/serve.log" | tail -15 | cut -c1-300 | tee -a "$RES"; exit 1
fi
log "serving: $(grep -m1 -aoE 'spark serve .*' "$OUT/serve.log" | cut -c1-400)"
grep -aE "speculative|exact|dflash|MTP|prefix" "$OUT/serve.log" | grep -aiE "enabled|mode|verify" | head -6 | cut -c1-220 | tee -a "$RES"

if [[ ",$LEGS," == *,greedy,* ]]; then
  python3 - $PORT "$OUT/greedy.json" <<'PY' 2>&1 | tee -a "$RES"
import json, sys, urllib.request, hashlib
port, out = sys.argv[1], sys.argv[2]
U = f"http://127.0.0.1:{port}/v1/chat/completions"
P = ["Explain how a bloom filter works and when false positives happen.",
     "Write a Python function that merges overlapping intervals, with tests.",
     "List the planets of the solar system with one fact each, as JSON.",
     "Count from 1 to 60, separated by commas.",
     "Summarize the causes of the French Revolution in five bullet points.",
     "What is 17 * 23? Show your working.",
     "Write a haiku sequence (four haiku) about a lighthouse in winter.",
     "Describe the TCP three-way handshake and what SYN cookies protect against."]
r = []
for p in P:
    b = {"model": "m", "temperature": 0, "max_tokens": 384, "messages": [{"role": "user", "content": p}]}
    req = urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"})
    t = json.loads(urllib.request.urlopen(req, timeout=900).read())["choices"][0]["message"].get("content") or ""
    r.append(t)
json.dump(r, open(out, "w"))
print("GREEDY", " ".join(hashlib.sha1(t.encode()).hexdigest()[:8] for t in r))
PY
fi
if [[ ",$LEGS," == *,bfcl,* ]]; then
  LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib" target/release/spark benchmark run bfcl-subset --url http://127.0.0.1:$PORT --model m \
    --yes --format json --quiet --no-fail-on-verdict > "$OUT/bfcl.json" 2> "$OUT/bfcl.stderr" || log "bfcl rc!=0: $(tail -2 "$OUT/bfcl.stderr" | tr '\n' ' ')"
  python3 - "$OUT/bfcl.json" <<'PY' 2>&1 | tee -a "$RES"
import json, sys
d = json.load(open(sys.argv[1])); f = d["frame"]
print("BFCL", d.get("run_id"), [(s["label"], s["value"]) for s in f["summary"]])
for t in (f.get("table") or {}).get("rows", [])[:40]:
    print("BFCL row", [c.get("text") for c in t])
PY
  R=$(ls -dt "$HOME"/.atlas/runs/bfcl-subset/*/ 2>/dev/null | head -1); [ -n "$R" ] && cp -r "$R" "$OUT/bfcl-run" 2>/dev/null
  find "$HOME/.atlas" -name responses.jsonl -newer "$OUT/serve.log" 2>/dev/null | head -1 | xargs -r -I{} cp {} "$OUT/responses.jsonl"
  log "responses.jsonl $( [ -s "$OUT/responses.jsonl" ] && wc -l < "$OUT/responses.jsonl" || echo missing)"
fi
if [[ ",$LEGS," == *,speed,* ]]; then
  python3 "$HERE/decode_h2h.py" $PORT "atlas-$ARM" 2>&1 | grep -aE "^\s+\[|Error|error" | tee -a "$RES"
  python3 "$HERE/prefill_h2h.py" $PORT "atlas-$ARM" 2>&1 | tail -3 | tee -a "$RES"
  # AMD 2026-12 table shape (C1 prose/code decode; cold 2K/8K/16K prefill), the same harness as winbox.
  python3 "$HERE/q38_speed.py" $PORT "atlas-$ARM" m 2>&1 | grep -aE "^TABLE" | tee -a "$RES"
fi
if [[ " ${EXTRA[*]:-} " == *ATLAS_DFLASH_WIDTH_LOG=1* ]]; then
  # Step cost per verify width: the interval from each lone "DFLASH VERIFY owners=1 rows=R" to the next one inside a
  # request (gaps over 1.5 s are request boundaries), median per R. Feeds ATLAS_DFLASH_STEP_MS.
  python3 - "$OUT/serve.log" <<'PY' 2>&1 | tee -a "$RES"
import re, sys, statistics, datetime
rx = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z.*DFLASH VERIFY owners=1 rows=(\d+)")
ev = []
for line in open(sys.argv[1], errors="replace"):
    m = rx.search(re.sub(r"\x1b\[[0-9;]*m", "", line))
    if m:
        ev.append((datetime.datetime.fromisoformat(m.group(1)).timestamp(), int(m.group(2))))
by = {}
for (t0, r), (t1, _) in zip(ev, ev[1:]):
    if 0 < t1 - t0 < 1.5:
        by.setdefault(r, []).append((t1 - t0) * 1000)
for r in sorted(by):
    print(f"STEPMS rows={r} median={statistics.median(by[r]):.1f} n={len(by[r])}")
PY
fi
grep -aE "accept|mean_na|tok_step" "$OUT/serve.log" | tail -3 | cut -c1-220 | sed 's/^/serve.log: /' | tee -a "$RES"
grep -aiE "panic|illegal|fault" "$OUT/serve.log" | head -5 | cut -c1-200 | sed 's/^/serve.log: /' | tee -a "$RES"
log "DONE arm=$ARM"
