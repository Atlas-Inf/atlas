#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab 128 GB Strix Halo (gfx1151) end-to-end gate for
# mistralai/NemoChonk-Nano-95B-A7B-Preview through ./serve-amd.sh with no
# hidden serving overrides. Portable BF16+MXFP4 path; strict kernel audit.
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
# The Preview checkpoint is ~59 GiB, far over the ephemeral runner's small
# $HOME tmpfs. Use the durable tool-cache volume unless the job already set HF_HOME.
if [ -z "${HF_HOME:-}" ]; then
  export HF_HOME="${RUNNER_TOOL_CACHE:-$PWD/.runner-tool-cache}/hf-cache"
fi
mkdir -p "$HF_HOME/hub" 2>/dev/null || true
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
PORT=${NEMOCHONK_PORT:-18097}
SERVE_LOG="$OUT/serve-nemochonk.log"
RECEIPTS="$OUT/nemochonk-receipts.json"
SPID=""
cleanup() {
  if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then
    kill -INT "$SPID" 2>/dev/null || true
    for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
    kill -9 "$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
log "ref $(git rev-parse --short=9 HEAD) host=$(hostname) repo=$REPO"
SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
[ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "no strix-hip build in target/release"; exit 1; }
log "binary $(sha256sum target/release/spark | cut -c1-16) shim=$SHIM_DIR"

t0=$(date +%s)
CK=$(hf_get "$REPO" "") || { log "DOWNLOAD FAILED: $(tail -5 "$OUT/download.log")"; exit 1; }
log "checkpoint ready in $(( $(date +%s) - t0 ))s at $CK"
[ -f "$CK/params.json" ] && [ -f "$CK/tekken.json" ] || { log "checkpoint missing params.json/tekken.json"; exit 1; }

log "running strict --check-kernels audit"
AUDIT_LOG="$OUT/nemochonk-kernel-check.log"
if ! LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  target/release/spark serve "$CK" --model-name "$REPO" --check-kernels --no-tui \
  >"$AUDIT_LOG" 2>&1; then
  log "KERNEL AUDIT FAILED rc!=0"; tail -30 "$AUDIT_LOG" | cut -c1-300 | tee -a "$RES"; exit 1
fi
if ! grep -q '"unresolved":0' "$AUDIT_LOG" && ! grep -q 'unresolved=0' "$AUDIT_LOG"; then
  log "KERNEL AUDIT FAILED unresolved!=0"; tail -30 "$AUDIT_LOG" | cut -c1-300 | tee -a "$RES"; exit 1
fi
grep -aE 'kernel check|atlas_kernel_check' "$AUDIT_LOG" | tail -4 | cut -c1-300 | tee -a "$RES"
log "kernel audit passed unresolved=0"

log "starting ./serve-amd.sh with no hidden overrides"
t_boot=$(date +%s)
( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT=$PORT HOST=127.0.0.1 \
    MODEL_NAME="$REPO" MAX_BATCH=1 ./serve-amd.sh "$CK" --request-timeout 0 ) >"$SERVE_LOG" 2>&1 &
SPID=$!
ENGINE_ALIVE() { kill -0 "$SPID" 2>/dev/null; }
if ! wait_ready "$PORT" 1200; then
  log "SERVE FAILED after $(( $(date +%s) - t_boot ))s"
  grep -aiE 'error|panic|fail|unresolved|missing|refus' "$SERVE_LOG" | tail -30 | cut -c1-300 | tee -a "$RES"
  exit 1
fi
log "READY in $(( $(date +%s) - t_boot ))s model=$MID"
grep -aiE 'Selected kernel target|fast_nv4|accelerated|NemoChonk|Loaded tokenizer|unresolved|Server live' "$SERVE_LOG" \
  | head -20 | cut -c1-260 | tee -a "$RES" || true

python3 - "$PORT" "$RECEIPTS" <<'PY' | tee -a "$RES"
import json, sys, time, urllib.request
port, out_path = sys.argv[1:3]
base = f"http://127.0.0.1:{port}"
model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
url = base + "/v1/chat/completions"
receipts = {"model": model, "checks": {}}
def post(body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - started
def msg(r):
    return r["choices"][0]["message"]
def usage(r):
    u = r.get("usage") or {}
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "ttft_ms": u.get("time_to_first_token_ms"),
        "decode_tps": u.get("response_token/s"),
    }
def run_case(name, body):
    r, wall = post(body)
    m = msg(r)
    item = {"content": m.get("content"), "reasoning": m.get("reasoning_content"), "finish": r["choices"][0].get("finish_reason"), "wall_s": wall, "usage": usage(r)}
    if m.get("tool_calls") is not None: item["tool_calls"] = m.get("tool_calls")
    receipts["checks"][name] = item
    return item
def post_stream(body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    reasoning_parts, content_parts, finish = [], [], None
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            reasoning_parts.append(delta.get("reasoning_content") or "")
            content_parts.append(delta.get("content") or "")
            finish = choice.get("finish_reason") or finish
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "finish": finish,
        "wall_s": time.time() - started,
    }
think_body = {"model": model, "temperature": 0, "max_tokens": 180,
    "messages": [{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}]}
a = run_case("thinking_on_a", think_body)
b = run_case("thinking_on_b", think_body)
think_same = (a.get("content"), a.get("reasoning"), a.get("finish")) == (b.get("content"), b.get("reasoning"), b.get("finish"))
stream_body = dict(think_body)
stream_body["stream"] = True
streamed = post_stream(stream_body)
receipts["checks"]["streaming_thinking_on"] = streamed
off_body = {"model": model, "temperature": 0, "max_tokens": 16, "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": False},
    "messages": [{"role": "user", "content": "Compute exactly: 2+2. Return only the final number."}]}
off1 = run_case("thinking_off_a", off_body)
off2 = run_case("thinking_off_b", off_body)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}}]
tool_body = {"model": model, "temperature": 0, "max_tokens": 128, "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": False}, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    "messages": [{"role": "user", "content": "Check the weather in Paris in celsius."}]}
tool = run_case("tool_call", tool_body)
mt_body = {"model": model, "temperature": 0, "max_tokens": 24,
    "messages": [
        {"role": "user", "content": "My favorite color is red."},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": "What is my favorite color? Answer with only the color."}]}
multi = run_case("multi_turn", mt_body)
para = "The CPU handles serial control flow and operating-system work. The GPU handles wide parallel numeric throughput. " * 180
# Long retrieval prompts can still choose to think even when asked not to (a
# checkpoint/template behavior), so the prefill correctness leg uses the
# checkpoint-default thinking path rather than the thinking-off leg.
prefill_body = {"model": model, "temperature": 0, "max_tokens": 512,
    "messages": [{"role": "user", "content": para + "\nWhich two processor types were compared? Answer in three words or fewer."}]}
pre = run_case("prefill", prefill_body)
def args_of(tc):
    try: return json.loads((tc["tool_calls"] or [{}])[0].get("function", {}).get("arguments") or "{}")
    except Exception: return None
summary = {
    "thinking_on_deterministic": think_same,
    "reasoning_clean": not (a.get("reasoning") or "").startswith("[THINK]"),
    "streaming_thinking_on": bool((streamed.get("content") or "").strip()) and "[THINK]" not in (streamed.get("reasoning") or ""),
    "thinking_off_exact_4": (off1.get("content") or "").strip() == "4" and (off2.get("content") or "").strip() == "4",
    "tool_call_exact": ((tool.get("tool_calls") or [{}])[0].get("function", {}).get("name") == "get_weather" and args_of(tool) == {"city": "Paris", "unit": "celsius"}),
    "multi_turn_red": "red" in ((multi.get("content") or "").lower()),
    "prefill_cpu_gpu": "CPU" in (pre.get("content") or "") and "GPU" in (pre.get("content") or ""),
}
receipts["summary"] = summary
receipts["pass"] = all(summary.values())
with open(out_path, "w") as f: json.dump(receipts, f, indent=2)
print(json.dumps({"nemochonk_e2e": summary, "pass": receipts["pass"], "receipts": out_path}))
print("  thinking_on:", repr(((a.get("reasoning") or a.get("content") or "")[-160:])), "tps=", (a.get("usage") or {}).get("decode_tps"))
print("  streaming_thinking_on:", repr((streamed.get("reasoning") or "")[-120:]), "content=", repr(streamed.get("content")))
print("  thinking_off:", repr(off1.get("content")), "tool=", json.dumps((tool.get("tool_calls") or [{}])[0].get("function", {}), sort_keys=True))
print("  multi_turn:", repr(multi.get("content")), "prefill:", repr(pre.get("content")), "prefill_usage=", pre.get("usage"))
sys.exit(0 if receipts["pass"] else 1)
PY
RC=${PIPESTATUS[0]}
err_cnt=$(grep -ac ' ERROR ' "$SERVE_LOG" 2>/dev/null || true)
unresolved=$(grep -aic 'unresolved kernel' "$SERVE_LOG" 2>/dev/null || true)
log "server health errors=$err_cnt unresolved_lines=$unresolved e2e_rc=$RC"
cleanup
SPID=""
log "DONE nemochonk e2e rc=$RC receipts=$RECEIPTS"
exit "$RC"
