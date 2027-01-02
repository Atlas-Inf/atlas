#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab 128 GB Strix Halo (gfx1151) head-to-head benchmark for Muse Glimmer 1.5
# 30B: Atlas (./serve-amd.sh, NVFP4 strict path) vs stock llama.cpp (GGML_HIP
# gfx1151) on NVFP4 and official Meta INT4-Q4_K GGUFs.
#
# Usage:
#   scripts/devlab/muse_glimmer_h2h.sh [atlas] [llamacpp-nvfp4] [llamacpp-q4k]
# Default runs all three engines sequentially on the same host with identical
# prompts, reasoning_effort=low (Muse's template rejects "none"), temperature=0,
# n=3 reps per prompt class, and full /measurement-discipline fingerprints.
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
if [ -z "${HF_HOME:-}" ]; then
  export HF_HOME="${RUNNER_TOOL_CACHE:-$PWD/.runner-tool-cache}/hf-cache"
fi
mkdir -p "$HF_HOME/hub" 2>/dev/null || true
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf

NVFP4_REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4
NVFP4_REV=10be8b0abc62ea899ac715f7d9ad29517b203604
GGUF_NVFP4_REPO=unsloth/Muse-Glimmer-1.5-30B-GGUF
GGUF_NVFP4_FILE=Muse-Glimmer-1.5-30B-NVFP4.gguf
GGUF_Q4K_REPO=meta-models/Muse-Glimmer-1.5-30B-GGUF
GGUF_Q4K_FILE=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
PORT=${MUSE_H2H_PORT:-18099}
CTX=${MUSE_H2H_CTX:-32768}

ENGINES=("$@")
[ "${#ENGINES[@]}" -eq 0 ] && ENGINES=(atlas llamacpp-nvfp4 llamacpp-q4k)
GIT_REF=$(git rev-parse --short=9 HEAD)
HOST_NAME=$(hostname)
CPU_NAME=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | xargs || echo unknown)
log "muse_glimmer_h2h ref=$GIT_REF host=$HOST_NAME cpu=$CPU_NAME engines=${ENGINES[*]}"

bench_engine() { # label checkpoint_desc binary_sha flags_desc
  local label=$1 ck_desc=$2 bin_sha=$3 flags_desc=$4
  if ! wait_ready "$PORT" 360; then
    log "$label SERVE FAILED"
    ENGINE_DOWN "$OUT/serve-$label.log"
    grep -aiE "error|panic|fail|unresolved|unsupported" "$OUT/serve-$label.log" | tail -15 | cut -c1-260 | tee -a "$RES"
    return 1
  fi
  log "$label READY (model=$MID)"
  python3 - "$PORT" "$label" "$OUT/h2h-$label.json" "$GIT_REF" "$HOST_NAME" "$ck_desc" "$bin_sha" "$flags_desc" <<'PY' | tee -a "$RES"
import json, statistics, sys, time, urllib.request
port, label, out_path, git_ref, host, ck_desc, bin_sha, flags_desc = sys.argv[1:9]
base = f"http://127.0.0.1:{port}"
model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
url = base + "/v1/chat/completions"

PROMPTS = {
    "prose": "Write a calm, detailed essay about how lighthouses were staffed and maintained in the 1800s. Plain paragraphs only.",
    "code": "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using unittest. Code only.",
    "json": "Return a JSON array of 12 fictional library books. Each object has title, author, year, isbn, genres (array) and a one-sentence summary. JSON only.",
}
seq = [0]
def fresh(s):
    seq[0] += 1
    return f"(request {seq[0]}) {s}"

def stream_req(content, max_tokens):
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    chunks = 0
    content_parts = []
    reasoning_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                chunks += 1
                if rc:
                    reasoning_parts.append(rc)
                if ct:
                    content_parts.append(ct)
    wall = time.perf_counter() - t0
    ttft = (t_first - t0) if t_first is not None else wall
    gen_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else max(1e-6, wall - ttft)
    ctok = usage.get("completion_tokens") or chunks
    ptok = usage.get("prompt_tokens")
    stream_tps = (max(0, ctok - 1) / gen_s) if ctok > 1 else 0.0
    return {
        "wall_s": wall,
        "ttft_s": ttft,
        "gen_s": gen_s,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "stream_decode_tps": stream_tps,
        "server_decode_tps": usage.get("response_token/s"),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }

# Gate 0: coherence sanity
coh = stream_req("Compute exactly: 2+2. Return only the final number.", 64)
coh_text = (coh["content"] or "").strip()
no_leak = all(m not in coh_text for m in ("to=user", "to=self", "<|message|>", "<|eom|>", "<|eot|>"))
coh_ok = ("4" in coh_text) and no_leak

# Gate 1: short-prompt TTFT (n=3)
ttft_reps = [stream_req(fresh("Say yes."), 1)["ttft_s"] for _ in range(3)]
short_ttft_ms = statistics.median(ttft_reps) * 1000.0

# Gate 2: C1 decode across prose / code / json (n=3 reps, max_tokens=512)
c1 = {}
for cls, prompt in PROMPTS.items():
    reps = [stream_req(fresh(prompt), 512) for _ in range(3)]
    stps = [r["stream_decode_tps"] for r in reps]
    wtps = [(max(0, r["completion_tokens"] - 1) / max(1e-6, r["wall_s"] - (short_ttft_ms / 1000.0))) for r in reps]
    c1[cls] = {
        "stream_median_tps": round(statistics.median(stps), 2),
        "stream_reps_tps": [round(x, 2) for x in stps],
        "wall_adj_median_tps": round(statistics.median(wtps), 2),
        "wall_adj_reps_tps": [round(x, 2) for x in wtps],
        "completion_tokens": [r["completion_tokens"] for r in reps],
    }

# Gate 3: cold 8K prefill (n=3 reps, rotated GPL-3 text)
gpl_path = "/usr/share/common-licenses/GPL-3"
words = open(gpl_path).read().split() if __import__("os").path.exists(gpl_path) else (
    "The CPU handles serial control flow and operating-system tasks while the GPU executes wide parallel arithmetic across vector lanes. ".split() * 400
)
def make_prefill_text(ntok, seed):
    n = int(ntok * 0.75)
    s = (seed * 104729) % len(words)
    out = []
    while len(out) < n:
        out += words[s:s + n - len(out)]
        s = 0
    return f"[seed {seed}] " + " ".join(out) + "\n\nReply with one word."

pre_reps = [stream_req(make_prefill_text(8192, 8192000 + i), 1) for i in range(3)]
pre_ptok = pre_reps[0]["prompt_tokens"] or 8192
pre_ttft_s = statistics.median(r["ttft_s"] for r in pre_reps)
pre_tps = pre_ptok / max(1e-6, pre_ttft_s)

receipt = {
    "fingerprint": {
        "label": label,
        "git_ref": git_ref,
        "host": host,
        "utc_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": int(port),
        "model_id": model,
        "checkpoint": ck_desc,
        "binary_sha256_16": bin_sha,
        "flags": flags_desc,
        "reasoning_effort": "low",
        "temperature": 0,
        "reps": 3,
    },
    "coherence": {"pass": coh_ok, "content": coh_text[:120], "no_leak": no_leak},
    "short_ttft_ms": round(short_ttft_ms, 1),
    "c1_decode": c1,
    "prefill_8k": {
        "prompt_tokens": pre_ptok,
        "median_ttft_s": round(pre_ttft_s, 3),
        "reps_ttft_s": [round(r["ttft_s"], 3) for r in pre_reps],
        "prefill_tps": round(pre_tps, 1),
    },
}
with open(out_path, "w") as f:
    json.dump(receipt, f, indent=2)
print(
    f"  [{label}] coh={coh_ok} ({coh_text[:24]!r}) ttft={short_ttft_ms:.0f}ms "
    f"C1(stream) prose={c1['prose']['stream_median_tps']} code={c1['code']['stream_median_tps']} json={c1['json']['stream_median_tps']} tok/s | "
    f"C1(wall) prose={c1['prose']['wall_adj_median_tps']} code={c1['code']['wall_adj_median_tps']} json={c1['json']['wall_adj_median_tps']} tok/s | "
    f"prefill({pre_ptok})={pre_tps:.0f} tok/s ({pre_ttft_s:.2f}s)"
)
PY
  ENGINE_DOWN "$OUT/serve-$label.log"
}

LLAMA_BUILT=0
ensure_llama() {
  [ "$LLAMA_BUILT" = 1 ] && return 0
  LLAMA_REF=master llama_build || return 1
  LLAMA_BUILT=1
}

for e in "${ENGINES[@]}"; do
  case "$e" in
    atlas)
      SHIM_DIR=$(ls -dt target/release/build/atlas-kernels-*/out 2>/dev/null | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done)
      [ -x target/release/spark ] && [ -n "$SHIM_DIR" ] || { log "atlas: no strix-hip build in target/release"; continue; }
      BIN_SHA=$(sha256sum target/release/spark | cut -c1-16)
      CK=$(hf_get "$NVFP4_REPO" "" "$NVFP4_REV") || { log "atlas: NVFP4 download failed"; continue; }
      AUDIT_LOG="$OUT/atlas-kernel-check.log"
      LD_LIBRARY_PATH="$SHIM_DIR:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        target/release/spark serve "$CK" --model-name "$NVFP4_REPO" --check-kernels --no-tui >"$AUDIT_LOG" 2>&1 || { log "atlas: kernel audit failed"; continue; }
      grep -qE '"unresolved":0|unresolved=0' "$AUDIT_LOG" || { log "atlas: kernel audit unresolved!=0"; continue; }
      log "atlas kernel audit PASS (unresolved=0)"
      ( exec env RUST_LOG=info ATLAS_BIN="$PWD/target/release/spark" PORT="$PORT" HOST=127.0.0.1 \
          MODEL_NAME="$NVFP4_REPO" MAX_BATCH=1 MAX_SEQ_LEN="$CTX" ./serve-amd.sh "$CK" --request-timeout 0 ) >"$OUT/atlas-server.log" 2>&1 &
      APID=$!
      ENGINE_ALIVE() { kill -0 "$APID" 2>/dev/null; }
      ENGINE_DOWN() {
        kill -INT "$APID" 2>/dev/null || true
        for _ in $(seq 1 60); do kill -0 "$APID" 2>/dev/null || break; sleep 2; done
        kill -9 "$APID" 2>/dev/null || true
        cp "$OUT/atlas-server.log" "$1" 2>/dev/null || true
      }
      bench_engine "atlas-nvfp4" "$NVFP4_REPO@$NVFP4_REV" "$BIN_SHA" "serve-amd.sh MAX_BATCH=1 MAX_SEQ_LEN=$CTX KV=bf16 LM_HEAD=nvfp4 strict"
      ;;
    llamacpp-nvfp4)
      ensure_llama || continue
      GD=$(hf_get "$GGUF_NVFP4_REPO" "$GGUF_NVFP4_FILE") || { log "llamacpp-nvfp4: GGUF download failed"; continue; }
      LSHA=$(sha256sum "$LB/llama-server" | cut -c1-16)
      "$LB/llama-server" -m "$GD/$GGUF_NVFP4_FILE" -ngl 99 -c "$CTX" -np 1 --jinja --host 127.0.0.1 --port "$PORT" >"$OUT/llama-nvfp4.log" 2>&1 &
      LPID=$!
      ENGINE_ALIVE() { kill -0 "$LPID" 2>/dev/null; }
      ENGINE_DOWN() { kill -INT "$LPID" 2>/dev/null; sleep 6; kill -9 "$LPID" 2>/dev/null; cp "$OUT/llama-nvfp4.log" "$1" 2>/dev/null; true; }
      bench_engine "llamacpp-nvfp4" "$GGUF_NVFP4_REPO/$GGUF_NVFP4_FILE" "$LSHA" "llama-server -ngl 99 -c $CTX -np 1 --jinja (GGML_HIP gfx1151)"
      ;;
    llamacpp-q4k)
      ensure_llama || continue
      GD=$(hf_get "$GGUF_Q4K_REPO" "$GGUF_Q4K_FILE") || { log "llamacpp-q4k: GGUF download failed"; continue; }
      LSHA=$(sha256sum "$LB/llama-server" | cut -c1-16)
      "$LB/llama-server" -m "$GD/$GGUF_Q4K_FILE" -ngl 99 -c "$CTX" -np 1 --jinja --host 127.0.0.1 --port "$PORT" >"$OUT/llama-q4k.log" 2>&1 &
      LPID=$!
      ENGINE_ALIVE() { kill -0 "$LPID" 2>/dev/null; }
      ENGINE_DOWN() { kill -INT "$LPID" 2>/dev/null; sleep 6; kill -9 "$LPID" 2>/dev/null; cp "$OUT/llama-q4k.log" "$1" 2>/dev/null; true; }
      bench_engine "llamacpp-q4k" "$GGUF_Q4K_REPO/$GGUF_Q4K_FILE" "$LSHA" "llama-server -ngl 99 -c $CTX -np 1 --jinja (GGML_HIP gfx1151)"
      ;;
    *)
      log "unknown engine: $e"
      ;;
  esac
done
log "DONE muse_glimmer_h2h"
