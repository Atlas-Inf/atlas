#!/usr/bin/env bash
# Same-box head-to-head: Spectral Compute SCALE (pure CUDA -> gfx1151) vs. native
# strix-hip on Qwen4-35B-A3B NVFP4 + 1207 MTP.
#
#   scripts/devlab/qwen4_scale_poc.sh [tarball path or URL]   (default: the public scale-latest)
set -euo pipefail
ROOT="$(pwd)"
SRC="${1:-https://pkgs.scale-lang.com/tar/scale-latest-amd64.tar.xz}"
OUT="${DEVLAB_OUT:-/tmp/scale-poc}"
WORK="/tmp/scale-work"
mkdir -p "$OUT" "$WORK"
RES="$OUT/RESULTS.txt"
: > "$RES"
log() { echo "[$(date -u +%H:%M:%S)Z] $*" | tee -a "$RES"; }

log "host=$(hostname) ref=$(git rev-parse --short HEAD) kernel=$(uname -r)"

# ── Phase 0: Install SCALE in /tmp/scale-work (OUTSIDE $DEVLAB_OUT!) ──
SCALE_ROOT="$WORK/scale-latest"
mkdir -p "$SCALE_ROOT"
TAR="$SCALE_ROOT/scale-latest-amd64.tar.xz"
if [ ! -d "$SCALE_ROOT/extracted" ]; then
  log "=== fetching SCALE from ${SRC%%\?*} ==="
  if [ -f "$SRC" ]; then ln -sf "$(realpath "$SRC")" "$TAR"; else curl -L --fail --retry 3 -o "$TAR" "$SRC"; fi
  log "tarball sha256 $(sha256sum "$TAR" | cut -c1-16)"
  mkdir -p "$SCALE_ROOT/extracted"
  tar -xf "$TAR" -C "$SCALE_ROOT/extracted"
  rm -f "$TAR"
fi
SCALE_HOME="$(find "$SCALE_ROOT/extracted" -maxdepth 2 -type d -name 'scale-*' | head -1)"
[ -n "$SCALE_HOME" ] || SCALE_HOME="$SCALE_ROOT/extracted"
export SCALE_HOME
export CUDA_PATH="$SCALE_HOME/targets/gfx1151"
export CUDA_HOME="$CUDA_PATH"
NVCC="$CUDA_PATH/bin/nvcc"
log "SCALE_HOME=$SCALE_HOME"
"$NVCC" --version 2>&1 | head -n 4 | tee -a "$RES" || true

# ── Phase 1: Build Atlas (ATLAS_TARGET_HW=strix, pure CUDA via SCALE) ──
log "=== Phase 1: Building Atlas with SCALE (ATLAS_TARGET_HW=strix, qwen4-35b-a3b) ==="
t0=$(date +%s)
SCALE_BUILD_OK=0
if ATLAS_TARGET_HW=strix ATLAS_TARGET_MODEL=qwen4-35b-a3b ATLAS_TARGET_QUANT=nvfp4 \
    SCALE_HOME="$SCALE_HOME" CARGO_TARGET_DIR="$WORK/target-scale" \
    bash ./build-amd.sh >"$OUT/build-scale.log" 2>&1; then
  SCALE_BUILD_OK=1
  log "SCALE BUILD SUCCESS in $(( $(date +%s) - t0 ))s: $(ls -lh "$WORK/target-scale/release/spark")"
else
  log "SCALE BUILD FAILED in $(( $(date +%s) - t0 ))s (first 35 error lines):"
  grep -E "error:|fatal error:|failed to compile|FAILED:" "$OUT/build-scale.log" | head -35 | tee -a "$RES" || tail -n 35 "$OUT/build-scale.log" | tee -a "$RES"
fi

# ── Phase 2: Same-Box Head-to-Head (SCALE vs Native strix-hip) ──
if [ "$SCALE_BUILD_OK" = 1 ]; then
  CK="$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("RadixArk/Qwen4-35B-A3B-NVFP4"))')"
  # Extract 1207 MTP single-file overlay into /tmp/scale-work/mtp_1207.safetensors
  MTP1207="$WORK/mtp_1207.safetensors"
  python3 - "$MTP1207" <<'PYMTP' | tee -a "$RES"
import hashlib, json, os, struct, sys, urllib.request
out_sf = sys.argv[1]
if os.path.exists(out_sf):
    print(f"mtp_1207 cached: {os.path.getsize(out_sf)/1e6:.1f} MB", flush=True); sys.exit(0)
rev = "e45bb9529f2e"
def get_bytes(url, r0=None, r1=None):
    hdrs = {"User-Agent": "atlas-devlab"}
    if r0 is not None: hdrs["Range"] = f"bytes={r0}-{r1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=120) as resp:
        return resp.read()
q_idx = json.loads(get_bytes(f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{rev}/model.safetensors.index.json"))["weight_map"]
q_mtp = {k: v for k, v in q_idx.items() if "mtp" in k.lower()}
meta, order, off, shard_hdrs = {}, [], 0, {}
for sh in sorted(set(q_mtp.values())):
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{rev}/{sh}"
    n = struct.unpack("<Q", get_bytes(url, 0, 7))[0]
    shard_hdrs[sh] = (url, 8 + n, json.loads(get_bytes(url, 8, 8 + n - 1)))
for k in sorted(q_mtp):
    url, base_off, hdr = shard_hdrs[q_mtp[k]]
    info = hdr[k]; a, b = info["data_offsets"]; sz = b - a
    meta[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, off + sz]}
    order.append((k, url, base_off + a, sz)); off += sz
hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
with open(out_sf, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes))); f.write(hdr_bytes)
    for k, url, r0, sz in order:
        rem, pos = sz, r0
        while rem > 0:
            chunk = min(rem, 32 * 1024 * 1024)
            f.write(get_bytes(url, pos, pos + chunk - 1))
            pos += chunk; rem -= chunk
print(f"mtp_1207 ready: {len(q_mtp)} tensors, {off/1e6:.1f} MB", flush=True)
PYMTP

  run_bench() {
    local label="$1" port="$2"
    python3 - "$label" "$port" <<'PYB' | tee -a "$RES"
import concurrent.futures, json, statistics, sys, time, urllib.request
label, port = sys.argv[1:3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
def req(payload, timeout=300):
    t0 = time.perf_counter()
    r = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(r, timeout=timeout).read())
    dt = time.perf_counter() - t0
    return dt, resp
def gen(prompt, max_tok=512, think=False):
    dt, resp = req({"model": "qwen4-35b-a3b", "temperature": 0, "max_tokens": max_tok,
                    "chat_template_kwargs": {"enable_thinking": think},
                    "messages": [{"role": "user", "content": prompt}]})
    u = resp.get("usage", {}); ct = u.get("completion_tokens", 0)
    msg = resp["choices"][0]["message"]
    return ct / max(dt, 1e-6), ct, dt, (msg.get("content") or msg.get("reasoning_content") or "")[:90].replace("\n", " ")

# Sanity
tps, ct, dt, txt = gen("Compute 137 * 225 + 58. Answer with just the number.", 32, False)
print(f"  [{label}] sanity-math: {txt}", flush=True)
# Think-on 512 (2 reps)
r_th = [gen("Explain why unified memory bandwidth bounds LLM decode on an APU.", 512, True)[0] for _ in range(2)]
print(f"  [{label}] think-on-512: {statistics.mean(r_th):.1f} tok/s  reps={[round(x,1) for x in r_th]}", flush=True)
# Code 512 (2 reps)
r_cd = [gen("Write a complete Python LRUCache class with O(1) get/put and unit tests.", 512, False)[0] for _ in range(2)]
print(f"  [{label}] C1 code-512:  {statistics.mean(r_cd):.1f} tok/s  reps={[round(x,1) for x in r_cd]}", flush=True)
# JSON 512 (2 reps)
r_js = [gen("Output a valid JSON object with 12 keys describing AMD Strix Halo GPU architecture.", 512, False)[0] for _ in range(2)]
print(f"  [{label}] C1 json-512:  {statistics.mean(r_js):.1f} tok/s  reps={[round(x,1) for x in r_js]}", flush=True)
# C4 & C8 sustained 384-tok
for conc in (4, 8):
    reps = []
    for rep in range(2):
        prompts = [f"[c{conc}r{rep}i{i}] Write a detailed technical guide on GPU memory coalescing and occupancy." for i in range(conc)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            outs = list(ex.map(lambda p: gen(p, 384, False)[1], prompts))
        reps.append(sum(outs) / max(time.perf_counter() - t0, 1e-6))
    print(f"  [{label}] C{conc} aggregate: {statistics.mean(reps):.1f} tok/s  reps={[round(x,1) for x in reps]}", flush=True)
# Cold prefill 2K / 7.4K / 14.7K
words = "The quick brown fox jumps over the lazy dog while kernels stream across unified memory channels. "
for ntok in (2048, 8192, 16384):
    vs = []
    for r in range(2):
        txt_in = f"[pf-{label}-{ntok}-{r}] " + (words * (ntok // 16))
        dt, resp = req({"model": "qwen4-35b-a3b", "temperature": 0, "max_tokens": 1,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": txt_in + "\nReply OK."}]})
        pt = resp.get("usage", {}).get("prompt_tokens", ntok)
        vs.append((dt, pt))
    med = statistics.median(x[0] for x in vs); pt = vs[0][1]
    print(f"  [{label}] prefill {pt} tok: {med:.2f}s -> {pt/med:.0f} tok/s", flush=True)
PYB
  }

  PORT=18096
  serve_and_bench() {
    local label="$1" bin="$2" ld="$3" extra_env="$4" extra_args="$5"
    local logf="$OUT/serve-${label}.log"
    log "=== starting $label ==="
    ( exec env RUST_LOG=info LD_LIBRARY_PATH="$ld" ATLAS_BIN="$bin" PORT=$PORT HOST=127.0.0.1 \
        MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 \
        ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 SPEED=1 \
        WEIGHT_OVERLAY="$MTP1207" MTP_DEPTH=3 ATLAS_MTP_ACCEPT_DEBUG=1 \
        $extra_env ./serve-amd.sh "$CK" --request-timeout 0 $extra_args ) >"$logf" 2>&1 &
    local pid=$!
    local ok=0
    for _ in $(seq 1 180); do
      kill -0 $pid 2>/dev/null || break
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
      sleep 2
    done
    if [ "$ok" = 1 ]; then
      log "$label READY!"
      run_bench "$label" "$PORT" || log "$label BENCH FAILED"
      grep "mtp_accept_debug: Done:" "$logf" | head -8 | sed "s/^/  [$label-acc] /" | tee -a "$RES" || true
    else
      log "$label FAILED TO START (tail 35 lines):"
      tail -n 35 "$logf" | tee -a "$RES"
    fi
    kill -INT $pid 2>/dev/null || true; sleep 4; kill -9 $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; sleep 4
  }

  # Arm 1: SCALE with no workarounds. Arm 1b, only if arm 1 fails: the two SCALE 1.8.0 needed.
  SCALE_ENV="ATLAS_TARGET_HW=strix SCALE_HOME=$SCALE_HOME ATLAS_W4A16_VARIANT=v1 ATLAS_NO_FP8_PREDEQUANT=1"
  scale_arm() {
    serve_and_bench "$1" "$WORK/target-scale/release/spark" "$CUDA_PATH/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}" \
      "$SCALE_ENV $2" "--dangerously-allow-unresolved-kernel-lookups"
  }
  scale_arm scale-stock ""
  grep -q '\[scale-stock\] prefill' "$RES" || scale_arm scale-workarounds "ATLAS_NO_CUBLASLT=1 ATLAS_FP8_LDMAB=0"

  # Arm 2: native strix-hip at this ref
  serve_and_bench "strix-hip" "$ROOT/target/release/spark" \
    "/opt/rocm/lib:${LD_LIBRARY_PATH:-}" "" ""
fi
log "SCALE POC DONE"
