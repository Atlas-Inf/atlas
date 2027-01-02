#!/usr/bin/env bash
# temp: batched Qwen4 decode, main against this tree, on one machine
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"; HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
NEW=$PWD; OLD=${RUNNER_TEMP:-/tmp}/main-tree; PORT=18096; B=f11015788ebb68fe0bab65675db56cf04144a211
git fetch -q --depth 1 "https://github.com/Atlas-Inf/atlas" $B; rm -rf "$OLD"; git worktree prune; git worktree add -q --detach "$OLD" $B || exit 1
( cd "$OLD" && ATLAS_TARGET_MODEL=qwen4-35b-a3b ./build-amd.sh ) > "$OUT/build-main.log" 2>&1 || { tail -20 "$OUT/build-main.log"; exit 1; }
sed 's/^cargo build .*/cargo build --release -p spark-model --no-default-features --features cuda --example qwen4exp_moe_rows_parity_microtest/' build-amd.sh > "$NEW/build-ex.sh"
for arm in new old; do [ $arm = new ] && T=$NEW || T=$OLD; cp "$NEW/build-ex.sh" "$T/" 2>/dev/null; ( cd "$T" && ATLAS_TARGET_MODEL=qwen4-35b-a3b bash build-ex.sh > "$OUT/ex-$arm.log" 2>&1 || tail -15 "$OUT/ex-$arm.log"
  D=$(ls -dt target/release/build/atlas-kernels-*/out | while read -r d; do [ -f "$d/libcuda.so" ] && { echo "$d"; break; }; done); LD_LIBRARY_PATH="$D:/opt/rocm/lib" target/release/examples/qwen4exp_moe_rows_parity_microtest 2>&1 | grep -v INFO | tail -25 | sed "s/^/  EX $arm /" ); done
CK=$(hf_get nvidia/Qwen4-35B-A3B-NVFP4 "") || exit 1
cat > "$OUT/answers.py" <<'P'
import json,sys,urllib.request
for q in ("Write a Python LRU cache.","Explain how a hash table handles collisions.","List the planets as JSON with their radius in km.","Prove that the square root of 2 is irrational."):
    b={"model":"qwen4-35b-a3b","temperature":0,"max_tokens":400,"messages":[{"role":"user","content":q}]}
    m=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300))["choices"][0]["message"]
    print(json.dumps([m.get("reasoning_content"),m.get("content")]))
P
n=0; for arm in new old old new; do n=$((n+1)); [ $arm = new ] && T=$NEW || T=$OLD; L="$OUT/serve-$n-$arm.log"
  ( cd "$T"; exec env RUST_LOG=info ATLAS_BIN="$T/target/release/spark" PORT=$PORT HOST=127.0.0.1 MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 ./serve-amd.sh "$CK" --request-timeout 0 ) > "$L" 2>&1 & P=$!
  ENGINE_ALIVE() { kill -0 $P 2>/dev/null; }
  wait_ready $PORT 900 || { tail -20 "$L"; kill -9 $P; continue; }
  python3 "$OUT/answers.py" $PORT > "$OUT/answers-$n-$arm.txt"; echo "  ANSWERS $n-$arm $(sha256sum < "$OUT/answers-$n-$arm.txt" | cut -c1-16)" | tee -a "$RES"
  python3 "$HERE/decode_h2h.py" $PORT "$n-$arm" 2>&1 | grep -aE "^\s+\[|rror" | tee -a "$RES"
  kill -INT $P; for _ in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -9 $P 2>/dev/null; sleep 4
done
git worktree remove --force "$OLD"; echo AB-DONE
