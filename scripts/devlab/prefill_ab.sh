#!/usr/bin/env bash
# temp: cold prefill, main against this tree, on one machine
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"; HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib_engines.sh"; pyhf
NEW=$PWD; OLD=${RUNNER_TEMP:-/tmp}/main-tree; PORT=18096
git fetch -q --depth 1 "https://github.com/Atlas-Inf/atlas" fc172caae0ad13841c67c743b9bccc41af373fb0 || git fetch -q origin main
rm -rf "$OLD"; git worktree prune; git worktree add -q --detach "$OLD" fc172caae0ad13841c67c743b9bccc41af373fb0 || exit 1
( cd "$OLD" && ATLAS_TARGET_MODEL=qwen4-35b-a3b ./build-amd.sh ) > "$OUT/build-main.log" 2>&1 || { tail -20 "$OUT/build-main.log"; exit 1; }
CK=$(hf_get nvidia/Qwen4-35B-A3B-NVFP4 "") || exit 1
for arm in new old old new new old; do
  [ $arm = new ] && T=$NEW || T=$OLD; n=$((${n:-0}+1)); L="$OUT/serve-$n-$arm.log"
  ( cd "$T"; exec env RUST_LOG=info ATLAS_BIN="$T/target/release/spark" PORT=$PORT HOST=127.0.0.1 MODEL_NAME=qwen4-35b-a3b MAX_BATCH=8 MAX_SEQ_LEN=40960 ATLAS_KV_EXTERNAL_RESERVE_GB=0 SSM_SLOTS=8 ./serve-amd.sh "$CK" --request-timeout 0 ) > "$L" 2>&1 & P=$!
  ENGINE_ALIVE() { kill -0 $P 2>/dev/null; }
  wait_ready $PORT 900 || { tail -20 "$L"; kill -9 $P; continue; }
  for k in 1 2 3; do sed "s/seed \* 104729/(seed + $k * 7919) * 104729/; s/\[{seed}\]/[{seed}.$k]/" "$HERE/prefill_h2h.py" > "$OUT/p.py"; python3 "$OUT/p.py" $PORT "$n-$arm-$k" 2>&1 | tail -2 | tee -a "$RES"; done
  sed $'s/\x1b\\[[0-9;]*m//g' "$L" | grep -aiE "prefill" | grep -aE "29[0-9]{3}|chunk|phase" | tail -12 | cut -c1-220 | sed "s/^/  LOG $arm /"
  kill -INT $P; for _ in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -9 $P 2>/dev/null; sleep 4
done
git worktree remove --force "$OLD"; echo AB-DONE
