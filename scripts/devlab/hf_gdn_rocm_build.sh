#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# DevLab Strix: build the Atlas-Inference/gdn ROCm kernel (torch214-cxx11-rocm72-x86_64-linux) with kernel-builder,
# then verify that exact build on this runner's gfx1151 against transformers main. Never merge this branch.
#
#   scripts/devlab/hf_gdn_rocm_build.sh [models=Qwen/Qwen3.5-0.8B,Qwen/Qwen3.5-4B] [legs=build,verify]
#
# Source: scripts/devlab/hf/gdn-rocm.bundle (the hf-gdn-rocm repo; its HEAD is the commit kernel-builder records).
# The build goes to $DEVLAB_OUT/build/<variant>, which the bench job uploads as an artifact.
# Verify per model: verify_reenable.py (torch-path parity, backward guard, train(), torch.compile), then
# fp32_truth.py (torch BF16 and Atlas BF16 both measured against an FP32 torch run, prefill and teacher-forced decode).
set -uo pipefail
OUT=${DEVLAB_OUT:-$PWD/devlab-out}; mkdir -p "$OUT"; RES="$OUT/RESULTS.txt"
HERE=$(cd "$(dirname "$0")" && pwd)
HFC=${HF_HOME:-$HOME/.cache/huggingface}
log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$RES"; }
MODELS=Qwen/Qwen3.5-0.8B,Qwen/Qwen3.5-4B; LEGS=build,verify
for a in "$@"; do case $a in models=*) MODELS=${a#models=} ;; legs=*) LEGS=${a#legs=} ;; esac; done
VARIANT=torch214-cxx11-rocm72-x86_64-linux
KB_REV=f13568d6c568d18b2da481edf66b83714300e441          # kernel-builder that built the published 13462bf
IMAGE=ghcr.io/huggingface/kernel-builder-job:latest
TF_SHA=f59525f7826c13db125b7cb3a8dd58a78aaefa4a          # transformers main with #51621 (GDN mapping off)

# $HOME and / are small (tmpfs / 63 GB overlay); kernel-builder's ROCm toolchain + torch need ~90 GB, so the source,
# the Nix store and the venv all live on the scratch disk next to HF_HOME.
WORK=$HFC/.kb-gdn; mkdir -p "$WORK"
SRC=$WORK/src; NIX=$WORK/nix
df -h "$WORK" | tail -1 | tee -a "$RES"
rm -rf "$SRC"; git clone -q "$HERE/hf/gdn-rocm.bundle" "$SRC" || { log "bundle clone failed"; exit 1; }
log "source $(git -C "$SRC" log --oneline -1)"
mkdir -p "$OUT/build"

if [[ ",$LEGS," == *,build,* ]]; then
  docker info >/dev/null 2>&1 || { log "docker unusable on this runner: $(docker info 2>&1 | tail -2)"; exit 1; }
  docker pull -q "$IMAGE" >/dev/null
  # Seed a Nix store on scratch from the image, then mount it over /nix so the store grows on scratch.
  if [ ! -x "$NIX/var/nix/profiles/default/bin/nix" ] && [ ! -d "$NIX/store" ]; then
    mkdir -p "$NIX"
    docker run --rm -v "$NIX:/nixseed" --entrypoint sh "$IMAGE" -c 'cp -a /nix/. /nixseed/' || { log "nix seed failed"; exit 1; }
  fi
  log "building $VARIANT with kernel-builder $KB_REV"
  start=$(date +%s)
  docker run --rm -v "$NIX:/nix" -v "$SRC:/src" -w /src --entrypoint sh "$IMAGE" -c "
    git config --global --add safe.directory /src
    for i in 1 2 3; do
      nix run --accept-flake-config --option connect-timeout 20 --option download-attempts 8 \
        github:huggingface/kernels/$KB_REV#kernel-builder -- build --variant $VARIANT && break
      echo 'kernel-builder attempt '\$i' failed'
    done
    [ -d result/$VARIANT ] && rm -rf /src/build && mkdir -p /src/build && cp -rL result/$VARIANT /src/build/
    chmod -R a+rwX /src/build 2>/dev/null; true" > "$OUT/kernel-builder.log" 2>&1
  if [ ! -f "$SRC/build/$VARIANT/metadata.json" ]; then
    log "BUILD FAILED after $(( $(date +%s) - start ))s"
    grep -aE "error:|No space|failed" "$OUT/kernel-builder.log" | grep -v "Reason: 1 dep" | head -15 | tee -a "$RES"
    tail -20 "$OUT/kernel-builder.log" >> "$RES"; df -h "$WORK" | tail -1 | tee -a "$RES"
    exit 1
  fi
  cp -r "$SRC/build/$VARIANT" "$OUT/build/"
  log "BUILD OK in $(( $(date +%s) - start ))s: $(ls "$OUT/build/$VARIANT" | tr '\n' ' ')"
  python3 - "$OUT/build/$VARIANT" <<'EOF' | tee -a "$RES"
import sys, json, hashlib, base64, os
d = sys.argv[1]; m = json.load(open(f"{d}/metadata.json"))
print("metadata id", m.get("id"), "archs", m.get("backend", {}).get("archs"), "provenance", m.get("provenance", {}).get("kernel"))
bad = [f for f, h in m.get("digest", {}).get("files", {}).items()
       if base64.b64encode(hashlib.sha256(open(os.path.join(d, f), "rb").read()).digest()).decode() != h]
print("digests", "OK" if not bad else f"MISMATCH {bad}")
lp = open(f"{d}/layers.py").read()
print("layers.py has: cache kwarg", "cache=None" in lp, "| increase_count", "increase_count" in lp, "| _NoBackward", "_NoBackward" in lp)
EOF
  sha256sum "$OUT/build/$VARIANT"/*.so | tee -a "$RES"
fi

if [[ ",$LEGS," == *,verify,* ]]; then
  [ -f "$OUT/build/$VARIANT/metadata.json" ] || { log "no build to verify"; exit 1; }
  V=$WORK/venv
  if ! "$V/bin/python" -c "import torch, transformers, kernels" 2>/dev/null; then
    log "creating venv $V"
    python3 -m venv "$V"
    "$V/bin/pip" install -q --upgrade pip >>"$OUT/pip.log" 2>&1
    "$V/bin/pip" install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/rocm7.2 >>"$OUT/pip.log" 2>&1
    "$V/bin/pip" install -q kernels==0.19.1 einops accelerate hf_xet \
      "transformers @ git+https://github.com/huggingface/transformers.git@$TF_SHA" >>"$OUT/pip.log" 2>&1
  fi
  PY=$V/bin/python
  log "$($PY -c 'import torch,transformers,kernels;print("torch",torch.__version__,"arch",torch.cuda.get_device_properties(0).gcnArchName,"transformers",transformers.__version__,"kernels",kernels.__version__)' 2>&1 | tail -1)"
  KDIR=$OUT  # LocalLayerRepository wants the directory that holds build/<variant>
  export TRITON_CACHE_DIR=$WORK/triton
  # The shared HF_HOME hub cache has kernel snapshots owned by other runner users (PermissionError on
  # kernels-community/fla); give the verify its own hub cache.
  export HF_HUB_CACHE=$WORK/hub; mkdir -p "$HF_HUB_CACHE"
  IFS=, read -r -a MS <<< "$MODELS"
  for model in "${MS[@]}"; do
    log "== $model: verify_reenable"
    "$PY" "$HERE/hf/verify_reenable.py" "$model" "$KDIR" > "$OUT/vr-${model##*/}.log" 2>&1
    if grep -q "could not verify publisher trust" "$OUT/vr-${model##*/}.log"; then
      log "Hub trust check unavailable for main's other hub kernels; rerunning with the Atlas GDN only"
      GDN_ONLY=1 "$PY" "$HERE/hf/verify_reenable.py" "$model" "$KDIR" > "$OUT/vr-${model##*/}.log" 2>&1
    fi
    grep -aE "^(\[kern\]|GUARD|COMPILE|greedy|lookup|CONTROL|PREFILL|VERIFY-DONE)|Error" "$OUT/vr-${model##*/}.log" | cut -c1-170 | tee -a "$RES"
    log "== $model: fp32_truth"
    "$PY" "$HERE/hf/fp32_truth.py" "$model" "$KDIR" > "$OUT/ft-${model##*/}.log" 2>&1
    if grep -q "could not verify publisher trust" "$OUT/ft-${model##*/}.log"; then
      GDN_ONLY=1 "$PY" "$HERE/hf/fp32_truth.py" "$model" "$KDIR" > "$OUT/ft-${model##*/}.log" 2>&1
    fi
    grep -aE "^(Qwen|  [a-zA-Z])|Error" "$OUT/ft-${model##*/}.log" | grep -v forward_call | tee -a "$RES"
  done
fi
log "HF-GDN-ROCM-BUILD-DONE"
