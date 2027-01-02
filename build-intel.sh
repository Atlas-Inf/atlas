#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Build Atlas for Intel Arc Pro B70 (Xe2 / bmg). Compiles only: nothing here opens the GPU.
#
#   ./build-intel.sh                          then  scripts/serve-qwen4-intel-b70.sh ar-bf16
#
# Needs oneAPI (icpx + oneMKL), ocloc and the Level Zero loader headers (libze-dev), and cargo.
set -euo pipefail
cd "$(dirname "$0")"

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
if [ -z "${MKLROOT:-}" ] || ! command -v icpx >/dev/null; then
  [ -f "$ONEAPI_ROOT/setvars.sh" ] || { echo "oneAPI not found at $ONEAPI_ROOT (set ONEAPI_ROOT)" >&2; exit 2; }
  set +eu; source "$ONEAPI_ROOT/setvars.sh" >/dev/null 2>&1; set -eu
fi
for t in icpx ocloc cargo; do
  command -v "$t" >/dev/null || { echo "$t not found on PATH" >&2; exit 2; }
done

export ATLAS_TARGET_HW=intel-b70
export ATLAS_TARGET_MODEL="${ATLAS_TARGET_MODEL:-*}"
export ATLAS_TARGET_QUANT="${ATLAS_TARGET_QUANT:-nvfp4}"
export ATLAS_NO_RDMA="${ATLAS_NO_RDMA:-1}"

bash crates/spark-runtime/intel/build_intel_lib.sh
cargo build --release --locked -p spark-server --no-default-features --features intel "$@"

BIN="${CARGO_TARGET_DIR:-target}/release/spark"
if missing=$(ldd "$BIN" | grep 'not found'); then
  echo "$BIN has unresolved libraries:" >&2; echo "$missing" >&2; exit 1
fi
echo "built $BIN"
