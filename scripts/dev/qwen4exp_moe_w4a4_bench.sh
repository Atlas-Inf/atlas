#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# scripts/dev/qwen4exp_moe_w4a4_bench.sh [check|time]: build the PTX
# qwen4exp_moe_w4a4_bench.cu loads (production flags) and run it (repo root, GB10).
# QWEN4_35B=1 overrides the Flash-Next shape (H 2560, I 640, topk 10, NE 512)
# with Qwen4-35B-A3B's (H 2048, I 512, topk 8, NE 256); Q4_EL sets the local
# expert count (default 128 with QWEN4_EP2=1, else 256 as single-GPU).
set -euo pipefail
out=${QB_BENCH_DIR:-/tmp/qmoe-w4a4-bench}
mkdir -p "$out"
nvcc=${NVCC:-nvcc}
defs=()
if [[ "${QWEN4_35B:-0}" == "1" ]]; then
  el=${Q4_EL:-${QWEN4_EP2:+128}}
  el=${el:-256}
  defs=(-DQ4_H=2048 -DQ4_I=512 -DQ4_TOPK=8 -DQ4_NE=256 -DQ4_EL="$el")
fi
flags=(--ptx -arch=sm_121f -O3 --fmad=false --Werror all-warnings)
pids=()
for stem in moe_prefill_w4a4 moe_prefill_q38 qwen4exp_moe_tcp; do
  "$nvcc" "${flags[@]}" "kernels/gb10/qwen3.8-flash-next/nvfp4/$stem.cu" -o "$out/$stem.ptx" & pids+=($!)
done
"$nvcc" -O3 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off -Iscripts/dev "${defs[@]}" \
  scripts/dev/qwen4exp_moe_w4a4_bench.cu -lcuda -o "$out/qwen4exp_moe_w4a4_bench" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
exec "$out/qwen4exp_moe_w4a4_bench" "$out" "${1:-time}"
