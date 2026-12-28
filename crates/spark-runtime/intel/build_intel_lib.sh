#!/usr/bin/env bash
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
mkdir -p .obj
SRCS=(
  intel_core.cpp
  intel_hc_ple_qsa.cpp
  intel_misc.cpp
  intel_gdn.cpp
  intel_moe.cpp
  intel_norm_elem.cpp
  intel_gemm_attn_qsa.cpp
  intel_dflash2.cpp
)
OBJS=()
for s in "${SRCS[@]}"; do
  o=".obj/${s%.cpp}.o"
  OBJS+=("$o")
  if [ ! -f "$o" ] || [ "$s" -nt "$o" ] || [ "intel_common.hpp" -nt "$o" ]; then
    echo "Compiling $s -> $o (AOT bmg, -ffp-contract=off)..."
    icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg" \
      -O3 -ffp-contract=off -fPIC -Wall -Wextra -Wno-unused-parameter \
      -c "$s" -o "$o"
  fi
done
echo "Linking libatlas_intel.so..."
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg" \
  -O3 -fPIC -shared "${OBJS[@]}" -o libatlas_intel.so \
  -L"$MKLROOT/lib" \
  -Wl,-rpath,"/opt/intel/oneapi/compiler/latest/lib" \
  -Wl,-rpath,"/opt/intel/oneapi/mkl/latest/lib" \
  -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -lze_loader
ls -lh libatlas_intel.so
