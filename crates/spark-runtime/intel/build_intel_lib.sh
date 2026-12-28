#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Builds libatlas_intel.so, AOT-compiled for the B70.
#   INTEL_LIB_DEVICE=cpu  builds .cpu/libatlas_intel.so instead: the same sources for the
#                         SYCL CPU device, to test kernels while the GPU is busy or absent.
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -uo pipefail
cd "$(dirname "$0")"
if [ "${INTEL_LIB_DEVICE:-gpu}" = cpu ]; then
  OBJ=.cpu; LIB=.cpu/libatlas_intel.so; TARGET=(-fsycl -fsycl-targets=spir64)
else
  OBJ=.obj; LIB=libatlas_intel.so; TARGET=(-fsycl -fsycl-targets=spir64_gen -Xs "-device bmg")
fi
mkdir -p "$OBJ"
SRCS=(
  intel_core.cpp
  intel_hc_ple_qsa.cpp
  intel_misc.cpp
  intel_gdn.cpp
  intel_moe.cpp
  intel_norm_elem.cpp
  intel_gemm_attn_qsa.cpp
  intel_dflash2.cpp
  intel_vision.cpp
)
OBJS=()
for s in "${SRCS[@]}"; do
  o="$OBJ/${s%.cpp}.o"
  OBJS+=("$o")
  if [ ! -f "$o" ] || [ "$s" -nt "$o" ] || [ "intel_common.hpp" -nt "$o" ]; then
    echo "Compiling $s -> $o (-ffp-contract=off)..."
    icpx "${TARGET[@]}" \
      -O3 -ffp-contract=off -fPIC -Wall -Wextra -Wno-unused-parameter \
      -c "$s" -o "$o"
  fi
done
echo "Linking $LIB..."
icpx "${TARGET[@]}" \
  -O3 -fPIC -shared "${OBJS[@]}" -o "$LIB" \
  -L"$MKLROOT/lib" \
  -Wl,-rpath,"/opt/intel/oneapi/compiler/latest/lib" \
  -Wl,-rpath,"/opt/intel/oneapi/mkl/latest/lib" \
  -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -lze_loader
ls -lh "$LIB"
