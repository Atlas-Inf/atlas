#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Serve a model with Atlas on AMD GPUs. Verified coherent on gfx1151 / Strix
# Halo with Qwen3.8-27B and Qwen3.6-27B. See docs/porting/amd-strix-halo-scale.md.
#
#   ./serve-amd.sh                                  # nvidia/Qwen3.8-27B-NVFP4 (default)
#   ./serve-amd.sh unsloth/Qwen3.8-27B-NVFP4        # or any local snapshot path
#   PORT=9000 MAX_SEQ_LEN=32768 ./serve-amd.sh
#   ./serve-amd.sh openbmb/MiniCPM-V-4.7-35B-A3B-FP8       # images + text
#   ./serve-amd.sh meta-models/Muse-Glimmer-1.5-30B-NVFP4  # Muse Glimmer 1.5 30B NVFP4 (credit: Jason McCartney)
#   ./serve-amd.sh mistralai/NemoChonk-Nano-95B-A7B-Preview # NemoChonk Nano 95B-A7B (credit: Jason McCartney)
#   DFLASH=1 DRAFT_MODEL=/path/to/dflash2 ./serve-amd.sh   # DFlash2 spec decode
#   SSM_CKPT_INTERVAL=128 ./serve-amd.sh   # coarser SSM snapshots for long ctx
#   THINKING=off ./serve-amd.sh            # engine thinking kill switch
#   THINKING=on  ./serve-amd.sh            # thinking on by server default (per-request still wins)
#   ./serve-amd.sh nvidia/Qwen4-35B-A3B-NVFP4   # Qwen4-35B-A3B: the engine applies its tested profile
#
# Binds 127.0.0.1:8081 by default; HOST=0.0.0.0 exposes the server off-box.
#
# DFLASH=1 swaps MTP for the DFlash2 drafter: it appends --dflash
# --draft-model (DRAFT_MODEL, default incoai/Qwen3.8-27B-DFlash2) and forces
# the MTP --speculative args off — DFlash and MTP are mutually exclusive on
# this recipe. DFLASH_GAMMA overrides the MODEL.toml gamma when set.
#
# A binary built with ATLAS_TARGET_MODEL='*' (build-amd.sh's default) carries
# every strix kernel target, and resolution picks the right one from the
# checkpoint reference — so the same binary serves 3.6 and 3.8.
#
# Defaults below are the validated serving configuration: K=4 MTP speculative
# decode + the default-on DP4A arm (28.3–28.6 tok/s, bfcl-subset 995-row
# 83.02/80.41, run-1789370409958768995). NUM_DRAFTS=0 reproduces the frozen
# non-spec accuracy recipe; the FP8-preservation exports auto-enable only for
# the unsloth checkpoint that needs them.
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${1:-nvidia/Qwen3.8-27B-NVFP4}"
[ $# -gt 0 ] && shift            # anything left in "$@" is passed through to spark
HW="${ATLAS_TARGET_HW:-strix-hip}"
ROCM_HOME="${ATLAS_ROCM_HOME:-/opt/rocm}"
TARGET_DIR="${CARGO_TARGET_DIR:-target}"
BIN="${ATLAS_BIN:-$TARGET_DIR/release/spark}"

# ── Qwen4-35B-A3B: the engine owns the recipe ──────────────────────────────
# A strix-hip binary recognizes Qwen4-35B-A3B NVFP4 and applies its tested
# gfx1151 profile itself (crates/spark-server/src/main_modules/serve_phases/
# qwen4_defaults/strix.rs): MTP K=2, util 0.75, 40960 context, 4096 prefill,
# batch 8, 8 SSM slots at interval 2048, prefix caching, no request timeout,
# checkpoint-preserving BF16 attention/KV/lm_head/router/shared-expert values,
# the ATLAS_* decode levers, and the UNIFIED MoE layout on <96 GiB hosts. The
# boot log prints every value it applied. So for this model
# the script forwards only what YOU set (MAX_SEQ_LEN, MAX_PREFILL_TOKENS,
# GPU_UTIL, MAX_BATCH, SSM_SLOTS, SSM_CKPT_INTERVAL, KV_DTYPE, LM_HEAD,
# NUM_DRAFTS [0 = --no-spec], MTP_DEPTH, DFLASH, DRAFT_MODEL, DFLASH_GAMMA,
# THINKING, WEIGHT_OVERLAY, SPEED, ATTN_PROJ_DTYPE); anything else unset takes
# the engine value,
# and an explicit flag after the model always wins.
IS_QWEN4_35B=0
case "$MODEL:${MODEL_NAME:-}" in
  *Qwen4-35B*|*qwen4-35b*|*Qwen4_35B*|*qwen4_35b*) IS_QWEN4_35B=1 ;;
esac
Q4_ARGS=()
if [ "$IS_QWEN4_35B" = 1 ]; then
  if [ -n "${MTP_DEPTH:-}" ]; then
    export ATLAS_QWEN4EXP_MTP_DEPTH="${ATLAS_QWEN4EXP_MTP_DEPTH:-$MTP_DEPTH}"
    NUM_DRAFTS="${NUM_DRAFTS:-$MTP_DEPTH}"
  fi
  # Default (SPEED=0): the engine's checkpoint-preserving recipe keeps BF16
  # attention, router, shared expert, GDN, mHC, and lm_head; no lossy decode
  # requantization is enabled. SPEED=1 explicitly opts into the lossy decode
  # preset: FP8 lm_head, NVFP4 GDN decode, FP8 mHC, and NVFP4 attention.
  if [ "${SPEED:-0}" = 1 ]; then
    LM_HEAD="${LM_HEAD:-fp8}"
    ATTN_PROJ_DTYPE="${ATTN_PROJ_DTYPE:-nvfp4}"
    export ATLAS_QWEN4EXP_FP8_GDN="${ATLAS_QWEN4EXP_FP8_GDN:-0}"
    export ATLAS_QWEN4EXP_BF16_GDN="${ATLAS_QWEN4EXP_BF16_GDN:-0}"
    export ATLAS_QWEN4EXP_NVFP4_GDN_DECODE="${ATLAS_QWEN4EXP_NVFP4_GDN_DECODE:-1}"
    export ATLAS_QWEN4EXP_FP8_MHC="${ATLAS_QWEN4EXP_FP8_MHC:-1}"
  fi
  # Captured here, before the general defaults below fill these variables in.
  [ -n "${MAX_SEQ_LEN:-}" ] && Q4_ARGS+=(--max-seq-len "$MAX_SEQ_LEN")
  [ -n "${MAX_PREFILL_TOKENS:-}" ] && Q4_ARGS+=(--max-prefill-tokens "$MAX_PREFILL_TOKENS")
  [ -n "${GPU_UTIL:-}" ] && Q4_ARGS+=(--gpu-memory-utilization "$GPU_UTIL")
  [ -n "${KV_DTYPE:-}" ] && Q4_ARGS+=(--kv-cache-dtype "$KV_DTYPE")
  [ -n "${LM_HEAD:-}" ] && Q4_ARGS+=(--lm-head-dtype "$LM_HEAD")
  [ -n "${ATTN_PROJ_DTYPE:-}" ] && Q4_ARGS+=(--attn-proj-dtype "$ATTN_PROJ_DTYPE")
  [ -n "${MAX_BATCH:-}" ] && Q4_ARGS+=(--max-batch-size "$MAX_BATCH")
  [ -n "${SSM_SLOTS:-}" ] && Q4_ARGS+=(--ssm-cache-slots "$SSM_SLOTS")
  [ -n "${SSM_CKPT_INTERVAL:-}" ] && Q4_ARGS+=(--ssm-checkpoint-interval "$SSM_CKPT_INTERVAL")
fi

# ── MiniCPM-V-4.7 defaults ───────────────────────────────────────────────────
# No checkpoint ships MTP weights, so no speculation. One image can take ~2.7K
# tokens, so the generic 4096 context is too short.
IS_MINICPMV=0
case "$MODEL:${MODEL_NAME:-}" in
  *MiniCPM-V-4.7*|*minicpm-v-4.7*) IS_MINICPMV=1 ;;
esac
if [ "$IS_MINICPMV" = 1 ]; then
  NUM_DRAFTS="${NUM_DRAFTS:-0}"
  MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
  GPU_UTIL="${GPU_UTIL:-0.80}"
fi

# ── Muse Glimmer 1.5 defaults ────────────────────────────────────────────────
# Dense NVFP4 text inference. There is no AMD MTP/DFlash path yet, so both
# speculation levers are force-disabled. BF16 KV and the checkpoint-native
# NVFP4 lm_head are the validated portable path.
IS_MUSE_GLIMMER=0
case "$MODEL:${MODEL_NAME:-}" in
  *Muse-Glimmer*|*muse-glimmer*|*muse_glimmer*|*sparkglimmer*) IS_MUSE_GLIMMER=1 ;;
esac
if [ "$IS_MUSE_GLIMMER" = 1 ]; then
  NUM_DRAFTS="${NUM_DRAFTS:-0}"
  DFLASH="${DFLASH:-0}"
  if [ "$NUM_DRAFTS" != 0 ]; then
    echo "Muse Glimmer has no AMD MTP path; ignoring NUM_DRAFTS=$NUM_DRAFTS" >&2
    NUM_DRAFTS=0
  fi
  if [ "$DFLASH" != 0 ]; then
    echo "Muse Glimmer has no AMD DFlash path; ignoring DFLASH=$DFLASH" >&2
    DFLASH=0
  fi
  KV_DTYPE="${KV_DTYPE:-bf16}"
  LM_HEAD="${LM_HEAD:-nvfp4}"
  MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
  MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-2048}"
  GPU_UTIL="${GPU_UTIL:-0.85}"
fi

# ── NemoChonk Nano defaults ──────────────────────────────────────────────────
# Native portable BF16+MXFP4 text inference. There is no AMD MTP/drafter path:
# speculation flags are force-disabled even if a caller exported the generic
# recipe's knobs. BF16 KV and the exact BF16/FP32 LM head are the portable path.
IS_NEMOCHONK=0
case "$MODEL:${MODEL_NAME:-}" in
  *NemoChonk*|*nemochonk*) IS_NEMOCHONK=1 ;;
esac
if [ "$IS_NEMOCHONK" = 1 ]; then
  NUM_DRAFTS="${NUM_DRAFTS:-0}"
  DFLASH="${DFLASH:-0}"
  if [ "$NUM_DRAFTS" != 0 ]; then
    echo "NemoChonk has no AMD MTP path; ignoring NUM_DRAFTS=$NUM_DRAFTS" >&2
    NUM_DRAFTS=0
  fi
  if [ "$DFLASH" != 0 ]; then
    echo "NemoChonk has no AMD DFlash path; ignoring DFLASH=$DFLASH" >&2
    DFLASH=0
  fi
  KV_DTYPE="${KV_DTYPE:-bf16}"
  LM_HEAD="${LM_HEAD:-bf16}"
  MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
  MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-2048}"
  GPU_UTIL="${GPU_UTIL:-0.85}"
fi

# ── gfx1151 runtime shims (each explained in docs §4) ────────────────────────
# Qwen4-35B-A3B skips the exports in this section and the next two: its engine
# profile sets ATLAS_FFN_SMALLM=0, ATLAS_MTP_GATE_REPROBE=64 and
# ATLAS_KV_EXTERNAL_RESERVE_GB=0 itself, and the other three equal the engine
# defaults (W4A16 v1, DP4A on, mid-chunk SSM tail on).
# Small-M FFN GEMMs (M <= 64: DFlash / MTP verify blocks) take the m128 dispatch, which on
# gfx1151 uses the zero-spill AMD-WMMA m128 kernel (and its bit-identical m32 / m64 `_f16a`
# twins on strix-hip, #354/#359/#367) instead of the GB10-tuned BF16 w4a16_gemm_t / _k64
# small-M arm. DevLab runner, 27B DFlash2 C4: 26.1 -> 30.7 tok/s (runs 43649011843 /
# 43649009330). Explicit ATLAS_FFN_SMALLM=1 restores the small-M arm.
if [ "$IS_QWEN4_35B" = 0 ]; then
export ATLAS_FFN_SMALLM="${ATLAS_FFN_SMALLM:-0}"
export ATLAS_W4A16_VARIANT=v1     # BF16-MMA NVFP4 GEMM (SCALE device FP8 encode is broken on gfx1151)
# ATLAS_W4A16_DP4A is ON BY DEFAULT in current source (the int8-DP4A decode
# GEMV arm is accuracy-validated: 995-row bfcl-subset 83.02/80.41, 511/511
# M=1 argmax match vs float). The :- default export keeps the arm on for
# binaries built before the default flip while preserving =0 as the opt-out.
export ATLAS_W4A16_DP4A="${ATLAS_W4A16_DP4A:-1}"
fi
#
# NOT set, though every earlier Strix doc lists it: ATLAS_FORCE_GLOBAL_GDN=1.
# It has ZERO readers in crates/ on current main (only docs/ still mention it).
# It is unnecessary now because the strix kernel tree ships its own
# kernels/strix-hip/qwen3.6-27b/nvfp4/gated_delta_rule.cu as a model-specific
# override, already written for RDNA3.5's 64 KB LDS budget — the thing the
# lever used to force at dispatch time is now the only kernel there is.

# The NVIDIA-only FP8 LDMAB prefill path is compile-time disabled on native HIP;
# gfx1151 uses the scalar FP8 fallback without requiring a runtime flag.

# ── SSM / MTP levers, unchanged from the certified Qwen3.6 recipe ────────────
# Carried forward verbatim: these are what the 3.6 submission was measured
# under, and keeping them identical is what makes the 3.6-vs-3.8 comparison in
# ../40-bench/RESULTS.md apples-to-apples.
if [ "$IS_QWEN4_35B" = 0 ]; then
export ATLAS_SSM_TAIL_MIDCHUNK=1  # capture the mid-chunk SSM tail state
export ATLAS_MTP_GATE_REPROBE=64  # re-probe the MTP accept gate every 64 tokens
fi
#
# Three more from the 3.6 recipe are deliberately dropped — all three are
# no-ops on current main, and two of them make the server print a warning:
#   ATLAS_SSM_TAIL_PROTECT=1   renamed 2026-08-05 to the opt-OUT
#                              ATLAS_DISABLE_SSM_TAIL_PROTECT; the lease is now
#                              on by default, so setting the old name does
#                              nothing and the behaviour is unchanged.
#   ATLAS_MTP_DRAFTER_PREFILL=1 } "OBSOLETE and IGNORED — MTP drafter prefill
#   ATLAS_MTP_CARRY_DRAFTER=1   } and cross-turn carry are ON by default"
#                              (spark_model::model::drafter_context). To turn
#                              them off you now set ATLAS_NO_MTP_DRAFTER_CONTEXT=1.

# ── memory: Strix Halo is a unified-memory part ──────────────────────────────
# The GPU allocates from the same RAM the OS uses. GTT reports 60 GB but the
# kernel will not hand over the last few — the measured allocatable ceiling is
# ~55 GB. These defaults are the FROZEN Qwen3.8-27B-NVFP4 (unsloth) accuracy
# recipe — the configuration the targeted controls, BFCL-70 and the pinned
# ST-995 run under (2026-09-02 fingerprint, see the handoff): 0.88 utilization
# is the largest that leaves non-fragmented headroom for the SSM pool after the
# 43.1 GB pre-KV BF16-preservation load; 4096 context matches the gate draws.
# The actual default is resolved below the DFLASH block — DFlash needs a
# smaller one (see below).
GPU_UTIL="${GPU_UTIL:-}"
# SSM_SLOTS: Marconi snapshot slots (the engine raises the count to cover MAX_SEQ_LEN). 0 DISABLES the pool,
# and a hybrid model (27B, Flash-Next: GDN layers) can then never restore a cached prefix: every prefix-cache hit
# is dropped ("Prefix cache hit: N tokens but no SSM snapshot -- recomputing all KV"). Default 8 (2026-11-01):
#   Flash-Next, framework f165/f168 (1 user, MTP): TTFT after 8k of context 10.0 -> 3.15 s, after 16k 21.3 -> 5.8 s
#   27B, strix s177 (1 user, MTP): TTFT after 8k 35.3 -> 9.25 s, after 16k 68.7 -> 10.5 s
# at the cost of a cold prompt (Flash-Next 2k: 1.82 -> 2.34 s; 27B 2k: 5.7 -> 6.6 s). Agentic leg with it on:
# 45/50 (f167; earlier slots-8 gates 46-48/50). SSM_SLOTS=0 restores the old behaviour.
SSM_SLOTS="${SSM_SLOTS:-8}"
# SSM_CKPT_INTERVAL: tokens between Marconi snapshots; default 16 (=256
# tok/snapshot, the certified warm-prefill recipe). The engine raises
# --ssm-cache-slots to cover MAX_SEQ_LEN at that granularity, so at 24K ctx
# the default costs 104 slots × 151 MB — set e.g. 128 (2048 tok/snapshot →
# 20 slots, 3 GB) for long-context serving with the DFlash2 drafter resident.
SSM_CKPT_INTERVAL="${SSM_CKPT_INTERVAL:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
# Qwen3.8 tool schemas routinely exceed 2K tokens. The corrected BC=32 paged-
# prefill kernel preserves all query rows across chunks, so the 0.99 GB arena
# can stay at 2048 while long prompts retain single-chunk numerical behavior.
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-2048}"
# 0 selects self-relative accounting (baseline free minus Atlas allocations),
# which measured the unified-memory pool correctly on both Linux and Windows.
[ "$IS_QWEN4_35B" = 1 ] || export ATLAS_KV_EXTERNAL_RESERVE_GB="${ATLAS_KV_EXTERNAL_RESERVE_GB:-0}"

# ── per-row FP8 preservation (required ONLY for the unsloth checkpoint) ──────
# The unsloth checkpoint stores attention, GDN, lm_head and the final eight FFN
# layers as per-row-FP8 inside an NVFP4 net; the block-scaled w8a16 kernels
# cannot consume [N,1] row scales, so these flags dequant once to BF16. They
# are NOT no-ops elsewhere: on checkpoints without FP8 projections (the
# NVIDIA MIXED_PRECISION checkpoint included) the forced dequant path faults
# the first prefill kernel — observed on gfx1151 as a gfxhub page fault /
# hipErrorIllegalAddress at "Chunked prefill start". Auto-enabled for unsloth
# checkpoints; FP8_DEQUANT=1 forces on for a local unsloth snapshot path,
# FP8_DEQUANT=0 forces off.
case "${FP8_DEQUANT:-auto}:$MODEL" in
  1:*|auto:*unsloth*)
    export ATLAS_FP8_DEQUANT_ATTN_TO_BF16=1
    export ATLAS_FP8_DEQUANT_FFN_TO_BF16=1
    export ATLAS_GDN_BF16_WEIGHTS=1
    ;;
esac
# Never let a host environment silently re-enable the quarantined tc kernel.
unset ATLAS_FFN_BF16_PREFILL_TC

if [ "$HW" = "strix-hip" ]; then
  # The HIP shims (libcuda/libcudart/libcublasLt) are built into atlas-kernels'
  # OUT_DIR; the loader needs them plus the selected ROCm runtime. Pick the
  # newest build dir that actually CONTAINS the shim — a plain `ls -dt | head`
  # can return a stale/stub out/ that predates the shim build.
  SHIM=""
  for d in $(ls -dt "$TARGET_DIR"/release/build/atlas-kernels-*/out 2>/dev/null); do
    if ls "$d"/libcuda.so* >/dev/null 2>&1; then SHIM="$d"; break; fi
  done
  export PATH="$ROCM_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="${SHIM:-}:$ROCM_HOME/lib:${LD_LIBRARY_PATH:-}"
else
  if [ -z "${SCALE_HOME:-}" ]; then
    for cand in $(ls -d "$HOME"/scale*/scale-*-Linux /opt/scale/scale-*-Linux /opt/scale 2>/dev/null | sort -r); do
      if [ -f "$cand/bin/scaleenv" ] && [ -d "$cand/targets/gfx1151" ]; then
        SCALE_HOME="$cand"
        break
      fi
    done
    : "${SCALE_HOME:=$HOME/scale171/scale-1.7.1-Linux}"
  fi
  # SCALE libs FIRST so /opt/rocm cannot shadow SCALE's bundled HSA runtime:
  export LD_LIBRARY_PATH="$SCALE_HOME/targets/gfx1151/lib:$SCALE_HOME/lib"
  export PATH="$SCALE_HOME/targets/gfx1151/bin:$PATH"
fi

# The gfx1151 kernel set is 94 modules where gb10's is 167, so 92 dispatch sites
# resolve to a fallback and main's kernel audit (#388) refuses to serve without
# this flag. Those fallbacks are PRE-EXISTING — the audit landed on main after
# the Strix branch forked, so the certified 3.6 submission was produced under
# exactly the same ones. See ../30-verify/KERNEL_AUDIT.md before quoting any
# Strix perf number as final.
# Qwen4-35B-A3B resolves every lookup on strix-hip, so it serves under the
# strict audit: empty ALLOW_FALLBACKS keeps the boot refusing a new
# unresolved lookup. Every other model keeps the escape hatch above.
ALLOW_FALLBACKS=(--dangerously-allow-unresolved-kernel-lookups)
{ [ "$IS_QWEN4_35B" = 1 ] || [ "$IS_MINICPMV" = 1 ] || [ "$IS_MUSE_GLIMMER" = 1 ] || [ "$IS_NEMOCHONK" = 1 ]; } && ALLOW_FALLBACKS=()

# --model-name only matters when MODEL is a local snapshot path and you want the
# API to report the canonical repo id (as the benchmark configs expect).
NAME_ARG=(); [ -n "${MODEL_NAME:-}" ] && NAME_ARG=(--model-name "$MODEL_NAME")

# MTP speculation is ON by default at K=4 (num_drafts=3) — the measured
# decode configuration (28.3-28.6 tok/s on gfx1151, bfcl-subset 83.02/80.41,
# run-1789370409958768995). num_drafts=3 is also the MODEL.toml
# default_num_drafts; we pass it explicitly so NUM_DRAFTS stays a knob.
# NUM_DRAFTS=0 reproduces the frozen non-spec accuracy recipe. mtp-quantization
# bf16 and mtp-vocab 100000 are the engine defaults already.
# Qwen4-35B-A3B: the engine turns on MTP itself (num_drafts 1 from its
# MODEL.toml), so only an explicit NUM_DRAFTS is forwarded; 0 is --no-spec.
SPEC_ARGS=()
if [ "$IS_QWEN4_35B" = 1 ]; then
  if [ -n "${NUM_DRAFTS:-}" ]; then
    if [ "$NUM_DRAFTS" -gt 0 ]; then
      SPEC_ARGS=(--speculative --num-drafts "$NUM_DRAFTS")
    else
      SPEC_ARGS=(--no-spec)
    fi
  fi
elif [ "${NUM_DRAFTS:-3}" -gt 0 ]; then
  SPEC_ARGS=(--speculative --num-drafts "${NUM_DRAFTS:-3}")
fi
# THINKING=off pins the engine kill switch (--disable-thinking) for every
# request; THINKING=on sets the SERVER default to thinking-enabled
# (--default-chat-template-kwargs) while clients can still turn it off per
# request. Unset/empty = unchanged.
THINK_ARGS=()
case "${THINKING:-}" in
  off) THINK_ARGS=(--disable-thinking) ;;
  on)  THINK_ARGS=(--default-chat-template-kwargs '{"enable_thinking":true}') ;;
  "")  ;;
  *)   echo "THINKING must be off|on, got '${THINKING}'" >&2; exit 2 ;;
esac
# DFlash and MTP --speculative are mutually exclusive on this recipe:
# DFLASH=1 wins and forces the MTP args off.
DFLASH_ARGS=()
if [ "${DFLASH:-0}" = "1" ]; then
  SPEC_ARGS=()
  DFLASH_ARGS=(--dflash)
  if [ "$IS_QWEN4_35B" = 1 ]; then
    # MODEL.toml [dflash] auto-resolves the drafter
    # (RadixArk/Qwen4-35B-A3B-Dflash2), gamma and window_size, and the
    # engine profile sets the DFlash2 ATLAS_DFLASH_* levers (Option B
    # included) — pass --draft-model only for an explicit DRAFT_MODEL.
    [ -n "${DRAFT_MODEL:-}" ] && DFLASH_ARGS+=(--draft-model "$DRAFT_MODEL")
  else
    DFLASH_ARGS+=(--draft-model "${DRAFT_MODEL:-incoai/Qwen3.8-27B-DFlash2}")
  fi
  [ -n "${DFLASH_GAMMA:-}" ] && DFLASH_ARGS+=(--dflash-gamma "$DFLASH_GAMMA")
  # Default to the paged Option-B drafter path: the legacy propose
  # re-projects every accumulated ctx slot each step (measured ~1.0 s/step
  # propose at gamma=8 on gfx1151, dflash-h128-20260915T1546Z); Option B is
  # incremental, and head_dim-aware sink kernels make its acceptance match
  # legacy. ATLAS_DFLASH_OPTION_B=0 restores the legacy path.
  [ "$IS_QWEN4_35B" = 1 ] || export ATLAS_DFLASH_OPTION_B="${ATLAS_DFLASH_OPTION_B:-1}"
fi
# GPU_UTIL default: 0.88 plain / 0.80 under DFlash. The KV budget is computed
# before the ~5 GB drafter (weights + KV pool + scratch) allocates, so at 0.88
# the DFlash2 serve OOM'd on gfx1151 (cuMemAlloc status 2, 4.2 GB free at a
# 635 MB request, 2026-09-15); 0.80 leaves the headroom the drafter needs.
GPU_UTIL="${GPU_UTIL:-$([ "${DFLASH:-0}" = 1 ] && echo 0.80 || echo 0.88)}"

GFX=$("$ROCM_HOME/bin/rocminfo" 2>/dev/null | sed -n 's/.*\(gfx[0-9][0-9]*\).*/\1/p' | head -1)
echo "serving $MODEL on ${GFX:-AMD} via $HW"
# --disable-tool-grammar and --disable-thinking were the bench-determinism
# pins of the frozen accuracy recipe; for serving, tool grammar stays on
# (engine default) and thinking stays requestable — MODEL.toml's
# thinking_default is unset (off), and a per-request enable_thinking still
# wins. The 2.55h soak ran a 52%-thinking mix clean.
# --lm-head-dtype nvfp4 (every model except Qwen4-35B-A3B) is the NVIDIA
# Qwen3.8-27B checkpoint's measured decode lever (+~35% on the vocab
# projection; its head is NVFP4-packed — `default` would resolve to the same
# thing, kept explicit so LM_HEAD stays a knob). For the unsloth checkpoint use
# LM_HEAD=bf16 — its lm_head ships per-row FP8 and the frozen accuracy recipe
# preserves it to BF16. Qwen4-35B-A3B gets BF16 from the engine profile (fp8
# with SPEED=1), and the flag is passed only when LM_HEAD is set.
# Flash-Next's FP8 GDN decode copy (the gfx1151 default since #275) costs
# ~1.9 GB on top of the BF16 projections kept for prefill. At MAX_BATCH 1 that
# is +17% decode for nothing; at MAX_BATCH 8 it left 0.1 GB of KV on a 96 GB
# GPU and C4/C8 requests ran one at a time (framework f114). So above batch 1
# the recipe keeps BF16 unless ATLAS_QWEN4EXP_FP8_GDN is set explicitly.
# (Qwen4-35B-A3B: the engine profile sets its own batch levers.)
if [ "$IS_QWEN4_35B" = 0 ] && [ "${MAX_BATCH:-1}" -gt 1 ]; then
  export ATLAS_QWEN4EXP_FP8_GDN="${ATLAS_QWEN4EXP_FP8_GDN:-0}"
  # The qwen4_exp exact batching lane is what batches a Flash-Next multi-sequence
  # decode step on gfx1151 (without it the mHC multi-seq paths run the MoE a row at
  # a time). Framework f128/f132: C4 15.3 -> 24.3, C8 15.1 -> 27.9 tok/s (AR), C4
  # 15.2 -> 25.6, C8 15.0 -> 27.3 (MTP). It also takes over the single-sequence MTP
  # verify, which costs a lone request ~15% (f132: C1 MTP 20.6 -> 17.5), so the
  # recipe turns it on only for multi-request serving. Explicit values win.
  export ATLAS_QWEN4EXP_BATCH_FAST="${ATLAS_QWEN4EXP_BATCH_FAST:-1}"
  # On top of the lane, the per-row MoE top-k / blend and the GDN decode chain as one launch per
  # layer (qwen4exp_gdn_decode_fused_rows: the strix-hip port of the gb10 cluster kernel). Framework
  # f160 (Flash-Next, AR, x2): C4 34.0 -> 35.9, C8 38.2 -> 40.0 tok/s; solo text identical 8/8.
  export ATLAS_QWEN4EXP_BATCH_SMALL="${ATLAS_QWEN4EXP_BATCH_SMALL:-1}"
fi
# 27B above batch 1: the batched GDN recurrence (one launch for all sequences instead of one
# per sequence per layer). Framework f338 (main, C8, 6 rounds): 59.2 -> 60.3 tok/s agg, every
# round; runner C8 greedy shas identical (44084609986 vs 44084614601). Neutral on main-324
# (s212d, C8 ~33); it pays now that the rest of the step is faster.
SSM_BATCH_ARGS=()
case "$MODEL" in *27B*|*27b*) [ "${MAX_BATCH:-1}" -gt 1 ] && SSM_BATCH_ARGS=(--ssm-batched-recurrent) ;; esac
OVERLAY_ARGS=()
[ -n "${WEIGHT_OVERLAY:-}" ] && OVERLAY_ARGS=(--weight-overlay "$WEIGHT_OVERLAY")
# Qwen4-35B-A3B passes only the sizing flags the user set (Q4_ARGS); every
# other model passes the full set with the defaults resolved above.
if [ "$IS_QWEN4_35B" = 1 ]; then
  SIZE_ARGS=(${Q4_ARGS[@]+"${Q4_ARGS[@]}"})
  SSM_ARGS=()
else
  SIZE_ARGS=(--max-seq-len "$MAX_SEQ_LEN"
    --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    --gpu-memory-utilization "$GPU_UTIL"
    --kv-cache-dtype "${KV_DTYPE:-bf16}" --lm-head-dtype "${LM_HEAD:-nvfp4}" --max-batch-size "${MAX_BATCH:-1}")
  SSM_ARGS=(--ssm-cache-slots "$SSM_SLOTS" --ssm-checkpoint-interval "$SSM_CKPT_INTERVAL")
  # Muse is dense attention-only; NemoChonk owns its GDP recurrent state
  # natively. Neither uses the generic Marconi SSM snapshot pool.
  if [ "$IS_MUSE_GLIMMER" = 1 ] || [ "$IS_NEMOCHONK" = 1 ]; then SSM_ARGS=(); fi
fi
exec "$BIN" serve "$MODEL" "${NAME_ARG[@]}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8081}" \
  ${SIZE_ARGS[@]+"${SIZE_ARGS[@]}"} \
  "${SPEC_ARGS[@]}" "${DFLASH_ARGS[@]}" "${THINK_ARGS[@]}" "${SSM_BATCH_ARGS[@]}" "${OVERLAY_ARGS[@]}" \
  ${SSM_ARGS[@]+"${SSM_ARGS[@]}"} \
  ${ALLOW_FALLBACKS[@]+"${ALLOW_FALLBACKS[@]}"} \
  "$@"
