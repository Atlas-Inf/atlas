---
name: backend-porting
description: Atlas's repeatable CUDA → new hardware backend porting playbook, distilled from production ROCm/HIP (`strix-hip`), Spectral Compute SCALE (`strix`), and Apple Metal (`metal`) ports (PRs #319–#526 and MLPerf ST-995). Use whenever bringing Atlas to a new GPU vendor or architecture (starting with Intel oneAPI / Arc Pro B70 Xe2, Xe3, or future accelerators), converting CUDA `.cu` kernels, wiring `ComputeTarget` and `GpuBackend`, or planning profiler-driven optimization waves.
argument-hint: <bringup | kernel-port | verify | roofline> [vendor]
allowed-tools: Bash, Read, Write, Grep, Glob, Edit
---

# /backend-porting — Atlas CUDA → New Hardware Playbook

A reusable, vendor-transferable procedure for bringing Atlas (`kernels/gb10/common/*.cu`) onto a new GPU architecture without breaking GB10/AMD/Metal or drowning in maintenance churn.

Every rule here comes from empirical lessons earned across weeks of AMD Strix Halo (`strix-hip` Waves 1–32, SCALE 1.8.0 PRs #436–#438, MLPerf ST-995) and Apple Metal bring-up.

- **AMD ROCm / SCALE empirical record:** [`references/rocm-lessons.md`](references/rocm-lessons.md)
- **Intel oneAPI / Arc Pro B70 (Xe2 / BMG-G31) target guide:** [`references/intel-oneapi-b70.md`](references/intel-oneapi-b70.md)
- **Performance claim rules (mandatory for every number):** [`../measurement-discipline/SKILL.md`](../measurement-discipline/SKILL.md)

---

## Core Doctrine (Learned the Hard Way on ROCm & SCALE)

1. **Never fork all 160+ `.cu` files by hand.** Atlas ships new models and kernel families (GDN, mHC, DFlash2, QSA, TurboQuant) weekly. Keep scalar/elementwise kernels mechanically translated or symlinked/shimmed (`strix-hip` symlinks 89/127 files straight from `gb10/common/`), and maintain hand-written overrides **only** for the ~15–30 hot math/attention kernels.
2. **Auto-compilation gets you to *coherent*, never to *roofline*.** Even SCALE 1.8.0 compiling unmodified CUDA cleanly spilled 1.4–3.0 KiB/thread on tensor-core GEMMs (`178 s` TTFT → `5.5 s` once routed to native AMD-WMMA). Separate **Bring-Up (correctness)** from **Roofline Waves (hardware matrix intrinsics)**.
3. **Preserve `spark-model` across models.** The reason `strix-hip` tracks every flagship model within days while `metal` covers one model is runtime transparency: either bridge the 33-symbol driver ABI (`libcuda_hip_shim.cpp` style) or emit an argument-size descriptor table so `GpuBackend::launch` works across all model families without per-model rewrites.
4. **Gate math before speed, and profile before optimizing.** Never guess bottlenecks. Every kernel starts with an FP32 CPU-reference test (`≤ 2 BF16 ULPs`); every E2E model passes deterministic temp=0 coherence + KL-faithfulness + `bfcl-subset` ST-995 before optimization waves begin; every wave targets a top-3 profiler hotspot (`rocprofv3`, `scaleprof`, `nsys`, `onetrace`).
5. **Respect Atlas governance on every PR:**
   - Linear PR stack (one focused change per PR; never fold unrelated waves).
   - Every `.rs` file ≤ 500 LoC (`docs/adr/0005-500-loc-file-cap.md`).
   - Line-1 SPDX header (`// SPDX-License-Identifier: AGPL-3.0-only`) on all source files; `bash scripts/check-license-headers.sh`, `cargo fmt --all -- --check`, `clippy`, `typos`.
   - Zero regressions on existing targets (`gb10`, `strix-hip`, `metal`).

---

## The 5-Phase Porting Pipeline

Each phase has a hard exit gate. Do not start Phase N+1 until Phase N's gate passes with recorded receipts.

### Phase 0 — Hardware, Driver & Baseline Receipts
1. Pin the exact target GPU device explicitly (e.g., `ONEAPI_DEVICE_SELECTOR=level_zero:1` on multi-GPU/iGPU+dGPU hosts so you never benchmark the integrated GPU by accident).
2. Stabilize GPU power management and verify clean `dmesg` (no driver timeouts/oopses; disable PCIe runtime autosuspend if the kernel driver has resume bugs).
3. Install and pin the vendor compiler, translator, BLAS, and profiler (`icpx`/`dpct`/`oneMKL`/`ocloc` for Intel; ROCm/`hipcc`/`hipBLASLt` for AMD).
4. Record a fingerprinted baseline of the leading existing engine on the same box (`llama.cpp` or `vLLM`) per `/measurement-discipline` so you have an honest roofline target.

### Phase 1 — Build & Runtime Seam (Vertical Slice)
Wire Atlas's two built-in hardware seams without touching `spark-model`:
1. **Build seam (`crates/atlas-core/src/compute.rs` + `crates/atlas-kernels/build_target.rs`):**
   - Add `kernels/<hw>/HARDWARE.toml` (`vendor`, `arch`, `memory_bandwidth_gbps`, `memory_gb`).
   - Implement `ComputeTarget` in `build_target.rs` (compile kernels offline to native/IR binary blobs, embed via `include_bytes!()`, report `compiler_id()` for build-provenance hashing).
2. **Runtime seam (`crates/spark-runtime/src/gpu.rs`):**
   - Implement `GpuBackend` (`alloc`, `free`, `copy_h2d/d2h/d2d`, `launch`/`launch_typed`, streams, events) + vendor BLAS (`oneMKL` / `hipBLASLt`) for bring-up GEMMs.
   - Verify binary links zero `libcuda`/`libnccl` when built with `--no-default-features --features <vendor>`.
3. **Exit gate:** `bf16_add` and `rms_norm` execute on the real target GPU and match an FP32 CPU reference within `≤ 2 BF16 ULPs`.

### Phase 2 — Mechanical Op Port & Single-Block Parity
1. Translate the core ~15–20 non-GEMM ops from `kernels/gb10/common/` using the vendor's mechanical path (compat headers on HIP; `dpct` / SYCLomatic on Intel; handwritten minimal set on Metal):
   - `embed_lookup`, `rms_norm`, `rope_apply`, `silu_gate`, `sigmoid_gate`, `bf16_add`, `kv_cache_append`, `argmax_bf16`, `softmax_topp`, `moe_permute`, `dequant_nvfp4_bf16`, `causal_conv1d`, `selective_scan`.
2. **Audit every warp/subgroup assumption:** Replace hardcoded `warpSize == 32`, `0xffffffff` ballot masks, and implicit warp-synchronous assumptions with explicit subgroup primitives (`sycl::sub_group`, wave32/64 guards).
3. Use vendor BLAS (`oneMKL` / `hipBLASLt`) for all dense projections initially.
4. **Exit gate:** Every ported op passes `≤ 2 BF16 ULP` CPU-reference parity, and a **single full Transformer block** (norm → QKV → RoPE → KV append → attention → o_proj → FFN → residual) on real checkpoint weights matches the CPU/GB10 reference.

### Phase 3 — First Coherent End-to-End Model & Quality Gate
1. Boot a real checkpoint that fits comfortably inside VRAM (e.g., 4B–35B-A3B NVFP4).
2. Run the full quality gate (deterministic `temperature = 0`):
   - **Coherence:** 14/14 prompts coherent.
   - **KL faithfulness:** `tok_agree ≈ 1.0`, `kl_mean ≤ 1e-4` against the GB10/CPU reference fingerprint.
   - **Tool calling / MLPerf ST leg:** Keep XGrammar enabled (`spark benchmark run bfcl-subset --url ...` — 62/10/10, n=995, seed 42, temp 0, no overrides; see `AGENTS.md`).
3. Capture a full kernel-time profile (`rocprofv3` / `onetrace` / `nsys`) for both cold prefill and single/batched decode.
4. **Exit gate:** Coherent E2E output + KL gate green + ranked top-5 kernel profile committed as the Phase 4 target list.

### Phase 4 — Profiler-Driven Roofline Waves
Optimize **only** the top profiler hotspots, one focused PR per wave:
1. **Prefill GEMM & Attention:** Replace generic/spilling GEMMs with hardware matrix-engine tiles (AMD `WMMA`, Intel Xe2 `XMX/DPAS` via `joint_matrix` / `sycl-tla` / ESIMD) with **0 register spills** and compact shared/local memory (`≤ 32 KB` LDS/SLM discipline).
2. **Decode GEMV (Bandwidth-Bound):** Fuse weight dequantization (W4A16 / W4A8 integer `DP4A` with hoisted activation quant — see `docs/porting/STRIX_DP4A_DECODE.md`), vectorize loads, use nontemporal weight loads, and avoid intermediate materialization.
3. **Host Dispatch Overhead:** Enable graph/command-list replay (CUDA Graphs, HIP Graphs, SYCL Graphs / Level Zero Mutable Command Lists) once kernel math is near bandwidth roofline.
4. **Speculative Decode (MTP / DFlash2):** Verify engagement (`ATLAS_MTP_ACCEPT_DEBUG=1`) and remember speculative dispatch is gated off inside `<think>` (measure both thinking-off headline and thinking-on serial floor separately).
5. **Per-wave exit gate:** Fresh-checkout build, `n ≥ 3` fingerprinted A/B speedup per `/measurement-discipline`, bit-identical or KL-neutral output, zero driver errors, CI workspace jobs green.
