<!-- SPDX-License-Identifier: AGPL-3.0-only -->

# Porting Atlas to Intel Arc Pro B70 (oneAPI / Xe2)

Design and bring-up guide for adding an Intel oneAPI (`bmg-g31` / Xe2) backend to Atlas, built directly on the lessons from our AMD Strix Halo (`strix-hip`, SCALE 1.8.0, MLPerf ST-995) and Apple Metal (`metal`) ports.

For agent workflows, see [`.claude/skills/backend-porting/SKILL.md`](../../.claude/skills/backend-porting/SKILL.md) (mirrored under `.agents/skills/backend-porting/`).

---

## Why Intel Arc Pro B70 Fits Atlas

| Spec | DGX Spark (GB10) | Strix Halo (`gfx1151`) | **Arc Pro B70 (`bmg-g31`)** |
|---|---|---|---|
| Compute | 48 SMs | 40 CUs (RDNA 3.5) | **32 Xe2 cores (256 XVEs)** |
| Memory | 128 GB unified | 64 GB unified | **32 GB GDDR6 ECC** |
| Bandwidth | 273 GB/s | ~256 GB/s | **608 GB/s** |
| Matrix Engine | Tensor Cores (`mma.sync`) | WMMA (`v_wmma` + `v_dot4`) | **XMX / DPAS (`joint_matrix`)** |
| Runtime | CUDA 13 | ROCm / HIP (Linux + Win) | **oneAPI SYCL + Level Zero** |

At **608 GB/s** (2.2× GB10 and 2.4× Strix Halo), a single B70 has a theoretical serial decode ceiling of ~38 tok/s on a dense 16 GB 4-bit model and massive headroom for sparse MoE models (e.g., Qwen4-35B-A3B NVFP4) that fit inside 32 GB VRAM.

---

## Lessons Carried Over From ROCm / SCALE / Metal

1. **Do not fork the entire CUDA kernel tree.** `strix-hip` symlinks 89/127 files straight from `kernels/gb10/common/` behind compat headers + `libcuda_hip_shim.cpp` (33 CUDA driver symbols) and only maintains ~38 AMD-specific files. On Intel, **Spectral Compute SCALE does not support Intel GPUs in production** (AMD + NVIDIA only in SCALE 1.8), so use **Intel `dpct` (SYCLomatic)** for the mechanical 80% of scalar/elementwise kernels and keep hand-written Xe2 kernels strictly for the hot 20%.
2. **Auto-translated GEMMs will not hit roofline.** On SCALE 1.8.0, unmodified CUDA tensor-core GEMMs spilled 1.4–3.0 KiB/thread (`178 s` TTFT → `5.5 s` once routed to hand-written AMD-WMMA in PRs #436–#438). Plan upfront for native Xe2 **XMX/DPAS (`joint_matrix` / `sycl-tla`)** prefill GEMMs and **subgroup-16 W4A16/DP4A** decode GEMVs (mirroring [`STRIX_DP4A_DECODE.md`](STRIX_DP4A_DECODE.md)).
3. **Keep `spark-model` model-agnostic.** Reuse Atlas's existing `Vendor::Intel` enum (`crates/atlas-core/src/compute.rs`), `ComputeTarget` trait (`crates/atlas-kernels/build_target.rs`), and `GpuBackend` trait (`crates/spark-runtime/src/gpu.rs`, modeled on [`docs/METAL_BACKEND.md`](../METAL_BACKEND.md)).
4. **Hard quality & measurement gates from day 1:**
   - Per-kernel FP32 CPU-reference parity (`≤ 2 BF16 ULPs`).
   - Deterministic temp=0 coherence (14/14), KL-faithfulness (`kl_mean ≤ 1e-4`), and MLPerf ST-995 (`spark benchmark run bfcl-subset`, 62/10/10, n=995, seed 42, temp 0).
   - Full run fingerprints and `n ≥ 3` repeats per `.claude/skills/measurement-discipline/SKILL.md`.

---

## Recommended Technical Stack

- **Kernel language:** **SYCL (`icpx` + `dpct`)** — translates Atlas's C++17 `.cu` kernels mechanically, aligns with Intel's own AI stack (`vllm-xpu-kernels`, `sycl-tla`, `oneMKL`, `llama.cpp` `ggml-sycl`), and transfers forward to Xe3 (Panther Lake).
- **Runtime & dispatch:** **Level Zero underneath** (`libze_loader` + `ocloc` AOT for `bmg-g31`), starting with a thin C-ABI SYCL wrapper + `oneMKL` for fast bring-up, then switching the hot path to **in-order immediate command lists + SYCL Graphs (`ext_oneapi_graph` → Level Zero Mutable Command Lists)** for 1–3 µs launch latency.
- **Key Xe2 porting constraints:**
  - Pin the discrete B70 with `ONEAPI_DEVICE_SELECTOR=level_zero:1` (never let `GPU` default to the iGPU).
  - Replace hardcoded `warpSize == 32` / `0xffffffff` masks with `sycl::sub_group` and `[[intel::reqd_sub_group_size(16)]]`.
  - SYCL `joint_matrix` (XMX/DPAS) has **no software fallback** — verify tile shapes/SLM layout on `bmg-g31` in standalone microtests first.
  - Disable PCIe runtime autosuspend on `0x8086:0xe223` (`/etc/udev/rules.d/99-intel-b70-power.rules`, `power/control="on"`) to prevent Linux `xe` resume deadlocks.

---

## Bring-Up Milestones

1. **Phase 0 (Toolchain & Baseline):** Install `intel-ocloc`, `intel-oneapi-compiler-dpcpp-cpp`, `intel-oneapi-dpcpp-ct`, `intel-oneapi-mkl-devel`; verify `sycl-ls` sees Arc Pro B70; record fingerprinted `llama.cpp` (`-DGGML_SYCL=ON`) baseline.
2. **Phase 1 (Seam):** Add `kernels/intel-b70/HARDWARE.toml`, `IntelTarget` in `build_target.rs`, and `intel_backend` in `spark-runtime` (zero `libcuda`/`libnccl`); pass `bf16_add` + `rms_norm` at `≤ 2 BF16 ULPs`.
3. **Phase 2 (Core Ops + 1 Layer):** `dpct`-port core non-GEMM ops + `oneMKL` BF16 projections; pass a single full Transformer block on real weights vs CPU/GB10 reference.
4. **Phase 3 (E2E Coherent Model):** Serve a full checkpoint on the B70; pass 14/14 coherence + KL gate; capture `onetrace` kernel breakdown.
5. **Phase 4 (Roofline Waves):** One PR per wave targeting top `onetrace` hotspots (XMX/DPAS prefill GEMM, subgroup-16 W4A16/DP4A decode GEMV, Flash/PagedAttention, SYCL Graphs), gated on `n ≥ 3` A/B + KL neutrality.
