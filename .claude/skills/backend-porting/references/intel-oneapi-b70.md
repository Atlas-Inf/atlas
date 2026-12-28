# Intel oneAPI / Arc Pro B70 (Xe2 / BMG-G31) Porting Reference

Target-specific guide for applying `/backend-porting` to **Intel Arc Pro B70** (`0x8086:0xe223`, Battlemage Xe2 / `bmg-g31`) and future Xe2/Xe3 Intel GPUs.

---

## 1. Hardware Profile & Roofline

| Attribute | Intel Arc Pro B70 (`bmg-g31`) | Comparison vs GB10 / Strix Halo |
|---|---|---|
| **Architecture** | Xe2-HPG (Battlemage, `bmg-g31`) | 32 Xe2 cores (256 XVEs / EUs) |
| **VRAM** | **32 GB GDDR6 ECC** (32.5 GB reported) | Dedicated VRAM (vs unified 128 GB GB10 / 64 GB Strix) |
| **Memory Bandwidth** | **608 GB/s** | **2.2× GB10** (273 GB/s), **2.4× Strix Halo** (256 GB/s) |
| **Decode Roofline (dense 16 GB 4-bit)** | **~38 tok/s** serial (`608 ÷ 16`) | Huge decode headroom for 4B–35B-A3B MoE (≤ 24 GB active) |
| **Matrix Engine** | **XMX / DPAS** (BF16, FP16, INT8, TF32) | Intel equivalent of CUDA `mma.sync` / AMD `WMMA` |
| **Subgroup Size** | **16 or 32** (Xe2 prefers **16** for XMX) | **Differs from CUDA fixed warp=32** |
| **Low-level Runtime** | **Level Zero (`libze_loader` 1.32+)** | Linux `xe` DRM driver |

> **Multi-GPU Selection Trap (iGPU + dGPU hosts):** On Lunar Lake / Panther Lake hosts with an attached B70, `GPU` / `level_zero:0` resolves to the **integrated GPU**, NOT the B70. Always pin `ONEAPI_DEVICE_SELECTOR=level_zero:1` (or verify `FULL_DEVICE_NAME` contains `Arc(TM) Pro B70` from `sycl-ls`).

---

## 2. Conversion Tooling Decision Matrix (2026)

| Tool / Path | Role | Verdict for Atlas on B70 |
|---|---|---|
| **Intel oneAPI DPC++ (`icpx`) + `dpct` (SYCLomatic)** | Official C++/SYCL compiler + CUDA→SYCL source translator | **Primary path.** Mechanically ports scalar/elementwise `.cu` kernels with C++17 templates, `bf16`, and `fp8`; shares ecosystem with Xe2/Xe3. |
| **oneMKL (`intel-oneapi-mkl-devel`)** | Intel's `cuBLASLt` equivalent | **Use for Phase 1–3 bring-up** (BF16/FP16 GEMM) before replacing hot shapes with custom W4A16/FP4 XMX kernels. |
| **Level Zero (`libze_loader`) + `ocloc` AOT (`bmg-g31`)** | Bare-metal driver + offline binary compiler + Mutable Command Lists | **Use for low-latency dispatch & graph replay** (via SYCL in-order immediate command lists + `ext_oneapi_graph`, or direct `libze_loader` with SYCL interop). |
| **`vllm-xpu-kernels` & `sycl-tla` (Codeplay/Intel)** | Production SYCL LLM kernels targeting Battlemage `bmg` | **Primary reference** for Xe2 XMX FlashAttention, PagedAttention, and W4A16/FP8/MXFP4 GEMM tiles. |
| **`llama.cpp` (`-DGGML_SYCL=ON`)** | Lightweight SYCL + Level Zero GGUF engine | **Primary benchmark baseline** on B70 + reference for W4A16 dequant & subgroup-16 reductions. |
| **Intel XeTLA (`intel/xetla`)** | Header-only ESIMD tile library (CUTLASS equivalent) | Reference if SYCL `joint_matrix` hits compiler limits on fused XMX kernels. |
| **Spectral Compute SCALE** | Drop-in CUDA compiler | **Not available for Intel** in production (SCALE 1.8 targets AMD + NVIDIA only). |
| **chipStar (CHIP-SPV)** | Experimental HIP/CUDA → SPIR-V over Level Zero | Prototype curiosity only; cannot lower WMMA/`mma.sync` to Xe2 XMX/DPAS. |
| **ZLUDA** | PTX translation layer | Not production-ready for Intel Xe2 LLM inference. Skip. |

---

## 3. Long-Run Architecture Choice for Atlas

**Recommended stack: SYCL kernels (`icpx` + `dpct` + `sycl-tla` patterns) + Level Zero immediate command lists & SYCL Graphs (`ext_oneapi_graph`) underneath.**

- **Why SYCL beats raw OpenCL C long run:** Atlas merges new `.cu` kernels weekly. `dpct` handles CUDA C++17 templates/headers mechanically into SYCL, whereas raw OpenCL C requires manual rewrites and makes Xe2 XMX/DPAS painful.
- **Why Level Zero / SYCL Graphs underneath:** At 100+ tok/s MoE decode (~300–500 launches/token), standard `sycl::queue::submit()` overhead (~5–20 µs) adds up. In-order immediate command lists + `ext_oneapi_graph` (lowering to Level Zero Mutable Command Lists, Intel's CUDA Graphs equivalent) cut dispatch overhead to ~1–3 µs while preserving SYCL maintainability and `oneMKL` interop.
- **Existing Atlas seams already ready:**
  - `Vendor::Intel` is already defined in `crates/atlas-core/src/compute.rs` (`"intel" | "oneapi" | "sycl"`).
  - `crates/atlas-kernels/build_target.rs` already documents `ComputeTarget` for Intel (`icpx → SPIR-V binary`).
  - `crates/spark-runtime/src/gpu.rs` (`GpuBackend` + `KernelArg`) and `crates/spark-runtime/src/metal_backend.rs` provide the zero-CUDA/zero-NCCL backend pattern.

---

## 4. Xe2 / BMG-G31 Hardware & Driver Gotchas

1. **Subgroup size 16 vs CUDA warp 32 (#1 porting bug):**
   - Never assume `warpSize == 32` or `0xffffffff` masks. `dpct` emits generic fallbacks for `__activemask()` that must be audited manually.
   - Use `sycl::sub_group` queries and explicit `[[intel::reqd_sub_group_size(16)]]` (or `32` only where needed and verified on `bmg-g31`).
2. **XMX / DPAS (`joint_matrix`) has NO software fallback emulation:**
   - `sycl::ext::oneapi::experimental::matrix::joint_matrix` fails compilation if data types (BF16/FP16/INT8/TF32), subgroup size (16 on Xe2), or SLM alignment don't match hardware rules. Validate shapes in a standalone microtest before integrating.
3. **Avoid `xe` runtime-PM resume hangs on Linux kernels:**
   - On Linux `xe` (observed on `7.0.0-38-generic` with Thunderbolt eGPU B70), a timed-out GPU job followed by runtime autosuspend can oops `xe_sched_job_set_error` and leave `0000:05:00.0` wedged in `resuming` (`D`-state kernel workers).
   - Pin PCIe runtime PM off via udev:
     ```text
     # /etc/udev/rules.d/99-intel-b70-power.rules
     ACTION=="add", SUBSYSTEM=="pci", ATTR{vendor}=="0x8086", ATTR{device}=="0xe223", ATTR{power/control}="on"
     ```
   - Always wrap experimental kernel runs in `timeout -k 5 60 ...` and check `dmesg | grep -iE 'xe |guc|oops|timeout'` after failures.
4. **Level Zero process-fork restriction:** Never fork a process after initializing Level Zero / SYCL contexts (same reason `vLLM-XPU` requires `spawn`).

---

## 5. Toolchain Setup (Ubuntu 24.04)

```bash
# 1. Add Intel oneAPI APT repo
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB -o /tmp/intel-oneapi.pub
gpg --dearmor --yes -o /usr/share/keyrings/oneapi-archive-keyring.gpg /tmp/intel-oneapi.pub
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
rm -f /tmp/intel-oneapi.pub

# 2. Install compiler, CUDA->SYCL translator, BLAS, and offline AOT compiler
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  intel-ocloc \
  intel-oneapi-compiler-dpcpp-cpp \
  intel-oneapi-dpcpp-ct \
  intel-oneapi-mkl-devel

# 3. Verify B70 visibility
source /opt/intel/oneapi/setvars.sh
sycl-ls
```
