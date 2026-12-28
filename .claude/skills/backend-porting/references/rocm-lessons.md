# ROCm / HIP & SCALE Porting Lessons (Atlas PRs #319–#526)

Distilled engineering record from bringing Atlas from NVIDIA GB10 (`kernels/gb10/`) to AMD Strix Halo (`gfx1151`, Radeon 8060S, RDNA 3.5, 64 GB unified LPDDR5X at ~256 GB/s) across both **native ROCm/HIP (`strix-hip`)** and **Spectral Compute SCALE (`strix`)**.

---

## 1. Architecture Pattern That Scaled: Symlinks + 33-Symbol Driver Shim

Atlas did **not** run `hipify` to fork 160 separate `.hip` files.

- **Source sharing:** In `kernels/strix-hip/common/`, **89 of 127 files** are symlinks directly to `kernels/gb10/common/*.cu`; only **38 files** are AMD-specific overrides.
- **Mechanical compilation (`crates/atlas-kernels/build_target.rs`, `HipTarget`):**
  - Invokes `hipcc -x hip --genco --offload-arch=gfx1151 -O3` with staged CUDA→HIP compat headers (`ATLAS_HIP_COMPAT_INCLUDE`: `cuda_runtime.h`, `cuda_bf16.h`, `cuda_fp8.h`, `atlas_hip_cache_hints.h`, Windows warp shims).
  - Translates nvcc determinism flags automatically (`--fmad=false` → `-ffp-contract=off`).
  - Compiled **72/92 (~78%)** of kernels on day 1 with zero manual kernel rewrites.
- **Runtime reuse (`crates/atlas-kernels/hip/libcuda_hip_shim.cpp`):**
  - A 714-line `libcuda.so` shim re-exports the exact **33 CUDA driver symbols** `cudarc` imports (`cuModuleLoadData`, `cuLaunchKernel`, `cuMemAlloc`, streams, events, graphs) over HIP.
  - Because `spark-model` stayed untouched, every new GB10 model (Qwen3.8, Qwen4-35B-A3B, Inkling 2 Mini, Ripple-65B) ported to Strix Halo in days instead of months.
- **Cross-platform gotcha (Windows HIP SDK):** Windows ROCm 6.4 lacked mask-arg warp intrinsics (`__shfl_*_sync`, `__activemask`) and had a broken `hipMemGetInfo` (returned `0` free). Fixed with `atlas_hip_win_shims.h` and allocation tracking in `libcuda_hip_shim.cpp`.

---

## 2. The Spectral Compute SCALE Lesson (PRs #436–#438)

SCALE 1.8.0 compiled unmodified CUDA `.cu` straight to AMD `gfx1151` code objects (`nvcc --cuda-device-only -c`) and produced exact output across plain decode, thinking mode, MTP, FP8 KV cache, and CUDA graphs.

**What broke performance (`scaleprof`):** Three unmodified CUDA tensor-core GEMM kernels (`w4a16_gemm_t_m128`, `fp8_gemm_t_blockscaled`, `w4a16_gemm_t_p3`) spilled **1.44–2.96 KiB/thread** to scratch memory, accounting for **98.8%** of prefill time (`178 s` TTFT on a 2.4K-token prompt).

| Metric (`Qwen3.8-27B-NVFP4` on `gfx1151`, SCALE 1.8.0) | Unmodified CUDA via SCALE | After PRs #436–#438 (AMD-WMMA / DP4A routing) |
|---|---|---|
| Clean build (`strix` target) | 12m 37s | **1m 51s** |
| Server cold boot | ~32–38 s (`transpose_fp8` = 26s) | **5–6 s** |
| 2.4K-token needle TTFT | 178 s | **5.5 s (32× faster)** |
| Decode, code prompt, MTP K=4 | 16.8 tok/s | **32.0 tok/s** |
| Decode, code prompt, DFlash2 | — | **44.2 tok/s** |

**Transferable takeaway:** Compiler bridges save weeks on the long tail of scalar/elementwise kernels, **never** on the top 3–5 GEMM/attention kernels. Always budget hand-written native matrix-engine kernels for hot math.

---

## 3. High-ROI Optimization Waves (PRs #412–#522)

Every major throughput jump on Strix Halo mapped cleanly to 5 reusable kernel patterns:

1. **Zero-spill Matrix-Engine Prefill GEMMs (Wave 31 PR #518, PR #412, PR #426):**
   - Hand-tiled AMD `WMMA` (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`) with LDS kept `≤ 32 KB` and **0 VGPR spills** reached `31.4 TFLOP/s` (`-19%` kernel time) on `w4a16_gemm_t_m128_f16a`.
   - Respect hardware shared-memory caps explicitly: RDNA 3.5's 64 KB LDS cap required `BR64=32` in paged prefill attention (`prefill_paged_compute.cuh`) and `ATLAS_FORCE_GLOBAL_GDN=1`.
2. **W4A8 Integer DP4A Decode GEMV (`docs/porting/STRIX_DP4A_DECODE.md`, PRs #502–#504):**
   - Hoisted symmetric per-16-group INT8 activation quant (`quantize_act_int8_g16` + fused `silu_mul_quant_int8_g16`) paired with exact INT8 NVFP4 codebook expansion (`{0, .5, 1, 1.5, 2, 3, 4, 6} × 2`) and hardware `v_dot4` (`__builtin_amdgcn_sudot4`).
   - Delivered **+25.6% end-to-end decode** (`9.83 → 12.35 tok/s` on 27B) with **byte-identical** greedy output (cosine `0.999991`).
3. **Vectorized BF16/FP8 GEMV + Nontemporal Weight Loads (Waves 24–28, PRs #499, #505–#508, #514):**
   - `v_dot2_f32_bf16`, compact LDS, hoisted unpack, and nontemporal loads (`__builtin_nontemporal_load`) prevent streaming model weights from thrashing L2/LLC during memory-bound decode.
4. **Batched MoE & Speculative Verify Fusion (Waves 22, 32, PRs #496, #522):**
   - Single-pass multi-row MoE kernels (`_t_rows_v3`, `_t_rows_r16` + `union_t16`) eliminate launch loops across DFlash2 / C4 / C8 verify batches.
5. **Vendor BLAS & Algorithmic Prefill Wins (Waves 20, 29–30, PRs #501, #515–#516):**
   - Offloaded dense PLE prefill to `hipBLASLt`; added bit-exact last-layer prefill token crop; tuned chunked prefill to 4096 tokens and SSM checkpoint interval to 16 (`4.20 s → 1.46 s` warm partial-hit prefill, output-identical).

---

## 4. Quality & MLPerf Gates That Caught Real Bugs

- **MLPerf ST-995 (`bfcl-subset`, 62/10/10, n=995, seed 42, temp 0):** On `Qwen3.6-27B-NVFP4` (`docs/porting/STRIX_NVFP4_MLPERF.md`), Atlas achieved **89.82** vs `llama.cpp` ROCmFP4's **88.60**, while leading on decode (`16.2–16.7` vs `10.9–12.5 tok/s`) and cold prefill (`~178` vs `58.8 tok/s`).
- **XGrammar & tool-calling trap:** Passing `--disable-tool-grammar true` collapsed parallel multi-tool-call categories to 0%; keeping XGrammar enabled restored parallel calls (`91.67 / 100`).
- **KL gate caught a tempting false optimization:** Skipping verify-time host logits for raw GPU argmax changed 31% of greedy tokens (`tok_agree = 0.69`) and was rejected immediately by the KL gate (`kl_mean ≤ 1e-5` target).
- **Resource caps during builds:** On 64 GB APUs, unbounded parallel kernel compiles OOM the box; `ATLAS_HIPCC_WORKERS=3 CARGO_BUILD_JOBS=3` kept builds safe even alongside a resident server.
