<p align="center">
  <img src="assets/logo.svg" alt="Atlas Inference Engine" width="640" />
</p>
<p align="center">
  <h1 align="center">Atlas Inference Engine</h1>
  <p align="center">
    <strong>Local AI at full speed. NVIDIA and AMD, uniformly.</strong><br>
    <em>Pure Rust inference. Zero dependencies. One command.</em>
  </p>
  <p align="center">
    <img alt="NVIDIA" src="https://img.shields.io/badge/NVIDIA-76B900?style=flat-square&logo=nvidia&logoColor=white">
    <img alt="AMD" src="https://img.shields.io/badge/AMD-ED1C24?style=flat-square&logo=amd&logoColor=white">
  </p>
  <p align="center">
    <a href="LICENSE"><img alt="License: AGPLv3" src="https://img.shields.io/badge/license-AGPLv3-yellow?style=flat-square"></a>
    <a href="#quick-start"><img alt="Pure Rust" src="https://img.shields.io/badge/runtime-pure%20Rust-orange?style=flat-square"></a>
    <a href="https://github.com/Atlas-Inf/atlas/pkgs/container/atlas-gb10"><img alt="Container image" src="https://img.shields.io/badge/ghcr.io-atlas--inf%2Fatlas--gb10-2496ED?style=flat-square&logo=docker&logoColor=white"></a>
    <a href="https://discord.com/invite/6vDbKaKrKD"><img alt="Discord" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2F6vDbKaKrKD%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&label=discord&suffix=%20members&style=flat-square&logo=discord&logoColor=white&color=5865F2"></a>
    <a href="https://x.com/AtlasInference"><img alt="X / Twitter" src="https://img.shields.io/badge/X-%40AtlasInference-000000?style=flat-square&logo=x&logoColor=white"></a>
  </p>
</p>

<p align="center">
  <a href="assets/atlas-demo.mp4"><img alt="Atlas demo, click for full-quality MP4" src="assets/atlas-demo.gif" width="820" /></a>
</p>

<p align="center">
  <a href="#quick-start"><img alt="Quick Start, under 2 minutes" src="https://img.shields.io/badge/%E2%9A%A1%20Quick%20Start%20%3C%202%20min-127A52?style=for-the-badge&logo=docker&logoColor=white"></a>
  <a href="https://atlasinference.dev"><img alt="atlasinference.dev" src="https://img.shields.io/badge/%F0%9F%8C%90%20atlasinference.dev-D94832?style=for-the-badge"></a>
  <a href="https://mlcommons.org/2026/09/chairs-mlperf-inference-v6-1/"><img alt="MLPerf v6.1 Published" src="https://img.shields.io/badge/MLPerf%20v6.1-Published-2554A3?style=for-the-badge"></a>
  <a href="docs/GB10_DEPLOYMENT_GUIDE.md"><img alt="Deployment Guide" src="https://img.shields.io/badge/%F0%9F%93%96%20GB10%20Deployment%20Guide-0E1A2E?style=for-the-badge"></a>
</p>

---

## ⚡ What is Atlas?

Atlas is an open source, pure Rust local AI inference engine built to run uniformly across NVIDIA (DGX Spark / GB10) and AMD (Strix Halo / gfx1151). It ships as a single compact binary (~75 MB) with zero Python, zero PyTorch, and zero dependency setup. Paste one command and start serving in seconds.

- **Uniform Across NVIDIA and AMD**: One pure Rust engine and shared kernel codebase across DGX Spark and Strix Halo. Published in [MLPerf Inference v6.1](https://mlcommons.org/2026/09/chairs-mlperf-inference-v6-1/) at **20.10 tok/s** on DGX Spark and **19.63 tok/s** on AMD Strix Halo across 1,007 agentic turns (97.7% cross-silicon parity).
- **Zero Dependencies**: Kernels ship precompiled inside the binary. No Python, no PyTorch, no Conda, no `nvcc`, and no 10-minute `torch.compile` warmup.
- **One Command to Serve**: Launch any verified recipe with `sparkrun run @atlas/<recipe>` or run the one-line quickstart script.
- **Qwen4-35B-A3B on AMD Strix Halo (Linux & Windows 11)**: Native HIP `gfx1151` serving of unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` with **88.0 tok/s** thinking-on decode (DFlash2 γ=8, 2.13× `llama.cpp`), **1,871 / 1,738 tok/s** cold prefill (7.4K / 29.4K, up to 1.88× `llama.cpp`), **+10.9% E2E** on 168-turn `AA-AgentPerf-Local`, and **85.33 / 83.89** BFCL ST-995.
- **Qwen3.8 Flagships**: Qwen3.8-27B at **23.59 tok/s** single-stream with MTP on one GB10, and Qwen3.8-Flash-Next (~180B MoE) streaming off NVMe inside ~90 GB VRAM or at **83.6 tok/s** across 2× GB10.
- **Inkling 2 Mini on Both Vendors**: Thinking Machines' looped MoE runs at **61 prose / 83 code tok/s** (120 tok/s at C8) on one GB10 with DFlash2, and **43 tok/s** single-stream (89 tok/s at C8) natively on AMD Strix Halo.
- **Nemotron 3.5 + Speculative Drafters**: Hybrid Mamba-2 SSM + MoE with DSpark on Lightning 30B and LiLiCorr on Super-VL 120B across GB10 and Strix Halo.
- **Drop-In Local API**: OpenAI, Anthropic, and Responses APIs on the same port with streaming, vision, tool calling, and reasoning traces.

---

<a id="philosophy"></a>

## 🧭 Philosophy

I build Atlas because of a problem anyone who runs local models knows well. Python inference engines sit on an ever-shifting pile of dependencies, patches, and cross-dependencies. One day your workaround for running a model works. The next, you are on nightly branches of five packages writing a new workaround. That is how you build a proof of concept, not a software ecosystem.

Data scientists proved LLMs can change how we work. Now software engineers turn the proof of concept into something built to last. The goal mirrors what llama.cpp proved for cheap GPUs: as local hardware gets stronger, nobody should be forced to pay cloud API prices or get locked into one GPU vendor. I tune Atlas for each hardware and model combination until serious local models run fast, reliably, and effortlessly on the machine on your desk.

- **Free and open source, always.** Great software comes from opening the source. The more eyes the better.
- **Community-first.** I build for you, and with source in hand you build for others in ways that triumph over existing solutions. We are the Pirates of the inference space.
- **Monorepo.** Everything in one place, so a data scientist, engineer, or agent can land a meaningful PR anywhere in the stack.
- **Hardware and model specific kernels.** No compromises or generic fallbacks. Each combination gets fine-tuned custom kernels, which is where the 2-3x speedups come from.
- **AI-friendly codebase.** Built with enough railguards, structure, and abstraction for an AI to absorb the monorepo and contribute meaningfully. Fork it, point your agent at a model, and get a working port in hours instead of weeks. **AI-authored PRs are the default, and the target.** If you write code by hand, say which parts and why the human beat the AI. Every such case marks a gap in tooling I would rather close. The contribution loop lives in [`CONTRIBUTING.md`](CONTRIBUTING.md#pull-request-process).
- **Theory-friendly.** Relevant arXiv results are welcome as PoC PRs. Explain what you did and why.
- **Plug-and-play design.** Modular traits keep the business logic identical across hardware and model combinations. Only the concrete implementations differ. The extension points are `ModelWeightLoader`, `TransformerLayer`, `GpuBackend`, `CommBackend`, `StorageBackend`, and the `kernels/<hw>/<model>/<quant>/` directory convention.

Azeez ([@AzeezIsh](https://github.com/AzeezIsh)), maintainer

<a id="models"></a>

## 📦 What We Ship Today

One multi-model binary. The right kernel set is selected at startup from the model's `config.json`, so there is no swapping images and no rebuilding. Point Atlas at a HuggingFace ID, or launch a verified recipe with `sparkrun run @atlas/<recipe>`. The recipe SSOT is [sparkrun-recipes](https://github.com/Atlas-Inf/sparkrun-recipes) and the interactive browser lives at [atlasinference.dev/#models](https://atlasinference.dev/#models).

Decode tok/s on one GB10 unless the row says otherwise. Rows were measured at different times with different prompts, so treat them as ballpark; each recipe in [sparkrun-recipes](https://github.com/Atlas-Inf/sparkrun-recipes) carries its own measured numbers.

| Model | HuggingFace ID | Params / active | Architecture | Recipe | tok/s |
|---|---|---|---:|---|---:|
| **Qwen4-35B-A3B flagship** | `RadixArk/Qwen4-35B-A3B-NVFP4` | 35B / 3B | GDN + QSA sparse attn + mHC + 256-expert MoE + PLE, MTP / DFlash2 | `./serve-amd.sh` / `.\serve-amd.ps1 -Model qwen4-35b-a3b` | **88.0** think-on (DFlash2), **1,871** prefill (Strix Halo) |
| **Qwen3.8-27B flagship** | `nvidia/Qwen3.8-27B-NVFP4` | 27B dense | GDN + attention hybrid, MTP | `@atlas/qwen3.8-27b-nvfp4` | 23.59 |
| **Qwen3.8-Flash-Next (FP4-Local)** | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | ~180B MoE | GDN + attention + MoE, PLE resident | `@atlas/qwen3.8-flash-next-fp4-local-tp2` | 83.6 (2× GB10) |
| **Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | Looped MoE (3× core), vision, DFlash2 | `@atlas/inkling-2-mini-spark` (or `-strict`) | 61 prose / 83 code; 43 on Strix Halo |
| Nemotron-3.5-Lightning + DSpark | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | 30B / 3B | Mamba-2 + attention + MoE + DSpark drafter | `@atlas/nemotron-3.5-lightning-30b-a3b-nvfp4-dspark` | |
| **Nemotron-3.5-Super-VL + LiLiCorr** | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | 120B / 12B | Mamba-2 + attention + LatentMoE, C-RADIO vision, LiLiCorr drafter (DFlash γ8) | `@atlas/nemotron-3.5-super-vl-120b-a12b-nvfp4-dflash2` | 28 (γ8); also Strix Halo Windows/Linux |
| Qwen3.5-27B | `Kbenkhaled/Qwen3.5-27B-NVFP4` | 27B dense | Hybrid SSM + attention, dense FFN, MRoPE | `@atlas/qwen3.5-27b-dense-nvfp4` | 13 |
| Qwen3.5-35B-A3B | `Sehyo/Qwen3.5-35B-A3B-NVFP4` | 35B / 3B | GDN + attention + MoE, MTP | `@atlas/qwen3.5-35b-a3b-nvfp4` | **131** (MTP K=2) |
| Qwen3.5-122B-A10B | `Sehyo/Qwen3.5-122B-A10B-NVFP4` | 122B / 10B | GDN + attention + MoE, MTP | `@atlas/qwen3.5-122b-a10b-nvfp4-ep2` | 46 (EP=2) |
| Qwen3.6-35B-A3B | `Qwen/Qwen3.6-35B-A3B-FP8` | 35B / 3B | GDN + attention + MoE, MRoPE, vision | `@atlas/qwen3.6-35b-a3b-fp8-mtp` | |
| Qwen3.6-27B | `Qwen/Qwen3.6-27B-FP8` | 27B dense | GDN + attention + dense FFN | `@atlas/qwen3.6-27b-fp8` | |
| Holo-3.1-35B-A3B | `Hcompany/Holo-3.1-35B-A3B-NVFP4` | 35B / 3B | GDN + attention + 256-expert MoE, Qwen3-VL vision | | |
| Holo-3.1-0.8B | `Hcompany/Holo-3.1-0.8B` | 0.8B dense | GDN + attention + dense FFN, Qwen3-VL vision | | |
| Ornith-1.0-9B | `deepreinforce-ai/Ornith-1.0-9B` | 9B dense | GDN + attention + dense FFN, Qwen3-VL vision, MRoPE | | |
| Qwen3-Next-80B-A3B | `nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4` | 80B / 3B | SSM + attention + MoE | `@atlas/qwen3-next-80b-a3b-nvfp4` | 74 |
| Qwen3-Coder-Next | `Qwen/Qwen3-Coder-Next-FP8` | 80B / 3B | GDN + attention + MoE | `@atlas/qwen3-coder-next-fp8` | |
| Qwen3-VL-30B-A3B | `ig1/Qwen3-VL-30B-A3B-Instruct-NVFP4` | 30B / 3B | Vision + attention + MoE | `@atlas/qwen3-vl-30b-a3b-nvfp4` | 97 |
| Gemma-4-26B-A4B | `bg-digitalservices/Gemma-4-26B-A4B-it-NVFP4A16` | 26B / 4B | Attention + MoE, GeGLU | `@atlas/gemma-4-26b-a4b-nvfp4` | 67 |
| Gemma-4-31B | `nvidia/Gemma-4-31B-IT-NVFP4` | 31B dense | Attention (sliding + full), GeGLU | `@atlas/gemma-4-31b-nvfp4` | 9 |
| Mistral-Small-4-119B | `mistralai/Mistral-Small-4-119B-2603-NVFP4` | 119B / 6.5B | MLA + MoE | `@atlas/mistral-small-4-119b-nvfp4` | 33 |
| MiniMax-M2.7 | `lukealonso/MiniMax-M2.7-NVFP4` | 229B / ~10B | Attention + 256-expert MoE | `@atlas/minimax-m2.7-nvfp4-ep2` | EP=2, 2 Sparks |
| Nemotron-3-Nano-30B-A3B | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | 30B / 3B | Mamba-2 + attention + MoE | `@atlas/nemotron-3-nano-30b-a3b-nvfp4` | 88 |
| Nemotron-3-Super-120B-A12B | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | 120B / 12B | Mamba-2 + attention + MoE | `@atlas/nemotron-3-super-120b-a12b-nvfp4` | 24 |
| Ricursive Ripple-65B Preview | `ricursiveAI/Ripple-65B-Preview-NVFP4` | 65B dense | Sliding + full attention, DFlash2 drafter | `@atlas/ricursive-ripple-65b-nvfp4-dflash2` | |
| DeepSeek-V4-Flash | `nvidia/DeepSeek-V4-Flash-NVFP4` | | Attention + MoE | `@atlas/deepseek-v4-flash-nvfp4-ep2` | EP=2, 2 Sparks |

The 27B flagship and Flash-Next also ship variants (concurrency, agentic, DFlash2, two-Spark TP2); the full list is in [sparkrun-recipes](https://github.com/Atlas-Inf/sparkrun-recipes). On Qwen3.5-35B-A3B with MTP speculative decoding, Atlas decodes faster than NVIDIA's own vLLM build on the same hardware, on numbers I can hand you the script for. If you reproduce a faster vLLM number, file an issue. I would rather be measured than congratulated. The kernel-by-kernel comparison against PyTorch eager lives in the [benchmarks chapter](book/src/operations/benchmarks.md).

And this is only the beginning. The plug-and-play design has already carried AMD into the garden, an experimental Apple Silicon backend has landed ([`METAL_BACKEND.md`](docs/METAL_BACKEND.md)), Intel is next, and next quarter's models will slot in the same way the Qwens and Inkling did this quarter.

> **New to Atlas on a Spark?** The [**GB10 Deployment & Compatibility Guide**](docs/GB10_DEPLOYMENT_GUIDE.md) is the one page to read first. It covers which model and quant fit your box, what to do when it OOMs, the known gotchas, and what verified means, then hands you the exact recipe.

<a id="performance"></a>

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. NVIDIA GB10 (DGX Spark), one command to serve

Fastest path (installs `sparkrun` if missing and launches the flagship Qwen3.8-27B recipe on port 8888):

```bash
curl -fsSL https://atlasinference.dev/quickstart.sh | sh
```

Or install `sparkrun` directly and launch any flagship recipe:

```bash
# Install sparkrun once
uvx sparkrun setup install    # or: pip install sparkrun

# Qwen3.8-27B flagship (port 8888)
sparkrun run @atlas/qwen3.8-27b-nvfp4 --hosts localhost

# Inkling 2 Mini (Spark NVFP4 overlay + DFlash2, 61 prose / 83 code tok/s)
sparkrun run @atlas/inkling-2-mini-spark --hosts localhost

# Qwen3.8-Flash-Next ~180B (streams the 47.7 GB PLE table off NVMe, ~90 GB resident)
sparkrun run @atlas/qwen3.8-flash-next-nvfp4 --hosts localhost

# Nemotron 3.5 Lightning 30B + DSpark drafter (the recipe cannot carry these two env vars)
export ATLAS_DFLASH_OPTION_B=1 ATLAS_NO_TOOL_INJECT=1
sparkrun run @atlas/nemotron-3.5-lightning-30b-a3b-nvfp4-dspark --hosts localhost
```

### 2. AMD Strix Halo (gfx1151) on Linux and Windows

Strix Halo is a unified-memory APU, so the validated path is the native HIP binary built against ROCm with no container. Works out of the box on **128 GB** and **64 GB** Strix Halo systems (on `<96 GiB` hosts, the launchers automatically switch MoE weights to the memory-neutral `UNIFIED` layout so Qwen4-35B-A3B fits cleanly inside 60 GB GTT with ~24 GB free for KV cache and DFlash2). Qwen4-35B-A3B landed via [PR #458](https://github.com/Atlas-Inf/atlas/pull/458), [PR #459](https://github.com/Atlas-Inf/atlas/pull/459), [PR #484](https://github.com/Atlas-Inf/atlas/pull/484), and [PR #488](https://github.com/Atlas-Inf/atlas/pull/488).

**Linux** (Ubuntu 24.04, verified on ROCm 7.13 and 10, 64 GB and 128 GB Strix Halo)

```bash
git clone https://github.com/Atlas-Inf/atlas.git
cd atlas

# Prerequisites: install Rust (rust-toolchain.toml pins the version;
# distro-packaged rustc is too old) plus ROCm's hipcc and headers
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
sudo apt install rocm-hip-dev

./build-amd.sh                                       # strix-hip backend, all targets, needs ROCm + cargo

# Qwen4-35B-A3B (unmodified NVFP4 checkpoint, 40K ctx default, strict kernel audit)
./serve-amd.sh RadixArk/Qwen4-35B-A3B-NVFP4          # Native MTP K=2 (default — best for AA-AgentPerf & general use)
DFLASH=1 ./serve-amd.sh RadixArk/Qwen4-35B-A3B-NVFP4 # DFlash2 γ=8 (auto-resolves RadixArk/Qwen4-35B-A3B-Dflash2)

# Other Strix Halo models (same binary):
# ./serve-amd.sh                                     # nvidia/Qwen3.8-27B-NVFP4
# MODE=spark scripts/serve-inkling2-strix-linux.sh   # Inkling 2 Mini (43 tok/s C1, 89 tok/s C8, ST-995 79.3)
```

`./build-amd.sh` preflights `hipcc`, the HIP headers, and `cargo` and reports what is missing instead of failing 120 kernel compiles in. If ROCm lives outside `/opt/rocm`, point `ATLAS_HIPCC` and `ATLAS_ROCM_HOME` at it. `serve-amd.sh` defaults to port `8081` (override with `PORT=8097`), `MAX_SEQ_LEN=40960`, `LM_HEAD=bf16`, and `THINKING=off|on` (`NUM_DRAFTS=0` disables speculation).

Measured on AMD DevLab Strix Halo (`gfx1151`, ROCm Linux, same-box head-to-head against `llama.cpp` `UD-Q4_K_XL` GGUF, unmodified NVFP4 checkpoint, zero env overrides):
- **Thinking-on reasoning (512 tok)**: **88.0 tok/s** with DFlash2 γ=8 vs 41.3 tok/s `llama.cpp` (**2.13×**), **55.6 tok/s** code (61.7 peak) ([DevLab H2H run `47542811625`](https://github.com/Atlas-Inf/atlas/actions/runs/47542811625))
- **Cold prefill**: **1,871 tok/s** at 7.4K (`3.95 s`, **1.71×** `llama.cpp`) and **1,738 tok/s** at 29.4K (`16.93 s`, **1.88×** `llama.cpp`, 14.8 s faster) ([run `47542811625`](https://github.com/Atlas-Inf/atlas/actions/runs/47542811625))
- **AA-AgentPerf-Local (168 multi-turn agentic turns)**: **31.22 E2E / 38.31 output tok/s** (`989.7 s` wall vs `1,097.2 s`, **+10.9% E2E**, **1.57×** lower P95 TTFT `3.09 s` vs `4.83 s`, 93.2% Marconi SSM cache hit rate, 0 failed turns) ([DevLab run `47584855156`](https://github.com/Atlas-Inf/atlas/actions/runs/47584855156))
- **Accuracy & fidelity**: Golden BFCL ST-995 (`n=995`, temp 0, seed 42, 0 errors): **85.33 overall / 83.89 normalized** with DFlash2 ([run `47542820161`](https://github.com/Atlas-Inf/atlas/actions/runs/47542820161)) and **85.23 / 82.81** with MTP ([run `47542817202`](https://github.com/Atlas-Inf/atlas/actions/runs/47542817202)); exact KL gate `mean_KL=0.0046` ([run `47542814391`](https://github.com/Atlas-Inf/atlas/actions/runs/47542814391)); 21K 3-needle recall `3/3` in `13.00 s`.
- **64 GB Strix Halo (60 GB GTT)**: verified end-to-end with zero overrides (`UNIFIED` MoE layout at `36.6 GB` Atlas-own, 40K ctx OOTB, **1,487 tok/s** 7.4K cold prefill, tool calls passing).

**Windows** (native HIP on Windows 11, no WSL, no container. `spark.exe` is MSVC-built and reaches the GPU through a CUDA-to-HIP shim over ROCm 10 / TheRock)

```powershell
git clone https://github.com/Atlas-Inf/atlas.git
cd atlas

# Prerequisites: Rust via rustup (rust-toolchain.toml pins the version;
# do not use the Store/other distro rust), MSVC Desktop C++, and the
# ROCm SDK (TheRock 10.0.0) with HIP_PATH set
winget install Rustlang.Rustup   # or https://rustup.rs

# Download Qwen4-35B-A3B NVFP4 (and optionally its DFlash2 drafter)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 `
  --local-dir "$env:USERPROFILE\models\RadixArk-Qwen4-35B-A3B-NVFP4"
# Optional, for -Spec dflash2:
# hf download RadixArk/Qwen4-35B-A3B-Dflash2 `
#   --local-dir "$env:USERPROFILE\models\RadixArk-Qwen4-35B-A3B-Dflash2"

# Build from PowerShell, not Git Bash (bash puts coreutils link.exe ahead
# of MSVC's). Needs MSVC Desktop C++, the ROCm SDK (HIP_PATH), and cargo.
.\build-amd.ps1

# Serve Qwen4-35B-A3B on :8097 (strict kernel audit, 0 unresolved lookups).
# Preflight hard-fails on non-gfx1151 GPUs.
.\serve-amd.ps1 -Model qwen4-35b-a3b                  # Qwen4-35B-A3B + MTP K=2
.\serve-amd.ps1 -Model qwen4-35b-a3b -Spec dflash2    # Qwen4-35B-A3B + DFlash2 γ=8

# Other Strix Halo models (same binary):
# .\serve-amd.ps1                                     # Qwen3.8-27B + MTP
# .\serve-amd.ps1 -Model qwen3.8-flash-next           # Flash-Next + MTP (needs VGM 32 GB)
```

`.\build-amd.ps1` compiles every `strix-hip` target once; `serve-amd.ps1` selects the model and speculation mode (`-Model qwen4-35b-a3b` supports both `-Spec mtp` and `-Spec dflash2`, defaults to port `8097` and 40K context, and auto-enables the memory-neutral `UNIFIED` MoE layout on `<96 GiB` machines). Add `-Thinking off|on` to pin `--disable-thinking` or make thinking the server default (`THINKING=off|on` on Linux).

Prebuilt instead? Unzip `spark-windows-x86_64-amd-hip` keeping every DLL beside `spark.exe`, set `$env:ATLAS_BIN` to it, and run `.\serve-amd.ps1 -Model qwen4-35b-a3b`. The recipe lives in [`win_serve_qwen4_35b_a3b_nvfp4.ps1`](scripts/strix-windows/win_serve_qwen4_35b_a3b_nvfp4.ps1).

Measured natively on Windows 11 (Ryzen AI Max+ 395, Radeon 8060S, ROCm 10.0.0 TheRock, Adrenalin 32.0.31041.1004, fresh clone of `main`, zero env overrides): **1,859 tok/s** 7K cold prefill (`3.80 s`), **69.3 tok/s** code decode, **62.1 tok/s** thinking-on decode (`-Spec dflash2`), tool calling verified, and **0** unresolved kernel lookups across 126 compiled HIP modules. Qwen3.8-27B Windows provenance lives in [`BENCH.toml`](kernels/strix-hip/qwen3.8-27b/BENCH.toml) and [`STRIX_WINDOWS_HIP.md`](docs/porting/STRIX_WINDOWS_HIP.md).

### Hitting the Endpoint

Atlas speaks OpenAI, Anthropic, and Responses APIs on the same port. `curl`, the OpenAI SDK, Open WebUI, opencode, Cline, and Claude Code all work when pointed at the served port. `sparkrun` recipes default to 8888, Linux `./serve-amd.sh` defaults to 8081, and Windows `.\serve-amd.ps1 -Model qwen4-35b-a3b` defaults to 8097.

```bash
curl http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "atlas",
    "messages": [{"role": "user", "content": "Explain quantum computing in three sentences."}],
    "max_tokens": 256
  }'
```

---

## 🤝 Community & Support

- **Website**: [atlasinference.dev](https://atlasinference.dev)
- **Discord**: [Join our Discord](https://discord.com/invite/6vDbKaKrKD) for active daily development, live kernel tuning, and model requests.
- **Recipes Repository**: [Atlas-Inf/sparkrun-recipes](https://github.com/Atlas-Inf/sparkrun-recipes)
- **Deployment Guide**: [GB10 Deployment Guide](docs/GB10_DEPLOYMENT_GUIDE.md)

---

## ⚖️ Dual License

- **Community Edition**: Licensed under **AGPLv3**. Free and open for personal use, research, and non-commercial local deployments.
- **Enterprise Edition**: Commercial licensing for proprietary applications, SaaS hosting without AGPLv3 copyleft obligations, dedicated support, and custom hardware/kernel porting. Contact `azeez@atlasinference.dev`.

<sub><b>Continuity notice.</b> Atlas is continuing. This repository, the <a href="https://github.com/Atlas-Inf">Atlas-Inf</a> GitHub organization, and <a href="https://atlasinference.dev">atlasinference.dev</a> are the replacement official Atlas channels. The existing website and GitHub repository remain disputed Atlas assets that have not been relinquished.</sub>
