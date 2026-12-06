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

Atlas is an open source, pure Rust local AI inference engine built to run uniformly across NVIDIA (DGX Spark / GB10) and AMD (Strix Halo / gfx1151). It ships as a single compact binary (~75 MB) with precompiled kernels, zero Python, and zero PyTorch. Paste one command and start serving in seconds.

- **Qwen4-35B-A3B Flagship on Both Vendors**: Serves `RadixArk/Qwen4-35B-A3B-NVFP4` (+ DFlash2) and official `Qwen/Qwen4-35B-A3B-FP8` (native FP8 MoE + SM120 W8A8 prefill, 1M context). On **one GB10**: **112-133 tok/s** DFlash2 decode, **175 tok/s** C4 aggregate, and **3,700 tok/s** 8K cold prefill. On **AMD Strix Halo** (Linux & Windows 11, 64 GB & 128 GB): **88.0 tok/s** thinking-on decode (DFlash2 γ=8, 2.13× `llama.cpp`), **1,871 / 1,738 tok/s** cold prefill (7.4K / 29.4K), **+10.9% E2E** on AA-AgentPerf-Local, and **85.33 / 83.89** BFCL ST-995.
- **Uniform Across NVIDIA and AMD**: One pure Rust engine and shared kernel codebase across DGX Spark and Strix Halo. Published in [MLPerf Inference v6.1](https://mlcommons.org/2026/09/chairs-mlperf-inference-v6-1/) at **20.10 tok/s** on DGX Spark and **19.63 tok/s** on AMD Strix Halo across 1,007 agentic turns (97.7% parity).
- **Qwen3.6, Qwen3.8 & Inkling 2 Mini**: **#1 on AA-AgentPerf-Local** for Qwen3.6-35B-A3B (**138.8 tok/s** MTP / **121.8 tok/s** DFlash2, `KL = 0.000000`), Qwen3.8-27B (**38.8 tok/s** stock exact DFlash2 / **23.6** MTP), Qwen3.8-Flash-Next (~180B MoE off NVMe inside ~90 GB VRAM or **83.6 tok/s** across 2× GB10), and Inkling 2 Mini (**61 prose / 83 code tok/s** GB10, **43** Strix Halo).
- **Uniform Across NVIDIA and AMD**: One pure Rust engine and shared kernel codebase across DGX Spark and Strix Halo. Published in [MLPerf Inference v6.1](https://mlcommons.org/2026/09/chairs-mlperf-inference-v6-1/) at **20.10 tok/s** on DGX Spark and **19.63 tok/s** on AMD Strix Halo across 1,007 agentic turns (97.7% cross-silicon parity).
- **Zero Dependencies**: Kernels ship precompiled inside the binary. No Python, no PyTorch, no Conda, no `nvcc`, and no 10-minute `torch.compile` warmup.
- **One Command to Serve**: Launch any verified recipe with `sparkrun run @atlas/<recipe>` or run the one-line quickstart script.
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

One multi-model binary auto-selects the right kernels from `config.json` at startup (no image swapping, no rebuilding). Point Atlas at a HuggingFace ID or run `sparkrun run @atlas/<recipe>`. Decode tok/s are on one GB10 unless noted; full measured profiles live in [sparkrun-recipes](https://github.com/Atlas-Inf/sparkrun-recipes), [`docs/GB10_DEPLOYMENT_GUIDE.md`](docs/GB10_DEPLOYMENT_GUIDE.md), and [atlasinference.dev/#models](https://atlasinference.dev/#models).

| Model | HuggingFace ID | Params / active | Architecture | Launch / Recipe | tok/s |
|---|---|---|---:|---|---:|
| **Qwen4-35B-A3B (NVFP4)** | `RadixArk/Qwen4-35B-A3B-NVFP4` | 35B / 3B | GDN + QSA + mHC + 256-expert MoE + PLE, DFlash2 / MTP | `ghcr.io/atlas-inf/atlas-gb10:latest` · `./serve-amd.sh` | **112-133** GB10 (3.7K prefill) · **88.0** Strix |
| **Qwen4-35B-A3B (FP8)** | `Qwen/Qwen4-35B-A3B-FP8` | 35B / 3B | Native official FP8 MoE + SM120 W8A8 prefill, 1M ctx | `ghcr.io/atlas-inf/atlas-gb10:latest` | Native FP8 on GB10 |
| **Qwen4-35B Dense** | `Qwen/Qwen4-35B` *(day-0 target)* | 35B dense | GDN + QSA + H=5120 mHC + PLE + dense SwiGLU | GB10 & Strix Halo targets | Ready for drop |
| **Qwen3.6-35B-A3B** | `nvidia/Qwen3.6-35B-A3B-NVFP4` | 35B / 3B | GDN + attn + MoE, MTP K=2 / DFlash2 γ=3 | `@atlas/qwen3.6-35b-a3b-nvfp4` (`-dflash2`) | **138.8** MTP / **121.8** DFlash2 (#1 AA-AgentPerf) |
| **Qwen3.8-27B** | `nvidia/Qwen3.8-27B-NVFP4` | 27B dense | GDN + attn hybrid, exact DFlash2 / QAD / MTP | `@atlas/qwen3.8-27b-nvfp4-dflash2-exact` | **38.8** DFlash2 · **23.6** MTP |
| **Qwen3.8-Flash-Next** | `nvidia/Qwen3.8-Flash-Next-NVFP4` / `-FP4-Local` | ~180B MoE | GDN + QSA + mHC + PLE (1× NVMe or 2× TP2) | `@atlas/qwen3.8-flash-next-nvfp4` (`-tp2`) | **83.6** (2× GB10) · 1× GB10 NVMe |
| **Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | Looped MoE (3× core), vision, DFlash2 | `@atlas/inkling-2-mini-spark` | **61** prose / **83** code · **43** Strix |
| **Nemotron-3.5-Super-VL** | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | 120B / 12B | Mamba-2 + LatentMoE + C-RADIO vision, LiLiCorr γ8 | `@atlas/nemotron-3.5-super-vl-120b-a12b-nvfp4-dflash2` | **28** (GB10 & Strix) |
| Nemotron-3.5-Lightning | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | 30B / 3B | Mamba-2 + attn + MoE + DSpark drafter | `@atlas/nemotron-3.5-lightning-30b-a3b-nvfp4-dspark` | GB10 & Strix |
| DeepSeek-V4 / V4.1-Flash | `nvidia/DeepSeek-V4-Flash-NVFP4` | MoE | MLA + MoE (+ Engram & 4-node switchless ring on V4.1) | `@atlas/deepseek-v4-flash-nvfp4-ep2` | EP=2 / 4-node ring |
| GLM-5.3-Flash | `nvidia/GLM-5.3-Flash-NVFP4` | 320B / 18B | FlashKDA + MLA + MoE, FP8 g128 KV | 2× GB10 TP2/EP2 | 2 Sparks |
| Ling-3.2-Air / HY4-Flash | `inclusionAI/Ling-3.2-Air-FP8` · `HYV4Flash` | MoE | Native FP8 strict / Compressed DSA MLA + Engram | `@atlas/ling-3.2-air` · GB10 target | GB10 |
| Mistral-Small-4 / Gemma-4 / Ripple-65B | `mistralai/…`, `nvidia/Gemma-4-…`, `ricursiveAI/Ripple-65B-…` | 26B-119B | MLA / GeGLU / Sliding+Full + DFlash2 | `@atlas/mistral-small-4-119b-nvfp4` · `gemma-4-…` · `ricursive-ripple-65b-…` | 33 / 67 / DFlash2 |
| Qwen3.5-35B-A3B / 122B / Qwen3-Next | `Sehyo/Qwen3.5-35B-A3B-NVFP4` (`-122B`), `nvidia/Qwen3-Next-80B` | 35B-122B | GDN/SSM + MoE, MTP | `@atlas/qwen3.5-35b-a3b-nvfp4` (`-122b-…-ep2`) | **131** (35B) · 46 (122B EP=2) |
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

Also supported in the same binary: Qwen3.5-27B, Qwen3.6-27B, Qwen3-VL-30B, Qwen3-Coder-Next, Holo-3.1, Ornith, MiniMax-M2.7, and Nemotron-3 (see [`docs/GB10_DEPLOYMENT_GUIDE.md`](docs/GB10_DEPLOYMENT_GUIDE.md)).

On Qwen3.6-35B-A3B and Qwen3.5-35B-A3B with MTP speculative decoding, Atlas decodes faster than NVIDIA's own vLLM build on the same hardware, on numbers I can hand you the script for. If you reproduce a faster vLLM number, file an issue. I would rather be measured than congratulated. Kernel-by-kernel comparisons against PyTorch eager live in the [benchmarks chapter](book/src/operations/benchmarks.md).

And this is only the beginning. The plug-and-play design has already carried AMD into the garden, an experimental Apple Silicon backend has landed ([`METAL_BACKEND.md`](docs/METAL_BACKEND.md)), Intel is next, and next quarter's models will slot in the same way the Qwens and Inkling did this quarter.

<a id="performance"></a>
<a id="quick-start"></a>

## 🚀 Quick Start

### 1. NVIDIA GB10 (DGX Spark), one command to serve

Serve **Qwen4-35B-A3B** directly with the multi-model GB10 image (`ghcr.io/atlas-inf/atlas-gb10:latest`):

```bash
# Qwen4-35B-A3B (Official FP8 native MoE, port 8888)
docker run --gpus all --rm -p 8888:8888 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  ghcr.io/atlas-inf/atlas-gb10:latest \
  serve --model Qwen/Qwen4-35B-A3B-FP8 --port 8888

# Qwen4-35B-A3B NVFP4 + DFlash2 (112-133 tok/s decode, 3.7K tok/s 8K prefill)
docker run --gpus all --rm -p 8888:8888 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e ATLAS_PLE_RESIDENT=1 -e ATLAS_QWEN4_35B_PDL=1 \
  -e ATLAS_DFLASH_CONF_WIDTH=1 -e ATLAS_QWEN4EXP_HC_MMA=1 \
  -e ATLAS_QWEN4EXP_WIDE_FAST=1 -e ATLAS_GDN_CHUNK_TC=1 \
  ghcr.io/atlas-inf/atlas-gb10:latest \
  serve --model RadixArk/Qwen4-35B-A3B-NVFP4 --dflash --port 8888
```

Or launch any turnkey `sparkrun` recipe (`uvx sparkrun setup install`, or `curl -fsSL https://atlasinference.dev/quickstart.sh | sh`):

```bash
sparkrun run @atlas/qwen3.6-35b-a3b-nvfp4 --hosts localhost           # 138.8 tok/s MTP (#1 AA-AgentPerf)
sparkrun run @atlas/qwen3.6-35b-a3b-nvfp4-dflash2 --hosts localhost   # 121.8 tok/s DFlash2 (#1 AA-AgentPerf)
sparkrun run @atlas/qwen3.8-27b-nvfp4-dflash2-exact --hosts localhost # 38.8 tok/s exact DFlash2 (stock NVFP4)
sparkrun run @atlas/qwen3.8-flash-next-nvfp4 --hosts localhost        # ~180B MoE off NVMe (~90 GB VRAM)
sparkrun run @atlas/inkling-2-mini-spark --hosts localhost            # 61 prose / 83 code tok/s
```

### 2. AMD Strix Halo (gfx1151) on Linux and Windows

Native HIP binary built against ROCm with no container. Works out of the box on both **128 GB** and **64 GB** Strix Halo systems (on `<96 GiB` hosts, launchers auto-switch MoE weights to `UNIFIED` so Qwen4-35B-A3B fits inside 60 GB GTT with ~24 GB free for KV cache and DFlash2).

**Linux** (Ubuntu 24.04, ROCm 7.13 / 10):
Strix Halo is a unified-memory APU, so the validated path is the native binary built against ROCm with no container. Both legs merged into main via [PR #8](https://github.com/Atlas-Inf/atlas/pull/8) (Linux), [PR #9](https://github.com/Atlas-Inf/atlas/pull/9) (Windows), and [PR #403](https://github.com/Atlas-Inf/atlas/pull/403) (Inkling 2 Mini).

**Linux** (Ubuntu 24.04, verified on ROCm 7.13 and 10)

```bash
git clone https://github.com/Atlas-Inf/atlas.git && cd atlas
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source "$HOME/.cargo/env"
sudo apt install rocm-hip-dev

./build-amd.sh                                       # strix-hip backend, all targets
./serve-amd.sh RadixArk/Qwen4-35B-A3B-NVFP4          # Qwen4-35B-A3B + MTP K=2 (port 8081, 40K ctx)
DFLASH=1 ./serve-amd.sh RadixArk/Qwen4-35B-A3B-NVFP4 # Qwen4-35B-A3B + DFlash2 γ=8
```

Measured head-to-head on AMD DevLab Strix Halo (`RadixArk/Qwen4-35B-A3B-NVFP4`, zero env overrides): **88.0 tok/s** thinking-on decode with DFlash2 γ=8 (2.13× `llama.cpp`, [run `47542811625`](https://github.com/Atlas-Inf/atlas/actions/runs/47542811625)), **1,871 / 1,738 tok/s** cold prefill at 7.4K / 29.4K (up to 1.88× `llama.cpp`), **+10.9% E2E** on 168-turn `AA-AgentPerf-Local` ([run `47584855156`](https://github.com/Atlas-Inf/atlas/actions/runs/47584855156)), and **85.33 / 83.89** BFCL ST-995 ([run `47542820161`](https://github.com/Atlas-Inf/atlas/actions/runs/47542820161); `mean_KL=0.0046`). Same binary also serves Qwen3.8-27B (`./serve-amd.sh`) and Inkling 2 Mini (`MODE=spark scripts/serve-inkling2-strix-linux.sh`).

**Windows 11** (native MSVC + ROCm 10 / TheRock, no WSL, no container):
./build-amd.sh                              # strix-hip backend, all targets, needs ROCm + cargo
./serve-amd.sh                              # nvidia/Qwen3.8-27B-NVFP4, validated config
./serve-amd.sh unsloth/Qwen3.8-27B-NVFP4    # or the preservation checkpoint

# Inkling 2 Mini on Strix Halo (43 tok/s single-stream, 89 tok/s at C8, ST-995 79.3)
MODE=spark scripts/serve-inkling2-strix-linux.sh
```

`./build-amd.sh` preflights hipcc, the HIP headers, and cargo and reports what is missing instead of failing 120 kernel compiles in (a hipcc with no dev headers dies with `'hip/hip_runtime.h' file not found`). If ROCm lives outside `/opt/rocm`, point `ATLAS_HIPCC` and `ATLAS_ROCM_HOME` at it.

Defaults are the validated config: K=4 MTP speculative, the W4A8 DP4A decode arm, BF16 KV. `NUM_DRAFTS=0` disables speculation, `LM_HEAD=bf16` switches for the unsloth checkpoint's per-row-FP8 lm_head, and `ATLAS_W4A16_DP4A=0` opts out of DP4A. The `ATLAS_FP8_DEQUANT_*` and `ATLAS_GDN_BF16_WEIGHTS` exports are baked in and required for unsloth.

Measured on a Ryzen AI Max+ 395 with Radeon 8060S under ROCm 7.13 at ~60 GB GTT: **28.3 to 28.6 tok/s** K=4 decode on Qwen3.8-27B, 13.3 to 13.6 tok/s at 30k context, and **83.02 / 80.41** on the 995-row bfcl-subset golden draw, matching the NVIDIA shipped reference (83.22 / 79.02). Inkling 2 Mini hits **43 tok/s** single-stream and **89 tok/s** at 8 concurrent (`MODE=strict` serves stock weights). Details in [`BENCH.toml`](kernels/strix-hip/qwen3.8-27b/BENCH.toml) and [`amd-strix-halo-scale.md`](docs/porting/amd-strix-halo-scale.md).

**Windows** (native HIP on Windows 11, no WSL, no container. `spark.exe` is MSVC-built and reaches the GPU through a CUDA to HIP shim over ROCm 10 / TheRock)

```powershell
git clone https://github.com/Atlas-Inf/atlas.git; cd atlas
winget install Rustlang.Rustup   # plus MSVC Desktop C++ and ROCm SDK (HIP_PATH)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$env:USERPROFILE\models\RadixArk-Qwen4-35B-A3B-NVFP4"

.\build-amd.ps1                                       # run from PowerShell, not Git Bash
.\serve-amd.ps1 -Model qwen4-35b-a3b                  # Qwen4-35B-A3B + MTP K=2 (port 8097)
.\serve-amd.ps1 -Model qwen4-35b-a3b -Spec dflash2    # Qwen4-35B-A3B + DFlash2 γ=8
```

Measured natively on Windows 11 (Ryzen AI Max+ 395, ROCm 10 / TheRock, zero env overrides): **1,859 tok/s** 7K cold prefill, **69.3 tok/s** code decode, **62.1 tok/s** thinking-on decode (`-Spec dflash2`), 0 unresolved kernels across 126 HIP modules. Prebuilt zip (`spark-windows-x86_64-amd-hip`) works by setting `$env:ATLAS_BIN`; see [`STRIX_WINDOWS_HIP.md`](docs/porting/STRIX_WINDOWS_HIP.md) and [`BENCH.toml`](kernels/strix-hip/qwen3.8-27b/BENCH.toml).

### Hitting the Endpoint

OpenAI, Anthropic, and Responses APIs share one port (`8888` on GB10, `8081` on Linux Strix, `8097` on Windows Strix):
# Prerequisites: Rust via rustup (rust-toolchain.toml pins the version;
# do not use the Store/other distro rust), MSVC Desktop C++, and the
# ROCm SDK with HIP_PATH set
winget install Rustlang.Rustup   # or https://rustup.rs

hf download nvidia/Qwen3.8-27B-NVFP4 `
  --local-dir "$env:USERPROFILE\models\nvidia-Qwen3.8-27B-NVFP4"

# Build from PowerShell, not Git Bash (bash puts coreutils link.exe ahead
# of MSVC's). Needs MSVC Desktop C++, the ROCm SDK (HIP_PATH), and cargo.
.\build-amd.ps1

# Serve the fingerprinted fp8d recipe (native FP8 GDN, K=4 MTP, BF16 KV and lm_head).
# Preflight hard-fails on non-gfx1151 GPUs.
.\serve-amd.ps1                              # Qwen3.8 27B + MTP (default)
# .\serve-amd.ps1 -Spec dflash2              # 27B + DFlash2 (also needs incoai/Qwen3.8-27B-DFlash2)
# .\serve-amd.ps1 -Model qwen3.8-flash-next  # Flash-Next + MTP (needs VGM 32 GB)
```

`.\build-amd.ps1` compiles every strix-hip target once; `serve-amd.ps1` picks the model and speculation mode (`-Model qwen3.8-flash-next -Spec dflash2` is rejected since no Flash-Next drafter exists). Add `-Thinking off|on` to pin `--disable-thinking` or make thinking the server default (issue #146; Linux twin: `THINKING=off|on` on `serve-amd.sh`).

Prebuilt instead? Unzip `spark-windows-x86_64-amd-hip` keeping every DLL beside `spark.exe`, set `$env:ATLAS_BIN` to it, and run `.\serve-amd.ps1`. That skips the toolchain check and the build; the prebuilt zip is built with every target too (`.github/release-matrix.json` row `windows-x86_64-amd-hip` has `target_model: "*"`), so the same `-Model`/`-Spec` options apply. The script runs a detached smoke probe (`first_run_smoke.log`), and the 64K-context record config is [`win_serve_qwen38_nvfp4.ps1`](scripts/strix-windows/win_serve_qwen38_nvfp4.ps1).

Measured on a Framework Desktop (Ryzen AI Max+ 395, Radeon 8060S, Windows 11, ROCm 10.0.0 TheRock, Adrenalin 32.0.31041.1004): **83.32 / 78.70** on the bfcl-subset golden draw with zero faults in 3.6 hours, and **17.25 tok/s** decode with MTP engaged at p1 0.834. Provenance in [`BENCH.toml`](kernels/strix-hip/qwen3.8-27b/BENCH.toml) and [`STRIX_WINDOWS_HIP.md`](docs/porting/STRIX_WINDOWS_HIP.md).

### Hitting the Endpoint

Atlas speaks OpenAI, Anthropic, and Responses APIs on the same port. `curl`, the OpenAI SDK, Open WebUI, opencode, Cline, and Claude Code all work when pointed at the served port. `sparkrun` recipes default to 8888 and the AMD scripts default to 8081.

```bash
curl http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"atlas","messages":[{"role":"user","content":"Explain quantum computing in three sentences."}],"max_tokens":256}'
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
