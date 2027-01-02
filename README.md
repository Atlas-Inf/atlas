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

- **Qwen4-35B-A3B Flagship on Both Vendors**: Serves `nvidia/Qwen4-35B-A3B-NVFP4` (+ DFlash2) and official `Qwen/Qwen4-35B-A3B-FP8` (native FP8 MoE + SM120 W8A8 prefill, 1M context). On **one GB10**: **112-133 tok/s** DFlash2 decode, **175 tok/s** C4 aggregate, and **3,700 tok/s** 8K cold prefill. On **AMD Strix Halo** (Linux & Windows 11, 64 GB & 128 GB): **88.0 tok/s** thinking-on decode (DFlash2 γ=8, 2.13× `llama.cpp`), **1,871 / 1,738 tok/s** cold prefill (7.4K / 29.4K), **+10.9% E2E** on AA-AgentPerf-Local, and **85.33 / 83.89** BFCL ST-995.
- **Uniform Across NVIDIA and AMD**: One pure Rust engine and shared kernel codebase across DGX Spark and Strix Halo. Published in [MLPerf Inference v6.1](https://mlcommons.org/2026/09/chairs-mlperf-inference-v6-1/) at **20.10 tok/s** on DGX Spark and **19.63 tok/s** on AMD Strix Halo across 1,007 agentic turns (97.7% parity).
- **Qwen3.6, Qwen3.8 & Inkling 2 Mini**: **#1 on AA-AgentPerf-Local** for Qwen3.6-35B-A3B (**138.8 tok/s** MTP / **121.8 tok/s** DFlash2, `KL = 0.000000`), Qwen3.8-27B (**38.8 tok/s** stock exact DFlash2 / **23.6** MTP), Qwen3.8-Flash-Next (~180B MoE off NVMe inside ~90 GB VRAM or **83.6 tok/s** across 2× GB10), and Inkling 2 Mini (**61 prose / 83 code tok/s** GB10, **43** Strix Halo).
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
| **Qwen4-35B-A3B (NVFP4)** | `nvidia/Qwen4-35B-A3B-NVFP4` | 35B / 3B | GDN + QSA + mHC + 256-expert MoE + PLE, DFlash2 / MTP | `@atlas/qwen4-35b-a3b-nvfp4-dflash2` · `./serve-amd.sh` | **112-133** GB10 (3.7K prefill) · **92.0** Strix |
| **Qwen4-35B-A3B (FP8)** | `Qwen/Qwen4-35B-A3B-FP8` | 35B / 3B | Native official FP8 MoE + SM120 W8A8 prefill, 1M ctx | `@atlas/qwen4-35b-a3b-fp8` | Native FP8 on GB10 |
| **Qwen4-35B Dense** | `Qwen/Qwen4-35B` *(day-0 target)* | 35B dense | GDN + QSA + H=5120 mHC + PLE + dense SwiGLU | GB10 & Strix Halo targets | Ready for drop |
| **Qwen3.6-35B-A3B** | `nvidia/Qwen3.6-35B-A3B-NVFP4` | 35B / 3B | GDN + attn + MoE, MTP K=2 / DFlash2 γ=3 | `@atlas/qwen3.6-35b-a3b-nvfp4` (`-dflash2`) | **138.8** MTP / **121.8** DFlash2 (#1 AA-AgentPerf) |
| **Qwen3.8-27B** | `nvidia/Qwen3.8-27B-NVFP4` | 27B dense | GDN + attn hybrid, exact DFlash2 / QAD / MTP | `@atlas/qwen3.8-27b-nvfp4-dflash2-exact` | **38.8** DFlash2 · **23.6** MTP |
| **Qwen3.8-Flash-Next** | `nvidia/Qwen3.8-Flash-Next-NVFP4` / `-FP4-Local` | ~180B MoE | GDN + QSA + mHC + PLE (1× NVMe or 2× TP2) | `@atlas/qwen3.8-flash-next-nvfp4` (`-tp2`) | **83.6** (2× GB10) · 1× GB10 NVMe |
| **Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | Looped MoE (3× core), vision, DFlash2 | `@atlas/inkling-2-mini-spark` | **61** prose / **83** code · **43** Strix |
| **NemoChonk-Nano-95B-A7B** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 95.2B / 6.7B | GDP + sparse MQA + latent shortcut MoE (credit: Jason McCartney / Enntity) | `spark serve mistralai/NemoChonk-Nano-95B-A7B-Preview` · `./serve-amd.sh` · `.\serve-amd.ps1 -Model nemochonk-nano` | GB10 & Strix Halo |
| **Nemotron-3.5-Super-VL** | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | 120B / 12B | Mamba-2 + LatentMoE + C-RADIO vision, LiLiCorr γ8 | `@atlas/nemotron-3.5-super-vl-120b-a12b-nvfp4-dflash2` | **28** (GB10 & Strix) |
| Nemotron-3.5-Lightning | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | 30B / 3B | Mamba-2 + attn + MoE + DSpark drafter | `@atlas/nemotron-3.5-lightning-30b-a3b-nvfp4-dspark` | GB10 & Strix |
| DeepSeek-V4 / V4.1-Flash | `nvidia/DeepSeek-V4-Flash-NVFP4` | MoE | MLA + MoE (+ Engram & 4-node switchless ring on V4.1) | `@atlas/deepseek-v4-flash-nvfp4-ep2` | EP=2 / 4-node ring |
| GLM-5.3-Flash | `nvidia/GLM-5.3-Flash-NVFP4` | 320B / 18B | FlashKDA + MLA + MoE, FP8 g128 KV | 2× GB10 TP2/EP2 | 2 Sparks |
| MiniCPM-V-4.7 | `openbmb/MiniCPM-V-4.7-35B-A3B-FP8` | 35B / 3B | GDN + attn + MoE, sliced-image vision | `./serve-amd.sh openbmb/MiniCPM-V-4.7-35B-A3B-FP8` · GB10 target | **78** GB10 · **48** Strix |
| Ling-3.2-Air / HY4-Flash | `inclusionAI/Ling-3.2-Air-FP8` · `HYV4Flash` | MoE | Native FP8 strict / Compressed DSA MLA + Engram | `@atlas/ling-3.2-air` · GB10 target | GB10 |
| Mistral-Small-4 / Gemma-4 / Ripple-65B | `mistralai/…`, `nvidia/Gemma-4-…`, `ricursiveAI/Ripple-65B-…` | 26B-119B | MLA / GeGLU / Sliding+Full + DFlash2 | `@atlas/mistral-small-4-119b-nvfp4` · `gemma-4-…` · `ricursive-ripple-65b-…` | 33 / 67 / DFlash2 |
| Qwen3.5-35B-A3B / 122B / Qwen3-Next | `Sehyo/Qwen3.5-35B-A3B-NVFP4` (`-122B`), `nvidia/Qwen3-Next-80B` | 35B-122B | GDN/SSM + MoE, MTP | `@atlas/qwen3.5-35b-a3b-nvfp4` (`-122b-…-ep2`) | **131** (35B) · 46 (122B EP=2) |

Also supported in the same binary: Qwen3.5-27B, Qwen3.6-27B, Qwen3-VL-30B, Qwen3-Coder-Next, Holo-3.1, Ornith, MiniMax-M2.7, and Nemotron-3 (see [`docs/GB10_DEPLOYMENT_GUIDE.md`](docs/GB10_DEPLOYMENT_GUIDE.md)).

On Qwen3.6-35B-A3B and Qwen3.5-35B-A3B with MTP speculative decoding, Atlas decodes faster than NVIDIA's own vLLM build on the same hardware, on numbers I can hand you the script for. If you reproduce a faster vLLM number, file an issue. I would rather be measured than congratulated. Kernel-by-kernel comparisons against PyTorch eager live in the [benchmarks chapter](book/src/operations/benchmarks.md).

And this is only the beginning. The plug-and-play design has already carried AMD into the garden, an experimental Apple Silicon backend has landed ([`METAL_BACKEND.md`](docs/METAL_BACKEND.md)), Intel is next, and next quarter's models will slot in the same way the Qwens and Inkling did this quarter.

<a id="performance"></a>
<a id="quick-start"></a>

## 🚀 Quick Start

<a id="qwen4-35b-a3b"></a>

### Qwen4-35B-A3B: one command, no flags

Atlas recognizes Qwen4-35B-A3B from its `config.json` and applies the tested recipe for the platform itself, so the bare command is the production setup:

```bash
spark serve nvidia/Qwen4-35B-A3B-NVFP4             # GB10 (or Qwen/Qwen4-35B-A3B-FP8; or via sparkrun, below)
./serve-amd.sh nvidia/Qwen4-35B-A3B-NVFP4          # Strix Halo Linux (script adds only the ROCm/shim env + port 8081)
.\serve-amd.ps1 -Model qwen4-35b-a3b                  # Strix Halo Windows (port 8097)
```

What the engine picks when you pass nothing (`serve_phases/qwen4_defaults/cli.rs` and `strix.rs`; "engine" = the generic default):

| Setting | GB10 NVFP4 | GB10 FP8 | Strix Linux (NVFP4) | Strix Windows (NVFP4) |
|---|---|---|---|---|
| speculation | DFlash2 (drafter, γ=8, window 2048 from MODEL.toml) | off | MTP, 1 draft (K=2) | MTP, 1 draft (K=2) |
| `--gpu-memory-utilization` | 0.85 | 0.85 | 0.75 | 0.75 |
| `--max-seq-len` | 131072 | 65536 | 40960 | 40960 |
| `--max-prefill-tokens` | 16384 | engine (8192) | 4096 | 4096 |
| `--max-num-seqs` / `--max-batch-size` | 32 / 32 | 32 / engine (8) | engine (128) / 8 | engine (128) / 8 |
| `--kv-cache-dtype` / `--lm-head-dtype` | bf16 / fp8 | bf16 / engine | bf16 / bf16 | bf16 / bf16 |
| `--ssm-cache-slots` / `--ssm-checkpoint-interval` | 32 / engine (256) | 128 / 32 | 8 / 2048 | 8 / 2048 |
| `--enable-prefix-caching` | on | on | on | on |
| `--request-timeout` | 3600 | 3600 | 0 (none) | 0 (none) |
| other | `--oom-guard-mb 4096`, `--fast-load-prefetch-shards` | | | `--no-fast-load` |
| `ATLAS_*` levers | ~90 (`qwen4_defaults.rs`) | the lossless ~60 | ~20 (`strix.rs`), plus DFlash2 and <96 GiB-host sets | ~20, Windows set |

The Strix profile covers the NVFP4 and official FP8 checkpoints. TP/EP > 1 and `ATLAS_QWEN4EXP_SERVING_MODE` turn the profile off.

**Overriding.** Any flag or `ATLAS_*` variable you set wins, and the rest keep their defaults: `spark serve nvidia/Qwen4-35B-A3B-NVFP4 --max-seq-len 65536`. `--no-spec` serves without speculation; `--speculative` or `--dflash` picks the other mode. The AMD scripts forward their knobs only when you set them (`MAX_SEQ_LEN`, `GPU_UTIL`, `MAX_BATCH`, `NUM_DRAFTS=0` → `--no-spec`, `DFLASH=1`, `SPEED=1`, …; on Windows `-SeqLen`, `-Util`, `-MaxBatch`, `-Spec dflash2`, …).

**Seeing what was applied.** The boot log prints two lines, for example:

```text
Qwen4-35B-A3B strix-hip defaults applied (mode=nvfp4, spec=mtp, 19 defaults set, 0 user overrides preserved)
Qwen4-35B-A3B strix-hip CLI defaults (recipe=nvfp4-mtp): applied [gpu-memory-utilization=0.75 ... speculative=true]; user overrides kept [none]
```

(`GB10` in place of `strix-hip` on DGX Spark.) If the lines are missing, the profile did not match this launch.

### 1. NVIDIA GB10 (DGX Spark), one command to serve

Install `sparkrun` once (`uvx sparkrun setup install`, or `curl -fsSL https://atlasinference.dev/quickstart.sh | sh`) and launch **Qwen4-35B-A3B** or any verified recipe (with a local build, `spark serve nvidia/Qwen4-35B-A3B-NVFP4` alone gives the same Qwen4 setup, [above](#qwen4-35b-a3b)):

```bash
# Qwen4-35B-A3B flagships (port 8888, ghcr.io/atlas-inf/atlas-gb10:latest)
sparkrun run @atlas/qwen4-35b-a3b-nvfp4-dflash2 --hosts localhost     # 112-133 tok/s DFlash2, C=1..48, 3.7K prefill
sparkrun run @atlas/qwen4-35b-a3b-nvfp4 --hosts localhost             # NVFP4 + native MTP K=3 (no drafter)
sparkrun run @atlas/qwen4-35b-a3b-fp8 --hosts localhost               # Official Qwen FP8 native MoE + SM120 W8A8

# Other GB10 flagships (same multi-model image)
sparkrun run @atlas/qwen3.6-35b-a3b-nvfp4 --hosts localhost           # 138.8 tok/s MTP (#1 AA-AgentPerf)
sparkrun run @atlas/qwen3.6-35b-a3b-nvfp4-dflash2 --hosts localhost   # 121.8 tok/s DFlash2 (#1 AA-AgentPerf)
sparkrun run @atlas/qwen3.8-27b-nvfp4-dflash2-exact --hosts localhost # 38.8 tok/s exact DFlash2 (stock NVFP4)
sparkrun run @atlas/qwen3.8-flash-next-nvfp4 --hosts localhost        # ~180B MoE off NVMe (~90 GB VRAM)
sparkrun run @atlas/inkling-2-mini-spark --hosts localhost            # 61 prose / 83 code tok/s
spark serve mistralai/NemoChonk-Nano-95B-A7B-Preview                  # NemoChonk Nano 95B-A7B (credit: Jason McCartney)
```

### 2. AMD Strix Halo (gfx1151) on Linux and Windows

Native HIP binary built against ROCm with no container. Works out of the box on both **128 GB** and **64 GB** Strix Halo systems (on `<96 GiB` hosts, Atlas auto-switches MoE weights to `UNIFIED` so Qwen4-35B-A3B fits inside 60 GB GTT with ~24 GB free for KV cache and DFlash2).

**Linux** (Ubuntu 24.04, ROCm 7.13 / 10):

```bash
git clone https://github.com/Atlas-Inf/atlas.git && cd atlas
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source "$HOME/.cargo/env"
sudo apt install rocm-hip-dev

./build-amd.sh                                       # strix-hip backend, all targets
./serve-amd.sh nvidia/Qwen4-35B-A3B-NVFP4          # checkpoint-preserving engine defaults (BFCL 85.53)
SPEED=1 ./serve-amd.sh nvidia/Qwen4-35B-A3B-NVFP4  # Speed preset (BFCL 85.03, 70.5 code, +45.4% AA-AgentPerf)
DFLASH=1 SPEED=1 ./serve-amd.sh nvidia/Qwen4-35B-A3B-NVFP4 # DFlash2 γ=8 (92.0 tok/s think-on)
./serve-amd.sh mistralai/NemoChonk-Nano-95B-A7B-Preview      # NemoChonk Nano 95B-A7B (credit: Jason McCartney)
```

Measured head-to-head on AMD DevLab Strix Halo (Qwen4-35B-A3B NVFP4, native HIP; historical runs below on `RadixArk/Qwen4-35B-A3B-NVFP4`, default checkpoint is now `nvidia/Qwen4-35B-A3B-NVFP4`): **92.0 tok/s** (`94.1` peak) thinking-on decode with DFlash2 γ=8 (**2.23×** `llama.cpp`) and **70.5 / 62.4 / 54.9 tok/s** code / JSON / prose MTP (`SPEED=1`, [run `47638476480`](https://github.com/Atlas-Inf/atlas/actions/runs/47638476480)), **2,303 / 2,183 / 2,085 / 2,001 tok/s** cold prefill at 2K / 7.4K / 14.7K / 29.4K (**2.00–2.17×** `llama.cpp`), **+45.4% E2E** (`40.98` vs `28.18`, OOTB `+32.9%` / `2.20×` lower P95 TTFT) on 168-turn `AA-AgentPerf-Local` ([run `47638567502`](https://github.com/Atlas-Inf/atlas/actions/runs/47638567502)), and **85.53 / 84.56** Golden BFCL ST-995 OOTB ([run `47634131978`](https://github.com/Atlas-Inf/atlas/actions/runs/47634131978); `SPEED=1` **85.03 / 85.03** DFlash2 [run `47634122616`](https://github.com/Atlas-Inf/atlas/actions/runs/47634122616), **85.03 / 83.13** MTP [run `47634113928`](https://github.com/Atlas-Inf/atlas/actions/runs/47634113928)). The default OOTB recipe is checkpoint-preserving: attention, router, shared expert, GDN, mHC, and lm_head stay BF16; the `mean_KL=0.00195` sometimes associated with these runs was an NVFP4-vs-NVFP4 serving-recipe comparison, not a BF16-reference fidelity claim. Same binary also serves Qwen3.8-27B (`./serve-amd.sh`) and Inkling 2 Mini (`MODE=spark scripts/serve-inkling2-strix-linux.sh`).

**Windows 11** (native MSVC + ROCm 10 / TheRock, no WSL, no container):

```powershell
git clone https://github.com/Atlas-Inf/atlas.git; cd atlas
winget install Rustlang.Rustup   # plus MSVC Desktop C++ and ROCm SDK (HIP_PATH)
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir "$env:USERPROFILE\models\nvidia-Qwen4-35B-A3B-NVFP4"

.\build-amd.ps1                                              # run from PowerShell, not Git Bash
.\serve-amd.ps1 -Model qwen4-35b-a3b                         # checkpoint-preserving engine defaults (port 8097)
$env:SPEED='1'; .\serve-amd.ps1 -Model qwen4-35b-a3b         # Speed preset (67.5 dec avg / 74.5 code)
.\serve-amd.ps1 -Model qwen4-35b-a3b -Spec dflash2           # DFlash2 γ=8
.\serve-amd.ps1 -Model nemochonk-nano                           # NemoChonk Nano 95B-A7B (credit: Jason McCartney)
```

Measured natively on Windows 11 (Ryzen AI Max+ 395, ROCm 10 / TheRock, `q38_speed.py`, 0 unresolved kernels across 134 HIP modules): **2,219 tok/s** 16K / **2,033 tok/s** 8K cold prefill and **67.5 tok/s** decode avg (**74.5** code, **60.6** prose) under `SPEED=1` (**57.3** decode avg / **2,217** 16K prefill OOTB). Prebuilt zip (`spark-windows-x86_64-amd-hip`) works by setting `$env:ATLAS_BIN`; see [`STRIX_WINDOWS_HIP.md`](docs/porting/STRIX_WINDOWS_HIP.md) and [`BENCH.toml`](kernels/strix-hip/qwen3.8-27b/BENCH.toml).

### Hitting the Endpoint

OpenAI, Anthropic, and Responses APIs share one port (`8888` on GB10, `8081` on Linux Strix, `8097` on Windows Strix):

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
