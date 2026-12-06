# Qwen3.8-27B on Strix Halo, Windows: response to AMD's 2026-12 evaluation

AMD evaluated Atlas on Strix Halo with Windows 11 and the Adrenalin public driver. They tested commit `f3ea6f0b` (2026-10-16), the last commit that built on Windows. This document reruns their BFCL and speed tables on Windows, using a build of this branch, and explains the gap they saw.

## What went wrong in AMD's run

AMD measured Qwen3.8 + MTP at **84.22 / 74.58** (overall / normalized). That is not caused by MTP or by DFlash2. It reproduces our own Linux number from before #324 (84.32 / 74.58 on `f506e923f`). Two serving defaults caused it, and #324 (2026-11-03) removed both:

| Default at `f3ea6f0b` | Effect | Fixed in |
|---|---|---|
| `tool_call_steering`: a +3.0 logit bias on `<tool_call>` | The model calls tools when it should decline: irrelevance falls to 58.33 and live_irrelevance to 37.50 | `17ead7be2` (`tool_call_steering=false`, `max_inter_tool_prose=0`) |
| The tool prompt was rewritten instead of passed through verbatim | The model sees different tool docs than it was trained on | `ed48e505f` (`verbatim_prompt=true`) |

#324 landed after `f3ea6f0b`. Every build since then broke on Windows (see PR #446), so AMD could not test the fix.

## Setup

Machine: winbox (Strix Halo, 128 GB), Windows 11, TheRock 10.0.0, Adrenalin 32.0.31041.1004.

Model: `nvidia/Qwen3.8-27B-NVFP4`, 64K context, thinking off, `spark benchmark run bfcl-subset` (n=995). This is the same subset and runner AMD used.

Build: `fix/windows-build-main` (PR #446), built natively with `scripts/strix-windows/build-amd.ps1`.

Each run uses one of two serving recipes:

| Arm | Recipe |
|---|---|
| `win-*` | `serve-amd.ps1` / `first_run.ps1` defaults, as AMD ran them: FP8 GDN, dp4a W4A16, bf16 lm_head, 3 MTP drafts, SSM slots 64 |
| `linux-*` | `scripts/strix/serve-amd.sh` settings from main, run on Windows: nvfp4 lm_head, prefix cache, SSM slots 8 |
| `dflash2` | `win_serve_dflash2.ps1` settings: gamma 8, window 0, prefix cache |

Reproduce with:

```
scripts/strix-windows/win_q38_spec_ab.ps1 -Arms <arm> -Legs greedy,bfcl,speed
```

## BFCL (n=995): overall / normalized single-turn

| Run | Where | Overall / Norm | irrelevance | live_irrelevance |
|---|---|---|---|---|
| **Atlas Qwen3.8 + MTP, `serve-amd.ps1` default** (this branch) | Windows | **88.24 / 85.12** | 79.17 | 94.32 |
| Atlas Qwen3.8 + MTP, Linux settings (this branch) | Windows | 88.24 / 84.73 | 75.00 | 93.18 |
| Atlas Qwen3.8, no speculation, Linux settings (this branch) | Windows | 88.04 / 85.15 | 79.17 | 93.18 |
| **Atlas Qwen3.8 + DFlash2, `win_serve_dflash2.ps1`** (this branch) | Windows | **88.54 / 85.06** | 75.00 | 94.32 |
| *Target: Linux after #324* | Linux | *88.24 / 84.83* | | *94.32* |
| AMD: Atlas Qwen3.8 + MTP @ `f3ea6f0b` | Windows | 84.22 / 74.58 | 58.33 | 37.50 |
| AMD: Atlas Qwen3.8, no MTP @ `f3ea6f0b` | Windows | 85.63 / 79.88 | 79.17 | 48.86 |
| AMD: llama.cpp Q4_K_M + MTP | Windows | 86.63 / 79.59 | | |
| AMD: llama.cpp Q4_K_M | Windows | 86.53 / 79.52 | | |

Windows Qwen3.8 + MTP now matches the Linux target: 88.24 overall on both, and normalized 85.12 vs 84.83. It is +1.6 overall and +5.5 normalized above llama.cpp Q4_K_M + MTP.

DFlash2 scores highest of every run: 88.54 overall, +0.3 above the Linux MTP target and +1.9 above llama.cpp + MTP.

Category scores:
- win-mtp: hallucination 86.74, live 81.18, non_live 87.43.
- DFlash2: hallucination 84.66, live 82.94, non_live 87.57.

## Speed (C1, thinking off; median of 3)

| Run | Decode tok/s | Prefill 2K | 8K | 16K |
|---|---|---|---|---|
| **Atlas + MTP, `serve-amd.ps1` default** (this branch) | **23.0** (prose 19.6, code 26.3) | **496** | **443** | **394** |
| Atlas + MTP, Linux settings (this branch) | 22.9 (prose 19.6, code 26.2) | 481 | 464 | 397 |
| Atlas, no speculation (this branch) | 12.3 | 492 | 448 | 397 |
| Atlas + DFlash2, `win_serve_dflash2.ps1` (this branch) | 23.0 (prose 14.8, **code 31.2**) | 422 | 416 | 381 |
| AMD: Atlas + MTP @ `f3ea6f0b` | 26.0 | 300 | 272 | 226 |
| AMD: Atlas, no MTP @ `f3ea6f0b` | 11.9 | 313 | 285 | 248 |
| AMD: llama.cpp Q4_K_M + MTP | 25.6 | 342 | 344 | 329 |
| AMD: llama.cpp Q4_K_M | 12.6 | 352 | 359 | 340 |

How we measured (`scripts/devlab/q38_speed.py`):
- **Decode:** `(completion_tokens - 1) / (wall - TTFT)`, streamed, 512 tokens.
- **Prefill:** `prompt_tokens / client TTFT` on a cold, unique prompt.

AMD's prompts and harness may differ, so compare their rows with ours as directions, not exact deltas. Within this table, every Atlas row comes from the same box and the same harness.

- **Prefill:** about 1.6x faster than AMD measured at `f3ea6f0b` at every length. Atlas now beats AMD's llama.cpp figures at 2K, 8K and 16K. Atlas still slows as prompts grow (496 → 394 from 2K to 16K), while llama.cpp stays flat.
- **Decode with DFlash2:** 31.2 tok/s on code, the fastest row in the table, ahead of llama.cpp + MTP's 25.6. Prose drops to 14.8, most likely because the drafter accepts fewer tokens on free text (not measured per prompt). Prefill runs 8–15% below MTP. We have not profiled why.
- **Decode with MTP:** 23.0 tok/s, against AMD's 26.0. Speculative decode speed depends on the prompt. The MTP acceptance and verification path is unchanged since `f3ea6f0b`, apart from the bias fix, which changes which tokens are produced.

## MTP exactness

Default MTP verification is not bit-exact with plain decode. `--exact-verify` (or `ATLAS_EXACT_VERIFY=1`) makes it exact. The greedy texts confirm this: 4 of 8 prompts are byte-identical across plain, MTP and DFlash2, and the other 4 diverge after the first few hundred tokens. BFCL does not move: 88.24 with MTP vs 88.04 without, which is within one question group.

## The shipped launcher serves the measured configuration

`scripts/strix-windows/win_q38_literal_check.ps1` serves through `serve-amd.ps1` the way a user would, with:

```
$env:ATLAS_MAX_SEQ_LEN=65536; .\serve-amd.ps1 [-Spec dflash2] -Thinking off
```

It then sends the 8 greedy prompts that the A/B arms used. On winbox at `9afe41366654add6c94035dbba813fb41b56c6f3`, both launchers return the same 8 hashes as the measured arms:

| Launcher | Greedy hashes | Matches |
|---|---|---|
| `serve-amd.ps1` (MTP) | `c0b08daa 1095a348 dc9d0c8e 576cc239 cb3b415e 7e3605c1 399c03a5 73c09d1b` | `win-mtp`, 8/8 |
| `serve-amd.ps1 -Spec dflash2` | `c0b08daa 1095a348 dc9d0c8e 576cc239 bea7ee58 259ea177 fe78349a 64461b76` | `dflash2`, 8/8 |

Before `9afe41366654add6c94035dbba813fb41b56c6f3`, `-Spec dflash2` ignored `ATLAS_MAX_SEQ_LEN` and served ctx 49152, util 0.90 and 24 SSM slots with checkpoint interval 128, none of which was measured. Its defaults are now the measured values.
