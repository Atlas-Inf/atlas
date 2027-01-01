# SPDX-License-Identifier: AGPL-3.0-only
# Serves RadixArk/Qwen4-35B-A3B-NVFP4 (+ RadixArk/Qwen4-35B-A3B-Dflash2) on
# Windows gfx1151 (Strix Halo) - the Qwen4 35B MoE / GDN hybrid: MTP K=2 by
# default (-Spec mtp), DFlash2 gamma=8 with -Spec dflash2.
#
# RECIPE FACTS:
#   * MEMORY: under the WDDM 84.5 GiB commit wall with VGM 32 GB (see
#     win_serve_flashnext_nvfp4.ps1's header - set VGM with
#     scripts/strix-windows/vgmctl/), util 0.75 leaves ~58 GiB pre-KV +
#     ~14 GiB KV = ~72 GiB committed. ATLAS_UMA_COMMIT_LIMIT_GB=96 matches
#     what VGM 32 exposes to the HIP shim; it is a REPORTED ceiling, not a
#     budget - the wall stays the real constraint.
#   * SSM: --ssm-checkpoint-interval 2048 (blocks) means 32768-token blocks,
#     which avoids Marconi snapshot-pool exhaustion during 32K-40K prefills
#     while prompt-tail snapshots still land (prefill_b/save_checkpoint.rs).
#   * KERNELS: the strix-hip set covers this model with ZERO unresolved
#     lookups, so --dangerously-allow-unresolved-kernel-lookups is NOT passed
#     - the boot kernel audit stays strict, and any new unresolved lookup
#     fails the boot instead of serving a silent fallback.
#   * SPEC: MTP at K=2 (num-drafts 1) beats K=4 on Strix; NUM_DRAFTS=0/3
#     overrides. -Spec dflash2 resolves the drafter from MODEL.toml
#     [dflash] (RadixArk/Qwen4-35B-A3B-Dflash2, gamma=8, window_size=2048)
#     when -DraftDir and $env:DRAFT_MODEL are both unset; DFLASH_GAMMA
#     forwards to --dflash-gamma.
#   * THINKING: the checkpoint default is thinking ON, so 'default' passes
#     nothing. Resolution: explicit -Thinking > ATLAS_THINKING >
#     DISABLE_THINKING=1 > 'default'.
#   * -BindHost defaults to 127.0.0.1; wildcard binds are refused.
#
#   powershell -ExecutionPolicy Bypass -File .\win_serve_qwen4_35b_a3b_nvfp4.ps1
#   powershell -ExecutionPolicy Bypass -File .\win_serve_qwen4_35b_a3b_nvfp4.ps1 -Spec dflash2
[CmdletBinding()]
param(
    [string]$BindHost = '127.0.0.1',
    [string]$Port = '8097',
    [ValidateSet('mtp', 'dflash2')]
    [string]$Spec = 'mtp',
    [string]$SeqLen = '40960',
    [string]$PrefillTokens = '4096',
    [string]$MaxBatch = '8',
    [string]$Util = '0.75',
    [string]$SsmSlots = '8',
    [string]$SsmInterval = '2048',
    [string]$ModelDir = "$env:USERPROFILE\models\RadixArk-Qwen4-35B-A3B-NVFP4",
    # Empty = let MODEL.toml [dflash] resolve the drafter (-Spec dflash2).
    [string]$DraftDir = '',
    # '' resolves env: explicit -Thinking > ATLAS_THINKING > DISABLE_THINKING=1
    # > 'default' (checkpoint default = thinking ON, so nothing is passed).
    [ValidateSet('', 'default', 'off', 'on')]
    [string]$Thinking = ''
)
$ErrorActionPreference = 'Stop'
# pwsh 7.3+ defaults $PSNativeCommandArgumentPassing to 'Windows' (Standard
# escaping), so spark.exe would see the literal backslashes and the JSON parse
# fails fast. On Windows PowerShell 5.1, pwsh < 7.3, or an explicit Legacy
# opt-in, embedded double quotes are stripped and the \" escape is required.
# (about_Parsing: native argument passing; about_Pwsh: PSNativeCommandArgumentPassing)
function Get-ThinkingOnKwarg {
    $legacy = ($PSVersionTable.PSVersion.Major -lt 7) -or
              ($PSVersionTable.PSVersion -lt [version]'7.3') -or
              ($PSNativeCommandArgumentPassing -eq 'Legacy')
    if ($legacy) { '{\"enable_thinking\":true}' } else { '{"enable_thinking":true}' }
}
if ($BindHost -in @('0.0.0.0', '::', '*')) { throw 'BindHost must be a specific local or Tailscale address.' }
# Thinking resolution: explicit -Thinking > ATLAS_THINKING env >
# DISABLE_THINKING=1 alias > checkpoint default (ON here).
if (-not $Thinking) {
    if ($env:ATLAS_THINKING) { $Thinking = $env:ATLAS_THINKING }
    elseif ($env:DISABLE_THINKING -eq '1') { $Thinking = 'off' }
    else { $Thinking = 'default' }
}
if ($Thinking -notin @('default','off','on')) { throw "ATLAS_THINKING/-Thinking must be default|off|on, got '$Thinking'" }
# Drafter resolution for -Spec dflash2: -DraftDir > DRAFT_MODEL env > the
# canonical local dir if it exists > MODEL.toml [dflash].draft_model.
if ($Spec -eq 'dflash2' -and -not $DraftDir) {
    if ($env:DRAFT_MODEL) { $DraftDir = $env:DRAFT_MODEL }
    elseif (Test-Path "$env:USERPROFILE\models\RadixArk-Qwen4-35B-A3B-Dflash2") {
        $DraftDir = "$env:USERPROFILE\models\RadixArk-Qwen4-35B-A3B-Dflash2"
    }
}
if (-not $env:HOME) { $env:HOME = $env:USERPROFILE }
if (-not $env:ATLAS_HOME) { $env:ATLAS_HOME = Join-Path $env:HOME '.atlas' }
$Repo = if ($env:ATLAS_REPO) { $env:ATLAS_REPO } else { (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path }
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Repo 'target\x86_64-pc-windows-msvc' }
$Bin = if ($env:ATLAS_BIN) { $env:ATLAS_BIN } else { Join-Path $TargetDir 'release\spark.exe' }
if (-not $env:HIP_PATH) {
    if (Test-Path 'C:\TheRock\10.0.0') { $env:HIP_PATH = 'C:\TheRock\10.0.0' }
    else { throw 'Set HIP_PATH to the ROCm SDK/runtime root.' }
}
if (-not (Test-Path $Bin)) { throw "spark.exe not found: $Bin (build with build-amd.ps1)" }
if (-not (Test-Path $ModelDir)) { throw "model not found: $ModelDir" }
if ($Spec -eq 'dflash2' -and $DraftDir -and -not (Test-Path $DraftDir) -and $DraftDir -notmatch '^[^/\\]+/[^/\\]+$') {
    throw "drafter not found: $DraftDir"
}
if (Get-Process spark -ErrorAction SilentlyContinue) { throw 'spark.exe is already running' }
$ReleaseDir = Split-Path $Bin -Parent
$env:PATH = "$ReleaseDir;$env:HIP_PATH\bin;$env:PATH"
# Recipe env: every default is if-unset, so a caller-set env always wins.
if ((Test-Path $ModelDir) -and ($Spec -ne 'dflash2' -or ($DraftDir -and (Test-Path $DraftDir)))) {
    if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = '1' }
}
if (-not $env:RUST_LOG) { $env:RUST_LOG = 'info' }
if (-not $env:ATLAS_KV_EXTERNAL_RESERVE_GB) { $env:ATLAS_KV_EXTERNAL_RESERVE_GB = '0' }
if (-not $env:ATLAS_OOM_WATCHDOG_MB) { $env:ATLAS_OOM_WATCHDOG_MB = '400' }
if (-not $env:ATLAS_UMA_COMMIT_LIMIT_GB) { $env:ATLAS_UMA_COMMIT_LIMIT_GB = '96' }
if (-not $env:ATLAS_MTP_ACCEPT_DEBUG) { $env:ATLAS_MTP_ACCEPT_DEBUG = '1' }
if (-not $env:ATLAS_QSA_VERIFY_ACTIVE) { $env:ATLAS_QSA_VERIFY_ACTIVE = '1' }
if ($env:SPEED -eq '1') {
    # Explicitly lossy decode preset: FP8 lm_head, NVFP4 GDN, INT8 mHC, and
    # NVFP4 attention unless ATTN_PROJ_DTYPE overrides it.
    if (-not $env:LM_HEAD) { $env:LM_HEAD = 'fp8' }
    if (-not $env:ATLAS_QWEN4EXP_FP8_GDN) { $env:ATLAS_QWEN4EXP_FP8_GDN = '0' }
    if (-not $env:ATLAS_QWEN4EXP_BF16_GDN) { $env:ATLAS_QWEN4EXP_BF16_GDN = '0' }
    if (-not $env:ATLAS_QWEN4EXP_NVFP4_GDN_DECODE) { $env:ATLAS_QWEN4EXP_NVFP4_GDN_DECODE = '1' }
    if (-not $env:ATLAS_QWEN4EXP_FP8_MHC) { $env:ATLAS_QWEN4EXP_FP8_MHC = '1' }
} else {
    # Default preserves checkpoint precision: BF16 attention, router, shared
    # expert, GDN, mHC, and lm_head. No hidden decode-only requantization.
    if (-not $env:ATLAS_QWEN4EXP_FP8_GDN) { $env:ATLAS_QWEN4EXP_FP8_GDN = '0' }
    if (-not $env:ATLAS_QWEN4EXP_FP8_MHC) { $env:ATLAS_QWEN4EXP_FP8_MHC = '0' }
    if (-not $env:ATLAS_FP32_GATE) { $env:ATLAS_FP32_GATE = '1' }
    if (-not $env:ATLAS_QWEN4EXP_MTP_BF16_ATTN) { $env:ATLAS_QWEN4EXP_MTP_BF16_ATTN = '1' }
    if (-not $env:ATLAS_QWEN4EXP_MTP_BF16_ROUTER) { $env:ATLAS_QWEN4EXP_MTP_BF16_ROUTER = '1' }
}
if (-not $env:ATLAS_MTP_SPEC_THINK) { $env:ATLAS_MTP_SPEC_THINK = '1' }
if (-not $env:ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4) { $env:ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4 = '1' }
if (-not $env:ATLAS_QWEN4EXP_HC_FAST) { $env:ATLAS_QWEN4EXP_HC_FAST = '1' }
if (-not $env:ATLAS_QWEN4EXP_DECODE_GRAPH) { $env:ATLAS_QWEN4EXP_DECODE_GRAPH = '1' }
if (-not $env:ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE) { $env:ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE = '1' }
if (-not $env:ATLAS_QWEN4EXP_DECODE_FUSE) { $env:ATLAS_QWEN4EXP_DECODE_FUSE = '1' }
if (-not $env:ATLAS_QWEN4EXP_DECODE_FUSE_MASK) { $env:ATLAS_QWEN4EXP_DECODE_FUSE_MASK = '5' }
if (-not $env:ATLAS_QWEN4EXP_PREFILL_HC) { $env:ATLAS_QWEN4EXP_PREFILL_HC = '1' }
if (-not $env:ATLAS_HIP_MOE_GROUPED_MIN_TOKENS) { $env:ATLAS_HIP_MOE_GROUPED_MIN_TOKENS = '32' }
if (-not $env:ATLAS_MOE_TRANSPOSE_SAFETY_MB) {
    try {
        $ramGb = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
        if ($ramGb -gt 0 -and $ramGb -lt 96) { $env:ATLAS_MOE_TRANSPOSE_SAFETY_MB = '20480' }
    } catch {}
}
if (-not $env:ATLAS_GEMV_VL2) { $env:ATLAS_GEMV_VL2 = '0' }
if (-not $env:ATLAS_PLE_FAULT_POOL) { $env:ATLAS_PLE_FAULT_POOL = '1' }
if (-not $env:ATLAS_PLE_CACHE_GB) { $env:ATLAS_PLE_CACHE_GB = '1' }
if ([int]$MaxBatch -gt 1) {
    # The qwen4_exp batched lanes (multi-sequence decode + per-row fusions);
    # serve-amd.sh gates them the same way on MAX_BATCH.
    if (-not $env:ATLAS_QWEN4EXP_BATCH_FAST) { $env:ATLAS_QWEN4EXP_BATCH_FAST = '1' }
    if (-not $env:ATLAS_QWEN4EXP_BATCH_SMALL) { $env:ATLAS_QWEN4EXP_BATCH_SMALL = '1' }
}
if ($Spec -eq 'dflash2') {
    if (-not $env:ATLAS_DFLASH_OPTION_B) { $env:ATLAS_DFLASH_OPTION_B = '1' }
    if (-not $env:ATLAS_DFLASH_SPEC_THINK) { $env:ATLAS_DFLASH_SPEC_THINK = '1' }
    if (-not $env:ATLAS_DFLASH_CTX_ASYNC_POS) { $env:ATLAS_DFLASH_CTX_ASYNC_POS = '1' }
    if (-not $env:ATLAS_DFLASH_ASYNC_UPLOADS) { $env:ATLAS_DFLASH_ASYNC_UPLOADS = '1' }
    if (-not $env:ATLAS_DFLASH_NVFP4_HEAD) { $env:ATLAS_DFLASH_NVFP4_HEAD = '1' }
    if (-not $env:ATLAS_DFLASH_CTX_NVFP4) { $env:ATLAS_DFLASH_CTX_NVFP4 = '1' }
    if (-not $env:ATLAS_DFLASH_CONV_TWIN) { $env:ATLAS_DFLASH_CONV_TWIN = 'nvfp4' }
    if (-not $env:ATLAS_DFLASH_BATCH_DEPTH) { $env:ATLAS_DFLASH_BATCH_DEPTH = '1:7,2:0' }
}
if ($env:MTP_DEPTH) {
    if (-not $env:ATLAS_QWEN4EXP_MTP_DEPTH) { $env:ATLAS_QWEN4EXP_MTP_DEPTH = $env:MTP_DEPTH }
    if (-not $env:NUM_DRAFTS) { $env:NUM_DRAFTS = $env:MTP_DEPTH }
}
$NumDrafts = if ($env:NUM_DRAFTS) { $env:NUM_DRAFTS } else { '1' }
$LmHead = if ($env:LM_HEAD) { $env:LM_HEAD } else { 'bf16' }
$AttnProjDtype = if ($env:ATTN_PROJ_DTYPE) { $env:ATTN_PROJ_DTYPE } elseif ($env:SPEED -ne '1') { 'bf16' } else { '' }
$Stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$Log = Join-Path $Repo "out\qwen4-35b-serve-$Stamp.log"
$Fingerprint = Join-Path $Repo "out\qwen4-35b-serve-$Stamp-fingerprint.txt"
New-Item -ItemType Directory -Force (Join-Path $Repo 'out') | Out-Null
@(
    "date_utc=" + (Get-Date).ToUniversalTime().ToString('o')
    "binary=" + $Bin
    "binary_sha256=" + (Get-FileHash -Algorithm SHA256 $Bin).Hash
    "commit=" + (git -C $Repo rev-parse HEAD)
    "hip_path=" + $env:HIP_PATH
    "model=RadixArk/Qwen4-35B-A3B-NVFP4 dir=$ModelDir"
    "drafter=" + $(if ($Spec -eq 'dflash2') { if ($DraftDir) { "RadixArk/Qwen4-35B-A3B-Dflash2 dir=$DraftDir" } else { 'model_toml' } } else { "mtp num_drafts=$NumDrafts" })
    "bind=" + $BindHost + ':' + $Port
    "serve=max_seq_len:$SeqLen max_prefill_tokens:$PrefillTokens gpu_util:$Util kv:bf16 lm_head:$LmHead batch:$MaxBatch spec:$Spec ssm_slots:$SsmSlots ssm_ckpt:$SsmInterval prefix_cache:true thinking:" + $(if ($Thinking -eq 'default') { 'default(on)' } else { $Thinking }) + " request_timeout:0"
) | Out-File $Fingerprint -Encoding utf8
$HashFiles = @(
    (Join-Path $ModelDir 'config.json'),
    (Join-Path $ReleaseDir 'cuda.dll'),
    (Join-Path $ReleaseDir 'nvcuda.dll')
)
if ($DraftDir -and (Test-Path $DraftDir)) { $HashFiles += (Join-Path $DraftDir 'config.json') }
$HashFiles += @(Get-ChildItem $ReleaseDir -File | Where-Object { $_.Name -match '^(amdhip64_|amd_comgr|hiprtc)' } | ForEach-Object FullName)
$HashFiles | Where-Object { Test-Path $_ } | ForEach-Object { Get-FileHash -Algorithm SHA256 $_ } |
    Format-Table -AutoSize | Out-File $Fingerprint -Append -Encoding utf8
# NOTE: no --dangerously-allow-unresolved-kernel-lookups - this model ships a
# complete strix-hip kernel set, so the boot audit is the gate it exists for.
$ServeArgs = @(
    'serve', $ModelDir,
    '--no-fast-load', '--no-tui',
    '--model-name', 'RadixArk/Qwen4-35B-A3B-NVFP4',
    '--host', $BindHost, '--port', $Port,
    '--max-seq-len', $SeqLen, '--max-prefill-tokens', $PrefillTokens,
    '--max-batch-size', $MaxBatch,
    '--gpu-memory-utilization', $Util,
    '--kv-cache-dtype', 'bf16', '--lm-head-dtype', $LmHead,
    '--ssm-cache-slots', $SsmSlots, '--ssm-checkpoint-interval', $SsmInterval,
    '--enable-prefix-caching',
    '--request-timeout', '0'
)
if ($AttnProjDtype) { $ServeArgs += '--attn-proj-dtype', $AttnProjDtype }
if ($Spec -eq 'dflash2') {
    $ServeArgs += '--dflash'
    if ($DraftDir) { $ServeArgs += '--draft-model', $DraftDir }
    if ($env:DFLASH_GAMMA) { $ServeArgs += '--dflash-gamma', $env:DFLASH_GAMMA }
} elseif ($NumDrafts -ne '0') {
    $ServeArgs += '--speculative', '--num-drafts', $NumDrafts
}
if ($env:WEIGHT_OVERLAY) {
    $ServeArgs += '--weight-overlay', $env:WEIGHT_OVERLAY
}
# 'off' pins the engine kill switch; 'on' makes thinking the SERVER default
# (per-request off still wins); 'default' passes nothing - this checkpoint's
# template default is thinking ON.
switch ($Thinking) {
    'on' { $ServeArgs += '--default-chat-template-kwargs', (Get-ThinkingOnKwarg) }
    'off' { $ServeArgs += '--disable-thinking' }
}
# cargo/spark progress and [meminfo] diagnostics are stderr lines, not errors.
# Windows PowerShell 5.1 otherwise promotes them into NativeCommandError under
# the script-wide Stop preference and kills the serve pipeline on startup.
$ErrorActionPreference = 'Continue'
& $Bin @ServeArgs 2>&1 | Tee-Object -FilePath $Log
