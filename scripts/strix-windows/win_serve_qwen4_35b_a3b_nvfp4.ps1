# SPDX-License-Identifier: AGPL-3.0-only
# Serves nvidia/Qwen4-35B-A3B-NVFP4 (+ RadixArk/Qwen4-35B-A3B-Dflash2) on
# Windows gfx1151 (Strix Halo) - the Qwen4 35B MoE / GDN hybrid: MTP K=2 by
# default (-Spec mtp), DFlash2 gamma=8 with -Spec dflash2.
#
# THE ENGINE OWNS THE RECIPE: spark.exe recognizes Qwen4-35B-A3B NVFP4 and
# applies its tested Windows profile itself
# (crates/spark-server/src/main_modules/serve_phases/qwen4_defaults/strix.rs):
# MTP K=2, util 0.75, 40960 context, 4096 prefill, batch 8, 8 SSM slots at
# interval 2048, prefix caching, request timeout 0, BF16 KV + lm_head,
# --no-fast-load, and the ATLAS_* decode / DFlash2 levers. The boot log lines
# "Qwen4-35B-A3B strix-hip ..." list every value it applied. This script only
# does what the engine cannot: paths, the HIP runtime, the UMA ceiling, the
# RAM probe, and forwarding the parameters you pass explicitly.
#
# RECIPE FACTS:
#   * MEMORY: under the WDDM 84.5 GiB commit wall with VGM 32 GB (see
#     win_serve_flashnext_nvfp4.ps1's header - set VGM with
#     scripts/strix-windows/vgmctl/), util 0.75 leaves ~58 GiB pre-KV +
#     ~14 GiB KV = ~72 GiB committed. ATLAS_UMA_COMMIT_LIMIT_GB=96 matches
#     what VGM 32 exposes to the HIP shim; it is a REPORTED ceiling, not a
#     budget - the wall stays the real constraint. At any other VGM this
#     script leaves it unset and uses util 0.95. It stays HERE: the shim
#     reads it through the C runtime's getenv, which only sees the
#     environment the process started with.
#   * SSM: the engine's interval 2048 (blocks) means 32768-token blocks,
#     which avoids Marconi snapshot-pool exhaustion during 32K-40K prefills
#     while prompt-tail snapshots still land (prefill_b/save_checkpoint.rs).
#   * KERNELS: the strix-hip set covers this model with ZERO unresolved
#     lookups, so --dangerously-allow-unresolved-kernel-lookups is NOT passed
#     - the boot kernel audit stays strict, and any new unresolved lookup
#     fails the boot instead of serving a silent fallback.
#   * SPEC: MTP at K=2 (num-drafts 1) beats K=4 on Strix; NUM_DRAFTS=3
#     overrides, NUM_DRAFTS=0 passes --no-spec. -Spec dflash2 resolves the drafter from MODEL.toml
#     [dflash] (RadixArk/Qwen4-35B-A3B-Dflash2, gamma=8, window_size=2048)
#     when -DraftDir and $env:DRAFT_MODEL are both unset; DFLASH_GAMMA
#     forwards to --dflash-gamma.
#   * THINKING: the checkpoint default is thinking ON, so 'default' passes
#     nothing. Resolution: explicit -Thinking > ATLAS_THINKING >
#     DISABLE_THINKING=1 > 'default'.
#   * -BindHost defaults to 127.0.0.1; wildcard binds are refused.
#   * -SeqLen, -PrefillTokens, -MaxBatch, -Util, -SsmSlots, -SsmInterval and
#     $env:LM_HEAD are forwarded only when given; empty = the engine value.
#
#   powershell -ExecutionPolicy Bypass -File .\win_serve_qwen4_35b_a3b_nvfp4.ps1
#   powershell -ExecutionPolicy Bypass -File .\win_serve_qwen4_35b_a3b_nvfp4.ps1 -Spec dflash2
[CmdletBinding()]
param(
    [string]$BindHost = '127.0.0.1',
    [string]$Port = '8097',
    [ValidateSet('mtp', 'dflash2')]
    [string]$Spec = 'mtp',
    # Sizing overrides: '' (default) leaves the engine's Qwen4 value.
    [string]$SeqLen = '',
    [string]$PrefillTokens = '',
    [string]$MaxBatch = '',
    [string]$Util = '',
    [string]$SsmSlots = '',
    [string]$SsmInterval = '',
    [string]$ModelDir = "$env:USERPROFILE\models\nvidia-Qwen4-35B-A3B-NVFP4",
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
# Host env the engine cannot set itself. Every value is if-unset, so a
# caller-set env always wins.
if ((Test-Path $ModelDir) -and ($Spec -ne 'dflash2' -or ($DraftDir -and (Test-Path $DraftDir)))) {
    if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = '1' }
}
if (-not $env:RUST_LOG) { $env:RUST_LOG = 'info' }
# Read by the HIP shim via the CRT getenv: must be in the env at process start.
# The 96 GB ceiling only exists with VGM at 32 GB. At the stock setting Windows
# gives the GPU about 63 GB, which the shim works out itself; the model then
# needs nearly all of it.
if (-not $env:ATLAS_UMA_COMMIT_LIMIT_GB) {
    $vgm = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue |
        ForEach-Object { $_.'HardwareInformation.qwMemorySize' } | Measure-Object -Maximum).Maximum / 1GB
    if ($vgm -ge 24 -and $vgm -le 40) { $env:ATLAS_UMA_COMMIT_LIMIT_GB = '96' }
    else {
        if (-not $env:ATLAS_TRACKED_MEMINFO) { $env:ATLAS_TRACKED_MEMINFO = '1' }
        if (-not $Util) { $Util = '0.95' }
        Write-Host ("VGM is {0:n1} GB: serving within the GPU memory of that setting. Set VGM to 32 GB (scripts/strix-windows/vgmctl) for more context memory." -f $vgm)
    }
}
# MTP acceptance telemetry in the log: a debug aid, not an engine default.
if (-not $env:ATLAS_MTP_ACCEPT_DEBUG) { $env:ATLAS_MTP_ACCEPT_DEBUG = '1' }
# 64 GB hosts: the memory-neutral UNIFIED MoE layout (the engine does the
# Linux /proc/meminfo twin of this probe itself).
if (-not $env:ATLAS_MOE_TRANSPOSE_SAFETY_MB) {
    try {
        $ramGb = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
        if ($ramGb -gt 0 -and $ramGb -lt 96) { $env:ATLAS_MOE_TRANSPOSE_SAFETY_MB = '20480' }
    } catch {}
}
# Default (SPEED=0): the engine's checkpoint-preserving recipe keeps BF16
# attention, router, shared expert, GDN, mHC, and lm_head. SPEED=1 explicitly
# opts into the lossy decode preset; explicit env always wins.
if ($env:SPEED -eq '1') {
    if (-not $env:LM_HEAD) { $env:LM_HEAD = 'fp8' }
    if (-not $env:ATTN_PROJ_DTYPE) { $env:ATTN_PROJ_DTYPE = 'nvfp4' }
    if (-not $env:ATLAS_QWEN4EXP_FP8_GDN) { $env:ATLAS_QWEN4EXP_FP8_GDN = '0' }
    if (-not $env:ATLAS_QWEN4EXP_BF16_GDN) { $env:ATLAS_QWEN4EXP_BF16_GDN = '0' }
    if (-not $env:ATLAS_QWEN4EXP_NVFP4_GDN_DECODE) { $env:ATLAS_QWEN4EXP_NVFP4_GDN_DECODE = '1' }
    if (-not $env:ATLAS_QWEN4EXP_FP8_MHC) { $env:ATLAS_QWEN4EXP_FP8_MHC = '1' }
}
if ($env:MTP_DEPTH) {
    if (-not $env:ATLAS_QWEN4EXP_MTP_DEPTH) { $env:ATLAS_QWEN4EXP_MTP_DEPTH = $env:MTP_DEPTH }
    if (-not $env:NUM_DRAFTS) { $env:NUM_DRAFTS = $env:MTP_DEPTH }
}
$ModelName = if ($env:ATLAS_MODEL_NAME) { $env:ATLAS_MODEL_NAME } else { 'nvidia/Qwen4-35B-A3B-NVFP4' }
# NOTE: no --dangerously-allow-unresolved-kernel-lookups - this model ships a
# complete strix-hip kernel set, so the boot audit is the gate it exists for.
$ServeArgs = @(
    'serve', $ModelDir, '--no-tui',
    '--model-name', $ModelName,
    '--host', $BindHost, '--port', $Port
)
# Overrides, forwarded only when given (a passed flag replaces the engine value).
$Overrides = [ordered]@{
    '--max-seq-len' = $SeqLen
    '--max-prefill-tokens' = $PrefillTokens
    '--max-batch-size' = $MaxBatch
    '--gpu-memory-utilization' = $Util
    '--ssm-cache-slots' = $SsmSlots
    '--ssm-checkpoint-interval' = $SsmInterval
    '--lm-head-dtype' = $env:LM_HEAD
    '--attn-proj-dtype' = $env:ATTN_PROJ_DTYPE
}
foreach ($flag in $Overrides.Keys) {
    if ($Overrides[$flag]) { $ServeArgs += $flag, $Overrides[$flag] }
}
# Speculation: the engine turns on MTP (num_drafts 1) by itself.
if ($Spec -eq 'dflash2') {
    $ServeArgs += '--dflash'
    if ($DraftDir) { $ServeArgs += '--draft-model', $DraftDir }
    if ($env:DFLASH_GAMMA) { $ServeArgs += '--dflash-gamma', $env:DFLASH_GAMMA }
} elseif ($env:NUM_DRAFTS -eq '0') {
    $ServeArgs += '--no-spec'
} elseif ($env:NUM_DRAFTS) {
    $ServeArgs += '--speculative', '--num-drafts', $env:NUM_DRAFTS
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
    "model=$ModelName dir=$ModelDir"
    "drafter=" + $(if ($Spec -eq 'dflash2') { if ($DraftDir) { "RadixArk/Qwen4-35B-A3B-Dflash2 dir=$DraftDir" } else { 'model_toml' } } else { 'mtp num_drafts=' + $(if ($env:NUM_DRAFTS) { $env:NUM_DRAFTS } else { 'engine' }) })
    "bind=" + $BindHost + ':' + $Port
    "thinking=" + $(if ($Thinking -eq 'default') { 'default(on)' } else { $Thinking })
    # Everything not listed here is the engine's Qwen4 profile; see the log.
    "serve_args=" + ($ServeArgs -join ' ')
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
# cargo/spark progress and [meminfo] diagnostics are stderr lines, not errors.
# Windows PowerShell 5.1 otherwise promotes them into NativeCommandError under
# the script-wide Stop preference and kills the serve pipeline on startup.
$ErrorActionPreference = 'Continue'
& $Bin @ServeArgs 2>&1 | Tee-Object -FilePath $Log
