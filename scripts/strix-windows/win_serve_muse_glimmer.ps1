# SPDX-License-Identifier: AGPL-3.0-only
# Serves meta-models/Muse-Glimmer-1.5-30B-NVFP4 on Windows gfx1151
# (Strix Halo). Dense NVFP4 text inference; no speculative
# MTP/DFlash flags exist for this model. Original architecture/kernels by
# Jason McCartney (@data-angel / Enntity).
param(
    [string]$ModelDir = "$env:USERPROFILE\models\meta-models-Muse-Glimmer-1.5-30B-NVFP4",
    [string]$BindHost = '127.0.0.1',
    [string]$Port = '8100',
    [string]$SeqLen = '32768',
    [string]$PrefillTokens = '2048',
    [string]$Util = '0.85',
    # C>1 HIP multiseq decode graphs need follow-up; default to the validated lane.
    [string]$MaxBatch = '1',
    [ValidateSet('default', 'off', 'on')]
    [string]$Thinking = 'default'
)
$ErrorActionPreference = 'Stop'
if ($BindHost -in @('0.0.0.0', '::', '*')) { throw 'BindHost must be a specific local or Tailscale address.' }
function Get-ThinkingOnKwarg {
    $legacy = ($PSVersionTable.PSVersion.Major -lt 7) -or
              ($PSVersionTable.PSVersion -lt [version]'7.3') -or
              ($PSNativeCommandArgumentPassing -eq 'Legacy')
    if ($legacy) { '{\"enable_thinking\":true}' } else { '{"enable_thinking":true}' }
}
$Repo = if ($env:ATLAS_REPO) { $env:ATLAS_REPO } else { (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path }
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Repo 'target\x86_64-pc-windows-msvc' }
$Bin = if ($env:ATLAS_BIN) { $env:ATLAS_BIN } else { Join-Path $TargetDir 'release\spark.exe' }
if (-not (Test-Path $Bin)) { throw "spark.exe not found: $Bin (build with build-amd.ps1)" }
if (-not (Test-Path $ModelDir -PathType Container)) {
    throw "no weights at $ModelDir. Fetch with: hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir `"$ModelDir`""
}
if (-not $env:HIP_PATH) {
    if (Test-Path 'C:\TheRock\10.0.0') { $env:HIP_PATH = 'C:\TheRock\10.0.0' }
    else { throw 'Set HIP_PATH to the ROCm SDK/runtime root.' }
}
if (Get-Process spark -ErrorAction SilentlyContinue) { throw 'spark.exe is already running' }
if (-not $env:HOME) { $env:HOME = $env:USERPROFILE }
$env:PATH = "$(Split-Path $Bin -Parent);$env:HIP_PATH\bin;$env:PATH"
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = '1' }
if (-not $env:RUST_LOG) { $env:RUST_LOG = 'info' }
if (-not $env:ATLAS_KV_EXTERNAL_RESERVE_GB) { $env:ATLAS_KV_EXTERNAL_RESERVE_GB = '0' }
if (-not $env:ATLAS_OOM_WATCHDOG_MB) { $env:ATLAS_OOM_WATCHDOG_MB = '400' }
if (-not $env:ATLAS_UMA_COMMIT_LIMIT_GB) { $env:ATLAS_UMA_COMMIT_LIMIT_GB = '112' }
New-Item -ItemType Directory -Force (Join-Path $Repo 'out') | Out-Null
$Log = Join-Path $Repo ("out\muse-glimmer-serve-" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ') + '.log')

# Strict kernel audit: no fallback escape hatch and no speculative flags.
$ServeArgs = @(
    'serve', $ModelDir, '--no-fast-load', '--no-tui',
    '--model-name', 'meta-models/Muse-Glimmer-1.5-30B-NVFP4',
    '--host', $BindHost, '--port', $Port,
    '--max-seq-len', $SeqLen, '--max-prefill-tokens', $PrefillTokens,
    '--gpu-memory-utilization', $Util, '--max-batch-size', $MaxBatch,
    '--kv-cache-dtype', 'bf16', '--lm-head-dtype', 'nvfp4',
    '--request-timeout', '0'
)
if ($Thinking -eq 'off') { $ServeArgs += '--disable-thinking' }
if ($Thinking -eq 'on') { $ServeArgs += '--default-chat-template-kwargs', (Get-ThinkingOnKwarg) }

$proc = Start-Process -FilePath $Bin -ArgumentList $ServeArgs -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" -PassThru -NoNewWindow
for ($i = 0; $i -lt 600; $i++) {
    Start-Sleep -Seconds 2
    if ($proc.HasExited) { 'SERVER DIED'; Get-Content $Log, "$Log.err" -Tail 16; exit 1 }
    try {
        Invoke-WebRequest "http://${BindHost}:$Port/v1/models" -UseBasicParsing -TimeoutSec 3 | Out-Null
        "server up: meta-models/Muse-Glimmer-1.5-30B-NVFP4 on http://${BindHost}:$Port (log $Log)"
        exit 0
    } catch {}
}
'SERVER NOT UP'; Get-Content $Log, "$Log.err" -Tail 16; exit 1
