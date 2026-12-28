# SPDX-License-Identifier: AGPL-3.0-only
# Serves openbmb/MiniCPM-V-4.7-35B-A3B-FP8 on Windows gfx1151 (Strix Halo).
# Called by serve-amd.ps1 -Model minicpm-v-4.7; same settings as serve-amd.sh.
# No speculation: no checkpoint ships MTP weights.
param(
    [string]$ModelDir = "$env:USERPROFILE\models\openbmb-MiniCPM-V-4.7-35B-A3B-FP8",
    [string]$BindHost = '127.0.0.1',
    [string]$Port = '8098',
    [string]$SeqLen = '32768',
    [string]$PrefillTokens = '2048',
    [string]$Util = '0.80',
    [ValidateSet('default', 'off', 'on')]
    [string]$Thinking = 'default'
)
$ErrorActionPreference = 'Stop'
if ($BindHost -in @('0.0.0.0', '::', '*')) { throw 'BindHost must be a specific local or Tailscale address.' }
$Repo = if ($env:ATLAS_REPO) { $env:ATLAS_REPO } else { (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path }
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Repo 'target\x86_64-pc-windows-msvc' }
$Bin = if ($env:ATLAS_BIN) { $env:ATLAS_BIN } else { Join-Path $TargetDir 'release\spark.exe' }
if (-not (Test-Path $Bin)) { throw "spark.exe not found: $Bin (build with build-amd.ps1)" }
if (-not $env:HIP_PATH) {
    if (Test-Path 'C:\TheRock\10.0.0') { $env:HIP_PATH = 'C:\TheRock\10.0.0' }
    else { throw 'Set HIP_PATH to the ROCm SDK/runtime root.' }
}
if (Get-Process spark -ErrorAction SilentlyContinue) { throw 'spark.exe is already running' }
if (-not $env:HOME) { $env:HOME = $env:USERPROFILE }
$env:PATH = "$(Split-Path $Bin -Parent);$env:HIP_PATH\bin;$env:PATH"
if (-not $env:RUST_LOG) { $env:RUST_LOG = 'info' }
if (-not $env:ATLAS_KV_EXTERNAL_RESERVE_GB) { $env:ATLAS_KV_EXTERNAL_RESERVE_GB = '0' }
if (-not $env:ATLAS_OOM_WATCHDOG_MB) { $env:ATLAS_OOM_WATCHDOG_MB = '400' }
if (-not $env:ATLAS_UMA_COMMIT_LIMIT_GB) { $env:ATLAS_UMA_COMMIT_LIMIT_GB = '96' }
New-Item -ItemType Directory -Force (Join-Path $Repo 'out') | Out-Null
$Log = Join-Path $Repo ("out\minicpmv47-serve-" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ') + '.log')

$ServeArgs = @(
    'serve', $ModelDir, '--no-fast-load', '--no-tui',
    '--model-name', 'openbmb/MiniCPM-V-4.7-35B-A3B-FP8',
    '--host', $BindHost, '--port', $Port,
    '--max-seq-len', $SeqLen, '--max-prefill-tokens', $PrefillTokens,
    '--gpu-memory-utilization', $Util, '--max-batch-size', '1',
    '--kv-cache-dtype', 'bf16', '--lm-head-dtype', 'nvfp4',
    '--ssm-cache-slots', '8', '--ssm-checkpoint-interval', '16',
    '--enable-prefix-caching', '--request-timeout', '0'
)
if ($Thinking -eq 'off') { $ServeArgs += '--disable-thinking' }
# Start-Process joins its arguments unquoted, so the JSON quotes are escaped here.
if ($Thinking -eq 'on') { $ServeArgs += '--default-chat-template-kwargs', '{\"enable_thinking\":true}' }

$proc = Start-Process -FilePath $Bin -ArgumentList $ServeArgs -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" -PassThru -NoNewWindow
for ($i = 0; $i -lt 450; $i++) {
    Start-Sleep -Seconds 2
    if ($proc.HasExited) { 'SERVER DIED'; Get-Content $Log, "$Log.err" -Tail 12; exit 1 }
    try {
        Invoke-WebRequest "http://${BindHost}:$Port/v1/models" -UseBasicParsing -TimeoutSec 3 | Out-Null
        "server up: openbmb/MiniCPM-V-4.7-35B-A3B-FP8 on http://${BindHost}:$Port (log $Log)"
        exit 0
    } catch {}
}
'SERVER NOT UP'; Get-Content $Log -Tail 12; exit 1
