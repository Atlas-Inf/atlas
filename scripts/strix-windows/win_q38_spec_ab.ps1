# SPDX-License-Identifier: AGPL-3.0-only
# Qwen3.8-27B speculation A/B on Windows (Strix Halo, native HIP): one arm at a time, same binary, same checkpoint,
# 64K context, thinking off. Per arm: 8 fixed greedy prompts (texts kept for a character diff), bfcl-subset (golden
# n=995 draw, run JSON + responses.jsonl kept), decode speed. Mirrors scripts/devlab/q38_spec_ab.sh's win-* arms.
#
#   .\scripts\strix-windows\win_q38_spec_ab.ps1                                  # all arms
#   .\scripts\strix-windows\win_q38_spec_ab.ps1 -Arms win-plain,win-mtp -Legs greedy
#
# Arms (serve = first_run.ps1's fp8d recipe verbatim except context):
#   win-plain      no speculation
#   win-mtp        --speculative --num-drafts 3 --mtp-quantization bf16 --mtp-vocab 100000 (what AMD measured)
#   win-mtp-exact  win-mtp + --exact-verify + ATLAS_EXACT_VERIFY=1 (verify rows take serial decode's arithmetic)
#   dflash2        win_serve_dflash2_nvfp4.ps1's DFlash2 (gamma 8, Option B), same sizing
#   linux-plain / linux-mtp / linux-dflash2   serve-amd.sh's settings on main, verbatim (the Linux-validated Qwen3.8 and
#                  DFlash2 levers: small-M FFN verify twins, W4A16 v1 + DP4A, mid-chunk SSM tail, NVFP4 lm_head, 8 SSM
#                  slots, prefix caching) -- the candidates for the Windows default
# Results: $env:USERPROFILE\q38ab-<stamp>\<arm>\ and SUMMARY.txt. A dead GPU yields a plausible score table, so every
# arm greps its bench output for inference errors and the server log for 719 faults and marks itself INVALID.
param(
    [string[]]$Arms = @('win-plain', 'win-mtp', 'win-mtp-exact', 'dflash2'),
    [string[]]$Legs = @('greedy', 'bfcl', 'speed'),
    [string]$Bin = $(if ($env:ATLAS_BIN) { $env:ATLAS_BIN } else { (Resolve-Path (Join-Path $PSScriptRoot '..\..\target\release\spark.exe') -ErrorAction SilentlyContinue).Path }),
    [string]$ModelDir = "$env:USERPROFILE\models\nvidia-Qwen3.8-27B-NVFP4",
    [string]$DraftDir = "$env:USERPROFILE\models\incoai-Qwen3.8-27B-DFlash2",
    [int]$Ctx = 65536,
    [string]$Util = '0.95',
    [int]$Port = 8081,
    # Extra env for every arm, 'K=V;K=V' (lever screens), the DFlash2 drafter window, and a suffix for the arm's
    # result directory and SUMMARY lines so screens of one arm sit side by side.
    [string]$SetEnv = '',
    [string]$DflashWindow = '0',
    [string]$DflashGamma = '8',
    [string]$Tag = ''
)
$ErrorActionPreference = 'Stop'
# `-File` hands a comma list over as one string: split it.
$Arms = @($Arms | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Legs = @($Legs | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if (-not $Bin -or -not (Test-Path $Bin)) { throw "spark.exe not found (build with build-amd.ps1 or pass -Bin)" }
if (-not (Test-Path $ModelDir)) { throw "no weights at $ModelDir (hf download nvidia/Qwen3.8-27B-NVFP4 --local-dir `"$ModelDir`")" }
if (-not $env:HIP_PATH) { if (Test-Path 'C:\TheRock\10.0.0') { $env:HIP_PATH = 'C:\TheRock\10.0.0' } }
$ReleaseDir = Split-Path (Resolve-Path $Bin).Path -Parent
$env:PATH = "$ReleaseDir;$env:HIP_PATH\bin;$env:PATH"
$env:HF_HUB_OFFLINE = '1'; $env:RUST_LOG = 'info'
if (-not $env:HOME) { $env:HOME = $env:USERPROFILE }
if (-not $env:ATLAS_HOME) { $env:ATLAS_HOME = Join-Path $env:HOME '.atlas' }
$Extra = [ordered]@{}
foreach ($kv in ($SetEnv -split ';' | Where-Object { $_ })) { $k, $v = $kv -split '=', 2; $Extra[$k.Trim()] = $v.Trim() }
$Root = Join-Path $env:USERPROFILE ("q38ab-" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))
New-Item -ItemType Directory -Force $Root | Out-Null
$Summary = Join-Path $Root 'SUMMARY.txt'
function Say([string]$m) { $l = "[{0}] {1}" -f (Get-Date).ToUniversalTime().ToString('HH:mm:ssZ'), $m; $l; Add-Content $Summary $l }
Say ("binary {0} sha256 {1}" -f $Bin, (Get-FileHash -Algorithm SHA256 $Bin).Hash.Substring(0, 12))
Say ("commit {0}" -f (git -C (Join-Path $PSScriptRoot '..\..') rev-parse --short=9 HEAD 2>$null))
Get-CimInstance Win32_VideoController | ForEach-Object { Say ("gpu {0} driver {1}" -f $_.Name, $_.DriverVersion) }
Say "hip_path $env:HIP_PATH ctx $Ctx util $Util arms $($Arms -join ',') legs $($Legs -join ',') setenv '$SetEnv' dflash_window $DflashWindow gamma $DflashGamma tag '$Tag'"

$FirstRunEnv = [ordered]@{
    ATLAS_W4A16_DP4A = '1'; ATLAS_W4A16_VARIANT = 'v1'; ATLAS_FORCE_GLOBAL_GDN = '1'; ATLAS_GDN_FP8_WEIGHTS = '1'
    ATLAS_GDN_FP8_DECODE = '1'; ATLAS_SSM_TAIL_PROTECT = '1'; ATLAS_SSM_TAIL_LEASE_TTL = '128'; ATLAS_SSM_TAIL_MIDCHUNK = '0'
    ATLAS_MTP_GATE_REPROBE = '64'; ATLAS_MTP_ACCEPT_DEBUG = '1'; ATLAS_TRACKED_MEMINFO = '1'; ATLAS_KV_EXTERNAL_RESERVE_GB = '0'
}
# serve-amd.sh on main (lines 'export ...'): the Linux recipe.
$LinuxEnv = [ordered]@{
    ATLAS_FFN_SMALLM = '0'; ATLAS_W4A16_VARIANT = 'v1'; ATLAS_W4A16_DP4A = '1'; ATLAS_SSM_TAIL_MIDCHUNK = '1'
    ATLAS_MTP_GATE_REPROBE = '64'; ATLAS_KV_EXTERNAL_RESERVE_GB = '0'
}
$Greedy = @(
    'Explain how a bloom filter works and when false positives happen.',
    'Write a Python function that merges overlapping intervals, with tests.',
    'List the planets of the solar system with one fact each, as JSON.',
    'Count from 1 to 60, separated by commas.',
    'Summarize the causes of the French Revolution in five bullet points.',
    'What is 17 * 23? Show your working.',
    'Write a haiku sequence (four haiku) about a lighthouse in winter.',
    'Describe the TCP three-way handshake and what SYN cookies protect against.'
)
$Url = "http://127.0.0.1:$Port"
function Chat($content, $maxTokens) {
    $b = @{ model = 'm'; temperature = 0; max_tokens = $maxTokens; messages = @(@{ role = 'user'; content = $content }) } | ConvertTo-Json -Depth 5
    Invoke-RestMethod "$Url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 900
}

foreach ($arm in $Arms) {
    $Dir = Join-Path $Root $arm; New-Item -ItemType Directory -Force $Dir | Out-Null
    $Log = Join-Path $Dir 'serve.log'
    foreach ($k in @($FirstRunEnv.Keys) + @($LinuxEnv.Keys) + @('ATLAS_EXACT_VERIFY', 'ATLAS_DFLASH_OPTION_B', 'ATLAS_DFLASH_CTX_WINDOW') + @($Extra.Keys)) { Remove-Item "env:$k" -ErrorAction SilentlyContinue }
    $common = @('serve', $ModelDir, '--no-fast-load', '--no-tui', '--model-name', 'm', '--host', '127.0.0.1', '--port', "$Port",
        '--max-seq-len', "$Ctx", '--max-prefill-tokens', '2048', '--gpu-memory-utilization', $Util,
        '--kv-cache-dtype', 'bf16', '--lm-head-dtype', 'bf16', '--max-batch-size', '1', '--disable-thinking')
    $skip = $false; $args2 = @()
    switch ($arm) {
        { $_ -like 'win-*' } {
            foreach ($k in $FirstRunEnv.Keys) { Set-Item "env:$k" $FirstRunEnv[$k] }
            $args2 = $common + @('--vision-max-pixels', '262144', '--disable-tool-grammar', 'true',
                '--ssm-cache-slots', '64', '--ssm-checkpoint-interval', '16', '--request-timeout', '0')
            $mtp = @('--speculative', '--num-drafts', '3', '--mtp-quantization', 'bf16', '--mtp-vocab', '100000')
            if ($arm -eq 'win-mtp') { $args2 += $mtp }
            elseif ($arm -eq 'win-mtp-exact') { $env:ATLAS_EXACT_VERIFY = '1'; $args2 += $mtp + @('--exact-verify') }
            elseif ($arm -ne 'win-plain') { Say "$arm unknown arm, skipped"; $skip = $true }
        }
        { $_ -like 'linux-*' } {
            foreach ($k in $LinuxEnv.Keys) { Set-Item "env:$k" $LinuxEnv[$k] }
            $lu = if ($arm -eq 'linux-dflash2') { '0.80' } else { '0.88' }
            $args2 = @('serve', $ModelDir, '--no-fast-load', '--no-tui', '--model-name', 'm', '--host', '127.0.0.1', '--port', "$Port",
                '--max-seq-len', "$Ctx", '--max-prefill-tokens', '2048', '--gpu-memory-utilization', $lu,
                '--kv-cache-dtype', 'bf16', '--lm-head-dtype', 'nvfp4', '--max-batch-size', '1',
                '--ssm-cache-slots', '8', '--ssm-checkpoint-interval', '16', '--dangerously-allow-unresolved-kernel-lookups',
                '--disable-thinking', '--request-timeout', '0', '--enable-prefix-caching')
            if ($arm -eq 'linux-mtp') { $args2 += @('--speculative', '--num-drafts', '3') }
            elseif ($arm -eq 'linux-dflash2') {
                if (-not (Test-Path $DraftDir)) { Say "linux-dflash2 skipped: no drafter at $DraftDir"; $skip = $true }
                $env:ATLAS_DFLASH_OPTION_B = '1'; $env:ATLAS_DFLASH_CTX_WINDOW = "$Ctx"
                $args2 += @('--dflash', '--draft-model', $DraftDir)
            }
            elseif ($arm -ne 'linux-plain') { Say "$arm unknown arm, skipped"; $skip = $true }
        }
        'dflash2' {
            if (-not (Test-Path $DraftDir)) { Say "dflash2 skipped: no drafter at $DraftDir"; $skip = $true }
            $env:ATLAS_DFLASH_OPTION_B = '1'; $env:ATLAS_DFLASH_CTX_WINDOW = "$Ctx"; $env:ATLAS_MTP_ACCEPT_DEBUG = '1'
            $env:ATLAS_KV_EXTERNAL_RESERVE_GB = '0'
            $args2 = $common + @('--dflash', '--draft-model', $DraftDir, '--dflash-gamma', $DflashGamma, '--dflash-window-size', $DflashWindow,
                '--ssm-cache-slots', '64', '--ssm-checkpoint-interval', '16', '--enable-prefix-caching', '--request-timeout', '900')
        }
        default { Say "$arm unknown arm, skipped"; $skip = $true }
    }
    # `continue` inside a switch only leaves the switch, hence the flag.
    if ($skip -or $args2.Count -eq 0) { continue }
    foreach ($k in $Extra.Keys) { Set-Item "env:$k" $Extra[$k] }
    $arm = "$arm$Tag"; $Dir = Join-Path $Root $arm; New-Item -ItemType Directory -Force $Dir | Out-Null; $Log = Join-Path $Dir 'serve.log'
    Get-Process spark -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep -Seconds 8
    Say "$arm serve: spark $($args2 -join ' ')"
    $proc = Start-Process -FilePath $Bin -ArgumentList $args2 -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" -PassThru -NoNewWindow
    $up = $false
    for ($i = 0; $i -lt 360; $i++) {
        Start-Sleep -Seconds 5
        if ($proc.HasExited) { break }
        try { Chat 'hi' 2 | Out-Null; $up = $true; break } catch {}
    }
    if (-not $up) { Say "$arm SERVER NOT UP"; Get-Content "$Log.err" -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Say "  $_" }; continue }
    Say "$arm up"
    if ($Legs -contains 'greedy') {
        $texts = foreach ($p in $Greedy) { (Chat $p 384).choices[0].message.content }
        $texts | ConvertTo-Json | Out-File (Join-Path $Dir 'greedy.json') -Encoding utf8
        $sha = [Security.Cryptography.SHA1]::Create()
        Say ("$arm GREEDY " + (($texts | ForEach-Object { ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes([string]$_))) -replace '-', '').Substring(0, 8).ToLower() }) -join ' '))
    }
    if ($Legs -contains 'bfcl') {
        $bj = Join-Path $Dir 'bfcl.json'
        & $Bin benchmark run bfcl-subset --url $Url --model m --yes --format json --quiet --no-fail-on-verdict 2> (Join-Path $Dir 'bfcl.stderr') | Out-File $bj -Encoding utf8
        try {
            $d = Get-Content $bj -Raw | ConvertFrom-Json
            Say ("$arm BFCL " + (($d.frame.summary | ForEach-Object { "$($_.label)=$($_.value)" }) -join ' '))
            foreach ($r in $d.frame.table.rows) { Add-Content (Join-Path $Dir 'bfcl-rows.txt') (($r | ForEach-Object { $_.text }) -join ' | ') }
        } catch { Say "$arm BFCL json unreadable: $_" }
        $resp = Get-ChildItem (Join-Path $env:ATLAS_HOME 'runs') -Recurse -Filter responses.jsonl -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($resp) { Copy-Item $resp.FullName (Join-Path $Dir 'responses.jsonl'); Say "$arm responses $($resp.FullName)" }
        if (Select-String -Path (Join-Path $Dir 'bfcl.stderr'), $bj -Pattern 'Error during inference|forcibly closed|actively refused' -Quiet) { Say "$arm BFCL INVALID (inference errors)" }
    }
    if ($Legs -contains 'speed') {
        # AMD's speed table (decode C1; cold prefill 2K / 8K / 16K), scripts/devlab/q38_speed.py, stdlib python.
        $py = (Get-Command python -ErrorAction SilentlyContinue).Source
        if ($py) {
            & $py (Join-Path $PSScriptRoot '..\devlab\q38_speed.py') $Port $arm m 2>&1 | Out-File (Join-Path $Dir 'speed.txt') -Encoding utf8
            Get-Content (Join-Path $Dir 'speed.txt') | Where-Object { $_ -like 'TABLE*' } | ForEach-Object { Say "$arm $_" }
        } else { Say "$arm speed skipped: no python on PATH" }
    }
    if (Select-String -Path $Log, "$Log.err" -Pattern 'status 719|hipErrorLaunchFailure|context is destroyed|panicked' -Quiet) { Say "$arm SERVER FAULT logged: results INVALID" }
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 10
    Say "$arm done"
}
Say "ALL DONE -> $Root"
