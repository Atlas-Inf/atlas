# SPDX-License-Identifier: AGPL-3.0-only
# win_q38_literal_check.ps1 -- serve Qwen3.8-27B through serve-amd.ps1 exactly as a user would
# (thinking off, 64K context) and print the same 8 greedy-prompt hashes as win_q38_spec_ab.ps1.
# Matching hashes prove the shipped launcher serves the configuration that was measured:
#   -Spec mtp      must match win_q38_spec_ab.ps1's  win-mtp  GREEDY line
#   -Spec dflash2  must match win_q38_spec_ab.ps1's  dflash2  GREEDY line
#   powershell -ExecutionPolicy Bypass -File scripts\strix-windows\win_q38_literal_check.ps1 -Spec dflash2
param(
    [ValidateSet('mtp', 'dflash2')]
    [string]$Spec = 'mtp',
    [string]$Ctx = '65536',
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Port = if ($Spec -eq 'dflash2') { '8096' } else { '8081' }
if (-not $Out) { $Out = Join-Path $env:USERPROFILE ("q38lit-$Spec-" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')) }
New-Item -ItemType Directory -Force $Out | Out-Null
$Summary = Join-Path $Out 'SUMMARY.txt'
function Say($m) { $l = "[{0}] {1}" -f (Get-Date).ToUniversalTime().ToString('HH:mm:ssZ'), $m; $l | Out-File $Summary -Append -Encoding utf8; Write-Host $l }
# Same prompts, order and request shape as win_q38_spec_ab.ps1.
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
Get-Process spark -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep -Seconds 8
Say "commit $(git -C $Repo rev-parse --short=9 HEAD) spec $Spec ctx ${Ctx}: ATLAS_MAX_SEQ_LEN=$Ctx serve-amd.ps1 -Spec $Spec -Thinking off -NoSmokeTest"
$cmd = "`$env:ATLAS_MAX_SEQ_LEN='$Ctx'; & '$Repo\serve-amd.ps1' -Spec $Spec -Thinking off -NoSmokeTest"
$Log = Join-Path $Out 'serve.log'
$proc = Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', $cmd) -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" -PassThru -NoNewWindow
$up = $false
for ($i = 0; $i -lt 360; $i++) {
    Start-Sleep -Seconds 5
    if ($proc.HasExited) { break }
    try { Chat 'hi' 2 | Out-Null; $up = $true; break } catch {}
}
if (-not $up) { Say "$Spec SERVER NOT UP"; Get-Content "$Log.err", $Log -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Say "  $_" }; exit 1 }
Say "$Spec up"
$texts = foreach ($p in $Greedy) { (Chat $p 384).choices[0].message.content }
$texts | ConvertTo-Json | Out-File (Join-Path $Out 'greedy.json') -Encoding utf8
$sha = [Security.Cryptography.SHA1]::Create()
Say ("$Spec GREEDY " + (($texts | ForEach-Object { ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes([string]$_))) -replace '-', '').Substring(0, 8).ToLower() }) -join ' '))
Get-Process spark -ErrorAction SilentlyContinue | Stop-Process -Force
Say "$Spec done"
