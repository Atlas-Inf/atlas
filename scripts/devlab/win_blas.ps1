# SPDX-License-Identifier: AGPL-3.0-only
# TEMPORARY, not for merge: the same binary with the machine's hipBLASLt (arm lib) and without it (arm nolib).
$ErrorActionPreference = 'Continue'; $ProgressPreference = 'SilentlyContinue'
$out = "$env:RUNNER_TEMP\out"; New-Item -ItemType Directory -Force $out | Out-Null; $res = "$out\RESULTS.txt"
function Say($m) { Write-Host $m; Add-Content $res $m }
$root = if ($env:RUNNER_TOOL_CACHE) { $env:RUNNER_TOOL_CACHE } else { $env:RUNNER_TEMP }
$m = "$root\atlas-models\nvidia-Qwen3.8-27B-NVFP4"; New-Item -ItemType Directory -Force $m | Out-Null
$t = Get-Date; $hf = 'https://huggingface.co'
foreach ($f in (Invoke-RestMethod "$hf/api/models/nvidia/Qwen3.8-27B-NVFP4?blobs=true").siblings) {
  $p = Join-Path $m $f.rfilename; New-Item -ItemType Directory -Force (Split-Path $p) | Out-Null
  if ((Test-Path $p) -and (Get-Item $p).Length -eq $f.size) { continue }
  foreach ($try in 1..30) { curl.exe -sSfL -C - --speed-limit 100000 --speed-time 60 -o $p "$hf/nvidia/Qwen3.8-27B-NVFP4/resolve/main/$($f.rfilename)"; $rc = $LASTEXITCODE
    if ((Test-Path $p) -and (Get-Item $p).Length -eq $f.size) { break }; Write-Host "$($f.rfilename) try $try curl $rc"; if ((Test-Path $p) -and (Get-Item $p).Length -gt $f.size) { Remove-Item $p }; Start-Sleep 5 }
  if (-not (Test-Path $p) -or (Get-Item $p).Length -ne $f.size) { throw "download $($f.rfilename)" } }
Say "model ready in $([int]((Get-Date)-$t).TotalSeconds)s"
$env:ATLAS_BIN = (Get-ChildItem "$env:RUNNER_TEMP\spark" -Recurse -Filter spark.exe)[0].FullName
$env:ATLAS_MODEL_DIR = $m; $env:ATLAS_MAX_SEQ_LEN = '8192'; $u = 'http://127.0.0.1:8081'
function Ask($p) { $b = @{model='x';temperature=0;max_tokens=300;messages=@(@{role='user';content=$p})} | ConvertTo-Json -Depth 5 -Compress
  $s = Get-Date; $r = Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 300
  [pscustomobject]@{Text=($r.choices[0].message.content -replace '\s+',' '); N=$r.usage.prompt_tokens; Ms=[int]((Get-Date)-$s).TotalMilliseconds} }
foreach ($n in 'nolib','lib','nolib2','lib2') {
  if ($n -like 'nolib*') { $env:ATLAS_HIPBLASLT = '0' } else { Remove-Item Env:ATLAS_HIPBLASLT -ErrorAction SilentlyContinue }
  $log = "$out\serve-$n.log"
  $p = Start-Process powershell -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err" -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\strix-windows\first_run.ps1','-Phase','serve','-NoSmokeTest'
  $up = $false; foreach ($i in 1..240) { Start-Sleep 2; if ($p.HasExited) { break }; try { Invoke-WebRequest "$u/v1/models" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true; break } catch {} }
  Say "## $n : server up = $up"
  if ($up) {
    foreach ($e in 30, 90) { foreach ($k in 1,5,9) { $q = "Run $k. " + ((0..($e-1) | ForEach-Object { "Entry ${_}: crate $($_*7%11) weighs $($_*37%91) kg." }) -join ' ') + ' What does entry 20 weigh?'
      $a = Ask $q; Say "$($a.N) tokens, $($a.Ms) ms, right answer (12 kg) $($a.Text -match '\b12\b') | $($a.Text.Substring(0,[math]::Min(220,$a.Text.Length)))" } }
    Get-Process spark | ForEach-Object { $_.Modules } | Where-Object { $_.ModuleName -match 'amdhip64|blaslt|cublas|nvcuda' } | ForEach-Object { Say "loaded $($_.FileName) $($_.FileVersionInfo.FileVersion)" } }
  Get-Process spark -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $env:ATLAS_BIN } | Stop-Process -Force; Start-Sleep 15
  Say "dropped launches: $((Select-String -Path "$log.err" -Pattern 'hipExtModuleLaunchKernel failed').Count)" }
exit 0
