# SPDX-License-Identifier: AGPL-3.0-only
# TEMPORARY, not for merge: Qwen4-35B-A3B on Windows through serve-amd.ps1 exactly as the README says.
$ErrorActionPreference = 'Continue'; $ProgressPreference = 'SilentlyContinue'
$out = "$env:RUNNER_TEMP\out"; New-Item -ItemType Directory -Force $out | Out-Null; $res = "$out\RESULTS.txt"
function Say($m) { Write-Host $m; Add-Content $res $m }
function Fetch($repo) { $m = "$env:RUNNER_TOOL_CACHE\atlas-models\$($repo -replace '/','-')"; New-Item -ItemType Directory -Force $m | Out-Null
  foreach ($f in (Invoke-RestMethod "https://huggingface.co/api/models/${repo}?blobs=true").siblings) { $p = Join-Path $m $f.rfilename; New-Item -ItemType Directory -Force (Split-Path $p) | Out-Null
    if ((Test-Path $p) -and (Get-Item $p).Length -eq $f.size) { continue }
    foreach ($try in 1..30) { curl.exe -sSfL -C - --speed-limit 100000 --speed-time 60 -o $p "https://huggingface.co/$repo/resolve/main/$($f.rfilename)"; $rc = $LASTEXITCODE
      if ((Test-Path $p) -and (Get-Item $p).Length -eq $f.size) { break }; Write-Host "$($f.rfilename) try $try curl $rc"; if ((Test-Path $p) -and (Get-Item $p).Length -gt $f.size) { Remove-Item $p }; Start-Sleep 5 }
    if (-not (Test-Path $p) -or (Get-Item $p).Length -ne $f.size) { throw "download $($f.rfilename)" } }; $m }
$m = Fetch 'RadixArk/Qwen4-35B-A3B-NVFP4'; $env:DRAFT_MODEL = Fetch 'RadixArk/Qwen4-35B-A3B-Dflash2'; Say 'models ready'
$env:ATLAS_BIN = (Get-ChildItem "$env:RUNNER_TEMP\spark-$env:GITHUB_RUN_ID" -Recurse -Filter spark.exe)[0].FullName; $env:ATLAS_GPU_UTIL = '0.66'; $u = 'http://127.0.0.1:8097'; $bad = 0
# "-lib" keeps the machine's hipBLASLt; the others run without it.
# Thinking on, thinking off and an exact tool call, against $u.
function Extra { $n = 0
  foreach ($th in $true,$false) { $b = @{model='x';temperature=0;max_tokens=1500;chat_template_kwargs=@{enable_thinking=$th};messages=@(@{role='user';content='What is 17 times 23? Answer with the number.'})} | ConvertTo-Json -Depth 10 -Compress
    $r = Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 300; $ok = $r.choices[0].message.content -match '391'; if (-not $ok) { $n++ }
    Say "thinking $th : right $ok, $($r.usage.completion_tokens) tokens, finish $($r.choices[0].finish_reason)" }
  $tool = @{type='function';function=@{name='get_weather';description='Get the weather of a city.';parameters=@{type='object';properties=@{city=@{type='string'}};required=@('city')}}}
  $b = @{model='x';temperature=0;max_tokens=1500;tools=@($tool);chat_template_kwargs=@{enable_thinking=$false};messages=@(@{role='user';content='What is the weather in Paris right now? Use the tool.'})} | ConvertTo-Json -Depth 10 -Compress
  $r = Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 300; $c = @($r.choices[0].message.tool_calls)
  $ok = ($c.Count -eq 1) -and ($c[0].function.name -eq 'get_weather') -and (($c[0].function.arguments | ConvertFrom-Json).city -match 'Paris'); if (-not $ok) { $n++ }
  Say "tool call: exact $ok, $($c[0].function.name) $($c[0].function.arguments), finish $($r.choices[0].finish_reason)"; $n }
foreach ($arm in 'mtp','dflash2') {
  $spec = $arm -replace '-lib$',''; if ($arm -like '*-lib') { Remove-Item Env:ATLAS_HIPBLASLT -ErrorAction SilentlyContinue } else { $env:ATLAS_HIPBLASLT = '0' }
  $log = "$out\serve-$arm.log"
  $p = Start-Process powershell -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err" -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','serve-amd.ps1','-Model','qwen4-35b-a3b','-Spec',$spec,'-ModelDir',$m
  $up = $false; foreach ($i in 1..240) { Start-Sleep 2; if ($p.HasExited) { break }; try { Invoke-WebRequest "$u/v1/models" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true; break } catch {} }
  Say "## $arm : server up = $up"
  if (-not $up) { $bad++; Get-Content $log,"$log.err" -Tail 20 | ForEach-Object { Say $_ } } else {
    $ErrorActionPreference = 'Continue'
    python scripts\devlab\split_kl.py dump $u "$out\text-$arm.json" README.md AGENTS.md crates/spark-server/src/scheduler/lifecycle.rs crates/spark-model/src/det_trace.rs 2>&1 | ForEach-Object { Say "$_" }
    foreach ($q in @(@('Name the capital of France and one river that runs through it.','Paris'),@('What is 17 times 23? Answer with the number.','391'),@('Write a Python function that returns the n-th Fibonacci number.','def '))) {
      $b = @{model='x';temperature=0;max_tokens=1500;messages=@(@{role='user';content=$q[0]})} | ConvertTo-Json -Depth 5 -Compress; $s = Get-Date
      $r = Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 300; $d = ((Get-Date)-$s).TotalSeconds; $ok = $r.choices[0].message.content -match [regex]::Escape($q[1]); if (-not $ok) { $bad++ }
      Say ("{0} tokens in {1:n1}s = {2:n1} tok/s, right {3}" -f $r.usage.completion_tokens,$d,($r.usage.completion_tokens/$d),$ok) }
    $bad += $(try { Extra } catch { Say "extra checks failed: $_"; 1 })
  }
  Get-Process spark -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $env:ATLAS_BIN } | Stop-Process -Force; Start-Sleep 15
  Get-Content $log | ForEach-Object { $_ -replace "$([char]27)\[[0-9;]*m",'' } | Select-String 'defaults applied|CLI defaults|KV cache:|prefix cach|snapshot|max_batch|drafter' | Select-Object -First 14 | ForEach-Object { Say $_.Line.Substring(0,[math]::Min(600,$_.Line.Length)) }
  Say "dropped launches: $((Select-String -Path "$log.err" -Pattern 'hipExtModuleLaunchKernel failed').Count)"
  Say "errors in log: $((Select-String -Path $log,"$log.err" -Pattern ' ERROR |panicked').Count)" }
Say "problems: $bad"; exit $bad
