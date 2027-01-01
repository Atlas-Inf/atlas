# SPDX-License-Identifier: AGPL-3.0-only
# TEMPORARY, not for merge: #562 and #563 on Windows. Arm "off" is the shipped first_run.ps1; arm "on" adds the prefix cache.
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
$out = "$env:RUNNER_TEMP\out"; New-Item -ItemType Directory -Force $out | Out-Null; $res = "$out\RESULTS.txt"
function Say($m) { Write-Host $m; Add-Content $res $m }
$root = if ($env:RUNNER_TOOL_CACHE) { $env:RUNNER_TOOL_CACHE } else { $env:RUNNER_TEMP }
$m = "$root\atlas-models\nvidia-Qwen3.8-27B-NVFP4"; New-Item -ItemType Directory -Force $m | Out-Null
$t = Get-Date; $hf = 'https://huggingface.co'
foreach ($f in (Invoke-RestMethod "$hf/api/models/nvidia/Qwen3.8-27B-NVFP4?blobs=true").siblings) {
  $p = Join-Path $m $f.rfilename; New-Item -ItemType Directory -Force (Split-Path $p) | Out-Null
  if ((Test-Path $p) -and (Get-Item $p).Length -eq $f.size) { continue }
  curl.exe -sfL --retry 5 -o $p "$hf/nvidia/Qwen3.8-27B-NVFP4/resolve/main/$($f.rfilename)"; if ($LASTEXITCODE) { throw "download $($f.rfilename)" } }
Say "model ready in $([int]((Get-Date)-$t).TotalSeconds)s"
$env:ATLAS_BIN = (Get-ChildItem "$env:RUNNER_TEMP\spark-$env:GITHUB_RUN_ID" -Recurse -Filter spark.exe)[0].FullName
$env:ATLAS_MODEL_DIR = $m; $env:ATLAS_MAX_SEQ_LEN = '8192'; $u = 'http://127.0.0.1:8081'
$first = Get-Content scripts\strix-windows\first_run.ps1 -Raw
$flag = "'--request-timeout', '0'"; if (-not $first.Contains($flag)) { throw 'first_run.ps1 changed' }
Set-Content scripts\strix-windows\first_run_cache.ps1 $first.Replace($flag, "$flag`n        '--enable-prefix-caching'")
function Ask($p) { $b = @{model='x';temperature=0;max_tokens=300;messages=@(@{role='user';content=$p})} | ConvertTo-Json -Depth 5 -Compress
  $s = Get-Date; $r = Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 300
  [pscustomobject]@{Text=$r.choices[0].message.content; N=$r.usage.prompt_tokens; Cached=[int]$r.usage.prompt_tokens_details.cached_tokens; Ms=[int]((Get-Date)-$s).TotalMilliseconds} }
$ans = @{}; $bad = 0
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
foreach ($arm in @(@('off','first_run.ps1'), @('on','first_run_cache.ps1'))) {
  $n = $arm[0]; $log = "$out\serve-$n.log"
  $p = Start-Process powershell -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err" -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"scripts\strix-windows\$($arm[1])",'-Phase','serve','-NoSmokeTest'
  $up = $false; foreach ($i in 1..240) { Start-Sleep 2; if ($p.HasExited) { break }; try { Invoke-WebRequest "$u/v1/models" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true; break } catch {} }
  Say "## prefix cache $n : server up = $up"
  if (-not $up) { Get-Content $log,"$log.err" -Tail 15 | ForEach-Object { Say $_ }; $bad++ } else {
    $ans[$n] = @()
    foreach ($k in 1..18) { $q = "Run $k. " + ((0..89 | ForEach-Object { "Entry ${_}: crate $($_*7%11) weighs $($_*37%91) kg." }) -join ' ') + (' ok' * $k) + ' What does entry 40 weigh?'
      $a = Ask $q; $b = Ask $q; $ans[$n] += $a.Text; $ok = ($a.Text -match '24') -and ($b.Text -match '24'); if (-not $ok) { $bad++ }
      if ($n -eq 'on' -and $b.Cached -eq 0) { $bad++ }
      Say "$($a.N) tokens (mod 16 = $($a.N % 16)) first $($a.Ms) ms, repeat $($b.Ms) ms, $($b.Cached) cached, right answer $ok | $(($a.Text -replace '\s+',' ')) || $(if ($a.Text -eq $b.Text) { 'repeat same' } else { $b.Text -replace '\s+',' ' })" }
    $c = Ask 'Name the capital of France and one river that runs through it.'; Say "plain question: $($c.Text)"; if ($c.Text -notmatch 'Paris') { $bad++ }
    $bad += $(try { Extra } catch { Say "extra checks failed: $_"; 1 }) }
  Get-Process spark -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $env:ATLAS_BIN } | Stop-Process -Force; Start-Sleep 15
  Get-Content $log | ForEach-Object { $_ -replace "$([char]27)\[[0-9;]*m",'' } | Select-String 'snapshot slot|SSM snapshot|KV cache:|blocks|MB for' | Select-Object -First 8 | ForEach-Object { Say $_.Line.Substring(0,[math]::Min(260,$_.Line.Length)) }
  Say "errors in log: $((Select-String -Path $log,"$log.err" -Pattern ' ERROR |panicked').Count)" }
if ($ans['off'] -and $ans['on']) { Say "first answers alike, cache off vs on: $((0..17 | Where-Object { $ans['off'][$_] -eq $ans['on'][$_] }).Count) of 18" }
Say "problems: $bad"; exit $bad
