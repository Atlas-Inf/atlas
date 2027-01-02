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
$m = Fetch 'nvidia/Qwen4-35B-A3B-NVFP4'; $env:DRAFT_MODEL = Fetch 'RadixArk/Qwen4-35B-A3B-Dflash2'; Say 'models ready'
$u = 'http://127.0.0.1:8097'; $bad = 0
# main and the combined batch in turn at the machine's own memory setting. The new one runs without any override.
foreach ($arm in 'old-mtp-1','new-mtp-1','new-dflash2-1','old-dflash2-1','new-mtp-2','old-mtp-2') {
  $build, $spec, $null = $arm -split '-'
  # The old build fails its multiplies with this machine's hipBLASLt.
  $env:ATLAS_BIN = (Get-ChildItem "$env:RUNNER_TEMP\spark-$env:GITHUB_RUN_ID\$build" -Recurse -Filter spark.exe)[0].FullName
  $log = "$out\serve-$arm.log"
  $p = Start-Process powershell -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err" -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','serve-amd.ps1','-Model','qwen4-35b-a3b','-Spec',$spec,'-ModelDir',$m
  $up = $false; foreach ($i in 1..240) { Start-Sleep 2; if ($p.HasExited) { break }; try { Invoke-WebRequest "$u/v1/models" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true; break } catch {} }
  Say "## $arm : server up = $up"; if (-not $up) { $bad++ } else {
    foreach ($q in 'Hi.','Write a Python function that returns the n-th Fibonacci number.','Write a Python function that merges two sorted lists.','Explain how a hash table handles collisions.','Write a Python function that returns the n-th Fibonacci number.') {
      $b = @{model='x';temperature=0;max_tokens=600;messages=@(@{role='user';content=$q})} | ConvertTo-Json -Depth 5 -Compress; $s = Get-Date
      $r = Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 300; $d = ((Get-Date)-$s).TotalSeconds
      Say ("{0} tokens in {1:n1}s = {2:n1} tok/s | {3}" -f $r.usage.completion_tokens,$d,($r.usage.completion_tokens/$d),$q); Add-Content "$out\answers-$arm.txt" "### $q`n$($r.choices[0].message.content)`n" }
    # Scores of real text, compared between the builds afterwards.
    $k = 0; foreach ($f in 'README.md','AGENTS.md','CONTRIBUTING.md','docs\gate-queue-protocol.md','crates\spark-server\src\scheduler\rollback.rs') { $k++
      $x = (Get-Content $f -Raw -Encoding UTF8) -replace '[^\x20-\x7E\n]',''; $x = $x.Substring(0,[math]::Min(9000,$x.Length))
      $b = @{model='x';prompt=$x;max_tokens=1;temperature=0;echo=$true;logprobs=5} | ConvertTo-Json -Compress
      Invoke-WebRequest "$u/v1/completions" -Method Post -ContentType 'application/json' -Body $b -UseBasicParsing -TimeoutSec 300 -OutFile "$out\text-$arm-$k.json" }
    # Thinking off, one exact tool call, a stop string inside a tool call, and a fact hidden in a long prompt.
    function Ask($h) { Invoke-RestMethod "$u/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ($h | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 600 }
    $off = @{enable_thinking=$false}
    $r = Ask @{model='x';temperature=0;max_tokens=256;messages=@(@{role='user';content='What is 17*23? Reply with just the number.'})}
    $ok = $r.choices[0].message.content -match '391'; if (-not $ok) { $bad++ }; Say "thinking on: ok=$ok"
    $r = Ask @{model='x';temperature=0;max_tokens=64;chat_template_kwargs=$off;messages=@(@{role='user';content='What is the capital of France? One word.'})}
    $ok = $r.choices[0].message.content -match 'Paris' -and -not $r.choices[0].message.reasoning_content; if (-not $ok) { $bad++ }; Say "thinking off: ok=$ok"
    $tool = @(@{type='function';function=@{name='write_file';description='Write a file';parameters=@{type='object';properties=@{path=@{type='string'};content=@{type='string'}};required=@('path','content')}}})
    $q = 'Use write_file to save exactly the text print("hello") to hello.py.'
    $r = Ask @{model='x';temperature=0;max_tokens=300;chat_template_kwargs=$off;tools=$tool;messages=@(@{role='user';content=$q})}
    $c = @($r.choices[0].message.tool_calls)[0]; $a = $null; if ($c) { $a = $c.function.arguments | ConvertFrom-Json }
    $ok = $c.function.name -eq 'write_file' -and $a.path -match 'hello\.py$' -and $a.content.Trim() -eq 'print("hello")'; if (-not $ok) { $bad++ }; Say "tool call: ok=$ok $($c.function.arguments)"
    $r = Ask @{model='x';temperature=0;max_tokens=300;chat_template_kwargs=$off;tools=$tool;stop=@('print');messages=@(@{role='user';content=$q})}
    $n = @($r.choices[0].message.tool_calls | Where-Object { $_ }).Count; $ok = $n -eq 0 -and $r.choices[0].finish_reason -eq 'stop'
    Say "stop string in a call: calls=$n finish=$($r.choices[0].finish_reason) ok=$ok"; if (-not $ok -and $build -eq 'new') { $bad++ }
    $line = 'The harbour logs list ships, weather and cargo for each quiet morning of the year. '; $t = ($line * 500) + 'The secret code is 7419. ' + ($line * 300)
    $s = Get-Date; $r = Ask @{model='x';temperature=0;max_tokens=32;chat_template_kwargs=$off;messages=@(@{role='user';content="$t What is the secret code? Reply with just the number."})}
    $ok = $r.choices[0].message.content -match '7419'; if (-not $ok) { $bad++ }; Say ("long prompt: ok={0} {1} tokens in {2:n1}s" -f $ok,$r.usage.prompt_tokens,((Get-Date)-$s).TotalSeconds)
    # Different prompts at once.
    $top = 'a harbour','a mountain railway','volcanoes','the history of paper','bees','tides','chess openings','how bread rises'
    foreach ($n in 1,4,8,8) { $ca = @('-sS','-Z','--parallel-immediate'); foreach ($i in 0..($n-1)) { if ($i) { $ca += '--next' }
        [IO.File]::WriteAllText("$out\b$i.json", (@{model='x';temperature=0;max_tokens=256;chat_template_kwargs=$off;messages=@(@{role='user';content="Write a long detailed essay about $($top[$i])."})} | ConvertTo-Json -Depth 6 -Compress))
        $ca += '-H','Content-Type: application/json','-d',"@$out\b$i.json",'-o',"$out\together-$arm-$n-$i.json","$u/v1/chat/completions" }
      $s = Get-Date; curl.exe @ca; $d = ((Get-Date)-$s).TotalSeconds; $k = 0; foreach ($i in 0..($n-1)) { $k += (Get-Content "$out\together-$arm-$n-$i.json" -Raw | ConvertFrom-Json).usage.completion_tokens }
      Say ("together {0}: {1} tokens in {2:n1}s = {3:n1} tok/s" -f $n,$k,$d,($k/$d)); if ($k -lt 100*$n) { $bad++ } }
    Say "failed launches: $(@(Select-String -Path "$log.err",$log -Pattern 'LaunchKernel failed').Count)"
    $o = Get-CimInstance Win32_OperatingSystem; Say "free RAM $([math]::Round($o.FreePhysicalMemory/1MB,1)) GB" }
  Select-String -Path $log -Pattern 'selected [A-Z_]+','KV cache: .* budget' | ForEach-Object { Say $_.Matches[0].Value }
  Get-Process spark -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $env:ATLAS_BIN } | Stop-Process -Force; Start-Sleep 15 }
Say "$env:COMPUTERNAME problems: $bad"; exit $bad
