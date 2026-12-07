# Probe (exploratory, one launch per setting): combined generation speed with N parallel sequences.
# Official b13024 llama-batched-bench, original model files, CPU only. Decides nothing; picks settings for a confirm run.
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$exe  = Join-Path $root 'tools\llama.cpp-b13024\llama-batched-bench.exe'
$lock = Join-Path $root 'TIMING_LOCK.txt'
$out  = Join-Path $PSScriptRoot 'probe'
if (Test-Path $lock) { if (((Get-Date) - (Get-Item $lock).LastWriteTime).TotalHours -lt 3) { throw 'TIMING_LOCK held' } }
Set-Content -Path $lock -Value "TIMING session2 100 tok/s probe, started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), about 8 minutes" -Encoding utf8
New-Item -ItemType Directory -Force $out | Out-Null
try {
  $runs = @(
    @{ tag='st';   file='SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'; t=4; npl='1,2,4,8,16'; ntg=128 },
    @{ tag='st';   file='SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'; t=8; npl='1,2,4,8,16'; ntg=128 },
    @{ tag='st';   file='SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'; t=6; npl='1,2,4,8,16'; ntg=128 },
    @{ tag='q3';   file='Qwen3-4B-Instruct-Q4_K_M.gguf';            t=8; npl='1,4,8,16';   ntg=64 },
    @{ tag='q3';   file='Qwen3-4B-Instruct-Q4_K_M.gguf';            t=6; npl='1,4,8,16';   ntg=64 }
  )
  foreach ($r in $runs) {
    $name = "$($r.tag)_t$($r.t)"
    $load = (Get-CimInstance Win32_Processor).LoadPercentage
    Add-Content (Join-Path $out 'load.txt') "$(Get-Date -Format 'HH:mm:ss') $name cpu_load_before=$load"
    $m = Join-Path $root "models\$($r.file)"
    $p = Start-Process -FilePath $exe -ArgumentList @('-m', "`"$m`"", '-t', $r.t, '-c', '4096', '-npp', '64', '-ntg', $r.ntg, '-npl', $r.npl, '--output-format', 'jsonl') -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $out "$name.jsonl") -RedirectStandardError (Join-Path $out "$name.log")
    Add-Content (Join-Path $out 'load.txt') "$(Get-Date -Format 'HH:mm:ss') $name exit=$($p.ExitCode)"
  }
}
finally { Remove-Item $lock -ErrorAction SilentlyContinue }
Get-Content (Join-Path $out 'load.txt')
foreach ($f in Get-ChildItem $out -Filter *.jsonl) { "== $($f.BaseName)"; Get-Content $f.FullName | Where-Object { $_ -like '{*' } | ForEach-Object { $j = $_ | ConvertFrom-Json; 'streams={0,2}  combined_tg={1,7:N1}  per_stream={2,6:N1}  pp={3,7:N1}' -f $j.pl, $j.speed_tg, ($j.speed_tg / $j.pl), $j.speed_pp } }
