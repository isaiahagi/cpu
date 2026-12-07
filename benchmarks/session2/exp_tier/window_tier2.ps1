# Repeat timing window for exp_tier. Runs tier_ab2.py (rule in README.md, section "Repeat timing run: rules", written before
# this run), then deletes TIMING_LOCK.txt if it is still session2's. Normal priority: this IS the timing run.
$s2 = Split-Path $PSScriptRoot -Parent
$root = Split-Path $s2 -Parent
$lock = Join-Path $root 'TIMING_LOCK.txt'
if (Test-Path Env:LLAMA_PRUNED_HEAD) { Remove-Item Env:LLAMA_PRUNED_HEAD }
Set-Location $s2
& (Join-Path $s2 '.venv\Scripts\python.exe') -I (Join-Path $PSScriptRoot 'tier_ab2.py') run *> (Join-Path $PSScriptRoot 'run2_stdout.txt')
"tier_ab2 exit $LASTEXITCODE at $(Get-Date -Format s)"
if ((Test-Path $lock) -and ((Get-Content $lock -Raw) -match 'who: session2')) { Remove-Item $lock; "lock deleted $(Get-Date -Format s)" }
Get-Content (Join-Path $PSScriptRoot 'run2_stdout.txt') -Tail 40
