# session2 timing window 2026-12-07 01:24: exp_gap, then the exp_sparse replay benchmark. Deletes TIMING_LOCK.txt at the end.
$s2 = $PSScriptRoot
$root = Split-Path $s2 -Parent
$t0 = Get-Date
Set-Location (Join-Path $s2 'exp_gap')
python -X utf8 gap_ab.py run *> (Join-Path $s2 'exp_gap\run_gap_stdout.txt')
"gap_ab exit $LASTEXITCODE at $(Get-Date -Format HH:mm:ss)"
Set-Location (Join-Path $s2 'exp_sparse')
& .\bin\upskip_bench.exe ..\exp_head\data_gen 3000 4 *> results_gen.txt
"upskip gen exit $LASTEXITCODE at $(Get-Date -Format HH:mm:ss)"
& .\bin\upskip_bench.exe ..\exp_head\data_text 3000 4 *> results_text.txt
"upskip text exit $LASTEXITCODE at $(Get-Date -Format HH:mm:ss)"
Remove-Item (Join-Path $root 'TIMING_LOCK.txt') -ErrorAction SilentlyContinue
"window done, lock removed, $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) min"
