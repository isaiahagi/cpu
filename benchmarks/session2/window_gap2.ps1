# session2 timing window: exp_gap rerun. Deletes TIMING_LOCK.txt at the end.
$s2 = $PSScriptRoot
$root = Split-Path $s2 -Parent
$t0 = Get-Date
Set-Location (Join-Path $s2 'exp_gap')
python -X utf8 gap_ab.py run *> (Join-Path $s2 'exp_gap\run_gap2_stdout.txt')
"gap_ab exit $LASTEXITCODE at $(Get-Date -Format HH:mm:ss)"
Remove-Item (Join-Path $root 'TIMING_LOCK.txt') -ErrorAction SilentlyContinue
"window done, lock removed, $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) min"
