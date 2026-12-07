# Live stats window for the Qwen4 demo: processor, graphics chip, memory, SSD and the model process, once per second.
# usage: hud.ps1 STATE_FILE SERVER_PID      (STATE_FILE is written by client.py)
param([string]$State, [int]$ServerPid)
$ErrorActionPreference = 'SilentlyContinue'
$Host.UI.RawUI.WindowTitle = 'LIVE STATS - this PC'
cmd /c "mode con cols=80 lines=22" | Out-Null
$cores = [Environment]::ProcessorCount
$totalGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$cpuName = ((Get-CimInstance Win32_Processor | Select-Object -First 1).Name -replace '\s+', ' ').Trim()
$t0 = Get-Date
$prevCpuSec = $null
$prevT = $null

function Bar([double]$p) {
  $w = 24
  $n = [int][math]::Round([math]::Min(100, [math]::Max(0, $p)) / 100 * $w)
  return ('#' * $n) + ('-' * ($w - $n))
}
function Row([string]$s) { Write-Host ($s.PadRight(79)) }

Clear-Host
while ($true) {
  $c = Get-Counter -Counter @('\Processor Information(_Total)\% Processor Utility', '\PhysicalDisk(_Total)\Disk Read Bytes/sec', '\Memory\Available MBytes') -SampleInterval 1 -MaxSamples 1
  $cpu = 0.0; $disk = 0.0; $availMB = 0.0
  foreach ($s in $c.CounterSamples) {
    if ($s.Path -like '*processor utility*') { $cpu = [math]::Min(100, $s.CookedValue) }
    elseif ($s.Path -like '*disk read bytes*') { $disk = $s.CookedValue }
    elseif ($s.Path -like '*available mbytes*') { $availMB = $s.CookedValue }
  }
  # graphics chip: the busiest engine type, summed over all programs (the same idea as the GPU line in Task Manager)
  $gpu = $null
  $g = Get-Counter -Counter '\GPU Engine(*)\Utilization Percentage'
  if ($g) {
    $byType = @{}
    foreach ($s in $g.CounterSamples) {
      $t = ($s.InstanceName -replace '^.*engtype_', '')
      if (-not $byType.ContainsKey($t)) { $byType[$t] = 0.0 }
      $byType[$t] += $s.CookedValue
    }
    $gpu = 0.0
    foreach ($k in $byType.Keys) { if ($byType[$k] -gt $gpu) { $gpu = $byType[$k] } }
    $gpu = [math]::Min(100, $gpu)
    # the same counter, only the instances that belong to the model server process (names start with pid_<id>_)
    $gpuProc = 0.0
    foreach ($s in $g.CounterSamples) { if ($s.InstanceName -like ('pid_{0}_*' -f $ServerPid)) { $gpuProc += $s.CookedValue } }
  }
  $usedGB = $totalGB - ($availMB / 1024)
  $now = Get-Date
  $ws = 0.0; $busy = 0.0
  $p = Get-Process -Id $ServerPid
  if ($p) {
    $ws = $p.WorkingSet64 / 1GB
    $sec = $p.TotalProcessorTime.TotalSeconds
    if ($prevCpuSec -ne $null -and $now -gt $prevT) { $busy = ($sec - $prevCpuSec) / (($now - $prevT).TotalSeconds) }
    $prevCpuSec = $sec; $prevT = $now
  }
  $st = $null
  if (Test-Path $State) { $st = Get-Content $State -Raw | ConvertFrom-Json }
  [Console]::SetCursorPosition(0, 0)
  Row ''
  Row ('  LIVE STATS   ' + $cpuName)
  Row ('  ' + ('=' * 74))
  Row ('  CPU, all {0} threads    : {1,5:N0} %   [{2}]' -f $cores, $cpu, (Bar $cpu))
  if ($gpu -ne $null) {
    Row ('  Graphics, all programs : {0,5:N0} %   [{1}]' -f $gpu, (Bar $gpu))
    Row ('  Graphics, model process: {0,5:N0} %' -f $gpuProc)
  } else {
    Row '  Graphics, all programs : n/a'
    Row '  Graphics, model process: n/a'
  }
  Row ('  Memory in use          : {0,5:N1} of {1:N1} GiB   [{2}]' -f $usedGB, $totalGB, (Bar (100 * $usedGB / $totalGB)))
  Row ('  Model process memory   : {0,5:N1} GiB   (the model file is 19.8 GiB)' -f $ws)
  Row ('  SSD read speed         : {0,5:N0} MB/s' -f ($disk / 1MB))
  Row ('  Cores the model keeps busy : {0,4:N1} of {1}' -f $busy, $cores)
  Row ('  ' + ('-' * 74))
  if ($st) {
    Row ('  Qwen4 writing          : {0,5:N1} tokens per second   ({1} tokens so far)' -f $st.tok_s, $st.tokens)
  } else {
    Row '  Qwen4 writing          : waiting for the question'
  }
  Row ('  Time                   : {0:mm\:ss}' -f ($now - $t0))
  Row ''
  Row '  Setup (text from our script, not measured): llama.cpp CPU build, -ngl 0.'
  Row '  Graphics line 1: every program on the PC. Line 2: the model process only.'
}
