# Writes results/environment.md (hardware/software/conditions snapshot). Read-only queries.
param([string]$Out = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'results\environment.md'))
$cpu  = Get-CimInstance Win32_Processor
$os   = Get-CimInstance Win32_OperatingSystem
$mem  = Get-CimInstance Win32_PhysicalMemory
$gpu  = Get-CimInstance Win32_VideoController
$plan = (powercfg /getactivescheme) -replace '^.*:\s*',''
$bat  = (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Measure-Object).Count
$procs = Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 8 Name,@{n='WS_MB';e={[math]::Round($_.WorkingSet64/1MB)}}
$lines = @()
$lines += "# Environment snapshot"
$lines += ""
$lines += "Captured: $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'))"
$lines += ""
$lines += "| Item | Value |"
$lines += "|---|---|"
$lines += "| CPU | $($cpu.Name.Trim()) - $($cpu.NumberOfCores)C/$($cpu.NumberOfLogicalProcessors)T, L2 $($cpu.L2CacheSize) KB total, L3 $($cpu.L3CacheSize) KB |"
$lines += "| RAM modules | " + (($mem | ForEach-Object { "$($_.DeviceLocator): $([math]::Round($_.Capacity/1GB)) GB $($_.PartNumber.Trim()) @ $($_.ConfiguredClockSpeed) MT/s" }) -join '; ') + " |"
$lines += "| Theoretical DRAM bandwidth | 2 channels x 8 B x $($mem[0].ConfiguredClockSpeed) MT/s = $([math]::Round(2*8*$mem[0].ConfiguredClockSpeed/1000,1)) GB/s |"
$lines += "| Visible RAM | $([math]::Round($os.TotalVisibleMemorySize/1MB,2)) GiB; free at snapshot $([math]::Round($os.FreePhysicalMemory/1MB,2)) GiB |"
$lines += "| iGPU | $($gpu.Name) (reported adapter RAM $([math]::Round($gpu.AdapterRAM/1MB)) MB) |"
$lines += "| OS | $($os.Caption) build $($os.BuildNumber) |"
$lines += "| Power plan | $plan |"
$lines += "| On battery | $(if($bat -gt 0){'battery present'}else{'no battery (desktop)'}) |"
$lines += ""
$lines += "Top processes by working set at snapshot:"
$lines += ""
$lines += "| Process | WS MB |"
$lines += "|---|---|"
foreach ($p in $procs) { $lines += "| $($p.Name) | $($p.WS_MB) |" }
$lines | Set-Content -Path $Out -Encoding utf8
"wrote $Out"
