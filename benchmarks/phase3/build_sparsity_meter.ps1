# Builds benchmarks/phase3/sparsity_meter.cpp against the static libraries of the self-built (unmodified) llama.cpp b13024 tree.
# Output: tools\build\phase3\sparsity_meter.exe. Needs tools\build\uninstrumented to exist (see benchmarks\profiling\build.ps1). Runs at BelowNormal priority.
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$src  = Join-Path $root 'tools\src\llama.cpp-b13024'
$bld  = Join-Path $root 'tools\build\uninstrumented'
$out  = Join-Path $root 'tools\build\phase3'
$vc   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
New-Item -ItemType Directory -Force $out | Out-Null
$inc  = @("$src\include", "$src\ggml\include", "$src\common", "$src\vendor") | ForEach-Object { "/I`"$_`"" }
$libs = @("common\llama-common.lib", "common\llama-common-base.lib", "src\llama.lib", "ggml\src\ggml.lib", "ggml\src\ggml-cpu.lib", "ggml\src\ggml-base.lib", "vendor\cpp-httplib\cpp-httplib.lib") | ForEach-Object { "`"$bld\$_`"" }
$sys  = "advapi32.lib ws2_32.lib crypt32.lib bcrypt.lib shell32.lib user32.lib"
$log  = Join-Path $root 'results\raw\build_sparsity_meter.log'
$cmd  = "call `"$vc`" >nul 2>&1 && cl /nologo /O2 /EHsc /std:c++17 /MD /utf-8 /openmp /DNOMINMAX /DGGML_USE_CPU $($inc -join ' ') `"$PSScriptRoot\sparsity_meter.cpp`" /Fo:`"$out\\`" /Fe:`"$out\sparsity_meter.exe`" /link $($libs -join ' ') $sys"
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd > `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-Item (Join-Path $out 'sparsity_meter.exe') -ErrorAction SilentlyContinue | Select-Object FullName,Length
