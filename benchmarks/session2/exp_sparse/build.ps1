# Builds upskip_bench.cpp against the ggml static libraries of the unmodified self-built b13024 tree (tools\build\uninstrumented),
# same flags as session2\exp_head\build.ps1. Output: session2\exp_sparse\bin. BelowNormal priority.
$here = $PSScriptRoot
$root = Split-Path (Split-Path $here -Parent) -Parent
$src  = Join-Path $root 'tools\src\llama.cpp-b13024'
$bld  = Join-Path $root 'tools\build\uninstrumented'
$out  = Join-Path $here 'bin'
$vc   = (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat')
New-Item -ItemType Directory -Force $out | Out-Null
$inc  = @("$src\include", "$src\ggml\include") | ForEach-Object { "/I`"$_`"" }
$libs = @("ggml\src\ggml.lib", "ggml\src\ggml-cpu.lib", "ggml\src\ggml-base.lib") | ForEach-Object { "`"$bld\$_`"" }
$sys  = "advapi32.lib ws2_32.lib crypt32.lib bcrypt.lib shell32.lib user32.lib"
$flags = "/nologo /O2 /arch:AVX2 /fp:fast /EHsc /std:c++17 /MD /utf-8 /openmp /DNOMINMAX /DGGML_USE_CPU"
$name = 'upskip_bench'
$log  = Join-Path $out "build_$name.log"
$cmd  = "call `"$vc`" >nul 2>&1 && cl $flags $($inc -join ' ') `"$here\$name.cpp`" /Fo:`"$out\\`" /Fe:`"$out\$name.exe`" /link $($libs -join ' ') $sys"
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd > `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"$name exit code $($p.ExitCode)"
