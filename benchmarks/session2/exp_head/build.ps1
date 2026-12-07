# Builds session2/exp_head/headlab.cpp, headana.cpp and sparse_ana.cpp against the static libraries of the self-built, unmodified llama.cpp b13024
# tree in tools\build\uninstrumented (same method as benchmarks\phase3\build_sparsity_meter.ps1). Output: session2\exp_head\bin.
# Runs the compiler at BelowNormal priority.
$here = $PSScriptRoot
$root = Split-Path (Split-Path $here -Parent) -Parent
$src  = Join-Path $root 'tools\src\llama.cpp-b13024'
$bld  = Join-Path $root 'tools\build\uninstrumented'
$out  = Join-Path $here 'bin'
$vc   = (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat')
New-Item -ItemType Directory -Force $out | Out-Null
$inc  = @("$src\include", "$src\ggml\include", "$src\common", "$src\vendor") | ForEach-Object { "/I`"$_`"" }
$libsAll  = @("common\llama-common.lib", "common\llama-common-base.lib", "src\llama.lib", "ggml\src\ggml.lib", "ggml\src\ggml-cpu.lib", "ggml\src\ggml-base.lib", "vendor\cpp-httplib\cpp-httplib.lib") | ForEach-Object { "`"$bld\$_`"" }
$libsGgml = @("ggml\src\ggml.lib", "ggml\src\ggml-cpu.lib", "ggml\src\ggml-base.lib") | ForEach-Object { "`"$bld\$_`"" }
$sys  = "advapi32.lib ws2_32.lib crypt32.lib bcrypt.lib shell32.lib user32.lib"
$flags = "/nologo /O2 /arch:AVX2 /fp:fast /EHsc /std:c++17 /MD /utf-8 /openmp /DNOMINMAX /DGGML_USE_CPU"
foreach ($t in @(@('headlab', $libsAll), @('headana', $libsGgml), @('sparse_ana', @()))) {
  $name = $t[0]; $libs = $t[1]
  $log  = Join-Path $out "build_$name.log"
  $cmd  = "call `"$vc`" >nul 2>&1 && cl $flags $($inc -join ' ') `"$here\$name.cpp`" /Fo:`"$out\\`" /Fe:`"$out\$name.exe`" /link $($libs -join ' ') $sys"
  $p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd > `"$log`" 2>&1" -PassThru -WindowStyle Hidden
  try { $p.PriorityClass = 'BelowNormal' } catch {}
  $p.WaitForExit()
  "$name exit code $($p.ExitCode)"
}
Get-ChildItem $out -Filter *.exe | Select-Object Name,Length
