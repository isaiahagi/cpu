# Builds llama-bench from a pinned source tree with MSVC + Ninja (cmake/ninja come from the project venv).
# usage: build.ps1 -Variant uninstrumented|opprof   (runs at BelowNormal priority so it disturbs other jobs less)
param([Parameter(Mandatory=$true)][ValidateSet('uninstrumented','opprof')][string]$Variant, [int]$Jobs = 4)
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$src  = if ($Variant -eq 'opprof') { Join-Path $root 'tools\src\llama.cpp-b13024-opprof' } else { Join-Path $root 'tools\src\llama.cpp-b13024' }
$bld  = Join-Path $root "tools\build\$Variant"
$log  = Join-Path $root "results\raw\build_$Variant.log"
$vc   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$cm   = Join-Path $root '.venv\Scripts\cmake.exe'
$nj   = Join-Path $root '.venv\Scripts\ninja.exe'
New-Item -ItemType Directory -Force (Split-Path $bld) | Out-Null
$cfg = "`"$cm`" -S `"$src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$nj`" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF " +
       "-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON " +
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON"
$bd  = "`"$cm`" --build `"$bld`" --target llama-bench -j $Jobs"
$cmd = "call `"$vc`" >nul 2>&1 && $cfg && $bd"
"$(Get-Date -Format s) building $Variant" | Out-File $log -Encoding utf8
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd >> `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-Item (Join-Path $bld 'bin\llama-bench.exe') -ErrorAction SilentlyContinue | Select-Object FullName,Length
