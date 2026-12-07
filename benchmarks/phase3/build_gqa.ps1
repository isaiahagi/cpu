# Builds the GQA flash-attention decode variant (tools\src\llama.cpp-b13024-gqa) with MSVC + Ninja.
# Same configuration as benchmarks\profiling\build.ps1, plus the tests (test-backend-ops) and llama-perplexity.
# usage: build_gqa.ps1 [-Jobs 4]   (runs at BelowNormal priority so it disturbs other jobs less)
param([int]$Jobs = 4)
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$src  = Join-Path $root 'tools\src\llama.cpp-b13024-gqa'
$bld  = Join-Path $root 'tools\build\gqa'
$log  = Join-Path $bld 'build_gqa.log'
$vc   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$cm   = Join-Path $root '.venv\Scripts\cmake.exe'
$nj   = Join-Path $root '.venv\Scripts\ninja.exe'
New-Item -ItemType Directory -Force (Split-Path $bld) | Out-Null
New-Item -ItemType Directory -Force $bld | Out-Null
$cfg = "`"$cm`" -S `"$src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$nj`" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF " +
       "-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON " +
       "-DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON"
$bd  = "`"$cm`" --build `"$bld`" --target llama-bench llama-perplexity test-backend-ops -j $Jobs"
$cmd = "call `"$vc`" >nul 2>&1 && $cfg && $bd"
"$(Get-Date -Format s) building gqa" | Out-File $log -Encoding utf8
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd >> `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-ChildItem (Join-Path $bld 'bin') -Filter *.exe -ErrorAction SilentlyContinue | Where-Object { $_.Name -in 'llama-bench.exe','llama-perplexity.exe','test-backend-ops.exe' } | Select-Object Name,Length,LastWriteTime

