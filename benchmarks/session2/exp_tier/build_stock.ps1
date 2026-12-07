# Builds the PRISTINE b13024 source (tools\src\llama.cpp-b13024, read only, built out of tree) with exactly the configuration of
# build_tiered.ps1, for the stock-file equivalence test. Output: session2\build\stock\bin. BelowNormal priority.
param([int]$Jobs = 8)
$s2   = Split-Path $PSScriptRoot -Parent
$root = Split-Path $s2 -Parent
$src  = Join-Path $root 'tools\src\llama.cpp-b13024'
$bld  = Join-Path $s2 'build\stock'
$log  = Join-Path $s2 'build\build_stock.log'
$vc   = (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat')
$cm   = Join-Path $root '.venv\Scripts\cmake.exe'
$nj   = Join-Path $root '.venv\Scripts\ninja.exe'
New-Item -ItemType Directory -Force $bld | Out-Null
$cfg = "`"$cm`" -S `"$src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$nj`" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF " +
       "-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON " +
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_USE_PREBUILT_UI=OFF"
$bd  = "`"$cm`" --build `"$bld`" --target llama-perplexity llama-completion -j $Jobs"
$cmd = "call `"$vc`" >nul 2>&1 && $cfg && $bd"
"$(Get-Date -Format s) building stock" | Out-File $log -Encoding utf8
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd >> `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-ChildItem (Join-Path $bld 'bin') -Filter *.exe -ErrorAction SilentlyContinue | Select-Object Name,Length,LastWriteTime
