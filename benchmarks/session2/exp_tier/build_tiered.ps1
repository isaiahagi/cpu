# Copies the pristine b13024 source to session2\src\llama.cpp-b13024-tiered (if not there), applies apply_patch_tiered.py, and
# builds it with the same configuration as exp_prune\build_pruned.ps1 (MSVC + Ninja, RelWithDebInfo, static, AVX2, repack on).
# usage: build_tiered.ps1 [-Jobs 8]   (BelowNormal priority). Output: session2\build\tiered\bin
param([int]$Jobs = 8)
$s2   = Split-Path $PSScriptRoot -Parent
$root = Split-Path $s2 -Parent
$pristine = Join-Path $root 'tools\src\llama.cpp-b13024'
$src  = Join-Path $s2 'src\llama.cpp-b13024-tiered'
$bld  = Join-Path $s2 'build\tiered'
$log  = Join-Path $s2 'build\build_tiered.log'
$vc   = (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat')
$cm   = Join-Path $root '.venv\Scripts\cmake.exe'
$nj   = Join-Path $root '.venv\Scripts\ninja.exe'
if (-not (Test-Path $src)) {
    Copy-Item -Recurse $pristine $src
    & (Join-Path $s2 '.venv\Scripts\python.exe') -I (Join-Path $PSScriptRoot 'apply_patch_tiered.py') $src
    if ($LASTEXITCODE -ne 0) { "patch failed"; exit 1 }
}
New-Item -ItemType Directory -Force $bld | Out-Null
# [Changed for the publication package: -DLLAMA_USE_PREBUILT_UI=OFF added. The build that ran did not have it; with the
#  b13024 default (ON) cmake downloads a prebuilt web UI archive from Hugging Face at build time.]
$cfg = "`"$cm`" -S `"$src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$nj`" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF " +
       "-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON " +
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_USE_PREBUILT_UI=OFF"
$bd  = "`"$cm`" --build `"$bld`" --target llama-bench llama-perplexity llama-completion llama-server -j $Jobs"
$cmd = "call `"$vc`" >nul 2>&1 && $cfg && $bd"
"$(Get-Date -Format s) building tiered" | Out-File $log -Encoding utf8
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd >> `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-ChildItem (Join-Path $bld 'bin') -Filter *.exe -ErrorAction SilentlyContinue | Select-Object Name,Length,LastWriteTime
