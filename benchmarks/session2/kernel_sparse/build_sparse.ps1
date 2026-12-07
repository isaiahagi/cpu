# Builds the sparse expert-up patch (src\llama.cpp-b13024-sparse, made by prepare_source.ps1 or apply_sparse.py) with the
# configuration of ..\exp_prune\build_pruned.ps1: MSVC + Ninja, RelWithDebInfo, static, AVX2, CPU repack on, into build\.
# The build runs at BelowNormal priority. It does not start if TIMING_LOCK.txt in the project root announces a timing run.
# usage: build_sparse.ps1 [-Jobs 8]
param([int]$Jobs = 8)
$here = $PSScriptRoot
$root = Split-Path (Split-Path $here -Parent) -Parent
$lock = Join-Path $root 'TIMING_LOCK.txt'
if (Test-Path $lock) {
    $txt = Get-Content $lock -Raw
    if ($txt -notmatch '(?i)not a timing run') { "TIMING_LOCK.txt announces a timing run; build not started:"; $txt; exit 2 }
}
$src  = Join-Path $here 'src\llama.cpp-b13024-sparse'
$bld  = Join-Path $here 'build'
$log  = Join-Path $here 'build\build_sparse.log'
# [Changed for the publication package: vcvars64.bat named through $env:ProgramFiles instead of a literal drive path.]
$vc   = Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$cm   = Join-Path $root '.venv\Scripts\cmake.exe'
$nj   = Join-Path $root '.venv\Scripts\ninja.exe'
New-Item -ItemType Directory -Force $bld | Out-Null
# [Changed for the publication package: -DLLAMA_USE_PREBUILT_UI=OFF added. The build that ran did not have it; with the
#  b13024 default (ON) cmake downloads a prebuilt web UI archive from Hugging Face at build time.]
$cfg = "`"$cm`" -S `"$src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$nj`" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF " +
       "-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON " +
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_USE_PREBUILT_UI=OFF"
$bd  = "`"$cm`" --build `"$bld`" --target llama-bench llama-perplexity llama-completion llama-server -j $Jobs"
$cmd = "call `"$vc`" >nul 2>&1 && $cfg && $bd"
"$(Get-Date -Format s) building sparse" | Out-File $log -Encoding utf8
# children inherit BelowNormal from the creating process, so set it before the start (not only after)
$me = Get-Process -Id $PID
$old = $me.PriorityClass
$me.PriorityClass = 'BelowNormal'
try {
    $p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd >> `"$log`" 2>&1" -PassThru -WindowStyle Hidden
    try { $p.PriorityClass = 'BelowNormal' } catch {}
} finally { $me.PriorityClass = $old }
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-ChildItem (Join-Path $bld 'bin') -Filter *.exe -ErrorAction SilentlyContinue | Select-Object Name,Length,LastWriteTime
