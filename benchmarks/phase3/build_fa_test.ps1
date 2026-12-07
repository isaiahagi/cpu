# Builds benchmarks\phase3\fa_gqa_test.cpp against the static ggml libraries of tools\build\gqa
# (run build_gqa.ps1 first). Output: tools\build\gqa\fa_gqa_test\fa_gqa_test.exe
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$src  = Join-Path $root 'tools\src\llama.cpp-b13024-gqa'
$bld  = Join-Path $root 'tools\build\gqa'
$out  = Join-Path $bld 'fa_gqa_test'
$vc   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
New-Item -ItemType Directory -Force $out | Out-Null
$libs = @('ggml.lib', 'ggml-cpu.lib', 'ggml-base.lib') | ForEach-Object {
    $f = Get-ChildItem -Path (Join-Path $bld 'ggml') -Recurse -Filter $_ | Select-Object -First 1
    if (-not $f) { throw "missing $_ (build tools\build\gqa first)" }
    "`"$($f.FullName)`""
}
$cpp  = Join-Path $PSScriptRoot 'fa_gqa_test.cpp'
$inc  = Join-Path $src 'ggml\include'
$cl   = "cl /nologo /O2 /EHsc /MD /arch:AVX2 /openmp /std:c++17 /I `"$inc`" `"$cpp`" /Fe`"$out\fa_gqa_test.exe`" /Fo`"$out\\`" /link $($libs -join ' ') advapi32.lib"
$cmd  = "call `"$vc`" >nul 2>&1 && $cl"
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd > `"$out\build.log`" 2>&1" -PassThru -WindowStyle Hidden -Wait
Get-Content "$out\build.log"
"exit code $($p.ExitCode)"
