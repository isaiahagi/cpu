# Builds session2\src\llama.cpp-b13024-prunedq (copy of tools\src\llama.cpp-b13024 + exp_prune\apply_patch.py + exp_q35\apply_patch_q35.py)
# with the same configuration as exp_prune\build_pruned.ps1 (MSVC + Ninja, RelWithDebInfo, static, AVX2, repack on), web UI download off.
param([int]$Jobs = 8)
$s2   = Split-Path $PSScriptRoot -Parent  # exp_targets copy of exp_q35/build_prunedq.ps1: same source tree (now with the qwen2 patch), new build folder
$root = Split-Path $s2 -Parent
$src  = Join-Path $s2 'src\llama.cpp-b13024-prunedq'
$bld  = Join-Path $s2 'build\prunedq3'
$log  = Join-Path $s2 'build\build_prunedq3.log'
$vc   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$cm   = Join-Path $root '.venv\Scripts\cmake.exe'
$nj   = Join-Path $root '.venv\Scripts\ninja.exe'
$py   = Join-Path $s2 '.venv\Scripts\python.exe'
if (-not (Test-Path $src)) {
  robocopy (Join-Path $root 'tools\src\llama.cpp-b13024') $src /E /NFL /NDL /NJH /NJS /NP | Out-Null
  & $py -I (Join-Path $s2 'exp_prune\apply_patch.py') $src
  if ($LASTEXITCODE -ne 0) { throw 'apply_patch.py failed' }
  & $py -I (Join-Path $PSScriptRoot 'apply_patch_q35.py') $src
  if ($LASTEXITCODE -ne 0) { throw "apply_patch_q35.py failed" }
  & $py -I (Join-Path $PSScriptRoot "apply_patch_q35_mtp.py") $src
  if ($LASTEXITCODE -ne 0) { throw "apply_patch_q35_mtp.py failed" }
  & $py -I (Join-Path $s2 "exp_targets\apply_patch_qwen2.py") $src
  if ($LASTEXITCODE -ne 0) { throw "apply_patch_qwen2.py failed" }
  & $py -I (Join-Path $s2 "exp_targets\qwen4\apply_patch_qwen4mask.py") $src
  if ($LASTEXITCODE -ne 0) { throw "apply_patch_qwen4mask.py failed" }
  & $py -I (Join-Path $s2 "exp_100b\apply_patch_qwen3.py") $src
  if ($LASTEXITCODE -ne 0) { throw "apply_patch_qwen3.py failed" }
  # v6: the paper 5 attention kernel (on by default; GGML_FA_GQA=0 = stock code)
  git apply -p2 --directory=($src.Substring($root.Length + 1).Replace("\\","/")) (Join-Path $root "patches\ggml-cpu-fa-gqa-decode.patch")
  if ($LASTEXITCODE -ne 0) { throw 'apply_patch_qwen2.py failed' }
}
New-Item -ItemType Directory -Force $bld | Out-Null
$cfg = "`"$cm`" -S `"$src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$nj`" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF " +
       "-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON " +
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_USE_PREBUILT_UI=OFF"
$bd  = "`"$cm`" --build `"$bld`" --target llama-bench llama-perplexity llama-completion llama-server llama-tokenize -j $Jobs"
$cmd = "call `"$vc`" >nul 2>&1 && $cfg && $bd"
"$(Get-Date -Format s) building prunedq3 (patch v3: + qwen2)" | Out-File $log -Encoding utf8
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c", "$cmd >> `"$log`" 2>&1" -PassThru -WindowStyle Hidden
try { $p.PriorityClass = 'BelowNormal' } catch {}
$p.WaitForExit()
"exit code $($p.ExitCode)"
Get-ChildItem (Join-Path $bld 'bin') -Filter *.exe -ErrorAction SilentlyContinue | Select-Object Name,Length,LastWriteTime
