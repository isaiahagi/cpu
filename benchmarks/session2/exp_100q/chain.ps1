$s = $PSScriptRoot
$root = Split-Path (Split-Path $s -Parent) -Parent
$py = Join-Path $root '.venv\Scripts\python.exe'
& $py -I "$s\resume.py"
$lock = Join-Path $root 'TIMING_LOCK.txt'
if (Test-Path $lock) { 'lock held, grading skipped'; exit 1 }
Set-Content $lock "session2 grading Qwen coder models (heavy, NOT a timing run), started $(Get-Date -Format 'HH:mm:ss'), about 40 minutes" -Encoding utf8
try {
  $b = Join-Path $env:USERPROFILE '.ollama\models\blobs'
  foreach ($m in @(@('coder1.5b','sha256-29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104'),
                   @('coder3b','sha256-4a188102020e9c9530b687fd6400f775c45e90a0d7baafe65bd0a36963fbb7ba'))) {
    "=== grading $($m[0]) $(Get-Date -Format s)"
    & $py "$s\run_eval_local.py" --engine-dir (Join-Path $root 'tools\llama.cpp-b13024') --model (Join-Path $b $m[1]) --name $m[0] --n-gsm8k 30 --n-humaneval 30 --n-ifeval 30 --slots 6 --threads 8 --no-think --port 18094
    "=== done $($m[0]) exit=$LASTEXITCODE"
  }
}
finally { Remove-Item $lock -ErrorAction SilentlyContinue }