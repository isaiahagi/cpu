# Adds depth-8192 rows (pp512 + tg128, 5 reps, one depth per call) at each model's best sweep thread count.
# BitNet 2B4T is skipped: its trained context is 4096 (llama.cpp can still run past it, but the number would not be a supported-context result).
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$py   = Join-Path $root '.venv\Scripts\python.exe'
$eng  = Join-Path $root 'tools\llama.cpp-b13024'
$set = @(
  @('smallthinker-4b-a0.6b-q4_0','SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf', '4'),
  @('qwen3.5-2b-q4km',           'Qwen3.5-2B-Q4_K_M.gguf',                   '4'),
  @('llama3.2-3b-q4km',          'Llama-3.2-3B-Instruct-Q4_K_M.gguf',        '5'),
  @('bonsai2-2b-q2_0',           'Ternary-Bonsai-2-2B-Q2_0.gguf',            '8'),
  @('qwen3-4b-inst-q4km',        'Qwen3-4B-Instruct-Q4_K_M.gguf',            '6'),
  @('qwen3.5-4b-q4km',           'Qwen3.5-4B-Q4_K_M.gguf',                   '6'),
  @('bonsai2-4b-q2_0',           'Ternary-Bonsai-2-4B-Q2_0.gguf',            '8')
)
foreach ($m in $set) {
  $name,$file,$mt = $m
  "=== $name  $(Get-Date -Format s)"
  & $py (Join-Path $PSScriptRoot 'run_speed.py') --engine-dir $eng --model (Join-Path $root "models\$file") --name $name --stages main --depths 8192 --main-threads $mt
}
"=== ALL DONE $(Get-Date -Format s)"
