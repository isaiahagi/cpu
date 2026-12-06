# Sequentially runs the speed benchmark for every Phase-1 model. Nothing else may run meanwhile.
# -Stages sweep,main (default). The main stage uses the best tg64 thread count from the sweep + 8 (llama.cpp-style default).
param([string]$Stages = 'sweep,main')
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$py   = Join-Path $root '.venv\Scripts\python.exe'
$eng  = Join-Path $root 'tools\llama.cpp-b13024'
# name, file, main-stage thread list (best sweep thread count, plus 8)
$set = @(
  @('llama3.2-3b-q4km',          'Llama-3.2-3B-Instruct-Q4_K_M.gguf',        '5,8'),
  @('qwen3-4b-inst-q4km',        'Qwen3-4B-Instruct-Q4_K_M.gguf',            '6,8'),
  @('qwen3.5-4b-q4km',           'Qwen3.5-4B-Q4_K_M.gguf',                   '6,8'),
  @('qwen3.5-2b-q4km',           'Qwen3.5-2B-Q4_K_M.gguf',                   '4,8'),
  @('smallthinker-4b-a0.6b-q4_0','SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf', '4,8'),
  @('bonsai2-4b-q2_0',           'Ternary-Bonsai-2-4B-Q2_0.gguf',            '8'),
  @('bonsai2-2b-q2_0',           'Ternary-Bonsai-2-2B-Q2_0.gguf',            '8'),
  @('bitnet-2b4t-tq2_0',         'bitnet-b1.58-2B-4T-TQ2_0.gguf',            '6,8')
)
foreach ($m in $set) {
  $name,$file,$mt = $m
  "=== $name  $(Get-Date -Format s)"
  & $py (Join-Path $PSScriptRoot 'run_speed.py') --engine-dir $eng --model (Join-Path $root "models\$file") --name $name --stages $Stages --main-threads $mt
}
"=== ALL DONE $(Get-Date -Format s)"
