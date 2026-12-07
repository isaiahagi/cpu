# Sequential quality evals. One model at a time; nothing else may run.
# -Tasks gsm8k,humaneval,ifeval   -NGsm / -NHe / -NIfeval = items per task (first N of the fixed order; completed items are skipped = resumable)
# -Deadline 'yyyy-MM-ddTHH:mm' : do not START a new model after this time (the running model is allowed to finish)
# -Models comma list of model keys to run (default = all, in the order below: fastest/most-informative first)
param([string]$Tasks = 'gsm8k,humaneval,ifeval', [int]$NGsm = 100, [int]$NHe = 164, [int]$NIfeval = 100, [int]$Slots = 6,
      [string]$Deadline = '', [string]$Models = '')
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$py   = Join-Path $root '.venv\Scripts\python.exe'
$eng  = Join-Path $root 'tools\llama.cpp-b13024'
$set = @(
  @('bonsai2-2b-q2_0',           'Ternary-Bonsai-2-2B-Q2_0.gguf'),
  @('qwen3.5-2b-q4km',           'Qwen3.5-2B-Q4_K_M.gguf'),
  @('smallthinker-4b-a0.6b-q4_0','SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'),
  @('bitnet-2b4t-tq2_0',         'bitnet-b1.58-2B-4T-TQ2_0.gguf'),
  @('llama3.2-3b-q4km',          'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
  @('qwen3-4b-inst-q4km',        'Qwen3-4B-Instruct-Q4_K_M.gguf'),
  @('bonsai2-4b-q2_0',           'Ternary-Bonsai-2-4B-Q2_0.gguf'),
  @('qwen3.5-4b-q4km',           'Qwen3.5-4B-Q4_K_M.gguf'),
  # Phase 3 survey models (run these with -NGsm 30 -NHe 30 -NIfeval 30, the same 30 questions as in paper 2)
  @('lfm2.5-8b-a1b-q4_0',        'LFM2.5-8B-A1B-Q4_0.gguf'),
  @('ling-3.0-tiny-q4km',        'Ling-3.0-tiny-Q4_K_M.gguf'),
  @('lfm3-1.7b-q4km',            'LFM3-1.7B-Q4_K_M.gguf'),
  @('gemma-4-e2b-q4km',          'gemma-4-E2B-it-Q4_K_M.gguf'),
  # the two large models run at about 8 to 9 tokens per second: run them with -Tasks gsm8k -NGsm 10 -Slots 1 (a small probe, not a full evaluation)
  @('qwen4-35b-a3b-iq1s',        'qwen4\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'),
  @('inkling-2-mini-iq2xxs',     'Inkling-2-Mini-UD-IQ2_XXS.gguf'),
  # SmallThinker with the output head stored in fewer bits (files made by make_head_variants.py); run with -NGsm 30 -NHe 30 -NIfeval 30
  @('smallthinker-head-q5k',     'variants\SmallThinker-4B-A0.6B-head-q5_k.gguf'),
  @('smallthinker-head-q4k',     'variants\SmallThinker-4B-A0.6B-head-q4_k.gguf'),
  @('smallthinker-head-q40',     'variants\SmallThinker-4B-A0.6B-head-q4_0.gguf')
)
$want = if ($Models) { $Models -split ',' } else { @() }
foreach ($m in $set) {
  $name,$file = $m
  if ($want.Count -gt 0 -and ($want -notcontains $name)) { continue }
  if ($Deadline -and ((Get-Date) -gt [datetime]$Deadline)) { "=== SKIPPED $name (deadline $Deadline passed) - resume later"; continue }
  "=== $name  tasks=$Tasks  n=$NGsm/$NHe/$NIfeval  $(Get-Date -Format s)"
  & $py (Join-Path $PSScriptRoot 'run_eval.py') --engine-dir $eng --model (Join-Path $root "models\$file") --name $name --tasks $Tasks --n-gsm8k $NGsm --n-humaneval $NHe --n-ifeval $NIfeval --slots $Slots --threads 8 --no-think
  "=== done $name  $(Get-Date -Format s)"
}
"=== ALL DONE $(Get-Date -Format s)"
