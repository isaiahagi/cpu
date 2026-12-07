# Downloads (approved by the owner through the main session, 2026-12-07 00:30): text used ONLY to choose which head rows to keep,
# and the SmallThinker authors' head predictor (for the offline comparison; read as raw bytes only, never unpickled or run).
# Each into its own folder; treated as untrusted data.
$here = $PSScriptRoot
$dl = Join-Path $here 'downloads'; New-Item -ItemType Directory -Force $dl | Out-Null
$files = @(
  @{url='https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json'; out='alpaca_data.json'},
  @{url='https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl'; out='databricks-dolly-15k.jsonl'},
  @{url='https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl'; out='gsm8k_train.jsonl'}
)
foreach ($f in $files) {
  $o = Join-Path $dl $f.out
  & curl.exe -sSL --fail -o $o $f.url
  "{0} {1} bytes (exit {2})" -f $f.out, ((Get-Item $o -ErrorAction SilentlyContinue).Length), $LASTEXITCODE
}
$pd = Join-Path (Split-Path $here -Parent) 'downloads\powerinfer_head'; New-Item -ItemType Directory -Force $pd | Out-Null
& curl.exe -sSL --fail -o (Join-Path $pd 'model_lm_head.pt') 'https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct/resolve/main/model_lm_head.pt'
"model_lm_head.pt {0} bytes (exit {1})" -f ((Get-Item (Join-Path $pd 'model_lm_head.pt') -ErrorAction SilentlyContinue).Length), $LASTEXITCODE
