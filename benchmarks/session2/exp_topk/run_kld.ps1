# KL check for the expert top-k files (rule in README.md, written before the data). Official llama-perplexity b13024, batch 512,
# 8 threads, the project's 12,288-token text, against the stored reference logits of the original file (tag st_orig, read only).
# Sequential (one heavy job at a time). Output: session2\exp_topk\kld_s2.jsonl and kld_<label>.txt.
$here = $PSScriptRoot
$root = Split-Path (Split-Path $here -Parent) -Parent
$py   = Join-Path $root '.venv\Scripts\python.exe'
$kld  = Join-Path $here 'kld_s2.py'
Set-Location $root
# control first: the original file against its own reference (must give KL about 0 in this mode; shows the mode is right)
$runs = @(
  @{label='st-orig-self'; model='models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'},
  @{label='st-k3';        model='session2\models_topk\st-k3.gguf'},
  @{label='st-k2';        model='session2\models_topk\st-k2.gguf'},
  @{label='st-q40head-k3'; model='session2\models_topk\st-q40head-k3.gguf'},
  @{label='st-q40head-k2'; model='session2\models_topk\st-q40head-k2.gguf'}
)
foreach ($r in $runs) {
  "$(Get-Date -Format s) $($r.label)"
  & $py -I $kld cmp $r.model st_orig $r.label *> (Join-Path $here "kld_$($r.label).txt")
  Select-String -Path (Join-Path $here "kld_$($r.label).txt") -Pattern '"mean_kld"|"same_top_p"|"ppl_q"|"seconds"' -Context 0,2 | ForEach-Object { $_.Line.Trim() + ' ' + ($_.Context.PostContext -join ' ').Trim() }
}
"$(Get-Date -Format s) done"
