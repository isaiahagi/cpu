# The three output-head variants of SmallThinker measured the same way as the noise-floor controls (kld_controls.ps1):
# the same text (24 x 512 tokens), the same program (tools\build\gqa, stock attention), one token per batch, the same reference (tag gq_dec).
# KL divergence does not depend on timing, so the three runs go in parallel. Results: results/raw/phase3_kld.jsonl (labels "gq-head-*").
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$py  = Join-Path $root ".venv\Scripts\python.exe"
$kld = Join-Path $PSScriptRoot "kld_compare.py"
$env:KLD_ENGINE = Join-Path $root "tools\build\gqa\bin\llama-perplexity.exe"
$procs = foreach ($v in "q5_k", "q4_k", "q4_0") {
  $model = "models\variants\SmallThinker-4B-A0.6B-head-$v.gguf"
  $label = "gq-head-" + ($v -replace "_", "")
  $cmd = "`$env:KLD_ENGINE='$($env:KLD_ENGINE)'; `$env:GGML_FA_GQA='0'; & '$py' -I '$kld' cmp '$model' gq_dec '$label' -- -b 1 -ub 1 -t 8"
  Start-Process -FilePath powershell.exe -ArgumentList "-NoProfile", "-Command", $cmd -WorkingDirectory $root -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "results\raw\phase3_kld_$label.out.txt") -RedirectStandardError (Join-Path $root "results\raw\phase3_kld_$label.err.txt")
}
$procs | Wait-Process
"$(Get-Date -Format s) done"
