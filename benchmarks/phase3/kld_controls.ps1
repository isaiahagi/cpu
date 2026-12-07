# Noise-floor controls for the answer-shift (KL divergence) results, all on the SAME text, the SAME 24 x 512 pieces and the SAME program.
# Program: the self-built kernel build (tools\build\gqa\bin\llama-perplexity.exe), so the stock path and the new kernel differ only by an environment switch.
# Mode: one token per batch (-b 1 -ub 1), the way real generation runs. Reference = stock attention, 8 threads.
# Runs: stock with 4 and 3 threads (thread-count controls), flash attention off, new kernel with 8 and 4 threads.
# KL divergence does not depend on timing, so up to three runs go in parallel. Results: results/raw/phase3_kld.jsonl (labels start with "gq-").
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$py  = Join-Path $root ".venv\Scripts\python.exe"
$kld = Join-Path $PSScriptRoot "kld_compare.py"
$m   = "models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf"
$env:KLD_ENGINE = Join-Path $root "tools\build\gqa\bin\llama-perplexity.exe"

function Start-Kld([string]$label, [string]$switch, [string[]]$extra) {
  $cmd = "`$env:KLD_ENGINE='$($env:KLD_ENGINE)'; `$env:GGML_FA_GQA='$switch'; & '$py' -I '$kld' cmp '$m' gq_dec '$label' -- $($extra -join ' ')"
  Start-Process -FilePath powershell.exe -ArgumentList "-NoProfile", "-Command", $cmd -WorkingDirectory $root -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "results\raw\phase3_kld_$label.out.txt") -RedirectStandardError (Join-Path $root "results\raw\phase3_kld_$label.err.txt")
}

"$(Get-Date -Format s) base: stock attention, 8 threads"
$env:GGML_FA_GQA = "0"
& $py -I $kld base $m gq_dec -- -b 1 -ub 1 -t 8 | Select-Object -Last 2

"$(Get-Date -Format s) group 1: stock 4 threads, stock 3 threads, flash attention off"
$g1 = @( (Start-Kld "gq-stock-t4" "0" @("-b","1","-ub","1","-t","4")),
         (Start-Kld "gq-stock-t3" "0" @("-b","1","-ub","1","-t","3")),
         (Start-Kld "gq-fa-off-t8" "0" @("-b","1","-ub","1","-t","8","--flash-attn","off")) )
$g1 | Wait-Process

"$(Get-Date -Format s) group 2: new kernel 8 threads, new kernel 4 threads"
$g2 = @( (Start-Kld "gq-new-t8" "1" @("-b","1","-ub","1","-t","8")),
         (Start-Kld "gq-new-t4" "1" @("-b","1","-ub","1","-t","4")) )
$g2 | Wait-Process
"$(Get-Date -Format s) done"
