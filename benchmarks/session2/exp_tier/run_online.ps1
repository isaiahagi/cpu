# Online check of the tiered head (rule in README.md): same patched program and file, reference = full head (LLAMA_PRUNED_HEAD=0),
# test = tiered head (default). llama-perplexity on the project's KL text, 24 windows of 512, batch 512, 8 threads (as kld_compare.py).
# Heavy CPU, not timing: the caller holds a lock note.
$here = $PSScriptRoot
$s2 = Split-Path $here -Parent
$root = Split-Path $s2 -Parent
$ppl = Join-Path $s2 'build\tiered\bin\llama-perplexity.exe'
$model = Join-Path $s2 'models_tier\st-tier-65536-q2k.gguf'
$text = Join-Path $root 'models\variants\kld_text.txt'
$kd = Join-Path $here 'kld'
New-Item -ItemType Directory -Force $kd | Out-Null
$common = @('-m', $model, '-f', $text, '-c', '512', '-b', '512', '--chunks', '24', '-t', '8')
$env:LLAMA_PRUNED_HEAD = '0'
& $ppl @common --kl-divergence-base (Join-Path $kd 'base_off.bin') *> (Join-Path $kd 'base_off.txt')
"base exit $LASTEXITCODE"
Remove-Item Env:LLAMA_PRUNED_HEAD
& $ppl @common --kl-divergence-base (Join-Path $kd 'base_off.bin') --kl-divergence *> (Join-Path $kd 'cmp_tier_vs_off.txt')
"cmp exit $LASTEXITCODE"
Select-String -Path (Join-Path $kd 'cmp_tier_vs_off.txt') -Pattern 'Mean    KLD|Same top|Mean PPL|pruned output head' | ForEach-Object { $_.Line }
Select-String -Path (Join-Path $kd 'base_off.txt') -Pattern 'Final estimate|pruned output head' | ForEach-Object { $_.Line }
