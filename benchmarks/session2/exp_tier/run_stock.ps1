# Stock-file test (rule in README.md, written before this run): with the ORIGINAL GGUF (no pruned or tail tensors) the tiered
# program must compute exactly what pristine b13024 computes.
# 1) llama-perplexity, same settings as the online check: pristine build writes reference logits, tiered build compares.
#    PASS only if mean KL 0.000000, same top 100.000%, PPL(Q) and PPL(base) identical in every printed digit.
# 2) Extra: greedy llama-completion of 512 tokens on the exp_gap prompt from both programs; the texts must be byte-identical.
# Heavy CPU, not timing: the caller holds a lock note.
$here = $PSScriptRoot
$s2 = Split-Path $here -Parent
$root = Split-Path $s2 -Parent
$stock = Join-Path $s2 'build\stock\bin'
$tier = Join-Path $s2 'build\tiered\bin'
$model = Join-Path $root 'models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'
$text = Join-Path $root 'models\variants\kld_text.txt'
$prompt = Join-Path $s2 'exp_gap\prompt.txt'
$kd = Join-Path $here 'kld'
New-Item -ItemType Directory -Force $kd | Out-Null
if (Test-Path Env:LLAMA_PRUNED_HEAD) { Remove-Item Env:LLAMA_PRUNED_HEAD }
$common = @('-m', $model, '-f', $text, '-c', '512', '-b', '512', '--chunks', '24', '-t', '8')
& (Join-Path $stock 'llama-perplexity.exe') @common --kl-divergence-base (Join-Path $kd 'base_stock.bin') *> (Join-Path $kd 'base_stock.txt')
"stock base exit $LASTEXITCODE"
& (Join-Path $tier 'llama-perplexity.exe') @common --kl-divergence-base (Join-Path $kd 'base_stock.bin') --kl-divergence *> (Join-Path $kd 'cmp_tierbin_vs_stock.txt')
"tiered cmp exit $LASTEXITCODE"
Select-String -Path (Join-Path $kd 'cmp_tierbin_vs_stock.txt') -Pattern 'Mean PPL\(Q\) |Mean PPL\(base\)|Mean    KLD|Maximum KLD|Same top' | ForEach-Object { $_.Line }
$gen = @('-m', $model, '-f', $prompt, '-n', '512', '-t', '4', '-c', '4096', '-ngl', '0', '-no-cnv', '--no-display-prompt', '--temp', '0')
& (Join-Path $stock 'llama-completion.exe') @gen 1> (Join-Path $kd 'greedy_stock.txt') 2> (Join-Path $kd 'greedy_stock.err')
"stock greedy exit $LASTEXITCODE"
& (Join-Path $tier 'llama-completion.exe') @gen 1> (Join-Path $kd 'greedy_tierbin.txt') 2> (Join-Path $kd 'greedy_tierbin.err')
"tiered greedy exit $LASTEXITCODE"
$a = (Get-FileHash (Join-Path $kd 'greedy_stock.txt') -Algorithm SHA256).Hash
$b = (Get-FileHash (Join-Path $kd 'greedy_tierbin.txt') -Algorithm SHA256).Hash
"greedy text sha256 stock $a"
"greedy text sha256 tiered $b"
"greedy identical: $($a -eq $b)  bytes: $((Get-Item (Join-Path $kd 'greedy_stock.txt')).Length)"
