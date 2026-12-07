# Stock-file test, corrected criterion (README, written before this run):
# (1) the tiered program writes its own base file on the original model; it must be byte-identical to kld/base_stock.bin;
# (2) pristine-vs-pristine comparison, to show what "identical" prints in the KL mode.
# Heavy CPU, not timing: the caller holds a lock note.
$here = $PSScriptRoot
$s2 = Split-Path $here -Parent
$root = Split-Path $s2 -Parent
$stock = Join-Path $s2 'build\stock\bin'
$tier = Join-Path $s2 'build\tiered\bin'
$model = Join-Path $root 'models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'
$text = Join-Path $root 'models\variants\kld_text.txt'
$kd = Join-Path $here 'kld'
if (Test-Path Env:LLAMA_PRUNED_HEAD) { Remove-Item Env:LLAMA_PRUNED_HEAD }
$common = @('-m', $model, '-f', $text, '-c', '512', '-b', '512', '--chunks', '24', '-t', '8')
& (Join-Path $tier 'llama-perplexity.exe') @common --kl-divergence-base (Join-Path $kd 'base_tierbin.bin') *> (Join-Path $kd 'base_tierbin.txt')
"tiered base exit $LASTEXITCODE"
$a = (Get-FileHash (Join-Path $kd 'base_stock.bin') -Algorithm SHA256).Hash
$b = (Get-FileHash (Join-Path $kd 'base_tierbin.bin') -Algorithm SHA256).Hash
"base_stock.bin   sha256 $a bytes $((Get-Item (Join-Path $kd 'base_stock.bin')).Length)"
"base_tierbin.bin sha256 $b bytes $((Get-Item (Join-Path $kd 'base_tierbin.bin')).Length)"
"base files identical: $($a -eq $b)"
Select-String -Path (Join-Path $kd 'base_tierbin.txt') -Pattern 'Final estimate' | ForEach-Object { $_.Line }
& (Join-Path $stock 'llama-perplexity.exe') @common --kl-divergence-base (Join-Path $kd 'base_stock.bin') --kl-divergence *> (Join-Path $kd 'cmp_stock_vs_stock.txt')
"stock self cmp exit $LASTEXITCODE"
Select-String -Path (Join-Path $kd 'cmp_stock_vs_stock.txt') -Pattern 'Mean PPL\(Q\) |Mean PPL\(base\)|Mean    KLD|Maximum KLD|Same top' | ForEach-Object { $_.Line }
