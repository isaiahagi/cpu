# Checks after review watcher_review_6 (I9). Heavy CPU, NOT timing: the caller holds a lock note. Rules in README.md (written before).
# A. Does the patch itself change any number? Pruned-head program v1 (session2/build/pruned) with the head path off, against the
#    pristine b13024 MSVC build (session2/build/stock, same compiler and flags): logits files byte-compared, on the original file
#    and on the pruned file with LLAMA_PRUNED_HEAD=0; greedy text (128 tokens) on 3 prompts.
# B. Do the v2 guards change any number? v2 (session2/build/tiered2) against v1 with the head on, on the pruned file and the tiered
#    file, and v2 on the original file against the pristine build: logits files byte-compared.
# C. An untested case: -ub 128 with -b 512 (several micro-batches per batch): v2, tiered file, head off as base, head on compared.
$here = $PSScriptRoot; $s2 = Split-Path $here -Parent; $root = Split-Path $s2 -Parent
$st = Join-Path $s2 'build\stock\bin'; $p1 = Join-Path $s2 'build\pruned\bin'; $t1 = Join-Path $s2 'build\tiered\bin'; $t2 = Join-Path $s2 'build\tiered2\bin'
$orig = Join-Path $root 'models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'
$p65 = Join-Path $s2 'models_prune\st-prune2-65536.gguf'
$tier = Join-Path $s2 'models_tier\st-tier-65536-q2k.gguf'
$text = Join-Path $root 'models\variants\kld_text.txt'
$kd = Join-Path $here 'kld'; $gd = Join-Path $here 'greedy'; New-Item -ItemType Directory -Force $kd, $gd | Out-Null
function Clear-Head { if (Test-Path Env:LLAMA_PRUNED_HEAD) { Remove-Item Env:LLAMA_PRUNED_HEAD } }
function Invoke-Base([string]$bin, [string]$model, [string]$name, [string]$head, [string[]]$extra = @()) {
    Clear-Head; if ($head -ne '') { $env:LLAMA_PRUNED_HEAD = $head }
    $out = Join-Path $kd "$name.bin"
    & (Join-Path $bin 'llama-perplexity.exe') -m $model -f $text -c 512 -b 512 --chunks 24 -t 8 @extra --kl-divergence-base $out *> (Join-Path $kd "$name.txt")
    $code = $LASTEXITCODE; Clear-Head
    $h = (Get-FileHash $out -Algorithm SHA256).Hash.ToLower()
    $ppl = (Select-String -Path (Join-Path $kd "$name.txt") -Pattern 'Final estimate: PPL = [\d.]+' | Select-Object -First 1).Matches.Value
    Write-Host "BASE $name exit $code sha256 $h bytes $((Get-Item $out).Length) $ppl"
    return $h
}
$ref = (Get-FileHash (Join-Path $kd 'base_stock.bin') -Algorithm SHA256).Hash.ToLower()
"REF base_stock.bin sha256 $ref"
# A
$a1 = Invoke-Base $p1 $orig 'base_prunedv1_orig' ''
$a2 = Invoke-Base $p1 $p65 'base_prunedv1_p65off' '0'
"A1 pruned v1 on original == pristine: $($a1 -eq $ref)"
"A2 pruned v1 on pruned file, head off == pristine: $($a2 -eq $ref)"
foreach ($pf in Get-ChildItem (Join-Path $here 'prompts') -Filter *.txt) {
    $gen = @('-f', $pf.FullName, '-n', '128', '-t', '4', '-c', '4096', '-ngl', '0', '-no-cnv', '--no-display-prompt', '--temp', '0')
    $runs = @(@('stock', $st, $orig, ''), @('p1orig', $p1, $orig, ''), @('p1off', $p1, $p65, '0'), @('p1on', $p1, $p65, ''))
    $hs = @{}
    foreach ($r in $runs) {
        Clear-Head; if ($r[3] -ne '') { $env:LLAMA_PRUNED_HEAD = $r[3] }
        $o = Join-Path $gd "$($pf.BaseName)_$($r[0]).txt"
        & (Join-Path $r[1] 'llama-completion.exe') -m $r[2] @gen 1> $o 2> ($o + '.err')
        Clear-Head
        $hs[$r[0]] = (Get-FileHash $o -Algorithm SHA256).Hash.ToLower()
    }
    "GREEDY $($pf.BaseName): p1orig==stock $($hs.p1orig -eq $hs.stock); p1off==stock $($hs.p1off -eq $hs.stock); p1on==stock $($hs.p1on -eq $hs.stock)"
}
# B
$b1 = Invoke-Base $p1 $p65 'base_prunedv1_p65on' ''
$b2 = Invoke-Base $t2 $p65 'base_v2_p65on' ''
"B1 v2 == v1 on pruned file, head on: $($b1 -eq $b2)"
$b3 = Invoke-Base $t1 $tier 'base_tierv1_on' ''
$b4 = Invoke-Base $t2 $tier 'base_v2_tieron' ''
"B2 v2 == v1 on tiered file, head on: $($b3 -eq $b4)"
$b5 = Invoke-Base $t2 $orig 'base_v2_orig' ''
"B3 v2 on original == pristine: $($b5 -eq $ref)"
# C
$c1 = Invoke-Base $t2 $tier 'base_v2_tieroff_ub128' '0' @('-ub', '128')
Clear-Head
& (Join-Path $t2 'llama-perplexity.exe') -m $tier -f $text -c 512 -b 512 -ub 128 --chunks 24 -t 8 --kl-divergence-base (Join-Path $kd 'base_v2_tieroff_ub128.bin') --kl-divergence *> (Join-Path $kd 'cmp_v2_tieron_vs_off_ub128.txt')
"C exit $LASTEXITCODE"
Select-String -Path (Join-Path $kd 'cmp_v2_tieron_vs_off_ub128.txt') -Pattern 'Mean    KLD|Maximum KLD|Same top|Mean PPL\(Q\) |Mean PPL\(base\)' | ForEach-Object { 'C ' + $_.Line }
"end $(Get-Date -Format s)"
