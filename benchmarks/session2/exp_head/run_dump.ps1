# Writes the data for the head and expert-sparsity studies (not a timing run). Assumes build.ps1 has run and the caller holds
# TIMING_LOCK.txt. Output: session2\exp_head\data_text and data_gen (large binary files, not for publishing).
$here  = $PSScriptRoot
$root  = Split-Path (Split-Path $here -Parent) -Parent
$model = Join-Path $root 'models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'
$text  = Join-Path $root 'models\variants\kld_text.txt'
$exe   = Join-Path $here 'bin\headlab.exe'
foreach ($d in @('data_text', 'data_gen')) { New-Item -ItemType Directory -Force (Join-Path $here $d) | Out-Null }

$env:HL_MODE = 'text'; $env:HL_OUT = (Join-Path $here 'data_text'); $env:HL_MAX_TOKENS = '12288'; $env:HL_CHUNK = '512'
& $exe -m $model -f $text -t 8 -c 1024 -b 1024 -ub 1024 2> (Join-Path $here 'data_text\stderr.txt') | Tee-Object (Join-Path $here 'data_text\stdout.txt')

$env:HL_MODE = 'gen'; $env:HL_OUT = (Join-Path $here 'data_gen'); $env:HL_GEN_TOKENS = '256'
& $exe -m $model -f (Join-Path $here 'prompts_gen.txt') -t 6 -c 2048 -b 1024 -ub 1024 2> (Join-Path $here 'data_gen\stderr.txt') | Tee-Object (Join-Path $here 'data_gen\stdout.txt')
Get-ChildItem (Join-Path $here 'data_text'), (Join-Path $here 'data_gen') | Select-Object FullName, Length
