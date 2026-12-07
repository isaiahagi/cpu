# Phase 3 model downloads. NOTHING here runs until the owner approves each set (file, source, size are listed below).
# Usage:  download_phase3.ps1 -Set small     (Ling-3.0-tiny, LFM2.5-8B-A1B, LFM3-1.7B: about 10.8 GB)
#         download_phase3.ps1 -Set qwen4     (Qwen4-35B-A3B UD-IQ1_S, two shards: about 21.3 GB)
# Each file is fetched with curl.exe (resumable) and its SHA256 is checked against the Hugging Face LFS oid.
# Re-runnable: files that already match their hash are skipped. GGUF files are data; nothing downloaded here is executed.
#         add -SkipHash to download now and check the SHA256 later (run again without -SkipHash): hashing 20 GB uses a CPU core and the disk cache,
#         which we do not want during timing runs. With -SkipHash only the file size is checked.
# Approved by the owner on 2026-12-06 (small set and the Qwen4 test; "I don't mind if they don't work").
#         -Set survey: DeepSeek-R1-Distill-Qwen-1.5B, DeepSeek-R1-0528-Qwen3-8B, Gemma-4-E2B-it, Inkling-2-Mini (UD-IQ2_XXS), Ternary-Bonsai-2.5-27B (Q2_0): about 25.4 GB
#         (owner asked on 2026-12-06 for DeepSeek, distilled and other top Hugging Face models to be tried on the CPU).
param([Parameter(Mandatory=$true)][ValidateSet('small','qwen4','survey','all')][string]$Set, [switch]$SkipHash)
$ErrorActionPreference = 'Stop'
$root   = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$models = Join-Path $root 'models'

$sets = @{
  small = @(
    @('inclusionAI/Ling-3.0-tiny-GGUF', 'Ling-3.0-tiny-Q4_K_M.gguf',  'Ling-3.0-tiny-Q4_K_M.gguf'),
    @('LiquidAI/LFM2.5-8B-A1B-GGUF',    'LFM2.5-8B-A1B-Q4_0.gguf',     'LFM2.5-8B-A1B-Q4_0.gguf'),
    @('LiquidAI/LFM3-1.7B-GGUF',        'LFM3-1.7B-Q4_K_M.gguf',       'LFM3-1.7B-Q4_K_M.gguf')
  )
  qwen4 = @(
    @('unsloth/Qwen4-35B-A3B-GGUF', 'UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf', 'qwen4\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'),
    @('unsloth/Qwen4-35B-A3B-GGUF', 'UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf', 'qwen4\Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf')
  )
  survey = @(
    @('unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF', 'DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf', 'DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf'),
    @('unsloth/gemma-4-E2B-it-GGUF',                'gemma-4-E2B-it-Q4_K_M.gguf',                'gemma-4-E2B-it-Q4_K_M.gguf'),
    @('unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF',     'DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf',     'DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf'),
    @('prism-ml/Ternary-Bonsai-2.5-27B-GGUF',       'Ternary-Bonsai-2.5-27B-Q2_0.gguf',          'Ternary-Bonsai-2.5-27B-Q2_0.gguf'),
    @('unsloth/Inkling-2-Mini-GGUF',                'Inkling-2-Mini-UD-IQ2_XXS.gguf',            'Inkling-2-Mini-UD-IQ2_XXS.gguf')
  )
}

$todo = if ($Set -eq 'all') { $sets['small'] + $sets['survey'] + $sets['qwen4'] } else { $sets[$Set] }
foreach ($m in $todo) {
  $repo, $file, $local = $m
  $dest = Join-Path $models $local
  New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
  $dir = ($file -split '/')[0..(($file -split '/').Count - 2)] -join '/'
  $treeUrl = if ($dir -and $file.Contains('/')) { "https://huggingface.co/api/models/$repo/tree/main/$dir" } else { "https://huggingface.co/api/models/$repo/tree/main" }
  $tree  = Invoke-RestMethod $treeUrl -TimeoutSec 60
  $entry = $tree | Where-Object { $_.path -eq $file }
  if (-not $entry) { throw "file not found in repo listing: $repo $file" }
  $oid = $entry.lfs.oid
  if (Test-Path $dest) {
    if ($SkipHash -and ((Get-Item $dest).Length -eq $entry.size)) { "OK size only (hash not checked) $local"; continue }
    if (-not $SkipHash) {
      $h = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
      if ($h -eq $oid) { "OK (cached) $local $h"; continue }
    }
  }
  "downloading $repo/$file ($([math]::Round($entry.size/1e9,2)) GB)  $(Get-Date -Format s)"
  # a long-lived connection sometimes slows to 1 to 2 MB/s while a fresh one runs at 18 MB/s or more: give up on a slow stream after 20 s and resume on a new connection
  & curl.exe -sS -L --fail --retry 30 --retry-delay 2 --retry-all-errors --speed-limit 6000000 --speed-time 20 -C - -o $dest "https://huggingface.co/$repo/resolve/main/$file"
  if ($LASTEXITCODE -ne 0) { throw "curl failed for $file" }
  if ((Get-Item $dest).Length -ne $entry.size) { throw "size mismatch for $file : got $((Get-Item $dest).Length) expected $($entry.size)" }
  if ($SkipHash) { "DOWNLOADED (size ok, hash NOT checked yet) $local  $(Get-Date -Format s)"; continue }
  $h = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
  if ($h -ne $oid) { throw "SHA256 mismatch for $file : got $h expected $oid" }
  "VERIFIED $local $h"
}
