# Downloads the Phase-1 manifest (approved by the user 2026-12-06) and verifies SHA256 against
# Hugging Face's LFS oid (models) or records the hash (llama.cpp zip).
# Re-runnable: existing files with a matching hash are skipped.
$ErrorActionPreference = 'Stop'
$root   = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$models = Join-Path $root 'models'
$tools  = Join-Path $root 'tools'
New-Item -ItemType Directory -Force $models, $tools | Out-Null

# repo, file, local name
$manifest = @(
  @('unsloth/Qwen3.5-4B-GGUF',                       'Qwen3.5-4B-Q4_K_M.gguf',                          'Qwen3.5-4B-Q4_K_M.gguf'),
  @('unsloth/Qwen3.5-2B-GGUF',                       'Qwen3.5-2B-Q4_K_M.gguf',                          'Qwen3.5-2B-Q4_K_M.gguf'),
  @('PowerInfer/SmallThinker-4BA0.6B-Instruct-GGUF', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf',       'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf'),
  @('prism-ml/Ternary-Bonsai-2-4B-gguf',             'Ternary-Bonsai-2-4B-Q2_0.gguf',                  'Ternary-Bonsai-2-4B-Q2_0.gguf'),
  @('prism-ml/Ternary-Bonsai-2-2B-gguf',             'Ternary-Bonsai-2-2B-Q2_0.gguf',                  'Ternary-Bonsai-2-2B-Q2_0.gguf'),
  @('Tractorman/bitnet-b1.58-2B-4T-TQ2_0-GGUF',      'bitnet-b1.58-2B-4T-TQ2_0.gguf',                  'bitnet-b1.58-2B-4T-TQ2_0.gguf')
)

foreach ($m in $manifest) {
  $repo,$file,$local = $m
  $dest = Join-Path $models $local
  $tree = Invoke-RestMethod "https://huggingface.co/api/models/$repo/tree/main" -TimeoutSec 60
  $entry = $tree | Where-Object { $_.path -eq $file }
  $oid = $entry.lfs.oid
  if (Test-Path $dest) {
    $h = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
    if ($h -eq $oid) { "OK (cached) $local $h"; continue }
  }
  "downloading $repo/$file ($([math]::Round($entry.size/1e9,2)) GB)"
  & curl.exe -L --fail --retry 3 -C - -o $dest "https://huggingface.co/$repo/resolve/main/$file"
  if ($LASTEXITCODE -ne 0) { throw "curl failed for $file" }
  $h = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
  if ($h -ne $oid) { throw "SHA256 mismatch for $file : got $h expected $oid" }
  "VERIFIED $local $h"
}

# llama.cpp prebuilt CPU build, pinned tag
$tag = 'b13024'
$zip = Join-Path $tools "llama-$tag-bin-win-cpu-x64.zip"
if (-not (Test-Path $zip)) {
  & curl.exe -L --fail --retry 3 -o $zip "https://github.com/ggml-org/llama.cpp/releases/download/$tag/llama-$tag-bin-win-cpu-x64.zip"
  if ($LASTEXITCODE -ne 0) { throw 'llama.cpp download failed' }
}
"llama.cpp zip SHA256: " + (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
$dir = Join-Path $tools "llama.cpp-$tag"
if (-not (Test-Path $dir)) { Expand-Archive $zip $dir }
Get-ChildItem $dir | Select-Object Name,Length | Format-Table | Out-String
