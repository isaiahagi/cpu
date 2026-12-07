# Makes the patched source: copies tools\src\llama.cpp-b13024 (read only) to src\llama.cpp-b13024-sparse in this folder,
# then applies sparse_up.diff with git apply (no repository needed). apply_sparse.py makes the same change with anchored edits.
# usage: prepare_source.ps1
$here = $PSScriptRoot
$root = Split-Path (Split-Path $here -Parent) -Parent
$pristine = Join-Path $root 'tools\src\llama.cpp-b13024'
$dst  = Join-Path $here 'src\llama.cpp-b13024-sparse'
if (Test-Path $dst) { throw "$dst exists already; delete it first to make a fresh copy" }
robocopy $pristine $dst /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE" }
Push-Location $dst
try {
    git apply -p1 (Join-Path $here 'sparse_up.diff')
    if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
} finally { Pop-Location }
"patched source ready: src\llama.cpp-b13024-sparse"
