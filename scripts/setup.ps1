$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent; Set-Location $root
function Invoke-Step($name, [scriptblock]$block) {
  Write-Host "== $name"; $global:LASTEXITCODE = 0
  & $block
  if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (exit $LASTEXITCODE)"; exit 1 }
}
foreach ($c in 'nvidia-smi', 'node', 'npm') { if (-not (Get-Command $c -ErrorAction SilentlyContinue)) { Write-Host "Missing requirement: $c"; exit 1 } }
$env:UV_PYTHON_INSTALL_DIR = "$root\runtime\python"; $env:UV_CACHE_DIR = "$root\runtime\uv-cache"
New-Item -ItemType Directory -Force runtime, models | Out-Null
$py = "$root\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Write-Host 'Missing requirement: uv (winget install astral-sh.uv)'; exit 1 }
  Invoke-Step 'Python 3.12' { uv python install 3.12 --no-bin }
  Invoke-Step 'Virtual environment' { uv venv --python 3.12 .venv }
}
& $py "$root\scripts\check_deps.py"
if ($LASTEXITCODE -ne 0) { Invoke-Step 'Python packages' { uv pip install --python $py -r backend\requirements.txt } }
Invoke-Step 'Large V3 model' { & $py scripts\get_model.py }
Invoke-Step 'Frontend and NETLIFY_READY' { node scripts\package.mjs }
Invoke-Step 'GPU diagnostic' { & "$PSScriptRoot\diagnostics.ps1" }
Invoke-Step 'Tests' { & "$PSScriptRoot\test.ps1" }
Write-Host 'Setup complete. Run Start.bat.'; exit 0
