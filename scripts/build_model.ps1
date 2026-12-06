# Rebuilds the Iraqi-trained speech model in models\<Name> from two public checkpoints (about 9 GB download).
# Alpha 1 = the Iraqi-trained model itself; lower values blend it with the original Whisper large-v3.
param([double]$Alpha = 1, [string]$Name = 'w3-iraqi')
$root = Split-Path $PSScriptRoot -Parent; Set-Location $root
$env:UV_PYTHON_INSTALL_DIR = "$root\runtime\python"; $env:UV_CACHE_DIR = "$root\runtime\uv-cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$tools = "$root\runtime\lab\tools\Scripts\python.exe"
if (-not (Test-Path $tools)) {
  uv venv --python 3.12 runtime\lab\tools; if ($LASTEXITCODE -ne 0) { exit 1 }
  uv pip install --python $tools torch --index-url https://download.pytorch.org/whl/cpu; if ($LASTEXITCODE -ne 0) { exit 1 }
  uv pip install --python $tools transformers ctranslate2 safetensors huggingface_hub; if ($LASTEXITCODE -ne 0) { exit 1 }
}
& $tools scripts\lab\fetch_sources.py; if ($LASTEXITCODE -ne 0) { exit 1 }
& $tools scripts\lab\soup.py --alpha $Alpha --name $Name
exit $LASTEXITCODE
