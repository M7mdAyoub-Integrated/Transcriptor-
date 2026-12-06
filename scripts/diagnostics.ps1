$root = Split-Path $PSScriptRoot -Parent
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
& "$root\.venv\Scripts\python.exe" "$root\scripts\diagnose.py"
exit $LASTEXITCODE
