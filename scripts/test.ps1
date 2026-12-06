$root = Split-Path $PSScriptRoot -Parent
& "$root\.venv\Scripts\python.exe" -m pytest -q -c "$root\backend\pytest.ini" "$root\backend"
exit $LASTEXITCODE
