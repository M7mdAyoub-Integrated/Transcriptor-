# Go back to a restore point made by scripts\snapshot.py.
#   powershell -File scripts\restore.ps1 backups\app-2026-12-01-before-jais.zip          (add -Check to only compare)
# Puts back the app's code, settings, built page and scripts exactly as saved, removes program files added since in
# backend\app, backend\tests and frontend\src, reinstalls the saved package versions if they changed, and restarts
# the app. Models, recordings, transcripts and test data are never touched.
param([Parameter(Mandatory = $true)][string]$Backup, [switch]$Check)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent; Set-Location $root
$zip = (Resolve-Path $Backup).Path
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
  $saved = @{}
  foreach ($e in $archive.Entries) { if ($e.FullName -notmatch '/$' -and $e.FullName -ne 'backups/MODELS.json') { $saved[$e.FullName] = $e } }
  $changed = @(); $extra = @()
  foreach ($name in $saved.Keys) {
    $path = Join-Path $root ($name -replace '/', '\')
    $same = $false
    if (Test-Path $path) {
      $stream = $saved[$name].Open(); $memory = New-Object IO.MemoryStream; $stream.CopyTo($memory); $stream.Close()
      $same = [Convert]::ToBase64String($memory.ToArray()) -ceq [Convert]::ToBase64String([IO.File]::ReadAllBytes($path))
    }
    if (-not $same) { $changed += $name }
  }
  foreach ($dir in 'backend\app', 'backend\tests', 'frontend\src') {
    Get-ChildItem (Join-Path $root $dir) -Recurse -File | Where-Object { $_.FullName -notmatch '__pycache__' } | ForEach-Object {
      $name = $_.FullName.Substring($root.Length + 1) -replace '\\', '/'
      if (-not $saved.ContainsKey($name)) { $extra += $name }
    }
  }
  $models = ($archive.GetEntry('backups/MODELS.json'))
  if ($models) {
    $reader = New-Object IO.StreamReader($models.Open()); $list = $reader.ReadToEnd() | ConvertFrom-Json; $reader.Close()
    foreach ($p in $list.PSObject.Properties) { if (-not (Test-Path (Join-Path $root $p.Name))) { Write-Host "MISSING MODEL: $($p.Name) (the restore point needs it)" } }
  }
  Write-Host "Files that differ from the restore point: $($changed.Count); program files added since: $($extra.Count)"
  $changed + $extra | Sort-Object | Select-Object -First 40 | ForEach-Object { Write-Host "  $_" }
  if ($Check) { exit 0 }
  cmd /c "`"$root\Stop.bat`" < nul" | Out-Null
  foreach ($name in $changed) {
    $path = Join-Path $root ($name -replace '/', '\')
    New-Item -ItemType Directory -Force (Split-Path $path -Parent) | Out-Null
    [IO.Compression.ZipFileExtensions]::ExtractToFile($saved[$name], $path, $true)
  }
  foreach ($name in $extra) { Remove-Item -LiteralPath (Join-Path $root ($name -replace '/', '\')) -Force }
} finally { $archive.Dispose() }
$py = "$root\.venv\Scripts\python.exe"
& $py "$root\scripts\check_deps.py"
if ($LASTEXITCODE -ne 0) { uv pip install --python $py -r backend\requirements.txt; if ($LASTEXITCODE -ne 0) { Write-Host 'Package reinstall FAILED'; exit 1 } }
powershell -NoProfile -ExecutionPolicy Bypass -File "$root\scripts\start.ps1" -NoBrowser
exit $LASTEXITCODE
