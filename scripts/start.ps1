param([int]$Port = $(if ($env:PORT) { [int]$env:PORT } else { 8080 }), [switch]$NoBrowser)
$root = Split-Path $PSScriptRoot -Parent; Set-Location $root
$info = "$root\runtime\instance.json"
function Get-AppInstance {
  if (-not (Test-Path $info)) { return $null }
  try { $i = Get-Content $info -Raw | ConvertFrom-Json; $p = Get-Process -Id $i.pid -ErrorAction Stop } catch { return $null }
  $start = ([DateTimeOffset]$p.StartTime).ToUnixTimeMilliseconds() / 1000
  if ([Math]::Abs($start - $i.created) -lt 2) { return $i } else { return $null }
}
$py = "$root\.venv\Scripts\python.exe"
$model = Join-Path $root (Get-Content "$root\backend\config.json" -Raw | ConvertFrom-Json).model_path
foreach ($f in $py, "$model\model.bin", "$root\frontend\dist\index.html") {
  if (-not (Test-Path $f)) { Write-Host "Not set up ($f missing). Run Setup.bat first."; exit 1 }
}
$running = Get-AppInstance
if (-not $running) {
  $free = $false
  foreach ($p in $Port..($Port + 10)) {
    try { $l = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, $p); $l.ExclusiveAddressUse = $true; $l.Start(); $l.Stop(); $free = $true; break } catch {}
  }
  if (-not $free) { Write-Host "No free port near $Port."; exit 1 }
  if ($p -ne $Port) { Write-Host "Port $Port is in use; using $p." }
  $env:PORT = "$p"
  Start-Process -FilePath $py -ArgumentList "`"$root\backend\run.py`"" -WorkingDirectory $root -WindowStyle Hidden | Out-Null
}
$deadline = (Get-Date).AddSeconds(120); $h = $null
while ((Get-Date) -lt $deadline) {
  Start-Sleep -Milliseconds 700
  $running = Get-AppInstance
  if ($running) { try { $h = Invoke-RestMethod "$($running.url)/api/health" -TimeoutSec 5; if ($h.model -in 'ready', 'error') { break } } catch {} }
}
if (-not $h) { Write-Host 'The server did not start. See runtime\app.log.'; exit 1 }
if ($h.model -eq 'error') { Write-Host 'Server is up but the GPU model failed to load. Run scripts\diagnostics.ps1.'; exit 1 }
Write-Host "Integrated Transcription is running at $($running.url) (model: $($h.model))"
if (-not $NoBrowser) { Start-Process $running.url }
exit 0
