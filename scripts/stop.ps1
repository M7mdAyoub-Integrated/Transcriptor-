$root = Split-Path $PSScriptRoot -Parent
$info = "$root\runtime\instance.json"
if (-not (Test-Path $info)) { Write-Host 'Not running.'; exit 0 }
$i = Get-Content $info -Raw | ConvertFrom-Json
$p = Get-Process -Id $i.pid -ErrorAction SilentlyContinue
$mine = $p -and [Math]::Abs(([DateTimeOffset]$p.StartTime).ToUnixTimeMilliseconds() / 1000 - $i.created) -lt 2
if (-not $mine) { Remove-Item $info -Force; Write-Host 'Not running (removed stale record).'; exit 0 }
New-Item -ItemType File -Force "$root\runtime\stop.request" | Out-Null
if ($p.WaitForExit(90000)) { Write-Host 'Stopped.'; exit 0 }
Write-Host 'Graceful stop timed out; ending the verified app process.'
Stop-Process -Id $i.pid -Force -Confirm:$false
exit 0
