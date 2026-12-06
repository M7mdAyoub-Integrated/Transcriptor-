@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1 %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" pause
exit /b %RC%
