@echo off
cd /d "%~dp0"
node scripts\package.mjs %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" pause
exit /b %RC%
