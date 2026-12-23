@echo off
rem Double-click to set up, check and start the project. Safe to run again.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\setup.ps1" %*
echo.
pause
