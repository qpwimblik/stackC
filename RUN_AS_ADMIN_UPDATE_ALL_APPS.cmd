@echo off
setlocal
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator privileges via UAC to upgrade Program Files apps and remove old MSI versions...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"%LOCALAPPDATA%\HyperWinGovernor\upgrade_all_apps_admin.ps1\"'"
    exit /b %errorlevel%
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%LOCALAPPDATA%\HyperWinGovernor\upgrade_all_apps_admin.ps1"
