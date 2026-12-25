@echo off
setlocal
echo Requesting Administrator elevation to add Windows Defender build exclusions for StackC...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"%LOCALAPPDATA%\HyperWinGovernor\optimize_build_env_admin.ps1\"'"
echo.
if exist "%LOCALAPPDATA%\HyperWinGovernor\build_env_opt_last.log" (
    type "%LOCALAPPDATA%\HyperWinGovernor\build_env_opt_last.log"
) else (
    echo No log produced (elevation cancelled or failed).
)
echo.
pause
