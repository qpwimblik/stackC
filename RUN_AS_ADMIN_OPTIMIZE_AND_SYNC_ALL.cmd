@echo off
setlocal
echo Requesting Administrator elevation for:
echo   1. Windows Defender build exclusions (target, .rustup, .cargo, rustc/cargo/rust-lld)
echo   2. Full 4-MSI refresh and 7-EXE C:\Program Files parity sync
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"%LOCALAPPDATA%\HyperWinGovernor\optimize_and_sync_all_admin.ps1\"'"
echo.
if exist "%LOCALAPPDATA%\HyperWinGovernor\optimize_and_sync_all_last.log" (
    type "%LOCALAPPDATA%\HyperWinGovernor\optimize_and_sync_all_last.log"
) else (
    echo No log produced (elevation cancelled or failed).
)
echo.
pause
