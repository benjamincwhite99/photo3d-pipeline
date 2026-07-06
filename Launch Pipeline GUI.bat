@echo off
setlocal
set PORT=5151
set DISTRO=Ubuntu-24.04

powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:%PORT%/api/config' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if %ERRORLEVEL% EQU 0 goto OPEN_WINDOW

echo Starting pipeline server in WSL (%DISTRO%)...
start "Photo3D Pipeline Server" /min wsl.exe -d %DISTRO% -- /home/ben/run_photo3d_gui.sh

powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:%PORT%/api/config' -TimeoutSec 2 | Out-Null; exit 0 } catch { Start-Sleep -Milliseconds 500 } }; exit 1"
if %ERRORLEVEL% EQU 0 goto OPEN_WINDOW

echo Server did not come up after 30s. Check that WSL/Ubuntu-24.04 is installed and try again.
pause
exit /b 1

:OPEN_WINDOW
start "" msedge --app=http://127.0.0.1:%PORT%/ --window-size=1200,850
endlocal
