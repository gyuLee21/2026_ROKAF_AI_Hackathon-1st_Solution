@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title BDA Live Mission - ZTK6YTZL

set "PYTHON=C:\Users\Admin\miniconda3\envs\airbase-bda\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Python environment not found: %PYTHON%
  pause
  exit /b 1
)

echo ================================================================
echo  BDA LIVE MISSION
echo  Inbox : C:\Users\Admin\Documents\filerecvsender\local_inbox
echo  Server: http://192.168.250.2:8080/ZTK6YTZL
echo  Overview hazards: REAL models\overview_hazards\best.pt
echo  Low-alt hazards: REAL models\low_alt_hazards\best.pt
echo ================================================================
echo  1. start.json is sent after preflight and model warmup.
echo  2. New photos are queued and processed in arrival order.
echo  3. Press Ctrl+C once to stop watching and finalize uploads.
echo ================================================================
echo.

"%PYTHON%" -u -m bda_pipeline.app.run_mission ^
  --config configs\mission.yaml ^
  --event-mode ^
  --source local ^
  --watch ^
  --send ^
  --validate ^
  --use-gemini

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Mission process finished with exit code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
