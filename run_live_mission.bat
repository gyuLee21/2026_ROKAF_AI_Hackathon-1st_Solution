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

"%PYTHON%" -u -m bda_pipeline.app.live_mission ^
  --config configs\mission.yaml ^
  --mission-code ZTK6YTZL

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Live mission exited with code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
