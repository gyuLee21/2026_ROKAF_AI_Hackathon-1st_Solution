@echo off
rem Two-step live mission launcher used at the venue.
rem Usage: scripts\run_live_mission.bat [MISSION_CODE]
rem Set BDA_PYTHON to a specific interpreter; otherwise "python" on PATH is used.
setlocal
chcp 65001 >nul
cd /d "%~dp0.."
title BDA Live Mission

if "%BDA_PYTHON%"=="" set "BDA_PYTHON=python"

set "MISSION_ARGS="
if not "%~1"=="" set "MISSION_ARGS=--mission-code %~1"

"%BDA_PYTHON%" -u -m bda_pipeline.app.live_mission ^
  --config configs\mission.yaml %MISSION_ARGS%

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Live mission exited with code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
