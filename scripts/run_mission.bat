@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."

if "%BDA_PYTHON%"=="" set "BDA_PYTHON=python"

"%BDA_PYTHON%" -m bda_pipeline.app.run_mission --config configs/mission.yaml
set EXIT_CODE=%ERRORLEVEL%

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Mission pipeline failed with exit code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
