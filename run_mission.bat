@echo off
setlocal
cd /d "%~dp0"

python -m bda_pipeline.app.run_mission --config configs/mission.yaml
set EXIT_CODE=%ERRORLEVEL%

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Mission pipeline failed with exit code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
