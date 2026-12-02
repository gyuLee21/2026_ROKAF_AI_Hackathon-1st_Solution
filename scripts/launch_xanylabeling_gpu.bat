@echo off
rem Launch X-AnyLabeling on the GPU. Set XANYLABELING_PYTHON to the interpreter of the
rem X-AnyLabeling environment; otherwise "pythonw" on PATH is used.
if "%XANYLABELING_PYTHON%"=="" set "XANYLABELING_PYTHON=pythonw"
start "" /D "%~dp0.." "%XANYLABELING_PYTHON%" scripts\launch_xanylabeling_gpu.py
