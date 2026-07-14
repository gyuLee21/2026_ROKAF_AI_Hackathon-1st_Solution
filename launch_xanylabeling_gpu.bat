@echo off
powershell.exe -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath 'C:\Users\Admin\miniconda3\envs\x-anylabeling-cu12\python.exe' -ArgumentList 'launch_xanylabeling_gpu.py' -WorkingDirectory '%~dp0' -WindowStyle Hidden"
