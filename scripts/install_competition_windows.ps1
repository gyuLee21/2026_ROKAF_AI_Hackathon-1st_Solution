$ErrorActionPreference = "Stop"

Write-Host "Installing BDA pipeline dependencies into the current Python environment..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/check_environment.py
