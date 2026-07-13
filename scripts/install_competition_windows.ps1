param(
    [ValidateSet("cu126", "cu130", "cu132")]
    [string]$TorchCuda = "cu130"
)

$ErrorActionPreference = "Stop"
$TorchIndexUrl = "https://download.pytorch.org/whl/$TorchCuda"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$exitCode = 1

Push-Location $ProjectRoot
try {
    Write-Host "Installing BDA pipeline dependencies into the current Python environment..."
    python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed with exit code $LASTEXITCODE" }
    python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url $TorchIndexUrl
    if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch install failed with exit code $LASTEXITCODE" }
    python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "requirements install failed with exit code $LASTEXITCODE" }
    python -m pip install -r synthetic_yolo_generator\requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "synthetic generator requirements install failed with exit code $LASTEXITCODE" }
    python scripts/check_environment.py --require-cuda
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode
