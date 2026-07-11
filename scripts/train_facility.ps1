$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$exitCode = 1
Push-Location $ProjectRoot
try {
    python -m bda_pipeline.app.train_models --task facility_closeup @args
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode
