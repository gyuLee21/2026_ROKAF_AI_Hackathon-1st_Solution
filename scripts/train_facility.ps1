$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$exitCode = 1
Push-Location $ProjectRoot
try {
    python -m bda_pipeline.app.train_models --task facility_building @args
    if ($LASTEXITCODE -ne 0) {
        $exitCode = $LASTEXITCODE
    }
    else {
        python -m bda_pipeline.app.train_models --task facility_condition @args
        $exitCode = $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
exit $exitCode
