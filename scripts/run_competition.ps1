param(
    [string]$Config = "configs/venue.yaml"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$exitCode = 1
Push-Location $ProjectRoot
try {
    python -m bda_pipeline.app.run_mission `
        --config $Config `
        --event-mode `
        --watch `
        --send
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode
