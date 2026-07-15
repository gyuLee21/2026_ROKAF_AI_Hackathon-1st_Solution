param(
    [string]$Config = "configs/venue.yaml"
)

$ErrorActionPreference = "Stop"
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = $Utf8NoBom
[Console]::InputEncoding = $Utf8NoBom
[Console]::OutputEncoding = $Utf8NoBom
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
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
