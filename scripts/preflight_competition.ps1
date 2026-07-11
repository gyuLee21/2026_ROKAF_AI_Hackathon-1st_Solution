param(
    [string]$Config = "configs/venue.yaml",
    [switch]$SkipServerTcp
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$arguments = @("-m", "bda_pipeline.app.preflight", "--config", $Config)
if (-not $SkipServerTcp) {
    $arguments += "--check-server-tcp"
}
$exitCode = 1
Push-Location $ProjectRoot
try {
    python @arguments
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode
