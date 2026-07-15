param(
    [string]$Config = "configs/venue.yaml",
    [switch]$SkipServerTcp
)

$ErrorActionPreference = "Stop"
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = $Utf8NoBom
[Console]::InputEncoding = $Utf8NoBom
[Console]::OutputEncoding = $Utf8NoBom
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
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
