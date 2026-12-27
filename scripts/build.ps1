# Builds the GUI and CLI in release mode.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
cargo build --release -p forza-vinyl-gui -p forza-vinyl-cli
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ""
Write-Host "Binarios gerados:"
Write-Host "  target\release\forza-vinyl-gui.exe"
Write-Host "  target\release\forza-vinyl-cli.exe"
