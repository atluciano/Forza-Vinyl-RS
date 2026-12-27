# Runs the release GUI, optionally opening an image given as argument.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'target\release\forza-vinyl-gui.exe'
if (-not (Test-Path $exe)) {
    Write-Host "Executavel nao encontrado; rode scripts\build.ps1 primeiro."
    exit 1
}
if ($args.Count -ge 1) {
    & $exe $args[0]
} else {
    & $exe
}
