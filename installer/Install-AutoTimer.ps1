# AutoTimer web installer (built into AutoTimer-Setup.exe by installer\build.ps1).
# Downloads the latest AutoTimer release into a folder and runs its setup.ps1, which downloads a private
# Python, ONNX Runtime, the AI models and FFmpeg into that folder and makes a desktop shortcut. No admin rights.
# Running it again updates AutoTimer (settings, saved timings and the downloaded tools are kept).
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\AutoTimer"),
    [switch]$Cpu,
    [switch]$NoShortcut
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$zipUrl = "https://github.com/AthenaCollab/auto-osu-bpm/releases/latest/download/AutoTimer.zip"

try {
    Write-Host "AutoTimer setup" -ForegroundColor Magenta
    Write-Host "Install folder: $InstallDir"
    New-Item -ItemType Directory -Force $InstallDir | Out-Null
    $zip = Join-Path $env:TEMP "AutoTimer-download.zip"
    Write-Host ""
    Write-Host "== Downloading the latest AutoTimer" -ForegroundColor Cyan
    Write-Host "   $zipUrl"
    Invoke-WebRequest $zipUrl -OutFile $zip -UseBasicParsing
    Expand-Archive $zip $InstallDir -Force
    Remove-Item $zip
    & (Join-Path $InstallDir "setup.ps1") -Cpu:$Cpu -NoShortcut:$NoShortcut
    exit $LASTEXITCODE
}
catch {
    Write-Host ""
    Write-Host "Setup failed: $_" -ForegroundColor Red
    Write-Host "Check your internet connection and run AutoTimer-Setup again."
    exit 1
}
