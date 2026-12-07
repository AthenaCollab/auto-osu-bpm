# Builds the release assets into installer\dist\:
#   AutoTimer-Setup.exe  one-file web installer (C# wrapper around Install-AutoTimer.ps1)
#   AutoTimer.zip        the app files the installer downloads (latest release asset)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$dist = Join-Path $PSScriptRoot "dist"
New-Item -ItemType Directory -Force $dist | Out-Null
$csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
& $csc /nologo /target:exe /optimize+ /out:"$dist\AutoTimer-Setup.exe" /resource:"Install-AutoTimer.ps1,Install-AutoTimer.ps1" Setup.cs
if ($LASTEXITCODE -ne 0) { throw "csc failed" }
Set-Location (Split-Path $PSScriptRoot)
git archive --format=zip -o "$dist\AutoTimer.zip" HEAD auto_osu_bpm.py ai_models.py redlines.py AutoTimer.pyw AutoTime.bat "Install AutoTimer.bat" setup.ps1 requirements.txt README.md LICENSE
if ($LASTEXITCODE -ne 0) { throw "git archive failed" }
# the Rust parts (compiled, so not in git): redlines_rs\ and onset_rs.pyd next to the engine
& (Join-Path (Get-Location) "rust\build-release.ps1")
Compress-Archive -Update -Path redlines_rs, onset_rs.pyd -DestinationPath "$dist\AutoTimer.zip"
Get-ChildItem $dist | Format-Table Name, Length
