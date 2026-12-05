# One-time setup: creates .venv and installs everything (CUDA build of PyTorch for GTX 10xx and newer).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py -or $py -like "*WindowsApps*") { $py = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" }
& $py -m venv .venv
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
# torch 2.5.1 / cu121 still supports Pascal (GTX 10xx) cards
& $vpy -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
& $vpy -m pip install -r requirements.txt
Write-Host "Done. Drag an audio file onto AutoTime.bat, or run: .\.venv\Scripts\python.exe auto_osu_bpm.py song.ogg"
