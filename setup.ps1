# AutoTimer installer. Double-click "Install AutoTimer.bat" instead of running this directly.
# Downloads everything into this folder (tools\ and .venv\): a private Python 3.11, ONNX Runtime, the AI models
# and FFmpeg. Needs no Python, FFmpeg or admin rights. Running it again repairs / updates the install.
#   -NoShortcut  don't create the desktop shortcut
#   (-Cpu is still accepted from older shortcuts and does nothing: the models use the GPU when there is one)
param([switch]$Cpu, [switch]$NoShortcut)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar on
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
Set-Location $PSScriptRoot
$root = $PSScriptRoot
$tools = Join-Path $root "tools"
New-Item -ItemType Directory -Force $tools | Out-Null

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Get-File($url, $out) {
    Write-Host "   downloading $url"
    Invoke-WebRequest $url -OutFile $out -UseBasicParsing
}
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

try {
    Write-Host "AutoTimer installer - this takes 3-10 minutes and downloads about 500 MB." -ForegroundColor Magenta
    Write-Host "Install folder: $root"
    if ($root -match "[^\x20-\x7E]") {
        Write-Host "Warning: the folder path has special characters. If the install fails, move the folder to e.g. C:\AutoTimer." -ForegroundColor Yellow
    }

    # 1. uv: a small tool that downloads Python and installs packages quickly
    $uv = Join-Path $tools "uv\uv.exe"
    Step "1/5 Getting the package installer (uv)"
    if (-not (Test-Path $uv)) {
        $zip = Join-Path $tools "uv.zip"
        Get-File "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" $zip
        Expand-Archive $zip (Join-Path $tools "uv") -Force
        Remove-Item $zip
    } else { Write-Host "   already there" }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $tools "python"
    $env:UV_CACHE_DIR = Join-Path $tools "uv-cache"
    $env:UV_LINK_MODE = "copy"
    $env:UV_NO_CONFIG = "1"

    # 2. Private Python 3.11 + virtual environment
    Step "2/5 Installing Python 3.11 (only for AutoTimer, not system-wide)"
    $vpy = Join-Path $root ".venv\Scripts\python.exe"
    $ok = $false
    if (Test-Path $vpy) {
        & $vpy -c "import tkinter, sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)"
        $ok = ($LASTEXITCODE -eq 0)
    }
    if (-not $ok) {
        if (Test-Path (Join-Path $root ".venv")) { Remove-Item -Recurse -Force (Join-Path $root ".venv") }
        & $uv python install 3.11; Check "Python download"
        & $uv venv (Join-Path $root ".venv") --python 3.11 --python-preference only-managed --seed; Check "Creating the environment"
    } else { Write-Host "   already there" }

    # 3. The libraries: ONNX Runtime (runs the AI models on any DirectX 12 GPU, else the CPU), librosa, ...
    Step "3/5 Installing the AI and audio libraries"
    & $uv pip install --python $vpy -r (Join-Path $root "requirements.txt"); Check "Library install"
    # Up to v1.3 the models ran on PyTorch (2-4.5 GB): an update removes it (uv only warns about what isn't there)
    # (Continue: under Stop, PowerShell 5.1 turns uv's "not installed" warnings on stderr into a failure)
    $ErrorActionPreference = "Continue"
    & $uv pip uninstall --python $vpy torch torchaudio demucs beat_this 2>$null | Out-Null
    $ErrorActionPreference = "Stop"

    # 4. FFmpeg (audio decoding), kept next to the app
    Step "4/5 Getting FFmpeg"
    $ffdir = Join-Path $tools "ffmpeg\bin"
    if (Test-Path (Join-Path $ffdir "ffmpeg.exe")) {
        Write-Host "   already there"
    } else {
        $zip = Join-Path $tools "ffmpeg.zip"
        $tmp = Join-Path $tools "ffmpeg-tmp"
        Get-File "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" $zip
        if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
        Expand-Archive $zip $tmp -Force
        $bin = Get-ChildItem $tmp -Recurse -Filter ffmpeg.exe | Select-Object -First 1
        if (-not $bin) { throw "ffmpeg.exe not found in the download" }
        New-Item -ItemType Directory -Force $ffdir | Out-Null
        Copy-Item (Join-Path $bin.DirectoryName "ffmpeg.exe"), (Join-Path $bin.DirectoryName "ffprobe.exe") $ffdir
        Remove-Item -Recurse -Force $tmp, $zip
    }
    # the player isn't used (older installs copied it: 110 MB)
    Remove-Item -Force (Join-Path $ffdir "ffplay.exe") -ErrorAction SilentlyContinue

    # 5. The AI models (Demucs htdemucs 174 MB, Beat This! final0 83 MB, exported by training\export_onnx.py)
    Step "5/5 Downloading the AI models and checking the install"
    $models = Join-Path $tools "models"
    New-Item -ItemType Directory -Force $models | Out-Null
    foreach ($m in "htdemucs.onnx", "beat_this-final0.onnx") {
        $f = Join-Path $models $m
        if (Test-Path $f) { Write-Host "   $m already there"; continue }
        Get-File "https://github.com/AthenaCollab/auto-osu-bpm/releases/download/models-v1/$m" "$f.part"
        Move-Item -Force "$f.part" $f   # only a finished download gets the real name
    }
    & $vpy -c "import tkinter, librosa, soundfile, ai_models; s, dev = ai_models.session(ai_models.DEMUCS_ONNX, None); ai_models.session(ai_models.beat_this_onnx('final0'), 'cpu'); print('   AI models run on:', 'the GPU (DirectML)' if dev == 'gpu' else 'the CPU (no DirectX 12 GPU found)')"
    Check "Model check / self-test"
    & $vpy (Join-Path $root "auto_osu_bpm.py") --help > $null; Check "AutoTimer self-test"

    # The download cache is no longer needed (it can be several GB)
    if (Test-Path $env:UV_CACHE_DIR) { Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue }

    if (-not $NoShortcut) {
        $desk = [Environment]::GetFolderPath("Desktop")
        $sc = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desk "AutoTimer.lnk"))
        $sc.TargetPath = Join-Path $root ".venv\Scripts\pythonw.exe"
        $sc.Arguments = '"' + (Join-Path $root "AutoTimer.pyw") + '"'
        $sc.WorkingDirectory = $root
        $sc.Description = "AutoTimer - automatic osu! timing"
        $sc.Save()
        Write-Host ""
        Write-Host "Desktop shortcut created: AutoTimer"
    }

    Write-Host ""
    Write-Host "Done! Open AutoTimer from the desktop shortcut or with AutoTime.bat." -ForegroundColor Green
    Write-Host "If you move this folder, run 'Install AutoTimer.bat' again."
    exit 0
}
catch {
    Write-Host ""
    Write-Host "Install failed: $_" -ForegroundColor Red
    Write-Host "Check your internet connection and run 'Install AutoTimer.bat' again (it continues where it stopped)."
    exit 1
}
