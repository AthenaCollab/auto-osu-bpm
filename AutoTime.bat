@echo off
rem No arguments: open the AutoTimer app. Files dropped on this .bat: time them in a console.
if "%~1"=="" (
  start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0AutoTimer.pyw"
  exit /b 0
)
"%~dp0.venv\Scripts\python.exe" "%~dp0auto_osu_bpm.py" %*
pause
