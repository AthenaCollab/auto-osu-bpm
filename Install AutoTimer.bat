@echo off
rem Double-click to install AutoTimer. Needs internet; no Python, FFmpeg or admin rights needed.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
pause
